"""Configuration management for AION with Hugging Face Hub download tracking."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_QUANTILE_LEVELS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
VALID_SIZES: tuple[str, ...] = ("tiny", "mini", "small", "base", "large")
DEFAULT_HF_ORG: str = "tablinum"

ANCHORS: dict[str, str] = {size: f"amazon/chronos-3-{size}" for size in VALID_SIZES}
CHRONOS2: str = "amazon/chronos-2"
EXPERT_SETS: dict[str, tuple[str, ...]] = {
    "anchor": (),
    "core": ("C2_raw", "STAT_ridge_fourier", "STAT_damped_theta"),
    "clean": (
        "C2_raw",
        "T0_gamma_nosym",
        "T0_gamma_sym",
        "TT_toto2_2p5B",
        "TX2_gift",
        "STAT_ridge_fourier",
        "STAT_damped_theta",
    ),
    "full": (
        "T0_gamma_nosym", "FS_flowstate_18M", "FM25_timesfm25", "TT_toto2_2p5B",
        "STAT_ridge_fourier", "STAT_damped_theta", "T0_gamma_sym", "C2_raw", "TX2_gift", "PTFM_r1",
    ),
}


DEFAULT_EXPERTS_BY_SIZE: dict[str, list[str]] = {size: list(EXPERT_SETS["clean"]) for size in VALID_SIZES}


def default_router_config() -> dict[str, Any]:
    """Default causal Empirical-Bayes router parameters (Phase 116 flat-guard defaults)."""
    return {
        "strategy": "S7_online_fg_tight",
        "min_target_std": 1e-6,
        "eb_scale": 0.75,
        "t_ens_min": 1.5,
        "sub_t_min": 2.0,
        "min_n_eff": 6,
        "use_n_items_orig": True,
        "max_refits": 12,
        "max_online_items": 256,
    }


@dataclass
class AionConfig:
    """Serializable configuration stored as ``config.json`` in every HF model repo.

    Loading from a Hugging Face repo ID calls ``huggingface_hub.hf_hub_download``
    for ``config.json``, which is the canonical query file used by the Hugging Face
    Hub to count model downloads accurately.
    """

    model_type: str = "aion"
    size: str = "small"
    license: str = "apache-2.0"
    mode: str = "balanced"
    quantile_levels: tuple[float, ...] = DEFAULT_QUANTILE_LEVELS
    router: dict[str, Any] = field(default_factory=default_router_config)
    anchor: str | None = None
    experts: list[str] = field(default_factory=lambda: list(EXPERT_SETS["clean"]))
    hf_backbone: str | None = CHRONOS2  # anchor when only chronos-forecasting 2.x is installed (AutoGluon)
    schema_version: str = "1.1"

    def __post_init__(self) -> None:
        self.size = str(self.size).lower()
        if self.size not in VALID_SIZES:
            raise ValueError(f"Unsupported AION size {self.size!r}; expected one of {VALID_SIZES}.")
        self.quantile_levels = tuple(float(q) for q in self.quantile_levels)
        # Configs published before 0.1.0 named Chronos-2 for every size; the size decides the anchor.
        self.anchor = ANCHORS[self.size]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["quantile_levels"] = list(self.quantile_levels)
        return data

    def save_pretrained(self, save_directory: str | Path) -> Path:
        """Write ``config.json`` into ``save_directory``."""
        target_dir = Path(save_directory)
        target_dir.mkdir(parents=True, exist_ok=True)
        config_path = target_dir / "config.json"
        config_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return config_path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AionConfig":
        allowed = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in allowed and k != "anchor"}
        if "quantile_levels" in filtered:
            filtered["quantile_levels"] = tuple(float(q) for q in filtered["quantile_levels"])
        return cls(**filtered)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        *,
        revision: str | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> "AionConfig":
        """Load an ``AionConfig`` from a local path, size alias, or Hugging Face repo ID.

        Remote repo IDs — and short size aliases (resolved to ``tablinum/aion-<size>``) —
        fetch ``config.json`` via ``huggingface_hub.hf_hub_download`` so every load is
        registered cleanly by the Hugging Face Hub download counter. If a short alias is
        loaded offline or cannot reach the Hub, it falls back gracefully to built-in defaults.
        """
        raw = str(pretrained_model_name_or_path)
        local = Path(raw)
        if local.is_file():
            return cls.from_dict(json.loads(local.read_text(encoding="utf-8")))
        if local.is_dir() and (local / "config.json").is_file():
            return cls.from_dict(json.loads((local / "config.json").read_text(encoding="utf-8")))

        if raw.lower() in VALID_SIZES:
            sz = raw.lower()
            try:
                from huggingface_hub import hf_hub_download

                cfg_path = hf_hub_download(
                    repo_id=f"{DEFAULT_HF_ORG}/aion-{sz}",
                    filename="config.json",
                    revision=revision,
                    token=token,
                    cache_dir=str(cache_dir) if cache_dir is not None else None,
                    local_files_only=local_files_only,
                )
                return cls.from_dict(json.loads(Path(cfg_path).read_text(encoding="utf-8")))
            except Exception:
                return cls(size=sz)

        from huggingface_hub import hf_hub_download

        cfg_path = hf_hub_download(
            repo_id=raw,
            filename="config.json",
            revision=revision,
            token=token,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            local_files_only=local_files_only,
        )
        return cls.from_dict(json.loads(Path(cfg_path).read_text(encoding="utf-8")))
