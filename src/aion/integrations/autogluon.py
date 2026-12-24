"""Drop-in AutoGluon-TimeSeries wrapper for ``AionPipeline``.

Install optional dependency with:
    pip install "aion-forecast[autogluon]"

Usage with AutoGluon:
    from autogluon.timeseries import TimeSeriesPredictor
    from aion.integrations import AionAutoGluonModel

    predictor = TimeSeriesPredictor(prediction_length=24, eval_metric="MASE")
    predictor.fit(train_data, hyperparameters={AionAutoGluonModel: {"model": "small"}})

AutoGluon currently requires chronos-forecasting 2.x, which cannot load Chronos-3. With it, AION
anchors on Chronos-2 and every size gives the same forecast. Once AutoGluon accepts 3.x, the same
code uses the size-matched Chronos-3 anchor.
"""

from __future__ import annotations

from typing import Any

from ..pipeline import AionPipeline

try:
    from autogluon.timeseries import TimeSeriesDataFrame  # type: ignore[import-not-found]
    from autogluon.timeseries.models.abstract import AbstractTimeSeriesModel  # type: ignore[import-not-found]

    _HAS_AUTOGLUON = True
except ImportError:
    AbstractTimeSeriesModel = object  # type: ignore[assignment,misc]
    TimeSeriesDataFrame = Any  # type: ignore[assignment,misc]
    _HAS_AUTOGLUON = False


if _HAS_AUTOGLUON:

    class AionAutoGluonModel(AbstractTimeSeriesModel):
        """AutoGluon-TimeSeries adapter wrapping ``AionPipeline``.

        Hyperparameters: ``model`` (size, repo ID or path), ``device_map``, ``experts``, ``anchor``.
        """

        ag_model_aliases = ["AION"]
        ag_priority = 70
        _pipeline: AionPipeline | None = None

        def _get_default_hyperparameters(self) -> dict[str, Any]:
            return {"model": "small", "device_map": "auto", "experts": "core", "anchor": "auto"}

        @property
        def allowed_hyperparameters(self) -> list[str]:
            return super().allowed_hyperparameters + ["model", "device_map", "experts", "anchor"]

        def _load_pipeline(self) -> AionPipeline:
            if self._pipeline is None:
                p = self.get_hyperparameters()
                self._pipeline = AionPipeline.from_pretrained(
                    p["model"], device_map=p["device_map"], experts=p["experts"], anchor=p["anchor"]
                )
            return self._pipeline

        def _fit(self, train_data: Any, **kwargs: Any) -> None:
            del train_data, kwargs
            self._check_fit_params()
            self._log_unused_hyperparameters()
            levels = [q for q in self.quantile_levels if not 0.1 <= q <= 0.9]
            if levels:
                raise ValueError(f"AION forecasts quantiles from 0.1 to 0.9; got {levels}.")
            self._load_pipeline()

        def _predict(self, data: Any, known_covariates: Any = None, **kwargs: Any) -> Any:
            del known_covariates, kwargs
            pred = self._load_pipeline().predict_df(
                data.reset_index()[["item_id", "timestamp", self.target]],
                prediction_length=self.prediction_length,
                quantile_levels=self.quantile_levels,
                target=self.target,
                freq=self.freq,
            )
            names = {f"{float(q):g}": str(q) for q in self.quantile_levels}
            pred = pred.rename(columns={"predictions": "mean", **names})
            return TimeSeriesDataFrame(pred).loc[data.item_ids]

        def save(self, path: str | None = None, verbose: bool = True) -> str:
            """Save without the model weights, which reload from the Hub cache on first use."""
            pipeline, self._pipeline = self._pipeline, None
            try:
                return super().save(path=path, verbose=verbose)
            finally:
                self._pipeline = pipeline

        def persist(self) -> "AionAutoGluonModel":
            self._load_pipeline()
            return self

        def _more_tags(self) -> dict[str, Any]:
            return {"allow_nan": True, "can_use_train_data": False, "can_use_val_data": False}

else:

    class AionAutoGluonModel:  # type: ignore[no-redef]
        """Placeholder raising an informative ImportError when AutoGluon is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "AionAutoGluonModel requires AutoGluon-TimeSeries. "
                "Install it with: pip install 'aion-forecast[autogluon]'"
            )
