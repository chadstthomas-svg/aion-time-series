# 06 — Release Roadmap (Target: Dec 23, 2026) & Post-Launch v2

> **Note:** sections 1 and 2 are the pre-release plan from Dec 22, 2026. Phase 116 has since finished (`05_BENCHMARK_RESULTS.md`) and the package is on PyPI. Section 3 is the forward roadmap.

## 1. Current Phase 116 Execution Timeline (Dec 22, 2026)

- **`gift97_s3`:** **Complete & harvested** (`5/5` sizes PASS `+5.0%` under `S7_online_fg` / `S7_online_fg_tight`!).
- **`gift97_s1` (`SCORED 20/24`):** Finishing imminently (~20–30 min).
- **`gift97_s0` (`SCORED 15/25`) & `gift97_s2` (`SCORED 5/24`):** Running cleanly (~1–3h remaining).
- **`time98_s0` (`C3_large 22/25`):** Already started on the freed GPU (~3–4h remaining).
- **`time98_s1..s3` & `fev100_s0..s3`:** Auto-queued in Kubernetes behind the active pods.

Once Phase 116 completes:
1. Run `python3 scripts/merge_and_verify_phase116.py`.
2. Update `docs/05_BENCHMARK_RESULTS.md`, `README.md`, and `reports/README_HF_DRAFT.md` with the final verified Phase 116 numbers and SHA-256 checksums.
3. Freeze release numbers and tag `v1.0.0`.

---

## 2. HuggingFace & LinkedIn Release Checklist

- [ ] Phase 116 `GIFT-Eval` (97/97, `fb={}`) merged and verified — confirm 5/5 sizes status.
- [ ] Phase 116 `fev-bench` (100/100) merged and verified — confirm `nosub` + `eb10` lift on `small`/`base`/`large`.
- [ ] Phase 116 `TIME` (98/98, `fb={}`) merged and verified — confirm tight DOF + no-`P1g` + `Aion106` lift.
- [ ] Re-run `python3 tests/test_causality.py` and confirm zero leakage.
- [ ] Verify 100% Pure Apache-2.0 / MIT component table (no restricted weights referenced or bundled).
- [ ] Publish HF model card from `reports/README_HF_DRAFT.md` with honest benchmark reporting (state exact scores per size × suite — never overclaim cells below `+5.0%`).
- [ ] Publish LinkedIn launch post highlighting: Pure Apache-2.0 licensing, verified zero-leakage causality testing, 295-task × 5-size coverage, and the key breakthroughs (online expanding-window stacking, flat-window guard, subdaily regime routing, cluster-aware empirical-Bayes CDF-mixture pooling).
- [ ] Optional companion release: publish `AION-Phase-106-Independent` honestly labeled as **"v0.1 Research Preview (24.8M, zero Chronos)"** (`TIME -7.93%` vs C3-Tiny).

---

## 3. Post-Launch v2 Roadmap (Closing `TIME-98` & Scaling Independent AION)

1. **Multi-Window Pretrained / Test-Time-Adapted Apache-2.0 Expert for `TIME`:**
   - Static ensembling on `TIME-98` has an oracle ceiling of only `+0.39%` over `C3_large`; closing the remaining gap requires genuinely stronger *base* signal on high-frequency univariate/multivariate `TIME` series (not tighter gating).
2. **Scale `AION-Independent` Beyond 24.8M (Zero Chronos):**
   - Codex Phases 109–114 proved post-hoc adapters on the frozen 24.8M backbone plateaued.
   - To make `AION-Independent` genuinely beat Chronos-3 standalone:
     - **Known-future covariate & cross-series attention** (closes the `fev-bench` / `GIFT-Eval` gap).
     - **Longer context window** (`2048 → 8192+`).
     - **10×–100× larger curated Apache-2.0 pretraining corpus** spanning subdaily energy, traffic, telemetry, retail, macro, and climate.
3. **Production Inference Packaging:**
   - Clean `pip`-installable package wrapping the winning Phase 116 routing/stacking logic with pluggable Apache-2.0 experts and built-in future-mutation self-check.
