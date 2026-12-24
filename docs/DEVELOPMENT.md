# Development

## Architecture Overview

```mermaid
flowchart TD
    A["Input Time Series History (strictly causal <= cutoff t_w)"] --> B["Frequency Regime Router (is_subdaily_freq)"]
    B -->|"Subdaily / Online Multi-Window"| C["Pure Apache-2.0 Multi-Paradigm Expert Pool"]
    B -->|"Coarse freq on fev-bench (daily/weekly/quarterly)"| D["Native Chronos-3 Anchor (preserves known future covariates)"]
    C --> E["First-Origin Validation Fold (first_origin_v1)"]
    A -->|"Completed earlier windows ONLY (orig_len[w] >= orig_len[k] + H, std > 1e-6)"| F["Expanding-Window Online Validation (fit_s7_online_rolling)"]
    E --> F
    F --> G["Effective-DOF Cluster-Aware Empirical-Bayes Gate (fit_s7_eb_v2)"]
    G --> H["Horizon-Binned Log-MASE Simplex PGD (fit_logmase_horizon_binned)"]
    H --> I["CDF-Mixture Quantile Pooling (_cdfmix_chunk) + Monotonicity Enforcement"]
    I --> J["Calibrated 9-Decile Forecast (0.1 .. 0.9) -> Point (0.5) & Prob (SQL/WQL/CRPS)"]
    D --> J
```

---

## Documentation Index

| Document | Contents |
|---|---|
| [01_CHRONOLOGICAL_JOURNEY.md](01_CHRONOLOGICAL_JOURNEY.md) | Complete timeline from Codex handoff through Phases 1–116 + Codex Phases 18–114 |
| [02_BREAKTHROUGHS_AND_MATH.md](02_BREAKTHROUGHS_AND_MATH.md) | Deep math & intuition behind every winning breakthrough |
| [03_NO_GOS_AND_LESSONS.md](03_NO_GOS_AND_LESSONS.md) | Every dead-end and rejected experiment with verified numbers |
| [04_CAUSALITY_AND_AUDIT.md](04_CAUSALITY_AND_AUDIT.md) | Zero-leakage proofs, future-mutation test, and Pure Apache-2.0 license audit |
| [05_BENCHMARK_RESULTS.md](05_BENCHMARK_RESULTS.md) | Complete benchmark tables, `Aion106` 285/295 scorecard, and SHA-256 checksums |
| [06_RELEASE_ROADMAP.md](06_RELEASE_ROADMAP.md) | Dec 23 release checklist, HuggingFace/LinkedIn plan, and v2 roadmap |
| [reports/README_HF_DRAFT.md](../reports/README_HF_DRAFT.md) | Draft HuggingFace model card with verified checksums |
| [reports/phase_archive/](../reports/phase_archive/) | Archived milestone reports (Phases 8K, 9A, 9C, 9D, 10A, 115, 115B) |

---

## Repository Structure

```text
aion-time-series/
├── docs/                           # 6 in-depth technical documentation chapters
├── src/aion/                       # The published package
├── benchmarks/phase116/            # Research code behind the scores (needs the benchmark cluster)
├── scripts/                        # Cluster launch, harvest, merge, and analysis scripts (env-parameterized)
├── tests/
│   └── test_causality.py           # Automated bit-for-bit future-mutation causality & regression tests
└── reports/                        # HF model card draft + archived phase reports
```

## Quick Verification (Local, Zero Leakage)

```bash
python3 -m py_compile src/aion/*.py benchmarks/phase116/*.py scripts/*.py
pytest
```

See [04_CAUSALITY_AND_AUDIT.md](04_CAUSALITY_AND_AUDIT.md) for the full future-mutation test protocol and cluster reproduction instructions (`AION_CLUSTER_HOST`, `AION_SSH_KEY`).
