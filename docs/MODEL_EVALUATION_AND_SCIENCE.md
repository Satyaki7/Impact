# Model Evaluation, Science Validation & Reproducibility

**Purpose:** Record reproducible ML evaluation metrics, dataset SHA-256 provenance, SPH validation status, and exact reproduction commands.  
**Audience:** Scientific reviewers, ML engineers, and judges.  
**Machine-readable metrics artifact:** [`docs/evaluation_results.json`](evaluation_results.json)  
**Last reviewed:** 2026-12-18

---

## 1. Registered Prediction Models & Applicability

| Model ID | Method | Bundled Artifact | SHA-256 (prefix) | Supported Domain |
|---|---|---|---|---|
| `dou_datasetL_v1` | Two-Stage HistGradientBoosting (Dou et al. 2025/2026) | `data/model_artifacts/dou/datasetL.csv` (12,849 rows, $b > 0.1$) | `272a1fce8bfe4dba` | Rocky dry bodies, $M_{\text{tar}} \in [0.001, 19.95]\,M_\oplus$, $\gamma \le 1$, $v/v_{\text{esc}} \in [1, 27]$, Fe $\approx 30\%$ |
| `dou_datasetC_v1` | Composition-Aware HistGradientBoosting | `data/model_artifacts/dou/datasetC.csv` (3,000 rows) | `4b653e513b3464d8` | Variable iron core fractions $Z_{\text{Fe}} \in [0.10, 0.90]$ |
| `dou_datasetS_v1` | Spin-Aware HistGradientBoosting | `data/model_artifacts/dou/datasetS.csv` (4,048 rows) | `ccd99cfe15e1f067` | Pre-impact target rotation up to $0.9\,\omega_{\text{crit}}$ |
| `shard_catalogue_v1` | 6D Hypercube Interpolation (SHARD) | `data/model_artifacts/shard/SPH.table` (960 grid points) | Bundled | Water-bearing worlds ($10\%\text{–}20\%$ bulk water) |
| `winter_resnet_v1` | Pure-NumPy Weight-Tied ResNet (Winter et al. 2023) | `data/model_artifacts/winter_resnet/model_ema_res_pre-trained.pt` | Bundled | 3-layer iron/silicate/water + spin, $M_{\text{tot}} \le 2.05\,M_\oplus$ |
| `collresolve_ls2012_v1` | Analytic Scaling Laws (Leinhardt & Stewart 2012) | Pure Python (`collresolve_adapter.py`) | In-tree | Broad dry rocky analytic fallback |

> **Scientific Guardrail:** ImpactTrace's compatibility engine (`prediction/compatibility.py`) checks every physical property before inference. It **never silently drops** water content, spin, or out-of-range iron fractions; it either routes to a compatible model or returns explicit warnings/abstention.

---

## 2. Measured Held-Out ML Performance (80/20 Stratified Split, Seed 42)

Reproduced locally on CPU via `python scripts/evaluate_models.py`:

| Model | Test Rows | Regime Accuracy | Macro-F1 | Majority Baseline Acc | $M_{\text{LR}}$ MAE ($M_\oplus$) | $M_{\text{LR}}$ RMSE ($M_\oplus$) | $M_{\text{LR}}$ $R^2$ | Median Baseline MAE | $Z_{\text{LR}}$ MAE | $Z_{\text{LR}}$ $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dou_datasetL_v1` | 2,570 | **97.12%** | **0.9697** | 47.63% | **0.1897** | 0.7816 | **0.9543** | 2.4313 | **0.0107** | **0.9881** |
| `dou_datasetC_v1` | 600 | **97.17%** | **0.9693** | 62.00% | **0.1393** | 0.2620 | **0.9958** | 3.4355 | **0.0154** | **0.9713** |
| `dou_datasetS_v1` | 810 | **96.17%** | **0.9491** | 58.27% | **0.1893** | 0.3833 | **0.9932** | 3.1808 | **0.0125** | **0.9886** |

### Limitations, Calibration & Pending Checks
- **Measured (Validated):** Held-out classification accuracy, macro-F1, regression MAE/RMSE/$R^2$, and majority/median baselines are archived in [`docs/evaluation_results.json`](evaluation_results.json).
- **Pending:** Formal probability calibration curves (Brier/reliability diagrams) and out-of-distribution (OOD) stress-test benchmarks beyond range/composition gating are **Pending**.
- ML predictors output scalar remnant masses/compositions only — **linear momentum, angular momentum, and total energy conservation are reported as `unavailable`**, never fabricated.
- ML outputs are rendered as a clearly labeled **ML Schematic**, never presented as an SPH particle simulation.

---

## 3. SPH Physics & Numerical Validation (Separate from ML Metrics)

ImpactTrace's in-tree CPU **Planetary SPH Solver v2** (`backend/impacttrace/sph/numba_sph_solver.py`) is validated independently of ML metrics by automated physics tests in `backend/tests/test_scientific_audit_fixes.py` and `test_sph_telemetry_and_visualization.py`:

- **Initial Conditions (**Validated**):** Exact Keplerian hyperbolic approach, WoMa/Tillotson hydrostatic profiles, SEAGen equal-area shells, mass renormalization ($|\Delta M / M| < 10^{-4}$), and center-of-mass momentum check ($|P_0| / (M v_c) < 10^{-10}$).
- **Self-Gravity (**Validated**):** Numba-parallel Barnes-Hut 3D octree ($\theta = 0.5$) verified against direct $O(N^2)$ gravity in automated tests.
- **Hydrodynamics & EOS (**Validated**):** Spatial-hash Wendland $C^2$ kernel with Newton-Raphson `grad-h`, Monaghan–Balsara artificial viscosity, Tillotson cold-energy curve $u_{\text{cold}}(\rho)$, and bundled compressed M-ANEOS / AQUA tables (`backend/impacttrace/data/eos/*.txt.gz`).
- **Post-Processing & Telemetry (**Validated**):** Iterative self-gravity remnant binding + Planet vs. Bound Disk vs. Fallback vs. Escaping separation, plus Target-only (`BodyIDs == 0`) telemetry verified against independent NumPy ground truth across 91 snapshots.
- **Large-Scale Convergence & Live CUDA Benchmark (**Pending**):** Multi-resolution $10^5$–$10^6$-particle convergence sweeps and live RTX 3050 CUDA wall-clock profiling are **Pending** dedicated GPU hardware runs.
- **Fidelity Honesty:** `High` (30–36 snapshots), `Higher` (60–65 snapshots), and `Research` (90+ snapshots) control output cadence and resource budgets — more snapshots improve temporal detail, not spatial convergence.

---

## 4. Exact Reproducibility Commands

```bash
# 1. Install pinned environment
pip install -r requirements/dev.txt
pip install -e ./backend

# 2. Reproduce held-out ML metrics table above
python scripts/evaluate_models.py

# 3. Run full automated backend test suite (28 tests)
cd backend
pytest -v --ignore=tests/test_real_sph_and_redesign.py

# 4. Verify frontend TypeScript + Vite production build
cd ../frontend
npm ci
npm run build
```
