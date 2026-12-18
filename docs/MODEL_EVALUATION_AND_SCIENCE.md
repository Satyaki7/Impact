# Scientific Methods, Conservation & Model Evaluation

This document summarizes the physical models, numerical solvers, conservation diagnostics, and evaluation benchmarks built into ImpactTrace.

---

## 1. Planetary Interior & Initial Condition Fidelity

- **Hydrostatic Equilibrium (WoMa):** Differentiated iron-core, silicate-mantle, and optional water-layer profiles are integrated in hydrostatic equilibrium rather than using uniform-density spheres, preventing artificial pre-impact gravitational collapse.
- **Equal-Area Spherical Packing (SEAGen):** Particles are placed on concentric stretched equal-area shells respecting exact layer boundaries. Target and impactor particle masses are calibrated globally so inter-body mass ratios are accurate to within tight tolerances and initial center-of-mass linear momentum is zeroed.
- **Hyperbolic Keplerian Approach:** Initial positions and velocities are computed analytically so bodies arrive at contact with the exact requested impact velocity and impact angle under mutual self-gravity.

---

## 2. Planetary SPH Formulation

ImpactTrace includes both a multi-core CPU solver (`numba_sph_solver.py`) and an NVIDIA CUDA GPU solver (`cuda_sph_solver.py`) sharing a consistent physical formulation:

- **Kernel & Adaptive Smoothing:** Wendland compact-support kernel with Newton-Raphson adaptive smoothing lengths (`grad-h` correction terms in momentum and energy equations) on both CPU and CUDA GPU.
- **Neighbor Search & Self-Gravity:** 3D integer spatial-hash linked-list neighbor search paired with Barnes-Hut octree self-gravity on CPU and mixed-precision FP32/FP64 tiled shared-memory self-gravity on CUDA (with live on-device CFL timestep reduction and dynamic spatial-hash cell updates).
- **Shock Capture:** Monaghan-Balsara artificial viscosity with shear suppression (`f_i`) on both CPU and CUDA GPU to capture strong planetary impact shocks without excessive angular-momentum transport.
- **Guarded GPU-First Dispatch:** Planned backend, executed backend, device identity, and any fallback reason are persisted explicitly. Large GPU-sized jobs never fall back silently onto the CPU if they exceed safe CPU memory or runtime ceilings.
- **Equations of State:** Tillotson EOS with cold compression energy curves (`u_cold(rho)`) for iron, granite/silicate, and water/ice, plus support for bundled tabulated M-ANEOS and AQUA tables (`data/eos/`).

---

## 3. Post-Impact Remnant, Disk & Conservation Diagnostics

Every completed SPH simulation runs through `postprocess/processor.py`:

- **Iterative Gravitational Binding:** Seeds each candidate remnant at the minimum gravitational potential particle (`argmin(phi)`) and iteratively converges bound membership until relative mass change drops below `1e-4`.
- **Planet vs. Bound Disk vs. Fallback Separation:** Within the primary bound system, particles are classified by periapsis and circularized orbital radius relative to the primary planet's surface radius into:
  - **Largest Remnant (Planet)**
  - **Bound Circumplanetary Disk** (reporting disk mass, iron fraction, angular momentum, and target/impactor origin split via `BodyIDs`)
  - **Fallback Ejecta**
  - **Second Largest Remnant** (when present)
  - **Escaping Unbound Material**
- **Honest Conservation Reporting:** Compares `snapshot_0000` and the final snapshot directly from actual particle states to report exact mass closure (`LR + SLR + Disk + Fallback + Escaping == M_snapshot`), linear momentum drift, angular momentum drift, and total energy drift (`K + U_int + W_grav`). Unavailable quantities are reported honestly rather than estimated.

---

## 4. Bundled ML Model Compatibility & Benchmarks

While the primary Sandbox workflow focuses on real physical SPH simulation, the backend retains a scientifically strict ML compatibility layer (`prediction/compatibility.py`) with bundled artifacts (`data/model_artifacts/`) for programmatic API evaluation:

- **Domain Guardrails:** Checks training-domain bounds, units, water content, and pre-impact spin before allowing any prediction. Incompatible properties (such as water-rich worlds passed to dry-planet models) are never silently discarded.
- **Evaluation Results:** Quantitative validation metrics are stored alongside this documentation in [evaluation_results.json](evaluation_results.json) and verified continuously by the automated test suite (`backend/tests/`).

---

## 5. Automated Scientific Verification Suite

Run the full regression suite from `backend/`:

```bash
pytest -v --ignore=tests/test_real_sph_and_redesign.py
```

Covered tests include:
- Hydrostatic equilibrium profile generation and SEAGen mass/momentum closure.
- Earth + Super-Earth role preservation and physical radius scaling.
- Bound circumplanetary disk separation and mass-budget closure.
- Barnes-Hut gravity accuracy, Tillotson cold-energy curves, and M-ANEOS table lookups.
- Startup CPU and RTX 3050 CUDA hardware capability scaling.
- Path confinement security on snapshot post-processing.
- Full end-to-end FastAPI lifecycle and SQLite job persistence.
