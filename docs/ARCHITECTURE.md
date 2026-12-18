# ImpactTrace System Architecture

ImpactTrace is organized as a standalone, decoupled full-stack scientific application: a Python FastAPI backend (`backend/impacttrace/`) paired with a React, TypeScript, and Three.js frontend (`frontend/src/`), with bundled scientific vendor libraries (`vendor/woma`, `vendor/seagen`), equations of state (`data/eos/`), and pretrained model artifacts (`data/model_artifacts/`).

---

## 1. Repository Layout

```text
ImpactTrace/
├── README.md                     # Installation & run instructions
├── requirements.txt              # Python dependencies
├── backend/
│   ├── pyproject.toml            # Package metadata and CLI entry point
│   ├── impacttrace/
│   │   ├── api/                  # FastAPI app factory and modular routers
│   │   ├── cli/                  # Typer CLI interface
│   │   ├── collision/            # Keplerian approach kinematics & collision configs
│   │   ├── experiments/          # SQLite persistence for jobs & experiments
│   │   ├── jobs/                 # Asynchronous worker queue, SSE & HDF5 timeline extraction
│   │   ├── origins/              # Impact Atlas curated sandbox-ready case catalog
│   │   ├── physics/              # Planetary constants, Tillotson/M-ANEOS EOS, diagnostics
│   │   ├── postprocess/          # Gravitational binding, remnant & bound-disk separation
│   │   ├── prediction/           # ML compatibility layer & backend model adapters
│   │   ├── profiles/             # Planet templates & WoMa/SEAGen interior builder
│   │   ├── results/              # Canonical normalized result schemas
│   │   ├── schemas/              # Pydantic request/response contracts
│   │   ├── sph/                  # Numba CPU & CUDA Planetary SPH solvers, SWIFT adapter, planner
│   │   ├── visualization/        # Precomputed snapshot telemetry & scale metadata
│   │   └── hardware.py           # Startup CPU/RAM/disk/CUDA GPU probe
│   └── tests/                    # Automated physics, API, job, and telemetry test suite
├── frontend/
│   ├── public/textures/          # 360° photographic Milky Way skybox panorama
│   └── src/
│       ├── api/                  # Typed HTTP + SSE client
│       ├── components/           # Three.js 3D renderers, planet shaders, cards, legends
│       ├── pages/                # Planetary Sandbox, Impact Atlas, Simulations
│       ├── types/                # Shared TypeScript interfaces
│       └── utils/                # Planet visual specs & thermal/density colormaps
├── data/
│   ├── eos/                      # Compressed M-ANEOS & AQUA equation-of-state tables
│   ├── model_artifacts/          # Bundled ML artifacts (Dou, SHARD, Winter ResNet)
│   └── jobs/                     # Runtime HDF5 snapshots, logs, and SQLite database
├── vendor/
│   ├── woma/                     # Hydrostatic planetary profile solver
│   └── seagen/                   # Stretched equal-area spherical particle placement
└── docs/                         # Architecture, API, science, and frontend documentation
```

---

## 2. Startup Hardware Detection & Compute Routing

At startup, `impacttrace.hardware.detect_hardware_capabilities()` inspects the host machine:

1. **Windows CUDA DLL Bootstrap:** On Windows, registers standard CUDA Toolkit directories (`CUDA_PATH`, `Program Files\NVIDIA GPU Computing Toolkit\CUDA`) and pip-installed `nvidia/*` / `torch/lib` directories via `os.add_dll_directory` before probing CUDA.
2. **GPU & Runtime Probe:** Queries `nvidia-smi` for GPU name and VRAM, then tests `numba.cuda`, `cupy`, and `torch.cuda`.
3. **Automatic Backend Selection:**
   - **CUDA GPU Mode:** When a live CUDA runtime and GPU with sufficient VRAM are detected, sets `compute_backend = "cuda"`, routes jobs to `local-cuda-worker-0`, and scales fidelity particle budgets dynamically using free VRAM, free RAM, and free disk space (up to one million particles on high-VRAM GPUs).
   - **Multi-Core CPU Mode:** When no CUDA runtime is active, configures Numba's worker thread pool (reserving one logical thread for OS and API responsiveness), routes jobs to `local-cpu-worker-0`, and calibrates CPU particle budgets (`High` targets roughly 9,000–10,000 particles on a modern multi-core laptop, scaling upward for `Higher` and `Research`).
   - If an NVIDIA GPU is present via `nvidia-smi` without a Python CUDA runtime installed, startup logs a warning with the exact pip install command required to enable GPU acceleration.

---

## 3. Core Backend Pipeline

```mermaid
flowchart LR
    A[Planet Templates / Custom Creator] --> B[WoMa Hydrostatic Interior + SEAGen Shells]
    B --> C[Keplerian Collision Configuration]
    C --> D[Adaptive Resource Planner]
    D --> E[SWIFT-Format HDF5 Initial Conditions]
    E --> F[Async Job Manager + SSE Stream]
    F --> G[Planetary SPH Solver: CUDA GPU or Numba CPU]
    G --> H[HDF5 Snapshots on Disk]
    H --> I[Post-Processor: Remnants, Bound Disk, Conservation]
    I --> J[SQLite Persistence + Timeline & Binary Frame API]
```

### Key Subsystems
- **Planet Profiles (`profiles/`):** Provides scientifically grounded templates (Earth, Theia, Moon, Mars, Venus, Mercury, Water-Rich Ocean World, Rocky Super-Earth) and custom body creation using WoMa hydrostatic equilibrium profiles and SEAGen equal-mass spherical shell packing.
- **Collision Configuration (`collision/`):** Computes analytical hyperbolic Keplerian approach trajectories so bodies arrive at contact with exact requested velocity and impact angle, zeroing initial center-of-mass linear momentum and preserving target/impactor role ordering.
- **Planetary SPH Solvers (`sph/`):**
  - `numba_sph_solver.py` (Multi-Core CPU): Wendland kernel with Newton-Raphson adaptive smoothing lengths (`grad-h`), 3D spatial-hash neighbor search, Numba-parallel Barnes-Hut octree self-gravity, Monaghan-Balsara artificial viscosity, and Tillotson (with cold energy curve) plus tabulated M-ANEOS equations of state.
  - `cuda_sph_solver.py` (NVIDIA CUDA GPU): 100% GPU-resident Kick-Drift-Kick Leapfrog integration with live on-device CFL timestep reduction, dynamic spatial-hash cell sizing, Newton-Raphson `grad-h`, Balsara shear switch, and mixed-precision FP32/FP64 tiled shared-memory self-gravity (unlocking full FP32 GeForce RTX throughput while maintaining double-precision positions and conservation). Host transfers occur only when writing scheduled HDF5 snapshots.
  - `swift_adapter.py`: Prepares SWIFT-compatible HDF5 initial conditions and enforces GPU-first dispatch with guarded CPU fallback (refusing unsafe CPU fallback when a GPU-sized particle budget exceeds safe CPU limits, and recording planned vs. executed backend and any fallback reason explicitly in metadata).
  - `benchmark.py`: Provides separate empirical CPU and CUDA GPU micro-benchmarks that fit measured step-time scaling curves for the adaptive resource planner instead of using fixed hardware speedup multipliers.
- **Async Job Manager (`jobs/manager.py`):** Persists job metadata and logs in SQLite, streams real-time progress over Server-Sent Events (SSE), and extracts stratified playback timelines (up to 12,000 displayed particles per frame) along with binary `Float32Array` frames.
- **Post-Processing (`postprocess/processor.py`):** Runs iterative gravitational binding seeded at minimum gravitational potential to separate the Largest Remnant, Second Largest Remnant, Bound Circumplanetary Disk, Fallback Ejecta, and Escaping Material, enforcing full mass closure and reporting energy, linear momentum, and angular momentum drift.

---

## 4. Frontend Architecture

The frontend (`frontend/src/`) is a single-page React + TypeScript application organized into three primary workspaces:

1. **Planetary Sandbox (`pages/SandboxPage.tsx`):** Full-screen interactive 3D studio with an auto-collapsible left `Collision Experiment` panel, non-blocking floating hairline progress indicator during simulation runs, automatic transition into 3D SPH playback upon completion, floating glassmorphic cinema timeline dock, and tabbed scientific inspector (`Remnants & Outcome`, `Physics & Conservation`, `Planet Interiors & Evidence`, `Solver Logs`).
2. **Impact Atlas (`pages/ImpactAtlasPage.tsx`):** Curated showcase of sandbox-ready historical planetary collision cases with one-click launch into the Planetary Sandbox.
3. **Simulations (`pages/SimulationsPage.tsx`):** Persistent run archive with status filtering, search, side-by-side run comparison, Sandbox reload, and full 3D Replay playback.
