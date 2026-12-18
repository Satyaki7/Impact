# ImpactTrace System Architecture

**Purpose:** Document ImpactTrace's technical boundaries, FastAPI service layer, async SPH worker lifecycle, storage model, and CPU/CUDA compute scaling.  
**Audience:** Software engineers, contributors, and technical reviewers.  
**Last reviewed:** 2026-12-18

---

## 1. System Boundaries & Deployment Shape

ImpactTrace is a **self-contained, single-repository scientific web application** (**Implemented**):

- **Frontend (`frontend/`):** React 18 + TypeScript + Vite SPA using Three.js / React Three Fiber (`@react-three/fiber`, `@react-three/drei`) for 3D planet interiors, ML schematics, and real HDF5 particle playback. Proxies `/api/*` to FastAPI in development.
- **Backend (`backend/impacttrace/`):** FastAPI REST + Server-Sent Events (SSE) service with domain-split routers, Pydantic v2 contracts, SQLAlchemy/SQLite persistence, bundled ML datasets/checkpoints, compressed M-ANEOS/AQUA EOS tables, vendored `WoMa`/`SEAGen` modules, and an in-tree Numba CPU + CUDA GPU Planetary SPH solver.
- **External Solver (**Optional**):** An external compiled `SWIFT` executable may be configured via `IMPACTTRACE_SWIFT_BIN`, but is not required for local CPU or CUDA execution.

```mermaid
flowchart TB
    subgraph Client["Browser Client (React + TypeScript + Three.js)"]
        SB["Planetary Sandbox"]
        IA["Impact Atlas"]
        SIM["Simulations History & Playback"]
    end

    subgraph API["FastAPI /api/v1 (api/routers/)"]
        HW["Startup Hardware Probe\n(hardware.py)"]
        R1["health.py / bodies.py / atlas.py"]
        R2["predictions.py"]
        R3["jobs.py (REST + SSE) / experiments.py"]
    end

    subgraph Services["Domain Services (impacttrace/)"]
        PROF["profiles/ (WoMa + SEAGen)"]
        COLL["collision/ (Keplerian Geometry)"]
        PRED["prediction/ (Compatibility + Dou / SHARD / Winter / collresolve)"]
        PLAN["sph/resolution.py (CPU & CUDA Resource Planner)"]
        JM["jobs/manager.py (ThreadPoolExecutor)"]
        SPH["sph/ (Numba CPU v2 | Numba CUDA | Optional SWIFT)"]
        POST["postprocess/ + visualization/telemetry.py"]
    end

    subgraph Persistence["Local Storage (data/)"]
        SQL[("SQLite DB\n(experiments, simulation_jobs)")]
        H5[("HDF5 Snapshots\n(data/jobs/<uuid>/snapshot_*.hdf5)")]
    end

    Client <-->|JSON / SSE| API
    HW --> PLAN
    R1 --> PROF
    R2 --> COLL --> PRED
    R3 --> JM --> PLAN --> PROF --> SPH
    SPH --> H5
    SPH --> POST
    POST --> SQL
    JM <--> SQL
    H5 --> JM
```

---

## 2. Backend Layering & Router Map

Routes are strictly separated from scientific computation (**Implemented**):

| Router Module | Prefix / Endpoints | Backing Service |
|---|---|---|
| [`api/routers/health.py`](../backend/impacttrace/api/routers/health.py) | `GET /health`, `/system/hardware`, `/eos` | `hardware.py`, `prediction_engine`, `eos_registry` |
| [`api/routers/bodies.py`](../backend/impacttrace/api/routers/bodies.py) | `GET/POST /templates*`, `/profiles*` | `profile_service`, `visualization/engine.py` |
| [`api/routers/predictions.py`](../backend/impacttrace/api/routers/predictions.py) | `GET /models`, `POST /collisions/validate`, `/predictions` | `collision/engine.py`, `prediction_engine`, `normalizer.py` |
| [`api/routers/jobs.py`](../backend/impacttrace/api/routers/jobs.py) | `POST /simulation-jobs/plan`, `GET/POST /simulation-jobs`, `GET /jobs/{id}*`, `POST /postprocess/snapshot` | `job_manager`, `postprocess/processor.py` |
| [`api/routers/experiments.py`](../backend/impacttrace/api/routers/experiments.py) | `GET/POST /experiments*`, `/experiments/compare` | `experiment_service` |
| [`api/routers/atlas.py`](../backend/impacttrace/api/routers/atlas.py) | `GET /origins-library/cases*` | `impact_atlas_service` |

---

## 3. Startup Hardware Probe & CPU / CUDA Execution Model

At application startup (`create_app()` in [`api/main.py`](../backend/impacttrace/api/main.py)), [`hardware.py`](../backend/impacttrace/hardware.py) probes the host machine once and caches a `HardwareCapabilities` profile (**Implemented**):

1. **NVIDIA CUDA GPU Path (**Implemented**, hardware-dependent):** Probes `numba.cuda.is_available()`, `cupy`, and `nvidia-smi`. When CUDA is active, sets `compute_backend = "cuda"`, routes SPH jobs to [`cuda_sph_solver.py`](../backend/impacttrace/sph/cuda_sph_solver.py), keeps particle state resident in GPU VRAM, and transfers to host RAM only at scheduled HDF5 snapshot times.
2. **Multi-Core CPU Path (**Implemented**, default on CPU-only machines):** Inspects CPU model, physical cores, logical threads, clock frequency (`psutil.cpu_freq()`), available RAM, and free disk. Automatically configures `numba.set_num_threads(max(1, logical_threads - 1))` on 4+ thread CPUs and uses [`numba_sph_solver.py`](../backend/impacttrace/sph/numba_sph_solver.py) (Barnes-Hut $O(N \log N)$ gravity + spatial-hash Wendland $C^2$ `grad-h` SPH).

### VRAM, Host RAM & Disk Scaling Budgets

GPU VRAM budget is modeled at `~240 bytes/particle × 1.6` safety factor (`~384 MB` per 1M particles), reserving `max(0.75 GB, 18% VRAM)` for OS/display and `>= 2 GB` host RAM. Compressed HDF5 snapshots (`lzf`) use `~72 bytes/particle/snapshot`.

| Hardware Profile | High (30–36 snaps) | Higher (60–65 snaps) | Research (90+ snaps) | Validation Status |
|---|---:|---:|---:|---|
| **CPU-Only (8–12 threads, 16 GB RAM)** | ~6,000–12,000 | ~10,000–18,000 | ~15,000–28,000 | **Validated** (empirical CPU planner) |
| **RTX 3050 Laptop (4 GB VRAM, 16 GB RAM)** | ~60,000 | ~175,000 | ~450,000 | **Implemented** (budget math unit-tested; live GPU run pending hardware) |
| **RTX 3050 Desktop (8 GB VRAM, 16+ GB RAM)** | ~120,000 | ~350,000 | 1,000,000 | **Implemented** (budget math unit-tested; live GPU run pending hardware) |

---

## 4. Async Job Worker & Storage Architecture

- **Worker Model (`jobs/manager.py`):** Uses a bounded `ThreadPoolExecutor(max_workers=2)` with cooperative `threading.Event` cancellation so long SPH runs never block FastAPI HTTP/SSE handlers.
- **SQLite Persistence (`experiments/database.py`):** Stores `experiments` (`ExperimentRow`) and `simulation_jobs` (`SimulationJobRow`) in `data/impacttrace.db` (PostgreSQL-compatible via `IMPACTTRACE_DB_URL`). Jobs survive backend restarts.
- **HDF5 Artifacts (`data/jobs/<job_id>/`):** Each simulation writes `ic.hdf5`, `params.yml`, `job.log`, and `snapshot_0000.hdf5`..`snapshot_NNNN.hdf5` containing `Coordinates`, `Velocities`, `Masses`, `Densities`, `Pressures`, `InternalEnergies`, `Temperatures`, `SmoothingLengths`, `SoundSpeeds`, `Potentials`, `MaterialIDs`, and `BodyIDs`.
- **Security Confinement:** `POST /api/v1/postprocess/snapshot` enforces strict path confinement inside `settings.data_dir` and `settings.project_root` (returning HTTP `403` on traversal attempts).
