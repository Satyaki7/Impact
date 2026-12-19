# ImpactTrace API Reference

The FastAPI backend serves interactive OpenAPI documentation at `http://localhost:8000/docs` when running locally. All endpoints below are mounted under `/api/v1`.

---

## 1. System & Hardware Capabilities

| Endpoint | Description |
|---|---|
| `GET /api/v1/health` | Health check returning service status and active compute backend. |
| `GET /api/v1/system/hardware` | Returns detected CPU cores/threads, configured Numba threads, available RAM, free disk space, NVIDIA CUDA GPU presence, VRAM, active compute backend (`cuda` or `cpu`), and per-tier particle budgets (`high`, `higher`, `research`). |
| `GET /api/v1/eos` | Lists registered equations of state (Tillotson, M-ANEOS, AQUA) and material constants. |

---

## 2. Planet Templates & Custom Body Profiles

| Endpoint | Description |
|---|---|
| `GET /api/v1/templates` | Lists all predefined planetary templates (Earth, Theia, Moon, Mars, Venus, Mercury, Water-Rich Ocean World, Rocky Super-Earth). |
| `POST /api/v1/templates/{template_id}/instantiate` | Instantiates a template using the WoMa hydrostatic interior solver and returns the `BodyProfile` plus 3D interior visualization payload. |
| `POST /api/v1/profiles` | Builds a custom planetary body from user-specified mass, iron core fraction, silicate mantle fraction, water mass fraction, and spin fraction. |
| `GET /api/v1/profiles/{profile_id}` | Retrieves a cached or persisted `BodyProfile` by ID. |

---

## 3. Collision Configuration & Resource Planning

| Endpoint | Description |
|---|---|
| `POST /api/v1/collisions/validate` | Validates and computes analytical hyperbolic Keplerian approach kinematics, mutual escape velocity, impact parameter, and initial conditions for a target/impactor pair. |
| `POST /api/v1/simulation-jobs/plan` | Runs the adaptive resource planner for a given collision configuration and fidelity tier (`high`, `higher`, `research`), returning recommended particle counts, expected snapshot count, runtime estimate, memory/storage estimates, and solver label. |

---

## 4. Asynchronous SPH Simulation Jobs & 3D Timelines

| Endpoint | Description |
|---|---|
| `POST /api/v1/simulation-jobs` | Submits an asynchronous Planetary SPH job (`local-cuda-worker-0` on CUDA GPUs or `local-cpu-worker-0` on CPU) and returns the initial job record (`job_id`, `state`, `progress`). |
| `GET /api/v1/simulation-jobs` | Lists all persisted simulation jobs from SQLite (newest first), including status, particle counts, snapshot counts, and solver identifiers. |
| `GET /api/v1/jobs/{job_id}` | Returns full job status, logs, canonical `SimulationMetadata`, post-processed `NormalizedImpactResult`, and `has_timeline` flag. |
| `GET /api/v1/jobs/{job_id}/events` | Server-Sent Events (SSE) stream emitting live progress updates (`state`, `progress`, `message`, `timestamp`) until the job reaches a terminal state (`succeeded`, `failed`, `cancelled`). |
| `POST /api/v1/jobs/{job_id}/cancel` | Requests graceful cancellation of an active or queued simulation job. |
| `GET /api/v1/jobs/{job_id}/timeline` | Returns the stratified 3D playback timeline (up to 12,000 displayed particles per frame) including `material_ids`, `body_ids`, per-frame positions, temperatures, densities, timestamps, and fixed `color_scales`. |
| `GET /api/v1/jobs/{job_id}/timeline/manifest` | Returns lightweight timeline metadata, timestamps, and fixed color scales without full particle arrays. |
| `GET /api/v1/jobs/{job_id}/timeline/frames/{frame_idx}` | Returns a single JSON snapshot frame for on-demand streaming. |
| `GET /api/v1/jobs/{job_id}/timeline/frames/{frame_idx}.bin` | Returns packed binary `Float32Array` particle state buffers for low-overhead streaming of large snapshots. |

---

## 5. Impact Atlas

| Endpoint | Description |
|---|---|
| `GET /api/v1/origins-library/cases` | Lists curated sandbox-ready planetary collision cases with concise summaries and launch recipes. |
| `GET /api/v1/origins-library/cases/{case_id}` | Returns detailed case metadata for a single Impact Atlas entry. |
| `GET /api/v1/origins-library/cases/{case_id}/launch-config` | Resolves a selected Impact Atlas case into exact Target/Impactor body definitions, impact velocity, impact angle, and default fidelity for immediate Sandbox launch. |

---

## 6. Post-Processing, Experiments & Model Compatibility

| Endpoint | Description |
|---|---|
| `POST /api/v1/postprocess/snapshot` | Runs path-confined gravitational binding and remnant/disk analysis on a saved HDF5 snapshot inside the managed `data/` workspace. |
| `GET /api/v1/experiments` | Lists saved experiment records. |
| `POST /api/v1/experiments/compare` | Compares two saved experiments side by side. |
| `GET /api/v1/models` | Lists registered backend prediction models and their domain bounds. |
| `POST /api/v1/predictions` | Backend programmatic prediction endpoint with strict input-domain compatibility checks (rejects silent dropping of water or spin). |
