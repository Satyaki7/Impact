# ImpactTrace

**Purpose:** Install, launch, and verify ImpactTrace locally on CPU or NVIDIA CUDA GPU.  
**Audience:** Users, developers, and reviewers setting up a fresh checkout.  
**Last reviewed:** 2026-12-18

**ImpactTrace** is a standalone interactive planetary collision exploration, ML prediction, and Smoothed Particle Hydrodynamics (SPH) simulation platform.

---

## Prerequisites

- **OS:** Windows, macOS, or Linux (**CPU-only** — no GPU/CUDA required)
- **Python:** 3.10 or newer
- **Node.js:** 18 or newer (`npm` included)
- *(Optional)* External **SWIFT** binary for HPC-scale runs — not required; ImpactTrace ships with its own multi-core Numba Planetary SPH v2 solver.

---

## Installation & Quick Start

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd ImpactTrace
```

### 2. Install Backend (Python)
Create a virtual environment and install dependencies from `requirements.txt`:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e ./backend
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ./backend
```

> All required datasets (`PlanetCollisionDataset`, `SHARD`, `Winter ResNet`), compressed M-ANEOS/AQUA EOS tables, and vendored `WoMa`/`SEAGen` modules are bundled inside the repository — no external sibling folders are required.

### 3. Install Frontend (React + TypeScript + Three.js)
```bash
cd frontend
npm install
cd ..
```

---

## Running Locally

Open two terminals in the `ImpactTrace` root directory:

### Terminal 1 — Start the FastAPI Backend (`http://localhost:8000`)
```bash
cd backend
uvicorn impacttrace.api.main:app --reload --port 8000
```
- Interactive OpenAPI / Swagger UI: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/api/v1/health`

### Terminal 2 — Start the Frontend Dev Server (`http://localhost:5173`)
```bash
cd frontend
npm run dev
```
Vite automatically proxies `/api/*` requests to `http://localhost:8000`. Open **`http://localhost:5173`** in your browser.

---

## Quick Smoke Test (30 seconds)

1. Open **`http://localhost:5173`**.
2. Click **Fast ML Estimate** in **Planetary Sandbox** to verify instant collision prediction and 3D schematic rendering.
3. Switch to **Impact Atlas** and click **Explore in Sandbox** on any case study (e.g., *Earth & Theia Giant Impact* or *Mercury Mantle-Stripping Impact*) — notice the target planet, impactor planet, speed, and angle load automatically.
4. Click **Run Physical Simulation** (default **High** fidelity: 30–36 HDF5 snapshots) to run a real CPU SPH simulation and scrub through the 3D particle timeline with live target-body Temperature & Density charts.

### Run Automated Tests
```bash
pip install -e ./backend[dev]
cd backend
pytest -v --ignore=tests/test_real_sph_and_redesign.py
```

### Optional CLI Usage
After installing `./backend`, you can also inspect templates, run predictions, or launch simulations from the terminal:
```bash
impacttrace --help
```

---

## Environment Variables (Optional)

| Variable | Default | Purpose |
|---|---|---|
| `IMPACTTRACE_DATA_DIR` | `./data` | Where SQLite DB, HDF5 simulation snapshots, and caches are stored |
| `IMPACTTRACE_DB_URL` | `sqlite:///./data/impacttrace.db` | SQLAlchemy database URL (SQLite or PostgreSQL) |
| `IMPACTTRACE_SWIFT_BIN` | *(unset)* | Optional path to an external `swift` executable |
| `IMPACTTRACE_EOS_DIR` | `./backend/impacttrace/data/eos` | Override location for M-ANEOS / AQUA EOS tables |
| `IMPACTTRACE_MODELS_DIR` | `./backend/impacttrace/data/model_artifacts` | Override location for bundled ML datasets/weights |

---

## Common Issues & Fixes

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: impacttrace` | Run `pip install -e ./backend` inside your active virtual environment. |
| Port `8000` or `5173` already in use | Stop the other process or pass `--port 8001` (update `frontend/vite.config.ts` proxy if changed). |
| First SPH run feels slow for ~5–8 seconds | Normal — Numba JIT-compiles the SPH/Barnes-Hut kernels once on first call, then caches them. |
| `422 Unprocessable Entity` on fidelity | New requests accept `"high"`, `"higher"`, or `"research"` (`"quick"` and `"standard"` are retired). |
| Frontend cannot reach backend | Confirm FastAPI is running on port `8000` and open the app via Vite (`http://localhost:5173`). |

---

## Project Documentation

- **[System Architecture](docs/ARCHITECTURE.md)** — Technical boundaries, FastAPI router/service layout, SQLite + HDF5 storage, and CPU/CUDA hardware scaling.
- **[How ImpactTrace Works](docs/HOW_IT_WORKS.md)** — Plain-English scientific walkthrough from planet creation to 3D SPH playback.
- **[API Endpoints Reference](docs/API_ENDPOINTS.md)** — Every `/api/v1/*` endpoint, exact request/response JSON shapes, SSE streaming, and timeline frame payloads.
- **[Frontend Developer Guide](docs/FRONTEND_GUIDE.md)** — Complete handoff guide: what to customize, what not to break, Three.js visual direction, and online texture/asset references.
- **[Model Evaluation & Science](docs/MODEL_EVALUATION_AND_SCIENCE.md)** — Held-out ML metrics (`docs/evaluation_results.json`), model cards, dataset hashes, SPH validation, and reproducibility guide.
- **[Demo Script](docs/DEMO_SCRIPT.md)** — 5–7 minute walkthrough for presentations and judging.
