# ImpactTrace

ImpactTrace is a standalone planetary collision simulation and analysis platform combining hydrostatic planetary interior modelling, Smoothed Particle Hydrodynamics (SPH) on multi-core CPU and NVIDIA CUDA GPUs, gravitational remnant and debris-disk analysis, and interactive three-dimensional WebGL playback.

---

## Prerequisites

- **Python** with `pip` and `venv`
- **Node.js** with `npm`
- **Optional (NVIDIA GPU acceleration):** An NVIDIA CUDA-capable GPU (such as an RTX 3050 or higher) with NVIDIA drivers installed

---

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd ImpactTrace
```

### 2. Set up the Python backend environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e backend
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e backend
```

#### Optional: Enable NVIDIA CUDA GPU Acceleration
On machines with an NVIDIA GPU, install the CUDA Python runtime wheels inside the same virtual environment so ImpactTrace automatically switches from multi-core CPU execution to CUDA GPU execution at startup:

```bash
pip install numba-cuda nvidia-cuda-nvcc-cu12 nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12
```

### 3. Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

---

## Running ImpactTrace

Open two terminals from the `ImpactTrace` project root.

### Terminal 1 — Start the FastAPI backend

```bash
cd backend
uvicorn impacttrace.api.main:app --reload --port 8000
```

At startup, ImpactTrace inspects local CPU threads, free RAM, disk space, and NVIDIA CUDA availability, prints a hardware summary in the terminal, and configures particle budgets automatically.

### Terminal 2 — Start the frontend development server

```bash
cd frontend
npm run dev
```

Open **`http://localhost:5173`** in your browser (Vite proxies `/api` requests to `http://localhost:8000`).

---

## Verification & CLI

### Run backend tests

```bash
cd backend
pytest -v --ignore=tests/test_real_sph_and_redesign.py
```

### Build the frontend production bundle

```bash
cd frontend
npm run build
```

### Command-Line Interface

```bash
impacttrace templates
impacttrace run --target earth --impactor theia --speed 1.15 --angle 45 --fidelity high
```

---

## Documentation

| Document | Contents |
|---|---|
| [Architecture Guide](docs/ARCHITECTURE.md) | System components, hardware detection, SPH execution pipeline, and storage |
| [How ImpactTrace Works](docs/HOW_IT_WORKS.md) | End-to-end scientific and computational workflow |
| [API Reference](docs/API_ENDPOINTS.md) | REST endpoints, Server-Sent Events (SSE), and binary timeline payloads |
| [Frontend & Visual Guide](docs/FRONTEND_GUIDE.md) | React/Three.js architecture, surface-skin renderer, colormaps, and UI conventions |
| [Science & Model Evaluation](docs/MODEL_EVALUATION_AND_SCIENCE.md) | Conservation diagnostics, equations of state, remnant analysis, and model evaluation |
| [Live Demo Walkthrough](docs/DEMO_SCRIPT.md) | Guided walkthrough of Planetary Sandbox, Impact Atlas, and Simulations Replay |
