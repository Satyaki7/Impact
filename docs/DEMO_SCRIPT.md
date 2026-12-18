# ImpactTrace 5–7 Minute Demo Script

**Purpose:** Provide a reliable, reproducible 5–7 minute walkthrough of ImpactTrace's core workflows with backup recovery steps.  
**Audience:** Presenters, teammates, and judges.  
**Last reviewed:** 2026-12-18

---

## Pre-Demo Checklist (2 minutes before)
1. Start backend: `uvicorn impacttrace.api.main:app --port 8000`
2. Start frontend: `cd frontend && npm run dev`
3. Pre-run **one** completed SPH simulation (e.g., *Earth & Theia Giant Impact* at `High` fidelity) so it is already sitting in the **Simulations** tab as a guaranteed instant-playback backup.

---

## Live Walkthrough (6 minutes)

### Minute 0:00 – 1:00 | The Problem & Product Vision
- Open **Planetary Sandbox** (`http://localhost:5173`).
- Explain why planetary collision science needs **both** fast ML prediction (instant parameter exploration) and real CPU SPH simulation (actual particle-level shock heating, tidal stripping, and debris formation).

### Minute 1:00 – 2:00 | Planet Creation & Interior Cutaway
- Show the Target (`Earth`) and Impactor (`Theia`) planets in the 3D viewport.
- Open the **Interiors** inspector tab and toggle **Interior Cutaway: ON/OFF** to show the hydrostatically solved iron core and silicate mantle layers.

### Minute 2:00 – 3:00 | Fast ML Estimate & Scientific Guardrails
- Click **Fast ML Estimate** (~0.1s) to show the predicted collision regime, largest remnant mass, iron fraction, and clearly labeled **ML Schematic**.
- Briefly mention the compatibility engine: ImpactTrace automatically selects the right dataset/model (`Dou et al.`, `SHARD`, `Winter ResNet`, or `collresolve`) and never silently drops unsupported physics like water or spin.

### Minute 3:00 – 4:15 | Impact Atlas (Curated Case Studies)
- Switch to the **Impact Atlas** tab.
- Show the 6 famous collision scenarios (Earth–Moon, Mercury Mantle Stripping, Mars Borealis, Kepler-107c, Super-Mercuries, IVA Iron Core Exposure).
- Click **Explore in Sandbox** on *Mercury Mantle-Stripping Impact* — show that `Proto-Mercury`, `Inner-Disk Embryo`, `2.6 v_esc`, and `32°` load immediately and are ready to simulate.

### Minute 4:15 – 6:00 | Actual SPH Playback & Target-Body Telemetry
- Switch to the **Simulations** tab and open the pre-run Earth–Theia SPH job.
- Play and scrub through the 3D HDF5 particle cloud across **Material**, **Temperature** (fixed 6-stop thermal scale in K), and **Density** (fixed Viridis log scale in kg/m³).
- Highlight the top-left **Live Target-Body Telemetry Chart** tracking Target-origin particles synchronously as you scrub forward and backward.
- Mention that the simulation ran locally on CPU with Barnes-Hut $O(N \log N)$ self-gravity, Wendland $C^2$ `grad-h` SPH, and real energy/angular-momentum conservation diagnostics.
