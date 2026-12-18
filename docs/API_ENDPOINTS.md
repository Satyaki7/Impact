# ImpactTrace API Endpoints Reference

**Purpose:** Document every active `/api/v1/*` REST and SSE endpoint, exact request/response payloads, and error envelopes.  
**Audience:** Frontend developers, API integrators, and automated contract reviewers.  
**Last reviewed:** 2026-12-18

**Base URL (local dev):** `http://localhost:8000/api/v1` (proxied automatically by Vite at `/api/v1`)  
**Interactive Swagger UI:** `http://localhost:8000/docs`  
**Frontend Client Wrapper:** [`frontend/src/api/client.ts`](../frontend/src/api/client.ts)  
**TypeScript Interfaces:** [`frontend/src/types/impacttrace.ts`](../frontend/src/types/impacttrace.ts)

---

## Error Format
All custom backend errors return a structured JSON envelope:
```json
{
  "code": "INVALID_INPUT",
  "message": "Human-readable explanation",
  "field_paths": ["fidelity"],
  "details": {}
}
```
Validation errors from Pydantic return HTTP `422` with FastAPI's `detail` array.

---

## 1. Health & EOS

### `GET /api/v1/health`
Returns backend readiness, registered model counts, and active startup-detected CPU/CUDA compute mode.
```json
{
  "status": "ok",
  "service": "ImpactTrace Scientific Backend",
  "version": "0.1.0",
  "components": 12,
  "models_registered": 6,
  "datasets_registered": 6,
  "compute_backend": "cuda",
  "gpu_detected": true,
  "gpu_name": "NVIDIA GeForce RTX 3050",
  "cuda_available": true,
  "vram_total_gb": 8.0,
  "max_recommended_particles": 1000000
}
```

### `GET /api/v1/system/hardware`
Returns the full startup `HardwareCapabilities` profile (CPU cores, RAM, free disk, NVIDIA GPU name, VRAM total/free, compute capability, and automatic `high` / `higher` / `research` particle budgets).

### `GET /api/v1/eos`
Returns available Equations of State (Tillotson, M-ANEOS Forsterite/Iron/Fe85Si15, AQUA H2O).

---

## 2. Planets & Templates (`routers/bodies.py`)

### `GET /api/v1/templates`
Returns the list of predefined solar-system and exoplanet templates (`earth`, `theia`, `mercury`, `moon`, `mars`, `venus`, `super_earth`, `ocean_world`).

### `POST /api/v1/templates/{template_id}/instantiate?use_woma_solver=true`
Instantiates a template into a full hydrostatic `BodyProfile` + `PlanetVisualizationPayload` (for `Planet3DViewer` & Interior Cutaway).
```json
{
  "profile": {
    "profile_id": "uuid",
    "name": "Earth",
    "total_mass": { "value": 1.0, "unit": "M_earth" },
    "radius": { "value": 6371000.0, "unit": "m" },
    "mean_density": { "value": 5514.0, "unit": "kg/m^3" },
    "iron_core_fraction": 0.325,
    "silicate_mantle_fraction": 0.675,
    "water_mass_fraction": 0.0,
    "layers": [
      { "name": "iron_core", "material": "iron", "mass_fraction": 0.325, "outer_radius_m": 3480000.0, "color_hex": "#b45309" },
      { "name": "silicate_mantle", "material": "silicate", "mass_fraction": 0.675, "outer_radius_m": 6371000.0, "color_hex": "#d97706" }
    ]
  },
  "visualization": {
    "profile_name": "Earth",
    "total_radius_m": 6371000.0,
    "layers": [
      { "name": "iron_core", "normalized_inner_r": 0.0, "normalized_outer_r": 0.546, "color_hex": "#b45309" },
      { "name": "silicate_mantle", "normalized_inner_r": 0.546, "normalized_outer_r": 1.0, "color_hex": "#d97706" }
    ],
    "radial_profile_chart": { "radius_km": [], "density_kg_m3": [], "pressure_gpa": [], "temperature_k": [] }
  }
}
```

### `POST /api/v1/profiles`
Creates a custom differentiated planet.
**Request:**
```json
{
  "name": "Proto-Mercury",
  "mass_earth": 0.18,
  "iron_core_fraction": 0.30,
  "silicate_mantle_fraction": 0.70,
  "water_mass_fraction": 0.0,
  "spin_fraction_critical": 0.0
}
```
**Response:** `{ "profile": BodyProfile, "visualization": PlanetVisualizationPayload }`

### `GET /api/v1/profiles` & `GET /api/v1/profiles/{profile_id}`
Lists or retrieves created profiles in the current session.

---

## 3. Fast ML Predictions (`routers/predictions.py`)

### `GET /api/v1/models`
Lists all registered ML / catalogue / analytic models and dataset cards with domain ranges.

### `POST /api/v1/predictions`
Runs fast collision prediction with automatic model compatibility selection.
**Request:**
```json
{
  "target_profile": { "...BodyProfile..." },
  "impactor_profile": { "...BodyProfile..." },
  "speed_value": 1.15,
  "speed_unit": "v_esc_mut",
  "impact_angle_deg": 45.0,
  "preferred_model_id": null
}
```
**Response:**
```json
{
  "configuration": { "...CollisionConfiguration..." },
  "result": {
    "method": "ml_prediction",
    "collision_regime": "Accretion / Merger",
    "remnants": [{ "remnant_id": "LR", "mass": { "value": 1.04, "unit": "M_earth" }, "iron_mass_fraction": 0.31 }],
    "debris": { "total_mass": { "value": 0.07, "unit": "M_earth" } },
    "provenance": { "model_id": "dou_datasetL_v1" },
    "diagnostics": {},
    "warnings": []
  },
  "visualization": { "render_mode": "ml_schematic", "...CollisionVisualizationPayload..." },
  "all_model_compatibility": []
}
```
> **Important:** Always check `visualization.render_mode === "ml_schematic"` — never label ML outputs as a real SPH simulation!

---

## 4. Real SPH Simulations & 3D Timeline (`routers/jobs.py`)

### `POST /api/v1/simulation-jobs/plan`
Computes the internal CPU resource plan and checks feasibility (used internally before submission; no plan-summary card is shown in the UI).
**Request:** Same payload as `POST /api/v1/simulation-jobs`.  
**Allowed `fidelity` values:** `"high"` (default, 30–36 snapshots), `"higher"` (60–65 snapshots), `"research"` (90+ snapshots). Sending `"quick"` or `"standard"` returns HTTP `422`.

### `POST /api/v1/simulation-jobs` (`202 Accepted`)
Queues an asynchronous multi-core SPH simulation.
**Request:**
```json
{
  "experiment_title": "Earth & Theia Giant Impact",
  "target_profile": { "...BodyProfile..." },
  "impactor_profile": { "...BodyProfile..." },
  "speed_v_esc": 1.05,
  "impact_angle_deg": 45.0,
  "fidelity": "high",
  "atlas_case_id": "CASE-07",
  "atlas_record_version": "1.0.0",
  "mode": "auto_sph"
}
```
**Response:** `SimulationJob` with `job_id`, `state: "queued"`, `progress: 0.0`.

### `GET /api/v1/simulation-jobs`
Lists all persisted simulation jobs (newest first) for the **Simulations** tab.

### `GET /api/v1/jobs/{job_id}`
Polls job state (`queued` → `assigned` → `preparing` → `running` → `postprocessing` → `succeeded` / `failed` / `cancelled`), `progress` (`0.0`–`1.0`), `metadata`, `result` (`NormalizedImpactResult` when succeeded), and `has_timeline: boolean`.

### `GET /api/v1/jobs/{job_id}/events` (SSE)
Optional Server-Sent Events stream emitting `JobEvent` JSON lines in real time.

### `POST /api/v1/jobs/{job_id}/cancel`
Requests graceful cancellation of a running job.

### `GET /api/v1/jobs/{job_id}/timeline`
Returns the full 3D SPH playback payload (for `RealSphTimelineScene`):
```json
{
  "job_id": "uuid",
  "solver_id": "numba_planetary_sph",
  "timeline": {
    "total_particles": 10732,
    "displayed_particles": 3500,
    "material_ids": [200, 200, 201, "..."],
    "body_ids": [0, 0, 1, "..."],
    "scene_scale_m": 25000000.0,
    "frame_count": 34,
    "color_scales": {
      "temperature": { "normalization": "log10", "min_k": 300, "max_k": 25000, "unit": "K" },
      "density": { "normalization": "log10", "min_kg_m3": 100, "max_kg_m3": 14000, "vacuum_threshold_kg_m3": 1.0, "unit": "kg/m³" }
    },
    "target_telemetry": {
      "provenance_available": true,
      "bound_remnant_available": true,
      "provenance_source": "BodyIDs == 0 (target-origin)",
      "series": [
        {
          "frame_index": 0,
          "time_s": 0.0,
          "time_hours": 0.0,
          "target_origin": {
            "t_max_k": 3500.0,
            "t_mean_k": 1850.0,
            "rho_max_kg_m3": 11200.0,
            "rho_mean_kg_m3": 5400.0,
            "contributing_particles": 9600,
            "contributing_mass_earth": 1.0
          },
          "largest_remnant_target_bound": { "...same shape..." }
        }
      ]
    },
    "frames": [
      {
        "frame_index": 0,
        "snapshot_name": "snapshot_0000.hdf5",
        "time_s": 0.0,
        "time_hours": 0.0,
        "positions_m": [[x, y, z], "..."],
        "temperatures_k": [1200.0, "..."],
        "densities_kg_m3": [5500.0, "..."]
      }
    ]
  }
}
```

### `GET /api/v1/jobs/{job_id}/timeline/manifest` & `GET /api/v1/jobs/{job_id}/timeline/frames/{frame_idx}`
Lightweight lazy-loading alternative to `/timeline` for 90+ frame Research Mode simulations: fetch the manifest (including `target_telemetry` and `color_scales`) once, then fetch individual frames on demand.

---

## 5. Impact Atlas (`routers/atlas.py`)

### `GET /api/v1/origins-library/cases?launchable_only=true`
Returns the curated Impact Atlas case studies. Pass `launchable_only=true` (as the UI does) to fetch only the 6 Sandbox-ready interactive cases (`CASE-07`, `CASE-12`, `CASE-03`, `CASE-21`, `CASE-23`, `CASE-20`). Each summary includes `target_name`, `impactor_name`, `target_mass_earth`, `impactor_mass_earth`, `speed_v_esc`, `impact_angle_deg`, `era_label`, `concise_story`, and `what_we_see_today`.

### `GET /api/v1/origins-library/cases/{case_id}/launch-config`
Returns the complete `SimulationRecipe` for an eligible case to pre-populate the Sandbox immediately. Returns HTTP `422` if a case is not sandbox-ready.
