# Frontend & Visual Design Guide

This document describes the React, TypeScript, and Three.js frontend architecture in `frontend/src/`, including the 3D rendering pipeline, UI layout conventions, and color-map specifications.

---

## 1. Technology Stack & Commands

- **Framework:** React, TypeScript, and Vite (`frontend/`)
- **3D Engine:** Three.js, React Three Fiber, and Drei
- **Development server:** `cd frontend && npm run dev` (`http://localhost:5173`, proxying `/api` to `http://localhost:8000`)
- **Type-check & production build:** `cd frontend && npm run build`

---

## 2. Navigation & Page Structure

The application provides three focused top-level workspaces in [App.tsx](../frontend/src/App.tsx):

| Workspace | File | Purpose |
|---|---|---|
| **Planetary Sandbox** | `pages/SandboxPage.tsx` | Primary 3D collision workspace: select Target and Impactor templates (or create custom planets), configure velocity, impact angle, and fidelity (`High`, `Higher`, `Research`), run real SPH simulations with a non-blocking hairline progress HUD, and inspect 3D results, remnants, conservation diagnostics, interiors, and live solver logs. |
| **Impact Atlas** | `pages/ImpactAtlasPage.tsx` | Curated catalog of sandbox-ready planetary collision cases. Clicking **Explore in Sandbox** loads that case's planets, speed, and impact angle directly into the Sandbox. |
| **Simulations** | `pages/SimulationsPage.tsx` | Persistent SQLite archive of all SPH runs with search, status filtering, side-by-side comparison, Sandbox reload, and full 3D Replay playback. |

---

## 3. Key 3D & Visualization Components

| Component | Responsibility |
|---|---|
| `RealSphTimelineScene.tsx` | Hosts both `PreImpactPreviewScene` (sunlit pre-impact setup with **Interior Cutaway: ON/OFF**) and `RealSphTimelineScene` (60 FPS interpolated SPH playback). Supports `variant="sandbox"` (floating glassmorphic cinema timeline dock) and `variant="replay"` (external physical hour-by-hour scrubber), with playback speeds `0.25×`, `0.5×` (default), and `1×`. |
| `CosmicSphRenderer.tsx` | 5-pass WebGL pipeline: 32-bit float sphere-impostor G-buffer → separable edge-preserving bilateral blur → sunlit crust + Planckian molten magma shading → half-res separable Gaussian bloom → filmic composite + fine ejecta sparks. Includes a single smart Cinematic camera that frames both bodies and active debris while yielding immediately to manual orbit/zoom. |
| `SpaceBackdrop.tsx` | 360-degree photographic Milky Way skybox enclosure (`public/textures/milky_way_skybox.jpg`) locked to the camera origin for seamless deep-space rotation. |
| `SunlitPlanetMesh.tsx` | Procedural 3D sunlit planet shader driven reactively by `utils/planetVisuals.ts` (continents, oceans with tight solar glint, polar ice caps, swirling clouds, craters, and Rayleigh atmospheric limb glow). |
| `Planet3DViewer.tsx` | Interactive 3D planet interior viewer with concentric core, mantle, and water layers. |
| `PlanetCard.tsx` | Summary card displaying planet mass, radius, density, and composition. |
| `utils/sphColormaps.ts` | Fixed per-simulation color scales for **Temperature** (real blackbody fiery heat: `#0A0E26 → #5C0A14 → #C81D11 → #F46010 → #FFBA24 → #FFF07C → #FFFFFF`, scaled dynamically up to full simulation peak `60,000+ K`) and **Density** (high-contrast compression spectrum: `#1B0642 → #1E40AF → #06B6D4 → #10B981 → #FACC15 → #FF2E63` across `50 – 14,000+ kg/m³`). |

---

## 4. UI & UX Design Conventions

- **Auto-Collapsible Experiment Rail:** In `SandboxPage.tsx`, the left `Collision Experiment` card includes a `‹ Hide` toggle and automatically collapses to a `☰ Configure Experiment` button (positioned cleanly below the top-left `Planetary Sandbox` header) when a simulation completes, giving 100% full-width space to the 3D collision.
- **Non-Blocking Simulation Progress:** While an SPH job runs, a translucent floating hairline progress bar (`pointer-events: none`) displays live stage, percentage, particle count, and solver status without blocking 3D camera movement or hiding **Solver Logs**.
- **In-Place Buffer Updates:** `CosmicSphRenderer.tsx` allocates persistent GPU `Float32Array` buffers and updates vertex attributes in-place on interpolated frames to sustain 60 FPS playback without WebGL buffer churn.
- **Clean Scientific Separation:** `Materials`, `Temperature`, and `Density` share consistent per-simulation scales (never frame-by-frame autoscaling) and display a compact physical legend in the bottom-left corner when `Temperature` or `Density` is active.
