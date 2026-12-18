# Frontend Developer & Visual Design Handoff Guide

**Purpose:** Guide frontend developers on the React/TypeScript/Three.js page structure, protected scientific contracts, visual direction, and approved online asset references.  
**Audience:** Frontend engineers taking over `ImpactTrace/frontend/`.  
**Last reviewed:** 2026-12-18

---

## 1. Tech Stack & Commands

- **Framework:** React 18 + TypeScript + Vite (`frontend/`)
- **3D Engine:** Three.js (`three`), React Three Fiber (`@react-three/fiber`), Drei (`@react-three/drei`)
- **Run dev server:** `cd frontend && npm run dev` → `http://localhost:5173` (proxies `/api` to `http://localhost:8000`)
- **Type-check & production build:** `cd frontend && npm run build` (`tsc -b && vite build`)

---

## 2. Navigation & Page Map (`frontend/src/`)

The app has **3 focused tabs** in [`App.tsx`](../frontend/src/App.tsx):

| Tab | File | Purpose |
|---|---|---|
| **Planetary Sandbox** | `pages/SandboxPage.tsx` | Main interactive studio: pick Target & Impactor planets (or `+ Custom`), adjust impact velocity & angle, choose fidelity (`High` / `Higher` / `Research`), run real SPH simulation or Fast ML Estimate, and inspect 3D results & interiors. |
| **Impact Atlas** | `pages/ImpactAtlasPage.tsx` | Clean card grid of the 6 Sandbox-ready planetary collision case studies. Clicking **Explore in Sandbox** loads that case's exact planets, speed, and angle into Sandbox. |
| **Simulations** | `pages/SimulationsPage.tsx` | History of all SPH simulations (persisted in SQLite) with queue status, particle/snapshot counts, and full 3D playback inspection. |

### Key 3D & Visualization Components (`frontend/src/components/`)

| Component | Purpose |
|---|---|
| `RealSphTimelineScene.tsx` | **Hero 3D SPH Playback** (`PreImpactPreviewScene` + `RealSphTimelineScene`). Renders actual HDF5 particle clouds with Material / Temperature / Density modes, play/pause/scrub controls, fixed color legend, and top-left `LiveTelemetryChart`. |
| `LiveTelemetryChart.tsx` | Compact top-left X–Y SVG chart plotting **Target-body-only** Temperature (K) or Density (kg/m³) vs. Simulation Time (hours), synchronized with forward playback and backward seeking. |
| `Planet3DViewer.tsx` | Interactive 3D planet interior viewer with the **Interior Cutaway: ON/OFF** toggle showing concentric core/mantle/water layers. |
| `Collision3DScene.tsx` | Clearly labeled **ML Schematic** renderer for fast ML predictions (distinct from real SPH playback). |
| `PlanetCard.tsx` | Compact planet summary card (mass, radius, density, composition). |
| `utils/sphColormaps.ts` | Scientific 6-stop Thermal colormap (`#080B24 → #FFF4D6`) and 5-stop Viridis Density colormap (`#440154 → #FDE725`) with log-scale normalization and NaN/vacuum handling. |

---

## 3. What TO Do vs. What NOT to Do

### DO (Freely Redesign & Polish)
- **Elevate the visual aesthetic:** Space backdrop, subtle starfield, rim lighting, cleaner typography, smoother transitions, better responsive layout for desktop and narrower viewports.
- **Upgrade planet visuals:** Replace plain solid spheres with procedural shaders or attributed planet textures (see Section 5 below) for Earth, Moon, Mars, Mercury, Super-Earths, and Ocean Worlds.
- **Polish SPH particle rendering:** Use soft circular/radial `gl_PointCoord` shaders or subtle glow sprites for particles while keeping 60 FPS on integrated graphics.
- **Keep controls clean & intuitive:** The Sandbox sidebar should stay uncluttered — no raw solver knobs, no plan-summary box, no technical step-count text under the progress bar, no decorative architecture pills.

### DO NOT (Protected Scientific Contracts)
1. **Do NOT re-upload unchanged geometry buffers every frame** — `RealSphTimelineScene.tsx` updates persistent `THREE.BufferAttribute` arrays in-place for smooth 60 FPS playback at 90+ frames.
2. **Do NOT show non-sandbox-ready cases or academic jargon** (Category A–E, L1–L4, citations, explicit assumptions) on `ImpactAtlasPage.tsx`.

---

## 4. Visual Design Direction

### Planet Archetypes
| Archetype | Suggested Visual Style |
|---|---|
| **Earth / Rocky Terrestrial** | Deep oceanic/basalt tones or attributed Earth/Mars/Mercury map + crisp cutaway showing warm iron core & silicate mantle |
| **Mercury / Iron-Rich** | Dark charcoal cratered surface, oversized glowing metallic core on cutaway |
| **Moon / Airless** | High-contrast grayscale cratered albedo, no atmosphere halo |
| **Ocean / Water-Rich** | Pale ice-blue surface with subtle specular sheen + distinct blue hydrosphere layer on cutaway |
| **Custom Planet** | Procedural surface tinted by composition (iron vs. silicate vs. water) + exact backend `layers` cutaway |

### Performance Budget
- Target **60 FPS** on integrated graphics at `3,500`–`5,000` display particles.
- Cap `dpr={[1, 2]}` on `<Canvas>`.
- Keep textures modest (**2K max**, lazy-loaded in `frontend/public/assets/planets/`) — avoid bundling 8K TIFF/EXR files.

---

## 5. Approved Online Visual Asset & Three.js References

When adding textures or shader effects, download only from these official sources and record asset credits alongside the asset in `frontend/public/assets/`:

| Resource | Best Use | License / Notes | Link |
|---|---|---|---|
| **NASA 3D Resources** | Mission models & planetary textures | Free under NASA media usage guidelines; check per-item credit | https://science.nasa.gov/3d-resources/ |
| **NASA SVS CGI Moon Kit** | 2K Moon color/bump texture map | Public domain (aesthetic display map, not quantitative science layer) | https://svs.gsfc.nasa.gov/4720/ |
| **Solar System Scope Textures** | 2K equirectangular maps for Earth, Mercury, Mars, Moon, Venus | CC BY 4.0 attribution required; display textures | https://www.solarsystemscope.com/textures/ |
| **NASA/JPL Solar System Simulator Maps** | Representative planetary visual maps | NASA/JPL media guidance; visual reference only | https://space.jpl.nasa.gov/tmaps/ |
| **ambientCG Night Sky HDRI 001** | Subtle dark-space skybox / backdrop | CC0 (Public Domain) | https://ambientcg.com/view?id=NightSkyHDRI001 |
| **OpenGameArt Particle Textures** | Optional soft glow sprite for SPH points | CC0 (verify author credit on page) | https://opengameart.org/content/particle-textures |
| **Three.js Points & Particle Examples** | Reference patterns for GPU point shaders & `BufferGeometry` | MIT (Three.js examples) | https://threejs.org/examples/?q=points |
| **Three.js Particle Examples** | Custom vertex/fragment shaders for soft point clouds | MIT (Three.js examples) | https://threejs.org/examples/?q=particle |
