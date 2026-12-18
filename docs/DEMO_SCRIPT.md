# ImpactTrace Live Demo Walkthrough

Use this guide to demonstrate ImpactTrace end to end in a live presentation.

---

## 1. Start the Application

1. In Terminal 1 (`backend/`):
   ```bash
   uvicorn impacttrace.api.main:app --reload --port 8000
   ```
   Point out the startup hardware probe in the terminal showing automatic detection of either **CUDA GPU Mode** (on NVIDIA RTX hardware) or **Multi-Core CPU Mode** with calibrated particle budgets.
2. In Terminal 2 (`frontend/`):
   ```bash
   npm run dev
   ```
3. Open `http://localhost:5173`.

---

## 2. Planetary Sandbox Setup

1. Show the 360-degree photographic Milky Way skybox and the sunlit 3D Earth + Theia approach preview.
2. Drag to orbit around the planets and click **Interior Cutaway: ON** in the bottom-right corner to inspect the differentiated iron core and silicate mantle layers.
3. Switch the **Impactor Planet** dropdown to *Water-Rich Ocean World*, *Venus*, or *Mars* — or click **+ Custom** to create a custom body — showing how the 3D planet surface, oceans, clouds, craters, and atmosphere update live from physical composition.
4. Return to **Earth** and **Theia**, keep **High (30–36 snaps)** selected, and click **Run Physical Simulation**.

---

## 3. Live Non-Blocking Simulation & Solver Logs

1. While the SPH solver runs, show the floating translucent hairline progress indicator (`SIMULATING XX%` + live particle count and elapsed simulation time) while freely orbiting and zooming the 3D camera around the planets.
2. Point out the live **Solver Logs** tab below the viewport streaming real particle counts, CFL steps, snapshot writes, and peak shock temperatures (`50,000+ K`).

---

## 4. Automatic Full-Width 3D SPH Playback

1. As soon as the simulation finishes, the left configuration panel automatically collapses into a compact **☰ Configure Experiment** button so the 3D collision fills the full screen.
2. Watch the real HDF5 SPH particles collide as sunlit planets deforming and erupting into incandescent molten magma and orbiting debris at 60 FPS (default **`0.5×`** playback speed, switchable between `0.25×`, `0.5×`, and `1×`).
3. Use the floating glassmorphic cinema timeline dock at the bottom to scrub across physical simulation hours (`0h → 1h → 2h → 3h → 4h`) and jump directly to the amber **Impact Contact** marker.
4. Toggle the top-right visualization modes:
   - **Materials:** Sunlit planetary crust, glowing lava fissures, volumetric Gaussian bloom, and fine ejecta sparks.
   - **Temperature:** Real blackbody fiery heat spectrum covering the full `250 K → 60,000+ K` shock plasma range.
   - **Density:** High-contrast compression spectrum distinguishing tenuous vapor, mantle rock, and shock-compressed iron cores.
5. Scroll to the inspector tabs to review **Remnants & Outcome** (Largest Remnant, Bound Disk, Escaping Ejecta) and **Physics & Conservation** (exact mass closure, momentum, and energy balance).

---

## 5. Impact Atlas & Simulations Replay

1. Open **Impact Atlas** to browse curated historical planetary collision scenarios and click **Explore in Sandbox** on any case to load its planets, velocity, and impact angle directly into the Sandbox.
2. Open **Simulations** to show the persistent SQLite run archive, filter or search past runs, compare two runs side by side, or click **Replay** for instant 3D playback with the external physical hour-by-hour scrubber.
