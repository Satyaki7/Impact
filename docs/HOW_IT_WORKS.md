# How ImpactTrace Works

**Purpose:** Provide a plain-language walkthrough of ImpactTrace's scientific workflow from selecting two planets to viewing a 3D collision simulation.  
**Audience:** Students, researchers, frontend developers, and first-time users. For low-level engineering boundaries and storage schemas, see [ARCHITECTURE.md](ARCHITECTURE.md).  
**Last reviewed:** 2026-12-18

---

## 1. Two Complementary Ways to Explore a Collision

When you pick a Target planet, an Impactor planet, an impact speed (in mutual escape velocities `v_esc`), and an impact angle (`0°` head-on to `75°` grazing), ImpactTrace gives you two clearly separated tools:

1. **Fast ML Estimate (~0.1 seconds — Implemented):**  
   Automatically selects a compatible machine-learning or analytic model to predict the collision regime, surviving remnant masses, and iron/water fractions. Shown as a clearly labeled **3D ML Schematic** — never as a real particle simulation.
2. **Real Physical SPH Simulation (2–15 minutes — Implemented):**  
   Constructs both planets out of thousands of 3D particles representing their iron cores and silicate mantles, simulates gravity and shock hydrodynamics over hours of physical time, saves scientific HDF5 snapshots, and plays back the real evolving particle cloud in 3D with a synchronized **Target-Body Temperature & Density chart**.

---

## 2. Step-by-Step Scientific Pipeline

```mermaid
flowchart LR
    P["1. Planet Profiles\n(Hydrostatic Core + Mantle)"] --> G["2. Keplerian Setup\n(Exact Contact Geometry)"]
    G --> ML["3A. Fast ML Estimate\n(Auto-Selected Model -> ML Schematic)"]
    G --> IC["3B. SEAGen Particle Shells\n(Equal Mass, Zero Momentum)"]
    IC --> SPH["4. SPH Evolution\n(Gravity + Hydro + EOS -> HDF5)"]
    SPH --> POST["5. Remnant Binding &\nTarget-Only Telemetry"]
    POST --> VIZ["6. 3D Particle Playback\n(Material / Temp / Density)"]
```

### Step 1 — Building Realistic Differentiated Planets
Whether you pick a template (`Earth`, `Theia`, `Mercury`, `Mars`, `Super-Earth`, etc.) or create a custom world, ImpactTrace solves a **hydrostatic equilibrium radial profile** ($\frac{dP}{dr} = -\frac{G m(r) \rho}{r^2}$) from center to surface using vendored **WoMa** or an outward Tillotson integrator. You can inspect the resulting core and mantle layers directly in 3D using the **Interior Cutaway: ON/OFF** toggle.

### Step 2 — Exact Keplerian Approach
Instead of placing two planets on straight lines (where gravity would bend them off-target before impact), ImpactTrace backtracks both bodies along an exact **hyperbolic Keplerian orbit** to $2.2(R_1 + R_2)$ separation so they arrive at contact with your exact requested speed and impact angle, preserving your chosen Target and Impactor roles.

### Step 3A — Fast ML Compatibility & Prediction
ImpactTrace checks each planet's mass, iron fraction, water content, and spin against every registered model (`Dou et al. L/C/S`, `SHARD`, `Winter ResNet`, `collresolve`). It **never silently drops** water or spin to force an incompatible model to run — instead it routes to a compatible predictor or reports explicit domain warnings.

### Step 3B — Real Particle Placement & SPH Evolution
For a physical simulation, **SEAGen** packs equal-mass particles onto concentric spherical shells matching each planet's core-mantle boundary, zeroes total center-of-mass momentum, and tags every particle with `BodyIDs` (`0` = Target, `1` = Impactor). The **Planetary SPH Solver v2** then integrates:
- **Self-gravity:** Barnes-Hut $O(N \log N)$ octree on CPU (or CUDA GPU kernels when an NVIDIA GPU is available).
- **Hydrodynamics:** Wendland $C^2$ smoothing kernel with `grad-h` density correction and Monaghan–Balsara shock viscosity.
- **Thermodynamics:** Tillotson EOS with cold-energy curve $u_{\text{cold}}(\rho)$ plus bundled M-ANEOS and AQUA tables.

Output cadence is selected via **High** (30–36 snapshots, default), **Higher** (60–65 snapshots), or **Research** (90+ event-adaptive snapshots). More snapshots improve temporal playback smoothness and analysis detail, not spatial convergence.

### Step 4 — Remnant Identification & Target-Only Telemetry
After the final snapshot is written, the post-processor runs **iterative gravitational binding** to separate the surviving **Largest Remnant**, **Second Remnant**, **Bound Orbiting Disk**, **Fallback**, and **Escaping Debris**, and precomputes Target-origin (`BodyIDs == 0`) Temperature and Density time-series plus fixed global playback color scales for smooth 60 FPS scrubbing in Three.js.

### Step 5 — Impact Atlas Case Studies
The **Impact Atlas** tab curates 6 famous planetary collisions ready to launch directly in the Sandbox (Earth–Moon, Mercury Mantle Stripping, Mars Borealis, Kepler-107c, Super-Mercuries, and IVA Iron Core Exposure). Clicking **Explore in Sandbox** loads that case's exact Target planet, Impactor planet, impact speed, and impact angle immediately.
