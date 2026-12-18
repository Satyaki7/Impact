# How ImpactTrace Works

This guide explains the complete scientific and software lifecycle of a planetary collision experiment in ImpactTrace, from selecting two planets to watching their real hydrodynamic collision unfold in three dimensions.

---

## Step 1: Constructing the Planetary Bodies

Users choose either predefined planetary templates (*Earth*, *Theia*, *The Moon*, *Mars*, *Venus*, *Mercury*, *Water-Rich Ocean World*, *Rocky Super-Earth*) or build custom planets by specifying mass, iron core fraction, water mass fraction, and optional spin.

- ImpactTrace solves a hydrostatic radial interior profile (core, silicate mantle, and optional water layer) using the bundled **WoMa** solver and caches solved profiles for fast reuse.
- When preparing a simulation, the bundled **SEAGen** generator packs equal-mass SPH particles onto concentric stretched equal-area spherical shells matching each layer's radial boundaries and densities.
- Target and impactor particle masses are calibrated globally so both bodies share consistent particle mass, exact total requested mass, and zero spurious center-of-mass drift.

---

## Step 2: Configuring the Collision Trajectory

Given the impact velocity (in multiples of mutual escape velocity) and impact angle (degrees), ImpactTrace's collision engine computes an exact analytical hyperbolic Keplerian approach starting several radii apart.

- Under mutual self-gravity, the two planets curve toward one another and arrive at contact with the exact requested speed and impact parameter.
- Each particle is tagged with its material identifier (iron, silicate, water) and origin body identifier (`BodyIDs`: target vs. impactor) inside a SWIFT-compatible HDF5 initial condition file.

---

## Step 3: Automatic Hardware & Resource Planning

Before execution, the resource planner inspects the active compute backend detected at startup:

- **Fidelity Tiers & Snapshot Cadence:**
  - **High:** 30–36 total snapshots (default ~9,000–10,000 particles on CPU; scales up on CUDA GPU).
  - **Higher:** 60–65 total snapshots with event-adaptive sampling around impact contact.
  - **Research:** 90+ total snapshots over extended post-impact evolution.
- Particle count is scaled automatically to respect available CPU threads, GPU VRAM, host RAM, and disk space without asking the user to tune raw numerical parameters.

---

## Step 4: Running the Planetary SPH Simulation

Submitting an experiment starts an asynchronous background job so the interface stays completely responsive:

- **Hydrodynamics:** Particles evolve under pressure gradients, Monaghan-Balsara artificial viscosity for shock capture, and adaptive Wendland smoothing lengths (`grad-h`).
- **Thermodynamics:** Pressure, sound speed, and temperature are computed from the Tillotson equation of state with cold compression energy curves (or tabulated M-ANEOS tables where configured).
- **Self-Gravity:** Mutual gravitational attraction is computed across all particles using a Barnes-Hut octree on CPU or tiled GPU kernels on CUDA.
- **Live Observability:** Every major stage and snapshot emits structured logs to the backend terminal, a persistent `job.log` file, and a live Server-Sent Events stream shown in both the non-blocking floating hairline progress indicator and the **Solver Logs** tab.

---

## Step 5: Post-Impact Analysis & Conservation Accounting

Once all snapshots are written, ImpactTrace analyzes the final particle state:

- **Remnant & Disk Separation:** Iterative gravitational binding identifies the Largest Remnant (planet), any Second Largest Remnant, Bound Circumplanetary Disk (particles with periapsis outside the primary's surface), Fallback Ejecta, and Unbound Escaping Material.
- **Conservation Diagnostics:** Compares initial and final snapshots to report exact mass closure, linear momentum drift, angular momentum drift, and energy balance honestly from actual particle states.

---

## Step 6: Three-Dimensional Surface-Skin Playback

As soon as the job finishes, the Planetary Sandbox automatically collapses the configuration panel and begins smooth 60-frame-per-second 3D playback:

- **5-Pass WebGL Surface-Skin Pipeline:** Rather than drawing sparse flat dots, ImpactTrace renders all simulated particles as 32-bit floating-point depth sphere impostors, melts packed planetary interiors into a continuous smooth 3D skin via an edge-preserving bilateral blur, maps procedural continents/oceans/craters onto each particle's initial body coordinates, illuminates the surface with directional sunlight and Planckian molten magma glow, and applies half-resolution Gaussian bloom plus crisp ejecta sparks.
- **Visual Modes:** Users can toggle seamlessly between **Materials** (sunlit crust + molten lava), **Temperature** (real blackbody fiery heat scale up to peak shock plasma temperatures), and **Density** (high-contrast compression spectrum from tenuous vapor to dense iron core).
- **Universe Backdrop:** A 360-degree photographic Milky Way skybox wraps around the camera so orbiting in any direction feels like moving through real deep space.
