# GPU and CPU SPH Correctness, Capacity, and Performance Plan

## Purpose

Establish whether ImpactTrace’s CUDA solver correctly uses the GPU, whether it can safely simulate more particles than the CPU solver, and whether those additional particles improve scientific resolution while keeping numerical results defensible. This plan is based on the current code paths in `hardware.py`, `sph/resolution.py`, `sph/swift_adapter.py`, `sph/numba_sph_solver.py`, `sph/cuda_sph_solver.py`, and job planning/execution. It describes work to perform; it does not claim that proposed benchmarks or validations have passed.

## Current behavior found in source

1. Hardware detection reports CUDA availability and GPU memory, then computes per-tier particle budgets from VRAM, host RAM, disk, and a GPU-memory scaling factor.
2. The CPU planner chooses particle count by inverting an empirical CPU runtime model for each fidelity mode. The CUDA planner instead uses its tier particle budget.
3. For a CUDA plan, estimated time is currently generated from the CPU runtime model and divided by a fixed factor of 35. This is not a measurement from the selected GPU.
4. The CPU SPH solver uses spatial-hash neighbor search and Barnes–Hut self-gravity above its small-N direct-force threshold. The CUDA gravity kernel uses shared-memory tiling but still sums over all particle pairs, so gravity remains O(N²).
5. The CUDA solver can fall back to the CPU solver when CUDA is unavailable at execution. A GPU-sized plan may therefore reach a CPU solver unless the selected backend, actual backend, and fallback behavior are reconciled and clearly recorded.
6. The GPU code and CPU code are separate numerical implementations. They must be compared as distinct solvers; matching output schema does not establish matching numerical accuracy or performance.

## Goals and non-goals

### Goals

- Verify particle-budget mathematics, units, safety margins, rounding, and body allocation.
- Measure actual CPU and CUDA capacity on named hardware.
- Determine whether a GPU can safely support larger particle counts and whether those counts improve spatial resolution for the studied collision.
- Make the GPU the preferred execution path whenever a supported, usable CUDA GPU is available. CPU execution is the last resort, not a co-equal automatic choice.
- Preserve physical duration, timestep criteria, EOS selection, and output requirements when comparing the same configuration.
- Make planned, requested, actual, and executed particle/backend values explicit and reproducible.
- Prevent silent or unsafe fallback from a GPU plan to a CPU execution.

### Non-goals

- Do not claim CUDA is inherently more scientifically realistic. Higher particle count can improve spatial sampling but does not alone establish convergence or accuracy.
- Do not relax conservation thresholds, alter the physical model, or shorten the physical integration just to improve a speed result.
- Do not promise a particle ceiling based on nominal VRAM alone.

## Phase A — Audit and specify the mathematics

### A1. Create a calculation inventory

For the CPU planner, CUDA budget calculation, initial-condition particle allocation, actual SEAGen output, CPU solver, CUDA solver, snapshot writer, and result diagnostics, record:

- formula and code location;
- input units and data source;
- output unit and rounding;
- assumptions and safety factors;
- whether a value is measured, configured, estimated, or hard-coded;
- which downstream decision consumes it.

Do not treat comments/docstrings as proof that implementation matches the described formula. Trace values through the API request, `SimulationPlan`, job record, IC generation, solver dispatch, HDF5 metadata, and final result.

### A2. Validate particle allocation

Review how tier totals become target and impactor counts. Verify the following properties:

- The requested total and the final allocated total obey the tier budget after minimum-per-body floors and rounding.
- The allocation respects mass ratio and maintains the particle-mass policy required by the IC generator.
- Severe mass ratios are flagged when either body receives too few particles to resolve its layers.
- SEAGen shell packing changes actual particle count as expected and does not bypass the planned cap.
- Explicit particle overrides are validated against the active solver’s real safe limit, not just a nominal setting.
- Storage estimates use actual expected frame count and actual expected particle count.

The planner must never describe a nominal tier target as the actual count. Store separate requested, planned, initial-condition actual, and solver-executed counts.

### A3. Validate resource equations

Replace undocumented constants with named, documented assumptions that can be measured:

- GPU bytes per particle by allocated device array, temporary/work array, hash table, scan/sort buffer, and reduction buffer.
- CPU resident memory per particle and peak temporary memory.
- Host memory needed for loading initial conditions, writing HDF5, post-processing, and browser-independent timeline artifacts.
- GPU memory reserved for display/driver/other workloads.
- Disk bytes per particle per snapshot, measured separately for actual fields and compression.
- Solver runtime model as a function of particle count, step count, neighbor count, gravity method, hardware, and snapshots.

Use current free GPU memory when available, not only total VRAM. If it cannot be queried reliably, lower the safe limit and identify the estimate as conservative. Resource hard caps must be bounded by calculated safe capacity; a minimum floor must never raise a limit above the physical budget.

### A4. Check physical time and numerical timestep math

Confirm that CPU and CUDA use the same requested physical duration and equivalent timestep constraints. For each solver, document the actual timestep formula and the signals controlling it, such as CFL/hydrodynamic, acceleration, and minimum/maximum timestep constraints. Compare timestep sequences and completed step counts for matched cases. Do not infer equal accuracy from matching the requested duration or snapshot count.

## Phase B — Solver-equivalence and kernel validation

### B1. Build small reference problems

Use deterministic synthetic particle configurations where an independent reference is tractable:

- isolated particles and symmetric pairs for sign/direction checks;
- small uniform distributions for density and pressure;
- direct gravity as reference for both GPU tiled gravity and CPU Barnes–Hut;
- two-body orbital tests for force and energy behavior;
- kernel boundary cases for neighbor/hash cell edges and smoothing-length extremes.

Compare CPU and GPU outputs at identical particle positions, masses, EOS/material IDs, smoothing lengths, and timestep. Compare per-particle density, pressure, sound speed, acceleration, potential, internal-energy derivative, and final state. Report absolute and relative errors with clear reference scales; exclude singular/near-zero quantities from misleading relative-error summaries.

### B2. Separate algorithmic differences

The CPU’s Barnes–Hut force is approximate; the CUDA tiled all-pairs force is direct with softening. Therefore:

- compare both against direct gravity at sizes where direct reference is feasible;
- quantify CPU tree error across opening-angle settings;
- verify the CUDA softening convention matches the intended physical model;
- assess GPU O(N²) scaling before advertising large-N capacity;
- decide whether CUDA needs a GPU tree / hierarchical gravity algorithm before high particle tiers are enabled.

For hydrodynamics, compare kernel support, smoothing-length iteration, grad-h treatment, viscosity switches, EOS interpolation and boundary handling. Record any intentional differences and assess their consequences. Do not use one aggregate “GPU agrees” number to conceal component-level mismatch.

### B3. Conservation and stability criteria

For a fixed set of reference collisions, measure mass, center-of-mass linear momentum, angular momentum, kinetic energy, internal energy, and gravitational energy using the same documented accounting convention. Record residual curves over time, not only initial/final values. Establish tolerances from scientific requirements and baseline convergence studies, not from a desired pass rate.

Run timestep sensitivity and particle-resolution studies on representative cases. Verify that increased particle count improves resolved structure or stabilizes relevant outputs; more particles alone are not proof of a better physical answer.

## Phase C — Fair performance and capacity benchmark

### C1. Benchmark matrix

For every available CUDA device and the CPU host, benchmark increasing particle counts that fit both solvers. Include counts in the current application’s actual operating range, plus higher points only when safe. Run all three user fidelity tiers while keeping each tier’s intended physical duration and snapshot cadence fixed.

Each benchmark record must include:

- GPU name, compute capability, total/free VRAM; CPU model/threads; RAM; operating system; driver/runtime/toolchain details;
- solver/backend actually executed, not just requested;
- requested/planned/actual particles per body and total;
- material/EOS, initial conditions hash, configuration hash, physical duration, timestep policy, completed steps and snapshots;
- cold-start time separately from warmed-up solver time;
- stage timings for IC generation, host-to-device transfer, each force/hydro/integration stage, snapshot write, post-processing;
- peak device memory, peak host memory, disk usage, errors and conservation results.

Repeat runs enough times to report median and spread. Run CPU and GPU separately to avoid resource contention. Do not count setup-only jobs as solver performance runs.

### C2. Performance model

Fit separate CPU and GPU runtime models using measured results. Include solver initialization/JIT overhead and snapshot I/O separately. Model gravity and hydro costs separately where profiling permits. Publish uncertainty and the valid calibrated particle-count/hardware range. The planner should warn or decline to extrapolate outside calibrated conditions instead of applying a universal GPU multiplier.

### C3. Determine whether GPU supports “more”

A GPU supports a higher tier only when all are true:

- measured peak VRAM/RAM/disk remain within safe headroom;
- no OOM or driver reset occurs across repeated runs;
- simulation completes with the requested physical time and output;
- numerical checks meet the same scientific acceptance criteria;
- wall-clock time is acceptable for the intended workflow;
- the higher particle count produces a documented resolution benefit for the target observable.

For an RTX 3050 specifically, measure each hardware configuration independently (laptop/desktop memory sizes differ). Do not infer throughput or FP64 performance solely from GPU family or VRAM capacity.

## Phase D — Planner, dispatch, and fallback design

### D1. Planner output

Extend the plan/result metadata to distinguish:

- requested backend and planned backend;
- actual backend and fallback reason;
- device identity and measured/estimated memory budget;
- particle counts requested, planned, generated, and executed;
- runtime estimate source/calibration record and uncertainty;
- limitations caused by unresolved body particle counts or physics support.

Ensure API responses and frontend labels use these fields accurately.

### D2. GPU-first execution and CPU last resort

When hardware detection finds a supported CUDA GPU and its runtime passes an actual execution probe:

1. Select the GPU-optimized solver by default and calculate its particle budget from measured device capacity and calibrated GPU benchmarks.
2. Allocate more particles to the GPU than the CPU only when VRAM, host RAM, disk, runtime, and scientific validation allow it.
3. If the GPU is busy or temporarily short on memory, retry after releasing temporary buffers, choose the next GPU-safe resolution tier, or queue the job. Keep the solver on GPU during these recovery steps.
4. Use CPU only after GPU execution is unavailable or has failed after supported GPU-side recovery. Before falling back, check that CPU can safely finish the job. If not, fail with a clear message and preserve useful artifacts rather than silently starting an impractical CPU run.
5. A post-start GPU failure may resume on CPU only from a validated checkpoint; otherwise record the failure and require an explicit retry. Never report CPU execution as GPU execution.

When no compatible GPU exists, report that CPU is used because no usable GPU was detected. Keep backend and fallback reason visible in planning, queueing, execution, and results. GPU use cannot be guaranteed when hardware or drivers do not expose a usable GPU.

### D3. GPU-first dispatch consistency

Trace `plan_simulation_resources` through job submission, IC generation, solver selection, and persisted metadata. Make usable CUDA the automatic default; CPU should require no-GPU status, GPU failure, or an explicit administrative/debug override. Ensure SWIFT, explicit solver overrides, CUDA plans, and CPU fallback cannot disagree about solver label or resource budget. Add assertions so a GPU plan cannot silently execute with a different backend or particle budget.

## Phase E — GPU optimization for higher throughput and resolution

Prioritize optimizations after stage profiling, targeting more work on GPU and higher throughput at unchanged numerical settings:

1. Reduce transfer and allocation overhead; keep persistent particle state on the GPU across timesteps.
2. Tune block size, memory coalescing, shared-memory access, register use, and kernel launch count on each supported device.
3. Fuse kernels only when it reduces traffic without changing numerical ordering in unacceptable ways.
4. Replace or augment the direct O(N²) GPU gravity kernel with a GPU-optimized hierarchical method if benchmarks show gravity limits particle scaling. Validate it against direct gravity before planner activation.
5. Overlap snapshot I/O with compute using bounded buffers and explicit synchronization; never write arrays while the solver mutates them.
6. Keep CPU Barnes–Hut as a distinct last-resort backend and benchmark its crossover against GPU execution. CPU runtime estimates must not determine GPU particle budgets or GPU runtime estimates.

Do not advertise an optimization as accuracy-neutral until the regression and convergence checks pass.

## Phase F — Regression tests and acceptance gates

### Automated checks

- Unit tests for budget equations, hard caps, body allocation, edge mass ratios, disk/VRAM/RAM boundaries, and invalid measurements.
- Kernel tests against independent small-N references for gravity, density, EOS, and hydro acceleration.
- CPU/GPU matched-state comparison tests with tolerances justified by reference error and floating-point behavior.
- Dispatch/fallback tests proving actual backend and particle plan are persisted correctly.
- Reproducibility checks using fixed configuration hashes and deterministic initial conditions where supported.
- Integration tests for one full collision per fidelity on CPU and one small CUDA-capable run in a separate GPU job.

### Release acceptance

- No fixed GPU speedup is shown as a measured estimate unless the benchmark dataset supports it.
- CUDA particle limits are backed by measured memory use and successful repeated runs on named hardware.
- A usable GPU is selected by default; CPU is used only when no usable GPU is available, GPU recovery fails, or an explicit override requests it.
- CPU fallback cannot unknowingly inherit an unsafe GPU-sized plan and cannot be mislabeled as GPU execution.
- CPU/GPU differences in gravity and hydrodynamics are documented and quantified.
- The more-particles tier improves a selected physical resolution metric and passes conservation/stability requirements.
- Planner estimates are checked against measured wall times for all three modes.
- Frontend and persisted metadata distinguish planned, actual, and fallback execution.

## Deliverables

1. Mathematical audit sheet linking each resource and physical calculation to source, assumptions, units, and validation.
2. CPU/GPU kernel comparison report with reference errors and conservation curves.
3. Hardware benchmark dataset and reproducible benchmark command.
4. Calibrated per-backend resource/runtime planner and safe fallback policy.
5. API/result metadata showing actual execution and particle counts.
6. Tests and documentation for supported hardware, validated particle ranges, known solver differences, and limits.

## Recommended order

Start with phases A and D: verify particle/memory calculations, make usable CUDA the default, and constrain CPU fallback to the last-resort path. Then validate CUDA kernels against small reference problems and benchmark GPU workloads on target hardware. Use GPU measurements—not a fixed CPU-derived speedup—to raise particle tiers and calibrate runtime estimates. If direct all-pairs gravity limits scaling, prioritize a validated GPU hierarchical gravity implementation. Keep CPU execution for machines without a usable GPU or as a guarded recovery path. Accept larger particle tiers only after resource safety, numerical validation, and resolution-benefit gates pass.
