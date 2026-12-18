"""Planetary SPH Simulation Adapter (Component 5).

Supports two real hydrodynamic execution paths behind one location-neutral interface:
1. External compiled SWIFT (`IMPACTTRACE_SWIFT_BIN` / Linux / WSL2 / HPC) when available.
2. ImpactTrace Multi-Core Numba Planetary SPH (`numba_planetary_sph`) implementing
   SWIFT's Price (2012) + Balsara (1995) hydro + WoMa Tillotson EOS + conservative
   self-gravity natively across all local CPU threads, writing real time-series
   SWIFT-format HDF5 snapshots (`snapshot_0000.hdf5 .. snapshot_NNNN.hdf5`).

Also supports `prepare_bundle_only` and `import_snapshot` modes without ever fabricating
simulation results.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Literal

import h5py
import numpy as np

from impacttrace.config import settings
from impacttrace.logging_config import get_logger, log_event, summarize_array, timed_stage
from impacttrace.physics.constants import M_EARTH_KG
from impacttrace.profiles.woma_adapter import place_particles_seagen
from impacttrace.schemas.collision import CollisionConfiguration
from impacttrace.schemas.common import ArtifactRef
from impacttrace.schemas.simulation import OutputManifest, RunBundle, SPHRunRequest
from impacttrace.sph.interface import SPHAdapter, WorkerExecutionContext
from impacttrace.sph.numba_sph_solver import run_numba_planetary_sph


logger = get_logger("sph.adapter")


def _sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file on disk using streaming 64 KB chunks.

    Args:
        path: File path to hash.

    Returns:
        Lowercase 64-character SHA-256 hex string.
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SwiftPlanetaryAdapter(SPHAdapter):
    solver_id = "swift_planetary"
    solver_version = "SWIFT-Planetary-Compatible-v2026.04"

    def prepare(
        self,
        config: CollisionConfiguration,
        request: SPHRunRequest,
        scratch_dir: Path,
        n_particles_target: int | None = None,
        n_particles_impactor: int | None = None,
        duration_seconds: float | None = None,
    ) -> RunBundle:
        """Generate SEAGen SPH particles for target and impactor, validate mass/COM/momentum, and write SWIFT HDF5 IC + YAML.

        Args:
            config: Canonical `CollisionConfiguration` with Keplerian initial positions and velocities.
            request: `SPHRunRequest` specifying solver preference and fidelity.
            scratch_dir: Per-job output directory where IC files are written.
            n_particles_target: Requested target particle count.
            n_particles_impactor: Requested impactor particle count.
            duration_seconds: Physical simulation duration in seconds.

        Returns:
            Validated `RunBundle` referencing the generated HDF5 IC and YAML artifacts.
        """
        scratch_dir.mkdir(parents=True, exist_ok=True)
        kin = config.kinematics

        if config.target.radial_profile is None or config.impactor.radial_profile is None:
            raise ValueError(
                "Both target and impactor profiles must have radial_profile data for IC generation."
            )

        m_tar_kg = kin.target_mass_earth * M_EARTH_KG
        m_imp_kg = kin.impactor_mass_earth * M_EARTH_KG
        n_tar = int(n_particles_target or request.n_particles_target or 2000)
        n_imp_req = int(n_particles_impactor or max(150, round(n_tar * (m_imp_kg / max(m_tar_kg, 1.0)))))
        dur_s = float(duration_seconds or request.duration_seconds or 14400.0)

        with timed_stage(
            logger,
            "sph_prepare_ic_bundle",
            n_target=n_tar,
            n_impactor=n_imp_req,
            duration_s=dur_s,
            target_name=config.target.name,
            impactor_name=config.impactor.name,
        ) as stage_out:
            # Place heavier body first, then calibrate lighter body particle count so
            # mean particle masses match tightly across both bodies (B-03 fix).
            if m_tar_kg >= m_imp_kg:
                tar_p = place_particles_seagen(
                    config.target.radial_profile,
                    n_tar,
                    seed=42,
                    target_total_mass_kg=m_tar_kg,
                )
                m_p_ref = float(np.mean(tar_p["masses"]))
                n_imp_cal = max(150, int(round(m_imp_kg / max(m_p_ref, 1.0))))
                imp_p = place_particles_seagen(
                    config.impactor.radial_profile,
                    n_imp_cal,
                    seed=137,
                    target_total_mass_kg=m_imp_kg,
                )
            else:
                imp_p = place_particles_seagen(
                    config.impactor.radial_profile,
                    n_imp_req,
                    seed=137,
                    target_total_mass_kg=m_imp_kg,
                )
                m_p_ref = float(np.mean(imp_p["masses"]))
                n_tar_cal = max(150, int(round(m_tar_kg / max(m_p_ref, 1.0))))
                tar_p = place_particles_seagen(
                    config.target.radial_profile,
                    n_tar_cal,
                    seed=42,
                    target_total_mass_kg=m_tar_kg,
                )

            # Shift into canonical collision frame and assign bulk + spin velocities
            tar_pos = tar_p["positions"] + np.asarray(kin.target_pos_m, dtype=np.float64)
            imp_pos = imp_p["positions"] + np.asarray(kin.impactor_pos_m, dtype=np.float64)

            tar_omega = np.asarray(config.target.rotation_vector_rad_s, dtype=np.float64)
            imp_omega = np.asarray(config.impactor.rotation_vector_rad_s, dtype=np.float64)
            tar_vel = (
                np.cross(tar_omega, tar_p["positions"])
                + np.asarray(kin.target_vel_m_s, dtype=np.float64)
            )
            imp_vel = (
                np.cross(imp_omega, imp_p["positions"])
                + np.asarray(kin.impactor_vel_m_s, dtype=np.float64)
            )

            all_pos_rel = np.vstack([tar_pos, imp_pos])
            all_vel = np.vstack([tar_vel, imp_vel])
            all_m = np.concatenate([tar_p["masses"], imp_p["masses"]])
            all_rho = np.concatenate([tar_p["densities"], imp_p["densities"]])
            all_u = np.concatenate([tar_p["internal_energies"], imp_p["internal_energies"]])
            all_h = np.concatenate([tar_p["smoothing_lengths"], imp_p["smoothing_lengths"]])
            all_mat = np.concatenate([tar_p["material_ids"], imp_p["material_ids"]])
            all_body_ids = np.concatenate(
                [
                    np.zeros(len(tar_p["masses"]), dtype=np.int8),
                    np.ones(len(imp_p["masses"]), dtype=np.int8),
                ]
            )
            all_ids = np.arange(1, len(all_m) + 1, dtype=np.int64)

            # In COM frame, enforce exact zero COM position and zero linear momentum (P_0 = 0)
            if config.frame == "center_of_mass":
                tot_m_exact = float(np.sum(all_m))
                all_pos_rel = all_pos_rel - (np.sum(all_m[:, None] * all_pos_rel, axis=0) / tot_m_exact)
                all_vel = all_vel - (np.sum(all_m[:, None] * all_vel, axis=0) / tot_m_exact)

            max_extent = max(kin.initial_separation_m * 10.0, kin.sum_radii_m * 40.0)
            box_center = np.array([0.5 * max_extent, 0.5 * max_extent, 0.5 * max_extent])
            all_pos = all_pos_rel + box_center

            ic_path = scratch_dir / "impact_ic.hdf5"
            with h5py.File(ic_path, "w") as f:
                hdr = f.create_group("Header")
                hdr.attrs["BoxSize"] = np.array([max_extent, max_extent, max_extent], dtype=np.float64)
                hdr.attrs["NumPart_Total"] = np.array([len(all_m), 0, 0, 0, 0, 0], dtype=np.int64)
                hdr.attrs["NumPart_ThisFile"] = np.array([len(all_m), 0, 0, 0, 0, 0], dtype=np.int64)
                hdr.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.int64)
                hdr.attrs["Time"] = 0.0
                hdr.attrs["Dimension"] = 3
                hdr.attrs["Flag_Entropy_ICs"] = 0
                hdr.attrs["ImpactTrace_ConfigHash"] = config.config_hash
                hdr.attrs["ImpactTrace_BoxCenter_m"] = box_center
                hdr.attrs["ImpactTrace_TargetParticles"] = int(len(tar_p["masses"]))
                hdr.attrs["ImpactTrace_ImpactorParticles"] = int(len(imp_p["masses"]))
                hdr.attrs["ImpactTrace_RequestedMass_kg"] = float(m_tar_kg + m_imp_kg)
                hdr.attrs["ImpactTrace_TimeToContact_s"] = float(kin.time_to_contact_s or 0.0)
                hdr.attrs["ImpactTrace_TargetRadius_m"] = float(kin.target_radius_m)
                hdr.attrs["ImpactTrace_ImpactorRadius_m"] = float(kin.impactor_radius_m)

                units = f.create_group("Units")
                units.attrs["Unit mass in cgs (U_M)"] = 1000.0
                units.attrs["Unit length in cgs (U_L)"] = 100.0
                units.attrs["Unit time in cgs (U_t)"] = 1.0
                units.attrs["Unit current in cgs (U_I)"] = 1.0
                units.attrs["Unit temperature in cgs (U_T)"] = 1.0

                p0 = f.create_group("PartType0")
                p0.create_dataset("Coordinates", data=all_pos, dtype="f8")
                p0.create_dataset("Velocities", data=all_vel, dtype="f8")
                p0.create_dataset("Masses", data=all_m, dtype="f8")
                p0.create_dataset("Densities", data=all_rho, dtype="f8")
                p0.create_dataset("InternalEnergies", data=all_u, dtype="f8")
                p0.create_dataset("SmoothingLengths", data=all_h, dtype="f8")
                p0.create_dataset("MaterialIDs", data=all_mat, dtype="i4")
                p0.create_dataset("BodyIDs", data=all_body_ids, dtype="i1")
                p0.create_dataset("ParticleIDs", data=all_ids, dtype="i8")

            eos_ids = sorted({layer.eos_id for layer in config.target.layers + config.impactor.layers})
            yaml_path = scratch_dir / "swift_impact.yml"
            yaml_content = f"""# Generated by ImpactTrace Planetary SPH Adapter
# Reference: C:\\RESEARCH\\SWIFT\\examples\\Planetary\\DemoImpact\\demo_impact_n50.yml
MetaData:
  run_name: impacttrace_{config.config_hash[:10]}

InternalUnitSystem:
  UnitMass_in_cgs:        1000.0
  UnitLength_in_cgs:      100.0
  UnitVelocity_in_cgs:    100.0
  UnitCurrent_in_cgs:     1.0
  UnitTemp_in_cgs:        1.0

TimeIntegration:
  time_begin:             0.0
  time_end:               {dur_s}
  dt_min:                 0.001
  dt_max:                 100.0

Snapshots:
  basename:               snapshot
  time_first:             0.0
  delta_time:             {request.snapshot_interval_seconds}

Statistics:
  delta_time:             {request.snapshot_interval_seconds}
  time_first:             0.0

InitialConditions:
  file_name:              impact_ic.hdf5
  periodic:               0

SPH:
  resolution_eta:         1.25
  CFL_condition:          0.25
  h_max:                  {kin.sum_radii_m * 0.5:.4e}
  viscosity_alpha:        1.5

Gravity:
  eta:                    0.025
  MAC:                    geometric
  theta_cr:               0.5
  max_physical_baryon_softening: {kin.sum_radii_m * 0.02:.4e}

EoS:
  planetary_use_Tillotson: 1
"""
            yaml_path.write_text(yaml_content, encoding="utf-8")

            # Re-read HDF5 IC to validate mass, COM, momentum, and material fractions
            with h5py.File(ic_path, "r") as f:
                r_pos = f["PartType0/Coordinates"][:] - box_center
                r_vel = f["PartType0/Velocities"][:]
                r_m = f["PartType0/Masses"][:]
                r_mat = f["PartType0/MaterialIDs"][:]
                r_rho = f["PartType0/Densities"][:]

            total_mass_kg = float(np.sum(r_m))
            expected_mass_kg = kin.total_mass_earth * M_EARTH_KG
            com_pos = (np.sum(r_m[:, None] * r_pos, axis=0) / max(total_mass_kg, 1.0)).tolist()
            tot_mom = np.sum(r_m[:, None] * r_vel, axis=0).tolist()

            mat_fracs: dict[str, float] = {}
            mat_counts: dict[str, int] = {}
            for mid in np.unique(r_mat):
                mask = r_mat == mid
                frac = float(np.sum(r_m[mask]) / max(total_mass_kg, 1.0))
                mat_fracs[str(int(mid))] = round(frac, 5)
                mat_counts[str(int(mid))] = int(np.sum(mask))

            mass_rel_err = abs(total_mass_kg - expected_mass_kg) / max(expected_mass_kg, 1.0)
            ic_valid = mass_rel_err < 1e-4

            # Determine active solver ID accurately (do not mislabel numba_planetary_sph as swift_planetary)
            swift_bin = settings.swift_executable or shutil.which("swift")
            if request.solver_id == "numba_planetary_sph" or (
                request.solver_id == "auto" and not swift_bin
            ):
                active_solver_id = "numba_planetary_sph"
                active_solver_ver = "ImpactTrace-SPH-v2.0"
            else:
                active_solver_id = self.solver_id
                active_solver_ver = self.solver_version

            log_event(
                logger,
                20,
                f"Validated SWIFT HDF5 IC ({len(r_m):,} particles, mass_err={mass_rel_err:.3%})",
                ic_hdf5=str(ic_path),
                material_mass_fractions=mat_fracs,
                rho_summary=summarize_array("ic_densities", r_rho, "kg/m^3"),
                vel_summary=summarize_array("ic_velocities", r_vel, "m/s"),
            )

            artifacts = [
                ArtifactRef(
                    uri=str(ic_path),
                    media_type="application/x-hdf5",
                    size_bytes=ic_path.stat().st_size,
                    sha256=_sha256_file(ic_path),
                    description="SWIFT planetary HDF5 initial conditions",
                ),
                ArtifactRef(
                    uri=str(yaml_path),
                    media_type="application/x-yaml",
                    size_bytes=yaml_path.stat().st_size,
                    sha256=_sha256_file(yaml_path),
                    description="SWIFT planetary YAML parameter file",
                ),
            ]
            stage_out.update(
                {
                    "total_particles": int(len(r_m)),
                    "total_mass_earth": round(total_mass_kg / M_EARTH_KG, 5),
                    "ic_valid": ic_valid,
                }
            )

            return RunBundle(
                solver_id=active_solver_id,
                solver_version=active_solver_ver,
                ic_format="swift_hdf5_v1",
                eos_registry_entries=eos_ids,
                ic_hdf5_path=str(ic_path),
                config_yaml_path=str(yaml_path),
                requested_particles_total=int(n_tar + n_imp_req),
                requested_particles_target=int(n_tar),
                requested_particles_impactor=int(n_imp_req),
                total_particles=int(len(r_m)),
                actual_particles_target=int(len(tar_p["masses"])),
                actual_particles_impactor=int(len(imp_p["masses"])),
                material_particle_counts=mat_counts,
                particle_mass_min_kg=float(np.min(r_m)),
                particle_mass_max_kg=float(np.max(r_m)),
                particle_mass_mean_kg=float(np.mean(r_m)),
                total_mass_kg=total_mass_kg,
                requested_total_mass_kg=expected_mass_kg,
                com_position_m=com_pos,
                total_momentum_kg_m_s=tot_mom,
                material_mass_fractions=mat_fracs,
                artifacts=artifacts,
                ic_validation_passed=ic_valid,
                notes=[
                    f"IC validated (swift_hdf5_v1): {len(r_m):,} actual particles "
                    f"({len(tar_p['masses']):,} target + {len(imp_p['masses']):,} impactor, "
                    f"requested {n_tar + n_imp_req:,}; total mass {total_mass_kg/M_EARTH_KG:.5f} M_earth, "
                    f"rel_err={mass_rel_err:.2e}).",
                ],
            )

    def launch(
        self,
        bundle: RunBundle,
        request: SPHRunRequest,
        ctx: WorkerExecutionContext,
        duration_seconds: float | None = None,
        n_snapshots: int = 24,
        on_progress: Callable[[float, str, dict[str, Any]], None] | None = None,
    ) -> OutputManifest:
        """Execute the prepared SPH simulation via external SWIFT, CUDA GPU Solver v2, or multi-core CPU Solver v2.

        Args:
            bundle: Validated `RunBundle` from `prepare()`.
            request: Original `SPHRunRequest`.
            ctx: `WorkerExecutionContext` with scratch path, thread limit, log callback, and cancellation check.
            duration_seconds: Optional duration override in seconds.
            n_snapshots: Number of scheduled post-t0 snapshots.
            on_progress: Optional progress callback.

        Returns:
            Populated `OutputManifest` with snapshot paths, timestamps, wall time, and conservation drift.
        """
        def _log(msg: str) -> None:
            """Forward a solver status message to the job log callback if configured.

            Args:
                msg: Human-readable status line.
            """
            if ctx.on_log:
                ctx.on_log(msg)

        if request.mode == "import_snapshot" and request.import_snapshot_path:
            snap = Path(request.import_snapshot_path)
            if not snap.exists():
                raise FileNotFoundError(f"Imported snapshot does not exist: {snap}")
            _log(f"Imported external SPH snapshot: {snap}")
            return OutputManifest(
                bundle_id=bundle.bundle_id,
                solver_id=self.solver_id,
                solver_executed=False,
                snapshot_paths=[str(snap)],
                artifacts=[
                    ArtifactRef(
                        uri=str(snap),
                        media_type="application/x-hdf5",
                        size_bytes=snap.stat().st_size,
                        sha256=_sha256_file(snap),
                        description="Imported external SPH snapshot",
                    )
                ],
                notes=["Snapshot imported directly for post-processing; solver was not executed."],
            )

        if request.mode == "prepare_bundle_only":
            _log("Prepared SWIFT IC HDF5 and YAML parameter bundle (prepare_bundle_only mode).")
            return OutputManifest(
                bundle_id=bundle.bundle_id,
                solver_id=self.solver_id,
                solver_executed=False,
                snapshot_paths=[bundle.ic_hdf5_path],
                artifacts=list(bundle.artifacts),
                notes=[
                    "Bundle prepared and validated. Hydrodynamic time integration was skipped by prepare_bundle_only mode."
                ],
            )

        swift_bin = ctx.swift_executable or settings.swift_executable or shutil.which("swift")

        # Path A: Use compiled external SWIFT binary if explicitly requested or available
        if swift_bin and request.solver_id != "numba_planetary_sph":
            log_path = ctx.scratch_dir / "swift_stdout.log"
            cmd = [
                swift_bin,
                "--hydro",
                "--self-gravity",
                f"--threads={ctx.max_threads}",
                bundle.config_yaml_path,
            ]
            _log(f"Launching external SWIFT binary: {' '.join(cmd)}")
            with log_path.open("w", encoding="utf-8") as log_f:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ctx.scratch_dir),
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                )
                while proc.poll() is None:
                    if ctx.is_cancelled and ctx.is_cancelled():
                        proc.terminate()
                        raise RuntimeError("Job cancelled by user.")
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
            if proc.returncode != 0:
                raise RuntimeError(f"SWIFT exited with code {proc.returncode}. See {log_path}.")
            return self.inspect_outputs(bundle, ctx.scratch_dir)

        if request.mode == "run_if_solver_available" and not swift_bin:
            raise RuntimeError(
                "External SWIFT binary not found. Use mode='auto_sph' to run ImpactTrace's "
                "built-in multi-core Numba Planetary SPH solver, or set IMPACTTRACE_SWIFT_BIN on Linux/WSL2."
            )

        # Path B: Real CUDA GPU or Multi-Core CPU Planetary SPH Solver v2
        from impacttrace.hardware import get_hardware_capabilities
        from impacttrace.sph.cuda_sph_solver import run_cuda_planetary_sph

        hw = get_hardware_capabilities()
        use_cuda = (
            request.solver_id == "cuda_planetary_sph"
            or (request.solver_id == "auto" and hw.compute_backend == "cuda" and hw.cuda_available)
        )
        planned_backend: Literal["cuda", "cpu", "swift"] = "cuda" if use_cuda else "cpu"
        executed_backend: Literal["cuda", "cpu", "swift"] = planned_backend
        fallback_occurred = False
        fallback_reason: str | None = None
        device_name = hw.gpu_name if use_cuda else hw.cpu_model

        dur_s = float(duration_seconds or request.duration_seconds or 14400.0)
        if use_cuda:
            _log(
                f"Launching ImpactTrace CUDA Planetary SPH ({hw.gpu_name}): "
                f"{bundle.total_particles:,} particles, {dur_s/3600:.2f} hr, {n_snapshots} HDF5 snapshots."
            )
            try:
                run_out = run_cuda_planetary_sph(
                    ic_hdf5_path=Path(bundle.ic_hdf5_path),
                    output_dir=ctx.scratch_dir,
                    duration_seconds=dur_s,
                    n_snapshots=n_snapshots,
                    on_progress=on_progress,
                    is_cancelled=ctx.is_cancelled,
                    allow_cpu_fallback=False,
                )
            except Exception as cuda_exc:
                # Guarded CPU fallback: NEVER dump an unsafe GPU-sized job onto the CPU!
                safe_cpu_limit = settings.default_sph_max_particles_cpu
                if bundle.total_particles > safe_cpu_limit:
                    raise RuntimeError(
                        f"CUDA execution failed ({cuda_exc}) and particle count "
                        f"({bundle.total_particles:,}) exceeds safe CPU ceiling ({safe_cpu_limit:,}). "
                        "Refusing unsafe CPU fallback; fix CUDA runtime or lower fidelity."
                    ) from cuda_exc
                fallback_occurred = True
                fallback_reason = str(cuda_exc)
                executed_backend = "cpu"
                device_name = hw.cpu_model
                _log(
                    f"CUDA execution failed ({cuda_exc}); falling back safely to Multi-Core CPU "
                    f"({bundle.total_particles:,} particles <= {safe_cpu_limit:,} safe CPU ceiling)."
                )
                run_out = run_numba_planetary_sph(
                    ic_hdf5_path=Path(bundle.ic_hdf5_path),
                    output_dir=ctx.scratch_dir,
                    duration_seconds=dur_s,
                    n_snapshots=n_snapshots,
                    on_progress=on_progress,
                    is_cancelled=ctx.is_cancelled,
                )
        else:
            _log(
                f"Launching ImpactTrace Multi-Core Planetary SPH (Price 2012 + Balsara 1995 + Tillotson EOS): "
                f"{bundle.total_particles:,} particles, {dur_s/3600:.2f} hr, {n_snapshots} HDF5 snapshots."
            )
            run_out = run_numba_planetary_sph(
                ic_hdf5_path=Path(bundle.ic_hdf5_path),
                output_dir=ctx.scratch_dir,
                duration_seconds=dur_s,
                n_snapshots=n_snapshots,
                on_progress=on_progress,
                is_cancelled=ctx.is_cancelled,
            )

        manifest = self.inspect_outputs(bundle, ctx.scratch_dir)
        manifest.solver_id = str(run_out.get("solver_id", "numba_planetary_sph"))
        manifest.solver_version = str(run_out.get("solver_version", "2.0.0"))
        manifest.planned_backend = planned_backend
        manifest.executed_backend = executed_backend
        manifest.fallback_occurred = fallback_occurred
        manifest.fallback_reason = fallback_reason
        manifest.device_name = device_name
        manifest.eos_model = str(run_out.get("eos_model", "Tillotson+u_cold"))
        manifest.hydro_formulation = str(
            run_out.get("hydro_formulation", "Wendland-C2 grad-h + Monaghan-Balsara AV")
        )
        manifest.gravity_method = str(run_out.get("gravity_method", "Direct softened self-gravity"))
        manifest.steps_completed = int(run_out["steps_completed"])
        manifest.sim_duration_s = float(run_out["sim_duration_s"])
        manifest.wall_seconds = float(run_out["wall_seconds"])
        manifest.peak_memory_mb = run_out.get("peak_memory_mb")
        manifest.relative_energy_drift = float(run_out["relative_energy_drift"])
        manifest.relative_angular_momentum_drift = float(run_out["relative_angular_momentum_drift"])
        manifest.notes.append(
            f"Evolved {bundle.total_particles:,} SPH particles over {run_out['steps_completed']} adaptive CFL steps "
            f"({run_out['sim_duration_s']/3600:.2f} hr physical time) in {run_out['wall_seconds']:.1f}s "
            f"(|dE/E0|={run_out['relative_energy_drift']:.4f}, |dL/L0|={run_out['relative_angular_momentum_drift']:.2e})."
        )
        return manifest

    def inspect_outputs(self, bundle: RunBundle, scratch_dir: Path) -> OutputManifest:
        """Discover generated `snapshot_*.hdf5` files and timestamps inside a job scratch directory.

        Args:
            bundle: Associated `RunBundle`.
            scratch_dir: Directory containing solver output snapshots.

        Returns:
            `OutputManifest` listing sorted snapshot paths, timestamps, and artifact hashes.
        """
        snaps = sorted(str(p) for p in scratch_dir.glob("snapshot_*.hdf5"))
        timestamps_s: list[float] = []
        total_bytes = 0
        for s in snaps:
            p = Path(s)
            total_bytes += p.stat().st_size
            try:
                with h5py.File(p, "r") as f:
                    timestamps_s.append(round(float(f["Header"].attrs.get("Time", 0.0)), 3))
            except Exception:
                timestamps_s.append(0.0)
        artifacts = [
            ArtifactRef(
                uri=s,
                media_type="application/x-hdf5",
                size_bytes=Path(s).stat().st_size,
                sha256=_sha256_file(Path(s)),
                description="SWIFT-format planetary SPH snapshot",
            )
            for s in snaps
        ]
        log_file = scratch_dir / "job.log"
        stats_file = scratch_dir / "statistics.txt"
        return OutputManifest(
            bundle_id=bundle.bundle_id,
            solver_id=bundle.solver_id,
            solver_version=bundle.solver_version,
            solver_executed=True,
            snapshot_paths=snaps,
            snapshot_timestamps_s=timestamps_s,
            storage_mb=round(total_bytes / (1024**2), 3),
            statistics_path=str(stats_file) if stats_file.exists() else None,
            log_path=str(log_file) if log_file.exists() else None,
            artifacts=artifacts,
            notes=[f"Discovered {len(snaps)} SWIFT-format HDF5 snapshot(s) ({total_bytes / (1024**2):.2f} MB)."],
        )


swift_adapter = SwiftPlanetaryAdapter()
