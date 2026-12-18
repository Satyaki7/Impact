"""ImpactTrace Unified Command-Line Interface (Section 11).

Shares the exact same scientific services and structured logging as the FastAPI backend.

Subcommands:
  serve                Start the ImpactTrace FastAPI backend server
  templates list       List documented planetary templates
  templates inspect    Show observed properties & modelling assumptions for a template
  planet create        Construct a custom differentiated planet profile
  predict              Run fast ML / catalogue collision prediction (auto-selected model)
  simulate             Run a real multi-core Planetary SPH collision simulation (auto-resolution)
  jobs list            List submitted SPH jobs
  jobs status          Inspect status, logs, snapshots, and results of an SPH job
  experiments list     List saved experiments
  experiments compare  Compare two or more saved experiments
"""

from __future__ import annotations

import argparse
import sys
import time
from uuid import UUID

import h5py
import numpy as np

from impacttrace.collision.engine import build_collision_configuration
from impacttrace.experiments.service import experiment_service
from impacttrace.jobs.manager import job_manager
from impacttrace.logging_config import configure_logging
from impacttrace.normalization.normalizer import normalize_prediction_result
from impacttrace.physics.constants import M_EARTH_KG
from impacttrace.prediction.engine import prediction_engine
from impacttrace.profiles.service import profile_service
from impacttrace.profiles.templates import get_template, list_templates
from impacttrace.schemas.collision import CollisionInputRequest
from impacttrace.schemas.experiment import ExperimentRecord
from impacttrace.schemas.planet import ProfileCreateRequest
from impacttrace.schemas.simulation import JobState, SPHRunRequest


def _cmd_serve(args: argparse.Namespace) -> None:
    """Start the Uvicorn ASGI server hosting the ImpactTrace FastAPI backend.

    Args:
        args: Parsed CLI arguments containing `host`, `port`, and `reload`.
    """
    import uvicorn

    configure_logging(debug=args.debug)
    print(f"Starting ImpactTrace Backend on http://{args.host}:{args.port} (debug={args.debug})")
    uvicorn.run(
        "impacttrace.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="debug" if args.debug else "info",
    )


def _cmd_templates_list(_args: argparse.Namespace) -> None:
    """Print a formatted table of all documented planetary templates to stdout.

    Args:
        _args: Unused CLI namespace.
    """
    print(f"{'ID':16s} {'NAME':34s} {'MASS (M_earth)':>14s} {'Fe%':>6s} {'H2O%':>6s}  CATEGORY")
    print("-" * 96)
    for t in list_templates():
        r = t.request
        print(
            f"{t.template_id:16s} {t.name:34s} {r.mass_earth:14.4f} "
            f"{r.iron_core_fraction*100:5.0f}% {r.water_mass_fraction*100:5.0f}%  {t.category}"
        )


def _cmd_templates_inspect(args: argparse.Namespace) -> None:
    """Print observed properties, model assumptions, and EOS settings for one planet template.

    Args:
        args: Parsed CLI namespace containing `template_id`.
    """
    tpl = get_template(args.template_id)
    if tpl is None:
        print(f"ERROR: Unknown template '{args.template_id}'. Run `templates list`.")
        sys.exit(1)
    prof = profile_service.create_from_template(tpl.template_id)
    print(f"=== {tpl.name} ({tpl.template_id}) [{tpl.category}] ===")
    print(tpl.description)
    print("\nObserved Properties (Literature):")
    for obs in tpl.observed_properties:
        unc = f" ({obs.uncertainty})" if obs.uncertainty else ""
        print(f"  - {obs.name}: {obs.value}{unc}  [{obs.source}]")
    print("\nModelling Assumptions:")
    for a in tpl.modelled_assumptions:
        print(f"  - {a}")
    print("\nDerived Model Interior:")
    print(f"  Mass={prof.total_mass.value:.4f} M_earth, Radius={prof.radius.value/1e3:.1f} km, "
          f"Density={prof.mean_density.value:.0f} kg/m^3, g={prof.surface_gravity.value:.2f} m/s^2, "
          f"v_esc={prof.escape_velocity.value/1e3:.2f} km/s")


def _cmd_planet_create(args: argparse.Namespace) -> None:
    """Construct a custom differentiated planet profile and print its physical summary.

    Args:
        args: Parsed CLI namespace with `name`, `mass`, `iron`, `water`, `spin`, and `woma`.
    """
    sil = round(max(0.0, 1.0 - args.iron - args.water), 6)
    prof = profile_service.create_profile(
        ProfileCreateRequest(
            name=args.name,
            mass_earth=args.mass,
            iron_core_fraction=args.iron,
            silicate_mantle_fraction=sil,
            water_mass_fraction=args.water,
            spin_fraction_critical=args.spin,
            use_woma_solver=args.woma,
        )
    )
    print(f"Created Planet Profile: {prof.name} (id={prof.profile_id})")
    print(f"  Class     : {prof.planet_class}")
    print(f"  Mass      : {prof.total_mass.value:.4f} M_earth")
    print(f"  Radius    : {prof.radius.value/1e3:.1f} km ({prof.radius.derivation})")
    print(f"  Density   : {prof.mean_density.value:.0f} kg/m^3")
    print(f"  Layers    : Fe={prof.iron_core_fraction*100:.1f}%, Silicate={prof.silicate_mantle_fraction*100:.1f}%, H2O={prof.water_mass_fraction*100:.1f}%")
    print(f"  Rotation  : {prof.spin_fraction_critical:.2f} omega_crit")


def _cmd_predict(args: argparse.Namespace) -> None:
    """Run a fast ML or analytic collision prediction between two templates and print outcomes.

    Args:
        args: Parsed CLI namespace with `target`, `impactor`, `speed`, `angle`, and optional `model`.
    """
    tar = profile_service.create_from_template(args.target)
    imp = profile_service.create_from_template(args.impactor)
    cfg = build_collision_configuration(
        CollisionInputRequest(
            speed_value=args.speed,
            speed_unit="v_esc_mut",
            impact_angle_deg=args.angle,
            preferred_model_id=args.model,
        ),
        target=tar,
        impactor=imp,
    )
    raw = prediction_engine.predict(cfg, preferred_model_id=args.model)
    norm = normalize_prediction_result(cfg, raw)
    print("=" * 74)
    print(f"FAST ML / CATALOGUE PREDICTION: {tar.name} + {imp.name}")
    print("=" * 74)
    print(f"  Auto-Selected Model : {norm.provenance.get('model_id')} (method={norm.method.value})")
    print(f"  Applicability       : {norm.applicability_status.value.upper()}")
    print(f"  Predicted Regime    : {norm.collision_regime}")
    if norm.class_probabilities:
        print(f"  Class Probabilities : {norm.class_probabilities}")
    for rem in norm.remnants:
        fe = f"{rem.iron_mass_fraction*100:.1f}%" if rem.iron_mass_fraction is not None else "N/A"
        wat = f", H2O={rem.water_mass_fraction*100:.1f}%" if rem.water_mass_fraction is not None else ""
        ci = f" (90% CI={rem.mass_interval_earth})" if rem.mass_interval_earth else ""
        print(f"  -> {rem.remnant_id}: Mass={rem.mass.value:.5f} M_earth{ci}, Fe={fe}{wat}")
    if norm.debris:
        print(f"  -> Inferred Debris: {norm.debris.total_mass.value:.5f} M_earth (disk_candidate={norm.debris.disk_candidate})")
    print(f"  Diagnostics: mass={norm.diagnostics['mass_budget'].status}, energy={norm.diagnostics['energy_conservation'].status}")


def _cmd_simulate(args: argparse.Namespace) -> None:
    """Submit and monitor a real Planetary SPH simulation from the terminal until completion.

    Args:
        args: Parsed CLI namespace with collision parameters, `fidelity`, `particles`, `mode`, and `save`.
    """
    req = SPHRunRequest(
        experiment_title=args.name or f"{args.target} + {args.impactor} SPH Simulation",
        target_template_id=args.target,
        impactor_template_id=args.impactor,
        speed_v_esc=args.speed,
        impact_angle_deg=args.angle,
        fidelity=args.fidelity,
        n_particles_target=args.particles,
        mode=args.mode,
    )

    preview = job_manager.preview_plan(req)
    plan = preview["plan"]
    print("=" * 78)
    print(f"IMPACTTRACE PLANETARY SPH SIMULATION: {req.experiment_title}")
    print("=" * 78)
    print(f"  Solver            : {plan['solver_label']}")
    print(f"  Auto Resolution   : {plan['total_particles']:,} SPH particles ({plan['n_particles_target']:,} target + {plan['n_particles_impactor']:,} impactor)")
    print(f"  Physical Duration : {plan['duration_hours']} hr ({plan['n_snapshots']} HDF5 snapshots)")
    print(f"  Compute Estimate  : ~{plan['estimated_runtime_seconds']:.0f}s on {plan['cpu_logical_threads']} CPU threads | ~{plan['estimated_storage_mb']} MB disk")
    print("-" * 78)

    job = job_manager.submit_sph_job(req)
    print(f"Submitted Job ID: {job.job_id}")
    last_ev = 0
    while True:
        cur = job_manager.get_job(job.job_id)
        assert cur is not None
        while last_ev < len(cur.events):
            ev = cur.events[last_ev]
            print(f"  [{ev.state.value.upper():14s}] ({ev.progress*100:5.1f}%) {ev.message}")
            last_ev += 1
        if cur.state in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED):
            break
        time.sleep(0.25)

    final_job = job_manager.get_job(job.job_id)
    assert final_job is not None
    if final_job.state != JobState.SUCCEEDED:
        print(f"SIMULATION FAILED: {final_job.error_message}")
        sys.exit(1)

    manifest = final_job.output_manifest
    bundle = final_job.bundle
    print("-" * 78)
    if bundle and manifest:
        print(f"  Snapshots Written : {len(manifest.snapshot_paths)} HDF5 files ({manifest.steps_completed} CFL steps, {manifest.wall_seconds:.1f}s wall)")
        if manifest.relative_energy_drift is not None:
            print(f"  Conservation      : |dE/E0|={manifest.relative_energy_drift:.4e}, |dL/L0|={manifest.relative_angular_momentum_drift:.4e}")
        # Summarize final snapshot particles
        with h5py.File(manifest.snapshot_paths[-1], "r") as f:
            p0 = f["PartType0"]
            rho = p0["Densities"][:]
            temp = p0["Temperatures"][:] if "Temperatures" in p0 else (300.0 + p0["InternalEnergies"][:] / 790.0)
            print(f"  Final Snapshot    : {manifest.snapshot_paths[-1]}")
            print(f"  Final Density     : median={np.median(rho):.0f}, max={np.max(rho):.0f} kg/m^3")
            print(f"  Final Temperature : median={np.median(temp):.0f} K, max={np.max(temp):.0f} K")

    if final_job.result_id:
        res = job_manager.get_result(final_job.result_id)
        if res:
            print(f"\n  EMERGENT POST-IMPACT OUTCOME ({res.collision_regime}):")
            for rem in res.remnants:
                print(
                    f"    -> {rem.remnant_id}: {rem.particle_count} bound particles | "
                    f"Mass={rem.mass.value:.4f} M_earth | Fe={(rem.iron_mass_fraction or 0)*100:.1f}% | "
                    f"Silicate={(rem.silicate_mass_fraction or 0)*100:.1f}%"
                )
            if res.debris:
                print(
                    f"    -> Debris: total={res.debris.total_mass.value:.4f} M_earth "
                    f"(bound={res.debris.bound_mass.value if res.debris.bound_mass else 0:.4f}, "
                    f"escaping={res.debris.unbound_escaping_mass.value if res.debris.unbound_escaping_mass else 0:.4f})"
                )

        if args.save:
            cfg = job_manager.get_config(job.job_id)
            if cfg:
                rec = experiment_service.save_record(
                    ExperimentRecord(
                        title=req.experiment_title,
                        description=f"CLI SPH simulation ({plan['total_particles']} particles)",
                        tags=["sph", plan["solver_id"]],
                        config_hash=cfg.config_hash,
                        configuration=cfg,
                        result=res,
                    )
                )
                print(f"  Saved Experiment ID: {rec.experiment_id}")
    print("=" * 78)


def _cmd_jobs_list(_args: argparse.Namespace) -> None:
    """List persisted and active SPH simulation jobs with their state and progress.

    Args:
        _args: Unused CLI namespace.
    """
    jobs = job_manager.list_jobs()
    if not jobs:
        print("No jobs in current process memory. (Start `serve` to query live server jobs.)")
        return
    for j in jobs:
        print(f"{j.job_id} | {j.state.value:14s} | {j.progress*100:5.1f}% | {j.experiment_title}")


def _cmd_experiments_list(_args: argparse.Namespace) -> None:
    """Print saved experiment records from SQLite with method, regime, and title.

    Args:
        _args: Unused CLI namespace.
    """
    rows = experiment_service.list_experiments(limit=25)
    if not rows:
        print("No saved experiments yet.")
        return
    print(f"{'EXPERIMENT ID':38s} {'METHOD':18s} {'REGIME':24s} TITLE")
    print("-" * 100)
    for r in rows:
        m = r.result.method.value if r.result else "none"
        reg = r.result.collision_regime if r.result else "-"
        print(f"{str(r.experiment_id):38s} {m:18s} {reg:24s} {r.title}")


def _cmd_benchmark(_args: argparse.Namespace) -> None:
    """Run the CPU SPH Solver v2 micro-benchmark suite and persist the hardware scaling profile.

    Args:
        _args: Unused CLI namespace.
    """
    from impacttrace.sph.benchmark import run_hardware_benchmark

    print("Running ImpactTrace Solver v2 empirical hardware micro-benchmark...")
    prof = run_hardware_benchmark(probe_sizes=(1000, 2500, 5000, 8000), steps_per_probe=3, save_cache=True)
    for pt in prof.points:
        print(
            f"  N={pt.n_particles:6,d} | {pt.ms_per_step:7.2f} ms/step | "
            f"HDF5={pt.hdf5_write_ms:5.1f} ms | RSS={pt.rss_mb:5.0f} MB"
        )
    print(
        f"Saved empirical scaling fit: c1={prof.c1_linear:.3e}, c2(N log2 N)={prof.c2_nlogn:.3e}, "
        f"c3(N^2)={prof.c3_quad:.3e} (±{int(prof.fit_rel_uncertainty*100)}% uncertainty)"
    )


def _cmd_experiments_compare(args: argparse.Namespace) -> None:
    """Compare two or more saved experiments by UUID and print aligned physical metrics.

    Args:
        args: Parsed CLI namespace containing `ids` (list of experiment UUID strings).
    """
    ids = [UUID(x) for x in args.ids]
    comp = experiment_service.compare_experiments(ids)
    for row in comp.aligned_metrics:
        print(
            f"{row['title']:28s} | {row['method']:16s} | {str(row['collision_regime']):22s} | "
            f"LR={row['lr_mass_earth']:.4f} M_earth | Debris={row['debris_mass_earth']}"
        )


def main() -> None:
    """Main.
    """
    parser = argparse.ArgumentParser(
        prog="impacttrace",
        description="ImpactTrace Scientific Planetary Collision Simulator CLI",
    )
    parser.add_argument("--debug", action="store_true", help="Enable verbose DEBUG structured logging")
    sub = parser.add_subparsers(dest="command", required=True)

    # serve
    p_serve = sub.add_parser("serve", help="Start the FastAPI scientific backend")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    # templates
    p_tpl = sub.add_parser("templates", help="List or inspect documented planet templates")
    sub_tpl = p_tpl.add_subparsers(dest="tpl_cmd", required=True)
    p_tpl_ls = sub_tpl.add_parser("list", help="List all planet templates")
    p_tpl_ls.set_defaults(func=_cmd_templates_list)
    p_tpl_in = sub_tpl.add_parser("inspect", help="Inspect observations & assumptions for a planet")
    p_tpl_in.add_argument("template_id")
    p_tpl_in.set_defaults(func=_cmd_templates_inspect)

    # planet create
    p_pl = sub.add_parser("planet", help="Create a custom planet profile")
    sub_pl = p_pl.add_subparsers(dest="pl_cmd", required=True)
    p_pl_cr = sub_pl.add_parser("create", help="Build a differentiated planet")
    p_pl_cr.add_argument("--name", required=True)
    p_pl_cr.add_argument("--mass", type=float, required=True, help="Mass in Earth masses")
    p_pl_cr.add_argument("--iron", type=float, default=0.30)
    p_pl_cr.add_argument("--water", type=float, default=0.0)
    p_pl_cr.add_argument("--spin", type=float, default=0.0)
    p_pl_cr.add_argument("--woma", action="store_true", help="Solve hydrostatic structure with WoMa")
    p_pl_cr.set_defaults(func=_cmd_planet_create)

    # predict
    p_pred = sub.add_parser("predict", help="Run fast ML / catalogue collision prediction")
    p_pred.add_argument("--target", default="earth")
    p_pred.add_argument("--impactor", default="theia")
    p_pred.add_argument("--speed", type=float, default=1.15)
    p_pred.add_argument("--angle", type=float, default=45.0)
    p_pred.add_argument("--model", default=None, help="Optional model override (auto-selected by default)")
    p_pred.set_defaults(func=_cmd_predict)

    # simulate
    p_sim = sub.add_parser("simulate", help="Run a real multi-core Planetary SPH collision simulation")
    p_sim.add_argument("--target", default="earth")
    p_sim.add_argument("--impactor", default="theia")
    p_sim.add_argument("--speed", type=float, default=1.15)
    p_sim.add_argument("--angle", type=float, default=45.0)
    p_sim.add_argument("--fidelity", choices=["high", "higher", "research"], default="high")
    p_sim.add_argument("--particles", type=int, default=None, help="Advanced override for target particle count")
    p_sim.add_argument("--mode", choices=["auto_sph", "prepare_bundle_only"], default="auto_sph")
    p_sim.add_argument("--name", default=None)
    p_sim.add_argument("--save", action="store_true", help="Persist simulation result to Experiment Store")
    p_sim.set_defaults(func=_cmd_simulate)

    # jobs
    p_jobs = sub.add_parser("jobs", help="Inspect simulation jobs")
    sub_jobs = p_jobs.add_subparsers(dest="jobs_cmd", required=True)
    p_jobs_ls = sub_jobs.add_parser("list")
    p_jobs_ls.set_defaults(func=_cmd_jobs_list)

    # experiments
    p_exp = sub.add_parser("experiments", help="List or compare saved experiments")
    sub_exp = p_exp.add_subparsers(dest="exp_cmd", required=True)
    p_exp_ls = sub_exp.add_parser("list")
    p_exp_ls.set_defaults(func=_cmd_experiments_list)
    p_exp_cmp = sub_exp.add_parser("compare")
    p_exp_cmp.add_argument("ids", nargs="+")
    p_exp_cmp.set_defaults(func=_cmd_experiments_compare)

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Calibrate empirical SPH Solver v2 hardware scaling")
    p_bench.set_defaults(func=_cmd_benchmark)

    args = parser.parse_args()
    configure_logging(debug=args.debug)
    args.func(args)


if __name__ == "__main__":
    main()
