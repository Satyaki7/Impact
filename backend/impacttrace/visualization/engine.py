"""Component 9: Visualization Data Engine.

Prepares Three.js / React Three Fiber payloads for:
1. Interactive 3D planet interior layers (from Component 2 BodyProfile).
2. Collision trajectories & ML-predicted outcome schematics (explicitly labelled
   as `ml_schematic`, `is_actual_simulation=False`).
3. Real SPH particle snapshot playback (labelled `sph_actual`, `is_actual_simulation=True`).
"""

from __future__ import annotations

import math
from typing import Any

from impacttrace.schemas.collision import CollisionConfiguration
from impacttrace.schemas.common import MethodLabel
from impacttrace.schemas.planet import BodyProfile
from impacttrace.schemas.result import NormalizedImpactResult
from impacttrace.schemas.visualization import (
    CollisionVisualizationPayload,
    PlanetLayerMesh,
    PlanetVisualizationPayload,
    SchematicBodyState,
)


MATERIAL_LEGEND = [
    {"material": "Iron Core", "color_hex": "#d4884d", "mat_ids": "100, 300, 401, 402"},
    {"material": "Silicate Mantle", "color_hex": "#8b6d5c", "mat_ids": "101, 103, 301, 400"},
    {"material": "Water / Ice", "color_hex": "#38bdf8", "mat_ids": "102, 302, 304"},
    {"material": "Atmosphere", "color_hex": "#a5b4fc", "mat_ids": "200"},
    {"material": "Hot Ejecta / Debris", "color_hex": "#f97316", "mat_ids": "unassigned"},
]


def _body_surface_color(iron_frac: float, water_frac: float) -> str:
    """Choose a representative hex surface color for schematic planet rendering based on dominant composition.

    Args:
        profile: `BodyProfile` to style.

    Returns:
        CSS hex color string (blue for water-rich, amber-gray for iron-rich, slate-blue for rocky).
    """
    if water_frac >= 0.05:
        return "#2563eb"
    if iron_frac >= 0.55:
        return "#9a6b4c"
    return "#6b7280"


def build_planet_visualization(profile: BodyProfile) -> PlanetVisualizationPayload:
    """Convert a BodyProfile into Three.js normalized interior shell meshes + chart arrays."""
    total_r = max(float(profile.radius.value), 1.0)
    layer_meshes: list[PlanetLayerMesh] = []
    for layer in profile.layers:
        r_in = float(layer.inner_radius_m or 0.0)
        r_out = float(layer.outer_radius_m or total_r)
        layer_meshes.append(
            PlanetLayerMesh(
                name=layer.name,
                material=layer.material,
                eos_id=layer.eos_id,
                inner_radius_m=r_in,
                outer_radius_m=r_out,
                normalized_inner_r=round(r_in / total_r, 5),
                normalized_outer_r=round(r_out / total_r, 5),
                mass_fraction=layer.mass_fraction,
                color_hex=layer.color_hex or "#888888",
            )
        )

    chart = None
    if profile.radial_profile is not None:
        rp = profile.radial_profile
        # Subsample to <= 120 points for fast Plotly rendering
        step = max(1, len(rp.radii_m) // 120)
        chart = {
            "radius_km": [round(r / 1e3, 2) for r in rp.radii_m[::step]],
            "density_kg_m3": [round(d, 1) for d in rp.density_kg_m3[::step]],
            "pressure_gpa": [round(p / 1e9, 3) for p in rp.pressure_pa[::step]],
            "temperature_k": [round(t, 1) for t in rp.temperature_k[::step]],
        }

    return PlanetVisualizationPayload(
        method=MethodLabel.STRUCTURE_MODEL,
        profile_name=profile.name,
        total_radius_m=total_r,
        scale_units_per_m=1.0 / total_r,
        layers=layer_meshes,
        radial_profile_chart=chart,
    )


def build_collision_visualization(
    config: CollisionConfiguration,
    result: NormalizedImpactResult,
    sph_particles: dict[str, Any] | None = None,
) -> CollisionVisualizationPayload:
    """Build a Three.js scene payload that clearly distinguishes ML schematics from actual SPH."""
    kin = config.kinematics
    # Scale scene so target radius ~ 1.0 Three.js unit
    scale_m = max(kin.target_radius_m, 1.0)
    scale_km_per_unit = scale_m / 1e3

    r_tar_s = kin.target_radius_m / scale_m
    r_imp_s = kin.impactor_radius_m / scale_m
    b_offset = kin.impact_parameter_b * (r_tar_s + r_imp_s)
    start_x = max(5.5, (r_tar_s + r_imp_s) * 3.0)

    initial_bodies = [
        SchematicBodyState(
            body_id="target",
            label=config.target.name,
            radius_scene=round(r_tar_s, 4),
            position_scene=[-start_x * 0.25, -b_offset * 0.25, 0.0],
            velocity_scene=[0.4, 0.0, 0.0],
            iron_fraction=config.target.iron_core_fraction,
            water_fraction=config.target.water_mass_fraction,
            color_hex=_body_surface_color(
                config.target.iron_core_fraction, config.target.water_mass_fraction
            ),
            mass_earth=kin.target_mass_earth,
        ),
        SchematicBodyState(
            body_id="impactor",
            label=config.impactor.name,
            radius_scene=round(r_imp_s, 4),
            position_scene=[start_x * 0.75, b_offset * 0.75, 0.0],
            velocity_scene=[-1.2, 0.0, 0.0],
            iron_fraction=config.impactor.iron_core_fraction,
            water_fraction=config.impactor.water_mass_fraction,
            color_hex=_body_surface_color(
                config.impactor.iron_core_fraction, config.impactor.water_mass_fraction
            ),
            mass_earth=kin.impactor_mass_earth,
        ),
    ]

    # Sample pre-impact approach trajectories
    t_vals = [i / 20.0 for i in range(21)]
    tar_traj = [
        [round(-start_x * 0.25 * (1.0 - t), 4), round(-b_offset * 0.25, 4), 0.0]
        for t in t_vals
    ]
    imp_traj = [
        [round(start_x * 0.75 * (1.0 - t), 4), round(b_offset * 0.75, 4), 0.0]
        for t in t_vals
    ]

    # Post-impact schematic remnant layout
    post_bodies: list[SchematicBodyState] = []
    for idx, rem in enumerate(result.remnants):
        r_m = rem.estimated_radius.value if rem.estimated_radius else kin.target_radius_m * 0.8
        r_s = max(0.18, r_m / scale_m)
        fe = rem.iron_mass_fraction if rem.iron_mass_fraction is not None else 0.30
        wat = rem.water_mass_fraction or 0.0
        if idx == 0:
            pos = [0.0, 0.0, 0.0] if len(result.remnants) == 1 else [-1.6, -0.35, 0.0]
            vel = [0.0, 0.0, 0.0] if len(result.remnants) == 1 else [-0.3, -0.1, 0.0]
        else:
            angle_rad = math.radians(max(15.0, kin.impact_angle_deg * 0.6))
            pos = [2.8 * math.cos(angle_rad), 2.4 * math.sin(angle_rad), 0.15]
            vel = [0.8 * math.cos(angle_rad), 0.6 * math.sin(angle_rad), 0.0]
        post_bodies.append(
            SchematicBodyState(
                body_id=rem.remnant_id,
                label=rem.label,
                radius_scene=round(r_s, 4),
                position_scene=[round(c, 4) for c in pos],
                velocity_scene=[round(c, 4) for c in vel],
                iron_fraction=fe,
                water_fraction=wat,
                color_hex=_body_surface_color(fe, wat),
                mass_earth=rem.mass.value,
            )
        )

    debris_mass = result.debris.total_mass.value if result.debris else 0.0
    debris_frac = max(0.0, min(1.0, debris_mass / max(kin.total_mass_earth, 1e-12)))
    debris_count = int(min(1800, max(80 if debris_frac > 0.005 else 0, debris_frac * 1800)))

    is_actual = sph_particles is not None and result.method == MethodLabel.SPH_POSTPROCESSED
    render_mode = "sph_actual" if is_actual else "ml_schematic"
    badge = (
        "ACTUAL SPH PARTICLE SNAPSHOT"
        if is_actual
        else f"SCHEMATIC VISUALIZATION ({result.method.value.upper()} PREDICTION)"
    )
    disclaimer = (
        "Particle positions and material IDs are loaded directly from an HDF5 SPH snapshot."
        if is_actual
        else "Procedural 3D schematic constructed from scalar predicted remnant masses and compositions; "
        "NOT a hydrodynamic SPH particle simulation."
    )

    return CollisionVisualizationPayload(
        render_mode=render_mode,
        is_actual_simulation=is_actual,
        evidence_badge=badge,
        evidence_disclaimer=disclaimer,
        method=MethodLabel.SPH_POSTPROCESSED if is_actual else MethodLabel.SCHEMATIC,
        frame=config.frame,
        scale_km_per_scene_unit=round(scale_km_per_unit, 2),
        collision_regime=result.collision_regime,
        initial_bodies=initial_bodies,
        post_impact_bodies=post_bodies,
        trajectory_points={"target": tar_traj, "impactor": imp_traj},
        debris_cloud_seed=int(config.config_hash[:8], 16) % 100000,
        debris_particle_count=debris_count,
        debris_mass_fraction=round(debris_frac, 4),
        debris_disk_candidate=bool(result.debris.disk_candidate) if result.debris else False,
        sph_particles=sph_particles,
        material_legend=MATERIAL_LEGEND,
        provenance=result.provenance,
    )
