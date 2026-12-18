/**
 * @file components/PlanetCard.tsx
 * @description Compact physical summary card displaying a planet profile name,
 * mass, radius, bulk density, surface gravity, and core/mantle/water composition.
 */

import { useState } from "react";
import type { BodyProfile, PlanetVisualizationPayload } from "../types/impacttrace";
import { Planet3DViewer } from "./Planet3DViewer";

interface Props {
  roleLabel: string;
  profile: BodyProfile;
  visualization?: PlanetVisualizationPayload | null;
}

export function PlanetCard({ roleLabel, profile, visualization }: Props) {
  const [cutaway, setCutaway] = useState(true);

  const layers =
    visualization?.layers ??
    profile.layers.map((l, idx) => ({
      name: l.name,
      material: l.material,
      eos_id: l.eos_id,
      inner_radius_m: l.inner_radius_m ?? 0,
      outer_radius_m: l.outer_radius_m ?? profile.radius.value,
      normalized_inner_r: (l.inner_radius_m ?? 0) / Math.max(profile.radius.value, 1),
      normalized_outer_r:
        (l.outer_radius_m ?? profile.radius.value * ((idx + 1) / profile.layers.length)) /
        Math.max(profile.radius.value, 1),
      mass_fraction: l.mass_fraction,
      color_hex: l.color_hex ?? "#888888",
    }));

  return (
    <div className="planet-card">
      <div className="planet-card-header">
        <div>
          <div style={{ fontSize: "0.7rem", color: "#38bdf8", textTransform: "uppercase", letterSpacing: "0.08em" }}>
            {roleLabel}
          </div>
          <div style={{ fontWeight: 700, fontSize: "1.02rem" }}>{profile.name}</div>
        </div>
        <button
          className="btn btn-secondary"
          style={{ padding: "0.25rem 0.55rem", fontSize: "0.72rem" }}
          onClick={() => setCutaway((c) => !c)}
        >
          {cutaway ? "Exterior" : "Cutaway"}
        </button>
      </div>

      <Planet3DViewer layers={layers} cutaway={cutaway} height={190} />

      <div style={{ marginTop: "0.65rem" }}>
        <div className="stat-row">
          <span className="stat-label">CLASS</span>
          <span className="stat-value">{profile.planet_class}</span>
        </div>
        <div className="stat-row">
          <span className="stat-label">MASS</span>
          <span className="stat-value">{profile.total_mass.value.toFixed(4)} M⊕</span>
        </div>
        <div className="stat-row">
          <span className="stat-label">RADIUS</span>
          <span className="stat-value">{(profile.radius.value / 1000).toFixed(0)} km</span>
        </div>
        <div className="stat-row">
          <span className="stat-label">MEAN DENSITY</span>
          <span className="stat-value">{profile.mean_density.value.toFixed(0)} kg/m³</span>
        </div>
        <div className="stat-row">
          <span className="stat-label">IRON / SILICATE / H₂O</span>
          <span className="stat-value">
            {(profile.iron_core_fraction * 100).toFixed(0)}% / {(profile.silicate_mantle_fraction * 100).toFixed(0)}% /{" "}
            {(profile.water_mass_fraction * 100).toFixed(0)}%
          </span>
        </div>
        <div className="stat-row">
          <span className="stat-label">ROTATION</span>
          <span className="stat-value">
            {profile.spin_fraction_critical > 0.001
              ? `${(profile.spin_fraction_critical * 100).toFixed(0)}% ω_crit`
              : "Non-rotating"}
          </span>
        </div>
        <div className="stat-row">
          <span className="stat-label">STRUCTURE SOLVER</span>
          <span className="stat-value">{profile.generator.solver || "analytic"}</span>
        </div>
      </div>
    </div>
  );
}
