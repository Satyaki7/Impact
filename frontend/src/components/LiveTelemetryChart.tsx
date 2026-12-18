/**
 * @file components/LiveTelemetryChart.tsx
 * @description Synchronized top-left SVG X-Y telemetry chart plotting Target-body-only
 * Temperature (K) or Density (kg/m^3) vs. Simulation Time (hours). Supports forward
 * playback, pause, backward seeking, and Target-origin vs. Target-bound-remnant modes.
 */

import { useMemo } from "react";
import type {
  SphColorScales,
  TargetPopulationMetrics,
  TargetTelemetryBundle,
} from "../types/impacttrace";
import {
  DENSITY_STOPS,
  TEMPERATURE_STOPS,
  buildCssGradient,
  buildLogTicks,
  formatScientificCompact,
} from "../utils/sphColormaps";

export type ChartQuantity = "temperature" | "density";
export type ChartStat = "max" | "mean";
export type TargetPopulationMode = "target_origin" | "largest_remnant_target_bound";

interface LiveTelemetryChartProps {
  telemetry: TargetTelemetryBundle | null | undefined;
  frameIdx: number;
  totalFrames: number;
  quantity: ChartQuantity;
  onQuantityChange: (q: ChartQuantity) => void;
  stat: ChartStat;
  onStatChange: (s: ChartStat) => void;
  populationMode: TargetPopulationMode;
  onPopulationModeChange: (m: TargetPopulationMode) => void;
}

function extractValue(
  metrics: TargetPopulationMetrics | null,
  quantity: ChartQuantity,
  stat: ChartStat
): number | null {
  if (!metrics) return null;
  if (quantity === "temperature") {
    return stat === "max" ? metrics.t_max_k : metrics.t_mean_k;
  }
  return stat === "max" ? metrics.rho_max_kg_m3 : metrics.rho_mean_kg_m3;
}

export function LiveTelemetryChart({
  telemetry,
  frameIdx,
  totalFrames,
  quantity,
  onQuantityChange,
  stat,
  onStatChange,
  populationMode,
  onPopulationModeChange,
}: LiveTelemetryChartProps) {
  const series = telemetry?.series ?? [];
  const safeIdx = Math.max(0, Math.min(frameIdx, Math.max(0, series.length - 1)));
  const currentEntry = series[safeIdx] ?? null;

  const activeMode: TargetPopulationMode =
    populationMode === "largest_remnant_target_bound" && telemetry?.bound_remnant_available
      ? "largest_remnant_target_bound"
      : "target_origin";

  const { points, maxTimeHr, yMin, yMax } = useMemo(() => {
    const pts: { idx: number; tHr: number; val: number | null }[] = [];
    let tMax = 0.01;
    let lo = Infinity;
    let hi = -Infinity;

    for (let i = 0; i < series.length; i++) {
      const e = series[i];
      const m =
        activeMode === "largest_remnant_target_bound"
          ? e.largest_remnant_target_bound
          : e.target_origin;
      const v = extractValue(m, quantity, stat);
      pts.push({ idx: i, tHr: e.time_hours, val: v });
      if (e.time_hours > tMax) tMax = e.time_hours;
      if (v != null && Number.isFinite(v)) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }

    if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
      lo = 0;
      hi = quantity === "temperature" ? 5000 : 10000;
    } else if (Math.abs(hi - lo) < 1e-3) {
      lo = Math.max(0, lo * 0.85);
      hi = hi * 1.15 + 1;
    } else {
      const pad = (hi - lo) * 0.1;
      lo = Math.max(0, lo - pad * 0.4);
      hi = hi + pad;
    }

    return { points: pts, maxTimeHr: tMax, yMin: lo, yMax: hi };
  }, [series, activeMode, quantity, stat]);

  // SVG plot geometry (compact, crisp, responsive)
  const W = 264;
  const H = 108;
  const padL = 38;
  const padR = 10;
  const padT = 8;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const toX = (tHr: number) => padL + (Math.max(0, Math.min(maxTimeHr, tHr)) / maxTimeHr) * plotW;
  const toY = (val: number) =>
    padT + plotH - ((Math.max(yMin, Math.min(yMax, val)) - yMin) / Math.max(yMax - yMin, 1e-6)) * plotH;

  // Build progressive SVG path strictly from snapshot 0..safeIdx (never fabricating intermediate points!)
  const progressivePath = useMemo(() => {
    const segments: string[] = [];
    let drawing = false;
    for (let i = 0; i <= safeIdx && i < points.length; i++) {
      const pt = points[i];
      if (pt.val == null || !Number.isFinite(pt.val)) {
        drawing = false;
        continue;
      }
      const x = toX(pt.tHr).toFixed(1);
      const y = toY(pt.val).toFixed(1);
      segments.push(`${drawing ? "L" : "M"}${x},${y}`);
      drawing = true;
    }
    return segments.join(" ");
  }, [points, safeIdx, maxTimeHr, yMin, yMax]);

  const currentPt = points[safeIdx] ?? null;
  const currentMetrics =
    currentEntry == null
      ? null
      : activeMode === "largest_remnant_target_bound"
      ? currentEntry.largest_remnant_target_bound
      : currentEntry.target_origin;

  const lineColor = quantity === "temperature" ? "#FFD166" : "#5EC962";
  const unitLabel = quantity === "temperature" ? "K" : "kg/m³";
  const metricPrefix =
    quantity === "temperature"
      ? stat === "max"
        ? "T_max"
        : "T_mean"
      : stat === "max"
      ? "ρ_max"
      : "ρ_mean";

  return (
    <div className="telemetry-chart-card" aria-label="Target-body live telemetry chart">
      <div className="telemetry-chart-header">
        <div className="telemetry-title-group">
          <span className="telemetry-title">Target Telemetry</span>
          <span className="telemetry-scope-tag" title={telemetry?.provenance_note || ""}>
            {activeMode === "largest_remnant_target_bound" ? "Target Bound LR" : "Target-Origin"}
          </span>
        </div>
        <div className="telemetry-toggle-row">
          <button
            type="button"
            className={`telemetry-mini-btn ${quantity === "temperature" ? "active" : ""}`}
            onClick={() => onQuantityChange("temperature")}
          >
            Temp
          </button>
          <button
            type="button"
            className={`telemetry-mini-btn ${quantity === "density" ? "active" : ""}`}
            onClick={() => onQuantityChange("density")}
          >
            Density
          </button>
        </div>
      </div>

      <div className="telemetry-subcontrols">
        <div className="telemetry-toggle-row">
          <button
            type="button"
            className={`telemetry-mini-btn ${stat === "max" ? "active" : ""}`}
            onClick={() => onStatChange("max")}
          >
            Max
          </button>
          <button
            type="button"
            className={`telemetry-mini-btn ${stat === "mean" ? "active" : ""}`}
            onClick={() => onStatChange("mean")}
          >
            Mass-Mean
          </button>
        </div>
        {telemetry?.bound_remnant_available && (
          <div className="telemetry-toggle-row">
            <button
              type="button"
              className={`telemetry-mini-btn ${activeMode === "target_origin" ? "active" : ""}`}
              onClick={() => onPopulationModeChange("target_origin")}
              title="All target-origin particles (BodyIDs == 0)"
            >
              Origin
            </button>
            <button
              type="button"
              className={`telemetry-mini-btn ${activeMode === "largest_remnant_target_bound" ? "active" : ""}`}
              onClick={() => onPopulationModeChange("largest_remnant_target_bound")}
              title="Gravitationally bound target-origin remnant particles"
            >
              Bound LR
            </button>
          </div>
        )}
      </div>

      {!telemetry || !telemetry.provenance_available ? (
        <div className="telemetry-unavailable">
          Target-body provenance unavailable for this snapshot set (refusing global maxima).
        </div>
      ) : (
        <svg viewBox={`0 0 ${W} ${H}`} className="telemetry-svg" role="img">
          {/* Horizontal gridlines + Y ticks */}
          {[0, 0.5, 1].map((frac, idx) => {
            const val = yMin + (yMax - yMin) * frac;
            const y = toY(val);
            return (
              <g key={idx}>
                <line
                  x1={padL}
                  y1={y}
                  x2={W - padR}
                  y2={y}
                  stroke="rgba(148,163,184,0.16)"
                  strokeDasharray="2 2"
                />
                <text
                  x={padL - 4}
                  y={y + 3}
                  textAnchor="end"
                  fill="#94a3b8"
                  fontSize="8.5"
                  fontFamily="ui-monospace, monospace"
                >
                  {formatScientificCompact(val)}
                </text>
              </g>
            );
          })}

          {/* Axes */}
          <line x1={padL} y1={padT} x2={padL} y2={H - padB} stroke="rgba(148,163,184,0.35)" />
          <line x1={padL} y1={H - padB} x2={W - padR} y2={H - padB} stroke="rgba(148,163,184,0.35)" />

          {/* X-axis ticks (Time in hours) */}
          {[0, 0.5, 1].map((frac, idx) => {
            const tVal = maxTimeHr * frac;
            const x = toX(tVal);
            return (
              <text
                key={idx}
                x={x}
                y={H - 10}
                textAnchor={idx === 0 ? "start" : idx === 2 ? "end" : "middle"}
                fill="#94a3b8"
                fontSize="8.5"
                fontFamily="ui-monospace, monospace"
              >
                {tVal.toFixed(1)}h
              </text>
            );
          })}

          {/* Axis labels */}
          <text
            x={padL + plotW / 2}
            y={H - 1}
            textAnchor="middle"
            fill="#64748b"
            fontSize="7.5"
          >
            Simulation Time (hr)
          </text>
          <text
            x={8}
            y={padT + plotH / 2}
            textAnchor="middle"
            fill="#64748b"
            fontSize="7.5"
            transform={`rotate(-90 8 ${padT + plotH / 2})`}
          >
            {unitLabel}
          </text>

          {/* Progressive historical line (strictly snapshots 0..frameIdx) */}
          {progressivePath && (
            <path
              d={progressivePath}
              fill="none"
              stroke={lineColor}
              strokeWidth="1.8"
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          )}

          {/* Current-time vertical indicator + active snapshot marker */}
          {currentPt && (
            <>
              <line
                x1={toX(currentPt.tHr)}
                y1={padT}
                x2={toX(currentPt.tHr)}
                y2={H - padB}
                stroke="rgba(56,189,248,0.65)"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
              {currentPt.val != null && Number.isFinite(currentPt.val) && (
                <circle
                  cx={toX(currentPt.tHr)}
                  cy={toY(currentPt.val)}
                  r="3.2"
                  fill={lineColor}
                  stroke="#070b14"
                  strokeWidth="1.2"
                />
              )}
            </>
          )}
        </svg>
      )}

      {/* Compact live target readout */}
      <div className="telemetry-footer">
        <span className="mono" style={{ color: lineColor, fontWeight: 600 }}>
          {metricPrefix}: {currentPt?.val != null ? `${Math.round(currentPt.val).toLocaleString()} ${unitLabel}` : "—"}
        </span>
        <span className="mono" style={{ color: "#cbd5e1" }}>
          t={currentEntry ? currentEntry.time_hours.toFixed(2) : "0.00"}h · {safeIdx + 1}/{Math.max(1, totalFrames)}
        </span>
      </div>
      {currentMetrics && (
        <div className="telemetry-meta-line">
          <span>
            Target: {currentMetrics.contributing_mass_earth.toFixed(3)} M⊕ ({currentMetrics.contributing_particles.toLocaleString()} pts)
          </span>
          <span>{telemetry?.provenance_source}</span>
        </div>
      )}
    </div>
  );
}

interface ColorMapLegendProps {
  mode: "temperature" | "density";
  scales: SphColorScales;
}

export function ColorMapLegend({ mode, scales }: ColorMapLegendProps) {
  const isTemp = mode === "temperature";
  const gradient = buildCssGradient(isTemp ? TEMPERATURE_STOPS : DENSITY_STOPS);
  const minVal = isTemp ? scales.temperature.min_k : scales.density.min_kg_m3;
  const maxVal = isTemp ? scales.temperature.max_k : scales.density.max_kg_m3;
  const ticks = buildLogTicks(minVal, maxVal, 4);

  return (
    <div className="colormap-legend" aria-label={isTemp ? "Temperature color legend" : "Density color legend"}>
      <div className="colormap-legend-title">
        <span>{isTemp ? "Temperature (K, log)" : "Density (kg/m³, log)"}</span>
        {!isTemp && (
          <span className="colormap-vac-note">
            &lt;{scales.density.vacuum_threshold_kg_m3} = vacuum
          </span>
        )}
      </div>
      <div className="colormap-bar" style={{ background: gradient }} />
      <div className="colormap-ticks">
        {ticks.map((v, i) => (
          <span key={i}>{formatScientificCompact(v)}</span>
        ))}
      </div>
    </div>
  );
}
