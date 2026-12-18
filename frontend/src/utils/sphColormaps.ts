/**
 * Scientific Thermal & Density Color Maps for ImpactTrace SPH Visualisation.
 *
 * - Strictly separate color maps and normalization configurations for Temperature and Density.
 * - Fixed scale bounds across all playback frames (NO frame-by-frame autoscaling).
 * - Explicit handling of missing, NaN, Inf, non-positive, out-of-range, and vacuum values.
 */

import type { SphColorScales } from "../types/impacttrace";

export type RGB = [number, number, number];

interface ColorStop {
  pos: number;
  hex: string;
  rgb: RGB;
}

function hexToRgb(hex: string): RGB {
  const clean = hex.replace("#", "");
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  return [r, g, b];
}

// 1. Scientific Thermal Colour Map (Cold -> Deep Purple -> Blue -> Orange -> Yellow -> Extremely Hot)
export const TEMPERATURE_STOPS: ColorStop[] = [
  { pos: 0.0, hex: "#080B24", rgb: hexToRgb("#080B24") },
  { pos: 0.2, hex: "#35105F", rgb: hexToRgb("#35105F") },
  { pos: 0.42, hex: "#2455A4", rgb: hexToRgb("#2455A4") },
  { pos: 0.66, hex: "#E66B24", rgb: hexToRgb("#E66B24") },
  { pos: 0.84, hex: "#FFD166", rgb: hexToRgb("#FFD166") },
  { pos: 1.0, hex: "#FFF4D6", rgb: hexToRgb("#FFF4D6") },
];

// 2. Scientific Density Colour Map (Very Low -> Low -> Moderate -> High -> Extremely High)
export const DENSITY_STOPS: ColorStop[] = [
  { pos: 0.0, hex: "#440154", rgb: hexToRgb("#440154") },
  { pos: 0.25, hex: "#3B528B", rgb: hexToRgb("#3B528B") },
  { pos: 0.5, hex: "#21918C", rgb: hexToRgb("#21918C") },
  { pos: 0.75, hex: "#5EC962", rgb: hexToRgb("#5EC962") },
  { pos: 1.0, hex: "#FDE725", rgb: hexToRgb("#FDE725") },
];

// Muted neutral-dark sentinel for missing / invalid / vacuum particles (never pollutes active gradient)
export const INVALID_PARTICLE_RGB: RGB = hexToRgb("#1E2433");

export const DEFAULT_COLOR_SCALES: SphColorScales = {
  temperature: {
    normalization: "log10",
    min_k: 250,
    max_k: 15000,
    unit: "K",
  },
  density: {
    normalization: "log10",
    min_kg_m3: 10,
    max_kg_m3: 15000,
    vacuum_threshold_kg_m3: 10,
    unit: "kg/m³",
  },
};

function sampleStops(stops: ColorStop[], tRaw: number): RGB {
  const t = Math.max(0, Math.min(1, tRaw));
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (t <= b.pos || i === stops.length - 2) {
      const span = Math.max(b.pos - a.pos, 1e-6);
      const u = Math.max(0, Math.min(1, (t - a.pos) / span));
      return [
        a.rgb[0] + (b.rgb[0] - a.rgb[0]) * u,
        a.rgb[1] + (b.rgb[1] - a.rgb[1]) * u,
        a.rgb[2] + (b.rgb[2] - a.rgb[2]) * u,
      ];
    }
  }
  return stops[stops.length - 1].rgb;
}

export function normalizeLogRange(value: number, minVal: number, maxVal: number): number {
  const lo = Math.max(minVal, 1e-6);
  const hi = Math.max(maxVal, lo * 1.1);
  const clamped = Math.max(lo, Math.min(hi, value));
  return (Math.log10(clamped) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo));
}

export function mapTemperatureToRgb(
  tempK: number | null | undefined,
  scale: SphColorScales["temperature"] = DEFAULT_COLOR_SCALES.temperature
): RGB {
  if (tempK == null || !Number.isFinite(tempK) || tempK <= 0) {
    return INVALID_PARTICLE_RGB;
  }
  const t =
    scale.normalization === "linear"
      ? (tempK - scale.min_k) / Math.max(scale.max_k - scale.min_k, 1)
      : normalizeLogRange(tempK, scale.min_k, scale.max_k);
  return sampleStops(TEMPERATURE_STOPS, t);
}

export function mapDensityToRgb(
  rhoKgM3: number | null | undefined,
  scale: SphColorScales["density"] = DEFAULT_COLOR_SCALES.density
): RGB {
  if (
    rhoKgM3 == null ||
    !Number.isFinite(rhoKgM3) ||
    rhoKgM3 < scale.vacuum_threshold_kg_m3
  ) {
    return INVALID_PARTICLE_RGB;
  }
  const t =
    scale.normalization === "linear"
      ? (rhoKgM3 - scale.min_kg_m3) / Math.max(scale.max_kg_m3 - scale.min_kg_m3, 1)
      : normalizeLogRange(rhoKgM3, scale.min_kg_m3, scale.max_kg_m3);
  return sampleStops(DENSITY_STOPS, t);
}

export function buildCssGradient(stops: ColorStop[]): string {
  const parts = stops.map((s) => `${s.hex} ${(s.pos * 100).toFixed(0)}%`);
  return `linear-gradient(90deg, ${parts.join(", ")})`;
}

export function buildLogTicks(minVal: number, maxVal: number, count = 4): number[] {
  const lo = Math.log10(Math.max(minVal, 1e-6));
  const hi = Math.log10(Math.max(maxVal, minVal * 1.1));
  const out: number[] = [];
  for (let i = 0; i < count; i++) {
    const f = i / Math.max(count - 1, 1);
    const v = Math.pow(10, lo + (hi - lo) * f);
    out.push(v);
  }
  return out;
}

export function formatScientificCompact(val: number | null | undefined): string {
  if (val == null || !Number.isFinite(val)) return "—";
  if (val >= 10000) return `${(val / 1000).toFixed(1)}k`;
  if (val >= 1000) return Math.round(val).toLocaleString();
  if (val >= 10) return Math.round(val).toString();
  return val.toFixed(1);
}
