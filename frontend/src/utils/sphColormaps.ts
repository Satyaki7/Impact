/**
 * Scientific Thermal & Density Color Maps for ImpactTrace SPH Visualisation.
 *
 * - Strictly separate color maps and normalization configurations for Temperature and Density.
 * - Fixed scale bounds across all playback frames (NO frame-by-frame autoscaling).
 * - High-contrast audience-readable spectra covering full shock temperatures (up to 60k-80k+ K)
 *   and planetary compression densities (tenuous vapor -> mantle -> shock-compressed core).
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

// 1. Real Blackbody Heat Colour Map (Cold Obsidian -> Deep Crimson -> Volcanic Red -> Fiery Orange -> Molten Gold -> Solar Yellow -> White-Hot 60k+ K)
export const TEMPERATURE_STOPS: ColorStop[] = [
  { pos: 0.0, hex: "#0A0E26", rgb: hexToRgb("#0A0E26") },
  { pos: 0.16, hex: "#5C0A14", rgb: hexToRgb("#5C0A14") },
  { pos: 0.34, hex: "#C81D11", rgb: hexToRgb("#C81D11") },
  { pos: 0.52, hex: "#F46010", rgb: hexToRgb("#F46010") },
  { pos: 0.70, hex: "#FFBA24", rgb: hexToRgb("#FFBA24") },
  { pos: 0.86, hex: "#FFF07C", rgb: hexToRgb("#FFF07C") },
  { pos: 1.0, hex: "#FFFFFF", rgb: hexToRgb("#FFFFFF") },
];

// 2. High-Contrast Planetary Density Colour Map (Vapor -> Spray -> Mantle -> Shock Core)
export const DENSITY_STOPS: ColorStop[] = [
  { pos: 0.0, hex: "#1B0642", rgb: hexToRgb("#1B0642") },
  { pos: 0.22, hex: "#1E40AF", rgb: hexToRgb("#1E40AF") },
  { pos: 0.44, hex: "#06B6D4", rgb: hexToRgb("#06B6D4") },
  { pos: 0.66, hex: "#10B981", rgb: hexToRgb("#10B981") },
  { pos: 0.84, hex: "#FACC15", rgb: hexToRgb("#FACC15") },
  { pos: 1.0, hex: "#FF2E63", rgb: hexToRgb("#FF2E63") },
];

// Muted neutral-dark sentinel for missing / invalid / vacuum particles (never pollutes active gradient)
export const INVALID_PARTICLE_RGB: RGB = hexToRgb("#181E2C");

export const DEFAULT_COLOR_SCALES: SphColorScales = {
  temperature: {
    normalization: "log10",
    min_k: 250,
    max_k: 65000,
    unit: "K",
  },
  density: {
    normalization: "log10",
    min_kg_m3: 50,
    max_kg_m3: 14000,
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
  const raw =
    scale.normalization === "linear"
      ? (rhoKgM3 - scale.min_kg_m3) / Math.max(scale.max_kg_m3 - scale.min_kg_m3, 1)
      : normalizeLogRange(rhoKgM3, scale.min_kg_m3, scale.max_kg_m3);
  // Gently expand the mid-to-high planetary compression band (1,500-12,000 kg/m³)
  // so shock compression fronts, cores, and expanding vapor plumes stand out clearly
  const stretched = Math.pow(Math.max(0, Math.min(1, raw)), 1.32);
  return sampleStops(DENSITY_STOPS, stretched);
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
