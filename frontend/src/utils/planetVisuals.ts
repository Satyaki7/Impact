/**
 * @file utils/planetVisuals.ts
 * @description Single source of truth for procedural 3D planetary surface styling across both
 * Pre-Impact Setup (`SunlitPlanetMesh`) and 3-pass SPH Surface-Skin Playback (`CosmicSphRenderer`).
 * Derives realistic surface palettes, ocean levels, crater fill, atmospheric haze, and surface
 * kind codes from each planet's actual physical composition (`water_mass_fraction`,
 * `iron_core_fraction`, `total_mass`, and body archetype) so every template and custom planet
 * renders distinctly and consistently.
 */

export interface PlanetVisualSpec {
  /** Primary continental / highland albedo hex color */
  baseHex: string;
  /** Secondary lowland / basin / highland variation hex color */
  secondaryHex: string;
  /** Ocean / ice-sheet hex color when `hasOcean > 0` */
  oceanHex: string;
  /** Atmospheric Fresnel rim hex color */
  atmoHex: string;
  /** 0 = dry, 0..1 = ocean/hydrosphere coverage strength */
  oceanLevel: number;
  /** 0..1 = cellular impact crater density */
  craterFill: number;
  /** 0..1 = thick cloud/haze band strength (e.g. Venus) */
  cloudStrength: number;
  /**
   * Cosmic Collisions surface kind code for the 3-pass SPH surface-skin renderer:
   * -1 = metallic iron core, 0 = bare rock/mantle, 1 = cratered rocky crust, 2 = ocean+crust
   */
  surfaceKind: number;
  /** Deterministic noise seed derived from planet name so custom planets look unique */
  seed: number;
}

function hashNameToSeed(name: string): number {
  let h = 2166136261;
  for (let i = 0; i < name.length; i++) {
    h ^= name.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return 1.0 + ((h >>> 0) % 1000) / 100.0;
}

/**
 * Compute consistent procedural visual parameters for any predefined or custom planet.
 */
export function getPlanetVisualSpec(opts: {
  name: string;
  ironFraction?: number;
  waterFraction?: number;
  massEarth?: number;
  seedOverride?: number;
}): PlanetVisualSpec {
  const { name, ironFraction = 0.3, waterFraction = 0.0, massEarth = 1.0, seedOverride } = opts;
  const low = name.toLowerCase();
  const seed = seedOverride ?? hashNameToSeed(name);

  // 1. Water-Rich Ocean World / Ice World / Custom high-water planet
  if (waterFraction >= 0.03 || low.includes("ocean") || low.includes("water") || low.includes("ice")) {
    const isGlobalOcean = waterFraction >= 0.12 || low.includes("ocean");
    return {
      baseHex: isGlobalOcean ? "#7ec8e3" : "#4b6b7c",
      secondaryHex: isGlobalOcean ? "#c8eefc" : "#2f4858",
      oceanHex: isGlobalOcean ? "#0d5c9e" : "#1668a8",
      atmoHex: "#5ce1ff",
      oceanLevel: isGlobalOcean ? 0.92 : 0.72,
      craterFill: isGlobalOcean ? 0.08 : 0.22,
      cloudStrength: isGlobalOcean ? 0.35 : 0.18,
      surfaceKind: 2.0,
      seed,
    };
  }

  // 2. Earth (and proto-Earth)
  if (low.includes("earth") && !low.includes("super")) {
    return {
      baseHex: "#5c7052",
      secondaryHex: "#9b8c6c",
      oceanHex: "#154c96",
      atmoHex: "#4ea8ff",
      oceanLevel: 0.62,
      craterFill: 0.25,
      cloudStrength: 0.22,
      surfaceKind: 2.0,
      seed,
    };
  }

  // 3. Venus (dense golden-amber sulfuric clouds)
  if (low.includes("venus")) {
    return {
      baseHex: "#d6b06b",
      secondaryHex: "#9c6c32",
      oceanHex: "#c29248",
      atmoHex: "#f5c878",
      oceanLevel: 0.0,
      craterFill: 0.15,
      cloudStrength: 0.78,
      surfaceKind: 0.35,
      seed,
    };
  }

  // 4. Mars (rusty iron-oxide deserts & dark basalt plains)
  if (low.includes("mars")) {
    return {
      baseHex: "#c4623b",
      secondaryHex: "#6e2e19",
      oceanHex: "#8a4024",
      atmoHex: "#e68a5c",
      oceanLevel: 0.0,
      craterFill: 0.56,
      cloudStrength: 0.08,
      surfaceKind: 1.0,
      seed,
    };
  }

  // 5. Moon (bright cratered anorthosite highlands + dark basalt maria)
  if (low.includes("moon") || low.includes("luna")) {
    return {
      baseHex: "#b5b7ba",
      secondaryHex: "#5c6066",
      oceanHex: "#787c82",
      atmoHex: "#808c9c",
      oceanLevel: 0.0,
      craterFill: 0.82,
      cloudStrength: 0.0,
      surfaceKind: 1.0,
      seed,
    };
  }

  // 6. Mercury or Iron-Rich metallic worlds (iron core fraction >= 55%)
  if (ironFraction >= 0.55 || low.includes("mercury") || low.includes("iron")) {
    return {
      baseHex: "#87817b",
      secondaryHex: "#45413e",
      oceanHex: "#5c5752",
      atmoHex: "#96a2b4",
      oceanLevel: 0.0,
      craterFill: 0.78,
      cloudStrength: 0.0,
      surfaceKind: 1.0,
      seed,
    };
  }

  // 7. Rocky Super-Earth (high mass >= 2 M_earth: volcanic basalt + glowing tectonic highlands)
  if (low.includes("super") || massEarth >= 2.0) {
    return {
      baseHex: "#78665c",
      secondaryHex: "#3e3633",
      oceanHex: "#2d4c66",
      atmoHex: "#a8846c",
      oceanLevel: 0.0,
      craterFill: 0.42,
      cloudStrength: 0.2,
      surfaceKind: 1.0,
      seed,
    };
  }

  // 8. Theia / Protoplanet / Default Custom Rocky World (composition-modulated)
  const ironShift = Math.min(1, Math.max(0, (ironFraction - 0.15) / 0.45));
  return {
    baseHex: ironShift > 0.55 ? "#9c7e66" : "#b8875a",
    secondaryHex: ironShift > 0.55 ? "#57473c" : "#6e4a2e",
    oceanHex: "#1d5e96",
    atmoHex: "#d9a26c",
    oceanLevel: 0.0,
    craterFill: 0.64,
    cloudStrength: 0.04,
    surfaceKind: 1.0,
    seed,
  };
}
