export const EARTH_MASS_KG = 5.9722e24;
export const SIMULATION_MASS_PER_EARTH = 1000;

const CORE_DENSITIES = {
  iron: 11000,
  "iron-sulfur": 7000,
};

const MANTLE_DENSITIES = {
  silicate: 4500,
  carbonaceous: 3500,
  "water-ice": 1500,
};

export function calculatePlanetStructure({
  massEarths,
  coreFraction,
  coreMaterial,
  mantleComposition,
  waterFraction,
}) {
  if (
    !Number.isFinite(massEarths) ||
    massEarths <= 0 ||
    !Number.isFinite(coreFraction) ||
    !Number.isFinite(waterFraction) ||
    coreFraction < 0 ||
    waterFraction < 0 ||
    coreFraction + waterFraction > 100
  ) {
    return null;
  }

  const coreDensity = CORE_DENSITIES[coreMaterial];
  const mantleDensity = MANTLE_DENSITIES[mantleComposition];

  if (!coreDensity || !mantleDensity) return null;

  const coreMassFraction = coreFraction / 100;
  const waterMassFraction = waterFraction / 100;
  const mantleMassFraction = 1 - coreMassFraction - waterMassFraction;
  const specificVolume =
    coreMassFraction / coreDensity +
    mantleMassFraction / mantleDensity +
    waterMassFraction / 1000;
  const massKg = massEarths * EARTH_MASS_KG;
  const volumeM3 = massKg * specificVolume;
  const radiusM = Math.cbrt((3 * volumeM3) / (4 * Math.PI));

  return {
    massKg,
    radiusKm: radiusM / 1000,
    radiusEarths: radiusM / 6_371_000,
    meanDensityKgM3: massKg / volumeM3,
    mantleFraction: mantleMassFraction * 100,
  };
}
