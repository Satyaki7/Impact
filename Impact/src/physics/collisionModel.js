import {
  calculatePlanetStructure,
  EARTH_MASS_KG,
} from "./planetModel.js";

const GRAVITATIONAL_CONSTANT = 6.6743e-11;

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

function dominantMaterial(planets, field, getWeight) {
  return planets.reduce((dominant, planet) =>
    getWeight(planet) > getWeight(dominant) ? planet : dominant
  )[field];
}

function buildPlanetProduct(name, massEarths, source) {
  const structure = calculatePlanetStructure({
    massEarths,
    coreFraction: source.coreFraction,
    coreMaterial: source.coreMaterial,
    mantleComposition: source.mantleComposition,
    waterFraction: source.waterFraction,
  });

  return {
    name,
    massEarths,
    radiusKm: structure.radiusKm,
    densityKgM3: structure.meanDensityKgM3,
    composition: source,
  };
}

function blendComposition(target, projectile) {
  const totalMass = target.massEarths + projectile.massEarths;
  const weighted = (field) =>
    (target.massEarths * target[field] +
      projectile.massEarths * projectile[field]) /
    totalMass;

  return {
    name: `${target.name}–${projectile.name} remnant`,
    massEarths: totalMass,
    coreFraction: weighted("coreFraction"),
    coreMaterial: dominantMaterial(
      [target, projectile],
      "coreMaterial",
      (planet) => planet.massEarths * planet.coreFraction
    ),
    mantleComposition: dominantMaterial(
      [target, projectile],
      "mantleComposition",
      (planet) =>
        planet.massEarths *
        (100 - planet.coreFraction - planet.waterFraction)
    ),
    waterFraction: weighted("waterFraction"),
    atmosphere:
      target.massEarths >= projectile.massEarths
        ? target.atmosphere
        : projectile.atmosphere,
    rotationHours: weighted("rotationHours"),
    temperatureK: weighted("temperatureK"),
  };
}

export function simulateCollision({
  target,
  projectile,
  impactSpeedKmS,
  impactAngleDegrees,
  requestedOutcome,
}) {
  const targetStructure = calculatePlanetStructure(target);
  const projectileStructure = calculatePlanetStructure(projectile);

  if (
    !targetStructure ||
    !projectileStructure ||
    !Number.isFinite(impactSpeedKmS) ||
    impactSpeedKmS <= 0 ||
    !Number.isFinite(impactAngleDegrees) ||
    impactAngleDegrees < 0 ||
    impactAngleDegrees > 90 ||
    !["merger", "hit-and-run", "disruptive"].includes(requestedOutcome)
  ) {
    return null;
  }

  const targetMassKg = targetStructure.massKg;
  const projectileMassKg = projectileStructure.massKg;
  const totalMassKg = targetMassKg + projectileMassKg;
  const reducedMassKg =
    (targetMassKg * projectileMassKg) / totalMassKg;
  const contactRadiusM =
    (targetStructure.radiusKm + projectileStructure.radiusKm) * 1000;
  const impactSpeedMS = impactSpeedKmS * 1000;
  const angleRadians = (impactAngleDegrees * Math.PI) / 180;
  const impactCoupling = Math.cos(angleRadians) ** 2;
  const specificImpactEnergy =
    (0.5 * reducedMassKg * impactSpeedMS ** 2 * impactCoupling) /
    totalMassKg;
  const catastrophicThreshold =
    (0.5 * GRAVITATIONAL_CONSTANT * totalMassKg) / contactRadiusM;
  const energyRatio = specificImpactEnergy / catastrophicThreshold;
  const mutualEscapeVelocity =
    Math.sqrt(
      (2 * GRAVITATIONAL_CONSTANT * totalMassKg) / contactRadiusM
    ) / 1000;
  const combined = blendComposition(target, projectile);
  let title;
  let products;
  let ejectedMassEarths = 0;
  let fragmentCount = 0;

  if (requestedOutcome === "merger") {
    title = "Accretionary merger";
    products = [
      buildPlanetProduct(
        combined.name,
        combined.massEarths,
        combined
      ),
    ];
  } else if (requestedOutcome === "hit-and-run") {
    title = "Hit-and-run";
    const desiredEjecta =
      combined.massEarths * clamp(energyRatio * 0.15, 0, 0.3);
    const targetLossLimit = target.massEarths * 0.25;
    const projectileLossLimit = projectile.massEarths * 0.5;
    ejectedMassEarths = Math.min(
      desiredEjecta,
      targetLossLimit + projectileLossLimit
    );
    let targetLoss = Math.min(
      targetLossLimit,
      ejectedMassEarths * 0.2
    );
    let projectileLoss = ejectedMassEarths - targetLoss;

    if (projectileLoss > projectileLossLimit) {
      targetLoss += projectileLoss - projectileLossLimit;
      projectileLoss = projectileLossLimit;
    }

    products = [
      buildPlanetProduct(
        `${target.name} remnant`,
        target.massEarths - targetLoss,
        target
      ),
      buildPlanetProduct(
        `${projectile.name} remnant`,
        projectile.massEarths - projectileLoss,
        projectile
      ),
    ];
  } else {
    const largestRemnantFraction = clamp(
      1 - 0.5 * energyRatio,
      0.05,
      1
    );
    const largestRemnantMass =
      combined.massEarths * largestRemnantFraction;
    ejectedMassEarths = combined.massEarths - largestRemnantMass;
    fragmentCount = ejectedMassEarths > 0 ? 6 : 0;
    title =
      largestRemnantFraction <= 0.5
        ? "Catastrophic disruption"
        : "Disruptive impact";
    products = [
      buildPlanetProduct(
        `${combined.name} · largest remnant`,
        largestRemnantMass,
        combined
      ),
    ];
  }

  return {
    requestedOutcome,
    title,
    impactSpeedKmS,
    impactAngleDegrees,
    mutualEscapeVelocityKmS: mutualEscapeVelocity,
    specificImpactEnergyJkg: specificImpactEnergy,
    catastrophicThresholdJkg: catastrophicThreshold,
    energyRatio,
    ejectedMassEarths,
    fragmentCount,
    products,
    totalMassEarths: (targetMassKg + projectileMassKg) / EARTH_MASS_KG,
    target: {
      ...target,
      radiusKm: targetStructure.radiusKm,
      meanDensityKgM3: targetStructure.meanDensityKgM3,
    },
    projectile: {
      ...projectile,
      radiusKm: projectileStructure.radiusKm,
      meanDensityKgM3: projectileStructure.meanDensityKgM3,
    },
  };
}
