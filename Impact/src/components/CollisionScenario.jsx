import { useEffect, useState } from "react";
import { Button } from "./ui/button";
import CollisionVisualization from "./CollisionVisualization";
import { simulateCollision } from "../physics/collisionModel";
import { calculatePlanetStructure } from "../physics/planetModel";

const initialTarget = {
  name: "Target",
  massEarths: 1,
  coreFraction: 32,
  coreMaterial: "iron",
  mantleComposition: "silicate",
  waterFraction: 0,
  atmosphere: "Earth-like N₂/O₂",
  rotationHours: 24,
  temperatureK: 288,
};

const initialProjectile = {
  name: "Impactor",
  massEarths: 0.1,
  coreFraction: 25,
  coreMaterial: "iron",
  mantleComposition: "silicate",
  waterFraction: 0,
  atmosphere: "None",
  rotationHours: 12,
  temperatureK: 400,
};

function PlanetInputs({ title, planet, onChange }) {
  const structure = calculatePlanetStructure(planet);
  const setText = (key, value) => onChange(key, value);
  const setNumber = (key, value) =>
    onChange(key, value === "" ? Number.NaN : Number(value));

  return (
    <fieldset className="collision-planet">
      <legend>{title}</legend>
      <label className="collision-field">
        <span>Planet name</span>
        <input
          type="text"
          value={planet.name}
          maxLength={32}
          onChange={(event) => setText("name", event.target.value)}
          required
        />
      </label>
      <div className="collision-field-grid">
        <label className="collision-field">
          <span>Total mass (Earth masses)</span>
          <input
            type="number"
            min="0.001"
            step="any"
            value={Number.isFinite(planet.massEarths) ? planet.massEarths : ""}
            onChange={(event) => setNumber("massEarths", event.target.value)}
          />
        </label>
        <label className="collision-field">
          <span>Core fraction (%)</span>
          <input
            type="number"
            min="0"
            max="100"
            step="1"
            value={Number.isFinite(planet.coreFraction) ? planet.coreFraction : ""}
            onChange={(event) => setNumber("coreFraction", event.target.value)}
          />
        </label>
      </div>
      <div className="collision-field-grid">
        <label className="collision-field">
          <span>Core material</span>
          <select
            value={planet.coreMaterial}
            onChange={(event) => setText("coreMaterial", event.target.value)}
          >
            <option value="iron">Iron</option>
            <option value="iron-sulfur">Iron-sulfur alloy</option>
          </select>
        </label>
        <label className="collision-field">
          <span>Mantle composition</span>
          <select
            value={planet.mantleComposition}
            onChange={(event) =>
              setText("mantleComposition", event.target.value)
            }
          >
            <option value="silicate">Silicate rock</option>
            <option value="carbonaceous">Carbon-rich rock</option>
            <option value="water-ice">Water ice</option>
          </select>
        </label>
      </div>
      <div className="collision-field-grid">
        <label className="collision-field">
          <span>Water fraction (%)</span>
          <input
            type="number"
            min="0"
            max="100"
            step="1"
            value={Number.isFinite(planet.waterFraction) ? planet.waterFraction : ""}
            onChange={(event) => setNumber("waterFraction", event.target.value)}
          />
        </label>
        <label className="collision-field">
          <span>Atmosphere</span>
          <select
            value={planet.atmosphere}
            onChange={(event) => setText("atmosphere", event.target.value)}
          >
            <option value="None">None</option>
            <option value="Thin N₂/O₂">Thin N₂/O₂</option>
            <option value="Earth-like N₂/O₂">Earth-like N₂/O₂</option>
            <option value="CO₂-rich">CO₂-rich</option>
            <option value="H₂/He-rich">H₂/He-rich</option>
          </select>
        </label>
      </div>
      <div className="collision-field-grid">
        <label className="collision-field">
          <span>Rotation period (hours)</span>
          <input
            type="number"
            min="0"
            step="any"
            value={Number.isFinite(planet.rotationHours) ? planet.rotationHours : ""}
            onChange={(event) => setNumber("rotationHours", event.target.value)}
          />
        </label>
        <label className="collision-field">
          <span>Temperature (K)</span>
          <input
            type="number"
            min="0"
            step="any"
            value={Number.isFinite(planet.temperatureK) ? planet.temperatureK : ""}
            onChange={(event) => setNumber("temperatureK", event.target.value)}
          />
        </label>
      </div>
      <div className="collision-derived">
        <span>
          Radius{" "}
          <strong>
            {structure
              ? `${structure.radiusKm.toLocaleString(undefined, { maximumFractionDigits: 0 })} km`
              : "—"}
          </strong>
        </span>
        <span>
          Density{" "}
          <strong>
            {structure
              ? `${(structure.meanDensityKgM3 / 1000).toFixed(2)} g/cm³`
              : "—"}
          </strong>
        </span>
      </div>
    </fieldset>
  );
}

function getValidationMessage(
  target,
  projectile,
  impactSpeedKmS,
  impactAngleDegrees
) {
  for (const [label, planet] of [
    ["Target", target],
    ["Impactor", projectile],
  ]) {
    if (!planet.name.trim()) return `Enter a name for the ${label.toLowerCase()}.`;
    if (!calculatePlanetStructure(planet)) {
      if (planet.coreFraction + planet.waterFraction > 100) {
        return `${label}: core and water fractions cannot exceed 100% combined.`;
      }
      return `${label}: enter a valid mass and supported composition.`;
    }
    if (
      !Number.isFinite(planet.rotationHours) ||
      planet.rotationHours < 0 ||
      !Number.isFinite(planet.temperatureK) ||
      planet.temperatureK < 0
    ) {
      return `${label}: rotation and temperature must be zero or greater.`;
    }
  }

  if (!Number.isFinite(impactSpeedKmS) || impactSpeedKmS <= 0) {
    return "Impact speed must be greater than zero.";
  }
  if (
    !Number.isFinite(impactAngleDegrees) ||
    impactAngleDegrees < 0 ||
    impactAngleDegrees > 90
  ) {
    return "Impact angle must be between 0° (head-on) and 90° (grazing).";
  }
  return "";
}

export default function CollisionScenario({ onClose }) {
  const [target, setTarget] = useState(initialTarget);
  const [projectile, setProjectile] = useState(initialProjectile);
  const [impactSpeedKmS, setImpactSpeedKmS] = useState(20);
  const [impactAngleDegrees, setImpactAngleDegrees] = useState(30);
  const [requestedOutcome, setRequestedOutcome] = useState("merger");
  const [scenario, setScenario] = useState(null);
  const [replayKey, setReplayKey] = useState(0);

  const validationMessage = getValidationMessage(
    target,
    projectile,
    impactSpeedKmS,
    impactAngleDegrees
  );

  useEffect(() => {
    const handleKeyDown = (event) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose]);

  const updatePlanet = (setter) => (key, value) => {
    setter((previous) => ({ ...previous, [key]: value }));
    setScenario(null);
  };

  const runSimulation = (event) => {
    event.preventDefault();
    if (validationMessage) return;

    const nextScenario = simulateCollision({
      target,
      projectile,
      impactSpeedKmS,
      impactAngleDegrees,
      requestedOutcome,
    });

    if (!nextScenario) return;
    setScenario(nextScenario);
    setReplayKey((previous) => previous + 1);
  };

  const handleOutsideClick = (event) => {
    if (event.target === event.currentTarget) onClose();
  };

  return (
    <div
      className="collision-overlay"
      onMouseDown={handleOutsideClick}
    >
      <section
        className="collision-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="collision-title"
      >
        <header className="collision-header">
          <div>
            <p className="eyebrow">IMPACT / COLLISION LAB</p>
            <h2 id="collision-title">Two-planet collision</h2>
            <p>Set both planet interiors, impact speed, angle, and outcome.</p>
          </div>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            aria-label="Close collision lab"
            onClick={onClose}
          >
            ×
          </Button>
        </header>

        <div className="collision-content">
          <form onSubmit={runSimulation}>
            <div className="collision-planets">
              <PlanetInputs
                title="Target planet"
                planet={target}
                onChange={updatePlanet(setTarget)}
              />
              <PlanetInputs
                title="Impactor planet"
                planet={projectile}
                onChange={updatePlanet(setProjectile)}
              />
            </div>

            <section className="collision-settings">
              <h3>Impact conditions</h3>
              <div className="collision-field-grid impact-fields">
                <label className="collision-field">
                  <span>Impact speed (km/s)</span>
                  <input
                    type="number"
                    min="0.01"
                    step="any"
                    value={impactSpeedKmS}
                    onChange={(event) => {
                      setImpactSpeedKmS(Number(event.target.value));
                      setScenario(null);
                    }}
                  />
                </label>
                <label className="collision-field">
                  <span>
                    Impact angle ({impactAngleDegrees}°)
                    <small>0° head-on · 90° grazing</small>
                  </span>
                  <input
                    type="range"
                    min="0"
                    max="90"
                    step="1"
                    value={impactAngleDegrees}
                    onChange={(event) => {
                      setImpactAngleDegrees(Number(event.target.value));
                      setScenario(null);
                    }}
                  />
                </label>
                <label className="collision-field">
                  <span>Outcome scenario</span>
                  <select
                    value={requestedOutcome}
                    onChange={(event) => {
                      setRequestedOutcome(event.target.value);
                      setScenario(null);
                    }}
                  >
                    <option value="merger">Accretionary (Merger)</option>
                    <option value="hit-and-run">Hit-and-Run</option>
                    <option value="disruptive">
                      Disruptive (including Catastrophic)
                    </option>
                  </select>
                </label>
              </div>
              <p className="collision-model-note">
                Outcome selection is user-controlled for Phase 1. In a later
                backend integration, the collision model can determine the
                outcome from the impact conditions.
              </p>
              {validationMessage && (
                <p className="form-error">{validationMessage}</p>
              )}
              <Button
                type="submit"
                className="wide-button"
                disabled={Boolean(validationMessage)}
              >
                Simulate collision
              </Button>
            </section>
          </form>

          {scenario && (
            <section className="collision-results" aria-live="polite">
              <div className="collision-result-heading">
                <div>
                  <p className="eyebrow">SIMULATION RESULT</p>
                  <h3>{scenario.title}</h3>
                </div>
                <Button
                  type="button"
                  variant="outline"
                  onClick={() => setReplayKey((previous) => previous + 1)}
                >
                  Replay
                </Button>
              </div>
              <CollisionVisualization
                scenario={scenario}
                replayKey={replayKey}
              />
              <div className="collision-metrics">
                <div>
                  <span>Mutual escape speed</span>
                  <strong>
                    {scenario.mutualEscapeVelocityKmS.toFixed(2)} km/s
                  </strong>
                </div>
                <div>
                  <span>Specific impact energy</span>
                  <strong>
                    {scenario.specificImpactEnergyJkg.toExponential(2)} J/kg
                  </strong>
                </div>
                <div>
                  <span>Disruption threshold</span>
                  <strong>
                    {scenario.catastrophicThresholdJkg.toExponential(2)} J/kg
                  </strong>
                </div>
                <div>
                  <span>Energy / threshold</span>
                  <strong>{scenario.energyRatio.toFixed(2)}×</strong>
                </div>
              </div>
              <div className="collision-product-list">
                <h4>Collision products</h4>
                {scenario.products.map((product) => (
                  <div className="collision-product" key={product.name}>
                    <span>{product.name}</span>
                    <strong>
                      {product.massEarths.toFixed(3)} M⊕ ·{" "}
                      {product.radiusKm.toLocaleString(undefined, {
                        maximumFractionDigits: 0,
                      })}{" "}
                      km radius
                    </strong>
                  </div>
                ))}
                {scenario.ejectedMassEarths > 0 && (
                  <div className="collision-product">
                    <span>
                      {scenario.fragmentCount
                        ? `Ejecta (${scenario.fragmentCount} representative fragments)`
                        : "Ejected material"}
                    </span>
                    <strong>
                      {scenario.ejectedMassEarths.toFixed(3)} M⊕
                    </strong>
                  </div>
                )}
              </div>
              <p className="collision-model-note">
                This is a simplified analytical Phase 1 model with a 2D
                visualization, not a hydrodynamic or SPH impact calculation.
                Disruption severity is estimated from specific impact energy
                relative to a gravity-based threshold. Rotation, atmosphere,
                and temperature are collected but are not yet coupled into the
                outcome calculation.
              </p>
            </section>
          )}
        </div>
      </section>
    </div>
  );
}
