import { useState } from "react";
import { Button } from "./ui/button";
import {
  calculatePlanetStructure,
  SIMULATION_MASS_PER_EARTH,
} from "../physics/planetModel";

const initialPlanet = {
  name: "New World",
  massEarths: 1,
  coreFraction: 32,
  coreMaterial: "iron",
  mantleComposition: "silicate",
  waterFraction: 0,
  atmosphere: "Earth-like N₂/O₂",
  rotationHours: 24,
  temperatureK: 288,
};

function Field({ label, hint, children }) {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      {children}
      {hint && <span className="field-hint">{hint}</span>}
    </label>
  );
}

export default function ControlsPanel({
  paused,
  setPaused,
  settings,
  setSettings,
  bodies,
  setBodies,
  loadPreset,
  addPlanet,
  onOpenCollision,
  simulationRef,
}) {
  const [minimized, setMinimized] = useState(false);
  const [planet, setPlanet] = useState(initialPlanet);
  const structure = calculatePlanetStructure(planet);
  const invalidMessage =
    !planet.name.trim()
      ? "Enter a planet name."
      : !structure
        ? planet.coreFraction + planet.waterFraction > 100
          ? "Core and water fractions cannot add up to more than 100%."
          : "Enter a valid mass and supported composition."
        : !Number.isFinite(planet.rotationHours) ||
            planet.rotationHours < 0 ||
            !Number.isFinite(planet.temperatureK) ||
            planet.temperatureK < 0
          ? "Rotation and temperature must be zero or greater."
          : "";

  const updatePlanet = (key, value) =>
    setPlanet((previous) => ({ ...previous, [key]: value }));

  const handlePlanetSubmit = (event) => {
    event.preventDefault();
    if (invalidMessage) return;
    addPlanet(planet);
  };

  const updateBodyMass = (bodyId, rawValue) => {
    const mass = Number(rawValue);
    if (!Number.isFinite(mass) || mass <= 0) return;

    setBodies((previous) =>
      previous.map((body) => {
        if (body.id !== bodyId) return body;
        if (body.totalMassEarths === undefined) {
          return { ...body, mass };
        }

        const nextStructure = calculatePlanetStructure({
          massEarths: mass,
          coreFraction: body.coreFraction,
          coreMaterial: body.coreMaterial,
          mantleComposition: body.mantleComposition,
          waterFraction: body.waterFraction,
        });

        return {
          ...body,
          mass: mass * SIMULATION_MASS_PER_EARTH,
          totalMassEarths: mass,
          totalMassKg: nextStructure.massKg,
          radiusKm: nextStructure.radiusKm,
          meanDensityKgM3: nextStructure.meanDensityKgM3,
          radius: Math.max(4, Math.min(28, 4 + nextStructure.radiusEarths * 4)),
        };
      })
    );
  };

  return (
    <section className={`panel controls ${minimized ? "minimized" : ""}`}>
      <div className="panel-header">
        <div>
          <p className="eyebrow">IMPACT / PHASE 01</p>
          {!minimized && <h1>Planetary lab</h1>}
        </div>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label={minimized ? "Expand controls" : "Minimize controls"}
          onClick={() => setMinimized(!minimized)}
        >
          {minimized ? "+" : "−"}
        </Button>
      </div>

      {!minimized && (
        <div className="controls-content">
          <div className="toolbar">
            <Button
              type="button"
              onClick={() => setPaused(!paused)}
            >
              {paused ? "Resume simulation" : "Pause simulation"}
            </Button>
            <Button
              type="button"
              variant="outline"
              onClick={() => simulationRef.current?.clearTrails()}
            >
              Clear trails
            </Button>
            <Button
              type="button"
              variant="outline"
              onClick={() => setBodies([])}
            >
              Reset bodies
            </Button>
          </div>

          <section className="control-section">
            <div className="section-heading">
              <div>
                <p className="eyebrow">SIMULATION</p>
                <h2>Environment</h2>
              </div>
            </div>
            <div className="slider-group">
              <div className="slider-label">
                <label htmlFor="gravity">Gravity strength</label>
                <span>{settings.gravity.toFixed(2)}×</span>
              </div>
              <input
                id="gravity"
                type="range"
                min="0"
                max="5"
                step="0.1"
                value={settings.gravity}
                onChange={(event) =>
                  setSettings({
                    ...settings,
                    gravity: Number(event.target.value),
                  })
                }
              />
            </div>
            <div className="slider-group">
              <div className="slider-label">
                <label htmlFor="time-scale">Time scale</label>
                <span>{settings.timeScale.toFixed(2)}×</span>
              </div>
              <input
                id="time-scale"
                type="range"
                min="0.1"
                max="5"
                step="0.1"
                value={settings.timeScale}
                onChange={(event) =>
                  setSettings({
                    ...settings,
                    timeScale: Number(event.target.value),
                  })
                }
              />
            </div>
            <Button
              type="button"
              variant={settings.showTrails ? "secondary" : "outline"}
              className="wide-button"
              onClick={() =>
                setSettings({
                  ...settings,
                  showTrails: !settings.showTrails,
                })
              }
            >
              Trails {settings.showTrails ? "on" : "off"}
            </Button>
          </section>

          <section className="control-section">
            <div className="section-heading">
              <div>
                <p className="eyebrow">QUICK START</p>
                <h2>Presets</h2>
              </div>
            </div>
            <div className="preset-list">
              <Button type="button" variant="outline" onClick={() => loadPreset("orbit")}>
                Stable orbit
              </Button>
              <Button type="button" variant="outline" onClick={() => loadPreset("binary")}>
                Binary system
              </Button>
            </div>
            <Button
              type="button"
              variant="secondary"
              className="wide-button"
              onClick={onOpenCollision}
            >
              Open collision lab
            </Button>
          </section>

          <section className="control-section planet-section">
            <div className="section-heading">
              <div>
                <p className="eyebrow">BODY BUILDER</p>
                <h2>Create a planet</h2>
              </div>
              <span className="body-count">{bodies.length} bodies</span>
            </div>
            <p className="section-description">
              Define a layered interior. Radius and mean density update from
              mass and composition.
            </p>

            <form className="planet-form" onSubmit={handlePlanetSubmit}>
              <Field label="Planet name">
                <input
                  type="text"
                  value={planet.name}
                  maxLength={32}
                  onChange={(event) => updatePlanet("name", event.target.value)}
                  placeholder="e.g. Kepler-22b"
                  required
                />
              </Field>

              <div className="field-grid">
                <Field label="Total mass" hint="Earth masses">
                  <input
                    type="number"
                    min="0.001"
                    step="any"
                    value={planet.massEarths}
                    onChange={(event) =>
                      updatePlanet("massEarths", Number(event.target.value))
                    }
                  />
                </Field>
                <Field label="Core fraction" hint="% of total mass">
                  <input
                    type="number"
                    min="0"
                    max="100"
                    step="1"
                    value={planet.coreFraction}
                    onChange={(event) =>
                      updatePlanet("coreFraction", Number(event.target.value))
                    }
                  />
                </Field>
              </div>

              <div className="field-grid">
                <Field label="Core material">
                  <select
                    value={planet.coreMaterial}
                    onChange={(event) =>
                      updatePlanet("coreMaterial", event.target.value)
                    }
                  >
                    <option value="iron">Iron</option>
                    <option value="iron-sulfur">Iron-sulfur alloy</option>
                  </select>
                </Field>
                <Field label="Mantle composition">
                  <select
                    value={planet.mantleComposition}
                    onChange={(event) =>
                      updatePlanet("mantleComposition", event.target.value)
                    }
                  >
                    <option value="silicate">Silicate rock</option>
                    <option value="carbonaceous">Carbon-rich rock</option>
                    <option value="water-ice">Water ice</option>
                  </select>
                </Field>
              </div>

              <div className="field-grid">
                <Field label="Water fraction" hint="% of total mass">
                  <input
                    type="number"
                    min="0"
                    max="100"
                    step="1"
                    value={planet.waterFraction}
                    onChange={(event) =>
                      updatePlanet("waterFraction", Number(event.target.value))
                    }
                  />
                </Field>
                <Field label="Atmosphere">
                  <select
                    value={planet.atmosphere}
                    onChange={(event) =>
                      updatePlanet("atmosphere", event.target.value)
                    }
                  >
                    <option value="None">None</option>
                    <option value="Thin N₂/O₂">Thin N₂/O₂</option>
                    <option value="Earth-like N₂/O₂">Earth-like N₂/O₂</option>
                    <option value="CO₂-rich">CO₂-rich</option>
                    <option value="H₂/He-rich">H₂/He-rich</option>
                  </select>
                </Field>
              </div>

              <div className="field-grid">
                <Field label="Rotation period" hint="Hours">
                  <input
                    type="number"
                    min="0"
                    step="any"
                    value={planet.rotationHours}
                    onChange={(event) =>
                      updatePlanet("rotationHours", Number(event.target.value))
                    }
                  />
                </Field>
                <Field label="Temperature" hint="Kelvin">
                  <input
                    type="number"
                    min="0"
                    step="any"
                    value={planet.temperatureK}
                    onChange={(event) =>
                      updatePlanet("temperatureK", Number(event.target.value))
                    }
                  />
                </Field>
              </div>

              <div className="derived-properties" aria-live="polite">
                <div>
                  <span>Estimated radius</span>
                  <strong>
                    {structure ? `${structure.radiusKm.toLocaleString(undefined, { maximumFractionDigits: 0 })} km` : "—"}
                  </strong>
                </div>
                <div>
                  <span>Mean density</span>
                  <strong>
                    {structure ? `${(structure.meanDensityKgM3 / 1000).toFixed(2)} g/cm³` : "—"}
                  </strong>
                </div>
              </div>
              <p className="model-note">
                First-order layered-volume estimate; pressure compression and
                atmospheric expansion are not included.
              </p>

              {invalidMessage && <p className="form-error">{invalidMessage}</p>}
              <Button type="submit" className="wide-button" disabled={Boolean(invalidMessage)}>
                Add planet to simulation
              </Button>
              <p className="launch-hint">
                On the canvas, drag a planet and release to set its direction
                and launch speed. Drag empty space to create and launch a
                simple body.
              </p>
            </form>
          </section>

          <section className="control-section existing-bodies">
            <div className="section-heading">
              <div>
                <p className="eyebrow">IN THIS SYSTEM</p>
                <h2>Celestial bodies</h2>
              </div>
            </div>
            {bodies.length === 0 ? (
              <p className="empty-state">No bodies yet. Create one above or click the canvas.</p>
            ) : (
              <div className="body-list">
                {bodies.map((body) => (
                  <div key={body.id} className="body-editor">
                    <input
                      className="body-color"
                      type="color"
                      value={body.color}
                      aria-label={`Color for ${body.name || "body"}`}
                      onChange={(event) =>
                        setBodies((previous) =>
                          previous.map((item) =>
                            item.id === body.id
                              ? { ...item, color: event.target.value }
                              : item
                          )
                        )
                      }
                    />
                    <div className="body-details">
                      <strong>{body.name || "Unnamed body"}</strong>
                      <span>
                        {body.radiusKm
                          ? `${body.radiusKm.toLocaleString(undefined, { maximumFractionDigits: 0 })} km · ${(body.meanDensityKgM3 / 1000).toFixed(2)} g/cm³`
                          : `${Math.round(body.mass)} sim mass`}
                      </span>
                      <span className="body-speed">
                        Speed {Math.hypot(body.vx, body.vy).toFixed(2)} px/s
                      </span>
                      {body.totalMassEarths && (
                        <span className="body-composition">
                          {body.coreFraction}% {body.coreMaterial} core ·{" "}
                          {body.mantleComposition} mantle · {body.waterFraction}%
                          water · {body.rotationHours} h · {body.temperatureK} K ·{" "}
                          {body.atmosphere}
                        </span>
                      )}
                      <label className="body-mass">
                        {body.totalMassEarths ? "Mass (M⊕)" : "Mass"}
                        <input
                          type="number"
                          min="0.001"
                          step="any"
                          value={body.totalMassEarths ?? body.mass}
                          onChange={(event) =>
                            updateBodyMass(body.id, event.target.value)
                          }
                        />
                      </label>
                    </div>
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      onClick={() =>
                        setBodies((previous) =>
                          previous.filter((item) => item.id !== body.id)
                        )
                      }
                    >
                      Remove
                    </Button>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      )}
    </section>
  );
}
