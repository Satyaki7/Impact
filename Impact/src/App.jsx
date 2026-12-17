import { useState, useRef, useCallback } from "react";
import SimulationCanvas from "./components/SimulationCanvas";
import ControlsPanel from "./components/ControlsPanel";
import StatsPanel from "./components/StatsPanel";
import CollisionScenario from "./components/CollisionScenario";

import {
  createStableOrbitPreset,
  createBinaryPreset,
} from "./physics/presets";
import {
  calculatePlanetStructure,
  SIMULATION_MASS_PER_EARTH,
} from "./physics/planetModel";

function createPlanetBody(planet, position, structure) {
  return {
    id: crypto.randomUUID(),
    ...position,
    vx: 0,
    vy: 0,
    mass: planet.massEarths * SIMULATION_MASS_PER_EARTH,
    radius: Math.max(4, Math.min(28, 4 + structure.radiusEarths * 4)),
    color: "#7dd3fc",
    trail: [],
    name: planet.name.trim(),
    totalMassEarths: planet.massEarths,
    totalMassKg: structure.massKg,
    radiusKm: structure.radiusKm,
    meanDensityKgM3: structure.meanDensityKgM3,
    coreFraction: planet.coreFraction,
    coreMaterial: planet.coreMaterial,
    mantleComposition: planet.mantleComposition,
    waterFraction: planet.waterFraction,
    atmosphere: planet.atmosphere,
    rotationHours: planet.rotationHours,
    rotationRate:
      planet.rotationHours > 0
        ? (2 * Math.PI) / (planet.rotationHours * 3600)
        : 0,
    rotationAngle: 0,
    temperatureK: planet.temperatureK,
  };
}

export default function App() {
  const [bodies, setBodies] = useState(createStableOrbitPreset());
  const [paused, setPaused] = useState(false);
  const [collisionOpen, setCollisionOpen] = useState(false);

  const [settings, setSettings] = useState({
    gravity: 1,
    timeScale: 1,
    showTrails: true,
  });

  const simulationRef = useRef();
  const closeCollision = useCallback(() => setCollisionOpen(false), []);

  const addPlanet = (planet) => {
    const structure = calculatePlanetStructure(planet);
    if (!structure) return;

    const angle = bodies.length * 2.4;
    const position = {
      x: Math.min(
        window.innerWidth - 48,
        Math.max(430, window.innerWidth * 0.7 + Math.cos(angle) * 45)
      ),
      y: Math.max(
        80,
        Math.min(
          window.innerHeight - 80,
          window.innerHeight / 2 + Math.sin(angle) * 90
        )
      ),
    };

    setBodies((previous) => [
      ...previous,
      createPlanetBody(planet, position, structure),
    ]);
  };

  const loadPreset = (preset) => {
    if (preset === "orbit") setBodies(createStableOrbitPreset());
    if (preset === "binary") setBodies(createBinaryPreset());
  };

  return (
    <div className="app dark">
      <SimulationCanvas
        ref={simulationRef}
        bodies={bodies}
        setBodies={setBodies}
        paused={paused || collisionOpen}
        settings={settings}
      />

      <ControlsPanel
        paused={paused}
        setPaused={setPaused}
        settings={settings}
        setSettings={setSettings}
        bodies={bodies}
        setBodies={setBodies}
        loadPreset={loadPreset}
        addPlanet={addPlanet}
        onOpenCollision={() => setCollisionOpen(true)}
        simulationRef={simulationRef}
      />

      <StatsPanel simulationRef={simulationRef} />
      {collisionOpen && (
        <CollisionScenario onClose={closeCollision} />
      )}
    </div>
  );
}