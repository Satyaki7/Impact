/**
 * @file components/RealSphTimelineScene.tsx
 * @description Hero Three.js / React Three Fiber 3D renderer for both Pre-Impact
 * Setup (PreImpactPreviewScene) and Actual HDF5 SPH Particle Playback
 * (RealSphTimelineScene). Uses persistent THREE.BufferAttribute updates for
 * 60 FPS playback, fixed Material/Temperature/Density colormaps, and mounts LiveTelemetryChart.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { Line, OrbitControls, Stars } from "@react-three/drei";
import * as THREE from "three";
import type {
  BodyProfile,
  SimulationMetadata,
  SphColorScales,
  SphTimeline,
} from "../types/impacttrace";
import {
  DEFAULT_COLOR_SCALES,
  mapDensityToRgb,
  mapTemperatureToRgb,
} from "../utils/sphColormaps";
import {
  ColorMapLegend,
  LiveTelemetryChart,
  type ChartQuantity,
  type ChartStat,
  type TargetPopulationMode,
} from "./LiveTelemetryChart";

type ColorMode = "material" | "temperature" | "density";

interface SphPlaybackProps {
  timeline: SphTimeline;
  solverLabel: string;
  metadata?: SimulationMetadata | null;
}

function SphParticleMesh({
  timeline,
  frameIdx,
  colorMode,
  colorScales,
}: {
  timeline: SphTimeline;
  frameIdx: number;
  colorMode: ColorMode;
  colorScales: SphColorScales;
}) {
  const geomRef = useRef<THREE.BufferGeometry | null>(null);
  const frame = timeline.frames[Math.min(frameIdx, timeline.frames.length - 1)];
  const maxN = useMemo(
    () => Math.max(1, ...timeline.frames.map((f) => f.positions_m.length)),
    [timeline]
  );

  // Persistent GPU Float32Arrays — updated in-place on frame change (zero WebGL buffer teardown!)
  const posArr = useMemo(() => new Float32Array(maxN * 3), [maxN]);
  const colArr = useMemo(() => new Float32Array(maxN * 3), [maxN]);

  useEffect(() => {
    const n = frame.positions_m.length;
    const scale = 4.6 / Math.max(timeline.scene_scale_m, 1e6);

    for (let i = 0; i < n; i++) {
      const p = frame.positions_m[i];
      posArr[i * 3] = p[0] * scale;
      posArr[i * 3 + 1] = p[1] * scale;
      posArr[i * 3 + 2] = p[2] * scale;

      if (colorMode === "temperature") {
        const [r, g, b] = mapTemperatureToRgb(
          frame.temperatures_k[i],
          colorScales.temperature
        );
        colArr[i * 3] = r;
        colArr[i * 3 + 1] = g;
        colArr[i * 3 + 2] = b;
      } else if (colorMode === "density") {
        const [r, g, b] = mapDensityToRgb(
          frame.densities_kg_m3[i],
          colorScales.density
        );
        colArr[i * 3] = r;
        colArr[i * 3 + 1] = g;
        colArr[i * 3 + 2] = b;
      } else {
        const mid = timeline.material_ids[i] ?? 101;
        if (mid === 100 || mid === 300 || mid === 401 || mid === 402) {
          colArr[i * 3] = 0.9;
          colArr[i * 3 + 1] = 0.55;
          colArr[i * 3 + 2] = 0.28;
        } else if (mid === 102 || mid === 201 || mid === 302 || mid === 304) {
          colArr[i * 3] = 0.22;
          colArr[i * 3 + 1] = 0.76;
          colArr[i * 3 + 2] = 0.98;
        } else {
          colArr[i * 3] = 0.72;
          colArr[i * 3 + 1] = 0.64;
          colArr[i * 3 + 2] = 0.58;
        }
      }
    }

    const geom = geomRef.current;
    if (geom) {
      geom.setDrawRange(0, n);
      const pAttr = geom.getAttribute("position") as THREE.BufferAttribute | undefined;
      const cAttr = geom.getAttribute("color") as THREE.BufferAttribute | undefined;
      if (pAttr) pAttr.needsUpdate = true;
      if (cAttr) cAttr.needsUpdate = true;
    }
  }, [frame, timeline.material_ids, timeline.scene_scale_m, colorMode, colorScales, posArr, colArr]);

  return (
    <points>
      <bufferGeometry ref={geomRef}>
        <bufferAttribute attach="attributes-position" count={maxN} array={posArr} itemSize={3} />
        <bufferAttribute attach="attributes-color" count={maxN} array={colArr} itemSize={3} />
      </bufferGeometry>
      <pointsMaterial
        size={0.11}
        vertexColors
        transparent
        opacity={0.95}
        sizeAttenuation
        depthWrite={false}
        blending={THREE.NormalBlending}
      />
    </points>
  );
}

export function RealSphTimelineScene({ timeline, solverLabel, metadata }: SphPlaybackProps) {
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [fps, setFps] = useState(8);
  const [colorMode, setColorMode] = useState<ColorMode>("material");
  const [chartQuantity, setChartQuantity] = useState<ChartQuantity>("temperature");
  const [chartStat, setChartStat] = useState<ChartStat>("max");
  const [populationMode, setPopulationMode] = useState<TargetPopulationMode>("target_origin");

  useEffect(() => {
    setFrameIdx(0);
    setPlaying(true);
  }, [timeline]);

  useEffect(() => {
    if (!playing || timeline.frames.length <= 1) return;
    const id = window.setInterval(() => {
      setFrameIdx((idx) => (idx + 1 >= timeline.frames.length ? 0 : idx + 1));
    }, Math.round(1000 / fps));
    return () => window.clearInterval(id);
  }, [playing, fps, timeline.frames.length]);

  const colorScales = useMemo(
    () => timeline.color_scales ?? DEFAULT_COLOR_SCALES,
    [timeline.color_scales]
  );

  const handleSelectColorMode = (mode: ColorMode) => {
    setColorMode(mode);
    if (mode === "temperature") setChartQuantity("temperature");
    if (mode === "density") setChartQuantity("density");
  };

  const current = timeline.frames[Math.min(frameIdx, timeline.frames.length - 1)];
  const canonicalParticles = metadata?.actual_particles_total ?? timeline.total_particles;
  const canonicalSnapshots = metadata?.total_snapshots ?? timeline.frame_count;
  const canonicalSolver = metadata
    ? `${metadata.solver_id} (${metadata.eos_model} · ${metadata.gravity_method})`
    : solverLabel;

  return (
    <div>
      <div className="studio-canvas">
        {/* Top-left live X-Y target-body telemetry chart (replaces old particle-count badge & numerical HUD) */}
        <div className="canvas-overlay-top-left">
          <LiveTelemetryChart
            telemetry={timeline.target_telemetry}
            frameIdx={frameIdx}
            totalFrames={canonicalSnapshots}
            quantity={chartQuantity}
            onQuantityChange={setChartQuantity}
            stat={chartStat}
            onStatChange={setChartStat}
            populationMode={populationMode}
            onPopulationModeChange={setPopulationMode}
          />
        </div>

        {/* Bottom-left color-map legend (visible in Temperature and Density modes) */}
        {(colorMode === "temperature" || colorMode === "density") && (
          <div className="canvas-overlay-bottom-left">
            <ColorMapLegend mode={colorMode} scales={colorScales} />
          </div>
        )}

        {/* Bottom-right visualization mode switcher */}
        <div className="canvas-overlay-bottom-right">
          {(["material", "temperature", "density"] as ColorMode[]).map((m) => (
            <button
              key={m}
              className={`chip-btn ${colorMode === m ? "active" : ""}`}
              onClick={() => handleSelectColorMode(m)}
            >
              {m === "material" ? "Materials" : m === "temperature" ? "Temperature" : "Density"}
            </button>
          ))}
        </div>

        <Canvas camera={{ position: [0, 2.2, 9.8], fov: 44 }}>
          <ambientLight intensity={0.7} />
          <Stars radius={70} depth={30} count={1800} factor={3} fade />
          <SphParticleMesh
            timeline={timeline}
            frameIdx={frameIdx}
            colorMode={colorMode}
            colorScales={colorScales}
          />
          <OrbitControls />
        </Canvas>
      </div>

      <div className="timeline-bar">
        <button className="btn btn-secondary" onClick={() => setPlaying((p) => !p)}>
          {playing ? "Pause" : "Play"}
        </button>
        <input
          type="range"
          min={0}
          max={Math.max(0, timeline.frames.length - 1)}
          step={1}
          value={frameIdx}
          onChange={(e) => {
            setPlaying(false);
            setFrameIdx(parseInt(e.target.value, 10));
          }}
          style={{ flex: 1 }}
        />
        <div style={{ display: "flex", gap: "0.3rem" }}>
          {[4, 8, 16].map((r) => (
            <button
              key={r}
              className={`chip-btn ${fps === r ? "active" : ""}`}
              onClick={() => setFps(r)}
            >
              {r === 4 ? "0.5×" : r === 8 ? "1×" : "2×"}
            </button>
          ))}
        </div>
      </div>

      <div className="studio-caption">
        <span>
          <strong>Solver:</strong> {canonicalSolver}
        </span>
        <span>
          Displaying {timeline.displayed_particles.toLocaleString()} stratified particles of{" "}
          {canonicalParticles.toLocaleString()} evolved ({current.snapshot_name})
        </span>
      </div>
    </div>
  );
}

interface PreImpactProps {
  target: BodyProfile;
  impactor: BodyProfile;
  angleDeg: number;
  speedVesc: number;
}

export function PreImpactPreviewScene({ target, impactor, angleDeg, speedVesc }: PreImpactProps) {
  const [cutaway, setCutaway] = useState(true);

  // Scale both planets proportionally to max(R_tar, R_imp) so larger impactors appear physically larger
  const scaleM = Math.max(target.radius.value, impactor.radius.value, 1);
  const rTar = Math.max(0.28, (target.radius.value / scaleM) * 1.45);
  const rImp = Math.max(0.28, (impactor.radius.value / scaleM) * 1.45);
  const b = Math.sin((angleDeg * Math.PI) / 180);
  const yOff = b * (rTar + rImp);
  const sep = Math.max(4.4, (rTar + rImp) * 2.2);

  // Use exact structure-model core outer radius when available (not uniform-density cbrt approximation)
  const tarCoreLayer = target.layers.find((l) => l.material === "iron");
  const impCoreLayer = impactor.layers.find((l) => l.material === "iron");
  const tarCoreR =
    tarCoreLayer?.outer_radius_m && target.radius.value > 0
      ? rTar * Math.min(0.95, Math.max(0.08, tarCoreLayer.outer_radius_m / target.radius.value))
      : rTar * Math.cbrt(Math.max(0.02, target.iron_core_fraction));
  const impCoreR =
    impCoreLayer?.outer_radius_m && impactor.radius.value > 0
      ? rImp * Math.min(0.95, Math.max(0.08, impCoreLayer.outer_radius_m / impactor.radius.value))
      : rImp * Math.cbrt(Math.max(0.02, impactor.iron_core_fraction));

  const phiLen = cutaway ? Math.PI * 1.5 : Math.PI * 2;
  const tarMantleColor = target.water_mass_fraction >= 0.05 ? "#2563eb" : "#8b7365";
  const impMantleColor = impactor.water_mass_fraction >= 0.05 ? "#38bdf8" : "#9c7a65";

  return (
    <div>
      <div className="studio-canvas">
        <div className="canvas-overlay-top">
          <span className="badge badge-supported">PRE-IMPACT GEOMETRY PREVIEW</span>
          <span className="hud-pill">
            {target.name} ({target.total_mass.value.toFixed(3)} M⊕) &larr; {impactor.name} (
            {impactor.total_mass.value.toFixed(3)} M⊕) &middot; {speedVesc.toFixed(2)} v_esc &middot;{" "}
            {angleDeg.toFixed(0)}° (b={b.toFixed(2)})
          </span>
        </div>

        <div className="canvas-overlay-bottom-right">
          <button className={`chip-btn ${cutaway ? "active" : ""}`} onClick={() => setCutaway((c) => !c)}>
            {cutaway ? "Interior Cutaway: ON" : "Interior Cutaway: OFF"}
          </button>
        </div>

        <Canvas camera={{ position: [0.6, 1.8, 8.6], fov: 44 }}>
          <ambientLight intensity={0.65} />
          <directionalLight position={[6, 5, 7]} intensity={1.7} />
          <pointLight position={[-6, -3, -4]} intensity={0.45} color="#38bdf8" />
          <Stars radius={65} depth={30} count={1500} factor={3} fade />

          {/* Approach trajectory */}
          <Line
            points={[
              [sep * 0.72, yOff, 0],
              [-sep * 0.25, yOff, 0],
            ]}
            color="#f59e0b"
            lineWidth={1.5}
            dashed
            dashSize={0.22}
            gapSize={0.14}
          />

          {/* Target Body */}
          <group position={[-sep * 0.28, 0, 0]} rotation={[0.15, 0.5, 0]}>
            <mesh>
              <sphereGeometry args={[rTar, 44, 32, 0, phiLen, 0, Math.PI]} />
              <meshStandardMaterial color={tarMantleColor} roughness={0.72} side={THREE.DoubleSide} />
            </mesh>
            <mesh>
              <sphereGeometry args={[tarCoreR, 32, 24]} />
              <meshStandardMaterial color="#d4884d" metalness={0.65} roughness={0.35} />
            </mesh>
          </group>

          {/* Impactor Body */}
          <group position={[sep * 0.72, yOff, 0]} rotation={[0.15, -0.6, 0]}>
            <mesh>
              <sphereGeometry args={[rImp, 36, 28, 0, phiLen, 0, Math.PI]} />
              <meshStandardMaterial color={impMantleColor} roughness={0.68} side={THREE.DoubleSide} />
            </mesh>
            <mesh>
              <sphereGeometry args={[impCoreR, 24, 18]} />
              <meshStandardMaterial color="#d4884d" metalness={0.65} roughness={0.35} />
            </mesh>
          </group>

          <OrbitControls />
        </Canvas>
      </div>
      <div className="studio-caption">
        <span>Drag to orbit &middot; Scroll to zoom &middot; Configure velocity &amp; angle on the left</span>
        <span>Click &ldquo;Run Physical Simulation&rdquo; to evolve real SPH particles</span>
      </div>
    </div>
  );
}
