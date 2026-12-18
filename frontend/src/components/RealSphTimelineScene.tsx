/**
 * @file components/RealSphTimelineScene.tsx
 * @description Hero Three.js / React Three Fiber 3D renderer for both Pre-Impact
 * Setup (PreImpactPreviewScene) and Actual HDF5 SPH Particle Playback
 * (RealSphTimelineScene). Adapts Cosmic Collisions' procedural GLSL sunlit planets,
 * galactic starfield, glowing soft-disc SPH particle shader, and monospace telemetry
 * HUD while strictly preserving Interior Cutaway, fixed colormaps, and LiveTelemetryChart.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type {
  BodyProfile,
  NormalizedImpactResult,
  SimulationMetadata,
  SphTimeline,
} from "../types/impacttrace";
import { DEFAULT_COLOR_SCALES } from "../utils/sphColormaps";
import { ColorMapLegend } from "./LiveTelemetryChart";
import { CosmicSphRenderer, type SphColorMode } from "./CosmicSphRenderer";
import { SpaceBackdrop } from "./SpaceBackdrop";
import { SunlitPlanetMesh } from "./SunlitPlanetMesh";
import { WebGLErrorBoundary } from "./WebGLErrorBoundary";

type ColorMode = SphColorMode;

function formatSimClock(timeSeconds: number): string {
  const totalMin = Math.max(0, Math.round(timeSeconds / 60));
  const hrs = Math.floor(totalMin / 60);
  const mins = totalMin % 60;
  return `T+ ${hrs}H ${String(mins).padStart(2, "0")}M`;
}

interface SphPlaybackProps {
  timeline: SphTimeline;
  solverLabel: string;
  metadata?: SimulationMetadata | null;
  result?: NormalizedImpactResult | null;
  targetProfile?: BodyProfile | null;
  impactorProfile?: BodyProfile | null;
  /** "sandbox" uses the floating cinema glass dock; "replay" uses the external bar below the viewport */
  variant?: "sandbox" | "replay";
}

export function RealSphTimelineScene({
  timeline,
  solverLabel,
  metadata,
  result,
  targetProfile,
  impactorProfile,
  variant = "replay",
}: SphPlaybackProps) {
  const [frameIdx, setFrameIdx] = useState(0);
  const playheadRef = useRef(0);
  const [playing, setPlaying] = useState(true);
  const [speedMult, setSpeedMult] = useState<number>(0.5);
  const [colorMode, setColorMode] = useState<ColorMode>("material");
  const [cameraResetNonce, setCameraResetNonce] = useState(0);
  const controlsRef = useRef<any>(null);

  useEffect(() => {
    playheadRef.current = 0;
    setFrameIdx(0);
    setPlaying(true);
  }, [timeline]);

  // Pause playback automatically when browser tab is hidden
  useEffect(() => {
    const onVis = () => {
      if (document.hidden) setPlaying(false);
    };
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, []);

  // Keyboard shortcuts: Space = play/pause, R = reset camera
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.code === "Space") {
        e.preventDefault();
        setPlaying((p) => !p);
      } else if (e.key === "r" || e.key === "R") {
        setCameraResetNonce((n) => n + 1);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // Smooth 60 fps sub-frame interpolation driver (chart stays strictly on exact integer snapshot telemetry)
  useEffect(() => {
    if (!playing || timeline.frames.length <= 1) return;
    let rafId = 0;
    let lastTs = performance.now();
    const maxIdx = timeline.frames.length - 1;
    const baseSnapsPerSec = 5.5;

    const tick = (now: number) => {
      const dt = Math.min(0.1, Math.max(0, (now - lastTs) / 1000));
      lastTs = now;
      let next = playheadRef.current + dt * baseSnapsPerSec * speedMult;
      if (next > maxIdx) {
        next = 0;
      }
      playheadRef.current = next;
      const intIdx = Math.floor(next);
      setFrameIdx((prev) => (prev === intIdx ? prev : intIdx));
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [playing, speedMult, timeline.frames.length]);

  // Consistent per-simulation scales covering the true full peak temperature (50k-70k+ K)
  // and focused planetary compression density range (50 - 14,000+ kg/m³) across all frames
  const colorScales = useMemo(() => {
    const base = timeline.color_scales ?? DEFAULT_COLOR_SCALES;
    let peakT = base.temperature.max_k;
    let peakRho = base.density.max_kg_m3;
    for (const f of timeline.frames) {
      if (f.t_max_k != null && Number.isFinite(f.t_max_k) && f.t_max_k > peakT) {
        peakT = f.t_max_k;
      }
      if (f.rho_max_kg_m3 != null && Number.isFinite(f.rho_max_kg_m3) && f.rho_max_kg_m3 > peakRho) {
        peakRho = f.rho_max_kg_m3;
      }
    }
    const niceMaxT = Math.max(60000, Math.ceil(peakT / 5000) * 5000);
    const niceMaxRho = Math.max(12000, Math.min(25000, Math.ceil(peakRho / 2000) * 2000));
    return {
      temperature: {
        ...base.temperature,
        min_k: 250,
        max_k: niceMaxT,
      },
      density: {
        ...base.density,
        min_kg_m3: 50,
        max_kg_m3: niceMaxRho,
      },
    };
  }, [timeline.color_scales, timeline.frames]);

  const handleSelectColorMode = (mode: ColorMode) => {
    setColorMode(mode);
  };

  const current = timeline.frames[Math.min(frameIdx, timeline.frames.length - 1)];
  const totalTimeS = Math.max(
    1,
    timeline.frames[timeline.frames.length - 1]?.time_s ?? current.time_s ?? 1
  );

  // Compute physical hour ticks (0h, 1h, 2h, ...) and auto-detect Impact Contact marker from T_max jump
  const timelineScale = useMemo(() => {
    const frames = timeline.frames;
    const maxT = Math.max(1, frames[frames.length - 1]?.time_s ?? 1);
    const totalHr = maxT / 3600;
    const stepHr = totalHr <= 2.2 ? 0.5 : totalHr <= 8 ? 1 : 2;
    const ticks: { label: string; pct: number }[] = [];
    for (let h = 0; h <= totalHr + 1e-6; h += stepHr) {
      const pct = Math.min(100, (h / totalHr) * 100);
      ticks.push({
        label: Number.isInteger(h) ? `${h}h` : `${h.toFixed(1)}h`,
        pct,
      });
    }
    if (ticks.length > 0 && ticks[ticks.length - 1].pct < 92) {
      ticks.push({ label: `${totalHr.toFixed(1)}h`, pct: 100 });
    }

    // Detect impact contact frame from steepest T_max shock rise
    let impactPct: number | null = null;
    let impactTimeLabel = "";
    let bestJump = 0;
    for (let i = 1; i < frames.length; i++) {
      const prevT = frames[i - 1].t_max_k ?? 0;
      const curT = frames[i].t_max_k ?? 0;
      const jump = curT - prevT;
      if (jump > bestJump && curT > 2500) {
        bestJump = jump;
        impactPct = (frames[i].time_s / maxT) * 100;
        impactTimeLabel = formatSimClock(frames[i].time_s);
      }
    }
    return { ticks, impactPct, impactTimeLabel };
  }, [timeline.frames]);
  const canonicalParticles = metadata?.actual_particles_total ?? timeline.total_particles;
  const canonicalSnapshots = metadata?.total_snapshots ?? timeline.frame_count;
  const canonicalSolver = metadata
    ? `${metadata.solver_id} (${metadata.eos_model})`
    : solverLabel;

  const lr = result?.remnants?.[0];
  const slr = result?.remnants?.[1];
  const boundDisk = result?.debris?.bound_mass?.value;
  const escaping = result?.debris?.unbound_escaping_mass?.value;

  return (
    <div>
      <div className="studio-canvas" style={{ background: "#020308" }}>
        {/* Top-right compact field switcher */}
        <div
          style={{
            position: "absolute",
            top: 12,
            right: 12,
            zIndex: 6,
            display: "flex",
            gap: "0.35rem",
          }}
        >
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

        {/* Bottom-left color-map legend (Temperature / Density) + keyboard hints */}
        {(colorMode === "temperature" || colorMode === "density") ? (
          <div className="canvas-overlay-bottom-left">
            <ColorMapLegend mode={colorMode} scales={colorScales} />
          </div>
        ) : (
          <div className="obs-key-hints">
            DRAG · ROTATE &nbsp;&nbsp; WHEEL · ZOOM &nbsp;&nbsp; SPACE · PAUSE &nbsp;&nbsp; R · RESET
          </div>
        )}

        {/* Cosmic Collisions inspired bottom-right monospace telemetry HUD */}
        <div className="obs-telemetry-hud">
          {lr && (
            <div className="obs-telemetry-row">
              <span className="k">largest</span>
              <span className="v">{lr.mass.value.toFixed(3)} M⊕</span>
              <span className="n">
                {lr.iron_mass_fraction != null ? `${(lr.iron_mass_fraction * 100).toFixed(0)}% Fe` : ""}
              </span>
            </div>
          )}
          {boundDisk != null && (
            <div className="obs-telemetry-row">
              <span className="k">in orbit</span>
              <span className="v">{boundDisk.toFixed(4)} M⊕</span>
              <span className="n">bound disk</span>
            </div>
          )}
          {escaping != null && (
            <div className="obs-telemetry-row">
              <span className="k">escaping</span>
              <span className="v">{escaping.toFixed(4)} M⊕</span>
              <span className="n">unbound</span>
            </div>
          )}
          {slr && (
            <div className="obs-telemetry-row">
              <span className="k">2nd body</span>
              <span className="v">{slr.mass.value.toFixed(3)} M⊕</span>
              <span className="n">remnant</span>
            </div>
          )}
          <div className="obs-telemetry-clock">
            <span>{formatSimClock(current.time_s)}</span>
            <span style={{ color: "#66788c", fontSize: 10 }}>
              {canonicalParticles.toLocaleString()} SPH · FRAME {frameIdx + 1}/{canonicalSnapshots}
            </span>
          </div>
        </div>

        <WebGLErrorBoundary fallbackTitle="SPH 3D Particle Renderer Unavailable">
          <Canvas dpr={[1, 1.5]} camera={{ position: [2.2, 3.2, 9.6], fov: 42 }}>
            <color attach="background" args={["#020308"]} />
            <SpaceBackdrop starCount={7500} radius={120} />
            <CosmicSphRenderer
              timeline={timeline}
              playheadRef={playheadRef}
              colorMode={colorMode}
              colorScales={colorScales}
              cameraResetNonce={cameraResetNonce}
              controlsRef={controlsRef}
              targetProfile={targetProfile}
              impactorProfile={impactorProfile}
            />
            <OrbitControls ref={controlsRef} enableDamping dampingFactor={0.08} />
          </Canvas>
        </WebGLErrorBoundary>

        {/* Sandbox floating glassmorphic cinema timeline dock */}
        {variant === "sandbox" && (() => {
          const pct =
            timeline.frames.length > 1
              ? (frameIdx / (timeline.frames.length - 1)) * 100
              : 0;
          return (
            <div className="cinema-dock">
              <div className="cinema-progress-bar">
                <div className="cinema-progress-rail">
                  <div className="cinema-progress-fill" style={{ width: `${pct}%` }} />
                  {timelineScale.impactPct != null && (
                    <span
                      className="phys-impact-marker"
                      style={{ left: `${timelineScale.impactPct}%` }}
                      title={`Impact Contact (${timelineScale.impactTimeLabel})`}
                    />
                  )}
                  <span className="cinema-progress-thumb" style={{ left: `${pct}%` }} />
                </div>
                <input
                  className="cinema-range-input"
                  type="range"
                  min={0}
                  max={Math.max(0, timeline.frames.length - 1)}
                  step={1}
                  value={frameIdx}
                  aria-label="Physical simulation time scrubber"
                  onChange={(e) => {
                    const v = parseInt(e.target.value, 10);
                    setPlaying(false);
                    playheadRef.current = v;
                    setFrameIdx(v);
                  }}
                />
              </div>
              <div className="cinema-ticks">
                {timelineScale.ticks.map((tk) => (
                  <span key={tk.label} className="cinema-tick" style={{ left: `${tk.pct}%` }}>
                    {tk.label}
                  </span>
                ))}
              </div>
              <div className="cinema-dock-row">
                <div className="cinema-dock-controls">
                  <button className="cinema-icon-btn" onClick={() => setPlaying((p) => !p)}>
                    {playing ? "❚❚ Pause" : "▶ Play"}
                  </button>
                  <button
                    className="cinema-icon-btn"
                    onClick={() => {
                      playheadRef.current = 0;
                      setFrameIdx(0);
                      setPlaying(true);
                    }}
                    title="Restart simulation playback"
                  >
                    ⟳
                  </button>
                </div>
                <span className="phys-time-pill" title="Elapsed physical simulation time">
                  {formatSimClock(current.time_s)} / {(totalTimeS / 3600).toFixed(1)}h
                </span>
                <div className="obs-speed-strip" role="group" aria-label="Playback speed">
                  {[0.25, 0.5, 1].map((sp) => (
                    <button
                      key={sp}
                      className={`obs-speed-btn ${speedMult === sp ? "active" : ""}`}
                      onClick={() => setSpeedMult(sp)}
                    >
                      {sp}×
                    </button>
                  ))}
                </div>
              </div>
            </div>
          );
        })()}
      </div>

      {/* Simulations Replay external physical hour-by-hour timeline bar */}
      {variant === "replay" && (
        <div className="timeline-bar" style={{ alignItems: "center", gap: "0.65rem" }}>
          <button className="btn btn-secondary" onClick={() => setPlaying((p) => !p)}>
            {playing ? "Pause" : "Play"}
          </button>
          <button
            className="btn btn-secondary"
            onClick={() => {
              playheadRef.current = 0;
              setFrameIdx(0);
              setPlaying(true);
            }}
            title="Restart playback"
          >
            ⟳
          </button>

          <div className="phys-timeline-wrap">
            <div className="phys-timeline-track">
              <input
                type="range"
                min={0}
                max={Math.max(0, timeline.frames.length - 1)}
                step={1}
                value={frameIdx}
                aria-label="Physical simulation time scrubber"
                onChange={(e) => {
                  const v = parseInt(e.target.value, 10);
                  setPlaying(false);
                  playheadRef.current = v;
                  setFrameIdx(v);
                }}
                style={{ width: "100%", margin: 0 }}
              />
              {timelineScale.impactPct != null && (
                <span
                  className="phys-impact-marker"
                  style={{ left: `${timelineScale.impactPct}%` }}
                  title={`Impact Contact (${timelineScale.impactTimeLabel})`}
                />
              )}
            </div>
            <div className="phys-timeline-ticks">
              {timelineScale.ticks.map((tk) => (
                <span
                  key={tk.label}
                  className="phys-timeline-tick"
                  style={{ left: `${tk.pct}%` }}
                >
                  {tk.label}
                </span>
              ))}
            </div>
          </div>

          <span className="phys-time-pill" title="Elapsed physical simulation time">
            {formatSimClock(current.time_s)} / {(totalTimeS / 3600).toFixed(1)}h
          </span>

          <div className="obs-speed-strip" role="group" aria-label="Playback speed">
            {[0.25, 0.5, 1].map((sp) => (
              <button
                key={sp}
                className={`obs-speed-btn ${speedMult === sp ? "active" : ""}`}
                onClick={() => setSpeedMult(sp)}
              >
                {sp}×
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="studio-caption">
        <span>
          <strong>SPH Simulation:</strong> {canonicalSolver}
        </span>
        <span>
          Rendering {timeline.displayed_particles.toLocaleString()} of{" "}
          {canonicalParticles.toLocaleString()} simulated particles ({current.snapshot_name})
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
  const [cutaway, setCutaway] = useState(false);

  // Scale both planets proportionally to max(R_tar, R_imp) so larger impactors appear physically larger
  const scaleM = Math.max(target.radius.value, impactor.radius.value, 1);
  const rTar = Math.max(0.28, (target.radius.value / scaleM) * 1.45);
  const rImp = Math.max(0.28, (impactor.radius.value / scaleM) * 1.45);
  const b = Math.sin((angleDeg * Math.PI) / 180);
  const yOff = b * (rTar + rImp);
  const sep = Math.max(4.4, (rTar + rImp) * 2.2);

  // Use exact structure-model core outer radius when available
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

  const phiLen = Math.PI * 1.5;
  const tarMantleColor = target.water_mass_fraction >= 0.05 ? "#2563eb" : "#8b7365";
  const impMantleColor = impactor.water_mass_fraction >= 0.05 ? "#38bdf8" : "#9c7a65";

  return (
    <div>
      <div className="studio-canvas" style={{ background: "#04060a" }}>
        <div
          style={{
            position: "absolute",
            top: 16,
            right: 16,
            zIndex: 6,
            pointerEvents: "none",
          }}
        >
          <span className="hud-pill" style={{ fontFamily: "var(--obs-font-mono)", fontSize: "0.73rem" }}>
            {target.name} ({target.total_mass.value.toFixed(3)} M⊕) &larr; {impactor.name} (
            {impactor.total_mass.value.toFixed(3)} M⊕) &middot; {speedVesc.toFixed(2)} v_esc &middot;{" "}
            {angleDeg.toFixed(0)}° (b={b.toFixed(2)})
          </span>
        </div>

        <div className="obs-key-hints">
          DRAG · ROTATE &nbsp;&nbsp; WHEEL · ZOOM
        </div>

        <div className="canvas-overlay-bottom-right">
          <button
            className={`chip-btn ${cutaway ? "active" : ""}`}
            onClick={() => setCutaway((c) => !c)}
          >
            {cutaway ? "Interior Cutaway: ON" : "Interior Cutaway: OFF"}
          </button>
        </div>

        <WebGLErrorBoundary fallbackTitle="3D Pre-Impact Setup Unavailable">
          <Canvas dpr={[1, 1.5]} camera={{ position: [0.4, 1.5, 8.6], fov: 42 }}>
            <color attach="background" args={["#020308"]} />
            <ambientLight intensity={0.28} />
            <directionalLight position={[-8, 4, 6]} intensity={2.2} color="#fff7eb" />
            <SpaceBackdrop starCount={7500} radius={120} />

            {/* Approach trajectory */}
            <Line
              points={[
                [sep * 0.72, yOff, 0],
                [-sep * 0.25, yOff, 0],
              ]}
              color="#f59e0b"
              lineWidth={1.4}
              dashed
              dashSize={0.22}
              gapSize={0.14}
            />

            {/* Target Body */}
            {cutaway ? (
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
            ) : (
              <SunlitPlanetMesh
                name={target.name}
                radius={rTar}
                position={[-sep * 0.28, 0, 0]}
                ironFraction={target.iron_core_fraction}
                waterFraction={target.water_mass_fraction}
                massEarth={target.total_mass.value}
                spinRate={0.07}
              />
            )}

            {/* Impactor Body */}
            {cutaway ? (
              <group position={[sep * 0.62, yOff, 0]} rotation={[0.15, -0.8, 0]}>
                <mesh>
                  <sphereGeometry args={[rImp, 40, 28, 0, phiLen, 0, Math.PI]} />
                  <meshStandardMaterial color={impMantleColor} roughness={0.72} side={THREE.DoubleSide} />
                </mesh>
                <mesh>
                  <sphereGeometry args={[impCoreR, 28, 20]} />
                  <meshStandardMaterial color="#d4884d" metalness={0.65} roughness={0.35} />
                </mesh>
              </group>
            ) : (
              <SunlitPlanetMesh
                name={impactor.name}
                radius={rImp}
                position={[sep * 0.62, yOff, 0]}
                ironFraction={impactor.iron_core_fraction}
                waterFraction={impactor.water_mass_fraction}
                massEarth={impactor.total_mass.value}
                spinRate={-0.11}
              />
            )}

            <OrbitControls enableDamping dampingFactor={0.08} />
          </Canvas>
        </WebGLErrorBoundary>
      </div>
    </div>
  );
}
