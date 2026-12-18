/**
 * @file components/Collision3DScene.tsx
 * @description Clearly labeled 3D ML Schematic renderer for rapid machine-learning
 * collision predictions (kept visually distinct from real SPH particle playback).
 */

import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Line, OrbitControls, Stars } from "@react-three/drei";
import * as THREE from "three";
import type { CollisionVisualizationPayload } from "../types/impacttrace";

interface Props {
  payload: CollisionVisualizationPayload;
}

function DebrisCloud({
  count,
  seed,
  progress,
  isDisk,
}: {
  count: number;
  seed: number;
  progress: number;
  isDisk: boolean;
}) {
  const pointsRef = useRef<THREE.Points>(null);

  const { baseDirs, colors } = useMemo(() => {
    const dirs = new Float32Array(count * 3);
    const cols = new Float32Array(count * 3);
    let s = seed || 42;
    const rand = () => {
      s = (s * 1664525 + 1013904223) % 4294967296;
      return s / 4294967296;
    };
    for (let i = 0; i < count; i++) {
      const theta = rand() * Math.PI * 2;
      const spread = isDisk ? (rand() - 0.5) * 0.25 : (rand() - 0.5) * 1.4;
      const speed = 1.2 + rand() * 4.2;
      dirs[i * 3] = Math.cos(theta) * speed;
      dirs[i * 3 + 1] = Math.sin(theta) * speed;
      dirs[i * 3 + 2] = spread * speed;

      const isIron = rand() < 0.22;
      cols[i * 3] = isIron ? 0.85 : 0.96;
      cols[i * 3 + 1] = isIron ? 0.52 : 0.48;
      cols[i * 3 + 2] = isIron ? 0.30 : 0.14;
    }
    return { baseDirs: dirs, colors: cols };
  }, [count, seed, isDisk]);

  const positions = useMemo(() => new Float32Array(count * 3), [count]);

  useFrame(() => {
    if (!pointsRef.current || count === 0) return;
    const t = Math.max(0, (progress - 0.45) / 0.55);
    const posAttr = pointsRef.current.geometry.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < count; i++) {
      const angle = isDisk ? t * 1.8 : 0;
      const x0 = baseDirs[i * 3] * t;
      const y0 = baseDirs[i * 3 + 1] * t;
      posAttr.setXYZ(
        i,
        x0 * Math.cos(angle) - y0 * Math.sin(angle),
        x0 * Math.sin(angle) + y0 * Math.cos(angle),
        baseDirs[i * 3 + 2] * t
      );
    }
    posAttr.needsUpdate = true;
  });

  if (count === 0 || progress < 0.45) return null;

  return (
    <points ref={pointsRef}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" count={count} array={positions} itemSize={3} />
        <bufferAttribute attach="attributes-color" count={count} array={colors} itemSize={3} />
      </bufferGeometry>
      <pointsMaterial size={0.075} vertexColors transparent opacity={0.85} />
    </points>
  );
}

function SphParticleCloud({
  sph,
}: {
  sph: NonNullable<CollisionVisualizationPayload["sph_particles"]>;
}) {
  const { positions, colors } = useMemo(() => {
    const n = sph.positions_m.length;
    const pos = new Float32Array(n * 3);
    const col = new Float32Array(n * 3);
    let maxAbs = 1;
    for (let i = 0; i < n; i++) {
      const p = sph.positions_m[i];
      maxAbs = Math.max(maxAbs, Math.abs(p[0]), Math.abs(p[1]), Math.abs(p[2]));
    }
    const scale = 4.2 / maxAbs;
    for (let i = 0; i < n; i++) {
      const p = sph.positions_m[i];
      pos[i * 3] = p[0] * scale;
      pos[i * 3 + 1] = p[1] * scale;
      pos[i * 3 + 2] = p[2] * scale;
      const mid = sph.material_ids[i] ?? 101;
      if (mid === 100 || mid === 300 || mid === 401 || mid === 402) {
        col[i * 3] = 0.83;
        col[i * 3 + 1] = 0.53;
        col[i * 3 + 2] = 0.30;
      } else if (mid === 102 || mid === 302 || mid === 304) {
        col[i * 3] = 0.22;
        col[i * 3 + 1] = 0.74;
        col[i * 3 + 2] = 0.97;
      } else {
        col[i * 3] = 0.62;
        col[i * 3 + 1] = 0.54;
        col[i * 3 + 2] = 0.48;
      }
    }
    return { positions: pos, colors: col };
  }, [sph]);

  return (
    <points>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" count={sph.positions_m.length} array={positions} itemSize={3} />
        <bufferAttribute attach="attributes-color" count={sph.positions_m.length} array={colors} itemSize={3} />
      </bufferGeometry>
      <pointsMaterial size={0.09} vertexColors />
    </points>
  );
}

function SchematicAnimation({
  payload,
  progress,
}: {
  payload: CollisionVisualizationPayload;
  progress: number;
}) {
  const prePhase = progress < 0.48;
  const tPre = Math.min(1, progress / 0.48);
  const tPost = Math.max(0, (progress - 0.48) / 0.52);

  return (
    <group>
      {/* Pre-impact trajectories */}
      {payload.trajectory_points.target && (
        <Line points={payload.trajectory_points.target} color="#38bdf8" lineWidth={1.2} dashed dashSize={0.2} gapSize={0.12} />
      )}
      {payload.trajectory_points.impactor && (
        <Line points={payload.trajectory_points.impactor} color="#f59e0b" lineWidth={1.2} dashed dashSize={0.2} gapSize={0.12} />
      )}

      {prePhase
        ? payload.initial_bodies.map((b) => {
            const px = b.position_scene[0] * (1 - tPre);
            const py = b.position_scene[1] * (1 - tPre * 0.65);
            return (
              <mesh key={b.body_id} position={[px, py, b.position_scene[2]]}>
                <sphereGeometry args={[b.radius_scene, 36, 28]} />
                <meshStandardMaterial color={b.color_hex} roughness={0.68} />
              </mesh>
            );
          })
        : payload.post_impact_bodies.map((b) => {
            const px = b.position_scene[0] * tPost;
            const py = b.position_scene[1] * tPost;
            const pz = b.position_scene[2] * tPost;
            return (
              <group key={b.body_id} position={[px, py, pz]}>
                <mesh>
                  <sphereGeometry args={[b.radius_scene, 36, 28]} />
                  <meshStandardMaterial color={b.color_hex} roughness={0.55} />
                </mesh>
                {/* Inner iron core indicator */}
                <mesh>
                  <sphereGeometry args={[b.radius_scene * Math.cbrt(Math.max(0.05, b.iron_fraction)), 24, 18]} />
                  <meshStandardMaterial color="#d4884d" metalness={0.7} roughness={0.35} />
                </mesh>
              </group>
            );
          })}

      <DebrisCloud
        count={payload.debris_particle_count}
        seed={payload.debris_cloud_seed}
        progress={progress}
        isDisk={payload.debris_disk_candidate}
      />
    </group>
  );
}

export function Collision3DScene({ payload }: Props) {
  const [progress, setProgress] = useState(0.0);
  const [playing, setPlaying] = useState(true);

  useEffect(() => {
    setProgress(0.0);
    setPlaying(true);
  }, [payload]);

  useEffect(() => {
    if (!playing || payload.is_actual_simulation) return;
    const id = window.setInterval(() => {
      setProgress((p) => (p >= 1.0 ? 0.0 : Math.min(1.0, p + 0.012)));
    }, 40);
    return () => window.clearInterval(id);
  }, [playing, payload.is_actual_simulation]);

  return (
    <div>
      <div className="canvas-box">
        <div className="canvas-overlay-badge">
          <span className={`badge ${payload.is_actual_simulation ? "badge-sph" : "badge-schematic"}`}>
            {payload.evidence_badge}
          </span>
        </div>
        <Canvas camera={{ position: [0, 2.2, 9.5], fov: 45 }}>
          <ambientLight intensity={0.6} />
          <directionalLight position={[6, 6, 8]} intensity={1.7} />
          <pointLight position={[-6, -3, -4]} intensity={0.5} color="#38bdf8" />
          <Stars radius={60} depth={30} count={1500} factor={3} fade />
          {payload.is_actual_simulation && payload.sph_particles ? (
            <SphParticleCloud sph={payload.sph_particles} />
          ) : (
            <SchematicAnimation payload={payload} progress={progress} />
          )}
          <OrbitControls />
        </Canvas>
      </div>

      {!payload.is_actual_simulation && (
        <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", marginTop: "0.6rem" }}>
          <button className="btn btn-secondary" onClick={() => setPlaying((v) => !v)}>
            {playing ? "Pause" : "Play"}
          </button>
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={progress}
            onChange={(e) => {
              setPlaying(false);
              setProgress(parseFloat(e.target.value));
            }}
            style={{ flex: 1 }}
          />
          <span style={{ fontSize: "0.78rem", color: "#94a3b8", minWidth: 92 }}>
            {progress < 0.45 ? "Approach" : progress < 0.55 ? "Impact" : "Post-Impact"}
          </span>
        </div>
      )}

      <div className="notice-box" style={{ marginTop: "0.6rem" }}>
        <strong>Visual Provenance:</strong> {payload.evidence_disclaimer}
      </div>
    </div>
  );
}
