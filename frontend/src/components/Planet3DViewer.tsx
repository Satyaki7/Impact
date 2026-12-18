/**
 * @file components/Planet3DViewer.tsx
 * @description Interactive 3D planet interior viewer powered by React Three Fiber.
 * Renders concentric differentiated layers (iron core, silicate mantle, water ocean)
 * and provides the protected Interior Cutaway: ON/OFF toggle.
 */

import { useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls, Stars } from "@react-three/drei";
import * as THREE from "three";
import type { PlanetLayerMesh } from "../types/impacttrace";

interface Props {
  layers: PlanetLayerMesh[];
  cutaway: boolean;
  height?: number;
}

function LayeredPlanet({ layers, cutaway }: { layers: PlanetLayerMesh[]; cutaway: boolean }) {
  const groupRef = useRef<THREE.Group>(null);
  useFrame((_, delta) => {
    if (groupRef.current) {
      groupRef.current.rotation.y += delta * 0.25;
    }
  });

  // Render from innermost to outermost; use partial phiLength when cutaway is enabled
  const sorted = [...layers].sort((a, b) => a.normalized_outer_r - b.normalized_outer_r);

  return (
    <group ref={groupRef}>
      {sorted.map((layer, idx) => {
        const isInnermost = idx === 0;
        const r = Math.max(0.18, layer.normalized_outer_r * 1.35);
        const phiLen = cutaway && !isInnermost ? Math.PI * 1.5 : Math.PI * 2;
        return (
          <mesh key={layer.name}>
            <sphereGeometry args={[r, 40, 32, 0, phiLen, 0, Math.PI]} />
            <meshStandardMaterial
              color={layer.color_hex}
              roughness={layer.material === "water" ? 0.25 : 0.72}
              metalness={layer.material === "iron" ? 0.65 : 0.1}
              side={THREE.DoubleSide}
            />
          </mesh>
        );
      })}
    </group>
  );
}

export function Planet3DViewer({ layers, cutaway, height = 210 }: Props) {
  return (
    <div style={{ width: "100%", height, borderRadius: 10, overflow: "hidden", background: "#050914" }}>
      <Canvas camera={{ position: [0, 0.9, 3.2], fov: 42 }}>
        <ambientLight intensity={0.65} />
        <directionalLight position={[4, 4, 5]} intensity={1.6} />
        <pointLight position={[-4, -2, -3]} intensity={0.45} color="#38bdf8" />
        <Stars radius={40} depth={20} count={800} factor={2} fade />
        <LayeredPlanet layers={layers} cutaway={cutaway} />
        <OrbitControls enablePan={false} minDistance={2.0} maxDistance={6.0} />
      </Canvas>
    </div>
  );
}
