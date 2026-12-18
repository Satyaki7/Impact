/**
 * @file components/SpaceBackdrop.tsx
 * @description True 360° photographic Milky Way skybox enclosure using the 8K equirectangular
 * Solar System Scope / ESO Milky Way panorama (`/textures/milky_way_skybox.jpg`). Locks to the
 * camera origin so orbiting 360° in any direction smoothly wraps around the same universe
 * enclosure with authentic galactic dust rifts, warm-cream nebula clouds, and pinpoint stars.
 */

import { useEffect, useMemo, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";

const SKYBOX_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const SKYBOX_FRAG = /* glsl */ `
  uniform sampler2D uMap;
  uniform float uReady;
  varying vec2 vUv;

  void main() {
    if (uReady < 0.5) {
      gl_FragColor = vec4(0.004, 0.005, 0.010, 1.0);
      return;
    }
    vec3 tex = texture2D(uMap, vUv).rgb;
    // Gentle Universe-Sandbox exposure lift on the Milky Way dust clouds while keeping deep space pitch-black
    vec3 lifted = pow(max(tex, vec3(0.0)), vec3(0.86)) * 2.15;
    // Subtle warm-sepia galactic dust tint matching the reference universe enclosure
    vec3 col = lifted * vec3(1.14, 1.05, 0.94);
    // Preserve crisp black cosmic void between stars
    col = max(col - vec3(0.012), vec3(0.0));
    gl_FragColor = vec4(col, 1.0);
  }
`;

export interface SpaceBackdropProps {
  /** Retained for API compatibility with existing callers */
  starCount?: number;
  radius?: number;
}

export function SpaceBackdrop({ radius = 160 }: SpaceBackdropProps) {
  const { gl } = useThree();
  const meshRef = useRef<THREE.Mesh>(null);
  const matRef = useRef<THREE.ShaderMaterial>(null);

  const uniforms = useMemo(
    () => ({
      uMap: { value: null as THREE.Texture | null },
      uReady: { value: 0.0 },
    }),
    []
  );

  useEffect(() => {
    let disposed = false;
    const loader = new THREE.TextureLoader();
    let loadedTex: THREE.Texture | null = null;

    loader.load("/textures/milky_way_skybox.jpg", (tex) => {
      if (disposed) {
        tex.dispose();
        return;
      }
      loadedTex = tex;
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.anisotropy = Math.min(8, gl.capabilities.getMaxAnisotropy());
      tex.needsUpdate = true;

      if (matRef.current) {
        matRef.current.uniforms.uMap.value = tex;
        matRef.current.uniforms.uReady.value = 1.0;
        matRef.current.uniformsNeedUpdate = true;
      }
    });

    return () => {
      disposed = true;
      if (loadedTex) loadedTex.dispose();
    };
  }, [gl]);

  // Keep skybox centered on the camera so it behaves as an infinite 360° universe enclosure
  useFrame(({ camera }) => {
    if (meshRef.current) {
      meshRef.current.position.copy(camera.position);
    }
  });

  return (
    <mesh ref={meshRef} rotation={[0.42, 0.35, 0.32]} renderOrder={-10} frustumCulled={false}>
      <sphereGeometry args={[radius, 64, 40]} />
      <shaderMaterial
        ref={matRef}
        vertexShader={SKYBOX_VERT}
        fragmentShader={SKYBOX_FRAG}
        uniforms={uniforms}
        side={THREE.BackSide}
        depthWrite={false}
        depthTest={false}
      />
    </mesh>
  );
}
