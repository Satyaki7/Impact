/**
 * @file components/SunlitPlanetMesh.tsx
 * @description Procedural 3D sunlit planetary body shader adapted from Cosmic Collisions
 * (`glsl-draw.js`). Renders seamless 3D fBm continents/oceans with solar specular glint,
 * atmospheric cloud bands, or 3D cellular impact craters with ejecta rims, directional sunlight,
 * dark night-side terminator, and subtle Fresnel atmospheric rim lighting. Properly updates
 * Three.js shader uniforms reactively whenever the selected template or custom planet changes.
 */

import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { getPlanetVisualSpec } from "../utils/planetVisuals";

const PLANET_VERT = /* glsl */ `
  varying vec3 vNormalWorld;
  varying vec3 vLocalPos;
  varying vec3 vViewDir;

  void main() {
    vLocalPos = normalize(position);
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vNormalWorld = normalize(mat3(modelMatrix) * normal);
    vViewDir = normalize(cameraPosition - worldPos.xyz);
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const PLANET_FRAG = /* glsl */ `
  uniform vec3 uSunDir;
  uniform vec3 uBaseColor;
  uniform vec3 uSecondaryColor;
  uniform vec3 uOceanColor;
  uniform vec3 uAtmoColor;
  uniform float uOceanLevel;
  uniform float uCraterFill;
  uniform float uCloudStrength;
  uniform float uSeed;

  varying vec3 vNormalWorld;
  varying vec3 vLocalPos;
  varying vec3 vViewDir;

  float hash31(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
  }

  vec3 hash33(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
  }

  float gnoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = p - i;
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + vec3(0,0,0));
    float n100 = hash31(i + vec3(1,0,0));
    float n010 = hash31(i + vec3(0,1,0));
    float n110 = hash31(i + vec3(1,1,0));
    float n001 = hash31(i + vec3(0,0,1));
    float n101 = hash31(i + vec3(1,0,1));
    float n011 = hash31(i + vec3(0,1,1));
    float n111 = hash31(i + vec3(1,1,1));
    return mix(
      mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
      mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
      u.z
    ) * 2.0 - 1.0;
  }

  float fbm(vec3 p) {
    float s = 0.0;
    float a = 0.5;
    for (int i = 0; i < 5; i++) {
      s += a * gnoise(p);
      p = p * 2.03 + vec3(11.7, 5.3, 7.9);
      a *= 0.5;
    }
    return s;
  }

  // Cellular 3D impact craters adapted from Cosmic Collisions
  vec3 craters(vec3 p, float fill) {
    vec3 i = floor(p);
    vec3 f = p - i;
    float best = 9.0;
    float brr = 0.3;
    for (int z = -1; z <= 1; z++) {
      for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
          vec3 cc = i + vec3(float(x), float(y), float(z));
          vec3 g = hash33(cc);
          if (g.z > fill) continue;
          vec3 r = vec3(float(x), float(y), float(z)) + g * 0.7 + 0.15 - f;
          float rr = 0.22 + 0.24 * g.y;
          float dd = dot(r, r) / (rr * rr);
          if (dd < best) { best = dd; brr = rr; }
        }
      }
    }
    float d = sqrt(best);
    if (d > 2.2) return vec3(0.0);
    float wall = smoothstep(0.45, 1.0, d);
    float inside = -1.0 + 1.25 * wall;
    float outside = 0.24 * pow(1.0 - clamp((d - 1.0) / 0.7, 0.0, 1.0), 1.5);
    float h = (d < 1.0 ? inside : outside) * brr;
    float floorMask = d < 1.0 ? (1.0 - smoothstep(0.35, 0.75, d)) : 0.0;
    float rimMask = smoothstep(0.75, 1.0, d) * (1.0 - smoothstep(1.0, 1.65, d));
    return vec3(h, floorMask, rimMask);
  }

  void main() {
    vec3 N = normalize(vNormalWorld);
    vec3 L = normalize(uSunDir);
    vec3 V = normalize(vViewDir);
    vec3 sp = vLocalPos * 3.1 + vec3(uSeed * 3.7, uSeed * 1.9, uSeed * 2.3);

    float nVal = fbm(sp);
    vec3 cr = craters(vLocalPos * 4.8 + vec3(uSeed), uCraterFill);

    vec3 albedo = mix(uSecondaryColor, uBaseColor, smoothstep(-0.35, 0.45, nVal));
    float specStrength = 0.06;

    if (uOceanLevel > 0.05) {
      // Crisp sunlit continents, coastal shallows, deep sapphire oceans, and polar ice caps
      float thresh = mix(-0.12, 0.36, uOceanLevel);
      float landMask = smoothstep(thresh - 0.03, thresh + 0.04, nVal);
      float deepMask = smoothstep(thresh - 0.01, thresh - 0.28, nVal);
      vec3 shallowCol = uOceanColor * 1.62 + vec3(0.02, 0.12, 0.16);
      vec3 waterCol = mix(shallowCol, uOceanColor * 0.78, deepMask);
      float elev = smoothstep(thresh, thresh + 0.42, nVal);
      vec3 landCol = mix(uBaseColor * 1.18, uSecondaryColor * 1.15, elev);
      // Subtle polar ice caps on Earth & Ocean Worlds
      float polar = smoothstep(0.76, 0.90, abs(vLocalPos.y) + nVal * 0.14);
      landCol = mix(landCol, vec3(0.92, 0.95, 0.98), polar * 0.82);
      waterCol = mix(waterCol, vec3(0.88, 0.93, 0.98), polar * 0.72);
      albedo = mix(waterCol, landCol, landMask);
      specStrength = mix(0.28, 0.03, landMask);
    } else {
      // Bright, detailed sunlit rocky / cratered surface (no dull muddy tones)
      albedo = mix(albedo * 1.18, albedo * 0.58, cr.y * 0.80);
      albedo = mix(albedo, albedo * 1.38, cr.z * 0.55);
      specStrength = 0.05;
    }

    // Crisp atmospheric cloud swirls with subtle depth
    if (uCloudStrength > 0.02) {
      vec3 cp = vec3(vLocalPos.x * 2.6, vLocalPos.y * 5.0, vLocalPos.z * 2.6) + vec3(uSeed * 2.1);
      float cloud = smoothstep(0.04, 0.48, fbm(cp + vec3(fbm(cp * 1.8) * 0.52)));
      vec3 cloudCol = mix(vec3(0.98, 0.99, 1.0), uBaseColor * 1.32, uOceanLevel < 0.1 ? 0.65 : 0.04);
      albedo = mix(albedo, cloudCol, cloud * min(0.85, uCloudStrength * 1.55));
      specStrength *= (1.0 - cloud * 0.85);
    }

    // Perturb normal slightly from crater walls for crisp relief at terminator
    vec3 tangent = normalize(cross(N, abs(N.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    vec3 Nlit = normalize(N + tangent * cr.x * 0.52 * (1.0 - uCloudStrength * 0.7));

    float ndotl = dot(Nlit, L);
    float diff = smoothstep(-0.06, 0.88, ndotl);
    float ambient = 0.065;

    // Tight natural solar glint on oceans (eliminates giant plastic Phong blob!)
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(Nlit, H), 0.0), 140.0) * specStrength * smoothstep(0.0, 0.25, ndotl);

    // Bright Rayleigh atmospheric Fresnel halo on the sunlit limb
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.8);
    vec3 rim = uAtmoColor * fresnel * (0.32 + 0.95 * smoothstep(-0.12, 0.55, ndotl));

    vec3 col = albedo * (ambient + diff * 1.38) + vec3(1.0, 0.98, 0.94) * spec + rim;
    gl_FragColor = vec4(col, 1.0);
  }
`;

export interface SunlitPlanetMeshProps {
  name: string;
  radius: number;
  position: [number, number, number];
  ironFraction?: number;
  waterFraction?: number;
  massEarth?: number;
  seed?: number;
  spinRate?: number;
}

export function SunlitPlanetMesh({
  name,
  radius,
  position,
  ironFraction = 0.3,
  waterFraction = 0.0,
  massEarth = 1.0,
  seed,
  spinRate = 0.08,
}: SunlitPlanetMeshProps) {
  const meshRef = useRef<THREE.Mesh>(null);
  const matRef = useRef<THREE.ShaderMaterial>(null);

  const spec = useMemo(
    () =>
      getPlanetVisualSpec({
        name,
        ironFraction,
        waterFraction,
        massEarth,
        seedOverride: seed,
      }),
    [name, ironFraction, waterFraction, massEarth, seed]
  );

  // Create initial uniform dictionary once; mutate values in useEffect so R3F updates GPU live!
  const initialUniforms = useMemo(
    () => ({
      uSunDir: { value: new THREE.Vector3(-0.78, 0.38, 0.52).normalize() },
      uBaseColor: { value: new THREE.Color(spec.baseHex) },
      uSecondaryColor: { value: new THREE.Color(spec.secondaryHex) },
      uOceanColor: { value: new THREE.Color(spec.oceanHex) },
      uAtmoColor: { value: new THREE.Color(spec.atmoHex) },
      uOceanLevel: { value: spec.oceanLevel },
      uCraterFill: { value: spec.craterFill },
      uCloudStrength: { value: spec.cloudStrength },
      uSeed: { value: spec.seed },
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    []
  );

  useEffect(() => {
    const mat = matRef.current;
    if (!mat) return;
    mat.uniforms.uBaseColor.value.set(spec.baseHex);
    mat.uniforms.uSecondaryColor.value.set(spec.secondaryHex);
    mat.uniforms.uOceanColor.value.set(spec.oceanHex);
    mat.uniforms.uAtmoColor.value.set(spec.atmoHex);
    mat.uniforms.uOceanLevel.value = spec.oceanLevel;
    mat.uniforms.uCraterFill.value = spec.craterFill;
    mat.uniforms.uCloudStrength.value = spec.cloudStrength;
    mat.uniforms.uSeed.value = spec.seed;
    mat.uniformsNeedUpdate = true;
  }, [spec]);

  useFrame((_, delta) => {
    if (meshRef.current) {
      meshRef.current.rotation.y += delta * spinRate;
    }
  });

  return (
    <mesh ref={meshRef} position={position}>
      <sphereGeometry args={[radius, 48, 48]} />
      <shaderMaterial
        ref={matRef}
        vertexShader={PLANET_VERT}
        fragmentShader={PLANET_FRAG}
        uniforms={initialUniforms}
      />
    </mesh>
  );
}
