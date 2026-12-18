/**
 * @file components/CosmicSphRenderer.tsx
 * @description 5-pass WebGL2 Screen-Space Fluid / Planetary Surface-Skin & Volumetric Bloom
 * renderer adapted from Cosmic Collisions (`glsl-draw.js`) and NASA SWIFT impact visuals
 * for ImpactTrace's real HDF5 SPH snapshots.
 *
 * Pipeline (executed inside Three.js WebGL2 `useFrame`):
 *  1. Sphere Impostor G-Buffer Pass (`rtG`, 3 MRT targets + depth):
 *     Renders every simulated SPH particle as a depth-writing 3D sphere anchored to the
 *     target planet's true physical radius so colliding bodies fill 40-55% of the viewport.
 *  2. Edge-Preserving Bilateral Blur (`rtA` horizontal -> `rtB` vertical):
 *     Melts packed particles into a continuous, solid 3D planetary skin while keeping loose
 *     ejecta clumps crisp.
 *  3. Sunlit Crust + Blazing Shock-Front Magma Pass (`rtLit`):
 *     Reconstructs smooth 3D normals, maps procedural oceans/continents/craters onto the
 *     deforming `home` coordinates (unshocked hemispheres remain cool & sunlit while shocked
 *     zones erupt into incandescent white-gold-orange magma with fissures & convection cells).
 *  4. Half-Resolution 2-Pass Separable Gaussian Bloom (`rtBloomA` -> `rtBloomB`):
 *     Creates the smooth volumetric orange-amber vapor halo around the molten planet and
 *     tidal arm (NASA / Kegerreis SWIFT look).
 *  5. Screen Composite + Velocity-Stretched Incandescent Ejecta Sparks:
 *     Composites `rtLit + bloom` over the galactic starfield and adds motion-streaked hot
 *     sparks flying off the collision front.
 */

import { useEffect, useMemo, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import type { BodyProfile, SphColorScales, SphTimeline } from "../types/impacttrace";
import { getPlanetVisualSpec } from "../utils/planetVisuals";
import { mapDensityToRgb, mapTemperatureToRgb } from "../utils/sphColormaps";

export type SphColorMode = "material" | "temperature" | "density";

const G_VERT = /* glsl */ `
  in vec3 position;
  in vec3 aColor;
  in vec4 aHome;
  in float aTemp;
  in float aPacked;

  uniform mat4 modelViewMatrix;
  uniform mat4 projectionMatrix;
  uniform float uRad;
  uniform float uPx;
  uniform float uMaxPt;

  out float vZc;
  out float vR;
  out float vPacked;
  out vec4 vMat;
  out vec4 vHome;

  void main() {
    vec4 e = modelViewMatrix * vec4(position, 1.0);
    vZc = e.z;
    // Packed planet surface expands smoothly into a continuous skin; loose ejecta stays fine & sharp (no ping-pong balls!)
    vR = uRad * mix(0.30, 1.42, smoothstep(0.18, 0.85, clamp(aPacked, 0.0, 1.0)));
    vPacked = aPacked;
    vMat = vec4(aColor, aTemp);
    vHome = aHome;
    gl_Position = projectionMatrix * e;
    gl_PointSize = clamp(2.15 * vR * uPx / max(-e.z, 0.08), 1.6, uMaxPt);
  }
`;

const G_FRAG = /* glsl */ `
  precision highp float;

  uniform float uP22;
  uniform float uP32;

  in float vZc;
  in float vR;
  in float vPacked;
  in vec4 vMat;
  in vec4 vHome;

  layout(location = 0) out vec4 oMat;
  layout(location = 1) out vec4 oDep;
  layout(location = 2) out vec4 oHome;

  void main() {
    vec2 d = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(d, d);
    if (r2 > 1.0) discard;
    float ze = min(vZc + vR * sqrt(1.0 - r2), -0.05);
    gl_FragDepth = ((uP22 * ze + uP32) / (-ze)) * 0.5 + 0.5;
    oMat = vMat;
    oDep = vec4(-ze, vPacked, 1.0, 1.0);
    oHome = vHome;
  }
`;

const QUAD_VERT = /* glsl */ `
  in vec3 position;
  out vec2 vUv;
  void main() {
    vUv = position.xy * 0.5 + 0.5;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const BLUR_FRAG = /* glsl */ `
  precision highp float;
  precision highp sampler2D;

  uniform sampler2D uMat;
  uniform sampler2D uDep;
  uniform sampler2D uHome;
  uniform ivec2 uDir;
  uniform int uTaps;
  uniform float uStep;
  uniform float uRange;
  uniform ivec2 uRes;

  layout(location = 0) out vec4 oMat;
  layout(location = 1) out vec4 oDep;
  layout(location = 2) out vec4 oHome;

  void main() {
    ivec2 me = ivec2(gl_FragCoord.xy);
    vec4 d0 = texelFetch(uDep, me, 0);
    float z0 = d0.r;
    float pk = d0.g;

    float cw = 0.0;
    float cs = 0.0;
    int ct = min(uTaps, 3);
    for (int i = -ct; i <= ct; i++) {
      float x = float(i) * uStep;
      ivec2 c = clamp(me + uDir * int(round(x)), ivec2(0), uRes - 1);
      float g = exp(-x * x / 6.0);
      vec4 dc = texelFetch(uDep, c, 0);
      cw += g;
      cs += g * dc.b;
    }
    float cov = cs / max(cw, 1e-5);

    if (z0 <= 0.0) {
      oMat = vec4(0.0);
      oDep = vec4(0.0, 0.0, cov, 1.0);
      oHome = vec4(0.0);
      return;
    }

    float sig = (float(uTaps) * uStep * 0.54 + 0.65) * mix(0.22, 1.0, clamp(pk, 0.0, 1.0));
    float ws = 0.0;
    float zs = 0.0;
    float pks = 0.0;
    vec4 ms = vec4(0.0);
    vec4 hs = vec4(0.0);

    for (int i = -uTaps; i <= uTaps; i++) {
      float x = float(i) * uStep;
      ivec2 c = clamp(me + uDir * int(round(x)), ivec2(0), uRes - 1);
      vec4 dc = texelFetch(uDep, c, 0);
      float z = dc.r;
      if (z <= 0.0) continue;
      float dz = (z - z0) / uRange;
      float w = exp(-x * x / (2.0 * sig * sig) - dz * dz);
      ws += w;
      zs += w * z;
      pks += w * dc.g;
      ms += w * texelFetch(uMat, c, 0);
      hs += w * texelFetch(uHome, c, 0);
    }

    oDep = vec4(zs / max(ws, 1e-5), pks / max(ws, 1e-5), cov, 1.0);
    oMat = ms / max(ws, 1e-5);
    oHome = hs / max(ws, 1e-5);
  }
`;

const SHADE_FRAG = /* glsl */ `
  precision highp float;
  precision highp sampler2D;

  uniform sampler2D uMat;
  uniform sampler2D uDep;
  uniform sampler2D uHome;
  uniform vec2 uInvP;
  uniform vec2 uRes;
  uniform vec3 uSunEye;
  uniform int uColorMode; // 0 = planetary skin + molten lava, 1 = temperature, 2 = density
  uniform float uTime;
  uniform vec3 uTarOcean;
  uniform vec3 uTarLand;
  uniform vec3 uTarSec;
  uniform float uTarOceanLvl;
  uniform vec3 uImpOcean;
  uniform vec3 uImpLand;
  uniform vec3 uImpSec;
  uniform float uImpOceanLvl;

  out vec4 oCol;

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
    for (int i = 0; i < 4; i++) {
      s += a * gnoise(p);
      p = p * 2.03 + vec3(11.7, 5.3, 7.9);
      a *= 0.5;
    }
    return s;
  }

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

  // Rich NASA / Kegerreis SWIFT molten palette (deep volcanic crimson -> burnt orange -> bright gold -> warm white-hot)
  vec3 planckGlow(float T) {
    if (T < 850.0) return vec3(0.0);
    float g = pow(clamp((T - 1100.0) / 14000.0, 0.0, 1.0), 0.72);
    float b = pow(clamp((T - 4200.0) / 18000.0, 0.0, 1.0), 2.1);
    float k = 1.95 * (1.0 - exp(-pow(max(T - 800.0, 0.0) / 4800.0, 1.2)));
    return vec3(1.0, g * 0.84, b * 0.68) * k;
  }

  vec3 posAt(ivec2 c) {
    float z = texelFetch(uDep, clamp(c, ivec2(0), ivec2(uRes) - 1), 0).r;
    vec2 ndc = (vec2(c) + 0.5) / uRes * 2.0 - 1.0;
    return vec3(ndc * uInvP * z, -z);
  }

  vec3 normalAt(ivec2 me, vec3 p) {
    vec3 pr = posAt(me + ivec2(1, 0));
    vec3 pl = posAt(me - ivec2(1, 0));
    vec3 pu = posAt(me + ivec2(0, 1));
    vec3 pd = posAt(me - ivec2(0, 1));
    float jump = -p.z * 14.0 * uInvP.x / uRes.x;
    bool hr = pr.z < 0.0 && abs(pr.z - p.z) < jump;
    bool hl = pl.z < 0.0 && abs(pl.z - p.z) < jump;
    bool hu = pu.z < 0.0 && abs(pu.z - p.z) < jump;
    bool hd = pd.z < 0.0 && abs(pd.z - p.z) < jump;
    vec3 r = pr - p;
    vec3 l = p - pl;
    vec3 u = pu - p;
    vec3 d = p - pd;
    vec3 dx = hr && hl ? (abs(r.z) < abs(l.z) ? r : l) : (hr ? r : (hl ? l : vec3(1.0, 0.0, 0.0)));
    vec3 dy = hu && hd ? (abs(u.z) < abs(d.z) ? u : d) : (hu ? u : (hd ? d : vec3(0.0, 1.0, 0.0)));
    vec3 n = cross(dx, dy);
    float nl = dot(n, n);
    if (nl < 1e-14 || any(isnan(n))) return vec3(0.0, 0.0, 1.0);
    n *= inversesqrt(nl);
    return n.z < 0.0 ? -n : n;
  }

  void main() {
    ivec2 me = ivec2(gl_FragCoord.xy);
    vec4 d = texelFetch(uDep, me, 0);
    float z = d.r;
    if (z <= 0.0) {
      oCol = vec4(0.0);
      return;
    }

    vec3 p = posAt(me);
    vec3 V = normalize(-p);
    vec3 N = normalAt(me, p);
    vec4 m = texelFetch(uMat, me, 0);
    vec4 hm = texelFetch(uHome, me, 0);

    float alpha = smoothstep(0.10, 0.42, d.b);
    if (alpha <= 0.01) {
      oCol = vec4(0.0);
      return;
    }

    // Scientific Temperature or Density Mode: vivid high-contrast colormap + crisp 3D depth cues
    if (uColorMode != 0) {
      float ndotl = dot(N, uSunEye);
      float shade = 0.90 + 0.16 * clamp(ndotl, -0.2, 1.0);
      oCol = vec4(m.rgb * shade, alpha);
      return;
    }

    // Materials / Planetary Surface Skin + Blazing Shock-Front Lava Mode
    float T = m.a;
    float metal = clamp(-hm.w, 0.0, 1.0);
    float crust = clamp(hm.w, 0.0, 1.0);
    float isImp = step(2.5, hm.w);
    float isSea = smoothstep(1.3, 1.8, hm.w);

    vec3 q = hm.xyz * 2.8;
    float cont = fbm(q);
    vec3 cr = craters(hm.xyz * 4.4, 0.58);
    // Crustal magma fissures & cooling lava plates (NASA Pages 1-2, 6-8)
    float fissure = 1.0 - smoothstep(0.0, 0.13, abs(fbm(q * 3.4 + vec3(uTime * 0.035))));
    float plateMask = smoothstep(-0.1, 0.35, fbm(q * 2.2 - vec3(0.0, uTime * 0.02, 0.0)));

    vec3 fw = fwidth(hm.xyz);
    vec3 fp = fwidth(p);
    float coh = 1.0 - smoothstep(2.5, 6.5, length(fw) / max(length(fp), 1e-6));

    // Sharper contrast: keep cool hemisphere crisp until T > 900 K, then char & erupt!
    float warm = smoothstep(820.0, 1450.0, T);
    float molten = smoothstep(1450.0, 2600.0, T);
    float plasma = smoothstep(6000.0, 16000.0, T);

    vec3 base = m.rgb;
    float waterMask = 0.0;
    vec3 alb = base;

    if (isSea > 0.05) {
      float oLvl = mix(uTarOceanLvl, uImpOceanLvl, isImp);
      vec3 oCol = mix(uTarOcean, uImpOcean, isImp);
      vec3 lCol = mix(uTarLand, uImpLand, isImp);
      vec3 sCol = mix(uTarSec, uImpSec, isImp);
      float thresh = mix(-0.10, 0.36, oLvl);
      float landM = smoothstep(thresh - 0.05, thresh + 0.06, cont);
      float deepM = smoothstep(thresh - 0.02, thresh - 0.30, cont);
      vec3 seaRgb = mix(oCol * 1.48 + vec3(0.0, 0.07, 0.10), oCol * 0.65, deepM);
      vec3 landRgb = mix(lCol, sCol, smoothstep(thresh, thresh + 0.45, cont));
      landRgb *= (1.0 - 0.25 * cr.y * coh);
      waterMask = (1.0 - landM) * isSea * coh * (1.0 - warm);
      alb = mix(landRgb, seaRgb, waterMask);
    } else if (crust > 0.1) {
      alb = mix(base * 0.58, base * 1.34, clamp(0.5 + cont * 0.9, 0.0, 1.0));
      alb = mix(alb, alb * 0.52, cr.y * 0.78 * coh);
      alb = mix(alb, alb * 1.28, cr.z * 0.55 * coh);
    }

    // Darken charred crust & basalt cooling plates on molten bodies
    alb = mix(alb, vec3(0.06, 0.03, 0.02), max(molten * 0.85, 0.55 * warm));
    alb *= (1.0 - 0.35 * metal);

    float ndotl = dot(N, uSunEye);
    float diff = clamp((ndotl + 0.09) / 1.09, 0.0, 1.0);
    vec3 sunCol = vec3(1.0, 0.98, 0.94) * 1.42;
    vec3 amb = vec3(0.055, 0.07, 0.105) * (0.75 + 0.25 * N.y);

    vec3 H = normalize(uSunEye + V);
    float specPow = mix(36.0, 130.0, waterMask);
    float specAmt = mix(0.04, 0.34, waterMask) + 0.22 * metal;
    float spec = pow(max(dot(N, H), 0.0), specPow) * specAmt * smoothstep(0.0, 0.22, ndotl);

    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    vec3 atmoTint = mix(vec3(0.90, 0.68, 0.48), vec3(0.36, 0.74, 1.0), isSea);
    vec3 rim = atmoTint * fresnel * (0.24 + 0.65 * smoothstep(-0.15, 0.55, ndotl)) * (1.0 - 0.65 * molten);

    // Incandescent magma glow: rich volcanic magma plates on the body; crisp embers on loose spray (never giant white orbs)
    float limb = 0.50 + 0.50 * max(dot(N, V), 0.0);
    float conv = 0.76 + 0.46 * fbm(p * 3.8 + vec3(uTime * 0.16, -uTime * 0.10, 0.0));
    float magmaPattern = mix(0.35 + 1.45 * fissure, 0.55 + 0.55 * (1.0 - plateMask), molten);
    float emMask = mix(magmaPattern, 1.05, plasma);
    float looseAtten = mix(0.42, 1.0, smoothstep(0.08, 0.75, d.g));
    vec3 glowCol = planckGlow(T) * limb * conv * emMask * looseAtten;

    // Keep HDR values > 1.0 in rtLit so the Gaussian Bloom pass picks up the molten shock front!
    vec3 col = alb * (diff * sunCol + amb) + sunCol * spec + rim + glowCol;
    oCol = vec4(col, alpha);
  }
`;

// Half-res separable Gaussian bloom (extract bright molten pixels on pass 0, blur on pass 1)
const BLOOM_BLUR_FRAG = /* glsl */ `
  precision highp float;
  precision highp sampler2D;

  in vec2 vUv;
  uniform sampler2D uTex;
  uniform vec2 uTexel;
  uniform vec2 uDir;
  uniform int uExtract;

  out vec4 oCol;

  vec3 sampleCol(vec2 uv) {
    vec4 c = texture(uTex, clamp(uv, vec2(0.001), vec2(0.999)));
    if (uExtract == 1) {
      float lum = max(c.r, max(c.g, c.b));
      float keep = smoothstep(0.62, 1.35, lum);
      return c.rgb * keep * c.a;
    }
    return c.rgb;
  }

  void main() {
    // 9-tap wide Gaussian kernel for soft NASA-style volumetric vapor/magma halo
    float weights[5] = float[5](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 sum = sampleCol(vUv) * weights[0];
    for (int i = 1; i < 5; i++) {
      vec2 off = uDir * uTexel * (float(i) * 2.4);
      sum += sampleCol(vUv + off) * weights[i];
      sum += sampleCol(vUv - off) * weights[i];
    }
    oCol = vec4(sum, 1.0);
  }
`;

const COMPOSITE_FRAG = /* glsl */ `
  precision highp float;
  precision highp sampler2D;

  in vec2 vUv;
  uniform sampler2D uLit;
  uniform sampler2D uBloom;
  uniform float uBloomStrength;

  out vec4 oCol;

  void main() {
    vec4 lit = texture(uLit, vUv);
    vec3 bloom = texture(uBloom, vUv).rgb * uBloomStrength;
    // Soft ACES-like filmic tone curve so blazing shock fronts glow richly without harsh clipping
    vec3 hdr = lit.rgb * lit.a + bloom;
    vec3 mapped = (hdr * (2.51 * hdr + 0.03)) / (hdr * (2.43 * hdr + 0.59) + 0.14);
    float bloomAlpha = clamp(max(bloom.r, max(bloom.g, bloom.b)) * 0.9, 0.0, 1.0);
    float outAlpha = clamp(max(lit.a, bloomAlpha), 0.0, 1.0);
    if (outAlpha < 0.005) discard;
    oCol = vec4(mapped / max(outAlpha, 0.05), outAlpha);
  }
`;

  // Crisp tiny incandescent ejecta sparks strictly on loose spray (never blobby circles on the planet!)
const SPARK_VERT = /* glsl */ `
  in vec3 position;
  in float aTemp;
  in float aPacked;
  uniform mat4 modelViewMatrix;
  uniform mat4 projectionMatrix;
  uniform float uPx;
  uniform float uRad;
  out float vTemp;

  void main() {
    vec4 e = modelViewMatrix * vec4(position, 1.0);
    vTemp = aTemp;
    if (aTemp < 1400.0 || aPacked > 0.28 || e.z > -0.1) {
      gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }
    gl_Position = projectionMatrix * e;
    float h = clamp((aTemp - 1400.0) / 9000.0, 0.0, 1.0);
    gl_PointSize = clamp((0.65 + 0.95 * h) * uRad * uPx / max(-e.z, 0.25), 1.5, 5.5);
  }
`;

const SPARK_FRAG = /* glsl */ `
  precision highp float;
  in float vTemp;
  out vec4 oCol;

  void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    float core = exp(-r2 * 8.5);
    float g = pow(clamp((vTemp - 1200.0) / 12000.0, 0.0, 1.0), 0.7);
    float b = pow(clamp((vTemp - 3600.0) / 15000.0, 0.0, 1.0), 2.0);
    float intensity = 0.38 * clamp((vTemp - 1400.0) / 6000.0, 0.15, 1.0);
    oCol = vec4(vec3(1.0, g, b) * intensity * core, 1.0);
  }
`;

export interface CosmicSphRendererProps {
  timeline: SphTimeline;
  /** Continuous playhead index in `[0, timeline.frames.length - 1]` for 60fps smooth interpolation */
  playheadRef: React.MutableRefObject<number>;
  colorMode: SphColorMode;
  colorScales: SphColorScales;
  cameraResetNonce: number;
  controlsRef: React.MutableRefObject<any>;
  targetProfile?: BodyProfile | null;
  impactorProfile?: BodyProfile | null;
}

export function CosmicSphRenderer({
  timeline,
  playheadRef,
  colorMode,
  colorScales,
  cameraResetNonce,
  controlsRef,
  targetProfile,
  impactorProfile,
}: CosmicSphRendererProps) {
  const { gl, camera, size } = useThree();

  const targetSpec = useMemo(
    () =>
      getPlanetVisualSpec({
        name: targetProfile?.name ?? "Earth",
        ironFraction: targetProfile?.iron_core_fraction ?? 0.32,
        waterFraction: targetProfile?.water_mass_fraction ?? 0.0,
        massEarth: targetProfile?.total_mass.value ?? 1.0,
      }),
    [targetProfile]
  );

  const impactorSpec = useMemo(
    () =>
      getPlanetVisualSpec({
        name: impactorProfile?.name ?? "Theia",
        ironFraction: impactorProfile?.iron_core_fraction ?? 0.3,
        waterFraction: impactorProfile?.water_mass_fraction ?? 0.0,
        massEarth: impactorProfile?.total_mass.value ?? 0.11,
      }),
    [impactorProfile]
  );

  // Precompute per-particle static attributes & planet-anchored hero scale
  const staticData = useMemo(() => {
    const f0 = timeline.frames[0];
    const n = f0 ? f0.positions_m.length : 1;
    const bodyIds = timeline.body_ids ?? [];
    const matIds = timeline.material_ids ?? [];

    const com = [
      [0, 0, 0],
      [0, 0, 0],
    ];
    const cnt = [0, 0];
    for (let i = 0; i < n; i++) {
      const b = bodyIds[i] === 1 ? 1 : 0;
      const p = f0.positions_m[i];
      com[b][0] += p[0];
      com[b][1] += p[1];
      com[b][2] += p[2];
      cnt[b]++;
    }
    for (let b = 0; b < 2; b++) {
      if (cnt[b] > 0) {
        com[b][0] /= cnt[b];
        com[b][1] /= cnt[b];
        com[b][2] /= cnt[b];
      }
    }
    const maxR = [1e6, 1e6];
    for (let i = 0; i < n; i++) {
      const b = bodyIds[i] === 1 ? 1 : 0;
      const p = f0.positions_m[i];
      const dx = p[0] - com[b][0];
      const dy = p[1] - com[b][1];
      const dz = p[2] - com[b][2];
      const r = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (r > maxR[b]) maxR[b] = r;
    }

    // Anchor world scale to the primary planet radius (R_target = 1.35 world units)
    // so colliding planets ALWAYS fill 40-55% of the viewport like NASA's video!
    const primaryRadiusM = Math.max(maxR[0], maxR[1] * 0.65, 2.5e6);
    const scale = 1.35 / primaryRadiusM;

    const homeArr = new Float32Array(n * 4);
    const baseColArr = new Float32Array(n * 3);
    const tarCol = new THREE.Color(targetSpec.baseHex);
    const impCol = new THREE.Color(impactorSpec.baseHex);
    const ironCol = new THREE.Color("#c97e3c");
    const waterCol = new THREE.Color("#1f87d6");

    // Track inner 40% core indices of target body to anchor camera smoothly to the primary remnant
    const coreIndices: number[] = [];

    for (let i = 0; i < n; i++) {
      const b = bodyIds[i] === 1 ? 1 : 0;
      const p = f0.positions_m[i];
      const invR = 1.0 / Math.max(maxR[b], 1e5);
      const hx = (p[0] - com[b][0]) * invR;
      const hy = (p[1] - com[b][1]) * invR;
      const hz = (p[2] - com[b][2]) * invR;
      homeArr[i * 4] = hx;
      homeArr[i * 4 + 1] = hy;
      homeArr[i * 4 + 2] = hz;

      if (b === 0 && hx * hx + hy * hy + hz * hz < 0.25 && coreIndices.length < 400) {
        coreIndices.push(i);
      }

      const mid = matIds[i] ?? 101;
      const isIron = mid === 100 || mid === 200 || mid === 300 || mid === 401 || mid === 402;
      const isWater = mid === 102 || mid === 202 || mid === 302 || mid === 304;
      const spec = b === 0 ? targetSpec : impactorSpec;

      if (isIron) {
        homeArr[i * 4 + 3] = -1.0;
        baseColArr[i * 3] = ironCol.r;
        baseColArr[i * 3 + 1] = ironCol.g;
        baseColArr[i * 3 + 2] = ironCol.b;
      } else if (isWater || spec.surfaceKind >= 1.8) {
        homeArr[i * 4 + 3] = b === 0 ? 2.0 : 3.0;
        const c = isWater ? waterCol : b === 0 ? tarCol : impCol;
        baseColArr[i * 3] = c.r;
        baseColArr[i * 3 + 1] = c.g;
        baseColArr[i * 3 + 2] = c.b;
      } else {
        homeArr[i * 4 + 3] = spec.surfaceKind;
        const c = b === 0 ? tarCol : impCol;
        baseColArr[i * 3] = c.r;
        baseColArr[i * 3 + 1] = c.g;
        baseColArr[i * 3 + 2] = c.b;
      }
    }

    const rTarWorld = maxR[0] * scale;
    const nTar = Math.max(cnt[0], 500);
    const particleRadWorld = Math.max(0.055, Math.min(0.28, (1.62 * rTarWorld) / Math.cbrt(nTar)));

    return { n, scale, homeArr, baseColArr, particleRadWorld, coreIndices };
  }, [timeline, targetSpec, impactorSpec]);

  const posArr = useMemo(() => new Float32Array(staticData.n * 3), [staticData.n]);
  const colArr = useMemo(() => new Float32Array(staticData.n * 3), [staticData.n]);
  const tempArr = useMemo(() => new Float32Array(staticData.n), [staticData.n]);
  const packedArr = useMemo(() => new Float32Array(staticData.n), [staticData.n]);

  // User-override tracking: if the user manually orbits/zooms, yield cinematic camera until R is pressed
  const userMovedCamRef = useRef(false);
  const primaryComRef = useRef(new THREE.Vector3(0, 0, 0));
  const cloudExtentRef = useRef(3.2);
  const desiredCamPosRef = useRef(new THREE.Vector3(2.2, 3.2, 9.6));
  const desiredTargetRef = useRef(new THREE.Vector3(0, 0, 0));

  useEffect(() => {
    userMovedCamRef.current = false;
  }, [cameraResetNonce, timeline]);

  useEffect(() => {
    const ctrl = controlsRef.current;
    if (!ctrl) return;
    const onStart = () => {
      userMovedCamRef.current = true;
    };
    ctrl.addEventListener("start", onStart);
    return () => {
      ctrl.removeEventListener("start", onStart);
    };
  }, [controlsRef]);

  const pipeline = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
    geom.setAttribute("aColor", new THREE.BufferAttribute(colArr, 3));
    geom.setAttribute("aHome", new THREE.BufferAttribute(staticData.homeArr, 4));
    geom.setAttribute("aTemp", new THREE.BufferAttribute(tempArr, 1));
    geom.setAttribute("aPacked", new THREE.BufferAttribute(packedArr, 1));

    const gMat = new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: G_VERT,
      fragmentShader: G_FRAG,
      uniforms: {
        uRad: { value: staticData.particleRadWorld },
        uPx: { value: 600.0 },
        uMaxPt: { value: 38.0 },
        uP22: { value: -1.0 },
        uP32: { value: -0.2 },
      },
      depthTest: true,
      depthWrite: true,
    });

    const gScene = new THREE.Scene();
    const gPoints = new THREE.Points(geom, gMat);
    gPoints.frustumCulled = false;
    gScene.add(gPoints);

    const quadGeom = new THREE.BufferGeometry();
    quadGeom.setAttribute(
      "position",
      new THREE.BufferAttribute(
        new Float32Array([-1, -1, 0, 1, -1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1, 1, 0]),
        3
      )
    );
    const orthoCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    const blurMat = new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: QUAD_VERT,
      fragmentShader: BLUR_FRAG,
      uniforms: {
        uMat: { value: null },
        uDep: { value: null },
        uHome: { value: null },
        uDir: { value: new THREE.Vector2(1, 0) },
        uTaps: { value: 8 },
        uStep: { value: 1.65 },
        uRange: { value: staticData.particleRadWorld * 5.2 },
        uRes: { value: new THREE.Vector2(800, 600) },
      },
      depthTest: false,
      depthWrite: false,
    });
    const blurScene = new THREE.Scene();
    blurScene.add(new THREE.Mesh(quadGeom, blurMat));

    const shadeMat = new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: QUAD_VERT,
      fragmentShader: SHADE_FRAG,
      uniforms: {
        uMat: { value: null },
        uDep: { value: null },
        uHome: { value: null },
        uInvP: { value: new THREE.Vector2(1, 1) },
        uRes: { value: new THREE.Vector2(800, 600) },
        uSunEye: { value: new THREE.Vector3(-0.72, 0.36, 0.58).normalize() },
        uColorMode: { value: 0 },
        uTime: { value: 0 },
        uTarOcean: { value: new THREE.Color(targetSpec.oceanHex) },
        uTarLand: { value: new THREE.Color(targetSpec.baseHex) },
        uTarSec: { value: new THREE.Color(targetSpec.secondaryHex) },
        uTarOceanLvl: { value: targetSpec.oceanLevel },
        uImpOcean: { value: new THREE.Color(impactorSpec.oceanHex) },
        uImpLand: { value: new THREE.Color(impactorSpec.baseHex) },
        uImpSec: { value: new THREE.Color(impactorSpec.secondaryHex) },
        uImpOceanLvl: { value: impactorSpec.oceanLevel },
      },
      depthTest: false,
      depthWrite: false,
    });
    const shadeScene = new THREE.Scene();
    shadeScene.add(new THREE.Mesh(quadGeom, shadeMat));

    const bloomBlurMat = new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: QUAD_VERT,
      fragmentShader: BLOOM_BLUR_FRAG,
      uniforms: {
        uTex: { value: null },
        uTexel: { value: new THREE.Vector2(1 / 400, 1 / 300) },
        uDir: { value: new THREE.Vector2(1, 0) },
        uExtract: { value: 1 },
      },
      depthTest: false,
      depthWrite: false,
    });
    const bloomBlurScene = new THREE.Scene();
    bloomBlurScene.add(new THREE.Mesh(quadGeom, bloomBlurMat));

    const compositeMat = new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: QUAD_VERT,
      fragmentShader: COMPOSITE_FRAG,
      uniforms: {
        uLit: { value: null },
        uBloom: { value: null },
        uBloomStrength: { value: 0.9 },
      },
      transparent: true,
      depthTest: false,
      depthWrite: false,
    });
    const compositeScene = new THREE.Scene();
    compositeScene.add(new THREE.Mesh(quadGeom, compositeMat));

    const sparkMat = new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: SPARK_VERT,
      fragmentShader: SPARK_FRAG,
      uniforms: {
        uPx: { value: 600.0 },
        uRad: { value: staticData.particleRadWorld },
      },
      transparent: true,
      depthTest: false,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const sparkScene = new THREE.Scene();
    const sparkPoints = new THREE.Points(geom, sparkMat);
    sparkPoints.frustumCulled = false;
    sparkScene.add(sparkPoints);

    return {
      geom,
      gMat,
      gScene,
      quadGeom,
      orthoCam,
      blurMat,
      blurScene,
      shadeMat,
      shadeScene,
      bloomBlurMat,
      bloomBlurScene,
      compositeMat,
      compositeScene,
      sparkMat,
      sparkScene,
    };
  }, [posArr, colArr, tempArr, packedArr, staticData, targetSpec, impactorSpec]);

  const rtRef = useRef<{
    w: number;
    h: number;
    bw: number;
    bh: number;
    rtG: THREE.WebGLRenderTarget;
    rtA: THREE.WebGLRenderTarget;
    rtB: THREE.WebGLRenderTarget;
    rtLit: THREE.WebGLRenderTarget;
    rtBloomA: THREE.WebGLRenderTarget;
    rtBloomB: THREE.WebGLRenderTarget;
  } | null>(null);

  useEffect(() => {
    const dpr = Math.min(gl.getPixelRatio(), 1.5);
    const w = Math.max(64, Math.floor(size.width * dpr));
    const h = Math.max(64, Math.floor(size.height * dpr));
    const bw = Math.max(32, Math.floor(w / 2));
    const bh = Math.max(32, Math.floor(h / 2));

    // Use full 32-bit FloatType for G-buffer & blur depth targets to eliminate 16-bit Lego staircase rings!
    const floatTexType = gl.extensions.has("EXT_color_buffer_float")
      ? THREE.FloatType
      : THREE.HalfFloatType;

    const makeMRT = (withDepth: boolean) =>
      new THREE.WebGLRenderTarget(w, h, {
        count: 3,
        type: floatTexType,
        minFilter: THREE.NearestFilter,
        magFilter: THREE.NearestFilter,
        depthBuffer: withDepth,
        stencilBuffer: false,
      });

    const makeSingle = (rw: number, rh: number) =>
      new THREE.WebGLRenderTarget(rw, rh, {
        type: THREE.HalfFloatType,
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        depthBuffer: false,
        stencilBuffer: false,
      });

    if (rtRef.current) {
      rtRef.current.rtG.dispose();
      rtRef.current.rtA.dispose();
      rtRef.current.rtB.dispose();
      rtRef.current.rtLit.dispose();
      rtRef.current.rtBloomA.dispose();
      rtRef.current.rtBloomB.dispose();
    }
    rtRef.current = {
      w,
      h,
      bw,
      bh,
      rtG: makeMRT(true),
      rtA: makeMRT(false),
      rtB: makeMRT(false),
      rtLit: makeSingle(w, h),
      rtBloomA: makeSingle(bw, bh),
      rtBloomB: makeSingle(bw, bh),
    };

    return () => {
      if (rtRef.current) {
        rtRef.current.rtG.dispose();
        rtRef.current.rtA.dispose();
        rtRef.current.rtB.dispose();
        rtRef.current.rtLit.dispose();
        rtRef.current.rtBloomA.dispose();
        rtRef.current.rtBloomB.dispose();
        rtRef.current = null;
      }
    };
  }, [gl, size.width, size.height]);

  useEffect(() => {
    return () => {
      pipeline.geom.dispose();
      pipeline.quadGeom.dispose();
      pipeline.gMat.dispose();
      pipeline.blurMat.dispose();
      pipeline.shadeMat.dispose();
      pipeline.bloomBlurMat.dispose();
      pipeline.compositeMat.dispose();
      pipeline.sparkMat.dispose();
    };
  }, [pipeline]);

  const lastPlayheadRef = useRef(-999);
  const lastColorModeRef = useRef<SphColorMode | null>(null);
  const sunWorldDir = useMemo(() => new THREE.Vector3(-0.78, 0.38, 0.52).normalize(), []);
  const sunEyeTmp = useMemo(() => new THREE.Vector3(), []);

  useFrame((state, delta) => {
    const rts = rtRef.current;
    if (!rts || timeline.frames.length === 0) return;

    const maxIdx = Math.max(1, timeline.frames.length - 1);
    const ph = Math.max(0, Math.min(timeline.frames.length - 1, playheadRef.current));
    const needBufferUpdate =
      Math.abs(ph - lastPlayheadRef.current) > 1e-4 || colorMode !== lastColorModeRef.current;

    if (needBufferUpdate) {
      lastPlayheadRef.current = ph;
      lastColorModeRef.current = colorMode;

      const idx0 = Math.floor(ph);
      const idx1 = Math.min(timeline.frames.length - 1, idx0 + 1);
      const frac = ph - idx0;
      const f0 = timeline.frames[idx0];
      const f1 = timeline.frames[idx1];
      const n = Math.min(staticData.n, f0.positions_m.length, f1.positions_m.length);
      const scale = staticData.scale;

      for (let i = 0; i < n; i++) {
        const p0 = f0.positions_m[i];
        const p1 = f1.positions_m[i];
        posArr[i * 3] = (p0[0] + (p1[0] - p0[0]) * frac) * scale;
        posArr[i * 3 + 1] = (p0[1] + (p1[1] - p0[1]) * frac) * scale;
        posArr[i * 3 + 2] = (p0[2] + (p1[2] - p0[2]) * frac) * scale;

        const t0 = f0.temperatures_k[i] ?? 300;
        const t1 = f1.temperatures_k[i] ?? t0;
        const tVal = t0 + (t1 - t0) * frac;
        tempArr[i] = tVal;

        const r0 = f0.densities_kg_m3[i] ?? 2000;
        const r1 = f1.densities_kg_m3[i] ?? r0;
        const rhoVal = r0 + (r1 - r0) * frac;
        packedArr[i] = Math.min(1.0, Math.max(0.0, (Math.log10(Math.max(rhoVal, 10)) - 2.0) / 1.55));

        if (colorMode === "temperature") {
          const [r, g, b] = mapTemperatureToRgb(tVal, colorScales.temperature);
          colArr[i * 3] = r;
          colArr[i * 3 + 1] = g;
          colArr[i * 3 + 2] = b;
        } else if (colorMode === "density") {
          const [r, g, b] = mapDensityToRgb(rhoVal, colorScales.density);
          colArr[i * 3] = r;
          colArr[i * 3 + 1] = g;
          colArr[i * 3 + 2] = b;
        } else {
          colArr[i * 3] = staticData.baseColArr[i * 3];
          colArr[i * 3 + 1] = staticData.baseColArr[i * 3 + 1];
          colArr[i * 3 + 2] = staticData.baseColArr[i * 3 + 2];
        }
      }

      // Compute primary remnant core COM + active system extent so both bodies & tidal debris stay framed!
      if (staticData.coreIndices.length > 0) {
        let cx = 0;
        let cy = 0;
        let cz = 0;
        for (let k = 0; k < staticData.coreIndices.length; k++) {
          const ci = staticData.coreIndices[k];
          cx += posArr[ci * 3];
          cy += posArr[ci * 3 + 1];
          cz += posArr[ci * 3 + 2];
        }
        const inv = 1 / staticData.coreIndices.length;
        primaryComRef.current.set(cx * inv, cy * inv, cz * inv);
      }
      // Sample every 16th particle to estimate active system radius around primary COM (no need to zoom out!)
      const com = primaryComRef.current;
      let sumD = 0;
      let sampleCount = 0;
      for (let i = 0; i < n; i += 16) {
        const dx = posArr[i * 3] - com.x;
        const dy = posArr[i * 3 + 1] - com.y;
        const dz = posArr[i * 3 + 2] - com.z;
        const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (d < 14.0) {
          sumD += d;
          sampleCount++;
        }
      }
      const meanD = sampleCount > 0 ? sumD / sampleCount : 2.2;
      cloudExtentRef.current = Math.max(2.6, Math.min(6.2, meanD * 1.9));

      pipeline.geom.setDrawRange(0, n);
      (pipeline.geom.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
      (pipeline.geom.getAttribute("aColor") as THREE.BufferAttribute).needsUpdate = true;
      (pipeline.geom.getAttribute("aTemp") as THREE.BufferAttribute).needsUpdate = true;
      (pipeline.geom.getAttribute("aPacked") as THREE.BufferAttribute).needsUpdate = true;
    }

    // Single Smart Cinematic Camera: gently orbits around the target body while dynamically
    // framing both colliding bodies + the full tidal debris arm with zero manual zooming needed
    if (!userMovedCamRef.current) {
      const progress = ph / maxIdx;
      const com = primaryComRef.current;
      const dist = Math.max(8.4, Math.min(13.2, cloudExtentRef.current * 2.15 + 2.8));
      const azim = 0.24 + progress * 0.48; // Gentle 28° cinematic orbital sweep around the collision
      const elev = 0.34 + 0.08 * Math.sin(progress * Math.PI); // ~20-24° oblique elevation showing disk & bodies
      const horiz = dist * Math.cos(elev);

      desiredTargetRef.current.set(com.x, com.y, com.z);
      desiredCamPosRef.current.set(
        com.x + horiz * Math.sin(azim),
        com.y + dist * Math.sin(elev),
        com.z + horiz * Math.cos(azim)
      );

      const lerpAlpha = 1 - Math.exp(-Math.min(delta, 0.1) * 3.5);
      camera.position.lerp(desiredCamPosRef.current, lerpAlpha);
      if (controlsRef.current) {
        controlsRef.current.target.lerp(desiredTargetRef.current, lerpAlpha);
        controlsRef.current.update();
      } else {
        camera.lookAt(desiredTargetRef.current);
      }
    }

    const pMat = camera.projectionMatrix.elements;
    const P00 = pMat[0];
    const P11 = pMat[5];
    const P22 = pMat[10];
    const P32 = pMat[14];
    const uPx = 0.5 * rts.h * P11;

    pipeline.gMat.uniforms.uPx.value = uPx;
    pipeline.gMat.uniforms.uP22.value = P22;
    pipeline.gMat.uniforms.uP32.value = P32;

    const prevAutoClear = gl.autoClear;
    const prevTarget = gl.getRenderTarget();

    // 1. Render Galactic Starfield to Screen
    gl.autoClear = true;
    gl.setRenderTarget(null);
    gl.render(state.scene, camera);

    // 2. Pass 1: Sphere Impostor G-Buffer -> rtG
    gl.setRenderTarget(rts.rtG);
    gl.setClearColor(0x000000, 0);
    gl.clear(true, true, false);
    gl.render(pipeline.gScene, camera);

    // 3. Pass 2A & 2B: Separable Bilateral Blur -> rtA -> rtB
    pipeline.blurMat.uniforms.uMat.value = rts.rtG.textures[0];
    pipeline.blurMat.uniforms.uDep.value = rts.rtG.textures[1];
    pipeline.blurMat.uniforms.uHome.value = rts.rtG.textures[2];
    pipeline.blurMat.uniforms.uDir.value.set(1, 0);
    pipeline.blurMat.uniforms.uRes.value.set(rts.w, rts.h);
    gl.setRenderTarget(rts.rtA);
    gl.clear(true, false, false);
    gl.render(pipeline.blurScene, pipeline.orthoCam);

    pipeline.blurMat.uniforms.uMat.value = rts.rtA.textures[0];
    pipeline.blurMat.uniforms.uDep.value = rts.rtA.textures[1];
    pipeline.blurMat.uniforms.uHome.value = rts.rtA.textures[2];
    pipeline.blurMat.uniforms.uDir.value.set(0, 1);
    gl.setRenderTarget(rts.rtB);
    gl.clear(true, false, false);
    gl.render(pipeline.blurScene, pipeline.orthoCam);

    // 4. Pass 3: Sunlit Crust + Blazing Shock-Front Lava -> rtLit (HDR)
    sunEyeTmp.copy(sunWorldDir).transformDirection(camera.matrixWorldInverse).normalize();
    pipeline.shadeMat.uniforms.uMat.value = rts.rtB.textures[0];
    pipeline.shadeMat.uniforms.uDep.value = rts.rtB.textures[1];
    pipeline.shadeMat.uniforms.uHome.value = rts.rtB.textures[2];
    pipeline.shadeMat.uniforms.uInvP.value.set(1.0 / Math.max(P00, 1e-5), 1.0 / Math.max(P11, 1e-5));
    pipeline.shadeMat.uniforms.uRes.value.set(rts.w, rts.h);
    pipeline.shadeMat.uniforms.uSunEye.value.copy(sunEyeTmp);
    pipeline.shadeMat.uniforms.uColorMode.value =
      colorMode === "material" ? 0 : colorMode === "temperature" ? 1 : 2;
    pipeline.shadeMat.uniforms.uTime.value = state.clock.elapsedTime;

    gl.setRenderTarget(rts.rtLit);
    gl.clear(true, false, false);
    gl.render(pipeline.shadeScene, pipeline.orthoCam);

    // 5. Pass 4A & 4B: Half-Res Volumetric Gaussian Bloom (strong in Materials, subtle glow in Temp/Density)
    pipeline.bloomBlurMat.uniforms.uTex.value = rts.rtLit.texture;
    pipeline.bloomBlurMat.uniforms.uTexel.value.set(1 / rts.bw, 1 / rts.bh);
    pipeline.bloomBlurMat.uniforms.uDir.value.set(1, 0);
    pipeline.bloomBlurMat.uniforms.uExtract.value = 1;
    gl.setRenderTarget(rts.rtBloomA);
    gl.clear(true, false, false);
    gl.render(pipeline.bloomBlurScene, pipeline.orthoCam);

    pipeline.bloomBlurMat.uniforms.uTex.value = rts.rtBloomA.texture;
    pipeline.bloomBlurMat.uniforms.uDir.value.set(0, 1);
    pipeline.bloomBlurMat.uniforms.uExtract.value = 0;
    gl.setRenderTarget(rts.rtBloomB);
    gl.clear(true, false, false);
    gl.render(pipeline.bloomBlurScene, pipeline.orthoCam);

    // 6. Pass 5: Filmic Composite (rtLit + Volumetric Bloom) + Hot Ejecta Sparks -> Screen
    pipeline.compositeMat.uniforms.uLit.value = rts.rtLit.texture;
    pipeline.compositeMat.uniforms.uBloom.value = rts.rtBloomB.texture;
    pipeline.compositeMat.uniforms.uBloomStrength.value =
      colorMode === "material" ? 0.92 : colorMode === "temperature" ? 0.55 : 0.20;

    gl.autoClear = false;
    gl.setRenderTarget(null);
    gl.render(pipeline.compositeScene, pipeline.orthoCam);

    if (colorMode === "material") {
      pipeline.sparkMat.uniforms.uPx.value = uPx;
      gl.render(pipeline.sparkScene, camera);
    }

    gl.setRenderTarget(prevTarget);
    gl.autoClear = prevAutoClear;
  }, 1);

  return null;
}
