/**
 * UserAvatarModel.ts — Project Carousel Sketchbook Edition
 * ---------------------------------------------------------------------------
 * Complete standalone 3D companion avatar crafted in the EXACT same hand-drawn
 * Project Carousel aesthetic as MiCharacterModel.ts (read-only reference):
 *
 * 1. True-sRGB 2-band comic halftone cel shader (`createAvatarHalftoneCelMaterial`)
 *    with integrated 512x512 face compositing directly inside the opaque `skinMat`
 *    fragment shader (zero floating face planes, zero z-fighting, impossible to vanish).
 * 2. World-space normal-extruded `#1E2442` ink outline shader (`0.015` main, `0.010` fine)
 *    matching Mi's exact crisp line weight across head, hair, coat, scarf, and orb hands.
 * 3. Exact local `+Z` front orientation (`(0, 0, +1)`) matching `Math.atan2(dx, dz)`.
 * 4. Harmonious companion proportions (`~1.08x` Mi's height by default):
 *    - Sculpted oval chibi-storybook head (`radius ~0.275`, soft chin)
 *    - Tailored faceted open A-line traveler's coat over cream inner tunic,
 *      crisp vertical lapel seams, two tiny ink buttons, and optional cozy knit scarf
 *    - 4 genuinely sculpted parametric hair shells (`short_cropped`, `messy_bob`,
 *      `long_wavy` with gently swaying back drape, `ponytail` with ink ribbon & swaying plume)
 *    - Matching floating cream orb hands with `#1E2442` outlines
 * 5. First-Person POV support (`setFirstPersonHidden`) hiding body/head/hair cleanly
 *    while keeping the grounded contact shadow & world transform active.
 */

import * as THREE from 'three';
import type { AvatarHairStyle, AvatarTuneSection } from '../config/miTuneConfig';
import type { AvatarPosture, AvatarSitSurface } from './userAvatarState';

const INK_OUTLINE_HEX = '#1E2442';
const SKIN_HEX = '#fbf4ea';
const TUNIC_HEX = '#f4efe5';
const HAND_HEX = '#fcf8f2';
const BOOT_HEX = '#2a3044';
const NOOP_RAYCAST = () => {};

const COLOR_SPACE_INCLUDE = (THREE.ShaderChunk as Record<string, string>).colorspace_fragment
  ? '#include <colorspace_fragment>'
  : '#include <encodings_fragment>';

let _emptyFaceTex: THREE.DataTexture | null = null;
function getEmptyFaceTexture(): THREE.DataTexture {
  if (!_emptyFaceTex) {
    _emptyFaceTex = new THREE.DataTexture(new Uint8Array([0, 0, 0, 0]), 1, 1, THREE.RGBAFormat);
    _emptyFaceTex.needsUpdate = true;
  }
  return _emptyFaceTex;
}

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return Math.max(lo, Math.min(hi, v));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * clamp(t, 0, 1);
}

function maxZero(x: number): number {
  return x > 0 ? x : 0;
}

function createAvatarHalftoneCelMaterial(options: {
  hex: string;
  shadeFactor?: number;
  halftoneStrength?: number;
  dotScale?: number;
  faceMap?: THREE.Texture | null;
}): THREE.ShaderMaterial {
  const baseCol = new THREE.Color(options.hex);
  const hasFaceMap = Boolean(options.faceMap);
  return new THREE.ShaderMaterial({
    uniforms: {
      uBaseColor: { value: baseCol },
      uShadeFactor: { value: options.shadeFactor ?? 0.82 },
      uHalftoneStrength: { value: options.halftoneStrength ?? 0.34 },
      uDotScale: { value: options.dotScale ?? 5.5 },
      uLightDir: { value: new THREE.Vector3(0.38, 0.8, 0.56).normalize() },
      uHasFaceMap: { value: hasFaceMap ? 1.0 : 0.0 },
      uFaceMap: { value: options.faceMap ?? getEmptyFaceTexture() },
    },
    vertexShader: /* glsl */ `
      attribute vec2 aFaceUv;
      varying vec3 vWorldNormal;
      varying vec2 vFaceUv;
      varying float vFrontMask;
      void main() {
        vFaceUv = aFaceUv;
        vFrontMask = normal.z;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uBaseColor;
      uniform float uShadeFactor;
      uniform float uHalftoneStrength;
      uniform float uDotScale;
      uniform vec3 uLightDir;
      uniform float uHasFaceMap;
      uniform sampler2D uFaceMap;

      varying vec3 vWorldNormal;
      varying vec2 vFaceUv;
      varying float vFrontMask;

      void main() {
        vec3 col = uBaseColor;
        float ndl = dot(normalize(vWorldNormal), normalize(uLightDir));

        // Crisp 2-band Project Carousel cel shading
        float shadeMask = 1.0 - smoothstep(0.04, 0.14, ndl);
        vec3 shadedCol = col * uShadeFactor;

        // Subtle rotated 30-degree comic halftone dots on shaded hemisphere
        if (uHalftoneStrength > 0.01 && shadeMask > 0.02) {
          float angle = 0.5236;
          float s = sin(angle);
          float c = cos(angle);
          vec2 rotCoord = vec2(
            gl_FragCoord.x * c - gl_FragCoord.y * s,
            gl_FragCoord.x * s + gl_FragCoord.y * c
          );
          vec2 cell = fract(rotCoord / uDotScale) - 0.5;
          float dist = length(cell);
          float dotRadius = mix(0.24, 0.36, clamp(-ndl * 0.5 + 0.5, 0.0, 1.0));
          float dotHit = 1.0 - smoothstep(dotRadius - 0.06, dotRadius + 0.06, dist);
          shadedCol = mix(shadedCol, col * (uShadeFactor * 0.74), dotHit * uHalftoneStrength);
        }

        vec3 finalCol = mix(col, shadedCol, shadeMask);

        // Integrated 512x512 face compositing inside opaque head shader (zero z-fighting)
        if (
          uHasFaceMap > 0.5 &&
          vFrontMask > 0.18 &&
          vFaceUv.x >= 0.0 && vFaceUv.x <= 1.0 &&
          vFaceUv.y >= 0.0 && vFaceUv.y <= 1.0
        ) {
          vec4 faceSample = texture2D(uFaceMap, vFaceUv);
          finalCol = mix(finalCol, faceSample.rgb, faceSample.a);
        }

        gl_FragColor = vec4(finalCol, 1.0);
        #include <tonemapping_fragment>
        ${COLOR_SPACE_INCLUDE}
      }
    `,
  });
}

function createAvatarOutlineMaterial(
  outlineHex: string,
  thickness = 0.015,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: new THREE.Color(outlineHex) },
      uThickness: { value: thickness },
    },
    vertexShader: /* glsl */ `
      uniform float uThickness;
      void main() {
        vec3 displaced = position + normalize(normal) * uThickness;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(displaced, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      void main() {
        gl_FragColor = vec4(uColor, 1.0);
        #include <tonemapping_fragment>
        ${COLOR_SPACE_INCLUDE}
      }
    `,
    side: THREE.BackSide,
    depthWrite: true,
  });
}

function ensureDummyFaceUv(geo: THREE.BufferGeometry): THREE.BufferGeometry {
  if (!geo.getAttribute('aFaceUv')) {
    const count = geo.getAttribute('position').count;
    const arr = new Float32Array(count * 2);
    arr.fill(-1);
    geo.setAttribute('aFaceUv', new THREE.BufferAttribute(arr, 2));
  }
  return geo;
}

// ---------------------------------------------------------------------------
// Parametric Head, Coat & 4 Sculpted Hair Geometries (exact +Z front)
// ---------------------------------------------------------------------------

function avatarHeadRadius(u: number): number {
  const t = (u - 0.5) * 2.0;
  const rSphere = Math.sqrt(maxZero(1.0 - t * t));
  let r = Math.pow(rSphere, 0.86) * 0.278;
  // Soft oval chin taper
  if (u < 0.24) {
    r *= 0.84 + 0.16 * (u / 0.24);
  }
  return r;
}

function evalAvatarHeadSurface(u: number, phi: number, radialOffset = 0): THREE.Vector3 {
  const localY = u * 0.57;
  const r = avatarHeadRadius(u) + radialOffset;
  const rx = r * 1.02;
  let rz = r * 0.94;
  const frontFactor = maxZero(Math.cos(phi));
  rz *= 1.0 - 0.055 * Math.pow(frontFactor, 2.0) * Math.sin(u * Math.PI);
  return new THREE.Vector3(Math.sin(phi) * rx, localY, Math.cos(phi) * rz);
}

function buildAvatarHeadGeometry(segU = 26, segPhi = 40): THREE.BufferGeometry {
  const uMin = 0.05;
  const uMax = 0.8;
  const phiMax = 0.82;

  const positions: number[] = [];
  const uvs: number[] = [];
  const faceUvs: number[] = [];
  const indices: number[] = [];

  for (let iu = 0; iu <= segU; iu++) {
    const u = iu / segU;
    const faceV = (u - uMin) / (uMax - uMin);
    for (let ip = 0; ip <= segPhi; ip++) {
      const v = ip / segPhi;
      const phi = (v - 0.5) * Math.PI * 2;
      const p = evalAvatarHeadSurface(u, phi, 0);
      positions.push(p.x, p.y, p.z);
      uvs.push(v, u);
      const faceU = (phi / phiMax) * 0.5 + 0.5;
      faceUvs.push(faceU, faceV);
    }
  }

  const stride = segPhi + 1;
  for (let iu = 0; iu < segU; iu++) {
    for (let ip = 0; ip < segPhi; ip++) {
      const a = iu * stride + ip;
      const b = a + 1;
      const c = (iu + 1) * stride + ip;
      const d = c + 1;
      indices.push(a, b, d);
      indices.push(a, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aFaceUv', new THREE.Float32BufferAttribute(faceUvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Shared double-walled smooth parametric hair shell builder (zero floating spheres!).
 * Given a hem profile function `hemYFn(phi)`, builds a seamless inner+outer cap
 * with clean silhouette rim and uniform normal-extruded `#1E2442` ink outline.
 */
function buildParametricHairShell(opts: {
  crownY: number;
  maxRadius: number;
  thickness: number;
  hemYFn: (phi: number) => number;
  flareBack?: number;
  segT?: number;
  segPhi?: number;
}): THREE.BufferGeometry {
  const segT = opts.segT ?? 18;
  const segPhi = opts.segPhi ?? 56;
  const flareBack = opts.flareBack ?? 0;

  function evalHairPoint(t: number, phi: number, isInner: boolean): THREE.Vector3 {
    const hemY = opts.hemYFn(phi);
    const localY = lerp(opts.crownY, hemY, t);
    const h = clamp(localY / opts.crownY, 0, 1);

    let rOuter: number;
    if (h >= 0.48) {
      const k = (h - 0.48) / 0.52;
      rOuter = opts.maxRadius * Math.pow(maxZero(1.0 - Math.pow(k, 2.15)), 1.0 / 2.15);
    } else {
      const k = (0.48 - h) / 0.48;
      rOuter = opts.maxRadius * (1.0 - 0.24 * Math.pow(k, 1.55));
    }

    const backFactor = maxZero(-Math.cos(phi));
    rOuter += flareBack * backFactor * Math.pow(t, 1.4);

    const rx = rOuter * 1.015;
    const rzBase = rOuter * 0.96;

    // Hug the forehead smoothly right above the eyebrows so bangs never poke awkwardly
    const frontF = maxZero(Math.cos(phi));
    const uHead = clamp(localY / 0.57, 0, 1);
    const headZ = evalAvatarHeadSurface(uHead, phi, 0).z;
    const snugZ = frontF > 0.35 ? headZ / Math.max(0.26, Math.cos(phi)) + 0.022 : rzBase;
    const bangMask =
      Math.pow(frontF, 2.4) *
      clamp((localY - 0.32) / 0.09, 0, 1) *
      (1.0 - clamp((localY - 0.55) / 0.1, 0, 1));
    const rz = lerp(rzBase, Math.min(rzBase, snugZ), bangMask);

    const inset = isInner
      ? opts.thickness * Math.sin(clamp(t * 2.5, 0, 1) * (Math.PI * 0.5))
      : 0;

    return new THREE.Vector3(
      Math.sin(phi) * maxZero(rx - inset),
      isInner && t < 0.05 ? localY - 0.012 : localY,
      Math.cos(phi) * maxZero(rz - inset),
    );
  }

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const stride = segPhi + 1;

  for (let it = 0; it <= segT; it++) {
    const t = it / segT;
    for (let ip = 0; ip <= segPhi; ip++) {
      const pf = ip / segPhi;
      const phi = (pf - 0.5) * Math.PI * 2;
      const p = evalHairPoint(t, phi, false);
      positions.push(p.x, p.y, p.z);
      uvs.push(pf, t);
    }
  }
  const innerOffset = (segT + 1) * stride;
  for (let it = 0; it <= segT; it++) {
    const t = it / segT;
    for (let ip = 0; ip <= segPhi; ip++) {
      const pf = ip / segPhi;
      const phi = (pf - 0.5) * Math.PI * 2;
      const p = evalHairPoint(t, phi, true);
      positions.push(p.x, p.y, p.z);
      uvs.push(pf, t);
    }
  }

  // Outer shell faces
  for (let it = 0; it < segT; it++) {
    for (let ip = 0; ip < segPhi; ip++) {
      const a = it * stride + ip;
      const b = a + 1;
      const c = (it + 1) * stride + ip;
      const d = c + 1;
      indices.push(a, d, b);
      indices.push(a, c, d);
    }
  }
  // Inner shell faces
  for (let it = 0; it < segT; it++) {
    for (let ip = 0; ip < segPhi; ip++) {
      const a = innerOffset + it * stride + ip;
      const b = a + 1;
      const c = innerOffset + (it + 1) * stride + ip;
      const d = c + 1;
      indices.push(a, b, d);
      indices.push(a, d, c);
    }
  }
  // Stitch bottom hem cleanly between outer & inner walls
  const botO = segT * stride;
  const botI = innerOffset + segT * stride;
  for (let ip = 0; ip < segPhi; ip++) {
    indices.push(botO + ip, botI + ip + 1, botO + ip + 1);
    indices.push(botO + ip, botI + ip, botI + ip + 1);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return ensureDummyFaceUv(geo);
}

function buildShortCroppedShell(): THREE.BufferGeometry {
  return buildParametricHairShell({
    crownY: 0.645,
    maxRadius: 0.335,
    thickness: 0.018,
    hemYFn: (phi) => {
      const absP = Math.abs(phi);
      // Side-swept layered forehead fringe well above eyes
      let bangY = 0.405 + phi * 0.032;
      const notch = Math.abs(phi - 0.24);
      if (notch < 0.14) bangY += 0.068 * (1 - notch / 0.14);
      const notch2 = Math.abs(phi + 0.32);
      if (notch2 < 0.11) bangY += 0.048 * (1 - notch2 / 0.11);

      // Soft cheek-skimming side locks transitioning to neat short nape
      const sideLockY = 0.18;
      const napeY = 0.115;
      if (absP <= 0.72) return bangY;
      if (absP <= 1.18) {
        const s = (absP - 0.72) / 0.46;
        return lerp(bangY, sideLockY, s * s * (3 - 2 * s));
      }
      const s = clamp((absP - 1.18) / 0.9, 0, 1);
      return lerp(sideLockY, napeY, s * s * (3 - 2 * s));
    },
  });
}

function buildMessyBobShell(): THREE.BufferGeometry {
  return buildParametricHairShell({
    crownY: 0.655,
    maxRadius: 0.348,
    thickness: 0.02,
    flareBack: 0.015,
    hemYFn: (phi) => {
      const absP = Math.abs(phi);
      // Soft slightly tousled bangs with asymmetric part well above the eyes
      let bangY = 0.392;
      for (const [nc, amp, hw] of [
        [-0.24, 0.088, 0.13],
        [0.26, 0.068, 0.115],
      ]) {
        const d = Math.abs(phi - nc);
        if (d < hw) bangY += amp * (1 - d / hw);
      }
      // Graceful chin-length bob framing cheeks and tucking neatly near collar
      const backY = 0.012 + maxZero(-Math.cos(phi)) * 0.018;
      if (absP <= 0.76) return bangY;
      if (absP >= 0.92) return backY;
      const s = (absP - 0.76) / 0.16;
      return lerp(bangY, backY, s * s * (3 - 2 * s));
    },
  });
}

function buildLongWavyCapShell(): THREE.BufferGeometry {
  return buildParametricHairShell({
    crownY: 0.655,
    maxRadius: 0.346,
    thickness: 0.019,
    hemYFn: (phi) => {
      const absP = Math.abs(phi);
      // Center-parted soft curtain bangs
      let bangY = 0.395;
      const part = Math.abs(phi);
      if (part < 0.24) bangY += 0.085 * (1 - part / 0.24);
      const sideDrapeY = -0.06;
      if (absP <= 0.74) return bangY;
      if (absP >= 0.96) return sideDrapeY;
      const s = (absP - 0.74) / 0.22;
      return lerp(bangY, sideDrapeY, s * s * (3 - 2 * s));
    },
  });
}

/**
 * Flowing draped back hair veil for `long_wavy` that mounts on its own pivot
 * so it tilts gently with walking stride!
 */
function buildLongWavyBackDrape(segY = 12, segPhi = 22): THREE.BufferGeometry {
  const yTop = 0.36;
  const yBot = -0.44;
  const thick = 0.022;

  function evalDrape(yf: number, pf: number, isInner: boolean): THREE.Vector3 {
    const y = lerp(yTop, yBot, yf);
    const phi = lerp(Math.PI * 0.56, Math.PI * 1.44, pf);
    const wave = Math.sin(yf * Math.PI * 2.2) * 0.018 * yf;
    const baseR = lerp(0.325, 0.375, Math.pow(yf, 0.85)) + wave;
    const r = isInner ? baseR - thick : baseR;
    return new THREE.Vector3(Math.sin(phi) * r * 1.02, y, Math.cos(phi) * r * 0.92);
  }

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const stride = segPhi + 1;

  for (let iy = 0; iy <= segY; iy++) {
    for (let ip = 0; ip <= segPhi; ip++) {
      const p = evalDrape(iy / segY, ip / segPhi, false);
      positions.push(p.x, p.y, p.z);
      uvs.push(ip / segPhi, iy / segY);
    }
  }
  const innerOff = (segY + 1) * stride;
  for (let iy = 0; iy <= segY; iy++) {
    for (let ip = 0; ip <= segPhi; ip++) {
      const p = evalDrape(iy / segY, ip / segPhi, true);
      positions.push(p.x, p.y, p.z);
      uvs.push(ip / segPhi, iy / segY);
    }
  }
  for (let iy = 0; iy < segY; iy++) {
    for (let ip = 0; ip < segPhi; ip++) {
      const a = iy * stride + ip;
      const b = a + 1;
      const c = (iy + 1) * stride + ip;
      const d = c + 1;
      indices.push(a, d, b);
      indices.push(a, c, d);
    }
  }
  for (let iy = 0; iy < segY; iy++) {
    for (let ip = 0; ip < segPhi; ip++) {
      const a = innerOff + iy * stride + ip;
      const b = a + 1;
      const c = innerOff + (iy + 1) * stride + ip;
      const d = c + 1;
      indices.push(a, b, d);
      indices.push(a, d, c);
    }
  }
  const botO = segY * stride;
  const botI = innerOff + segY * stride;
  for (let ip = 0; ip < segPhi; ip++) {
    indices.push(botO + ip, botI + ip + 1, botO + ip + 1);
    indices.push(botO + ip, botI + ip, botI + ip + 1);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return ensureDummyFaceUv(geo);
}

function buildPonytailCapShell(): THREE.BufferGeometry {
  return buildParametricHairShell({
    crownY: 0.648,
    maxRadius: 0.336,
    thickness: 0.018,
    hemYFn: (phi) => {
      const absP = Math.abs(phi);
      // Clean swept-back cap with delicate forehead bangs
      let bangY = 0.415;
      const center = Math.abs(phi - 0.08);
      if (center < 0.22) bangY += 0.068 * (1 - center / 0.22);
      const backY = 0.14;
      if (absP <= 0.72) return bangY;
      if (absP >= 1.12) return backY;
      const s = (absP - 0.72) / 0.4;
      return lerp(bangY, backY, s * s * (3 - 2 * s));
    },
  });
}

function buildPonytailPlumeGeometry(): THREE.BufferGeometry {
  // Smoothly tapered curved teardrop plume via LatheGeometry bent gently backward
  const pts: THREE.Vector2[] = [
    new THREE.Vector2(0.004, 0.04),
    new THREE.Vector2(0.068, 0.01),
    new THREE.Vector2(0.115, -0.09),
    new THREE.Vector2(0.125, -0.22),
    new THREE.Vector2(0.096, -0.35),
    new THREE.Vector2(0.046, -0.46),
    new THREE.Vector2(0.004, -0.52),
  ];
  const geo = new THREE.LatheGeometry(pts, 14);
  const pos = geo.getAttribute('position');
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const t = clamp(-y / 0.52, 0, 1);
    // Natural graceful S-curve sweep behind the head
    const curveZ = -Math.sin(t * Math.PI * 0.75) * 0.14 - t * 0.05;
    pos.setZ(i, z + curveZ);
  }
  geo.computeVertexNormals();
  return ensureDummyFaceUv(geo);
}

// Tailored A-Line Traveler's Coat & Inner Tunic (exact Project Carousel craft!)
function tunicRadiusAtY(y: number): number {
  const u = clamp(y / 0.79, 0, 1);
  return lerp(0.41, 0.195, Math.pow(u, 0.94));
}

function buildInnerTunicGeometry(): THREE.BufferGeometry {
  const pts: THREE.Vector2[] = [new THREE.Vector2(0.002, 0.05)];
  const steps = 8;
  for (let i = 0; i <= steps; i++) {
    const y = lerp(0.05, 0.79, i / steps);
    pts.push(new THREE.Vector2(tunicRadiusAtY(y), y));
  }
  pts.push(new THREE.Vector2(0.002, 0.79));
  return ensureDummyFaceUv(new THREE.LatheGeometry(pts, 12));
}

function buildTailoredOpenCoatGeometry(segY = 8, segPhi = 12): THREE.BufferGeometry {
  const yMin = 0.085;
  const yMax = 0.795;
  const thick = 0.022;

  function evalCoat(iyFrac: number, ipFrac: number, isInner: boolean): THREE.Vector3 {
    const y = lerp(yMin, yMax, iyFrac);
    // Clean tailored vertical front opening revealing cream inner tunic
    const halfGap = lerp(0.28, 0.15, iyFrac);
    const phi = lerp(halfGap, Math.PI * 2 - halfGap, ipFrac);
    const rBase = tunicRadiusAtY(y) + 0.024;
    const r = isInner ? rBase - thick : rBase;
    return new THREE.Vector3(Math.sin(phi) * r, y, Math.cos(phi) * r);
  }

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const stride = segPhi + 1;

  for (let iy = 0; iy <= segY; iy++) {
    for (let ip = 0; ip <= segPhi; ip++) {
      const p = evalCoat(iy / segY, ip / segPhi, false);
      positions.push(p.x, p.y, p.z);
      uvs.push(ip / segPhi, iy / segY);
    }
  }
  const innerOffset = (segY + 1) * stride;
  for (let iy = 0; iy <= segY; iy++) {
    for (let ip = 0; ip <= segPhi; ip++) {
      const p = evalCoat(iy / segY, ip / segPhi, true);
      positions.push(p.x, p.y, p.z);
      uvs.push(ip / segPhi, iy / segY);
    }
  }
  for (let iy = 0; iy < segY; iy++) {
    for (let ip = 0; ip < segPhi; ip++) {
      const a = iy * stride + ip;
      const b = a + 1;
      const c = (iy + 1) * stride + ip;
      const d = c + 1;
      indices.push(a, b, d);
      indices.push(a, d, c);
    }
  }
  for (let iy = 0; iy < segY; iy++) {
    for (let ip = 0; ip < segPhi; ip++) {
      const a = innerOffset + iy * stride + ip;
      const b = a + 1;
      const c = innerOffset + (iy + 1) * stride + ip;
      const d = c + 1;
      indices.push(a, d, b);
      indices.push(a, c, d);
    }
  }
  // Stitch hem, collar edge, and both vertical coat lapel edges cleanly
  for (let ip = 0; ip < segPhi; ip++) {
    indices.push(ip, innerOffset + ip + 1, innerOffset + ip);
    indices.push(ip, ip + 1, innerOffset + ip + 1);
  }
  const topO = segY * stride;
  const topI = innerOffset + segY * stride;
  for (let ip = 0; ip < segPhi; ip++) {
    indices.push(topO + ip, topI + ip, topI + ip + 1);
    indices.push(topO + ip, topI + ip + 1, topO + ip + 1);
  }
  for (let iy = 0; iy < segY; iy++) {
    const o0 = iy * stride;
    const o1 = (iy + 1) * stride;
    const i0 = innerOffset + iy * stride;
    const i1 = innerOffset + (iy + 1) * stride;
    indices.push(o0, i0, i1);
    indices.push(o0, i1, o1);

    const ro0 = iy * stride + segPhi;
    const ro1 = (iy + 1) * stride + segPhi;
    const ri0 = innerOffset + iy * stride + segPhi;
    const ri1 = innerOffset + (iy + 1) * stride + segPhi;
    indices.push(ro0, ri1, ri0);
    indices.push(ro0, ro1, ri1);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return ensureDummyFaceUv(geo);
}

function buildSoftCollarGeometry(): THREE.BufferGeometry {
  const geo = new THREE.TorusGeometry(0.195, 0.048, 12, 24);
  geo.rotateX(Math.PI / 2);
  geo.scale(1.03, 0.82, 1.0);
  geo.computeVertexNormals();
  return ensureDummyFaceUv(geo);
}

function buildKnitScarfWrapGeometry(): THREE.BufferGeometry {
  const geo = new THREE.TorusGeometry(0.206, 0.062, 14, 26);
  geo.rotateX(Math.PI / 2);
  geo.scale(1.05, 0.9, 1.02);
  geo.computeVertexNormals();
  return ensureDummyFaceUv(geo);
}

function buildScarfTailGeometry(): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  shape.moveTo(-0.048, 0);
  shape.lineTo(0.048, 0);
  shape.lineTo(0.056, -0.25);
  shape.lineTo(-0.056, -0.25);
  shape.closePath();
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 0.03,
    bevelEnabled: true,
    bevelThickness: 0.008,
    bevelSize: 0.008,
    bevelSegments: 2,
  });
  geo.translate(0, 0, -0.015);
  geo.computeVertexNormals();
  return ensureDummyFaceUv(geo);
}

export interface AvatarFrameUpdate {
  dt: number;
  elapsed: number;
  speed: number;
  posture: AvatarPosture;
  sitSurface: AvatarSitSurface;
  waveProgress: number; // 0 when not waving, 0..1 while waving
  spawnRingAge: number; // < 0 or >= 1 hidden, 0..1 expanding ink ring
  activeGesture?: 'none' | 'wave' | 'clap' | 'nod' | 'spin' | 'beckon' | 'hug';
  gestureProgress?: number; // 0..1 normalized duration of active gesture
  hugBlend?: number; // 0..1 smooth hug embrace blend
  forwardLeanRad?: number; // subtle velocity forward lean (±4° max)
  bankRollRad?: number; // subtle velocity turn bank (±4° max)
}

export class UserAvatarRig {
  public readonly root: THREE.Group;
  private readonly bodyPivot: THREE.Group;
  private readonly headPivot: THREE.Group;
  private readonly leftHand: THREE.Group;
  private readonly rightHand: THREE.Group;
  private readonly leftFoot: THREE.Group;
  private readonly rightFoot: THREE.Group;
  private readonly softCollarGroup: THREE.Group;
  private readonly scarfGroup: THREE.Group;
  private readonly longHairDrapePivot: THREE.Group;
  private readonly ponytailSwingPivot: THREE.Group;
  private readonly hairGroups: Record<AvatarHairStyle, THREE.Group>;
  private readonly spawnRingMesh: THREE.Mesh;
  private readonly spawnRingMat: THREE.MeshBasicMaterial;
  private readonly shadowMesh: THREE.Mesh;

  // Live-customizable Project Carousel cel materials
  private readonly skinMat: THREE.ShaderMaterial;
  private readonly coatMat: THREE.ShaderMaterial;
  private readonly lapelMat: THREE.ShaderMaterial;
  private readonly hairMat: THREE.ShaderMaterial;
  private readonly scarfMat: THREE.ShaderMaterial;
  private readonly outlineMat: THREE.ShaderMaterial;
  private readonly fineOutlineMat: THREE.ShaderMaterial;

  // High-DPI 512x512 procedural ink face canvas (only redrawn on blink/smile transitions)
  private readonly faceCanvas: HTMLCanvasElement | null;
  private readonly faceCtx: CanvasRenderingContext2D | null;
  private readonly faceTexture: THREE.CanvasTexture | null;
  private lastFaceKey = '';
  private nextBlinkAt = 2.6;
  private blinkTimer = 0;

  // Smooth spring animation state
  private walkPhase = 0;
  private sitBlend = 0;
  private strideLean = 0;
  private waveBlend = 0;

  // Disposable resource registry
  private readonly geometries: THREE.BufferGeometry[] = [];
  private readonly materials: THREE.Material[] = [];
  private readonly textures: THREE.Texture[] = [];

  constructor(initial: AvatarTuneSection) {
    this.root = new THREE.Group();
    this.root.name = 'UserAvatarRoot';

    // 1. Crisp 512x512 procedural face canvas integrated directly inside skinMat
    if (typeof document !== 'undefined') {
      this.faceCanvas = document.createElement('canvas');
      this.faceCanvas.width = 512;
      this.faceCanvas.height = 512;
      this.faceCtx = this.faceCanvas.getContext('2d');
      this.faceTexture = new THREE.CanvasTexture(this.faceCanvas);
      this.faceTexture.colorSpace = THREE.SRGBColorSpace;
      this.faceTexture.flipY = true;
      this.faceTexture.needsUpdate = true;
      this.textures.push(this.faceTexture);
    } else {
      this.faceCanvas = null;
      this.faceCtx = null;
      this.faceTexture = null;
    }

    // 2. Project Carousel True-sRGB halftone cel materials + normal-extruded #1E2442 outlines
    this.skinMat = this.trackMat(
      createAvatarHalftoneCelMaterial({
        hex: SKIN_HEX,
        shadeFactor: 0.93,
        halftoneStrength: 0.06,
        dotScale: 6.0,
        faceMap: this.faceTexture,
      }),
    );

    const tunicMat = this.trackMat(
      createAvatarHalftoneCelMaterial({
        hex: TUNIC_HEX,
        shadeFactor: 0.89,
        halftoneStrength: 0.16,
        dotScale: 5.6,
      }),
    );

    const handMat = this.trackMat(
      createAvatarHalftoneCelMaterial({
        hex: HAND_HEX,
        shadeFactor: 0.88,
        halftoneStrength: 0.28,
        dotScale: 5.0,
      }),
    );

    const bootMat = this.trackMat(
      createAvatarHalftoneCelMaterial({
        hex: BOOT_HEX,
        shadeFactor: 0.82,
        halftoneStrength: 0.22,
        dotScale: 5.5,
      }),
    );

    const inkDotMat = this.trackMat(
      new THREE.MeshBasicMaterial({
        color: INK_OUTLINE_HEX,
        toneMapped: false,
      }),
    );

    this.coatMat = this.trackMat(
      createAvatarHalftoneCelMaterial({
        hex: initial.coatColor,
        shadeFactor: 0.79,
        halftoneStrength: 0.42,
        dotScale: 5.4,
      }),
    );

    this.lapelMat = this.trackMat(
      createAvatarHalftoneCelMaterial({
        hex: this.darkenHex(initial.coatColor, 0.84),
        shadeFactor: 0.8,
        halftoneStrength: 0.34,
        dotScale: 5.4,
      }),
    );

    this.hairMat = this.trackMat(
      createAvatarHalftoneCelMaterial({
        hex: initial.hairColor,
        shadeFactor: 0.8,
        halftoneStrength: 0.36,
        dotScale: 5.4,
      }),
    );

    this.scarfMat = this.trackMat(
      createAvatarHalftoneCelMaterial({
        hex: initial.scarfColor,
        shadeFactor: 0.82,
        halftoneStrength: 0.3,
        dotScale: 5.4,
      }),
    );

    this.outlineMat = this.trackMat(createAvatarOutlineMaterial(INK_OUTLINE_HEX, 0.015));
    this.fineOutlineMat = this.trackMat(createAvatarOutlineMaterial(INK_OUTLINE_HEX, 0.0105));

    // 3. Soft radial ground contact shadow (matching Mi's exact shadow softness)
    let shadowTex: THREE.CanvasTexture | null = null;
    if (typeof document !== 'undefined') {
      const sc = document.createElement('canvas');
      sc.width = 128;
      sc.height = 128;
      const sctx = sc.getContext('2d');
      if (sctx) {
        const sg = sctx.createRadialGradient(64, 64, 10, 64, 64, 60);
        sg.addColorStop(0, 'rgba(30, 36, 66, 0.22)');
        sg.addColorStop(0.7, 'rgba(30, 36, 66, 0.10)');
        sg.addColorStop(1, 'rgba(30, 36, 66, 0)');
        sctx.fillStyle = sg;
        sctx.fillRect(0, 0, 128, 128);
      }
      shadowTex = new THREE.CanvasTexture(sc);
      this.textures.push(shadowTex);
    }
    const shadowGeo = this.trackGeo(new THREE.PlaneGeometry(1.12, 1.12));
    const shadowMat = this.trackMat(
      new THREE.MeshBasicMaterial({
        map: shadowTex,
        transparent: true,
        depthWrite: false,
      }),
    );
    this.shadowMesh = new THREE.Mesh(shadowGeo, shadowMat);
    this.shadowMesh.rotation.x = -Math.PI / 2;
    this.shadowMesh.position.y = 0.005;
    this.shadowMesh.raycast = NOOP_RAYCAST;
    this.root.add(this.shadowMesh);

    // 4. Subtle sketchbook ink spawn ring on the ground
    const ringGeo = this.trackGeo(new THREE.RingGeometry(0.42, 0.49, 36));
    this.spawnRingMat = this.trackMat(
      new THREE.MeshBasicMaterial({
        color: INK_OUTLINE_HEX,
        transparent: true,
        opacity: 0,
        depthWrite: false,
        toneMapped: false,
      }),
    );
    this.spawnRingMesh = new THREE.Mesh(ringGeo, this.spawnRingMat);
    this.spawnRingMesh.rotation.x = -Math.PI / 2;
    this.spawnRingMesh.position.y = 0.02;
    this.spawnRingMesh.visible = false;
    this.spawnRingMesh.raycast = NOOP_RAYCAST;
    this.root.add(this.spawnRingMesh);

    // 5. Body Pivot (grounded at y = 0, facing +Z)
    this.bodyPivot = new THREE.Group();
    this.bodyPivot.name = 'avatar_body_group';
    this.root.add(this.bodyPivot);

    // Neat grounded boots peeking under the hem
    const footGeo = this.trackGeo(ensureDummyFaceUv(new THREE.SphereGeometry(0.082, 12, 10)));
    footGeo.scale(0.86, 0.62, 1.32);
    this.leftFoot = this.createOutlinedMeshPair(footGeo, bootMat, this.fineOutlineMat);
    this.leftFoot.position.set(-0.125, 0.055, 0.03);
    this.bodyPivot.add(this.leftFoot);

    this.rightFoot = this.createOutlinedMeshPair(footGeo, bootMat, this.fineOutlineMat);
    this.rightFoot.position.set(0.125, 0.055, 0.03);
    this.bodyPivot.add(this.rightFoot);

    // Faceted cream inner tunic + tailored open A-line traveler's coat (exact Mi faceted cel style!)
    const tunicSmooth = this.trackGeo(buildInnerTunicGeometry());
    this.bodyPivot.add(this.createFacetedPair(tunicSmooth, tunicMat, this.outlineMat));

    const coatSmooth = this.trackGeo(buildTailoredOpenCoatGeometry());
    this.bodyPivot.add(this.createFacetedPair(coatSmooth, this.coatMat, this.outlineMat));

    // Crisp vertical coat lapel seams + two tiny ink buttons
    const lapelGeo = this.trackGeo(ensureDummyFaceUv(new THREE.BoxGeometry(0.055, 0.36, 0.026)));
    const leftLapel = this.createOutlinedMeshPair(lapelGeo, this.lapelMat, this.fineOutlineMat);
    leftLapel.position.set(-0.088, 0.56, 0.258);
    leftLapel.rotation.set(-0.22, 0.28, 0.09);
    this.bodyPivot.add(leftLapel);

    const rightLapel = this.createOutlinedMeshPair(lapelGeo, this.lapelMat, this.fineOutlineMat);
    rightLapel.position.set(0.088, 0.56, 0.258);
    rightLapel.rotation.set(-0.22, -0.28, -0.09);
    this.bodyPivot.add(rightLapel);

    const btnGeo = this.trackGeo(new THREE.SphereGeometry(0.015, 8, 8));
    for (const [by, bz] of [
      [0.52, 0.292],
      [0.37, 0.334],
    ]) {
      const btn = new THREE.Mesh(btnGeo, inkDotMat);
      btn.position.set(0.032, by, bz);
      this.bodyPivot.add(btn);
    }

    // 6. Soft collar (visible when scarf is OFF) & cozy sculpted knit scarf (visible when ON)
    this.softCollarGroup = this.createOutlinedMeshPair(
      this.trackGeo(buildSoftCollarGeometry()),
      tunicMat,
      this.fineOutlineMat,
    );
    this.softCollarGroup.position.set(0, 0.785, 0);
    this.bodyPivot.add(this.softCollarGroup);

    this.scarfGroup = new THREE.Group();
    this.scarfGroup.position.set(0, 0.785, 0.005);
    const scarfWrap = this.createOutlinedMeshPair(
      this.trackGeo(buildKnitScarfWrapGeometry()),
      this.scarfMat,
      this.fineOutlineMat,
    );
    this.scarfGroup.add(scarfWrap);

    const scarfTail = this.createOutlinedMeshPair(
      this.trackGeo(buildScarfTailGeometry()),
      this.scarfMat,
      this.fineOutlineMat,
    );
    scarfTail.position.set(0.098, -0.02, 0.205);
    scarfTail.rotation.set(-0.24, 0.14, -0.1);
    this.scarfGroup.add(scarfTail);
    this.bodyPivot.add(this.scarfGroup);

    // 7. Head Pivot (seamless collar transition, zero neck gap!)
    this.headPivot = new THREE.Group();
    this.headPivot.name = 'avatar_head_pivot';
    this.headPivot.position.set(0, 0.805, 0);
    this.bodyPivot.add(this.headPivot);

    // Sculpted inner head with INTEGRATED 512x512 face shader
    const headGeo = this.trackGeo(buildAvatarHeadGeometry());
    const headMesh = new THREE.Mesh(headGeo, this.skinMat);
    headMesh.name = 'avatar_head_with_face';
    const headOutline = new THREE.Mesh(headGeo, this.outlineMat);
    headOutline.raycast = NOOP_RAYCAST;
    this.headPivot.add(headMesh, headOutline);

    // 8. Four genuinely sculpted parametric hair styles (zero blocky primitives!)
    this.longHairDrapePivot = new THREE.Group();
    this.ponytailSwingPivot = new THREE.Group();

    this.hairGroups = {
      short_cropped: this.buildShortCroppedGroup(),
      messy_bob: this.buildMessyBobGroup(),
      long_wavy: this.buildLongWavyGroup(),
      ponytail: this.buildPonytailGroup(inkDotMat),
    };
    for (const style of Object.keys(this.hairGroups) as AvatarHairStyle[]) {
      const grp = this.hairGroups[style];
      grp.visible = style === initial.hairStyle;
      this.headPivot.add(grp);
    }

    // 9. Matching Floating Cream Orb Hands with #1E2442 fine ink outlines
    const handGeo = this.trackGeo(ensureDummyFaceUv(new THREE.SphereGeometry(0.082, 16, 14)));
    this.leftHand = this.createOutlinedMeshPair(handGeo, handMat, this.fineOutlineMat);
    this.leftHand.position.set(-0.42, 0.56, 0.08);
    this.bodyPivot.add(this.leftHand);

    this.rightHand = this.createOutlinedMeshPair(handGeo, handMat, this.fineOutlineMat);
    this.rightHand.position.set(0.42, 0.56, 0.08);
    this.bodyPivot.add(this.rightHand);

    this.redrawFace(false, false);
    this.setAppearance(initial);
  }

  private trackGeo<T extends THREE.BufferGeometry>(geo: T): T {
    this.geometries.push(geo);
    return geo;
  }

  private trackMat<T extends THREE.Material>(mat: T): T {
    this.materials.push(mat);
    return mat;
  }

  private createOutlinedMeshPair(
    geometry: THREE.BufferGeometry,
    material: THREE.Material,
    outlineMaterial: THREE.Material,
  ): THREE.Group {
    const g = new THREE.Group();
    const mesh = new THREE.Mesh(geometry, material);
    const outline = new THREE.Mesh(geometry, outlineMaterial);
    outline.raycast = NOOP_RAYCAST;
    g.add(mesh, outline);
    return g;
  }

  private createFacetedPair(
    smoothGeo: THREE.BufferGeometry,
    celMat: THREE.Material,
    outlineMat: THREE.Material,
  ): THREE.Group {
    const g = new THREE.Group();
    const flatGeo = this.trackGeo(smoothGeo.index ? smoothGeo.toNonIndexed() : smoothGeo.clone());
    flatGeo.computeVertexNormals();
    ensureDummyFaceUv(flatGeo);
    const mesh = new THREE.Mesh(flatGeo, celMat);
    const outline = new THREE.Mesh(smoothGeo, outlineMat);
    outline.raycast = NOOP_RAYCAST;
    g.add(mesh, outline);
    return g;
  }

  private darkenHex(hex: string, factor: number): string {
    const c = new THREE.Color(hex);
    c.multiplyScalar(factor);
    return `#${c.getHexString()}`;
  }

  private buildShortCroppedGroup(): THREE.Group {
    const g = new THREE.Group();
    const capGeo = this.trackGeo(buildShortCroppedShell());
    g.add(this.createOutlinedMeshPair(capGeo, this.hairMat, this.outlineMat));
    return g;
  }

  private buildMessyBobGroup(): THREE.Group {
    const g = new THREE.Group();
    const bobGeo = this.trackGeo(buildMessyBobShell());
    g.add(this.createOutlinedMeshPair(bobGeo, this.hairMat, this.outlineMat));
    return g;
  }

  private buildLongWavyGroup(): THREE.Group {
    const g = new THREE.Group();
    const capGeo = this.trackGeo(buildLongWavyCapShell());
    g.add(this.createOutlinedMeshPair(capGeo, this.hairMat, this.outlineMat));

    this.longHairDrapePivot.position.set(0, 0, 0);
    const drapeGeo = this.trackGeo(buildLongWavyBackDrape());
    this.longHairDrapePivot.add(this.createOutlinedMeshPair(drapeGeo, this.hairMat, this.outlineMat));
    g.add(this.longHairDrapePivot);
    return g;
  }

  private buildPonytailGroup(ribbonMat: THREE.Material): THREE.Group {
    const g = new THREE.Group();
    const capGeo = this.trackGeo(buildPonytailCapShell());
    g.add(this.createOutlinedMeshPair(capGeo, this.hairMat, this.outlineMat));

    // Neat ink ribbon knot at rear crown
    const knotGeo = this.trackGeo(new THREE.TorusGeometry(0.056, 0.022, 10, 18));
    const knotMesh = new THREE.Mesh(knotGeo, ribbonMat);
    knotMesh.position.set(0, 0.38, -0.325);
    g.add(knotMesh);

    // Swaying tapered ponytail plume
    this.ponytailSwingPivot.position.set(0, 0.375, -0.335);
    const plumeGeo = this.trackGeo(buildPonytailPlumeGeometry());
    this.ponytailSwingPivot.add(
      this.createOutlinedMeshPair(plumeGeo, this.hairMat, this.outlineMat),
    );
    g.add(this.ponytailSwingPivot);
    return g;
  }

  private redrawFace(blinking: boolean, warmSmile: boolean): void {
    if (!this.faceCtx || !this.faceCanvas || !this.faceTexture) return;
    const key = `${blinking ? 'b' : 'o'}_${warmSmile ? 's' : 'c'}`;
    if (key === this.lastFaceKey) return;
    this.lastFaceKey = key;

    const ctx = this.faceCtx;
    const w = this.faceCanvas.width; // 512
    const h = this.faceCanvas.height; // 512
    ctx.clearRect(0, 0, w, h);

    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    const leftX = w * 0.33;
    const rightX = w * 0.67;
    const eyeY = h * 0.56;

    // Subtle soft warm sketchbook cheek blush
    ctx.fillStyle = warmSmile ? 'rgba(232, 146, 142, 0.42)' : 'rgba(232, 156, 150, 0.22)';
    ctx.beginPath();
    ctx.ellipse(leftX - 38, eyeY + 52, 34, 18, 0, 0, Math.PI * 2);
    ctx.ellipse(rightX + 38, eyeY + 52, 34, 18, 0, 0, Math.PI * 2);
    ctx.fill();

    // Delicate minimalist ink eyebrows
    ctx.strokeStyle = INK_OUTLINE_HEX;
    ctx.lineWidth = 7;
    ctx.beginPath();
    ctx.moveTo(leftX - 24, eyeY - 58);
    ctx.quadraticCurveTo(leftX, eyeY - 68, leftX + 22, eyeY - 56);
    ctx.moveTo(rightX - 22, eyeY - 56);
    ctx.quadraticCurveTo(rightX, eyeY - 68, rightX + 24, eyeY - 58);
    ctx.stroke();

    // Eyes: clean matte-ink #1E2442 ovals with soft white highlight dots (NO lower lashes)
    if (blinking) {
      ctx.strokeStyle = INK_OUTLINE_HEX;
      ctx.lineWidth = 10;
      ctx.beginPath();
      ctx.moveTo(leftX - 28, eyeY + 6);
      ctx.quadraticCurveTo(leftX, eyeY - 14, leftX + 28, eyeY + 6);
      ctx.moveTo(rightX - 28, eyeY + 6);
      ctx.quadraticCurveTo(rightX, eyeY - 14, rightX + 28, eyeY + 6);
      ctx.stroke();
    } else {
      const rx = 30;
      const ry = warmSmile ? 39 : 41;
      ctx.fillStyle = INK_OUTLINE_HEX;
      ctx.beginPath();
      ctx.ellipse(leftX, eyeY, rx, ry, 0, 0, Math.PI * 2);
      ctx.ellipse(rightX, eyeY, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();

      // Soft lower iris subtle sheen matching Mi's gentle eye warmth
      ctx.fillStyle = 'rgba(130, 144, 198, 0.28)';
      ctx.beginPath();
      ctx.ellipse(leftX, eyeY + 15, 17, 12, 0, 0, Math.PI * 2);
      ctx.ellipse(rightX, eyeY + 15, 17, 12, 0, 0, Math.PI * 2);
      ctx.fill();

      // Crisp cream-white specular glint dots
      ctx.fillStyle = '#fffdf8';
      ctx.beginPath();
      ctx.arc(leftX - 9, eyeY - 13, 9.2, 0, Math.PI * 2);
      ctx.arc(rightX - 9, eyeY - 13, 9.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // Minimalist hand-drawn ink smile
    ctx.strokeStyle = INK_OUTLINE_HEX;
    ctx.lineWidth = 8.5;
    ctx.beginPath();
    if (warmSmile) {
      ctx.moveTo(w * 0.435, eyeY + 66);
      ctx.quadraticCurveTo(w * 0.5, eyeY + 94, w * 0.565, eyeY + 66);
    } else {
      ctx.moveTo(w * 0.455, eyeY + 68);
      ctx.quadraticCurveTo(w * 0.5, eyeY + 84, w * 0.545, eyeY + 68);
    }
    ctx.stroke();

    this.faceTexture.needsUpdate = true;
  }

  /**
   * Hides body/head/hair cleanly in 1st Person POV so the camera NEVER clips inside the avatar,
   * while keeping the grounded soft contact shadow active.
   */
  public setFirstPersonHidden(hidden: boolean): void {
    this.bodyPivot.visible = !hidden;
    this.shadowMesh.visible = true;
  }

  /**
   * Live-updates coat, hair style, hair color, knit scarf, and height scale with zero rebuilds.
   */
  public setAppearance(cfg: AvatarTuneSection): void {
    (this.coatMat.uniforms.uBaseColor.value as THREE.Color).set(cfg.coatColor);
    (this.lapelMat.uniforms.uBaseColor.value as THREE.Color).set(
      this.darkenHex(cfg.coatColor, 0.84),
    );
    (this.hairMat.uniforms.uBaseColor.value as THREE.Color).set(cfg.hairColor);
    (this.scarfMat.uniforms.uBaseColor.value as THREE.Color).set(cfg.scarfColor);

    this.scarfGroup.visible = cfg.scarfEnabled;
    this.softCollarGroup.visible = !cfg.scarfEnabled;

    for (const style of Object.keys(this.hairGroups) as AvatarHairStyle[]) {
      this.hairGroups[style].visible = style === cfg.hairStyle;
    }

    const scale = THREE.MathUtils.clamp(cfg.avatarScale || 1.08, 0.95, 1.25);
    this.root.scale.setScalar(scale);
  }

  /**
   * 60 FPS zero-allocation procedural locomotion, stride sway, hair drift, sit & wave update.
   */
  public update(frame: AvatarFrameUpdate): void {
    const dt = Math.min(Math.max(frame.dt, 0.001), 0.06);
    const t = frame.elapsed;

    // 1. Organic blinking & subtle smile warmth
    if (t >= this.nextBlinkAt) {
      this.blinkTimer = 0.13;
      this.nextBlinkAt = t + 2.9 + (Math.sin(t * 17.3) + 1) * 1.45;
    }
    const blinking = this.blinkTimer > 0;
    if (this.blinkTimer > 0) {
      this.blinkTimer = Math.max(0, this.blinkTimer - dt);
    }
    const activeGesture = frame.activeGesture ?? (frame.waveProgress > 0 ? 'wave' : 'none');
    const gestureProgress = THREE.MathUtils.clamp(frame.gestureProgress ?? 0, 0, 1);
    const hugBlend = THREE.MathUtils.clamp(frame.hugBlend ?? 0, 0, 1);
    const gestureEnv = activeGesture !== 'none' && activeGesture !== 'hug'
      ? Math.sin(gestureProgress * Math.PI)
      : 0;

    const warmSmile =
      frame.waveProgress > 0 ||
      frame.posture === 'sit' ||
      hugBlend > 0.08 ||
      activeGesture === 'clap' ||
      activeGesture === 'spin' ||
      activeGesture === 'nod';
    this.redrawFace(blinking, warmSmile);

    // 2. Smooth posture & locomotion springs
    const targetSit = frame.posture === 'sit' ? 1 : 0;
    this.sitBlend += (targetSit - this.sitBlend) * (1 - Math.exp(-10 * dt));

    const targetWave = frame.waveProgress > 0 || activeGesture === 'wave' ? 1 : 0;
    this.waveBlend += (targetWave - this.waveBlend) * (1 - Math.exp(-12 * dt));

    const walkFactor = THREE.MathUtils.clamp(frame.speed / 2.6, 0, 1.25);
    if (walkFactor > 0.04) {
      this.walkPhase += dt * (7.2 + walkFactor * 3.4);
    }
    this.strideLean += (walkFactor * 0.1 - this.strideLean) * (1 - Math.exp(-9 * dt));

    // 3. Body glide-hop, cozy sit drop, hug lean, spin twirl, and subtle coat sway
    const breath = Math.sin(t * 2.1) * 0.011;
    const stepBounce = Math.abs(Math.sin(this.walkPhase)) * 0.052 * walkFactor;
    const sitDrop =
      frame.sitSurface === 'bench' ? -0.06 : frame.sitSurface === 'picnic' ? -0.22 : -0.26;
    const clapBounce =
      activeGesture === 'clap' ? Math.abs(Math.sin(t * 11.0)) * 0.028 * gestureEnv : 0;
    const nodDip = activeGesture === 'nod' ? -0.025 * gestureEnv : 0;
    const spinYaw =
      activeGesture === 'spin'
        ? Math.PI * 2 * (1 - Math.pow(1 - gestureProgress, 2.2))
        : 0;
    const hugSwayZ = Math.sin(t * 1.9) * 0.024 * hugBlend;

    const extraLean = THREE.MathUtils.clamp(frame.forwardLeanRad ?? 0, -0.075, 0.075);
    const extraBank = THREE.MathUtils.clamp(frame.bankRollRad ?? 0, -0.075, 0.075);

    this.bodyPivot.position.y =
      stepBounce + breath * (1 - this.sitBlend * 0.5) + sitDrop * this.sitBlend + clapBounce + nodDip;
    this.bodyPivot.rotation.x =
      (this.strideLean + extraLean) * (1 - this.sitBlend) -
      0.04 * this.sitBlend +
      0.085 * hugBlend +
      (activeGesture === 'nod' ? 0.14 * gestureEnv : 0);
    this.bodyPivot.rotation.y = spinYaw;
    this.bodyPivot.rotation.z =
      (Math.sin(this.walkPhase) * 0.036 * walkFactor + extraBank) * (1 - this.sitBlend) + hugSwayZ;

    // 4. Feet alternation (tucked neatly forward when sitting)
    const swingL = Math.sin(this.walkPhase) * 0.105 * walkFactor * (1 - this.sitBlend);
    const swingR = -swingL;
    this.leftFoot.position.set(
      -0.125,
      0.055 +
        Math.max(0, Math.cos(this.walkPhase)) * 0.03 * walkFactor * (1 - this.sitBlend) +
        0.045 * this.sitBlend,
      0.03 + swingL + 0.18 * this.sitBlend,
    );
    this.rightFoot.position.set(
      0.125,
      0.055 +
        Math.max(0, -Math.cos(this.walkPhase)) * 0.03 * walkFactor * (1 - this.sitBlend) +
        0.045 * this.sitBlend,
      0.03 + swingR + 0.18 * this.sitBlend,
    );

    // 5. Gentle head sway + gesture tilts + flowing hair physics
    const nodHeadPitch = activeGesture === 'nod' ? 0.34 * gestureEnv : 0;
    const hugHeadTilt = -0.095 * hugBlend;
    this.headPivot.rotation.z =
      Math.sin(t * 1.45) * 0.025 +
      Math.sin(frame.waveProgress * Math.PI) * 0.075 * this.waveBlend +
      hugHeadTilt;
    this.headPivot.rotation.x =
      Math.sin(t * 1.1) * 0.018 + 0.035 * this.sitBlend + nodHeadPitch + 0.04 * hugBlend;

    this.longHairDrapePivot.rotation.x = 0.03 + walkFactor * 0.16;
    this.longHairDrapePivot.rotation.z = Math.sin(this.walkPhase) * 0.065 * walkFactor;

    this.ponytailSwingPivot.rotation.x =
      0.05 + walkFactor * 0.22 + Math.sin(this.walkPhase * 2) * 0.07 * walkFactor;
    this.ponytailSwingPivot.rotation.z = Math.sin(this.walkPhase) * 0.11 * walkFactor;

    // 6. Floating orb hands: idle, stride, sit, wave, hug, clap, spin, beckon
    const handFloat = Math.sin(t * 2.35) * 0.02;
    const walkSwing = Math.sin(this.walkPhase) * 0.14 * walkFactor * (1 - this.sitBlend);

    let lx = THREE.MathUtils.lerp(-0.42, -0.25, this.sitBlend);
    let ly = THREE.MathUtils.lerp(0.55 + handFloat, 0.48 + handFloat * 0.5, this.sitBlend);
    let lz = THREE.MathUtils.lerp(0.08 - walkSwing, 0.29, this.sitBlend);

    let rx = THREE.MathUtils.lerp(0.42, 0.25, this.sitBlend);
    let ry = THREE.MathUtils.lerp(0.55 - handFloat * 0.8, 0.48 + handFloat * 0.5, this.sitBlend);
    let rz = THREE.MathUtils.lerp(0.08 + walkSwing, 0.29, this.sitBlend);

    // Wave blend on right orb hand
    if (this.waveBlend > 0.005) {
      const waveOsc = Math.sin(t * 13.5) * 0.12;
      rx = THREE.MathUtils.lerp(rx, 0.47 + waveOsc, this.waveBlend);
      ry = THREE.MathUtils.lerp(ry, 1.12 + Math.cos(t * 13.5) * 0.04, this.waveBlend);
      rz = THREE.MathUtils.lerp(rz, 0.18, this.waveBlend);
    }

    // Clap gesture: joyful rhythmic inward orb claps
    if (activeGesture === 'clap' && gestureEnv > 0.01) {
      const clapOsc = Math.abs(Math.sin(t * 12.0));
      const gap = 0.08 + clapOsc * 0.14;
      lx = THREE.MathUtils.lerp(lx, -gap, gestureEnv);
      ly = THREE.MathUtils.lerp(ly, 0.74 + clapOsc * 0.05, gestureEnv);
      lz = THREE.MathUtils.lerp(lz, 0.34, gestureEnv);
      rx = THREE.MathUtils.lerp(rx, gap, gestureEnv);
      ry = THREE.MathUtils.lerp(ry, 0.74 + clapOsc * 0.05, gestureEnv);
      rz = THREE.MathUtils.lerp(rz, 0.34, gestureEnv);
    } else if (activeGesture === 'spin' && gestureEnv > 0.01) {
      // Spin gesture: arms gracefully flare out
      lx = THREE.MathUtils.lerp(lx, -0.56, gestureEnv);
      ly = THREE.MathUtils.lerp(ly, 0.68, gestureEnv);
      lz = THREE.MathUtils.lerp(lz, 0.12, gestureEnv);
      rx = THREE.MathUtils.lerp(rx, 0.56, gestureEnv);
      ry = THREE.MathUtils.lerp(ry, 0.68, gestureEnv);
      rz = THREE.MathUtils.lerp(rz, 0.12, gestureEnv);
    } else if (activeGesture === 'beckon' && gestureEnv > 0.01) {
      // Beckon ("Call Mi") gesture: inviting forward-and-back sweep on right orb
      const beckonOsc = Math.sin(t * 11.0);
      rx = THREE.MathUtils.lerp(rx, 0.32, gestureEnv);
      ry = THREE.MathUtils.lerp(ry, 0.88 + beckonOsc * 0.07, gestureEnv);
      rz = THREE.MathUtils.lerp(rz, 0.36 + beckonOsc * 0.09, gestureEnv);
    }

    // Hug embrace: smooth affectionate reach forward & slightly inward around Mi
    if (hugBlend > 0.005) {
      const hugBreath = Math.sin(t * 2.0) * 0.015;
      lx = THREE.MathUtils.lerp(lx, -0.28, hugBlend);
      ly = THREE.MathUtils.lerp(ly, 0.62 + hugBreath, hugBlend);
      lz = THREE.MathUtils.lerp(lz, 0.43, hugBlend);
      rx = THREE.MathUtils.lerp(rx, 0.28, hugBlend);
      ry = THREE.MathUtils.lerp(ry, 0.62 - hugBreath * 0.6, hugBlend);
      rz = THREE.MathUtils.lerp(rz, 0.43, hugBlend);
    }

    this.leftHand.position.set(lx, ly, lz);
    this.rightHand.position.set(rx, ry, rz);

    // Contact shadow scale
    const shadowScale = 1 + this.sitBlend * 0.14 - stepBounce * 1.2;
    this.shadowMesh.scale.setScalar(shadowScale);

    // 7. Spawn ink ring pulse
    if (frame.spawnRingAge >= 0 && frame.spawnRingAge < 1) {
      this.spawnRingMesh.visible = true;
      const p = frame.spawnRingAge;
      this.spawnRingMesh.scale.setScalar(0.75 + p * 1.6);
      this.spawnRingMat.opacity = (1 - p) * (1 - p) * 0.65;
    } else {
      this.spawnRingMesh.visible = false;
    }
  }

  public dispose(): void {
    for (const geo of this.geometries) geo.dispose();
    for (const mat of this.materials) mat.dispose();
    for (const tex of this.textures) tex.dispose();
  }
}
