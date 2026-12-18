import * as THREE from 'three';
import type { AvoidFootprint } from '../scene/worldSpaceMath';

// ============================================================================
// 1. Frame-Rate-Independent Critically-Damped Spring Helpers (Zero Allocation)
// ============================================================================

export interface SpringScalarRef {
  value: number;
}

/**
 * Exact frame-rate-independent critically-damped harmonic spring (`SmoothDamp`).
 * Zero allocations — mutates `velRef.value` in-place so motion feels identical
 * at 60 Hz, 90 Hz, and 120 Hz without overshoot or robotic linear lerps.
 */
export function dampSpring(
  current: number,
  target: number,
  velRef: SpringScalarRef,
  smoothTime: number,
  dt: number,
  maxSpeed = Number.POSITIVE_INFINITY,
): number {
  const safeDt = Math.min(Math.max(dt, 0.0001), 0.1);
  const safeSmooth = Math.max(0.0001, smoothTime);
  const omega = 2.0 / safeSmooth;
  const x = omega * safeDt;
  // Fast 3rd-order Padé approximation of exp(-x), accurate to <0.1% across dt <= 0.1s
  const exp = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x);

  let change = current - target;
  const originalTarget = target;
  if (Number.isFinite(maxSpeed)) {
    const maxChange = maxSpeed * safeSmooth;
    if (change > maxChange) change = maxChange;
    else if (change < -maxChange) change = -maxChange;
  }

  const clampedTarget = current - change;
  const temp = (velRef.value + omega * change) * safeDt;
  velRef.value = (velRef.value - omega * temp) * exp;
  let output = clampedTarget + (change + temp) * exp;

  // Prevent tiny overshoot past target
  if ((originalTarget - current > 0) === (output > originalTarget)) {
    output = originalTarget;
    velRef.value = (output - originalTarget) / safeDt;
  }
  return output;
}

/**
 * Shortest-arc angular critically-damped spring for smooth character turning
 * and head gaze tracking without ±π wrap jumps.
 */
export function dampSpringAngle(
  currentRad: number,
  targetRad: number,
  velRef: SpringScalarRef,
  smoothTime: number,
  dt: number,
): number {
  let delta = targetRad - currentRad;
  while (delta > Math.PI) delta -= Math.PI * 2;
  while (delta < -Math.PI) delta += Math.PI * 2;
  return dampSpring(currentRad, currentRad + delta, velRef, smoothTime, dt);
}

export interface VelocityLeanBank {
  forwardLeanRad: number;
  bankRollRad: number;
}

const MAX_TROT_LEAN_RAD = (4.0 * Math.PI) / 180; // ±4° gentle trot lean
const MAX_TURN_BANK_RAD = (4.0 * Math.PI) / 180; // ±4° gentle turn banking

/**
 * Computes subtle velocity-driven forward lean (±4°) and turn banking (±4°)
 * for fluid, expressive locomotion without ever tipping characters awkwardly.
 */
export function computeVelocityTiltAndBank(
  speed: number,
  maxWalkSpeed: number,
  angularVelRadSec: number,
): VelocityLeanBank {
  const safeMax = Math.max(0.5, maxWalkSpeed);
  const speedRatio = Math.max(0, Math.min(1, speed / safeMax));
  const forwardLeanRad = speedRatio * speedRatio * MAX_TROT_LEAN_RAD;
  const rawBank = (-angularVelRadSec * 0.022) * Math.min(1, speedRatio * 1.35);
  const bankRollRad = Math.max(-MAX_TURN_BANK_RAD, Math.min(MAX_TURN_BANK_RAD, rawBank)) || 0;
  return { forwardLeanRad: forwardLeanRad || 0, bankRollRad };
}

// ============================================================================
// 2. Meadow Grass Density & Pure Radial Placement Math
// ============================================================================

export type MeadowGrassDensity = 'off' | 'cozy' | 'lush';

export const MEADOW_GRASS_MAX_BLADES = 1800;
export const MEADOW_WILDFLOWER_MAX_TUFTS = 96;

export function resolveMeadowGrassBladeCount(density: MeadowGrassDensity): number {
  if (density === 'off') return 0;
  if (density === 'cozy') return 900;
  return MEADOW_GRASS_MAX_BLADES;
}

export function resolveMeadowWildflowerCount(density: MeadowGrassDensity): number {
  if (density === 'off') return 0;
  if (density === 'cozy') return 54;
  return MEADOW_WILDFLOWER_MAX_TUFTS;
}

export interface MeadowGrassBladeTransform {
  x: number;
  z: number;
  rotY: number;
  scaleX: number;
  scaleY: number;
  lean: number;
  colorShift: number;
}

export interface MeadowWildflowerTransform {
  x: number;
  z: number;
  rotY: number;
  scale: number;
  paletteIndex: number;
}

function createSeededRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function isInsideAvoidFootprints(x: number, z: number, avoid: readonly AvoidFootprint[]): boolean {
  for (let i = 0; i < avoid.length; i++) {
    const a = avoid[i];
    const dx = x - a.x;
    const dz = z - a.z;
    if (dx * dx + dz * dz < a.radius * a.radius) return true;
  }
  return false;
}

/**
 * Pure deterministic radial scatter of up to 1,800 sketchbook grass blades across
 * the 30m meadow:
 * - Preserves a soft central footpath clearing around the picnic / easel / bench hub
 * - Avoids prop footprints so blades never poke through rugs or benches
 * - Gracefully thins near the perimeter fence (`r > 0.85 * clearingRadius`)
 */
export function generateMeadowGrassLayout(
  clearingRadius: number,
  maxBlades = MEADOW_GRASS_MAX_BLADES,
  avoidFootprints: readonly AvoidFootprint[] = [],
): MeadowGrassBladeTransform[] {
  const safeR = Math.max(6, Math.min(32, Number.isFinite(clearingRadius) ? clearingRadius : 30));
  const innerClearR = Math.min(2.65, safeR * 0.24);
  const outerMaxR = safeR * 0.94;
  const rng = createSeededRng(Math.round(safeR * 137) + 4109);
  const out: MeadowGrassBladeTransform[] = [];

  let attempts = 0;
  const maxAttempts = maxBlades * 6;
  while (out.length < maxBlades && attempts < maxAttempts) {
    attempts++;
    // Gentle mid-ground weighted radial distribution so the visible 3m–18m meadow feels lush
    // while still carpeting all the way out to the 30m perimeter fence
    const u = rng();
    const rawR = Math.pow(u, 0.64) * outerMaxR;
    const angle = rng() * Math.PI * 2;
    const x = Math.cos(angle) * rawR;
    const z = Math.sin(angle) * rawR;

    // Soft central footpath clearing (keep center canvas & picnic path inviting and legible)
    if (rawR < innerClearR) {
      // Allow sparse delicate blades only near the rim of the center clearing
      const edgeT = rawR / Math.max(0.01, innerClearR);
      if (edgeT < 0.72 || rng() > (edgeT - 0.72) * 0.95) continue;
    }

    // Soft footpath lane connecting center clearing toward front/easel/bench
    const onPathLane =
      Math.abs(x * 0.82 + z * 0.57) < 0.75 && rawR < safeR * 0.42 && rng() < 0.78;
    if (onPathLane) continue;

    // Gracefully thin blades near the perimeter fence so edge melts softly into fog
    const edgeRatio = rawR / outerMaxR;
    if (edgeRatio > 0.86) {
      const keepChance = 1 - (edgeRatio - 0.86) / 0.16;
      if (rng() > Math.max(0.14, keepChance)) continue;
    }

    if (isInsideAvoidFootprints(x, z, avoidFootprints)) continue;

    // Small organic tuft clustering: place 1–3 blades per accepted meadow seed
    const clusterSize = rng() < 0.55 ? 2 : rng() < 0.85 ? 3 : 1;
    for (let c = 0; c < clusterSize && out.length < maxBlades; c++) {
      const jitterR = c === 0 ? 0 : 0.04 + rng() * 0.15;
      const jitterA = rng() * Math.PI * 2;
      const bx = x + Math.cos(jitterA) * jitterR;
      const bz = z + Math.sin(jitterA) * jitterR;
      if (Math.hypot(bx, bz) > outerMaxR) continue;
      out.push({
        x: bx,
        z: bz,
        rotY: rng() * Math.PI * 2,
        scaleX: 0.78 + rng() * 0.48,
        scaleY: 0.68 + rng() * 0.62,
        lean: 0.05 + rng() * 0.09,
        colorShift: rng(),
      });
    }
  }

  return out;
}

/**
 * Pure deterministic clustered scatter of ~90 sketchbook wildflower tufts
 * (pastel cream, buttercup yellow, periwinkle) nestled along the outer meadow
 * and beside fence/bench edges.
 */
export function generateWildflowerClusterLayout(
  clearingRadius: number,
  maxTufts = MEADOW_WILDFLOWER_MAX_TUFTS,
  avoidFootprints: readonly AvoidFootprint[] = [],
): MeadowWildflowerTransform[] {
  const safeR = Math.max(6, Math.min(32, Number.isFinite(clearingRadius) ? clearingRadius : 30));
  const minR = Math.min(3.4, safeR * 0.25);
  const maxR = safeR * 0.9;
  const rng = createSeededRng(Math.round(safeR * 251) + 9013);
  const out: MeadowWildflowerTransform[] = [];

  let attempts = 0;
  const maxAttempts = maxTufts * 8;
  while (out.length < maxTufts && attempts < maxAttempts) {
    attempts++;
    // Bias gracefully across mid-ground and meadow borders so pastel blooms frame the scene
    const ringT = 0.08 + Math.pow(rng(), 1.18) * 0.88;
    const r = minR + ringT * Math.max(0.5, maxR - minR);
    const angle = rng() * Math.PI * 2;
    const cx = Math.cos(angle) * r;
    const cz = Math.sin(angle) * r;

    if (isInsideAvoidFootprints(cx, cz, avoidFootprints)) continue;

    // 2–4 clustered blooms per wildflower patch
    const count = 2 + Math.floor(rng() * 3);
    const patchPalette = Math.floor(rng() * 3);
    for (let i = 0; i < count && out.length < maxTufts; i++) {
      const jr = i === 0 ? 0 : 0.14 + rng() * 0.48;
      const ja = rng() * Math.PI * 2;
      const fx = cx + Math.cos(ja) * jr;
      const fz = cz + Math.sin(ja) * jr;
      if (Math.hypot(fx, fz) > maxR || isInsideAvoidFootprints(fx, fz, avoidFootprints)) continue;
      out.push({
        x: fx,
        z: fz,
        rotY: rng() * Math.PI * 2,
        scale: 0.8 + rng() * 0.45,
        paletteIndex: rng() < 0.7 ? patchPalette : Math.floor(rng() * 3),
      });
    }
  }

  return out;
}

// ============================================================================
// 3. GPU-Animated Instanced Grass & Clustered Wildflowers (2 Draw Calls Total)
// ============================================================================

export interface MeadowFoliageShaderUniforms {
  uTime: { value: number };
  uWindStrength: { value: number };
  uMiPos: { value: THREE.Vector3 };
  uAvatarPos: { value: THREE.Vector3 };
  uAvatarActive: { value: number };
  uRootColor: { value: THREE.Color };
  uTipColor: { value: THREE.Color };
  uSkyTint: { value: THREE.Color };
  uFogColor: { value: THREE.Color };
  uFogDensity: { value: number };
}

/**
 * Builds a lightweight 5-vertex curved low-poly grass blade geometry (3 triangles)
 * with normalized height stored in `uv.y` (0 at root -> 1 at tip).
 */
export function buildCurvedGrassBladeGeometry(): THREE.BufferGeometry {
  // 5 vertices: base-left, base-right, mid-left, mid-right, curved-tip
  const positions = new Float32Array([
    -0.036, 0.0, 0.0, // 0: base L
    0.036, 0.0, 0.0, // 1: base R
    -0.022, 0.165, 0.018, // 2: mid L
    0.022, 0.165, 0.018, // 3: mid R
    0.0, 0.34, 0.068, // 4: curved tip
  ]);
  const uvs = new Float32Array([
    0, 0,
    1, 0,
    0, 0.52,
    1, 0.52,
    0.5, 1.0,
  ]);
  const indices = new Uint16Array([
    0, 1, 3,
    0, 3, 2,
    2, 3, 4,
  ]);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
  return geo;
}

const GRASS_VERTEX_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uWindStrength;
  uniform vec3 uMiPos;
  uniform vec3 uAvatarPos;
  uniform float uAvatarActive;

  attribute float aColorShift;

  varying float vHeight;
  varying float vShift;
  varying float vFogDepth;

  void main() {
    vHeight = clamp(uv.y, 0.0, 1.0);
    vShift = aColorShift;

    // Extract instance root world XZ from instanceMatrix column 3
    vec3 instRoot = (instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
    vec4 worldPos = instanceMatrix * vec4(position, 1.0);

    // Bending factor increases quadratically from root (0) to tip (1)
    float bendFactor = vHeight * vHeight;

    // Gentle rolling meadow wind wave across world (x, z) + uTime (zero CPU updates)
    float wavePhase = instRoot.x * 0.42 + instRoot.z * 0.31 + uTime * 1.55;
    float gust = sin(wavePhase) * 0.65 + sin(wavePhase * 2.13 + instRoot.z * 0.55) * 0.35;
    float swayX = gust * 0.095 * uWindStrength * bendFactor;
    float swayZ = cos(wavePhase * 0.85 + 0.7) * 0.055 * uWindStrength * bendFactor;

    // Live character grass parting within 0.85m of Mi or the User Avatar
    vec2 awayMi = instRoot.xz - uMiPos.xz;
    float distMi = length(awayMi);
    float miPush = (1.0 - smoothstep(0.15, 0.85, distMi));
    vec2 dirMi = distMi > 0.001 ? (awayMi / distMi) : vec2(0.0, 1.0);

    vec2 awayAv = instRoot.xz - uAvatarPos.xz;
    float distAv = length(awayAv);
    float avPush = (1.0 - smoothstep(0.15, 0.85, distAv)) * uAvatarActive;
    vec2 dirAv = distAv > 0.001 ? (awayAv / distAv) : vec2(1.0, 0.0);

    vec2 partXZ = (dirMi * miPush + dirAv * avPush) * 0.24 * bendFactor;
    float totalPart = clamp(miPush + avPush, 0.0, 1.0);

    worldPos.x += swayX + partXZ.x;
    worldPos.z += swayZ + partXZ.y;
    worldPos.y -= totalPart * 0.065 * bendFactor;

    vec4 mvPosition = viewMatrix * modelMatrix * worldPos;
    vFogDepth = -mvPosition.z;
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const GRASS_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uRootColor;
  uniform vec3 uTipColor;
  uniform vec3 uSkyTint;
  uniform vec3 uFogColor;
  uniform float uFogDensity;

  varying float vHeight;
  varying float vShift;
  varying float vFogDepth;

  void main() {
    // Subtle root-to-tip pastel gradient: cooler sage root -> warm cream-tipped pastel green tip
    float gradT = smoothstep(0.0, 1.0, vHeight);
    vec3 baseCol = mix(uRootColor, uTipColor, gradT);
    // Delicate per-blade warmth/coolness variation
    baseCol += (vShift - 0.5) * vec3(0.045, 0.035, -0.02);
    // Sync smoothly to Dawn / Daylight / Sunset / Twilight / Night sky tint
    vec3 litCol = baseCol * uSkyTint;

    // Exponential squared fog matching scene.fog (THREE.FogExp2) seamlessly
    float fogFactor = 1.0 - exp(-uFogDensity * uFogDensity * vFogDepth * vFogDepth);
    vec3 finalCol = mix(litCol, uFogColor, clamp(fogFactor, 0.0, 1.0));
    gl_FragColor = vec4(finalCol, 1.0);
  }
`;

export function createMeadowGrassMaterial(
  sharedUniforms: MeadowFoliageShaderUniforms,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: sharedUniforms as unknown as Record<string, THREE.IUniform>,
    vertexShader: GRASS_VERTEX_SHADER,
    fragmentShader: GRASS_FRAGMENT_SHADER,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
}

/**
 * Builds a single lightweight merged wildflower tuft geometry (stem + 5-petal pastel blossom)
 * with a `vIsPetal` vertex attribute (0 on stem, 1 on blossom head) so both stem and flower
 * render in ONE single InstancedMesh draw call synced to the exact same GPU wind shader!
 */
export function buildMergedWildflowerGeometry(): THREE.BufferGeometry {
  const parts: Array<{ geo: THREE.BufferGeometry; isPetal: number }> = [];

  // Slender tapered stem (2 crossed quads = 4 triangles)
  const stemA = new THREE.PlaneGeometry(0.022, 0.19, 1, 2);
  stemA.translate(0, 0.095, 0);
  parts.push({ geo: stemA, isPetal: 0 });

  const stemB = new THREE.PlaneGeometry(0.022, 0.19, 1, 2);
  stemB.rotateY(Math.PI / 2);
  stemB.translate(0, 0.095, 0);
  parts.push({ geo: stemB, isPetal: 0 });

  // 5-petal sketchbook blossom cap + tiny warm center dot
  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2;
    const petal = new THREE.CircleGeometry(0.052, 5);
    petal.rotateX(-Math.PI / 2 + 0.22);
    petal.rotateY(a);
    petal.translate(Math.cos(a) * 0.044, 0.215, Math.sin(a) * 0.044);
    parts.push({ geo: petal, isPetal: 1 });
  }
  const center = new THREE.CircleGeometry(0.03, 6);
  center.rotateX(-Math.PI / 2);
  center.translate(0, 0.225, 0);
  parts.push({ geo: center, isPetal: 0.65 });

  let totalVerts = 0;
  const nonIndexed = parts.map(({ geo, isPetal }) => {
    const ni = geo.index ? geo.toNonIndexed() : geo.clone();
    geo.dispose();
    totalVerts += ni.attributes.position.count;
    return { ni, isPetal };
  });

  const positions = new Float32Array(totalVerts * 3);
  const heights = new Float32Array(totalVerts);
  const petalFlags = new Float32Array(totalVerts);

  let offset = 0;
  for (const { ni, isPetal } of nonIndexed) {
    const posAttr = ni.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < posAttr.count; i++) {
      const idx = (offset + i) * 3;
      const py = posAttr.getY(i);
      positions[idx] = posAttr.getX(i);
      positions[idx + 1] = py;
      positions[idx + 2] = posAttr.getZ(i);
      heights[offset + i] = Math.max(0, Math.min(1, py / 0.2));
      petalFlags[offset + i] = isPetal;
    }
    offset += posAttr.count;
    ni.dispose();
  }

  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  merged.setAttribute('aHeight', new THREE.BufferAttribute(heights, 1));
  merged.setAttribute('aIsPetal', new THREE.BufferAttribute(petalFlags, 1));
  merged.computeVertexNormals();
  merged.computeBoundingSphere();
  return merged;
}

const WILDFLOWER_VERTEX_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uWindStrength;
  uniform vec3 uMiPos;
  uniform vec3 uAvatarPos;
  uniform float uAvatarActive;

  attribute float aHeight;
  attribute float aIsPetal;
  attribute vec3 aFlowerColor;

  varying float vIsPetal;
  varying vec3 vFlowerColor;
  varying float vFogDepth;

  void main() {
    vIsPetal = aIsPetal;
    vFlowerColor = aFlowerColor;

    vec3 instRoot = (instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
    vec4 worldPos = instanceMatrix * vec4(position, 1.0);

    float bend = aHeight * aHeight;
    // Synced to the exact same GPU wind wave as the meadow grass
    float wavePhase = instRoot.x * 0.42 + instRoot.z * 0.31 + uTime * 1.55;
    float gust = sin(wavePhase) * 0.65 + sin(wavePhase * 2.13 + instRoot.z * 0.55) * 0.35;
    float swayX = gust * 0.085 * uWindStrength * bend;
    float swayZ = cos(wavePhase * 0.85 + 0.7) * 0.05 * uWindStrength * bend;

    vec2 awayMi = instRoot.xz - uMiPos.xz;
    float distMi = length(awayMi);
    float miPush = (1.0 - smoothstep(0.15, 0.85, distMi));
    vec2 dirMi = distMi > 0.001 ? (awayMi / distMi) : vec2(0.0, 1.0);

    vec2 awayAv = instRoot.xz - uAvatarPos.xz;
    float distAv = length(awayAv);
    float avPush = (1.0 - smoothstep(0.15, 0.85, distAv)) * uAvatarActive;
    vec2 dirAv = distAv > 0.001 ? (awayAv / distAv) : vec2(1.0, 0.0);

    vec2 partXZ = (dirMi * miPush + dirAv * avPush) * 0.2 * bend;
    worldPos.x += swayX + partXZ.x;
    worldPos.z += swayZ + partXZ.y;

    vec4 mvPosition = viewMatrix * modelMatrix * worldPos;
    vFogDepth = -mvPosition.z;
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const WILDFLOWER_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uRootColor;
  uniform vec3 uSkyTint;
  uniform vec3 uFogColor;
  uniform float uFogDensity;

  varying float vIsPetal;
  varying vec3 vFlowerColor;
  varying float vFogDepth;

  void main() {
    vec3 stemCol = uRootColor * 0.92;
    vec3 centerCol = vec3(0.95, 0.82, 0.44);
    vec3 col = vIsPetal > 0.85
      ? vFlowerColor
      : (vIsPetal > 0.3 ? centerCol : stemCol);

    vec3 litCol = col * uSkyTint;
    float fogFactor = 1.0 - exp(-uFogDensity * uFogDensity * vFogDepth * vFogDepth);
    vec3 finalCol = mix(litCol, uFogColor, clamp(fogFactor, 0.0, 1.0));
    gl_FragColor = vec4(finalCol, 1.0);
  }
`;

export const SKETCHBOOK_WILDFLOWER_COLORS: readonly string[] = [
  '#fbf4df', // pastel cream
  '#f6d878', // buttercup yellow
  '#9ebae8', // periwinkle
];

export function createWildflowerMaterial(
  sharedUniforms: MeadowFoliageShaderUniforms,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: sharedUniforms as unknown as Record<string, THREE.IUniform>,
    vertexShader: WILDFLOWER_VERTEX_SHADER,
    fragmentShader: WILDFLOWER_FRAGMENT_SHADER,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
}

// ============================================================================
// 4. Procedural 512x512 Warm-Paper Watercolor Ground Texture (Zero External Files)
// ============================================================================

let cachedWarmPaperGroundTex: THREE.CanvasTexture | null = null;

/**
 * Generates a seamless tileable 512x512 cold-press watercolor paper grain texture
 * with delicate hand-sketched meadow path washes and subtle grassy tonal variation.
 * Zero harsh tiling seams (all washes wrap toroidally across 512px edges).
 */
export function getWarmPaperGroundTexture(): THREE.CanvasTexture {
  if (cachedWarmPaperGroundTex) return cachedWarmPaperGroundTex;

  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');

  if (ctx) {
    // 1. Warm cream sketchbook paper base
    ctx.fillStyle = '#f6f3eb';
    ctx.fillRect(0, 0, size, size);

    const rng = createSeededRng(7331);

    // 2. Soft toroidal watercolor meadow washes (wrap at ±size so tiling is 100% seamless)
    const washColors = [
      'rgba(219, 229, 206, 0.14)', // delicate pastel sage wash
      'rgba(235, 233, 217, 0.16)', // warm parchment path wash
      'rgba(208, 222, 198, 0.10)', // soft meadow green wash
      'rgba(241, 232, 214, 0.14)', // sunlit cream wash
    ];
    for (let i = 0; i < 42; i++) {
      const cx = rng() * size;
      const cy = rng() * size;
      const r = 46 + rng() * 98;
      const col = washColors[i % washColors.length];
      for (let ox = -size; ox <= size; ox += size) {
        for (let oy = -size; oy <= size; oy += size) {
          const px = cx + ox;
          const py = cy + oy;
          if (px + r < 0 || px - r > size || py + r < 0 || py - r > size) continue;
          const grad = ctx.createRadialGradient(px, py, r * 0.08, px, py, r);
          grad.addColorStop(0, col);
          grad.addColorStop(1, 'rgba(246, 243, 235, 0)');
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(px, py, r, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // 3. Cold-press paper fiber micro-grain (subtle horizontal & vertical tooth)
    for (let i = 0; i < 1600; i++) {
      const x = rng() * size;
      const y = rng() * size;
      const len = 3 + rng() * 14;
      const warm = rng() > 0.45;
      ctx.strokeStyle = warm
        ? `rgba(176, 168, 150, ${(0.03 + rng() * 0.045).toFixed(3)})`
        : `rgba(255, 254, 250, ${(0.08 + rng() * 0.09).toFixed(3)})`;
      ctx.lineWidth = 0.7 + rng() * 0.9;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + (rng() - 0.5) * len, y + (rng() - 0.5) * len * 0.4);
      ctx.stroke();
    }

    // 4. Tiny hand-sketched graphite grass ticks & paper speckles
    for (let i = 0; i < 420; i++) {
      const x = rng() * size;
      const y = rng() * size;
      const isGrassTick = rng() < 0.35;
      if (isGrassTick) {
        ctx.strokeStyle = `rgba(116, 134, 110, ${(0.08 + rng() * 0.08).toFixed(3)})`;
        ctx.lineWidth = 0.9;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + (rng() - 0.5) * 4.5, y - 3.5 - rng() * 3.5);
        ctx.stroke();
      } else {
        ctx.fillStyle = `rgba(130, 124, 114, ${(0.04 + rng() * 0.05).toFixed(3)})`;
        ctx.fillRect(x, y, 1.3, 1.3);
      }
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  cachedWarmPaperGroundTex = tex;
  return tex;
}

// ============================================================================
// 5. Sky Phase Palette Tinting for Grass & Horizon Harmony
// ============================================================================

export interface MeadowAtmosphereColors {
  rootHex: string;
  tipHex: string;
  skyTintHex: string;
  sunMoteHex: string;
  sunMoteOpacity: number;
  vignetteWarmth: number;
}

/**
 * Resolves harmonious sketchbook grass root/tip colors, sky tint, and ambient
 * sun-mote palette across all 5 circadian phases (Dawn, Day, Sunset, Twilight, Night).
 */
export function resolveMeadowAtmospherePalette(
  effectiveHour: number,
  skyPreset: string,
): MeadowAtmosphereColors {
  if (skyPreset === 'night' || effectiveHour < 5.2 || effectiveHour >= 20.8) {
    return {
      rootHex: '#637a86',
      tipHex: '#92aca8',
      skyTintHex: '#c6d2f0',
      sunMoteHex: '#dce6ff',
      sunMoteOpacity: 0.44,
      vignetteWarmth: 0.28,
    };
  }
  if (skyPreset === 'dream') {
    return {
      rootHex: '#73947d',
      tipHex: '#d5dfc2',
      skyTintHex: '#f8eef7',
      sunMoteHex: '#ffe9f6',
      sunMoteOpacity: 0.34,
      vignetteWarmth: 0.16,
    };
  }
  if (skyPreset === 'overcast') {
    return {
      rootHex: '#6c8472',
      tipHex: '#b9c8ae',
      skyTintHex: '#e4e8ee',
      sunMoteHex: '#f0f2f6',
      sunMoteOpacity: 0.16,
      vignetteWarmth: 0.14,
    };
  }
  // Dawn (5.2 - 7.8)
  if (effectiveHour < 7.8) {
    return {
      rootHex: '#6c8d72',
      tipHex: '#d6dec0',
      skyTintHex: '#fff0e4',
      sunMoteHex: '#ffebd2',
      sunMoteOpacity: 0.36,
      vignetteWarmth: 0.18,
    };
  }
  // Sunset / Golden Hour (16.8 - 19.2)
  if (effectiveHour >= 16.8 && effectiveHour < 19.2) {
    return {
      rootHex: '#6c855e',
      tipHex: '#dcd6a6',
      skyTintHex: '#ffe6c6',
      sunMoteHex: '#ffdf9e',
      sunMoteOpacity: 0.42,
      vignetteWarmth: 0.22,
    };
  }
  // Twilight (19.2 - 20.8)
  if (effectiveHour >= 19.2) {
    return {
      rootHex: '#4b6362',
      tipHex: '#8da394',
      skyTintHex: '#b9c0e0',
      sunMoteHex: '#e6e4ff',
      sunMoteOpacity: 0.38,
      vignetteWarmth: 0.24,
    };
  }
  // Crisp Paper Daylight (7.8 - 16.8)
  return {
    rootHex: '#7da178',
    tipHex: '#d8e4be',
    skyTintHex: '#ffffff',
    sunMoteHex: '#fff5d8',
    sunMoteOpacity: 0.28,
    vignetteWarmth: 0.14,
  };
}

// ============================================================================
// 6. Pooled Footstep Dust / Grass Puff Bus (Max 12 Instances, Zero GC)
// ============================================================================

export const FOOTSTEP_PUFF_POOL_SIZE = 12;

export interface FootstepPuffSlot {
  active: boolean;
  age: number;
  maxAge: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  baseScale: number;
  isGrassTint: boolean;
}

export class FootstepPuffBus {
  public readonly slots: FootstepPuffSlot[];
  private cursor = 0;

  constructor(size = FOOTSTEP_PUFF_POOL_SIZE) {
    this.slots = Array.from({ length: size }, () => ({
      active: false,
      age: 0,
      maxAge: 0.55,
      x: 0,
      y: -10,
      z: 0,
      vx: 0,
      vy: 0,
      vz: 0,
      baseScale: 0.08,
      isGrassTint: false,
    }));
  }

  /**
   * Emits 1–2 tiny pastel dust/grass puffs at ground level (zero heap allocations).
   */
  public emit(x: number, z: number, vxHint = 0, vzHint = 0, strength = 1.0): void {
    const count = strength > 1.2 ? 2 : 1;
    for (let i = 0; i < count; i++) {
      const s = this.slots[this.cursor];
      this.cursor = (this.cursor + 1) % this.slots.length;
      const angle = (this.cursor * 2.39996 + i * 1.9) % (Math.PI * 2);
      const spread = (0.18 + (this.cursor % 3) * 0.08) * strength;
      s.active = true;
      s.age = 0;
      s.maxAge = 0.42 + (this.cursor % 3) * 0.08;
      s.x = x + Math.cos(angle) * 0.08;
      s.y = 0.05;
      s.z = z + Math.sin(angle) * 0.08;
      s.vx = Math.cos(angle) * spread - vxHint * 0.14;
      s.vy = (0.32 + (this.cursor % 2) * 0.12) * Math.min(1.4, strength);
      s.vz = Math.sin(angle) * spread - vzHint * 0.14;
      s.baseScale = (0.068 + (this.cursor % 3) * 0.016) * Math.min(1.45, strength);
      s.isGrassTint = this.cursor % 3 === 0;
    }
  }

  public step(dt: number): void {
    const safeDt = Math.min(Math.max(dt, 0.001), 0.08);
    const drag = Math.exp(-3.8 * safeDt);
    for (let i = 0; i < this.slots.length; i++) {
      const s = this.slots[i];
      if (!s.active) continue;
      s.age += safeDt;
      if (s.age >= s.maxAge) {
        s.active = false;
        s.y = -10;
        continue;
      }
      s.x += s.vx * safeDt;
      s.y += s.vy * safeDt;
      s.z += s.vz * safeDt;
      s.vx *= drag;
      s.vz *= drag;
      s.vy = Math.max(0.02, s.vy * drag);
    }
  }
}

export const footstepPuffBus = new FootstepPuffBus(FOOTSTEP_PUFF_POOL_SIZE);
