import * as THREE from 'three';

/**
 * Project Carousel Faithful Shader & Procedural Texture Library
 * -------------------------------------------------------------
 * Matches moopy33's Godot + Blender visual pipeline across Ep 1–12:
 *  - True-sRGB screen-space Ben-Day comic halftone dot shading in shadow regions
 *  - Crisp #1E1D20 charcoal-black outlines
 *  - Real-time warm amber lantern point-light illumination across snow & props (Ep 10–12)
 *  - Ep 12 snow-patched winter disc, black-outlined hollow-circle snowflakes, tiny snow footprints
 *  - Ep 9 mixed-media 2D black-ink + messy colorful crayon-scribble flowers
 *  - Ep 5 persistent abstract black-ink easel drawing
 * Zero per-frame allocations!
 */

export const CAROUSEL_INK = '#1E1D20';
export const CAROUSEL_DAYLIGHT_VOID = '#F6F5F0';
export const CAROUSEL_WINTER_SKY = '#D6D8D4';
export const CAROUSEL_TWILIGHT_SKY = '#272A3E';
export const CAROUSEL_LANTERN_AMBER = '#FFA238';
/** Unified physical CSS-pixel Ben-Day dot pitch shared across Yumi & all Carousel props. */
export const UNIFIED_HALFTONE_DOT_SCALE = 4.2;

const COLOR_SPACE_INCLUDE = (THREE.ShaderChunk as Record<string, string>)
  .colorspace_fragment
  ? '#include <colorspace_fragment>'
  : '#include <encodings_fragment>';

/** Shared live uniform references updated ONCE per frame by CarouselAtmosphere (zero GC!). */
export const sharedCarouselUniforms = {
  // Upper-left-side directional sun matching @moopy33's crisp 2-tone + Ben-Day halftone shading across Ep 1–12
  uLightDir: { value: new THREE.Vector3(-0.62, 0.72, 0.34).normalize() },
  uAmbientTint: { value: new THREE.Color('#ffffff') },
  uAmbientMix: { value: 0.0 },
  uLanternPos: { value: new THREE.Vector3(1.55, 0.25, -1.15) },
  uLanternColor: { value: new THREE.Color('#ffa238') },
  uLanternIntensity: { value: 0.0 },
  /** Live renderer DPR so screen-space Ben-Day dots keep identical physical pitch on 1x–3x screens. */
  uPixelRatio: { value: 1.0 },
};

export interface DynamicContactShadowOut {
  scale: number;
  opacity: number;
  visible: boolean;
}

/**
 * Pure, zero-allocation height-coupled contact shadow attenuation for grounded & lifted 3D props
 * (ball, blocks, cups, lantern). Softens opacity and tightens radius smoothly as lift rises.
 */
export function computeDynamicContactShadow(
  liftHeightM: number,
  baseOpacity: number,
  out: DynamicContactShadowOut = { scale: 1, opacity: baseOpacity, visible: true },
): DynamicContactShadowOut {
  const lift = Math.max(0, Number.isFinite(liftHeightM) ? liftHeightM : 0);
  const clampedBase = Math.max(0, Math.min(1, baseOpacity));
  const scale = Math.max(0.42, 1.0 - lift * 0.28);
  const opacity = clampedBase * Math.exp(-lift * 1.18);
  out.scale = scale;
  out.opacity = opacity < 0.015 ? 0 : opacity;
  out.visible = out.opacity > 0.015;
  return out;
}

export interface CarouselHalftoneOptions {
  color: string;
  shadeFactor?: number;
  halftoneStrength?: number;
  dotScale?: number;
  side?: THREE.Side;
  map?: THREE.Texture | null;
}

let _whitePixelTex: THREE.DataTexture | null = null;
function getWhitePixelTex(): THREE.DataTexture {
  if (_whitePixelTex) return _whitePixelTex;
  _whitePixelTex = new THREE.DataTexture(
    new Uint8Array([255, 255, 255, 255]),
    1,
    1,
    THREE.RGBAFormat,
  );
  _whitePixelTex.needsUpdate = true;
  return _whitePixelTex;
}

/**
 * Screen-space 30°-rotated Ben-Day comic halftone cel shader with real-time
 * warm amber lantern glow and zero muddy PBR darkening.
 */
export function createCarouselHalftoneMaterial(
  options: CarouselHalftoneOptions,
): THREE.ShaderMaterial {
  const {
    color,
    shadeFactor = 0.80,
    halftoneStrength = 0.62,
    dotScale = UNIFIED_HALFTONE_DOT_SCALE,
    side = THREE.FrontSide,
    map = null,
  } = options;

  return new THREE.ShaderMaterial({
    side,
    toneMapped: false,
    uniforms: {
      uBaseColor: { value: new THREE.Color(color) },
      uShadeFactor: { value: shadeFactor },
      uHalftoneStrength: { value: halftoneStrength },
      uDotScale: { value: dotScale },
      uPixelRatio: sharedCarouselUniforms.uPixelRatio,
      uHasMap: { value: map ? 1.0 : 0.0 },
      uMap: { value: map ?? getWhitePixelTex() },
      // Shared live scene uniforms (mutated in-place once per frame)
      uLightDir: sharedCarouselUniforms.uLightDir,
      uAmbientTint: sharedCarouselUniforms.uAmbientTint,
      uAmbientMix: sharedCarouselUniforms.uAmbientMix,
      uLanternPos: sharedCarouselUniforms.uLanternPos,
      uLanternColor: sharedCarouselUniforms.uLanternColor,
      uLanternIntensity: sharedCarouselUniforms.uLanternIntensity,
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      varying vec2 vUv;
      void main() {
        vUv = uv;
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldPos = worldPos.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uBaseColor;
      uniform float uShadeFactor;
      uniform float uHalftoneStrength;
      uniform float uDotScale;
      uniform float uPixelRatio;
      uniform float uHasMap;
      uniform sampler2D uMap;
      uniform vec3 uLightDir;
      uniform vec3 uAmbientTint;
      uniform float uAmbientMix;
      uniform vec3 uLanternPos;
      uniform vec3 uLanternColor;
      uniform float uLanternIntensity;

      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      varying vec2 vUv;

      void main() {
        vec3 n = normalize(vWorldNormal);
        float ndl = dot(n, normalize(uLightDir));

        vec3 albedo = uBaseColor;
        if (uHasMap > 0.5) {
          albedo *= texture2D(uMap, vUv).rgb;
        }

        // Crisp 2-band cel step unified with Yumi's cel threshold for seamless ink-and-paper cohesion
        float lit = smoothstep(0.14, 0.28, ndl);
        vec3 shadowCol = albedo * uShadeFactor;
        vec3 col = mix(shadowCol, albedo, lit);

        // Signature rotated 30° Ben-Day comic halftone dot grid (DPR-normalized for identical pitch on all screens)
        float shadowBand = 1.0 - smoothstep(-0.14, 0.44, ndl);
        if (shadowBand > 0.01 && uHalftoneStrength > 0.01) {
          float angle = 0.52359877;
          float c = cos(angle);
          float s = sin(angle);
          float effectiveDotScale = max(2.4, uDotScale * max(1.0, uPixelRatio));
          vec2 rotCoord = vec2(
            gl_FragCoord.x * c - gl_FragCoord.y * s,
            gl_FragCoord.x * s + gl_FragCoord.y * c
          ) / effectiveDotScale;
          vec2 cell = fract(rotCoord) - 0.5;
          float dotDist = length(cell);
          float dotRadius = 0.17 + shadowBand * 0.26;
          float dotMask = 1.0 - smoothstep(dotRadius - 0.06, dotRadius + 0.04, dotDist);
          col = mix(col, col * (1.0 - uHalftoneStrength * 0.54), dotMask * shadowBand);
        }

        // Atmosphere tint (overcast winter / twilight)
        col = mix(col, col * uAmbientTint, uAmbientMix);

        // Real-time warm amber lantern point-light illumination (Ep 10–12)
        if (uLanternIntensity > 0.01) {
          vec3 toLantern = uLanternPos - vWorldPos;
          float dist = length(toLantern);
          float atten = 1.0 / (1.0 + dist * dist * 0.36);
          float warmFace = max(0.30, dot(n, normalize(toLantern)) * 0.70 + 0.30);
          col += uLanternColor * (atten * warmFace * uLanternIntensity * 0.44);
        }

        gl_FragColor = vec4(col, 1.0);
        ${COLOR_SPACE_INCLUDE}
      }
    `,
  });
}

let cachedCarouselOutlineMat: THREE.MeshBasicMaterial | null = null;
export function getCarouselOutlineMaterial(): THREE.MeshBasicMaterial {
  if (cachedCarouselOutlineMat) return cachedCarouselOutlineMat;
  cachedCarouselOutlineMat = new THREE.MeshBasicMaterial({
    color: CAROUSEL_INK,
    side: THREE.BackSide,
    toneMapped: false,
  });
  return cachedCarouselOutlineMat;
}

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

let cachedWinterGroundTex: THREE.CanvasTexture | null = null;
/**
 * Ep 12 Winter ground texture: crisp pale white disc surface with organic soft
 * pale blue-gray snow drift patches (`#D8E1EC` / `#E3EAF2`), zero green meadow washes.
 */
export function getWinterSnowGroundTexture(): THREE.CanvasTexture {
  if (cachedWinterGroundTex) return cachedWinterGroundTex;
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    // Cool crisp off-white snow base matching Ep 12 "Tomorrow"
    ctx.fillStyle = '#edf0f4';
    ctx.fillRect(0, 0, size, size);

    const rng = createRng(12026);
    // Painterly irregular cool blue-grey snow drift blotches (#C8D3E3 / #D6DFEC)
    for (let i = 0; i < 46; i++) {
      const ang = rng() * Math.PI * 2;
      const dist = Math.sqrt(rng()) * (size * 0.42);
      const cx = size * 0.5 + Math.cos(ang) * dist;
      const cy = size * 0.5 + Math.sin(ang) * dist;
      const rx = 42 + rng() * 124;
      const ry = 26 + rng() * 88;
      const rot = rng() * Math.PI;
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(rot);
      const grad = ctx.createRadialGradient(0, 0, Math.min(rx, ry) * 0.18, 0, 0, Math.max(rx, ry));
      grad.addColorStop(0, i % 2 === 0 ? 'rgba(182, 198, 220, 0.54)' : 'rgba(198, 210, 228, 0.42)');
      grad.addColorStop(0.64, 'rgba(204, 215, 232, 0.22)');
      grad.addColorStop(1, 'rgba(237, 240, 244, 0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Signature Ep 12 pale grey outer circular snow bevel border right inside the black rim
    ctx.save();
    ctx.beginPath();
    ctx.arc(size * 0.5, size * 0.5, size * 0.475, 0, Math.PI * 2);
    ctx.lineWidth = 34;
    ctx.strokeStyle = 'rgba(194, 200, 208, 0.55)';
    ctx.stroke();
    ctx.restore();

    // Subtle crisp frost stipple
    for (let i = 0; i < 800; i++) {
      const x = rng() * size;
      const y = rng() * size;
      ctx.fillStyle =
        rng() > 0.5
          ? 'rgba(154, 170, 192, 0.14)'
          : 'rgba(255, 255, 255, 0.28)';
      ctx.fillRect(x, y, 2, 2);
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  cachedWinterGroundTex = tex;
  return tex;
}

let cachedDaylightGroundTex: THREE.CanvasTexture | null = null;
/**
 * Ep 1–10 Daylight ground texture: stark, clean warm off-white paper disc (`#FAF9F4`).
 */
export function getDaylightDiscTexture(): THREE.CanvasTexture {
  if (cachedDaylightGroundTex) return cachedDaylightGroundTex;
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.fillStyle = '#faf9f4';
    ctx.fillRect(0, 0, size, size);
    const rng = createRng(3301);
    for (let i = 0; i < 420; i++) {
      ctx.fillStyle =
        rng() > 0.5 ? 'rgba(180, 176, 166, 0.05)' : 'rgba(255, 255, 252, 0.12)';
      ctx.fillRect(rng() * size, rng() * size, 2, 2);
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  cachedDaylightGroundTex = tex;
  return tex;
}

let cachedSnowflakeTex: THREE.CanvasTexture | null = null;
/**
 * Iconic Ep 11–12 Project Carousel snowflake: crisp white circle with bold black ink ring!
 */
export function getHollowSnowflakeTexture(): THREE.CanvasTexture {
  if (cachedSnowflakeTex) return cachedSnowflakeTex;
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, size, size);
    ctx.beginPath();
    ctx.arc(size * 0.5, size * 0.5, size * 0.34, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.fill();
    ctx.lineWidth = 4.6;
    ctx.strokeStyle = CAROUSEL_INK;
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  cachedSnowflakeTex = tex;
  return tex;
}

let cachedFootprintTex: THREE.CanvasTexture | null = null;
/**
 * Ep 11–12 tiny pale blue-gray oval snow footprint left behind Yumi as she walks.
 */
export function getFootprintDecalTexture(): THREE.CanvasTexture {
  if (cachedFootprintTex) return cachedFootprintTex;
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, size, size);
    ctx.beginPath();
    ctx.ellipse(size * 0.5, size * 0.5, size * 0.24, size * 0.34, 0, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(166, 178, 198, 0.52)';
    ctx.fill();
    ctx.lineWidth = 2.6;
    ctx.strokeStyle = 'rgba(84, 92, 112, 0.55)';
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  cachedFootprintTex = tex;
  return tex;
}

let cachedCarouselSunTex: THREE.CanvasTexture | null = null;
let cachedCarouselSunBoilFrames: THREE.CanvasTexture[] | null = null;

function buildSketchSunFrame(frameIdx: number): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const rng = createRng(9103 + frameIdx * 7919);
    ctx.clearRect(0, 0, size, size);
    ctx.strokeStyle = CAROUSEL_INK;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    const cx = size * 0.5 + (rng() - 0.5) * 2.2;
    const cy = size * 0.5 + (rng() - 0.5) * 2.2;
    const r = 42;

    // Hand-drawn wobbly open ink circle (authentic 5 FPS boil matching Ep 4–10)
    ctx.lineWidth = 4.3;
    ctx.beginPath();
    const segs = 28;
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      const wob = Math.sin(a * 3 + frameIdx * 2.1) * 1.6 + (rng() - 0.5) * 1.4;
      const px = cx + Math.cos(a) * (r + wob);
      const py = cy + Math.sin(a) * (r + wob);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.stroke();

    // 10 crisp uneven short ink dash rays with frame-to-frame micro-boil
    const rayAngles = [0.08, 0.72, 1.32, 1.94, 2.55, 3.22, 3.85, 4.46, 5.06, 5.66];
    for (let i = 0; i < rayAngles.length; i++) {
      const a = rayAngles[i] + (rng() - 0.5) * 0.05;
      const r0 = r + 14 + (i % 2) * 4 + (rng() - 0.5) * 2.4;
      const r1 = r0 + 22 + ((i * 7) % 10) + (rng() - 0.5) * 3.2;
      const mx = cx + Math.cos(a) * ((r0 + r1) * 0.5) + (rng() - 0.5) * 2.6;
      const my = cy + Math.sin(a) * ((r0 + r1) * 0.5) + (rng() - 0.5) * 2.6;
      ctx.lineWidth = i % 2 === 0 ? 3.9 : 3.3;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(a) * r0, cy + Math.sin(a) * r0);
      ctx.quadraticCurveTo(mx, my, cx + Math.cos(a) * r1, cy + Math.sin(a) * r1);
      ctx.stroke();
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Minimalist Ep 4–10 hand-drawn black-ink sun (open circle + short sketchy radiating rays).
 */
export function getCarouselSketchSunTexture(): THREE.CanvasTexture {
  if (cachedCarouselSunTex) return cachedCarouselSunTex;
  cachedCarouselSunTex = getCarouselSketchSunBoilFrames()[0];
  return cachedCarouselSunTex;
}

/**
 * 3-frame hand-drawn line-boil sequence for the Ep 4–10 sketchy ink sun (5 FPS).
 */
export function getCarouselSketchSunBoilFrames(): THREE.CanvasTexture[] {
  if (cachedCarouselSunBoilFrames) return cachedCarouselSunBoilFrames;
  cachedCarouselSunBoilFrames = [
    buildSketchSunFrame(0),
    buildSketchSunFrame(1),
    buildSketchSunFrame(2),
  ];
  return cachedCarouselSunBoilFrames;
}

let cachedMailboxEnvelopeTex: THREE.CanvasTexture | null = null;
/**
 * Hand-drawn pinkish-red floating envelope outline icon hovering above the mailbox
 * (exact match to `@moopy33` Short mailbox notification icon).
 */
export function getMailboxEnvelopeIconTexture(): THREE.CanvasTexture {
  if (cachedMailboxEnvelopeTex) return cachedMailboxEnvelopeTex;
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, size, size);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // Soft translucent paper fill inside envelope
    ctx.fillStyle = 'rgba(255, 251, 252, 0.92)';
    ctx.beginPath();
    ctx.roundRect(18, 34, 92, 62, 7);
    ctx.fill();

    // Iconic pinkish-red hand-drawn outline + V flap
    ctx.strokeStyle = '#df6f87';
    ctx.lineWidth = 6.2;
    ctx.beginPath();
    ctx.roundRect(18, 34, 92, 62, 7);
    ctx.stroke();

    ctx.lineWidth = 5.4;
    ctx.beginPath();
    ctx.moveTo(22, 39);
    ctx.quadraticCurveTo(64, 72, 106, 39);
    ctx.stroke();

    // Subtle bottom inner fold lines
    ctx.lineWidth = 3.6;
    ctx.strokeStyle = 'rgba(223, 111, 135, 0.52)';
    ctx.beginPath();
    ctx.moveTo(23, 91);
    ctx.lineTo(48, 68);
    ctx.moveTo(105, 91);
    ctx.lineTo(80, 68);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  cachedMailboxEnvelopeTex = tex;
  return tex;
}

let cachedCupMotionArcTex: THREE.CanvasTexture | null = null;
/**
 * Crisp white hand-drawn curved motion-arc slash trail displayed when a shell cup flips upright
 * (exact match to `@moopy33` Short "Cheater").
 */
export function getCupMotionArcTexture(): THREE.CanvasTexture {
  if (cachedCupMotionArcTex) return cachedCupMotionArcTex;
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, size, size);
    ctx.lineCap = 'round';

    // Bold tapering white crescent sweep with crisp thin dark edge so it pops against both snow & daylight
    ctx.strokeStyle = 'rgba(30, 29, 32, 0.58)';
    ctx.lineWidth = 13;
    ctx.beginPath();
    ctx.arc(64, 76, 44, Math.PI * 1.12, Math.PI * 1.84);
    ctx.stroke();

    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 8.5;
    ctx.beginPath();
    ctx.arc(64, 76, 44, Math.PI * 1.1, Math.PI * 1.86);
    ctx.stroke();

    // Secondary thin inner motion streak
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(64, 76, 31, Math.PI * 1.24, Math.PI * 1.72);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  cachedCupMotionArcTex = tex;
  return tex;
}

const crayonFlowerTexCache = new Map<string, THREE.CanvasTexture>();
/**
 * Ep 9 Mixed-Media Crayon-Scribble Flower Texture:
 * Crisp hand-drawn black ink stem + leaves + bold white circle center + wild
 * colorful marker/crayon scribble petals (matching `Garden` & `at some point.`).
 */
export function getCrayonFlowerTexture(
  style: 'daisy' | 'sunflower' | 'cluster' | 'tulip',
  colorHex: string,
): THREE.CanvasTexture {
  const key = `${style}:${colorHex}`;
  const existing = crayonFlowerTexCache.get(key);
  if (existing) return existing;

  const w = 256;
  const h = 320;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');

  if (ctx) {
    ctx.clearRect(0, 0, w, h);
    let seed = 77;
    for (let i = 0; i < key.length; i++) seed = (seed * 31 + key.charCodeAt(i)) >>> 0;
    const rng = createRng(seed);

    const drawCrayonLoop = (cx: number, cy: number, rx: number, ry: number, rot: number) => {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(rot);
      // Messy zig-zag crayon fill strokes inside petal
      ctx.strokeStyle = colorHex;
      ctx.lineWidth = 4.4;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      const steps = 11;
      for (let i = 0; i <= steps; i++) {
        const u = i / steps;
        const y = -ry * 0.78 + u * ry * 1.56;
        const halfSpan = Math.sqrt(Math.max(0.05, 1 - Math.pow((u - 0.5) * 2, 2))) * rx * 0.84;
        const x = (i % 2 === 0 ? -1 : 1) * halfSpan + (rng() - 0.5) * 4;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Hand-drawn crayon outline loop
      ctx.lineWidth = 3.2;
      ctx.beginPath();
      ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    };

    // 1. Hand-drawn black ink stem + two sketchy leaves
    ctx.strokeStyle = CAROUSEL_INK;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = 6.2;
    ctx.beginPath();
    ctx.moveTo(128, 310);
    ctx.quadraticCurveTo(124 + (rng() - 0.5) * 14, 215, 128, 124);
    ctx.stroke();

    // Left & right outlined leaves
    ctx.lineWidth = 4.5;
    ctx.fillStyle = '#faf9f4';
    for (const side of [-1, 1]) {
      ctx.beginPath();
      ctx.moveTo(128, 268 - (side > 0 ? 18 : 0));
      ctx.quadraticCurveTo(
        128 + side * 46,
        244 - (side > 0 ? 18 : 0),
        128 + side * 66,
        220 - (side > 0 ? 18 : 0),
      );
      ctx.quadraticCurveTo(
        128 + side * 38,
        282 - (side > 0 ? 18 : 0),
        128,
        268 - (side > 0 ? 18 : 0),
      );
      ctx.fill();
      ctx.stroke();
    }

    // 2. Crayon-scribble blossom head
    const hx = 128;
    const hy = 114;
    if (style === 'daisy') {
      const petals = 6;
      for (let i = 0; i < petals; i++) {
        const a = (i / petals) * Math.PI * 2 + 0.15;
        drawCrayonLoop(hx + Math.cos(a) * 44, hy + Math.sin(a) * 44, 22, 34, a + Math.PI / 2);
      }
    } else if (style === 'sunflower') {
      const petals = 9;
      for (let i = 0; i < petals; i++) {
        const a = (i / petals) * Math.PI * 2;
        drawCrayonLoop(hx + Math.cos(a) * 46, hy + Math.sin(a) * 46, 17, 36, a + Math.PI / 2);
      }
    } else if (style === 'cluster') {
      const spots = [
        [0, -34],
        [-34, -8],
        [34, -10],
        [-22, 26],
        [24, 24],
      ];
      for (let i = 0; i < spots.length; i++) {
        drawCrayonLoop(hx + spots[i][0], hy + spots[i][1], 24, 22, rng() * 1.4);
      }
    } else {
      drawCrayonLoop(hx - 24, hy - 8, 22, 42, -0.35);
      drawCrayonLoop(hx + 24, hy - 8, 22, 42, 0.35);
      drawCrayonLoop(hx, hy - 14, 24, 46, 0);
    }

    // 3. Bold black-outlined pure white center circle (signature Ep 9 look!)
    ctx.beginPath();
    ctx.arc(hx, hy, style === 'cluster' ? 18 : 26, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
    ctx.lineWidth = 5.5;
    ctx.strokeStyle = CAROUSEL_INK;
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  crayonFlowerTexCache.set(key, tex);
  return tex;
}

let cachedYumiEaselPaintingTex: THREE.CanvasTexture | null = null;
/**
 * Yumi's iconic Ep 5 persistent abstract black-ink easel painting (circular flower/eye/spiral
 * with cross-hatched shading, preserved on the easel through Ep 6–12!).
 */
export function getYumiAbstractPaintingTexture(): THREE.CanvasTexture {
  if (cachedYumiEaselPaintingTex) return cachedYumiEaselPaintingTex;
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.fillStyle = '#faf9f5';
    ctx.fillRect(0, 0, size, size);
    ctx.strokeStyle = CAROUSEL_INK;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // Outer irregular sketched circle
    ctx.lineWidth = 10;
    ctx.beginPath();
    ctx.arc(256, 258, 148, 0.15, Math.PI * 1.92);
    ctx.stroke();

    // Inner spiral flower bud / eye
    ctx.lineWidth = 8;
    ctx.beginPath();
    for (let i = 0; i < 60; i++) {
      const a = i * 0.24;
      const r = 6 + i * 1.05;
      const x = 258 + Math.cos(a) * r;
      const y = 248 + Math.sin(a) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Stem stroke below spiral
    ctx.lineWidth = 9;
    ctx.beginPath();
    ctx.moveTo(256, 308);
    ctx.lineTo(254, 422);
    ctx.stroke();

    // Cross-hatched ink corner shadow (matching Ep 5–11 easel canvas)
    ctx.lineWidth = 5;
    for (let i = 0; i < 8; i++) {
      ctx.beginPath();
      ctx.moveTo(118 + i * 14, 340 + i * 7);
      ctx.lineTo(192 + i * 11, 290 + i * 12);
      ctx.stroke();
    }

    // Little curving accent marks around top
    ctx.lineWidth = 6.5;
    ctx.beginPath();
    ctx.arc(256, 258, 178, -2.2, -1.5);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(256, 258, 178, -0.5, 0.35);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  cachedYumiEaselPaintingTex = tex;
  return tex;
}

// ============================================================================
// 4 Stunning Hand-Drawn Seasons Palette & Procedural Sketchbook Textures (v5)
// ============================================================================

export type CarouselSeasonId = 'winter' | 'spring' | 'summer' | 'autumn';

export interface SeasonAtmosphereSpec {
  skyHex: string;
  ambientTintHex: string;
  ambientMix: number;
  sunIntensity: number;
  sunColorHex: string;
  hemiIntensity: number;
  lanternBoost: number;
  discTintHex: string;
  treeFoliageHex: string;
  treeTrunkHex: string;
  showSketchSun: boolean;
}

export function resolveSeasonAtmosphereSpec(
  season: CarouselSeasonId,
  twilight: boolean,
  isWhiteVoid = false,
): SeasonAtmosphereSpec {
  if (isWhiteVoid) {
    return {
      skyHex: CAROUSEL_DAYLIGHT_VOID,
      ambientTintHex: '#ffffff',
      ambientMix: 0,
      sunIntensity: 1.52,
      sunColorHex: '#ffffff',
      hemiIntensity: 1.28,
      lanternBoost: 0,
      discTintHex: '#ffffff',
      treeFoliageHex: '#ebedea',
      treeTrunkHex: '#cfd2cf',
      showSketchSun: false,
    };
  }

  if (twilight) {
    switch (season) {
      case 'spring':
        return {
          skyHex: '#25263d',
          ambientTintHex: '#b4aad4',
          ambientMix: 0.40,
          sunIntensity: 0.78,
          sunColorHex: '#dbe4ff',
          hemiIntensity: 0.76,
          lanternBoost: 1.95,
          discTintHex: '#8d8cb0',
          treeFoliageHex: '#8894a8',
          treeTrunkHex: '#73768a',
          showSketchSun: false,
        };
      case 'summer':
        return {
          skyHex: '#1d243b',
          ambientTintHex: '#95a8d4',
          ambientMix: 0.38,
          sunIntensity: 0.80,
          sunColorHex: '#d4e2ff',
          hemiIntensity: 0.78,
          lanternBoost: 2.0,
          discTintHex: '#7f8cae',
          treeFoliageHex: '#5c7c74',
          treeTrunkHex: '#6e6a78',
          showSketchSun: false,
        };
      case 'autumn':
        return {
          skyHex: '#2c2338',
          ambientTintHex: '#c69fa8',
          ambientMix: 0.42,
          sunIntensity: 0.76,
          sunColorHex: '#ffd8ba',
          hemiIntensity: 0.74,
          lanternBoost: 2.15,
          discTintHex: '#918096',
          treeFoliageHex: '#a16c56',
          treeTrunkHex: '#766168',
          showSketchSun: false,
        };
      case 'winter':
      default:
        return {
          skyHex: CAROUSEL_TWILIGHT_SKY,
          ambientTintHex: '#9ba5cc',
          ambientMix: 0.42,
          sunIntensity: 0.75,
          sunColorHex: '#dce6ff',
          hemiIntensity: 0.72,
          lanternBoost: 2.0,
          discTintHex: '#8087a6',
          treeFoliageHex: '#bfc8dc',
          treeTrunkHex: '#8b92a8',
          showSketchSun: false,
        };
    }
  }

  switch (season) {
    case 'spring':
      return {
        skyHex: '#e3f1f8',
        ambientTintHex: '#f6fcf4',
        ambientMix: 0.08,
        sunIntensity: 1.48,
        sunColorHex: '#fff9f2',
        hemiIntensity: 1.26,
        lanternBoost: 0.55,
        discTintHex: '#f8fcf5',
        treeFoliageHex: '#9ec99a',
        treeTrunkHex: '#b99d88',
        showSketchSun: true,
      };
    case 'summer':
      return {
        skyHex: '#cde6fa',
        ambientTintHex: '#fdfbe8',
        ambientMix: 0.06,
        sunIntensity: 1.62,
        sunColorHex: '#fff9e8',
        hemiIntensity: 1.32,
        lanternBoost: 0.35,
        discTintHex: '#f8fbe8',
        treeFoliageHex: '#73b072',
        treeTrunkHex: '#a98a6e',
        showSketchSun: true,
      };
    case 'autumn':
      return {
        skyHex: '#ecdac6',
        ambientTintHex: '#fce4cc',
        ambientMix: 0.16,
        sunIntensity: 1.44,
        sunColorHex: '#ffe7c7',
        hemiIntensity: 1.20,
        lanternBoost: 1.25,
        discTintHex: '#f9f0e2',
        treeFoliageHex: '#db8a4c',
        treeTrunkHex: '#a5846c',
        showSketchSun: true,
      };
    case 'winter':
    default:
      return {
        skyHex: CAROUSEL_WINTER_SKY,
        ambientTintHex: '#eef1f6',
        ambientMix: 0.14,
        sunIntensity: 1.25,
        sunColorHex: '#ffffff',
        hemiIntensity: 1.18,
        lanternBoost: 1.25,
        discTintHex: '#f4f5f3',
        treeFoliageHex: '#ebedea',
        treeTrunkHex: '#cfd2cf',
        showSketchSun: false,
      };
  }
}

let cachedSpringGroundTex: THREE.CanvasTexture | null = null;
/**
 * Spring ground texture: lush pastel watercolor spring grass meadow with clover washes,
 * sunlit chartreuse glades, tiny sketched grass tufts, and scattered pink cherry petals.
 */
export function getSpringGroundTexture(): THREE.CanvasTexture {
  if (cachedSpringGroundTex) return cachedSpringGroundTex;
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    // Rich fresh pastel spring grass base (unmistakably green meadow, never white snow)
    const baseGrad = ctx.createRadialGradient(
      size * 0.5,
      size * 0.5,
      size * 0.06,
      size * 0.5,
      size * 0.5,
      size * 0.5,
    );
    baseGrad.addColorStop(0, '#d8eac8');
    baseGrad.addColorStop(0.62, '#c8e2b8');
    baseGrad.addColorStop(1, '#b5d6a6');
    ctx.fillStyle = baseGrad;
    ctx.fillRect(0, 0, size, size);
    const rng = createRng(4041);

    // Layered watercolor grass, clover, and soft blossom drifts
    for (let i = 0; i < 56; i++) {
      const ang = rng() * Math.PI * 2;
      const dist = Math.sqrt(rng()) * (size * 0.43);
      const cx = size * 0.5 + Math.cos(ang) * dist;
      const cy = size * 0.5 + Math.sin(ang) * dist;
      const rx = 52 + rng() * 130;
      const ry = 34 + rng() * 94;
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(rng() * Math.PI);
      const grad = ctx.createRadialGradient(0, 0, 12, 0, 0, Math.max(rx, ry));
      const mode = i % 4;
      grad.addColorStop(
        0,
        mode === 0
          ? 'rgba(246, 186, 206, 0.42)'
          : mode === 1
            ? 'rgba(138, 196, 126, 0.52)'
            : mode === 2
              ? 'rgba(214, 232, 162, 0.46)'
              : 'rgba(156, 206, 146, 0.48)',
      );
      grad.addColorStop(
        0.65,
        mode === 0
          ? 'rgba(248, 202, 218, 0.16)'
          : 'rgba(154, 204, 142, 0.18)',
      );
      grad.addColorStop(1, 'rgba(200, 226, 184, 0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Lush mossy spring outer rim bevel
    ctx.save();
    ctx.beginPath();
    ctx.arc(size * 0.5, size * 0.5, size * 0.475, 0, Math.PI * 2);
    ctx.lineWidth = 38;
    ctx.strokeStyle = 'rgba(122, 174, 114, 0.62)';
    ctx.stroke();
    ctx.restore();

    // Subtle hand-sketched 3-blade spring grass tufts & tiny white clover blossoms
    ctx.strokeStyle = 'rgba(72, 114, 68, 0.34)';
    ctx.lineWidth = 1.6;
    ctx.lineCap = 'round';
    for (let i = 0; i < 110; i++) {
      const ang = rng() * Math.PI * 2;
      const dist = Math.sqrt(rng()) * (size * 0.44);
      const gx = size * 0.5 + Math.cos(ang) * dist;
      const gy = size * 0.5 + Math.sin(ang) * dist;
      ctx.beginPath();
      ctx.moveTo(gx, gy);
      ctx.lineTo(gx - 3, gy - 6);
      ctx.moveTo(gx, gy);
      ctx.lineTo(gx + 0.5, gy - 8);
      ctx.moveTo(gx, gy);
      ctx.lineTo(gx + 3.5, gy - 5.5);
      ctx.stroke();
    }

    // Scattered resting pink cherry blossom petals on the meadow
    for (let i = 0; i < 115; i++) {
      const ang = rng() * Math.PI * 2;
      const dist = Math.sqrt(rng()) * (size * 0.44);
      const px = size * 0.5 + Math.cos(ang) * dist;
      const py = size * 0.5 + Math.sin(ang) * dist;
      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(rng() * Math.PI * 2);
      ctx.fillStyle = i % 2 === 0 ? 'rgba(246, 162, 190, 0.88)' : 'rgba(255, 206, 222, 0.92)';
      ctx.strokeStyle = 'rgba(30, 29, 32, 0.36)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.ellipse(0, 0, 7, 4.1, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  cachedSpringGroundTex = tex;
  return tex;
}

let cachedSummerGroundTex: THREE.CanvasTexture | null = null;
/**
 * Summer ground texture: vibrant sun-drenched grassy meadow green with golden sun-pools,
 * deeper emerald clover shadows, sketched grass strokes, and tiny sunlit buttercups.
 */
export function getSummerGroundTexture(): THREE.CanvasTexture {
  if (cachedSummerGroundTex) return cachedSummerGroundTex;
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    // Rich sunlit summer meadow base (lush warm green, never white)
    const baseGrad = ctx.createRadialGradient(
      size * 0.5,
      size * 0.5,
      size * 0.05,
      size * 0.5,
      size * 0.5,
      size * 0.5,
    );
    baseGrad.addColorStop(0, '#c8e39a');
    baseGrad.addColorStop(0.58, '#b1d685');
    baseGrad.addColorStop(1, '#98c472');
    ctx.fillStyle = baseGrad;
    ctx.fillRect(0, 0, size, size);
    const rng = createRng(7702);

    // Sun-dappled golden pools + deep lush summer grass washes
    for (let i = 0; i < 54; i++) {
      const ang = rng() * Math.PI * 2;
      const dist = Math.sqrt(rng()) * (size * 0.43);
      const cx = size * 0.5 + Math.cos(ang) * dist;
      const cy = size * 0.5 + Math.sin(ang) * dist;
      const rx = 56 + rng() * 138;
      const ry = 38 + rng() * 98;
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(rng() * Math.PI);
      const grad = ctx.createRadialGradient(0, 0, 14, 0, 0, Math.max(rx, ry));
      const mode = i % 3;
      grad.addColorStop(
        0,
        mode === 0
          ? 'rgba(242, 218, 122, 0.48)'
          : mode === 1
            ? 'rgba(116, 182, 92, 0.54)'
            : 'rgba(148, 202, 108, 0.46)',
      );
      grad.addColorStop(
        0.65,
        mode === 0
          ? 'rgba(246, 226, 144, 0.18)'
          : 'rgba(128, 188, 98, 0.18)',
      );
      grad.addColorStop(1, 'rgba(177, 214, 133, 0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Lush deep summer grass outer rim bevel
    ctx.save();
    ctx.beginPath();
    ctx.arc(size * 0.5, size * 0.5, size * 0.475, 0, Math.PI * 2);
    ctx.lineWidth = 38;
    ctx.strokeStyle = 'rgba(98, 156, 78, 0.65)';
    ctx.stroke();
    ctx.restore();

    // Hand-inked summer grass strokes
    ctx.strokeStyle = 'rgba(56, 102, 48, 0.36)';
    ctx.lineWidth = 1.7;
    ctx.lineCap = 'round';
    for (let i = 0; i < 130; i++) {
      const ang = rng() * Math.PI * 2;
      const dist = Math.sqrt(rng()) * (size * 0.44);
      const gx = size * 0.5 + Math.cos(ang) * dist;
      const gy = size * 0.5 + Math.sin(ang) * dist;
      ctx.beginPath();
      ctx.moveTo(gx, gy);
      ctx.lineTo(gx - 3.5, gy - 7);
      ctx.moveTo(gx, gy);
      ctx.lineTo(gx + 0.5, gy - 9);
      ctx.moveTo(gx, gy);
      ctx.lineTo(gx + 4, gy - 6.5);
      ctx.stroke();
    }

    // Scattered tiny sunlit wildflower buttercups & white daisies
    for (let i = 0; i < 64; i++) {
      const ang = rng() * Math.PI * 2;
      const dist = Math.sqrt(rng()) * (size * 0.44);
      const fx = size * 0.5 + Math.cos(ang) * dist;
      const fy = size * 0.5 + Math.sin(ang) * dist;
      ctx.fillStyle = i % 3 === 0 ? '#fffbe6' : '#ffe26a';
      ctx.strokeStyle = 'rgba(30, 29, 32, 0.32)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(fx, fy, 3.6 + rng() * 1.4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // Crisp sunny watercolor paper grain stipple
    for (let i = 0; i < 700; i++) {
      ctx.fillStyle =
        rng() > 0.5 ? 'rgba(232, 204, 102, 0.18)' : 'rgba(84, 146, 72, 0.16)';
      ctx.fillRect(rng() * size, rng() * size, 2, 2);
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  cachedSummerGroundTex = tex;
  return tex;
}

let cachedAutumnGroundTex: THREE.CanvasTexture | null = null;
/**
 * Autumn ground texture: rich golden-ochre parchment meadow with warm amber & terracotta
 * watercolor washes, tiny resting ink-outlined fallen autumn leaves, and cozy russet rim bevel.
 */
export function getAutumnGroundTexture(): THREE.CanvasTexture {
  if (cachedAutumnGroundTex) return cachedAutumnGroundTex;
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const baseGrad = ctx.createRadialGradient(
      size * 0.5,
      size * 0.5,
      size * 0.06,
      size * 0.5,
      size * 0.5,
      size * 0.5,
    );
    baseGrad.addColorStop(0, '#f2dfc2');
    baseGrad.addColorStop(0.62, '#e8cfa9');
    baseGrad.addColorStop(1, '#dcba8d');
    ctx.fillStyle = baseGrad;
    ctx.fillRect(0, 0, size, size);
    const rng = createRng(9915);

    for (let i = 0; i < 48; i++) {
      const ang = rng() * Math.PI * 2;
      const dist = Math.sqrt(rng()) * (size * 0.42);
      const cx = size * 0.5 + Math.cos(ang) * dist;
      const cy = size * 0.5 + Math.sin(ang) * dist;
      const rx = 50 + rng() * 128;
      const ry = 32 + rng() * 94;
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(rng() * Math.PI);
      const grad = ctx.createRadialGradient(0, 0, 12, 0, 0, Math.max(rx, ry));
      const mode = i % 3;
      grad.addColorStop(
        0,
        mode === 0
          ? 'rgba(226, 146, 78, 0.46)'
          : mode === 1
            ? 'rgba(202, 106, 72, 0.38)'
            : 'rgba(232, 186, 102, 0.44)',
      );
      grad.addColorStop(1, 'rgba(232, 207, 169, 0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Warm ochre-amber outer rim bevel
    ctx.save();
    ctx.beginPath();
    ctx.arc(size * 0.5, size * 0.5, size * 0.475, 0, Math.PI * 2);
    ctx.lineWidth = 34;
    ctx.strokeStyle = 'rgba(216, 158, 108, 0.52)';
    ctx.stroke();
    ctx.restore();

    // Resting hand-sketched fallen autumn leaves
    const leafColors = ['#df7b42', '#c8503c', '#e6ad49', '#b8623d'];
    for (let i = 0; i < 82; i++) {
      const ang = rng() * Math.PI * 2;
      const dist = Math.sqrt(rng()) * (size * 0.44);
      const lx = size * 0.5 + Math.cos(ang) * dist;
      const ly = size * 0.5 + Math.sin(ang) * dist;
      ctx.save();
      ctx.translate(lx, ly);
      ctx.rotate(rng() * Math.PI * 2);
      ctx.fillStyle = leafColors[i % leafColors.length];
      ctx.strokeStyle = 'rgba(30, 29, 32, 0.48)';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(0, -8);
      ctx.quadraticCurveTo(7, -2, 0, 8);
      ctx.quadraticCurveTo(-7, -2, 0, -8);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  cachedAutumnGroundTex = tex;
  return tex;
}

let cachedSakuraPetalTex: THREE.CanvasTexture | null = null;
/** Crisp notched pink sakura cherry blossom petal with hand-drawn charcoal ink outline. */
export function getSakuraPetalTexture(): THREE.CanvasTexture {
  if (cachedSakuraPetalTex) return cachedSakuraPetalTex;
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d');
  if (ctx) {
    ctx.translate(32, 32);
    const grad = ctx.createLinearGradient(0, -22, 0, 22);
    grad.addColorStop(0, '#ffe3ec');
    grad.addColorStop(1, '#f49cb7');
    ctx.fillStyle = grad;
    ctx.strokeStyle = CAROUSEL_INK;
    ctx.lineWidth = 4.2;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(0, 22);
    ctx.bezierCurveTo(-18, 12, -20, -14, -7, -22);
    ctx.lineTo(0, -14);
    ctx.lineTo(7, -22);
    ctx.bezierCurveTo(20, -14, 18, 12, 0, 22);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  cachedSakuraPetalTex = tex;
  return tex;
}

let cachedAutumnLeafTex: THREE.CanvasTexture | null = null;
/** Crisp hand-drawn autumn leaf silhouette with ink outline and center vein. */
export function getAutumnLeafTexture(): THREE.CanvasTexture {
  if (cachedAutumnLeafTex) return cachedAutumnLeafTex;
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d');
  if (ctx) {
    ctx.translate(32, 32);
    const grad = ctx.createLinearGradient(-16, -22, 16, 22);
    grad.addColorStop(0, '#f0b24a');
    grad.addColorStop(0.55, '#e2743b');
    grad.addColorStop(1, '#be4434');
    ctx.fillStyle = grad;
    ctx.strokeStyle = CAROUSEL_INK;
    ctx.lineWidth = 4;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(0, -24);
    ctx.lineTo(7, -10);
    ctx.lineTo(22, -12);
    ctx.lineTo(13, 2);
    ctx.lineTo(18, 14);
    ctx.lineTo(4, 11);
    ctx.lineTo(0, 24);
    ctx.lineTo(-4, 11);
    ctx.lineTo(-18, 14);
    ctx.lineTo(-13, 2);
    ctx.lineTo(-22, -12);
    ctx.lineTo(-7, -10);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.moveTo(0, -14);
    ctx.lineTo(0, 18);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  cachedAutumnLeafTex = tex;
  return tex;
}

let cachedSummerFireflyTex: THREE.CanvasTexture | null = null;
/** Warm radiant golden sunlight mote / summer firefly glow sprite. */
export function getSummerFireflyTexture(): THREE.CanvasTexture {
  if (cachedSummerFireflyTex) return cachedSummerFireflyTex;
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d');
  if (ctx) {
    const grad = ctx.createRadialGradient(32, 32, 3, 32, 32, 30);
    grad.addColorStop(0, 'rgba(255, 253, 224, 1)');
    grad.addColorStop(0.38, 'rgba(255, 218, 108, 0.88)');
    grad.addColorStop(0.75, 'rgba(246, 182, 72, 0.28)');
    grad.addColorStop(1, 'rgba(246, 182, 72, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 64, 64);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  cachedSummerFireflyTex = tex;
  return tex;
}

let cachedSketchStarTex: THREE.CanvasTexture | null = null;
/** Hand-drawn twinkling 4-point sketchbook twilight star sprite. */
export function getSketchStarTexture(): THREE.CanvasTexture {
  if (cachedSketchStarTex) return cachedSketchStarTex;
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d');
  if (ctx) {
    const glow = ctx.createRadialGradient(32, 32, 2, 32, 32, 28);
    glow.addColorStop(0, 'rgba(255, 253, 232, 0.95)');
    glow.addColorStop(0.42, 'rgba(255, 240, 184, 0.35)');
    glow.addColorStop(1, 'rgba(255, 240, 184, 0)');
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, 64, 64);

    ctx.fillStyle = '#fffef4';
    ctx.strokeStyle = 'rgba(30, 29, 32, 0.55)';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(32, 6);
    ctx.quadraticCurveTo(35, 29, 58, 32);
    ctx.quadraticCurveTo(35, 35, 32, 58);
    ctx.quadraticCurveTo(29, 35, 6, 32);
    ctx.quadraticCurveTo(29, 29, 32, 6);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  cachedSketchStarTex = tex;
  return tex;
}
