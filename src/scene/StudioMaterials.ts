import * as THREE from 'three';
import type { TimeOfDay } from '../types';

let cachedSoftwareGl: boolean | null = null;

/**
 * Detects CPU/software WebGL (SwiftShader, llvmpipe, WARP) from the GPU renderer string.
 * Used strictly for rendering cost & frame pacing (never changes scene objects or layout).
 */
export function isSoftwareWebGL(): boolean {
  if (cachedSoftwareGl !== null) return cachedSoftwareGl;
  if (typeof document === 'undefined') {
    cachedSoftwareGl = false;
    return false;
  }
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) {
      cachedSoftwareGl = true;
      return true;
    }
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) || '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    cachedSoftwareGl = /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
    return cachedSoftwareGl;
  } catch {
    cachedSoftwareGl = false;
    return false;
  }
}

export const ESPRESSO_INK = '#222026';
export const TERRACOTTA_ACCENT = '#2b3268';
export const SAGE_ACCENT = '#653257';
export const PARCHMENT_BG = '#f8f7f3';

export interface AtmospherePreset {
  id: TimeOfDay;
  label: string;
  skyTop: string;
  skyMid: string;
  skyHorizon: string;
  fogColor: string;
  fogNear: number;
  fogFar: number;
  sunColor: string;
  sunIntensity: number;
  sunPos: [number, number, number];
  hemiSky: string;
  hemiGround: string;
  hemiIntensity: number;
  rimColor: string;
  rimIntensity: number;
  lanternIntensity: number;
  lanternEmissive: number;
  starOpacity: number;
  petalColor: string;
  fireflyVisible: boolean;
}

/**
 * Quiet, melancholic paper-and-ink atmospheres:
 * - golden (default): "Paper" — stark chalk-white sketchbook void with soft overcast daylight
 * - morning: "Mist" — cool pale foggy gray afternoon
 * - twilight: "Dusk" — hushed indigo twilight with faint stars
 */
export const ATMOSPHERE_PRESETS: Record<TimeOfDay, AtmospherePreset> = {
  golden: {
    id: 'golden',
    label: 'Paper',
    skyTop: '#f8f7f3',
    skyMid: '#f6f5f0',
    skyHorizon: '#f2f0ea',
    fogColor: '#f6f5f0',
    fogNear: 24,
    fogFar: 62,
    sunColor: '#ffffff',
    sunIntensity: 1.55,
    sunPos: [6, 12, 8],
    hemiSky: '#ffffff',
    hemiGround: '#d8d5cd',
    hemiIntensity: 1.28,
    rimColor: '#e8e6df',
    rimIntensity: 0.45,
    lanternIntensity: 0.25,
    lanternEmissive: 0.35,
    starOpacity: 0.0,
    petalColor: '#b9b7bf',
    fireflyVisible: false,
  },
  morning: {
    id: 'morning',
    label: 'Mist',
    skyTop: '#dfe2e7',
    skyMid: '#e8eaee',
    skyHorizon: '#eeeff2',
    fogColor: '#e7e9ed',
    fogNear: 18,
    fogFar: 46,
    sunColor: '#f2f4f8',
    sunIntensity: 1.2,
    sunPos: [4, 11, 7],
    hemiSky: '#eef0f5',
    hemiGround: '#bfc2ca',
    hemiIntensity: 1.15,
    rimColor: '#d0d5e0',
    rimIntensity: 0.4,
    lanternIntensity: 0.45,
    lanternEmissive: 0.6,
    starOpacity: 0.0,
    petalColor: '#989ca8',
    fireflyVisible: false,
  },
  twilight: {
    id: 'twilight',
    label: 'Dusk',
    skyTop: '#1d1e2b',
    skyMid: '#2a2c3e',
    skyHorizon: '#3c3e54',
    fogColor: '#2a2c3e',
    fogNear: 18,
    fogFar: 48,
    sunColor: '#b9c2de',
    sunIntensity: 0.95,
    sunPos: [-6, 11, 6],
    hemiSky: '#8c94b8',
    hemiGround: '#292938',
    hemiIntensity: 0.85,
    rimColor: '#b6bee0',
    rimIntensity: 0.55,
    lanternIntensity: 2.2,
    lanternEmissive: 1.8,
    starOpacity: 0.9,
    petalColor: '#a6adc9',
    fireflyVisible: true,
  },
};

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface TexturePair {
  map: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
}

let cachedGroundPair: TexturePair | null = null;
let cachedWoodPair: TexturePair | null = null;
let cachedStonePair: TexturePair | null = null;
let cachedRugPair: TexturePair | null = null;
let cachedPaperTex: THREE.CanvasTexture | null = null;
let cachedShadowTex: THREE.CanvasTexture | null = null;
let cachedSteamTex: THREE.CanvasTexture | null = null;
let cachedHeartTex: THREE.CanvasTexture | null = null;
let cachedPetalTex: THREE.CanvasTexture | null = null;
let cachedMusicNoteTex: THREE.CanvasTexture | null = null;
let cachedBubbleTex: THREE.CanvasTexture | null = null;
let cachedMoodSparkTex: THREE.CanvasTexture | null = null;
let cachedMoodSleepZTex: THREE.CanvasTexture | null = null;
let cachedMoodExclaimTex: THREE.CanvasTexture | null = null;
let cachedSketchSunTex: THREE.CanvasTexture | null = null;
let cachedSketchCloudTex: THREE.CanvasTexture | null = null;
let cachedHalftoneTex: THREE.CanvasTexture | null = null;
let cachedSketchSunBoil: THREE.CanvasTexture[] | null = null;
let cachedStormCloudBoil: THREE.CanvasTexture[] | null = null;
let cachedCharmHeartBoil: THREE.CanvasTexture[] | null = null;
let cachedInkOutlineMat: THREE.MeshBasicMaterial | null = null;
let cachedToonGradient: THREE.DataTexture | null = null;

/** Shared crisp warm charcoal-graphite (#2B2936) inverted-hull outline material */
export function getInkOutlineMaterial(): THREE.MeshBasicMaterial {
  if (cachedInkOutlineMat) return cachedInkOutlineMat;
  cachedInkOutlineMat = new THREE.MeshBasicMaterial({
    color: '#2B2936',
    side: THREE.BackSide,
    toneMapped: false,
  });
  return cachedInkOutlineMat;
}

/** 2-step soft cel-shading gradient map for illustrated paper-world shading */
export function getToonGradientMap(): THREE.DataTexture {
  if (cachedToonGradient) return cachedToonGradient;
  const data = new Uint8Array([212, 255]);
  const tex = new THREE.DataTexture(data, 2, 1, THREE.RedFormat);
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.needsUpdate = true;
  cachedToonGradient = tex;
  return tex;
}

export interface ComicCelMaterialOptions {
  color: string;
  shadowStrength?: number;
  shadowTint?: string;
  side?: THREE.Side;
}

/**
 * Clean 2-band graphic flat cel-shaded material for Mi's paper-ink comic look:
 * - Zero muddy grey PBR/ACES darkening; exact vibrant flat colors with a crisp 2-band cel step
 * - High ambient brightness floor so Mi stays bright & readable even at twilight/night
 * - Gentle circadian twilight tinting via uAmbientMix / uAmbientTint
 */
export function createComicCelMaterial(
  options: ComicCelMaterialOptions,
): THREE.ShaderMaterial {
  const {
    color,
    shadowStrength = 0.11,
    shadowTint = '#746c98',
    side = THREE.FrontSide,
  } = options;

  return new THREE.ShaderMaterial({
    side,
    toneMapped: false,
    uniforms: {
      uBaseColor: { value: new THREE.Color(color) },
      uShadowTint: { value: new THREE.Color(shadowTint) },
      uShadowStrength: { value: shadowStrength },
      uLightDir: { value: new THREE.Vector3(0.42, 0.72, 0.56).normalize() },
      uAmbientTint: { value: new THREE.Color('#c8d0ec') },
      uAmbientMix: { value: 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldNormal;
      void main() {
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uBaseColor;
      uniform vec3 uShadowTint;
      uniform float uShadowStrength;
      uniform vec3 uLightDir;
      uniform vec3 uAmbientTint;
      uniform float uAmbientMix;
      varying vec3 vWorldNormal;

      void main() {
        vec3 n = normalize(vWorldNormal);
        float ndl = dot(n, normalize(uLightDir));
        // Crisp 2-band comic cel step with subtle anti-aliased edge
        float litBand = smoothstep(0.06, 0.14, ndl);
        vec3 shaded = mix(uBaseColor * (1.0 - uShadowStrength), uBaseColor * uShadowTint, uShadowStrength * 0.65);
        vec3 col = mix(shaded, uBaseColor, litBand);
        // Gentle twilight tinting while preserving a crisp, never-muddy brightness floor
        col = mix(col, col * uAmbientTint, uAmbientMix);
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `,
  });
}

/** Smoothly tints Mi's comic cel materials for dusk/night without ever turning her grey */
export function updateComicCelCircadian(
  mat: THREE.ShaderMaterial,
  ambientLight: number,
  lightDir?: THREE.Vector3,
): void {
  const duskFactor = Math.max(0, Math.min(1, (0.76 - ambientLight) / 0.58));
  mat.uniforms.uAmbientMix.value = duskFactor * 0.22;
  if (lightDir) {
    (mat.uniforms.uLightDir.value as THREE.Vector3).copy(lightDir).normalize();
  }
}

/**
 * Stark matte off-white paper island floor with subtle paper grain and a crisp circular ink horizon line.
 */
export function getMeadowCourtyardTextures(): TexturePair {
  if (cachedGroundPair) return cachedGroundPair;

  const size = 1024;
  const colorCanvas = document.createElement('canvas');
  colorCanvas.width = size;
  colorCanvas.height = size;
  const ctx = colorCanvas.getContext('2d')!;

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = size;
  bumpCanvas.height = size;
  const bctx = bumpCanvas.getContext('2d')!;

  const rand = mulberry32(4201);

  // Clean warm chalk-paper seamless tile base (rim edge is drawn by the outer ink ring)
  ctx.fillStyle = '#f8f7f3';
  ctx.fillRect(0, 0, size, size);

  bctx.fillStyle = '#808080';
  bctx.fillRect(0, 0, size, size);

  // Subtle tileable paper fiber grain & tiny watercolor flecks
  for (let i = 0; i < 2400; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 1 + rand() * 2.4;
    ctx.fillStyle =
      rand() > 0.48
        ? 'rgba(130, 126, 120, 0.05)'
        : 'rgba(255, 255, 252, 0.1)';
    ctx.fillRect(x, y, r, r);

    const bShade = rand() > 0.5 ? '#878787' : '#797979';
    bctx.fillStyle = bShade;
    bctx.fillRect(x, y, r, r);
  }

  // Faint diagonal sketchbook tooth strokes
  ctx.strokeStyle = 'rgba(138, 134, 126, 0.032)';
  ctx.lineWidth = 1;
  for (let i = 0; i < 160; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const len = 14 + rand() * 34;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + len, y + len * 0.18);
    ctx.stroke();
  }

  const map = new THREE.CanvasTexture(colorCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(2.36, 2.36);
  map.anisotropy = 4;
  map.needsUpdate = true;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.colorSpace = THREE.NoColorSpace;
  bumpMap.wrapS = THREE.RepeatWrapping;
  bumpMap.wrapT = THREE.RepeatWrapping;
  bumpMap.repeat.set(2.36, 2.36);
  bumpMap.needsUpdate = true;

  cachedGroundPair = { map, bumpMap };
  return cachedGroundPair;
}

/**
 * Subtle pale monochrome halftone/sketchy wood texture for bench, easel, and monochrome props.
 */
export function getCedarWoodTextures(): TexturePair {
  if (cachedWoodPair) return cachedWoodPair;

  const size = 512;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;

  const b = document.createElement('canvas');
  b.width = size;
  b.height = size;
  const bctx = b.getContext('2d')!;

  const rand = mulberry32(9001);

  ctx.fillStyle = '#eceae4';
  ctx.fillRect(0, 0, size, size);
  bctx.fillStyle = '#808080';
  bctx.fillRect(0, 0, size, size);

  // Faint fine pencil hatch lines & subtle halftone grain
  for (let y = 0; y < size; y += 7) {
    ctx.strokeStyle = `rgba(36, 35, 41, ${0.04 + rand() * 0.045})`;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(size, y + (rand() - 0.5) * 3);
    ctx.stroke();
  }

  const map = new THREE.CanvasTexture(c);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.anisotropy = 4;

  const bumpMap = new THREE.CanvasTexture(b);
  bumpMap.colorSpace = THREE.NoColorSpace;
  bumpMap.wrapS = bumpMap.wrapT = THREE.RepeatWrapping;

  cachedWoodPair = { map, bumpMap };
  return cachedWoodPair;
}

/**
 * Subtle comic halftone stipple gray texture for minimalist stones, blocks, and shaded props.
 */
export function getHalftonePaperTexture(): THREE.CanvasTexture {
  if (cachedHalftoneTex) return cachedHalftoneTex;

  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = '#dedcd6';
  ctx.fillRect(0, 0, size, size);

  ctx.fillStyle = 'rgba(36, 35, 41, 0.14)';
  const step = 10;
  for (let y = 0; y < size; y += step) {
    for (let x = 0; x < size; x += step) {
      const ox = (y / step) % 2 === 0 ? 0 : step * 0.5;
      ctx.beginPath();
      ctx.arc(x + ox, y, 1.45, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 2);
  tex.anisotropy = 4;
  cachedHalftoneTex = tex;
  return tex;
}

/**
 * Monochrome pale stone texture (kept for API compatibility with existing imports).
 */
export function getGardenStoneTextures(): TexturePair {
  if (cachedStonePair) return cachedStonePair;
  const map = getHalftonePaperTexture();
  cachedStonePair = { map, bumpMap: map };
  return cachedStonePair;
}

/**
 * Invisible/seamless floor frame texture (no orange rug!) — kept for API compatibility.
 */
export function getWovenRugTextures(): TexturePair {
  if (cachedRugPair) return cachedRugPair;
  const tex = getArchivalPaperTexture();
  cachedRugPair = { map: tex, bumpMap: tex };
  return cachedRugPair;
}

/**
 * Clean stark chalk-white paper texture so floor drawings sit directly on the paper world.
 */
export function getArchivalPaperTexture(): THREE.CanvasTexture {
  if (cachedPaperTex) return cachedPaperTex;

  const size = 512;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const rand = mulberry32(7711);

  ctx.fillStyle = '#f8f7f3';
  ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 1200; i++) {
    const x = rand() * size;
    const y = rand() * size;
    ctx.fillStyle =
      rand() > 0.5 ? 'rgba(90, 88, 96, 0.035)' : 'rgba(255, 255, 255, 0.08)';
    ctx.fillRect(x, y, 1.8, 1.4);
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  cachedPaperTex = tex;
  return tex;
}

/**
 * Renders one frame of the wobbly hand-drawn black-ink sky sun for 6 FPS line boil.
 */
function buildSketchSunBoilFrame(frameIdx: number): THREE.CanvasTexture {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const rand = mulberry32(4100 + frameIdx * 7919);

  ctx.strokeStyle = '#222026';
  ctx.lineWidth = 4.4;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  const cx = 128 + (rand() - 0.5) * 2.2;
  const cy = 128 + (rand() - 0.5) * 2.2;
  const r = 42;
  const phase = frameIdx * 2.09;

  // Slightly hand-wobbled ink circle boiling cleanly frame-to-frame
  ctx.beginPath();
  const steps = 36;
  for (let i = 0; i <= steps; i++) {
    const a = (i / steps) * Math.PI * 2;
    const wobble =
      Math.sin(a * 3 + 0.5 + phase) * 2.3 +
      Math.cos(a * 5 - phase * 0.7) * 1.5;
    const x = cx + Math.cos(a) * (r + wobble);
    const y = cy + Math.sin(a) * (r + wobble);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.stroke();

  // Uneven sketchy dashed ink rays radiating outward with per-frame boil jitter
  const rayCount = 11;
  for (let i = 0; i < rayCount; i++) {
    const a = (i / rayCount) * Math.PI * 2 + 0.18 + (rand() - 0.5) * 0.045;
    const inner = r + 13 + (i % 3) * 4 + (rand() - 0.5) * 2.8;
    const outer = inner + 16 + ((i * 7) % 14) + (rand() - 0.5) * 4.5;
    const bend = (rand() - 0.5) * 0.055;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(a) * inner, cy + Math.sin(a) * inner);
    ctx.lineTo(cx + Math.cos(a + bend) * outer, cy + Math.sin(a + bend) * outer);
    ctx.stroke();

    if (i % 2 === 0) {
      const d1 = outer + 8 + (rand() - 0.5) * 2.4;
      const d2 = d1 + 10 + (rand() - 0.5) * 3.0;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(a) * d1, cy + Math.sin(a) * d1);
      ctx.lineTo(cx + Math.cos(a + bend * 0.6) * d2, cy + Math.sin(a + bend * 0.6) * d2);
      ctx.stroke();
    }
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function getSketchSunBoilFrames(): THREE.CanvasTexture[] {
  if (cachedSketchSunBoil) return cachedSketchSunBoil;
  cachedSketchSunBoil = [0, 1, 2].map((f) => buildSketchSunBoilFrame(f));
  return cachedSketchSunBoil;
}

/**
 * Wobbly hand-drawn black-ink sky sun sprite (iconic motif from Video 1).
 */
export function getSketchSunTexture(): THREE.CanvasTexture {
  if (cachedSketchSunTex) return cachedSketchSunTex;
  cachedSketchSunTex = getSketchSunBoilFrames()[0];
  return cachedSketchSunTex;
}

let cachedSketchMoonTex: THREE.CanvasTexture | null = null;

/**
 * Hand-drawn pale parchment crescent moon with subtle ink contour for the 24-hour night sky.
 */
export function getSketchMoonTexture(): THREE.CanvasTexture {
  if (cachedSketchMoonTex) return cachedSketchMoonTex;

  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;

  ctx.save();
  ctx.translate(128, 128);
  ctx.rotate(-0.28);

  // Soft pale paper crescent silhouette
  ctx.beginPath();
  ctx.arc(0, 0, 56, 0.42 * Math.PI, 1.58 * Math.PI, false);
  ctx.quadraticCurveTo(-18, 0, Math.cos(0.42 * Math.PI) * 56, Math.sin(0.42 * Math.PI) * 56);
  ctx.closePath();

  ctx.fillStyle = '#f3f1e8';
  ctx.fill();
  ctx.strokeStyle = '#d6dcf2';
  ctx.lineWidth = 4.2;
  ctx.lineJoin = 'round';
  ctx.stroke();

  // Tiny hand-drawn stars beside crescent
  const drawStar = (x: number, y: number, r: number) => {
    ctx.strokeStyle = 'rgba(243, 241, 232, 0.85)';
    ctx.lineWidth = 2.6;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(x - r, y);
    ctx.lineTo(x + r, y);
    ctx.moveTo(x, y - r);
    ctx.lineTo(x, y + r);
    ctx.stroke();
  };
  drawStar(48, -36, 7);
  drawStar(64, 18, 5);
  drawStar(28, 48, 4.5);

  ctx.restore();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  cachedSketchMoonTex = tex;
  return tex;
}

/**
 * Hand-drawn white paper sketchbook cloud with wobbly black-ink outline and pale graphite hatch shading.
 */
export function getSketchCloudTexture(): THREE.CanvasTexture {
  if (cachedSketchCloudTex) return cachedSketchCloudTex;

  const w = 256;
  const h = 160;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d')!;

  const drawCloud = (ox: number, oy: number) => {
    ctx.beginPath();
    ctx.moveTo(52 + ox, 118 + oy);
    ctx.bezierCurveTo(22 + ox, 118 + oy, 18 + ox, 82 + oy, 48 + ox, 76 + oy);
    ctx.bezierCurveTo(46 + ox, 44 + oy, 86 + ox, 32 + oy, 112 + ox, 52 + oy);
    ctx.bezierCurveTo(132 + ox, 26 + oy, 182 + ox, 34 + oy, 184 + ox, 70 + oy);
    ctx.bezierCurveTo(216 + ox, 72 + oy, 224 + ox, 116 + oy, 192 + ox, 118 + oy);
    ctx.closePath();
  };

  // Paper-white fill
  drawCloud(0, 0);
  ctx.fillStyle = '#fcfbf8';
  ctx.fill();

  // Subtle hand-sketched pencil hatch along bottom edge
  ctx.save();
  drawCloud(0, 0);
  ctx.clip();
  ctx.strokeStyle = 'rgba(36, 35, 41, 0.14)';
  ctx.lineWidth = 2.1;
  ctx.lineCap = 'round';
  for (let x = 32; x < 218; x += 11) {
    ctx.beginPath();
    ctx.moveTo(x, 102 + (x % 3) * 2);
    ctx.lineTo(x - 8, 120);
    ctx.stroke();
  }
  ctx.restore();

  // Crisp primary hand-drawn ink contour + subtle faint double-sketch line
  ctx.strokeStyle = '#242329';
  ctx.lineWidth = 4.2;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  drawCloud(0, 0);
  ctx.stroke();

  ctx.strokeStyle = 'rgba(36, 35, 41, 0.25)';
  ctx.lineWidth = 1.6;
  drawCloud(1.8, -1.2);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  cachedSketchCloudTex = tex;
  return tex;
}

function buildStormCloudBoilFrame(frameIdx: number): THREE.CanvasTexture {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const rand = mulberry32(8200 + frameIdx * 4211);
  const j = (amp: number) => (rand() - 0.5) * amp;

  ctx.save();
  const drawCloudPath = (ox = 0, oy = 0) => {
    ctx.beginPath();
    ctx.moveTo(58 + ox + j(3.5), 152 + oy + j(3.5));
    ctx.bezierCurveTo(
      26 + ox + j(4), 152 + oy + j(4),
      22 + ox + j(4), 108 + oy + j(4),
      54 + ox + j(3.5), 100 + oy + j(3.5),
    );
    ctx.bezierCurveTo(
      50 + ox + j(4), 66 + oy + j(4),
      94 + ox + j(4), 52 + oy + j(4),
      122 + ox + j(3.5), 72 + oy + j(3.5),
    );
    ctx.bezierCurveTo(
      144 + ox + j(4), 48 + oy + j(4),
      198 + ox + j(4), 60 + oy + j(4),
      196 + ox + j(3.5), 98 + oy + j(3.5),
    );
    ctx.bezierCurveTo(
      226 + ox + j(4), 104 + oy + j(4),
      228 + ox + j(4), 150 + oy + j(4),
      194 + ox + j(3.5), 152 + oy + j(3.5),
    );
    ctx.closePath();
  };

  drawCloudPath(0, 0);
  ctx.fillStyle = '#a4a4ae';
  ctx.fill();

  ctx.save();
  drawCloudPath(0, 0);
  ctx.clip();
  ctx.fillStyle = 'rgba(54, 53, 62, 0.24)';
  ctx.fillRect(20, 118, 220, 44);
  ctx.strokeStyle = 'rgba(34, 32, 38, 0.3)';
  ctx.lineWidth = 2.6;
  ctx.lineCap = 'round';
  for (let i = 0; i < 26; i++) {
    const x = 38 + ((i * 19 + frameIdx * 11) % 178) + j(3);
    const y = 76 + ((i * 29 + frameIdx * 7) % 70) + j(3);
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + 15 + j(4), y - 5 + j(3));
    ctx.stroke();
  }
  ctx.restore();

  drawCloudPath(0, 0);
  ctx.strokeStyle = '#222026';
  ctx.lineWidth = 6.0;
  ctx.lineJoin = 'round';
  ctx.stroke();

  // Subtle loose second hand-inked line for authentic line boil
  drawCloudPath(j(3), j(3));
  ctx.strokeStyle = 'rgba(34, 32, 38, 0.35)';
  ctx.lineWidth = 2.2;
  ctx.stroke();
  ctx.restore();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function getStormCloudBoilFrames(): THREE.CanvasTexture[] {
  if (cachedStormCloudBoil) return cachedStormCloudBoil;
  cachedStormCloudBoil = [0, 1, 2].map((f) => buildStormCloudBoilFrame(f));
  return cachedStormCloudBoil;
}

/**
 * Hand-drawn scribbled gloomy charcoal cloud with stipple shading & black ink outline.
 */
export function getStormCloudTexture(): THREE.CanvasTexture {
  return getStormCloudBoilFrames()[0];
}

/**
 * Soft monochrome pencil-smudge contact shadow texture for grounding every 3D mesh naturally.
 */
export function getSoftContactShadowTexture(): THREE.CanvasTexture {
  if (cachedShadowTex) return cachedShadowTex;

  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;

  const cx = size / 2;
  const grad = ctx.createRadialGradient(cx, cx, 4, cx, cx, cx * 0.94);
  grad.addColorStop(0, 'rgba(36, 35, 41, 0.26)');
  grad.addColorStop(0.5, 'rgba(36, 35, 41, 0.14)');
  grad.addColorStop(0.8, 'rgba(36, 35, 41, 0.04)');
  grad.addColorStop(1, 'rgba(36, 35, 41, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  cachedShadowTex = tex;
  return tex;
}

/**
 * Soft pale graphite steam wisp texture.
 */
export function getWarmSteamTexture(): THREE.CanvasTexture {
  if (cachedSteamTex) return cachedSteamTex;

  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;

  ctx.strokeStyle = 'rgba(72, 70, 82, 0.42)';
  ctx.lineWidth = 5;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(64, 114);
  ctx.bezierCurveTo(42, 86, 86, 62, 58, 32);
  ctx.bezierCurveTo(48, 20, 62, 12, 70, 10);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  cachedSteamTex = tex;
  return tex;
}

function buildCharmHeartBoilFrame(frameIdx: number): THREE.CanvasTexture {
  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const rand = mulberry32(6300 + frameIdx * 3571);
  const j = (amp: number) => (rand() - 0.5) * amp;

  const drawHeart = (ox: number, oy: number) => {
    ctx.beginPath();
    ctx.moveTo(64 + ox + j(2.5), 104 + oy + j(2.5));
    ctx.bezierCurveTo(
      22 + ox + j(3), 74 + oy + j(3),
      18 + ox + j(3), 34 + oy + j(3),
      44 + ox + j(2.5), 26 + oy + j(2.5),
    );
    ctx.bezierCurveTo(
      56 + ox + j(2), 22 + oy + j(2),
      63 + ox + j(1.5), 35 + oy + j(2),
      64 + ox + j(1.5), 43 + oy + j(2),
    );
    ctx.bezierCurveTo(
      66 + ox + j(1.5), 35 + oy + j(2),
      74 + ox + j(2), 22 + oy + j(2),
      86 + ox + j(2.5), 26 + oy + j(2.5),
    );
    ctx.bezierCurveTo(
      110 + ox + j(3), 34 + oy + j(3),
      106 + ox + j(3), 74 + oy + j(3),
      64 + ox + j(2.5), 104 + oy + j(2.5),
    );
    ctx.closePath();
  };

  ctx.save();
  drawHeart(0, 0);
  ctx.clip();
  ctx.fillStyle = '#f086a0';
  ctx.fillRect(14, 16, 100, 96);
  ctx.strokeStyle = '#d95e7e';
  ctx.lineWidth = 4.6;
  ctx.lineCap = 'round';
  for (let i = -30; i < 140; i += 10) {
    const off = (frameIdx - 1) * 2.5;
    ctx.beginPath();
    ctx.moveTo(i + off, 20);
    ctx.lineTo(i - 22 + off + j(3), 110);
    ctx.stroke();
  }
  ctx.restore();

  ctx.strokeStyle = '#c44b6d';
  ctx.lineWidth = 4.5;
  ctx.lineJoin = 'round';
  drawHeart(0, 0);
  ctx.stroke();

  ctx.strokeStyle = 'rgba(34, 32, 38, 0.42)';
  ctx.lineWidth = 2.4;
  drawHeart(1.6 + j(1.8), -1 + j(1.8));
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function getCharmHeartBoilFrames(): THREE.CanvasTexture[] {
  if (cachedCharmHeartBoil) return cachedCharmHeartBoil;
  cachedCharmHeartBoil = [0, 1, 2].map((f) => buildCharmHeartBoilFrame(f));
  return cachedCharmHeartBoil;
}

/**
 * Hand-drawn sketchy crayon-pink heart (with 6 FPS line boil frames).
 */
export function getCharmHeartTexture(): THREE.CanvasTexture {
  if (cachedHeartTex) return cachedHeartTex;
  cachedHeartTex = getCharmHeartBoilFrames()[0];
  return cachedHeartTex;
}

/**
 * Quiet drifting ink-dust / ash-petal mote texture.
 */
export function getBlossomPetalTexture(): THREE.CanvasTexture {
  if (cachedPetalTex) return cachedPetalTex;

  const size = 64;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = 'rgba(120, 118, 130, 0.55)';
  ctx.beginPath();
  ctx.ellipse(32, 32, 10, 16, 0.35, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = 'rgba(36, 35, 41, 0.55)';
  ctx.lineWidth = 2.5;
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  cachedPetalTex = tex;
  return tex;
}

/**
 * Crisp ink-drawn eighth-note sprite texture for the music box.
 */
export function getMusicNoteTexture(): THREE.CanvasTexture {
  if (cachedMusicNoteTex) return cachedMusicNoteTex;

  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;

  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.fillStyle = '#242329';
  ctx.strokeStyle = '#242329';
  ctx.lineWidth = 7;

  ctx.beginPath();
  ctx.ellipse(42, 90, 14, 10, -0.35, 0, Math.PI * 2);
  ctx.fill();

  ctx.beginPath();
  ctx.ellipse(86, 80, 14, 10, -0.35, 0, Math.PI * 2);
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(54, 86);
  ctx.lineTo(54, 32);
  ctx.lineTo(98, 22);
  ctx.lineTo(98, 76);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  cachedMusicNoteTex = tex;
  return tex;
}

/**
 * Quiet translucent ink-ring soap-bubble sprite texture.
 */
export function getSoapBubbleTexture(): THREE.CanvasTexture {
  if (cachedBubbleTex) return cachedBubbleTex;

  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = 'rgba(248, 247, 243, 0.35)';
  ctx.beginPath();
  ctx.arc(64, 64, 48, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = 'rgba(36, 35, 41, 0.55)';
  ctx.lineWidth = 4;
  ctx.stroke();

  ctx.strokeStyle = 'rgba(255, 255, 255, 0.88)';
  ctx.lineWidth = 5;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.arc(64, 64, 34, Math.PI * 1.12, Math.PI * 1.42);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  cachedBubbleTex = tex;
  return tex;
}

/**
 * Minimal hand-drawn ink starburst sparkle.
 */
export function getMoodSparkTexture(): THREE.CanvasTexture {
  if (cachedMoodSparkTex) return cachedMoodSparkTex;

  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;

  ctx.save();
  ctx.translate(64, 64);
  ctx.beginPath();
  ctx.moveTo(0, -40);
  ctx.quadraticCurveTo(5, -5, 40, 0);
  ctx.quadraticCurveTo(5, 5, 0, 40);
  ctx.quadraticCurveTo(-5, 5, -40, 0);
  ctx.quadraticCurveTo(-5, -5, 0, -40);
  ctx.closePath();

  ctx.fillStyle = '#f8f7f3';
  ctx.fill();
  ctx.strokeStyle = '#242329';
  ctx.lineWidth = 5.5;
  ctx.lineJoin = 'round';
  ctx.stroke();
  ctx.restore();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  cachedMoodSparkTex = tex;
  return tex;
}

/**
 * Sketchy hand-lettered sleepy 'z' sprite in dark ink.
 */
export function getMoodSleepZTexture(): THREE.CanvasTexture {
  if (cachedMoodSleepZTex) return cachedMoodSleepZTex;

  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;

  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = '#f8f7f3';
  ctx.lineWidth = 20;
  ctx.beginPath();
  ctx.moveTo(38, 38);
  ctx.lineTo(90, 38);
  ctx.lineTo(38, 92);
  ctx.lineTo(90, 92);
  ctx.stroke();

  ctx.strokeStyle = '#242329';
  ctx.lineWidth = 10;
  ctx.beginPath();
  ctx.moveTo(38, 38);
  ctx.lineTo(90, 38);
  ctx.lineTo(38, 92);
  ctx.lineTo(90, 92);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  cachedMoodSleepZTex = tex;
  return tex;
}

/**
 * Minimalist ink '!' sprite for startled moments.
 */
export function getMoodExclaimTexture(): THREE.CanvasTexture {
  if (cachedMoodExclaimTex) return cachedMoodExclaimTex;

  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;

  ctx.lineCap = 'round';
  ctx.strokeStyle = '#f8f7f3';
  ctx.lineWidth = 22;
  ctx.beginPath();
  ctx.moveTo(64, 28);
  ctx.lineTo(64, 72);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(64, 96, 11, 0, Math.PI * 2);
  ctx.fillStyle = '#f8f7f3';
  ctx.fill();

  ctx.strokeStyle = '#242329';
  ctx.lineWidth = 12;
  ctx.beginPath();
  ctx.moveTo(64, 28);
  ctx.lineTo(64, 72);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(64, 96, 7.5, 0, Math.PI * 2);
  ctx.fillStyle = '#242329';
  ctx.fill();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  cachedMoodExclaimTex = tex;
  return tex;
}
