import * as THREE from 'three';

export interface DistantSkyArcState {
  skyRadius: number;
  sunPos: [number, number, number];
  sunLightDir: [number, number, number];
  sunScale: number;
  sunGlowScale: number;
  sunOpacity: number;
  moonPos: [number, number, number];
  moonLightDir: [number, number, number];
  moonScale: number;
  moonOpacity: number;
}

const MIN_SKY_ARC_RADIUS = 90.0;
const MAX_SKY_ARC_RADIUS = 180.0;
const SKY_RADIUS_MULTIPLIER = 3.0;

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function normalizeHour(hour: number): number {
  if (!Number.isFinite(hour)) return 13.0;
  const mod = hour % 24;
  return mod < 0 ? mod + 24 : mod;
}

/**
 * Computes the far sky-dome radius so the visual Sun and Moon ALWAYS sit
 * well beyond the clearing rim, perimeter fence, clouds, and horizon trees.
 */
export function computeSkyArcRadius(clearingRadius: number): number {
  const safeR = Number.isFinite(clearingRadius) ? clamp(clearingRadius, 6.0, 60.0) : 30.0;
  return clamp(safeR * SKY_RADIUS_MULTIPLIER, MIN_SKY_ARC_RADIUS, MAX_SKY_ARC_RADIUS);
}

/**
 * Pure deterministic sky-arc solver placing Sun and Moon on a distant horizon dome
 * (`>= 90m`, scaled by `clearingRadius * 3.0`) with proportional apparent angular size
 * and normalized directional light vectors.
 */
export function computeDistantSkyArcPosition(
  rawHour: number,
  clearingRadius: number,
  manualSunHeight: number | null = null,
): DistantSkyArcState {
  const hour = normalizeHour(rawHour);
  const skyRadius = computeSkyArcRadius(clearingRadius);

  // Sun arc across daytime (5:30 -> 19:30) or manual sun height override (0..1)
  let sunAzimuth: number;
  let sunElevation: number;
  let sunOpacity: number;

  if (manualSunHeight !== null && Number.isFinite(manualSunHeight)) {
    const h = clamp(manualSunHeight, 0, 1);
    sunAzimuth = -0.32 + h * 0.62; // East-left to slightly right of center
    sunElevation = 0.055 + h * 0.085; // ~3.2 deg golden horizon -> ~8.0 deg upper watercolor sky
    sunOpacity = 0.98;
  } else {
    const sunPhase = clamp((hour - 6.0) / 13.0, -0.15, 1.15);
    const arcT = clamp(sunPhase, 0, 1);
    sunAzimuth = -0.34 + arcT * 0.82; // East-left dawn -> open sky valley right of tree at midday -> West dusk
    sunElevation = 0.058 + Math.sin(arcT * Math.PI) * 0.046; // ~3.3 deg horizon -> ~6.0 deg upper sky valley
    sunOpacity =
      hour >= 5.5 && hour <= 19.3
        ? clamp(Math.sin(((hour - 5.5) / 13.8) * Math.PI) * 1.35, 0, 1)
        : 0;
  }

  const sunCosEl = Math.cos(sunElevation);
  const sunDirX = Math.sin(sunAzimuth) * sunCosEl;
  const sunDirY = Math.sin(sunElevation);
  const sunDirZ = -Math.cos(sunAzimuth) * sunCosEl;

  const sunPos: [number, number, number] = [
    sunDirX * skyRadius,
    sunDirY * skyRadius,
    sunDirZ * skyRadius,
  ];

  // Moon arc across night sky (18:30 -> 6:30)
  const nightHour = hour >= 18.5 ? hour - 18.5 : hour + 5.5;
  const moonPhase = clamp(nightHour / 12.0, 0, 1);
  const moonAzimuth = -0.30 + moonPhase * 0.76;
  const moonElevation = 0.062 + Math.sin(moonPhase * Math.PI) * 0.048;
  const moonOpacity =
    manualSunHeight !== null
      ? 0
      : hour >= 18.8 || hour <= 6.2
        ? clamp(Math.sin(moonPhase * Math.PI) * 1.4, 0, 0.95)
        : 0;

  const moonCosEl = Math.cos(moonElevation);
  const moonDirX = Math.sin(moonAzimuth) * moonCosEl;
  const moonDirY = Math.sin(moonElevation);
  const moonDirZ = -Math.cos(moonAzimuth) * moonCosEl;

  const moonPos: [number, number, number] = [
    moonDirX * skyRadius,
    moonDirY * skyRadius,
    moonDirZ * skyRadius,
  ];

  // Apparent angular scale stays natural and illustrated from inside the clearing
  const sunScale = skyRadius * 0.108;
  const sunGlowScale = sunScale * 2.85;
  const moonScale = skyRadius * 0.092;

  return {
    skyRadius,
    sunPos,
    sunLightDir: [sunDirX, Math.max(0.28, sunDirY), sunDirZ],
    sunScale,
    sunGlowScale,
    sunOpacity,
    moonPos,
    moonLightDir: [moonDirX, Math.max(0.28, moonDirY), moonDirZ],
    moonScale,
    moonOpacity,
  };
}

let cachedSunGlowTex: THREE.CanvasTexture | null = null;

/**
 * Generates a soft warm radial watercolor sun halo texture (cached singleton).
 */
export function getSunGlowHaloTexture(): THREE.CanvasTexture {
  if (cachedSunGlowTex) return cachedSunGlowTex;
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const cx = size / 2;
    const cy = size / 2;
    const grad = ctx.createRadialGradient(cx, cy, size * 0.04, cx, cy, size * 0.49);
    grad.addColorStop(0.0, 'rgba(255, 246, 218, 0.72)');
    grad.addColorStop(0.32, 'rgba(255, 234, 188, 0.34)');
    grad.addColorStop(0.68, 'rgba(255, 224, 168, 0.10)');
    grad.addColorStop(1.0, 'rgba(255, 224, 168, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  cachedSunGlowTex = tex;
  return tex;
}
