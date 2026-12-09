import type { CircadianClockMode, TimeOfDay } from '../types.ts';

export type CircadianPhase =
  | 'midnight'
  | 'dawn'
  | 'morning'
  | 'noon'
  | 'afternoon'
  | 'dusk'
  | 'night';

export interface CircadianVisuals {
  hour: number; // 0..24
  formattedTime: string; // HH:MM
  phase: CircadianPhase;
  ambientLightLevel: number; // 0 (deep night) .. 1 (bright noon)
  isNight: boolean;
  isDusk: boolean;
  skyColor: string;
  paperTint: string;
  undersideTint: string;
  fogColor: string;
  fogNear: number;
  fogFar: number;
  sunColor: string;
  sunIntensity: number;
  sunPos: [number, number, number];
  sunOpacity: number;
  moonPos: [number, number, number];
  moonOpacity: number;
  hemiSky: string;
  hemiGround: string;
  hemiIntensity: number;
  rimColor: string;
  rimIntensity: number;
  starOpacity: number;
  lanternAutoGlow: number; // 0..1 automatic night streetlamp warmth
  cloudTint: string;
  cloudOpacity: number;
}

/** 1 full 24-hour day = 12 real minutes (720 seconds) in cozy accelerated mode */
export const ACCELERATED_DAY_SECONDS = 720;

interface RGB {
  r: number;
  g: number;
  b: number;
}

interface Keyframe {
  hour: number;
  sky: RGB;
  paper: RGB;
  underside: RGB;
  fog: RGB;
  fogNear: number;
  fogFar: number;
  sunColor: RGB;
  sunIntensity: number;
  hemiSky: RGB;
  hemiGround: RGB;
  hemiIntensity: number;
  rimColor: RGB;
  rimIntensity: number;
  ambientLight: number;
  starOpacity: number;
  lanternGlow: number;
  cloudTint: RGB;
  cloudOpacity: number;
}

function hexToRgb(hex: string): RGB {
  const clean = hex.replace('#', '');
  const n = parseInt(clean, 16);
  return {
    r: (n >> 16) & 255,
    g: (n >> 8) & 255,
    b: n & 255,
  };
}

function rgbToHex(c: RGB): string {
  const r = Math.max(0, Math.min(255, Math.round(c.r)));
  const g = Math.max(0, Math.min(255, Math.round(c.g)));
  const b = Math.max(0, Math.min(255, Math.round(c.b)));
  return `#${((1 << 24) + (r << 16) + (g << 8) + b).toString(16).slice(1)}`;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpRgb(a: RGB, b: RGB, t: number): RGB {
  return {
    r: lerp(a.r, b.r, t),
    g: lerp(a.g, b.g, t),
    b: lerp(a.b, b.b, t),
  };
}

/**
 * Carefully tuned monochrome sketchbook paper keyframes across 0..24h:
 * - Midnight/Night: hushed ink indigo (#1a1c2b)
 * - Dawn (5:30): pale cool mist (#cfd5e0)
 * - Morning (8:30): soft misty off-white paper (#e7e9ee)
 * - Noon/Afternoon (12:30–15:30): stark crisp white sketchbook paper (#f8f7f3)
 * - Dusk (18:15): warm amber-parchment twilight (#e8d5c2 -> #3c3a50)
 * - Evening (20:30): deep twilight indigo (#25273a)
 */
const KEYFRAMES: readonly Keyframe[] = [
  {
    hour: 0.0,
    sky: hexToRgb('#181a28'),
    paper: hexToRgb('#595d75'),
    underside: hexToRgb('#2d2f42'),
    fog: hexToRgb('#1f2133'),
    fogNear: 17,
    fogFar: 46,
    sunColor: hexToRgb('#a4b2d8'),
    sunIntensity: 0.72,
    hemiSky: hexToRgb('#6e789e'),
    hemiGround: hexToRgb('#212333'),
    hemiIntensity: 0.72,
    rimColor: hexToRgb('#9aa6ce'),
    rimIntensity: 0.58,
    ambientLight: 0.14,
    starOpacity: 0.95,
    lanternGlow: 1.0,
    cloudTint: hexToRgb('#666b88'),
    cloudOpacity: 0.45,
  },
  {
    hour: 5.0,
    sky: hexToRgb('#26293d'),
    paper: hexToRgb('#74788f'),
    underside: hexToRgb('#3e4157'),
    fog: hexToRgb('#2d3147'),
    fogNear: 18,
    fogFar: 48,
    sunColor: hexToRgb('#c8c9db'),
    sunIntensity: 0.85,
    hemiSky: hexToRgb('#929ab8'),
    hemiGround: hexToRgb('#383b4f'),
    hemiIntensity: 0.82,
    rimColor: hexToRgb('#bac0d8'),
    rimIntensity: 0.52,
    ambientLight: 0.28,
    starOpacity: 0.6,
    lanternGlow: 0.85,
    cloudTint: hexToRgb('#8a90ac'),
    cloudOpacity: 0.58,
  },
  {
    hour: 6.8,
    sky: hexToRgb('#d7dce5'),
    paper: hexToRgb('#e5e7ec'),
    underside: hexToRgb('#c4c8d1'),
    fog: hexToRgb('#dce0e8'),
    fogNear: 18,
    fogFar: 48,
    sunColor: hexToRgb('#f7efe6'),
    sunIntensity: 1.18,
    hemiSky: hexToRgb('#eef1f7'),
    hemiGround: hexToRgb('#c0c4cd'),
    hemiIntensity: 1.1,
    rimColor: hexToRgb('#dde1ec'),
    rimIntensity: 0.44,
    ambientLight: 0.68,
    starOpacity: 0.0,
    lanternGlow: 0.25,
    cloudTint: hexToRgb('#f4f5f8'),
    cloudOpacity: 0.86,
  },
  {
    hour: 9.5,
    sky: hexToRgb('#eceee9'),
    paper: hexToRgb('#f3f3ef'),
    underside: hexToRgb('#d9d9d2'),
    fog: hexToRgb('#eeefe9'),
    fogNear: 21,
    fogFar: 55,
    sunColor: hexToRgb('#fffdf8'),
    sunIntensity: 1.42,
    hemiSky: hexToRgb('#fafaf8'),
    hemiGround: hexToRgb('#d1d0c9'),
    hemiIntensity: 1.22,
    rimColor: hexToRgb('#e8e7e0'),
    rimIntensity: 0.45,
    ambientLight: 0.88,
    starOpacity: 0.0,
    lanternGlow: 0.0,
    cloudTint: hexToRgb('#ffffff'),
    cloudOpacity: 0.92,
  },
  {
    hour: 13.0,
    sky: hexToRgb('#f8f7f3'),
    paper: hexToRgb('#f9f8f4'),
    underside: hexToRgb('#e4e3dc'),
    fog: hexToRgb('#f6f5f0'),
    fogNear: 24,
    fogFar: 62,
    sunColor: hexToRgb('#ffffff'),
    sunIntensity: 1.56,
    hemiSky: hexToRgb('#ffffff'),
    hemiGround: hexToRgb('#d8d5cd'),
    hemiIntensity: 1.28,
    rimColor: hexToRgb('#e8e6df'),
    rimIntensity: 0.45,
    ambientLight: 1.0,
    starOpacity: 0.0,
    lanternGlow: 0.0,
    cloudTint: hexToRgb('#ffffff'),
    cloudOpacity: 0.94,
  },
  {
    hour: 16.5,
    sky: hexToRgb('#f2ece2'),
    paper: hexToRgb('#f4eee4'),
    underside: hexToRgb('#dcd3c5'),
    fog: hexToRgb('#efe8dd'),
    fogNear: 22,
    fogFar: 56,
    sunColor: hexToRgb('#ffecd2'),
    sunIntensity: 1.4,
    hemiSky: hexToRgb('#fbf3e7'),
    hemiGround: hexToRgb('#cfc4b6'),
    hemiIntensity: 1.18,
    rimColor: hexToRgb('#f2dec4'),
    rimIntensity: 0.5,
    ambientLight: 0.84,
    starOpacity: 0.0,
    lanternGlow: 0.15,
    cloudTint: hexToRgb('#faf2e8'),
    cloudOpacity: 0.9,
  },
  {
    hour: 18.4,
    sky: hexToRgb('#d9c2b2'),
    paper: hexToRgb('#dfd0c3'),
    underside: hexToRgb('#b6a399'),
    fog: hexToRgb('#d4bfb2'),
    fogNear: 19,
    fogFar: 50,
    sunColor: hexToRgb('#f5c99d'),
    sunIntensity: 1.14,
    hemiSky: hexToRgb('#ebd4c2'),
    hemiGround: hexToRgb('#9d8c85'),
    hemiIntensity: 1.0,
    rimColor: hexToRgb('#f0cab0'),
    rimIntensity: 0.56,
    ambientLight: 0.54,
    starOpacity: 0.18,
    lanternGlow: 0.72,
    cloudTint: hexToRgb('#ead7cb'),
    cloudOpacity: 0.8,
  },
  {
    hour: 20.2,
    sky: hexToRgb('#2a2c3e'),
    paper: hexToRgb('#7d8199'),
    underside: hexToRgb('#40435a'),
    fog: hexToRgb('#2a2c3e'),
    fogNear: 18,
    fogFar: 48,
    sunColor: hexToRgb('#b9c2de'),
    sunIntensity: 0.9,
    hemiSky: hexToRgb('#8c94b8'),
    hemiGround: hexToRgb('#292938'),
    hemiIntensity: 0.84,
    rimColor: hexToRgb('#b6bee0'),
    rimIntensity: 0.56,
    ambientLight: 0.24,
    starOpacity: 0.88,
    lanternGlow: 0.96,
    cloudTint: hexToRgb('#7b7f9c'),
    cloudOpacity: 0.55,
  },
  {
    hour: 24.0,
    sky: hexToRgb('#181a28'),
    paper: hexToRgb('#595d75'),
    underside: hexToRgb('#2d2f42'),
    fog: hexToRgb('#1f2133'),
    fogNear: 17,
    fogFar: 46,
    sunColor: hexToRgb('#a4b2d8'),
    sunIntensity: 0.72,
    hemiSky: hexToRgb('#6e789e'),
    hemiGround: hexToRgb('#212333'),
    hemiIntensity: 0.72,
    rimColor: hexToRgb('#9aa6ce'),
    rimIntensity: 0.58,
    ambientLight: 0.14,
    starOpacity: 0.95,
    lanternGlow: 1.0,
    cloudTint: hexToRgb('#666b88'),
    cloudOpacity: 0.45,
  },
];

export function normalizeHour(hour: number): number {
  if (!Number.isFinite(hour)) return 13.0;
  const mod = hour % 24;
  return mod < 0 ? mod + 24 : mod;
}

export function formatClockHour(hour: number): string {
  const h = normalizeHour(hour);
  const wholeH = Math.floor(h) % 24;
  const mins = Math.floor((h - Math.floor(h)) * 60);
  return `${String(wholeH).padStart(2, '0')}:${String(mins).padStart(2, '0')}`;
}

export function getCircadianPhase(hour: number): CircadianPhase {
  const h = normalizeHour(hour);
  if (h < 5.0 || h >= 22.5) return 'midnight';
  if (h < 7.2) return 'dawn';
  if (h < 11.2) return 'morning';
  if (h < 14.5) return 'noon';
  if (h < 17.4) return 'afternoon';
  if (h < 19.8) return 'dusk';
  return 'night';
}

export function timeOfDayPresetToHour(preset: TimeOfDay): number {
  if (preset === 'morning') return 8.2;
  if (preset === 'twilight') return 20.4;
  return 13.5;
}

export function hourToTimeOfDayPreset(hour: number): TimeOfDay {
  const h = normalizeHour(hour);
  if (h >= 19.2 || h < 5.6) return 'twilight';
  if (h >= 5.6 && h < 10.6) return 'morning';
  return 'golden';
}

export function computeCircadianHour(
  mode: CircadianClockMode,
  manualHour: number,
  elapsedSeconds: number,
  nowDate?: Date,
): number {
  if (mode === 'manual') {
    return normalizeHour(manualHour);
  }
  if (mode === 'realtime') {
    const d = nowDate ?? new Date();
    return normalizeHour(d.getHours() + d.getMinutes() / 60 + d.getSeconds() / 3600);
  }
  // Cozy accelerated cycle: 1 full 24h day every 12 real minutes
  const deltaHours = (elapsedSeconds / ACCELERATED_DAY_SECONDS) * 24;
  return normalizeHour(manualHour + deltaHours);
}

/**
 * Samples continuous 24-hour sky, paper tint, fog, lighting, and sun/moon arc positions.
 */
export function sampleCircadianVisuals(rawHour: number): CircadianVisuals {
  const hour = normalizeHour(rawHour);

  let a = KEYFRAMES[0];
  let b = KEYFRAMES[KEYFRAMES.length - 1];
  for (let i = 0; i < KEYFRAMES.length - 1; i++) {
    if (hour >= KEYFRAMES[i].hour && hour <= KEYFRAMES[i + 1].hour) {
      a = KEYFRAMES[i];
      b = KEYFRAMES[i + 1];
      break;
    }
  }

  const span = Math.max(0.0001, b.hour - a.hour);
  const rawT = Math.max(0, Math.min(1, (hour - a.hour) / span));
  // Smoothstep for gentle natural lighting transitions
  const t = rawT * rawT * (3 - 2 * rawT);

  // Sun travels from east (-6.2) at 6:00 -> zenith (0, 3.8) at 12:30 -> west (+6.2) at 19:00
  const sunPhase = (hour - 6.0) / 13.0; // 0..1 during daytime
  const clampedSun = Math.max(-0.2, Math.min(1.2, sunPhase));
  const sunArcAngle = clampedSun * Math.PI;
  const sunX = -Math.cos(sunArcAngle) * 5.8;
  const sunY = 0.8 + Math.sin(sunArcAngle) * 3.1;
  const sunOpacity =
    hour >= 5.5 && hour <= 19.3
      ? Math.max(0, Math.min(1, Math.sin(((hour - 5.5) / 13.8) * Math.PI) * 1.35))
      : 0;

  // Crescent moon arcs gently across night sky (19:00 -> 6:00)
  const nightHour = hour >= 18.5 ? hour - 18.5 : hour + 5.5;
  const moonPhase = Math.max(0, Math.min(1, nightHour / 12.0));
  const moonArcAngle = moonPhase * Math.PI;
  const moonX = -Math.cos(moonArcAngle) * 5.2;
  const moonY = 1.2 + Math.sin(moonArcAngle) * 2.75;
  const moonOpacity =
    hour >= 18.8 || hour <= 6.2
      ? Math.max(0, Math.min(0.95, Math.sin(moonPhase * Math.PI) * 1.4))
      : 0;

  const phase = getCircadianPhase(hour);
  const ambientLightLevel = Number(lerp(a.ambientLight, b.ambientLight, t).toFixed(3));

  return {
    hour,
    formattedTime: formatClockHour(hour),
    phase,
    ambientLightLevel,
    isNight: hour >= 19.8 || hour < 5.6,
    isDusk: hour >= 17.4 && hour < 19.8,
    skyColor: rgbToHex(lerpRgb(a.sky, b.sky, t)),
    paperTint: rgbToHex(lerpRgb(a.paper, b.paper, t)),
    undersideTint: rgbToHex(lerpRgb(a.underside, b.underside, t)),
    fogColor: rgbToHex(lerpRgb(a.fog, b.fog, t)),
    fogNear: lerp(a.fogNear, b.fogNear, t),
    fogFar: lerp(a.fogFar, b.fogFar, t),
    sunColor: rgbToHex(lerpRgb(a.sunColor, b.sunColor, t)),
    sunIntensity: lerp(a.sunIntensity, b.sunIntensity, t),
    sunPos: [sunX, Math.max(0.6, sunY), -7.4],
    sunOpacity,
    moonPos: [moonX, Math.max(1.0, moonY), -7.6],
    moonOpacity,
    hemiSky: rgbToHex(lerpRgb(a.hemiSky, b.hemiSky, t)),
    hemiGround: rgbToHex(lerpRgb(a.hemiGround, b.hemiGround, t)),
    hemiIntensity: lerp(a.hemiIntensity, b.hemiIntensity, t),
    rimColor: rgbToHex(lerpRgb(a.rimColor, b.rimColor, t)),
    rimIntensity: lerp(a.rimIntensity, b.rimIntensity, t),
    starOpacity: lerp(a.starOpacity, b.starOpacity, t),
    lanternAutoGlow: lerp(a.lanternGlow, b.lanternGlow, t),
    cloudTint: rgbToHex(lerpRgb(a.cloudTint, b.cloudTint, t)),
    cloudOpacity: lerp(a.cloudOpacity, b.cloudOpacity, t),
  };
}
