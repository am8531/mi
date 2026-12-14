export interface SpringState {
  value: number;
  velocity: number;
}

export interface GazeWaypoint {
  /** World-space [x, y, z] point to look at, or null to look straight back at the user/camera */
  target: [number, number, number] | null;
  /** Seconds to hold gaze on this waypoint before darting to the next */
  holdSec: number;
  /** Optional subtle head roll bias (radians) for quizzical or realizing tilts */
  tilt?: number;
}

/**
 * Aperiodic, non-rhythmic organic float/bobble sampler.
 * Combines irrational harmonic ratios (phi, e, sqrt(2), sqrt(3)) with a slow
 * breathing envelope so the character never loops like a predictable metronome.
 */
export function sampleAperiodicWave(t: number, seed = 0): number {
  const s = seed * 3.173;
  const f1 = Math.sin(t * 0.73 + s);
  const f2 = Math.sin(t * 1.181 + s * 1.618) * 0.62;
  const f3 = Math.sin(t * 1.972 + s * 2.718) * 0.34;
  const f4 = Math.cos(t * 0.311 + s * 0.707) * 0.45;
  // Envelope creates occasional calm micro-pauses & sudden gentle shifts
  const envelope = 0.55 + 0.45 * Math.sin(t * 0.23 + s * 0.53);
  return ((f1 + f2 + f3) * envelope + f4) / 2.2;
}

/**
 * Generates an occasional smooth organic "settle / weight shift" pulse —
 * brief natural dips or leans that feel improvised rather than cyclic.
 */
export function sampleMicroShift(t: number, seed = 0): number {
  const w = Math.sin(t * 0.47 + seed * 2.13) * Math.sin(t * 0.89 + seed * 1.41);
  // Threshold softly so most of the time it's calm, then occasionally leans/bobbles
  if (Math.abs(w) < 0.42) return 0;
  const excess = (Math.abs(w) - 0.42) / 0.58;
  return Math.sign(w) * excess * excess;
}

/**
 * Semi-implicit Euler damped harmonic spring step with stability clamping.
 * Produces fluid inertia, subtle overshoot, and natural momentum when bobbling,
 * stopping a walk, or turning her head to inspect objects.
 */
export function stepSpring(
  state: SpringState,
  target: number,
  stiffness: number,
  damping: number,
  dt: number,
): SpringState {
  const safeDt = Math.max(0.0001, Math.min(dt, 0.05));
  const force = (target - state.value) * stiffness;
  const nextVel = (state.velocity + force * safeDt) * Math.exp(-damping * safeDt);
  const nextVal = state.value + nextVel * safeDt;
  return { value: nextVal, velocity: nextVel };
}

/**
 * Builds an expressive back-and-forth scanning gaze sequence across the floor board
 * (e.g., glancing rapidly between X and O marks, realizing she's cornered, then staring up at you).
 */
export function buildFloorScanSequence(
  boardCenterZ = 2.35,
  intense = false,
): GazeWaypoint[] {
  const quick = intense ? 0.38 : 0.62;
  return [
    { target: [-1.15, 0.06, boardCenterZ - 0.85], holdSec: quick, tilt: 0.09 },
    { target: [1.1, 0.06, boardCenterZ + 0.75], holdSec: quick * 0.92, tilt: -0.08 },
    { target: [-0.95, 0.06, boardCenterZ + 0.85], holdSec: quick * 0.88, tilt: 0.11 },
    { target: [0.85, 0.06, boardCenterZ - 0.7], holdSec: quick * 1.05, tilt: -0.06 },
    { target: [0, 0.08, boardCenterZ], holdSec: 0.75, tilt: 0.14 },
    { target: null, holdSec: 1.8, tilt: 0 },
  ];
}

/**
 * Builds a double-take gaze sequence when inspecting a prop:
 * look down at the object -> quick glance up at the user -> back down at object -> settle back.
 */
export function buildPropDoubleTakeSequence(
  pos: [number, number, number],
  mesmerized = false,
): GazeWaypoint[] {
  if (mesmerized) {
    return [
      { target: [pos[0], Math.max(0.35, pos[1]), pos[2]], holdSec: 1.5, tilt: 0.1 },
      { target: [pos[0], Math.max(0.35, pos[1]) + 0.75, pos[2]], holdSec: 1.05, tilt: -0.06 },
      { target: [pos[0], Math.max(0.35, pos[1]) + 0.1, pos[2]], holdSec: 1.6, tilt: 0.08 },
      { target: null, holdSec: 1.2, tilt: 0.05 },
      { target: [pos[0], Math.max(0.35, pos[1]), pos[2]], holdSec: 1.8, tilt: 0.07 },
    ];
  }
  return [
    { target: [pos[0], Math.max(0.25, pos[1]), pos[2]], holdSec: 0.95, tilt: 0.08 },
    { target: null, holdSec: 0.55, tilt: -0.04 },
    { target: [pos[0], Math.max(0.25, pos[1]), pos[2]], holdSec: 1.15, tilt: 0.11 },
    { target: null, holdSec: 1.4, tilt: 0 },
  ];
}

/**
 * Builds an unhurried, curious multi-point glance around the paper void
 * (like counting the objects in the room or drifting from the sun to the ball to the easel).
 */
export function buildWorldSurveySequence(
  propPositions: [number, number, number][],
  seed = 0,
  floorDrawingCentroid?: [number, number, number] | null,
): GazeWaypoint[] {
  const landmarks: [number, number, number][] = [
    [-3.85, 1.45, -2.1], // easel
    [2.45, 0.35, -1.65], // gray ball & blocks
    [3.85, 1.0, 0.35], // mailbox
    [-1.4, 4.1, -6.5], // sketchy ink sun in sky
    [4.55, 0.65, -3.55], // bench
    ...(floorDrawingCentroid ? [floorDrawingCentroid] : []),
    ...propPositions.slice(0, 3).map((p): [number, number, number] => [p[0], 0.35, p[2]]),
  ];

  // Pick 2 or 3 distinct points deterministically from seed
  const pickA = landmarks[Math.abs(Math.floor(seed * 7)) % landmarks.length];
  const pickB = landmarks[Math.abs(Math.floor(seed * 13) + 2) % landmarks.length];
  return [
    { target: pickA, holdSec: 0.95 + (Math.abs(Math.sin(seed * 3.1)) * 1.1), tilt: 0.07 },
    { target: pickB, holdSec: 0.8 + (Math.abs(Math.cos(seed * 5.7)) * 1.25), tilt: -0.07 },
    { target: null, holdSec: 1.9 + (Math.abs(Math.sin(seed * 1.9)) * 1.6), tilt: 0 },
  ];
}

/**
 * Advances a gaze sequence queue in place and returns the active waypoint.
 */
export function advanceGazeQueue(
  queue: GazeWaypoint[],
  elapsedInStep: number,
  dt: number,
): { active: GazeWaypoint | null; nextElapsed: number } {
  if (queue.length === 0) {
    return { active: null, nextElapsed: 0 };
  }
  let nextElapsed = elapsedInStep + dt;
  while (queue.length > 0 && nextElapsed >= queue[0].holdSec) {
    nextElapsed -= queue[0].holdSec;
    queue.shift();
  }
  if (queue.length === 0) {
    return { active: null, nextElapsed: 0 };
  }
  return { active: queue[0], nextElapsed };
}
