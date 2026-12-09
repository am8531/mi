import type { WorldProp } from '../types';

export interface Vec2 {
  x: number;
  z: number;
}

export interface CircleCollider {
  id: string;
  x: number;
  z: number;
  radius: number;
}

export const ISLAND_RADIUS = 11.2;
export const WALKABLE_RADIUS = 9.8;

// Landmark anchors matching SketchbookWorld.tsx
export const LANDMARKS = {
  center: { x: 0, z: -0.6 },
  floorEdge: { x: 0, z: 0.45 }, // standing right at the back edge of the floor canvas
  easelFront: { x: -3.1, z: -1.55 }, // standing in front of the easel canvas
  benchSeat: { x: 4.55, z: -3.55 }, // sitting on the park bench
  benchFront: { x: 4.15, z: -2.85 },
  mailbox: { x: 3.85, z: 0.35 }, // sunlit garden postbox with paper letters
  mailboxFront: { x: 2.95, z: 0.25 },
  easelCenter: { x: -3.85, z: -2.1 },
  floorCenter: { x: 0, z: 2.35 },
  tree: { x: -3.35, z: -5.55 },
  treeFront: { x: -2.65, z: -4.4 },
  lamp: { x: 2.15, z: -5.35 },
  lampFront: { x: 1.75, z: -4.35 },
  puddle: { x: -2.95, z: 1.65 },
  puddleFront: { x: -1.95, z: 1.35 },
  sprout: { x: -2.55, z: -2.55 },
  sproutFront: { x: -1.9, z: -1.8 },
  books: { x: 2.95, z: 1.55 },
  booksFront: { x: 2.15, z: 1.25 },
  carousel: { x: 2.35, z: -3.25 },
  carouselFront: { x: 1.75, z: -2.45 },
  garden: { x: -2.95, z: -0.35 },
  gardenFront: { x: -2.05, z: -0.35 },
} as const;

export const STATIC_COLLIDERS: CircleCollider[] = [
  { id: 'bench', x: 4.75, z: -3.9, radius: 1.35 },
  { id: 'carousel', x: 2.35, z: -3.25, radius: 0.62 },
  { id: 'garden', x: -2.95, z: -0.35, radius: 0.68 },
  { id: 'easel', x: -3.95, z: -2.25, radius: 0.95 },
  { id: 'mailbox', x: 3.85, z: 0.35, radius: 0.52 },
  { id: 'tree', x: -3.35, z: -5.55, radius: 0.72 },
  { id: 'lamp', x: 2.15, z: -5.35, radius: 0.45 },
  { id: 'puddle', x: -2.95, z: 1.65, radius: 0.9 },
  { id: 'pot', x: -2.55, z: -2.55, radius: 0.42 },
  { id: 'books', x: 2.95, z: 1.55, radius: 0.48 },
  { id: 'rock_1', x: -6.8, z: -4.2, radius: 1.15 },
  { id: 'rock_2', x: -7.6, z: 2.4, radius: 1.0 },
  { id: 'rock_3', x: 6.9, z: 3.1, radius: 1.1 },
];

export function clampToIsland(x: number, z: number, maxR = WALKABLE_RADIUS): Vec2 {
  const dist = Math.hypot(x, z);
  if (dist <= maxR || dist === 0) return { x, z };
  const scale = maxR / dist;
  return { x: x * scale, z: z * scale };
}

/**
 * Computes a collision-free steering step from current to target around static landmarks & props.
 */
export function computeAvoidanceStep(
  current: Vec2,
  target: Vec2,
  maxStep: number,
  props: WorldProp[],
  ignoreColliderId?: string,
): { next: Vec2; arrived: boolean; heading: number } {
  const dx = target.x - current.x;
  const dz = target.z - current.z;
  const dist = Math.hypot(dx, dz);

  if (dist <= 0.06) {
    return {
      next: { x: target.x, z: target.z },
      arrived: true,
      heading: Math.atan2(dx, dz),
    };
  }

  const stepDist = Math.min(dist, maxStep);
  let dirX = dx / dist;
  let dirZ = dz / dist;

  // Build combined colliders (static landmarks + larger solid props)
  const colliders: CircleCollider[] = [...STATIC_COLLIDERS];
  for (const p of props) {
    if (p.id === ignoreColliderId) continue;
    const r = p.kind === 'music_box' || p.kind === 'standee' ? 0.65 : 0.35;
    colliders.push({ id: p.id, x: p.position[0], z: p.position[2], radius: r });
  }

  let pushX = 0;
  let pushZ = 0;
  const charRadius = 0.42;

  for (const col of colliders) {
    if (col.id === ignoreColliderId) continue;
    const rx = current.x - col.x;
    const rz = current.z - col.z;
    const d = Math.hypot(rx, rz);
    const minSep = col.radius + charRadius;

    if (d < minSep + 0.55 && d > 0.001) {
      const strength = Math.pow(1 - Math.min(d / (minSep + 0.55), 1), 1.5);
      // Tangential + radial repulsion so she smoothly arcs around obstacles
      const nx = rx / d;
      const nz = rz / d;
      pushX += nx * strength * 1.4;
      pushZ += nz * strength * 1.4;
    }
  }

  dirX += pushX;
  dirZ += pushZ;
  const norm = Math.hypot(dirX, dirZ) || 1;
  dirX /= norm;
  dirZ /= norm;

  const rawNext = clampToIsland(
    current.x + dirX * stepDist,
    current.z + dirZ * stepDist,
  );

  // Hard push-out if inside any static collider (except ignored target like bench)
  let fx = rawNext.x;
  let fz = rawNext.z;
  for (const col of STATIC_COLLIDERS) {
    if (col.id === ignoreColliderId) continue;
    const rx = fx - col.x;
    const rz = fz - col.z;
    const d = Math.hypot(rx, rz);
    const minSep = col.radius + charRadius * 0.6;
    if (d < minSep && d > 0.0001) {
      fx = col.x + (rx / d) * minSep;
      fz = col.z + (rz / d) * minSep;
    }
  }

  const clamped = clampToIsland(fx, fz);
  return {
    next: clamped,
    arrived: Math.hypot(target.x - clamped.x, target.z - clamped.z) <= 0.14,
    heading: Math.atan2(dirX, dirZ),
  };
}

/**
 * Resolves a semantic navigation target (`floor`, `easel`, `bench`, `center`, propId, or point)
 * into a world XZ destination and an optional lookAt target.
 */
export function resolveMoveTarget(
  target: string,
  x: number | undefined,
  z: number | undefined,
  props: WorldProp[],
): { dest: Vec2; lookAt: [number, number, number] | null; sitOnBench: boolean } {
  const key = (target || '').toLowerCase().trim();

  if (key === 'floor' || key === 'floor_canvas') {
    return {
      dest: { ...LANDMARKS.floorEdge },
      lookAt: [LANDMARKS.floorCenter.x, 0.05, LANDMARKS.floorCenter.z],
      sitOnBench: false,
    };
  }
  if (key === 'easel' || key === 'easel_canvas') {
    return {
      dest: { ...LANDMARKS.easelFront },
      lookAt: [LANDMARKS.easelCenter.x, 1.35, LANDMARKS.easelCenter.z],
      sitOnBench: false,
    };
  }
  if (key === 'bench') {
    return {
      dest: { ...LANDMARKS.benchSeat },
      lookAt: [0, 0.8, 1.0],
      sitOnBench: true,
    };
  }
  if (key === 'mailbox' || key === 'postbox' || key === 'letters') {
    return {
      dest: { ...LANDMARKS.mailboxFront },
      lookAt: [LANDMARKS.mailbox.x, 1.05, LANDMARKS.mailbox.z],
      sitOnBench: false,
    };
  }
  if (key === 'tree' || key === 'wind_chime' || key === 'chime') {
    return {
      dest: { ...LANDMARKS.treeFront },
      lookAt: [LANDMARKS.tree.x, 2.0, LANDMARKS.tree.z],
      sitOnBench: false,
    };
  }
  if (key === 'lamp' || key === 'streetlamp' || key === 'lantern') {
    return {
      dest: { ...LANDMARKS.lampFront },
      lookAt: [LANDMARKS.lamp.x, 2.3, LANDMARKS.lamp.z],
      sitOnBench: false,
    };
  }
  if (key === 'puddle' || key === 'boat' || key === 'paper_boat') {
    return {
      dest: { ...LANDMARKS.puddleFront },
      lookAt: [LANDMARKS.puddle.x, 0.12, LANDMARKS.puddle.z],
      sitOnBench: false,
    };
  }
  if (key === 'sprout' || key === 'plant' || key === 'pot') {
    return {
      dest: { ...LANDMARKS.sproutFront },
      lookAt: [LANDMARKS.sprout.x, 0.45, LANDMARKS.sprout.z],
      sitOnBench: false,
    };
  }
  if (key === 'books' || key === 'notebooks' || key === 'storybooks') {
    return {
      dest: { ...LANDMARKS.booksFront },
      lookAt: [LANDMARKS.books.x, 0.35, LANDMARKS.books.z],
      sitOnBench: false,
    };
  }
  if (key === 'carousel' || key === 'music_box_carousel') {
    return {
      dest: { ...LANDMARKS.carouselFront },
      lookAt: [LANDMARKS.carousel.x, 0.65, LANDMARKS.carousel.z],
      sitOnBench: false,
    };
  }
  if (key === 'garden' || key === 'flowers' || key === 'flower_patch') {
    return {
      dest: { ...LANDMARKS.gardenFront },
      lookAt: [LANDMARKS.garden.x, 0.25, LANDMARKS.garden.z],
      sitOnBench: false,
    };
  }
  if (key === 'center' || key === 'home') {
    return {
      dest: { ...LANDMARKS.center },
      lookAt: null,
      sitOnBench: false,
    };
  }

  const matchedProp = props.find(
    (p) =>
      p.id.toLowerCase() === key ||
      p.name.toLowerCase() === key ||
      p.kind.toLowerCase() === key,
  );
  if (matchedProp) {
    // Stand slightly in front of the prop so she doesn't clip into it
    const px = matchedProp.position[0];
    const pz = matchedProp.position[2];
    const angleToCenter = Math.atan2(-px, -pz);
    const standDist = 0.85;
    const dest = clampToIsland(
      px + Math.sin(angleToCenter) * standDist,
      pz + Math.cos(angleToCenter) * standDist,
    );
    return {
      dest,
      lookAt: [px, 0.4, pz],
      sitOnBench: false,
    };
  }

  if (typeof x === 'number' && typeof z === 'number' && Number.isFinite(x) && Number.isFinite(z)) {
    return {
      dest: clampToIsland(x, z),
      lookAt: null,
      sitOnBench: false,
    };
  }

  return {
    dest: { ...LANDMARKS.center },
    lookAt: null,
    sitOnBench: false,
  };
}

/**
 * Picks a clean non-overlapping drop position for newly spawned props near the central sketchbook area.
 */
export function pickPropDropPosition(
  props: WorldProp[],
  seedIndex?: number,
): [number, number, number] {
  const candidates: [number, number][] = [
    [2.3, 0.6],
    [-2.4, 1.1],
    [2.6, 2.5],
    [-2.5, 3.2],
    [1.8, -1.6],
    [-1.9, -2.5],
    [3.5, 1.4],
    [-3.6, 2.2],
    [0.8, -2.8],
    [3.2, -0.8],
    [-3.1, 0.1],
    [1.4, 4.9],
  ];

  const start = (seedIndex ?? props.length) % candidates.length;
  for (let i = 0; i < candidates.length; i++) {
    const [cx, cz] = candidates[(start + i) % candidates.length];
    const occupied = props.some(
      (p) => Math.hypot(p.position[0] - cx, p.position[2] - cz) < 1.05,
    );
    if (!occupied) {
      return [cx, 0, cz];
    }
  }

  const angle = ((props.length * 137.5) * Math.PI) / 180;
  const radius = 3.2 + (props.length % 3) * 0.9;
  const clamped = clampToIsland(Math.cos(angle) * radius, Math.sin(angle) * radius, 7.5);
  return [clamped.x, 0, clamped.z];
}

/**
 * Maps normalized [0..1, 0..1] canvas coordinates into 3D world space so her floating hand
 * physically traces the strokes on the floor or easel!
 */
export function canvasNormToWorld(
  canvas: 'floor' | 'easel',
  nx: number,
  ny: number,
): [number, number, number] {
  const u = Math.max(0, Math.min(1, nx));
  const v = Math.max(0, Math.min(1, ny));

  if (canvas === 'floor') {
    // Floor canvas is 5x5 units centered at (0, 0.02, 2.35)
    const worldX = (u - 0.5) * 5.0;
    const worldZ = 2.35 + (v - 0.5) * 5.0;
    return [worldX, 0.08, worldZ];
  }

  // Easel sits at (-3.85, 0, -2.1), rotated +0.62 rad around Y facing toward center
  const easelX = -3.85;
  const easelZ = -2.1;
  const rotY = 0.62;
  const localX = (u - 0.5) * 1.45;
  const localY = 1.65 - (v - 0.5) * 1.45;
  const localZ = 0.12;

  const cos = Math.cos(rotY);
  const sin = Math.sin(rotY);
  const wx = easelX + localX * cos + localZ * sin;
  const wz = easelZ - localX * sin + localZ * cos;
  return [wx, localY, wz];
}
