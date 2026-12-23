import type { WorldProp } from '../types';
import { miConfigRef } from '../config/miTuneConfig';
import {
  groundPatchNormToWorld,
  groundPatchPoolStore,
} from '../world/miGroundCanvasPool';
import { computeWalkableRadius } from '../scene/worldSpaceMath';
import {
  CAROUSEL_ANCHORS,
  CAROUSEL_STATIC_COLLIDERS,
  CAROUSEL_WALKABLE_RADIUS,
  carouselLiveRef,
} from '../store/carouselStore';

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

type LandmarkResolver = (id: string) => { x: number; z: number; hidden: boolean } | null;
type DraggingIdGetter = () => string | null;
type TransformResolver = (
  id: string,
) => { x: number; y: number; z: number; rotY: number; scale: number; hidden: boolean } | null;

let dynamicLandmarkResolver: LandmarkResolver | null = null;
let dynamicDraggingIdGetter: DraggingIdGetter | null = null;
let dynamicTransformResolver: TransformResolver | null = null;

export function registerWorldEditNavigationHooks(
  resolveLandmark: LandmarkResolver,
  getDraggingId: DraggingIdGetter,
  resolveTransform?: TransformResolver,
): void {
  dynamicLandmarkResolver = resolveLandmark;
  dynamicDraggingIdGetter = getDraggingId;
  if (resolveTransform) {
    dynamicTransformResolver = resolveTransform;
  }
}

function colliderIdToBuiltInId(colliderId: string): string | null {
  switch (colliderId) {
    case 'bench':
    case 'carousel':
    case 'garden':
    case 'easel':
    case 'mailbox':
    case 'tree':
    case 'puddle':
    case 'books':
    case 'chimes':
    case 'pinwheel':
    case 'telescope':
    case 'blocks_pile':
      return colliderId;
    case 'lamp':
      return 'streetlamp';
    case 'pot':
      return 'sprout';
    default:
      return null;
  }
}

export function getEffectiveStaticColliders(): CircleCollider[] {
  if (carouselLiveRef.enabled) {
    if (carouselLiveRef.era === 'white_void') return [];
    return CAROUSEL_STATIC_COLLIDERS as CircleCollider[];
  }
  const draggingId = dynamicDraggingIdGetter ? dynamicDraggingIdGetter() : null;
  const out: CircleCollider[] = [];
  for (const col of STATIC_COLLIDERS) {
    const builtInId = colliderIdToBuiltInId(col.id);
    if (builtInId && draggingId === builtInId) continue;
    if (builtInId && dynamicLandmarkResolver) {
      const resolved = dynamicLandmarkResolver(builtInId);
      if (resolved) {
        if (resolved.hidden) continue;
        out.push({ id: col.id, x: resolved.x, z: resolved.z, radius: col.radius });
        continue;
      }
    }
    out.push(col);
  }
  return out;
}

function getEffectiveLandmarkAnchor(
  builtInId: string,
  fallbackCenter: Vec2,
  frontOffset: Vec2,
): { center: Vec2; front: Vec2 } {
  const resolved = dynamicLandmarkResolver ? dynamicLandmarkResolver(builtInId) : null;
  const cx = resolved ? resolved.x : fallbackCenter.x;
  const cz = resolved ? resolved.z : fallbackCenter.z;
  return {
    center: { x: cx, z: cz },
    front: clampToIsland(cx + frontOffset.x, cz + frontOffset.z),
  };
}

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
  chimes: { x: -2.65, z: 3.85 },
  chimesFront: { x: -1.9, z: 3.25 },
  pinwheel: { x: 3.6, z: 3.25 },
  pinwheelFront: { x: 2.75, z: 2.7 },
  telescope: { x: 2.15, z: -6.5 },
  telescopeFront: { x: 1.85, z: -5.55 },
  picnic: { x: -5.55, z: -5.25 },
  blocks_pile: { x: 2.85, z: -1.65 },
  blocksPileFront: { x: 2.05, z: -1.15 },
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
  { id: 'chimes', x: -2.65, z: 3.85, radius: 0.64 },
  { id: 'pinwheel', x: 3.6, z: 3.25, radius: 0.52 },
  { id: 'telescope', x: 2.15, z: -6.5, radius: 0.55 },
  { id: 'blocks_pile', x: 2.85, z: -1.65, radius: 0.52 },
  // Note: `picnic` blanket is intentionally WALKABLE (no static collider) so Mi can sit right on it!
  { id: 'rock_1', x: -6.8, z: -4.2, radius: 1.15 },
  { id: 'rock_2', x: -7.6, z: 2.4, radius: 1.0 },
  { id: 'rock_3', x: 6.9, z: 3.1, radius: 1.1 },
];

export function getLiveWalkableRadius(): number {
  if (carouselLiveRef.enabled) {
    return CAROUSEL_WALKABLE_RADIUS;
  }
  return computeWalkableRadius(miConfigRef.current.world.clearingRadius);
}

export function clampToIsland(x: number, z: number, maxR?: number): Vec2 {
  const liveMax = maxR ?? getLiveWalkableRadius();
  const dist = Math.hypot(x, z);
  if (dist <= liveMax || dist === 0) return { x, z };
  const scale = liveMax / dist;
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

  // Build combined colliders (dynamic/effective static landmarks + larger solid props)
  const draggingId = dynamicDraggingIdGetter ? dynamicDraggingIdGetter() : null;
  const activeStaticColliders = getEffectiveStaticColliders();
  const colliders: CircleCollider[] = [...activeStaticColliders];
  for (const p of props) {
    if (p.id === ignoreColliderId || p.id === draggingId) continue;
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
  for (const col of activeStaticColliders) {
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

  if (carouselLiveRef.enabled) {
    if (key === 'bench' || key === 'gazebo') {
      const [bx, , bz] = CAROUSEL_ANCHORS.benchSeat;
      return {
        dest: clampToIsland(bx + 0.35, bz + 0.55),
        lookAt: [0, 0.85, 1.4],
        sitOnBench: true,
      };
    }
    if (key === 'carousel' || key === 'music_box_carousel') {
      const [cx, , cz] = CAROUSEL_ANCHORS.carousel;
      return {
        dest: clampToIsland(cx + 0.72, cz + 0.62),
        lookAt: [cx, 0.65, cz],
        sitOnBench: false,
      };
    }
    if (key === 'garden' || key === 'flowers' || key === 'flower_patch') {
      const [gx, , gz] = CAROUSEL_ANCHORS.garden;
      return {
        dest: clampToIsland(gx + 1.55, gz - 0.15),
        lookAt: [gx, 0.35, gz],
        sitOnBench: false,
      };
    }
    if (key === 'tictactoe' || key === 'tic_tac_toe') {
      const [tx, , tz] = CAROUSEL_ANCHORS.ticTacToe;
      return {
        dest: clampToIsland(tx + 0.95, tz - 0.55),
        lookAt: [tx, 0.08, tz],
        sitOnBench: false,
      };
    }
    if (key === 'easel' || key === 'easel_canvas') {
      const [ex, , ez] = CAROUSEL_ANCHORS.easel;
      return {
        dest: clampToIsland(ex + 0.85, ez + 0.72),
        lookAt: [ex, 1.32, ez],
        sitOnBench: false,
      };
    }
    if (key === 'mailbox' || key === 'postbox' || key === 'letters') {
      const [mx, , mz] = CAROUSEL_ANCHORS.mailbox;
      return {
        dest: clampToIsland(mx - 0.15, mz + 0.92),
        lookAt: [mx, 1.05, mz],
        sitOnBench: false,
      };
    }
    if (key === 'tree' || key === 'pine' || key === 'pine_tree') {
      const [px, , pz] = CAROUSEL_ANCHORS.pineTree;
      return {
        dest: clampToIsland(px - 1.15, pz + 1.05),
        lookAt: [px, 1.55, pz],
        sitOnBench: false,
      };
    }
    if (key === 'lamp' || key === 'streetlamp' || key === 'lantern') {
      const [lx, , lz] = CAROUSEL_ANCHORS.lantern;
      return {
        dest: clampToIsland(lx - 0.55, lz + 0.68),
        lookAt: [lx, 0.35, lz],
        sitOnBench: false,
      };
    }
    if (key === 'mirror') {
      const [mx, , mz] = CAROUSEL_ANCHORS.mirror;
      return {
        dest: clampToIsland(mx - 1.25, mz + 0.55),
        lookAt: [mx, 1.05, mz],
        sitOnBench: false,
      };
    }
    if (key === 'cups' || key === 'shell_cups' || key === 'shell_game') {
      const [sx, , sz] = CAROUSEL_ANCHORS.shellCups;
      return {
        dest: clampToIsland(sx - 0.78, sz - 0.65),
        lookAt: [sx, 0.2, sz],
        sitOnBench: false,
      };
    }
    if (key === 'blocks' || key === 'blocks_pile' || key === 'toy_blocks' || key === 'wood_blocks') {
      const [bx, , bz] = CAROUSEL_ANCHORS.blocks;
      return {
        dest: clampToIsland(bx - 0.75, bz + 0.55),
        lookAt: [bx, 0.35, bz],
        sitOnBench: false,
      };
    }
    if (key === 'ball') {
      const [bx, , bz] = CAROUSEL_ANCHORS.ball;
      return {
        dest: clampToIsland(bx - 0.72, bz - 0.45),
        lookAt: [bx, 0.28, bz],
        sitOnBench: false,
      };
    }
    if (key === 'center' || key === 'home') {
      return {
        dest: { x: 0, z: -0.25 },
        lookAt: null,
        sitOnBench: false,
      };
    }
  }

  if (key === 'floor' || key === 'floor_canvas') {
    return {
      dest: { ...LANDMARKS.floorEdge },
      lookAt: [LANDMARKS.floorCenter.x, 0.05, LANDMARKS.floorCenter.z],
      sitOnBench: false,
    };
  }
  if (key === 'easel' || key === 'easel_canvas') {
    const tr = dynamicTransformResolver ? dynamicTransformResolver('easel') : null;
    const cx = tr ? tr.x : LANDMARKS.easelCenter.x;
    const cz = tr ? tr.z : LANDMARKS.easelCenter.z;
    const rotY = tr ? tr.rotY : 0.56;
    const standDist = 0.96 * (tr ? tr.scale : 1);
    const front = clampToIsland(cx + Math.sin(rotY) * standDist, cz + Math.cos(rotY) * standDist);
    return {
      dest: front,
      lookAt: [cx, 1.35 * (tr ? tr.scale : 1), cz],
      sitOnBench: false,
    };
  }
  if (key === 'bench') {
    const a = getEffectiveLandmarkAnchor('bench', { x: 4.75, z: -3.9 }, { x: -0.2, z: 0.35 });
    return {
      dest: a.front,
      lookAt: [0, 0.8, 1.0],
      sitOnBench: true,
    };
  }
  if (key === 'mailbox' || key === 'postbox' || key === 'letters') {
    const a = getEffectiveLandmarkAnchor('mailbox', LANDMARKS.mailbox, { x: -0.9, z: -0.1 });
    return {
      dest: a.front,
      lookAt: [a.center.x, 1.05, a.center.z],
      sitOnBench: false,
    };
  }
  if (key === 'tree' || key === 'wind_chime' || key === 'chime') {
    const a = getEffectiveLandmarkAnchor('tree', LANDMARKS.tree, { x: 0.7, z: 1.15 });
    return {
      dest: a.front,
      lookAt: [a.center.x, 2.0, a.center.z],
      sitOnBench: false,
    };
  }
  if (key === 'lamp' || key === 'streetlamp' || key === 'lantern') {
    const a = getEffectiveLandmarkAnchor('streetlamp', LANDMARKS.lamp, { x: -0.4, z: 1.0 });
    return {
      dest: a.front,
      lookAt: [a.center.x, 2.3, a.center.z],
      sitOnBench: false,
    };
  }
  if (key === 'puddle' || key === 'boat' || key === 'paper_boat') {
    const a = getEffectiveLandmarkAnchor('puddle', LANDMARKS.puddle, { x: 1.0, z: -0.3 });
    return {
      dest: a.front,
      lookAt: [a.center.x, 0.12, a.center.z],
      sitOnBench: false,
    };
  }
  if (key === 'sprout' || key === 'plant' || key === 'pot') {
    const a = getEffectiveLandmarkAnchor('sprout', LANDMARKS.sprout, { x: 0.65, z: 0.75 });
    return {
      dest: a.front,
      lookAt: [a.center.x, 0.45, a.center.z],
      sitOnBench: false,
    };
  }
  if (key === 'books' || key === 'notebooks' || key === 'storybooks') {
    const a = getEffectiveLandmarkAnchor('books', LANDMARKS.books, { x: -0.8, z: -0.3 });
    return {
      dest: a.front,
      lookAt: [a.center.x, 0.35, a.center.z],
      sitOnBench: false,
    };
  }
  if (key === 'carousel' || key === 'music_box_carousel') {
    const a = getEffectiveLandmarkAnchor('carousel', LANDMARKS.carousel, { x: -0.6, z: 0.8 });
    return {
      dest: a.front,
      lookAt: [a.center.x, 0.65, a.center.z],
      sitOnBench: false,
    };
  }
  if (key === 'garden' || key === 'flowers' || key === 'flower_patch') {
    const a = getEffectiveLandmarkAnchor('garden', LANDMARKS.garden, { x: 0.9, z: 0 });
    return {
      dest: a.front,
      lookAt: [a.center.x, 0.25, a.center.z],
      sitOnBench: false,
    };
  }
  if (key === 'chimes' || key === 'xylophone' || key === 'meadow_chimes') {
    const tr = dynamicTransformResolver ? dynamicTransformResolver('chimes') : null;
    const cx = tr ? tr.x : LANDMARKS.chimes.x;
    const cz = tr ? tr.z : LANDMARKS.chimes.z;
    const rotY = tr ? tr.rotY : 0.42;
    const dest = clampToIsland(cx + Math.sin(rotY) * 0.92, cz + Math.cos(rotY) * 0.92);
    return {
      dest,
      lookAt: [cx, 0.92, cz],
      sitOnBench: false,
    };
  }
  if (key === 'pinwheel' || key === 'pinwheels' || key === 'pinwheel_patch') {
    const a = getEffectiveLandmarkAnchor('pinwheel', LANDMARKS.pinwheel, { x: -0.78, z: -0.52 });
    return {
      dest: a.front,
      lookAt: [a.center.x, 0.75, a.center.z],
      sitOnBench: false,
    };
  }
  if (key === 'telescope' || key === 'spyglass' || key === 'stargaze') {
    const tr = dynamicTransformResolver ? dynamicTransformResolver('telescope') : null;
    const cx = tr ? tr.x : LANDMARKS.telescope.x;
    const cz = tr ? tr.z : LANDMARKS.telescope.z;
    const rotY = tr ? tr.rotY : 0.35;
    // Stand behind the eyepiece (-localZ) facing along the barrel toward the sky
    const dest = clampToIsland(cx - Math.sin(rotY) * 0.72, cz - Math.cos(rotY) * 0.72);
    return {
      dest,
      lookAt: [cx + Math.sin(rotY) * 2.2, 2.8, cz + Math.cos(rotY) * 2.2],
      sitOnBench: false,
    };
  }
  if (key === 'picnic' || key === 'picnic_blanket' || key === 'blanket') {
    const a = getEffectiveLandmarkAnchor('picnic', LANDMARKS.picnic, { x: 0.05, z: 0.08 });
    return {
      dest: a.front,
      lookAt: [0, 0.9, 0],
      sitOnBench: false,
    };
  }
  if (key === 'blocks_pile' || key === 'toy_blocks' || key === 'wood_blocks') {
    const a = getEffectiveLandmarkAnchor('blocks_pile', LANDMARKS.blocks_pile, { x: -0.76, z: 0.48 });
    return {
      dest: a.front,
      lookAt: [a.center.x, 0.32, a.center.z],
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
 * Checks whether a dynamic prop position `(x, z)` is safely clear of all static landmarks
 * (especially the 3-cup shell game, tic-tac-toe grid, easel, gazebo, blocks, and mirror).
 */
export function isPropPositionClearOfStaticObstacles(x: number, z: number): boolean {
  const activeStaticColliders = getEffectiveStaticColliders();
  for (const col of activeStaticColliders) {
    // 3-cup shell game spans 3 wide cups + shuffling arcs, so keep a generous clear radius!
    const extraPad = col.id === 'shell_cups' ? 1.18 : 0.58;
    if (Math.hypot(x - col.x, z - col.z) < col.radius + extraPad) {
      return false;
    }
  }
  if (carouselLiveRef.enabled) {
    if (Math.hypot(x - CAROUSEL_ANCHORS.shellCups[0], z - CAROUSEL_ANCHORS.shellCups[2]) < 1.7) {
      return false;
    }
    if (Math.hypot(x - CAROUSEL_ANCHORS.ticTacToe[0], z - CAROUSEL_ANCHORS.ticTacToe[2]) < 1.45) {
      return false;
    }
    if (Math.hypot(x - CAROUSEL_ANCHORS.lantern[0], z - CAROUSEL_ANCHORS.lantern[2]) < 0.85) {
      return false;
    }
  }
  return true;
}

/**
 * Picks a clean non-overlapping drop position for newly spawned props near the central sketchbook area,
 * strictly avoiding static props (3-cup shell game, tic-tac-toe, easel, gazebo, blocks, etc.).
 */
export function pickPropDropPosition(
  props: WorldProp[],
  seedIndex?: number,
): [number, number, number] {
  const candidates: [number, number][] = carouselLiveRef.enabled
    ? [
        [0.25, 3.35],
        [-0.35, -2.25],
        [4.55, 2.35],
        [-3.65, 3.85],
        [0.95, 4.65],
        [-1.35, 4.35],
        [4.85, -0.85],
        [-4.95, -2.05],
        [3.95, 4.25],
        [-0.45, -4.45],
        [2.95, -4.65],
        [-4.55, -4.15],
      ]
    : [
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
    if (!isPropPositionClearOfStaticObstacles(cx, cz)) continue;
    const occupied = props.some(
      (p) => Math.hypot(p.position[0] - cx, p.position[2] - cz) < 1.05,
    );
    if (!occupied) {
      return [cx, 0, cz];
    }
  }

  const maxR = Math.max(2.6, getLiveWalkableRadius() - 0.9);
  for (let i = 0; i < 36; i++) {
    const angle = (((props.length + i) * 137.5) * Math.PI) / 180;
    const radius = Math.min(maxR, 2.4 + ((props.length + i) % 5) * 0.95);
    const clamped = clampToIsland(Math.cos(angle) * radius, Math.sin(angle) * radius);
    if (!isPropPositionClearOfStaticObstacles(clamped.x, clamped.z)) continue;
    const occupied = props.some(
      (p) => Math.hypot(p.position[0] - clamped.x, p.position[2] - clamped.z) < 0.95,
    );
    if (!occupied) {
      return [clamped.x, 0, clamped.z];
    }
  }

  const clamped = clampToIsland(0.25, 3.35);
  return [clamped.x, 0, clamped.z];
}

/**
 * Relocates any persisted dynamic props (e.g. a saved paper plane) that sit inside
 * the 3-cup shell game or another static obstacle in the active world mode.
 */
export function relocatePropsAwayFromStaticObstacles(
  props: WorldProp[],
): { props: WorldProp[]; changed: boolean } {
  let changed = false;
  const placed: WorldProp[] = [];
  for (const prop of props) {
    // Keep the welcome ball untouched (in Carousel mode CarouselCanonicalProps renders the ball)
    if (prop.id === 'ball_welcome') {
      placed.push(prop);
      continue;
    }
    if (isPropPositionClearOfStaticObstacles(prop.position[0], prop.position[2])) {
      placed.push(prop);
      continue;
    }
    const freshPos = pickPropDropPosition(placed, placed.length);
    placed.push({ ...prop, position: freshPos });
    changed = true;
  }
  return { props: changed ? placed : props, changed };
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
    const activePatch = groundPatchPoolStore.getActivePatch();
    return groundPatchNormToWorld(activePatch, u, v);
  }

  if (carouselLiveRef.enabled) {
    const [easelX, easelY, easelZ] = CAROUSEL_ANCHORS.easel;
    const rotY = 0.72;
    const localX = (u - 0.5) * 1.15;
    const localY = easelY + (1.35 - (v - 0.5) * 1.05);
    const localZ = 0.14;
    const cos = Math.cos(rotY);
    const sin = Math.sin(rotY);
    return [easelX + localX * cos + localZ * sin, localY, easelZ - localX * sin + localZ * cos];
  }

  // Easel uses live transform from worldEditStore so moved/rotated/30m easel strokes match 3D world coords
  const tr = dynamicTransformResolver ? dynamicTransformResolver('easel') : null;
  const easelX = tr ? tr.x : -3.85;
  const easelY = tr ? tr.y : 0;
  const easelZ = tr ? tr.z : -2.1;
  const rotY = tr ? tr.rotY : 0.56;
  const scale = tr ? tr.scale : 1;
  const localX = (u - 0.5) * 1.45 * scale;
  const localY = easelY + (1.65 - (v - 0.5) * 1.45) * scale;
  const localZ = 0.14 * scale;

  const cos = Math.cos(rotY);
  const sin = Math.sin(rotY);
  const wx = easelX + localX * cos + localZ * sin;
  const wz = easelZ - localX * sin + localZ * cos;
  return [wx, localY, wz];
}
