export type SpaceSizePresetId = 'cozy' | 'spacious' | 'meadow' | 'vast';
export type PerimeterFenceStyle = 'partial_back' | 'full_ring' | 'open_horizon';

export interface SpaceSizePreset {
  id: SpaceSizePresetId;
  label: string;
  subtitle: string;
  radius: number;
  spread: number;
}

export const WORLD_SPACE_DEFAULTS = {
  CLEARING_RADIUS_MIN: 6.0,
  CLEARING_RADIUS_MAX: 30.0,
  CLEARING_RADIUS_DEFAULT: 30.0,
  LEGACY_BASE_RADIUS: 8.6,
  PROP_SPREAD_MIN: 0.7,
  PROP_SPREAD_MAX: 2.2,
  PROP_SPREAD_DEFAULT: 1.65,
  FOLIAGE_DENSITY_MIN: 0,
  FOLIAGE_DENSITY_MAX: 100,
  FOLIAGE_DENSITY_DEFAULT: 55,
  EDGE_MARGIN: 0.8,
  CENTER_COURTYARD_MIN_RADIUS: 1.6,
  FENCE_RADIUS_RATIO: 0.88,
  FENCE_MAX_POSTS: 96,
} as const;

export const SPACE_SIZE_PRESETS: readonly SpaceSizePreset[] = [
  { id: 'cozy', label: 'Cozy', subtitle: '7m', radius: 7.0, spread: 0.9 },
  { id: 'spacious', label: 'Spacious', subtitle: '13m', radius: 13.0, spread: 1.35 },
  { id: 'meadow', label: 'Meadow', subtitle: '20m', radius: 20.0, spread: 1.55 },
  { id: 'vast', label: 'Vast', subtitle: '30m', radius: 30.0, spread: 1.65 },
];

function clampNum(v: number, min: number, max: number): number {
  if (!Number.isFinite(v)) return min;
  return v < min ? min : v > max ? max : v;
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

export function clampClearingRadius(radius: number): number {
  return clampNum(
    radius,
    WORLD_SPACE_DEFAULTS.CLEARING_RADIUS_MIN,
    WORLD_SPACE_DEFAULTS.CLEARING_RADIUS_MAX,
  );
}

export function clampPropSpread(spread: number): number {
  return clampNum(
    spread,
    WORLD_SPACE_DEFAULTS.PROP_SPREAD_MIN,
    WORLD_SPACE_DEFAULTS.PROP_SPREAD_MAX,
  );
}

/** Match the active Space Size preset if within 0.35m of its radius */
export function matchSpaceSizePreset(clearingRadius: number): SpaceSizePresetId | null {
  for (const p of SPACE_SIZE_PRESETS) {
    if (Math.abs(clearingRadius - p.radius) <= 0.35) {
      return p.id;
    }
  }
  return null;
}

/** Walkable radius & physics/edit perimeter: clearingRadius - 0.8m */
export function computeWalkableRadius(clearingRadius: number): number {
  const safeR = clampClearingRadius(clearingRadius);
  return Math.max(4.5, round3(safeR - WORLD_SPACE_DEFAULTS.EDGE_MARGIN));
}

/**
 * Adaptive FogExp2 density: scales inversely with clearingRadius (`base * (10 / clearingRadius)`)
 * so expanding to 20–30m increases visibility instead of burying the far edge in fog.
 */
export function computeAdaptiveFogDensity(baseFogDensity: number, clearingRadius: number): number {
  if (!Number.isFinite(baseFogDensity) || baseFogDensity <= 0) return 0;
  const safeR = clampClearingRadius(clearingRadius);
  const scaled = baseFogDensity * (10 / safeR);
  return clampNum(scaled, 0, 0.08);
}

/** Orthographic directional light shadow camera half-extent (±(clearingRadius + 3)) */
export function computeShadowFrustumHalfSize(clearingRadius: number): number {
  const safeR = clampClearingRadius(clearingRadius);
  return round3(Math.max(9.0, safeR + 3.0));
}

/** Shadow camera far plane scaled with clearing radius */
export function computeShadowCameraFar(clearingRadius: number): number {
  const safeR = clampClearingRadius(clearingRadius);
  return round3(Math.max(40.0, safeR * 3.5));
}

/** Perspective camera far clip plane scaled with clearing radius */
export function computeCameraFar(clearingRadius: number): number {
  const safeR = clampClearingRadius(clearingRadius);
  return round3(Math.max(260.0, safeR * 10.0));
}

/** OrbitControls maxDistance scaled proportionally with clearingRadius */
export function computeOrbitMaxDistance(
  clearingRadius: number,
  configuredMaxZoom: number,
): number {
  const safeR = clampClearingRadius(clearingRadius);
  const safeMax = Number.isFinite(configuredMaxZoom) ? configuredMaxZoom : 18.5;
  return round3(Math.max(safeMax, safeR * 2.1));
}

/** Ground paper texture UV repeat scaled proportionally so paper grain stays sharp up to 30m */
export function computeGroundUvRepeat(clearingRadius: number): number {
  const safeR = clampClearingRadius(clearingRadius);
  return Math.max(1.2, Math.round((safeR / 5.5) * 100) / 100);
}

/**
 * Radial auto-scaling for an unlocked prop from its baseline anchor `(anchorX, anchorZ)`.
 * Preserves angle, keeps center courtyard clearance (`>= 1.6m`), and clamps inside `clearingRadius - 0.8`.
 */
export function scaleUnlockedPropPosition(
  anchorX: number,
  anchorZ: number,
  radialScaleFactor: number,
  clearingRadius: number,
  minCenterRadius: number = WORLD_SPACE_DEFAULTS.CENTER_COURTYARD_MIN_RADIUS,
): { x: number; z: number } {
  const safeFactor = clampNum(radialScaleFactor, 0.35, 4.0);
  const maxR = computeWalkableRadius(clearingRadius);
  const minR = Math.min(minCenterRadius, maxR - 0.5);

  const origR = Math.hypot(anchorX, anchorZ);
  if (origR < 0.0001) {
    return { x: round3(minR), z: 0 };
  }

  let nextR = origR * safeFactor;
  if (nextR < minR) nextR = minR;
  if (nextR > maxR) nextR = maxR;

  const mult = nextR / origR;
  return {
    x: round3(anchorX * mult),
    z: round3(anchorZ * mult),
  };
}

/**
 * Combined radial multiplier from baseline (13m, 1.35x) or legacy (8.6m, 1.0x) coordinates.
 * Smoothly responds to both clearingRadius and propSpread without collapsing the center.
 */
export function computeCombinedSpaceScaleFactor(
  clearingRadius: number,
  propSpread: number,
  anchorRadius: number = WORLD_SPACE_DEFAULTS.CLEARING_RADIUS_DEFAULT,
  anchorSpread: number = WORLD_SPACE_DEFAULTS.PROP_SPREAD_DEFAULT,
): number {
  const safeR = clampClearingRadius(clearingRadius);
  const safeSpread = clampPropSpread(propSpread);
  const baseR = clampClearingRadius(anchorRadius);
  const baseSpread = clampPropSpread(anchorSpread);
  // Dampen pure radius scaling slightly so very large meadows still feel pleasantly curated
  const radiusRatio = Math.pow(safeR / baseR, 0.78);
  const spreadRatio = safeSpread / baseSpread;
  return clampNum(radiusRatio * spreadRatio, 0.45, 3.2);
}

export interface ScenicZoneCoord {
  x: number;
  z: number;
  rotY: number;
}

/**
 * Balanced scenic zone layout for all built-in props, scaled cleanly to `clearingRadius` and `propSpread`:
 * - Cozy reading/teacup nook (bench + gazebo + books + lantern) in back-right quadrant
 * - Painting easel + wildflower garden + sprout zone in back-left quadrant
 * - Carousel music box corner in mid-left open clearing
 * - Streetlamp + mailbox welcome path on the right
 * - Paper boat puddle + gnarled tree + pastel blocks in front-left/back-center scenic arcs
 * Keeps the center courtyard (`r >= 1.8m`) and front floor drawing canvas (`(0, 2.35)`) open!
 */
export function computeScenicSpreadLayout(
  clearingRadius: number,
  propSpread: number = WORLD_SPACE_DEFAULTS.PROP_SPREAD_DEFAULT,
): Record<string, ScenicZoneCoord> {
  const safeR = clampClearingRadius(clearingRadius);
  const safeSpread = clampPropSpread(propSpread);
  const maxR = computeWalkableRadius(safeR);

  // Target radial band scales generously with clearingRadius and propSpread
  const bandScale = clampNum((safeR / 13.0) * (safeSpread / 1.35), 0.52, 2.35);

  const place = (
    baseX: number,
    baseZ: number,
    rotY: number,
    minDist = 1.9,
  ): ScenicZoneCoord => {
    const r0 = Math.hypot(baseX, baseZ);
    if (r0 < 0.001) return { x: round3(minDist), z: 0, rotY };
    const targetR = clampNum(r0 * bandScale, Math.min(minDist, maxR - 0.4), maxR - 0.35);
    const k = targetR / r0;
    return {
      x: round3(baseX * k),
      z: round3(baseZ * k),
      rotY,
    };
  };

  // Bench & Gazebo share the cozy reading nook coordinate so the gazebo arches right over the bench
  const nook = place(5.8, -4.8, -0.68, 2.4);
  const booksNook = place(4.55, -5.85, 0.25, 2.2);
  const lanternNook = place(6.85, -3.55, -0.4, 2.5);

  return {
    // Carousel corner (mid-left scenic showcase)
    carousel: place(-4.2, 0.9, 0.38, 2.3),
    // Painting & garden studio (back-left)
    easel: place(-5.5, -3.2, 0.56, 2.4),
    garden: place(-6.8, -1.65, 0.35, 2.6),
    sprout: place(-3.65, -4.65, 0.12, 2.1),
    // Cozy reading nook (back-right)
    bench: nook,
    gazebo: { x: nook.x, z: nook.z, rotY: nook.rotY },
    books: booksNook,
    lantern: lanternNook,
    // Streetlamp + mailbox path (right side)
    streetlamp: place(4.8, 1.35, -0.5, 2.2),
    mailbox: place(6.25, 2.85, -1.05, 2.6),
    // Puddle + gnarled tree + pastel blocks (scenic outer/front-left balance)
    puddle: place(-4.75, 4.35, 0.18, 2.5),
    tree: place(-1.15, -7.2, 0.2, 2.8),
    blocks: place(3.45, 5.15, -0.45, 2.5),
    // 5 interactive sketchbook meadow play props distributed across the 30m clearing
    chimes: place(-2.65, 3.85, 0.42, 2.3),
    pinwheel: place(3.6, 3.25, -0.32, 2.3),
    telescope: place(2.15, -6.5, 0.35, 2.6),
    picnic: place(-5.55, -5.25, 0.48, 2.7),
    blocks_pile: place(2.85, -1.65, -0.25, 2.2),
    // Legacy fence record kept near rear perimeter for compatibility
    fence: place(-1.85, -maxR * 0.94, 0, 3.0),
  };
}

/**
 * Even radial placement for unlocked dynamic props so "Spread Props Out Evenly"
 * fans them cleanly around an open mid-ring without colliding with the floor canvas.
 */
export function computeDynamicPropSpreadPosition(
  index: number,
  total: number,
  clearingRadius: number,
  propSpread: number = WORLD_SPACE_DEFAULTS.PROP_SPREAD_DEFAULT,
): { x: number; z: number } {
  const safeR = clampClearingRadius(clearingRadius);
  const safeSpread = clampPropSpread(propSpread);
  const maxR = computeWalkableRadius(safeR);
  const ringR = clampNum(
    safeR * 0.44 * (safeSpread / 1.35),
    2.2,
    Math.max(2.6, maxR - 1.1),
  );
  // Start behind/sides so we naturally skirt the front floor drawing mat at angle +PI/2 (x=0, z>0)
  const count = Math.max(1, total);
  const span = Math.PI * 1.65;
  const startAngle = -Math.PI * 1.32;
  const t = count === 1 ? 0.5 : index / (count - 1);
  const angle = startAngle + t * span;
  const jitterR = ringR * (index % 2 === 0 ? 1.0 : 0.86);
  const clampedR = clampNum(jitterR, 1.9, maxR - 0.5);
  return {
    x: round3(Math.cos(angle) * clampedR),
    z: round3(Math.sin(angle) * clampedR),
  };
}

export interface FencePostTransform {
  x: number;
  z: number;
  rotY: number;
  leanZ: number;
  heightScale: number;
}

export interface FenceRailTransform {
  x: number;
  z: number;
  rotY: number;
  length: number;
}

export interface PerimeterFenceLayout {
  posts: FencePostTransform[];
  rails: FenceRailTransform[];
}

/**
 * Computes instanced perimeter fence post & rail transforms anchored at `clearingRadius * 0.88`.
 * - `open_horizon`: 0 posts / 0 rails
 * - `partial_back`: gentle sketchbook arc along the rear horizon (~130 deg around -Z)
 * - `full_ring`: complete meadow ring around 360 deg with a subtle welcome opening in front
 */
export function computeFenceLayout(
  clearingRadius: number,
  style: PerimeterFenceStyle,
): PerimeterFenceLayout {
  if (style === 'open_horizon') {
    return { posts: [], rails: [] };
  }

  const safeR = clampClearingRadius(clearingRadius);
  const fenceR = safeR * WORLD_SPACE_DEFAULTS.FENCE_RADIUS_RATIO;

  // Center rear arc is -PI/2 (x=0, z=-fenceR)
  const arcStart = style === 'full_ring' ? Math.PI * 0.62 : -Math.PI * 0.86;
  const arcSpan = style === 'full_ring' ? Math.PI * 1.76 : Math.PI * 0.72;
  const arcLength = fenceR * arcSpan;

  // ~1.45m spacing between posts, clamped to our pre-allocated InstancedMesh pool
  const desiredPosts = Math.round(arcLength / 1.45) + 1;
  const postCount = clampNum(
    desiredPosts,
    style === 'full_ring' ? 14 : 6,
    WORLD_SPACE_DEFAULTS.FENCE_MAX_POSTS,
  );

  const posts: FencePostTransform[] = [];
  const rails: FenceRailTransform[] = [];

  for (let i = 0; i < postCount; i++) {
    const u = postCount <= 1 ? 0.5 : i / (postCount - 1);
    const theta = arcStart + u * arcSpan;
    const x = Math.cos(theta) * fenceR;
    const z = Math.sin(theta) * fenceR;
    // Tangent along perimeter
    const rotY = -theta;
    // Gentle hand-drawn crooked lean
    const leanZ = Math.sin(i * 2.17 + 0.5) * 0.055;
    const heightScale = 0.94 + Math.cos(i * 1.73) * 0.09;
    posts.push({
      x: round3(x),
      z: round3(z),
      rotY: round3(rotY),
      leanZ: round3(leanZ),
      heightScale: round3(heightScale),
    });

    if (i > 0) {
      const prev = posts[i - 1];
      const dx = x - prev.x;
      const dz = z - prev.z;
      const segLen = Math.hypot(dx, dz);
      rails.push({
        x: round3((prev.x + x) * 0.5),
        z: round3((prev.z + z) * 0.5),
        rotY: round3(-Math.atan2(dz, dx)),
        length: round3(segLen + 0.06),
      });
    }
  }

  return { posts, rails };
}

export interface AvoidFootprint {
  x: number;
  z: number;
  radius: number;
}

export interface MeadowGrassInstance {
  x: number;
  z: number;
  rotY: number;
  scale: number;
}

export interface MeadowFlowerInstance {
  x: number;
  z: number;
  rotY: number;
  scale: number;
  colorIndex: number;
}

export interface MeadowStoneInstance {
  x: number;
  z: number;
  rotY: number;
  scaleX: number;
  scaleZ: number;
}

export interface MeadowDetailLayout {
  grass: MeadowGrassInstance[];
  flowers: MeadowFlowerInstance[];
  stones: MeadowStoneInstance[];
}

function seededRand(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function isClearOfObstacles(
  x: number,
  z: number,
  avoidPoints: readonly AvoidFootprint[],
  extraPad: number,
): boolean {
  // Always keep center courtyard around Mi open
  if (x * x + z * z < 1.85 * 1.85) return false;
  // Keep front floor drawing canvas at (0, 2.35) completely clear
  const fdx = x - 0;
  const fdz = z - 2.35;
  if (fdx * fdx + fdz * fdz < 2.85 * 2.85) return false;

  for (let i = 0; i < avoidPoints.length; i++) {
    const a = avoidPoints[i];
    const r = a.radius + extraPad;
    const dx = x - a.x;
    const dz = z - a.z;
    if (dx * dx + dz * dz < r * r) return false;
  }
  return true;
}

/**
 * Deterministic organic placement of instanced grass tufts, pastel wildflowers,
 * and flat stepping stones across `clearingRadius`, avoiding Mi's center courtyard,
 * floor drawing mat, and active prop footprints.
 */
export function generateMeadowDetailInstances(
  clearingRadius: number,
  avoidPoints: readonly AvoidFootprint[],
  maxGrass = 240,
  maxFlowers = 140,
  maxStones = 64,
): MeadowDetailLayout {
  const safeR = clampClearingRadius(clearingRadius);
  const outerR = Math.max(3.2, safeR - 1.15);
  const innerR = 1.9;
  const rand = seededRand(8531);

  const grass: MeadowGrassInstance[] = [];
  const flowers: MeadowFlowerInstance[] = [];
  const stones: MeadowStoneInstance[] = [];

  // 1. Hand-drawn ink grass tufts (area-weighted radial distribution + gentle clusters)
  let attempts = 0;
  while (grass.length < maxGrass && attempts < maxGrass * 7) {
    attempts++;
    const u = Math.sqrt(rand());
    const r = innerR + u * (outerR - innerR);
    const theta = rand() * Math.PI * 2;
    const x = Math.cos(theta) * r;
    const z = Math.sin(theta) * r;
    if (!isClearOfObstacles(x, z, avoidPoints, 0.48)) continue;
    grass.push({
      x: round3(x),
      z: round3(z),
      rotY: round3(rand() * Math.PI * 2),
      scale: round3(0.72 + rand() * 0.62),
    });
  }

  // 2. Tiny pastel wildflowers (often clustered softly around mid/outer meadow)
  attempts = 0;
  while (flowers.length < maxFlowers && attempts < maxFlowers * 7) {
    attempts++;
    const u = Math.pow(rand(), 0.45);
    const r = Math.min(outerR, innerR + 0.5 + u * Math.max(0.8, outerR - innerR - 0.5));
    const theta = rand() * Math.PI * 2;
    const x = Math.cos(theta) * r;
    const z = Math.sin(theta) * r;
    if (!isClearOfObstacles(x, z, avoidPoints, 0.55)) continue;
    flowers.push({
      x: round3(x),
      z: round3(z),
      rotY: round3(rand() * Math.PI * 2),
      scale: round3(0.75 + rand() * 0.55),
      colorIndex: Math.floor(rand() * 5),
    });
  }

  // 3. Subtle flat sketchbook stepping stones (winding path feel + scattered accents)
  attempts = 0;
  while (stones.length < maxStones && attempts < maxStones * 8) {
    attempts++;
    const u = Math.sqrt(rand());
    const r = innerR + 0.35 + u * Math.max(0.5, outerR - innerR - 0.7);
    const theta = rand() * Math.PI * 2;
    const x = Math.cos(theta) * r;
    const z = Math.sin(theta) * r;
    if (!isClearOfObstacles(x, z, avoidPoints, 0.65)) continue;
    const baseS = 0.24 + rand() * 0.28;
    stones.push({
      x: round3(x),
      z: round3(z),
      rotY: round3(rand() * Math.PI * 2),
      scaleX: round3(baseS * (0.9 + rand() * 0.45)),
      scaleZ: round3(baseS * (0.75 + rand() * 0.4)),
    });
  }

  return { grass, flowers, stones };
}

/** Converts foliageDensity (0..100%) to active instance count capped to pool size */
export function resolveVisibleFoliageCount(
  densityPct: number,
  availableCount: number,
): number {
  if (availableCount <= 0) return 0;
  const pct = clampNum(densityPct, 0, 100) / 100;
  if (pct <= 0.001) return 0;
  return Math.min(availableCount, Math.max(1, Math.round(availableCount * pct)));
}
