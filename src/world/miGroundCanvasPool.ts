/**
 * Whole-Meadow Pooled Ground Sketch Manager (`miGroundCanvasPool.ts`)
 *
 * Manages up to 8 reusable 512x512 ground-ink patches scattered anywhere across
 * Mi's 30m sketchbook meadow. Both Mi and the user can pick fresh spots without
 * overwriting one fixed center patch, and when all 8 slots fill up the oldest
 * patch gently fades out and recycles its canvas/texture cleanly (zero leaks).
 */

export const MAX_GROUND_SKETCH_PATCHES = 8;
export const GROUND_PATCH_WORLD_SIZE = 2.6;
export const GROUND_PATCH_CANVAS_PX = 512;
export const DEFAULT_GROUND_PATCH_POS: readonly [number, number] = [0, 2.35];

export type GroundPatchOwner = 'user' | 'mi' | 'shared';

export interface MeadowObstacleFootprint {
  x: number;
  z: number;
  radius: number;
}

export interface GroundPatchSlot {
  slotIndex: number;
  id: number;
  active: boolean;
  x: number;
  z: number;
  size: number;
  owner: GroundPatchOwner;
  label: string | null;
  hasInk: boolean;
  createdAt: number;
  updatedAt: number;
  lastUserDrawAt: number;
  fadingOut: boolean;
  fadeOutAlpha: number;
}

export interface PickSketchSpotOptions {
  clearingRadius: number;
  obstacles: ReadonlyArray<MeadowObstacleFootprint>;
  existingPatches: ReadonlyArray<Pick<GroundPatchSlot, 'x' | 'z' | 'active'>>;
  preferNear?: readonly [number, number] | null;
  seed?: number;
  minRadius?: number;
  maxRadius?: number;
  patchSize?: number;
  forceFresh?: boolean;
}

export interface PickedSketchSpot {
  x: number;
  z: number;
  reusedExistingIndex: number | null;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

/**
 * Checks whether a candidate `(x, z)` is safely clear of all obstacles and
 * optionally clear of existing active sketch patches.
 */
function isSpotClear(
  x: number,
  z: number,
  obstacles: ReadonlyArray<MeadowObstacleFootprint>,
  existingPatches: ReadonlyArray<Pick<GroundPatchSlot, 'x' | 'z' | 'active'>>,
  minPatchSeparation: number,
  obstacleMargin: number,
): boolean {
  for (const obs of obstacles) {
    const dist = Math.hypot(x - obs.x, z - obs.z);
    if (dist < obs.radius + obstacleMargin) {
      return false;
    }
  }
  for (const patch of existingPatches) {
    if (!patch.active) continue;
    const dist = Math.hypot(x - patch.x, z - patch.z);
    if (dist < minPatchSeparation) {
      return false;
    }
  }
  return true;
}

/**
 * Pure deterministic meadow spot picker.
 * - If `preferNear` is provided (e.g. user tapped "Draw Here" or tapped meadow ground in draw mode),
 *   either focuses an existing active patch right under that point or picks the closest clear spot nearby.
 * - Otherwise picks a fresh, uncrowded scenic spot anywhere within `[2.5m, min(22m, clearingRadius - 2.4)]`.
 */
export function pickFreshMeadowSketchSpot(options: PickSketchSpotOptions): PickedSketchSpot {
  const safeClearing = clamp(
    Number.isFinite(options.clearingRadius) ? options.clearingRadius : 30.0,
    6.0,
    40.0,
  );
  const patchSize = options.patchSize ?? GROUND_PATCH_WORLD_SIZE;
  const minR = Math.max(1.2, Math.min(options.minRadius ?? 2.5, safeClearing * 0.35));
  const maxR = Math.max(
    minR + 0.6,
    Math.min(options.maxRadius ?? 22.0, safeClearing - Math.max(2.0, patchSize * 0.78)),
  );
  const seed = Math.abs(Math.floor(options.seed ?? 1));
  const obstacleMargin = Math.max(0.85, patchSize * 0.44);
  const minPatchSep = Math.max(2.4, patchSize * 1.08);

  const clampToMeadow = (rawX: number, rawZ: number): [number, number] => {
    const d = Math.hypot(rawX, rawZ);
    if (d > maxR && d > 1e-4) {
      return [round2((rawX / d) * maxR), round2((rawZ / d) * maxR)];
    }
    if (d < 0.01) {
      return [0, round2(Math.min(maxR, Math.max(minR, 2.35)))];
    }
    return [round2(rawX), round2(rawZ)];
  };

  // Mode A: Prefer near a specific target (Avatar "Draw Here" or user ground click)
  if (options.preferNear) {
    const [px, pz] = clampToMeadow(options.preferNear[0], options.preferNear[1]);

    // Check if an existing active patch is already right here (unless caller explicitly requested a fresh non-overlapping spot)
    if (!options.forceFresh) {
      for (let i = 0; i < options.existingPatches.length; i++) {
        const p = options.existingPatches[i];
        if (!p.active) continue;
        if (Math.hypot(px - p.x, pz - p.z) <= patchSize * 0.48) {
          return { x: p.x, z: p.z, reusedExistingIndex: i };
        }
      }
    }

    // Try exact target first, then expanding concentric ring around preferNear
    const radii = [0, 1.15, 1.85, 2.6, 3.4, 4.4, 5.4];
    for (const r of radii) {
      const steps = r === 0 ? 1 : 10;
      for (let k = 0; k < steps; k++) {
        const ang = (k / steps) * Math.PI * 2 + (seed % 7) * 0.43;
        const [cx, cz] = clampToMeadow(px + Math.cos(ang) * r, pz + Math.sin(ang) * r);
        if (isSpotClear(cx, cz, options.obstacles, options.existingPatches, minPatchSep, obstacleMargin)) {
          return { x: cx, z: cz, reusedExistingIndex: null };
        }
      }
    }

    // Relaxed fallback avoiding only obstacles
    for (const r of [0, 1.4, 2.3, 3.2]) {
      for (let k = 0; k < 8; k++) {
        const ang = (k / 8) * Math.PI * 2;
        const [cx, cz] = clampToMeadow(px + Math.cos(ang) * r, pz + Math.sin(ang) * r);
        if (isSpotClear(cx, cz, options.obstacles, [], 0, obstacleMargin * 0.72)) {
          return { x: cx, z: cz, reusedExistingIndex: null };
        }
      }
    }
    return { x: px, z: pz, reusedExistingIndex: null };
  }

  // Mode B: Whole-meadow exploration (Mi picking a fresh scenic drawing patch across 2.5m..22m)
  const goldenAngle = 2.399963229728653;
  const candidateCount = 64;
  let bestSpot: [number, number] | null = null;
  let bestScore = -Infinity;

  for (let i = 0; i < candidateCount; i++) {
    const idx = i + seed * 5;
    const t = ((idx * 0.38196601125) % 1 + 1) % 1; // low-discrepancy radial distribution
    // Skew gently so Mi visits inner, mid, and outer meadow patches naturally
    const radius = minR + Math.sqrt(t) * (maxR - minR);
    const angle = idx * goldenAngle + 0.52;
    const cx = round2(Math.cos(angle) * radius);
    const cz = round2(Math.sin(angle) * radius);

    if (!isSpotClear(cx, cz, options.obstacles, options.existingPatches, minPatchSep, obstacleMargin)) {
      continue;
    }

    // Score prefers spots nicely spaced from existing patches and well inside the meadow
    let nearestExisting = 14.0;
    for (const p of options.existingPatches) {
      if (!p.active) continue;
      const d = Math.hypot(cx - p.x, cz - p.z);
      if (d < nearestExisting) nearestExisting = d;
    }
    const edgeComfort = Math.min(1, (maxR - radius) / 3.0);
    const score = Math.min(nearestExisting, 9.5) + edgeComfort * 1.4;
    if (score > bestScore) {
      bestScore = score;
      bestSpot = [cx, cz];
    }
  }

  if (bestSpot) {
    return { x: bestSpot[0], z: bestSpot[1], reusedExistingIndex: null };
  }

  // Guaranteed clear fallback avoiding obstacles while maximizing distance from existing patches
  let fallbackSpot: [number, number] | null = null;
  let fallbackBestDist = -1;
  for (let i = 0; i < 40; i++) {
    const ang = (i / 40) * Math.PI * 2 + seed * 0.7;
    const rad = minR + ((i % 5) / 4) * (maxR - minR) * 0.85;
    const cx = round2(Math.cos(ang) * rad);
    const cz = round2(Math.sin(ang) * rad);
    if (!isSpotClear(cx, cz, options.obstacles, [], 0, obstacleMargin * 0.65)) {
      continue;
    }
    let nearestExisting = 99;
    for (const p of options.existingPatches) {
      if (!p.active) continue;
      const d = Math.hypot(cx - p.x, cz - p.z);
      if (d < nearestExisting) nearestExisting = d;
    }
    if (nearestExisting > fallbackBestDist) {
      fallbackBestDist = nearestExisting;
      fallbackSpot = [cx, cz];
    }
  }
  if (fallbackSpot) {
    return { x: fallbackSpot[0], z: fallbackSpot[1], reusedExistingIndex: null };
  }

  return {
    x: DEFAULT_GROUND_PATCH_POS[0],
    z: round2(Math.min(maxR, DEFAULT_GROUND_PATCH_POS[1])),
    reusedExistingIndex: null,
  };
}

/**
 * Selects which pool slot (0..7) should be allocated next:
 * 1. First free inactive slot
 * 2. Otherwise the oldest active slot (preferring non-recently-user-drawn patches)
 */
export function selectGroundPatchSlotIndex(
  slots: ReadonlyArray<GroundPatchSlot>,
  nowMs: number,
  userProtectWindowMs = 60_000,
): { slotIndex: number; evictedOldest: boolean } {
  for (let i = 0; i < slots.length; i++) {
    if (!slots[i].active && !slots[i].fadingOut) {
      return { slotIndex: i, evictedOldest: false };
    }
  }

  let bestIdx = 0;
  let bestKey = Number.POSITIVE_INFINITY;
  for (let i = 0; i < slots.length; i++) {
    const s = slots[i];
    const recentlyDrawnByUser = s.lastUserDrawAt > 0 && nowMs - s.lastUserDrawAt < userProtectWindowMs;
    // Penalize evicting a fresh user sketch unless every slot was recently drawn by the user
    const priorityKey = s.updatedAt + (recentlyDrawnByUser ? 1_000_000_000 : 0);
    if (priorityKey < bestKey) {
      bestKey = priorityKey;
      bestIdx = i;
    }
  }
  return { slotIndex: bestIdx, evictedOldest: true };
}

/**
 * Maps normalized [0..1, 0..1] coordinates on a ground sketch patch to 3D world space.
 */
export function groundPatchNormToWorld(
  patch: Pick<GroundPatchSlot, 'x' | 'z' | 'size'>,
  nx: number,
  ny: number,
): [number, number, number] {
  const u = clamp(nx, 0, 1);
  const v = clamp(ny, 0, 1);
  return [
    patch.x + (u - 0.5) * patch.size,
    0.08,
    patch.z + (v - 0.5) * patch.size,
  ];
}

/**
 * Computes a comfortable standing position right at the rim of a ground sketch patch
 * facing its center so Mi (or an avatar) can sketch cleanly without stepping on the ink.
 */
export function computeGroundPatchStandPoint(
  patch: Pick<GroundPatchSlot, 'x' | 'z' | 'size'>,
  fromX: number,
  fromZ: number,
): { standX: number; standZ: number; lookAt: [number, number, number] } {
  const dx = fromX - patch.x;
  const dz = fromZ - patch.z;
  const dist = Math.hypot(dx, dz);
  const rimDist = patch.size * 0.5 + 0.52;
  const dirX = dist > 0.05 ? dx / dist : 0;
  const dirZ = dist > 0.05 ? dz / dist : -1;
  return {
    standX: round2(patch.x + dirX * rimDist),
    standZ: round2(patch.z + dirZ * rimDist),
    lookAt: [patch.x, 0.06, patch.z],
  };
}

export interface GroundPatchPoolSnapshot {
  slots: readonly GroundPatchSlot[];
  activeSlotIndex: number;
  activeCount: number;
  version: number;
}

type PoolListener = () => void;
type SlotRecycleListener = (slotIndex: number, mode: 'fade_and_clear' | 'clear_now') => void;

function createInitialSlots(): GroundPatchSlot[] {
  const now = Date.now();
  const list: GroundPatchSlot[] = [];
  for (let i = 0; i < MAX_GROUND_SKETCH_PATCHES; i++) {
    list.push({
      slotIndex: i,
      id: i + 1,
      active: i === 0,
      x: DEFAULT_GROUND_PATCH_POS[0],
      z: DEFAULT_GROUND_PATCH_POS[1],
      size: GROUND_PATCH_WORLD_SIZE,
      owner: 'shared',
      label: null,
      hasInk: false,
      createdAt: i === 0 ? now : 0,
      updatedAt: i === 0 ? now : 0,
      lastUserDrawAt: 0,
      fadingOut: false,
      fadeOutAlpha: i === 0 ? 1 : 0,
    });
  }
  return list;
}

class GroundPatchPoolStore {
  private slots: GroundPatchSlot[] = createInitialSlots();
  private activeSlotIndex = 0;
  private nextPatchId = MAX_GROUND_SKETCH_PATCHES + 1;
  private version = 1;
  private spotSeed = 1;
  private listeners = new Set<PoolListener>();
  private recycleListeners = new Set<SlotRecycleListener>();
  private snapshot: GroundPatchPoolSnapshot;

  constructor() {
    this.snapshot = this.buildSnapshot();
  }

  private buildSnapshot(): GroundPatchPoolSnapshot {
    let activeCount = 0;
    for (const s of this.slots) {
      if (s.active) activeCount += 1;
    }
    return {
      slots: this.slots.map((s) => ({ ...s })),
      activeSlotIndex: this.activeSlotIndex,
      activeCount,
      version: this.version,
    };
  }

  private emit(): void {
    this.version += 1;
    this.snapshot = this.buildSnapshot();
    for (const fn of this.listeners) fn();
  }

  public subscribe = (fn: PoolListener): (() => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };

  public onSlotRecycle(fn: SlotRecycleListener): () => void {
    this.recycleListeners.add(fn);
    return () => this.recycleListeners.delete(fn);
  }

  public getSnapshot = (): GroundPatchPoolSnapshot => this.snapshot;

  public getActivePatch(): GroundPatchSlot {
    return this.slots[this.activeSlotIndex] ?? this.slots[0];
  }

  public getSlot(slotIndex: number): GroundPatchSlot | null {
    return this.slots[slotIndex] ?? null;
  }

  public focusSlot(slotIndex: number): GroundPatchSlot {
    const clamped = clamp(Math.floor(slotIndex), 0, MAX_GROUND_SKETCH_PATCHES - 1);
    const slot = this.slots[clamped];
    slot.active = true;
    slot.fadingOut = false;
    slot.fadeOutAlpha = 1;
    slot.updatedAt = Date.now();
    this.activeSlotIndex = clamped;
    this.emit();
    return slot;
  }

  /**
   * Allocates a fresh ground sketch patch at `(x, z)` (or reuses an existing active patch if
   * `reuseIfWithin` matches). If all 8 slots are occupied, recycles the oldest slot cleanly.
   */
  public allocatePatchAt(opts: {
    x: number;
    z: number;
    owner: GroundPatchOwner;
    label?: string | null;
    reuseIfWithin?: number;
    forceFresh?: boolean;
  }): { slot: GroundPatchSlot; evictedOldest: boolean } {
    const now = Date.now();
    const reuseDist = opts.forceFresh ? 0 : (opts.reuseIfWithin ?? GROUND_PATCH_WORLD_SIZE * 0.45);

    // If an active patch is already right at `(x, z)`, focus it seamlessly
    if (reuseDist > 0) {
      for (let i = 0; i < this.slots.length; i++) {
        const s = this.slots[i];
        if (!s.active) continue;
        if (Math.hypot(opts.x - s.x, opts.z - s.z) <= reuseDist) {
          s.updatedAt = now;
          if (opts.label) s.label = opts.label;
          if (opts.owner === 'user') s.lastUserDrawAt = now;
          this.activeSlotIndex = i;
          this.emit();
          return { slot: s, evictedOldest: false };
        }
      }
    }

    // Reuse slot 0 if it's currently blank (no ink yet) so the very first draw moves cleanly without wasting a slot
    const slot0 = this.slots[0];
    if (slot0.active && !slot0.hasInk && this.snapshot.activeCount === 1) {
      slot0.x = round2(opts.x);
      slot0.z = round2(opts.z);
      slot0.owner = opts.owner;
      slot0.label = opts.label ?? null;
      slot0.createdAt = now;
      slot0.updatedAt = now;
      slot0.lastUserDrawAt = opts.owner === 'user' ? now : 0;
      slot0.fadingOut = false;
      slot0.fadeOutAlpha = 1;
      this.activeSlotIndex = 0;
      this.emit();
      return { slot: slot0, evictedOldest: false };
    }

    const { slotIndex, evictedOldest } = selectGroundPatchSlotIndex(this.slots, now);
    const target = this.slots[slotIndex];

    // Notify FloorCanvas to clear/recycle the underlying HTMLCanvasElement & CanvasTexture
    for (const fn of this.recycleListeners) {
      fn(slotIndex, evictedOldest ? 'fade_and_clear' : 'clear_now');
    }

    target.id = this.nextPatchId++;
    target.active = true;
    target.x = round2(opts.x);
    target.z = round2(opts.z);
    target.size = GROUND_PATCH_WORLD_SIZE;
    target.owner = opts.owner;
    target.label = opts.label ?? null;
    target.hasInk = false;
    target.createdAt = now;
    target.updatedAt = now;
    target.lastUserDrawAt = opts.owner === 'user' ? now : 0;
    target.fadingOut = false;
    target.fadeOutAlpha = 1;

    this.activeSlotIndex = slotIndex;
    this.emit();
    return { slot: target, evictedOldest };
  }

  /**
   * High-level convenience: picks a fresh clear meadow spot (optionally near `preferNear`)
   * and allocates or focuses a pooled patch right there.
   */
  public spawnFreshMeadowPatch(opts: {
    clearingRadius: number;
    obstacles: ReadonlyArray<MeadowObstacleFootprint>;
    owner: GroundPatchOwner;
    preferNear?: readonly [number, number] | null;
    label?: string | null;
    forceFresh?: boolean;
  }): { slot: GroundPatchSlot; evictedOldest: boolean } {
    this.spotSeed += 1;
    const picked = pickFreshMeadowSketchSpot({
      clearingRadius: opts.clearingRadius,
      obstacles: opts.obstacles,
      existingPatches: this.slots,
      preferNear: opts.preferNear,
      seed: this.spotSeed,
      forceFresh: opts.forceFresh,
    });
    if (picked.reusedExistingIndex !== null && !opts.forceFresh) {
      return { slot: this.focusSlot(picked.reusedExistingIndex), evictedOldest: false };
    }
    return this.allocatePatchAt({
      x: picked.x,
      z: picked.z,
      owner: opts.owner,
      label: opts.label,
      forceFresh: opts.forceFresh,
    });
  }

  public markSlotInked(
    slotIndex: number,
    hasInk: boolean,
    byUser = false,
    label?: string | null,
  ): void {
    const slot = this.slots[slotIndex];
    if (!slot) return;
    const now = Date.now();
    const changed = slot.hasInk !== hasInk || (label !== undefined && slot.label !== label);
    slot.hasInk = hasInk;
    slot.updatedAt = now;
    if (byUser && hasInk) {
      slot.lastUserDrawAt = now;
      if (slot.owner === 'mi') slot.owner = 'shared';
    }
    if (label !== undefined) {
      slot.label = label;
    }
    if (changed) {
      this.emit();
    }
  }

  public getInkedPatches(): GroundPatchSlot[] {
    return this.slots.filter((s) => s.active && s.hasInk);
  }

  /**
   * Picks a scattered inked patch in the meadow for Mi to walk over and admire!
   */
  public pickPatchToAdmire(miX: number, miZ: number): GroundPatchSlot | null {
    const inked = this.getInkedPatches();
    if (inked.length === 0) return null;
    // Prefer patches at least 1.5m away so Mi visibly strolls over to look at them
    const away = inked.filter((p) => Math.hypot(p.x - miX, p.z - miZ) >= 1.5);
    const pool = away.length > 0 ? away : inked;
    return pool[Math.floor(Math.random() * pool.length)] ?? null;
  }

  public resetAll(): void {
    this.slots = createInitialSlots();
    this.activeSlotIndex = 0;
    this.spotSeed = 1;
    for (let i = 0; i < MAX_GROUND_SKETCH_PATCHES; i++) {
      for (const fn of this.recycleListeners) fn(i, 'clear_now');
    }
    this.emit();
  }
}

export const groundPatchPoolStore = new GroundPatchPoolStore();
