/**
 * Raycast Visibility & Ghost-Object Guard (`raycastVisibility.ts`)
 * ----------------------------------------------------------------
 * Pure, zero-allocation helpers ensuring hidden/unmounted/ancestor-invisible
 * 3D objects (including disabled butterflies when `butterflyCount === 0` or
 * hidden built-in props from Ground Edit Mode) can NEVER be raycast-hit,
 * hovered, or hallucinated on empty-air taps.
 */

export interface VisibleNodeLike {
  visible: boolean;
  parent: VisibleNodeLike | null;
  userData?: Record<string, unknown>;
  type?: string;
}

/**
 * Walks up the full Three.js parent chain and returns `true` ONLY if the object
 * itself AND every ancestor in the scene graph has `visible === true`.
 *
 * Three.js `Raycaster.intersectObjects` still intersects meshes whose parent
 * group has `visible = false`, so every raycast hit and pointer handler must
 * verify ancestor visibility with this helper.
 */
export function isObjectActuallyVisible(
  obj: VisibleNodeLike | null | undefined,
): boolean {
  if (!obj) return false;
  let cur: VisibleNodeLike | null | undefined = obj;
  while (cur) {
    if (!cur.visible) return false;
    cur = cur.parent;
  }
  return true;
}

/**
 * Returns `true` if `obj` or any of its ancestors is tagged as a butterfly mesh
 * (`userData.isButterfly === true`).
 */
export function isButterflyObject(
  obj: VisibleNodeLike | null | undefined,
): boolean {
  let cur: VisibleNodeLike | null | undefined = obj;
  while (cur) {
    if (cur.userData?.isButterfly === true) return true;
    cur = cur.parent;
  }
  return false;
}

/**
 * Canonical single source of truth for how many butterflies actually exist
 * in the 3D clearing right now. Returns `0` whenever either `ambientLife` is
 * toggled OFF or the tuned `butterflyCount` slider is `<= 0`.
 */
export function getEffectiveButterflyCount(
  tuneButterflyCount: number,
  ambientLife: boolean,
): number {
  if (!ambientLife) return 0;
  if (!Number.isFinite(tuneButterflyCount) || tuneButterflyCount <= 0) return 0;
  return Math.min(12, Math.max(0, Math.round(tuneButterflyCount)));
}

export interface RaycastHitLike {
  object: VisibleNodeLike;
}

/**
 * Filters a Three.js raycast hit list so invisible meshes, hidden ancestors,
 * visual helpers, and disabled butterflies are completely excluded.
 */
export function filterVisibleRaycastHits<T extends RaycastHitLike>(
  hits: readonly T[],
  opts: { allowButterflies: boolean; skipSprites?: boolean },
): T[] {
  const out: T[] = [];
  for (let i = 0; i < hits.length; i++) {
    const h = hits[i];
    const obj = h.object;
    if (!isObjectActuallyVisible(obj)) continue;
    if (opts.skipSprites && obj.type === 'Sprite') continue;
    if (obj.userData?.isVisualHelper === true) continue;
    if (!opts.allowButterflies && isButterflyObject(obj)) continue;
    out.push(h);
  }
  return out;
}

const SKY_TAP_WHISPERS: Record<
  'daylight' | 'overcast' | 'night' | 'rain' | 'dream',
  readonly string[]
> = {
  daylight: [
    '...quiet paper sky.',
    '...soft clouds drifting.',
    '...warm sun up there.',
    '...gentle breeze overhead.',
    '...wide clear sky today.',
  ],
  overcast: [
    '...soft grey clouds.',
    '...quiet misty sky.',
    '...cool pale light up there.',
    '...calm overcast hush.',
    '...hazy paper ceiling.',
  ],
  night: [
    '...faint stars blinking.',
    '...crescent moon is watching.',
    '...quiet dusk overhead.',
    '...deep ink sky tonight.',
    '...cool evening air.',
  ],
  rain: [
    '...tiny pencil raindrops.',
    '...soft drizzle from above.',
    '...cool rain clouds drifting.',
    '...quiet patter in the air.',
    '...silver drops falling.',
  ],
  dream: [
    '...pastel clouds floating by.',
    '...dreamy soft sky.',
    '...cotton-paper horizon.',
    '...quiet lavender light.',
    '...drifting somewhere gentle.',
  ],
};

/**
 * Picks a quiet, storybook sky/weather-matched whisper for an empty-sky tap.
 * Guaranteed NEVER to mention butterflies.
 */
export function pickSkyTapWhisper(opts: {
  skyPreset: string;
  weather: string;
  timeOfDay: string;
  seed?: number;
}): string {
  let bucket: keyof typeof SKY_TAP_WHISPERS = 'daylight';
  if (opts.weather === 'drizzle') {
    bucket = 'rain';
  } else if (opts.skyPreset === 'night' || opts.timeOfDay === 'twilight') {
    bucket = 'night';
  } else if (opts.skyPreset === 'dream') {
    bucket = 'dream';
  } else if (opts.skyPreset === 'overcast' || opts.timeOfDay === 'morning') {
    bucket = 'overcast';
  } else {
    bucket = 'daylight';
  }
  const pool = SKY_TAP_WHISPERS[bucket];
  const rawSeed = typeof opts.seed === 'number' && Number.isFinite(opts.seed)
    ? Math.abs(Math.floor(opts.seed))
    : Math.floor(Math.random() * pool.length);
  return pool[rawSeed % pool.length];
}
