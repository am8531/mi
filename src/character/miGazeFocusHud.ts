import { useEffect, useState } from 'react';
import type { LiveGazeSourceKind } from '../types';
import { worldStore } from '../store/worldStore';
import {
  carouselLiveRef,
  carouselStore,
  type CarouselEra,
  type CarouselSeason,
} from '../store/carouselStore';
import { miWorldModel, type WorldObjectPerception } from '../brain/miWorldModel';
import { miFirstPersonVision } from '../brain/miFirstPersonVision';
import { userAvatarState } from './userAvatarState';
import { miConfigRef } from '../config/miTuneConfig';
import { getEffectiveButterflyCount } from '../scene/raycastVisibility';

export type GazeFocusCategory =
  | 'user'
  | 'prop'
  | 'creature'
  | 'drawing'
  | 'world'
  | 'rest';

export interface LiveGazeFocusState {
  /** Short crisp verb describing how she is attending right now */
  verb: 'looking at' | 'focusing on' | 'glancing at' | 'watching' | 'resting';
  /** Human-readable name of the person, object, or direction she is looking at */
  label: string;
  /** Semantic category used for accent tint / icon selection */
  category: GazeFocusCategory;
  /** True when she is actively locked on a specific target rather than ambiently scanning */
  locked: boolean;
}

export interface GazeFocusResolverInput {
  gazeSource: LiveGazeSourceKind;
  gazePoint: [number, number, number];
  miPos: [number, number, number];
  headYawRad: number;
  isMoving: boolean;
  isDrawing: boolean;
  drawingCanvas: 'floor' | 'easel' | null;
  isWatchingDrawing: boolean;
  isNapping: boolean;
  isWindingCarousel: boolean;
  isSwingingNet: boolean;
  heldProp?: string;
  butterflyPerchOnMi: 'none' | 'hat' | 'hand';
  butterfliesPresent: boolean;
  focusTargetLabel: string | null;
  focusTargetAgeMs: number;
  focusTargetDistM?: number;
  cameraFocusMode: string;
  carouselEnabled: boolean;
  carouselEra: CarouselEra;
  carouselSeason?: CarouselSeason;
  carouselTwilight?: boolean;
  shootingStarActive?: boolean;
  userAvatarActive: boolean;
  userAvatarFirstPerson: boolean;
  visionPrimaryFocusLabel: string | null;
  visionPrimaryFocusAgeMs: number;
  perceivedObjects: ReadonlyArray<
    Pick<
      WorldObjectPerception,
      'id' | 'canonicalName' | 'taughtNickname' | 'category' | 'position' | 'distance' | 'relativeDir'
    >
  >;
}

function cleanFocusLabel(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/^the\s+/i, '')
    .replace(/\s+/g, ' ');
}

function pickBestObjectNearGaze(
  gazePoint: [number, number, number],
  miPos: [number, number, number],
  headYawRad: number,
  perceived: GazeFocusResolverInput['perceivedObjects'],
  butterfliesPresent: boolean,
): { label: string; category: GazeFocusCategory } | null {
  const [gx, gy, gz] = gazePoint;
  const [mx, , mz] = miPos;
  const fwdX = Math.sin(headYawRad);
  const fwdZ = Math.cos(headYawRad);

  let bestScore = Infinity;
  let bestObj: GazeFocusResolverInput['perceivedObjects'][number] | null = null;

  for (let i = 0; i < perceived.length; i++) {
    const obj = perceived[i];
    if (obj.category === 'sky') continue;
    if (!butterfliesPresent && obj.id === 'butterflies') continue;

    const [ox, oy, oz] = obj.position;
    const distToGaze = Math.hypot(ox - gx, (oy - gy) * 0.65, oz - gz);

    // Also compute angular alignment from Mi's head ray toward the object
    const dx = ox - mx;
    const dz = oz - mz;
    const planarDist = Math.hypot(dx, dz);
    let alignPenalty = 0.8;
    if (planarDist > 0.08) {
      const cosAng = (dx * fwdX + dz * fwdZ) / planarDist;
      if (cosAng < 0.35 && distToGaze > 1.05) {
        // Object is behind/far to the side of her actual head gaze ray
        continue;
      }
      alignPenalty = (1 - Math.max(-1, Math.min(1, cosAng))) * 2.4;
    }

    const score = distToGaze + alignPenalty * 0.45 + obj.distance * 0.06;
    if (score < bestScore && (distToGaze <= 2.35 || (alignPenalty < 0.25 && obj.distance <= 6.2))) {
      bestScore = score;
      bestObj = obj;
    }
  }

  if (!bestObj) return null;
  const rawName = bestObj.taughtNickname || bestObj.canonicalName;
  const cat: GazeFocusCategory =
    bestObj.category === 'creature'
      ? 'creature'
      : bestObj.category === 'drawing'
        ? 'drawing'
        : 'prop';
  return {
    label: cleanFocusLabel(rawName),
    category: cat,
  };
}

/**
 * Pure, deterministic resolver that maps Yumi's exact live 3D head/eye gaze state
 * into a concise human-readable HUD descriptor (`verb` + `label` + `category`).
 */
export function resolveLiveGazeFocus(input: GazeFocusResolverInput): LiveGazeFocusState {
  // 1. Explicit embodied / high-priority focus states
  if (input.isNapping || input.gazeSource === 'nap') {
    return { verb: 'resting', label: 'eyes closed', category: 'rest', locked: false };
  }

  if (input.gazeSource === 'pout_away') {
    return { verb: 'looking at', label: 'away (pouting)', category: 'world', locked: true };
  }

  if (input.gazeSource === 'hug') {
    return { verb: 'looking at', label: 'you (hugging)', category: 'user', locked: true };
  }

  if (input.isDrawing || input.gazeSource === 'drawing') {
    return {
      verb: 'focusing on',
      label: input.drawingCanvas === 'easel' ? 'painting easel' : 'floor sketch',
      category: 'drawing',
      locked: true,
    };
  }

  if (input.isWindingCarousel || input.gazeSource === 'carousel') {
    return { verb: 'focusing on', label: 'mini carousel', category: 'prop', locked: true };
  }

  if (input.gazeSource === 'mail' || (input.heldProp === 'letter' && !input.isMoving)) {
    return { verb: 'focusing on', label: 'folded letter', category: 'prop', locked: true };
  }

  if (input.gazeSource === 'butterfly_perch' && input.butterfliesPresent) {
    return {
      verb: 'watching',
      label: input.butterflyPerchOnMi === 'hat' ? 'butterfly on hat' : 'butterfly on hand',
      category: 'creature',
      locked: true,
    };
  }

  if ((input.isSwingingNet || input.gazeSource === 'butterfly') && input.butterfliesPresent) {
    return { verb: 'watching', label: 'paper butterfly', category: 'creature', locked: true };
  }

  if (input.gazeSource === 'user_avatar') {
    return {
      verb: 'looking at',
      label: input.userAvatarFirstPerson ? 'you (up close)' : 'your avatar',
      category: 'user',
      locked: true,
    };
  }

  if (input.gazeSource === 'user_camera') {
    return { verb: 'looking at', label: 'you', category: 'user', locked: true };
  }

  // 2. Explicit tapped/focused landmark or prop (expires cleanly after 8s or once she walks far away)
  if (
    input.focusTargetLabel &&
    (input.gazeSource === 'focus_target' ||
      input.cameraFocusMode === 'focus' ||
      (input.focusTargetAgeMs < 8_000 && (input.focusTargetDistM ?? 0) < 4.5))
  ) {
    const clean = cleanFocusLabel(input.focusTargetLabel);
    if (clean && (input.butterfliesPresent || !/butterfl/i.test(clean))) {
      return {
        verb: 'focusing on',
        label: clean,
        category: /easel|draw|sketch|floor/i.test(clean)
          ? 'drawing'
          : /butterfl/i.test(clean)
            ? 'creature'
            : 'prop',
        locked: true,
      };
    }
  }

  if (input.isWatchingDrawing) {
    return { verb: 'watching', label: 'your drawing', category: 'drawing', locked: true };
  }

  if (input.shootingStarActive) {
    return { verb: 'watching', label: 'shooting star', category: 'world', locked: true };
  }

  // 3. Sky / Snow / Petals / Leaves / Starry Twilight upward gaze
  if (input.gazePoint[1] >= 2.45) {
    const isTwilight = Boolean(input.carouselTwilight || input.carouselEra === 'twilight');
    const season = input.carouselSeason ?? (input.carouselEra === 'ep12_winter' ? 'winter' : undefined);
    const skyLabel =
      input.carouselEnabled && input.carouselEra === 'white_void'
        ? 'blank white sky'
        : input.carouselEnabled && isTwilight
          ? 'starry twilight sky'
          : input.carouselEnabled && season === 'spring'
            ? 'cherry petals'
            : input.carouselEnabled && season === 'summer'
              ? 'summer sky'
              : input.carouselEnabled && season === 'autumn'
                ? 'falling autumn leaves'
                : input.carouselEnabled && season === 'winter'
                  ? 'falling snow'
                  : 'hand-drawn sky';
    return {
      verb: 'looking at',
      label: skyLabel,
      category: 'world',
      locked: input.gazeSource === 'look_target',
    };
  }

  // 4. Match exact 3D gaze point + head ray against live egocentric 3D world objects
  const matched = pickBestObjectNearGaze(
    input.gazePoint,
    input.miPos,
    input.headYawRad,
    input.perceivedObjects,
    input.butterfliesPresent,
  );
  if (matched) {
    return {
      verb:
        input.gazeSource === 'look_target' || input.gazeSource === 'walk_dest'
          ? 'focusing on'
          : input.gazeSource === 'survey'
            ? 'glancing at'
            : 'looking at',
      label: matched.label,
      category: matched.category,
      locked: input.gazeSource === 'look_target' || input.gazeSource === 'walk_dest',
    };
  }

  // 5. Cursor tracking glance
  if (input.gazeSource === 'cursor') {
    return { verb: 'glancing at', label: 'your cursor', category: 'user', locked: false };
  }

  // 6. Fresh 1st-person vision retinal lock fallback (when available)
  if (
    input.visionPrimaryFocusLabel &&
    input.visionPrimaryFocusAgeMs < 6_000 &&
    (input.butterfliesPresent || !/butterfl/i.test(input.visionPrimaryFocusLabel))
  ) {
    const cleanVis = cleanFocusLabel(input.visionPrimaryFocusLabel);
    if (cleanVis && cleanVis !== 'clearing' && cleanVis !== 'paper clearing') {
      return {
        verb: 'looking at',
        label: cleanVis,
        category: 'prop',
        locked: false,
      };
    }
  }

  // 7. Grounded ambient fallback by era & movement
  if (input.carouselEnabled && input.carouselEra === 'white_void') {
    return { verb: 'looking at', label: 'white horizon', category: 'world', locked: false };
  }
  if (input.isMoving) {
    return { verb: 'looking at', label: 'path ahead', category: 'world', locked: false };
  }
  const seasonFallbackLabel =
    input.carouselSeason === 'spring'
      ? 'blossom meadow'
      : input.carouselSeason === 'summer'
        ? 'sunlit meadow'
        : input.carouselSeason === 'autumn'
          ? 'autumn clearing'
          : 'the snowy disc';
  return {
    verb: 'looking at',
    label: input.carouselEnabled ? seasonFallbackLabel : 'paper meadow',
    category: 'world',
    locked: false,
  };
}

/**
 * Reads live world, animation, vision, and carousel state once and resolves the current gaze HUD.
 */
export function readLiveGazeFocusSnapshot(): LiveGazeFocusState {
  const st = worldStore.getState();
  const anim = worldStore.anim;
  const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const vSnap = miFirstPersonVision.getSnapshot();
  const cs = carouselStore.getSnapshot();
  const butterfliesPresent =
    carouselLiveRef.enabled
      ? cs.era !== 'white_void'
      : getEffectiveButterflyCount(
          miConfigRef.current.world.butterflyCount,
          st.settings.ambientLife,
        ) > 0;

  return resolveLiveGazeFocus({
    gazeSource: anim.liveGazeSource,
    gazePoint: [anim.liveGazeWorldX, anim.liveGazeWorldY, anim.liveGazeWorldZ],
    miPos: anim.position,
    headYawRad: anim.liveGazeHeadYaw || anim.facingAngle,
    isMoving: anim.isMoving,
    isDrawing: anim.isDrawing,
    drawingCanvas: anim.drawingCanvas,
    isWatchingDrawing: anim.isWatchingDrawing,
    isNapping: anim.isNapping,
    isWindingCarousel: anim.isWindingCarousel,
    isSwingingNet: anim.isSwingingNet,
    heldProp: anim.heldProp,
    butterflyPerchOnMi: anim.butterflyPerchOnMi,
    butterfliesPresent,
    focusTargetLabel: anim.focusTarget?.label ?? null,
    focusTargetAgeMs: anim.focusTarget ? Math.max(0, now - anim.focusUpdatedAt) : Infinity,
    focusTargetDistM: anim.focusTarget
      ? Math.hypot(
          anim.focusTarget.position[0] - anim.position[0],
          anim.focusTarget.position[2] - anim.position[2],
        )
      : undefined,
    cameraFocusMode: st.cameraFocus,
    carouselEnabled: carouselLiveRef.enabled,
    carouselEra: cs.era,
    carouselSeason: cs.season,
    carouselTwilight: cs.twilightMode,
    shootingStarActive: carouselLiveRef.shootingStarActive,
    userAvatarActive: userAvatarState.active,
    userAvatarFirstPerson: st.cameraFocus === 'first_person',
    visionPrimaryFocusLabel: vSnap.primaryFocus?.label ?? null,
    visionPrimaryFocusAgeMs: vSnap.primaryFocus
      ? Math.max(0, Date.now() - vSnap.frameTimestamp)
      : Infinity,
    perceivedObjects: miWorldModel.getPerceivedObjects(),
  });
}

/**
 * Lightweight 4Hz React hook for rendering the top-right Focus/Gaze HUD with
 * shallow-equality diffing so React only re-renders when her gaze target actually changes.
 */
export function useLiveGazeFocus(enabled = true): LiveGazeFocusState {
  const [state, setState] = useState<LiveGazeFocusState>(() => readLiveGazeFocusSnapshot());

  useEffect(() => {
    if (!enabled) return;
    const sync = () => {
      const next = readLiveGazeFocusSnapshot();
      setState((prev) =>
        prev.verb === next.verb &&
        prev.label === next.label &&
        prev.category === next.category &&
        prev.locked === next.locked
          ? prev
          : next,
      );
    };
    sync();
    const timer = window.setInterval(sync, 250);
    return () => window.clearInterval(timer);
  }, [enabled]);

  return state;
}
