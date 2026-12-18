import { useSyncExternalStore } from 'react';
import type { AvatarHugPhase } from './avatarHugController';

export type SharedPropKind =
  | 'picnic'
  | 'bench'
  | 'easel'
  | 'chimes'
  | 'telescope'
  | 'carousel'
  | 'puddle'
  | 'ball'
  | null;

export type ActiveUserGesture =
  | 'idle'
  | 'wave'
  | 'sit'
  | 'clap'
  | 'nod'
  | 'spin'
  | 'beckon'
  | 'hug';

export interface UserAvatarPresenceSnapshot {
  active: boolean;
  distanceToMi: number;
  isUserMoving: boolean;
  isUserSitting: boolean;
  isMiSitting: boolean;
  isMiMoving: boolean;
  isFirstPerson: boolean;
  isUserLookingAtMi: boolean;
  isMiLookingAtUser: boolean;
  activeUserGesture: ActiveUserGesture;
  hugPhase: AvatarHugPhase;
  hugHudLabel: string;
  sharedPropNearby: SharedPropKind;
  followMeActive: boolean;
  isMiDrawing: boolean;
  isNightSky: boolean;
  recentHugCount: number;
  lastHugAtMs: number;
  updatedAtMs: number;
}

export interface SocialThoughtMoodContext {
  grudgeScore?: number;
  shyness?: number;
  isListening?: boolean;
  isPlayingBallWithUser?: boolean;
}

export interface ResolvedSocialThought {
  label: string;
  category: 'hug' | 'gaze' | 'walk' | 'shared' | 'gesture';
}

export const INITIAL_USER_AVATAR_PRESENCE: UserAvatarPresenceSnapshot = {
  active: false,
  distanceToMi: 99,
  isUserMoving: false,
  isUserSitting: false,
  isMiSitting: false,
  isMiMoving: false,
  isFirstPerson: false,
  isUserLookingAtMi: false,
  isMiLookingAtUser: false,
  activeUserGesture: 'idle',
  hugPhase: 'none',
  hugHudLabel: '',
  sharedPropNearby: null,
  followMeActive: false,
  isMiDrawing: false,
  isNightSky: false,
  recentHugCount: 0,
  lastHugAtMs: 0,
  updatedAtMs: 0,
};

/**
 * Compute normalized dot-product alignment between a character's forward yaw
 * and the direction toward a target position (1 = looking dead-on, 0 = 90deg side).
 */
export function computeFacingDot(
  fromX: number,
  fromZ: number,
  facingYaw: number,
  targetX: number,
  targetZ: number,
): number {
  const dx = targetX - fromX;
  const dz = targetZ - fromZ;
  const dist = Math.hypot(dx, dz);
  if (dist < 0.001) return 1;
  const fx = Math.sin(facingYaw);
  const fz = Math.cos(facingYaw);
  return (fx * dx + fz * dz) / dist;
}

export interface PresenceComputeInput {
  avatarActive: boolean;
  avatarX: number;
  avatarZ: number;
  avatarFacingYaw: number;
  avatarSpeed: number;
  isUserSitting: boolean;
  isFirstPerson: boolean;
  fpYaw: number;
  miX: number;
  miZ: number;
  miFacingYaw: number;
  miGazeAtUser: boolean;
  isMiSitting: boolean;
  isMiMoving: boolean;
  activeUserGesture: ActiveUserGesture;
  hugPhase: AvatarHugPhase;
  hugHudLabel: string;
  sharedPropNearby: SharedPropKind;
  followMeActive: boolean;
  isMiDrawing: boolean;
  isNightSky: boolean;
  recentHugCount: number;
  lastHugAtMs: number;
  nowMs: number;
}

export function computeUserAvatarPresenceSnapshot(
  input: PresenceComputeInput,
): UserAvatarPresenceSnapshot {
  if (!input.avatarActive) {
    return {
      ...INITIAL_USER_AVATAR_PRESENCE,
      recentHugCount: input.recentHugCount,
      lastHugAtMs: input.lastHugAtMs,
      updatedAtMs: input.nowMs,
    };
  }

  const dist = Math.round(Math.hypot(input.avatarX - input.miX, input.avatarZ - input.miZ) * 100) / 100;
  const userLookYaw = input.isFirstPerson ? input.fpYaw : input.avatarFacingYaw;
  const userDot = computeFacingDot(
    input.avatarX,
    input.avatarZ,
    userLookYaw,
    input.miX,
    input.miZ,
  );
  const miDot = computeFacingDot(
    input.miX,
    input.miZ,
    input.miFacingYaw,
    input.avatarX,
    input.avatarZ,
  );

  const isUserLookingAtMi = dist <= 11 && userDot >= 0.55;
  const isMiLookingAtUser =
    input.hugPhase !== 'none' || (dist <= 9.5 && (input.miGazeAtUser || miDot >= 0.62));

  return {
    active: true,
    distanceToMi: dist,
    isUserMoving: input.avatarSpeed > 0.12,
    isUserSitting: input.isUserSitting,
    isMiSitting: input.isMiSitting,
    isMiMoving: input.isMiMoving,
    isFirstPerson: input.isFirstPerson,
    isUserLookingAtMi,
    isMiLookingAtUser,
    activeUserGesture: input.activeUserGesture,
    hugPhase: input.hugPhase,
    hugHudLabel: input.hugHudLabel,
    sharedPropNearby: input.sharedPropNearby,
    followMeActive: input.followMeActive,
    isMiDrawing: input.isMiDrawing,
    isNightSky: input.isNightSky,
    recentHugCount: input.recentHugCount,
    lastHugAtMs: input.lastHugAtMs,
    updatedAtMs: input.nowMs,
  };
}

/**
 * Resolves the exact live HUD status pill text whenever the user avatar is
 * actively interacting with Mi or Mi is looking at the user.
 * Returns `null` when Mi is genuinely focused elsewhere so normal prop/sketch
 * pills continue working untouched.
 */
export function resolveSocialThoughtLabel(
  presence: UserAvatarPresenceSnapshot,
  mood: SocialThoughtMoodContext = {},
): ResolvedSocialThought | null {
  if (!presence.active) return null;

  const grudge = mood.grudgeScore ?? 0;
  const shyness = mood.shyness ?? 0;

  // 1. Active Hug always takes top priority
  if (presence.hugPhase !== 'none') {
    const label =
      presence.hugHudLabel ||
      (presence.hugPhase === 'embrace_resist'
        ? 'Reluctantly letting you hug her'
        : presence.hugPhase === 'release'
          ? 'Warm after a hug'
          : 'Hugging you');
    return { label, category: 'hug' };
  }

  // 2. Active user social gesture nearby
  if (presence.distanceToMi <= 8.5) {
    if (presence.activeUserGesture === 'wave') {
      return { label: 'Noticing you wave', category: 'gesture' };
    }
    if (presence.activeUserGesture === 'clap') {
      return { label: 'Smiling at your applause', category: 'gesture' };
    }
    if (presence.activeUserGesture === 'spin') {
      return { label: 'Watching you twirl', category: 'gesture' };
    }
    if (presence.activeUserGesture === 'nod') {
      return { label: 'Noticing your nod', category: 'gesture' };
    }
    if (presence.activeUserGesture === 'beckon') {
      return { label: 'Coming over to you', category: 'walk' };
    }
  }

  if (mood.isListening && presence.distanceToMi <= 7.5) {
    return { label: 'Listening to you', category: 'gaze' };
  }

  // 3. Shared activity moments
  if (mood.isPlayingBallWithUser && presence.distanceToMi <= 7.5) {
    return { label: 'Playing ball with you', category: 'shared' };
  }
  if (presence.isMiDrawing && presence.distanceToMi <= 3.0) {
    return { label: 'Watching you look at her sketch', category: 'shared' };
  }
  if (presence.isUserSitting && presence.isMiSitting && presence.distanceToMi <= 3.2) {
    return { label: 'Sitting beside you', category: 'shared' };
  }
  if (presence.sharedPropNearby === 'telescope' && presence.isNightSky && presence.distanceToMi <= 3.5) {
    return { label: 'Sharing the night sky with you', category: 'shared' };
  }

  // 4. Moving together / Follow-Me
  if (presence.followMeActive) {
    if (presence.distanceToMi > 5.2 && presence.isMiMoving) {
      return { label: 'Following behind you', category: 'walk' };
    }
    if (presence.isUserMoving && presence.isMiMoving && presence.distanceToMi <= 4.0) {
      return { label: 'Walking alongside you', category: 'walk' };
    }
    if (presence.isUserMoving && presence.distanceToMi <= 5.2) {
      return { label: 'Keeping pace with you', category: 'walk' };
    }
    if (!presence.isUserMoving && presence.distanceToMi > 4.2 && !presence.isMiMoving) {
      return { label: 'Waiting for you to catch up', category: 'walk' };
    }
  }

  if (presence.isUserMoving && presence.isMiMoving && presence.distanceToMi <= 3.6) {
    return { label: 'Walking alongside you', category: 'walk' };
  }

  // 5. Mi actively looking at the user
  if (presence.isMiLookingAtUser && presence.distanceToMi <= 7.5) {
    if (grudge >= 0.4) {
      return { label: 'Glancing at you sideways', category: 'gaze' };
    }
    if (presence.isUserSitting && !presence.isMiSitting && presence.distanceToMi <= 4.5) {
      return { label: 'Watching you sit nearby', category: 'shared' };
    }
    if (presence.isUserMoving && !presence.isMiMoving && presence.distanceToMi <= 6.5) {
      return { label: 'Watching you stroll by', category: 'walk' };
    }
    if (presence.distanceToMi <= 1.9 && (shyness >= 0.55 || presence.isFirstPerson)) {
      return {
        label: presence.isFirstPerson && presence.isUserLookingAtMi
          ? 'Making eye contact'
          : 'Blushing & looking at you',
        category: 'gaze',
      };
    }
    if (presence.isFirstPerson && presence.distanceToMi <= 2.4 && presence.isUserLookingAtMi) {
      return { label: 'Making eye contact', category: 'gaze' };
    }
    if (presence.distanceToMi <= 3.4) {
      return { label: 'Looking at you', category: 'gaze' };
    }
    return { label: 'Quietly watching you', category: 'gaze' };
  }

  return null;
}

/**
 * Formats live avatar presence & recent hug memory into a compact,
 * factual header line for Slot 1 (llama.cpp / LiteRT-LM).
 */
export function formatAvatarPresenceForLlm(
  presence: UserAvatarPresenceSnapshot,
  nowMs = performance.now(),
): string | null {
  if (!presence.active) {
    if (presence.lastHugAtMs > 0 && nowMs - presence.lastHugAtMs <= 120_000) {
      const secs = Math.max(1, Math.round((nowMs - presence.lastHugAtMs) / 1000));
      return `User stepped out of avatar mode (shared a hug ${secs}s ago).`;
    }
    return null;
  }

  const parts: string[] = [];
  const povLabel = presence.isFirstPerson ? '1st-person eye-level POV' : '3rd-person avatar';
  parts.push(`User is physically beside you in the meadow (${presence.distanceToMi.toFixed(1)}m away, ${povLabel})`);

  if (presence.hugPhase !== 'none') {
    parts.push(`currently hugging (${presence.hugHudLabel || presence.hugPhase})`);
  } else if (presence.isMiLookingAtUser && presence.isUserLookingAtMi && presence.distanceToMi <= 2.4) {
    parts.push('holding direct eye contact with you');
  } else if (presence.isMiLookingAtUser) {
    parts.push('you are looking directly at them');
  }

  if (presence.followMeActive) {
    parts.push('Follow-Me is ON (walking together)');
  } else if (presence.isUserMoving) {
    parts.push('user is walking around');
  } else if (presence.isUserSitting && presence.isMiSitting) {
    parts.push('both of you are sitting side by side');
  } else if (presence.isUserSitting) {
    parts.push('user is sitting nearby');
  }

  if (presence.sharedPropNearby) {
    parts.push(`near the ${presence.sharedPropNearby}`);
  }

  if (presence.lastHugAtMs > 0 && nowMs - presence.lastHugAtMs <= 90_000) {
    const secs = Math.max(1, Math.round((nowMs - presence.lastHugAtMs) / 1000));
    parts.push(`just shared a warm hug ${secs}s ago`);
  }

  return parts.join('; ') + '.';
}

// ─── Mutable Singleton + Throttled ~4 Hz React Store ─────────────────────────

export const userAvatarPresence: UserAvatarPresenceSnapshot = {
  ...INITIAL_USER_AVATAR_PRESENCE,
};

type PresenceListener = () => void;
const presenceListeners = new Set<PresenceListener>();
let snapshotForReact: UserAvatarPresenceSnapshot = { ...INITIAL_USER_AVATAR_PRESENCE };
let lastPublishMs = 0;

function hasSignificantPresenceTransition(
  prev: UserAvatarPresenceSnapshot,
  next: UserAvatarPresenceSnapshot,
): boolean {
  if (
    prev.active !== next.active ||
    prev.isFirstPerson !== next.isFirstPerson ||
    prev.isUserMoving !== next.isUserMoving ||
    prev.isUserSitting !== next.isUserSitting ||
    prev.isMiSitting !== next.isMiSitting ||
    prev.isMiLookingAtUser !== next.isMiLookingAtUser ||
    prev.isUserLookingAtMi !== next.isUserLookingAtMi ||
    prev.activeUserGesture !== next.activeUserGesture ||
    prev.hugPhase !== next.hugPhase ||
    prev.hugHudLabel !== next.hugHudLabel ||
    prev.sharedPropNearby !== next.sharedPropNearby ||
    prev.followMeActive !== next.followMeActive ||
    prev.isMiDrawing !== next.isMiDrawing ||
    prev.recentHugCount !== next.recentHugCount
  ) {
    return true;
  }
  return Math.abs(prev.distanceToMi - next.distanceToMi) >= 0.25;
}

/**
 * Publishes a new presence snapshot at most ~4 Hz (250ms) OR immediately on
 * discrete state transitions (hug start, eye contact, sitting, POV toggle).
 * Zero React renders happen when nothing meaningful changed.
 */
export function publishUserAvatarPresence(
  next: UserAvatarPresenceSnapshot,
  force = false,
): void {
  const transitioned = hasSignificantPresenceTransition(userAvatarPresence, next);
  Object.assign(userAvatarPresence, next);

  const elapsed = next.updatedAtMs - lastPublishMs;
  if (!force && !transitioned && elapsed < 250) {
    return;
  }
  if (!force && !transitioned && Math.abs(snapshotForReact.distanceToMi - next.distanceToMi) < 0.15) {
    return;
  }

  lastPublishMs = next.updatedAtMs;
  snapshotForReact = { ...next };
  for (const fn of presenceListeners) {
    fn();
  }
}

export function subscribeUserAvatarPresence(fn: PresenceListener): () => void {
  presenceListeners.add(fn);
  return () => {
    presenceListeners.delete(fn);
  };
}

export function getUserAvatarPresenceSnapshot(): UserAvatarPresenceSnapshot {
  return snapshotForReact;
}

export function useUserAvatarPresence(): UserAvatarPresenceSnapshot {
  return useSyncExternalStore(
    subscribeUserAvatarPresence,
    getUserAvatarPresenceSnapshot,
    getUserAvatarPresenceSnapshot,
  );
}
