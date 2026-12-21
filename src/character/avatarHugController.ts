import type { MiExpressionPresetId } from './miExpressionRig';

export type AvatarHugPhase = 'none' | 'approach' | 'embrace_resist' | 'embrace' | 'release';

export const HUG_APPROACH_TIMEOUT_MS = 4500;
export const HUG_START_DIST_THRESHOLD = 0.85;
export const HUG_TARGET_DIST_3P = 0.62;
export const HUG_TARGET_DIST_1P = 0.76;
export const HUG_RELEASE_DIST_3P = 0.95;
export const HUG_RELEASE_DIST_1P = 1.25;
export const HUG_RESIST_MS = 1000;
export const HUG_SOFTEN_EMBRACE_MS = 2200;
export const HUG_NORMAL_EMBRACE_MS = 3200;
export const HUG_RELEASE_DURATION_MS = 900;
export const HUG_COOLDOWN_MS = 3500;
export const HUG_RECENT_WINDOW_MS = 30_000;
export const HUG_GRUDGE_THRESHOLD = 0.45;
export const HUG_GRUDGE_REDUCTION = 0.45;
export const HUG_COLLISION_DIST_3P = 0.56;
export const HUG_COLLISION_DIST_1P = 0.72;

export type HugMoodContext = {
  grudgeScore: number;
  loneliness: number;
  shyness: number;
  isFirstPerson: boolean;
  isNightOrSleepy: boolean;
  recentHugCount: number;
};

export interface AvatarHugRuntimeState {
  phase: AvatarHugPhase;
  phaseStartedAt: number;
  hugStartedAt: number;
  grudgeAtStart: number;
  isGrudgeResist: boolean;
  embraceDurationMs: number;
  heartBurstFired: boolean;
  grudgeSoftened: boolean;
  dialogueFired: boolean;
  cooldownUntil: number;
  recentHugTimestamps: number[];
  recentHugCount: number;
  lastHugAtMs: number;
  releaseTargetAvatarX: number;
  releaseTargetAvatarZ: number;
  activeExpression: MiExpressionPresetId | null;
  afterglowExpression: MiExpressionPresetId;
  hudLabel: string;
  miStandsStubborn: boolean;
  wasFirstPersonAtStart: boolean;
  lastFaceMiYaw: number;
  lastMiFaceAvatarYaw: number;
}

export interface AvatarHugUiSnapshot {
  phase: AvatarHugPhase;
  isHugging: boolean;
  cooldownRemainingMs: number;
  recentHugCount: number;
  lastHugAtMs: number;
  hudLabel: string;
}

export interface HugStepInput {
  nowMs: number;
  avatarX: number;
  avatarZ: number;
  miX: number;
  miZ: number;
  isFirstPerson: boolean;
  joystickMagnitude: number;
  mood: HugMoodContext;
}

export interface HugStepOutput {
  phase: AvatarHugPhase;
  previousPhase: AvatarHugPhase;
  cancelledByJoystick: boolean;
  /** Desired avatar walk target [x, z] during approach or release, or null if standing still. */
  avatarMoveTarget: [number, number] | null;
  /** Desired Mi walk target [x, z] during approach (null if Mi stands stubbornly or already close). */
  miMoveTarget: [number, number] | null;
  /** Explicit yaw pointing user avatar toward Mi during embrace & post-hug step-back release. */
  avatarFacingYawOverride: number | null;
  /** Explicit yaw pointing Mi toward user avatar during embrace & post-hug step-back release. */
  miFacingYawOverride: number | null;
  /** True on the single frame release finishes cleanly so callers commit final face-to-face yaw. */
  commitFacingOnExit: boolean;
  /** True on the single frame the embrace begins (normal) or softens (grudge resist -> embrace). */
  fireHeartBurstNow: boolean;
  /** True on the single frame the hug dialogue + cortex comfort reward should fire. */
  fireHugReactionNow: boolean;
  /** True on the single frame grudge softens after the 1.0s resist phase. */
  fireGrudgeSoftenNow: boolean;
  /** True on the single frame the hug finishes and enters calm afterglow. */
  fireAfterglowNow: boolean;
  /** Mi's desired expression during the current hug frame. */
  miExpression: MiExpressionPresetId | null;
  /** Mi's afterglow expression when release finishes. */
  afterglowExpression: MiExpressionPresetId;
  /** Blend factor 0..1 for both characters' embrace arm posture. */
  embraceBlend: number;
  /** Blend factor 0..1 for Mi's embrace arm posture (0 during resist phase!). */
  miEmbraceBlend: number;
  /** Safe temporary collision distance while hugging. */
  collisionDistOverride: number | null;
  /** Accurate HUD status pill text while hug is active, or empty string when inactive. */
  hudLabel: string;
}

export function computeFaceTargetYaw(
  fromX: number,
  fromZ: number,
  toX: number,
  toZ: number,
  fallbackYaw = 0,
): number {
  const dx = toX - fromX;
  const dz = toZ - fromZ;
  if (dx * dx + dz * dz < 1e-8) {
    return fallbackYaw;
  }
  return Math.atan2(dx, dz);
}

export function createInitialHugState(): AvatarHugRuntimeState {
  return {
    phase: 'none',
    phaseStartedAt: 0,
    hugStartedAt: 0,
    grudgeAtStart: 0,
    isGrudgeResist: false,
    embraceDurationMs: HUG_NORMAL_EMBRACE_MS,
    heartBurstFired: false,
    grudgeSoftened: false,
    dialogueFired: false,
    cooldownUntil: 0,
    recentHugTimestamps: [],
    recentHugCount: 0,
    lastHugAtMs: 0,
    releaseTargetAvatarX: 0,
    releaseTargetAvatarZ: 0,
    activeExpression: null,
    afterglowExpression: 'soft_content',
    hudLabel: '',
    miStandsStubborn: false,
    wasFirstPersonAtStart: false,
    lastFaceMiYaw: Math.PI,
    lastMiFaceAvatarYaw: 0,
  };
}

export function pruneRecentHugs(timestamps: number[], nowMs: number): number[] {
  const cutoff = nowMs - HUG_RECENT_WINDOW_MS;
  let keepFrom = 0;
  while (keepFrom < timestamps.length && timestamps[keepFrom] < cutoff) {
    keepFrom++;
  }
  return keepFrom > 0 ? timestamps.slice(keepFrom) : timestamps;
}

export function resolveHugEmbraceExpressions(mood: HugMoodContext): {
  initial: MiExpressionPresetId;
  secondary: MiExpressionPresetId;
  afterglow: MiExpressionPresetId;
  hudLabel: string;
} {
  if (mood.grudgeScore >= HUG_GRUDGE_THRESHOLD) {
    return {
      initial: 'tsundere_avert',
      secondary: 'shy_avert',
      afterglow: 'shy_avert',
      hudLabel: 'Reluctantly letting you hug her',
    };
  }
  if (mood.loneliness >= 0.58) {
    return {
      initial: 'touched_teary',
      secondary: 'cozy_warm',
      afterglow: 'soft_content',
      hudLabel: 'Held close',
    };
  }
  if (mood.shyness >= 0.55 || mood.isFirstPerson) {
    return {
      initial: 'flustered_blush',
      secondary: 'shy_avert',
      afterglow: 'shy_avert',
      hudLabel: 'Blushing in your arms',
    };
  }
  if (mood.isNightOrSleepy) {
    return {
      initial: 'zen_peaceful',
      secondary: 'cozy_warm',
      afterglow: 'soft_content',
      hudLabel: 'Held close',
    };
  }
  return {
    initial: 'cozy_warm',
    secondary: 'gentle_smile',
    afterglow: 'soft_content',
    hudLabel: 'Hugging you',
  };
}

export function getHugCooldownRemainingMs(state: AvatarHugRuntimeState, nowMs: number): number {
  if (state.phase !== 'none') return 0;
  return Math.max(0, state.cooldownUntil - nowMs);
}

export function getRecentHugCount(state: AvatarHugRuntimeState, nowMs: number): number {
  return pruneRecentHugs(state.recentHugTimestamps, nowMs).length;
}

export function startAvatarHug(
  state: AvatarHugRuntimeState,
  nowMs: number,
  mood: HugMoodContext,
  currentDist: number,
): { started: boolean; reason: 'ok' | 'already_active' | 'cooldown' } {
  if (state.phase !== 'none') {
    return { started: false, reason: 'already_active' };
  }
  if (nowMs < state.cooldownUntil) {
    return { started: false, reason: 'cooldown' };
  }

  state.recentHugTimestamps = pruneRecentHugs(state.recentHugTimestamps, nowMs);
  state.recentHugCount = state.recentHugTimestamps.length;

  const expr = resolveHugEmbraceExpressions(mood);
  const isGrudge = mood.grudgeScore >= HUG_GRUDGE_THRESHOLD;

  state.hugStartedAt = nowMs;
  state.phaseStartedAt = nowMs;
  state.grudgeAtStart = mood.grudgeScore;
  state.isGrudgeResist = isGrudge;
  state.miStandsStubborn = isGrudge;
  state.embraceDurationMs = isGrudge ? HUG_SOFTEN_EMBRACE_MS : HUG_NORMAL_EMBRACE_MS;
  state.heartBurstFired = false;
  state.grudgeSoftened = false;
  state.dialogueFired = false;
  state.activeExpression = expr.initial;
  state.afterglowExpression = expr.afterglow;
  state.wasFirstPersonAtStart = mood.isFirstPerson;

  const targetDist = mood.isFirstPerson ? HUG_TARGET_DIST_1P : HUG_TARGET_DIST_3P;
  if (currentDist <= Math.max(HUG_START_DIST_THRESHOLD, targetDist + 0.14)) {
    state.phase = isGrudge ? 'embrace_resist' : 'embrace';
    state.hudLabel = isGrudge ? 'Reluctantly letting you hug her' : expr.hudLabel;
  } else {
    state.phase = 'approach';
    state.hudLabel = isGrudge ? 'Watching you come closer' : 'Stepping in for a hug';
  }

  return { started: true, reason: 'ok' };
}

export function cancelAvatarHugState(state: AvatarHugRuntimeState, nowMs: number): boolean {
  if (state.phase === 'none') return false;
  state.phase = 'none';
  state.phaseStartedAt = nowMs;
  state.activeExpression = null;
  state.hudLabel = '';
  state.cooldownUntil = Math.max(state.cooldownUntil, nowMs + 1000);
  return true;
}

export function stepAvatarHugState(
  state: AvatarHugRuntimeState,
  input: HugStepInput,
): HugStepOutput {
  const previousPhase = state.phase;
  const out: HugStepOutput = {
    phase: state.phase,
    previousPhase,
    cancelledByJoystick: false,
    avatarMoveTarget: null,
    miMoveTarget: null,
    avatarFacingYawOverride: null,
    miFacingYawOverride: null,
    commitFacingOnExit: false,
    fireHeartBurstNow: false,
    fireHugReactionNow: false,
    fireGrudgeSoftenNow: false,
    fireAfterglowNow: false,
    miExpression: state.activeExpression,
    afterglowExpression: state.afterglowExpression,
    embraceBlend: 0,
    miEmbraceBlend: 0,
    collisionDistOverride: null,
    hudLabel: state.hudLabel,
  };

  if (state.phase === 'none') {
    return out;
  }

  // User pushing the joystick cancels the hug gracefully at any time.
  if (input.joystickMagnitude > 0.14) {
    cancelAvatarHugState(state, input.nowMs);
    out.phase = 'none';
    out.cancelledByJoystick = true;
    out.miExpression = null;
    out.hudLabel = '';
    return out;
  }

  const dx = input.avatarX - input.miX;
  const dz = input.avatarZ - input.miZ;
  const dist = Math.hypot(dx, dz);
  const nx = dist > 0.001 ? dx / dist : 0;
  const nz = dist > 0.001 ? dz / dist : 1;

  const faceMiYaw = computeFaceTargetYaw(
    input.avatarX,
    input.avatarZ,
    input.miX,
    input.miZ,
    state.lastFaceMiYaw,
  );
  const miFaceAvatarYaw = computeFaceTargetYaw(
    input.miX,
    input.miZ,
    input.avatarX,
    input.avatarZ,
    state.lastMiFaceAvatarYaw,
  );
  state.lastFaceMiYaw = faceMiYaw;
  state.lastMiFaceAvatarYaw = miFaceAvatarYaw;

  const targetDist = input.isFirstPerson ? HUG_TARGET_DIST_1P : HUG_TARGET_DIST_3P;
  const releaseDist = input.isFirstPerson ? HUG_RELEASE_DIST_1P : HUG_RELEASE_DIST_3P;
  out.collisionDistOverride = input.isFirstPerson ? HUG_COLLISION_DIST_1P : HUG_COLLISION_DIST_3P;

  const elapsed = input.nowMs - state.phaseStartedAt;

  if (state.phase === 'approach') {
    const reachedHugDist = dist <= targetDist + 0.12;
    const timedOut = elapsed >= HUG_APPROACH_TIMEOUT_MS;

    if (reachedHugDist) {
      state.phase = state.isGrudgeResist ? 'embrace_resist' : 'embrace';
      state.phaseStartedAt = input.nowMs;
      const expr = resolveHugEmbraceExpressions(input.mood);
      state.activeExpression = expr.initial;
      state.afterglowExpression = expr.afterglow;
      state.hudLabel = state.isGrudgeResist ? 'Reluctantly letting you hug her' : expr.hudLabel;
    } else if (timedOut) {
      // Could not reach each other within 4.5s — cleanly abort without getting stuck.
      cancelAvatarHugState(state, input.nowMs);
      out.phase = 'none';
      out.miExpression = null;
      out.hudLabel = '';
      out.collisionDistOverride = null;
      return out;
    } else {
      // Avatar walks right up to targetDist in front of Mi.
      const avatarGoalX = input.miX + nx * targetDist;
      const avatarGoalZ = input.miZ + nz * targetDist;
      out.avatarMoveTarget = [avatarGoalX, avatarGoalZ];

      // Unless Mi has a grudge (stands stubbornly), she also meets you halfway!
      if (!state.miStandsStubborn && dist > targetDist + 0.45) {
        const meetX = input.miX + nx * (dist * 0.35);
        const meetZ = input.miZ + nz * (dist * 0.35);
        out.miMoveTarget = [meetX, meetZ];
      }
      out.phase = 'approach';
      out.hudLabel = state.hudLabel;
      out.miExpression = state.isGrudgeResist ? 'tsundere_avert' : 'gentle_smile';
      return out;
    }
  }

  // Re-compute elapsed if we just transitioned into embrace_resist / embrace
  const phaseElapsed = input.nowMs - state.phaseStartedAt;

  if (state.phase === 'embrace_resist') {
    if (!state.dialogueFired) {
      state.dialogueFired = true;
      out.fireHugReactionNow = true;
    }
    const ramp = Math.min(1, phaseElapsed / 320);
    out.embraceBlend = ramp;
    out.miEmbraceBlend = 0; // Mi freezes / fidgets shyly for first 1.0s
    out.miExpression = phaseElapsed < 550 ? 'tsundere_avert' : 'flustered_blush';
    state.hudLabel = 'Reluctantly letting you hug her';
    out.hudLabel = state.hudLabel;
    out.avatarFacingYawOverride = faceMiYaw;
    out.miFacingYawOverride = miFaceAvatarYaw;

    if (phaseElapsed >= HUG_RESIST_MS) {
      state.phase = 'embrace';
      state.phaseStartedAt = input.nowMs;
      state.grudgeSoftened = true;
      state.activeExpression = 'shy_avert';
      state.hudLabel = 'Softening in your hug';
      out.phase = 'embrace';
      out.fireGrudgeSoftenNow = true;
      if (!state.heartBurstFired) {
        state.heartBurstFired = true;
        out.fireHeartBurstNow = true;
      }
      out.miExpression = 'shy_avert';
      out.hudLabel = state.hudLabel;
      out.embraceBlend = 1;
      out.miEmbraceBlend = 0.35;
    } else {
      out.phase = 'embrace_resist';
    }
    return out;
  }

  if (state.phase === 'embrace') {
    if (!state.dialogueFired) {
      state.dialogueFired = true;
      out.fireHugReactionNow = true;
    }
    if (!state.heartBurstFired) {
      state.heartBurstFired = true;
      out.fireHeartBurstNow = true;
    }

    const expr = resolveHugEmbraceExpressions({
      ...input.mood,
      grudgeScore: state.grudgeSoftened ? 0 : state.grudgeAtStart,
    });
    const halfElapsed = phaseElapsed >= state.embraceDurationMs * 0.55;
    state.activeExpression = state.grudgeSoftened
      ? 'shy_avert'
      : halfElapsed
        ? expr.secondary
        : expr.initial;
    if (!state.grudgeSoftened) {
      state.hudLabel = expr.hudLabel;
    }

    const rampIn = Math.min(1, phaseElapsed / 380);
    const rampOut = Math.min(1, Math.max(0, (state.embraceDurationMs - phaseElapsed) / 360));
    const blend = Math.min(rampIn, rampOut);

    out.embraceBlend = blend;
    out.miEmbraceBlend = blend;
    out.miExpression = state.activeExpression;
    out.hudLabel = state.hudLabel;
    out.avatarFacingYawOverride = faceMiYaw;
    out.miFacingYawOverride = miFaceAvatarYaw;

    if (phaseElapsed >= state.embraceDurationMs) {
      state.phase = 'release';
      state.phaseStartedAt = input.nowMs;
      state.releaseTargetAvatarX = input.miX + nx * releaseDist;
      state.releaseTargetAvatarZ = input.miZ + nz * releaseDist;
      state.hudLabel = 'Warm after a hug';

      // Record completed hug timestamp & start cooldown
      state.recentHugTimestamps = pruneRecentHugs(state.recentHugTimestamps, input.nowMs);
      state.recentHugTimestamps.push(input.nowMs);
      state.recentHugCount = state.recentHugTimestamps.length;
      state.lastHugAtMs = input.nowMs;
      state.cooldownUntil = input.nowMs + HUG_COOLDOWN_MS;

      out.phase = 'release';
      out.fireAfterglowNow = true;
      out.miExpression = state.afterglowExpression;
      out.hudLabel = state.hudLabel;
      out.avatarMoveTarget = [state.releaseTargetAvatarX, state.releaseTargetAvatarZ];
    } else {
      out.phase = 'embrace';
    }
    return out;
  }

  if (state.phase === 'release') {
    const distToRelease = Math.hypot(
      state.releaseTargetAvatarX - input.avatarX,
      state.releaseTargetAvatarZ - input.avatarZ,
    );
    out.avatarMoveTarget =
      distToRelease > 0.03 ? [state.releaseTargetAvatarX, state.releaseTargetAvatarZ] : null;
    out.embraceBlend = Math.max(0, 1 - phaseElapsed / 260);
    out.miEmbraceBlend = out.embraceBlend;
    out.miExpression = state.afterglowExpression;
    out.hudLabel = 'Warm after a hug';
    // Keep both characters facing each other during the entire post-hug step-back!
    out.avatarFacingYawOverride = faceMiYaw;
    out.miFacingYawOverride = miFaceAvatarYaw;

    if (phaseElapsed >= HUG_RELEASE_DURATION_MS || distToRelease <= 0.03) {
      state.phase = 'none';
      state.phaseStartedAt = input.nowMs;
      state.activeExpression = null;
      state.hudLabel = '';
      out.phase = 'none';
      out.avatarMoveTarget = null;
      out.collisionDistOverride = null;
      out.embraceBlend = 0;
      out.miEmbraceBlend = 0;
      out.hudLabel = '';
      out.commitFacingOnExit = true;
    } else {
      out.phase = 'release';
    }
    return out;
  }

  return out;
}

// ─── Singleton Runtime Instance + Throttled UI Subscribers ───────────────────

export const avatarHugState: AvatarHugRuntimeState = createInitialHugState();

type HugListener = () => void;
const hugListeners = new Set<HugListener>();
let lastHugSnapshot: AvatarHugUiSnapshot = {
  phase: 'none',
  isHugging: false,
  cooldownRemainingMs: 0,
  recentHugCount: 0,
  lastHugAtMs: 0,
  hudLabel: '',
};

export function emitHugUiSnapshot(nowMs = performance.now()): void {
  const cd = getHugCooldownRemainingMs(avatarHugState, nowMs);
  const recentCount = getRecentHugCount(avatarHugState, nowMs);
  const isHugging = avatarHugState.phase !== 'none';
  if (
    lastHugSnapshot.phase === avatarHugState.phase &&
    lastHugSnapshot.isHugging === isHugging &&
    Math.ceil(lastHugSnapshot.cooldownRemainingMs / 500) === Math.ceil(cd / 500) &&
    lastHugSnapshot.recentHugCount === recentCount &&
    lastHugSnapshot.lastHugAtMs === avatarHugState.lastHugAtMs &&
    lastHugSnapshot.hudLabel === avatarHugState.hudLabel
  ) {
    return;
  }
  lastHugSnapshot = {
    phase: avatarHugState.phase,
    isHugging,
    cooldownRemainingMs: cd,
    recentHugCount: recentCount,
    lastHugAtMs: avatarHugState.lastHugAtMs,
    hudLabel: avatarHugState.hudLabel,
  };
  for (const fn of hugListeners) fn();
}

export function getHugUiSnapshot(): AvatarHugUiSnapshot {
  return lastHugSnapshot;
}

export function subscribeHugUi(fn: HugListener): () => void {
  hugListeners.add(fn);
  return () => {
    hugListeners.delete(fn);
  };
}

export function requestAvatarHug(
  mood: HugMoodContext,
  currentDist: number,
  nowMs = performance.now(),
): { started: boolean; reason: 'ok' | 'already_active' | 'cooldown' } {
  const res = startAvatarHug(avatarHugState, nowMs, mood, currentDist);
  if (res.started) {
    emitHugUiSnapshot(nowMs);
  }
  return res;
}

export function cancelAvatarHug(nowMs = performance.now()): boolean {
  const cancelled = cancelAvatarHugState(avatarHugState, nowMs);
  if (cancelled) {
    emitHugUiSnapshot(nowMs);
  }
  return cancelled;
}
