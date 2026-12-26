/**
 * Free-Will Autonomous Solo Activity Scheduler (`miAutonomousLife.ts`)
 * --------------------------------------------------------------------
 * Drives Mi's living daily life across the 30m Vast Meadow using utility scoring
 * grounded in her built-in neural cortex (6 MoE traits + GRU mood), two-tier
 * emotional continuity (`grudgeScore`), weather, time of day, and live Edit Mode
 * prop visibility & coordinates.
 *
 * Pure helpers (`scoreAutonomousActivities`, `pickNextAutonomousActivity`) are
 * deterministic and unit-tested without DOM/WebGL.
 */

import type { GardenWeather, TimeOfDay } from '../types';
import type { CortexMoeTrait } from './miBuiltInCortex';
import { worldStore } from '../store/worldStore';
import { worldEditStore, type BuiltInGroundPropId } from '../store/worldEditStore';
import {
  CAROUSEL_ANCHORS,
  carouselLiveRef,
  carouselStore,
} from '../store/carouselStore';
import {
  CAROUSEL_ACTION_LABELS,
  carouselYumiNet,
  type CarouselActionId,
} from './carouselYumiNet';
import {
  pickCarouselActivityBundle,
  type CarouselDialogueActivity,
} from './carouselDialogueBank';
import { miConfigRef } from '../config/miTuneConfig';
import { clampToIsland, resolveMoveTarget } from '../utils/navigation';
import { meadowPropInteractions } from '../scene/MeadowPlayProps';
import { soundEngine } from '../audio/soundEngine';
import { miBuiltInCortex } from './miBuiltInCortex';
import { miEmotionState } from './miEmotionState';
import { miWorldContinuity } from './miWorldContinuity';
import { miMindStream } from './miMindStream';
import { pickFreshFromPool } from './miDialogueBank';
import { miAutoSketcher } from '../character/miAutoSketcher';
import { getEffectiveButterflyCount } from '../scene/raycastVisibility';
import {
  computeMiSideCompanionTarget,
  userAvatarState,
} from '../character/userAvatarState';
import { avatarHugState } from '../character/avatarHugController';
import {
  pickAvatarDialogueBundle,
  type AvatarDialogueEvent,
} from './miAvatarDialogueBank';
import { miBrainWorker } from './miBrainWorker';
import {
  MI_GREET_WAVE_LINES,
  MI_INVITE_BALL_LINES,
  MI_JOIN_SIT_LINES,
  MI_OFFER_HUG_CAMERA_LINES,
  MI_OFFER_HUG_LINES,
  MI_SHOW_DRAWING_LINES,
  miAgencyEngine,
  type SocialInitiativeDecision,
  type SocialInitiativeKind,
} from './miAgencyEngine';
import { cameraJoystickState } from '../scene/cameraNavMath';
import { requestAvatarHug } from '../character/avatarHugController';
import type { Slot1DirectiveIntent } from './miSlot1Directives';
import { miNativeLlm } from './miNativeLlm';
import { miReflectionEngine } from './miReflectionEngine';
import { miSensoryContext } from './miSensoryContext';
import { miAutonomousArcDirector } from './miAutonomousArcs';
import { miPresence } from './miPresence';
import { miBondStore } from './miEpisodicDistiller';
import {
  requestLlmAutonomousDecision,
  shouldAllowProactiveSpeech,
  type ParsedAutonomousDecision,
} from './miAutonomousDecisionEngine';

export type AutonomousActivityId =
  | 'auto_draw_easel'
  | 'auto_draw_floor'
  | 'kick_and_chase_ball'
  | 'play_chimes_melody'
  | 'spin_pinwheel'
  | 'peer_telescope'
  | 'rest_picnic_blanket'
  | 'play_toy_blocks'
  | 'sail_paper_boat'
  | 'spin_carousel_watch'
  | 'check_mailbox'
  | 'smell_garden_flower'
  | 'sit_bench'
  | 'follow_butterfly';

export const ALL_AUTONOMOUS_ACTIVITIES: readonly AutonomousActivityId[] = [
  'auto_draw_easel',
  'auto_draw_floor',
  'kick_and_chase_ball',
  'play_chimes_melody',
  'spin_pinwheel',
  'peer_telescope',
  'rest_picnic_blanket',
  'play_toy_blocks',
  'sail_paper_boat',
  'spin_carousel_watch',
  'check_mailbox',
  'smell_garden_flower',
  'sit_bench',
  'follow_butterfly',
];

export interface AutonomousScoringContext {
  moeTraits: Partial<Record<CortexMoeTrait, number>>;
  gruValence: number; // -1..+1
  gruArousal: number; // 0..1
  grudgeScore: number; // 0..1
  weather: GardenWeather;
  timeOfDay: TimeOfDay | 'dawn' | 'day' | 'dusk' | 'night';
  autonomousDrawingEnabled: boolean;
  autoDrawFrequency: number; // 0.2..2.0
  hasBall: boolean;
  butterflyCount: number;
  hiddenBuiltInProps: ReadonlySet<string>;
  recentActivities: readonly AutonomousActivityId[];
}

export interface ScoredActivity {
  id: AutonomousActivityId;
  weight: number;
}

const ACTIVITY_REQUIRED_PROP: Partial<Record<AutonomousActivityId, BuiltInGroundPropId>> = {
  auto_draw_easel: 'easel',
  play_chimes_melody: 'chimes',
  spin_pinwheel: 'pinwheel',
  peer_telescope: 'telescope',
  rest_picnic_blanket: 'picnic',
  play_toy_blocks: 'blocks_pile',
  sail_paper_boat: 'puddle',
  spin_carousel_watch: 'carousel',
  check_mailbox: 'mailbox',
  smell_garden_flower: 'garden',
  sit_bench: 'bench',
};

/**
 * Pure utility scorer across all 14 solo activities:
 * - Skips any prop hidden in Ground Edit Mode or missing ball.
 * - Excludes the last 3 completed activities to avoid repetition.
 * - Applies grudge-aware suppression of cheerful play when `grudgeScore > 0.45`.
 * - Weights `follow_butterfly` down to ~10–14% so Mi spends most of her solo time
 *   exploring the 30m meadow props, sketching, and playing.
 */
export function scoreAutonomousActivities(
  ctx: AutonomousScoringContext,
): ScoredActivity[] {
  const recent3 = new Set(ctx.recentActivities.slice(-3));
  const isNight = ctx.timeOfDay === 'twilight' || ctx.timeOfDay === 'night';
  const isRain = ctx.weather === 'drizzle';
  const isGrumpy = ctx.grudgeScore > 0.45;

  const playful = ctx.moeTraits.playful ?? 0.2;
  const curious = ctx.moeTraits.quirky ?? 0.2;
  const dreamy = ctx.moeTraits.dreamy ?? 0.2;
  const tender = ctx.moeTraits.shy ?? 0.15;
  const mischievous = ctx.moeTraits.mischievous ?? 0.15;
  const lonely = ctx.moeTraits.lonely ?? 0.1;

  const scored: ScoredActivity[] = [];

  for (const id of ALL_AUTONOMOUS_ACTIVITIES) {
    if (recent3.has(id)) continue;

    const reqProp = ACTIVITY_REQUIRED_PROP[id];
    if (reqProp && ctx.hiddenBuiltInProps.has(reqProp)) continue;

    if (id === 'kick_and_chase_ball' && !ctx.hasBall) continue;
    if (id === 'follow_butterfly' && ctx.butterflyCount <= 0) continue;
    if (
      (id === 'auto_draw_easel' || id === 'auto_draw_floor') &&
      !ctx.autonomousDrawingEnabled
    ) {
      continue;
    }

    let w = 1.0;

    switch (id) {
      case 'auto_draw_easel':
        w = (1.15 + dreamy * 0.9 + curious * 0.6) * Math.max(0.2, ctx.autoDrawFrequency);
        if (isRain) w *= 1.35;
        if (isGrumpy) w *= 0.45;
        break;
      case 'auto_draw_floor':
        w = (0.95 + playful * 0.7 + mischievous * 0.6) * Math.max(0.2, ctx.autoDrawFrequency);
        if (isGrumpy) w *= 2.4; // Grumpy spiral cloud scribble on the floor!
        break;
      case 'kick_and_chase_ball':
        w = 1.3 + playful * 1.6 + ctx.gruArousal * 0.65;
        if (isNight) w *= 0.5;
        if (isGrumpy) w = 0.04; // Skip cheerful ball play while holding a grudge
        break;
      case 'play_chimes_melody':
        w = 1.35 + dreamy * 1.0 + tender * 0.8 + curious * 0.5;
        if (isGrumpy) w *= 0.2;
        break;
      case 'spin_pinwheel':
        w = 1.2 + playful * 1.1 + curious * 0.7;
        if (ctx.weather === 'breeze') w *= 1.45;
        if (isGrumpy) w = 0.04; // Skip cheerful pinwheel play while grumpy
        break;
      case 'peer_telescope':
        w = 1.1 + curious * 1.2 + dreamy * 0.8;
        if (isNight) w *= 2.9; // Stargazing strongly boosted at night!
        if (isRain) w *= 0.45;
        if (isGrumpy) w *= 0.35;
        break;
      case 'rest_picnic_blanket':
        w = 1.05 + dreamy * 0.9 + tender * 0.8 + lonely * 0.6;
        if (isNight) w *= 2.1;
        if (isRain) w *= 0.4;
        if (isGrumpy) w *= 0.75;
        break;
      case 'play_toy_blocks':
        w = 1.2 + playful * 0.9 + mischievous * 1.1;
        if (isGrumpy) w *= 2.5; // Grumpily toppling the toy blocks!
        break;
      case 'sail_paper_boat':
        w = 1.15 + curious * 0.8 + dreamy * 0.7;
        if (isRain) w *= 2.8; // Rain boosts puddle boat play!
        if (isGrumpy) w *= 0.35;
        break;
      case 'spin_carousel_watch':
        w = 1.05 + dreamy * 0.9 + tender * 0.7;
        if (isGrumpy) w *= 0.25;
        break;
      case 'check_mailbox':
        w = 0.95 + curious * 0.9 + lonely * 0.8;
        if (isGrumpy) w *= 0.3;
        break;
      case 'smell_garden_flower':
        w = 1.0 + tender * 1.1 + dreamy * 0.5;
        if (isGrumpy) w *= 0.2;
        break;
      case 'sit_bench':
        w = 0.85 + lonely * 1.1 + (1 - ctx.gruArousal) * 0.6;
        if (isNight) w *= 1.5;
        if (isGrumpy) w *= 2.8; // Sulking quietly on the bench!
        break;
      case 'follow_butterfly':
        // Explicitly weighted down (~10-14% of non-grumpy probability mass)
        w = 0.48 + playful * 0.25;
        if (isNight || isRain) w *= 0.2;
        if (isGrumpy) w = 0.02;
        break;
    }

    if (w > 0.01) {
      scored.push({ id, weight: w });
    }
  }

  return scored;
}

export function pickNextAutonomousActivity(
  ctx: AutonomousScoringContext,
  rng: () => number = Math.random,
): AutonomousActivityId | null {
  const scored = scoreAutonomousActivities(ctx);
  if (scored.length === 0) return null;
  let total = 0;
  for (const s of scored) total += s.weight;
  let roll = rng() * total;
  for (const s of scored) {
    roll -= s.weight;
    if (roll <= 0) return s.id;
  }
  return scored[scored.length - 1].id;
}

function sleepAbortable(ms: number, signal: AbortSignal): Promise<boolean> {
  return new Promise((resolve) => {
    if (signal.aborted) {
      resolve(false);
      return;
    }
    const id = window.setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve(true);
    }, ms);
    const onAbort = () => {
      clearTimeout(id);
      resolve(false);
    };
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

const CHIME_WHISPERS = [
  'mm... a soft little melody.',
  'the pastel bars sound like rain.',
  'do re mi... quiet meadow chimes.',
];
const PINWHEEL_WHISPERS = [
  'whee... look how fast the paper spins.',
  'the breeze caught all three pinwheels.',
];
const TELESCOPE_WHISPERS_DAY = [
  'the clouds look like folded paper up close.',
  'peeking up past the meadow ridge...',
];
const TELESCOPE_WHISPERS_NIGHT = [
  'there is a tiny bright star up there...',
  'the night sky feels so wide from here.',
];
const PICNIC_WHISPERS = [
  'this plaid blanket is so cozy...',
  'resting my feet on the cushion for a bit.',
];
const BLOCKS_WHISPERS_HAPPY = [
  'careful... one block on top of the next.',
  'stacked them neat again.',
];
const BLOCKS_WHISPERS_GRUMPY = [
  'hmph... knock them all down.',
  '...did not want a neat tower anyway.',
];
const BOAT_WHISPERS = [
  'sail carefully, little paper boat.',
  'ripples across the puddle...',
];
const BALL_WHISPERS = [
  'boop... roll across the meadow!',
  'catch up to the ball...',
];

export const CHAT_ACTION_PROTECTION_MS = 20_000;
export const POST_CHAT_AUTONOMOUS_PAUSE_MS = 25_000;

/**
 * Pure guard: returns true while a user-chat-dispatched action is still inside its
 * protection window so idle roam timers or background ticks cannot cancel or overwrite it.
 */
export function isWithinChatActionProtection(
  chatActionProtectedUntilMs: number,
  nowMs: number,
): boolean {
  return chatActionProtectedUntilMs > 0 && nowMs < chatActionProtectedUntilMs;
}

class MiAutonomousLife {
  private running = false;
  private currentActivity: AutonomousActivityId | null = null;
  private controller: AbortController | null = null;
  private recentActivities: AutonomousActivityId[] = [];
  private nextScheduledAtMs = Date.now() + 9_000;
  private pausedUntilMs = 0;
  private chatActionProtectedUntilMs = 0;
  private lastUserChatAtMs = 0;

  // Co-play social awareness trackers for playable User Avatar
  private activeCoPlayMode: 'none' | 'walk_alongside' | 'sit_together' | 'pass_ball' = 'none';
  private lastSeenWaveSeq = 0;
  private lastSeenCallMiSeq = 0;

  public recordUserChatTurn(nowMs = Date.now(), hasDirectiveAction = false): void {
    this.lastUserChatAtMs = Math.max(this.lastUserChatAtMs, nowMs);
    this.nextLlmDecisionAtMs = Math.max(
      this.nextLlmDecisionAtMs,
      nowMs + POST_CHAT_AUTONOMOUS_PAUSE_MS,
    );
    if (hasDirectiveAction) {
      this.chatActionProtectedUntilMs = Math.max(
        this.chatActionProtectedUntilMs,
        nowMs + CHAT_ACTION_PROTECTION_MS,
      );
      this.nextScheduledAtMs = Math.max(
        this.nextScheduledAtMs,
        nowMs + CHAT_ACTION_PROTECTION_MS,
      );
    }
  }

  public isChatActionProtected(nowMs = Date.now()): boolean {
    return isWithinChatActionProtection(this.chatActionProtectedUntilMs, nowMs);
  }

  public getLastUserChatAt(): number {
    return this.lastUserChatAtMs;
  }
  private lastSeenBallKickSeq = 0;
  private lastSeenClapSeq = 0;
  private lastSeenNodSeq = 0;
  private lastSeenSpinSeq = 0;
  private lastSeenSitTogetherSeq = 0;
  private lastSeenLookChangedSeq = 0;
  private lastSeenSpawnSeq = 0;
  private lastSeenDespawnSeq = 0;
  private lastDrawPeekWhisperAt = 0;
  private lastSitTogetherAt = 0;
  private lastAutoFollowAt = 0;
  private lastSocialAmbientWhisperAt = 0;
  private nextLlmDecisionAtMs = Date.now() + 34_000;
  private llmDecisionPending = false;
  private lastProactiveSpeechAtMs = 0;
  private lastEaselDrawCompletedAtMs = 0;

  public getLastEaselDrawCompletedAtMs(): number {
    return this.lastEaselDrawCompletedAtMs;
  }

  public isRunning(): boolean {
    return this.running || miAutoSketcher.isSketching();
  }

  public getCurrentActivity(): AutonomousActivityId | null {
    return this.currentActivity;
  }

  public requestAutoDrawNow(): void {
    this.cancelCurrentForCoPlay();
    const editSnap = worldEditStore.getSnapshot();
    const easelHidden = Boolean(editSnap.builtIn.easel?.hidden);
    void this.executeActivity(easelHidden ? 'auto_draw_floor' : 'auto_draw_easel');
  }

  public abortIfActivityMatches(
    predicate: (activity: AutonomousActivityId) => boolean,
  ): void {
    if (!this.running || !this.currentActivity) return;
    if (!predicate(this.currentActivity)) return;
    miAutoSketcher.cancel();
    if (this.controller) {
      this.controller.abort();
      this.controller = null;
    }
    this.running = false;
    this.currentActivity = null;
    worldStore.anim.soloActionPose = 'none';
    worldStore.anim.autonomousActivityLabel = null;
    worldStore.anim.autonomousActivityCategory = null;
    if (worldStore.anim.isSittingOnGround) {
      worldStore.anim.isSittingOnGround = false;
    }
  }

  public abortIfPropHidden(propId: string): void {
    const propActivityMap: Record<string, readonly AutonomousActivityId[]> = {
      easel: ['auto_draw_easel'],
      chimes: ['play_chimes_melody'],
      pinwheel: ['spin_pinwheel'],
      telescope: ['peer_telescope'],
      picnic: ['rest_picnic_blanket'],
      blocks_pile: ['play_toy_blocks'],
      puddle: ['sail_paper_boat'],
      carousel: ['spin_carousel_watch'],
      bench: ['sit_bench'],
      garden: ['smell_garden_flower'],
      sprout: ['smell_garden_flower'],
      mailbox: ['check_mailbox'],
    };
    const affected = propActivityMap[propId];
    if (!affected) return;
    this.abortIfActivityMatches((act) => affected.includes(act));
  }

  public getRecentActivities(): readonly AutonomousActivityId[] {
    return this.recentActivities;
  }

  /**
   * Instant user yield: immediately cancels any solo walk/activity/auto-sketch
   * and pauses autonomous scheduling for 5.5s so Mi focuses 100% on the user.
   */
  public yieldToUser(_reason = 'user'): void {
    if (this.running && worldStore.anim.autonomousActivityLabel) {
      miAutonomousArcDirector.noteInterrupted(worldStore.anim.autonomousActivityLabel);
    }
    this.pausedUntilMs = Math.max(this.pausedUntilMs, Date.now() + 5_500);
    miAutoSketcher.cancel();
    if (this.controller) {
      this.controller.abort();
      this.controller = null;
    }
    this.running = false;
    worldStore.anim.soloActionPose = 'none';
    worldStore.anim.autonomousActivityLabel = null;
    worldStore.anim.autonomousActivityCategory = null;
    if (worldStore.anim.isSittingOnGround) {
      worldStore.anim.isSittingOnGround = false;
    }
  }

  private maybeWhisper(pool: readonly string[], mood: 'curious' | 'happy' | 'annoyed' | 'sleepy'): void {
    if (!miConfigRef.current.brain.unpromptedWhispersEnabled) return;
    if (Math.random() > 0.38) return;
    if (!worldStore.canAcceptSpeech('ambient')) return;
    const text = pickFreshFromPool(pool);
    worldStore.typeSpeech(text, mood, { autoHideMs: 4200, priority: 'ambient' });
  }

  private async walkTo(
    x: number,
    z: number,
    lookAt: [number, number, number] | null,
    signal: AbortSignal,
    maxWaitMs = 24_000,
    arrivalDist = 0.55,
  ): Promise<boolean> {
    worldStore.anim.isSitting = false;
    worldStore.anim.isSittingOnGround = false;
    worldStore.anim.isNapping = false;
    worldStore.anim.soloActionPose = 'none';
    const clamped = clampToIsland(x, z);
    worldStore.anim.targetPosition = [clamped.x, 0, clamped.z];
    worldStore.anim.isMoving = true;
    worldStore.anim.lookTarget = lookAt ?? [clamped.x, 0.72, clamped.z];
    const start = Date.now();
    while (!signal.aborted && Date.now() - start < maxWaitMs) {
      const dx = clamped.x - worldStore.anim.position[0];
      const dz = clamped.z - worldStore.anim.position[2];
      if (Math.hypot(dx, dz) <= arrivalDist) {
        worldStore.anim.isMoving = false;
        return true;
      }
      const ok = await sleepAbortable(110, signal);
      if (!ok) return false;
    }
    worldStore.anim.isMoving = false;
    return false;
  }

  /**
   * Called periodically (~2 Hz) by `miBrainRuntime` when autonomous mode is active.
   * Returns `true` if `miAutonomousLife` owns Mi's current solo or co-play activity.
   */
  public tick(nowMs: number, isRunnerBusy: boolean): boolean {
    const st = worldStore.getState();

    // 0. Sync lightweight sensory pulse to off-thread neural brain worker & update agency desire
    const miPosNow = worldStore.anim.position;
    const avatarOnNow = miConfigRef.current.avatar.avatarEnabled && userAvatarState.active;
    const distToAvatarNow = avatarOnNow
      ? Math.hypot(userAvatarState.x - miPosNow[0], userAvatarState.z - miPosNow[2])
      : 99;
    const grudgeNow = miEmotionState.getGrudgeScore();

    miBrainWorker.syncPulse({
      userPresent: avatarOnNow || Date.now() - st.lastActivityAt < 45_000,
      avatarDistanceM: distToAvatarNow,
      isNight: st.settings.timeOfDay === 'twilight',
      isRaining: st.settings.weather === 'drizzle',
      isDrawing: miAutoSketcher.isSketching() || worldStore.anim.isDrawing,
      externalGrudge: grudgeNow,
    });
    const workerSnap = miBrainWorker.getSnapshot();
    miAgencyEngine.updateDesireFromDrives(workerSnap.drives);

    // Track user avatar sightline for "welcome back wave" & check walk-away decline on pending hug offer
    miAgencyEngine.trackAvatarSightline(
      nowMs,
      avatarOnNow,
      userAvatarState.x,
      userAvatarState.z,
      distToAvatarNow,
    );
    if (avatarOnNow && miAgencyEngine.isOfferingHug()) {
      const joyMag = Math.hypot(cameraJoystickState.x, cameraJoystickState.y);
      if (joyMag > 0.22 || userAvatarState.speed > 0.65) {
        miAgencyEngine.declineHugOffer('walked_away');
      }
    }

    // 0b. Responsive Avatar Co-Play checks (Wave Back, Call Mi, Pass Ball, Sit Together, Peek Drawing)
    // Always check avatar despawn farewell even right after avatar turns off
    if (userAvatarState.avatarDespawnSeq !== this.lastSeenDespawnSeq) {
      this.lastSeenDespawnSeq = userAvatarState.avatarDespawnSeq;
      miSensoryContext.recordSensoryEvent('avatar_gesture', 'user avatar stepped away', nowMs);
      if (this.activeCoPlayMode !== 'none') {
        this.cancelCurrentForCoPlay();
      }
      this.speakAvatarEvent('despawn', 'ambient');
    }

    // Never interrupt an active physical Hug or pending hug offer!
    if (avatarHugState.phase !== 'none' || miAgencyEngine.isOfferingHug()) {
      return true;
    }

    if (
      avatarOnNow &&
      !isRunnerBusy &&
      !st.isThinking &&
      !st.drawMode &&
      !st.isDraggingProp &&
      !worldEditStore.isEditMode()
    ) {
      const handledCoPlay = this.checkAvatarCoPlayTriggers(nowMs);
      if (handledCoPlay) return true;
    }

    // Real 2-Way Catch Co-Play: if the user kicked or tossed the ball toward Mi, intercept & pass it right back!
    const nowPerfCatch = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (
      carouselLiveRef.enabled &&
      carouselLiveRef.era !== 'white_void' &&
      carouselLiveRef.pendingBallCatchAt > 0 &&
      nowPerfCatch >= carouselLiveRef.pendingBallCatchAt &&
      !isRunnerBusy &&
      !st.isThinking &&
      !st.drawMode &&
      !st.isDraggingProp &&
      !worldStore.anim.isDrawing &&
      !worldStore.anim.isNapping &&
      carouselLiveRef.carriedObject === 'none'
    ) {
      carouselLiveRef.pendingBallCatchAt = 0;
      void this.runBallCatchAndPassBack();
      return true;
    }

    const brainCfg = miConfigRef.current.brain;
    if (!brainCfg.freeWillActivitiesEnabled) return false;
    if (this.isRunning()) return true;

    // Gentle one-shot welcome-back greeting after >= 10 minutes away
    if (
      !isRunnerBusy &&
      !st.isThinking &&
      !st.speechVisible &&
      worldStore.canAcceptSpeech('ambient')
    ) {
      const welcome = miPresence.consumeProactiveWelcomeGreeting({
        userName: miBondStore.getSnapshot().userName,
        era: carouselLiveRef.enabled ? carouselLiveRef.era : null,
      });
      if (welcome) {
        const preset =
          welcome.expr === 'surprised'
            ? 'dramatic_gasp'
            : welcome.expr === 'cozy'
              ? 'cozy_warm'
              : 'beaming_joy';
        worldStore.triggerTimedReaction(preset, 4200, 'sparkle');
        worldStore.typeSpeech(welcome.line, welcome.mood, {
          autoHideMs: 5200,
          priority: 'ambient',
          expressionHint: preset,
        });
        miMindStream.pushThought('FEEL', `Welcomed friend back: "${welcome.line}"`);
      }
    }

    const nowPerf = typeof performance !== 'undefined' ? performance.now() : nowMs;
    const isUserChattingOrTyping =
      Boolean(worldStore.anim.chatFocused) ||
      (worldStore.anim.userTypingAt ? nowPerf - worldStore.anim.userTypingAt < 18_000 : false) ||
      st.speechVisible ||
      worldStore.anim.isTypingSpeech;

    if (
      !st.settings.neuralAutonomyEnabled ||
      isRunnerBusy ||
      st.isThinking ||
      st.drawMode ||
      st.isDraggingProp ||
      worldEditStore.isEditMode() ||
      worldStore.anim.caressOrbitLocked ||
      isUserChattingOrTyping ||
      nowMs < this.pausedUntilMs ||
      this.isChatActionProtected(nowMs)
    ) {
      return false;
    }

    // LLM-Driven Autonomous Decision Tick (every 30–60s when idle & >= 25s after user chat)
    const lastChatOrActivityAt = Math.max(this.lastUserChatAtMs, st.lastActivityAt);
    if (
      brainCfg.llmAutonomousDecisions &&
      !this.llmDecisionPending &&
      nowMs >= this.nextLlmDecisionAtMs &&
      nowMs - lastChatOrActivityAt >= POST_CHAT_AUTONOMOUS_PAUSE_MS &&
      miNativeLlm.isReady() &&
      !miNativeLlm.isChatInProgress() &&
      !miNativeLlm.isBusy()
    ) {
      this.llmDecisionPending = true;
      this.nextLlmDecisionAtMs = nowMs + 30_000 + Math.round(Math.random() * 30_000);
      void requestLlmAutonomousDecision(nowMs, lastChatOrActivityAt)
        .then((res) => {
          if (!res) return;
          const liveSt = worldStore.getState();
          const checkNow = Date.now();
          if (
            this.isRunning() ||
            this.isChatActionProtected(checkNow) ||
            checkNow - Math.max(this.lastUserChatAtMs, liveSt.lastActivityAt) <
              POST_CHAT_AUTONOMOUS_PAUSE_MS ||
            liveSt.isThinking ||
            liveSt.drawMode ||
            liveSt.isDraggingProp ||
            avatarHugState.phase !== 'none' ||
            miAgencyEngine.isOfferingHug() ||
            worldEditStore.isEditMode()
          ) {
            return;
          }
          this.executeLlmAutonomousDecision(res.decision, res.backend);
        })
        .finally(() => {
          this.llmDecisionPending = false;
        });
    }

    // Two-way autonomous social initiative check (35s–90s cooldown-gated, respects initiative setting)
    // Active in BOTH Legacy Meadow AND Project Carousel (masked only in Ep 7 white_void)!
    const hasBall = carouselLiveRef.enabled
      ? carouselLiveRef.era !== 'white_void'
      : st.props.some((p) => p.kind === 'ball');
    const cortexSnap = miBuiltInCortex.getSnapshot();
    const initiative =
      carouselLiveRef.enabled && carouselLiveRef.era === 'white_void'
        ? null
        : miAgencyEngine.evaluateNextInitiative({
            nowMs,
            initiativeLevel: brainCfg.miInitiativeLevel ?? 'balanced',
            drives: workerSnap.drives,
            moeTraits: cortexSnap.moeWeights,
            avatarEnabled: avatarOnNow,
            avatarDistanceM: avatarOnNow ? distToAvatarNow : null,
            hasBall,
            isBusyOrDrawing: miAutoSketcher.isSketching() || worldStore.anim.isDrawing,
            isInConversation: st.isThinking || isRunnerBusy,
          });

    if (initiative) {
      void this.executeSocialInitiative(initiative.kind, initiative);
      return true;
    }

    if (nowMs < this.nextScheduledAtMs) {
      return false;
    }

    // Project Carousel mode: blend coherent multi-step daily mini-arcs (70%) with
    // fresh CarouselYumiNet impulses (30%) across the r = 10.2m disc (zero legacy props/Ko-fi).
    if (carouselLiveRef.enabled) {
      const cs = carouselStore.getSnapshot();
      const useArc = cs.era === 'white_void' || Math.random() < 0.72;
      if (useArc) {
        const arcStep = miAutonomousArcDirector.advance(cs.era);
        miMindStream.pushThought(
          'DECIDE',
          `Mini-arc (${arcStep.stepNum}/${arcStep.totalSteps}): ${arcStep.arcLabel ?? arcStep.action}`,
        );
        void this.executeCarouselAction(arcStep.action);
      } else {
        const sampled = carouselYumiNet.sampleAction({ era: cs.era });
        void this.executeCarouselAction(sampled.action);
      }
      return true;
    }

    // Build live context for utility scoring
    const hiddenSet = new Set<string>();
    const editSnap = worldEditStore.getSnapshot();
    for (const [id, tr] of Object.entries(editSnap.builtIn)) {
      if (tr?.hidden) hiddenSet.add(id);
    }

    const picked = pickNextAutonomousActivity({
      moeTraits: cortexSnap.moeWeights,
      gruValence: cortexSnap.moodDelta?.valence ?? 0,
      gruArousal: cortexSnap.moodDelta?.arousal ?? 0.25,
      grudgeScore: grudgeNow,
      weather: st.settings.weather,
      timeOfDay: st.settings.timeOfDay,
      autonomousDrawingEnabled: brainCfg.autonomousDrawingEnabled,
      autoDrawFrequency: brainCfg.autoDrawFrequency,
      hasBall,
      butterflyCount: getEffectiveButterflyCount(
        miConfigRef.current.world.butterflyCount,
        st.settings.ambientLife,
      ),
      hiddenBuiltInProps: hiddenSet,
      recentActivities: this.recentActivities,
    });

    if (!picked) {
      this.scheduleNextCooldown(nowMs);
      return false;
    }

    void this.executeActivity(picked);
    return true;
  }

  private scheduleNextCooldown(nowMs: number): void {
    const pace = Math.max(0.4, Math.min(2.0, miConfigRef.current.brain.soloActivityPace || 1.0));
    // Project Carousel Yumi stands calmly & observantly between activities instead of pacing frantically
    const baseMs = carouselLiveRef.enabled
      ? 14_500 + Math.random() * 11_000
      : 7_500 + Math.random() * 6_500;
    this.nextScheduledAtMs = nowMs + Math.round(baseMs / pace);
  }

  private speakCarouselActivity(
    activity: CarouselDialogueActivity,
    defaultMood: 'neutral' | 'curious' | 'happy' | 'smug' | 'annoyed' | 'sad' | 'sleepy' | 'surprised',
  ): void {
    const cs = carouselStore.getSnapshot();
    const grudge = miEmotionState.getGrudgeScore();
    const yumiSnap = carouselYumiNet.getSnapshot();
    const butterfliesPresent =
      cs.era !== 'white_void' &&
      getEffectiveButterflyCount(
        miConfigRef.current.world.butterflyCount,
        worldStore.getState().settings.ambientLife,
      ) > 0;
    const bundle = pickCarouselActivityBundle(
      activity,
      grudge >= 0.45 ? 'annoyed' : yumiSnap.topEmotion || defaultMood,
      {
        grudgeScore: grudge,
        era: cs.era,
        butterfliesPresent,
        flowerCount: cs.viewerFlowers.length,
        noteCount: cs.treeNotes.length,
        mailCount: cs.mailArchive.length,
        wearingHat: cs.yumiWearHat,
        pokeCount: miEmotionState.getRecentPokeCount(),
      },
    );

    worldStore.triggerTimedReaction(
      bundle.expression,
      3600,
      bundle.emoteCue,
      bundle.posture,
    );
    if (bundle.dizzyMs) carouselStore.triggerYumiDizzy(bundle.dizzyMs);
    if (bundle.cheeringMs) carouselStore.triggerYumiCheering(bundle.cheeringMs);
    if (bundle.peekingMs) carouselStore.triggerYumiPeeking(bundle.peekingMs);

    if (!miConfigRef.current.brain.unpromptedWhispersEnabled) return;
    if (!worldStore.canAcceptSpeech('ambient')) return;
    if (Math.random() > 0.62) return;
    const voiceMood: 'curious' | 'happy' | 'annoyed' | 'sleepy' =
      bundle.mood === 'annoyed'
        ? 'annoyed'
        : bundle.mood === 'sleepy'
          ? 'sleepy'
          : bundle.mood === 'happy' || bundle.mood === 'smug'
            ? 'happy'
            : 'curious';
    worldStore.typeSpeech(bundle.text, voiceMood, {
      autoHideMs: 4000,
      priority: 'ambient',
      expressionHint: bundle.expression,
    });
  }

  private async runBallCatchAndPassBack(): Promise<void> {
    if (this.controller) {
      this.controller.abort();
      this.controller = null;
    }
    const controller = new AbortController();
    this.controller = controller;
    this.running = true;
    this.currentActivity = 'kick_and_chase_ball';
    const signal = controller.signal;

    try {
      const bPos = worldStore.anim.ballWorldPos ?? CAROUSEL_ANCHORS.ball;
      worldStore.anim.autonomousActivityLabel = 'Chasing your pass!';
      worldStore.anim.autonomousActivityCategory = 'Playing';
      const ok = await this.walkTo(bPos[0], bPos[2], [bPos[0], 0.28, bPos[2]], signal, 6_500, 0.78);
      if (!ok || signal.aborted || carouselLiveRef.carriedObject !== 'none') return;

      // Scoop the real 3D ball up with both puff hands!
      carouselStore.pickUpWorldObject('ball');
      soundEngine.playLiftHeave(0.46);
      const rally = carouselStore.bumpCatchRally();
      miBondStore.recordGameMilestone();

      const [passerX, , passerZ] = carouselLiveRef.pendingBallPasserPos;
      const [miX, , miZ] = worldStore.anim.position;
      const toUserX = passerX - miX;
      const toUserZ = passerZ - miZ;
      const len = Math.hypot(toUserX, toUserZ) || 1;
      const dirX = toUserX / len;
      const dirZ = toUserZ / len;
      worldStore.anim.facingAngle = Math.atan2(dirX, dirZ);
      worldStore.anim.lookTarget = [passerX, 1.05, passerZ];

      const expr =
        rally >= 5 ? 'proud_puff' : rally >= 3 ? 'beaming_joy' : 'playful_spark';
      const line =
        rally >= 5
          ? `${rally} passes in a row!! we're unstoppable—catch!`
          : rally >= 3
            ? `ooh, ${rally} in a row! ready for this one?`
            : rally === 2
              ? 'nice pass! sending it right back—catch!'
              : 'got it! here it comes back to you!';
      worldStore.triggerTimedReaction(expr, 3400, 'sparkle');
      if (worldStore.canAcceptSpeech('user')) {
        worldStore.typeSpeech(line, 'happy', {
          autoHideMs: 3600,
          priority: 'user',
          expressionHint: expr,
        });
      }

      await sleepAbortable(580, signal);
      if (signal.aborted) {
        carouselStore.dropOrThrowCarriedObject('drop');
        return;
      }

      // Physically wind up and throw a clean pass right back toward the user!
      carouselStore.dropOrThrowCarriedObject('throw', dirX, dirZ, 4.95);
      soundEngine.playBallKick();
      worldStore.recordPhysicalEvent(`[Mi caught your pass and threw the ball back (rally ${rally})]`);
      await sleepAbortable(950, signal);
    } finally {
      if (this.controller === controller) {
        this.controller = null;
      }
      this.running = false;
      this.currentActivity = null;
      worldStore.anim.autonomousActivityLabel = null;
      worldStore.anim.autonomousActivityCategory = null;
    }
  }

  private async executeCarouselAction(
    action: CarouselActionId,
    options?: { forceInteract?: boolean; suppressAmbientSpeech?: boolean },
  ): Promise<void> {
    if (this.running && !options?.forceInteract) return;
    if (this.running && options?.forceInteract) {
      this.controller?.abort();
      this.controller = null;
      this.running = false;
    }
    this.running = true;
    const controller = new AbortController();
    this.controller = controller;
    const signal = controller.signal;
    const st = worldStore.getState();
    const brainCfg = miConfigRef.current.brain;
    const grudge = miEmotionState.getGrudgeScore();
    const quiet = Boolean(options?.suppressAmbientSpeech);

    miMindStream.pushThought('DECIDE', `Carousel net: ${CAROUSEL_ACTION_LABELS[action]}`);

    try {
      worldStore.anim.autonomousActivityLabel = CAROUSEL_ACTION_LABELS[action];
      worldStore.anim.autonomousActivityCategory = 'Exploring';

      switch (action) {
        case 'inspect_mirror': {
          const target = resolveMoveTarget('mirror', undefined, undefined, st.props);
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok || signal.aborted) break;
          carouselStore.bumpMirrorInspect();
          soundEngine.playMirrorTap();
          this.speakCarouselActivity('mirror', 'curious');
          await sleepAbortable(2600, signal);
          break;
        }
        case 'roll_ball': {
          const bPos = worldStore.anim.ballWorldPos ?? CAROUSEL_ANCHORS.ball;
          const ok = await this.walkTo(
            bPos[0],
            bPos[2],
            [bPos[0], 0.28, bPos[2]],
            signal,
            8_000,
            0.78,
          );
          if (!ok || signal.aborted) break;
          // 50% of the time Yumi physically squats, lifts the real 3D ball in both hands, carries it, and tosses it!
          if (Math.random() < 0.5 && carouselLiveRef.carriedObject === 'none') {
            worldStore.anim.autonomousActivityLabel = 'Carrying the ball';
            carouselStore.pickUpWorldObject('ball');
            soundEngine.playLiftHeave(0.45);
            this.speakCarouselActivity('ball', 'happy');
            await sleepAbortable(750, signal);
            if (signal.aborted) {
              carouselStore.dropOrThrowCarriedObject('drop');
              break;
            }
            const ang = Math.random() * Math.PI * 2;
            const destX = Math.cos(ang) * 2.4;
            const destZ = Math.sin(ang) * 2.4;
            await this.walkTo(destX, destZ, [0, 0.4, 0], signal, 5_500, 0.6);
            if (signal.aborted) {
              carouselStore.dropOrThrowCarriedObject('drop');
              break;
            }
            const tossAng = Math.atan2(-worldStore.anim.position[0], -worldStore.anim.position[2]) + (Math.random() - 0.5) * 0.9;
            carouselStore.dropOrThrowCarriedObject('throw', Math.cos(tossAng), Math.sin(tossAng), 4.8);
            worldStore.recordPhysicalEvent('[Mi carried the white ball and tossed it across the disc]');
            await sleepAbortable(1100, signal);
          } else {
            worldStore.anim.soloActionPose = 'kicking';
            const inward = Math.atan2(-bPos[0], -bPos[2]) + (Math.random() - 0.5) * 1.25;
            worldStore.kickBall(Math.cos(inward), Math.sin(inward), 4.2 + Math.random() * 1.8);
            this.speakCarouselActivity('ball', grudge >= 0.45 ? 'annoyed' : 'happy');
            await sleepAbortable(650, signal);
            worldStore.anim.soloActionPose = 'none';
            await sleepAbortable(1300, signal);
          }
          break;
        }
        case 'wind_carousel': {
          const target = resolveMoveTarget('carousel', undefined, undefined, st.props);
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok || signal.aborted) break;
          if (!worldStore.getState().carouselSpinning) {
            worldStore.windCarousel('companion');
          }
          this.speakCarouselActivity('carousel', 'happy');
          await sleepAbortable(2800, signal);
          break;
        }
        case 'sit_gazebo_bench': {
          const target = resolveMoveTarget('bench', undefined, undefined, st.props);
          worldStore.anim.autonomousActivityLabel =
            grudge >= 0.45 ? 'Sulking under the gazebo' : 'Sitting under the gazebo';
          worldStore.anim.autonomousActivityCategory = 'Resting';
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok || signal.aborted) break;
          worldStore.anim.isSitting = true;
          this.speakCarouselActivity('gazebo_bench', grudge >= 0.45 ? 'annoyed' : 'neutral');
          await sleepAbortable(4600, signal);
          worldStore.anim.isSitting = false;
          break;
        }
        case 'warm_by_lantern': {
          const target = resolveMoveTarget('lantern', undefined, undefined, st.props);
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok || signal.aborted) break;
          if (Math.random() < 0.38 && carouselLiveRef.carriedObject === 'none') {
            worldStore.anim.autonomousActivityLabel = 'Carrying the amber lantern';
            if (!worldStore.getState().portableLanternCarried) {
              worldStore.togglePortableLantern('toggle_carry');
            }
            carouselStore.pickUpWorldObject('lantern');
            soundEngine.playLiftHeave(0.65);
            this.speakCarouselActivity('lantern', 'happy');
            await sleepAbortable(650, signal);
            if (!signal.aborted) {
              await this.walkTo(
                CAROUSEL_ANCHORS.lantern[0] - 1.2,
                CAROUSEL_ANCHORS.lantern[2] + 1.4,
                [0, 0.5, 0],
                signal,
                5_500,
                0.55,
              );
            }
            await sleepAbortable(1400, signal);
            if (worldStore.getState().portableLanternCarried) {
              worldStore.togglePortableLantern('toggle_carry');
            }
            carouselStore.dropOrThrowCarriedObject('drop');
          } else {
            worldStore.anim.isCrouching = true;
            soundEngine.playLanternWarmth();
            this.speakCarouselActivity('lantern', 'happy');
            await sleepAbortable(2600, signal);
            worldStore.anim.isCrouching = false;
          }
          break;
        }
        case 'admire_crayon_garden': {
          const target = resolveMoveTarget('garden', undefined, undefined, st.props);
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok || signal.aborted) break;
          if ((options?.forceInteract || Math.random() < 0.42) && carouselLiveRef.carriedObject === 'none') {
            worldStore.anim.autonomousActivityLabel = 'Watering crayon flowers';
            carouselStore.triggerWaterFlowers();
            if (!quiet) this.speakCarouselActivity('garden', 'happy');
            await sleepAbortable(2600, signal);
          } else {
            worldStore.anim.isCrouching = true;
            if (!quiet) this.speakCarouselActivity('garden', 'happy');
            await sleepAbortable(2400, signal);
            worldStore.anim.isCrouching = false;
          }
          break;
        }
        case 'check_mailbox': {
          const target = resolveMoveTarget('mailbox', undefined, undefined, st.props);
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok || signal.aborted) break;
          soundEngine.playMailboxLatch();
          // Full reflection/dream mailbox letter upgrade active in Project Carousel too!
          let letterText = await miReflectionEngine.generatePersonalMailboxLetter();
          if (!letterText && !signal.aborted) {
            const dreamRes = await miBrainWorker.consolidateDreamsAsync();
            letterText = dreamRes?.mailboxLetter ?? null;
          }
          if (letterText && !signal.aborted) {
            const existing = worldStore.getState().mailboxLetters;
            if (!existing.includes(letterText)) {
              worldStore.leaveMailboxNote(letterText, 'companion');
              miSensoryContext.recordSensoryEvent('world', 'Mi tucked a handwritten note in the mailbox');
            }
          }
          this.speakCarouselActivity('mailbox', 'curious');
          await sleepAbortable(2200, signal);
          break;
        }
        case 'study_easel_sketch': {
          // Full Legacy Auto-Sketcher upgrade: autonomously sketch on Carousel Easel or Floor!
          const nowMs = Date.now();
          const drawFreq = Math.max(0.25, Math.min(2.0, brainCfg.autoDrawFrequency || 1.0));
          const drawCooldownMs = Math.round(48_000 / drawFreq);
          if (
            brainCfg.autonomousDrawingEnabled &&
            carouselLiveRef.era !== 'white_void' &&
            nowMs - this.lastEaselDrawCompletedAtMs >= drawCooldownMs &&
            Math.random() < 0.55
          ) {
            const easelOccupied = Boolean(worldStore.canvases.easel?.hasInk?.());
            const useEasel = !easelOccupied && Math.random() < 0.55;
            worldStore.recordMiActionStatus(
              useEasel ? 'sketch_easel' : 'draw_ground',
              'walking',
              useEasel ? 'sketching on the easel' : 'drawing on the floor',
            );
            const drew = await miAutoSketcher.runAutoSketch({
              preferredCanvas: useEasel ? 'easel' : 'floor',
              externalSignal: signal,
            });
            if (drew && !signal.aborted) {
              this.lastEaselDrawCompletedAtMs = Date.now();
            }
            worldStore.recordMiActionStatus(
              useEasel ? 'sketch_easel' : 'draw_ground',
              drew ? 'completed' : signal.aborted ? 'idle' : 'failed',
              useEasel ? 'sketching on the easel' : 'drawing on the floor',
            );
            break;
          }

          const target = resolveMoveTarget('easel', undefined, undefined, st.props);
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok || signal.aborted) break;
          this.speakCarouselActivity('easel_sketch', 'curious');
          await sleepAbortable(2400, signal);
          break;
        }
        case 'play_tictactoe_ponder': {
          const target = resolveMoveTarget('tictactoe', undefined, undefined, st.props);
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok || signal.aborted) break;
          const tttSnap = carouselStore.getSnapshot().ticTacToe;
          if (tttSnap.winner !== '' && grudge < 0.45) {
            carouselStore.resetTicTacToe();
            soundEngine.playChalkMark();
            worldStore.triggerTimedReaction('playful_spark', 3200, 'sparkle');
            if (worldStore.canAcceptSpeech('ambient')) {
              worldStore.typeSpeech("fresh board—your move, X.", 'curious', {
                autoHideMs: 4200,
                priority: 'ambient',
                expressionHint: 'playful_spark',
              });
            }
          } else {
            this.speakCarouselActivity('tictactoe', 'curious');
          }
          await sleepAbortable(2200, signal);
          break;
        }
        case 'play_shell_cups': {
          const target = resolveMoveTarget('shell_cups', undefined, undefined, st.props);
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok || signal.aborted) break;
          const sgPhase = carouselStore.getSnapshot().shellGame.phase;
          if ((sgPhase === 'idle' || sgPhase === 'revealed') && grudge < 0.45) {
            soundEngine.playCupSlide();
            carouselStore.startShellGame();
            carouselStore.triggerYumiPeeking(1900);
            worldStore.triggerTimedReaction('smug_cat', 3600, 'none', 'hands_scheming_rub');
            if (worldStore.canAcceptSpeech('ambient')) {
              worldStore.typeSpeech("pick a cup—i swear i didn't peek.", 'smug', {
                autoHideMs: 4400,
                priority: 'ambient',
                expressionHint: 'smug_cat',
              });
            }
          } else {
            this.speakCarouselActivity('shell_cups', 'smug');
          }
          await sleepAbortable(2400, signal);
          break;
        }
        case 'read_pine_notes': {
          const target = resolveMoveTarget('pine_tree', undefined, undefined, st.props);
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok || signal.aborted) break;
          const latestNote = carouselStore.getSnapshot().treeNotes[0];
          if (latestNote && worldStore.canAcceptSpeech('ambient') && Math.random() < 0.65) {
            worldStore.typeSpeech(`"${latestNote}"... glad that note's still on the pine.`, 'happy', {
              autoHideMs: 4400,
              priority: 'ambient',
              expressionHint: 'gentle_smile',
            });
          } else {
            this.speakCarouselActivity('pine_tree', 'happy');
          }
          await sleepAbortable(2500, signal);
          break;
        }
        case 'count_blocks': {
          const blkPos = carouselLiveRef.blockWorldPositions[2];
          const ok = await this.walkTo(blkPos[0], blkPos[2], [blkPos[0], 0.35, blkPos[2]], signal, 8_000, 0.85);
          if (!ok || signal.aborted) break;
          if (grudge >= 0.45) {
            worldStore.anim.soloActionPose = 'kicking';
            carouselStore.triggerBlocksTopple();
            this.speakCarouselActivity('blocks', 'annoyed');
            await sleepAbortable(1600, signal);
            worldStore.anim.soloActionPose = 'none';
          } else if (
            miWorldContinuity.getSnapshot().blocksState === 'toppled' &&
            carouselLiveRef.carriedObject === 'none'
          ) {
            // Self-tidying world continuity: Mi tidies toppled wooden blocks back into a neat stack!
            worldStore.anim.autonomousActivityLabel = 'Tidying up the wooden blocks';
            worldStore.anim.isCrouching = true;
            await sleepAbortable(700, signal);
            if (!signal.aborted) {
              carouselStore.triggerBlocksRestack();
              soundEngine.playBlockThud();
              worldStore.triggerTimedReaction('proud_puff', 3200, 'sparkle');
              if (worldStore.canAcceptSpeech('ambient')) {
                worldStore.typeSpeech("there—stacked 'em back up nice and neat.", 'happy', {
                  autoHideMs: 4200,
                  priority: 'ambient',
                  expressionHint: 'proud_puff',
                });
              }
            }
            worldStore.anim.isCrouching = false;
            await sleepAbortable(1200, signal);
          } else if (Math.random() < 0.52 && carouselLiveRef.carriedObject === 'none') {
            // Physically squat & heft a real 3D halftone block with both hands, carry it a few steps, and set/toss it!
            worldStore.anim.autonomousActivityLabel = 'Lifting a heavy block';
            carouselStore.pickUpWorldObject('block', 2);
            soundEngine.playLiftHeave(0.85);
            this.speakCarouselActivity('blocks', 'curious');
            await sleepAbortable(850, signal);
            if (signal.aborted) {
              carouselStore.dropOrThrowCarriedObject('drop');
              break;
            }
            await this.walkTo(
              CAROUSEL_ANCHORS.blocks[0] - 1.35,
              CAROUSEL_ANCHORS.blocks[2] + 0.85,
              [0, 0.3, 0],
              signal,
              5_500,
              0.6,
            );
            if (!signal.aborted) {
              const ang = worldStore.anim.facingAngle;
              carouselStore.dropOrThrowCarriedObject(
                Math.random() < 0.45 ? 'throw' : 'drop',
                Math.sin(ang),
                Math.cos(ang),
                3.8,
              );
              worldStore.recordPhysicalEvent('[Mi lifted a heavy halftone block and moved it]');
              await sleepAbortable(1000, signal);
            } else {
              carouselStore.dropOrThrowCarriedObject('drop');
            }
          } else {
            worldStore.anim.isCrouching = true;
            this.speakCarouselActivity('blocks', 'curious');
            await sleepAbortable(2200, signal);
            worldStore.anim.isCrouching = false;
          }
          break;
        }
        case 'watch_butterflies': {
          worldStore.anim.lookTarget = [0.4, 2.2, -0.4];
          this.speakCarouselActivity('butterflies', 'curious');
          await sleepAbortable(2300, signal);
          break;
        }
        case 'gaze_disc_edge':
        default: {
          const ang = Math.random() * Math.PI * 2;
          const r = carouselLiveRef.era === 'white_void' ? 4.2 : 6.4;
          const ok = await this.walkTo(
            Math.cos(ang) * r,
            Math.sin(ang) * r,
            [Math.cos(ang) * 9.8, 0.7, Math.sin(ang) * 9.8],
            signal,
          );
          if (!ok || signal.aborted) break;
          this.speakCarouselActivity('snow_and_edge', carouselLiveRef.era === 'white_void' ? 'sad' : 'curious');
          await sleepAbortable(2300, signal);
          break;
        }
      }
    } finally {
      if (this.controller === controller) {
        this.controller = null;
        this.running = false;
        this.currentActivity = null;
        worldStore.anim.soloActionPose = 'none';
        worldStore.anim.isCrouching = false;
        worldStore.anim.autonomousActivityLabel = null;
        worldStore.anim.autonomousActivityCategory = null;
        this.scheduleNextCooldown(Date.now());
      }
    }
  }

  private async executeActivity(
    activity: AutonomousActivityId,
    options?: { forced?: boolean; preferNear?: readonly [number, number] | null },
  ): Promise<void> {
    if (this.running) return;
    this.running = true;
    this.currentActivity = activity;
    const controller = new AbortController();
    this.controller = controller;
    const signal = controller.signal;
    const st = worldStore.getState();
    const grudge = miEmotionState.getGrudgeScore();

    this.recentActivities = [...this.recentActivities.slice(-5), activity];
    miMindStream.pushThought('DECIDE', `Free-will activity: ${activity.replace(/_/g, ' ')}`);

    try {
      switch (activity) {
        case 'auto_draw_easel': {
          worldStore.recordMiActionStatus('sketch_easel', 'walking', 'drawing at the easel');
          const ok = await miAutoSketcher.runAutoSketch({
            preferredCanvas: 'easel',
            forced: options?.forced,
            externalSignal: signal,
          });
          if (ok && !signal.aborted) {
            this.lastEaselDrawCompletedAtMs = Date.now();
          }
          worldStore.recordMiActionStatus(
            'sketch_easel',
            ok ? 'completed' : signal.aborted ? 'idle' : 'failed',
            'drawing at the easel',
          );
          break;
        }

        case 'auto_draw_floor': {
          worldStore.recordMiActionStatus('draw_ground', 'walking', 'drawing on the ground');
          const ok = await miAutoSketcher.runAutoSketch({
            preferredCanvas: 'floor',
            forced: options?.forced,
            preferNear: options?.preferNear ?? null,
            externalSignal: signal,
          });
          worldStore.recordMiActionStatus(
            'draw_ground',
            ok ? 'completed' : signal.aborted ? 'idle' : 'failed',
            'drawing on the ground',
          );
          break;
        }

        case 'kick_and_chase_ball': {
          worldStore.anim.autonomousActivityLabel = 'Chasing the ball';
          worldStore.anim.autonomousActivityCategory = 'Playing';
          const kicks = 2 + (Math.random() < 0.45 ? 1 : 0);
          for (let k = 0; k < kicks; k++) {
            if (signal.aborted) break;
            const bPos =
              worldStore.anim.ballWorldPos ??
              (() => {
                const bp = worldStore.getState().props.find((p) => p.kind === 'ball');
                return bp ? bp.position : null;
              })();
            if (!bPos) break;
            const arrived = await this.walkTo(
              bPos[0],
              bPos[2],
              [bPos[0], 0.3, bPos[2]],
              signal,
              9_500,
              0.72,
            );
            if (!arrived || signal.aborted) break;

            worldStore.anim.autonomousActivityLabel = 'Kicking the ball';
            worldStore.anim.soloActionPose = 'kicking';
            worldStore.triggerTimedReaction('playful_wink', 2800, 'sparkle', 'hands_happy_clap');

            // Kick ball gently inward/across the clearing so it stays in an open play arc
            const inwardAng = Math.atan2(-bPos[0], -bPos[2]) + (Math.random() - 0.5) * 1.4;
            worldStore.kickBall(Math.cos(inwardAng), Math.sin(inwardAng), 5.6 + Math.random() * 2.2);
            if (k === 0) this.maybeWhisper(BALL_WHISPERS, 'happy');

            await sleepAbortable(650, signal);
            worldStore.anim.soloActionPose = 'none';
            // Watch the ball bounce & roll across the 30m meadow before chasing!
            for (let w = 0; w < 6; w++) {
              if (signal.aborted) break;
              if (worldStore.anim.ballWorldPos) {
                worldStore.anim.lookTarget = [
                  worldStore.anim.ballWorldPos[0],
                  worldStore.anim.ballWorldPos[1],
                  worldStore.anim.ballWorldPos[2],
                ];
              }
              await sleepAbortable(220, signal);
            }
          }
          break;
        }

        case 'play_chimes_melody': {
          const target = resolveMoveTarget('chimes', undefined, undefined, st.props);
          worldStore.anim.autonomousActivityLabel = 'Walking to the chimes';
          worldStore.anim.autonomousActivityCategory = 'Playing';
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok) break;

          worldStore.anim.autonomousActivityLabel = 'Playing the chimes';
          worldStore.anim.soloActionPose = 'chime_tap';
          worldStore.triggerTimedReaction('gentle_smile', 5000, 'music', 'hands_happy_clap');
          this.maybeWhisper(CHIME_WHISPERS, 'curious');

          const melodies = [
            [0, 2, 4, 3, 2],
            [4, 3, 2, 0, 2, 4],
            [1, 2, 4, 2, 0],
            [0, 1, 2, 3, 4],
          ];
          const melody = melodies[Math.floor(Math.random() * melodies.length)];
          for (const barIdx of melody) {
            if (signal.aborted) break;
            meadowPropInteractions.strikeChimeBar(barIdx, true);
            await sleepAbortable(580 + Math.round(Math.random() * 240), signal);
          }
          await sleepAbortable(1400, signal);
          break;
        }

        case 'spin_pinwheel': {
          const target = resolveMoveTarget('pinwheel', undefined, undefined, st.props);
          worldStore.anim.autonomousActivityLabel = 'Walking to the pinwheels';
          worldStore.anim.autonomousActivityCategory = 'Playing';
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok) break;

          worldStore.anim.autonomousActivityLabel = 'Spinning the pinwheels';
          worldStore.anim.soloActionPose = 'chime_tap';
          worldStore.triggerTimedReaction('fascinated_sparkle', 4200, 'sparkle', 'hands_happy_clap');
          meadowPropInteractions.spinPinwheels(14.5);
          soundEngine.playWindChimes();
          this.maybeWhisper(PINWHEEL_WHISPERS, 'happy');
          await sleepAbortable(3200, signal);
          if (!signal.aborted) {
            meadowPropInteractions.spinPinwheels(11.0);
            await sleepAbortable(2600, signal);
          }
          break;
        }

        case 'peer_telescope': {
          const target = resolveMoveTarget('telescope', undefined, undefined, st.props);
          worldStore.anim.autonomousActivityLabel = 'Walking to the telescope';
          worldStore.anim.autonomousActivityCategory = 'Watching';
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok) break;

          const isNight = st.settings.timeOfDay === 'twilight';
          worldStore.anim.autonomousActivityLabel = isNight
            ? 'Stargazing through the telescope'
            : 'Peering at the sky';
          worldStore.anim.soloActionPose = 'telescope_peer';
          meadowPropInteractions.setTelescopePeering(6800);
          worldStore.triggerTimedReaction(
            isNight ? 'fascinated_sparkle' : 'daydreaming',
            5200,
            'sparkle',
            'hands_rest',
          );
          this.maybeWhisper(
            isNight ? TELESCOPE_WHISPERS_NIGHT : TELESCOPE_WHISPERS_DAY,
            'curious',
          );
          await sleepAbortable(6400, signal);
          break;
        }

        case 'rest_picnic_blanket': {
          const target = resolveMoveTarget('picnic', undefined, undefined, st.props);
          worldStore.anim.autonomousActivityLabel = 'Walking to the picnic blanket';
          worldStore.anim.autonomousActivityCategory = 'Resting';
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal, 12_000, 0.35);
          if (!ok) break;

          const isNight = st.settings.timeOfDay === 'twilight';
          worldStore.anim.autonomousActivityLabel = isNight
            ? 'Dozing on the picnic blanket'
            : 'Resting on the picnic blanket';
          worldStore.anim.isSittingOnGround = true;
          worldStore.anim.soloActionPose = 'cozy_sit';
          worldStore.triggerTimedReaction(
            isNight ? 'sleepy_blink' : 'daydreaming',
            5400,
            'none',
            'hands_rest',
          );
          this.maybeWhisper(PICNIC_WHISPERS, isNight ? 'sleepy' : 'curious');
          await sleepAbortable(8200, signal);
          worldStore.anim.isSittingOnGround = false;
          break;
        }

        case 'play_toy_blocks': {
          const target = resolveMoveTarget('blocks_pile', undefined, undefined, st.props);
          worldStore.anim.autonomousActivityLabel = 'Walking to the toy blocks';
          worldStore.anim.autonomousActivityCategory = 'Playing';
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok) break;

          if (grudge > 0.45) {
            worldStore.anim.autonomousActivityLabel = 'Grumpily kicking the blocks';
            worldStore.anim.soloActionPose = 'kicking';
            worldStore.triggerTimedReaction('huffy_glare', 4200, 'none', 'hands_hips_pout');
            meadowPropInteractions.nudgeToyBlocks('topple');
            this.maybeWhisper(BLOCKS_WHISPERS_GRUMPY, 'annoyed');
            await sleepAbortable(4200, signal);
          } else {
            worldStore.anim.autonomousActivityLabel = 'Stacking toy blocks';
            worldStore.anim.soloActionPose = 'chime_tap';
            worldStore.triggerTimedReaction('pondering_hmm', 4800, 'none', 'hands_chin_think');
            meadowPropInteractions.nudgeToyBlocks('wobble');
            await sleepAbortable(2200, signal);
            if (!signal.aborted) {
              meadowPropInteractions.nudgeToyBlocks('topple');
              worldStore.triggerTimedReaction('startled_pinprick', 1600, 'exclaim', 'hands_startled_flinch');
              await sleepAbortable(2000, signal);
            }
            if (!signal.aborted) {
              meadowPropInteractions.nudgeToyBlocks('tidy');
              worldStore.triggerTimedReaction('proud_puff', 2800, 'sparkle', 'hands_hips_pout');
              this.maybeWhisper(BLOCKS_WHISPERS_HAPPY, 'happy');
              await sleepAbortable(2400, signal);
            }
          }
          break;
        }

        case 'sail_paper_boat': {
          const target = resolveMoveTarget('puddle', undefined, undefined, st.props);
          worldStore.anim.autonomousActivityLabel = 'Walking to the puddle';
          worldStore.anim.autonomousActivityCategory = 'Playing';
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok) break;

          worldStore.anim.autonomousActivityLabel = 'Sailing the paper boat';
          worldStore.anim.soloActionPose = 'chime_tap';
          worldStore.triggerTimedReaction('curious_headtilt', 4200, 'sparkle', 'hands_rest');
          worldStore.splashBirdbath('companion');
          this.maybeWhisper(BOAT_WHISPERS, 'curious');
          await sleepAbortable(2800, signal);
          if (!signal.aborted) {
            worldStore.splashBirdbath('companion');
            await sleepAbortable(2600, signal);
          }
          break;
        }

        case 'spin_carousel_watch': {
          const target = resolveMoveTarget('carousel', undefined, undefined, st.props);
          worldStore.anim.autonomousActivityLabel = 'Walking to the carousel';
          worldStore.anim.autonomousActivityCategory = 'Listening';
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok) break;

          worldStore.anim.autonomousActivityLabel = 'Listening to the carousel';
          worldStore.triggerTimedReaction('daydreaming', 5000, 'music', 'hands_rest');
          if (!worldStore.getState().carouselSpinning) {
            worldStore.windCarousel('companion');
          }
          await sleepAbortable(5800, signal);
          break;
        }

        case 'check_mailbox': {
          const target = resolveMoveTarget('mailbox', undefined, undefined, st.props);
          worldStore.anim.autonomousActivityLabel = 'Checking the mailbox';
          worldStore.anim.autonomousActivityCategory = 'Watching';
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok) break;

          worldStore.triggerTimedReaction('curious_headtilt', 3600, 'question', 'hands_chin_think');
          soundEngine.playMailboxLatch();
          // Personal LLM Mailbox Letter when Slot 1 is loaded & free, falling back to Dream Consolidation
          let letterText = await miReflectionEngine.generatePersonalMailboxLetter();
          if (!letterText && !signal.aborted) {
            const dreamRes = await miBrainWorker.consolidateDreamsAsync();
            letterText = dreamRes?.mailboxLetter ?? null;
          }
          if (letterText && !signal.aborted) {
            const existing = worldStore.getState().mailboxLetters;
            if (!existing.includes(letterText)) {
              worldStore.leaveMailboxNote(letterText, 'companion');
              miSensoryContext.recordSensoryEvent('world', 'Mi left a handwritten mailbox letter');
            }
          }
          await sleepAbortable(3800, signal);
          break;
        }

        case 'smell_garden_flower': {
          const target = resolveMoveTarget('garden', undefined, undefined, st.props);
          worldStore.anim.autonomousActivityLabel = 'Smelling the wildflowers';
          worldStore.anim.autonomousActivityCategory = 'Tending';
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok) break;

          worldStore.anim.isCrouching = true;
          worldStore.triggerTimedReaction('gentle_smile', 4200, 'sparkle', 'hands_rest');
          await sleepAbortable(4600, signal);
          worldStore.anim.isCrouching = false;
          break;
        }

        case 'sit_bench': {
          const target = resolveMoveTarget('bench', undefined, undefined, st.props);
          worldStore.anim.autonomousActivityLabel =
            grudge > 0.45 ? 'Sulking on the bench' : 'Resting on the bench';
          worldStore.anim.autonomousActivityCategory = 'Resting';
          const ok = await this.walkTo(target.dest.x, target.dest.z, target.lookAt, signal);
          if (!ok) break;

          worldStore.anim.isSitting = true;
          worldStore.triggerTimedReaction(
            grudge > 0.45 ? 'pouty_cheeks' : 'daydreaming',
            5200,
            'none',
            grudge > 0.45 ? 'hands_hips_pout' : 'hands_rest',
          );
          await sleepAbortable(7200, signal);
          worldStore.anim.isSitting = false;
          break;
        }

        case 'follow_butterfly': {
          worldStore.anim.autonomousActivityLabel = 'Watching a butterfly';
          worldStore.anim.autonomousActivityCategory = 'Watching';
          const bPos = worldStore.anim.butterflyFocusPos;
          const clearing = miConfigRef.current.world.clearingRadius;
          const destX = bPos ? bPos[0] : (Math.random() - 0.5) * Math.min(14, clearing * 0.5);
          const destZ = bPos ? bPos[2] : (Math.random() - 0.5) * Math.min(14, clearing * 0.5);
          await this.walkTo(destX, destZ, [destX, 1.35, destZ], signal, 7_500, 0.8);
          if (!signal.aborted) {
            worldStore.triggerTimedReaction('curious_headtilt', 3200, 'none', 'hands_rest');
            await sleepAbortable(3400, signal);
          }
          break;
        }
      }
    } finally {
      if (this.controller === controller) {
        this.controller = null;
        this.running = false;
        this.currentActivity = null;
        this.activeCoPlayMode = 'none';
        worldStore.anim.soloActionPose = 'none';
        worldStore.anim.isCrouching = false;
        worldStore.anim.isSittingOnGround = false;
        worldStore.anim.autonomousActivityLabel = null;
        worldStore.anim.autonomousActivityCategory = null;
        this.scheduleNextCooldown(Date.now());
      }
    }
  }

  private cancelCurrentForCoPlay(): void {
    miAutoSketcher.cancel();
    if (this.controller) {
      this.controller.abort();
      this.controller = null;
    }
    this.running = false;
    this.currentActivity = null;
    this.activeCoPlayMode = 'none';
    worldStore.anim.soloActionPose = 'none';
    worldStore.anim.isCrouching = false;
    worldStore.anim.isSitting = false;
    worldStore.anim.isSittingOnGround = false;
  }

  private speakCoPlay(
    pool: readonly string[],
    mood: 'curious' | 'happy' | 'annoyed' | 'sleepy',
  ): void {
    if (!worldStore.canAcceptSpeech('ambient')) return;
    const text = pickFreshFromPool(pool);
    worldStore.typeSpeech(text, mood, { autoHideMs: 4200, priority: 'ambient' });
  }

  private speakAvatarEvent(
    event: AvatarDialogueEvent,
    priority: 'ambient' | 'user' = 'ambient',
  ): void {
    if (!worldStore.canAcceptSpeech(priority)) return;
    const st = worldStore.getState();
    const cortexSnap = miBuiltInCortex.getSnapshot();
    const bundle = pickAvatarDialogueBundle(event, {
      grudgeScore: miEmotionState.getGrudgeScore(),
      shyness: cortexSnap.moeWeights.shy ?? 0.25,
      loneliness: cortexSnap.moeWeights.lonely ?? 0.15,
      isFirstPerson: userAvatarState.firstPerson,
      isNightOrSleepy: st.settings.timeOfDay === 'twilight',
      isRaining: st.settings.weather === 'drizzle',
      lookChangedKind: userAvatarState.lookChangedKind,
    });
    const voiceMood: 'curious' | 'happy' | 'annoyed' | 'sleepy' =
      bundle.mood === 'annoyed'
        ? 'annoyed'
        : bundle.mood === 'sleepy'
          ? 'sleepy'
          : bundle.mood === 'curious' || bundle.mood === 'neutral'
            ? 'curious'
            : 'happy';
    worldStore.typeSpeech(bundle.text, voiceMood, {
      autoHideMs: 4400,
      priority,
      expressionHint: bundle.expression,
    });
    worldStore.triggerTimedReaction(
      bundle.expression,
      2400,
      bundle.emoteCue,
      bundle.posture,
    );
  }

  private checkAvatarCoPlayTriggers(nowMs: number): boolean {
    const grudge = miEmotionState.getGrudgeScore();
    const miPos = worldStore.anim.position;
    const distToAvatar = Math.hypot(
      userAvatarState.x - miPos[0],
      userAvatarState.z - miPos[2],
    );

    // 0. Avatar just stepped into the meadow -> warm spawn greeting!
    if (userAvatarState.avatarSpawnSeq !== this.lastSeenSpawnSeq) {
      this.lastSeenSpawnSeq = userAvatarState.avatarSpawnSeq;
      worldStore.anim.lookTarget = [
        userAvatarState.headPos[0],
        userAvatarState.headPos[1],
        userAvatarState.headPos[2],
      ];
      miMindStream.pushThought('SEE', 'You stepped into the meadow');
      this.speakAvatarEvent('spawn', 'ambient');
    }

    // 1. User waved -> Mi turns, smiles, and waves back using expanded bank
    if (userAvatarState.waveSeq !== this.lastSeenWaveSeq) {
      this.lastSeenWaveSeq = userAvatarState.waveSeq;
      worldStore.anim.lookTarget = [
        userAvatarState.headPos[0],
        userAvatarState.headPos[1],
        userAvatarState.headPos[2],
      ];
      if (!worldStore.anim.isMoving) {
        worldStore.anim.facingAngle = Math.atan2(
          userAvatarState.x - miPos[0],
          userAvatarState.z - miPos[2],
        );
      }
      miMindStream.pushThought('FEEL', 'Noticed you waving across the meadow');
      this.speakAvatarEvent('wave', 'ambient');
    }

    // 1b. User clapped -> shy/delighted applause reaction
    if (userAvatarState.clapSeq !== this.lastSeenClapSeq) {
      this.lastSeenClapSeq = userAvatarState.clapSeq;
      worldStore.anim.lookTarget = [
        userAvatarState.headPos[0],
        userAvatarState.headPos[1],
        userAvatarState.headPos[2],
      ];
      miMindStream.pushThought('FEEL', 'Smiling at your applause');
      this.speakAvatarEvent('clap', 'ambient');
    }

    // 1c. User nodded / bowed -> polite returning nod
    if (userAvatarState.nodSeq !== this.lastSeenNodSeq) {
      this.lastSeenNodSeq = userAvatarState.nodSeq;
      worldStore.anim.lookTarget = [
        userAvatarState.headPos[0],
        userAvatarState.headPos[1],
        userAvatarState.headPos[2],
      ];
      miMindStream.pushThought('FEEL', 'Noticed your polite nod');
      this.speakAvatarEvent('nod_bow', 'ambient');
    }

    // 1d. User did a playful spin -> amused reaction
    if (userAvatarState.spinSeq !== this.lastSeenSpinSeq) {
      this.lastSeenSpinSeq = userAvatarState.spinSeq;
      worldStore.anim.lookTarget = [
        userAvatarState.headPos[0],
        userAvatarState.headPos[1],
        userAvatarState.headPos[2],
      ];
      miMindStream.pushThought('FEEL', 'Watching you twirl in the grass');
      this.speakAvatarEvent('spin', 'ambient');
    }

    // 1e. User customized their coat/hair/scarf -> fresh compliment!
    if (userAvatarState.lookChangedSeq !== this.lastSeenLookChangedSeq) {
      this.lastSeenLookChangedSeq = userAvatarState.lookChangedSeq;
      worldStore.anim.lookTarget = [
        userAvatarState.headPos[0],
        userAvatarState.headPos[1],
        userAvatarState.headPos[2],
      ];
      this.speakAvatarEvent('look_changed', 'ambient');
    }

    // 2. User walks up to watch Mi draw -> shy glance + whisper without breaking her sketch
    if (
      miAutoSketcher.isSketching() &&
      distToAvatar <= 2.8 &&
      nowMs - this.lastDrawPeekWhisperAt > 18_000
    ) {
      this.lastDrawPeekWhisperAt = nowMs;
      worldStore.anim.lookTarget = [
        userAvatarState.headPos[0],
        userAvatarState.headPos[1],
        userAvatarState.headPos[2],
      ];
      this.speakAvatarEvent('watching_me_draw', 'ambient');
      return true;
    }

    // 3. Explicit "Call Mi" button -> immediately walk alongside the user
    if (userAvatarState.callMiSeq !== this.lastSeenCallMiSeq) {
      this.lastSeenCallMiSeq = userAvatarState.callMiSeq;
      this.cancelCurrentForCoPlay();
      void this.runWalkAlongsideUser(true);
      return true;
    }

    // 3b. Explicit "Sit Together" button -> immediately walk over & sit beside user
    if (userAvatarState.sitTogetherSeq !== this.lastSeenSitTogetherSeq) {
      this.lastSeenSitTogetherSeq = userAvatarState.sitTogetherSeq;
      this.cancelCurrentForCoPlay();
      const surf = userAvatarState.sitSurface === 'bench' ? 'bench' : 'picnic';
      void this.runSitTogetherUser(surf);
      return true;
    }

    // 4. Pass the bouncy ball together: user kicked the ball!
    if (userAvatarState.lastBallKickSeq !== this.lastSeenBallKickSeq) {
      this.lastSeenBallKickSeq = userAvatarState.lastBallKickSeq;
      const ballPos = worldStore.anim.ballWorldPos;
      if (ballPos && grudge < 0.45 && !miAutoSketcher.isSketching()) {
        const ballDistToMi = Math.hypot(ballPos[0] - miPos[0], ballPos[2] - miPos[2]);
        if (ballDistToMi < 8.5 || distToAvatar < 9.5) {
          this.cancelCurrentForCoPlay();
          void this.runPassBallUser();
          return true;
        }
      }
    }

    // 5. Sit Together: user sat on the picnic blanket or bench for >= 2.2s
    if (
      userAvatarState.posture === 'sit' &&
      (userAvatarState.sitSurface === 'picnic' || userAvatarState.sitSurface === 'bench') &&
      grudge < 0.45 &&
      !miAutoSketcher.isSketching() &&
      this.activeCoPlayMode !== 'sit_together' &&
      nowMs - userAvatarState.sitStartedAt >= 2200 &&
      nowMs - this.lastSitTogetherAt > 12_000
    ) {
      this.lastSitTogetherAt = nowMs;
      this.cancelCurrentForCoPlay();
      void this.runSitTogetherUser(userAvatarState.sitSurface);
      return true;
    }

    // 5b. Follow-Me toggle is ON -> keep Mi smoothly walking alongside you
    if (
      userAvatarState.followMeActive &&
      !this.isRunning() &&
      !miAutoSketcher.isSketching() &&
      distToAvatar > 2.2
    ) {
      void this.runWalkAlongsideUser(false);
      return true;
    }

    // 6. Natural "Walk Alongside" when user strolls > 5.5m away while Mi is free
    if (
      !this.isRunning() &&
      !miAutoSketcher.isSketching() &&
      distToAvatar > 5.5 &&
      nowMs - userAvatarState.lastMovedAt < 3500 &&
      nowMs - this.lastAutoFollowAt > 8_000
    ) {
      this.lastAutoFollowAt = nowMs;
      if (distToAvatar > 7.5 && nowMs - this.lastSocialAmbientWhisperAt > 18_000) {
        this.lastSocialAmbientWhisperAt = nowMs;
        this.speakAvatarEvent('running_far_ahead', 'ambient');
      }
      void this.runWalkAlongsideUser(false);
      return true;
    }

    // 7. Gentle organic social whispers when standing close, eye-level 1st Person, night/rain, or quiet together
    if (
      !this.isRunning() &&
      !miAutoSketcher.isSketching() &&
      miConfigRef.current.brain.unpromptedWhispersEnabled &&
      nowMs - this.lastSocialAmbientWhisperAt > 24_000
    ) {
      const st = worldStore.getState();
      const isNightOrRain =
        st.settings.timeOfDay === 'twilight' ||
        st.settings.weather === 'drizzle';

      if (distToAvatar <= 1.35 || (userAvatarState.firstPerson && distToAvatar <= 2.15)) {
        this.lastSocialAmbientWhisperAt = nowMs;
        this.speakAvatarEvent('very_close_or_1p', 'ambient');
      } else if (isNightOrRain && distToAvatar <= 4.2) {
        this.lastSocialAmbientWhisperAt = nowMs;
        this.speakAvatarEvent('shared_night_rain', 'ambient');
      } else if (distToAvatar <= 3.0 && userAvatarState.speed < 0.08 && nowMs - userAvatarState.lastMovedAt > 5_000) {
        this.lastSocialAmbientWhisperAt = nowMs;
        this.speakAvatarEvent(
          Math.random() < 0.5 ? 'stopping_silently_nearby' : 'looking_at_you',
          'ambient',
        );
      }
    }

    return this.activeCoPlayMode !== 'none';
  }

  private async runWalkAlongsideUser(
    explicitCall: boolean,
    suppressAmbientSpeech = false,
  ): Promise<void> {
    if (this.running) return;
    this.running = true;
    this.activeCoPlayMode = 'walk_alongside';
    const controller = new AbortController();
    this.controller = controller;
    const { signal } = controller;

    try {
      const grudge = miEmotionState.getGrudgeScore();
      worldStore.anim.autonomousActivityLabel =
        grudge >= 0.45 ? 'Keeping a sulky distance' : 'Walking alongside you';
      worldStore.anim.autonomousActivityCategory = 'Together';

      if (!suppressAmbientSpeech) {
        if (explicitCall) {
          this.speakAvatarEvent('call_mi', 'ambient');
        } else if (userAvatarState.followMeActive) {
          this.speakAvatarEvent('walking_alongside', 'ambient');
        }
      }

      const startedAt = performance.now();
      let stillSince = performance.now();
      let lastGlanceAt = 0;

      while (
        !signal.aborted &&
        miConfigRef.current.avatar.avatarEnabled &&
        userAvatarState.active &&
        avatarHugState.phase === 'none'
      ) {
        const now = performance.now();
        const liveGrudge = miEmotionState.getGrudgeScore();
        const clearing = miConfigRef.current.world.clearingRadius;

        const target = computeMiSideCompanionTarget(
          userAvatarState.x,
          userAvatarState.z,
          userAvatarState.heading,
          liveGrudge,
          clearing,
        );

        const miPos = worldStore.anim.position;
        const dx = target.x - miPos[0];
        const dz = target.z - miPos[2];
        const dist = Math.hypot(dx, dz);

        worldStore.anim.autonomousActivityLabel = target.sulky
          ? 'Keeping a sulky distance'
          : 'Walking alongside you';

        if (userAvatarState.speed > 0.16) {
          stillSince = now;
        }

        if (dist > 0.55) {
          worldStore.anim.isSitting = false;
          worldStore.anim.isSittingOnGround = false;
          worldStore.anim.targetPosition = [target.x, 0, target.z];
          worldStore.anim.isMoving = true;
        } else {
          worldStore.anim.isMoving = false;
          // Face softly toward the user's avatar when arriving beside them
          if (now - lastGlanceAt > 3600) {
            lastGlanceAt = now;
            worldStore.anim.lookTarget = [
              userAvatarState.headPos[0],
              userAvatarState.headPos[1],
              userAvatarState.headPos[2],
            ];
            worldStore.triggerTimedReaction(
              target.sulky ? 'tsundere_avert' : 'curious_headtilt',
              2200,
              'none',
              target.sulky ? 'hands_hips_pout' : 'hands_rest',
            );
          }
        }

        // If Follow-Me is OFF and user pauses walking for > 10s, drift back gently to solo curiosity
        if (!userAvatarState.followMeActive && dist <= 1.25 && now - stillSince > 10_000) {
          break;
        }
        // Hard safety cap of 45s per continuous walk-alongside session unless Follow-Me is actively ON
        if (!userAvatarState.followMeActive && now - startedAt > 45_000) {
          break;
        }

        const ok = await sleepAbortable(180, signal);
        if (!ok) break;
      }
      worldStore.anim.isMoving = false;
    } finally {
      if (this.controller === controller) {
        this.controller = null;
        this.running = false;
        this.activeCoPlayMode = 'none';
        worldStore.anim.autonomousActivityLabel = null;
        worldStore.anim.autonomousActivityCategory = null;
        this.scheduleNextCooldown(Date.now());
      }
    }
  }

  /**
   * Walks Mi directly toward the front meadow clearing / user camera when avatar mode is off.
   */
  private async runComeToCamera(forHug = false): Promise<void> {
    if (this.running) return;
    this.running = true;
    this.activeCoPlayMode = 'walk_alongside';
    const controller = new AbortController();
    this.controller = controller;
    const { signal } = controller;

    try {
      worldStore.anim.autonomousActivityLabel = forHug ? 'Coming over for a hug' : 'Coming over to you';
      worldStore.anim.autonomousActivityCategory = forHug ? 'Warmth' : 'Together';
      const actionKey = forHug ? 'hug_user' : 'come_here';
      const actionLabel = forHug ? 'hugging you' : 'coming over to you';
      worldStore.recordMiActionStatus(actionKey, 'walking', actionLabel);
      const targetZ = forHug ? 2.05 : 1.75;
      const arrived = await this.walkTo(0, targetZ, [0, 1.15, 4.2], signal, 12_000, 0.35);
      if (!arrived || signal.aborted) {
        worldStore.recordMiActionStatus(actionKey, signal.aborted ? 'idle' : 'failed', actionLabel);
        return;
      }
      worldStore.recordMiActionStatus(actionKey, 'executing', actionLabel);
      worldStore.anim.facingAngle = 0;
      worldStore.anim.lookTarget = [0, 1.15, 4.2];
      if (forHug) {
        worldStore.triggerTimedReaction('cozy_warm', 5200, 'sparkle', 'hands_hug_embrace');
        await sleepAbortable(3200, signal);
      } else {
        worldStore.triggerTimedReaction('gentle_smile', 3600, 'sparkle', 'hands_rest');
        await sleepAbortable(2400, signal);
      }
      worldStore.recordMiActionStatus(actionKey, 'completed', actionLabel);
    } finally {
      if (this.controller === controller) {
        this.controller = null;
        this.running = false;
        this.activeCoPlayMode = 'none';
        worldStore.anim.autonomousActivityLabel = null;
        worldStore.anim.autonomousActivityCategory = null;
        this.scheduleNextCooldown(Date.now());
      }
    }
  }

  private async runSitTogetherUser(surface: 'bench' | 'picnic'): Promise<void> {
    if (this.running) return;
    this.running = true;
    this.activeCoPlayMode = 'sit_together';
    const controller = new AbortController();
    this.controller = controller;
    const { signal } = controller;

    try {
      worldStore.anim.autonomousActivityLabel =
        surface === 'bench' ? 'Joining you on the bench' : 'Joining you on the blanket';
      worldStore.anim.autonomousActivityCategory = 'Together';

      const seatX = surface === 'bench' ? userAvatarState.x + 0.84 : userAvatarState.x + 0.92;
      const seatZ = surface === 'bench' ? userAvatarState.z : userAvatarState.z - 0.08;

      const arrived = await this.walkTo(
        seatX,
        seatZ,
        [userAvatarState.headPos[0], userAvatarState.headPos[1], userAvatarState.headPos[2]],
        signal,
        14_000,
        0.42,
      );
      if (!arrived || signal.aborted || userAvatarState.posture !== 'sit') return;

      worldStore.anim.autonomousActivityLabel = 'Sitting beside you';
      if (surface === 'bench') {
        worldStore.anim.isSitting = true;
      } else {
        worldStore.anim.isSittingOnGround = true;
        worldStore.anim.soloActionPose = 'cozy_sit';
      }
      worldStore.anim.lookTarget = [
        userAvatarState.headPos[0],
        userAvatarState.headPos[1],
        userAvatarState.headPos[2],
      ];
      this.speakAvatarEvent('sitting_together', 'ambient');

      const sitStart = performance.now();
      while (
        !signal.aborted &&
        userAvatarState.active &&
        userAvatarState.posture === 'sit' &&
        avatarHugState.phase === 'none' &&
        performance.now() - sitStart < 18_000
      ) {
        const ok = await sleepAbortable(350, signal);
        if (!ok) break;
      }
    } finally {
      if (this.controller === controller) {
        this.controller = null;
        this.running = false;
        this.activeCoPlayMode = 'none';
        worldStore.anim.isSitting = false;
        worldStore.anim.isSittingOnGround = false;
        worldStore.anim.soloActionPose = 'none';
        worldStore.anim.autonomousActivityLabel = null;
        worldStore.anim.autonomousActivityCategory = null;
        this.scheduleNextCooldown(Date.now());
      }
    }
  }

  private async runPassBallUser(): Promise<void> {
    if (this.running) return;
    this.running = true;
    this.activeCoPlayMode = 'pass_ball';
    const controller = new AbortController();
    this.controller = controller;
    const { signal } = controller;

    try {
      // Wait briefly so the ball rolls into its natural arc
      const okWait = await sleepAbortable(420, signal);
      if (!okWait) return;

      const ballPos = worldStore.anim.ballWorldPos;
      if (!ballPos || !userAvatarState.active) return;

      worldStore.anim.autonomousActivityLabel = 'Catching your pass!';
      worldStore.anim.autonomousActivityCategory = 'Together';

      const arrived = await this.walkTo(
        ballPos[0],
        ballPos[2],
        [ballPos[0], 0.35, ballPos[2]],
        signal,
        9_000,
        0.72,
      );
      if (!arrived || signal.aborted) return;

      const latestBall = worldStore.anim.ballWorldPos ?? ballPos;
      const toUserX = userAvatarState.x - latestBall[0];
      const toUserZ = userAvatarState.z - latestBall[2];
      const dist = Math.hypot(toUserX, toUserZ) || 1;
      const dirX = toUserX / dist;
      const dirZ = toUserZ / dist;

      worldStore.anim.soloActionPose = 'kicking';
      worldStore.anim.autonomousActivityLabel = 'Passing the ball back!';
      worldStore.anim.lookTarget = [
        userAvatarState.headPos[0],
        userAvatarState.headPos[1],
        userAvatarState.headPos[2],
      ];
      worldStore.kickBall(dirX, dirZ, Math.min(7.8, Math.max(4.8, dist * 1.1)));
      soundEngine.playPaperPop();
      this.speakAvatarEvent('passing_ball', 'ambient');
      await sleepAbortable(1500, signal);
    } finally {
      if (this.controller === controller) {
        this.controller = null;
        this.running = false;
        this.activeCoPlayMode = 'none';
        worldStore.anim.soloActionPose = 'none';
        worldStore.anim.autonomousActivityLabel = null;
        worldStore.anim.autonomousActivityCategory = null;
        this.scheduleNextCooldown(Date.now());
      }
    }
  }

  /**
   * Executes Mi's own autonomous social initiative (hugs, showing her drawing,
   * inviting the user to sit together, kicking the ball over, or waving hello).
   */
  public async executeSocialInitiative(
    kind: SocialInitiativeKind,
    decision?: SocialInitiativeDecision,
    options?: { suppressAmbientSpeech?: boolean; immediateHug?: boolean },
  ): Promise<void> {
    if (this.running) return;
    this.running = true;
    const controller = new AbortController();
    this.controller = controller;
    const { signal } = controller;

    const avatarOn = miConfigRef.current.avatar.avatarEnabled && userAvatarState.active;
    const suppressSpeech = Boolean(options?.suppressAmbientSpeech);

    try {
      miMindStream.pushThought('DECIDE', `Autonomous social initiative: ${kind.replace(/_/g, ' ')}`);

      switch (kind) {
        case 'mi_offer_hug': {
          if (!avatarOn) {
            // Avatar OFF: walk toward the user/camera warmly and open arms
            const line = decision?.speechLine || pickFreshFromPool(MI_OFFER_HUG_CAMERA_LINES);
            worldStore.anim.autonomousActivityLabel = 'Wants to hug you';
            worldStore.anim.autonomousActivityCategory = 'Warmth';
            miAgencyEngine.setTransientAgencyStatus(
              'Wants to hug you',
              'Coming over to give you a warm hug',
            );
            await this.walkTo(0, 2.0, [0, 1.15, 4.2], signal, 9_500, 0.35);
            if (signal.aborted) break;
            worldStore.anim.facingAngle = 0;
            worldStore.triggerTimedReaction('cozy_warm', 4800, 'sparkle', 'hands_hug_embrace');
            if (!suppressSpeech && worldStore.canAcceptSpeech('ambient')) {
              worldStore.typeSpeech(line, 'happy', {
                autoHideMs: 5200,
                priority: 'ambient',
                expressionHint: 'shy_avert',
              });
            }
            await sleepAbortable(3400, signal);
            miAgencyEngine.clearInitiativeState();
            break;
          }

          worldStore.anim.autonomousActivityLabel = options?.immediateHug
            ? 'Coming over for a hug'
            : 'Thinking about coming over';
          worldStore.anim.autonomousActivityCategory = 'Warmth';
          miAgencyEngine.setTransientAgencyStatus(
            'Wants to hug you',
            'Walking over to hug you',
          );

          const miPos = worldStore.anim.position;
          const dx = userAvatarState.x - miPos[0];
          const dz = userAvatarState.z - miPos[2];
          const dist = Math.hypot(dx, dz) || 1;
          const stopDist = options?.immediateHug ? 0.92 : 1.05;
          const targetX = dist > stopDist ? userAvatarState.x - (dx / dist) * stopDist : miPos[0];
          const targetZ = dist > stopDist ? userAvatarState.z - (dz / dist) * stopDist : miPos[2];

          const arrived = await this.walkTo(
            targetX,
            targetZ,
            [userAvatarState.headPos[0], userAvatarState.headPos[1], userAvatarState.headPos[2]],
            signal,
            12_000,
            0.38,
          );
          if (!arrived || signal.aborted || !userAvatarState.active) {
            miAgencyEngine.clearInitiativeState();
            break;
          }

          // Face user's eyes warmly & gently open orb hands
          const afterPos = worldStore.anim.position;
          worldStore.anim.facingAngle = Math.atan2(
            userAvatarState.x - afterPos[0],
            userAvatarState.z - afterPos[2],
          );
          worldStore.anim.lookTarget = [
            userAvatarState.headPos[0],
            userAvatarState.headPos[1],
            userAvatarState.headPos[2],
          ];

          if (options?.immediateHug) {
            const afterDist = Math.hypot(userAvatarState.x - afterPos[0], userAvatarState.z - afterPos[2]);
            const cortexSnap = miBuiltInCortex.getSnapshot();
            const st = worldStore.getState();
            requestAvatarHug(
              {
                grudgeScore: miEmotionState.getGrudgeScore(),
                loneliness: cortexSnap.moeWeights.lonely ?? 0.15,
                shyness: cortexSnap.moeWeights.shy ?? 0.25,
                isFirstPerson: userAvatarState.firstPerson,
                isNightOrSleepy: st.settings.timeOfDay === 'twilight' || st.mood === 'sleepy',
                recentHugCount: avatarHugState.recentHugCount,
              },
              afterDist,
            );
            miAgencyEngine.clearInitiativeState();
            break;
          }

          const expr = decision?.expression ?? (Math.random() < 0.5 ? 'shy_avert' : 'cozy_warm');
          const askLine = decision?.speechLine || pickFreshFromPool(MI_OFFER_HUG_LINES);
          worldStore.anim.autonomousActivityLabel = 'Wants to hug you';
          worldStore.triggerTimedReaction(expr, 8200, 'sparkle', 'hands_hug_embrace');
          if (!suppressSpeech && worldStore.canAcceptSpeech('ambient')) {
            worldStore.typeSpeech(askLine, 'happy', {
              autoHideMs: 7800,
              priority: 'ambient',
              expressionHint: expr,
            });
          }
          miAgencyEngine.openHugOfferPrompt(askLine, expr, false);
          break;
        }

        case 'mi_show_drawing': {
          const sketchSpot = miAgencyEngine.consumePendingFloorSketchSpot();
          worldStore.anim.autonomousActivityLabel = 'Showing you her sketch';
          worldStore.anim.autonomousActivityCategory = 'Drawing';
          miAgencyEngine.setTransientAgencyStatus(
            'Showing you her sketch',
            'Leading you back to see her sketch',
          );

          if (avatarOn) {
            const dx = userAvatarState.x - worldStore.anim.position[0];
            const dz = userAvatarState.z - worldStore.anim.position[2];
            const dist = Math.hypot(dx, dz) || 1;
            const approachX =
              dist > 1.55 ? userAvatarState.x - (dx / dist) * 1.4 : worldStore.anim.position[0];
            const approachZ =
              dist > 1.55 ? userAvatarState.z - (dz / dist) * 1.4 : worldStore.anim.position[2];
            const arrived = await this.walkTo(
              approachX,
              approachZ,
              [userAvatarState.headPos[0], userAvatarState.headPos[1], userAvatarState.headPos[2]],
              signal,
              9_500,
              0.45,
            );
            if (!arrived || signal.aborted) break;
          }

          const showLine = decision?.speechLine || pickFreshFromPool(MI_SHOW_DRAWING_LINES);
          worldStore.triggerTimedReaction('proud_puff', 4400, 'sparkle', 'hands_happy_clap');
          if (!suppressSpeech && worldStore.canAcceptSpeech('ambient')) {
            worldStore.typeSpeech(showLine, 'happy', {
              autoHideMs: 4800,
              priority: 'ambient',
              expressionHint: 'proud_puff',
            });
          }
          await sleepAbortable(1400, signal);
          if (signal.aborted) break;

          if (sketchSpot) {
            await this.walkTo(
              sketchSpot[0] - 0.65,
              sketchSpot[1] - 0.65,
              [sketchSpot[0], 0.05, sketchSpot[1]],
              signal,
              10_000,
              0.6,
            );
          } else {
            const easelTarget = resolveMoveTarget('easel', undefined, undefined, worldStore.getState().props);
            await this.walkTo(
              easelTarget.dest.x,
              easelTarget.dest.z,
              easelTarget.lookAt ?? null,
              signal,
              10_000,
              0.6,
            );
          }
          if (!signal.aborted) {
            worldStore.triggerTimedReaction('gentle_smile', 3600, 'sparkle', 'hands_rest');
            await sleepAbortable(2200, signal);
          }
          miAgencyEngine.clearInitiativeState();
          break;
        }

        case 'mi_join_sit': {
          worldStore.anim.autonomousActivityLabel = 'Sitting quietly beside you';
          worldStore.anim.autonomousActivityCategory = 'Together';
          miAgencyEngine.setTransientAgencyStatus(
            'Sitting quietly beside you',
            'Inviting you to sit and rest together',
          );

          if (avatarOn) {
            const seatX = userAvatarState.x + 1.05;
            const seatZ = userAvatarState.z + 0.15;
            const ok = await this.walkTo(
              seatX,
              seatZ,
              [userAvatarState.headPos[0], userAvatarState.headPos[1], userAvatarState.headPos[2]],
              signal,
              12_000,
              0.48,
            );
            if (!ok || signal.aborted) break;
          }

          worldStore.anim.isSittingOnGround = true;
          worldStore.anim.soloActionPose = 'cozy_sit';
          worldStore.triggerTimedReaction('cozy_warm', 5200, 'sparkle', 'hands_rest');
          const sitLine = decision?.speechLine || pickFreshFromPool(MI_JOIN_SIT_LINES);
          if (!suppressSpeech && worldStore.canAcceptSpeech('ambient')) {
            worldStore.typeSpeech(sitLine, 'sleepy', {
              autoHideMs: 4600,
              priority: 'ambient',
              expressionHint: 'cozy_warm',
            });
          }
          await sleepAbortable(6400, signal);
          worldStore.anim.isSittingOnGround = false;
          worldStore.anim.soloActionPose = 'none';
          miAgencyEngine.clearInitiativeState();
          break;
        }

        case 'mi_invite_ball': {
          let bPos =
            worldStore.anim.ballWorldPos ??
            (() => {
              const bp = worldStore.getState().props.find((p) => p.kind === 'ball');
              return bp ? bp.position : null;
            })();
          if (!bPos) {
            const spawned = worldStore.spawnBuiltInProp('ball', undefined, 'companion');
            bPos = spawned.position;
          }
          if (!bPos) break;

          worldStore.anim.autonomousActivityLabel = 'Inviting you to play ball';
          worldStore.anim.autonomousActivityCategory = 'Playing';
          miAgencyEngine.setTransientAgencyStatus(
            'Inviting you to play ball',
            'Kicking the ball over toward your feet',
          );

          const ok = await this.walkTo(
            bPos[0],
            bPos[2],
            [bPos[0], 0.3, bPos[2]],
            signal,
            12_000,
            0.72,
          );
          if (!ok || signal.aborted) break;

          const latestBall = worldStore.anim.ballWorldPos ?? bPos;
          const destX = avatarOn ? userAvatarState.x : 0.3;
          const destZ = avatarOn ? userAvatarState.z : 1.5;
          const dx = destX - latestBall[0];
          const dz = destZ - latestBall[2];
          const dist = Math.hypot(dx, dz) || 1;
          worldStore.anim.soloActionPose = 'kicking';
          worldStore.triggerTimedReaction('fascinated_sparkle', 3400, 'sparkle', 'hands_happy_clap');
          worldStore.kickBall(dx / dist, dz / dist, Math.min(7.2, Math.max(4.6, dist * 0.95)));
          soundEngine.playPaperPop();
          const ballLine = decision?.speechLine || pickFreshFromPool(MI_INVITE_BALL_LINES);
          if (!suppressSpeech && worldStore.canAcceptSpeech('ambient')) {
            worldStore.typeSpeech(ballLine, 'happy', {
              autoHideMs: 4200,
              priority: 'ambient',
              expressionHint: 'fascinated_sparkle',
            });
          }
          await sleepAbortable(1600, signal);
          worldStore.anim.soloActionPose = 'none';
          miAgencyEngine.clearInitiativeState();
          break;
        }

        case 'mi_greet_wave': {
          worldStore.anim.autonomousActivityLabel = 'Waving hello to you';
          worldStore.anim.autonomousActivityCategory = 'Together';
          miAgencyEngine.setTransientAgencyStatus(
            'Waving hello to you',
            'Glad to see you walking back across the meadow',
          );

          if (avatarOn) {
            const miPos = worldStore.anim.position;
            worldStore.anim.facingAngle = Math.atan2(
              userAvatarState.x - miPos[0],
              userAvatarState.z - miPos[2],
            );
            worldStore.anim.lookTarget = [
              userAvatarState.headPos[0],
              userAvatarState.headPos[1],
              userAvatarState.headPos[2],
            ];
          }
          worldStore.triggerTimedReaction('gentle_smile', 3600, 'sparkle', 'hands_happy_clap');
          const waveLine = decision?.speechLine || pickFreshFromPool(MI_GREET_WAVE_LINES);
          if (!suppressSpeech && worldStore.canAcceptSpeech('ambient')) {
            worldStore.typeSpeech(waveLine, 'happy', {
              autoHideMs: 4200,
              priority: 'ambient',
              expressionHint: 'gentle_smile',
            });
          }
          await sleepAbortable(2600, signal);
          miAgencyEngine.clearInitiativeState();
          break;
        }
      }
    } finally {
      if (this.controller === controller) {
        this.controller = null;
        this.running = false;
        worldStore.anim.soloActionPose = 'none';
        if (!miAgencyEngine.isOfferingHug()) {
          worldStore.anim.autonomousActivityLabel = null;
          worldStore.anim.autonomousActivityCategory = null;
        }
        this.scheduleNextCooldown(Date.now());
      }
    }
  }

  /**
   * Executes a structured Slot 1 `ACTION:` / `[intent:...]` directive immediately in the 3D scene.
   * Always interrupts Mi's current idle/roam timer and walks her straight to the target, never
   * silently dropping valid actions from direct user chat turns due to cooldowns or `avatarOn === false`.
   */
  public executeSlot1DirectiveIntent(
    intent: Slot1DirectiveIntent,
    options?: { fromUserChat?: boolean },
  ): void {
    if (!intent || intent === 'none') return;
    const avatarOn = miConfigRef.current.avatar.avatarEnabled && userAvatarState.active;
    const grudge = miEmotionState.getGrudgeScore();
    const fromUserChat = Boolean(options?.fromUserChat);

    if (fromUserChat) {
      // Immediately protect user-requested chat actions for 20s so idle roam / autonomous
      // ticks cannot cancel or overwrite what the user just asked Mi to do!
      this.recordUserChatTurn(Date.now(), true);
    }
    worldStore.recordMiActionStatus(intent, 'walking', intent.replace(/_/g, ' '));

    switch (intent) {
      case 'come_here':
      case 'follow_user':
        this.cancelCurrentForCoPlay();
        if (avatarOn) {
          void this.runWalkAlongsideUser(true, fromUserChat);
        } else {
          void this.runComeToCamera(false);
        }
        break;
      case 'hug_user': {
        this.cancelCurrentForCoPlay();
        if (!fromUserChat && grudge >= 0.55) {
          worldStore.triggerTimedReaction('tsundere_avert', 3800, 'none', 'hands_hips_pout');
          miMindStream.recordCurrentThought('still a tiny bit grumpy from those pokes… maybe in a minute.');
          break;
        }
        if (avatarOn) {
          const miPos = worldStore.anim.position;
          const dist = Math.hypot(userAvatarState.x - miPos[0], userAvatarState.z - miPos[2]);
          if (dist <= 1.8) {
            const cortexSnap = miBuiltInCortex.getSnapshot();
            const st = worldStore.getState();
            requestAvatarHug(
              {
                grudgeScore: fromUserChat ? Math.min(grudge, 0.3) : grudge,
                loneliness: cortexSnap.moeWeights.lonely ?? 0.15,
                shyness: cortexSnap.moeWeights.shy ?? 0.25,
                isFirstPerson: userAvatarState.firstPerson,
                isNightOrSleepy: st.settings.timeOfDay === 'twilight' || st.mood === 'sleepy',
                recentHugCount: avatarHugState.recentHugCount,
              },
              dist,
            );
          } else {
            void this.executeSocialInitiative('mi_offer_hug', undefined, {
              suppressAmbientSpeech: fromUserChat,
              immediateHug: true,
            });
          }
        } else {
          void this.runComeToCamera(true);
        }
        break;
      }
      case 'offer_hug':
        this.cancelCurrentForCoPlay();
        if (!fromUserChat && grudge >= 0.55) {
          worldStore.triggerTimedReaction('tsundere_avert', 3400, 'none', 'hands_hips_pout');
        } else {
          void this.executeSocialInitiative('mi_offer_hug', undefined, {
            suppressAmbientSpeech: fromUserChat,
          });
        }
        break;
      case 'wave_user':
        this.cancelCurrentForCoPlay();
        void this.executeSocialInitiative('mi_greet_wave', undefined, {
          suppressAmbientSpeech: fromUserChat,
        });
        break;
      case 'sit_together':
        this.cancelCurrentForCoPlay();
        if (avatarOn) {
          void this.executeSocialInitiative('mi_join_sit', undefined, {
            suppressAmbientSpeech: fromUserChat,
          });
        } else {
          void this.executeActivity('sit_bench', { forced: true });
        }
        break;
      case 'show_drawing':
        this.cancelCurrentForCoPlay();
        void this.executeSocialInitiative('mi_show_drawing', undefined, {
          suppressAmbientSpeech: fromUserChat,
        });
        break;
      case 'draw_ground':
      case 'draw_nearby': {
        this.cancelCurrentForCoPlay();
        const preferNear: [number, number] = avatarOn
          ? [
              userAvatarState.x + Math.sin(userAvatarState.heading) * 1.65,
              userAvatarState.z + Math.cos(userAvatarState.heading) * 1.65,
            ]
          : [worldStore.anim.position[0] + 1.1, worldStore.anim.position[2] + 1.2];
        void this.executeActivity('auto_draw_floor', { forced: true, preferNear });
        break;
      }
      case 'sketch_easel':
        this.cancelCurrentForCoPlay();
        void this.executeActivity('auto_draw_easel', { forced: true });
        break;
      case 'play_ball':
        this.cancelCurrentForCoPlay();
        void this.executeSocialInitiative('mi_invite_ball', undefined, {
          suppressAmbientSpeech: fromUserChat,
        });
        break;
      case 'visit_chimes':
        this.cancelCurrentForCoPlay();
        if (carouselLiveRef.enabled) {
          void this.executeActivity('spin_carousel_watch', { forced: true });
        } else {
          miSensoryContext.recordSensoryEvent('chimes', 'Mi went to ring the wind chimes');
          void this.executeActivity('play_chimes_melody', { forced: true });
        }
        break;
      case 'visit_carousel':
        this.cancelCurrentForCoPlay();
        void this.executeActivity('spin_carousel_watch', { forced: true });
        break;
      case 'water_flowers':
        this.cancelCurrentForCoPlay();
        if (carouselLiveRef.enabled) {
          void this.executeCarouselAction('admire_crayon_garden', {
            forceInteract: true,
            suppressAmbientSpeech: fromUserChat,
          });
        } else {
          void this.executeActivity('smell_garden_flower', { forced: true });
        }
        break;
      case 'look_mirror':
        this.cancelCurrentForCoPlay();
        if (carouselLiveRef.enabled) {
          void this.executeCarouselAction('inspect_mirror', {
            forceInteract: true,
            suppressAmbientSpeech: fromUserChat,
          });
        }
        break;
      case 'check_mailbox':
        this.cancelCurrentForCoPlay();
        if (carouselLiveRef.enabled) {
          void this.executeCarouselAction('check_mailbox', {
            forceInteract: true,
            suppressAmbientSpeech: fromUserChat,
          });
        } else {
          void this.executeActivity('check_mailbox', { forced: true });
        }
        break;
      case 'play_cups':
        this.cancelCurrentForCoPlay();
        if (carouselLiveRef.enabled) {
          void this.executeCarouselAction('play_shell_cups', {
            forceInteract: true,
            suppressAmbientSpeech: fromUserChat,
          });
        }
        break;
      case 'play_blocks':
        this.cancelCurrentForCoPlay();
        if (carouselLiveRef.enabled) {
          void this.executeCarouselAction('count_blocks', {
            forceInteract: true,
            suppressAmbientSpeech: fromUserChat,
          });
        }
        break;
      case 'rest':
        this.cancelCurrentForCoPlay();
        void this.executeActivity(
          carouselLiveRef.enabled ? 'sit_bench' : 'rest_picnic_blanket',
          { forced: true },
        );
        break;
      case 'keep_distance': {
        this.cancelCurrentForCoPlay();
        const miPos = worldStore.anim.position;
        const awayX = avatarOn ? miPos[0] - (userAvatarState.x - miPos[0]) * 0.7 : miPos[0] - 1.6;
        const awayZ = avatarOn ? miPos[2] - (userAvatarState.z - miPos[2]) * 0.7 : miPos[2] - 1.4;
        const clamped = clampToIsland(awayX, awayZ);
        worldStore.anim.targetPosition = [clamped.x, 0, clamped.z];
        worldStore.anim.isMoving = true;
        worldStore.triggerTimedReaction('tsundere_avert', 3600, 'none', 'hands_hips_pout');
        break;
      }
    }
  }

  /**
   * Executes a parsed LLM Autonomous Decision Tick in the 3D meadow, applying
   * `EXPR`, logging `THOUGHT`, gating `SAY` by the 60s proactive speech cooldown,
   * and running the chosen physical activity.
   */
  public executeLlmAutonomousDecision(
    decision: ParsedAutonomousDecision,
    backendLabel = 'NPU',
  ): void {
    const nowMs = Date.now();
    if (decision.thought) {
      miMindStream.recordCurrentThought(decision.thought);
      miMindStream.pushThought(
        'DECIDE',
        decision.thought,
        `LLM Autonomy · ${backendLabel}`,
        false,
        true,
      );
    }
    if (decision.expr) {
      worldStore.triggerTimedReaction(decision.expr, 4400, 'none');
    }
    if (
      decision.say &&
      miConfigRef.current.brain.unpromptedWhispersEnabled &&
      shouldAllowProactiveSpeech(this.lastProactiveSpeechAtMs, nowMs) &&
      worldStore.canAcceptSpeech('ambient')
    ) {
      this.lastProactiveSpeechAtMs = nowMs;
      worldStore.typeSpeech(decision.say, 'curious', {
        autoHideMs: 4400,
        priority: 'ambient',
        expressionHint: decision.expr ?? null,
      });
    }

    switch (decision.action) {
      case 'roam': {
        const angle = Math.random() * Math.PI * 2;
        const radius = 3.0 + Math.random() * 6.5;
        const clamped = clampToIsland(Math.cos(angle) * radius, Math.sin(angle) * radius);
        worldStore.anim.targetPosition = [clamped.x, 0, clamped.z];
        worldStore.anim.isMoving = true;
        worldStore.anim.autonomousActivityLabel = carouselLiveRef.enabled
          ? 'Wandering the sketchbook disc'
          : 'Wandering the meadow';
        worldStore.anim.autonomousActivityCategory = 'Wandering';
        this.scheduleNextCooldown(nowMs);
        break;
      }
      case 'sketch_ground':
        void this.executeActivity('auto_draw_floor');
        break;
      case 'sketch_easel':
        void this.executeActivity('auto_draw_easel');
        break;
      case 'offer_hug':
        if (miEmotionState.getGrudgeScore() < 0.55) {
          void this.executeSocialInitiative('mi_offer_hug');
        }
        break;
      case 'invite_ball':
        void this.executeSocialInitiative('mi_invite_ball');
        break;
      case 'sit_bench':
        void this.executeActivity('sit_bench');
        break;
      case 'sit_picnic':
        void this.executeActivity(carouselLiveRef.enabled ? 'sit_bench' : 'rest_picnic_blanket');
        break;
      case 'admire_user_drawing':
        void this.executeSocialInitiative('mi_show_drawing');
        break;
      case 'visit_chimes':
        if (carouselLiveRef.enabled) {
          void this.executeActivity('spin_carousel_watch');
        } else {
          miSensoryContext.recordSensoryEvent('chimes', 'Mi visited the wind chimes');
          void this.executeActivity('play_chimes_melody');
        }
        break;
      case 'visit_carousel':
        void this.executeActivity('spin_carousel_watch');
        break;
      case 'water_flowers':
        if (carouselLiveRef.enabled) {
          void this.executeCarouselAction('admire_crayon_garden', { forceInteract: true });
        } else {
          void this.executeActivity('smell_garden_flower');
        }
        break;
      case 'look_mirror':
        if (carouselLiveRef.enabled) {
          void this.executeCarouselAction('inspect_mirror', { forceInteract: true });
        }
        break;
      case 'check_mailbox':
        if (carouselLiveRef.enabled) {
          void this.executeCarouselAction('check_mailbox', { forceInteract: true });
        } else {
          void this.executeActivity('check_mailbox');
        }
        break;
      case 'play_cups':
        if (carouselLiveRef.enabled) {
          void this.executeCarouselAction('play_shell_cups', { forceInteract: true });
        }
        break;
      case 'play_blocks':
        if (carouselLiveRef.enabled) {
          void this.executeCarouselAction('count_blocks', { forceInteract: true });
        }
        break;
      case 'read_pine_notes':
        if (carouselLiveRef.enabled) {
          void this.executeCarouselAction('read_pine_notes', { forceInteract: true });
        }
        break;
      case 'warm_lantern':
        if (carouselLiveRef.enabled) {
          void this.executeCarouselAction('warm_by_lantern', { forceInteract: true });
        }
        break;
      case 'wave_user':
        void this.executeSocialInitiative('mi_greet_wave');
        break;
      case 'rest_sleep':
        void this.executeActivity(carouselLiveRef.enabled ? 'sit_bench' : 'rest_picnic_blanket');
        break;
      case 'keep_distance':
        this.executeSlot1DirectiveIntent('keep_distance');
        break;
      case 'stay_quiet':
      default:
        this.scheduleNextCooldown(nowMs);
        break;
    }
  }
}

export const miAutonomousLife = new MiAutonomousLife();
