/**
 * Two-Way Autonomous Agency Engine (`miAgencyEngine.ts`)
 * ------------------------------------------------------
 * Gives Mi genuine social initiative and personal boundaries driven by her
 * off-thread neural worker drives (`loneliness`, `warmth`, `playfulness`,
 * `energy`, `trust`, `grudge`), MoE traits, and live `userAvatarPresence`.
 *
 * Pure evaluators (`evaluateSocialInitiative`, `evaluateMiConsentDecision`)
 * are 100% deterministic and unit-tested without DOM/WebGL.
 */

import { useSyncExternalStore } from 'react';
import type { MiExpressionPresetId } from '../character/miExpressionRig';
import type { CortexMoeTrait } from './miBuiltInCortex';
import type { WorkerHomeostaticDrives } from './miBrainWorkerKernel';
import { pickFreshFromPool } from './miDialogueBank';

export type MiInitiativeLevel = 'quiet' | 'balanced' | 'affectionate';

export type SocialInitiativeKind =
  | 'mi_offer_hug'
  | 'mi_show_drawing'
  | 'mi_join_sit'
  | 'mi_invite_ball'
  | 'mi_greet_wave';

export type UserInitiatedRequestKind = 'hug' | 'follow_me' | 'sit_together' | 'call_mi';

export interface SocialInitiativeInput {
  nowMs: number;
  lastInitiativeAtMs: number;
  nextEligibleAtMs: number;
  initiativeLevel: MiInitiativeLevel;
  drives: WorkerHomeostaticDrives;
  moeTraits: Partial<Record<CortexMoeTrait, number>>;
  avatarEnabled: boolean;
  avatarDistanceM: number | null;
  avatarReturnedFromFar: boolean;
  userStandingQuietlySec: number;
  hasBall: boolean;
  justFinishedFloorSketch: boolean;
  freshSketchSpot: [number, number] | null;
  isBusyOrDrawing: boolean;
  isInConversation: boolean;
}

export interface SocialInitiativeDecision {
  kind: SocialInitiativeKind;
  hudLabel: string;
  desireSummary: string;
  expression: MiExpressionPresetId;
  speechLine: string;
  avatarOffCameraFacing: boolean;
}

export type ConsentOutcomeKind =
  | 'enthusiastic_accept'
  | 'normal_accept'
  | 'finish_stroke_first'
  | 'playful_tease_then_accept'
  | 'grudge_refuse'
  | 'grudge_reluctant_accept';

export interface ConsentEvaluationInput {
  request: UserInitiatedRequestKind;
  drives: WorkerHomeostaticDrives;
  grudgeScore: number;
  isDrawing: boolean;
  recentGrudgeRefusalAtMs: number;
  nowMs: number;
  rng?: () => number;
}

export interface ConsentEvaluationResult {
  outcome: ConsentOutcomeKind;
  acceptNow: boolean;
  delayMs: number;
  speedMultiplier: number;
  grudgeDelta: number;
  expression: MiExpressionPresetId;
  speechLine: string;
  hudLabel: string;
  sidestepTease: boolean;
}

export const MI_HUG_OFFER_TTL_MS = 8_000;
export const MI_FINISH_STROKE_DELAY_MS = 2_500;
export const MI_GRUDGE_REFUSE_THRESHOLD = 0.65;
export const MI_GRUDGE_TRY_REDUCTION = 0.15;
export const MI_GRUDGE_MELT_WINDOW_MS = 45_000;

export const MI_OFFER_HUG_LINES = [
  '...hey. can i have a hug?',
  '...come here for a second, please.',
  '...you look cozy. hug?',
  '...my cloak feels a bit chilly. hug?',
] as const;

export const MI_OFFER_HUG_CAMERA_LINES = [
  '...wish you were down here for a hug.',
  '...hey. come walk in the meadow with me for a hug sometime?',
] as const;

export const MI_HUG_ACCEPT_RELIEF_LINES = [
  '...mhm. that feels much better.',
  '...warm. thank you for hugging me back.',
  '...hehe, okay. i really needed that.',
] as const;

export const MI_HUG_DECLINE_SHY_LINES = [
  '...o-oh. okay, maybe later.',
  '...hmph. your loss.',
  '...alright, no rush. i’ll just be over here.',
] as const;

export const MI_SHOW_DRAWING_LINES = [
  '...hey! come see what i drew over here!',
  '...wait, look—i sketched something fresh in the grass!',
  '...come look at my new meadow doodle!',
] as const;

export const MI_JOIN_SIT_LINES = [
  '...sit with me for a minute?',
  '...this spot feels really quiet. sit down?',
  '...let’s rest right here for a little bit.',
] as const;

export const MI_INVITE_BALL_LINES = [
  '...hey, catch!',
  '...pass it back! ready?',
  '...boop—your turn with the ball!',
] as const;

export const MI_GREET_WAVE_LINES = [
  '...there you are!',
  '...hey! wondered where you wandered off to.',
  '...oh, you’re back! *waves*',
] as const;

export const MI_CONSENT_ENTHUSIASTIC_LINES: Record<UserInitiatedRequestKind, readonly string[]> = {
  hug: ['...yes! come here.', '...mhm! right here!'],
  call_mi: ['...coming! right over!', '...yes, i’m right here!'],
  follow_me: ['...lead the way! i’ll stay right beside you.', '...mhm, walking with you!'],
  sit_together: ['...yes! let’s sit together.', '...ooh, cozy. right beside you.'],
};

export const MI_CONSENT_FINISH_STROKE_LINES = [
  '...wait, one second—almost done with this line!',
  '...hold on, just finishing this little corner!',
] as const;

export const MI_CONSENT_TEASE_LINES = [
  '...gotta catch me first—kidding, okay come here.',
  '...too slow—hehe, alright, come get your hug.',
] as const;

export const MI_CONSENT_GRUDGE_REFUSE_LINES: Record<UserInitiatedRequestKind, readonly string[]> = {
  hug: [
    '...no hugs right now. still mad about the poking.',
    '...hmph. not yet. my cheek still remembers.',
  ],
  call_mi: [
    '...hmph. i heard you, i’m just staying here a second.',
    '...still a little grumpy, you know.',
  ],
  follow_me: [
    '...not following right now. still pouty.',
    '...hmph. maybe after you apologize nicely.',
  ],
  sit_together: [
    '...i need a tiny bit of sulking space first.',
    '...hmph. maybe in a minute.',
  ],
};

export const MI_CONSENT_GRUDGE_RELUCTANT_LINES = [
  '...f-fine. just one quick hug, okay?',
  '...you’re persistent... alright, come here then.',
] as const;

export function getInitiativeCooldownRangeMs(level: MiInitiativeLevel): [number, number] {
  switch (level) {
    case 'quiet':
      return [68_000, 105_000];
    case 'affectionate':
      return [35_000, 56_000];
    case 'balanced':
    default:
      return [45_000, 85_000];
  }
}

export function computeNextInitiativeDelayMs(
  level: MiInitiativeLevel,
  rng: () => number = Math.random,
): number {
  const [minMs, maxMs] = getInitiativeCooldownRangeMs(level);
  return Math.round(minMs + rng() * (maxMs - minMs));
}

/**
 * Pure cooldown-gated Social Initiative Evaluator.
 * Decides whether Mi should take initiative on her own (hug offer, show drawing,
 * invite to sit, kick ball to user, or wave hello on return).
 */
export function evaluateSocialInitiative(
  input: SocialInitiativeInput,
  rng: () => number = Math.random,
): SocialInitiativeDecision | null {
  if (input.isBusyOrDrawing || input.isInConversation) return null;
  if (input.nowMs < input.nextEligibleAtMs) return null;

  const grudge = input.drives.grudge;
  const warmth = input.drives.warmth;
  const loneliness = input.drives.loneliness;
  const playfulness = input.drives.playfulness;
  const energy = input.drives.energy;
  const dreamy = input.moeTraits.dreamy ?? 0.18;
  const playfulTrait = input.moeTraits.playful ?? 0.18;

  // High grudge suppresses affectionate spontaneous initiatives
  if (grudge >= 0.45) return null;

  const avatarNear =
    input.avatarEnabled &&
    typeof input.avatarDistanceM === 'number' &&
    input.avatarDistanceM <= 12.0;

  // Priority 1: Just finished an autonomous meadow ground sketch -> Show-and-Tell!
  if (
    input.justFinishedFloorSketch &&
    grudge < 0.35 &&
    (warmth >= 0.42 || playfulness >= 0.42 || playfulTrait >= 0.18)
  ) {
    return {
      kind: 'mi_show_drawing',
      hudLabel: 'Showing you her sketch',
      desireSummary: 'Wants to show you her new meadow sketch',
      expression: 'proud_puff',
      speechLine: pickFreshFromPool(MI_SHOW_DRAWING_LINES),
      avatarOffCameraFacing: !input.avatarEnabled,
    };
  }

  // Priority 2: User just walked back into sightline after exploring across the 30m meadow -> Wave!
  if (input.avatarEnabled && input.avatarReturnedFromFar && avatarNear) {
    return {
      kind: 'mi_greet_wave',
      hudLabel: 'Waving to you',
      desireSummary: 'Spotted you returning across the meadow',
      expression: 'gentle_smile',
      speechLine: pickFreshFromPool(MI_GREET_WAVE_LINES),
      avatarOffCameraFacing: false,
    };
  }

  const levelBoost =
    input.initiativeLevel === 'affectionate'
      ? 1.35
      : input.initiativeLevel === 'quiet'
        ? 0.65
        : 1.0;

  const candidates: Array<{
    kind: SocialInitiativeKind;
    weight: number;
    decision: SocialInitiativeDecision;
  }> = [];

  // Candidate A: Mi-Initiated Hug
  if (grudge < 0.3 && (warmth >= 0.56 || loneliness >= 0.45)) {
    const hugWeight =
      (0.9 + loneliness * 1.4 + Math.max(0, warmth - 0.5) * 1.3) *
      levelBoost *
      (avatarNear ? 1.25 : 0.72);
    candidates.push({
      kind: 'mi_offer_hug',
      weight: hugWeight,
      decision: {
        kind: 'mi_offer_hug',
        hudLabel: 'Wants to hug you',
        desireSummary:
          loneliness >= 0.45 ? 'Missing you — wants a warm hug' : 'Feeling cozy — wants to hug you',
        expression: loneliness >= 0.52 ? 'shy_avert' : 'cozy_warm',
        speechLine: avatarNear
          ? pickFreshFromPool(MI_OFFER_HUG_LINES)
          : pickFreshFromPool(MI_OFFER_HUG_CAMERA_LINES),
        avatarOffCameraFacing: !avatarNear,
      },
    });
  }

  // Candidate B: Mi-Initiated Ball Game
  if (avatarNear && input.hasBall && grudge < 0.32 && (playfulness >= 0.48 || playfulTrait >= 0.22)) {
    candidates.push({
      kind: 'mi_invite_ball',
      weight: (0.85 + playfulness * 1.35 + energy * 0.4) * levelBoost,
      decision: {
        kind: 'mi_invite_ball',
        hudLabel: 'Inviting you to play ball',
        desireSummary: 'Feeling playful — wants to pass the ball',
        expression: 'fascinated_sparkle',
        speechLine: pickFreshFromPool(MI_INVITE_BALL_LINES),
        avatarOffCameraFacing: false,
      },
    });
  }

  // Candidate C: Mi-Initiated Sit Together
  if (
    avatarNear &&
    (energy <= 0.62 || dreamy >= 0.22 || input.userStandingQuietlySec >= 6)
  ) {
    candidates.push({
      kind: 'mi_join_sit',
      weight: (0.7 + (1 - energy) * 1.1 + dreamy * 0.9) * levelBoost,
      decision: {
        kind: 'mi_join_sit',
        hudLabel: 'Inviting you to sit',
        desireSummary: 'Feeling cozy — wants to sit beside you',
        expression: 'cozy_warm',
        speechLine: pickFreshFromPool(MI_JOIN_SIT_LINES),
        avatarOffCameraFacing: false,
      },
    });
  }

  // Candidate D: Gentle camera-facing or nearby wave check-in
  if (candidates.length === 0 || (!input.avatarEnabled && warmth >= 0.45)) {
    candidates.push({
      kind: 'mi_greet_wave',
      weight: 0.55 * levelBoost,
      decision: {
        kind: 'mi_greet_wave',
        hudLabel: 'Thinking about coming over',
        desireSummary: 'Checking in with a quiet wave',
        expression: 'gentle_smile',
        speechLine: pickFreshFromPool(MI_GREET_WAVE_LINES),
        avatarOffCameraFacing: !input.avatarEnabled,
      },
    });
  }

  if (candidates.length === 0) return null;

  let total = 0;
  for (const c of candidates) total += c.weight;
  let roll = rng() * total;
  for (const c of candidates) {
    roll -= c.weight;
    if (roll <= 0) return c.decision;
  }
  return candidates[candidates.length - 1].decision;
}

/**
 * Pure Mi Consent & Mood-Driven Choice Evaluator whenever the USER initiates
 * Hug, Follow Me, Sit Together, or Call Mi.
 */
export function evaluateMiConsentDecision(
  input: ConsentEvaluationInput,
): ConsentEvaluationResult {
  const rng = input.rng ?? Math.random;
  const grudge = Math.max(input.grudgeScore, input.drives.grudge);
  const recentlyRefused =
    input.recentGrudgeRefusalAtMs > 0 &&
    input.nowMs - input.recentGrudgeRefusalAtMs <= MI_GRUDGE_MELT_WINDOW_MS;

  // 1. High Grudge (>= 0.65): initially refuses, lowers grudge by 0.15; second try melts into tsundere reluctant hug!
  if (grudge >= MI_GRUDGE_REFUSE_THRESHOLD) {
    if (recentlyRefused) {
      return {
        outcome: 'grudge_reluctant_accept',
        acceptNow: true,
        delayMs: 0,
        speedMultiplier: 0.9,
        grudgeDelta: -0.22,
        expression: 'tsundere_avert',
        speechLine: pickFreshFromPool(MI_CONSENT_GRUDGE_RELUCTANT_LINES),
        hudLabel: 'Softening reluctantly',
        sidestepTease: false,
      };
    }
    return {
      outcome: 'grudge_refuse',
      acceptNow: false,
      delayMs: 0,
      speedMultiplier: 1.0,
      grudgeDelta: -MI_GRUDGE_TRY_REDUCTION,
      expression: 'pouty_cheeks',
      speechLine: pickFreshFromPool(MI_CONSENT_GRUDGE_REFUSE_LINES[input.request]),
      hudLabel: 'Still a bit pouty',
      sidestepTease: false,
    };
  }

  // 2. Busy Mid-Sketch: finish current stroke (~2.5s) first, then come over!
  if (input.isDrawing) {
    return {
      outcome: 'finish_stroke_first',
      acceptNow: false,
      delayMs: MI_FINISH_STROKE_DELAY_MS,
      speedMultiplier: 1.05,
      grudgeDelta: 0,
      expression: 'pondering_hmm',
      speechLine: pickFreshFromPool(MI_CONSENT_FINISH_STROKE_LINES),
      hudLabel: 'Finishing her doodle first',
      sidestepTease: false,
    };
  }

  // 3. Playful / Teasing Mood (playfulness > 0.70 & 15% chance on Hug): two tiny playful sidesteps first!
  if (
    input.request === 'hug' &&
    grudge < 0.3 &&
    input.drives.playfulness > 0.7 &&
    rng() < 0.15
  ) {
    return {
      outcome: 'playful_tease_then_accept',
      acceptNow: false,
      delayMs: 1_250,
      speedMultiplier: 1.15,
      grudgeDelta: 0,
      expression: 'teasing_wink',
      speechLine: pickFreshFromPool(MI_CONSENT_TEASE_LINES),
      hudLabel: 'Playfully teasing you',
      sidestepTease: true,
    };
  }

  // 4. Warm / Missing You (grudge < 0.25): enthusiastically jogs faster toward you!
  if (grudge < 0.25 && (input.drives.warmth >= 0.62 || input.drives.loneliness >= 0.45)) {
    return {
      outcome: 'enthusiastic_accept',
      acceptNow: true,
      delayMs: 0,
      speedMultiplier: 1.28,
      grudgeDelta: 0,
      expression: 'beaming_joy',
      speechLine: pickFreshFromPool(MI_CONSENT_ENTHUSIASTIC_LINES[input.request]),
      hudLabel: input.request === 'hug' ? 'Eager to hug you' : 'Trotting right over',
      sidestepTease: false,
    };
  }

  // 5. Calm Normal Accept
  return {
    outcome: 'normal_accept',
    acceptNow: true,
    delayMs: 0,
    speedMultiplier: 1.0,
    grudgeDelta: 0,
    expression: 'gentle_smile',
    speechLine: '',
    hudLabel: '',
    sidestepTease: false,
  };
}

// ─── Live Singleton Runtime State & UI Store ─────────────────────────────────

export interface PendingMiHugOffer {
  id: number;
  speechLine: string;
  expression: MiExpressionPresetId;
  startedAtMs: number;
  expiresAtMs: number;
  avatarOffCameraFacing: boolean;
}

export interface AgencyUiSnapshot {
  pendingHugOffer: PendingMiHugOffer | null;
  activeInitiative: SocialInitiativeKind | null;
  hudLabel: string | null;
  activeDesire: string;
  lastOutcome: string;
  speedBoostMultiplier: number;
  updatedAt: number;
}

class MiAgencyRuntime {
  private pendingHugOffer: PendingMiHugOffer | null = null;
  private activeInitiative: SocialInitiativeKind | null = null;
  private hudLabel: string | null = null;
  private activeDesire = 'Observing the quiet meadow';
  private lastOutcome = 'idle';
  private speedBoostMultiplier = 1.0;

  private lastInitiativeAtMs = 0;
  private nextEligibleAtMs = Date.now() + 38_000;
  private recentGrudgeRefusalAtMs = 0;
  private offerSeq = 1;
  private offerExpiryTimer: ReturnType<typeof setTimeout> | null = null;
  private delayedActionTimer: ReturnType<typeof setTimeout> | null = null;
  private lastFloorSketchSpot: [number, number] | null = null;
  private pendingShowSketch = false;
  private avatarWasFar = false;
  private avatarReturnedFromFar = false;
  private userQuietSinceMs = 0;
  private lastAvatarPos: [number, number] | null = null;

  private onAcceptHugCallback: (() => void) | null = null;
  private onDeclineHugCallback: ((line: string, expr: MiExpressionPresetId) => void) | null = null;
  private listeners = new Set<() => void>();
  private snapshot: AgencyUiSnapshot;

  constructor() {
    this.snapshot = this.buildSnapshot();
  }

  public registerHugHandlers(handlers: {
    onAccept: () => void;
    onDecline: (line: string, expr: MiExpressionPresetId) => void;
  }): void {
    this.onAcceptHugCallback = handlers.onAccept;
    this.onDeclineHugCallback = handlers.onDecline;
  }

  public notifyAutoFloorSketchCompleted(spot: [number, number]): void {
    this.lastFloorSketchSpot = spot;
    this.pendingShowSketch = true;
    // Allow show-and-tell right away even if general social cooldown is still ticking
    this.nextEligibleAtMs = Math.min(this.nextEligibleAtMs, Date.now() + 1_200);
    this.activeDesire = 'Proud of her fresh meadow doodle — wants to show you';
    this.emit();
  }

  public consumePendingFloorSketchSpot(): [number, number] | null {
    this.pendingShowSketch = false;
    return this.lastFloorSketchSpot;
  }

  public trackAvatarSightline(
    nowMs: number,
    avatarEnabled: boolean,
    avatarX: number,
    avatarZ: number,
    distToMi: number,
  ): void {
    if (!avatarEnabled) {
      this.avatarWasFar = false;
      this.avatarReturnedFromFar = false;
      this.userQuietSinceMs = 0;
      this.lastAvatarPos = null;
      return;
    }

    if (distToMi > 9.5) {
      this.avatarWasFar = true;
    } else if (this.avatarWasFar && distToMi <= 7.2) {
      this.avatarWasFar = false;
      this.avatarReturnedFromFar = true;
    }

    if (this.lastAvatarPos) {
      const moved = Math.hypot(avatarX - this.lastAvatarPos[0], avatarZ - this.lastAvatarPos[1]);
      if (moved > 0.22) {
        this.userQuietSinceMs = nowMs;
      } else if (this.userQuietSinceMs === 0) {
        this.userQuietSinceMs = nowMs;
      }
    } else {
      this.userQuietSinceMs = nowMs;
    }
    this.lastAvatarPos = [avatarX, avatarZ];
  }

  public getUserStandingQuietlySec(nowMs: number): number {
    if (this.userQuietSinceMs <= 0) return 0;
    return Math.max(0, (nowMs - this.userQuietSinceMs) / 1000);
  }

  public hasPendingFloorSketchToShow(): boolean {
    return this.pendingShowSketch && this.lastFloorSketchSpot !== null;
  }

  public consumeAvatarReturnedFromFar(): boolean {
    const val = this.avatarReturnedFromFar;
    this.avatarReturnedFromFar = false;
    return val;
  }

  public evaluateNextInitiative(
    params: Omit<
      SocialInitiativeInput,
      | 'lastInitiativeAtMs'
      | 'nextEligibleAtMs'
      | 'avatarReturnedFromFar'
      | 'userStandingQuietlySec'
      | 'justFinishedFloorSketch'
      | 'freshSketchSpot'
    >,
  ): SocialInitiativeDecision | null {
    const decision = evaluateSocialInitiative({
      ...params,
      lastInitiativeAtMs: this.lastInitiativeAtMs,
      nextEligibleAtMs: this.nextEligibleAtMs,
      avatarReturnedFromFar: this.avatarReturnedFromFar,
      userStandingQuietlySec: this.getUserStandingQuietlySec(params.nowMs),
      justFinishedFloorSketch: this.pendingShowSketch,
      freshSketchSpot: this.lastFloorSketchSpot,
    });

    if (decision) {
      this.lastInitiativeAtMs = params.nowMs;
      this.nextEligibleAtMs =
        params.nowMs + computeNextInitiativeDelayMs(params.initiativeLevel);
      this.avatarReturnedFromFar = false;
      if (decision.kind === 'mi_show_drawing') {
        this.pendingShowSketch = false;
      }
      this.activeInitiative = decision.kind;
      this.hudLabel = decision.hudLabel;
      this.activeDesire = decision.desireSummary;
      this.lastOutcome = decision.kind;
      this.emit();
    }
    return decision;
  }

  public openHugOfferPrompt(
    speechLine: string,
    expression: MiExpressionPresetId,
    avatarOffCameraFacing = false,
  ): PendingMiHugOffer {
    if (this.offerExpiryTimer) {
      clearTimeout(this.offerExpiryTimer);
      this.offerExpiryTimer = null;
    }
    const now = Date.now();
    const offer: PendingMiHugOffer = {
      id: this.offerSeq++,
      speechLine,
      expression,
      startedAtMs: now,
      expiresAtMs: now + MI_HUG_OFFER_TTL_MS,
      avatarOffCameraFacing,
    };
    this.pendingHugOffer = offer;
    this.activeInitiative = 'mi_offer_hug';
    this.hudLabel = 'Wants to hug you';
    this.activeDesire = 'Holding out her hands — waiting for your hug';
    this.emit();

    this.offerExpiryTimer = setTimeout(() => {
      if (this.pendingHugOffer && this.pendingHugOffer.id === offer.id) {
        this.declineHugOffer('timeout');
      }
    }, MI_HUG_OFFER_TTL_MS + 60);

    return offer;
  }

  public isOfferingHug(): boolean {
    return this.pendingHugOffer !== null;
  }

  public acceptHugOffer(): boolean {
    if (!this.pendingHugOffer) return false;
    if (this.offerExpiryTimer) {
      clearTimeout(this.offerExpiryTimer);
      this.offerExpiryTimer = null;
    }
    this.pendingHugOffer = null;
    this.activeInitiative = null;
    this.hudLabel = 'Hugging you';
    this.activeDesire = 'Warm and relieved in your embrace';
    this.lastOutcome = 'hug_offer_accepted';
    this.emit();
    this.onAcceptHugCallback?.();
    return true;
  }

  public declineHugOffer(reason: 'not_now' | 'walked_away' | 'timeout' = 'not_now'): boolean {
    if (!this.pendingHugOffer) return false;
    if (this.offerExpiryTimer) {
      clearTimeout(this.offerExpiryTimer);
      this.offerExpiryTimer = null;
    }
    this.pendingHugOffer = null;
    this.activeInitiative = null;
    this.hudLabel = null;
    this.activeDesire = 'Feeling briefly shy — maybe next time';
    this.lastOutcome = `hug_offer_declined_${reason}`;
    this.emit();

    const line = pickFreshFromPool(MI_HUG_DECLINE_SHY_LINES);
    const expr: MiExpressionPresetId =
      reason === 'walked_away' ? 'pouty_cheeks' : 'shy_avert';
    this.onDeclineHugCallback?.(line, expr);
    return true;
  }

  public clearInitiativeState(desireText?: string): void {
    this.activeInitiative = null;
    this.hudLabel = null;
    this.speedBoostMultiplier = 1.0;
    if (desireText) this.activeDesire = desireText;
    this.emit();
  }

  public setTransientAgencyStatus(hudLabel: string | null, desireText: string, speedMult = 1.0): void {
    this.hudLabel = hudLabel;
    this.activeDesire = desireText;
    this.speedBoostMultiplier = speedMult;
    this.emit();
  }

  public recordGrudgeRefusal(nowMs = Date.now()): void {
    this.recentGrudgeRefusalAtMs = nowMs;
  }

  public clearGrudgeRefusal(): void {
    this.recentGrudgeRefusalAtMs = 0;
  }

  public getRecentGrudgeRefusalAtMs(): number {
    return this.recentGrudgeRefusalAtMs;
  }

  public scheduleDelayedConsentAction(delayMs: number, fn: () => void): void {
    if (this.delayedActionTimer) {
      clearTimeout(this.delayedActionTimer);
      this.delayedActionTimer = null;
    }
    this.delayedActionTimer = setTimeout(() => {
      this.delayedActionTimer = null;
      this.hudLabel = null;
      this.emit();
      fn();
    }, delayMs);
  }

  public updateDesireFromDrives(drives: WorkerHomeostaticDrives): void {
    if (this.pendingHugOffer || this.activeInitiative) return;
    let nextDesire = 'Exploring the quiet paper meadow';
    if (drives.grudge >= 0.6) {
      nextDesire = 'Keeping a tiny pouty boundary for now';
    } else if (drives.loneliness >= 0.48) {
      nextDesire = 'Missing your company — thinking about coming over';
    } else if (drives.playfulness >= 0.65) {
      nextDesire = 'Feeling playful — itching to kick the ball or sketch';
    } else if (drives.energy <= 0.42) {
      nextDesire = 'Feeling sleepy — eyeing a cozy spot to sit';
    } else if (drives.warmth >= 0.65) {
      nextDesire = 'Warm and content beside you';
    } else if (drives.curiosity >= 0.62) {
      nextDesire = 'Curious about the meadow and new doodles';
    }
    if (nextDesire !== this.activeDesire) {
      this.activeDesire = nextDesire;
      this.emit();
    }
  }

  public getSnapshot(): AgencyUiSnapshot {
    return this.snapshot;
  }

  public subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private buildSnapshot(): AgencyUiSnapshot {
    return {
      pendingHugOffer: this.pendingHugOffer,
      activeInitiative: this.activeInitiative,
      hudLabel: this.hudLabel,
      activeDesire: this.activeDesire,
      lastOutcome: this.lastOutcome,
      speedBoostMultiplier: this.speedBoostMultiplier,
      updatedAt: Date.now(),
    };
  }

  private emit(): void {
    this.snapshot = this.buildSnapshot();
    for (const fn of this.listeners) fn();
  }
}

export const miAgencyEngine = new MiAgencyRuntime();

export function useAgencySnapshot(): AgencyUiSnapshot {
  return useSyncExternalStore(
    (cb) => miAgencyEngine.subscribe(cb),
    () => miAgencyEngine.getSnapshot(),
    () => miAgencyEngine.getSnapshot(),
  );
}
