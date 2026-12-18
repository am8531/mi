import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  evaluateMiConsentDecision,
  evaluateSocialInitiative,
  getInitiativeCooldownRangeMs,
  MI_FINISH_STROKE_DELAY_MS,
  MI_GRUDGE_TRY_REDUCTION,
  type SocialInitiativeInput,
} from './miAgencyEngine';

const BASE_DRIVES = {
  loneliness: 0.3,
  warmth: 0.6,
  curiosity: 0.55,
  playfulness: 0.5,
  energy: 0.75,
  trust: 0.65,
  grudge: 0.0,
};

function makeInitInput(overrides: Partial<SocialInitiativeInput> = {}): SocialInitiativeInput {
  return {
    nowMs: 100_000,
    lastInitiativeAtMs: 0,
    nextEligibleAtMs: 90_000,
    initiativeLevel: 'balanced',
    drives: { ...BASE_DRIVES },
    moeTraits: { playful: 0.2, dreamy: 0.2, shy: 0.2, lonely: 0.15 },
    avatarEnabled: true,
    avatarDistanceM: 4.0,
    avatarReturnedFromFar: false,
    userStandingQuietlySec: 2,
    hasBall: true,
    justFinishedFloorSketch: false,
    freshSketchSpot: null,
    isBusyOrDrawing: false,
    isInConversation: false,
    ...overrides,
  };
}

describe('miAgencyEngine two-way social initiative & consent choices', () => {
  it('enforces cooldown gating and Quiet/Balanced/Affectionate initiative pacing', () => {
    const [qMin] = getInitiativeCooldownRangeMs('quiet');
    const [bMin] = getInitiativeCooldownRangeMs('balanced');
    const [aMin] = getInitiativeCooldownRangeMs('affectionate');
    assert.ok(aMin < bMin && bMin < qMin);

    // Blocked when still on cooldown or mid-drawing
    assert.equal(
      evaluateSocialInitiative(makeInitInput({ nowMs: 80_000, nextEligibleAtMs: 90_000 })),
      null,
    );
    assert.equal(
      evaluateSocialInitiative(makeInitInput({ isBusyOrDrawing: true })),
      null,
    );
    // Blocked when grudge is high
    assert.equal(
      evaluateSocialInitiative(makeInitInput({ drives: { ...BASE_DRIVES, grudge: 0.6 } })),
      null,
    );
  });

  it('triggers mi_show_drawing after autonomous floor sketch and mi_greet_wave when user returns from far', () => {
    const show = evaluateSocialInitiative(
      makeInitInput({ justFinishedFloorSketch: true, freshSketchSpot: [6, -5] }),
    );
    assert.ok(show);
    assert.equal(show.kind, 'mi_show_drawing');
    assert.equal(show.hudLabel, 'Showing you her sketch');

    const wave = evaluateSocialInitiative(makeInitInput({ avatarReturnedFromFar: true }));
    assert.ok(wave);
    assert.equal(wave.kind, 'mi_greet_wave');
    assert.equal(wave.hudLabel, 'Waving to you');
  });

  it('initiates mi_offer_hug when warm/lonely (and camera-facing fallback when Avatar is OFF)', () => {
    const hug = evaluateSocialInitiative(
      makeInitInput({
        drives: { ...BASE_DRIVES, loneliness: 0.65, warmth: 0.72, playfulness: 0.2 },
        hasBall: false,
        userStandingQuietlySec: 0,
      }),
      () => 0.05,
    );
    assert.ok(hug);
    assert.equal(hug.kind, 'mi_offer_hug');
    assert.equal(hug.hudLabel, 'Wants to hug you');
    assert.equal(hug.avatarOffCameraFacing, false);

    const camHug = evaluateSocialInitiative(
      makeInitInput({
        avatarEnabled: false,
        avatarDistanceM: null,
        drives: { ...BASE_DRIVES, loneliness: 0.62, warmth: 0.7 },
      }),
      () => 0.05,
    );
    assert.ok(camHug);
    assert.equal(camHug.kind, 'mi_offer_hug');
    assert.equal(camHug.avatarOffCameraFacing, true);
    assert.ok(camHug.speechLine.includes('hug'));
  });

  it('evaluates Mi consent choices: high grudge refuses once (-0.15) then softens, busy finishes stroke first, playful teases, warm jogs fast', () => {
    const now = 200_000;

    // 1. High grudge first try -> refuses & lowers grudge by 0.15
    const refuse = evaluateMiConsentDecision({
      request: 'hug',
      drives: { ...BASE_DRIVES, grudge: 0.75 },
      grudgeScore: 0.75,
      isDrawing: false,
      recentGrudgeRefusalAtMs: 0,
      nowMs: now,
    });
    assert.equal(refuse.outcome, 'grudge_refuse');
    assert.equal(refuse.acceptNow, false);
    assert.equal(refuse.grudgeDelta, -MI_GRUDGE_TRY_REDUCTION);

    // 2. High grudge second try shortly after -> tsundere reluctant accept!
    const melt = evaluateMiConsentDecision({
      request: 'hug',
      drives: { ...BASE_DRIVES, grudge: 0.68 },
      grudgeScore: 0.68,
      isDrawing: false,
      recentGrudgeRefusalAtMs: now - 8_000,
      nowMs: now,
    });
    assert.equal(melt.outcome, 'grudge_reluctant_accept');
    assert.equal(melt.acceptNow, true);

    // 3. Busy mid-sketch -> finishes stroke (~2.5s) first
    const finishFirst = evaluateMiConsentDecision({
      request: 'hug',
      drives: BASE_DRIVES,
      grudgeScore: 0,
      isDrawing: true,
      recentGrudgeRefusalAtMs: 0,
      nowMs: now,
    });
    assert.equal(finishFirst.outcome, 'finish_stroke_first');
    assert.equal(finishFirst.delayMs, MI_FINISH_STROKE_DELAY_MS);
    assert.equal(finishFirst.hudLabel, 'Finishing her doodle first');

    // 4. Playful > 0.7 & 15% roll -> teasing sidestep before hug
    const tease = evaluateMiConsentDecision({
      request: 'hug',
      drives: { ...BASE_DRIVES, playfulness: 0.85 },
      grudgeScore: 0,
      isDrawing: false,
      recentGrudgeRefusalAtMs: 0,
      nowMs: now,
      rng: () => 0.05,
    });
    assert.equal(tease.outcome, 'playful_tease_then_accept');
    assert.equal(tease.sidestepTease, true);

    // 5. Warm / Missing You -> enthusiastic faster jog
    const eager = evaluateMiConsentDecision({
      request: 'hug',
      drives: { ...BASE_DRIVES, warmth: 0.82, loneliness: 0.55 },
      grudgeScore: 0.05,
      isDrawing: false,
      recentGrudgeRefusalAtMs: 0,
      nowMs: now,
      rng: () => 0.9,
    });
    assert.equal(eager.outcome, 'enthusiastic_accept');
    assert.equal(eager.acceptNow, true);
    assert.ok(eager.speedMultiplier > 1.15);
  });
});
