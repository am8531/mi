import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  AMBIENT_SPEECH_COOLDOWN_MS,
  BODY_FOLLOW_DEADZONE_RAD,
  EMOTE_DEFAULT_TTL_SEC,
  GAZE_LOCK_COOLDOWN_SEC,
  HEAD_SPRING_DAMPING,
  HEAD_SPRING_STIFFNESS,
  HEAD_YAW_MAX_RAD,
  IMPULSE_HOP_MAX_Y,
  MOOD_BRIGHT_BOUNCE_SCALE,
  MOOD_LOW_ENERGY_BREATH_SCALE,
  MOOD_LOW_ENERGY_CHIN_DIP_RAD,
  ORB_HAND_MIN_Y,
  POUT_HOLD_SEC,
  POUT_PEEK_ANGLE_RAD,
  QUESTION_EMOTE_COOLDOWN_MS,
  SPEECH_AUTO_FADE_MS,
  WALK_ANTICIPATION_LEAN_RAD,
  canAcceptSpeechTrigger,
  canTriggerQuestionEmote,
  clampOrbHandPosition,
  computeMoodMotionPhysics,
  createEmoteSlotState,
  createGazeHysteresisState,
  createHopSquashState,
  createPostureTransitionState,
  createPoutTurnAwayState,
  createSpeechQueueState,
  createSpring1D,
  createStartleFlinchState,
  createWalkMotionPolishState,
  isShortRefusalText,
  markSpeechFinished,
  markSpeechStarted,
  normalizeAngle,
  sampleOrganicBreath,
  samplePoutTurnAway,
  solveHeadFirstYaw,
  stepAngleSpring,
  stepEmoteSlot,
  stepGazeHysteresis,
  stepHopSquash,
  stepPhysicsBlocks,
  stepPostureTransition,
  stepSpring1D,
  stepStartleFlinch,
  stepWalkMotionPolish,
  triggerImpulseHop,
  triggerPoutTurnAway,
  triggerStartleFlinch,
  type PhysicsBlock,
  type WalkMotionPolishOutput,
} from './yumiSpringRig.ts';
import { createThinkingTellState, stepThinkingTell } from './miRigBridge.ts';
import {
  createIdleFidgetSchedulerState,
  evaluatePostDrawingVulnerability,
  stepIdleFidgetScheduler,
} from '../utils/organicMotion.ts';

describe('yumiSpringRig', () => {
  it('converges second-order damped springs smoothly without exploding on large dt', () => {
    const s = createSpring1D(0);
    for (let i = 0; i < 120; i++) {
      stepSpring1D(s, 1.0, HEAD_SPRING_STIFFNESS, HEAD_SPRING_DAMPING, 1 / 60);
    }
    assert.ok(Math.abs(s.pos - 1.0) < 0.01, `expected convergence near 1.0, got ${s.pos}`);
    assert.ok(Math.abs(s.vel) < 0.05);

    // Software WebGL slow-frame stability check (80ms frame)
    const slow = createSpring1D(0);
    for (let i = 0; i < 40; i++) {
      stepSpring1D(slow, 1.0, HEAD_SPRING_STIFFNESS, HEAD_SPRING_DAMPING, 0.08);
    }
    assert.ok(Number.isFinite(slow.pos) && Math.abs(slow.pos - 1.0) < 0.05);
  });

  it('wraps shortest path on stepAngleSpring across +/- PI seam', () => {
    const a = createSpring1D(Math.PI - 0.1);
    stepAngleSpring(a, -Math.PI + 0.1, 120, 14, 0.016);
    // Moving positively across +PI wraps to negative or stays near PI, never going backward toward 0
    assert.ok(Math.abs(a.pos) > 2.8, `expected shortest arc across PI seam, got ${a.pos}`);
  });

  it('keeps body still inside 35-degree deadzone and clamps head yaw to +/- 65 degrees', () => {
    const withinDeadzone = solveHeadFirstYaw(0.4, 0, false);
    assert.equal(withinDeadzone.targetBodyYaw, 0);
    assert.ok(Math.abs(withinDeadzone.targetHeadLocalYaw - 0.4) < 1e-6);

    const beyondDeadzone = solveHeadFirstYaw(1.2, 0, false);
    assert.ok(beyondDeadzone.targetBodyYaw > 0.5, 'body should rotate once head yaw exceeds 35 deg');
    assert.ok(Math.abs(beyondDeadzone.targetHeadLocalYaw) <= HEAD_YAW_MAX_RAD + 1e-6);
    assert.ok(Math.abs(beyondDeadzone.targetHeadLocalYaw - BODY_FOLLOW_DEADZONE_RAD) < 0.02);
  });

  it('triggers pout turn-away 150-180 deg away, holds 1.2s, then peeks ~45 deg back', () => {
    assert.equal(isShortRefusalText('hmph.'), true);
    assert.equal(isShortRefusalText('leave me alone!'), true);
    assert.equal(isShortRefusalText('no'), true);
    assert.equal(isShortRefusalText('i really like drawing butterflies with you'), false);

    const pout = createPoutTurnAwayState();
    triggerPoutTurnAway(pout, 0, 1);
    const turnedOffsetDeg = (Math.abs(normalizeAngle(pout.awayBodyYaw - 0)) * 180) / Math.PI;
    assert.ok(
      turnedOffsetDeg >= 150 && turnedOffsetDeg <= 180,
      `expected 150-180 deg turn-away, got ${turnedOffsetDeg}`,
    );

    // During hold period, head stays turned away
    const holdSample = samplePoutTurnAway(pout, POUT_HOLD_SEC * 0.5);
    assert.equal(holdSample.active, true);
    assert.equal(holdSample.targetHeadLocalYaw, 0);

    // After 1.2s, peeks head ~45 deg over shoulder
    const peekSample = samplePoutTurnAway(pout, POUT_HOLD_SEC);
    assert.equal(peekSample.active, true);
    assert.ok(Math.abs(Math.abs(peekSample.targetHeadLocalYaw) - POUT_PEEK_ANGLE_RAD) < 1e-5);
  });

  it('runs compact impulse hop capped to 0.10-0.14 units with stretch on launch and squash on landing', () => {
    const hop = createHopSquashState();
    triggerImpulseHop(hop, 1.0);
    assert.ok(hop.vy > 1.8 && hop.vy <= 2.2, `expected compact launch vy, got ${hop.vy}`);
    assert.ok(hop.scaleY.pos > 1.12);

    let maxY = 0;
    let sawLandingSquash = false;
    for (let i = 0; i < 60; i++) {
      const res = stepHopSquash(hop, 1 / 60);
      if (res.y > maxY) maxY = res.y;
      if (res.y === 0 && res.scaleY < 0.94) sawLandingSquash = true;
    }
    assert.ok(
      maxY >= 0.095 && maxY <= IMPULSE_HOP_MAX_Y + 0.001,
      `expected compact hop apex in [0.095, ${IMPULSE_HOP_MAX_Y}], got ${maxY}`,
    );
    assert.equal(sawLandingSquash, true, 'expected landing squash below 0.94');
    assert.ok(Math.abs(hop.scaleY.pos - 1.0) < 0.08);
  });

  it('clamps floating orb hands above ground and strictly outside cloak outer radius + 0.105', () => {
    for (const sampleY of [0.02, 0.22, 0.45, 0.72]) {
      const clamped = clampOrbHandPosition(0.05, sampleY, 0.05);
      assert.ok(clamped.y >= ORB_HAND_MIN_Y, `expected y >= ${ORB_HAND_MIN_Y}, got ${clamped.y}`);
      const u = Math.min(1, Math.max(0, clamped.y / 0.75));
      const cloakOuterR = 0.512 + (0.242 - 0.512) * Math.pow(u, 0.92);
      const radial = Math.hypot(clamped.x, clamped.z);
      assert.ok(
        radial >= cloakOuterR + 0.105 - 1e-6,
        `expected radial >= ${cloakOuterR + 0.105} at y=${clamped.y}, got ${radial}`,
      );
    }

    const highClear = clampOrbHandPosition(0.55, 0.52, 0.25);
    assert.ok(Math.abs(highClear.x - 0.55) < 1e-6);
    assert.ok(Math.abs(highClear.y - 0.52) < 1e-6);
    assert.ok(Math.abs(highClear.z - 0.25) < 1e-6);
  });

  it('holds autonomous gaze targets for at least 2.2s before switching, while allowing immediate user overrides', () => {
    const gaze = createGazeHysteresisState();
    const targetA: [number, number, number] = [2.0, 1.1, 1.0];
    const targetB: [number, number, number] = [-2.5, 1.0, -1.5];

    const lockA = stepGazeHysteresis(gaze, targetA, 0.08, 0.05, false);
    assert.deepEqual(lockA.target, targetA);

    // Within 2.2s lock window (e.g. 1.0s elapsed), a distant autonomous target B is ignored
    let midLock = lockA;
    for (let i = 0; i < 10; i++) {
      midLock = stepGazeHysteresis(gaze, targetB, -0.06, 0.1, false);
    }
    assert.deepEqual(midLock.target, targetA);

    // Smoothly follows minor movement (<= 0.75 units) of the same locked target
    const slightDrift: [number, number, number] = [2.2, 1.15, 1.1];
    const tracked = stepGazeHysteresis(gaze, slightDrift, 0.09, 0.1, false);
    assert.deepEqual(tracked.target, slightDrift);

    // Once total locked time >= GAZE_LOCK_COOLDOWN_SEC (2.2s), switches to target B
    let afterCooldown = tracked;
    for (let i = 0; i < 14; i++) {
      afterCooldown = stepGazeHysteresis(gaze, targetB, -0.06, 0.1, false);
    }
    assert.ok(GAZE_LOCK_COOLDOWN_SEC >= 2.2);
    assert.deepEqual(afterCooldown.target, targetB);

    // Explicit user target overrides lock immediately
    const userTarget: [number, number, number] = [0.2, 1.3, 3.0];
    const immediate = stepGazeHysteresis(gaze, userTarget, 0.0, 0.016, true);
    assert.deepEqual(immediate.target, userTarget);
  });

  it('enforces speech queue non-overwrite, 4.5s post-fade guard, 45s ambient cooldown, and 15s question emote cooldown', () => {
    const t0 = 100_000;
    const queue = createSpeechQueueState(t0);

    // Immediately after boot/init (t0), ambient speech is blocked by 4.5s + 45s guards
    assert.equal(canAcceptSpeechTrigger(queue, 'ambient', t0 + 1000), false);
    assert.equal(canAcceptSpeechTrigger(queue, 'ambient', t0 + SPEECH_AUTO_FADE_MS + 100), false);
    assert.equal(canAcceptSpeechTrigger(queue, 'ambient', t0 + AMBIENT_SPEECH_COOLDOWN_MS - 1), false);
    // User speech is always allowed
    assert.equal(canAcceptSpeechTrigger(queue, 'user', t0 + 1000), true);

    // After 45s ambient cooldown, ambient speech is permitted
    const tAmbient = t0 + AMBIENT_SPEECH_COOLDOWN_MS + 100;
    assert.equal(canAcceptSpeechTrigger(queue, 'ambient', tAmbient), true);

    // While typing, ambient speech is blocked
    markSpeechStarted(queue, 'ambient', tAmbient);
    assert.equal(canAcceptSpeechTrigger(queue, 'ambient', tAmbient + 60_000), false);

    // Right after finishing, ambient speech is blocked for at least 4.5s (and 45s from lastAmbientAt)
    markSpeechFinished(queue, tAmbient + 1200);
    assert.equal(canAcceptSpeechTrigger(queue, 'ambient', tAmbient + 1200 + SPEECH_AUTO_FADE_MS - 100), false);
    assert.equal(canAcceptSpeechTrigger(queue, 'ambient', tAmbient + AMBIENT_SPEECH_COOLDOWN_MS - 10), false);
    assert.equal(canAcceptSpeechTrigger(queue, 'ambient', tAmbient + AMBIENT_SPEECH_COOLDOWN_MS + 10), true);

    // Question emote strict 15s cooldown
    assert.equal(canTriggerQuestionEmote(0, t0), true);
    assert.equal(canTriggerQuestionEmote(t0, t0 + QUESTION_EMOTE_COOLDOWN_MS - 1), false);
    assert.equal(canTriggerQuestionEmote(t0, t0 + QUESTION_EMOTE_COOLDOWN_MS), true);
  });

  it('auto-expires 2D comic emotes after TTL, replaces immediately on new emote, and ties thought strictly to isThinking', () => {
    const slot = createEmoteSlotState();
    // Request '?' emote
    const first = stepEmoteSlot(slot, 'question', false, 0.016, 1);
    assert.equal(first.visibleKind, 'question');
    assert.equal(first.freshPop, true);
    assert.ok(first.opacity > 0.9);

    // Advance past 2.1s TTL while 'question' keeps being requested (simulating persistent curious mood)
    let latest = first;
    for (let i = 0; i < 150; i++) {
      latest = stepEmoteSlot(slot, 'question', false, 0.02, 1);
    }
    assert.equal(latest.visibleKind, 'none', `expected question emote to auto-expire after ${EMOTE_DEFAULT_TTL_SEC}s`);
    assert.equal(latest.opacity, 0);

    // New emote replaces immediately
    const replaced = stepEmoteSlot(slot, 'exclamation', false, 0.016, 2);
    assert.equal(replaced.visibleKind, 'exclamation');
    assert.equal(replaced.freshPop, true);

    // Thinking cloud shows only while isThinking === true and clears immediately when false
    const thinking = stepEmoteSlot(slot, 'none', true, 0.016, 2);
    assert.equal(thinking.visibleKind, 'thought');
    assert.ok(thinking.opacity > 0.9);

    const doneThinking = stepEmoteSlot(slot, 'none', false, 0.016, 2);
    assert.equal(doneThinking.visibleKind, 'none');
    assert.equal(doneThinking.opacity, 0);
  });

  it('stacks physics blocks cleanly and detects head bonk vs near-Mi startle', () => {
    const baseBlock: PhysicsBlock = {
      id: 'b1',
      x: 2.0,
      y: 0.2,
      z: 0,
      vx: 0,
      vy: 0,
      vz: 0,
      rotY: 0,
      size: 0.4,
      grounded: true,
      hasTriggeredBonk: false,
      hasTriggeredStartle: true,
      carriedByMi: false,
    };
    const stackedBlock: PhysicsBlock = {
      id: 'b2',
      x: 2.05,
      y: 1.4,
      z: 0.02,
      vx: 0,
      vy: 0,
      vz: 0,
      rotY: 0.1,
      size: 0.4,
      grounded: false,
      hasTriggeredBonk: false,
      hasTriggeredStartle: false,
      carriedByMi: false,
    };
    const blocks = [baseBlock, stackedBlock];
    for (let i = 0; i < 90; i++) {
      stepPhysicsBlocks(blocks, 0, 0, 1.18, 1 / 60);
    }
    // Second block rests cleanly atop first block (0.4 + 0.2 = 0.6)
    assert.ok(Math.abs(stackedBlock.y - 0.6) < 0.02, `expected stacked y=0.6, got ${stackedBlock.y}`);

    // Bonk check directly above Mi's head
    const bonkBlock: PhysicsBlock = {
      id: 'b3',
      x: 0.05,
      y: 2.0,
      z: 0.02,
      vx: 0,
      vy: -0.5,
      vz: 0,
      rotY: 0,
      size: 0.4,
      grounded: false,
      hasTriggeredBonk: false,
      hasTriggeredStartle: false,
      carriedByMi: false,
    };
    let bonked = false;
    for (let i = 0; i < 50; i++) {
      const ev = stepPhysicsBlocks([bonkBlock], 0, 0, 1.18, 1 / 60);
      if (ev.bonkedMi) bonked = true;
    }
    assert.equal(bonked, true, 'expected block falling on Mi head to trigger bonkedMi');
  });

  it('modulates breathing, spring stiffness/damping, chin dip, and bounce via mood-weighted motion physics', () => {
    const sleepy = computeMoodMotionPhysics({
      mood: 'sleepy',
      dominantEmotion: 'sleepy_drowsy',
      isTwilightOrNight: true,
      isLonely: false,
    });
    assert.equal(sleepy.breathRateScale, MOOD_LOW_ENERGY_BREATH_SCALE);
    assert.ok(Math.abs(sleepy.baselineChinDipRad - MOOD_LOW_ENERGY_CHIN_DIP_RAD) < 1e-5);
    assert.ok(sleepy.springDampingScale < 1.0);

    const happy = computeMoodMotionPhysics({
      mood: 'happy',
      dominantEmotion: 'playful',
      isTwilightOrNight: false,
      isLonely: false,
    });
    assert.equal(happy.bounceScale, MOOD_BRIGHT_BOUNCE_SCALE);
    assert.ok(happy.baselineChinDipRad < 0, 'happy posture lifts chin gently');
    assert.ok(happy.postureSlumpOffset < 0);
  });

  it('runs pre-walk anticipation (extended when grumpy/shy) with +4 deg lean and injects damped settle impulse on stop', () => {
    const normal = createWalkMotionPolishState();
    const out: WalkMotionPolishOutput = {
      phase: 'idle',
      holdStride: false,
      anticipationLeanRad: 0,
      sideGlanceYawRad: 0,
      settleForwardPitchRad: 0,
      settleScaleYOffset: 0,
    };

    // Start walk from idle -> enters anticipating beat (290ms with rng=0.5)
    stepWalkMotionPolish(
      normal,
      {
        dt: 0.05,
        wantsMove: true,
        isKeyWalking: false,
        grudgeScore: 0,
        shyness: 0.2,
        currentSpeed: 0,
        rng: () => 0.5,
      },
      out,
    );
    assert.equal(out.phase, 'anticipating');
    assert.equal(out.holdStride, true);
    assert.equal(out.sideGlanceYawRad, 0);

    // Mid-anticipation (3 x 50ms = 150ms) leans forward up toward +4 deg
    for (let i = 0; i < 3; i++) {
      stepWalkMotionPolish(
        normal,
        { dt: 0.05, wantsMove: true, isKeyWalking: false, grudgeScore: 0, shyness: 0.2, currentSpeed: 0, rng: () => 0.5 },
        out,
      );
    }
    assert.ok(out.anticipationLeanRad > 0.02 && out.anticipationLeanRad <= WALK_ANTICIPATION_LEAN_RAD + 1e-4);

    // After 0.35s total (4 more 50ms steps), enters walking
    for (let i = 0; i < 4; i++) {
      stepWalkMotionPolish(
        normal,
        { dt: 0.05, wantsMove: true, isKeyWalking: false, grudgeScore: 0, shyness: 0.2, currentSpeed: 1.9, rng: () => 0.5 },
        out,
      );
    }
    assert.equal(out.phase, 'walking');
    assert.equal(out.holdStride, false);

    // Stop moving -> injects forward-and-back damped settle impulse
    stepWalkMotionPolish(
      normal,
      { dt: 0.04, wantsMove: false, isKeyWalking: false, grudgeScore: 0, shyness: 0.2, currentSpeed: 0 },
      out,
    );
    assert.ok(out.settleForwardPitchRad > 0.01, `expected forward settle pitch impulse, got ${out.settleForwardPitchRad}`);

    // Grumpy walk (grudge >= 0.4) extends anticipation to 500-650ms with side-glance
    const grumpy = createWalkMotionPolishState();
    stepWalkMotionPolish(
      grumpy,
      { dt: 0.05, wantsMove: true, isKeyWalking: false, grudgeScore: 0.65, shyness: 0.2, currentSpeed: 0, rng: () => 0.5 },
      out,
    );
    assert.ok(grumpy.anticipationDurationSec >= 0.5 && grumpy.anticipationDurationSec <= 0.65);
    for (let i = 0; i < 5; i++) {
      stepWalkMotionPolish(
        grumpy,
        { dt: 0.05, wantsMove: true, isKeyWalking: false, grudgeScore: 0.65, shyness: 0.2, currentSpeed: 0, rng: () => 0.5 },
        out,
      );
    }
    assert.equal(out.holdStride, true);
    assert.ok(Math.abs(out.sideGlanceYawRad) > 0.1, 'expected shy/grumpy side-glance during reluctance beat');
  });

  it('triggers crisp 90ms poke startle shoulder hike, torso recoil, and 350ms startled_pinprick flash', () => {
    const flinch = createStartleFlinchState();
    triggerStartleFlinch(flinch);
    const out = stepStartleFlinch(flinch, 0.05);
    assert.equal(out.active, true);
    assert.equal(out.isStartleFlashNow, true);
    assert.ok(out.shoulderHikeOffset > 0.05, `expected crisp upward shoulder hike, got ${out.shoulderHikeOffset}`);
    assert.ok(out.torsoRecoilPitchRad < -0.02, `expected backward torso recoil, got ${out.torsoRecoilPitchRad}`);

    // Past 350ms, startle flash turns off cleanly so expression settles into shy/pouty
    let later = out;
    for (let i = 0; i < 8; i++) {
      later = stepStartleFlinch(flinch, 0.05);
    }
    assert.equal(later.isStartleFlashNow, false);
  });

  it('steps live thinking tell, idle fidget scheduler, and post-drawing vulnerability cleanly', () => {
    const think = createThinkingTellState();
    let tOut = stepThinkingTell(think, true, false, 0.05);
    for (let i = 0; i < 10; i++) {
      tOut = stepThinkingTell(think, true, false, 0.05);
    }
    assert.ok(Math.abs(tOut.headRollRad) > 0.08);
    assert.ok(tOut.headPitchRad < -0.03, 'thinking tilts chin slightly upward');
    assert.ok(tOut.eyePitchBiasRad < -0.05, 'thinking eyes glance upward');

    // Idle fidget scheduler never runs while chatting/acting, and favors shy_tuck in twilight
    const fidget = createIdleFidgetSchedulerState(4.5);
    const blocked = stepIdleFidgetScheduler(fidget, {
      dt: 0.1,
      canRun: false,
      isTwilightOrShyOrLonely: true,
      propCount: 3,
      rng: () => 0.2,
    });
    assert.equal(blocked.activeKind, 'none');

    let triggeredKind = 'none';
    for (let i = 0; i < 55; i++) {
      const f = stepIdleFidgetScheduler(fidget, {
        dt: 0.1,
        canRun: true,
        isTwilightOrShyOrLonely: true,
        propCount: 3,
        rng: () => 0.2,
      });
      if (f.activeKind !== 'none') {
        triggeredKind = f.activeKind;
        break;
      }
    }
    assert.equal(triggeredKind, 'shy_tuck');

    // Post-drawing vulnerability triggers within 45s near easel & close user
    const vuln = evaluatePostDrawingVulnerability({
      nowMs: 100_000,
      lastEaselDrawCompletedAtMs: 80_000,
      miDistToEaselM: 1.4,
      userDistToMiM: 1.8,
      isIdleStanding: true,
      hasActiveChatReaction: false,
      elapsedSec: 1.0,
    });
    assert.equal(vuln.active, true);
    assert.equal(vuln.requestShyMicroExpression, true);
  });

  it('blends posture transitions smoothly with anticipation/settle impulses and asymmetric organic breathing', () => {
    const pState = createPostureTransitionState();
    const baseIn = {
      dt: 0.016,
      isWalking: false,
      isSitting: false,
      isSittingOnGround: false,
      isCrouching: false,
      isDrawing: false,
      drawingCanvas: null as 'floor' | 'easel' | null,
      isNapping: false,
      carryWeight: 0,
      carryEffortPhase: 'none' as const,
      hasCarriedObject: false,
    };

    // Entering floor-drawing emits a soft downward settle impulse and eases dropY smoothly (no instant teleport!)
    const firstCrouch = stepPostureTransition(pState, {
      ...baseIn,
      isDrawing: true,
      drawingCanvas: 'floor',
    });
    assert.equal(firstCrouch.activity, 'drawing_floor');
    assert.ok(firstCrouch.impulsePop < -0.02, 'entering crouch emits downward settle pop');
    assert.ok(Math.abs(firstCrouch.dropY) < 0.02, 'dropY starts gently instead of snapping instantaneously');

    let settledCrouch = firstCrouch;
    for (let i = 0; i < 60; i++) {
      settledCrouch = stepPostureTransition(pState, {
        ...baseIn,
        isDrawing: true,
        drawingCanvas: 'floor',
      });
    }
    assert.ok(settledCrouch.dropY < -0.055, `expected smooth crouch drop, got ${settledCrouch.dropY}`);
    assert.ok(settledCrouch.pitchRad > 0.12, `expected forward draw lean, got ${settledCrouch.pitchRad}`);
    assert.equal(settledCrouch.impulsePop, 0);

    // Standing back up emits an upward rise pop and smoothly recovers to 0
    const standStart = stepPostureTransition(pState, baseIn);
    assert.equal(standStart.activity, 'standing');
    assert.ok(standStart.impulsePop > 0.03, 'standing up emits crisp upward rise pop');

    let standSettled = standStart;
    for (let i = 0; i < 70; i++) {
      standSettled = stepPostureTransition(pState, baseIn);
    }
    assert.ok(Math.abs(standSettled.dropY) < 0.005);
    assert.ok(Math.abs(standSettled.pitchRad) < 0.01);

    // Organic breath rises cleanly during inhale, peaks near 42% cycle, and rests calmly at exhale pause
    const inhalePeak = sampleOrganicBreath(Math.PI * 2 * 0.42);
    const exhalePause = sampleOrganicBreath(Math.PI * 2 * 0.94);
    assert.ok(inhalePeak.chestRise > 0.95);
    assert.equal(exhalePause.chestRise, 0);
  });
});
