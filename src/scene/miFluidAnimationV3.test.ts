import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeCurvedHandArc,
  createCarouselFaceMorphState,
  createOcularKinematicsOutput,
  createOcularKinematicsState,
  createSecondaryMotionV3Output,
  createSecondaryMotionV3State,
  createSpeakingMicroOutput,
  createSpeakingMicroState,
  stepCarouselFaceMorph,
  stepOcularKinematics,
  stepSecondaryMotionV3,
  stepSpeakingMicroChoreography,
} from './miFluidAnimationV3';

test('v3 Phase 1: Ballistic ocular saccades fire fast, apply VOR counter-lead, and droop upper lids when looking down', () => {
  const st = createOcularKinematicsState(42);
  const out = createOcularKinematicsOutput();

  // Baseline steady center
  stepOcularKinematics(
    st,
    {
      dt: 0.016,
      targetGazeX: 0,
      targetGazeY: 0,
      headYawVel: 0,
      headPitchVel: 0,
      isConversing: false,
      isTrackingMovingTarget: false,
      isLowEnergy: false,
      microFixationScale: 0,
    },
    out,
  );
  assert.equal(out.isSaccading, false);

  // Instant gaze jump to the right + downward -> triggers ballistic saccade + lid droop + right foreshortening
  stepOcularKinematics(
    st,
    {
      dt: 0.016,
      targetGazeX: 0.9,
      targetGazeY: 0.85,
      headYawVel: 0,
      headPitchVel: 0,
      isConversing: false,
      isTrackingMovingTarget: false,
      isLowEnergy: false,
      microFixationScale: 0,
    },
    out,
  );
  assert.equal(out.isSaccading, true);

  // Advance ~110ms (7 frames) -> eyes should travel rapidly (>0.65) and naturally droop upper lids
  for (let i = 0; i < 7; i++) {
    stepOcularKinematics(
      st,
      {
        dt: 0.016,
        targetGazeX: 0.9,
        targetGazeY: 0.85,
        headYawVel: 0,
        headPitchVel: 0,
        isConversing: false,
        isTrackingMovingTarget: false,
        isLowEnergy: false,
        microFixationScale: 0,
      },
      out,
    );
  }
  assert.ok(out.gazeX > 0.65, `expected rapid ballistic gaze travel, got ${out.gazeX}`);
  assert.ok(out.gazeLidDrop > 0.10, `expected looking-down upper lid drop, got ${out.gazeLidDrop}`);
  assert.ok(out.rightRxScale < out.leftRxScale, 'far-side eye should subtly foreshorten on right glance');

  // Looking up lifts upper lashes cleanly
  for (let i = 0; i < 12; i++) {
    stepOcularKinematics(
      st,
      {
        dt: 0.016,
        targetGazeX: 0,
        targetGazeY: -0.9,
        headYawVel: 0,
        headPitchVel: 0,
        isConversing: false,
        isTrackingMovingTarget: true,
        isLowEnergy: false,
        microFixationScale: 0,
      },
      out,
    );
  }
  assert.ok(out.gazeLashLiftPx < -2.5, `expected upward glance lash lift, got ${out.gazeLashLiftPx}`);
  assert.ok(out.pursuitBlend > 0.5, 'smooth pursuit should engage when tracking moving target');

  // VOR counter-lead opposes sudden positive headYawVel
  const vorSt = createOcularKinematicsState(7);
  const vorOut = createOcularKinematicsOutput();
  for (let i = 0; i < 4; i++) {
    stepOcularKinematics(
      vorSt,
      {
        dt: 0.016,
        targetGazeX: 0,
        targetGazeY: 0,
        headYawVel: 2.5,
        headPitchVel: 0,
        isConversing: false,
        isTrackingMovingTarget: false,
        isLowEnergy: false,
        microFixationScale: 0,
      },
      vorOut,
    );
  }
  assert.ok(vorOut.gazeX < -0.04, `expected VOR counter-lead opposing positive headYawVel, got ${vorOut.gazeX}`);
});

test('v3 Phase 2: Carousel face morph smoothly interpolates eyelids, smug pupil glide, and blink rebound', () => {
  const m = createCarouselFaceMorphState();

  // Transition smoothly from neutral (drop=0) to pouty/mad (drop=0.38, tilt=0.28)
  stepCarouselFaceMorph(
    m,
    {
      lidDropL: 0.38,
      lidDropR: 0.38,
      lidTiltL: 0.28,
      lidTiltR: 0.28,
      lashLiftL: 0,
      lashLiftR: 0,
      eyeScaleY: 1,
      smugPupilX: -0.9,
      speakMouthOpen: 0.85,
      blushAlpha: 0.8,
      blinkClosed: 0,
    },
    0.016,
  );
  // Not an instant 1-frame snap!
  assert.ok(m.lidDropL.pos > 0 && m.lidDropL.pos < 0.2, `expected smooth morph ramp, got ${m.lidDropL.pos}`);

  for (let i = 0; i < 18; i++) {
    stepCarouselFaceMorph(
      m,
      {
        lidDropL: 0.38,
        lidDropR: 0.38,
        lidTiltL: 0.28,
        lidTiltR: 0.28,
        lashLiftL: 0,
        lashLiftR: 0,
        eyeScaleY: 1,
        smugPupilX: -0.9,
        speakMouthOpen: 0.85,
        blushAlpha: 0.8,
        blinkClosed: i === 5 ? 0.9 : 0.0,
      },
      0.016,
    );
    if (i === 6) {
      // Right as blink reopens (0.9 -> 0.0), blinkRebound velocity kicks upward (negative px)
      assert.ok(m.blinkRebound.pos < 0 || m.blinkRebound.vel < 0, 'blink open should fire subtle lash rebound');
    }
  }
  assert.ok(Math.abs(m.lidDropL.pos - 0.38) < 0.05, 'lidDrop should settle cleanly near target');
  assert.ok(m.smugPupilX.pos < -0.65, 'smug pupil should glide smoothly left');
  assert.ok(m.speakMouthOpen.pos > 0.65, 'speaking mouth pulse should open smoothly');
});

test('v3 Phase 3: Speaking micro-choreography lifts lashes on ? and nods on ! with conversational glance', () => {
  const st = createSpeakingMicroState();
  const out = createSpeakingMicroOutput();

  stepSpeakingMicroChoreography(st, true, '?', 10, 0.016, out);
  stepSpeakingMicroChoreography(st, true, '?', 10, 0.016, out);
  assert.ok(out.lashLiftPx < -0.4, `expected '?' lash lift, got ${out.lashLiftPx}`);
  assert.ok(Math.abs(out.headTiltRollRad) > 0.005, 'expected subtle head tilt on question mark');

  stepSpeakingMicroChoreography(st, true, '!', 18, 0.016, out);
  for (let i = 0; i < 4; i++) {
    stepSpeakingMicroChoreography(st, true, '!', 18, 0.016, out);
  }
  assert.ok(out.headNodPitchRad > 0.004, `expected '!' speaking nod, got ${out.headNodPitchRad}`);
});

test('v3 Phase 4 & 5: Secondary hair/bow/cloak/waltz motion and curved hand transition arcs work cleanly', () => {
  const sec = createSecondaryMotionV3State();
  const secOut = createSecondaryMotionV3Output();

  for (let i = 0; i < 10; i++) {
    stepSecondaryMotionV3(
      sec,
      {
        dt: 0.016,
        headYawVel: 2.2,
        headRollVel: 1.4,
        bodyYawRate: 1.6,
        walkWaddle: 0.06,
        walkBlend: 1,
        hopVel: 0.8,
        elapsed: i * 0.016,
        isCarouselWaltzing: true,
        isWinterBreeze: true,
      },
      secOut,
    );
  }
  assert.ok(secOut.hairYawRad < -0.01, 'hair yaw should lag opposite positive turn velocity');
  assert.ok(secOut.bowRollRad < -0.01, 'bow ribbon should flutter opposite body turn & waddle');
  assert.ok(secOut.cloakTwistYRad < -0.01, 'cloak skirt should twist with inertial turn lag');
  assert.ok(Math.abs(secOut.waltzRollRad) > 0.005, '3/4 carousel waltz should animate gently');

  const arcOut = { arcOffsetX: 0, arcOffsetY: 0, arcOffsetZ: 0, rollZ: 0 };
  computeCurvedHandArc(0.28, 0.44, 0.30, 0.12, 0.78, 0.35, -1.2, 1, arcOut);
  assert.ok(arcOut.arcOffsetY > 0.015, 'large hand transition should arc upward cleanly');
  assert.ok(arcOut.arcOffsetX > 0.01, 'right hand transition should flare gracefully outward');
  assert.ok(arcOut.rollZ > 0.1, 'hand roll should tilt with horizontal hand velocity');

  // At rest (zero distance), arc vanishes cleanly to 0
  computeCurvedHandArc(0.28, 0.44, 0.30, 0.28, 0.44, 0.30, 0, 1, arcOut);
  assert.equal(arcOut.arcOffsetX, 0);
  assert.equal(arcOut.arcOffsetY, 0);
  assert.equal(arcOut.arcOffsetZ, 0);
});
