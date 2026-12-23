import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  resolveLiveGazeFocus,
  type GazeFocusResolverInput,
} from './miGazeFocusHud';

function makeInput(overrides: Partial<GazeFocusResolverInput> = {}): GazeFocusResolverInput {
  return {
    gazeSource: 'idle',
    gazePoint: [0, 0.9, 2.0],
    miPos: [0, 0, 0],
    headYawRad: 0,
    isMoving: false,
    isDrawing: false,
    drawingCanvas: null,
    isWatchingDrawing: false,
    isNapping: false,
    isWindingCarousel: false,
    isSwingingNet: false,
    butterflyPerchOnMi: 'none',
    butterfliesPresent: true,
    focusTargetLabel: null,
    focusTargetAgeMs: Infinity,
    cameraFocusMode: 'auto',
    carouselEnabled: true,
    carouselEra: 'ep12_winter',
    userAvatarActive: false,
    userAvatarFirstPerson: false,
    visionPrimaryFocusLabel: null,
    visionPrimaryFocusAgeMs: Infinity,
    perceivedObjects: [
      {
        id: 'carousel',
        canonicalName: 'mini carousel',
        taughtNickname: null,
        category: 'landmark',
        position: [-2.4, 0.65, 0.2],
        distance: 2.4,
        relativeDir: 'to my left',
      },
      {
        id: 'mirror',
        canonicalName: 'standing mirror',
        taughtNickname: null,
        category: 'landmark',
        position: [2.8, 1.1, 0.4],
        distance: 2.8,
        relativeDir: 'to my right',
      },
    ],
    ...overrides,
  };
}

describe('miGazeFocusHud — Live Gaze & Focus HUD Resolver', () => {
  it('identifies explicit user, drawing, mail, carousel, and nap focus states cleanly', () => {
    const cam = resolveLiveGazeFocus(makeInput({ gazeSource: 'user_camera' }));
    assert.equal(cam.verb, 'looking at');
    assert.equal(cam.label, 'you');
    assert.equal(cam.category, 'user');
    assert.equal(cam.locked, true);

    const av1p = resolveLiveGazeFocus(
      makeInput({ gazeSource: 'user_avatar', userAvatarActive: true, userAvatarFirstPerson: true }),
    );
    assert.equal(av1p.label, 'you (up close)');

    const draw = resolveLiveGazeFocus(makeInput({ isDrawing: true, drawingCanvas: 'easel' }));
    assert.equal(draw.verb, 'focusing on');
    assert.equal(draw.label, 'painting easel');
    assert.equal(draw.category, 'drawing');

    const mail = resolveLiveGazeFocus(makeInput({ gazeSource: 'mail' }));
    assert.equal(mail.label, 'folded letter');

    const nap = resolveLiveGazeFocus(makeInput({ isNapping: true }));
    assert.equal(nap.verb, 'resting');
    assert.equal(nap.label, 'eyes closed');
  });

  it('matches live 3D gaze coordinates and head ray to the exact perceived world object', () => {
    // Looking left at the mini carousel (-2.4, 0.65, 0.2)
    const lookCarousel = resolveLiveGazeFocus(
      makeInput({
        gazeSource: 'look_target',
        gazePoint: [-2.35, 0.68, 0.22],
        headYawRad: Math.atan2(-2.4, 0.2),
      }),
    );
    assert.equal(lookCarousel.verb, 'focusing on');
    assert.equal(lookCarousel.label, 'mini carousel');
    assert.equal(lookCarousel.category, 'prop');

    // Glancing right at the standing mirror (2.8, 1.1, 0.4)
    const glanceMirror = resolveLiveGazeFocus(
      makeInput({
        gazeSource: 'survey',
        gazePoint: [2.75, 1.05, 0.42],
        headYawRad: Math.atan2(2.8, 0.4),
      }),
    );
    assert.equal(glanceMirror.verb, 'glancing at');
    assert.equal(glanceMirror.label, 'standing mirror');
  });

  it('respects explicit tapped focusTarget, upward sky gaze, and white_void era cleanly', () => {
    const tapped = resolveLiveGazeFocus(
      makeInput({
        gazeSource: 'focus_target',
        focusTargetLabel: 'The Tin Mailbox',
        focusTargetAgeMs: 1200,
      }),
    );
    assert.equal(tapped.verb, 'focusing on');
    assert.equal(tapped.label, 'tin mailbox');

    const snow = resolveLiveGazeFocus(
      makeInput({ gazeSource: 'survey', gazePoint: [0, 3.2, -3.0], carouselEra: 'ep12_winter' }),
    );
    assert.equal(snow.label, 'falling snow');

    const voidHorizon = resolveLiveGazeFocus(
      makeInput({
        gazeSource: 'idle',
        carouselEra: 'white_void',
        perceivedObjects: [],
      }),
    );
    assert.equal(voidHorizon.label, 'white horizon');
  });
});
