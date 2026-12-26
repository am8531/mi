import test from 'node:test';
import assert from 'node:assert/strict';
import { resolveLiveGazeFocus, type GazeFocusResolverInput } from '../character/miGazeFocusHud';
import { carouselStore, DEFAULT_TREE_NOTES } from '../store/carouselStore';

function baseGazeInput(overrides: Partial<GazeFocusResolverInput> = {}): GazeFocusResolverInput {
  return {
    gazeSource: 'idle',
    gazePoint: [0, 0.9, 1.5],
    miPos: [0, 0, 0],
    headYawRad: 0,
    isMoving: false,
    isDrawing: false,
    drawingCanvas: null,
    isWatchingDrawing: false,
    isNapping: false,
    isWindingCarousel: false,
    isSwingingNet: false,
    heldProp: 'none',
    butterflyPerchOnMi: 'none',
    butterfliesPresent: true,
    focusTargetLabel: null,
    focusTargetAgeMs: Infinity,
    focusTargetDistM: undefined,
    cameraFocusMode: 'auto',
    carouselEnabled: true,
    carouselEra: 'ep12_winter',
    userAvatarActive: false,
    userAvatarFirstPerson: false,
    visionPrimaryFocusLabel: null,
    visionPrimaryFocusAgeMs: Infinity,
    perceivedObjects: [],
    ...overrides,
  };
}

test('v4 Phase 1: Gaze Focus HUD prioritizes held folded letter and expires stale distant props', () => {
  // Holding a folded letter overrides stale three shell cups focus target!
  const mailFocus = resolveLiveGazeFocus(
    baseGazeInput({
      heldProp: 'letter',
      focusTargetLabel: 'three shell cups',
      focusTargetAgeMs: 4000,
      focusTargetDistM: 1.5,
    }),
  );
  assert.equal(mailFocus.label, 'folded letter');
  assert.equal(mailFocus.verb, 'focusing on');
  assert.equal(mailFocus.locked, true);

  // Stale focusTarget older than 8s or far away (>4.5m) no longer locks HUD falsely
  const staleFar = resolveLiveGazeFocus(
    baseGazeInput({
      focusTargetLabel: 'three shell cups',
      focusTargetAgeMs: 9500,
      focusTargetDistM: 2.0,
    }),
  );
  assert.notEqual(staleFar.label, 'three shell cups');

  const farAway = resolveLiveGazeFocus(
    baseGazeInput({
      focusTargetLabel: 'three shell cups',
      focusTargetAgeMs: 3000,
      focusTargetDistM: 5.2,
    }),
  );
  assert.notEqual(farAway.label, 'three shell cups');
});

test('v4 Phase 3: Winter Pine Tree keepsake notes have zero @handles and support interactive pinning', () => {
  for (const note of DEFAULT_TREE_NOTES) {
    assert.doesNotMatch(note, /@/, `expected personal sketchbook note without @handle, got "${note}"`);
  }

  carouselStore.setPineNotesOpen(true);
  assert.equal(carouselStore.getSnapshot().pineNotesOpen, true);

  const pinned = carouselStore.pinTreeNote('stay warm by the lantern');
  assert.equal(pinned, 'stay warm by the lantern');
  assert.equal(carouselStore.getSnapshot().treeNotes[0], 'stay warm by the lantern');
  assert.equal(carouselStore.getSnapshot().treeNotes.length, 6);

  // Deduplicates cleanly when re-pinning same text
  carouselStore.pinTreeNote('STAY WARM BY THE LANTERN');
  assert.equal(
    carouselStore.getSnapshot().treeNotes.filter((n) => n.toLowerCase() === 'stay warm by the lantern')
      .length,
    1,
  );

  carouselStore.setPineNotesOpen(false);
  assert.equal(carouselStore.getSnapshot().pineNotesOpen, false);
});
