import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  filterVisibleRaycastHits,
  getEffectiveButterflyCount,
  isButterflyObject,
  isObjectActuallyVisible,
  pickSkyTapWhisper,
  type VisibleNodeLike,
} from './raycastVisibility';
import {
  buildGroundedStatusPill,
  formatMinimalStatusPill,
  type GroundedPillInput,
} from '../brain/miMindStream';
import {
  AMBIENT_WHISPERS_BY_MOOD,
  MOOD_PROUD_JOY_LINES,
  pickFreshFromPool,
  resetDialogueHistory,
} from '../brain/miDialogueBank';
import { composeBuiltInReply } from '../brain/miBuiltInResponder';
import { MiBuiltInCortex } from '../brain/miBuiltInCortex';
import { miWorldModel } from '../brain/miWorldModel';
import { miConfigRef } from '../config/miTuneConfig';
import { worldStore } from '../store/worldStore';
import { worldEditStore } from '../store/worldEditStore';

function makeNode(
  visible: boolean,
  parent: VisibleNodeLike | null = null,
  userData: Record<string, unknown> = {},
  type = 'Mesh',
): VisibleNodeLike {
  return { visible, parent, userData, type };
}

function makePillInput(overrides: Partial<GroundedPillInput> = {}): GroundedPillInput {
  return {
    isThinking: false,
    isDrawing: false,
    isWindingCarousel: false,
    isSwingingNet: false,
    carouselSpinning: false,
    carouselTimeLeftSec: 0,
    isSitting: false,
    isWalking: false,
    isNapping: false,
    heldProp: 'none',
    butterflyPerchOnMi: 'none',
    hasCaughtButterfly: false,
    caughtButterflyGrey: 0,
    mood: 'neutral',
    primaryFocus: null,
    topClip: null,
    perceivedObjects: [],
    recentTaughtLabel: null,
    autonomousActivityLabel: null,
    autonomousActivityCategory: null,
    butterfliesPresent: true,
    ...overrides,
  };
}

describe('raycastVisibility — ghost butterfly & hidden prop guard', () => {
  it('isObjectActuallyVisible checks the entire ancestor chain', () => {
    const root = makeNode(true, null);
    const hiddenParent = makeNode(false, root);
    const visibleChild = makeNode(true, hiddenParent);
    const visibleBranch = makeNode(true, root);
    const visibleLeaf = makeNode(true, visibleBranch);
    const hiddenLeaf = makeNode(false, visibleBranch);

    assert.equal(isObjectActuallyVisible(visibleLeaf), true);
    assert.equal(isObjectActuallyVisible(hiddenLeaf), false);
    assert.equal(isObjectActuallyVisible(visibleChild), false);
    assert.equal(isObjectActuallyVisible(null), false);
  });

  it('filterVisibleRaycastHits excludes ancestor-hidden meshes, visual helpers, and disabled butterflies', () => {
    const root = makeNode(true, null);
    const hiddenGroup = makeNode(false, root);
    const ghostMesh = makeNode(true, hiddenGroup);
    const bfGroup = makeNode(true, root, { isButterfly: true });
    const bfWing = makeNode(true, bfGroup);
    const helperMesh = makeNode(true, root, { isVisualHelper: true });
    const benchMesh = makeNode(true, root, { editablePropId: 'bench' });

    assert.equal(isButterflyObject(bfWing), true);
    assert.equal(isButterflyObject(benchMesh), false);

    const hits = [
      { object: ghostMesh, id: 'ghost' },
      { object: bfWing, id: 'bf' },
      { object: helperMesh, id: 'helper' },
      { object: benchMesh, id: 'bench' },
    ];

    const filteredNoBf = filterVisibleRaycastHits(hits, { allowButterflies: false });
    assert.deepEqual(
      filteredNoBf.map((h) => h.id),
      ['bench'],
    );

    const filteredWithBf = filterVisibleRaycastHits(hits, { allowButterflies: true });
    assert.deepEqual(
      filteredWithBf.map((h) => h.id),
      ['bf', 'bench'],
    );
  });

  it('getEffectiveButterflyCount returns 0 whenever butterflyCount <= 0 or ambientLife is false', () => {
    assert.equal(getEffectiveButterflyCount(0, true), 0);
    assert.equal(getEffectiveButterflyCount(-2, true), 0);
    assert.equal(getEffectiveButterflyCount(5, false), 0);
    assert.equal(getEffectiveButterflyCount(5, true), 5);
    assert.equal(getEffectiveButterflyCount(20, true), 12);
  });

  it('pickSkyTapWhisper matches weather/sky presets and NEVER mentions butterflies', () => {
    const cases = [
      { skyPreset: 'paper_daylight', weather: 'breeze', timeOfDay: 'golden' },
      { skyPreset: 'overcast', weather: 'breeze', timeOfDay: 'morning' },
      { skyPreset: 'night', weather: 'breeze', timeOfDay: 'twilight' },
      { skyPreset: 'paper_daylight', weather: 'drizzle', timeOfDay: 'golden' },
      { skyPreset: 'dream', weather: 'petals', timeOfDay: 'golden' },
    ];
    for (const c of cases) {
      for (let s = 0; s < 10; s++) {
        const line = pickSkyTapWhisper({ ...c, seed: s });
        assert.ok(line.length > 4);
        assert.equal(/butterfl/i.test(line), false, `unexpected butterfly mention: ${line}`);
      }
    }
  });
});

describe('zero-butterfly gating across status pill, world model, and dialogue', () => {
  it('status pills NEVER display Watching the butterflies when butterfliesPresent is false', () => {
    const bfFocus = {
      objectId: 'butterflies',
      label: 'butterflies',
      canonicalName: 'butterflies',
      category: 'creature' as const,
      distance: 1.2,
      relativeDir: 'ahead' as const,
      saliencePct: 92,
      liveState: '3 butterflies',
      isTaught: false,
      taughtNickname: null,
      worldPos: [1, 1.2, -1] as [number, number, number],
    };

    const pillZero = formatMinimalStatusPill(
      makePillInput({
        butterfliesPresent: false,
        primaryFocus: bfFocus,
        butterflyPerchOnMi: 'hat',
        hasCaughtButterfly: true,
        isSwingingNet: true,
        autonomousActivityLabel: 'Watching a butterfly',
      }),
    );
    assert.equal(/butterfl/i.test(pillZero.label), false);

    const badgeZero = buildGroundedStatusPill(
      makePillInput({
        butterfliesPresent: false,
        primaryFocus: bfFocus,
        butterflyPerchOnMi: 'hand',
        hasCaughtButterfly: true,
        isSwingingNet: true,
        autonomousActivityLabel: 'Watching a butterfly',
      }),
    );
    assert.equal(/butterfl/i.test(badgeZero.detail), false);

    const pillPresent = formatMinimalStatusPill(
      makePillInput({
        butterfliesPresent: true,
        primaryFocus: bfFocus,
      }),
    );
    assert.equal(pillPresent.label, 'Watching the butterflies');
  });

  it('miWorldModel.getPerceivedObjects omits butterflies at 0 and omits hidden props', () => {
    const prevCount = miConfigRef.current.world.butterflyCount;
    const prevAmbient = worldStore.getState().settings.ambientLife;
    try {
      miConfigRef.current.world.butterflyCount = 0;
      worldStore.clearButterflyState();
      const objectsAtZero = miWorldModel.getPerceivedObjects();
      assert.equal(
        objectsAtZero.some((o) => o.id === 'butterflies'),
        false,
        'butterflies must not be perceived when butterflyCount === 0',
      );
      const skyUp = miWorldModel.buildSightFactTag({ direction: 'up' });
      assert.equal(/butterfl/i.test(skyUp), false, `sky summary leaked butterflies: ${skyUp}`);

      miConfigRef.current.world.butterflyCount = 4;
      worldStore.updateSettings({ ambientLife: true }, true);
      const objectsWithBf = miWorldModel.getPerceivedObjects();
      assert.equal(
        objectsWithBf.some((o) => o.id === 'butterflies'),
        true,
        'butterflies should appear when butterflyCount > 0 and ambientLife is true',
      );

      // Hidden prop exclusion (chimes)
      worldEditStore.selectObject('chimes');
      worldEditStore.deleteSelected();
      const objectsAfterHide = miWorldModel.getPerceivedObjects();
      assert.equal(
        objectsAfterHide.some((o) => o.id === 'chimes'),
        false,
        'hidden built-in prop chimes must be excluded from perceived objects',
      );
      worldEditStore.restoreBuiltInProp('chimes');
    } finally {
      miConfigRef.current.world.butterflyCount = prevCount;
      worldStore.updateSettings({ ambientLife: prevAmbient }, true);
    }
  });

  it('dialogue bank and built-in responder never mention butterflies when butterfliesPresent is false', () => {
    resetDialogueHistory();
    for (let i = 0; i < 20; i++) {
      const proud = pickFreshFromPool(MOOD_PROUD_JOY_LINES, {
        butterfliesPresent: false,
        seed: i,
      });
      assert.equal(/butterfl/i.test(proud), false, `proud line leaked butterfly: ${proud}`);

      const curiousWhisper = pickFreshFromPool(AMBIENT_WHISPERS_BY_MOOD.curious, {
        butterfliesPresent: false,
        seed: i,
      });
      assert.equal(
        /butterfl/i.test(curiousWhisper),
        false,
        `curious whisper leaked butterfly: ${curiousWhisper}`,
      );
    }

    const cortex = new MiBuiltInCortex({ seed: 42, enablePersistence: false });
    const res = composeBuiltInReply(
      {
        userText: 'what are you looking at?',
        timeOfDay: 'golden',
        weather: 'breeze',
        focusedObject: 'butterflies',
        nearestLandmark: 'park bench',
        butterflyNearby: false,
        butterflyOnMi: true,
      },
      cortex,
    );
    assert.equal(
      /butterfl/i.test(res.reply),
      false,
      `responder leaked butterfly reply when absent: ${res.reply}`,
    );
  });
});
