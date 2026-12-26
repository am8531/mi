import test from 'node:test';
import assert from 'node:assert/strict';
import {
  carouselLiveRef,
  carouselStore,
  type CarouselSeason,
} from '../store/carouselStore';
import { resolveSeasonAtmosphereSpec } from '../scene/carouselMaterials';
import {
  composePolaroidCaption,
  formatSeasonTag,
  miPolaroidAlbum,
  pickPolaroidShutterReaction,
} from '../store/miPolaroidAlbum';
import {
  resolveLiveGazeFocus,
  type GazeFocusResolverInput,
} from '../character/miGazeFocusHud';

function makeGazeInput(overrides: Partial<GazeFocusResolverInput> = {}): GazeFocusResolverInput {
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
    carouselSeason: 'winter',
    carouselTwilight: false,
    shootingStarActive: false,
    userAvatarActive: false,
    userAvatarFirstPerson: false,
    visionPrimaryFocusLabel: null,
    visionPrimaryFocusAgeMs: Infinity,
    perceivedObjects: [],
    ...overrides,
  };
}

test('Tic-Tac-Toe board starts completely empty by default', () => {
  const snap = carouselStore.getSnapshot();
  assert.equal(snap.ticTacToe.board.length, 9);
  assert.ok(snap.ticTacToe.board.every((cell) => cell === ''));
  assert.equal(snap.ticTacToe.winner, '');
});

test('all 4 Seasons x (Day | Starry Twilight) produce distinct rich atmospheres', () => {
  const seasons: CarouselSeason[] = ['winter', 'spring', 'summer', 'autumn'];
  const daySkies = new Set<string>();
  const dayTrees = new Set<string>();
  const twilightSkies = new Set<string>();

  for (const s of seasons) {
    const day = resolveSeasonAtmosphereSpec(s, false, false);
    const dusk = resolveSeasonAtmosphereSpec(s, true, false);
    assert.match(day.skyHex, /^#[0-9a-fA-F]{6}$/);
    assert.match(dusk.skyHex, /^#[0-9a-fA-F]{6}$/);
    assert.notEqual(day.skyHex, dusk.skyHex);
    assert.equal(day.showSketchSun, s !== 'winter');
    assert.equal(dusk.showSketchSun, false);
    assert.ok(dusk.lanternBoost > day.lanternBoost, `${s} twilight should boost lantern warmth`);
    daySkies.add(day.skyHex);
    dayTrees.add(day.treeFoliageHex);
    twilightSkies.add(dusk.skyHex);
  }

  assert.equal(daySkies.size, 4, 'each season should have a distinct daylight sky tint');
  assert.equal(dayTrees.size, 4, 'each season should have a distinct pine foliage tint');
  assert.equal(twilightSkies.size, 4, 'each season should have a distinct twilight sky tint');

  const whiteVoid = resolveSeasonAtmosphereSpec('spring', false, true);
  assert.equal(whiteVoid.showSketchSun, false);
  assert.equal(whiteVoid.lanternBoost, 0);
});

test('carouselStore season, twilight, wind gust, catch rally, and Polaroid album toggles work cleanly', () => {
  carouselStore.setSeason('spring');
  assert.equal(carouselStore.getSnapshot().season, 'spring');
  assert.equal(carouselStore.getSnapshot().twilightMode, false);
  assert.equal(carouselLiveRef.season, 'spring');

  carouselStore.setTwilightMode(true);
  assert.equal(carouselStore.getSnapshot().twilightMode, true);
  assert.equal(carouselStore.getSnapshot().era, 'twilight');

  carouselStore.setSeason('autumn');
  assert.equal(carouselStore.getSnapshot().season, 'autumn');
  assert.equal(carouselStore.getSnapshot().twilightMode, true);
  assert.equal(carouselStore.getSnapshot().era, 'twilight');

  carouselStore.setTwilightMode(false);
  assert.equal(carouselStore.getSnapshot().twilightMode, false);
  assert.equal(carouselStore.getSnapshot().era, 'daylight_void');

  carouselStore.triggerWindGust(1.1, 2000);
  assert.ok(carouselLiveRef.windGustStrength >= 1.0);
  assert.ok(carouselLiveRef.windGustUntil > 0);

  carouselStore.resetCatchRally();
  assert.equal(carouselStore.bumpCatchRally(), 1);
  assert.equal(carouselStore.bumpCatchRally(), 2);
  assert.equal(carouselStore.getSnapshot().catchRallyCount, 2);
  carouselStore.resetCatchRally();
  assert.equal(carouselStore.getSnapshot().catchRallyCount, 0);

  carouselStore.setPolaroidAlbumOpen(true);
  assert.equal(carouselStore.getSnapshot().polaroidAlbumOpen, true);
  carouselStore.setPolaroidAlbumOpen(false);
  assert.equal(carouselStore.getSnapshot().polaroidAlbumOpen, false);

  // Restore clean winter default
  carouselStore.setSeason('winter');
  carouselStore.setTwilightMode(false);
  assert.equal(carouselStore.getSnapshot().era, 'ep12_winter');
});

test('Polaroid caption composer, reaction cycler, and keepsake album CRUD work deterministically', () => {
  assert.equal(formatSeasonTag('spring', false), 'spring');
  assert.equal(formatSeasonTag('autumn', true), 'autumn twilight');

  assert.match(
    composePolaroidCaption({ season: 'spring', twilight: false, mood: 'happy' }),
    /cherry petals/i,
  );
  assert.match(
    composePolaroidCaption({ season: 'summer', twilight: false, mood: 'happy', catchRally: 4 }),
    /4 passes in a row/i,
  );
  assert.match(
    composePolaroidCaption({ season: 'autumn', twilight: true, mood: 'curious' }),
    /starry autumn twilight/i,
  );

  const r1 = pickPolaroidShutterReaction();
  const r2 = pickPolaroidShutterReaction();
  assert.notEqual(r1.line, r2.line);

  miPolaroidAlbum.clearAll();
  const added = miPolaroidAlbum.addSnapshot({
    dataUrl: 'data:image/jpeg;base64,AAAA',
    caption: 'quiet winter snowfall.',
    season: 'winter',
    twilight: false,
    mood: 'happy',
  });
  assert.equal(miPolaroidAlbum.getSnapshot().length, 1);
  assert.equal(miPolaroidAlbum.getSnapshot()[0].id, added.id);
  miPolaroidAlbum.deleteSnapshot(added.id);
  assert.equal(miPolaroidAlbum.getSnapshot().length, 0);
});

test('miGazeFocusHud resolves seasonal sky labels, ground fallbacks, and live shooting star lock', () => {
  const star = resolveLiveGazeFocus(
    makeGazeInput({ shootingStarActive: true, carouselTwilight: true }),
  );
  assert.equal(star.verb, 'watching');
  assert.equal(star.label, 'shooting star');
  assert.equal(star.locked, true);

  assert.equal(
    resolveLiveGazeFocus(
      makeGazeInput({ gazePoint: [0, 3.2, -3.0], carouselSeason: 'spring', carouselEra: 'daylight_void' }),
    ).label,
    'cherry petals',
  );
  assert.equal(
    resolveLiveGazeFocus(
      makeGazeInput({ gazePoint: [0, 3.2, -3.0], carouselSeason: 'autumn', carouselEra: 'daylight_void' }),
    ).label,
    'falling autumn leaves',
  );
  assert.equal(
    resolveLiveGazeFocus(
      makeGazeInput({ gazePoint: [0, 3.2, -3.0], carouselSeason: 'summer', carouselTwilight: true, carouselEra: 'twilight' }),
    ).label,
    'starry twilight sky',
  );
  assert.equal(
    resolveLiveGazeFocus(makeGazeInput({ carouselSeason: 'spring', carouselEra: 'daylight_void' })).label,
    'blossom meadow',
  );
  assert.equal(
    resolveLiveGazeFocus(makeGazeInput({ carouselSeason: 'autumn', carouselEra: 'daylight_void' })).label,
    'autumn clearing',
  );
});
