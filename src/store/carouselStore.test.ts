import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CAROUSEL_ANCHORS,
  CAROUSEL_DISC_RADIUS,
  CAROUSEL_WALKABLE_RADIUS,
  carouselLiveRef,
  carouselStore,
  checkTicTacToeWinner,
  pickYumiTicTacToeMove,
} from './carouselStore';

test('carouselStore defaults to Ep 12 Winter with clean bob silhouette (hat toggleable), no Ko-fi stone, and anonymous crayon flowers', () => {
  const snap = carouselStore.getSnapshot();
  assert.equal(snap.enabled, true);
  assert.equal(snap.era, 'ep12_winter');
  assert.equal(snap.yumiWearHat, false);
  carouselStore.setYumiWearHat(true);
  assert.equal(carouselStore.getSnapshot().yumiWearHat, true);
  carouselStore.setYumiWearHat(false);
  assert.equal(CAROUSEL_DISC_RADIUS, 10.2);
  assert.ok(CAROUSEL_WALKABLE_RADIUS < CAROUSEL_DISC_RADIUS);
  assert.ok(snap.viewerFlowers.length >= 12);
  assert.equal('kofiMonolith' in CAROUSEL_ANCHORS, false);
  assert.equal('plantedBy' in snap.viewerFlowers[0], false);
  assert.ok(snap.mailArchive.length >= 5);
});

test('deliverNewMail strips trailing !mail, normalizes author handle, and sets live flag', () => {
  const card = carouselStore.deliverNewMail('stay cozy in the snow! !mail', 'moopy33');
  assert.equal(card.text, 'stay cozy in the snow!');
  assert.equal(card.author, '@moopy33');
  assert.equal(carouselStore.getSnapshot().activeMailCard?.id, card.id);
  assert.equal(carouselLiveRef.hasActiveMail, true);

  carouselStore.openMailCard(null);
  assert.equal(carouselStore.getSnapshot().activeMailCard, null);
  assert.equal(carouselLiveRef.hasActiveMail, false);
});

test('checkTicTacToeWinner detects rows, columns, diagonals, and draw', () => {
  assert.equal(checkTicTacToeWinner(['X', 'X', 'X', '', '', '', '', '', '']), 'X');
  assert.equal(checkTicTacToeWinner(['O', '', '', 'O', '', '', 'O', '', '']), 'O');
  assert.equal(checkTicTacToeWinner(['X', '', '', '', 'X', '', '', '', 'X']), 'X');
  assert.equal(
    checkTicTacToeWinner(['X', 'O', 'X', 'X', 'O', 'O', 'O', 'X', 'X']),
    'draw',
  );
  assert.equal(checkTicTacToeWinner(['X', '', '', '', 'O', '', '', '', '']), '');
});

test('pickYumiTicTacToeMove wins when possible and blocks immediate player threats', () => {
  // Winning move for O at index 2
  assert.equal(pickYumiTicTacToeMove(['O', 'O', '', 'X', 'X', '', '', '', '']), 2);
  // Blocking move for X at index 6
  assert.equal(pickYumiTicTacToeMove(['X', 'O', '', 'X', '', '', '', '', '']), 6);
});

test('playTicTacToeCell places X, lets Yumi reply O, and resets cleanly', () => {
  carouselStore.resetTicTacToe();
  const res = carouselStore.playTicTacToeCell(0);
  assert.equal(res.accepted, true);
  assert.ok(res.yumiMove >= 0 && res.yumiMove <= 8 && res.yumiMove !== 0);
  const board = carouselStore.getSnapshot().ticTacToe.board;
  assert.equal(board[0], 'X');
  assert.equal(board[res.yumiMove], 'O');

  // Playing an already occupied cell is rejected
  const dup = carouselStore.playTicTacToeCell(0);
  assert.equal(dup.accepted, false);
});

test('shell game lifecycle transitions idle -> shuffling -> picking -> revealed and supports Yumi cheat', () => {
  carouselStore.startShellGame();
  assert.equal(carouselStore.getSnapshot().shellGame.phase, 'shuffling');
  carouselStore.finishShellShuffle();
  assert.equal(carouselStore.getSnapshot().shellGame.phase, 'picking');

  const cheatRes = carouselStore.pickShellCup(1, true);
  assert.equal(cheatRes, 'yumi_cheated');
  assert.equal(carouselStore.getSnapshot().shellGame.phase, 'revealed');
  assert.equal(carouselStore.getSnapshot().shellGame.lastResult, 'yumi_cheated');

  carouselStore.resetShellGame();
  assert.equal(carouselStore.getSnapshot().shellGame.phase, 'idle');
});

test('plantViewerFlower appends an anonymous mixed-media flower and triggerYumiDizzy/Peeking/Cheering set timers', () => {
  const before = carouselStore.getSnapshot().viewerFlowers.length;
  const flower = carouselStore.plantViewerFlower();
  assert.ok(flower.height > 0.5);
  assert.ok(carouselStore.getSnapshot().viewerFlowers.length >= before);

  carouselStore.triggerYumiDizzy(3000);
  assert.ok(carouselLiveRef.yumiDizzyUntil > 0);
  carouselStore.triggerYumiPeeking(2000);
  assert.ok(carouselLiveRef.yumiPeekingUntil > 0);
  carouselStore.triggerYumiCheering(2400);
  assert.ok(carouselLiveRef.yumiCheeringUntil > 0);
});

test('toggleMirrorFallen toggles Ep 11 knocked-over mirror state cleanly and ticTacToe tracks move sequence', () => {
  assert.equal(carouselStore.getSnapshot().mirrorFallen, false);
  const fallen = carouselStore.toggleMirrorFallen(true);
  assert.equal(fallen, true);
  assert.equal(carouselStore.getSnapshot().mirrorFallen, true);
  const stoodUp = carouselStore.toggleMirrorFallen(false);
  assert.equal(stoodUp, false);
  assert.equal(carouselStore.getSnapshot().mirrorFallen, false);

  carouselStore.resetTicTacToe();
  const seqBefore = carouselStore.getSnapshot().ticTacToe.lastMoveSeq;
  const res = carouselStore.playTicTacToeCell(4);
  assert.equal(res.accepted, true);
  const after = carouselStore.getSnapshot().ticTacToe;
  assert.equal(after.lastMoveSeq, seqBefore + 1);
  assert.equal(after.lastPlayerCell, 4);
  assert.ok(['none', 'outside_o', 'scribble_x'].includes(res.cheatKind));
});

test('pickUpWorldObject dismisses active mail so letters never remain stuck in Yumi hands', () => {
  carouselStore.deliverNewMail('hi yumi! !mail', '@viewer');
  assert.equal(carouselLiveRef.hasActiveMail, true);
  carouselStore.pickUpWorldObject('ball');
  assert.equal(carouselStore.getSnapshot().activeMailCard, null);
  assert.equal(carouselLiveRef.hasActiveMail, false);
  assert.equal(carouselLiveRef.carriedObject, 'ball');
  carouselStore.dropOrThrowCarriedObject('drop');
  assert.equal(carouselLiveRef.carriedObject, 'none');
  assert.equal(carouselLiveRef.hasActiveMail, false);
});
