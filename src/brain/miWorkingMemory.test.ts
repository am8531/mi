import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createInitialWorkingMemory,
  formatWorkingMemoryForHeader,
  updateWorkingMemoryFromTurn,
} from './miWorkingMemory';

test('updateWorkingMemoryFromTurn tracks userName, activeGame, recentTopic, unresolvedPromise, and lastUserMood', () => {
  let state = createInitialWorkingMemory();
  state = updateWorkingMemoryFromTurn(state, "hey mi, my name is Maya and i'm pretty tired today", {
    nowMs: 1000,
  });
  assert.equal(state.userName, 'Maya');
  assert.equal(state.lastUserMood, 'tired');

  state = updateWorkingMemoryFromTurn(state, "let's play tic-tac-toe, brb one sec", {
    nowMs: 2000,
  });
  assert.equal(state.activeGame, 'tic-tac-toe');
  assert.equal(state.unresolvedPromise, 'user coming right back');

  const header = formatWorkingMemoryForHeader(state);
  assert.ok(header);
  assert.match(header, /user:Maya/);
  assert.match(header, /game:tic-tac-toe/);
  assert.match(header, /pending:user coming right back/);
  assert.match(header, /userMood:tired/);

  // Returning resolves the pending promise and quitting ends the active game
  state = updateWorkingMemoryFromTurn(state, "i'm back! done playing the game now", {
    nowMs: 3000,
  });
  assert.equal(state.unresolvedPromise, null);
  assert.equal(state.activeGame, null);
  assert.equal(state.userName, 'Maya');
});

test('does not misclassify common adjectives as userName', () => {
  const s = updateWorkingMemoryFromTurn(createInitialWorkingMemory(), "I'm tired and I'm okay");
  assert.equal(s.userName, null);
  assert.equal(s.lastUserMood, 'tired');
});
