import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createInitialTwentyQ,
  extractClueFromMiQuestion,
  formatActiveGamePromptLine,
  updateTwentyQFromMiReply,
  updateTwentyQFromUserTurn,
} from './miGameStateEngine';

test('miGameStateEngine tracks 20 Questions clues, ruled-out guesses, hints, and clean termination', () => {
  let st = createInitialTwentyQ();
  const t0 = 1_000_000;

  // Starts game on natural phrasing from S25 Ultra log
  st = updateTwentyQFromUserTurn(
    st,
    "let's play question game. i have one in mind, i'll answer with yes and no",
    t0,
  );
  assert.equal(st.active, true);
  assert.equal(st.turnCount, 1);

  // Mi asks a yes/no question
  st = updateTwentyQFromMiReply(st, 'ooh okay! is it something small?', t0 + 1000);
  st = updateTwentyQFromUserTurn(st, 'yes', t0 + 2000);
  assert.deepEqual(st.yesClues, ['small']);

  // Mi asks another question & user adds a hint
  st = updateTwentyQFromMiReply(st, 'small, huh? is it something you can see right now?', t0 + 3000);
  st = updateTwentyQFromUserTurn(st, 'yes you can see it if you choose to', t0 + 4000);
  assert.equal(st.yesClues.length, 2);
  assert.ok(st.userHints.some((h) => h.includes('you can see it')));

  // Mi guesses a concrete noun & user rules it out
  st = updateTwentyQFromMiReply(st, 'okay, maybe the tin mailbox?', t0 + 5000);
  st = updateTwentyQFromUserTurn(st, 'no no, i meant the word is something else, not mailbox', t0 + 6000);
  assert.ok(st.wrongGuesses.includes('tin mailbox') || st.wrongGuesses.includes('mailbox'));

  const line = formatActiveGamePromptLine(st, null, t0 + 6500);
  assert.ok(line);
  assert.match(line, /20 Questions/);
  assert.match(line, /YES:.*small/);
  assert.match(line, /RULED OUT:.*mailbox/);
  assert.match(line, /never repeat ruled-out guesses/i);

  // Cleanly ends on win/stop
  st = updateTwentyQFromUserTurn(st, 'you got it! bingo!', t0 + 7000);
  assert.equal(st.active, false);
  assert.equal(formatActiveGamePromptLine(st, null, t0 + 7100), null);
});

test('miGameStateEngine extracts clues cleanly and formats live Tic-Tac-Toe & Shell Cup banter', () => {
  const c1 = extractClueFromMiQuestion('hmm, is it alive?');
  assert.equal(c1.predicate, 'alive');
  assert.equal(c1.guessedNoun, null);

  const c2 = extractClueFromMiQuestion('wait, is it the grey ball?');
  assert.equal(c2.guessedNoun, 'grey ball');

  const now = 2_000_000;
  const tttLine = formatActiveGamePromptLine(
    createInitialTwentyQ(),
    {
      tttMovesCount: 5,
      tttWinner: null,
      tttCheatedRecently: true,
      tttCheatKind: 'outside_o',
      tttUpdatedAt: now - 5000,
    },
    now,
  );
  assert.ok(tttLine);
  assert.match(tttLine, /Tic-Tac-Toe/i);
  assert.match(tttLine, /outside the 3x3 grid/i);

  const shellLine = formatActiveGamePromptLine(
    createInitialTwentyQ(),
    {
      shellPhase: 'revealed',
      shellLastResult: 'yumi_cheated',
      shellStreak: 2,
      shellUpdatedAt: now - 4000,
    },
    now,
  );
  assert.ok(shellLine);
  assert.match(shellLine, /3-Cup Shell Game/i);
  assert.match(shellLine, /levitated/i);
});
