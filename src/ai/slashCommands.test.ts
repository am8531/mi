import test from 'node:test';
import assert from 'node:assert/strict';
import {
  parseSlashCommand,
  resolveBallIdentityReaction,
  resolveLiveAiStateBadge,
} from './slashCommands';

test('parseSlashCommand resolves all 9 Project Carousel creator slash commands offline', () => {
  assert.deepEqual(parseSlashCommand('/spawn ball'), { kind: 'spawn_ball' });
  assert.deepEqual(parseSlashCommand('/remove ball'), { kind: 'remove_ball' });
  assert.deepEqual(parseSlashCommand('/spawn carousel'), { kind: 'spawn_carousel' });
  assert.deepEqual(parseSlashCommand('/spawn butterflies'), { kind: 'spawn_butterflies' });
  assert.deepEqual(parseSlashCommand('/spawn net'), { kind: 'spawn_net' });
  assert.deepEqual(parseSlashCommand('/spawn gazebo'), { kind: 'spawn_gazebo' });
  assert.deepEqual(parseSlashCommand('/spawn tea'), { kind: 'spawn_tea' });
  assert.deepEqual(parseSlashCommand('/spawn tictactoe'), { kind: 'spawn_tictactoe' });
  assert.deepEqual(parseSlashCommand('/spawn tic-tac-toe'), { kind: 'spawn_tictactoe' });
  assert.deepEqual(parseSlashCommand('/spawn garden'), { kind: 'spawn_garden' });
  assert.deepEqual(parseSlashCommand('/hat'), { kind: 'toggle_hat' });
  assert.equal(parseSlashCommand('hello mi'), null);
  assert.equal(parseSlashCommand('/unknown thing'), null);
});

test('resolveBallIdentityReaction distinguishes original first ball from replacements', () => {
  const first = resolveBallIdentityReaction(1);
  assert.equal(first.isReplacement, false);

  const second = resolveBallIdentityReaction(2);
  assert.equal(second.isReplacement, true);
  assert.equal(second.mood, 'annoyed');
  assert.match(second.text, /first ball/i);

  const third = resolveBallIdentityReaction(3);
  assert.equal(third.isReplacement, true);
  assert.match(third.text, /#3/);
});

test('resolveLiveAiStateBadge prioritizes active embodied states accurately', () => {
  const base = {
    isThinking: false,
    isDrawing: false,
    isWindingCarousel: false,
    isSwingingNet: false,
    carouselSpinning: false,
    isSitting: false,
    isWalking: false,
    isNapping: false,
    heldProp: 'none' as const,
    butterflyPerchOnMi: 'none' as const,
    hasCaughtButterfly: false,
    caughtButterflyGrey: 0,
    mood: 'neutral' as const,
  };

  assert.deepEqual(resolveLiveAiStateBadge({ ...base, isThinking: true }), {
    category: 'Thinking',
    detail: 'Thinking it over',
  });
  assert.deepEqual(resolveLiveAiStateBadge({ ...base, isWindingCarousel: true }), {
    category: 'Playing',
    detail: 'Winding the carousel',
  });
  assert.deepEqual(
    resolveLiveAiStateBadge({ ...base, isSitting: true, carouselSpinning: true }),
    { category: 'Sitting', detail: 'Listening to music' },
  );
  assert.deepEqual(
    resolveLiveAiStateBadge({ ...base, butterflyPerchOnMi: 'hat' }),
    { category: 'Investigating', detail: 'Butterfly on hat' },
  );
  assert.deepEqual(
    resolveLiveAiStateBadge({ ...base, isWalking: true }),
    { category: 'Exploring', detail: 'Wandering around' },
  );
});
