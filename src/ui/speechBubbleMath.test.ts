import test from 'node:test';
import assert from 'node:assert/strict';
import {
  clampSpeechBubblePosition,
  formatCompanionSpeechText,
} from './speechBubbleMath';

test('clampSpeechBubblePosition keeps wide speech bubbles strictly inside narrow S25 Ultra viewport', () => {
  const resRight = clampSpeechBubblePosition({
    anchorX: 400,
    anchorY: 260,
    bubbleWidth: 280,
    bubbleHeight: 64,
    viewportWidth: 412,
    viewportHeight: 915,
    edgePadding: 16,
  });

  // Right edge of bubble (x + bw/2) must stay <= vw - 16 (396)
  assert.ok(resRight.x + 140 <= 412 - 16 + 0.01);
  // Tail shifts right toward Yumi's actual anchorX
  assert.ok(resRight.tailOffsetX > 0);

  const resLeft = clampSpeechBubblePosition({
    anchorX: 12,
    anchorY: 260,
    bubbleWidth: 280,
    bubbleHeight: 64,
    viewportWidth: 412,
    viewportHeight: 915,
    edgePadding: 16,
  });

  // Left edge of bubble (x - bw/2) must stay >= 16
  assert.ok(resLeft.x - 140 >= 16 - 0.01);
  // Tail shifts left toward Yumi's actual anchorX
  assert.ok(resLeft.tailOffsetX < 0);
});

test('clampSpeechBubblePosition prevents vertical collision with top chrome and bottom input bar', () => {
  const high = clampSpeechBubblePosition({
    anchorX: 206,
    anchorY: 12,
    bubbleWidth: 200,
    bubbleHeight: 60,
    viewportWidth: 412,
    viewportHeight: 915,
    minTopClearance: 64,
    bottomClearance: 148,
  });
  assert.ok(high.y >= 64 + 60);

  const low = clampSpeechBubblePosition({
    anchorX: 206,
    anchorY: 900,
    bubbleWidth: 200,
    bubbleHeight: 60,
    viewportWidth: 412,
    viewportHeight: 915,
    minTopClearance: 64,
    bottomClearance: 148,
  });
  assert.ok(low.y <= 915 - 148);
});

test('formatCompanionSpeechText enforces canonical lowercase in Project Carousel mode', () => {
  assert.equal(formatCompanionSpeechText('Hello! It is the Ball.', true), 'hello! it is the ball.');
  assert.equal(formatCompanionSpeechText('Hello! It is the Ball.', false), 'Hello! It is the Ball.');
  assert.equal(formatCompanionSpeechText('   ', true), '');
});
