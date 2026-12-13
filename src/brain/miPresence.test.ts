import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ABSENCE_THRESHOLD_MS,
  computeAbsenceReturnNote,
  formatAbsenceDuration,
} from './miPresence';

test('formatAbsenceDuration formats minutes, hours, and days cleanly', () => {
  assert.equal(formatAbsenceDuration(5 * 60_000), '5m');
  assert.equal(formatAbsenceDuration(42 * 60_000), '42m');
  assert.equal(formatAbsenceDuration(2 * 60 * 60_000), '2h');
  assert.equal(formatAbsenceDuration(48 * 60 * 60_000), '2d');
});

test('computeAbsenceReturnNote emits one-shot note only after >= 5 minutes away', () => {
  const now = 1_700_000_000_000;

  assert.equal(computeAbsenceReturnNote(null, now), null);
  assert.equal(
    computeAbsenceReturnNote(
      {
        lastActiveAt: now - (ABSENCE_THRESHOLD_MS - 1_000),
        leftWhileCarouselPlaying: false,
        sessionCount: 1,
      },
      now,
    ),
    null,
  );

  assert.equal(
    computeAbsenceReturnNote(
      {
        lastActiveAt: now - 12 * 60_000,
        leftWhileCarouselPlaying: false,
        sessionCount: 2,
      },
      now,
    ),
    'user returned after 12m',
  );

  assert.equal(
    computeAbsenceReturnNote(
      {
        lastActiveAt: now - 3 * 60 * 60_000,
        leftWhileCarouselPlaying: true,
        sessionCount: 4,
      },
      now,
    ),
    'user returned after 3h (left while carousel was playing)',
  );
});
