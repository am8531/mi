import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MAX_REFLECTION_DRIVE_SHIFT,
  buildMailboxLetterPrompts,
  buildReflectionPrompts,
  formatDriveShiftSummary,
  parseDriveShiftSpec,
  parseReflectionOutput,
} from './miReflectionEngine';

test('parseDriveShiftSpec strictly clamps every drive delta to [-0.08, +0.08]', () => {
  const shifts = parseDriveShiftSpec('warmth +0.35, grudge -0.50, curiosity: 0.04, energy=-0.02');
  assert.equal(shifts.warmth, MAX_REFLECTION_DRIVE_SHIFT);
  assert.equal(shifts.grudge, -MAX_REFLECTION_DRIVE_SHIFT);
  assert.equal(shifts.curiosity, 0.04);
  assert.equal(shifts.energy, -0.02);

  const summary = formatDriveShiftSummary(shifts);
  assert.ok(summary && summary.includes('warmth +0.08') && summary.includes('grudge -0.08'));
});

test('parseReflectionOutput extracts THOUGHT, DRIVE_SHIFT, CORE_MEM, and LETTER while stripping <thought>', () => {
  const raw = `<|thought|>internal chain of thought should vanish</|thought|>
THOUGHT: the warm lantern glow feels peaceful after we waved at each other
DRIVE_SHIFT: warmth +0.06, loneliness -0.05
CORE_MEM: friend likes sitting by the meadow bench at dusk
LETTER: left a tiny doodle of our starlight clearing in the mailbox for you.`;

  const parsed = parseReflectionOutput(raw);
  assert.equal(
    parsed.thought,
    'the warm lantern glow feels peaceful after we waved at each other',
  );
  assert.equal(parsed.driveShifts.warmth, 0.06);
  assert.equal(parsed.driveShifts.loneliness, -0.05);
  assert.equal(parsed.coreMem, 'friend likes sitting by the meadow bench at dusk');
  assert.equal(
    parsed.letter,
    'left a tiny doodle of our starlight clearing in the mailbox for you.',
  );
});

test('parseReflectionOutput treats plain untagged reflective prose as fail-safe THOUGHT', () => {
  const parsed = parseReflectionOutput('just listening to the wind chimes softly in the breeze.');
  assert.equal(parsed.thought, 'just listening to the wind chimes softly in the breeze.');
  assert.deepEqual(parsed.driveShifts, {});
  assert.equal(parsed.coreMem, null);
});

test('prompt builders keep reflection and mailbox letter prompts compact for 4K NPU', () => {
  const refl = buildReflectionPrompts({
    sensoryPacketText: 'WORLD: golden hour\nDRIVES: warm',
    recentQuietTurns: ['User: hi mi', 'Mi: hey!'],
    reason: 'quiet idle',
  });
  assert.match(refl.systemPrompt, /THOUGHT:/);
  assert.match(refl.systemPrompt, /DRIVE_SHIFT:/);
  assert.match(refl.prompt, /RECENT CHAT:/);

  const letter = buildMailboxLetterPrompts({
    sensoryPacketText: 'WORLD: starlit night',
    recalledMemories: ['friend sketched a star'],
    absenceNote: 'friend was away for 4 hours',
  });
  assert.match(letter.systemPrompt, /LETTER:/);
  assert.match(letter.prompt, /TIME APART: friend was away for 4 hours/);
});
