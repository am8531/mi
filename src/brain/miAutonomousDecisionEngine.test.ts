import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AUTONOMOUS_DECISION_ACTIONS,
  PROACTIVE_SPEECH_COOLDOWN_MS,
  buildAutonomousDecisionPrompts,
  normalizeAutonomousDecisionAction,
  parseAutonomousDecisionOutput,
  shouldAllowProactiveSpeech,
} from './miAutonomousDecisionEngine';

test('normalizeAutonomousDecisionAction accepts all 14 canonical idle actions and common aliases', () => {
  for (const act of AUTONOMOUS_DECISION_ACTIONS) {
    assert.equal(normalizeAutonomousDecisionAction(act), act);
  }
  assert.equal(normalizeAutonomousDecisionAction('draw_easel'), 'sketch_easel');
  assert.equal(normalizeAutonomousDecisionAction('nap'), 'rest_sleep');
  assert.equal(normalizeAutonomousDecisionAction('wind_chimes'), 'visit_chimes');
  assert.equal(normalizeAutonomousDecisionAction('none'), 'stay_quiet');
});

test('parseAutonomousDecisionOutput extracts ACTION, EXPR, THOUGHT, and SAY with none suppression', () => {
  const raw = `<think>hidden planning</think>
ACTION: sketch_ground
EXPR: sparkle_wonder
THOUGHT: want to draw a tiny butterfly near the flowers
SAY: none`;

  const parsed = parseAutonomousDecisionOutput(raw);
  assert.ok(parsed);
  assert.equal(parsed.action, 'sketch_ground');
  assert.equal(parsed.expr, 'fascinated_sparkle');
  assert.equal(parsed.thought, 'want to draw a tiny butterfly near the flowers');
  assert.equal(parsed.say, null);
});

test('parseAutonomousDecisionOutput preserves proactive SAY when non-empty', () => {
  const raw = `ACTION: offer_hug
EXPR: hug_bliss
THOUGHT: missed them while sketching
SAY: hey, come here for a quick meadow hug?`;

  const parsed = parseAutonomousDecisionOutput(raw);
  assert.ok(parsed);
  assert.equal(parsed.action, 'offer_hug');
  assert.equal(parsed.expr, 'adore_brief');
  assert.equal(parsed.say, 'hey, come here for a quick meadow hug?');
});

test('shouldAllowProactiveSpeech enforces 60s minimum cooldown', () => {
  assert.equal(shouldAllowProactiveSpeech(0, 10_000), true);
  assert.equal(shouldAllowProactiveSpeech(100_000, 145_000), false);
  assert.equal(
    shouldAllowProactiveSpeech(100_000, 100_000 + PROACTIVE_SPEECH_COOLDOWN_MS),
    true,
  );

  const prompts = buildAutonomousDecisionPrompts('WORLD: sunny afternoon');
  assert.match(prompts.systemPrompt, /ACTION:/);
  assert.match(prompts.prompt, /WORLD: sunny afternoon/);
});
