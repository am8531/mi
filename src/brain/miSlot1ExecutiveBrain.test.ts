import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  buildLiteRtChatPrompts,
  parseLiteRtLlmReply,
} from './miLiteRtLlmBridge';
import {
  MiBrainWorkerKernel,
  handleBrainWorkerRequest,
} from './miBrainWorkerKernel';

test('parseLiteRtLlmReply parses uppercase flat directives (EXPR, ACTION, THOUGHT, MEM, REPLY) cleanly', () => {
  const raw = `<|thought|>thinking internally...</|thought|>
EXPR: sparkle_wonder
ACTION: sketch_easel
THOUGHT: i love painting clouds with them
MEM: friend enjoys pastel sunset clouds
REPLY: ooh, let's paint a tiny sunset cloud on the easel together!`;

  const pkt = parseLiteRtLlmReply(raw, 'curious');
  assert.ok(pkt);
  assert.equal(pkt.directiveExpr, 'fascinated_sparkle');
  assert.equal(pkt.directiveIntent, 'sketch_easel');
  assert.equal(pkt.thought, 'i love painting clouds with them');
  assert.equal(pkt.memory, 'friend enjoys pastel sunset clouds');
  assert.equal(pkt.reply, "ooh, let's paint a tiny sunset cloud on the easel together!");
});

test('parseLiteRtLlmReply handles directives after reply, inline, or completely omitted without ever failing', () => {
  const afterReply = `hey! wanna toss the ball around?\nEXPR: curious_tilt\nACTION: play_ball`;
  const p1 = parseLiteRtLlmReply(afterReply, 'happy');
  assert.ok(p1);
  assert.equal(p1.reply, 'hey! wanna toss the ball around?');
  assert.equal(p1.directiveExpr, 'curious_headtilt');
  assert.equal(p1.directiveIntent, 'play_ball');

  const plainOnly = `night. sleep well under the paper stars.`;
  const p2 = parseLiteRtLlmReply(plainOnly, 'calm');
  assert.ok(p2);
  assert.equal(p2.reply, 'night. sleep well under the paper stars.');
  assert.equal(p2.directiveIntent ?? 'none', 'none');

  const inline = `EXPR: sleepy_drowsy ACTION: rest REPLY: mm… curling up on the picnic blanket for a sec.`;
  const p3 = parseLiteRtLlmReply(inline, 'sleepy');
  assert.ok(p3);
  assert.equal(p3.directiveExpr, 'sleepy_heavy');
  assert.equal(p3.directiveIntent, 'rest');
  assert.equal(p3.reply, 'mm… curling up on the picnic blanket for a sec.');
});

test('buildLiteRtChatPrompts injects Live Sensory & World Packet when provided', () => {
  const res = buildLiteRtChatPrompts({
    verifiedFact: 'quiet clearing',
    mood: 'happy',
    userMessage: 'how are you feeling?',
    mode: 'chat',
    sensoryPacket: 'WORLD: golden hour · petals\nDRIVES: warm, curious',
  });
  assert.match(res.userPrompt, /WORLD: golden hour/);
  assert.match(res.userPrompt, /User: how are you feeling\?/);
  assert.match(res.systemPrompt, /EXPR:/);
  assert.match(res.systemPrompt, /REPLY:/);
});

test('MiBrainWorkerKernel nudge_drives strictly clamps reflection shifts to +/-0.08', () => {
  const kernel = new MiBrainWorkerKernel();
  const before = kernel.getSnapshot().drives;
  const resp = handleBrainWorkerRequest(kernel, {
    id: 42,
    type: 'nudge_drives',
    deltas: { warmth: 0.5, curiosity: -0.5, grudge: 0.04 },
  });
  assert.equal(resp.type, 'snapshot');
  if (resp.type === 'snapshot') {
    assert.ok(Math.abs(resp.snapshot.drives.warmth - Math.min(1, before.warmth + 0.08)) < 0.002);
    assert.ok(
      Math.abs(resp.snapshot.drives.curiosity - Math.max(0, before.curiosity - 0.08)) < 0.002,
    );
    assert.ok(Math.abs(resp.snapshot.drives.grudge - Math.min(1, before.grudge + 0.04)) < 0.002);
  }
});

test('MiLiteRtLlmPlugin.java exposes generateOneShot, uses Contents.Companion.of in code, and guards chat priority', () => {
  const javaPath = path.resolve(process.cwd(), 'native/android/MiLiteRtLlmPlugin.java');
  const src = fs.readFileSync(javaPath, 'utf8');
  const codeWithoutComments = src
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/\/\/.*$/gm, '');
  assert.match(codeWithoutComments, /@PluginMethod\s+public void generateOneShot\(PluginCall call\)/);
  assert.match(codeWithoutComments, /Contents\.Companion\.of\(/);
  assert.doesNotMatch(codeWithoutComments, /Contents\.of\(/);
  assert.match(codeWithoutComments, /pendingChatCount/);
  assert.match(codeWithoutComments, /inferenceBusy/);
  assert.match(codeWithoutComments, /\.put\("skipped",\s*true\)/);
  assert.match(codeWithoutComments, /tempConv\.close\(\)/);
});
