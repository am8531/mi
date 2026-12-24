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

test('parseLiteRtLlmReply parses 3-line EXPR/ACTION/SAY format, code fences, and <|think|> blocks cleanly', () => {
  const raw = `<|think|>user asked to draw on the easel</|think|>
\`\`\`
EXPR: happy
ACTION: sketch_easel
SAY: yeah, let's head over to the easel.
\`\`\``;
  const pkt = parseLiteRtLlmReply(raw, 'curious');
  assert.ok(pkt);
  assert.equal(pkt.directiveExpr, 'gentle_smile');
  assert.equal(pkt.directiveIntent, 'sketch_easel');
  assert.equal(pkt.reply, "yeah, let's head over to the easel.");

  const comeHere = parseLiteRtLlmReply(
    'EXPR: gentle_smile\nACTION: come_here\nSAY: coming over to you now.',
    'curious',
  );
  assert.ok(comeHere);
  assert.equal(comeHere.directiveExpr, 'gentle_smile');
  assert.equal(comeHere.directiveIntent, 'come_here');
  assert.equal(comeHere.reply, 'coming over to you now.');

  const drawGround = parseLiteRtLlmReply(
    'EXPR: playful\nACTION: draw_ground\nSAY: okay, let me draw right here on the grass.',
    'curious',
  );
  assert.ok(drawGround);
  assert.equal(drawGround.directiveExpr, 'playful_spark');
  assert.equal(drawGround.directiveIntent, 'draw_ground');
  assert.equal(drawGround.reply, 'okay, let me draw right here on the grass.');
});

test('parseLiteRtLlmReply bare-token catcher NEVER leaks raw snake_case enum tokens into spoken reply', () => {
  const leakedTokens = `sleepy_drowsy
hug_user
hug_user
sit_together
- \`draw_nearby\`
come here, let's sit together for a minute.`;
  const pkt = parseLiteRtLlmReply(leakedTokens, 'curious');
  assert.ok(pkt);
  assert.equal(pkt.directiveExpr, 'sleepy_heavy');
  assert.equal(pkt.directiveIntent, 'hug_user');
  assert.equal(pkt.reply, "come here, let's sit together for a minute.");
  assert.doesNotMatch(pkt.reply, /hug_user|sit_together|sleepy_drowsy|draw_nearby/);

  // Inline glued raw enum token is also stripped and captured
  const glued = parseLiteRtLlmReply('SAY: coming right over! come_here', 'curious');
  assert.ok(glued);
  assert.equal(glued.directiveIntent, 'come_here');
  assert.equal(glued.reply, 'coming right over!');

  // Bare action-only output produces silent action (never speaks raw token)
  const bareActionOnly = parseLiteRtLlmReply('hug_user', 'cozy');
  assert.ok(bareActionOnly);
  assert.equal(bareActionOnly.directiveIntent, 'hug_user');
  assert.equal(bareActionOnly.reply, '');

  // Bare expression-only output with no speech returns null (never speaks raw token)
  assert.equal(parseLiteRtLlmReply('sleepy_drowsy', 'cozy'), null);
});

test('buildLiteRtChatPrompts injects Live Scene packet and simplified grounded 3-line system prompt', () => {
  const res = buildLiteRtChatPrompts({
    verifiedFact: 'quiet clearing',
    mood: 'happy',
    userMessage: 'how are you feeling?',
    mode: 'chat',
    sensoryPacket: '[LIVE SCENE]\nSky: bright daylight\nMood: relaxed, fond of the user, awake',
  });
  assert.match(res.userPrompt, /\[LIVE SCENE\]/);
  assert.match(res.userPrompt, /Sky: bright daylight/);
  assert.match(res.userPrompt, /User: how are you feeling\?/);
  assert.match(res.systemPrompt, /EXPR:/);
  assert.match(res.systemPrompt, /ACTION:/);
  assert.match(res.systemPrompt, /SAY:/);
  assert.doesNotMatch(res.systemPrompt, /THOUGHT:/);
  assert.doesNotMatch(res.systemPrompt, /MEM:/);
  assert.match(res.systemPrompt, /wanna draw on the easel\?/);
  assert.match(res.systemPrompt, /visit_carousel/);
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

test('Stateless LiteRT-LM chat uses generateOneShot and rolling 6-8 sanitized turns with exactly one [LIVE SCENE]', () => {
  const nativeLlmSrc = fs.readFileSync(
    path.resolve(process.cwd(), 'src/brain/miNativeLlm.ts'),
    'utf8',
  );
  // Confirm LiteRT-LM generateCognitivePacket calls MiLiteRtLlm.generateOneShot (not persistent .generate)
  const genPacketStart = nativeLlmSrc.indexOf('public async generateCognitivePacket(');
  assert.ok(genPacketStart > 0, 'generateCognitivePacket should exist in miNativeLlm.ts');
  const litertBranchStart = nativeLlmSrc.indexOf("if (this.activeEngine === 'litertlm')", genPacketStart);
  assert.ok(litertBranchStart > genPacketStart, 'litertlm branch should exist in generateCognitivePacket');
  const litertBranchSlice = nativeLlmSrc.slice(litertBranchStart, litertBranchStart + 3200);
  assert.match(litertBranchSlice, /MiLiteRtLlm\.generateOneShot\(/);
  assert.doesNotMatch(litertBranchSlice, /MiLiteRtLlm\.generate\(/);

  // Rolling history sanitizes out stale [LIVE SCENE], <|thought|>, EXPR:/ACTION:, and bare snake_case tokens
  const dirtyExchanges = Array.from({ length: 10 }, (_, idx) => ({
    user: `[LIVE SCENE]\nSky: golden sunset\n\nturn ${idx + 1} hello`,
    assistant: `<|thought|>secret</|thought|>\nEXPR: happy\nACTION: hug_user\nsleepy_drowsy\nSAY: reply ${idx + 1} hug_user`,
  }));
  const built = buildLiteRtChatPrompts({
    verifiedFact: 'quiet clearing',
    mood: 'happy',
    userMessage: 'what are we doing now?',
    recentExchanges: dirtyExchanges,
    mode: 'chat',
    sensoryPacket: '[LIVE SCENE]\nSky: bright daylight\nYou are currently: standing idle — NOT currently drawing.\nMood: relaxed, fond of the user, awake',
  });

  // Exactly ONE fresh [LIVE SCENE] block in the prompt
  const sceneMatches = built.userPrompt.match(/\[LIVE SCENE\]/g) ?? [];
  assert.equal(sceneMatches.length, 1);
  // Rolling window keeps last 5 turns (turns 6..10), drops turns 1..5
  assert.doesNotMatch(built.userPrompt, /turn 1 hello/);
  assert.doesNotMatch(built.userPrompt, /turn 5 hello/);
  assert.match(built.userPrompt, /turn 6 hello/);
  assert.match(built.userPrompt, /turn 10 hello/);
  // Zero leaked tags, thoughts, old sunset headers, or raw snake_case enum tokens in history
  assert.doesNotMatch(built.userPrompt, /golden sunset|hug_user|sleepy_drowsy|<\|thought\|>|EXPR:|ACTION:/);
});

test('Slot 2 vision confidence+margin gate and anti-hallucination factual memory filter reject noise', async () => {
  const { selectConfidentVisionMatches } = await import('./unifiedSensesUtils');
  const { isEligibleFactualMemory, mergeCoreAndEpisodicRecall } = await import('./miSemanticMemory');

  // Low cosine similarity rejected even if softmax score looks ok
  assert.deepEqual(
    selectConfidentVisionMatches([
      { label: 'wooden easel', score: 0.52, rawDot: 0.18 },
      { label: 'meadow tree', score: 0.25, rawDot: 0.12 },
    ]),
    [],
  );
  // Ambiguous near-tie rejected (insufficient top-1 vs top-2 margin)
  assert.deepEqual(
    selectConfidentVisionMatches([
      { label: 'wooden easel', score: 0.41, rawDot: 0.31 },
      { label: 'meadow tree', score: 0.39, rawDot: 0.30 },
    ]),
    [],
  );
  // Clear confident match with healthy margin passes
  const goodVision = selectConfidentVisionMatches([
    { label: 'wooden easel', score: 0.68, rawDot: 0.44 },
    { label: 'meadow tree', score: 0.19, rawDot: 0.28 },
  ]);
  assert.equal(goodVision.length, 2);
  assert.equal(goodVision[0].label, 'wooden easel');

  // Anti-hallucination memory gate NEVER stores Mi's own replies or speculative prose
  assert.equal(isEligibleFactualMemory('i was holding charcoal under the golden sunset', 'mi_reply'), false);
  assert.equal(isEligibleFactualMemory('i think maybe we were sketching with charcoal', 'llm_reflection'), false);
  assert.equal(isEligibleFactualMemory('hug_user sit_together', 'llm_reflection'), false);
  assert.equal(isEligibleFactualMemory('Friend named the maple tree Barnaby', 'user_fact'), true);
  assert.equal(isEligibleFactualMemory('Completed sketching a star on the easel', 'verified_event'), true);

  // Borderline low-similarity memories return empty instead of noisy guesses
  const noMatch = mergeCoreAndEpisodicRecall('quantum astrophysics equations', [
    { id: 'm1', text: 'we sat on the bench by the puddle', tier: 'episodic', salience: 0.5, createdAt: Date.now(), strength: 1 },
  ]);
  assert.equal(noMatch.hits.length, 0);
});

test('Chat-action 20s protection window, 7s LLM expression priority, and 25s post-chat reflection/decision cooldown work cleanly', async () => {
  const { CHAT_ACTION_PROTECTION_MS, isWithinChatActionProtection } = await import('./miAutonomousLife');
  const { LLM_CHAT_EXPRESSION_TTL_MS, resolveExpressionPriority } = await import('../scene/miExpressionPriority');
  const {
    POST_CHAT_REFLECTION_PAUSE_MS,
    shouldPauseBackgroundAfterChat,
    parseReflectionOutput,
  } = await import('./miReflectionEngine');
  const {
    POST_CHAT_DECISION_PAUSE_MS,
    parseAutonomousDecisionOutput,
  } = await import('./miAutonomousDecisionEngine');

  assert.equal(CHAT_ACTION_PROTECTION_MS, 20_000);
  const t0 = 1_700_000_000_000;
  assert.equal(isWithinChatActionProtection(t0 + CHAT_ACTION_PROTECTION_MS, t0 + 5_000), true);
  assert.equal(isWithinChatActionProtection(t0 + CHAT_ACTION_PROTECTION_MS, t0 + 19_999), true);
  assert.equal(isWithinChatActionProtection(t0 + CHAT_ACTION_PROTECTION_MS, t0 + 20_001), false);

  assert.ok(LLM_CHAT_EXPRESSION_TTL_MS >= 6000 && LLM_CHAT_EXPRESSION_TTL_MS <= 8000);
  const exprAt5s = resolveExpressionPriority({
    nowMs: t0 + 5_000,
    manualOverride: null,
    isBonkedNow: false,
    isPokeReactionNow: false,
    pokeEmotionKind: 'pouty',
    pokeEmoteKind: 'exclaim',
    isCaressReactionNow: false,
    caressEmotionKind: 'happy',
    isCaressHeartActive: false,
    isStartledNow: false,
    reactionEmotion: 'playful_spark',
    reactionExpiresAt: t0 + LLM_CHAT_EXPRESSION_TTL_MS,
    reactionEmoteGlyph: null,
    isQuestionEmoteNow: false,
    showEmoteGlyphs: true,
    lingeringEmotion: 'sleepy',
    isNapping: false,
    isDrawing: false,
    isThinking: false,
    isWindingCarousel: false,
    isSwingingNet: false,
    isWatchingButterfly: false,
    isWatchingDrawing: false,
    isInspecting: false,
    isLateNightLowEnergy: false,
    isWalking: false,
  });
  assert.equal(exprAt5s.emotion, 'playful_spark');
  assert.equal(exprAt5s.tier, 'reaction');

  assert.equal(POST_CHAT_REFLECTION_PAUSE_MS, 25_000);
  assert.equal(POST_CHAT_DECISION_PAUSE_MS, 25_000);
  assert.equal(shouldPauseBackgroundAfterChat(t0, t0 + 10_000), true);
  assert.equal(shouldPauseBackgroundAfterChat(t0, t0 + 24_999), true);
  assert.equal(shouldPauseBackgroundAfterChat(t0, t0 + 25_000), false);

  // Reflection & Autonomous Decision parsers scrub bare/inline snake_case enum tokens
  const refl = parseReflectionOutput(
    '<|think|>hidden</|think|>\nTHOUGHT: feeling cozy by the bench sleepy_drowsy hug_user\nCORE_MEM: friend likes wind chimes sit_together',
  );
  assert.ok(refl.thought);
  assert.doesNotMatch(refl.thought, /sleepy_drowsy|hug_user/);
  assert.ok(refl.coreMem);
  assert.doesNotMatch(refl.coreMem, /sit_together/);

  const dec = parseAutonomousDecisionOutput(
    'ACTION: sketch_easel\nEXPR: happy\nTHOUGHT: going to paint a cloud draw_nearby\nSAY: heading to the easel! sketch_easel',
  );
  assert.ok(dec);
  assert.equal(dec.action, 'sketch_easel');
  assert.ok(dec.thought && !dec.thought.includes('draw_nearby'));
  assert.ok(dec.say && !dec.say.includes('sketch_easel'));
});
