import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildCompactChatFactLine,
  decideOpenChatRoute,
} from './chatRoutingPolicy';

test('decideOpenChatRoute enforces exact 4-tier routing order', () => {
  // Tier 2: online + valid Gemini API key -> Gemini Cloud even if local LLM is loaded
  assert.equal(
    decideOpenChatRoute({
      isOffline: false,
      hasValidGeminiKey: true,
      isLocalLlmReady: true,
      forceCloudGemini: false,
    }),
    'gemini_cloud',
  );

  // Tier 3: no Gemini API key + Local Voice LLM loaded -> ALWAYS Local Voice LLM
  assert.equal(
    decideOpenChatRoute({
      isOffline: false,
      hasValidGeminiKey: false,
      isLocalLlmReady: true,
      forceCloudGemini: false,
    }),
    'local_voice_llm',
  );

  // Tier 3: offline + Local Voice LLM loaded -> ALWAYS Local Voice LLM
  assert.equal(
    decideOpenChatRoute({
      isOffline: true,
      hasValidGeminiKey: true,
      isLocalLlmReady: true,
      forceCloudGemini: false,
    }),
    'local_voice_llm',
  );

  // Tier 4: no Gemini key + no Local Voice LLM -> Built-In Fast Neural Voice
  assert.equal(
    decideOpenChatRoute({
      isOffline: false,
      hasValidGeminiKey: false,
      isLocalLlmReady: false,
      forceCloudGemini: false,
    }),
    'builtin_neural_voice',
  );

  // Explicit forceCloudGemini when online -> Gemini Cloud
  assert.equal(
    decideOpenChatRoute({
      isOffline: false,
      hasValidGeminiKey: false,
      isLocalLlmReady: true,
      forceCloudGemini: true,
    }),
    'gemini_cloud',
  );
});

test('buildCompactChatFactLine formats compact single-line Fact with mood, nearby, active drawing, and BGE memory', () => {
  const fact = buildCompactChatFactLine({
    mood: 'happy',
    facingOrNearSummary: 'Barnaby (the tree) (1.4m ahead)',
    topClipLabel: 'wooden easel',
    activeDrawingLabel: 'heart',
    activeDrawingSurface: 'easel',
    recalledMemoryText: 'the tree is called Barnaby',
  });
  assert.equal(fact.includes('\n'), false);
  assert.ok(fact.includes('Mood: happy'));
  assert.ok(fact.includes('Barnaby (the tree)'));
  assert.ok(fact.includes('Active easel drawing: heart'));
  assert.ok(fact.includes('Memory: the tree is called Barnaby'));
});
