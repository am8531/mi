import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildCompactVoiceMessages,
  cleanOfflineLlmSpeech,
  COMPACT_VOICE_SYSTEM_PROMPT,
  estimateMessagesTokenCount,
  extractLocalLlmReplyText,
} from './voicePromptAndParser';

test('compact voice prompt stays under 180 tokens and omits bio boilerplate', () => {
  const messages = buildCompactVoiceMessages({
    sightFact: 'easel 1.1m ahead, drawing of a heart (taught by user)',
    mood: 'curious',
    userMessage: 'what is on the board?',
  });

  const estTokens = estimateMessagesTokenCount(messages);
  assert.ok(estTokens < 180, `Expected compact prompt < 180 tokens, got ${estTokens}`);

  const fullText = messages.map((m) => m.content).join('\n').toLowerCase();
  assert.equal(fullText.includes('you are mi'), false);
  assert.equal(fullText.includes('3d sketch world'), false);
  assert.equal(COMPACT_VOICE_SYSTEM_PROMPT.toLowerCase().includes('you are mi'), false);

  const last = messages[messages.length - 1];
  assert.equal(last.role, 'user');
  assert.ok(last.content.includes('[Sight: easel 1.1m ahead, drawing of a heart (taught by user); Mood: curious]'));
  assert.ok(last.content.includes('what is on the board?'));
});

test('cleanOfflineLlmSpeech strips <think> tags, bio parroting, and caps length', () => {
  const withThink = '<think>I should look at the ball</think> I see the gray ball near the puddle!';
  assert.equal(cleanOfflineLlmSpeech(withThink), 'I see the gray ball near the puddle!');

  const unclosedThink = '<think>thinking forever with no closing tag';
  assert.equal(cleanOfflineLlmSpeech(unclosedThink), '');

  const bioParrot = "I'm Mi, a tiny character in a 3D sketch world. I see your heart on the easel!";
  assert.equal(cleanOfflineLlmSpeech(bioParrot), 'I see your heart on the easel!');

  const multiSentence =
    'Looking down, the white ball sits right by my boots! There is also a puddle nearby. And a third sentence that should be dropped.';
  const cleaned = cleanOfflineLlmSpeech(multiSentence);
  assert.ok(cleaned.length <= 110, `Expected <= 110 chars, got ${cleaned.length}`);
  assert.equal(cleaned, 'Looking down, the white ball sits right by my boots!');
});

test('cleanOfflineLlmSpeech keeps 2nd sentence when 1st is under 4 words', () => {
  const shortLead = 'Oh! I see the red carousel spinning right ahead.';
  assert.equal(
    cleanOfflineLlmSpeech(shortLead),
    'Oh! I see the red carousel spinning right ahead.',
  );
});

test('extractLocalLlmReplyText handles chat array, string, and object outputs safely', () => {
  const chatOutput = [
    {
      generated_text: [
        { role: 'system', content: 'sys' },
        { role: 'user', content: 'hi' },
        { role: 'assistant', content: 'hello! the paper breeze feels nice.' },
      ],
    },
  ];
  assert.equal(extractLocalLlmReplyText(chatOutput), 'hello! the paper breeze feels nice.');

  const stringOutput = [{ generated_text: 'Mi: looking at the easel!' }];
  assert.equal(cleanOfflineLlmSpeech(extractLocalLlmReplyText(stringOutput)), 'looking at the easel!');

  assert.equal(extractLocalLlmReplyText(null), '');
  assert.equal(extractLocalLlmReplyText([]), '');
});
