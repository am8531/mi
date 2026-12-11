import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildBoardVerifiedFact,
  buildCompactVoiceMessages,
  cleanOfflineLlmSpeech,
  COMPACT_VOICE_SYSTEM_PROMPT,
  estimateMessagesTokenCount,
  extractLocalLlmReplyText,
  verifyGroundedVoiceReply,
} from './voicePromptAndParser';

test('plain-English Fact/Question prompt omits bracket tags, bio boilerplate, and unrelated few-shot examples', () => {
  const messages = buildCompactVoiceMessages({
    verifiedFact: 'The drawing board is blank right now.',
    userMessage: 'look at the board',
  });

  // Direct inspection query: strictly [system, user] (0 prior turns, 0 few-shot traps)
  assert.equal(messages.length, 2);
  const estTokens = estimateMessagesTokenCount(messages);
  assert.ok(estTokens < 120, `Expected compact prompt < 120 tokens, got ${estTokens}`);

  const fullText = messages.map((m) => m.content).join('\n');
  assert.equal(fullText.toLowerCase().includes('you are mi'), false);
  assert.equal(fullText.toLowerCase().includes('3d sketch world'), false);
  assert.equal(fullText.includes('[Sight:'), false);
  assert.equal(
    COMPACT_VOICE_SYSTEM_PROMPT,
    'You are a cute, shy girl replying in 1 short sentence (max 14 words). State ONLY the Fact below. Do not invent anything else. Never introduce yourself.',
  );

  const last = messages[messages.length - 1];
  assert.equal(last.role, 'user');
  assert.equal(
    last.content,
    'Fact: The drawing board is blank right now.\nQuestion: look at the board\nReply in 1 short sentence:',
  );
});

test('buildCompactVoiceMessages includes at most 1 prior user/assistant exchange when provided', () => {
  const messages = buildCompactVoiceMessages({
    verifiedFact: 'Right now I am standing near the carousel.',
    userMessage: 'what are you doing?',
    lastExchange: {
      user: 'hi',
      assistant: 'hey! just watching the clouds.',
    },
  });

  assert.equal(messages.length, 4);
  assert.equal(messages[0].role, 'system');
  assert.equal(messages[1].role, 'user');
  assert.equal(messages[1].content, 'hi');
  assert.equal(messages[2].role, 'assistant');
  assert.equal(messages[2].content, 'hey! just watching the clouds.');
  assert.equal(messages[3].role, 'user');
  assert.ok(messages[3].content.startsWith('Fact: Right now I am standing near the carousel.'));
});

test('buildBoardVerifiedFact generates exact facts and requiredKeywords for blank, taught, and guessed drawings', () => {
  const blank = buildBoardVerifiedFact({
    hasEaselDrawing: false,
    taughtLabel: null,
    topGuess: null,
  });
  assert.equal(blank.verifiedFact, 'The drawing board is blank right now.');
  assert.deepEqual(blank.requiredKeywords, ['blank', 'empty', 'nothing', 'draw']);

  const taught = buildBoardVerifiedFact({
    hasEaselDrawing: true,
    taughtLabel: 'heart',
    topGuess: 'apple',
  });
  assert.equal(taught.verifiedFact, 'On the drawing board is the heart you taught me.');
  assert.deepEqual(taught.requiredKeywords, ['heart']);

  const guessed = buildBoardVerifiedFact({
    hasEaselDrawing: true,
    taughtLabel: null,
    topGuess: 'butterfly',
  });
  assert.equal(
    guessed.verifiedFact,
    'On the drawing board is a drawing that looks like a butterfly.',
  );
  assert.deepEqual(guessed.requiredKeywords, ['butterfly']);
});

test('verifyGroundedVoiceReply rejects off-topic LLM hallucinations and accepts grounded facts', () => {
  // Exact regression bug reported by user!
  const hallucinatedBlank = verifyGroundedVoiceReply({
    rawReply: "oh boy, i'm glad it worked out well for you",
    cleanedReply: "oh boy, i'm glad it worked out well for you",
    requiredKeywords: ['blank', 'empty', 'nothing', 'draw'],
    verifiedFact: 'The drawing board is blank right now.',
  });
  assert.equal(hallucinatedBlank.accepted, false);

  // Off-topic reply missing the taught drawing keyword
  const wrongTopic = verifyGroundedVoiceReply({
    rawReply: 'The weather looks sunny today!',
    cleanedReply: 'The weather looks sunny today!',
    requiredKeywords: ['heart'],
    verifiedFact: 'On the drawing board is the heart you taught me.',
  });
  assert.equal(wrongTopic.accepted, false);

  // Grounded blank board reply -> accepted
  const groundedBlank = verifyGroundedVoiceReply({
    rawReply: 'The drawing board is blank right now, want to draw?',
    cleanedReply: 'The drawing board is blank right now, want to draw?',
    requiredKeywords: ['blank', 'empty', 'nothing', 'draw'],
    verifiedFact: 'The drawing board is blank right now.',
  });
  assert.equal(groundedBlank.accepted, true);

  // Grounded taught heart reply -> accepted
  const groundedHeart = verifyGroundedVoiceReply({
    rawReply: "Ooh, that's the heart you taught me on the board!",
    cleanedReply: "Ooh, that's the heart you taught me on the board!",
    requiredKeywords: ['heart'],
    verifiedFact: 'On the drawing board is the heart you taught me.',
  });
  assert.equal(groundedHeart.accepted, true);

  // Even without requiredKeywords (open chat), reject glaring off-topic filler
  const openChatHallucination = verifyGroundedVoiceReply({
    rawReply: "Oh boy, I'm glad it worked out well for you!",
    cleanedReply: "Oh boy, I'm glad it worked out well for you!",
    requiredKeywords: [],
    verifiedFact: 'Right now I am standing near the bench.',
  });
  assert.equal(openChatHallucination.accepted, false);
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
