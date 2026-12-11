import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BLANK_SURFACE_KEYWORDS,
  buildBoardVerifiedFact,
  buildCompactVoiceMessages,
  cleanOfflineLlmSpeech,
  COMPACT_VOICE_SYSTEM_PROMPT,
  estimateMessagesTokenCount,
  extractLocalLlmReplyText,
  stripLocalLlmSpecialTokens,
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

test('buildCompactVoiceMessages supports 1-2 short recent exchanges trimmed under 180 chars total', () => {
  const messages = buildCompactVoiceMessages({
    verifiedFact: 'Mood: happy. Near: the carousel (1.2m ahead).',
    userMessage: 'what should we do next?',
    recentExchanges: [
      {
        user: 'hi mi, how are you feeling today in your cozy paper courtyard?',
        assistant: 'feeling super bright! just listening to the little carousel spin.',
      },
      {
        user: 'can we draw something together later?',
        assistant: 'yes!! i would love to sketch a star or heart with you.',
      },
    ],
  });

  // System + 2 exchanges (4 turns) + final Fact/Question user turn = 6 messages
  assert.equal(messages.length, 6);
  const historyChars = messages
    .slice(1, -1)
    .reduce((sum, m) => sum + m.content.length, 0);
  assert.ok(historyChars <= 180, `Expected trimmed history <= 180 chars, got ${historyChars}`);
  assert.equal(messages[messages.length - 1].role, 'user');
  assert.ok(messages[messages.length - 1].content.startsWith('Fact: Mood: happy.'));
});

test('buildCompactVoiceMessages drops prior exchanges when mode is inspect', () => {
  const messages = buildCompactVoiceMessages({
    verifiedFact: 'The drawing board is blank right now.',
    userMessage: 'look at the board',
    mode: 'inspect',
    recentExchanges: [{ user: 'hi', assistant: 'hello!' }],
  });
  assert.equal(messages.length, 2);
});

test('buildBoardVerifiedFact generates exact facts, expanded blank keywords, and isPositiveFact flag', () => {
  const blank = buildBoardVerifiedFact({
    hasEaselDrawing: false,
    taughtLabel: null,
    topGuess: null,
  });
  assert.equal(blank.verifiedFact, 'The drawing board is blank right now.');
  assert.equal(blank.isPositiveFact, false);
  assert.deepEqual(blank.requiredKeywords, [...BLANK_SURFACE_KEYWORDS]);
  assert.ok(blank.requiredKeywords.includes('no drawing'));
  assert.ok(blank.requiredKeywords.includes("isn't anything"));
  assert.ok(blank.requiredKeywords.includes('clear'));
  assert.ok(blank.requiredKeywords.includes('bare'));

  const taught = buildBoardVerifiedFact({
    hasEaselDrawing: true,
    taughtLabel: 'heart',
    topGuess: 'apple',
  });
  assert.equal(taught.verifiedFact, 'On the drawing board is the heart you taught me.');
  assert.equal(taught.isPositiveFact, true);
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
  assert.equal(guessed.isPositiveFact, true);
  assert.deepEqual(guessed.requiredKeywords, ['butterfly']);
});

test('verifyGroundedVoiceReply accepts expanded blank phrasings and rejects negated positive facts', () => {
  // Expanded blank board phrasings -> accepted!
  for (const phrasing of [
    "There isn't anything on the easel yet.",
    'The board looks completely clear and bare right now.',
    'There is no drawing on the board right now.',
  ]) {
    const res = verifyGroundedVoiceReply({
      rawReply: phrasing,
      cleanedReply: phrasing,
      requiredKeywords: BLANK_SURFACE_KEYWORDS,
      verifiedFact: 'The drawing board is blank right now.',
      isPositiveFact: false,
    });
    assert.equal(res.accepted, true, `Expected blank phrasing to be accepted: "${phrasing}"`);
  }

  // Positive fact ("heart") contradicted by negation -> REJECTED!
  for (const contradicted of [
    "There's no heart on the board right now.",
    "That's not a heart at all!",
    "I don't see a heart on the easel.",
    "It isn't a heart.",
  ]) {
    const res = verifyGroundedVoiceReply({
      rawReply: contradicted,
      cleanedReply: contradicted,
      requiredKeywords: ['heart'],
      verifiedFact: 'On the drawing board is the heart you taught me.',
      isPositiveFact: true,
    });
    assert.equal(
      res.accepted,
      false,
      `Expected negated positive-fact reply to be rejected: "${contradicted}"`,
    );
  }

  // Positive fact affirmed -> ACCEPTED!
  const positiveOk = verifyGroundedVoiceReply({
    rawReply: "Ooh, that's the heart you taught me on the board!",
    cleanedReply: "Ooh, that's the heart you taught me on the board!",
    requiredKeywords: ['heart'],
    verifiedFact: 'On the drawing board is the heart you taught me.',
    isPositiveFact: true,
  });
  assert.equal(positiveOk.accepted, true);

  // Off-topic hallucination regression -> REJECTED!
  const hallucinatedBlank = verifyGroundedVoiceReply({
    rawReply: "oh boy, i'm glad it worked out well for you",
    cleanedReply: "oh boy, i'm glad it worked out well for you",
    requiredKeywords: BLANK_SURFACE_KEYWORDS,
    verifiedFact: 'The drawing board is blank right now.',
    isPositiveFact: false,
  });
  assert.equal(hallucinatedBlank.accepted, false);
});

test('stripLocalLlmSpecialTokens & cleanOfflineLlmSpeech strip LFM2.5 tool-call tokens, ChatML markers, and <think> tags', () => {
  const lfmToolLeak =
    '<|startoftext|><|tool_call_start|>[inspect_board(surface="easel")]<|tool_call_end|> The board is completely clear right now!<|im_end|>';
  assert.equal(
    stripLocalLlmSpecialTokens(lfmToolLeak),
    'The board is completely clear right now!',
  );
  assert.equal(
    cleanOfflineLlmSpeech(lfmToolLeak),
    'The board is completely clear right now!',
  );

  const unclosedToolLeak = 'Hi! <|tool_call_start|>[foo()]';
  assert.equal(stripLocalLlmSpecialTokens(unclosedToolLeak), 'Hi!');

  const withThink = '<think>I should look at the ball</think> I see the gray ball near the puddle!';
  assert.equal(cleanOfflineLlmSpeech(withThink), 'I see the gray ball near the puddle!');

  const unclosedThink = '<think>thinking forever with no closing tag';
  assert.equal(cleanOfflineLlmSpeech(unclosedThink), '');

  const bioParrot = "I'm Mi, a tiny character in a 3D sketch world. I see your heart on the easel!";
  assert.equal(cleanOfflineLlmSpeech(bioParrot), 'I see your heart on the easel!');
});

test('extractLocalLlmReplyText handles chat array, string, and object outputs safely', () => {
  const chatOutput = [
    {
      generated_text: [
        { role: 'system', content: 'sys' },
        { role: 'user', content: 'hi' },
        { role: 'assistant', content: '<|im_start|>assistant\nhello! the paper breeze feels nice.<|im_end|>' },
      ],
    },
  ];
  assert.equal(
    cleanOfflineLlmSpeech(extractLocalLlmReplyText(chatOutput)),
    'hello! the paper breeze feels nice.',
  );

  const stringOutput = [{ generated_text: 'Mi: looking at the easel!' }];
  assert.equal(cleanOfflineLlmSpeech(extractLocalLlmReplyText(stringOutput)), 'looking at the easel!');

  assert.equal(extractLocalLlmReplyText(null), '');
  assert.equal(extractLocalLlmReplyText([]), '');
});
