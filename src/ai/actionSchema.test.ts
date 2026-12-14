import test from 'node:test';
import assert from 'node:assert/strict';
import { parseCompanionResponse, repairMalformedJson, sanitizeSpokenText } from './actionSchema';

test('parses valid multi-step choreographed action response', () => {
  const payload = JSON.stringify({
    mood: 'smug',
    steps: [
      { type: 'move_to', target: 'floor' },
      {
        type: 'draw',
        canvas: 'floor',
        operations: [
          { op: 'circle', x: 0.5, y: 0.5, r: 0.1, color: '#1e1e1e' },
          { op: 'text', x: 0.5, y: 0.85, value: 'mine', size: 0.08 },
        ],
      },
      { type: 'speak', text: "you didn't say only one.", emotion: 'smug' },
      { type: 'emote', emotion: 'smug', gesture: 'hop' },
    ],
    memoryUpdate: {
      addFact: 'user likes tic-tac-toe',
      diaryEntry: 'bent the rules slightly. worth it.',
    },
  });

  const result = parseCompanionResponse(payload);
  assert.equal(result.mood, 'smug');
  assert.equal(result.steps.length, 4);
  assert.equal(result.steps[0].type, 'move_to');
  assert.equal(result.steps[1].type, 'draw');
  assert.equal(result.memoryUpdate?.addFact, 'user likes tic-tac-toe');
});

test('sanitizes spawn_standee SVG and gracefully handles malformed JSON', () => {
  const hostileStandee = JSON.stringify({
    mood: 'happy',
    steps: [
      {
        type: 'spawn_standee',
        name: 'tiny frog',
        svg: '<svg viewBox="0 0 200 200"><script>evil()</script><circle cx="100" cy="110" r="40" fill="#7fa67a" stroke="#1e1e1e" stroke-width="5"/></svg>',
        accentColor: '#7fa67a',
      },
    ],
  });
  const parsed = parseCompanionResponse(hostileStandee);
  assert.equal(parsed.steps[0].type, 'spawn_standee');
  if (parsed.steps[0].type === 'spawn_standee') {
    assert.equal(parsed.steps[0].svg.includes('script'), false);
    assert.match(parsed.steps[0].svg, /<circle /);
  }

  const broken = parseCompanionResponse('not-valid-json{{{');
  assert.equal(broken.mood, 'confused');
  assert.equal(broken.steps[0].type, 'speak');
});

test('handles thinking tags, prose-wrapped JSON, and plain-text replies from local models', () => {
  const withThink = parseCompanionResponse(
    '<think>hmm let me wave</think>\nSure! ```json\n{"mood":"happy","steps":[{"type":"speak","text":"hi from ollite!"}]}\n```',
  );
  assert.equal(withThink.mood, 'happy');
  assert.equal(withThink.steps[0].type, 'speak');
  if (withThink.steps[0].type === 'speak') {
    assert.equal(withThink.steps[0].text, 'hi from ollite!');
  }

  const plainText = parseCompanionResponse('oh nice, let us draw a little frog!');
  assert.equal(plainText.mood, 'curious');
  assert.equal(plainText.steps[0].type, 'speak');
  if (plainText.steps[0].type === 'speak') {
    assert.equal(plainText.steps[0].text, 'oh nice, let us draw a little frog!');
  }
});

test('repairs OlliteRT Gemma-4-E2B-it malformed JSON: trailing commas, stray commas, double decimals, stray numeric quotes', () => {
  const olliteResponse1 = `{
  "mood": "smug",
  "steps": [
    { "type": "move_to", "target": "easel" },
    },
    {
      "type": "draw",
      "canvas": "easelasil",
      , "operations": [
        { "op": "circle", "x": 0.5, , "y": 0.5, "r": 0.0.1, "color": "#2a2311d" },
        { "op": "circle", "x": 0.23, , "y": 0.5, , "r":0.085", "color": "#2a233b5f"
      ]
    },
    { "type": "speak", "text": "oh, a heart. so bold.", "emotion": "smug", },
    { "type": "emote", "emotion": "smug", "gesture": "tilt"head", },
  ],
  "memory": { "add": "user drew a heart", "Entry": "bold heart on easel.", },
}
}`;

  const result = parseCompanionResponse(olliteResponse1);
  assert.equal(result.mood, 'smug');
  assert.equal(result.steps.length, 4);

  assert.deepEqual(result.steps[0], {
    type: 'move_to',
    target: 'easel',
    x: undefined,
    z: undefined,
  });

  assert.equal(result.steps[1].type, 'draw');
  if (result.steps[1].type === 'draw') {
    assert.equal(result.steps[1].canvas, 'easel');
    assert.equal(result.steps[1].operations.length, 2);
    assert.equal(result.steps[1].operations[0].op, 'circle');
    if (result.steps[1].operations[0].op === 'circle') {
      assert.equal(result.steps[1].operations[0].color, '#2a2311');
    }
    if (result.steps[1].operations[1].op === 'circle') {
      assert.equal(result.steps[1].operations[1].r, 0.085);
      assert.equal(result.steps[1].operations[1].color, '#2a233b');
    }
  }

  assert.deepEqual(result.steps[2], {
    type: 'speak',
    text: 'oh, a heart. so bold.',
    emotion: 'smug',
  });

  assert.deepEqual(result.steps[3], {
    type: 'emote',
    emotion: 'smug',
    gesture: 'tilt',
  });

  assert.equal(result.memoryUpdate?.addFact, 'user drew a heart');
  assert.equal(result.memoryUpdate?.diaryEntry, 'bold heart on easel.');
});

test('repairs OlliteRT mismatched } closing operations array (both 2-brace and 1-brace variants)', () => {
  const twoBraceVariant = `{
  "mood": "curious",
  "steps": [
    {
      "type": "draw",
      "canvas": "easel",
      "operations": [
        { "op": "line", "x": 0.2, "y": 0.3, "x2": 0.7, "y2": 0.6, "color": "#2a231d" }
      }
    },
    { "type": "speak", "text": "quiet moments are good.", "emotion": "curious" }
  ],
  "memoryUpdate": { "Fact": "likes quiet", "Entry": "" }
}`;

  const r1 = parseCompanionResponse(twoBraceVariant);
  assert.equal(r1.mood, 'curious');
  assert.equal(r1.steps.length, 2);
  assert.equal(r1.steps[0].type, 'draw');
  assert.equal(r1.steps[1].type, 'speak');
  if (r1.steps[1].type === 'speak') {
    assert.equal(r1.steps[1].text, 'quiet moments are good.');
  }
  assert.equal(r1.memoryUpdate?.addFact, 'likes quiet');

  const oneBraceVariant = `{
  "mood": "happy",
  "steps": [
    {
      "type": "draw",
      "canvas": "floor",
      "operations": [
        { "op": "circle", "x": 0.4, "y": 0.4, "r": 0.1 }
      },
    { "type": "speak", "text": "fixed that square bracket.", "emotion": "happy" }
  ]
}`;

  const r2 = parseCompanionResponse(oneBraceVariant);
  assert.equal(r2.mood, 'happy');
  assert.equal(r2.steps.length, 2);
  assert.equal(r2.steps[0].type, 'draw');
  assert.equal(r2.steps[1].type, 'speak');
  if (r2.steps[1].type === 'speak') {
    assert.equal(r2.steps[1].text, 'fixed that square bracket.');
  }
});

test('recovers truncated local-model JSON without throwing', () => {
  const truncated = `{
  "mood": "focused",
  "steps": [
    { "type": "move_to", "target": "floor" },
    { "type": "speak", "text": "wait—don't move.", "emotion": "focused" },
    { "type": "draw", "canvas": "floor", "operations": [
      { "op": "circle", "x": 0.5, "y": 0.5, "r": 0.08 },
      { "op": "line", "x": 0.2, "y": `;

  const repaired = repairMalformedJson(truncated);
  assert.doesNotThrow(() => JSON.parse(repaired));

  const parsed = parseCompanionResponse(truncated);
  assert.equal(parsed.mood, 'focused');
  assert.equal(parsed.steps[0].type, 'move_to');
  assert.equal(parsed.steps[1].type, 'speak');
  if (parsed.steps[1].type === 'speak') {
    assert.equal(parsed.steps[1].text, "wait—don't move.");
  }
  assert.equal(parsed.steps[2].type, 'draw');
});

test('parses all 8 new diverse AI action types with proper normalization and clamping', () => {
  const payload = JSON.stringify({
    mood: 'curious',
    steps: [
      { type: 'look_at', target: 'scan_floor', ms: 1200 },
      { type: 'interact_landmark', landmark: 'puddle' },
      { type: 'spawn_prop', propKind: 'music_box' },
      { type: 'spawn_prop', propKind: 'sticky_note', noteText: 'hello friend!' },
      { type: 'set_atmosphere', timeOfDay: 'dusk', weather: 'rain' },
      { type: 'change_appearance', wearHat: true, hairColor: 'midnight', outfitTheme: 'plum' },
      { type: 'write_mailbox_note', note: 'i learned what a boat is!' },
      { type: 'stamp_template', canvas: 'floor', template: 'grid' },
      { type: 'move_prop', propId: 'prop_ball', x: 12, z: -2.5 },
      { type: 'speak', text: 'look what i did!', emotion: 'happy' },
    ],
  });

  const result = parseCompanionResponse(payload);
  assert.equal(result.mood, 'curious');
  assert.equal(result.steps.length, 10);

  assert.deepEqual(result.steps[0], { type: 'look_at', target: 'scan_floor', ms: 1200 });
  assert.deepEqual(result.steps[1], { type: 'interact_landmark', landmark: 'puddle' });
  assert.deepEqual(result.steps[2], { type: 'spawn_prop', propKind: 'music_box' });
  assert.deepEqual(result.steps[3], {
    type: 'spawn_prop',
    propKind: 'sticky_note',
    noteText: 'hello friend!',
  });
  assert.deepEqual(result.steps[4], {
    type: 'set_atmosphere',
    timeOfDay: 'twilight',
    weather: 'drizzle',
  });
  assert.deepEqual(result.steps[5], {
    type: 'change_appearance',
    wearHat: true,
    hairColor: 'midnight',
    outfitTheme: 'plum',
  });
  assert.deepEqual(result.steps[6], {
    type: 'write_mailbox_note',
    note: 'i learned what a boat is!',
  });
  assert.deepEqual(result.steps[7], {
    type: 'stamp_template',
    canvas: 'floor',
    template: 'grid',
  });
  assert.deepEqual(result.steps[8], {
    type: 'move_prop',
    propId: 'prop_ball',
    x: 8,
    z: -2.5,
  });
});

test('normalizes friendly step aliases and landmark/prop synonyms', () => {
  const payload = JSON.stringify({
    mood: 'happy',
    steps: [
      { type: 'use_landmark', target: 'wind chime' },
      { type: 'spawn_toy', kind: 'bubbles' },
      { type: 'gaze', target: 'sun', ms: 100 },
      { type: 'atmosphere', timeOfDay: 'mist', weather: 'paper' },
      { type: 'toggle_hat', wearHat: false },
      { type: 'leave_note', text: 'tiny letter' },
      { type: 'stamp', canvas: 'easel', template: 'tic-tac-toe' },
      { type: 'push_prop', propId: 'prop_ball', x: 1.5, z: 2.0 },
    ],
  });

  const result = parseCompanionResponse(payload);
  assert.equal(result.steps.length, 8);
  assert.deepEqual(result.steps[0], { type: 'interact_landmark', landmark: 'tree' });
  assert.deepEqual(result.steps[1], { type: 'spawn_prop', propKind: 'bubble_wand' });
  assert.deepEqual(result.steps[2], { type: 'look_at', target: 'sun', ms: 300 });
  assert.deepEqual(result.steps[3], {
    type: 'set_atmosphere',
    timeOfDay: 'morning',
    weather: 'petals',
  });
  assert.deepEqual(result.steps[4], { type: 'change_appearance', wearHat: false });
  assert.deepEqual(result.steps[5], { type: 'write_mailbox_note', note: 'tiny letter' });
  assert.deepEqual(result.steps[6], {
    type: 'stamp_template',
    canvas: 'easel',
    template: 'grid',
  });
  assert.deepEqual(result.steps[7], {
    type: 'move_prop',
    propId: 'prop_ball',
    x: 1.5,
    z: 2.0,
  });
});

test('sanitizeSpokenText scrubs internal debug markers (gen=1, original #1, replacement #2, prop_ids)', () => {
  const cleaned = sanitizeSpokenText('here i am by the ball! original #1 ball (gen=1) prop_ball_1');
  assert.equal(cleaned.includes('gen='), false);
  assert.equal(cleaned.includes('original #1'), false);
  assert.equal(cleaned.includes('prop_ball_1'), false);

  const cleanedReplacement = sanitizeSpokenText('replacement #2 ball (gen=2) near prop_easel');
  assert.equal(cleanedReplacement.includes('replacement #2'), false);
  assert.equal(cleanedReplacement.includes('gen=2'), false);
  assert.equal(cleanedReplacement.includes('prop_easel'), false);
});
