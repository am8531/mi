import test from 'node:test';
import assert from 'node:assert/strict';
import {
  formatCapturesToJsonl,
  miDistillationStore,
} from './miDistillationStore';
import { YUMI_STATIC_SYSTEM_PROMPT } from './cognitiveJsonSchema';

test('formatCapturesToJsonl exports strict mi_yumi_dataset_v2.jsonl format sorted oldest-first', () => {
  const jsonl = formatCapturesToJsonl([
    {
      createdAt: 2000,
      messages: [
        { role: 'system', content: YUMI_STATIC_SYSTEM_PROMPT },
        { role: 'user', content: '[Right now: near easel | mood cozy]\nwhat are you doing?' },
        { role: 'assistant', content: '{"th":"","m":"cozy","a":"none","t":null,"mem":null,"r":"looking at the paper."}' },
      ],
    },
    {
      createdAt: 1000,
      messages: [
        { role: 'system', content: YUMI_STATIC_SYSTEM_PROMPT },
        { role: 'user', content: '[Right now: near bench | mood curious]\nhi mi' },
        { role: 'assistant', content: '{"th":"","m":"curious","a":"none","t":null,"mem":null,"r":"...oh. hi."}' },
      ],
    },
  ]);

  const lines = jsonl.split('\n');
  assert.equal(lines.length, 2);

  const first = JSON.parse(lines[0]) as { messages: Array<{ role: string; content: string }> };
  const second = JSON.parse(lines[1]) as { messages: Array<{ role: string; content: string }> };

  assert.equal(first.messages[0].role, 'system');
  assert.equal(first.messages[0].content, YUMI_STATIC_SYSTEM_PROMPT);
  assert.match(first.messages[1].content, /hi mi$/);
  assert.match(first.messages[2].content, /\.\.\.oh\. hi\./);

  assert.match(second.messages[1].content, /what are you doing\?$/);
});

test('miDistillationStore handles starred_only vs auto_cloud capture modes cleanly', async () => {
  await miDistillationStore.clearCaptures();
  miDistillationStore.setMode('starred_only');

  const id1 = miDistillationStore.recordCompletedTurn({
    sourceModel: 'gemini-2.5-flash',
    isCloudApi: true,
    messages: [
      { role: 'system', content: YUMI_STATIC_SYSTEM_PROMPT },
      { role: 'user', content: '[Right now: near bench | mood neutral]\nhi' },
      { role: 'assistant', content: '{"th":"","m":"neutral","a":"none","t":null,"mem":null,"r":"hey."}' },
    ],
  });

  // In starred_only mode, nothing is saved until the user taps ☆ -> ★
  assert.equal(miDistillationStore.getSnapshot().savedCount, 0);

  const starred = await miDistillationStore.toggleStarCapture(id1);
  assert.equal(starred, true);
  assert.equal(miDistillationStore.getSnapshot().savedCount, 1);
  assert.equal(miDistillationStore.getSnapshot().starredCount, 1);

  // Unstarring in starred_only removes it again
  const unstarred = await miDistillationStore.toggleStarCapture(id1);
  assert.equal(unstarred, false);
  assert.equal(miDistillationStore.getSnapshot().savedCount, 0);

  // In auto_cloud mode, Cloud API turns auto-save immediately
  miDistillationStore.setMode('auto_cloud');
  miDistillationStore.recordCompletedTurn({
    sourceModel: 'gemini-2.5-flash',
    isCloudApi: true,
    messages: [
      { role: 'system', content: YUMI_STATIC_SYSTEM_PROMPT },
      { role: 'user', content: '[Right now: near tree | mood cozy]\nquiet here' },
      { role: 'assistant', content: '{"th":"","m":"cozy","a":"none","t":null,"mem":null,"r":"yeah. i like it."}' },
    ],
  });
  assert.equal(miDistillationStore.getSnapshot().savedCount, 1);
  assert.equal(miDistillationStore.getSnapshot().starredCount, 0);

  await miDistillationStore.clearCaptures();
  miDistillationStore.setMode('starred_only');
});
