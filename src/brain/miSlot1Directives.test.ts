import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  parseSlot1Directives,
  stripSlot1DirectiveTags,
  SLOT1_INTENTS,
  SLOT1_PROMPT_ACTIONS,
  SLOT1_ACTION_EXECUTION_PARITY,
} from './miSlot1Directives';
import { LITERT_MI_SYSTEM_PROMPT } from './miLiteRtLlmBridge';

describe('miSlot1Directives structured parser & tag stripper', () => {
  it('parses [expr:...] and [intent:...] and strips all brackets from displayed reply', () => {
    const parsed = parseSlot1Directives(
      '[expr:shy_avert] [intent:hug_user] ...come here for a second.',
    );
    assert.equal(parsed.hadDirectives, true);
    assert.equal(parsed.expr, 'shy_avert');
    assert.equal(parsed.intent, 'hug_user');
    assert.equal(parsed.cleanReply, '...come here for a second.');
    assert.ok(!parsed.cleanReply.includes('['));
    assert.ok(!parsed.cleanReply.includes(']'));
  });

  it('normalizes friendly expression aliases and supports every documented Slot 1 intent', () => {
    for (const intent of SLOT1_INTENTS) {
      const p = parseSlot1Directives(`[expr:playful_wink] [intent:${intent}] okay.`);
      assert.equal(p.expr, 'teasing_wink');
      assert.equal(p.intent, intent);
      assert.equal(p.cleanReply, 'okay.');
    }
  });

  it('guarantees 1-to-1 execution parity for every ACTION advertised in LITERT_MI_SYSTEM_PROMPT', () => {
    const autoLifeSrc = fs.readFileSync(
      path.resolve(process.cwd(), 'src/brain/miAutonomousLife.ts'),
      'utf8',
    );
    for (const action of SLOT1_PROMPT_ACTIONS) {
      assert.ok(
        LITERT_MI_SYSTEM_PROMPT.includes(action),
        `Prompt must advertise action "${action}"`,
      );
      const parity = SLOT1_ACTION_EXECUTION_PARITY[action];
      assert.ok(parity && parity.handler.length > 0, `Missing parity entry for ${action}`);
      if (action !== 'none') {
        assert.match(
          autoLifeSrc,
          new RegExp(`case\\s+'${action}':`),
          `miAutonomousLife.executeSlot1DirectiveIntent must handle case '${action}':`,
        );
      }
    }
  });

  it('leaves untagged replies untouched and handles malformed/unknown tags safely', () => {
    const plain = parseSlot1Directives('the lantern looks warm tonight.');
    assert.equal(plain.hadDirectives, false);
    assert.equal(plain.expr, null);
    assert.equal(plain.intent, 'none');
    assert.equal(plain.cleanReply, 'the lantern looks warm tonight.');

    const unknown = parseSlot1Directives('[expr:not_a_real_face] [intent:fly_to_mars] hmm.');
    assert.equal(unknown.hadDirectives, true);
    assert.equal(unknown.expr, null);
    assert.equal(unknown.intent, 'none');
    assert.equal(unknown.cleanReply, 'hmm.');
    assert.equal(stripSlot1DirectiveTags('[expr:cozy_warm] hi!'), 'hi!');
  });

  it('normalizes carousel aliases (look_at_carousel, spin_carousel, play_carousel) to visit_carousel', () => {
    for (const alias of ['look_at_carousel', 'spin_carousel', 'play_carousel', 'carousel_music']) {
      const parsed = parseSlot1Directives(`[intent:${alias}] winding it up.`);
      assert.equal(parsed.intent, 'visit_carousel', `expected ${alias} -> visit_carousel`);
    }
  });
});
