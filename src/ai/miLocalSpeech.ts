import type { TouchGestureKind } from '../types';
import type { EmbodiedActionId } from '../brain/miNeuralBrain';
import type { MiAttitudeStance, MiEmotionId } from '../brain/miEmotions';

const cursorMap = new Map<string, number>();

function pickRotating(key: string, lines: readonly string[]): string {
  if (lines.length === 0) return '...';
  const cur = cursorMap.get(key) ?? Math.floor(Math.random() * lines.length);
  cursorMap.set(key, (cur + 1) % lines.length);
  return lines[cur % lines.length];
}

/**
 * Rich, quiet storybook murmurs spanning all 18 distinct emotions.
 * Every emotion carries its own unmistakable voice, pacing, and emotional attitude.
 */
export const EMOTION_MURMURS: Record<MiEmotionId, readonly string[]> = {
  happy: [
    '...nice and bright.',
    '...that feels good.',
    '...still here.',
  ],
  joyful_giddy: [
    '...light on my feet.',
    '...everything feels bright.',
    '...feels good.',
  ],
  tender: [
    '...stay right there. warm.',
    '...glad you came back.',
    '...quiet when you are close.',
  ],
  cozy: [
    '...soft quiet paper.',
    '...warm and slow.',
    '...just breathing.',
  ],
  curious: [
    '...hm.',
    '...did not notice that before.',
    '...looking closely.',
  ],
  awe_struck: [
    '...oh.',
    '...you put that there.',
    '...still watching.',
  ],
  mischievous: [
    '...don’t look.',
    '...maybe on purpose.',
    '...heh.',
  ],
  smug: [
    '...told you.',
    '...meant to do that.',
    '...heh.',
  ],
  shy: [
    '...are you watching.',
    '...standing over here a second.',
    '...oh. hi.',
  ],
  bashful_flustered: [
    '...a little close.',
    '...don’t stare right at me.',
    '...cheeks feel warm.',
  ],
  lonely: [
    '...got quiet over here.',
    '...still there?',
    '...the paper feels wide.',
  ],
  wistful: [
    '...the edge goes on.',
    '...past the ink line.',
    '...waiting on my side.',
  ],
  sad: [
    '...the little cloud came back.',
    '...just a bit heavy today.',
    '...sitting quietly.',
  ],
  pouty: [
    '...hmph. too fast.',
    '...hey.',
    '...liked it where i put it.',
  ],
  sulky: [
    '...hmph. not looking.',
    '...still mad a bit.',
    '...leave my stuff alone.',
  ],
  startled: [
    '...hey.',
    '...made me jump.',
    '...warn me first.',
  ],
  restless: [
    '...gotta walk around.',
    '...what next.',
    '...can’t sit still.',
  ],
  sleepy_drowsy: [
    '...yawn. heavy eyelids.',
    '...five more minutes.',
    '...zzz.',
  ],
};

/**
 * Attitude-modulated action murmurs (takes both Mi's embodied action & live attitude stance).
 */
const ACTION_BASE_MURMURS: Partial<Record<EmbodiedActionId, readonly string[]>> = {
  interact_lamp: ['...warm light.', '...soft lamp glow.', '...a little brighter.'],
  interact_tree: ['...wind chime.', '...soft breeze.', '...ting-ling.'],
  interact_puddle: ['...tiny paper boat.', '...ripple.', '...quiet water.'],
  interact_sprout: ['...still green.', '...tiny sprout.', '...growing slowly.'],
  interact_books: ['...blank pages.', '...an old doodle.', '...soft paper.'],
  interact_sun: ['...quiet sky.', '...warm light.'],
  interact_mailbox: ['...empty tin box.', '...quiet mailbox.'],
  sit_bench: ['...resting a bit.', '...quiet bench.'],
  peer_horizon_edge: ['...white paper edge.', '...so wide out there.'],
  approach_camera: ['...hi.', '...still here.', '...a little closer.'],
  step_back_shy: ['...a little close.', '...too close.', '...wait a second.'],
  follow_floor_tap: ['...coming.', '...right here.', '...on my way.'],
  watch_user_drawing: ['...oooh.', '...what is that.', '...watching quietly.'],
  spawn_favorite_toy: ['...brought this out.', '...found this.'],
  kick_ball: ['...boop.', '...the ball rolled.'],
  toggle_beret: ['...there.', '...hat feels right.'],
  leave_quiet_note: ['...left a little note.', '...tucked it inside.'],
  emote_affection: ['...hehe.', '...warm.', '...feels nice.'],
  emote_pout: ['...hmph.', '...hey.', '...mph.'],
  idle_rest_nap: ['...zzz.', '...a little sleepy.'],
};

const ATTITUDE_ACTION_OVERRIDES: Partial<
  Record<MiAttitudeStance, Partial<Record<EmbodiedActionId, readonly string[]>>>
> = {
  avoidant: {
    step_back_shy: [
      '...too close.',
      '...peeking from back here.',
      '...a little space.',
    ],
    approach_camera: ['...just a quick look.', '...hi.'],
    follow_floor_tap: ['...coming slowly.', '...right there.'],
    emote_affection: ['...kinda nice.', '...face feels warm.'],
  },
  seeking_closeness: {
    sit_bench: [
      '...watching your side.',
      '...quiet here.',
      '...feet dangling.',
    ],
    approach_camera: [
      '...still here.',
      '...walked over to you.',
      '...missed you a bit.',
    ],
    leave_quiet_note: [
      '...left a small note.',
      '...wrote something quiet.',
    ],
    peer_horizon_edge: ['...quiet edge.', '...waiting a little.'],
  },
  sulky: {
    emote_pout: [
      '...still pouting.',
      '...nope.',
      '...hmph.',
    ],
    step_back_shy: ['...moving over here.', '...hmph.'],
    follow_floor_tap: ['...fine.', '...hmph.'],
  },
  playful: {
    kick_ball: ['...boop.', '...roll roll.'],
    interact_tree: ['...ting-ling.', '...breezy tree.'],
    spawn_favorite_toy: ['...brought a toy.', '...found this.'],
    watch_user_drawing: ['...leaning in.', '...oooh.'],
  },
  warm_attached: {
    approach_camera: [
      '...hi.',
      '...came closer.',
      '...right by you.',
    ],
    emote_affection: [
      '...warm.',
      '...gentle.',
      '...stay a while.',
    ],
  },
};

export const SULKY_FLOOR_TAP_REFUSALS: readonly string[] = [
  '...hmph. not walking over there right now.',
  'nope. still pouting a tiny bit.',
  '...you poked me too fast earlier. ask nicer.',
  'mph... maybe after a gentle pat.',
];

export const WISTFUL_LONELY_NOTES: readonly string[] = [
  'it got quiet, so i sat on the bench looking toward your side.',
  'i waited by the ink edge. come pat my head when you’re free?',
  'the paper feels too big when nobody draws with me.',
  'left this here so you know i was thinking about you.',
];

export const QUIET_MAILBOX_NOTES: readonly string[] = [
  'the paper feels calm today.',
  'found a shiny pebble near the edge.',
  'thanks for staying with me.',
  'drew a tiny star in my head.',
  'it gets quieter when dusk arrives.',
];

/**
 * Picks an attitude- and emotion-aware murmur for an embodied neural action.
 */
export function pickAttitudeActionMurmur(
  action: EmbodiedActionId,
  emotion: MiEmotionId,
  attitude: MiAttitudeStance,
  chance = 0.3,
): string | null {
  if (Math.random() > chance) return null;
  const attBank = ATTITUDE_ACTION_OVERRIDES[attitude]?.[action];
  if (attBank && attBank.length > 0) {
    return pickRotating(`att_${attitude}_${action}`, attBank);
  }
  const baseBank = ACTION_BASE_MURMURS[action];
  if (baseBank && baseBank.length > 0 && Math.random() < 0.65) {
    return pickRotating(`act_${action}`, baseBank);
  }
  return pickRotating(`emo_${emotion}`, EMOTION_MURMURS[emotion]);
}

/**
 * Picks an immediate local reaction line for tactile body-zone touches based on Mi's live attitude!
 */
export function pickTouchReactionLine(
  kind: TouchGestureKind,
  emotion: MiEmotionId,
  attitude: MiAttitudeStance,
  meltedFromLonelyOrSulky = false,
): string | null {
  if (meltedFromLonelyOrSulky) {
    if (kind === 'body_hold' || kind === 'head_pat') {
      return pickRotating('melt_warm', [
        '...oh. okay. better now.',
        '...mm. was waiting for that.',
        '...fine. that’s warm.',
      ]);
    }
  }

  switch (kind) {
    case 'head_pat':
      if (attitude === 'avoidant') {
        return pickRotating('pat_shy', [
          '...slow like that is nice.',
          '...shoulders relaxed a bit.',
        ]);
      }
      if (attitude === 'warm_attached') {
        return pickRotating('pat_warm', [
          '...mm. keep going.',
          '...warm like sunlight.',
          '...still here.',
        ]);
      }
      return pickRotating('pat_gen', ['...that feels nice.', '...warm.', '...mm.']);

    case 'cheek_rub':
      if (attitude === 'avoidant' || emotion === 'bashful_flustered') {
        return pickRotating('cheek_shy', [
          '...wait. my cheeks.',
          '...a little close.',
        ]);
      }
      return pickRotating('cheek_gen', ['...squishy.', '...tickles a bit.']);

    case 'body_hold':
      if (attitude === 'seeking_closeness') {
        return pickRotating('hold_lonely', [
          '...oh. missed this.',
          '...don’t let go yet.',
        ]);
      }
      return pickRotating('hold_gen', ['...warm.', '...safe and quiet.']);

    case 'hand_touch':
      if (attitude === 'avoidant') {
        return pickRotating('hand_shy', ['...gentle.', '...okay.']);
      }
      if (attitude === 'playful') {
        return pickRotating('hand_play', ['...soft puff.', '...boop.']);
      }
      return pickRotating('hand_gen', ['...tiny hand.', '...hi.']);

    case 'head_tap':
      if (attitude === 'avoidant') {
        return pickRotating('tap_shy', ['...oh. just you.', '...hey.']);
      }
      return null;

    case 'rapid_poke':
      return pickRotating('poke_sulk', [
        '...hey. stop poking so fast.',
        '...hmph. not a drum.',
        '...okay, now i’m sulking.',
      ]);

    default:
      return null;
  }
}

export function pickSulkyFloorTapRefusal(): string {
  return pickRotating('sulk_refuse', SULKY_FLOOR_TAP_REFUSALS);
}

export function pickMailboxNote(attitude: MiAttitudeStance): string {
  if (attitude === 'seeking_closeness') {
    return pickRotating('note_wistful', WISTFUL_LONELY_NOTES);
  }
  return pickRotating('note_quiet', QUIET_MAILBOX_NOTES);
}
