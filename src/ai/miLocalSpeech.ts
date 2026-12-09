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
    '...hehe. nice and bright today.',
    'oh, that feels good.',
    'i like it here with you.',
  ],
  joyful_giddy: [
    '!! whee—my shoes barely touched the paper!',
    'oh! oh! everything feels bouncy right now!',
    'hehehe, look! i’m practically floating!',
  ],
  tender: [
    '...stay right there. it’s warm.',
    '...mm. i’m really glad you came back.',
    'i don’t mind when you’re close anymore.',
  ],
  cozy: [
    '...soft quiet paper. nice and slow.',
    'warm like a folded blanket...',
    '...just breathing. feels peaceful.',
  ],
  curious: [
    '...hm? what’s that over there?',
    'wait... i didn’t notice that before.',
    'ooh... let me peek closer.',
  ],
  awe_struck: [
    '...whoa. look how neat that is.',
    'oh... you made that appear out of thin air.',
    '...i could watch that forever.',
  ],
  mischievous: [
    'heh... don’t look. i’m plotting something tiny.',
    'bet you didn’t think i’d do that.',
    'teehee... oops? maybe on purpose.',
  ],
  smug: [
    'heh. told you i knew how.',
    '...i’m pretty good at this, right?',
    'mm-hm. totally meant to do that.',
  ],
  shy: [
    'u-um... are you watching me?',
    '...ah. i’ll just stand over here a second.',
    'o-oh... h-hi.',
  ],
  bashful_flustered: [
    'w-wait—you’re super close!!',
    'u-uhm... d-don’t stare right at my face...',
    'eek... m-my cheeks feel hot.',
  ],
  lonely: [
    '...it got really quiet over here.',
    'are you still there? ...just checking.',
    '...the paper feels huge when you don’t talk.',
  ],
  wistful: [
    '...the sky edge goes on forever.',
    'i wonder what’s past the ink line...',
    '...just waiting on my side of the page.',
  ],
  sad: [
    '...oh. the little cloud came back.',
    '...sorry. i’m just a bit heavy today.',
    '...it’s okay. i’ll sit quietly.',
  ],
  pouty: [
    'hmph... you didn’t have to poke so fast.',
    '...hey. that was kinda rude.',
    'mph. i liked it the way i put it.',
  ],
  sulky: [
    '...hmph. not looking at you right now.',
    '...nope. still mad a tiny bit.',
    '...you keep messing with my stuff.',
  ],
  startled: [
    '!! wha—hey!',
    'eep!! you made me jump!',
    'oh!! warn me first!',
  ],
  restless: [
    'hm... gotta move around. too much bounce in my feet.',
    'tap tap... what should we mess with next?',
    'can’t sit still right now—wanna play?',
  ],
  sleepy_drowsy: [
    '...yawn. eyelids feel heavy.',
    '...five more minutes by the lamp...',
    '...zzz... soft paper...',
  ],
};

/**
 * Attitude-modulated action murmurs (takes both Mi's embodied action & live attitude stance).
 */
const ACTION_BASE_MURMURS: Partial<Record<EmbodiedActionId, readonly string[]>> = {
  interact_lamp: ['...warm light.', 'the lamp feels cozy.', 'a little brighter now.'],
  interact_tree: ['...wind chime.', 'listen to the breeze.', 'ting-ling...'],
  interact_puddle: ['tiny paper boat...', '...ripple.', 'splash...'],
  interact_sprout: ['...grow a little.', 'still green.', 'drip, drip...'],
  interact_books: ['...blank pages.', 'an old doodle.', 'flip...'],
  interact_sun: ['...quiet sky.', 'hi up there.'],
  interact_mailbox: ['...empty tin box.', 'checking the mail.'],
  sit_bench: ['...just resting a bit.', 'quiet bench.'],
  peer_horizon_edge: ['...nothing past the ink line.', 'so wide out there.'],
  approach_camera: ['...hi.', 'still here?', 'came a little closer.'],
  step_back_shy: ['u-um... too close.', '...ah, personal space!', 'w-wait a second...'],
  follow_floor_tap: ['...coming.', 'right here?', 'on my way!'],
  watch_user_drawing: ['...oooh.', 'what is that?', 'watcha making?'],
  spawn_favorite_toy: ['...brought this out.', 'wanna play?', 'look what i found!'],
  kick_ball: ['...boop.', 'roll roll.', 'heh—catch!'],
  toggle_beret: ['...there.', 'hat feels right.', 'crooked or straight?'],
  leave_quiet_note: ['...left a little note.', 'tucked it inside for you.'],
  emote_affection: ['...hehe.', 'that feels nice.', 'warm...'],
  emote_pout: ['...hey, stop poking.', 'hmph...', 'mph!'],
  idle_rest_nap: ['...zzz.', 'a little sleepy...'],
};

const ATTITUDE_ACTION_OVERRIDES: Partial<
  Record<MiAttitudeStance, Partial<Record<EmbodiedActionId, readonly string[]>>>
> = {
  avoidant: {
    step_back_shy: [
      'w-wait... t-too close!',
      'u-um... i’ll just peek from back here...',
      'eek... d-don’t zoom right into my nose!',
    ],
    approach_camera: ['u-um... h-hi... just a quick look.', '...ah, sorry.'],
    follow_floor_tap: ['o-okay... coming slowly...', 'u-um... right there?'],
    emote_affection: ['...ah! t-that’s actually kinda nice...', 'm-my face is warm...'],
  },
  seeking_closeness: {
    sit_bench: [
      '...sitting here watching your side of the page.',
      '...it’s quieter when you don’t visit.',
      '...sigh. feet dangling.',
    ],
    approach_camera: [
      '...hey. don’t forget i’m here.',
      '...i walked over to your side.',
      '...missed you a tiny bit.',
    ],
    leave_quiet_note: [
      '...left a small note in case you check later.',
      '...wrote something quiet for you.',
    ],
    peer_horizon_edge: ['...waiting for you to say something.', '...the edge looks lonely.'],
  },
  sulky: {
    emote_pout: [
      'hmph! ...i’m still pouting.',
      '...nope. turning my shoulder away.',
      'mph... you kept poking me.',
    ],
    step_back_shy: ['hmph... moving over here then.', '...don’t follow me.'],
    follow_floor_tap: ['...fine. only ’cause i wanted to walk anyway.', '...hmph.'],
  },
  playful: {
    kick_ball: ['heh—boop! your turn!', 'watch this curve shot! ...oops.'],
    interact_tree: ['ting-ling-ling!! haha, noisy tree!', 'bet i can shake it louder!'],
    spawn_favorite_toy: ['ooh! let’s mess with this!', 'brought a toy—no saying no!'],
    watch_user_drawing: ['ooh ooh! let me lean right in!', 'heh, is that me?'],
  },
  warm_attached: {
    approach_camera: [
      'hi!! wanted to be right near you.',
      '...coming closer. you don’t mind, right?',
      'hehe, right by your side.',
    ],
    emote_affection: [
      '...mm. my chest feels all light.',
      'you’re really gentle with me.',
      '...stay a while longer?',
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
        '...oh! okay... i feel way better now.',
        '...mm. i was waiting for that.',
        '...fine, you win. that’s really warm.',
      ]);
    }
  }

  switch (kind) {
    case 'head_pat':
      if (attitude === 'avoidant') {
        return pickRotating('pat_shy', [
          'u-um... s-slow like that is actually nice...',
          '...oh. my shoulders relaxed a tiny bit.',
        ]);
      }
      if (attitude === 'warm_attached') {
        return pickRotating('pat_warm', [
          '...mm. keep going.',
          'hehe... feels like sunlight.',
          '...i trust you.',
        ]);
      }
      return pickRotating('pat_gen', ['...that feels nice.', '...warm.', 'hehe...']);

    case 'cheek_rub':
      if (attitude === 'avoidant' || emotion === 'bashful_flustered') {
        return pickRotating('cheek_shy', [
          'w-wait—m-my cheeks!!',
          'u-uhm... you’re making me blush...',
        ]);
      }
      return pickRotating('cheek_gen', ['...squishy.', 'hehe, tickles a tiny bit.']);

    case 'body_hold':
      if (attitude === 'seeking_closeness') {
        return pickRotating('hold_lonely', [
          '...oh. thank you. i missed this.',
          '...don’t let go just yet.',
        ]);
      }
      return pickRotating('hold_gen', ['...warm.', '...safe and quiet.']);

    case 'hand_touch':
      if (attitude === 'avoidant') {
        return pickRotating('hand_shy', ['oh—! ...okay, tiny puff hand.', 'u-um... gentle.']);
      }
      if (attitude === 'playful') {
        return pickRotating('hand_play', ['high five! ...soft puff!', 'boop!']);
      }
      return pickRotating('hand_gen', ['...tiny hand.', 'hi!']);

    case 'head_tap':
      if (attitude === 'avoidant') {
        return pickRotating('tap_shy', ['eep! ...oh, it’s just you.', '!! w-whoa!']);
      }
      return null;

    case 'rapid_poke':
      return pickRotating('poke_sulk', [
        'hey!! stop poking so fast!',
        'hmph!! my head isn’t a drum!',
        'mph... okay, now i’m sulking.',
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
