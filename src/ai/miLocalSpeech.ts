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
 * Rich, quiet storybook murmurs spanning all 30 distinct emotions.
 * Every emotion carries its own unmistakable voice, pacing, and emotional attitude.
 */
export const EMOTION_MURMURS: Record<MiEmotionId, readonly string[]> = {
  happy: [
    '...nice and bright.',
    '...that feels good.',
    '...still here.',
    '...soft smile sitting on my cheeks.',
    '...the whole page feels lighter.',
    '...glad i stayed right here.',
    '...warm little hum inside my coat.',
    '...easy day, nice air.',
  ],
  joyful_giddy: [
    '...light on my feet.',
    '...everything feels bright.',
    '...feels good.',
    '...might actually spin once.',
    '...little spark in my boots.',
    '...too happy to stand still.',
    '...cheeks feel all fizzy.',
    '...best kind of tiny hop.',
  ],
  tender: [
    '...stay right there. warm.',
    '...glad you came back.',
    '...quiet when you are close.',
    '...keeping this feeling tucked in my collar.',
    '...softest corner of the whole day.',
    '...gentle hands, gentle quiet.',
    '...my shoulders dropped right down.',
    '...always feels safer next to you.',
  ],
  cozy: [
    '...soft quiet paper.',
    '...warm and slow.',
    '...just breathing.',
    '...like folded flannel on a quiet table.',
    '...no rush to go anywhere.',
    '...nice calm stillness right here.',
    '...everything resting in its spot.',
    '...little pocket of warm quiet.',
  ],
  curious: [
    '...hm.',
    '...did not notice that before.',
    '...looking closely.',
    '...wait, let me tilt my head.',
    '...something tiny caught my eye.',
    '...wonder what happens if i tap it.',
    '...that angle looks different.',
    '...quiet little mystery over there.',
  ],
  awe_struck: [
    '...oh.',
    '...you put that there.',
    '...still watching.',
    '...my eyes went wide all by themselves.',
    '...that looks so clean against the sky.',
    '...barely even want to blink.',
    '...didn’t think it could look like that.',
    '...quiet little wonder right in front of me.',
  ],
  mischievous: [
    '...don’t look.',
    '...maybe on purpose.',
    '...heh.',
    '...tiny secret behind my back.',
    '...nothing to see here, nope.',
    '...thinking about doing that again.',
    '...just testing how quick you notice.',
    '...innocent blinking. totally innocent.',
  ],
  smug: [
    '...told you.',
    '...meant to do that.',
    '...heh.',
    '...called it two seconds ago.',
    '...my plan worked without a wrinkle.',
    '...tiny victory puff.',
    '...smooth as pencil ink.',
    '...pretty clever, honestly.',
  ],
  shy: [
    '...are you watching.',
    '...standing over here a second.',
    '...oh. hi.',
    '...tucking my chin in my collar.',
    '...my boots look very interesting right now.',
    '...did i say that out loud.',
    '...just peeking from the side.',
    '...kind of bashful all of a sudden.',
  ],
  bashful_flustered: [
    '...a little close.',
    '...don’t stare right at me.',
    '...cheeks feel warm.',
    '...why did my face just heat up.',
    '...h-hey, look at the clouds a second.',
    '...forgetting what i was about to say.',
    '...ears feel pink right now.',
    '...too much eye contact, mercy.',
  ],
  lonely: [
    '...got quiet over here.',
    '...still there?',
    '...the paper feels wide.',
    '...nobody stepping on the grass right now.',
    '...just me and my shadow again.',
    '...listening for a footstep.',
    '...wishing you’d lean in.',
    '...the silence stretched out a bit long.',
  ],
  wistful: [
    '...the edge goes on.',
    '...past the ink line.',
    '...waiting on my side.',
    '...funny how small everything looks from here.',
    '...thinking about an hour ago.',
    '...soft blue feeling along the horizon.',
    '...wonder what stays after the page turns.',
    '...gentle ache, not even a bad one.',
  ],
  sad: [
    '...the little cloud came back.',
    '...just a bit heavy today.',
    '...sitting quietly.',
    '...everything feels muted for a minute.',
    '...didn’t feel like walking far.',
    '...heart sitting low in my chest.',
    '...soft droop in my bangs.',
    '...just need a calm second.',
  ],
  pouty: [
    '...hmph. too fast.',
    '...hey.',
    '...liked it where i put it.',
    '...cheeks puffed. officially.',
    '...not giving you a free smile yet.',
    '...that was mildly rude.',
    '...crossing my arms in spirit.',
    '...still grumbling softly.',
  ],
  sulky: [
    '...hmph. not looking.',
    '...still mad a bit.',
    '...leave my stuff alone.',
    '...facing the far side on purpose.',
    '...my grudge has good posture.',
    '...pretending i didn’t hear that.',
    '...waiting for nicer manners.',
    '...definitely still huffy.',
  ],
  startled: [
    '...hey.',
    '...made me jump.',
    '...warn me first.',
    '...heart did a tiny squeak.',
    '...nearly dropped my thoughts.',
    '...too sudden, too sudden.',
    '...blinked three times just now.',
    '...oh! right behind me.',
  ],
  restless: [
    '...gotta walk around.',
    '...what next.',
    '...can’t sit still.',
    '...boots want to wander somewhere new.',
    '...too much fidget in my hands.',
    '...maybe the far side has something.',
    '...tapping my toes on the page.',
    '...need to check everything again.',
  ],
  sleepy_drowsy: [
    '...yawn. heavy eyelids.',
    '...five more minutes.',
    '...zzz.',
    '...thoughts drifting like lint.',
    '...slow blink... slow blink.',
    '...almost ready to curl up.',
    '...head nodding a tiny bit.',
    '...quiet lullaby in the air.',
  ],
  proud: [
    '...heh. did you see that.',
    '...puffed up a tiny bit, honestly.',
    '...clean work on my part.',
    '...putting that one on the shelf.',
    '...chin up. earned it.',
    '...even my bow feels tall right now.',
  ],
  affectionate: [
    '...stay near me a little longer.',
    '...heart feels warm as a teacup.',
    '...i really like having you right here.',
    '...leaning closer without even thinking.',
    '...my favorite person in this whole page.',
    '...softest feeling when you look back.',
  ],
  relieved: [
    '...whew. shoulders dropped right back down.',
    '...okay. everything feels settled again.',
    '...glad that passed.',
    '...quiet exhale into the breeze.',
    '...feels much lighter now.',
    '...good. we are okay.',
  ],
  playful_cheeky: [
    '...blep. caught you looking.',
    '...too slow to catch that smirk.',
    '...keeping one trick up my cloak.',
    '...bet you thought i was behaving.',
    '...tiny tongue poke. purely scientific.',
    '...not sorry, not even a little.',
  ],
  giggling: [
    '...hehe. stop, that was funny.',
    '...eyes crinkled up all by themselves.',
    '...can’t keep a straight face now.',
    '...little laugh escaped before i caught it.',
    '...okay, that genuinely got me.',
    '...bright little giggle in my throat.',
  ],
  nostalgic: [
    '...reminds me of earlier when the light slanted just like this.',
    '...holding onto a soft old moment.',
    '...funny how tiny memories stay warm.',
    '...felt like we stood right here before.',
    '...pages turning slowly in my head.',
    '...gentle echo from a quiet hour ago.',
  ],
  melancholy: [
    '...the paper feels awfully pale today.',
    '...shadow stretching a little further than usual.',
    '...heavy quiet behind my eyes.',
    '...just standing small for a minute.',
    '...wish the hush wasn’t quite so deep.',
    '...tucking my hands inside my cloak.',
  ],
  skeptical: [
    '...hm. narrowing my eyes at that.',
    '...are you totally sure about that.',
    '...something feels slightly suspicious.',
    '...tilting my head and squinting.',
    '...hmm. i’ll believe it when i see it.',
    '...watching closely. very closely.',
  ],
  tsundere: [
    '...h-hmph. i wasn’t waiting for you or anything.',
    '...not looking at you. definitely not blushing either.',
    '...fine, you can stay. only because the bench is big.',
    '...don’t read too much into me staying close.',
    '...still mildly grumpy. mostly.',
    '...turning sideways so you don’t get smug.',
  ],
  vulnerable_teary: [
    '...oh. why did my eyes get shiny.',
    '...that was unexpectedly gentle.',
    '...blinking fast so nothing spills.',
    '...you always catch me off guard when you’re kind.',
    '...heart feels a little too full right now.',
    '...quietly grateful you stayed.',
  ],
  serene: [
    '...everything still and clear.',
    '...soft breath in, soft breath out.',
    '...just listening to the paper grass settle.',
    '...unhurried, steady, calm.',
    '...light resting quietly across the page.',
    '...nothing pulling at my sleeves right now.',
  ],
  starry_eyed: [
    '...oh! look how bright that is.',
    '...little stars behind my eyes right now.',
    '...i want to stare at that all day.',
    '...didn’t know anything could sparkle like that.',
    '...holding my breath so it stays.',
    '...pure tiny magic on plain paper.',
  ],
};

/**
 * Attitude-modulated action murmurs (takes both Mi's embodied action & live attitude stance).
 */
const ACTION_BASE_MURMURS: Partial<Record<EmbodiedActionId, readonly string[]>> = {
  interact_lamp: ['...warm light.', '...soft lamp glow.', '...a little brighter.', '...steady golden pool.'],
  interact_tree: ['...wind chime.', '...soft breeze.', '...ting-ling.', '...leaves hushed overhead.'],
  interact_puddle: ['...tiny paper boat.', '...ripple.', '...quiet water.', '...rings spreading out.'],
  interact_sprout: ['...still green.', '...tiny sprout.', '...growing slowly.', '...brave little leaf.'],
  interact_books: ['...blank pages.', '...an old doodle.', '...soft paper.', '...creased corner inside.'],
  interact_sun: ['...quiet sky.', '...warm light.', '...hand-drawn sun bobbing.'],
  interact_mailbox: ['...empty tin box.', '...quiet mailbox.', '...little latch clicked.'],
  sit_bench: ['...resting a bit.', '...quiet bench.', '...boots swinging gently.'],
  peer_horizon_edge: ['...white paper edge.', '...so wide out there.', '...fades right into mist.'],
  approach_camera: ['...hi.', '...still here.', '...a little closer.', '...walked right up.'],
  step_back_shy: ['...a little close.', '...too close.', '...wait a second.', '...half a step back.'],
  follow_floor_tap: ['...coming.', '...right here.', '...on my way.', '...boots pattering over.'],
  watch_user_drawing: ['...oooh.', '...what is that.', '...watching quietly.', '...liking that line.'],
  spawn_favorite_toy: ['...brought this out.', '...found this.', '...missed playing with this.'],
  kick_ball: ['...boop.', '...the ball rolled.', '...there it goes.'],
  toggle_beret: ['...there.', '...hat feels right.', '...straightened the brim.'],
  leave_quiet_note: ['...left a little note.', '...tucked it inside.', '...folded it neatly.'],
  emote_affection: ['...hehe.', '...warm.', '...feels nice.', '...leaned right in.'],
  emote_pout: ['...hmph.', '...hey.', '...mph.', '...puff.'],
  idle_rest_nap: ['...zzz.', '...a little sleepy.', '...resting my eyes.'],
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
  '...my boots are stubbornly glued right here.',
  'not moving until my cheeks un-puff.',
  '...hmph. you can walk over here yourself.',
  'no thanks. liking this exact square of paper.',
  '...still crossing my arms at that spot.',
  'maybe in a minute. still mildly grumpy.',
];

export const WISTFUL_LONELY_NOTES: readonly string[] = [
  'it got quiet, so i sat on the bench looking toward your side.',
  'i waited by the ink edge. come pat my head when you’re free?',
  'the paper feels too big when nobody draws with me.',
  'left this here so you know i was thinking about you.',
  'counted the clouds twice and saved the softest one for you.',
  'even the little breeze sounded like it was waiting too.',
  'wrote your name in the air with my finger just in case.',
  'i stayed near the warm light so you could find me easily.',
  'whenever you come back, i still have stories saved up.',
  'folded a tiny corner of the silence to hold your place.',
];

export const QUIET_MAILBOX_NOTES: readonly string[] = [
  'the paper feels calm today.',
  'found a shiny pebble near the edge.',
  'thanks for staying with me.',
  'drew a tiny star in my head.',
  'it gets quieter when dusk arrives.',
  'hope your side of the glass is cozy too.',
  'saved a warm patch of light by the bench.',
  'the little chime played two nice notes earlier.',
  'my coat felt extra soft in the breeze today.',
  'nothing urgent, just wanted to leave a quiet hi.',
  'folded a paper corner so i’d remember this afternoon.',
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
  _emotion: MiEmotionId,
  _attitude: MiAttitudeStance,
  meltedFromLonelyOrSulky = false,
): string | null {
  if (meltedFromLonelyOrSulky) {
    if (kind === 'body_hold' || kind === 'head_pat' || kind === 'cheek_rub') {
      return pickRotating('melt_warm', [
        '...warm.',
        '...nice.',
        '...stay.',
      ]);
    }
  }

  switch (kind) {
    case 'head_pat':
    case 'cheek_rub':
    case 'body_hold':
      return pickRotating('caress_warm', [
        '...warm.',
        '...nice.',
        '...mm.',
        '...stay.',
      ]);

    case 'hand_touch':
      return pickRotating('hand_gen', ['...tiny hand.', '...hi.']);

    case 'head_tap':
      return pickRotating('poke_tap', [
        '...hey.',
        "...don't poke.",
        '...what?',
        '...ow.',
        '...stop that.',
      ]);

    case 'rapid_poke':
      return pickRotating('poke_sulk', [
        "...don't poke.",
        '...stop that.',
        '...hey.',
        '...ow.',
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
