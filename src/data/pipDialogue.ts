import type {
  CompanionGesture,
  CompanionMood,
  GardenWeather,
  PropKind,
  TimeOfDay,
} from '../types';

export interface PipReaction {
  text: string;
  mood: CompanionMood;
  gesture?: CompanionGesture;
  hearts?: boolean;
  durationMs?: number;
}

/**
 * Shuffle-deck selector so Mi cycles through every line in a pool before repeating
 * and never repeats the exact same line back-to-back across reshuffles.
 */
export class DialogueDeck {
  private queues = new Map<string, number[]>();
  private lastPicked = new Map<string, number>();

  public pick<T>(bucket: string, items: readonly T[], rng: () => number = Math.random): T {
    if (items.length <= 1) return items[0];
    let queue = this.queues.get(bucket);
    if (!queue || queue.length === 0) {
      queue = items.map((_, i) => i);
      for (let i = queue.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = queue[i];
        queue[i] = queue[j];
        queue[j] = tmp;
      }
      const prev = this.lastPicked.get(bucket);
      if (prev !== undefined && queue[queue.length - 1] === prev && queue.length > 1) {
        const swapIdx = queue.length - 2;
        const tmp = queue[queue.length - 1];
        queue[queue.length - 1] = queue[swapIdx];
        queue[swapIdx] = tmp;
      }
      this.queues.set(bucket, queue);
    }
    const idx = queue.pop()!;
    this.lastPicked.set(bucket, idx);
    return items[idx];
  }
}

export const defaultDialogueDeck = new DialogueDeck();

// ---------------------------------------------------------------------------
// 1. Tapping / Poking Mi (sparse, quiet lowercase Yumi lines — zero '!')
// ---------------------------------------------------------------------------

const PET_FIRST_TAP: readonly PipReaction[] = [
  { text: '...oh. a poke.', mood: 'curious', gesture: 'tilt' },
  { text: '...hm. what is it.', mood: 'curious', gesture: 'tilt' },
  { text: '...my little cloud moved.', mood: 'sad', gesture: 'none' },
  { text: '...hi. just counting stones.', mood: 'neutral', gesture: 'tilt' },
  { text: '...soft. that feels nice.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...something landed on my head.', mood: 'curious', gesture: 'tilt' },
  { text: '...oh. still here.', mood: 'neutral', gesture: 'tilt' },
  { text: '...my collar tickles.', mood: 'happy', gesture: 'none', hearts: true },
  { text: '...is that how you say hello.', mood: 'curious', gesture: 'tilt' },
  { text: '...hi. what are we looking at.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...yes. listening.', mood: 'neutral', gesture: 'none' },
  { text: '...my hands floated up.', mood: 'surprised', gesture: 'tilt' },
  { text: '...warm. didn’t expect that.', mood: 'happy', gesture: 'none', hearts: true },
  { text: '...just checking if i’m paper.', mood: 'curious', gesture: 'tilt' },
  { text: '...small tap. heard it clearly.', mood: 'curious', gesture: 'tilt' },
  { text: '...oh. caught me daydreaming.', mood: 'surprised', gesture: 'tilt' },
  { text: '...my hair bobbed a little.', mood: 'neutral', gesture: 'tilt' },
  { text: '...gentle knock on a quiet head.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...blinked twice. hi.', mood: 'neutral', gesture: 'none' },
  { text: '...tiny ripple through my cloak.', mood: 'curious', gesture: 'tilt' },
  { text: '...didn’t even smudge my ink.', mood: 'happy', gesture: 'none' },
  { text: '...checking in on me.', mood: 'happy', gesture: 'tilt', hearts: true },
];

const PET_STREAK_2_3: readonly PipReaction[] = [
  { text: '...again. is this a game.', mood: 'curious', gesture: 'tilt' },
  { text: '...am i supposed to tap back.', mood: 'confused', gesture: 'tilt' },
  { text: '...mm. okay, i like pats.', mood: 'happy', gesture: 'none', hearts: true },
  { text: '...boop. quiet sound.', mood: 'curious', gesture: 'tilt' },
  { text: '...hey. my bangs moved.', mood: 'annoyed', gesture: 'shrug' },
  { text: '...the raincloud drifted off.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...that’s a lot of hellos.', mood: 'confused', gesture: 'tilt' },
  { text: '...less quiet when you do that.', mood: 'happy', gesture: 'none', hearts: true },
  { text: '...still right here.', mood: 'curious', gesture: 'tilt' },
  { text: '...one, two. counting them.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...don’t stop yet. that was warm.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...my cloak puffed out a little.', mood: 'surprised', gesture: 'tilt' },
  { text: '...steady little rhythm.', mood: 'happy', gesture: 'none', hearts: true },
  { text: '...my boots almost hopped.', mood: 'curious', gesture: 'tilt' },
  { text: '...two more and i might grin.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...soft tapping feels familiar.', mood: 'neutral', gesture: 'none' },
  { text: '...are you keeping a secret beat.', mood: 'curious', gesture: 'tilt' },
  { text: '...still not tired of saying hi.', mood: 'happy', gesture: 'tilt', hearts: true },
];

const PET_STREAK_4_5: readonly PipReaction[] = [
  { text: '...that’s a lot of pats.', mood: 'surprised', gesture: 'tilt' },
  { text: '...never told me the rules.', mood: 'annoyed', gesture: 'shrug' },
  { text: '...still warm.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...my little cloud gave up.', mood: 'confused', gesture: 'tilt' },
  { text: '...you’re gentle at this.', mood: 'curious', gesture: 'none' },
  { text: '...one more, then show me something.', mood: 'happy', gesture: 'none', hearts: true },
  { text: '...hey. dizzy now.', mood: 'annoyed', gesture: 'shrug' },
  { text: '...my hands are wiggling.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...didn’t know pokes felt nice.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...less empty when you stay close.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...okay, you really mean hello.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...soft cloud mood creeping in.', mood: 'sleepy', gesture: 'none' },
  { text: '...my cheeks got warmer on the fourth.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...you’re stubborn with those pats.', mood: 'curious', gesture: 'tilt' },
  { text: '...alright, pausing right under your hand.', mood: 'happy', gesture: 'none', hearts: true },
  { text: '...quietly losing track of time.', mood: 'sleepy', gesture: 'tilt' },
];

const PET_STREAK_6_PLUS: readonly PipReaction[] = [
  { text: '...you like staying right here.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...okay. lots of pats means friend.', mood: 'happy', gesture: 'none', hearts: true },
  { text: '...no more raincloud up there.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...six, seven. lost count.', mood: 'confused', gesture: 'shrug' },
  { text: '...a little spin.', mood: 'happy', gesture: 'spin', hearts: true },
  { text: '...glad you found this place.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...we can sit together in a bit.', mood: 'happy', gesture: 'none', hearts: true },
  { text: '...thank you. still here.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...my bangs are completely ruffled now.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...highest pat score of the afternoon.', mood: 'smug', gesture: 'tilt' },
  { text: '...almost purring if i knew how.', mood: 'happy', gesture: 'none', hearts: true },
  { text: '...the whole page feels friendlier.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...stay as long as you want.', mood: 'happy', gesture: 'none', hearts: true },
  { text: '...gentle company is my favorite.', mood: 'happy', gesture: 'tilt', hearts: true },
];

const PET_CONTEXT_HAT: readonly PipReaction[] = [
  { text: '...careful. hat almost slipped.', mood: 'surprised', gesture: 'tilt' },
  { text: '...tapping twice takes it off.', mood: 'curious', gesture: 'tilt' },
  { text: '...keeps the raincloud off my head.', mood: 'happy', gesture: 'none' },
];

const PET_CONTEXT_DRIZZLE: readonly PipReaction[] = [
  { text: '...the ink rain is quiet.', mood: 'curious', gesture: 'tilt' },
  { text: '...a little gloomy out. stay near.', mood: 'sad', gesture: 'none' },
  { text: '...rain sounds nicer with you here.', mood: 'happy', gesture: 'tilt', hearts: true },
];

const PET_CONTEXT_TWILIGHT: readonly PipReaction[] = [
  { text: '...getting dark. don’t go yet.', mood: 'sad', gesture: 'tilt' },
  { text: '...the sky turned sleepy blue.', mood: 'sleepy', gesture: 'none' },
  { text: '...dark is nicer with you here.', mood: 'happy', gesture: 'tilt', hearts: true },
];

const PET_CONTEXT_SITTING: readonly PipReaction[] = [
  { text: '...a bench, a tree, a boat. and us.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...my feet don’t reach the paper.', mood: 'happy', gesture: 'none', hearts: true },
  { text: '...sitting together is quiet.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...good view from the bench.', mood: 'happy', gesture: 'tilt', hearts: true },
];

export function getPetReaction(
  ctx: {
    streak: number;
    wearHat: boolean;
    timeOfDay: TimeOfDay;
    weather: GardenWeather;
    isSitting: boolean;
  },
  deck: DialogueDeck = defaultDialogueDeck,
  rng: () => number = Math.random,
): PipReaction {
  if (ctx.streak >= 6) {
    return deck.pick('pet_s6', PET_STREAK_6_PLUS, rng);
  }
  if (ctx.streak >= 4) {
    return deck.pick('pet_s4', PET_STREAK_4_5, rng);
  }
  if (ctx.isSitting && rng() < 0.55) {
    return deck.pick('pet_sit', PET_CONTEXT_SITTING, rng);
  }
  if (ctx.streak >= 2) {
    return deck.pick('pet_s2', PET_STREAK_2_3, rng);
  }
  if (ctx.weather === 'drizzle' && rng() < 0.35) {
    return deck.pick('pet_rain', PET_CONTEXT_DRIZZLE, rng);
  }
  if (ctx.timeOfDay === 'twilight' && rng() < 0.35) {
    return deck.pick('pet_dusk', PET_CONTEXT_TWILIGHT, rng);
  }
  if (ctx.wearHat && rng() < 0.3) {
    return deck.pick('pet_hat', PET_CONTEXT_HAT, rng);
  }
  return deck.pick('pet_s1', PET_FIRST_TAP, rng);
}

// ---------------------------------------------------------------------------
// 2. Clicking Empty White Paper Floor
// ---------------------------------------------------------------------------

const GROUND_POKE_LINES: readonly PipReaction[] = [
  { text: '...just blank paper.', mood: 'curious', gesture: 'tilt' },
  { text: '...made a small ink circle.', mood: 'happy', gesture: 'tilt' },
  { text: '...nothing there yet.', mood: 'curious', gesture: 'tilt' },
  { text: '...still blank white paper.', mood: 'neutral', gesture: 'tilt' },
  { text: '...open space to draw.', mood: 'happy', gesture: 'none' },
  { text: '...nothing moved over there.', mood: 'confused', gesture: 'tilt' },
  { text: '...staying right here for a bit.', mood: 'neutral', gesture: 'none' },
  { text: '...just paper underneath.', mood: 'curious', gesture: 'tilt' },
  { text: '...the bench is right behind me.', mood: 'happy', gesture: 'none' },
  { text: '...the ring faded fast.', mood: 'curious', gesture: 'tilt' },
  { text: '...blank paper feels wide.', mood: 'sad', gesture: 'none' },
  { text: '...checked twice. still empty.', mood: 'curious', gesture: 'tilt' },
  { text: '...just smooth paper.', mood: 'neutral', gesture: 'tilt' },
  { text: '...white all the way to the edge.', mood: 'neutral', gesture: 'tilt' },
  { text: '...flat and quiet under my boots.', mood: 'neutral', gesture: 'none' },
  { text: '...maybe a doodle belongs there.', mood: 'curious', gesture: 'tilt' },
  { text: '...a tiny tap echoed across the floor.', mood: 'curious', gesture: 'tilt' },
  { text: '...saving that spot for later.', mood: 'happy', gesture: 'none' },
  { text: '...not even a stray pencil dot.', mood: 'curious', gesture: 'tilt' },
  { text: '...you point, i look.', mood: 'neutral', gesture: 'tilt' },
  { text: '...empty corner, warm light.', mood: 'happy', gesture: 'none' },
  { text: '...soft dustless sketchbook ground.', mood: 'neutral', gesture: 'tilt' },
];

export function getGroundPokeReaction(
  count: number,
  deck: DialogueDeck = defaultDialogueDeck,
): PipReaction {
  if (count >= 5) {
    return deck.pick('ground_many', [
      { text: '...another ring on the floor.', mood: 'curious', gesture: 'tilt' },
      { text: '...nothing is under there.', mood: 'confused', gesture: 'shrug' },
      { text: '...quiet little ripples.', mood: 'happy', gesture: 'tilt' },
      { text: '...still just blank paper.', mood: 'curious', gesture: 'none' },
    ]);
  }
  return deck.pick('ground_poke', GROUND_POKE_LINES);
}

// ---------------------------------------------------------------------------
// 3. Landmark & World Atmosphere Reactions (all 25 keys preserved!)
// ---------------------------------------------------------------------------

export type LandmarkEventKey =
  | 'tree'
  | 'wind_chime'
  | 'birdbath'
  | 'butterflies'
  | 'watering_1'
  | 'watering_2'
  | 'watering_3'
  | 'lantern_on'
  | 'lantern_off'
  | 'bench'
  | 'mailbox_open'
  | 'mailbox_close'
  | 'mailbox_new_letter'
  | 'fairy_jar'
  | 'toadstool'
  | 'hat_on'
  | 'hat_off'
  | 'time_morning'
  | 'time_golden'
  | 'time_twilight'
  | 'weather_breeze'
  | 'weather_petals'
  | 'weather_drizzle'
  | 'wardrobe_hair'
  | 'wardrobe_outfit';

const LANDMARK_POOLS: Record<LandmarkEventKey, readonly PipReaction[]> = {
  tree: [
    { text: '...wobbly ink sun.', mood: 'curious', gesture: 'tilt' },
    { text: '...feels like paper up there.', mood: 'confused', gesture: 'tilt' },
    { text: '...it wiggled.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...stays up there by itself.', mood: 'sad', gesture: 'none' },
    { text: '...soft shade beneath the branches.', mood: 'happy', gesture: 'none' },
    { text: '...quiet tree standing guard.', mood: 'neutral', gesture: 'tilt' },
  ],
  wind_chime: [
    { text: '...soft clinking in the tree.', mood: 'curious', gesture: 'tilt' },
    { text: '...sounds like tiny bells.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...the little tubes moved.', mood: 'curious', gesture: 'none' },
    { text: '...a single silver note drifted down.', mood: 'happy', gesture: 'tilt' },
  ],
  birdbath: [
    { text: '...the paper boat rocked.', mood: 'curious', gesture: 'tilt' },
    { text: '...never gets soggy.', mood: 'confused', gesture: 'tilt' },
    { text: '...tiny ink rings.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...calm little circle of water.', mood: 'neutral', gesture: 'tilt' },
  ],
  butterflies: [
    { text: '...drifting.', mood: 'curious', gesture: 'tilt' },
    { text: '...wonder where they go.', mood: 'sad', gesture: 'none' },
    { text: '...quiet and floaty.', mood: 'happy', gesture: 'tilt' },
    { text: '...tiny paper wings catching air.', mood: 'curious', gesture: 'tilt' },
  ],
  watering_1: [
    { text: '...tiny green sprout.', mood: 'curious', gesture: 'tilt' },
    { text: '...water helps it.', mood: 'happy', gesture: 'none' },
    { text: '...drank up every drop.', mood: 'happy', gesture: 'tilt' },
  ],
  watering_2: [
    { text: '...it got taller.', mood: 'surprised', gesture: 'tilt' },
    { text: '...another leaf.', mood: 'curious', gesture: 'tilt', hearts: true },
    { text: '...reaching gently upward.', mood: 'happy', gesture: 'none' },
  ],
  watering_3: [
    { text: '...a small pink bud.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...color out of the pot.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...softest little bloom.', mood: 'happy', gesture: 'tilt', hearts: true },
  ],
  lantern_on: [
    { text: '...warm light.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...soft yellow glow.', mood: 'curious', gesture: 'none' },
    { text: '...keeps the shadow company.', mood: 'happy', gesture: 'tilt' },
  ],
  lantern_off: [
    { text: '...light went off.', mood: 'sleepy', gesture: 'tilt' },
    { text: '...back to quiet gray.', mood: 'neutral', gesture: 'none' },
    { text: '...just a resting wick now.', mood: 'neutral', gesture: 'tilt' },
  ],
  bench: [
    { text: '...heading to the bench.', mood: 'happy', gesture: 'none' },
    { text: '...my favorite spot.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...sitting for a bit.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...folded paper on the seat.', mood: 'curious', gesture: 'none' },
    { text: '...makes the big paper feel smaller.', mood: 'sad', gesture: 'none' },
    { text: '...plenty of room right beside me.', mood: 'happy', gesture: 'tilt' },
    { text: '...quiet wood slats under my coat.', mood: 'neutral', gesture: 'none' },
  ],
  mailbox_open: [
    { text: '...the tin box opened.', mood: 'curious', gesture: 'tilt' },
    { text: '...creak. checking inside.', mood: 'happy', gesture: 'none' },
    { text: '...quiet letters in here.', mood: 'confused', gesture: 'tilt' },
    { text: '...smells a little like ink and rain.', mood: 'curious', gesture: 'tilt' },
  ],
  mailbox_close: [
    { text: '...tucked safely inside.', mood: 'neutral', gesture: 'none' },
    { text: '...all shut.', mood: 'happy', gesture: 'tilt' },
    { text: '...soft tin click.', mood: 'neutral', gesture: 'none' },
  ],
  mailbox_new_letter: [
    { text: '...a note for me. keeping it.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...the little flag popped up.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...thank you.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...holding the envelope carefully.', mood: 'happy', gesture: 'none', hearts: true },
  ],
  fairy_jar: [
    { text: '...stacked notebooks.', mood: 'curious', gesture: 'tilt' },
    { text: '...still learning the words inside.', mood: 'happy', gesture: 'none' },
    { text: '...little ribbon bookmark.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...pages humming softly.', mood: 'curious', gesture: 'tilt' },
  ],
  toadstool: [
    { text: '...stacked gray blocks.', mood: 'happy', gesture: 'tilt' },
    { text: '...careful with the stack.', mood: 'curious', gesture: 'tilt' },
    { text: '...smooth gray stone.', mood: 'neutral', gesture: 'none' },
    { text: '...very good at sitting still.', mood: 'curious', gesture: 'tilt' },
    { text: '...almost taller than my knees.', mood: 'happy', gesture: 'tilt' },
  ],
  hat_on: [
    { text: '...hat on.', mood: 'curious', gesture: 'tilt' },
    { text: '...tilted right.', mood: 'confused', gesture: 'tilt' },
    { text: '...bangs feel cozy.', mood: 'happy', gesture: 'none' },
    { text: '...feels proper again.', mood: 'happy', gesture: 'tilt' },
  ],
  hat_off: [
    { text: '...lighter without it.', mood: 'happy', gesture: 'tilt' },
    { text: '...hat off.', mood: 'happy', gesture: 'none' },
    { text: '...tucked away.', mood: 'confused', gesture: 'tilt' },
    { text: '...breeze hits my forehead directly.', mood: 'curious', gesture: 'tilt' },
  ],
  time_morning: [
    { text: '...misty gray.', mood: 'curious', gesture: 'tilt' },
    { text: '...quiet and pale.', mood: 'neutral', gesture: 'none' },
    { text: '...soft mist.', mood: 'sad', gesture: 'tilt' },
    { text: '...fresh page opening up.', mood: 'happy', gesture: 'tilt' },
  ],
  time_golden: [
    { text: '...bright white paper again.', mood: 'happy', gesture: 'tilt' },
    { text: '...clean ink lines.', mood: 'curious', gesture: 'none' },
    { text: '...white sky, white floor.', mood: 'happy', gesture: 'tilt' },
    { text: '...warm afternoon quiet.', mood: 'happy', gesture: 'tilt' },
  ],
  time_twilight: [
    { text: '...night-blue paper.', mood: 'curious', gesture: 'tilt' },
    { text: '...dusk is quiet.', mood: 'sad', gesture: 'none' },
    { text: '...matches my cloak.', mood: 'happy', gesture: 'tilt' },
    { text: '...cool shadows stretching long.', mood: 'neutral', gesture: 'tilt' },
  ],
  weather_breeze: [
    { text: '...soft breeze.', mood: 'curious', gesture: 'none' },
    { text: '...nice and calm.', mood: 'neutral', gesture: 'tilt' },
    { text: '...cool air brushing my collar.', mood: 'happy', gesture: 'tilt' },
  ],
  weather_petals: [
    { text: '...little paper bits drifting.', mood: 'curious', gesture: 'tilt' },
    { text: '...tiny torn corners.', mood: 'confused', gesture: 'tilt' },
    { text: '...soft confetti from nowhere.', mood: 'happy', gesture: 'tilt' },
  ],
  weather_drizzle: [
    { text: '...thin black rain lines.', mood: 'curious', gesture: 'tilt' },
    { text: '...raining on the whole page.', mood: 'sad', gesture: 'none' },
    { text: '...the paper boat doesn’t mind.', mood: 'curious', gesture: 'tilt' },
    { text: '...tiny sketched drops falling slow.', mood: 'neutral', gesture: 'tilt' },
  ],
  wardrobe_hair: [
    { text: '...new hair ink.', mood: 'curious', gesture: 'tilt' },
    { text: '...different shade.', mood: 'happy', gesture: 'none' },
    { text: '...looks nice in the mirror.', mood: 'happy', gesture: 'tilt' },
  ],
  wardrobe_outfit: [
    { text: '...new cloak color.', mood: 'happy', gesture: 'tilt' },
    { text: '...feels just as soft.', mood: 'happy', gesture: 'none' },
    { text: '...fresh stitch of paint.', mood: 'happy', gesture: 'tilt' },
  ],
};

export function getLandmarkReaction(
  key: LandmarkEventKey,
  deck: DialogueDeck = defaultDialogueDeck,
): PipReaction {
  return deck.pick(`lm_${key}`, LANDMARK_POOLS[key]);
}

// ---------------------------------------------------------------------------
// 4. Prop Interactions (sparse, calm lowercase Yumi lines — zero '!')
// ---------------------------------------------------------------------------

const PROP_REACTIONS: Record<string, readonly PipReaction[]> = {
  music_box_on: [
    { text: '...still spinning.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...don’t stop it.', mood: 'happy', gesture: 'none', hearts: true },
    { text: '...a little sad, a little warm.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...color came back.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...quiet tune.', mood: 'happy', gesture: 'none', hearts: true },
    { text: '...soft notes floating everywhere.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...let it turn a bit longer.', mood: 'happy', gesture: 'none' },
  ],
  music_box_off: [
    { text: '...back to gray.', mood: 'sad', gesture: 'tilt' },
    { text: '...it stopped.', mood: 'sad', gesture: 'none' },
    { text: '...all quiet again.', mood: 'neutral', gesture: 'tilt' },
    { text: '...the last note faded out.', mood: 'sad', gesture: 'none' },
  ],
  dice_1: [
    { text: '...a one. doesn’t count.', mood: 'annoyed', gesture: 'shrug' },
    { text: '...just one dot.', mood: 'annoyed', gesture: 'tilt' },
    { text: '...hmm. one.', mood: 'annoyed', gesture: 'none' },
    { text: '...the smallest possible roll.', mood: 'annoyed', gesture: 'shrug' },
  ],
  dice_6: [
    { text: '...six. all the dots.', mood: 'smug', gesture: 'tilt' },
    { text: '...a six. nice.', mood: 'smug', gesture: 'none' },
    { text: '...six dots. counted them.', mood: 'smug', gesture: 'tilt' },
    { text: '...clean lucky roll.', mood: 'smug', gesture: 'tilt' },
  ],
  dice_mid: [
    { text: '...a {n}.', mood: 'curious', gesture: 'tilt' },
    { text: '...landed on {n}.', mood: 'curious', gesture: 'tilt' },
    { text: '...clatter. {n}.', mood: 'happy', gesture: 'none' },
    { text: '...stopped right on {n}.', mood: 'curious', gesture: 'tilt' },
  ],
  ball: [
    { text: "...it's the ball.", mood: 'happy', gesture: 'tilt' },
    { text: '...it rolled.', mood: 'curious', gesture: 'none' },
    { text: '...one gray ball.', mood: 'happy', gesture: 'tilt' },
    { text: '...over there now.', mood: 'curious', gesture: 'tilt' },
    { text: '...doesn’t bounce much.', mood: 'confused', gesture: 'none' },
    { text: '...nice round roll across the floor.', mood: 'happy', gesture: 'tilt' },
    { text: '...almost went past my boots.', mood: 'curious', gesture: 'none' },
  ],
  paper_plane: [
    { text: '...folded paper gliding.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...did a slow loop.', mood: 'curious', gesture: 'tilt' },
    { text: '...drifted right past.', mood: 'surprised', gesture: 'none' },
    { text: '...sharp little nose cone.', mood: 'curious', gesture: 'tilt' },
  ],
  teacup: [
    { text: '...warm cup.', mood: 'curious', gesture: 'tilt', hearts: true },
    { text: '...little steam curling up.', mood: 'happy', gesture: 'tilt' },
    { text: '...one small sip.', mood: 'happy', gesture: 'none' },
    { text: '...holds quiet warmth in both hands.', mood: 'happy', gesture: 'tilt' },
  ],
  sticky_note: [
    { text: '...says "{note}".', mood: 'happy', gesture: 'tilt' },
    { text: '..."{note}".', mood: 'curious', gesture: 'none' },
    { text: '...remembering "{note}".', mood: 'happy', gesture: 'tilt' },
    { text: '...tucked "{note}" in my memory.', mood: 'happy', gesture: 'none' },
  ],
  pinwheel: [
    { text: '...still spinning.', mood: 'curious', gesture: 'tilt' },
    { text: '...ink turns blurry.', mood: 'happy', gesture: 'none' },
    { text: '...slowing down.', mood: 'neutral', gesture: 'tilt' },
    { text: '...catches even a tiny breath.', mood: 'curious', gesture: 'tilt' },
  ],
  bell: [
    { text: '...coming.', mood: 'happy', gesture: 'tilt' },
    { text: '...heard the bell.', mood: 'curious', gesture: 'tilt' },
    { text: '...right here.', mood: 'happy', gesture: 'tilt' },
    { text: '...tiny brass ring echoed.', mood: 'curious', gesture: 'none' },
  ],
  telescope_day: [
    { text: '...everything looks closer.', mood: 'curious', gesture: 'tilt' },
    { text: '...can see the ink sun.', mood: 'happy', gesture: 'tilt' },
    { text: '...white paper stretches far.', mood: 'curious', gesture: 'none' },
  ],
  telescope_night: [
    { text: '...tiny bright dots up there.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...quiet night sky.', mood: 'happy', gesture: 'none' },
    { text: '...one faint star blinked back.', mood: 'happy', gesture: 'tilt' },
  ],
  bubble_wand: [
    { text: '...clear floating orbs.', mood: 'surprised', gesture: 'tilt' },
    { text: '...popped.', mood: 'sad', gesture: 'tilt' },
    { text: '...they never stay long.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...shimmered for a quiet beat.', mood: 'happy', gesture: 'none' },
  ],
  ukulele: [
    { text: '...soft strings.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...gentle sound.', mood: 'curious', gesture: 'none' },
    { text: '...one more quiet note.', mood: 'happy', gesture: 'tilt' },
    { text: '...warm wooden hum.', mood: 'happy', gesture: 'tilt' },
  ],
  camera: [
    { text: '...flash.', mood: 'surprised', gesture: 'tilt' },
    { text: '...tiny click.', mood: 'confused', gesture: 'tilt' },
    { text: '...saved a frame.', mood: 'curious', gesture: 'none' },
    { text: '...did i blink in that one.', mood: 'curious', gesture: 'tilt' },
  ],
  standee: [
    { text: '...a {name}.', mood: 'curious', gesture: 'tilt' },
    { text: '...hi, {name}.', mood: 'happy', gesture: 'none' },
    { text: '...me, you, and {name}.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...{name} keeps good quiet company.', mood: 'happy', gesture: 'tilt' },
  ],
};

export function getPropReaction(
  ctx: {
    kind: PropKind;
    name: string;
    active?: boolean;
    diceValue?: number;
    noteText?: string;
    timeOfDay: TimeOfDay;
  },
  deck: DialogueDeck = defaultDialogueDeck,
): PipReaction {
  if (ctx.kind === 'music_box') {
    return deck.pick(
      ctx.active ? 'prop_mb_on' : 'prop_mb_off',
      ctx.active ? PROP_REACTIONS.music_box_on : PROP_REACTIONS.music_box_off,
    );
  }
  if (ctx.kind === 'dice') {
    const val = ctx.diceValue ?? 3;
    if (val === 1) return deck.pick('prop_d1', PROP_REACTIONS.dice_1);
    if (val === 6) return deck.pick('prop_d6', PROP_REACTIONS.dice_6);
    const picked = deck.pick('prop_dm', PROP_REACTIONS.dice_mid);
    return { ...picked, text: picked.text.replaceAll('{n}', String(val)) };
  }
  if (ctx.kind === 'sticky_note') {
    const picked = deck.pick('prop_note', PROP_REACTIONS.sticky_note);
    return { ...picked, text: picked.text.replaceAll('{note}', ctx.noteText || 'note') };
  }
  if (ctx.kind === 'telescope') {
    const isNight = ctx.timeOfDay === 'twilight';
    return deck.pick(
      isNight ? 'prop_tel_n' : 'prop_tel_d',
      isNight ? PROP_REACTIONS.telescope_night : PROP_REACTIONS.telescope_day,
    );
  }
  if (ctx.kind === 'standee') {
    const picked = deck.pick('prop_standee', PROP_REACTIONS.standee);
    return { ...picked, text: picked.text.replaceAll('{name}', ctx.name.toLowerCase()) };
  }
  const pool = PROP_REACTIONS[ctx.kind] ?? PROP_REACTIONS.standee;
  const picked = deck.pick(`prop_${ctx.kind}`, pool);
  return { ...picked, text: picked.text.replaceAll('{name}', ctx.name.toLowerCase()) };
}

export function getSpawnPropReaction(
  propName: string,
  deck: DialogueDeck = defaultDialogueDeck,
): PipReaction {
  const lower = propName.toLowerCase();
  const picked = deck.pick('spawn_prop', [
    { text: '...a {name}.', mood: 'curious' as CompanionMood, gesture: 'tilt' as CompanionGesture },
    { text: '...you brought a {name}.', mood: 'happy' as CompanionMood, gesture: 'tilt' as CompanionGesture, hearts: true },
    { text: '...the {name} is here now.', mood: 'happy' as CompanionMood, gesture: 'tilt' as CompanionGesture },
    { text: '...a {name} on the paper.', mood: 'curious' as CompanionMood, gesture: 'tilt' as CompanionGesture },
  ]);
  return { ...picked, text: picked.text.replace('{name}', lower) };
}

export function getMovePropReaction(
  propName: string,
  deck: DialogueDeck = defaultDialogueDeck,
): PipReaction {
  const lower = propName.toLowerCase();
  const picked = deck.pick('move_prop', [
    { text: '...the {name} moved.', mood: 'curious' as CompanionMood, gesture: 'tilt' as CompanionGesture },
    { text: '...{name} is over there now.', mood: 'happy' as CompanionMood, gesture: 'none' as CompanionGesture },
    { text: '...new spot for the {name}.', mood: 'curious' as CompanionMood, gesture: 'tilt' as CompanionGesture },
  ]);
  return { ...picked, text: picked.text.replace('{name}', lower) };
}

// ---------------------------------------------------------------------------
// 5. Studio Actions & Quiet Yumi Idle Musings
// ---------------------------------------------------------------------------

export type StudioActionKey =
  | 'save_sketch'
  | 'clear_canvas'
  | 'stamp_grid'
  | 'stamp_hangman'
  | 'stamp_star'
  | 'emote_wave'
  | 'emote_twirl';

const STUDIO_ACTION_POOLS: Record<StudioActionKey, readonly PipReaction[]> = {
  save_sketch: [
    { text: '...saved in the notebook.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...tucked away safe.', mood: 'happy', gesture: 'tilt' },
    { text: '...keeping that page flat.', mood: 'happy', gesture: 'none' },
  ],
  clear_canvas: [
    { text: '...blank again.', mood: 'curious', gesture: 'tilt' },
    { text: '...fresh blank paper.', mood: 'neutral', gesture: 'none' },
    { text: '...room for a new idea.', mood: 'curious', gesture: 'tilt' },
  ],
  stamp_grid: [
    { text: '...nine boxes.', mood: 'curious', gesture: 'tilt' },
    { text: '...tic-tac-toe.', mood: 'happy', gesture: 'tilt' },
    { text: '...you go first.', mood: 'curious', gesture: 'none' },
    { text: '...neat little ink grid.', mood: 'happy', gesture: 'tilt' },
  ],
  stamp_hangman: [
    { text: '...letter guessing.', mood: 'curious', gesture: 'tilt' },
    { text: '...still learning words.', mood: 'happy', gesture: 'none' },
    { text: '...don’t pick a hard one.', mood: 'curious', gesture: 'tilt' },
  ],
  stamp_star: [
    { text: '...connect the dots.', mood: 'curious', gesture: 'tilt' },
    { text: '...a little star.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...sharp tidy corners.', mood: 'happy', gesture: 'none' },
  ],
  emote_wave: [
    { text: '...hi.', mood: 'happy', gesture: 'wave', hearts: true },
    { text: '...still here.', mood: 'happy', gesture: 'wave', hearts: true },
    { text: '...hello right back.', mood: 'happy', gesture: 'wave' },
  ],
  emote_twirl: [
    { text: '...room spun a bit.', mood: 'happy', gesture: 'spin', hearts: true },
    { text: '...cloak goes swoosh.', mood: 'happy', gesture: 'spin', hearts: true },
    { text: '...little slow pirouette.', mood: 'happy', gesture: 'spin' },
  ],
};

export function getStudioActionReaction(
  key: StudioActionKey,
  deck: DialogueDeck = defaultDialogueDeck,
): PipReaction {
  return deck.pick(`act_${key}`, STUDIO_ACTION_POOLS[key]);
}

const IDLE_MUSINGS_GENERAL: readonly string[] = [
  '...still here.',
  '...one tree, one bench, one ball.',
  '...wobbly ink sun.',
  '...tiny green sprout.',
  '...white paper all the way to the edge.',
  '...quiet today.',
  '...watching the clouds drift.',
  '...soft wind in the tree.',
  '...less lonely with you here.',
  '...blank paper.',
  '...notebooks by the bench.',
  '...tall streetlamp.',
  '...still there.',
  '...warm light.',
  '...counting the blades of grass nearby.',
  '...my cloak hem swayed once.',
  '...listening to the quiet between moments.',
  '...everything sits gently in its shadow.',
  '...smooth ink horizon.',
  '...wonder what we’ll draw next.',
  '...small hum in the air.',
  '...slow blink, steady light.',
  '...resting my boots on the floor.',
  '...nice calm corner of the page.',
];

const IDLE_MUSINGS_TWILIGHT: readonly string[] = [
  '...dusk already.',
  '...the sky matches my cloak.',
  '...night feels softer on the bench.',
  '...clouds look sleepy.',
  '...lantern glow feels warmer now.',
  '...shadows leaning long and gentle.',
  '...quiet blue fading over everything.',
  '...good hour to sit still.',
];

const IDLE_MUSINGS_DRIZZLE: readonly string[] = [
  '...the paper boat likes the rain.',
  '...thin ink lines falling.',
  '...my cloud has company now.',
  '...quiet rain on paper.',
  '...soft pattering across the page.',
  '...nice cozy drizzle weather.',
  '...every drop makes a tiny ring.',
  '...staying tucked beneath my collar.',
];

export function getIdleMusing(
  ctx: { timeOfDay: TimeOfDay; weather: GardenWeather; isSitting: boolean },
  deck: DialogueDeck = defaultDialogueDeck,
): string {
  if (ctx.weather === 'drizzle' && Math.random() < 0.45) {
    return deck.pick('idle_rain', IDLE_MUSINGS_DRIZZLE);
  }
  if (ctx.timeOfDay === 'twilight' && Math.random() < 0.45) {
    return deck.pick('idle_dusk', IDLE_MUSINGS_TWILIGHT);
  }
  return deck.pick('idle_gen', IDLE_MUSINGS_GENERAL);
}
