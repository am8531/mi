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
 * Shuffle-deck selector so Pip cycles through every line in a pool before repeating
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
// 1. Tapping / Poking Pip (55+ childlike, innocent, curious & tender lines!)
// ---------------------------------------------------------------------------

const PET_FIRST_TAP: readonly PipReaction[] = [
  { text: '...oh! what was that? a poke?', mood: 'curious', gesture: 'tilt' },
  { text: 'hm? did you want to show me something?', mood: 'curious', gesture: 'tilt' },
  { text: 'oh... my little cloud gets wiggly when you tap me.', mood: 'sad', gesture: 'none' },
  { text: 'hi! i was trying to count the stones.', mood: 'neutral', gesture: 'tilt' },
  { text: 'oh... that felt soft! is that called a pat?', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: 'wait—why did my hair bounce like that?', mood: 'confused', gesture: 'tilt' },
  { text: '...oh. you’re right there. i forgot for a second.', mood: 'neutral', gesture: 'tilt' },
  { text: 'my fluffy collar gets ticklish when you do that.', mood: 'happy', gesture: 'none', hearts: true },
  { text: 'is that how people say hello?', mood: 'curious', gesture: 'tilt' },
  { text: 'oh! hi. can we look at something together?', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: '...yes? i’m listening.', mood: 'neutral', gesture: 'none' },
  { text: 'wait... did my hands just float up by themselves?', mood: 'surprised', gesture: 'hop' },
  { text: 'that was warm. i didn’t know taps could be warm.', mood: 'happy', gesture: 'none', hearts: true },
  { text: 'are you checking if i’m made of paper too?', mood: 'curious', gesture: 'tilt' },
];

const PET_STREAK_2_3: readonly PipReaction[] = [
  { text: 'oh, you did it again! is this a game?', mood: 'curious', gesture: 'tilt' },
  { text: 'wait... am i supposed to tap you back?', mood: 'confused', gesture: 'tilt' },
  { text: 'hehe... okay, i think i like pats.', mood: 'happy', gesture: 'none', hearts: true },
  { text: 'boop? wait—is that the right word for it?', mood: 'curious', gesture: 'tilt' },
  { text: 'hey! my bangs are going sideways!', mood: 'annoyed', gesture: 'shrug' },
  { text: 'look—my little raincloud is floating away!', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: 'how many taps does a hello usually take?', mood: 'confused', gesture: 'tilt' },
  { text: 'oh... my chest feels less quiet when you do that.', mood: 'happy', gesture: 'none', hearts: true },
  { text: 'do i make a sound when you poke me?', mood: 'curious', gesture: 'tilt' },
  { text: 'one... two... i’m learning how to count them!', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: 'wait, don’t stop yet, that was nice.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: 'my cloak puffed out! did you see?', mood: 'surprised', gesture: 'hop' },
];

const PET_STREAK_4_5: readonly PipReaction[] = [
  { text: 'whoa—that’s a lot of pats! i’m getting dizzy!', mood: 'surprised', gesture: 'tilt' },
  { text: 'wait, you didn’t tell me the rules of the patting game!', mood: 'annoyed', gesture: 'shrug' },
  { text: 'if we both laugh... then we both won!', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: 'my little cloud doesn’t know what to do up there.', mood: 'confused', gesture: 'tilt' },
  { text: 'you’re really good at patting. did you practice?', mood: 'curious', gesture: 'none' },
  { text: 'okay... one more, and then you teach me something?', mood: 'happy', gesture: 'none', hearts: true },
  { text: 'hey! i’m going to turn into a bobblehead!', mood: 'annoyed', gesture: 'shrug' },
  { text: 'look, my hands are doing a happy wiggle!', mood: 'happy', gesture: 'hop', hearts: true },
  { text: 'i didn’t know being poked could feel nice.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: 'it doesn’t feel so empty here when you stay close.', mood: 'happy', gesture: 'tilt', hearts: true },
];

const PET_STREAK_6_PLUS: readonly PipReaction[] = [
  { text: 'oh... you really like staying right here with me, huh?', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: 'hehe... okay! i’ll remember that lots of pats means friend.', mood: 'happy', gesture: 'none', hearts: true },
  { text: 'my raincloud gave up! it’s too sunny in my head now.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: 'six... seven... i ran out of fingers i know!', mood: 'confused', gesture: 'shrug' },
  { text: 'look, i can do a spin! ta-da!', mood: 'happy', gesture: 'spin', hearts: true },
  { text: 'i’m glad you found my little paper place.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: 'you’re funny... can we sit together in a minute?', mood: 'happy', gesture: 'none', hearts: true },
  { text: '...thank you. i didn’t know friends felt like this.', mood: 'happy', gesture: 'tilt', hearts: true },
];

const PET_CONTEXT_HAT: readonly PipReaction[] = [
  { text: 'careful! my beret almost slid over my eyes.', mood: 'surprised', gesture: 'tilt' },
  { text: 'if you tap twice it pops right off! pretty neat, huh?', mood: 'curious', gesture: 'tilt' },
  { text: 'my hat keeps the raincloud from tickling my head.', mood: 'happy', gesture: 'none' },
];

const PET_CONTEXT_DRIZZLE: readonly PipReaction[] = [
  { text: 'the ink rain tickles... does it make your coat wet too?', mood: 'curious', gesture: 'tilt' },
  { text: 'it’s a little gloomy out... can you stay near me?', mood: 'sad', gesture: 'none' },
  { text: 'rain sounds nicer when i’m not listening alone.', mood: 'happy', gesture: 'tilt', hearts: true },
];

const PET_CONTEXT_TWILIGHT: readonly PipReaction[] = [
  { text: 'it’s getting dark... don’t go away yet, okay?', mood: 'sad', gesture: 'tilt' },
  { text: 'the sky turned sleepy blue. do we go to bed now?', mood: 'sleepy', gesture: 'none' },
  { text: 'i like the dark better when you’re right here.', mood: 'happy', gesture: 'tilt', hearts: true },
];

const PET_CONTEXT_SITTING: readonly PipReaction[] = [
  { text: 'there’s a bench, a tree, a little boat... and you and me.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: 'look! my feet don’t even touch the paper from up here!', mood: 'happy', gesture: 'none', hearts: true },
  { text: 'sitting together is my new favorite thing.', mood: 'happy', gesture: 'tilt', hearts: true },
  { text: 'wait—what are we supposed to look at from the bench?', mood: 'happy', gesture: 'tilt', hearts: true },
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
// 2. Clicking Empty White Paper Floor (looks over curiously, stays put!)
// ---------------------------------------------------------------------------

const GROUND_POKE_LINES: readonly PipReaction[] = [
  { text: 'hm? is something hiding on the paper over there?', mood: 'curious', gesture: 'tilt' },
  { text: 'oh! it made a tiny circle when you poked it.', mood: 'happy', gesture: 'tilt' },
  { text: 'wait... there’s nothing there yet. should we draw something?', mood: 'curious', gesture: 'tilt' },
  { text: 'i looked! it’s just blank white paper.', mood: 'neutral', gesture: 'tilt' },
  { text: 'ooh, if you open draw mode we can put pictures there!', mood: 'happy', gesture: 'none' },
  { text: 'why did you point over there? did a bug walk by?', mood: 'confused', gesture: 'tilt' },
  { text: 'i’m gonna stay right here, okay? my feet are cozy.', mood: 'neutral', gesture: 'none' },
  { text: 'what is under the white paper? more paper?', mood: 'curious', gesture: 'tilt' },
  { text: 'if you tap the bench i can go swing my feet!', mood: 'happy', gesture: 'none' },
  { text: 'the ink circle disappeared so fast! do it again?', mood: 'curious', gesture: 'tilt' },
  { text: 'sometimes blank paper feels a little big and quiet.', mood: 'sad', gesture: 'none' },
  { text: 'i checked twice—still empty! maybe we can put a toy there.', mood: 'curious', gesture: 'tilt' },
  { text: 'if you ring a bell i’ll run right over!', mood: 'happy', gesture: 'none' },
  { text: '...just smooth paper all the way to the black ring.', mood: 'neutral', gesture: 'tilt' },
];

export function getGroundPokeReaction(
  count: number,
  deck: DialogueDeck = defaultDialogueDeck,
): PipReaction {
  if (count >= 5) {
    return deck.pick('ground_many', [
      { text: 'oh! are we playing a ripple-making game on the floor?', mood: 'curious', gesture: 'tilt' },
      { text: 'i promise i looked really hard—nothing is under there!', mood: 'confused', gesture: 'shrug' },
      { text: 'okay, i like watching the little rings pop up with you.', mood: 'happy', gesture: 'tilt' },
      { text: 'maybe if we tap enough times a tiny doodle will sprout!', mood: 'curious', gesture: 'none' },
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
    { text: 'whoa—you poked the sun! why is it drawn so wobbly?', mood: 'curious', gesture: 'tilt' },
    { text: 'is the sun supposed to be hot? mine just feels like paper.', mood: 'confused', gesture: 'tilt' },
    { text: 'it wiggled! i didn’t know you could tickle the sky.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: 'it stays up there all by itself... i wonder how.', mood: 'sad', gesture: 'none' },
  ],
  wind_chime: [
    { text: 'oh!! what made that pretty clinking noise in the tree?', mood: 'curious', gesture: 'tilt' },
    { text: 'is that called a wind chime? it sounds like tiny bells!', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: 'the little tubes are dancing! can the wind really play music?', mood: 'curious', gesture: 'none' },
  ],
  birdbath: [
    { text: 'look! the folded paper thing is rocking on the puddle!', mood: 'curious', gesture: 'tilt' },
    { text: 'is that a paper boat? how does it not get soggy?', mood: 'confused', gesture: 'tilt' },
    { text: 'splash! tiny ink rings on the water!', mood: 'happy', gesture: 'tilt', hearts: true },
  ],
  butterflies: [
    { text: 'ooh, little floating specks! are they alive?', mood: 'curious', gesture: 'tilt' },
    { text: 'where do they go when they drift away?', mood: 'sad', gesture: 'none' },
    { text: 'they’re so quiet and floaty.', mood: 'happy', gesture: 'tilt' },
  ],
  watering_1: [
    { text: 'oh! is it a tiny plant? i thought it was just two green ears.', mood: 'curious', gesture: 'tilt' },
    { text: 'does water make it happy? i’ll remember that!', mood: 'happy', gesture: 'none' },
  ],
  watering_2: [
    { text: 'whoa!! it got taller right in front of us!', mood: 'surprised', gesture: 'tilt' },
    { text: 'it grew another leaf! how did it know how to do that?', mood: 'curious', gesture: 'tilt', hearts: true },
  ],
  watering_3: [
    { text: 'look!! a tiny pink bud popped out! is that a flower?!', mood: 'happy', gesture: 'hop', hearts: true },
    { text: 'oh... color grew right out of the pot! that’s magic.', mood: 'happy', gesture: 'tilt', hearts: true },
  ],
  lantern_on: [
    { text: 'oh!! the tall stick can glow! is that a streetlamp?', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: 'it’s warm yellow inside! like a tiny trapped sun.', mood: 'curious', gesture: 'none' },
  ],
  lantern_off: [
    { text: 'oh, the light went to sleep. night-night, lamp.', mood: 'sleepy', gesture: 'tilt' },
    { text: 'back to quiet gray. we can turn it back on later!', mood: 'neutral', gesture: 'none' },
  ],
  bench: [
    { text: 'okay! i’ll go climb up on the bench!', mood: 'happy', gesture: 'none' },
    { text: 'my feet dangle on that bench! it’s my favorite spot.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: 'will you sit with me? we can count everything we know.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: 'someone left a folded paper on the seat... what does it say?', mood: 'curious', gesture: 'none' },
    { text: 'sometimes sitting down makes the big paper feel smaller.', mood: 'sad', gesture: 'none' },
  ],
  mailbox_open: [
    { text: 'ooh, the tin box opened! is that where letters live?', mood: 'curious', gesture: 'tilt' },
    { text: 'creak... let’s see if there’s a note inside!', mood: 'happy', gesture: 'none' },
    { text: 'how do letters know how to find our paper island?', mood: 'confused', gesture: 'tilt' },
  ],
  mailbox_close: [
    { text: 'click! tucked safely inside.', mood: 'neutral', gesture: 'none' },
    { text: 'all shut so the notes don’t blow away.', mood: 'happy', gesture: 'tilt' },
  ],
  mailbox_new_letter: [
    { text: '...you wrote a note for me?! i’ll keep it forever!', mood: 'happy', gesture: 'hop', hearts: true },
    { text: 'look, the little flag popped up! i’m gonna read every word.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: 'nobody ever mailed me something before... thank you.', mood: 'happy', gesture: 'tilt', hearts: true },
  ],
  fairy_jar: [
    { text: 'ooh, my stacked notebooks! are there stories inside?', mood: 'curious', gesture: 'tilt' },
    { text: 'i haven’t learned all the words in those books yet.', mood: 'happy', gesture: 'none' },
    { text: 'there’s a little pink ribbon bookmark! i like that color.', mood: 'happy', gesture: 'tilt', hearts: true },
  ],
  toadstool: [
    { text: 'those are my gray blocks! i stacked them myself.', mood: 'happy', gesture: 'tilt' },
    { text: 'careful, don’t knock the stack down! it took me forever.', mood: 'curious', gesture: 'tilt' },
    { text: 'just a smooth gray rock. it’s very good at sitting still.', mood: 'neutral', gesture: 'none' },
    { text: 'do rocks have names? should we name that one?', mood: 'curious', gesture: 'tilt' },
  ],
  hat_on: [
    { text: 'ooh, my hat! does it make me look grown-up?', mood: 'curious', gesture: 'tilt' },
    { text: 'wait... is it tilted the right way? i can’t see my own head.', mood: 'confused', gesture: 'tilt' },
    { text: 'hat on! now my bangs are cozy.', mood: 'happy', gesture: 'none' },
  ],
  hat_off: [
    { text: 'whoosh—my head feels lighter without it!', mood: 'happy', gesture: 'tilt' },
    { text: 'hat off! now my bob can bounce again.', mood: 'happy', gesture: 'none' },
    { text: 'where does the hat go when it disappears?', mood: 'confused', gesture: 'tilt' },
  ],
  time_morning: [
    { text: 'oh... everything turned misty gray. like a soft cloud!', mood: 'curious', gesture: 'tilt' },
    { text: 'is this called fog? it feels quiet and gentle.', mood: 'neutral', gesture: 'none' },
    { text: 'i like the pale mist... you can still see me, right?', mood: 'sad', gesture: 'tilt' },
  ],
  time_golden: [
    { text: 'bright white paper again! like a brand-new page.', mood: 'happy', gesture: 'tilt' },
    { text: 'now i can see all our black ink lines super clearly!', mood: 'curious', gesture: 'none' },
    { text: 'white sky, white floor... it feels like home.', mood: 'happy', gesture: 'tilt' },
  ],
  time_twilight: [
    { text: 'whoa—the paper turned night-blue! is it bedtime?', mood: 'curious', gesture: 'tilt' },
    { text: 'dusk is a little lonely... stay with me for a while?', mood: 'sad', gesture: 'none' },
    { text: 'look, my cloak matches the evening sky!', mood: 'happy', gesture: 'tilt' },
  ],
  weather_breeze: [
    { text: 'a tiny breeze! i can feel it tickle my cloak.', mood: 'curious', gesture: 'none' },
    { text: 'nice and calm again.', mood: 'neutral', gesture: 'tilt' },
  ],
  weather_petals: [
    { text: 'ooh! little paper bits snowing down from nowhere!', mood: 'curious', gesture: 'tilt' },
    { text: 'wait—are those petals or tiny torn paper corners?', mood: 'confused', gesture: 'tilt' },
  ],
  weather_drizzle: [
    { text: 'oh! thin black rain lines! like someone drew rain!', mood: 'curious', gesture: 'tilt' },
    { text: 'it’s raining on the whole page now... not just over my head.', mood: 'sad', gesture: 'none' },
    { text: 'is the paper boat going to like the rain?', mood: 'curious', gesture: 'tilt' },
  ],
  wardrobe_hair: [
    { text: 'oh! my hair changed ink color! how did you do that?', mood: 'curious', gesture: 'tilt' },
    { text: 'ooh, new hair shade! does it look nice?', mood: 'happy', gesture: 'none' },
  ],
  wardrobe_outfit: [
    { text: 'new cloak colors! feels just as soft.', mood: 'happy', gesture: 'tilt' },
    { text: 'look, my dress changed! i like this one.', mood: 'happy', gesture: 'none' },
  ],
};

export function getLandmarkReaction(
  key: LandmarkEventKey,
  deck: DialogueDeck = defaultDialogueDeck,
): PipReaction {
  return deck.pick(`lm_${key}`, LANDMARK_POOLS[key]);
}

// ---------------------------------------------------------------------------
// 4. Prop Interactions (childlike wonder + bittersweet Music Box color bloom!)
// ---------------------------------------------------------------------------

const PROP_REACTIONS: Record<string, readonly PipReaction[]> = {
  music_box_on: [
    { text: '...oh! it turned red and gold! how did it do that?!', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: 'wait—don’t stop it. i’ve never heard something this pretty.', mood: 'happy', gesture: 'none', hearts: true },
    { text: 'it sounds a little sad... and a little warm at the same time.', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: '...oh. color came into the paper! look at it spin!', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: 'what is this song called? i want to listen forever.', mood: 'happy', gesture: 'none', hearts: true },
  ],
  music_box_off: [
    { text: '...oh. the colors went back to gray.', mood: 'sad', gesture: 'tilt' },
    { text: 'it stopped... can we wind it again later?', mood: 'sad', gesture: 'none' },
    { text: 'all quiet again. i already miss the little tune.', mood: 'neutral', gesture: 'tilt' },
  ],
  dice_1: [
    { text: 'a one! wait—is one bad? hey, that didn’t count!', mood: 'annoyed', gesture: 'shrug' },
    { text: 'aww, one dot... you didn’t tell me one loses!', mood: 'annoyed', gesture: 'tilt' },
    { text: 'one! i thought being first meant i won!', mood: 'annoyed', gesture: 'none' },
  ],
  dice_6: [
    { text: 'six!! look, all the dots! i’m learning how to win!', mood: 'smug', gesture: 'tilt' },
    { text: 'a six!! did i beat the little cube?!', mood: 'smug', gesture: 'none' },
    { text: 'six dots! i counted them all by myself!', mood: 'smug', gesture: 'tilt' },
  ],
  dice_mid: [
    { text: 'a {n}! is {n} a good number?', mood: 'curious', gesture: 'tilt' },
    { text: 'it landed on {n}! what happens now?', mood: 'curious', gesture: 'tilt' },
    { text: 'clatter, clatter... {n}! i like the sound it makes.', mood: 'happy', gesture: 'none' },
  ],
  ball: [
    { text: 'it is the ball! i know this one!', mood: 'happy', gesture: 'tilt' },
    { text: 'look, it rolled! why is it so round?', mood: 'curious', gesture: 'none' },
    { text: 'one gray ball. it’s my oldest friend here.', mood: 'happy', gesture: 'tilt' },
    { text: 'whoa, you kicked it! now it’s over there.', mood: 'curious', gesture: 'tilt' },
    { text: 'boing! ...oh, it doesn’t bounce much, huh.', mood: 'confused', gesture: 'none' },
  ],
  paper_plane: [
    { text: 'whoa!! folded paper can fly?! teach me how!', mood: 'happy', gesture: 'hop', hearts: true },
    { text: 'it did a loop! is it friends with the paper boat?', mood: 'curious', gesture: 'tilt' },
    { text: 'eek! it almost poked my little cloud!', mood: 'surprised', gesture: 'none' },
  ],
  teacup: [
    { text: 'mm, warm! what is the green drink inside called?', mood: 'curious', gesture: 'tilt', hearts: true },
    { text: 'look at the little squiggly smoke going up!', mood: 'happy', gesture: 'tilt' },
    { text: 'one tiny sip... ooh, cozy.', mood: 'happy', gesture: 'none' },
  ],
  sticky_note: [
    { text: 'it says "{note}"! i read it!', mood: 'happy', gesture: 'tilt' },
    { text: '"{note}" ...what does that mean?', mood: 'curious', gesture: 'none' },
    { text: 'i’ll remember "{note}" so i don’t forget.', mood: 'happy', gesture: 'tilt' },
  ],
  pinwheel: [
    { text: 'ooh, spinny paper flower! where does the wind come from?', mood: 'curious', gesture: 'tilt' },
    { text: 'it goes so fast the ink turns blurry!', mood: 'happy', gesture: 'none' },
    { text: 'spin... spin... now it’s getting sleepy.', mood: 'neutral', gesture: 'tilt' },
  ],
  bell: [
    { text: 'oh! you rang! i’m coming, i’m coming!', mood: 'happy', gesture: 'hop' },
    { text: 'ding! is that how you call me over?', mood: 'curious', gesture: 'tilt' },
    { text: 'here i am! what did you want to show me?', mood: 'happy', gesture: 'tilt' },
  ],
  telescope_day: [
    { text: 'whoa—everything looks huge through this tube!', mood: 'curious', gesture: 'tilt' },
    { text: 'i can see the wobbly ink sun up close!', mood: 'happy', gesture: 'tilt' },
  ],
  telescope_night: [
    { text: 'oh!! tiny shiny dots up in the dark! are those stars?', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: 'the night sky isn’t scary through the spyglass.', mood: 'happy', gesture: 'none' },
  ],
  bubble_wand: [
    { text: 'oh!! floating clear balls! wait—where did it go?!', mood: 'surprised', gesture: 'tilt' },
    { text: 'pop! awe... why don’t bubbles stay?', mood: 'sad', gesture: 'tilt' },
    { text: 'blow another one! i’m gonna catch it this time!', mood: 'happy', gesture: 'hop', hearts: true },
  ],
  ukulele: [
    { text: 'ooh! the tiny wooden thing sings when you poke the strings!', mood: 'happy', gesture: 'tilt', hearts: true },
    { text: 'what is that instrument called? it sounds so gentle.', mood: 'curious', gesture: 'none' },
    { text: 'play one more soft note?', mood: 'happy', gesture: 'tilt' },
  ],
  camera: [
    { text: 'flash!! wait—did that little box just draw me?!', mood: 'surprised', gesture: 'tilt' },
    { text: 'cheese! ...why do people say cheese?', mood: 'confused', gesture: 'tilt' },
    { text: 'can i see the picture? did my bangs look okay?', mood: 'curious', gesture: 'none' },
  ],
  standee: [
    { text: 'oh! it’s a {name}! did you make it for our paper world?', mood: 'curious', gesture: 'tilt' },
    { text: 'hi, {name}! i’m still learning what you are.', mood: 'happy', gesture: 'none' },
    { text: 'just me, you, and {name}!', mood: 'happy', gesture: 'tilt', hearts: true },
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
    { text: 'ooh! what is a {name}? how does it work?', mood: 'curious' as CompanionMood, gesture: 'tilt' as CompanionGesture },
    { text: 'you brought a {name} for us?! thank you!', mood: 'happy' as CompanionMood, gesture: 'hop' as CompanionGesture, hearts: true },
    { text: 'a {name}! now i have one more thing to learn about!', mood: 'happy' as CompanionMood, gesture: 'tilt' as CompanionGesture },
    { text: 'whoa... a {name} just popped onto the paper!', mood: 'surprised' as CompanionMood, gesture: 'tilt' as CompanionGesture },
  ]);
  return { ...picked, text: picked.text.replace('{name}', lower) };
}

export function getMovePropReaction(
  propName: string,
  deck: DialogueDeck = defaultDialogueDeck,
): PipReaction {
  const lower = propName.toLowerCase();
  const picked = deck.pick('move_prop', [
    { text: 'oh, the {name} lives over there now? okay!', mood: 'curious' as CompanionMood, gesture: 'tilt' as CompanionGesture },
    { text: 'you moved the {name}! it looks cozy in that spot.', mood: 'happy' as CompanionMood, gesture: 'none' as CompanionGesture },
    { text: 'i watched the {name} fly across the paper!', mood: 'curious' as CompanionMood, gesture: 'tilt' as CompanionGesture },
  ]);
  return { ...picked, text: picked.text.replace('{name}', lower) };
}

// ---------------------------------------------------------------------------
// 5. Studio Actions & Childlike Bittersweet Idle Musings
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
    { text: 'yay! you saved our picture in the notebook so we won’t forget it!', mood: 'happy', gesture: 'hop', hearts: true },
    { text: 'tucked away safe! i like looking at what we drew.', mood: 'happy', gesture: 'tilt' },
  ],
  clear_canvas: [
    { text: 'poof! all clean again. what should we draw next?', mood: 'curious', gesture: 'tilt' },
    { text: 'fresh blank paper! it’s a little quiet when it’s empty.', mood: 'neutral', gesture: 'none' },
  ],
  stamp_grid: [
    { text: 'ooh, nine little boxes! how do you play this one again?', mood: 'curious', gesture: 'tilt' },
    { text: 'tic-tac-toe! wait—can we both win if we try hard?', mood: 'happy', gesture: 'tilt' },
    { text: 'you go first so i can watch how you do it!', mood: 'curious', gesture: 'none' },
  ],
  stamp_hangman: [
    { text: 'ooh, the letter-guessing game! pick a word i might know!', mood: 'curious', gesture: 'tilt' },
    { text: 'okay! i’m still learning big words, so go easy on me.', mood: 'happy', gesture: 'none' },
  ],
  stamp_star: [
    { text: 'connect the dots! wait—what shape is it gonna turn into?', mood: 'curious', gesture: 'tilt' },
    { text: 'a little star! i love stars.', mood: 'happy', gesture: 'tilt', hearts: true },
  ],
  emote_wave: [
    { text: 'hi!! look, my floating hand can wave!', mood: 'happy', gesture: 'wave', hearts: true },
    { text: 'hello! i’m really glad you’re here.', mood: 'happy', gesture: 'wave', hearts: true },
  ],
  emote_twirl: [
    { text: 'whee—whoa, the room spun too!', mood: 'happy', gesture: 'spin', hearts: true },
    { text: 'look! my cloak goes swoosh when i twirl!', mood: 'happy', gesture: 'spin', hearts: true },
  ],
};

export function getStudioActionReaction(
  key: StudioActionKey,
  deck: DialogueDeck = defaultDialogueDeck,
): PipReaction {
  return deck.pick(`act_${key}`, STUDIO_ACTION_POOLS[key]);
}

const IDLE_MUSINGS_GENERAL: readonly string[] = [
  'i wonder where the paper boat wants to sail.',
  'one tree, one bench, one ball... and you and me.',
  'why is the sun drawn with squiggly lines?',
  'my little sprout looks thirsty... or maybe just sleepy.',
  'what is past the black circle at the edge of the paper?',
  'if we both make a line... then we both won, right?',
  'sometimes i just watch the clouds drift by.',
  'what do the shiny tubes in the tree say when they clink?',
  'it’s way less lonely when you’re here.',
  'can you teach me a new game on the floor?',
  'i wonder who left those notebooks by the bench.',
  'why do my hands float? do yours stay attached?',
  'the streetlamp looks really tall from down here.',
  'you’re still there, right?',
];

const IDLE_MUSINGS_TWILIGHT: readonly string[] = [
  'should we turn the streetlamp on so we don’t get lost?',
  'the indigo sky matches my cloak!',
  'nighttime feels softer when we sit on the bench.',
  'even the little paper clouds look sleepy now.',
];

const IDLE_MUSINGS_DRIZZLE: readonly string[] = [
  'do you think the paper boat likes the rain?',
  'thin little ink lines falling everywhere.',
  'my little raincloud has friends in the sky now.',
  'rain sounds nice on blank paper.',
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
