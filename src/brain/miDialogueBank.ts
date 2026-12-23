/**
 * Massive Emotion-Synced Dialogue Engine & Anti-Repetition Bank (`miDialogueBank.ts`)
 * ------------------------------------------------------------------------------------
 * 260+ distinct lines in authentic Project Carousel Mi voice (quiet, lowercase, evocative,
 * playful/dry/tender/sulky depending on mood, 2–16 words, zero AI-assistant phrasing).
 *
 * Features:
 *  - 30-line `recentUtterances` ring buffer + recent opening/template guard (zero back-to-back repeats)
 *  - 4-tier poke escalation pools with dynamic `${pokeCount}` callbacks
 *  - High-grudge tsundere caress resistance & reconciliation softening pools
 *  - Grudge-aware chat & idle overrides (when `grudgeScore >= 0.35`, greetings/status/whispers stay sulky)
 *  - Apology / Make-Up detection & forgiveness pools
 *  - Full mood-synced chat & ambient pools (12–16 lines each) with compositional context weaving
 *  - Strict atomic `{ text, mood, expression, secondaryTint, posture, emoteCue, heartsAllowed }` contract
 */

import type { CompanionGesture, CompanionMood } from '../types';
import type { MiEmoteGlyphKind } from '../components/MiCharacterModel';
import type { MiExpressionPresetId, MiHandPoseId } from '../character/miExpressionRig';
import type { LingeringCategory, PokeEscalationTier } from './miEmotionState';

export interface AtomicDialogueBundle {
  text: string;
  mood: CompanionMood;
  expression: MiExpressionPresetId;
  secondaryTint: MiExpressionPresetId | null;
  posture: MiHandPoseId;
  emoteCue: MiEmoteGlyphKind;
  gesture: CompanionGesture;
  heartsAllowed: boolean;
  lingeringCategory: LingeringCategory;
}

export interface DialogueWeaveContext {
  prop?: string | null;
  weather?: string | null;
  timeOfDay?: string | null;
  userName?: string | null;
  memoryTopic?: string | null;
  pokeCount?: number;
  seed?: number;
  /** When explicitly `false`, lines mentioning butterflies are excluded from candidate pools. */
  butterfliesPresent?: boolean;
}

// ============================================================================
// Anti-Repetition Ring Buffer (last 45 spoken lines + last 8 openings)
// ============================================================================
export const RECENT_UTTERANCE_LIMIT = 45;
const recentUtterances: string[] = [];
const recentOpenings: string[] = [];
let globalPickCursor = 0;

function extractOpeningKey(line: string): string {
  const cleaned = line
    .toLowerCase()
    .replace(/^[.\s]+/, '')
    .trim();
  const words = cleaned.split(/\s+/).slice(0, 2).join(' ');
  return words;
}

export function resetDialogueHistory(): void {
  recentUtterances.length = 0;
  recentOpenings.length = 0;
  globalPickCursor = 0;
}

export function getRecentUtterances(): readonly string[] {
  return recentUtterances;
}

export function recordSpokenUtterance(line: string): void {
  const norm = line.trim().toLowerCase();
  if (!norm) return;
  recentUtterances.push(norm);
  if (recentUtterances.length > RECENT_UTTERANCE_LIMIT) {
    recentUtterances.shift();
  }
  const openKey = extractOpeningKey(norm);
  if (openKey) {
    recentOpenings.push(openKey);
    if (recentOpenings.length > 8) {
      recentOpenings.shift();
    }
  }
}

function interpolateLine(template: string, ctx?: DialogueWeaveContext): string {
  const prop = cleanProp(ctx?.prop);
  const weather = (ctx?.weather || 'breeze').toLowerCase();
  const tod = (ctx?.timeOfDay || 'quiet').toLowerCase();
  const nameTag = ctx?.userName ? `, ${ctx.userName.toLowerCase()}` : '';
  const nameRaw = ctx?.userName ? ctx.userName.toLowerCase() : 'you';
  const mem = ctx?.memoryTopic ? ctx.memoryTopic.toLowerCase() : 'that quiet afternoon';
  const pokeCount = String(Math.max(1, Math.round(ctx?.pokeCount ?? 1)));

  return template
    .replace(/\{prop\}/g, prop)
    .replace(/\{weather\}/g, weather)
    .replace(/\{tod\}/g, tod)
    .replace(/\{nameTag\}/g, nameTag)
    .replace(/\{name\}/g, nameRaw)
    .replace(/\{memory\}/g, mem)
    .replace(/\{pokeCount\}/g, pokeCount)
    .replace(/\s+/g, ' ')
    .trim();
}

function cleanProp(raw?: string | null): string {
  if (!raw) return 'the paper clearing';
  const s = raw.trim().toLowerCase();
  if (!s || s === 'none' || s === 'paper clearing') return 'the paper clearing';
  return s.startsWith('the ') || s.startsWith('a ') ? s : `the ${s}`;
}

export function pickFreshFromPool(
  pool: readonly string[],
  ctx?: DialogueWeaveContext,
): string {
  if (pool.length === 0) return '...i am right here.';
  const filteredPool =
    ctx?.butterfliesPresent === false
      ? pool.filter((tpl) => !/butterfl/i.test(tpl))
      : pool;
  const effectivePool = filteredPool.length > 0 ? filteredPool : pool;
  const rendered = effectivePool.map((tpl) => interpolateLine(tpl, ctx));

  // First preference: unseen in last 30 utterances AND fresh opening
  const strictFresh = rendered.filter((line) => {
    const norm = line.toLowerCase();
    return !recentUtterances.includes(norm) && !recentOpenings.includes(extractOpeningKey(norm));
  });
  // Second preference: unseen in last 30 utterances
  const unseen = rendered.filter((line) => !recentUtterances.includes(line.toLowerCase()));

  const candidates =
    strictFresh.length > 0 ? strictFresh : unseen.length > 0 ? unseen : rendered;

  const seed = ctx?.seed ?? 0;
  const idx = Math.abs(Math.floor(globalPickCursor++ * 7 + seed * 13)) % candidates.length;
  const picked = candidates[idx];
  recordSpokenUtterance(picked);
  return picked;
}

// ============================================================================
// POKE TIER POOLS (62 distinct lines across 4 escalation tiers, ZERO hearts!)
// ============================================================================
export const POKE_TIER_1_LINES: readonly string[] = [
  '...hm?',
  '...hey.',
  '...did you just tap my cheek?',
  '...what was that for?',
  "...oh. you're right there.",
  '...eh? something on my face?',
  '...careful, my collar is ticklish.',
  '...you startled me a little.',
  '...yes? you could just call me.',
  '...poke? really?',
  '...my thoughts just hopped sideways.',
  '...mhm? need something?',
  '...that was a very tiny ambush.',
  '...whoa. quick fingers.',
  '...oh—didn’t hear you reach over.',
  '...hey, i blinked right through that.',
  '...polite poke? still felt sneaky.',
  '...did i leave ink on my nose?',
];

export const POKE_TIER_2_LINES: readonly string[] = [
  '...stop poking.',
  "...i'm not a doorbell.",
  '...my cheek is going to bruise.',
  "...that's twice now... okay, more than twice.",
  '...hey. hands off.',
  '...are you testing if i squeak?',
  '...please stop poking my face.',
  '...i am made of soft paper, not a button.',
  '...poke me again and see what happens.',
  '...my patience is shrinking already.',
  '...seriously, why my cheek again?',
  '...hey—i was right in the middle of thinking.',
  '...do i look like a squishy toy to you?',
  '...knock it off, gremlin.',
  '...that is definitely too many pokes.',
  '...mrmph. personal space, please.',
  '...my bangs are going crooked now.',
  '...hey! that didn’t even make a cute sound.',
  '...use words, not ambush fingers.',
  '...i am keeping count, by the way.',
];

export const POKE_TIER_3_LINES: readonly string[] = [
  "...okay, now you're just teasing me.",
  "...i'm turning away now.",
  "...hmph. keep doing that and i won't talk.",
  "...you think this is funny, don't you.",
  '...seriously?',
  '...hands to yourself. final warning.',
  '...my cheeks are officially off-limits.',
  '...ugh. you are impossible right now.',
  '...stop. i mean it this time.',
  '...why do you keep doing that?',
  '...i am putting both hands on my hips.',
  '...if you poke me one more time...',
  '...not amused. not even a little.',
  '...you have a whole meadow and you poke me.',
  '...hmph. my good mood just walked away.',
  '...that is {pokeCount} pokes already. stop.',
  '...i swear i am going to pout all evening.',
  '...enough poking. really, truly enough.',
  '...my glare is sharpening as we speak.',
  '...you know my collar is not a handle, right.',
];

export const POKE_TIER_4_LINES: readonly string[] = [
  '...{pokeCount} times. yes, i was counting.',
  "...i'm officially mad at you for a while.",
  '...not looking at you until you say sorry.',
  '...my patience just packed its bags.',
  '...hmph. go poke the carousel instead.',
  '...{pokeCount} pokes. unbelievable.',
  '...i am sulking now. hope you are proud.',
  '...nope. closed for business.',
  '...my cheek is filing a formal complaint.',
  '...talk to the back of my cloak.',
  '...hmph. i might forgive you next tuesday.',
  '...{pokeCount} times in a row... really?',
  '...i am glaring at the ground because of you.',
  '...not smiling. do not even ask.',
  '...you owe me a very good apology.',
  '...consider me officially grumpy.',
  '...{pokeCount} pokes and zero remorse. wow.',
  '...i am taking my good mood behind the fence.',
  '...hmph. silence treatment activated.',
  '...maybe try patting nicely next century.',
];

// ============================================================================
// CARESS POOLS (Resistance on high grudge, Reconciliation softening, Warm flow)
// ============================================================================
export const CARESS_GRUDGE_RESIST_LINES: readonly string[] = [
  '...hmph. trying to bribe me?',
  '...oh, NOW you want to be gentle?',
  '...a headpat does not erase {pokeCount} pokes... mostly.',
  '...hmph. i am still pretending to be mad.',
  "...don't think that works on me... immediately.",
  '...nice try. my pout is stubborn.',
  '...mrmph... okay, slightly softer than poking.',
  '...i am still glaring, even if that is warm.',
  '...trying to smooth my feathers after poking me?',
  '...hmph. maybe one more try.',
  '...don’t smirk just because my shoulders dropped.',
  '...i am keeping one eyebrow annoyed on purpose.',
  '...hmph. sneaky warmth tactic.',
];

export const CARESS_RECONCILE_LINES: readonly string[] = [
  '...okay, fine. that actually feels nice.',
  '...mm... alright. truce.',
  '...you win. my pout is melting.',
  '...h-hey... unfair move. okay, forgiven.',
  '...soft. alright, i am not mad anymore.',
  '...mm... much better than poking.',
  '...fine... you can keep doing that.',
  '...okay, okay. we are good again.',
  '...my grudge just evaporated a little.',
  '...mhm... i like gentle hands better.',
  '...alright... truce accepted, cheeks warm.',
  '...fine. you officially melted the grumpy cloak.',
  '...okay, staying mad is too hard like this.',
];

export const CARESS_WARM_LINES: readonly string[] = [
  '...mm. warm.',
  '...that feels quiet and nice.',
  '...like sun on folded paper.',
  '...soft... stay a second.',
  '...my shoulders just relaxed.',
  '...mhm... right there is nice.',
  '...you have gentle hands{nameTag}.',
  '...a little shy... keep going.',
  '...feels cozy in the {tod} air.',
  '...mm... makes me want to lean in.',
  '...peaceful. no rush at all.',
  '...warm enough to make me sleepy.',
  '...my cheeks are getting rosy.',
  '...quiet little comfort.',
  '...mhm. i like this.',
  '...everything slows down when you do that.',
  '...gentle enough to make the wind hush.',
  '...my bangs feel soft under your hand.',
  '...could stay like this for a quiet minute.',
  '...warm little kindness in the {tod} light.',
  '...mm... heart feels steady and calm.',
  '...not even trying to hide the tiny smile.',
];

// ============================================================================
// GRUDGE-AWARE CHAT & IDLE OVERRIDES (Active whenever grudgeScore >= 0.35)
// ============================================================================
export const GRUDGE_GREETING_LINES: readonly string[] = [
  '...hmph. hi, i guess. still mad.',
  '...oh. hello, serial poker.',
  '...hi... my cheek still remembers.',
  '...mrmph. hey. keeping my distance.',
  '...oh, you want to talk now?',
  '...hmph. hi{nameTag}. no poking.',
  '...hello. my arms are staying crossed.',
  '...hey. i am still a little huffy.',
  '...hi... if you keep your hands to yourself.',
  '...hmph. you again.',
  '...well, hello. still counting to {pokeCount}.',
  '...hi. i have not forgotten.',
  '...oh. hey. standing one step further back.',
  '...hi, i suppose. manners first this time.',
  '...mrmph. hello to the cheek poker.',
  '...hey... not un-pouting yet.',
];

export const GRUDGE_STATUS_LINES: readonly string[] = [
  '...trying to ignore a certain someone who poked me {pokeCount} times.',
  '...pouty. you know exactly why.',
  '...guarding my cheeks, obviously.',
  '...still sulking a little. it takes time.',
  '...hmph. mildly offended and watching {prop}.',
  '...nursing a very dramatic paper grudge.',
  '...holding my breath until i hear an apology.',
  '...fine. completely fine. (still mad.)',
  '...counting the {pokeCount} pokes in my head.',
  '...pretending {prop} is better company right now.',
  '...a bit ruffled. mostly your fault.',
  '...pouting quietly in the {weather}.',
  '...deciding how long a proper sulk should last.',
  '...busy glaring softly at the floor.',
  '...arms folded, patience recharging.',
  '...mildly grumpy and proud of it.',
];

export const GRUDGE_CHAT_LINES: readonly string[] = [
  '...hmph. sure, whatever you say.',
  '...mrmph. i heard you, still pouting though.',
  '...uh-huh. not smiling yet.',
  '...maybe i will answer properly after a sorry.',
  '...hmph. bold of you to chat casually right now.',
  '...i am listening with one ear only.',
  '...still mad about the {pokeCount} pokes, by the way.',
  '...fine, fine... i guess that is mildly interesting.',
  '...glaring politely while you talk.',
  '...mhm. my cheek says no comment.',
  '...hmph. you owe me nicer manners.',
  '...i will consider forgiving you. maybe.',
  '...nodding stubbornly from behind my collar.',
  '...okay, fine, that was almost funny. still mad.',
  '...keeping my eyebrows serious while i listen.',
  '...you get half-answers until the truce.',
];

export const GRUDGE_IDLE_WHISPERS: readonly string[] = [
  '...hmph. still grumpy.',
  '...{pokeCount} pokes. unbelievable.',
  '...not looking over there.',
  '...even {prop} has better manners.',
  '...mrmph... cheek still tingling.',
  '...quiet sulking time.',
  '...waiting for a proper sorry.',
  '...hmph. paper clouds look annoyed too.',
  '...arms folded. mood sealed.',
  '...nobody pokes me {pokeCount} times for free.',
  '...grumble.',
  '...keeping an eye on that finger.',
  '...pout level: stubborn.',
  '...huffing softly toward the horizon.',
  '...maybe a gentle pat later... maybe.',
  '...still not turning around yet.',
];

// ============================================================================
// APOLOGY / MAKE-UP POOLS (High-grudge tsundere vs. soft forgiveness)
// ============================================================================
export const APOLOGY_HIGH_GRUDGE_LINES: readonly string[] = [
  '...hmph... fine. just be nicer to my cheeks.',
  '...okay. forgiven. mostly.',
  '...alright, truce. no more ambush pokes.',
  '...mm... fine, i cannot stay mad at you long.',
  '...hmph. i accept your apology, reluctantly.',
  '...okay... my pout is stepping down now.',
  '...you promise? alright. truce{nameTag}.',
  '...fine. i will stop counting the pokes.',
  '...mm... okay. apology tucked away safely.',
  '...alright, you are off the hook. barely.',
  '...sigh... alright. my cheeks accept peace.',
  '...fine... just ask nicely next time.',
  '...mm... okay, my smile might come back now.',
  '...truce sealed. keep those fingers friendly.',
];

export const APOLOGY_SOFT_LINES: readonly string[] = [
  '...oh, it is okay{nameTag}. truly.',
  '...mm, no worries. we are all good.',
  '...already forgiven. come sit by {prop}.',
  '...it is fine... my mood is soft again.',
  '...aww, no need to feel bad. truce.',
  '...okay... thank you for saying that.',
  '...all better now. promise.',
  '...mm... you are sweet when you say sorry.',
  '...no harm done at all. still glad you’re here.',
  '...soft smile again. we are totally fine.',
  '...all smoothed over{nameTag}.',
  '...okay, forgiven before you even finished.',
];

// ============================================================================
// FULL MOOD-SYNCED CHAT & CONTEXT POOLS (12–14 lines each across 8 mood families)
// ============================================================================
export const MOOD_SOFT_CONTENT_LINES: readonly string[] = [
  '...feeling soft and warm near {prop}{nameTag}.',
  '...everything in the clearing feels steady right now.',
  '...mm, the {tod} light sits gently on {prop}.',
  '...quiet and cozy... glad you are here{nameTag}.',
  '...i like this slow pace with you.',
  '...the {weather} makes the whole paper floor feel calm.',
  '...just breathing easy by {prop}.',
  '...warm thoughts, soft edges, good company.',
  '...it feels nice not to hurry at all.',
  '...my heart feels light today{nameTag}.',
  '...little peaceful pocket of time right here.',
  '...mhm... listening to you feels like warm tea.',
  '...still thinking softly about {memory}.',
  '...the air around {prop} feels kind.',
  '...nothing loud needed when today feels this calm.',
  '...gentle quiet sits nicely between us.',
  '...even my shadow looks relaxed right now.',
  '...glad we drifted into this easy hour.',
  '...resting my gaze on {prop} feels steady.',
];

export const MOOD_SHY_FLUSTERED_LINES: readonly string[] = [
  '...h-hey, don’t say things like that so casually.',
  '...mm... now my cheeks are warm again.',
  '...hiding halfway behind my collar right now.',
  '...you are going to make me forget my words{nameTag}.',
  '...oh... that was unexpectedly sweet.',
  '...m-mm... thank you. staring at my shoes now.',
  '...you always catch me off guard like that.',
  '...my ears feel a little pink, honestly.',
  '...too warm... looking over at {prop} for a second.',
  '...don’t look so closely, i am blushing.',
  '...okay, that actually made me smile a lot.',
  '...quietly flustered over here.',
  '...you really mean that{nameTag}?',
  '...mm... tucking that compliment somewhere safe.',
  '...my thoughts just tripped over each other.',
  '...please look at the sky for two seconds.',
  '...tiny shy hop happening inside my cloak.',
  '...i was not prepared for how sweet that sounded.',
  '...cheeks definitely betraying me right now.',
];

export const MOOD_PLAYFUL_SMUG_LINES: readonly string[] = [
  '...heh. careful, i can be sneaky too.',
  '...oh? bold claim from someone standing right there.',
  '...mhm, i already have a tiny plan.',
  '...watch closely, i am full of surprises.',
  '...heh... i knew you would say that{nameTag}.',
  '...bet i can beat you to {prop}.',
  '...tiny grin engaged. proceed carefully.',
  '...ooh, now you are speaking my language.',
  '...you think you can out-stubborn me? cute.',
  '...heh. my mischievous side just woke up.',
  '...alright, challenge quietly accepted.',
  '...i am only pretending to be innocent.',
  '...hehe... fair point, carry on.',
  '...careful or i will draw a mustache on the easel.',
  '...keeping one cheeky idea tucked in my sleeve.',
  '...oh, you walked right into that smirk.',
  '...tiny grin, big confidence.',
  '...heh. score one for the short cloak.',
  '...don’t blink, i might pull a clever move.',
];

export const MOOD_CURIOUS_PONDER_LINES: readonly string[] = [
  '...hm? tell me the quiet part too.',
  '...ooh, now my head is tilting.',
  '...wait—really? how does that work?',
  '...i was just wondering about {prop}, actually.',
  '...hmm... let me turn that over in my head.',
  '...curious. what happened right after?',
  '...that connects a little to {memory}, doesn’t it?',
  '...watching {prop} and listening at the same time.',
  '...wait, say that again? i like how it sounds.',
  '...mm... there is a tiny puzzle hidden in that.',
  '...i wonder what the sky thinks about it.',
  '...interesting... keep going{nameTag}.',
  '...my eyebrows just did a thinking thing.',
  '...let me peek closer at that idea.',
  '...huh—i never looked at it from that side.',
  '...wait, pause there. that part sounds neat.',
  '...my mind is tracing soft circles around that.',
  '...tell me more before the thought floats off.',
  '...small question growing bigger by the second.',
];

export const MOOD_SLEEPY_DREAMY_LINES: readonly string[] = [
  '...mm... eyelids feeling softly heavy.',
  '...everything turns slower in the {tod} air.',
  '...half-listening, half-drifting past {prop}.',
  '...yawn... the clouds look like folded pillows.',
  '...quiet lantern glow makes me drowsy.',
  '...my thoughts are walking in wool socks.',
  '...stay quiet with me for a minute{nameTag}.',
  '...soft {weather}... almost like a lullaby.',
  '...dreaming a little with my eyes open.',
  '...mhm... cozy and half asleep.',
  '...the paper meadow hums when it gets late.',
  '...slow blink... still right here.',
  '...even {prop} looks ready for a nap.',
  '...drifting softly... keep your voice gentle.',
  '...tucking a tiny yawn behind my puff hand.',
  '...warm fog creeping around my thoughts.',
  '...softest kind of sleepy stillness.',
  '...counting quiet breaths instead of clouds.',
  '...leaning gently into the slow {tod} hush.',
];

export const MOOD_WISTFUL_LONELY_LINES: readonly string[] = [
  '...the clearing felt extra wide before you spoke.',
  '...mm... sitting beside you helps a lot{nameTag}.',
  '...sometimes the {weather} sounds a little lonely.',
  '...i kept remembering {memory} while it was quiet.',
  '...hey... don’t wander off too fast, okay?',
  '...a little overcast in my head, softer now.',
  '...it is nicer when there are two shadows by {prop}.',
  '...some days feel like faint pencil lines.',
  '...thank you for checking in on me{nameTag}.',
  '...quiet heart, just glad you stayed.',
  '...the wind chime sounded extra distant earlier.',
  '...sit with me a minute? no need to fix anything.',
  '...my mood feels a bit grey-blue, but warmer now.',
  '...it is good to hear your voice again.',
  '...holding on to the soft parts of this hour.',
  '...the quiet stretches further when i’m alone.',
  '...your voice makes the edges feel closer.',
  '...keeping a gentle candle lit in my head.',
  '...funny how warmth returns with just one sentence.',
];

export const MOOD_PROUD_JOY_LINES: readonly string[] = [
  '...heh, nailed it. did you see that?',
  '...look at us, actually pretty clever.',
  '...proud tiny puff of victory.',
  '...oh! that turned out even better than i hoped.',
  '...my heart just did a neat little hop{nameTag}.',
  '...yes! gold star for the paper clearing.',
  '...beaming quietly over here by {prop}.',
  '...that felt genuinely great.',
  '...even the butterflies seemed impressed.',
  '...ooh, let us remember this moment.',
  '...small triumph, big warm grin.',
  '...we make a pretty good team{nameTag}.',
  '...might do a tiny victory bounce later.',
  '...everything lined up so nicely just now.',
  '...cheeks aching a little from smiling.',
  '...glad we got to see that together.',
  '...sparkly feeling from head to boots.',
];

export const MOOD_AWKWARD_CONFUSED_LINES: readonly string[] = [
  '...uh—wait, my brain just tangled its shoelaces.',
  '...oop. that did not come out how i pictured.',
  '...hmm? i think i missed a step somewhere.',
  '...slightly confused, still trying my best.',
  '...wait, rewind two seconds for me?',
  '...awkward little blink... say that once more?',
  '...my thoughts bumped into {prop} on the way out.',
  '...oh—did i read that sideways?',
  '...mild paper-brain static. give me a beat.',
  '...huh. that is a new puzzle.',
  '...oops... pretending that was totally intentional.',
  '...head tilt at maximum angle right now.',
  '...wait, hold on—both ideas collided.',
  '...squinting slightly at the middle of that sentence.',
  '...give my thoughts one gentle shuffle.',
  '...yep, definitely tilted my head too far.',
  '...trying to un-knot that question slowly.',
];

// ============================================================================
// AMBIENT IDLE WHISPERS BY MOOD FAMILY (24+ lines, short quiet poetic murmurs)
// ============================================================================
export const AMBIENT_WHISPERS_BY_MOOD: Record<
  'calm' | 'curious' | 'warm' | 'playful' | 'wistful' | 'sleepy' | 'grudge',
  readonly string[]
> = {
  calm: [
    '...still here.',
    '...warm paper light.',
    '...quiet around {prop}.',
    '...soft {weather} today.',
    '...the clearing breathes slow.',
    '...gentle breeze on the fence.',
    '...calm shadows resting flat.',
    '...easy quiet hour.',
  ],
  curious: [
    '...what is over by {prop}?',
    '...tiny shadow moved.',
    '...wonder what that sound was.',
    '...watching the {weather} drift.',
    '...huh... interesting angle.',
    '...a butterfly nearly landed.',
    '...peeking past the corner.',
    '...something tiny glinted once.',
  ],
  warm: [
    '...still feels cozy.',
    '...nice and steady here.',
    '...soft mood lingering.',
    '...the lantern feels friendly.',
    '...warm little afternoon.',
    '...glad we have this spot.',
    '...heart sitting gently warm.',
    '...like sun on my collar.',
  ],
  playful: [
    '...heh. quiet scheme brewing.',
    '...wondering if the ball wants to roll.',
    '...feeling a tiny bit sneaky.',
    '...bet the carousel spins faster.',
    '...mischief levels: manageable.',
    '...smug little breeze.',
    '...tiny grin hiding behind my bangs.',
    '...ready for a silly game.',
  ],
  wistful: [
    '...the meadow feels wide.',
    '...faint pencil clouds.',
    '...quiet echo by {prop}.',
    '...remembering {memory}...',
    '...soft grey light.',
    '...wind chime sounds far away.',
    '...watching the far pale edge.',
    '...holding a quiet thought.',
  ],
  sleepy: [
    '...soft eyelids.',
    '...slow {tod} quiet.',
    '...almost nap weather.',
    '...yawn... paper pillow.',
    '...everything moving gently.',
    '...sleepy lantern hum.',
    '...slow blinking by {prop}.',
    '...cozy enough to doze.',
  ],
  grudge: GRUDGE_IDLE_WHISPERS,
};

// ============================================================================
// ATOMIC BUNDLE PICKERS (Face + Hands + Emote + Voice Mood + Words Locked 100%)
// ============================================================================

export function pickPokeDialogueBundle(
  tier: PokeEscalationTier,
  pokeCount: number,
  ctx?: Omit<DialogueWeaveContext, 'pokeCount'>,
): AtomicDialogueBundle {
  const fullCtx: DialogueWeaveContext = { ...ctx, pokeCount };
  if (tier === 1) {
    return {
      text: pickFreshFromPool(POKE_TIER_1_LINES, fullCtx),
      mood: 'surprised',
      expression: 'startled_pinprick',
      secondaryTint: null,
      posture: 'hands_startled_flinch',
      emoteCue: 'exclaim',
      gesture: 'hop',
      heartsAllowed: false,
      lingeringCategory: 'neutral',
    };
  }
  if (tier === 2) {
    return {
      text: pickFreshFromPool(POKE_TIER_2_LINES, fullCtx),
      mood: 'annoyed',
      expression: 'pouty_cheeks',
      secondaryTint: null,
      posture: 'hands_hips_pout',
      emoteCue: 'anger',
      gesture: 'shrug',
      heartsAllowed: false,
      lingeringCategory: 'grudge',
    };
  }
  if (tier === 3) {
    return {
      text: pickFreshFromPool(POKE_TIER_3_LINES, fullCtx),
      mood: 'annoyed',
      expression: 'huffy_glare',
      secondaryTint: 'pouty_cheeks',
      posture: 'hands_hips_pout',
      emoteCue: 'anger',
      gesture: 'shrug',
      heartsAllowed: false,
      lingeringCategory: 'grudge',
    };
  }
  const useGloomy = pokeCount >= 11 && pokeCount % 2 === 1;
  return {
    text: pickFreshFromPool(POKE_TIER_4_LINES, fullCtx),
    mood: 'annoyed',
    expression: useGloomy ? 'gloomy_shadow' : 'tsundere_avert',
    secondaryTint: 'huffy_glare',
    posture: 'hands_tsundere_turn',
    emoteCue: 'anger',
    gesture: 'shrug',
    heartsAllowed: false,
    lingeringCategory: 'grudge',
  };
}

export function pickCaressDialogueBundle(params: {
  resisted: boolean;
  reconciled: boolean;
  acutePreset: MiExpressionPresetId;
  handPose: MiHandPoseId;
  pokeCount: number;
  ctx?: DialogueWeaveContext;
}): AtomicDialogueBundle {
  const fullCtx: DialogueWeaveContext = { ...params.ctx, pokeCount: params.pokeCount };
  if (params.resisted) {
    return {
      text: pickFreshFromPool(CARESS_GRUDGE_RESIST_LINES, fullCtx),
      mood: 'annoyed',
      expression: 'tsundere_avert',
      secondaryTint: 'shy_avert',
      posture: 'hands_tsundere_turn',
      emoteCue: 'none',
      gesture: 'tilt',
      heartsAllowed: false,
      lingeringCategory: 'grudge',
    };
  }
  if (params.reconciled) {
    return {
      text: pickFreshFromPool(CARESS_RECONCILE_LINES, fullCtx),
      mood: 'happy',
      expression: params.acutePreset,
      secondaryTint: 'soft_content',
      posture: params.handPose,
      emoteCue: 'heart',
      gesture: 'tilt',
      heartsAllowed: true,
      lingeringCategory: 'warm',
    };
  }
  const isSleepy = params.acutePreset === 'sleepy_heavy';
  return {
    text: pickFreshFromPool(CARESS_WARM_LINES, fullCtx),
    mood: isSleepy ? 'sleepy' : 'happy',
    expression: params.acutePreset,
    secondaryTint: params.acutePreset === 'flustered_blush' ? 'shy_avert' : null,
    posture: params.handPose,
    emoteCue: 'heart',
    gesture: 'tilt',
    heartsAllowed: true,
    lingeringCategory: isSleepy ? 'sleepy' : 'warm',
  };
}

export function pickGrudgeChatBundle(
  kind: 'greeting' | 'status' | 'general',
  grudgeScore: number,
  pokeCount: number,
  ctx?: DialogueWeaveContext,
): AtomicDialogueBundle {
  const fullCtx: DialogueWeaveContext = { ...ctx, pokeCount };
  const pool =
    kind === 'greeting'
      ? GRUDGE_GREETING_LINES
      : kind === 'status'
        ? GRUDGE_STATUS_LINES
        : GRUDGE_CHAT_LINES;
  const expr: MiExpressionPresetId =
    grudgeScore >= 0.72
      ? 'tsundere_avert'
      : grudgeScore >= 0.48
        ? 'huffy_glare'
        : 'pouty_cheeks';
  const posture: MiHandPoseId =
    grudgeScore >= 0.72 ? 'hands_tsundere_turn' : 'hands_hips_pout';

  return {
    text: pickFreshFromPool(pool, fullCtx),
    mood: 'annoyed',
    expression: expr,
    secondaryTint: grudgeScore >= 0.72 ? 'huffy_glare' : null,
    posture,
    emoteCue: 'none',
    gesture: 'shrug',
    heartsAllowed: false,
    lingeringCategory: 'grudge',
  };
}

export function pickApologyForgiveBundle(
  previousGrudge: number,
  fullyForgiven: boolean,
  ctx?: DialogueWeaveContext,
): AtomicDialogueBundle {
  const wasHigh = previousGrudge >= 0.35;
  const text = pickFreshFromPool(
    wasHigh ? APOLOGY_HIGH_GRUDGE_LINES : APOLOGY_SOFT_LINES,
    ctx,
  );
  return {
    text,
    mood: fullyForgiven ? 'happy' : 'curious',
    expression: fullyForgiven ? 'shy_avert' : 'soft_content',
    secondaryTint: wasHigh ? 'pouty_cheeks' : 'gentle_smile',
    posture: 'hands_shy_fidget',
    emoteCue: 'none',
    gesture: 'tilt',
    heartsAllowed: false,
    lingeringCategory: fullyForgiven ? 'warm' : 'shy',
  };
}

export function pickMoodChatBundle(
  family:
    | 'soft_content'
    | 'shy_flustered'
    | 'playful_smug'
    | 'curious_ponder'
    | 'sleepy_dreamy'
    | 'wistful_lonely'
    | 'proud_joy'
    | 'awkward_confused',
  ctx?: DialogueWeaveContext,
): AtomicDialogueBundle {
  switch (family) {
    case 'soft_content':
      return {
        text: pickFreshFromPool(MOOD_SOFT_CONTENT_LINES, ctx),
        mood: 'happy',
        expression: 'soft_content',
        secondaryTint: 'gentle_smile',
        posture: 'hands_rest',
        emoteCue: 'none',
        gesture: 'tilt',
        heartsAllowed: false,
        lingeringCategory: 'warm',
      };
    case 'shy_flustered':
      return {
        text: pickFreshFromPool(MOOD_SHY_FLUSTERED_LINES, ctx),
        mood: 'happy',
        expression: 'flustered_blush',
        secondaryTint: 'shy_avert',
        posture: 'hands_shy_fidget',
        emoteCue: 'none',
        gesture: 'tilt',
        heartsAllowed: false,
        lingeringCategory: 'shy',
      };
    case 'playful_smug':
      return {
        text: pickFreshFromPool(MOOD_PLAYFUL_SMUG_LINES, ctx),
        mood: 'smug',
        expression: 'smug_cat',
        secondaryTint: 'playful_spark',
        posture: 'hands_scheming_rub',
        emoteCue: 'sparkle',
        gesture: 'spin',
        heartsAllowed: false,
        lingeringCategory: 'playful',
      };
    case 'curious_ponder':
      return {
        text: pickFreshFromPool(MOOD_CURIOUS_PONDER_LINES, ctx),
        mood: 'curious',
        expression: 'curious_headtilt',
        secondaryTint: 'pondering_hmm',
        posture: 'hands_chin_think',
        emoteCue: 'question',
        gesture: 'tilt',
        heartsAllowed: false,
        lingeringCategory: 'curious',
      };
    case 'sleepy_dreamy':
      return {
        text: pickFreshFromPool(MOOD_SLEEPY_DREAMY_LINES, ctx),
        mood: 'sleepy',
        expression: 'sleepy_heavy',
        secondaryTint: 'daydreaming',
        posture: 'hands_yawn_rub',
        emoteCue: 'ellipsis',
        gesture: 'tilt',
        heartsAllowed: false,
        lingeringCategory: 'sleepy',
      };
    case 'wistful_lonely':
      return {
        text: pickFreshFromPool(MOOD_WISTFUL_LONELY_LINES, ctx),
        mood: 'sad',
        expression: 'lonely_wistful',
        secondaryTint: null,
        posture: 'hands_wistful_clutch',
        emoteCue: 'ellipsis',
        gesture: 'tilt',
        heartsAllowed: false,
        lingeringCategory: 'wistful',
      };
    case 'proud_joy':
      return {
        text: pickFreshFromPool(MOOD_PROUD_JOY_LINES, ctx),
        mood: 'happy',
        expression: 'proud_puff',
        secondaryTint: 'beaming_joy',
        posture: 'hands_happy_clap',
        emoteCue: 'sparkle',
        gesture: 'hop',
        heartsAllowed: false,
        lingeringCategory: 'warm',
      };
    case 'awkward_confused':
    default:
      return {
        text: pickFreshFromPool(MOOD_AWKWARD_CONFUSED_LINES, ctx),
        mood: 'confused',
        expression: 'awkward_sweat',
        secondaryTint: 'confused_tilt',
        posture: 'hands_shrug_idk',
        emoteCue: 'question',
        gesture: 'shrug',
        heartsAllowed: false,
        lingeringCategory: 'curious',
      };
  }
}

export function pickAmbientWhisperBundle(
  lingeringCategory: LingeringCategory,
  grudgeScore: number,
  pokeCount: number,
  ctx?: DialogueWeaveContext,
): AtomicDialogueBundle {
  const fullCtx: DialogueWeaveContext = { ...ctx, pokeCount };
  if (grudgeScore >= 0.35) {
    return {
      text: pickFreshFromPool(AMBIENT_WHISPERS_BY_MOOD.grudge, fullCtx),
      mood: 'annoyed',
      expression: grudgeScore >= 0.7 ? 'tsundere_avert' : 'pouty_cheeks',
      secondaryTint: null,
      posture: grudgeScore >= 0.7 ? 'hands_tsundere_turn' : 'hands_hips_pout',
      emoteCue: 'none',
      gesture: 'none',
      heartsAllowed: false,
      lingeringCategory: 'grudge',
    };
  }

  const key =
    lingeringCategory === 'warm' || lingeringCategory === 'shy'
      ? 'warm'
      : lingeringCategory === 'playful'
        ? 'playful'
        : lingeringCategory === 'wistful'
          ? 'wistful'
          : lingeringCategory === 'sleepy'
            ? 'sleepy'
            : lingeringCategory === 'curious'
              ? 'curious'
              : 'calm';

  const moodMap: Record<typeof key, { mood: CompanionMood; expr: MiExpressionPresetId }> = {
    calm: { mood: 'neutral', expr: 'neutral' },
    curious: { mood: 'curious', expr: 'curious_headtilt' },
    warm: { mood: 'happy', expr: 'soft_content' },
    playful: { mood: 'smug', expr: 'smug_cat' },
    wistful: { mood: 'sad', expr: 'lonely_wistful' },
    sleepy: { mood: 'sleepy', expr: 'sleepy_heavy' },
  };
  const m = moodMap[key];

  return {
    text: pickFreshFromPool(AMBIENT_WHISPERS_BY_MOOD[key], fullCtx),
    mood: m.mood,
    expression: m.expr,
    secondaryTint: null,
    posture: 'hands_rest',
    emoteCue: 'none',
    gesture: 'none',
    heartsAllowed: false,
    lingeringCategory,
  };
}

/**
 * Total count of distinct templates across all dialogue pools (for test verification).
 */
export function getTotalDialogueTemplateCount(): number {
  return (
    POKE_TIER_1_LINES.length +
    POKE_TIER_2_LINES.length +
    POKE_TIER_3_LINES.length +
    POKE_TIER_4_LINES.length +
    CARESS_GRUDGE_RESIST_LINES.length +
    CARESS_RECONCILE_LINES.length +
    CARESS_WARM_LINES.length +
    GRUDGE_GREETING_LINES.length +
    GRUDGE_STATUS_LINES.length +
    GRUDGE_CHAT_LINES.length +
    GRUDGE_IDLE_WHISPERS.length +
    APOLOGY_HIGH_GRUDGE_LINES.length +
    APOLOGY_SOFT_LINES.length +
    MOOD_SOFT_CONTENT_LINES.length +
    MOOD_SHY_FLUSTERED_LINES.length +
    MOOD_PLAYFUL_SMUG_LINES.length +
    MOOD_CURIOUS_PONDER_LINES.length +
    MOOD_SLEEPY_DREAMY_LINES.length +
    MOOD_WISTFUL_LONELY_LINES.length +
    MOOD_PROUD_JOY_LINES.length +
    MOOD_AWKWARD_CONFUSED_LINES.length +
    AMBIENT_WHISPERS_BY_MOOD.calm.length +
    AMBIENT_WHISPERS_BY_MOOD.curious.length +
    AMBIENT_WHISPERS_BY_MOOD.warm.length +
    AMBIENT_WHISPERS_BY_MOOD.playful.length +
    AMBIENT_WHISPERS_BY_MOOD.wistful.length +
    AMBIENT_WHISPERS_BY_MOOD.sleepy.length
  );
}
