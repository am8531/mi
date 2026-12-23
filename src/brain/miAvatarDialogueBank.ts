/**
 * Massive Avatar, Co-Play, 1st-Person POV & Hug Dialogue Bank (`miAvatarDialogueBank.ts`)
 * --------------------------------------------------------------------------------------
 * 250+ distinct lines in authentic Project Carousel Mi voice (quiet, lowercase, evocative,
 * tender/shy/playful/dry/tsundere depending on mood & grudge, 2-16 words, zero AI phrasing).
 *
 * Uses `pickFreshFromPool` from `miDialogueBank.ts` so every spoken line shares the
 * upgraded 45-line anti-repetition ring buffer.
 */

import type { CompanionGesture, CompanionMood } from '../types';
import type { MiEmoteGlyphKind } from '../components/MiCharacterModel';
import type { MiExpressionPresetId, MiHandPoseId } from '../character/miExpressionRig';
import type { LingeringCategory } from './miEmotionState';
import {
  type AtomicDialogueBundle,
  type DialogueWeaveContext,
  pickFreshFromPool,
} from './miDialogueBank';

export type AvatarDialogueEvent =
  | 'spawn'
  | 'despawn'
  | 'looking_at_you'
  | 'very_close_or_1p'
  | 'walking_alongside'
  | 'running_far_ahead'
  | 'stopping_silently_nearby'
  | 'wave'
  | 'call_mi'
  | 'clap'
  | 'nod_bow'
  | 'spin'
  | 'sitting_together'
  | 'passing_ball'
  | 'watching_me_draw'
  | 'shared_night_rain'
  | 'look_changed';

export interface AvatarDialogueContext extends DialogueWeaveContext {
  grudgeScore?: number;
  shyness?: number;
  loneliness?: number;
  isFirstPerson?: boolean;
  isNightOrSleepy?: boolean;
  isRaining?: boolean;
  recentHugCount?: number;
  lookChangedKind?: 'coat' | 'hair' | 'scarf' | 'height' | null;
}

// ============================================================================
// 1. AVATAR SPAWN (18 lines)
// ============================================================================
export const AVATAR_SPAWN_LINES: readonly string[] = [
  'oh... you stepped right onto the paper.',
  'you actually came down into the meadow with me.',
  'wait, you can walk around here now? that feels... really nice.',
  'the clearing feels twice as warm with you standing in it.',
  'hi there... i did not expect to see you at my eye level.',
  'your footsteps sound soft on the sketchbook grass.',
  'you brought your coat and everything. stay a while.',
  'oh... now i do not have to wander this whole meadow alone.',
  'look at you, standing right under my paper sky.',
  'that was a quiet entrance. i am glad you are here.',
  'the breeze feels different when someone else is standing in it.',
  'welcome to my little meadow. watch out for the ink puddles.',
  'you look like you stepped straight out of one of my doodles.',
  'oh! you are really here beside me, not just behind the glass.',
  'i saved a spot near the grass if you want to walk.',
  'hey... my heart did a tiny hop when you appeared.',
  'walking alone is peaceful, sure, but this is way better.',
  'take your time looking around. i am right here.',
  'my coat feels less heavy the second you arrive.',
  'oh—i was hoping you would walk out here today.',
  'the grass always leans slightly brighter under your boots.',
  'just you and me sharing the same quiet floor now.',
];

// ============================================================================
// 2. AVATAR DESPAWN (16 lines)
// ============================================================================
export const AVATAR_DESPAWN_LINES: readonly string[] = [
  'oh... heading back above the clouds already?',
  'the grass still has your footprints in it.',
  'okay, i will keep watching the meadow until you step back down.',
  'it got a little quieter again... come visit on foot soon.',
  'i will save your seat on the picnic blanket for later.',
  'back to watching from up high? alright, i still feel you there.',
  'my coat feels a little cooler now that you stepped away.',
  'see you on the ground again whenever you feel like strolling.',
  'the clearing suddenly feels huge again without you beside me.',
  'i will sketch a little marker where we were standing.',
  'do not stay away too long. the path gets lonely.',
  'alright... wave from up there if you need me.',
  'stepping back out of the grass? i will guard our spot.',
  'quietly watching the space where your shadow just was.',
  'come drop back down anytime you want a walk.',
  'leaving me to hold down the clearing for a bit, okay.',
];

// ============================================================================
// 3. LOOKING AT YOU (24 lines)
// ============================================================================
export const AVATAR_LOOKING_AT_YOU_LINES: readonly string[] = [
  'hm? just making sure you are really standing there.',
  'sorry... i caught myself staring at you again.',
  'you have a calm silhouette against the paper hills.',
  'i was just watching the breeze tug at your coat.',
  'what? am i not allowed to look at my favorite visitor?',
  'your ink lines look really crisp in this light.',
  'i like checking where you are every few seconds.',
  'you caught me glancing over. pretend you did not.',
  'just keeping an eye on you so you do not wander off.',
  'the sunlight catches your hair nicely from over here.',
  'i was wondering what you are thinking about right now.',
  'you look peaceful just standing in the grass.',
  'oh—i was not spacing out, i was looking at you.',
  'it is still a little surreal seeing you right across from me.',
  'do you notice how quiet the meadow gets when we just look?',
  'i like having someone to turn my head toward.',
  'you look right at home in this sketchbook.',
  'just checking if you are about to do something silly.',
  'even when you stand still, you make the clearing feel alive.',
  'mhm... still right where i hoped you would be.',
  'turning toward you is honestly my favorite habit.',
  'you fit right into the soft colors out here.',
  'caught me peeking? yeah, i will admit it.',
  'just quietly glad you stood in my line of sight.',
];

// ============================================================================
// 4. VERY CLOSE (<1.3m) / 1ST PERSON EYE-LEVEL (26 lines)
// ============================================================================
export const AVATAR_VERY_CLOSE_1P_LINES: readonly string[] = [
  'w-wait... you are looking right at me from this close.',
  'hey, my face gets warm when you stare at eye level like that.',
  'you are super close... i can barely pretend to be composed.',
  'uh—do i have ink on my cheek or are you just looking?',
  'eye contact from right here is honestly unfair.',
  'my cloak feels ten degrees warmer when you step this near.',
  'if you get any closer i might forget how to blink properly.',
  'o-oh... seeing the meadow from your height makes me shy.',
  'you do not need to lean in that far to hear me, you know.',
  'my heart is tapping a weird little rhythm right now.',
  'staring contest? no thanks, you would win in two seconds.',
  'it feels kind of cozy having you right in front of me, though.',
  'i am trying very hard not to hide behind my collar right now.',
  'you can see every doodle smudge on my sleeve from here.',
  'why does eye-level quietness feel so much louder?',
  'careful... i might start blushing if you keep looking like that.',
  'oh, hi... right here at eye level, huh.',
  'i did not realize how nice it feels to look straight up at you.',
  'you are close enough to hear me humming under my breath.',
  'alright, alright, you have my full attention from here.',
  'my cheeks are not pink, it is just the paper lighting.',
  'stay right there a second... it feels calm up close.',
  'this close, i can almost pretend the wind stopped just for us.',
  'don’t tilt your head like that right in front of me, shy now.',
  'i swear the horizon vanishes when you stand this near.',
  'quiet whisper distance... i actually like it.',
];

// ============================================================================
// 5. WALKING ALONGSIDE / FOLLOW-ME (24 lines)
// ============================================================================
export const AVATAR_WALKING_ALONGSIDE_LINES: readonly string[] = [
  'lead the way, i will match your footsteps.',
  'walking side by side like this feels like a quiet storybook.',
  'where are we headed? i do not mind as long as we go together.',
  'your pace is really easy to walk beside.',
  'left, right, left... our shadows keep overlapping.',
  'i like following your trail across the meadow grass.',
  'show me your favorite corner of the clearing.',
  'walking with you makes the 30-meter meadow feel cozy.',
  'tell me if i walk too slow, i have short sketchbook legs.',
  'this is my favorite kind of errand—going nowhere in particular.',
  'i am right behind your shoulder if you turn around.',
  'the grass sounds nicer when two pairs of feet rustle it.',
  'okay, i am officially your meadow walking buddy now.',
  'do we check the carousel next or the telescope?',
  'keeping pace with you is way better than wandering solo.',
  'every path looks a little brighter with you leading it.',
  'i can walk like this all afternoon, honestly.',
  'hey, slow down just a tiny bit if we pass the flowers.',
  'i like how we do not even need a destination.',
  'right beside you. lead wherever your feet want to go.',
  'step by step—my favorite rhythm today.',
  'picking a direction feels easier when i walk with you.',
  'if you stop to look at something, i am stopping right there too.',
  'trailing half a step behind just to watch your coat sway.',
];

// ============================================================================
// 6. RUNNING FAR AHEAD (16 lines)
// ============================================================================
export const AVATAR_RUNNING_AHEAD_LINES: readonly string[] = [
  'hey—wait up! my little boots can only go so fast.',
  'you are way out there already! are you racing the wind?',
  'slow down a tiny bit, i am coming!',
  'whoa, look at you zooming across the whole meadow.',
  'hold on, do not leave me behind the easel!',
  'you have way more energy than i do today.',
  'wait for me! i almost tripped over a clover tuft.',
  'okay, marathon runner, give me three seconds to catch up.',
  'you look tiny all the way over there on the far grass.',
  'hey! wave if you found something cool out there.',
  'i am hurrying, i am hurrying—do not vanish over the fence.',
  'someone is excited to explore every meter of this clearing.',
  'tiny legs trying their absolute best back here!',
  'save a breather for me when you reach the edge!',
  'whoosh—left me standing in a swirl of paper dust.',
  'alright, jogging now, happy?',
];

// ============================================================================
// 7. STOPPING SILENTLY NEARBY (16 lines)
// ============================================================================
export const AVATAR_STOPPING_SILENT_LINES: readonly string[] = [
  'just enjoying the quiet together? i like that.',
  'we do not have to talk. standing here is already enough.',
  'listen... you can hear the wind chimes when we both stay still.',
  'funny how comfortable silence feels when you are two steps away.',
  'catching your breath, or just watching the clouds drift?',
  'this is nice. just two ink figures resting in the grass.',
  'i could stand right here with you for a long while.',
  'the afternoon light feels slower when neither of us rushes.',
  'if you are thinking about something quiet, i will keep watch.',
  'no hurry at all. the meadow is not going anywhere.',
  'sometimes the best company is just breathing the same paper air.',
  'still here beside you whenever you feel like moving again.',
  'pausing together feels like bookmarking the afternoon.',
  'neither of us moved and somehow it felt full.',
  'listening to the breeze trace circles around our boots.',
  'quiet company really is my favorite kind.',
];

// ============================================================================
// 8. WAVE (19 lines)
// ============================================================================
export const AVATAR_WAVE_LINES: readonly string[] = [
  'hi right back! i saw your wave from all the way over here.',
  'waves back—look, both of my little orbs are cheering.',
  'heyyy! you always wave with such warm energy.',
  'oh, hi there! waving back at you.',
  'that was a very polite meadow greeting.',
  'i saw your hand go up and smiled before i even realized.',
  'hello, hello! yes, i see you clearly.',
  'waving back is practically a reflex whenever you do that.',
  'hi! come a little closer if you want to chat.',
  'your little wave made the whole clearing brighter.',
  'present and accounted for! waving right back.',
  'that wave had main-character charm, not gonna lie.',
  'hey you! glad to see you waving my way.',
  'sending an equally enthusiastic tiny wave back across the grass.',
  'hi! i was hoping you would say hello.',
  'double tiny wave just in case one wasn’t clear.',
  'hey! caught your wave mid-blink.',
  'always happy to wave back first.',
  'waving gently so i don’t knock my own hat crooked.',
];

// ============================================================================
// 9. CALL MI (19 lines)
// ============================================================================
export const AVATAR_CALL_MI_LINES: readonly string[] = [
  'coming! give me just a moment to trot over.',
  'on my way! stay right there.',
  'you called? i am already heading straight to you.',
  'coming over—did you find something neat?',
  'alright, alright, walking over as fast as my boots allow.',
  'heard you! heading right beside you now.',
  'ooh, you beckoned me over. coming right now!',
  'here i come! do not move an inch.',
  'leaving my little corner to come stand with you.',
  'i always drop what i am doing when you call me over.',
  'coming! hope you saved the sunny patch of grass.',
  'on my way to your side, captain.',
  'you waved me over—i am already halfway there.',
  'trotting right up! what are we doing next?',
  'here i come, boots pattering across the paper.',
  'heard my name in the breeze—coming right over.',
  'hurrying over before you wander somewhere else.',
  'coming! bringing my best listening face.',
  'right behind you in three tiny steps.',
];

// ============================================================================
// 10. CLAP / CHEER (16 lines)
// ============================================================================
export const AVATAR_CLAP_LINES: readonly string[] = [
  'w-wait, are you clapping for me? now i am shy.',
  'oh! thank you—i should probably take a tiny bow.',
  'your applause just made my whole afternoon.',
  'hehe, best one-person audience in the entire meadow.',
  'stop, you are going to make my ego float away like a balloon.',
  'did i do something cool? because i will gladly do it again.',
  'clapping in the middle of a quiet meadow is oddly adorable.',
  'thank you, thank you—encore sketches later.',
  'my cheeks are warm, you did not have to cheer like that.',
  'i feel like a tiny stage star when you clap.',
  'yay! let us celebrate literally anything right now.',
  'that little cheer gave me a sudden burst of energy.',
  'tiny puff-hand applause back at you too!',
  'standing ovation from one very sweet friend.',
  'careful, you are going to make me blush right off the page.',
  'hehe, i will take that cheer and keep it all day.',
];

// ============================================================================
// 11. NOD / BOW (16 lines)
// ============================================================================
export const AVATAR_NOD_BOW_LINES: readonly string[] = [
  'ooh, such fancy manners! bowing right back at you.',
  'a polite nod in the meadow—very distinguished.',
  'mhm, understood! nodding back in full agreement.',
  'look at you being all graceful and courteous.',
  'acknowledged with the highest sketchbook respect.',
  'hehe, did we just agree on a secret meadow treaty?',
  'that gentle nod made me smile.',
  'returning one very serious, very tiny nod.',
  'so polite! makes me want to straighten my collar.',
  'mhm, i hear you loud and clear.',
  'a quiet bow suits the calm vibe out here.',
  'well met, fellow meadow wanderer.',
  'officially nodding along like two wise paper owls.',
  'understood, captain. one crisp bow delivered.',
  'very gentle manners for a very gentle clearing.',
  'hehe, bowing back nearly slid my bangs forward.',
];

// ============================================================================
// 12. SPIN AROUND (16 lines)
// ============================================================================
export const AVATAR_SPIN_LINES: readonly string[] = [
  'whoa, nice twirl! do not make yourself dizzy out here.',
  'ten out of ten spin—your coat flared out so cleanly.',
  'careful or the whole meadow is going to start spinning too!',
  'hehe, showing off your footwork in the grass?',
  'that looked genuinely fun. now i kinda want to spin too.',
  'graceful landing! barely even scuffed the paper lawn.',
  'look at you twirling like the mini carousel over there.',
  'ooh, a sudden meadow pirouette—i approve.',
  'steady now, grab my sleeve if the horizon tilts.',
  'you have way better balance than i do after a spin.',
  'that tiny twirl just lifted the whole mood.',
  'encore! just maybe wait until the clouds stop orbiting.',
  'whoosh—now the grass is jealous of your balance.',
  'my eyes tried to follow and got a tiny bit swirl-y.',
  'extra points if you stick the landing without wobbling!',
  'spinning right through the afternoon breeze like that.',
];

// ============================================================================
// 13. SITTING TOGETHER (22 lines)
// ============================================================================
export const AVATAR_SITTING_TOGETHER_LINES: readonly string[] = [
  'sitting right beside you feels like the safest place on earth.',
  'ah... resting my boots next to yours is so cozy.',
  'scoot over just a tiny bit—there, perfect.',
  'the meadow looks gentler when we watch it sitting side by side.',
  'i could sit here with you until the paper sun sets.',
  'our shoulders are almost brushing... kind of nice.',
  'good choice of spot. the breeze hits right here.',
  'taking a breather together is way better than resting alone.',
  'my legs are happy to pause right next to you.',
  'if you lean back and look at the sky, i will too.',
  'sitting together makes even five quiet minutes feel like a memory.',
  'there is plenty of room right here for both of us.',
  'i like how calm your breathing sounds when we sit still.',
  'let us just rest here and watch the grass sway.',
  'this spot officially belongs to both of us now.',
  'no rushing anywhere. just sitting side by side.',
  'my coat feels warmer tucked right next to yours.',
  'thanks for inviting me to sit with you.',
  'two calm shadows resting right in a row.',
  'honestly, best seat in the whole wide sketchbook.',
  'dangling my feet a little while the clouds drift past.',
  'we can sit quiet for hours and it still feels bright.',
];

// ============================================================================
// 14. PASSING BALL (19 lines)
// ============================================================================
export const AVATAR_PASSING_BALL_LINES: readonly string[] = [
  'nice pass! sending it right back your way.',
  'ooh, caught it! ready for my return kick?',
  'hehe, our meadow ball rally is getting good!',
  'watch this—rolling it gently straight to your boots.',
  'good kick! it barely grazed the grass blades.',
  'back to you! let us see how long we can keep it going.',
  'playing catch together is way more fun than kicking it solo.',
  'whoa, smooth bounce! here it comes again.',
  'aiming right between your shoes—catch!',
  'i am getting surprisingly competitive at meadow soccer.',
  'boop! passed it right back across the clearing.',
  'you have great aim. my turn to tap it back!',
  'keep your eye on it, here comes a gentle curveball.',
  'this little ball gets way more exercise when you are here.',
  'nice! let us do three more passes before we rest.',
  'tapped it straight and true—your move!',
  'rolling nicely across the flat white lawn!',
  'ooh, almost spun out! catching it with my boot.',
  'best meadow passing partner ever.',
];

// ============================================================================
// 15. STANDING BESIDE WHILE DRAWING (19 lines)
// ============================================================================
export const AVATAR_WATCHING_DRAW_LINES: readonly string[] = [
  'w-wait, do not peek too closely until i finish this line!',
  'oh, you are watching me sketch? now my hand feels shy.',
  'tell me if this doodle actually looks like what i meant.',
  'i draw a little steadier when you stand quietly beside the easel.',
  'here, stand on my left so you can see the ink dry.',
  'be honest... does that corner look cute or slightly wobbly?',
  'i might sneak a tiny drawing of you into the margin.',
  'having an art critic right next to me is mildly nerve-wracking.',
  'watch closely—this next stroke is the tricky part.',
  'i like sharing the easel with you while the paper is fresh.',
  'you can give me a theme for the next sketch if you want.',
  'careful not to smudge the charcoal, it is still warm.',
  'having you look over my shoulder makes me want to draw prettier.',
  'almost done... okay, what do you think of this little doodle?',
  'sketching alone is peaceful, sketching with you watching is sweeter.',
  'steady breath... putting down the last little ink curl.',
  'promise not to laugh if this circle ends up slightly egg-shaped.',
  'your shadow keeps landing softly on the bottom corner.',
  'saving the best brushstroke for while you’re watching.',
];

// ============================================================================
// 16. SHARING NIGHT / FIREFLIES / STARS / RAIN (22 lines)
// ============================================================================
export const AVATAR_SHARED_NIGHT_RAIN_LINES: readonly string[] = [
  'the stars look brighter when we look up together.',
  'look at the fireflies drifting right between our coats.',
  'standing in the quiet night air with you feels magical.',
  'the streetlamp glow makes our ink outlines look so soft tonight.',
  'listen to the soft rain tapping on the paper grass with me.',
  'good thing we both have cozy coats for this drizzle.',
  'nighttime in the meadow is never lonely when you are beside me.',
  'did you see that little firefly blink right near your shoulder?',
  'the moon feels close enough to sketch from here.',
  'rainy afternoons are secretly my favorite when you stay close.',
  'watch the puddles ripple—every raindrop draws a tiny circle.',
  'want to peek through the telescope together under these stars?',
  'the lantern light turns the whole clearing gold tonight.',
  'cool breeze, warm company... hard to ask for anything better.',
  'i love how the rain hushes everything except our footsteps.',
  'we can count constellations until one of us yawns.',
  'even the dark sky feels gentle when you stand right here.',
  'stay under the warm lamp glow with me a little longer.',
  'soft blue night looks friendlier with your outline beside mine.',
  'catching tiny rain sounds together under the hush.',
  'every star feels like a quiet dot waiting to be connected.',
  'thank you for keeping me warm through the dusk.',
];

// ============================================================================
// 17. CHANGING AVATAR LOOK (16 lines)
// ============================================================================
export const AVATAR_LOOK_CHANGED_LINES: readonly string[] = [
  'ooh, new look? that color suits you so well!',
  'wait, spin around—i love how your outfit looks in this light.',
  'that matches the meadow palette so cleanly.',
  'oh! fresh style change right before my eyes—very sharp.',
  'your scarf looks super cozy like that.',
  'nice hair change! it frames your face really softly.',
  'i approve of the wardrobe upgrade, ten out of ten.',
  'that shade looks like it came straight out of my favorite paint pan.',
  'you look extra dashing walking across the grass now.',
  'ooh, switching things up? it looks great next to my cloak.',
  'now we practically look like a matching storybook duo.',
  'that subtle tweak changed your whole vibe—in a really good way.',
  'very crisp silhouette! might sketch that look later.',
  'fresh coat day feels like a tiny celebration.',
  'honestly, you pull off every shade in the palette.',
  'stand right beside me so i can compare our colors!',
];

// ============================================================================
// 18. DEDICATED HUG POOLS (56 lines across all 6 moods)
// ============================================================================
export const HUG_WARM_COZY_LINES: readonly string[] = [
  'mm... you are really warm.',
  'i like hugs like this... quiet and slow.',
  'stay like this for just one more breath.',
  'your coat smells like paper and fresh meadow breeze.',
  'oh... my shoulders just relaxed all at once.',
  'that felt like a little blanket wrapped around my whole day.',
  'you give the gentlest hugs, you know that?',
  'holding you right here makes the whole clearing feel safe.',
  'hehe... i was secretly hoping you would hug me.',
  'my cheeks are smiling straight into your shoulder.',
  'softest pause in the entire afternoon.',
  'wrapping my tiny puff hands right around you.',
];

export const HUG_SHY_FLUSTERED_1P_LINES: readonly string[] = [
  'w-wait... warn me before you pull me in that close!',
  'my face is completely red right now, do not look at me.',
  'o-oh... hugging at eye level is way too effective.',
  'm-my heart is beating loud enough that you can definitely hear it.',
  'i am not hiding my face in your coat, i am just... resting.',
  'you caught me totally off guard... do not let go too fast though.',
  'f-fine, you can hug me, just stop smiling like you won.',
  'my hands did not know where to go for a second there...',
  'this close in first person... yeah, my composure is gone.',
  'my ears just turned totally pink, promise not to tease.',
  'uh—stay still a second while my heartbeat catches up.',
  'dangerously cozy up close like this.',
];

export const HUG_LONELY_TOUCHED_LINES: readonly string[] = [
  'i really, really needed that more than i knew.',
  'thank you... the meadow felt a little too big until right now.',
  'oh... my eyes got a tiny bit warm. just hold me a second.',
  'you always show up right when things feel quiet and heavy.',
  'being held like this makes all the lonely static fade away.',
  'please stay close a little while after this, okay?',
  'quietly holding on a bit tighter this time.',
  'everything feels less hollow when you wrap around me.',
  'thank you for finding me before the silence got too loud.',
];

export const HUG_SLEEPY_NIGHT_LINES: readonly string[] = [
  'mmh... careful, i might fall asleep standing up against your shoulder.',
  'so cozy under the night air... just let me rest here a moment.',
  'warm hug plus sleepy breeze equals zero willpower left.',
  'you feel like a soft pillow in this quiet lamplight.',
  'goodnight-level comfort right here... mmm.',
  'drifting halfway into a peaceful little dream right here.',
  'my eyelids closed all on their own... so warm.',
  'quietest lullaby hug ever.',
];

export const HUG_TSUNDERE_GRUDGE_MELT_LINES: readonly string[] = [
  'h-hey! i am still mad at you... wait, why are you so warm... fine.',
  'do not think one hug fixes everything... even if i am not pushing you away.',
  'ugh, unfair move... okay, maybe i am a tiny bit less grumpy now.',
  'i was going to stay sulky for at least ten more minutes, you cheat.',
  's-stop hugging so gently, you are ruining my perfectly good grudge.',
  'hmpf... alright, truce. just for this hug, okay?',
  'mrmph... you are lucky you are so warm when i am annoyed.',
  'fine... arms un-crossed, just until the breeze calms down.',
  'okay, okay, grudge officially softened by ninety percent.',
];

export const HUG_REPEAT_PLAYFUL_LINES: readonly string[] = [
  'another one already? somebody is extra clingy today.',
  'hug number two—not that i am complaining at all.',
  'you are really collecting hugs like meadow flowers today, huh?',
  'back again so soon? okay, come here then.',
  'at this rate we are going to break the meadow hug record.',
  'oh, returning for a refill? right this way.',
  'hehe, keeping a running tally on how warm you are.',
  'okay, this one definitely counts as bonus cozy points.',
];

// ============================================================================
// GRUDGE OVERRIDES FOR GENERAL AVATAR INTERACTIONS (20 lines)
// ============================================================================
export const AVATAR_GRUDGE_LINES: readonly string[] = [
  'hmpf... standing right there does not mean i forgot.',
  'i am looking over here, not at you. mostly.',
  'you can walk nearby if you want. i am still a little sulky.',
  'mhm, i saw you wave. i am still deciding whether to forgive you.',
  'keeping a tiny bit of grumpy distance for now.',
  'if you want me to cheer up, try being extra gentle.',
  'i heard you... just pretending to inspect the grass first.',
  'fine, you can sit nearby, just no poking.',
  'my collar is pulled up because i am mildly offended, okay?',
  'alright, alright... i glanced at you. happy now?',
  'hmpf... still holding my very dignified pout.',
  'yes, yes, i see you standing there.',
  'walking near me does not count as an apology yet.',
  'glancing sideways just to make sure you behave.',
  'my boots are staying strictly turned away for a minute.',
  'trying very hard not to smile at you right now.',
  'still keeping track of your manners, mister.',
  'okay, maybe only forty percent annoyed now.',
  'hmph. polite distance until a nice pat.',
  'mhm, listening with stubbornly crossed arms.',
];

const EVENT_POOL_MAP: Record<AvatarDialogueEvent, readonly string[]> = {
  spawn: AVATAR_SPAWN_LINES,
  despawn: AVATAR_DESPAWN_LINES,
  looking_at_you: AVATAR_LOOKING_AT_YOU_LINES,
  very_close_or_1p: AVATAR_VERY_CLOSE_1P_LINES,
  walking_alongside: AVATAR_WALKING_ALONGSIDE_LINES,
  running_far_ahead: AVATAR_RUNNING_AHEAD_LINES,
  stopping_silently_nearby: AVATAR_STOPPING_SILENT_LINES,
  wave: AVATAR_WAVE_LINES,
  call_mi: AVATAR_CALL_MI_LINES,
  clap: AVATAR_CLAP_LINES,
  nod_bow: AVATAR_NOD_BOW_LINES,
  spin: AVATAR_SPIN_LINES,
  sitting_together: AVATAR_SITTING_TOGETHER_LINES,
  passing_ball: AVATAR_PASSING_BALL_LINES,
  watching_me_draw: AVATAR_WATCHING_DRAW_LINES,
  shared_night_rain: AVATAR_SHARED_NIGHT_RAIN_LINES,
  look_changed: AVATAR_LOOK_CHANGED_LINES,
};

export function pickAvatarDialogueBundle(
  event: AvatarDialogueEvent,
  ctx?: AvatarDialogueContext,
): AtomicDialogueBundle {
  const grudge = ctx?.grudgeScore ?? 0;
  const shyness = ctx?.shyness ?? 0;
  const isFirstPerson = ctx?.isFirstPerson ?? false;

  // Grudge-synced reactions for non-spawn/despawn interactions when Mi is still sulky
  if (grudge >= 0.45 && event !== 'despawn') {
    return {
      text: pickFreshFromPool(AVATAR_GRUDGE_LINES, ctx),
      mood: 'annoyed',
      expression: 'tsundere_avert',
      secondaryTint: 'pouty_cheeks',
      posture: 'hands_tsundere_turn',
      emoteCue: 'none',
      gesture: 'none',
      heartsAllowed: false,
      lingeringCategory: 'grudge',
    };
  }

  const pool = EVENT_POOL_MAP[event];
  const text = pickFreshFromPool(pool, ctx);

  if (event === 'very_close_or_1p' || (event === 'looking_at_you' && (shyness >= 0.55 || isFirstPerson))) {
    return {
      text,
      mood: 'curious',
      expression: isFirstPerson ? 'flustered_blush' : 'shy_avert',
      secondaryTint: 'gentle_smile',
      posture: 'hands_shy_fidget',
      emoteCue: 'none',
      gesture: 'none',
      heartsAllowed: false,
      lingeringCategory: 'shy',
    };
  }

  if (event === 'wave' || event === 'call_mi') {
    return {
      text,
      mood: 'happy',
      expression: 'gentle_smile',
      secondaryTint: 'soft_content',
      posture: 'hands_wave_greet',
      emoteCue: 'sparkle',
      gesture: 'wave',
      heartsAllowed: false,
      lingeringCategory: 'warm',
    };
  }

  if (event === 'clap' || event === 'spin') {
    return {
      text,
      mood: 'happy',
      expression: 'teasing_wink',
      secondaryTint: 'soft_content',
      posture: 'hands_happy_clap',
      emoteCue: 'sparkle',
      gesture: 'hop',
      heartsAllowed: false,
      lingeringCategory: 'playful',
    };
  }

  if (event === 'nod_bow') {
    return {
      text,
      mood: 'neutral',
      expression: 'gentle_smile',
      secondaryTint: null,
      posture: 'hands_rest',
      emoteCue: 'none',
      gesture: 'tilt',
      heartsAllowed: false,
      lingeringCategory: 'warm',
    };
  }

  if (event === 'sitting_together' || event === 'shared_night_rain') {
    return {
      text,
      mood: 'neutral',
      expression: 'cozy_warm',
      secondaryTint: 'soft_content',
      posture: 'hands_rest',
      emoteCue: 'none',
      gesture: 'none',
      heartsAllowed: false,
      lingeringCategory: 'warm',
    };
  }

  if (event === 'passing_ball') {
    return {
      text,
      mood: 'happy',
      expression: 'teasing_wink',
      secondaryTint: 'gentle_smile',
      posture: 'hands_rest',
      emoteCue: 'sparkle',
      gesture: 'hop',
      heartsAllowed: false,
      lingeringCategory: 'playful',
    };
  }

  if (event === 'despawn') {
    return {
      text,
      mood: 'neutral',
      expression: 'lonely_wistful',
      secondaryTint: 'soft_content',
      posture: 'hands_rest',
      emoteCue: 'none',
      gesture: 'none',
      heartsAllowed: false,
      lingeringCategory: 'wistful',
    };
  }

  return {
    text,
    mood: 'happy',
    expression: 'gentle_smile',
    secondaryTint: 'soft_content',
    posture: 'hands_rest',
    emoteCue: 'none',
    gesture: 'none',
    heartsAllowed: false,
    lingeringCategory: 'warm',
  };
}

export function pickHugDialogueBundle(ctx?: AvatarDialogueContext): AtomicDialogueBundle {
  const grudge = ctx?.grudgeScore ?? 0;
  const loneliness = ctx?.loneliness ?? 0;
  const shyness = ctx?.shyness ?? 0;
  const isFirstPerson = ctx?.isFirstPerson ?? false;
  const isNightOrSleepy = ctx?.isNightOrSleepy ?? false;
  const recentHugs = ctx?.recentHugCount ?? 0;

  if (grudge >= 0.45) {
    return {
      text: pickFreshFromPool(HUG_TSUNDERE_GRUDGE_MELT_LINES, ctx),
      mood: 'curious',
      expression: 'tsundere_avert',
      secondaryTint: 'shy_avert',
      posture: 'hands_hug_embrace',
      emoteCue: 'heart',
      gesture: 'none',
      heartsAllowed: true,
      lingeringCategory: 'shy',
    };
  }

  if (recentHugs >= 1) {
    return {
      text: pickFreshFromPool(HUG_REPEAT_PLAYFUL_LINES, ctx),
      mood: 'happy',
      expression: isFirstPerson ? 'flustered_blush' : 'teasing_wink',
      secondaryTint: 'cozy_warm',
      posture: 'hands_hug_embrace',
      emoteCue: 'heart',
      gesture: 'none',
      heartsAllowed: true,
      lingeringCategory: 'warm',
    };
  }

  if (loneliness >= 0.58) {
    return {
      text: pickFreshFromPool(HUG_LONELY_TOUCHED_LINES, ctx),
      mood: 'happy',
      expression: 'touched_teary',
      secondaryTint: 'cozy_warm',
      posture: 'hands_hug_embrace',
      emoteCue: 'heart',
      gesture: 'none',
      heartsAllowed: true,
      lingeringCategory: 'warm',
    };
  }

  if (shyness >= 0.55 || isFirstPerson) {
    return {
      text: pickFreshFromPool(HUG_SHY_FLUSTERED_1P_LINES, ctx),
      mood: 'curious',
      expression: 'flustered_blush',
      secondaryTint: 'shy_avert',
      posture: 'hands_hug_embrace',
      emoteCue: 'heart',
      gesture: 'none',
      heartsAllowed: true,
      lingeringCategory: 'shy',
    };
  }

  if (isNightOrSleepy) {
    return {
      text: pickFreshFromPool(HUG_SLEEPY_NIGHT_LINES, ctx),
      mood: 'sleepy',
      expression: 'zen_peaceful',
      secondaryTint: 'cozy_warm',
      posture: 'hands_hug_embrace',
      emoteCue: 'heart',
      gesture: 'none',
      heartsAllowed: true,
      lingeringCategory: 'warm',
    };
  }

  return {
    text: pickFreshFromPool(HUG_WARM_COZY_LINES, ctx),
    mood: 'happy',
    expression: 'cozy_warm',
    secondaryTint: 'gentle_smile',
    posture: 'hands_hug_embrace',
    emoteCue: 'heart',
    gesture: 'none',
    heartsAllowed: true,
    lingeringCategory: 'warm',
  };
}

export function getAvatarDialogueTemplateCount(): {
  avatarCoPlayCount: number;
  hugCount: number;
  total: number;
} {
  const avatarCoPlayCount =
    AVATAR_SPAWN_LINES.length +
    AVATAR_DESPAWN_LINES.length +
    AVATAR_LOOKING_AT_YOU_LINES.length +
    AVATAR_VERY_CLOSE_1P_LINES.length +
    AVATAR_WALKING_ALONGSIDE_LINES.length +
    AVATAR_RUNNING_AHEAD_LINES.length +
    AVATAR_STOPPING_SILENT_LINES.length +
    AVATAR_WAVE_LINES.length +
    AVATAR_CALL_MI_LINES.length +
    AVATAR_CLAP_LINES.length +
    AVATAR_NOD_BOW_LINES.length +
    AVATAR_SPIN_LINES.length +
    AVATAR_SITTING_TOGETHER_LINES.length +
    AVATAR_PASSING_BALL_LINES.length +
    AVATAR_WATCHING_DRAW_LINES.length +
    AVATAR_SHARED_NIGHT_RAIN_LINES.length +
    AVATAR_LOOK_CHANGED_LINES.length +
    AVATAR_GRUDGE_LINES.length;

  const hugCount =
    HUG_WARM_COZY_LINES.length +
    HUG_SHY_FLUSTERED_1P_LINES.length +
    HUG_LONELY_TOUCHED_LINES.length +
    HUG_SLEEPY_NIGHT_LINES.length +
    HUG_TSUNDERE_GRUDGE_MELT_LINES.length +
    HUG_REPEAT_PLAYFUL_LINES.length;

  return {
    avatarCoPlayCount,
    hugCount,
    total: avatarCoPlayCount + hugCount,
  };
}
