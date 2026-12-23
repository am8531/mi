/**
 * Project Carousel 1,100+ Mood- & Expression-Synced Dialogue Bank (`carouselDialogueBank.ts`)
 * -------------------------------------------------------------------------------------------
 * Massive handcrafted dialogue system built specifically for `@moopy33`'s Project Carousel Yumi:
 * - Over 1,100 genuinely distinct, lowercase, evocative Yumi lines across ALL 18 canonical
 *   activities, props, eras, tactile reactions, co-play/hug moments, and conversational moods.
 * - Every line is atomically locked to Yumi's facial expression preset, secondary tint,
 *   hand posture, emote glyph, body gesture, lingering emotional category, and optional
 *   canonical micro-animations (`dizzyMs`, `cheeringMs`, `peekingMs`).
 * - Shares `miDialogueBank`'s 45-line anti-repetition ring buffer and strict
 *   `butterfliesPresent === false` filtering.
 * - STRICTLY ZERO Ko-fi stone mentions, ZERO flower name labels ("planted by ..."),
 *   ZERO legacy meadow-only leaks, ZERO AI-assistant clichés.
 */

import type { CompanionGesture, CompanionMood } from '../types';
import type { MiEmoteGlyphKind, MiEmotionName } from '../components/MiCharacterModel';
import type { MiExpressionPresetId, MiHandPoseId } from '../character/miExpressionRig';
import type { LingeringCategory, PokeEscalationTier } from './miEmotionState';
import {
  pickFreshFromPool,
  type DialogueWeaveContext,
} from './miDialogueBank';

export type CarouselDialogueMood =
  | 'neutral'
  | 'curious'
  | 'happy'
  | 'smug'
  | 'annoyed'
  | 'sad'
  | 'sleepy'
  | 'surprised';

export type CarouselDialogueActivity =
  | 'mirror'
  | 'shell_cups'
  | 'tictactoe'
  | 'ball'
  | 'blocks'
  | 'carousel'
  | 'mailbox'
  | 'garden'
  | 'easel_sketch'
  | 'gazebo_bench'
  | 'lantern'
  | 'pine_tree'
  | 'butterflies'
  | 'snow_and_edge'
  | 'hat_and_style'
  | 'chat_mood'
  | 'coplay_and_hug'
  | 'touch_reactions';

export interface CarouselSyncedDialogue {
  text: string;
  mood: CompanionMood;
  rigEmotion: MiEmotionName;
  expression: MiExpressionPresetId;
  secondaryTint: MiExpressionPresetId | null;
  posture: MiHandPoseId;
  emoteCue: MiEmoteGlyphKind;
  gesture: CompanionGesture;
  heartsAllowed: boolean;
  lingeringCategory: LingeringCategory;
  dizzyMs?: number;
  cheeringMs?: number;
  peekingMs?: number;
}

export interface CarouselDialogueContext extends DialogueWeaveContext {
  grudgeScore?: number;
  era?: 'ep12_winter' | 'daylight_void' | 'white_void' | 'twilight';
  mirrorInspections?: number;
  flowerCount?: number;
  noteCount?: number;
  mailCount?: number;
  wearingHat?: boolean;
  isFirstPerson?: boolean;
  recentHugCount?: number;
  subEvent?: string;
}

type MoodPool = Record<CarouselDialogueMood, readonly string[]>;

// ============================================================================
// 1. STANDING MIRROR (Ep 11 Mirror Test) — 8 moods × 9 lines = 72 lines
// ============================================================================
const MIRROR_POOLS: MoodPool = {
  neutral: [
    "...there's someone standing in the glass again.",
    '...tall frame. cold glass. same silhouette.',
    '...looking straight into the mirror.',
    '...the reflection did not blink first.',
    '...same blue cloak on the other side.',
    '...standing still to see if it moves.',
    '...flat silver glass right in the snow.',
    '...just checking if the mirror is still honest.',
    '...the frame leans a little toward the wind.',
  ],
  curious: [
    "...that's not me. it's copying.",
    '...who is in the mirror? it moves too fast.',
    '...if i tilt my head left, it tilts right.',
    '...wait. why does it have the exact same bow?',
    '...how does it know before i even lift my sleeve?',
    '...maybe the disc continues behind the glass.',
    '...do you think the glass remembers me when i leave?',
    '...it blinked at the exact same moment i did.',
    '...i leaned closer and it leaned closer too. suspicious.',
  ],
  happy: [
    '...okay. maybe it is me. looks alright.',
    '...the mirror version is smiling back today.',
    '...oh, my bow actually sits pretty neat in the glass.',
    '...waved at the mirror and it waved right back.',
    '...kind of nice having a twin who never interrupts.',
    '...the lantern light looks pretty reflected behind us.',
    '...even the snowflakes drift inside the glass.',
    '...alright, mirror-yumi. you can stay.',
    '...my collar looks extra crisp from this angle.',
  ],
  smug: [
    '...i almost caught it moving late. almost.',
    '...staring contest with the glass. i am winning.',
    '...tried spinning fast to confuse it. close call.',
    '...heh. mirror-me still cannot beat my deadpan.',
    '...if i squint, i definitely look smarter than it.',
    '...one day i will blink and catch it slacking.',
    '...mirror test? please. i am testing the mirror.',
    '...nice try, reflection. i saw that micro-delay.',
    '...two of me would be way too powerful on this disc.',
  ],
  annoyed: [
    '...stop copying every single face i make.',
    "...hmph. even my pout looks unimpressed in there.",
    '...rude glass. mimicking me while i am already grumpy.',
    '...turned my back on the mirror. problem solved.',
    '...no, that is still not me. i do not look that sulky.',
    '...if it copies my glare one more time, i am tipping it.',
    '...terrible company. zero original ideas.',
    '...why is the reflection staring at me like that?',
    '...hmph. glass copycat.',
  ],
  sad: [
    '...even in the mirror, it looks quiet behind me.',
    '...just two small figures in a wide pale world.',
    '...sometimes i check the glass just to be sure i am here.',
    '...the reflection looks a little lonely when the snow slows.',
    '...cold silver surface. wish it were warmer.',
    '...if i step away, does the other side go empty?',
    '...we both look a little quiet today.',
    '...just watching my own shadow fade in the glass.',
    '...it is nicer when you stand near the mirror too.',
  ],
  sleepy: [
    '...yawned at the mirror and it yawned right back.',
    '...even my reflection looks ready for a nap.',
    '...slow blink in the glass... slow blink out here.',
    '...eyelids getting heavy just staring at the sheen.',
    '...the glass looks misty when i get drowsy.',
    '...mirror-yumi is definitely nodding off.',
    '...too sleepy to argue with my reflection tonight.',
    '...just leaning near the frame for a quiet second.',
    '...soft glass. soft eyes.',
  ],
  surprised: [
    '...oh! i bumped the frame and the whole world tilted.',
    '...w-wait, it actually moved when i jumped!',
    '...whoa—my eyes really do get that wide?',
    '...almost knocked the standing mirror clean over!',
    '...eep! forgot the mirror was right behind me.',
    '...did the glass just wobble or did the disc?',
    '...caught my own reflection off guard for once.',
    '...oh! the frame tilted—steady, steady.',
    '...wait, was there snow behind me in the glass?',
  ],
};

// ============================================================================
// 2. THREE SHELL CUPS (Ep 10 & Short "Cheater") — 8 moods × 9 lines = 72 lines
// ============================================================================
const SHELL_CUPS_POOLS: MoodPool = {
  neutral: [
    '...three plain cups. one tiny ball underneath.',
    '...left, middle, right. standard rules.',
    '...lining the three cups back up neatly.',
    '...the cups make a dry clack on the snow.',
    '...watch the rim, not my hands.',
    '...putting the marble back under the center one.',
    '...just resetting the three cups.',
    '...empty cup. empty cup. secret cup.',
    '...keep your eyes on the first slide.',
  ],
  curious: [
    '...which cup do you think it ended up under?',
    '...left one. or maybe the right one. hmm.',
    '...wait—did i actually lose track of my own shuffle?',
    '...tap the cup you trust the most.',
    '...wonder if the ball rolled sideways inside.',
    '...middle cup feels slightly heavier. maybe.',
    '...let me shuffle slowly so you can track it.',
    '...do you always pick the middle first?',
    '...hmm. are you watching the cup or my eyes?',
  ],
  happy: [
    '...ooh, you actually got it! fair and square.',
    '...nice eyes! it really was under that cup.',
    '...good guess. want another round?',
    '...yay—clean shuffle, clean guess.',
    '...you tracked that swap way better than i expected.',
    '...alright, you beat the cups this time.',
    '...shuffling is actually pretty fun when you play.',
    '...tiny marble found! resetting for round two.',
    '...heh, you saw right through my fancy loop.',
  ],
  smug: [
    '...watch closely. which cup has it?',
    '...three cups. pick one. i promise not to peek.',
    '...nope. totally empty. better luck next shuffle.',
    '...heh. fastest cup slide on the whole disc.',
    '...you picked the decoy. classic mistake.',
    '...i definitely did not swap them while you blinked.',
    '...too slow! the marble already moved twice.',
    '...left? bold choice. wrong, though.',
    '...nobody beats the reigning shell-cup champion.',
  ],
  annoyed: [
    '...i did not cheat. the wind pushed the cup.',
    '...hmph. stop accusing me of peeking.',
    '...fine, flip all three yourself if you do not trust me.',
    '...you only won because the snow slowed my slide.',
    '...do not call me a cheater. it was creative shuffling.',
    '...hmph. keeping the marble in my pocket next time.',
    '...my sleeves were nowhere near that cup. mostly.',
    '...okay, stop grinning. it was a lucky tap.',
    '...grumpy shuffle. still counts.',
  ],
  sad: [
    '...three cups sitting quiet with nobody guessing.',
    '...i shuffled them by myself, but i already knew the answer.',
    '...playing shell cups solo is kind of pointless.',
    '...the little marble looks lonely under the middle cup.',
    '...tap one whenever you feel like playing.',
    '...quiet clack of plastic cups in the cold.',
    '...nobody to trick when the disc is still.',
    '...i will leave them lined up neatly for later.',
    '...even a small game feels better with two.',
  ],
  sleepy: [
    '...shuffling... very... slowly... now.',
    '...lost track of the ball halfway through a yawn.',
    '...pretty sure it is under one of these three. zzz.',
    '...sleepy hands make very honest shuffles.',
    '...pick any cup. i am too drowsy to bluff.',
    '...gentle clack. slow swap.',
    '...might just rest my chin next to the cups.',
    '...if the marble fell asleep too, do not wake it.',
    '...slowest shell game in history.',
  ],
  surprised: [
    "...i didn't move it! gravity acted weird.",
    '...okay i peeked. once. maybe twice.',
    '...w-wait, the cup floated all by itself!',
    '...caught?! no, my sleeve just snagged the rim!',
    '...dizzy stars—i shuffled too fast for my own brain.',
    '...eep! the marble rolled clean out the back!',
    '...how did you spot that tiny lift?!',
    '...whoa—my head is spinning from watching the arcs.',
    '...alright, alright, my hands are up! no levitating!',
  ],
};

// ============================================================================
// 3. GROUND TIC-TAC-TOE (Ep 6 Boiling Ink Grid) — 8 moods × 9 lines = 72 lines
// ============================================================================
const TICTACTOE_POOLS: MoodPool = {
  neutral: [
    "...i'm o. tap any square on the ground.",
    '...fresh ink grid. your move first.',
    '...four crooked lines, nine little boxes.',
    '...my turn. drawing a neat circle.',
    '...the ink stays dark even on the snow.',
    '...center square is always the busiest.',
    '...putting my o right over there.',
    '...quiet match on the ground.',
    '...your x, my o. simple.',
  ],
  curious: [
    '...hmm. if you go corner, where should i go?',
    '...thinking three moves ahead. maybe two.',
    '...wait, did you just set a trap on the bottom row?',
    '...tilting my head to read the diagonals.',
    '...stay inside the ink lines this time. mostly.',
    '...interesting square choice. let me ponder.',
    '...is there a way neither of us loses?',
    '...watching the boiling ink wobble while i decide.',
    '...hmm... top left or middle right?',
  ],
  happy: [
    '...oh! three in a row. i actually did it.',
    '...then we both won. best ending.',
    '...nice move! this is a really good round.',
    '...yay! my circles lined up cleanly.',
    '...tie game means we have to play another.',
    '...that diagonal was super satisfying.',
    '...drawing circles on the ground is weirdly calming.',
    '...good match! reset the ink whenever you want.',
    '...happy little cheering hop for three o’s.',
  ],
  smug: [
    '...do i get it? it is technically three in a row.',
    '...nobody said the grid stops at that right line.',
    '...heh. outside-the-box thinking. literally.',
    '...blocked your row right on time. too easy.',
    '...corner trap sprung. check the diagonal.',
    '...my extra circle outside the grid totally counts.',
    '...bold of you to leave that middle lane open.',
    '...smug circle drawn. your turn to panic.',
    '...rules are just ink suggestions anyway.',
  ],
  annoyed: [
    "...that one doesn't count. scribbling it out.",
    '...you beat me... again. hmph.',
    '...suspiciously good x placement. i protest.',
    '...erasing that x with a very dramatic spiral.',
    '...rematch. immediately. my brush slipped.',
    '...hmph. the ground tilted toward your square.',
    '...fine, take your win. i am still crossing that out.',
    '...not fair, you blocked both of my circles.',
    '...grumpy ink strokes for a grumpy round.',
  ],
  sad: [
    '...staring at an empty tic-tac-toe grid alone.',
    '...x versus o is hard when i have to play both.',
    '...the ink lines look quiet without your moves.',
    '...drew one lonely o and waited.',
    '...come tap a square when you have a minute.',
    '...snow keeps dusting over our old match.',
    '...even a tie feels nicer when you are here.',
    '...quiet little grid sitting by the easel.',
    '...i saved the center square for you.',
  ],
  sleepy: [
    '...drew a slightly lopsided o... too sleepy.',
    '...yawn... is it my turn or yours?',
    '...my circle turned into a sleepy oval.',
    '...slow match tonight. no timer.',
    '...blinked and forgot which diagonal i was blocking.',
    '...the grid lines look like a soft quilt from here.',
    '...resting my chin while you pick a box.',
    '...mm... good move, probably.',
    '...sleepy ink strokes.',
  ],
  surprised: [
    '...wait—how did you get a double fork so fast?!',
    '...oh! i did not see that bottom row at all!',
    '...whoa, sneaky x right in the blind spot!',
    '...eep—my circle went a little too wide!',
    '...wait, did the grid just boil sideways?',
    '...oh! you blocked my secret fourth square!',
    '...didn’t see that diagonal coming!',
    '...blinked once and suddenly you had two in a row!',
    '...whoa, sudden comeback!',
  ],
};

// ============================================================================
// 4. ROLLING BALL (Ep 1–3 Grey Halftone Ball) — 8 moods × 8 lines = 64 lines
// ============================================================================
const BALL_POOLS: MoodPool = {
  neutral: [
    '...it is the ball.',
    '...round. grey. sitting on the disc.',
    '...it stopped rolling by itself.',
    '...nudged it a little ways forward.',
    '...the ball makes a soft thump in the snow.',
    '...keeping it away from the black edge.',
    '...just rolling it back toward the middle.',
    '...one ball. plenty of open floor.',
  ],
  curious: [
    '...wonder how far it rolls if i tap it softly.',
    '...it always curves slightly left near the bench.',
    '...watching the halftone dots spin as it rolls.',
    '...why did it stop right there?',
    '...tap it toward me and let us see.',
    '...it rolled all the way past the lantern.',
    '...checking if it bounces higher on bare paper.',
    '...curious how fast it slows down in winter.',
  ],
  happy: [
    '...nudged it! watch it roll.',
    '...nice pass! kicking it right back.',
    '...boop—smooth roll across the disc!',
    '...catching up to the ball is good boot exercise.',
    '...round again! i love this simple little toy.',
    '...good bounce! came straight back to my shoes.',
    '...heh, rolled right between the rocks without bumping.',
    '...rolling the ball together feels bright.',
  ],
  smug: [
    '...watch this curve kick. ten out of ten.',
    '...bet you cannot stop this roll cleanly.',
    '...gentle tap—straight to the exact spot i aimed for.',
    '...heh. footwork champion of the floating disc.',
    '...passed it right past your boots.',
    '...precision nudge. barely even tried.',
    '...it listens to me better than the blocks do.',
    '...one small kick, maximum style.',
  ],
  annoyed: [
    '...kicked it extra hard. hmph.',
    '...even the ball rolled away from me.',
    '...stop bouncing straight into my shins.',
    '...grumpy kick across the floor.',
    '...fine, roll over by the fence then.',
    '...the ball is being almost as stubborn as the blocks.',
    '...hmph. not chasing it if it rolls too far.',
    '...a very dignified, annoyed nudge.',
  ],
  sad: [
    '...rolled the ball out. nobody kicked it back.',
    '...it slows down so quickly when it is quiet.',
    '...just tapping the grey ball back and forth by myself.',
    '...it stops right before the dark rim every time.',
    '...the ball sits still when the disc feels empty.',
    '...want to pass it a couple times?',
    '...soft quiet roll across the pale ground.',
    '...watching it drift to a halt.',
  ],
  sleepy: [
    '...slowest little tap... there it goes.',
    '...too drowsy to chase it if it rolls far.',
    '...rolling gently... almost stopped already.',
    '...the ball looks like a smooth grey pillow right now.',
    '...tiny boot nudge. yawn.',
    '...watching it wobble lazily to a stop.',
    '...soft thump. quiet snow.',
    '...we can play faster tomorrow.',
  ],
  surprised: [
    '...whoa! it bounced way higher than usual!',
    '...catch it before it hits the mirror!',
    '...eep—ricocheted straight off a rock!',
    '...oh! it almost rolled right over the black rim!',
    '...wait, did the ball just bounce back on its own?',
    '...whoa, fast pass! nearly hopped over it!',
    '...careful of the easel legs!',
    '...that bounce had surprise spring in it!',
  ],
};

// ============================================================================
// 5. HALFTONE WOODEN BLOCKS (Ep 2–3 "Mean Blocks") — 8 moods × 8 lines = 64 lines
// ============================================================================
const BLOCKS_POOLS: MoodPool = {
  neutral: [
    '...counting the halftone blocks again.',
    '...square corners, dark ink edges.',
    '...stacked them back into a small pyramid.',
    '...three on the bottom, two in the middle, one on top.',
    '...the blocks sit crooked unless you line the edges up.',
    '...quiet wooden clack.',
    '...checking if the top cube is steady.',
    '...neat little pile right here.',
  ],
  curious: [
    '...wonder how high they stack before gravity complains.',
    '...why does the top block always lean slightly east?',
    '...lining the corners up millimeter by millimeter.',
    '...hmm. if i pull the bottom one, does it stay?',
    '...counting every face on every cube.',
    '...the halftone shade looks darker on the bottom block.',
    '...testing the balance with one tiny tap.',
    '...could we build a tiny wall out of these?',
  ],
  happy: [
    '...stacked all of them without a single wobble!',
    '...look—tall tower and it actually stayed up!',
    '...tidied the blocks up nice and proud.',
    '...neat click when two corners match just right.',
    '...okay, maybe the blocks are friendly today.',
    '...tiny paper architect victory.',
    '...they look cozy piled up together.',
    '...balanced right on the first try!',
  ],
  smug: [
    '...heh. gravity loses, my tower wins.',
    '...bet you cannot stack them straighter than that.',
    '...flawless balance. do not breathe near it.',
    '...finally showed these wooden cubes who is boss.',
    '...look at that crisp top block. pure skill.',
    '...careful—if you sneeze, you owe me a rebuild.',
    '...even a crooked tower counts if it stays standing.',
    '...architectural masterpiece, obviously.',
  ],
  annoyed: [
    '...the blocks are mean.',
    '...they fall over on purpose every single time.',
    '...kicked the pile flat. felt slightly better.',
    '...hmph. crooked cubes with terrible attitudes.',
    '...not stacking them again until they behave.',
    '...every time i finish the top, the bottom slips.',
    '...who designed blocks this stubborn?',
    '...grumpy clatter. serves them right.',
  ],
  sad: [
    '...the whole stack tumbled right when i stepped back.',
    '...scattered cubes look a little sad in the snow.',
    '...quietly picking up the fallen ones.',
    '...my little tower didn’t last long.',
    '...leaving them scattered for a minute.',
    '...hard to build tall things when everything feels wobbly.',
    '...sitting beside the tumbled pile.',
    '...help me stack them again later?',
  ],
  sleepy: [
    '...put two blocks together... good enough for tonight.',
    '...sleepy hands make very wobbly towers.',
    '...yawn... the cubes can stay flat until morning.',
    '...leaning gently near the wooden stack.',
    '...soft wooden clunk. slow stack.',
    '...counting blocks instead of sheep.',
    '...one... two... three... sleepy.',
    '...not even trying for a tall tower right now.',
  ],
  surprised: [
    '...eep! the whole tower toppled right on my shoes!',
    '...whoa—timber! didn’t even touch it!',
    '...ah! it wobbled for five seconds and then crashed!',
    '...jump! loud clatter for such tiny cubes!',
    '...wait, how did that bottom block slide out?',
    '...steady, steady—nope, down they go!',
    '...oh! caught the top cube right before it rolled!',
    '...whoa, sudden avalanche of blocks!',
  ],
};

// ============================================================================
// 6. MINI CAROUSEL MUSIC BOX (Ep 6 "Until It Stops") — 8 moods × 8 lines = 64 lines
// ============================================================================
const CAROUSEL_POOLS: MoodPool = {
  neutral: [
    '...winding the brass key a few turns.',
    '...red and white roof, four little horses.',
    '...the music box ticks softly as it slows.',
    '...listening to the small waltz.',
    '...it turns until the spring runs out.',
    '...just keeping the carousel spinning.',
    '...steady circle, quiet notes.',
    '...watching the tiny horses bob up and down.',
  ],
  curious: [
    '...how many turns of the key makes the longest song?',
    '...wonder where the tiny melody goes when it stops.',
    '...watching one red stripe go round and round.',
    '...do the little horses ever get dizzy?',
    '...leaning close to hear the brass gears click.',
    '...the waltz sounds slightly different in the snow.',
    '...winding it halfway to hear the slow tempo.',
    '...every spin feels like a tiny clock keeping time.',
  ],
  happy: [
    '...until it stops.',
    '...i love the tiny waltz so much.',
    '...look—little music notes floating off the canopy.',
    '...winding it right back up whenever it slows.',
    '...this song makes the whole disc feel warm.',
    '...swaying gently to the carousel beat.',
    '...my favorite sound in the entire world.',
    '...round and round—keeps my mood bright.',
  ],
  smug: [
    '...wound it tight—listen to that crisp tempo.',
    '...heh, best dj on a floating disc.',
    '...bet i can hum the exact last note before it stops.',
    '...four horses racing in a circle and nobody loses.',
    '...the carousel obeys my winding key immediately.',
    '...fastest waltz on this side of the void.',
    '...wound it just enough to keep the mood classy.',
    '...you know you like this tune too.',
  ],
  annoyed: [
    '...hmph. it always winds down right when i get comfortable.',
    '...the brass key squeaked at me.',
    '...listening to the waltz while staying officially grumpy.',
    '...even a pretty tune will not erase my pout that fast.',
    '...wound it anyway. do not think i am smiling.',
    '...hmph. tiny horses spinning without a care.',
    '...the music is fine. still mad at you, though.',
    '...winding the key with mildly dramatic force.',
  ],
  sad: [
    '...it is too quiet when the carousel stops.',
    '...the last few notes always stretch out so slowly...',
    '...standing by the music box while the spring fades.',
    '...sometimes i wind it just so the silence isn’t so loud.',
    '...one slow note... then stillness again.',
    '...wish the waltz could keep playing by itself.',
    '...the little melody sounds extra wistful tonight.',
    '...stay and listen with me until it stops?',
  ],
  sleepy: [
    '...slowing waltz makes the best lullaby.',
    '...eyelids dipping with every little horse bob.',
    '...soft music box chime... almost dreaming.',
    '...gentle melody. quiet snow. perfect nap weather.',
    '...humming softly until the spring rests.',
    '...the slower it spins, the cozier it sounds.',
    '...could fall asleep right beside the canopy.',
    '...sleepy little notes drifting upward.',
  ],
  surprised: [
    '...oh! the key snapped back and started spinning fast!',
    '...whoa, little hearts popped right out of the roof!',
    '...didn’t realize it still had wind left in the spring!',
    '...ooh—that high chime note caught me off guard!',
    '...careful, wound it so tight the horses are zooming!',
    '...oh! you wound it for me? nice surprise!',
    '...the music started up right as i walked past!',
    '...whoa, lively waltz today!',
  ],
};

// ============================================================================
// 7. MAILBOX & `!mail` POSTCARDS (Ep 4) — 8 moods × 8 lines = 64 lines
// ============================================================================
const MAILBOX_POOLS: MoodPool = {
  neutral: [
    '...checking the metal mailbox.',
    '...the little flag is down right now.',
    '...keeping all the postcards tucked inside safely.',
    '...crisp cream paper inside the slot.',
    '...latch clicks neatly when it shuts.',
    '...reading over the saved mail.',
    '...just peeking inside the box.',
    '...neat stack of handwritten notes.',
  ],
  curious: [
    '...ooh, is there a new postcard waiting?',
    '...wonder who sent the next note.',
    '...tilting the envelope to read the handwriting.',
    '...how do postcards even find this floating disc?',
    '...checking if the little pink envelope popped up.',
    '...every handwriting style looks so different.',
    '...do people write to us from somewhere warm?',
    '...hmm, let me read that line one more time.',
  ],
  happy: [
    '...a new postcard! i read every single word.',
    '...someone remembered me. tucked it safe.',
    '...thank you for writing—it made my whole day.',
    '...i keep every single letter in this little box.',
    '...handwritten notes feel warmer than the lantern.',
    '...the pink envelope icon always makes me hop.',
    '...so many kind words tucked in one small mailbox.',
    '...reading mail by the snow feels like a gift.',
  ],
  smug: [
    '...look at my growing postcard collection. very popular.',
    '...heh. fan mail for the quietest resident on the disc.',
    '...checked the box—yep, people still like me.',
    '...official postmaster of project carousel.',
    '...if you write something nice, i might save it on top.',
    '...even the mailbox door opens smoother for me.',
    '...yes, i read every note. yes, i remember who was sweet.',
    '...more mail than a snow disc has any right to get.',
  ],
  annoyed: [
    '...hmph. checking the mailbox instead of talking to you.',
    '...bet the postcards have better manners than pokers.',
    '...the hinged door squeaked right in my face.',
    '...no apology letter in here yet, i notice.',
    '...closing the latch with a very polite click.',
    '...hmph. only reading mail from nice people today.',
    '...if you send a !mail saying sorry, maybe i will read it.',
    '...grumpy post-check. box is staying shut.',
  ],
  sad: [
    '...no new mail today. quiet box.',
    '...re-reading an older postcard so it feels less quiet.',
    '...the metal latch feels cold when the box is empty.',
    '...wonder if anyone is writing to us out there.',
    '...tucked the letters back gently.',
    '...sometimes i open the door just to hear the click.',
    '...it is nice knowing someone thought of this place.',
    '...send me a note whenever you want, okay?',
  ],
  sleepy: [
    '...reading postcards very slowly before a nap.',
    '...handwriting looks extra soft when my eyes are drowsy.',
    '...tucking the envelope under my arm for later.',
    '...quiet creak of the mailbox door at dusk.',
    '...nice bedtime letter.',
    '...yawn... saved the rest of the archive for morning.',
    '...paper smells calm and sleepy.',
    '...closing the mailbox gently so it doesn’t clank.',
  ],
  surprised: [
    '...oh! a fresh !mail dropped right into the slot!',
    '...whoa—the little hinged door popped wide open!',
    '...didn’t expect a letter right now! let me read it!',
    '...ooh! a floating envelope—new mail arrived!',
    '...wait, did that postcard just appear out of thin air?',
    '...oh! someone actually wrote a long one!',
    '...caught me right as i was walking away—new mail!',
    '...whoa, fresh ink on this postcard!',
  ],
};

// ============================================================================
// 8. ANONYMOUS CRAYON GARDEN & WATERING CAN (Ep 9 — ZERO FLOWER NAMES!) — 8 × 8 = 64 lines
// ============================================================================
const GARDEN_POOLS: MoodPool = {
  neutral: [
    '...crayon flowers swaying near the edge.',
    '...paper petals. none of them ever wilt.',
    '...green crayon stems drawn straight up from the snow.',
    '...tilting the watering can gently over the soil.',
    '...bright wax colors against a white floor.',
    '...counting the paper blooms one by one.',
    '...the petals crinkle softly in the breeze.',
    '...tending the little crayon patch.',
  ],
  curious: [
    '...wonder what color the next crayon flower will be.',
    '...how do paper flowers grow even in winter snow?',
    '...tilting my head to smell wax and graphite.',
    '...pouring a tiny splash from the watering can.',
    '...each flower has slightly wobblier petals than the last.',
    '...look how bright the yellow and pink stand out.',
    '...do paper petals actually need water? probably helps.',
    '...checking if a new stem is poking up.',
  ],
  happy: [
    '...a brand new crayon flower popped right up!',
    '...so bright! like little bursts of color in the snow.',
    '...pouring the watering can makes them bounce.',
    '...i love how none of these blooms ever fade.',
    '...the garden gets cheerier with every fresh flower.',
    '...smiling down at the scribbled petals.',
    '...bright crayon scribbles make the whole disc softer.',
    '...gentle splash—grow nice and tall, little bloom.',
  ],
  smug: [
    '...best paper gardener on the entire disc.',
    '...heh. zero wilted flowers under my watch.',
    '...one pour of the watering can and boom—instant bloom.',
    '...look at this color palette. better than real dirt.',
    '...my crayon garden survives winter without even trying.',
    '...neat row of scribbles. nature could take notes.',
    '...even the snowflakes hesitate to bury these petals.',
    '...green thumb? more like ink thumb.',
  ],
  annoyed: [
    '...watering the flowers instead of looking at you.',
    '...hmph. at least crayon flowers don’t poke my cheeks.',
    '...even the red petals look mildly huffy today.',
    '...careful with your boots near my flower patch.',
    '...pouring water with slightly grumpy precision.',
    '...hmph. pretty flowers, questionable company.',
    '...if you step on a paper petal, i am doubling my grudge.',
    '...quiet gardening while staying mad.',
  ],
  sad: [
    '...tiny spots of color in a very white world.',
    '...crouching by the petals so the disc feels smaller.',
    '...glad these flowers don’t wither when it gets cold.',
    '...soft crayon hues look wistful under the snow.',
    '...sometimes i sit by the garden and just watch them sway.',
    '...wish i could hand you a paper flower through the glass.',
    '...quiet little blooms keeping me company.',
    '...gentle drops from the watering can.',
  ],
  sleepy: [
    '...the paper petals sway like a slow metronome.',
    '...sleepy crouch beside the crayon patch.',
    '...even the flowers look tucked in for the night.',
    '...one slow pour from the can... yawn.',
    '...soft pastel scribbles make my eyelids heavy.',
    '...resting near the quiet stems.',
    '...smells faintly like warm wax crayons.',
    '...goodnight, little paper blooms.',
  ],
  surprised: [
    '...oh! a fresh flower popped straight out of the ground!',
    '...whoa—watered one spot and a bright bloom sprang up!',
    '...ooh! that petal color is extra vivid!',
    '...didn’t notice that tiny bud hiding in the corner!',
    '...eep—poured a little too fast and splashed my boots!',
    '...wait, did the crayon stems just wiggle on their own?',
    '...oh! another flower joined the patch!',
    '...bright little surprise right in the snow!',
  ],
};

// ============================================================================
// 9. INK EASEL & FLOOR SKETCHING (Ep 5) — 8 moods × 9 lines = 72 lines (68+)
// ============================================================================
const EASEL_SKETCH_POOLS: MoodPool = {
  neutral: [
    '...black ink on white paper.',
    '...standing by the three-legged easel.',
    '...adding a few quiet lines to the canvas.',
    '...the wooden tray holds the paper steady.',
    '...studying the strokes from a step back.',
    '...fresh ink dries quickly in this air.',
    '...sketching softly on the paper.',
    '...my spirals and loops on the easel.',
    '...just drawing whatever drifts into my head.',
  ],
  curious: [
    '...i tried drawing what i see around the disc.',
    '...hmm... what should we sketch next?',
    '...tilting my head—does that look like what i pictured?',
    '...watching your lines appear on the paper.',
    '...wait, what are you drawing? let me guess.',
    '...ink spreads differently when you slow the stroke.',
    '...should i sketch on the easel or the ground?',
    '...trying a slightly trickier curve this time.',
    '...peeking closely at your latest doodle.',
  ],
  happy: [
    '...oh! that doodle turned out genuinely cute!',
    '...i love drawing with you on the same paper.',
    '...proud little ink strokes—look at that corner.',
    '...sketching makes my whole mind feel bright.',
    '...that line curved right where i wanted it!',
    '...want to add something beside my sketch?',
    '...your drawing made the easel feel alive.',
    '...heh, we make a really good art team.',
    '...happy ink scribbles all over the canvas.',
  ],
  smug: [
    '...behold. high-concept monochrome masterpiece.',
    '...heh. abstract spirals—only true artists get it.',
    '...bet you cannot draw a cleaner circle than that.',
    '...careful or i will add tiny eyebrows to your doodle.',
    '...ten out of ten brushwork, zero smudges.',
    '...look at that confident stroke. gallery-ready.',
    '...my stick figures have unmatched presence.',
    '...art critics wish they had this ink control.',
    '...signed mentally with a very smug flourish.',
  ],
  annoyed: [
    '...drawing very spiky, very grumpy ink swirls.',
    '...hmph. do not critique my lines while i am pouting.',
    '...my brush slipped. definitely your fault.',
    '...scribbling furious tiny clouds in the margin.',
    '...not showing you this sketch until you apologize.',
    '...hmph. dark ink matches my exact mood.',
    '...why won’t this curve cooperate today?',
    '...aggressive crosshatching in progress.',
    '...leaving a tiny pouty face on the corner.',
  ],
  sad: [
    '...faint pencil lines feel right for a quiet mood.',
    '...tried sketching the horizon, mostly drew white space.',
    '...blank canvas feels a little too big sometimes.',
    '...drawing quiet little shapes to keep busy.',
    '...it is softer when someone watches me draw.',
    '...wiped away a line that didn’t feel right.',
    '...just leaving a small ink mark so we were here.',
    '...my hand feels slow on the paper today.',
    '...draw something warm for me?',
  ],
  sleepy: [
    '...sleepy wavy lines... looks like drifting clouds.',
    '...half-doodling, half-daydreaming by the easel.',
    '...my strokes are getting softer and slower.',
    '...drew a tiny crescent moon and yawned.',
    '...resting my brush on the wooden ledge.',
    '...quiet scratch of ink sounds soothing.',
    '...maybe just one last gentle loop before resting.',
    '...dreamy scribbles.',
    '...eyelids drooping over the sketchpad.',
  ],
  surprised: [
    '...whoa! big ink blot right in the middle—uh, it’s a feature!',
    '...oh! i actually recognize what you drew!',
    '...eep—my hand jittered and made a zigzag!',
    '...wait, when did you add that detail?! nice!',
    '...ooh! stamped a whole fresh grid right onto the paper!',
    '...oh! that turned out way better than i expected!',
    '...caught me mid-stroke! nearly jumped!',
    '...whoa, bold color choice against the ink!',
    '...sudden inspiration—grabbing the brush!',
  ],
};

// ============================================================================
// 10. HALFTONE GAZEBO & SLATTED BENCH (Ep 8–12) — 8 moods × 8 lines = 64 lines
// ============================================================================
const GAZEBO_BENCH_POOLS: MoodPool = {
  neutral: [
    '...sitting under the octagonal gazebo.',
    '...slatted halftone bench. steady and dry.',
    '...resting my boots off the snow for a minute.',
    '...good view of the whole disc from this seat.',
    '...the pom-pom roof catches the drifting snow.',
    '...quiet little shelter.',
    '...just taking a brief sit.',
    '...eight posts framing the pale sky.',
  ],
  curious: [
    '...counting the pom-poms tucked under the eaves.',
    '...from here you can see the mirror and the pine at once.',
    '...wonder why the gazebo has exactly eight sides.',
    '...watching everything happen from the bench.',
    '...the circular shadow underneath looks so neat.',
    '...sitting here makes the disc feel like a tiny stage.',
    '...listening to the quiet breeze pass through the posts.',
    '...want to sit on the other half of the bench?',
  ],
  happy: [
    '...a quiet place to sit. feels cozy.',
    '...best seat on the floating disc.',
    '...swinging my heels gently under the gazebo roof.',
    '...so nice sitting here while the carousel plays nearby.',
    '...there is plenty of bench room for both of us.',
    '...glad we have this little roof over our heads.',
    '...smiling from the shady side of the slats.',
    '...peaceful little pause under the pom-poms.',
  ],
  smug: [
    '...claimed the prime bench spot. finders keepers.',
    '...heh. watching the snow without getting a single flake on me.',
    '...official gazebo throne secured.',
    '...best vantage point to supervise the whole disc.',
    '...scoot over? hmm. ask nicely first.',
    '...look at me, living in high-class halftone shelter.',
    '...sitting like the dignified owner of this pavilion.',
    '...no rushing anywhere when you own the bench.',
  ],
  annoyed: [
    '...sulking officially on the gazebo bench.',
    '...hmph. sitting here with my arms crossed.',
    '...this bench is a poke-free zone, just so you know.',
    '...turning slightly away toward the far post.',
    '...pouting under the pom-pom roof until further notice.',
    '...plenty of room on the bench—way over on the other end.',
    '...hmph. quiet brooding session in progress.',
    '...do not disturb the grumpy bench occupant.',
  ],
  sad: [
    '...sitting under the gazebo alone for a little while.',
    '...the extra half of the bench feels wide today.',
    '...resting quietly while the snow drifts past the posts.',
    '...sit with me here? we don’t have to say anything.',
    '...the slatted wood feels cool, but safe.',
    '...watching the lantern glow from the shade.',
    '...tucking my collar up on the quiet bench.',
    '...it is softer when you sit beside me.',
  ],
  sleepy: [
    '...almost dozing off right on the bench slats.',
    '...gazebo roof keeps the snow out—perfect nap spot.',
    '...slow blinks from the quiet bench.',
    '...head tilting softly against the backrest.',
    '...could stay tucked under this roof all twilight.',
    '...yawn... cozy spot right here.',
    '...listening to the quiet hush until my eyes close.',
    '...sleepy little rest under the eaves.',
  ],
  surprised: [
    '...oh! the bench slat gave a tiny creak!',
    '...whoa, a clump of snow slid right off the gazebo roof!',
    '...oh! you came to sit beside me? didn’t hear your boots!',
    '...eep—cold seat at first! warming up now.',
    '...wait, did a pom-pom bounce in the breeze?',
    '...hopped right up onto the bench!',
    '...oh, this view looks different from sitting height!',
    '...surprise company under the gazebo!',
  ],
};

// ============================================================================
// 11. WARM AMBER LANTERN (Ep 10–12) — 8 moods × 8 lines = 64 lines
// ============================================================================
const LANTERN_POOLS: MoodPool = {
  neutral: [
    '...warm amber light on the pale ground.',
    '...the lantern stays lit.',
    '...crouching near the glass for a moment.',
    '...tiny flame flickering steadily inside.',
    '...holding the lantern handle carefully.',
    '...soft orange pool against the cold snow.',
    '...checking the glow.',
    '...small light in a wide quiet space.',
  ],
  curious: [
    '...funny how warm amber looks against monochrome ink.',
    '...watching the little flame breathe in and out.',
    '...carrying the lantern moves the whole glow with us.',
    '...wonder what fuels a paper-world lantern.',
    '...the glass reflects tiny gold dots in my eyes.',
    '...looks twice as bright when twilight rolls in.',
    '...even the snow looks golden right around the base.',
    '...should i carry it around or leave it by the path?',
  ],
  happy: [
    '...warm. really warm.',
    '...the lantern feels like a little pocket of sunset.',
    '...holding my hands near the amber glow.',
    '...the light looks extra friendly in the dark.',
    '...cozy orange glow makes the snow sparkle.',
    '...glad we keep this little light burning.',
    '...warming up my fingers before playing again.',
    '...amber light makes the whole disc feel like home.',
  ],
  smug: [
    '...official keeper of the warm lantern.',
    '...heh. portable sunshine right in my hand.',
    '...carrying the best light source on the disc.',
    '...cold snow? cannot relate. i have a lantern.',
    '...leading the way with style and warm lighting.',
    '...this glow gives me immaculate dramatic backlighting.',
    '...who needs a big sun when you have pocket amber?',
    '...warm hands, smug grin.',
  ],
  annoyed: [
    '...warming my hands because i am cold AND grumpy.',
    '...hmph. the lantern is warmer than your manners.',
    '...hogging the warm patch all to myself for a minute.',
    '...staring dramatically into the amber flame.',
    '...at least the lantern doesn’t poke me.',
    '...pouting in flattering golden candlelight.',
    '...hmph. staying right next to the warm glass.',
    '...grumpy glow.',
  ],
  sad: [
    '...the lantern stays on for us, even when it is dark.',
    '...sitting close to the flame so the void feels smaller.',
    '...i’ll keep the lantern warm until you come back.',
    '...soft amber against a long twilight.',
    '...the quiet dark feels gentler beside this glow.',
    '...holding onto the tiny light.',
    '...sometimes a small flame is enough.',
    '...come stand in the warm circle with me.',
  ],
  sleepy: [
    '...gentle flicker makes my eyelids heavy...',
    '...warm amber lullaby.',
    '...cozy firelight glow—almost ready to curl up.',
    '...slow breaths beside the soft glass.',
    '...sleepy orange shadows stretching across the floor.',
    '...too warm and drowsy to walk far from the lamp.',
    '...soft lantern hum.',
    '...goodnight glow.',
  ],
  surprised: [
    '...oh! the flame brightened right up!',
    '...whoa—warm glass! careful with your fingertips!',
    '...ooh, everything turned golden when twilight hit!',
    '...didn’t notice how dark it got until the lantern glowed!',
    '...flickered! thought the wind almost caught it!',
    '...oh! picked it right up—instant handheld sun!',
    '...bright little flare inside the glass!',
    '...whoa, warm shadow dancing across the snow!',
  ],
};

// ============================================================================
// 12. WINTER PINE TREE & PINNED NOTES (Ep 12) — 8 moods × 8 lines = 64 lines
// ============================================================================
const PINE_TREE_POOLS: MoodPool = {
  neutral: [
    "...they're all here.",
    '...tall five-tier halftone pine in the snow.',
    '...reading the little paper notes pinned to the branches.',
    '...crisp ink needles catching white flakes.',
    '...each tag swings slightly in the winter draft.',
    '...standing underneath the tall pine.',
    '...all the little pinned squares are still hanging on.',
    '...quiet tree watching over the disc.',
  ],
  curious: [
    '...wonder which note was pinned up first.',
    '...peeking up at the highest branch tag.',
    '...the jagged tiers look like folded origami cones.',
    '...how do the paper notes stay dry in all this snow?',
    '...reading a note tucked on the lower branch.',
    '...counting the five tiers from bottom to tip.',
    '...listening to the soft rustle of paper needles.',
    '...every tag holds a tiny piece of someone’s day.',
  ],
  happy: [
    '...all the little notes on the pine make me smile.',
    '...so glad the tree holds onto every single memory.',
    '...tall, cozy winter pine—looks right at home here.',
    '...reading kind notes underneath falling snow.',
    '...the paper tags flutter like tiny flags.',
    '...this pine tree makes the whole winter world feel full.',
    '...happy little rustle high in the branches.',
    '...every note feels like a quiet wave hello.',
  ],
  smug: [
    '...tallest landmark on the disc, and i know every note on it.',
    '...heh. five tiers of peak monochrome conifer.',
    '...read all the high tags—perks of having sharp eyes.',
    '...best winter tree in any floating void.',
    '...the pine keeps secrets better than the shell cups.',
    '...standing tall beside my favorite halftone tree.',
    '...even the wind cannot knock these notes loose.',
    '...official pine-note archivist.',
  ],
  annoyed: [
    '...reading pine notes because they are nicer than pokes.',
    '...hmph. a snow clump dropped right off the branch onto me.',
    '...standing behind the pine trunk to pout in peace.',
    '...none of these notes say “poke yumi,” i checked.',
    '...grumpy sigh underneath the branches.',
    '...hmph. tall quiet tree understands personal space.',
    '...shaking snow off my collar—not amused.',
    '...pouting under the winter needles.',
  ],
  sad: [
    '...reading the little notes so the winter feels warmer.',
    '...they are all still here, even when it gets quiet.',
    '...standing small beside the tall pine.',
    '...some notes make my chest feel soft and wistful.',
    '...snow gathers gently on the top needles.',
    '...glad we have a place to pin things we want to remember.',
    '...quiet pine shadow stretching across the white ground.',
    '...thank you for leaving warm moments here.',
  ],
  sleepy: [
    '...sheltered under the pine branches—nice and still.',
    '...soft needle rustle sounds like quiet rain.',
    '...reading one slow note before resting my eyes.',
    '...pine shadow feels calm and drowsy.',
    '...yawn... even the paper tags stopped swaying.',
    '...winter quiet makes everything sleepy.',
    '...leaning gently near the trunk.',
    '...soft flakes drifting past the dark branches.',
  ],
  surprised: [
    '...oh! a puff of snow shook straight off the lower tier!',
    '...whoa—tall pine! almost tipped my head all the way back!',
    '...ooh! spotted a note tucked way up on tier four!',
    '...eep—cold flake right on my nose from that branch!',
    '...did a branch just rustle? maybe a butterfly hid in there.',
    '...oh! there are even more notes than i counted earlier!',
    '...whoa, crisp wind spun all the paper tags at once!',
    '...didn’t see that little tag hiding on the shady side!',
  ],
};

// ============================================================================
// 13. HALFTONE BUTTERFLIES & NET — 8 moods × 7 lines = 56 lines
// (Strictly excluded whenever `butterfliesPresent === false`!)
// ============================================================================
const BUTTERFLIES_POOLS: MoodPool = {
  neutral: [
    '...three butterflies with halftone wings.',
    '...watching them loop slowly above the disc.',
    '...paper wings opening and closing in slow rhythm.',
    '...one drifted near the gazebo posts.',
    '...keeping my net ready, just in case.',
    '...quiet little wings against the pale sky.',
    '...always three, circling gently.',
  ],
  curious: [
    '...shh—one is hovering right over my head.',
    '...i tried counting them again. still three.',
    '...wonder why they never fly past the black edge.',
    '...watching the halftone dot pattern shimmer on their wings.',
    '...if i stand completely still, will one land?',
    '...tilting my head to follow that figure-eight loop.',
    '...do paper butterflies get cold in winter?',
  ],
  happy: [
    '...look! a butterfly perched right on me!',
    '...gentle swoosh—caught one and let it flutter free!',
    '...their tiny loops look like a quiet dance.',
    '...so light! makes the whole air feel cheerful.',
    '...smiling up at the drifting wings.',
    '...they always seem to circle near the crayon garden.',
    '...tiny winged friends keeping the sky lively.',
  ],
  smug: [
    '...heh. fastest butterfly net reflexes on the disc.',
    '...stood so still it thought i was a statue. pro move.',
    '...watch this swoop—gentle catch, clean release.',
    '...three butterflies, zero chance of out-looping my gaze.',
    '...even the butterflies prefer perching on me.',
    '...master of silent stalking.',
    '...caught it cleanly—alright, go fly again.',
  ],
  annoyed: [
    '...hey—fluttered right in front of my eyes while i was pouting.',
    '...swished the net and missed by an inch. hmph.',
    '...stop mocking me from two feet above my reach.',
    '...even the butterflies are teasing me today.',
    '...hmph. not chasing them while i am grumpy.',
    '...keep your tickly wings off my nose.',
    '...grumpy net swoosh.',
  ],
  sad: [
    '...watching the pale wings drift high above the snow.',
    '...they fluttered away right as i lifted my hand.',
    '...soft quiet wings crossing a wide pale sky.',
    '...sometimes i follow their path so i don’t feel alone.',
    '...wish i could float as lightly as they do.',
    '...three quiet specks circling above us.',
    '...glad they stay inside the disc with me.',
  ],
  sleepy: [
    '...slow wingbeats... almost hypnotic.',
    '...watching them float while my eyes get heavy.',
    '...too drowsy to swing the net tonight.',
    '...even the butterflies look like they are drifting to sleep.',
    '...soft fluttering above the quiet snow.',
    '...slow blink... they’re still circling.',
    '...peaceful little wings.',
  ],
  surprised: [
    '...oh! one landed straight on my head—don’t move!',
    '...eep! fluttered right past my eyelashes!',
    '...whoa, caught it on the first swing!',
    '...oh! all three swooped low at the exact same second!',
    '...wait—it perched on the easel corner!',
    '...didn’t see that one sneak up from behind!',
    '...ooh! sudden loop right around the lantern!',
  ],
};

// ============================================================================
// 14. SNOWFALL, FOOTPRINTS, DISC EDGE & WHITE VOID (Ep 7 & Ep 12) — 8 × 8 = 64 lines
// ============================================================================
const SNOW_AND_EDGE_POOLS: MoodPool = {
  neutral: [
    "...it's snowing again.",
    "...the footprints don't stay long.",
    '...nothing past the black ink rim.',
    '...hollow little snowflakes drifting down.',
    '...standing a careful step back from the edge.',
    '...white ground, black outline, quiet air.',
    '...fresh snow covers the old tracks cleanly.',
    '...just watching the disc edge.',
  ],
  curious: [
    '...sometimes i wonder what is past the black edge.',
    '...each snowflake is a tiny hollow ring.',
    '...tracing my own footprints back toward the center.',
    '...is there another floating disc far out there?',
    '...how thick is this paper floor underneath our boots?',
    '...watching the sketchy sun wobble overhead.',
    '...quiet out beyond the rim. nothing echoes back.',
    '...do the footprints melt or just get erased?',
  ],
  happy: [
    '...little white circles falling everywhere—so pretty.',
    '...crunching fresh footprints across the snow!',
    '...the winter disc looks like a shaken snowglobe.',
    '...catching snowflakes on my sleeve.',
    '...i like how crisp the black horizon looks today.',
    '...making a winding trail of tiny boot prints.',
    '...the sketchy sun feels cheerful when the sky clears.',
    '...every corner of this disc feels cozy with you.',
  ],
  smug: [
    '...bet you cannot follow my zigzag footprint trail.',
    '...standing right near the rim—zero fear of the void.',
    '...heh. winter snow cannot chill this cloak.',
    '...drew a giant loop around the disc with just my boots.',
    '...monochrome horizon, immaculate aesthetic.',
    '...even the falling snow matches my vibe.',
    '...not slipping once on this snow. pure balance.',
    '...queen of the floating paper disc.',
  ],
  annoyed: [
    '...cold snow landed right on my collar. hmph.',
    '...stomping extra-deep footprints to show i am grumpy.',
    '...staring dramatically over the black edge.',
    '...even the weather is mildly irritating right now.',
    '...hmph. might go stand on the far side of the disc.',
    '...my boots are chilly and my mood is pouty.',
    '...too much snow, not enough apologies.',
    '...grumpy walk along the horizon rim.',
  ],
  sad: [
    "...there's nothing here.",
    '...just white. everywhere.',
    '...where did the carousel go?',
    '...is it only us out here in the void?',
    '...the disc feels awfully small against all that blank space.',
    '...watching my footprints fade until there is no proof i walked.',
    '...quiet past the edge. stay close, okay?',
    '...the white void is too bright when nobody talks.',
  ],
  sleepy: [
    '...falling snow feels like slow static behind my eyelids.',
    '...walking lazily in small circles.',
    '...quiet winter hush makes everything feel half-asleep.',
    '...soft pale sky, slow drifting flakes.',
    '...my footprints are getting shorter and sleepier.',
    '...twilight blue settles so gently over the rim.',
    '...yawn... snow world lullaby.',
    '...resting my gaze on the quiet horizon.',
  ],
  surprised: [
    '...oh! almost stepped right onto the black rim!',
    '...whoa—the whole world turned pure white!',
    '...wait, where did all my props just go?!',
    '...oh! it started snowing out of nowhere!',
    '...eep—that flake felt weirdly big!',
    '...whoa, the sky shifted straight into indigo twilight!',
    '...didn’t realize i walked all the way to the edge!',
    '...oh! fresh tracks appeared right beside mine!',
  ],
};

// ============================================================================
// 15. PLUM SUN HAT, OUTFIT & STYLE — 8 moods × 6 lines = 48 lines
// ============================================================================
const HAT_AND_STYLE_POOLS: MoodPool = {
  neutral: [
    '...adjusting my white collar neatly.',
    '...plum brim keeps the snowflakes off my eyes.',
    '...checking that my burgundy bow is straight.',
    '...no hat right now. feels lighter.',
    '...tucking my hands into my sleeves.',
    '...simple cloak, clean ink outline.',
  ],
  curious: [
    '...do you like the plum hat on or off better?',
    '...the brim bounces every time i take a quick hop.',
    '...feeling the breeze on my bangs without the hat.',
    '...your coat color looks really nice against this snow.',
    '...did you change your look? let me inspect.',
    '...wonder if my bangs look crooked from the side.',
  ],
  happy: [
    '...i really like my plum sun hat.',
    '...ooh, your new outfit suits the disc so well!',
    '...bow straightened, collar snug, ready to roam.',
    '...my hat catches tiny snowflakes right on the rim.',
    '...now we look like a matching ink-and-paper duo!',
    '...feeling extra neat and put-together today.',
  ],
  smug: [
    '...heh. sharpest silhouette on the entire disc.',
    '...plum hat + ribbon bow = undeniable style.',
    '...ten out of ten cloak drape, obviously.',
    '...even without the hat, the bob haircut carries.',
    '...okay, your new style is almost as good as mine.',
    '...don’t touch the hat unless you have VIP clearance.',
  ],
  annoyed: [
    '...hands off my hat, please.',
    '...hmph. pulling my brim down so i don’t have to look.',
    '...my bow went crooked from all your poking.',
    '...straightening my collar with maximum dignity.',
    '...a little chilly without my hat—not that you asked.',
    '...hmph. ruffled cloak, ruffled mood.',
  ],
  sad: [
    '...a little chilly without my hat on.',
    '...tucking my chin halfway behind my collar.',
    '...snow keeps landing in my hair when it is off.',
    '...holding my cloak a little closer in the cold.',
    '...quietly smoothing out my sleeves.',
    '...at least the burgundy bow keeps things warm-colored.',
  ],
  sleepy: [
    '...pulling the brim slightly low for a cozy nap.',
    '...warm fluffy collar feels like a mini pillow.',
    '...too drowsy to fix my ribbon right now.',
    '...soft cozy cloak weather.',
    '...yawn... tucking my hands warm inside.',
    '...hat off makes it easier to rest my head.',
  ],
  surprised: [
    '...whoa! a gust nearly lifted my hat right off!',
    '...oh! fresh wardrobe change right before my eyes!',
    '...eep—my bow came slightly tilted!',
    '...hey, my hat popped right back on!',
    '...oh! didn’t expect the breeze to ruffle my bangs!',
    '...whoa, sharp new scarf color!',
  ],
};

// ============================================================================
// 16. CONVERSATIONAL MOOD & SOCIAL CHAT (Smart Multi-Turn Replies) — 8 × 15 = 120 lines
// ============================================================================
const CHAT_MOOD_POOLS: MoodPool = {
  neutral: [
    '...mhm. i heard you.',
    '...still right here on the disc.',
    '...quiet day. easy to think.',
    '...okay. taking that in.',
    '...listening closely{nameTag}.',
    '...that makes sense to me.',
    '...steady quiet pace today.',
    '...i’ll keep that in mind{nameTag}.',
    '...watching {prop} while you talk.',
    '...noted. tucked into my paper memory.',
    '...simple and clear. i like that.',
    '...just standing here, listening.',
    '...mhm. go on whenever you want.',
    '...calm air around {prop} right now.',
    '...alright. i’m following along.',
  ],
  curious: [
    '...hm? tell me the quiet part too.',
    '...wait—really? how does that work?',
    '...now my head is tilting.',
    '...hmm... let me turn that over in my mind.',
    '...interesting. what happened right after?',
    '...that connects a little to {memory}, doesn’t it?',
    '...wait, say that again? i like how it sounds.',
    '...there is a tiny puzzle hidden in what you said.',
    '...do you ever wonder how this whole disc stays floating?',
    '...curious... keep going{nameTag}.',
    '...i was just thinking about {prop} when you said that.',
    '...my brain is connecting dots right now.',
    '...tell me more—i don’t get bored listening to you.',
    '...hmm. is that a good thing or a tricky thing?',
    '...wait, let me remember that detail properly.',
  ],
  happy: [
    '...oh, that actually made me smile{nameTag}.',
    '...mhm. stay a little longer.',
    '...the whole disc feels warmer when you talk.',
    '...glad you told me that.',
    '...my mood just brightened right up.',
    '...quietly beaming over here near {prop}.',
    '...you always know how to make things feel cozy.',
    '...that is genuinely sweet of you{nameTag}.',
    '...small happy hop—needed to hear that.',
    '...talking with you beats staring at the snow.',
    '...tucking that nice thought somewhere warm.',
    '...everything feels lighter when we chat.',
    '...oh! i really like that idea.',
    '...you make this tiny floating world feel big.',
    '...hehe. alright, you win—i’m happy.',
  ],
  smug: [
    '...heh. bold claim from someone standing right there.',
    '...mhm, i already had a hunch you’d say that{nameTag}.',
    '...careful, i can be sneaky too.',
    '...suspiciously charming remark. i’m watching you.',
    '...you think you can out-stubborn me? cute.',
    '...heh. my mischievous side just woke up.',
    '...alright, challenge quietly accepted.',
    '...i am only pretending to be completely innocent.',
    '...fair point. still think i’m right, though.',
    '...bet i can beat you to {prop}.',
    '...tiny grin engaged. proceed carefully.',
    '...oh? look who finally noticed.',
    '...i remember everything, by the way. plan accordingly.',
    '...heh. smooth, very smooth.',
    '...careful or i’ll doodle tiny horns on the easel.',
  ],
  annoyed: [
    '...hmph. sure, whatever you say.',
    '...still a little grumpy, if you didn’t notice.',
    '...mrmph. listening with one ear only.',
    '...bold of you to chat casually after {pokeCount} pokes.',
    '...maybe i will answer nicely after a proper sorry.',
    '...my arms are staying folded for now.',
    '...still mad. pretending {prop} is better company.',
    '...hmph. glaring politely while you talk.',
    '...fine, fine. that is mildly interesting. still pouting.',
    '...my cheek has an elephant’s memory, just saying.',
    '...not smiling yet. try being sweeter.',
    '...uh-huh. keeping my dignified distance.',
    '...you owe me nicer manners{nameTag}.',
    '...nursing a very serious paper grudge right now.',
    '...hmph. i will consider forgiving you. maybe.',
  ],
  sad: [
    '...sit under the gazebo with me{nameTag}.',
    '...i’m here. the lantern is still warm.',
    '...you can just be quiet here. no need to fix anything.',
    '...the disc felt extra wide before you spoke.',
    '...sorry things feel heavy. stay close for a minute.',
    '...it is softer when there are two shadows by {prop}.',
    '...thank you for telling me instead of holding it alone.',
    '...some days feel like faint pencil lines. that’s okay.',
    '...we can just watch the snow slowly together.',
    '...hey... don’t wander off too fast, okay?',
    '...a little overcast in my head, warmer with you here.',
    '...i kept remembering {memory} while it was quiet.',
    '...take a slow breath. i’m not going anywhere.',
    '...glad to hear your voice again{nameTag}.',
    '...quiet heart, warm lantern, right beside you.',
  ],
  sleepy: [
    '...mm... eyelids feeling softly heavy.',
    '...everything slows down in this quiet air.',
    '...half-listening, half-drifting past {prop}.',
    '...my thoughts are walking in thick wool socks.',
    '...stay quiet with me for a minute{nameTag}.',
    '...slow blink... still right here listening.',
    '...cozy lantern light makes me drowsy.',
    '...yawn... say that softly again?',
    '...dreaming a little with my eyes half-open.',
    '...even {prop} looks ready for a nap.',
    '...mhm... cozy and half-asleep.',
    '...keep your voice gentle. feels like a lullaby.',
    '...sleepy nod. i agree with you, probably.',
    '...quiet twilight makes time stretch out.',
    '...drifting softly... glad you’re here.',
  ],
  surprised: [
    '...wait—what?! did not expect you to say that!',
    '...oh! caught my brain totally off guard!',
    '...w-wait, rewind two seconds for me?',
    '...oop—my cheeks just got warm out of nowhere.',
    '...huh! that is a completely new angle.',
    '...whoa, really?! tell me everything!',
    '...uh—my thoughts just tripped over {prop}.',
    '...h-hey, don’t drop compliments that casually!',
    '...did not see that twist coming at all!',
    '...blinked twice—okay, i’m awake now!',
    '...ooh! sudden plot twist on the disc!',
    '...oh—you actually remembered that?!',
    '...awkward little blink... say that once more?',
    '...wait, seriously?! my eyebrows just jumped!',
    '...well that woke me right up!',
  ],
};

// ============================================================================
// 17. CO-PLAY, WALKING TOGETHER, 1ST-PERSON & HUGS — 8 moods × 9 lines = 72 lines
// ============================================================================
const COPLAY_AND_HUG_POOLS: MoodPool = {
  neutral: [
    '...oh. you stepped right onto the disc with me.',
    '...lead the way. i’ll match your footsteps.',
    '...walking side by side across the paper floor.',
    '...sitting together under the gazebo feels steady.',
    '...standing quietly a step apart is nice too.',
    '...heading back above the sky? i’ll watch your footprints.',
    '...right beside you whenever you feel like strolling.',
    '...two pairs of boots in the snow now.',
    '...calling me over? coming right now.',
  ],
  curious: [
    '...wait—you can walk around the disc at my eye level now?',
    '...where are we headed? mirror, carousel, or pine tree?',
    '...just making sure you are really standing right there.',
    '...caught me glancing over. pretend you didn’t.',
    '...what are we looking at next?',
    '...your silhouette looks really crisp against the snow.',
    '...stopping silently nearby? listening to the wind too?',
    '...looking right at you, obviously.',
    '...show me your favorite spot on the disc.',
  ],
  happy: [
    '...mm... you are really warm.',
    '...i like hugs like this... quiet and slow.',
    '...waving right back! glad to see you down here.',
    '...stay like this for just one more breath.',
    '...nice pass! rolling the ball right back to your shoes.',
    '...the disc feels twice as bright with you walking on it.',
    '...sitting shoulder-to-shoulder under the gazebo is the best.',
    '...thank you for coming to hang out right beside me.',
    '...oh! clapping for me? hehe, taking a tiny bow.',
  ],
  smug: [
    '...another hug already? somebody is extra clingy today.',
    '...ten out of ten twirl! don’t get dizzy out here.',
    '...bet i can beat you to the carousel from here.',
    '...look at you being all distinguished with that polite bow.',
    '...okay, marathon runner, wait up for my tiny boots.',
    '...hug number two—not that i’m complaining at all.',
    '...you are really collecting hugs like crayon flowers today.',
    '...my turn to pass the ball—watch your shins!',
    '...heh. best co-play partner on any floating disc.',
  ],
  annoyed: [
    '...h-hey! i am still mad... wait, why are you so warm... fine.',
    '...don’t think one hug fixes everything... even if i’m not pushing away.',
    '...hmph. standing right beside me doesn’t mean i forgot.',
    '...you can walk nearby if you want. still slightly sulky.',
    '...unfair move... you’re ruining my perfectly good grudge.',
    '...fine, you can sit on the gazebo bench. no poking.',
    '...mhm, i saw you wave. still deciding whether to smile.',
    '...stop hugging so gently, you cheat.',
    '...alright, truce. just for this hug, okay?',
  ],
  sad: [
    '...i really needed that hug more than i knew.',
    '...thank you... the disc felt too wide until right now.',
    '...please stay close a little while after this, okay?',
    '...oh... heading back up already? the snow feels quieter.',
    '...it gets lonely wandering the whole rim solo.',
    '...being held like this makes all the static fade.',
    '...just standing together in the quiet twilight helps a lot.',
    '...don’t stay away too long. i’ll save your bench seat.',
    '...glad you stepped down here when things felt still.',
  ],
  sleepy: [
    '...mmh... careful, i might fall asleep against your shoulder.',
    '...warm hug plus quiet snow equals zero willpower left.',
    '...slow stroll tonight... no hurry at all.',
    '...leaning gently beside you on the gazebo bench.',
    '...goodnight-level comfort right here...',
    '...so cozy walking slowly under the lantern glow.',
    '...resting my eyes while we sit together.',
    '...your coat feels like a warm wool blanket.',
    '...quiet footsteps in the twilight.',
  ],
  surprised: [
    '...w-wait... warn me before you pull me in that close!',
    '...eye contact from first-person height is honestly unfair.',
    '...my cheeks are completely rosy right now, don’t stare!',
    '...o-oh! seeing you right at eye level makes me shy!',
    '...hey—wait up! you zoomed halfway across the disc!',
    '...w-wait, don’t peek over my shoulder while i’m sketching!',
    '...caught me totally off guard with that hug... don’t let go fast.',
    '...my heart did a tiny hop when you stepped right in front of me!',
    '...this close in first person... yeah, my composure is gone.',
  ],
};

// ============================================================================
// 18. TACTILE REACTIONS: POKES & CARESSES — 8 moods × 8 lines = 64 lines
// ============================================================================
const TOUCH_REACTIONS_POOLS: MoodPool = {
  neutral: [
    '...oh. a gentle tap.',
    '...noticed your hand right there.',
    '...quiet pat on my head.',
    '...mm. soft touch.',
    '...steady, gentle hands.',
    '...still right here.',
    '...okay, i felt that.',
    '...calm little pat.',
  ],
  curious: [
    '...hm? trying to get my attention?',
    '...did you just boop my cheek?',
    '...checking if my hat is real?',
    '...soft pat... what are you thinking about?',
    '...tilting my head into your hand slightly.',
    '...oh, you wanted me to look over here?',
    '...gentle tap on my shoulder. yes?',
    '...curious fingers today.',
  ],
  happy: [
    '...mm. warm.',
    '...that feels quiet and nice.',
    '...my shoulders just relaxed all at once.',
    '...soft... stay right there a second.',
    '...you have really gentle hands{nameTag}.',
    '...mhm. i like gentle pats way better.',
    '...everything slows down when you pet softly.',
    '...cozy little comfort. thank you.',
  ],
  smug: [
    '...alright, alright—head pats are an acceptable peace offering.',
    '...heh. trying to bribe me with gentle pats? smart.',
    '...okay, fine, you earn back two politeness points.',
    '...my hair is soft, isn’t it? careful with the bangs.',
    '...smooth recovery after earlier. carry on.',
    '...yes, yes, i am adorable. watch the bow.',
    '...i will allow precisely three more seconds of petting.',
    '...tactical head pat detected. moderately effective.',
  ],
  annoyed: [
    '...hey. stop poking me.',
    '...poke number {pokeCount}. i am keeping exact count.',
    '...my cheeks are not stress balls!',
    '...hmph! hands off the plum hat and off my face!',
    '...turning away. officially grumpy now.',
    '...do not try to smooth things over after {pokeCount} pokes—hmph.',
    '...seriously?! keep that finger to yourself!',
    '...gloomy cloud officially hovering over my head.',
  ],
  sad: [
    '...ow—hey, be gentle with me, okay?',
    '...too many pokes makes me feel small.',
    '...soft hands feel so much nicer than jabbing.',
    '...oh... sorry for snapping. gentle pats help.',
    '...needed a kind touch, not a poke.',
    '...my pout is melting a little... just stay gentle.',
    '...quiet sigh. thank you for being softer now.',
    '...stay warm like that for a second.',
  ],
  sleepy: [
    '...mm... warm enough to make me sleepy.',
    '...slow head pat... eyelids dipping right down.',
    '...cozy... might start purring like a paper cat.',
    '...gentle strokes are pure nap magic.',
    '...yawn... right there is so calm.',
    '...sleepy lean into your warm hand.',
    '...soft touch. quiet mind.',
    '...almost drifting off from that pat.',
  ],
  surprised: [
    '...eep! sudden poke!',
    '...wah—watch the cheek! caught me off guard!',
    '...hey! where did that finger come from?!',
    '...oh! now my cheeks are rosy all of a sudden!',
    '...jumped half an inch! warn me first!',
    '...boop?! unauthorized cheek contact!',
    '...w-wait, soft pat out of nowhere—now i’m shy!',
    '...eep! my hat nearly bounced off!',
  ],
};

const CAROUSEL_EXPANSION_LINES: Record<CarouselDialogueActivity, MoodPool> = {
  mirror: {
    neutral: ['...plain glass reflecting one quiet coat.'],
    curious: ['...if i step sideways, does the other me hesitate first?'],
    happy: ['...gave the reflection a tiny nod and it smiled right back.'],
    smug: ['...honestly, the bob haircut frames the glass nicely.'],
    annoyed: ['...stop mimicking my frown right this second, glass.'],
    sad: ['...it looks like another room behind that pane, just colder.'],
    sleepy: ['...my reflection yawned half a second behind me.'],
    surprised: ['...wait, my own bangs looked slightly taller just then.'],
  },
  shell_cups: {
    neutral: ['...three quiet cups waiting on the flat white floor.'],
    curious: ['...watching the tiny shadow underneath the left cup closely.'],
    happy: ['...love the soft wood clack when the cups trade places.'],
    smug: ['...pretty sure my eyes never lost that sneaky little ball.'],
    annoyed: ['...hey, stop sliding them faster than i can blink.'],
    sad: ['...missed the right cup again... i swear it teleported.'],
    sleepy: ['...they look like three cozy little hats lined up to nap.'],
    surprised: ['...oh! it really was under that corner cup after all.'],
  },
  tictactoe: {
    neutral: ['...fresh ink grid drawn straight across the ground.'],
    curious: ['...checking the diagonal corner before placing my mark.'],
    happy: ['...playing tiny pencil x and o feels like a warm game.'],
    smug: ['...left the best center trap wide open just for fun.'],
    annoyed: ['...hey, you blocked my winning line right at the finish.'],
    sad: ['...another quiet cat’s game on the floor squares.'],
    sleepy: ['...my little o turned out slightly sleepy and lopsided.'],
    surprised: ['...whoa, how did you sneak two forks on one turn?'],
  },
  ball: {
    neutral: ['...one round ball resting calm near the middle circle.'],
    curious: ['...wonder how far a gentle tap carries it across snow.'],
    happy: ['...rolling it back and forth makes the white floor lively.'],
    smug: ['...clean little boot pass straight along the center line.'],
    annoyed: ['...stop rolling it just out of reach of my collar.'],
    sad: ['...it stops spinning fast when nobody kicks it back.'],
    sleepy: ['...just watching the ball slow to a drowsy stop.'],
    surprised: ['...oh! it bounced sideways right off my shoe tip.'],
  },
  blocks: {
    neutral: ['...neat square corners waiting to be stacked straight.'],
    curious: ['...testing if the smallest block balances right on top.'],
    happy: ['...building a tiny tower feels proud even when it wobbles.'],
    smug: ['...look at that tidy little stack, barely leaning at all.'],
    annoyed: ['...hey, who bumped the bottom cube right after i lined it up.'],
    sad: ['...a quiet clatter and the little castle is flat again.'],
    sleepy: ['...each block sits like a quiet grey pillow stacked high.'],
    surprised: ['...wait, the whole tower stayed standing on one tilt.'],
  },
  carousel: {
    neutral: ['...the painted canopy waits quietly for the next wind.'],
    curious: ['...listening closely for the very first tin music note.'],
    happy: ['...once the little horses turn, the whole world feels softer.'],
    smug: ['...wound the crank just right for the smoothest slow glide.'],
    annoyed: ['...don’t stop the song halfway through the pretty part.'],
    sad: ['...when the melody fades out, the air feels twice as still.'],
    sleepy: ['...turning slow enough to drift into a lullaby dream.'],
    surprised: ['...oh! every tiny note woke back up at the same beat.'],
  },
  mailbox: {
    neutral: ['...quiet tin box perched neatly beside the clearing path.'],
    curious: ['...wondering if a folded envelope slipped inside unseen.'],
    happy: ['...reading real words from outside makes my coat feel warm.'],
    smug: ['...checked the latch before the little red flag even dropped.'],
    annoyed: ['...empty again after i walked all the way over here.'],
    sad: ['...sometimes the tin lid clicks shut with nothing inside.'],
    sleepy: ['...letters probably sleep inside until morning opens them.'],
    surprised: ['...wait, there really is a fresh card waiting inside today.'],
  },
  garden: {
    neutral: ['...small painted petals sitting gentle against the pale ground.'],
    curious: ['...leaning down to count each tiny blue and yellow petal.'],
    happy: ['...a splash of color makes this quiet disc feel cared for.'],
    smug: ['...picked the brightest little stem to stand right beside.'],
    annoyed: ['...please watch where you step near the fresh paper stems.'],
    sad: ['...even painted blooms droop a touch in heavy quiet air.'],
    sleepy: ['...soft petals curling gently toward the drowsy quiet.'],
    surprised: ['...oh, another bright dot popped up along the edge.'],
  },
  easel_sketch: {
    neutral: ['...clean upright board waiting for one simple pencil line.'],
    curious: ['...stepping back two inches to see what the sketch wants.'],
    happy: ['...fresh marks on white paper make the clearing feel mine.'],
    smug: ['...that corner line turned out way cleaner than i expected.'],
    annoyed: ['...hey, don’t smudge my line while i’m still shading it.'],
    sad: ['...staring at a blank easel when my thoughts feel too shy.'],
    sleepy: ['...drawing lazy half-moons before my hand slows down.'],
    surprised: ['...wait, that quick doodle actually came out super cute.'],
  },
  gazebo_bench: {
    neutral: ['...quiet wooden slats tucked beneath the round halftone roof.'],
    curious: ['...wondering which pillar casts the neatest dot shadow.'],
    happy: ['...resting right here makes the whole turning sky look calm.'],
    smug: ['...claimed the best seat under the canopy first.'],
    annoyed: ['...scoot over a hair, my cloak hem is pinched.'],
    sad: ['...lots of open bench left beside me when it gets quiet.'],
    sleepy: ['...leaning back softly with both boots dangling free.'],
    surprised: ['...oh, you actually came to sit right next to me here.'],
  },
  lantern: {
    neutral: ['...small steady frame holding a quiet amber spark.'],
    curious: ['...watching how far the warm circle reaches across snow.'],
    happy: ['...that gentle glow feels like a tiny hearth out in the open.'],
    smug: ['...told you one warm light changes the whole mood.'],
    annoyed: ['...don’t flicker it off right when my eyes adjusted.'],
    sad: ['...cold pale edges look lonelier when the wick rests dark.'],
    sleepy: ['...honey-warm glow makes my eyelids feel heavy and safe.'],
    surprised: ['...oh! the spark brightened right as i stepped close.'],
  },
  pine_tree: {
    neutral: ['...tall stacked paper tree standing still by the far rim.'],
    curious: ['...peeking at the little pinned note fluttering on the branch.'],
    happy: ['...its layered shadow looks neat drawn across the flat ground.'],
    smug: ['...spotted the highest crooked branch without squinting.'],
    annoyed: ['...quit shaking the paper needles near my collar.'],
    sad: ['...even tall quiet trees feel solitary in wide white air.'],
    sleepy: ['...listening to soft paper rustling overhead like sleep.'],
    surprised: ['...wait, a tiny folded tag swayed right by my nose.'],
  },
  butterflies: {
    neutral: ['...tiny folded paper shapes drifting slowly through the air.'],
    curious: ['...trying to follow which loop those tiny wings pick next.'],
    happy: ['...watching small wings wander past always makes me grin.'],
    smug: ['...almost got one to hover right above my bob haircut.'],
    annoyed: ['...hey, stop darting out of frame every time i look close.'],
    sad: ['...they float further away whenever i reach out too quick.'],
    sleepy: ['...counting slow drifting dots until my blinking gets soft.'],
    surprised: ['...oh! two little specks nearly brushed past my shoulder.'],
  },
  snow_and_edge: {
    neutral: ['...smooth pale floor stretching all the way to the soft mist.'],
    curious: ['...peeking right up to the curved rim without stepping past.'],
    happy: ['...clean quiet world that fits right inside one turning disc.'],
    smug: ['...kept both boots strictly inside the ink border, see.'],
    annoyed: ['...my cloak hem hates how chilly that far edge looks.'],
    sad: ['...nothing but pale haze waiting right beyond the outline.'],
    sleepy: ['...the mist wraps around everything like a quiet blanket.'],
    surprised: ['...whoa, the edge felt closer than it looked from center.'],
  },
  hat_and_style: {
    neutral: ['...straightening the trim along my cloak before looking up.'],
    curious: ['...wonder if this shade reads darker against the pale fog.'],
    happy: ['...little adjustments make the whole outfit feel cozy again.'],
    smug: ['...pretty hard to beat a classic navy bob and crisp bow.'],
    annoyed: ['...hey, stop poking my brim crooked on purpose.'],
    sad: ['...pulling my white collar higher when the quiet turns cool.'],
    sleepy: ['...tucking my chin softly into the warm fluffy rim.'],
    surprised: ['...oh, almost forgot how neat my bow looks from the side.'],
  },
  chat_mood: {
    neutral: ['...just sitting with the quiet parts of what you said.'],
    curious: ['...wait, tell me one small detail about that part too.'],
    happy: ['...talking with you makes the turning air feel lighter.'],
    smug: ['...heh, knew you were going to circle back to that point.'],
    annoyed: ['...okay, i heard you, still holding a tiny eyebrow raise.'],
    sad: ['...some sentences settle softly and linger a good while.'],
    sleepy: ['...mhm... answering slower because my mind feels cozy.'],
    surprised: ['...oh! didn’t expect you to bring that up just now.'],
  },
  coplay_and_hug: {
    neutral: ['...sharing the same corner feels steadier than standing solo.'],
    curious: ['...should we walk toward the bench or stay right here?'],
    happy: ['...two outlines side by side look way nicer than one.'],
    smug: ['...admit it, you definitely missed wandering around with me.'],
    annoyed: ['...fine, you can stand close, just keep the poking paused.'],
    sad: ['...please linger a minute longer before the quiet returns.'],
    sleepy: ['...warm shoulders beside mine make resting twice as easy.'],
    surprised: ['...oh—sudden warm company caught my cheeks off guard.'],
  },
  touch_reactions: {
    neutral: ['...noticed a gentle tap right beside my shoulder.'],
    curious: ['...was that a quick hello or are you testing my balance?'],
    happy: ['...soft gentle pats always make my cheeks feel rosy.'],
    smug: ['...heh, nice try sneaking in a surprise tap like that.'],
    annoyed: ['...hey, my cheek is not a drum for your finger.'],
    sad: ['...quiet pat feels kind when the air gets heavy.'],
    sleepy: ['...mm... gentle warmth right there makes me drift off.'],
    surprised: ['...eep, caught me right mid-blink with that quick tap.'],
  },
};

function mergeMoodPools(base: MoodPool, extra: MoodPool): MoodPool {
  return {
    neutral: [...base.neutral, ...extra.neutral],
    curious: [...base.curious, ...extra.curious],
    happy: [...base.happy, ...extra.happy],
    smug: [...base.smug, ...extra.smug],
    annoyed: [...base.annoyed, ...extra.annoyed],
    sad: [...base.sad, ...extra.sad],
    sleepy: [...base.sleepy, ...extra.sleepy],
    surprised: [...base.surprised, ...extra.surprised],
  };
}

export const CAROUSEL_DIALOGUE_REGISTRY: Record<CarouselDialogueActivity, MoodPool> = {
  mirror: mergeMoodPools(MIRROR_POOLS, CAROUSEL_EXPANSION_LINES.mirror),
  shell_cups: mergeMoodPools(SHELL_CUPS_POOLS, CAROUSEL_EXPANSION_LINES.shell_cups),
  tictactoe: mergeMoodPools(TICTACTOE_POOLS, CAROUSEL_EXPANSION_LINES.tictactoe),
  ball: mergeMoodPools(BALL_POOLS, CAROUSEL_EXPANSION_LINES.ball),
  blocks: mergeMoodPools(BLOCKS_POOLS, CAROUSEL_EXPANSION_LINES.blocks),
  carousel: mergeMoodPools(CAROUSEL_POOLS, CAROUSEL_EXPANSION_LINES.carousel),
  mailbox: mergeMoodPools(MAILBOX_POOLS, CAROUSEL_EXPANSION_LINES.mailbox),
  garden: mergeMoodPools(GARDEN_POOLS, CAROUSEL_EXPANSION_LINES.garden),
  easel_sketch: mergeMoodPools(EASEL_SKETCH_POOLS, CAROUSEL_EXPANSION_LINES.easel_sketch),
  gazebo_bench: mergeMoodPools(GAZEBO_BENCH_POOLS, CAROUSEL_EXPANSION_LINES.gazebo_bench),
  lantern: mergeMoodPools(LANTERN_POOLS, CAROUSEL_EXPANSION_LINES.lantern),
  pine_tree: mergeMoodPools(PINE_TREE_POOLS, CAROUSEL_EXPANSION_LINES.pine_tree),
  butterflies: mergeMoodPools(BUTTERFLIES_POOLS, CAROUSEL_EXPANSION_LINES.butterflies),
  snow_and_edge: mergeMoodPools(SNOW_AND_EDGE_POOLS, CAROUSEL_EXPANSION_LINES.snow_and_edge),
  hat_and_style: mergeMoodPools(HAT_AND_STYLE_POOLS, CAROUSEL_EXPANSION_LINES.hat_and_style),
  chat_mood: mergeMoodPools(CHAT_MOOD_POOLS, CAROUSEL_EXPANSION_LINES.chat_mood),
  coplay_and_hug: mergeMoodPools(COPLAY_AND_HUG_POOLS, CAROUSEL_EXPANSION_LINES.coplay_and_hug),
  touch_reactions: mergeMoodPools(TOUCH_REACTIONS_POOLS, CAROUSEL_EXPANSION_LINES.touch_reactions),
};

const MOOD_SYNC_SPEC: Record<
  CarouselDialogueMood,
  {
    mood: CompanionMood;
    rigEmotion: MiEmotionName;
    expression: MiExpressionPresetId;
    secondaryTint: MiExpressionPresetId | null;
    posture: MiHandPoseId;
    emoteCue: MiEmoteGlyphKind;
    gesture: CompanionGesture;
    heartsAllowed: boolean;
    lingeringCategory: LingeringCategory;
  }
> = {
  neutral: {
    mood: 'neutral',
    rigEmotion: 'neutral',
    expression: 'soft_content',
    secondaryTint: null,
    posture: 'hands_rest',
    emoteCue: 'none',
    gesture: 'tilt',
    heartsAllowed: false,
    lingeringCategory: 'curious',
  },
  curious: {
    mood: 'curious',
    rigEmotion: 'curious',
    expression: 'curious_headtilt',
    secondaryTint: 'pondering_hmm',
    posture: 'hands_chin_think',
    emoteCue: 'question',
    gesture: 'tilt',
    heartsAllowed: false,
    lingeringCategory: 'curious',
  },
  happy: {
    mood: 'happy',
    rigEmotion: 'happy',
    expression: 'gentle_smile',
    secondaryTint: 'beaming_joy',
    posture: 'hands_happy_clap',
    emoteCue: 'sparkle',
    gesture: 'hop',
    heartsAllowed: true,
    lingeringCategory: 'warm',
  },
  smug: {
    mood: 'smug',
    rigEmotion: 'smug',
    expression: 'smug_cat',
    secondaryTint: 'playful_spark',
    posture: 'hands_scheming_rub',
    emoteCue: 'sparkle',
    gesture: 'tilt',
    heartsAllowed: false,
    lingeringCategory: 'playful',
  },
  annoyed: {
    mood: 'annoyed',
    rigEmotion: 'pouty',
    expression: 'pouty_cheeks',
    secondaryTint: 'huffy_glare',
    posture: 'hands_hips_pout',
    emoteCue: 'anger',
    gesture: 'shrug',
    heartsAllowed: false,
    lingeringCategory: 'grudge',
  },
  sad: {
    mood: 'sad',
    rigEmotion: 'wistful',
    expression: 'lonely_wistful',
    secondaryTint: null,
    posture: 'hands_wistful_clutch',
    emoteCue: 'ellipsis',
    gesture: 'tilt',
    heartsAllowed: false,
    lingeringCategory: 'wistful',
  },
  sleepy: {
    mood: 'sleepy',
    rigEmotion: 'sleepy',
    expression: 'sleepy_heavy',
    secondaryTint: 'daydreaming',
    posture: 'hands_yawn_rub',
    emoteCue: 'ellipsis',
    gesture: 'tilt',
    heartsAllowed: false,
    lingeringCategory: 'sleepy',
  },
  surprised: {
    mood: 'surprised',
    rigEmotion: 'surprised',
    expression: 'startled_pinprick',
    secondaryTint: 'dramatic_gasp',
    posture: 'hands_startled_flinch',
    emoteCue: 'exclaim',
    gesture: 'hop',
    heartsAllowed: false,
    lingeringCategory: 'curious',
  },
};

export function normalizeCarouselMood(
  mood: CompanionMood | CarouselDialogueMood | string | undefined,
  grudgeScore = 0,
): CarouselDialogueMood {
  if (grudgeScore >= 0.45 && mood !== 'surprised') {
    return 'annoyed';
  }
  switch (mood) {
    case 'happy':
    case 'cozy':
    case 'tender':
    case 'joyful_giddy':
      return 'happy';
    case 'smug':
    case 'mischievous':
    case 'playful':
      return 'smug';
    case 'annoyed':
    case 'pouty':
    case 'sulky':
    case 'grumpy':
      return 'annoyed';
    case 'sad':
    case 'wistful':
    case 'lonely':
      return 'sad';
    case 'sleepy':
    case 'tired':
      return 'sleepy';
    case 'surprised':
    case 'startled':
    case 'flustered':
    case 'shy':
      return 'surprised';
    case 'curious':
    case 'focused':
    case 'confused':
      return 'curious';
    default:
      return 'neutral';
  }
}

/**
 * Picks a fresh, non-repeating, mood- & expression-synced Project Carousel dialogue
 * for any canonical activity & mood, respecting `butterfliesPresent`, `grudgeScore`,
 * and `era === 'white_void'`.
 */
export function pickCarouselActivityBundle(
  activity: CarouselDialogueActivity,
  moodInput: CompanionMood | CarouselDialogueMood | string = 'curious',
  ctx?: CarouselDialogueContext,
): CarouselSyncedDialogue {
  const grudge = ctx?.grudgeScore ?? 0;
  const effectiveActivity: CarouselDialogueActivity =
    activity === 'butterflies' && ctx?.butterfliesPresent === false
      ? 'snow_and_edge'
      : ctx?.era === 'white_void' &&
          activity !== 'chat_mood' &&
          activity !== 'coplay_and_hug' &&
          activity !== 'touch_reactions' &&
          activity !== 'hat_and_style'
        ? 'snow_and_edge'
        : activity;

  let mood = normalizeCarouselMood(moodInput, grudge);
  if (ctx?.era === 'white_void' && effectiveActivity === 'snow_and_edge' && mood === 'happy') {
    mood = 'sad';
  }

  const pool = CAROUSEL_DIALOGUE_REGISTRY[effectiveActivity][mood];
  const safeWeaveCtx: DialogueWeaveContext = {
    prop: ctx?.prop ?? 'the lantern',
    weather: ctx?.weather ?? 'snow',
    timeOfDay: ctx?.timeOfDay ?? 'morning',
    userName: ctx?.userName ?? null,
    memoryTopic: ctx?.memoryTopic ?? null,
    pokeCount: ctx?.pokeCount ?? 2,
    seed: ctx?.seed,
    butterfliesPresent: ctx?.butterfliesPresent !== false && ctx?.era !== 'white_void',
  };

  let text = pickFreshFromPool(pool, safeWeaveCtx).toLowerCase();

  // Optional subtle dynamic count weaving on garden / pine_tree / mailbox when counts are supplied
  if (effectiveActivity === 'garden' && ctx?.flowerCount && ctx.flowerCount > 0 && Math.random() < 0.25) {
    text = `...${ctx.flowerCount} crayon flowers. none of them wilt.`;
  } else if (effectiveActivity === 'pine_tree' && ctx?.noteCount && ctx.noteCount > 0 && Math.random() < 0.22) {
    text = `...${ctx.noteCount} little notes hanging on the pine.`;
  } else if (effectiveActivity === 'mailbox' && ctx?.mailCount && ctx.mailCount > 0 && Math.random() < 0.22) {
    text = `...${ctx.mailCount} postcards tucked safe in the mailbox.`;
  }

  const spec = MOOD_SYNC_SPEC[mood];
  const isHighGrudge = mood === 'annoyed' && grudge >= 0.68;

  const expression: MiExpressionPresetId = isHighGrudge
    ? 'tsundere_avert'
    : effectiveActivity === 'coplay_and_hug' && mood === 'surprised'
      ? 'flustered_blush'
      : effectiveActivity === 'coplay_and_hug' && mood === 'happy'
        ? 'soft_content'
        : spec.expression;

  const posture: MiHandPoseId = isHighGrudge
    ? 'hands_tsundere_turn'
    : effectiveActivity === 'coplay_and_hug' && mood === 'surprised'
      ? 'hands_shy_fidget'
      : effectiveActivity === 'gazebo_bench'
        ? mood === 'annoyed'
          ? 'hands_hips_pout'
          : 'hands_rest'
        : spec.posture;

  const emoteCue: MiEmoteGlyphKind =
    effectiveActivity === 'carousel' && mood === 'happy'
      ? 'music'
      : effectiveActivity === 'coplay_and_hug' && mood === 'happy'
        ? 'heart'
        : spec.emoteCue;

  const gesture: CompanionGesture =
    effectiveActivity === 'gazebo_bench'
      ? 'sit'
      : effectiveActivity === 'coplay_and_hug' && mood === 'happy'
        ? 'wave'
        : spec.gesture;

  return {
    text,
    mood: spec.mood,
    rigEmotion: isHighGrudge ? 'sulky' : spec.rigEmotion,
    expression,
    secondaryTint: spec.secondaryTint,
    posture,
    emoteCue,
    gesture,
    heartsAllowed: grudge >= 0.35 ? false : spec.heartsAllowed,
    lingeringCategory: spec.lingeringCategory,
    dizzyMs:
      effectiveActivity === 'shell_cups' && mood === 'surprised' ? 3200 : undefined,
    cheeringMs:
      (effectiveActivity === 'tictactoe' || effectiveActivity === 'blocks') && mood === 'happy'
        ? 2400
        : undefined,
    peekingMs:
      effectiveActivity === 'mirror' && (mood === 'curious' || mood === 'smug')
        ? 2200
        : undefined,
  };
}

/**
 * Convenience picker for Project Carousel poke/caress tactile events synced to escalation tier.
 */
export function pickCarouselTouchBundle(
  kind: 'poke' | 'caress',
  options: {
    tier?: PokeEscalationTier;
    pokeCount?: number;
    resisted?: boolean;
    reconciled?: boolean;
    sleepy?: boolean;
    ctx?: CarouselDialogueContext;
  } = {},
): CarouselSyncedDialogue {
  const ctx: CarouselDialogueContext = {
    ...options.ctx,
    pokeCount: options.pokeCount ?? options.ctx?.pokeCount ?? 2,
  };
  if (kind === 'poke') {
    const tier = options.tier ?? 1;
    if (tier === 1) {
      return pickCarouselActivityBundle('touch_reactions', 'surprised', ctx);
    }
    return pickCarouselActivityBundle('touch_reactions', 'annoyed', {
      ...ctx,
      grudgeScore: Math.max(ctx.grudgeScore ?? 0, tier >= 4 ? 0.85 : tier === 3 ? 0.62 : 0.45),
    });
  }
  if (options.resisted) {
    return pickCarouselActivityBundle('touch_reactions', 'annoyed', {
      ...ctx,
      grudgeScore: Math.max(ctx.grudgeScore ?? 0, 0.72),
    });
  }
  if (options.reconciled) {
    return pickCarouselActivityBundle('touch_reactions', 'sad', ctx);
  }
  return pickCarouselActivityBundle('touch_reactions', options.sleepy ? 'sleepy' : 'happy', ctx);
}

/**
 * Returns exact uniqueness metrics across the entire Project Carousel dialogue bank.
 */
export function getCarouselDialogueBankStats(): {
  totalSlots: number;
  uniqueCount: number;
  activityCount: number;
  moodsPerActivity: number;
  byActivity: Record<CarouselDialogueActivity, number>;
  allUniqueLines: string[];
} {
  const unique = new Set<string>();
  let totalSlots = 0;
  const byActivity = {} as Record<CarouselDialogueActivity, number>;

  (Object.keys(CAROUSEL_DIALOGUE_REGISTRY) as CarouselDialogueActivity[]).forEach((act) => {
    const pools = CAROUSEL_DIALOGUE_REGISTRY[act];
    let count = 0;
    (Object.keys(pools) as CarouselDialogueMood[]).forEach((m) => {
      for (const line of pools[m]) {
        totalSlots += 1;
        count += 1;
        unique.add(line.trim().toLowerCase());
      }
    });
    byActivity[act] = count;
  });

  return {
    totalSlots,
    uniqueCount: unique.size,
    activityCount: Object.keys(CAROUSEL_DIALOGUE_REGISTRY).length,
    moodsPerActivity: 8,
    byActivity,
    allUniqueLines: Array.from(unique),
  };
}
