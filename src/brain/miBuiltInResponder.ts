/**
 * Smarter Zero-LLM Conversational & Behavioral Synthesizer (`miBuiltInResponder.ts`)
 * ----------------------------------------------------------------------------------
 * Runs automatically whenever Slot 1 Native LLM is NOT loaded (and Cloud Gemini is off).
 * Uses `miBuiltInCortex` (128-dim encoder + 64-dim GRU + 2-layer Residual MLP + 256-slot
 * Modern Hopfield Memory) combined with live 3D scene context (focused prop, nearest
 * landmark, weather, time of day, butterflies, floor/easel drawing, saved userName) to
 * synthesize authentic, quiet, lowercase Project Carousel-style Mi responses (3-14 words).
 *
 * Also exports `formatBuiltInCortexContextForLlm()` so when Slot 1 LLM IS active, it
 * receives live GRU mood state, Hopfield associations, and MoE trait stance without ever
 * replacing or overriding Slot 1.
 */

import type { CompanionGesture, CompanionMood, TimeOfDay } from '../types';
import type { MiEmoteGlyphKind, MiEmotionName } from '../components/MiCharacterModel';
import {
  routeDialogueExpression,
  type MiExpressionPresetId,
  type MiHandPoseId,
} from '../character/miExpressionRig';
import {
  miBuiltInCortex,
  type CortexDialogueStrategy,
  type CortexForwardOutput,
  type CortexLiveDrives,
  type CortexMoeTrait,
  type HopfieldRetrievalHit,
  type MiBuiltInCortex,
} from './miBuiltInCortex';

export interface BuiltInSceneContext {
  userText: string;
  userName?: string | null;
  recentTopic?: string | null;
  activeGame?: string | null;
  timeOfDay: TimeOfDay | 'dawn' | 'day' | 'dusk' | 'night';
  weather: 'breeze' | 'petals' | 'drizzle';
  focusedObject?: string | null;
  nearestLandmark?: string | null;
  hasDrawing?: boolean;
  drawingSummary?: string | null;
  butterflyNearby?: boolean;
  butterflyOnMi?: boolean;
  currentMood?: CompanionMood;
  sulkyActive?: boolean;
  recentTouch?: 'caress' | 'poke' | 'none';
  drives?: Partial<CortexLiveDrives>;
  slot2Embedding?: Float32Array | number[] | null;
  recalledMemories?: Array<{ text: string; score: number }>;
}

export interface BuiltInReplyResult {
  reply: string;
  mood: CompanionMood;
  rigEmotion: MiEmotionName;
  expressionPreset: MiExpressionPresetId;
  handPose: MiHandPoseId;
  emoteCue: MiEmoteGlyphKind;
  heartsAllowed: boolean;
  gesture: CompanionGesture;
  strategy: CortexDialogueStrategy;
  thought: string;
  actionSummary: string;
  cortexOutput: CortexForwardOutput;
  hopfieldHits: HopfieldRetrievalHit[];
}

const RECENT_REPLY_RING: string[] = [];
const MAX_RECENT_REPLIES = 14;

function pickFresh(candidates: readonly string[], seedHint = 0): string {
  if (candidates.length === 0) return 'mm... i am right here.';
  const fresh = candidates.filter((c) => !RECENT_REPLY_RING.includes(c));
  const pool = fresh.length > 0 ? fresh : candidates;
  const idx = Math.abs(Math.floor(seedHint * 97 + Date.now() / 37)) % pool.length;
  const picked = pool[idx];
  RECENT_REPLY_RING.push(picked);
  if (RECENT_REPLY_RING.length > MAX_RECENT_REPLIES) {
    RECENT_REPLY_RING.shift();
  }
  return picked;
}

export function resetBuiltInResponderHistory(): void {
  RECENT_REPLY_RING.length = 0;
}

function toCompanionMood(rig: MiEmotionName, strategy: CortexDialogueStrategy): CompanionMood {
  if (strategy === 'gentle_comfort') return 'sad';
  if (strategy === 'playful_tease') return 'smug';
  if (strategy === 'apology_forgive') return 'curious';
  if (strategy === 'greeting_soft' || strategy === 'warm_reciprocate' || strategy === 'remember_name') {
    return 'happy';
  }
  switch (rig) {
    case 'happy':
    case 'joyful_giddy':
    case 'tender':
    case 'cozy':
    case 'shy':
    case 'bashful_flustered':
      return 'happy';
    case 'curious':
    case 'awe_struck':
    case 'confused':
      return 'curious';
    case 'mischievous':
    case 'smug':
      return 'smug';
    case 'sad':
    case 'lonely':
    case 'wistful':
      return 'sad';
    case 'annoyed':
    case 'pouty':
    case 'sulky':
      return 'annoyed';
    case 'startled':
    case 'surprised':
      return 'surprised';
    case 'sleepy':
    case 'sleepy_drowsy':
      return 'sleepy';
    case 'focused':
      return 'focused';
    default:
      return 'neutral';
  }
}

function getDominantMoeTrait(moe: Record<CortexMoeTrait, number>): CortexMoeTrait {
  let best: CortexMoeTrait = 'dreamy';
  let bestVal = -1;
  (Object.keys(moe) as CortexMoeTrait[]).forEach((k) => {
    if (moe[k] > bestVal) {
      bestVal = moe[k];
      best = k;
    }
  });
  return best;
}

function cleanPropPhrase(raw?: string | null): string {
  if (!raw) return 'the quiet paper meadow';
  const s = raw.trim().toLowerCase();
  if (!s || s === 'none' || s === 'paper clearing') return 'the quiet paper meadow';
  return s.startsWith('the ') || s.startsWith('a ') ? s : `the ${s}`;
}

function extractNameInline(text: string): string | null {
  const m =
    text.match(/\b(?:my name is|call me|i go by)\s+([a-z][a-z'-]{1,18})\b/i) ??
    text.match(/\bi(?:'m| am)\s+([A-Z][a-z'-]{1,18})\b/);
  if (!m) return null;
  const candidate = m[1].trim();
  const blocked = new Set([
    'here',
    'back',
    'fine',
    'good',
    'okay',
    'ok',
    'tired',
    'sad',
    'happy',
    'bored',
    'sorry',
    'sleepy',
    'lonely',
    'cold',
    'warm',
  ]);
  if (blocked.has(candidate.toLowerCase())) return null;
  return candidate.charAt(0).toUpperCase() + candidate.slice(1).toLowerCase();
}

function detectExplicitFollowUp(
  lower: string,
  cortexStrategy: CortexDialogueStrategy,
): CortexDialogueStrategy {
  // High-precision multi-turn cues take priority while preserving neural strategy otherwise
  if (/\b(what'?s my name|what is my name|do you know my name|remember my name)\b/.test(lower)) {
    return 'remember_name';
  }
  if (/\b(my name is|call me|i go by)\s+[a-z]{2,18}\b/.test(lower)) {
    return 'remember_name';
  }
  if (/\b(what are you looking at|what do you see|looking at|staring at|over there)\b/.test(lower)) {
    return 'share_observation';
  }
  if (
    /\b(how do you feel|how are you|are you okay|are you alright|are you mad|are you sad|are you sleepy|your mood)\b/.test(
      lower,
    )
  ) {
    return 'answer_feeling';
  }
  if (/\b(do you remember|remember when|remember that|what do you remember)\b/.test(lower)) {
    return 'recall_memory';
  }
  if (/\b(i'?m sorry|im sorry|sorry|my bad|forgive me|didn'?t mean to)\b/.test(lower)) {
    return 'apology_forgive';
  }
  if (/\b(rain|drizzle|breeze|wind|petals|sky|stars|moon|dusk|dawn|sunset|night sky|weather)\b/.test(lower)) {
    return 'comment_weather';
  }
  if (/\b(draw|drawing|sketch|easel|chalk|doodle|paint|canvas|picture)\b/.test(lower)) {
    return 'react_drawing';
  }
  if (/\b(sad|lonely|tired|exhausted|rough day|bad day|long day|anxious|stressed|hurt|crying|down)\b/.test(lower)) {
    return 'gentle_comfort';
  }
  if (/\b(bye|goodbye|goodnight|good night|see you|gotta go|talk later)\b/.test(lower)) {
    return 'farewell_soft';
  }
  if (/^(hi+|hey+|hello+|hiya|yo+|morning|good morning|i'?m back|im back)[!.,?\s]*$/i.test(lower)) {
    return 'greeting_soft';
  }
  if (/\b(cute|pretty|adorable|sweet|smart|lovely|love you|miss you|good girl|best)\b/.test(lower)) {
    return cortexStrategy === 'shy_deflect' ? 'shy_deflect' : 'warm_reciprocate';
  }
  if (/\b(bored|play|game|ball|catch|kick|hide and seek|fun)\b/.test(lower)) {
    return 'play_invite';
  }
  if (/\b(tease|silly|goofy|gremlin|tiny|short|poke|boop|smug|haha|hehe)\b/.test(lower)) {
    return 'playful_tease';
  }
  return cortexStrategy;
}

function shouldStoreUserTurn(text: string): boolean {
  const words = text.trim().split(/\s+/).filter(Boolean);
  if (words.length < 3) return false;
  if (/^(hi|hey|hello|ok|okay|yes|no|hmm|hm)[!.,?]*$/i.test(text.trim())) return false;
  return true;
}

/**
 * Composes a grounded, stateful, zero-LLM reply in Mi's quiet poetic cadence (3-14 words).
 */
export function composeBuiltInReply(
  ctx: BuiltInSceneContext,
  cortex: MiBuiltInCortex = miBuiltInCortex,
): BuiltInReplyResult {
  const clean = ctx.userText.trim();
  const lower = clean.toLowerCase();
  const inlineName = extractNameInline(clean);
  const knownName = inlineName ?? ctx.userName ?? null;
  const nameTag = knownName ? `, ${knownName.toLowerCase()}` : '';
  const focusPhrase = cleanPropPhrase(ctx.focusedObject ?? ctx.nearestLandmark);
  const seedHint = (clean.length * 0.13 + (ctx.drives?.curiosity ?? 0.5)) * 11;

  // Run built-in cortex forward + GRU temporal update + Hopfield associative retrieval
  const { output, hopfieldHits } = cortex.processEvent({
    text: clean,
    drives: ctx.drives,
    slot2Embedding: ctx.slot2Embedding,
    eventLabel: `chat · ${clean.slice(0, 26)}`,
    storeInHopfield: shouldStoreUserTurn(clean),
    hopfieldMeta: {
      topic: inlineName
        ? `user name: ${inlineName}`
        : clean.replace(/[?!.]+$/g, '').slice(0, 42).toLowerCase(),
      emotionTag: ctx.currentMood ?? 'curious',
      landmark: (ctx.focusedObject ?? ctx.nearestLandmark ?? 'clearing').slice(0, 24),
      snippet: clean.slice(0, 96),
      rewardValence: outputValenceHint(lower),
    },
    hopfieldTopK: 4,
    emitUi: true,
  });

  const dominantTrait = getDominantMoeTrait(output.moeWeights);
  const strategy = detectExplicitFollowUp(lower, output.topStrategy);
  const topHopfield = hopfieldHits.find(
    (h) => h.meta.snippet.toLowerCase() !== lower && h.cosineSimilarity >= 0.44,
  );

  let reply = '';
  let gesture: CompanionGesture = 'tilt';
  let rigEmotion: MiEmotionName = output.topRigEmotion;
  let thought = '';

  switch (strategy) {
    case 'remember_name': {
      if (inlineName) {
        cortex.storeHopfieldMemory(`my name is ${inlineName}`, {
          topic: `your name is ${inlineName}`,
          emotionTag: 'tender',
          landmark: ctx.nearestLandmark ?? 'clearing',
          snippet: `your name is ${inlineName.toLowerCase()}`,
          rewardValence: 0.8,
        });
        reply = pickFresh(
          [
            `${inlineName.toLowerCase()}... i'll tuck that somewhere warm.`,
            `oh, ${inlineName.toLowerCase()}. i won't forget it.`,
            `mm, ${inlineName.toLowerCase()}... it sounds gentle.`,
          ],
          seedHint,
        );
        gesture = 'tilt';
        rigEmotion = 'tender';
        thought = `stored name "${inlineName}" into Hopfield memory`;
      } else if (knownName) {
        reply = pickFresh(
          [
            `it's ${knownName.toLowerCase()}... i kept it safe.`,
            `${knownName.toLowerCase()}. of course i remember.`,
            `you're ${knownName.toLowerCase()}, silly.`,
          ],
          seedHint,
        );
        gesture = 'tilt';
        rigEmotion = 'happy';
        thought = `recalled userName="${knownName}" from working memory`;
      } else {
        reply = pickFresh(
          [
            `you haven't told me yet... what should i call you?`,
            `mm... i don't know it yet. tell me?`,
          ],
          seedHint,
        );
        gesture = 'tilt';
        rigEmotion = 'curious';
        thought = 'checked memory — userName not yet known';
      }
      break;
    }

    case 'share_observation': {
      if (ctx.butterflyOnMi) {
        reply = pickFresh(
          [
            `shh... a paper butterfly landed right on me.`,
            `don't move... there's a butterfly resting here.`,
          ],
          seedHint,
        );
        rigEmotion = 'awe_struck';
        gesture = 'tilt';
      } else if (ctx.butterflyNearby && /\b(butterfly|butterflies|wing|wings|fly)\b/.test(lower)) {
        reply = pickFresh(
          [
            `watching that pale butterfly drift near ${focusPhrase}.`,
            `the butterflies keep circling ${focusPhrase} slowly.`,
          ],
          seedHint,
        );
        rigEmotion = 'curious';
        gesture = 'tilt';
      } else if (ctx.hasDrawing && ctx.drawingSummary) {
        reply = pickFresh(
          [
            `still looking at ${ctx.drawingSummary.toLowerCase()}... it feels soft.`,
            `peeking at ${focusPhrase}, and your sketch nearby.`,
          ],
          seedHint,
        );
        rigEmotion = 'focused';
        gesture = 'tilt';
      } else {
        reply = pickFresh(
          [
            `just watching ${focusPhrase} in the ${ctx.timeOfDay} light.`,
            `my eyes wandered over to ${focusPhrase} again.`,
            `quietly keeping an eye on ${focusPhrase}${nameTag}.`,
            ctx.weather === 'drizzle'
              ? `watching the drizzle shimmer around ${focusPhrase}.`
              : `watching the ${ctx.weather} drift past ${focusPhrase}.`,
          ],
          seedHint,
        );
        rigEmotion = 'curious';
        gesture = 'tilt';
      }
      thought = `grounded scene gaze on ${focusPhrase} (${ctx.timeOfDay}, ${ctx.weather})`;
      break;
    }

    case 'answer_feeling': {
      if (ctx.sulkyActive || ctx.recentTouch === 'poke') {
        reply = pickFresh(
          [
            `still a tiny bit pouty from being poked...`,
            `hmph... my feathers are still slightly ruffled.`,
            `mostly okay, just guarding my shoulders a little.`,
          ],
          seedHint,
        );
        rigEmotion = 'pouty';
        gesture = 'shrug';
        thought = 'GRU mood inertia remembers recent poke/sulky state';
      } else if (ctx.recentTouch === 'caress' || output.deltaValence > 0.08) {
        reply = pickFresh(
          [
            `soft and warm... like sun on paper.`,
            `really cozy right now${nameTag}.`,
            `calm and a little floaty, honestly.`,
          ],
          seedHint,
        );
        rigEmotion = 'cozy';
        gesture = 'tilt';
        thought = `GRU valence +${output.deltaValence.toFixed(2)} (${dominantTrait} stance)`;
      } else if ((ctx.drives?.energy ?? 0.7) < 0.35 || ctx.timeOfDay === 'night') {
        reply = pickFresh(
          [
            `a little sleepy, listening to the quiet air.`,
            `slow and dreamy... my eyelids feel soft.`,
          ],
          seedHint,
        );
        rigEmotion = 'sleepy';
        gesture = 'tilt';
        thought = 'low energy / night stillness reflected in GRU state';
      } else if (dominantTrait === 'lonely' || (ctx.drives?.loneliness ?? 0.3) > 0.65) {
        reply = pickFresh(
          [
            `much better now that you're talking to me.`,
            `a bit quiet earlier... warmer with you here.`,
          ],
          seedHint,
        );
        rigEmotion = 'tender';
        gesture = 'tilt';
        thought = 'loneliness softened by user presence';
      } else {
        reply = pickFresh(
          [
            `feeling ${dominantTrait} and light around ${focusPhrase}.`,
            `peaceful... just letting the ${ctx.weather} wander by.`,
            `curious and cozy, all at once.`,
          ],
          seedHint,
        );
        rigEmotion = 'cozy';
        gesture = 'tilt';
        thought = `synthesized feeling from GRU norm ${output.gruNorm.toFixed(2)} & ${dominantTrait}`;
      }
      break;
    }

    case 'recall_memory': {
      const externalMem = ctx.recalledMemories?.[0];
      if (topHopfield) {
        const topic = topHopfield.meta.topic.replace(/^user name:\s*/i, '');
        reply = pickFresh(
          [
            `mm... i still remember ${topic}.`,
            `that reminds me of ${topic}, back by the ${topHopfield.meta.landmark}.`,
            `yes... ${topHopfield.meta.snippet.slice(0, 48).toLowerCase()}.`,
          ],
          seedHint,
        );
        rigEmotion = 'wistful';
        gesture = 'tilt';
        thought = `Hopfield attention ${Math.round(topHopfield.attentionWeight * 100)}% -> "${topHopfield.meta.topic}"`;
      } else if (externalMem && externalMem.score >= 0.45) {
        reply = `mm... i remember ${externalMem.text.slice(0, 44).toLowerCase()}.`;
        rigEmotion = 'tender';
        gesture = 'tilt';
        thought = `recalled episodic memory (${Math.round(externalMem.score * 100)}%)`;
      } else if (knownName) {
        reply = `i remember you, ${knownName.toLowerCase()}, and our quiet clearing.`;
        rigEmotion = 'tender';
        gesture = 'tilt';
        thought = 'recalled user identity & clearing anchor';
      } else {
        reply = pickFresh(
          [
            `little pieces drift back... tell me what you're thinking of?`,
            `my paper notes are soft around the edges—remind me?`,
          ],
          seedHint,
        );
        rigEmotion = 'curious';
        gesture = 'tilt';
        thought = 'Hopfield bank searched — invited gentle cue';
      }
      break;
    }

    case 'comment_weather': {
      if (ctx.weather === 'drizzle' || /\b(rain|drizzle)\b/.test(lower)) {
        reply = pickFresh(
          [
            `the soft drizzle makes every puddle glow a little.`,
            `i like how quiet the rain sounds on paper.`,
            `rain always makes the lantern feel warmer.`,
          ],
          seedHint,
        );
        rigEmotion = 'wistful';
      } else if (ctx.weather === 'petals' || /\b(petal|petals)\b/.test(lower)) {
        reply = pickFresh(
          [
            `petals keep landing near my shoes... so pretty.`,
            `the drifting petals make the whole meadow float.`,
          ],
          seedHint,
        );
        rigEmotion = 'awe_struck';
      } else if (ctx.timeOfDay === 'night' || ctx.timeOfDay === 'dusk' || /\b(night|dusk|stars|moon)\b/.test(lower)) {
        reply = pickFresh(
          [
            `the ${ctx.timeOfDay} sky makes the lantern glow softly.`,
            `everything slows down when the twilight settles in.`,
          ],
          seedHint,
        );
        rigEmotion = 'cozy';
      } else {
        reply = pickFresh(
          [
            `the ${ctx.timeOfDay} breeze feels light across the grass.`,
            `the sky looks wide and gentle right now.`,
          ],
          seedHint,
        );
        rigEmotion = 'happy';
      }
      gesture = 'tilt';
      thought = `reflected live sky (${ctx.timeOfDay}) and weather (${ctx.weather})`;
      break;
    }

    case 'react_drawing': {
      if (ctx.hasDrawing && ctx.drawingSummary) {
        reply = pickFresh(
          [
            `i like your ${ctx.drawingSummary.toLowerCase()}... can we add more?`,
            `those chalk lines look sweet from over here.`,
          ],
          seedHint,
        );
        rigEmotion = 'happy';
        gesture = 'hop';
      } else {
        reply = pickFresh(
          [
            `let's sketch something soft on the chalk floor.`,
            `my brush is ready whenever you want to draw.`,
            `draw anything you like... i'll watch closely.`,
          ],
          seedHint,
        );
        rigEmotion = 'curious';
        gesture = 'tilt';
      }
      thought = 'engaged drawing/art anchor from built-in encoder';
      break;
    }

    case 'gentle_comfort': {
      reply = pickFresh(
        [
          `hey... sit by me a minute${nameTag}. no rush.`,
          `that sounds heavy... you can just rest here.`,
          `i'm right beside you, quiet as you need.`,
          `breathe easy... the meadow isn't going anywhere.`,
        ],
        seedHint,
      );
      rigEmotion = 'tender';
      gesture = 'tilt';
      thought = 'activated gentle_comfort strategy for low user valence';
      break;
    }

    case 'apology_forgive': {
      reply = pickFresh(
        [
          `mm... okay. i forgive you${nameTag}.`,
          `alright, truce... just be gentle next time.`,
          `it's okay... my pout already melted a little.`,
        ],
        seedHint,
      );
      rigEmotion = 'shy';
      gesture = 'tilt';
      thought = 'softened sulky/poke state via apology_forgive';
      break;
    }

    case 'shy_deflect': {
      reply = pickFresh(
        [
          `h-hey... don't say that out of nowhere.`,
          `mm... now my cheeks feel warm.`,
          `you're making me hide behind my collar...`,
        ],
        seedHint,
      );
      rigEmotion = 'bashful_flustered';
      gesture = 'tilt';
      thought = 'shy MoE trait deflected compliment gently';
      break;
    }

    case 'warm_reciprocate': {
      if (dominantTrait === 'shy' || output.moeWeights.shy > 0.24) {
        reply = pickFresh(
          [
            `m-mm... thank you${nameTag}. that's really sweet.`,
            `you always make the clearing feel warmer...`,
          ],
          seedHint,
        );
        rigEmotion = 'shy';
      } else {
        reply = pickFresh(
          [
            `that makes my heart do a little hop${nameTag}.`,
            `stay close... i like having you here.`,
            `you're so warm... i'm glad it's you.`,
          ],
          seedHint,
        );
        rigEmotion = 'tender';
      }
      gesture = 'hop';
      thought = 'warm_reciprocate reinforced by affection/compliment anchor';
      break;
    }

    case 'playful_tease': {
      reply = pickFresh(
        [
          `heh... careful, i can be sneaky too.`,
          `oh? bold words from someone within poking range.`,
          `mhm, keep talking and i'll hide behind the tree.`,
        ],
        seedHint,
      );
      rigEmotion = 'mischievous';
      gesture = 'spin';
      thought = 'mischievous/playful strategy selected';
      break;
    }

    case 'play_invite': {
      reply = pickFresh(
        [
          `ooh, let's kick the ball or sketch together?`,
          `we could chase a butterfly or play a quick game.`,
          `yes! drop a toy or tap where we should go.`,
        ],
        seedHint,
      );
      rigEmotion = 'joyful_giddy';
      gesture = 'hop';
      thought = 'play_invite triggered by game/boredom cue';
      break;
    }

    case 'greeting_soft': {
      reply = pickFresh(
        [
          `oh, hi${nameTag}... i was just watching ${focusPhrase}.`,
          `hey${nameTag}. the ${ctx.timeOfDay} air feels nice with you here.`,
          `welcome back${nameTag}... i saved you a quiet spot.`,
        ],
        seedHint,
      );
      rigEmotion = 'happy';
      gesture = 'wave';
      thought = `greeting grounded with ${focusPhrase}`;
      break;
    }

    case 'farewell_soft': {
      reply = pickFresh(
        [
          `okay... i'll keep the lantern warm for you${nameTag}.`,
          `rest well${nameTag}. i'll be right here when you return.`,
          `bye for now... say hi to the sky for me.`,
        ],
        seedHint,
      );
      rigEmotion = 'wistful';
      gesture = 'wave';
      thought = 'gentle farewell with lantern continuity';
      break;
    }

    case 'curious_followup': {
      if (topHopfield && topHopfield.cosineSimilarity >= 0.48) {
        reply = `mm... reminds me of ${topHopfield.meta.topic}. tell me more?`;
        rigEmotion = 'curious';
        thought = `Hopfield association (${Math.round(topHopfield.cosineSimilarity * 100)}%) guided curious follow-up`;
      } else {
        reply = pickFresh(
          [
            `mm... i'm listening. what happened next?`,
            `really? tell me the quiet part too.`,
            `i wonder about that too... what do you think?`,
          ],
          seedHint,
        );
        rigEmotion = 'curious';
        thought = 'curious_followup strategy from residual MLP';
      }
      gesture = 'tilt';
      break;
    }

    case 'quiet_presence':
    default: {
      if (topHopfield && topHopfield.cosineSimilarity >= 0.52) {
        reply = `that makes me think of ${topHopfield.meta.topic}...`;
        rigEmotion = 'wistful';
        gesture = 'tilt';
        thought = `Hopfield recall (${Math.round(topHopfield.attentionWeight * 100)}% attn) surfaced "${topHopfield.meta.topic}"`;
      } else {
        reply = pickFresh(
          [
            `mm... i'm listening${nameTag}, right here by ${focusPhrase}.`,
            `oh... that feels quiet and nice to hear.`,
            `mhm, keep telling me... i like your voice.`,
            `the ${ctx.weather} slowed down while you said that.`,
          ],
          seedHint,
        );
        rigEmotion = 'cozy';
        gesture = 'tilt';
        thought = `quiet_presence synthesis (GRU norm ${output.gruNorm.toFixed(2)})`;
      }
      break;
    }
  }

  const mood = toCompanionMood(rigEmotion, strategy);
  const exprCue = routeDialogueExpression({
    userText: ctx.userText,
    replyText: reply,
    baseMood: rigEmotion,
    moeWeights: output.moeWeights,
    timeOfDay: ctx.timeOfDay,
  });
  return {
    reply,
    mood,
    rigEmotion,
    expressionPreset: exprCue.preset,
    handPose: exprCue.handPose,
    emoteCue: exprCue.emoteCue,
    heartsAllowed: exprCue.heartsAllowed,
    gesture,
    strategy,
    thought,
    actionSummary: `Built-In Cortex · ${strategy.replace(/_/g, ' ')}`,
    cortexOutput: output,
    hopfieldHits,
  };
}

function outputValenceHint(lower: string): number {
  if (/\b(love|cute|sweet|happy|warm|fun|thank|thanks|nice|pretty|friend|yay)\b/.test(lower)) {
    return 0.72;
  }
  if (/\b(sad|lonely|tired|bad|rough|hurt|sorry|angry|mad|scared)\b/.test(lower)) {
    return -0.45;
  }
  return 0.25;
}

/**
 * Formats live Built-In Cortex state (GRU mood inertia, top MoE traits, and Hopfield
 * associations) into a concise 1-line context block injected into Slot 1 LLM prompts
 * whenever Slot 1 is loaded — enriching Slot 1 without ever overriding it.
 */
export function formatBuiltInCortexContextForLlm(
  output: CortexForwardOutput,
  hopfieldHits: HopfieldRetrievalHit[],
): string {
  const sortedTraits = (Object.entries(output.moeWeights) as Array<[CortexMoeTrait, number]>)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 2)
    .map(([k, v]) => `${k}:${Math.round(v * 100)}%`)
    .join(',');

  const moodDir =
    output.deltaValence > 0.05
      ? 'warming'
      : output.deltaValence < -0.05
        ? 'tender/low'
        : 'steady';

  const topMem = hopfieldHits.find((h) => h.cosineSimilarity >= 0.35);
  const memPart = topMem
    ? ` | assoc: "${topMem.meta.topic}" (${Math.round(topMem.attentionWeight * 100)}%)`
    : '';

  return `[Subconscious cortex: ${sortedTraits} | GRU ${moodDir} | hunch: ${output.topStrategy.replace(/_/g, ' ')}${memPart}]`;
}
