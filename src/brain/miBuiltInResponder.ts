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
import {
  detectUserOffenseSeverity,
  miEmotionState,
  type LingeringCategory,
} from './miEmotionState';
import { miBrainWorker } from './miBrainWorker';
import { carouselLiveRef } from '../store/carouselStore';
import {
  formatCarouselYumiContextTag,
  resetCarouselDialogueHistory,
  synthesizeCarouselYumiReply,
  type CarouselExpertId,
  type CarouselReplyActionDirective,
} from './carouselYumiNet';
import {
  pickApologyForgiveBundle,
  pickFreshFromPool,
  pickGrudgeChatBundle,
  pickMoodChatBundle,
  resetDialogueHistory,
} from './miDialogueBank';
import {
  pickAvatarDialogueBundle,
  pickHugDialogueBundle,
} from './miAvatarDialogueBank';
import type { UserAvatarPresenceSnapshot } from '../character/userAvatarPresence';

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
  grudgeScore?: number;
  recentPokeCount?: number;
  recentTouch?: 'caress' | 'poke' | 'none';
  drives?: Partial<CortexLiveDrives>;
  slot2Embedding?: Float32Array | number[] | null;
  recalledMemories?: Array<{ text: string; score: number }>;
  lastAutoDoodle?: { label: string; canvas: 'easel' | 'floor'; at: number } | null;
  avatarPresence?: UserAvatarPresenceSnapshot | null;
}

export interface BuiltInReplyResult {
  reply: string;
  mood: CompanionMood;
  rigEmotion: MiEmotionName;
  expressionPreset: MiExpressionPresetId;
  secondaryTint: MiExpressionPresetId | null;
  handPose: MiHandPoseId;
  emoteCue: MiEmoteGlyphKind;
  heartsAllowed: boolean;
  lingeringCategory: LingeringCategory;
  gesture: CompanionGesture;
  strategy: CortexDialogueStrategy;
  thought: string;
  actionSummary: string;
  cortexOutput: CortexForwardOutput;
  hopfieldHits: HopfieldRetrievalHit[];
  dominantExpert?: CarouselExpertId;
  carouselAction?: CarouselReplyActionDirective;
}

function pickFresh(candidates: readonly string[], seedHint = 0): string {
  return pickFreshFromPool(candidates, { seed: seedHint });
}

export function resetBuiltInResponderHistory(): void {
  resetDialogueHistory();
  resetCarouselDialogueHistory();
}

function toCompanionMood(rig: MiEmotionName, strategy: CortexDialogueStrategy): CompanionMood {
  if (strategy === 'gentle_comfort' || strategy === 'nostalgic_reflect') return 'sad';
  if (strategy === 'playful_tease' || strategy === 'proud_boast') return 'smug';
  if (strategy === 'firm_boundary' || strategy === 'tsundere_deflect') return 'annoyed';
  if (strategy === 'apology_forgive' || strategy === 'skeptical_probe') return 'curious';
  if (strategy === 'starry_wonder') return 'surprised';
  if (
    strategy === 'greeting_soft' ||
    strategy === 'warm_reciprocate' ||
    strategy === 'remember_name' ||
    strategy === 'tender_reassure' ||
    strategy === 'serene_muse'
  ) {
    return 'happy';
  }
  switch (rig) {
    case 'happy':
    case 'joyful_giddy':
    case 'tender':
    case 'cozy':
    case 'shy':
    case 'bashful_flustered':
    case 'proud':
    case 'affectionate':
    case 'relieved':
    case 'giggling':
    case 'vulnerable_teary':
    case 'serene':
      return 'happy';
    case 'curious':
    case 'awe_struck':
    case 'confused':
    case 'skeptical':
      return 'curious';
    case 'mischievous':
    case 'smug':
    case 'playful_cheeky':
      return 'smug';
    case 'sad':
    case 'lonely':
    case 'wistful':
    case 'nostalgic':
    case 'melancholy':
      return 'sad';
    case 'annoyed':
    case 'pouty':
    case 'sulky':
    case 'tsundere':
      return 'annoyed';
    case 'startled':
    case 'surprised':
    case 'starry_eyed':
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
  if (/\b(i'?m sorry|im sorry|sorry|my bad|forgive me|apologize|apologies|didn'?t mean to|won'?t do it again|wont do it again)\b/.test(lower)) {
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
  // Route directly through the rebuilt Project Carousel Yumi neural network when active
  if (carouselLiveRef.enabled) {
    return synthesizeCarouselYumiReply(ctx, cortex);
  }
  const clean = ctx.userText.trim();
  const lower = clean.toLowerCase();
  const inlineName = extractNameInline(clean);
  const knownName = inlineName ?? ctx.userName ?? null;
  const nameTag = knownName ? `, ${knownName.toLowerCase()}` : '';
  const butterfliesPresent = ctx.butterflyNearby !== false;
  const rawFocus = ctx.focusedObject ?? ctx.nearestLandmark;
  const safeFocus =
    rawFocus && !butterfliesPresent && /butterfl/i.test(rawFocus)
      ? ctx.nearestLandmark && !/butterfl/i.test(ctx.nearestLandmark)
        ? ctx.nearestLandmark
        : null
      : rawFocus;
  const focusPhrase = cleanPropPhrase(safeFocus);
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
      landmark: (safeFocus ?? 'clearing').slice(0, 24),
      snippet: clean.slice(0, 96),
      rewardValence: outputValenceHint(lower),
    },
    hopfieldTopK: 4,
    emitUi: true,
  });

  const dominantTrait = getDominantMoeTrait(output.moeWeights);
  const strategy = detectExplicitFollowUp(lower, output.topStrategy);
  const filteredHopfieldHits = butterfliesPresent
    ? hopfieldHits
    : hopfieldHits.filter(
        (h) =>
          !/butterfl/i.test(h.meta.topic) &&
          !/butterfl/i.test(h.meta.snippet),
      );
  const topHopfield = filteredHopfieldHits.find(
    (h) => h.meta.snippet.toLowerCase() !== lower && h.cosineSimilarity >= 0.44,
  );

  // Live emotional continuity & grudge state
  const liveGrudge = ctx.grudgeScore ?? miEmotionState.getGrudgeScore();
  const livePokeCount = Math.max(
    1,
    ctx.recentPokeCount ?? miEmotionState.getRecentPokeCount(),
  );
  const safeTopic =
    topHopfield?.meta.topic ??
    (ctx.recentTopic && (butterfliesPresent || !/butterfl/i.test(ctx.recentTopic))
      ? ctx.recentTopic
      : null);
  const weaveCtx = {
    prop: focusPhrase,
    weather: ctx.weather,
    timeOfDay: ctx.timeOfDay,
    userName: knownName,
    memoryTopic: safeTopic,
    pokeCount: livePokeCount,
    seed: seedHint,
    butterfliesPresent,
  };

  let reply = '';
  let gesture: CompanionGesture = 'tilt';
  let rigEmotion: MiEmotionName = output.topRigEmotion;
  let thought = '';
  let forcedPreset: MiExpressionPresetId | null = null;
  let forcedSecondaryTint: MiExpressionPresetId | null = null;
  let forcedPosture: MiHandPoseId | null = null;
  let forcedEmote: MiEmoteGlyphKind | null = null;
  let forcedLingeringCategory: LingeringCategory | null = null;

  // Explicit Avatar-Aware & Hug-Aware chat responses
  const av = ctx.avatarPresence;
  const isHugPrompt =
    /\b(hug\s+me|can\s+i\s+hug\s+you|give\s+me\s+a\s+hug|want\s+a\s+hug|need\s+a\s+hug|come\s+hug|let\s+me\s+hug|^hug!?$)\b/i.test(
      lower,
    );
  const isLookingAtWhatPrompt =
    /\b(what\s+are\s+you\s+looking\s+at|who\s+are\s+you\s+looking\s+at|why\s+are\s+you\s+staring|staring\s+at\s+me)\b/i.test(
      lower,
    );
  const isFollowMePrompt =
    /\b(follow\s+me|come\s+walk\s+with\s+me|walk\s+with\s+me|walk\s+beside\s+me)\b/i.test(lower);
  const isSitWithMePrompt = /\b(sit\s+with\s+me|sit\s+beside\s+me|come\s+sit\s+here)\b/i.test(lower);
  const isStayHerePrompt = /\b(stay\s+here|wait\s+here|stop\s+following)\b/i.test(lower);
  const isLookAtMePrompt = /\b(look\s+at\s+me|look\s+over\s+here|eyes\s+on\s+me)\b/i.test(lower);

  const offenseSeverity = detectUserOffenseSeverity(lower);
  if (offenseSeverity !== null) {
    const off = miEmotionState.recordChatOffense(offenseSeverity, Date.now());
    miBrainWorker.syncPulse({ externalGrudge: off.grudgeScore });
    reply =
      offenseSeverity === 'strong'
        ? '...hmph. that really stung. not looking at you right now.'
        : offenseSeverity === 'moderate'
          ? '...hey. that was rude. i am officially pouting now.'
          : '...hmph. watch those mean words.';
    forcedPreset = off.acutePreset;
    forcedPosture = off.handPose;
    forcedEmote = 'anger';
    forcedLingeringCategory = 'grudge';
    gesture = 'shrug';
    thought = `chat offense (${offenseSeverity}) raised grudge (${off.previousGrudge.toFixed(2)} -> ${off.grudgeScore.toFixed(2)})`;
  } else if (isHugPrompt) {
    const hugBundle = pickHugDialogueBundle({
      grudgeScore: liveGrudge,
      loneliness: ctx.drives?.loneliness ?? 0.2,
      shyness: output.moeWeights.shy ?? 0.25,
      isFirstPerson: av?.isFirstPerson ?? false,
      isNightOrSleepy: ctx.timeOfDay === 'night' || ctx.timeOfDay === 'twilight',
      recentHugCount: av?.recentHugCount ?? 0,
    });
    reply = av?.active
      ? hugBundle.text
      : liveGrudge >= 0.45
        ? 'h-hey, asking for a hug from behind the glass is cheating...'
        : 'o-oh... step into the meadow with me if you want a real hug, okay?';
    forcedPreset = hugBundle.expression;
    forcedSecondaryTint = hugBundle.secondaryTint;
    forcedPosture = av?.active ? 'hands_hug_embrace' : 'hands_shy_fidget';
    forcedEmote = av?.active ? 'heart' : 'none';
    forcedLingeringCategory = hugBundle.lingeringCategory;
    gesture = 'none';
    thought = av?.active ? 'Stepping in for a warm hug' : 'Flustered by a hug request';
  } else if (isLookingAtWhatPrompt && av?.active && av.isMiLookingAtUser) {
    reply =
      liveGrudge >= 0.45
        ? '...not looking at you. just checking the grass behind your boots.'
        : av.isFirstPerson && av.distanceToMi <= 2.4
          ? '...looking right at you, obviously. you are kind of close.'
          : '...looking at you, obviously.';
    forcedPreset = liveGrudge >= 0.45 ? 'tsundere_avert' : av.isFirstPerson ? 'flustered_blush' : 'shy_avert';
    forcedPosture = liveGrudge >= 0.45 ? 'hands_tsundere_turn' : 'hands_shy_fidget';
    forcedLingeringCategory = liveGrudge >= 0.45 ? 'grudge' : 'shy';
    gesture = 'tilt';
    thought = 'Caught looking right at you';
  } else if (isFollowMePrompt && av?.active) {
    const walkBundle = pickAvatarDialogueBundle('walking_alongside', {
      grudgeScore: liveGrudge,
      isFirstPerson: av.isFirstPerson,
    });
    reply = walkBundle.text;
    forcedPreset = walkBundle.expression;
    forcedPosture = walkBundle.posture;
    forcedLingeringCategory = walkBundle.lingeringCategory;
    gesture = 'tilt';
    thought = 'Walking alongside you across the meadow';
  } else if (isSitWithMePrompt && av?.active) {
    const sitBundle = pickAvatarDialogueBundle('sitting_together', {
      grudgeScore: liveGrudge,
      isFirstPerson: av.isFirstPerson,
    });
    reply = sitBundle.text;
    forcedPreset = sitBundle.expression;
    forcedPosture = 'hands_rest';
    forcedLingeringCategory = sitBundle.lingeringCategory;
    gesture = 'tilt';
    thought = 'Heading over to sit beside you';
  } else if (isStayHerePrompt && av?.active) {
    reply =
      liveGrudge >= 0.45
        ? 'fine, i was going to stay right here anyway.'
        : 'okay, i will wait right here in this patch of grass.';
    forcedPreset = liveGrudge >= 0.45 ? 'tsundere_avert' : 'soft_content';
    forcedPosture = 'hands_rest';
    forcedLingeringCategory = liveGrudge >= 0.45 ? 'grudge' : 'warm';
    gesture = 'tilt';
    thought = 'Staying put while you explore';
  } else if (isLookAtMePrompt && av?.active) {
    const lookBundle = pickAvatarDialogueBundle(
      av.isFirstPerson || av.distanceToMi <= 1.5 ? 'very_close_or_1p' : 'looking_at_you',
      { grudgeScore: liveGrudge, isFirstPerson: av.isFirstPerson },
    );
    reply = lookBundle.text;
    forcedPreset = lookBundle.expression;
    forcedPosture = lookBundle.posture;
    forcedLingeringCategory = lookBundle.lingeringCategory;
    gesture = 'tilt';
    thought = 'Turning to meet your eyes';
  } else if (
    // Explicit recall of Mi's recent autonomous doodle ("what did you draw?")
    ctx.lastAutoDoodle &&
    /\b(what\s+(?:did\s+you|are\s+you|have\s+you)\s+(?:draw|sketch|doodl)|your\s+(?:drawing|sketch|doodle)|show\s+me\s+(?:what\s+you\s+drew|your\s+drawing)|what\s+is\s+that\s+(?:drawing|sketch|doodle))\b/i.test(
      lower,
    )
  ) {
    const { label, canvas } = ctx.lastAutoDoodle;
    const grumpy = liveGrudge >= 0.4;
    const doodleReply = grumpy
      ? pickFresh(
          [
            `...it's ${label} on the ${canvas}. don't stare too closely.`,
            `just ${label} on the ${canvas}... hmph.`,
          ],
          seedHint,
        )
      : pickFresh(
          [
            `i sketched ${label} on the ${canvas}... want to look?`,
            `oh, i drew ${label} over on the ${canvas}${nameTag}.`,
            `it's ${label} on the ${canvas}... a little wobbly, maybe.`,
          ],
          seedHint,
        );
    const exprPreset: MiExpressionPresetId = grumpy
      ? 'pouty_cheeks'
      : Math.random() < 0.55
        ? 'proud_puff'
        : 'gentle_smile';
    const handPose: MiHandPoseId = grumpy
      ? 'hands_hips_pout'
      : exprPreset === 'proud_puff'
        ? 'hands_hips_pout'
        : 'hands_rest';
    miEmotionState.recordDialogueTurn({
      acutePreset: exprPreset,
      category: grumpy ? 'grudge' : 'warm',
      handPose,
      emoteGlyph: grumpy ? 'none' : 'sparkle',
      acuteDurationMs: 3600,
      intensity: grumpy ? Math.max(0.5, liveGrudge) : 0.65,
    });
    return {
      reply: doodleReply,
      mood: grumpy ? 'annoyed' : 'happy',
      rigEmotion: grumpy ? 'pouty' : 'happy',
      expressionPreset: exprPreset,
      secondaryTint: null,
      handPose,
      emoteCue: grumpy ? 'none' : 'sparkle',
      heartsAllowed: false,
      lingeringCategory: grumpy ? 'grudge' : 'warm',
      gesture: grumpy ? 'tilt' : 'hop',
      strategy: 'react_drawing',
      thought: `recalled autonomous doodle: ${label} on ${canvas}`,
      actionSummary: `Built-In Cortex · recalled ${label}`,
      cortexOutput: output,
      hopfieldHits,
    };
  }

  // CRITICAL FOR EMOTION SYNC: When grudgeScore >= 0.35, ALL normal greetings, status questions,
  // and casual chat route through her sulky/pouty/tsundere voice until apologized to!
  if (
    !reply &&
    liveGrudge >= 0.35 &&
    strategy !== 'apology_forgive' &&
    strategy !== 'remember_name' &&
    strategy !== 'gentle_comfort'
  ) {
    const grudgeKind =
      strategy === 'greeting_soft'
        ? 'greeting'
        : strategy === 'answer_feeling' || strategy === 'share_observation'
          ? 'status'
          : 'general';
    const gBundle = pickGrudgeChatBundle(grudgeKind, liveGrudge, livePokeCount, weaveCtx);
    miEmotionState.recordDialogueTurn({
      acutePreset: gBundle.expression,
      category: 'grudge',
      handPose: gBundle.posture,
      emoteGlyph: gBundle.emoteCue,
      acuteDurationMs: 3600,
      intensity: Math.max(0.5, liveGrudge),
    });
    return {
      reply: gBundle.text,
      mood: gBundle.mood,
      rigEmotion: liveGrudge >= 0.72 ? 'sulky' : 'pouty',
      expressionPreset: gBundle.expression,
      secondaryTint: gBundle.secondaryTint,
      handPose: gBundle.posture,
      emoteCue: gBundle.emoteCue,
      heartsAllowed: false,
      lingeringCategory: 'grudge',
      gesture: gBundle.gesture,
      strategy,
      thought: `grudge-synced ${grudgeKind} reply (grudge=${liveGrudge.toFixed(2)}, pokes=${livePokeCount})`,
      actionSummary: `Built-In Cortex · grudge ${grudgeKind}`,
      cortexOutput: output,
      hopfieldHits,
    };
  }

  if (!reply) switch (strategy) {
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
      if (butterfliesPresent && ctx.butterflyOnMi) {
        reply = pickFresh(
          [
            `shh... a paper butterfly landed right on me.`,
            `don't move... there's a butterfly resting here.`,
          ],
          seedHint,
        );
        rigEmotion = 'awe_struck';
        gesture = 'tilt';
      } else if (butterfliesPresent && ctx.butterflyNearby && /\b(butterfly|butterflies|wing|wings|fly)\b/.test(lower)) {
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
      if (ctx.sulkyActive || liveGrudge >= 0.18 || ctx.recentTouch === 'poke') {
        const gBundle = pickGrudgeChatBundle('status', Math.max(0.32, liveGrudge), livePokeCount, weaveCtx);
        reply = gBundle.text;
        rigEmotion = 'pouty';
        gesture = 'shrug';
        forcedPreset = gBundle.expression;
        forcedSecondaryTint = gBundle.secondaryTint;
        forcedPosture = gBundle.posture;
        forcedLingeringCategory = 'grudge';
        thought = `emotional continuity remembers recent poke/grudge (${livePokeCount} pokes)`;
      } else if (ctx.recentTouch === 'caress' || output.deltaValence > 0.08) {
        const b = pickMoodChatBundle('soft_content', weaveCtx);
        reply = b.text;
        rigEmotion = 'cozy';
        gesture = b.gesture;
        forcedPreset = b.expression;
        forcedSecondaryTint = b.secondaryTint;
        forcedPosture = b.posture;
        forcedLingeringCategory = 'warm';
        thought = `GRU valence +${output.deltaValence.toFixed(2)} (${dominantTrait} stance)`;
      } else if ((ctx.drives?.energy ?? 0.7) < 0.35 || ctx.timeOfDay === 'night') {
        const b = pickMoodChatBundle('sleepy_dreamy', weaveCtx);
        reply = b.text;
        rigEmotion = 'sleepy';
        gesture = b.gesture;
        forcedPreset = b.expression;
        forcedSecondaryTint = b.secondaryTint;
        forcedPosture = b.posture;
        forcedLingeringCategory = 'sleepy';
        thought = 'low energy / night stillness reflected in GRU state';
      } else if (dominantTrait === 'lonely' || (ctx.drives?.loneliness ?? 0.3) > 0.65) {
        const b = pickMoodChatBundle('wistful_lonely', weaveCtx);
        reply = b.text;
        rigEmotion = 'wistful';
        gesture = b.gesture;
        forcedPreset = b.expression;
        forcedPosture = b.posture;
        forcedLingeringCategory = 'wistful';
        thought = 'loneliness softened by user presence';
      } else {
        const b = pickMoodChatBundle(
          dominantTrait === 'playful' || dominantTrait === 'mischievous'
            ? 'playful_smug'
            : 'soft_content',
          weaveCtx,
        );
        reply = b.text;
        rigEmotion = dominantTrait === 'playful' ? 'smug' : 'cozy';
        gesture = b.gesture;
        forcedPreset = b.expression;
        forcedSecondaryTint = b.secondaryTint;
        forcedPosture = b.posture;
        forcedLingeringCategory = b.lingeringCategory;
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
      const b = pickMoodChatBundle('wistful_lonely', weaveCtx);
      reply = b.text;
      rigEmotion = 'tender';
      gesture = 'tilt';
      forcedPreset = 'lonely_wistful';
      forcedSecondaryTint = 'soft_content';
      forcedPosture = 'hands_wistful_clutch';
      forcedLingeringCategory = 'wistful';
      thought = 'activated gentle_comfort strategy for low user valence';
      break;
    }

    case 'apology_forgive': {
      const rec = miEmotionState.recordApology(Date.now());
      const apBundle = pickApologyForgiveBundle(
        Math.max(liveGrudge, rec.previousGrudge),
        rec.fullyForgiven,
        weaveCtx,
      );
      reply = apBundle.text;
      rigEmotion = rec.fullyForgiven ? 'shy' : 'cozy';
      gesture = 'tilt';
      forcedPreset = apBundle.expression;
      forcedSecondaryTint = apBundle.secondaryTint;
      forcedPosture = apBundle.posture;
      forcedEmote = 'none';
      forcedLingeringCategory = apBundle.lingeringCategory;
      thought = rec.wasGrudging
        ? `apology melted grudge (${rec.previousGrudge.toFixed(2)} -> ${rec.remainingGrudge.toFixed(2)})`
        : 'soft apology reassurance';
      break;
    }

    case 'shy_deflect': {
      const b = pickMoodChatBundle('shy_flustered', weaveCtx);
      reply = b.text;
      rigEmotion = 'bashful_flustered';
      gesture = 'tilt';
      forcedPreset = b.expression;
      forcedSecondaryTint = b.secondaryTint;
      forcedPosture = b.posture;
      forcedLingeringCategory = 'shy';
      thought = 'shy MoE trait deflected compliment gently';
      break;
    }

    case 'warm_reciprocate': {
      if (dominantTrait === 'shy' || output.moeWeights.shy > 0.24) {
        const b = pickMoodChatBundle('shy_flustered', weaveCtx);
        reply = b.text;
        rigEmotion = 'shy';
        forcedPreset = b.expression;
        forcedSecondaryTint = b.secondaryTint;
        forcedPosture = b.posture;
        forcedLingeringCategory = 'shy';
      } else {
        const b = pickMoodChatBundle('soft_content', weaveCtx);
        reply = b.text;
        rigEmotion = 'tender';
        forcedPreset = 'gentle_smile';
        forcedSecondaryTint = 'soft_content';
        forcedPosture = 'hands_rest';
        forcedLingeringCategory = 'warm';
      }
      gesture = 'hop';
      thought = 'warm_reciprocate reinforced by affection/compliment anchor';
      break;
    }

    case 'playful_tease': {
      const b = pickMoodChatBundle('playful_smug', weaveCtx);
      reply = b.text;
      rigEmotion = 'mischievous';
      gesture = 'spin';
      forcedPreset = b.expression;
      forcedSecondaryTint = b.secondaryTint;
      forcedPosture = b.posture;
      forcedEmote = b.emoteCue;
      forcedLingeringCategory = 'playful';
      thought = 'mischievous/playful strategy selected';
      break;
    }

    case 'play_invite': {
      const b = pickMoodChatBundle('proud_joy', weaveCtx);
      reply = b.text;
      rigEmotion = 'joyful_giddy';
      gesture = 'hop';
      forcedPreset = 'playful_spark';
      forcedSecondaryTint = 'beaming_joy';
      forcedPosture = 'hands_happy_clap';
      forcedEmote = 'sparkle';
      forcedLingeringCategory = 'playful';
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
        const b = pickMoodChatBundle('curious_ponder', weaveCtx);
        reply = b.text;
        rigEmotion = 'curious';
        forcedPreset = b.expression;
        forcedSecondaryTint = b.secondaryTint;
        forcedPosture = b.posture;
        forcedEmote = b.emoteCue;
        forcedLingeringCategory = 'curious';
        thought = 'curious_followup strategy from residual MLP';
      }
      gesture = 'tilt';
      break;
    }

    case 'proud_boast': {
      const b = pickMoodChatBundle('proud_joy', weaveCtx);
      reply = b.text;
      rigEmotion = 'proud';
      gesture = 'hop';
      forcedPreset = 'proud_puff';
      forcedSecondaryTint = 'gentle_smile';
      forcedPosture = 'hands_hips_pout';
      forcedEmote = 'sparkle';
      forcedLingeringCategory = 'warm';
      thought = 'proud MoE gate puffed up with quiet confidence';
      break;
    }

    case 'tender_reassure': {
      reply = pickFresh(
        [
          `you can tell me anything${nameTag}... i'll keep it quiet and safe.`,
          `stay right here a second... my whole page feels warmer with you.`,
          `mm... i'm glad you trusted me with that.`,
        ],
        seedHint,
      );
      rigEmotion = 'affectionate';
      gesture = 'tilt';
      forcedPreset = 'adore_brief';
      forcedSecondaryTint = 'soft_content';
      forcedPosture = 'hands_rest';
      forcedEmote = 'heart';
      forcedLingeringCategory = 'warm';
      thought = 'tender gate opened warm reassuring reply';
      break;
    }

    case 'nostalgic_reflect': {
      if (topHopfield && topHopfield.cosineSimilarity >= 0.44) {
        reply = `mm... reminds me of ${topHopfield.meta.topic}, back by the ${topHopfield.meta.landmark}.`;
      } else {
        reply = pickFresh(
          [
            `funny how quiet moments stay pressed between the pages like dried petals.`,
            `i still remember how still the meadow felt when we first stood here${nameTag}.`,
            `some hours just linger warm even after the light shifts.`,
          ],
          seedHint,
        );
      }
      rigEmotion = 'nostalgic';
      gesture = 'tilt';
      forcedPreset = 'daydreaming';
      forcedSecondaryTint = 'lonely_wistful';
      forcedPosture = 'hands_wistful_clutch';
      forcedLingeringCategory = 'wistful';
      thought = 'nostalgic_reflect strategy evoked lingering memory warmth';
      break;
    }

    case 'skeptical_probe': {
      reply = pickFresh(
        [
          `hmm... narrowing my eyes at you. are you completely sure about that?`,
          `wait a second... that sounds just slightly suspicious${nameTag}.`,
          `really? let me tilt my head and check if you're bluffing.`,
        ],
        seedHint,
      );
      rigEmotion = 'skeptical';
      gesture = 'tilt';
      forcedPreset = 'skeptical_squint';
      forcedSecondaryTint = 'smug_cat';
      forcedPosture = 'hands_hips_pout';
      forcedEmote = 'question';
      forcedLingeringCategory = 'curious';
      thought = 'skeptical_probe narrowed eyes at dubious claim';
      break;
    }

    case 'tsundere_deflect': {
      reply = pickFresh(
        [
          `h-hmph. i'm only still standing here because this spot has nice light.`,
          `don't look so smug... i wasn't waiting for you or anything.`,
          `fine, maybe i listened a little. don't make a big deal of it.`,
        ],
        seedHint,
      );
      rigEmotion = 'tsundere';
      gesture = 'shrug';
      forcedPreset = 'tsundere_avert';
      forcedSecondaryTint = 'shy_avert';
      forcedPosture = 'hands_tsundere_turn';
      forcedLingeringCategory = 'shy';
      thought = 'stubborn + shy gates blended into tsundere deflection';
      break;
    }

    case 'serene_muse': {
      reply = pickFresh(
        [
          `everything feels steady and quiet right here... nice just breathing together.`,
          `soft breeze, calm grass, no hurry at all${nameTag}.`,
          `it's peaceful when the whole page settles down like this.`,
        ],
        seedHint,
      );
      rigEmotion = 'serene';
      gesture = 'tilt';
      forcedPreset = 'zen_peaceful';
      forcedSecondaryTint = 'cozy_warm';
      forcedPosture = 'hands_rest';
      forcedLingeringCategory = 'warm';
      thought = 'serene gate grounded calm presence';
      break;
    }

    case 'starry_wonder': {
      reply = pickFresh(
        [
          `oh... look how bright that feels. i barely want to blink.`,
          `little sparkles all through the air right now... so pretty.`,
          `whoa... didn't think plain paper could glow like that.`,
        ],
        seedHint,
      );
      rigEmotion = 'starry_eyed';
      gesture = 'hop';
      forcedPreset = 'fascinated_sparkle';
      forcedSecondaryTint = 'beaming_joy';
      forcedPosture = 'hands_happy_clap';
      forcedEmote = 'sparkle';
      forcedLingeringCategory = 'warm';
      thought = 'awe gate lit up starry-eyed wonder';
      break;
    }

    case 'firm_boundary': {
      reply = pickFresh(
        [
          `...hey. that wasn't kind. i'm stepping back a bit.`,
          `...hmph. talk nicer if you want me smiling at you.`,
        ],
        seedHint,
      );
      rigEmotion = 'sulky';
      gesture = 'shrug';
      forcedPreset = 'huffy_glare';
      forcedSecondaryTint = 'pouty_cheeks';
      forcedPosture = 'hands_hips_pout';
      forcedEmote = 'anger';
      forcedLingeringCategory = 'grudge';
      thought = 'stubborn gate held firm boundary';
      break;
    }

    case 'quiet_presence':
    default: {
      if (topHopfield && topHopfield.cosineSimilarity >= 0.52) {
        reply = `that makes me think of ${topHopfield.meta.topic}...`;
        rigEmotion = 'wistful';
        gesture = 'tilt';
        forcedLingeringCategory = 'wistful';
        thought = `Hopfield recall (${Math.round(topHopfield.attentionWeight * 100)}% attn) surfaced "${topHopfield.meta.topic}"`;
      } else if (ctx.timeOfDay === 'night' || (ctx.drives?.energy ?? 0.7) < 0.35) {
        const b = pickMoodChatBundle('sleepy_dreamy', weaveCtx);
        reply = b.text;
        rigEmotion = 'sleepy';
        gesture = 'tilt';
        forcedPreset = b.expression;
        forcedSecondaryTint = b.secondaryTint;
        forcedPosture = b.posture;
        forcedLingeringCategory = 'sleepy';
        thought = 'quiet night stillness synthesis';
      } else {
        const b = pickMoodChatBundle('soft_content', weaveCtx);
        reply = b.text;
        rigEmotion = 'cozy';
        gesture = 'tilt';
        forcedPreset = b.expression;
        forcedSecondaryTint = b.secondaryTint;
        forcedPosture = b.posture;
        forcedLingeringCategory = 'warm';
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

  const finalPreset = forcedPreset ?? exprCue.preset;
  const finalHandPose = forcedPosture ?? exprCue.handPose;
  const finalEmote = forcedEmote ?? exprCue.emoteCue;
  const finalLingeringCategory: LingeringCategory =
    forcedLingeringCategory ??
    (mood === 'smug'
      ? 'playful'
      : mood === 'sad'
        ? 'wistful'
        : mood === 'sleepy'
          ? 'sleepy'
          : mood === 'annoyed'
            ? 'grudge'
            : mood === 'happy'
              ? 'warm'
              : 'curious');

  if (strategy !== 'apology_forgive') {
    miEmotionState.recordDialogueTurn({
      acutePreset: finalPreset,
      category: finalLingeringCategory,
      handPose: finalHandPose,
      emoteGlyph: finalEmote,
      acuteDurationMs: 3400,
    });
  }

  return {
    reply,
    mood,
    rigEmotion,
    expressionPreset: finalPreset,
    secondaryTint: forcedSecondaryTint,
    handPose: finalHandPose,
    emoteCue: finalEmote,
    heartsAllowed: exprCue.heartsAllowed,
    lingeringCategory: finalLingeringCategory,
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
  if (carouselLiveRef.enabled) {
    return formatCarouselYumiContextTag(output, hopfieldHits);
  }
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
