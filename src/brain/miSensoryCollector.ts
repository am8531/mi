/**
 * Live Sensory & World Context Collector (`miSensoryCollector.ts`)
 * ----------------------------------------------------------------
 * Runtime bridge gathering live state from Mi's 3D meadow, Senses (Slot 2),
 * Brain Worker, Built-In Cortex, Emotion State, User Avatar, and Semantic Memory
 * into the compact ~180–280 token Live Sensory & World Packet.
 */

import { worldStore } from '../store/worldStore';
import { carouselLiveRef, carouselStore } from '../store/carouselStore';
import { miConfigRef } from '../config/miTuneConfig';
import { userAvatarState } from '../character/userAvatarState';
import { userAvatarPresence } from '../character/userAvatarPresence';
import { avatarHugState } from '../character/avatarHugController';
import { miAutoSketcher } from '../character/miAutoSketcher';
import { miWorldModel } from './miWorldModel';
import { miFirstPersonVision } from './miFirstPersonVision';
import { miBrainWorker } from './miBrainWorker';
import { miBuiltInCortex } from './miBuiltInCortex';
import { miEmotionState } from './miEmotionState';
import { miGameStateEngine } from './miGameStateEngine';
import { miBondStore } from './miEpisodicDistiller';
import { miLiveSketchObserver } from './miLiveSketchObserver';
import { miAutonomousArcDirector } from './miAutonomousArcs';
import { miPresence } from './miPresence';
import { miWorldContinuity } from './miWorldContinuity';
import {
  mergeCoreAndEpisodicRecall,
  miSemanticMemoryStore,
  normalizeMemoryItemsToRecords,
} from './miSemanticMemory';
import { resolveEffectiveCircadianHour } from '../scene/gazeAndFocusMath';
import {
  buildSensoryWorldPacket,
  miSensoryContext,
  MIN_RECALLED_MEMORY_SCORE,
  resolveSkyPhaseLabel,
  type LiveAvatarWorldSnapshot,
  type SensoryWorldPacketOutput,
} from './miSensoryContext';

function resolveCurrentMiActivity(): string {
  const anim = worldStore.anim;
  if (avatarHugState.phase !== 'none') return 'hugging_user';
  if (miAutoSketcher.isSketching() || anim.isDrawing) {
    return anim.drawingCanvas === 'easel' || worldStore.getState().activeCanvas === 'easel'
      ? 'sketching_easel'
      : 'sketching_ground';
  }
  const label = (anim.autonomousActivityLabel ?? '').toLowerCase();
  if (anim.isMoving) {
    if (anim.lastActionIntent === 'sketch_easel' || label.includes('easel')) return 'walking_to_easel';
    if (anim.lastActionIntent === 'draw_ground' || anim.lastActionIntent === 'draw_nearby') return 'walking_to_ground';
    if (anim.lastActionIntent === 'come_here' || anim.lastActionIntent === 'hug_user' || label.includes('coming over')) {
      return 'walking_to_user';
    }
    if (anim.lastActionIntent === 'sit_together' || label.includes('bench')) return 'walking_to_bench';
    if (anim.lastActionIntent === 'play_ball' || label.includes('ball')) return 'walking_to_ball';
    if (anim.lastActionIntent === 'visit_carousel' || label.includes('carousel')) return 'walking_to_carousel';
    if (anim.lastActionIntent === 'water_flowers' || label.includes('flower') || label.includes('water')) return 'walking_to_flowers';
    if (anim.lastActionIntent === 'look_mirror' || label.includes('mirror')) return 'walking_to_mirror';
    if (anim.lastActionIntent === 'check_mailbox' || label.includes('mailbox')) return 'walking_to_mailbox';
    if (anim.lastActionIntent === 'play_cups' || label.includes('cup') || label.includes('shell')) return 'walking_to_cups';
    if (anim.lastActionIntent === 'play_blocks' || label.includes('block')) return 'walking_to_blocks';
    if (anim.lastActionIntent === 'rest' || label.includes('picnic') || label.includes('blanket')) {
      return 'walking_to_picnic';
    }
    return 'walking';
  }
  if (label.includes('ball')) return 'playing_ball';
  if (label.includes('chime')) return 'playing_chimes';
  if (label.includes('carousel')) return 'listening_carousel';
  if (label.includes('telescope') || label.includes('star')) return 'stargazing';
  if (label.includes('picnic') || label.includes('blanket')) return 'resting_picnic';
  if (label.includes('mailbox')) return 'checking_mailbox';
  if (label.includes('bench') || anim.isSitting) return 'sitting_bench';
  if (anim.isNapping || anim.isSittingOnGround) return 'resting';
  if (label.includes('alongside') || label.includes('beside')) return 'with_user';
  return 'standing_idle';
}

function resolveLastActionSummary(nowMs: number): string | null {
  const anim = worldStore.anim;
  if (!anim.lastActionIntent || anim.lastActionStatus === 'idle') return null;
  const ageMs = nowMs - anim.lastActionUpdatedAt;
  const isActive = anim.lastActionStatus === 'walking' || anim.lastActionStatus === 'executing';
  if (!isActive && ageMs > 25_000) return null;

  const label = anim.lastActionLabel || anim.lastActionIntent.replace(/_/g, ' ');
  switch (anim.lastActionStatus) {
    case 'walking':
      return `walking to ${label}`;
    case 'executing':
      return `currently doing ${label}`;
    case 'completed':
      return `completed ${label}`;
    case 'failed':
      return `could not complete ${label} (standing idle now)`;
    default:
      return null;
  }
}

function resolveLiveAvatarSnapshot(): LiveAvatarWorldSnapshot {
  const avatarOn = miConfigRef.current.avatar.avatarEnabled && userAvatarState.active;
  if (!avatarOn) {
    return {
      present: false,
      distanceM: null,
      posture: 'standing',
      recentGesture: null,
    };
  }
  const miPos = worldStore.anim.position;
  const distM = Math.hypot(userAvatarState.x - miPos[0], userAvatarState.z - miPos[2]);
  let posture: LiveAvatarWorldSnapshot['posture'] = 'standing';
  if (userAvatarState.posture === 'sit') {
    posture = userAvatarState.sitSurface === 'bench' ? 'sitting on bench' : 'sitting on blanket';
  } else if (userAvatarState.speed > 0.12) {
    posture = 'walking';
  }

  let recentGesture: string | null = null;
  if (avatarHugState.phase !== 'none') {
    recentGesture = 'hugging';
  } else if (
    userAvatarPresence.activeUserGesture &&
    userAvatarPresence.activeUserGesture !== 'idle'
  ) {
    recentGesture = userAvatarPresence.activeUserGesture;
  }

  return {
    present: true,
    distanceM: Number.isFinite(distM) ? distM : null,
    posture,
    recentGesture,
  };
}

export interface CollectSensoryPacketOptions {
  queryText?: string;
  recalledMemoriesOverride?: readonly string[];
  nowMs?: number;
}

export function collectLiveSensoryPacket(
  options: CollectSensoryPacketOptions = {},
): SensoryWorldPacketOutput {
  const nowMs = options.nowMs ?? Date.now();
  const st = worldStore.getState();
  const worldOverride = miSensoryContext.getWorldOverride();

  // Single source of truth for rendered sky: read directly from active worldStore preset
  // & miConfigRef.world.skyPreset; never let real-world clock override an active sky preset.
  const activeSkyPreset = miConfigRef.current.world.skyPreset;
  const effectiveHour =
    st.settings.clockMode === 'realtime' && !activeSkyPreset
      ? resolveEffectiveCircadianHour(worldStore.anim.circadianHour, st.settings.sunHeight)
      : null;

  const isCarousel = carouselLiveRef.enabled;
  const csSnap = isCarousel ? carouselStore.getSnapshot() : null;

  const resolveCarouselSkyPhase = (): string => {
    if (!csSnap) return 'bright daylight';
    if (csSnap.era === 'white_void') {
      return 'endless blank white void (nothing else here)';
    }
    const season = csSnap.season ?? 'winter';
    const twilight = Boolean(csSnap.twilightMode || csSnap.era === 'twilight');
    if (twilight) {
      switch (season) {
        case 'spring':
          return 'starry spring twilight sky with twinkling stars, drifting cherry petals, and warm lantern glow';
        case 'summer':
          return 'starry summer twilight sky with twinkling stars, glowing golden fireflies, and warm lantern glow';
        case 'autumn':
          return 'starry autumn twilight sky with twinkling stars, drifting amber leaves, and warm lantern glow';
        case 'winter':
        default:
          return 'starry winter twilight sky with twinkling stars, soft drifting snow, and warm lantern glow';
      }
    }
    switch (season) {
      case 'spring':
        return 'soft blush-white spring sky with a hand-drawn sun and gently drifting cherry blossom petals';
      case 'summer':
        return 'warm sunlit golden summer sky with a bright hand-drawn sun and drifting pollen motes';
      case 'autumn':
        return 'warm amber-cream autumn sky with a hand-drawn sun and tumbling maple leaves';
      case 'winter':
      default:
        return 'bright white winter sky with soft snow gently falling';
    }
  };

  const skyPhase =
    worldOverride?.skyPhase ??
    (isCarousel
      ? resolveCarouselSkyPhase()
      : resolveSkyPhaseLabel(
          st.settings.timeOfDay,
          st.settings.weather,
          activeSkyPreset,
          effectiveHour,
          st.settings.clockMode,
        ));

  const carouselSceneParts: string[] = [];
  if (isCarousel && csSnap) {
    if (csSnap.era === 'white_void') {
      carouselSceneParts.push('empty white void');
    } else {
      const season = csSnap.season ?? 'winter';
      const twilight = Boolean(csSnap.twilightMode || csSnap.era === 'twilight');
      if (twilight) {
        carouselSceneParts.push(
          season === 'summer'
            ? 'starry summer twilight with glowing fireflies and warm lantern'
            : season === 'spring'
              ? 'starry spring twilight with drifting sakura petals and warm lantern'
              : season === 'autumn'
                ? 'starry autumn twilight with falling amber leaves and warm lantern'
                : 'starry winter twilight with drifting snow and warm lantern',
        );
      } else if (season === 'spring') {
        carouselSceneParts.push('spring blossom season with pink sakura petals drifting');
      } else if (season === 'summer') {
        carouselSceneParts.push('warm golden summer afternoon with sunlit motes');
      } else if (season === 'autumn') {
        carouselSceneParts.push('crisp autumn afternoon with tumbling amber maple leaves');
      } else {
        carouselSceneParts.push('winter season with soft snow falling from the sky');
      }
    }
    if (carouselLiveRef.shootingStarActive) {
      carouselSceneParts.push('a bright shooting star is streaking across the twilight sky');
    }
    if (csSnap.catchRallyCount >= 2) {
      carouselSceneParts.push(`playing catch with the grey ball (${csSnap.catchRallyCount} passes in a row)`);
    }
    if (st.carouselSpinning) {
      carouselSceneParts.push('mini carousel is spinning and playing music');
    }
    if (carouselLiveRef.carriedObject !== 'none') {
      carouselSceneParts.push(`holding the ${carouselLiveRef.carriedObject.replace(/_/g, ' ')}`);
    }
    miWorldContinuity.setWearingSunHat(csSnap.yumiWearHat);
    miWorldContinuity.setMirrorFallen(csSnap.mirrorFallen);
    miWorldContinuity.setLanternLit(st.portableLanternLit);
    const continuityClause = miWorldContinuity.formatClause(nowMs);
    if (continuityClause) {
      carouselSceneParts.push(continuityClause);
    }
  }
  const sceneFacts = carouselSceneParts.length > 0 ? carouselSceneParts.join('; ') : null;

  const miActivity = worldOverride?.miActivity ?? resolveCurrentMiActivity();
  const lastActionSummary = resolveLastActionSummary(nowMs);

  const nearbyPropsWithin5m =
    worldOverride?.nearbyPropsWithin5m ??
    miWorldModel
      .getPerceivedObjects()
      .filter((o) => o.category !== 'sky' && Number.isFinite(o.distance) && o.distance <= 5.0)
      .slice(0, 3)
      .map((o) => o.taughtNickname ?? o.canonicalName);

  const avatar = worldOverride?.avatar ?? resolveLiveAvatarSnapshot();

  // Gather top 2–3 semantically recalled memories ONLY when above similarity/score & margin thresholds
  const recalledMemories: string[] = [];
  if (options.recalledMemoriesOverride && options.recalledMemoriesOverride.length > 0) {
    recalledMemories.push(...options.recalledMemoriesOverride.slice(0, 3));
  } else {
    const query = (options.queryText ?? '').trim();
    const memRecords = normalizeMemoryItemsToRecords(st.memories);
    if (query && memRecords.length > 0) {
      const merged = mergeCoreAndEpisodicRecall(query, memRecords, { limit: 3, nowMs });
      for (const hit of merged.hits) {
        if (hit.semanticSimilarity >= 0.24 && hit.score >= MIN_RECALLED_MEMORY_SCORE) {
          recalledMemories.push(hit.record.text);
        }
      }
    } else {
      const semSnap = miSemanticMemoryStore.getSnapshot();
      for (const hit of semSnap.topHits.slice(0, 3)) {
        if (hit.scorePct >= Math.round(MIN_RECALLED_MEMORY_SCORE * 100)) {
          recalledMemories.push(hit.text);
        }
      }
    }
  }

  // Include top live visual perception from Slot 2 Eyes ONLY if both score AND top-1 vs top-2 margin are confident
  const visionSnap = miFirstPersonVision.getSnapshot();
  const topClip = visionSnap.clipInterpretations[0];
  const secondClip = visionSnap.clipInterpretations[1];
  const clipMargin = topClip ? topClip.score - (secondClip?.score ?? 0) : 0;
  const slot2Impressions = [...miSensoryContext.getRecentSlot2Impressions(nowMs)];
  if (topClip && topClip.score >= 0.44 && (visionSnap.clipInterpretations.length <= 1 || clipMargin >= 0.1)) {
    slot2Impressions.unshift(`seeing ${topClip.label}`);
  }

  const workerSnap = miBrainWorker.getSnapshot();
  const cortexSnap = miBuiltInCortex.getSnapshot();
  const grudgeScore = miEmotionState.getGrudgeScore();

  return buildSensoryWorldPacket({
    skyPhase,
    miActivity,
    lastActionSummary,
    nearbyPropsWithin5m,
    avatar,
    recalledMemories,
    slot2Impressions,
    recentSensoryEvents: miSensoryContext.getRecentSensoryEvents(nowMs),
    drives: workerSnap.drives,
    moeTraits: cortexSnap.moeWeights,
    grudgeScore,
    nowMs,
    userMessage: options.queryText,
    excludeLegacyMeadow: isCarousel,
    sceneFacts,
    activeGameLine: miGameStateEngine.formatForLiveScene(nowMs),
    liveSketchLine: miLiveSketchObserver.formatForLiveScene(nowMs),
    interruptedActivity: miAutonomousArcDirector.getInterruptedSummary(nowMs),
    bondSummary: miBondStore.formatForPrompt(),
    returnNote: miPresence.peekReturnNote(),
  });
}
