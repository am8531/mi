/**
 * Live Sensory & World Context Collector (`miSensoryCollector.ts`)
 * ----------------------------------------------------------------
 * Runtime bridge gathering live state from Mi's 3D meadow, Senses (Slot 2),
 * Brain Worker, Built-In Cortex, Emotion State, User Avatar, and Semantic Memory
 * into the compact ~180–280 token Live Sensory & World Packet.
 */

import { worldStore } from '../store/worldStore';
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
import {
  mergeCoreAndEpisodicRecall,
  miSemanticMemoryStore,
  normalizeMemoryItemsToRecords,
} from './miSemanticMemory';
import {
  buildSensoryWorldPacket,
  miSensoryContext,
  resolveSkyPhaseLabel,
  type LiveAvatarWorldSnapshot,
  type SensoryWorldPacketOutput,
} from './miSensoryContext';

function resolveCurrentMiActivity(): string {
  const anim = worldStore.anim;
  if (avatarHugState.phase !== 'none') return 'hugging_user';
  if (miAutoSketcher.isSketching() || anim.isDrawing) {
    return worldStore.getState().activeCanvas === 'easel'
      ? 'sketching_easel'
      : 'sketching_ground';
  }
  const label = (anim.autonomousActivityLabel ?? '').toLowerCase();
  if (label.includes('ball')) return 'playing_ball';
  if (label.includes('chime')) return 'playing_chimes';
  if (label.includes('carousel')) return 'listening_carousel';
  if (label.includes('telescope') || label.includes('star')) return 'stargazing';
  if (label.includes('picnic') || label.includes('blanket')) return 'resting_picnic';
  if (label.includes('mailbox')) return 'checking_mailbox';
  if (label.includes('bench') || anim.isSitting) return 'sitting_bench';
  if (anim.isNapping || anim.isSittingOnGround) return 'resting';
  if (label.includes('alongside') || label.includes('beside')) return 'with_user';
  return 'roaming';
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

  const skyPhase =
    worldOverride?.skyPhase ??
    resolveSkyPhaseLabel(
      st.settings.timeOfDay,
      st.settings.weather,
      miConfigRef.current.world.skyPreset,
    );

  const miActivity = worldOverride?.miActivity ?? resolveCurrentMiActivity();

  const nearbyPropsWithin5m =
    worldOverride?.nearbyPropsWithin5m ??
    miWorldModel
      .getPerceivedObjects()
      .filter((o) => o.category !== 'sky' && Number.isFinite(o.distance) && o.distance <= 5.0)
      .slice(0, 4)
      .map((o) => o.taughtNickname ?? o.canonicalName);

  const avatar = worldOverride?.avatar ?? resolveLiveAvatarSnapshot();

  // Gather top 3–4 semantically recalled memories (Core + Episodic + Slot 2 multimodal)
  const recalledMemories: string[] = [];
  if (options.recalledMemoriesOverride && options.recalledMemoriesOverride.length > 0) {
    recalledMemories.push(...options.recalledMemoriesOverride.slice(0, 4));
  } else {
    const query = (options.queryText ?? '').trim();
    const memRecords = normalizeMemoryItemsToRecords(st.memories);
    if (query && memRecords.length > 0) {
      const merged = mergeCoreAndEpisodicRecall(query, memRecords, { limit: 4, nowMs });
      for (const hit of merged.hits) {
        recalledMemories.push(hit.record.text);
      }
    } else {
      const semSnap = miSemanticMemoryStore.getSnapshot();
      for (const hit of semSnap.topHits.slice(0, 3)) {
        recalledMemories.push(hit.text);
      }
      if (recalledMemories.length < 3 && memRecords.length > 0) {
        for (const rec of memRecords.slice(-3).reverse()) {
          if (recalledMemories.length >= 4) break;
          recalledMemories.push(rec.text);
        }
      }
    }
  }

  // Include top live visual perception from Slot 2 Eyes if strong
  const visionSnap = miFirstPersonVision.getSnapshot();
  const topClip = visionSnap.clipInterpretations[0];
  const slot2Impressions = [...miSensoryContext.getRecentSlot2Impressions(nowMs)];
  if (topClip && topClip.score >= 0.28) {
    slot2Impressions.unshift(`seeing ${topClip.label}`);
  }

  const workerSnap = miBrainWorker.getSnapshot();
  const cortexSnap = miBuiltInCortex.getSnapshot();
  const grudgeScore = miEmotionState.getGrudgeScore();

  return buildSensoryWorldPacket({
    skyPhase,
    miActivity,
    nearbyPropsWithin5m,
    avatar,
    recalledMemories,
    slot2Impressions,
    recentSensoryEvents: miSensoryContext.getRecentSensoryEvents(nowMs),
    drives: workerSnap.drives,
    moeTraits: cortexSnap.moeWeights,
    grudgeScore,
    nowMs,
  });
}
