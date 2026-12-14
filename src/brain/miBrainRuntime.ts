import { useEffect, useState } from 'react';
import type {
  BuiltInPropKind,
  CompanionMood,
  CompanionResponse,
  NeuralExpressionChannels,
  NeuralRigChannels,
  TouchGestureKind,
} from '../types';
import { worldStore } from '../store/worldStore';
import { LANDMARKS } from '../utils/navigation';
import {
  computeCircadianHour,
  formatClockHour,
  getCircadianPhase,
  sampleCircadianVisuals,
} from '../utils/circadian';
import { soundEngine } from '../audio/soundEngine';
import {
  EMOTION_METADATA,
  emotionToCompanionMood,
  resolveEmotionState,
  stepAffectiveCore4D,
  type AffectiveCore4D,
  type EmotionSensoryContext,
  type InternalDrives,
  type MiAttitudeStance,
  type MiEmotionId,
} from './miEmotions';
import {
  ACTION_COUNT,
  ACTION_LABELS,
  EMBODIED_ACTIONS,
  EXPERT_COUNT,
  EXPERT_META,
  MiMotorMicroMoE,
  MiNeuralBrain,
  MOTOR_MICRO_IN_DIM,
  OU_CHANNELS,
  OU_OFFSET,
  SENSORY_DIM,
  type EmbodiedActionId,
  type LayerStats,
  type MoEControlConfig,
  type SerializedMiMind,
} from './miNeuralBrain';
import {
  clearMiMindStorage,
  loadMiMindFromStorage,
  saveMiMindToStorage,
} from './brainStorage';
import {
  pickAttitudeActionMurmur,
  pickMailboxNote,
  pickSulkyFloorTapRefusal,
  pickTouchReactionLine,
} from '../ai/miLocalSpeech';
import { miActiveInference } from './miActiveInference';

export interface BrainUiSnapshot {
  bootstrapping: boolean;
  paramCount: number;
  motorMicroParamCount: number;
  motorMicroActiveExperts: [number, number];
  motorMicroForwardMs: number;
  totalLearningUpdates: number;
  totalStepsLived: number;
  lastForwardMs: number;
  drives: InternalDrives;
  affective4D: AffectiveCore4D;
  dominantEmotion: MiEmotionId;
  secondaryEmotion: MiEmotionId;
  liveRigEmotion: string;
  manualEmotionOverride: string | null;
  manualEmotionRemainingSec: number;
  attitudeStance: MiAttitudeStance;
  expertWeights: number[]; // 6 normalized probabilities
  ouNoise: number[]; // 6 smooth drift channels
  rig: NeuralRigChannels;
  expr: NeuralExpressionChannels;
  moeConfig: MoEControlConfig;
  frozenLayers: string[];
  undoDepth: number;
  weightRevision: number;
  topActions: Array<{ id: EmbodiedActionId; label: string; prob: number }>;
  topActions4: Array<{ id: EmbodiedActionId; label: string; prob: number }>;
  learnedHabits: string[];
  lastActionId: EmbodiedActionId | null;
  lastActionLabel: string;
  lastRewardNote: string;
  circadianHour: number;
  circadianTime: string;
  circadianPhase: string;
  recentTouchSummary: string;
}

type BeatExecutor = (response: CompanionResponse) => Promise<void>;
type BusyChecker = () => boolean;

interface TouchEventRecord {
  kind: TouchGestureKind | 'landmark_tap' | 'prop_tap';
  at: number;
  detail?: string;
}

const ISLAND_RADIUS = 8.4;

const FAVORITE_TOY_POOL: BuiltInPropKind[] = [
  'ball',
  'pinwheel',
  'paper_plane',
  'bubble_wand',
  'teacup',
];

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function normAngleCos(
  miX: number,
  miZ: number,
  facingAngle: number,
  targetX: number,
  targetZ: number,
): [number, number] {
  const dx = targetX - miX;
  const dz = targetZ - miZ;
  const dist = Math.hypot(dx, dz);
  const normDist = clamp(dist / (ISLAND_RADIUS * 1.6), 0, 1);
  if (dist < 0.01) return [0, 1];
  const targetAngle = Math.atan2(dx, dz);
  return [normDist, Math.cos(targetAngle - facingAngle)];
}

/**
 * Live Embodied Runtime Controller for Mi's Continuous 6-Expert MoE Neural Network.
 * Runs 30 Hz continuous rig + expression + OU drift ticks (zero React re-renders),
 * 18-emotion 4D affective core, attitude-shaping rules, and online Actor-Critic learning.
 */
class MiBrainRuntime {
  public readonly brain = new MiNeuralBrain();
  public readonly motorMicro = new MiMotorMicroMoE();
  private started = false;
  private bootstrapping = true;
  private reflexTimer: number | null = null;
  private uiTimer: number | null = null;
  private saveDebounceTimer: number | null = null;
  private startEpochMs = Date.now();
  private lastTickMs = Date.now();
  private lastGruStepMs = 0;
  private nextActionAtMs = Date.now() + 6500;
  private lastUserInteractionMs = Date.now();
  private lastForwardMs = 0.4;

  // Live 18-emotion + attitude state
  private dominantEmotion: MiEmotionId = 'curious';
  private secondaryEmotion: MiEmotionId = 'cozy';
  private manualEmotionOverride: string | null = null;
  private manualEmotionExpiresAtMs = 0;
  private attitudeStance: MiAttitudeStance = 'quiet_observant';
  private sulkyTimerSec = 0;
  private sulkyFloorTapRefusalReady = false;
  private startledTimerSec = 0;
  private recentUndoCount = 0;
  private lastUndoAtMs = 0;
  private shyPeekClockSec = 0;
  private lastZoomBackAtMs = 0;
  private lastWarmWaveAtMs = 0;

  // Decaying tactile / touch sensory channels
  private touchSignals: Record<TouchGestureKind | 'landmark_tap', number> = {
    head_pat: 0,
    head_tap: 0,
    beret_tap: 0,
    cheek_rub: 0,
    body_hold: 0,
    hand_touch: 0,
    rapid_poke: 0,
    floor_tap: 0,
    landmark_tap: 0,
  };
  private recentTouchLog: TouchEventRecord[] = [];
  private lastFloorTapPos: [number, number] | null = null;

  // Action history & undo detection for live implicit rewards
  private lastActionId: EmbodiedActionId | null = null;
  private lastActionSnapshot: {
    action: EmbodiedActionId;
    at: number;
    lanternBoosted?: boolean;
    wearHat?: boolean;
    weather?: string;
    checkedPositive?: boolean;
  } | null = null;
  private lastRewardNote = 'observing & warming up';
  private updatesSinceSave = 0;
  private weightRevision = 0;

  private lastProbs = new Float32Array(ACTION_COUNT);
  private lastExpertWeights = new Float32Array(EXPERT_COUNT).fill(1 / EXPERT_COUNT);
  private lastRig: NeuralRigChannels = { ...worldStore.anim.neuralRig };
  private lastExpr: NeuralExpressionChannels = { ...worldStore.anim.neuralExpr };
  private sensoryBuf = new Float32Array(SENSORY_DIM);
  private motorMicroBuf = new Float32Array(MOTOR_MICRO_IN_DIM);
  private prevUserDrawing = false;

  // External hooks wired by ActionRunner / CortexRuntime / App
  private executeBeat: BeatExecutor | null = null;
  private isRunnerBusy: BusyChecker | null = null;
  private spontaneousSketchBuilder: (() => CompanionResponse | null) | null = null;
  private onSocialExperienceHook:
    | ((topic: string, affinity: number, salience?: number) => void)
    | null = null;
  private lastSpontaneousSketchAtMs = 0;
  private lastAutonomousWhisperAtMs = Date.now();
  private nextWhisperIntervalMs = 75_000;

  // Throttled UI subscribers (~4Hz when Mind panel is open, zero work if nobody listens)
  private uiListeners = new Set<() => void>();
  private cachedSnapshot: BrainUiSnapshot | null = null;

  public bindRunner(exec: BeatExecutor, isBusy: BusyChecker): void {
    this.executeBeat = exec;
    this.isRunnerBusy = isBusy;
  }

  public bindSpontaneousSketchBuilder(fn: () => CompanionResponse | null): void {
    this.spontaneousSketchBuilder = fn;
  }

  public bindSocialExperienceHook(
    fn: (topic: string, affinity: number, salience?: number) => void,
  ): void {
    this.onSocialExperienceHook = fn;
  }

  /**
   * Immediate Sentiment Bridge from Neural Ears -> Embodied MoE 4D Affect & RL Reward.
   */
  public applyEarsSentimentPulse(pulse: {
    dominantSentiment: string;
    strength: number;
    valenceDelta: number;
    arousalDelta: number;
    trustDelta: number;
    mischiefDelta: number;
    rewardDelta: number;
  }): void {
    if (pulse.strength <= 0.04) return;
    const a4 = this.brain.affective4D;
    a4.valence = clamp(a4.valence + pulse.valenceDelta, -1, 1);
    a4.arousal = clamp(a4.arousal + pulse.arousalDelta, 0.05, 0.98);
    a4.mischief = clamp(a4.mischief + pulse.mischiefDelta, 0.02, 0.98);
    if (pulse.trustDelta !== 0) {
      this.brain.drives.trust = clamp(this.brain.drives.trust + pulse.trustDelta, 0.05, 0.98);
    }
    if (pulse.dominantSentiment === 'praise' || pulse.dominantSentiment === 'comfort') {
      this.brain.drives.loneliness = clamp(this.brain.drives.loneliness - 0.14 * pulse.strength, 0.04, 0.95);
      this.sulkyTimerSec = Math.max(0, this.sulkyTimerSec - 12);
    } else if (pulse.dominantSentiment === 'scold') {
      this.brain.drives.playfulness = clamp(this.brain.drives.playfulness - 0.12 * pulse.strength, 0.1, 0.95);
    }
    if (Math.abs(pulse.rewardDelta) > 0.05 && this.lastActionId) {
      this.applyLiveReward(
        pulse.rewardDelta,
        this.lastActionId,
        `ears sentiment (${pulse.dominantSentiment})`,
      );
    } else {
      this.lastRewardNote = `ears sensed ${pulse.dominantSentiment}`;
      this.emitUiSnapshot();
    }
  }

  public async start(): Promise<void> {
    if (this.started) return;
    this.started = true;
    this.startEpochMs = Date.now();
    this.lastTickMs = Date.now();

    const saved = await loadMiMindFromStorage();
    if (saved && this.brain.deserializeMind(saved)) {
      this.bootstrapping = false;
      if (this.brain.timeAwayOnReturnSec > 180) {
        const awayHours = Math.min(24, this.brain.timeAwayOnReturnSec / 3600);
        this.brain.drives.loneliness = clamp(
          this.brain.drives.loneliness + 0.16 + awayHours * 0.04,
          0.1,
          0.95,
        );
        this.brain.drives.curiosity = clamp(this.brain.drives.curiosity + 0.12, 0.2, 0.95);
        this.lastRewardNote = `welcomed you back after ${Math.round(this.brain.timeAwayOnReturnSec / 60)}m away`;
      } else {
        this.lastRewardNote = 'restored MoE neural mind';
      }
    } else {
      this.bootstrapping = true;
      this.emitUiSnapshot();
      await this.brain.runNewbornBootstrapChunked(3200, 400, 98765);
      this.bootstrapping = false;
      this.lastRewardNote = '6-expert newborn instincts ready';
      void saveMiMindToStorage(this.brain.serializeMind());
    }

    // Immediate first forward pass
    this.encodeSensoryVector();
    const first = this.brain.forward(this.sensoryBuf, true, false);
    this.lastProbs.set(first.actionProbs);
    this.lastExpertWeights.set(first.expertWeights);
    this.lastRig = first.rig;
    this.lastExpr = first.expr;
    this.writeRigToAnim(first.rig, first.expr, first.reflex);
    this.emitUiSnapshot();

    // 30 Hz Continuous MoE Rig, Expression, OU Drift & Emotion Loop (zero React setState!)
    this.reflexTimer = window.setInterval(() => {
      this.tickReflex();
    }, 33);

    // Throttled Mind Inspector / Weights Lab UI stream (2 Hz = 500ms ONLY when subscribed)
    this.uiTimer = window.setInterval(() => {
      if (this.uiListeners.size > 0) {
        this.emitUiSnapshot();
      }
    }, 500);

    // Flush dirty brain weights immediately when app backgrounds or closes
    const flushMindNow = () => {
      if (this.saveDebounceTimer !== null) {
        clearTimeout(this.saveDebounceTimer);
        this.saveDebounceTimer = null;
        void saveMiMindToStorage(this.brain.serializeMind());
      }
    };
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', () => {
        if (document.hidden) flushMindNow();
      });
    }
    window.addEventListener('pagehide', flushMindNow);
  }

  public stop(): void {
    this.started = false;
    if (this.reflexTimer !== null) {
      clearInterval(this.reflexTimer);
      this.reflexTimer = null;
    }
    if (this.uiTimer !== null) {
      clearInterval(this.uiTimer);
      this.uiTimer = null;
    }
    if (this.saveDebounceTimer !== null) {
      clearTimeout(this.saveDebounceTimer);
      this.saveDebounceTimer = null;
    }
    void saveMiMindToStorage(this.brain.serializeMind());
  }

  private scheduleDebouncedSave(): void {
    if (this.saveDebounceTimer !== null) return;
    this.saveDebounceTimer = window.setTimeout(() => {
      this.saveDebounceTimer = null;
      void saveMiMindToStorage(this.brain.serializeMind());
    }, 60_000);
  }

  public subscribeUi(listener: () => void): () => void {
    this.uiListeners.add(listener);
    return () => {
      this.uiListeners.delete(listener);
    };
  }

  public getUiSnapshot(): BrainUiSnapshot {
    if (!this.cachedSnapshot) {
      this.cachedSnapshot = this.buildUiSnapshot();
    }
    return this.cachedSnapshot;
  }

  private emitUiSnapshot(): void {
    this.cachedSnapshot = this.buildUiSnapshot();
    this.uiListeners.forEach((fn) => fn());
  }

  private buildUiSnapshot(): BrainUiSnapshot {
    const hour = worldStore.anim.circadianHour;
    const recent = this.recentTouchLog
      .filter((e) => Date.now() - e.at < 35_000)
      .slice(-3)
      .map((e) => `${e.kind.replace(/_/g, ' ')} ${Math.round((Date.now() - e.at) / 1000)}s ago`)
      .join(', ');

    return {
      bootstrapping: this.bootstrapping,
      paramCount: this.brain.paramCount,
      motorMicroParamCount: this.motorMicro.getParamCount(),
      motorMicroActiveExperts: this.motorMicro.lastActiveExperts,
      motorMicroForwardMs: this.motorMicro.lastForwardMs,
      totalLearningUpdates: this.brain.totalLearningUpdates,
      totalStepsLived: this.brain.totalStepsLived,
      lastForwardMs: Number(this.lastForwardMs.toFixed(2)),
      drives: { ...this.brain.drives },
      affective4D: { ...this.brain.affective4D },
      dominantEmotion: this.dominantEmotion,
      secondaryEmotion: this.secondaryEmotion,
      liveRigEmotion:
        this.manualEmotionOverride ??
        worldStore.anim.liveRigEmotion ??
        this.dominantEmotion,
      manualEmotionOverride: this.manualEmotionOverride,
      manualEmotionRemainingSec: this.manualEmotionOverride
        ? Math.max(0, Math.ceil((this.manualEmotionExpiresAtMs - Date.now()) / 1000))
        : 0,
      attitudeStance: this.attitudeStance,
      expertWeights: Array.from(this.lastExpertWeights),
      ouNoise: Array.from(this.brain.ouNoise),
      rig: { ...this.lastRig },
      expr: { ...this.lastExpr },
      moeConfig: {
        ...this.brain.moeConfig,
        manualExpertWeights: [...this.brain.moeConfig.manualExpertWeights] as [
          number,
          number,
          number,
          number,
          number,
          number,
        ],
        mutedExperts: [...this.brain.moeConfig.mutedExperts] as [
          boolean,
          boolean,
          boolean,
          boolean,
          boolean,
          boolean,
        ],
      },
      frozenLayers: Array.from(this.brain.frozenLayers),
      undoDepth: this.brain.getUndoDepth(),
      weightRevision: this.weightRevision,
      topActions: this.brain.getTopActions(this.lastProbs, 3),
      topActions4: this.brain.getTopActions(this.lastProbs, 4),
      learnedHabits: this.brain.getLearnedHabitsSummary(worldStore.getState().settings.wearHat),
      lastActionId: this.lastActionId,
      lastActionLabel: this.lastActionId ? ACTION_LABELS[this.lastActionId] : 'observing quietly',
      lastRewardNote: this.lastRewardNote,
      circadianHour: hour,
      circadianTime: formatClockHour(hour),
      circadianPhase: getCircadianPhase(hour),
      recentTouchSummary: recent || 'none recently',
    };
  }

  // ============================================================================
  // Adjustable Neural Weights Lab Mutations (instant live effect on Mi!)
  // ============================================================================
  public updateMoEConfig(patch: Partial<MoEControlConfig>): void {
    Object.assign(this.brain.moeConfig, patch);
    this.runImmediatePreviewForward();
    this.scheduleDebouncedSave();
    this.emitUiSnapshot();
  }

  public setManualExpertWeight(expertIdx: number, val: number): void {
    if (expertIdx < 0 || expertIdx >= EXPERT_COUNT) return;
    this.brain.moeConfig.manualExpertWeights[expertIdx] = clamp(val, 0, 1);
    this.brain.moeConfig.gateMode = 'manual';
    this.brain.moeConfig.soloExpert = null;
    this.runImmediatePreviewForward();
    this.scheduleDebouncedSave();
    this.emitUiSnapshot();
  }

  public toggleExpertSolo(expertIdx: number): void {
    if (expertIdx < 0 || expertIdx >= EXPERT_COUNT) return;
    this.brain.moeConfig.soloExpert =
      this.brain.moeConfig.soloExpert === expertIdx ? null : expertIdx;
    this.runImmediatePreviewForward();
    this.scheduleDebouncedSave();
    this.emitUiSnapshot();
  }

  public toggleExpertMute(expertIdx: number): void {
    if (expertIdx < 0 || expertIdx >= EXPERT_COUNT) return;
    this.brain.moeConfig.mutedExperts[expertIdx] = !this.brain.moeConfig.mutedExperts[expertIdx];
    if (this.brain.moeConfig.soloExpert === expertIdx && this.brain.moeConfig.mutedExperts[expertIdx]) {
      this.brain.moeConfig.soloExpert = null;
    }
    this.runImmediatePreviewForward();
    this.scheduleDebouncedSave();
    this.emitUiSnapshot();
  }

  public setDriveTestValue(key: keyof InternalDrives, val: number): void {
    this.brain.drives[key] = clamp(val, 0.02, 0.99);
    // Sync immediate attitude cues when testing drives in Mind Lab
    if (key === 'patience' && val < 0.3) {
      this.sulkyTimerSec = Math.max(this.sulkyTimerSec, 12);
      this.sulkyFloorTapRefusalReady = true;
    } else if (key === 'patience' && val > 0.7) {
      this.sulkyTimerSec = 0;
      this.sulkyFloorTapRefusalReady = false;
    }
    this.runImmediatePreviewForward();
    this.scheduleDebouncedSave();
    this.emitUiSnapshot();
  }

  public setManualEmotionOverride(emotion: string | null, durationMs = 15_000): void {
    const clean = emotion ? emotion.trim().toLowerCase() : null;
    if (!clean) {
      this.clearManualEmotionOverride();
      return;
    }
    this.manualEmotionOverride = clean;
    this.manualEmotionExpiresAtMs = Date.now() + Math.max(1_000, durationMs);
    worldStore.anim.manualEmotionOverride = clean;
    worldStore.anim.liveRigEmotion = clean;
    if (clean !== 'sleepy' && clean !== 'sleepy_drowsy') {
      worldStore.anim.isNapping = false;
    }
    this.lastRewardNote = `manual emotion: ${clean.replace(/_/g, ' ')}`;
    this.emitUiSnapshot();
  }

  public clearManualEmotionOverride(): void {
    this.manualEmotionOverride = null;
    this.manualEmotionExpiresAtMs = 0;
    worldStore.anim.manualEmotionOverride = null;
    worldStore.anim.liveRigEmotion = this.dominantEmotion;
    this.lastRewardNote = 'returned to auto emotion';
    this.emitUiSnapshot();
  }

  public getNamedSynapseWeight(sourceIdx: number, targetKey: string): number {
    return this.brain.getNamedSynapseWeight(sourceIdx, targetKey);
  }

  public setNamedSynapseWeight(
    sourceIdx: number,
    targetKey: string,
    val: number,
    recordUndo = true,
  ): void {
    this.brain.setNamedSynapseWeight(sourceIdx, targetKey, val, recordUndo);
    this.weightRevision += 1;
    this.runImmediatePreviewForward();
    this.scheduleDebouncedSave();
    this.emitUiSnapshot();
  }

  public resetNamedSynapseWeight(sourceIdx: number, targetKey: string): number {
    const val = this.brain.resetNamedSynapseWeight(sourceIdx, targetKey);
    this.weightRevision += 1;
    this.runImmediatePreviewForward();
    this.scheduleDebouncedSave();
    this.emitUiSnapshot();
    return val;
  }

  public getLayerSlice(layerId: string): Float32Array | null {
    return this.brain.getLayerSlice(layerId);
  }

  public getLayerStats(layerId: string): LayerStats | null {
    return this.brain.getLayerStats(layerId);
  }

  public getLayerWeight(layerId: string, row: number, col: number): number {
    return this.brain.getLayerWeight(layerId, row, col);
  }

  public setLayerWeight(
    layerId: string,
    row: number,
    col: number,
    val: number,
    recordUndo = true,
  ): void {
    this.brain.setLayerWeight(layerId, row, col, val, recordUndo);
    this.weightRevision += 1;
    this.runImmediatePreviewForward();
    this.scheduleDebouncedSave();
    this.emitUiSnapshot();
  }

  public injectLayerNoise(layerId: string, sigma: number): void {
    this.brain.injectLayerNoise(layerId, sigma);
    this.weightRevision += 1;
    this.lastRewardNote = `injected σ=${sigma.toFixed(2)} noise in ${layerId}`;
    this.runImmediatePreviewForward();
    this.scheduleDebouncedSave();
    this.emitUiSnapshot();
  }

  public scaleLayerWeights(layerId: string, factor: number): void {
    this.brain.scaleLayerWeights(layerId, factor);
    this.weightRevision += 1;
    this.lastRewardNote = `scaled ${layerId} ×${factor}`;
    this.runImmediatePreviewForward();
    this.scheduleDebouncedSave();
    this.emitUiSnapshot();
  }

  public pruneSmallLayerWeights(layerId: string, fraction: number): void {
    this.brain.pruneSmallLayerWeights(layerId, fraction);
    this.weightRevision += 1;
    this.lastRewardNote = `pruned ${Math.round(fraction * 100)}% smallest in ${layerId}`;
    this.runImmediatePreviewForward();
    this.scheduleDebouncedSave();
    this.emitUiSnapshot();
  }

  public toggleLayerFrozen(layerId: string): boolean {
    const frozen = this.brain.toggleLayerFrozen(layerId);
    this.lastRewardNote = `${frozen ? 'froze' : 'unfroze'} ${layerId}`;
    this.scheduleDebouncedSave();
    this.emitUiSnapshot();
    return frozen;
  }

  public undoLastWeightEdit(): boolean {
    const ok = this.brain.undoLastWeightEdit();
    if (ok) {
      this.weightRevision += 1;
      this.lastRewardNote = 'undid last weight edit';
      this.runImmediatePreviewForward();
      this.scheduleDebouncedSave();
      this.emitUiSnapshot();
    }
    return ok;
  }

  private runImmediatePreviewForward(): void {
    if (this.bootstrapping) return;
    this.encodeSensoryVector();
    const out = this.brain.forward(this.sensoryBuf, false, true);
    this.lastProbs.set(out.actionProbs);
    this.lastExpertWeights.set(out.expertWeights);
    this.lastRig = out.rig;
    this.lastExpr = out.expr;
    const ctx = this.buildEmotionSensoryContext();
    this.brain.affective4D = stepAffectiveCore4D(
      this.brain.affective4D,
      this.brain.drives,
      ctx,
      0.4,
    );
    const resolved = resolveEmotionState(
      this.brain.affective4D,
      this.brain.drives,
      ctx,
      out.emotionLogits,
    );
    this.dominantEmotion = resolved.dominant;
    this.secondaryEmotion = resolved.secondary;
    this.attitudeStance = resolved.attitude;
    this.writeRigToAnim(out.rig, out.expr, out.reflex);
  }

  // ============================================================================
  // Tactile Multi-Zone Touch & Attitude Rules
  // ============================================================================
  public recordTouchGesture(
    kind: TouchGestureKind,
    options?: { worldPos?: [number, number, number] },
  ): void {
    const now = Date.now();
    this.lastUserInteractionMs = now;
    this.touchSignals[kind] = 1.0;
    this.recentTouchLog.push({ kind, at: now });
    if (this.recentTouchLog.length > 12) this.recentTouchLog.shift();

    if (worldStore.anim.isNapping) {
      worldStore.anim.isNapping = false;
      this.brain.drives.energy = clamp(this.brain.drives.energy + 0.18, 0.25, 1);
    }

    const wasLonelyOrSulky =
      this.attitudeStance === 'seeking_closeness' || this.attitudeStance === 'sulky';
    const withinRecentAction =
      this.lastActionSnapshot !== null && now - this.lastActionSnapshot.at <= 12_000;

    if (kind === 'head_pat') {
      // Gentle slow head strokes melt shyness, loneliness & sulkiness into tender warmth!
      this.brain.drives.loneliness = clamp(this.brain.drives.loneliness - 0.18, 0.02, 0.98);
      this.brain.drives.shyness = clamp(this.brain.drives.shyness - 0.09, 0.04, 0.96);
      this.brain.drives.attachment = clamp(this.brain.drives.attachment + 0.07, 0.05, 0.99);
      this.brain.drives.patience = clamp(this.brain.drives.patience + 0.14, 0.05, 0.99);
      this.brain.drives.playfulness = clamp(this.brain.drives.playfulness + 0.05, 0.05, 0.98);
      this.sulkyTimerSec = Math.max(0, this.sulkyTimerSec - 12);
      if (this.sulkyTimerSec <= 0.5) this.sulkyFloorTapRefusalReady = false;

      worldStore.setMood('happy');
      worldStore.triggerHeartBurst();
      const line = pickTouchReactionLine('head_pat', this.dominantEmotion, this.attitudeStance, wasLonelyOrSulky);
      if (line) worldStore.setSpeech(line, line, 4500, 'user');

      this.applyLiveReward(
        withinRecentAction ? 0.9 : 0.6,
        withinRecentAction ? this.lastActionSnapshot!.action : 'emote_affection',
        wasLonelyOrSulky ? 'gentle pat melted mood (+tender)' : 'gentle head pat (+trust)',
      );
      this.onSocialExperienceHook?.('head pat', 0.85, 0.9);
      if (!this.isRunnerBusy?.()) {
        this.scheduleImmediateSalientDecision(380);
      }
      return;
    }

    if (kind === 'cheek_rub') {
      this.brain.drives.loneliness = clamp(this.brain.drives.loneliness - 0.14, 0.02, 0.98);
      this.brain.drives.attachment = clamp(this.brain.drives.attachment + 0.06, 0.05, 0.99);
      if (this.brain.drives.shyness > 0.6) {
        // Shy Mi gets delightfully flustered when you rub her cheek!
        this.brain.affective4D.arousal = clamp(this.brain.affective4D.arousal + 0.25, 0.05, 1);
      }
      worldStore.setMood('happy');
      worldStore.triggerHeartBurst();
      worldStore.triggerGesture('tilt');
      const line = pickTouchReactionLine('cheek_rub', this.dominantEmotion, this.attitudeStance, wasLonelyOrSulky);
      if (line) worldStore.setSpeech(line, line, 4500, 'user');
      this.applyLiveReward(
        withinRecentAction ? 0.8 : 0.52,
        withinRecentAction ? this.lastActionSnapshot!.action : 'emote_affection',
        'soft cheek rub (+trust)',
      );
      return;
    }

    if (kind === 'body_hold') {
      this.brain.drives.loneliness = clamp(this.brain.drives.loneliness - 0.26, 0.02, 0.98);
      this.brain.drives.shyness = clamp(this.brain.drives.shyness - 0.12, 0.04, 0.96);
      this.brain.drives.attachment = clamp(this.brain.drives.attachment + 0.1, 0.05, 0.99);
      this.brain.drives.patience = clamp(this.brain.drives.patience + 0.18, 0.05, 0.99);
      this.sulkyTimerSec = 0;
      this.sulkyFloorTapRefusalReady = false;
      worldStore.setMood('happy');
      worldStore.triggerHeartBurst();
      const line = pickTouchReactionLine('body_hold', this.dominantEmotion, this.attitudeStance, wasLonelyOrSulky) ?? '...warm.';
      worldStore.setSpeech(line, line, 4500, 'user');
      this.applyLiveReward(
        withinRecentAction ? 0.95 : 0.7,
        withinRecentAction ? this.lastActionSnapshot!.action : 'emote_affection',
        'comforting hold (+tender)',
      );
      return;
    }

    if (kind === 'hand_touch') {
      worldStore.setMood('curious');
      worldStore.triggerGesture('wave');
      const line = pickTouchReactionLine('hand_touch', this.dominantEmotion, this.attitudeStance);
      if (line) worldStore.setSpeech(line, line, 4500, 'user');
      this.applyLiveReward(
        withinRecentAction ? 0.7 : 0.42,
        withinRecentAction ? this.lastActionSnapshot!.action : 'emote_affection',
        'held puff hand (+trust)',
      );
      return;
    }

    if (kind === 'beret_tap') {
      worldStore.toggleHat();
      this.applyLiveReward(0.35, 'toggle_beret', 'playful beret tap');
      return;
    }

    if (kind === 'rapid_poke') {
      this.brain.drives.patience = clamp(this.brain.drives.patience - 0.3, 0.05, 0.98);
      this.brain.drives.overstimulation = clamp(this.brain.drives.overstimulation + 0.28, 0.02, 0.98);
      this.sulkyTimerSec = 22;
      this.sulkyFloorTapRefusalReady = true;
      worldStore.setMood('annoyed');
      worldStore.triggerGesture('shrug');
      soundEngine.playVoiceBlip('annoyed', 110);
      const line = pickTouchReactionLine('rapid_poke', 'sulky', 'sulky');
      if (line) worldStore.setSpeech(line, line, 4500);
      this.applyLiveReward(-0.78, 'emote_pout', 'rapid poking -> sulky attitude');
      this.onSocialExperienceHook?.('rapid poke', -0.75, 0.85);
      this.scheduleImmediateSalientDecision(240);
      return;
    }

    if (kind === 'head_tap') {
      // Quick taps startle shy Mi!
      if (this.brain.drives.shyness > 0.62 && this.brain.drives.trust < 0.6) {
        this.startledTimerSec = 4.0;
        this.brain.drives.overstimulation = clamp(this.brain.drives.overstimulation + 0.14, 0.02, 0.98);
        worldStore.setMood('surprised');
        worldStore.triggerGesture('hop');
        const line = pickTouchReactionLine('head_tap', 'startled', 'avoidant');
        if (line) worldStore.setSpeech(line, line, 3600);
        this.emitUiSnapshot();
        return;
      }
      worldStore.petPip();
      if (withinRecentAction) {
        this.applyLiveReward(0.45, this.lastActionSnapshot!.action, 'gentle tap after action');
      }
      return;
    }

    if (kind === 'floor_tap' && options?.worldPos) {
      // Attitude Rule: Sulky / Pouty Mi ignores your FIRST floor tap with a stubborn puff/shrug!
      if (
        (this.attitudeStance === 'sulky' || this.sulkyTimerSec > 2) &&
        this.sulkyFloorTapRefusalReady
      ) {
        this.sulkyFloorTapRefusalReady = false;
        worldStore.setMood('annoyed');
        worldStore.triggerGesture('shrug');
        soundEngine.playVoiceBlip('annoyed', 95);
        const refusal = pickSulkyFloorTapRefusal();
        worldStore.setSpeech(refusal, refusal, 4200);
        this.lastRewardNote = 'sulky — ignored first floor tap';
        this.emitUiSnapshot();
        return;
      }

      this.lastFloorTapPos = [options.worldPos[0], options.worldPos[2]];
      worldStore.anim.lookTarget = [options.worldPos[0], 0.12, options.worldPos[2]];
      soundEngine.playFootstep();
      this.scheduleImmediateSalientDecision(180);
    }
  }

  public recordUserWorldAction(
    kind: 'lamp' | 'weather' | 'beret' | 'toy_play' | 'landmark',
    detail?: string,
  ): void {
    const now = Date.now();
    this.lastUserInteractionMs = now;
    this.touchSignals.landmark_tap = 0.85;
    this.recentTouchLog.push({
      kind: kind === 'toy_play' ? 'prop_tap' : 'landmark_tap',
      at: now,
      detail,
    });
    if (this.recentTouchLog.length > 12) this.recentTouchLog.shift();

    const snap = this.lastActionSnapshot;
    if (!snap) return;
    const ageMs = now - snap.at;

    // Repeatedly undoing Mi's choices within 10s makes her pouty/sulky!
    if (ageMs <= 10_000) {
      const isUndo =
        (kind === 'lamp' && snap.action === 'interact_lamp') ||
        (kind === 'beret' && snap.action === 'toggle_beret') ||
        (kind === 'weather' && snap.action === 'shift_atmosphere');
      if (isUndo) {
        this.recentUndoCount = now - this.lastUndoAtMs < 45_000 ? this.recentUndoCount + 1 : 1;
        this.lastUndoAtMs = now;
        this.brain.drives.patience = clamp(this.brain.drives.patience - 0.18, 0.05, 0.98);
        if (this.recentUndoCount >= 2) {
          this.sulkyTimerSec = 18;
          this.sulkyFloorTapRefusalReady = true;
          worldStore.setMood('annoyed');
          worldStore.triggerGesture('shrug');
        }
        this.applyLiveReward(-0.82, snap.action, `user undid Mi's ${ACTION_LABELS[snap.action]}`);
        this.lastActionSnapshot = null;
        return;
      }
    }

    if (kind === 'toy_play' && snap.action === 'spawn_favorite_toy' && ageMs <= 30_000) {
      this.applyLiveReward(0.85, 'spawn_favorite_toy', 'played with toy Mi brought out');
      this.lastActionSnapshot = null;
      return;
    }

    if (kind === 'toy_play' && snap.action === 'kick_ball' && ageMs <= 20_000) {
      this.applyLiveReward(0.75, 'kick_ball', 'played ball together');
      this.lastActionSnapshot = null;
    }
  }

  public recordUserDrawing(active: boolean, worldPos: [number, number, number] | null): void {
    worldStore.anim.isUserDrawingNow = active;
    if (worldPos) {
      worldStore.anim.lastUserDrawWorldPos = worldPos;
      worldStore.anim.lookTarget = worldPos;
    }
    this.lastUserInteractionMs = Date.now();

    if (active && !this.prevUserDrawing) {
      this.brain.drives.curiosity = clamp(this.brain.drives.curiosity + 0.14, 0.1, 0.98);
      if (!this.isRunnerBusy?.()) {
        this.scheduleImmediateSalientDecision(420);
      }
    } else if (!active && this.prevUserDrawing) {
      if (worldStore.anim.isWatchingDrawing) {
        worldStore.anim.isWatchingDrawing = false;
        worldStore.setMood('happy');
        worldStore.triggerGesture('hop');
        this.applyLiveReward(0.55, 'watch_user_drawing', 'watched your sketch finish');
      }
    }
    this.prevUserDrawing = active;
  }

  public recordChatSentimentReward(userText: string, miMood?: CompanionMood): void {
    this.lastUserInteractionMs = Date.now();
    const lower = userText.toLowerCase();
    const isWarm =
      /\b(good girl|love|cute|sweet|thank|thanks|nice|great|proud|cozy|warm|friend|pat|hug|yay|awesome|beautiful)\b/.test(
        lower,
      ) || miMood === 'happy';
    const isScolding =
      /\b(stop|bad|annoying|shut up|go away|hate|ugly|dumb|stupid|don't|dont do that|leave me alone)\b/.test(
        lower,
      ) || miMood === 'annoyed';

    if (isWarm && !isScolding) {
      this.sulkyTimerSec = Math.max(0, this.sulkyTimerSec - 10);
      this.applyLiveReward(0.65, undefined, 'warm conversation (+trust)');
    } else if (isScolding) {
      this.sulkyTimerSec = Math.max(this.sulkyTimerSec, 15);
      this.sulkyFloorTapRefusalReady = true;
      this.applyLiveReward(-0.7, undefined, 'scolding tone (-trust)');
    }
  }

  private applyLiveReward(
    reward: number,
    targetAction: EmbodiedActionId | undefined,
    note: string,
  ): void {
    this.brain.applyReward(reward, targetAction);
    this.motorMicro.reinforceOnline(reward);
    this.lastRewardNote = note;
    this.updatesSinceSave += 1;
    if (this.updatesSinceSave >= 3) {
      this.updatesSinceSave = 0;
      void saveMiMindToStorage(this.brain.serializeMind());
    }
    this.emitUiSnapshot();
  }

  private scheduleImmediateSalientDecision(delayMs = 250): void {
    const target = Date.now() + delayMs;
    if (target < this.nextActionAtMs) {
      this.nextActionAtMs = target;
    }
  }

  private buildEmotionSensoryContext(): EmotionSensoryContext {
    const anim = worldStore.anim;
    const hour = anim.circadianHour;
    const cameraClose = clamp((6.0 - anim.cameraProximity) / 3.4, 0, 1);
    return {
      cameraClose,
      cameraStareSec: anim.cameraStareDuration,
      cameraShake: 0,
      headPat: this.touchSignals.head_pat,
      cheekRub: this.touchSignals.cheek_rub,
      bodyHold: this.touchSignals.body_hold,
      rapidPoke: this.touchSignals.rapid_poke,
      isNapping: anim.isNapping,
      isLateNight: hour >= 22.0 || hour < 5.5,
      isUserDrawing: anim.isUserDrawingNow,
      sulkyTimerSec: this.sulkyTimerSec,
      startledTimerSec: this.startledTimerSec,
      recentUndoCount: this.recentUndoCount,
    };
  }

  /**
   * Encodes all 84 normalized sensory + 4D affect + 6-ch OU smooth noise floats (zero GC).
   */
  private encodeSensoryVector(): void {
    const s = this.sensoryBuf;
    s.fill(0);

    const st = worldStore.getState();
    const anim = worldStore.anim;
    const [miX, , miZ] = anim.position;
    const facing = anim.facingAngle;

    // 1. Proprioception & Ground Awareness [0..29]
    s[0] = clamp(miX / ISLAND_RADIUS, -1, 1);
    s[1] = clamp(miZ / ISLAND_RADIUS, -1, 1);
    s[2] = clamp(Math.hypot(miX, miZ) / ISLAND_RADIUS, 0, 1);
    s[3] = clamp(anim.velocity[0] / 3.0, -1, 1);
    s[4] = clamp(anim.velocity[1] / 3.0, -1, 1);
    s[5] = Math.sin(facing);
    s[6] = Math.cos(facing);
    s[7] = anim.isSitting ? 1 : 0;

    const lmCoords: [number, number][] = [
      [LANDMARKS.lamp.x, LANDMARKS.lamp.z],
      [LANDMARKS.tree.x, LANDMARKS.tree.z],
      [LANDMARKS.puddle.x, LANDMARKS.puddle.z],
      [LANDMARKS.sprout.x, LANDMARKS.sprout.z],
      [LANDMARKS.books.x, LANDMARKS.books.z],
      [-1.85, -7.2],
      [LANDMARKS.mailbox.x, LANDMARKS.mailbox.z],
    ];
    for (let i = 0; i < lmCoords.length; i++) {
      const [d, c] = normAngleCos(miX, miZ, facing, lmCoords[i][0], lmCoords[i][1]);
      s[8 + i * 2] = d;
      s[9 + i * 2] = c;
    }

    const extraCoords: [number, number][] = [
      [LANDMARKS.benchSeat.x, LANDMARKS.benchSeat.z],
      [LANDMARKS.easelCenter.x, LANDMARKS.easelCenter.z],
      [LANDMARKS.floorCenter.x, LANDMARKS.floorCenter.z],
    ];
    for (let i = 0; i < extraCoords.length; i++) {
      const [d, c] = normAngleCos(miX, miZ, facing, extraCoords[i][0], extraCoords[i][1]);
      s[22 + i * 2] = d;
      s[23 + i * 2] = c;
    }

    let nearestPropDist = 1;
    let nearestPropCos = 0;
    for (const p of st.props) {
      const [d, c] = normAngleCos(miX, miZ, facing, p.position[0], p.position[2]);
      if (d < nearestPropDist) {
        nearestPropDist = d;
        nearestPropCos = c;
      }
    }
    s[28] = nearestPropDist;
    s[29] = nearestPropCos;

    // 2. Camera & User Gaze Awareness [30..36]
    // NOTE: s[30] is inverted zoom-closeness (1 = user zoomed right in, 0 = far) so Named Synapses read intuitively!
    s[30] = clamp((7.5 - anim.cameraProximity) / 5.5, 0, 1);
    s[31] = clamp(anim.cameraStareDot, -1, 1);
    s[32] = clamp(anim.cameraStareDuration / 6.0, 0, 1);
    s[33] = 0;
    s[34] = clamp(anim.pointerNdcX, -1, 1);
    s[35] = clamp(anim.pointerNdcY, -1, 1);
    s[36] = clamp(anim.pointerDistToMi, 0, 1);

    // 3. Tactile / Touch decaying intensities [37..45]
    s[37] = this.touchSignals.head_pat;
    s[38] = this.touchSignals.head_tap;
    s[39] = this.touchSignals.beret_tap;
    s[40] = this.touchSignals.cheek_rub;
    s[41] = this.touchSignals.body_hold;
    s[42] = this.touchSignals.hand_touch;
    s[43] = this.touchSignals.rapid_poke;
    s[44] = this.touchSignals.floor_tap;
    s[45] = this.touchSignals.landmark_tap;

    // 4. Environment & Continuous Circadian Clock [46..61]
    const rad = (anim.circadianHour / 24) * Math.PI * 2;
    s[46] = Math.sin(rad);
    s[47] = Math.cos(rad);
    s[48] = anim.ambientLightLevel;
    s[49] = st.settings.weather === 'breeze' ? 1 : 0;
    s[50] = st.settings.weather === 'petals' ? 1 : 0;
    s[51] = st.settings.weather === 'drizzle' ? 1 : 0;
    s[52] = st.lanternBoosted ? 1 : 0;
    s[53] = clamp((st.gardenBloomLevel - 1) / 2, 0, 1);
    s[54] = st.settings.wearHat ? 1 : 0;
    s[55] = clamp(st.mailboxLetters.length / 5, 0, 1);
    s[56] = st.floorDataUrl || st.canvasDirtySinceTurn.floor ? 1 : 0;
    s[57] = st.easelDataUrl || st.canvasDirtySinceTurn.easel ? 1 : 0;
    s[58] = anim.isUserDrawingNow ? 1 : 0;
    s[59] = clamp(st.props.length / 8, 0, 1);
    s[60] = clamp((Date.now() - this.lastUserInteractionMs) / 90_000, 0, 1);
    s[61] = clamp(this.brain.timeAwayOnReturnSec / 7200, 0, 1);

    // 5. Internal Drives [62..70]
    const d = this.brain.drives;
    s[62] = d.energy;
    s[63] = d.curiosity;
    s[64] = d.loneliness;
    s[65] = d.trust;
    s[66] = d.shyness;
    s[67] = d.playfulness;
    s[68] = d.patience;
    s[69] = d.attachment;
    s[70] = d.overstimulation;

    // 6. Continuous 4D Affective Core [71..74]
    const a4 = this.brain.affective4D;
    s[71] = a4.valence;
    s[72] = a4.arousal;
    s[73] = a4.socialOpenness;
    s[74] = a4.mischief;

    // 7. Cooldown Aggregates [75..77]
    let worldCd = 0;
    let socialCd = 0;
    let selfCd = 0;
    for (let i = 0; i < ACTION_COUNT; i++) {
      const cd = this.brain.actionCooldowns[i];
      if (i <= 10) worldCd += cd;
      else if (i <= 16) socialCd += cd;
      else selfCd += cd;
    }
    s[75] = clamp(worldCd / 3, 0, 1);
    s[76] = clamp(socialCd / 2, 0, 1);
    s[77] = clamp(selfCd / 2, 0, 1);

    // 8. 6-channel Ornstein-Uhlenbeck Smooth Stochastic Drift [78..83]
    for (let k = 0; k < OU_CHANNELS; k++) {
      s[OU_OFFSET + k] = this.brain.ouNoise[k];
    }
  }

  private writeRigToAnim(
    rig: NeuralRigChannels,
    expr: NeuralExpressionChannels,
    reflex: {
      gazeFinger: number;
      gazeCamera: number;
      gazeShyAway: number;
      gazeInterest: number;
      headTilt: number;
      bodyLean: number;
      speedScale: number;
    },
  ): void {
    const anim = worldStore.anim;
    const d = this.brain.drives;
    const calmTrust = clamp(d.trust * 0.6 + d.attachment * 0.4, 0, 1);
    const camClose = clamp((6.0 - anim.cameraProximity) / 3.4, 0, 1);

    // Apply live attitude-modulated rig & expression refinements on top of MoE output
    const nextRig: NeuralRigChannels = { ...rig };
    const nextExpr: NeuralExpressionChannels = { ...expr };

    // Attitude 1: Shy / Bashful — brief 0.5s shy peeks toward camera then glancing down/away!
    if (this.attitudeStance === 'avoidant') {
      const peekCycle = this.shyPeekClockSec % 3.4;
      const isPeekingNow = peekCycle < 0.52;
      nextRig.gazeAvoidance = isPeekingNow
        ? clamp(nextRig.gazeAvoidance * 0.25, 0, 1)
        : clamp(Math.max(nextRig.gazeAvoidance, 0.55 + camClose * 0.35), 0, 1);
      nextRig.shoulderAngleAway = clamp(nextRig.shoulderAngleAway + 0.18 + camClose * 0.16, -0.55, 0.55);
      nextRig.handSpread = clamp(nextRig.handSpread - 0.08, -0.2, 0.26);
      nextExpr.blushIntensity = clamp(Math.max(nextExpr.blushIntensity, 0.48 + camClose * 0.38), 0, 1);
    }

    // Attitude 2: Warm & Attached (High Trust / Tender / Cozy) — eliminates zoom-in shyness!
    if (this.attitudeStance === 'warm_attached' || calmTrust > 0.66) {
      nextRig.gazeAvoidance = clamp(nextRig.gazeAvoidance * 0.15, 0, 1);
      if (camClose > 0.25) {
        nextRig.torsoLeanForward = clamp(nextRig.torsoLeanForward + camClose * 0.12, -0.24, 0.28);
        nextExpr.mouthCurve = clamp(Math.max(nextExpr.mouthCurve, 0.42), -1, 1);
      }
    }

    // Attitude 3: Sulky / Pouty — turns shoulder away & lowers brow
    if (this.attitudeStance === 'sulky') {
      nextRig.shoulderAngleAway = clamp(nextRig.shoulderAngleAway - 0.28, -0.55, 0.55);
      nextExpr.browTilt = clamp(Math.max(nextExpr.browTilt, 0.62), -1, 1);
      nextExpr.mouthCurve = clamp(Math.min(nextExpr.mouthCurve, -0.35), -1, 1);
    }

    // Attitude 4: Lonely / Wistful — softer slump & gentle droopy lids until comforted
    if (this.attitudeStance === 'seeking_closeness') {
      nextRig.torsoSlump = clamp(Math.max(nextRig.torsoSlump, 0.12), -0.12, 0.25);
      nextExpr.eyelidDroop = clamp(Math.max(nextExpr.eyelidDroop, 0.45), 0, 1);
      nextExpr.browTilt = clamp(Math.min(nextExpr.browTilt, -0.45), -1, 1);
    }

    // Store final blended rig & expression directly into mutable 60fps ref
    anim.neuralRig = nextRig;
    anim.neuralExpr = nextExpr;
    anim.dominantEmotion = this.dominantEmotion;
    anim.manualEmotionOverride = this.manualEmotionOverride;
    anim.attitudeStance = this.attitudeStance;
    anim.mischiefLevelNow = clamp(
      this.brain.affective4D.mischief * 0.65 + this.lastExpertWeights[3] * 0.55,
      0,
      1,
    );

    // Sync backwards-compatible reflex scalars
    anim.neuralGazeFinger = reflex.gazeFinger;
    anim.neuralGazeCamera = 1 - nextRig.gazeAvoidance;
    anim.neuralGazeShyAway = nextRig.gazeAvoidance;
    anim.neuralGazeInterest = reflex.gazeInterest;
    anim.neuralHeadTilt = nextRig.headTiltRollZ;
    anim.neuralBodyLean = nextRig.torsoLeanForward;
    anim.neuralSpeedScale = clamp(nextRig.walkStrideCadence, 0.65, 1.35);

    this.lastRig = nextRig;
    this.lastExpr = nextExpr;
  }

  /**
   * 30 Hz Continuous MoE Tick: OU noise -> circadian -> drives -> MoE forward -> 18-emotion resolution -> 3D rig.
   */
  private tickReflex(): void {
    const now = Date.now();
    if (
      (typeof document !== 'undefined' && document.hidden) ||
      worldStore.getState().activeDrawer === 'settings'
    ) {
      this.lastTickMs = now;
      return;
    }
    const dtSec = Math.min(0.15, (now - this.lastTickMs) / 1000);
    this.lastTickMs = now;
    this.shyPeekClockSec += dtSec;

    // Decay attitude timers
    if (this.sulkyTimerSec > 0) {
      this.sulkyTimerSec = Math.max(0, this.sulkyTimerSec - dtSec);
      if (this.sulkyTimerSec === 0) this.sulkyFloorTapRefusalReady = false;
    }
    if (this.startledTimerSec > 0) {
      this.startledTimerSec = Math.max(0, this.startledTimerSec - dtSec);
    }
    if (this.recentUndoCount > 0 && now - this.lastUndoAtMs > 55_000) {
      this.recentUndoCount = 0;
    }
    if (this.manualEmotionOverride && now >= this.manualEmotionExpiresAtMs) {
      this.manualEmotionOverride = null;
      this.manualEmotionExpiresAtMs = 0;
      worldStore.anim.manualEmotionOverride = null;
      this.emitUiSnapshot();
    }

    // 1. Update continuous 24-hour circadian clock
    const st = worldStore.getState();
    const elapsedSec = (now - this.startEpochMs) / 1000;
    const hour = computeCircadianHour(
      st.settings.clockMode,
      st.settings.manualHour,
      elapsedSec,
    );
    const visuals = sampleCircadianVisuals(hour);
    worldStore.anim.circadianHour = hour;
    worldStore.anim.ambientLightLevel = visuals.ambientLightLevel;

    // 2. Step 6-channel Ornstein-Uhlenbeck Smooth Stochastic Drift
    this.brain.stepOuNoise(dtSec);

    // 3. Decay touch signals & action cooldowns
    const touchDecay = Math.exp(-dtSec / 4.2);
    for (const k of Object.keys(this.touchSignals) as Array<keyof typeof this.touchSignals>) {
      this.touchSignals[k] *= touchDecay;
      if (this.touchSignals[k] < 0.01) this.touchSignals[k] = 0;
    }
    this.brain.decayCooldowns(dtSec);

    // 4. Evolve internal drives smoothly
    const d = this.brain.drives;
    const isLateNight = hour >= 22.0 || hour < 5.5;
    if (worldStore.anim.isNapping) {
      d.energy = clamp(d.energy + dtSec * 0.018, 0.05, 0.96);
      if (!isLateNight && d.energy > 0.72) {
        worldStore.anim.isNapping = false;
      }
    } else {
      const energyDrift = isLateNight ? -0.0085 : 0.0016;
      d.energy = clamp(d.energy + dtSec * energyDrift, 0.08, 0.96);
    }

    const quietSec = (now - this.lastUserInteractionMs) / 1000;
    d.loneliness = clamp(
      d.loneliness + dtSec * (quietSec > 24 ? 0.0045 : -0.006),
      0.04,
      0.95,
    );
    d.curiosity = clamp(
      d.curiosity + dtSec * (0.003 * Math.sin(now * 0.00023) + (st.props.length > 1 ? 0.001 : 0)),
      0.15,
      0.95,
    );
    d.patience = clamp(d.patience + dtSec * 0.009, 0.08, 0.96);
    d.overstimulation = clamp(d.overstimulation - dtSec * 0.025, 0.04, 0.96);

    // Implicit passive reward if user kept Mi's world choice for >18s
    if (
      this.lastActionSnapshot &&
      !this.lastActionSnapshot.checkedPositive &&
      now - this.lastActionSnapshot.at > 18_000
    ) {
      if (
        this.lastActionSnapshot.action === 'interact_lamp' ||
        this.lastActionSnapshot.action === 'shift_atmosphere' ||
        this.lastActionSnapshot.action === 'toggle_beret'
      ) {
        this.lastActionSnapshot.checkedPositive = true;
        this.applyLiveReward(
          0.32,
          this.lastActionSnapshot.action,
          `user liked Mi's ${ACTION_LABELS[this.lastActionSnapshot.action]}`,
        );
      }
    }

    if (this.bootstrapping) return;

    // 5. Run Continuous 6-Expert MoE Forward Pass (GRU recurrent update at ~2Hz, Rig/Expr at 30Hz!)
    this.encodeSensoryVector();
    const shouldStepGru = now - this.lastGruStepMs >= 480;
    if (shouldStepGru) this.lastGruStepMs = now;

    const t0 = performance.now();
    const out = this.brain.forward(this.sensoryBuf, shouldStepGru, true);
    // Run Tier A MiMotorMicroMoE (~235K Sparse Top-2, <0.25ms) for subtle micro-expression & posture polish
    const mb = this.motorMicroBuf;
    for (let i = 0; i < 32; i++) mb[i] = this.sensoryBuf[i];
    for (let i = 0; i < 16; i++) mb[32 + i] = this.sensoryBuf[37 + i] ?? 0;
    for (let i = 0; i < 10; i++) mb[48 + i] = this.sensoryBuf[62 + i] ?? 0;
    for (let i = 0; i < 6; i++) mb[58 + i] = this.sensoryBuf[OU_OFFSET + i] ?? 0;
    const micro = this.motorMicro.forward(mb);
    this.lastForwardMs = performance.now() - t0;
    this.lastProbs.set(out.actionProbs);
    this.lastExpertWeights.set(out.expertWeights);

    // 6. Step 4D Affective Core & Resolve 18 Emotions + Attitude Stance
    const ctx = this.buildEmotionSensoryContext();
    this.brain.affective4D = stepAffectiveCore4D(
      this.brain.affective4D,
      this.brain.drives,
      ctx,
      dtSec,
    );
    const resolved = resolveEmotionState(
      this.brain.affective4D,
      this.brain.drives,
      ctx,
      out.emotionLogits,
    );
    this.dominantEmotion = resolved.dominant;
    this.secondaryEmotion = resolved.secondary;
    this.attitudeStance = resolved.attitude;

    // Blend tiny bounded Tier-A micro-refinements gently into rig & expression channels
    const blendedRig: NeuralRigChannels = {
      ...out.rig,
      headTiltRollZ: clamp(out.rig.headTiltRollZ + micro.rigDelta17[2] * 0.035, -0.32, 0.32),
      eyeDartX: clamp(out.rig.eyeDartX + micro.rigDelta17[3] * 0.05, -0.85, 0.85),
      eyeDartY: clamp(out.rig.eyeDartY + micro.rigDelta17[4] * 0.04, -0.65, 0.65),
      handHeightOffset: clamp(out.rig.handHeightOffset + micro.rigDelta17[12] * 0.025, -0.16, 0.2),
      walkStrideCadence: clamp(out.rig.walkStrideCadence + micro.rigDelta17[10] * 0.04, 0.65, 1.45),
    };
    const blendedExpr: NeuralExpressionChannels = {
      ...out.expr,
      browTilt: clamp(out.expr.browTilt + micro.exprDelta7[2] * 0.05, -1, 1),
      mouthCurve: clamp(out.expr.mouthCurve + micro.exprDelta7[3] * 0.04, -1, 1),
      blinkRateScale: clamp(out.expr.blinkRateScale + micro.exprDelta7[6] * 0.06, 0.45, 1.85),
    };

    // Write 24 continuous MoE Rig & Expression channels directly to 3D animation ref
    this.writeRigToAnim(blendedRig, blendedExpr, out.reflex);

    const anim = worldStore.anim;

    // Immediate Attitude Reflexes on Close Camera Zoom (when not busy):
    // - Avoidant / Shy Mi subtly steps back!
    // - Warm / High Trust Mi waves softly & leans toward you instead of backing away!
    const calmTrust = clamp(d.trust * 0.6 + d.attachment * 0.4, 0, 1);
    if (
      st.settings.neuralAutonomyEnabled &&
      ctx.cameraClose > 0.55 &&
      !anim.isMoving &&
      !st.isThinking &&
      !this.isRunnerBusy?.()
    ) {
      if (this.attitudeStance === 'avoidant' && now - this.lastZoomBackAtMs > 12_000) {
        this.lastZoomBackAtMs = now;
        this.scheduleImmediateSalientDecision(320);
      } else if (
        (this.attitudeStance === 'warm_attached' || calmTrust > 0.68) &&
        now - this.lastWarmWaveAtMs > 16_000
      ) {
        this.lastWarmWaveAtMs = now;
        worldStore.triggerGesture('wave');
      }
    }

    // 7. Action Policy Tick (every 5.5–11.5s or immediately on salient touch/draw/attitude cue)
    if (
      st.settings.neuralAutonomyEnabled &&
      now >= this.nextActionAtMs &&
      !st.isThinking &&
      !this.isRunnerBusy?.()
    ) {
      const baseGap = worldStore.anim.isNapping ? 14_000 : 6_200 + Math.random() * 5_200;
      this.nextActionAtMs = now + baseGap;
      this.triggerNeuralAction(out.actionProbs);
    }
  }

  private triggerNeuralAction(probs: Float32Array): void {
    if (!this.executeBeat) return;
    const st = worldStore.getState();
    const anim = worldStore.anim;
    const d = this.brain.drives;
    const calmTrust = clamp(d.trust * 0.6 + d.attachment * 0.4, 0, 1);

    const mask = new Array<boolean>(ACTION_COUNT).fill(true);
    const hasBall = st.props.some((p) => p.kind === 'ball');
    const isFloorTapActive = this.touchSignals.floor_tap > 0.25 && this.lastFloorTapPos !== null;
    const isUserDrawing = anim.isUserDrawingNow && anim.lastUserDrawWorldPos !== null;

    mask[EMBODIED_ACTIONS.indexOf('follow_floor_tap')] = isFloorTapActive;
    mask[EMBODIED_ACTIONS.indexOf('watch_user_drawing')] = isUserDrawing;
    mask[EMBODIED_ACTIONS.indexOf('kick_ball')] = hasBall;
    mask[EMBODIED_ACTIONS.indexOf('spawn_favorite_toy')] =
      st.props.length < 5 && this.attitudeStance !== 'seeking_closeness';
    mask[EMBODIED_ACTIONS.indexOf('emote_pout')] =
      this.touchSignals.rapid_poke > 0.25 || this.attitudeStance === 'sulky' || d.patience < 0.38;
    // Tender / High Trust eliminates zoom-in shy retreat!
    mask[EMBODIED_ACTIONS.indexOf('step_back_shy')] =
      calmTrust < 0.65 && (anim.cameraProximity < 5.2 || this.attitudeStance === 'avoidant');
    // Spontaneous doodle sketching has a calm 45s cooldown and never overwrites an active 3x3 grid!
    const gridActive =
      worldStore.canvases.floor?.getLastStamp?.() === 'grid' ||
      worldStore.canvases.easel?.getLastStamp?.() === 'grid';
    mask[EMBODIED_ACTIONS.indexOf('draw_spontaneous_doodle')] =
      Boolean(this.spontaneousSketchBuilder) &&
      !isUserDrawing &&
      !gridActive &&
      Date.now() - this.lastSpontaneousSketchAtMs > 45_000;

    // Attitude-Shaping Policy Biases (so emotions deeply change what she chooses to do!)
    const boosts: Partial<Record<EmbodiedActionId, number>> = {};
    if (this.attitudeStance === 'avoidant') {
      if (anim.cameraProximity < 5.2) boosts.step_back_shy = 2.4;
      boosts.approach_camera = -1.6;
      boosts.peer_horizon_edge = 0.7;
    } else if (this.attitudeStance === 'seeking_closeness') {
      // Lonely / Wistful loses interest in noisy toys, drifts to user's side or sits slumped on bench / writes note
      boosts.sit_bench = 1.4;
      boosts.approach_camera = 1.3;
      boosts.leave_quiet_note = 1.25;
      boosts.kick_ball = -1.6;
      boosts.spawn_favorite_toy = -1.8;
      boosts.interact_tree = -1.0;
    } else if (this.attitudeStance === 'sulky') {
      boosts.emote_pout = 2.0;
      boosts.approach_camera = -1.5;
      boosts.step_back_shy = 0.8;
    } else if (this.attitudeStance === 'playful') {
      // Mischievous / Restless kicks ball, rings wind chimes, spawns toys, watches doodles!
      boosts.kick_ball = 1.4;
      boosts.interact_tree = 1.1;
      boosts.spawn_favorite_toy = 1.2;
      if (isUserDrawing) boosts.watch_user_drawing = 2.2;
    } else if (this.attitudeStance === 'warm_attached') {
      boosts.approach_camera = 1.5;
      boosts.emote_affection = 1.2;
      boosts.step_back_shy = -2.5;
    }

    const sharpSalient =
      isFloorTapActive ||
      isUserDrawing ||
      this.touchSignals.rapid_poke > 0.35 ||
      this.touchSignals.head_pat > 0.35 ||
      (this.attitudeStance === 'avoidant' && anim.cameraProximity < 4.8);
    const temperature = sharpSalient ? 0.34 : 0.88;

    const sampled = this.brain.sampleAction(probs, temperature, mask, boosts);
    this.brain.recordEligibilityTrace(
      sampled.index,
      probs,
      0,
      this.sensoryBuf,
    );
    this.lastActionId = sampled.action;
    this.lastActionSnapshot = {
      action: sampled.action,
      at: Date.now(),
      lanternBoosted: st.lanternBoosted,
      wearHat: st.settings.wearHat,
      weather: st.settings.weather,
    };

    const response = this.buildEmbodiedResponse(sampled.action);
    if (response) {
      void this.executeBeat(response);
    }
    this.emitUiSnapshot();
  }

  private buildEmbodiedResponse(action: EmbodiedActionId): CompanionResponse | null {
    const st = worldStore.getState();
    const anim = worldStore.anim;
    const emo = this.dominantEmotion;
    const att = this.attitudeStance;
    const mappedMood: CompanionMood = emotionToCompanionMood(emo);

    const RARE_QUIET_WHISPERS: readonly string[] = [
      '...still here.',
      '...warm light.',
      '...the ball didn\'t roll.',
      '...quiet bench.',
      '...paper feels cool.',
      '...wind chime.',
      '...just watching.',
    ];

    const maybeSpeak = (
      mood: CompanionMood,
      _chance = 0.3,
    ): CompanionResponse['steps'] => {
      // True Yumi Quietness: idle wandering, butterfly watching, and prop inspection
      // happen 100% SILENTLY. At most one rare 2–6 word lowercase whisper every 60–120s
      // (or when Active Inference Surprise genuinely spikes >= 48%).
      const now = Date.now();
      const sinceWhisperMs = now - this.lastAutonomousWhisperAtMs;
      const surprisePct = miActiveInference.getSnapshot().currentSurprisePct;
      const highSurprise = surprisePct >= 48 && sinceWhisperMs >= 30_000;
      const rareCooldownDue = sinceWhisperMs >= this.nextWhisperIntervalMs;

      if (!rareCooldownDue && !highSurprise) {
        return [];
      }

      this.lastAutonomousWhisperAtMs = now;
      this.nextWhisperIntervalMs = 60_000 + Math.floor(Math.random() * 60_000);

      const raw = pickAttitudeActionMurmur(action, emo, att, 1.0);
      const cleaned = (raw ?? '')
        .replace(/!+/g, '.')
        .toLowerCase()
        .trim();
      const wordCount = cleaned ? cleaned.split(/\s+/).length : 0;
      const line =
        cleaned && wordCount >= 1 && wordCount <= 6 && !cleaned.includes('!')
          ? cleaned
          : RARE_QUIET_WHISPERS[Math.floor(Math.random() * RARE_QUIET_WHISPERS.length)];
      return [{ type: 'speak', text: line, emotion: mood }];
    };

    if (action !== 'idle_rest_nap' && action !== 'sit_bench') {
      anim.isNapping = false;
    }

    switch (action) {
      case 'interact_lamp':
        return {
          mood: 'curious',
          steps: [{ type: 'interact_landmark', landmark: 'lamp' }, ...maybeSpeak('happy', 0.32)],
        };
      case 'interact_tree':
        return {
          mood: att === 'playful' ? 'smug' : 'curious',
          steps: [{ type: 'interact_landmark', landmark: 'tree' }, ...maybeSpeak('curious', 0.28)],
        };
      case 'interact_puddle':
        return {
          mood: 'happy',
          steps: [{ type: 'interact_landmark', landmark: 'puddle' }, ...maybeSpeak('happy', 0.28)],
        };
      case 'interact_sprout':
        return {
          mood: 'happy',
          steps: [{ type: 'interact_landmark', landmark: 'sprout' }, ...maybeSpeak('happy', 0.28)],
        };
      case 'interact_books':
        return {
          mood: 'focused',
          steps: [{ type: 'interact_landmark', landmark: 'books' }, ...maybeSpeak('focused', 0.24)],
        };
      case 'interact_sun':
        return {
          mood: 'curious',
          steps: [{ type: 'interact_landmark', landmark: 'sun' }, ...maybeSpeak('curious', 0.24)],
        };
      case 'interact_mailbox':
        return {
          mood: 'curious',
          steps: [{ type: 'interact_landmark', landmark: 'mailbox' }, ...maybeSpeak('curious', 0.26)],
        };
      case 'sit_bench':
        return {
          mood: att === 'seeking_closeness' ? 'sad' : this.brain.drives.energy < 0.38 ? 'sleepy' : 'neutral',
          steps: [
            { type: 'move_to', target: 'bench' },
            ...(att === 'seeking_closeness' ? [{ type: 'look_at' as const, target: 'user', ms: 1600 }] : []),
            ...maybeSpeak(att === 'seeking_closeness' ? 'sad' : 'sleepy', 0.34),
          ],
        };
      case 'walk_easel':
        return {
          mood: 'focused',
          steps: [
            { type: 'move_to', target: 'easel' },
            { type: 'look_at', target: 'easel', ms: 1200 },
          ],
        };
      case 'walk_floor':
        return {
          mood: 'curious',
          steps: [
            { type: 'move_to', target: 'floor' },
            { type: 'look_at', target: 'scan_floor', ms: 1100 },
          ],
        };
      case 'peer_horizon_edge': {
        const angle = Math.random() * Math.PI * 2;
        const r = 5.4;
        return {
          mood: att === 'seeking_closeness' ? 'sad' : 'curious',
          steps: [
            {
              type: 'move_to',
              target: 'point',
              x: Number((Math.cos(angle) * r).toFixed(2)),
              z: Number((Math.sin(angle) * r).toFixed(2)),
            },
            { type: 'look_at', target: 'sky', ms: 1200 },
            ...maybeSpeak(mappedMood, 0.28),
          ],
        };
      }
      case 'approach_camera':
        return {
          mood: att === 'seeking_closeness' ? 'sad' : 'happy',
          steps: [
            { type: 'move_to', target: 'point', x: att === 'seeking_closeness' ? 0.15 : 0.1, z: 2.35 },
            { type: 'look_at', target: 'user', ms: 1000 },
            {
              type: 'emote',
              emotion: att === 'seeking_closeness' ? 'sad' : 'happy',
              gesture: att === 'seeking_closeness' ? 'tilt' : 'wave',
            },
            ...maybeSpeak(att === 'seeking_closeness' ? 'sad' : 'happy', 0.42),
          ],
        };
      case 'step_back_shy':
        return {
          mood: 'surprised',
          steps: [
            { type: 'move_to', target: 'point', x: -0.55, z: -2.05 },
            { type: 'emote', emotion: 'curious', gesture: 'tilt' },
            ...maybeSpeak('surprised', 0.52),
          ],
        };
      case 'follow_floor_tap': {
        const dest = this.lastFloorTapPos ?? [0, 0.8];
        this.lastFloorTapPos = null;
        return {
          mood: mappedMood,
          steps: [
            { type: 'move_to', target: 'point', x: dest[0], z: dest[1] },
            { type: 'emote', emotion: mappedMood, gesture: 'tilt' },
            ...maybeSpeak(mappedMood, 0.36),
          ],
        };
      }
      case 'watch_user_drawing': {
        const dp = anim.lastUserDrawWorldPos ?? [0, 0.1, 2.2];
        anim.isWatchingDrawing = true;
        const standX = clamp(dp[0] + (dp[0] >= 0 ? -1.45 : 1.45), -4.8, 4.8);
        const standZ = clamp(dp[2] + (dp[2] > 0 ? -1.35 : 1.35), -4.5, 4.2);
        return {
          mood: 'focused',
          steps: [
            { type: 'move_to', target: 'point', x: standX, z: standZ },
            { type: 'emote', emotion: 'curious', gesture: 'tilt' },
            ...maybeSpeak('curious', 0.38),
          ],
        };
      }
      case 'spawn_favorite_toy': {
        const existingKinds = new Set(st.props.map((p) => p.kind));
        const pick =
          FAVORITE_TOY_POOL.find((k) => !existingKinds.has(k)) ??
          FAVORITE_TOY_POOL[Math.floor(Math.random() * FAVORITE_TOY_POOL.length)];
        return {
          mood: 'happy',
          steps: [{ type: 'spawn_prop', propKind: pick }, ...maybeSpeak('happy', 0.4)],
        };
      }
      case 'kick_ball': {
        const ball = st.props.find((p) => p.kind === 'ball');
        if (!ball) return null;
        return {
          mood: att === 'playful' ? 'smug' : 'happy',
          steps: [
            { type: 'interact_prop', propId: ball.id, interaction: 'kick' },
            ...maybeSpeak('happy', 0.36),
          ],
        };
      }
      case 'toggle_beret':
        // Respect Wear Hat = Off default: never auto-equip a hat without the user asking
        if (!st.settings.wearHat) return null;
        return {
          mood: 'smug',
          steps: [
            { type: 'change_appearance', wearHat: false },
            ...maybeSpeak('smug', 0.25),
          ],
        };
      case 'shift_atmosphere': {
        const nextWeather =
          st.settings.weather === 'breeze'
            ? 'petals'
            : st.settings.weather === 'petals'
              ? 'drizzle'
              : 'breeze';
        return {
          mood: 'curious',
          steps: [{ type: 'set_atmosphere', weather: nextWeather }],
        };
      }
      case 'leave_quiet_note': {
        const note = pickMailboxNote(att);
        return {
          mood: att === 'seeking_closeness' ? 'sad' : 'happy',
          steps: [
            { type: 'write_mailbox_note', note },
            ...maybeSpeak(att === 'seeking_closeness' ? 'sad' : 'happy', 0.45),
          ],
        };
      }
      case 'emote_affection':
        return {
          mood: 'happy',
          steps: [
            { type: 'emote', emotion: 'happy', gesture: 'tilt' },
            ...maybeSpeak('happy', 0.48),
          ],
        };
      case 'emote_pout':
        return {
          mood: 'annoyed',
          steps: [
            { type: 'emote', emotion: 'annoyed', gesture: 'shrug' },
            ...maybeSpeak('annoyed', 0.68),
          ],
        };
      case 'idle_rest_nap': {
        anim.isNapping = true;
        const nearLamp = anim.ambientLightLevel < 0.45;
        return {
          mood: 'sleepy',
          steps: [
            nearLamp ? { type: 'move_to', target: 'lamp' } : { type: 'move_to', target: 'bench' },
            { type: 'emote', emotion: 'sleepy', gesture: 'sit' },
            ...maybeSpeak('sleepy', 0.32),
          ],
        };
      }
      case 'draw_spontaneous_doodle': {
        this.lastSpontaneousSketchAtMs = Date.now();
        return this.spontaneousSketchBuilder ? this.spontaneousSketchBuilder() : null;
      }
      default:
        return {
          mood: mappedMood,
          steps: [{ type: 'emote', emotion: mappedMood, gesture: 'tilt' }],
        };
    }
  }

  /**
   * Somatic Bridge: passes Mi's exact 18-emotion state, 4D affective core,
   * active 6-Expert MoE blend, and behavioral attitude stance to Cloud Gemini
   * so her typed chat voice matches her 3D body language 100%.
   */
  public buildSomaticContextBlock(): string {
    const anim = worldStore.anim;
    const d = this.brain.drives;
    const a4 = this.brain.affective4D;
    const now = Date.now();

    const posture = anim.isNapping
      ? 'napping drowsily'
      : anim.isSitting
        ? 'sitting on the bench'
        : anim.isWatchingDrawing
          ? 'standing nearby watching you draw'
          : anim.isMoving
            ? 'walking'
            : 'standing';

    const recentEvents: string[] = [];
    for (const ev of this.recentTouchLog.slice(-4)) {
      const age = Math.round((now - ev.at) / 1000);
      if (age <= 90) recentEvents.push(`${ev.kind} ${age}s ago`);
    }
    if (anim.cameraProximity < 4.6 && anim.cameraStareDot > 0.72) {
      recentEvents.push('user_zoomed_in_closely');
    }
    if (anim.isUserDrawingNow) {
      recentEvents.push('user_is_drawing_now');
    }

    const expertBlend = EXPERT_META.map((e, i) => ({
      name: e.shortName,
      pct: Math.round((this.lastExpertWeights[i] ?? 0) * 100),
    }))
      .sort((a, b) => b.pct - a.pct)
      .slice(0, 3)
      .map((e) => `${e.name}=${e.pct}%`)
      .join(', ');

    const habits = this.brain.getLearnedHabitsSummary(worldStore.getState().settings.wearHat).slice(0, 2);
    const awayNote =
      this.brain.timeAwayOnReturnSec > 180
        ? `${Math.round(this.brain.timeAwayOnReturnSec / 60)} min away before returning`
        : 'recent session';

    const emoLabel = EMOTION_METADATA[this.dominantEmotion]?.label ?? this.dominantEmotion;

    const lines = [
      '[MI NEURAL BODY & LEARNED STATE]',
      `dominant_emotion: ${this.dominantEmotion} (${emoLabel}; secondary=${this.secondaryEmotion})`,
      `attitude_stance: ${this.attitudeStance}`,
      `affective_4d: valence=${a4.valence.toFixed(2)}, arousal=${a4.arousal.toFixed(2)}, socialOpenness=${a4.socialOpenness.toFixed(2)}, mischief=${a4.mischief.toFixed(2)}`,
      `active_moe_experts: ${expertBlend}`,
      `posture: ${posture} at (${anim.position[0].toFixed(1)}, ${anim.position[2].toFixed(1)})`,
      `last_neural_action: ${this.lastActionId ? ACTION_LABELS[this.lastActionId] : 'none yet'}`,
      `recent_sensory_events: ${recentEvents.length > 0 ? recentEvents.join(', ') : 'quiet company'}`,
      `drives: trust=${Math.round(d.trust * 100)}%, shyness=${Math.round(d.shyness * 100)}%, energy=${Math.round(d.energy * 100)}%, loneliness=${Math.round(d.loneliness * 100)}%, curiosity=${Math.round(d.curiosity * 100)}%, attachment=${Math.round(d.attachment * 100)}%, patience=${Math.round(d.patience * 100)}%`,
      `circadian_clock: ${formatClockHour(anim.circadianHour)} (${getCircadianPhase(anim.circadianHour)}, light=${Math.round(anim.ambientLightLevel * 100)}%)`,
      `absence_memory: ${awayNote}`,
      `learned_habits: ${habits.join('; ')}`,
    ];
    return lines.join('\n');
  }

  public exportMindSnapshot(): SerializedMiMind {
    return this.brain.serializeMind();
  }

  public async importMindSnapshot(raw: unknown): Promise<boolean> {
    const ok = this.brain.deserializeMind(raw);
    if (!ok) return false;
    this.weightRevision += 1;
    this.lastRewardNote = 'imported saved MoE neural mind';
    this.runImmediatePreviewForward();
    await saveMiMindToStorage(this.brain.serializeMind());
    this.emitUiSnapshot();
    return true;
  }

  public async resetMindToNewborn(): Promise<void> {
    this.bootstrapping = true;
    this.emitUiSnapshot();
    await clearMiMindStorage();
    this.brain.resetToNewborn();
    this.motorMicro.resetToNewborn();
    this.bootstrapping = false;
    this.weightRevision += 1;
    this.lastActionId = null;
    this.lastActionSnapshot = null;
    this.sulkyTimerSec = 0;
    this.sulkyFloorTapRefusalReady = false;
    this.startledTimerSec = 0;
    this.lastRewardNote = 'reset to 6-expert newborn instincts';
    this.runImmediatePreviewForward();
    await saveMiMindToStorage(this.brain.serializeMind());
    this.emitUiSnapshot();
  }
}

export const miBrainRuntime = new MiBrainRuntime();

export function useBrainSnapshot(): BrainUiSnapshot {
  const [snap, setSnap] = useState<BrainUiSnapshot>(() =>
    miBrainRuntime.getUiSnapshot(),
  );
  useEffect(() => {
    setSnap(miBrainRuntime.getUiSnapshot());
    return miBrainRuntime.subscribeUi(() => {
      setSnap(miBrainRuntime.getUiSnapshot());
    });
  }, []);
  return snap;
}
