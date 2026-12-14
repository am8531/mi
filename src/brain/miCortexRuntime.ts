/**
 * Mi Unified Hybrid Offline Cortex Runtime
 * ----------------------------------------
 * Coordinates Mi's Two-Tier ~3.55M Trainable Neural Architecture + ONNX Web Worker Senses:
 *  Tier A (60 FPS Motor & Expression, ~50K params):
 *    - Embodied 6-Expert MoE Brain (`miBrainRuntime`)
 *  Tier B1 (Dense Semantic "Ears" MoE, ~1.65M params):
 *    - `MiSemanticEarsMoE` + `MiEarsBrain` + ONNX `Xenova/bge-base-en-v1.5` (109M, 768-dim)
 *  Tier B2 (Sparse Top-2 Visual & 3D World-Cognitive MoE, ~1.85M params):
 *    - `MiWorldCognitiveMoE` (runs asynchronously at ~1.1 Hz, <3ms/tick)
 *    - `MiVisionBrain` + ONNX `Xenova/clip-vit-base-patch32` (151M, 512-dim dual vision+text)
 *    - `MiWorldModel` (real-time egocentric 3D world awareness + 15-event causal memory)
 *  Specialized Motor/Game Sub-Nets:
 *    - `MiSketchNet` (conditional GRU stroke generator + 25+ library + taught imitation)
 *    - `MiGameNet` (Tic-Tac-Toe Policy + Value network)
 *
 * ALL large Float32Array weights (~14 MB), embeddings, and taught drawing thumbnails persist
 * exclusively in IndexedDB (`mi_world_brain_db`), NEVER localStorage.
 */

import { useEffect, useState } from 'react';
import type {
  CanvasTarget,
  CompanionMood,
  CompanionResponse,
} from '../types';
import { worldStore } from '../store/worldStore';
import {
  clearCortexStorage,
  createDenseTierRecord,
  loadAllTaughtDrawings,
  loadCortexFromStorage,
  loadDenseBrainWeights,
  saveAllTaughtDrawings,
  saveCortexToStorage,
  saveDenseBrainWeights,
  saveDirtyDenseBrainTiers,
  type DenseBrainTierId,
  type DenseTierWeightRecord,
  type StoredTaughtDrawing,
} from './brainStorage';
import { miBrainRuntime } from './miBrainRuntime';
import {
  EPISODIC_GATE_DIM,
  EPISODIC_H_DIM,
  EPISODIC_IN_DIM,
  EPISODIC_OUT_DIM,
  EPISODIC_PREF_DIM,
  MiEpisodicMemoryNet,
  MiSemanticEarsMoE,
  MiWorldCognitiveMoE,
  MOTOR_MICRO_EXP_H,
  MOTOR_MICRO_EXPR_DIM,
  MOTOR_MICRO_H_DIM,
  MOTOR_MICRO_IN_DIM,
  MOTOR_MICRO_RIG_DIM,
  SEMANTIC_CONCEPT_DIM,
  SEMANTIC_CTX_DIM,
  SEMANTIC_EXP_H,
  SEMANTIC_H_DIM,
  SEMANTIC_IN_DIM,
  SEMANTIC_INTENT_DIM,
  SEMANTIC_MEMKEY_DIM,
  SEMANTIC_TONE_DIM,
  SEMANTIC_VALENCE_DIM,
  WORLD_COG_ACT_DIM,
  WORLD_COG_ATTN_DIM,
  WORLD_COG_EMO_DIM,
  WORLD_COG_EXP_H,
  WORLD_COG_H_DIM,
  WORLD_COG_IN_DIM,
  WORLD_DRIVES_DIM,
} from './miDenseBrain';
import {
  EARS_HIDDEN_DIM,
  EARS_INTENT_COUNT,
  EARS_INTENTS,
  MiEarsBrain,
  type EarsIntentId,
  type LearnedSlangPrototype,
  type SerializedEarsBrain,
} from './miEarsBrain';
import {
  checkTicTacToeWinner,
  GAME_H1_DIM,
  GAME_H2_DIM,
  GAME_IN_DIM,
  GAME_OUT_POLICY,
  MiGameNet,
  readTicTacToeBoardFromCanvas,
  type CellMark,
  type GameStats,
  type GameTraceStep,
  type SerializedGameNet,
} from './miGameNet';
import {
  NEURAL_LAYERS,
  type LayerStats,
  type NeuralLayerDescriptor,
  type SerializedMiMind,
} from './miNeuralBrain';
import {
  MiSketchNet,
  SKETCH_CAT_DIM,
  SKETCH_H_DIM,
  SKETCH_OUT_DIM,
  type SerializedSketchNet,
} from './miSketchNet';
import {
  buildFusedVisualFeature,
  BUILTIN_DOODLE_CONCEPTS,
  CLIP_OPEN_VOCAB_CONCEPTS,
  extractCanvasVisualFeatures,
  MiVisionBrain,
  VISION_FUSED_DIM,
  VISION_HIDDEN_DIM,
  VISION_MAX_CONCEPTS,
  type SerializedVisionBrain,
  type TaughtDoodlePrototype,
} from './miVisionBrain';
import { miWorldModel } from './miWorldModel';
import {
  computeFallbackTextEmbedding,
  EARS_EMBED_DIM,
  EYES_EMBED_DIM,
  onnxSenses,
  type OnnxSensesSnapshot,
} from './onnxSenses';
import { miNativeLlm } from './miNativeLlm';
import { emotionToCompanionMood } from './miEmotions';
import {
  miFirstPersonVision,
  type ClipInterpretationItem,
  type PrimaryAttentionFocus,
} from './miFirstPersonVision';
import { miMindStream } from './miMindStream';
import { miActiveInference, canonicalizeSurpriseTarget } from './miActiveInference';
import { matchCrossModalMemories, sleepMs } from './unifiedSensesUtils';

export type UnifiedLayerGroup =
  | NeuralLayerDescriptor['group']
  | 'Motor Micro MoE'
  | 'Semantic Ears MoE'
  | 'World-Cognitive MoE'
  | 'Episodic Memory Net'
  | 'Neural Ears'
  | 'Neural Eyes'
  | 'Sketch Hand RNN'
  | 'Game Policy Net';

export interface UnifiedLayerDescriptor {
  id: string;
  label: string;
  group: UnifiedLayerGroup;
  brain:
    | 'moe'
    | 'motor_micro'
    | 'dense_ears'
    | 'world_cog'
    | 'episodic'
    | 'ears'
    | 'vision'
    | 'sketch'
    | 'game';
  rows: number;
  cols: number;
}

const EXTRA_CORTEX_LAYERS: UnifiedLayerDescriptor[] = [
  {
    id: 'motor_micro_win',
    label: `Tier A Micro-Motor Projection (${MOTOR_MICRO_IN_DIM} → ${MOTOR_MICRO_H_DIM})`,
    group: 'Motor Micro MoE',
    brain: 'motor_micro',
    rows: MOTOR_MICRO_H_DIM,
    cols: MOTOR_MICRO_IN_DIM,
  },
  {
    id: 'motor_micro_exp0_w1',
    label: `Tier A Motor Expert 0 Up (${MOTOR_MICRO_H_DIM} → ${MOTOR_MICRO_EXP_H})`,
    group: 'Motor Micro MoE',
    brain: 'motor_micro',
    rows: MOTOR_MICRO_EXP_H,
    cols: MOTOR_MICRO_H_DIM,
  },
  {
    id: 'motor_micro_rig',
    label: `Tier A Rig Micro-Refinement (${MOTOR_MICRO_H_DIM} → ${MOTOR_MICRO_RIG_DIM})`,
    group: 'Motor Micro MoE',
    brain: 'motor_micro',
    rows: MOTOR_MICRO_RIG_DIM,
    cols: MOTOR_MICRO_H_DIM,
  },
  {
    id: 'motor_micro_expr',
    label: `Tier A Expr Micro-Refinement (${MOTOR_MICRO_H_DIM} → ${MOTOR_MICRO_EXPR_DIM})`,
    group: 'Motor Micro MoE',
    brain: 'motor_micro',
    rows: MOTOR_MICRO_EXPR_DIM,
    cols: MOTOR_MICRO_H_DIM,
  },
  {
    id: 'dense_ears_win',
    label: `Tier B1 Semantic Projection W_in (${SEMANTIC_IN_DIM} → ${SEMANTIC_H_DIM})`,
    group: 'Semantic Ears MoE',
    brain: 'dense_ears',
    rows: SEMANTIC_H_DIM,
    cols: SEMANTIC_IN_DIM,
  },
  {
    id: 'dense_ears_exp0_w1',
    label: `Tier B1 Semantic Expert 0 Up (${SEMANTIC_H_DIM} → ${SEMANTIC_EXP_H})`,
    group: 'Semantic Ears MoE',
    brain: 'dense_ears',
    rows: SEMANTIC_EXP_H,
    cols: SEMANTIC_H_DIM,
  },
  {
    id: 'dense_ears_exp0_w2',
    label: `Tier B1 Semantic Expert 0 Down (${SEMANTIC_EXP_H} → ${SEMANTIC_H_DIM})`,
    group: 'Semantic Ears MoE',
    brain: 'dense_ears',
    rows: SEMANTIC_H_DIM,
    cols: SEMANTIC_EXP_H,
  },
  {
    id: 'dense_ears_intent',
    label: `Tier B1 Intent Head (${SEMANTIC_H_DIM} → ${SEMANTIC_INTENT_DIM})`,
    group: 'Semantic Ears MoE',
    brain: 'dense_ears',
    rows: SEMANTIC_INTENT_DIM,
    cols: SEMANTIC_H_DIM,
  },
  {
    id: 'dense_ears_tone',
    label: `Tier B1 Tone Head (${SEMANTIC_H_DIM} → ${SEMANTIC_TONE_DIM})`,
    group: 'Semantic Ears MoE',
    brain: 'dense_ears',
    rows: SEMANTIC_TONE_DIM,
    cols: SEMANTIC_H_DIM,
  },
  {
    id: 'dense_ears_concept',
    label: `Tier B1 Concept Binding (${SEMANTIC_H_DIM} → ${SEMANTIC_CONCEPT_DIM})`,
    group: 'Semantic Ears MoE',
    brain: 'dense_ears',
    rows: SEMANTIC_CONCEPT_DIM,
    cols: SEMANTIC_H_DIM,
  },
  {
    id: 'dense_ears_valence',
    label: `Tier B1 Valence/Affect (${SEMANTIC_H_DIM} → ${SEMANTIC_VALENCE_DIM})`,
    group: 'Semantic Ears MoE',
    brain: 'dense_ears',
    rows: SEMANTIC_VALENCE_DIM,
    cols: SEMANTIC_H_DIM,
  },
  {
    id: 'dense_ears_memkey',
    label: `Tier B1 Memory-Key Head (${SEMANTIC_H_DIM} → ${SEMANTIC_MEMKEY_DIM})`,
    group: 'Semantic Ears MoE',
    brain: 'dense_ears',
    rows: SEMANTIC_MEMKEY_DIM,
    cols: SEMANTIC_H_DIM,
  },
  {
    id: 'world_cog_win',
    label: `Tier B2 World-Cog Projection W_in (${WORLD_COG_IN_DIM} → ${WORLD_COG_H_DIM})`,
    group: 'World-Cognitive MoE',
    brain: 'world_cog',
    rows: WORLD_COG_H_DIM,
    cols: WORLD_COG_IN_DIM,
  },
  {
    id: 'world_cog_exp0_w1',
    label: `Tier B2 World Expert 0 Up (${WORLD_COG_H_DIM} → ${WORLD_COG_EXP_H})`,
    group: 'World-Cognitive MoE',
    brain: 'world_cog',
    rows: WORLD_COG_EXP_H,
    cols: WORLD_COG_H_DIM,
  },
  {
    id: 'world_cog_exp0_w2',
    label: `Tier B2 World Expert 0 Down (${WORLD_COG_EXP_H} → ${WORLD_COG_H_DIM})`,
    group: 'World-Cognitive MoE',
    brain: 'world_cog',
    rows: WORLD_COG_H_DIM,
    cols: WORLD_COG_EXP_H,
  },
  {
    id: 'world_cog_attn',
    label: `Tier B2 Object Curiosity Head (${WORLD_COG_H_DIM} → ${WORLD_COG_ATTN_DIM})`,
    group: 'World-Cognitive MoE',
    brain: 'world_cog',
    rows: WORLD_COG_ATTN_DIM,
    cols: WORLD_COG_H_DIM,
  },
  {
    id: 'world_cog_emo',
    label: `Tier B2 Emotion Shift Head (${WORLD_COG_H_DIM} → ${WORLD_COG_EMO_DIM})`,
    group: 'World-Cognitive MoE',
    brain: 'world_cog',
    rows: WORLD_COG_EMO_DIM,
    cols: WORLD_COG_H_DIM,
  },
  {
    id: 'world_cog_act',
    label: `Tier B2 World Action Policy (${WORLD_COG_H_DIM} → ${WORLD_COG_ACT_DIM})`,
    group: 'World-Cognitive MoE',
    brain: 'world_cog',
    rows: WORLD_COG_ACT_DIM,
    cols: WORLD_COG_H_DIM,
  },
  {
    id: 'episodic_w1',
    label: `Tier B3 Episodic Associative W1 (${EPISODIC_IN_DIM} → ${EPISODIC_H_DIM})`,
    group: 'Episodic Memory Net',
    brain: 'episodic',
    rows: EPISODIC_H_DIM,
    cols: EPISODIC_IN_DIM,
  },
  {
    id: 'episodic_w2',
    label: `Tier B3 Episodic Associative W2 (${EPISODIC_H_DIM} → ${EPISODIC_OUT_DIM})`,
    group: 'Episodic Memory Net',
    brain: 'episodic',
    rows: EPISODIC_OUT_DIM,
    cols: EPISODIC_H_DIM,
  },
  {
    id: 'episodic_pref',
    label: `Tier B3 Social/Topic Affinity (${EPISODIC_OUT_DIM} → ${EPISODIC_PREF_DIM})`,
    group: 'Episodic Memory Net',
    brain: 'episodic',
    rows: EPISODIC_PREF_DIM,
    cols: EPISODIC_OUT_DIM,
  },
  {
    id: 'episodic_gate',
    label: `Tier B3 Episodic Recall Gate (${EPISODIC_OUT_DIM} → ${EPISODIC_GATE_DIM})`,
    group: 'Episodic Memory Net',
    brain: 'episodic',
    rows: EPISODIC_GATE_DIM,
    cols: EPISODIC_OUT_DIM,
  },
  {
    id: 'ears_w1',
    label: `Ears Intent Adapter W1 (${EARS_EMBED_DIM} → ${EARS_HIDDEN_DIM})`,
    group: 'Neural Ears',
    brain: 'ears',
    rows: EARS_HIDDEN_DIM,
    cols: EARS_EMBED_DIM,
  },
  {
    id: 'ears_w2',
    label: `Ears Intent Head W2 (${EARS_HIDDEN_DIM} → ${EARS_INTENT_COUNT})`,
    group: 'Neural Ears',
    brain: 'ears',
    rows: EARS_INTENT_COUNT,
    cols: EARS_HIDDEN_DIM,
  },
  {
    id: 'vision_w1',
    label: `Vision Cortex W1 (${VISION_FUSED_DIM} → ${VISION_HIDDEN_DIM})`,
    group: 'Neural Eyes',
    brain: 'vision',
    rows: VISION_HIDDEN_DIM,
    cols: VISION_FUSED_DIM,
  },
  {
    id: 'vision_w2',
    label: `Vision Concept Head W2 (${VISION_HIDDEN_DIM} → ${VISION_MAX_CONCEPTS})`,
    group: 'Neural Eyes',
    brain: 'vision',
    rows: VISION_MAX_CONCEPTS,
    cols: VISION_HIDDEN_DIM,
  },
  {
    id: 'sketch_gru_z',
    label: 'Sketch Hand GRU Gate Z (96 → 64)',
    group: 'Sketch Hand RNN',
    brain: 'sketch',
    rows: SKETCH_H_DIM,
    cols: SKETCH_CAT_DIM,
  },
  {
    id: 'sketch_gru_r',
    label: 'Sketch Hand GRU Gate R (96 → 64)',
    group: 'Sketch Hand RNN',
    brain: 'sketch',
    rows: SKETCH_H_DIM,
    cols: SKETCH_CAT_DIM,
  },
  {
    id: 'sketch_gru_h',
    label: 'Sketch Hand GRU Candidate H (96 → 64)',
    group: 'Sketch Hand RNN',
    brain: 'sketch',
    rows: SKETCH_H_DIM,
    cols: SKETCH_CAT_DIM,
  },
  {
    id: 'sketch_mid',
    label: 'Sketch Hand Motor Trunk (64 → 64)',
    group: 'Sketch Hand RNN',
    brain: 'sketch',
    rows: SKETCH_H_DIM,
    cols: SKETCH_H_DIM,
  },
  {
    id: 'sketch_out',
    label: 'Sketch Hand Stroke Head (64 → 4)',
    group: 'Sketch Hand RNN',
    brain: 'sketch',
    rows: SKETCH_OUT_DIM,
    cols: SKETCH_H_DIM,
  },
  {
    id: 'game_w1',
    label: 'Game Brain Hidden W1 (30 → 112)',
    group: 'Game Policy Net',
    brain: 'game',
    rows: GAME_H1_DIM,
    cols: GAME_IN_DIM,
  },
  {
    id: 'game_w2',
    label: 'Game Brain Hidden W2 (112 → 112)',
    group: 'Game Policy Net',
    brain: 'game',
    rows: GAME_H2_DIM,
    cols: GAME_H1_DIM,
  },
  {
    id: 'game_policy',
    label: 'Game Policy Head (112 → 9 cells)',
    group: 'Game Policy Net',
    brain: 'game',
    rows: GAME_OUT_POLICY,
    cols: GAME_H2_DIM,
  },
  {
    id: 'game_value',
    label: 'Game Value Head (112 → 1)',
    group: 'Game Policy Net',
    brain: 'game',
    rows: 1,
    cols: GAME_H2_DIM,
  },
];

export const UNIFIED_NEURAL_LAYERS: ReadonlyArray<UnifiedLayerDescriptor> = [
  ...NEURAL_LAYERS.map((l) => ({
    id: l.id,
    label: l.label,
    group: l.group as UnifiedLayerGroup,
    brain: 'moe' as const,
    rows: l.rows,
    cols: l.cols,
  })),
  ...EXTRA_CORTEX_LAYERS,
];

export const UNIFIED_LAYER_MAP: Record<string, UnifiedLayerDescriptor> = Object.fromEntries(
  UNIFIED_NEURAL_LAYERS.map((l) => [l.id, l]),
);

export const UNIFIED_LAYER_GROUPS: UnifiedLayerGroup[] = [
  'Gate',
  'Experts',
  'Memory',
  'Heads',
  'Direct Synapses',
  'Motor Micro MoE',
  'Semantic Ears MoE',
  'World-Cognitive MoE',
  'Episodic Memory Net',
  'Neural Ears',
  'Neural Eyes',
  'Sketch Hand RNN',
  'Game Policy Net',
];

export interface SerializedCortexBundle {
  version: 1;
  ears: SerializedEarsBrain;
  vision: SerializedVisionBrain;
  sketch: SerializedSketchNet;
  game: SerializedGameNet;
}

export interface SerializedFullMindExport {
  version: 2;
  moe: SerializedMiMind;
  cortex: SerializedCortexBundle;
  exportedAt: number;
}

export interface CortexUiSnapshot {
  onnx: OnnxSensesSnapshot;
  motorParamCount: number;
  motorMicroActiveExperts: [number, number];
  motorMicroForwardMs: number;
  semanticEarsParamCount: number;
  semanticEarsSteps: number;
  semanticEarsLoss: number;
  semanticEarsActiveExperts: [number, number];
  semanticEarsGateProbs: number[];
  semanticEarsLastMs: number;
  worldCognitiveParamCount: number;
  worldCognitiveSteps: number;
  worldCognitiveLoss: number;
  worldCognitiveActiveExperts: [number, number];
  worldCognitiveGateProbs: number[];
  worldCognitiveLastMs: number;
  episodicMemoryParamCount: number;
  episodicSteps: number;
  episodicLoss: number;
  episodicAffinity: number;
  episodicLikedTopics: Array<{ topic: string; affinity: number }>;
  fourTierCoreParams: number;
  earsParamCount: number;
  earsAnchorsBackend: 'onnx' | 'fallback';
  earsLearnedSlangCount: number;
  earsLearnedSlang: LearnedSlangPrototype[];
  earsLearningUpdates: number;
  visionParamCount: number;
  visionConceptCount: number;
  visionTaughtDoodles: TaughtDoodlePrototype[];
  visionLastGuess: string | null;
  sketchParamCount: number;
  sketchConcepts: string[];
  sketchLastConcept: string | null;
  gameParamCount: number;
  gameStats: GameStats;
  gamePolicyHeatmap: number[];
  frozenCortexLayers: string[];
  cortexRevision: number;
  worldMemoriesCount: number;
  lastSceneGlanceAt: number | null;
  totalHybridParams: number;
}

type RunnerExecutor = (response: CompanionResponse) => Promise<void>;
type BusyChecker = () => boolean;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

class MiCortexRuntime {
  public readonly semanticEars = new MiSemanticEarsMoE();
  public readonly worldCognitive = new MiWorldCognitiveMoE();
  public readonly episodicMemory = new MiEpisodicMemoryNet();
  public readonly ears = new MiEarsBrain();
  public readonly vision = new MiVisionBrain();
  public readonly sketch = new MiSketchNet();
  public readonly game = new MiGameNet();

  private started = false;
  private listeners = new Set<() => void>();
  private cortexRevision = 0;
  private saveTimer: number | null = null;
  private denseSaveTimer: number | null = null;
  private dirtyDenseTiers = new Set<DenseBrainTierId>();
  private lastDenseFlushAt = 0;
  private static readonly DENSE_SAVE_INTERVAL_MS = 60_000;
  private worldCogTimer: number | null = null;
  private spatialSemanticTimer: number | null = null;
  private spatialPulseBusy = false;
  private lastPeriodicSpatialPulseAt = 0;
  private reembedEyesBusy = false;
  private reembedEyesSeq = 0;
  private lastEventSpatialPulseAt = 0;
  private lastClipSceneVec = new Float32Array(EYES_EMBED_DIM);
  private lastSceneGlanceAt: number | null = null;
  private lastEmittedEmotion = '';
  private lastFocusedObjectId = '';
  private lastDeepReflectionAt = 0;
  private deepReflectionBusy = false;

  private doodleWatchTimers: Record<CanvasTarget, number | null> = {
    floor: null,
    easel: null,
  };
  private visionLastGuess: string | null = null;
  private sketchLastConcept: string | null = null;

  // Active Tic-Tac-Toe session tracking per canvas
  private tttMiOCells: Record<CanvasTarget, Set<number>> = {
    floor: new Set<number>(),
    easel: new Set<number>(),
  };
  private tttTrace: Record<CanvasTarget, GameTraceStep[]> = {
    floor: [],
    easel: [],
  };
  private tttGameOver: Record<CanvasTarget, boolean> = {
    floor: false,
    easel: false,
  };
  private tttCheatedRecently = false;

  private executeBeat: RunnerExecutor | null = null;
  private isRunnerBusy: BusyChecker | null = null;

  public bindRunner(exec: RunnerExecutor, isBusy: BusyChecker): void {
    this.executeBeat = exec;
    this.isRunnerBusy = isBusy;
  }

  public async start(): Promise<void> {
    if (this.started) return;
    this.started = true;

    // Wire spontaneous sketching + Tier B3 social experience hook directly into the Embodied MoE Brain
    miBrainRuntime.bindSpontaneousSketchBuilder(() =>
      this.buildSpontaneousDoodleResponse(),
    );
    miBrainRuntime.bindSocialExperienceHook((topic, affinity, salience) => {
      this.recordSocialExperience(topic, affinity, salience);
    });

    // Wire live world events into Mi's 15-event causal World Model + grounded Thoughts stream
    worldStore.onWorldEvent = (description, category) => {
      miWorldModel.recordEvent(description, category);
      const tag =
        category === 'drawing'
          ? 'SEE'
          : category === 'teaching'
            ? 'MEM'
            : category === 'social'
              ? 'FEEL'
              : 'DECIDE';
      miMindStream.pushThought(tag, description, category, true);
      const now = Date.now();
      if (now - this.lastEventSpatialPulseAt >= 800) {
        this.lastEventSpatialPulseAt = now;
        void this.triggerSpatialSemanticPulse(`event:${category}`);
      }
    };

    // Subscribe to ONNX & WorldModel status changes
    onnxSenses.subscribe(() => {
      this.emit();
    });
    miWorldModel.subscribe(() => {
      this.emit();
    });

    // When ONNX Semantic Ears loads OR switches tiers, re-embed anchors + 3D world objects & stale taught memories
    const syncEarsEmbeddings = () => {
      void this.ears
        .refreshAnchorsWithEncoder(async (t) => (await onnxSenses.embedText(t)).vector)
        .then(() => miWorldModel.refreshEmbeddingsWithOnnx())
        .then(() => {
          this.bumpRevision(true);
        });
    };
    onnxSenses.onEarsReady(syncEarsEmbeddings);
    onnxSenses.onEarsChanged(() => {
      if (onnxSenses.isEarsReady()) {
        syncEarsEmbeddings();
      } else {
        void miWorldModel.refreshEmbeddingsWithOnnx();
        this.emit();
      }
    });

    // When ONNX Visual Eyes (CLIP) loads OR switches tiers, re-encode stale taught drawing thumbnails
    const syncEyesEmbeddings = () => {
      void this.reembedTaughtDrawingsForActiveEyes();
    };
    onnxSenses.onEyesReady(syncEyesEmbeddings);
    onnxSenses.onEyesChanged(() => {
      if (onnxSenses.isEyesReady()) {
        syncEyesEmbeddings();
      } else {
        this.emit();
      }
    });

    // Restore persisted Cortex weights, ~9.2M+ Dense binary weights, taught drawings, world memories, and Active Inference expectations from IndexedDB
    await Promise.all([miWorldModel.hydrate(), miActiveInference.hydrate()]);

    const [savedCortex, savedDense, savedDrawings] = await Promise.all([
      loadCortexFromStorage<SerializedCortexBundle>(),
      loadDenseBrainWeights(),
      loadAllTaughtDrawings(),
    ]);

    if (savedCortex) {
      this.importCortexBundle(savedCortex, false);
    }

    if (savedDense) {
      if (savedDense.motorMicro) {
        miBrainRuntime.motorMicro.importBinaryWeights(
          savedDense.motorMicro,
          savedDense.motorMicroMeta,
        );
      }
      if (savedDense.semanticEars) {
        this.semanticEars.importBinaryWeights(savedDense.semanticEars, savedDense.semanticEarsMeta);
      }
      if (savedDense.worldCognitive) {
        this.worldCognitive.importBinaryWeights(
          savedDense.worldCognitive,
          savedDense.worldCognitiveMeta,
        );
      }
      if (savedDense.episodicMemory) {
        this.episodicMemory.importBinaryWeights(
          savedDense.episodicMemory,
          savedDense.episodicMemoryMeta,
        );
      }
    }

    if (savedDrawings.length > 0) {
      this.hydrateTaughtDrawingsFromIdb(savedDrawings);
    }

    // Wire WorldStore Save/Load full export/import hooks
    worldStore.onExportMindData = () => this.exportFullMind();
    worldStore.onImportMindData = (raw) => {
      void this.importFullMind(raw);
    };

    // Start Tier B2 Async World-Cognitive MoE loop (~2 Hz = 520ms, strictly outside Three.js useFrame -> 60 FPS locked!)
    if (typeof window !== 'undefined') {
      this.worldCogTimer = window.setInterval(() => {
        this.tickWorldCognitiveAsync();
      }, 520);
      // Continuous 3s spatial-semantic stream so Ears (BGE) & Tier B1 stay genuinely active!
      this.spatialSemanticTimer = window.setInterval(() => {
        void this.triggerSpatialSemanticPulse('periodic');
      }, 3000);

      // Flush any dirty per-tier neural weights & Active Inference expectations immediately on tab hide or mobile swipe-close
      const flushOnLifecycle = () => {
        if (this.dirtyDenseTiers.size > 0) {
          void this.flushDirtyDenseTiers();
        }
        void miActiveInference.flushToIndexedDb();
      };
      if (typeof document !== 'undefined') {
        document.addEventListener('visibilitychange', () => {
          if (document.hidden) flushOnLifecycle();
        });
      }
      window.addEventListener('pagehide', flushOnLifecycle);
    }

    // Never block app startup: only warm cached ONNX models lazily in Web Worker
    onnxSenses.warmUpCachedInBackground();
    void this.triggerSpatialSemanticPulse('startup');
    this.emit();
  }

  private hydrateTaughtDrawingsFromIdb(items: StoredTaughtDrawing[]): void {
    for (const item of items) {
      const existing = this.vision.taughtPrototypes.find(
        (p) => p.id === item.id || p.label === item.label,
      );
      const fusedArr =
        item.fusedFeature instanceof Float32Array
          ? Array.from(item.fusedFeature)
          : Array.isArray(item.fusedFeature)
            ? item.fusedFeature
            : [];
      const rawClip = item.clipEmbedding ?? item.clipEmbedding512;
      const clipArr =
        rawClip instanceof Float32Array
          ? Array.from(rawClip)
          : Array.isArray(rawClip)
            ? rawClip
            : undefined;
      if (!existing && fusedArr.length >= 72) {
        this.vision.taughtPrototypes.push({
          id: item.id,
          label: item.label,
          fusedFeature: fusedArr,
          clipEmbedding: clipArr,
          clipEmbedding512: clipArr,
          encoderId: item.encoderId,
          strokes: item.strokes,
          thumbnailDataUrl: item.thumbnailDataUrl,
          sampleCount: item.sampleCount || 1,
          createdAt: item.createdAt,
        });
        if (
          !this.vision.conceptLabels.includes(item.label) &&
          this.vision.conceptLabels.length < VISION_MAX_CONCEPTS
        ) {
          this.vision.conceptLabels.push(item.label);
        }
      }
      if (
        item.strokes &&
        item.strokes.length > 0 &&
        !this.sketch.learnedConcepts.some((c) => c.label === item.label)
      ) {
        this.sketch.learnUserConcept(item.label, item.strokes);
      }
    }
    if (this.vision.taughtPrototypes.length > 0) {
      this.vision.retrainFromPrototypes();
    }
  }

  private persistTaughtDrawingsToIdb(): void {
    const records: StoredTaughtDrawing[] = this.vision.taughtPrototypes.map((p) => {
      const rawClip = p.clipEmbedding ?? p.clipEmbedding512;
      const clipTyped = rawClip ? Float32Array.from(rawClip) : null;
      return {
        id: p.id,
        label: p.label,
        clipEmbedding: clipTyped,
        clipEmbedding512: clipTyped,
        encoderId: p.encoderId,
        fusedFeature: Float32Array.from(p.fusedFeature),
        strokes: p.strokes,
        thumbnailDataUrl: p.thumbnailDataUrl,
        sampleCount: p.sampleCount ?? 1,
        createdAt: p.createdAt,
        updatedAt: Date.now(),
      };
    });
    void saveAllTaughtDrawings(records);
  }

  private async decodeThumbnailToRgba224(dataUrl: string): Promise<Uint8ClampedArray | null> {
    if (typeof document === 'undefined' || typeof Image === 'undefined') return null;
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        try {
          const canvas = document.createElement('canvas');
          canvas.width = 224;
          canvas.height = 224;
          const ctx = canvas.getContext('2d');
          if (!ctx) {
            resolve(null);
            return;
          }
          ctx.fillStyle = '#faf7f0';
          ctx.fillRect(0, 0, 224, 224);
          ctx.drawImage(img, 0, 0, 224, 224);
          resolve(ctx.getImageData(0, 0, 224, 224).data);
        } catch {
          resolve(null);
        }
      };
      img.onerror = () => resolve(null);
      img.src = dataUrl;
    });
  }

  /**
   * Automatically re-encodes saved taught drawing thumbnails whenever the active Visual Eyes
   * CLIP encoder (`Xenova/clip-vit-base-patch16`, `patch32`, `large-patch14`) loads or switches
   * so one-shot visual cosine recall never degrades after switching Eyes tiers.
   */
  public async reembedTaughtDrawingsForActiveEyes(yieldMs = 400): Promise<number> {
    if (!onnxSenses.isEyesReady() || this.reembedEyesBusy) return 0;
    const activeModelId = onnxSenses.getActiveEyesEncoderId();
    if (!activeModelId || activeModelId === 'fallback') return 0;

    const stale = this.vision.taughtPrototypes.filter(
      (p) => p.thumbnailDataUrl && p.encoderId !== activeModelId,
    );
    if (stale.length === 0) return 0;

    this.reembedEyesBusy = true;
    const mySeq = ++this.reembedEyesSeq;
    let reencodedCount = 0;
    try {
      const emptyGrid = new Float32Array(400);
      const emptyGeom = new Float32Array(8);
      for (let i = 0; i < stale.length; i++) {
        const proto = stale[i];
        if (
          mySeq !== this.reembedEyesSeq ||
          !onnxSenses.isEyesReady() ||
          onnxSenses.getActiveEyesEncoderId() !== activeModelId
        ) {
          break;
        }
        if (!proto.thumbnailDataUrl) continue;
        const rgba224 = await this.decodeThumbnailToRgba224(proto.thumbnailDataUrl);
        if (!rgba224) continue;
        const imgRes = await onnxSenses.embedImage(rgba224, emptyGrid, emptyGeom);
        if (imgRes.backend !== 'onnx' || imgRes.vector.length !== EYES_EMBED_DIM) continue;

        const nextClip = Array.from(imgRes.vector);
        proto.clipEmbedding = nextClip;
        proto.clipEmbedding512 = nextClip;
        proto.encoderId = activeModelId;
        proto.updatedAt = Date.now();
        // Preserve encoder-invariant 72-dim tail while refreshing the 768-dim visual embedding head
        if (proto.fusedFeature.length >= EYES_EMBED_DIM + 72) {
          const tail = proto.fusedFeature.slice(EYES_EMBED_DIM);
          proto.fusedFeature = [...nextClip, ...tail];
        }
        reencodedCount++;
        if (yieldMs > 0 && i < stale.length - 1) {
          await sleepMs(yieldMs);
        }
      }

      if (reencodedCount > 0) {
        this.vision.retrainFromPrototypes();
        this.persistTaughtDrawingsToIdb();
        onnxSenses.logMemoryEvent(
          `Re-encoded ${reencodedCount} taught ${reencodedCount === 1 ? 'memory' : 'memories'} for ${activeModelId}`,
        );
        this.bumpRevision(false);
      }
    } finally {
      this.reembedEyesBusy = false;
    }
    return reencodedCount;
  }

  private buildSemanticContext64(): Float32Array {
    const ctx = new Float32Array(SEMANTIC_CTX_DIM);
    const snap = miBrainRuntime.getUiSnapshot();
    const st = worldStore.getState();
    ctx[0] = clamp(snap.affective4D.valence, -1, 1);
    ctx[1] = clamp(snap.affective4D.arousal, 0, 1);
    ctx[2] = clamp(snap.affective4D.socialOpenness, -1, 1);
    ctx[3] = clamp(snap.affective4D.mischief, 0, 1);
    ctx[4] = st.carouselSpinning ? 1 : 0;
    ctx[5] = st.caughtButterfly ? 1 : 0;
    ctx[6] = st.floorDataUrl ? 1 : 0;
    ctx[7] = st.easelDataUrl ? 1 : 0;
    ctx[8] = worldStore.anim.isSitting ? 1 : 0;
    ctx[9] = clamp(worldStore.anim.circadianHour / 24, 0, 1);
    ctx[10] = clamp(worldStore.anim.ambientLightLevel, 0, 1);
    ctx[11] = clamp(st.butterflyTrust, 0, 1);
    ctx[12] = clamp(st.gardenFlowers / 4, 0, 1);
    ctx[13] = st.settings.gazeboEnabled ? 1 : 0;
    ctx[14] = st.originalBallRemoved ? -1 : 1;
    ctx[15] = clamp(miWorldModel.getTaughtMemories().length / 20, 0, 1);
    ctx[16] = clamp(snap.drives.curiosity, 0, 1);
    ctx[17] = clamp(snap.drives.trust, 0, 1);
    ctx[18] = clamp(snap.drives.attachment, 0, 1);
    ctx[19] = clamp(snap.drives.playfulness, 0, 1);
    ctx[20] = clamp(this.episodicMemory.lastAffinityScore, -1, 1);
    ctx[21] = clamp(this.vision.taughtPrototypes.length / 24, 0, 1);
    return ctx;
  }

  private buildDrives32(): Float32Array {
    const d = new Float32Array(WORLD_DRIVES_DIM);
    const snap = miBrainRuntime.getUiSnapshot();
    d[0] = clamp(snap.affective4D.valence, -1, 1);
    d[1] = clamp(snap.affective4D.arousal, 0, 1);
    d[2] = clamp(snap.affective4D.socialOpenness, -1, 1);
    d[3] = clamp(snap.affective4D.mischief, 0, 1);
    d[4] = clamp(snap.drives.curiosity, 0, 1);
    d[5] = clamp(snap.drives.energy, 0, 1);
    d[6] = clamp(snap.drives.playfulness, 0, 1);
    d[7] = clamp(snap.drives.loneliness, 0, 1);
    d[8] = clamp(snap.drives.trust, 0, 1);
    d[9] = clamp(snap.drives.attachment, 0, 1);
    d[10] = clamp(snap.drives.shyness, 0, 1);
    d[11] = clamp(snap.drives.patience, 0, 1);
    d[12] = clamp(snap.drives.overstimulation, 0, 1);
    d[13] = clamp(snap.ouNoise[0] ?? 0, -1, 1);
    d[14] = worldStore.anim.isMoving ? 1 : 0;
    d[15] = worldStore.anim.isDrawing ? 1 : 0;
    d[16] = clamp(this.episodicMemory.lastAffinityScore, -1, 1);
    d[17] = clamp(snap.expertWeights[0] ?? 0, 0, 1);
    d[18] = clamp(snap.expertWeights[1] ?? 0, 0, 1);
    d[19] = clamp(snap.expertWeights[2] ?? 0, 0, 1);
    d[20] = clamp(snap.expertWeights[3] ?? 0, 0, 1);
    d[21] = clamp(snap.expertWeights[4] ?? 0, 0, 1);
    d[22] = clamp(snap.expertWeights[5] ?? 0, 0, 1);
    return d;
  }

  /**
   * Runs Tier B1 (~3.62M) Dense Semantic Ears forward pass on every user message,
   * optionally updating B1 + B3 weights online when a clear intent or teaching signal arrives.
   */
  public processSemanticMessage(
    embed1024: Float32Array,
    intentId?: EarsIntentId,
    valenceTarget?: number,
    shouldTrain = false,
  ): void {
    const ctx64 = this.buildSemanticContext64();
    const intentIdx = intentId ? EARS_INTENTS.indexOf(intentId) : -1;
    if (shouldTrain && (intentIdx >= 0 || typeof valenceTarget === 'number')) {
      this.semanticEars.trainOnline({
        embed1024,
        context64: ctx64,
        ...(intentIdx >= 0 ? { targetIntentIdx: intentIdx } : {}),
        ...(typeof valenceTarget === 'number' ? { targetValence: valenceTarget } : {}),
        lr: 0.022,
      });
      this.episodicMemory.trainOnline({
        semanticKey256: this.semanticEars.lastMemKey256,
        worldState256: this.worldCognitive.lastHidden256,
        topicLabel: intentId ?? 'conversation',
        affinityTarget: typeof valenceTarget === 'number' ? valenceTarget : 0.35,
        recallSalience: 0.72,
        lr: 0.02,
      });
      miMindStream.pulseInput('ears');
      miMindStream.recordEpisodicPulse('learned', intentId ?? 'conversation');
      miMindStream.pushThought(
        'HEAR',
        `Understood intent "${intentId ?? 'chat'}" via Semantic Ears (Tier B1 top-2 E${this.semanticEars.lastActiveExperts[0]}, E${this.semanticEars.lastActiveExperts[1]}).`,
        'B1 online update',
        true,
      );
      miMindStream.pushThought(
        'MEM',
        `Updated episodic trace for "${intentId ?? 'conversation'}" (+Δw).`,
        'Tier B3',
        false,
      );
      this.markDenseTiersDirty(['B1', 'B3']);
      this.emit();
    } else {
      this.semanticEars.forward(embed1024, ctx64);
      this.episodicMemory.forward(
        this.semanticEars.lastMemKey256,
        this.worldCognitive.lastHidden256,
      );
      miMindStream.pulseInput('ears');
      if (intentId) {
        miMindStream.pushThought(
          'HEAR',
          `Heard "${intentId.replace(/_/g, ' ')}" via Semantic Ears.`,
          `E${this.semanticEars.lastActiveExperts[0]}/E${this.semanticEars.lastActiveExperts[1]}`,
          true,
        );
      }
      const topLiked = this.episodicMemory.getTopLikedTopics(1)[0];
      if (topLiked && this.episodicMemory.lastAffinityScore > 0.25) {
        miMindStream.recordEpisodicPulse('recalled', topLiked.topic);
      }
    }
  }

  /**
   * Continuous & event-driven spatial-semantic pulse:
   * Encodes Mi's live egocentric 3D world summary through Ears (BGE / fallback) -> Tier B1 (Semantic MoE)
   * -> Tier B3 (Episodic) -> Tier B2 (World-Cog) so Ears & Tier B1 stay continuously alive and differentiated!
   */
  public async triggerSpatialSemanticPulse(reason = 'periodic'): Promise<void> {
    if (
      (typeof document !== 'undefined' && document.hidden) ||
      worldStore.getState().activeDrawer === 'settings' ||
      onnxSenses.isAnyModelBusy()
    ) {
      return;
    }
    // Smooth Ears cadence: parallel Slot 2 (`--parallel 2`) runs Ears and Eyes concurrently
    // without blocking each other; skip only if user is actively typing/dragging or Settings is open.
    if (reason === 'periodic') {
      if (worldStore.isUserActivelyInteracting(1500)) return;
      this.lastPeriodicSpatialPulseAt = Date.now();
    }
    if (this.spatialPulseBusy) return;
    this.spatialPulseBusy = true;
    try {
      const { sentence, caption } = miWorldModel.buildLiveSpatialSentence();
      const embedRes = await onnxSenses.embedText(sentence);
      const ctx64 = this.buildSemanticContext64();
      this.semanticEars.forward(embedRes.vector, ctx64);
      this.episodicMemory.forward(
        this.semanticEars.lastMemKey256,
        this.worldCognitive.lastHidden256,
      );
      this.worldCognitive.forward(
        this.lastClipSceneVec,
        this.semanticEars.lastState256,
        miWorldModel.encodeEgocentricVector96(),
        this.buildDrives32(),
      );
      miMindStream.setEarsCaption(caption);
      this.emit();
    } catch {
      // Non-fatal background semantic stream tick
    } finally {
      this.spatialPulseBusy = false;
    }
  }

  /**
   * Trains Tier B3 (~1.09M Associative Episodic & Social Memory Net) online whenever
   * the user teaches a drawing/fact, pats/pokes Mi, or plays together.
   */
  public recordSocialExperience(
    topicLabel: string,
    affinityTarget: number,
    recallSalience = 0.8,
  ): void {
    this.episodicMemory.trainOnline({
      semanticKey256: this.semanticEars.lastMemKey256,
      worldState256: this.worldCognitive.lastHidden256,
      topicLabel,
      affinityTarget,
      recallSalience,
      lr: 0.024,
    });
    miMindStream.recordEpisodicPulse('learned', topicLabel);
    miMindStream.pushThought(
      'MEM',
      `Stored social memory "${topicLabel}" (affinity ${affinityTarget >= 0 ? '+' : ''}${affinityTarget.toFixed(2)}).`,
      'Tier B3 +Δw',
      true,
    );
    this.markDenseTiersDirty(['B3']);
    this.emit();
  }

  /**
   * Compact (<120 tokens) live neural summary from Tier B1/B2/B3 for grounding the Offline Voice LLM
   * so all neural layers run together as one unified cognitive stack.
   */
  public buildNeuralVoiceContext(): string {
    const brainSnap = miBrainRuntime.getUiSnapshot();
    const objects = miWorldModel.getPerceivedObjects();
    let bestObjIdx = 0;
    let bestCuriosity = -1;
    for (let i = 0; i < Math.min(objects.length, WORLD_COG_ATTN_DIM); i++) {
      const c = this.worldCognitive.lastObjectCuriosity[i] ?? 0;
      if (c > bestCuriosity) {
        bestCuriosity = c;
        bestObjIdx = i;
      }
    }
    const focusObj = objects[bestObjIdx];
    const likes = this.episodicMemory
      .getTopLikedTopics(3)
      .map((l) => l.topic)
      .join(', ');
    return [
      `[MI 9.2M NEURAL STATE]`,
      `Mood: ${brainSnap.dominantEmotion} (stance=${brainSnap.attitudeStance}, valence=${brainSnap.affective4D.valence.toFixed(2)}, mischief=${brainSnap.affective4D.mischief.toFixed(2)})`,
      focusObj
        ? `Curiosity Focus (Tier B2): ${focusObj.taughtNickname || focusObj.canonicalName} (${focusObj.relativeDir}, ${focusObj.distance.toFixed(1)}m)`
        : `Curiosity Focus (Tier B2): quiet paper clearing`,
      `Episodic Affinity (Tier B3): ${Math.round((this.episodicMemory.lastAffinityScore * 0.5 + 0.5) * 100)}%${likes ? ` · enjoys: ${likes}` : ''}`,
    ].join('\n');
  }

  /**
   * Computes real per-object curiosity/salience (0..100%) from Tier B2 World-Cognitive MoE
   * combined with live egocentric proximity, forward-facing alignment, and active prop state.
   */
  public computeObjectSaliencePct(
    objIdx: number,
    distance: number,
    relativeDir: string,
    liveState: string,
    isTaught: boolean,
    objectId?: string,
  ): number {
    const rawCuriosity = this.worldCognitive.lastObjectCuriosity[objIdx % WORLD_COG_ATTN_DIM] ?? 0.35;
    const neuralNorm = clamp(0.5 + rawCuriosity * 0.48, 0.12, 0.96);
    const proxBoost = clamp(1 - distance / 9.5, 0, 1) * 0.28;
    const dirBoost = relativeDir === 'ahead' ? 0.16 : relativeDir === 'behind me' ? -0.14 : 0.02;
    const activeBoost =
      /spinning|playing|fluttering|perched|drawn|glowing|bloomed/i.test(liveState) ? 0.16 : 0;
    const taughtBoost = isTaught ? 0.14 : 0;
    let surpriseBoost = 0;
    if (objectId) {
      const aiSnap = miActiveInference.getSnapshot();
      if (
        aiSnap.currentSurprisePct >= 30 &&
        canonicalizeSurpriseTarget(objectId) === aiSnap.currentTarget
      ) {
        surpriseBoost = clamp((aiSnap.currentSurprisePct / 100) * 0.24, 0, 0.24);
      }
    }
    return Math.round(
      clamp(
        (neuralNorm * 0.56 + proxBoost + dirBoost + activeBoost + taughtBoost + surpriseBoost) * 100,
        10,
        99,
      ),
    );
  }

  public resolvePrimaryAttentionFocus(): {
    primaryFocus: PrimaryAttentionFocus | null;
    lightingLabel: string;
    memoryMatchLabel: string | null;
  } {
    const st = worldStore.getState();
    const objects = miWorldModel.getPerceivedObjects();
    const lightingLabel =
      st.settings.timeOfDay === 'twilight'
        ? 'Twilight Lanterns'
        : st.settings.timeOfDay === 'morning'
          ? 'Morning Mist'
          : 'Golden Paper';

    const activeFocus = worldStore.anim.focusTarget;
    const focusFresh =
      activeFocus !== null &&
      (st.cameraFocus === 'focus' || performance.now() - worldStore.anim.focusUpdatedAt < 14_000);

    let best: PrimaryAttentionFocus | null = null;
    for (let i = 0; i < objects.length; i++) {
      const obj = objects[i];
      if (!obj.visible) continue;
      if (obj.id === 'floor_drawing' || obj.id === 'easel_drawing') {
        const canvasKey = obj.id === 'floor_drawing' ? 'floor' : 'easel';
        const bridge = worldStore.canvases[canvasKey];
        if ((bridge && !bridge.hasInk()) || /^blank\b/i.test(obj.liveState)) {
          continue;
        }
      }
      const isTaught = Boolean(obj.taughtNickname) || obj.category === 'drawing';
      let sal = this.computeObjectSaliencePct(
        i,
        obj.distance,
        obj.relativeDir,
        obj.liveState,
        isTaught,
        obj.id,
      );
      // Keep Mind's Eye primary focus synchronized with the exact 3D focused prop
      if (
        focusFresh &&
        activeFocus &&
        (obj.id === activeFocus.id ||
          obj.moveTarget === activeFocus.id ||
          (obj.id === 'ball' && activeFocus.label.toLowerCase().includes('ball')))
      ) {
        sal = 99;
      }
      if (!best || sal > best.saliencePct) {
        best = {
          objectId: obj.id,
          label: obj.taughtNickname || obj.canonicalName,
          canonicalName: obj.canonicalName,
          taughtNickname: obj.taughtNickname,
          category: obj.category,
          worldPos: obj.position,
          distance: obj.distance,
          relativeDir: obj.relativeDir,
          liveState: obj.liveState,
          saliencePct: sal,
          isTaught,
        };
      }
    }

    const taughtMems = miWorldModel.getTaughtMemories();
    const memoryMatchLabel = best?.taughtNickname
      ? `"${best.taughtNickname}"`
      : best?.category === 'drawing'
        ? `sketch "${best.label}"`
        : taughtMems.length > 0
          ? taughtMems[taughtMems.length - 1].label
          : null;

    return { primaryFocus: best, lightingLabel, memoryMatchLabel };
  }

  /**
   * Tier B2 (~4.33M) Sparse Top-2 World-Cognitive MoE tick at ~2 Hz (strictly outside useFrame).
   */
  private tickWorldCognitiveAsync(): void {
    if (
      (typeof document !== 'undefined' && document.hidden) ||
      worldStore.getState().activeDrawer === 'settings' ||
      onnxSenses.isAnyModelBusy()
    ) {
      return;
    }
    // Gentle 0.94 exponential decay of Tier B1 working memory between pulses
    for (let i = 0; i < this.semanticEars.lastState256.length; i++) {
      this.semanticEars.lastState256[i] *= 0.94;
    }
    const world96 = miWorldModel.encodeEgocentricVector96();
    const drives32 = this.buildDrives32();
    this.worldCognitive.forward(
      this.lastClipSceneVec,
      this.semanticEars.lastState256,
      world96,
      drives32,
    );
    miMindStream.pulseInput('world');

    const brainSnap = miBrainRuntime.getUiSnapshot();
    miMindStream.recordMoodPoint(brainSnap.affective4D.valence, brainSnap.affective4D.arousal);

    if (brainSnap.dominantEmotion !== this.lastEmittedEmotion) {
      const prev = this.lastEmittedEmotion;
      this.lastEmittedEmotion = brainSnap.dominantEmotion;
      if (prev) {
        miMindStream.pushThought(
          'FEEL',
          `Mood shifted toward ${brainSnap.dominantEmotion.replace(/_/g, ' ')} (${brainSnap.attitudeStance.replace(/_/g, ' ')}).`,
          `val ${brainSnap.affective4D.valence.toFixed(2)}`,
          true,
        );
      }
    }

    const { primaryFocus, lightingLabel, memoryMatchLabel } = this.resolvePrimaryAttentionFocus();
    miFirstPersonVision.publishPrimaryFocusOnly(primaryFocus, lightingLabel, memoryMatchLabel);

    if (primaryFocus && primaryFocus.objectId !== this.lastFocusedObjectId) {
      const prevId = this.lastFocusedObjectId;
      this.lastFocusedObjectId = primaryFocus.objectId;
      if (prevId) {
        miMindStream.pushThought(
          'DECIDE',
          `Attention locked on ${primaryFocus.label} (${primaryFocus.distance.toFixed(1)}m ${primaryFocus.relativeDir}, ${primaryFocus.saliencePct}% curiosity).`,
          `Tier B2 E${this.worldCognitive.lastActiveExperts[0]}/E${this.worldCognitive.lastActiveExperts[1]}`,
          true,
        );
      }
    }

    // Opt-in Deep Inner Reflection (LLM): every ~25s after a notable event when a local LLM is loaded
    if (
      miMindStream.isDeepReflectionEnabled() &&
      onnxSenses.isLlmReady() &&
      !this.deepReflectionBusy
    ) {
      const msSnap = miMindStream.getSnapshot();
      const now = Date.now();
      if (
        msSnap.lastNotableEventAt > this.lastDeepReflectionAt &&
        now - this.lastDeepReflectionAt >= 25_000
      ) {
        void this.runDeepInnerReflection(primaryFocus, msSnap.lastNotableEventText);
      }
    }
  }

  private async runDeepInnerReflection(
    primaryFocus: PrimaryAttentionFocus | null,
    notableEvent: string,
  ): Promise<void> {
    if (this.deepReflectionBusy || !miNativeLlm.isReady()) return;
    this.deepReflectionBusy = true;
    this.lastDeepReflectionAt = Date.now();
    try {
      const neuralCtx = this.buildNeuralVoiceContext();
      const sight = primaryFocus
        ? `${primaryFocus.label} (${primaryFocus.distance.toFixed(1)}m ${primaryFocus.relativeDir}, ${primaryFocus.liveState})`
        : 'the quiet paper clearing';
      const reply = await miNativeLlm.generateShortReflection(
        'You are Mi’s quiet private inner voice. Write ONE very short first-person inner thought (max 14 words, lowercase, no quotes) grounded strictly in what she sees.',
        `${neuralCtx}\nSeeing right now: ${sight}\nRecent event: ${notableEvent}\nInner thought:`,
        28,
      );
      if (reply && reply.text) {
        miMindStream.pushThought(
          'FEEL',
          reply.text,
          `LLM reflection · ${reply.model}`,
          false,
          true,
        );
      }
    } finally {
      this.deepReflectionBusy = false;
    }
  }

  /**
   * Feeds a live visual observation into Mi's Active Inference Curiosity Engine,
   * updates Mi's Curiosity drive, logs `[SURPRISE XX%]` thoughts, and dispatches
   * a gentle autonomous epistemic investigation beat when idle and surprised (>= 42%).
   */
  private applyActiveInferenceObservation(opts: {
    target: string;
    embedding: Float32Array | null;
    confidence: number;
    label: string;
    encoderId: string;
    allowAutonomousBeat?: boolean;
  }): void {
    const [mx, , mz] = worldStore.anim.position;
    const obs = miActiveInference.observe({
      target: opts.target,
      embedding: opts.embedding,
      confidence: opts.confidence,
      label: opts.label,
      encoderId: opts.encoderId,
      worldPos: { x: mx, z: mz },
    });

    // Feed surprise directly into Mi's Curiosity drive (and gentle arousal bump on high surprise)
    const drives = miBrainRuntime.brain.drives;
    drives.curiosity = clamp(drives.curiosity + obs.curiosityDelta, 0.08, 1);
    if (obs.surprisePct >= 42) {
      miBrainRuntime.brain.affective4D.arousal = clamp(
        miBrainRuntime.brain.affective4D.arousal + 0.06,
        0.08,
        1,
      );
    }

    if (obs.thoughtText) {
      miMindStream.pushThought(
        'SURPRISE',
        obs.thoughtText,
        `Active Inference · ${obs.displayName}`,
        true,
      );
    }

    // Autonomous Epistemic Investigation when idle and surprise genuinely spikes >= 52%
    if (obs.surprisePct >= 52) {
      worldStore.triggerQuestionEmote('surprise');
    }
    if (
      opts.allowAutonomousBeat &&
      obs.shouldInvestigate &&
      obs.surprisePct >= 52 &&
      this.executeBeat &&
      !this.isRunnerBusy?.() &&
      !worldStore.getState().isThinking &&
      !worldStore.isChatBusy
    ) {
      const navigableMap: Record<string, string> = {
        easel: 'easel',
        ground: 'floor',
        carousel: 'carousel',
        bench: 'bench',
        gazebo: 'bench',
        puddle: 'puddle',
        garden: 'garden',
        tree: 'tree',
        mailbox: 'mailbox',
      };
      const moveTarget = navigableMap[obs.target];
      const lookTarget = obs.target === 'ground' ? 'scan_floor' : (moveTarget ?? 'easel');
      const speechLine = obs.shouldAskUser
        ? '...what is that?'
        : '...that looks different.';

      if (obs.shouldAskUser && (obs.target === 'easel' || obs.target === 'ground')) {
        void this.refreshQuickTeachPrompt(obs.target === 'ground' ? 'floor' : 'easel');
      }

      void this.executeBeat({
        mood: 'curious',
        steps: [
          ...(moveTarget ? [{ type: 'move_to' as const, target: moveTarget }] : []),
          { type: 'look_at', target: lookTarget, ms: 750 },
          { type: 'emote', emotion: 'curious', gesture: 'tilt' },
          { type: 'speak', text: speechLine, emotion: 'curious' },
        ],
      });
    }
  }

  /**
   * Runs a clean First-Person Eye (`miEyeCamera`) visual glance inside the Web Worker
   * (Unified EmbeddingGemma 2 768d OR classic CLIP). Feeds the resulting visual embedding
   * directly into Tier B2 (World-Cog MoE), Tier B3 (Episodic Memory), Active Inference Surprise,
   * and (when Unified mode is active) true Cross-Modal Text Memory Recall!
   */
  public async runFirstPersonClipGlance(
    rgba224: Uint8ClampedArray,
    reason = 'auto',
  ): Promise<void> {
    if (typeof document !== 'undefined' && document.hidden) return;
    miFirstPersonVision.setGlancing(true);

    const objects = miWorldModel.getPerceivedObjects();
    const taughtNames = new Set<string>([
      ...this.vision.taughtPrototypes.map((p) => p.label.toLowerCase()),
      ...objects
        .filter((o) => Boolean(o.taughtNickname))
        .map((o) => o.taughtNickname!.toLowerCase()),
    ]);

    // Build real candidate concepts from live world objects + taught nicknames + lighting tags
    const candidateLabels: string[] = [];
    const pushUnique = (label: string) => {
      const clean = label.trim();
      if (!clean) return;
      if (!candidateLabels.some((c) => c.toLowerCase() === clean.toLowerCase())) {
        candidateLabels.push(clean);
      }
    };

    for (const o of objects) {
      if (o.taughtNickname) pushUnique(o.taughtNickname);
      pushUnique(o.canonicalName);
    }
    for (const p of this.vision.taughtPrototypes) {
      pushUnique(p.label);
    }
    pushUnique('golden paper sunlight');
    pushUnique('misty morning clearing');
    pushUnique('quiet twilight lanterns');
    pushUnique('fluttering butterfly');

    try {
      const visSnapBefore = miFirstPersonVision.getSnapshot();
      const focusTargetId =
        visSnapBefore.primaryFocus?.objectId ??
        objects.find((o) => o.visible && o.category !== 'sky')?.id ??
        'easel';

      if (onnxSenses.isEyesReady()) {
        const isUnified = onnxSenses.isUnifiedReady();
        const res = await onnxSenses.scoreClipSketch(
          rgba224,
          candidateLabels.slice(0, 32),
          new Float32Array(400),
          new Float32Array(8),
          'world_scene',
        );
        if (res.vector.length === EYES_EMBED_DIM) {
          this.lastClipSceneVec.set(res.vector);
          this.lastSceneGlanceAt = Date.now();
          // Immediately feed fresh first-person visual vector into Tier B2 + Tier B3
          this.worldCognitive.forward(
            this.lastClipSceneVec,
            this.semanticEars.lastState256,
            miWorldModel.encodeEgocentricVector96(),
            this.buildDrives32(),
          );
          this.episodicMemory.forward(
            this.semanticEars.lastMemKey256,
            this.worldCognitive.lastHidden256,
          );
        }

        const top3: ClipInterpretationItem[] = res.scores.slice(0, 3).map((s) => ({
          label: s.label,
          score: clamp(s.score, 0, 1),
          isUserTaught: taughtNames.has(s.label.toLowerCase()),
          source: 'clip',
        }));

        // True Cross-Modal Recall when Unified EmbeddingGemma 2 is active (Image 768d -> Diary / Facts / Mailbox 768d)
        let crossModalHitLabel: string | undefined;
        if (isUnified && res.vector.length === EYES_EMBED_DIM) {
          const candidates = await miWorldModel.getCrossModalMemoryCandidates(3);
          const crossMatches = matchCrossModalMemories(res.vector, candidates, 3, 0.22);
          onnxSenses.setLastCrossModalMatches(crossMatches);
          if (crossMatches.length > 0) {
            const topMem = crossMatches[0];
            crossModalHitLabel = `${topMem.label} (${Math.round(topMem.similarity * 100)}% cross-modal)`;
            if (topMem.similarity >= 0.28) {
              miMindStream.recordEpisodicPulse('recalled', topMem.label);
              miMindStream.pushThought(
                'MEM',
                `Cross-modal recall matched "${topMem.label}": ${topMem.text.slice(0, 64)} (${Math.round(topMem.similarity * 100)}%)`,
                'EmbeddingGemma 2 · 768d',
                false,
              );
            }
          }
        }

        const taughtHit = top3.find((item) => item.isUserTaught && item.score >= 0.16);
        miFirstPersonVision.publishClipInterpretations({
          items: top3,
          latencyMs: res.latencyMs,
          backend: isUnified ? `EmbeddingGemma 2 (${res.device})` : `CLIP (${res.device})`,
          ...(crossModalHitLabel
            ? { memoryMatchLabel: crossModalHitLabel }
            : taughtHit
              ? { memoryMatchLabel: `"${taughtHit.label}"` }
              : {}),
        });

        // Active Inference prediction-error & curiosity update
        if (res.vector.length === EYES_EMBED_DIM) {
          this.applyActiveInferenceObservation({
            target: focusTargetId,
            embedding: res.vector,
            confidence: top3[0]?.score ?? 0.45,
            label: top3[0]?.label ?? '',
            encoderId: onnxSenses.getActiveEyesEncoderId(),
            allowAutonomousBeat: reason === 'auto',
          });
        }

        if (top3.length > 0) {
          const top = top3[0];
          miMindStream.pushThought(
            'SEE',
            `Glanced ahead: looks like ${top.label} (${Math.round(top.score * 100)}% ${isUnified ? 'Gemma2' : 'CLIP'})${top.isUserTaught ? ' — matches what you taught!' : ''}.`,
            `${reason} · ${res.latencyMs}ms`,
            true,
          );
          if (taughtHit) {
            miMindStream.recordEpisodicPulse('recalled', taughtHit.label);
            miMindStream.pushThought(
              'MEM',
              `Visual recall matched your taught "${taughtHit.label}".`,
              'Tier B3',
              false,
            );
          }
        }
        this.emit();
        return;
      }

      // When ONNX Eyes are not downloaded yet: derive grounded real top-3 visual interpretations
      // from what is genuinely inside miEyeCamera's projected frustum + Tier B2 salience scores,
      // and feed a compact deterministic frustum descriptor into Active Inference!
      const inView = [...visSnapBefore.projectedBoxes].sort((a, b) => b.saliencePct - a.saliencePct);
      const sumSal = inView.slice(0, 3).reduce((acc, b) => acc + b.saliencePct, 0) || 1;
      const fallbackTop3: ClipInterpretationItem[] = inView.slice(0, 3).map((b) => ({
        label: b.label,
        score: clamp(b.saliencePct / sumSal, 0.08, 0.92),
        isUserTaught: b.isTaught,
        source: 'world_prior',
      }));
      this.lastSceneGlanceAt = Date.now();
      miFirstPersonVision.publishClipInterpretations({
        items: fallbackTop3,
        latencyMs: 1,
        backend: '3D Frustum + Tier B2',
      });

      const frustumSig = computeFallbackTextEmbedding(
        inView
          .slice(0, 4)
          .map((b) => `${b.objectId} ${b.label} ${Math.round(b.distance)}m`)
          .join(' ') || 'quiet paper clearing',
      ).slice(0, 64);
      this.applyActiveInferenceObservation({
        target: inView[0]?.objectId ?? focusTargetId,
        embedding: frustumSig,
        confidence: fallbackTop3[0]?.score ?? 0.55,
        label: fallbackTop3[0]?.label ?? '',
        encoderId: 'frustum_fallback',
        allowAutonomousBeat: false,
      });

      if (fallbackTop3.length > 0 && reason === 'manual') {
        miMindStream.pushThought(
          'SEE',
          `Looked straight ahead: spotted ${fallbackTop3[0].label} (${inView[0].distance.toFixed(1)}m ahead).`,
          'miEyeCamera',
          true,
        );
      }
      this.emit();
    } finally {
      miFirstPersonVision.setGlancing(false);
      miFirstPersonVision.notifyGlanceCompleted();
    }
  }

  public subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  private emit(): void {
    this.listeners.forEach((fn) => fn());
  }

  private bumpRevision(
    persist = true,
    dirtyTiers: ReadonlyArray<DenseBrainTierId> = ['A', 'B1', 'B2', 'B3'],
    flushImmediately = false,
  ): void {
    this.cortexRevision += 1;
    this.emit();
    if (persist) {
      this.scheduleSave();
      this.markDenseTiersDirty(dirtyTiers, flushImmediately);
    }
  }

  private scheduleSave(): void {
    if (typeof window === 'undefined') return;
    if (this.saveTimer !== null) clearTimeout(this.saveTimer);
    this.saveTimer = window.setTimeout(() => {
      this.saveTimer = null;
      void saveCortexToStorage(this.exportCortexBundle());
    }, 350);
  }

  private buildDenseTierRecord(tier: DenseBrainTierId, now: number): DenseTierWeightRecord {
    switch (tier) {
      case 'A':
        return createDenseTierRecord(
          'A',
          miBrainRuntime.motorMicro.exportBinaryWeights(),
          {
            trainSteps: miBrainRuntime.motorMicro.trainSteps,
            lastLoss: miBrainRuntime.motorMicro.lastLoss,
            frozenLayers: Array.from(miBrainRuntime.motorMicro.frozenLayers),
          },
          now,
        );
      case 'B1':
        return createDenseTierRecord(
          'B1',
          this.semanticEars.exportBinaryWeights(),
          {
            trainSteps: this.semanticEars.trainSteps,
            lastLoss: this.semanticEars.lastLoss,
            frozenLayers: Array.from(this.semanticEars.frozenLayers),
          },
          now,
        );
      case 'B2':
        return createDenseTierRecord(
          'B2',
          this.worldCognitive.exportBinaryWeights(),
          {
            trainSteps: this.worldCognitive.trainSteps,
            lastLoss: this.worldCognitive.lastLoss,
            frozenLayers: Array.from(this.worldCognitive.frozenLayers),
          },
          now,
        );
      case 'B3':
        return createDenseTierRecord(
          'B3',
          this.episodicMemory.exportBinaryWeights(),
          {
            trainSteps: this.episodicMemory.trainSteps,
            lastLoss: this.episodicMemory.lastLoss,
            frozenLayers: Array.from(this.episodicMemory.frozenLayers),
            topicAffinities: { ...this.episodicMemory.topicAffinities },
          },
          now,
        );
    }
  }

  public async flushDirtyDenseTiers(): Promise<void> {
    if (this.denseSaveTimer !== null) {
      clearTimeout(this.denseSaveTimer);
      this.denseSaveTimer = null;
    }
    if (this.dirtyDenseTiers.size === 0) return;
    const tiers = Array.from(this.dirtyDenseTiers);
    this.dirtyDenseTiers.clear();
    this.lastDenseFlushAt = Date.now();
    const now = this.lastDenseFlushAt;
    const records = tiers.map((tier) => this.buildDenseTierRecord(tier, now));
    await saveDirtyDenseBrainTiers(records);
  }

  private markDenseTiersDirty(
    tiers: ReadonlyArray<DenseBrainTierId>,
    flushImmediately = false,
  ): void {
    for (const t of tiers) this.dirtyDenseTiers.add(t);
    if (typeof window === 'undefined') return;
    if (flushImmediately) {
      void this.flushDirtyDenseTiers();
      return;
    }
    if (this.denseSaveTimer !== null) return;
    const elapsed = Date.now() - this.lastDenseFlushAt;
    const delayMs =
      this.lastDenseFlushAt === 0
        ? MiCortexRuntime.DENSE_SAVE_INTERVAL_MS
        : Math.max(1500, MiCortexRuntime.DENSE_SAVE_INTERVAL_MS - elapsed);
    this.denseSaveTimer = window.setTimeout(() => {
      this.denseSaveTimer = null;
      void this.flushDirtyDenseTiers();
    }, delayMs);
  }

  private scheduleDenseSave(flushImmediately = false): void {
    this.markDenseTiersDirty(['A', 'B1', 'B2', 'B3'], flushImmediately);
  }

  public getUiSnapshot(): CortexUiSnapshot {
    const frozenCortexLayers = [
      ...Array.from(miBrainRuntime.motorMicro.frozenLayers),
      ...Array.from(this.semanticEars.frozenLayers),
      ...Array.from(this.worldCognitive.frozenLayers),
      ...Array.from(this.episodicMemory.frozenLayers),
      ...Array.from(this.ears.frozenLayers),
      ...Array.from(this.vision.frozenLayers),
      ...Array.from(this.sketch.frozenLayers),
      ...Array.from(this.game.frozenLayers),
    ];
    const brainSnap = miBrainRuntime.getUiSnapshot();
    const motorParamCount = brainSnap.paramCount + brainSnap.motorMicroParamCount;
    const semanticEarsParamCount = this.semanticEars.getParamCount();
    const worldCognitiveParamCount = this.worldCognitive.getParamCount();
    const episodicMemoryParamCount = this.episodicMemory.getParamCount();
    const fourTierCoreParams =
      motorParamCount +
      semanticEarsParamCount +
      worldCognitiveParamCount +
      episodicMemoryParamCount;
    const earsParamCount = this.ears.getParamCount();
    const visionParamCount = this.vision.getParamCount();
    const sketchParamCount = this.sketch.getParamCount();
    const gameParamCount = this.game.getParamCount();
    return {
      onnx: onnxSenses.getSnapshot(),
      motorParamCount,
      motorMicroActiveExperts: brainSnap.motorMicroActiveExperts,
      motorMicroForwardMs: brainSnap.motorMicroForwardMs,
      semanticEarsParamCount,
      semanticEarsSteps: this.semanticEars.trainSteps,
      semanticEarsLoss: this.semanticEars.lastLoss,
      semanticEarsActiveExperts: this.semanticEars.lastActiveExperts,
      semanticEarsGateProbs: Array.from(this.semanticEars.lastGateProbs),
      semanticEarsLastMs: this.semanticEars.lastForwardMs,
      worldCognitiveParamCount,
      worldCognitiveSteps: this.worldCognitive.trainSteps,
      worldCognitiveLoss: this.worldCognitive.lastLoss,
      worldCognitiveActiveExperts: this.worldCognitive.lastActiveExperts,
      worldCognitiveGateProbs: Array.from(this.worldCognitive.lastGateProbs),
      worldCognitiveLastMs: this.worldCognitive.lastForwardMs,
      episodicMemoryParamCount,
      episodicSteps: this.episodicMemory.trainSteps,
      episodicLoss: this.episodicMemory.lastLoss,
      episodicAffinity: this.episodicMemory.lastAffinityScore,
      episodicLikedTopics: this.episodicMemory.getTopLikedTopics(4),
      fourTierCoreParams,
      earsParamCount,
      earsAnchorsBackend: this.ears.getAnchorsBackend(),
      earsLearnedSlangCount: this.ears.taughtPrototypes.length,
      earsLearnedSlang: [...this.ears.taughtPrototypes],
      earsLearningUpdates: this.ears.learningUpdates,
      visionParamCount,
      visionConceptCount: this.vision.conceptLabels.length,
      visionTaughtDoodles: [...this.vision.taughtPrototypes],
      visionLastGuess: this.visionLastGuess,
      sketchParamCount,
      sketchConcepts: this.sketch.getAvailableConcepts(),
      sketchLastConcept: this.sketchLastConcept,
      gameParamCount,
      gameStats: { ...this.game.stats },
      gamePolicyHeatmap: [...this.game.lastPolicyHeatmap],
      frozenCortexLayers,
      cortexRevision: this.cortexRevision,
      worldMemoriesCount: miWorldModel.getTaughtMemories().length,
      lastSceneGlanceAt: this.lastSceneGlanceAt,
      totalHybridParams:
        fourTierCoreParams +
        earsParamCount +
        visionParamCount +
        sketchParamCount +
        gameParamCount,
    };
  }

  // =========================================================================
  // 1. Active Doodle Watching, Dedicated "Show Mi" Vision & Permanent Teach Mi
  // =========================================================================

  public resetTicTacToeSession(canvas: CanvasTarget): void {
    this.tttMiOCells[canvas].clear();
    this.tttTrace[canvas] = [];
    this.tttGameOver[canvas] = false;
  }

  public onCanvasClearedOrStamped(
    canvas: CanvasTarget,
    stamp: 'grid' | 'hangman' | 'star' | 'blank' | null,
  ): void {
    this.cancelDoodleWatch(canvas);
    this.resetTicTacToeSession(canvas);
    if (stamp === 'blank' || stamp === null) {
      miWorldModel.setDrawingPerception(canvas, null);
      const drawingObjId = canvas === 'floor' ? 'floor_drawing' : 'easel_drawing';
      if (worldStore.anim.focusTarget?.id === drawingObjId) {
        worldStore.setFocusTarget(null, { gaze: false });
      }
      const curPrompt = worldStore.getState().doodleTeachPrompt;
      if (curPrompt && curPrompt.canvas === canvas) {
        worldStore.setDoodleTeachPrompt(null);
      }
      const { primaryFocus, lightingLabel, memoryMatchLabel } =
        this.resolvePrimaryAttentionFocus();
      miFirstPersonVision.publishPrimaryFocusOnly(primaryFocus, lightingLabel, memoryMatchLabel);
    }
    if (stamp === 'grid') {
      const preview = this.game.forward(
        new Array(9).fill('empty'),
        miBrainRuntime.brain.affective4D.mischief,
      );
      this.game.lastPolicyHeatmap = Array.from(preview.probs);
      this.emit();
    }
  }

  public cancelDoodleWatch(canvas: CanvasTarget): void {
    const existing = this.doodleWatchTimers[canvas];
    if (existing !== null) {
      clearTimeout(existing);
      this.doodleWatchTimers[canvas] = null;
    }
  }

  public onUserStrokeStarted(canvas: CanvasTarget): void {
    this.cancelDoodleWatch(canvas);
  }

  /**
   * Called whenever the user lifts their pen on floor or easel.
   * Immediately updates the permanent "Teach Mi" prompt with fresh strokes (if non-grid)
   * and starts the 2.5-second pause watch for offline guessing / Tic-Tac-Toe!
   */
  public onUserStrokeFinished(canvas: CanvasTarget): void {
    this.cancelDoodleWatch(canvas);
    void this.refreshQuickTeachPrompt(canvas);
    if (typeof window === 'undefined') return;
    this.doodleWatchTimers[canvas] = window.setTimeout(() => {
      this.doodleWatchTimers[canvas] = null;
      void this.handlePostDrawPause(canvas);
    }, 2500);
  }

  /**
   * Lightweight immediate extraction so the permanent "Teach Mi" pill bar appears right away
   * whenever any drawing exists on floor or easel, without waiting for the 2.5s reaction timer.
   */
  public async refreshQuickTeachPrompt(canvas: CanvasTarget): Promise<void> {
    const bridge = worldStore.canvases[canvas];
    if (!bridge || bridge.getLastStamp() === 'grid') return;
    const canvasEl = bridge.getCanvasElement();
    const recentStrokes = bridge.getRecentUserStrokes();
    const extracted = extractCanvasVisualFeatures(canvasEl, recentStrokes);
    if (!extracted.hasInk) return;

    const imgRes = await onnxSenses.embedImage(
      extracted.rgba224,
      extracted.grid20x20,
      extracted.geom8,
    );
    const fused = buildFusedVisualFeature(imgRes.vector, extracted.grid20x20, extracted.geom8);
    const pred = this.vision.predictHybrid(
      fused,
      imgRes.vector,
      undefined,
      onnxSenses.getActiveEyesEncoderId(),
    );

    worldStore.setDoodleTeachPrompt({
      canvas,
      guess: pred.label,
      confidence: pred.confidence,
      strokes: extracted.normalizedStrokes,
      fusedFeature: Array.from(fused),
      clipEmbedding512: Array.from(imgRes.vector),
      source: pred.source,
      thumbnailDataUrl: extracted.thumbnailDataUrl,
    });
  }

  private async handlePostDrawPause(canvas: CanvasTarget): Promise<void> {
    const bridge = worldStore.canvases[canvas];
    if (!bridge || this.isRunnerBusy?.() || worldStore.getState().isThinking) return;

    const lastStamp = bridge.getLastStamp();
    if (lastStamp === 'grid') {
      await this.playOfflineTicTacToeTurn(canvas, false);
      return;
    }

    await this.inspectAndReactToDoodle(canvas, false);
  }

  /**
   * Dedicated "Show Mi" Vision Handler:
   * Invoked directly by the "Show Mi" button in DrawToolbar AND spatial "look at what I drew" commands.
   * NEVER routes to generic chat fallback!
   */
  public async showDrawingToMi(canvas?: CanvasTarget): Promise<void> {
    worldStore.interruptCurrentAction();
    const st = worldStore.getState();
    const lastCanvas: CanvasTarget = st.lastActiveCanvas === 'easel' ? 'easel' : 'floor';
    const target: CanvasTarget =
      canvas ??
      (lastCanvas === 'easel' && st.easelDataUrl
        ? 'easel'
        : lastCanvas === 'floor' && st.floorDataUrl
          ? 'floor'
          : st.activeCanvas === 'easel' && st.easelDataUrl
            ? 'easel'
            : st.floorDataUrl
              ? 'floor'
              : st.easelDataUrl
                ? 'easel'
                : st.activeCanvas);

    worldStore.setLastActiveCanvas(target);
    this.cancelDoodleWatch(target);
    const bridge = worldStore.canvases[target];
    if (!bridge) return;

    const canvasEl = bridge.getCanvasElement();
    const recentStrokes = bridge.getRecentUserStrokes();
    const extracted = extractCanvasVisualFeatures(canvasEl, recentStrokes);

    if (!extracted.hasInk) {
      const emptyLine = `hmm... the ${target} paper looks blank right now! draw something for me and I’ll look!`;
      worldStore.speakReaction({
        text: emptyLine,
        mood: 'curious',
        gesture: 'tilt',
        durationMs: 4200,
      });
      worldStore.addTranscript('companion', emptyLine, 'curious', {
        tier: 'mi_brain',
        actionSummary: 'local vision · blank canvas',
      });
      return;
    }

    // Immediate visual acknowledgment (never silent or generic!)
    worldStore.setMood('curious');
    worldStore.setSpeech(
      'hmm... let me look closely at your drawing...',
      'hmm... let me look closely at your drawing...',
      2600,
    );
    worldStore.triggerGesture('tilt');

    await this.inspectAndReactToDoodle(target, true);
  }

  /**
   * Silent Look-Before-You-Speak canvas inspection:
   * Evaluates ink on the easel or floor canvas via User-Taught Prototypes + CLIP Zero-Shot + Local Vision MLP,
   * updates `miWorldModel.setDrawingPerception` and `doodleTeachPrompt`, and returns the exact result
   * without speaking on its own so `actionRunner` can craft a single unified spoken reply.
   */
  public async inspectCanvasSilently(canvas: CanvasTarget): Promise<{
    hasInk: boolean;
    label: string | null;
    confidence: number;
    source: 'taught' | 'clip' | 'local' | null;
  }> {
    const bridge = worldStore.canvases[canvas];
    if (!bridge) {
      const existing = miWorldModel.getDrawingPerception(canvas);
      const hasUrl = Boolean(
        canvas === 'easel' ? worldStore.getState().easelDataUrl : worldStore.getState().floorDataUrl,
      );
      return {
        hasInk: hasUrl || Boolean(existing),
        label: existing?.label ?? null,
        confidence: existing?.confidence ?? 0,
        source: existing ? (existing.taught ? 'taught' : 'local') : null,
      };
    }

    const canvasEl = bridge.getCanvasElement();
    const recentStrokes = bridge.getRecentUserStrokes();
    const extracted = extractCanvasVisualFeatures(canvasEl, recentStrokes);
    if (!extracted.hasInk) {
      miWorldModel.setDrawingPerception(canvas, null);
      return { hasInk: false, label: null, confidence: 0, source: null };
    }

    let visualVector: Float32Array;
    let clipScores: Array<{ label: string; score: number }> | undefined;
    if (onnxSenses.isEyesReady()) {
      const candidateSet = new Set<string>([
        ...CLIP_OPEN_VOCAB_CONCEPTS,
        ...this.vision.taughtPrototypes.map((p) => p.label),
      ]);
      // Single CLIP pass returns BOTH real L2-normalized image_embeds AND zero-shot scores!
      const zs = await onnxSenses.scoreClipSketch(
        extracted.rgba224,
        Array.from(candidateSet),
        extracted.grid20x20,
        extracted.geom8,
      );
      visualVector = zs.vector;
      if (zs.scores.length > 0) {
        clipScores = zs.scores;
      }
    } else {
      const imgRes = await onnxSenses.embedImage(
        extracted.rgba224,
        extracted.grid20x20,
        extracted.geom8,
      );
      visualVector = imgRes.vector;
    }
    const fused = buildFusedVisualFeature(visualVector, extracted.grid20x20, extracted.geom8);

    const pred = this.vision.predictHybrid(
      fused,
      visualVector,
      clipScores,
      onnxSenses.getActiveEyesEncoderId(),
    );
    this.visionLastGuess = `${pred.label} (${Math.round(pred.confidence * 100)}%)`;
    this.lastClipSceneVec.set(visualVector);
    miWorldModel.setDrawingPerception(
      canvas,
      pred.label,
      pred.confidence,
      pred.source === 'taught',
    );
    worldStore.setDoodleTeachPrompt({
      canvas,
      guess: pred.label,
      confidence: pred.confidence,
      strokes: extracted.normalizedStrokes,
      fusedFeature: Array.from(fused),
      clipEmbedding512: Array.from(visualVector),
      source: pred.source,
      thumbnailDataUrl: extracted.thumbnailDataUrl,
    });
    miMindStream.pulseInput('eyes');
    this.applyActiveInferenceObservation({
      target: canvas === 'floor' ? 'ground' : 'easel',
      embedding: visualVector,
      confidence: pred.confidence,
      label: pred.label,
      encoderId: onnxSenses.getActiveEyesEncoderId(),
      allowAutonomousBeat: false,
    });
    if (onnxSenses.isUnifiedReady()) {
      void miWorldModel.getCrossModalMemoryCandidates(2).then((candidates) => {
        const crossMatches = matchCrossModalMemories(visualVector, candidates, 3, 0.22);
        onnxSenses.setLastCrossModalMatches(crossMatches);
      });
    }
    this.emit();

    return {
      hasInk: true,
      label: pred.label,
      confidence: pred.confidence,
      source: pred.source,
    };
  }

  /**
   * 3-Tier Local + CLIP Open-Vocabulary Doodle Inspection:
   *  Priority 1: User-Taught Prototypes in IndexedDB
   *  Priority 2: CLIP ViT-B/32 Zero-Shot (`"a minimalist black and white line drawing of a {label}"`)
   *  Priority 3: Local Vision MLP Classifier (25 built-in concepts)
   * ALWAYS keeps the permanent "Teach Mi" bar populated so the user can confirm or correct any guess!
   */
  public async inspectAndReactToDoodle(
    canvas: CanvasTarget,
    explicitShow = false,
  ): Promise<void> {
    const bridge = worldStore.canvases[canvas];
    if (!bridge) return;
    const canvasEl = bridge.getCanvasElement();
    const recentStrokes = bridge.getRecentUserStrokes();
    const extracted = extractCanvasVisualFeatures(canvasEl, recentStrokes);
    if (!extracted.hasInk) return;

    // 1. Single CLIP pass returns BOTH real L2-normalized image_embeds AND open-vocabulary sketch scores
    let visualVector: Float32Array;
    let clipScores: Array<{ label: string; score: number }> | undefined;
    if (onnxSenses.isEyesReady()) {
      const candidateSet = new Set<string>([
        ...CLIP_OPEN_VOCAB_CONCEPTS,
        ...this.vision.taughtPrototypes.map((p) => p.label),
      ]);
      const zs = await onnxSenses.scoreClipSketch(
        extracted.rgba224,
        Array.from(candidateSet),
        extracted.grid20x20,
        extracted.geom8,
      );
      visualVector = zs.vector;
      if (zs.scores.length > 0) {
        clipScores = zs.scores;
      }
    } else {
      const imgRes = await onnxSenses.embedImage(
        extracted.rgba224,
        extracted.grid20x20,
        extracted.geom8,
      );
      visualVector = imgRes.vector;
    }
    const fused = buildFusedVisualFeature(visualVector, extracted.grid20x20, extracted.geom8);

    // 2. Fuse via 3-tier priority (User-Taught -> CLIP Zero-Shot -> Local MLP)
    const pred = this.vision.predictHybrid(
      fused,
      visualVector,
      clipScores,
      onnxSenses.getActiveEyesEncoderId(),
    );
    this.visionLastGuess = `${pred.label} (${Math.round(pred.confidence * 100)}%)`;
    this.lastClipSceneVec.set(visualVector);
    miWorldModel.setDrawingPerception(
      canvas,
      pred.label,
      pred.confidence,
      pred.source === 'taught',
    );
    miWorldModel.recordEvent(
      `User ${explicitShow ? 'showed' : 'drew'} a sketch on the ${canvas} (Mi guessed "${pred.label}" at ${Math.round(pred.confidence * 100)}%)`,
      'drawing',
    );

    // Run Tier B2 World-Cognitive + Tier B3 Episodic pass with the freshly seen real visual embedding!
    this.worldCognitive.forward(
      visualVector,
      this.semanticEars.lastState256,
      miWorldModel.encodeEgocentricVector96(),
      this.buildDrives32(),
    );
    this.episodicMemory.forward(
      this.semanticEars.lastMemKey256,
      this.worldCognitive.lastHidden256,
    );
    this.applyActiveInferenceObservation({
      target: canvas === 'floor' ? 'ground' : 'easel',
      embedding: visualVector,
      confidence: pred.confidence,
      label: pred.label,
      encoderId: onnxSenses.getActiveEyesEncoderId(),
      allowAutonomousBeat: false,
    });
    if (onnxSenses.isUnifiedReady()) {
      void miWorldModel.getCrossModalMemoryCandidates(2).then((candidates) => {
        const crossMatches = matchCrossModalMemories(visualVector, candidates, 3, 0.22);
        onnxSenses.setLastCrossModalMatches(crossMatches);
      });
    }
    this.emit();

    const snap = miBrainRuntime.getUiSnapshot();
    const emo = snap.dominantEmotion;
    const mood: CompanionMood = emotionToCompanionMood(emo);
    const pct = Math.round(pred.confidence * 100);

    const article = /^(?:[aeio]|u(?!ni|se|ti|ke))/i.test(pred.label.trim()) ? 'an' : 'a';
    let line: string;
    if (pred.source === 'taught' && pred.confidence >= 0.62) {
      line = `oh!! i recognize that—it’s the ${pred.label} you taught me!`;
    } else if (pred.confidence >= 0.68) {
      if (emo === 'shy' || emo === 'bashful_flustered') {
        line = `u-um... is that a little ${pred.label}? it’s really cute...`;
      } else if (emo === 'mischievous' || emo === 'smug') {
        line = `ooh, easy! that’s totally ${article} ${pred.label}, right?`;
      } else {
        line = `wait... is that a little ${pred.label}?! (${pct}% sure!)`;
      }
    } else if (pred.confidence >= 0.42) {
      line = `hmm... squinting at it... is that ${article} ${pred.label}? tell me if i’m wrong!`;
    } else {
      line = `hmm... maybe ${article} ${pred.label}? i’m not totally sure—teach me what it is below!`;
    }

    // ALWAYS set the permanent "Teach Mi" prompt bar — NEVER hide it on high confidence!
    worldStore.setDoodleTeachPrompt({
      canvas,
      guess: pred.label,
      confidence: pred.confidence,
      strokes: extracted.normalizedStrokes,
      fusedFeature: Array.from(fused),
      clipEmbedding512: Array.from(visualVector),
      source: pred.source,
      thumbnailDataUrl: extracted.thumbnailDataUrl,
    });

    if (explicitShow) {
      worldStore.addTranscript('companion', line, pred.confidence >= 0.6 ? 'happy' : 'curious', {
        tier: 'mi_brain',
        actionSummary: `local vision (${pred.source}) · ${pred.label} ${pct}%`,
      });
    }

    if (this.executeBeat && !this.isRunnerBusy?.()) {
      await this.executeBeat({
        mood: pred.confidence >= 0.62 ? mood : 'curious',
        steps: [
          { type: 'move_to', target: canvas },
          { type: 'look_at', target: canvas === 'floor' ? 'scan_floor' : 'easel', ms: 650 },
          {
            type: 'emote',
            emotion: pred.confidence >= 0.62 ? 'happy' : 'curious',
            gesture: pred.confidence >= 0.62 ? 'hop' : 'tilt',
          },
          { type: 'speak', text: line, emotion: pred.confidence >= 0.62 ? mood : 'curious' },
        ],
      });
    } else {
      worldStore.speakReaction({
        text: line,
        mood: pred.confidence >= 0.62 ? mood : 'curious',
        gesture: pred.confidence >= 0.62 ? 'hop' : 'tilt',
      });
    }
  }

  /**
   * Confirms Mi's current guess from the permanent "Teach Mi" pill bar (`✓ Yes`).
   */
  public confirmCurrentDoodleGuess(): TaughtDoodlePrototype | null {
    const prompt = worldStore.getState().doodleTeachPrompt;
    if (!prompt || !prompt.guess) return null;
    return this.teachDoodleConcept(
      prompt.guess,
      prompt.fusedFeature,
      prompt.strokes,
      prompt.thumbnailDataUrl,
      prompt.clipEmbedding512,
      prompt.canvas,
      true,
    );
  }

  /**
   * Teaches Mi the currently drawn canvas directly by label (works from DrawToolbar, InputDock, or chat).
   */
  public async teachCurrentCanvasByLabel(
    label: string,
    canvas?: CanvasTarget,
  ): Promise<TaughtDoodlePrototype | null> {
    const st = worldStore.getState();
    const prompt = st.doodleTeachPrompt;
    const preferredFromLast: CanvasTarget =
      st.lastActiveCanvas === 'easel' ? 'easel' : 'floor';
    const target: CanvasTarget =
      canvas ??
      (preferredFromLast === 'easel' && st.easelDataUrl
        ? 'easel'
        : preferredFromLast === 'floor' && st.floorDataUrl
          ? 'floor'
          : prompt?.canvas ??
            (st.floorDataUrl ? 'floor' : st.easelDataUrl ? 'easel' : st.activeCanvas));
    worldStore.setLastActiveCanvas(target);

    if (prompt && prompt.canvas === target && prompt.fusedFeature.length === VISION_FUSED_DIM) {
      return this.teachDoodleConcept(
        label,
        prompt.fusedFeature,
        prompt.strokes,
        prompt.thumbnailDataUrl,
        prompt.clipEmbedding512,
        target,
        false,
      );
    }

    const bridge = worldStore.canvases[target];
    if (!bridge) return null;
    const extracted = extractCanvasVisualFeatures(
      bridge.getCanvasElement(),
      bridge.getRecentUserStrokes(),
    );
    if (!extracted.hasInk) return null;

    const imgRes = await onnxSenses.embedImage(
      extracted.rgba224,
      extracted.grid20x20,
      extracted.geom8,
    );
    const fused = buildFusedVisualFeature(imgRes.vector, extracted.grid20x20, extracted.geom8);

    return this.teachDoodleConcept(
      label,
      Array.from(fused),
      extracted.normalizedStrokes,
      extracted.thumbnailDataUrl,
      Array.from(imgRes.vector),
      target,
      false,
    );
  }

  /**
   * Teaches Mi what she currently sees through her first-person `miEyeCamera` POV frame:
   * Captures the latest 224x224 RGBA frame, embeds it via Native Slot 2 (`EmbeddingGemma 2`, 768d)
   * (or deterministic 768d fallback on Web Preview), stores it as a User-Taught Visual Prototype
   * in IndexedDB (`taught_drawings`), logs to Episodic Diary + Concept Graph, and calls
   * `miActiveInference.recordExpectationConfirmed` so Surprise settles immediately.
   */
  public async teachCurrentViewByLabel(
    label: string,
  ): Promise<TaughtDoodlePrototype | null> {
    const cleanLabel = label.trim().toLowerCase();
    if (!cleanLabel) return null;

    let rgba = miFirstPersonVision.getLatestFrameRgba();
    if (!rgba) {
      await miFirstPersonVision.requestImmediateGlanceAsync('teach_current_view', 550);
      rgba = miFirstPersonVision.getLatestFrameRgba();
    }

    // Fallback warm-paper frame if headless / software WebGL hasn't produced its first POV frame yet
    const frame224 =
      rgba && rgba.length === 224 * 224 * 4
        ? new Uint8ClampedArray(rgba)
        : (() => {
            const buf = new Uint8ClampedArray(224 * 224 * 4);
            for (let i = 0; i < buf.length; i += 4) {
              buf[i] = 248;
              buf[i + 1] = 246;
              buf[i + 2] = 240;
              buf[i + 3] = 255;
            }
            return buf;
          })();

    let thumbnailDataUrl: string | null = null;
    if (typeof document !== 'undefined') {
      try {
        const srcCanvas = document.createElement('canvas');
        srcCanvas.width = 224;
        srcCanvas.height = 224;
        const sctx = srcCanvas.getContext('2d');
        if (sctx) {
          const imgData = sctx.createImageData(224, 224);
          imgData.data.set(frame224);
          sctx.putImageData(imgData, 0, 0);

          const thumb = document.createElement('canvas');
          thumb.width = 96;
          thumb.height = 96;
          const tctx = thumb.getContext('2d');
          if (tctx) {
            tctx.drawImage(srcCanvas, 0, 0, 96, 96);
            thumbnailDataUrl = thumb.toDataURL('image/jpeg', 0.72);
          }
        }
      } catch {
        thumbnailDataUrl = null;
      }
    }

    const emptyGrid = new Float32Array(400);
    const emptyGeom = new Float32Array(8);
    const imgRes = await onnxSenses.embedImage(frame224, emptyGrid, emptyGeom);
    const fused = buildFusedVisualFeature(imgRes.vector, emptyGrid, emptyGeom);

    const proto = this.teachDoodleConcept(
      cleanLabel,
      Array.from(fused),
      [],
      thumbnailDataUrl,
      Array.from(imgRes.vector),
      'floor',
      false,
    );

    const focusTarget =
      miFirstPersonVision.getSnapshot().primaryFocus?.canonicalName ?? 'current view';
    miActiveInference.recordExpectationConfirmed(
      canonicalizeSurpriseTarget(focusTarget),
      imgRes.vector,
      onnxSenses.getActiveEyesEncoderId(),
      proto.label,
    );
    worldStore.addDiaryEntry(
      `learned what "${proto.label}" looks like from my eyes.`,
      'happy',
    );
    miMindStream.pushThought(
      'MEM',
      `Taught current POV view as "${proto.label}" (${imgRes.vector.length}d · ${imgRes.backend})`,
      'teach_view',
    );
    miFirstPersonVision.requestImmediateGlance('taught_current_view');
    return proto;
  }

  /**
   * True Few-Shot Visual + Semantic + World-Cognitive Teaching:
   * Updates Neural Eyes, Sketch Hand, Semantic Ears MoE (~1.65M), World-Cognitive MoE (~1.85M),
   * World Model, and persists to IndexedDB (`mi_world_brain_db`).
   * Keeps the Teach Mi prompt alive with the confirmed label so the user can always re-label!
   */
  public teachDoodleConcept(
    label: string,
    fusedFeature: number[],
    strokes: [number, number][][],
    thumbnailDataUrl: string | null = null,
    clipEmbedding512?: number[],
    canvas?: CanvasTarget,
    wasConfirmation = false,
  ): TaughtDoodlePrototype {
    const cleanLabel = label.trim().toLowerCase() || 'doodle';
    const fused = Float32Array.from(fusedFeature);
    const clipVec =
      clipEmbedding512 && clipEmbedding512.length === EYES_EMBED_DIM
        ? Float32Array.from(clipEmbedding512)
        : fused.slice(0, EYES_EMBED_DIM);

    const proto = this.vision.teachConcept(
      cleanLabel,
      fused,
      strokes,
      thumbnailDataUrl,
      clipVec,
      onnxSenses.getActiveEyesEncoderId(),
    );
    if (strokes.length > 0) {
      this.sketch.learnUserConcept(cleanLabel, strokes);
    }

    // Fast Bayesian expectation confirmation (0.55 / 0.45) in Active Inference
    miActiveInference.recordExpectationConfirmed(
      canvas === 'floor' ? 'ground' : 'easel',
      clipVec,
      onnxSenses.getActiveEyesEncoderId(),
      proto.label,
    );

    // Online training step on Tier B1 (~3.62M Semantic Ears), Tier B2 (~4.33M World-Cognitive) & Tier B3 (~1.09M Episodic)
    const labelEmb = computeFallbackTextEmbedding(`drawing sketch of a ${proto.label}`);
    const protoSlotIdx = Math.max(0, this.vision.conceptLabels.indexOf(proto.label));
    this.semanticEars.trainOnline({
      embed1024: labelEmb,
      context64: this.buildSemanticContext64(),
      targetConceptIdx: protoSlotIdx % SEMANTIC_CONCEPT_DIM,
      targetValence: 0.65,
      lr: 0.028,
    });
    this.worldCognitive.trainOnline({
      clip768: clipVec,
      semantic256: this.semanticEars.lastState256,
      world96: miWorldModel.encodeEgocentricVector96(),
      drives32: this.buildDrives32(),
      targetObjectIdx: (canvas === 'easel' ? 1 : 0) % WORLD_COG_ATTN_DIM,
      reward: 1,
      lr: 0.025,
    });
    this.episodicMemory.trainOnline({
      semanticKey256: this.semanticEars.lastMemKey256,
      worldState256: this.worldCognitive.lastHidden256,
      topicLabel: `drawing ${proto.label}`,
      affinityTarget: 0.88,
      recallSalience: 0.94,
      lr: 0.026,
    });

    const activeTarget: CanvasTarget =
      canvas ?? worldStore.getState().doodleTeachPrompt?.canvas ?? worldStore.getState().activeCanvas;
    miWorldModel.setDrawingPerception(activeTarget, proto.label, 0.99, true);
    miWorldModel.recordEvent(
      `User taught Mi that the ${activeTarget} drawing is a "${proto.label}"`,
      'teaching',
    );

    this.visionLastGuess = `learned "${proto.label}"`;

    // Keep the Teach Mi prompt updated rather than deleting it, so the bar never unexpectedly vanishes!
    worldStore.setDoodleTeachPrompt({
      canvas: activeTarget,
      guess: proto.label,
      confidence: 0.99,
      strokes,
      fusedFeature,
      clipEmbedding512: Array.from(clipVec),
      source: 'taught',
      thumbnailDataUrl,
    });

    worldStore.addMemory(`user taught Mi what a "${proto.label}" doodle looks like`, 'fact');
    const reactionText = wasConfirmation
      ? `yay!! i got it right—a ${proto.label}! saving that in my memory!`
      : `...oh. a ${proto.label}. okay, i’ll remember that.`;
    worldStore.speakReaction({
      text: reactionText,
      mood: 'happy',
      gesture: 'hop',
      hearts: true,
    });

    this.persistTaughtDrawingsToIdb();
    // Flush dirty B1/B2/B3 tiers immediately after an explicit Teach event!
    this.bumpRevision(true, ['B1', 'B2', 'B3'], true);
    return proto;
  }

  public renameTaughtDoodle(id: string, newLabel: string): void {
    const existing = this.vision.taughtPrototypes.find((p) => p.id === id);
    if (!existing) return;
    const oldLabel = existing.label;
    this.vision.renameTaughtPrototype(id, newLabel);
    this.sketch.renameLearnedConcept(oldLabel, newLabel);
    this.persistTaughtDrawingsToIdb();
    this.bumpRevision(true);
  }

  public deleteTaughtDoodle(id: string): void {
    const existing = this.vision.taughtPrototypes.find((p) => p.id === id);
    this.vision.deleteTaughtPrototype(id);
    if (existing) {
      this.sketch.deleteLearnedConcept(existing.label);
    }
    this.persistTaughtDrawingsToIdb();
    this.bumpRevision(true);
  }

  public retrainVisionFromPrototypes(): void {
    this.vision.retrainFromPrototypes();
    this.bumpRevision(true);
  }

  /**
   * "Train Brain on Taught Memories" button in `Notes -> Taught`:
   * Runs online gradient + Hebbian updates across Vision, Semantic Ears (~1.65M),
   * and World-Cognitive (~1.85M) using all taught drawings and world nicknames/facts!
   */
  public trainOnAllTaughtMemories(): { stepsRun: number; avgLoss: number } {
    this.vision.retrainFromPrototypes();
    let totalLoss = 0;
    let stepsRun = 0;
    const ctx64 = this.buildSemanticContext64();
    const world96 = miWorldModel.encodeEgocentricVector96();
    const drives32 = this.buildDrives32();

    for (const proto of this.vision.taughtPrototypes) {
      const emb = computeFallbackTextEmbedding(`drawing sketch of a ${proto.label}`);
      const rawClip = proto.clipEmbedding ?? proto.clipEmbedding512;
      const clipVec =
        rawClip && rawClip.length === EYES_EMBED_DIM
          ? Float32Array.from(rawClip)
          : Float32Array.from(proto.fusedFeature.slice(0, EYES_EMBED_DIM));
      const protoSlotIdx = Math.max(0, this.vision.conceptLabels.indexOf(proto.label));
      for (let ep = 0; ep < 2; ep++) {
        totalLoss += this.semanticEars.trainOnline({
          embed1024: emb,
          context64: ctx64,
          targetConceptIdx: protoSlotIdx % SEMANTIC_CONCEPT_DIM,
          targetValence: 0.6,
          lr: 0.025,
        });
        totalLoss += this.worldCognitive.trainOnline({
          clip768: clipVec,
          semantic256: this.semanticEars.lastState256,
          world96,
          drives32,
          targetObjectIdx: protoSlotIdx % WORLD_COG_ATTN_DIM,
          reward: 1,
          lr: 0.022,
        });
        totalLoss += this.episodicMemory.trainOnline({
          semanticKey256: this.semanticEars.lastMemKey256,
          worldState256: this.worldCognitive.lastHidden256,
          topicLabel: proto.label,
          affinityTarget: 0.82,
          recallSalience: 0.9,
          lr: 0.022,
        });
        stepsRun += 3;
      }
    }

    const mems = miWorldModel.getTaughtMemories();
    for (let i = 0; i < mems.length; i++) {
      const mem = mems[i];
      const rawEmb = mem.embedding1024 ?? mem.embedding768;
      const emb =
        rawEmb && rawEmb.length === EARS_EMBED_DIM
          ? rawEmb instanceof Float32Array
            ? rawEmb
            : Float32Array.from(rawEmb)
          : computeFallbackTextEmbedding(`${mem.label} ${mem.text}`);
      totalLoss += this.semanticEars.trainOnline({
        embed1024: emb,
        context64: ctx64,
        targetConceptIdx: (32 + i) % SEMANTIC_CONCEPT_DIM,
        targetValence: 0.45,
        lr: 0.022,
      });
      totalLoss += this.episodicMemory.trainOnline({
        semanticKey256: this.semanticEars.lastMemKey256,
        worldState256: this.worldCognitive.lastHidden256,
        topicLabel: mem.label,
        affinityTarget: 0.72,
        recallSalience: 0.85,
        lr: 0.02,
      });
      stepsRun += 2;
    }

    if (stepsRun === 0) {
      totalLoss += this.worldCognitive.trainOnline({
        clip768: this.lastClipSceneVec,
        semantic256: this.semanticEars.lastState256,
        world96,
        drives32,
        targetObjectIdx: 0,
        reward: 0.5,
        lr: 0.015,
      });
      totalLoss += this.episodicMemory.trainOnline({
        semanticKey256: this.semanticEars.lastMemKey256,
        worldState256: this.worldCognitive.lastHidden256,
        topicLabel: 'paper world',
        affinityTarget: 0.5,
        recallSalience: 0.65,
        lr: 0.015,
      });
      stepsRun = 2;
    }

    this.bumpRevision(true);
    return {
      stepsRun,
      avgLoss: Number((totalLoss / Math.max(1, stepsRun)).toFixed(4)),
    };
  }

  // =========================================================================
  // 2. 3-Tier Neural Sketch Hand Execution (Taught -> 25+ Built-in -> Honest Unknown)
  // =========================================================================

  public pickSketchConceptFromText(text: string): string {
    const match = this.sketch.resolveConceptMatch(text);
    if (match.matched) return match.concept;
    const all = this.sketch.getAvailableConcepts();
    return all[Math.floor(Math.random() * all.length)] ?? 'star';
  }

  /**
   * Executes a user "draw a [thing]" request using the exact 3-tier pipeline:
   *  - Priority 1: User-taught sketches (draws Mi's learned strokes)
   *  - Priority 2: 25+ built-in procedural shapes + semantic synonyms
   *  - Priority 3: Honest unknown -> confused/curious expression + tentative `?` squiggle +
   *    "hmm, I don't know how to draw a [word] yet... draw one and teach me?"
   */
  public buildSketchResponseForRequest(
    requestedText: string,
    targetCanvas?: CanvasTarget,
    queryVec?: Float32Array,
  ): { response: CompanionResponse; matched: boolean; concept: string; source: 'taught' | 'builtin' | 'unknown' } {
    const snap = miBrainRuntime.getUiSnapshot();
    const canvas: CanvasTarget = targetCanvas ?? 'floor';

    // If user asked to "draw something" generically, pick a fun known concept
    if (requestedText.trim().toLowerCase() === 'something') {
      const all = this.sketch.getAvailableConcepts();
      const chosen = all[Math.floor(Math.random() * all.length)] ?? 'star';
      return {
        response: this.buildOfflineSketchResponse(chosen, canvas),
        matched: true,
        concept: chosen,
        source: 'builtin',
      };
    }

    const match = this.sketch.resolveConceptMatch(requestedText, queryVec);

    if (!match.matched) {
      const tentativeOps = this.sketch.generateTentativeUnknownOps(
        snap.dominantEmotion,
        snap.affective4D,
        snap.ouNoise,
      );
      this.sketchLastConcept = `? (${match.requested})`;
      miWorldModel.recordEvent(
        `User asked Mi to draw "${match.requested}", which Mi doesn't know how to draw yet`,
        'drawing',
      );
      this.emit();

      const reqArticle = /^(?:[aeio]|u(?!ni|se|ti|ke))/i.test(match.requested.trim()) ? 'an' : 'a';
      return {
        matched: false,
        concept: match.requested,
        source: 'unknown',
        response: {
          mood: 'confused',
          steps: [
            { type: 'emote', emotion: 'confused', gesture: 'tilt' },
            {
              type: 'speak',
              text: `hmm, i don't know how to draw ${reqArticle} ${match.requested} yet... draw one and teach me?`,
              emotion: 'curious',
            },
            { type: 'move_to', target: canvas },
            { type: 'draw', canvas, operations: tentativeOps },
          ],
        },
      };
    }

    const generated = this.sketch.generateSketchOperations(
      match.concept,
      snap.dominantEmotion,
      snap.affective4D,
      snap.ouNoise,
    );
    this.sketchLastConcept = generated.concept;
    miWorldModel.setDrawingPerception(canvas, generated.concept, 0.95, match.source === 'taught');
    miWorldModel.recordEvent(
      `Mi drew a ${generated.concept} on the ${canvas} (${match.source})`,
      'drawing',
    );
    this.emit();

    const mood = emotionToCompanionMood(snap.dominantEmotion);
    const speakText =
      match.source === 'taught'
        ? `okay!! drawing the ${generated.concept} you taught me!`
        : snap.dominantEmotion === 'shy' || snap.dominantEmotion === 'bashful_flustered'
          ? `u-um... i’ll draw a tiny ${generated.concept} for you...`
          : snap.dominantEmotion === 'mischievous' || snap.dominantEmotion === 'smug'
            ? `heh, watch this ${generated.concept}! adding a cheeky sparkle too.`
            : `okay! drawing a little ${generated.concept} on the ${canvas}.`;

    return {
      matched: true,
      concept: generated.concept,
      source: match.source,
      response: {
        mood,
        steps: [
          { type: 'speak', text: speakText, emotion: mood },
          { type: 'move_to', target: canvas },
          { type: 'draw', canvas, operations: generated.operations },
          { type: 'emote', emotion: 'happy', gesture: 'hop' },
        ],
      },
    };
  }

  public buildOfflineSketchResponse(
    concept?: string,
    targetCanvas?: CanvasTarget,
  ): CompanionResponse {
    const snap = miBrainRuntime.getUiSnapshot();
    const chosenConcept =
      concept ||
      BUILTIN_DOODLE_CONCEPTS[Math.floor(Math.random() * BUILTIN_DOODLE_CONCEPTS.length)];
    const canvas: CanvasTarget = targetCanvas ?? (Math.random() < 0.55 ? 'floor' : 'easel');
    const generated = this.sketch.generateSketchOperations(
      chosenConcept,
      snap.dominantEmotion,
      snap.affective4D,
      snap.ouNoise,
    );
    this.sketchLastConcept = generated.concept;
    miWorldModel.setDrawingPerception(canvas, generated.concept, 0.95, false);
    this.emit();

    const mood = emotionToCompanionMood(snap.dominantEmotion);
    const speakText =
      snap.dominantEmotion === 'shy' || snap.dominantEmotion === 'bashful_flustered'
        ? `u-um... i drew a tiny ${generated.concept} in the corner...`
        : snap.dominantEmotion === 'mischievous' || snap.dominantEmotion === 'smug'
          ? `heh, watch this ${generated.concept}! added a cheeky sparkle too.`
          : `okay! here’s a little ${generated.concept} for you.`;

    return {
      mood,
      steps: [
        { type: 'move_to', target: canvas },
        { type: 'draw', canvas, operations: generated.operations },
        { type: 'emote', emotion: mood, gesture: 'hop' },
        { type: 'speak', text: speakText, emotion: mood },
      ],
    };
  }

  private buildSpontaneousDoodleResponse(): CompanionResponse | null {
    const snap = miBrainRuntime.getUiSnapshot();
    const all = this.sketch.getAvailableConcepts();
    const concept = all[Math.floor(Math.random() * all.length)] ?? 'star';
    const canvas: CanvasTarget = Math.random() < 0.6 ? 'floor' : 'easel';
    const generated = this.sketch.generateSketchOperations(
      concept,
      snap.dominantEmotion,
      snap.affective4D,
      snap.ouNoise,
      {
        cx: 0.25 + Math.random() * 0.5,
        cy: 0.25 + Math.random() * 0.5,
        scale: 0.28 + Math.random() * 0.16,
      },
    );
    this.sketchLastConcept = generated.concept;
    this.emit();
    const mood = emotionToCompanionMood(snap.dominantEmotion);
    return {
      mood,
      steps: [
        { type: 'move_to', target: canvas },
        { type: 'draw', canvas, operations: generated.operations },
        { type: 'speak', text: `...felt like doodling a little ${generated.concept}.`, emotion: mood },
      ],
    };
  }

  public async triggerTestSketchNow(concept?: string): Promise<void> {
    if (!this.executeBeat) return;
    const response = this.buildOfflineSketchResponse(concept, 'floor');
    await this.executeBeat(response);
  }

  // =========================================================================
  // 3. Offline Neural Tic-Tac-Toe Auto-Play (0 Cloud LLM calls)
  // =========================================================================

  public async playOfflineTicTacToeTurn(
    canvas: CanvasTarget = 'floor',
    stampIfNeeded = true,
  ): Promise<CompanionResponse | null> {
    const bridge = worldStore.canvases[canvas];
    if (!bridge) return null;

    if (stampIfNeeded && bridge.getLastStamp() !== 'grid') {
      bridge.applyStamp('grid');
      this.resetTicTacToeSession(canvas);
    }

    if (this.tttGameOver[canvas]) {
      const checkBoard = readTicTacToeBoardFromCanvas(
        bridge.getCanvasElement(),
        this.tttMiOCells[canvas],
      );
      if (checkBoard.every((c) => c === 'empty')) {
        this.resetTicTacToeSession(canvas);
      } else {
        return null;
      }
    }

    const board: CellMark[] = readTicTacToeBoardFromCanvas(
      bridge.getCanvasElement(),
      this.tttMiOCells[canvas],
    );
    const snap = miBrainRuntime.getUiSnapshot();
    const mischief = clamp(snap.affective4D.mischief, 0, 1);

    const preWinner = checkTicTacToeWinner(board);
    if (preWinner) {
      this.tttGameOver[canvas] = true;
      this.game.learnFromGameOutcome(this.tttTrace[canvas], preWinner);
      this.bumpRevision(true);
      const line =
        preWinner === 'X'
          ? 'whoa—you got three in a row! okay, i’m studying how you beat me...'
          : preWinner === 'O'
            ? 'yay!! i got three O’s in a row!'
            : 'a tie! we’re evenly matched—want a rematch?';
      const resp: CompanionResponse = {
        mood: preWinner === 'O' ? 'happy' : 'surprised',
        steps: [
          { type: 'move_to', target: canvas },
          {
            type: 'emote',
            emotion: preWinner === 'O' ? 'happy' : 'surprised',
            gesture: preWinner === 'O' ? 'hop' : 'tilt',
          },
          { type: 'speak', text: line, emotion: preWinner === 'O' ? 'happy' : 'surprised' },
        ],
      };
      if (this.executeBeat && !this.isRunnerBusy?.()) {
        await this.executeBeat(resp);
      }
      return resp;
    }

    const xCount = board.filter((c) => c === 'X').length;
    const oCount = board.filter((c) => c === 'O').length;
    if (!stampIfNeeded && xCount <= oCount) {
      return null;
    }

    const decision = this.game.chooseMove(board, mischief, true);
    this.emit();

    if (decision.cheatOutside) {
      this.tttCheatedRecently = true;
      const ops = this.sketch.generateTicTacToeMarkOps(
        0,
        'O',
        snap.affective4D,
        snap.ouNoise,
        true,
      );
      const resp: CompanionResponse = {
        mood: 'smug',
        steps: [
          { type: 'move_to', target: canvas },
          { type: 'look_at', target: canvas === 'floor' ? 'scan_floor' : 'easel', ms: 420 },
          { type: 'draw', canvas, operations: ops },
          { type: 'emote', emotion: 'smug', gesture: 'hop' },
          {
            type: 'speak',
            text: 'hehe... the box was getting crowded so i drew my O outside! that still counts, right?',
            emotion: 'smug',
          },
        ],
      };
      this.bumpRevision(true);
      if (this.executeBeat && !this.isRunnerBusy?.()) {
        await this.executeBeat(resp);
      }
      return resp;
    }

    if (decision.cellIndex < 0) return null;

    this.tttTrace[canvas].push({
      board: [...board],
      chosenCell: decision.cellIndex,
      mischief,
    });
    this.tttMiOCells[canvas].add(decision.cellIndex);
    board[decision.cellIndex] = 'O';

    const ops = this.sketch.generateTicTacToeMarkOps(
      decision.cellIndex,
      'O',
      snap.affective4D,
      snap.ouNoise,
      false,
    );

    const postWinner = checkTicTacToeWinner(board);
    let line = 'hmm... i’ll put my O right here! your turn.';
    let mood: CompanionMood = 'focused';
    let gesture: 'hop' | 'tilt' = 'tilt';

    if (postWinner) {
      this.tttGameOver[canvas] = true;
      this.game.learnFromGameOutcome(this.tttTrace[canvas], postWinner);
      this.bumpRevision(true);
      if (postWinner === 'O') {
        line = 'hehe!! three O’s in a row—i won that round!';
        mood = 'happy';
        gesture = 'hop';
      } else if (postWinner === 'draw') {
        line = 'ooh, a draw! good game—stamp a fresh grid whenever you want another!';
        mood = 'curious';
      }
    } else if (decision.predictedValue > 0.35) {
      line = 'heh, i like this square. your move!';
      mood = 'smug';
    } else if (decision.predictedValue < -0.25) {
      line = 'uh oh... blocking you right here! don’t go easy on me.';
      mood = 'curious';
    }

    const resp: CompanionResponse = {
      mood,
      steps: [
        { type: 'move_to', target: canvas },
        { type: 'look_at', target: canvas === 'floor' ? 'scan_floor' : 'easel', ms: 420 },
        { type: 'draw', canvas, operations: ops },
        { type: 'emote', emotion: mood, gesture },
        { type: 'speak', text: line, emotion: mood },
      ],
    };

    if (this.executeBeat && !this.isRunnerBusy?.()) {
      await this.executeBeat(resp);
    }
    return resp;
  }

  public recordRuleScoldIfRelevant(): boolean {
    if (!this.tttCheatedRecently && this.game.stats.cheatedCount === 0) return false;
    this.tttCheatedRecently = false;
    this.game.recordRuleScold();
    this.bumpRevision(true);
    return true;
  }

  // =========================================================================
  // 4. Online Ears Language Teaching
  // =========================================================================

  public async teachEarsPhrase(
    phrase: string,
    targetIntent: EarsIntentId,
  ): Promise<LearnedSlangPrototype> {
    const emb = await onnxSenses.embedText(phrase);
    const proto = this.ears.teachPhrase(phrase, emb.vector, targetIntent, emb.backend);
    this.processSemanticMessage(emb.vector, targetIntent, 0.4, true);
    this.bumpRevision(true);
    return proto;
  }

  public removeLearnedSlang(id: string): void {
    this.ears.removeTaughtPhrase(id);
    this.bumpRevision(true);
  }

  // =========================================================================
  // 5. Unified Neural Lab Layer Inspector & Editor (ALL Brains including ~3.5M Dense!)
  // =========================================================================

  public getAllLayers(): ReadonlyArray<UnifiedLayerDescriptor> {
    return UNIFIED_NEURAL_LAYERS;
  }

  public getLayerDescriptor(layerId: string): UnifiedLayerDescriptor | null {
    return UNIFIED_LAYER_MAP[layerId] ?? null;
  }

  public getLayerSlice(layerId: string): Float32Array | null {
    const desc = UNIFIED_LAYER_MAP[layerId];
    if (!desc) return null;
    if (desc.brain === 'moe') return miBrainRuntime.getLayerSlice(layerId);
    if (desc.brain === 'motor_micro') return miBrainRuntime.motorMicro.getLayerSlice(layerId);
    if (desc.brain === 'dense_ears') return this.semanticEars.getLayerSlice(layerId);
    if (desc.brain === 'world_cog') return this.worldCognitive.getLayerSlice(layerId);
    if (desc.brain === 'episodic') return this.episodicMemory.getLayerSlice(layerId);
    if (desc.brain === 'ears') return this.ears.getLayerSlice(layerId);
    if (desc.brain === 'vision') return this.vision.getLayerSlice(layerId);
    if (desc.brain === 'sketch') return this.sketch.getLayerSlice(layerId);
    if (desc.brain === 'game') return this.game.getLayerSlice(layerId);
    return null;
  }

  public isLayerFrozen(layerId: string): boolean {
    const desc = UNIFIED_LAYER_MAP[layerId];
    if (!desc) return false;
    if (desc.brain === 'moe') return miBrainRuntime.getUiSnapshot().frozenLayers.includes(layerId);
    if (desc.brain === 'motor_micro') return miBrainRuntime.motorMicro.frozenLayers.has(layerId);
    if (desc.brain === 'dense_ears') return this.semanticEars.frozenLayers.has(layerId);
    if (desc.brain === 'world_cog') return this.worldCognitive.frozenLayers.has(layerId);
    if (desc.brain === 'episodic') return this.episodicMemory.frozenLayers.has(layerId);
    if (desc.brain === 'ears') return this.ears.frozenLayers.has(layerId);
    if (desc.brain === 'vision') return this.vision.frozenLayers.has(layerId);
    if (desc.brain === 'sketch') return this.sketch.frozenLayers.has(layerId);
    if (desc.brain === 'game') return this.game.frozenLayers.has(layerId);
    return false;
  }

  public getLayerStats(layerId: string): LayerStats | null {
    const desc = UNIFIED_LAYER_MAP[layerId];
    if (!desc) return null;
    if (desc.brain === 'moe') return miBrainRuntime.getLayerStats(layerId);
    const slice = this.getLayerSlice(layerId);
    if (!slice || slice.length === 0) return null;
    let sum = 0;
    let min = Infinity;
    let max = -Infinity;
    let sumSq = 0;
    let activeCount = 0;
    for (let i = 0; i < slice.length; i++) {
      const v = slice[i];
      sum += v;
      sumSq += v * v;
      if (v < min) min = v;
      if (v > max) max = v;
      if (Math.abs(v) >= 1e-4) activeCount++;
    }
    const mean = sum / slice.length;
    const variance = Math.max(0, sumSq / slice.length - mean * mean);
    return {
      min,
      max,
      mean,
      std: Math.sqrt(variance),
      activePct: (activeCount / slice.length) * 100,
      count: slice.length,
      frozen: this.isLayerFrozen(layerId),
    };
  }

  public getLayerWeight(layerId: string, row: number, col: number): number {
    const desc = UNIFIED_LAYER_MAP[layerId];
    if (!desc) return 0;
    if (desc.brain === 'moe') return miBrainRuntime.getLayerWeight(layerId, row, col);
    const slice = this.getLayerSlice(layerId);
    if (!slice) return 0;
    const idx = row * desc.cols + col;
    return idx >= 0 && idx < slice.length ? slice[idx] : 0;
  }

  private pushUndoForBrain(brain: UnifiedLayerDescriptor['brain']): void {
    if (brain === 'ears') this.ears.pushUndo();
    else if (brain === 'vision') this.vision.pushUndo();
    else if (brain === 'sketch') this.sketch.pushUndo();
    else if (brain === 'game') this.game.pushUndo();
  }

  public setLayerWeight(
    layerId: string,
    row: number,
    col: number,
    value: number,
    recordUndo = true,
  ): void {
    const desc = UNIFIED_LAYER_MAP[layerId];
    if (!desc) return;
    if (desc.brain === 'moe') {
      miBrainRuntime.setLayerWeight(layerId, row, col, value, recordUndo);
      return;
    }
    const slice = this.getLayerSlice(layerId);
    if (!slice) return;
    if (recordUndo) this.pushUndoForBrain(desc.brain);
    const idx = row * desc.cols + col;
    if (idx >= 0 && idx < slice.length) {
      slice[idx] = clamp(value, -5, 5);
      this.bumpRevision(true);
    }
  }

  public injectLayerNoise(layerId: string, sigma: number): void {
    const desc = UNIFIED_LAYER_MAP[layerId];
    if (!desc) return;
    if (desc.brain === 'moe') {
      miBrainRuntime.injectLayerNoise(layerId, sigma);
      return;
    }
    const slice = this.getLayerSlice(layerId);
    if (!slice) return;
    this.pushUndoForBrain(desc.brain);
    for (let i = 0; i < slice.length; i++) {
      const u1 = Math.max(1e-7, Math.random());
      const u2 = Math.random();
      const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      slice[i] = clamp(slice[i] + z * sigma, -5, 5);
    }
    this.bumpRevision(true);
  }

  public scaleLayerWeights(layerId: string, factor: number): void {
    const desc = UNIFIED_LAYER_MAP[layerId];
    if (!desc) return;
    if (desc.brain === 'moe') {
      miBrainRuntime.scaleLayerWeights(layerId, factor);
      return;
    }
    const slice = this.getLayerSlice(layerId);
    if (!slice) return;
    this.pushUndoForBrain(desc.brain);
    for (let i = 0; i < slice.length; i++) {
      slice[i] = clamp(slice[i] * factor, -5, 5);
    }
    this.bumpRevision(true);
  }

  public pruneSmallLayerWeights(layerId: string, fraction: number): void {
    const desc = UNIFIED_LAYER_MAP[layerId];
    if (!desc) return;
    if (desc.brain === 'moe') {
      miBrainRuntime.pruneSmallLayerWeights(layerId, fraction);
      return;
    }
    const slice = this.getLayerSlice(layerId);
    if (!slice || slice.length === 0) return;
    this.pushUndoForBrain(desc.brain);
    const mags = Array.from(slice, (v) => Math.abs(v)).sort((a, b) => a - b);
    const cutoffIdx = Math.min(
      mags.length - 1,
      Math.max(0, Math.floor(mags.length * clamp(fraction, 0.01, 0.95))),
    );
    const cutoff = mags[cutoffIdx] ?? 0;
    for (let i = 0; i < slice.length; i++) {
      if (Math.abs(slice[i]) <= cutoff) slice[i] = 0;
    }
    this.bumpRevision(true);
  }

  public toggleFreezeLayer(layerId: string): boolean {
    const desc = UNIFIED_LAYER_MAP[layerId];
    if (!desc) return false;
    if (desc.brain === 'moe') {
      miBrainRuntime.toggleLayerFrozen(layerId);
      return miBrainRuntime.getUiSnapshot().frozenLayers.includes(layerId);
    }
    const set =
      desc.brain === 'motor_micro'
        ? miBrainRuntime.motorMicro.frozenLayers
        : desc.brain === 'dense_ears'
          ? this.semanticEars.frozenLayers
          : desc.brain === 'world_cog'
            ? this.worldCognitive.frozenLayers
            : desc.brain === 'episodic'
              ? this.episodicMemory.frozenLayers
              : desc.brain === 'ears'
                ? this.ears.frozenLayers
                : desc.brain === 'vision'
                  ? this.vision.frozenLayers
                  : desc.brain === 'sketch'
                    ? this.sketch.frozenLayers
                    : this.game.frozenLayers;
    const next = !set.has(layerId);
    if (next) set.add(layerId);
    else set.delete(layerId);
    this.bumpRevision(true);
    return next;
  }

  public getUndoDepthForLayer(layerId: string): number {
    const desc = UNIFIED_LAYER_MAP[layerId];
    if (!desc) return 0;
    if (desc.brain === 'moe') return miBrainRuntime.getUiSnapshot().undoDepth;
    if (desc.brain === 'ears') return this.ears.getUndoDepth();
    if (desc.brain === 'vision') return this.vision.getUndoDepth();
    if (desc.brain === 'sketch') return this.sketch.getUndoDepth();
    if (desc.brain === 'game') return this.game.getUndoDepth();
    return 0;
  }

  public undoLayerEdit(layerId: string): boolean {
    const desc = UNIFIED_LAYER_MAP[layerId];
    if (!desc) return false;
    if (desc.brain === 'moe') return miBrainRuntime.undoLastWeightEdit();
    const ok =
      desc.brain === 'ears'
        ? this.ears.undo()
        : desc.brain === 'vision'
          ? this.vision.undo()
          : desc.brain === 'sketch'
            ? this.sketch.undo()
            : desc.brain === 'game'
              ? this.game.undo()
              : false;
    if (ok) this.bumpRevision(true);
    return ok;
  }

  // =========================================================================
  // 6. Unified Export / Import / Newborn Reset
  // =========================================================================

  public exportCortexBundle(): SerializedCortexBundle {
    return {
      version: 1,
      ears: this.ears.serialize(),
      vision: this.vision.serialize(),
      sketch: this.sketch.serialize(),
      game: this.game.serialize(),
    };
  }

  public importCortexBundle(raw: unknown, persist = true): boolean {
    if (!raw || typeof raw !== 'object') return false;
    const b = raw as Partial<SerializedCortexBundle>;
    let anyOk = false;
    if (b.ears && this.ears.deserialize(b.ears)) anyOk = true;
    if (b.vision && this.vision.deserialize(b.vision)) anyOk = true;
    if (b.sketch && this.sketch.deserialize(b.sketch)) anyOk = true;
    if (b.game && this.game.deserialize(b.game)) anyOk = true;
    if (anyOk) this.bumpRevision(persist);
    return anyOk;
  }

  public exportFullMind(): SerializedFullMindExport {
    return {
      version: 2,
      moe: miBrainRuntime.exportMindSnapshot(),
      cortex: this.exportCortexBundle(),
      exportedAt: Date.now(),
    };
  }

  public async importFullMind(raw: unknown): Promise<boolean> {
    if (!raw || typeof raw !== 'object') return false;
    const obj = raw as Record<string, unknown>;
    if (obj.version === 2 && obj.moe) {
      const moeOk = await miBrainRuntime.importMindSnapshot(obj.moe);
      const cortexOk = obj.cortex ? this.importCortexBundle(obj.cortex, true) : true;
      return moeOk && cortexOk;
    }
    return await miBrainRuntime.importMindSnapshot(raw);
  }

  public async resetAllBrainsToNewborn(): Promise<void> {
    this.cancelDoodleWatch('floor');
    this.cancelDoodleWatch('easel');
    this.resetTicTacToeSession('floor');
    this.resetTicTacToeSession('easel');
    worldStore.setDoodleTeachPrompt(null);
    worldStore.setLastLocalRouteFeedback(null);
    await clearCortexStorage();
    this.semanticEars.resetToNewborn();
    this.worldCognitive.resetToNewborn();
    this.episodicMemory.resetToNewborn();
    this.ears.resetToNewborn();
    this.vision.resetToNewborn();
    this.sketch.resetToNewborn();
    this.game.resetToNewborn();
    this.visionLastGuess = null;
    this.sketchLastConcept = null;
    await miBrainRuntime.resetMindToNewborn();
    this.bumpRevision(true);
  }
}

export const miCortexRuntime = new MiCortexRuntime();

export function useCortexSnapshot(): CortexUiSnapshot {
  const [snap, setSnap] = useState<CortexUiSnapshot>(() =>
    miCortexRuntime.getUiSnapshot(),
  );
  useEffect(() => {
    setSnap(miCortexRuntime.getUiSnapshot());
    return miCortexRuntime.subscribe(() => {
      setSnap(miCortexRuntime.getUiSnapshot());
    });
  }, []);
  return snap;
}
