/**
 * Mi Unified Hybrid Offline Cortex Runtime
 * ----------------------------------------
 * Coordinates all 5 local neural brains + ONNX sensory models:
 *  1. Embodied 6-Expert MoE Brain (miBrainRuntime)
 *  2. Neural Ears (miEarsBrain + ONNX MiniLM-L6-v2)
 *  3. Neural Eyes (miVisionBrain + ONNX MobileNetV4)
 *  4. Neural Sketch Hand (miSketchNet conditional GRU stroke generator)
 *  5. Neural Game Brain (miGameNet Tic-Tac-Toe Policy + Value network)
 *
 * Also manages:
 *  - Unified Neural Lab Layer Registry across ALL 5 brains (heatmap, edit, noise, scale, prune, freeze, undo)
 *  - 2.5s Active Doodle Watching & Offline Guessing + Auto Tic-Tac-Toe turns
 *  - IndexedDB persistence + unified Mind Export / Import / Newborn Reset.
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
  loadCortexFromStorage,
  saveCortexToStorage,
} from './brainStorage';
import { miBrainRuntime } from './miBrainRuntime';
import {
  EARS_HIDDEN_DIM,
  EARS_INTENT_COUNT,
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
  extractCanvasVisualFeatures,
  MiVisionBrain,
  VISION_FUSED_DIM,
  VISION_HIDDEN_DIM,
  VISION_MAX_CONCEPTS,
  type SerializedVisionBrain,
  type TaughtDoodlePrototype,
} from './miVisionBrain';
import {
  EARS_EMBED_DIM,
  onnxSenses,
  type OnnxSensesSnapshot,
} from './onnxSenses';
import { emotionToCompanionMood } from './miEmotions';

export type UnifiedLayerGroup =
  | NeuralLayerDescriptor['group']
  | 'Neural Ears'
  | 'Neural Eyes'
  | 'Sketch Hand RNN'
  | 'Game Policy Net';

export interface UnifiedLayerDescriptor {
  id: string;
  label: string;
  group: UnifiedLayerGroup;
  brain: 'moe' | 'ears' | 'vision' | 'sketch' | 'game';
  rows: number;
  cols: number;
}

const EXTRA_CORTEX_LAYERS: UnifiedLayerDescriptor[] = [
  {
    id: 'ears_w1',
    label: 'Ears Intent Adapter W1 (384 → 64)',
    group: 'Neural Ears',
    brain: 'ears',
    rows: EARS_HIDDEN_DIM,
    cols: EARS_EMBED_DIM,
  },
  {
    id: 'ears_w2',
    label: 'Ears Intent Head W2 (64 → 31)',
    group: 'Neural Ears',
    brain: 'ears',
    rows: EARS_INTENT_COUNT,
    cols: EARS_HIDDEN_DIM,
  },
  {
    id: 'vision_w1',
    label: 'Vision Cortex W1 (200 → 48)',
    group: 'Neural Eyes',
    brain: 'vision',
    rows: VISION_HIDDEN_DIM,
    cols: VISION_FUSED_DIM,
  },
  {
    id: 'vision_w2',
    label: 'Vision Concept Head W2 (48 → 32)',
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
  totalHybridParams: number;
}

type RunnerExecutor = (response: CompanionResponse) => Promise<void>;
type BusyChecker = () => boolean;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

class MiCortexRuntime {
  public readonly ears = new MiEarsBrain();
  public readonly vision = new MiVisionBrain();
  public readonly sketch = new MiSketchNet();
  public readonly game = new MiGameNet();

  private started = false;
  private listeners = new Set<() => void>();
  private cortexRevision = 0;
  private saveTimer: number | null = null;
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

    // Wire spontaneous sketching directly into the Embodied MoE Brain!
    miBrainRuntime.bindSpontaneousSketchBuilder(() =>
      this.buildSpontaneousDoodleResponse(),
    );

    // Subscribe to ONNX status changes
    onnxSenses.subscribe(() => {
      this.emit();
    });

    // When ONNX Ears finishes loading, re-embed intent & sentiment anchors into MiniLM space!
    onnxSenses.onEarsReady(() => {
      void this.ears
        .refreshAnchorsWithEncoder(async (t) => (await onnxSenses.embedText(t)).vector)
        .then(() => {
          this.bumpRevision(true);
        });
    });

    // Restore persisted Cortex weights, learned slang, user-taught doodles, and game stats
    const saved = await loadCortexFromStorage<SerializedCortexBundle>();
    if (saved) {
      this.importCortexBundle(saved, false);
    }

    // Wire WorldStore Save/Load full export/import hooks so Settings -> World includes all 5 brains!
    worldStore.onExportMindData = () => this.exportFullMind();
    worldStore.onImportMindData = (raw) => {
      void this.importFullMind(raw);
    };

    // Never block app startup: only warm ONNX models in background if previously cached
    void onnxSenses.initBackgroundIfCached();
    this.emit();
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

  private bumpRevision(persist = true): void {
    this.cortexRevision += 1;
    this.emit();
    if (persist) this.scheduleSave();
  }

  private scheduleSave(): void {
    if (typeof window === 'undefined') return;
    if (this.saveTimer !== null) clearTimeout(this.saveTimer);
    this.saveTimer = window.setTimeout(() => {
      this.saveTimer = null;
      void saveCortexToStorage(this.exportCortexBundle());
    }, 350);
  }

  public getUiSnapshot(): CortexUiSnapshot {
    const frozenCortexLayers = [
      ...Array.from(this.ears.frozenLayers),
      ...Array.from(this.vision.frozenLayers),
      ...Array.from(this.sketch.frozenLayers),
      ...Array.from(this.game.frozenLayers),
    ];
    const moeParams = miBrainRuntime.getUiSnapshot().paramCount;
    const earsParamCount = this.ears.getParamCount();
    const visionParamCount = this.vision.getParamCount();
    const sketchParamCount = this.sketch.getParamCount();
    const gameParamCount = this.game.getParamCount();
    return {
      onnx: onnxSenses.getSnapshot(),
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
      totalHybridParams:
        moeParams + earsParamCount + visionParamCount + sketchParamCount + gameParamCount,
    };
  }

  // =========================================================================
  // 1. Active 2.5s Doodle Watching + Offline Guessing & Auto Tic-Tac-Toe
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
    if (stamp === 'grid') {
      const preview = this.game.forward(new Array(9).fill('empty'), miBrainRuntime.brain.affective4D.mischief);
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
   * Starts the 2.5-second pause watch:
   * - If a stamped 3x3 grid is active -> runs offline Neural Tic-Tac-Toe!
   * - Otherwise -> runs offline Neural Eyes doodle guess & optional "Teach Mi" pill!
   */
  public onUserStrokeFinished(canvas: CanvasTarget): void {
    this.cancelDoodleWatch(canvas);
    if (typeof window === 'undefined') return;
    this.doodleWatchTimers[canvas] = window.setTimeout(() => {
      this.doodleWatchTimers[canvas] = null;
      void this.handlePostDrawPause(canvas);
    }, 2500);
  }

  private async handlePostDrawPause(canvas: CanvasTarget): Promise<void> {
    const bridge = worldStore.canvases[canvas];
    if (!bridge || this.isRunnerBusy?.() || worldStore.getState().isThinking) return;

    const lastStamp = bridge.getLastStamp();
    if (lastStamp === 'grid') {
      await this.playOfflineTicTacToeTurn(canvas, false);
      return;
    }

    await this.inspectAndReactToDoodle(canvas);
  }

  /**
   * Offline Neural Eyes inspection after user pauses drawing (0 Cloud Gemini Vision calls).
   */
  public async inspectAndReactToDoodle(canvas: CanvasTarget): Promise<void> {
    const bridge = worldStore.canvases[canvas];
    if (!bridge) return;
    const canvasEl = bridge.getCanvasElement();
    const recentStrokes = bridge.getRecentUserStrokes();
    const extracted = extractCanvasVisualFeatures(canvasEl, recentStrokes);
    if (!extracted.hasInk) return;

    const imgRes = await onnxSenses.embedImage(
      extracted.rgba224,
      224,
      224,
      extracted.grid20x20,
      extracted.geom8,
    );
    const fused = buildFusedVisualFeature(imgRes.vector, extracted.grid20x20, extracted.geom8);
    const pred = this.vision.predict(fused);
    this.visionLastGuess = `${pred.label} (${Math.round(pred.confidence * 100)}%)`;
    this.emit();

    const snap = miBrainRuntime.getUiSnapshot();
    const emo = snap.dominantEmotion;
    const mood: CompanionMood = emotionToCompanionMood(emo);
    const highConf = pred.confidence >= 0.56;

    let line: string;
    if (highConf) {
      if (emo === 'shy' || emo === 'bashful_flustered') {
        line = `u-um... is that a tiny ${pred.label}? it’s really cute...`;
      } else if (emo === 'mischievous' || emo === 'smug') {
        line = `ooh, easy! that’s totally a ${pred.label}—right?`;
      } else if (emo === 'sleepy_drowsy' || emo === 'cozy') {
        line = `...mm, looks like a cozy little ${pred.label}.`;
      } else {
        line = `wait... is that a little ${pred.label}?!`;
      }
    } else {
      line = `hmm... what is that? can you teach me?`;
    }

    // Surface compact "Teach Mi" / correction pill in InputDock!
    worldStore.setDoodleTeachPrompt({
      canvas,
      guess: highConf ? pred.label : null,
      confidence: pred.confidence,
      strokes: extracted.normalizedStrokes,
      fusedFeature: Array.from(fused),
      thumbnailDataUrl: extracted.thumbnailDataUrl,
    });

    if (this.executeBeat && !this.isRunnerBusy?.()) {
      await this.executeBeat({
        mood: highConf ? mood : 'curious',
        steps: [
          { type: 'move_to', target: canvas },
          { type: 'look_at', target: canvas === 'floor' ? 'scan_floor' : 'easel', ms: 650 },
          {
            type: 'emote',
            emotion: highConf ? 'happy' : 'curious',
            gesture: highConf ? 'hop' : 'tilt',
          },
          { type: 'speak', text: line, emotion: highConf ? mood : 'curious' },
        ],
      });
    } else {
      worldStore.speakReaction({ text: line, mood: highConf ? mood : 'curious', gesture: 'tilt' });
    }
  }

  /**
   * True Few-Shot Visual Teaching: updates Neural Eyes classifier AND teaches Sketch Hand
   * to imitate the user's newly drawn shape!
   */
  public teachDoodleConcept(
    label: string,
    fusedFeature: number[],
    strokes: [number, number][][],
    thumbnailDataUrl: string | null = null,
  ): TaughtDoodlePrototype {
    const cleanLabel = label.trim().toLowerCase() || 'doodle';
    const fused = Float32Array.from(fusedFeature);
    const proto = this.vision.teachConcept(cleanLabel, fused, strokes, thumbnailDataUrl);
    if (strokes.length > 0) {
      this.sketch.learnUserConcept(cleanLabel, strokes);
    }
    this.visionLastGuess = `learned "${proto.label}"`;
    worldStore.setDoodleTeachPrompt(null);
    worldStore.addMemory(`user taught Mi what a "${proto.label}" doodle looks like`, 'fact');
    worldStore.speakReaction({
      text: `oh!! a ${proto.label}! okay, i’ll remember how to see and draw a ${proto.label} now!`,
      mood: 'happy',
      gesture: 'hop',
      hearts: true,
    });
    this.bumpRevision(true);
    return proto;
  }

  public deleteTaughtDoodle(id: string): void {
    this.vision.deleteTaughtPrototype(id);
    this.bumpRevision(true);
  }

  public retrainVisionFromPrototypes(): void {
    this.vision.retrainFromPrototypes();
    this.bumpRevision(true);
  }

  // =========================================================================
  // 2. Offline Neural Sketch Hand Execution (User Requests + Spontaneous MoE)
  // =========================================================================

  public pickSketchConceptFromText(text: string): string {
    const lower = text.toLowerCase();
    for (const c of this.sketch.getAvailableConcepts()) {
      if (lower.includes(c)) return c;
    }
    // Cute synonym matches
    if (/\b(kitty|kitten|meow)\b/.test(lower)) return 'cat';
    if (/\b(ship|sail|yacht)\b/.test(lower)) return 'boat';
    if (/\b(home|cabin|cottage)\b/.test(lower)) return 'house';
    if (/\b(blossom|rose|daisy|tulip)\b/.test(lower)) return 'flower';
    if (/\b(swirl|snail|vortex)\b/.test(lower)) return 'spiral';
    if (/\b(love)\b/.test(lower)) return 'heart';

    // Otherwise pick an emotion-resonant built-in or learned concept!
    const all = this.sketch.getAvailableConcepts();
    return all[Math.floor(Math.random() * all.length)] ?? 'star';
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
      // If a finished game was cleared or restarted, allow fresh board scan
      const checkBoard = readTicTacToeBoardFromCanvas(bridge.getCanvasElement(), this.tttMiOCells[canvas]);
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

    // Check if user already won or filled the board before Mi moves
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
          { type: 'emote', emotion: preWinner === 'O' ? 'happy' : 'surprised', gesture: preWinner === 'O' ? 'hop' : 'tilt' },
          { type: 'speak', text: line, emotion: preWinner === 'O' ? 'happy' : 'surprised' },
        ],
      };
      if (this.executeBeat && !this.isRunnerBusy?.()) {
        await this.executeBeat(resp);
      }
      return resp;
    }

    // Only auto-move if it's Mi's turn (X count >= O count) or user explicitly asked her to start!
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
    this.bumpRevision(true);
    return proto;
  }

  public removeLearnedSlang(id: string): void {
    this.ears.removeTaughtPhrase(id);
    this.bumpRevision(true);
  }

  // =========================================================================
  // 5. Unified Neural Lab Layer Inspector & Editor (ALL 5 Brains!)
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
      desc.brain === 'ears'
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
    return this.game.getUndoDepth();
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
            : this.game.undo();
    if (ok) this.bumpRevision(true);
    return ok;
  }

  // =========================================================================
  // 6. Unified Export / Import / Newborn Reset (All 5 Neural Brains)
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
    // Support both v2 hybrid mind export AND legacy v1 MoE-only mind export!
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
