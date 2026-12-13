import { useSyncExternalStore } from 'react';
import type {
  BrushSize,
  BuiltInPropKind,
  CameraFocusMode,
  CanvasTarget,
  CompanionAnimationState,
  CompanionGesture,
  CompanionMood,
  CompanionResponse,
  CompanionSettings,
  DiaryEntry,
  DrawOperation,
  InkColor,
  MemoryItem,
  MiHeldProp,
  PersistedWorldData,
  RoutingTier,
  SavedSketch,
  TranscriptMessage,
  WorldProp,
} from '../types';
import { sanitizeSpokenText } from '../ai/actionSchema';
import { resolveBallIdentityReaction } from '../ai/slashCommands';
import { timeOfDayPresetToHour } from '../utils/circadian';
import { clampToIsland, LANDMARKS, pickPropDropPosition } from '../utils/navigation';
import {
  buildPropDoubleTakeSequence,
  buildWorldSurveySequence,
} from '../utils/organicMotion';
import {
  createDefaultPersistedData,
  validatePersistedWorldData,
} from '../utils/saveValidation';
import { sanitizeStandeeSvg } from '../utils/svgSanitizer';
import { soundEngine } from '../audio/soundEngine';
import {
  getGroundPokeReaction,
  getLandmarkReaction,
  getMovePropReaction,
  getPetReaction,
  getPropReaction,
  getSpawnPropReaction,
  getStudioActionReaction,
  type LandmarkEventKey,
  type PipReaction,
  type StudioActionKey,
} from '../data/pipDialogue';

const STORAGE_KEY = 'atelier_pip_world_v2';

export interface CanvasBridge {
  getSnapshotWithGrid: () => { dataUrl: string; hasInk: boolean };
  getRawDataUrl: () => string;
  loadDataUrl: (dataUrl: string | null) => void;
  clear: () => void;
  undo: () => void;
  applyStamp: (stamp: 'grid' | 'hangman' | 'star' | 'blank') => void;
  animateOperation: (
    op: DrawOperation,
    onHandMove: (nx: number, ny: number) => void,
    signal: AbortSignal,
  ) => Promise<void>;
  getCanvasElement: () => HTMLCanvasElement;
  getRecentUserStrokes: () => [number, number][][];
  getLastStamp: () => 'grid' | 'hangman' | 'star' | 'blank' | null;
}

export interface LocalRouteFeedback {
  id: string;
  userText: string;
  intent: string;
  intentLabel: string;
  confidence: number;
  backend: 'onnx' | 'fallback';
  latencyMs: number;
}

export interface DoodleTeachPrompt {
  canvas: CanvasTarget;
  guess: string | null;
  confidence: number;
  strokes: [number, number][][];
  fusedFeature: number[];
  clipEmbedding512?: number[];
  source?: 'taught' | 'clip' | 'local';
  thumbnailDataUrl: string | null;
}

export interface WorldStoreState {
  mood: CompanionMood;
  props: WorldProp[];
  memories: MemoryItem[];
  diary: DiaryEntry[];
  sketches: SavedSketch[];
  transcript: TranscriptMessage[];
  settings: CompanionSettings;
  floorDataUrl: string | null;
  easelDataUrl: string | null;

  // Ephemeral UI & interaction state
  drawMode: boolean;
  activeCanvas: CanvasTarget;
  lastActiveCanvas: 'easel' | 'ground';
  inkColor: InkColor;
  brushSize: BrushSize;
  eraserMode: boolean;
  cameraFocus: CameraFocusMode;
  autoCameraTarget: [number, number, number] | null;
  speechText: string;
  speechFullText: string;
  speechVisible: boolean;
  speechScreenPos: { x: number; y: number; visible: boolean };
  userSubtitle: string | null;
  isThinking: boolean;
  isChatBusy: boolean;
  selectedPropId: string | null;
  isDraggingProp: boolean;
  activeDrawer: 'none' | 'gift' | 'notebook' | 'settings' | 'transcript';
  recentEvents: string[];
  canvasDirtySinceTurn: { floor: boolean; easel: boolean };
  lastActivityAt: number;
  statusError: string | null;

  // Interactive Garden-Atelier world micro-states
  walkRipple: { x: number; z: number; seq: number } | null;
  inspectRipple: { x: number; y: number; z: number; seq: number } | null;
  gardenBloomLevel: number;
  lanternBoosted: boolean;
  treeShakeSeq: number;
  petPipSeq: number;
  heartBurstSeq: number;
  birdbathSplashSeq: number;
  windChimeSeq: number;
  butterflyScatterSeq: number;
  mailboxOpen: boolean;
  mailboxLetters: string[];
  zenMode: boolean;
  hoveredLabel: string | null;
  speechSeq: number;
  lastLocalRouteFeedback: LocalRouteFeedback | null;
  doodleTeachPrompt: DoodleTeachPrompt | null;

  // Project Carousel Edition (Ep 1 - 8.5) world states
  carouselPresent: boolean;
  carouselSpinning: boolean;
  carouselWinding: boolean;
  carouselEnergy: number;
  ballGeneration: number;
  originalBallRemoved: boolean;
  butterflyCount: number;
  butterflyBurstSeq: number;
  butterflyTrust: number;
  caughtButterfly: {
    color: string;
    caughtAt: number;
    greyProgress: number;
    noticedGrey: boolean;
  } | null;
  gardenFlowers: number;
  heldProp: MiHeldProp;
}

type Listener = () => void;

class WorldStore {
  private state: WorldStoreState;
  private listeners = new Set<Listener>();
  private saveTimer: number | null = null;
  private subtitleTimer: number | null = null;
  private speechHideTimer: number | null = null;
  private speechTypeTimer: number | null = null;
  private carouselWindTimer: number | null = null;
  private carouselSitTimer: number | null = null;
  private carouselCrankTimers: number[] = [];
  private netSwingTimer: number | null = null;
  private caughtGreyTimer: number | null = null;
  private wateringTimer: number | null = null;
  private lastButterflyPerchNoteAt = 0;
  private petStreak = 0;
  private lastPetAt = 0;
  private groundPokeCount = 0;
  private lastGroundPokeAt = 0;
  public onUserWorldAction:
    | ((kind: 'lamp' | 'weather' | 'beret' | 'toy_play' | 'landmark', detail?: string) => void)
    | null = null;
  public onWorldEvent:
    | ((description: string, category: 'drawing' | 'world' | 'creature' | 'teaching' | 'social') => void)
    | null = null;
  public onExportMindData: (() => unknown) | null = null;
  public onImportMindData: ((raw: unknown) => void) | null = null;

  // Mutable 60fps animation state read directly inside R3F useFrame (zero React re-renders per frame!)
  public anim: CompanionAnimationState = {
    position: [LANDMARKS.center.x, 0, LANDMARKS.center.z],
    targetPosition: [LANDMARKS.center.x, 0, LANDMARKS.center.z],
    velocity: [0, 0],
    facingAngle: 0,
    lookTarget: null,
    headPitchOverride: null,
    headPitchOverrideUntil: 0,
    gazeQueue: [],
    isMoving: false,
    isSitting: false,
    isCrouching: false,
    isNapping: false,
    isDrawing: false,
    isWatchingDrawing: false,
    drawingCanvas: null,
    handDrawWorldPos: null,
    handInteractTarget: null,
    activeGesture: 'none',
    gestureStartedAt: 0,
    isUserDrawingNow: false,
    lastUserDrawWorldPos: null,
    cameraProximity: 9.6,
    cameraStareDot: 0.85,
    cameraStareDuration: 0,
    cameraAngularSpeed: 0,
    pointerNdcX: 0,
    pointerNdcY: 0,
    pointerDistToMi: 0.7,
    neuralGazeFinger: 0.15,
    neuralGazeCamera: 0.45,
    neuralGazeShyAway: 0.12,
    neuralGazeInterest: 0.28,
    neuralHeadTilt: 0,
    neuralBodyLean: 0,
    neuralSpeedScale: 1,
    neuralRig: {
      headYawOffset: 0,
      headPitchOffset: 0,
      headTiltRollZ: 0,
      eyeDartX: 0,
      eyeDartY: 0,
      gazeAvoidance: 0.12,
      torsoLeanForward: 0,
      torsoSlump: 0,
      shoulderAngleAway: 0,
      walkBounceAmp: 1.0,
      walkStrideCadence: 1.0,
      walkHesitation: 0,
      handHeightOffset: 0,
      handSpread: 0,
      handAsymmetry: 0,
      cloakSwayAmp: 1.0,
      breathSpeed: 1.0,
    },
    neuralExpr: {
      eyelidDroop: 0.25,
      eyeSquintHappy: 0,
      browTilt: 0,
      mouthCurve: 0.05,
      mouthOpen: 0,
      blushIntensity: 0.05,
      blinkRateScale: 1.0,
    },
    dominantEmotion: 'curious',
    liveRigEmotion: 'curious',
    manualEmotionOverride: null,
    attitudeStance: 'quiet_observant',
    mischiefLevelNow: 0.22,
    circadianHour: 13.5,
    ambientLightLevel: 0.95,
    isTypingSpeech: false,
    speechChar: '',
    speechCharIndex: 0,
    isCarrying: false,
    isWindingCarousel: false,
    isSwingingNet: false,
    heldProp: 'none',
    hatPerchWorldPos: [0, 1.45, -0.6],
    handPerchWorldPos: [0.33, 0.47, -0.37],
    butterflyPerchOnMi: 'none',
  };

  // Screen-space speech bubble projection ref updated smoothly without spamming full app renders
  public speechAnchorListeners = new Set<(pos: { x: number; y: number; visible: boolean }) => void>();
  public speechAnchor = { x: 0, y: 0, visible: false };

  // Mutable 60fps pointer NDC (-1..1) for live cursor eye & head tracking (zero React re-renders!)
  public pointerNdc: [number, number] = [0, 0];

  // Timestamp (performance.now()) of last pointer interaction on Mi so floor click never steals pokes
  public lastCharacterPointerAt = -10000;
  // Timestamp (performance.now()) of last 3D triple-tap inspect so trailing click never steals speech
  public lastTripleTapAt = -10000;
  // Chat-priority worker scheduler flag: defers periodic background BGE/CLIP work while a reply is generating
  public isChatBusy = false;
  // User camera orbit & active input tracking so background EmbeddingGemma glances stay silky-smooth
  public isUserOrbitingCamera = false;
  private lastUserInteractionAt = 0;

  // Canvas imperative bridges registered by FloorCanvas and EaselProp
  public canvases: Record<CanvasTarget, CanvasBridge | null> = {
    floor: null,
    easel: null,
  };

  // Prop impulse triggers for physics props (dice roll, ball kick, paper plane throw, music box wind)
  public propTriggerListeners = new Set<(propId: string, action: string) => void>();

  constructor() {
    const persisted = this.loadFromStorage();
    soundEngine.setMuted(persisted.settings.muted);
    soundEngine.setAmbientMusicEnabled(persisted.settings.ambientMusic);
    soundEngine.setMasterVolume(persisted.settings.masterVolume);
    soundEngine.setVoicePitch(persisted.settings.voicePitch);

    this.state = {
      mood: persisted.mood,
      props: persisted.props,
      memories: persisted.memories,
      diary: persisted.diary,
      sketches: persisted.sketches,
      transcript: persisted.transcript,
      settings: persisted.settings,
      floorDataUrl: persisted.floorDataUrl,
      easelDataUrl: persisted.easelDataUrl,

      drawMode: false,
      activeCanvas: 'floor',
      lastActiveCanvas: 'ground',
      inkColor: '#2a231d',
      brushSize: 'medium',
      eraserMode: false,
      cameraFocus: 'auto',
      autoCameraTarget: null,
      speechText: "...oh! hi. i didn't know anyone else was here.",
      speechFullText: "...oh! hi. i didn't know anyone else was here.",
      speechVisible: true,
      speechScreenPos: { x: 0, y: 0, visible: false },
      userSubtitle: null,
      isThinking: false,
      isChatBusy: false,
      selectedPropId: null,
      isDraggingProp: false,
      activeDrawer: 'none',
      recentEvents: [],
      canvasDirtySinceTurn: { floor: false, easel: false },
      lastActivityAt: Date.now(),
      statusError: null,

      walkRipple: null,
      inspectRipple: null,
      gardenBloomLevel: 1,
      lanternBoosted: false,
      treeShakeSeq: 0,
      petPipSeq: 0,
      lastLocalRouteFeedback: null,
      doodleTeachPrompt: null,
      heartBurstSeq: 0,
      birdbathSplashSeq: 0,
      windChimeSeq: 0,
      butterflyScatterSeq: 0,
      mailboxOpen: false,
      mailboxLetters: [
        'note to self: the round gray thing is called a ball.',
        'note to self: ask what the shiny tubes on the tree are.',
      ],
      zenMode: false,
      hoveredLabel: null,
      speechSeq: 1,

      carouselPresent: true,
      carouselSpinning: false,
      carouselWinding: false,
      carouselEnergy: 0,
      ballGeneration: 1,
      originalBallRemoved: false,
      butterflyCount: 5,
      butterflyBurstSeq: 0,
      butterflyTrust: 0,
      caughtButterfly: null,
      gardenFlowers: 1,
      heldProp: 'none',
    };
  }

  private loadFromStorage(): PersistedWorldData {
    if (typeof window === 'undefined') return createDefaultPersistedData();
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return createDefaultPersistedData();
      const parsed = JSON.parse(raw);
      const validated = validatePersistedWorldData(parsed);
      if (validated.ok) return validated.data;
    } catch {
      /* ignore corrupt storage */
    }
    return createDefaultPersistedData();
  }

  public getState = (): WorldStoreState => this.state;

  public subscribe = (listener: Listener): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  private emit(): void {
    this.listeners.forEach((l) => l());
  }

  private setState(partial: Partial<WorldStoreState>, persist = false): void {
    this.state = { ...this.state, ...partial };
    this.emit();
    if (persist) {
      this.scheduleSave();
    }
  }

  public updateSpeechAnchor(x: number, y: number, visible: boolean): void {
    const prev = this.speechAnchor;
    if (
      Math.abs(prev.x - x) < 0.75 &&
      Math.abs(prev.y - y) < 0.75 &&
      prev.visible === visible
    ) {
      return;
    }
    this.speechAnchor = { x, y, visible };
    this.speechAnchorListeners.forEach((fn) => fn(this.speechAnchor));
  }

  public subscribeSpeechAnchor(
    fn: (pos: { x: number; y: number; visible: boolean }) => void,
  ): () => void {
    this.speechAnchorListeners.add(fn);
    return () => this.speechAnchorListeners.delete(fn);
  }

  public subscribePropTrigger(
    fn: (propId: string, action: string) => void,
  ): () => void {
    this.propTriggerListeners.add(fn);
    return () => this.propTriggerListeners.delete(fn);
  }

  public emitPropTrigger(propId: string, action: string): void {
    this.propTriggerListeners.forEach((fn) => fn(propId, action));
  }

  public registerCanvas(target: CanvasTarget, bridge: CanvasBridge | null): void {
    this.canvases[target] = bridge;
    if (bridge) {
      const saved =
        target === 'floor' ? this.state.floorDataUrl : this.state.easelDataUrl;
      if (saved) {
        bridge.loadDataUrl(saved);
      }
    }
  }

  public touchActivity(): void {
    this.state = { ...this.state, lastActivityAt: Date.now() };
  }

  public recordPhysicalEvent(eventTag: string): void {
    const nextEvents = [...this.state.recentEvents.slice(-5), eventTag];
    this.setState({ recentEvents: nextEvents, lastActivityAt: Date.now() });
  }

  public consumeRecentEvents(): string[] {
    const events = [...this.state.recentEvents];
    if (events.length > 0) {
      this.setState({ recentEvents: [] });
    }
    return events;
  }

  public markCanvasDirty(target: CanvasTarget): void {
    const bridge = this.canvases[target];
    const dataUrl = bridge ? bridge.getRawDataUrl() : null;
    this.setState(
      {
        canvasDirtySinceTurn: {
          ...this.state.canvasDirtySinceTurn,
          [target]: true,
        },
        lastActiveCanvas: target === 'easel' ? 'easel' : 'ground',
        floorDataUrl: target === 'floor' ? dataUrl : this.state.floorDataUrl,
        easelDataUrl: target === 'easel' ? dataUrl : this.state.easelDataUrl,
        lastActivityAt: Date.now(),
      },
      true,
    );
    this.onWorldEvent?.(`Updated drawing on the ${target} canvas`, 'drawing');
  }

  public setLastActiveCanvas(canvas: 'easel' | 'ground' | CanvasTarget): void {
    const normalized: 'easel' | 'ground' = canvas === 'easel' ? 'easel' : 'ground';
    if (this.state.lastActiveCanvas === normalized) return;
    this.setState({ lastActiveCanvas: normalized });
  }

  public setChatBusy(busy: boolean): void {
    this.isChatBusy = busy;
    if (this.state.isChatBusy !== busy) {
      this.setState({ isChatBusy: busy });
    }
  }

  public setUserOrbitingCamera(orbiting: boolean): void {
    this.isUserOrbitingCamera = orbiting;
    this.lastUserInteractionAt = Date.now();
  }

  public markUserInteraction(): void {
    this.lastUserInteractionAt = Date.now();
  }

  public isUserActivelyInteracting(withinMs = 1500): boolean {
    if (
      this.isChatBusy ||
      this.state.isThinking ||
      this.isUserOrbitingCamera ||
      this.state.isDraggingProp ||
      this.state.drawMode ||
      this.state.activeDrawer === 'settings'
    ) {
      return true;
    }
    return this.lastUserInteractionAt > 0 && Date.now() - this.lastUserInteractionAt < withinMs;
  }

  /**
   * Unified Action Interrupt:
   * Cleanly stands Mi up if sitting on the bench/gazebo, cancels sleep/crouch/draw/idle poses,
   * stows incompatible held props, and clears prior walk targets and gaze queues so Mi never
   * walks while seated or fights an earlier queued action.
   */
  public interruptCurrentAction(options: { keepHeldProp?: boolean } = {}): void {
    if (this.carouselWindTimer !== null) {
      clearTimeout(this.carouselWindTimer);
      this.carouselWindTimer = null;
    }
    if (this.carouselSitTimer !== null) {
      clearTimeout(this.carouselSitTimer);
      this.carouselSitTimer = null;
    }
    if (this.carouselCrankTimers.length > 0) {
      for (const t of this.carouselCrankTimers) clearTimeout(t);
      this.carouselCrankTimers = [];
    }
    if (this.netSwingTimer !== null) {
      clearTimeout(this.netSwingTimer);
      this.netSwingTimer = null;
    }
    if (this.wateringTimer !== null) {
      clearTimeout(this.wateringTimer);
      this.wateringTimer = null;
    }

    const [px, , pz] = this.anim.position;
    this.anim.isSitting = false;
    this.anim.isNapping = false;
    this.anim.isCrouching = false;
    this.anim.isDrawing = false;
    this.anim.isWatchingDrawing = false;
    this.anim.drawingCanvas = null;
    this.anim.isWindingCarousel = false;
    this.anim.isSwingingNet = false;
    this.anim.isCarrying = false;
    this.anim.activeGesture = 'none';
    this.anim.handInteractTarget = null;
    this.anim.handDrawWorldPos = null;
    this.anim.lookTarget = null;
    this.anim.headPitchOverride = null;
    this.anim.headPitchOverrideUntil = 0;
    this.anim.gazeQueue = [];
    this.anim.targetPosition = [px, 0, pz];
    this.anim.isMoving = false;

    const patch: Partial<WorldStoreState> = {};
    let needsStateUpdate = false;
    if (this.state.carouselWinding) {
      patch.carouselWinding = false;
      needsStateUpdate = true;
    }
    if (!options.keepHeldProp && this.anim.heldProp !== 'none') {
      this.anim.heldProp = 'none';
      if (this.state.heldProp !== 'none') {
        patch.heldProp = 'none';
        needsStateUpdate = true;
      }
    }
    if (needsStateUpdate) {
      this.setState(patch);
    }
  }

  public clearCanvasDirtyFlags(): void {
    this.setState({ canvasDirtySinceTurn: { floor: false, easel: false } });
  }

  public setMood(mood: CompanionMood): void {
    this.setState({ mood }, true);
  }

  public setThinking(isThinking: boolean): void {
    if (isThinking) {
      this.anim.isTypingSpeech = false;
      this.anim.speechChar = '';
      this.setState({ isThinking: true, speechVisible: false });
      return;
    }
    this.setState({ isThinking: false });
  }

  public setStatusError(statusError: string | null): void {
    this.setState({ statusError });
  }

  public setHoveredLabel(hoveredLabel: string | null): void {
    if (this.state.hoveredLabel === hoveredLabel) return;
    this.setState({ hoveredLabel });
  }

  public setSpeech(partialText: string, fullText: string, autoHideMs?: number): void {
    const safeFull = sanitizeSpokenText(fullText);
    const safePartial = sanitizeSpokenText(partialText);
    if (!safeFull) return;
    if (this.speechTypeTimer !== null) {
      clearInterval(this.speechTypeTimer);
      this.speechTypeTimer = null;
    }
    if (this.speechHideTimer !== null) {
      clearTimeout(this.speechHideTimer);
      this.speechHideTimer = null;
    }
    const shown = safePartial || safeFull;
    const isTyping = safePartial.length > 0 && safePartial.length < safeFull.length;
    this.anim.isTypingSpeech = isTyping;
    this.anim.speechChar = isTyping ? safePartial.charAt(safePartial.length - 1) : '';
    this.anim.speechCharIndex = shown.length;

    const isFreshLine = safeFull !== this.state.speechFullText || !this.state.speechVisible;
    this.setState({
      speechText: shown,
      speechFullText: safeFull,
      speechVisible: true,
      speechSeq: isFreshLine ? this.state.speechSeq + 1 : this.state.speechSeq,
    });
    if (autoHideMs && autoHideMs > 0) {
      this.speechHideTimer = window.setTimeout(() => {
        this.anim.isTypingSpeech = false;
        this.anim.speechChar = '';
        this.setState({ speechVisible: false });
      }, autoHideMs);
    }
  }

  public speakReaction(reaction: PipReaction): void {
    if (this.state.isThinking) return;
    const full = sanitizeSpokenText(reaction.text);
    if (!full) return;
    if (this.speechTypeTimer !== null) {
      clearInterval(this.speechTypeTimer);
      this.speechTypeTimer = null;
    }
    if (this.speechHideTimer !== null) {
      clearTimeout(this.speechHideTimer);
      this.speechHideTimer = null;
    }

    const hideDelay = reaction.durationMs ?? 4200;

    if (reaction.gesture && reaction.gesture !== 'none') {
      this.triggerGesture(reaction.gesture);
    }

    const nextHeartSeq = reaction.hearts
      ? this.state.heartBurstSeq + 1
      : this.state.heartBurstSeq;

    // Headless/SSR fallback
    if (typeof window === 'undefined' || full.length <= 1) {
      this.anim.isTypingSpeech = false;
      this.anim.speechChar = '';
      this.anim.speechCharIndex = full.length;
      this.setState(
        {
          mood: reaction.mood,
          heartBurstSeq: nextHeartSeq,
          speechText: full,
          speechFullText: full,
          speechVisible: true,
          speechSeq: this.state.speechSeq + 1,
          lastActivityAt: Date.now(),
        },
        true,
      );
      if (typeof window !== 'undefined') {
        this.speechHideTimer = window.setTimeout(() => {
          this.anim.isTypingSpeech = false;
          this.anim.speechChar = '';
          this.setState({ speechVisible: false });
        }, hideDelay);
      }
      return;
    }

    // Crisp letter-by-letter typewriter synced tightly to comic mouth lip-sync & voice blips
    let idx = 1;
    this.anim.isTypingSpeech = true;
    this.anim.speechChar = full.charAt(0);
    this.anim.speechCharIndex = 1;
    soundEngine.playVoiceBlip(reaction.mood, full.charCodeAt(0));

    this.setState(
      {
        mood: reaction.mood,
        heartBurstSeq: nextHeartSeq,
        speechText: full.slice(0, idx),
        speechFullText: full,
        speechVisible: true,
        speechSeq: this.state.speechSeq + 1,
        lastActivityAt: Date.now(),
      },
      true,
    );

    this.speechTypeTimer = window.setInterval(() => {
      idx = Math.min(full.length, idx + 1);
      const ch = full.charAt(Math.max(0, idx - 1));
      const stillTyping = idx < full.length;
      this.anim.isTypingSpeech = stillTyping;
      this.anim.speechChar = stillTyping ? ch : '';
      this.anim.speechCharIndex = idx;

      if (idx % 3 === 0 && stillTyping && !/[\s.,!?]/.test(ch)) {
        soundEngine.playVoiceBlip(reaction.mood, full.charCodeAt(idx - 1));
      }
      this.setState({ speechText: full.slice(0, idx), speechVisible: true });
      if (!stillTyping) {
        if (this.speechTypeTimer !== null) {
          clearInterval(this.speechTypeTimer);
          this.speechTypeTimer = null;
        }
        this.speechHideTimer = window.setTimeout(() => {
          this.anim.isTypingSpeech = false;
          this.anim.speechChar = '';
          this.setState({ speechVisible: false });
        }, hideDelay);
      }
    }, 28);
  }

  public showUserSubtitle(text: string): void {
    if (this.subtitleTimer !== null) {
      clearTimeout(this.subtitleTimer);
    }
    this.setState({ userSubtitle: text, lastActivityAt: Date.now() });
    this.subtitleTimer = window.setTimeout(() => {
      this.setState({ userSubtitle: null });
    }, 5200);
  }

  public addTranscript(
    role: 'user' | 'companion' | 'event',
    text: string,
    mood?: CompanionMood,
    meta?: {
      tier?: RoutingTier;
      sourceLabel?: string;
      latencyMs?: number;
      actionSummary?: string;
      captureId?: string;
    },
  ): void {
    const safeText = role === 'user' || role === 'event' ? text.trim() : sanitizeSpokenText(text);
    if (!safeText) return;
    const item: TranscriptMessage = {
      id: `msg_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      role,
      text: safeText,
      mood,
      ...(meta?.tier ? { tier: meta.tier } : {}),
      ...(meta?.sourceLabel ? { sourceLabel: meta.sourceLabel } : {}),
      ...(typeof meta?.latencyMs === 'number'
        ? { latencyMs: Math.max(0, Math.round(meta.latencyMs)) }
        : {}),
      ...(meta?.actionSummary ? { actionSummary: meta.actionSummary } : {}),
      ...(meta?.captureId ? { captureId: meta.captureId } : {}),
      timestamp: Date.now(),
    };
    const next = [...this.state.transcript.slice(-29), item];
    this.setState({ transcript: next }, true);
  }

  public setDrawMode(enabled: boolean): void {
    const patch: Partial<WorldStoreState> = {
      drawMode: enabled,
      activeDrawer: enabled ? 'none' : this.state.activeDrawer,
      lastActivityAt: Date.now(),
    };
    if (enabled) {
      patch.cameraFocus = this.state.activeCanvas === 'easel' ? 'easel' : 'floor';
    } else if (
      this.state.cameraFocus === 'floor' ||
      this.state.cameraFocus === 'easel'
    ) {
      patch.cameraFocus = 'auto';
    }
    this.setState(patch);
  }

  public setActiveCanvas(canvas: CanvasTarget): void {
    this.setState({
      activeCanvas: canvas,
      lastActiveCanvas: canvas === 'easel' ? 'easel' : 'ground',
      cameraFocus: this.state.drawMode ? canvas : this.state.cameraFocus,
      lastActivityAt: Date.now(),
    });
  }

  public setInkColor(inkColor: InkColor): void {
    this.setState({ inkColor, eraserMode: false });
  }

  public setBrushSize(brushSize: BrushSize): void {
    this.setState({ brushSize, eraserMode: false });
  }

  public setEraserMode(eraserMode: boolean): void {
    this.setState({ eraserMode });
  }

  public setDraggingProp(isDraggingProp: boolean): void {
    this.setState({ isDraggingProp });
  }

  public commandWalkTo(x: number, z: number, sitOnBench = false): void {
    const clamped = clampToIsland(x, z, 8.8);
    this.anim.isSitting = sitOnBench;
    this.anim.isCrouching = false;
    this.anim.targetPosition = [clamped.x, 0, clamped.z];
    this.anim.lookTarget = sitOnBench ? [0, 0.9, 1.2] : null;
    this.anim.isMoving = true;
    const seq = (this.state.walkRipple?.seq ?? 0) + 1;
    this.setState({
      walkRipple: { x: clamped.x, z: clamped.z, seq },
      lastActivityAt: Date.now(),
    });
    soundEngine.playFootstep();
    if (sitOnBench) {
      this.speakReaction(getLandmarkReaction('bench'));
      this.recordPhysicalEvent('[user invited Mi to sit on the bench]');
    }
  }

  public triggerInspectRipple(x: number, y: number, z: number): void {
    this.lastTripleTapAt = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const seq = (this.state.inspectRipple?.seq ?? 0) + 1;
    this.setState({
      inspectRipple: { x, y, z, seq },
      lastActivityAt: Date.now(),
    });
  }

  /**
   * Clicking open courtyard ground gently catches Pip's glance and creates a soft shimmer ring
   * WITHOUT forcing her to walk to the tapped spot!
   */
  public pokeGround(x: number, z: number): void {
    const nowPerf = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (nowPerf - this.lastTripleTapAt < 650) return;
    const clamped = clampToIsland(x, z, 8.8);
    const now = Date.now();
    if (now - this.lastGroundPokeAt > 8000) {
      this.groundPokeCount = 0;
    }
    this.lastGroundPokeAt = now;
    this.groundPokeCount += 1;

    this.anim.lookTarget = [clamped.x, 0.18, clamped.z];
    this.anim.gazeQueue = [
      { target: [clamped.x, 0.12, clamped.z], holdSec: 1.15, tilt: 0.08 },
      { target: null, holdSec: 1.6, tilt: -0.04 },
    ];
    const seq = (this.state.walkRipple?.seq ?? 0) + 1;
    this.setState({
      walkRipple: { x: clamped.x, z: clamped.z, seq },
      lastActivityAt: now,
    });
    soundEngine.playSoftChime(460);
    this.speakReaction(getGroundPokeReaction(this.groundPokeCount));
  }

  public petPip(): void {
    const now = Date.now();
    if (now - this.lastPetAt > 7000) {
      this.petStreak = 0;
    }
    this.lastPetAt = now;
    this.petStreak += 1;

    const nextSeq = this.state.petPipSeq + 1;
    const reaction = getPetReaction({
      streak: this.petStreak,
      wearHat: this.state.settings.wearHat,
      timeOfDay: this.state.settings.timeOfDay,
      weather: this.state.settings.weather,
      isSitting: this.anim.isSitting,
    });

    // Look straight back at the user with a curious or deadpan head tilt when poked
    this.anim.lookTarget = null;
    this.anim.gazeQueue = [
      { target: null, holdSec: 1.8, tilt: (this.petStreak % 2 === 0 ? -1 : 1) * 0.1 },
    ];

    soundEngine.playGiggleBoop();
    this.setState({
      petPipSeq: nextSeq,
      lastActivityAt: now,
    });
    this.speakReaction(reaction);
    this.recordPhysicalEvent(
      this.petStreak > 1
        ? `[user poked Mi (${this.petStreak}x in a row)]`
        : '[user poked Mi]',
    );
  }

  public triggerHeartBurst(): void {
    this.setState({ heartBurstSeq: this.state.heartBurstSeq + 1 });
  }

  public checkMailbox(source: 'user' | 'companion' = 'user'): void {
    const nextOpen = !this.state.mailboxOpen;
    soundEngine.playMailboxLatch();
    this.anim.lookTarget = [LANDMARKS.mailbox.x, 1.05, LANDMARKS.mailbox.z];
    this.setState({ mailboxOpen: nextOpen, lastActivityAt: Date.now() });

    if (source === 'user') {
      if (nextOpen) {
        const letters = this.state.mailboxLetters;
        const latest = letters[letters.length - 1];
        const opener = getLandmarkReaction('mailbox_open');
        const text = latest
          ? `${opener.text} (${letters.length} inside)`
          : 'empty postbox — slip me a tiny note anytime!';
        this.speakReaction({ ...opener, text, durationMs: 4800 });
        this.recordPhysicalEvent(
          `[user opened the garden mailbox (${letters.length} letters inside)]`,
        );
      } else {
        this.speakReaction(getLandmarkReaction('mailbox_close'));
      }
    }
  }

  public leaveMailboxNote(
    note: string,
    source: 'user' | 'companion' = 'user',
  ): void {
    const clean = note.trim().slice(0, 120);
    if (!clean) return;
    soundEngine.playMailboxLatch();
    const nextLetters = [...this.state.mailboxLetters.slice(-7), clean];
    this.setState({
      mailboxLetters: nextLetters,
      mailboxOpen: true,
      lastActivityAt: Date.now(),
    });
    if (source === 'user') {
      this.speakReaction(getLandmarkReaction('mailbox_new_letter'));
      this.recordPhysicalEvent(`[user left a paper letter in the mailbox: "${clean}"]`);
    }
  }

  public toggleHat(): void {
    const nextHat = !this.state.settings.wearHat;
    this.updateSettings({ wearHat: nextHat }, true);
    soundEngine.playPaperPop();
    this.speakReaction(getLandmarkReaction(nextHat ? 'hat_on' : 'hat_off'));
    this.recordPhysicalEvent(`[user toggled Mi's hat -> ${nextHat ? 'on' : 'off'}]`);
    this.onUserWorldAction?.('beret', nextHat ? 'on' : 'off');
  }

  public doQuickEmote(
    gesture: CompanionGesture,
    mood: CompanionMood,
    line?: string,
  ): void {
    soundEngine.playGiggleBoop();
    if (gesture === 'sit') {
      this.commandWalkTo(LANDMARKS.benchSeat.x, LANDMARKS.benchSeat.z, true);
      return;
    }
    this.anim.isSitting = false;
    if (gesture === 'wave') {
      this.speakReaction(getStudioActionReaction('emote_wave'));
    } else if (gesture === 'spin') {
      this.speakReaction(getStudioActionReaction('emote_twirl'));
    } else {
      this.speakReaction({
        text: line || 'ta-da!',
        mood,
        gesture,
        hearts: mood === 'happy',
        durationMs: 3800,
      });
    }
    this.recordPhysicalEvent(`[user asked Mi to ${gesture}]`);
  }

  public reactStudioAction(key: StudioActionKey): void {
    this.speakReaction(getStudioActionReaction(key));
  }

  public setZenMode(zenMode: boolean): void {
    this.setState({
      zenMode,
      activeDrawer: zenMode ? 'none' : this.state.activeDrawer,
      drawMode: zenMode ? false : this.state.drawMode,
    });
  }

  public shakeBlossomTree(source: 'user' | 'companion' = 'user'): void {
    const nextSeq = this.state.treeShakeSeq + 1;
    soundEngine.playSoftChime(587);
    this.anim.lookTarget = [-1.85, 2.95, -7.2];
    this.anim.gazeQueue = [
      { target: [-1.85, 2.95, -7.2], holdSec: 1.5, tilt: 0.1 },
      { target: null, holdSec: 1.6, tilt: 0 },
    ];
    this.setState({
      treeShakeSeq: nextSeq,
      windChimeSeq: this.state.windChimeSeq + 1,
      lastActivityAt: Date.now(),
    });
    if (source === 'user') {
      this.speakReaction(getLandmarkReaction('tree'));
      this.recordPhysicalEvent('[user tapped the sketchy ink sun]');
    }
  }

  public ringWindChime(source: 'user' | 'companion' = 'user'): void {
    const nextSeq = this.state.windChimeSeq + 1;
    soundEngine.playWindChimes();
    const target: [number, number, number] = [-2.7, 1.55, -5.45];
    this.anim.lookTarget = target;
    this.anim.gazeQueue = [
      { target, holdSec: 1.5, tilt: 0.14 },
      { target: null, holdSec: 1.6, tilt: -0.04 },
    ];
    this.setState({ windChimeSeq: nextSeq, lastActivityAt: Date.now() });
    if (source === 'user') {
      this.speakReaction(getLandmarkReaction('wind_chime'));
      this.recordPhysicalEvent('[user rang the wind chime hanging on the sketchy ink tree]');
    }
  }

  public splashBirdbath(source: 'user' | 'companion' = 'user'): void {
    const nextSeq = this.state.birdbathSplashSeq + 1;
    soundEngine.playWaterSplash();
    const target: [number, number, number] = [-2.95, 0.18, 1.65];
    this.anim.lookTarget = target;
    this.anim.gazeQueue = [
      { target, holdSec: 1.5, tilt: -0.14 },
      { target: null, holdSec: 1.6, tilt: 0.04 },
    ];
    this.setState({ birdbathSplashSeq: nextSeq, lastActivityAt: Date.now() });
    if (source === 'user') {
      this.speakReaction(getLandmarkReaction('birdbath'));
      this.recordPhysicalEvent('[user tapped the rain puddle and rocked the little paper boat]');
    }
  }

  public scatterButterflies(source: 'user' | 'companion' = 'user'): void {
    const nextSeq = this.state.butterflyScatterSeq + 1;
    soundEngine.playSoftChime(920);
    this.setState({ butterflyScatterSeq: nextSeq, lastActivityAt: Date.now() });
    if (source === 'user') {
      this.speakReaction(getLandmarkReaction('butterflies'));
      this.recordPhysicalEvent('[user playfully scattered the floating paper specks]');
    }
  }

  public waterGarden(source: 'user' | 'companion' = 'user'): void {
    const nextBloom = (this.state.gardenBloomLevel % 3) + 1;
    soundEngine.playWaterSplash();
    const target: [number, number, number] = [-2.55, 0.52, -2.55];
    this.anim.lookTarget = target;
    this.anim.gazeQueue = [
      { target, holdSec: 1.5, tilt: 0.12 },
      { target: null, holdSec: 1.6, tilt: 0 },
    ];
    this.setState({ gardenBloomLevel: nextBloom, lastActivityAt: Date.now() });
    if (source === 'user') {
      const key: LandmarkEventKey =
        nextBloom === 1 ? 'watering_1' : nextBloom === 2 ? 'watering_2' : 'watering_3';
      this.speakReaction(getLandmarkReaction(key));
      this.recordPhysicalEvent(`[user watered the tiny potted sprout -> bloom level ${nextBloom}]`);
    }
  }

  public toggleLanternBoost(source: 'user' | 'companion' = 'user'): void {
    const nextBoost = !this.state.lanternBoosted;
    soundEngine.playSoftChime(nextBoost ? 880 : 620);
    const target: [number, number, number] = [2.55, 2.35, -5.0];
    this.anim.lookTarget = target;
    this.anim.gazeQueue = [
      { target, holdSec: 1.5, tilt: -0.12 },
      { target: null, holdSec: 1.6, tilt: 0 },
    ];
    this.setState({ lanternBoosted: nextBoost, lastActivityAt: Date.now() });
    if (source === 'user') {
      this.speakReaction(getLandmarkReaction(nextBoost ? 'lantern_on' : 'lantern_off'));
      this.recordPhysicalEvent(`[user toggled the gooseneck streetlamp glow=${nextBoost}]`);
      this.onUserWorldAction?.('lamp', nextBoost ? 'on' : 'off');
    }
  }

  public chimeFairyJar(
    jarIndex: number,
    source: 'user' | 'companion' = 'user',
  ): void {
    soundEngine.playFairyJarChime(jarIndex);
    const target: [number, number, number] = [2.95, 0.35, 1.55];
    this.anim.lookTarget = target;
    this.anim.gazeQueue = [
      { target, holdSec: 1.4, tilt: -0.1 },
      { target: null, holdSec: 1.5, tilt: 0 },
    ];
    if (source === 'user') {
      this.speakReaction(getLandmarkReaction('fairy_jar'));
      this.recordPhysicalEvent('[user flipped the stacked sketchbooks near the bench]');
    }
  }

  public boopToadstool(x: number, z: number): void {
    soundEngine.playGiggleBoop();
    this.anim.lookTarget = [x, 0.3, z];
    this.speakReaction(getLandmarkReaction('toadstool'));
    this.recordPhysicalEvent('[user tapped the stacked gray blocks / stones]');
  }

  public movePropPosition(
    propId: string,
    x: number,
    z: number,
    source: 'user' | 'companion' = 'user',
  ): void {
    const clamped = clampToIsland(x, z, 8.6);
    const prop = this.state.props.find((p) => p.id === propId);
    const nextProps = this.state.props.map((p) =>
      p.id === propId
        ? {
            ...p,
            position: [clamped.x, 0, clamped.z] as [number, number, number],
            lastInteractedAt: Date.now(),
          }
        : p,
    );
    this.setState({ props: nextProps, lastActivityAt: Date.now() }, true);
    if (prop) {
      this.anim.lookTarget = [clamped.x, 0.5, clamped.z];
      if (source === 'user') {
        this.speakReaction(getMovePropReaction(prop.name));
      }
    }
  }

  public cycleCameraFocus(): void {
    const order: CameraFocusMode[] = ['auto', 'wide', 'floor', 'easel'];
    const idx = order.indexOf(this.state.cameraFocus);
    const next = order[(idx + 1) % order.length];
    this.setState({ cameraFocus: next, autoCameraTarget: null });
  }

  public setCameraFocus(cameraFocus: CameraFocusMode): void {
    this.setState({ cameraFocus });
  }

  public setAutoCameraTarget(target: [number, number, number] | null): void {
    this.setState({ autoCameraTarget: target });
  }

  public setActiveDrawer(activeDrawer: WorldStoreState['activeDrawer']): void {
    this.setState({
      activeDrawer,
      drawMode: activeDrawer !== 'none' ? false : this.state.drawMode,
      lastActivityAt: Date.now(),
    });
  }

  public selectProp(propId: string | null): void {
    this.setState({ selectedPropId: propId, lastActivityAt: Date.now() });
  }

  public spawnBuiltInProp(
    kind: BuiltInPropKind,
    noteText?: string,
    source: 'user' | 'companion' = 'user',
  ): WorldProp {
    const existingCount = this.state.props.filter((p) => p.kind === kind).length;
    const labels: Record<BuiltInPropKind, string> = {
      music_box: 'carousel music box',
      dice: 'ink die',
      ball: 'gray ball',
      paper_plane: 'paper plane',
      teacup: 'porcelain teacup',
      sticky_note: 'paper note',
      pinwheel: 'paper pinwheel',
      bell: 'hand bell',
      telescope: 'sky telescope',
      bubble_wand: 'bubble wand',
      ukulele: 'small ukulele',
      camera: 'rangefinder camera',
    };

    const prop: WorldProp = {
      id: `${kind}_${Date.now().toString(36).slice(-4)}`,
      kind,
      name: existingCount > 0 ? `${labels[kind]} ${existingCount + 1}` : labels[kind],
      position: pickPropDropPosition(this.state.props),
      rotationY: (Math.random() - 0.5) * 0.8,
      colorBloom: 0,
      active: false,
      diceValue: kind === 'dice' ? Math.floor(Math.random() * 6) + 1 : undefined,
      noteText:
        kind === 'sticky_note'
          ? (noteText?.trim() || 'mi').slice(0, 80)
          : undefined,
      createdAt: Date.now(),
    };

    const nextProps = [...this.state.props.slice(-17), prop];
    this.setState(
      source === 'user'
        ? { props: nextProps, selectedPropId: prop.id }
        : { props: nextProps },
      true,
    );
    soundEngine.playPaperPop();
    this.anim.lookTarget = [prop.position[0], 0.55, prop.position[2]];
    this.anim.gazeQueue = buildPropDoubleTakeSequence(prop.position, false);
    if (source === 'user') {
      this.speakReaction(getSpawnPropReaction(prop.name));
      this.recordPhysicalEvent(`[user placed ${prop.name} (id: ${prop.id})]`);
    }
    return prop;
  }

  public spawnCustomStandee(
    name: string,
    svg: string,
    accentColor = '#8fa68a',
  ): WorldProp {
    const cleanSvg = sanitizeStandeeSvg(svg, accentColor);
    const prop: WorldProp = {
      id: `standee_${Date.now().toString(36).slice(-4)}`,
      kind: 'standee',
      name: name.trim().slice(0, 40) || 'paper cutout',
      position: pickPropDropPosition(this.state.props),
      rotationY: (Math.random() - 0.5) * 0.5,
      colorBloom: 1,
      active: true,
      svg: cleanSvg,
      accentColor,
      createdAt: Date.now(),
    };
    const nextProps = [...this.state.props.slice(-17), prop];
    this.setState({ props: nextProps, selectedPropId: prop.id }, true);
    soundEngine.playPaperPop();
    return prop;
  }

  public updateProp(propId: string, patch: Partial<WorldProp>): void {
    const nextProps = this.state.props.map((p) =>
      p.id === propId ? { ...p, ...patch, lastInteractedAt: Date.now() } : p,
    );
    this.setState({ props: nextProps }, true);
  }

  public removeProp(propId: string): void {
    const removed = this.state.props.find((p) => p.id === propId);
    const nextProps = this.state.props.filter((p) => p.id !== propId);
    this.setState(
      {
        props: nextProps,
        selectedPropId:
          this.state.selectedPropId === propId ? null : this.state.selectedPropId,
        ...(removed?.kind === 'ball' ? { originalBallRemoved: true } : {}),
      },
      true,
    );
  }

  private clearCarouselTimers(): void {
    if (this.carouselWindTimer !== null) {
      clearTimeout(this.carouselWindTimer);
      this.carouselWindTimer = null;
    }
    if (this.carouselSitTimer !== null) {
      clearTimeout(this.carouselSitTimer);
      this.carouselSitTimer = null;
    }
    this.carouselCrankTimers.forEach((id) => clearTimeout(id));
    this.carouselCrankTimers = [];
  }

  public windCarousel(actor: 'user' | 'companion' = 'user'): void {
    soundEngine.unlock();
    this.clearCarouselTimers();
    soundEngine.stopCarouselWaltz();

    this.anim.isSitting = false;
    this.anim.isNapping = false;
    this.anim.isDrawing = false;
    this.anim.isWindingCarousel = true;
    this.anim.heldProp = 'none';
    this.anim.isCarrying = false;
    this.commandWalkTo(LANDMARKS.carouselFront.x, LANDMARKS.carouselFront.z, false);
    this.anim.lookTarget = [LANDMARKS.carousel.x, 0.55, LANDMARKS.carousel.z];

    this.setState({
      carouselPresent: true,
      carouselWinding: true,
      carouselSpinning: false,
      carouselEnergy: 0.25,
      heldProp: 'none',
      mood: 'curious',
      lastActivityAt: Date.now(),
    });

    if (actor === 'user') {
      this.recordPhysicalEvent('[user wound the red-and-white carousel music box]');
    }
    this.onWorldEvent?.(`${actor === 'user' ? 'User' : 'Mi'} wound the red-and-white carousel music box`, 'world');

    // Tactile ratchet clicks while Mi cranks the miniature carousel handle
    [220, 620, 1020, 1420, 1780].forEach((delay) => {
      const tid = window.setTimeout(() => {
        soundEngine.playCrankClick();
      }, delay);
      this.carouselCrankTimers.push(tid);
    });

    this.carouselWindTimer = window.setTimeout(() => {
      this.carouselWindTimer = null;
      this.anim.isWindingCarousel = false;
      this.setState({
        carouselWinding: false,
        carouselSpinning: true,
        carouselEnergy: 1,
        mood: 'happy',
        heartBurstSeq: this.state.heartBurstSeq + 1,
      });
      this.speakReaction({
        text: '...there it goes. listen.',
        mood: 'happy',
        gesture: 'hop',
        hearts: true,
        durationMs: 3600,
      });

      soundEngine.startCarouselWaltz(
        35000,
        (energy) => {
          if (this.state.carouselSpinning) {
            this.setState({ carouselEnergy: energy });
          }
        },
        () => {
          this.setState({
            carouselSpinning: false,
            carouselEnergy: 0,
            mood: 'curious',
          });
          this.speakReaction({
            text: '...again.',
            mood: 'curious',
            gesture: 'tilt',
            durationMs: 4200,
          });
        },
      );

      // After swaying happily for a few seconds, Mi often hops onto the bench to listen with dangling legs
      this.carouselSitTimer = window.setTimeout(() => {
        this.carouselSitTimer = null;
        if (this.state.carouselSpinning && !this.anim.isDrawing && !this.anim.isMoving) {
          this.commandWalkTo(LANDMARKS.benchSeat.x, LANDMARKS.benchSeat.z, true);
        }
      }, 3600);
    }, 2050);
  }

  public toggleGazebo(source: 'user' | 'slash' = 'user'): void {
    const nextEnabled = !this.state.settings.gazeboEnabled;
    this.updateSettings({ gazeboEnabled: nextEnabled }, true);
    soundEngine.playPaperPop();
    this.anim.lookTarget = [LANDMARKS.benchSeat.x, 2.2, LANDMARKS.benchSeat.z];
    this.speakReaction({
      text: nextEnabled
        ? 'oh... a little lantern pavilion over the bench!'
        : '...back to open paper sky over the bench.',
      mood: nextEnabled ? 'happy' : 'curious',
      gesture: nextEnabled ? 'hop' : 'tilt',
      hearts: nextEnabled,
      durationMs: 4000,
    });
    this.recordPhysicalEvent(
      `[${source} toggled octagonal lantern gazebo -> ${nextEnabled ? 'on' : 'off'}]`,
    );
    this.onWorldEvent?.(
      `Octagonal lantern gazebo was turned ${nextEnabled ? 'on' : 'off'} over the bench`,
      'world',
    );
  }

  public equipHeldProp(
    prop: MiHeldProp,
    source: 'user' | 'slash' | 'companion' = 'user',
  ): void {
    if (this.wateringTimer !== null) {
      clearTimeout(this.wateringTimer);
      this.wateringTimer = null;
    }
    this.anim.heldProp = prop;
    this.anim.isCarrying = prop === 'tea' || prop === 'watering_can';
    this.setState({ heldProp: prop, lastActivityAt: Date.now() });
    soundEngine.playPaperPop();

    if (prop === 'tea') {
      this.commandWalkTo(LANDMARKS.benchSeat.x, LANDMARKS.benchSeat.z, true);
      this.speakReaction({
        text: '...warm tea on the bench. quiet.',
        mood: 'happy',
        gesture: 'none',
        durationMs: 4200,
      });
      this.recordPhysicalEvent(`[${source} gave Mi a cozy mug of tea]`);
    } else if (prop === 'net') {
      this.anim.isSitting = false;
      this.speakReaction({
        text: 'got my butterfly net! tap a butterfly if you want me to swing.',
        mood: 'curious',
        gesture: 'hop',
        durationMs: 4200,
      });
      this.recordPhysicalEvent(`[${source} equipped Mi's butterfly net]`);
    } else if (prop === 'watering_can') {
      this.bloomFlowerGarden(source);
    } else if (prop === 'none' && source !== 'companion') {
      this.speakReaction({
        text: '...put it back in my pocket.',
        mood: 'curious',
        gesture: 'none',
        durationMs: 2800,
      });
    }
  }

  public catchButterfly(colorHex: string): void {
    if (this.netSwingTimer !== null) clearTimeout(this.netSwingTimer);
    if (this.caughtGreyTimer !== null) clearInterval(this.caughtGreyTimer);

    this.anim.heldProp = 'net';
    this.anim.isSwingingNet = true;
    soundEngine.playNetSwish();

    this.setState({
      heldProp: 'net',
      caughtButterfly: {
        color: colorHex,
        caughtAt: Date.now(),
        greyProgress: 0,
        noticedGrey: false,
      },
      mood: 'happy',
      lastActivityAt: Date.now(),
    });

    this.netSwingTimer = window.setTimeout(() => {
      this.netSwingTimer = null;
      this.anim.isSwingingNet = false;
    }, 680);

    this.speakReaction({
      text: 'oh! i caught one!',
      mood: 'happy',
      gesture: 'hop',
      durationMs: 3600,
    });
    this.recordPhysicalEvent('[Mi swung the butterfly net and caught a colorful butterfly]');
    this.onWorldEvent?.('Mi caught a colorful butterfly in the net', 'creature');

    // If kept caught in the net, the butterfly slowly loses its color and fades grey (Ep 8 story loop)
    this.caughtGreyTimer = window.setInterval(() => {
      const cur = this.state.caughtButterfly;
      if (!cur) {
        if (this.caughtGreyTimer !== null) {
          clearInterval(this.caughtGreyTimer);
          this.caughtGreyTimer = null;
        }
        return;
      }
      const nextGrey = Math.min(1, cur.greyProgress + 0.08);
      const shouldNotice = nextGrey >= 0.56 && !cur.noticedGrey;
      this.setState({
        caughtButterfly: {
          ...cur,
          greyProgress: nextGrey,
          noticedGrey: cur.noticedGrey || shouldNotice,
        },
        ...(shouldNotice ? { mood: 'sad' as CompanionMood } : {}),
      });
      if (shouldNotice) {
        this.speakReaction({
          text: "...it's going grey. is it sad?",
          mood: 'sad',
          gesture: 'tilt',
          durationMs: 5200,
        });
        this.recordPhysicalEvent('[Mi noticed the caught butterfly is fading grey and seems sad]');
      }
      if (nextGrey >= 1 && this.caughtGreyTimer !== null) {
        clearInterval(this.caughtGreyTimer);
        this.caughtGreyTimer = null;
      }
    }, 1200);
  }

  public releaseCaughtButterfly(): void {
    if (this.caughtGreyTimer !== null) {
      clearInterval(this.caughtGreyTimer);
      this.caughtGreyTimer = null;
    }
    const hadCaught = Boolean(this.state.caughtButterfly);
    const nextTrust = Math.min(1, this.state.butterflyTrust + (hadCaught ? 0.45 : 0.2));
    this.anim.heldProp = 'none';
    this.anim.isCarrying = false;
    this.anim.isSwingingNet = false;
    soundEngine.playSoftChime(880);

    this.setState({
      caughtButterfly: null,
      heldProp: 'none',
      butterflyTrust: nextTrust,
      butterflyBurstSeq: this.state.butterflyBurstSeq + 1,
      heartBurstSeq: this.state.heartBurstSeq + 1,
      mood: 'happy',
      lastActivityAt: Date.now(),
    });
    this.speakReaction({
      text: hadCaught
        ? '...fly free. oh—look, they want to land near me now!'
        : '...go ahead, little butterflies, fly anywhere you want.',
      mood: 'happy',
      gesture: 'hop',
      hearts: true,
      durationMs: 4600,
    });
    this.recordPhysicalEvent('[Mi released the butterfly; butterflies now trust her more]');
    this.onWorldEvent?.('Mi released the butterfly so it could fly free', 'creature');
  }

  public notifyButterflyPerched(anchor: 'hat' | 'hand'): void {
    this.anim.butterflyPerchOnMi = anchor;
    const now = Date.now();
    if (now - this.lastButterflyPerchNoteAt < 12000) return;
    this.lastButterflyPerchNoteAt = now;
    if (this.state.isThinking || this.anim.isDrawing || this.state.carouselWinding) return;

    this.speakReaction({
      text:
        anchor === 'hat'
          ? "...one's on my hat."
          : '...shh. a butterfly landed right on my hand.',
      mood: 'curious',
      gesture: 'tilt',
      durationMs: 4000,
    });
  }

  public clearButterflyPerch(): void {
    this.anim.butterflyPerchOnMi = 'none';
  }

  public releaseButterflyFlutter(): void {
    const nextCount = Math.min(10, Math.max(5, this.state.butterflyCount + 2));
    soundEngine.playWindChimes();
    this.setState({
      butterflyCount: nextCount,
      butterflyBurstSeq: this.state.butterflyBurstSeq + 1,
      mood: 'happy',
      lastActivityAt: Date.now(),
    });
    this.speakReaction({
      text: 'ooh... so many colorful paper butterflies!',
      mood: 'happy',
      gesture: 'hop',
      hearts: true,
      durationMs: 4000,
    });
    this.recordPhysicalEvent(`[user spawned origami butterflies -> ${nextCount} fluttering]`);
    this.onWorldEvent?.(`More origami butterflies appeared (${nextCount} fluttering)`, 'creature');
  }

  public spawnBallWithIdentity(): WorldProp {
    const hasExistingBall = this.state.props.some((p) => p.kind === 'ball');
    const nextGen =
      this.state.originalBallRemoved || hasExistingBall
        ? this.state.ballGeneration + 1
        : this.state.ballGeneration;
    const reaction = resolveBallIdentityReaction(nextGen);

    const prop: WorldProp = {
      id: `ball_gen${nextGen}_${Date.now().toString(36).slice(-4)}`,
      kind: 'ball',
      name: nextGen <= 1 ? 'white ball' : `replacement ball #${nextGen}`,
      position: hasExistingBall
        ? pickPropDropPosition(this.state.props)
        : [2.45, 0, -1.65],
      rotationY: (Math.random() - 0.5) * 0.6,
      colorBloom: 0,
      active: false,
      createdAt: Date.now(),
    };

    const nextProps = [...this.state.props.slice(-17), prop];
    this.setState(
      {
        props: nextProps,
        selectedPropId: prop.id,
        ballGeneration: nextGen,
        originalBallRemoved: false,
        mood: reaction.mood,
        lastActivityAt: Date.now(),
      },
      true,
    );
    soundEngine.playPaperPop();
    this.anim.lookTarget = [prop.position[0], 0.45, prop.position[2]];
    this.anim.gazeQueue = buildPropDoubleTakeSequence(prop.position, false);
    this.speakReaction({
      text: reaction.text,
      mood: reaction.mood,
      gesture: reaction.isReplacement ? 'tilt' : 'hop',
      durationMs: 4600,
    });
    this.recordPhysicalEvent(
      `[user spawned ${prop.name} (generation ${nextGen}, original=${!reaction.isReplacement})]`,
    );
    this.onWorldEvent?.(
      reaction.isReplacement
        ? `User spawned replacement ball #${nextGen} (not the original #1 ball)`
        : 'User spawned the original white ball (#1)',
      'world',
    );
    return prop;
  }

  public removeBallsWithIdentity(): void {
    const hadBall = this.state.props.some((p) => p.kind === 'ball');
    const nextProps = this.state.props.filter((p) => p.kind !== 'ball');
    soundEngine.playPaperPop();
    this.setState(
      {
        props: nextProps,
        originalBallRemoved: true,
        selectedPropId: null,
        mood: 'sad',
        lastActivityAt: Date.now(),
      },
      true,
    );
    this.speakReaction({
      text: hadBall
        ? '...hey! where did my ball go?'
        : "...it's already gone. i liked that first ball.",
      mood: 'sad',
      gesture: 'tilt',
      durationMs: 4400,
    });
    this.recordPhysicalEvent('[user removed the ball from the paper world]');
    this.onWorldEvent?.('User removed the ball from the world', 'world');
  }

  public bloomFlowerGarden(source: 'user' | 'slash' | 'companion' = 'user'): void {
    if (this.wateringTimer !== null) {
      clearTimeout(this.wateringTimer);
      this.wateringTimer = null;
    }
    const nextFlowers = Math.min(4, this.state.gardenFlowers + 1);
    const nextBloom = (this.state.gardenBloomLevel % 3) + 1;

    this.anim.isSitting = false;
    this.anim.heldProp = 'watering_can';
    this.anim.isCarrying = true;
    this.commandWalkTo(LANDMARKS.gardenFront.x, LANDMARKS.gardenFront.z, false);
    this.anim.lookTarget = [LANDMARKS.garden.x, 0.35, LANDMARKS.garden.z];
    soundEngine.playWaterSplash();

    this.setState({
      gardenFlowers: nextFlowers,
      gardenBloomLevel: nextBloom,
      heldProp: 'watering_can',
      mood: 'happy',
      lastActivityAt: Date.now(),
    });

    this.speakReaction({
      text:
        nextFlowers >= 4
          ? 'all four little flowers are open now! so bright against the white paper.'
          : 'drip, drip... ooh, another colorful little flower bloomed!',
      mood: 'happy',
      gesture: 'hop',
      hearts: nextFlowers >= 4,
      durationMs: 4200,
    });
    this.recordPhysicalEvent(
      `[${source} watered the 2x2 flower garden -> ${nextFlowers}/4 flowers blooming]`,
    );
    this.onWorldEvent?.(
      `Flower garden was watered (${nextFlowers}/4 flowers blooming)`,
      'world',
    );

    this.wateringTimer = window.setTimeout(() => {
      this.wateringTimer = null;
      if (this.state.heldProp === 'watering_can') {
        this.anim.heldProp = 'none';
        this.anim.isCarrying = false;
        this.setState({ heldProp: 'none' });
      }
    }, 4500);
  }

  public interactWithProp(
    propId: string,
    interaction: 'wind' | 'inspect' | 'kick' | 'roll' | 'sip' | 'toggle_color',
    actor: 'user' | 'companion' = 'user',
  ): WorldProp | null {
    const prop = this.state.props.find((p) => p.id === propId);
    if (!prop) return null;

    let patch: Partial<WorldProp> = {};
    let eventNote = '';
    let nextActiveForSpeech: boolean | undefined = prop.active;
    let rolledForSpeech: number | undefined = prop.diceValue;

    if (prop.kind === 'music_box') {
      const nextActive = interaction === 'wind' ? true : !prop.active;
      nextActiveForSpeech = nextActive;
      patch = { active: nextActive, colorBloom: nextActive ? 1 : 0 };
      if (nextActive) {
        soundEngine.startMusicBox(12000);
      } else {
        soundEngine.stopMusicBox();
      }
      eventNote = `[${actor} wound ${prop.name} -> playing=${nextActive}]`;
    } else if (prop.kind === 'dice' && (interaction === 'roll' || interaction === 'kick')) {
      const rolled = Math.floor(Math.random() * 6) + 1;
      rolledForSpeech = rolled;
      patch = { diceValue: rolled, active: true, colorBloom: 1 };
      soundEngine.playDiceClatter();
      eventNote = `[${actor} rolled ${prop.name} -> ${rolled}]`;
    } else if (prop.kind === 'ball') {
      patch = { active: true, colorBloom: 1 };
      soundEngine.playSoftChime(390);
      eventNote = `[${actor} kicked ${prop.name}]`;
    } else if (prop.kind === 'paper_plane') {
      patch = { active: true, colorBloom: 1 };
      soundEngine.playPaperPop();
      eventNote = `[${actor} threw ${prop.name}]`;
    } else if (prop.kind === 'teacup') {
      patch = { active: true, colorBloom: 1 };
      soundEngine.playSoftChime(780);
      if (actor === 'companion') {
        this.setMood('happy');
      }
      eventNote = `[${actor} sipped ${prop.name}]`;
    } else if (prop.kind === 'sticky_note') {
      patch = { active: true, colorBloom: prop.colorBloom > 0.5 ? 0 : 1 };
      soundEngine.playPaperPop();
      eventNote = `[${actor} tapped ${prop.name} ("${prop.noteText || ''}")]`;
    } else if (prop.kind === 'pinwheel') {
      patch = { active: true, colorBloom: 1 };
      soundEngine.playWindWhoosh();
      eventNote = `[${actor} spun ${prop.name}]`;
    } else if (prop.kind === 'bell') {
      patch = { active: true, colorBloom: 1 };
      soundEngine.playBellChime();
      // Ringing the brass bell summons Pip right over!
      const angleToCenter = Math.atan2(-prop.position[0], -prop.position[2]);
      this.commandWalkTo(
        prop.position[0] + Math.sin(angleToCenter) * 0.9,
        prop.position[2] + Math.cos(angleToCenter) * 0.9,
        false,
      );
      eventNote = `[${actor} rang ${prop.name} to summon Mi]`;
    } else if (prop.kind === 'telescope') {
      nextActiveForSpeech = !prop.active;
      patch = { active: nextActiveForSpeech, colorBloom: 1 };
      soundEngine.playSoftChime(740);
      eventNote = `[${actor} peered through ${prop.name} during ${this.state.settings.timeOfDay}]`;
    } else if (prop.kind === 'bubble_wand') {
      patch = { active: true, colorBloom: 1 };
      soundEngine.playBubblePop();
      eventNote = `[${actor} blew soap bubbles with ${prop.name}]`;
    } else if (prop.kind === 'ukulele') {
      patch = { active: true, colorBloom: 1 };
      soundEngine.playUkuleleStrum();
      eventNote = `[${actor} strummed ${prop.name}]`;
    } else if (prop.kind === 'camera') {
      patch = { active: true, colorBloom: 1 };
      soundEngine.playShutterClick();
      eventNote = `[${actor} snapped a photo with ${prop.name}]`;
    } else {
      const bloom = prop.colorBloom > 0.5 ? 0 : 1;
      nextActiveForSpeech = bloom === 1;
      patch = { active: bloom === 1, colorBloom: bloom };
      soundEngine.playPaperPop();
      eventNote = `[${actor} inspected ${prop.name}]`;
    }

    this.updateProp(propId, patch);
    this.emitPropTrigger(propId, interaction);
    if (actor === 'user') {
      if (prop.kind !== 'bell') {
        this.anim.lookTarget = [prop.position[0], 0.55, prop.position[2]];
        this.anim.gazeQueue = buildPropDoubleTakeSequence(
          prop.position,
          prop.kind === 'music_box' && Boolean(nextActiveForSpeech),
        );
      } else {
        this.anim.gazeQueue = buildWorldSurveySequence([prop.position], Date.now() * 0.001);
      }
      this.speakReaction(
        getPropReaction({
          kind: prop.kind,
          name: prop.name,
          active: nextActiveForSpeech,
          diceValue: rolledForSpeech,
          noteText: prop.noteText,
          timeOfDay: this.state.settings.timeOfDay,
        }),
      );
      if (eventNote) {
        this.recordPhysicalEvent(eventNote);
      }
      this.onUserWorldAction?.('toy_play', prop.kind);
    }

    return this.state.props.find((p) => p.id === propId) ?? null;
  }

  public addMemory(text: string, kind: 'fact' | 'rule' = 'fact'): void {
    const clean = text.trim().slice(0, 200);
    if (!clean) return;
    if (
      this.state.memories.some(
        (m) => m.text.toLowerCase() === clean.toLowerCase(),
      )
    ) {
      return;
    }
    const inferredKind: 'fact' | 'rule' =
      kind === 'rule' || /\b(rule|never|don't|do not|must|only one|no cheating)\b/i.test(clean)
        ? 'rule'
        : 'fact';
    const item: MemoryItem = {
      id: `mem_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`,
      text: clean,
      kind: inferredKind,
      createdAt: Date.now(),
    };
    this.setState(
      { memories: [item, ...this.state.memories].slice(0, 48) },
      true,
    );
  }

  public removeMemory(id: string): void {
    this.setState(
      { memories: this.state.memories.filter((m) => m.id !== id) },
      true,
    );
  }

  public addDiaryEntry(text: string, mood?: CompanionMood): void {
    const clean = text.trim().slice(0, 200);
    if (!clean) return;
    const item: DiaryEntry = {
      id: `diary_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`,
      text: clean,
      mood: mood ?? this.state.mood,
      createdAt: Date.now(),
    };
    this.setState({ diary: [item, ...this.state.diary].slice(0, 40) }, true);
  }

  public saveCurrentSketch(target: CanvasTarget, title?: string): SavedSketch | null {
    const bridge = this.canvases[target];
    if (!bridge) return null;
    const dataUrl = bridge.getRawDataUrl();
    const item: SavedSketch = {
      id: `sketch_${Date.now()}`,
      title: (title?.trim() || `${target} sketch ${this.state.sketches.length + 1}`).slice(0, 48),
      target,
      dataUrl,
      createdAt: Date.now(),
    };
    this.setState({ sketches: [item, ...this.state.sketches].slice(0, 20) }, true);
    soundEngine.playPaperPop();
    this.speakReaction(getStudioActionReaction('save_sketch'));
    return item;
  }

  public loadSavedSketch(sketchId: string, destination?: CanvasTarget): void {
    const sketch = this.state.sketches.find((s) => s.id === sketchId);
    if (!sketch) return;
    const target = destination ?? sketch.target;
    const bridge = this.canvases[target];
    if (bridge) {
      bridge.loadDataUrl(sketch.dataUrl);
      this.markCanvasDirty(target);
      soundEngine.playPaperPop();
    }
  }

  public deleteSavedSketch(sketchId: string): void {
    this.setState(
      { sketches: this.state.sketches.filter((s) => s.id !== sketchId) },
      true,
    );
  }

  public updateSettings(patch: Partial<CompanionSettings>, silent = false): void {
    const prev = this.state.settings;
    const adjustedPatch: Partial<CompanionSettings> = { ...patch };
    // Quick preset click (timeOfDay without explicit clockMode/manualHour) jumps circadian hour smoothly
    if (
      patch.timeOfDay &&
      patch.timeOfDay !== prev.timeOfDay &&
      patch.manualHour === undefined &&
      patch.clockMode === undefined
    ) {
      adjustedPatch.manualHour = timeOfDayPresetToHour(patch.timeOfDay);
      adjustedPatch.clockMode = 'manual';
      this.anim.circadianHour = adjustedPatch.manualHour;
    } else if (typeof patch.manualHour === 'number') {
      this.anim.circadianHour = patch.manualHour;
    }

    const nextSettings = { ...prev, ...adjustedPatch };
    if (typeof patch.muted === 'boolean') {
      soundEngine.setMuted(patch.muted);
    }
    if (typeof patch.ambientMusic === 'boolean') {
      soundEngine.setAmbientMusicEnabled(patch.ambientMusic);
    }
    if (typeof patch.masterVolume === 'number') {
      soundEngine.setMasterVolume(patch.masterVolume);
    }
    if (patch.voicePitch) {
      soundEngine.setVoicePitch(patch.voicePitch);
    }
    this.setState({ settings: nextSettings }, true);

    if (!silent) {
      if (patch.timeOfDay && patch.timeOfDay !== prev.timeOfDay) {
        const key: LandmarkEventKey =
          patch.timeOfDay === 'morning'
            ? 'time_morning'
            : patch.timeOfDay === 'golden'
              ? 'time_golden'
              : 'time_twilight';
        this.speakReaction(getLandmarkReaction(key));
      } else if (patch.weather && patch.weather !== prev.weather) {
        this.onUserWorldAction?.('weather', patch.weather);
        const key: LandmarkEventKey =
          patch.weather === 'petals'
            ? 'weather_petals'
            : patch.weather === 'drizzle'
              ? 'weather_drizzle'
              : 'weather_breeze';
        this.speakReaction(getLandmarkReaction(key));
      } else if (patch.hairColor && patch.hairColor !== prev.hairColor) {
        this.speakReaction(getLandmarkReaction('wardrobe_hair'));
      } else if (patch.outfitTheme && patch.outfitTheme !== prev.outfitTheme) {
        this.speakReaction(getLandmarkReaction('wardrobe_outfit'));
      }
    }
  }

  public triggerGesture(gesture: CompanionGesture): void {
    this.anim.activeGesture = gesture;
    this.anim.gestureStartedAt = performance.now();
  }

  public setLastLocalRouteFeedback(feedback: LocalRouteFeedback | null): void {
    this.setState({ lastLocalRouteFeedback: feedback });
  }

  public setDoodleTeachPrompt(prompt: DoodleTeachPrompt | null): void {
    this.setState({ doodleTeachPrompt: prompt });
  }

  public exportSaveJson(includeCortex = true): string {
    const payload: PersistedWorldData = {
      version: 1,
      mood: this.state.mood,
      props: this.state.props,
      memories: this.state.memories,
      diary: this.state.diary,
      sketches: this.state.sketches,
      floorDataUrl: this.canvases.floor?.getRawDataUrl() ?? this.state.floorDataUrl,
      easelDataUrl: this.canvases.easel?.getRawDataUrl() ?? this.state.easelDataUrl,
      transcript: this.state.transcript,
      settings: this.state.settings,
      ...(includeCortex && this.onExportMindData ? { cortexMind: this.onExportMindData() } : {}),
    };
    return JSON.stringify(payload, null, 2);
  }

  public importSaveJson(rawText: string): { ok: true } | { ok: false; error: string } {
    try {
      const parsed = JSON.parse(rawText);
      const validated = validatePersistedWorldData(parsed);
      if (!validated.ok) return validated;
      const d = validated.data;
      soundEngine.setMuted(d.settings.muted);
      soundEngine.setAmbientMusicEnabled(d.settings.ambientMusic);
      soundEngine.setMasterVolume(d.settings.masterVolume);
      soundEngine.setVoicePitch(d.settings.voicePitch);
      this.setState(
        {
          mood: d.mood,
          props: d.props,
          memories: d.memories,
          diary: d.diary,
          sketches: d.sketches,
          transcript: d.transcript,
          settings: d.settings,
          floorDataUrl: d.floorDataUrl,
          easelDataUrl: d.easelDataUrl,
        },
        true,
      );
      this.canvases.floor?.loadDataUrl(d.floorDataUrl);
      this.canvases.easel?.loadDataUrl(d.easelDataUrl);
      if (d.cortexMind && this.onImportMindData) {
        this.onImportMindData(d.cortexMind);
      }
      return { ok: true };
    } catch {
      return { ok: false, error: 'Could not parse JSON save file.' };
    }
  }

  public clearAllMemoryAndWorld(): void {
    const fresh = createDefaultPersistedData();
    this.clearCarouselTimers();
    if (this.caughtGreyTimer !== null) {
      clearInterval(this.caughtGreyTimer);
      this.caughtGreyTimer = null;
    }
    soundEngine.stopMusicBox();
    soundEngine.stopCarouselWaltz();
    this.anim.isWindingCarousel = false;
    this.anim.isSwingingNet = false;
    this.anim.isCarrying = false;
    this.anim.heldProp = 'none';
    this.anim.butterflyPerchOnMi = 'none';
    this.canvases.floor?.clear();
    this.canvases.easel?.clear();
    this.setState(
      {
        mood: fresh.mood,
        props: [],
        memories: fresh.memories,
        diary: fresh.diary,
        sketches: [],
        transcript: [],
        floorDataUrl: null,
        easelDataUrl: null,
        selectedPropId: null,
        recentEvents: [],
        carouselSpinning: false,
        carouselWinding: false,
        carouselEnergy: 0,
        ballGeneration: 1,
        originalBallRemoved: false,
        butterflyTrust: 0,
        caughtButterfly: null,
        gardenFlowers: 1,
        heldProp: 'none',
        speechText: '...a blank page again. nice.',
        speechFullText: '...a blank page again. nice.',
        speechVisible: true,
      },
      true,
    );
  }

  private scheduleSave(): void {
    if (typeof window === 'undefined') return;
    if (this.saveTimer !== null) {
      clearTimeout(this.saveTimer);
    }
    this.saveTimer = window.setTimeout(() => {
      this.saveTimer = null;
      try {
        // Keep localStorage world autosave compact (neural weights live in IndexedDB!)
        window.localStorage.setItem(STORAGE_KEY, this.exportSaveJson(false));
      } catch {
        /* ignore quota exceeded */
      }
    }, 350);
  }
}

export const worldStore = new WorldStore();

export function useWorldStore<T>(selector: (state: WorldStoreState) => T): T {
  return useSyncExternalStore(
    worldStore.subscribe,
    () => selector(worldStore.getState()),
    () => selector(worldStore.getState()),
  );
}
