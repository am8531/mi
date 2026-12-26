import { useSyncExternalStore } from 'react';
import { miConfigRef } from '../config/miTuneConfig';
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
  FocusTargetInfo,
  InkColor,
  MemoryItem,
  MiHeldProp,
  PersistedWorldData,
  RoutingTier,
  SavedSketch,
  TranscriptMessage,
  WorldProp,
} from '../types';
import {
  selectEscalatingPokeExpression,
  selectProgressingCaressExpression,
  type MiHandPoseId,
} from '../character/miExpressionRig';
import {
  createFocusTargetFromLandmark,
  FOCUS_LANDMARK_SPECS,
  nextUserCameraFocusMode,
} from '../scene/cameraFocusMath';
import { getCachedPropBounds } from '../scene/propBoundsRegistry';
import { sanitizeSpokenText } from '../ai/actionSchema';
import { resolveBallIdentityReaction } from '../ai/slashCommands';
import { timeOfDayPresetToHour } from '../utils/circadian';
import {
  clampToIsland,
  LANDMARKS,
  pickPropDropPosition,
  relocatePropsAwayFromStaticObstacles,
} from '../utils/navigation';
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
import { miSensoryContext } from '../brain/miSensoryContext';
import {
  QUESTION_EMOTE_TTL_MS,
  SPEECH_AUTO_FADE_MS,
  canAcceptSpeechTrigger,
  canTriggerQuestionEmote,
  createSpeechQueueState,
  isShortRefusalText,
  markSpeechFinished,
  markSpeechStarted,
  type PhysicsBlock,
  type SpeechPriority,
  type SpeechQueueState,
} from '../scene/yumiSpringRig';
import {
  getLandmarkReaction,
  getMovePropReaction,
  getPropReaction,
  getSpawnPropReaction,
  getStudioActionReaction,
  type LandmarkEventKey,
  type PipReaction,
  type StudioActionKey,
} from '../data/pipDialogue';
import {
  MI_CARESS_SPEECH_COOLDOWN_MS,
  selectMiCaressReaction,
  selectMiPokeReaction,
  type MiInteractionType,
} from '../scene/miTouchGesture';
import {
  CARESS_AFTERGLOW_TTL_MS,
  CARESS_HEART_GLYPH_TTL_MS,
  DEFAULT_TIMED_REACTION_TTL_MS,
  POKE_REACTION_TTL_MS,
} from '../scene/miExpressionPriority';
import {
  deduplicateMemoryList,
  upsertDeduplicatedMemory,
} from '../brain/miMemoryUtils';
import { miActiveInference } from '../brain/miActiveInference';
import { miEmotionState } from '../brain/miEmotionState';
import { miBrainWorker } from '../brain/miBrainWorker';
import { carouselStore } from './carouselStore';
import {
  pickCaressDialogueBundle,
  pickPokeDialogueBundle,
} from '../brain/miDialogueBank';
import { splitLeadingEllipsisBeat } from '../brain/cognitiveJsonSchema';
import { renderSketchThumbnailDataUrl } from '../utils/inkEngine';
import { getEffectiveButterflyCount } from '../scene/raycastVisibility';

export interface TypewriterTimingProfile {
  baseCharMs: number;
  leadBeatMs: number;
  blipStride: number;
  isSlowMood: boolean;
  isShyMood: boolean;
  isClippedMood: boolean;
  isLivelyMood: boolean;
}

export function computeTypewriterTiming(
  mood: CompanionMood,
  voiceHintRaw: string,
  configuredCharMs = 32,
  scale = 1,
): TypewriterTimingProfile {
  const hint = voiceHintRaw.toLowerCase();
  const isSlowMood =
    mood === 'sad' ||
    mood === 'sleepy' ||
    hint.includes('wistful') ||
    hint.includes('lonely') ||
    hint.includes('gloomy') ||
    hint.includes('sleepy') ||
    hint.includes('soft') ||
    hint.includes('dreamy');
  const isClippedMood =
    mood === 'annoyed' ||
    mood === 'smug' ||
    hint.includes('pout') ||
    hint.includes('huffy') ||
    hint.includes('sulky') ||
    hint.includes('tsundere');
  const isShyMood =
    hint.includes('shy') || hint.includes('fluster') || hint.includes('awkward');
  const isLivelyMood =
    mood === 'happy' ||
    mood === 'surprised' ||
    hint.includes('playful') ||
    hint.includes('joy') ||
    hint.includes('sparkle');

  const safeConfigured = Math.max(20, configuredCharMs);
  const rawBase = isSlowMood
    ? Math.round(safeConfigured * 1.42)
    : isShyMood
      ? Math.round(safeConfigured * 1.24)
      : isClippedMood
        ? Math.max(22, Math.round(safeConfigured * 0.92))
        : isLivelyMood
          ? Math.max(24, Math.round(safeConfigured * 0.98))
          : Math.round(safeConfigured * 1.08);
  const baseCharMs = Math.max(18, Math.round(rawBase * Math.max(0.5, scale)));
  const leadBeatMs = isSlowMood ? 380 : isShyMood ? 320 : isClippedMood ? 220 : 270;
  const blipStride = isSlowMood ? 3 : isClippedMood ? 2 : 3;

  return {
    baseCharMs,
    leadBeatMs,
    blipStride,
    isSlowMood,
    isShyMood,
    isClippedMood,
    isLivelyMood,
  };
}

export function computeTypewriterStepDelayMs(
  ch: string,
  nextCh: string,
  timing: TypewriterTimingProfile,
): number {
  const isEllipsisMid = ch === '.' && nextCh === '.';
  if (isEllipsisMid) {
    return timing.isSlowMood ? 150 : 110;
  }
  if (ch === '.' || ch === '?' || ch === '!') {
    return timing.isSlowMood ? 310 : timing.isClippedMood ? 195 : 245;
  }
  if (ch === '—' || ch === '–' || ch === ';') {
    return timing.isShyMood || timing.isSlowMood ? 185 : 140;
  }
  if (ch === ',') {
    return timing.isSlowMood ? 130 : 95;
  }
  return timing.baseCharMs;
}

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
  getInkStrokeCount: () => number;
  hasInk: () => boolean;
  getInkCentroidWorld: () => [number, number, number] | null;
  beginAutoSketch?: (clearFirst?: boolean) => void;
  drawAutoStrokeSegment?: (
    from: [number, number],
    to: [number, number],
    color: string,
    width: number,
  ) => void;
  finishAutoSketch?: () => void;
  getLastUserDrawAt?: () => number;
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
  focusTarget: FocusTargetInfo | null;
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
  lastTouchInteraction: MiInteractionType;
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
  physicsBlockCount: number;
  portableLanternLit: boolean;
  portableLanternCarried: boolean;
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
  private pokeCursor = 0;
  private caressCursor = 0;
  private lastCaressSpeechAt = 0;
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
  public onUserInterrupt: ((reason: string) => void) | null = null;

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
    manualSecondaryEmotion: null,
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
    isSittingOnGround: false,
    bonkedUntil: 0,
    startledUntil: 0,
    poutTurnAwaySeq: 0,
    hopTriggerSeq: 0,
    hopTriggerStrength: 1,
    butterflyFocusPos: null,
    questionEmoteUntil: 0,
    questionEmoteSeq: 0,
    focusTarget: null,
    focusUpdatedAt: 0,
    cameraMovingAt: 0,
    headGazeOrigin: [0, 1.0, -0.6],
    activeGazeWorldTarget: [0, 0.72, 1.8],
    hasActiveGazeWorldTarget: false,
    liveGazeSource: 'idle',
    liveGazeWorldX: 0,
    liveGazeWorldY: 0.9,
    liveGazeWorldZ: 1.5,
    liveGazeHeadYaw: 0,
    caressOrbitLocked: false,
    pokeReactionUntil: 0,
    pokeReactionSeq: 0,
    pokeEmoteKind: 'exclaim',
    pokeEmotionKind: 'startled_pinprick',
    pokeHandPose: 'hands_startled_flinch',
    suppressHeartsUntil: 0,
    caressLeanUntil: 0,
    caressLeanDir: 1,
    caressSquishSeq: 0,
    caressEmotionUntil: 0,
    caressHeartUntil: 0,
    caressEmotionKind: 'gentle_smile',
    caressHandPose: 'hands_rest',
    reactionEmotion: null,
    reactionExpiresAt: 0,
    reactionEmoteGlyph: null,
    reactionHandPose: null,
    chatExpressionLockUntil: 0,
    chatFocused: false,
    userTypingAt: 0,
    lastActionIntent: null,
    lastActionLabel: null,
    lastActionStatus: 'idle',
    lastActionUpdatedAt: 0,
    soloActionPose: 'none',
    autonomousActivityLabel: null,
    autonomousActivityCategory: null,
    ballWorldPos: null,
    ballKickSeq: 0,
    ballKickVel: [0, 0, 0],
  };

  private speechQueue: SpeechQueueState = createSpeechQueueState(Date.now());
  private lastQuestionEmoteAt = 0;

  // Mutable 60fps physics blocks array (max 4 blocks; zero React re-renders during gravity/stacking!)
  public physicsBlocks: PhysicsBlock[] = [];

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
    soundEngine.setVoiceBlipsEnabled(persisted.settings.voiceBlipsEnabled);
    soundEngine.setAmbientMusicEnabled(persisted.settings.ambientMusic);
    soundEngine.setMasterVolume(persisted.settings.masterVolume);
    soundEngine.setVoicePitch(persisted.settings.voicePitch);

    this.state = {
      mood: persisted.mood,
      props: persisted.props,
      memories: deduplicateMemoryList(persisted.memories, undefined, 48),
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
      focusTarget: null,
      speechText: "...oh. hi. didn't know anyone else was here.",
      speechFullText: "...oh. hi. didn't know anyone else was here.",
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
      lastTouchInteraction: 'none',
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
      butterflyCount: 3,
      butterflyBurstSeq: 0,
      butterflyTrust: 0,
      caughtButterfly: null,
      gardenFlowers: 1,
      heldProp: 'none',
      physicsBlockCount: 0,
      portableLanternLit: true,
      portableLanternCarried: false,
    };

    // Auto-fade the initial welcome greeting cleanly after 4.5s and start the ambient cooldown
    const bootNow = Date.now();
    markSpeechFinished(this.speechQueue, bootNow);
    this.speechQueue.lastAmbientAt = bootNow;
    if (typeof window !== 'undefined') {
      this.speechHideTimer = window.setTimeout(() => {
        this.speechHideTimer = null;
        this.anim.isTypingSpeech = false;
        this.anim.speechChar = '';
        this.setState({ speechVisible: false });
      }, SPEECH_AUTO_FADE_MS);
    }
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

  /**
   * Gives the bouncy ball a directional 3D kick impulse across the meadow clearing.
   * Read directly inside BouncyBallProp's `useFrame` with zero React re-renders.
   */
  public kickBall(dirX: number, dirZ: number, power = 5.4): void {
    const len = Math.hypot(dirX, dirZ) || 1;
    const speed = Math.max(1.8, Math.min(11.5, power));
    this.anim.ballKickVel[0] = (dirX / len) * speed;
    this.anim.ballKickVel[1] = 2.6 + Math.min(2.4, speed * 0.28);
    this.anim.ballKickVel[2] = (dirZ / len) * speed;
    this.anim.ballKickSeq += 1;
    soundEngine.playBallKick();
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
    const hasRealInk = bridge ? bridge.hasInk() : false;
    const dataUrl = bridge && hasRealInk ? bridge.getRawDataUrl() : null;
    const drawingObjId = target === 'floor' ? 'floor_drawing' : 'easel_drawing';
    if (!hasRealInk && this.anim.focusTarget?.id === drawingObjId) {
      this.anim.focusTarget = null;
      this.anim.lookTarget = null;
    }
    this.setState(
      {
        canvasDirtySinceTurn: {
          ...this.state.canvasDirtySinceTurn,
          [target]: hasRealInk,
        },
        lastActiveCanvas: target === 'easel' ? 'easel' : 'ground',
        floorDataUrl: target === 'floor' ? dataUrl : this.state.floorDataUrl,
        easelDataUrl: target === 'easel' ? dataUrl : this.state.easelDataUrl,
        focusTarget:
          !hasRealInk && this.state.focusTarget?.id === drawingObjId
            ? null
            : this.state.focusTarget,
        lastActivityAt: Date.now(),
      },
      true,
    );
    if (hasRealInk) {
      this.onWorldEvent?.(`Updated drawing on the ${target} canvas`, 'drawing');
      miActiveInference.recordWorldChangeDelta(
        target === 'easel' ? 'change: new sketch on easel' : 'change: new sketch on floor',
      );
    }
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
      this.anim.caressOrbitLocked ||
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
    this.anim.isSittingOnGround = false;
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
    this.anim.soloActionPose = 'none';
    this.anim.autonomousActivityLabel = null;
    this.anim.autonomousActivityCategory = null;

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

  public hasActiveChatExpressionLock(): boolean {
    const nowPerf = typeof performance !== 'undefined' ? performance.now() : Date.now();
    return (
      this.anim.reactionEmotion !== null &&
      nowPerf < this.anim.chatExpressionLockUntil &&
      nowPerf < this.anim.reactionExpiresAt
    );
  }

  public recordMiActionStatus(
    intent: string | null,
    status: CompanionAnimationState['lastActionStatus'],
    label?: string | null,
  ): void {
    this.anim.lastActionIntent = intent;
    this.anim.lastActionStatus = status;
    this.anim.lastActionLabel = label ?? (intent ? intent.replace(/_/g, ' ') : null);
    this.anim.lastActionUpdatedAt = Date.now();
  }

  public triggerTimedReaction(
    emotion: string,
    durationMs?: number,
    emoteGlyph?: CompanionAnimationState['reactionEmoteGlyph'],
    handPose?: MiHandPoseId | null,
    options?: { priority?: 'normal' | 'chat_llm' },
  ): void {
    const nowPerf = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const isChatLlm = options?.priority === 'chat_llm';
    const clean = emotion.trim().toLowerCase();

    // Never let a passive/generic reaction overwrite an active 6–8s LLM chat expression!
    if (!isChatLlm && this.hasActiveChatExpressionLock()) {
      return;
    }

    if (!clean || clean === 'neutral') {
      this.anim.reactionEmotion = null;
      this.anim.reactionExpiresAt = 0;
      this.anim.reactionEmoteGlyph = null;
      this.anim.reactionHandPose = null;
      this.anim.chatExpressionLockUntil = 0;
      return;
    }
    const configuredMs = Math.round(miConfigRef.current.bodyAudio.emoteTtlSec * 1000);
    const defaultMs = Math.max(3000, Math.min(4000, configuredMs || DEFAULT_TIMED_REACTION_TTL_MS));
    const maxTtlMs = isChatLlm ? 8500 : 5500;
    const ttlMs =
      typeof durationMs === 'number' && Number.isFinite(durationMs) && durationMs > 0
        ? Math.max(800, Math.min(maxTtlMs, durationMs))
        : defaultMs;
    this.anim.reactionEmotion = clean;
    this.anim.reactionExpiresAt = nowPerf + ttlMs;
    this.anim.reactionEmoteGlyph = emoteGlyph ?? null;
    this.anim.reactionHandPose = handPose ?? null;
    if (isChatLlm) {
      this.anim.chatExpressionLockUntil = nowPerf + ttlMs;
    }
  }

  public setMood(mood: CompanionMood, durationMs?: number): void {
    this.setState({ mood }, true);
    if (this.hasActiveChatExpressionLock()) {
      return;
    }
    if (mood === 'neutral') {
      this.anim.reactionEmotion = null;
      this.anim.reactionExpiresAt = 0;
      this.anim.reactionEmoteGlyph = null;
      this.anim.reactionHandPose = null;
    } else if (mood !== 'curious' && mood !== 'focused') {
      this.triggerTimedReaction(mood, durationMs);
    }
  }

  /**
   * Quietly aligns legacy `state.mood` with the live resting emotion without
   * firing an acute timed reaction or spamming localStorage persistence.
   */
  public syncRestingMoodSilently(mood: CompanionMood): void {
    if (this.state.mood === mood) return;
    this.setState({ mood }, false);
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

  public canAcceptSpeech(priority: SpeechPriority = 'ambient'): boolean {
    return canAcceptSpeechTrigger(this.speechQueue, priority, Date.now());
  }

  public triggerQuestionEmote(
    _reason: 'surprise' | 'question' | 'unknown_object' = 'question',
  ): boolean {
    const now = Date.now();
    if (!canTriggerQuestionEmote(this.lastQuestionEmoteAt, now)) {
      return false;
    }
    this.lastQuestionEmoteAt = now;
    this.anim.questionEmoteSeq += 1;
    this.anim.questionEmoteUntil = performance.now() + QUESTION_EMOTE_TTL_MS;
    return true;
  }

  public setSpeech(
    partialText: string,
    fullText: string,
    autoHideMs?: number,
    priority: SpeechPriority = 'user',
  ): void {
    const safeFull = sanitizeSpokenText(fullText);
    const safePartial = sanitizeSpokenText(partialText);
    if (!safeFull) return;

    const now = Date.now();
    const isFreshLine = safeFull !== this.state.speechFullText || !this.state.speechVisible;
    if (isFreshLine && priority === 'ambient' && !canAcceptSpeechTrigger(this.speechQueue, 'ambient', now)) {
      return;
    }

    if (this.speechTypeTimer !== null) {
      clearTimeout(this.speechTypeTimer);
      this.speechTypeTimer = null;
    }
    if (this.speechHideTimer !== null) {
      clearTimeout(this.speechHideTimer);
      this.speechHideTimer = null;
    }
    // Hide any floating ? comic emote immediately whenever a speech bubble opens
    this.anim.questionEmoteUntil = 0;

    const shown = safePartial || safeFull;
    const isTyping = safePartial.length > 0 && safePartial.length < safeFull.length;
    this.anim.isTypingSpeech = isTyping;
    this.anim.speechChar = isTyping ? safePartial.charAt(safePartial.length - 1) : '';
    this.anim.speechCharIndex = shown.length;
    soundEngine.setSpeakingDuck(true);

    if (isFreshLine) {
      markSpeechStarted(this.speechQueue, priority, now);
    }
    if (!isTyping) {
      markSpeechFinished(this.speechQueue, now);
    }

    this.setState({
      speechText: shown,
      speechFullText: safeFull,
      speechVisible: true,
      speechSeq: isFreshLine ? this.state.speechSeq + 1 : this.state.speechSeq,
    });
    if (!isTyping && typeof window !== 'undefined') {
      const fadeMs =
        autoHideMs && autoHideMs > 0
          ? Math.min(autoHideMs, SPEECH_AUTO_FADE_MS)
          : SPEECH_AUTO_FADE_MS;
      this.speechHideTimer = window.setTimeout(() => {
        this.speechHideTimer = null;
        this.anim.isTypingSpeech = false;
        this.anim.speechChar = '';
        soundEngine.setSpeakingDuck(false);
        this.setState({ speechVisible: false });
      }, fadeMs);
    }
  }

  private runTypewriter(
    full: string,
    mood: CompanionMood,
    opts: {
      priority: SpeechPriority;
      autoHideMs?: number;
      expressionHint?: string | null;
      charMsScale?: number;
      moodState?: CompanionMood;
      nextHeartSeq?: number;
      now: number;
    },
  ): void {
    const voiceHint =
      opts.expressionHint || this.anim.liveRigEmotion || miEmotionState.getActiveFace();
    const configuredHideMs = Math.round(miConfigRef.current.bodyAudio.speechAutoFadeSec * 1000);
    const dynamicReadFloorMs = Math.min(9600, Math.max(4200, full.length * 72));
    const effectiveHideDelay =
      opts.autoHideMs && opts.autoHideMs > 0
        ? Math.max(Math.min(opts.autoHideMs, Math.max(configuredHideMs, opts.autoHideMs)), dynamicReadFloorMs)
        : Math.max(configuredHideMs, SPEECH_AUTO_FADE_MS, dynamicReadFloorMs);

    // Headless/SSR fallback
    if (typeof window === 'undefined' || full.length <= 1) {
      this.anim.isTypingSpeech = false;
      this.anim.speechChar = '';
      this.anim.speechCharIndex = full.length;
      markSpeechFinished(this.speechQueue, opts.now);
      const patch: Partial<WorldStoreState> = {
        speechText: full,
        speechFullText: full,
        speechVisible: true,
        speechSeq: this.state.speechSeq + 1,
        lastActivityAt: opts.now,
      };
      if (opts.moodState) patch.mood = opts.moodState;
      if (typeof opts.nextHeartSeq === 'number') patch.heartBurstSeq = opts.nextHeartSeq;
      this.setState(patch, true);
      if (typeof window !== 'undefined') {
        this.speechHideTimer = window.setTimeout(() => {
          this.speechHideTimer = null;
          this.anim.isTypingSpeech = false;
          this.anim.speechChar = '';
          soundEngine.setSpeakingDuck(false);
          this.setState({ speechVisible: false });
        }, effectiveHideDelay);
      }
      return;
    }

    const timing = computeTypewriterTiming(
      mood,
      voiceHint,
      miConfigRef.current.bodyAudio.typewriterMsPerChar,
      opts.charMsScale ?? 1,
    );
    const ellipsisSplit = splitLeadingEllipsisBeat(full);
    let idx = ellipsisSplit.hasLeadingEllipsis
      ? Math.min(full.length, ellipsisSplit.ellipsisPrefix.length)
      : 1;
    let letterStep = 0;

    this.anim.isTypingSpeech = true;
    soundEngine.setSpeakingDuck(true);
    const firstShown = full.slice(0, idx);
    const firstChar = firstShown.charAt(firstShown.length - 1);
    this.anim.speechChar = firstChar;
    this.anim.speechCharIndex = idx;

    if (ellipsisSplit.hasLeadingEllipsis) {
      soundEngine.playVoiceBlip(mood, 46, voiceHint);
    } else if (/[a-z0-9]/i.test(firstChar)) {
      soundEngine.playVoiceBlip(mood, firstChar.charCodeAt(0), voiceHint);
      letterStep = 1;
    }

    const initialPatch: Partial<WorldStoreState> = {
      speechText: firstShown,
      speechFullText: full,
      speechVisible: true,
      speechSeq: this.state.speechSeq + 1,
      lastActivityAt: opts.now,
    };
    if (opts.moodState) initialPatch.mood = opts.moodState;
    if (typeof opts.nextHeartSeq === 'number') initialPatch.heartBurstSeq = opts.nextHeartSeq;
    this.setState(initialPatch, true);

    const finishAndScheduleHide = () => {
      this.speechTypeTimer = null;
      this.anim.isTypingSpeech = false;
      this.anim.speechChar = '';
      this.anim.speechCharIndex = full.length;
      markSpeechFinished(this.speechQueue, Date.now());
      this.speechHideTimer = window.setTimeout(() => {
        this.speechHideTimer = null;
        this.anim.isTypingSpeech = false;
        this.anim.speechChar = '';
        soundEngine.setSpeakingDuck(false);
        this.setState({ speechVisible: false });
      }, effectiveHideDelay);
    };

    if (idx >= full.length) {
      finishAndScheduleHide();
      return;
    }

    const stepNext = () => {
      idx = Math.min(full.length, idx + 1);
      const ch = full.charAt(Math.max(0, idx - 1));
      const nextCh = full.charAt(idx) || '';
      const stillTyping = idx < full.length;
      this.anim.isTypingSpeech = stillTyping;
      this.anim.speechChar = stillTyping ? ch : '';
      this.anim.speechCharIndex = idx;

      if (/[a-z0-9]/i.test(ch)) {
        if (letterStep % timing.blipStride === 0) {
          soundEngine.playVoiceBlip(mood, full.charCodeAt(idx - 1), voiceHint);
        }
        letterStep += 1;
      } else if (ch === '?' || ch === '!') {
        // Expressive sentence-ending prosody inflection blip (rising '?' or crisp '!')
        soundEngine.playVoiceBlip(mood, ch.charCodeAt(0), voiceHint);
      }

      this.setState({ speechText: full.slice(0, idx), speechVisible: true });
      if (!stillTyping) {
        finishAndScheduleHide();
        return;
      }

      const delayMs = computeTypewriterStepDelayMs(ch, nextCh, timing);
      this.speechTypeTimer = window.setTimeout(stepNext, delayMs);
    };

    const initialDelayMs = ellipsisSplit.hasLeadingEllipsis
      ? timing.leadBeatMs
      : timing.baseCharMs;
    this.speechTypeTimer = window.setTimeout(stepNext, initialDelayMs);
  }

  /**
   * Slow, mood-paced typewriter reveal for premade dialogues, whispers, and reactions.
   * Plays repeated mood-diverse voice blips in sync with each character stride and pauses on punctuation.
   */
  public typeSpeech(
    text: string,
    mood: CompanionMood = 'curious',
    options?: {
      autoHideMs?: number;
      priority?: SpeechPriority;
      expressionHint?: string | null;
      charMsScale?: number;
      skipQueueCheck?: boolean;
    },
  ): boolean {
    const full = sanitizeSpokenText(text);
    if (!full) return false;
    const priority: SpeechPriority = options?.priority ?? 'user';
    const now = Date.now();
    if (!options?.skipQueueCheck && !canAcceptSpeechTrigger(this.speechQueue, priority, now)) {
      return false;
    }

    if (this.speechTypeTimer !== null) {
      clearTimeout(this.speechTypeTimer);
      this.speechTypeTimer = null;
    }
    if (this.speechHideTimer !== null) {
      clearTimeout(this.speechHideTimer);
      this.speechHideTimer = null;
    }

    markSpeechStarted(this.speechQueue, priority, now);
    this.anim.questionEmoteUntil = 0;

    this.runTypewriter(full, mood, {
      priority,
      autoHideMs: options?.autoHideMs,
      expressionHint: options?.expressionHint,
      charMsScale: options?.charMsScale,
      now,
    });
    return true;
  }

  public speakReaction(reaction: PipReaction, priority: SpeechPriority = 'user'): void {
    if (this.state.isThinking) return;
    const full = sanitizeSpokenText(reaction.text);
    if (!full) return;

    const now = Date.now();
    if (!canAcceptSpeechTrigger(this.speechQueue, priority, now)) {
      return;
    }

    if (this.speechTypeTimer !== null) {
      clearTimeout(this.speechTypeTimer);
      this.speechTypeTimer = null;
    }
    if (this.speechHideTimer !== null) {
      clearTimeout(this.speechHideTimer);
      this.speechHideTimer = null;
    }

    markSpeechStarted(this.speechQueue, priority, now);
    // Hide any floating ? comic emote immediately whenever a speech bubble opens
    this.anim.questionEmoteUntil = 0;

    if (reaction.gesture && reaction.gesture !== 'none') {
      this.triggerGesture(reaction.gesture);
    }
    this.maybeTriggerPoutTurnAway(reaction.mood, full);

    if (reaction.mood === 'neutral') {
      this.anim.reactionEmotion = null;
      this.anim.reactionExpiresAt = 0;
      this.anim.reactionEmoteGlyph = null;
    } else if (reaction.mood !== 'curious' && reaction.mood !== 'focused') {
      const reactMs = reaction.durationMs
        ? Math.min(4000, Math.max(2800, reaction.durationMs))
        : DEFAULT_TIMED_REACTION_TTL_MS;
      this.triggerTimedReaction(reaction.mood, reactMs);
    }

    const nextHeartSeq =
      reaction.hearts && priority === 'user'
        ? this.state.heartBurstSeq + 1
        : this.state.heartBurstSeq;

    this.runTypewriter(full, reaction.mood, {
      priority,
      moodState: reaction.mood,
      nextHeartSeq,
      now,
    });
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
    const clamped = clampToIsland(x, z);
    this.anim.isSitting = sitOnBench;
    this.anim.isSittingOnGround = false;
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

  public triggerWalkRipple(x: number, z: number): void {
    const clamped = clampToIsland(x, z);
    const seq = (this.state.walkRipple?.seq ?? 0) + 1;
    this.setState({
      walkRipple: { x: clamped.x, z: clamped.z, seq },
      lastActivityAt: Date.now(),
    });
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
    const clamped = clampToIsland(x, z);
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
  }

  /**
   * Strictly separated POKE pipeline (quick tap — startled / annoyed):
   * - Expression: `surprised` / `pouty` / `annoyed` (NEVER happy / sleepy)
   * - Particles & Emote: STRICTLY NO HEARTS! Suppresses any heart burst & shows `!` or `💢`
   * - Physics & Audio: Crisp flinch / hop-back spring impulse + sharper startled/annoyed blip
   * - Speech & Brain Event: Poke-only short lines + explicit `[user poked Mi]` event
   */
  public triggerMiPoke(): void {
    const now = Date.now();
    const nowPerf = typeof performance !== 'undefined' ? performance.now() : now;

    // Two-tier emotional continuity: 4-stage poke escalation + lingering grudge memory
    const outcome = miEmotionState.recordPoke(now);
    miBrainWorker.syncPulse({ externalGrudge: outcome.grudgeScore });
    this.lastPetAt = now;
    this.petStreak = outcome.recentPokeCount;
    this.pokeCursor += 1;

    const bundle = pickPokeDialogueBundle(outcome.tier, outcome.recentPokeCount, {
      prop: this.anim.focusTarget?.label ?? null,
      weather: this.state.settings.weather,
      timeOfDay: this.state.settings.timeOfDay,
      seed: this.pokeCursor,
    });

    // Strictly suppress any heart burst & clear any active caress or happy timed reaction
    this.anim.suppressHeartsUntil = nowPerf + outcome.acuteDurationMs + 450;
    this.anim.caressLeanUntil = 0;
    this.anim.caressEmotionUntil = 0;
    this.anim.caressHeartUntil = 0;
    this.anim.reactionEmotion = null;
    this.anim.reactionExpiresAt = 0;
    this.anim.reactionEmoteGlyph = null;
    this.anim.reactionHandPose = null;

    // Escalating poke sequence: startled_pinprick -> pouty_cheeks -> huffy_glare -> tsundere_avert/gloomy_shadow (ZERO hearts!)
    this.anim.pokeReactionSeq += 1;
    this.anim.pokeReactionUntil = nowPerf + outcome.acuteDurationMs;
    this.anim.pokeEmoteKind = outcome.emoteGlyph;
    this.anim.pokeEmotionKind = outcome.acutePreset;
    this.anim.pokeHandPose = outcome.handPose;
    this.anim.startledUntil = nowPerf + (outcome.tier >= 2 ? 420 : 650);
    this.anim.hopTriggerSeq += 1;
    this.anim.hopTriggerStrength = outcome.tier >= 3 ? 0.92 : outcome.tier >= 2 ? 0.82 : 0.68;

    // Look back at the user with a startled/annoyed glance (or averted tsundere angle at tier 4)
    this.anim.lookTarget = null;
    this.anim.gazeQueue = [
      {
        target: null,
        holdSec: outcome.tier >= 3 ? 2.2 : 1.8,
        tilt: (outcome.recentPokeCount % 2 === 0 ? -1 : 1) * (outcome.tier >= 3 ? 0.18 : 0.14),
      },
    ];

    this.markUserInteraction();
    this.onUserInterrupt?.('poke');
    this.setState({
      petPipSeq: this.state.petPipSeq + 1,
      mood: bundle.mood,
      lastTouchInteraction: 'poke',
      lastActivityAt: now,
    });
    this.typeSpeech(bundle.text, bundle.mood, {
      autoHideMs: 3800,
      priority: 'user',
      expressionHint: outcome.acutePreset,
      skipQueueCheck: true,
    });
    this.recordPhysicalEvent(
      outcome.recentPokeCount > 1
        ? `[user poked Mi (${outcome.recentPokeCount}x, grudge ${outcome.grudgeScore.toFixed(2)})]`
        : '[user poked Mi]',
    );
    miSensoryContext.recordSensoryEvent(
      'touch_poke',
      outcome.recentPokeCount > 1
        ? `user poked Mi ${outcome.recentPokeCount}x (grudge ${outcome.grudgeScore.toFixed(2)})`
        : 'user poked Mi',
      now,
    );
  }

  /**
   * Strictly separated CARESS / PET pipeline (deliberate stroke/rub — warm / affectionate):
   * - If grudgeScore > 0.6 on FIRST caress: brief tsundere resistance (`tsundere_avert`, no hearts yet)
   * - Second caress softens grudge into `shy_avert` -> `soft_content` with hearts
   * - Calm positive caresses build a 25s–50s soft afterglow (ZERO looping hearts!)
   */
  public triggerMiCaress(opts?: {
    allowSpeech?: boolean;
    leanDir?: number;
    emotionHint?: 'shy' | 'sleepy' | null;
  }): void {
    const now = Date.now();
    const nowPerf = typeof performance !== 'undefined' ? performance.now() : now;

    const previousPokes = miEmotionState.getRecentPokeCount();
    const outcome = miEmotionState.recordCaress(now, opts?.emotionHint ?? null);
    if (!outcome.resisted) {
      miEmotionState.recordSharedMoment('caress', now);
    }
    miBrainWorker.syncPulse({ externalGrudge: outcome.grudgeScore });
    const bundle = pickCaressDialogueBundle({
      resisted: outcome.resisted,
      reconciled: outcome.reconciled,
      acutePreset: outcome.acutePreset,
      handPose: outcome.handPose,
      pokeCount: Math.max(1, previousPokes),
      ctx: {
        prop: this.anim.focusTarget?.label ?? null,
        weather: this.state.settings.weather,
        timeOfDay: this.state.settings.timeOfDay,
        seed: this.caressCursor,
      },
    });

    // Clear poke acute reaction cleanly; only allow hearts when NOT resisting high grudge
    this.anim.pokeReactionUntil = 0;
    this.anim.startledUntil = 0;
    this.anim.suppressHeartsUntil = outcome.heartsAllowed ? 0 : nowPerf + 1800;
    if (!outcome.resisted) {
      this.petStreak = 0;
    }

    // Stay cozy under the user's hand instead of walking away mid-caress
    this.markUserInteraction();
    this.onUserInterrupt?.('caress');
    this.anim.isMoving = false;
    this.anim.targetPosition[0] = this.anim.position[0];
    this.anim.targetPosition[2] = this.anim.position[2];

    this.anim.caressLeanUntil = nowPerf + (outcome.resisted ? 550 : 900);
    this.anim.caressLeanDir = opts?.leanDir && opts.leanDir < 0 ? -1 : 1;
    this.anim.caressSquishSeq += 1;
    this.anim.caressEmotionUntil = nowPerf + Math.max(CARESS_AFTERGLOW_TTL_MS, outcome.acuteDurationMs);
    this.anim.caressHeartUntil = outcome.heartsAllowed ? nowPerf + CARESS_HEART_GLYPH_TTL_MS : 0;
    this.anim.caressEmotionKind = outcome.acutePreset;
    this.anim.caressHandPose = outcome.handPose;
    this.anim.reactionEmotion = null;
    this.anim.reactionExpiresAt = 0;
    miSensoryContext.recordSensoryEvent(
      'touch_caress',
      outcome.resisted
        ? 'user tried to caress Mi while she was grumpy'
        : outcome.reconciled
          ? 'user gently caressed Mi and smoothed her grudge'
          : 'user gently caressed Mi',
      now,
    );
    this.anim.reactionEmoteGlyph = null;
    this.anim.reactionHandPose = null;

    this.setState({
      heartBurstSeq: outcome.heartsAllowed
        ? this.state.heartBurstSeq + 1
        : this.state.heartBurstSeq,
      mood: bundle.mood,
      lastTouchInteraction: 'caress',
      lastActivityAt: now,
    });

    const allowSpeech = opts?.allowSpeech !== false;
    const bypassCooldown = outcome.resisted || outcome.reconciled;
    if (allowSpeech && (bypassCooldown || now - this.lastCaressSpeechAt >= MI_CARESS_SPEECH_COOLDOWN_MS)) {
      this.lastCaressSpeechAt = now;
      this.caressCursor += 1;
      this.typeSpeech(bundle.text, bundle.mood, {
        autoHideMs: 4000,
        priority: 'user',
        expressionHint: outcome.acutePreset,
        skipQueueCheck: true,
      });
      this.recordPhysicalEvent(
        outcome.resisted
          ? '[user caressed Mi while grudging — brief tsundere resistance]'
          : outcome.reconciled
            ? '[user caressed Mi gently — grudge softened]'
            : '[user caressed Mi]',
      );
    } else if (allowSpeech) {
      soundEngine.playVoiceBlip(bundle.mood, outcome.resisted ? 112 : 96, outcome.acutePreset);
    }
  }

  /** Legacy alias kept for quick-action poke callers — routes strictly to `triggerMiPoke()` */
  public petPip(): void {
    this.triggerMiPoke();
  }

  public triggerHeartBurst(): void {
    const nowPerf = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (nowPerf < this.anim.suppressHeartsUntil) return;
    this.setState({ heartBurstSeq: this.state.heartBurstSeq + 1 });
  }

  public checkMailbox(source: 'user' | 'companion' = 'user'): void {
    const nextOpen = !this.state.mailboxOpen;
    if (source === 'user') {
      soundEngine.playMailboxLatch();
    }
    this.focusLandmark('mailbox', { inspected: true });
    this.anim.lookTarget = [LANDMARKS.mailbox.x, 1.05, LANDMARKS.mailbox.z];
    this.anim.heldProp = nextOpen ? 'letter' : this.anim.heldProp === 'letter' ? 'none' : this.anim.heldProp;
    this.setState({
      mailboxOpen: nextOpen,
      heldProp: this.anim.heldProp,
      lastActivityAt: Date.now(),
    });

    if (source === 'user') {
      if (nextOpen) {
        const letters = this.state.mailboxLetters;
        const latest = letters[letters.length - 1];
        const opener = getLandmarkReaction('mailbox_open');
        const text = latest
          ? `${opener.text} (${letters.length} inside)`
          : '...empty tin box.';
        this.speakReaction({ ...opener, text, durationMs: 4500 });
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
    if (source === 'user') {
      soundEngine.playMailboxLatch();
    }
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
        text: line || '...there.',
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
    if (source === 'user') {
      soundEngine.playPaperPop();
    }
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
    if (source === 'user') {
      soundEngine.playWindChimes();
    }
    this.focusLandmark('tree', { inspected: true });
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
    if (source === 'user') {
      soundEngine.playWaterSplash();
    }
    this.focusLandmark('puddle', { inspected: true });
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
    const activeBf = getEffectiveButterflyCount(
      miConfigRef.current.world.butterflyCount,
      this.state.settings.ambientLife,
    );
    if (activeBf <= 0) {
      return;
    }
    const nextScatterSeq = this.state.butterflyScatterSeq + 1;
    const nextBurstSeq = this.state.butterflyBurstSeq + 1;
    this.setState({
      butterflyScatterSeq: nextScatterSeq,
      butterflyBurstSeq: nextBurstSeq,
      lastActivityAt: Date.now(),
    });
    if (source === 'user') {
      this.speakReaction(getLandmarkReaction('butterflies'));
      this.recordPhysicalEvent('[user playfully scattered the floating origami butterflies]');
    }
  }

  public waterGarden(source: 'user' | 'companion' = 'user'): void {
    const nextBloom = (this.state.gardenBloomLevel % 3) + 1;
    if (source === 'user') {
      soundEngine.playWaterSplash();
    }
    this.focusLandmark('sprout', { inspected: true });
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
    if (source === 'user') {
      soundEngine.playPaperPop();
    }
    this.focusLandmark('lamp', { inspected: true });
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
    if (source === 'user') {
      soundEngine.playPaperPop();
    }
    this.focusLandmark('books', { inspected: true });
    const target: [number, number, number] = [2.95, 0.35, 1.55];
    this.anim.lookTarget = target;
    this.anim.gazeQueue = [
      { target, holdSec: 1.4, tilt: -0.1 },
      { target: null, holdSec: 1.5, tilt: 0 },
    ];
    if (source === 'user') {
      this.speakReaction(getLandmarkReaction('fairy_jar'));
      this.recordPhysicalEvent(`[user flipped stacked sketchbooks #${jarIndex} near the bench]`);
    }
  }

  public boopToadstool(x: number, z: number): void {
    soundEngine.playPaperPop();
    this.setFocusTarget(
      {
        id: 'point_stone',
        label: 'stone',
        position: [x, 0, z],
        lookHeight: 0.3,
        footprintRadius: 0.28,
        inspected: true,
      },
      { gaze: true },
    );
    this.speakReaction(getLandmarkReaction('toadstool'));
    this.recordPhysicalEvent('[user tapped the stacked gray blocks / stones]');
  }

  public movePropPosition(
    propId: string,
    x: number,
    z: number,
    source: 'user' | 'companion' = 'user',
  ): void {
    const clamped = clampToIsland(x, z);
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

  public setFocusTarget(
    target: FocusTargetInfo | null,
    opts?: { switchToFocusMode?: boolean; gaze?: boolean },
  ): void {
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.anim.focusTarget = target
      ? {
          ...target,
          position: [target.position[0], target.position[1], target.position[2]],
        }
      : null;
    this.anim.focusUpdatedAt = now;

    if (target && opts?.gaze !== false) {
      this.anim.lookTarget = [
        target.position[0],
        target.position[1] + target.lookHeight,
        target.position[2],
      ];
    }

    this.setState({
      focusTarget: this.anim.focusTarget,
      autoCameraTarget: target ? [target.position[0], target.position[1], target.position[2]] : null,
      ...(opts?.switchToFocusMode && target ? { cameraFocus: 'focus' as CameraFocusMode } : {}),
      lastActivityAt: Date.now(),
    });
  }

  public focusLandmark(
    landmarkKey: keyof typeof FOCUS_LANDMARK_SPECS,
    opts?: { inspected?: boolean; switchToFocusMode?: boolean; gaze?: boolean },
  ): void {
    const target = createFocusTargetFromLandmark(landmarkKey, opts?.inspected ?? true);
    const cached = getCachedPropBounds(landmarkKey);
    if (cached) {
      target.position = [cached.groundCenter[0], cached.groundCenter[1], cached.groundCenter[2]];
      target.lookHeight = cached.lookHeight;
      target.footprintRadius = cached.footprintRadius;
    }
    this.setFocusTarget(target, {
      switchToFocusMode: opts?.switchToFocusMode,
      gaze: opts?.gaze,
    });
  }

  public focusWorldProp(
    prop: WorldProp,
    opts?: { inspected?: boolean; switchToFocusMode?: boolean; gaze?: boolean },
  ): void {
    const cached =
      getCachedPropBounds(prop.id) ?? (prop.kind === 'ball' ? getCachedPropBounds('ball') : null);
    const lookHeight = cached
      ? cached.lookHeight
      : prop.kind === 'standee'
        ? 0.62
        : prop.kind === 'telescope' || prop.kind === 'camera'
          ? 0.68
          : 0.36;
    const footprintRadius = cached
      ? cached.footprintRadius
      : prop.kind === 'standee'
        ? 0.64
        : prop.kind === 'ball'
          ? 0.52
          : 0.58;
    const pos: [number, number, number] = cached
      ? [cached.groundCenter[0], cached.groundCenter[1], cached.groundCenter[2]]
      : [prop.position[0], prop.position[1], prop.position[2]];
    this.setFocusTarget(
      {
        id: prop.id,
        label: prop.name,
        position: pos,
        lookHeight,
        footprintRadius,
        inspected: opts?.inspected ?? true,
      },
      {
        switchToFocusMode: opts?.switchToFocusMode,
        gaze: opts?.gaze,
      },
    );
  }

  public cycleCameraFocus(): void {
    const next = nextUserCameraFocusMode(
      this.state.cameraFocus,
      miConfigRef.current.avatar.avatarEnabled,
    );
    if (next === 'focus' && !this.state.focusTarget) {
      const selected = this.state.selectedPropId
        ? this.state.props.find((p) => p.id === this.state.selectedPropId)
        : null;
      if (selected) {
        this.focusWorldProp(selected, { inspected: true, switchToFocusMode: true });
        return;
      }
      this.focusLandmark('carousel', { inspected: true, switchToFocusMode: true });
      return;
    }
    this.setState({
      cameraFocus: next,
      autoCameraTarget:
        next === 'wide' ||
        next === 'mi' ||
        next === 'avatar' ||
        next === 'together' ||
        next === 'first_person'
          ? null
          : this.state.autoCameraTarget,
      lastActivityAt: Date.now(),
    });
  }

  public setCameraFocus(cameraFocus: CameraFocusMode): void {
    this.setState({ cameraFocus, lastActivityAt: Date.now() });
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
    const prop = propId ? this.state.props.find((p) => p.id === propId) : null;
    if (prop) {
      this.focusWorldProp(prop, { inspected: true });
    } else if (propId === null && this.state.focusTarget && this.state.props.some((p) => p.id === this.state.focusTarget?.id)) {
      this.setFocusTarget(null, { gaze: false });
    }
    this.setState({ selectedPropId: propId, lastActivityAt: Date.now() });
  }

  public spawnBuiltInProp(
    kind: BuiltInPropKind,
    noteText?: string,
    source: 'user' | 'companion' = 'user',
  ): WorldProp {
    // Only ONE permanent wooden carousel exists in the clearing (LANDMARKS.carousel)
    if (kind === 'music_box') {
      this.windCarousel(source);
      return {
        id: 'carousel_permanent',
        kind: 'music_box',
        name: 'carousel music box',
        position: [LANDMARKS.carousel.x, 0, LANDMARKS.carousel.z],
        rotationY: 0,
        colorBloom: 1,
        active: true,
        createdAt: Date.now(),
      };
    }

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
    this.anim.lookTarget = [prop.position[0], 0.55, prop.position[2]];
    this.anim.gazeQueue = buildPropDoubleTakeSequence(prop.position, false);
    if (source === 'user') {
      soundEngine.playPaperPop();
      const giftOutcome = miEmotionState.recordGift(Date.now());
      if (existingCount === 0) {
        this.triggerQuestionEmote('unknown_object');
      }
      if (giftOutcome.wasGrudging) {
        this.triggerTimedReaction(
          giftOutcome.acutePreset,
          3400,
          'sparkle',
          giftOutcome.handPose,
        );
        this.speakReaction({
          text: giftOutcome.fullyForgiven
            ? `...oh, a ${prop.name}? okay, truce.`
            : `...hmph. bribing me with a ${prop.name} almost works.`,
          mood: giftOutcome.fullyForgiven ? 'happy' : 'curious',
          gesture: 'tilt',
          durationMs: 4200,
        });
      } else {
        this.speakReaction(getSpawnPropReaction(prop.name));
      }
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
    this.triggerQuestionEmote('unknown_object');
    return prop;
  }

  public updateProp(propId: string, patch: Partial<WorldProp>): void {
    const nextProps = this.state.props.map((p) =>
      p.id === propId ? { ...p, ...patch, lastInteractedAt: Date.now() } : p,
    );
    this.setState({ props: nextProps }, true);
  }

  public addProp(opts: {
    kind: BuiltInPropKind;
    name: string;
    color?: string;
    position: [number, number, number];
  }): WorldProp {
    const prop: WorldProp = {
      id: `prop_${opts.kind}_${Date.now().toString(36).slice(-4)}_${Math.random().toString(36).slice(2, 5)}`,
      kind: opts.kind,
      name: opts.name.trim().slice(0, 40) || opts.kind.replace(/_/g, ' '),
      position: [opts.position[0], opts.position[1], opts.position[2]],
      rotationY: 0,
      colorBloom: 1,
      active: false,
      accentColor: opts.color || '#e9e5dc',
      createdAt: Date.now(),
    };
    const nextProps = [...this.state.props.slice(-23), prop];
    this.setState({ props: nextProps, selectedPropId: prop.id, lastActivityAt: Date.now() }, true);
    soundEngine.playPaperPop();
    return prop;
  }

  public moveProp(propId: string, pos: [number, number, number]): void {
    const nextProps = this.state.props.map((p) =>
      p.id === propId
        ? {
            ...p,
            position: [pos[0], pos[1], pos[2]] as [number, number, number],
            lastInteractedAt: Date.now(),
          }
        : p,
    );
    this.setState({ props: nextProps, lastActivityAt: Date.now() }, true);
  }

  public replaceAllProps(nextProps: WorldProp[]): void {
    this.setState(
      {
        props: nextProps,
        selectedPropId: null,
        lastActivityAt: Date.now(),
      },
      true,
    );
  }

  public relocateConflictingProps(): void {
    const res = relocatePropsAwayFromStaticObstacles(this.state.props);
    if (res.changed) {
      this.setState({ props: res.props }, true);
    }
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

  public stopCarousel(actor: 'user' | 'companion' = 'user'): void {
    const wasActive = this.state.carouselSpinning || this.state.carouselWinding;
    this.clearCarouselTimers();
    this.anim.isWindingCarousel = false;
    this.anim.isSittingOnGround = false;
    soundEngine.stopCarouselWaltz(true);
    if (!wasActive) return;

    soundEngine.playCrankClick();
    this.setState({
      carouselWinding: false,
      carouselSpinning: false,
      carouselEnergy: 0,
      lastActivityAt: Date.now(),
    });

    if (actor === 'user') {
      this.recordPhysicalEvent('[user stopped the red-and-white carousel music box]');
      this.triggerTimedReaction('curious', 2600);
      this.speakReaction(
        {
          text: '...oh. quiet again.',
          mood: 'curious',
          gesture: 'tilt',
          durationMs: 3000,
        },
        'user',
      );
    }
    this.onWorldEvent?.(
      `${actor === 'user' ? 'User' : 'Mi'} stopped the red-and-white carousel music box`,
      'world',
    );
  }

  public toggleCarousel(actor: 'user' | 'companion' = 'user'): void {
    if (this.state.carouselSpinning || this.state.carouselWinding) {
      this.stopCarousel(actor);
    } else {
      this.windCarousel(actor);
    }
  }

  public windCarousel(actor: 'user' | 'companion' = 'user'): void {
    soundEngine.unlock();
    this.clearCarouselTimers();
    soundEngine.stopCarouselWaltz(false);

    this.anim.isSitting = false;
    this.anim.isNapping = false;
    this.anim.isDrawing = false;
    this.anim.isWindingCarousel = true;
    this.anim.heldProp = 'none';
    this.anim.isCarrying = false;
    this.commandWalkTo(LANDMARKS.carouselFront.x, LANDMARKS.carouselFront.z, false);
    this.focusLandmark('carousel', { inspected: true });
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
      });
      this.triggerTimedReaction('happy', 3200);
      this.speakReaction(
        {
          text: '...there it goes. listen.',
          mood: 'happy',
          gesture: 'tilt',
          durationMs: 3400,
        },
        actor === 'user' ? 'user' : 'ambient',
      );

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
          this.speakReaction(
            {
              text: '...again.',
              mood: 'curious',
              gesture: 'tilt',
              durationMs: 4500,
            },
            'ambient',
          );
        },
      );

      // Settle cleanly onto the paper ground right by the carousel, swaying gently with the waltz
      this.carouselSitTimer = window.setTimeout(() => {
        this.carouselSitTimer = null;
        if (this.state.carouselSpinning && !this.anim.isDrawing && !this.anim.isMoving) {
          this.anim.isSitting = true;
          this.anim.isSittingOnGround = true;
          this.anim.lookTarget = [LANDMARKS.carousel.x, 0.55, LANDMARKS.carousel.z];
        }
      }, 2200);
    }, 2050);
  }

  public toggleGazebo(source: 'user' | 'slash' = 'user'): void {
    const nextEnabled = !this.state.settings.gazeboEnabled;
    this.updateSettings({ gazeboEnabled: nextEnabled }, true);
    soundEngine.playPaperPop();
    this.anim.lookTarget = [LANDMARKS.benchSeat.x, 2.2, LANDMARKS.benchSeat.z];
    this.speakReaction({
      text: nextEnabled
        ? '...a lantern pavilion over the bench.'
        : '...open paper sky again.',
      mood: nextEnabled ? 'happy' : 'curious',
      gesture: 'tilt',
      hearts: nextEnabled,
      durationMs: 4500,
    });
    this.recordPhysicalEvent(
      `[${source} toggled octagonal lantern gazebo -> ${nextEnabled ? 'on' : 'off'}]`,
    );
    this.onWorldEvent?.(
      `Octagonal lantern gazebo was turned ${nextEnabled ? 'on' : 'off'} over the bench`,
      'world',
    );
  }

  /** Silently stows the active hand-held prop (optionally only if it matches `onlyIf`), with no chatter. */
  public clearHeldPropSilently(onlyIf?: MiHeldProp): void {
    if (onlyIf && this.anim.heldProp !== onlyIf && this.state.heldProp !== onlyIf) {
      return;
    }
    if (this.anim.heldProp === 'none' && this.state.heldProp === 'none') {
      return;
    }
    this.anim.heldProp = 'none';
    this.anim.isCarrying = false;
    if (this.state.heldProp !== 'none') {
      this.setState({ heldProp: 'none' });
    }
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
    if (source !== 'companion') {
      soundEngine.playPaperPop();
    }

    if (prop === 'tea') {
      this.commandWalkTo(LANDMARKS.benchSeat.x, LANDMARKS.benchSeat.z, true);
      this.speakReaction(
        {
          text: '...warm tea on the bench.',
          mood: 'happy',
          gesture: 'none',
          durationMs: 4500,
        },
        source === 'companion' ? 'ambient' : 'user',
      );
      this.recordPhysicalEvent(`[${source} gave Mi a cozy mug of tea]`);
    } else if (prop === 'net') {
      this.anim.isSitting = false;
      this.speakReaction(
        {
          text: '...got the net.',
          mood: 'curious',
          gesture: 'tilt',
          durationMs: 4500,
        },
        source === 'companion' ? 'ambient' : 'user',
      );
      this.recordPhysicalEvent(`[${source} equipped Mi's butterfly net]`);
    } else if (prop === 'watering_can') {
      this.bloomFlowerGarden(source);
    } else if (prop === 'none' && source !== 'companion') {
      this.speakReaction({
        text: '...put it back in my pocket.',
        mood: 'curious',
        gesture: 'none',
        durationMs: 4500,
      });
    }
  }

  public catchButterfly(colorHex: string): void {
    if (
      getEffectiveButterflyCount(
        miConfigRef.current.world.butterflyCount,
        this.state.settings.ambientLife,
      ) <= 0
    ) {
      return;
    }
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
      text: '...caught one.',
      mood: 'happy',
      gesture: 'tilt',
      durationMs: 4500,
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
        this.speakReaction(
          {
            text: "...it's going grey. is it sad?",
            mood: 'sad',
            gesture: 'tilt',
            durationMs: 4500,
          },
          'ambient',
        );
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
        ? '...fly free.'
        : '...go ahead.',
      mood: 'happy',
      gesture: 'tilt',
      hearts: true,
      durationMs: 4500,
    });
    this.recordPhysicalEvent('[Mi released the butterfly; butterflies now trust her more]');
    this.onWorldEvent?.('Mi released the butterfly so it could fly free', 'creature');
  }

  public notifyButterflyPerched(anchor: 'hat' | 'hand'): void {
    if (
      getEffectiveButterflyCount(
        miConfigRef.current.world.butterflyCount,
        this.state.settings.ambientLife,
      ) <= 0
    ) {
      this.anim.butterflyPerchOnMi = 'none';
      return;
    }
    this.anim.butterflyPerchOnMi = anchor;
    const now = Date.now();
    if (now - this.lastButterflyPerchNoteAt < 45_000) return;
    if (this.state.isThinking || this.anim.isDrawing || this.state.carouselWinding) return;
    if (!this.canAcceptSpeech('ambient')) return;
    this.lastButterflyPerchNoteAt = now;

    this.speakReaction(
      {
        text:
          anchor === 'hat'
            ? '...one landed on my head.'
            : '...stay still.',
        mood: 'curious',
        gesture: 'tilt',
        durationMs: 4500,
      },
      'ambient',
    );
  }

  public clearButterflyPerch(): void {
    this.anim.butterflyPerchOnMi = 'none';
  }

  public onAmbientLifeDisabled?: () => void;

  /**
   * Immediately clears all live butterfly anchors, focus targets, hover captions,
   * caught-butterfly timers, and autonomous butterfly labels when butterflyCount drops to 0
   * or Ambient Life is toggled off.
   */
  public clearButterflyState(): void {
    if (this.netSwingTimer !== null) {
      clearTimeout(this.netSwingTimer);
      this.netSwingTimer = null;
    }
    if (this.caughtGreyTimer !== null) {
      clearInterval(this.caughtGreyTimer);
      this.caughtGreyTimer = null;
    }
    this.anim.butterflyFocusPos = null;
    this.anim.butterflyPerchOnMi = 'none';
    this.anim.isSwingingNet = false;
    if (
      this.anim.focusTarget &&
      (this.anim.focusTarget.id === 'butterflies' ||
        /butterfl/i.test(this.anim.focusTarget.label))
    ) {
      this.anim.focusTarget = null;
    }
    if (
      this.anim.autonomousActivityLabel &&
      /butterfl/i.test(this.anim.autonomousActivityLabel)
    ) {
      this.anim.autonomousActivityLabel = null;
      this.anim.autonomousActivityCategory = null;
    }
    const patch: Partial<typeof this.state> = {};
    if (this.state.caughtButterfly) patch.caughtButterfly = null;
    if (this.state.hoveredLabel && /butterfl/i.test(this.state.hoveredLabel)) {
      patch.hoveredLabel = null;
    }
    if (this.state.butterflyCount !== 0) {
      patch.butterflyCount = 0;
    }
    if (Object.keys(patch).length > 0) {
      this.setState(patch);
    }
  }

  /**
   * Immediately clears any active focus, selection, or hover label pointing at a
   * prop that was just hidden or deleted in Ground Edit Mode.
   */
  public clearHiddenPropFocus(propId: string, label?: string): void {
    const matchId = (id: string) =>
      id === propId || (propId === 'streetlamp' && id === 'lamp');
    if (this.anim.focusTarget && matchId(this.anim.focusTarget.id)) {
      this.anim.focusTarget = null;
    }
    const patch: Partial<typeof this.state> = {};
    if (this.state.selectedPropId && matchId(this.state.selectedPropId)) {
      patch.selectedPropId = null;
    }
    if (
      label &&
      this.state.hoveredLabel &&
      this.state.hoveredLabel.toLowerCase().includes(label.toLowerCase())
    ) {
      patch.hoveredLabel = null;
    }
    if (Object.keys(patch).length > 0) {
      this.setState(patch);
    }
  }

  public releaseButterflyFlutter(): void {
    const nextCount = Math.min(10, Math.max(5, this.state.butterflyCount + 2));
    soundEngine.playPaperPop();
    this.setState({
      butterflyCount: nextCount,
      butterflyBurstSeq: this.state.butterflyBurstSeq + 1,
      mood: 'happy',
      lastActivityAt: Date.now(),
    });
    this.speakReaction({
      text: '...more paper butterflies.',
      mood: 'happy',
      gesture: 'tilt',
      hearts: true,
      durationMs: 4500,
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
        ? '...where did my ball go?'
        : "...it's already gone. i liked that first one.",
      mood: 'sad',
      gesture: 'tilt',
      durationMs: 4500,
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
    if (source !== 'companion') {
      soundEngine.playWaterSplash();
    }

    this.setState({
      gardenFlowers: nextFlowers,
      gardenBloomLevel: nextBloom,
      heldProp: 'watering_can',
      mood: 'happy',
      lastActivityAt: Date.now(),
    });

    this.speakReaction(
      {
        text:
          nextFlowers >= 4
            ? '...all four are open now.'
            : '...another one opened.',
        mood: 'happy',
        gesture: 'tilt',
        hearts: nextFlowers >= 4,
        durationMs: 4500,
      },
      source === 'companion' ? 'ambient' : 'user',
    );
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
      this.windCarousel(actor);
      return prop;
    } else if (prop.kind === 'dice' && (interaction === 'roll' || interaction === 'kick')) {
      const rolled = Math.floor(Math.random() * 6) + 1;
      rolledForSpeech = rolled;
      patch = { diceValue: rolled, active: true, colorBloom: 1 };
      if (actor === 'user') soundEngine.playDiceClatter();
      eventNote = `[${actor} rolled ${prop.name} -> ${rolled}]`;
    } else if (prop.kind === 'ball') {
      patch = { active: true, colorBloom: 1 };
      if (actor === 'user') soundEngine.playPaperPop();
      eventNote = `[${actor} kicked ${prop.name}]`;
    } else if (prop.kind === 'paper_plane') {
      patch = { active: true, colorBloom: 1 };
      if (actor === 'user') soundEngine.playPaperPop();
      eventNote = `[${actor} threw ${prop.name}]`;
    } else if (prop.kind === 'teacup') {
      patch = { active: true, colorBloom: 1 };
      if (actor === 'user') soundEngine.playPaperPop();
      if (actor === 'companion') {
        this.setMood('happy');
      }
      eventNote = `[${actor} sipped ${prop.name}]`;
    } else if (prop.kind === 'sticky_note') {
      patch = { active: true, colorBloom: prop.colorBloom > 0.5 ? 0 : 1 };
      if (actor === 'user') soundEngine.playPaperPop();
      eventNote = `[${actor} tapped ${prop.name} ("${prop.noteText || ''}")]`;
    } else if (prop.kind === 'pinwheel') {
      patch = { active: true, colorBloom: 1 };
      if (actor === 'user') soundEngine.playWindWhoosh();
      eventNote = `[${actor} spun ${prop.name}]`;
    } else if (prop.kind === 'bell') {
      patch = { active: true, colorBloom: 1 };
      if (actor === 'user') soundEngine.playBellChime();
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
      if (actor === 'user') soundEngine.playPaperPop();
      eventNote = `[${actor} peered through ${prop.name} during ${this.state.settings.timeOfDay}]`;
    } else if (prop.kind === 'bubble_wand') {
      patch = { active: true, colorBloom: 1 };
      if (actor === 'user') soundEngine.playBubblePop();
      eventNote = `[${actor} blew soap bubbles with ${prop.name}]`;
    } else if (prop.kind === 'ukulele') {
      patch = { active: true, colorBloom: 1 };
      if (actor === 'user') soundEngine.playUkuleleStrum();
      eventNote = `[${actor} strummed ${prop.name}]`;
    } else if (prop.kind === 'camera') {
      patch = { active: true, colorBloom: 1 };
      if (actor === 'user') soundEngine.playShutterClick();
      eventNote = `[${actor} snapped a photo with ${prop.name}]`;
    } else {
      const bloom = prop.colorBloom > 0.5 ? 0 : 1;
      nextActiveForSpeech = bloom === 1;
      patch = { active: bloom === 1, colorBloom: bloom };
      if (actor === 'user') soundEngine.playPaperPop();
      eventNote = `[${actor} inspected ${prop.name}]`;
    }

    this.updateProp(propId, patch);
    this.emitPropTrigger(propId, interaction);
    if (actor === 'user') {
      if (prop.kind !== 'bell') {
        this.anim.lookTarget = [prop.position[0], 0.55, prop.position[2]];
        this.anim.gazeQueue = buildPropDoubleTakeSequence(prop.position, false);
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

  public addMemory(
    text: string,
    kind: 'fact' | 'rule' = 'fact',
    embedding?: Float32Array | null,
  ): void {
    const clean = text.trim().slice(0, 200);
    if (!clean) return;
    const inferredKind: 'fact' | 'rule' =
      kind === 'rule' || /\b(rule|never|don't|do not|must|only one|no cheating)\b/i.test(clean)
        ? 'rule'
        : 'fact';
    const { items } = upsertDeduplicatedMemory(
      this.state.memories,
      { text: clean, kind: inferredKind, embedding },
      Date.now(),
      undefined,
      48,
    );
    this.setState({ memories: items }, true);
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
    const canvasEl = bridge.getCanvasElement?.();
    const thumbnailDataUrl = canvasEl
      ? renderSketchThumbnailDataUrl(canvasEl, 320)
      : undefined;
    const item: SavedSketch = {
      id: `sketch_${Date.now()}`,
      title: (title?.trim() || `${target} sketch ${this.state.sketches.length + 1}`).slice(0, 48),
      target,
      dataUrl,
      ...(thumbnailDataUrl ? { thumbnailDataUrl } : {}),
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
    // Quick preset click (timeOfDay without explicit clockMode/manualHour) always jumps
    // circadian hour cleanly and clears any manual sunHeight override.
    if (
      patch.timeOfDay &&
      patch.manualHour === undefined &&
      patch.clockMode === undefined
    ) {
      adjustedPatch.manualHour = timeOfDayPresetToHour(patch.timeOfDay);
      adjustedPatch.clockMode = 'manual';
      if (patch.sunHeight === undefined) {
        adjustedPatch.sunHeight = null;
      }
      this.anim.circadianHour = adjustedPatch.manualHour;
    } else if (typeof patch.manualHour === 'number') {
      this.anim.circadianHour = patch.manualHour;
    }

    if (typeof patch.wearHat === 'boolean' && carouselStore.getSnapshot().yumiWearHat !== patch.wearHat) {
      carouselStore.setYumiWearHat(patch.wearHat);
    }

    if (patch.ambientLife === false) {
      this.clearButterflyState();
      this.onAmbientLifeDisabled?.();
    }

    const nextSettings = { ...prev, ...adjustedPatch };
    if (typeof patch.muted === 'boolean') {
      soundEngine.setMuted(patch.muted);
    }
    if (typeof patch.voiceBlipsEnabled === 'boolean') {
      soundEngine.setVoiceBlipsEnabled(patch.voiceBlipsEnabled);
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
        miActiveInference.recordWorldChangeDelta(
          patch.weather === 'drizzle'
            ? 'change: rain started'
            : patch.weather === 'petals'
              ? 'change: petals drifting'
              : 'change: rain stopped',
        );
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
    if (gesture === 'hop') {
      this.triggerImpulseHop(1.0);
    }
  }

  public triggerImpulseHop(strength = 1.0): void {
    this.anim.hopTriggerStrength = strength;
    this.anim.hopTriggerSeq += 1;
  }

  public maybeTriggerPoutTurnAway(mood: CompanionMood, text: string): void {
    if (
      (mood === 'annoyed' || mood === 'smug') &&
      isShortRefusalText(text)
    ) {
      this.anim.poutTurnAwaySeq += 1;
      this.triggerImpulseHop(0.75);
    }
  }

  public triggerMiBonk(): void {
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.anim.bonkedUntil = now + 2600;
    this.anim.isSitting = false;
    this.anim.isSittingOnGround = false;
    this.triggerImpulseHop(1.25);
    soundEngine.playBonkBoing();
    this.setMood('annoyed');
    this.speakReaction({
      text: 'ow!! hey—watch where you drop that.',
      mood: 'annoyed',
      gesture: 'hop',
      durationMs: 3600,
    });
    this.recordPhysicalEvent('[a falling stone block bonked Mi on the head]');
  }

  public triggerMiStartle(blockPos: [number, number, number]): void {
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.anim.startledUntil = now + 1800;
    this.anim.lookTarget = [blockPos[0], 0.35, blockPos[2]];
    this.triggerImpulseHop(0.95);
    soundEngine.playPaperPop();
    this.setMood('surprised');
    this.speakReaction({
      text: '...whoa! where did that block come from?',
      mood: 'surprised',
      gesture: 'hop',
      durationMs: 3200,
    });
    this.recordPhysicalEvent('[a stone block dropped right next to Mi]');
  }

  public dropPhysicsBlock(nearMi = false): void {
    soundEngine.unlock();
    const maxBlocks = 4;
    // Recycle oldest block if already at 4
    if (this.physicsBlocks.length >= maxBlocks) {
      this.physicsBlocks.shift();
    }
    const [mx, , mz] = this.anim.position;
    let x: number;
    let z: number;
    if (nearMi) {
      // Drop playfully near Mi (sometimes right above for a bonk!)
      const angle = Math.random() * Math.PI * 2;
      const radius = Math.random() < 0.38 ? 0.14 : 0.78 + Math.random() * 0.55;
      const clamped = clampToIsland(mx + Math.cos(angle) * radius, mz + Math.sin(angle) * radius);
      x = clamped.x;
      z = clamped.z;
    } else {
      // Drop near a neat stacking spot beside the clearing / near Mi
      const idx = this.physicsBlocks.length;
      const stackBaseX = 1.45;
      const stackBaseZ = 0.65;
      const jitter = idx === 0 ? 0 : (Math.random() - 0.5) * 0.28;
      x = stackBaseX + jitter;
      z = stackBaseZ + (Math.random() - 0.5) * 0.28;
    }
    const block: PhysicsBlock = {
      id: `pblock_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 5)}`,
      x,
      y: 3.1 + Math.random() * 0.45,
      z,
      vx: (Math.random() - 0.5) * 0.25,
      vy: -0.6,
      vz: (Math.random() - 0.5) * 0.25,
      rotY: (Math.random() - 0.5) * 0.45,
      size: 0.42,
      grounded: false,
      hasTriggeredBonk: false,
      hasTriggeredStartle: false,
      carriedByMi: false,
    };
    this.physicsBlocks.push(block);
    soundEngine.playPaperPop();
    this.anim.lookTarget = [x, 1.35, z];
    this.setState({
      physicsBlockCount: this.physicsBlocks.length,
      lastActivityAt: Date.now(),
    });
    this.recordPhysicalEvent(`[user dropped a stackable stone block (${this.physicsBlocks.length}/4)]`);
    miActiveInference.recordWorldChangeDelta('change: block dropped nearby');
  }

  public clearPhysicsBlocks(): void {
    this.physicsBlocks.length = 0;
    if (this.anim.heldProp === 'block') {
      this.anim.heldProp = 'none';
      this.anim.isCarrying = false;
    }
    soundEngine.playPaperPop();
    this.setState({
      physicsBlockCount: 0,
      heldProp: this.anim.heldProp,
      lastActivityAt: Date.now(),
    });
  }

  public togglePortableLantern(mode: 'toggle_light' | 'toggle_carry' = 'toggle_carry'): void {
    soundEngine.unlock();
    if (mode === 'toggle_light') {
      const nextLit = !this.state.portableLanternLit;
      soundEngine.playSoftChime(nextLit ? 820 : 540);
      this.setState({ portableLanternLit: nextLit, lastActivityAt: Date.now() });
      return;
    }
    const nextCarried = !this.state.portableLanternCarried;
    soundEngine.playSoftChime(nextCarried ? 780 : 580);
    if (nextCarried) {
      this.anim.heldProp = 'lantern';
      this.anim.isCarrying = true;
      this.anim.isSitting = false;
      this.anim.isSittingOnGround = false;
      this.setFocusTarget(
        {
          id: 'portable_lantern',
          label: 'warm lantern',
          position: [2.98, 0, -2.95],
          lookHeight: 0.24,
          footprintRadius: 0.42,
          inspected: true,
        },
        { gaze: true },
      );
      this.setState({
        portableLanternLit: true,
        portableLanternCarried: true,
        heldProp: 'lantern',
        lastActivityAt: Date.now(),
      });
      this.speakReaction({
        text: '...warm little light. i can carry it.',
        mood: 'happy',
        gesture: 'tilt',
        durationMs: 3600,
      });
      this.recordPhysicalEvent('[Mi picked up the warm glowing lantern]');
    } else {
      if (this.anim.heldProp === 'lantern') {
        this.anim.heldProp = 'none';
        this.anim.isCarrying = false;
      }
      this.setFocusTarget(
        {
          id: 'portable_lantern',
          label: 'warm lantern',
          position: [2.98, 0, -2.95],
          lookHeight: 0.24,
          footprintRadius: 0.42,
          inspected: true,
        },
        { gaze: true },
      );
      this.setState({
        portableLanternCarried: false,
        heldProp: this.anim.heldProp,
        lastActivityAt: Date.now(),
      });
      this.speakReaction({
        text: '...setting the lantern back by the bench.',
        mood: 'neutral',
        durationMs: 3000,
      });
    }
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
      soundEngine.setVoiceBlipsEnabled(d.settings.voiceBlipsEnabled);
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
