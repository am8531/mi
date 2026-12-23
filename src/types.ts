import type { MiEmoteGlyphKind } from './components/MiCharacterModel';
import type { MiHandPoseId } from './character/miExpressionRig';

export type CompanionMood =
  | 'neutral'
  | 'curious'
  | 'happy'
  | 'smug'
  | 'annoyed'
  | 'confused'
  | 'sad'
  | 'surprised'
  | 'sleepy'
  | 'focused';

export type CompanionGesture =
  | 'none'
  | 'hop'
  | 'tilt'
  | 'wave'
  | 'sit'
  | 'spin'
  | 'shrug';

export type BuiltInPropKind =
  | 'music_box'
  | 'dice'
  | 'ball'
  | 'paper_plane'
  | 'teacup'
  | 'sticky_note'
  | 'pinwheel'
  | 'bell'
  | 'telescope'
  | 'bubble_wand'
  | 'ukulele'
  | 'camera';

export type PropKind = BuiltInPropKind | 'standee';

export type CanvasTarget = 'floor' | 'easel';

export type CameraFocusMode =
  | 'auto'
  | 'mi'
  | 'focus'
  | 'wide'
  | 'avatar'
  | 'together'
  | 'first_person'
  | 'free'
  | 'floor'
  | 'easel';

export interface FocusTargetInfo {
  id: string;
  label: string;
  position: [number, number, number];
  lookHeight: number;
  footprintRadius: number;
  inspected: boolean;
}

export type TimeOfDay = 'morning' | 'golden' | 'twilight';

export type HairColorId = 'walnut' | 'espresso' | 'auburn' | 'honey' | 'midnight';

export type OutfitThemeId = 'sage' | 'terracotta' | 'cobalt' | 'plum';

export type HatStyleOption = 'sunhat' | 'beret';

export type CloakStyleOption = 'closed' | 'split';

export type MiHeldProp =
  | 'none'
  | 'brush'
  | 'net'
  | 'tea'
  | 'watering_can'
  | 'letter'
  | 'block'
  | 'lantern';

export type SoloActionPose =
  | 'none'
  | 'sketching'
  | 'kicking'
  | 'chime_tap'
  | 'telescope_peer'
  | 'cozy_sit';

export type GardenWeather = 'breeze' | 'petals' | 'drizzle';

export type StringLightsMode = 'auto' | 'on' | 'off';

export type WalkSpeedOption = 'relaxed' | 'normal' | 'lively';

export type VoicePitchOption = 'low' | 'warm' | 'bright';

export type InkColor = '#2a231d' | '#c45335' | '#3b5f8a' | '#42634c';

export type BrushSize = 'fine' | 'medium' | 'bold';

export interface WorldProp {
  id: string;
  kind: PropKind;
  name: string;
  position: [number, number, number];
  rotationY: number;
  colorBloom: number; // 0 = subdued clay, 1 = lively painted finish
  active: boolean;
  // Prop-specific state
  diceValue?: number;
  noteText?: string;
  svg?: string;
  accentColor?: string;
  createdAt: number;
  lastInteractedAt?: number;
}

export interface DrawOperation {
  op:
    | 'line'
    | 'polyline'
    | 'circle'
    | 'arc'
    | 'text'
    | 'scribble'
    | 'erase_region'
    | 'clear';
  x?: number;
  y?: number;
  x2?: number;
  y2?: number;
  r?: number;
  startAngle?: number;
  endAngle?: number;
  points?: [number, number][];
  value?: string;
  size?: number;
  color?: string;
  width?: number;
}

export interface MoveToStep {
  type: 'move_to';
  target: string; // 'floor' | 'easel' | 'bench' | 'center' | propId | 'point'
  x?: number;
  z?: number;
}

export interface SpeakStep {
  type: 'speak';
  text: string;
  emotion?: CompanionMood;
}

export interface DrawStep {
  type: 'draw';
  canvas: CanvasTarget;
  operations: DrawOperation[];
}

export interface InteractPropStep {
  type: 'interact_prop';
  propId: string;
  interaction: 'wind' | 'inspect' | 'kick' | 'roll' | 'sip' | 'toggle_color';
}

export interface SpawnStandeeStep {
  type: 'spawn_standee';
  name: string;
  svg: string;
  accentColor?: string;
}

export type LandmarkTarget =
  | 'tree'
  | 'lamp'
  | 'puddle'
  | 'sprout'
  | 'books'
  | 'sun'
  | 'mailbox';

export type CanvasTemplateKind = 'grid' | 'hangman' | 'star' | 'blank';

export interface InteractLandmarkStep {
  type: 'interact_landmark';
  landmark: LandmarkTarget;
}

export interface SpawnPropStep {
  type: 'spawn_prop';
  propKind: BuiltInPropKind;
  noteText?: string;
}

export interface LookAtStep {
  type: 'look_at';
  target: string; // 'user' | 'floor' | 'easel' | 'bench' | 'tree' | 'lamp' | 'puddle' | 'sprout' | 'books' | 'sun' | 'mailbox' | 'sky' | 'scan_floor' | 'survey_world' | propId
  ms?: number;
}

export interface SetAtmosphereStep {
  type: 'set_atmosphere';
  timeOfDay?: TimeOfDay;
  weather?: GardenWeather;
}

export interface ChangeAppearanceStep {
  type: 'change_appearance';
  wearHat?: boolean;
  hairColor?: HairColorId;
  outfitTheme?: OutfitThemeId;
}

export interface WriteMailboxNoteStep {
  type: 'write_mailbox_note';
  note: string;
}

export interface StampTemplateStep {
  type: 'stamp_template';
  canvas: CanvasTarget;
  template: CanvasTemplateKind;
}

export interface MovePropStep {
  type: 'move_prop';
  propId: string;
  x: number;
  z: number;
}

export interface EmoteStep {
  type: 'emote';
  emotion: CompanionMood;
  gesture?: CompanionGesture;
}

export interface WaitStep {
  type: 'wait';
  ms: number;
}

export type ActionStep =
  | MoveToStep
  | SpeakStep
  | DrawStep
  | InteractPropStep
  | InteractLandmarkStep
  | SpawnPropStep
  | SpawnStandeeStep
  | LookAtStep
  | SetAtmosphereStep
  | ChangeAppearanceStep
  | WriteMailboxNoteStep
  | StampTemplateStep
  | MovePropStep
  | EmoteStep
  | WaitStep;

export interface CompanionResponse {
  mood: CompanionMood;
  steps: ActionStep[];
  memoryUpdate?: {
    addFact?: string;
    diaryEntry?: string;
  };
}

export interface MemoryItem {
  id: string;
  text: string;
  kind: 'fact' | 'rule';
  createdAt: number;
  strength?: number;
}

export interface DiaryEntry {
  id: string;
  text: string;
  mood: CompanionMood;
  createdAt: number;
}

export interface SavedSketch {
  id: string;
  title: string;
  target: CanvasTarget;
  dataUrl: string;
  thumbnailDataUrl?: string;
  createdAt: number;
}

export type RoutingTier = 'mi_brain' | 'cloud_llm';

export interface TranscriptMessage {
  id: string;
  role: 'user' | 'companion' | 'event';
  text: string;
  mood?: CompanionMood;
  tier?: RoutingTier;
  sourceLabel?: string;
  latencyMs?: number;
  actionSummary?: string;
  captureId?: string;
  timestamp: number;
}

export type ThinkingLevelOption = 'auto' | 'low' | 'medium' | 'high';

export type MischiefLevel = 'polite' | 'playful' | 'chaotic';

export type DialogueStyleOption = 'terse' | 'normal' | 'expressive';

export type CircadianClockMode = 'realtime' | 'accelerated' | 'manual';

export type TouchZone = 'head' | 'beret' | 'cheek' | 'hand' | 'body' | 'floor';

export type TouchGestureKind =
  | 'head_pat'
  | 'head_tap'
  | 'beret_tap'
  | 'cheek_rub'
  | 'body_hold'
  | 'hand_touch'
  | 'rapid_poke'
  | 'floor_tap';

export interface CompanionSettings {
  // Cloud Gemini API options (key stays strictly on server env)
  model: string;
  customAiStudioModel: string;
  thinkingLevel: ThinkingLevelOption;

  // Multimodal Vision & Context options
  visionEnabled: boolean;
  visionCoordGrid: boolean;
  visionResolution: 384 | 512 | 768;
  historyWindow: number;

  // Companion Personality & Embodied Neural Brain
  mischiefLevel: MischiefLevel;
  dialogueStyle: DialogueStyleOption;
  customPersonaNote: string;
  neuralAutonomyEnabled: boolean;
  localFastActions: boolean;
  offlineFirstRouting: boolean;
  earsEscalationThreshold: number; // 0.30..0.90

  // Companion Wardrobe & Living Presence
  cloakStyle: CloakStyleOption;
  wearHat: boolean;
  hatStyle: HatStyleOption;
  halftoneEnabled: boolean;
  showEmoteGlyphs: boolean;
  wearScarf: boolean;
  wearHairpin: boolean;
  hairColor: HairColorId;
  outfitTheme: OutfitThemeId;
  cursorTracking: boolean;
  walkSpeed: WalkSpeedOption;
  voicePitch: VoicePitchOption;
  voiceBlipsEnabled: boolean;

  // World, Continuous 24h Circadian Clock, Atmosphere, Camera & Audio
  clockMode: CircadianClockMode;
  manualHour: number; // 0..24 continuous
  sunHeight: number | null; // null = synced to circadian hour; 0..1 manual sun altitude override
  timeOfDay: TimeOfDay; // legacy quick-preset sync
  weather: GardenWeather;
  stringLights: StringLightsMode;
  gazeboEnabled: boolean;
  showAiStateCard: boolean;
  ambientLife: boolean;
  exposure: number;
  cameraFov: number;
  shadowsEnabled: boolean;
  muted: boolean;
  ambientMusic: boolean;
  masterVolume: number;
  paperGrainEnabled: boolean;
  autoCameraFollow: boolean;
  speechDurationSec: number;
}

export interface PersistedWorldData {
  version: 1;
  mood: CompanionMood;
  props: WorldProp[];
  memories: MemoryItem[];
  diary: DiaryEntry[];
  sketches: SavedSketch[];
  floorDataUrl: string | null;
  easelDataUrl: string | null;
  transcript: TranscriptMessage[];
  settings: CompanionSettings;
  cortexMind?: unknown;
}

export interface NeuralRigChannels {
  // Head & Gaze (6)
  headYawOffset: number; // -0.45..+0.45 rad
  headPitchOffset: number; // -0.30..+0.35 rad
  headTiltRollZ: number; // -0.32..+0.32 rad
  eyeDartX: number; // -0.85..+0.85
  eyeDartY: number; // -0.65..+0.65
  gazeAvoidance: number; // 0..1 (0 = locks eyes, 1 = shyly looks down/aside)
  // Body, Posture & Gait (6)
  torsoLeanForward: number; // -0.24..+0.28 rad
  torsoSlump: number; // -0.12..+0.25
  shoulderAngleAway: number; // -0.55..+0.55 rad
  walkBounceAmp: number; // 0.45..1.75
  walkStrideCadence: number; // 0.65..1.45
  walkHesitation: number; // 0..1
  // Floating Puff-Hands & Silhouette (5)
  handHeightOffset: number; // -0.16..+0.20
  handSpread: number; // -0.20..+0.26
  handAsymmetry: number; // -1..+1
  cloakSwayAmp: number; // 0.4..1.8
  breathSpeed: number; // 0.55..1.65
}

export interface NeuralExpressionChannels {
  eyelidDroop: number; // 0..1 (0 wide-eyed, 1 half-lidded/drowsy)
  eyeSquintHappy: number; // 0..1 (smoothly curves into ^ ^ crescents)
  browTilt: number; // -1..+1 (-1 worried/sad, 0 neutral, +1 pouty/annoyed)
  mouthCurve: number; // -1..+1 (-1 frown/pout to +1 warm smile)
  mouthOpen: number; // 0..1 (tiny gasp/yawn/awe)
  blushIntensity: number; // 0..1
  blinkRateScale: number; // 0.45..1.85
}

export type LiveGazeSourceKind =
  | 'nap'
  | 'pout_away'
  | 'hug'
  | 'user_avatar'
  | 'user_camera'
  | 'drawing'
  | 'mail'
  | 'carousel'
  | 'butterfly_perch'
  | 'butterfly'
  | 'focus_target'
  | 'look_target'
  | 'walk_dest'
  | 'cursor'
  | 'survey'
  | 'idle';

export interface CompanionAnimationState {
  position: [number, number, number];
  targetPosition: [number, number, number];
  velocity: [number, number];
  facingAngle: number;
  lookTarget: [number, number, number] | null;
  headPitchOverride: number | null;
  headPitchOverrideUntil: number;
  gazeQueue: { target: [number, number, number] | null; holdSec: number; tilt?: number }[];
  isMoving: boolean;
  isSitting: boolean;
  isCrouching: boolean;
  isNapping: boolean;
  isDrawing: boolean;
  isWatchingDrawing: boolean;
  drawingCanvas: CanvasTarget | null;
  handDrawWorldPos: [number, number, number] | null;
  handInteractTarget: [number, number, number] | null;
  activeGesture: CompanionGesture;
  gestureStartedAt: number;
  // Live user sensory cues (written at frame/pointer rate, zero React setState)
  isUserDrawingNow: boolean;
  lastUserDrawWorldPos: [number, number, number] | null;
  cameraProximity: number; // world units camera -> Mi
  cameraStareDot: number; // [-1..1] alignment between camera forward ray and Mi
  cameraStareDuration: number; // seconds user stared directly at Mi
  cameraAngularSpeed: number; // rad/s orbit speed (detects camera spin/shake)
  pointerNdcX: number; // [-1..1]
  pointerNdcY: number; // [-1..1]
  pointerDistToMi: number; // normalized [0..1]
  // Legacy summary scalars (synced from MoE rig for backwards compatibility)
  neuralGazeFinger: number; // 0..1
  neuralGazeCamera: number; // 0..1
  neuralGazeShyAway: number; // 0..1
  neuralGazeInterest: number; // 0..1
  neuralHeadTilt: number; // [-0.35..0.35] rad
  neuralBodyLean: number; // [-0.25..0.25] rad
  neuralSpeedScale: number; // [0.65..1.35]
  // Continuous 24-channel MoE Neural Rig & Procedural Facial Expression state (30-60 Hz)
  neuralRig: NeuralRigChannels;
  neuralExpr: NeuralExpressionChannels;
  dominantEmotion: string;
  liveRigEmotion: string;
  manualEmotionOverride: string | null;
  manualSecondaryEmotion: string | null;
  attitudeStance: string;
  mischiefLevelNow: number; // 0..1 for lopsided smirk modulation
  // Continuous 24h circadian hour (updated smoothly, zero React re-render overhead)
  circadianHour: number;
  ambientLightLevel: number; // 0..1
  // Live typewriter-synced comic lip-sync state (updated per character, zero React overhead)
  isTypingSpeech: boolean;
  speechChar: string;
  speechCharIndex: number;
  // Project Carousel Edition rig props, special actions & butterfly perch anchors
  isCarrying: boolean;
  isWindingCarousel: boolean;
  isSwingingNet: boolean;
  heldProp: MiHeldProp;
  hatPerchWorldPos: [number, number, number];
  handPerchWorldPos: [number, number, number];
  butterflyPerchOnMi: 'none' | 'hat' | 'hand';
  // Yumi spring rig reactions, ground sitting, bonk/startle/pout & butterfly tracking
  isSittingOnGround: boolean;
  bonkedUntil: number;
  startledUntil: number;
  poutTurnAwaySeq: number;
  hopTriggerSeq: number;
  hopTriggerStrength: number;
  butterflyFocusPos: [number, number, number] | null;
  questionEmoteUntil: number;
  questionEmoteSeq: number;
  // Precision 3D Focus target & camera movement timestamp (read at 60 FPS without React re-renders)
  focusTarget: FocusTargetInfo | null;
  focusUpdatedAt: number;
  cameraMovingAt: number;
  // Pre-allocated live gaze origin (headPivot world pos) & gaze target for zero-GC 3D Focus sightline
  headGazeOrigin: [number, number, number];
  activeGazeWorldTarget: [number, number, number];
  hasActiveGazeWorldTarget: boolean;
  // Zero-GC live gaze telemetry for top-right Focus/Gaze HUD
  liveGazeSource: LiveGazeSourceKind;
  liveGazeWorldX: number;
  liveGazeWorldY: number;
  liveGazeWorldZ: number;
  liveGazeHeadYaw: number;
  // Mutually exclusive poke vs. caress animation & orbit-lock flags (read at 60 FPS)
  caressOrbitLocked: boolean;
  pokeReactionUntil: number;
  pokeReactionSeq: number;
  pokeEmoteKind: 'exclaim' | 'anger';
  pokeEmotionKind: string;
  pokeHandPose: MiHandPoseId;
  suppressHeartsUntil: number;
  caressLeanUntil: number;
  caressLeanDir: number;
  caressSquishSeq: number;
  caressEmotionUntil: number;
  caressHeartUntil: number;
  caressEmotionKind: string;
  caressHandPose: MiHandPoseId;
  // Priority-1 timed reaction state (chat reply, gift, drawing, emote) that expires cleanly to calm rest
  reactionEmotion: string | null;
  reactionExpiresAt: number;
  reactionEmoteGlyph: MiEmoteGlyphKind | null;
  reactionHandPose: MiHandPoseId | null;
  chatExpressionLockUntil: number;
  // Live tracked status of Mi's last requested physical action for grounded [LIVE SCENE] context
  lastActionIntent: string | null;
  lastActionLabel: string | null;
  lastActionStatus: 'idle' | 'walking' | 'executing' | 'completed' | 'failed';
  lastActionUpdatedAt: number;
  // Autonomous free-will solo activity pose, live HUD activity pill, and live bouncy ball tracking
  soloActionPose: SoloActionPose;
  autonomousActivityLabel: string | null;
  autonomousActivityCategory: string | null;
  ballWorldPos: [number, number, number] | null;
  ballKickSeq: number;
  ballKickVel: [number, number, number];
  // Live user chat-box focus & typing timestamps so Yumi pauses calmly and looks at you while talking
  chatFocused?: boolean;
  userTypingAt?: number;
}
