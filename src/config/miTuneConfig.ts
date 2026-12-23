import { useSyncExternalStore } from 'react';
import {
  type AvatarActionId,
  type AvatarShortcutAnchor,
  type AvatarShortcutLayout,
  type AvatarShortcutStyle,
  DEFAULT_AVATAR_SHORTCUT_ANCHOR,
  DEFAULT_AVATAR_SHORTCUT_LAYOUT,
  DEFAULT_AVATAR_SHORTCUT_OFFSET_X,
  DEFAULT_AVATAR_SHORTCUT_OFFSET_Y,
  DEFAULT_AVATAR_SHORTCUT_OPACITY,
  DEFAULT_AVATAR_SHORTCUT_SCALE,
  DEFAULT_AVATAR_SHORTCUT_STYLE,
  DEFAULT_PINNED_AVATAR_SHORTCUTS,
  clampShortcutOffset,
  clampShortcutOpacity,
  clampShortcutScale,
  migratePinnedShortcutsWithHug,
  sanitizeAvatarShortcutList,
  sanitizeShortcutAnchor,
  sanitizeShortcutLayout,
  sanitizeShortcutStyle,
} from '../character/avatarActionRegistry';
import type { MeadowGrassDensity } from '../world/miMeadowPolish';
import type { MiInitiativeLevel } from '../brain/miAgencyEngine';

export type SkyThemePreset = 'paper_daylight' | 'overcast' | 'night' | 'dream';
export type DefaultCameraModeOption = 'auto' | 'mi' | 'focus' | 'wide';
export type PerimeterFenceStyle = 'partial_back' | 'full_ring' | 'open_horizon';

export interface WorldTuneSection {
  clearingRadius: number;
  propSpread: number;
  autoScaleUnlockedProps: boolean;
  fenceStyle: PerimeterFenceStyle;
  foliageDensity: number;
  meadowGrassDensity: MeadowGrassDensity;
  warmPaperVignette: boolean;
  skyPreset: SkyThemePreset;
  ambientLightIntensity: number;
  directionalLightIntensity: number;
  fogDensity: number;
  inkOutlineThickness: number;
  inkOutlineDarkness: number;
  butterflyCount: number;
  butterflySpeed: number;
  floatingDustEnabled: boolean;
  streetlampGlowIntensity: number;
  carouselSpinSpeed: number;
}

export interface CameraTuneSection {
  defaultMode: DefaultCameraModeOption;
  baseFov: number;
  portraitFov: number;
  verticalOffset: number;
  springStiffness: number;
  springDamping: number;
  orbitSensitivity: number;
  pinchZoomSpeed: number;
  minZoomDist: number;
  maxZoomDist: number;
  focusReticleEnabled: boolean;
  reticleOpacity: number;
  sightlineArcEnabled: boolean;
  tapToFocusEnabled: boolean;
  focusVignettePct: number;
  showCameraJoystick: boolean;
  joystickMoveSpeed: number;
  twoFingerSwipePan: boolean;
  twoFingerPanSensitivity: number;
  invertPanDirection: boolean;
}

export interface BrainTuneSection {
  surpriseThresholdPct: number;
  familiarityRate: number;
  errorDecaySpeed: number;
  curiosityGain: number;
  wanderFrequency: number;
  idlePauseMinSec: number;
  idlePauseMaxSec: number;
  moodDriftSpeed: number;
  moodBaselineLock: boolean;
  unpromptedWhispersEnabled: boolean;
  whisperCooldownSec: number;
  responseMaxWordsBias: number;
  llmTemperature: number;
  llmTopP: number;
  llmMaxTokens: number;
  builtInPlasticityEnabled: boolean;
  builtInLearningRate: number;
  builtInGruMomentum: number;
  builtInHopfieldBeta: number;
  builtInCortexInfluence: number;
  emotionalPersistenceSec: number;
  emotionTransitionSmoothing: number;
  minDwellHysteresisSec: number;
  freeWillActivitiesEnabled: boolean;
  soloActivityPace: number;
  autonomousDrawingEnabled: boolean;
  autoDrawFrequency: number;
  allowMiClearOldSketches: boolean;
  miInitiativeLevel: MiInitiativeLevel;
  llmAutonomousDecisions: boolean;
}

export interface MemoryTuneSection {
  topKRecall: number;
  dedupSimilarityThreshold: number;
  recencyVsSemantic: number;
  autoSaveEpisodic: boolean;
  visualMatchThreshold: number;
}

export interface SensesTuneSection {
  activeScanIntervalMs: number;
  idleScanIntervalMs: number;
  dutyCycleMultiplier: number;
  staticSkipSensitivityPct: number;
  captureJpegQuality: number;
  gazeLockHysteresisSec: number;
  lookAtUserWhileChatting: boolean;
  pauseLiveEyesDuringReply: boolean;
  liveEyesEnabled: boolean;
}

export interface BodyAudioTuneSection {
  walkSpeedScale: number;
  stepBounceScale: number;
  maxCloakTiltDeg: number;
  headTurnSpeed: number;
  bodyFollowThroughDeg: number;
  blinkIntervalSec: number;
  emoteTtlSec: number;
  typewriterMsPerChar: number;
  speechAutoFadeSec: number;
  masterVolume: number;
  muted: boolean;
  voiceBlipsVolume: number;
  baseVoicePitchHz: number;
  pitchVarianceHz: number;
  lowPassWarmthHz: number;
  footstepVolume: number;
  carouselMusicVolume: number;
  ambientDroneVolume: number;
  // Upgraded 28-channel facial expression rig controls
  expressionIntensity: number;
  asymmetricBrowsEyes: boolean;
  idleMicroHabitsFreq: 'off' | 'subtle' | 'lively';
  speechLipSyncEnabled: boolean;
  sketchbookFaceFxEnabled: boolean;
}

export type AvatarHairStyle = 'short_cropped' | 'messy_bob' | 'long_wavy' | 'ponytail';

export interface AvatarPaletteOption {
  id: string;
  label: string;
  hex: string;
}

export const AVATAR_COAT_PALETTES: readonly AvatarPaletteOption[] = [
  { id: 'charcoal_slate', label: 'Charcoal Slate', hex: '#4a5263' },
  { id: 'forest_sage', label: 'Forest Sage', hex: '#5c7a67' },
  { id: 'warm_ochre', label: 'Warm Ochre', hex: '#c8944c' },
  { id: 'dusty_rose', label: 'Dusty Rose', hex: '#b87680' },
  { id: 'midnight_ink', label: 'Midnight Ink', hex: '#2b3354' },
  { id: 'cream_linen', label: 'Cream Linen', hex: '#ded6c5' },
] as const;

export const AVATAR_HAIR_PALETTES: readonly AvatarPaletteOption[] = [
  { id: 'ink_navy', label: 'Ink Navy', hex: '#232946' },
  { id: 'espresso', label: 'Espresso', hex: '#3c2b24' },
  { id: 'warm_chestnut', label: 'Warm Chestnut', hex: '#7a4b32' },
  { id: 'ash_silver', label: 'Ash Silver', hex: '#9ea3ad' },
  { id: 'soft_blonde', label: 'Soft Blonde', hex: '#d7b97a' },
] as const;

export const AVATAR_SCARF_PALETTES: readonly AvatarPaletteOption[] = [
  { id: 'terracotta', label: 'Terracotta', hex: '#c6674c' },
  { id: 'cream_wool', label: 'Cream Wool', hex: '#f2ece1' },
  { id: 'meadow_sage', label: 'Meadow Sage', hex: '#6b8a78' },
  { id: 'dusty_blue', label: 'Dusty Blue', hex: '#607c9e' },
  { id: 'warm_ochre', label: 'Ochre', hex: '#d4a253' },
  { id: 'plum_berry', label: 'Plum Berry', hex: '#9e536b' },
] as const;

export interface AvatarTuneSection {
  avatarEnabled: boolean;
  coatColor: string;
  hairStyle: AvatarHairStyle;
  hairColor: string;
  scarfEnabled: boolean;
  scarfColor: string;
  avatarScale: number;
  firstPersonEnabled: boolean;
  firstPersonLookSensitivity: number;
  firstPersonHeadBob: boolean;
  pinnedShortcuts: AvatarActionId[];
  hugShortcutMigrated: boolean;
  shortcutLayout: AvatarShortcutLayout;
  shortcutAnchor: AvatarShortcutAnchor;
  shortcutStyle: AvatarShortcutStyle;
  shortcutScale: number;
  shortcutOpacity: number;
  shortcutOffsetX: number;
  shortcutOffsetY: number;
  showInteractionBarWhenAvatarOff: boolean;
}

export interface MiTuneConfig {
  version: 1;
  vastMeadowMigrated?: boolean;
  voicePitchUpgradedV2?: boolean;
  world: WorldTuneSection;
  camera: CameraTuneSection;
  brain: BrainTuneSection;
  memory: MemoryTuneSection;
  senses: SensesTuneSection;
  bodyAudio: BodyAudioTuneSection;
  avatar: AvatarTuneSection;
}

export type MiTuneCategoryKey = Exclude<
  keyof MiTuneConfig,
  'version' | 'vastMeadowMigrated' | 'voicePitchUpgradedV2'
>;

export const MI_TUNE_STORAGE_KEY = 'mi_tune_config_v1';

export const DEFAULT_MI_TUNE_CONFIG: MiTuneConfig = {
  version: 1,
  vastMeadowMigrated: true,
  voicePitchUpgradedV2: true,
  world: {
    clearingRadius: 30.0,
    propSpread: 1.65,
    autoScaleUnlockedProps: true,
    fenceStyle: 'partial_back',
    foliageDensity: 55,
    meadowGrassDensity: 'lush',
    warmPaperVignette: true,
    skyPreset: 'paper_daylight',
    ambientLightIntensity: 1.0,
    directionalLightIntensity: 1.0,
    fogDensity: 0.018,
    inkOutlineThickness: 1.0,
    inkOutlineDarkness: 1.0,
    butterflyCount: 5,
    butterflySpeed: 1.0,
    floatingDustEnabled: true,
    streetlampGlowIntensity: 1.0,
    carouselSpinSpeed: 1.0,
  },
  camera: {
    defaultMode: 'auto',
    baseFov: 46,
    portraitFov: 34,
    verticalOffset: 0.12,
    springStiffness: 22,
    springDamping: 1.0,
    orbitSensitivity: 1.0,
    pinchZoomSpeed: 1.0,
    minZoomDist: 2.2,
    maxZoomDist: 63.0,
    focusReticleEnabled: false,
    reticleOpacity: 0.85,
    sightlineArcEnabled: true,
    tapToFocusEnabled: true,
    focusVignettePct: 16,
    showCameraJoystick: false,
    joystickMoveSpeed: 1.1,
    twoFingerSwipePan: true,
    twoFingerPanSensitivity: 1.0,
    invertPanDirection: false,
  },
  brain: {
    surpriseThresholdPct: 42,
    familiarityRate: 0.36,
    errorDecaySpeed: 1.0,
    curiosityGain: 1.0,
    wanderFrequency: 1.0,
    idlePauseMinSec: 6,
    idlePauseMaxSec: 12,
    moodDriftSpeed: 1.0,
    moodBaselineLock: false,
    unpromptedWhispersEnabled: true,
    whisperCooldownSec: 75,
    responseMaxWordsBias: 24,
    llmTemperature: 0.72,
    llmTopP: 0.9,
    llmMaxTokens: 160,
    builtInPlasticityEnabled: true,
    builtInLearningRate: 0.35,
    builtInGruMomentum: 0.72,
    builtInHopfieldBeta: 8.0,
    builtInCortexInfluence: 0.65,
    emotionalPersistenceSec: 65,
    emotionTransitionSmoothing: 0.55,
    minDwellHysteresisSec: 2.4,
    freeWillActivitiesEnabled: true,
    soloActivityPace: 1.0,
    autonomousDrawingEnabled: true,
    autoDrawFrequency: 1.0,
    allowMiClearOldSketches: true,
    miInitiativeLevel: 'balanced',
    llmAutonomousDecisions: true,
  },
  memory: {
    topKRecall: 4,
    dedupSimilarityThreshold: 0.88,
    recencyVsSemantic: 0.35,
    autoSaveEpisodic: true,
    visualMatchThreshold: 0.55,
  },
  senses: {
    activeScanIntervalMs: 350,
    idleScanIntervalMs: 1000,
    dutyCycleMultiplier: 3.0,
    staticSkipSensitivityPct: 1.8,
    captureJpegQuality: 0.78,
    gazeLockHysteresisSec: 2.2,
    lookAtUserWhileChatting: true,
    pauseLiveEyesDuringReply: true,
    liveEyesEnabled: true,
  },
  bodyAudio: {
    walkSpeedScale: 1.0,
    stepBounceScale: 1.0,
    maxCloakTiltDeg: 7.5,
    headTurnSpeed: 10.5,
    bodyFollowThroughDeg: 24,
    blinkIntervalSec: 3.8,
    emoteTtlSec: 2.2,
    typewriterMsPerChar: 32,
    speechAutoFadeSec: 5.5,
    masterVolume: 0.72,
    muted: false,
    voiceBlipsVolume: 0.85,
    baseVoicePitchHz: 610,
    pitchVarianceHz: 42,
    lowPassWarmthHz: 1320,
    footstepVolume: 0.65,
    carouselMusicVolume: 0.78,
    ambientDroneVolume: 0.5,
    expressionIntensity: 1.0,
    asymmetricBrowsEyes: true,
    idleMicroHabitsFreq: 'subtle',
    speechLipSyncEnabled: true,
    sketchbookFaceFxEnabled: true,
  },
  avatar: {
    avatarEnabled: false,
    coatColor: '#5c7a67',
    hairStyle: 'messy_bob',
    hairColor: '#232946',
    scarfEnabled: true,
    scarfColor: '#c6674c',
    avatarScale: 1.08,
    firstPersonEnabled: false,
    firstPersonLookSensitivity: 1.0,
    firstPersonHeadBob: true,
    pinnedShortcuts: [...DEFAULT_PINNED_AVATAR_SHORTCUTS],
    hugShortcutMigrated: true,
    shortcutLayout: DEFAULT_AVATAR_SHORTCUT_LAYOUT,
    shortcutAnchor: DEFAULT_AVATAR_SHORTCUT_ANCHOR,
    shortcutStyle: DEFAULT_AVATAR_SHORTCUT_STYLE,
    shortcutScale: DEFAULT_AVATAR_SHORTCUT_SCALE,
    shortcutOpacity: DEFAULT_AVATAR_SHORTCUT_OPACITY,
    shortcutOffsetX: DEFAULT_AVATAR_SHORTCUT_OFFSET_X,
    shortcutOffsetY: DEFAULT_AVATAR_SHORTCUT_OFFSET_Y,
    showInteractionBarWhenAvatarOff: true,
  },
};

function clampNum(val: unknown, fallback: number, min: number, max: number): number {
  const n = typeof val === 'number' ? val : Number(val);
  if (!Number.isFinite(n)) return fallback;
  return n < min ? min : n > max ? max : n;
}

function clampInt(val: unknown, fallback: number, min: number, max: number): number {
  return Math.round(clampNum(val, fallback, min, max));
}

function asBool(val: unknown, fallback: boolean): boolean {
  return typeof val === 'boolean' ? val : fallback;
}

function asHexColor(val: unknown, fallback: string): string {
  if (typeof val !== 'string') return fallback;
  return /^#[0-9a-fA-F]{6}$/.test(val.trim()) ? val.trim().toLowerCase() : fallback;
}

function cloneConfig(cfg: MiTuneConfig): MiTuneConfig {
  return {
    version: 1,
    vastMeadowMigrated: cfg.vastMeadowMigrated ?? true,
    world: { ...cfg.world },
    camera: { ...cfg.camera },
    brain: { ...cfg.brain },
    memory: { ...cfg.memory },
    senses: { ...cfg.senses },
    bodyAudio: { ...cfg.bodyAudio },
    avatar: {
      ...cfg.avatar,
      pinnedShortcuts: [...cfg.avatar.pinnedShortcuts],
    },
  };
}

export function sanitizeMiTuneConfig(raw: unknown): MiTuneConfig {
  const base = cloneConfig(DEFAULT_MI_TUNE_CONFIG);
  if (!raw || typeof raw !== 'object') return base;
  const src = raw as Partial<Record<string, unknown>>;

  const w = (src.world && typeof src.world === 'object' ? src.world : {}) as Partial<WorldTuneSection>;
  const skyRaw = w.skyPreset;
  const skyPreset: SkyThemePreset =
    skyRaw === 'paper_daylight' || skyRaw === 'overcast' || skyRaw === 'night' || skyRaw === 'dream'
      ? skyRaw
      : base.world.skyPreset;
  const fenceRaw = w.fenceStyle;
  const fenceStyle: PerimeterFenceStyle =
    fenceRaw === 'partial_back' || fenceRaw === 'full_ring' || fenceRaw === 'open_horizon'
      ? fenceRaw
      : base.world.fenceStyle;
  const grassRaw = w.meadowGrassDensity;
  const meadowGrassDensity: MeadowGrassDensity =
    grassRaw === 'off' || grassRaw === 'cozy' || grassRaw === 'lush'
      ? grassRaw
      : base.world.meadowGrassDensity;
  base.world = {
    clearingRadius: clampNum(w.clearingRadius, base.world.clearingRadius, 6.0, 30.0),
    propSpread: clampNum(w.propSpread, base.world.propSpread, 0.7, 2.2),
    autoScaleUnlockedProps: asBool(w.autoScaleUnlockedProps, base.world.autoScaleUnlockedProps),
    fenceStyle,
    foliageDensity: clampInt(w.foliageDensity, base.world.foliageDensity, 0, 100),
    meadowGrassDensity,
    warmPaperVignette: asBool(w.warmPaperVignette, base.world.warmPaperVignette),
    skyPreset,
    ambientLightIntensity: clampNum(w.ambientLightIntensity, base.world.ambientLightIntensity, 0.2, 2.2),
    directionalLightIntensity: clampNum(w.directionalLightIntensity, base.world.directionalLightIntensity, 0.2, 2.4),
    fogDensity: clampNum(w.fogDensity, base.world.fogDensity, 0.0, 0.08),
    inkOutlineThickness: clampNum(w.inkOutlineThickness, base.world.inkOutlineThickness, 0.6, 1.6),
    inkOutlineDarkness: clampNum(w.inkOutlineDarkness, base.world.inkOutlineDarkness, 0.3, 1.4),
    butterflyCount: clampInt(w.butterflyCount, base.world.butterflyCount, 0, 12),
    butterflySpeed: clampNum(w.butterflySpeed, base.world.butterflySpeed, 0.3, 2.2),
    floatingDustEnabled: asBool(w.floatingDustEnabled, base.world.floatingDustEnabled),
    streetlampGlowIntensity: clampNum(w.streetlampGlowIntensity, base.world.streetlampGlowIntensity, 0.1, 2.5),
    carouselSpinSpeed: clampNum(w.carouselSpinSpeed, base.world.carouselSpinSpeed, 0.2, 2.5),
  };

  const c = (src.camera && typeof src.camera === 'object' ? src.camera : {}) as Partial<CameraTuneSection>;
  const modeRaw = c.defaultMode;
  const defaultMode: DefaultCameraModeOption =
    modeRaw === 'auto' || modeRaw === 'mi' || modeRaw === 'focus' || modeRaw === 'wide'
      ? modeRaw
      : base.camera.defaultMode;
  const minZoomDist = clampNum(c.minZoomDist, base.camera.minZoomDist, 1.2, 5.0);
  const maxZoomDist = Math.max(
    minZoomDist + 2.0,
    clampNum(c.maxZoomDist, base.camera.maxZoomDist, 8.0, 65.0),
  );
  base.camera = {
    defaultMode,
    baseFov: clampNum(c.baseFov, base.camera.baseFov, 32, 65),
    portraitFov: clampNum(c.portraitFov, base.camera.portraitFov, 26, 48),
    verticalOffset: clampNum(c.verticalOffset, base.camera.verticalOffset, -0.1, 0.4),
    springStiffness: clampNum(c.springStiffness, base.camera.springStiffness, 8, 48),
    springDamping: clampNum(c.springDamping, base.camera.springDamping, 0.55, 1.5),
    orbitSensitivity: clampNum(c.orbitSensitivity, base.camera.orbitSensitivity, 0.3, 2.2),
    pinchZoomSpeed: clampNum(c.pinchZoomSpeed, base.camera.pinchZoomSpeed, 0.3, 2.4),
    minZoomDist,
    maxZoomDist,
    focusReticleEnabled: asBool(c.focusReticleEnabled, base.camera.focusReticleEnabled),
    reticleOpacity: clampNum(c.reticleOpacity, base.camera.reticleOpacity, 0.1, 1.0),
    sightlineArcEnabled: asBool(c.sightlineArcEnabled, base.camera.sightlineArcEnabled),
    tapToFocusEnabled: asBool(c.tapToFocusEnabled, base.camera.tapToFocusEnabled),
    focusVignettePct: clampNum(c.focusVignettePct, base.camera.focusVignettePct, 0, 45),
    showCameraJoystick: asBool(c.showCameraJoystick, base.camera.showCameraJoystick),
    joystickMoveSpeed: clampNum(c.joystickMoveSpeed, base.camera.joystickMoveSpeed, 0.4, 2.5),
    twoFingerSwipePan: asBool(c.twoFingerSwipePan, base.camera.twoFingerSwipePan),
    twoFingerPanSensitivity: clampNum(
      c.twoFingerPanSensitivity,
      base.camera.twoFingerPanSensitivity,
      0.4,
      2.5,
    ),
    invertPanDirection: asBool(c.invertPanDirection, base.camera.invertPanDirection),
  };

  const b = (src.brain && typeof src.brain === 'object' ? src.brain : {}) as Partial<BrainTuneSection>;
  const idlePauseMinSec = clampNum(b.idlePauseMinSec, base.brain.idlePauseMinSec, 2, 24);
  const idlePauseMaxSec = Math.max(
    idlePauseMinSec + 1,
    clampNum(b.idlePauseMaxSec, base.brain.idlePauseMaxSec, 3, 30),
  );
  base.brain = {
    surpriseThresholdPct: clampInt(b.surpriseThresholdPct, base.brain.surpriseThresholdPct, 15, 85),
    familiarityRate: clampNum(b.familiarityRate, base.brain.familiarityRate, 0.1, 0.7),
    errorDecaySpeed: clampNum(b.errorDecaySpeed, base.brain.errorDecaySpeed, 0.3, 2.5),
    curiosityGain: clampNum(b.curiosityGain, base.brain.curiosityGain, 0.2, 2.2),
    wanderFrequency: clampNum(b.wanderFrequency, base.brain.wanderFrequency, 0.2, 2.5),
    idlePauseMinSec,
    idlePauseMaxSec,
    moodDriftSpeed: clampNum(b.moodDriftSpeed, base.brain.moodDriftSpeed, 0.2, 2.5),
    moodBaselineLock: asBool(b.moodBaselineLock, base.brain.moodBaselineLock),
    unpromptedWhispersEnabled: asBool(b.unpromptedWhispersEnabled, base.brain.unpromptedWhispersEnabled),
    whisperCooldownSec: clampInt(b.whisperCooldownSec, base.brain.whisperCooldownSec, 15, 240),
    responseMaxWordsBias: clampInt(b.responseMaxWordsBias, base.brain.responseMaxWordsBias, 6, 60),
    llmTemperature: clampNum(b.llmTemperature, base.brain.llmTemperature, 0.1, 1.4),
    llmTopP: clampNum(b.llmTopP, base.brain.llmTopP, 0.4, 1.0),
    llmMaxTokens: clampInt(b.llmMaxTokens, base.brain.llmMaxTokens, 48, 512),
    builtInPlasticityEnabled: asBool(b.builtInPlasticityEnabled, base.brain.builtInPlasticityEnabled),
    builtInLearningRate: clampNum(b.builtInLearningRate, base.brain.builtInLearningRate, 0.0, 1.0),
    builtInGruMomentum: clampNum(b.builtInGruMomentum, base.brain.builtInGruMomentum, 0.2, 0.95),
    builtInHopfieldBeta: clampNum(b.builtInHopfieldBeta, base.brain.builtInHopfieldBeta, 2.0, 16.0),
    builtInCortexInfluence: clampNum(b.builtInCortexInfluence, base.brain.builtInCortexInfluence, 0.0, 1.0),
    emotionalPersistenceSec: clampInt(
      b.emotionalPersistenceSec,
      base.brain.emotionalPersistenceSec,
      15,
      180,
    ),
    emotionTransitionSmoothing: clampNum(
      b.emotionTransitionSmoothing,
      base.brain.emotionTransitionSmoothing,
      0.0,
      1.0,
    ),
    minDwellHysteresisSec: clampNum(
      b.minDwellHysteresisSec,
      base.brain.minDwellHysteresisSec,
      1.0,
      5.0,
    ),
    freeWillActivitiesEnabled: asBool(
      b.freeWillActivitiesEnabled,
      base.brain.freeWillActivitiesEnabled,
    ),
    soloActivityPace: clampNum(b.soloActivityPace, base.brain.soloActivityPace, 0.4, 2.0),
    autonomousDrawingEnabled: asBool(
      b.autonomousDrawingEnabled,
      base.brain.autonomousDrawingEnabled,
    ),
    autoDrawFrequency: clampNum(b.autoDrawFrequency, base.brain.autoDrawFrequency, 0.2, 2.0),
    allowMiClearOldSketches: asBool(
      b.allowMiClearOldSketches,
      base.brain.allowMiClearOldSketches,
    ),
    miInitiativeLevel:
      b.miInitiativeLevel === 'quiet' ||
      b.miInitiativeLevel === 'balanced' ||
      b.miInitiativeLevel === 'affectionate'
        ? b.miInitiativeLevel
        : base.brain.miInitiativeLevel,
    llmAutonomousDecisions: asBool(
      b.llmAutonomousDecisions,
      base.brain.llmAutonomousDecisions,
    ),
  };

  const m = (src.memory && typeof src.memory === 'object' ? src.memory : {}) as Partial<MemoryTuneSection>;
  base.memory = {
    topKRecall: clampInt(m.topKRecall, base.memory.topKRecall, 1, 10),
    dedupSimilarityThreshold: clampNum(m.dedupSimilarityThreshold, base.memory.dedupSimilarityThreshold, 0.65, 0.98),
    recencyVsSemantic: clampNum(m.recencyVsSemantic, base.memory.recencyVsSemantic, 0.0, 1.0),
    autoSaveEpisodic: asBool(m.autoSaveEpisodic, base.memory.autoSaveEpisodic),
    visualMatchThreshold: clampNum(m.visualMatchThreshold, base.memory.visualMatchThreshold, 0.3, 0.9),
  };

  const s = (src.senses && typeof src.senses === 'object' ? src.senses : {}) as Partial<SensesTuneSection>;
  const activeScanIntervalMs = clampInt(s.activeScanIntervalMs, base.senses.activeScanIntervalMs, 350, 3000);
  const idleScanIntervalMs = Math.max(
    activeScanIntervalMs,
    clampInt(s.idleScanIntervalMs, base.senses.idleScanIntervalMs, 1000, 6000),
  );
  base.senses = {
    activeScanIntervalMs,
    idleScanIntervalMs,
    dutyCycleMultiplier: clampNum(s.dutyCycleMultiplier, base.senses.dutyCycleMultiplier, 2.0, 5.0),
    staticSkipSensitivityPct: clampNum(s.staticSkipSensitivityPct, base.senses.staticSkipSensitivityPct, 0.0, 5.0),
    captureJpegQuality: clampNum(s.captureJpegQuality, base.senses.captureJpegQuality, 0.45, 0.92),
    gazeLockHysteresisSec: clampNum(s.gazeLockHysteresisSec, base.senses.gazeLockHysteresisSec, 0.5, 6.0),
    lookAtUserWhileChatting: asBool(s.lookAtUserWhileChatting, base.senses.lookAtUserWhileChatting),
    pauseLiveEyesDuringReply: asBool(s.pauseLiveEyesDuringReply, base.senses.pauseLiveEyesDuringReply),
    liveEyesEnabled: asBool(s.liveEyesEnabled, base.senses.liveEyesEnabled),
  };

  const ba = (src.bodyAudio && typeof src.bodyAudio === 'object'
    ? src.bodyAudio
    : {}) as Partial<BodyAudioTuneSection>;
  base.bodyAudio = {
    walkSpeedScale: clampNum(ba.walkSpeedScale, base.bodyAudio.walkSpeedScale, 0.4, 2.0),
    stepBounceScale: clampNum(ba.stepBounceScale, base.bodyAudio.stepBounceScale, 0.0, 1.5),
    maxCloakTiltDeg: clampNum(ba.maxCloakTiltDeg, base.bodyAudio.maxCloakTiltDeg, 4.0, 12.0),
    headTurnSpeed: clampNum(ba.headTurnSpeed, base.bodyAudio.headTurnSpeed, 3.5, 20.0),
    bodyFollowThroughDeg: clampInt(ba.bodyFollowThroughDeg, base.bodyAudio.bodyFollowThroughDeg, 10, 55),
    blinkIntervalSec: clampNum(ba.blinkIntervalSec, base.bodyAudio.blinkIntervalSec, 1.5, 8.0),
    emoteTtlSec: clampNum(ba.emoteTtlSec, base.bodyAudio.emoteTtlSec, 0.8, 4.5),
    typewriterMsPerChar: clampInt(ba.typewriterMsPerChar, base.bodyAudio.typewriterMsPerChar, 15, 80),
    speechAutoFadeSec: clampNum(ba.speechAutoFadeSec, base.bodyAudio.speechAutoFadeSec, 2.0, 12.0),
    masterVolume: clampNum(ba.masterVolume, base.bodyAudio.masterVolume, 0.0, 1.0),
    muted: asBool(ba.muted, base.bodyAudio.muted),
    voiceBlipsVolume: clampNum(ba.voiceBlipsVolume, base.bodyAudio.voiceBlipsVolume, 0.0, 1.0),
    baseVoicePitchHz: clampInt(ba.baseVoicePitchHz, base.bodyAudio.baseVoicePitchHz, 340, 820),
    pitchVarianceHz: clampInt(ba.pitchVarianceHz, base.bodyAudio.pitchVarianceHz, 0, 80),
    lowPassWarmthHz: clampInt(ba.lowPassWarmthHz, base.bodyAudio.lowPassWarmthHz, 450, 2200),
    footstepVolume: clampNum(ba.footstepVolume, base.bodyAudio.footstepVolume, 0.0, 1.0),
    carouselMusicVolume: clampNum(ba.carouselMusicVolume, base.bodyAudio.carouselMusicVolume, 0.0, 1.0),
    ambientDroneVolume: clampNum(ba.ambientDroneVolume, base.bodyAudio.ambientDroneVolume, 0.0, 1.0),
    expressionIntensity: clampNum(ba.expressionIntensity, base.bodyAudio.expressionIntensity, 0.4, 1.5),
    asymmetricBrowsEyes: asBool(ba.asymmetricBrowsEyes, base.bodyAudio.asymmetricBrowsEyes),
    idleMicroHabitsFreq:
      ba.idleMicroHabitsFreq === 'off' ||
      ba.idleMicroHabitsFreq === 'subtle' ||
      ba.idleMicroHabitsFreq === 'lively'
        ? ba.idleMicroHabitsFreq
        : base.bodyAudio.idleMicroHabitsFreq,
    speechLipSyncEnabled: asBool(ba.speechLipSyncEnabled, base.bodyAudio.speechLipSyncEnabled),
    sketchbookFaceFxEnabled: asBool(
      ba.sketchbookFaceFxEnabled,
      base.bodyAudio.sketchbookFaceFxEnabled,
    ),
  };

  const av = (src.avatar && typeof src.avatar === 'object'
    ? src.avatar
    : {}) as Partial<AvatarTuneSection>;
  const hsRaw = av.hairStyle;
  const hairStyle: AvatarHairStyle =
    hsRaw === 'short_cropped' ||
    hsRaw === 'messy_bob' ||
    hsRaw === 'long_wavy' ||
    hsRaw === 'ponytail'
      ? hsRaw
      : base.avatar.hairStyle;
  const rawPinned = Array.isArray(av.pinnedShortcuts)
    ? sanitizeAvatarShortcutList(av.pinnedShortcuts)
    : [...base.avatar.pinnedShortcuts];
  const hadExplicitLegacyPins = Array.isArray(av.pinnedShortcuts);
  const hugMigration = migratePinnedShortcutsWithHug(
    rawPinned,
    hadExplicitLegacyPins ? av.hugShortcutMigrated === true : true,
  );
  base.avatar = {
    avatarEnabled: asBool(av.avatarEnabled, base.avatar.avatarEnabled),
    coatColor: asHexColor(av.coatColor, base.avatar.coatColor),
    hairStyle,
    hairColor: asHexColor(av.hairColor, base.avatar.hairColor),
    scarfEnabled: asBool(av.scarfEnabled, base.avatar.scarfEnabled),
    scarfColor: asHexColor(av.scarfColor, base.avatar.scarfColor),
    avatarScale: clampNum(av.avatarScale, base.avatar.avatarScale, 0.95, 1.25),
    firstPersonEnabled: asBool(av.firstPersonEnabled, base.avatar.firstPersonEnabled),
    firstPersonLookSensitivity: clampNum(
      av.firstPersonLookSensitivity,
      base.avatar.firstPersonLookSensitivity,
      0.4,
      2.2,
    ),
    firstPersonHeadBob: asBool(av.firstPersonHeadBob, base.avatar.firstPersonHeadBob),
    pinnedShortcuts: hugMigration.list,
    hugShortcutMigrated: hugMigration.migrated,
    shortcutLayout: sanitizeShortcutLayout(av.shortcutLayout),
    shortcutAnchor: sanitizeShortcutAnchor(av.shortcutAnchor),
    shortcutStyle: sanitizeShortcutStyle(av.shortcutStyle),
    shortcutScale: clampShortcutScale(av.shortcutScale),
    shortcutOpacity: clampShortcutOpacity(av.shortcutOpacity),
    shortcutOffsetX: clampShortcutOffset(av.shortcutOffsetX),
    shortcutOffsetY: clampShortcutOffset(av.shortcutOffsetY),
    showInteractionBarWhenAvatarOff: asBool(
      av.showInteractionBarWhenAvatarOff,
      base.avatar.showInteractionBarWhenAvatarOff,
    ),
  };

  return base;
}

/**
 * One-time migration for legacy saved configs created before the 30.0m Vast Meadow default.
 * - Migrates legacy defaults (`clearingRadius <= 13.5`) up to `30.0m`, `propSpread: 1.65`, `maxZoomDist >= 63.0`.
 * - Preserves custom user-chosen radii (e.g. `18m`, `22m`) untouched.
 * - Marks `vastMeadowMigrated: true` so subsequent shrinks (e.g. user picking Cozy 7m) are respected forever.
 */
export function migrateLegacyVastMeadowConfig(raw: unknown): {
  config: MiTuneConfig;
  migrated: boolean;
} {
  const clean = sanitizeMiTuneConfig(raw);
  if (!raw || typeof raw !== 'object') {
    return { config: clean, migrated: false };
  }
  const src = raw as Partial<Record<string, unknown>>;
  if (src.vastMeadowMigrated === true) {
    clean.vastMeadowMigrated = true;
    return { config: clean, migrated: false };
  }
  const rawWorld =
    src.world && typeof src.world === 'object'
      ? (src.world as Partial<WorldTuneSection>)
      : null;
  const legacyRadius =
    rawWorld && typeof rawWorld.clearingRadius === 'number' && Number.isFinite(rawWorld.clearingRadius)
      ? rawWorld.clearingRadius
      : null;

  clean.vastMeadowMigrated = true;
  if (legacyRadius !== null && legacyRadius <= 13.5) {
    clean.world.clearingRadius = 30.0;
    clean.world.propSpread = 1.65;
    clean.camera.maxZoomDist = Math.max(clean.camera.maxZoomDist, 63.0);
    return { config: clean, migrated: true };
  }
  return { config: clean, migrated: false };
}

function loadInitialConfig(): MiTuneConfig {
  if (typeof window === 'undefined' || !window.localStorage) {
    return cloneConfig(DEFAULT_MI_TUNE_CONFIG);
  }
  try {
    const raw = window.localStorage.getItem(MI_TUNE_STORAGE_KEY);
    if (!raw) return cloneConfig(DEFAULT_MI_TUNE_CONFIG);
    const parsed = JSON.parse(raw);
    const { config, migrated } = migrateLegacyVastMeadowConfig(parsed);
    let pitchMigrated = false;
    if (parsed && typeof parsed === 'object' && parsed.voicePitchUpgradedV2 !== true) {
      if (config.bodyAudio.baseVoicePitchHz === 470) {
        config.bodyAudio.baseVoicePitchHz = 610;
      }
      if (config.bodyAudio.lowPassWarmthHz === 980) {
        config.bodyAudio.lowPassWarmthHz = 1320;
      }
      if (config.bodyAudio.pitchVarianceHz === 28) {
        config.bodyAudio.pitchVarianceHz = 42;
      }
      config.voicePitchUpgradedV2 = true;
      pitchMigrated = true;
    }
    if (migrated || pitchMigrated || (parsed && typeof parsed === 'object' && parsed.vastMeadowMigrated !== true)) {
      try {
        window.localStorage.setItem(MI_TUNE_STORAGE_KEY, JSON.stringify(config));
      } catch {
        /* ignore quota / privacy errors */
      }
    }
    return config;
  } catch {
    return cloneConfig(DEFAULT_MI_TUNE_CONFIG);
  }
}

/**
 * Shared mutable 60 FPS tuning ref read directly inside `useFrame` and brain loops
 * with ZERO per-frame allocations and ZERO React `setState`.
 */
export const miConfigRef: { current: MiTuneConfig } = {
  current: loadInitialConfig(),
};

function syncMutableRefInPlace(next: MiTuneConfig): void {
  Object.assign(miConfigRef.current.world, next.world);
  Object.assign(miConfigRef.current.camera, next.camera);
  Object.assign(miConfigRef.current.brain, next.brain);
  Object.assign(miConfigRef.current.memory, next.memory);
  Object.assign(miConfigRef.current.senses, next.senses);
  Object.assign(miConfigRef.current.bodyAudio, next.bodyAudio);
  Object.assign(miConfigRef.current.avatar, next.avatar, {
    pinnedShortcuts: [...next.avatar.pinnedShortcuts],
  });
}

class MiTuneConfigStore {
  private state: MiTuneConfig = cloneConfig(miConfigRef.current);
  private listeners = new Set<() => void>();
  private saveTimer: ReturnType<typeof setTimeout> | null = null;

  public subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  public getSnapshot(): MiTuneConfig {
    return this.state;
  }

  private commit(next: MiTuneConfig): void {
    const clean = sanitizeMiTuneConfig(next);
    this.state = clean;
    syncMutableRefInPlace(clean);
    this.schedulePersist();
    this.listeners.forEach((fn) => fn());
  }

  private schedulePersist(): void {
    if (typeof window === 'undefined' || !window.localStorage) return;
    if (this.saveTimer) clearTimeout(this.saveTimer);
    this.saveTimer = setTimeout(() => {
      this.saveTimer = null;
      try {
        window.localStorage.setItem(MI_TUNE_STORAGE_KEY, JSON.stringify(this.state));
      } catch {
        /* ignore quota / privacy errors */
      }
    }, 260);
  }

  public updateCategory<K extends MiTuneCategoryKey>(
    category: K,
    patch: Partial<MiTuneConfig[K]>,
  ): void {
    const next = cloneConfig(this.state);
    next[category] = { ...next[category], ...patch };
    this.commit(next);
  }

  public updateParam<K extends MiTuneCategoryKey, P extends keyof MiTuneConfig[K]>(
    category: K,
    param: P,
    value: MiTuneConfig[K][P],
  ): void {
    const next = cloneConfig(this.state);
    next[category] = { ...next[category], [param]: value };
    this.commit(next);
  }

  public resetCategory<K extends MiTuneCategoryKey>(category: K): void {
    const next = cloneConfig(this.state);
    next[category] = { ...DEFAULT_MI_TUNE_CONFIG[category] };
    this.commit(next);
  }

  public resetAll(): void {
    this.commit(cloneConfig(DEFAULT_MI_TUNE_CONFIG));
  }

  public exportJson(): string {
    return JSON.stringify(this.state, null, 2);
  }

  public importJson(rawText: string): { ok: true } | { ok: false; error: string } {
    try {
      const parsed = JSON.parse(rawText);
      if (!parsed || typeof parsed !== 'object') {
        return { ok: false, error: 'Settings file must be a JSON object.' };
      }
      const hasKnownSection =
        'world' in parsed ||
        'camera' in parsed ||
        'brain' in parsed ||
        'memory' in parsed ||
        'senses' in parsed ||
        'bodyAudio' in parsed ||
        'avatar' in parsed;
      if (!hasKnownSection) {
        return { ok: false, error: 'JSON does not match Mi Deep Control settings.' };
      }
      this.commit(sanitizeMiTuneConfig(parsed));
      return { ok: true };
    } catch {
      return { ok: false, error: 'Invalid JSON syntax in settings file.' };
    }
  }
}

export const miTuneStore = new MiTuneConfigStore();

export function useMiTuneConfig(): MiTuneConfig {
  return useSyncExternalStore(
    (cb) => miTuneStore.subscribe(cb),
    () => miTuneStore.getSnapshot(),
    () => miTuneStore.getSnapshot(),
  );
}
