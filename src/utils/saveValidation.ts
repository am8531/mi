import type {
  CircadianClockMode,
  CloakStyleOption,
  CompanionMood,
  CompanionSettings,
  DialogueStyleOption,
  GardenWeather,
  HairColorId,
  HatStyleOption,
  MischiefLevel,
  OutfitThemeId,
  PersistedWorldData,
  PropKind,
  RoutingTier,
  StringLightsMode,
  ThinkingLevelOption,
  TimeOfDay,
  VoicePitchOption,
  WalkSpeedOption,
  WorldProp,
} from '../types.ts';
import { deduplicateMemoryList } from '../brain/miMemoryUtils.ts';
import { sanitizeStandeeSvg } from './svgSanitizer.ts';

export const ALLOWED_MODELS = [
  'gemini-4-hydrogen',
  'gemini-3.1-flash-lite',
  'gemini-2.5-flash',
  'gemini-2.5-pro',
  'gemini-4-neon',
] as const;

export interface AiStudioModelOption {
  id: (typeof ALLOWED_MODELS)[number];
  label: string;
  tag: string;
  supportsThinkingLevel: boolean;
}

export const AI_STUDIO_MODEL_OPTIONS: readonly AiStudioModelOption[] = [
  {
    id: 'gemini-4-hydrogen',
    label: 'Gemini 4 Flash (Hydrogen)',
    tag: 'Fast Multimodal (Default)',
    supportsThinkingLevel: true,
  },
  {
    id: 'gemini-3.1-flash-lite',
    label: 'Gemini 3.1 Flash Lite',
    tag: 'Ultra-Low Latency',
    supportsThinkingLevel: true,
  },
  {
    id: 'gemini-2.5-flash',
    label: 'Gemini 2.5 Flash',
    tag: 'Balanced Classic',
    supportsThinkingLevel: false,
  },
  {
    id: 'gemini-2.5-pro',
    label: 'Gemini 2.5 Pro',
    tag: 'Deep Reasoning & Art',
    supportsThinkingLevel: false,
  },
  {
    id: 'gemini-4-neon',
    label: 'Gemini 4 Pro (Neon)',
    tag: 'Flagship (Paid Key)',
    supportsThinkingLevel: true,
  },
] as const;

export const VALID_MOODS: ReadonlySet<CompanionMood> = new Set([
  'neutral',
  'curious',
  'happy',
  'smug',
  'annoyed',
  'confused',
  'sad',
  'surprised',
  'sleepy',
  'focused',
]);

const VALID_PROP_KINDS: ReadonlySet<PropKind> = new Set([
  'music_box',
  'dice',
  'ball',
  'paper_plane',
  'teacup',
  'sticky_note',
  'pinwheel',
  'bell',
  'telescope',
  'bubble_wand',
  'ukulele',
  'camera',
  'standee',
]);

const VALID_THINKING_LEVELS: ReadonlySet<ThinkingLevelOption> = new Set([
  'auto',
  'low',
  'medium',
  'high',
]);

const VALID_MISCHIEF_LEVELS: ReadonlySet<MischiefLevel> = new Set([
  'polite',
  'playful',
  'chaotic',
]);

const VALID_DIALOGUE_STYLES: ReadonlySet<DialogueStyleOption> = new Set([
  'terse',
  'normal',
  'expressive',
]);

const VALID_CLOCK_MODES: ReadonlySet<CircadianClockMode> = new Set([
  'realtime',
  'accelerated',
  'manual',
]);

const VALID_TIMES_OF_DAY: ReadonlySet<TimeOfDay> = new Set([
  'morning',
  'golden',
  'twilight',
]);

const VALID_HAIR_COLORS: ReadonlySet<HairColorId> = new Set([
  'walnut',
  'espresso',
  'auburn',
  'honey',
  'midnight',
]);

const VALID_OUTFIT_THEMES: ReadonlySet<OutfitThemeId> = new Set([
  'sage',
  'terracotta',
  'cobalt',
  'plum',
]);

const VALID_HAT_STYLES: ReadonlySet<HatStyleOption> = new Set([
  'sunhat',
  'beret',
]);

const VALID_CLOAK_STYLES: ReadonlySet<CloakStyleOption> = new Set([
  'closed',
  'split',
]);

const VALID_WEATHERS: ReadonlySet<GardenWeather> = new Set([
  'breeze',
  'petals',
  'drizzle',
]);

const VALID_STRING_LIGHTS: ReadonlySet<StringLightsMode> = new Set([
  'auto',
  'on',
  'off',
]);

const VALID_WALK_SPEEDS: ReadonlySet<WalkSpeedOption> = new Set([
  'relaxed',
  'normal',
  'lively',
]);

const VALID_VOICE_PITCHES: ReadonlySet<VoicePitchOption> = new Set([
  'low',
  'warm',
  'bright',
]);

const DEPRECATED_GEMINI_RE =
  /^(gemini-1\.0|gemini-1\.5|gemini-2\.0|gemini-pro$|gemini-pro-vision)/i;

export function sanitizeAiStudioModelSlug(raw: unknown): string {
  if (typeof raw !== 'string') return '';
  const trimmed = raw.trim().slice(0, 64);
  if (!trimmed) return '';
  if (!/^[a-z0-9][a-z0-9._-]{2,63}$/i.test(trimmed)) return '';
  if (DEPRECATED_GEMINI_RE.test(trimmed)) return '';
  return trimmed;
}

export function createDefaultSettings(): CompanionSettings {
  return {
    model: 'gemini-4-hydrogen',
    customAiStudioModel: '',
    thinkingLevel: 'auto',

    visionEnabled: true,
    visionCoordGrid: true,
    visionResolution: 512,
    historyWindow: 16,

    mischiefLevel: 'playful',
    dialogueStyle: 'terse',
    customPersonaNote: '',
    neuralAutonomyEnabled: true,
    localFastActions: true,
    offlineFirstRouting: true,
    earsEscalationThreshold: 0.56,

    wearHat: false,
    hatStyle: 'sunhat',
    cloakStyle: 'closed',
    halftoneEnabled: true,
    showEmoteGlyphs: true,
    wearScarf: true,
    wearHairpin: true,
    hairColor: 'midnight',
    outfitTheme: 'plum',
    cursorTracking: true,
    walkSpeed: 'relaxed',
    voicePitch: 'low',
    voiceBlipsEnabled: true,

    clockMode: 'accelerated',
    manualHour: 13.5,
    sunHeight: null,
    timeOfDay: 'golden',
    weather: 'breeze',
    stringLights: 'auto',
    gazeboEnabled: false,
    showAiStateCard: true,
    ambientLife: true,
    exposure: 1.0,
    cameraFov: 38,
    shadowsEnabled: true,
    muted: false,
    ambientMusic: true,
    masterVolume: 0.82,
    paperGrainEnabled: true,
    autoCameraFollow: false,
    speechDurationSec: 4.5,
  };
}

export function createDefaultPersistedData(): PersistedWorldData {
  const now = Date.now();
  return {
    version: 1,
    mood: 'curious',
    props: [
      {
        id: 'ball_welcome',
        kind: 'ball',
        name: 'gray ball',
        position: [2.45, 0, -1.65],
        rotationY: 0.2,
        colorBloom: 0,
        active: false,
        createdAt: now,
      },
    ],
    memories: [
      {
        id: 'mem_init_1',
        text: 'she lives on a white sketchbook disc with a mini carousel, easel, gazebo bench, mailbox, standing mirror, and grey ball.',
        kind: 'fact',
        createdAt: now,
      },
    ],
    diary: [
      {
        id: 'diary_init_1',
        text: 'one carousel. one easel. one mirror. one mailbox. ...and you.',
        mood: 'curious',
        createdAt: now,
      },
    ],
    sketches: [],
    floorDataUrl: null,
    easelDataUrl: null,
    transcript: [],
    settings: createDefaultSettings(),
  };
}

function isSafeDataUrl(val: unknown): val is string {
  if (typeof val !== 'string') return false;
  return (
    val.startsWith('data:image/png;base64,') ||
    val.startsWith('data:image/jpeg;base64,') ||
    val.startsWith('data:image/webp;base64,')
  );
}

function normalizeRoutingTier(raw: unknown): RoutingTier | undefined {
  if (raw === 'mi_brain' || raw === 'cloud_llm') return raw;
  if (raw === 'offline') return 'mi_brain';
  if (raw === 'big_llm') return 'cloud_llm';
  return undefined;
}

export function validatePersistedWorldData(
  raw: unknown,
): { ok: true; data: PersistedWorldData } | { ok: false; error: string } {
  if (!raw || typeof raw !== 'object') {
    return { ok: false, error: 'Save file must be a JSON object.' };
  }

  const obj = raw as Record<string, unknown>;
  const defaults = createDefaultPersistedData();

  const mood: CompanionMood =
    typeof obj.mood === 'string' && VALID_MOODS.has(obj.mood as CompanionMood)
      ? (obj.mood as CompanionMood)
      : defaults.mood;

  const props: WorldProp[] = [];
  if (Array.isArray(obj.props)) {
    for (const item of obj.props.slice(0, 24)) {
      if (!item || typeof item !== 'object') continue;
      const p = item as Record<string, unknown>;
      if (typeof p.kind !== 'string' || !VALID_PROP_KINDS.has(p.kind as PropKind)) {
        continue;
      }
      // Single permanent wooden carousel lives at LANDMARKS.carousel; drop legacy duplicate music_box props
      if (p.kind === 'music_box') {
        continue;
      }
      const pos =
        Array.isArray(p.position) && p.position.length === 3
          ? ([
              Number(p.position[0]) || 0,
              Math.max(0, Math.min(4, Number(p.position[1]) || 0)),
              Number(p.position[2]) || 0,
            ] as [number, number, number])
          : ([2, 0, 1] as [number, number, number]);

      const kind = p.kind as PropKind;
      props.push({
        id:
          typeof p.id === 'string' && p.id.length > 0 && p.id.length <= 64
            ? p.id
            : `prop_${props.length + 1}`,
        kind,
        name:
          typeof p.name === 'string' && p.name.trim().length > 0
            ? p.name.trim().slice(0, 48)
            : kind.replace('_', ' '),
        position: pos,
        rotationY: Number.isFinite(Number(p.rotationY)) ? Number(p.rotationY) : 0,
        colorBloom: Math.max(0, Math.min(1, Number(p.colorBloom) || 0)),
        active: Boolean(p.active),
        diceValue:
          typeof p.diceValue === 'number' && p.diceValue >= 1 && p.diceValue <= 6
            ? Math.round(p.diceValue)
            : undefined,
        noteText:
          typeof p.noteText === 'string' ? p.noteText.slice(0, 80) : undefined,
        svg:
          kind === 'standee' && typeof p.svg === 'string'
            ? sanitizeStandeeSvg(
                p.svg,
                typeof p.accentColor === 'string' ? p.accentColor : undefined,
              )
            : undefined,
        accentColor:
          typeof p.accentColor === 'string'
            ? p.accentColor.slice(0, 24)
            : undefined,
        createdAt: Number(p.createdAt) || Date.now(),
      });
    }
  }

  const rawMemories = Array.isArray(obj.memories)
    ? obj.memories
        .slice(0, 60)
        .filter(
          (m): m is Record<string, unknown> =>
            Boolean(m) &&
            typeof m === 'object' &&
            typeof (m as Record<string, unknown>).text === 'string',
        )
        .map((m, i) => ({
          id: typeof m.id === 'string' ? m.id.slice(0, 64) : `mem_${i}`,
          text: String(m.text).trim().slice(0, 220),
          kind: (m.kind === 'rule' ? 'rule' : 'fact') as 'fact' | 'rule',
          createdAt: Number(m.createdAt) || Date.now(),
          strength:
            typeof m.strength === 'number' && Number.isFinite(m.strength) && m.strength >= 1
              ? Math.min(99, Math.round(m.strength))
              : 1,
        }))
        .filter((m) => m.text.length > 0)
    : defaults.memories;
  const memories = deduplicateMemoryList(rawMemories, undefined, 48);

  const diary = Array.isArray(obj.diary)
    ? obj.diary
        .slice(0, 40)
        .filter(
          (d): d is Record<string, unknown> =>
            Boolean(d) &&
            typeof d === 'object' &&
            typeof (d as Record<string, unknown>).text === 'string',
        )
        .map((d, i) => ({
          id: typeof d.id === 'string' ? d.id.slice(0, 64) : `diary_${i}`,
          text: String(d.text).trim().slice(0, 220),
          mood:
            typeof d.mood === 'string' && VALID_MOODS.has(d.mood as CompanionMood)
              ? (d.mood as CompanionMood)
              : 'neutral',
          createdAt: Number(d.createdAt) || Date.now(),
        }))
        .filter((d) => d.text.length > 0)
    : defaults.diary;

  const sketches = Array.isArray(obj.sketches)
    ? obj.sketches
        .slice(0, 24)
        .filter(
          (s): s is Record<string, unknown> =>
            Boolean(s) &&
            typeof s === 'object' &&
            isSafeDataUrl((s as Record<string, unknown>).dataUrl),
        )
        .map((s, i) => ({
          id: typeof s.id === 'string' ? s.id.slice(0, 64) : `sketch_${i}`,
          title:
            typeof s.title === 'string' && s.title.trim()
              ? s.title.trim().slice(0, 48)
              : `sketch ${i + 1}`,
          target: (s.target === 'floor' ? 'floor' : 'easel') as 'floor' | 'easel',
          dataUrl: String(s.dataUrl),
          ...(isSafeDataUrl(s.thumbnailDataUrl)
            ? { thumbnailDataUrl: String(s.thumbnailDataUrl) }
            : {}),
          createdAt: Number(s.createdAt) || Date.now(),
        }))
    : [];

  const transcript = Array.isArray(obj.transcript)
    ? obj.transcript
        .slice(-30)
        .filter(
          (t): t is Record<string, unknown> =>
            Boolean(t) &&
            typeof t === 'object' &&
            typeof (t as Record<string, unknown>).text === 'string',
        )
        .map((t, i) => ({
          id: typeof t.id === 'string' ? t.id.slice(0, 64) : `msg_${i}`,
          role: (
            t.role === 'user' || t.role === 'companion' || t.role === 'event'
              ? t.role
              : 'companion'
          ) as 'user' | 'companion' | 'event',
          text: String(t.text).slice(0, 400),
          mood:
            typeof t.mood === 'string' && VALID_MOODS.has(t.mood as CompanionMood)
              ? (t.mood as CompanionMood)
              : undefined,
          tier: normalizeRoutingTier(t.tier),
          sourceLabel:
            typeof t.sourceLabel === 'string' && t.sourceLabel.trim()
              ? t.sourceLabel.trim().slice(0, 48)
              : undefined,
          latencyMs:
            typeof t.latencyMs === 'number' && Number.isFinite(t.latencyMs)
              ? Math.max(0, Math.round(t.latencyMs))
              : undefined,
          actionSummary:
            typeof t.actionSummary === 'string' && t.actionSummary.trim()
              ? t.actionSummary.trim().slice(0, 160)
              : undefined,
          timestamp: Number(t.timestamp) || Date.now(),
        }))
    : [];

  const rawSettings =
    obj.settings && typeof obj.settings === 'object'
      ? (obj.settings as Record<string, unknown>)
      : {};
  const ds = defaults.settings;

  const model =
    typeof rawSettings.model === 'string' &&
    (ALLOWED_MODELS as readonly string[]).includes(rawSettings.model)
      ? rawSettings.model
      : ds.model;

  const customAiStudioModel = sanitizeAiStudioModelSlug(
    rawSettings.customAiStudioModel,
  );

  const thinkingLevel: ThinkingLevelOption =
    typeof rawSettings.thinkingLevel === 'string' &&
    VALID_THINKING_LEVELS.has(rawSettings.thinkingLevel as ThinkingLevelOption)
      ? (rawSettings.thinkingLevel as ThinkingLevelOption)
      : ds.thinkingLevel;

  const visionResolution: 384 | 512 | 768 =
    rawSettings.visionResolution === 384 || rawSettings.visionResolution === 768
      ? rawSettings.visionResolution
      : 512;

  const historyWindow =
    typeof rawSettings.historyWindow === 'number' &&
    Number.isFinite(rawSettings.historyWindow)
      ? Math.max(6, Math.min(24, Math.round(rawSettings.historyWindow)))
      : ds.historyWindow;

  const mischiefLevel: MischiefLevel =
    typeof rawSettings.mischiefLevel === 'string' &&
    VALID_MISCHIEF_LEVELS.has(rawSettings.mischiefLevel as MischiefLevel)
      ? (rawSettings.mischiefLevel as MischiefLevel)
      : ds.mischiefLevel;

  const dialogueStyle: DialogueStyleOption =
    typeof rawSettings.dialogueStyle === 'string' &&
    VALID_DIALOGUE_STYLES.has(rawSettings.dialogueStyle as DialogueStyleOption)
      ? (rawSettings.dialogueStyle as DialogueStyleOption)
      : ds.dialogueStyle;

  const customPersonaNote =
    typeof rawSettings.customPersonaNote === 'string'
      ? rawSettings.customPersonaNote.trim().slice(0, 260)
      : ds.customPersonaNote;

  const clockMode: CircadianClockMode =
    typeof rawSettings.clockMode === 'string' &&
    VALID_CLOCK_MODES.has(rawSettings.clockMode as CircadianClockMode)
      ? (rawSettings.clockMode as CircadianClockMode)
      : ds.clockMode;

  const manualHour =
    typeof rawSettings.manualHour === 'number' &&
    Number.isFinite(rawSettings.manualHour)
      ? Math.max(0, Math.min(24, Number(rawSettings.manualHour.toFixed(2))))
      : ds.manualHour;

  const sunHeight =
    typeof rawSettings.sunHeight === 'number' &&
    Number.isFinite(rawSettings.sunHeight)
      ? Math.max(0, Math.min(1, Number(rawSettings.sunHeight.toFixed(3))))
      : null;

  const timeOfDay: TimeOfDay =
    typeof rawSettings.timeOfDay === 'string' &&
    VALID_TIMES_OF_DAY.has(rawSettings.timeOfDay as TimeOfDay)
      ? (rawSettings.timeOfDay as TimeOfDay)
      : ds.timeOfDay;

  const hairColor: HairColorId =
    typeof rawSettings.hairColor === 'string' &&
    VALID_HAIR_COLORS.has(rawSettings.hairColor as HairColorId)
      ? (rawSettings.hairColor as HairColorId)
      : ds.hairColor;

  const outfitTheme: OutfitThemeId =
    typeof rawSettings.outfitTheme === 'string' &&
    VALID_OUTFIT_THEMES.has(rawSettings.outfitTheme as OutfitThemeId)
      ? (rawSettings.outfitTheme as OutfitThemeId)
      : ds.outfitTheme;

  const hatStyle: HatStyleOption =
    typeof rawSettings.hatStyle === 'string' &&
    VALID_HAT_STYLES.has(rawSettings.hatStyle as HatStyleOption)
      ? (rawSettings.hatStyle as HatStyleOption)
      : ds.hatStyle;

  const cloakStyle: CloakStyleOption =
    typeof rawSettings.cloakStyle === 'string' &&
    VALID_CLOAK_STYLES.has(rawSettings.cloakStyle as CloakStyleOption)
      ? (rawSettings.cloakStyle as CloakStyleOption)
      : ds.cloakStyle;

  const walkSpeed: WalkSpeedOption =
    typeof rawSettings.walkSpeed === 'string' &&
    VALID_WALK_SPEEDS.has(rawSettings.walkSpeed as WalkSpeedOption)
      ? (rawSettings.walkSpeed as WalkSpeedOption)
      : ds.walkSpeed;

  const voicePitch: VoicePitchOption =
    typeof rawSettings.voicePitch === 'string' &&
    VALID_VOICE_PITCHES.has(rawSettings.voicePitch as VoicePitchOption)
      ? (rawSettings.voicePitch as VoicePitchOption)
      : ds.voicePitch;

  const weather: GardenWeather =
    typeof rawSettings.weather === 'string' &&
    VALID_WEATHERS.has(rawSettings.weather as GardenWeather)
      ? (rawSettings.weather as GardenWeather)
      : ds.weather;

  const stringLights: StringLightsMode =
    typeof rawSettings.stringLights === 'string' &&
    VALID_STRING_LIGHTS.has(rawSettings.stringLights as StringLightsMode)
      ? (rawSettings.stringLights as StringLightsMode)
      : ds.stringLights;

  const exposure =
    typeof rawSettings.exposure === 'number' &&
    Number.isFinite(rawSettings.exposure)
      ? Math.max(0.85, Math.min(1.35, Number(rawSettings.exposure.toFixed(2))))
      : ds.exposure;

  const cameraFov =
    typeof rawSettings.cameraFov === 'number' &&
    Number.isFinite(rawSettings.cameraFov)
      ? Math.max(32, Math.min(50, Math.round(rawSettings.cameraFov)))
      : ds.cameraFov;

  const masterVolume =
    typeof rawSettings.masterVolume === 'number' &&
    Number.isFinite(rawSettings.masterVolume)
      ? Math.max(0, Math.min(1, Number(rawSettings.masterVolume.toFixed(2))))
      : ds.masterVolume;

  const speechDurationSec =
    typeof rawSettings.speechDurationSec === 'number' &&
    Number.isFinite(rawSettings.speechDurationSec)
      ? Math.max(0, Math.min(30, Number(rawSettings.speechDurationSec.toFixed(1))))
      : ds.speechDurationSec;

  const neuralAutonomyEnabled =
    typeof rawSettings.neuralAutonomyEnabled === 'boolean'
      ? rawSettings.neuralAutonomyEnabled
      : typeof rawSettings.autonomousIdle === 'boolean'
        ? rawSettings.autonomousIdle
        : ds.neuralAutonomyEnabled;

  return {
    ok: true,
    data: {
      version: 1,
      mood,
      props,
      memories,
      diary,
      sketches,
      floorDataUrl: isSafeDataUrl(obj.floorDataUrl) ? obj.floorDataUrl : null,
      easelDataUrl: isSafeDataUrl(obj.easelDataUrl) ? obj.easelDataUrl : null,
      transcript,
      settings: {
        model,
        customAiStudioModel,
        thinkingLevel,
        visionEnabled:
          typeof rawSettings.visionEnabled === 'boolean'
            ? rawSettings.visionEnabled
            : ds.visionEnabled,
        visionCoordGrid:
          typeof rawSettings.visionCoordGrid === 'boolean'
            ? rawSettings.visionCoordGrid
            : ds.visionCoordGrid,
        visionResolution,
        historyWindow,
        mischiefLevel,
        dialogueStyle,
        customPersonaNote,
        neuralAutonomyEnabled,
        localFastActions:
          typeof rawSettings.localFastActions === 'boolean'
            ? rawSettings.localFastActions
            : ds.localFastActions,
        offlineFirstRouting:
          typeof rawSettings.offlineFirstRouting === 'boolean'
            ? rawSettings.offlineFirstRouting
            : ds.offlineFirstRouting,
        earsEscalationThreshold:
          typeof rawSettings.earsEscalationThreshold === 'number' &&
          Number.isFinite(rawSettings.earsEscalationThreshold)
            ? Math.max(0.3, Math.min(0.9, Number(rawSettings.earsEscalationThreshold.toFixed(2))))
            : ds.earsEscalationThreshold,
        wearHat:
          typeof rawSettings.wearHat === 'boolean'
            ? rawSettings.wearHat
            : ds.wearHat,
        hatStyle,
        cloakStyle,
        halftoneEnabled:
          typeof rawSettings.halftoneEnabled === 'boolean'
            ? rawSettings.halftoneEnabled
            : ds.halftoneEnabled,
        showEmoteGlyphs:
          typeof rawSettings.showEmoteGlyphs === 'boolean'
            ? rawSettings.showEmoteGlyphs
            : ds.showEmoteGlyphs,
        wearScarf:
          typeof rawSettings.wearScarf === 'boolean'
            ? rawSettings.wearScarf
            : ds.wearScarf,
        wearHairpin:
          typeof rawSettings.wearHairpin === 'boolean'
            ? rawSettings.wearHairpin
            : ds.wearHairpin,
        hairColor,
        outfitTheme,
        cursorTracking:
          typeof rawSettings.cursorTracking === 'boolean'
            ? rawSettings.cursorTracking
            : ds.cursorTracking,
        walkSpeed,
        voicePitch,
        voiceBlipsEnabled:
          typeof rawSettings.voiceBlipsEnabled === 'boolean'
            ? rawSettings.voiceBlipsEnabled
            : ds.voiceBlipsEnabled,
        clockMode,
        manualHour,
        sunHeight,
        timeOfDay,
        weather,
        stringLights,
        gazeboEnabled:
          typeof rawSettings.gazeboEnabled === 'boolean'
            ? rawSettings.gazeboEnabled
            : ds.gazeboEnabled,
        showAiStateCard:
          typeof rawSettings.showAiStateCard === 'boolean'
            ? rawSettings.showAiStateCard
            : ds.showAiStateCard,
        ambientLife:
          typeof rawSettings.ambientLife === 'boolean'
            ? rawSettings.ambientLife
            : ds.ambientLife,
        exposure,
        cameraFov,
        shadowsEnabled:
          typeof rawSettings.shadowsEnabled === 'boolean'
            ? rawSettings.shadowsEnabled
            : ds.shadowsEnabled,
        muted:
          typeof rawSettings.muted === 'boolean' ? rawSettings.muted : ds.muted,
        ambientMusic:
          typeof rawSettings.ambientMusic === 'boolean'
            ? rawSettings.ambientMusic
            : ds.ambientMusic,
        masterVolume,
        paperGrainEnabled:
          typeof rawSettings.paperGrainEnabled === 'boolean'
            ? rawSettings.paperGrainEnabled
            : ds.paperGrainEnabled,
        autoCameraFollow:
          typeof rawSettings.autoCameraFollow === 'boolean'
            ? rawSettings.autoCameraFollow
            : ds.autoCameraFollow,
        speechDurationSec,
      },
      cortexMind: obj.cortexMind,
    },
  };
}
