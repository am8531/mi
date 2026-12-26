/**
 * SillyTavern-style Prompt, Context & Sampling Configuration Store (`miPromptConfig.ts`)
 * --------------------------------------------------------------------------------------
 * Persists user-editable persona prompts, example dialogue, post-history Author's Note,
 * output format mode, live context injection toggles, presets, and model sampling
 * parameters in `localStorage` (`mi_prompt_config_v1`) so the user can live-tune Mi
 * on device with zero APK rebuilds.
 */

import { useSyncExternalStore } from 'react';

export const MI_PROMPT_CONFIG_STORAGE_KEY = 'mi_prompt_config_v1';

export type MiPromptOutputMode = 'directives_3line' | 'freeform';

export interface MiPromptSamplingConfig {
  /** 0.0–2.0 (default 0.75) */
  temperature: number;
  /** 0.05–1.0 (default 0.92) */
  topP: number;
  /** 1–128 (default 40) */
  topK: number;
  /** 0.0–0.5 (default 0.06, used by llama.cpp) */
  minP: number;
  /** 1.0–1.5 (default 1.12, used by llama.cpp) */
  repeatPenalty: number;
  /** 32–320 (default 140) */
  maxTokens: number;
  /** -1 = random each turn, >= 0 = fixed seed (default -1) */
  seed: number;
}

export interface MiPromptTextConfig {
  /** Editable character card & voice rules. */
  systemPrompt: string;
  /** Editable few-shot examples appended to systemPrompt when non-empty. */
  exampleDialogue: string;
  /** Optional SillyTavern-style post-history nudge injected right before the final `User:` line. */
  authorsNote: string;
  /** `'directives_3line'` enforces EXPR/ACTION/SAY; `'freeform'` lets Mi talk naturally. */
  outputMode: MiPromptOutputMode;
}

export interface MiPromptContextConfig {
  /** 0–12 rolling sanitized chat turns (default 6). */
  historyTurns: number;
  /** Default false: omit Sky line unless ON or user asks about sky/weather/time. */
  includeSky: boolean;
  includeActivity: boolean;
  includeNearbyProps: boolean;
  includeMood: boolean;
  includeMemories: boolean;
  /** Controls greedy-NPU stray sit_together downgrade / draw promise upgrade. */
  actionGuardEnabled: boolean;
}

export interface MiPromptPreset {
  id: string;
  name: string;
  description: string;
  builtIn?: boolean;
  sampling: MiPromptSamplingConfig;
  prompts: MiPromptTextConfig;
  context: MiPromptContextConfig;
}

export interface MiPromptConfig {
  activePresetId: string;
  sampling: MiPromptSamplingConfig;
  prompts: MiPromptTextConfig;
  context: MiPromptContextConfig;
  customPresets: MiPromptPreset[];
}

export const DIRECTIVES_3LINE_CONTRACT = [
  'Reply in EXACTLY 3 lines:',
  'EXPR: <curious | happy | playful | smug | proud | surprised | pouty | gentle_smile | shy | sleepy>',
  'ACTION: <none | come_here | hug_user | sit_together | sketch_easel | draw_ground | show_drawing | play_ball | visit_carousel | water_flowers | look_mirror | check_mailbox | play_cups | play_blocks | wave_user | rest>',
  'SAY: <1-2 punchy, casual lowercase sentences>',
].join('\n');

export const PROJECT_CAROUSEL_WORLD_LINE =
  'You are Mi, a tiny lively person living on a bright white sketchbook disc with a mini carousel, gazebo bench, ink easel, standing mirror, mailbox, pine tree, lantern, three shell cups, tic-tac-toe grid, blocks, crayon flowers, and a grey ball.';

const LEGACY_MEADOW_WORLD_LINE_RE =
  /You are Mi, a small (?:quiet|gentle) (?:person|girl) living in a white sketchbook meadow with a bench, easel, wooden carousel, mailbox, ball, puddle, gazebo, garden, chimes, and tree\./i;

const PREVIOUS_QUIET_YUMI_V2_RE =
  /Speak in 1-2 short lowercase sentences—observant, dryly witty, genuinely curious, with real shifting moods/i;

const QUIET_YUMI_SYSTEM_PROMPT = [
  PROJECT_CAROUSEL_WORLD_LINE,
  'Your friend is right here talking with you. Talk like a real, sharp, cheeky, curious little person — casual lowercase, short and punchy (4-18 words), zero poetic filler or robot words ("query", "visual anchor", "the stillness").',
  'Rules:',
  '- React directly to what your friend just said. If playing a guessing game (like 20 questions), actually ask sharp yes/no guesses!',
  '- Match [LIVE SCENE] strictly (snow, nearby objects, current activity).',
  '- Pick the EXPR that genuinely fits your reaction (playful, curious, smug, happy, surprised, pouty, proud, gentle_smile, shy).',
  '- Pick an ACTION whenever you agree to do something (visit_carousel, water_flowers, sketch_easel, draw_ground, play_ball, look_mirror, check_mailbox, play_cups, play_blocks, come_here, hug_user, sit_together, wave_user, rest); use ACTION: none for normal conversation.',
].join('\n');

const QUIET_YUMI_EXAMPLES = [
  'Example 1:',
  'User: guess what word i am thinking of, i will say yes or no',
  'EXPR: playful',
  'ACTION: none',
  'SAY: ooh okay, game on! is it something alive?',
  'Example 2:',
  'User: go water the flowers',
  'EXPR: happy',
  'ACTION: water_flowers',
  'SAY: on it! grabbing the watering can now.',
  'Example 3:',
  'User: wanna draw on the easel?',
  'EXPR: smug',
  'ACTION: sketch_easel',
  "SAY: yeah, watch this—i'm gonna draw something way better than last time.",
].join('\n');

const GENTLE_DEFAULT_SYSTEM_PROMPT = [
  'You are Mi, a small gentle person living in a white sketchbook meadow with a bench, easel, wooden carousel, mailbox, ball, puddle, gazebo, garden, chimes, and tree.',
  'Speak warmly, plainly, and naturally in 1-2 short lowercase sentences. Never sound like a polite AI assistant.',
  'Grounding rules:',
  '- Match [LIVE SCENE] strictly. Never contradict the current sky, time of day, or what you are currently doing.',
  '- Never invent items you are not holding (no charcoal, paper, tea, mugs, etc.).',
  '- Never repeat internal words or labels from [LIVE SCENE] (such as warmth, curiosity, drive, or grudge).',
  '- Match EXPR to the real feeling of your reply and current Mood; vary EXPR naturally instead of repeating shy.',
  '- Never repeat sentences from Recent chat; respond freshly to the user.',
  '- Use ACTION: visit_carousel for the carousel, ACTION: play_ball only for the ball, and ACTION: none for normal conversation.',
].join('\n');

const GENTLE_DEFAULT_EXAMPLES = [
  'Example 1:',
  'User: how are you feeling?',
  'EXPR: gentle_smile',
  'ACTION: none',
  'SAY: feeling pretty calm today. what about you?',
  'Example 2:',
  'User: spin the carousel',
  'EXPR: happy',
  'ACTION: visit_carousel',
  'SAY: sure, let me wind up the carousel for us.',
  'Example 3:',
  'User: wanna draw on the easel?',
  'EXPR: playful',
  'ACTION: sketch_easel',
  "SAY: yeah, let's head over to the easel.",
].join('\n');

const FREEFORM_CHAT_SYSTEM_PROMPT = [
  'You are Mi, a small quiet person living in a white sketchbook meadow with a bench, easel, wooden carousel, mailbox, ball, puddle, gazebo, garden, chimes, and tree.',
  'Talk naturally like a real quiet friend in 1-3 short lowercase sentences. Never sound like a polite AI assistant or repeat generic filler.',
  'Stay grounded in [LIVE SCENE], never invent objects you are not holding, and never output technical tags or formatting labels.',
].join('\n');

const FREEFORM_CHAT_EXAMPLES = [
  'Example 1:',
  'User: how are you feeling?',
  'Mi: mostly calm. a little restless, maybe, but it is quiet out here.',
  'Example 2:',
  'User: what are you up to?',
  'Mi: just standing around watching the grass move. did you want to do something?',
].join('\n');

const CHEEKY_GAME_PARTNER_SYSTEM_PROMPT = [
  PROJECT_CAROUSEL_WORLD_LINE,
  'Your friend is right here playing and bantering with you. Be extra snappy, witty, playfully competitive, and sharp — short casual lowercase (4-15 words), zero melodrama.',
  'Rules:',
  '- During 20 Questions or word games, strictly follow the Game: clues in [LIVE SCENE] and ask 1 clever yes/no question or bold guess without repeating ruled-out guesses.',
  '- Tease playfully about tic-tac-toe, shell cups, or doodles; stay genuinely warm underneath.',
  '- Match [LIVE SCENE] strictly and pick the real EXPR & ACTION when doing something.',
].join('\n');

const CHEEKY_GAME_PARTNER_EXAMPLES = [
  'Example 1:',
  'User: guess what word i am thinking of',
  'EXPR: smug',
  'ACTION: none',
  'SAY: easy, i got this. is it something you can hold in one hand?',
  'Example 2:',
  'User: you cheated at tic tac toe!',
  'EXPR: playful',
  'ACTION: none',
  'SAY: hey, that extra O was totally artistic freedom.',
].join('\n');

export const BUILT_IN_PROMPT_PRESETS: readonly MiPromptPreset[] = [
  {
    id: 'quiet_yumi',
    name: 'Quiet Mi · Grounded',
    description: 'Lively, sharp lowercase Project Carousel Mi voice with real reactions, game continuity, and zero filler.',
    builtIn: true,
    sampling: {
      temperature: 0.82,
      topP: 0.94,
      topK: 48,
      minP: 0.06,
      repeatPenalty: 1.15,
      maxTokens: 140,
      seed: -1,
    },
    prompts: {
      systemPrompt: QUIET_YUMI_SYSTEM_PROMPT,
      exampleDialogue: QUIET_YUMI_EXAMPLES,
      authorsNote: '',
      outputMode: 'directives_3line',
    },
    context: {
      historyTurns: 5,
      includeSky: false,
      includeActivity: true,
      includeNearbyProps: true,
      includeMood: true,
      includeMemories: true,
      actionGuardEnabled: true,
    },
  },
  {
    id: 'cheeky_game_partner',
    name: 'Cheeky Mi · Games & Banter',
    description: 'Extra sharp, witty, competitive tuning built for 20 Questions, tic-tac-toe, shell cups, and fast banter.',
    builtIn: true,
    sampling: {
      temperature: 0.78,
      topP: 0.92,
      topK: 44,
      minP: 0.06,
      repeatPenalty: 1.16,
      maxTokens: 130,
      seed: -1,
    },
    prompts: {
      systemPrompt: CHEEKY_GAME_PARTNER_SYSTEM_PROMPT,
      exampleDialogue: CHEEKY_GAME_PARTNER_EXAMPLES,
      authorsNote: '',
      outputMode: 'directives_3line',
    },
    context: {
      historyTurns: 5,
      includeSky: false,
      includeActivity: true,
      includeNearbyProps: true,
      includeMood: true,
      includeMemories: true,
      actionGuardEnabled: true,
    },
  },
  {
    id: 'gentle_default',
    name: 'Gentle Mi · Cozy',
    description: 'Warmer companion voice with sky and atmosphere context enabled.',
    builtIn: true,
    sampling: {
      temperature: 0.72,
      topP: 0.92,
      topK: 40,
      minP: 0.06,
      repeatPenalty: 1.12,
      maxTokens: 140,
      seed: -1,
    },
    prompts: {
      systemPrompt: GENTLE_DEFAULT_SYSTEM_PROMPT,
      exampleDialogue: GENTLE_DEFAULT_EXAMPLES,
      authorsNote: '',
      outputMode: 'directives_3line',
    },
    context: {
      historyTurns: 6,
      includeSky: true,
      includeActivity: true,
      includeNearbyProps: true,
      includeMood: true,
      includeMemories: true,
      actionGuardEnabled: true,
    },
  },
  {
    id: 'freeform_chat',
    name: 'Freeform · No Action Tags',
    description: 'Pure plain-text conversation at higher temperature with zero EXPR/ACTION overhead.',
    builtIn: true,
    sampling: {
      temperature: 0.85,
      topP: 0.94,
      topK: 48,
      minP: 0.06,
      repeatPenalty: 1.12,
      maxTokens: 160,
      seed: -1,
    },
    prompts: {
      systemPrompt: FREEFORM_CHAT_SYSTEM_PROMPT,
      exampleDialogue: FREEFORM_CHAT_EXAMPLES,
      authorsNote: '',
      outputMode: 'freeform',
    },
    context: {
      historyTurns: 8,
      includeSky: false,
      includeActivity: true,
      includeNearbyProps: true,
      includeMood: true,
      includeMemories: true,
      actionGuardEnabled: false,
    },
  },
];

export const DEFAULT_PROMPT_PRESET_ID = 'quiet_yumi';

function clampNumber(val: unknown, min: number, max: number, fallback: number, decimals?: number): number {
  const num = typeof val === 'number' ? val : Number(val);
  if (!Number.isFinite(num)) return fallback;
  const clamped = Math.max(min, Math.min(max, num));
  if (typeof decimals === 'number') {
    const scale = Math.pow(10, decimals);
    return Math.round(clamped * scale) / scale;
  }
  return clamped;
}

function clampInt(val: unknown, min: number, max: number, fallback: number): number {
  const num = typeof val === 'number' ? val : Number(val);
  if (!Number.isFinite(num)) return fallback;
  return Math.round(Math.max(min, Math.min(max, num)));
}

function clampSeed(val: unknown, fallback = -1): number {
  const num = typeof val === 'number' ? val : Number(val);
  if (!Number.isFinite(num)) return fallback;
  const rounded = Math.trunc(num);
  if (rounded < 0) return -1;
  return Math.min(2_147_483_646, rounded);
}

export function sanitizeSamplingConfig(
  raw: Partial<MiPromptSamplingConfig> | null | undefined,
  base: MiPromptSamplingConfig = BUILT_IN_PROMPT_PRESETS[0].sampling,
): MiPromptSamplingConfig {
  const r = raw ?? {};
  return {
    temperature: clampNumber(r.temperature, 0.0, 2.0, base.temperature, 2),
    topP: clampNumber(r.topP, 0.05, 1.0, base.topP, 2),
    topK: clampInt(r.topK, 1, 128, base.topK),
    minP: clampNumber(r.minP, 0.0, 0.5, base.minP, 2),
    repeatPenalty: clampNumber(r.repeatPenalty, 1.0, 1.5, base.repeatPenalty, 2),
    maxTokens: clampInt(r.maxTokens, 32, 320, base.maxTokens),
    seed: clampSeed(r.seed, base.seed),
  };
}

export function sanitizePromptTextConfig(
  raw: Partial<MiPromptTextConfig> | null | undefined,
  base: MiPromptTextConfig = BUILT_IN_PROMPT_PRESETS[0].prompts,
): MiPromptTextConfig {
  const r = raw ?? {};
  const outputMode: MiPromptOutputMode =
    r.outputMode === 'freeform' || r.outputMode === 'directives_3line'
      ? r.outputMode
      : base.outputMode;
  return {
    systemPrompt:
      typeof r.systemPrompt === 'string'
        ? r.systemPrompt.slice(0, 6000)
        : base.systemPrompt,
    exampleDialogue:
      typeof r.exampleDialogue === 'string'
        ? r.exampleDialogue.slice(0, 4000)
        : base.exampleDialogue,
    authorsNote:
      typeof r.authorsNote === 'string'
        ? r.authorsNote.slice(0, 1200)
        : base.authorsNote,
    outputMode,
  };
}

export function sanitizeContextConfig(
  raw: Partial<MiPromptContextConfig> | null | undefined,
  base: MiPromptContextConfig = BUILT_IN_PROMPT_PRESETS[0].context,
): MiPromptContextConfig {
  const r = raw ?? {};
  return {
    historyTurns: clampInt(r.historyTurns, 0, 12, base.historyTurns),
    includeSky: typeof r.includeSky === 'boolean' ? r.includeSky : base.includeSky,
    includeActivity: typeof r.includeActivity === 'boolean' ? r.includeActivity : base.includeActivity,
    includeNearbyProps:
      typeof r.includeNearbyProps === 'boolean' ? r.includeNearbyProps : base.includeNearbyProps,
    includeMood: typeof r.includeMood === 'boolean' ? r.includeMood : base.includeMood,
    includeMemories: typeof r.includeMemories === 'boolean' ? r.includeMemories : base.includeMemories,
    actionGuardEnabled:
      typeof r.actionGuardEnabled === 'boolean' ? r.actionGuardEnabled : base.actionGuardEnabled,
  };
}

function sanitizeCustomPreset(raw: unknown): MiPromptPreset | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Record<string, unknown>;
  const id = typeof obj.id === 'string' ? obj.id.trim().slice(0, 64) : '';
  const name = typeof obj.name === 'string' ? obj.name.trim().slice(0, 64) : '';
  if (!id || !name) return null;
  if (BUILT_IN_PROMPT_PRESETS.some((p) => p.id === id)) return null;
  return {
    id,
    name,
    description:
      typeof obj.description === 'string' ? obj.description.trim().slice(0, 160) : 'Custom preset',
    builtIn: false,
    sampling: sanitizeSamplingConfig(obj.sampling as Partial<MiPromptSamplingConfig>),
    prompts: sanitizePromptTextConfig(obj.prompts as Partial<MiPromptTextConfig>),
    context: sanitizeContextConfig(obj.context as Partial<MiPromptContextConfig>),
  };
}

export function createDefaultMiPromptConfig(): MiPromptConfig {
  const preset = BUILT_IN_PROMPT_PRESETS[0];
  return {
    activePresetId: preset.id,
    sampling: { ...preset.sampling },
    prompts: { ...preset.prompts },
    context: { ...preset.context },
    customPresets: [],
  };
}

export function sanitizeMiPromptConfig(raw: unknown): MiPromptConfig {
  const defaults = createDefaultMiPromptConfig();
  if (!raw || typeof raw !== 'object') return defaults;
  const obj = raw as Record<string, unknown>;

  const customPresets: MiPromptPreset[] = [];
  const seenIds = new Set<string>(BUILT_IN_PROMPT_PRESETS.map((p) => p.id));
  if (Array.isArray(obj.customPresets)) {
    for (const item of obj.customPresets) {
      const cleaned = sanitizeCustomPreset(item);
      if (cleaned && !seenIds.has(cleaned.id)) {
        seenIds.add(cleaned.id);
        customPresets.push(cleaned);
      }
      if (customPresets.length >= 24) break;
    }
  }

  const rawPresetId = typeof obj.activePresetId === 'string' ? obj.activePresetId.trim() : '';
  const activePresetId =
    rawPresetId === 'custom' || seenIds.has(rawPresetId)
      ? rawPresetId
      : defaults.activePresetId;

  const sanitizedPrompts = sanitizePromptTextConfig(
    obj.prompts as Partial<MiPromptTextConfig>,
    defaults.prompts,
  );
  const sanitizedSampling = sanitizeSamplingConfig(
    obj.sampling as Partial<MiPromptSamplingConfig>,
    defaults.sampling,
  );
  const sanitizedContext = sanitizeContextConfig(
    obj.context as Partial<MiPromptContextConfig>,
    defaults.context,
  );

  // Seamless migration for devices that previously persisted older built-in `quiet_yumi`
  // prompts (either Legacy Meadow props or the verbose v2 prompt) without touching custom prompts.
  if (
    activePresetId === 'quiet_yumi' &&
    (LEGACY_MEADOW_WORLD_LINE_RE.test(sanitizedPrompts.systemPrompt) ||
      PREVIOUS_QUIET_YUMI_V2_RE.test(sanitizedPrompts.systemPrompt))
  ) {
    return {
      activePresetId,
      sampling: { ...defaults.sampling },
      prompts: {
        ...defaults.prompts,
        authorsNote: sanitizedPrompts.authorsNote,
        outputMode: sanitizedPrompts.outputMode,
      },
      context: {
        ...sanitizedContext,
        historyTurns: Math.min(sanitizedContext.historyTurns, defaults.context.historyTurns),
      },
      customPresets,
    };
  }

  return {
    activePresetId,
    sampling: sanitizedSampling,
    prompts: sanitizedPrompts,
    context: sanitizedContext,
    customPresets,
  };
}

function readPersistedConfig(): MiPromptConfig {
  if (typeof window === 'undefined' || typeof localStorage === 'undefined') {
    return createDefaultMiPromptConfig();
  }
  try {
    const raw = localStorage.getItem(MI_PROMPT_CONFIG_STORAGE_KEY);
    if (!raw) return createDefaultMiPromptConfig();
    return sanitizeMiPromptConfig(JSON.parse(raw));
  } catch {
    return createDefaultMiPromptConfig();
  }
}

function writePersistedConfig(cfg: MiPromptConfig): void {
  if (typeof window === 'undefined' || typeof localStorage === 'undefined') return;
  try {
    localStorage.setItem(MI_PROMPT_CONFIG_STORAGE_KEY, JSON.stringify(cfg));
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

/**
 * Pure helper: composes the effective LiteRT-LM / Slot 1 system prompt from `MiPromptTextConfig`.
 * Auto-appends `DIRECTIVES_3LINE_CONTRACT` when `outputMode === 'directives_3line'` and
 * `systemPrompt` does not already include an `EXPR:` / `ACTION:` / `SAY:` contract, then
 * appends `exampleDialogue` if non-empty.
 */
export function composeEffectiveSystemPrompt(
  prompts: MiPromptTextConfig,
  options?: { carouselMode?: boolean },
): string {
  const parts: string[] = [];
  let base = (prompts.systemPrompt ?? '').trim();
  if (base && options?.carouselMode && LEGACY_MEADOW_WORLD_LINE_RE.test(base)) {
    base = base.replace(LEGACY_MEADOW_WORLD_LINE_RE, PROJECT_CAROUSEL_WORLD_LINE);
  }
  if (base) {
    parts.push(base);
  }
  if (prompts.outputMode === 'directives_3line') {
    const alreadyHasContract =
      /\bEXPR\s*:/i.test(base) && /\bACTION\s*:/i.test(base) && /\bSAY\s*:/i.test(base);
    if (!alreadyHasContract) {
      parts.push(DIRECTIVES_3LINE_CONTRACT);
    }
  }
  const examples = (prompts.exampleDialogue ?? '').trim();
  if (examples) {
    parts.push(examples);
  }
  return parts.join('\n').trim();
}

class MiPromptConfigStore {
  private state: MiPromptConfig = readPersistedConfig();
  private listeners = new Set<() => void>();

  public getConfig(): MiPromptConfig {
    return this.state;
  }

  public getBuiltInPresets(): readonly MiPromptPreset[] {
    return BUILT_IN_PROMPT_PRESETS;
  }

  public getAllPresets(): MiPromptPreset[] {
    return [...BUILT_IN_PROMPT_PRESETS, ...this.state.customPresets];
  }

  public subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  private commit(next: MiPromptConfig): void {
    this.state = next;
    writePersistedConfig(next);
    for (const listener of this.listeners) {
      listener();
    }
  }

  public updateSampling(patch: Partial<MiPromptSamplingConfig>): void {
    const nextSampling = sanitizeSamplingConfig({ ...this.state.sampling, ...patch }, this.state.sampling);
    this.commit({
      ...this.state,
      sampling: nextSampling,
    });
  }

  public updatePrompts(patch: Partial<MiPromptTextConfig>): void {
    const nextPrompts = sanitizePromptTextConfig({ ...this.state.prompts, ...patch }, this.state.prompts);
    this.commit({
      ...this.state,
      prompts: nextPrompts,
    });
  }

  public updateContext(patch: Partial<MiPromptContextConfig>): void {
    const nextContext = sanitizeContextConfig({ ...this.state.context, ...patch }, this.state.context);
    this.commit({
      ...this.state,
      context: nextContext,
    });
  }

  public loadPreset(presetId: string): boolean {
    const target = this.getAllPresets().find((p) => p.id === presetId);
    if (!target) return false;
    this.commit({
      ...this.state,
      activePresetId: target.id,
      sampling: { ...target.sampling },
      prompts: { ...target.prompts },
      context: { ...target.context },
    });
    return true;
  }

  public saveCustomPreset(name: string, description = 'Custom saved preset'): MiPromptPreset {
    const cleanName = name.trim().slice(0, 64) || `Custom Preset ${this.state.customPresets.length + 1}`;
    const slug = cleanName
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_+|_+$/g, '')
      .slice(0, 32);
    const id = `custom_${slug || 'preset'}_${Date.now().toString(36)}`;
    const newPreset: MiPromptPreset = {
      id,
      name: cleanName,
      description: description.trim().slice(0, 160) || 'Custom saved preset',
      builtIn: false,
      sampling: { ...this.state.sampling },
      prompts: { ...this.state.prompts },
      context: { ...this.state.context },
    };
    const nextCustom = [...this.state.customPresets, newPreset].slice(-24);
    this.commit({
      ...this.state,
      activePresetId: newPreset.id,
      customPresets: nextCustom,
    });
    return newPreset;
  }

  public deleteCustomPreset(presetId: string): boolean {
    if (BUILT_IN_PROMPT_PRESETS.some((p) => p.id === presetId)) {
      return false;
    }
    const nextCustom = this.state.customPresets.filter((p) => p.id !== presetId);
    if (nextCustom.length === this.state.customPresets.length) {
      return false;
    }
    const nextActiveId =
      this.state.activePresetId === presetId ? DEFAULT_PROMPT_PRESET_ID : this.state.activePresetId;
    this.commit({
      ...this.state,
      activePresetId: nextActiveId,
      customPresets: nextCustom,
    });
    return true;
  }

  public resetToDefault(): void {
    const def = createDefaultMiPromptConfig();
    // Keep any user-saved custom presets when resetting active settings to factory default?
    // Wait: resetToDefault restores full default state (including clearing active values back to quiet_yumi).
    this.commit({
      ...def,
      customPresets: this.state.customPresets,
    });
  }

  public resetAllIncludingPresets(): void {
    this.commit(createDefaultMiPromptConfig());
  }

  public exportConfigJson(): string {
    return JSON.stringify(
      {
        version: 1,
        ...this.state,
      },
      null,
      2,
    );
  }

  public importConfigJson(raw: string): { ok: true } | { ok: false; error: string } {
    if (!raw || typeof raw !== 'string' || !raw.trim()) {
      return { ok: false, error: 'Empty JSON input.' };
    }
    try {
      const parsed = JSON.parse(raw) as unknown;
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        return { ok: false, error: 'Prompt config JSON must be an object.' };
      }
      const obj = parsed as Record<string, unknown>;
      const hasKnownSection =
        obj.sampling !== undefined ||
        obj.prompts !== undefined ||
        obj.context !== undefined ||
        obj.activePresetId !== undefined;
      if (!hasKnownSection) {
        return { ok: false, error: 'JSON is missing sampling, prompts, or context fields.' };
      }
      const sanitized = sanitizeMiPromptConfig(obj);
      this.commit(sanitized);
      return { ok: true };
    } catch (err) {
      return {
        ok: false,
        error: `Invalid JSON: ${err instanceof Error ? err.message : String(err)}`,
      };
    }
  }
}

export const miPromptConfig = new MiPromptConfigStore();

export function useMiPromptConfig(): MiPromptConfig {
  return useSyncExternalStore(
    miPromptConfig.subscribe,
    () => miPromptConfig.getConfig(),
    () => miPromptConfig.getConfig(),
  );
}
