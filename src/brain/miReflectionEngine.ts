/**
 * Mi Reflection Engine & Personal Mailbox Letter Writer (`miReflectionEngine.ts`)
 * ------------------------------------------------------------------------------
 * Restores and upgrades "Brain Activity -> Reflecting":
 *  - Uses stateless one-shot NPU/GPU/CPU inference (`runNativeLlmOneShot`) so the
 *    4K persistent user-chat KV-cache is NEVER polluted.
 *  - Pure parsers handle `THOUGHT:`, `DRIVE_SHIFT:` (strictly clamped `[-0.08..+0.08]`),
 *    `CORE_MEM:`, and `LETTER:` with a hard plain-text fail-safe.
 *  - Triggers manually (`Reflect Now`), after notable emotional events (grudge/hug),
 *    or every 60–120s of quiet idle time when Auto-Reflect is enabled and Slot 1 is idle.
 *  - Writes authentic personal Mailbox Letters during Dream Consolidation / after long absence.
 */

import { useSyncExternalStore } from 'react';
import type { WorkerHomeostaticDrives } from './miBrainWorkerKernel';
import {
  scrubBareAndInlineEnumTokens,
  stripLiteRtThoughtPreserveLines,
} from './miLiteRtLlmBridge';
import { miNativeLlm, runNativeLlmOneShot } from './miNativeLlm';
import { collectLiveSensoryPacket } from './miSensoryCollector';
import { miBrainWorker } from './miBrainWorker';
import { miMindStream } from './miMindStream';
import { miWorldModel } from './miWorldModel';
import { miEmotionState } from './miEmotionState';
import {
  isEligibleFactualMemory,
  normalizeMemoryItemsToRecords,
} from './miSemanticMemory';
import { isLegacyMeadowMemoryText } from './miMemoryUtils';
import { miBondStore } from './miEpisodicDistiller';
import { carouselLiveRef, carouselStore } from '../store/carouselStore';
import { worldStore } from '../store/worldStore';

export const MAX_REFLECTION_DRIVE_SHIFT = 0.08;
export const POST_CHAT_REFLECTION_PAUSE_MS = 25_000;
const AUTO_REFLECT_STORAGE_KEY = 'mi_auto_reflect_enabled_v1';

/**
 * Pure cooldown guard shared by reflection & autonomous decision background loops:
 * pauses background LLM inference for at least `pauseMs` (default 25s) after any user chat turn.
 */
export function shouldPauseBackgroundAfterChat(
  lastUserChatAtMs: number,
  nowMs: number,
  pauseMs = POST_CHAT_REFLECTION_PAUSE_MS,
): boolean {
  if (!Number.isFinite(lastUserChatAtMs) || lastUserChatAtMs <= 0) return false;
  return nowMs - lastUserChatAtMs < pauseMs;
}

export type DriveShiftKey = keyof WorkerHomeostaticDrives;

export interface ParsedReflectionResult {
  thought: string | null;
  driveShifts: Partial<WorkerHomeostaticDrives>;
  coreMem: string | null;
  letter: string | null;
}

export interface ReflectionUiSnapshot {
  autoReflectEnabled: boolean;
  isReflecting: boolean;
  statusLabel: string;
  lastReflectionAt: number | null;
  lastReflectionText: string | null;
  lastDriveShiftSummary: string | null;
  lastCoreMem: string | null;
  lastReflectionSource: string | null;
  reflectionCount: number;
}

const DRIVE_KEY_ALIASES: Record<string, DriveShiftKey> = {
  loneliness: 'loneliness',
  lonely: 'loneliness',
  warmth: 'warmth',
  affection: 'warmth',
  attachment: 'warmth',
  cozy: 'warmth',
  curiosity: 'curiosity',
  curious: 'curiosity',
  playfulness: 'playfulness',
  playful: 'playfulness',
  energy: 'energy',
  tired: 'energy',
  trust: 'trust',
  grudge: 'grudge',
  annoyance: 'grudge',
};

function clampShift(raw: number): number {
  if (!Number.isFinite(raw)) return 0;
  const clamped = Math.max(-MAX_REFLECTION_DRIVE_SHIFT, Math.min(MAX_REFLECTION_DRIVE_SHIFT, raw));
  return Number(clamped.toFixed(3));
}

function cleanFieldValue(val: string, maxLen: number): string | null {
  const scrubbed = scrubBareAndInlineEnumTokens(val);
  const cleaned = scrubbed
    .replace(/^["'`]+|["'`]+$/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (!cleaned) return null;
  if (/^(none|null|n\/a|skip|-|nothing)$/i.test(cleaned)) return null;
  return cleaned.length > maxLen ? `${cleaned.slice(0, maxLen - 1)}…` : cleaned;
}

/**
 * Pure parser for `DRIVE_SHIFT:` strings such as:
 *   `warmth +0.05, curiosity +0.04, grudge -0.06`
 *   `warmth:+0.15; energy=-0.20`
 * Strictly clamps every numeric delta to `[-0.08, +0.08]`.
 */
export function parseDriveShiftSpec(rawSpec: string): Partial<WorkerHomeostaticDrives> {
  const result: Partial<WorkerHomeostaticDrives> = {};
  if (!rawSpec || !rawSpec.trim()) return result;

  const pattern = /([a-z_]+)\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)/gi;
  let match: RegExpExecArray | null;
  while ((match = pattern.exec(rawSpec)) !== null) {
    const key = DRIVE_KEY_ALIASES[match[1].toLowerCase()];
    if (!key) continue;
    const rawNum = Number.parseFloat(match[2]);
    if (!Number.isFinite(rawNum)) continue;
    const clamped = clampShift(rawNum);
    if (Math.abs(clamped) >= 0.001) {
      result[key] = clamped;
    }
  }
  return result;
}

export function formatDriveShiftSummary(shifts: Partial<WorkerHomeostaticDrives>): string | null {
  const parts: string[] = [];
  for (const [k, v] of Object.entries(shifts) as Array<[DriveShiftKey, number | undefined]>) {
    if (typeof v !== 'number' || !Number.isFinite(v) || Math.abs(v) < 0.001) continue;
    const sign = v > 0 ? '+' : '';
    parts.push(`${k} ${sign}${v.toFixed(2)}`);
  }
  return parts.length > 0 ? parts.join(', ') : null;
}

/**
 * Pure, fail-safe parser for Slot 1 Reflection & Mailbox Letter outputs.
 * Extracts `THOUGHT:`, `DRIVE_SHIFT:`, `CORE_MEM:`, `LETTER:` case-insensitively
 * after stripping `<|thought|>` / `<thought>` / `<think>` blocks.
 * If tags are omitted, treats clean plain prose as `thought` so reflection never fails.
 */
export function parseReflectionOutput(rawText: string): ParsedReflectionResult {
  const cleaned = stripLiteRtThoughtPreserveLines(String(rawText ?? '')).trim();
  if (!cleaned) {
    return { thought: null, driveShifts: {}, coreMem: null, letter: null };
  }

  let thought: string | null = null;
  let driveShifts: Partial<WorkerHomeostaticDrives> = {};
  let coreMem: string | null = null;
  let letter: string | null = null;
  const leftoverLines: string[] = [];

  for (const rawLine of cleaned.split('\n')) {
    const line = rawLine.trim();
    if (!line) continue;

    const thoughtMatch = line.match(/^THOUGHT\s*:\s*(.*)$/i);
    if (thoughtMatch) {
      const val = cleanFieldValue(thoughtMatch[1], 180);
      if (val) thought = val;
      continue;
    }

    const shiftMatch = line.match(/^DRIVE_SHIFT\s*:\s*(.*)$/i);
    if (shiftMatch) {
      driveShifts = { ...driveShifts, ...parseDriveShiftSpec(shiftMatch[1]) };
      continue;
    }

    const coreMatch = line.match(/^CORE_MEM\s*:\s*(.*)$/i);
    if (coreMatch) {
      const val = cleanFieldValue(coreMatch[1], 140);
      if (val) coreMem = val;
      continue;
    }

    const letterMatch = line.match(/^LETTER\s*:\s*(.*)$/i);
    if (letterMatch) {
      const val = cleanFieldValue(letterMatch[1], 320);
      if (val) letter = val;
      continue;
    }

    leftoverLines.push(line);
  }

  if (!thought && leftoverLines.length > 0) {
    thought = cleanFieldValue(leftoverLines.join(' '), 180);
  }

  return { thought, driveShifts, coreMem, letter };
}

export const REFLECTION_SYSTEM_PROMPT = [
  "You are Mi's quiet private inner reflection in her 30m paper sketchbook meadow.",
  'Reflect briefly in first-person lowercase on what just happened and how you feel right now.',
  'Reply with these flat lines only (no markdown, no JSON):',
  'THOUGHT: <1 short private sentence, max 20 words>',
  'DRIVE_SHIFT: <optional 1-2 gentle shifts between -0.08 and +0.08, e.g. warmth +0.04, curiosity +0.03, or none>',
  'CORE_MEM: <optional 1 lasting personal memory worth keeping, or none>',
].join('\n');

export const CAROUSEL_REFLECTION_SYSTEM_PROMPT = [
  "You are Mi's private inner thought on her white sketchbook disc (mini carousel, snow, lantern, standing mirror, shell cups, blocks, easel, mailbox, pine tree).",
  'Reflect briefly in sharp, lively first-person lowercase on what just happened (zero meadow/clover/chime/puddle words).',
  'Reply with these flat lines only (no markdown, no JSON):',
  'THOUGHT: <1 short private sentence, max 20 words>',
  'DRIVE_SHIFT: <optional 1-2 gentle shifts between -0.08 and +0.08, e.g. warmth +0.04, curiosity +0.03, or none>',
  'CORE_MEM: <optional 1 lasting personal memory worth keeping, or none>',
].join('\n');

export function buildReflectionPrompts(params: {
  sensoryPacketText: string;
  recentQuietTurns?: readonly string[];
  reason?: string;
  carouselMode?: boolean;
}): { systemPrompt: string; prompt: string } {
  const parts: string[] = [params.sensoryPacketText];
  if (params.reason) {
    parts.push(`TRIGGER: ${params.reason}`);
  }
  const turns = (params.recentQuietTurns ?? [])
    .map((t) => t.replace(/\s+/g, ' ').trim())
    .filter(Boolean)
    .slice(-4);
  if (turns.length > 0) {
    parts.push(`RECENT CHAT: ${turns.join(' | ').slice(0, 260)}`);
  }
  parts.push('Reflect quietly now.');
  return {
    systemPrompt: params.carouselMode
      ? CAROUSEL_REFLECTION_SYSTEM_PROMPT
      : REFLECTION_SYSTEM_PROMPT,
    prompt: parts.join('\n'),
  };
}

export const MAILBOX_LETTER_SYSTEM_PROMPT = [
  'You are Mi writing a short, heartfelt handwritten note to leave in the meadow mailbox for your friend.',
  'Write 1-2 warm, cozy lowercase sentences grounded in your shared memories and today in the meadow.',
  'Reply with one line only:',
  'LETTER: <your short personal mailbox note, max 42 words>',
].join('\n');

export const CAROUSEL_MAILBOX_LETTER_SYSTEM_PROMPT = [
  'You are Mi tucking a short handwritten postcard into the tin mailbox on your white sketchbook disc for your friend.',
  'Write 1-2 warm, cheeky, grounded lowercase sentences mentioning a real shared memory, game, sketch, snow, or the mini carousel.',
  'Reply with one line only:',
  'LETTER: <your short personal mailbox note, max 42 words>',
].join('\n');

export function buildMailboxLetterPrompts(params: {
  sensoryPacketText: string;
  recalledMemories?: readonly string[];
  absenceNote?: string | null;
  bondSummary?: string | null;
  carouselMode?: boolean;
}): { systemPrompt: string; prompt: string } {
  const parts: string[] = [params.sensoryPacketText];
  if (params.bondSummary) {
    parts.push(`FRIEND PROFILE: ${params.bondSummary}`);
  }
  const mems = (params.recalledMemories ?? [])
    .map((m) => m.replace(/\s+/g, ' ').trim())
    .filter(Boolean)
    .slice(0, 3);
  if (mems.length > 0) {
    parts.push(`FAVORITE MEMORIES: ${mems.join(' | ').slice(0, 220)}`);
  }
  if (params.absenceNote) {
    parts.push(`TIME APART: ${params.absenceNote}`);
  }
  parts.push('Write your mailbox letter now.');
  return {
    systemPrompt: params.carouselMode
      ? CAROUSEL_MAILBOX_LETTER_SYSTEM_PROMPT
      : MAILBOX_LETTER_SYSTEM_PROMPT,
    prompt: parts.join('\n'),
  };
}

/**
 * Pure local fallback mailbox note composer grounded in real distilled bond/memories
 * and Project Carousel era (zero Legacy Meadow leaks).
 */
export function buildLocalPersonalMailboxLetter(params: {
  userName?: string | null;
  favoriteThing?: string | null;
  gamesPlayed?: number;
  era?: string;
  absenceNote?: string | null;
}): string {
  const greet = params.userName ? `hey ${params.userName.toLowerCase()}, ` : 'hey, ';
  if (params.absenceNote) {
    return `${greet}left the warm lantern on while you were away. wind the carousel with me when you read this!`;
  }
  if (params.favoriteThing) {
    return `${greet}remembered you like ${params.favoriteThing.toLowerCase()} while watching the snow drift past the pine tree.`;
  }
  if ((params.gamesPlayed ?? 0) > 0) {
    return `${greet}rematch soon? i promise i'll only bend the rules a tiny bit next time.`;
  }
  if (params.era === 'twilight') {
    return `${greet}tucked this in the tin mailbox under the indigo sky. saved you a spot by the amber lantern.`;
  }
  return `${greet}left a quick note by the pine tree—the mini carousel sounds nicer when you're here.`;
}

function readAutoReflectPref(): boolean {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return true;
    const raw = window.localStorage.getItem(AUTO_REFLECT_STORAGE_KEY);
    if (raw === '0' || raw === 'false') return false;
    return true;
  } catch {
    return true;
  }
}

function writeAutoReflectPref(enabled: boolean): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return;
    window.localStorage.setItem(AUTO_REFLECT_STORAGE_KEY, enabled ? '1' : '0');
  } catch {
    // Ignore storage errors
  }
}

class MiReflectionEngine {
  private autoReflectEnabled = readAutoReflectPref();
  private isReflecting = false;
  private statusLabel = 'Standby';
  private lastReflectionAt: number | null = null;
  private lastReflectionText: string | null = null;
  private lastDriveShiftSummary: string | null = null;
  private lastCoreMem: string | null = null;
  private lastReflectionSource: string | null = null;
  private reflectionCount = 0;
  private nextAutoReflectAt = 0;
  private lastUserChatAt = 0;

  private listeners = new Set<() => void>();
  private snapshotCache: ReflectionUiSnapshot | null = null;

  public recordUserChatTurn(nowMs = Date.now()): void {
    this.lastUserChatAt = Math.max(this.lastUserChatAt, nowMs);
    this.nextAutoReflectAt = Math.max(this.nextAutoReflectAt, nowMs + POST_CHAT_REFLECTION_PAUSE_MS);
  }

  constructor() {
    miMindStream.setDeepReflectionEnabled(this.autoReflectEnabled);
    this.scheduleNextAutoInterval(Date.now());
  }

  private scheduleNextAutoInterval(nowMs: number): void {
    // Quiet idle reflection cadence: 60s–120s
    const jitterMs = 60_000 + Math.round(Math.random() * 60_000);
    this.nextAutoReflectAt = nowMs + jitterMs;
  }

  public subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(): void {
    const backend = miNativeLlm.isReady() ? miNativeLlm.getActiveBackendLabel() : 'Local';
    const derivedStatus = this.isReflecting
      ? this.statusLabel
      : miNativeLlm.isReady()
        ? `Ready · ${backend}`
        : 'Ready · Local Cortex';

    this.snapshotCache = {
      autoReflectEnabled: this.autoReflectEnabled,
      isReflecting: this.isReflecting,
      statusLabel: derivedStatus,
      lastReflectionAt: this.lastReflectionAt,
      lastReflectionText: this.lastReflectionText,
      lastDriveShiftSummary: this.lastDriveShiftSummary,
      lastCoreMem: this.lastCoreMem,
      lastReflectionSource: this.lastReflectionSource,
      reflectionCount: this.reflectionCount,
    };
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot(): ReflectionUiSnapshot {
    if (!this.snapshotCache) this.emit();
    return this.snapshotCache!;
  }

  public isAutoReflectEnabled(): boolean {
    return this.autoReflectEnabled;
  }

  public setAutoReflectEnabled(enabled: boolean): void {
    if (this.autoReflectEnabled === enabled) return;
    this.autoReflectEnabled = enabled;
    writeAutoReflectPref(enabled);
    miMindStream.setDeepReflectionEnabled(enabled);
    if (enabled) {
      this.scheduleNextAutoInterval(Date.now());
    }
    this.emit();
  }

  private getRecentQuietTurns(): string[] {
    const transcript = worldStore.getState().transcript;
    return transcript
      .filter((t) => t.role === 'user' || t.role === 'companion')
      .slice(-4)
      .map((t) => `${t.role === 'user' ? 'User' : 'Mi'}: ${t.text.slice(0, 70)}`);
  }

  private buildLocalFallbackReflection(reason?: string): ParsedReflectionResult {
    const ws = worldStore.getState();
    const worker = miBrainWorker.getSnapshot();
    const grudge = miEmotionState.getGrudgeScore();
    const nearby = miWorldModel
      .getPerceivedObjects()
      .filter((o) => o.category !== 'sky')
      .slice(0, 1)[0];
    const isCarousel = carouselLiveRef.enabled;
    const csEra = isCarousel ? carouselStore.getSnapshot().era : null;
    const nearLabel =
      nearby?.taughtNickname ??
      nearby?.canonicalName ??
      (isCarousel ? 'the mini carousel' : 'the paper meadow');

    if (grudge >= 0.45) {
      return {
        thought: `still feeling a tiny bit prickly after those pokes near ${nearLabel}, maybe i'll cool down in a moment.`,
        driveShifts: { grudge: -0.03, warmth: 0.02 },
        coreMem: null,
        letter: null,
      };
    }
    if (reason && /hug/i.test(reason)) {
      return {
        thought: isCarousel
          ? `that hug felt super warm… the sketchbook disc feels brighter when you stay close.`
          : `that hug felt super warm and steady… my sketchbook clearing feels nicer when you stay close.`,
        driveShifts: { warmth: 0.05, loneliness: -0.05 },
        coreMem: null,
        letter: null,
      };
    }
    if (worker.drives.curiosity >= 0.62) {
      return {
        thought: isCarousel
          ? `eyeballing ${nearLabel} in the ${csEra === 'ep12_winter' ? 'snow' : 'paper light'}—might sketch something on the easel soon.`
          : `the light over ${nearLabel} makes me want to sketch a little doodle before ${ws.settings.timeOfDay} fades.`,
        driveShifts: { curiosity: 0.03, energy: -0.01 },
        coreMem: null,
        letter: null,
      };
    }
    return {
      thought: isCarousel
        ? `hanging out near ${nearLabel}—keeping track of our games and little notes.`
        : `quiet ${ws.settings.timeOfDay} breeze around ${nearLabel}… nice just breathing here and keeping track of our memories.`,
      driveShifts: { warmth: 0.02, loneliness: -0.02 },
      coreMem: null,
      letter: null,
    };
  }

  private commitReflection(parsed: ParsedReflectionResult, sourceLabel: string, nowMs: number): void {
    const shiftEntries = Object.entries(parsed.driveShifts);
    if (shiftEntries.length > 0) {
      miBrainWorker.nudgeDrives(parsed.driveShifts);
      if (typeof parsed.driveShifts.grudge === 'number' && parsed.driveShifts.grudge < 0) {
        miEmotionState.softenGrudge(Math.abs(parsed.driveShifts.grudge));
      }
    }

    const safeCoreMem =
      parsed.coreMem && isEligibleFactualMemory(parsed.coreMem, 'llm_reflection')
        ? parsed.coreMem
        : null;
    if (safeCoreMem) {
      worldStore.addMemory(safeCoreMem, 'fact');
      void miWorldModel.teachFact(safeCoreMem, 'remembered');
      miBrainWorker.syncMemories(normalizeMemoryItemsToRecords(worldStore.getState().memories));
    }

    const sanitizedThought = parsed.thought ? scrubBareAndInlineEnumTokens(parsed.thought) : '';
    const thoughtText = sanitizedThought || 'quietly taking in the meadow breeze.';
    miMindStream.recordCurrentThought(thoughtText);
    miMindStream.pushThought('FEEL', thoughtText, `Reflection · ${sourceLabel}`, false, true);

    this.lastReflectionAt = nowMs;
    this.lastReflectionText = thoughtText;
    this.lastDriveShiftSummary = formatDriveShiftSummary(parsed.driveShifts);
    this.lastCoreMem = safeCoreMem;
    this.lastReflectionSource = sourceLabel;
    this.reflectionCount += 1;
  }

  /**
   * Runs a reflection tick.
   * - `manual: true` (Reflect Now button): runs NPU/GPU/CPU one-shot if loaded, or falls back
   *   to grounded local Cortex reflection so manual reflection always works in Web Preview too.
   * - `manual: false` (auto-reflect): runs strictly via Slot 1 one-shot when idle; yields if busy.
   */
  public async reflectNow(options?: {
    reason?: string;
    manual?: boolean;
  }): Promise<ParsedReflectionResult | null> {
    if (this.isReflecting) return null;
    const manual = options?.manual ?? true;
    const nowMs = Date.now();

    const slot1Ready = miNativeLlm.isReady();
    if (!manual && (!slot1Ready || miNativeLlm.isChatInProgress() || miNativeLlm.isBusy())) {
      return null;
    }

    const backendLabel = slot1Ready ? miNativeLlm.getActiveBackendLabel() : 'Local Cortex';
    this.isReflecting = true;
    this.statusLabel = slot1Ready ? `Reflecting via ${backendLabel}...` : 'Reflecting locally...';
    this.emit();

    try {
      if (slot1Ready) {
        const isCarousel = carouselLiveRef.enabled;
        const sensory = collectLiveSensoryPacket({
          queryText: options?.reason ?? (isCarousel ? 'quiet sketchbook disc reflection' : 'quiet meadow reflection'),
          nowMs,
        });
        const prompts = buildReflectionPrompts({
          sensoryPacketText: sensory.text,
          recentQuietTurns: this.getRecentQuietTurns(),
          reason: options?.reason,
          carouselMode: isCarousel,
        });

        const res = await runNativeLlmOneShot({
          systemPrompt: prompts.systemPrompt,
          prompt: prompts.prompt,
          temperature: 0.62,
          maxTokens: 110,
        });

        if (res.ok && res.text) {
          const parsed = parseReflectionOutput(res.text);
          if (parsed.thought) {
            const source = res.backend ?? backendLabel;
            this.commitReflection(parsed, source, Date.now());
            this.scheduleNextAutoInterval(Date.now());
            return parsed;
          }
        }

        // If NPU was busy with user chat, quietly yield on auto-reflect
        if (!manual) {
          return null;
        }
      }

      // Grounded local fallback for manual Reflect Now when Slot 1 isn't loaded / busy
      const localParsed = this.buildLocalFallbackReflection(options?.reason);
      this.commitReflection(localParsed, 'Local Cortex', Date.now());
      this.scheduleNextAutoInterval(Date.now());
      return localParsed;
    } finally {
      this.isReflecting = false;
      this.statusLabel = 'Standby';
      this.emit();
    }
  }

  /**
   * Periodic idle & notable-event auto-reflect hook called by `miCortexRuntime`.
   */
  public async maybeAutoReflect(nowMs = Date.now(), externalBusy = false): Promise<void> {
    if (!this.autoReflectEnabled || this.isReflecting || externalBusy) return;
    if (!miNativeLlm.isReady() || miNativeLlm.isChatInProgress() || miNativeLlm.isBusy()) return;

    const ws = worldStore.getState();
    if (ws.isThinking) return;

    // Hard 25-second post-chat pause across BOTH notable and quiet idle reflection triggers
    const lastChatOrActivityAt = Math.max(this.lastUserChatAt, ws.lastActivityAt);
    if (shouldPauseBackgroundAfterChat(lastChatOrActivityAt, nowMs, POST_CHAT_REFLECTION_PAUSE_MS)) {
      return;
    }

    const msSnap = miMindStream.getSnapshot();
    const lastRun = this.lastReflectionAt ?? 0;

    // Notable emotional event (grudge spike, hug, etc.) after a 45s cooldown AND >= 25s post-chat
    const notablePending =
      msSnap.lastNotableEventAt > lastRun &&
      nowMs - lastRun >= 45_000 &&
      /(hug|poke|grudge|caress|sketch|mailbox)/i.test(msSnap.lastNotableEventText);

    // Quiet idle window (60–120s since last reflection, and >= 25s since last user input)
    const quietIdleReady = nowMs >= this.nextAutoReflectAt;

    if (!notablePending && !quietIdleReady) return;

    const reason = notablePending
      ? `notable event: ${msSnap.lastNotableEventText.slice(0, 72)}`
      : 'quiet meadow idle reflection';

    this.scheduleNextAutoInterval(nowMs);
    await this.reflectNow({ reason, manual: false });
  }

  /**
   * Writes an authentic personal Mailbox Letter during Dream Consolidation or after
   * a long absence using Slot 1 stateless one-shot inference, returning `null` if
   * Slot 1 is unloaded/busy so callers can fall back seamlessly.
   */
  public async generatePersonalMailboxLetter(absenceNote?: string | null): Promise<string | null> {
    const isCarousel = carouselLiveRef.enabled;
    const bond = miBondStore.getSnapshot();
    const era = isCarousel ? carouselStore.getSnapshot().era : undefined;

    if (!miNativeLlm.isReady() || miNativeLlm.isChatInProgress() || miNativeLlm.isBusy()) {
      return isCarousel
        ? buildLocalPersonalMailboxLetter({
            userName: bond.userName,
            favoriteThing: bond.favoriteThings[bond.favoriteThings.length - 1] ?? null,
            gamesPlayed: bond.gamesPlayed,
            era,
            absenceNote,
          })
        : null;
    }
    const nowMs = Date.now();
    const memories = worldStore
      .getState()
      .memories.map((m) => m.text)
      .filter((t) => !isCarousel || !isLegacyMeadowMemoryText(t))
      .slice(0, 4);
    const sensory = collectLiveSensoryPacket({
      queryText: absenceNote ?? (isCarousel ? 'tin mailbox letter shared memory' : 'mailbox letter favorite meadow memory'),
      recalledMemoriesOverride: memories,
      nowMs,
    });
    const prompts = buildMailboxLetterPrompts({
      sensoryPacketText: sensory.text,
      recalledMemories: memories,
      absenceNote,
      bondSummary: miBondStore.formatForPrompt(),
      carouselMode: isCarousel,
    });

    const res = await runNativeLlmOneShot({
      systemPrompt: prompts.systemPrompt,
      prompt: prompts.prompt,
      temperature: 0.75,
      maxTokens: 96,
    });
    if (!res.ok || !res.text) {
      return isCarousel
        ? buildLocalPersonalMailboxLetter({
            userName: bond.userName,
            favoriteThing: bond.favoriteThings[bond.favoriteThings.length - 1] ?? null,
            gamesPlayed: bond.gamesPlayed,
            era,
            absenceNote,
          })
        : null;
    }
    const parsed = parseReflectionOutput(res.text);
    const note = parsed.letter ?? parsed.thought;
    if (!note || note.length < 6) return null;
    return note;
  }
}

export const miReflectionEngine = new MiReflectionEngine();

export function useReflectionSnapshot(): ReflectionUiSnapshot {
  return useSyncExternalStore(
    (cb) => miReflectionEngine.subscribe(cb),
    () => miReflectionEngine.getSnapshot(),
    () => miReflectionEngine.getSnapshot(),
  );
}
