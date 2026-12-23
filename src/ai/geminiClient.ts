import type { CompanionResponse } from '../types';
import { worldStore } from '../store/worldStore';
import { miWorldModel } from '../brain/miWorldModel';
import { miFirstPersonVision } from '../brain/miFirstPersonVision';
import { miActiveInference } from '../brain/miActiveInference';
import { formatTopMemoriesForHeader } from '../brain/miMemoryUtils';
import { miWorkingMemory } from '../brain/miWorkingMemory';
import { onnxSenses } from '../brain/onnxSenses';
import {
  cognitivePacketToExecutionPlan,
  formatPacketToCompactJson,
  parseCognitiveJsonPacket,
  stripDynamicStateHeader,
  type CognitivePacket,
  type DynamicStateHeaderInput,
} from '../brain/cognitiveJsonSchema';
import type { VoiceChatMessage } from '../brain/voicePromptAndParser';
import { FALLBACK_ERROR_PHRASES, parseCompanionResponse } from './actionSchema';

export interface CompanionDistillationTurn {
  sourceModel: string;
  messages: VoiceChatMessage[];
  compactAssistantJson: string;
  packet: CognitivePacket;
}

export interface CompanionTurnResult {
  ok: boolean;
  response: CompanionResponse;
  packet?: CognitivePacket;
  silentActionStageLine?: string | null;
  sourceModel?: string;
  distillationTurn?: CompanionDistillationTurn;
  errorMessage?: string;
}

export interface ServerProviderStatus {
  ok: boolean;
  hasGeminiKey: boolean;
}

const PROVIDER_STATUS_TTL_MS = 60_000;
let cachedProviderStatus: { checkedAt: number; hasGeminiKey: boolean } | null = null;

/** Fetches server-side Gemini API configuration availability without ever exposing secrets */
export async function fetchProviderStatus(): Promise<ServerProviderStatus> {
  if (typeof navigator !== 'undefined' && !navigator.onLine) {
    return { ok: false, hasGeminiKey: false };
  }
  try {
    const res = await fetch('/api/health');
    if (!res.ok) {
      cachedProviderStatus = { checkedAt: Date.now(), hasGeminiKey: false };
      return { ok: false, hasGeminiKey: false };
    }
    const data = (await res.json()) as Partial<ServerProviderStatus>;
    const hasGeminiKey = Boolean(data.hasGeminiKey);
    cachedProviderStatus = { checkedAt: Date.now(), hasGeminiKey };
    return {
      ok: Boolean(data.ok),
      hasGeminiKey,
    };
  } catch {
    cachedProviderStatus = { checkedAt: Date.now(), hasGeminiKey: false };
    return { ok: false, hasGeminiKey: false };
  }
}

/**
 * Returns whether a valid Gemini Cloud API key is currently configured on the server
 * using a short-lived cache so offline / APK builds route immediately to local voice tiers.
 */
export async function hasValidGeminiApiKey(): Promise<boolean> {
  if (typeof navigator !== 'undefined' && navigator.onLine === false) {
    return false;
  }
  if (
    cachedProviderStatus &&
    Date.now() - cachedProviderStatus.checkedAt < PROVIDER_STATUS_TTL_MS
  ) {
    return cachedProviderStatus.hasGeminiKey;
  }
  const status = await fetchProviderStatus();
  return status.hasGeminiKey;
}

/**
 * Requests Mi's next Cloud Gemini turn via `/api/companion` using the EXACT static
 * Yumi system prompt + 1-line `[Right now: ...]` current-turn header + compact JSON schema,
 * returning both the executable `CompanionResponse` and distillation-ready JSONL messages.
 */
export async function requestCompanionTurn(
  userInput: string,
  signal?: AbortSignal,
  options?: {
    returnNote?: string | null;
    emotionContext?: string | null;
    freshSpatialNote?: string | null;
  },
): Promise<CompanionTurnResult> {
  if (typeof navigator !== 'undefined' && !navigator.onLine) {
    return {
      ok: false,
      errorMessage: 'Offline mode — Mi’s neural brain is active; Cloud Gemini reconnects when online.',
      response: {
        mood: 'curious',
        steps: [
          { type: 'emote', emotion: 'curious', gesture: 'tilt' },
          {
            type: 'speak',
            text: '...offline right now. still here though.',
            emotion: 'curious',
          },
        ],
      },
    };
  }

  const state = worldStore.getState();
  const s = state.settings;
  const recentPhysicalEvents = worldStore.consumeRecentEvents().slice(-3);

  const floorSnap = s.visionEnabled
    ? worldStore.canvases.floor?.getSnapshotWithGrid()
    : undefined;
  const easelSnap = s.visionEnabled
    ? worldStore.canvases.easel?.getSnapshotWithGrid()
    : undefined;

  const includeFloor =
    s.visionEnabled &&
    Boolean(floorSnap?.hasInk) &&
    (state.canvasDirtySinceTurn.floor ||
      state.activeCanvas === 'floor' ||
      /draw|floor|grid|tic|tac|toe|game|sketch|look/i.test(userInput));

  const includeEasel =
    s.visionEnabled &&
    Boolean(easelSnap?.hasInk) &&
    (state.canvasDirtySinceTurn.easel ||
      state.activeCanvas === 'easel' ||
      /easel|paint|portrait|hangman|pictionary|guess|look/i.test(userInput));

  const queryVec = userInput.trim()
    ? (await onnxSenses.embedText(userInput, { purpose: 'query' })).vector
    : undefined;

  const nearby = miWorldModel
    .getPerceivedObjects()
    .filter((o) => o.category !== 'sky')
    .slice(0, 2);
  const nearSummary =
    nearby.length > 0
      ? nearby
          .map((o) => o.taughtNickname || o.canonicalName)
          .join(', ')
      : 'clearing';

  const visionSnap = miFirstPersonVision.getSnapshot();
  const topSee =
    visionSnap.clipInterpretations[0]?.label ||
    miWorldModel.getDrawingPerception(state.lastActiveCanvas === 'easel' ? 'easel' : 'floor')?.label ||
    null;

  const recalledMem = queryVec
    ? miWorldModel.retrieveRelevantMemories(queryVec, 1, 0.55)[0]?.memory ?? null
    : null;
  const topMemories = formatTopMemoriesForHeader(
    state.memories,
    userInput,
    recalledMem?.label || recalledMem?.text || null,
    3,
  );
  const surpriseSnap = miActiveInference.getSnapshot();

  const extraNotes: string[] = [];
  if (options?.freshSpatialNote) {
    extraNotes.push(options.freshSpatialNote);
  }
  if (recentPhysicalEvents.length > 0) {
    extraNotes.push(
      `Just happened: ${recentPhysicalEvents
        .map((e) => e.replace(/^\[|\]$/g, '').trim())
        .join('; ')}`,
    );
  }
  const combinedSees = [topSee, ...extraNotes].filter(Boolean).join(' | ') || null;

  const dynamicHeader: DynamicStateHeaderInput = {
    near: nearSummary,
    mood: state.mood,
    sees: combinedSees,
    recalled: topMemories,
    surprisePct: surpriseSnap.currentSurprisePct,
    changeDelta: miActiveInference.getActiveChangeDelta(),
    workingMemory: miWorkingMemory.formatForHeader(),
    returnNote: options?.returnNote ?? null,
    emotionContext: options?.emotionContext ?? null,
  };

  // Up to 3 clean prior turns (strip any [Right now:] headers from older turns)
  const historyList = state.transcript
    .filter(
      (t) =>
        (t.role === 'user' || t.role === 'companion') &&
        (t.role !== 'companion' ||
          !FALLBACK_ERROR_PHRASES.some((phrase) => t.text.startsWith(phrase))),
    )
    .slice(-6)
    .map((t) => ({
      role: t.role === 'user' ? 'user' : 'assistant',
      text: t.role === 'user' ? stripDynamicStateHeader(t.text) : t.text,
    }));

  const effectiveAiStudioModel = s.customAiStudioModel.trim() || s.model;

  const payload = {
    model: effectiveAiStudioModel,
    thinkingLevel: s.thinkingLevel,
    userInput,
    dynamicHeader,
    history: historyList,
    floorSnapshot: includeFloor ? floorSnap?.dataUrl : undefined,
    easelSnapshot: includeEasel ? easelSnap?.dataUrl : undefined,
  };

  try {
    const res = await fetch('/api/companion', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });

    const data = (await res.json().catch(() => ({}))) as {
      raw?: string;
      model?: string;
      messages?: VoiceChatMessage[];
      error?: string;
      code?: string;
    };

    if (!res.ok || !data.raw) {
      if (data.code === 'MISSING_API_KEY') {
        cachedProviderStatus = { checkedAt: Date.now(), hasGeminiKey: false };
      }
      const errMsg = data.error || `Server error (${res.status})`;
      return {
        ok: false,
        errorMessage: errMsg,
        response: {
          mood: 'confused',
          steps: [
            { type: 'emote', emotion: 'confused', gesture: 'tilt' },
            {
              type: 'speak',
              text:
                data.code === 'MISSING_API_KEY'
                  ? '...my thoughts are offline. check settings.'
                  : '...lost my train of thought. try again?',
              emotion: 'confused',
            },
          ],
        },
      };
    }

    cachedProviderStatus = { checkedAt: Date.now(), hasGeminiKey: true };
    worldStore.clearCanvasDirtyFlags();

    const sourceModel = data.model || effectiveAiStudioModel;
    const compactPacket = parseCognitiveJsonPacket(data.raw);
    if (compactPacket) {
      const plan = cognitivePacketToExecutionPlan(compactPacket, {
        allowWorldActions: true,
      });
      const steps = [...plan.stepsBeforeSpeak];
      if (plan.windCarousel) {
        worldStore.windCarousel('companion');
      }
      if (plan.playBall) {
        const existingBall = worldStore.getState().props.find((p) => p.kind === 'ball');
        steps.push(
          existingBall
            ? { type: 'interact_prop', propId: existingBall.id, interaction: 'kick' }
            : { type: 'spawn_prop', propKind: 'ball' },
        );
      }
      if (plan.gesture !== 'none') {
        steps.push({ type: 'emote', emotion: plan.mood, gesture: plan.gesture });
      }
      if (plan.reply) {
        steps.push({ type: 'speak', text: plan.reply, emotion: plan.mood });
      }

      const compactJson = formatPacketToCompactJson(compactPacket);
      const distillationMessages: VoiceChatMessage[] = Array.isArray(data.messages)
        ? [...data.messages, { role: 'assistant', content: compactJson }]
        : [];

      return {
        ok: true,
        packet: compactPacket,
        silentActionStageLine: plan.silentActionStageLine,
        sourceModel,
        distillationTurn:
          distillationMessages.length >= 3
            ? {
                sourceModel,
                messages: distillationMessages,
                compactAssistantJson: compactJson,
                packet: compactPacket,
              }
            : undefined,
        response: {
          mood: plan.mood,
          steps,
          ...(plan.memoryToAdd || plan.diaryNoteToAdd
            ? {
                memoryUpdate: {
                  ...(plan.memoryToAdd ? { addFact: plan.memoryToAdd } : {}),
                  ...(plan.diaryNoteToAdd ? { diaryEntry: plan.diaryNoteToAdd } : {}),
                },
              }
            : {}),
        },
      };
    }

    return {
      ok: true,
      sourceModel,
      response: parseCompanionResponse(data.raw),
    };
  } catch (err) {
    if ((err as Error)?.name === 'AbortError') {
      throw err;
    }
    const msg = err instanceof Error ? err.message : 'Network error';
    return {
      ok: false,
      errorMessage: msg,
      response: {
        mood: 'sleepy',
        steps: [
          { type: 'emote', emotion: 'sleepy', gesture: 'shrug' },
          {
            type: 'speak',
            text: '...signal blinked out. still here though.',
            emotion: 'sleepy',
          },
        ],
      },
    };
  }
}
