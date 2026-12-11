import type { CompanionResponse } from '../types';
import { worldStore } from '../store/worldStore';
import { miBrainRuntime } from '../brain/miBrainRuntime';
import { miWorldModel } from '../brain/miWorldModel';
import { onnxSenses } from '../brain/onnxSenses';
import { FALLBACK_ERROR_PHRASES, parseCompanionResponse } from './actionSchema';

export interface CompanionTurnResult {
  ok: boolean;
  response: CompanionResponse;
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
 * Requests Mi's next choreographed Cloud Gemini turn via `/api/companion`,
 * attaching Mi's live `[MI NEURAL BODY & LEARNED STATE]` somatic bridge block.
 */
export async function requestCompanionTurn(
  userInput: string,
  signal?: AbortSignal,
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
            text: '...offline right now, but i can still feel you tapping and playing.',
            emotion: 'curious',
          },
        ],
      },
    };
  }

  const state = worldStore.getState();
  const s = state.settings;
  const recentEvents = worldStore.consumeRecentEvents();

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

  const worldState = {
    companionPosition: {
      x: Number(worldStore.anim.position[0].toFixed(2)),
      z: Number(worldStore.anim.position[2].toFixed(2)),
      isSitting: worldStore.anim.isSitting,
      isNapping: worldStore.anim.isNapping,
    },
    mood: state.mood,
    timeOfDay: s.timeOfDay,
    circadianHour: Number(worldStore.anim.circadianHour.toFixed(2)),
    weather: s.weather,
    wearHat: s.wearHat,
    hairColor: s.hairColor,
    outfitTheme: s.outfitTheme,
    gardenBloomLevel: state.gardenBloomLevel,
    lanternBoosted: state.lanternBoosted,
    mailboxOpen: state.mailboxOpen,
    mailboxLetterCount: state.mailboxLetters.length,
    latestMailboxNote:
      state.mailboxLetters[state.mailboxLetters.length - 1] ?? null,
    activeCanvas: state.activeCanvas,
    floorHasInk: Boolean(floorSnap?.hasInk),
    easelHasInk: Boolean(easelSnap?.hasInk),
    worldInventory: {
      propsCount: state.props.length,
      mailboxLetters: state.mailboxLetters.length,
      landmarks: [
        'easel',
        'floor canvas',
        'bench',
        'mailbox',
        'ink tree with wind chime',
        'gooseneck streetlamp',
        'rain puddle with paper boat',
        'potted sprout',
        'stacked notebooks with pencil',
        'crooked horizon fence',
        'sketchy ink sun and crescent moon',
      ],
    },
    props: state.props.map((p) => ({
      id: p.id,
      kind: p.kind,
      name: p.name,
      position: p.position.map((v) => Number(v.toFixed(2))),
      active: p.active,
      colored: p.colorBloom > 0.5,
      ...(p.diceValue ? { diceValue: p.diceValue } : {}),
      ...(p.noteText ? { noteText: p.noteText } : {}),
    })),
    recentUserActions: recentEvents,
  };

  const historySlice = Math.max(6, Math.min(24, s.historyWindow));
  const memoriesList = state.memories.map((m) => `[${m.kind}] ${m.text}`);
  const historyList = state.transcript
    .filter(
      (t) =>
        t.role !== 'companion' ||
        !FALLBACK_ERROR_PHRASES.some((phrase) => t.text.startsWith(phrase)),
    )
    .slice(-historySlice)
    .map((t) => ({
      role: t.role,
      text: t.actionSummary ? `${t.text} [action taken: ${t.actionSummary}]` : t.text,
    }));

  const effectiveAiStudioModel = s.customAiStudioModel.trim() || s.model;
  const queryVec = userInput.trim()
    ? (await onnxSenses.embedText(userInput)).vector
    : undefined;
  const somaticContext = [
    miBrainRuntime.buildSomaticContextBlock(),
    miWorldModel.buildGroundedContext(queryVec),
  ].join('\n\n');

  const payload = {
    model: effectiveAiStudioModel,
    thinkingLevel: s.thinkingLevel,
    mischiefLevel: s.mischiefLevel,
    dialogueStyle: s.dialogueStyle,
    customPersonaNote: s.customPersonaNote,
    userInput,
    somaticContext,
    worldState,
    memories: memoriesList,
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
                  ? '...my thoughts are offline. (check settings > secrets.)'
                  : '...lost my train of thought. try again?',
              emotion: 'confused',
            },
          ],
        },
      };
    }

    cachedProviderStatus = { checkedAt: Date.now(), hasGeminiKey: true };
    worldStore.clearCanvasDirtyFlags();
    return {
      ok: true,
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
