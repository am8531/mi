/**
 * Lightweight Working Memory Scratchpad for Mi.
 * Maintains a compact, live short-term state updated cleanly on every user turn
 * and injected concisely into the per-turn `[Right now: ...]` dynamic header.
 */

import { useSyncExternalStore } from 'react';

export interface AutoDoodleMemory {
  label: string;
  canvas: 'easel' | 'floor';
  at: number;
}

export interface WorkingMemoryState {
  userName: string | null;
  activeGame: string | null;
  recentTopic: string | null;
  unresolvedPromise: string | null;
  lastUserMood: string | null;
  lastAutoDoodle: AutoDoodleMemory | null;
  updatedAt: number;
}

export function createInitialWorkingMemory(): WorkingMemoryState {
  return {
    userName: null,
    activeGame: null,
    recentTopic: null,
    unresolvedPromise: null,
    lastUserMood: null,
    lastAutoDoodle: null,
    updatedAt: 0,
  };
}

const NOT_A_NAME = new Set([
  'here',
  'back',
  'fine',
  'good',
  'okay',
  'ok',
  'tired',
  'sad',
  'happy',
  'bored',
  'sorry',
  'done',
  'ready',
  'hungry',
  'sleepy',
  'sick',
  'busy',
  'cold',
  'warm',
  'lost',
  'confused',
  'just',
  'going',
  'gonna',
  'drawing',
  'playing',
  'looking',
  'not',
  'so',
  'very',
  'really',
]);

const GREETING_ONLY_RE =
  /^(?:hi+|hey+|hello+|yo+|sup|hm+|hmm+|ok+|okay|yeah|yep|yup|no+|nope|lol|haha+|thanks?|ty)[!.,?\s]*$/i;

function extractUserName(text: string): string | null {
  const m =
    text.match(/\b(?:my name is|call me|i go by)\s+([a-z][a-z'-]{1,18})\b/i) ??
    text.match(/\bi(?:'m| am)\s+([A-Z][a-z'-]{1,18})\b/);
  if (!m) return null;
  const candidate = m[1].trim();
  if (!candidate || NOT_A_NAME.has(candidate.toLowerCase())) return null;
  return candidate.charAt(0).toUpperCase() + candidate.slice(1).toLowerCase();
}

function detectActiveGame(text: string, prevGame: string | null): string | null {
  const lower = text.toLowerCase();
  if (/\b(stop|done|quit|end|finished|no more)\s+(?:playing|the game|game)\b/.test(lower)) {
    return null;
  }
  if (/\b(tic[\s-]?tac[\s-]?toe|noughts and crosses|xo game)\b/.test(lower)) {
    return 'tic-tac-toe';
  }
  if (/\bhangman\b/.test(lower)) {
    return 'hangman';
  }
  if (/\b(20\s*questions|twenty\s*questions|question\s+game|word\s+in\s+(?:my\s+)?mind|guess\s+(?:the\s+|my\s+)?word)\b/.test(lower)) {
    return '20 questions';
  }
  if (/\b(pictionary|guessing game|guess what i drew|guess my drawing)\b/.test(lower)) {
    return 'guessing game';
  }
  if (/\b(play catch|kick the ball|roll the ball|ball game)\b/.test(lower)) {
    return 'ball';
  }
  if (/\b(hide and seek)\b/.test(lower)) {
    return 'hide and seek';
  }
  return prevGame;
}

function detectUserMood(text: string, hint?: string | null): string | null {
  const lower = text.toLowerCase();
  if (/\b(tired|exhausted|sleepy|drained|long day|worn out)\b/.test(lower)) return 'tired';
  if (/\b(sad|lonely|down|upset|crying|miss you|rough day|bad day|stressed|anxious)\b/.test(lower)) {
    return 'low';
  }
  if (/\b(angry|annoyed|mad|frustrated|ugh)\b/.test(lower)) return 'frustrated';
  if (/\b(bored|nothing to do)\b/.test(lower)) return 'bored';
  if (/\b(happy|excited|yay|awesome|great day|love this|so fun|glad)\b/.test(lower)) {
    return 'warm';
  }
  if (hint === 'praise') return 'warm';
  if (hint === 'scold') return 'strict';
  if (hint === 'sad') return 'low';
  return null;
}

function detectUnresolvedPromise(text: string, prevPromise: string | null): string | null {
  const lower = text.toLowerCase();
  // Resolve previous promise if user returned or completed it
  if (
    prevPromise &&
    /\b(i'?m back|back now|returned|here it is|finished|done drawing|all done|never mind|nevermind)\b/.test(
      lower,
    )
  ) {
    return null;
  }
  if (/\b(brb|be right back|wait here|stay right here|hold on|one sec)\b/.test(lower)) {
    return 'user coming right back';
  }
  const drawPromise = text.match(/\b(?:i(?:'ll| will) draw|gonna draw)\s+([^.!?\n]{2,28})/i);
  if (drawPromise) {
    return `draw ${drawPromise[1].trim().toLowerCase()}`;
  }
  const laterPromise = text.match(/\b(?:later|next|soon)[\s,]*(?:let'?s|we can|i'?ll)\s+([^.!?\n]{3,28})/i);
  if (laterPromise) {
    return laterPromise[1].trim().toLowerCase();
  }
  const rememberPromise = text.match(/\bremember to\s+([^.!?\n]{3,28})/i);
  if (rememberPromise) {
    return rememberPromise[1].trim().toLowerCase();
  }
  return prevPromise;
}

function extractRecentTopic(text: string, prevTopic: string | null): string | null {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (!clean || GREETING_ONLY_RE.test(clean) || clean.length < 4) {
    return prevTopic;
  }
  // Strip polite framing prefixes so topic stays crisp
  const stripped = clean
    .replace(/^(?:hey|hi|hello|mi|can you|could you|please|do you|what do you think about)\s+/i, '')
    .replace(/[?!.]+$/g, '')
    .trim();
  if (!stripped || stripped.length < 3) return prevTopic;
  return stripped.slice(0, 36).toLowerCase();
}

export function updateWorkingMemoryFromTurn(
  prev: WorkingMemoryState,
  userText: string,
  options?: {
    userMoodHint?: string | null;
    activeGameHint?: string | null;
    nowMs?: number;
  },
): WorkingMemoryState {
  const nowMs = options?.nowMs ?? Date.now();
  const clean = userText.trim();
  if (!clean) return prev;

  const detectedName = extractUserName(clean);
  const detectedGame = options?.activeGameHint ?? detectActiveGame(clean, prev.activeGame);
  const detectedMood = detectUserMood(clean, options?.userMoodHint);
  const detectedPromise = detectUnresolvedPromise(clean, prev.unresolvedPromise);
  const detectedTopic = extractRecentTopic(clean, prev.recentTopic);

  return {
    userName: detectedName ?? prev.userName,
    activeGame: detectedGame,
    recentTopic: detectedTopic,
    unresolvedPromise: detectedPromise,
    lastUserMood: detectedMood ?? prev.lastUserMood,
    lastAutoDoodle: prev.lastAutoDoodle,
    updatedAt: nowMs,
  };
}

/**
 * Formats the working memory scratchpad into a compact inline clause for `[Right now: ...]`.
 */
export function formatWorkingMemoryForHeader(state: WorkingMemoryState): string | null {
  const parts: string[] = [];
  if (state.userName) parts.push(`user:${state.userName}`);
  if (state.activeGame) parts.push(`game:${state.activeGame}`);
  if (state.unresolvedPromise) parts.push(`pending:${state.unresolvedPromise.slice(0, 26)}`);
  if (state.lastUserMood) parts.push(`userMood:${state.lastUserMood}`);
  if (state.lastAutoDoodle && parts.length < 3) {
    parts.push(`drew:${state.lastAutoDoodle.label.slice(0, 24)} (${state.lastAutoDoodle.canvas})`);
  }
  if (state.recentTopic && parts.length < 3) {
    parts.push(`topic:${state.recentTopic.slice(0, 28)}`);
  }
  if (parts.length === 0) return null;
  return parts.join(', ').slice(0, 96);
}

class MiWorkingMemoryStore {
  private state: WorkingMemoryState = createInitialWorkingMemory();
  private listeners = new Set<() => void>();

  public subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(): void {
    this.listeners.forEach((fn) => fn());
  }

  public getState(): WorkingMemoryState {
    return this.state;
  }

  public updateFromUserTurn(
    userText: string,
    options?: { userMoodHint?: string | null; activeGameHint?: string | null; nowMs?: number },
  ): WorkingMemoryState {
    this.state = updateWorkingMemoryFromTurn(this.state, userText, options);
    this.emit();
    return this.state;
  }

  public patchState(
    patch: Partial<
      Pick<
        WorkingMemoryState,
        'userName' | 'activeGame' | 'recentTopic' | 'unresolvedPromise' | 'lastUserMood'
      >
    >,
  ): void {
    const clean = (v: string | null | undefined, maxLen: number): string | null | undefined => {
      if (v === undefined) return undefined;
      if (v === null) return null;
      const trimmed = v.trim();
      return trimmed ? trimmed.slice(0, maxLen) : null;
    };
    this.state = {
      ...this.state,
      ...(patch.userName !== undefined ? { userName: clean(patch.userName, 24) ?? null } : {}),
      ...(patch.activeGame !== undefined ? { activeGame: clean(patch.activeGame, 28) ?? null } : {}),
      ...(patch.recentTopic !== undefined ? { recentTopic: clean(patch.recentTopic, 40) ?? null } : {}),
      ...(patch.unresolvedPromise !== undefined
        ? { unresolvedPromise: clean(patch.unresolvedPromise, 36) ?? null }
        : {}),
      ...(patch.lastUserMood !== undefined ? { lastUserMood: clean(patch.lastUserMood, 20) ?? null } : {}),
      updatedAt: Date.now(),
    };
    this.emit();
  }

  public setActiveGame(game: string | null): void {
    this.state = {
      ...this.state,
      activeGame: game ? game.trim().slice(0, 28) : null,
      updatedAt: Date.now(),
    };
    this.emit();
  }

  public setLastAutoDoodle(label: string, canvas: 'easel' | 'floor'): void {
    const clean = label.trim().slice(0, 48);
    if (!clean) return;
    const now = Date.now();
    this.state = {
      ...this.state,
      lastAutoDoodle: { label: clean, canvas, at: now },
      recentTopic: `drawing ${clean}`.slice(0, 40),
      updatedAt: now,
    };
    this.emit();
  }

  public resolvePromise(): void {
    if (!this.state.unresolvedPromise) return;
    this.state = {
      ...this.state,
      unresolvedPromise: null,
      updatedAt: Date.now(),
    };
    this.emit();
  }

  public formatForHeader(): string | null {
    return formatWorkingMemoryForHeader(this.state);
  }

  public clearTopicIfMatching(pattern: RegExp): void {
    let changed = false;
    let nextTopic = this.state.recentTopic;
    let nextPromise = this.state.unresolvedPromise;
    if (nextTopic && pattern.test(nextTopic)) {
      nextTopic = null;
      changed = true;
    }
    if (nextPromise && pattern.test(nextPromise)) {
      nextPromise = null;
      changed = true;
    }
    if (!changed) return;
    this.state = {
      ...this.state,
      recentTopic: nextTopic,
      unresolvedPromise: nextPromise,
      updatedAt: Date.now(),
    };
    this.emit();
  }

  public reset(): void {
    this.state = createInitialWorkingMemory();
    this.emit();
  }
}

export const miWorkingMemory = new MiWorkingMemoryStore();

export function useWorkingMemory(): WorkingMemoryState {
  return useSyncExternalStore(
    (cb) => miWorkingMemory.subscribe(cb),
    () => miWorkingMemory.getState(),
    () => miWorkingMemory.getState(),
  );
}
