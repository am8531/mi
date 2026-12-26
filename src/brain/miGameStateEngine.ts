/**
 * Active Game Brain & Conversational Continuity Engine (`miGameStateEngine.ts`)
 * -----------------------------------------------------------------------------
 * Tracks live interactive game state across stateless one-shot Slot 1 LLM turns
 * (Gemma 4 E2B / llama.cpp) AND the Built-In Neural Brain so Mi stays sharp,
 * remembers every YES/NO clue, never repeats ruled-out guesses, and banters
 * accurately about the live Tic-Tac-Toe grid and 3-Cup Shell Game.
 *
 * Pure, zero-DOM/WebGL state helpers are fully unit-tested via `node:test`.
 */

import { useSyncExternalStore } from 'react';

export type ActiveGameKind = 'twenty_questions' | 'tic_tac_toe' | 'shell_cups' | 'none';

export interface TwentyQuestionsState {
  active: boolean;
  turnCount: number;
  lastMiQuestion: string | null;
  yesClues: string[];
  noClues: string[];
  wrongGuesses: string[];
  userHints: string[];
  startedAt: number;
  updatedAt: number;
}

export interface WorldGameEventContext {
  tttMovesCount: number;
  tttWinner: 'X' | 'O' | 'draw' | null;
  tttCheatedRecently: boolean;
  tttCheatKind: 'outside_o' | 'scribble_x' | null;
  tttUpdatedAt: number;
  shellPhase: 'idle' | 'shuffling' | 'ready_to_pick' | 'revealed';
  shellLastResult: 'none' | 'user_correct' | 'user_wrong' | 'yumi_cheated';
  shellStreak: number;
  shellUpdatedAt: number;
}

export interface GameBrainSnapshot {
  activeKind: ActiveGameKind;
  twentyQ: TwentyQuestionsState;
  lastSummaryLine: string | null;
  updatedAt: number;
}

const MAX_CLUE_LIST = 8;
const GAME_IDLE_EXPIRE_MS = 10 * 60_000; // 10 min inactivity expires 20Q cleanly
const WORLD_GAME_RECENT_MS = 95_000;

export function createInitialTwentyQ(): TwentyQuestionsState {
  return {
    active: false,
    turnCount: 0,
    lastMiQuestion: null,
    yesClues: [],
    noClues: [],
    wrongGuesses: [],
    userHints: [],
    startedAt: 0,
    updatedAt: 0,
  };
}

const START_20Q_RE =
  /\b(20\s*questions|twenty\s*questions|question\s+game|guessing\s+game|guess\s+(?:the\s+|my\s+)?word|i\s+have\s+a\s+(?:word|thing|object)\s+in\s+(?:my\s+)?mind|think(?:ing)?\s+of\s+(?:a\s+word|something).{0,40}(?:yes|no|guess)|answer\s+with\s+yes\s+(?:and|or)\s+no|you\s+(?:should\s+)?guess\s+it)\b/i;

const END_20Q_RE =
  /\b(stop\s+(?:the\s+)?game|quit\s+(?:the\s+)?game|end\s+(?:the\s+)?game|done\s+playing|let'?s\s+stop\s+playing|you\s+got\s+it|you\s+guessed\s+it|you\s+win|bingo|correct!!?|that'?s\s+(?:the\s+word|right!!?)|i\s+give\s+up|the\s+word\s+was)\b/i;

const YES_ANSWER_RE =
  /^(?:yes|yeah|yep|yup|yuppers|mhm|uh\s*huh|correct|right|true|exact(?:ly)?|sort\s+of|kind\s+of|kinda|pretty\s+much)\b/i;

const NO_ANSWER_RE =
  /^(?:no|nope|nah|not\s+really|not\s+quite|wrong|false|neither|it'?s\s+not|no\s+no)\b/i;

function pushUniqueCapped(list: string[], item: string, cap = MAX_CLUE_LIST): string[] {
  const clean = item.replace(/\s+/g, ' ').trim().slice(0, 48);
  if (!clean) return list;
  const lower = clean.toLowerCase();
  if (list.some((x) => x.toLowerCase() === lower)) return list;
  const next = [...list, clean];
  return next.length > cap ? next.slice(next.length - cap) : next;
}

/**
 * Extracts a concise predicate or guessed noun from Mi's last question
 * (e.g. "is it something small?" -> "small", "is it the tin mailbox?" -> "tin mailbox").
 */
export function extractClueFromMiQuestion(miReply: string): {
  predicate: string | null;
  guessedNoun: string | null;
} {
  const text = (miReply || '').replace(/\s+/g, ' ').trim();
  if (!text) return { predicate: null, guessedNoun: null };

  // Prefer the sentence containing a question mark
  const sentences = text.split(/(?<=[.!?])\s+/);
  const qSentence =
    [...sentences].reverse().find((s) => s.includes('?')) ??
    sentences[sentences.length - 1] ??
    text;

  // Direct noun guess patterns: "is it a/the <noun>?", "maybe the <noun>?", "could it be <noun>?"
  const nounMatch =
    qSentence.match(
      /\b(?:is\s+it|could\s+it\s+be|maybe(?:\s+it'?s)?|guess(?:ing)?)\s+(?:a|an|the|my|your)\s+([a-z0-9][a-z0-9\s-]{1,28}?)(?:\s+(?:from\s+here|right\s+now|looks\s+interesting))?[?.!,]*$/i,
    ) ??
    qSentence.match(/\bmaybe\s+(?:a|an|the)\s+([a-z0-9][a-z0-9\s-]{1,26}?)\b/i);

  if (nounMatch && nounMatch[1]) {
    const noun = nounMatch[1]
      .trim()
      .replace(/\b(something|anything|thing|object|word)\b/gi, '')
      .trim();
    if (noun.length >= 2 && !/^(small|big|alive|here|there|nice|pretty)$/i.test(noun)) {
      return { predicate: noun, guessedNoun: noun };
    }
  }

  // Attribute / category question: "is it <predicate>?" / "does it <predicate>?" / "can you <predicate>?"
  const attrMatch = qSentence.match(
    /\b(?:is\s+it|does\s+it|can\s+(?:it|you)|do\s+you|has\s+it|are\s+you)\s+([^?.!]{2,42})\??/i,
  );
  if (attrMatch && attrMatch[1]) {
    const pred = attrMatch[1]
      .replace(/^(?:something\s+(?:that\s+is\s+|that\s+)?|a\s+kind\s+of\s+)/i, '')
      .replace(/[?.!,]+$/, '')
      .trim();
    if (pred.length >= 2) {
      return { predicate: pred.slice(0, 38), guessedNoun: null };
    }
  }

  return { predicate: null, guessedNoun: null };
}

/**
 * Pure transition: updates 20-Questions state from a user turn.
 */
export function updateTwentyQFromUserTurn(
  prev: TwentyQuestionsState,
  userText: string,
  nowMs = Date.now(),
): TwentyQuestionsState {
  const clean = userText.replace(/\s+/g, ' ').trim();
  if (!clean) return prev;

  // Expire stale games after long idle
  const base: TwentyQuestionsState =
    prev.active && prev.updatedAt > 0 && nowMs - prev.updatedAt > GAME_IDLE_EXPIRE_MS
      ? createInitialTwentyQ()
      : prev;

  if (base.active && END_20Q_RE.test(clean)) {
    return {
      ...createInitialTwentyQ(),
      updatedAt: nowMs,
    };
  }

  if (!base.active) {
    if (START_20Q_RE.test(clean)) {
      return {
        active: true,
        turnCount: 1,
        lastMiQuestion: null,
        yesClues: [],
        noClues: [],
        wrongGuesses: [],
        userHints: [],
        startedAt: nowMs,
        updatedAt: nowMs,
      };
    }
    return base;
  }

  // Active 20Q game turn: classify YES / NO / hint / nudge
  let yesClues = base.yesClues;
  let noClues = base.noClues;
  let wrongGuesses = base.wrongGuesses;
  let userHints = base.userHints;
  const extracted = base.lastMiQuestion
    ? extractClueFromMiQuestion(base.lastMiQuestion)
    : { predicate: null, guessedNoun: null };

  // Catch explicit correction like "not mailbox" / "not a flower"
  const explicitNotMatch = clean.match(/\bnot\s+(?:a\s+|an\s+|the\s+)?([a-z][a-z\s-]{1,22})[.!?]*$/i);
  if (explicitNotMatch && explicitNotMatch[1]) {
    const ruled = explicitNotMatch[1].trim();
    if (ruled.length >= 2 && !/^(really|quite|yet|that|it|sure)$/i.test(ruled)) {
      wrongGuesses = pushUniqueCapped(wrongGuesses, ruled);
    }
  }

  if (YES_ANSWER_RE.test(clean)) {
    if (extracted.predicate) {
      yesClues = pushUniqueCapped(yesClues, extracted.predicate);
    }
    // Capture extra detail after "yes, ..." (e.g. "yes you can see it if you choose to")
    const extra = clean.replace(YES_ANSWER_RE, '').replace(/^[,.\s-]+/, '').trim();
    if (extra.length >= 4 && extra.length <= 56) {
      userHints = pushUniqueCapped(userHints, extra);
    }
  } else if (NO_ANSWER_RE.test(clean)) {
    if (extracted.guessedNoun) {
      wrongGuesses = pushUniqueCapped(wrongGuesses, extracted.guessedNoun);
    } else if (extracted.predicate) {
      noClues = pushUniqueCapped(noClues, extracted.predicate);
    }
    const extra = clean.replace(NO_ANSWER_RE, '').replace(/^[,.\s-]+/, '').trim();
    if (
      extra.length >= 4 &&
      extra.length <= 56 &&
      !/^(?:it'?s\s+something\s+else|something\s+else|not\s+that|try\s+again)$/i.test(extra)
    ) {
      userHints = pushUniqueCapped(userHints, extra);
    }
  } else if (
    clean.length >= 5 &&
    !/^(?:okay,?\s*start|start|guess\s+more|keep\s+guessing|your\s+turn|go\s+ahead)[.!?\s]*$/i.test(
      clean,
    )
  ) {
    userHints = pushUniqueCapped(userHints, clean.slice(0, 52));
  }

  return {
    ...base,
    turnCount: base.turnCount + 1,
    yesClues,
    noClues,
    wrongGuesses,
    userHints,
    updatedAt: nowMs,
  };
}

/**
 * Pure transition: records Mi's latest question/guess during an active 20-Questions game.
 */
export function updateTwentyQFromMiReply(
  prev: TwentyQuestionsState,
  miReply: string,
  nowMs = Date.now(),
): TwentyQuestionsState {
  if (!prev.active) return prev;
  const clean = (miReply || '').replace(/\s+/g, ' ').trim();
  if (!clean) return prev;
  return {
    ...prev,
    lastMiQuestion: clean.slice(0, 140),
    updatedAt: nowMs,
  };
}

/**
 * Formats a compact, crystal-clear `[GAME]` context line for `[LIVE SCENE]`
 * so even a 2B NPU model plays games sharply without losing track of clues or scores.
 */
export function formatActiveGamePromptLine(
  twentyQ: TwentyQuestionsState,
  worldGame?: Partial<WorldGameEventContext> | null,
  nowMs = Date.now(),
): string | null {
  if (twentyQ.active && nowMs - twentyQ.updatedAt <= GAME_IDLE_EXPIRE_MS) {
    const parts: string[] = [`20 Questions (turn ${twentyQ.turnCount}, YOU are guessing your friend's secret word)`];
    if (twentyQ.yesClues.length > 0) {
      parts.push(`YES: ${twentyQ.yesClues.slice(-4).join(', ')}`);
    }
    if (twentyQ.noClues.length > 0) {
      parts.push(`NO: ${twentyQ.noClues.slice(-4).join(', ')}`);
    }
    if (twentyQ.wrongGuesses.length > 0) {
      parts.push(`RULED OUT: ${twentyQ.wrongGuesses.slice(-5).join(', ')}`);
    }
    if (twentyQ.userHints.length > 0) {
      parts.push(`Hints: ${twentyQ.userHints.slice(-2).join('; ')}`);
    }
    parts.push('Ask 1 new yes/no question or make 1 fresh guess (never repeat ruled-out guesses)');
    return parts.join(' | ');
  }

  if (worldGame) {
    if (
      typeof worldGame.tttUpdatedAt === 'number' &&
      nowMs - worldGame.tttUpdatedAt <= WORLD_GAME_RECENT_MS &&
      (worldGame.tttMovesCount ?? 0) > 0
    ) {
      const status =
        worldGame.tttWinner === 'O'
          ? 'Mi just won'
          : worldGame.tttWinner === 'X'
            ? 'friend just won'
            : worldGame.tttWinner === 'draw'
              ? 'draw'
              : `${worldGame.tttMovesCount} moves on the 3x3 board`;
      const cheatNote = worldGame.tttCheatedRecently
        ? worldGame.tttCheatKind === 'outside_o'
          ? ' (Mi cheekily drew an O outside the 3x3 grid!)'
          : ' (Mi cheekily scribbled over an X!)'
        : '';
      return `Ground Tic-Tac-Toe: ${status}${cheatNote}`;
    }

    if (
      typeof worldGame.shellUpdatedAt === 'number' &&
      nowMs - worldGame.shellUpdatedAt <= WORLD_GAME_RECENT_MS &&
      worldGame.shellPhase &&
      worldGame.shellPhase !== 'idle'
    ) {
      const outcome =
        worldGame.shellLastResult === 'yumi_cheated'
          ? 'Mi sneakily levitated a cup to cheat'
          : worldGame.shellLastResult === 'user_correct'
            ? `friend guessed right (streak ${worldGame.shellStreak ?? 1})`
            : worldGame.shellLastResult === 'user_wrong'
              ? 'friend picked the wrong cup'
              : `cups are ${worldGame.shellPhase.replace(/_/g, ' ')}`;
      return `3-Cup Shell Game: ${outcome}`;
    }
  }

  return null;
}

class MiGameStateEngine {
  private twentyQ: TwentyQuestionsState = createInitialTwentyQ();
  private worldGame: WorldGameEventContext = {
    tttMovesCount: 0,
    tttWinner: null,
    tttCheatedRecently: false,
    tttCheatKind: null,
    tttUpdatedAt: 0,
    shellPhase: 'idle',
    shellLastResult: 'none',
    shellStreak: 0,
    shellUpdatedAt: 0,
  };
  private listeners = new Set<() => void>();
  private snapshotCache: GameBrainSnapshot | null = null;

  public subscribe = (fn: () => void): (() => void) => {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  };

  private emit(): void {
    const nowMs = Date.now();
    const summary = formatActiveGamePromptLine(this.twentyQ, this.worldGame, nowMs);
    const activeKind: ActiveGameKind = this.twentyQ.active
      ? 'twenty_questions'
      : summary?.startsWith('Ground Tic-Tac-Toe')
        ? 'tic_tac_toe'
        : summary?.startsWith('3-Cup Shell Game')
          ? 'shell_cups'
          : 'none';
    this.snapshotCache = {
      activeKind,
      twentyQ: { ...this.twentyQ },
      lastSummaryLine: summary,
      updatedAt: nowMs,
    };
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot = (): GameBrainSnapshot => {
    if (!this.snapshotCache) this.emit();
    return this.snapshotCache!;
  };

  public onUserTurn(userText: string, nowMs = Date.now()): {
    started20Q: boolean;
    ended20Q: boolean;
    active20Q: boolean;
  } {
    const wasActive = this.twentyQ.active;
    this.twentyQ = updateTwentyQFromUserTurn(this.twentyQ, userText, nowMs);
    this.emit();
    return {
      started20Q: !wasActive && this.twentyQ.active,
      ended20Q: wasActive && !this.twentyQ.active,
      active20Q: this.twentyQ.active,
    };
  }

  public onMiReply(miReply: string, nowMs = Date.now()): void {
    if (!this.twentyQ.active) return;
    this.twentyQ = updateTwentyQFromMiReply(this.twentyQ, miReply, nowMs);
    this.emit();
  }

  public syncWorldGameState(patch: Partial<WorldGameEventContext>): void {
    this.worldGame = { ...this.worldGame, ...patch };
    this.emit();
  }

  public formatForLiveScene(nowMs = Date.now()): string | null {
    return formatActiveGamePromptLine(this.twentyQ, this.worldGame, nowMs);
  }

  public reset(): void {
    this.twentyQ = createInitialTwentyQ();
    this.worldGame = {
      tttMovesCount: 0,
      tttWinner: null,
      tttCheatedRecently: false,
      tttCheatKind: null,
      tttUpdatedAt: 0,
      shellPhase: 'idle',
      shellLastResult: 'none',
      shellStreak: 0,
      shellUpdatedAt: 0,
    };
    this.emit();
  }
}

export const miGameStateEngine = new MiGameStateEngine();

export function useMiGameBrainSnapshot(): GameBrainSnapshot {
  return useSyncExternalStore(
    miGameStateEngine.subscribe,
    miGameStateEngine.getSnapshot,
    miGameStateEngine.getSnapshot,
  );
}
