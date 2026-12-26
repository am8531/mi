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

export type ActiveGameKind = 'twenty_questions' | 'sketch_pictionary' | 'tic_tac_toe' | 'shell_cups' | 'none';
export type TwentyQRole = 'mi_guesses' | 'user_guesses';

export interface SecretWordEntry {
  word: string;
  aliases: readonly string[];
  alive: boolean;
  small: boolean;
  edible: boolean;
  inWorld: boolean;
  makesSound: boolean;
  soft: boolean;
  cold: boolean;
  warm: boolean;
  hint1: string;
  hint2: string;
}

export const MI_SECRET_WORD_BANK: readonly SecretWordEntry[] = [
  {
    word: 'cat',
    aliases: ['kitty', 'kitten', 'feline'],
    alive: true, small: true, edible: false, inWorld: false, makesSound: true, soft: true, cold: false, warm: true,
    hint1: 'it loves naps and knocks things off tables',
    hint2: 'it purrs when happy',
  },
  {
    word: 'snowflake',
    aliases: ['snow', 'snowflakes'],
    alive: false, small: true, edible: false, inWorld: true, makesSound: false, soft: true, cold: true, warm: false,
    hint1: 'it drifts down quietly from the winter sky',
    hint2: 'no two shapes are quite identical',
  },
  {
    word: 'carousel',
    aliases: ['mini carousel', 'merry go round', 'music box'],
    alive: false, small: false, edible: false, inWorld: true, makesSound: true, soft: false, cold: false, warm: false,
    hint1: 'it spins in circles and plays a tiny waltz',
    hint2: 'red and white striped roof right here on the disc',
  },
  {
    word: 'lantern',
    aliases: ['lamp', 'amber lantern', 'warm lantern'],
    alive: false, small: true, edible: false, inWorld: true, makesSound: false, soft: false, cold: false, warm: true,
    hint1: 'it glows warm amber when things get dim',
    hint2: 'you can carry it by its little handle',
  },
  {
    word: 'butterfly',
    aliases: ['butterflies', 'moth'],
    alive: true, small: true, edible: false, inWorld: true, makesSound: false, soft: true, cold: false, warm: false,
    hint1: 'it flutters around with patterned wings',
    hint2: 'sometimes one perches right on my head',
  },
  {
    word: 'penguin',
    aliases: ['penguins'],
    alive: true, small: true, edible: false, inWorld: false, makesSound: true, soft: true, cold: true, warm: false,
    hint1: 'a tiny bird dressed like it is wearing a tuxedo',
    hint2: 'it waddles on ice and swims super fast',
  },
  {
    word: 'cookie',
    aliases: ['biscuit', 'cookies'],
    alive: false, small: true, edible: true, inWorld: false, makesSound: false, soft: true, cold: false, warm: true,
    hint1: 'sweet, round, and best fresh out of the oven',
    hint2: 'often spotted with chocolate chips',
  },
  {
    word: 'moon',
    aliases: ['crescent moon', 'full moon'],
    alive: false, small: false, edible: false, inWorld: false, makesSound: false, soft: false, cold: true, warm: false,
    hint1: 'it hangs up in the night sky and changes shape',
    hint2: 'it glows pale silver after sunset',
  },
  {
    word: 'crayon',
    aliases: ['pencil', 'wax crayon'],
    alive: false, small: true, edible: false, inWorld: true, makesSound: false, soft: false, cold: false, warm: false,
    hint1: 'you hold it in your hand to draw colorful flowers',
    hint2: 'made of colored wax',
  },
  {
    word: 'umbrella',
    aliases: ['parasol'],
    alive: false, small: false, edible: false, inWorld: false, makesSound: false, soft: false, cold: false, warm: false,
    hint1: 'it opens up overhead to keep rain or snow off you',
    hint2: 'folds shut when the sky clears',
  },
];

export interface TwentyQuestionsState {
  active: boolean;
  role: TwentyQRole;
  secretWord: SecretWordEntry | null;
  lastUserGuessOutcome: 'none' | 'won' | 'yes' | 'no' | 'hint' | 'wrong_guess';
  turnCount: number;
  lastMiQuestion: string | null;
  yesClues: string[];
  noClues: string[];
  wrongGuesses: string[];
  userHints: string[];
  startedAt: number;
  updatedAt: number;
}

export interface SketchPictionaryState {
  active: boolean;
  targetLabel: string;
  canvas: 'easel' | 'floor';
  guesses: string[];
  solved: boolean;
  startedAt: number;
  updatedAt: number;
}

export interface GameRivalryScoreboard {
  tttMiWins: number;
  tttFriendWins: number;
  tttDraws: number;
  tttCheats: number;
  shellMiWins: number;
  shellFriendWins: number;
  shellCheats: number;
  twentyQWins: number;
  pictionaryWins: number;
}

export const MI_RIVALRY_STORAGE_KEY = 'mi_game_rivalry_v1';

export function createInitialRivalryScoreboard(): GameRivalryScoreboard {
  return {
    tttMiWins: 0,
    tttFriendWins: 0,
    tttDraws: 0,
    tttCheats: 0,
    shellMiWins: 0,
    shellFriendWins: 0,
    shellCheats: 0,
    twentyQWins: 0,
    pictionaryWins: 0,
  };
}

export function createInitialSketchPictionary(): SketchPictionaryState {
  return {
    active: false,
    targetLabel: '',
    canvas: 'easel',
    guesses: [],
    solved: false,
    startedAt: 0,
    updatedAt: 0,
  };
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
  pictionary: SketchPictionaryState;
  rivalry: GameRivalryScoreboard;
  lastSummaryLine: string | null;
  updatedAt: number;
}

const MAX_CLUE_LIST = 8;
const GAME_IDLE_EXPIRE_MS = 10 * 60_000; // 10 min inactivity expires 20Q cleanly
const PICTIONARY_EXPIRE_MS = 120_000;
const WORLD_GAME_RECENT_MS = 95_000;

export function createInitialTwentyQ(): TwentyQuestionsState {
  return {
    active: false,
    role: 'mi_guesses',
    secretWord: null,
    lastUserGuessOutcome: 'none',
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

const START_20Q_USER_GUESSES_RE =
  /\b(you\s+(?:think\s+of|pick|choose)\s+a\s+word|your\s+turn\s+to\s+(?:think\s+of|pick)\s+a\s+word|let\s+me\s+guess\s+(?:your\s+)?word|i(?:'ll| will)\s+guess\s+(?:your\s+)?word|think\s+of\s+something\s+(?:and|so)\s+i(?:'ll| will| can)\s+guess)\b/i;

const START_20Q_RE =
  /\b(20\s*questions|twenty\s*questions|question\s+game|guessing\s+game|guess\s+(?:the\s+|my\s+)?word|i\s+have\s+a\s+(?:word|thing|object)\s+in\s+(?:my\s+)?mind|think(?:ing)?\s+of\s+(?:a\s+word|something).{0,40}(?:yes|no|guess)|answer\s+with\s+yes\s+(?:and|or)\s+no|you\s+(?:should\s+)?guess\s+it)\b/i;

/**
 * Evaluates a user's question or guess against Mi's secret word in `user_guesses` 20Q mode.
 */
export function evaluateUserTurnAgainstSecretWord(
  secret: SecretWordEntry,
  userText: string,
): { outcome: 'won' | 'yes' | 'no' | 'hint' | 'wrong_guess'; detail: string } {
  const lower = (userText || '').toLowerCase().trim();
  const targets = [secret.word, ...secret.aliases];
  for (const t of targets) {
    const escaped = t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    if (new RegExp(`\\b${escaped}\\b`, 'i').test(lower)) {
      return { outcome: 'won', detail: `friend guessed the secret word "${secret.word}"!` };
    }
  }
  if (/\b(hint|clue|give\s+me\s+a\s+hint|help)\b/i.test(lower)) {
    return { outcome: 'hint', detail: secret.hint1 };
  }
  if (/\b(alive|living|animal|creature|person|pet)\b/i.test(lower)) {
    return { outcome: secret.alive ? 'yes' : 'no', detail: secret.alive ? 'it IS alive' : 'it is NOT alive' };
  }
  if (/\b(small|tiny|little|hold|hand|pocket|fit)\b/i.test(lower)) {
    return { outcome: secret.small ? 'yes' : 'no', detail: secret.small ? 'it IS small' : 'it is NOT small' };
  }
  if (/\b(eat|edible|food|drink|taste|sweet|snack)\b/i.test(lower)) {
    return { outcome: secret.edible ? 'yes' : 'no', detail: secret.edible ? 'you CAN eat it' : 'you CANNOT eat it' };
  }
  if (/\b(here|world|disc|around|see\s+it|sketchbook|nearby)\b/i.test(lower)) {
    return { outcome: secret.inWorld ? 'yes' : 'no', detail: secret.inWorld ? 'it IS in this sketchbook world' : 'it is NOT on this disc' };
  }
  if (/\b(sound|noise|music|loud|quiet|hear)\b/i.test(lower)) {
    return { outcome: secret.makesSound ? 'yes' : 'no', detail: secret.makesSound ? 'it DOES make sound' : 'it is silent' };
  }
  if (/\b(soft|fluffy|furry|fuzzy)\b/i.test(lower)) {
    return { outcome: secret.soft ? 'yes' : 'no', detail: secret.soft ? 'it IS soft' : 'it is NOT soft' };
  }
  if (/\b(cold|ice|icy|winter|snow|freeze|chilly)\b/i.test(lower)) {
    return { outcome: secret.cold ? 'yes' : 'no', detail: secret.cold ? 'it IS cold/wintry' : 'it is NOT cold' };
  }
  if (/\b(warm|hot|glow|light|fire|cozy)\b/i.test(lower)) {
    return { outcome: secret.warm ? 'yes' : 'no', detail: secret.warm ? 'it IS warm' : 'it is NOT warm' };
  }
  return { outcome: 'wrong_guess', detail: 'not the secret word yet' };
}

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
    if (START_20Q_USER_GUESSES_RE.test(clean)) {
      const idx = Math.abs(Math.floor(nowMs / 137)) % MI_SECRET_WORD_BANK.length;
      return {
        active: true,
        role: 'user_guesses',
        secretWord: MI_SECRET_WORD_BANK[idx],
        lastUserGuessOutcome: 'none',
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
    if (START_20Q_RE.test(clean)) {
      return {
        active: true,
        role: 'mi_guesses',
        secretWord: null,
        lastUserGuessOutcome: 'none',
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

  // Active 20Q where Mi holds the secret word and the user guesses!
  if (base.role === 'user_guesses' && base.secretWord) {
    const evalRes = evaluateUserTurnAgainstSecretWord(base.secretWord, clean);
    if (evalRes.outcome === 'won') {
      return {
        ...createInitialTwentyQ(),
        lastUserGuessOutcome: 'won',
        secretWord: base.secretWord,
        updatedAt: nowMs,
      };
    }
    return {
      ...base,
      turnCount: base.turnCount + 1,
      lastUserGuessOutcome: evalRes.outcome,
      userHints: pushUniqueCapped(base.userHints, `${clean.slice(0, 30)} -> ${evalRes.detail}`),
      updatedAt: nowMs,
    };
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
  pictionary?: SketchPictionaryState | null,
  rivalry?: GameRivalryScoreboard | null,
): string | null {
  if (twentyQ.active && nowMs - twentyQ.updatedAt <= GAME_IDLE_EXPIRE_MS) {
    if (twentyQ.role === 'user_guesses' && twentyQ.secretWord) {
      const s = twentyQ.secretWord;
      const facts = [
        s.alive ? 'alive' : 'not alive',
        s.small ? 'small' : 'not small',
        s.edible ? 'edible' : 'not edible',
        s.inWorld ? 'visible on this disc' : 'outside this disc',
        s.cold ? 'cold' : s.warm ? 'warm' : null,
      ]
        .filter(Boolean)
        .join(', ');
      const lastNote = twentyQ.userHints[twentyQ.userHints.length - 1];
      return `20 Questions (turn ${twentyQ.turnCount}, SECRET WORD="${s.word}" — NEVER say "${s.word}" unless guessed! Facts: ${facts}; hint: "${s.hint1}"${lastNote ? `; latest: ${lastNote}` : ''})`;
    }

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

  if (pictionary && pictionary.active && nowMs - pictionary.updatedAt <= PICTIONARY_EXPIRE_MS) {
    return pictionary.solved
      ? `Sketch Pictionary: friend just guessed Mi's "${pictionary.targetLabel}" drawing on the ${pictionary.canvas}!`
      : `Sketch Pictionary: Mi just drew "${pictionary.targetLabel}" on the ${pictionary.canvas} (don't spoil unless guessed${pictionary.guesses.length > 0 ? `; tried: ${pictionary.guesses.slice(-3).join(', ')}` : ''})`;
  }

  const rivalryParts: string[] = [];
  if (rivalry) {
    if (rivalry.tttMiWins + rivalry.tttFriendWins > 0) {
      rivalryParts.push(
        `TTT Mi ${rivalry.tttMiWins}-${rivalry.tttFriendWins} Friend${rivalry.tttCheats > 0 ? ` (${rivalry.tttCheats} cheat${rivalry.tttCheats === 1 ? '' : 's'})` : ''}`,
      );
    }
    if (rivalry.shellMiWins + rivalry.shellFriendWins > 0) {
      rivalryParts.push(`Cups Friend ${rivalry.shellFriendWins}-${rivalry.shellMiWins} Mi`);
    }
  }
  const rivalryTail = rivalryParts.length > 0 ? ` [Score: ${rivalryParts.join(', ')}]` : '';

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
      return `Ground Tic-Tac-Toe: ${status}${cheatNote}${rivalryTail}`;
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
      return `3-Cup Shell Game: ${outcome}${rivalryTail}`;
    }
  }

  return null;
}

function readPersistedRivalry(): GameRivalryScoreboard {
  try {
    if (typeof window !== 'undefined' && typeof window.localStorage !== 'undefined') {
      const raw = window.localStorage.getItem(MI_RIVALRY_STORAGE_KEY);
      if (raw) {
        const p = JSON.parse(raw) as Partial<GameRivalryScoreboard>;
        return {
          ...createInitialRivalryScoreboard(),
          tttMiWins: Math.max(0, Number(p.tttMiWins) || 0),
          tttFriendWins: Math.max(0, Number(p.tttFriendWins) || 0),
          tttDraws: Math.max(0, Number(p.tttDraws) || 0),
          tttCheats: Math.max(0, Number(p.tttCheats) || 0),
          shellMiWins: Math.max(0, Number(p.shellMiWins) || 0),
          shellFriendWins: Math.max(0, Number(p.shellFriendWins) || 0),
          shellCheats: Math.max(0, Number(p.shellCheats) || 0),
          twentyQWins: Math.max(0, Number(p.twentyQWins) || 0),
          pictionaryWins: Math.max(0, Number(p.pictionaryWins) || 0),
        };
      }
    }
  } catch {
    // ignore storage errors
  }
  return createInitialRivalryScoreboard();
}

class MiGameStateEngine {
  private twentyQ: TwentyQuestionsState = createInitialTwentyQ();
  private pictionary: SketchPictionaryState = createInitialSketchPictionary();
  private rivalry: GameRivalryScoreboard = readPersistedRivalry();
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

  private persistRivalry(): void {
    try {
      if (typeof window !== 'undefined' && typeof window.localStorage !== 'undefined') {
        window.localStorage.setItem(MI_RIVALRY_STORAGE_KEY, JSON.stringify(this.rivalry));
      }
    } catch {
      // ignore storage errors
    }
  }

  private emit(): void {
    const nowMs = Date.now();
    const summary = formatActiveGamePromptLine(
      this.twentyQ,
      this.worldGame,
      nowMs,
      this.pictionary,
      this.rivalry,
    );
    const activeKind: ActiveGameKind = this.twentyQ.active
      ? 'twenty_questions'
      : this.pictionary.active && nowMs - this.pictionary.updatedAt <= PICTIONARY_EXPIRE_MS
        ? 'sketch_pictionary'
        : summary?.startsWith('Ground Tic-Tac-Toe')
          ? 'tic_tac_toe'
          : summary?.startsWith('3-Cup Shell Game')
            ? 'shell_cups'
            : 'none';
    this.snapshotCache = {
      activeKind,
      twentyQ: { ...this.twentyQ },
      pictionary: { ...this.pictionary },
      rivalry: { ...this.rivalry },
      lastSummaryLine: summary,
      updatedAt: nowMs,
    };
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot = (): GameBrainSnapshot => {
    if (!this.snapshotCache) this.emit();
    return this.snapshotCache!;
  };

  public startSketchPictionary(targetLabel: string, canvas: 'easel' | 'floor', nowMs = Date.now()): void {
    const clean = (targetLabel || '').trim().toLowerCase();
    if (!clean) return;
    this.pictionary = {
      active: true,
      targetLabel: clean,
      canvas,
      guesses: [],
      solved: false,
      startedAt: nowMs,
      updatedAt: nowMs,
    };
    this.emit();
  }

  public onUserTurn(userText: string, nowMs = Date.now()): {
    started20Q: boolean;
    ended20Q: boolean;
    active20Q: boolean;
    solvedPictionary: boolean;
  } {
    const wasActive = this.twentyQ.active;
    this.twentyQ = updateTwentyQFromUserTurn(this.twentyQ, userText, nowMs);
    if (wasActive && !this.twentyQ.active && this.twentyQ.lastUserGuessOutcome === 'won') {
      this.rivalry = { ...this.rivalry, twentyQWins: this.rivalry.twentyQWins + 1 };
      this.persistRivalry();
    }

    let solvedPictionary = false;
    if (
      this.pictionary.active &&
      !this.pictionary.solved &&
      nowMs - this.pictionary.updatedAt <= PICTIONARY_EXPIRE_MS
    ) {
      const lower = userText.toLowerCase();
      const target = this.pictionary.targetLabel;
      const coreNouns = target
        .split(/\s+/)
        .map((w) => w.replace(/[^a-z]/g, ''))
        .filter(
          (w) =>
            w.length >= 3 &&
            !/^(?:the|and|with|tiny|little|warm|soft|meadow|paper|swirling|grumpy|sleepy|sparkle|crescent|storybook|mini|doodle)$/.test(
              w,
            ),
        );
      const matchedTarget =
        lower.includes(target) ||
        coreNouns.some((noun) => new RegExp(`\\b${noun}s?\\b`, 'i').test(lower));
      if (matchedTarget) {
        solvedPictionary = true;
        this.pictionary = { ...this.pictionary, solved: true, updatedAt: nowMs };
        this.rivalry = { ...this.rivalry, pictionaryWins: this.rivalry.pictionaryWins + 1 };
        this.persistRivalry();
      } else if (/\b(is\s+(?:that|it)|looks\s+like|did\s+you\s+draw|guess)\b/i.test(lower)) {
        this.pictionary = {
          ...this.pictionary,
          guesses: pushUniqueCapped(this.pictionary.guesses, userText.slice(0, 32), 5),
          updatedAt: nowMs,
        };
      }
    }

    this.emit();
    return {
      started20Q: !wasActive && this.twentyQ.active,
      ended20Q: wasActive && !this.twentyQ.active,
      active20Q: this.twentyQ.active,
      solvedPictionary,
    };
  }

  public onMiReply(miReply: string, nowMs = Date.now()): void {
    if (!this.twentyQ.active) return;
    this.twentyQ = updateTwentyQFromMiReply(this.twentyQ, miReply, nowMs);
    this.emit();
  }

  public recordWorldGameOutcome(event: {
    kind: 'ttt_win_mi' | 'ttt_win_friend' | 'ttt_draw' | 'ttt_cheat' | 'shell_friend_win' | 'shell_mi_win' | 'shell_cheat';
  }): void {
    const r = { ...this.rivalry };
    switch (event.kind) {
      case 'ttt_win_mi': r.tttMiWins += 1; break;
      case 'ttt_win_friend': r.tttFriendWins += 1; break;
      case 'ttt_draw': r.tttDraws += 1; break;
      case 'ttt_cheat': r.tttCheats += 1; break;
      case 'shell_friend_win': r.shellFriendWins += 1; break;
      case 'shell_mi_win': r.shellMiWins += 1; break;
      case 'shell_cheat': r.shellCheats += 1; r.shellMiWins += 1; break;
    }
    this.rivalry = r;
    this.persistRivalry();
    this.emit();
  }

  public syncWorldGameState(patch: Partial<WorldGameEventContext>): void {
    this.worldGame = { ...this.worldGame, ...patch };
    this.emit();
  }

  public formatForLiveScene(nowMs = Date.now()): string | null {
    return formatActiveGamePromptLine(
      this.twentyQ,
      this.worldGame,
      nowMs,
      this.pictionary,
      this.rivalry,
    );
  }

  public reset(): void {
    this.twentyQ = createInitialTwentyQ();
    this.pictionary = createInitialSketchPictionary();
    this.rivalry = createInitialRivalryScoreboard();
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
