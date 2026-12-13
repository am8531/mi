export interface VoiceChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface VoiceExchangeTurn {
  user: string;
  assistant: string;
}

export interface CompactVoicePromptInput {
  verifiedFact?: string;
  /** @deprecated Legacy alias kept for backwards compatibility; prefer `verifiedFact`. */
  sightFact?: string;
  mood?: string;
  userMessage: string;
  /** Single prior exchange (legacy alias; prefer `recentExchanges`). */
  lastExchange?: VoiceExchangeTurn | null;
  /** Up to last 1–2 short user/assistant exchanges trimmed under 180 chars total (0 for direct inspection queries). */
  recentExchanges?: ReadonlyArray<VoiceExchangeTurn> | null;
  /** Decoding mode: deterministic for direct factual inspections, ultra-low-temp sampling for normal chat. */
  mode?: 'inspect' | 'chat';
}

export interface BoardVerifiedFactResult {
  verifiedFact: string;
  requiredKeywords: string[];
  fallbackLine: string;
  isPositiveFact: boolean;
}

export interface GroundedVoiceVerificationResult {
  accepted: boolean;
  reason?: string;
}

export const BLANK_SURFACE_KEYWORDS: ReadonlyArray<string> = [
  'blank',
  'empty',
  'nothing',
  'no drawing',
  "isn't anything",
  "aren't any",
  'clear',
  'bare',
  'draw',
];

export const COMPACT_VOICE_SYSTEM_PROMPT =
  'You are a cute, shy girl replying in 1 short sentence (max 14 words). State ONLY the Fact below. Do not invent anything else. Never introduce yourself.';

function sanitizePromptField(value: string, maxChars: number): string {
  const cleaned = value
    .replace(/[\r\n]+/g, ' ')
    .replace(/\s+/g, ' ')
    .replace(/3d\s+sketch\s+world/gi, 'paper island')
    .trim();
  if (cleaned.length <= maxChars) return cleaned;
  return cleaned.slice(0, maxChars).trim();
}

const MAX_CONTINUITY_TOTAL_CHARS = 180;

/**
 * Builds a dead-simple plain-English fact prompt for tiny local LLMs (<= 0.6B).
 * - Always includes a compact 1-line `Fact:` block
 * - Zero unrelated few-shot examples that cause topic drift
 * - Supports up to 1–2 short prior exchanges trimmed under 180 chars total for normal chat
 *   (and 0 prior exchanges for direct inspection queries)
 */
export function buildCompactVoiceMessages(input: CompactVoicePromptInput): VoiceChatMessage[] {
  const fact = sanitizePromptField(
    input.verifiedFact || input.sightFact || 'The quiet paper courtyard is around me right now.',
    220,
  );
  const userMsg = sanitizePromptField(input.userMessage || 'hi', 120);

  const messages: VoiceChatMessage[] = [
    { role: 'system', content: COMPACT_VOICE_SYSTEM_PROMPT },
  ];

  const rawExchanges: VoiceExchangeTurn[] = [];
  if (input.mode !== 'inspect') {
    if (Array.isArray(input.recentExchanges) && input.recentExchanges.length > 0) {
      rawExchanges.push(...input.recentExchanges.slice(-2));
    } else if (input.lastExchange) {
      rawExchanges.push(input.lastExchange);
    }
  }

  if (rawExchanges.length > 0) {
    // Keep up to last 2 exchanges trimmed so combined continuity stays strictly <= 180 chars
    const selected: Array<{ user: string; assistant: string }> = [];
    let budget = MAX_CONTINUITY_TOTAL_CHARS;
    // Walk newest-first so the most recent turn is never truncated out by an older one
    for (let i = rawExchanges.length - 1; i >= 0 && budget >= 24; i--) {
      const ex = rawExchanges[i];
      const perTurnCap = rawExchanges.length === 1 ? Math.min(budget, 180) : Math.min(budget, 90);
      const userCap = Math.max(12, Math.floor(perTurnCap * 0.45));
      const asstCap = Math.max(12, perTurnCap - userCap);
      const u = sanitizePromptField(ex.user, userCap);
      const a = sanitizePromptField(ex.assistant, asstCap);
      if (u && a && u.length + a.length <= budget) {
        selected.unshift({ user: u, assistant: a });
        budget -= u.length + a.length;
      }
    }
    for (const ex of selected) {
      messages.push({ role: 'user', content: ex.user });
      messages.push({ role: 'assistant', content: ex.assistant });
    }
  }

  messages.push({
    role: 'user',
    content: `Fact: ${fact}\nQuestion: ${userMsg}\nReply in 1 short sentence:`,
  });

  return messages;
}

/**
 * Produces the exact verified plain-English fact, required grounding keywords, and
 * clean neural fallback line for the 2D drawing board (easel) or floor paper.
 */
export function buildBoardVerifiedFact(params: {
  hasEaselDrawing: boolean;
  taughtLabel: string | null;
  topGuess: string | null;
  surface?: 'easel' | 'floor';
}): BoardVerifiedFactResult {
  const surface = params.surface ?? 'easel';
  const surfacePhrase = surface === 'easel' ? 'drawing board' : 'floor paper';
  const cleanTaught = params.taughtLabel?.trim() || null;
  const cleanGuess = params.topGuess?.trim() || null;

  if (!params.hasEaselDrawing) {
    return {
      verifiedFact: `The ${surfacePhrase} is blank right now.`,
      requiredKeywords: [...BLANK_SURFACE_KEYWORDS],
      fallbackLine:
        surface === 'easel'
          ? "looking at the drawing board... it's blank right now—want to draw something on it?"
          : "looking at the floor paper... it's blank right now—want to draw something on it?",
      isPositiveFact: false,
    };
  }

  if (cleanTaught) {
    return {
      verifiedFact: `On the ${surfacePhrase} is the ${cleanTaught} you taught me.`,
      requiredKeywords: [cleanTaught],
      fallbackLine: `looking at the ${surfacePhrase}... that's the ${cleanTaught} you taught me!`,
      isPositiveFact: true,
    };
  }

  if (cleanGuess) {
    return {
      verifiedFact: `On the ${surfacePhrase} is a drawing that looks like a ${cleanGuess}.`,
      requiredKeywords: [cleanGuess],
      fallbackLine: `looking at the ${surfacePhrase}... ooh, that looks like a ${cleanGuess}!`,
      isPositiveFact: true,
    };
  }

  return {
    verifiedFact: `On the ${surfacePhrase} is a fresh ink drawing.`,
    requiredKeywords: ['drawing', 'ink', 'sketch', 'doodle', 'lines', 'board', 'paper'],
    fallbackLine: `looking at the ${surfacePhrase}... i see fresh ink strokes! tell me what you drew so i can learn it.`,
    isPositiveFact: true,
  };
}

const HALLUCINATED_FILLER_PATTERNS: ReadonlyArray<{ pattern: RegExp; label: string }> = [
  { pattern: /\bworked out well\b/i, label: 'off-topic conversational filler' },
  { pattern: /\bglad it worked\b/i, label: 'off-topic conversational filler' },
  { pattern: /\boh boy\b/i, label: 'off-topic conversational filler' },
  { pattern: /\blet me know if you need\b/i, label: 'generic assistant boilerplate' },
  { pattern: /\bhow can i (?:help|assist)\b/i, label: 'generic assistant boilerplate' },
  { pattern: /\bas an ai\b/i, label: 'AI identity leak' },
  { pattern: /\blanguage model\b/i, label: 'AI identity leak' },
  { pattern: /\bsorry to hear\b/i, label: 'off-topic sympathy filler' },
  { pattern: /\bglad to hear\b/i, label: 'off-topic conversational filler' },
  { pattern: /\bcongratulations\b/i, label: 'off-topic conversational filler' },
  { pattern: /\bi'?m glad you(?:'re| are| had| got| liked)\b/i, label: 'off-topic conversational filler' },
  { pattern: /\bmy name is\b/i, label: 'self-introduction' },
];

const KEYWORD_STOPWORDS = new Set([
  'the',
  'and',
  'for',
  'with',
  'from',
  'that',
  'this',
  'your',
  'our',
  'little',
  'tiny',
  'big',
  'old',
  'new',
]);

const BLANK_KEYWORD_SET = new Set(BLANK_SURFACE_KEYWORDS.map((k) => k.toLowerCase()));

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function isNegatedOccurrence(lowerReply: string, term: string): boolean {
  const escaped = escapeRegExp(term);
  // Look for explicit negation right before the term (allowing optional determiners/adjectives/verbs)
  const negPattern = new RegExp(
    `\\b(?:no|not|never|without|neither|nor|hardly|barely|don't|dont|doesn't|doesnt|didn't|didnt|isn't|isnt|aren't|arent|wasn't|wasnt|can't|cant|cannot|won't|wont|ain't|aint|nothing\\s+like)\\s+(?:(?:see|seeing|saw|spot|spotted|find|found|have|has|any|a|an|the|my|your|that|this|really|actually|even|at\\s+all|little|cute|drawn)\\s+){0,4}${escaped}(?:s)?\\b`,
    'i',
  );
  // Find all occurrences of the term; if AT LEAST ONE occurrence is NOT negated, return false!
  const termRegex = new RegExp(`\\b${escaped}(?:s)?\\b`, 'gi');
  let sawAny = false;
  let match: RegExpExecArray | null;
  while ((match = termRegex.exec(lowerReply)) !== null) {
    sawAny = true;
    const windowStart = Math.max(0, match.index - 42);
    const windowSlice = lowerReply.slice(windowStart, match.index + match[0].length);
    if (!negPattern.test(windowSlice)) {
      return false;
    }
  }
  return sawAny;
}

function matchKeywordWithNegationCheck(
  lowerReply: string,
  rawKeyword: string,
  rejectNegated: boolean,
): 'matched' | 'negated_only' | 'missing' {
  const kw = rawKeyword.trim().toLowerCase();
  if (!kw) return 'missing';

  const checkTerm = (term: string): 'matched' | 'negated_only' | 'missing' => {
    if (!lowerReply.includes(term)) return 'missing';
    if (rejectNegated && isNegatedOccurrence(lowerReply, term)) {
      return 'negated_only';
    }
    return 'matched';
  };

  const fullRes = checkTerm(kw);
  if (fullRes === 'matched') return 'matched';
  let sawNegated = fullRes === 'negated_only';

  const tokens = kw
    .split(/[^a-z0-9]+/)
    .map((t) => t.trim())
    .filter((t) => t.length >= 3 && !KEYWORD_STOPWORDS.has(t));

  for (const tok of tokens) {
    const r1 = checkTerm(tok);
    if (r1 === 'matched') return 'matched';
    if (r1 === 'negated_only') sawNegated = true;
    if (tok.endsWith('s') && tok.length >= 4) {
      const r2 = checkTerm(tok.slice(0, -1));
      if (r2 === 'matched') return 'matched';
      if (r2 === 'negated_only') sawNegated = true;
    }
  }
  return sawNegated ? 'negated_only' : 'missing';
}

/**
 * Hard Hallucination Guard for tiny offline LLMs:
 * - Rejects empty replies or obvious off-topic conversational/assistant hallucinations.
 * - Whenever `requiredKeywords.length > 0`, REQUIRES the reply to mention at least one
 *   verified keyword from the ground-truth fact; otherwise rejects and falls back to the
 *   clean grounded neural reply.
 * - For positive facts (e.g. `easel = "heart"`), rejects replies that only mention the
 *   keyword inside a negation (`"no heart"`, `"not a heart"`, `"don't see a heart"`, `"isn't a heart"`).
 */
export function verifyGroundedVoiceReply(params: {
  rawReply: string;
  cleanedReply: string;
  requiredKeywords: ReadonlyArray<string>;
  verifiedFact?: string;
  isPositiveFact?: boolean;
}): GroundedVoiceVerificationResult {
  const cleaned = (params.cleanedReply || '').trim();
  if (cleaned.length < 2) {
    return { accepted: false, reason: 'empty cleaned reply' };
  }

  const lowerCleaned = cleaned.toLowerCase();
  const lowerRaw = (params.rawReply || cleaned).toLowerCase();
  const lowerFact = (params.verifiedFact || '').toLowerCase();

  for (const { pattern, label } of HALLUCINATED_FILLER_PATTERNS) {
    if ((pattern.test(lowerCleaned) || pattern.test(lowerRaw)) && !pattern.test(lowerFact)) {
      return { accepted: false, reason: label };
    }
  }

  const validKeywords = params.requiredKeywords
    .map((k) => k.trim())
    .filter((k) => k.length > 0);

  if (validKeywords.length > 0) {
    // Infer positive vs blank-surface fact automatically if caller didn't pass `isPositiveFact`
    const looksLikeBlankFact =
      validKeywords.some((k) => BLANK_KEYWORD_SET.has(k.toLowerCase())) &&
      (/\b(blank|empty|nothing|no drawing|smooth cream paper|only smooth)\b/i.test(lowerFact) ||
        validKeywords.every((k) => BLANK_KEYWORD_SET.has(k.toLowerCase())));
    const rejectNegated =
      typeof params.isPositiveFact === 'boolean' ? params.isPositiveFact : !looksLikeBlankFact;

    let sawMatched = false;
    let sawNegatedOnly = false;
    for (const kw of validKeywords) {
      const outcome = matchKeywordWithNegationCheck(lowerCleaned, kw, rejectNegated);
      if (outcome === 'matched') {
        sawMatched = true;
        break;
      }
      if (outcome === 'negated_only') {
        sawNegatedOnly = true;
      }
    }
    if (!sawMatched) {
      return {
        accepted: false,
        reason: sawNegatedOnly
          ? `negated positive fact keyword [${validKeywords.join(', ')}]`
          : `missing required keywords [${validKeywords.join(', ')}]`,
      };
    }
  }

  return { accepted: true };
}

/**
 * Rough token estimate (~4 chars / word-ish tokens) for compact prompt verification & logs.
 */
export function estimateTokenCount(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  const words = trimmed.split(/\s+/).filter(Boolean).length;
  const approxByChars = Math.ceil(trimmed.length / 4);
  return Math.max(words, approxByChars);
}

export function estimateMessagesTokenCount(messages: readonly VoiceChatMessage[]): number {
  let total = 0;
  for (const m of messages) {
    total += 4 + estimateTokenCount(m.content);
  }
  return total;
}

/**
 * Safely extracts assistant reply text from `@huggingface/transformers` text-generation
 * outputs across both chat-message-array shapes and plain-string shapes.
 */
export function extractLocalLlmReplyText(output: unknown, promptPrefix?: string): string {
  const first = Array.isArray(output) ? output[0] : output;
  if (!first) return '';

  let generated: unknown = first;
  if (typeof first === 'object' && first !== null && 'generated_text' in first) {
    generated = (first as { generated_text?: unknown }).generated_text;
  } else if (typeof first === 'object' && first !== null && 'content' in first) {
    generated = (first as { content?: unknown }).content;
  }

  if (Array.isArray(generated)) {
    for (let i = generated.length - 1; i >= 0; i--) {
      const msg = generated[i] as { role?: unknown; content?: unknown } | string | null;
      if (typeof msg === 'string' && msg.trim()) {
        return msg.trim();
      }
      if (msg && typeof msg === 'object') {
        const role = typeof msg.role === 'string' ? msg.role.toLowerCase() : '';
        const content = typeof msg.content === 'string' ? msg.content : '';
        if (role === 'assistant' && content.trim()) {
          return content.trim();
        }
      }
    }
    const last = generated[generated.length - 1] as { content?: unknown } | undefined;
    if (last && typeof last === 'object' && typeof last.content === 'string') {
      return last.content.trim();
    }
    return '';
  }

  if (typeof generated === 'string') {
    let text = generated;
    if (promptPrefix && text.startsWith(promptPrefix)) {
      text = text.slice(promptPrefix.length);
    }
    // Strip echoed assistant header markers if a string prompt template leaked them
    const assistantMarker = text.lastIndexOf('assistant\n');
    if (assistantMarker !== -1 && assistantMarker < 48) {
      text = text.slice(assistantMarker + 'assistant\n'.length);
    }
    return text.trim();
  }

  return '';
}

function countWords(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return trimmed.split(/\s+/).filter(Boolean).length;
}

/**
 * Strips all LFM2.5, Qwen, and ChatML special/control tokens before displaying or validating
 * any local LLM reply.
 */
export function stripLocalLlmSpecialTokens(raw: string): string {
  if (!raw || typeof raw !== 'string') return '';
  return (
    raw
      // Strip complete and unclosed <think>...</think> blocks
      .replace(/<think>[\s\S]*?<\/think>/gi, ' ')
      .replace(/<think>[\s\S]*$/gi, ' ')
      // Strip LFM2.5 native tool-call blocks (complete or unclosed)
      .replace(/<\|tool_call_start\|>[\s\S]*?<\|tool_call_end\|>/gi, ' ')
      .replace(/<\|tool_call_start\|>[\s\S]*$/gi, ' ')
      // Strip ChatML role turn prefixes like "<|im_start|>assistant\n"
      .replace(/<\|im_start\|>\s*(?:assistant|user|system)\b[\s\r\n]*/gi, ' ')
      // Strip ChatML / LFM2.5 / Qwen special tokens explicitly + any remaining <|...|> tags
      .replace(/<\|(?:im_start|im_end|startoftext|endoftext|eot_id|start_header_id|end_header_id)\|>/gi, ' ')
      .replace(/<\|[^|>]*\|>/g, ' ')
      .replace(/\s+/g, ' ')
      .trim()
  );
}

/**
 * Cleans offline LLM output into a single crisp, shy, grounded spoken sentence (<= 110 chars).
 * Returns '' if the model emitted only thinking tags, tool calls, boilerplate, or unusable noise
 * so the caller can guarantee Zero-Silence by falling back to the Built-In Fast Neural Voice.
 */
export function cleanOfflineLlmSpeech(raw: string): string {
  if (!raw || typeof raw !== 'string') return '';

  let cleaned = stripLocalLlmSpecialTokens(raw)
    // Strip markdown code fences & bracket tags
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/\[(?:sight|mood|world)[^\]]*\]/gi, ' ')
    .replace(/^\s*(?:mi|assistant|girl|reply)\s*:\s*/i, '')
    .replace(/[\r\n]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  // Strip surrounding quotation marks
  cleaned = cleaned.replace(/^["'“”]+|["'“”]+$/g, '').trim();

  // Strip leading self-introduction ("Hi, I'm Mi! ...")
  cleaned = cleaned
    .replace(/^(hi|hello|hey)[!,.]?\s*(i'?m|i am|my name is)\s*mi[^.!?]*[.!?]\s*/i, '')
    .replace(/^(i'?m|i am|my name is)\s*mi[^.!?]*[.!?]\s*/i, '')
    .trim();

  if (!cleaned) return '';

  // Preserve leading Yumi ellipsis pause ("..." or "…") so sentence splitting never strips it
  const leadingEllipsisMatch = cleaned.match(/^(\.{3}|…)\s*/);
  const leadingEllipsis = leadingEllipsisMatch ? leadingEllipsisMatch[1] : '';
  const bodyForSplit = leadingEllipsis ? cleaned.slice(leadingEllipsisMatch![0].length) : cleaned;

  // Split into sentences while preserving punctuation, and drop any "3D sketch world" sentence
  const sentenceMatches = bodyForSplit.match(/[^.!?]+[.!?]*/g) ?? [bodyForSplit];
  const keptSentences = sentenceMatches
    .map((s) => s.trim())
    .filter((s) => s.length > 0 && !/3d\s*sketch\s*world/i.test(s));

  if (keptSentences.length === 0) return '';

  // Keep 1st complete sentence, or 2nd ONLY if 1st is a tiny interjection (< 4 words)
  let result = keptSentences[0];
  if (keptSentences.length > 1 && countWords(keptSentences[0]) < 4) {
    result = `${keptSentences[0]} ${keptSentences[1]}`.trim();
  }
  if (leadingEllipsis) {
    result = `${leadingEllipsis}${result}`;
  }

  // Cap cleanly at 110 chars at word boundary
  if (result.length > 110) {
    const slice = result.slice(0, 108);
    const lastSpace = slice.lastIndexOf(' ');
    result = (lastSpace > 45 ? slice.slice(0, lastSpace) : slice).replace(/[,;:\-]+$/, '').trim();
    if (!/[.!?…]$/.test(result)) {
      result += '…';
    }
  }

  // Reject degenerate punctuation-only or non-speech fragments
  if (!/[a-zA-Z0-9]/.test(result)) return '';

  return result;
}
