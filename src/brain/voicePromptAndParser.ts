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
  /** At most 1 prior user/assistant exchange (omit or null for direct inspection queries). */
  lastExchange?: VoiceExchangeTurn | null;
}

export interface BoardVerifiedFactResult {
  verifiedFact: string;
  requiredKeywords: string[];
  fallbackLine: string;
}

export interface GroundedVoiceVerificationResult {
  accepted: boolean;
  reason?: string;
}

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

/**
 * Builds a dead-simple plain-English fact prompt for tiny local LLMs (<= 0.6B).
 * - Zero cryptic `[Sight: ...]` bracket tags
 * - Zero unrelated few-shot examples that cause topic drift
 * - At most 1 prior user/assistant exchange (0 for direct inspection queries)
 */
export function buildCompactVoiceMessages(input: CompactVoicePromptInput): VoiceChatMessage[] {
  const fact = sanitizePromptField(
    input.verifiedFact || input.sightFact || 'The quiet paper courtyard is around me right now.',
    180,
  );
  const userMsg = sanitizePromptField(input.userMessage || 'hi', 120);

  const messages: VoiceChatMessage[] = [
    { role: 'system', content: COMPACT_VOICE_SYSTEM_PROMPT },
  ];

  if (input.lastExchange) {
    const prevUser = sanitizePromptField(input.lastExchange.user, 80);
    const prevAssistant = sanitizePromptField(input.lastExchange.assistant, 90);
    if (prevUser && prevAssistant) {
      messages.push({ role: 'user', content: prevUser });
      messages.push({ role: 'assistant', content: prevAssistant });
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
      requiredKeywords: ['blank', 'empty', 'nothing', 'draw'],
      fallbackLine:
        surface === 'easel'
          ? "looking at the drawing board... it's blank right now—want to draw something on it?"
          : "looking at the floor paper... it's blank right now—want to draw something on it?",
    };
  }

  if (cleanTaught) {
    return {
      verifiedFact: `On the ${surfacePhrase} is the ${cleanTaught} you taught me.`,
      requiredKeywords: [cleanTaught],
      fallbackLine: `looking at the ${surfacePhrase}... that's the ${cleanTaught} you taught me!`,
    };
  }

  if (cleanGuess) {
    return {
      verifiedFact: `On the ${surfacePhrase} is a drawing that looks like a ${cleanGuess}.`,
      requiredKeywords: [cleanGuess],
      fallbackLine: `looking at the ${surfacePhrase}... ooh, that looks like a ${cleanGuess}!`,
    };
  }

  return {
    verifiedFact: `On the ${surfacePhrase} is a fresh ink drawing.`,
    requiredKeywords: ['drawing', 'ink', 'sketch', 'doodle', 'lines', 'board', 'paper'],
    fallbackLine: `looking at the ${surfacePhrase}... i see fresh ink strokes! tell me what you drew so i can learn it.`,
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

function matchesKeywordInReply(lowerReply: string, rawKeyword: string): boolean {
  const kw = rawKeyword.trim().toLowerCase();
  if (!kw) return false;
  if (lowerReply.includes(kw)) return true;

  // Match simple plural/singular stem or meaningful content tokens inside multi-word labels
  // (e.g. "paper boat" matches "boat", "red carousel" matches "carousel", "hearts" matches "heart")
  const tokens = kw
    .split(/[^a-z0-9]+/)
    .map((t) => t.trim())
    .filter((t) => t.length >= 3 && !KEYWORD_STOPWORDS.has(t));

  for (const tok of tokens) {
    if (lowerReply.includes(tok)) return true;
    if (tok.endsWith('s') && tok.length >= 4 && lowerReply.includes(tok.slice(0, -1))) {
      return true;
    }
  }
  return false;
}

/**
 * Hard Hallucination Guard for tiny offline LLMs:
 * - Rejects empty replies or obvious off-topic conversational/assistant hallucinations.
 * - Whenever `requiredKeywords.length > 0`, REQUIRES the reply to mention at least one
 *   verified keyword from the ground-truth fact; otherwise rejects and falls back to the
 *   clean grounded neural reply.
 */
export function verifyGroundedVoiceReply(params: {
  rawReply: string;
  cleanedReply: string;
  requiredKeywords: ReadonlyArray<string>;
  verifiedFact?: string;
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
    const matched = validKeywords.some((kw) => matchesKeywordInReply(lowerCleaned, kw));
    if (!matched) {
      return {
        accepted: false,
        reason: `missing required keywords [${validKeywords.join(', ')}]`,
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
 * Cleans offline LLM output into a single crisp, shy, grounded spoken sentence (<= 110 chars).
 * Returns '' if the model emitted only thinking tags, boilerplate, or unusable noise so the
 * caller can guarantee Zero-Silence by falling back to the Built-In Fast Neural Voice.
 */
export function cleanOfflineLlmSpeech(raw: string): string {
  if (!raw || typeof raw !== 'string') return '';

  let cleaned = raw
    // Strip complete <think>...</think> blocks
    .replace(/<think>[\s\S]*?<\/think>/gi, ' ')
    // Strip unclosed <think>... tail
    .replace(/<think>[\s\S]*$/gi, ' ')
    // Strip markdown code fences & special role tokens
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/<\|[^|>]*\|>/g, ' ')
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

  // Split into sentences while preserving punctuation, and drop any "3D sketch world" sentence
  const sentenceMatches = cleaned.match(/[^.!?]+[.!?]*/g) ?? [cleaned];
  const keptSentences = sentenceMatches
    .map((s) => s.trim())
    .filter((s) => s.length > 0 && !/3d\s*sketch\s*world/i.test(s));

  if (keptSentences.length === 0) return '';

  // Keep 1st complete sentence, or 2nd ONLY if 1st is a tiny interjection (< 4 words)
  let result = keptSentences[0];
  if (keptSentences.length > 1 && countWords(keptSentences[0]) < 4) {
    result = `${keptSentences[0]} ${keptSentences[1]}`.trim();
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
