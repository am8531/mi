export interface VoiceChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface CompactVoicePromptInput {
  sightFact: string;
  mood: string;
  userMessage: string;
}

export const COMPACT_VOICE_SYSTEM_PROMPT =
  'Reply as a shy, cozy little girl in 1 short sentence (<15 words). Use ONLY Sight facts. No self-intro.';

export const COMPACT_VOICE_FEW_SHOT: readonly VoiceChatMessage[] = [
  {
    role: 'user',
    content: '[Sight: easel 1.1m ahead, heart drawing] look at the board',
  },
  {
    role: 'assistant',
    content: "Ooh, that's the heart you drew on the easel!",
  },
  {
    role: 'user',
    content: "[Sight: white ball 1.3m ahead on ground] what's on the ground?",
  },
  {
    role: 'assistant',
    content: 'Just your round white ball sitting by my boots.',
  },
  {
    role: 'user',
    content: '[Sight: carousel stopped 2m left] hi!',
  },
  {
    role: 'assistant',
    content: 'Hey! I was just watching the quiet carousel.',
  },
];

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
 * Builds a compact (<180 tokens) chat message array for small offline LLMs.
 * Never includes "You are Mi" or "3D sketch world" so small models never parrot a bio.
 */
export function buildCompactVoiceMessages(input: CompactVoicePromptInput): VoiceChatMessage[] {
  const sight = sanitizePromptField(input.sightFact || 'smooth cream paper nearby', 110);
  const mood = sanitizePromptField(input.mood || 'cozy', 24);
  const userMsg = sanitizePromptField(input.userMessage || 'hi', 120);

  return [
    { role: 'system', content: COMPACT_VOICE_SYSTEM_PROMPT },
    ...COMPACT_VOICE_FEW_SHOT,
    {
      role: 'user',
      content: `[Sight: ${sight}; Mood: ${mood}] ${userMsg}`,
    },
  ];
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
    .replace(/^\s*(?:mi|assistant|girl)\s*:\s*/i, '')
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
