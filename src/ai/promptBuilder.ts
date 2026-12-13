import { COMPANION_SYSTEM_PROMPT } from './systemPrompt.ts';
import {
  formatDynamicStateHeader,
  stripDynamicStateHeader,
  type DynamicStateHeaderInput,
} from '../brain/cognitiveJsonSchema.ts';

/**
 * Returns Mi's 100% STATIC system prompt verbatim (never injecting dynamic state into the system message
 * so KV caching hits every turn and Cloud API captures match `mi_yumi_dataset_v2.jsonl` word-for-word).
 */
export function buildEffectiveSystemPrompt(_options?: {
  mischiefLevel?: unknown;
  dialogueStyle?: unknown;
  customPersonaNote?: unknown;
}): string {
  return COMPANION_SYSTEM_PROMPT;
}

export interface CloudTurnMessage {
  role: 'user' | 'assistant';
  content: string;
}

/**
 * Builds clean Cloud API messages with `[Right now: ...]` prepended ONLY on the current user turn
 * and stripped from all prior turns in history.
 */
export function buildCloudConversationPayload(params: {
  headerInput: DynamicStateHeaderInput;
  history: ReadonlyArray<{ role: string; text: string }>;
  userInput: string;
}): {
  systemPrompt: string;
  historyMessages: CloudTurnMessage[];
  currentUserMessage: string;
} {
  const header = formatDynamicStateHeader(params.headerInput);
  const cleanCurrentInput = stripDynamicStateHeader(params.userInput || 'hi') || 'hi';
  const currentUserMessage = `${header}\n${cleanCurrentInput}`;

  const historyMessages: CloudTurnMessage[] = [];
  for (const item of params.history.slice(-6)) {
    const role: 'user' | 'assistant' = item.role === 'user' ? 'user' : 'assistant';
    const content =
      role === 'user'
        ? stripDynamicStateHeader(item.text || '')
        : String(item.text || '').trim();
    if (!content) continue;
    historyMessages.push({ role, content: content.slice(0, 260) });
  }

  return {
    systemPrompt: COMPANION_SYSTEM_PROMPT,
    historyMessages,
    currentUserMessage,
  };
}

/**
 * Legacy helper retained for compatibility with any caller formatting a single prompt string.
 */
export function buildCompanionContextPrompt(params: {
  worldState: unknown;
  memories: string[];
  history: string[];
  userInput: string;
  somaticContext?: string;
}): string {
  const header = formatDynamicStateHeader({
    verifiedFact: params.somaticContext?.slice(0, 140) || undefined,
    recalled: params.memories[0] || undefined,
  });
  const cleanInput = stripDynamicStateHeader(params.userInput || 'hi') || 'hi';
  return `${header}\n${cleanInput}`;
}
