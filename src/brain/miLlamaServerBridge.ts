/**
 * Native Capacitor Sidecar Bridge (`miLlamaServerBridge.ts`)
 * ----------------------------------------------------------
 * TypeScript bridge to `MiLlamaServerPlugin.java` (`libllama_server.so` with Arm KleidiAI).
 * All HTTP traffic stays strictly on Android loopback `127.0.0.1` via native `HttpURLConnection`.
 */

import { registerPlugin } from '@capacitor/core';
import { COGNITIVE_JSON_SCHEMA } from './cognitiveJsonSchema';
import type { VoiceChatMessage } from './voicePromptAndParser';
import {
  formatUnifiedTextForPurpose,
  l2NormalizeStrict,
  UNIFIED_EMBED_DIM,
  type UnifiedTextPurpose,
} from './unifiedSensesUtils';

export type LlamaServerSlot = 'llm' | 'embed';

export const LLAMA_LLM_PORT = 18081;
export const LLAMA_EMBED_PORT = 18082;

export interface StartLlamaServerOptions {
  slot: LlamaServerSlot;
  modelPath: string;
  mmprojPath?: string;
  port: number;
  ctxSize: number;
  threads: number;
  embeddings?: boolean;
  batchSize?: number;
}

export interface StartLlamaServerResult {
  ok: boolean;
  port: number;
  pid: number;
}

export interface StopLlamaServerOptions {
  slot: LlamaServerSlot | 'all';
}

export interface LlamaServerStatusResult {
  running: boolean;
  port: number;
  logs: string[];
}

export interface LlamaHttpRequestOptions {
  port: number;
  path: string;
  method?: 'GET' | 'POST' | 'PUT' | 'DELETE';
  body?: string;
  timeoutMs?: number;
}

export interface LlamaHttpRequestResult {
  status: number;
  body: string;
}

export interface MiLlamaServerPlugin {
  startServer(options: StartLlamaServerOptions): Promise<StartLlamaServerResult>;
  stopServer(options: StopLlamaServerOptions): Promise<{ ok: boolean }>;
  getStatus(options: { slot: LlamaServerSlot }): Promise<LlamaServerStatusResult>;
  httpRequest(options: LlamaHttpRequestOptions): Promise<LlamaHttpRequestResult>;
}

export const MiLlamaServer = registerPlugin<MiLlamaServerPlugin>('MiLlamaServer');

export interface ChatCompletionPayloadOptions {
  maxTokens?: number;
  temperature?: number;
  topK?: number;
  repeatPenalty?: number;
  useCognitiveJsonSchema?: boolean;
}

/**
 * Pure request builder for upstream `llama-server` `/v1/chat/completions`
 * with strict JSON Schema constrained single-pass Cognitive Packet generation.
 */
export function buildChatCompletionsRequestBody(
  messages: ReadonlyArray<VoiceChatMessage>,
  options: ChatCompletionPayloadOptions = {},
): Record<string, unknown> {
  const payload: Record<string, unknown> = {
    messages: messages.map((m) => ({ role: m.role, content: m.content })),
    temperature: options.temperature ?? 0.15,
    top_k: options.topK ?? 50,
    repeat_penalty: options.repeatPenalty ?? 1.08,
    max_tokens: options.maxTokens ?? 130,
    stream: false,
  };

  if (options.useCognitiveJsonSchema !== false) {
    payload.response_format = {
      type: 'json_schema',
      json_schema: {
        name: 'mi_cognitive_packet',
        strict: true,
        schema: COGNITIVE_JSON_SCHEMA,
      },
    };
  }

  return payload;
}

export interface ParsedChatCompletion {
  content: string;
  completionTokens: number | null;
  tokensPerSec: number | null;
}

/**
 * Pure parser for OpenAI-compatible `/v1/chat/completions` responses from `llama-server`.
 */
export function parseChatCompletionsResponse(rawBody: string): ParsedChatCompletion | null {
  if (!rawBody || !rawBody.trim()) return null;
  try {
    const parsed = JSON.parse(rawBody) as {
      choices?: Array<{
        message?: { content?: string | null };
        text?: string | null;
      }>;
      usage?: { completion_tokens?: number };
      timings?: {
        predicted_n?: number;
        predicted_per_second?: number;
      };
    };

    const first = parsed.choices?.[0];
    const content = String(first?.message?.content ?? first?.text ?? '').trim();
    if (!content) return null;

    const completionTokens =
      typeof parsed.usage?.completion_tokens === 'number' && parsed.usage.completion_tokens > 0
        ? parsed.usage.completion_tokens
        : typeof parsed.timings?.predicted_n === 'number' && parsed.timings.predicted_n > 0
          ? parsed.timings.predicted_n
          : null;

    const tokensPerSec =
      typeof parsed.timings?.predicted_per_second === 'number' &&
      Number.isFinite(parsed.timings.predicted_per_second) &&
      parsed.timings.predicted_per_second > 0
        ? Number(parsed.timings.predicted_per_second.toFixed(1))
        : null;

    return {
      content,
      completionTokens,
      tokensPerSec,
    };
  } catch {
    return null;
  }
}

/**
 * Pure request builder for EmbeddingGemma 2 text embeddings on `llama-server` `/v1/embeddings`.
 * Applies exact EmbeddingGemma 2 task prefixes (`query`, `document`, `classification`).
 */
export function buildEmbeddingTextRequestBody(
  text: string,
  purpose: UnifiedTextPurpose = 'query',
  title?: string | null,
): Record<string, unknown> {
  return {
    input: formatUnifiedTextForPurpose(text, purpose, title),
  };
}

/**
 * Pure request builder for EmbeddingGemma 2 multimodal image embeddings on `llama-server` `/v1/embeddings`.
 * CRITICAL: NEVER attach any text prefix to image inputs!
 */
export function buildEmbeddingImageRequestBody(jpegDataUrl: string): Record<string, unknown> {
  return {
    input: [
      {
        type: 'image_url',
        image_url: {
          url: jpegDataUrl,
        },
      },
    ],
  };
}

/**
 * Pure parser for OpenAI-compatible `/v1/embeddings` responses from `llama-server`.
 * Supports both OpenAI `{ data: [{ embedding: number[] }] }` and direct `{ embedding: number[] }` shapes,
 * returning a strictly L2-normalized 768-dim `Float32Array` (or `null` on NaN/empty).
 */
export function parseOpenAiEmbeddingResponse(
  rawBody: string,
  targetDim = UNIFIED_EMBED_DIM,
): Float32Array | null {
  if (!rawBody || !rawBody.trim()) return null;
  try {
    const parsed = JSON.parse(rawBody) as {
      data?: Array<{ embedding?: number[] | number[][] }>;
      embedding?: number[] | number[][];
    };

    const candidate = parsed.data?.[0]?.embedding ?? parsed.embedding;
    if (!Array.isArray(candidate) || candidate.length === 0) return null;

    // Handle nested [[...]] embedding format returned by some llama-server versions
    const flat: number[] = Array.isArray(candidate[0])
      ? (candidate[0] as number[])
      : (candidate as number[]);

    return l2NormalizeStrict(flat, targetDim);
  } catch {
    return null;
  }
}
