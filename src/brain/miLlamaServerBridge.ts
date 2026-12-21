/**
 * Native Capacitor Sidecar Bridge (`miLlamaServerBridge.ts`)
 * ----------------------------------------------------------
 * TypeScript bridge to `MiLlamaServerPlugin.java` (`libllama_server.so` with Arm KleidiAI).
 * All HTTP traffic stays strictly on Android loopback `127.0.0.1` via native `HttpURLConnection`,
 * and GGUF backup/restore streams in 1 MB chunks natively with 0 MB WebView RAM usage.
 */

import { registerPlugin, type PluginListenerHandle } from '@capacitor/core';
import { COGNITIVE_JSON_SCHEMA } from './cognitiveJsonSchema';
import type { VoiceChatMessage } from './voicePromptAndParser';
import type {
  DownloadTransferStatus,
  PartialDownloadEntry,
} from './downloadResumeUtils';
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
  supportsThinking?: boolean;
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

export interface ModelTransferProgressEvent {
  mode: 'export' | 'import' | 'download';
  fileName: string;
  bytesCopied: number;
  totalBytes: number;
  percent: number;
}

export interface DownloadProgressEvent {
  filename: string;
  fileName?: string;
  downloadedBytes: number;
  totalBytes: number;
  speedBytesPerSec: number;
  percent: number;
  status: DownloadTransferStatus;
  attempt: number;
  maxAttempts?: number;
}

export interface DownloadModelOptions {
  url: string;
  filename: string;
  minBytes?: number;
  authToken?: string;
}

export interface DownloadModelResult {
  ok: boolean;
  paused?: boolean;
  partialBytes?: number;
  fileName: string;
  filename?: string;
  sizeBytes: number;
  path: string;
}

export interface PauseDownloadResult {
  paused: boolean;
  filename: string;
  partialBytes: number;
}

export interface DeletePartialDownloadResult {
  deleted: boolean;
  filename: string;
}

export interface ListPartialDownloadsResult {
  partials: PartialDownloadEntry[];
}

export interface ExportModelResult {
  ok: boolean;
  fileName: string;
  bytesCopied: number;
  destination: string;
}

export interface ExportAllModelsResult {
  ok: boolean;
  exported: Array<{
    fileName: string;
    bytesCopied: number;
    destination: string;
  }>;
}

export interface ImportedModelEntry {
  fileName: string;
  sizeBytes: number;
  path: string;
}

export interface ImportModelsResult {
  imported: ImportedModelEntry[];
  skipped?: string[];
  cancelled?: boolean;
}

export interface ExportTextFileResult {
  ok: boolean;
  fileName: string;
  bytesWritten: number;
  destination: string;
}

export interface MiLlamaServerPlugin {
  startServer(options: StartLlamaServerOptions): Promise<StartLlamaServerResult>;
  stopServer(options: StopLlamaServerOptions): Promise<{ ok: boolean }>;
  getStatus(options: { slot: LlamaServerSlot }): Promise<LlamaServerStatusResult>;
  httpRequest(options: LlamaHttpRequestOptions): Promise<LlamaHttpRequestResult>;
  downloadModel(options: DownloadModelOptions): Promise<DownloadModelResult>;
  pauseDownload(options: { filename: string }): Promise<PauseDownloadResult>;
  deletePartialDownload(options: { filename: string }): Promise<DeletePartialDownloadResult>;
  listPartialDownloads(): Promise<ListPartialDownloadsResult>;
  exportModel(options: { fileName: string }): Promise<ExportModelResult>;
  exportAllModels(): Promise<ExportAllModelsResult>;
  exportTextFile(options: { fileName: string; content: string }): Promise<ExportTextFileResult>;
  importModels(): Promise<ImportModelsResult>;
  addListener(
    eventName: 'modelTransferProgress',
    listenerFunc: (event: ModelTransferProgressEvent) => void,
  ): Promise<PluginListenerHandle>;
  addListener(
    eventName: 'downloadProgress',
    listenerFunc: (event: DownloadProgressEvent) => void,
  ): Promise<PluginListenerHandle>;
}

export const MiLlamaServer = registerPlugin<MiLlamaServerPlugin>('MiLlamaServer');

export interface ChatCompletionPayloadOptions {
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  minP?: number;
  topK?: number;
  repeatPenalty?: number;
  seed?: number;
  cachePrompt?: boolean;
  useCognitiveJsonSchema?: boolean;
  includeChatTemplateKwargs?: boolean;
}

/**
 * Pure request builder for upstream `llama-server` `/v1/chat/completions`
 * with KV cache reuse (`cache_prompt: true`), fast compact sampling, and strict JSON Schema.
 * Never mixes `chat_template_kwargs` with `response_format` (prevents LFM3 double-retry latency).
 */
export function buildChatCompletionsRequestBody(
  messages: ReadonlyArray<VoiceChatMessage>,
  options: ChatCompletionPayloadOptions = {},
): Record<string, unknown> {
  const useSchema = options.useCognitiveJsonSchema !== false;
  const payload: Record<string, unknown> = {
    messages: messages.map((m) => ({ role: m.role, content: m.content })),
    cache_prompt: options.cachePrompt ?? true,
    temperature: options.temperature ?? 0.72,
    top_p: options.topP ?? 0.9,
    min_p: options.minP ?? 0.06,
    repeat_penalty: options.repeatPenalty ?? 1.12,
    max_tokens: options.maxTokens ?? 130,
    stream: false,
  };

  if (typeof options.topK === 'number') {
    payload.top_k = options.topK;
  }

  if (typeof options.seed === 'number' && Number.isFinite(options.seed) && options.seed >= 0) {
    payload.seed = Math.trunc(options.seed);
  }

  // Never mix chat_template_kwargs with response_format on LFM3 / llama-server
  if (!useSchema && options.includeChatTemplateKwargs === true) {
    payload.chat_template_kwargs = {
      enable_thinking: false,
    };
  }

  if (useSchema) {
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
  rawContent: string;
  completionTokens: number | null;
  tokensPerSec: number | null;
  promptMs: number | null;
}

/**
 * Pure parser for OpenAI-compatible `/v1/chat/completions` responses from `llama-server`.
 * Strips `<think>...</think>` reasoning wrappers and extracts `timings.prompt_ms` + `tok/s`.
 */
export function parseChatCompletionsResponse(rawBody: string): ParsedChatCompletion | null {
  if (!rawBody || !rawBody.trim()) return null;
  try {
    const parsed = JSON.parse(rawBody) as {
      choices?: Array<{
        message?: {
          content?: string | null;
          reasoning_content?: string | null;
        };
        text?: string | null;
      }>;
      usage?: { completion_tokens?: number };
      timings?: {
        prompt_ms?: number;
        predicted_n?: number;
        predicted_per_second?: number;
      };
    };

    const first = parsed.choices?.[0];
    const rawContent = String(first?.message?.content ?? first?.text ?? '').trim();
    const cleanedContent = rawContent
      .replace(/<think\b[^>]*>[\s\S]*?<\/think>/gi, ' ')
      .replace(/<think\b[^>]*>[\s\S]*$/gi, ' ')
      .replace(/<\/think>/gi, ' ')
      .trim();
    if (!cleanedContent) return null;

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

    const promptMs =
      typeof parsed.timings?.prompt_ms === 'number' &&
      Number.isFinite(parsed.timings.prompt_ms) &&
      parsed.timings.prompt_ms >= 0
        ? Math.round(parsed.timings.prompt_ms)
        : null;

    return {
      content: cleanedContent,
      rawContent,
      completionTokens,
      tokensPerSec,
      promptMs,
    };
  } catch {
    return null;
  }
}

/**
 * Pure request builder for EmbeddingGemma 2 text embeddings on `llama-server` `/v1/embeddings`.
 * Always sends `{ "input": ["<formatted prefix + text>"] }` with exact EmbeddingGemma 2 task prefixes
 * (`search result`, `classification`, or `title: ... | text: ...`).
 */
export function buildEmbeddingTextRequestBody(
  text: string,
  purpose: UnifiedTextPurpose = 'query',
  title?: string | null,
): { input: string[] } {
  return {
    input: [formatUnifiedTextForPurpose(text, purpose, title)],
  };
}

/**
 * Pure request builder for EmbeddingGemma 2 multimodal image embeddings on `llama-server` `/v1/embeddings`.
 * Upstream `llama-server` requires image parts nested inside an item `content` array:
 *   `{ "input": [{ "content": [{ "type": "image_url", "image_url": { "url": "data:image/jpeg;base64,..." } }] }] }`
 * CRITICAL: NEVER attach any text prefix to image inputs!
 */
export function buildEmbeddingImageRequestBody(jpegDataUrl: string): {
  input: Array<{
    content: Array<{
      type: 'image_url';
      image_url: { url: string };
    }>;
  }>;
} {
  return {
    input: [
      {
        content: [
          {
            type: 'image_url',
            image_url: {
              url: jpegDataUrl,
            },
          },
        ],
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

export type ClassifiedGgufKind = 'catalog_llm' | 'catalog_senses' | 'custom_llm' | 'unknown';

const KNOWN_CATALOG_LLM_FILENAMES = new Set([
  'lfm3-1.7b-q4_k_m.gguf',
  'lfm2.5-1.2b-instruct-q4_k_m.gguf',
  'lfm2.5-2.6b-q4_k_m.gguf',
  'gemma-3-1b-it-q4_k_m.gguf',
  'llama-3.2-3b-instruct-q4_k_m.gguf',
  'gemma-4-e2b-it-q4_k_m.gguf',
]);

const KNOWN_SENSES_FILENAMES = new Set([
  'embeddinggemma-2-q8_0.gguf',
  'mmproj-embeddinggemma-2-q8_0.gguf',
]);

/**
 * Pure helper: classifies any `.gguf` filename on disk or freshly imported via Android file picker
 * into catalog Brain LLM, catalog Unified Senses, Custom Imported LLM (loadable on Slot 1), or unknown.
 */
export function classifyGgufFilename(filename: string): ClassifiedGgufKind {
  const lower = filename.trim().toLowerCase();
  if (!lower.endsWith('.gguf')) {
    return 'unknown';
  }
  if (
    KNOWN_SENSES_FILENAMES.has(lower) ||
    lower.includes('embeddinggemma') ||
    lower.startsWith('mmproj-')
  ) {
    return 'catalog_senses';
  }
  if (KNOWN_CATALOG_LLM_FILENAMES.has(lower)) {
    return 'catalog_llm';
  }
  return 'custom_llm';
}
