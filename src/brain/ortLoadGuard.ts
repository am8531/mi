/**
 * Local ONNX Runtime WASM Config, Network-Stall Fetch Guard & Stage Telemetry (`ortLoadGuard.ts`)
 * ------------------------------------------------------------------------------------------------
 * Pure, unit-tested helpers shared by `onnxSensesWorker.ts` and `voiceWorker.ts`:
 *  1. Configures ONNX Runtime Web to load `.wasm` / `ort-wasm*.mjs` strictly from local `/ort/`
 *     with `numThreads = 1` and `proxy = false` (zero CDN fetches, zero nested sub-workers).
 *  2. Wraps `fetch()` so ONLY a network stall with 0 bytes received for `20s` aborts—never
 *     killing local WASM/WebGPU ONNX session compilation or slow-but-active downloads.
 *  3. Formats consistent `[1/3]`, `[2/3]`, `[3/3]` Runtime Log telemetry lines.
 */

export const NETWORK_STALL_TIMEOUT_MS = 20_000;
export const HEADER_REDIRECT_TIMEOUT_MS = 45_000;
export const STREAM_CHUNK_STALL_TIMEOUT_MS = 30_000;

export interface FetchErrorInfo {
  url: string;
  fileName: string;
  status: number | null;
  error: string;
}

export function extractFileNameFromUrl(urlStr: string): string {
  try {
    const clean = urlStr.split('?')[0].split('#')[0];
    const resolveMatch = clean.match(/\/resolve\/[^/]+\/(.+)$/i);
    if (resolveMatch) return decodeURIComponent(resolveMatch[1]);
    const parts = clean.split('/').filter(Boolean);
    return decodeURIComponent(parts[parts.length - 1] ?? urlStr);
  } catch {
    return urlStr;
  }
}

export interface OnnxWasmConfigTarget {
  backends?: {
    onnx?: {
      wasm?: {
        wasmPaths?: string | Record<string, string>;
        numThreads?: number;
        proxy?: boolean;
      };
    };
  };
}

/**
 * Configures Transformers.js / ONNX Runtime Web WASM backend to use locally bundled `/ort/`
 * assets with single-threaded, non-proxied execution (prevents Android WebView nested sub-worker hangs).
 */
export function configureLocalOrtWasm(
  envObj: OnnxWasmConfigTarget,
  origin?: string,
): string {
  const baseUrl =
    origin && origin !== 'null'
      ? new URL('/ort/', origin).href
      : '/ort/';
  try {
    const onnxWasm = envObj.backends?.onnx?.wasm;
    if (onnxWasm) {
      onnxWasm.wasmPaths = baseUrl;
      onnxWasm.numThreads = 1;
      onnxWasm.proxy = false;
    }
  } catch {
    /* ignore if backend config is frozen */
  }
  return baseUrl;
}

export function formatWeightsReadyStage(fromCache: boolean): string {
  return `[1/3] Weights ready (${fromCache ? 'cache' : 'net'})`;
}

export function formatSessionInitStage(device: string, dtype: string): string {
  return `[2/3] Initializing ONNX session (${device}/${dtype})...`;
}

export function formatWarmupCompleteStage(warmupMs: number): string {
  const ms = Math.max(1, Math.round(warmupMs));
  return `[3/3] Warmup complete in ${ms}ms`;
}

export function isLocalAssetUrl(urlStr: string, origin?: string): boolean {
  if (!urlStr) return false;
  if (urlStr.startsWith('/') || urlStr.startsWith('blob:') || urlStr.startsWith('data:')) {
    return true;
  }
  if (origin && origin !== 'null') {
    try {
      const parsed = new URL(urlStr, origin);
      if (parsed.origin === origin) return true;
    } catch {
      /* ignore */
    }
  }
  return false;
}

function createNetworkStallError(timeoutMs: number): Error {
  const secs = Math.max(1, Math.round(timeoutMs / 1000));
  const err = new Error(`Network fetch stalled (0 bytes received for ${secs}s).`);
  err.name = 'NetworkStallError';
  return err;
}

export function isNetworkStallError(err: unknown): boolean {
  if (!err) return false;
  if (err instanceof Error && err.name === 'NetworkStallError') return true;
  const msg = (err instanceof Error ? err.message : String(err)).toLowerCase();
  return msg.includes('network fetch stalled');
}

/**
 * Wraps a `fetch` call so:
 *  - User cancellation via `userSignal` aborts immediately as `AbortError`.
 *  - Local same-origin assets (like `/ort/*.wasm`) bypass the remote stall guard.
 *  - Large >100 MB Hugging Face / Xet redirects stream cleanly with zero double-buffering
 *    and generous header/redirect (`45s`) + per-chunk (`30s`) stall grace periods.
 *  - Reports HTTP >= 400 and network errors via optional `onFetchError` callback.
 */
export async function fetchWithStallGuard(
  baseFetch: (input: string | URL, init?: RequestInit) => Promise<Response>,
  input: string | URL,
  init: RequestInit | undefined,
  options: {
    userSignal?: AbortSignal | null;
    stallTimeoutMs?: number;
    headerTimeoutMs?: number;
    origin?: string;
    onFetchError?: (info: FetchErrorInfo) => void;
  } = {},
): Promise<Response> {
  const urlStr = typeof input === 'string' ? input : input.toString();
  const fileName = extractFileNameFromUrl(urlStr);
  const userSignal = options.userSignal ?? null;
  const chunkTimeoutMs = options.stallTimeoutMs ?? STREAM_CHUNK_STALL_TIMEOUT_MS;
  const headerTimeoutMs =
    options.headerTimeoutMs ?? options.stallTimeoutMs ?? HEADER_REDIRECT_TIMEOUT_MS;

  if (userSignal?.aborted) {
    throw new DOMException('Download cancelled by user', 'AbortError');
  }

  // Local bundled assets (e.g. /ort/*.wasm) never need a remote network stall watchdog
  if (isLocalAssetUrl(urlStr, options.origin)) {
    return baseFetch(input, init);
  }

  const internalCtrl = new AbortController();
  let stalled = false;
  let activeTimeoutMs = headerTimeoutMs;
  let stallTimer: ReturnType<typeof setTimeout> | null = null;

  const clearStallTimer = () => {
    if (stallTimer !== null) {
      clearTimeout(stallTimer);
      stallTimer = null;
    }
  };

  const armStallTimer = (timeoutMs: number, onStall?: () => void) => {
    clearStallTimer();
    activeTimeoutMs = timeoutMs;
    stallTimer = setTimeout(() => {
      stalled = true;
      try {
        internalCtrl.abort();
      } catch {
        /* ignore */
      }
      onStall?.();
    }, timeoutMs);
  };

  const onUserAbort = () => {
    clearStallTimer();
    try {
      internalCtrl.abort();
    } catch {
      /* ignore */
    }
  };

  if (userSignal) {
    userSignal.addEventListener('abort', onUserAbort, { once: true });
  }

  const upstreamSignal = init?.signal;
  const onUpstreamAbort = () => {
    clearStallTimer();
    try {
      internalCtrl.abort();
    } catch {
      /* ignore */
    }
  };
  if (upstreamSignal) {
    if (upstreamSignal.aborted) {
      onUpstreamAbort();
    } else {
      upstreamSignal.addEventListener('abort', onUpstreamAbort, { once: true });
    }
  }

  const detachAbortListeners = () => {
    if (userSignal) userSignal.removeEventListener('abort', onUserAbort);
    if (upstreamSignal) upstreamSignal.removeEventListener('abort', onUpstreamAbort);
  };

  armStallTimer(headerTimeoutMs);
  let response: Response;
  try {
    response = await baseFetch(input, {
      ...init,
      signal: internalCtrl.signal,
    });
  } catch (err) {
    clearStallTimer();
    detachAbortListeners();
    if (stalled) {
      const stallErr = createNetworkStallError(activeTimeoutMs);
      options.onFetchError?.({
        url: urlStr,
        fileName,
        status: null,
        error: stallErr.message,
      });
      throw stallErr;
    }
    if (userSignal?.aborted) {
      throw new DOMException('Download cancelled by user', 'AbortError');
    }
    const errMsg = err instanceof Error ? err.message : String(err);
    options.onFetchError?.({
      url: urlStr,
      fileName,
      status: null,
      error: errMsg,
    });
    throw err;
  }

  clearStallTimer();

  if (!response.ok && response.status >= 400) {
    options.onFetchError?.({
      url: urlStr,
      fileName,
      status: response.status,
      error: response.statusText || `HTTP ${response.status}`,
    });
  }

  if (!response.body || typeof response.body.getReader !== 'function') {
    detachAbortListeners();
    return response;
  }

  // Zero-copy pass-through ReadableStream: streams >100 MB Hugging Face / Xet chunks directly
  // without buffering the response body twice in RAM.
  const reader = response.body.getReader();
  const guardedStream = new ReadableStream<Uint8Array>({
    async pull(controller) {
      armStallTimer(chunkTimeoutMs, () => {
        const stallErr = createNetworkStallError(chunkTimeoutMs);
        options.onFetchError?.({
          url: urlStr,
          fileName,
          status: response.status,
          error: stallErr.message,
        });
        try {
          controller.error(stallErr);
        } catch {
          /* already closed/errored */
        }
        void reader.cancel().catch(() => {});
      });

      try {
        const { done, value } = await reader.read();
        clearStallTimer();
        if (done) {
          detachAbortListeners();
          controller.close();
          return;
        }
        if (value && value.byteLength > 0) {
          controller.enqueue(value);
        }
      } catch (err) {
        clearStallTimer();
        detachAbortListeners();
        if (stalled) {
          const stallErr = createNetworkStallError(chunkTimeoutMs);
          controller.error(stallErr);
          return;
        }
        if (userSignal?.aborted) {
          controller.error(new DOMException('Download cancelled by user', 'AbortError'));
          return;
        }
        const errMsg = err instanceof Error ? err.message : String(err);
        options.onFetchError?.({
          url: urlStr,
          fileName,
          status: response.status,
          error: errMsg,
        });
        controller.error(err);
      }
    },
    cancel(reason) {
      clearStallTimer();
      detachAbortListeners();
      return reader.cancel(reason);
    },
  });

  return new Response(guardedStream, {
    status: response.status,
    statusText: response.statusText,
    headers: response.headers,
  });
}
