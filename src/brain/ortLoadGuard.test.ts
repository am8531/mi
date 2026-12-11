import assert from 'node:assert/strict';
import test from 'node:test';
import {
  configureLocalOrtWasm,
  extractFileNameFromUrl,
  fetchWithStallGuard,
  formatSessionInitStage,
  formatWarmupCompleteStage,
  formatWeightsReadyStage,
  isLocalAssetUrl,
  isNetworkStallError,
  type FetchErrorInfo,
} from './ortLoadGuard';

test('configureLocalOrtWasm points wasmPaths at local /ort/ with 1 thread and proxy=false', () => {
  const mockEnv = {
    backends: {
      onnx: {
        wasm: {
          wasmPaths: { mjs: 'https://cdn.jsdelivr.net/foo.mjs', wasm: 'https://cdn.jsdelivr.net/foo.wasm' } as
            | string
            | Record<string, string>,
          numThreads: 4,
          proxy: true,
        },
      },
    },
  };

  const base = configureLocalOrtWasm(mockEnv, 'https://localhost');
  assert.equal(base, 'https://localhost/ort/');
  assert.equal(mockEnv.backends.onnx.wasm.wasmPaths, 'https://localhost/ort/');
  assert.equal(mockEnv.backends.onnx.wasm.numThreads, 1);
  assert.equal(mockEnv.backends.onnx.wasm.proxy, false);

  const fallbackBase = configureLocalOrtWasm(mockEnv, undefined);
  assert.equal(fallbackBase, '/ort/');
  assert.equal(mockEnv.backends.onnx.wasm.wasmPaths, '/ort/');
});

test('stage telemetry formatters emit exact [1/3], [2/3], [3/3] Runtime Log messages', () => {
  assert.equal(formatWeightsReadyStage(true), '[1/3] Weights ready (cache)');
  assert.equal(formatWeightsReadyStage(false), '[1/3] Weights ready (net)');
  assert.equal(
    formatSessionInitStage('wasm', 'q8'),
    '[2/3] Initializing ONNX session (wasm/q8)...',
  );
  assert.equal(
    formatSessionInitStage('webgpu', 'fp32'),
    '[2/3] Initializing ONNX session (webgpu/fp32)...',
  );
  assert.equal(formatWarmupCompleteStage(42.4), '[3/3] Warmup complete in 42ms');
  assert.equal(formatWarmupCompleteStage(0), '[3/3] Warmup complete in 1ms');
});

test('isLocalAssetUrl distinguishes local /ort/ assets from remote Hugging Face URLs', () => {
  assert.equal(isLocalAssetUrl('/ort/ort-wasm-simd-threaded.wasm', 'http://localhost:3000'), true);
  assert.equal(
    isLocalAssetUrl('http://localhost:3000/ort/ort-wasm-simd-threaded.mjs', 'http://localhost:3000'),
    true,
  );
  assert.equal(
    isLocalAssetUrl(
      'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/onnx/model_quantized.onnx',
      'http://localhost:3000',
    ),
    false,
  );
});

test('fetchWithStallGuard allows slow-but-steady multi-chunk downloads exceeding stallTimeoutMs total', async () => {
  const chunks = [
    new Uint8Array([1, 2, 3]),
    new Uint8Array([4, 5, 6]),
    new Uint8Array([7, 8, 9]),
    new Uint8Array([10, 11, 12]),
  ];

  // Total stream duration ~160ms, stall timeout = 80ms, each chunk arrives every 40ms -> MUST succeed!
  const fakeFetch = async () => {
    let idx = 0;
    const stream = new ReadableStream<Uint8Array>({
      async pull(controller) {
        if (idx >= chunks.length) {
          controller.close();
          return;
        }
        await new Promise((r) => setTimeout(r, 35));
        controller.enqueue(chunks[idx++]);
      },
    });
    return new Response(stream, { status: 200 });
  };

  const res = await fetchWithStallGuard(
    fakeFetch,
    'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/onnx/model_quantized.onnx',
    undefined,
    { stallTimeoutMs: 90, origin: 'http://localhost:3000' },
  );
  const buf = new Uint8Array(await res.arrayBuffer());
  assert.equal(buf.length, 12);
  assert.deepEqual(Array.from(buf), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
});

test('fetchWithStallGuard aborts remote stream when 0 bytes arrive for stallTimeoutMs', async () => {
  const fakeFetch = async () => {
    let sentFirst = false;
    const stream = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (!sentFirst) {
          sentFirst = true;
          controller.enqueue(new Uint8Array([9, 9]));
          return;
        }
        // Stall forever (0 bytes)
        return new Promise<void>(() => {});
      },
    });
    return new Response(stream, { status: 200 });
  };

  const res = await fetchWithStallGuard(
    fakeFetch,
    'https://huggingface.co/Xenova/clip-vit-base-patch16/resolve/main/onnx/model_quantized.onnx',
    undefined,
    { stallTimeoutMs: 60, origin: 'http://localhost:3000' },
  );

  await assert.rejects(
    async () => {
      await res.arrayBuffer();
    },
    (err: unknown) => isNetworkStallError(err),
  );
});

test('fetchWithStallGuard aborts remote headers if initial response stalls with 0 bytes', async () => {
  const fakeFetch = (_url: string | URL, init?: RequestInit) =>
    new Promise<Response>((_resolve, reject) => {
      init?.signal?.addEventListener('abort', () => {
        reject(new DOMException('Aborted', 'AbortError'));
      });
    });

  await assert.rejects(
    () =>
      fetchWithStallGuard(
        fakeFetch,
        'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/config.json',
        undefined,
        { stallTimeoutMs: 50, origin: 'http://localhost:3000' },
      ),
    (err: unknown) => isNetworkStallError(err),
  );
});

test('fetchWithStallGuard honors explicit user cancellation immediately as AbortError', async () => {
  const userCtrl = new AbortController();
  const fakeFetch = (_url: string | URL, init?: RequestInit) =>
    new Promise<Response>((_resolve, reject) => {
      init?.signal?.addEventListener('abort', () => {
        reject(new DOMException('Aborted', 'AbortError'));
      });
    });

  setTimeout(() => userCtrl.abort(), 20);

  await assert.rejects(
    () =>
      fetchWithStallGuard(
        fakeFetch,
        'https://huggingface.co/Xenova/bge-base-en-v1.5/resolve/main/config.json',
        undefined,
        { userSignal: userCtrl.signal, stallTimeoutMs: 5000, origin: 'http://localhost:3000' },
      ),
    (err: unknown) => err instanceof DOMException && err.name === 'AbortError',
  );
});

test('extractFileNameFromUrl and fetchWithStallGuard report HTTP >= 400 and network errors via onFetchError', async () => {
  assert.equal(
    extractFileNameFromUrl(
      'https://huggingface.co/onnx-community/LFM2.5-350M-ONNX/resolve/main/onnx/model_q4.onnx_data?download=true',
    ),
    'onnx/model_q4.onnx_data',
  );

  const errors: FetchErrorInfo[] = [];
  const fake404 = async () => new Response('Not Found', { status: 404, statusText: 'Not Found' });
  const res = await fetchWithStallGuard(
    fake404,
    'https://huggingface.co/onnx-community/LFM2.5-350M-ONNX/resolve/main/onnx/model_q4.onnx_data',
    undefined,
    {
      origin: 'http://localhost:3000',
      onFetchError: (info) => errors.push(info),
    },
  );
  assert.equal(res.status, 404);
  assert.equal(errors.length, 1);
  assert.equal(errors[0].fileName, 'onnx/model_q4.onnx_data');
  assert.equal(errors[0].status, 404);

  const netErrors: FetchErrorInfo[] = [];
  const fakeNetErr = async () => {
    throw new TypeError('Failed to fetch');
  };
  await assert.rejects(
    () =>
      fetchWithStallGuard(
        fakeNetErr,
        'https://huggingface.co/onnx-community/LFM2.5-350M-ONNX/resolve/main/onnx/model_q4.onnx_data',
        undefined,
        {
          origin: 'http://localhost:3000',
          onFetchError: (info) => netErrors.push(info),
        },
      ),
  );
  assert.equal(netErrors.length, 1);
  assert.equal(netErrors[0].status, null);
  assert.ok(netErrors[0].error.includes('Failed to fetch'));
});

