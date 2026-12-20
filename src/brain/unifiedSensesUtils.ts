/**
 * Pure Utilities for Unified Multimodal Senses (`onnx-community/embeddinggemma-2-ONNX`)
 * ------------------------------------------------------------------------------------
 * Zero DOM/WebWorker dependencies so every prefix rule, quantization safety guard,
 * NaN/Inf check, L2 normalization, and cross-modal dot-product scoring path is
 * deterministically unit-tested under `node:test`.
 */

export const UNIFIED_EMBEDDING_MODEL_ID = 'onnx-community/embeddinggemma-2-ONNX';
export const UNIFIED_EMBED_DIM = 768;

/**
 * EmbeddingGemma 2 overflows FP16 into NaN — NEVER offer `fp16` or `q4f16`.
 * Only `q4` (~284 MB: ~175 MB text + ~109 MB vision) and `q8` (~500 MB+) are safe.
 */
export const UNIFIED_ALLOWED_DTYPES = ['q4', 'q8'] as const;
export type UnifiedQuantizationDtype = (typeof UNIFIED_ALLOWED_DTYPES)[number];
export type UnifiedBackendPref = 'wasm' | 'webgpu';
export const DEFAULT_UNIFIED_BACKEND: UnifiedBackendPref = 'wasm';
export const PROGRESS_THROTTLE_MS = 250;

export function sleepMs(ms: number): Promise<void> {
  if (ms <= 0) return Promise.resolve();
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Throttles worker `progress` postMessage events to at most once every `minIntervalMs` (250ms),
 * while ALWAYS letting `done`, `ready`, `error`, `compiling`, `100%`, and forced events pass immediately.
 */
export function shouldEmitThrottledProgress(params: {
  key: string;
  nowMs: number;
  lastEmitByKey: Map<string, number>;
  force?: boolean;
  phase?: string;
  progress?: number;
  status?: string;
  minIntervalMs?: number;
}): boolean {
  const {
    key,
    nowMs,
    lastEmitByKey,
    force = false,
    phase,
    progress = 0,
    status,
    minIntervalMs = PROGRESS_THROTTLE_MS,
  } = params;

  const isTerminalOrCritical =
    force ||
    phase === 'compiling' ||
    progress >= 100 ||
    status === 'done' ||
    status === 'ready' ||
    status === 'error';

  if (isTerminalOrCritical) {
    lastEmitByKey.set(key, nowMs);
    return true;
  }

  const last = lastEmitByKey.get(key);
  if (last === undefined || nowMs - last >= minIntervalMs) {
    lastEmitByKey.set(key, nowMs);
    return true;
  }
  return false;
}

export interface UnifiedDtypeOptionMeta {
  id: UnifiedQuantizationDtype;
  label: string;
  approxTotalMb: number;
  detail: string;
}

export const UNIFIED_DTYPE_OPTIONS: ReadonlyArray<UnifiedDtypeOptionMeta> = [
  {
    id: 'q4',
    label: 'q4 (~284 MB · Recommended & Fastest)',
    approxTotalMb: 284,
    detail: '~175 MB text + ~109 MB vision (audio encoder skipped) · WebGPU with /ort/ WASM fallback',
  },
  {
    id: 'q8',
    label: 'q8 (~500 MB+ · High Precision)',
    approxTotalMb: 520,
    detail: '8-bit text + vision shared 768d space (audio encoder skipped) · WebGPU with /ort/ WASM fallback',
  },
];

export type UnifiedTextPurpose = 'query' | 'document' | 'classification';

export interface CrossModalMemoryCandidate {
  id: string;
  kind: 'diary' | 'fact' | 'nickname' | 'mailbox' | 'drawing';
  label: string;
  text: string;
  embedding: Float32Array | readonly number[];
}

export interface CrossModalMatchResult {
  id: string;
  kind: CrossModalMemoryCandidate['kind'];
  label: string;
  text: string;
  similarity: number;
}

export function isUnifiedModelId(modelId: string): boolean {
  return modelId.toLowerCase().includes('embeddinggemma-2');
}

export function isSafeUnifiedDtype(dtype: string): dtype is UnifiedQuantizationDtype {
  return dtype === 'q4' || dtype === 'q8';
}

export function coerceUnifiedDtype(dtype: string | null | undefined): UnifiedQuantizationDtype {
  return dtype === 'q8' ? 'q8' : 'q4';
}

/**
 * EmbeddingGemma 2 exact task prefixes (shared 768-dim space):
 * - Queries / user chat / active search: `task: search result | query: ${text}`
 * - Stored Episodic Diary memories, Concept Graph facts, & mailbox notes: `title: ${title || 'none'} | text: ${content}`
 * - Scene/sketch candidate labels for zero-shot scoring: `task: classification | query: ${label}`
 * - Images: NEVER add text prefixes (handled separately via `processor(null, [rawImage])`).
 */
export function formatUnifiedQueryText(text: string): string {
  const clean = text.replace(/\s+/g, ' ').trim();
  return `task: search result | query: ${clean}`;
}

export function formatUnifiedDocumentText(content: string, title?: string | null): string {
  const cleanTitle = (title ?? '').replace(/\s+/g, ' ').trim() || 'none';
  const cleanContent = content.replace(/\s+/g, ' ').trim();
  return `title: ${cleanTitle} | text: ${cleanContent}`;
}

export function formatUnifiedClassificationText(label: string): string {
  const clean = label.replace(/\s+/g, ' ').trim();
  return `task: classification | query: ${clean}`;
}

export function formatUnifiedTextForPurpose(
  text: string,
  purpose: UnifiedTextPurpose = 'query',
  title?: string | null,
): string {
  if (purpose === 'document') return formatUnifiedDocumentText(text, title);
  if (purpose === 'classification') return formatUnifiedClassificationText(text);
  return formatUnifiedQueryText(text);
}

/**
 * Validates that a vector contains zero NaN / Infinity values and non-zero norm.
 */
export function hasNonFiniteValues(vec: ArrayLike<number>): boolean {
  for (let i = 0; i < vec.length; i++) {
    if (!Number.isFinite(vec[i])) return true;
  }
  return false;
}

/**
 * L2-normalizes a raw embedding into a target-dim `Float32Array`.
 * Returns `null` if the input contains `NaN`/`Infinity` (catches fp16 overflow or corrupt tensors)
 * or if the vector norm is effectively zero.
 */
export function l2NormalizeStrict(
  raw: ArrayLike<number>,
  targetDim = UNIFIED_EMBED_DIM,
): Float32Array | null {
  if (!raw || raw.length === 0) return null;
  if (hasNonFiniteValues(raw)) return null;

  const out = new Float32Array(targetDim);
  const copyLen = Math.min(raw.length, targetDim);
  let normSq = 0;
  for (let i = 0; i < copyLen; i++) {
    const v = raw[i];
    out[i] = v;
    normSq += v * v;
  }
  if (!Number.isFinite(normSq) || normSq < 1e-12) return null;

  const inv = 1 / Math.sqrt(normSq);
  for (let i = 0; i < copyLen; i++) {
    out[i] *= inv;
  }
  return out;
}

/**
 * Plain dot product between two L2-normalized vectors (handles 768d vs 1024d padded vectors safely
 * by comparing over `Math.min(a.length, b.length)`).
 */
export function dotProductSafe(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = Math.min(a.length, b.length);
  if (n === 0) return 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const va = a[i];
    const vb = b[i];
    if (!Number.isFinite(va) || !Number.isFinite(vb)) return 0;
    sum += va * vb;
  }
  return Number.isFinite(sum) ? sum : 0;
}

/**
 * Scores a 768-dim visual vector against pre-encoded 768-dim candidate label vectors
 * using plain dot product + temperature-calibrated softmax probabilities for crisp Top-K ranking.
 */
export function scoreUnifiedImageAgainstLabels(
  imageVec: ArrayLike<number>,
  labelVectors: ReadonlyArray<{ label: string; vector: ArrayLike<number> }>,
  temperature = 14,
): Array<{ label: string; score: number; rawDot: number }> {
  if (!imageVec || labelVectors.length === 0) return [];
  const rawDots = labelVectors.map((item) => ({
    label: item.label,
    rawDot: dotProductSafe(imageVec, item.vector),
  }));

  let maxScaled = -Infinity;
  const scaled = rawDots.map((r) => {
    const s = r.rawDot * temperature;
    if (s > maxScaled) maxScaled = s;
    return s;
  });

  let sumExp = 0;
  const exps = scaled.map((s) => {
    const e = Math.exp(Math.max(-40, Math.min(40, s - maxScaled)));
    sumExp += e;
    return e;
  });

  const denom = sumExp > 0 ? sumExp : 1;
  return rawDots
    .map((r, idx) => ({
      label: r.label,
      score: exps[idx] / denom,
      rawDot: r.rawDot,
    }))
    .sort((a, b) => b.rawDot - a.rawDot);
}

export const MIN_VISION_COSINE_SIMILARITY = 0.26;
export const MIN_VISION_SCORE_THRESHOLD = 0.36;
export const MIN_VISION_RAW_MARGIN = 0.035;
export const MIN_VISION_SCORE_MARGIN = 0.08;

/**
 * Gates ranked Slot 2 vision label scores by BOTH absolute cosine similarity AND
 * top-1 vs. top-2 confidence margin. When confidence or margin is too low, returns `[]`
 * so downstream prompts omit the sensory line instead of injecting a noisy hallucination.
 */
export function selectConfidentVisionMatches(
  ranked: ReadonlyArray<{ label: string; score: number; rawDot?: number }>,
  options: {
    minRawDot?: number;
    minScore?: number;
    minRawMargin?: number;
    minScoreMargin?: number;
    topK?: number;
  } = {},
): Array<{ label: string; score: number; rawDot?: number }> {
  if (!ranked || ranked.length === 0) return [];
  const minRawDot = options.minRawDot ?? MIN_VISION_COSINE_SIMILARITY;
  const minScore = options.minScore ?? MIN_VISION_SCORE_THRESHOLD;
  const minRawMargin = options.minRawMargin ?? MIN_VISION_RAW_MARGIN;
  const minScoreMargin = options.minScoreMargin ?? MIN_VISION_SCORE_MARGIN;
  const topK = options.topK ?? 3;

  const top1 = ranked[0];
  const top2 = ranked[1];
  if (!top1 || !Number.isFinite(top1.score)) return [];

  const hasRawDot = typeof top1.rawDot === 'number' && Number.isFinite(top1.rawDot);
  if (hasRawDot && top1.rawDot! < minRawDot) {
    return [];
  }
  if (top1.score < minScore) {
    return [];
  }

  if (top2 && Number.isFinite(top2.score)) {
    const scoreMargin = top1.score - top2.score;
    const rawMargin =
      hasRawDot && typeof top2.rawDot === 'number' && Number.isFinite(top2.rawDot)
        ? top1.rawDot! - top2.rawDot
        : null;
    const passesRawMargin = rawMargin === null ? true : rawMargin >= minRawMargin;
    const passesScoreMargin = scoreMargin >= minScoreMargin;
    if (!passesRawMargin || !passesScoreMargin) {
      return [];
    }
  }

  return ranked.slice(0, Math.max(1, topK));
}

/**
 * True Cross-Modal Recall: scores a 768-dim image vector directly against stored 768-dim
 * text Episodic Diary memories, taught facts/nicknames, and mailbox notes in the shared space!
 * Enforces BOTH minimum cosine similarity AND top-1 vs. top-2 confidence margin when borderline.
 */
export function matchCrossModalMemories(
  visualVec768: ArrayLike<number>,
  candidates: ReadonlyArray<CrossModalMemoryCandidate>,
  topK = 3,
  minSimilarity = 0.28,
  minTopMargin = 0.03,
): CrossModalMatchResult[] {
  if (!visualVec768 || visualVec768.length === 0 || candidates.length === 0) return [];

  const scored: CrossModalMatchResult[] = [];
  for (const c of candidates) {
    if (!c.embedding || c.embedding.length === 0) continue;
    const sim = dotProductSafe(visualVec768, c.embedding);
    if (sim >= minSimilarity) {
      scored.push({
        id: c.id,
        kind: c.kind,
        label: c.label,
        text: c.text,
        similarity: sim,
      });
    }
  }
  scored.sort((a, b) => b.similarity - a.similarity);
  if (scored.length === 0) return [];

  // When borderline (below strong 0.46 similarity) and multiple memories tie within minTopMargin,
  // omit all noisy guesses instead of injecting a random memory.
  if (
    scored.length > 1 &&
    scored[0].similarity < 0.46 &&
    scored[0].similarity - scored[1].similarity < minTopMargin
  ) {
    return [];
  }

  return scored.slice(0, Math.max(1, topK));
}
