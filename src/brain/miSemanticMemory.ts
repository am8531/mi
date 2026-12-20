/**
 * Semantic & Concept-Graph Episodic Recall (`miSemanticMemory.ts`)
 * ----------------------------------------------------------------
 * Pure-TypeScript hybrid semantic memory engine replacing naive hash-only matching:
 *  - Curated lightweight semantic concept clusters (affection, art, sky, play,
 *    apology, sleep, meadow, memory) so paraphrased queries recall related memories
 *  - Character 3-gram Dice overlap for morphological & typo resilience
 *  - Corpus TF-IDF cosine similarity across tokenized memory entries
 *  - Ranked strictly by:
 *      0.55 * semanticSimilarity + 0.25 * emotionalSalience + 0.20 * recencyDecay
 *  - Merges top Core Memories + Episodic Memories for chat replies, Dream
 *    Consolidation passes, and Mailbox Letters.
 *
 * Pure functions have zero DOM/WebGL dependencies and can run both inside the
 * dedicated Web Worker (`miBrainWorkerThread.ts`) and on the main thread fallback.
 */

import type { MemoryItem } from '../types';

export interface SemanticConceptCluster {
  readonly id: string;
  readonly label: string;
  readonly terms: readonly string[];
}

export const SEMANTIC_CONCEPT_CLUSTERS: readonly SemanticConceptCluster[] = [
  {
    id: 'affection',
    label: 'Affection & Warmth',
    terms: [
      'affection', 'hug', 'hugs', 'hugging', 'warm', 'warmth', 'comfort', 'cozy',
      'hold', 'embrace', 'cuddle', 'pat', 'pet', 'caress', 'gentle', 'soft',
      'sweet', 'love', 'fond', 'miss', 'missed', 'heart', 'close', 'safe',
      'kind', 'tender', 'blush', 'snuggle', 'stay',
    ],
  },
  {
    id: 'art',
    label: 'Art & Sketching',
    terms: [
      'art', 'draw', 'drew', 'drawing', 'sketch', 'sketched', 'sketching',
      'easel', 'doodle', 'doodles', 'paint', 'brush', 'ink', 'chalk', 'canvas',
      'picture', 'paper', 'crayon', 'color', 'portrait', 'patch', 'floor',
      'illustration', 'lines', 'masterpiece', 'flower', 'star', 'cat',
    ],
  },
  {
    id: 'sky',
    label: 'Sky, Night & Weather',
    terms: [
      'sky', 'night', 'stars', 'starlight', 'fireflies', 'firefly', 'rain',
      'drizzle', 'sun', 'sunlight', 'moon', 'crescent', 'sunset', 'dusk',
      'dawn', 'morning', 'twilight', 'cloud', 'clouds', 'breeze', 'wind',
      'petals', 'weather', 'lantern', 'glow', 'horizon', 'telescope',
    ],
  },
  {
    id: 'play',
    label: 'Play & Meadow Fun',
    terms: [
      'play', 'ball', 'kick', 'catch', 'pass', 'bounce', 'chimes', 'melody',
      'walk', 'stroll', 'meadow', 'run', 'chase', 'pinwheel', 'carousel',
      'blocks', 'tower', 'boat', 'puddle', 'game', 'fun', 'spin', 'wave',
      'together', 'explore', 'butterfly', 'butterflies', 'picnic', 'bench',
    ],
  },
  {
    id: 'apology',
    label: 'Apology & Tension',
    terms: [
      'apology', 'sorry', 'mad', 'angry', 'poke', 'poked', 'poking', 'forgive',
      'forgiven', 'grudge', 'grumpy', 'sulky', 'pouty', 'annoyed', 'oops',
      'accident', 'hurt', 'tease', 'teasing', 'rude', 'peace', 'truce', 'hmph',
    ],
  },
  {
    id: 'sleep',
    label: 'Sleep, Dreams & Rest',
    terms: [
      'sleep', 'sleepy', 'dream', 'dreams', 'dreaming', 'tired', 'quiet',
      'rest', 'resting', 'nap', 'napping', 'drowsy', 'yawn', 'blanket',
      'cushion', 'peaceful', 'calm', 'still', 'goodnight', 'lullaby', 'slumber',
    ],
  },
  {
    id: 'identity',
    label: 'Identity & Promises',
    terms: [
      'name', 'called', 'remember', 'memory', 'promise', 'promised', 'letter',
      'mailbox', 'note', 'diary', 'secret', 'favorite', 'favourite', 'friend',
      'always', 'never', 'birthday', 'home', 'story',
    ],
  },
] as const;

const STOP_WORDS = new Set([
  'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
  'to', 'of', 'on', 'in', 'at', 'for', 'with', 'and', 'or', 'but', 'so',
  'it', 'its', 'my', 'me', 'i', 'you', 'your', 'we', 'us', 'our', 'that',
  'this', 'these', 'those', 'do', 'does', 'did', 'have', 'has', 'had',
  'can', 'could', 'would', 'should', 'will', 'just', 'like', 'about',
  'very', 'really', 'some', 'from', 'into', 'here', 'there', 'then',
]);

const TERM_TO_CLUSTERS = new Map<string, string[]>();
for (const cluster of SEMANTIC_CONCEPT_CLUSTERS) {
  for (const term of cluster.terms) {
    const existing = TERM_TO_CLUSTERS.get(term);
    if (existing) {
      if (!existing.includes(cluster.id)) existing.push(cluster.id);
    } else {
      TERM_TO_CLUSTERS.set(term, [cluster.id]);
    }
  }
}

export type SemanticMemoryTier = 'core' | 'episodic';

export interface SemanticMemoryRecord {
  id: string;
  text: string;
  tier: SemanticMemoryTier;
  /** 0..1 emotional significance (salience). */
  salience: number;
  createdAt: number;
  emotionTag?: string;
  strength?: number;
  topic?: string;
}

export interface SemanticMemoryHit {
  record: SemanticMemoryRecord;
  /** Combined score: 0.55 * semanticSimilarity + 0.25 * emotionalSalience + 0.20 * recencyDecay */
  score: number;
  semanticSimilarity: number;
  emotionalSalience: number;
  recencyDecay: number;
  matchedClusters: string[];
}

export interface DreamConsolidationOutput {
  coreInsights: string[];
  mailboxLetter: string;
  dominantCluster: string;
  consolidatedCount: number;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export function tokenizeSemanticText(text: string): string[] {
  const norm = (text || '')
    .toLowerCase()
    .replace(/['’]/g, '')
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!norm) return [];
  const raw = norm.split(' ').filter(Boolean);
  const filtered = raw.filter((t) => t.length >= 2 && !STOP_WORDS.has(t));
  return filtered.length > 0 ? filtered : raw;
}

function extractChar3Grams(tokens: readonly string[]): Set<string> {
  const grams = new Set<string>();
  for (const tok of tokens) {
    if (tok.length < 3) {
      grams.add(tok);
      continue;
    }
    const padded = `^${tok}$`;
    for (let i = 0; i <= padded.length - 3; i++) {
      grams.add(padded.slice(i, i + 3));
    }
  }
  return grams;
}

export function extractConceptClusterWeights(tokens: readonly string[]): Map<string, number> {
  const weights = new Map<string, number>();
  for (const tok of tokens) {
    const exact = TERM_TO_CLUSTERS.get(tok);
    if (exact) {
      for (const cid of exact) {
        weights.set(cid, (weights.get(cid) ?? 0) + 1.0);
      }
      continue;
    }
    // Lightweight stem/prefix fallback (e.g. "cuddled" -> "cuddle", "sketches" -> "sketch")
    if (tok.length >= 4) {
      for (const cluster of SEMANTIC_CONCEPT_CLUSTERS) {
        for (const term of cluster.terms) {
          if (
            term.length >= 4 &&
            (tok.startsWith(term) || term.startsWith(tok.slice(0, Math.min(tok.length, 5))))
          ) {
            weights.set(cluster.id, (weights.get(cluster.id) ?? 0) + 0.72);
            break;
          }
        }
      }
    }
  }
  return weights;
}

function cosineMapSimilarity(a: Map<string, number>, b: Map<string, number>): number {
  if (a.size === 0 || b.size === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (const [k, va] of a) {
    na += va * va;
    const vb = b.get(k);
    if (vb !== undefined) dot += va * vb;
  }
  for (const vb of b.values()) {
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 1e-8 ? clamp01(dot / denom) : 0;
}

function diceSetSimilarity(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 || b.size === 0) return 0;
  let inter = 0;
  for (const item of a) {
    if (b.has(item)) inter++;
  }
  return clamp01((2 * inter) / (a.size + b.size));
}

/**
 * Estimates emotional salience in [0.15..1.0] from explicit record metadata & lexical cues.
 */
export function computeEmotionalSalience(record: SemanticMemoryRecord): number {
  let base = Number.isFinite(record.salience) ? clamp01(record.salience) : 0.45;
  if (record.tier === 'core') {
    base = Math.max(base, 0.78);
  }
  const strength = Math.max(1, record.strength ?? 1);
  base += Math.min(0.18, (strength - 1) * 0.06);
  const tag = (record.emotionTag ?? '').toLowerCase();
  if (/hug|warm|love|teary|grudge|sorry|proud|joy|core|trust/.test(tag)) {
    base += 0.1;
  }
  return clamp01(base);
}

/**
 * Smooth exponential recency decay in [0.05..1.0] (half-life ~18h, core memories stay durable).
 */
export function computeRecencyDecay(
  createdAt: number,
  nowMs: number,
  tier: SemanticMemoryTier = 'episodic',
): number {
  const ageHours = Math.max(0, (nowMs - (createdAt || nowMs)) / 3_600_000);
  const halfLifeHours = tier === 'core' ? 120 : 18;
  const decay = Math.exp((-Math.LN2 * ageHours) / halfLifeHours);
  return clamp01(Math.max(tier === 'core' ? 0.35 : 0.05, decay));
}

/**
 * Converts `worldStore` `MemoryItem[]` + Hopfield hits into unified `SemanticMemoryRecord[]`.
 */
export function normalizeMemoryItemsToRecords(
  items: readonly MemoryItem[],
  extraEpisodic: readonly SemanticMemoryRecord[] = [],
): SemanticMemoryRecord[] {
  const out: SemanticMemoryRecord[] = [];
  for (const m of items) {
    const clean = (m.text || '').trim();
    if (!clean) continue;
    const isCore = m.kind === 'rule' || (m.strength ?? 1) >= 3;
    out.push({
      id: m.id,
      text: clean,
      tier: isCore ? 'core' : 'episodic',
      salience: isCore ? 0.8 : Math.min(0.75, 0.45 + ((m.strength ?? 1) - 1) * 0.12),
      createdAt: m.createdAt || Date.now(),
      strength: m.strength ?? 1,
      emotionTag: m.kind === 'rule' ? 'core' : 'episodic',
    });
  }
  for (const e of extraEpisodic) {
    if (!e.text?.trim()) continue;
    if (!out.some((x) => x.id === e.id || x.text.toLowerCase() === e.text.trim().toLowerCase())) {
      out.push(e);
    }
  }
  return out;
}

export type MemoryWriteSource = 'user_fact' | 'verified_event' | 'mi_reply' | 'llm_reflection';

const SPECULATIVE_MEMORY_RE =
  /\b(?:i think|maybe|probably|perhaps|might be|i guess|i wonder|i feel like|i was drawing|holding charcoal|sketching with charcoal|golden sunset|orange sunset)\b/i;
const LEAKED_ENUM_TOKEN_RE = /\b[a-z]+_[a-z0-9]+(?:_[a-z0-9]+)*\b/;

/**
 * Anti-hallucination factual memory gate:
 * - NEVER stores Mi's own speculative chat replies (`source === 'mi_reply'`) as high-priority factual memories.
 * - Allows verified user-stated facts (`user_fact`) and verified completed world events (`verified_event`).
 * - For `llm_reflection` / cognitive `MEM:` candidates, rejects speculative first-person guesses,
 *   known hallucinated props/sky phrases, and raw snake_case enum tokens.
 */
export function isEligibleFactualMemory(text: string, source: MemoryWriteSource): boolean {
  if (source === 'mi_reply') return false;
  const clean = (text || '').replace(/\s+/g, ' ').trim();
  if (clean.length < 4 || clean.length > 180) return false;
  if (LEAKED_ENUM_TOKEN_RE.test(clean)) return false;

  if (source === 'user_fact' || source === 'verified_event') {
    return true;
  }

  // `llm_reflection`: allow ONLY concise, grounded factual statements (never speculative Mi self-claims)
  if (SPECULATIVE_MEMORY_RE.test(clean)) return false;
  if (/^(?:mi|i)\s+(?:said|replied|told|whispered|imagined)\b/i.test(clean)) return false;
  return true;
}

/**
 * Hybrid Lexical + Concept-Cluster + Character 3-Gram + TF-IDF Cosine Retriever.
 * Ranks every candidate strictly by:
 *   `0.55 * semanticSimilarity + 0.25 * emotionalSalience + 0.20 * recencyDecay`
 */
export function rankSemanticMemories(
  query: string,
  records: readonly SemanticMemoryRecord[],
  options: {
    topK?: number;
    nowMs?: number;
    minSemanticSimilarity?: number;
  } = {},
): SemanticMemoryHit[] {
  const topK = options.topK ?? 4;
  const nowMs = options.nowMs ?? Date.now();
  const minSem = options.minSemanticSimilarity ?? 0.24;
  if (!query?.trim() || records.length === 0 || topK <= 0) return [];

  const qTokens = tokenizeSemanticText(query);
  if (qTokens.length === 0) return [];
  const qGrams = extractChar3Grams(qTokens);
  const qClusters = extractConceptClusterWeights(qTokens);

  // Build corpus document frequency for IDF weighting
  const docTokensList: string[][] = [];
  const df = new Map<string, number>();
  for (const rec of records) {
    const toks = tokenizeSemanticText(`${rec.text} ${rec.topic ?? ''}`);
    docTokensList.push(toks);
    const uniq = new Set(toks);
    for (const t of uniq) {
      df.set(t, (df.get(t) ?? 0) + 1);
    }
  }
  const N = Math.max(1, records.length);
  const idf = (term: string): number => Math.log((N + 1.5) / ((df.get(term) ?? 0) + 1)) + 1.0;

  const qTfIdf = new Map<string, number>();
  for (const t of qTokens) {
    qTfIdf.set(t, (qTfIdf.get(t) ?? 0) + idf(t));
  }

  const hits: SemanticMemoryHit[] = [];

  for (let i = 0; i < records.length; i++) {
    const rec = records[i];
    const dTokens = docTokensList[i];
    if (dTokens.length === 0) continue;

    // 1. TF-IDF cosine similarity
    const dTfIdf = new Map<string, number>();
    for (const t of dTokens) {
      dTfIdf.set(t, (dTfIdf.get(t) ?? 0) + idf(t));
    }
    const tfidfSim = cosineMapSimilarity(qTfIdf, dTfIdf);

    // 2. Semantic concept-cluster cosine similarity (catches paraphrases!)
    const dClusters = extractConceptClusterWeights(dTokens);
    const clusterSim = cosineMapSimilarity(qClusters, dClusters);

    // 3. Character 3-gram Dice overlap (morphological & typo resilience)
    const dGrams = extractChar3Grams(dTokens);
    const trigramSim = diceSetSimilarity(qGrams, dGrams);

    // Hybrid semantic similarity blends TF-IDF, concept clusters, and 3-grams
    // If concept clusters match strongly on paraphrased queries, honor that semantic bridge!
    const blended = clamp01(tfidfSim * 0.44 + clusterSim * 0.38 + trigramSim * 0.18);
    const semanticSimilarity = clamp01(Math.max(blended, clusterSim * 0.78, tfidfSim * 0.92));

    if (semanticSimilarity < minSem) continue;

    const emotionalSalience = computeEmotionalSalience(rec);
    const recencyDecay = computeRecencyDecay(rec.createdAt, nowMs, rec.tier);
    const score = clamp01(
      0.55 * semanticSimilarity + 0.25 * emotionalSalience + 0.20 * recencyDecay,
    );

    const matchedClusters: string[] = [];
    for (const cid of qClusters.keys()) {
      if (dClusters.has(cid)) matchedClusters.push(cid);
    }

    hits.push({
      record: rec,
      score,
      semanticSimilarity,
      emotionalSalience,
      recencyDecay,
      matchedClusters,
    });
  }

  hits.sort((a, b) => b.score - a.score);
  return hits.slice(0, topK);
}

const STATIC_SEED_LORE_RE =
  /quiet white paper world|sunlight filtering through|paper meadow|curious paper companion/i;

/**
 * Identifies built-in starter/lore entries that should not hijack live chat `Memory:` recall.
 */
export function isStaticSeedLoreMemory(text: string, id?: string): boolean {
  if (typeof id === 'string' && (id.startsWith('seed_') || id === 'mem_init_1')) {
    return true;
  }
  return STATIC_SEED_LORE_RE.test(text || '');
}

const MEMORY_RECALL_COOLDOWN_CALLS = 5;
let memoryRecallCallCounter = 0;
const memoryLastRecalledAtCall = new Map<string, number>();

export function resetSemanticMemoryCooldownForTests(): void {
  memoryRecallCallCounter = 0;
  memoryLastRecalledAtCall.clear();
}

/**
 * Merges top Core Memories + Episodic Memories into a compact grounded recall string
 * suitable for Slot 1 headers, built-in replies, and Dream Consolidation.
 * - Excludes static seed lore entries by default (`excludeSeedLore = true`).
 * - Uses strict default `minSemanticSimilarity = 0.42` so unrelated casual messages return empty.
 * - Enforces a 5-call per-memory cooldown (unless `ignoreCooldown: true`) so the same memory
 *   never repeats on consecutive turns.
 */
export function mergeCoreAndEpisodicRecall(
  query: string,
  records: readonly SemanticMemoryRecord[],
  options: {
    limit?: number;
    nowMs?: number;
    minSemanticSimilarity?: number;
    minTopMargin?: number;
    excludeSeedLore?: boolean;
    ignoreCooldown?: boolean;
  } = {},
): {
  hits: SemanticMemoryHit[];
  formattedHeader: string | null;
} {
  const limit = options.limit ?? 3;
  const nowMs = options.nowMs ?? Date.now();
  const minTopMargin = options.minTopMargin ?? 0.04;
  const excludeSeedLore = options.excludeSeedLore ?? true;
  const ignoreCooldown = options.ignoreCooldown ?? false;
  const currentCall = ignoreCooldown ? memoryRecallCallCounter : ++memoryRecallCallCounter;

  const eligibleRecords = records.filter((rec) => {
    if (excludeSeedLore && isStaticSeedLoreMemory(rec.text, rec.id)) {
      return false;
    }
    if (!ignoreCooldown) {
      const lastCall = memoryLastRecalledAtCall.get(rec.id);
      if (lastCall !== undefined && currentCall - lastCall <= MEMORY_RECALL_COOLDOWN_CALLS) {
        return false;
      }
    }
    return true;
  });

  const ranked = rankSemanticMemories(query, eligibleRecords, {
    topK: limit * 2,
    nowMs,
    minSemanticSimilarity: options.minSemanticSimilarity ?? 0.42,
  });

  if (ranked.length === 0) {
    return { hits: [], formattedHeader: null };
  }

  // If top-1 is borderline (< 0.56 score & < 0.42 semanticSimilarity) and nearly tied with top-2,
  // omit all noisy memories rather than injecting an arbitrary guess.
  if (
    ranked.length > 1 &&
    ranked[0].score < 0.56 &&
    ranked[0].semanticSimilarity < 0.42 &&
    ranked[0].score - ranked[1].score < minTopMargin
  ) {
    return { hits: [], formattedHeader: null };
  }

  const coreHits = ranked.filter((h) => h.record.tier === 'core');
  const episodicHits = ranked.filter((h) => h.record.tier === 'episodic');

  const merged: SemanticMemoryHit[] = [];
  if (coreHits[0]) merged.push(coreHits[0]);
  for (const h of episodicHits) {
    if (merged.length >= limit) break;
    if (!merged.some((m) => m.record.id === h.record.id)) merged.push(h);
  }
  for (const h of ranked) {
    if (merged.length >= limit) break;
    if (!merged.some((m) => m.record.id === h.record.id)) merged.push(h);
  }

  merged.sort((a, b) => b.score - a.score);
  const trimmed = merged.slice(0, limit);

  if (!ignoreCooldown && trimmed.length > 0) {
    for (const hit of trimmed) {
      memoryLastRecalledAtCall.set(hit.record.id, currentCall);
    }
    if (memoryLastRecalledAtCall.size > 200) {
      for (const [id, lastCall] of memoryLastRecalledAtCall) {
        if (currentCall - lastCall > MEMORY_RECALL_COOLDOWN_CALLS) {
          memoryLastRecalledAtCall.delete(id);
        }
      }
    }
  }

  const formattedHeader =
    trimmed.length > 0
      ? trimmed
          .map((h) => h.record.text.trim().slice(0, 46))
          .join(' / ')
          .slice(0, 148)
      : null;

  return { hits: trimmed, formattedHeader };
}

/**
 * Dream Consolidation & Mailbox Letter Generator:
 * Clusters recent episodic memories + core memories into a warm lowercase Mi reflection.
 */
export function runDreamConsolidation(
  records: readonly SemanticMemoryRecord[],
  nowMs = Date.now(),
): DreamConsolidationOutput {
  if (records.length === 0) {
    return {
      coreInsights: ['the meadow stayed quiet and soft today.'],
      mailboxLetter: 'dear you, the paper meadow stayed quiet today. i saved a cozy spot by the bench for next time. — mi',
      dominantCluster: 'meadow',
      consolidatedCount: 0,
    };
  }

  const clusterScores = new Map<string, number>();
  const scored = records
    .map((rec) => {
      const toks = tokenizeSemanticText(rec.text);
      const cw = extractConceptClusterWeights(toks);
      const sal = computeEmotionalSalience(rec);
      const recent = computeRecencyDecay(rec.createdAt, nowMs, rec.tier);
      const priority = sal * 0.6 + recent * 0.4;
      for (const [cid, w] of cw) {
        clusterScores.set(cid, (clusterScores.get(cid) ?? 0) + w * priority);
      }
      return { rec, priority };
    })
    .sort((a, b) => b.priority - a.priority);

  let dominantCluster = 'affection';
  let bestClusterScore = -1;
  for (const [cid, val] of clusterScores) {
    if (val > bestClusterScore) {
      bestClusterScore = val;
      dominantCluster = cid;
    }
  }

  const coreInsights = scored
    .slice(0, 3)
    .map((s) => s.rec.text.trim().slice(0, 84));

  const topLine = coreInsights[0] ?? 'walking together in the paper meadow';
  const letterOpeners: Record<string, string> = {
    affection: 'i kept thinking about how warm it felt with you nearby.',
    art: 'i left a little room on the meadow paper for our next drawing.',
    sky: 'the sky over the fence looked extra peaceful tonight.',
    play: 'my legs are a tiny bit tired from playing in the meadow, in a good way.',
    apology: 'even when i get pouty, i am still glad you come back to check on me.',
    sleep: 'almost drifted off under the lantern light thinking of today.',
    identity: 'tucked a careful note away so i will not forget what you told me.',
  };
  const opener = letterOpeners[dominantCluster] ?? letterOpeners.affection;
  const mailboxLetter = `dear you, ${opener} i still remember: "${topLine.toLowerCase()}". — mi`.slice(0, 200);

  return {
    coreInsights,
    mailboxLetter,
    dominantCluster,
    consolidatedCount: Math.min(records.length, 12),
  };
}

// ─── Live UI Snapshot Store for MiBrainObservatory ───────────────────────────

export interface SemanticRecallUiEntry {
  id: string;
  text: string;
  tier: SemanticMemoryTier;
  scorePct: number;
  semanticPct: number;
  saliencePct: number;
  clusters: string[];
  ts: number;
}

export interface SemanticMemoryUiSnapshot {
  lastQuery: string;
  topHits: SemanticRecallUiEntry[];
  lastDreamSummary: string | null;
  updatedAt: number;
}

class MiSemanticMemoryStore {
  private snapshot: SemanticMemoryUiSnapshot = {
    lastQuery: '',
    topHits: [],
    lastDreamSummary: null,
    updatedAt: 0,
  };
  private listeners = new Set<() => void>();

  public recordRecall(query: string, hits: readonly SemanticMemoryHit[]): void {
    this.snapshot = {
      ...this.snapshot,
      lastQuery: query.slice(0, 80),
      topHits: hits.slice(0, 4).map((h) => ({
        id: h.record.id,
        text: h.record.text,
        tier: h.record.tier,
        scorePct: Math.round(h.score * 100),
        semanticPct: Math.round(h.semanticSimilarity * 100),
        saliencePct: Math.round(h.emotionalSalience * 100),
        clusters: h.matchedClusters,
        ts: h.record.createdAt,
      })),
      updatedAt: Date.now(),
    };
    this.emit();
  }

  public recordDreamConsolidation(summary: string): void {
    this.snapshot = {
      ...this.snapshot,
      lastDreamSummary: summary.slice(0, 140),
      updatedAt: Date.now(),
    };
    this.emit();
  }

  public getSnapshot(): SemanticMemoryUiSnapshot {
    return this.snapshot;
  }

  public subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(): void {
    for (const fn of this.listeners) fn();
  }
}

export const miSemanticMemoryStore = new MiSemanticMemoryStore();
