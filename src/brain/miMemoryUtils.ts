import type { MemoryItem } from '../types';

const STOP_WORDS = new Set([
  'a',
  'an',
  'the',
  'is',
  'are',
  'was',
  'were',
  'be',
  'to',
  'of',
  'on',
  'in',
  'at',
  'for',
  'with',
  'and',
  'or',
  'it',
  'its',
  'my',
  'me',
  'i',
  'you',
  'your',
  'that',
  'this',
  'user',
  'mi',
  'drew',
  'drawing',
  'sketch',
  'sketched',
]);

export function normalizeMemoryText(text: string): string {
  return text
    .toLowerCase()
    .replace(/[-_/]+/g, ' ')
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function extractMemoryTokens(text: string): string[] {
  const norm = normalizeMemoryText(text);
  if (!norm) return [];
  const raw = norm.split(' ').filter(Boolean);
  const filtered = raw.filter((w) => w.length > 1 && !STOP_WORDS.has(w));
  return filtered.length > 0 ? filtered : raw;
}

export function computeCosineSimilarity(
  a?: Float32Array | number[] | null,
  b?: Float32Array | number[] | null,
): number {
  if (!a || !b || a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const va = a[i];
    const vb = b[i];
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  if (denom < 1e-8) return 0;
  return Math.max(0, Math.min(1, dot / denom));
}

function buildCharBigrams(s: string): Set<string> {
  const compact = s.replace(/\s+/g, '');
  const out = new Set<string>();
  if (compact.length < 2) {
    if (compact) out.add(compact);
    return out;
  }
  for (let i = 0; i < compact.length - 1; i++) {
    out.add(compact.slice(i, i + 2));
  }
  return out;
}

/**
 * Computes semantic similarity in [0, 1] between two memory strings using
 * embedding cosine similarity (when available) or normalized token + bigram overlap.
 */
export function computeMemorySimilarity(
  textA: string,
  textB: string,
  vecA?: Float32Array | number[] | null,
  vecB?: Float32Array | number[] | null,
): number {
  const normA = normalizeMemoryText(textA);
  const normB = normalizeMemoryText(textB);
  if (!normA || !normB) return 0;
  if (normA === normB) return 1;

  const cosSim = computeCosineSimilarity(vecA, vecB);

  const tokA = new Set(extractMemoryTokens(textA));
  const tokB = new Set(extractMemoryTokens(textB));
  let inter = 0;
  for (const t of tokA) {
    if (tokB.has(t)) inter += 1;
  }
  const union = tokA.size + tokB.size - inter;
  const jaccard = union > 0 ? inter / union : 0;
  const dice = tokA.size + tokB.size > 0 ? (2 * inter) / (tokA.size + tokB.size) : 0;
  const minSize = Math.min(tokA.size, tokB.size);
  const containment = minSize > 0 ? inter / minSize : 0;

  // Bigram Dice catches hyphenation/plural variants like "heart-face" vs "heart faces"
  const biA = buildCharBigrams(Array.from(tokA).sort().join(''));
  const biB = buildCharBigrams(Array.from(tokB).sort().join(''));
  let biInter = 0;
  for (const b of biA) {
    if (biB.has(b)) biInter += 1;
  }
  const biDice = biA.size + biB.size > 0 ? (2 * biInter) / (biA.size + biB.size) : 0;

  // If all content tokens of the shorter memory appear in the longer one (e.g. "heart-face" vs "heart face on easel")
  const lexicalSim =
    containment >= 0.99 && Math.max(tokA.size, tokB.size) <= minSize + 2
      ? Math.max(0.88, dice)
      : Math.max(jaccard * 0.45 + dice * 0.55, biDice * 0.92);

  return Math.max(cosSim, Math.min(1, lexicalSim));
}

export const MEMORY_DEDUP_THRESHOLD = 0.85;

/**
 * Merges or inserts a memory item, reinforcing an existing entry whenever similarity >= 0.85.
 */
export function upsertDeduplicatedMemory(
  existing: MemoryItem[],
  incoming: {
    text: string;
    kind: 'fact' | 'rule';
    id?: string;
    embedding?: Float32Array | null;
    existingEmbeddings?: Map<string, Float32Array>;
  },
  nowMs = Date.now(),
  threshold = MEMORY_DEDUP_THRESHOLD,
  maxItems = 40,
): { items: MemoryItem[]; merged: boolean; targetItem: MemoryItem } {
  const clean = incoming.text.trim().slice(0, 180);
  if (!clean) {
    const empty: MemoryItem = {
      id: incoming.id || `mem_${nowMs}`,
      text: '',
      kind: incoming.kind,
      createdAt: nowMs,
      strength: 1,
    };
    return { items: existing, merged: false, targetItem: empty };
  }

  let bestIdx = -1;
  let bestSim = 0;
  for (let i = 0; i < existing.length; i++) {
    const candidate = existing[i];
    const candVec = incoming.existingEmbeddings?.get(candidate.id) ?? null;
    const sim = computeMemorySimilarity(clean, candidate.text, incoming.embedding, candVec);
    if (sim > bestSim) {
      bestSim = sim;
      bestIdx = i;
    }
  }

  if (bestIdx >= 0 && bestSim >= threshold) {
    const prev = existing[bestIdx];
    const reinforced: MemoryItem = {
      ...prev,
      // Prefer slightly richer clean phrasing when merging near-duplicates
      text: clean.length > prev.text.length && clean.length <= prev.text.length + 36 ? clean : prev.text,
      kind: prev.kind === 'rule' || incoming.kind === 'rule' ? 'rule' : 'fact',
      createdAt: Math.max(prev.createdAt, nowMs),
      strength: (prev.strength ?? 1) + 1,
    };
    const next = [reinforced, ...existing.filter((_, idx) => idx !== bestIdx)].slice(0, maxItems);
    return { items: next, merged: true, targetItem: reinforced };
  }

  const created: MemoryItem = {
    id: incoming.id || `mem_${nowMs}_${Math.random().toString(36).slice(2, 6)}`,
    text: clean,
    kind: incoming.kind,
    createdAt: nowMs,
    strength: 1,
  };
  return {
    items: [created, ...existing].slice(0, maxItems),
    merged: false,
    targetItem: created,
  };
}

/**
 * Cleans up duplicate or near-duplicate persisted memories (e.g. repeated "heart-face" entries)
 * while preserving the newest timestamp and combined reinforcement count.
 */
export function deduplicateMemoryList(
  items: MemoryItem[],
  threshold = MEMORY_DEDUP_THRESHOLD,
  maxItems = 40,
): MemoryItem[] {
  const result: MemoryItem[] = [];
  // Process newest-first so latest timestamps/phrasings anchor each cluster
  const sorted = [...items].sort((a, b) => (b.createdAt ?? 0) - (a.createdAt ?? 0));
  for (const item of sorted) {
    const clean = item.text.trim();
    if (!clean) continue;
    let matchedIdx = -1;
    let bestSim = 0;
    for (let i = 0; i < result.length; i++) {
      const sim = computeMemorySimilarity(clean, result[i].text);
      if (sim > bestSim) {
        bestSim = sim;
        matchedIdx = i;
      }
    }
    if (matchedIdx >= 0 && bestSim >= threshold) {
      const keep = result[matchedIdx];
      result[matchedIdx] = {
        ...keep,
        createdAt: Math.max(keep.createdAt, item.createdAt),
        kind: keep.kind === 'rule' || item.kind === 'rule' ? 'rule' : 'fact',
        strength: (keep.strength ?? 1) + (item.strength ?? 1),
      };
    } else {
      result.push({
        ...item,
        text: clean,
        strength: Math.max(1, item.strength ?? 1),
      });
    }
    if (result.length >= maxItems) break;
  }
  return result;
}

/**
 * Selects ONLY the top `limit` (default 3) highest-relevance memories for the current turn.
 */
export function selectTopRelevantMemories(
  items: MemoryItem[],
  queryText: string,
  limit = 3,
  nowMs = Date.now(),
): MemoryItem[] {
  if (items.length === 0 || limit <= 0) return [];
  const qTokens = new Set(extractMemoryTokens(queryText));

  const scored = items.map((item) => {
    const mTokens = extractMemoryTokens(item.text);
    let overlap = 0;
    if (qTokens.size > 0 && mTokens.length > 0) {
      let hits = 0;
      for (const t of mTokens) {
        if (qTokens.has(t)) hits += 1;
      }
      overlap = hits / Math.max(1, Math.min(qTokens.size, mTokens.length));
    }
    const ageHours = Math.max(0, (nowMs - (item.createdAt || nowMs)) / 3_600_000);
    const recency = 1 / (1 + ageHours / 12);
    const strengthBoost = Math.min(1, ((item.strength ?? 1) - 1) * 0.25);
    const ruleBoost = item.kind === 'rule' ? 0.12 : 0;
    const score = overlap * 0.65 + recency * 0.20 + strengthBoost * 0.15 + ruleBoost;
    return { item, score, overlap };
  });

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, limit).map((s) => s.item);
}

const LEGACY_MEADOW_MEMORY_RE =
  /\b(clover|dew\s+on|meadow\s+grass|puddle|wind\s+chimes?|picnic\s+blanket|telescope|ko-?fi)\b/i;

/**
 * Returns true when a memory string contains Legacy Meadow props/imagery
 * (e.g. clover, dew, puddles, wind chimes) that do not exist in Project Carousel.
 */
export function isLegacyMeadowMemoryText(text: string): boolean {
  if (!text || typeof text !== 'string') return false;
  return LEGACY_MEADOW_MEMORY_RE.test(text);
}

/**
 * Clips text cleanly at a word boundary without chopping words mid-syllable.
 */
export function clipAtWordBoundary(text: string, maxChars: number): string {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (clean.length <= maxChars) return clean;
  const budget = Math.max(8, maxChars - 1);
  const sliced = clean.slice(0, budget);
  const lastSpace = sliced.lastIndexOf(' ');
  const cut = lastSpace >= Math.floor(budget * 0.55) ? sliced.slice(0, lastSpace) : sliced;
  return `${cut.replace(/[,;:\-–—]+$/, '').trim()}…`;
}

export function formatTopMemoriesForHeader(
  items: MemoryItem[],
  queryText: string,
  extraRecalled?: string | null,
  limit = 3,
  options?: { excludeLegacyMeadow?: boolean },
): string | null {
  const excludeLegacy = Boolean(options?.excludeLegacyMeadow);
  const filteredItems = excludeLegacy
    ? items.filter((m) => !isLegacyMeadowMemoryText(m.text))
    : items;
  const top = selectTopRelevantMemories(filteredItems, queryText, limit);
  const snippets: string[] = [];
  if (
    extraRecalled &&
    extraRecalled.trim() &&
    (!excludeLegacy || !isLegacyMeadowMemoryText(extraRecalled))
  ) {
    snippets.push(clipAtWordBoundary(extraRecalled, 78));
  }
  for (const m of top) {
    const clean = clipAtWordBoundary(m.text, 78);
    if (!clean) continue;
    const dup = snippets.some((s) => computeMemorySimilarity(s, clean) >= MEMORY_DEDUP_THRESHOLD);
    if (!dup) snippets.push(clean);
    if (snippets.length >= limit) break;
  }
  if (snippets.length === 0) return null;
  return clipAtWordBoundary(snippets.join(' / '), 168);
}
