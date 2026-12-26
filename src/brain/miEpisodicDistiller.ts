/**
 * Automatic Long-Term Episodic Memory Distiller & Evolving Bond (`miEpisodicDistiller.ts`)
 * ---------------------------------------------------------------------------------------
 * Automatically extracts clean, high-signal personal facts & shared moments from
 * normal conversation turns and world milestones (with ZERO noisy spam on "yes"/"no"/"ok"),
 * and maintains a persistent evolving relationship profile (`mi_bond_profile_v1`)
 * so Mi genuinely remembers her friend and grows warmer, sharper, and cheekier over time.
 *
 * Pure helpers (`extractEpisodicFactsFromTurn`, `formatBondSummaryForPrompt`) are
 * 100% deterministic and unit-tested without DOM/WebGL.
 */

import { useSyncExternalStore } from 'react';
import { isLegacyMeadowMemoryText } from './miMemoryUtils';

export const MI_BOND_PROFILE_STORAGE_KEY = 'mi_bond_profile_v1';

export type BondTierId = 'new_friend' | 'warming_up' | 'close_companion' | 'best_friend';

export interface MiBondProfile {
  version: 1;
  userName: string | null;
  sessionsCount: number;
  turnsTogether: number;
  gamesPlayed: number;
  drawingsShared: number;
  trustScore: number; // 0..1
  playfulAffinity: number; // 0..1
  favoriteThings: string[]; // capped to 8 short preferences
  lastSessionAt: number;
  updatedAt: number;
}

export interface DistilledEpisodicFact {
  text: string;
  kind: 'fact' | 'rule';
  category: 'name' | 'preference' | 'personal' | 'milestone';
  userName?: string;
  favoriteItem?: string;
}

export function createDefaultBondProfile(nowMs = Date.now()): MiBondProfile {
  return {
    version: 1,
    userName: null,
    sessionsCount: 1,
    turnsTogether: 0,
    gamesPlayed: 0,
    drawingsShared: 0,
    trustScore: 0.48,
    playfulAffinity: 0.5,
    favoriteThings: [],
    lastSessionAt: nowMs,
    updatedAt: nowMs,
  };
}

export function resolveBondTier(profile: MiBondProfile): {
  id: BondTierId;
  label: string;
} {
  if (profile.turnsTogether >= 45 || profile.trustScore >= 0.84) {
    return { id: 'best_friend', label: 'close sketchbook friend' };
  }
  if (profile.turnsTogether >= 18 || profile.trustScore >= 0.68) {
    return { id: 'close_companion', label: 'comfortable & cheeky friend' };
  }
  if (profile.turnsTogether >= 5 || profile.trustScore >= 0.54) {
    return { id: 'warming_up', label: 'warming up together' };
  }
  return { id: 'new_friend', label: 'just getting to know each other' };
}

const NOISE_ONLY_RE =
  /^(?:hi+|hey+|hello+|yo+|ok+|okay|yes|yeah|yep|yup|no+|nope|nah|what\??|huh\??|hm+|hmm+|lol|haha+|guess\s+more|start|okay,?\s*start|go|do\s+it|thanks?|ty)[.!?\s]*$/i;

const INVALID_NAME_WORDS = new Set([
  'here',
  'back',
  'fine',
  'good',
  'okay',
  'ok',
  'tired',
  'sad',
  'happy',
  'bored',
  'sorry',
  'done',
  'ready',
  'not',
  'just',
  'playing',
  'drawing',
  'right',
  'still',
  'gonna',
  'going',
  'thinking',
]);

const VAGUE_OBJECT_RE =
  /^(?:it|this|that|them|those|these|something|something\s+else|anything|nothing|everything|stuff|things|one|you|me|here|there|to\s+do\s+that|doing\s+that)$/i;

function sanitizeFactClause(raw: string, maxChars = 64): string {
  return raw
    .replace(/[\r\n]+/g, ' ')
    .replace(/\s+/g, ' ')
    .replace(/^["'“”‘’]+|["'“”‘’.,!?]+$/g, '')
    .trim()
    .slice(0, maxChars)
    .trim();
}

/**
 * Pure deterministic extractor: pulls clean, lasting episodic facts from a user message
 * with strict anti-noise filtering so short chatter ("yes", "no", "what?", "guess more")
 * NEVER pollutes long-term memory.
 */
export function extractEpisodicFactsFromTurn(
  userText: string,
  options?: { excludeLegacyMeadow?: boolean },
): DistilledEpisodicFact[] {
  const clean = (userText || '').replace(/\s+/g, ' ').trim();
  if (!clean || clean.length < 5 || clean.length > 220 || NOISE_ONLY_RE.test(clean)) {
    return [];
  }
  // Never store pure questions as user facts
  if (clean.endsWith('?') && !/\b(?:my name is|call me|i love|i like|my favorite)\b/i.test(clean)) {
    return [];
  }

  const out: DistilledEpisodicFact[] = [];
  const seen = new Set<string>();
  const push = (fact: DistilledEpisodicFact) => {
    if (options?.excludeLegacyMeadow && isLegacyMeadowMemoryText(fact.text)) return;
    const key = fact.text.toLowerCase();
    if (seen.has(key)) return;
    seen.add(key);
    out.push(fact);
  };

  // 1. User's name
  const nameMatch =
    clean.match(/\b(?:my name is|call me|i go by)\s+([a-z][a-z'-]{1,18})\b/i) ??
    clean.match(/\bi(?:'m| am)\s+([A-Z][a-z'-]{1,18})\b/);
  if (nameMatch && nameMatch[1]) {
    const rawName = nameMatch[1].trim();
    if (!INVALID_NAME_WORDS.has(rawName.toLowerCase())) {
      const niceName = rawName.charAt(0).toUpperCase() + rawName.slice(1).toLowerCase();
      push({
        text: `friend's name is ${niceName}`,
        kind: 'fact',
        category: 'name',
        userName: niceName,
      });
    }
  }

  // 2. Favorite X is Y ("my favorite color is purple", "my favorite food is ramen")
  const favMatch = clean.match(
    /\bmy\s+favou?rite\s+([a-z][a-z\s-]{1,18}?)\s+is\s+([^.!?,;]{2,42})/i,
  );
  if (favMatch && favMatch[1] && favMatch[2]) {
    const domain = sanitizeFactClause(favMatch[1], 22).toLowerCase();
    const val = sanitizeFactClause(favMatch[2], 36).toLowerCase();
    if (domain.length >= 2 && val.length >= 2 && !VAGUE_OBJECT_RE.test(val)) {
      push({
        text: `friend's favorite ${domain} is ${val}`,
        kind: 'fact',
        category: 'preference',
        favoriteItem: `${domain}: ${val}`,
      });
    }
  }

  // 3. Explicit likes / loves / dislikes ("i really like winter snow", "i love jazz music", "i hate spiders")
  const prefMatch = clean.match(
    /\bi\s+(?:really\s+|actually\s+|kinda\s+|kind\s+of\s+)?(love|like|enjoy|adore|hate|dislike)\s+([^.!?,;]{2,46})/i,
  );
  if (prefMatch && prefMatch[1] && prefMatch[2]) {
    const verb = prefMatch[1].toLowerCase();
    const target = sanitizeFactClause(prefMatch[2], 42).toLowerCase();
    const startsWithVerbOrClause = /^(?:to\s+(?:play|draw|talk|go|see|try|guess)|when\s+you|that\s+you|how\s+you|your\s+)/i.test(
      target,
    );
    if (
      target.length >= 3 &&
      !VAGUE_OBJECT_RE.test(target) &&
      !startsWithVerbOrClause &&
      !/\b(something\s+else|this\s+game|that\s+game|word\s+in)\b/i.test(target)
    ) {
      const normalizedVerb = verb === 'hate' || verb === 'dislike' ? 'dislikes' : 'likes';
      push({
        text: `friend ${normalizedVerb} ${target}`,
        kind: 'fact',
        category: 'preference',
        favoriteItem: normalizedVerb === 'likes' ? target.slice(0, 28) : undefined,
      });
    }
  }

  // 4. Personal life / pets / hobbies ("i have a black cat", "i'm learning guitar", "i play piano")
  const petOrOwnMatch = clean.match(
    /\bi\s+have\s+(?:a|an|two|three)\s+([a-z0-9\s-]{2,36}?)(?=$|[.!?,;]|\s+(?:and|but|who|that)\b)/i,
  );
  if (petOrOwnMatch && petOrOwnMatch[1]) {
    const obj = sanitizeFactClause(petOrOwnMatch[1], 36).toLowerCase();
    if (
      obj.length >= 3 &&
      !/\b(word|question|idea|guess|plan|feeling|thought|problem|bug|error|sec|second|minute)\b/i.test(
        obj,
      ) &&
      !VAGUE_OBJECT_RE.test(obj)
    ) {
      push({
        text: `friend has a ${obj}`,
        kind: 'fact',
        category: 'personal',
      });
    }
  }

  const hobbyMatch = clean.match(
    /\bi(?:'m| am)\s+(?:studying|learning|working\s+on|building|making)\s+([^.!?,;]{3,42})/i,
  );
  if (hobbyMatch && hobbyMatch[1]) {
    const topic = sanitizeFactClause(hobbyMatch[1], 40).toLowerCase();
    if (topic.length >= 3 && !VAGUE_OBJECT_RE.test(topic)) {
      push({
        text: `friend is working on ${topic}`,
        kind: 'fact',
        category: 'personal',
      });
    }
  }

  return out.slice(0, 2);
}

/**
 * Formats a compact relationship/bond note for `[LIVE SCENE]` when meaningful
 * (returns null for brand-new blank profiles so prompt stays lean).
 */
export function formatBondSummaryForPrompt(profile: MiBondProfile): string | null {
  const parts: string[] = [];
  if (profile.userName) {
    parts.push(`name=${profile.userName}`);
  }
  const tier = resolveBondTier(profile);
  if (profile.turnsTogether >= 5) {
    parts.push(tier.label);
  }
  if (profile.favoriteThings.length > 0) {
    parts.push(`likes ${profile.favoriteThings.slice(-2).join(', ')}`);
  }
  if (profile.gamesPlayed > 0 && parts.length < 3) {
    parts.push(`played ${profile.gamesPlayed} game${profile.gamesPlayed === 1 ? '' : 's'}`);
  }
  if (parts.length === 0) return null;
  return parts.join(' · ').slice(0, 92);
}

function readPersistedBond(): MiBondProfile {
  const now = Date.now();
  try {
    if (typeof window !== 'undefined' && typeof window.localStorage !== 'undefined') {
      const raw = window.localStorage.getItem(MI_BOND_PROFILE_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<MiBondProfile>;
        const prevSessionAt = Number(parsed.lastSessionAt) || now;
        const isNewSession = now - prevSessionAt > 30 * 60_000;
        const next: MiBondProfile = {
          version: 1,
          userName: typeof parsed.userName === 'string' && parsed.userName.trim() ? parsed.userName.trim() : null,
          sessionsCount: Math.max(1, (Number(parsed.sessionsCount) || 1) + (isNewSession ? 1 : 0)),
          turnsTogether: Math.max(0, Number(parsed.turnsTogether) || 0),
          gamesPlayed: Math.max(0, Number(parsed.gamesPlayed) || 0),
          drawingsShared: Math.max(0, Number(parsed.drawingsShared) || 0),
          trustScore: Math.max(0.1, Math.min(1, Number(parsed.trustScore) || 0.48)),
          playfulAffinity: Math.max(0.1, Math.min(1, Number(parsed.playfulAffinity) || 0.5)),
          favoriteThings: Array.isArray(parsed.favoriteThings)
            ? parsed.favoriteThings.filter((x): x is string => typeof x === 'string' && x.trim().length > 0).slice(-8)
            : [],
          lastSessionAt: now,
          updatedAt: now,
        };
        return next;
      }
    }
  } catch {
    // ignore storage errors
  }
  return createDefaultBondProfile(now);
}

class MiBondStore {
  private profile: MiBondProfile = readPersistedBond();
  private listeners = new Set<() => void>();

  public subscribe = (fn: () => void): (() => void) => {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  };

  private persist(): void {
    try {
      if (typeof window !== 'undefined' && typeof window.localStorage !== 'undefined') {
        window.localStorage.setItem(MI_BOND_PROFILE_STORAGE_KEY, JSON.stringify(this.profile));
      }
    } catch {
      // ignore storage errors
    }
  }

  private emit(): void {
    this.persist();
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot = (): MiBondProfile => this.profile;

  public recordChatTurn(
    userText: string,
    sentiment: string,
    options?: { excludeLegacyMeadow?: boolean },
  ): DistilledEpisodicFact[] {
    const facts = extractEpisodicFactsFromTurn(userText, options);
    const now = Date.now();
    const trustDelta = sentiment === 'praise' ? 0.025 : sentiment === 'scold' ? -0.02 : 0.012;
    const playDelta = sentiment === 'playful' ? 0.025 : 0.004;

    let userName = this.profile.userName;
    const favoriteThings = [...this.profile.favoriteThings];
    for (const f of facts) {
      if (f.userName) userName = f.userName;
      if (
        f.favoriteItem &&
        !favoriteThings.some((x) => x.toLowerCase() === f.favoriteItem!.toLowerCase())
      ) {
        favoriteThings.push(f.favoriteItem);
      }
    }

    this.profile = {
      ...this.profile,
      userName,
      turnsTogether: this.profile.turnsTogether + 1,
      trustScore: Number(Math.max(0.1, Math.min(1, this.profile.trustScore + trustDelta)).toFixed(3)),
      playfulAffinity: Number(
        Math.max(0.1, Math.min(1, this.profile.playfulAffinity + playDelta)).toFixed(3),
      ),
      favoriteThings: favoriteThings.slice(-8),
      lastSessionAt: now,
      updatedAt: now,
    };
    this.emit();
    return facts;
  }

  public recordGameMilestone(): void {
    const now = Date.now();
    this.profile = {
      ...this.profile,
      gamesPlayed: this.profile.gamesPlayed + 1,
      playfulAffinity: Number(Math.min(1, this.profile.playfulAffinity + 0.03).toFixed(3)),
      trustScore: Number(Math.min(1, this.profile.trustScore + 0.02).toFixed(3)),
      updatedAt: now,
    };
    this.emit();
  }

  public recordDrawingShared(): void {
    const now = Date.now();
    this.profile = {
      ...this.profile,
      drawingsShared: this.profile.drawingsShared + 1,
      trustScore: Number(Math.min(1, this.profile.trustScore + 0.02).toFixed(3)),
      updatedAt: now,
    };
    this.emit();
  }

  public setUserName(name: string | null): void {
    const clean = (name ?? '').trim().slice(0, 28);
    this.profile = {
      ...this.profile,
      userName: clean || null,
      updatedAt: Date.now(),
    };
    this.emit();
  }

  public removeFavoriteThing(item: string): void {
    const target = item.trim().toLowerCase();
    if (!target) return;
    this.profile = {
      ...this.profile,
      favoriteThings: this.profile.favoriteThings.filter(
        (x) => x.toLowerCase() !== target,
      ),
      updatedAt: Date.now(),
    };
    this.emit();
  }

  public formatForPrompt(): string | null {
    return formatBondSummaryForPrompt(this.profile);
  }
}

export const miBondStore = new MiBondStore();

export function useMiBondProfile(): MiBondProfile {
  return useSyncExternalStore(
    miBondStore.subscribe,
    miBondStore.getSnapshot,
    miBondStore.getSnapshot,
  );
}
