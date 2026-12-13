/**
 * Mi Presence & Absence Awareness (`miPresence.ts`)
 * -------------------------------------------------
 * Persists lightweight session heartbeat (`lastActiveAt`, `leftWhileCarouselPlaying`, `sessionCount`)
 * in `localStorage` so when the user returns after >= 5 minutes away, Mi receives a subtle
 * one-shot return note in `[Right now: ...]` and clears it after responding.
 */

import { worldStore } from '../store/worldStore';

export const PRESENCE_STORAGE_KEY = 'mi_presence_state_v1';
export const ABSENCE_THRESHOLD_MS = 5 * 60 * 1000; // 5 minutes

export interface PersistedPresenceState {
  lastActiveAt: number;
  leftWhileCarouselPlaying: boolean;
  sessionCount: number;
}

/**
 * Formats an elapsed duration in ms into a compact human string (`5m`, `42m`, `2h`, `1d`).
 */
export function formatAbsenceDuration(elapsedMs: number): string {
  const safeMs = Math.max(0, elapsedMs);
  const mins = Math.round(safeMs / 60_000);
  if (mins < 60) {
    return `${Math.max(1, mins)}m`;
  }
  const hours = Math.round(mins / 60);
  if (hours < 24) {
    return `${hours}h`;
  }
  const days = Math.round(hours / 24);
  return `${days}d`;
}

/**
 * Pure helper: computes a one-shot return note when returning after >= 5 minutes away.
 */
export function computeAbsenceReturnNote(
  prevState: PersistedPresenceState | null,
  nowMs: number,
  thresholdMs = ABSENCE_THRESHOLD_MS,
): string | null {
  if (!prevState || !Number.isFinite(prevState.lastActiveAt) || prevState.lastActiveAt <= 0) {
    return null;
  }
  const elapsed = nowMs - prevState.lastActiveAt;
  if (elapsed < thresholdMs) {
    return null;
  }
  const dur = formatAbsenceDuration(elapsed);
  if (prevState.leftWhileCarouselPlaying) {
    return `user returned after ${dur} (left while carousel was playing)`;
  }
  return `user returned after ${dur}`;
}

class MiPresenceTracker {
  private started = false;
  private pendingReturnNote: string | null = null;
  private sessionCount = 1;
  private heartbeatTimer: number | null = null;
  private onVisibilityChange: (() => void) | null = null;
  private onPageHide: (() => void) | null = null;

  private readPersisted(): PersistedPresenceState | null {
    if (typeof window === 'undefined' || !window.localStorage) return null;
    try {
      const raw = window.localStorage.getItem(PRESENCE_STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw) as Partial<PersistedPresenceState>;
      if (typeof parsed.lastActiveAt !== 'number') return null;
      return {
        lastActiveAt: parsed.lastActiveAt,
        leftWhileCarouselPlaying: Boolean(parsed.leftWhileCarouselPlaying),
        sessionCount:
          typeof parsed.sessionCount === 'number' && parsed.sessionCount >= 1
            ? Math.floor(parsed.sessionCount)
            : 1,
      };
    } catch {
      return null;
    }
  }

  private writePersisted(nowMs = Date.now()): void {
    if (typeof window === 'undefined' || !window.localStorage) return;
    try {
      const st = worldStore.getState();
      const next: PersistedPresenceState = {
        lastActiveAt: nowMs,
        leftWhileCarouselPlaying: Boolean(st.carouselSpinning),
        sessionCount: this.sessionCount,
      };
      window.localStorage.setItem(PRESENCE_STORAGE_KEY, JSON.stringify(next));
    } catch {
      /* ignore quota / privacy-mode errors */
    }
  }

  public start(): void {
    if (this.started || typeof window === 'undefined') return;
    this.started = true;

    const now = Date.now();
    const prev = this.readPersisted();
    this.sessionCount = (prev?.sessionCount ?? 0) + 1;
    this.pendingReturnNote = computeAbsenceReturnNote(prev, now);
    this.writePersisted(now);

    this.heartbeatTimer = window.setInterval(() => {
      if (typeof document !== 'undefined' && document.hidden) return;
      this.writePersisted(Date.now());
    }, 60_000);

    this.onVisibilityChange = () => {
      if (typeof document === 'undefined') return;
      if (document.hidden) {
        this.writePersisted(Date.now());
      } else {
        const stored = this.readPersisted();
        const note = computeAbsenceReturnNote(stored, Date.now());
        if (note) {
          this.pendingReturnNote = note;
        }
        this.writePersisted(Date.now());
      }
    };

    this.onPageHide = () => {
      this.writePersisted(Date.now());
    };

    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.onVisibilityChange);
    }
    window.addEventListener('pagehide', this.onPageHide);
  }

  public stop(): void {
    if (!this.started) return;
    this.started = false;
    this.writePersisted(Date.now());
    if (this.heartbeatTimer !== null) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
    if (typeof document !== 'undefined' && this.onVisibilityChange) {
      document.removeEventListener('visibilitychange', this.onVisibilityChange);
    }
    if (typeof window !== 'undefined' && this.onPageHide) {
      window.removeEventListener('pagehide', this.onPageHide);
    }
    this.onVisibilityChange = null;
    this.onPageHide = null;
  }

  /** Peeks at the one-shot absence return note without clearing it yet. */
  public peekReturnNote(): string | null {
    return this.pendingReturnNote;
  }

  /** Consumes & clears the one-shot absence return note right after Mi responds. */
  public consumeReturnNote(): string | null {
    const note = this.pendingReturnNote;
    this.pendingReturnNote = null;
    return note;
  }

  public getSessionCount(): number {
    return this.sessionCount;
  }
}

export const miPresence = new MiPresenceTracker();
