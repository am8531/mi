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

export const PROACTIVE_WELCOME_THRESHOLD_MS = 10 * 60 * 1000; // 10 minutes

export interface WelcomeBackGreeting {
  line: string;
  expr: 'happy' | 'curious' | 'surprised' | 'cozy';
  mood: 'happy' | 'curious';
}

/**
 * Pure helper: composes a warm, Project-Carousel-grounded welcome-back greeting
 * tailored to how long the friend was away, their saved name, and world state.
 */
export function buildWelcomeBackGreeting(
  absenceMs: number,
  options?: {
    userName?: string | null;
    leftWhileCarouselPlaying?: boolean;
    era?: string | null;
  },
): WelcomeBackGreeting | null {
  if (!Number.isFinite(absenceMs) || absenceMs < PROACTIVE_WELCOME_THRESHOLD_MS) {
    return null;
  }
  const nameSuffix = options?.userName ? `, ${options.userName.toLowerCase()}` : '';
  const dur = formatAbsenceDuration(absenceMs);
  const hours = absenceMs / 3_600_000;

  if (hours >= 12) {
    return {
      line: `oh!! you're finally back${nameSuffix}! felt like ages (${dur})—the snow kept falling while i waited.`,
      expr: 'surprised',
      mood: 'happy',
    };
  }
  if (hours >= 2) {
    return {
      line: options?.leftWhileCarouselPlaying
        ? `welcome back${nameSuffix}. i kept listening to the carousel after you left.`
        : `hey${nameSuffix}, you're back! it's been ${dur}—wanna play something or draw?`,
      expr: 'happy',
      mood: 'happy',
    };
  }
  return {
    line:
      options?.era === 'twilight'
        ? `oh, hey${nameSuffix}—just keeping warm by the amber lantern while you were gone.`
        : `oh, back already${nameSuffix}? nice timing, i was just looking around.`,
    expr: 'cozy',
    mood: 'curious',
  };
}

class MiPresenceTracker {
  private started = false;
  private pendingReturnNote: string | null = null;
  private pendingAbsenceMs = 0;
  private proactiveWelcomeConsumed = false;
  private leftWhileCarouselPlaying = false;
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
    this.pendingAbsenceMs = prev && prev.lastActiveAt > 0 ? Math.max(0, now - prev.lastActiveAt) : 0;
    this.leftWhileCarouselPlaying = Boolean(prev?.leftWhileCarouselPlaying);
    this.proactiveWelcomeConsumed = false;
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
        const nowResume = Date.now();
        const note = computeAbsenceReturnNote(stored, nowResume);
        if (note) {
          this.pendingReturnNote = note;
          this.pendingAbsenceMs =
            stored && stored.lastActiveAt > 0 ? Math.max(0, nowResume - stored.lastActiveAt) : 0;
          this.leftWhileCarouselPlaying = Boolean(stored?.leftWhileCarouselPlaying);
          this.proactiveWelcomeConsumed = false;
        }
        this.writePersisted(nowResume);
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

  /** Consumes a one-shot proactive welcome-back greeting when returning after >= 10 minutes. */
  public consumeProactiveWelcomeGreeting(options?: {
    userName?: string | null;
    era?: string | null;
  }): WelcomeBackGreeting | null {
    if (this.proactiveWelcomeConsumed) return null;
    const greeting = buildWelcomeBackGreeting(this.pendingAbsenceMs, {
      userName: options?.userName,
      leftWhileCarouselPlaying: this.leftWhileCarouselPlaying,
      era: options?.era,
    });
    if (!greeting) return null;
    this.proactiveWelcomeConsumed = true;
    return greeting;
  }

  public getSessionCount(): number {
    return this.sessionCount;
  }
}

export const miPresence = new MiPresenceTracker();
