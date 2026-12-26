/**
 * Spatial Prop-State Memory & Continuity (`miWorldContinuity.ts`)
 * ----------------------------------------------------------------
 * Lightweight, zero-DOM, zero-GC tracker for physical prop states on the
 * Project Carousel sketchbook disc so Mi remembers what changed around her
 * (toppled blocks, tipped mirror, freshly watered flowers, who rolled the ball,
 * wearing her sun hat, lantern state) and speaks about them naturally.
 */

export type PropActor = 'user' | 'mi';

export interface WorldPropContinuityState {
  blocksState: 'stacked' | 'toppled';
  blocksChangedAt: number;
  lastBallActor: PropActor | null;
  lastBallMovedAt: number;
  flowersWateredAt: number;
  flowersWateredBy: PropActor | null;
  mirrorFallen: boolean;
  mirrorInspectedCount: number;
  wearingSunHat: boolean;
  lanternLit: boolean;
}

export const FRESH_WATER_WINDOW_MS = 4 * 60_000;
export const RECENT_BALL_WINDOW_MS = 90_000;

export function createInitialPropContinuityState(): WorldPropContinuityState {
  return {
    blocksState: 'stacked',
    blocksChangedAt: 0,
    lastBallActor: null,
    lastBallMovedAt: 0,
    flowersWateredAt: 0,
    flowersWateredBy: null,
    mirrorFallen: false,
    mirrorInspectedCount: 0,
    wearingSunHat: false,
    lanternLit: true,
  };
}

/**
 * Pure formatter returning a concise factual clause (max 3 cues) for `[LIVE SCENE]`
 * `Around you:` so Slot 1 NPU and autonomous reflections stay physically grounded
 * without wasting prompt tokens on default unchanged props.
 */
export function formatPropContinuityClause(
  state: WorldPropContinuityState,
  nowMs = Date.now(),
): string | null {
  const parts: string[] = [];

  if (state.mirrorFallen) {
    parts.push('standing mirror is tipped flat on the floor');
  }
  if (state.blocksState === 'toppled') {
    parts.push('wooden blocks are toppled on the floor');
  }
  if (state.wearingSunHat) {
    parts.push('wearing plum sun hat');
  }
  if (
    state.flowersWateredAt > 0 &&
    nowMs - state.flowersWateredAt <= FRESH_WATER_WINDOW_MS
  ) {
    parts.push(
      state.flowersWateredBy === 'user'
        ? 'friend just watered the crayon flowers'
        : 'crayon flowers were freshly watered',
    );
  }
  if (
    state.lastBallActor &&
    state.lastBallMovedAt > 0 &&
    nowMs - state.lastBallMovedAt <= RECENT_BALL_WINDOW_MS
  ) {
    parts.push(
      state.lastBallActor === 'user'
        ? 'friend recently rolled the grey ball'
        : 'recently tossed the grey ball',
    );
  }
  if (!state.lanternLit) {
    parts.push('amber lantern is unlit');
  }

  if (parts.length === 0) return null;
  return parts.slice(0, 3).join('; ');
}

class MiWorldContinuity {
  private state: WorldPropContinuityState = createInitialPropContinuityState();

  public getSnapshot(): Readonly<WorldPropContinuityState> {
    return this.state;
  }

  public setBlocksState(next: 'stacked' | 'toppled', nowMs = Date.now()): void {
    this.state = {
      ...this.state,
      blocksState: next,
      blocksChangedAt: nowMs,
    };
  }

  public recordBallMoved(actor: PropActor, nowMs = Date.now()): void {
    this.state = {
      ...this.state,
      lastBallActor: actor,
      lastBallMovedAt: nowMs,
    };
  }

  public recordFlowersWatered(actor: PropActor = 'mi', nowMs = Date.now()): void {
    this.state = {
      ...this.state,
      flowersWateredAt: nowMs,
      flowersWateredBy: actor,
    };
  }

  public setMirrorFallen(fallen: boolean): void {
    if (this.state.mirrorFallen === fallen) return;
    this.state = { ...this.state, mirrorFallen: fallen };
  }

  public recordMirrorInspect(): void {
    this.state = {
      ...this.state,
      mirrorInspectedCount: this.state.mirrorInspectedCount + 1,
    };
  }

  public setWearingSunHat(wearing: boolean): void {
    if (this.state.wearingSunHat === wearing) return;
    this.state = { ...this.state, wearingSunHat: wearing };
  }

  public setLanternLit(lit: boolean): void {
    if (this.state.lanternLit === lit) return;
    this.state = { ...this.state, lanternLit: lit };
  }

  public formatClause(nowMs = Date.now()): string | null {
    return formatPropContinuityClause(this.state, nowMs);
  }

  public reset(): void {
    this.state = createInitialPropContinuityState();
  }
}

export const miWorldContinuity = new MiWorldContinuity();
