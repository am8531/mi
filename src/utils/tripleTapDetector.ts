export const TRIPLE_TAP_MAX_DRAG_PX = 12;
export const TRIPLE_TAP_WINDOW_MS = 2000;
export const TRIPLE_TAP_RADIUS_PX = 48;

export interface TripleTapTriggerResult {
  triggered: boolean;
  x: number;
  y: number;
}

interface TapSample {
  x: number;
  y: number;
  time: number;
}

interface ActivePointerDown {
  x: number;
  y: number;
  pointerId: number;
  time: number;
}

export interface TripleTapDetector {
  onPointerDown(x: number, y: number, pointerId: number, now?: number): void;
  onPointerUp(x: number, y: number, pointerId: number, now?: number): TripleTapTriggerResult;
  reset(): void;
  getPendingTapCount(): number;
}

function distancePx(ax: number, ay: number, bx: number, by: number): number {
  const dx = ax - bx;
  const dy = ay - by;
  return Math.hypot(dx, dy);
}

/**
 * Pure, testable triple-tap gesture detector for 3D canvas inspection:
 * - Ignores pointer drags >= 12px between pointerdown and pointerup
 * - Requires 3 valid taps within 2000ms all within 48px of each other
 * - Resets tap buffer immediately upon triggering so a 4th tap never double-fires
 */
export function createTripleTapDetector(): TripleTapDetector {
  const downMap = new Map<number, ActivePointerDown>();
  let taps: TapSample[] = [];

  return {
    onPointerDown(x: number, y: number, pointerId: number, now = Date.now()): void {
      downMap.set(pointerId, { x, y, pointerId, time: now });
    },

    onPointerUp(
      x: number,
      y: number,
      pointerId: number,
      now = Date.now(),
    ): TripleTapTriggerResult {
      const start = downMap.get(pointerId);
      downMap.delete(pointerId);

      if (!start) {
        return { triggered: false, x, y };
      }

      // Ignore camera orbit / prop drags (>= 12px)
      const dragDist = distancePx(start.x, start.y, x, y);
      if (dragDist >= TRIPLE_TAP_MAX_DRAG_PX) {
        taps = [];
        return { triggered: false, x, y };
      }

      // Prune expired taps outside the 2000ms window
      taps = taps.filter((t) => now - t.time <= TRIPLE_TAP_WINDOW_MS);

      // Verify spatial clustering: all buffered taps must stay within 48px of this new tap
      const withinCluster = taps.every(
        (t) => distancePx(t.x, t.y, x, y) <= TRIPLE_TAP_RADIUS_PX,
      );
      if (!withinCluster) {
        taps = [{ x, y, time: now }];
        return { triggered: false, x, y };
      }

      taps.push({ x, y, time: now });

      if (taps.length >= 3) {
        const last = taps[taps.length - 1];
        const first = taps[taps.length - 3];
        if (last.time - first.time <= TRIPLE_TAP_WINDOW_MS) {
          taps = [];
          return { triggered: true, x, y };
        }
        taps = taps.slice(-2);
      }

      return { triggered: false, x, y };
    },

    reset(): void {
      downMap.clear();
      taps = [];
    },

    getPendingTapCount(): number {
      return taps.length;
    },
  };
}
