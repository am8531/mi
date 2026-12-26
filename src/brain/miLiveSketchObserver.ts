/**
 * Real-Time Drawing Awareness Observer (`miLiveSketchObserver.ts`)
 * ----------------------------------------------------------------
 * Watches live user strokes on the floor or easel in real time (zero per-frame
 * allocations), classifies rough stroke geometry, detects drawing near Mi's boots
 * or erasing, triggers curious peeking over the user's shoulder, and formats a
 * crisp 1-line visual summary for `[LIVE SCENE]` so Slot 1 actually sees live art.
 */

export interface LiveSketchSnapshot {
  canvas: 'floor' | 'easel' | null;
  isDrawingNow: boolean;
  strokeCount: number;
  inkColorName: string;
  shapeHint: string | null;
  justErased: boolean;
  nearMiBoots: boolean;
  lastStrokeAt: number;
  lastCentroidWorld: [number, number, number] | null;
  lastWalkPeekAt: number;
}

const LIVE_SKETCH_TTL_MS = 65_000;
const WALK_PEEK_COOLDOWN_MS = 24_000;

export function describeInkColorName(hex: string | null | undefined): string {
  const h = (hex || '').trim().toLowerCase();
  if (!h || h === '#1e1d20' || h === '#242329' || h === '#1a1a1a' || h === '#000000') {
    return 'dark ink';
  }
  if (h.includes('c05') || h.includes('d94') || h.includes('e05') || h.includes('b84') || h.includes('d63')) {
    return 'rose red';
  }
  if (h.includes('3c4') || h.includes('2f4') || h.includes('3b8') || h.includes('4a6') || h.includes('256')) {
    return 'cobalt blue';
  }
  if (h.includes('2e7') || h.includes('2d6') || h.includes('3a8') || h.includes('4a8')) {
    return 'leaf green';
  }
  if (h.includes('d98') || h.includes('e0a') || h.includes('f59') || h.includes('c98') || h.includes('b87')) {
    return 'warm gold';
  }
  if (h.includes('7c4') || h.includes('6d3') || h.includes('8b5') || h.includes('5a2')) {
    return 'plum violet';
  }
  return 'colored crayon';
}

/**
 * Pure heuristic: summarizes rough visual form from normalized `[0..1, 0..1]` strokes
 * without needing any heavy vision model pass.
 */
export function classifyStrokeShapeHint(
  strokes: ReadonlyArray<ReadonlyArray<[number, number]>>,
): string | null {
  if (!strokes || strokes.length === 0) return null;

  let minX = 1;
  let maxX = 0;
  let minY = 1;
  let maxY = 0;
  let totalPts = 0;
  let closedLoopCount = 0;

  for (const stroke of strokes) {
    if (stroke.length === 0) continue;
    totalPts += stroke.length;
    for (let i = 0; i < stroke.length; i += 1) {
      const [x, y] = stroke[i];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    if (stroke.length >= 8) {
      const [sx, sy] = stroke[0];
      const [ex, ey] = stroke[stroke.length - 1];
      const endGap = Math.hypot(ex - sx, ey - sy);
      if (endGap < 0.14) {
        closedLoopCount += 1;
      }
    }
  }

  const w = Math.max(0.001, maxX - minX);
  const h = Math.max(0.001, maxY - minY);
  const diag = Math.hypot(w, h);
  const aspect = w / h;

  if (totalPts < 4 || diag < 0.05) {
    return 'a tiny dot or mark';
  }
  if (strokes.length >= 6) {
    return closedLoopCount >= 1
      ? 'a detailed multi-stroke drawing with round shapes'
      : 'a detailed multi-stroke sketch';
  }
  if (closedLoopCount >= 1) {
    return aspect > 0.68 && aspect < 1.45 ? 'a round loop or face-like circle' : 'a closed looping shape';
  }
  if (aspect >= 2.6) {
    return 'a wide horizontal line or horizon';
  }
  if (aspect <= 0.38) {
    return 'a tall vertical line or figure';
  }
  return strokes.length === 1 ? 'a curving single stroke' : 'a small sketch in progress';
}

export function formatLiveSketchSceneLine(
  snap: LiveSketchSnapshot,
  nowMs = Date.now(),
): string | null {
  if (!snap.canvas || snap.lastStrokeAt <= 0 || nowMs - snap.lastStrokeAt > LIVE_SKETCH_TTL_MS) {
    return null;
  }
  const surface = snap.canvas === 'easel' ? 'the ink easel' : 'the sketchbook floor';
  if (snap.justErased) {
    return `friend just erased strokes on ${surface}`;
  }
  const verb = snap.isDrawingNow ? 'is actively drawing' : 'just sketched';
  const shapePart = snap.shapeHint ? ` (${snap.shapeHint})` : '';
  const bootsPart = snap.nearMiBoots ? ' right next to your boots' : '';
  return `friend ${verb} on ${surface} with ${snap.inkColorName} (${snap.strokeCount} stroke${snap.strokeCount === 1 ? '' : 's'}${shapePart})${bootsPart}`;
}

class MiLiveSketchObserver {
  private snap: LiveSketchSnapshot = {
    canvas: null,
    isDrawingNow: false,
    strokeCount: 0,
    inkColorName: 'dark ink',
    shapeHint: null,
    justErased: false,
    nearMiBoots: false,
    lastStrokeAt: 0,
    lastCentroidWorld: null,
    lastWalkPeekAt: 0,
  };

  public getSnapshot(): LiveSketchSnapshot {
    return this.snap;
  }

  public onStrokeStart(
    canvas: 'floor' | 'easel',
    worldPoint: [number, number, number] | null,
    inkHex: string,
    eraserMode: boolean,
    miPos?: readonly [number, number, number],
  ): { nearMiBoots: boolean } {
    const now = Date.now();
    const resetCount = this.snap.canvas !== canvas || now - this.snap.lastStrokeAt > LIVE_SKETCH_TTL_MS;
    const dist =
      worldPoint && miPos
        ? Math.hypot(worldPoint[0] - miPos[0], worldPoint[2] - miPos[2])
        : 99;
    const nearMiBoots = canvas === 'floor' && dist < 0.98;

    this.snap = {
      ...this.snap,
      canvas,
      isDrawingNow: true,
      strokeCount: resetCount ? 1 : this.snap.strokeCount + (eraserMode ? 0 : 1),
      inkColorName: describeInkColorName(inkHex),
      justErased: eraserMode,
      nearMiBoots,
      lastStrokeAt: now,
      lastCentroidWorld: worldPoint,
    };
    return { nearMiBoots };
  }

  public onStrokeFinish(
    canvas: 'floor' | 'easel',
    strokes: ReadonlyArray<ReadonlyArray<[number, number]>>,
    worldCentroid: [number, number, number] | null,
    miPos: readonly [number, number, number],
    eraserMode: boolean,
  ): {
    shouldWalkToPeek: boolean;
    peekPoint: [number, number] | null;
    nearMiBoots: boolean;
  } {
    const now = Date.now();
    const shapeHint = eraserMode ? this.snap.shapeHint : classifyStrokeShapeHint(strokes);
    const dist = worldCentroid
      ? Math.hypot(worldCentroid[0] - miPos[0], worldCentroid[2] - miPos[2])
      : 99;
    const nearMiBoots = canvas === 'floor' && dist < 0.98;

    const shouldWalkToPeek =
      !eraserMode &&
      worldCentroid !== null &&
      this.snap.strokeCount >= 3 &&
      dist > 2.25 &&
      dist < 9.5 &&
      now - this.snap.lastWalkPeekAt >= WALK_PEEK_COOLDOWN_MS;

    let peekPoint: [number, number] | null = null;
    if (shouldWalkToPeek && worldCentroid) {
      const dx = miPos[0] - worldCentroid[0];
      const dz = miPos[2] - worldCentroid[2];
      const len = Math.max(0.001, Math.hypot(dx, dz));
      peekPoint = [
        worldCentroid[0] + (dx / len) * 1.45,
        worldCentroid[2] + (dz / len) * 1.45,
      ];
    }

    this.snap = {
      ...this.snap,
      canvas,
      isDrawingNow: false,
      strokeCount: Math.max(this.snap.strokeCount, strokes.length),
      shapeHint,
      justErased: eraserMode,
      nearMiBoots,
      lastStrokeAt: now,
      lastCentroidWorld: worldCentroid ?? this.snap.lastCentroidWorld,
      lastWalkPeekAt: shouldWalkToPeek ? now : this.snap.lastWalkPeekAt,
    };

    return { shouldWalkToPeek, peekPoint, nearMiBoots };
  }

  public formatForLiveScene(nowMs = Date.now()): string | null {
    return formatLiveSketchSceneLine(this.snap, nowMs);
  }

  public reset(): void {
    this.snap = {
      canvas: null,
      isDrawingNow: false,
      strokeCount: 0,
      inkColorName: 'dark ink',
      shapeHint: null,
      justErased: false,
      nearMiBoots: false,
      lastStrokeAt: 0,
      lastCentroidWorld: null,
      lastWalkPeekAt: 0,
    };
  }
}

export const miLiveSketchObserver = new MiLiveSketchObserver();
