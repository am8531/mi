export interface SpeechBubbleClampInput {
  anchorX: number;
  anchorY: number;
  bubbleWidth: number;
  bubbleHeight: number;
  viewportWidth: number;
  viewportHeight: number;
  edgePadding?: number;
  minTopClearance?: number;
  bottomClearance?: number;
}

export interface SpeechBubbleClampResult {
  x: number;
  y: number;
  /** Horizontal offset (px) to shift the speech bubble tail relative to bubble center so it keeps pointing at Yumi. */
  tailOffsetX: number;
}

/**
 * Pure viewport clamping math for Yumi's 3D-projected floating speech bubble.
 * Guarantees the bubble never clips off left/right edges, never covers the top HUD,
 * and never collides with the bottom input dock on desktop or mobile viewports.
 */
export function clampSpeechBubblePosition(
  input: SpeechBubbleClampInput,
): SpeechBubbleClampResult {
  const vw = Math.max(240, input.viewportWidth || 390);
  const vh = Math.max(320, input.viewportHeight || 844);
  const edgePad = Math.max(8, input.edgePadding ?? 16);
  const bw = Math.max(48, Math.min(vw - edgePad * 2, input.bubbleWidth || 220));
  const bh = Math.max(32, input.bubbleHeight || 56);

  const minTop = input.minTopClearance ?? 64;
  const bottomClear = input.bottomClearance ?? 150;

  const rawX = Number.isFinite(input.anchorX) && input.anchorX !== 0 ? input.anchorX : vw * 0.5;
  const rawY = Number.isFinite(input.anchorY) && input.anchorY !== 0 ? input.anchorY : vh * 0.36;

  const minX = bw * 0.5 + edgePad;
  const maxX = Math.max(minX, vw - bw * 0.5 - edgePad);
  const clampedX = Math.max(minX, Math.min(maxX, rawX));

  const minY = minTop + bh;
  const maxY = Math.max(minY, vh - bottomClear);
  const clampedY = Math.max(minY, Math.min(maxY, rawY));

  const maxTailShift = Math.max(0, bw * 0.5 - 26);
  const tailOffsetX = Math.max(-maxTailShift, Math.min(maxTailShift, rawX - clampedX));

  return {
    x: clampedX,
    y: clampedY,
    tailOffsetX,
  };
}

/**
 * Formats Yumi's speech text according to mode:
 * Project Carousel canon uses quiet, strictly lowercase dialogue (`hello.`, `it is the ball.`).
 */
export function formatCompanionSpeechText(text: string, carouselMode: boolean): string {
  const trimmed = text.trim();
  if (!trimmed) return '';
  return carouselMode ? trimmed.toLowerCase() : trimmed;
}
