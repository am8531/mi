import type { CompanionMood, NeuralExpressionChannels } from '../types';
import type { MiEmotionId } from '../brain/miEmotions';

export const COMIC_INK = '#222026';
export const COMIC_ROSE_INTERIOR = '#c97b84';
export const COMIC_BLUSH_CORAL = '#f3a4ae';

export type MouthViseme = 'closed' | 'small_o' | 'half_open' | 'open_D';

export type ComicEyeMode =
  | 'neutral'
  | 'annoyed'
  | 'sad'
  | 'happy_arcs'
  | 'surprised'
  | 'sleepy';

export type RestingMouthMode = 'dash' | 'smile' | 'pout' | 'smirk' | 'open_awe';

export interface ComicFaceDrawParams {
  mood: CompanionMood;
  dominantEmotion: MiEmotionId;
  blinkAmount: number;
  gazeX: number;
  gazeY: number;
  isTypingSpeech: boolean;
  speechChar: string;
  speechCharIndex: number;
  expr: NeuralExpressionChannels;
  mischiefLevel: number;
  isNapping?: boolean;
}

function safeNum(v: number | undefined, fallback: number, lo: number, hi: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback;
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Pure character-to-viseme mapper synced directly to Mi's typewriter speech bubble.
 * Maps each typed letter/punctuation mark to one of 4 crisp comic mouth shapes:
 * - 'closed' (consonant presses, spaces, punctuation pauses)
 * - 'small_o' (rounded vowels o, u, w)
 * - 'open_D' (wide vowels a, e, i, y)
 * - 'half_open' (articulated consonants)
 */
export function resolveMouthViseme(ch: string, charIndex: number): MouthViseme {
  if (!ch) return 'closed';
  const c = ch.toLowerCase();
  if (/[\s.,!?;:\-–—…'"()[\]]/.test(c)) return 'closed';
  if (/[ouw]/.test(c)) return 'small_o';
  if (/[aeiy]/.test(c)) return 'open_D';
  if (/[bmpfv]/.test(c)) return 'closed';
  if (/[a-z0-9]/.test(c)) {
    return charIndex % 4 === 0 ? 'small_o' : 'half_open';
  }
  return 'half_open';
}

/**
 * Resolves Mi's iconic comic eye archetype from her 18 MoE emotions, high-level mood,
 * and continuous neural expression channels.
 */
export function resolveComicEyeMode(
  mood: CompanionMood,
  dominantEmotion: MiEmotionId,
  expr: NeuralExpressionChannels,
  isNapping = false,
): ComicEyeMode {
  if (isNapping || mood === 'sleepy' || dominantEmotion === 'sleepy_drowsy') {
    return 'sleepy';
  }

  const eyeSquintHappy = safeNum(expr.eyeSquintHappy, 0, 0, 1);
  const browTilt = safeNum(expr.browTilt, 0, -1, 1);
  const eyelidDroop = safeNum(expr.eyelidDroop, 0.25, 0, 1);

  if (
    mood === 'happy' ||
    dominantEmotion === 'joyful_giddy' ||
    dominantEmotion === 'happy' ||
    dominantEmotion === 'tender' ||
    (dominantEmotion === 'cozy' && eyeSquintHappy > 0.35) ||
    eyeSquintHappy > 0.62
  ) {
    return 'happy_arcs';
  }

  if (
    mood === 'surprised' ||
    dominantEmotion === 'startled' ||
    dominantEmotion === 'awe_struck'
  ) {
    return 'surprised';
  }

  if (
    mood === 'annoyed' ||
    dominantEmotion === 'pouty' ||
    dominantEmotion === 'sulky' ||
    browTilt > 0.45
  ) {
    return 'annoyed';
  }

  if (
    mood === 'sad' ||
    dominantEmotion === 'sad' ||
    dominantEmotion === 'lonely' ||
    dominantEmotion === 'wistful' ||
    browTilt < -0.42
  ) {
    return 'sad';
  }

  if (eyelidDroop > 0.78) {
    return 'sleepy';
  }

  return 'neutral';
}

/**
 * Resolves Mi's resting mouth silhouette when not actively speaking.
 */
export function resolveRestingMouthMode(
  mood: CompanionMood,
  dominantEmotion: MiEmotionId,
  expr: NeuralExpressionChannels,
  mischiefLevel: number,
): RestingMouthMode {
  const mouthOpen = safeNum(expr.mouthOpen, 0, 0, 1);
  const mouthCurve = safeNum(expr.mouthCurve, 0, -1, 1);
  const mischief = safeNum(mischiefLevel, 0.2, 0, 1);

  if (
    mood === 'surprised' ||
    dominantEmotion === 'startled' ||
    dominantEmotion === 'awe_struck' ||
    mouthOpen > 0.45
  ) {
    return 'open_awe';
  }

  if (
    mood === 'smug' ||
    dominantEmotion === 'mischievous' ||
    dominantEmotion === 'smug' ||
    (mischief > 0.58 && mouthCurve > -0.15)
  ) {
    return 'smirk';
  }

  if (
    mood === 'sad' ||
    mood === 'annoyed' ||
    dominantEmotion === 'sad' ||
    dominantEmotion === 'lonely' ||
    dominantEmotion === 'wistful' ||
    dominantEmotion === 'pouty' ||
    dominantEmotion === 'sulky' ||
    mouthCurve < -0.28
  ) {
    return 'pout';
  }

  if (
    mood === 'happy' ||
    dominantEmotion === 'happy' ||
    dominantEmotion === 'joyful_giddy' ||
    dominantEmotion === 'tender' ||
    dominantEmotion === 'cozy' ||
    mouthCurve > 0.26
  ) {
    return 'smile';
  }

  return 'dash';
}

/**
 * Draws Mi's razor-sharp 512x512 dynamic comic face onto a transparent 2D canvas:
 * - Chunky vertical dark-ink oval eyes right beneath her notched blunt bangs
 * - Clean upper-eyelid slice + bold comic eyelid strokes for every mood & MoE emotion
 * - 2-frame snappy horizontal-dash comic blinks
 * - Live sliding eye gaze (eyeDartX / eyeDartY + world gaze targets)
 * - Soft coral-pink oval cheek blushes (#f3a4ae) + bashful diagonal hatch lines
 * - Real typewriter-synced speaking lip-sync with muted rose interior (#c97b84)
 */
export function renderComicFaceCanvas(
  ctx: CanvasRenderingContext2D,
  params: ComicFaceDrawParams,
): { eyeMode: ComicEyeMode; viseme: MouthViseme | null; restingMouth: RestingMouthMode } {
  const {
    mood,
    dominantEmotion,
    blinkAmount,
    gazeX,
    gazeY,
    isTypingSpeech,
    speechChar,
    speechCharIndex,
    expr,
    mischiefLevel,
    isNapping = false,
  } = params;

  const w = ctx.canvas.width;
  const h = ctx.canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Face canvas coordinates calibrated cleanly inside the compact U-shaped face window
  // just below Mi's low notched blunt bangs
  const leftEyeX = 160;
  const rightEyeX = 352;
  const baseEyeY = 204;
  const mouthY = 314;

  const gx = safeNum(gazeX, 0, -1, 1) * 24;
  const gy = safeNum(gazeY, 0, -1, 1) * 14;

  const eyelidDroop = safeNum(expr.eyelidDroop, 0.24, 0, 1);
  const browTilt = safeNum(expr.browTilt, 0, -1, 1);
  const mouthCurve = safeNum(expr.mouthCurve, 0, -1, 1);
  const mouthOpen = safeNum(expr.mouthOpen, 0, 0, 1);
  const mischief = safeNum(mischiefLevel, 0.2, 0, 1);

  const isBashful =
    dominantEmotion === 'shy' ||
    dominantEmotion === 'bashful_flustered' ||
    dominantEmotion === 'tender' ||
    dominantEmotion === 'joyful_giddy' ||
    mood === 'happy';

  const blushIntensity = Math.min(
    1,
    Math.max(
      0.24,
      safeNum(expr.blushIntensity, 0.28, 0, 1),
      dominantEmotion === 'bashful_flustered' ? 0.92 : 0,
      dominantEmotion === 'shy' ? 0.72 : 0,
      mood === 'happy' || dominantEmotion === 'joyful_giddy' ? 0.62 : 0,
      dominantEmotion === 'tender' ? 0.56 : 0,
    ),
  );

  // 1. Soft Rosy Coral-Pink Cheek Blushes (#f3a4ae) tucked right under the outer eye corners
  ctx.save();
  const blushAlpha = 0.26 + blushIntensity * 0.52;
  const blushRx = 32 + blushIntensity * 11;
  const blushRy = 17 + blushIntensity * 6;

  const drawCheekBlush = (cx: number, cy: number) => {
    const grad = ctx.createRadialGradient(cx, cy, 4, cx, cy, blushRx);
    grad.addColorStop(0, `rgba(243, 164, 174, ${blushAlpha.toFixed(3)})`);
    grad.addColorStop(0.65, `rgba(243, 164, 174, ${(blushAlpha * 0.68).toFixed(3)})`);
    grad.addColorStop(1, 'rgba(243, 164, 174, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.ellipse(cx, cy, blushRx, blushRy, 0, 0, Math.PI * 2);
    ctx.fill();

    // Tiny delicate diagonal comic blush hatch lines when happy, bashful, or flustered
    if (blushIntensity > 0.46 || isBashful) {
      const hatchAlpha = Math.min(0.75, (blushIntensity - 0.25) * 0.95);
      ctx.strokeStyle = `rgba(218, 114, 130, ${hatchAlpha.toFixed(3)})`;
      ctx.lineWidth = 4.2;
      ctx.lineCap = 'round';
      for (let i = -1; i <= 1; i++) {
        const hx = cx + i * 12;
        ctx.beginPath();
        ctx.moveTo(hx - 4, cy + 6.5);
        ctx.lineTo(hx + 4.5, cy - 6.5);
        ctx.stroke();
      }
    }
  };
  drawCheekBlush(leftEyeX - 24 + gx * 0.16, baseEyeY + 58 + gy * 0.14);
  drawCheekBlush(rightEyeX + 24 + gx * 0.16, baseEyeY + 58 + gy * 0.14);
  ctx.restore();

  // 2. Chunky Iconic Comic Eyes
  const eyeMode = resolveComicEyeMode(mood, dominantEmotion, expr, isNapping);
  const snappedBlink = blinkAmount >= 0.52;

  ctx.strokeStyle = COMIC_INK;
  ctx.fillStyle = COMIC_INK;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  const drawComicEye = (cx: number, isRight: boolean) => {
    const ex = cx + gx;
    const ey = baseEyeY + gy;
    const sideSign = isRight ? -1 : 1;

    // 2a. Crisp 2-frame snapped comic blink -> clean horizontal ink dashes (— —)
    if (snappedBlink && !isNapping && eyeMode !== 'happy_arcs') {
      ctx.lineWidth = 16;
      ctx.beginPath();
      ctx.moveTo(ex - 42, ey + 6);
      ctx.lineTo(ex + 42, ey + 6);
      ctx.stroke();
      return;
    }

    // 2b. Happy / Warm / Tender -> bold, thick, smooth dark-ink ∩ ∩ smile arcs!
    if (eyeMode === 'happy_arcs') {
      ctx.lineWidth = 18;
      ctx.beginPath();
      ctx.arc(ex, ey + 24, 40, Math.PI * 1.14, Math.PI * 1.86);
      ctx.stroke();
      return;
    }

    // 2c. Sleepy / Drowsy -> heavy low half-lidded eyes with gentle curved lashes
    if (eyeMode === 'sleepy') {
      if (isNapping || blinkAmount > 0.7) {
        // Peaceful closed curved U-lids with tiny outer lashes
        ctx.lineWidth = 15;
        ctx.beginPath();
        ctx.moveTo(ex - 42, ey + 6);
        ctx.quadraticCurveTo(ex, ey + 26, ex + 42, ey + 6);
        ctx.stroke();
        // Tiny outer downward lash flick
        ctx.lineWidth = 9;
        ctx.beginPath();
        const lashX = isRight ? ex + 38 : ex - 38;
        ctx.moveTo(lashX, ey + 8);
        ctx.lineTo(lashX + (isRight ? 11 : -11), ey + 17);
        ctx.stroke();
        return;
      }

      // Half-lidded drowsy ovals
      ctx.save();
      ctx.beginPath();
      ctx.ellipse(ex, ey + 4, 37, 42, 0, 0, Math.PI * 2);
      ctx.fill();

      const lidY = ey + 2 + eyelidDroop * 10;
      ctx.globalCompositeOperation = 'destination-out';
      ctx.fillRect(ex - 62, lidY - 92, 124, 92);
      ctx.restore();

      // Gentle droopy curved upper lid + tiny lash
      ctx.lineWidth = 15.5;
      ctx.beginPath();
      ctx.moveTo(ex - 46, lidY + 2);
      ctx.quadraticCurveTo(ex, lidY - 4, ex + 46, lidY + 2);
      ctx.stroke();

      ctx.lineWidth = 9;
      const lashX = isRight ? ex + 42 : ex - 42;
      ctx.beginPath();
      ctx.moveTo(lashX, lidY + 2);
      ctx.lineTo(lashX + (isRight ? 11 : -11), lidY + 10);
      ctx.stroke();
      return;
    }

    // 2d. Surprised / Startled / Awe -> tall wide-open dark ovals + crisp white highlight dots!
    if (eyeMode === 'surprised') {
      ctx.fillStyle = COMIC_INK;
      ctx.beginPath();
      ctx.ellipse(ex, ey, 38, 50, 0, 0, Math.PI * 2);
      ctx.fill();

      // Crisp white comic catchlights
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(ex - 11, ey - 16, 8.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.arc(ex + 11, ey + 13, 4.2, 0, Math.PI * 2);
      ctx.fill();

      // High tiny surprised brows
      ctx.strokeStyle = COMIC_INK;
      ctx.lineWidth = 9.5;
      ctx.beginPath();
      ctx.arc(ex, ey - 50, 28, Math.PI * 1.22, Math.PI * 1.78);
      ctx.stroke();
      return;
    }

    // 2e. Neutral / Annoyed / Sad -> chunky vertical dark ovals sliced cleanly by crisp upper eyelid
    const ovalRx = 37;
    const ovalRy = 47;

    ctx.save();
    ctx.fillStyle = COMIC_INK;
    ctx.beginPath();
    ctx.ellipse(ex, ey + 2, ovalRx, ovalRy, 0, 0, Math.PI * 2);
    ctx.fill();

    // Subtle crisp tiny catchlight dot when curious/engaged (never overly anime, still minimalist ink)
    if (
      eyeMode === 'neutral' &&
      (dominantEmotion === 'curious' || dominantEmotion === 'mischievous' || dominantEmotion === 'smug')
    ) {
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(ex - 10, ey + 4, 4.4, 0, Math.PI * 2);
      ctx.fill();
    }

    // Determine upper eyelid slice height & slant angle
    let lidAngle = 0;
    let lidY = ey - 17 + eyelidDroop * 18;

    if (eyeMode === 'annoyed') {
      // Sharp inward-slanted eyelids (\ /) slicing diagonally down toward nose
      lidAngle = 0.29 * sideSign;
      lidY = ey - 10 + eyelidDroop * 10;
    } else if (eyeMode === 'sad') {
      // Drooping outward-slanted eyelids (/ \)
      lidAngle = -0.26 * sideSign;
      lidY = ey - 11 + eyelidDroop * 12;
    } else {
      // Neutral / Observant: flat straight horizontal eyelids (— —) slicing top quarter!
      // Subtle cheeky asymmetry when mischievous/smug or confused
      const asym =
        mood === 'confused'
          ? isRight
            ? -7
            : 6
          : dominantEmotion === 'mischievous' || dominantEmotion === 'smug' || mischief > 0.62
            ? isRight
              ? -6
              : 5
            : 0;
      lidY = ey - 18 + Math.min(0.65, eyelidDroop) * 18 + asym;
      lidAngle = safeNum(browTilt, 0, -0.35, 0.35) * 0.22 * sideSign;
    }

    // Clean upper-eyelid mask via destination-out
    ctx.save();
    ctx.globalCompositeOperation = 'destination-out';
    ctx.translate(ex, lidY);
    ctx.rotate(lidAngle);
    ctx.fillStyle = '#000000';
    ctx.fillRect(-68, -98, 136, 98);
    ctx.restore();
    ctx.restore();

    // Bold comic eyelid stroke slicing cleanly across the top of the oval
    const halfSpan = 43;
    const dx = halfSpan * Math.cos(lidAngle);
    const dy = halfSpan * Math.sin(lidAngle);
    ctx.strokeStyle = COMIC_INK;
    ctx.lineWidth = 14.5;
    ctx.beginPath();
    ctx.moveTo(ex - dx, lidY - dy);
    ctx.lineTo(ex + dx, lidY + dy);
    ctx.stroke();

    // Expressive brows hovering just above for annoyed (\ /) or sad/lonely/wistful (/ \)
    if (eyeMode === 'annoyed') {
      const browY = lidY - 26;
      const bAngle = 0.36 * sideSign;
      const bdx = 30 * Math.cos(bAngle);
      const bdy = 30 * Math.sin(bAngle);
      ctx.lineWidth = 9.5;
      ctx.beginPath();
      ctx.moveTo(ex - bdx, browY - bdy);
      ctx.lineTo(ex + bdx, browY + bdy);
      ctx.stroke();
    } else if (eyeMode === 'sad') {
      const browY = lidY - 28;
      const bAngle = -0.32 * sideSign;
      const bdx = 28 * Math.cos(bAngle);
      const bdy = 28 * Math.sin(bAngle);
      ctx.lineWidth = 8.5;
      ctx.beginPath();
      ctx.moveTo(ex - bdx, browY - bdy);
      ctx.lineTo(ex + bdx, browY + bdy);
      ctx.stroke();
    }
  };

  drawComicEye(leftEyeX, false);
  drawComicEye(rightEyeX, true);

  // 3. Mouth: Live Typewriter-Synced Speaking Lip-Sync OR Resting Comic Expression Mouth
  const mx = 256 + gx * 0.25;
  const my = mouthY + gy * 0.2;
  const restingMouth = resolveRestingMouthMode(mood, dominantEmotion, expr, mischief);
  let activeViseme: MouthViseme | null = null;

  ctx.strokeStyle = COMIC_INK;
  ctx.lineWidth = 10.5;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  if (isTypingSpeech) {
    activeViseme = resolveMouthViseme(speechChar, speechCharIndex);
    if (activeViseme === 'closed') {
      // Crisp tiny closed mouth press between syllables
      ctx.beginPath();
      ctx.moveTo(mx - 17, my + 2);
      ctx.lineTo(mx + 17, my + 2);
      ctx.stroke();
    } else if (activeViseme === 'small_o') {
      // Cute rounded 'o' with soft muted rose interior (#c97b84)
      ctx.fillStyle = COMIC_ROSE_INTERIOR;
      ctx.beginPath();
      ctx.ellipse(mx, my + 4, 13.5, 15, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.lineWidth = 9.5;
      ctx.stroke();
    } else if (activeViseme === 'half_open') {
      // Snappy half-open comic oval mouth with muted rose interior
      ctx.fillStyle = COMIC_ROSE_INTERIOR;
      ctx.beginPath();
      ctx.ellipse(mx, my + 3, 18.5, 11.5, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.lineWidth = 9.5;
      ctx.stroke();
    } else {
      // Wide open comic 'D' mouth (flat crisp top lip + rounded lower bowl + soft rose interior)
      ctx.fillStyle = COMIC_ROSE_INTERIOR;
      ctx.beginPath();
      ctx.moveTo(mx - 23, my - 4);
      ctx.lineTo(mx + 23, my - 4);
      ctx.quadraticCurveTo(mx + 22, my + 24, mx, my + 25);
      ctx.quadraticCurveTo(mx - 22, my + 24, mx - 23, my - 4);
      ctx.closePath();
      ctx.fill();
      ctx.lineWidth = 9.5;
      ctx.stroke();
    }
  } else {
    // Snap cleanly back to resting expression mouth!
    if (restingMouth === 'open_awe') {
      const r = 9.5 + Math.max(mouthOpen, 0.45) * 6;
      ctx.fillStyle = COMIC_ROSE_INTERIOR;
      ctx.beginPath();
      ctx.ellipse(mx, my + 4, r * 0.85, r, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.lineWidth = 9.5;
      ctx.stroke();
    } else if (restingMouth === 'smirk') {
      // Cheeky lopsided smirk (‿)
      const lift = 8 + Math.max(0, mischief - 0.35) * 14;
      ctx.beginPath();
      ctx.moveTo(mx - 20, my + 4);
      ctx.quadraticCurveTo(mx + 2, my + 9, mx + 23, my + 2 - lift);
      ctx.stroke();
    } else if (restingMouth === 'pout') {
      // Tiny downturned pout (︵)
      const drop = 11 + Math.abs(Math.min(0, mouthCurve)) * 7;
      ctx.beginPath();
      ctx.moveTo(mx - 19, my + 8);
      ctx.quadraticCurveTo(mx, my + 8 - drop, mx + 19, my + 8);
      ctx.stroke();
    } else if (restingMouth === 'smile') {
      // Neat small happy smile (◡)
      const dip = 13 + Math.max(0, mouthCurve) * 8;
      ctx.beginPath();
      ctx.moveTo(mx - 20, my - 1);
      ctx.quadraticCurveTo(mx, my - 1 + dip, mx + 20, my - 1);
      ctx.stroke();
    } else {
      // Iconic deadpan/neutral crisp horizontal dash (—)
      const microCurve = mouthCurve * 6;
      ctx.beginPath();
      ctx.moveTo(mx - 17, my + 2 - microCurve * 0.3);
      ctx.quadraticCurveTo(mx, my + 2 + microCurve, mx + 17, my + 2 - microCurve * 0.3);
      ctx.stroke();
    }
  }

  return { eyeMode, viseme: activeViseme, restingMouth };
}
