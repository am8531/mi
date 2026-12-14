import type { DrawOperation } from '../types';

export interface InkStrokeOptions {
  color?: string;
  baseWidth?: number;
  jitter?: number;
  seed?: number;
  eraser?: boolean;
}

/** Deterministic fast PRNG for consistent organic pen wobble */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Shared Hand-Drawn Wobbly Ink Engine:
 * Renders felt-tip pen strokes with subtle organic pressure variation,
 * micro-jitter along paths, and natural tapered endpoints.
 */
export function drawInkStroke(
  ctx: CanvasRenderingContext2D,
  points: [number, number][],
  options: InkStrokeOptions = {},
): void {
  if (points.length === 0) return;

  const {
    color = '#2a231d',
    baseWidth = 6,
    jitter = 1.15,
    seed = Math.round((points[0][0] * 13 + points[0][1] * 31) * 100),
    eraser = false,
  } = options;

  const rand = mulberry32(seed);

  ctx.save();
  if (eraser) {
    ctx.globalCompositeOperation = 'destination-out';
    ctx.strokeStyle = 'rgba(0,0,0,1)';
    ctx.fillStyle = 'rgba(0,0,0,1)';
  } else {
    ctx.globalCompositeOperation = 'source-over';
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
  }
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  if (points.length === 1) {
    const [x, y] = points[0];
    ctx.beginPath();
    ctx.arc(x, y, baseWidth * 0.52, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    return;
  }

  // Subdivide long segments so felt-tip jitter feels natural on straight AI lines too
  const dense: [number, number][] = [points[0]];
  for (let i = 1; i < points.length; i++) {
    const [x0, y0] = points[i - 1];
    const [x1, y1] = points[i];
    const dist = Math.hypot(x1 - x0, y1 - y0);
    const steps = Math.max(1, Math.min(28, Math.ceil(dist / 10)));
    for (let s = 1; s <= steps; s++) {
      const t = s / steps;
      const wobble = s === steps ? 0.3 : 1.0;
      const jx = (rand() - 0.5) * 2 * jitter * wobble;
      const jy = (rand() - 0.5) * 2 * jitter * wobble;
      dense.push([x0 + (x1 - x0) * t + jx, y0 + (y1 - y0) * t + jy]);
    }
  }

  // Render segment-by-segment with subtle pressure taper at start/end
  const total = dense.length - 1;
  for (let i = 0; i < total; i++) {
    const t = total > 1 ? i / total : 0.5;
    const edgeTaper = Math.min(1, Math.min(t * 7, (1 - t) * 7) + 0.45);
    const pressureWave = 0.88 + 0.24 * Math.sin(t * Math.PI * 3.1 + seed * 0.01);
    ctx.lineWidth = Math.max(1.2, baseWidth * edgeTaper * pressureWave);

    ctx.beginPath();
    ctx.moveTo(dense[i][0], dense[i][1]);
    ctx.lineTo(dense[i + 1][0], dense[i + 1][1]);
    ctx.stroke();
  }

  // Subtle double-pass dry-pen edge texture for non-eraser strokes
  if (!eraser && baseWidth >= 3.5) {
    ctx.globalAlpha = 0.22;
    ctx.lineWidth = Math.max(1, baseWidth * 0.48);
    ctx.beginPath();
    ctx.moveTo(dense[0][0] + 0.6, dense[0][1] - 0.5);
    for (let i = 1; i < dense.length; i++) {
      ctx.lineTo(
        dense[i][0] + (rand() - 0.5) * 1.4,
        dense[i][1] + (rand() - 0.5) * 1.4,
      );
    }
    ctx.stroke();
  }

  ctx.restore();
}

/**
 * Generates sampled pixel points for a normalized DrawOperation so the AI
 * can animate stroke-by-stroke with her floating hand tracking the tip.
 */
export function buildOperationPaths(
  op: DrawOperation,
  width: number,
  height: number,
): [number, number][][] {
  const px = (n: number | undefined, fallback = 0.5) =>
    Math.max(0.02, Math.min(0.98, n ?? fallback)) * width;
  const py = (n: number | undefined, fallback = 0.5) =>
    Math.max(0.02, Math.min(0.98, n ?? fallback)) * height;

  switch (op.op) {
    case 'line': {
      return [
        [
          [px(op.x, 0.2), py(op.y, 0.2)],
          [px(op.x2, 0.8), py(op.y2, 0.8)],
        ],
      ];
    }
    case 'polyline': {
      if (!op.points || op.points.length < 2) return [];
      return [op.points.map(([x, y]) => [px(x), py(y)])];
    }
    case 'circle': {
      const cx = px(op.x, 0.5);
      const cy = py(op.y, 0.5);
      const r = Math.max(0.015, Math.min(0.45, op.r ?? 0.08)) * width;
      const pts: [number, number][] = [];
      const segments = 26;
      // Slight overshoot (1.04 turns) feels hand-drawn!
      for (let i = 0; i <= segments; i++) {
        const a = (i / segments) * Math.PI * 2.04 - Math.PI * 0.5;
        pts.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]);
      }
      return [pts];
    }
    case 'arc': {
      const cx = px(op.x, 0.5);
      const cy = py(op.y, 0.5);
      const r = Math.max(0.015, Math.min(0.45, op.r ?? 0.1)) * width;
      const a0 = op.startAngle ?? 0;
      const a1 = op.endAngle ?? Math.PI;
      const pts: [number, number][] = [];
      const segments = 18;
      for (let i = 0; i <= segments; i++) {
        const a = a0 + ((a1 - a0) * i) / segments;
        pts.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]);
      }
      return [pts];
    }
    case 'scribble': {
      const cx = px(op.x, 0.5);
      const cy = py(op.y, 0.5);
      const r = Math.max(0.03, Math.min(0.3, op.r ?? 0.08)) * width;
      const pts: [number, number][] = [];
      for (let i = 0; i <= 18; i++) {
        const t = i / 18;
        const a = t * Math.PI * 5.2;
        const rad = r * (0.25 + 0.75 * t);
        pts.push([cx + Math.cos(a) * rad, cy + Math.sin(a) * rad * 0.78]);
      }
      return [pts];
    }
    default:
      return [];
  }
}

export function drawInkText(
  ctx: CanvasRenderingContext2D,
  text: string,
  nx: number,
  ny: number,
  sizeNorm = 0.07,
  color = '#2a231d',
): void {
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;
  const fontSize = Math.max(16, Math.round(sizeNorm * w));
  ctx.save();
  ctx.font = `500 ${fontSize}px "IBM Plex Mono", monospace`;
  ctx.fillStyle = color;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  // Tiny hand-drawn tilt
  const x = Math.max(0.06, Math.min(0.94, nx)) * w;
  const y = Math.max(0.06, Math.min(0.94, ny)) * h;
  ctx.translate(x, y);
  ctx.rotate(-0.025);
  ctx.fillText(text.slice(0, 36), 0, 0);
  ctx.restore();
}

export function eraseInkRegion(
  ctx: CanvasRenderingContext2D,
  nx: number,
  ny: number,
  rNorm = 0.08,
): void {
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;
  ctx.save();
  ctx.globalCompositeOperation = 'destination-out';
  ctx.beginPath();
  ctx.arc(nx * w, ny * h, Math.max(12, rNorm * w), 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

export function drawStampGrid(ctx: CanvasRenderingContext2D): void {
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;
  const baseWidth = Math.max(5, w * 0.0085);
  const lines: [number, number][][] = [
    [
      [w * 0.36, h * 0.14],
      [w * 0.355, h * 0.86],
    ],
    [
      [w * 0.645, h * 0.13],
      [w * 0.64, h * 0.87],
    ],
    [
      [w * 0.14, h * 0.36],
      [w * 0.86, h * 0.355],
    ],
    [
      [w * 0.135, h * 0.64],
      [w * 0.865, h * 0.645],
    ],
  ];
  lines.forEach((pts, idx) =>
    drawInkStroke(ctx, pts, {
      color: '#2a231d',
      baseWidth,
      jitter: w * 0.0022,
      seed: 101 + idx * 37,
    }),
  );
}

export function drawStampHangman(ctx: CanvasRenderingContext2D): void {
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;
  const baseWidth = Math.max(5, w * 0.0085);
  const strokes: [number, number][][] = [
    // Base
    [
      [w * 0.16, h * 0.78],
      [w * 0.44, h * 0.78],
    ],
    // Vertical pole
    [
      [w * 0.28, h * 0.78],
      [w * 0.28, h * 0.18],
    ],
    // Top beam
    [
      [w * 0.27, h * 0.18],
      [w * 0.62, h * 0.18],
    ],
    // Rope
    [
      [w * 0.61, h * 0.18],
      [w * 0.61, h * 0.29],
    ],
    // 5 letter blanks along bottom
    [
      [w * 0.18, h * 0.9],
      [w * 0.28, h * 0.9],
    ],
    [
      [w * 0.32, h * 0.9],
      [w * 0.42, h * 0.9],
    ],
    [
      [w * 0.46, h * 0.9],
      [w * 0.56, h * 0.9],
    ],
    [
      [w * 0.6, h * 0.9],
      [w * 0.7, h * 0.9],
    ],
    [
      [w * 0.74, h * 0.9],
      [w * 0.84, h * 0.9],
    ],
  ];
  strokes.forEach((pts, idx) =>
    drawInkStroke(ctx, pts, {
      color: '#2a231d',
      baseWidth,
      jitter: w * 0.002,
      seed: 505 + idx * 19,
    }),
  );
}

/** Playful dot-to-dot star & studio frame doodle starter */
export function drawStampStar(ctx: CanvasRenderingContext2D): void {
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;
  const cx = w * 0.5;
  const cy = h * 0.5;
  const rOuter = w * 0.34;
  const rInner = w * 0.14;

  const pts: [number, number][] = [];
  for (let i = 0; i < 10; i++) {
    const ang = -Math.PI / 2 + (i * Math.PI) / 5;
    const r = i % 2 === 0 ? rOuter : rInner;
    pts.push([cx + Math.cos(ang) * r, cy + Math.sin(ang) * r]);
  }

  ctx.save();
  ctx.fillStyle = '#c45335';
  ctx.font = `600 ${Math.round(w * 0.032)}px "IBM Plex Mono", monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  pts.forEach(([px, py], idx) => {
    ctx.beginPath();
    ctx.arc(px, py, w * 0.011, 0, Math.PI * 2);
    ctx.fill();
    const labelOffset = idx % 2 === 0 ? 1.13 : 0.8;
    const lx = cx + (px - cx) * labelOffset;
    const ly = cy + (py - cy) * labelOffset;
    ctx.fillStyle = '#6f6458';
    ctx.fillText(String(idx + 1), lx, ly);
    ctx.fillStyle = '#c45335';
  });
  ctx.restore();
}

/**
 * Exports a compact JPEG data URL of a drawing canvas onto warm paper `#f7f5f0`
 * WITH a subtle labeled [0..1] coordinate grid overlay ONLY in this hidden offscreen copy
 * so Gemini has crisp spatial alignment when drawing back.
 */
export function exportCanvasWithCoordGrid(
  sourceCanvas: HTMLCanvasElement,
  outSize = 512,
  showGrid = true,
): { dataUrl: string; hasInk: boolean } {
  const srcCtx = sourceCanvas.getContext('2d', { willReadFrequently: true });
  let hasInk = false;
  if (srcCtx) {
    const data = srcCtx.getImageData(
      0,
      0,
      sourceCanvas.width,
      sourceCanvas.height,
    ).data;
    // Fast strided alpha scan to detect any drawn strokes
    for (let i = 3; i < data.length; i += 64) {
      if (data[i] > 20) {
        hasInk = true;
        break;
      }
    }
  }

  const off = document.createElement('canvas');
  off.width = outSize;
  off.height = outSize;
  const ctx = off.getContext('2d');
  if (!ctx) return { dataUrl: '', hasInk };

  // Warm archival paper background
  ctx.fillStyle = '#fbf7ee';
  ctx.fillRect(0, 0, outSize, outSize);

  // Subtle coordinate grid for multimodal vision alignment
  if (showGrid) {
    ctx.save();
    ctx.strokeStyle = 'rgba(120, 115, 105, 0.24)';
    ctx.fillStyle = 'rgba(90, 85, 78, 0.65)';
    ctx.lineWidth = 1;
    ctx.font = '11px monospace';

    const ticks = [0.2, 0.4, 0.5, 0.6, 0.8];
    for (const t of ticks) {
      const p = t * outSize;
      ctx.beginPath();
      ctx.moveTo(p, 0);
      ctx.lineTo(p, outSize);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(0, p);
      ctx.lineTo(outSize, p);
      ctx.stroke();

      ctx.fillText(`x=${t.toFixed(1)}`, p + 2, 12);
      ctx.fillText(`y=${t.toFixed(1)}`, 3, p - 3);
    }
    ctx.restore();
  }

  // Draw the actual user/AI ink strokes on top
  ctx.drawImage(sourceCanvas, 0, 0, outSize, outSize);

  return {
    dataUrl: off.toDataURL('image/jpeg', 0.78),
    hasInk,
  };
}

/**
 * Renders a crisp, unmistakable thumbnail PNG onto warm off-white sketchbook paper (`#FAF8F3`)
 * with tight ink-bounds cropping and subtle 5-point micro-offset stroke reinforcement so thin
 * strokes drawn on a 1024px/512px transparent canvas stay sharply visible at thumbnail size.
 */
export function renderSketchThumbnailDataUrl(
  sourceCanvas: HTMLCanvasElement,
  outSize = 320,
): string {
  const w = sourceCanvas.width || 512;
  const h = sourceCanvas.height || 512;
  const off = document.createElement('canvas');
  off.width = outSize;
  off.height = outSize;
  const ctx = off.getContext('2d');
  if (!ctx) return sourceCanvas.toDataURL('image/png');

  // Warm sketchbook paper background (#FAF8F3)
  ctx.fillStyle = '#FAF8F3';
  ctx.fillRect(0, 0, outSize, outSize);

  // Compute tight ink bounding box so drawings fill the thumbnail cleanly
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;
  const srcCtx = sourceCanvas.getContext('2d', { willReadFrequently: true });
  if (srcCtx) {
    try {
      const img = srcCtx.getImageData(0, 0, w, h).data;
      const step = w >= 1024 ? 2 : 1;
      for (let y = 0; y < h; y += step) {
        const rowOffset = y * w * 4;
        for (let x = 0; x < w; x += step) {
          if (img[rowOffset + x * 4 + 3] > 18) {
            if (x < minX) minX = x;
            if (y < minY) minY = y;
            if (x > maxX) maxX = x;
            if (y > maxY) maxY = y;
          }
        }
      }
    } catch {
      /* ignore security/canvas errors */
    }
  }

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';

  if (maxX > minX && maxY > minY) {
    const padSrc = Math.max(12, Math.round(Math.max(maxX - minX, maxY - minY) * 0.08));
    const sx = Math.max(0, minX - padSrc);
    const sy = Math.max(0, minY - padSrc);
    const sw = Math.min(w - sx, maxX - minX + padSrc * 2);
    const sh = Math.min(h - sy, maxY - minY + padSrc * 2);

    const margin = Math.round(outSize * 0.1);
    const avail = outSize - margin * 2;
    const scale = Math.min(avail / Math.max(1, sw), avail / Math.max(1, sh));
    const dw = Math.max(1, sw * scale);
    const dh = Math.max(1, sh * scale);
    const dx = (outSize - dw) * 0.5;
    const dy = (outSize - dh) * 0.5;

    // 5-point micro-offset reinforcement keeps fine strokes crisp and dark when downscaled
    const offsets: readonly [number, number, number][] = [
      [-0.85, 0, 0.55],
      [0.85, 0, 0.55],
      [0, -0.85, 0.55],
      [0, 0.85, 0.55],
      [0, 0, 1.0],
    ];
    for (const [ox, oy, alpha] of offsets) {
      ctx.globalAlpha = alpha;
      ctx.drawImage(sourceCanvas, sx, sy, sw, sh, dx + ox, dy + oy, dw, dh);
    }
    ctx.globalAlpha = 1;
  } else {
    // Subtle faint paper guide if saved blank
    ctx.strokeStyle = 'rgba(43, 41, 54, 0.12)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(18, 18, outSize - 36, outSize - 36);
  }

  return off.toDataURL('image/png');
}

