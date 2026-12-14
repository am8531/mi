/**
 * RetinalScannerView.tsx
 * ---------------------------------------------------------------------------
 * Full "MIND'S EYE" tactical retinal targeting scanner tab:
 *  - Framed live POV feed in a high-tech optical scanner with crosshair reticle,
 *    animated scanline sweep, corner brackets, and peripheral telemetry ticks
 *    (FOV 62°, 768-D VEC, SLOT 2 MS)
 *  - View mode switcher (Understood | Mind's Eye | Raw POV)
 *  - Glance Now + 3D Focus Line toggle
 *  - Top-4 live cosine-similarity lock bars
 *  - Integrated Teach Current View & Teach Easel Sketch command bar + concept chips
 */

import { useEffect, useRef } from 'react';
import { Crosshair, RefreshCw, Sparkles, X } from 'lucide-react';
import {
  FIRST_PERSON_CAPTURE_SIZE,
  miFirstPersonVision,
  type ClipInterpretationItem,
  type PrimaryAttentionFocus,
  type ProjectedWorldBox,
} from '../../brain/miFirstPersonVision';
import { miCortexRuntime } from '../../brain/miCortexRuntime';

export type VisionRenderMode = 'understood' | 'minds_eye' | 'raw';

export interface RetinalScannerViewProps {
  mode: VisionRenderMode;
  onModeChange: (mode: VisionRenderMode) => void;
  frameRevision: number;
  projectedBoxes: ReadonlyArray<ProjectedWorldBox>;
  primaryFocus: PrimaryAttentionFocus | null;
  clipInterpretations: ReadonlyArray<ClipInterpretationItem>;
  isGlancing: boolean;
  focusLineEnabled: boolean;
  latencyBadgeText: string;
  slot2LatencyMs: number;
  embeddingDim: number;
  teachInput: string;
  onTeachInputChange: (val: string) => void;
  teachStatus: string | null;
  teachingBusy: boolean;
  canTeachSketch: boolean;
  onTeach: (source: 'view' | 'canvas') => void;
  taughtDoodles: ReadonlyArray<{ id: string; label: string }>;
}

function RetinalOpticalCanvas({
  mode,
  boxes,
  frameRevision,
}: {
  mode: VisionRenderMode;
  boxes: ReadonlyArray<ProjectedWorldBox>;
  frameRevision: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const SIZE = 204;
    const rgba = miFirstPersonVision.getLatestFrameRgba();
    ctx.clearRect(0, 0, SIZE, SIZE);
    ctx.fillStyle = '#070D1C';
    ctx.fillRect(0, 0, SIZE, SIZE);

    if (!rgba) {
      // Tactical optical grid while waiting for first POV render
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.14)';
      ctx.lineWidth = 1;
      for (let g = 24; g < SIZE; g += 24) {
        ctx.beginPath();
        ctx.moveTo(g, 0);
        ctx.lineTo(g, SIZE);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(0, g);
        ctx.lineTo(SIZE, g);
        ctx.stroke();
      }
      ctx.fillStyle = 'rgba(148, 163, 184, 0.8)';
      ctx.font = '600 10px "IBM Plex Mono", ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillText('AWAITING RETINAL FEED', SIZE * 0.5, SIZE * 0.5 - 4);
      ctx.fillStyle = 'rgba(56, 189, 248, 0.72)';
      ctx.font = '500 9px "IBM Plex Mono", ui-monospace, monospace';
      ctx.fillText('TAP GLANCE NOW', SIZE * 0.5, SIZE * 0.5 + 12);
      return;
    }

    if (!offscreenRef.current) {
      const off = document.createElement('canvas');
      off.width = FIRST_PERSON_CAPTURE_SIZE;
      off.height = FIRST_PERSON_CAPTURE_SIZE;
      offscreenRef.current = off;
    }
    const offCtx = offscreenRef.current.getContext('2d');
    if (offCtx) {
      const img = offCtx.createImageData(FIRST_PERSON_CAPTURE_SIZE, FIRST_PERSON_CAPTURE_SIZE);
      img.data.set(rgba);
      offCtx.putImageData(img, 0, 0);
      ctx.drawImage(offscreenRef.current, 0, 0, SIZE, SIZE);
    }

    // Subtle retinal vignette
    const vig = ctx.createRadialGradient(
      SIZE * 0.5,
      SIZE * 0.5,
      SIZE * 0.28,
      SIZE * 0.5,
      SIZE * 0.5,
      SIZE * 0.72,
    );
    vig.addColorStop(0, 'rgba(6, 9, 19, 0)');
    vig.addColorStop(1, 'rgba(6, 9, 19, 0.45)');
    ctx.fillStyle = vig;
    ctx.fillRect(0, 0, SIZE, SIZE);

    if (mode === 'raw') return;

    const scale = SIZE / FIRST_PERSON_CAPTURE_SIZE;

    if (mode === 'minds_eye') {
      // Holographic salience heatmap overlay
      ctx.fillStyle = 'rgba(6, 11, 24, 0.36)';
      ctx.fillRect(0, 0, SIZE, SIZE);

      for (let i = 0; i < boxes.length; i++) {
        const box = boxes[i];
        const cx = box.rect.cx * scale;
        const cy = box.rect.cy * scale;
        const rad = Math.max(24, Math.max(box.rect.w, box.rect.h) * scale * 0.72);
        const alpha = Math.max(0.24, Math.min(0.68, box.saliencePct / 100));
        const grad = ctx.createRadialGradient(cx, cy, 4, cx, cy, rad);
        grad.addColorStop(
          0,
          box.isPrimaryFocus
            ? `rgba(56, 189, 248, ${alpha.toFixed(2)})`
            : `rgba(129, 140, 248, ${(alpha * 0.82).toFixed(2)})`,
        );
        grad.addColorStop(1, 'rgba(6, 9, 19, 0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(cx, cy, rad, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Target lock brackets & labels
    for (let i = 0; i < boxes.length; i++) {
      const box = boxes[i];
      const x = box.rect.x * scale;
      const y = box.rect.y * scale;
      const w = box.rect.w * scale;
      const h = box.rect.h * scale;
      const tick = Math.min(10, w * 0.32, h * 0.32);

      ctx.strokeStyle = box.isPrimaryFocus ? '#38BDF8' : 'rgba(129, 140, 248, 0.78)';
      ctx.lineWidth = box.isPrimaryFocus ? 1.8 : 1.15;
      ctx.beginPath();
      ctx.moveTo(x, y + tick);
      ctx.lineTo(x, y);
      ctx.lineTo(x + tick, y);
      ctx.moveTo(x + w - tick, y);
      ctx.lineTo(x + w, y);
      ctx.lineTo(x + w, y + tick);
      ctx.moveTo(x, y + h - tick);
      ctx.lineTo(x, y + h);
      ctx.lineTo(x + tick, y + h);
      ctx.moveTo(x + w - tick, y + h);
      ctx.lineTo(x + w, y + h);
      ctx.lineTo(x + w, y + h - tick);
      ctx.stroke();

      if (box.isPrimaryFocus || mode === 'understood') {
        const tag = `${box.label.toUpperCase()} ${Math.round(box.saliencePct)}%`;
        ctx.textAlign = 'left';
        ctx.font = '600 8.5px "IBM Plex Mono", ui-monospace, monospace';
        const tw = Math.min(SIZE - 8, ctx.measureText(tag).width + 8);
        const lx = Math.max(4, Math.min(SIZE - tw - 4, x));
        const ly = Math.max(15, Math.min(SIZE - 4, y - 3));
        ctx.fillStyle = 'rgba(6, 9, 19, 0.88)';
        ctx.fillRect(lx, ly - 11, tw, 13);
        ctx.strokeStyle = box.isPrimaryFocus
          ? 'rgba(56, 189, 248, 0.7)'
          : 'rgba(129, 140, 248, 0.45)';
        ctx.lineWidth = 0.8;
        ctx.strokeRect(lx, ly - 11, tw, 13);
        ctx.fillStyle = box.isPrimaryFocus ? '#E0F2FE' : '#C7D2FE';
        ctx.fillText(tag, lx + 4, ly - 2, tw - 6);
      }
    }
  }, [mode, boxes, frameRevision]);

  return (
    <div className="relative w-[204px] h-[204px] rounded-xl border border-sky-400/35 bg-[#060913] overflow-hidden shrink-0 shadow-[0_0_24px_rgba(56,189,248,0.12)]">
      <canvas
        ref={canvasRef}
        width={204}
        height={204}
        data-testid="observatory-pov-canvas"
        className="w-full h-full block"
      />
      {/* Corner reticle brackets */}
      <span className="pointer-events-none absolute top-2 left-2 w-3.5 h-3.5 border-t-2 border-l-2 border-cyan-300/85" />
      <span className="pointer-events-none absolute top-2 right-2 w-3.5 h-3.5 border-t-2 border-r-2 border-cyan-300/85" />
      <span className="pointer-events-none absolute bottom-2 left-2 w-3.5 h-3.5 border-b-2 border-l-2 border-cyan-300/85" />
      <span className="pointer-events-none absolute bottom-2 right-2 w-3.5 h-3.5 border-b-2 border-r-2 border-cyan-300/85" />

      {/* Center optical crosshair reticle */}
      <svg
        viewBox="0 0 204 204"
        className="pointer-events-none absolute inset-0 w-full h-full"
        aria-hidden="true"
      >
        <circle
          cx="102"
          cy="102"
          r="26"
          fill="none"
          stroke="rgba(56, 189, 248, 0.28)"
          strokeDasharray="3 4"
        />
        <line x1="102" y1="68" x2="102" y2="86" stroke="rgba(56, 189, 248, 0.42)" strokeWidth="1" />
        <line x1="102" y1="118" x2="102" y2="136" stroke="rgba(56, 189, 248, 0.42)" strokeWidth="1" />
        <line x1="68" y1="102" x2="86" y2="102" stroke="rgba(56, 189, 248, 0.42)" strokeWidth="1" />
        <line x1="118" y1="102" x2="136" y2="102" stroke="rgba(56, 189, 248, 0.42)" strokeWidth="1" />
      </svg>

      {/* Animated retinal scanline sweep */}
      <span className="pointer-events-none absolute inset-x-0 top-0 h-8 bg-gradient-to-b from-cyan-400/0 via-cyan-300/30 to-cyan-400/0 hud-scanline-sweep" />
    </div>
  );
}

export function RetinalScannerView({
  mode,
  onModeChange,
  frameRevision,
  projectedBoxes,
  primaryFocus,
  clipInterpretations,
  isGlancing,
  focusLineEnabled,
  latencyBadgeText,
  slot2LatencyMs,
  embeddingDim,
  teachInput,
  onTeachInputChange,
  teachStatus,
  teachingBusy,
  canTeachSketch,
  onTeach,
  taughtDoodles,
}: RetinalScannerViewProps) {
  // Build top-4 cosine-similarity locks (preferring real CLIP items, supplementing with visible focus boxes if fewer than 4)
  const topLocks: Array<{ label: string; pct: number; isTaught: boolean; source: string }> =
    clipInterpretations.slice(0, 4).map((item) => ({
      label: item.label,
      pct: Math.max(0, Math.min(100, Math.round(item.score * 100))),
      isTaught: item.isUserTaught,
      source: item.source === 'clip' ? 'COS' : 'PRIOR',
    }));

  if (topLocks.length < 4 && projectedBoxes.length > 0) {
    const existing = new Set(topLocks.map((t) => t.label.toLowerCase()));
    for (const box of projectedBoxes) {
      if (topLocks.length >= 4) break;
      if (existing.has(box.label.toLowerCase())) continue;
      existing.add(box.label.toLowerCase());
      topLocks.push({
        label: box.label,
        pct: Math.max(0, Math.min(100, Math.round(box.saliencePct))),
        isTaught: box.isTaught,
        source: 'SAL',
      });
    }
  }

  return (
    <div className="space-y-3" data-testid="retinal-scanner-view">
      {/* Peripheral Optical Telemetry Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg border border-sky-400/20 bg-[#080E1E]/90 font-sketch-mono text-[10px] text-slate-300 tabular-nums">
        <span className="text-sky-300">FOV 62° · 224²</span>
        <span className="text-indigo-300">{embeddingDim || 768}-D VEC</span>
        <span className="text-cyan-300">
          SLOT 2 {slot2LatencyMs > 0 ? `${Math.round(slot2LatencyMs)}MS` : 'READY'}
        </span>
      </div>

      {/* Main Optical Scanner + Controls & Top-4 Locks */}
      <div className="flex flex-col sm:flex-row gap-3 items-center sm:items-start">
        <RetinalOpticalCanvas
          mode={mode}
          boxes={projectedBoxes}
          frameRevision={frameRevision}
        />

        <div className="flex-1 w-full min-w-0 space-y-2.5">
          {/* Mode Switcher */}
          <div
            className="grid grid-cols-3 gap-1 p-1 rounded-lg border border-sky-400/20 bg-[#070C1A]"
            role="group"
            aria-label="Retinal view mode"
          >
            {(
              [
                ['understood', 'Understood'],
                ['minds_eye', "Mind's Eye"],
                ['raw', 'Raw POV'],
              ] as const
            ).map(([m, label]) => (
              <button
                key={m}
                type="button"
                onClick={() => onModeChange(m)}
                className={`py-1.5 px-1.5 rounded-md font-sketch-mono text-[10px] font-semibold whitespace-nowrap transition-colors cursor-pointer ${
                  mode === m
                    ? 'bg-sky-400/20 text-sky-200 border border-sky-400/50'
                    : 'text-slate-400 hover:text-slate-200 border border-transparent'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {/* Action Row: Glance Now + 3D Focus Line */}
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => miFirstPersonVision.requestImmediateGlance('manual_observatory')}
              data-testid="observatory-glance-btn"
              className="flex-1 min-h-[34px] px-2.5 rounded-lg bg-sky-500/20 hover:bg-sky-500/30 border border-sky-400/55 text-sky-100 font-sketch-mono text-[11px] font-semibold flex items-center justify-center gap-1.5 whitespace-nowrap transition-colors cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isGlancing ? 'animate-spin' : ''}`} />
              <span>Glance Now</span>
            </button>
            <button
              type="button"
              aria-pressed={focusLineEnabled}
              onClick={() => miFirstPersonVision.setFocusLineEnabled(!focusLineEnabled)}
              className={`min-h-[34px] px-2.5 rounded-lg border font-sketch-mono text-[11px] font-semibold flex items-center gap-1.5 whitespace-nowrap transition-colors cursor-pointer ${
                focusLineEnabled
                  ? 'bg-indigo-500/25 text-indigo-100 border-indigo-400/65'
                  : 'bg-[#090F21] text-slate-300 border-sky-400/20 hover:border-sky-400/45'
              }`}
            >
              <Crosshair className="w-3.5 h-3.5" />
              <span>3D Focus</span>
            </button>
          </div>

          {/* Primary Focus & Latency Readout */}
          <div className="flex items-center justify-between gap-2 text-[10px] font-sketch-mono">
            <span className="text-slate-400 truncate">
              LOCK: <span className="text-sky-200">{primaryFocus ? primaryFocus.label : 'Clearing'}</span>
            </span>
            <span className="text-indigo-300 tabular-nums shrink-0">{latencyBadgeText}</span>
          </div>

          {/* Top-4 Live Cosine-Similarity Lock Bars */}
          <div className="space-y-1.5 pt-0.5" data-testid="retinal-top-concepts">
            <div className="flex items-center justify-between text-[9.5px] font-sketch-mono uppercase tracking-wider text-slate-400">
              <span>Top-4 Cosine Locks</span>
              <span className="text-sky-400/80">SIM %</span>
            </div>
            {topLocks.length > 0 ? (
              topLocks.map((item) => (
                <div key={item.label} className="space-y-0.5">
                  <div className="flex items-center justify-between gap-2 text-[10.5px] font-sketch-mono">
                    <span className="truncate text-slate-200">
                      {item.label}
                      {item.isTaught ? ' ★' : ''}
                    </span>
                    <span className="text-sky-300 tabular-nums shrink-0">{item.pct}%</span>
                  </div>
                  <div className="h-1.5 rounded-full bg-slate-800/90 overflow-hidden border border-sky-400/10">
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{
                        width: `${Math.max(6, item.pct)}%`,
                        background: item.isTaught
                          ? 'linear-gradient(90deg, #A78BFA, #F472B6)'
                          : 'linear-gradient(90deg, #38BDF8, #818CF8)',
                      }}
                    />
                  </div>
                </div>
              ))
            ) : (
              <p className="text-[11px] font-sketch-mono text-slate-400">
                Tap Glance Now to lock live visual vectors.
              </p>
            )}
          </div>
        </div>
      </div>

      {/* Integrated One-Tap Teach Command Bar & Glowing Concept Chips */}
      <div className="obsidian-hud-card rounded-xl p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="font-sketch-mono text-[10.5px] font-semibold uppercase tracking-wider text-sky-300 flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-cyan-300" />
            <span>Teach Mi What She Sees</span>
          </span>
          <span className="font-sketch-mono text-[10px] text-slate-400 tabular-nums">
            {taughtDoodles.length} ENCODED
          </span>
        </div>

        <input
          type="text"
          value={teachInput}
          onChange={(e) => onTeachInputChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && teachInput.trim()) {
              onTeach('view');
            }
          }}
          placeholder="Label concept (e.g. lantern, cat, teacup)…"
          aria-label="Concept name to teach Mi"
          data-testid="observatory-teach-input"
          className="w-full px-3 py-2 rounded-lg bg-[#060913] border border-sky-400/25 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-sky-400"
        />

        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            disabled={!teachInput.trim() || teachingBusy}
            onClick={() => onTeach('view')}
            data-testid="observatory-teach-view-btn"
            className="min-h-[34px] px-2.5 rounded-lg bg-sky-500/20 hover:bg-sky-500/30 border border-sky-400/50 text-sky-100 font-sketch-mono text-[10.5px] font-semibold whitespace-nowrap disabled:opacity-40 transition-colors cursor-pointer"
          >
            Teach Current View
          </button>
          <button
            type="button"
            disabled={!teachInput.trim() || teachingBusy || !canTeachSketch}
            onClick={() => onTeach('canvas')}
            data-testid="observatory-teach-sketch-btn"
            className="min-h-[34px] px-2.5 rounded-lg bg-indigo-500/20 hover:bg-indigo-500/30 border border-indigo-400/50 text-indigo-100 font-sketch-mono text-[10.5px] font-semibold whitespace-nowrap disabled:opacity-40 transition-colors cursor-pointer"
          >
            Teach Easel Sketch
          </button>
        </div>

        {teachStatus && (
          <p className="font-sketch-mono text-[10.5px] text-cyan-300" role="status">
            {teachStatus}
          </p>
        )}

        {taughtDoodles.length > 0 && (
          <div className="flex flex-wrap gap-1.5 pt-0.5">
            {taughtDoodles.map((chip) => (
              <span
                key={chip.id}
                className="inline-flex items-center gap-1.5 pl-2.5 pr-1.5 py-1 rounded-full border border-sky-400/35 bg-sky-500/10 text-[10.5px] font-sketch-mono text-sky-100 shadow-[0_0_10px_rgba(56,189,248,0.12)]"
              >
                <span>{chip.label}</span>
                <button
                  type="button"
                  aria-label={`Remove taught concept ${chip.label}`}
                  onClick={() => miCortexRuntime.deleteTaughtDoodle(chip.id)}
                  className="w-4 h-4 rounded-full flex items-center justify-center text-sky-300/70 hover:text-rose-300 hover:bg-rose-500/20 cursor-pointer"
                >
                  <X className="w-3 h-3" />
                </button>
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
