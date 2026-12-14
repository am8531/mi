/**
 * MiBrainObservatory.tsx — Living "Mi's Mind" Brain Activity Observatory HUD
 * ---------------------------------------------------------------------------
 * Warm frosted sketchbook paper observatory with 4 tabs:
 *  - Live:    60 FPS Canvas2D living constellation (ZERO React setState in rAF),
 *             2D Valence x Arousal Mood Field, Surprise Arc Gauge + Current Thought
 *             + Active Working Memory.
 *  - Vision:  Framed 192x192 live POV from miEyeCamera (Understood | Mind's Eye | Raw POV),
 *             Glance Now, 3D Focus Line toggle, Slot 2 latency badge, top-3 concept bars,
 *             and Teach Current View / Teach Easel Sketch + Taught Concept chips.
 *  - Memory:  Last recalled memories (with relevance %), Named Landmark Expectations
 *             (7 landmarks, Familiar / Updating / Surprised, ZERO raw sector coords),
 *             and compact Inner Thought Stream timeline.
 *  - Engines: Side-by-side Slot 1 (Brain LLM) & Slot 2 (Unified Senses) status cards
 *             + expandable Runtime Log.
 */

import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  BookOpen,
  Brain,
  ChevronDown,
  ChevronUp,
  Copy,
  Cpu,
  Crosshair,
  Eye,
  RefreshCw,
  Sparkles,
  Star,
  Trash2,
  X,
} from 'lucide-react';
import {
  FIRST_PERSON_CAPTURE_SIZE,
  miFirstPersonVision,
  useFirstPersonVision,
  type MindInspectorTab,
  type ProjectedWorldBox,
} from '../brain/miFirstPersonVision';
import { useBrainSnapshot } from '../brain/miBrainRuntime';
import { EXPERT_META } from '../brain/miNeuralBrain';
import { useActiveInferenceSnapshot } from '../brain/miActiveInference';
import { useMindStream, type ThoughtTag } from '../brain/miMindStream';
import { miCortexRuntime, useCortexSnapshot } from '../brain/miCortexRuntime';
import { miNativeLlm, useNativeLlmSnapshot } from '../brain/miNativeLlm';
import { miNativeSenses, useNativeSensesSnapshot } from '../brain/miNativeSenses';
import { useDistillationSnapshot } from '../brain/miDistillationStore';
import { miWorkingMemory } from '../brain/miWorkingMemory';
import { onnxSenses } from '../brain/onnxSenses';
import {
  CONSTELLATION_EDGES,
  CONSTELLATION_NODES,
  MOE_PETAL_COLORS,
  buildNamedLandmarkExpectations,
  computeBezierControlPoint,
  computeSurpriseArcGeometry,
  mapValenceArousalToPlot,
  sampleQuadBezier,
  type ObservatoryNodeId,
  type Point2D,
} from '../brain/observatoryMath';
import { useWorldStore } from '../store/worldStore';

type VisionRenderMode = 'understood' | 'minds_eye' | 'raw';

interface TravelingPulse {
  edgeIndex: number;
  t: number;
  speed: number;
  color: string;
  size: number;
}

const OBSERVATORY_TABS: ReadonlyArray<{
  id: MindInspectorTab;
  label: string;
  Icon: typeof Activity;
}> = [
  { id: 'live', label: 'Live', Icon: Activity },
  { id: 'vision', label: 'Vision', Icon: Eye },
  { id: 'memory', label: 'Memory', Icon: BookOpen },
  { id: 'engines', label: 'Engines', Icon: Cpu },
];

const THOUGHT_TAG_STYLE: Record<ThoughtTag, { bg: string; text: string }> = {
  SEE: { bg: 'rgba(59, 110, 140, 0.12)', text: '#2C5873' },
  HEAR: { bg: 'rgba(79, 95, 168, 0.12)', text: '#37478F' },
  MEM: { bg: 'rgba(139, 94, 60, 0.12)', text: '#734B2E' },
  FEEL: { bg: 'rgba(125, 66, 108, 0.12)', text: '#6D355D' },
  DECIDE: { bg: 'rgba(39, 49, 90, 0.10)', text: '#27315A' },
  SURPRISE: { bg: 'rgba(201, 91, 110, 0.14)', text: '#9E374B' },
};

function formatRelativeClock(ts: number): string {
  const diffSec = Math.max(0, Math.round((Date.now() - ts) / 1000));
  if (diffSec < 4) return 'now';
  if (diffSec < 60) return `${diffSec}s`;
  const mins = Math.floor(diffSec / 60);
  if (mins < 60) return `${mins}m`;
  return `${Math.floor(mins / 60)}h`;
}

// ---------------------------------------------------------------------------
// 60 FPS Living Constellation Canvas2D (ZERO React setState inside rAF)
// ---------------------------------------------------------------------------
function LivingConstellationCanvas({
  expertWeights,
  surprisePct,
  pulses,
  frameTimestamp,
  lastObservedAt,
  dominantEmotion,
}: {
  expertWeights: ReadonlyArray<number>;
  surprisePct: number;
  pulses: {
    ears: number;
    eyes: number;
    memory: number;
    surprise: number;
    voice: number;
    world: number;
    drives: number;
  };
  frameTimestamp: number;
  lastObservedAt: number;
  dominantEmotion: string;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const liveRef = useRef({
    expertWeights,
    surprisePct,
    pulses,
    frameTimestamp,
    lastObservedAt,
    dominantEmotion,
  });

  liveRef.current = {
    expertWeights,
    surprisePct,
    pulses,
    frameTimestamp,
    lastObservedAt,
    dominantEmotion,
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    const activePulses: TravelingPulse[] = [];
    const nodeGlow: Record<ObservatoryNodeId, number> = {
      ears: 0.25,
      eyes: 0.25,
      inference: 0.35,
      memory: 0.2,
      moe: 0.3,
      voice: 0.2,
    };

    const lastSeen = {
      ears: liveRef.current.pulses.ears,
      eyes: Math.max(liveRef.current.pulses.eyes, liveRef.current.frameTimestamp),
      memory: liveRef.current.pulses.memory,
      surprise: Math.max(liveRef.current.pulses.surprise, liveRef.current.lastObservedAt),
      voice: liveRef.current.pulses.voice,
    };

    const edgeIndexById = new Map<string, number>();
    CONSTELLATION_EDGES.forEach((e, idx) => edgeIndexById.set(e.id, idx));

    const spawnPulse = (edgeId: string, color: string, speed = 0.72, size = 3.4) => {
      const idx = edgeIndexById.get(edgeId);
      if (idx === undefined) return;
      if (activePulses.length >= 26) activePulses.shift();
      activePulses.push({ edgeIndex: idx, t: 0, speed, color, size });
    };

    // Seed gentle opening wave so the constellation immediately illustrates live pathways
    spawnPulse('eyes-inference', '#3B6E8C', 0.55, 3.0);
    spawnPulse('inference-moe', '#7D426C', 0.52, 2.8);

    let rafId = 0;
    let lastTime = performance.now();
    let ambientTimer = 0;
    let ripplePhase = 0;

    const drawFrame = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;
      const tSec = now * 0.001;

      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const rect = canvas.getBoundingClientRect();
      const width = Math.max(260, Math.round(rect.width || 480));
      const height = Math.max(248, Math.round(rect.height || 248));
      if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
      }

      ctx.save();
      ctx.scale(dpr, dpr);

      // Warm paper background with faint sketchbook grid dots
      ctx.fillStyle = '#FAF8F3';
      ctx.fillRect(0, 0, width, height);

      ctx.fillStyle = 'rgba(39, 49, 90, 0.055)';
      for (let gx = 18; gx < width; gx += 22) {
        for (let gy = 18; gy < height; gy += 22) {
          ctx.beginPath();
          ctx.arc(gx, gy, 0.85, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Detect real event changes and spawn glowing ink-dot pulses
      const cur = liveRef.current;
      if (cur.pulses.ears > lastSeen.ears) {
        lastSeen.ears = cur.pulses.ears;
        nodeGlow.ears = 1;
        nodeGlow.inference = Math.max(nodeGlow.inference, 0.75);
        spawnPulse('ears-inference', '#4F5FA8', 0.85, 3.8);
        spawnPulse('ears-memory', '#8B5E3C', 0.72, 3.1);
      }
      const latestEyeTs = Math.max(cur.pulses.eyes, cur.frameTimestamp);
      if (latestEyeTs > lastSeen.eyes) {
        lastSeen.eyes = latestEyeTs;
        nodeGlow.eyes = 1;
        spawnPulse('eyes-inference', '#3B6E8C', 0.78, 3.5);
        spawnPulse('eyes-memory', '#3B6E8C', 0.65, 2.8);
      }
      if (cur.pulses.memory > lastSeen.memory) {
        lastSeen.memory = cur.pulses.memory;
        nodeGlow.memory = 1;
        spawnPulse('memory-inference', '#8B5E3C', 0.76, 3.5);
        spawnPulse('memory-voice', '#8B5E3C', 0.7, 3.2);
      }
      const latestSurpriseTs = Math.max(cur.pulses.surprise, cur.lastObservedAt);
      if (latestSurpriseTs > lastSeen.surprise) {
        lastSeen.surprise = latestSurpriseTs;
        nodeGlow.inference = 1;
        nodeGlow.moe = Math.max(nodeGlow.moe, 0.8);
        spawnPulse('inference-moe', '#C95B6E', 0.82, 3.6);
        spawnPulse('inference-voice', '#27315A', 0.75, 3.2);
      }
      if (cur.pulses.voice > lastSeen.voice) {
        lastSeen.voice = cur.pulses.voice;
        nodeGlow.voice = 1;
        nodeGlow.moe = Math.max(nodeGlow.moe, 0.7);
        spawnPulse('inference-voice', '#27315A', 0.9, 3.9);
        spawnPulse('moe-voice', '#7D426C', 0.84, 3.5);
      }

      // Subtle living resting pulse every ~2.6s when quiet so observatory feels organically awake
      ambientTimer += dt;
      if (!prefersReducedMotion && ambientTimer > 2.6 && activePulses.length < 3) {
        ambientTimer = 0;
        const cycle = Math.floor(tSec) % 3;
        if (cycle === 0) spawnPulse('eyes-inference', '#3B6E8C', 0.44, 2.4);
        else if (cycle === 1) spawnPulse('inference-moe', '#7D426C', 0.42, 2.4);
        else spawnPulse('memory-inference', '#8B5E3C', 0.42, 2.3);
      }

      // Compute breathing node positions
      const posMap = new Map<ObservatoryNodeId, Point2D>();
      const scale = Math.min(width, height);
      for (let i = 0; i < CONSTELLATION_NODES.length; i++) {
        const n = CONSTELLATION_NODES[i];
        const breath = prefersReducedMotion ? 0 : Math.sin(tSec * 1.45 + i * 1.15) * 2.2;
        posMap.set(n.id, {
          x: n.nx * width,
          y: n.ny * height + breath,
        });
        nodeGlow[n.id] = Math.max(0.14, nodeGlow[n.id] - dt * 0.55);
      }

      // Precompute Bezier control points and draw curved ink filaments
      const edgeGeoms: Array<{ p0: Point2D; cp: Point2D; p1: Point2D }> = [];
      for (let i = 0; i < CONSTELLATION_EDGES.length; i++) {
        const edge = CONSTELLATION_EDGES[i];
        const p0 = posMap.get(edge.from)!;
        const p1 = posMap.get(edge.to)!;
        const cp = computeBezierControlPoint(p0, p1, edge.curveBias, scale);
        edgeGeoms.push({ p0, cp, p1 });

        const energy = Math.max(nodeGlow[edge.from], nodeGlow[edge.to]);
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.quadraticCurveTo(cp.x, cp.y, p1.x, p1.y);
        ctx.strokeStyle = `rgba(39, 49, 90, ${(0.12 + energy * 0.16).toFixed(3)})`;
        ctx.lineWidth = 1.15 + energy * 0.45;
        ctx.stroke();
      }

      // Advance & draw traveling glowing ink-dot pulses along Bezier curves
      for (let i = activePulses.length - 1; i >= 0; i--) {
        const pulse = activePulses[i];
        pulse.t += dt * pulse.speed;
        if (pulse.t >= 1) {
          const edge = CONSTELLATION_EDGES[pulse.edgeIndex];
          if (edge) {
            nodeGlow[edge.to] = Math.min(1, nodeGlow[edge.to] + 0.45);
          }
          activePulses.splice(i, 1);
          continue;
        }
        const geom = edgeGeoms[pulse.edgeIndex];
        if (!geom) continue;
        const pt = sampleQuadBezier(geom.p0, geom.cp, geom.p1, pulse.t);
        const tailPt = sampleQuadBezier(geom.p0, geom.cp, geom.p1, Math.max(0, pulse.t - 0.08));

        // Soft ink comet tail
        const grad = ctx.createLinearGradient(tailPt.x, tailPt.y, pt.x, pt.y);
        grad.addColorStop(0, 'rgba(39, 49, 90, 0)');
        grad.addColorStop(1, pulse.color);
        ctx.beginPath();
        ctx.moveTo(tailPt.x, tailPt.y);
        ctx.lineTo(pt.x, pt.y);
        ctx.strokeStyle = grad;
        ctx.lineWidth = pulse.size * 0.95;
        ctx.lineCap = 'round';
        ctx.stroke();

        // Glowing ink dot
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, pulse.size * 2.1, 0, Math.PI * 2);
        ctx.fillStyle = `${pulse.color}28`;
        ctx.fill();

        ctx.beginPath();
        ctx.arc(pt.x, pt.y, pulse.size, 0, Math.PI * 2);
        ctx.fillStyle = pulse.color;
        ctx.fill();
      }

      // Active Inference Central Surprise Ripple Ring
      const infPos = posMap.get('inference')!;
      const surpriseNorm = Math.max(0, Math.min(1, cur.surprisePct / 100));
      ripplePhase = (ripplePhase + dt * (0.35 + surpriseNorm * 0.95)) % 1;
      for (let r = 0; r < 2; r++) {
        const phase = (ripplePhase + r * 0.5) % 1;
        const ringR = 27 + phase * (16 + surpriseNorm * 24);
        const alpha = (1 - phase) * (0.14 + surpriseNorm * 0.32);
        ctx.beginPath();
        ctx.arc(infPos.x, infPos.y, ringR, 0, Math.PI * 2);
        ctx.strokeStyle =
          surpriseNorm >= 0.42
            ? `rgba(201, 91, 110, ${alpha.toFixed(3)})`
            : `rgba(39, 49, 90, ${alpha.toFixed(3)})`;
        ctx.lineWidth = 1.25;
        ctx.stroke();
      }

      // Orbiting 6 MoE Personality Petals around Mood / MoE node
      const moePos = posMap.get('moe')!;
      const weights = cur.expertWeights;
      const orbitR = 23;
      for (let p = 0; p < 6; p++) {
        const w = Math.max(0.05, Math.min(1, weights[p] ?? 1 / 6));
        const angle = (p / 6) * Math.PI * 2 - Math.PI / 2 + (prefersReducedMotion ? 0 : tSec * 0.22);
        const px = moePos.x + Math.cos(angle) * orbitR;
        const py = moePos.y + Math.sin(angle) * (orbitR * 0.65);
        const petalR = 2.8 + w * 5.6;
        const color = MOE_PETAL_COLORS[p % MOE_PETAL_COLORS.length];

        ctx.beginPath();
        ctx.arc(px, py, petalR + 2.2, 0, Math.PI * 2);
        ctx.fillStyle = `${color}${Math.round((0.14 + w * 0.28) * 255)
          .toString(16)
          .padStart(2, '0')}`;
        ctx.fill();

        ctx.beginPath();
        ctx.arc(px, py, petalR, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
      }

      // Draw the 6 main nodes with crisp ink circles & labels
      for (let i = 0; i < CONSTELLATION_NODES.length; i++) {
        const n = CONSTELLATION_NODES[i];
        const pt = posMap.get(n.id)!;
        const glow = nodeGlow[n.id];
        const radius = n.radius + (prefersReducedMotion ? 0 : Math.sin(tSec * 2 + i) * 0.6);

        // Soft aura
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, radius + 4 + glow * 4.5, 0, Math.PI * 2);
        ctx.fillStyle = `${n.accent}${Math.round((0.06 + glow * 0.14) * 255)
          .toString(16)
          .padStart(2, '0')}`;
        ctx.fill();

        // Warm paper fill
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
        ctx.fillStyle = '#FAF8F3';
        ctx.fill();

        // Crisp ink ring
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
        ctx.strokeStyle = n.accent;
        ctx.lineWidth = n.id === 'inference' ? 2 : 1.5;
        ctx.stroke();

        // Inner core dot
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, n.id === 'inference' ? 4.8 + surpriseNorm * 3.2 : 3.2, 0, Math.PI * 2);
        ctx.fillStyle = n.id === 'inference' && surpriseNorm >= 0.42 ? '#C95B6E' : n.accent;
        ctx.fill();

        // Clean label positioning with guaranteed canvas headroom
        ctx.textAlign = 'center';
        ctx.font = '600 10.5px ui-sans-serif, system-ui, -apple-system, sans-serif';
        ctx.fillStyle = '#242329';
        const labelY =
          n.id === 'memory'
            ? Math.max(22, pt.y - radius - 14)
            : n.id === 'moe'
              ? Math.min(height - 18, pt.y + radius + 16)
              : pt.y + radius + 13;
        ctx.fillText(n.label, pt.x, labelY);

        ctx.font = '500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = 'rgba(39, 49, 90, 0.58)';
        const subY =
          n.id === 'memory'
            ? labelY + 10
            : Math.min(height - 7, labelY + 10);
        const dynamicSub =
          n.id === 'inference'
            ? `${Math.round(cur.surprisePct)}% surprise`
            : n.id === 'moe'
              ? cur.dominantEmotion.replace(/_/g, ' ')
              : n.sublabel;
        ctx.fillText(dynamicSub, pt.x, subY);
      }

      ctx.restore();
      rafId = requestAnimationFrame(drawFrame);
    };

    rafId = requestAnimationFrame(drawFrame);
    return () => cancelAnimationFrame(rafId);
  }, []);

  return (
    <div className="relative rounded-2xl border border-[#27315A]/15 bg-[#FAF8F3] overflow-hidden shadow-inner">
      <canvas
        ref={canvasRef}
        data-testid="observatory-constellation-canvas"
        className="block w-full h-[248px]"
        aria-label="Live neural constellation connecting Ears, Eyes, Active Inference, Memory, Mood MoE, and Voice"
      />
      <div className="absolute top-2.5 left-3 flex items-center gap-1.5 pointer-events-none">
        <span className="inline-block w-1.5 h-1.5 rounded-full bg-[#27315A] observatory-pulse-dot" />
        <span className="text-[10px] font-medium tracking-wide uppercase text-[#27315A]/70">
          Live Pathways
        </span>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Vision Tab — Framed 192x192 POV Canvas
// ---------------------------------------------------------------------------
function VisionPovPreview({
  mode,
  boxes,
  frameRevision,
}: {
  mode: VisionRenderMode;
  boxes: ReadonlyArray<ProjectedWorldBox>;
  frameRevision: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const tmpCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const SIZE = 192;
    ctx.clearRect(0, 0, SIZE, SIZE);

    const rgba = miFirstPersonVision.getLatestFrameRgba();
    if (!rgba) {
      ctx.fillStyle = '#F3EFE6';
      ctx.fillRect(0, 0, SIZE, SIZE);
      ctx.fillStyle = 'rgba(39, 49, 90, 0.55)';
      ctx.font = '500 11px ui-sans-serif, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Warming up Mi’s eyes…', SIZE / 2, SIZE / 2);
      return;
    }

    if (!tmpCanvasRef.current) {
      const c = document.createElement('canvas');
      c.width = FIRST_PERSON_CAPTURE_SIZE;
      c.height = FIRST_PERSON_CAPTURE_SIZE;
      tmpCanvasRef.current = c;
    }
    const tCtx = tmpCanvasRef.current.getContext('2d');
    if (!tCtx) return;

    const imgData = tCtx.createImageData(FIRST_PERSON_CAPTURE_SIZE, FIRST_PERSON_CAPTURE_SIZE);
    imgData.data.set(rgba);
    tCtx.putImageData(imgData, 0, 0);

    if (mode === 'minds_eye') {
      ctx.filter = 'contrast(1.12) saturate(0.65) sepia(0.22)';
    } else {
      ctx.filter = 'none';
    }
    ctx.drawImage(tmpCanvasRef.current, 0, 0, SIZE, SIZE);
    ctx.filter = 'none';

    if (mode === 'raw') return;

    const scale = SIZE / FIRST_PERSON_CAPTURE_SIZE;
    if (mode === 'minds_eye') {
      // Soft indigo vignette highlighting attention focus
      const focusBox = boxes.find((b) => b.isPrimaryFocus) ?? boxes[0];
      if (focusBox) {
        const cx = focusBox.rect.cx * scale;
        const cy = focusBox.rect.cy * scale;
        const grad = ctx.createRadialGradient(cx, cy, 14, cx, cy, 115);
        grad.addColorStop(0, 'rgba(39, 49, 90, 0)');
        grad.addColorStop(1, 'rgba(39, 49, 90, 0.42)');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, SIZE, SIZE);
      }
    }

    // Draw clean minimalist attention frames
    for (const box of boxes.slice(0, 3)) {
      const x = box.rect.x * scale;
      const y = box.rect.y * scale;
      const w = box.rect.w * scale;
      const h = box.rect.h * scale;
      ctx.strokeStyle = box.isPrimaryFocus ? '#27315A' : 'rgba(39, 49, 90, 0.45)';
      ctx.lineWidth = box.isPrimaryFocus ? 1.8 : 1;
      ctx.strokeRect(x, y, w, h);

      if (box.isPrimaryFocus || mode === 'understood') {
        const tag = `${box.label} ${Math.round(box.saliencePct)}%`;
        ctx.textAlign = 'left';
        ctx.font = '600 9.5px ui-sans-serif, system-ui, sans-serif';
        const tw = Math.min(SIZE - 6, ctx.measureText(tag).width + 8);
        const lx = Math.max(3, Math.min(SIZE - tw - 3, x));
        const ly = Math.max(15, Math.min(SIZE - 3, y - 3));
        ctx.fillStyle = 'rgba(250, 248, 243, 0.94)';
        ctx.fillRect(lx, ly - 11, tw, 13);
        ctx.fillStyle = '#27315A';
        ctx.fillText(tag, lx + 4, ly - 1.5, tw - 6);
      }
    }
  }, [mode, boxes, frameRevision]);

  return (
    <canvas
      ref={canvasRef}
      width={192}
      height={192}
      data-testid="observatory-pov-canvas"
      className="w-[192px] h-[192px] rounded-xl border border-[#27315A]/15 bg-[#F3EFE6] shadow-sm shrink-0"
    />
  );
}

// ---------------------------------------------------------------------------
// Main Brain Activity Observatory HUD Component
// ---------------------------------------------------------------------------
export function MiBrainObservatory() {
  const vision = useFirstPersonVision();
  const brain = useBrainSnapshot();
  const activeInf = useActiveInferenceSnapshot();
  const stream = useMindStream();
  const cortex = useCortexSnapshot();
  const nativeLlm = useNativeLlmSnapshot();
  const nativeSenses = useNativeSensesSnapshot();
  const distill = useDistillationSnapshot();
  const memories = useWorldStore((s) => s.memories);
  const easelDataUrl = useWorldStore((s) => s.easelDataUrl);
  const floorDataUrl = useWorldStore((s) => s.floorDataUrl);

  const [visionMode, setVisionMode] = useState<VisionRenderMode>('understood');
  const [teachInput, setTeachInput] = useState('');
  const [teachStatus, setTeachStatus] = useState<string | null>(null);
  const [teachingBusy, setTeachingBusy] = useState(false);
  const [llmDiagResult, setLlmDiagResult] = useState<string | null>(null);
  const [llmDiagBusy, setLlmDiagBusy] = useState(false);
  const [logsExpanded, setLogsExpanded] = useState(false);
  const [copiedLogs, setCopiedLogs] = useState(false);

  const landmarks = useMemo(
    () => buildNamedLandmarkExpectations(activeInf.expectations),
    [activeInf.expectations],
  );

  const surpriseArc = useMemo(
    () => computeSurpriseArcGeometry(activeInf.currentSurprisePct, 34),
    [activeInf.currentSurprisePct],
  );

  const workingMemoryNote = useMemo(() => {
    const raw = miWorkingMemory.formatForHeader();
    return raw && raw.trim().length > 0 ? raw : 'Holding the quiet sketchbook clearing in mind.';
  }, [stream.currentThoughtAt, stream.thoughts.length]);

  const activeTab: MindInspectorTab = vision.activeTab;

  // Trigger an immediate glance whenever user switches to Vision tab
  useEffect(() => {
    if (vision.inspectorOpen && activeTab === 'vision') {
      miFirstPersonVision.requestImmediateGlance('observatory_open');
    }
  }, [vision.inspectorOpen, activeTab]);

  if (!vision.inspectorOpen) return null;

  const handleTeach = async (source: 'view' | 'canvas') => {
    const clean = teachInput.trim();
    if (!clean || teachingBusy) return;
    setTeachingBusy(true);
    setTeachStatus(null);
    try {
      const proto =
        source === 'view'
          ? await miCortexRuntime.teachCurrentViewByLabel(clean)
          : await miCortexRuntime.teachCurrentCanvasByLabel(clean);
      if (proto) {
        setTeachStatus(`Taught Mi "${proto.label}" cleanly.`);
        setTeachInput('');
      } else {
        setTeachStatus('Could not capture a visual frame to teach yet.');
      }
    } catch {
      setTeachStatus('Could not save that concept right now.');
    } finally {
      setTeachingBusy(false);
    }
  };

  const handleTestLlm = async () => {
    if (llmDiagBusy) return;
    setLlmDiagBusy(true);
    setLlmDiagResult(null);
    try {
      const res = await miNativeLlm.runDiagnosticTest();
      setLlmDiagResult(
        res.ok
          ? `OK · ${res.latencyMs}ms${res.reply ? ` · "${res.reply.slice(0, 32)}"` : ''}`
          : res.error || 'Slot 1 LLM not loaded yet.',
      );
    } catch {
      setLlmDiagResult('Slot 1 LLM unavailable in browser preview.');
    } finally {
      setLlmDiagBusy(false);
    }
  };

  const handleCopyLogs = async () => {
    try {
      const text = cortex.onnx.runtimeLogs
        .map((l) => `[${new Date(l.ts).toLocaleTimeString()}] ${l.level.toUpperCase()} ${l.message}`)
        .join('\n');
      await navigator.clipboard.writeText(text || '(No runtime logs yet)');
      setCopiedLogs(true);
      setTimeout(() => setCopiedLogs(false), 1600);
    } catch {
      /* ignore clipboard restrictions */
    }
  };

  const plotW = 196;
  const plotH = 112;
  const moodCurrentPt = mapValenceArousalToPlot(
    brain.affective4D.valence,
    brain.affective4D.arousal,
    plotW,
    plotH,
    14,
  );
  const moodTrailPts = stream.moodTrail.map((p) =>
    mapValenceArousalToPlot(p.valence, p.arousal, plotW, plotH, 14),
  );

  const latencyBadgeText = nativeSenses.isNativePlatform
    ? `Slot 2 · ${Math.round(nativeSenses.eyesLatencyMs || vision.lastClipLatencyMs || 0)}ms`
    : `${vision.lastClipBackend || 'Vision'} · ${Math.round(vision.lastClipLatencyMs || 0)}ms`;

  const slot1Ready = Boolean(nativeLlm.activeModelKey || nativeLlm.activeCustomFilename);
  const slot1Busy = Boolean(nativeLlm.busyModelKey || nativeLlm.busyCustomFilename);

  const kvCacheStatus =
    stream.lastKvCacheHit === true
      ? 'Hit (Warm)'
      : stream.lastKvCacheHit === false
        ? 'Prefill'
        : slot1Ready
          ? 'Ready'
          : 'Standby';

  return (
    <div
      role="dialog"
      aria-label="Mi's Mind Brain Activity Observatory"
      data-testid="mi-brain-observatory"
      className="fixed inset-x-3 top-14 bottom-[114px] sm:inset-auto sm:top-16 sm:right-4 sm:w-[540px] sm:max-h-[calc(100dvh-148px)] z-30 flex flex-col rounded-2xl frosted-paper-surface text-[#242329] overflow-hidden"
    >
      {/* Header */}
      <div className="flex items-center justify-between gap-2 px-4 pt-3.5 pb-2.5 border-b border-[#27315A]/12 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <div className="w-7 h-7 rounded-full bg-[#27315A]/10 flex items-center justify-center shrink-0">
            <Brain className="w-4 h-4 text-[#27315A]" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-semibold tracking-tight text-[#242329] truncate">
                Mi’s Mind
              </h2>
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#27315A]/8 text-[10.5px] font-medium text-[#27315A] capitalize whitespace-nowrap">
                <span className="w-1.5 h-1.5 rounded-full bg-[#27315A] observatory-pulse-dot" />
                {brain.dominantEmotion}
              </span>
            </div>
          </div>
        </div>
        <button
          type="button"
          aria-label="Close Mi's Mind Observatory"
          data-testid="close-observatory-btn"
          onClick={() => miFirstPersonVision.setInspectorOpen(false)}
          className="w-8 h-8 rounded-full flex items-center justify-center text-[#27315A]/70 hover:text-[#27315A] hover:bg-[#27315A]/8 transition-colors cursor-pointer shrink-0"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* 4 Clean Tabs */}
      <div
        role="tablist"
        aria-label="Brain Observatory sections"
        className="grid grid-cols-4 gap-1 px-3.5 py-2 border-b border-[#27315A]/10 bg-[#F5F2EA]/60 shrink-0"
      >
        {OBSERVATORY_TABS.map(({ id, label, Icon }) => {
          const selected = activeTab === id;
          return (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={selected}
              data-testid={`observatory-tab-${id}`}
              onClick={() => miFirstPersonVision.setActiveTab(id)}
              className={`min-h-[34px] px-2.5 rounded-xl flex items-center justify-center gap-1.5 text-xs font-medium whitespace-nowrap transition-all cursor-pointer ${
                selected
                  ? 'bg-[#27315A] text-[#FAF8F3] shadow-sm'
                  : 'text-[#27315A]/75 hover:bg-[#27315A]/8'
              }`}
            >
              <Icon className="w-3.5 h-3.5 shrink-0" />
              <span>{label}</span>
            </button>
          );
        })}
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 overflow-y-auto px-4 py-3.5 space-y-3.5">
        {/* ======================== TAB 1: LIVE ======================== */}
        {activeTab === 'live' && (
          <>
            <LivingConstellationCanvas
              expertWeights={brain.expertWeights}
              surprisePct={activeInf.currentSurprisePct}
              pulses={stream.pulses}
              frameTimestamp={vision.frameTimestamp}
              lastObservedAt={activeInf.lastObservedAt}
              dominantEmotion={brain.dominantEmotion}
            />

            {/* Compact 6 MoE Petal Legend */}
            <div className="grid grid-cols-3 gap-x-2 gap-y-1 px-1">
              {EXPERT_META.map((meta, idx) => {
                const pct = Math.round((brain.expertWeights[idx] ?? 0) * 100);
                return (
                  <div
                    key={meta.id}
                    className="flex items-center justify-between gap-1 text-[10.5px] text-[#242329]/85 tabular-nums"
                  >
                    <span className="flex items-center gap-1.5 min-w-0 truncate">
                      <span
                        className="w-2 h-2 rounded-full shrink-0"
                        style={{ backgroundColor: MOE_PETAL_COLORS[idx] }}
                      />
                      <span className="truncate">{meta.shortName}</span>
                    </span>
                    <span className="text-[#27315A]/60 shrink-0">{pct}%</span>
                  </div>
                );
              })}
            </div>

            {/* Two Side-by-Side Cards: Mood Field + Surprise & Continuity */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {/* Mood Field (2D Valence x Arousal) */}
              <section
                aria-label="Mood Field"
                className="rounded-xl border border-[#27315A]/12 bg-[#FAF8F3]/90 p-3 flex flex-col justify-between gap-2"
              >
                <div className="flex items-center justify-between">
                  <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#27315A]/75">
                    Mood Field
                  </h3>
                  <span className="text-[10.5px] font-sketch-mono text-[#27315A]/65 tabular-nums">
                    V {brain.affective4D.valence >= 0 ? '+' : ''}
                    {brain.affective4D.valence.toFixed(2)} · A {brain.affective4D.arousal.toFixed(2)}
                  </span>
                </div>

                <svg
                  viewBox={`0 0 ${plotW} ${plotH}`}
                  className="w-full h-[112px] rounded-lg bg-[#F5F2EA]/80 border border-[#27315A]/10"
                  role="img"
                  aria-label="2D Valence by Arousal mood dot plot"
                >
                  {/* Crosshair axes */}
                  <line
                    x1={plotW / 2}
                    y1={10}
                    x2={plotW / 2}
                    y2={plotH - 10}
                    stroke="rgba(39,49,90,0.16)"
                    strokeDasharray="2 3"
                  />
                  <line
                    x1={10}
                    y1={plotH / 2}
                    x2={plotW - 10}
                    y2={plotH / 2}
                    stroke="rgba(39,49,90,0.16)"
                    strokeDasharray="2 3"
                  />
                  {/* Quadrant captions */}
                  <text x={12} y={16} fontSize="8" fill="rgba(39,49,90,0.48)">
                    Tense
                  </text>
                  <text x={plotW - 12} y={16} fontSize="8" textAnchor="end" fill="rgba(39,49,90,0.48)">
                    Playful
                  </text>
                  <text x={12} y={plotH - 6} fontSize="8" fill="rgba(39,49,90,0.48)">
                    Wistful
                  </text>
                  <text
                    x={plotW - 12}
                    y={plotH - 6}
                    fontSize="8"
                    textAnchor="end"
                    fill="rgba(39,49,90,0.48)"
                  >
                    Calm
                  </text>

                  {/* Fading ink trail */}
                  {moodTrailPts.length > 1 && (
                    <polyline
                      fill="none"
                      stroke="rgba(39,49,90,0.28)"
                      strokeWidth="1.4"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      points={moodTrailPts.map((pt) => `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`).join(' ')}
                    />
                  )}
                  {moodTrailPts.map((pt, idx) => (
                    <circle
                      key={idx}
                      cx={pt.x}
                      cy={pt.y}
                      r={2.2}
                      fill={`rgba(39, 49, 90, ${((idx + 1) / (moodTrailPts.length + 2) * 0.45).toFixed(2)})`}
                    />
                  ))}

                  {/* Live mood ink dot */}
                  <circle cx={moodCurrentPt.x} cy={moodCurrentPt.y} r={8.5} fill="rgba(39,49,90,0.12)" />
                  <circle
                    cx={moodCurrentPt.x}
                    cy={moodCurrentPt.y}
                    r={4.2}
                    fill="#27315A"
                    stroke="#FAF8F3"
                    strokeWidth="1.4"
                  />
                </svg>

                <div className="flex items-center justify-between text-[11px] text-[#242329]/75">
                  <span className="capitalize">
                    Stance: {brain.attitudeStance.replace(/_/g, ' ')}
                  </span>
                  <span className="capitalize text-[#27315A] font-medium">
                    {brain.dominantEmotion.replace(/_/g, ' ')}
                  </span>
                </div>
              </section>

              {/* Surprise & Continuity */}
              <section
                aria-label="Surprise and Continuity"
                className="rounded-xl border border-[#27315A]/12 bg-[#FAF8F3]/90 p-3 flex flex-col justify-between gap-2"
              >
                <div className="flex items-center justify-between">
                  <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#27315A]/75">
                    Surprise &amp; Continuity
                  </h3>
                  <span
                    className={`text-[10px] px-1.5 py-0.5 rounded-full font-medium capitalize ${
                      surpriseArc.tone === 'surprised'
                        ? 'bg-[#C95B6E]/15 text-[#9E374B]'
                        : surpriseArc.tone === 'curious'
                          ? 'bg-[#B8863B]/15 text-[#7C591E]'
                          : 'bg-[#27315A]/10 text-[#27315A]'
                    }`}
                  >
                    {surpriseArc.tone}
                  </span>
                </div>

                {/* Minimal Semicircular Surprise Arc Gauge */}
                <div className="flex items-center gap-3">
                  <svg viewBox="0 0 88 52" className="w-[88px] h-[52px] shrink-0">
                    <path
                      d="M 10 44 A 34 34 0 0 1 78 44"
                      fill="none"
                      stroke="rgba(39, 49, 90, 0.12)"
                      strokeWidth="6.5"
                      strokeLinecap="round"
                    />
                    <path
                      d="M 10 44 A 34 34 0 0 1 78 44"
                      fill="none"
                      stroke={
                        surpriseArc.tone === 'surprised'
                          ? '#C95B6E'
                          : surpriseArc.tone === 'curious'
                            ? '#B8863B'
                            : '#27315A'
                      }
                      strokeWidth="6.5"
                      strokeLinecap="round"
                      strokeDasharray={surpriseArc.arcLength}
                      strokeDashoffset={surpriseArc.dashOffset}
                    />
                    <text
                      x="44"
                      y="41"
                      textAnchor="middle"
                      fontSize="14"
                      fontWeight="700"
                      fill="#242329"
                      className="tabular-nums"
                    >
                      {surpriseArc.clampedPct}%
                    </text>
                  </svg>
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="text-[10px] uppercase tracking-wider text-[#27315A]/55">
                      Current Thought
                    </div>
                    <p
                      className="text-xs leading-snug text-[#242329] line-clamp-2"
                      title={stream.currentThought}
                    >
                      “{stream.currentThought}”
                    </p>
                  </div>
                </div>

                <div className="pt-1.5 border-t border-[#27315A]/10">
                  <div className="text-[10px] uppercase tracking-wider text-[#27315A]/55 mb-0.5">
                    Working Memory
                  </div>
                  <p className="text-[11px] text-[#242329]/80 truncate" title={workingMemoryNote}>
                    {workingMemoryNote}
                  </p>
                </div>
              </section>
            </div>
          </>
        )}

        {/* ======================== TAB 2: VISION ======================== */}
        {activeTab === 'vision' && (
          <div className="space-y-3.5">
            <div className="rounded-xl border border-[#27315A]/12 bg-[#FAF8F3]/90 p-3.5">
              <div className="flex flex-col sm:flex-row gap-3.5 items-center sm:items-start">
                <VisionPovPreview
                  mode={visionMode}
                  boxes={vision.projectedBoxes}
                  frameRevision={vision.frameRevision}
                />

                <div className="flex-1 w-full min-w-0 space-y-2.5">
                  <div className="flex items-center justify-between gap-2 flex-wrap">
                    <span className="text-[11px] font-semibold uppercase tracking-wider text-[#27315A]/75">
                      Mi’s POV
                    </span>
                    <span
                      data-testid="vision-latency-badge"
                      className="px-2 py-0.5 rounded-full bg-[#27315A]/8 text-[10.5px] font-sketch-mono text-[#27315A] tabular-nums whitespace-nowrap"
                    >
                      {latencyBadgeText}
                    </span>
                  </div>

                  {/* View Mode Switcher */}
                  <div className="grid grid-cols-3 gap-1 p-0.5 rounded-lg bg-[#27315A]/6">
                    {(
                      [
                        ['understood', 'Understood'],
                        ['minds_eye', "Mind's Eye"],
                        ['raw', 'Raw POV'],
                      ] as const
                    ).map(([id, label]) => (
                      <button
                        key={id}
                        type="button"
                        onClick={() => setVisionMode(id)}
                        className={`py-1 px-1.5 rounded-md text-[11px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
                          visionMode === id
                            ? 'bg-[#FAF8F3] text-[#27315A] shadow-xs'
                            : 'text-[#27315A]/65 hover:text-[#27315A]'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>

                  {/* Glance Now & 3D Focus Line */}
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => miFirstPersonVision.requestImmediateGlance('manual_observatory')}
                      className="flex-1 min-h-[34px] px-2.5 rounded-lg border border-[#27315A]/18 bg-[#FAF8F3] hover:bg-[#27315A]/6 text-xs font-medium text-[#27315A] flex items-center justify-center gap-1.5 whitespace-nowrap cursor-pointer"
                    >
                      <RefreshCw
                        className={`w-3.5 h-3.5 shrink-0 ${vision.isGlancing ? 'animate-spin' : ''}`}
                      />
                      <span>Glance Now</span>
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        miFirstPersonVision.setFocusLineEnabled(!vision.focusLineEnabled)
                      }
                      aria-pressed={vision.focusLineEnabled}
                      className={`min-h-[34px] px-2.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition-colors ${
                        vision.focusLineEnabled
                          ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                          : 'border-[#27315A]/18 bg-[#FAF8F3] text-[#27315A] hover:bg-[#27315A]/6'
                      }`}
                    >
                      <Crosshair className="w-3.5 h-3.5 shrink-0" />
                      <span>3D Focus Line</span>
                    </button>
                  </div>

                  {/* Top 3 Visual Concepts */}
                  <div className="space-y-1.5 pt-1">
                    <div className="text-[10px] uppercase tracking-wider text-[#27315A]/55">
                      Top Visual Concepts
                    </div>
                    {vision.clipInterpretations.length > 0 ? (
                      vision.clipInterpretations.slice(0, 3).map((item, idx) => {
                        const pct = Math.max(2, Math.min(100, Math.round(item.score * 100)));
                        return (
                          <div key={`${item.label}-${idx}`} className="space-y-0.5">
                            <div className="flex items-center justify-between text-[11px]">
                              <span className="truncate font-medium text-[#242329] flex items-center gap-1">
                                {item.label}
                                {item.isUserTaught && (
                                  <span className="px-1.5 py-0 rounded bg-[#8B5E3C]/14 text-[#734B2E] text-[9.5px]">
                                    Taught
                                  </span>
                                )}
                              </span>
                              <span className="font-sketch-mono text-[#27315A]/75 tabular-nums">
                                {pct}%
                              </span>
                            </div>
                            <div className="h-1.5 rounded-full bg-[#27315A]/10 overflow-hidden">
                              <div
                                className="h-full rounded-full bg-[#27315A] transition-all duration-300"
                                style={{ width: `${pct}%` }}
                              />
                            </div>
                          </div>
                        );
                      })
                    ) : (
                      <p className="text-[11px] text-[#27315A]/60">
                        Tap Glance Now to sample what Mi sees right now.
                      </p>
                    )}
                  </div>
                </div>
              </div>
            </div>

            {/* Teach Mi (Current View / Easel Sketch) + Taught Chips */}
            <div className="rounded-xl border border-[#27315A]/12 bg-[#FAF8F3]/90 p-3.5 space-y-2.5">
              <div className="flex items-center justify-between">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#27315A]/75 flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-[#27315A]" />
                  <span>Teach Mi a Visual Concept</span>
                </h3>
                <span className="text-[10.5px] text-[#27315A]/55 tabular-nums">
                  {cortex.visionTaughtDoodles.length} taught
                </span>
              </div>

              <div className="flex flex-col sm:flex-row gap-2">
                <input
                  type="text"
                  value={teachInput}
                  onChange={(e) => setTeachInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      void handleTeach('view');
                    }
                  }}
                  placeholder="Name what Mi is seeing (e.g. star cat, teacup)..."
                  data-testid="observatory-teach-input"
                  className="flex-1 min-h-[36px] px-3 rounded-lg border border-[#27315A]/18 bg-white/80 text-xs text-[#242329] placeholder:text-[#27315A]/45 focus:outline-none focus:border-[#27315A]"
                />
                <div className="flex gap-1.5 shrink-0">
                  <button
                    type="button"
                    disabled={!teachInput.trim() || teachingBusy}
                    onClick={() => void handleTeach('view')}
                    className="min-h-[36px] px-3 rounded-lg bg-[#27315A] text-[#FAF8F3] text-xs font-medium whitespace-nowrap disabled:opacity-45 cursor-pointer"
                  >
                    Teach Current View
                  </button>
                  {(easelDataUrl || floorDataUrl) && (
                    <button
                      type="button"
                      disabled={!teachInput.trim() || teachingBusy}
                      onClick={() => void handleTeach('canvas')}
                      className="min-h-[36px] px-2.5 rounded-lg border border-[#27315A]/20 bg-[#FAF8F3] text-[#27315A] text-xs font-medium whitespace-nowrap disabled:opacity-45 cursor-pointer"
                    >
                      Teach Sketch
                    </button>
                  )}
                </div>
              </div>

              {teachStatus && (
                <p className="text-[11px] text-[#27315A] bg-[#27315A]/6 px-2.5 py-1.5 rounded-lg">
                  {teachStatus}
                </p>
              )}

              {cortex.visionTaughtDoodles.length > 0 && (
                <div className="flex flex-wrap gap-1.5 pt-1">
                  {cortex.visionTaughtDoodles.map((chip) => (
                    <span
                      key={chip.id}
                      className="inline-flex items-center gap-1.5 pl-2.5 pr-1.5 py-1 rounded-full border border-[#27315A]/16 bg-white/75 text-[11px] text-[#242329]"
                    >
                      <span>{chip.label}</span>
                      <button
                        type="button"
                        aria-label={`Remove taught concept ${chip.label}`}
                        onClick={() => miCortexRuntime.deleteTaughtDoodle(chip.id)}
                        className="w-4 h-4 rounded-full flex items-center justify-center text-[#27315A]/55 hover:text-[#9E374B] hover:bg-[#9E374B]/10 cursor-pointer"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {/* ======================== TAB 3: MEMORY ======================== */}
        {activeTab === 'memory' && (
          <div className="space-y-3.5">
            {/* Last Recalled Memories */}
            <section className="rounded-xl border border-[#27315A]/12 bg-[#FAF8F3]/90 p-3.5 space-y-2">
              <div className="flex items-center justify-between">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#27315A]/75">
                  Recalled Memories
                </h3>
                <span className="text-[10.5px] text-[#27315A]/55 tabular-nums">
                  {stream.recalledMemories.length > 0
                    ? `${stream.recalledMemories.length} active`
                    : `${memories.length} stored`}
                </span>
              </div>

              {stream.recalledMemories.length > 0 ? (
                <div className="space-y-1.5">
                  {stream.recalledMemories.map((mem) => (
                    <div
                      key={mem.id}
                      className="flex items-start justify-between gap-2 rounded-lg bg-white/70 border border-[#27315A]/10 px-2.5 py-2"
                    >
                      <p className="text-xs text-[#242329] leading-snug">{mem.text}</p>
                      <span className="px-1.5 py-0.5 rounded bg-[#27315A]/8 text-[#27315A] font-sketch-mono text-[10px] tabular-nums shrink-0">
                        {mem.relevancePct}%
                      </span>
                    </div>
                  ))}
                </div>
              ) : memories.length > 0 ? (
                <div className="space-y-1.5">
                  {memories.slice(-4).reverse().map((mem) => (
                    <div
                      key={mem.id}
                      className="flex items-start justify-between gap-2 rounded-lg bg-white/70 border border-[#27315A]/10 px-2.5 py-2"
                    >
                      <p className="text-xs text-[#242329] leading-snug">{mem.text}</p>
                      <span className="px-1.5 py-0.5 rounded bg-[#8B5E3C]/10 text-[#734B2E] text-[10px] shrink-0">
                        Stored
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-[#27315A]/60">
                  Chat or teach Mi something new and recalled memories will surface here.
                </p>
              )}
            </section>

            {/* Named Landmark Expectations (ZERO raw sector coords) */}
            <section className="rounded-xl border border-[#27315A]/12 bg-[#FAF8F3]/90 p-3.5 space-y-2">
              <div className="flex items-center justify-between">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#27315A]/75">
                  Named Landmark Expectations
                </h3>
                <span className="text-[10.5px] text-[#27315A]/55">7 clearing landmarks</span>
              </div>

              <div className="grid grid-cols-2 gap-1.5" data-testid="named-landmarks-list">
                {landmarks.map((lm) => {
                  const statusTone =
                    lm.status === 'surprised'
                      ? 'bg-[#C95B6E]/14 text-[#9E374B]'
                      : lm.status === 'updating'
                        ? 'bg-[#B8863B]/14 text-[#7C591E]'
                        : 'bg-[#27315A]/8 text-[#27315A]';
                  const statusLabel =
                    lm.status === 'surprised'
                      ? 'Surprised'
                      : lm.status === 'updating'
                        ? 'Updating'
                        : 'Familiar';
                  return (
                    <div
                      key={lm.key}
                      className="flex items-center justify-between gap-2 rounded-lg bg-white/70 border border-[#27315A]/10 px-2.5 py-1.5"
                    >
                      <span className="text-xs font-medium text-[#242329] truncate">
                        {lm.displayName}
                      </span>
                      <span
                        className={`px-1.5 py-0.5 rounded-full text-[10px] font-medium whitespace-nowrap ${statusTone}`}
                      >
                        {statusLabel}
                      </span>
                    </div>
                  );
                })}
              </div>
            </section>

            {/* Compact Inner Thought Stream */}
            <section className="rounded-xl border border-[#27315A]/12 bg-[#FAF8F3]/90 p-3.5 space-y-2">
              <div className="flex items-center justify-between">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#27315A]/75">
                  Inner Thought Stream
                </h3>
                <span className="text-[10.5px] text-[#27315A]/55 tabular-nums">
                  {stream.thoughts.length} notes
                </span>
              </div>

              <div className="space-y-1.5 max-h-[170px] overflow-y-auto pr-1">
                {stream.thoughts
                  .slice(-14)
                  .reverse()
                  .map((entry) => {
                    const style = THOUGHT_TAG_STYLE[entry.tag] ?? THOUGHT_TAG_STYLE.DECIDE;
                    return (
                      <div
                        key={entry.id}
                        className="flex items-start gap-2 text-xs leading-snug py-1 border-b border-[#27315A]/6 last:border-b-0"
                      >
                        <span
                          className="px-1.5 py-0.5 rounded text-[9.5px] font-sketch-mono font-semibold shrink-0 mt-0.5"
                          style={{ backgroundColor: style.bg, color: style.text }}
                        >
                          {entry.tag}
                        </span>
                        <span className="flex-1 text-[#242329]/90">{entry.text}</span>
                        <span className="text-[10px] font-sketch-mono text-[#27315A]/45 tabular-nums shrink-0">
                          {formatRelativeClock(entry.ts)}
                        </span>
                      </div>
                    );
                  })}
              </div>
            </section>
          </div>
        )}

        {/* ======================== TAB 4: ENGINES ======================== */}
        {activeTab === 'engines' && (
          <div className="space-y-3.5">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {/* Slot 1: Brain LLM */}
              <section className="rounded-xl border border-[#27315A]/12 bg-[#FAF8F3]/90 p-3.5 flex flex-col justify-between gap-2.5">
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#27315A]/75">
                      Slot 1 · Brain LLM
                    </h3>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-medium whitespace-nowrap ${
                        slot1Ready
                          ? 'bg-emerald-700/12 text-emerald-800'
                          : 'bg-[#27315A]/8 text-[#27315A]/70'
                      }`}
                    >
                      {slot1Ready
                        ? 'Ready'
                        : slot1Busy
                          ? 'Loading'
                          : nativeLlm.isNativePlatform
                            ? 'Standby'
                            : 'Web Preview'}
                    </span>
                  </div>

                  <p
                    className="text-xs font-medium text-[#242329] truncate"
                    title={nativeLlm.activeModelLabel ?? undefined}
                  >
                    {nativeLlm.activeModelLabel || 'Built-in Neural Companion'}
                  </p>

                  <div className="grid grid-cols-2 gap-2 pt-1 text-[11px]">
                    <div className="rounded-lg bg-white/75 border border-[#27315A]/10 px-2 py-1.5">
                      <div className="text-[9.5px] uppercase text-[#27315A]/55">Speed</div>
                      <div className="font-sketch-mono font-semibold text-[#242329] tabular-nums">
                        {nativeLlm.lastTokensPerSec !== null && nativeLlm.lastTokensPerSec > 0
                          ? `${nativeLlm.lastTokensPerSec.toFixed(1)} tok/s`
                          : '—'}
                      </div>
                    </div>
                    <div className="rounded-lg bg-white/75 border border-[#27315A]/10 px-2 py-1.5">
                      <div className="text-[9.5px] uppercase text-[#27315A]/55">KV Cache</div>
                      <div className="font-sketch-mono font-semibold text-[#242329]">
                        {kvCacheStatus}
                      </div>
                    </div>
                  </div>
                </div>

                <div className="space-y-1.5">
                  <button
                    type="button"
                    disabled={llmDiagBusy}
                    onClick={() => void handleTestLlm()}
                    data-testid="observatory-test-llm-btn"
                    className="w-full min-h-[34px] px-3 rounded-lg bg-[#27315A] text-[#FAF8F3] text-xs font-medium whitespace-nowrap disabled:opacity-50 cursor-pointer"
                  >
                    {llmDiagBusy ? 'Testing Slot 1…' : 'Test LLM'}
                  </button>
                  {llmDiagResult && (
                    <p className="text-[10.5px] font-sketch-mono text-[#27315A]/80 leading-snug">
                      {llmDiagResult}
                    </p>
                  )}
                </div>
              </section>

              {/* Slot 2: Unified Senses */}
              <section className="rounded-xl border border-[#27315A]/12 bg-[#FAF8F3]/90 p-3.5 flex flex-col justify-between gap-2.5">
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#27315A]/75">
                      Slot 2 · Unified Senses
                    </h3>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-medium whitespace-nowrap ${
                        nativeSenses.status === 'ready'
                          ? 'bg-emerald-700/12 text-emerald-800'
                          : 'bg-[#27315A]/8 text-[#27315A]/70'
                      }`}
                    >
                      {nativeSenses.status === 'ready'
                        ? 'Active'
                        : nativeSenses.isNativePlatform
                          ? nativeSenses.status
                          : 'Browser Eyes'}
                    </span>
                  </div>

                  <div className="flex items-center justify-between rounded-lg bg-white/75 border border-[#27315A]/10 px-2.5 py-1.5">
                    <span className="text-xs font-medium text-[#242329]">Live Eyes</span>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={nativeSenses.liveEyesEnabled}
                      onClick={() =>
                        miNativeSenses.setLiveEyesEnabled(!nativeSenses.liveEyesEnabled)
                      }
                      className={`px-2.5 py-0.5 rounded-full text-[10.5px] font-medium whitespace-nowrap cursor-pointer transition-colors ${
                        nativeSenses.liveEyesEnabled
                          ? 'bg-[#27315A] text-[#FAF8F3]'
                          : 'bg-[#27315A]/12 text-[#27315A]'
                      }`}
                    >
                      {nativeSenses.liveEyesEnabled ? 'On' : 'Off'}
                    </button>
                  </div>

                  <div className="grid grid-cols-2 gap-2 text-[11px]">
                    <div className="rounded-lg bg-white/75 border border-[#27315A]/10 px-2 py-1.5">
                      <div className="text-[9.5px] uppercase text-[#27315A]/55">Ears / Eyes</div>
                      <div className="font-sketch-mono font-semibold text-[#242329] tabular-nums">
                        {Math.round(nativeSenses.earsLatencyMs || cortex.onnx.ears.lastLatencyMs || 0)} /{' '}
                        {Math.round(nativeSenses.eyesLatencyMs || vision.lastClipLatencyMs || 0)}ms
                      </div>
                    </div>
                    <div className="rounded-lg bg-white/75 border border-[#27315A]/10 px-2 py-1.5">
                      <div className="text-[9.5px] uppercase text-[#27315A]/55 flex items-center gap-1">
                        <Star className="w-2.5 h-2.5 text-[#B8863B] fill-[#B8863B]" />
                        <span>Distill</span>
                      </div>
                      <div className="font-sketch-mono font-semibold text-[#242329] tabular-nums">
                        {distill.starredCount} ★ / {distill.savedCount}
                      </div>
                    </div>
                  </div>
                </div>

                <p className="text-[10.5px] text-[#27315A]/60 leading-snug">
                  Unified multimodal embeddings power Live POV glances &amp; taught sketches.
                </p>
              </section>
            </div>

            {/* Expandable Runtime Log */}
            <section className="rounded-xl border border-[#27315A]/12 bg-[#FAF8F3]/90 overflow-hidden">
              <button
                type="button"
                aria-expanded={logsExpanded}
                onClick={() => setLogsExpanded((prev) => !prev)}
                data-testid="observatory-runtime-log-toggle"
                className="w-full px-3.5 py-2.5 flex items-center justify-between text-xs font-medium text-[#27315A] hover:bg-[#27315A]/5 cursor-pointer"
              >
                <span>
                  Runtime Log{' '}
                  <span className="text-[#27315A]/55 font-sketch-mono tabular-nums">
                    ({cortex.onnx.runtimeLogs.length})
                  </span>
                </span>
                {logsExpanded ? (
                  <ChevronUp className="w-4 h-4 shrink-0" />
                ) : (
                  <ChevronDown className="w-4 h-4 shrink-0" />
                )}
              </button>

              {logsExpanded && (
                <div className="px-3.5 pb-3 space-y-2 border-t border-[#27315A]/10 pt-2">
                  <div className="flex items-center justify-end gap-1.5">
                    <button
                      type="button"
                      onClick={() => void handleCopyLogs()}
                      className="px-2 py-1 rounded-md border border-[#27315A]/15 text-[10.5px] font-medium text-[#27315A] hover:bg-[#27315A]/6 flex items-center gap-1 cursor-pointer"
                    >
                      <Copy className="w-3 h-3" />
                      <span>{copiedLogs ? 'Copied' : 'Copy'}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onnxSenses.clearRuntimeLogs()}
                      className="px-2 py-1 rounded-md border border-[#27315A]/15 text-[10.5px] font-medium text-[#27315A] hover:bg-[#27315A]/6 flex items-center gap-1 cursor-pointer"
                    >
                      <Trash2 className="w-3 h-3" />
                      <span>Clear</span>
                    </button>
                  </div>
                  <div className="max-h-[150px] overflow-y-auto rounded-lg bg-[#F3EFE6] border border-[#27315A]/10 p-2 font-sketch-mono text-[10.5px] space-y-1 text-[#242329]/85">
                    {cortex.onnx.runtimeLogs.length > 0 ? (
                      cortex.onnx.runtimeLogs
                        .slice(-24)
                        .reverse()
                        .map((log, idx) => (
                          <div key={`${log.ts}-${idx}`} className="break-words leading-snug">
                            <span className="text-[#27315A]/45">
                              [{new Date(log.ts).toLocaleTimeString([], { hour12: false })}]
                            </span>{' '}
                            {log.message}
                          </div>
                        ))
                    ) : (
                      <div className="text-[#27315A]/55">No engine events recorded yet.</div>
                    )}
                  </div>
                </div>
              )}
            </section>
          </div>
        )}
      </div>
    </div>
  );
}
