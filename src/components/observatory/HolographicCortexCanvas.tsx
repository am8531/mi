/**
 * HolographicCortexCanvas.tsx
 * ---------------------------------------------------------------------------
 * Single 60 FPS HTML5 Canvas2D neural telemetry stage with ZERO React setState
 * inside requestAnimationFrame and pre-allocated buffers:
 *  - Polar radar grid on deep-space obsidian (#060913)
 *  - Interactive pseudo-3D rotating wireframe icosahedron ("Active Inference Core")
 *  - 5 orbiting 3D cortical nodes depth-sorted with perspective z-scale & glow
 *  - Touch/pointer-drag 3D orbit rotation with smooth angular inertia
 *  - Curved cubic-Bezier plasma filaments with comet-tailed packet beams
 *  - Expanding amber/crimson prediction-error shockwave rings proportional to Surprise
 *  - Live 768-dim EmbeddingGemma 2 / onnxSenses spectral oscilloscope waveform
 *  - Embedded "Mind's Eye" Retinal PIP Scanner card (tap to expand MIND'S EYE tab)
 */

import { useEffect, useRef } from 'react';
import { Maximize2 } from 'lucide-react';
import {
  FIRST_PERSON_CAPTURE_SIZE,
  miFirstPersonVision,
  type ClipInterpretationItem,
  type PrimaryAttentionFocus,
  type ProjectedWorldBox,
} from '../../brain/miFirstPersonVision';
import { EMBEDDING_SPECTRUM_BINS, miMindStream } from '../../brain/miMindStream';
import { miBuiltInCortex } from '../../brain/miBuiltInCortex';
import { miNativeSenses } from '../../brain/miNativeSenses';
import {
  CORTICAL_NODES_3D,
  CORTICAL_SYNAPSE_EDGES,
  MOE_REACTOR_COLORS,
  computeCubicSynapseControls,
  createIcosahedronGeometry,
  projectPoint3D,
  sampleCubicBezier,
  type ObservatoryNodeId,
  type Point2D,
  type ProjectedPoint3D,
} from '../../brain/observatoryMath';

interface PlasmaPacket {
  active: boolean;
  edgeIndex: number;
  t: number;
  speed: number;
  color: string;
  size: number;
}

interface ShockwaveRing {
  active: boolean;
  progress: number;
  speed: number;
  intensity: number;
  color: string;
}

interface ProjectedCorticalNode {
  index: number;
  id: ObservatoryNodeId;
  sx: number;
  sy: number;
  depth: number;
  scale: number;
}

export interface HolographicCortexCanvasProps {
  expertWeights: ReadonlyArray<number>;
  surprisePct: number;
  pulses: {
    ears: number;
    eyes: number;
    world: number;
    drives: number;
    memory: number;
    surprise: number;
    voice: number;
  };
  frameRevision: number;
  frameTimestamp: number;
  lastObservedAt: number | null;
  dominantEmotion: string;
  projectedBoxes: ReadonlyArray<ProjectedWorldBox>;
  primaryFocus: PrimaryAttentionFocus | null;
  topClip: ClipInterpretationItem | null;
  slot2LatencyMs: number;
  embeddingDim: number;
  embeddingSource: 'ears' | 'eyes' | 'cortex' | 'idle';
  onExpandVision: () => void;
}

const ICOSAHEDRON = createIcosahedronGeometry();
const MAX_PACKETS = 28;
const MAX_SHOCKWAVES = 4;

// Pre-allocated offscreen canvas for crisp PIP frame transfer
function renderPipCanvas(
  canvas: HTMLCanvasElement,
  offscreen: HTMLCanvasElement,
  boxes: ReadonlyArray<ProjectedWorldBox>,
): boolean {
  const ctx = canvas.getContext('2d');
  if (!ctx) return false;
  const SIZE = canvas.width;
  const rgba = miFirstPersonVision.getLatestFrameRgba();

  ctx.clearRect(0, 0, SIZE, SIZE);
  ctx.fillStyle = '#07111F';
  ctx.fillRect(0, 0, SIZE, SIZE);

  if (!rgba) {
    // Tactical waiting reticle grid
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.16)';
    ctx.lineWidth = 1;
    for (let g = 16; g < SIZE; g += 16) {
      ctx.beginPath();
      ctx.moveTo(g, 0);
      ctx.lineTo(g, SIZE);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, g);
      ctx.lineTo(SIZE, g);
      ctx.stroke();
    }
    ctx.fillStyle = 'rgba(148, 163, 184, 0.72)';
    ctx.font = '600 8.5px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('SYNCING POV', SIZE * 0.5, SIZE * 0.5 + 3);
    return false;
  }

  const offCtx = offscreen.getContext('2d');
  if (offCtx) {
    const img = offCtx.createImageData(FIRST_PERSON_CAPTURE_SIZE, FIRST_PERSON_CAPTURE_SIZE);
    img.data.set(rgba);
    offCtx.putImageData(img, 0, 0);
    ctx.drawImage(offscreen, 0, 0, SIZE, SIZE);
  }

  // Subtle cyan optical tint & vignette
  const vig = ctx.createRadialGradient(
    SIZE * 0.5,
    SIZE * 0.5,
    SIZE * 0.25,
    SIZE * 0.5,
    SIZE * 0.5,
    SIZE * 0.7,
  );
  vig.addColorStop(0, 'rgba(6, 9, 19, 0)');
  vig.addColorStop(1, 'rgba(6, 9, 19, 0.44)');
  ctx.fillStyle = vig;
  ctx.fillRect(0, 0, SIZE, SIZE);

  // Highlight primary projected bounding box cleanly
  const scale = SIZE / FIRST_PERSON_CAPTURE_SIZE;
  for (let i = 0; i < boxes.length; i++) {
    const box = boxes[i];
    if (!box.isPrimaryFocus) continue;
    const x = box.rect.x * scale;
    const y = box.rect.y * scale;
    const w = box.rect.w * scale;
    const h = box.rect.h * scale;
    const tick = Math.min(8, w * 0.35, h * 0.35);

    ctx.strokeStyle = '#38BDF8';
    ctx.lineWidth = 1.4;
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
    break;
  }
  return true;
}

export function HolographicCortexCanvas({
  expertWeights,
  surprisePct,
  pulses,
  frameRevision,
  frameTimestamp,
  lastObservedAt,
  dominantEmotion,
  projectedBoxes,
  primaryFocus,
  topClip,
  slot2LatencyMs,
  embeddingDim,
  embeddingSource,
  onExpandVision,
}: HolographicCortexCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const pipCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const pipOffscreenRef = useRef<HTMLCanvasElement | null>(null);

  // Latest reactive telemetry mirrored into a ref so rAF reads fresh state with ZERO setState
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

  // Interactive 3D orbit rotation ref (pointer/touch drag with smooth inertia)
  const orbitRef = useRef({
    yaw: 0.32,
    pitch: -0.22,
    velYaw: 0,
    velPitch: 0,
    dragging: false,
    pointerId: -1,
    lastX: 0,
    lastY: 0,
  });

  // Update embedded Mind's Eye PIP canvas whenever a new POV frame arrives
  useEffect(() => {
    const pipCanvas = pipCanvasRef.current;
    if (!pipCanvas) return;
    if (!pipOffscreenRef.current) {
      const off = document.createElement('canvas');
      off.width = FIRST_PERSON_CAPTURE_SIZE;
      off.height = FIRST_PERSON_CAPTURE_SIZE;
      pipOffscreenRef.current = off;
    }
    renderPipCanvas(pipCanvas, pipOffscreenRef.current, projectedBoxes);
  }, [frameRevision, projectedBoxes]);

  // Single 60 FPS Canvas2D render loop using strictly pre-allocated buffers
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    // Pre-allocated object pools & scratch buffers (ZERO per-frame heap allocations)
    const packetPool: PlasmaPacket[] = Array.from({ length: MAX_PACKETS }, () => ({
      active: false,
      edgeIndex: 0,
      t: 0,
      speed: 0.8,
      color: '#38BDF8',
      size: 3,
    }));
    const shockwavePool: ShockwaveRing[] = Array.from({ length: MAX_SHOCKWAVES }, () => ({
      active: false,
      progress: 0,
      speed: 0.65,
      intensity: 0.5,
      color: '#F59E0B',
    }));

    const icoProjected: ProjectedPoint3D[] = Array.from(
      { length: ICOSAHEDRON.vertices.length },
      () => ({ sx: 0, sy: 0, depth: 0, scale: 1 }),
    );
    const nodeProjected: ProjectedCorticalNode[] = CORTICAL_NODES_3D.map((n, index) => ({
      index,
      id: n.id,
      sx: 0,
      sy: 0,
      depth: 0,
      scale: 1,
    }));
    const sortedNodeOrder: number[] = CORTICAL_NODES_3D.map((_, idx) => idx);
    const nodePosById: Record<ObservatoryNodeId, Point2D> = {
      ears: { x: 0, y: 0 },
      eyes: { x: 0, y: 0 },
      inference: { x: 0, y: 0 },
      memory: { x: 0, y: 0 },
      moe: { x: 0, y: 0 },
      voice: { x: 0, y: 0 },
    };
    const nodeGlow: Record<ObservatoryNodeId, number> = {
      ears: 0.25,
      eyes: 0.35,
      inference: 0.45,
      memory: 0.2,
      moe: 0.3,
      voice: 0.25,
    };

    const scratchProj: ProjectedPoint3D = { sx: 0, sy: 0, depth: 0, scale: 1 };
    const scratchCp1: Point2D = { x: 0, y: 0 };
    const scratchCp2: Point2D = { x: 0, y: 0 };
    const scratchPt: Point2D = { x: 0, y: 0 };
    const scratchTail: Point2D = { x: 0, y: 0 };
    const smoothedSpectrum = new Float32Array(EMBEDDING_SPECTRUM_BINS);

    const lastSeen = {
      ears: liveRef.current.pulses.ears,
      eyes: liveRef.current.pulses.eyes,
      memory: liveRef.current.pulses.memory,
      surprise: liveRef.current.pulses.surprise,
      voice: liveRef.current.pulses.voice,
      frame: liveRef.current.frameTimestamp,
      observed: liveRef.current.lastObservedAt ?? 0,
    };

    const spawnPacket = (edgeIndex: number, color: string, speed = 0.85, size = 3.2) => {
      for (let i = 0; i < MAX_PACKETS; i++) {
        const p = packetPool[i];
        if (!p.active) {
          p.active = true;
          p.edgeIndex = edgeIndex;
          p.t = 0;
          p.speed = speed;
          p.color = color;
          p.size = size;
          return;
        }
      }
      // Overwrite oldest slot if saturated
      const p = packetPool[0];
      p.active = true;
      p.edgeIndex = edgeIndex;
      p.t = 0;
      p.speed = speed;
      p.color = color;
      p.size = size;
    };

    const spawnShockwave = (surpriseVal: number) => {
      const intensity = Math.max(0.28, Math.min(1, surpriseVal / 100));
      const color = surpriseVal >= 42 ? '#FB7185' : '#F59E0B';
      for (let i = 0; i < MAX_SHOCKWAVES; i++) {
        const s = shockwavePool[i];
        if (!s.active) {
          s.active = true;
          s.progress = 0;
          s.speed = 0.55 + intensity * 0.35;
          s.intensity = intensity;
          s.color = color;
          return;
        }
      }
    };

    // Seed initial gentle packets so the neural lattice feels alive immediately
    spawnPacket(0, '#38BDF8', 0.62, 3.0);
    spawnPacket(1, '#22D3EE', 0.58, 3.0);
    spawnPacket(3, '#F472B6', 0.65, 2.8);
    spawnPacket(4, '#818CF8', 0.72, 3.2);

    let rafId = 0;
    let lastTime = performance.now();
    let ambientTimer = 0;
    let width = 460;
    let height = 270;

    const syncCanvasSize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const nextW = Math.max(280, Math.round(rect.width));
      const nextH = Math.max(220, Math.round(rect.height));
      if (canvas.width !== Math.round(nextW * dpr) || canvas.height !== Math.round(nextH * dpr)) {
        canvas.width = Math.round(nextW * dpr);
        canvas.height = Math.round(nextH * dpr);
      }
      width = nextW;
      height = nextH;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    syncCanvasSize();
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(syncCanvasSize) : null;
    ro?.observe(canvas);

    const drawFrame = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;
      const tSec = now * 0.001;
      const snap = liveRef.current;
      const orb = orbitRef.current;

      // 1. Detect real brain events and launch plasma packets + shockwaves
      if (snap.pulses.ears > lastSeen.ears) {
        lastSeen.ears = snap.pulses.ears;
        nodeGlow.ears = 1;
        nodeGlow.inference = Math.max(nodeGlow.inference, 0.75);
        spawnPacket(0, '#38BDF8', 0.92, 3.5);
        spawnPacket(5, '#A78BFA', 0.76, 2.8);
      }
      if (snap.pulses.eyes > lastSeen.eyes || snap.frameTimestamp > lastSeen.frame) {
        lastSeen.eyes = snap.pulses.eyes;
        lastSeen.frame = snap.frameTimestamp;
        nodeGlow.eyes = 1;
        nodeGlow.inference = Math.max(nodeGlow.inference, 0.75);
        spawnPacket(1, '#22D3EE', 0.88, 3.4);
        spawnPacket(6, '#38BDF8', 0.72, 2.6);
      }
      if (snap.pulses.memory > lastSeen.memory) {
        lastSeen.memory = snap.pulses.memory;
        nodeGlow.memory = 1;
        spawnPacket(2, '#A78BFA', 0.84, 3.3);
        spawnPacket(8, '#818CF8', 0.75, 2.9);
      }
      if (
        snap.pulses.surprise > lastSeen.surprise ||
        (snap.lastObservedAt ?? 0) > lastSeen.observed
      ) {
        const isSurpriseSpike = snap.pulses.surprise > lastSeen.surprise;
        lastSeen.surprise = snap.pulses.surprise;
        lastSeen.observed = snap.lastObservedAt ?? lastSeen.observed;
        nodeGlow.inference = 1;
        nodeGlow.moe = Math.max(nodeGlow.moe, 0.8);
        spawnPacket(3, '#F472B6', 0.88, 3.2);
        if (isSurpriseSpike || snap.surprisePct >= 22) {
          spawnShockwave(Math.max(snap.surprisePct, isSurpriseSpike ? 48 : 26));
        }
      }
      if (snap.pulses.voice > lastSeen.voice) {
        lastSeen.voice = snap.pulses.voice;
        nodeGlow.voice = 1;
        nodeGlow.moe = Math.max(nodeGlow.moe, 0.82);
        spawnPacket(4, '#818CF8', 1.0, 3.8);
        spawnPacket(7, '#F472B6', 0.84, 3.0);
      }

      // Gentle ambient neural pulse every ~2.2s
      ambientTimer += dt;
      if (ambientTimer > 2.2) {
        ambientTimer = 0;
        const edgeIdx = Math.floor((tSec * 1.7) % CORTICAL_SYNAPSE_EDGES.length);
        const colors = ['#38BDF8', '#22D3EE', '#A78BFA', '#F472B6', '#818CF8'];
        spawnPacket(edgeIdx, colors[edgeIdx % colors.length], 0.56, 2.5);
        if (snap.surprisePct >= 18) {
          spawnShockwave(snap.surprisePct);
        }
      }

      // Decay node glows smoothly
      const decay = Math.exp(-dt * 2.1);
      nodeGlow.ears = Math.max(0.18, nodeGlow.ears * decay);
      nodeGlow.eyes = Math.max(0.22, nodeGlow.eyes * decay);
      nodeGlow.inference = Math.max(0.32, nodeGlow.inference * decay);
      nodeGlow.memory = Math.max(0.18, nodeGlow.memory * decay);
      nodeGlow.moe = Math.max(0.24, nodeGlow.moe * decay);
      nodeGlow.voice = Math.max(0.2, nodeGlow.voice * decay);

      // Update 3D orbit rotation with smooth inertia
      if (!orb.dragging) {
        if (!prefersReducedMotion) {
          orb.yaw += dt * 0.22 + orb.velYaw * dt;
          orb.pitch += orb.velPitch * dt;
        }
        const damp = Math.exp(-dt * 4.2);
        orb.velYaw *= damp;
        orb.velPitch *= damp;
        orb.pitch = Math.max(-0.95, Math.min(0.95, orb.pitch));
      }

      // Stage geometry: shift core slightly left-of-center to balance the upper-right PIP scanner
      const waveHeight = 46;
      const stageH = height - waveHeight;
      const cx = width < 400 ? width * 0.42 : width * 0.41;
      const cy = stageH * 0.51;
      const unitScale = Math.min(width * 0.175, stageH * 0.305);
      const coreScale = unitScale * 0.64;
      const focal = 4.6;

      // 2. Background: Deep-space obsidian + subtle polar radar grid
      ctx.fillStyle = '#060913';
      ctx.fillRect(0, 0, width, height);

      const bgGlow = ctx.createRadialGradient(cx, cy, 8, cx, cy, Math.max(width, height) * 0.62);
      bgGlow.addColorStop(0, 'rgba(56, 189, 248, 0.11)');
      bgGlow.addColorStop(0.45, 'rgba(129, 140, 248, 0.045)');
      bgGlow.addColorStop(1, 'rgba(6, 9, 19, 0)');
      ctx.fillStyle = bgGlow;
      ctx.fillRect(0, 0, width, stageH);

      // Polar radar rings
      ctx.save();
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.09)';
      ctx.lineWidth = 1;
      for (let r = 1; r <= 3; r++) {
        ctx.beginPath();
        ctx.arc(cx, cy, unitScale * (0.58 * r), 0, Math.PI * 2);
        ctx.stroke();
      }
      // Subtle polar crosshair axes
      ctx.strokeStyle = 'rgba(129, 140, 248, 0.07)';
      ctx.setLineDash([2, 4]);
      ctx.beginPath();
      ctx.moveTo(12, cy);
      ctx.lineTo(width - 12, cy);
      ctx.moveTo(cx, 12);
      ctx.lineTo(cx, stageH - 8);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();

      // 3. Project 5 orbiting cortical nodes in 3D space
      nodePosById.inference.x = cx;
      nodePosById.inference.y = cy;

      for (let i = 0; i < CORTICAL_NODES_3D.length; i++) {
        const spec = CORTICAL_NODES_3D[i];
        const bob = prefersReducedMotion ? 0 : Math.sin(tSec * 1.15 + spec.orbitPhase) * spec.orbitBob;
        projectPoint3D(
          spec.x,
          spec.y + bob,
          spec.z,
          orb.yaw * 0.65,
          orb.pitch * 0.65,
          cx,
          cy,
          focal,
          unitScale,
          scratchProj,
        );
        const slot = nodeProjected[i];
        slot.sx = scratchProj.sx;
        slot.sy = scratchProj.sy;
        slot.depth = scratchProj.depth;
        slot.scale = scratchProj.scale;
        nodePosById[spec.id].x = scratchProj.sx;
        nodePosById[spec.id].y = scratchProj.sy;
      }

      // Insertion sort 5 node indices by depth (back-to-front, zero allocations)
      for (let i = 1; i < sortedNodeOrder.length; i++) {
        const key = sortedNodeOrder[i];
        const keyDepth = nodeProjected[key].depth;
        let j = i - 1;
        while (j >= 0 && nodeProjected[sortedNodeOrder[j]].depth > keyDepth) {
          sortedNodeOrder[j + 1] = sortedNodeOrder[j];
          j--;
        }
        sortedNodeOrder[j + 1] = key;
      }

      // 4. Draw curved cubic-Bezier plasma filaments
      const curveScale = Math.min(width, stageH) * 0.52;
      for (let eIdx = 0; eIdx < CORTICAL_SYNAPSE_EDGES.length; eIdx++) {
        const edge = CORTICAL_SYNAPSE_EDGES[eIdx];
        const p0 = nodePosById[edge.from];
        const p3 = nodePosById[edge.to];
        computeCubicSynapseControls(p0, p3, edge.curveBias, curveScale, scratchCp1, scratchCp2);

        const energy = Math.max(nodeGlow[edge.from], nodeGlow[edge.to]);
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.bezierCurveTo(scratchCp1.x, scratchCp1.y, scratchCp2.x, scratchCp2.y, p3.x, p3.y);
        ctx.strokeStyle = `rgba(56, 189, 248, ${(0.12 + energy * 0.24).toFixed(3)})`;
        ctx.lineWidth = 1.05 + energy * 0.8;
        ctx.stroke();
      }

      // 5. Update & draw expanding amber/crimson prediction-error shockwave rings
      for (let i = 0; i < MAX_SHOCKWAVES; i++) {
        const sw = shockwavePool[i];
        if (!sw.active) continue;
        sw.progress += dt * sw.speed;
        if (sw.progress >= 1) {
          sw.active = false;
          continue;
        }
        const radius = coreScale * (0.8 + sw.progress * 2.15);
        const alpha = (1 - sw.progress) * (0.35 + sw.intensity * 0.55);
        ctx.save();
        ctx.beginPath();
        ctx.arc(cx, cy, radius, 0, Math.PI * 2);
        ctx.strokeStyle = sw.color;
        ctx.globalAlpha = Math.max(0, Math.min(1, alpha));
        ctx.lineWidth = 1.6 + (1 - sw.progress) * 2.2;
        ctx.stroke();
        ctx.restore();
      }

      // 6. Draw back-hemisphere cortical nodes (depth < 0)
      const drawCorticalNode = (idx: number) => {
        const spec = CORTICAL_NODES_3D[idx];
        const proj = nodeProjected[idx];
        const glow = nodeGlow[spec.id];
        const depthAlpha = Math.max(0.45, Math.min(1, 0.72 + proj.depth * 0.22));
        const r = spec.radius * Math.max(0.76, Math.min(1.22, proj.scale));

        ctx.save();
        ctx.globalAlpha = depthAlpha;

        // Outer holographic aura
        const aura = ctx.createRadialGradient(proj.sx, proj.sy, r * 0.25, proj.sx, proj.sy, r * 2.4);
        aura.addColorStop(0, `${spec.accent}44`);
        aura.addColorStop(1, `${spec.accent}00`);
        ctx.fillStyle = aura;
        ctx.beginPath();
        ctx.arc(proj.sx, proj.sy, r * 2.4, 0, Math.PI * 2);
        ctx.fill();

        // Crisp node shell
        ctx.fillStyle = '#090F21';
        ctx.beginPath();
        ctx.arc(proj.sx, proj.sy, r, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = spec.accent;
        ctx.lineWidth = 1.25 + glow * 1.1;
        ctx.beginPath();
        ctx.arc(proj.sx, proj.sy, r, 0, Math.PI * 2);
        ctx.stroke();

        // Inner plasma core dot
        ctx.fillStyle = spec.accent;
        ctx.beginPath();
        ctx.arc(proj.sx, proj.sy, 2.8 + glow * 1.8, 0, Math.PI * 2);
        ctx.fill();

        // Tactical label underneath (clamped inside horizontal canvas bounds so labels never clip)
        const labelX = Math.max(46, Math.min(width - 46, proj.sx));
        const labelY = Math.min(stageH - 14, proj.sy + r + 11);
        ctx.fillStyle = '#E2E8F0';
        ctx.font = '600 8px "IBM Plex Mono", ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(spec.label, labelX, labelY);

        ctx.fillStyle = 'rgba(148, 163, 184, 0.72)';
        ctx.font = '500 7px "IBM Plex Mono", ui-monospace, monospace';
        ctx.fillText(spec.sublabel, labelX, labelY + 9);
        ctx.restore();
      };

      for (let k = 0; k < sortedNodeOrder.length; k++) {
        const idx = sortedNodeOrder[k];
        if (nodeProjected[idx].depth < 0) drawCorticalNode(idx);
      }

      // 7. Draw central 3D Wireframe Icosahedral Active Inference Core
      const coreYaw = orb.yaw + (prefersReducedMotion ? 0 : tSec * 0.18);
      const corePitch = orb.pitch + (prefersReducedMotion ? 0 : Math.sin(tSec * 0.45) * 0.14);
      const breath = 1 + (prefersReducedMotion ? 0 : Math.sin(tSec * 2.1) * 0.035);
      const activeCoreRadius = coreScale * breath;

      for (let i = 0; i < ICOSAHEDRON.vertices.length; i++) {
        const [vx, vy, vz] = ICOSAHEDRON.vertices[i];
        projectPoint3D(
          vx,
          vy,
          vz,
          coreYaw,
          corePitch,
          cx,
          cy,
          focal,
          activeCoreRadius,
          icoProjected[i],
        );
      }

      // Core outer energy halo
      const surpriseTone = snap.surprisePct >= 42 ? '#FB7185' : snap.surprisePct >= 20 ? '#F59E0B' : '#38BDF8';
      const coreHalo = ctx.createRadialGradient(cx, cy, 4, cx, cy, activeCoreRadius * 1.85);
      coreHalo.addColorStop(0, `${surpriseTone}33`);
      coreHalo.addColorStop(0.55, 'rgba(129, 140, 248, 0.12)');
      coreHalo.addColorStop(1, 'rgba(6, 9, 19, 0)');
      ctx.fillStyle = coreHalo;
      ctx.beginPath();
      ctx.arc(cx, cy, activeCoreRadius * 1.85, 0, Math.PI * 2);
      ctx.fill();

      // Draw 30 icosahedron edges depth-cued by average z
      for (let i = 0; i < ICOSAHEDRON.edges.length; i++) {
        const [a, b] = ICOSAHEDRON.edges[i];
        const pa = icoProjected[a];
        const pb = icoProjected[b];
        const avgDepth = (pa.depth + pb.depth) * 0.5;
        const alpha = Math.max(0.16, Math.min(0.95, 0.48 + avgDepth * 0.42));
        ctx.beginPath();
        ctx.moveTo(pa.sx, pa.sy);
        ctx.lineTo(pb.sx, pb.sy);
        ctx.strokeStyle =
          avgDepth > 0
            ? `rgba(56, 189, 248, ${alpha.toFixed(3)})`
            : `rgba(129, 140, 248, ${(alpha * 0.72).toFixed(3)})`;
        ctx.lineWidth = avgDepth > 0 ? 1.25 : 0.85;
        ctx.stroke();
      }

      // Draw glowing geodesic vertices
      for (let i = 0; i < icoProjected.length; i++) {
        const pv = icoProjected[i];
        const alpha = Math.max(0.25, Math.min(1, 0.55 + pv.depth * 0.45));
        ctx.fillStyle = `rgba(186, 230, 253, ${alpha.toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(pv.sx, pv.sy, pv.depth > 0 ? 2.1 : 1.3, 0, Math.PI * 2);
        ctx.fill();
      }

      // Miniature 6-sector MoE orbital ring hugging the core
      const weights = snap.expertWeights;
      const ringR = activeCoreRadius * 1.28;
      const slice = (Math.PI * 2) / 6;
      for (let p = 0; p < 6; p++) {
        const w = Math.max(0.06, Math.min(1, weights[p] ?? 0.16));
        const a0 = -Math.PI * 0.5 + p * slice + 0.08;
        const a1 = a0 + (slice - 0.16) * Math.max(0.28, w * 1.85);
        ctx.beginPath();
        ctx.arc(cx, cy, ringR, a0, Math.min(a0 + slice - 0.14, a1));
        ctx.strokeStyle = MOE_REACTOR_COLORS[p % MOE_REACTOR_COLORS.length];
        ctx.globalAlpha = 0.35 + w * 0.65;
        ctx.lineWidth = 2.0 + w * 1.6;
        ctx.stroke();
      }
      ctx.globalAlpha = 1;

      // Core surprise percentage & label
      ctx.textAlign = 'center';
      ctx.fillStyle = '#F8FAFC';
      ctx.font = '700 11px "IBM Plex Mono", ui-monospace, monospace';
      ctx.fillText(`${Math.round(snap.surprisePct)}%`, cx, cy + 4);
      ctx.fillStyle = 'rgba(148, 163, 184, 0.78)';
      ctx.font = '600 7.5px "IBM Plex Mono", ui-monospace, monospace';
      ctx.fillText('ACTIVE INFERENCE CORE', cx, cy + ringR + 13);

      // 8. Draw front-hemisphere cortical nodes (depth >= 0)
      for (let k = 0; k < sortedNodeOrder.length; k++) {
        const idx = sortedNodeOrder[k];
        if (nodeProjected[idx].depth >= 0) drawCorticalNode(idx);
      }

      // 9. Update & draw comet-tailed plasma data packets
      for (let i = 0; i < MAX_PACKETS; i++) {
        const pkt = packetPool[i];
        if (!pkt.active) continue;
        pkt.t += dt * pkt.speed;
        if (pkt.t >= 1) {
          pkt.active = false;
          continue;
        }
        const edge = CORTICAL_SYNAPSE_EDGES[pkt.edgeIndex];
        const p0 = nodePosById[edge.from];
        const p3 = nodePosById[edge.to];
        computeCubicSynapseControls(p0, p3, edge.curveBias, curveScale, scratchCp1, scratchCp2);

        sampleCubicBezier(p0, scratchCp1, scratchCp2, p3, pkt.t, scratchPt);
        sampleCubicBezier(p0, scratchCp1, scratchCp2, p3, Math.max(0, pkt.t - 0.14), scratchTail);

        // Comet tail
        const grad = ctx.createLinearGradient(scratchTail.x, scratchTail.y, scratchPt.x, scratchPt.y);
        grad.addColorStop(0, `${pkt.color}00`);
        grad.addColorStop(1, pkt.color);
        ctx.strokeStyle = grad;
        ctx.lineWidth = pkt.size * 0.9;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(scratchTail.x, scratchTail.y);
        ctx.lineTo(scratchPt.x, scratchPt.y);
        ctx.stroke();

        // Luminous packet head
        ctx.fillStyle = '#F8FAFC';
        ctx.beginPath();
        ctx.arc(scratchPt.x, scratchPt.y, pkt.size * 0.65, 0, Math.PI * 2);
        ctx.fill();
      }

      // 10. Live 768-Dim Embedding Spectral Waveform Ribbon along bottom
      const waveTop = stageH;
      const waveMid = waveTop + waveHeight * 0.56;
      const waveAmp = waveHeight * 0.34;
      const spec = miMindStream.getEmbeddingSpectrum();
      const slot2Active = miNativeSenses.getSnapshot().status === 'ready';
      const useBuiltInSpectrum =
        !slot2Active || spec.source === 'idle' || spec.source === 'cortex';
      const rawBins = useBuiltInSpectrum ? miBuiltInCortex.getLiveSpectrum64() : spec.bins;
      const effectiveSource = useBuiltInSpectrum ? 'cortex' : spec.source;
      const effectiveDim = useBuiltInSpectrum ? 192 : spec.dim || 768;
      const recencyMs = spec.updatedAt > 0 ? Math.max(0, Date.now() - spec.updatedAt) : 1200;
      const excitation = useBuiltInSpectrum
        ? 0.72
        : Math.max(0.28, Math.exp(-recencyMs / 4500));

      // Separator hairline
      ctx.fillStyle = 'rgba(8, 13, 27, 0.88)';
      ctx.fillRect(0, waveTop, width, waveHeight);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.18)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, waveTop + 0.5);
      ctx.lineTo(width, waveTop + 0.5);
      ctx.stroke();

      // Smoothly approach latest 64 bins + subtle carrier oscillation
      const lerpAlpha = Math.min(1, dt * 8.5);
      const binCount = smoothedSpectrum.length;
      for (let i = 0; i < binCount; i++) {
        const carrier = prefersReducedMotion
          ? 0.12
          : Math.sin(tSec * 3.1 + i * 0.34) * 0.14 + Math.cos(tSec * 1.9 - i * 0.21) * 0.08;
        const target = rawBins[i] * excitation + carrier * (0.45 + excitation * 0.55);
        smoothedSpectrum[i] += (target - smoothedSpectrum[i]) * lerpAlpha;
      }

      // Oscilloscope center reference line
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
      ctx.beginPath();
      ctx.moveTo(10, waveMid);
      ctx.lineTo(width - 10, waveMid);
      ctx.stroke();

      // Spectral bars + continuous holographic ribbon
      const padX = 12;
      const spanW = Math.max(40, width - padX * 2);
      const stepX = spanW / (binCount - 1);

      ctx.fillStyle =
        effectiveSource === 'eyes'
          ? 'rgba(34, 211, 238, 0.22)'
          : effectiveSource === 'ears'
            ? 'rgba(129, 140, 248, 0.24)'
            : 'rgba(167, 139, 250, 0.24)';
      for (let i = 0; i < binCount; i += 2) {
        const x = padX + i * stepX;
        const h = Math.abs(smoothedSpectrum[i]) * waveAmp * 1.15;
        ctx.fillRect(x - 1, waveMid - h, 2, h * 2);
      }

      ctx.beginPath();
      for (let i = 0; i < binCount; i++) {
        const x = padX + i * stepX;
        const y = waveMid - smoothedSpectrum[i] * waveAmp;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle =
        effectiveSource === 'ears'
          ? '#818CF8'
          : effectiveSource === 'cortex'
            ? '#A78BFA'
            : '#38BDF8';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Waveform header caption
      ctx.textAlign = 'left';
      ctx.fillStyle = 'rgba(148, 163, 184, 0.78)';
      ctx.font = '600 8px "IBM Plex Mono", ui-monospace, monospace';
      ctx.fillText(
        effectiveSource === 'cortex'
          ? `BUILT-IN CORTEX SPECTRUM · 256D ENC + 256D GRU`
          : `EMBEDDING SPECTRUM · ${effectiveDim}-D · ${effectiveSource.toUpperCase()}`,
        10,
        waveTop + 11,
      );

      // Top-left lattice coordinates
      ctx.fillStyle = 'rgba(56, 189, 248, 0.68)';
      ctx.font = '600 8px "IBM Plex Mono", ui-monospace, monospace';
      ctx.fillText('NEURAL LATTICE // DRAG TO ORBIT', 10, 15);
      ctx.fillStyle = 'rgba(148, 163, 184, 0.62)';
      ctx.fillText(
        `YAW ${(orb.yaw % (Math.PI * 2)).toFixed(2)}  PITCH ${orb.pitch.toFixed(2)}`,
        10,
        26,
      );

      rafId = requestAnimationFrame(drawFrame);
    };

    rafId = requestAnimationFrame(drawFrame);
    return () => {
      cancelAnimationFrame(rafId);
      ro?.disconnect();
    };
  }, []);

  // Pointer/touch-drag handlers for 3D lattice orbit rotation
  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const orb = orbitRef.current;
    orb.dragging = true;
    orb.pointerId = e.pointerId;
    orb.lastX = e.clientX;
    orb.lastY = e.clientY;
    orb.velYaw = 0;
    orb.velPitch = 0;
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const orb = orbitRef.current;
    if (!orb.dragging || orb.pointerId !== e.pointerId) return;
    const dx = e.clientX - orb.lastX;
    const dy = e.clientY - orb.lastY;
    orb.lastX = e.clientX;
    orb.lastY = e.clientY;
    orb.yaw += dx * 0.011;
    orb.pitch = Math.max(-0.95, Math.min(0.95, orb.pitch + dy * 0.01));
    orb.velYaw = dx * 0.18;
    orb.velPitch = dy * 0.14;
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const orb = orbitRef.current;
    if (orb.pointerId !== e.pointerId) return;
    orb.dragging = false;
    orb.pointerId = -1;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const pipLockLabel = topClip
    ? `${topClip.label} · ${Math.round(topClip.score * 100)}%`
    : primaryFocus
      ? `${primaryFocus.label} · ${Math.round(primaryFocus.saliencePct)}%`
      : 'SCANNING SCENE';

  return (
    <div
      className="relative w-full rounded-xl border border-sky-400/25 bg-[#060913] overflow-hidden select-none"
      data-testid="holographic-cortex-stage"
    >
      {/* Corner reticle brackets */}
      <span className="pointer-events-none absolute top-1.5 left-1.5 w-2.5 h-2.5 border-t border-l border-sky-400/70 z-10" />
      <span className="pointer-events-none absolute top-1.5 right-1.5 w-2.5 h-2.5 border-t border-r border-sky-400/70 z-10" />
      <span className="pointer-events-none absolute bottom-1.5 left-1.5 w-2.5 h-2.5 border-b border-l border-sky-400/70 z-10" />
      <span className="pointer-events-none absolute bottom-1.5 right-1.5 w-2.5 h-2.5 border-b border-r border-sky-400/70 z-10" />

      {/* Interactive 60 FPS 3D Neural Lattice + 768-D Spectral Waveform */}
      <canvas
        ref={canvasRef}
        aria-label="Interactive 3D holographic neural cortex and 768-dim embedding waveform"
        data-testid="observatory-constellation-canvas"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        className="w-full h-[268px] sm:h-[282px] block cursor-grab active:cursor-grabbing touch-none"
      />

      {/* Embedded "Mind's Eye" Retinal PIP Scanner (Upper-Right Overlay) */}
      <button
        type="button"
        onClick={onExpandVision}
        aria-label="Expand Mind's Eye Retinal Scanner"
        data-testid="observatory-retinal-pip"
        className="group absolute top-2 right-2 z-20 w-[94px] sm:w-[114px] rounded-lg border border-sky-400/40 bg-[#060913]/92 p-1.5 text-left shadow-lg hover:border-sky-300/80 transition-colors cursor-pointer"
      >
        <div className="flex items-center justify-between gap-1 mb-1">
          <span className="font-sketch-mono text-[8.5px] font-semibold tracking-wider text-sky-300 uppercase truncate">
            MIND’S EYE
          </span>
          <span className="inline-flex items-center gap-0.5 font-sketch-mono text-[8px] text-indigo-300 tabular-nums shrink-0">
            {slot2LatencyMs > 0 ? `${Math.round(slot2LatencyMs)}ms` : 'LIVE'}
            <Maximize2 className="w-2.5 h-2.5 text-sky-400/80 group-hover:text-sky-200" />
          </span>
        </div>

        {/* Live POV Miniature Canvas with Animated Cyan Targeting Brackets & Scanline */}
        <div className="relative w-full aspect-square rounded overflow-hidden border border-sky-400/25 bg-[#07111F]">
          <canvas
            ref={pipCanvasRef}
            width={112}
            height={112}
            data-testid="observatory-pip-canvas"
            className="w-full h-full block"
          />
          {/* Animated cyan corner targeting brackets */}
          <span className="pointer-events-none absolute top-1 left-1 w-2 h-2 border-t-[1.5px] border-l-[1.5px] border-cyan-300" />
          <span className="pointer-events-none absolute top-1 right-1 w-2 h-2 border-t-[1.5px] border-r-[1.5px] border-cyan-300" />
          <span className="pointer-events-none absolute bottom-1 left-1 w-2 h-2 border-b-[1.5px] border-l-[1.5px] border-cyan-300" />
          <span className="pointer-events-none absolute bottom-1 right-1 w-2 h-2 border-b-[1.5px] border-r-[1.5px] border-cyan-300" />
          {/* Vertical retinal scanline sweep */}
          <span className="pointer-events-none absolute inset-x-0 top-0 h-5 bg-gradient-to-b from-cyan-400/0 via-cyan-300/35 to-cyan-400/0 hud-scanline-sweep" />
        </div>

        {/* Top Live Visual Recognition Lock */}
        <div className="mt-1 flex items-center justify-between gap-1">
          <span className="font-sketch-mono text-[8.5px] text-slate-200 truncate">
            {pipLockLabel}
          </span>
        </div>
      </button>

      {/* Live embedding status badge bottom-right */}
      <span className="pointer-events-none absolute bottom-[35px] right-2.5 z-10 font-sketch-mono text-[8px] text-sky-300/80 tabular-nums uppercase">
        {miNativeSenses.getSnapshot().status !== 'ready' ||
        embeddingSource === 'idle' ||
        embeddingSource === 'cortex'
          ? '192D · CORTEX'
          : `${embeddingDim || 768}D · ${embeddingSource}`}
      </span>
    </div>
  );
}
