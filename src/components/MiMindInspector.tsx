import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Brain,
  Crosshair,
  Eye,
  MessageSquareHeart,
  PenTool,
  RefreshCw,
  Sparkles,
  Tag,
  X,
} from 'lucide-react';
import { useBrainSnapshot } from '../brain/miBrainRuntime';
import { miCortexRuntime, useCortexSnapshot } from '../brain/miCortexRuntime';
import {
  FIRST_PERSON_CAPTURE_SIZE,
  miFirstPersonVision,
  useFirstPersonVision,
  type MindInspectorTab,
  type ProjectedWorldBox,
} from '../brain/miFirstPersonVision';
import {
  miMindStream,
  useMindStream,
  type ThoughtTag,
} from '../brain/miMindStream';
import { miWorldModel } from '../brain/miWorldModel';
import {
  SURPRISE_INVESTIGATE_THRESHOLD,
  useActiveInferenceSnapshot,
} from '../brain/miActiveInference';
import {
  miNativeSenses,
  useNativeSensesSnapshot,
} from '../brain/miNativeSenses';
import {
  computeNeuralLaneTarget,
  smoothWaveformLevel,
} from '../brain/neuralWaveformMath';

type VisionMode = 'understood' | 'minds_eye' | 'raw';

const INK = '#2b2633';
const PAPER = '#faf6ef';
const INDIGO = '#313466';
const PLUM = '#5a2f52';
const ROSE = '#b34b68';
const SAGE = '#2d5e43';

const TAG_STYLE: Record<ThoughtTag, { bg: string; text: string; border: string }> = {
  SEE: { bg: '#eef1fa', text: INDIGO, border: 'rgba(49,52,102,0.32)' },
  HEAR: { bg: '#f5edf4', text: PLUM, border: 'rgba(90,47,82,0.32)' },
  MEM: { bg: '#faedf1', text: ROSE, border: 'rgba(179,75,104,0.38)' },
  FEEL: { bg: '#f8f0e4', text: '#805224', border: 'rgba(128,82,36,0.32)' },
  DECIDE: { bg: '#ebf5ef', text: SAGE, border: 'rgba(45,94,67,0.32)' },
  SURPRISE: { bg: '#fdf0e8', text: '#a14328', border: 'rgba(161,67,40,0.38)' },
};

function formatClock(ts: number): string {
  const d = new Date(ts);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  return `${hh}:${mm}:${ss}`;
}

function drawCornerBrackets(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  len: number,
) {
  const L = Math.min(len, w * 0.35, h * 0.35);
  ctx.beginPath();
  // Top-left
  ctx.moveTo(x, y + L);
  ctx.lineTo(x, y);
  ctx.lineTo(x + L, y);
  // Top-right
  ctx.moveTo(x + w - L, y);
  ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y + L);
  // Bottom-right
  ctx.moveTo(x + w, y + h - L);
  ctx.lineTo(x + w, y + h);
  ctx.lineTo(x + w - L, y + h);
  // Bottom-left
  ctx.moveTo(x + L, y + h);
  ctx.lineTo(x, y + h);
  ctx.lineTo(x, y + h - L);
  ctx.stroke();
}

function drawSilhouetteIcon(
  ctx: CanvasRenderingContext2D,
  category: ProjectedWorldBox['category'],
  objectId: string,
  cx: number,
  cy: number,
  r: number,
  stroke: string,
) {
  ctx.save();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 1.6;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  if (category === 'creature') {
    // Butterfly wings
    ctx.ellipse(cx - r * 0.42, cy - r * 0.1, r * 0.42, r * 0.28, -0.35, 0, Math.PI * 2);
    ctx.ellipse(cx + r * 0.42, cy - r * 0.1, r * 0.42, r * 0.28, 0.35, 0, Math.PI * 2);
    ctx.moveTo(cx, cy - r * 0.45);
    ctx.lineTo(cx, cy + r * 0.45);
  } else if (objectId === 'carousel') {
    // Striped carousel canopy
    ctx.moveTo(cx - r * 0.72, cy - r * 0.1);
    ctx.lineTo(cx, cy - r * 0.72);
    ctx.lineTo(cx + r * 0.72, cy - r * 0.1);
    ctx.closePath();
    ctx.moveTo(cx - r * 0.55, cy - r * 0.1);
    ctx.lineTo(cx - r * 0.55, cy + r * 0.58);
    ctx.moveTo(cx + r * 0.55, cy - r * 0.1);
    ctx.lineTo(cx + r * 0.55, cy + r * 0.58);
    ctx.moveTo(cx - r * 0.68, cy + r * 0.58);
    ctx.lineTo(cx + r * 0.68, cy + r * 0.58);
  } else if (objectId === 'tree') {
    ctx.arc(cx, cy - r * 0.2, r * 0.48, 0, Math.PI * 2);
    ctx.moveTo(cx, cy + r * 0.28);
    ctx.lineTo(cx, cy + r * 0.72);
  } else if (category === 'drawing' || objectId === 'easel') {
    ctx.rect(cx - r * 0.52, cy - r * 0.48, r * 1.04, r * 0.78);
    ctx.moveTo(cx - r * 0.35, cy + r * 0.3);
    ctx.lineTo(cx - r * 0.55, cy + r * 0.72);
    ctx.moveTo(cx + r * 0.35, cy + r * 0.3);
    ctx.lineTo(cx + r * 0.55, cy + r * 0.72);
  } else if (objectId === 'puddle') {
    ctx.ellipse(cx, cy + r * 0.18, r * 0.75, r * 0.28, 0, 0, Math.PI * 2);
    ctx.moveTo(cx - r * 0.24, cy + r * 0.12);
    ctx.lineTo(cx, cy - r * 0.38);
    ctx.lineTo(cx + r * 0.26, cy + r * 0.12);
  } else {
    ctx.arc(cx, cy, r * 0.48, 0, Math.PI * 2);
  }
  ctx.stroke();
  ctx.restore();
}

/**
 * Floating / Half-Sheet "Inside Mi's Head" Perceptual & Cognitive Inspector
 * -------------------------------------------------------------------------
 * Warm cream paper (#faf6ef), crisp charcoal ink (#2b2633), indigo/plum/rose sketchbook styling.
 * Zero fake animations: every frame, bracket, radar blip, active Top-2 expert, mood dot,
 * and thought entry reflects Mi's real live runtime state.
 */
export function MiMindInspector() {
  const vision = useFirstPersonVision();
  if (!vision.inspectorOpen) return null;
  return <MiMindInspectorOpen vision={vision} />;
}

function MiMindInspectorOpen({
  vision,
}: {
  vision: ReturnType<typeof useFirstPersonVision>;
}) {
  const stream = useMindStream();
  const brain = useBrainSnapshot();
  const cortex = useCortexSnapshot();
  const activeInf = useActiveInferenceSnapshot();

  const [visionMode, setVisionMode] = useState<VisionMode>('understood');
  const [teachLabel, setTeachLabel] = useState('');
  const [teachingTarget, setTeachingTarget] = useState<null | 'view' | 'easel'>(null);
  const [teachFeedback, setTeachFeedback] = useState<string | null>(null);

  const handleTeachCurrentView = async () => {
    const clean = teachLabel.trim();
    if (!clean || teachingTarget) return;
    setTeachingTarget('view');
    setTeachFeedback(null);
    try {
      const proto = await miCortexRuntime.teachCurrentViewByLabel(clean);
      if (proto) {
        setTeachLabel('');
        setTeachFeedback(`taught "${proto.label}" from live view (768d)`);
      } else {
        setTeachFeedback('could not capture current view yet — tap Glance Now first.');
      }
    } finally {
      setTeachingTarget(null);
    }
  };

  const handleTeachEaselSketch = async () => {
    const clean = teachLabel.trim();
    if (!clean || teachingTarget) return;
    setTeachingTarget('easel');
    setTeachFeedback(null);
    try {
      const proto = await miCortexRuntime.teachCurrentCanvasByLabel(clean, 'easel');
      if (proto) {
        setTeachLabel('');
        setTeachFeedback(`taught "${proto.label}" from easel sketch (768d)`);
      } else {
        setTeachFeedback('easel is blank — sketch something on the easel first.');
      }
    } finally {
      setTeachingTarget(null);
    }
  };

  const povCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const scratchCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const scratchImgDataRef = useRef<ImageData | null>(null);
  const radarCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const flowCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const compassCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Trigger an immediate clean frame when opening the inspector or switching to Vision tab
  useEffect(() => {
    if (vision.inspectorOpen && vision.activeTab === 'vision') {
      miFirstPersonVision.requestImmediateGlance('inspector_open');
    }
  }, [vision.inspectorOpen, vision.activeTab]);

  // Dispose offscreen scratch canvas + ImageData whenever inspector closes or unmounts
  useEffect(() => {
    const disposeScratch = () => {
      if (scratchCanvasRef.current) {
        scratchCanvasRef.current.width = 0;
        scratchCanvasRef.current.height = 0;
        scratchCanvasRef.current = null;
      }
      scratchImgDataRef.current = null;
    };
    if (!vision.inspectorOpen) {
      disposeScratch();
    }
    return disposeScratch;
  }, [vision.inspectorOpen]);

  // ---------------------------------------------------------------------------
  // TAB 1A: Render 224x224 First-Person Perceptual Canvas (Understood | Mind's Eye | Raw POV)
  // ---------------------------------------------------------------------------
  useEffect(() => {
    if (!vision.inspectorOpen || vision.activeTab !== 'vision') return;
    const canvas = povCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = 280;
    const H = 280;
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }

    const scaleX = W / FIRST_PERSON_CAPTURE_SIZE;
    const scaleY = H / FIRST_PERSON_CAPTURE_SIZE;
    const rgba = miFirstPersonVision.getLatestFrameRgba();

    ctx.clearRect(0, 0, W, H);

    // Helper: draw raw miEyeCamera ImageData onto 280x280
    const drawRawEyeFrame = () => {
      if (!rgba) {
        ctx.fillStyle = PAPER;
        ctx.fillRect(0, 0, W, H);
        ctx.fillStyle = '#6c6876';
        ctx.font = '11px ui-monospace, SFMono-Regular, monospace';
        ctx.textAlign = 'center';
        ctx.fillText('capturing miEyeCamera...', W * 0.5, H * 0.5);
        ctx.textAlign = 'left';
        return;
      }
      if (!scratchCanvasRef.current) {
        const sc = document.createElement('canvas');
        sc.width = FIRST_PERSON_CAPTURE_SIZE;
        sc.height = FIRST_PERSON_CAPTURE_SIZE;
        scratchCanvasRef.current = sc;
        scratchImgDataRef.current = null;
      }
      const sctx = scratchCanvasRef.current.getContext('2d');
      if (!sctx) return;
      if (
        !scratchImgDataRef.current ||
        scratchImgDataRef.current.width !== FIRST_PERSON_CAPTURE_SIZE ||
        scratchImgDataRef.current.height !== FIRST_PERSON_CAPTURE_SIZE
      ) {
        scratchImgDataRef.current = sctx.createImageData(
          FIRST_PERSON_CAPTURE_SIZE,
          FIRST_PERSON_CAPTURE_SIZE,
        );
      }
      scratchImgDataRef.current.data.set(rgba);
      sctx.putImageData(scratchImgDataRef.current, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(scratchCanvasRef.current, 0, 0, W, H);
    };

    if (visionMode === 'raw') {
      drawRawEyeFrame();
      // Subtle corner frame marker only (unfiltered clean first-person view)
      ctx.fillStyle = 'rgba(250, 246, 239, 0.86)';
      ctx.fillRect(8, 8, 128, 18);
      ctx.strokeStyle = 'rgba(43, 38, 51, 0.25)';
      ctx.lineWidth = 1;
      ctx.strokeRect(8, 8, 128, 18);
      ctx.fillStyle = INK;
      ctx.font = '600 9.5px ui-monospace, SFMono-Regular, monospace';
      ctx.fillText('RAW POV · 72° FOV', 14, 20);
      return;
    }

    if (visionMode === 'minds_eye') {
      // Hides raw 3D pixels completely — renders ONLY Mi's internal mental model on warm cream paper
      ctx.fillStyle = PAPER;
      ctx.fillRect(0, 0, W, H);

      // Subtle sketchbook horizon & faint perspective guides
      ctx.strokeStyle = 'rgba(43, 38, 51, 0.11)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(0, H * 0.44);
      ctx.lineTo(W, H * 0.44);
      ctx.moveTo(W * 0.5, 28);
      ctx.lineTo(W * 0.5, H - 14);
      ctx.stroke();
      ctx.setLineDash([]);

      const boxes = [...vision.projectedBoxes].sort((a, b) => a.saliencePct - b.saliencePct);
      if (boxes.length === 0) {
        ctx.fillStyle = '#6c6876';
        ctx.font = '11px ui-monospace, SFMono-Regular, monospace';
        ctx.textAlign = 'center';
        ctx.fillText('open quiet paper horizon ahead', W * 0.5, H * 0.52);
        ctx.textAlign = 'left';
      } else {
        for (const box of boxes) {
          const cx = Math.max(46, Math.min(W - 46, box.rect.cx * scaleX));
          const cy = Math.max(54, Math.min(H - 36, box.rect.cy * scaleY));
          const cardScale = 0.78 + (box.saliencePct / 100) * 0.42;
          const cardW = Math.round(96 * cardScale);
          const cardH = Math.round(54 * cardScale);
          const x = Math.max(8, Math.min(W - cardW - 8, cx - cardW * 0.5));
          const y = Math.max(36, Math.min(H - cardH - 8, cy - cardH * 0.5));

          // Warm rose/indigo curiosity halo for #1 focus
          if (box.isPrimaryFocus) {
            const grad = ctx.createRadialGradient(
              x + cardW * 0.5,
              y + cardH * 0.5,
              6,
              x + cardW * 0.5,
              y + cardH * 0.5,
              cardW * 0.85,
            );
            grad.addColorStop(0, 'rgba(179, 75, 104, 0.22)');
            grad.addColorStop(1, 'rgba(179, 75, 104, 0)');
            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.arc(x + cardW * 0.5, y + cardH * 0.5, cardW * 0.85, 0, Math.PI * 2);
            ctx.fill();
          }

          // Hand-drawn concept card
          ctx.fillStyle = box.isPrimaryFocus ? '#fffaf4' : 'rgba(255,253,249,0.92)';
          ctx.strokeStyle = box.isPrimaryFocus ? ROSE : box.isTaught ? PLUM : 'rgba(43,38,51,0.45)';
          ctx.lineWidth = box.isPrimaryFocus ? 1.8 : 1.1;
          ctx.beginPath();
          ctx.roundRect(x, y, cardW, cardH, 8);
          ctx.fill();
          ctx.stroke();

          drawSilhouetteIcon(
            ctx,
            box.category,
            box.objectId,
            x + 17,
            y + cardH * 0.5,
            11,
            box.isPrimaryFocus ? ROSE : INDIGO,
          );

          const textX = x + 31;
          ctx.fillStyle = INK;
          ctx.font = box.isPrimaryFocus
            ? '700 10px ui-monospace, SFMono-Regular, monospace'
            : '600 9px ui-monospace, SFMono-Regular, monospace';
          const shortName =
            box.label.length > 13 ? `${box.label.slice(0, 12)}…` : box.label;
          ctx.fillText(shortName, textX, y + 17);

          // Handwritten perception tags ("taught by you", liveState, "curious 84%")
          const tagLine = box.isTaught
            ? 'taught by you'
            : box.liveState.length > 14
              ? `${box.liveState.slice(0, 13)}…`
              : box.liveState;
          ctx.fillStyle = box.isTaught ? ROSE : '#5f5b6b';
          ctx.font = 'italic 8.5px Georgia, serif';
          ctx.fillText(tagLine, textX, y + 30);

          ctx.fillStyle = box.isPrimaryFocus ? INDIGO : '#6c6876';
          ctx.font = '600 8.5px ui-monospace, SFMono-Regular, monospace';
          ctx.fillText(
            `curious ${box.saliencePct}% · ${box.distance.toFixed(1)}m`,
            textX,
            y + cardH - 8,
          );
        }
      }
    } else {
      // DEFAULT MODE: "Understood" — muted sketchbook eye render + live semantic brackets + salience focus
      drawRawEyeFrame();

      // Soft muted paper wash to reduce raw pixel clutter and foreground semantic understanding
      ctx.fillStyle = 'rgba(250, 246, 239, 0.34)';
      ctx.fillRect(0, 0, W, H);

      const primaryBox = vision.projectedBoxes.find((b) => b.isPrimaryFocus) ?? null;

      // Dim low-salience periphery gently around #1 focus target
      if (primaryBox) {
        const px = primaryBox.rect.cx * scaleX;
        const py = primaryBox.rect.cy * scaleY;
        const rad = Math.max(primaryBox.rect.w * scaleX, primaryBox.rect.h * scaleY) * 0.95;
        const vignette = ctx.createRadialGradient(px, py, Math.max(18, rad * 0.45), px, py, W * 0.82);
        vignette.addColorStop(0, 'rgba(179, 75, 104, 0.14)');
        vignette.addColorStop(0.42, 'rgba(250, 246, 239, 0.04)');
        vignette.addColorStop(1, 'rgba(43, 38, 51, 0.20)');
        ctx.fillStyle = vignette;
        ctx.fillRect(0, 0, W, H);
      }

      // Draw hand-inked corner brackets for every visible object (primary drawn last on top)
      const ordered = [...vision.projectedBoxes].sort((a, b) =>
        a.isPrimaryFocus ? 1 : b.isPrimaryFocus ? -1 : a.saliencePct - b.saliencePct,
      );

      for (const box of ordered) {
        const x = box.rect.x * scaleX;
        const y = box.rect.y * scaleY;
        const w = Math.max(24, box.rect.w * scaleX);
        const h = Math.max(24, box.rect.h * scaleY);
        const cx = x + w * 0.5;
        const cy = y + h * 0.5;

        if (box.isPrimaryFocus) {
          // Warm rose/indigo salience halo
          ctx.fillStyle = 'rgba(179, 75, 104, 0.11)';
          ctx.fillRect(x, y, w, h);

          // Stronger charcoal/rose ink corner brackets
          ctx.strokeStyle = ROSE;
          ctx.lineWidth = 2.1;
          drawCornerBrackets(ctx, x, y, w, h, 11);

          // Subtle dashed crosshair reticle centered on focus target
          ctx.save();
          ctx.strokeStyle = 'rgba(43, 38, 51, 0.58)';
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(cx - 10, cy);
          ctx.lineTo(cx + 10, cy);
          ctx.moveTo(cx, cy - 10);
          ctx.lineTo(cx, cy + 10);
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(cx, cy, 5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        } else {
          ctx.strokeStyle = box.isTaught ? 'rgba(90, 47, 82, 0.72)' : 'rgba(43, 38, 51, 0.52)';
          ctx.lineWidth = 1.25;
          drawCornerBrackets(ctx, x, y, w, h, 8);
        }

        // Crisp paper tag above/inside box
        const title = box.taughtNickname ? `"${box.taughtNickname}"` : box.label;
        const sub = `${box.distance.toFixed(1)}m · ${box.saliencePct}%`;
        ctx.font = '600 9px ui-monospace, SFMono-Regular, monospace';
        const tw = Math.min(W - 14, Math.max(ctx.measureText(title).width, ctx.measureText(sub).width) + 12);
        const th = box.isPrimaryFocus ? 25 : 22;
        const lx = Math.max(5, Math.min(W - tw - 5, x));
        const ly = y - th - 3 >= 34 ? y - th - 3 : Math.min(H - th - 5, y + 3);

        ctx.fillStyle = box.isPrimaryFocus
          ? 'rgba(250, 246, 239, 0.96)'
          : 'rgba(250, 246, 239, 0.86)';
        ctx.fillRect(lx, ly, tw, th);
        ctx.strokeStyle = box.isPrimaryFocus ? ROSE : 'rgba(43, 38, 51, 0.32)';
        ctx.lineWidth = 1;
        ctx.strokeRect(lx, ly, tw, th);

        ctx.fillStyle = box.isPrimaryFocus ? INK : '#3c3747';
        ctx.fillText(title, lx + 5, ly + 10);
        ctx.fillStyle = box.isPrimaryFocus ? ROSE : INDIGO;
        ctx.font = '500 8.2px ui-monospace, SFMono-Regular, monospace';
        ctx.fillText(sub, lx + 5, ly + th - 4);
      }
    }

    // Top-left perceptual ribbon (Understood & Mind's Eye)
    const ribbonText = [
      `Light: ${vision.lightingLabel}`,
      `In view: ${vision.projectedBoxes.length}`,
      ...(vision.memoryMatchLabel ? [`Mem: ${vision.memoryMatchLabel}`] : []),
    ].join(' · ');

    ctx.font = '600 9px ui-monospace, SFMono-Regular, monospace';
    const rw = Math.min(W - 14, ctx.measureText(ribbonText).width + 14);
    ctx.fillStyle = 'rgba(250, 246, 239, 0.94)';
    ctx.fillRect(7, 7, rw, 20);
    ctx.strokeStyle = 'rgba(43, 38, 51, 0.28)';
    ctx.lineWidth = 1;
    ctx.strokeRect(7, 7, rw, 20);
    ctx.fillStyle = INK;
    ctx.fillText(ribbonText, 13, 20);
  }, [
    vision.inspectorOpen,
    vision.activeTab,
    vision.frameRevision,
    vision.projectedBoxes,
    vision.lightingLabel,
    vision.memoryMatchLabel,
    visionMode,
  ]);

  // ---------------------------------------------------------------------------
  // TAB 1B: Render Compact 360° Egocentric Radar (1m / 3m / 6m rings, 72° FOV cone)
  // ---------------------------------------------------------------------------
  useEffect(() => {
    if (!vision.inspectorOpen || vision.activeTab !== 'vision') return;
    const canvas = radarCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const S = 156;
    if (canvas.width !== S || canvas.height !== S) {
      canvas.width = S;
      canvas.height = S;
    }

    const cx = S * 0.5;
    const cy = S * 0.5;
    const maxR = S * 0.44;
    const maxMeters = 6.5;

    const renderRadar = () => {
      ctx.clearRect(0, 0, S, S);
      ctx.fillStyle = PAPER;
      ctx.fillRect(0, 0, S, S);

      // 72° translucent FOV cone pointing UP (Mi faces UP on egocentric radar)
      const halfFov = (36 * Math.PI) / 180;
      ctx.fillStyle = 'rgba(49, 52, 102, 0.11)';
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, maxR, -Math.PI * 0.5 - halfFov, -Math.PI * 0.5 + halfFov);
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = 'rgba(49, 52, 102, 0.34)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(
        cx + Math.cos(-Math.PI * 0.5 - halfFov) * maxR,
        cy + Math.sin(-Math.PI * 0.5 - halfFov) * maxR,
      );
      ctx.moveTo(cx, cy);
      ctx.lineTo(
        cx + Math.cos(-Math.PI * 0.5 + halfFov) * maxR,
        cy + Math.sin(-Math.PI * 0.5 + halfFov) * maxR,
      );
      ctx.stroke();

      // 1m, 3m, 6m concentric dashed rings
      ctx.save();
      ctx.strokeStyle = 'rgba(43, 38, 51, 0.18)';
      ctx.setLineDash([2, 3]);
      ctx.font = '8px ui-monospace, SFMono-Regular, monospace';
      ctx.fillStyle = '#736f7d';
      for (const meters of [1, 3, 6]) {
        const r = (meters / maxMeters) * maxR;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillText(`${meters}m`, cx + 3, cy - r + 8);
      }
      ctx.restore();

      const objects = miWorldModel.getPerceivedObjects();
      const focusId = miFirstPersonVision.getSnapshot().primaryFocus?.objectId ?? null;

      for (const obj of objects) {
        if (!obj.visible) continue;
        const clampedD = Math.min(maxMeters, obj.distance);
        const r = (clampedD / maxMeters) * maxR;
        // bearingRad = 0 is straight ahead (UP: angle -PI/2); positive bearing is left/right
        // In miWorldModel: bearingRad = atan2(localX, localZ) where localX = right, localZ = forward
        const px = cx + Math.sin(obj.bearingRad) * r;
        const py = cy - Math.cos(obj.bearingRad) * r;
        const isFocus = obj.id === focusId;

        if (isFocus) {
          // Dotted attention beam to #1 focus target
          ctx.save();
          ctx.strokeStyle = ROSE;
          ctx.lineWidth = 1.4;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(px, py);
          ctx.stroke();
          ctx.restore();

          ctx.strokeStyle = ROSE;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(px, py, 6.2, 0, Math.PI * 2);
          ctx.stroke();
        }

        ctx.fillStyle = isFocus
          ? ROSE
          : obj.category === 'creature'
            ? '#c95c3c'
            : obj.category === 'drawing'
              ? PLUM
              : INDIGO;
        ctx.beginPath();
        ctx.arc(px, py, isFocus ? 3.6 : 2.6, 0, Math.PI * 2);
        ctx.fill();
      }

      // Mi centered ▲ facing UP
      ctx.fillStyle = INK;
      ctx.beginPath();
      ctx.moveTo(cx, cy - 6);
      ctx.lineTo(cx - 4.8, cy + 4.5);
      ctx.lineTo(cx + 4.8, cy + 4.5);
      ctx.closePath();
      ctx.fill();
    };

    renderRadar();
    const id = window.setInterval(renderRadar, 220);
    return () => clearInterval(id);
  }, [vision.inspectorOpen, vision.activeTab, vision.primaryFocus]);

  // ---------------------------------------------------------------------------
  // TAB 2A: Animated 2D Canvas 4-Tier MoE Routing Diagram (~15 FPS while open)
  // ---------------------------------------------------------------------------
  useEffect(() => {
    if (!vision.inspectorOpen || vision.activeTab !== 'brain') return;
    const canvas = flowCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = 352;
    const H = 216;
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }

    let phase = 0;

    const drawFlow = () => {
      phase = (phase + 1.4) % 24;
      const now = Date.now();
      const sSnap = miMindStream.getSnapshot();

      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = PAPER;
      ctx.fillRect(0, 0, W, H);

      // Column headers
      ctx.fillStyle = '#6c6876';
      ctx.font = '600 8px ui-monospace, SFMono-Regular, monospace';
      ctx.fillText('INPUTS', 8, 12);
      ctx.fillText('TIER B1 · 6 EXP', 88, 12);
      ctx.fillText('TIER B2 · 8 EXP', 178, 12);
      ctx.fillText('TOP-4 ACTIONS', 268, 12);

      // Col 1: 4 Live Inputs
      const unifiedActive = cortex.onnx.unified.status === 'ready';
      const inputs = [
        { label: unifiedActive ? 'Ears · G2' : 'Ears · 9.48M', key: 'ears' as const, y: 34, color: PLUM },
        { label: unifiedActive ? 'Eyes · G2' : 'Eyes · 9.48M', key: 'eyes' as const, y: 74, color: INDIGO },
        { label: '3D World', key: 'world' as const, y: 114, color: SAGE },
        { label: 'Drives', key: 'drives' as const, y: 154, color: ROSE },
      ];

      // Col 2: Tier B1 (6 experts)
      const b1Top = cortex.semanticEarsActiveExperts;
      const b1Probs = cortex.semanticEarsGateProbs;
      const b1Nodes = Array.from({ length: 6 }, (_, i) => ({
        idx: i,
        x: 92,
        y: 26 + i * 25,
        w: 64,
        h: 19,
        active: b1Top[0] === i || b1Top[1] === i,
        prob: b1Probs[i] ?? 1 / 6,
      }));

      // Col 3: Tier B2 (8 experts) + Tier B3 Episodic block
      const b2Top = cortex.worldCognitiveActiveExperts;
      const b2Probs = cortex.worldCognitiveGateProbs;
      const b2Nodes = Array.from({ length: 8 }, (_, i) => ({
        idx: i,
        x: 180,
        y: 22 + i * 17,
        w: 66,
        h: 14,
        active: b2Top[0] === i || b2Top[1] === i,
        prob: b2Probs[i] ?? 1 / 8,
      }));

      const b3Rect = { x: 176, y: 164, w: 74, h: 42 };
      const b3Recent =
        sSnap.episodicPulse && now - sSnap.episodicPulse.ts < 8000 ? sSnap.episodicPulse : null;

      // Col 4: Top-4 Actions
      const acts = brain.topActions4.slice(0, 4);

      // Draw animated dashed routing lines Col 1 -> active B1
      for (const inp of inputs) {
        const pulseWindow = inp.key === 'ears' || inp.key === 'eyes' ? 6000 : 2800;
        const firedRecently = now - sSnap.pulses[inp.key] < pulseWindow;
        const freshPulse = now - sSnap.pulses[inp.key] < 900;
        for (const n of b1Nodes) {
          if (!n.active) continue;
          ctx.save();
          ctx.strokeStyle = firedRecently ? inp.color : 'rgba(43, 38, 51, 0.16)';
          ctx.lineWidth = freshPulse ? 1.85 : firedRecently ? 1.35 : 0.8;
          ctx.setLineDash([4, 4]);
          ctx.lineDashOffset = -phase;
          ctx.beginPath();
          ctx.moveTo(74, inp.y + 11);
          ctx.lineTo(n.x, n.y + n.h * 0.5);
          ctx.stroke();
          ctx.restore();
        }
      }

      // Draw animated dashed routing lines active B1 -> active B2 & B3
      for (const n1 of b1Nodes) {
        if (!n1.active) continue;
        for (const n2 of b2Nodes) {
          if (!n2.active) continue;
          ctx.save();
          ctx.strokeStyle = INDIGO;
          ctx.lineWidth = 1.25;
          ctx.setLineDash([4, 4]);
          ctx.lineDashOffset = -phase;
          ctx.beginPath();
          ctx.moveTo(n1.x + n1.w, n1.y + n1.h * 0.5);
          ctx.lineTo(n2.x, n2.y + n2.h * 0.5);
          ctx.stroke();
          ctx.restore();
        }
        // Line to B3 Episodic
        ctx.save();
        ctx.strokeStyle = b3Recent ? ROSE : 'rgba(179, 75, 104, 0.28)';
        ctx.lineWidth = b3Recent ? 1.5 : 0.9;
        ctx.setLineDash([3, 4]);
        ctx.lineDashOffset = -phase;
        ctx.beginPath();
        ctx.moveTo(n1.x + n1.w, n1.y + n1.h * 0.5);
        ctx.lineTo(b3Rect.x, b3Rect.y + b3Rect.h * 0.5);
        ctx.stroke();
        ctx.restore();
      }

      // Draw animated dashed routing lines active B2 -> Col 4 Actions
      for (const n2 of b2Nodes) {
        if (!n2.active) continue;
        for (let ai = 0; ai < acts.length; ai++) {
          const ay = 36 + ai * 38;
          ctx.save();
          ctx.strokeStyle = ai === 0 ? ROSE : 'rgba(43, 38, 51, 0.22)';
          ctx.lineWidth = ai === 0 ? 1.5 : 0.85;
          ctx.setLineDash([4, 4]);
          ctx.lineDashOffset = -phase;
          ctx.beginPath();
          ctx.moveTo(n2.x + n2.w, n2.y + n2.h * 0.5);
          ctx.lineTo(266, ay + 12);
          ctx.stroke();
          ctx.restore();
        }
      }

      // Draw Col 1 Input Boxes
      for (const inp of inputs) {
        const pulseWindow = inp.key === 'ears' || inp.key === 'eyes' ? 6000 : 2800;
        const active = now - sSnap.pulses[inp.key] < pulseWindow;
        const freshGlance = inp.key === 'eyes' && now - sSnap.pulses.eyes < 900;
        ctx.fillStyle = freshGlance ? '#faedf1' : active ? '#ffffff' : '#f4efe6';
        ctx.strokeStyle = active ? inp.color : 'rgba(43, 38, 51, 0.28)';
        ctx.lineWidth = freshGlance ? 2.2 : active ? 1.6 : 1;
        ctx.beginPath();
        ctx.roundRect(6, inp.y, 68, 22, 5);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = active ? inp.color : INK;
        ctx.font = freshGlance
          ? '700 8.5px ui-monospace, SFMono-Regular, monospace'
          : '600 8.5px ui-monospace, SFMono-Regular, monospace';
        ctx.fillText(inp.label, 11, inp.y + 14);
      }

      // Draw subtle vertical linking bracket between Ears & Eyes when Unified 768d EmbeddingGemma 2 is active
      if (unifiedActive) {
        ctx.save();
        ctx.strokeStyle = PLUM;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(4, 45);
        ctx.lineTo(2, 45);
        ctx.lineTo(2, 85);
        ctx.lineTo(4, 85);
        ctx.stroke();
        ctx.restore();
      }

      // Draw Col 2 Tier B1 6 Experts
      for (const n of b1Nodes) {
        ctx.fillStyle = n.active ? '#eef1fa' : '#f4efe6';
        ctx.strokeStyle = n.active ? INDIGO : 'rgba(43, 38, 51, 0.2)';
        ctx.lineWidth = n.active ? 1.5 : 0.9;
        ctx.beginPath();
        ctx.roundRect(n.x, n.y, n.w, n.h, 4);
        ctx.fill();
        ctx.stroke();

        // Fill bar inside expert box
        ctx.fillStyle = n.active ? 'rgba(49, 52, 102, 0.16)' : 'rgba(43, 38, 51, 0.06)';
        ctx.fillRect(n.x + 1, n.y + 1, Math.max(2, (n.w - 2) * Math.min(1, n.prob * 2.2)), n.h - 2);

        ctx.fillStyle = n.active ? INDIGO : '#6c6876';
        ctx.font = n.active
          ? '700 8.5px ui-monospace, SFMono-Regular, monospace'
          : '500 8px ui-monospace, SFMono-Regular, monospace';
        ctx.fillText(`E${n.idx} ${Math.round(n.prob * 100)}%`, n.x + 6, n.y + 12.5);
      }

      // Draw Col 3 Tier B2 8 Experts
      for (const n of b2Nodes) {
        ctx.fillStyle = n.active ? '#f5edf4' : '#f4efe6';
        ctx.strokeStyle = n.active ? PLUM : 'rgba(43, 38, 51, 0.18)';
        ctx.lineWidth = n.active ? 1.4 : 0.8;
        ctx.beginPath();
        ctx.roundRect(n.x, n.y, n.w, n.h, 3);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = n.active ? 'rgba(90, 47, 82, 0.16)' : 'rgba(43, 38, 51, 0.05)';
        ctx.fillRect(n.x + 1, n.y + 1, Math.max(2, (n.w - 2) * Math.min(1, n.prob * 2.5)), n.h - 2);

        ctx.fillStyle = n.active ? PLUM : '#6c6876';
        ctx.font = n.active
          ? '700 8px ui-monospace, SFMono-Regular, monospace'
          : '500 7.5px ui-monospace, SFMono-Regular, monospace';
        ctx.fillText(`E${n.idx} ${Math.round(n.prob * 100)}%`, n.x + 6, n.y + 10);
      }

      // Draw Tier B3 Episodic Memory Node
      ctx.fillStyle = b3Recent ? '#faedf1' : '#f4efe6';
      ctx.strokeStyle = b3Recent ? ROSE : 'rgba(43, 38, 51, 0.28)';
      ctx.lineWidth = b3Recent ? 1.7 : 1;
      ctx.beginPath();
      ctx.roundRect(b3Rect.x, b3Rect.y, b3Rect.w, b3Rect.h, 6);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = b3Recent ? ROSE : INK;
      ctx.font = '700 8px ui-monospace, SFMono-Regular, monospace';
      ctx.fillText('Tier B3 Mem', b3Rect.x + 6, b3Rect.y + 13);
      ctx.font = '600 7.8px ui-monospace, SFMono-Regular, monospace';
      if (b3Recent) {
        const badge =
          b3Recent.kind === 'learned' ? '+Δw learned' : `recalled:`;
        ctx.fillStyle = ROSE;
        ctx.fillText(badge, b3Rect.x + 6, b3Rect.y + 25);
        const lbl =
          b3Recent.label.length > 11 ? `${b3Recent.label.slice(0, 10)}…` : b3Recent.label;
        ctx.fillStyle = INK;
        ctx.fillText(lbl, b3Rect.x + 6, b3Rect.y + 36);
      } else {
        ctx.fillStyle = '#6c6876';
        ctx.fillText(`steps ${cortex.episodicSteps}`, b3Rect.x + 6, b3Rect.y + 26);
        ctx.fillText(
          `aff ${cortex.episodicAffinity >= 0 ? '+' : ''}${cortex.episodicAffinity.toFixed(2)}`,
          b3Rect.x + 6,
          b3Rect.y + 36,
        );
      }

      // Draw Col 4 Top-4 Competing Candidate Action Bars
      for (let i = 0; i < acts.length; i++) {
        const act = acts[i];
        const ax = 266;
        const ay = 26 + i * 38;
        const aw = 80;
        const ah = 28;
        const pct = Math.round(act.prob * 100);

        ctx.fillStyle = i === 0 ? '#fffaf4' : '#f4efe6';
        ctx.strokeStyle = i === 0 ? ROSE : 'rgba(43, 38, 51, 0.22)';
        ctx.lineWidth = i === 0 ? 1.5 : 0.9;
        ctx.beginPath();
        ctx.roundRect(ax, ay, aw, ah, 5);
        ctx.fill();
        ctx.stroke();

        const shortAct = act.label.length > 11 ? `${act.label.slice(0, 10)}…` : act.label;
        ctx.fillStyle = INK;
        ctx.font = '600 8px ui-monospace, SFMono-Regular, monospace';
        ctx.fillText(shortAct, ax + 5, ay + 11);

        // Bar track + fill
        ctx.fillStyle = '#e5dfd3';
        ctx.fillRect(ax + 5, ay + 17, aw - 32, 5);
        ctx.fillStyle = i === 0 ? ROSE : INDIGO;
        ctx.fillRect(ax + 5, ay + 17, Math.max(2, (aw - 32) * Math.min(1, act.prob * 2.2)), 5);

        ctx.fillStyle = i === 0 ? ROSE : INDIGO;
        ctx.font = '700 8px ui-monospace, SFMono-Regular, monospace';
        ctx.fillText(`${pct}%`, ax + aw - 23, ay + 22);
      }
    };

    drawFlow();
    const id = window.setInterval(drawFlow, 66); // ~15 FPS only while Brain Flow tab is open
    return () => clearInterval(id);
  }, [
    vision.inspectorOpen,
    vision.activeTab,
    cortex.semanticEarsActiveExperts,
    cortex.semanticEarsGateProbs,
    cortex.worldCognitiveActiveExperts,
    cortex.worldCognitiveGateProbs,
    cortex.episodicSteps,
    cortex.episodicAffinity,
    cortex.onnx.unified.status,
    brain.topActions4,
  ]);

  // ---------------------------------------------------------------------------
  // TAB 2B: 2D Mood Compass (Warmth/Valence X vs Energy/Arousal Y + 12-pt Trail)
  // ---------------------------------------------------------------------------
  useEffect(() => {
    if (!vision.inspectorOpen || vision.activeTab !== 'brain') return;
    const canvas = compassCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = 148;
    const H = 120;
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = PAPER;
    ctx.fillRect(0, 0, W, H);

    const pad = 16;
    const cw = W - pad * 2;
    const ch = H - pad * 2;
    const midX = pad + cw * 0.5;
    const midY = pad + ch * 0.5;

    // Cross axes
    ctx.strokeStyle = 'rgba(43, 38, 51, 0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad, midY);
    ctx.lineTo(W - pad, midY);
    ctx.moveTo(midX, pad);
    ctx.lineTo(midX, H - pad);
    ctx.stroke();

    // Quadrant labels
    ctx.fillStyle = '#736f7d';
    ctx.font = '7.5px ui-monospace, SFMono-Regular, monospace';
    ctx.fillText('restless', pad + 2, pad + 8);
    ctx.fillText('joyful', W - pad - 28, pad + 8);
    ctx.fillText('wistful', pad + 2, H - pad - 3);
    ctx.fillText('cozy', W - pad - 20, H - pad - 3);

    const toPt = (valence: number, arousal: number) => ({
      x: pad + ((valence + 1) * 0.5) * cw,
      y: pad + (1 - arousal) * ch,
    });

    // 12-point fading ink trail
    const trail = stream.moodTrail;
    if (trail.length > 1) {
      for (let i = 1; i < trail.length; i++) {
        const p0 = toPt(trail[i - 1].valence, trail[i - 1].arousal);
        const p1 = toPt(trail[i].valence, trail[i].arousal);
        const alpha = 0.12 + (i / trail.length) * 0.55;
        ctx.strokeStyle = `rgba(179, 75, 104, ${alpha.toFixed(2)})`;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.lineTo(p1.x, p1.y);
        ctx.stroke();
      }
    }

    // Current live ink dot
    const cur = toPt(brain.affective4D.valence, brain.affective4D.arousal);
    ctx.fillStyle = 'rgba(179, 75, 104, 0.22)';
    ctx.beginPath();
    ctx.arc(cur.x, cur.y, 7, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = ROSE;
    ctx.strokeStyle = INK;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(cur.x, cur.y, 3.8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }, [
    vision.inspectorOpen,
    vision.activeTab,
    brain.affective4D.valence,
    brain.affective4D.arousal,
    stream.moodTrail,
  ]);

  if (!vision.inspectorOpen) return null;

  const affectionPct = Math.round(
    ((brain.drives.attachment * 0.55 + brain.drives.trust * 0.45) * 100),
  );
  const driveBars = [
    { label: 'Curiosity', pct: Math.round(brain.drives.curiosity * 100), color: INDIGO },
    { label: 'Affection', pct: affectionPct, color: ROSE },
    { label: 'Energy', pct: Math.round(brain.drives.energy * 100), color: '#805224' },
    { label: 'Shyness', pct: Math.round(brain.drives.shyness * 100), color: PLUM },
  ];

  const llmReady = cortex.onnx.llm.status === 'ready';

  return (
    <aside
      data-testid="inside-mis-head-panel"
      aria-label="Inside Mi's Head"
      className="fixed z-30 left-2 right-2 bottom-[74px] sm:left-auto sm:right-3 sm:top-[104px] sm:bottom-[86px] sm:w-[392px] max-h-[62vh] sm:max-h-none flex flex-col rounded-xl bg-[#faf6ef] border border-[#2b2633] shadow-[3px_3px_0_rgba(43,38,51,0.18)] overflow-hidden"
    >
      {/* Header: Title + 3D Focus Line Toggle + Close */}
      <div className="flex items-center justify-between gap-2 px-3 py-2.5 border-b border-[#2b2633]/18 bg-[#f4eee3]">
        <div className="flex items-center gap-1.5 min-w-0">
          <div className="w-6 h-6 rounded-md bg-[#2b2633] text-[#faf6ef] flex items-center justify-center shrink-0">
            <Brain className="w-3.5 h-3.5" />
          </div>
          <div className="min-w-0">
            <h2 className="text-xs font-semibold text-[#2b2633] leading-tight truncate">
              Inside Mi&apos;s Head
            </h2>
            <p className="font-sketch-mono text-[9.5px] text-[#5c5766] truncate">
              {vision.primaryFocus
                ? `focus: ${vision.primaryFocus.label} (${vision.primaryFocus.saliencePct}%)`
                : 'live 4-tier cognition'}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            role="switch"
            data-testid="toggle-3d-focus-line"
            aria-checked={vision.focusLineEnabled}
            onClick={() => miFirstPersonVision.setFocusLineEnabled(!vision.focusLineEnabled)}
            title="Show dashed 3D attention ray from Mi's eyes to her #1 focus target"
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-md border font-sketch-mono text-[9.5px] cursor-pointer transition-colors ${
              vision.focusLineEnabled
                ? 'bg-[#313466] text-[#faf6ef] border-[#2b2633]'
                : 'bg-[#faf6ef] text-[#2b2633] border-[#2b2633]/30 hover:bg-[#ebe4d7]'
            }`}
          >
            <Crosshair className="w-3 h-3 shrink-0" />
            <span>3D Focus Line</span>
          </button>

          <button
            type="button"
            aria-label="Close Inside Mi's Head"
            data-testid="close-mind-inspector-btn"
            onClick={() => miFirstPersonVision.setInspectorOpen(false)}
            className="p-1 rounded-md text-[#2b2633] hover:bg-[#e5ddd0] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* 3-Tab Switcher: Vision | Brain Flow | Thoughts */}
      <div
        role="tablist"
        aria-label="Inside Mi's Head tabs"
        className="grid grid-cols-3 gap-1 p-1.5 bg-[#f2ece0] border-b border-[#2b2633]/14"
      >
        {(
          [
            ['vision', 'Vision', Eye],
            ['brain', 'Brain Flow', Activity],
            ['thoughts', 'Thoughts', MessageSquareHeart],
          ] as Array<[MindInspectorTab, string, typeof Eye]>
        ).map(([id, label, Icon]) => {
          const active = vision.activeTab === id;
          return (
            <button
              key={id}
              type="button"
              role="tab"
              data-testid={`head-tab-${id}`}
              aria-selected={active}
              onClick={() => miFirstPersonVision.setActiveTab(id)}
              className={`py-1.5 px-2 rounded-lg font-sketch-mono text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer transition-colors ${
                active
                  ? 'bg-[#2b2633] text-[#faf6ef]'
                  : 'text-[#3b3545] hover:bg-[#faf6ef]'
              }`}
            >
              <Icon className="w-3.5 h-3.5 shrink-0" />
              <span>{label}</span>
            </button>
          );
        })}
      </div>

      {/* Scrollable Tab Body */}
      <div className="flex-1 overflow-y-auto sketch-scroll p-3 space-y-3">
        {/* ================================================================= */}
        {/* TAB 1: VISION (Perceptual Understanding Canvas + CLIP + 360 Radar) */}
        {/* ================================================================= */}
        {vision.activeTab === 'vision' && (
          <div data-testid="head-panel-vision" className="space-y-3">
            {/* 3-Mode Toggle Pill */}
            <div className="flex items-center justify-between gap-2">
              <div
                role="group"
                aria-label="First-person vision display mode"
                className="inline-flex rounded-lg border border-[#2b2633]/25 bg-[#f2ece0] p-0.5"
              >
                {(
                  [
                    ['understood', 'Understood'],
                    ['minds_eye', "Mind's Eye"],
                    ['raw', 'Raw POV'],
                  ] as Array<[VisionMode, string]>
                ).map(([m, lbl]) => (
                  <button
                    key={m}
                    type="button"
                    data-testid={`vision-mode-${m}`}
                    aria-pressed={visionMode === m}
                    onClick={() => setVisionMode(m)}
                    className={`px-2.5 py-1 rounded-md font-sketch-mono text-[10px] font-medium cursor-pointer transition-colors ${
                      visionMode === m
                        ? 'bg-[#313466] text-[#faf6ef]'
                        : 'text-[#3b3545] hover:bg-[#faf6ef]'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>

              <button
                type="button"
                data-testid="glance-now-btn"
                disabled={vision.isGlancing}
                onClick={() => miFirstPersonVision.requestImmediateGlance('manual')}
                className="px-2.5 py-1 rounded-lg bg-[#2b2633] text-[#faf6ef] hover:bg-[#313466] disabled:opacity-50 font-sketch-mono text-[10px] inline-flex items-center gap-1 cursor-pointer shrink-0"
              >
                <RefreshCw
                  className={`w-3 h-3 ${vision.isGlancing ? 'animate-spin' : ''}`}
                />
                <span>Glance Now</span>
              </button>
            </div>

            {/* Clean 224x224 Scaled First-Person Perceptual Canvas */}
            <div className="flex justify-center">
              <canvas
                ref={povCanvasRef}
                data-testid="first-person-vision-canvas"
                width={280}
                height={280}
                className="w-full max-w-[280px] aspect-square rounded-lg border border-[#2b2633]/35 bg-[#faf6ef]"
              />
            </div>

            {/* Teach Mi What She Sees (Wired to Native Slot 2 EmbeddingGemma 2 · 768d) */}
            <div
              data-testid="teach-mi-vision-card"
              className="p-2.5 rounded-lg bg-[#fffdf9] border border-[#2b2633]/22 space-y-2"
            >
              <div className="flex items-center justify-between gap-2 font-sketch-mono text-[9.5px]">
                <span className="inline-flex items-center gap-1 font-semibold text-[#2b2633] uppercase tracking-wide">
                  <Tag className="w-3 h-3 text-[#313466] shrink-0" />
                  <span>Teach Mi What She Sees</span>
                </span>
                <span className="text-[#5a2f52] tabular-nums truncate">
                  {vision.clipInterpretations[0]
                    ? `${vision.clipInterpretations[0].label} · ${Math.round(vision.clipInterpretations[0].score * 100)}%`
                    : 'EmbeddingGemma 2 · 768d'}
                </span>
              </div>

              <input
                type="text"
                data-testid="teach-mi-vision-input"
                aria-label="Teach Mi what she sees"
                value={teachLabel}
                onChange={(e) => setTeachLabel(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && teachLabel.trim()) {
                    e.preventDefault();
                    void handleTeachCurrentView();
                  }
                }}
                placeholder="what is this? e.g. my cat, butterfly, lantern"
                maxLength={32}
                className="w-full px-2.5 py-1.5 rounded-md bg-white border border-[#2b2633]/30 font-sketch-mono text-[10.5px] text-[#2b2633] placeholder:text-[#86828e] focus:outline-none focus:border-[#313466]"
              />

              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  data-testid="teach-current-view-btn"
                  disabled={!teachLabel.trim() || teachingTarget !== null}
                  onClick={() => void handleTeachCurrentView()}
                  className="px-2 py-1.5 rounded-md bg-[#2b2633] text-[#faf6ef] hover:bg-[#313466] disabled:opacity-40 font-sketch-mono text-[9.5px] font-medium inline-flex items-center justify-center gap-1 cursor-pointer"
                >
                  <Eye className="w-3 h-3 shrink-0" />
                  <span>{teachingTarget === 'view' ? 'Saving...' : 'Teach Current View'}</span>
                </button>
                <button
                  type="button"
                  data-testid="teach-easel-sketch-btn"
                  disabled={!teachLabel.trim() || teachingTarget !== null}
                  onClick={() => void handleTeachEaselSketch()}
                  className="px-2 py-1.5 rounded-md bg-[#faf6ef] text-[#2b2633] hover:bg-[#ebe4d6] disabled:opacity-40 border border-[#2b2633]/30 font-sketch-mono text-[9.5px] font-medium inline-flex items-center justify-center gap-1 cursor-pointer"
                >
                  <PenTool className="w-3 h-3 shrink-0 text-[#313466]" />
                  <span>{teachingTarget === 'easel' ? 'Saving...' : 'Teach Easel Sketch'}</span>
                </button>
              </div>

              {teachFeedback && (
                <div
                  data-testid="teach-mi-vision-feedback"
                  className="font-sketch-mono text-[9px] text-[#2d5e43]"
                >
                  {teachFeedback}
                </div>
              )}

              {/* Taught Concepts Chips with inline delete */}
              <div className="pt-1.5 border-t border-[#2b2633]/12 space-y-1">
                <div className="flex items-center justify-between font-sketch-mono text-[9px] text-[#6c6876]">
                  <span>Taught Concepts</span>
                  <span className="tabular-nums">{cortex.visionTaughtDoodles.length}</span>
                </div>
                {cortex.visionTaughtDoodles.length === 0 ? (
                  <p className="font-sketch-mono text-[9px] text-[#7c7886] italic">
                    none taught yet — name what Mi sees or sketches above.
                  </p>
                ) : (
                  <div
                    data-testid="taught-concepts-list"
                    className="flex flex-wrap gap-1.5"
                  >
                    {cortex.visionTaughtDoodles.map((item) => (
                      <span
                        key={item.id}
                        data-testid={`taught-chip-${item.label}`}
                        className="inline-flex items-center gap-1 pl-2 pr-1 py-0.5 rounded-md bg-[#faf6ef] border border-[#2b2633]/25 font-sketch-mono text-[9.5px] text-[#2b2633]"
                      >
                        <span className="truncate max-w-[120px]">{item.label}</span>
                        <button
                          type="button"
                          data-testid={`delete-taught-chip-${item.label}`}
                          aria-label={`Delete taught concept ${item.label}`}
                          onClick={() => miCortexRuntime.deleteTaughtDoodle(item.id)}
                          className="w-4 h-4 rounded hover:bg-[#faedf1] hover:text-[#b34b68] text-[#7c7886] inline-flex items-center justify-center cursor-pointer"
                          title={`Remove "${item.label}"`}
                        >
                          ×
                        </button>
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* CLIP Top-3 Visual Interpretations */}
            <div
              data-testid="clip-top3-card"
              className="p-2.5 rounded-lg bg-[#fffdf9] border border-[#2b2633]/18 space-y-1.5"
            >
              <div className="flex items-center justify-between gap-2 font-sketch-mono text-[9.5px]">
                <span className="font-semibold text-[#2b2633] uppercase tracking-wide">
                  Visual Interpretation (Top-3)
                </span>
                <span className="text-[#6c6876] tabular-nums">
                  {vision.lastClipBackend}
                  {vision.lastClipLatencyMs > 0 ? ` · ${vision.lastClipLatencyMs}ms` : ''}
                </span>
              </div>

              {vision.clipInterpretations.length === 0 ? (
                <p className="font-sketch-mono text-[10px] text-[#6c6876]">
                  Tap &ldquo;Glance Now&rdquo; to score what Mi sees straight ahead.
                </p>
              ) : (
                <div className="space-y-1.5">
                  {vision.clipInterpretations.slice(0, 3).map((item, idx) => {
                    const pct = Math.round(item.score * 100);
                    return (
                      <div key={`${item.label}_${idx}`} className="space-y-0.5">
                        <div className="flex items-center justify-between gap-1.5 font-sketch-mono text-[10px]">
                          <div className="flex items-center gap-1.5 min-w-0">
                            <span className="text-[#2b2633] font-medium truncate">
                              {item.label}
                            </span>
                            {item.isUserTaught && (
                              <span className="px-1.5 py-0.2 rounded bg-[#faedf1] text-[#b34b68] border border-[#b34b68]/35 text-[8.5px] font-semibold shrink-0">
                                taught
                              </span>
                            )}
                          </div>
                          <span className="tabular-nums text-[#313466] font-semibold shrink-0">
                            {pct}%
                          </span>
                        </div>
                        <div className="h-1.5 w-full rounded-full bg-[#e8e1d5] overflow-hidden">
                          <div
                            className="h-full rounded-full transition-all duration-200"
                            style={{
                              width: `${Math.max(4, pct)}%`,
                              backgroundColor: item.isUserTaught
                                ? ROSE
                                : idx === 0
                                  ? INDIGO
                                  : '#6c6876',
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Compact 360° Egocentric Radar */}
            <div
              data-testid="egocentric-radar-card"
              className="p-2.5 rounded-lg bg-[#fffdf9] border border-[#2b2633]/18 flex items-center gap-3"
            >
              <canvas
                ref={radarCanvasRef}
                data-testid="egocentric-radar-canvas"
                width={156}
                height={156}
                className="w-[132px] h-[132px] rounded-lg border border-[#2b2633]/20 bg-[#faf6ef] shrink-0"
              />
              <div className="min-w-0 space-y-1.5 font-sketch-mono text-[9.5px]">
                <div className="font-semibold text-[#2b2633]">
                  360° Egocentric Radar
                </div>
                <p className="text-[#5c5766] leading-snug">
                  ▲ faces Mi&apos;s gaze · 72° FOV cone · rings at 1m, 3m, 6m (shows objects behind her too).
                </p>
                {vision.primaryFocus && (
                  <div className="px-2 py-1 rounded bg-[#faedf1] border border-[#b34b68]/30 text-[#2b2633]">
                    <div className="font-semibold text-[#b34b68] truncate">
                      #1 {vision.primaryFocus.label}
                    </div>
                    <div className="text-[9px] text-[#5c5766] tabular-nums">
                      {vision.primaryFocus.distance.toFixed(1)}m · {vision.primaryFocus.relativeDir}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* ================================================================= */}
        {/* TAB 2: BRAIN FLOW (4-Tier 9.2M MoE Schematic + 2D Mood Compass)   */}
        {/* ================================================================= */}
        {vision.activeTab === 'brain' && (() => {
          const unifiedReady = cortex.onnx.unified.status === 'ready';
          const surpriseSamples = activeInf.history;
          const sparkW = 190;
          const sparkH = 44;
          const sparkPadX = 4;
          const sparkPadY = 4;
          const sparkInnerW = sparkW - sparkPadX * 2;
          const sparkInnerH = sparkH - sparkPadY * 2;
          const thresholdY =
            sparkPadY + (1 - SURPRISE_INVESTIGATE_THRESHOLD / 100) * sparkInnerH;
          const sparkPoints = surpriseSamples
            .map((s, i) => {
              const x =
                surpriseSamples.length <= 1
                  ? sparkPadX + sparkInnerW
                  : sparkPadX + (i / (surpriseSamples.length - 1)) * sparkInnerW;
              const y = sparkPadY + (1 - Math.max(0, Math.min(100, s.surprisePct)) / 100) * sparkInnerH;
              return `${x.toFixed(1)},${y.toFixed(1)}`;
            })
            .join(' ');
          const lastSample = surpriseSamples[surpriseSamples.length - 1] ?? null;
          const lastX = sparkPadX + sparkInnerW;
          const lastY = lastSample
            ? sparkPadY + (1 - Math.max(0, Math.min(100, lastSample.surprisePct)) / 100) * sparkInnerH
            : sparkPadY + sparkInnerH;
          const surpriseTone =
            activeInf.currentStatus === 'surprised'
              ? { bar: '#a14328', badge: 'bg-[#fdf0e8] text-[#a14328] border-[#a14328]/35' }
              : activeInf.currentStatus === 'curious'
                ? { bar: INDIGO, badge: 'bg-[#eef1fa] text-[#313466] border-[#313466]/30' }
                : { bar: SAGE, badge: 'bg-[#ebf5ef] text-[#2d5e43] border-[#2d5e43]/30' };

          return (
          <div data-testid="head-panel-brain" className="space-y-3">
            <div className="p-2 rounded-lg bg-[#fffdf9] border border-[#2b2633]/18 space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-1 font-sketch-mono text-[9.5px]">
                <span className="font-semibold text-[#2b2633]">
                  Live 4-Tier MoE Routing (~{(cortex.totalHybridParams / 1_000_000).toFixed(2)}M)
                </span>
                <span className="text-[#313466] tabular-nums">
                  B1[E{cortex.semanticEarsActiveExperts[0]},E{cortex.semanticEarsActiveExperts[1]}] · B2[E{cortex.worldCognitiveActiveExperts[0]},E{cortex.worldCognitiveActiveExperts[1]}]
                </span>
              </div>

              {unifiedReady && (
                <div
                  data-testid="unified-senses-pill"
                  className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-[#f5edf4] border border-[#5a2f52]/35 font-sketch-mono text-[9px] font-semibold text-[#5a2f52]"
                >
                  <span>Ears ⇄ Eyes</span>
                  <span>·</span>
                  <span>Unified 768d · EmbeddingGemma 2</span>
                </div>
              )}

              <canvas
                ref={flowCanvasRef}
                data-testid="brain-flow-canvas"
                width={352}
                height={216}
                className="w-full h-auto rounded-md border border-[#2b2633]/18 bg-[#faf6ef]"
              />
              <div
                data-testid="ears-live-caption"
                className="flex items-center justify-between gap-2 px-2 py-1 rounded bg-[#faf6ef] border border-[#2b2633]/14 font-sketch-mono text-[9px] text-[#313466]"
              >
                <span className="truncate">
                  {unifiedReady ? 'Unified 768d · G2' : 'Ears · 9.48M'} · {stream.earsCaption}
                </span>
                <span className="shrink-0 text-[#6c6876] tabular-nums">
                  {vision.lastClipAt ? `Eyes · ${vision.lastClipLatencyMs}ms` : 'Eyes · live'}
                </span>
              </div>

              <SmoothNeuralWaveformCard />

              {unifiedReady && cortex.onnx.lastCrossModalMatches.length > 0 && (
                <div
                  data-testid="cross-modal-recall-strip"
                  className="px-2 py-1.5 rounded bg-[#f8f3f7] border border-[#5a2f52]/25 space-y-1 font-sketch-mono text-[8.8px]"
                >
                  <div className="font-semibold text-[#5a2f52]">
                    Cross-Modal Visual → Memory Recall
                  </div>
                  {cortex.onnx.lastCrossModalMatches.slice(0, 2).map((m) => (
                    <div
                      key={m.id}
                      className="flex items-center justify-between gap-2 text-[#2b2633]"
                    >
                      <span className="truncate">
                        [{m.kind}] {m.text}
                      </span>
                      <span className="shrink-0 tabular-nums text-[#5a2f52] font-semibold">
                        {Math.round(m.similarity * 100)}%
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Active Inference · Live Surprise Meter & 20-Sample Sparkline */}
            <div
              data-testid="active-inference-surprise-card"
              className="p-2.5 rounded-lg bg-[#fffdf9] border border-[#2b2633]/18 space-y-2"
            >
              <div className="flex items-center justify-between gap-2 font-sketch-mono text-[9.5px]">
                <span className="font-semibold text-[#2b2633]">
                  Surprise Meter · Active Inference
                </span>
                <div className="flex items-center gap-1.5 shrink-0">
                  <span
                    data-testid="surprise-meter-pct"
                    className="font-bold tabular-nums text-[#2b2633]"
                  >
                    {activeInf.currentSurprisePct}%
                  </span>
                  <span
                    className={`px-1.5 py-0.2 rounded border text-[8.5px] font-semibold capitalize ${surpriseTone.badge}`}
                  >
                    {activeInf.currentStatus}
                  </span>
                </div>
              </div>

              {/* 0-100% Live Bar */}
              <div className="h-1.5 w-full rounded-full bg-[#e8e1d5] overflow-hidden">
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{
                    width: `${Math.max(3, activeInf.currentSurprisePct)}%`,
                    backgroundColor: surpriseTone.bar,
                  }}
                />
              </div>

              <div className="flex items-center gap-2.5">
                {/* 20-Sample Rolling SVG Sparkline */}
                <svg
                  data-testid="surprise-sparkline-svg"
                  viewBox={`0 0 ${sparkW} ${sparkH}`}
                  width={sparkW}
                  height={sparkH}
                  role="img"
                  aria-label={`Surprise history sparkline, latest ${activeInf.currentSurprisePct}%`}
                  className="w-[172px] h-[44px] rounded border border-[#2b2633]/16 bg-[#faf6ef] shrink-0"
                >
                  {/* 42% epistemic investigation threshold line */}
                  <line
                    x1={sparkPadX}
                    y1={thresholdY}
                    x2={sparkW - sparkPadX}
                    y2={thresholdY}
                    stroke="rgba(161, 67, 40, 0.35)"
                    strokeWidth="1"
                    strokeDasharray="3 3"
                  />
                  {surpriseSamples.length > 1 ? (
                    <polyline
                      fill="none"
                      stroke={INK}
                      strokeWidth="1.5"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      points={sparkPoints}
                    />
                  ) : (
                    <line
                      x1={sparkPadX}
                      y1={sparkH - sparkPadY}
                      x2={sparkW - sparkPadX}
                      y2={sparkH - sparkPadY}
                      stroke="rgba(43, 38, 51, 0.2)"
                      strokeWidth="1"
                    />
                  )}
                  {lastSample && (
                    <circle
                      cx={lastX}
                      cy={lastY}
                      r="3"
                      fill={surpriseTone.bar}
                      stroke={PAPER}
                      strokeWidth="1"
                    />
                  )}
                </svg>

                {/* Active Target Expectation Status */}
                <div className="min-w-0 flex-1 font-sketch-mono text-[8.8px] text-[#4c4757] space-y-0.5 leading-snug">
                  <div className="text-[#2b2633] font-semibold truncate">
                    Target: {activeInf.currentTargetLabel}
                  </div>
                  <div className="truncate">
                    {activeInf.lastObservedAt === 0
                      ? 'Awaiting first visual glance'
                      : activeInf.currentIsUnseen
                        ? 'Unseen — building world prior'
                        : activeInf.lastSeenLabel
                          ? `Saw: ${activeInf.lastSeenLabel}`
                          : 'Matching expected world prior'}
                  </div>
                  <div className="text-[#6c6876] tabular-nums">
                    {activeInf.learnedTargetCount}{' '}
                    {activeInf.learnedTargetCount === 1 ? 'target' : 'targets'} learned ·{' '}
                    {surpriseSamples.length}/20 pts
                  </div>
                </div>
              </div>
            </div>

            {/* 2D Mood Compass + Core Drives */}
            <div className="p-2.5 rounded-lg bg-[#fffdf9] border border-[#2b2633]/18 grid grid-cols-1 sm:grid-cols-2 gap-3 items-center">
              <div className="space-y-1">
                <div className="flex items-center justify-between font-sketch-mono text-[9.5px]">
                  <span className="font-semibold text-[#2b2633]">2D Mood Compass</span>
                  <span className="text-[#b34b68] capitalize">
                    {brain.dominantEmotion.replace(/_/g, ' ')}
                  </span>
                </div>
                <canvas
                  ref={compassCanvasRef}
                  data-testid="mood-compass-canvas"
                  width={148}
                  height={120}
                  className="w-full max-w-[164px] h-auto rounded-md border border-[#2b2633]/18 bg-[#faf6ef]"
                />
                <div className="font-sketch-mono text-[8.5px] text-[#6c6876] tabular-nums">
                  Warmth {brain.affective4D.valence >= 0 ? '+' : ''}
                  {brain.affective4D.valence.toFixed(2)} · Energy{' '}
                  {brain.affective4D.arousal.toFixed(2)}
                </div>
              </div>

              <div className="space-y-2">
                <div className="font-sketch-mono text-[9.5px] font-semibold text-[#2b2633]">
                  Live Internal Drives
                </div>
                {driveBars.map((d) => (
                  <div key={d.label} className="space-y-0.5">
                    <div className="flex items-center justify-between font-sketch-mono text-[9.5px]">
                      <span className="text-[#3b3545]">{d.label}</span>
                      <span className="tabular-nums font-semibold text-[#2b2633]">
                        {d.pct}%
                      </span>
                    </div>
                    <div className="h-1.5 w-full rounded-full bg-[#e8e1d5] overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-200"
                        style={{ width: `${Math.max(4, d.pct)}%`, backgroundColor: d.color }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
          );
        })()}

        {/* ================================================================= */}
        {/* TAB 3: THOUGHTS (Grounded Inner Monologue + Opt-In LLM Reflection)*/}
        {/* ================================================================= */}
        {vision.activeTab === 'thoughts' && (
          <div data-testid="head-panel-thoughts" className="space-y-2.5">
            {/* Opt-in Deep Inner Reflection (LLM) Toggle */}
            <div className="p-2.5 rounded-lg bg-[#fffdf9] border border-[#2b2633]/18 flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="flex items-center gap-1 text-[11px] font-semibold text-[#2b2633]">
                  <Sparkles className="w-3.5 h-3.5 text-[#5a2f52] shrink-0" />
                  <span>Deep Inner Reflection (LLM)</span>
                </div>
                <p className="font-sketch-mono text-[9px] text-[#6c6876] leading-snug">
                  {llmReady
                    ? 'Appends a 1-sentence grounded thought ~25s after notable events.'
                    : 'Requires a downloaded Offline Voice LLM in Settings → Mind.'}
                </p>
              </div>
              <button
                type="button"
                role="switch"
                data-testid="toggle-deep-reflection"
                aria-checked={stream.deepReflectionEnabled}
                onClick={() =>
                  miMindStream.setDeepReflectionEnabled(!stream.deepReflectionEnabled)
                }
                className={`px-2.5 py-1 rounded-md border border-[#2b2633] font-sketch-mono text-[10px] shrink-0 cursor-pointer ${
                  stream.deepReflectionEnabled
                    ? 'bg-[#5a2f52] text-[#faf6ef]'
                    : 'bg-[#ebe4d7] text-[#2b2633]'
                }`}
              >
                {stream.deepReflectionEnabled ? 'On' : 'Off'}
              </button>
            </div>

            {/* Scrollable Timestamped Real Cognitive Event Stream (last 40) */}
            <div
              data-testid="grounded-thoughts-stream"
              className="space-y-1.5"
            >
              {stream.thoughts.length === 0 ? (
                <p className="font-sketch-mono text-[10px] text-[#6c6876] italic p-2">
                  Listening to the quiet clearing...
                </p>
              ) : (
                [...stream.thoughts].reverse().map((entry) => {
                  const st = TAG_STYLE[entry.tag];
                  return (
                    <div
                      key={entry.id}
                      className={`px-2.5 py-2 rounded-lg border text-[10.5px] leading-snug ${
                        entry.isLlmReflection
                          ? 'bg-[#f8f1f6] border-[#5a2f52]/35'
                          : 'bg-[#fffdf9] border-[#2b2633]/14'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1.5 mb-0.5">
                        <span
                          className="px-1.5 py-0.2 rounded border font-sketch-mono text-[8.5px] font-bold"
                          style={{
                            backgroundColor: st.bg,
                            color: st.text,
                            borderColor: st.border,
                          }}
                        >
                          [{entry.tag}]
                        </span>
                        <span className="font-sketch-mono text-[8.5px] text-[#736f7d] tabular-nums">
                          {entry.detail ? `${entry.detail} · ` : ''}
                          {formatClock(entry.ts)}
                        </span>
                      </div>
                      <p className="font-sketch-mono text-[10px] text-[#2b2633]">
                        {entry.text}
                      </p>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}

/**
 * Smooth 60 FPS Continuous Dual Neural Waveform (`Ears` + `Eyes`) inside `Brain Flow`:
 * - Uses exponential smoothing (`0.88 * prev + 0.12 * target`) so Ears & Eyes never hiccup or drop flat.
 * - Shows a subtle living baseline whenever Slot 2 (or Mi's built-in 9.48M cortex) is active,
 *   spiking cleanly on real text/vision embedding pulses with live `ms` latency & `pkt/s`.
 */
function SmoothNeuralWaveformCard() {
  const nativeSenses = useNativeSensesSnapshot();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hud, setHud] = useState(() => miNativeSenses.getLaneTelemetry());

  // Lightweight 350ms HUD telemetry refresh (never calls setState inside requestAnimationFrame)
  useEffect(() => {
    const refresh = () => setHud(miNativeSenses.getLaneTelemetry());
    refresh();
    const id = window.setInterval(refresh, 350);
    return () => window.clearInterval(id);
  }, []);

  // 60 FPS canvas waveform loop (active ONLY while Brain Flow tab is mounted & visible)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = 352;
    const H = 86;
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }

    const SAMPLES = 96;
    const earsRing = new Float32Array(SAMPLES).fill(0.14);
    const eyesRing = new Float32Array(SAMPLES).fill(0.14);
    let earsLevel = 0.14;
    let eyesLevel = 0.14;
    let rafId = 0;
    let lastSampleAt = 0;

    const render = (ts: number) => {
      const now = Date.now();
      const sSnap = miMindStream.getSnapshot();
      const laneTel = miNativeSenses.getLaneTelemetry();
      const slot2Connected = miNativeSenses.isReady();
      const liveEyesOn = miNativeSenses.isLiveEyesEnabled();
      const connected = slot2Connected || true; // Built-in 9.48M local cortex is always alive

      const earsPulseAt = Math.max(laneTel.earsLastPulseAt, sSnap.pulses.ears || 0);
      const eyesPulseAt = Math.max(laneTel.eyesLastPulseAt, sSnap.pulses.eyes || 0);

      const earsTarget = computeNeuralLaneTarget({
        connected,
        nowMs: now,
        lastPulseAt: earsPulseAt,
        phaseRad: ts * 0.0042,
      });
      const eyesTarget = computeNeuralLaneTarget({
        connected: slot2Connected ? liveEyesOn : true,
        nowMs: now,
        lastPulseAt: eyesPulseAt,
        phaseRad: ts * 0.0036 + 1.9,
      });

      earsLevel = smoothWaveformLevel(earsLevel, earsTarget);
      eyesLevel = smoothWaveformLevel(eyesLevel, eyesTarget);

      // Push ring buffer at ~30 Hz for crisp horizontal sweep speed while drawing smoothly at 60 FPS
      if (ts - lastSampleAt >= 32) {
        lastSampleAt = ts;
        earsRing.copyWithin(0, 1);
        earsRing[SAMPLES - 1] = earsLevel;
        eyesRing.copyWithin(0, 1);
        eyesRing[SAMPLES - 1] = eyesLevel;
      }

      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = PAPER;
      ctx.fillRect(0, 0, W, H);

      // Subtle paper reference gridlines
      ctx.save();
      ctx.strokeStyle = 'rgba(43, 38, 51, 0.10)';
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 3]);
      for (const yLine of [22, 43, 64]) {
        ctx.beginPath();
        ctx.moveTo(0, yLine);
        ctx.lineTo(W, yLine);
        ctx.stroke();
      }
      ctx.restore();

      const drawLane = (
        ring: Float32Array,
        topY: number,
        laneH: number,
        stroke: string,
        fill: string,
      ) => {
        const baseY = topY + laneH;
        const stepX = W / (SAMPLES - 1);

        ctx.beginPath();
        for (let i = 0; i < SAMPLES; i++) {
          const x = i * stepX;
          const y = baseY - ring[i] * (laneH - 4);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }

        // Soft shaded fill beneath curve
        ctx.save();
        ctx.lineTo(W, baseY);
        ctx.lineTo(0, baseY);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.restore();

        // Crisp ink stroke
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.6;
        ctx.lineJoin = 'round';
        ctx.stroke();
      };

      // Top lane: Ears (Plum), Bottom lane: Eyes (Indigo)
      drawLane(earsRing, 4, 36, PLUM, 'rgba(90, 47, 82, 0.12)');
      drawLane(eyesRing, 46, 36, INDIGO, 'rgba(49, 52, 102, 0.12)');

      // Crisp corner labels inside canvas
      ctx.font = '600 8px ui-monospace, SFMono-Regular, monospace';
      ctx.fillStyle = PLUM;
      ctx.fillText('EARS', 6, 13);
      ctx.fillStyle = INDIGO;
      ctx.fillText('EYES', 6, 55);

      rafId = window.requestAnimationFrame(render);
    };

    rafId = window.requestAnimationFrame(render);
    return () => window.cancelAnimationFrame(rafId);
  }, []);

  const slot2Ready = nativeSenses.status === 'ready';

  return (
    <div
      data-testid="neural-waveform-card"
      className="p-2 rounded-md bg-[#faf6ef] border border-[#2b2633]/16 space-y-1.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-1.5 font-sketch-mono text-[8.8px]">
        <span
          data-testid="ears-telemetry-readout"
          className="inline-flex items-center gap-1 text-[#5a2f52] font-semibold tabular-nums"
        >
          <span className="w-1.5 h-1.5 rounded-full bg-[#5a2f52]" />
          <span>
            Ears: {hud.earsLatencyMs > 0 ? `${hud.earsLatencyMs}ms` : slot2Ready ? 'live' : 'local'} ·{' '}
            {hud.earsPacketsPerSec.toFixed(1)} pkt/s
          </span>
        </span>
        <span
          data-testid="eyes-telemetry-readout"
          className="inline-flex items-center gap-1 text-[#313466] font-semibold tabular-nums"
        >
          <span className="w-1.5 h-1.5 rounded-full bg-[#313466]" />
          <span>
            Eyes: {hud.eyesLatencyMs > 0 ? `${hud.eyesLatencyMs}ms` : slot2Ready ? (nativeSenses.liveEyesEnabled ? '2.5s' : 'paused') : 'local'} ·{' '}
            {hud.eyesPacketsPerSec.toFixed(1)} pkt/s
          </span>
        </span>
      </div>

      <canvas
        ref={canvasRef}
        data-testid="neural-waveform-canvas"
        width={352}
        height={86}
        className="w-full h-[86px] rounded border border-[#2b2633]/14 bg-[#faf6ef] block"
      />
    </div>
  );
}

