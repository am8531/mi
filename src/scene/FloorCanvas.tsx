import { useEffect, useMemo, useRef } from 'react';
import { ThreeEvent } from '@react-three/fiber';
import * as THREE from 'three';
import type { DrawOperation } from '../types';
import { worldStore, useWorldStore, type CanvasBridge } from '../store/worldStore';
import {
  buildOperationPaths,
  drawInkStroke,
  drawInkText,
  drawStampGrid,
  drawStampHangman,
  drawStampStar,
  eraseInkRegion,
  exportCanvasWithCoordGrid,
} from '../utils/inkEngine';
import { buildFloorScanSequence } from '../utils/organicMotion';
import { soundEngine } from '../audio/soundEngine';
import { miBrainRuntime } from '../brain/miBrainRuntime';
import { miCortexRuntime } from '../brain/miCortexRuntime';
import { ESPRESSO_INK } from './StudioMaterials';
import {
  computeInkStrokeCentroidNormalized,
  computeRasterInkCentroidNormalized,
  hasActiveCanvasInk,
  mapFloorCanvasNormalizedToWorld,
} from './gazeAndFocusMath';

const CANVAS_SIZE = 1024;
const WORLD_SIZE = 5.0;
const CENTER_Z = 2.35;

/**
 * Seamless direct-on-floor ink drawing surface (zero rug, zero brass weights).
 * Tic-tac-toe grids and doodles appear drawn straight onto the stark white paper ground!
 */
export function FloorCanvas() {
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeCanvas = useWorldStore((s) => s.activeCanvas);

  const isDrawingRef = useRef(false);
  const strokePointsRef = useRef<[number, number][]>([]);
  const recentUserStrokesRef = useRef<[number, number][][]>([]);
  const lastStampRef = useRef<'grid' | 'hangman' | 'star' | 'blank' | null>(null);
  const undoStackRef = useRef<ImageData[]>([]);
  const dirtyUploadTimerRef = useRef<number | null>(null);
  const hasInkPixelsRef = useRef(false);
  const inkCentroidWorldRef = useRef<[number, number, number] | null>(null);
  const lastUserDrawAtRef = useRef<number>(0);

  const { canvas, ctx, texture } = useMemo(() => {
    const c = document.createElement('canvas');
    c.width = CANVAS_SIZE;
    c.height = CANVAS_SIZE;
    const context = c.getContext('2d', { willReadFrequently: true })!;
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    tex.needsUpdate = true;
    return { canvas: c, ctx: context, texture: tex };
  }, []);

  const scheduleTextureUpload = () => {
    texture.needsUpdate = true;
    if (dirtyUploadTimerRef.current !== null) {
      clearTimeout(dirtyUploadTimerRef.current);
    }
    dirtyUploadTimerRef.current = window.setTimeout(() => {
      dirtyUploadTimerRef.current = null;
      texture.needsUpdate = true;
    }, 30);
  };

  const pushUndo = () => {
    try {
      const snap = ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE);
      undoStackRef.current.push(snap);
      if (undoStackRef.current.length > 15) {
        undoStackRef.current.shift();
      }
    } catch {
      /* ignore */
    }
  };

  const recomputeInkMetrics = () => {
    const strokeCentroid = computeInkStrokeCentroidNormalized(recentUserStrokesRef.current);
    let rasterInfo: { centroid: [number, number]; inkSamples: number } | null = null;
    try {
      const img = ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE);
      rasterInfo = computeRasterInkCentroidNormalized(img.data, CANVAS_SIZE, CANVAS_SIZE, 16);
    } catch {
      rasterInfo = null;
    }
    hasInkPixelsRef.current = rasterInfo !== null && rasterInfo.inkSamples > 0;
    const hasStamp = lastStampRef.current !== null && lastStampRef.current !== 'blank';
    const active = hasActiveCanvasInk(
      recentUserStrokesRef.current.length,
      hasStamp,
      hasInkPixelsRef.current,
    );
    if (!active) {
      inkCentroidWorldRef.current = null;
      return;
    }
    const norm = strokeCentroid ?? rasterInfo?.centroid ?? [0.5, 0.5];
    inkCentroidWorldRef.current = mapFloorCanvasNormalizedToWorld(
      norm[0],
      norm[1],
      WORLD_SIZE,
      CENTER_Z,
    );
  };

  useEffect(() => {
    const bridge: CanvasBridge = {
      getSnapshotWithGrid: () => {
        const { visionResolution, visionCoordGrid } = worldStore.getState().settings;
        return exportCanvasWithCoordGrid(canvas, visionResolution, visionCoordGrid);
      },
      getRawDataUrl: () => canvas.toDataURL('image/png'),
      loadDataUrl: (dataUrl) => {
        ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
        recentUserStrokesRef.current = [];
        lastStampRef.current = null;
        if (!dataUrl) {
          hasInkPixelsRef.current = false;
          inkCentroidWorldRef.current = null;
          texture.needsUpdate = true;
          return;
        }
        const img = new Image();
        img.onload = () => {
          ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
          ctx.drawImage(img, 0, 0, CANVAS_SIZE, CANVAS_SIZE);
          texture.needsUpdate = true;
          recomputeInkMetrics();
        };
        img.src = dataUrl;
      },
      clear: () => {
        pushUndo();
        ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
        recentUserStrokesRef.current = [];
        lastStampRef.current = null;
        hasInkPixelsRef.current = false;
        inkCentroidWorldRef.current = null;
        texture.needsUpdate = true;
        worldStore.markCanvasDirty('floor');
        miCortexRuntime.onCanvasClearedOrStamped('floor', null);
      },
      undo: () => {
        const prev = undoStackRef.current.pop();
        if (prev) {
          ctx.putImageData(prev, 0, 0);
          recentUserStrokesRef.current.pop();
          texture.needsUpdate = true;
          recomputeInkMetrics();
          worldStore.markCanvasDirty('floor');
        }
      },
      applyStamp: (stamp) => {
        pushUndo();
        ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
        recentUserStrokesRef.current = [];
        lastStampRef.current = stamp === 'blank' ? null : stamp;
        if (stamp === 'grid') {
          drawStampGrid(ctx);
          worldStore.recordPhysicalEvent('[user stamped 3x3 grid on floor]');
          worldStore.anim.gazeQueue = buildFloorScanSequence(CENTER_Z, true);
        } else if (stamp === 'hangman') {
          drawStampHangman(ctx);
          worldStore.recordPhysicalEvent('[user stamped hangman gallows on floor]');
          worldStore.anim.gazeQueue = buildFloorScanSequence(CENTER_Z, false);
        } else if (stamp === 'star') {
          drawStampStar(ctx);
          worldStore.recordPhysicalEvent('[user stamped dot-to-dot star on floor]');
          worldStore.anim.gazeQueue = buildFloorScanSequence(CENTER_Z, false);
        } else {
          worldStore.recordPhysicalEvent('[user cleared floor canvas]');
        }
        soundEngine.playPaperPop();
        texture.needsUpdate = true;
        recomputeInkMetrics();
        worldStore.markCanvasDirty('floor');
        miCortexRuntime.onCanvasClearedOrStamped('floor', lastStampRef.current);
      },
      getCanvasElement: () => canvas,
      getRecentUserStrokes: () => recentUserStrokesRef.current.map((s) => [...s]),
      getLastStamp: () => lastStampRef.current,
      getInkStrokeCount: () => recentUserStrokesRef.current.length,
      hasInk: () =>
        hasActiveCanvasInk(
          recentUserStrokesRef.current.length,
          lastStampRef.current !== null && lastStampRef.current !== 'blank',
          hasInkPixelsRef.current,
        ),
      getInkCentroidWorld: () =>
        inkCentroidWorldRef.current
          ? [
              inkCentroidWorldRef.current[0],
              inkCentroidWorldRef.current[1],
              inkCentroidWorldRef.current[2],
            ]
          : null,
      animateOperation: async (
        op: DrawOperation,
        onHandMove: (nx: number, ny: number) => void,
        signal: AbortSignal,
      ) => {
        pushUndo();
        if (op.op === 'clear') {
          ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
          recentUserStrokesRef.current = [];
          lastStampRef.current = null;
          hasInkPixelsRef.current = false;
          inkCentroidWorldRef.current = null;
          texture.needsUpdate = true;
          return;
        }
        if (op.op === 'erase_region') {
          const nx = op.x ?? 0.5;
          const ny = op.y ?? 0.5;
          onHandMove(nx, ny);
          eraseInkRegion(ctx, nx, ny, op.r ?? 0.08);
          soundEngine.playPenScratch();
          texture.needsUpdate = true;
          recomputeInkMetrics();
          await new Promise((r) => setTimeout(r, 140));
          return;
        }
        if (op.op === 'text' && op.value) {
          const nx = op.x ?? 0.5;
          const ny = op.y ?? 0.5;
          onHandMove(nx, ny);
          drawInkText(ctx, op.value, nx, ny, op.size ?? 0.075, op.color ?? ESPRESSO_INK);
          soundEngine.playPenScratch();
          texture.needsUpdate = true;
          recomputeInkMetrics();
          await new Promise((r) => setTimeout(r, 220));
          return;
        }

        const paths = buildOperationPaths(op, CANVAS_SIZE, CANVAS_SIZE);
        for (const pts of paths) {
          if (signal.aborted || pts.length < 2) break;
          const chunkSize = Math.max(1, Math.ceil(pts.length / 10));
          for (let i = 0; i < pts.length - 1; i += chunkSize) {
            if (signal.aborted) break;
            const end = Math.min(pts.length, i + chunkSize + 1);
            const slice = pts.slice(i, end);
            drawInkStroke(ctx, slice, {
              color: op.color ?? ESPRESSO_INK,
              baseWidth: 9.5,
              jitter: 1.8,
              seed: 900 + i * 17,
            });
            const tip = slice[slice.length - 1];
            onHandMove(tip[0] / CANVAS_SIZE, tip[1] / CANVAS_SIZE);
            soundEngine.playPenScratch();
            scheduleTextureUpload();
            await new Promise((r) => setTimeout(r, 34));
          }
        }
        recomputeInkMetrics();
      },
      beginAutoSketch: (clearFirst = false) => {
        pushUndo();
        if (clearFirst) {
          ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
          recentUserStrokesRef.current = [];
          lastStampRef.current = null;
          hasInkPixelsRef.current = false;
          inkCentroidWorldRef.current = null;
          scheduleTextureUpload();
        }
      },
      drawAutoStrokeSegment: (from, to, color, width) => {
        const p0: [number, number] = [from[0] * CANVAS_SIZE, from[1] * CANVAS_SIZE];
        const p1: [number, number] = [to[0] * CANVAS_SIZE, to[1] * CANVAS_SIZE];
        drawInkStroke(ctx, [p0, p1], {
          color: color || ESPRESSO_INK,
          baseWidth: Math.max(4.5, Math.min(14, 8.2 * (width || 1))),
          jitter: 1.4,
          seed: Math.round((from[0] + to[1]) * 10000),
        });
        hasInkPixelsRef.current = true;
        scheduleTextureUpload();
      },
      finishAutoSketch: () => {
        recomputeInkMetrics();
        scheduleTextureUpload();
      },
      getLastUserDrawAt: () => lastUserDrawAtRef.current,
    };

    worldStore.registerCanvas('floor', bridge);
    return () => {
      worldStore.registerCanvas('floor', null);
      texture.dispose();
    };
  }, [canvas, ctx, texture]);

  const uvToPixel = (uv: THREE.Vector2): [number, number] => [
    uv.x * CANVAS_SIZE,
    (1 - uv.y) * CANVAS_SIZE,
  ];

  const handlePointerDown = (e: ThreeEvent<PointerEvent>) => {
    if (!drawMode || activeCanvas !== 'floor' || !e.uv) return;
    e.stopPropagation();
    soundEngine.unlock();
    worldStore.onUserInterrupt?.('draw');
    lastUserDrawAtRef.current = Date.now();
    pushUndo();
    isDrawingRef.current = true;
    const pt = uvToPixel(e.uv);
    strokePointsRef.current = [pt];
    const st = worldStore.getState();
    const penWidth = st.brushSize === 'fine' ? 5 : st.brushSize === 'bold' ? 16 : 9.5;
    drawInkStroke(ctx, [pt], {
      color: st.inkColor,
      baseWidth: st.eraserMode ? 28 : penWidth,
      jitter: 1.3,
      eraser: st.eraserMode,
    });
    soundEngine.playPenScratch();
    scheduleTextureUpload();
    miCortexRuntime.onUserStrokeStarted('floor');
    miBrainRuntime.recordUserDrawing(true, [e.point.x, e.point.y, e.point.z]);
  };

  const handlePointerMove = (e: ThreeEvent<PointerEvent>) => {
    if (!isDrawingRef.current || !drawMode || activeCanvas !== 'floor' || !e.uv) return;
    e.stopPropagation();
    const pt = uvToPixel(e.uv);
    const prev = strokePointsRef.current[strokePointsRef.current.length - 1];
    if (prev && Math.hypot(pt[0] - prev[0], pt[1] - prev[1]) < 4) return;

    strokePointsRef.current.push(pt);
    const st = worldStore.getState();
    const penWidth = st.brushSize === 'fine' ? 5 : st.brushSize === 'bold' ? 16 : 9.5;
    drawInkStroke(ctx, prev ? [prev, pt] : [pt], {
      color: st.inkColor,
      baseWidth: st.eraserMode ? 28 : penWidth,
      jitter: 1.4,
      eraser: st.eraserMode,
    });
    soundEngine.playPenScratch();
    scheduleTextureUpload();
    miBrainRuntime.recordUserDrawing(true, [e.point.x, e.point.y, e.point.z]);
  };

  const finishStroke = () => {
    if (!isDrawingRef.current) return;
    isDrawingRef.current = false;
    const pts = strokePointsRef.current;
    strokePointsRef.current = [];
    if (pts.length >= 2 && !worldStore.getState().eraserMode) {
      recentUserStrokesRef.current.push(
        pts.map(([x, y]) => [x / CANVAS_SIZE, y / CANVAS_SIZE]),
      );
      if (recentUserStrokesRef.current.length > 28) {
        recentUserStrokesRef.current.shift();
      }
    }
    recomputeInkMetrics();
    worldStore.markCanvasDirty('floor');
    worldStore.recordPhysicalEvent('[user drew on floor]');
    miBrainRuntime.recordUserDrawing(false, null);
    miCortexRuntime.onUserStrokeFinished('floor');
    // Immediately scan back & forth across what was just drawn (centered on real ink centroid)!
    if (inkCentroidWorldRef.current) {
      worldStore.anim.gazeQueue = buildFloorScanSequence(inkCentroidWorldRef.current[2], true);
    }
  };

  const showGuideCorners = drawMode && activeCanvas === 'floor';
  const half = WORLD_SIZE / 2;

  return (
    <group position={[0, 0, CENTER_Z]}>
      {/* Faint pencil corner marks ONLY visible while actively sketching on the floor */}
      {showGuideCorners && (
        <group position={[0, 0.018, 0]}>
          {[
            [-half, -half, 1, 1],
            [half, -half, -1, 1],
            [-half, half, 1, -1],
            [half, half, -1, -1],
          ].map(([cx, cz, sx, sz], idx) => (
            <group key={`fc_${idx}`} position={[cx, 0, cz]}>
              <mesh position={[sx * 0.18, 0, 0]} rotation={[-Math.PI / 2, 0, 0]}>
                <planeGeometry args={[0.36, 0.032]} />
                <meshBasicMaterial color={ESPRESSO_INK} transparent opacity={0.35} depthWrite={false} />
              </mesh>
              <mesh position={[0, 0, sz * 0.18]} rotation={[-Math.PI / 2, 0, 0]}>
                <planeGeometry args={[0.032, 0.36]} />
                <meshBasicMaterial color={ESPRESSO_INK} transparent opacity={0.35} depthWrite={false} />
              </mesh>
            </group>
          ))}
        </group>
      )}

      {/* Seamless Interactive Transparent 1024x1024 Floor Drawing Plane */}
      <mesh
        position={[0, 0.022, 0]}
        rotation={[-Math.PI / 2, 0, 0]}
        renderOrder={2}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={finishStroke}
        onPointerLeave={finishStroke}
      >
        <planeGeometry args={[WORLD_SIZE, WORLD_SIZE]} />
        <meshBasicMaterial
          map={texture}
          transparent
          depthWrite={false}
          polygonOffset
          polygonOffsetFactor={-1}
          toneMapped={false}
        />
      </mesh>
    </group>
  );
}
