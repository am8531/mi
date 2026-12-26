import { useEffect, useMemo, useRef } from 'react';
import { ThreeEvent } from '@react-three/fiber';
import * as THREE from 'three';
import type { DrawOperation } from '../types';
import { worldStore, useWorldStore, type CanvasBridge } from '../store/worldStore';
import { worldEditStore } from '../store/worldEditStore';
import { miConfigRef } from '../config/miTuneConfig';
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
import { soundEngine } from '../audio/soundEngine';
import { miBrainRuntime } from '../brain/miBrainRuntime';
import { miCortexRuntime } from '../brain/miCortexRuntime';
import { miLiveSketchObserver } from '../brain/miLiveSketchObserver';
import { miBondStore } from '../brain/miEpisodicDistiller';
import {
  ESPRESSO_INK,
  getHalftonePaperTexture,
  getInkOutlineMaterial,
  getSoftContactShadowTexture,
  getToonGradientMap,
} from './StudioMaterials';
import {
  computeInkStrokeCentroidNormalized,
  computeRasterInkCentroidNormalized,
  hasActiveCanvasInk,
  mapEaselCanvasNormalizedToWorld,
} from './gazeAndFocusMath';
import { registerPropObjectBounds, unregisterPropObjectBounds } from './propBoundsRegistry';

const EASEL_CANVAS_SIZE = 512;

/**
 * Minimalist hand-drawn monochrome ink-outlined easel on the left side of the paper void
 * (matches Video 1 & 2: pale paper-gray struts, crisp black ink outlines, pure white canvas).
 */
export function EaselProp() {
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeCanvas = useWorldStore((s) => s.activeCanvas);

  const groupRef = useRef<THREE.Group>(null);
  const isDrawingRef = useRef(false);
  const strokePointsRef = useRef<[number, number][]>([]);
  const recentUserStrokesRef = useRef<[number, number][][]>([]);
  const lastStampRef = useRef<'grid' | 'hangman' | 'star' | 'blank' | null>(null);
  const undoStackRef = useRef<ImageData[]>([]);
  const hasInkPixelsRef = useRef(false);
  const inkCentroidWorldRef = useRef<[number, number, number] | null>(null);
  const lastUserDrawAtRef = useRef<number>(0);

  const halftoneTex = useMemo(() => getHalftonePaperTexture(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  const materials = useMemo(() => {
    const frame = new THREE.MeshToonMaterial({
      color: '#e5e3dc',
      map: halftoneTex,
      gradientMap: toonGrad,
    });
    const frameDark = new THREE.MeshToonMaterial({
      color: '#d8d6cf',
      map: halftoneTex,
      gradientMap: toonGrad,
    });
    const board = new THREE.MeshBasicMaterial({
      color: '#fdfcf8',
      toneMapped: false,
    });
    return { frame, frameDark, board };
  }, [halftoneTex, toonGrad]);

  const { canvas, ctx, texture } = useMemo(() => {
    const c = document.createElement('canvas');
    c.width = EASEL_CANVAS_SIZE;
    c.height = EASEL_CANVAS_SIZE;
    const context = c.getContext('2d', { willReadFrequently: true })!;
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    tex.needsUpdate = true;
    return { canvas: c, ctx: context, texture: tex };
  }, []);

  useEffect(() => {
    registerPropObjectBounds('easel', groupRef.current, { minRadius: 0.72, maxRadius: 1.15 });
    return () => {
      unregisterPropObjectBounds('easel');
      materials.frame.dispose();
      materials.frameDark.dispose();
      materials.board.dispose();
    };
  }, [materials]);

  const pushUndo = () => {
    try {
      const snap = ctx.getImageData(0, 0, EASEL_CANVAS_SIZE, EASEL_CANVAS_SIZE);
      undoStackRef.current.push(snap);
      if (undoStackRef.current.length > 15) undoStackRef.current.shift();
    } catch {
      /* ignore */
    }
  };

  const recomputeInkMetrics = () => {
    const strokeCentroid = computeInkStrokeCentroidNormalized(recentUserStrokesRef.current);
    let rasterInfo: { centroid: [number, number]; inkSamples: number } | null = null;
    try {
      const img = ctx.getImageData(0, 0, EASEL_CANVAS_SIZE, EASEL_CANVAS_SIZE);
      rasterInfo = computeRasterInkCentroidNormalized(
        img.data,
        EASEL_CANVAS_SIZE,
        EASEL_CANVAS_SIZE,
        8,
      );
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
    inkCentroidWorldRef.current = mapEaselCanvasNormalizedToWorld(norm[0], norm[1]);
  };

  useEffect(() => {
    const bridge: CanvasBridge = {
      getSnapshotWithGrid: () => {
        const { visionResolution, visionCoordGrid } = worldStore.getState().settings;
        return exportCanvasWithCoordGrid(canvas, visionResolution, visionCoordGrid);
      },
      getRawDataUrl: () => canvas.toDataURL('image/png'),
      loadDataUrl: (dataUrl) => {
        ctx.clearRect(0, 0, EASEL_CANVAS_SIZE, EASEL_CANVAS_SIZE);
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
          ctx.clearRect(0, 0, EASEL_CANVAS_SIZE, EASEL_CANVAS_SIZE);
          ctx.drawImage(img, 0, 0, EASEL_CANVAS_SIZE, EASEL_CANVAS_SIZE);
          texture.needsUpdate = true;
          recomputeInkMetrics();
        };
        img.src = dataUrl;
      },
      clear: () => {
        pushUndo();
        ctx.clearRect(0, 0, EASEL_CANVAS_SIZE, EASEL_CANVAS_SIZE);
        recentUserStrokesRef.current = [];
        lastStampRef.current = null;
        hasInkPixelsRef.current = false;
        inkCentroidWorldRef.current = null;
        texture.needsUpdate = true;
        worldStore.markCanvasDirty('easel');
        miCortexRuntime.onCanvasClearedOrStamped('easel', null);
      },
      undo: () => {
        const prev = undoStackRef.current.pop();
        if (prev) {
          ctx.putImageData(prev, 0, 0);
          recentUserStrokesRef.current.pop();
          texture.needsUpdate = true;
          recomputeInkMetrics();
          worldStore.markCanvasDirty('easel');
        }
      },
      applyStamp: (stamp) => {
        pushUndo();
        ctx.clearRect(0, 0, EASEL_CANVAS_SIZE, EASEL_CANVAS_SIZE);
        recentUserStrokesRef.current = [];
        lastStampRef.current = stamp === 'blank' ? null : stamp;
        if (stamp === 'grid') {
          drawStampGrid(ctx);
          worldStore.recordPhysicalEvent('[user stamped 3x3 grid on easel]');
        } else if (stamp === 'hangman') {
          drawStampHangman(ctx);
          worldStore.recordPhysicalEvent('[user stamped hangman gallows on easel]');
        } else if (stamp === 'star') {
          drawStampStar(ctx);
          worldStore.recordPhysicalEvent('[user stamped dot-to-dot star on easel]');
        } else {
          worldStore.recordPhysicalEvent('[user cleared easel canvas]');
        }
        soundEngine.playPaperPop();
        texture.needsUpdate = true;
        recomputeInkMetrics();
        worldStore.markCanvasDirty('easel');
        miCortexRuntime.onCanvasClearedOrStamped('easel', lastStampRef.current);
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
          ctx.clearRect(0, 0, EASEL_CANVAS_SIZE, EASEL_CANVAS_SIZE);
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
          drawInkText(ctx, op.value, nx, ny, op.size ?? 0.08, op.color ?? ESPRESSO_INK);
          soundEngine.playPenScratch();
          texture.needsUpdate = true;
          recomputeInkMetrics();
          await new Promise((r) => setTimeout(r, 200));
          return;
        }

        const paths = buildOperationPaths(op, EASEL_CANVAS_SIZE, EASEL_CANVAS_SIZE);
        for (const pts of paths) {
          if (signal.aborted || pts.length < 2) break;
          const chunkSize = Math.max(1, Math.ceil(pts.length / 10));
          for (let i = 0; i < pts.length - 1; i += chunkSize) {
            if (signal.aborted) break;
            const end = Math.min(pts.length, i + chunkSize + 1);
            const slice = pts.slice(i, end);
            drawInkStroke(ctx, slice, {
              color: op.color ?? ESPRESSO_INK,
              baseWidth: 5.2,
              jitter: 1.15,
              seed: 1400 + i * 23,
            });
            const tip = slice[slice.length - 1];
            onHandMove(tip[0] / EASEL_CANVAS_SIZE, tip[1] / EASEL_CANVAS_SIZE);
            soundEngine.playPenScratch();
            texture.needsUpdate = true;
            await new Promise((r) => setTimeout(r, 34));
          }
        }
        recomputeInkMetrics();
      },
      beginAutoSketch: (clearFirst = false) => {
        pushUndo();
        if (clearFirst) {
          ctx.clearRect(0, 0, EASEL_CANVAS_SIZE, EASEL_CANVAS_SIZE);
          recentUserStrokesRef.current = [];
          lastStampRef.current = null;
          hasInkPixelsRef.current = false;
          inkCentroidWorldRef.current = null;
          texture.needsUpdate = true;
        }
      },
      drawAutoStrokeSegment: (from, to, color, width) => {
        const p0: [number, number] = [from[0] * EASEL_CANVAS_SIZE, from[1] * EASEL_CANVAS_SIZE];
        const p1: [number, number] = [to[0] * EASEL_CANVAS_SIZE, to[1] * EASEL_CANVAS_SIZE];
        drawInkStroke(ctx, [p0, p1], {
          color: color || ESPRESSO_INK,
          baseWidth: Math.max(2.6, Math.min(8.5, 4.6 * (width || 1))),
          jitter: 0.9,
          seed: Math.round((from[0] + to[1]) * 10000),
        });
        hasInkPixelsRef.current = true;
        texture.needsUpdate = true;
      },
      finishAutoSketch: () => {
        recomputeInkMetrics();
        texture.needsUpdate = true;
      },
      getLastUserDrawAt: () => lastUserDrawAtRef.current,
    };

    worldStore.registerCanvas('easel', bridge);
    return () => {
      worldStore.registerCanvas('easel', null);
      texture.dispose();
    };
  }, [canvas, ctx, texture]);

  const uvToPixel = (uv: THREE.Vector2): [number, number] => [
    uv.x * EASEL_CANVAS_SIZE,
    (1 - uv.y) * EASEL_CANVAS_SIZE,
  ];

  const handlePointerDown = (e: ThreeEvent<PointerEvent>) => {
    if (worldEditStore.isEditMode()) return;
    if (!drawMode || activeCanvas !== 'easel' || !e.uv) return;
    e.stopPropagation();
    soundEngine.unlock();
    worldStore.onUserInterrupt?.('draw');
    lastUserDrawAtRef.current = Date.now();
    pushUndo();
    isDrawingRef.current = true;
    const pt = uvToPixel(e.uv);
    strokePointsRef.current = [pt];
    const st = worldStore.getState();
    const penWidth = st.brushSize === 'fine' ? 3.2 : st.brushSize === 'bold' ? 10 : 5.5;
    drawInkStroke(ctx, [pt], {
      color: st.inkColor,
      baseWidth: st.eraserMode ? 18 : penWidth,
      jitter: 0.9,
      eraser: st.eraserMode,
    });
    soundEngine.playPenScratch();
    texture.needsUpdate = true;
    miCortexRuntime.onUserStrokeStarted('easel');
    miBrainRuntime.recordUserDrawing(true, [e.point.x, e.point.y, e.point.z]);
    miLiveSketchObserver.onStrokeStart(
      'easel',
      [e.point.x, e.point.y, e.point.z],
      st.inkColor,
      st.eraserMode,
      worldStore.anim.position,
    );
    worldStore.anim.lookTarget = [e.point.x, e.point.y, e.point.z];
  };

  const handlePointerMove = (e: ThreeEvent<PointerEvent>) => {
    if (!isDrawingRef.current || !drawMode || activeCanvas !== 'easel' || !e.uv) return;
    e.stopPropagation();
    const pt = uvToPixel(e.uv);
    const prev = strokePointsRef.current[strokePointsRef.current.length - 1];
    if (prev && Math.hypot(pt[0] - prev[0], pt[1] - prev[1]) < 3) return;
    strokePointsRef.current.push(pt);
    const st = worldStore.getState();
    const penWidth = st.brushSize === 'fine' ? 3.2 : st.brushSize === 'bold' ? 10 : 5.5;
    drawInkStroke(ctx, prev ? [prev, pt] : [pt], {
      color: st.inkColor,
      baseWidth: st.eraserMode ? 18 : penWidth,
      jitter: 1.0,
      eraser: st.eraserMode,
    });
    soundEngine.playPenScratch();
    texture.needsUpdate = true;
    miBrainRuntime.recordUserDrawing(true, [e.point.x, e.point.y, e.point.z]);
  };

  const finishStroke = () => {
    if (!isDrawingRef.current) return;
    isDrawingRef.current = false;
    const pts = strokePointsRef.current;
    strokePointsRef.current = [];
    if (pts.length >= 2 && !worldStore.getState().eraserMode) {
      recentUserStrokesRef.current.push(
        pts.map(([x, y]) => [x / EASEL_CANVAS_SIZE, y / EASEL_CANVAS_SIZE]),
      );
      if (recentUserStrokesRef.current.length > 28) {
        recentUserStrokesRef.current.shift();
      }
    }
    recomputeInkMetrics();
    worldStore.markCanvasDirty('easel');
    worldStore.recordPhysicalEvent('[user drew on easel]');
    if (inkCentroidWorldRef.current) {
      worldStore.anim.lookTarget = [
        inkCentroidWorldRef.current[0],
        inkCentroidWorldRef.current[1],
        inkCentroidWorldRef.current[2],
      ];
    }
    miBrainRuntime.recordUserDrawing(false, null);
    miCortexRuntime.onUserStrokeFinished('easel');
    miLiveSketchObserver.onStrokeFinish(
      'easel',
      recentUserStrokesRef.current,
      inkCentroidWorldRef.current,
      worldStore.anim.position,
      worldStore.getState().eraserMode,
    );
    if (!worldStore.getState().eraserMode) {
      miBondStore.recordDrawingShared();
    }
  };

  return (
    <group ref={groupRef} position={[-3.85, 0, -2.1]} rotation={[0, 0.62, 0]}>
      {/* Soft pencil contact shadow */}
      <mesh position={[0, 0.012, -0.1]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[1.15, 24]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.45} depthWrite={false} />
      </mesh>

      {/* Left Front Paper-Gray Leg + Ink Outline */}
      <group position={[-0.44, 1.24, 0.08]} rotation={[-0.1, 0, -0.14]}>
        <mesh material={materials.frame} castShadow>
          <boxGeometry args={[0.075, 2.56, 0.075]} />
        </mesh>
        <mesh material={outlineMat} scale={[1.28, 1.01, 1.28]}>
          <boxGeometry args={[0.075, 2.56, 0.075]} />
        </mesh>
      </group>

      {/* Right Front Paper-Gray Leg + Ink Outline */}
      <group position={[0.44, 1.24, 0.08]} rotation={[-0.1, 0, 0.14]}>
        <mesh material={materials.frame} castShadow>
          <boxGeometry args={[0.075, 2.56, 0.075]} />
        </mesh>
        <mesh material={outlineMat} scale={[1.28, 1.01, 1.28]}>
          <boxGeometry args={[0.075, 2.56, 0.075]} />
        </mesh>
      </group>

      {/* Rear Support Strut + Ink Outline */}
      <group position={[0, 1.16, -0.58]} rotation={[0.42, 0, 0]}>
        <mesh material={materials.frameDark} castShadow>
          <boxGeometry args={[0.072, 2.5, 0.072]} />
        </mesh>
        <mesh material={outlineMat} scale={[1.16, 1.01, 1.16]}>
          <boxGeometry args={[0.072, 2.5, 0.072]} />
        </mesh>
      </group>

      {/* Lower Crossbar + Ink Outline */}
      <group position={[0, 0.44, 0.12]} rotation={[-0.1, 0, 0]}>
        <mesh material={materials.frameDark} castShadow>
          <boxGeometry args={[1.08, 0.06, 0.06]} />
        </mesh>
        <mesh material={outlineMat} scale={[1.015, 1.18, 1.18]}>
          <boxGeometry args={[1.08, 0.06, 0.06]} />
        </mesh>
      </group>

      {/* Minimalist Sketch Tray Ledge + Ink Outline */}
      <group position={[0, 0.87, 0.14]} rotation={[-0.1, 0, 0]}>
        <mesh material={materials.frame} castShadow>
          <boxGeometry args={[1.64, 0.07, 0.18]} />
        </mesh>
        <mesh material={outlineMat} scale={[1.015, 1.18, 1.1]}>
          <boxGeometry args={[1.64, 0.07, 0.18]} />
        </mesh>
      </group>

      {/* Pure White Ink-Bordered Canvas Frame + Interactive Drawing Surface */}
      <group position={[0, 1.65, 0.145]} rotation={[-0.1, 0, 0]}>
        {/* Crisp warm-graphite outline frame */}
        <mesh material={outlineMat} scale={[1.018, 1.018, 1.12]}>
          <boxGeometry args={[1.56, 1.56, 0.05]} />
        </mesh>

        {/* Stark white paper canvas backing */}
        <mesh material={materials.board} castShadow>
          <boxGeometry args={[1.54, 1.54, 0.048]} />
        </mesh>

        {/* Drawable 512x512 Easel Canvas Plane */}
        <mesh
          position={[0, 0, 0.032]}
          renderOrder={3}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={finishStroke}
          onPointerLeave={finishStroke}
          onPointerOver={(e) => {
            if (worldStore.getState().drawMode || worldEditStore.isEditMode()) return;
            e.stopPropagation();
            document.body.style.cursor = 'pointer';
            worldStore.setHoveredLabel('easel · tap to inspect');
          }}
          onPointerOut={() => {
            if (worldEditStore.isEditMode()) return;
            document.body.style.cursor = 'auto';
            worldStore.setHoveredLabel(null);
          }}
          onClick={(e) => {
            if (worldEditStore.isEditMode()) return;
            if (!miConfigRef.current.camera.tapToFocusEnabled) return;
            if (!drawMode && e.delta <= 6) {
              e.stopPropagation();
              const st = worldStore.getState();
              if (st.cameraFocus === 'easel') {
                worldStore.setCameraFocus('auto');
                worldStore.setFocusTarget(null, { gaze: false });
              } else {
                worldStore.setActiveCanvas('easel');
                worldStore.focusLandmark('easel', { inspected: true });
                worldStore.setCameraFocus('easel');
                const pos = worldEditStore.getEffectiveLandmarkXZ('easel');
                worldStore.anim.lookTarget = [pos.x, 1.55, pos.z];
              }
            }
          }}
        >
          <planeGeometry args={[1.46, 1.46]} />
          <meshBasicMaterial
            map={texture}
            transparent
            depthWrite={false}
            polygonOffset
            polygonOffsetFactor={-2}
            toneMapped={false}
          />
        </mesh>
      </group>
    </group>
  );
}
