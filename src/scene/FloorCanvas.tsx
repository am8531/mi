import { useEffect, useMemo, useRef, useSyncExternalStore } from 'react';
import { ThreeEvent, useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import type { DrawOperation } from '../types';
import { worldStore, useWorldStore, type CanvasBridge } from '../store/worldStore';
import { worldEditStore, type BuiltInGroundPropId } from '../store/worldEditStore';
import {
  CAROUSEL_ANCHORS,
  CAROUSEL_STATIC_COLLIDERS,
  CAROUSEL_WALKABLE_RADIUS,
  carouselLiveRef,
} from '../store/carouselStore';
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
import { buildFloorScanSequence } from '../utils/organicMotion';
import { soundEngine } from '../audio/soundEngine';
import { miBrainRuntime } from '../brain/miBrainRuntime';
import { miCortexRuntime } from '../brain/miCortexRuntime';
import { miLiveSketchObserver } from '../brain/miLiveSketchObserver';
import { miBondStore } from '../brain/miEpisodicDistiller';
import { clampToIsland } from '../utils/navigation';
import { ESPRESSO_INK } from './StudioMaterials';
import {
  computeInkStrokeCentroidNormalized,
  computeRasterInkCentroidNormalized,
  hasActiveCanvasInk,
} from './gazeAndFocusMath';
import {
  GROUND_PATCH_CANVAS_PX,
  MAX_GROUND_SKETCH_PATCHES,
  groundPatchNormToWorld,
  groundPatchPoolStore,
  type MeadowObstacleFootprint,
} from '../world/miGroundCanvasPool';

const CANVAS_SIZE = GROUND_PATCH_CANVAS_PX;

interface PatchCanvasRuntime {
  slotIndex: number;
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  texture: THREE.CanvasTexture;
  undoStack: ImageData[];
  recentUserStrokes: [number, number][][];
  lastStamp: 'grid' | 'hangman' | 'star' | 'blank' | null;
  hasInkPixels: boolean;
  inkCentroidWorld: [number, number, number] | null;
  lastUserDrawAt: number;
  dirtyTimer: number | null;
  alpha: number;
}

/**
 * Collects live obstacle footprints across the meadow so newly spawned ground
 * sketch patches never clip under the bench, gazebo, puddle, easel, or props.
 */
export function collectMeadowSketchObstacles(): MeadowObstacleFootprint[] {
  const obstacles: MeadowObstacleFootprint[] = [];
  if (carouselLiveRef.enabled) {
    for (const c of CAROUSEL_STATIC_COLLIDERS) {
      const extraPad = c.id === 'shell_cups' ? 0.95 : 0.35;
      obstacles.push({ x: c.x, z: c.z, radius: c.radius + extraPad });
    }
    // Keep ground sketches clear of the Ep 6 boiling-ink Tic-Tac-Toe grid as well
    obstacles.push({
      x: CAROUSEL_ANCHORS.ticTacToe[0],
      z: CAROUSEL_ANCHORS.ticTacToe[2],
      radius: 1.45,
    });
    const props = worldStore.getState().props;
    for (const p of props) {
      obstacles.push({ x: p.position[0], z: p.position[2], radius: 0.75 });
    }
    return obstacles;
  }
  const builtInRadii: ReadonlyArray<readonly [BuiltInGroundPropId, number]> = [
    ['bench', 1.35],
    ['gazebo', 1.6],
    ['tree', 1.45],
    ['puddle', 1.35],
    ['easel', 1.15],
    ['carousel', 1.1],
    ['garden', 1.15],
    ['picnic', 1.45],
    ['chimes', 0.95],
    ['pinwheel', 0.85],
    ['telescope', 0.95],
    ['blocks_pile', 0.9],
    ['mailbox', 0.85],
    ['streetlamp', 0.85],
    ['blocks', 0.9],
  ];
  for (const [id, radius] of builtInRadii) {
    const tr = worldEditStore.getBuiltInTransform(id);
    if (!tr.hidden) {
      obstacles.push({ x: tr.x, z: tr.z, radius });
    }
  }
  const props = worldStore.getState().props;
  for (const p of props) {
    obstacles.push({ x: p.position[0], z: p.position[2], radius: 0.75 });
  }
  return obstacles;
}

/**
 * Whole-Meadow Pooled Ground Drawing Surface (up to 8 persistent 512x512 ink patches).
 * Both Mi and the user can sketch on fresh spots anywhere across the 30m meadow while
 * keeping full CanvasBridge compatibility for DrawToolbar, Undo, Stamps, and Vision.
 */
export function FloorCanvas() {
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeCanvas = useWorldStore((s) => s.activeCanvas);
  const poolSnap = useSyncExternalStore(
    groundPatchPoolStore.subscribe,
    groundPatchPoolStore.getSnapshot,
    groundPatchPoolStore.getSnapshot,
  );

  const isDrawingRef = useRef(false);
  const drawingSlotRef = useRef<number>(0);
  const strokePointsRef = useRef<[number, number][]>([]);
  const meshMatRefs = useRef<(THREE.MeshBasicMaterial | null)[]>(
    Array.from({ length: MAX_GROUND_SKETCH_PATCHES }, () => null),
  );

  // Pre-allocate all 8 reusable 512x512 HTMLCanvasElements & CanvasTextures once (zero runtime leaks)
  const runtimes = useMemo<PatchCanvasRuntime[]>(() => {
    const list: PatchCanvasRuntime[] = [];
    for (let i = 0; i < MAX_GROUND_SKETCH_PATCHES; i++) {
      const c = document.createElement('canvas');
      c.width = CANVAS_SIZE;
      c.height = CANVAS_SIZE;
      const ctx = c.getContext('2d', { willReadFrequently: true })!;
      const tex = new THREE.CanvasTexture(c);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = 4;
      tex.needsUpdate = true;
      list.push({
        slotIndex: i,
        canvas: c,
        ctx,
        texture: tex,
        undoStack: [],
        recentUserStrokes: [],
        lastStamp: null,
        hasInkPixels: false,
        inkCentroidWorld: null,
        lastUserDrawAt: 0,
        dirtyTimer: null,
        alpha: 1,
      });
    }
    return list;
  }, []);

  const getActiveRuntime = (): PatchCanvasRuntime => {
    const idx = groundPatchPoolStore.getActivePatch().slotIndex;
    return runtimes[idx] ?? runtimes[0];
  };

  const scheduleTextureUpload = (rt: PatchCanvasRuntime) => {
    rt.texture.needsUpdate = true;
    if (rt.dirtyTimer !== null) {
      clearTimeout(rt.dirtyTimer);
    }
    rt.dirtyTimer = window.setTimeout(() => {
      rt.dirtyTimer = null;
      rt.texture.needsUpdate = true;
    }, 30);
  };

  const pushUndo = (rt: PatchCanvasRuntime) => {
    try {
      const snap = rt.ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE);
      rt.undoStack.push(snap);
      if (rt.undoStack.length > 14) {
        rt.undoStack.shift();
      }
    } catch {
      /* ignore */
    }
  };

  const clearRuntime = (rt: PatchCanvasRuntime, fadeIn = false) => {
    rt.ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    rt.undoStack = [];
    rt.recentUserStrokes = [];
    rt.lastStamp = null;
    rt.hasInkPixels = false;
    rt.inkCentroidWorld = null;
    rt.lastUserDrawAt = 0;
    rt.alpha = fadeIn ? 0.15 : 1;
    rt.texture.needsUpdate = true;
  };

  const recomputeInkMetrics = (rt: PatchCanvasRuntime, byUser = false) => {
    const strokeCentroid = computeInkStrokeCentroidNormalized(rt.recentUserStrokes);
    let rasterInfo: { centroid: [number, number]; inkSamples: number } | null = null;
    try {
      const img = rt.ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE);
      rasterInfo = computeRasterInkCentroidNormalized(img.data, CANVAS_SIZE, CANVAS_SIZE, 12);
    } catch {
      rasterInfo = null;
    }
    rt.hasInkPixels = rasterInfo !== null && rasterInfo.inkSamples > 0;
    const hasStamp = rt.lastStamp !== null && rt.lastStamp !== 'blank';
    const active = hasActiveCanvasInk(rt.recentUserStrokes.length, hasStamp, rt.hasInkPixels);
    groundPatchPoolStore.markSlotInked(rt.slotIndex, active, byUser);
    if (!active) {
      rt.inkCentroidWorld = null;
      return;
    }
    const norm = strokeCentroid ?? rasterInfo?.centroid ?? [0.5, 0.5];
    const slot = groundPatchPoolStore.getSlot(rt.slotIndex) ?? groundPatchPoolStore.getActivePatch();
    rt.inkCentroidWorld = groundPatchNormToWorld(slot, norm[0], norm[1]);
  };

  // Smooth fade-in on recycled/new patches (zero React setState inside useFrame)
  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    for (let i = 0; i < runtimes.length; i++) {
      const rt = runtimes[i];
      if (rt.alpha < 1) {
        rt.alpha = Math.min(1, rt.alpha + dt * 2.8);
      }
      const mat = meshMatRefs.current[i];
      if (mat && Math.abs(mat.opacity - rt.alpha) > 0.005) {
        mat.opacity = rt.alpha;
      }
    }
  });

  // Listen for LRU slot recycles from groundPatchPoolStore
  useEffect(() => {
    return groundPatchPoolStore.onSlotRecycle((slotIndex, mode) => {
      const rt = runtimes[slotIndex];
      if (!rt) return;
      clearRuntime(rt, mode === 'fade_and_clear');
    });
  }, [runtimes]);

  // Register unified CanvasBridge on `worldStore.canvases.floor` delegating to the active pooled patch
  useEffect(() => {
    const bridge: CanvasBridge = {
      getSnapshotWithGrid: () => {
        const rt = getActiveRuntime();
        const { visionResolution, visionCoordGrid } = worldStore.getState().settings;
        return exportCanvasWithCoordGrid(rt.canvas, visionResolution, visionCoordGrid);
      },
      getRawDataUrl: () => getActiveRuntime().canvas.toDataURL('image/png'),
      loadDataUrl: (dataUrl) => {
        const rt = getActiveRuntime();
        rt.ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
        rt.recentUserStrokes = [];
        rt.lastStamp = null;
        if (!dataUrl) {
          rt.hasInkPixels = false;
          rt.inkCentroidWorld = null;
          groundPatchPoolStore.markSlotInked(rt.slotIndex, false);
          rt.texture.needsUpdate = true;
          return;
        }
        const img = new Image();
        img.onload = () => {
          rt.ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
          rt.ctx.drawImage(img, 0, 0, CANVAS_SIZE, CANVAS_SIZE);
          rt.texture.needsUpdate = true;
          recomputeInkMetrics(rt);
        };
        img.src = dataUrl;
      },
      clear: () => {
        const rt = getActiveRuntime();
        const activeHasInk = hasActiveCanvasInk(
          rt.recentUserStrokes.length,
          rt.lastStamp !== null && rt.lastStamp !== 'blank',
          rt.hasInkPixels,
        );
        if (!activeHasInk && groundPatchPoolStore.getInkedPatches().length > 0) {
          // If the active patch is already empty, pressing Clear again wipes all scattered floor sketches cleanly!
          groundPatchPoolStore.resetAll();
          worldStore.markCanvasDirty('floor');
          miCortexRuntime.onCanvasClearedOrStamped('floor', null);
          return;
        }
        pushUndo(rt);
        rt.ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
        rt.recentUserStrokes = [];
        rt.lastStamp = null;
        rt.hasInkPixels = false;
        rt.inkCentroidWorld = null;
        groundPatchPoolStore.markSlotInked(rt.slotIndex, false);
        rt.texture.needsUpdate = true;
        worldStore.markCanvasDirty('floor');
        miCortexRuntime.onCanvasClearedOrStamped('floor', null);
      },
      undo: () => {
        const rt = getActiveRuntime();
        const prev = rt.undoStack.pop();
        if (prev) {
          rt.ctx.putImageData(prev, 0, 0);
          rt.recentUserStrokes.pop();
          rt.texture.needsUpdate = true;
          recomputeInkMetrics(rt);
          worldStore.markCanvasDirty('floor');
        }
      },
      applyStamp: (stamp) => {
        const rt = getActiveRuntime();
        const slot = groundPatchPoolStore.getActivePatch();
        pushUndo(rt);
        rt.ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
        rt.recentUserStrokes = [];
        rt.lastStamp = stamp === 'blank' ? null : stamp;
        if (stamp === 'grid') {
          drawStampGrid(rt.ctx);
          worldStore.recordPhysicalEvent('[user stamped 3x3 grid on meadow]');
          worldStore.anim.gazeQueue = buildFloorScanSequence(slot.z, true);
        } else if (stamp === 'hangman') {
          drawStampHangman(rt.ctx);
          worldStore.recordPhysicalEvent('[user stamped hangman gallows on meadow]');
          worldStore.anim.gazeQueue = buildFloorScanSequence(slot.z, false);
        } else if (stamp === 'star') {
          drawStampStar(rt.ctx);
          worldStore.recordPhysicalEvent('[user stamped dot-to-dot star on meadow]');
          worldStore.anim.gazeQueue = buildFloorScanSequence(slot.z, false);
        } else {
          worldStore.recordPhysicalEvent('[user cleared meadow sketch patch]');
        }
        soundEngine.playPaperPop();
        rt.texture.needsUpdate = true;
        recomputeInkMetrics(rt, stamp !== 'blank');
        worldStore.markCanvasDirty('floor');
        miCortexRuntime.onCanvasClearedOrStamped('floor', rt.lastStamp);
      },
      getCanvasElement: () => getActiveRuntime().canvas,
      getRecentUserStrokes: () => getActiveRuntime().recentUserStrokes.map((s) => [...s]),
      getLastStamp: () => getActiveRuntime().lastStamp,
      getInkStrokeCount: () => getActiveRuntime().recentUserStrokes.length,
      hasInk: () => {
        const rt = getActiveRuntime();
        return hasActiveCanvasInk(
          rt.recentUserStrokes.length,
          rt.lastStamp !== null && rt.lastStamp !== 'blank',
          rt.hasInkPixels,
        );
      },
      getInkCentroidWorld: () => {
        const rt = getActiveRuntime();
        return rt.inkCentroidWorld
          ? [rt.inkCentroidWorld[0], rt.inkCentroidWorld[1], rt.inkCentroidWorld[2]]
          : null;
      },
      animateOperation: async (
        op: DrawOperation,
        onHandMove: (nx: number, ny: number) => void,
        signal: AbortSignal,
      ) => {
        const rt = getActiveRuntime();
        pushUndo(rt);
        if (op.op === 'clear') {
          rt.ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
          rt.recentUserStrokes = [];
          rt.lastStamp = null;
          rt.hasInkPixels = false;
          rt.inkCentroidWorld = null;
          groundPatchPoolStore.markSlotInked(rt.slotIndex, false);
          rt.texture.needsUpdate = true;
          return;
        }
        if (op.op === 'erase_region') {
          const nx = op.x ?? 0.5;
          const ny = op.y ?? 0.5;
          onHandMove(nx, ny);
          eraseInkRegion(rt.ctx, nx, ny, op.r ?? 0.08);
          soundEngine.playPenScratch();
          rt.texture.needsUpdate = true;
          recomputeInkMetrics(rt);
          await new Promise((r) => setTimeout(r, 140));
          return;
        }
        if (op.op === 'text' && op.value) {
          const nx = op.x ?? 0.5;
          const ny = op.y ?? 0.5;
          onHandMove(nx, ny);
          drawInkText(rt.ctx, op.value, nx, ny, op.size ?? 0.075, op.color ?? ESPRESSO_INK);
          soundEngine.playPenScratch();
          rt.texture.needsUpdate = true;
          recomputeInkMetrics(rt);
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
            drawInkStroke(rt.ctx, slice, {
              color: op.color ?? ESPRESSO_INK,
              baseWidth: 5.2,
              jitter: 1.1,
              seed: 900 + i * 17,
            });
            const tip = slice[slice.length - 1];
            onHandMove(tip[0] / CANVAS_SIZE, tip[1] / CANVAS_SIZE);
            soundEngine.playPenScratch();
            scheduleTextureUpload(rt);
            await new Promise((r) => setTimeout(r, 34));
          }
        }
        recomputeInkMetrics(rt);
      },
      beginAutoSketch: (clearFirst = false) => {
        const rt = getActiveRuntime();
        pushUndo(rt);
        if (clearFirst) {
          rt.ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
          rt.recentUserStrokes = [];
          rt.lastStamp = null;
          rt.hasInkPixels = false;
          rt.inkCentroidWorld = null;
          groundPatchPoolStore.markSlotInked(rt.slotIndex, false);
          scheduleTextureUpload(rt);
        }
      },
      drawAutoStrokeSegment: (from, to, color, width) => {
        const rt = getActiveRuntime();
        const p0: [number, number] = [from[0] * CANVAS_SIZE, from[1] * CANVAS_SIZE];
        const p1: [number, number] = [to[0] * CANVAS_SIZE, to[1] * CANVAS_SIZE];
        drawInkStroke(rt.ctx, [p0, p1], {
          color: color || ESPRESSO_INK,
          baseWidth: Math.max(2.6, Math.min(8.5, 4.6 * (width || 1))),
          jitter: 0.9,
          seed: Math.round((from[0] + to[1]) * 10000),
        });
        rt.hasInkPixels = true;
        scheduleTextureUpload(rt);
      },
      finishAutoSketch: () => {
        const rt = getActiveRuntime();
        recomputeInkMetrics(rt, false);
        scheduleTextureUpload(rt);
      },
      getLastUserDrawAt: () => getActiveRuntime().lastUserDrawAt,
    };

    worldStore.registerCanvas('floor', bridge);
    return () => {
      worldStore.registerCanvas('floor', null);
      for (const rt of runtimes) {
        if (rt.dirtyTimer !== null) clearTimeout(rt.dirtyTimer);
        rt.texture.dispose();
      }
    };
  }, [runtimes]);

  const uvToPixel = (uv: THREE.Vector2): [number, number] => [
    uv.x * CANVAS_SIZE,
    (1 - uv.y) * CANVAS_SIZE,
  ];

  const handlePatchPointerDown = (slotIndex: number, e: ThreeEvent<PointerEvent>) => {
    if (!drawMode || activeCanvas !== 'floor' || !e.uv) return;
    e.stopPropagation();
    soundEngine.unlock();
    worldStore.onUserInterrupt?.('draw');
    groundPatchPoolStore.focusSlot(slotIndex);

    const rt = runtimes[slotIndex];
    if (!rt) return;
    rt.lastUserDrawAt = Date.now();
    pushUndo(rt);
    isDrawingRef.current = true;
    drawingSlotRef.current = slotIndex;
    const pt = uvToPixel(e.uv);
    strokePointsRef.current = [pt];
    const st = worldStore.getState();
    const penWidth = st.brushSize === 'fine' ? 2.8 : st.brushSize === 'bold' ? 9.5 : 5.4;
    drawInkStroke(rt.ctx, [pt], {
      color: st.inkColor,
      baseWidth: st.eraserMode ? 18 : penWidth,
      jitter: 0.85,
      eraser: st.eraserMode,
    });
    soundEngine.playPenScratch();
    scheduleTextureUpload(rt);
    miCortexRuntime.onUserStrokeStarted('floor');
    miBrainRuntime.recordUserDrawing(true, [e.point.x, e.point.y, e.point.z]);
    const startObs = miLiveSketchObserver.onStrokeStart(
      'floor',
      [e.point.x, 0.04, e.point.z],
      st.inkColor,
      st.eraserMode,
      worldStore.anim.position,
    );
    worldStore.anim.lookTarget = [e.point.x, 0.08, e.point.z];
    if (startObs.nearMiBoots && !st.eraserMode) {
      worldStore.triggerTimedReaction('dramatic_gasp', 2200, 'exclaim');
    }
  };

  const handlePatchPointerMove = (slotIndex: number, e: ThreeEvent<PointerEvent>) => {
    if (
      !isDrawingRef.current ||
      drawingSlotRef.current !== slotIndex ||
      !drawMode ||
      activeCanvas !== 'floor' ||
      !e.uv
    ) {
      return;
    }
    e.stopPropagation();
    const rt = runtimes[slotIndex];
    if (!rt) return;
    const pt = uvToPixel(e.uv);
    const prev = strokePointsRef.current[strokePointsRef.current.length - 1];
    if (prev && Math.hypot(pt[0] - prev[0], pt[1] - prev[1]) < 2.2) return;

    strokePointsRef.current.push(pt);
    const st = worldStore.getState();
    const penWidth = st.brushSize === 'fine' ? 2.8 : st.brushSize === 'bold' ? 9.5 : 5.4;
    drawInkStroke(rt.ctx, prev ? [prev, pt] : [pt], {
      color: st.inkColor,
      baseWidth: st.eraserMode ? 18 : penWidth,
      jitter: 0.9,
      eraser: st.eraserMode,
    });
    soundEngine.playPenScratch();
    scheduleTextureUpload(rt);
    miBrainRuntime.recordUserDrawing(true, [e.point.x, e.point.y, e.point.z]);
  };

  const finishStroke = () => {
    if (!isDrawingRef.current) return;
    isDrawingRef.current = false;
    const rt = runtimes[drawingSlotRef.current];
    const pts = strokePointsRef.current;
    strokePointsRef.current = [];
    if (!rt) return;
    if (pts.length >= 2 && !worldStore.getState().eraserMode) {
      rt.recentUserStrokes.push(pts.map(([x, y]) => [x / CANVAS_SIZE, y / CANVAS_SIZE]));
      if (rt.recentUserStrokes.length > 28) {
        rt.recentUserStrokes.shift();
      }
    }
    recomputeInkMetrics(rt, true);
    worldStore.markCanvasDirty('floor');
    worldStore.recordPhysicalEvent('[user drew on meadow]');
    miBrainRuntime.recordUserDrawing(false, null);
    miCortexRuntime.onUserStrokeFinished('floor');
    if (rt.inkCentroidWorld) {
      worldStore.anim.gazeQueue = buildFloorScanSequence(rt.inkCentroidWorld[2], true);
    }
    const sketchObs = miLiveSketchObserver.onStrokeFinish(
      'floor',
      rt.recentUserStrokes,
      rt.inkCentroidWorld,
      worldStore.anim.position,
      worldStore.getState().eraserMode,
    );
    if (!worldStore.getState().eraserMode) {
      miBondStore.recordDrawingShared();
    }
    if (sketchObs.shouldWalkToPeek && sketchObs.peekPoint && !worldStore.anim.isDrawing) {
      const clampedPeek = clampToIsland(sketchObs.peekPoint[0], sketchObs.peekPoint[1]);
      worldStore.anim.targetPosition = [clampedPeek.x, 0, clampedPeek.z];
      worldStore.anim.isMoving = true;
      if (rt.inkCentroidWorld) {
        worldStore.anim.lookTarget = [rt.inkCentroidWorld[0], 0.08, rt.inkCentroidWorld[2]];
      }
      worldStore.triggerTimedReaction('curious_headtilt', 3200, 'none');
    }
  };

  // In ground draw mode, clicking open meadow outside the active patch spawns a fresh sketch spot there!
  const handleMeadowDrawSpotClick = (e: ThreeEvent<PointerEvent>) => {
    if (!drawMode || activeCanvas !== 'floor') return;
    e.stopPropagation();
    soundEngine.unlock();
    const liveRadius = carouselLiveRef.enabled
      ? CAROUSEL_WALKABLE_RADIUS
      : miConfigRef.current.world.clearingRadius;
    groundPatchPoolStore.spawnFreshMeadowPatch({
      clearingRadius: liveRadius,
      obstacles: collectMeadowSketchObstacles(),
      owner: 'user',
      preferNear: [e.point.x, e.point.z],
    });
    soundEngine.playPaperPop();
  };

  const isFloorDrawMode = drawMode && activeCanvas === 'floor';
  const activeSlot = poolSnap.slots[poolSnap.activeSlotIndex];
  const catchRadius = carouselLiveRef.enabled
    ? CAROUSEL_WALKABLE_RADIUS - 0.35
    : Math.max(8, miConfigRef.current.world.clearingRadius - 1.5);

  return (
    <group>
      {/* Whole-meadow ground catch plane (only active during Floor Draw Mode) to spawn a fresh patch anywhere */}
      {isFloorDrawMode && (
        <mesh
          position={[0, 0.015, 0]}
          rotation={[-Math.PI / 2, 0, 0]}
          onPointerDown={handleMeadowDrawSpotClick}
        >
          <circleGeometry args={[catchRadius, 48]} />
          <meshBasicMaterial transparent opacity={0} depthWrite={false} />
        </mesh>
      )}

      {/* Up to 8 Persistent Pooled Ground Ink Sketch Patches scattered across the 30m meadow */}
      {poolSnap.slots.map((slot) => {
        if (!slot.active) return null;
        const rt = runtimes[slot.slotIndex];
        const isActive = slot.slotIndex === poolSnap.activeSlotIndex;
        const half = slot.size / 2;

        return (
          <group
            key={slot.slotIndex}
            position={[slot.x, 0, slot.z]}
          >
            {/* Subtle pencil corner brackets ONLY on the active patch while actively drawing */}
            {isFloorDrawMode && isActive && (
              <group position={[0, 0.019, 0]}>
                {[
                  [-half, -half, 1, 1],
                  [half, -half, -1, 1],
                  [-half, half, 1, -1],
                  [half, half, -1, -1],
                ].map(([cx, cz, sx, sz], idx) => (
                  <group key={`fc_${slot.slotIndex}_${idx}`} position={[cx, 0, cz]}>
                    <mesh position={[sx * 0.14, 0, 0]} rotation={[-Math.PI / 2, 0, 0]}>
                      <planeGeometry args={[0.28, 0.026]} />
                      <meshBasicMaterial
                        color={ESPRESSO_INK}
                        transparent
                        opacity={0.38}
                        depthWrite={false}
                      />
                    </mesh>
                    <mesh position={[0, 0, sz * 0.14]} rotation={[-Math.PI / 2, 0, 0]}>
                      <planeGeometry args={[0.026, 0.28]} />
                      <meshBasicMaterial
                        color={ESPRESSO_INK}
                        transparent
                        opacity={0.38}
                        depthWrite={false}
                      />
                    </mesh>
                  </group>
                ))}
              </group>
            )}

            <mesh
              position={[0, 0.022 + slot.slotIndex * 0.0004, 0]}
              rotation={[-Math.PI / 2, 0, 0]}
              renderOrder={2 + slot.slotIndex * 0.01}
              onPointerDown={(e) => handlePatchPointerDown(slot.slotIndex, e)}
              onPointerMove={(e) => handlePatchPointerMove(slot.slotIndex, e)}
              onPointerUp={finishStroke}
              onPointerLeave={finishStroke}
            >
              <planeGeometry args={[slot.size, slot.size]} />
              <meshBasicMaterial
                ref={(mat) => {
                  meshMatRefs.current[slot.slotIndex] = mat;
                }}
                map={rt.texture}
                transparent
                opacity={rt.alpha}
                depthWrite={false}
                polygonOffset
                polygonOffsetFactor={-1}
                toneMapped={false}
              />
            </mesh>
          </group>
        );
      })}

      {/* Keep activeSlot reference used cleanly for debug/accessibility */}
      {activeSlot ? null : null}
    </group>
  );
}
