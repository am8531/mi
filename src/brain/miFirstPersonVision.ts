/**
 * Mi Clean First-Person Vision Hub (`miFirstPersonVision.ts`)
 * -----------------------------------------------------------
 * Coordinates Mi's head-mounted `miEyeCamera` offscreen 224x224 render buffer,
 * vertical WebGL Y-flip, live 3D->2D frustum bounding box projections with Tier B2
 * curiosity/salience %, CLIP top-3 visual interpretations, 3D Focus Line toggle,
 * and Mind Inspector visibility state — with zero per-frame React state churn.
 */

import { useEffect, useState } from 'react';
import type { EgocentricDirection, WorldObjectPerception } from './miWorldModel';

export const FIRST_PERSON_CAPTURE_SIZE = 224;

export interface ProjectedRect224 {
  x: number;
  y: number;
  w: number;
  h: number;
  cx: number;
  cy: number;
}

export interface ProjectedWorldBox {
  objectId: string;
  label: string;
  canonicalName: string;
  taughtNickname: string | null;
  category: WorldObjectPerception['category'];
  distance: number;
  relativeDir: EgocentricDirection;
  liveState: string;
  saliencePct: number; // 0..100 from Tier B2 curiosity + proximity + live activity
  isPrimaryFocus: boolean;
  isTaught: boolean;
  worldPos: [number, number, number];
  rect: ProjectedRect224;
}

export interface PrimaryAttentionFocus {
  objectId: string;
  label: string;
  canonicalName: string;
  taughtNickname: string | null;
  category: WorldObjectPerception['category'];
  worldPos: [number, number, number];
  distance: number;
  relativeDir: EgocentricDirection;
  liveState: string;
  saliencePct: number;
  isTaught: boolean;
}

export interface ClipInterpretationItem {
  label: string;
  score: number; // 0..1
  isUserTaught: boolean;
  source: 'clip' | 'world_prior';
}

export type MindInspectorTab = 'live' | 'vision' | 'memory' | 'engines';

export interface FirstPersonVisionSnapshot {
  frameRevision: number;
  frameTimestamp: number;
  projectedBoxes: ProjectedWorldBox[];
  primaryFocus: PrimaryAttentionFocus | null;
  clipInterpretations: ClipInterpretationItem[];
  lastClipAt: number | null;
  lastClipLatencyMs: number;
  lastClipBackend: string;
  isGlancing: boolean;
  lightingLabel: string;
  memoryMatchLabel: string | null;
  focusLineEnabled: boolean;
  inspectorOpen: boolean;
  activeTab: MindInspectorTab;
}

/**
 * Pure WebGL vertical Y-flip helper:
 * `gl.readRenderTargetPixels` returns rows bottom-to-top (row 0 = bottom edge),
 * whereas 2D Canvas `ImageData` and CLIP `RawImage` expect top-to-bottom (row 0 = top edge).
 */
export function flipRgbaRowsVertically(
  src: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  target?: Uint8ClampedArray,
): Uint8ClampedArray {
  const rowBytes = width * 4;
  const totalBytes = rowBytes * height;
  const out = target && target.length === totalBytes ? target : new Uint8ClampedArray(totalBytes);
  for (let y = 0; y < height; y++) {
    const srcRowStart = (height - 1 - y) * rowBytes;
    const dstRowStart = y * rowBytes;
    out.set(src.subarray(srcRowStart, srcRowStart + rowBytes), dstRowStart);
  }
  return out;
}

/**
 * Pure 3D->2D bounding box projection helper:
 * Converts projected NDC corners (`x, y, z` where `z` in `[-1, 1]` is inside the frustum)
 * into a clamped 2D rectangle on the `width x height` first-person canvas.
 */
export function projectBoxToCanvas224(
  ndcCorners: ReadonlyArray<{ x: number; y: number; z: number; inFront: boolean }>,
  width = FIRST_PERSON_CAPTURE_SIZE,
  height = FIRST_PERSON_CAPTURE_SIZE,
): { inView: boolean; rect: ProjectedRect224 } {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let anyInFront = false;

  for (let i = 0; i < ndcCorners.length; i++) {
    const c = ndcCorners[i];
    if (!c.inFront || !Number.isFinite(c.x) || !Number.isFinite(c.y)) continue;
    anyInFront = true;
    const sx = (c.x * 0.5 + 0.5) * width;
    const sy = (-c.y * 0.5 + 0.5) * height;
    if (sx < minX) minX = sx;
    if (sx > maxX) maxX = sx;
    if (sy < minY) minY = sy;
    if (sy > maxY) maxY = sy;
  }

  if (!anyInFront) {
    return { inView: false, rect: { x: 0, y: 0, w: 0, h: 0, cx: 0, cy: 0 } };
  }

  // Reject if completely outside the canvas frustum
  if (maxX < 2 || minX > width - 2 || maxY < 2 || minY > height - 2) {
    return { inView: false, rect: { x: 0, y: 0, w: 0, h: 0, cx: 0, cy: 0 } };
  }

  const x0 = Math.max(4, Math.min(width - 16, minX));
  const y0 = Math.max(4, Math.min(height - 16, minY));
  const x1 = Math.max(x0 + 18, Math.min(width - 4, maxX));
  const y1 = Math.max(y0 + 18, Math.min(height - 4, maxY));

  const w = Math.min(width - 8, Math.max(18, x1 - x0));
  const h = Math.min(height - 8, Math.max(18, y1 - y0));
  const x = Math.max(4, Math.min(width - 4 - w, x0));
  const y = Math.max(4, Math.min(height - 4 - h, y0));

  return {
    inView: true,
    rect: {
      x,
      y,
      w,
      h,
      cx: x + w * 0.5,
      cy: y + h * 0.5,
    },
  };
}

class MiFirstPersonVisionHub {
  private listeners = new Set<() => void>();
  private frameRgba224 = new Uint8ClampedArray(
    FIRST_PERSON_CAPTURE_SIZE * FIRST_PERSON_CAPTURE_SIZE * 4,
  );
  private hasFrame = false;
  private frameRevision = 0;
  private frameTimestamp = 0;
  private projectedBoxes: ProjectedWorldBox[] = [];
  private primaryFocus: PrimaryAttentionFocus | null = null;
  private clipInterpretations: ClipInterpretationItem[] = [];
  private lastClipAt: number | null = null;
  private lastClipLatencyMs = 0;
  private lastClipBackend = 'World Graph';
  private isGlancing = false;
  private lightingLabel = 'Golden Paper';
  private memoryMatchLabel: string | null = null;
  private focusLineEnabled = false;
  private inspectorOpen = false;
  private activeTab: MindInspectorTab = 'live';
  private glanceCallback: ((reason: string) => void) | null = null;
  private glanceWaiters: Array<(snap: FirstPersonVisionSnapshot) => void> = [];
  private snapshotCache: FirstPersonVisionSnapshot | null = null;

  public subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  private emit(): void {
    this.snapshotCache = {
      frameRevision: this.frameRevision,
      frameTimestamp: this.frameTimestamp,
      projectedBoxes: this.projectedBoxes,
      primaryFocus: this.primaryFocus,
      clipInterpretations: this.clipInterpretations,
      lastClipAt: this.lastClipAt,
      lastClipLatencyMs: this.lastClipLatencyMs,
      lastClipBackend: this.lastClipBackend,
      isGlancing: this.isGlancing,
      lightingLabel: this.lightingLabel,
      memoryMatchLabel: this.memoryMatchLabel,
      focusLineEnabled: this.focusLineEnabled,
      inspectorOpen: this.inspectorOpen,
      activeTab: this.activeTab,
    };
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot(): FirstPersonVisionSnapshot {
    if (!this.snapshotCache) this.emit();
    return this.snapshotCache!;
  }

  public getLatestFrameRgba(): Uint8ClampedArray | null {
    return this.hasFrame ? this.frameRgba224 : null;
  }

  public isVisionStreamNeeded(): boolean {
    return this.inspectorOpen && (this.activeTab === 'live' || this.activeTab === 'vision');
  }

  public isFocusLineEnabled(): boolean {
    return this.focusLineEnabled;
  }

  public setFocusLineEnabled(enabled: boolean): void {
    if (this.focusLineEnabled === enabled) return;
    this.focusLineEnabled = enabled;
    this.emit();
  }

  public setInspectorOpen(open: boolean): void {
    if (this.inspectorOpen === open) return;
    this.inspectorOpen = open;
    this.emit();
  }

  public toggleInspector(): void {
    this.inspectorOpen = !this.inspectorOpen;
    this.emit();
  }

  public setActiveTab(tab: MindInspectorTab | 'brain' | 'thoughts'): void {
    const normalized: MindInspectorTab =
      tab === 'brain' ? 'live' : tab === 'thoughts' ? 'memory' : tab;
    if (this.activeTab === normalized) return;
    this.activeTab = normalized;
    this.emit();
  }

  public bindGlanceTrigger(cb: ((reason: string) => void) | null): void {
    this.glanceCallback = cb;
  }

  public requestImmediateGlance(reason = 'manual'): void {
    if (this.glanceCallback) {
      this.glanceCallback(reason);
    }
  }

  /**
   * Triggers a fresh miEyeCamera -> CLIP glance and awaits completion (or fast timeout)
   * so Look-Before-You-Speak queries always inspect the live scene before replying.
   */
  public requestImmediateGlanceAsync(
    reason = 'perceive',
    timeoutMs = 1100,
  ): Promise<FirstPersonVisionSnapshot> {
    if (!this.glanceCallback) {
      return Promise.resolve(this.getSnapshot());
    }
    return new Promise((resolve) => {
      let settled = false;
      const done = (snap: FirstPersonVisionSnapshot) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolve(snap);
      };
      const timer = setTimeout(() => {
        const idx = this.glanceWaiters.indexOf(done);
        if (idx >= 0) this.glanceWaiters.splice(idx, 1);
        done(this.getSnapshot());
      }, timeoutMs);
      this.glanceWaiters.push(done);
      this.glanceCallback!(reason);
    });
  }

  public notifyGlanceCompleted(): void {
    if (this.glanceWaiters.length === 0) return;
    const snap = this.getSnapshot();
    const waiters = this.glanceWaiters.splice(0, this.glanceWaiters.length);
    for (const fn of waiters) fn(snap);
  }

  public setGlancing(active: boolean): void {
    if (this.isGlancing === active) return;
    this.isGlancing = active;
    this.emit();
  }

  public publishRenderedFrame(params: {
    flippedRgba: Uint8ClampedArray;
    projectedBoxes: ProjectedWorldBox[];
    primaryFocus: PrimaryAttentionFocus | null;
    lightingLabel: string;
    memoryMatchLabel: string | null;
  }): void {
    if (params.flippedRgba.length === this.frameRgba224.length) {
      this.frameRgba224.set(params.flippedRgba);
      this.hasFrame = true;
    }
    this.frameRevision += 1;
    this.frameTimestamp = Date.now();
    this.projectedBoxes = params.projectedBoxes;
    this.primaryFocus = params.primaryFocus;
    this.lightingLabel = params.lightingLabel;
    this.memoryMatchLabel = params.memoryMatchLabel;
    this.emit();
  }

  public publishPrimaryFocusOnly(
    primaryFocus: PrimaryAttentionFocus | null,
    lightingLabel: string,
    memoryMatchLabel: string | null,
  ): void {
    const prev = this.primaryFocus;
    const sameFocus =
      prev?.objectId === primaryFocus?.objectId &&
      prev?.saliencePct === primaryFocus?.saliencePct &&
      prev?.liveState === primaryFocus?.liveState &&
      this.lightingLabel === lightingLabel &&
      this.memoryMatchLabel === memoryMatchLabel;
    if (sameFocus) return;
    this.primaryFocus = primaryFocus;
    this.lightingLabel = lightingLabel;
    this.memoryMatchLabel = memoryMatchLabel;
    this.emit();
  }

  public publishClipInterpretations(params: {
    items: ClipInterpretationItem[];
    latencyMs: number;
    backend: string;
    memoryMatchLabel?: string | null;
  }): void {
    this.clipInterpretations = params.items.slice(0, 4);
    this.lastClipAt = Date.now();
    this.lastClipLatencyMs = params.latencyMs;
    this.lastClipBackend = params.backend;
    if (params.memoryMatchLabel !== undefined) {
      this.memoryMatchLabel = params.memoryMatchLabel;
    }
    this.isGlancing = false;
    this.emit();
    this.notifyGlanceCompleted();
  }

  public clearFocusIfMatching(
    predicate: (id: string, label: string, category?: string) => boolean,
  ): void {
    let changed = false;
    if (
      this.primaryFocus &&
      predicate(
        this.primaryFocus.objectId,
        this.primaryFocus.label || this.primaryFocus.canonicalName,
        this.primaryFocus.category,
      )
    ) {
      this.primaryFocus = null;
      changed = true;
    }
    const nextBoxes = this.projectedBoxes.filter(
      (b) => !predicate(b.objectId, b.label, b.category),
    );
    if (nextBoxes.length !== this.projectedBoxes.length) {
      this.projectedBoxes = nextBoxes;
      changed = true;
    }
    const nextClips = this.clipInterpretations.filter(
      (c) => !predicate(c.label, c.label, undefined),
    );
    if (nextClips.length !== this.clipInterpretations.length) {
      this.clipInterpretations = nextClips;
      changed = true;
    }
    if (changed) {
      this.emit();
    }
  }
}

export const miFirstPersonVision = new MiFirstPersonVisionHub();

export function useFirstPersonVision(): FirstPersonVisionSnapshot {
  const [snap, setSnap] = useState<FirstPersonVisionSnapshot>(() =>
    miFirstPersonVision.getSnapshot(),
  );
  useEffect(() => {
    setSnap(miFirstPersonVision.getSnapshot());
    return miFirstPersonVision.subscribe(() => {
      setSnap(miFirstPersonVision.getSnapshot());
    });
  }, []);
  return snap;
}
