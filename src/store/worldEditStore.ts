import { useSyncExternalStore } from 'react';
import type { BuiltInPropKind, WorldProp } from '../types';
import { LANDMARKS, registerWorldEditNavigationHooks } from '../utils/navigation';
import { DEFAULT_MI_TUNE_CONFIG, miConfigRef, miTuneStore } from '../config/miTuneConfig';
import {
  clampCoordToClearing,
  clampEditableTransform,
  computeDuplicateOffset,
  computeSpawnInFrontOfCamera,
  degToRadNormalized,
  pushUndoHistory,
  snapValueToGrid,
  WORLD_EDIT_MAX_UNDO,
  type EditableTransform,
} from '../scene/worldEditMath';
import {
  computeCombinedSpaceScaleFactor,
  computeDynamicPropSpreadPosition,
  computeScenicSpreadLayout,
  scaleUnlockedPropPosition,
} from '../scene/worldSpaceMath';
import { worldStore } from './worldStore';

export const WORLD_LAYOUT_STORAGE_KEY = 'mi_world_layout_v1';

export type BuiltInGroundPropId =
  | 'carousel'
  | 'easel'
  | 'bench'
  | 'mailbox'
  | 'puddle'
  | 'streetlamp'
  | 'tree'
  | 'garden'
  | 'books'
  | 'fence'
  | 'sprout'
  | 'blocks'
  | 'gazebo'
  | 'lantern'
  | 'chimes'
  | 'pinwheel'
  | 'telescope'
  | 'picnic'
  | 'blocks_pile';

export interface BuiltInGroundPropDef {
  id: BuiltInGroundPropId;
  label: string;
  landmarkKey?: string;
  spawnEquivalentKind: BuiltInPropKind;
  defaultTransform: EditableTransform;
}

export const BUILT_IN_GROUND_PROPS: readonly BuiltInGroundPropDef[] = [
  {
    id: 'carousel',
    label: 'Carousel Music Box',
    landmarkKey: 'carousel',
    spawnEquivalentKind: 'music_box',
    defaultTransform: {
      x: LANDMARKS.carousel.x,
      y: 0,
      z: LANDMARKS.carousel.z,
      rotY: 0,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'easel',
    label: 'Painting Easel',
    landmarkKey: 'easel',
    spawnEquivalentKind: 'sticky_note',
    defaultTransform: {
      x: -3.85,
      y: 0,
      z: -2.1,
      rotY: 0.52,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'bench',
    label: 'Park Bench',
    landmarkKey: 'bench',
    spawnEquivalentKind: 'teacup',
    defaultTransform: {
      x: 4.75,
      y: 0,
      z: -3.9,
      rotY: -0.65,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'gazebo',
    label: 'Lantern Gazebo',
    landmarkKey: 'gazebo',
    spawnEquivalentKind: 'bell',
    defaultTransform: {
      x: 4.75,
      y: 0,
      z: -3.9,
      rotY: -0.65,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'mailbox',
    label: 'Garden Mailbox',
    landmarkKey: 'mailbox',
    spawnEquivalentKind: 'sticky_note',
    defaultTransform: {
      x: LANDMARKS.mailbox.x,
      y: 0,
      z: LANDMARKS.mailbox.z,
      rotY: -1.05,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'puddle',
    label: 'Paper Boat Puddle',
    landmarkKey: 'puddle',
    spawnEquivalentKind: 'paper_plane',
    defaultTransform: {
      x: LANDMARKS.puddle.x,
      y: 0,
      z: LANDMARKS.puddle.z,
      rotY: 0,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'streetlamp',
    label: 'Ink Streetlamp',
    landmarkKey: 'lamp',
    spawnEquivalentKind: 'bell',
    defaultTransform: {
      x: LANDMARKS.lamp.x,
      y: 0,
      z: LANDMARKS.lamp.z,
      rotY: -0.45,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'tree',
    label: 'Ink Blossom Tree',
    landmarkKey: 'tree',
    spawnEquivalentKind: 'pinwheel',
    defaultTransform: {
      x: -3.35,
      y: 0,
      z: -5.55,
      rotY: 0.52,
      scale: 0.76,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'garden',
    label: 'Flower Garden Patch',
    landmarkKey: 'garden',
    spawnEquivalentKind: 'pinwheel',
    defaultTransform: {
      x: LANDMARKS.garden.x,
      y: 0,
      z: LANDMARKS.garden.z,
      rotY: 0,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'books',
    label: 'Stacked Storybooks',
    landmarkKey: 'books',
    spawnEquivalentKind: 'sticky_note',
    defaultTransform: {
      x: 2.95,
      y: 0,
      z: 1.55,
      rotY: -0.45,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'fence',
    label: 'Paper Fence',
    spawnEquivalentKind: 'pinwheel',
    defaultTransform: {
      x: -5.45,
      y: 0,
      z: 0.55,
      rotY: 1.38,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'sprout',
    label: 'Potted Sprout',
    landmarkKey: 'sprout',
    spawnEquivalentKind: 'teacup',
    defaultTransform: {
      x: -2.55,
      y: 0,
      z: -2.55,
      rotY: 0,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'blocks',
    label: 'Stacked Paper Blocks',
    spawnEquivalentKind: 'dice',
    defaultTransform: {
      x: 2.95,
      y: 0,
      z: -2.15,
      rotY: 0,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'lantern',
    label: 'Warm Portable Lantern',
    spawnEquivalentKind: 'bell',
    defaultTransform: {
      x: 3.15,
      y: 0,
      z: -3.2,
      rotY: 0,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'chimes',
    label: 'Meadow Chimes',
    landmarkKey: 'chimes',
    spawnEquivalentKind: 'bell',
    defaultTransform: {
      x: LANDMARKS.chimes.x,
      y: 0,
      z: LANDMARKS.chimes.z,
      rotY: 0.42,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'pinwheel',
    label: 'Paper Pinwheel Patch',
    landmarkKey: 'pinwheel',
    spawnEquivalentKind: 'pinwheel',
    defaultTransform: {
      x: LANDMARKS.pinwheel.x,
      y: 0,
      z: LANDMARKS.pinwheel.z,
      rotY: -0.32,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'telescope',
    label: 'Stargazing Telescope',
    landmarkKey: 'telescope',
    spawnEquivalentKind: 'telescope',
    defaultTransform: {
      x: LANDMARKS.telescope.x,
      y: 0,
      z: LANDMARKS.telescope.z,
      rotY: 0.35,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'picnic',
    label: 'Cozy Picnic Blanket',
    landmarkKey: 'picnic',
    spawnEquivalentKind: 'teacup',
    defaultTransform: {
      x: LANDMARKS.picnic.x,
      y: 0,
      z: LANDMARKS.picnic.z,
      rotY: 0.48,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
  {
    id: 'blocks_pile',
    label: 'Toy Blocks Cluster',
    landmarkKey: 'blocks_pile',
    spawnEquivalentKind: 'dice',
    defaultTransform: {
      x: LANDMARKS.blocks_pile.x,
      y: 0,
      z: LANDMARKS.blocks_pile.z,
      rotY: -0.25,
      scale: 1,
      hidden: false,
      locked: false,
    },
  },
];

export const BUILT_IN_PROP_MAP: Record<BuiltInGroundPropId, BuiltInGroundPropDef> =
  Object.fromEntries(BUILT_IN_GROUND_PROPS.map((d) => [d.id, d])) as Record<
    BuiltInGroundPropId,
    BuiltInGroundPropDef
  >;

export const SPAWNABLE_PROP_CATALOG: ReadonlyArray<{
  kind: BuiltInPropKind;
  label: string;
  color: string;
}> = [
  { kind: 'ball', label: 'Bouncy Ball', color: '#f4f2ec' },
  { kind: 'teacup', label: 'Warm Teacup', color: '#f3f1eb' },
  { kind: 'music_box', label: 'Mini Carousel', color: '#d85f70' },
  { kind: 'pinwheel', label: 'Paper Pinwheel', color: '#7fa2d8' },
  { kind: 'paper_plane', label: 'Paper Plane', color: '#f7f5ef' },
  { kind: 'dice', label: 'Sketch Dice', color: '#faf8f2' },
  { kind: 'bell', label: 'Brass Bell', color: '#d4b46a' },
  { kind: 'telescope', label: 'Telescope', color: '#3b426b' },
  { kind: 'bubble_wand', label: 'Bubble Wand', color: '#9ab6d8' },
  { kind: 'ukulele', label: 'Ukulele', color: '#c48d63' },
  { kind: 'sticky_note', label: 'Paper Note', color: '#faf4dd' },
];

export interface DynamicPropEditMeta {
  y: number;
  rotY: number;
  scale: number;
  locked: boolean;
}

interface LayoutUndoSnapshot {
  builtIn: Record<BuiltInGroundPropId, EditableTransform>;
  dynamicProps: WorldProp[];
  dynamicMeta: Record<string, DynamicPropEditMeta>;
  label: string;
}

export interface WorldEditSnapshot {
  editMode: boolean;
  gridSnap: boolean;
  selectedId: string | null;
  draggingId: string | null;
  addDrawerOpen: boolean;
  undoCount: number;
  undoToast: string | null;
  builtIn: Record<BuiltInGroundPropId, EditableTransform>;
  dynamicMeta: Record<string, DynamicPropEditMeta>;
  layoutRevision: number;
}

export interface SelectedEditableInfo {
  id: string;
  label: string;
  isBuiltIn: boolean;
  transform: EditableTransform;
}

function buildDefaultBuiltInMap(
  clearingRadius = DEFAULT_MI_TUNE_CONFIG.world.clearingRadius,
  propSpread = DEFAULT_MI_TUNE_CONFIG.world.propSpread,
): Record<BuiltInGroundPropId, EditableTransform> {
  const scenic = computeScenicSpreadLayout(clearingRadius, propSpread);
  const out = {} as Record<BuiltInGroundPropId, EditableTransform>;
  for (const def of BUILT_IN_GROUND_PROPS) {
    const zone = scenic[def.id];
    out[def.id] = {
      ...def.defaultTransform,
      x: zone ? zone.x : def.defaultTransform.x,
      z: zone ? zone.z : def.defaultTransform.z,
      rotY: zone ? zone.rotY : def.defaultTransform.rotY,
    };
  }
  return out;
}

function cloneBuiltInMap(
  map: Record<BuiltInGroundPropId, EditableTransform>,
): Record<BuiltInGroundPropId, EditableTransform> {
  const out = {} as Record<BuiltInGroundPropId, EditableTransform>;
  for (const def of BUILT_IN_GROUND_PROPS) {
    out[def.id] = { ...(map[def.id] ?? def.defaultTransform) };
  }
  return out;
}

function cloneDynamicMetaMap(
  map: Record<string, DynamicPropEditMeta>,
): Record<string, DynamicPropEditMeta> {
  const out: Record<string, DynamicPropEditMeta> = {};
  for (const [k, v] of Object.entries(map)) {
    out[k] = { ...v };
  }
  return out;
}

function cloneProps(props: WorldProp[]): WorldProp[] {
  return props.map((p) => ({
    ...p,
    position: [p.position[0], p.position[1], p.position[2]],
  }));
}

function loadPersistedLayout(): {
  builtIn: Record<BuiltInGroundPropId, EditableTransform>;
  dynamicMeta: Record<string, DynamicPropEditMeta>;
  needsPersist: boolean;
} {
  const clearing = miConfigRef.current.world.clearingRadius;
  const spread = miConfigRef.current.world.propSpread;
  const defaults = buildDefaultBuiltInMap(clearing, spread);
  const dynamicMeta: Record<string, DynamicPropEditMeta> = {};
  let needsPersist = false;
  if (typeof window === 'undefined' || !window.localStorage) {
    return { builtIn: defaults, dynamicMeta, needsPersist };
  }
  try {
    const raw = window.localStorage.getItem(WORLD_LAYOUT_STORAGE_KEY);
    if (!raw) return { builtIn: defaults, dynamicMeta, needsPersist };
    const parsed = JSON.parse(raw) as {
      vastMeadowMigrated?: boolean;
      builtIn?: Partial<Record<string, Partial<EditableTransform>>>;
      dynamicMeta?: Record<string, Partial<DynamicPropEditMeta>>;
    };
    const isLegacyLayout = parsed.vastMeadowMigrated !== true;
    if (isLegacyLayout) {
      needsPersist = true;
    }
    if (parsed.builtIn && typeof parsed.builtIn === 'object') {
      const scenic30 = isLegacyLayout ? computeScenicSpreadLayout(clearing, spread) : null;
      for (const def of BUILT_IN_GROUND_PROPS) {
        const saved = parsed.builtIn[def.id];
        if (!saved || typeof saved !== 'object') continue;
        const isLocked = Boolean(saved.locked);
        // One-time migration: spread unlocked legacy props into the new 30m scenic layout,
        // while strictly preserving every locked prop's exact position/rotation!
        const useMigratedZone = isLegacyLayout && !isLocked && scenic30 && scenic30[def.id] && def.id !== 'fence';
        const migratedZone = useMigratedZone ? scenic30[def.id] : null;
        defaults[def.id] = clampEditableTransform(
          {
            x: migratedZone
              ? migratedZone.x
              : typeof saved.x === 'number'
                ? saved.x
                : defaults[def.id].x,
            y: typeof saved.y === 'number' ? saved.y : def.defaultTransform.y,
            z: migratedZone
              ? migratedZone.z
              : typeof saved.z === 'number'
                ? saved.z
                : defaults[def.id].z,
            rotY: migratedZone
              ? migratedZone.rotY
              : typeof saved.rotY === 'number'
                ? saved.rotY
                : def.defaultTransform.rotY,
            scale: typeof saved.scale === 'number' ? saved.scale : def.defaultTransform.scale,
            hidden: Boolean(saved.hidden),
            locked: isLocked,
          },
          clearing,
        );
      }
    }
    if (parsed.dynamicMeta && typeof parsed.dynamicMeta === 'object') {
      for (const [id, m] of Object.entries(parsed.dynamicMeta)) {
        if (!m || typeof m !== 'object') continue;
        dynamicMeta[id] = {
          y: typeof m.y === 'number' && Number.isFinite(m.y) ? Math.max(-0.25, Math.min(2.0, m.y)) : 0,
          rotY: typeof m.rotY === 'number' && Number.isFinite(m.rotY) ? m.rotY : 0,
          scale:
            typeof m.scale === 'number' && Number.isFinite(m.scale)
              ? Math.max(0.35, Math.min(2.25, m.scale))
              : 1,
          locked: Boolean(m.locked),
        };
      }
    }
  } catch {
    /* ignore malformed saved layout */
  }
  return { builtIn: defaults, dynamicMeta, needsPersist };
}

class WorldEditStore {
  // STRICTLY OPT-IN: editMode ALWAYS initializes to false!
  private editMode = false;
  private gridSnap = false;
  private selectedId: string | null = null;
  private draggingId: string | null = null;
  private addDrawerOpen = false;
  private undoToast: string | null = null;
  private undoToastTimer: ReturnType<typeof setTimeout> | null = null;
  private builtIn: Record<BuiltInGroundPropId, EditableTransform>;
  private dynamicMeta: Record<string, DynamicPropEditMeta>;
  private undoStack: LayoutUndoSnapshot[] = [];
  private layoutRevision = 0;
  private saveTimer: ReturnType<typeof setTimeout> | null = null;
  private listeners = new Set<() => void>();
  private snapshotCache: WorldEditSnapshot | null = null;

  // Baseline anchors for lossless reversible auto-scaling when Space Radius / Prop Spread sliders move
  private spaceAnchorRadius = DEFAULT_MI_TUNE_CONFIG.world.clearingRadius;
  private spaceAnchorSpread = DEFAULT_MI_TUNE_CONFIG.world.propSpread;
  private spaceAnchorsBuiltIn: Record<string, { x: number; z: number }> = {};
  private spaceAnchorsDynamic: Record<string, { x: number; z: number }> = {};
  private lastSyncedRadius = miConfigRef.current.world.clearingRadius;
  private lastSyncedSpread = miConfigRef.current.world.propSpread;

  // Live camera pose updated by CameraRig (zero allocations) for front-of-camera prop spawning
  public cameraWorldPos: [number, number, number] = [0, 2.4, 5.8];
  public cameraWorldForward: [number, number, number] = [0, 0, -1];

  // Optional hook invoked when entering Ground Edit Mode so autonomous solo activities yield instantly
  public onEnterEditMode: (() => void) | null = null;

  constructor() {
    const loaded = loadPersistedLayout();
    this.builtIn = loaded.builtIn;
    this.dynamicMeta = loaded.dynamicMeta;
    this.captureSpaceAnchors();
    if (loaded.needsPersist) {
      this.schedulePersist();
    }
    miTuneStore.subscribe(() => {
      const nextR = miConfigRef.current.world.clearingRadius;
      const nextS = miConfigRef.current.world.propSpread;
      if (
        Math.abs(nextR - this.lastSyncedRadius) > 0.001 ||
        Math.abs(nextS - this.lastSyncedSpread) > 0.001
      ) {
        this.lastSyncedRadius = nextR;
        this.lastSyncedSpread = nextS;
        this.applySpaceScale(nextR, nextS);
      }
    });
  }

  private captureSpaceAnchors(): void {
    this.spaceAnchorRadius = miConfigRef.current.world.clearingRadius;
    this.spaceAnchorSpread = miConfigRef.current.world.propSpread;
    const builtInAnchors: Record<string, { x: number; z: number }> = {};
    for (const def of BUILT_IN_GROUND_PROPS) {
      const t = this.builtIn[def.id] ?? def.defaultTransform;
      builtInAnchors[def.id] = { x: t.x, z: t.z };
    }
    this.spaceAnchorsBuiltIn = builtInAnchors;

    const dynAnchors: Record<string, { x: number; z: number }> = {};
    const props = worldStore.getState().props;
    for (let i = 0; i < props.length; i++) {
      const p = props[i];
      dynAnchors[p.id] = { x: p.position[0], z: p.position[2] };
    }
    this.spaceAnchorsDynamic = dynAnchors;
  }

  public subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  private emit(): void {
    this.snapshotCache = {
      editMode: this.editMode,
      gridSnap: this.gridSnap,
      selectedId: this.selectedId,
      draggingId: this.draggingId,
      addDrawerOpen: this.addDrawerOpen,
      undoCount: this.undoStack.length,
      undoToast: this.undoToast,
      builtIn: this.builtIn,
      dynamicMeta: this.dynamicMeta,
      layoutRevision: this.layoutRevision,
    };
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot(): WorldEditSnapshot {
    if (!this.snapshotCache) this.emit();
    return this.snapshotCache!;
  }

  public isEditMode(): boolean {
    return this.editMode;
  }

  public isGridSnapEnabled(): boolean {
    return this.gridSnap;
  }

  public getDraggingId(): string | null {
    return this.draggingId;
  }

  public isBuiltInId(id: string): id is BuiltInGroundPropId {
    return id in BUILT_IN_PROP_MAP;
  }

  public getBuiltInTransform(id: BuiltInGroundPropId): EditableTransform {
    return this.builtIn[id] ?? BUILT_IN_PROP_MAP[id].defaultTransform;
  }

  public getDynamicMeta(id: string): DynamicPropEditMeta {
    return this.dynamicMeta[id] ?? { y: 0, rotY: 0, scale: 1, locked: false };
  }

  /**
   * Returns effective XZ position of a built-in landmark (respecting Edit Mode moves)
   * so Mi's navigation, gaze, and Active Inference always target moved landmarks.
   */
  public getEffectiveLandmarkXZ(id: BuiltInGroundPropId): { x: number; z: number; hidden: boolean } {
    const t = this.getBuiltInTransform(id);
    return { x: t.x, z: t.z, hidden: t.hidden };
  }

  public getSelectedInfo(): SelectedEditableInfo | null {
    const id = this.selectedId;
    if (!id) return null;
    if (this.isBuiltInId(id)) {
      const def = BUILT_IN_PROP_MAP[id];
      return {
        id,
        label: def.label,
        isBuiltIn: true,
        transform: { ...this.builtIn[id] },
      };
    }
    const prop = worldStore.getState().props.find((p) => p.id === id);
    if (!prop) return null;
    const meta = this.getDynamicMeta(id);
    return {
      id: prop.id,
      label: prop.name,
      isBuiltIn: false,
      transform: {
        x: prop.position[0],
        y: meta.y,
        z: prop.position[2],
        rotY: meta.rotY,
        scale: meta.scale,
        hidden: false,
        locked: meta.locked,
      },
    };
  }

  public getHiddenBuiltInProps(): BuiltInGroundPropDef[] {
    return BUILT_IN_GROUND_PROPS.filter((def) => def.id !== 'fence' && this.builtIn[def.id]?.hidden);
  }

  private schedulePersist(): void {
    if (typeof window === 'undefined' || !window.localStorage) return;
    if (this.saveTimer) clearTimeout(this.saveTimer);
    this.saveTimer = setTimeout(() => {
      this.saveTimer = null;
      try {
        window.localStorage.setItem(
          WORLD_LAYOUT_STORAGE_KEY,
          JSON.stringify({
            version: 1,
            vastMeadowMigrated: true,
            builtIn: this.builtIn,
            dynamicMeta: this.dynamicMeta,
          }),
        );
      } catch {
        /* ignore quota / privacy errors */
      }
    }, 240);
  }

  private showUndoToast(message: string): void {
    this.undoToast = message;
    if (this.undoToastTimer) clearTimeout(this.undoToastTimer);
    this.undoToastTimer = setTimeout(() => {
      this.undoToastTimer = null;
      this.undoToast = null;
      this.emit();
    }, 5200);
  }

  public clearUndoToast(): void {
    if (this.undoToastTimer) {
      clearTimeout(this.undoToastTimer);
      this.undoToastTimer = null;
    }
    if (this.undoToast !== null) {
      this.undoToast = null;
      this.emit();
    }
  }

  public pushUndoCheckpoint(label: string): void {
    this.undoStack = pushUndoHistory(
      this.undoStack,
      {
        builtIn: cloneBuiltInMap(this.builtIn),
        dynamicProps: cloneProps(worldStore.getState().props),
        dynamicMeta: cloneDynamicMetaMap(this.dynamicMeta),
        label,
      },
      WORLD_EDIT_MAX_UNDO,
    );
  }

  public setEditMode(enabled: boolean): void {
    if (this.editMode === enabled) return;
    this.editMode = enabled;
    if (enabled) {
      worldStore.setDrawMode(false);
      worldStore.setActiveDrawer('none');
      this.onEnterEditMode?.();
    } else {
      this.selectedId = null;
      this.draggingId = null;
      this.addDrawerOpen = false;
      worldStore.setDraggingProp(false);
    }
    this.emit();
  }

  public toggleEditMode(): void {
    this.setEditMode(!this.editMode);
  }

  public toggleGridSnap(): void {
    this.gridSnap = !this.gridSnap;
    this.emit();
  }

  public setAddDrawerOpen(open: boolean): void {
    if (this.addDrawerOpen === open) return;
    this.addDrawerOpen = open;
    this.emit();
  }

  public selectObject(id: string | null): void {
    if (this.selectedId === id) return;
    this.selectedId = id;
    if (id) {
      this.addDrawerOpen = false;
    }
    this.emit();
  }

  public beginDrag(id: string): boolean {
    if (!this.editMode) return false;
    if (this.isObjectLocked(id)) return false;
    this.pushUndoCheckpoint('Move prop');
    this.selectedId = id;
    this.draggingId = id;
    worldStore.setDraggingProp(true);
    this.emit();
    return true;
  }

  public dragToXZ(id: string, rawX: number, rawZ: number): void {
    if (!this.editMode || this.draggingId !== id) return;
    if (this.isObjectLocked(id)) return;
    const clearing = miConfigRef.current.world.clearingRadius;
    const sx = snapValueToGrid(rawX, this.gridSnap);
    const sz = snapValueToGrid(rawZ, this.gridSnap);
    const clamped = clampCoordToClearing(sx, sz, clearing);
    this.applyTransformInternal(id, { x: clamped.x, z: clamped.z }, false);
  }

  public endDrag(): void {
    if (!this.draggingId) return;
    this.draggingId = null;
    worldStore.setDraggingProp(false);
    this.captureSpaceAnchors();
    this.schedulePersist();
    this.emit();
  }

  public isObjectLocked(id: string): boolean {
    if (this.isBuiltInId(id)) {
      return Boolean(this.builtIn[id]?.locked);
    }
    return Boolean(this.dynamicMeta[id]?.locked);
  }

  private applyTransformInternal(
    id: string,
    patch: Partial<EditableTransform>,
    recordUndo: boolean,
    undoLabel = 'Edit prop',
  ): void {
    const clearing = miConfigRef.current.world.clearingRadius;
    if (this.isBuiltInId(id)) {
      const cur = this.getBuiltInTransform(id);
      if (cur.locked && patch.locked === undefined) return;
      if (recordUndo) this.pushUndoCheckpoint(undoLabel);
      const next = clampEditableTransform({ ...cur, ...patch }, clearing);
      this.builtIn = { ...this.builtIn, [id]: next };
      if (!this.draggingId) {
        this.captureSpaceAnchors();
      }
      this.layoutRevision += 1;
      this.schedulePersist();
      this.emit();
      return;
    }

    const st = worldStore.getState();
    const existing = st.props.find((p) => p.id === id);
    if (!existing) return;
    const curMeta = this.getDynamicMeta(id);
    if (curMeta.locked && patch.locked === undefined) return;
    if (recordUndo) this.pushUndoCheckpoint(undoLabel);

    const merged = clampEditableTransform(
      {
        x: patch.x ?? existing.position[0],
        y: patch.y ?? curMeta.y,
        z: patch.z ?? existing.position[2],
        rotY: patch.rotY ?? curMeta.rotY,
        scale: patch.scale ?? curMeta.scale,
        hidden: false,
        locked: patch.locked ?? curMeta.locked,
      },
      clearing,
    );

    if (
      merged.x !== existing.position[0] ||
      merged.y !== existing.position[1] ||
      merged.z !== existing.position[2]
    ) {
      worldStore.moveProp(id, [merged.x, merged.y, merged.z]);
    }
    this.dynamicMeta = {
      ...this.dynamicMeta,
      [id]: {
        y: merged.y,
        rotY: merged.rotY,
        scale: merged.scale,
        locked: merged.locked,
      },
    };
    if (!this.draggingId) {
      this.captureSpaceAnchors();
    }
    this.layoutRevision += 1;
    this.schedulePersist();
    this.emit();
  }

  public updateSelectedTransform(
    patch: Partial<EditableTransform>,
    recordUndo = true,
    label = 'Adjust prop',
  ): void {
    if (!this.selectedId) return;
    this.applyTransformInternal(this.selectedId, patch, recordUndo, label);
  }

  public nudgeSelectedXZ(dx: number, dz: number): void {
    const info = this.getSelectedInfo();
    if (!info || info.transform.locked) return;
    this.applyTransformInternal(
      info.id,
      { x: info.transform.x + dx, z: info.transform.z + dz },
      true,
      'Nudge prop',
    );
  }

  public snapSelectedToGround(): void {
    const info = this.getSelectedInfo();
    if (!info || info.transform.locked) return;
    this.applyTransformInternal(info.id, { y: 0 }, true, 'Snap to ground');
  }

  public rotateSelectedByDeg(deltaDeg: number): void {
    const info = this.getSelectedInfo();
    if (!info || info.transform.locked) return;
    const nextRad = info.transform.rotY + degToRadNormalized(deltaDeg);
    this.applyTransformInternal(info.id, { rotY: nextRad }, true, 'Rotate prop');
  }

  public resetSelectedScale(): void {
    const info = this.getSelectedInfo();
    if (!info || info.transform.locked) return;
    const defaultScale = this.isBuiltInId(info.id)
      ? BUILT_IN_PROP_MAP[info.id].defaultTransform.scale
      : 1;
    this.applyTransformInternal(info.id, { scale: defaultScale }, true, 'Reset scale');
  }

  public toggleLockSelected(): void {
    const info = this.getSelectedInfo();
    if (!info) return;
    this.applyTransformInternal(
      info.id,
      { locked: !info.transform.locked },
      true,
      info.transform.locked ? 'Unlock prop' : 'Lock prop',
    );
  }

  public duplicateSelected(): void {
    const info = this.getSelectedInfo();
    if (!info) return;
    const clearing = miConfigRef.current.world.clearingRadius;
    const offset = computeDuplicateOffset(info.transform.x, info.transform.z, clearing, this.gridSnap);
    this.pushUndoCheckpoint(`Duplicate ${info.label}`);

    let kind: BuiltInPropKind = 'ball';
    let color = '#e9e5dc';
    let name = `${info.label} Copy`;

    if (this.isBuiltInId(info.id)) {
      const def = BUILT_IN_PROP_MAP[info.id];
      kind = def.spawnEquivalentKind;
      name = `${def.label} (Mini)`;
    } else {
      const src = worldStore.getState().props.find((p) => p.id === info.id);
      if (src) {
        kind = src.kind === 'standee' ? 'sticky_note' : src.kind;
        color = src.accentColor || '#e9e5dc';
        name = src.name;
      }
    }

    const created = worldStore.addProp({
      kind,
      name,
      color,
      position: [offset.x, info.transform.y, offset.z],
    });
    this.dynamicMeta = {
      ...this.dynamicMeta,
      [created.id]: {
        y: info.transform.y,
        rotY: info.transform.rotY,
        scale: info.transform.scale,
        locked: false,
      },
    };
    this.selectedId = created.id;
    this.layoutRevision += 1;
    this.schedulePersist();
    this.emit();
  }

  public deleteSelected(): boolean {
    const info = this.getSelectedInfo();
    if (!info || info.transform.locked) return false;
    this.pushUndoCheckpoint(`Delete ${info.label}`);

    if (this.isBuiltInId(info.id)) {
      this.builtIn = {
        ...this.builtIn,
        [info.id]: { ...this.builtIn[info.id], hidden: true },
      };
    } else {
      worldStore.removeProp(info.id);
      const nextMeta = { ...this.dynamicMeta };
      delete nextMeta[info.id];
      this.dynamicMeta = nextMeta;
    }

    this.selectedId = null;
    this.layoutRevision += 1;
    this.showUndoToast(`Removed ${info.label}`);
    this.schedulePersist();
    this.emit();
    this.onPropRemoved?.(info.id, info.label);
    return true;
  }

  public onPropRemoved?: (id: string, label: string) => void;

  public restoreBuiltInProp(id: BuiltInGroundPropId): void {
    const cur = this.getBuiltInTransform(id);
    if (!cur.hidden) {
      this.selectedId = id;
      this.addDrawerOpen = false;
      this.emit();
      return;
    }
    this.pushUndoCheckpoint(`Restore ${BUILT_IN_PROP_MAP[id].label}`);
    this.builtIn = {
      ...this.builtIn,
      [id]: { ...cur, hidden: false },
    };
    this.selectedId = id;
    this.addDrawerOpen = false;
    this.layoutRevision += 1;
    this.schedulePersist();
    this.emit();
  }

  public spawnPropInFrontOfCamera(kind: BuiltInPropKind, label: string, color: string): WorldProp {
    this.pushUndoCheckpoint(`Add ${label}`);
    const clearing = miConfigRef.current.world.clearingRadius;
    const pos = computeSpawnInFrontOfCamera(
      this.cameraWorldPos,
      this.cameraWorldForward,
      clearing,
      3.1,
      this.gridSnap,
    );
    const created = worldStore.addProp({
      kind,
      name: label,
      color,
      position: pos,
    });
    this.dynamicMeta = {
      ...this.dynamicMeta,
      [created.id]: { y: 0, rotY: 0, scale: 1, locked: false },
    };
    this.selectedId = created.id;
    this.addDrawerOpen = false;
    this.captureSpaceAnchors();
    this.layoutRevision += 1;
    this.schedulePersist();
    this.emit();
    return created;
  }

  /**
   * Smoothly scales radial (x, z) positions of all UNLOCKED built-in & dynamic props
   * when clearingRadius or propSpread changes (when autoScaleUnlockedProps is ON).
   * Preserves scale, y, rotY, center courtyard clearance (>= 1.6m), and NEVER moves locked props.
   */
  public applySpaceScale(nextRadius: number, nextSpread: number, force = false): void {
    const autoScale = force || miConfigRef.current.world.autoScaleUnlockedProps;
    const factor = computeCombinedSpaceScaleFactor(
      nextRadius,
      nextSpread,
      this.spaceAnchorRadius,
      this.spaceAnchorSpread,
    );

    let builtInChanged = false;
    const nextBuiltIn = { ...this.builtIn };
    for (const def of BUILT_IN_GROUND_PROPS) {
      if (def.id === 'fence') continue;
      const cur = this.builtIn[def.id] ?? def.defaultTransform;
      if (cur.locked) continue;

      if (autoScale) {
        const anchor = this.spaceAnchorsBuiltIn[def.id] ?? { x: cur.x, z: cur.z };
        const scaled = scaleUnlockedPropPosition(anchor.x, anchor.z, factor, nextRadius);
        if (scaled.x !== cur.x || scaled.z !== cur.z) {
          nextBuiltIn[def.id] = { ...cur, x: scaled.x, z: scaled.z };
          builtInChanged = true;
        }
      } else {
        const clamped = clampCoordToClearing(cur.x, cur.z, nextRadius);
        if (clamped.x !== cur.x || clamped.z !== cur.z) {
          nextBuiltIn[def.id] = { ...cur, x: clamped.x, z: clamped.z };
          builtInChanged = true;
        }
      }
    }

    let dynChanged = false;
    const curProps = worldStore.getState().props;
    const nextProps = curProps.map((p) => {
      const meta = this.getDynamicMeta(p.id);
      if (meta.locked) return p;
      if (autoScale) {
        const anchor = this.spaceAnchorsDynamic[p.id] ?? { x: p.position[0], z: p.position[2] };
        const scaled = scaleUnlockedPropPosition(anchor.x, anchor.z, factor, nextRadius);
        if (scaled.x !== p.position[0] || scaled.z !== p.position[2]) {
          dynChanged = true;
          return {
            ...p,
            position: [scaled.x, p.position[1], scaled.z] as [number, number, number],
          };
        }
        return p;
      }
      const clamped = clampCoordToClearing(p.position[0], p.position[2], nextRadius);
      if (clamped.x !== p.position[0] || clamped.z !== p.position[2]) {
        dynChanged = true;
        return {
          ...p,
          position: [clamped.x, p.position[1], clamped.z] as [number, number, number],
        };
      }
      return p;
    });

    if (builtInChanged) {
      this.builtIn = nextBuiltIn;
    }
    if (dynChanged) {
      worldStore.replaceAllProps(nextProps);
    }
    if (builtInChanged || dynChanged) {
      this.layoutRevision += 1;
      this.schedulePersist();
      this.emit();
    }
  }

  /**
   * One-tap scenic re-arrangement: spreads all UNLOCKED built-in and dynamic props
   * into balanced scenic zones scaled to the current clearingRadius & propSpread (with Undo!).
   */
  public spreadPropsEvenly(): void {
    const clearingRadius = miConfigRef.current.world.clearingRadius;
    const propSpread = miConfigRef.current.world.propSpread;
    this.pushUndoCheckpoint('Spread props evenly');

    const scenic = computeScenicSpreadLayout(clearingRadius, propSpread);
    const nextBuiltIn = { ...this.builtIn };
    for (const def of BUILT_IN_GROUND_PROPS) {
      if (def.id === 'fence') continue;
      const cur = this.builtIn[def.id] ?? def.defaultTransform;
      if (cur.locked) continue;
      const zone = scenic[def.id];
      if (!zone) continue;
      nextBuiltIn[def.id] = clampEditableTransform(
        {
          ...cur,
          x: zone.x,
          z: zone.z,
          rotY: zone.rotY,
        },
        clearingRadius,
      );
    }
    this.builtIn = nextBuiltIn;

    const curProps = worldStore.getState().props;
    const unlockedIds = curProps.filter((p) => !this.getDynamicMeta(p.id).locked).map((p) => p.id);
    if (unlockedIds.length > 0) {
      const nextProps = curProps.map((p) => {
        const idx = unlockedIds.indexOf(p.id);
        if (idx < 0) return p;
        const pos = computeDynamicPropSpreadPosition(
          idx,
          unlockedIds.length,
          clearingRadius,
          propSpread,
        );
        return {
          ...p,
          position: [pos.x, p.position[1], pos.z] as [number, number, number],
        };
      });
      worldStore.replaceAllProps(nextProps);
    }

    this.captureSpaceAnchors();
    this.layoutRevision += 1;
    this.showUndoToast('Spread unlocked props evenly');
    this.schedulePersist();
    this.emit();
  }

  public undo(): boolean {
    if (this.undoStack.length === 0) return false;
    const prev = this.undoStack[this.undoStack.length - 1];
    this.undoStack = this.undoStack.slice(0, -1);
    this.builtIn = cloneBuiltInMap(prev.builtIn);
    this.dynamicMeta = cloneDynamicMetaMap(prev.dynamicMeta);
    worldStore.replaceAllProps(cloneProps(prev.dynamicProps));
    this.selectedId = null;
    this.draggingId = null;
    worldStore.setDraggingProp(false);
    this.captureSpaceAnchors();
    this.layoutRevision += 1;
    this.clearUndoToast();
    this.schedulePersist();
    this.emit();
    return true;
  }

  public resetLayout(): void {
    this.pushUndoCheckpoint('Reset world layout');
    this.builtIn = buildDefaultBuiltInMap(
      miConfigRef.current.world.clearingRadius,
      miConfigRef.current.world.propSpread,
    );
    this.dynamicMeta = {};
    this.selectedId = null;
    this.draggingId = null;
    worldStore.setDraggingProp(false);
    this.captureSpaceAnchors();
    this.layoutRevision += 1;
    this.showUndoToast('World layout reset to default');
    this.schedulePersist();
    this.emit();
  }
}

export const worldEditStore = new WorldEditStore();

registerWorldEditNavigationHooks(
  (id) =>
    worldEditStore.isBuiltInId(id) ? worldEditStore.getEffectiveLandmarkXZ(id) : null,
  () => worldEditStore.getDraggingId(),
  (id) => (worldEditStore.isBuiltInId(id) ? worldEditStore.getBuiltInTransform(id) : null),
);

export function useWorldEditStore(): WorldEditSnapshot {
  return useSyncExternalStore(
    (cb) => worldEditStore.subscribe(cb),
    () => worldEditStore.getSnapshot(),
    () => worldEditStore.getSnapshot(),
  );
}
