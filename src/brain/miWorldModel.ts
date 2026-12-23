/**
 * Mi Real-Time Egocentric 3D World Model (`miWorldModel.ts`)
 * ----------------------------------------------------------
 * Continuously tracks every 3D landmark, prop, butterfly, and drawing relative to Mi's
 * live position & facing vector (`ahead`, `to my left`, `to my right`, `behind me`),
 * maintains a 15-event causal short-term memory ring buffer, stores user-taught world
 * nicknames & facts in IndexedDB (`mi_world_brain_db`), resolves natural indirect descriptions
 * via 768-dim BGE-Base semantic grounding, and builds compact grounded context blocks for
 * Gemini, optional offline Local LLM, and autonomous decision-making.
 */

import { worldStore } from '../store/worldStore';
import { worldEditStore } from '../store/worldEditStore';
import {
  CAROUSEL_ANCHORS,
  CAROUSEL_DISC_RADIUS,
  carouselLiveRef,
  carouselStore,
} from '../store/carouselStore';
import { miConfigRef } from '../config/miTuneConfig';
import { LANDMARKS } from '../utils/navigation';
import { formatClockHour, getCircadianPhase } from '../utils/circadian';
import { getCachedPropBounds } from '../scene/propBoundsRegistry';
import {
  loadAllWorldMemories,
  saveAllWorldMemories,
  type StoredWorldMemory,
} from './brainStorage';
import {
  adaptEmbeddingDimension,
  computeFallbackTextEmbedding,
  EARS_EMBED_DIM,
  onnxSenses,
  UNIFIED_EMBED_DIM,
} from './onnxSenses';
import {
  isUnifiedModelId,
  sleepMs,
  type CrossModalMemoryCandidate,
} from './unifiedSensesUtils';
import { WORLD_STATE_DIM } from './miDenseBrain';
import { getEffectiveButterflyCount } from '../scene/raycastVisibility';

export type EgocentricDirection =
  | 'ahead'
  | 'to my left'
  | 'to my right'
  | 'behind me';

export interface WorldObjectPerception {
  id: string;
  canonicalName: string;
  taughtNickname: string | null;
  category: 'landmark' | 'prop' | 'creature' | 'drawing' | 'sky';
  position: [number, number, number];
  moveTarget: string;
  distance: number;
  bearingRad: number;
  relativeDir: EgocentricDirection;
  visible: boolean;
  liveState: string;
  semanticDescription: string;
}

export interface CausalEventRecord {
  id: string;
  description: string;
  category: 'drawing' | 'world' | 'creature' | 'teaching' | 'social';
  timestamp: number;
}

export interface SemanticObjectMatch {
  object: WorldObjectPerception;
  score: number;
  matchedBy: 'nickname' | 'semantic' | 'exact';
}

interface StaticObjectDef {
  id: string;
  canonicalName: string;
  category: WorldObjectPerception['category'];
  position: [number, number, number];
  moveTarget: string;
  semanticDescription: string;
}

const STATIC_WORLD_OBJECTS: readonly StaticObjectDef[] = [
  {
    id: 'carousel',
    canonicalName: 'carousel music box',
    category: 'landmark',
    position: [LANDMARKS.carousel.x, 0.65, LANDMARKS.carousel.z],
    moveTarget: 'carousel',
    semanticDescription:
      'carousel music box spinny thing red and white striped merry-go-round merry go round crank toy that plays waltz music',
  },
  {
    id: 'easel',
    canonicalName: 'painting easel',
    category: 'landmark',
    position: [LANDMARKS.easelCenter.x, 1.35, LANDMARKS.easelCenter.z],
    moveTarget: 'easel',
    semanticDescription:
      'wooden painting easel canvas stand board drawing board sketchpad painting sketch frame',
  },
  {
    id: 'bench',
    canonicalName: 'park bench',
    category: 'landmark',
    position: [LANDMARKS.benchSeat.x, 0.75, LANDMARKS.benchSeat.z],
    moveTarget: 'bench',
    semanticDescription:
      'wooden park bench seat sit down rest under the gazebo pavilion',
  },
  {
    id: 'gazebo',
    canonicalName: 'lantern gazebo',
    category: 'landmark',
    position: [LANDMARKS.benchSeat.x, 2.1, LANDMARKS.benchSeat.z],
    moveTarget: 'bench',
    semanticDescription:
      'octagonal lantern roof gazebo pavilion canopy shelter with warm glowing hanging lanterns over the bench',
  },
  {
    id: 'puddle',
    canonicalName: 'paper boat puddle',
    category: 'landmark',
    position: [LANDMARKS.puddle.x, 0.12, LANDMARKS.puddle.z],
    moveTarget: 'puddle',
    semanticDescription:
      'rain puddle water pond with tiny origami paper boat floating splash sail',
  },
  {
    id: 'garden',
    canonicalName: 'flower garden patch',
    category: 'landmark',
    position: [LANDMARKS.garden.x, 0.25, LANDMARKS.garden.z],
    moveTarget: 'garden',
    semanticDescription:
      'garden flower patch blooming flowers soil beds petals watering can blossoms',
  },
  {
    id: 'sprout',
    canonicalName: 'potted sprout',
    category: 'landmark',
    position: [LANDMARKS.sprout.x, 0.45, LANDMARKS.sprout.z],
    moveTarget: 'sprout',
    semanticDescription:
      'tiny potted plant seedling sprout terracotta flower pot water plant',
  },
  {
    id: 'mailbox',
    canonicalName: 'garden mailbox',
    category: 'landmark',
    position: [LANDMARKS.mailbox.x, 1.05, LANDMARKS.mailbox.z],
    moveTarget: 'mailbox',
    semanticDescription:
      'garden mailbox postbox letters paper notes mail envelope',
  },
  {
    id: 'tree',
    canonicalName: 'ink tree and wind chime',
    category: 'landmark',
    position: [LANDMARKS.tree.x, 1.85, LANDMARKS.tree.z],
    moveTarget: 'tree',
    semanticDescription:
      'sketchy ink sakura blossom tree with shiny hanging wind chime tubes branches',
  },
  {
    id: 'lamp',
    canonicalName: 'streetlamp',
    category: 'landmark',
    position: [LANDMARKS.lamp.x, 2.25, LANDMARKS.lamp.z],
    moveTarget: 'lamp',
    semanticDescription:
      'tall gooseneck streetlamp warm glowing lamp post light',
  },
  {
    id: 'books',
    canonicalName: 'stacked storybooks',
    category: 'landmark',
    position: [LANDMARKS.books.x, 0.35, LANDMARKS.books.z],
    moveTarget: 'books',
    semanticDescription:
      'stacked notebooks storybooks sketchbook pile pencil pages',
  },
  {
    id: 'chimes',
    canonicalName: 'meadow chimes',
    category: 'landmark',
    position: [LANDMARKS.chimes.x, 0.85, LANDMARKS.chimes.z],
    moveTarget: 'chimes',
    semanticDescription:
      'meadow chime stand pastel ink xylophone kalimba music bars melody wooden frame',
  },
  {
    id: 'pinwheel',
    canonicalName: 'paper pinwheels',
    category: 'landmark',
    position: [LANDMARKS.pinwheel.x, 0.65, LANDMARKS.pinwheel.z],
    moveTarget: 'pinwheel',
    semanticDescription:
      'spinning paper pinwheel patch pastel windmills breeze pinwheels',
  },
  {
    id: 'telescope',
    canonicalName: 'stargazing telescope',
    category: 'landmark',
    position: [LANDMARKS.telescope.x, 1.05, LANDMARKS.telescope.z],
    moveTarget: 'telescope',
    semanticDescription:
      'stargazing brass ink telescope tripod spyglass look at stars sky moon clouds',
  },
  {
    id: 'picnic',
    canonicalName: 'picnic blanket',
    category: 'landmark',
    position: [LANDMARKS.picnic.x, 0.14, LANDMARKS.picnic.z],
    moveTarget: 'picnic',
    semanticDescription:
      'cozy woven plaid picnic blanket cushion open sketchbook storybook sit rest nap',
  },
  {
    id: 'blocks_pile',
    canonicalName: 'toy blocks',
    category: 'landmark',
    position: [LANDMARKS.blocks_pile.x, 0.36, LANDMARKS.blocks_pile.z],
    moveTarget: 'blocks_pile',
    semanticDescription:
      'stackable pastel wooden toy blocks cubes tower cluster topple stack play',
  },
  {
    id: 'sun',
    canonicalName: 'paper sun and moon',
    category: 'sky',
    position: [-1.85, 2.95, -7.2],
    moveTarget: 'center',
    semanticDescription:
      'sketchy paper sun crescent moon clouds sky up above',
  },
  {
    id: 'floor_drawing',
    canonicalName: 'floor drawing',
    category: 'drawing',
    position: [LANDMARKS.floorCenter.x, 0.08, LANDMARKS.floorCenter.z],
    moveTarget: 'floor',
    semanticDescription:
      'big floor sketchbook paper canvas drawing doodle sketch on the floor ground by feet',
  },
  {
    id: 'easel_drawing',
    canonicalName: 'easel drawing',
    category: 'drawing',
    position: [LANDMARKS.easelCenter.x, 1.45, LANDMARKS.easelCenter.z],
    moveTarget: 'easel',
    semanticDescription:
      'easel canvas board drawing board sketchpad painting drawing doodle artwork on the stand',
  },
  {
    id: 'butterflies',
    canonicalName: 'butterflies',
    category: 'creature',
    position: [0.6, 1.15, -0.5],
    moveTarget: 'center',
    semanticDescription:
      'colorful paper butterflies fluttering wings flying perched on hat or hand',
  },
];

/**
 * Canonical Project Carousel Ep 1–12 floating disc objects (r = 10.2m).
 * ZERO Ko-fi stone, ZERO flower name labels, ZERO legacy meadow props.
 */
const CAROUSEL_STATIC_WORLD_OBJECTS: readonly StaticObjectDef[] = [
  {
    id: 'carousel',
    canonicalName: 'mini carousel',
    category: 'landmark',
    position: [CAROUSEL_ANCHORS.carousel[0], 0.65, CAROUSEL_ANCHORS.carousel[2]],
    moveTarget: 'carousel',
    semanticDescription:
      'carousel music box spinny red striped merry-go-round crank toy waltz song',
  },
  {
    id: 'easel',
    canonicalName: 'ink easel',
    category: 'landmark',
    position: [CAROUSEL_ANCHORS.easel[0], 1.32, CAROUSEL_ANCHORS.easel[2]],
    moveTarget: 'easel',
    semanticDescription:
      'wooden painting easel drawing board canvas sketchpad black ink spiral sketch',
  },
  {
    id: 'bench',
    canonicalName: 'gazebo bench',
    category: 'landmark',
    position: [CAROUSEL_ANCHORS.benchSeat[0], 0.75, CAROUSEL_ANCHORS.benchSeat[2]],
    moveTarget: 'bench',
    semanticDescription:
      'wooden bench seat under the halftone gazebo pavilion sit rest',
  },
  {
    id: 'gazebo',
    canonicalName: 'halftone gazebo',
    category: 'landmark',
    position: [CAROUSEL_ANCHORS.gazebo[0], 2.1, CAROUSEL_ANCHORS.gazebo[2]],
    moveTarget: 'bench',
    semanticDescription:
      'octagonal lantern roof gazebo pavilion canopy shelter over the bench',
  },
  {
    id: 'garden',
    canonicalName: 'crayon flower garden',
    category: 'landmark',
    position: [CAROUSEL_ANCHORS.garden[0], 0.35, CAROUSEL_ANCHORS.garden[2]],
    moveTarget: 'garden',
    semanticDescription:
      'crayon scribble paper flowers garden patch colorful petals swaying',
  },
  {
    id: 'mailbox',
    canonicalName: 'mailbox',
    category: 'landmark',
    position: [CAROUSEL_ANCHORS.mailbox[0], 1.05, CAROUSEL_ANCHORS.mailbox[2]],
    moveTarget: 'mailbox',
    semanticDescription:
      'halftone mailbox postbox viewer mail postcards letters notes',
  },
  {
    id: 'tree',
    canonicalName: 'winter pine tree',
    category: 'landmark',
    position: [CAROUSEL_ANCHORS.pineTree[0], 1.75, CAROUSEL_ANCHORS.pineTree[2]],
    moveTarget: 'pine_tree',
    semanticDescription:
      'halftone winter pine tree evergreen branches with pinned paper notes tags',
  },
  {
    id: 'lantern',
    canonicalName: 'warm lantern',
    category: 'landmark',
    position: [CAROUSEL_ANCHORS.lantern[0], 0.35, CAROUSEL_ANCHORS.lantern[2]],
    moveTarget: 'lantern',
    semanticDescription:
      'warm amber glowing lantern on the ground cozy orange light lamp',
  },
  {
    id: 'mirror',
    canonicalName: 'standing mirror',
    category: 'landmark',
    position: [CAROUSEL_ANCHORS.mirror[0], 1.05, CAROUSEL_ANCHORS.mirror[2]],
    moveTarget: 'mirror',
    semanticDescription:
      'tall wooden standing mirror live reflection glass copying yumi',
  },
  {
    id: 'shell_cups',
    canonicalName: 'three shell cups',
    category: 'landmark',
    position: [CAROUSEL_ANCHORS.shellCups[0], 0.22, CAROUSEL_ANCHORS.shellCups[2]],
    moveTarget: 'shell_cups',
    semanticDescription:
      'three red cups shell game shuffle cup guessing game cheater levitate',
  },
  {
    id: 'tictactoe',
    canonicalName: 'tic-tac-toe grid',
    category: 'landmark',
    position: [CAROUSEL_ANCHORS.ticTacToe[0], 0.08, CAROUSEL_ANCHORS.ticTacToe[2]],
    moveTarget: 'tictactoe',
    semanticDescription:
      'hand drawn ink tic tac toe grid 3x3 board x and o on the ground',
  },
  {
    id: 'blocks',
    canonicalName: 'wooden blocks',
    category: 'landmark',
    position: [CAROUSEL_ANCHORS.blocks[0], 0.32, CAROUSEL_ANCHORS.blocks[2]],
    moveTarget: 'blocks',
    semanticDescription:
      'stacked wooden toy blocks cubes pile mean blocks tower',
  },
  {
    id: 'butterflies',
    canonicalName: 'three butterflies',
    category: 'creature',
    position: [0.4, 1.85, -0.4],
    moveTarget: 'center',
    semanticDescription:
      'three halftone paper butterflies fluttering softly above the disc',
  },
];

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function dotVec(a: Float32Array, b: Float32Array): number {
  const n = Math.min(a.length, b.length);
  let s = 0;
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

/**
 * Pure helper computing egocentric distance, signed relative bearing, direction label, and visibility.
 */
export function computeEgocentricBearing(
  miX: number,
  miZ: number,
  facingAngle: number,
  targetX: number,
  targetZ: number,
): {
  distance: number;
  bearingRad: number;
  relativeDir: EgocentricDirection;
  visible: boolean;
} {
  const dx = targetX - miX;
  const dz = targetZ - miZ;
  const distance = Math.hypot(dx, dz);
  if (distance < 0.08) {
    return { distance: 0, bearingRad: 0, relativeDir: 'ahead', visible: true };
  }
  const worldAngle = Math.atan2(dx, dz);
  let rel = worldAngle - facingAngle;
  while (rel > Math.PI) rel -= Math.PI * 2;
  while (rel < -Math.PI) rel += Math.PI * 2;

  let relativeDir: EgocentricDirection = 'ahead';
  const absRel = Math.abs(rel);
  if (absRel <= Math.PI * 0.34) {
    relativeDir = 'ahead';
  } else if (absRel >= Math.PI * 0.68) {
    relativeDir = 'behind me';
  } else if (rel > 0) {
    relativeDir = 'to my left';
  } else {
    relativeDir = 'to my right';
  }

  const visible = absRel <= Math.PI * 0.45 || distance <= 2.2;
  return {
    distance: Number(distance.toFixed(2)),
    bearingRad: Number(rel.toFixed(3)),
    relativeDir,
    visible,
  };
}

export function formatRelativeAge(timestamp: number, now = Date.now()): string {
  const sec = Math.max(0, Math.round((now - timestamp) / 1000));
  if (sec < 5) return 'just now';
  if (sec < 60) return `${sec}s ago`;
  const min = Math.round(sec / 60);
  if (min < 60) return `${min}m ago`;
  return `${Math.round(min / 60)}h ago`;
}

export class MiWorldModel {
  private causalEvents: CausalEventRecord[] = [];
  private taughtMemories: StoredWorldMemory[] = [];
  private objectEmbeddings = new Map<string, Float32Array>();
  private crossModalDocCache = new Map<string, { encoderId: string; vector: Float32Array }>();
  private drawingLabels: Record<'floor' | 'easel', { label: string; confidence: number; taught: boolean } | null> = {
    floor: null,
    easel: null,
  };
  private listeners = new Set<() => void>();
  private hydrated = false;
  private refreshEmbeddingsSeq = 0;

  constructor() {
    this.rebuildFallbackEmbeddings();
  }

  public subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private emit(): void {
    this.listeners.forEach((fn) => fn());
  }

  public async hydrate(): Promise<void> {
    if (this.hydrated) return;
    this.hydrated = true;
    const saved = await loadAllWorldMemories();
    if (saved.length > 0) {
      this.taughtMemories = saved;
      this.rebuildFallbackEmbeddings();
      this.emit();
    }
  }

  private persistMemories(): void {
    void saveAllWorldMemories(this.taughtMemories);
  }

  private rebuildFallbackEmbeddings(): void {
    this.objectEmbeddings.clear();
    for (const def of STATIC_WORLD_OBJECTS) {
      const nick = this.getNicknameForObject(def.id);
      const extra =
        def.id === 'floor_drawing' && this.drawingLabels.floor
          ? ` ${this.drawingLabels.floor.label} drawing`
          : def.id === 'easel_drawing' && this.drawingLabels.easel
            ? ` ${this.drawingLabels.easel.label} drawing`
            : '';
      const text = `${def.canonicalName} ${nick ?? ''} ${def.semanticDescription}${extra}`.trim();
      this.objectEmbeddings.set(def.id, computeFallbackTextEmbedding(text));
    }
    this.objectEmbeddings.set(
      'ball',
      computeFallbackTextEmbedding(
        `white gray bouncy ball sphere toy ${this.getNicknameForObject('ball') ?? ''}`,
      ),
    );
  }

  /**
   * Re-embeds all 3D world objects & stale user-taught memories whose `encoderId` differs from the
   * newly active Semantic Ears encoder (`Xenova/bge-large-en-v1.5`, `Xenova/bge-base-en-v1.5`,
   * `Xenova/all-MiniLM-L6-v2`) whenever Ears loads OR whenever the user switches Ears tiers.
   */
  public async refreshEmbeddingsWithOnnx(options?: { yieldMs?: number }): Promise<number> {
    if (!onnxSenses.isEarsReady()) {
      this.rebuildFallbackEmbeddings();
      return 0;
    }
    const yieldMs = options?.yieldMs ?? 400;
    const mySeq = ++this.refreshEmbeddingsSeq;
    const encoderId = onnxSenses.getActiveEarsEncoderId();
    const isUnified = isUnifiedModelId(encoderId);

    for (let i = 0; i < STATIC_WORLD_OBJECTS.length; i++) {
      if (mySeq !== this.refreshEmbeddingsSeq || !onnxSenses.isEarsReady()) return 0;
      const def = STATIC_WORLD_OBJECTS[i];
      const nick = this.getNicknameForObject(def.id);
      const extra =
        def.id === 'floor_drawing' && this.drawingLabels.floor
          ? ` ${this.drawingLabels.floor.label}`
          : def.id === 'easel_drawing' && this.drawingLabels.easel
            ? ` ${this.drawingLabels.easel.label}`
            : '';
      const res = await onnxSenses.embedText(
        `${def.canonicalName} ${nick ?? ''} ${def.semanticDescription}${extra}`.trim(),
        { purpose: 'document', title: nick || def.canonicalName },
      );
      this.objectEmbeddings.set(def.id, adaptEmbeddingDimension(res.vector, EARS_EMBED_DIM));
      if (yieldMs > 0 && isUnified) {
        await sleepMs(yieldMs);
      }
    }
    if (mySeq !== this.refreshEmbeddingsSeq || !onnxSenses.isEarsReady()) return 0;
    const ballRes = await onnxSenses.embedText(
      `white gray round ball toy ${this.getNicknameForObject('ball') ?? ''}`,
      { purpose: 'document', title: this.getNicknameForObject('ball') || 'ball' },
    );
    this.objectEmbeddings.set('ball', adaptEmbeddingDimension(ballRes.vector, EARS_EMBED_DIM));

    let reencodedCount = 0;
    let needsYieldBeforeNextStale = isUnified && yieldMs > 0;
    const now = Date.now();
    for (const mem of this.taughtMemories) {
      if (
        mem.encoderId === encoderId &&
        Array.isArray(mem.embedding1024) &&
        mem.embedding1024.length === EARS_EMBED_DIM
      ) {
        continue;
      }
      if (yieldMs > 0 && needsYieldBeforeNextStale) {
        await sleepMs(yieldMs);
        if (mySeq !== this.refreshEmbeddingsSeq || !onnxSenses.isEarsReady()) break;
      }
      const res = await onnxSenses.embedText(`${mem.label} ${mem.text}`, {
        purpose: 'document',
        title: mem.label,
      });
      const adapted = adaptEmbeddingDimension(res.vector, EARS_EMBED_DIM);
      mem.embedding1024 = Array.from(adapted);
      mem.embedding768 = Array.from(adapted);
      mem.encoderId = encoderId;
      mem.updatedAt = now;
      reencodedCount++;
      needsYieldBeforeNextStale = yieldMs > 0;
    }
    if (reencodedCount > 0) {
      this.persistMemories();
      onnxSenses.logMemoryEvent(
        `Re-encoded ${reencodedCount} taught ${reencodedCount === 1 ? 'memory' : 'memories'} for ${encoderId}`,
      );
    }
    this.emit();
    return reencodedCount;
  }

  // --- Short-Term Causal Event Memory (ring buffer of last 15 timestamped events) ---

  public recordEvent(
    description: string,
    category: CausalEventRecord['category'] = 'world',
    timestamp = Date.now(),
  ): CausalEventRecord {
    const clean = description.trim().slice(0, 140);
    const rec: CausalEventRecord = {
      id: `evt_${timestamp}_${Math.random().toString(36).slice(2, 6)}`,
      description: clean,
      category,
      timestamp,
    };
    this.causalEvents = [...this.causalEvents.slice(-14), rec];
    this.emit();
    return rec;
  }

  public getRecentEvents(limit = 15): CausalEventRecord[] {
    return this.causalEvents.slice(-limit);
  }

  // --- Drawing Label Sync ---

  public setDrawingPerception(
    canvas: 'floor' | 'easel',
    label: string | null,
    confidence = 0.8,
    taught = false,
  ): void {
    this.drawingLabels[canvas] = label
      ? { label: label.trim().toLowerCase(), confidence, taught }
      : null;
    const objId = canvas === 'floor' ? 'floor_drawing' : 'easel_drawing';
    const def = STATIC_WORLD_OBJECTS.find((d) => d.id === objId);
    if (def) {
      const text = `${def.canonicalName} ${def.semanticDescription} ${label ?? ''}`.trim();
      this.objectEmbeddings.set(objId, computeFallbackTextEmbedding(text));
    }
    this.emit();
  }

  public getDrawingPerception(canvas: 'floor' | 'easel') {
    return this.drawingLabels[canvas];
  }

  // --- User-Taught World Nicknames & Facts (IndexedDB backed) ---

  public getTaughtMemories(): StoredWorldMemory[] {
    return [...this.taughtMemories];
  }

  public getNicknameForObject(objectId: string): string | null {
    const found = this.taughtMemories.find(
      (m) => m.kind === 'nickname' && m.objectId === objectId,
    );
    return found ? found.label : null;
  }

  public async teachObjectNickname(
    objectId: string,
    nickname: string,
    embedVec?: Float32Array,
  ): Promise<StoredWorldMemory> {
    const cleanNick = nickname.trim().slice(0, 36);
    const def = STATIC_WORLD_OBJECTS.find((o) => o.id === objectId);
    const canonical = def?.canonicalName ?? objectId;
    const text = `the ${canonical} is named ${cleanNick}`;
    const vec = adaptEmbeddingDimension(
      embedVec ??
        (await onnxSenses.embedText(`${cleanNick} ${text}`, { purpose: 'document', title: cleanNick }))
          .vector,
      EARS_EMBED_DIM,
    );
    const encoderId = onnxSenses.getActiveEarsEncoderId();
    const now = Date.now();

    const existing = this.taughtMemories.find(
      (m) => m.kind === 'nickname' && m.objectId === objectId,
    );
    const record: StoredWorldMemory = existing
      ? {
          ...existing,
          label: cleanNick,
          text,
          embedding1024: Array.from(vec),
          embedding768: Array.from(vec),
          encoderId,
          updatedAt: now,
        }
      : {
          id: `wmem_${now}_${Math.random().toString(36).slice(2, 6)}`,
          kind: 'nickname',
          objectId,
          label: cleanNick,
          text,
          embedding1024: Array.from(vec),
          embedding768: Array.from(vec),
          encoderId,
          createdAt: now,
          updatedAt: now,
        };

    if (existing) {
      this.taughtMemories = this.taughtMemories.map((m) =>
        m.id === existing.id ? record : m,
      );
    } else {
      this.taughtMemories = [record, ...this.taughtMemories].slice(0, 80);
    }

    this.objectEmbeddings.set(
      objectId,
      onnxSenses.isEarsReady()
        ? vec
        : computeFallbackTextEmbedding(`${canonical} ${cleanNick} ${def?.semanticDescription ?? ''}`),
    );
    this.recordEvent(`User named the ${canonical} "${cleanNick}"`, 'teaching');
    this.persistMemories();
    this.emit();
    return record;
  }

  public async teachFact(
    factText: string,
    label = 'fact',
    embedVec?: Float32Array,
  ): Promise<StoredWorldMemory> {
    const clean = factText.trim().slice(0, 180);
    const cleanLabel = label.trim().slice(0, 40) || 'user fact';
    const vec = adaptEmbeddingDimension(
      embedVec ??
        (await onnxSenses.embedText(`${cleanLabel} ${clean}`, { purpose: 'document', title: cleanLabel }))
          .vector,
      EARS_EMBED_DIM,
    );
    const encoderId = onnxSenses.getActiveEarsEncoderId();
    const now = Date.now();
    const record: StoredWorldMemory = {
      id: `wmem_${now}_${Math.random().toString(36).slice(2, 6)}`,
      kind: 'fact',
      label: cleanLabel,
      text: clean,
      embedding1024: Array.from(vec),
      embedding768: Array.from(vec),
      encoderId,
      createdAt: now,
      updatedAt: now,
    };
    const dedupThreshold = miConfigRef.current.memory.dedupSimilarityThreshold;
    this.taughtMemories = [
      record,
      ...this.taughtMemories.filter((m) => {
        if (m.text.toLowerCase() === clean.toLowerCase()) return false;
        if (m.kind !== 'fact') return true;
        const raw = m.embedding1024 ?? m.embedding768;
        if (!raw || raw.length === 0) return true;
        const mVec = adaptEmbeddingDimension(raw, EARS_EMBED_DIM);
        return dotVec(vec, mVec) < dedupThreshold;
      }),
    ].slice(0, 80);
    this.recordEvent(`Learned fact: "${clean.slice(0, 60)}"`, 'teaching');
    this.persistMemories();
    this.emit();
    return record;
  }

  public async updateTaughtMemory(
    id: string,
    patch: { label?: string; text?: string },
  ): Promise<void> {
    const target = this.taughtMemories.find((m) => m.id === id);
    if (!target) return;
    const nextLabel = patch.label !== undefined ? patch.label.trim().slice(0, 40) : target.label;
    const nextText = patch.text !== undefined ? patch.text.trim().slice(0, 180) : target.text;
    const vec = adaptEmbeddingDimension(
      (
        await onnxSenses.embedText(`${nextLabel} ${nextText}`, {
          purpose: 'document',
          title: nextLabel || target.label,
        })
      ).vector,
      EARS_EMBED_DIM,
    );
    const encoderId = onnxSenses.getActiveEarsEncoderId();
    this.taughtMemories = this.taughtMemories.map((m) =>
      m.id === id
        ? {
            ...m,
            label: nextLabel || m.label,
            text: nextText || m.text,
            embedding1024: Array.from(vec),
            embedding768: Array.from(vec),
            encoderId,
            updatedAt: Date.now(),
          }
        : m,
    );
    this.rebuildFallbackEmbeddings();
    this.persistMemories();
    this.emit();
  }

  public deleteTaughtMemory(id: string): void {
    this.taughtMemories = this.taughtMemories.filter((m) => m.id !== id);
    this.rebuildFallbackEmbeddings();
    this.persistMemories();
    this.emit();
  }

  public retrieveRelevantMemories(
    queryVec: Float32Array,
    topK?: number,
    minSim = 0.16,
  ): Array<{ memory: StoredWorldMemory; similarity: number }> {
    const memTune = miConfigRef.current.memory;
    const effectiveTopK = topK ?? memTune.topKRecall;
    const recencyWeight = memTune.recencyVsSemantic;
    const now = Date.now();
    const qAdapted = adaptEmbeddingDimension(queryVec, EARS_EMBED_DIM);
    const scored: Array<{ memory: StoredWorldMemory; similarity: number; rankScore: number }> = [];
    for (const mem of this.taughtMemories) {
      const raw = mem.embedding1024 ?? mem.embedding768;
      const mVec =
        raw && raw.length > 0
          ? adaptEmbeddingDimension(raw, EARS_EMBED_DIM)
          : computeFallbackTextEmbedding(`${mem.label} ${mem.text}`);
      const sim = dotVec(qAdapted, mVec);
      if (sim >= minSim) {
        const ageHours = Math.max(0, (now - (mem.updatedAt || mem.createdAt || now)) / 3_600_000);
        const recencyScore = Math.exp(-ageHours / 48);
        const rankScore = sim * (1 - recencyWeight * 0.45) + recencyScore * (recencyWeight * 0.45);
        scored.push({ memory: mem, similarity: sim, rankScore });
      }
    }
    scored.sort((a, b) => b.rankScore - a.rankScore);
    return scored.slice(0, effectiveTopK).map(({ memory, similarity }) => ({ memory, similarity }));
  }

  /**
   * Returns 768-dim text memory vectors in the active Unified EmbeddingGemma 2 space
   * (User-Taught Facts/Nicknames + Episodic Diary entries + Mailbox Notes) so every
   * visual glance can perform true cross-modal Image -> Text Memory recall by dot product.
   */
  public async getCrossModalMemoryCandidates(maxLazyEncodes = 3): Promise<CrossModalMemoryCandidate[]> {
    if (!onnxSenses.isUnifiedReady()) return [];
    const encoderId = onnxSenses.getActiveEarsEncoderId();
    const out: CrossModalMemoryCandidate[] = [];

    // 1. User-taught world memories & nicknames
    for (const mem of this.taughtMemories) {
      const raw = mem.embedding1024 ?? mem.embedding768;
      if (mem.encoderId === encoderId && raw && raw.length >= UNIFIED_EMBED_DIM) {
        out.push({
          id: mem.id,
          kind: mem.kind === 'nickname' ? 'nickname' : 'fact',
          label: mem.label,
          text: mem.text,
          embedding: Float32Array.from(raw.slice(0, UNIFIED_EMBED_DIM)),
        });
      }
    }

    const st = worldStore.getState();
    let lazyCount = 0;

    // 2. Episodic Diary entries
    for (const entry of st.diary.slice(-12)) {
      const key = `diary:${entry.id}`;
      const cached = this.crossModalDocCache.get(key);
      let vec: Float32Array | null =
        cached && cached.encoderId === encoderId ? cached.vector : null;
      const body = entry.text.trim();
      if (!vec && lazyCount < maxLazyEncodes && body.length > 2) {
        lazyCount++;
        const emb = await onnxSenses.embedText(body, {
          purpose: 'document',
          title: `diary ${entry.mood}`,
        });
        if (emb.backend === 'onnx' && emb.vector.length >= UNIFIED_EMBED_DIM) {
          vec = Float32Array.from(emb.vector.slice(0, UNIFIED_EMBED_DIM));
          this.crossModalDocCache.set(key, { encoderId, vector: vec });
        }
      }
      if (vec) {
        out.push({
          id: key,
          kind: 'diary',
          label: `Diary (${entry.mood})`,
          text: body,
          embedding: vec,
        });
      }
    }

    // 3. Mailbox Notes
    const recentLetters = st.mailboxLetters.slice(-8);
    for (let i = 0; i < recentLetters.length; i++) {
      const body = recentLetters[i].trim();
      if (body.length <= 2) continue;
      const key = `mailbox:${i}:${body.slice(0, 32)}`;
      const cached = this.crossModalDocCache.get(key);
      let vec: Float32Array | null =
        cached && cached.encoderId === encoderId ? cached.vector : null;
      if (!vec && lazyCount < maxLazyEncodes) {
        lazyCount++;
        const emb = await onnxSenses.embedText(body, {
          purpose: 'document',
          title: 'mailbox note',
        });
        if (emb.backend === 'onnx' && emb.vector.length >= UNIFIED_EMBED_DIM) {
          vec = Float32Array.from(emb.vector.slice(0, UNIFIED_EMBED_DIM));
          this.crossModalDocCache.set(key, { encoderId, vector: vec });
        }
      }
      if (vec) {
        out.push({
          id: key,
          kind: 'mailbox',
          label: 'Mailbox Note',
          text: body,
          embedding: vec,
        });
      }
    }

    return out;
  }

  // --- Live Egocentric World Snapshot ---

  public getPerceivedObjects(): WorldObjectPerception[] {
    const st = worldStore.getState();
    const [miX, , miZ] = worldStore.anim.position;
    const facing = worldStore.anim.facingAngle;
    const objects: WorldObjectPerception[] = [];

    if (carouselLiveRef.enabled) {
      const cs = carouselStore.getSnapshot();
      // Ep 7 White Void: literally nothing exists on the disc
      if (cs.era === 'white_void') {
        return [];
      }

      const activeButterflies = getEffectiveButterflyCount(
        miConfigRef.current.world.butterflyCount,
        st.settings.ambientLife,
      );

      for (const def of CAROUSEL_STATIC_WORLD_OBJECTS) {
        if (
          worldEditStore.isBuiltInId(def.id) &&
          worldEditStore.getEffectiveLandmarkXZ(def.id).hidden
        ) {
          continue;
        }
        if (def.id === 'butterflies' && activeButterflies <= 0 && !st.caughtButterfly) {
          continue;
        }
        const resolvedPos: [number, number, number] = def.position;
        let liveState = 'resting quietly on the disc';
        if (def.id === 'carousel') {
          liveState = st.carouselSpinning
            ? 'spinning and playing a quiet waltz'
            : 'stopped, waiting to be wound';
        } else if (def.id === 'bench') {
          liveState = worldStore.anim.isSitting ? 'yumi is sitting here' : 'empty under the gazebo';
        } else if (def.id === 'gazebo') {
          liveState = cs.era === 'ep12_winter' ? 'halftone roof dusted with snow' : 'sheltering the bench';
        } else if (def.id === 'garden') {
          liveState = `${cs.viewerFlowers.length} crayon-scribble flowers swaying`;
        } else if (def.id === 'mailbox') {
          liveState = `${cs.mailArchive.length} viewer postcards archived`;
        } else if (def.id === 'tree') {
          liveState = `halftone winter pine with ${cs.treeNotes.length} pinned notes`;
        } else if (def.id === 'lantern') {
          liveState = carouselLiveRef.lanternIntensity > 0.15 ? 'glowing warm amber' : 'dimmed';
        } else if (def.id === 'mirror') {
          liveState =
            cs.mirrorInspectSeq > 0
              ? `standing mirror reflecting yumi (checked ${cs.mirrorInspectSeq}x)`
              : 'tall standing mirror reflecting the disc';
        } else if (def.id === 'shell_cups') {
          liveState = `three cups (${cs.shellGame.phase})`;
        } else if (def.id === 'tictactoe') {
          liveState = cs.ticTacToe.winner
            ? `3x3 ink grid (${cs.ticTacToe.winner})`
            : '3x3 ink grid waiting for next move';
        } else if (def.id === 'blocks') {
          liveState = 'wooden blocks stacked by the edge';
        } else if (def.id === 'easel') {
          liveState = cs.customEaselDataUrl
            ? 'custom sketch on the easel paper'
            : 'black ink spirals drawn on white paper';
        } else if (def.id === 'butterflies') {
          liveState = 'three halftone butterflies drifting overhead';
        }

        const eg = computeEgocentricBearing(miX, miZ, facing, resolvedPos[0], resolvedPos[2]);
        objects.push({
          id: def.id,
          canonicalName: def.canonicalName,
          taughtNickname: this.getNicknameForObject(def.id),
          category: def.category,
          position: resolvedPos,
          moveTarget: def.moveTarget,
          ...eg,
          liveState,
          semanticDescription: def.semanticDescription,
        });
      }

      const liveBall = st.props.find((p) => p.kind === 'ball');
      const ballPos: [number, number, number] = worldStore.anim.ballWorldPos
        ? [
            worldStore.anim.ballWorldPos[0],
            worldStore.anim.ballWorldPos[1],
            worldStore.anim.ballWorldPos[2],
          ]
        : liveBall
          ? liveBall.position
          : CAROUSEL_ANCHORS.ball;
      const ballEg = computeEgocentricBearing(miX, miZ, facing, ballPos[0], ballPos[2]);
      objects.push({
        id: 'ball',
        canonicalName: 'grey ball',
        taughtNickname: this.getNicknameForObject('ball'),
        category: 'prop',
        position: ballPos,
        moveTarget: liveBall ? liveBall.id : 'ball',
        ...ballEg,
        liveState: 'resting on the disc',
        semanticDescription: 'round grey ball bouncy rolling ball',
      });

      objects.sort((a, b) => a.distance - b.distance);
      return objects;
    }

    const activeButterflies = getEffectiveButterflyCount(
      miConfigRef.current.world.butterflyCount,
      st.settings.ambientLife,
    );

    for (const def of STATIC_WORLD_OBJECTS) {
      const editLookupId = def.id === 'lamp' ? 'streetlamp' : def.id;
      if (
        worldEditStore.isBuiltInId(editLookupId) &&
        worldEditStore.getEffectiveLandmarkXZ(editLookupId).hidden
      ) {
        continue;
      }
      if (def.id === 'gazebo' && !st.settings.gazeboEnabled) {
        continue;
      }
      if (def.id === 'butterflies' && activeButterflies <= 0 && !st.caughtButterfly) {
        continue;
      }
      let resolvedPos: [number, number, number] = def.position;
      let liveState = 'resting quietly';

      if (def.id === 'floor_drawing' || def.id === 'easel_drawing') {
        const canvasKey = def.id === 'floor_drawing' ? 'floor' : 'easel';
        const bridge = worldStore.canvases[canvasKey];
        const hasRealInk = bridge
          ? bridge.hasInk()
          : Boolean(canvasKey === 'floor' ? st.floorDataUrl : st.easelDataUrl);
        // Ignore blank canvases completely so Mi never stares at empty floor/easel as a drawing
        if (!hasRealInk) continue;
        const inkCentroid = bridge?.getInkCentroidWorld();
        if (inkCentroid) {
          resolvedPos = inkCentroid;
        }
        const dl = this.drawingLabels[canvasKey];
        liveState = dl
          ? `drawing of "${dl.label}" (${dl.taught ? 'user-taught' : `${Math.round(dl.confidence * 100)}% guess`})`
          : canvasKey === 'floor'
            ? 'has user ink strokes on floor paper'
            : 'has user ink strokes on easel';
      } else {
        const cached = getCachedPropBounds(def.id);
        if (cached) {
          resolvedPos = [cached.center[0], cached.center[1], cached.center[2]];
        }
        if (def.id === 'carousel') {
          const remSec = Math.round(st.carouselEnergy * 35);
          liveState = st.carouselWinding
            ? 'being wound up right now'
            : st.carouselSpinning
              ? `spinning & playing waltz (~${remSec}s left)`
              : 'stopped, waiting to be wound';
        } else if (def.id === 'bench') {
          liveState = worldStore.anim.isSitting ? 'Mi is sitting on it' : 'empty and cozy';
        } else if (def.id === 'gazebo') {
          const isNight = worldStore.anim.ambientLightLevel < 0.55;
          liveState = isNight
            ? 'active over bench, lanterns glowing'
            : 'active over bench';
        } else if (def.id === 'garden') {
          liveState = `${st.gardenFlowers} flower(s) sprouted (bloom lvl ${st.gardenBloomLevel})`;
        } else if (def.id === 'sprout') {
          liveState = `bloom level ${st.gardenBloomLevel}/3`;
        } else if (def.id === 'lamp') {
          liveState = st.lanternBoosted ? 'glowing bright' : 'soft standby glow';
        } else if (def.id === 'mailbox') {
          liveState = `${st.mailboxLetters.length} letter(s) inside (${st.mailboxOpen ? 'open' : 'closed'})`;
        } else if (def.id === 'butterflies') {
          if (worldStore.anim.butterflyFocusPos) {
            resolvedPos = [
              worldStore.anim.butterflyFocusPos[0],
              worldStore.anim.butterflyFocusPos[1],
              worldStore.anim.butterflyFocusPos[2],
            ];
          } else {
            // Keep default meadow-air coordinate away from Mi's nose when no butterfly is right beside her
            resolvedPos = [2.4, 1.45, -2.6];
          }
          if (st.caughtButterfly) {
            liveState = st.caughtButterfly.noticedGrey
              ? 'one butterfly caught in net and fading grey'
              : 'one butterfly caught inside net';
          } else if (worldStore.anim.butterflyPerchOnMi !== 'none') {
            liveState = `${activeButterflies} butterflies, one perched on Mi's ${worldStore.anim.butterflyPerchOnMi}`;
          } else {
            liveState = `${activeButterflies} colorful butterflies fluttering nearby (trust ${Math.round(st.butterflyTrust * 100)}%)`;
          }
        } else if (def.id === 'sun') {
          const phase = getCircadianPhase(worldStore.anim.circadianHour);
          liveState = `${phase} (${formatClockHour(worldStore.anim.circadianHour)}), weather: ${st.settings.weather}`;
        }
      }

      const eg = computeEgocentricBearing(miX, miZ, facing, resolvedPos[0], resolvedPos[2]);
      objects.push({
        id: def.id,
        canonicalName: def.canonicalName,
        taughtNickname: this.getNicknameForObject(def.id),
        category: def.category,
        position: resolvedPos,
        moveTarget: def.moveTarget,
        ...eg,
        liveState,
        semanticDescription: def.semanticDescription,
      });
    }

    // Add live dynamic props (including white/gray ball with generation #1 vs replacement tracking!)
    for (const p of st.props) {
      const isBall = p.kind === 'ball';
      const objId = isBall ? 'ball' : p.id;
      const cached = getCachedPropBounds(p.id) ?? (isBall ? getCachedPropBounds('ball') : null);
      const resolvedPos: [number, number, number] = cached
        ? [cached.center[0], cached.center[1], cached.center[2]]
        : p.position;
      const eg = computeEgocentricBearing(miX, miZ, facing, resolvedPos[0], resolvedPos[2]);
      const liveState = isBall
        ? st.ballGeneration === 1 && !st.originalBallRemoved
          ? 'resting quietly on the paper'
          : 'resting on the paper'
        : p.active
          ? 'active'
          : 'resting on ground';
      objects.push({
        id: objId,
        canonicalName: p.name,
        taughtNickname: this.getNicknameForObject(objId),
        category: 'prop',
        position: resolvedPos,
        moveTarget: p.id,
        ...eg,
        liveState,
        semanticDescription: `${p.name} ${p.kind.replace('_', ' ')} ${isBall ? 'white gray round bouncy ball' : 'toy prop'}`,
      });
    }

    objects.sort((a, b) => a.distance - b.distance);
    return objects;
  }

  /**
   * Resolves natural indirect user descriptions (e.g. "spinny red thing" -> carousel,
   * "lantern roof" -> gazebo, "the heart I drew" -> floor_drawing, "Barnaby" -> tree)
   * using 768-dim semantic cosine similarity + exact taught nickname match.
   */
  public resolveSemanticTarget(
    queryVec: Float32Array,
    rawText: string,
  ): SemanticObjectMatch | null {
    const objects = this.getPerceivedObjects();
    const lower = rawText.toLowerCase();

    // Priority 1: Exact user-taught nickname match
    for (const obj of objects) {
      if (obj.taughtNickname && lower.includes(obj.taughtNickname.toLowerCase())) {
        return { object: obj, score: 0.99, matchedBy: 'nickname' };
      }
    }

    // Priority 2: Direct synonym match for easel / drawing board / canvas / sketchpad
    if (/\b(drawing\s+board|sketchpad|easel|board|painting|canvas)\b/i.test(lower) && !/\bfloor\b/i.test(lower)) {
      const obj = objects.find((o) => o.id === 'easel_drawing') ?? objects.find((o) => o.id === 'easel');
      if (obj) return { object: obj, score: 0.94, matchedBy: 'exact' };
    }

    // Priority 2b: Direct synonym match for common world landmarks
    if (/\b(mirror|reflection|looking\s+glass)\b/i.test(lower)) {
      const obj = objects.find((o) => o.id === 'mirror');
      if (obj) return { object: obj, score: 0.95, matchedBy: 'exact' };
    }
    if (/\b(shell\s*cups?|three\s+cups?|shell\s+game)\b/i.test(lower)) {
      const obj = objects.find((o) => o.id === 'shell_cups');
      if (obj) return { object: obj, score: 0.95, matchedBy: 'exact' };
    }
    if (/\b(tic\s*tac\s*toe|tictactoe|3x3\s+grid)\b/i.test(lower)) {
      const obj = objects.find((o) => o.id === 'tictactoe');
      if (obj) return { object: obj, score: 0.94, matchedBy: 'exact' };
    }
    if (/\b(pine\s+tree|winter\s+tree|pine|tree\s+notes)\b/i.test(lower)) {
      const obj = objects.find((o) => o.id === 'tree');
      if (obj) return { object: obj, score: 0.94, matchedBy: 'exact' };
    }
    if (/\b(warm\s+lantern|amber\s+lantern|lantern)\b/i.test(lower) && !/\b(roof|pavilion|gazebo)\b/i.test(lower)) {
      const obj = objects.find((o) => o.id === 'lantern');
      if (obj) return { object: obj, score: 0.93, matchedBy: 'exact' };
    }
    if (/\b(spinny\s+thing|merry[\s-]*go[\s-]*round|carousel)\b/i.test(lower)) {
      const obj = objects.find((o) => o.id === 'carousel');
      if (obj) return { object: obj, score: 0.94, matchedBy: 'exact' };
    }
    if (/\b(lantern\s*roof|pavilion|gazebo|lanterns)\b/i.test(lower)) {
      const obj = objects.find((o) => o.id === 'gazebo');
      if (obj) return { object: obj, score: 0.92, matchedBy: 'exact' };
    }
    if (/\b(puddle|pond|water|paper\s+boat|boat)\b/i.test(lower)) {
      const obj = objects.find((o) => o.id === 'puddle');
      if (obj) return { object: obj, score: 0.92, matchedBy: 'exact' };
    }
    if (/\b(chimes?|xylophone|kalimba)\b/i.test(lower)) {
      const obj = objects.find((o) => o.id === 'chimes');
      if (obj) return { object: obj, score: 0.93, matchedBy: 'exact' };
    }
    if (/\b(pinwheels?|windmill)\b/i.test(lower)) {
      const obj = objects.find((o) => o.id === 'pinwheel');
      if (obj) return { object: obj, score: 0.93, matchedBy: 'exact' };
    }
    if (/\b(telescope|spyglass|stargaz)\b/i.test(lower)) {
      const obj = objects.find((o) => o.id === 'telescope');
      if (obj) return { object: obj, score: 0.93, matchedBy: 'exact' };
    }
    if (/\b(picnic|blanket|cushion)\b/i.test(lower)) {
      const obj = objects.find((o) => o.id === 'picnic');
      if (obj) return { object: obj, score: 0.93, matchedBy: 'exact' };
    }
    if (/\b(toy\s+blocks?|blocks?\s+pile|wooden\s+blocks?|blocks?)\b/i.test(lower)) {
      const obj = objects.find((o) => o.id === 'blocks') ?? objects.find((o) => o.id === 'blocks_pile');
      if (obj) return { object: obj, score: 0.93, matchedBy: 'exact' };
    }

    // Priority 2c: Direct reference to a drawing label ("check the heart I drew")
    if (/\b(drew|drawing|sketch|doodle|picture|artwork)\b/i.test(lower)) {
      const floorLbl = this.drawingLabels.floor?.label;
      const easelLbl = this.drawingLabels.easel?.label;
      if (easelLbl && lower.includes(easelLbl)) {
        const obj = objects.find((o) => o.id === 'easel_drawing');
        if (obj) return { object: obj, score: 0.95, matchedBy: 'exact' };
      }
      if (floorLbl && lower.includes(floorLbl)) {
        const obj = objects.find((o) => o.id === 'floor_drawing');
        if (obj) return { object: obj, score: 0.95, matchedBy: 'exact' };
      }
      if (/\b(easel|board|canvas|sketchpad)\b/i.test(lower)) {
        const obj = objects.find((o) => o.id === 'easel_drawing');
        if (obj) return { object: obj, score: 0.9, matchedBy: 'exact' };
      }
      const floorObj = objects.find((o) => o.id === 'floor_drawing');
      if (floorObj) return { object: floorObj, score: 0.85, matchedBy: 'exact' };
    }

    // Priority 3: 1024-dim / 768-dim BGE / semantic cosine similarity across all world objects
    const qAdapted = adaptEmbeddingDimension(queryVec, EARS_EMBED_DIM);
    let best: SemanticObjectMatch | null = null;
    for (const obj of objects) {
      const objVec =
        this.objectEmbeddings.get(obj.id) ??
        computeFallbackTextEmbedding(`${obj.canonicalName} ${obj.taughtNickname ?? ''} ${obj.semanticDescription}`);
      let sim = dotVec(qAdapted, adaptEmbeddingDimension(objVec, EARS_EMBED_DIM));

      // Gentle lexical overlap tie-breaker for crisp accuracy offline
      const words = obj.canonicalName.toLowerCase().split(/\s+/);
      for (const w of words) {
        if (w.length >= 4 && lower.includes(w)) sim += 0.18;
      }

      if (!best || sim > best.score) {
        best = { object: obj, score: sim, matchedBy: 'semantic' };
      }
    }

    if (best && best.score >= 0.24) return best;
    return null;
  }

  /**
   * Returns ground-level objects near Mi (floor drawings with ink, balls/props,
   * puddle & paper boat, flower garden, potted sprout, storybooks, bench base).
   */
  public getGroundLevelObjects(maxDist = 5.5): WorldObjectPerception[] {
    const st = worldStore.getState();
    const groundIds = carouselLiveRef.enabled
      ? new Set(['garden', 'bench', 'carousel', 'lantern', 'shell_cups', 'tictactoe', 'blocks'])
      : new Set(['puddle', 'garden', 'sprout', 'books', 'bench', 'carousel']);
    const all = this.getPerceivedObjects();
    return all.filter((o) => {
      if (o.distance > maxDist) return false;
      if (o.id === 'floor_drawing') {
        return Boolean(st.floorDataUrl || this.drawingLabels.floor);
      }
      if (o.category === 'prop') return true;
      return groundIds.has(o.id);
    });
  }

  /**
   * Produces a compact, factual Sight tag for Look-Before-You-Speak & Offline Voice LLM prompts.
   */
  public buildSightFactTag(opts?: {
    targetObject?: WorldObjectPerception | null;
    groundOnly?: boolean;
    direction?: 'all' | 'behind' | 'up';
    drawingInfo?: {
      canvas: 'floor' | 'easel';
      hasInk: boolean;
      label: string | null;
      taught: boolean;
    } | null;
    clipLabel?: string | null;
  }): string {
    const st = worldStore.getState();
    if (opts?.drawingInfo) {
      const { canvas, hasInk, label, taught } = opts.drawingInfo;
      const surface = canvas === 'easel' ? 'easel board' : 'floor paper';
      if (!hasInk) return `${surface} is blank`;
      if (label) {
        return `${surface} has drawing of a ${label}${taught ? ' (taught by user)' : ''}`;
      }
      return `${surface} has fresh ink doodles`;
    }
    if (opts?.groundOnly) {
      const ground = this.getGroundLevelObjects(4.8).slice(0, 3);
      if (ground.length === 0) {
        return 'smooth cream paper ground by boots, nothing else nearby';
      }
      return ground
        .map((o) => {
          const name = o.taughtNickname ? `${o.taughtNickname} (${o.canonicalName})` : o.canonicalName;
          return `${name} ${o.distance.toFixed(1)}m ${o.relativeDir}`;
        })
        .join(', ');
    }
    if (opts?.direction === 'up') {
      const phase = getCircadianPhase(worldStore.anim.circadianHour);
      const activeBf = getEffectiveButterflyCount(
        miConfigRef.current.world.butterflyCount,
        st.settings.ambientLife,
      );
      return activeBf > 0
        ? `paper sky (${phase}, ${st.settings.weather}), drifting clouds, ${activeBf} butterflies`
        : `paper sky (${phase}, ${st.settings.weather}), drifting clouds`;
    }
    if (opts?.direction === 'behind') {
      const behind = this.getPerceivedObjects()
        .filter((o) => o.relativeDir === 'behind me' && o.category !== 'sky')
        .slice(0, 3);
      if (behind.length === 0) return 'open cream paper clearing behind me';
      return behind
        .map((o) => `${o.taughtNickname ?? o.canonicalName} ${o.distance.toFixed(1)}m behind`)
        .join(', ');
    }
    if (opts?.targetObject) {
      const o = opts.targetObject;
      const name = o.taughtNickname ? `${o.taughtNickname} (${o.canonicalName})` : o.canonicalName;
      return `${name} ${o.distance.toFixed(1)}m ${o.relativeDir}, ${o.liveState}`;
    }
    const near = this.getPerceivedObjects()
      .filter((o) => o.category !== 'sky')
      .slice(0, 3);
    const clipPart = opts?.clipLabel ? `; eyes see ${opts.clipLabel}` : '';
    if (near.length === 0) return `open paper clearing${clipPart}`;
    return (
      near
        .map((o) => `${o.taughtNickname ?? o.canonicalName} ${o.distance.toFixed(1)}m ${o.relativeDir}`)
        .join(', ') + clipPart
    );
  }

  /**
   * Builds a live spatial-semantic sentence & tiny UI caption encoded continuously
   * through Ears (BGE) -> Tier B1 (Semantic MoE) so Ears stays genuinely active.
   */
  public buildLiveSpatialSentence(): { sentence: string; caption: string } {
    const st = worldStore.getState();
    const objects = this.getPerceivedObjects().filter((o) => o.category !== 'sky');
    const nearest = objects[0];
    const second = objects[1];
    const ahead = objects.find((o) => o.relativeDir === 'ahead' && o.id !== nearest?.id);
    const ground = this.getGroundLevelObjects(4.2)[0];
    const mood = worldStore.anim.dominantEmotion || st.mood || 'curious';

    const n1 = nearest ? nearest.taughtNickname ?? nearest.canonicalName : 'paper clearing';
    const n2 = second ? second.taughtNickname ?? second.canonicalName : null;

    const shortName = (raw: string) =>
      raw
        .replace(/^(painting|paper boat|flower|potted|garden|stacked|ink|lantern)\s+/i, '')
        .split(/\s+/)
        .slice(0, 2)
        .join(' ');

    const caption =
      nearest && n2
        ? `near ${shortName(n1)} & ${shortName(n2)}`
        : nearest
          ? `near ${shortName(n1)} (${nearest.distance.toFixed(1)}m)`
          : 'scanning clearing';

    const parts: string[] = [];
    if (nearest) {
      parts.push(
        `${worldStore.anim.isSitting ? 'Sitting' : worldStore.anim.isMoving ? 'Walking' : 'Standing'} ${nearest.distance.toFixed(1)}m from ${n1}`,
      );
    }
    if (ahead) {
      parts.push(`ahead is ${ahead.taughtNickname ?? ahead.canonicalName}`);
    }
    if (ground) {
      parts.push(`on ground is ${ground.taughtNickname ?? ground.canonicalName}`);
    }
    if (st.carouselSpinning) {
      parts.push('carousel playing waltz');
    }
    parts.push(`feeling ${mood}`);

    return {
      sentence: parts.join('; '),
      caption,
    };
  }

  /**
   * Encodes live egocentric 3D world-graph state into a fixed 96-dim Float32Array vector
   * consumed by Tier B2 `MiWorldCognitiveMoE` (~4.33M).
   */
  public encodeEgocentricVector96(): Float32Array {
    const out = new Float32Array(WORLD_STATE_DIM); // 96
    const st = worldStore.getState();
    const objects = this.getPerceivedObjects();

    // 0..7: Global world state (circadian, light, weather, carousel, butterflies, drawings)
    out[0] = clamp(worldStore.anim.circadianHour / 24, 0, 1);
    out[1] = clamp(worldStore.anim.ambientLightLevel, 0, 1);
    out[2] = st.settings.weather === 'drizzle' ? 1 : st.settings.weather === 'petals' ? 0.5 : 0;
    out[3] = st.carouselSpinning ? 1 : st.carouselWinding ? 0.5 : 0;
    out[4] = clamp(st.carouselEnergy, 0, 1);
    const activeBf = getEffectiveButterflyCount(
      miConfigRef.current.world.butterflyCount,
      st.settings.ambientLife,
    );
    out[5] = clamp(activeBf / 10, 0, 1);
    out[6] =
      activeBf > 0 && (st.caughtButterfly || worldStore.anim.butterflyPerchOnMi !== 'none')
        ? st.caughtButterfly
          ? 1
          : 0.5
        : 0;
    out[7] = st.floorDataUrl || st.easelDataUrl ? 1 : 0;

    // 8..15: Mi body & world prop state
    const discNorm = carouselLiveRef.enabled ? CAROUSEL_DISC_RADIUS : 10;
    out[8] = clamp(worldStore.anim.position[0] / discNorm, -1, 1);
    out[9] = clamp(worldStore.anim.position[2] / discNorm, -1, 1);
    out[10] = Math.sin(worldStore.anim.facingAngle);
    out[11] = Math.cos(worldStore.anim.facingAngle);
    out[12] = worldStore.anim.isSitting ? 1 : 0;
    out[13] = carouselLiveRef.enabled
      ? carouselLiveRef.era === 'white_void'
        ? 0
        : 1
      : st.settings.gazeboEnabled
        ? 1
        : 0;
    out[14] = carouselLiveRef.enabled
      ? clamp(carouselStore.getSnapshot().viewerFlowers.length / 16, 0, 1)
      : clamp(st.gardenFlowers / 8, 0, 1);
    out[15] = st.originalBallRemoved ? -0.5 : 1;

    // 16..23: Social & causal memory recency signals
    out[16] = clamp(this.causalEvents.length / 15, 0, 1);
    out[17] = clamp(this.taughtMemories.length / 24, 0, 1);
    out[18] = this.drawingLabels.floor ? clamp(this.drawingLabels.floor.confidence, 0, 1) : 0;
    out[19] = this.drawingLabels.easel ? clamp(this.drawingLabels.easel.confidence, 0, 1) : 0;
    out[20] = st.lanternBoosted ? 1 : 0;
    out[21] = clamp(st.butterflyTrust, 0, 1);
    out[22] = clamp(st.mailboxLetters.length / 5, 0, 1);
    out[23] = st.heldProp !== 'none' ? 1 : 0;

    // 24..95: Top 18 closest perceived objects x 4 features (invDist, sinBearing, cosBearing, visible)
    const maxSlots = 18;
    for (let i = 0; i < Math.min(maxSlots, objects.length); i++) {
      const o = objects[i];
      const base = 24 + i * 4;
      out[base] = clamp(1 - o.distance / 12, 0, 1);
      out[base + 1] = Math.sin(o.bearingRad);
      out[base + 2] = Math.cos(o.bearingRad);
      out[base + 3] = o.visible ? 1 : 0;
    }

    return out;
  }

  /** Legacy alias returning the 96-dim egocentric vector */
  public encodeEgocentricVector64(): Float32Array {
    return this.encodeEgocentricVector96();
  }

  /**
   * Builds a compact, grounded natural-language 3D world perception summary
   * injected into Gemini, optional frozen local LLM, and offline conversational replies.
   */
  public buildGroundedContext(queryVec?: Float32Array): string {
    const st = worldStore.getState();
    const objects = this.getPerceivedObjects();
    const nearest = objects.slice(0, 6);
    const phase = getCircadianPhase(worldStore.anim.circadianHour);
    const timeStr = formatClockHour(worldStore.anim.circadianHour);

    const lines: string[] = [
      `[MI 3D WORLD PERCEPTION]`,
      `Time & Sky: ${timeStr} (${phase}), weather=${st.settings.weather}, gazebo=${st.settings.gazeboEnabled ? 'on' : 'off'}, sitting=${worldStore.anim.isSitting ? 'yes' : 'no'}, heldProp=${st.heldProp}.`,
      `Nearby Objects (egocentric):`,
      ...nearest.map((o) => {
        const nick = o.taughtNickname ? ` (called "${o.taughtNickname}")` : '';
        return `- ${o.canonicalName}${nick}: ${o.distance.toFixed(1)}m ${o.relativeDir}${o.visible ? '' : ' [out of view]'} · ${o.liveState}`;
      }),
    ];

    const recent = this.getRecentEvents(6);
    if (recent.length > 0) {
      lines.push(`Recent Causal Events:`);
      for (const ev of recent) {
        lines.push(`- ${ev.description} (${formatRelativeAge(ev.timestamp)})`);
      }
    }

    if (queryVec && this.taughtMemories.length > 0) {
      const relevant = this.retrieveRelevantMemories(queryVec, 4, 0.14);
      if (relevant.length > 0) {
        lines.push(`Relevant User-Taught Memories:`);
        for (const r of relevant) {
          lines.push(`- ${r.memory.text}`);
        }
      }
    } else if (this.taughtMemories.length > 0) {
      lines.push(
        `User-Taught Memories: ${this.taughtMemories
          .slice(0, 4)
          .map((m) => m.text)
          .join('; ')}`,
      );
    }

    return lines.join('\n');
  }
}

export const miWorldModel = new MiWorldModel();
