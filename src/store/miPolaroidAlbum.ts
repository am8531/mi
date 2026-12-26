/**
 * Sketchbook Polaroid Camera & Keepsake Album (`miPolaroidAlbum.ts`)
 * ------------------------------------------------------------------
 * Captures the live 3D WebGL scene into an authentic paper-and-ink framed
 * Polaroid with Mi's handwritten mood/season caption and date stamp, and
 * persists up to 14 keepsakes in localStorage (`mi_polaroid_album_v1`).
 *
 * Pure caption helpers are DOM-free and unit-tested directly.
 */

import { useSyncExternalStore } from 'react';
import type { CarouselSeason } from './carouselStore';

export const POLAROID_ALBUM_STORAGE_KEY = 'mi_polaroid_album_v1';
export const MAX_POLAROID_SNAPSHOTS = 14;

export interface PolaroidSnapshot {
  id: string;
  dataUrl: string;
  caption: string;
  season: CarouselSeason;
  twilight: boolean;
  mood: string;
  createdAt: number;
}

export interface PolaroidCaptionContext {
  season: CarouselSeason;
  twilight: boolean;
  mood: string;
  activity?: string | null;
  catchRally?: number;
  userName?: string | null;
}

const SEASON_LABELS: Record<CarouselSeason, string> = {
  winter: 'winter',
  spring: 'spring',
  summer: 'summer',
  autumn: 'autumn',
};

export function formatSeasonTag(season: CarouselSeason, twilight: boolean): string {
  const s = SEASON_LABELS[season] ?? 'winter';
  return twilight ? `${s} twilight` : s;
}

/**
 * Pure helper: composes a charming, authentic lowercase handwritten Polaroid caption
 * grounded in Mi's live season, twilight state, mood, catch rally, and activity.
 */
export function composePolaroidCaption(ctx: PolaroidCaptionContext): string {
  const nameTail = ctx.userName ? ` with ${ctx.userName.toLowerCase()}` : '';
  if ((ctx.catchRally ?? 0) >= 3) {
    return `${ctx.catchRally} passes in a row${nameTail}!`;
  }
  const act = (ctx.activity ?? '').toLowerCase();
  if (act.includes('sketch') || act.includes('easel') || act.includes('draw')) {
    return `caught mid-sketch in ${formatSeasonTag(ctx.season, ctx.twilight)}.`;
  }
  if (act.includes('carousel')) {
    return `spinning the mini carousel${nameTail}.`;
  }
  if (ctx.mood === 'smug') {
    return "definitely didn't peek under the cups.";
  }
  if (ctx.mood === 'surprised') {
    return "w-wait, i wasn't even ready yet!";
  }
  if (ctx.twilight) {
    return `starry ${ctx.season} twilight by the lantern.`;
  }
  switch (ctx.season) {
    case 'spring':
      return `cherry petals drifting past the gazebo${nameTail}.`;
    case 'summer':
      return `warm sunlit afternoon on the disc${nameTail}.`;
    case 'autumn':
      return `amber leaves falling quietly${nameTail}.`;
    case 'winter':
    default:
      return `quiet winter snowfall${nameTail}.`;
  }
}

export interface PolaroidReactionSpec {
  line: string;
  expression: 'teasing_wink' | 'flustered_blush' | 'proud_puff' | 'beaming_joy';
  mood: 'happy' | 'surprised' | 'smug';
  cheerMs: number;
}

const POLAROID_REACTIONS: readonly PolaroidReactionSpec[] = [
  {
    line: "w-wait—did you just take a picture of me?!",
    expression: 'flustered_blush',
    mood: 'surprised',
    cheerMs: 0,
  },
  {
    line: 'hold on, get my good side next time!',
    expression: 'teasing_wink',
    mood: 'smug',
    cheerMs: 0,
  },
  {
    line: 'hehe, keep that one safe in the album, okay?',
    expression: 'beaming_joy',
    mood: 'happy',
    cheerMs: 1800,
  },
  {
    line: 'oh! framed like a real sketchbook postcard.',
    expression: 'proud_puff',
    mood: 'happy',
    cheerMs: 0,
  },
];

let reactionCursor = 0;

export function pickPolaroidShutterReaction(): PolaroidReactionSpec {
  const spec = POLAROID_REACTIONS[reactionCursor % POLAROID_REACTIONS.length];
  reactionCursor += 1;
  return spec;
}

/**
 * Composites a live 3D WebGL canvas into an authentic paper-and-ink framed Polaroid JPEG dataUrl.
 */
export function renderFramedPolaroidDataUrl(
  sourceCanvas: HTMLCanvasElement,
  meta: { caption: string; seasonLabel: string; dateLabel?: string },
): string | null {
  if (!sourceCanvas || sourceCanvas.width <= 0 || sourceCanvas.height <= 0) return null;
  const outW = 640;
  const outH = 760;
  const padX = 34;
  const padTop = 34;
  const photoW = outW - padX * 2;
  const photoH = 540;

  const canvas = document.createElement('canvas');
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  // Warm sketchbook paper cardstock background
  ctx.fillStyle = '#FAF8F2';
  ctx.fillRect(0, 0, outW, outH);

  // Subtle paper grain border
  ctx.strokeStyle = '#1E1D20';
  ctx.lineWidth = 5;
  ctx.strokeRect(2.5, 2.5, outW - 5, outH - 5);

  // Center-crop the WebGL canvas cleanly into the Polaroid photo window
  const srcAspect = sourceCanvas.width / sourceCanvas.height;
  const dstAspect = photoW / photoH;
  let sx = 0;
  let sy = 0;
  let sw = sourceCanvas.width;
  let sh = sourceCanvas.height;
  if (srcAspect > dstAspect) {
    sw = sourceCanvas.height * dstAspect;
    sx = (sourceCanvas.width - sw) * 0.5;
  } else {
    sh = sourceCanvas.width / dstAspect;
    sy = (sourceCanvas.height - sh) * 0.5;
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(padX, padTop, photoW, photoH);
  ctx.clip();
  ctx.drawImage(sourceCanvas, sx, sy, sw, sh, padX, padTop, photoW, photoH);
  ctx.restore();

  // Crisp charcoal ink photo border
  ctx.strokeStyle = '#1E1D20';
  ctx.lineWidth = 3;
  ctx.strokeRect(padX, padTop, photoW, photoH);

  // Handwritten Mi caption on bottom cardstock strip
  ctx.fillStyle = '#1E1D20';
  ctx.font = 'italic 600 28px Georgia, "Times New Roman", serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(meta.caption.slice(0, 44), outW * 0.5, padTop + photoH + 74);

  // Quiet bottom meta stamp (season + date)
  const dateText =
    meta.dateLabel ??
    new Date().toLocaleDateString(undefined, { month: 'short', day: 'numeric' }).toLowerCase();
  ctx.fillStyle = '#75727d';
  ctx.font = '500 16px "IBM Plex Mono", ui-monospace, monospace';
  ctx.textAlign = 'left';
  ctx.fillText(meta.seasonLabel.toLowerCase(), padX + 4, outH - 30);
  ctx.textAlign = 'right';
  ctx.fillText(dateText, outW - padX - 4, outH - 30);

  try {
    return canvas.toDataURL('image/jpeg', 0.84);
  } catch {
    return null;
  }
}

function readPersistedPolaroids(): PolaroidSnapshot[] {
  if (typeof window === 'undefined' || !window.localStorage) return [];
  try {
    const raw = window.localStorage.getItem(POLAROID_ALBUM_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (x): x is PolaroidSnapshot =>
          x &&
          typeof x.id === 'string' &&
          typeof x.dataUrl === 'string' &&
          typeof x.caption === 'string',
      )
      .slice(0, MAX_POLAROID_SNAPSHOTS);
  } catch {
    return [];
  }
}

class MiPolaroidAlbumStore {
  private items: PolaroidSnapshot[] = readPersistedPolaroids();
  private listeners = new Set<() => void>();

  public subscribe = (fn: () => void): (() => void) => {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  };

  public getSnapshot = (): readonly PolaroidSnapshot[] => this.items;

  private persist(): void {
    if (typeof window === 'undefined' || !window.localStorage) return;
    try {
      window.localStorage.setItem(POLAROID_ALBUM_STORAGE_KEY, JSON.stringify(this.items));
    } catch {
      // Trim oldest snapshot if localStorage quota is tight
      if (this.items.length > 4) {
        this.items = this.items.slice(0, Math.max(4, this.items.length - 3));
        try {
          window.localStorage.setItem(POLAROID_ALBUM_STORAGE_KEY, JSON.stringify(this.items));
        } catch {
          /* ignore */
        }
      }
    }
  }

  private emit(): void {
    this.persist();
    this.listeners.forEach((fn) => fn());
  }

  public addSnapshot(snap: Omit<PolaroidSnapshot, 'id' | 'createdAt'>): PolaroidSnapshot {
    const item: PolaroidSnapshot = {
      ...snap,
      id: `pol_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      createdAt: Date.now(),
    };
    this.items = [item, ...this.items].slice(0, MAX_POLAROID_SNAPSHOTS);
    this.emit();
    return item;
  }

  public deleteSnapshot(id: string): void {
    const next = this.items.filter((x) => x.id !== id);
    if (next.length === this.items.length) return;
    this.items = next;
    this.emit();
  }

  public clearAll(): void {
    if (this.items.length === 0) return;
    this.items = [];
    this.emit();
  }
}

export const miPolaroidAlbum = new MiPolaroidAlbumStore();

export function usePolaroidAlbum(): readonly PolaroidSnapshot[] {
  return useSyncExternalStore(
    miPolaroidAlbum.subscribe,
    miPolaroidAlbum.getSnapshot,
    miPolaroidAlbum.getSnapshot,
  );
}
