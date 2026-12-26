import { useSyncExternalStore } from 'react';
import { soundEngine } from '../audio/soundEngine';
import { miGameStateEngine } from '../brain/miGameStateEngine';
import { miBondStore } from '../brain/miEpisodicDistiller';
import { miWorldContinuity } from '../brain/miWorldContinuity';

export type CarouselEra = 'ep12_winter' | 'daylight_void' | 'white_void' | 'twilight';
export type CarouselSeason = 'winter' | 'spring' | 'summer' | 'autumn';
export type CarouselCarriedObject = 'none' | 'ball' | 'block' | 'lantern' | 'watering_can';
export type CarouselCarryEffortPhase = 'none' | 'squat_grab' | 'holding' | 'windup_throw';

export const CAROUSEL_OBJECT_WEIGHTS: Record<CarouselCarriedObject, number> = {
  none: 0,
  ball: 0.45,
  watering_can: 0.55,
  lantern: 0.65,
  block: 0.85,
};

export interface CarouselMailCard {
  id: string;
  text: string;
  author: string;
  receivedAt: number;
}

export interface CarouselViewerFlower {
  id: string;
  colorHex: string;
  centerColorHex?: string;
  style: 'daisy' | 'sunflower' | 'cluster' | 'tulip';
  offsetX: number;
  offsetZ: number;
  scale: number;
  height: number;
  rotY: number;
}

export interface CarouselShellGameState {
  phase: 'idle' | 'shuffling' | 'picking' | 'revealed';
  ballCupIndex: number; // 0, 1, 2
  liftedCupIndex: number | null;
  lastResult: 'none' | 'won' | 'missed' | 'yumi_cheated';
  shuffleSeq: number;
}

export interface CarouselTicTacToeState {
  board: Array<'' | 'X' | 'O'>;
  turn: 'X' | 'O';
  winner: '' | 'X' | 'O' | 'draw';
  /** Ep 6 iconic Yumi rule-break: extra O drawn outside the 3x3 ink grid! */
  extraOutsideO: boolean;
  /** Ep 6 iconic Yumi rule-break: cell scribbled out with spiral ink loops! */
  scribbledCell: number | null;
  /** Incremented every move so the ground canvas plays progressive ink stroke draw-in. */
  lastMoveSeq: number;
  lastPlayerCell: number | null;
  lastYumiCell: number | null;
  lastCheatKind: 'none' | 'outside_o' | 'scribble_x';
}

export interface CarouselWorldState {
  /** Master toggle for faithful Project Carousel world & HUD (100% reversible). */
  enabled: boolean;
  /** Internal atmosphere era synced cleanly from season + twilightMode (keeps neural/audio parity). */
  era: CarouselEra;
  /** Active world season: winter, spring, summer, or autumn. */
  season: CarouselSeason;
  /** Starry twilight lighting toggle available across all 4 seasons. */
  twilightMode: boolean;
  /** Live back-and-forth catch rally count with Mi. */
  catchRallyCount: number;
  /** True when the Sketchbook Polaroid Album modal is open. */
  polaroidAlbumOpen: boolean;
  /** Optional top-right mood status card toggle. */
  showEp1StatusCard: boolean;
  /** Toggle to reveal the legacy Meadow HUD at any time. */
  showLegacyHud: boolean;
  /** Ep 7–12 default plum wide-brimmed sun hat toggle (independent of old legacy localStorage). */
  yumiWearHat: boolean;
  /** Creator Tools slide-over drawer open state. */
  creatorDrawerOpen: boolean;
  /** Currently displayed tilted handwritten !mail postcard on the right. */
  activeMailCard: CarouselMailCard | null;
  /** Queue / archive of !mail postcards. */
  mailArchive: CarouselMailCard[];
  /** Ep 9 mixed-media crayon-scribble flowers (clean, zero name labels). */
  viewerFlowers: CarouselViewerFlower[];
  /** Ep 10 & Short "Cheater" 3-cup shell game state. */
  shellGame: CarouselShellGameState;
  /** Ep 6 ground ink 3x3 tic-tac-toe board state. */
  ticTacToe: CarouselTicTacToeState;
  /** Ep 12 halftone pine tree pinned keepsake notes. */
  treeNotes: readonly string[];
  /** True when the interactive Winter Pine Keepsake Notes card is open. */
  pineNotesOpen: boolean;
  /** Sequence counter bumped whenever Yumi looks in the Ep 11 standing mirror. */
  mirrorInspectSeq: number;
  /** Ep 11 knocked-flat standing mirror toggle ("did it fall down?"). */
  mirrorFallen: boolean;
  /** Optional custom easel sketch drawn inside Carousel mode (null = Yumi's canonical Ep 5 ink painting). */
  customEaselDataUrl: string | null;
}

export const CAROUSEL_DISC_RADIUS = 10.2;
export const CAROUSEL_WALKABLE_RADIUS = 9.25;

/**
 * Canonical Ep 12 World Coordinates (intimate r = 10.2m circular disc)
 * Matching `ep10_full_world.png`, `ep11_mirror.png`, and `ep12_winter_world.png`.
 */
export const CAROUSEL_ANCHORS = {
  gazebo: [-2.65, 0, -2.55] as [number, number, number],
  benchSeat: [-2.55, 0, -2.5] as [number, number, number],
  carousel: [-1.18, 0, -0.92] as [number, number, number],
  garden: [-4.15, 0, 1.45] as [number, number, number],
  ticTacToe: [-1.65, 0, 1.85] as [number, number, number],
  easel: [-3.55, 0, -0.55] as [number, number, number],
  mailbox: [0.85, 0, -4.15] as [number, number, number],
  pineTree: [3.15, 0, -2.75] as [number, number, number],
  lantern: [1.55, 0, -1.15] as [number, number, number],
  mirror: [3.25, 0, -0.35] as [number, number, number],
  shellCups: [1.85, 0, 1.38] as [number, number, number],
  blocks: [2.35, 0, 0.95] as [number, number, number],
  ball: [0.95, 0, 1.45] as [number, number, number],
} as const;

export const CAROUSEL_STATIC_COLLIDERS: ReadonlyArray<{
  id: string;
  x: number;
  z: number;
  radius: number;
}> = [
  { id: 'bench', x: CAROUSEL_ANCHORS.benchSeat[0], z: CAROUSEL_ANCHORS.benchSeat[2], radius: 1.05 },
  { id: 'carousel', x: CAROUSEL_ANCHORS.carousel[0], z: CAROUSEL_ANCHORS.carousel[2], radius: 0.56 },
  { id: 'garden', x: CAROUSEL_ANCHORS.garden[0], z: CAROUSEL_ANCHORS.garden[2], radius: 1.25 },
  { id: 'easel', x: CAROUSEL_ANCHORS.easel[0], z: CAROUSEL_ANCHORS.easel[2], radius: 0.65 },
  { id: 'mailbox', x: CAROUSEL_ANCHORS.mailbox[0], z: CAROUSEL_ANCHORS.mailbox[2], radius: 0.48 },
  { id: 'tree', x: CAROUSEL_ANCHORS.pineTree[0], z: CAROUSEL_ANCHORS.pineTree[2], radius: 0.95 },
  { id: 'mirror', x: CAROUSEL_ANCHORS.mirror[0], z: CAROUSEL_ANCHORS.mirror[2], radius: 0.72 },
  { id: 'blocks', x: CAROUSEL_ANCHORS.blocks[0], z: CAROUSEL_ANCHORS.blocks[2], radius: 0.55 },
  { id: 'shell_cups', x: CAROUSEL_ANCHORS.shellCups[0], z: CAROUSEL_ANCHORS.shellCups[2], radius: 0.52 },
];

const STORAGE_KEY = 'project_carousel_state_v2';

export const DEFAULT_MAIL_ARCHIVE: readonly CarouselMailCard[] = [
  {
    id: 'mail_ep04',
    text: "Hi yumi, i hope you're having a great day. I bet it gets lonely when your creator isn't around, so you should ask them for more objects to interact with. Best of luck!",
    author: '@georgemalis4274',
    receivedAt: 1,
  },
  {
    id: 'mail_ep07',
    text: "I'm Nobody! Who are you? Are you — Nobody — too? Then there's a pair of us!",
    author: '@MisterAkuru',
    receivedAt: 2,
  },
  {
    id: 'mail_ep10',
    text: 'Even when everything turns grey and quiet, the lantern stays warm for you.',
    author: '@nulevoy',
    receivedAt: 3,
  },
  {
    id: 'mail_ep11',
    text: 'Look closely at the mirror — the person looking back is really you, Yumi.',
    author: '@pochipochipo3133',
    receivedAt: 4,
  },
  {
    id: 'mail_ep12',
    text: 'Merry winter, Yumi. Everyone who visited left a little note on the tree for you.',
    author: '@trentogimor9479',
    receivedAt: 5,
  },
];

export const DEFAULT_VIEWER_FLOWERS: readonly CarouselViewerFlower[] = [
  // Organic lush mixed-media crayon-scribble cluster matching Ep 9 & Ep 12 (zero name labels!)
  { id: 'fl_1', colorHex: '#3fa7e0', style: 'daisy', offsetX: 0.42, offsetZ: -0.22, scale: 1.38, height: 1.32, rotY: 0.25 },
  { id: 'fl_2', colorHex: '#eba92a', centerColorHex: '#d5a87e', style: 'sunflower', offsetX: -0.68, offsetZ: 0.14, scale: 1.32, height: 1.18, rotY: -0.18 },
  { id: 'fl_3', colorHex: '#e65a3c', style: 'daisy', offsetX: 0.62, offsetZ: -0.45, scale: 1.12, height: 1.12, rotY: 0.42 },
  { id: 'fl_4', colorHex: '#8a62b8', style: 'daisy', offsetX: -0.52, offsetZ: -0.35, scale: 1.15, height: 1.16, rotY: -0.32 },
  { id: 'fl_5', colorHex: '#2f9d73', style: 'daisy', offsetX: -0.12, offsetZ: -0.52, scale: 1.08, height: 1.08, rotY: 0.12 },
  { id: 'fl_6', colorHex: '#3c77d1', style: 'tulip', offsetX: 0.02, offsetZ: 0.26, scale: 1.06, height: 0.94, rotY: -0.08 },
  { id: 'fl_7', colorHex: '#467ed6', style: 'cluster', offsetX: 0.26, offsetZ: 0.58, scale: 1.16, height: 0.88, rotY: 0.16 },
  { id: 'fl_8', colorHex: '#f0b83a', style: 'cluster', offsetX: -0.24, offsetZ: -0.12, scale: 0.96, height: 0.92, rotY: -0.22 },
  { id: 'fl_9', colorHex: '#d9485f', style: 'daisy', offsetX: -0.78, offsetZ: 0.52, scale: 0.86, height: 0.72, rotY: 0.35 },
  { id: 'fl_10', colorHex: '#6a52a8', style: 'cluster', offsetX: 0.78, offsetZ: 0.24, scale: 0.84, height: 0.74, rotY: -0.28 },
  { id: 'fl_11', colorHex: '#f2c144', style: 'daisy', offsetX: -0.38, offsetZ: 0.66, scale: 0.82, height: 0.68, rotY: 0.18 },
  { id: 'fl_12', colorHex: '#45a889', style: 'tulip', offsetX: 0.52, offsetZ: 0.52, scale: 0.86, height: 0.72, rotY: -0.14 },
];

export const DEFAULT_TREE_NOTES: readonly string[] = [
  'keep the lantern lit',
  'wind the carousel once',
  'watch the quiet snow',
  'draw something small',
  'check the mirror',
  "don't peek under the cups",
];

const FLOWER_COLORS = ['#d94343', '#4a7fc1', '#e5a93b', '#7d5ba6', '#3d9970', '#e67e3b', '#4ea8de'];
const FLOWER_STYLES: ReadonlyArray<CarouselViewerFlower['style']> = [
  'daisy',
  'sunflower',
  'cluster',
  'tulip',
];

export function checkTicTacToeWinner(
  board: ReadonlyArray<'' | 'X' | 'O'>,
): '' | 'X' | 'O' | 'draw' {
  const lines = [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8],
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
    [0, 4, 8],
    [2, 4, 6],
  ];
  for (let i = 0; i < lines.length; i++) {
    const [a, b, c] = lines[i];
    if (board[a] && board[a] === board[b] && board[a] === board[c]) {
      return board[a];
    }
  }
  for (let i = 0; i < 9; i++) {
    if (!board[i]) return '';
  }
  return 'draw';
}

export function pickYumiTicTacToeMove(board: ReadonlyArray<'' | 'X' | 'O'>): number {
  const empty: number[] = [];
  for (let i = 0; i < 9; i++) {
    if (!board[i]) empty.push(i);
  }
  if (empty.length === 0) return -1;

  // 1. Win if possible
  for (const idx of empty) {
    const test = [...board];
    test[idx] = 'O';
    if (checkTicTacToeWinner(test) === 'O') return idx;
  }
  // 2. Block player win
  for (const idx of empty) {
    const test = [...board];
    test[idx] = 'X';
    if (checkTicTacToeWinner(test) === 'X') return idx;
  }
  // 3. Center or corner
  if (board[4] === '') return 4;
  const corners = [0, 2, 6, 8].filter((c) => board[c] === '');
  if (corners.length > 0) return corners[Math.floor(Math.random() * corners.length)];
  return empty[Math.floor(Math.random() * empty.length)];
}

/** Shared mutable live state for zero-GC 60 FPS reads inside R3F useFrame. */
export const carouselLiveRef = {
  enabled: true,
  era: 'ep12_winter' as CarouselEra,
  season: 'winter' as CarouselSeason,
  twilightMode: false,
  yumiWearHat: false,
  hasActiveMail: false,
  /** Live interactive sky wind-gust impulse (swirls seasonal particles & flutters Mi's hair/bow). */
  windGustStrength: 0,
  windGustUntil: 0,
  /** Live twilight shooting star tracker so Mi gazes up & makes a wish as it arcs across the sky. */
  shootingStarActive: false,
  shootingStarPos: [0, 5.2, -9.5] as [number, number, number],
  /** Live 2-way Catch co-play rally counter & timestamp when user passed the ball toward Mi. */
  catchRallyCount: 0,
  pendingBallCatchAt: 0,
  pendingBallPasserPos: [0, 0, 3.6] as [number, number, number],
  /** Timestamp (performance.now()) until which orbiting yellow dizzy stars + @ @ eyes show. */
  yumiDizzyUntil: 0,
  /** Timestamp until which Yumi shows closed-eye peeking blush (`— —`, Short "Cheater"). */
  yumiPeekingUntil: 0,
  /** Timestamp until which Yumi raises BOTH white sphere hands high beside her hat (`^ ^` + `u`). */
  yumiCheeringUntil: 0,
  /** World-space position & live intensity of Yumi's warm amber lantern (Ep 10–12). */
  lanternPos: [1.55, 0.25, -1.15] as [number, number, number],
  lanternIntensity: 1.0,
  /** Live cup shuffle animation timer & target offsets. */
  cupLiftProgress: [0, 0, 0] as [number, number, number],
  cupOrder: [0, 1, 2] as [number, number, number],
  /** Incremented whenever Yumi autonomously knocks over the wooden blocks. */
  blocksToppleSeq: 0,
  /** Incremented whenever blocks should physically spring back into a neat 3-cube stack. */
  blocksRestackSeq: 0,
  /** Real 3D world object currently lifted & cradled by Yumi's two white sphere hands. */
  carriedObject: 'none' as CarouselCarriedObject,
  /** Which halftone block (0..2) is currently lifted when carriedObject === 'block'. */
  carriedBlockIndex: -1,
  /** Normalized physical mass of carried object (0 = empty, 0.85 = heavy halftone cube). */
  carryWeight: 0,
  /** Physical effort phase driving squat-grab crouch, weighted hold, and throw wind-up. */
  carryEffortPhase: 'none' as CarouselCarryEffortPhase,
  carryEffortUntil: 0,
  /** Live world-space midpoint between Yumi's two hands (updated every frame in ChibiCharacter). */
  carryAnchorWorldPos: [0, 0.56, 0.44] as [number, number, number],
  /** One-shot physical throw/drop impulse consumed by CarouselCanonicalProps. */
  throwObjectSeq: 0,
  throwObjectKind: 'none' as 'none' | 'ball' | 'block',
  throwBlockIndex: -1,
  throwDir: [0, 0, 1] as [number, number, number],
  throwPower: 5.2,
  /** Physical body recoil impulse fed into Yumi's squash & pitch springs on impact/bonk/heave. */
  bodyRecoilSeq: 0,
  bodyRecoilSquash: 0,
  bodyRecoilPitch: 0,
  /** Live world-space centers of all 3 halftone blocks for Yumi collision & pickup targeting. */
  blockWorldPositions: [
    [CAROUSEL_ANCHORS.blocks[0] - 0.24, 0.18, CAROUSEL_ANCHORS.blocks[2] + 0.04],
    [CAROUSEL_ANCHORS.blocks[0] + 0.24, 0.18, CAROUSEL_ANCHORS.blocks[2] - 0.05],
    [CAROUSEL_ANCHORS.blocks[0] + 0.01, 0.54, CAROUSEL_ANCHORS.blocks[2] - 0.01],
  ] as [[number, number, number], [number, number, number], [number, number, number]],
  /** True while user is directly grabbing/dragging the ball or a block with pointer. */
  userDraggingProp: false,
  /** Live Creator Tools drawer open flag for smooth horizontal camera framing. */
  creatorDrawerOpen: false,
  /** Incremented to trigger Yumi picking up & pouring the real 3D watering can. */
  waterFlowersSeq: 0,
};

function loadPersisted(): Partial<
  Pick<
    CarouselWorldState,
    'enabled' | 'era' | 'season' | 'twilightMode' | 'showEp1StatusCard' | 'showLegacyHud' | 'yumiWearHat' | 'treeNotes'
  >
> {
  if (typeof window === 'undefined' || !window.localStorage) return {};
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    const era =
      parsed.era === 'ep12_winter' ||
      parsed.era === 'daylight_void' ||
      parsed.era === 'white_void' ||
      parsed.era === 'twilight'
        ? parsed.era
        : undefined;
    const season =
      parsed.season === 'winter' ||
      parsed.season === 'spring' ||
      parsed.season === 'summer' ||
      parsed.season === 'autumn'
        ? parsed.season
        : undefined;
    const treeNotes = Array.isArray(parsed.treeNotes)
      ? parsed.treeNotes
          .filter((n): n is string => typeof n === 'string' && n.trim().length > 0)
          .slice(0, 6)
      : undefined;
    return {
      enabled: typeof parsed.enabled === 'boolean' ? parsed.enabled : undefined,
      era,
      season,
      twilightMode: typeof parsed.twilightMode === 'boolean' ? parsed.twilightMode : undefined,
      showEp1StatusCard:
        typeof parsed.showEp1StatusCard === 'boolean' ? parsed.showEp1StatusCard : undefined,
      showLegacyHud:
        typeof parsed.showLegacyHud === 'boolean' ? parsed.showLegacyHud : undefined,
      yumiWearHat:
        typeof parsed.yumiWearHat === 'boolean' ? parsed.yumiWearHat : undefined,
      treeNotes: treeNotes && treeNotes.length > 0 ? treeNotes : undefined,
    };
  } catch {
    return {};
  }
}

class CarouselStore {
  private state: CarouselWorldState;
  private listeners = new Set<() => void>();

  constructor() {
    const saved = loadPersisted();
    const initSeason: CarouselSeason = saved.season ?? 'winter';
    const initTwilight = saved.twilightMode ?? (saved.era === 'twilight');
    const initEra: CarouselEra =
      saved.era ??
      (initTwilight ? 'twilight' : initSeason === 'winter' ? 'ep12_winter' : 'daylight_void');
    this.state = {
      enabled: saved.enabled ?? true,
      era: initEra,
      season: initSeason,
      twilightMode: initTwilight,
      catchRallyCount: 0,
      polaroidAlbumOpen: false,
      showEp1StatusCard: saved.showEp1StatusCard ?? false,
      showLegacyHud: saved.showLegacyHud ?? false,
      yumiWearHat: saved.yumiWearHat ?? false,
      creatorDrawerOpen: false,
      activeMailCard: null,
      mailArchive: [...DEFAULT_MAIL_ARCHIVE],
      viewerFlowers: [...DEFAULT_VIEWER_FLOWERS],
      shellGame: {
        phase: 'idle',
        ballCupIndex: 1,
        liftedCupIndex: null,
        lastResult: 'none',
        shuffleSeq: 0,
      },
      ticTacToe: {
        // Clean empty 3x3 ground grid ready for a fresh match!
        board: ['', '', '', '', '', '', '', '', ''],
        turn: 'X',
        winner: '',
        extraOutsideO: false,
        scribbledCell: null,
        lastMoveSeq: 0,
        lastPlayerCell: null,
        lastYumiCell: null,
        lastCheatKind: 'none',
      },
      treeNotes: saved.treeNotes ?? DEFAULT_TREE_NOTES,
      pineNotesOpen: false,
      mirrorInspectSeq: 0,
      mirrorFallen: false,
      customEaselDataUrl: null,
    };
    carouselLiveRef.enabled = this.state.enabled;
    carouselLiveRef.era = this.state.era;
    carouselLiveRef.season = this.state.season;
    carouselLiveRef.twilightMode = this.state.twilightMode;
    carouselLiveRef.yumiWearHat = this.state.yumiWearHat;
    carouselLiveRef.hasActiveMail = Boolean(this.state.activeMailCard);
    carouselLiveRef.creatorDrawerOpen = this.state.creatorDrawerOpen;
    soundEngine.setEraAudioProfile(this.state.era);
  }

  public getSnapshot = (): CarouselWorldState => this.state;

  public subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  private commit(patch: Partial<CarouselWorldState>, persist = false): void {
    this.state = { ...this.state, ...patch };
    carouselLiveRef.enabled = this.state.enabled;
    carouselLiveRef.era = this.state.era;
    carouselLiveRef.season = this.state.season;
    carouselLiveRef.twilightMode = this.state.twilightMode;
    carouselLiveRef.catchRallyCount = this.state.catchRallyCount;
    carouselLiveRef.yumiWearHat = this.state.yumiWearHat;
    carouselLiveRef.hasActiveMail = Boolean(this.state.activeMailCard);
    carouselLiveRef.creatorDrawerOpen = this.state.creatorDrawerOpen;
    if (persist && typeof window !== 'undefined' && window.localStorage) {
      try {
        window.localStorage.setItem(
          STORAGE_KEY,
          JSON.stringify({
            enabled: this.state.enabled,
            era: this.state.era,
            season: this.state.season,
            twilightMode: this.state.twilightMode,
            showEp1StatusCard: this.state.showEp1StatusCard,
            showLegacyHud: this.state.showLegacyHud,
            yumiWearHat: this.state.yumiWearHat,
            treeNotes: this.state.treeNotes,
          }),
        );
      } catch {
        /* ignore quota errors */
      }
    }
    this.listeners.forEach((fn) => fn());
  }

  public setEnabled(enabled: boolean): void {
    this.commit({ enabled }, true);
  }

  public setEra(era: CarouselEra): void {
    const nextSeason: CarouselSeason =
      era === 'ep12_winter' ? 'winter' : this.state.season;
    const nextTwilight = era === 'twilight';
    this.commit({ era, season: nextSeason, twilightMode: nextTwilight }, true);
    soundEngine.setEraAudioProfile(era);
  }

  public setSeason(season: CarouselSeason): void {
    const nextEra: CarouselEra = this.state.twilightMode
      ? 'twilight'
      : season === 'winter'
        ? 'ep12_winter'
        : 'daylight_void';
    this.commit({ season, era: nextEra }, true);
    soundEngine.setEraAudioProfile(nextEra);
  }

  public setTwilightMode(twilightMode: boolean): void {
    const nextEra: CarouselEra = twilightMode
      ? 'twilight'
      : this.state.season === 'winter'
        ? 'ep12_winter'
        : 'daylight_void';
    this.commit({ twilightMode, era: nextEra }, true);
    soundEngine.setEraAudioProfile(nextEra);
  }

  public triggerWindGust(strength = 1.0, durationMs = 2400): void {
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    carouselLiveRef.windGustStrength = Math.max(0.4, Math.min(1.6, strength));
    carouselLiveRef.windGustUntil = Math.max(carouselLiveRef.windGustUntil, now + durationMs);
  }

  public bumpCatchRally(): number {
    const next = this.state.catchRallyCount + 1;
    this.commit({ catchRallyCount: next });
    return next;
  }

  public resetCatchRally(): void {
    if (this.state.catchRallyCount === 0) return;
    this.commit({ catchRallyCount: 0 });
  }

  public setPolaroidAlbumOpen(polaroidAlbumOpen: boolean): void {
    this.commit({
      polaroidAlbumOpen,
      activeMailCard: polaroidAlbumOpen ? null : this.state.activeMailCard,
      pineNotesOpen: polaroidAlbumOpen ? false : this.state.pineNotesOpen,
    });
  }

  public setShowEp1StatusCard(showEp1StatusCard: boolean): void {
    this.commit({ showEp1StatusCard }, true);
  }

  public setShowLegacyHud(showLegacyHud: boolean): void {
    this.commit({ showLegacyHud }, true);
  }

  public setYumiWearHat(yumiWearHat: boolean): void {
    this.commit({ yumiWearHat }, true);
    miWorldContinuity.setWearingSunHat(yumiWearHat);
  }

  public setCreatorDrawerOpen(creatorDrawerOpen: boolean): void {
    this.commit({ creatorDrawerOpen });
  }

  public setPineNotesOpen(pineNotesOpen: boolean): void {
    this.commit({
      pineNotesOpen,
      activeMailCard: pineNotesOpen ? null : this.state.activeMailCard,
    });
  }

  public pinTreeNote(rawText: string): string | null {
    const clean = rawText.replace(/\s+/g, ' ').trim().slice(0, 40);
    if (!clean) return null;
    const deduped = this.state.treeNotes.filter(
      (n) => n.toLowerCase() !== clean.toLowerCase(),
    );
    const next = [clean, ...deduped].slice(0, 6);
    this.commit({ treeNotes: next }, true);
    return clean;
  }

  public openMailCard(card: CarouselMailCard | null): void {
    this.commit({ activeMailCard: card });
    soundEngine.setMailDuck(Boolean(card));
  }

  public openLatestMail(): CarouselMailCard {
    const archive = this.state.mailArchive;
    const latest = archive[archive.length - 1] ?? DEFAULT_MAIL_ARCHIVE[0];
    this.commit({ activeMailCard: latest });
    return latest;
  }

  public deliverNewMail(rawText: string, rawAuthor = '@viewer'): CarouselMailCard {
    const cleanText = rawText.replace(/\s*!mail\s*$/i, '').trim().slice(0, 260);
    const author = rawAuthor.trim().startsWith('@')
      ? rawAuthor.trim().slice(0, 32)
      : `@${rawAuthor.trim().slice(0, 31) || 'viewer'}`;
    const card: CarouselMailCard = {
      id: `mail_${Date.now()}`,
      text: cleanText || 'Thinking of you, Yumi.',
      author,
      receivedAt: Date.now(),
    };
    this.commit({
      activeMailCard: card,
      mailArchive: [...this.state.mailArchive.slice(-14), card],
    });
    return card;
  }

  public plantViewerFlower(): CarouselViewerFlower {
    const idx = this.state.viewerFlowers.length;
    const angle = idx * 2.39996;
    const radius = 0.28 + (idx % 4) * 0.2;
    const flower: CarouselViewerFlower = {
      id: `fl_${Date.now()}_${idx}`,
      colorHex: FLOWER_COLORS[idx % FLOWER_COLORS.length],
      style: FLOWER_STYLES[idx % FLOWER_STYLES.length],
      offsetX: Math.cos(angle) * radius,
      offsetZ: Math.sin(angle) * radius,
      scale: 0.88 + ((idx * 37) % 38) / 100,
      height: 0.72 + ((idx * 29) % 52) / 100,
      rotY: ((idx * 73) % 100) / 100 - 0.5,
    };
    this.commit({
      viewerFlowers: [...this.state.viewerFlowers.slice(-17), flower],
    });
    return flower;
  }

  public triggerYumiDizzy(durationMs = 3600): void {
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    carouselLiveRef.yumiDizzyUntil = Math.max(carouselLiveRef.yumiDizzyUntil, now + durationMs);
  }

  public triggerYumiPeeking(durationMs = 1900): void {
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    carouselLiveRef.yumiPeekingUntil = Math.max(carouselLiveRef.yumiPeekingUntil, now + durationMs);
  }

  public triggerBlocksTopple(): void {
    carouselLiveRef.blocksToppleSeq += 1;
    miWorldContinuity.setBlocksState('toppled');
  }

  public triggerBlocksRestack(): void {
    carouselLiveRef.blocksRestackSeq += 1;
    miWorldContinuity.setBlocksState('stacked');
  }

  public triggerWaterFlowers(actor: 'user' | 'mi' = 'mi'): void {
    carouselLiveRef.waterFlowersSeq += 1;
    miWorldContinuity.recordFlowersWatered(actor);
  }

  public triggerBodyRecoil(squash = -0.09, pitch = 0.12): void {
    carouselLiveRef.bodyRecoilSquash = squash;
    carouselLiveRef.bodyRecoilPitch = pitch;
    carouselLiveRef.bodyRecoilSeq += 1;
  }

  /**
   * Yumi physically squats, wraps both hands around a real 3D world object, and lifts it!
   */
  public pickUpWorldObject(kind: Exclude<CarouselCarriedObject, 'none'>, blockIndex = 2): void {
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    // Stowing any active mail card when Yumi grabs a physical world object so mail never stays glued to her hands!
    if (this.state.activeMailCard !== null) {
      this.openMailCard(null);
    }
    carouselLiveRef.carriedObject = kind;
    carouselLiveRef.carriedBlockIndex = kind === 'block' ? Math.max(0, Math.min(2, blockIndex)) : -1;
    carouselLiveRef.carryWeight = CAROUSEL_OBJECT_WEIGHTS[kind];
    carouselLiveRef.carryEffortPhase = 'squat_grab';
    carouselLiveRef.carryEffortUntil = now + 420;
    this.triggerBodyRecoil(-0.085 * carouselLiveRef.carryWeight, 0.14 * carouselLiveRef.carryWeight);
  }

  /**
   * Yumi either sets down or physically heaves/throws the currently carried 3D world object.
   */
  public dropOrThrowCarriedObject(
    mode: 'drop' | 'throw',
    dirX = 0,
    dirZ = 1,
    power = 5.2,
  ): CarouselCarriedObject {
    const prev = carouselLiveRef.carriedObject;
    if (prev === 'none') return 'none';
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const len = Math.hypot(dirX, dirZ) || 1;
    const nx = dirX / len;
    const nz = dirZ / len;

    if (prev === 'ball' || prev === 'block') {
      carouselLiveRef.throwObjectKind = prev;
      carouselLiveRef.throwBlockIndex = prev === 'block' ? Math.max(0, carouselLiveRef.carriedBlockIndex) : -1;
      carouselLiveRef.throwDir[0] = nx;
      carouselLiveRef.throwDir[1] = mode === 'throw' ? 1 : 0;
      carouselLiveRef.throwDir[2] = nz;
      carouselLiveRef.throwPower = mode === 'throw' ? power : 1.15;
      carouselLiveRef.throwObjectSeq += 1;
      if (prev === 'ball') {
        miWorldContinuity.recordBallMoved('mi');
      } else if (prev === 'block') {
        miWorldContinuity.setBlocksState('toppled');
      }
    }

    carouselLiveRef.carriedObject = 'none';
    carouselLiveRef.carriedBlockIndex = -1;
    carouselLiveRef.carryWeight = 0;
    carouselLiveRef.carryEffortPhase = mode === 'throw' ? 'windup_throw' : 'squat_grab';
    carouselLiveRef.carryEffortUntil = now + (mode === 'throw' ? 280 : 300);
    this.triggerBodyRecoil(mode === 'throw' ? 0.095 : -0.055, mode === 'throw' ? 0.16 : 0.10);
    return prev;
  }

  public triggerYumiCheering(durationMs = 2600): void {
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    carouselLiveRef.yumiCheeringUntil = Math.max(carouselLiveRef.yumiCheeringUntil, now + durationMs);
  }

  public toggleMirrorFallen(fallen?: boolean): boolean {
    const next = fallen !== undefined ? fallen : !this.state.mirrorFallen;
    this.commit({ mirrorFallen: next });
    miWorldContinuity.setMirrorFallen(next);
    return next;
  }

  public setCustomEaselDataUrl(url: string | null): void {
    this.commit({ customEaselDataUrl: url });
  }

  public startShellGame(): void {
    const ballCupIndex = Math.floor(Math.random() * 3);
    this.commit({
      shellGame: {
        phase: 'shuffling',
        ballCupIndex,
        liftedCupIndex: null,
        lastResult: 'none',
        shuffleSeq: this.state.shellGame.shuffleSeq + 1,
      },
    });
  }

  public finishShellShuffle(): void {
    if (this.state.shellGame.phase !== 'shuffling') return;
    this.commit({
      shellGame: {
        ...this.state.shellGame,
        phase: 'picking',
      },
    });
  }

  public pickShellCup(cupIndex: number, yumiCheats = false): 'won' | 'missed' | 'yumi_cheated' {
    const sg = this.state.shellGame;
    const idx = Math.max(0, Math.min(2, cupIndex));
    const result: 'won' | 'missed' | 'yumi_cheated' = yumiCheats
      ? 'yumi_cheated'
      : idx === sg.ballCupIndex
        ? 'won'
        : 'missed';
    this.commit({
      shellGame: {
        ...sg,
        phase: 'revealed',
        liftedCupIndex: idx,
        lastResult: result,
      },
    });
    miGameStateEngine.syncWorldGameState({
      shellPhase: 'revealed',
      shellLastResult:
        result === 'won' ? 'user_correct' : result === 'missed' ? 'user_wrong' : 'yumi_cheated',
      shellUpdatedAt: Date.now(),
    });
    miGameStateEngine.recordWorldGameOutcome({
      kind:
        result === 'won'
          ? 'shell_friend_win'
          : result === 'yumi_cheated'
            ? 'shell_cheat'
            : 'shell_mi_win',
    });
    miBondStore.recordGameMilestone();
    return result;
  }

  public resetShellGame(): void {
    this.commit({
      shellGame: {
        ...this.state.shellGame,
        phase: 'idle',
        liftedCupIndex: null,
        lastResult: 'none',
      },
    });
  }

  public playTicTacToeCell(cellIndex: number): {
    accepted: boolean;
    winner: '' | 'X' | 'O' | 'draw';
    yumiMove: number;
    cheatKind: 'none' | 'outside_o' | 'scribble_x';
  } {
    const ttt = this.state.ticTacToe;
    if (cellIndex < 0 || cellIndex > 8) {
      return { accepted: false, winner: ttt.winner, yumiMove: -1, cheatKind: 'none' };
    }
    // If previous game finished, tapping any cell starts a fresh round cleanly
    const freshRound = ttt.winner !== '';
    const baseBoard: Array<'' | 'X' | 'O'> = freshRound
      ? ['', '', '', '', '', '', '', '', '']
      : [...ttt.board];
    if (baseBoard[cellIndex] !== '') {
      return { accepted: false, winner: ttt.winner, yumiMove: -1, cheatKind: 'none' };
    }
    baseBoard[cellIndex] = 'X';
    let winner = checkTicTacToeWinner(baseBoard);
    let yumiMove = -1;
    let extraOutsideO = freshRound ? false : ttt.extraOutsideO;
    let scribbledCell = freshRound ? null : ttt.scribbledCell;
    let cheatKind: 'none' | 'outside_o' | 'scribble_x' = 'none';

    if (winner === '') {
      yumiMove = pickYumiTicTacToeMove(baseBoard);
      if (yumiMove >= 0) {
        baseBoard[yumiMove] = 'O';
        winner = checkTicTacToeWinner(baseBoard);
      }
      // Iconic Ep 6 cheeky rule-break (~22% chance after move 3): Yumi adds an extra O outside the 3x3 grid!
      const filledCount = baseBoard.filter(Boolean).length;
      if (!extraOutsideO && filledCount >= 4 && winner === '' && Math.random() < 0.24) {
        extraOutsideO = true;
        cheatKind = 'outside_o';
      }
    } else if (winner === 'X' && scribbledCell === null && Math.random() < 0.35) {
      // Iconic Ep 6 sore-loser scribble-out on one X cell!
      scribbledCell = cellIndex;
      cheatKind = 'scribble_x';
    }

    this.commit({
      ticTacToe: {
        board: baseBoard,
        turn: 'X',
        winner,
        extraOutsideO,
        scribbledCell,
        lastMoveSeq: ttt.lastMoveSeq + 1,
        lastPlayerCell: cellIndex,
        lastYumiCell: yumiMove >= 0 ? yumiMove : null,
        lastCheatKind: cheatKind,
      },
    });
    miGameStateEngine.syncWorldGameState({
      tttMovesCount: baseBoard.filter(Boolean).length,
      tttWinner: winner === '' ? null : winner,
      tttCheatedRecently: cheatKind !== 'none' || extraOutsideO || scribbledCell !== null,
      tttCheatKind: cheatKind === 'none' ? null : cheatKind,
      tttUpdatedAt: Date.now(),
    });
    if (cheatKind !== 'none') {
      miGameStateEngine.recordWorldGameOutcome({ kind: 'ttt_cheat' });
    }
    if (winner !== '') {
      miGameStateEngine.recordWorldGameOutcome({
        kind: winner === 'O' ? 'ttt_win_mi' : winner === 'X' ? 'ttt_win_friend' : 'ttt_draw',
      });
      miBondStore.recordGameMilestone();
    }
    return { accepted: true, winner, yumiMove, cheatKind };
  }

  public resetTicTacToe(): void {
    this.commit({
      ticTacToe: {
        board: ['', '', '', '', '', '', '', '', ''],
        turn: 'X',
        winner: '',
        extraOutsideO: false,
        scribbledCell: null,
        lastMoveSeq: this.state.ticTacToe.lastMoveSeq + 1,
        lastPlayerCell: null,
        lastYumiCell: null,
        lastCheatKind: 'none',
      },
    });
  }

  public bumpMirrorInspect(): number {
    const next = this.state.mirrorInspectSeq + 1;
    this.commit({ mirrorInspectSeq: next });
    miWorldContinuity.recordMirrorInspect();
    return next;
  }
}

export const carouselStore = new CarouselStore();

export function useCarouselStore(): CarouselWorldState {
  return useSyncExternalStore(
    carouselStore.subscribe,
    carouselStore.getSnapshot,
    carouselStore.getSnapshot,
  );
}
