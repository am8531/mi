import {
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type ChangeEvent,
  type FormEvent,
} from 'react';
import {
  ArrowUp,
  BookOpen,
  Boxes,
  Brain,
  Camera,
  Check,
  ChevronLeft,
  ChevronRight,
  CupSoda,
  Download,
  Eye,
  EyeOff,
  Flame,
  Flower2,
  Gamepad2,
  Gift,
  Grid3X3,
  Hand,
  Heart,
  Images,
  Leaf,
  Mail,
  Menu,
  Moon,
  Move,
  Music,
  PenTool,
  PersonStanding,
  Play,
  RotateCcw,
  Settings,
  SlidersHorizontal,
  Snowflake,
  Sparkles,
  Sun,
  Tag,
  Trash2,
  Upload,
  UserX,
  Users,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import {
  CAROUSEL_ANCHORS,
  carouselStore,
  useCarouselStore,
  type CarouselSeason,
} from '../store/carouselStore';
import {
  composePolaroidCaption,
  formatSeasonTag,
  miPolaroidAlbum,
  pickPolaroidShutterReaction,
  renderFramedPolaroidDataUrl,
  usePolaroidAlbum,
  type PolaroidSnapshot,
} from '../store/miPolaroidAlbum';
import { miBondStore } from '../brain/miEpisodicDistiller';
import { useWorldStore, worldStore } from '../store/worldStore';
import { worldEditStore } from '../store/worldEditStore';
import { miTuneStore, useMiTuneConfig } from '../config/miTuneConfig';
import {
  setAvatarWalkModeEnabled,
  setFirstPersonPovEnabled,
} from './settings/AvatarCoPlayTab';
import { openAvatarActionsPanel } from '../components/AvatarActionOverlay';
import { actionRunner } from '../ai/actionRunner';
import { soundEngine, type CustomMusicSlot } from '../audio/soundEngine';
import { miFirstPersonVision } from '../brain/miFirstPersonVision';
import { miCortexRuntime } from '../brain/miCortexRuntime';
import { miEmotionState, useLiveSyncedMood } from '../brain/miEmotionState';
import {
  useLiveGazeFocus,
  type GazeFocusCategory,
} from '../character/miGazeFocusHud';
import { miAutonomousLife } from '../brain/miAutonomousLife';
import { miAgencyEngine, useAgencySnapshot } from '../brain/miAgencyEngine';
import {
  EARS_INTENTS,
  EARS_INTENT_LABELS,
  type EarsIntentId,
} from '../brain/miEarsBrain';
import {
  QUICK_TEACH_CHIP_TTL_MS,
  isQuickTeachChipVisible,
} from '../brain/observatoryMath';
import {
  pickCarouselActivityBundle,
  type CarouselDialogueActivity,
  type CarouselDialogueMood,
} from '../brain/carouselDialogueBank';

const SEASON_OPTIONS: ReadonlyArray<{
  id: CarouselSeason;
  label: string;
  sub: string;
  dot: string;
}> = [
  { id: 'winter', label: 'Winter', sub: 'soft snow · frosty pine', dot: '#9ec5e8' },
  { id: 'spring', label: 'Spring', sub: 'sakura petals · blooms', dot: '#f3a4be' },
  { id: 'summer', label: 'Summer', sub: 'warm gold · firefly dusk', dot: '#f2c14e' },
  { id: 'autumn', label: 'Autumn', sub: 'amber leaves · crisp air', dot: '#d97a3a' },
];

const CAMERA_LABELS = {
  auto: 'Auto',
  mi: 'Mi',
  focus: 'Focus',
  wide: 'Wide',
  avatar: 'Avatar',
  together: 'Together',
  first_person: '1st POV',
  free: 'Free',
  floor: 'Floor',
  easel: 'Easel',
} as const;

function speakSyncedHudReaction(
  activity: CarouselDialogueActivity,
  mood: CarouselDialogueMood,
  durationMs = 3800,
) {
  const cs = carouselStore.getSnapshot();
  const bundle = pickCarouselActivityBundle(activity, mood, {
    grudgeScore: miEmotionState.getGrudgeScore(),
    era: cs.era,
    flowerCount: cs.viewerFlowers.length,
    noteCount: cs.treeNotes.length,
    mailCount: cs.mailArchive.length,
    wearingHat: cs.yumiWearHat,
  });
  worldStore.triggerTimedReaction(bundle.expression, durationMs, bundle.emoteCue, bundle.posture);
  if (bundle.dizzyMs) carouselStore.triggerYumiDizzy(bundle.dizzyMs);
  if (bundle.cheeringMs) carouselStore.triggerYumiCheering(bundle.cheeringMs);
  if (bundle.peekingMs) carouselStore.triggerYumiPeeking(bundle.peekingMs);
  worldStore.speakReaction(
    {
      text: bundle.text,
      mood: bundle.mood,
      gesture: bundle.gesture,
      hearts: bundle.heartsAllowed && bundle.mood === 'happy',
      durationMs,
    },
    'user',
  );
}

/**
 * Pure, minimal, mobile-Android-first Project Carousel HUD upgraded with ALL Legacy features:
 * - Bottom center: transient smart chips (Hug Offer, Error Fix, Local Route / Teach Action,
 *   8s Quick-Teach Sketch) + pale creator subtitle + ONE crisp white rounded input box
 * - Top-right: discreet Cinema Mode eye button + ONE 42x42 touch button opening the Creator Drawer
 * - Right/center overlay: Tilted handwritten `!mail` viewer postcard (`ep04_mail_card.png`)
 * - Full slide-over Creator Drawer with Co-Play (Walk With Yumi, 1st POV, Joystick, Actions & Look),
 *   Camera Focus, Pocket & Toys, Floor/Easel Sketching, Yumi Auto-Sketch, Edit Layout, World Eras & Mail!
 */
export function CarouselHud() {
  const carousel = useCarouselStore();
  const tuneCfg = useMiTuneConfig();
  const agency = useAgencySnapshot();
  const userSubtitle = useWorldStore((s) => s.userSubtitle);
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  const cameraFocus = useWorldStore((s) => s.cameraFocus);
  const isThinking = useWorldStore((s) => s.isThinking);
  const isChatBusy = useWorldStore((s) => s.isChatBusy);
  const muted = useWorldStore((s) => s.settings.muted);
  const heldProp = useWorldStore((s) => s.heldProp);
  const liveMood = useLiveSyncedMood();
  const liveGaze = useLiveGazeFocus(
    activeDrawer === 'none' &&
      !drawMode &&
      !carousel.creatorDrawerOpen &&
      !carousel.polaroidAlbumOpen,
  );
  const polaroids = usePolaroidAlbum();
  const portableLanternCarried = useWorldStore((s) => s.portableLanternCarried);
  const carouselActive = useWorldStore((s) => s.carouselSpinning || s.carouselWinding);
  const statusError = useWorldStore((s) => s.statusError);
  const localFeedback = useWorldStore((s) => s.lastLocalRouteFeedback);
  const doodlePrompt = useWorldStore((s) => s.doodleTeachPrompt);
  const floorDataUrl = useWorldStore((s) => s.floorDataUrl);
  const easelDataUrl = useWorldStore((s) => s.easelDataUrl);
  const lastActiveCanvas = useWorldStore((s) => s.lastActiveCanvas);

  const [inputText, setInputText] = useState('');
  const [mailDraft, setMailDraft] = useState('');
  const [mailAuthor, setMailAuthor] = useState('@viewer');
  const [pineNoteDraft, setPineNoteDraft] = useState('');
  const [teachMenuOpen, setTeachMenuOpen] = useState(false);
  const [teachIntent, setTeachIntent] = useState<EarsIntentId>('landmark_lamp');
  const [quickTeachOpen, setQuickTeachOpen] = useState(false);
  const [quickTeachDraft, setQuickTeachDraft] = useState('');
  const [drawingFinishedAt, setDrawingFinishedAt] = useState<number | null>(null);
  const [quickTeachDismissedAt, setQuickTeachDismissedAt] = useState<number | null>(null);
  const [nowTick, setNowTick] = useState<number>(() => Date.now());
  const [musicBusySlot, setMusicBusySlot] = useState<CustomMusicSlot | null>(null);
  const [musicNotice, setMusicNotice] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const [polaroidFlash, setPolaroidFlash] = useState(false);
  const [latestPolaroid, setLatestPolaroid] = useState<PolaroidSnapshot | null>(null);

  const customMusic = useSyncExternalStore(
    (onChange) => soundEngine.subscribeCustomMusic(onChange),
    () => soundEngine.getCustomMusicState(),
    () => soundEngine.getCustomMusicState(),
  );

  const prevDrawModeRef = useRef(drawMode);
  const prevPromptRef = useRef(doodlePrompt);
  const defaultAudioInputRef = useRef<HTMLInputElement | null>(null);
  const carouselAudioInputRef = useRef<HTMLInputElement | null>(null);
  const polaroidToastTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (polaroidToastTimerRef.current !== null) {
        window.clearTimeout(polaroidToastTimerRef.current);
      }
    };
  }, []);

  const isTurnActive = isThinking || isChatBusy;
  const anySystemModalOpen = activeDrawer !== 'none' || drawMode || carousel.polaroidAlbumOpen;

  const resolvedTeachCanvas: 'easel' | 'floor' =
    lastActiveCanvas === 'easel' && easelDataUrl
      ? 'easel'
      : floorDataUrl
        ? 'floor'
        : easelDataUrl
          ? 'easel'
          : doodlePrompt?.canvas ?? 'floor';

  // Detect finishing a drawing so the 8s Quick-Teach Sketch chip pops gently
  useEffect(() => {
    const wasDrawing = prevDrawModeRef.current;
    prevDrawModeRef.current = drawMode;
    if (wasDrawing && !drawMode && (floorDataUrl || easelDataUrl)) {
      const now = Date.now();
      setDrawingFinishedAt(now);
      setNowTick(now);
      setQuickTeachOpen(false);
    }
  }, [drawMode, floorDataUrl, easelDataUrl]);

  useEffect(() => {
    if (doodlePrompt && doodlePrompt !== prevPromptRef.current && !drawMode) {
      prevPromptRef.current = doodlePrompt;
      const now = Date.now();
      setDrawingFinishedAt(now);
      setNowTick(now);
      setQuickTeachOpen(false);
    } else if (!doodlePrompt) {
      prevPromptRef.current = null;
    }
  }, [doodlePrompt, drawMode]);

  useEffect(() => {
    if (drawingFinishedAt === null || quickTeachOpen) return;
    const remaining = QUICK_TEACH_CHIP_TTL_MS - (Date.now() - drawingFinishedAt);
    if (remaining <= 0) {
      setNowTick(Date.now());
      return;
    }
    const id = window.setTimeout(() => {
      setNowTick(Date.now());
    }, remaining + 40);
    return () => window.clearTimeout(id);
  }, [drawingFinishedAt, quickTeachOpen]);

  const showQuickTeachChip =
    !drawMode &&
    activeDrawer === 'none' &&
    !statusError &&
    !carousel.creatorDrawerOpen &&
    (quickTeachOpen || isQuickTeachChipVisible(drawingFinishedAt, quickTeachDismissedAt, nowTick));

  const showHugOfferPrompt =
    Boolean(agency.pendingHugOffer) &&
    !drawMode &&
    activeDrawer === 'none' &&
    !statusError &&
    !carousel.creatorDrawerOpen;

  const handleChatSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = inputText.trim();
    if (!trimmed || isTurnActive) return;
    soundEngine.unlock();
    setInputText('');

    // Project Carousel `!mail` convention: deliver tilted handwritten postcard directly
    if (/\s*!mail$/i.test(trimmed)) {
      const card = carouselStore.deliverNewMail(trimmed, '@creator');
      carouselStore.dropOrThrowCarriedObject('drop');
      worldStore.equipHeldProp('letter', 'companion');
      actionRunner.handleTurn(`You just received viewer mail from ${card.author}: "${card.text}"`);
      return;
    }

    actionRunner.handleTurn(trimmed);
  };

  const handleQuickTeachSubmit = (e: FormEvent) => {
    e.preventDefault();
    const label = quickTeachDraft.trim();
    if (!label) return;
    soundEngine.unlock();
    void miCortexRuntime.teachCurrentCanvasByLabel(label, resolvedTeachCanvas);
    setQuickTeachDraft('');
    setQuickTeachOpen(false);
    setQuickTeachDismissedAt(Date.now());
  };

  const handleMailComposerSubmit = (e: FormEvent) => {
    e.preventDefault();
    const msg = mailDraft.trim();
    if (!msg) return;
    soundEngine.unlock();
    carouselStore.deliverNewMail(msg, mailAuthor.trim() || '@viewer');
    setMailDraft('');
    carouselStore.setCreatorDrawerOpen(false);
    carouselStore.dropOrThrowCarriedObject('drop');
    worldStore.equipHeldProp('letter', 'companion');
    speakSyncedHudReaction('mailbox', 'happy', 4200);
  };

  const handlePlantFlower = () => {
    soundEngine.unlock();
    carouselStore.plantViewerFlower();
    carouselStore.setCreatorDrawerOpen(false);
    worldStore.commandWalkTo(
      CAROUSEL_ANCHORS.garden[0] + 1.45,
      CAROUSEL_ANCHORS.garden[2] - 0.15,
      false,
    );
    speakSyncedHudReaction('garden', 'happy', 3800);
  };

  const handleSelectSeason = (season: CarouselSeason) => {
    soundEngine.unlock();
    soundEngine.playPaperPop();
    carouselStore.setSeason(season);
    if (season === 'spring') {
      worldStore.triggerTimedReaction('beaming_joy', 3800, 'sparkle');
      carouselStore.triggerYumiCheering(1500);
      worldStore.speakReaction(
        {
          text: 'ooh, cherry blossom petals!! everything feels so soft and pink.',
          mood: 'happy',
          gesture: 'wave',
          hearts: true,
          durationMs: 4000,
        },
        'user',
      );
    } else if (season === 'summer') {
      worldStore.triggerTimedReaction('playful_spark', 3600, 'sparkle');
      worldStore.speakReaction(
        {
          text: 'warm golden afternoon~ wanna toss the grey ball or watch butterflies?',
          mood: 'happy',
          gesture: 'tilt',
          hearts: false,
          durationMs: 4000,
        },
        'user',
      );
    } else if (season === 'autumn') {
      worldStore.triggerTimedReaction('gentle_smile', 3600, 'music');
      worldStore.speakReaction(
        {
          text: 'crisp autumn leaves tumbling down... these amber colors suit my cloak.',
          mood: 'happy',
          gesture: 'tilt',
          hearts: false,
          durationMs: 4000,
        },
        'user',
      );
    } else {
      speakSyncedHudReaction('snow_and_edge', 'curious', 3600);
    }
  };

  const handleToggleTwilight = () => {
    soundEngine.unlock();
    soundEngine.playPaperPop();
    const next = !carousel.twilightMode;
    carouselStore.setTwilightMode(next);
    if (next) {
      worldStore.triggerTimedReaction('wide_wonder', 3800, 'sparkle');
      worldStore.speakReaction(
        {
          text: 'starry twilight... tap the sky to sketch your own stars, or watch for a shooting star.',
          mood: 'curious',
          gesture: 'tilt',
          hearts: false,
          durationMs: 4400,
        },
        'user',
      );
    } else {
      worldStore.triggerTimedReaction('gentle_smile', 3400, 'none');
      worldStore.speakReaction(
        {
          text: "daylight's back! tap the sky if you want to stir a soft breeze.",
          mood: 'happy',
          gesture: 'none',
          hearts: false,
          durationMs: 3800,
        },
        'user',
      );
    }
  };

  const handleDownloadPolaroid = (snap: PolaroidSnapshot) => {
    const link = document.createElement('a');
    link.href = snap.dataUrl;
    link.download = `mi-polaroid-${snap.season}${snap.twilight ? '-twilight' : ''}-${snap.id}.jpg`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const handleSnapPolaroid = () => {
    soundEngine.unlock();
    soundEngine.playShutterClick();
    setPolaroidFlash(true);
    window.setTimeout(() => setPolaroidFlash(false), 210);

    const cs = carouselStore.getSnapshot();
    const canvas = document.querySelector('canvas');
    const caption = composePolaroidCaption({
      season: cs.season,
      twilight: cs.twilightMode,
      mood: liveMood.dominant,
      activity: worldStore.anim.autonomousActivityLabel,
      catchRally: cs.catchRallyCount,
    });
    const seasonLabel = formatSeasonTag(cs.season, cs.twilightMode);
    const dataUrl = canvas ? renderFramedPolaroidDataUrl(canvas, { caption, seasonLabel }) : null;

    if (dataUrl) {
      const saved = miPolaroidAlbum.addSnapshot({
        dataUrl,
        caption,
        season: cs.season,
        twilight: cs.twilightMode,
        mood: liveMood.dominant,
      });
      setLatestPolaroid(saved);
      if (polaroidToastTimerRef.current !== null) {
        window.clearTimeout(polaroidToastTimerRef.current);
      }
      polaroidToastTimerRef.current = window.setTimeout(() => {
        setLatestPolaroid(null);
      }, 6800);
      worldStore.addMemory(`took a sketchbook polaroid in ${seasonLabel}`, 'fact');
      worldStore.recordPhysicalEvent(`[user snapped a sketchbook Polaroid photo in ${seasonLabel}]`);
      miBondStore.recordDrawingShared();
    }

    const react = pickPolaroidShutterReaction();
    worldStore.anim.lookTarget = [0, 1.38, 3.8];
    worldStore.triggerTimedReaction(
      react.expression,
      3600,
      react.mood === 'surprised' ? 'exclaim' : 'sparkle',
    );
    if (react.cheerMs > 0) {
      carouselStore.triggerYumiCheering(react.cheerMs);
    }
    worldStore.speakReaction(
      {
        text: react.line,
        mood: react.mood === 'surprised' ? 'curious' : 'happy',
        gesture: react.mood === 'surprised' ? 'tilt' : 'wave',
        hearts: react.mood === 'happy',
        durationMs: 3800,
      },
      'user',
    );
  };

  const handleUploadCustomTrack = async (
    slot: CustomMusicSlot,
    e: ChangeEvent<HTMLInputElement>,
  ) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;

    setMusicBusySlot(slot);
    setMusicNotice(null);
    const res = await soundEngine.setCustomMusicFile(slot, file);
    setMusicBusySlot(null);

    if (!res.ok) {
      setMusicNotice({ kind: 'err', text: res.error || 'Could not load audio file.' });
      return;
    }
    setMusicNotice({
      kind: 'ok',
      text:
        slot === 'default_bgm'
          ? `Default music set to "${res.name}"`
          : `Carousel music set to "${res.name}" — tap Spin & Test!`,
    });
  };

  const handleResetCustomTrack = async (slot: CustomMusicSlot) => {
    setMusicBusySlot(slot);
    setMusicNotice(null);
    await soundEngine.clearCustomMusic(slot);
    setMusicBusySlot(null);
    setMusicNotice({
      kind: 'ok',
      text:
        slot === 'default_bgm'
          ? 'Default music reset.'
          : 'Carousel music reset.',
    });
  };

  const activeMail = carousel.activeMailCard;
  const activeMailIndex = activeMail
    ? carousel.mailArchive.findIndex((m) => m.id === activeMail.id)
    : -1;

  const stepMail = (delta: number) => {
    const list = carousel.mailArchive;
    if (list.length === 0) return;
    const baseIdx = activeMailIndex >= 0 ? activeMailIndex : list.length - 1;
    const nextIdx = (baseIdx + delta + list.length) % list.length;
    soundEngine.playPaperPop();
    carouselStore.openMailCard(list[nextIdx]);
  };

  const isDarkSky = carousel.twilightMode || carousel.era === 'twilight';
  const avatarEnabled = tuneCfg.avatar.avatarEnabled;
  const hasMobileActionBar =
    avatarEnabled || tuneCfg.avatar.showInteractionBarWhenAvatarOff;
  const firstPersonEnabled = cameraFocus === 'first_person';
  const showJoystick = tuneCfg.camera.showCameraJoystick;
  const gazeAccentColor: Record<GazeFocusCategory, string> = {
    user: '#c0546e',
    prop: '#3c4080',
    creature: '#2e7d55',
    drawing: '#b8761c',
    world: '#5d6175',
    rest: '#6c6f82',
  };
  const activeGazeColor = gazeAccentColor[liveGaze.category];

  return (
    <>
      {/* 0. Crisp Polaroid Shutter Flash Overlay */}
      {polaroidFlash && (
        <div
          aria-hidden="true"
          className="fixed inset-0 z-[70] pointer-events-none bg-white/85 transition-opacity duration-200"
        />
      )}

      {/* 1. Optional Top-Right `MI · Active` Mood Status Card */}
      {carousel.showEp1StatusCard && !anySystemModalOpen && !carousel.creatorDrawerOpen && (
        <div
          className="fixed z-20 flex flex-col items-end gap-1.5 pointer-events-none"
          style={{
            top: 'max(0.75rem, env(safe-area-inset-top))',
            right: 'max(0.75rem, env(safe-area-inset-right))',
          }}
        >
          <div className="mt-[48px] sm:mt-0 sm:pr-[148px]">
            <button
              type="button"
              data-testid="carousel-ep1-status"
              title="Open Brain Observatory to inspect all 30 emotions & 12 gates"
              onClick={() => {
                soundEngine.unlock();
                soundEngine.playPaperPop();
                miFirstPersonVision.setInspectorOpen(true);
              }}
              className="pointer-events-auto text-left select-none rounded-xl bg-white/94 hover:bg-white border-[1.5px] border-[#1E1D20] px-3 py-1.5 sm:px-3.5 sm:py-2 shadow-[0_3px_12px_rgba(30,29,32,0.08)] min-w-[144px] max-w-[184px] sm:max-w-[196px] cursor-pointer transition-colors"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 min-w-0">
                  <span className="text-[11.5px] sm:text-[12px] font-semibold tracking-[0.08em] text-[#1E1D20]">
                    MI
                  </span>
                  <span
                    className="w-2 h-2 rounded-full shrink-0 border border-[#1E1D20]/20 transition-colors duration-300"
                    style={{ backgroundColor: liveMood.color }}
                  />
                  <span className="text-[10px] sm:text-[10.5px] font-sketch-mono text-[#525059]">
                    Active
                  </span>
                </div>
                {liveMood.layer !== 'calm' && (
                  <span className="text-[8px] sm:text-[8.5px] font-sketch-mono uppercase tracking-[0.06em] px-1 py-px rounded border border-[#1E1D20]/20 text-[#525059]">
                    {liveMood.layer}
                  </span>
                )}
              </div>
              <p
                data-testid="carousel-ep1-mood-label"
                className="mt-0.5 text-[10.5px] sm:text-[11px] font-sketch-mono font-medium text-[#1E1D20] lowercase truncate"
              >
                {liveMood.compoundLabel}
              </p>
              <div className="mt-1 flex items-center gap-1.5">
                <div className="flex-1 h-[3px] rounded-full bg-[#1E1D20]/12 overflow-hidden">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{
                      width: `${Math.max(10, Math.round(liveMood.intensity * 100))}%`,
                      backgroundColor: liveMood.color,
                    }}
                  />
                </div>
                <span className="text-[8.5px] sm:text-[9px] font-sketch-mono text-[#6b6872] tabular-nums shrink-0 lowercase">
                  {liveMood.dominant.replace('_drowsy', '').replace('bashful_', '').replace('joyful_', '').replace('awe_struck', 'awe')} · {Math.round(liveMood.intensity * 100)}%
                </span>
              </div>
            </button>
          </div>
        </div>
      )}

      {/* 1b. Live Top-Left Gaze / Focus HUD Pill (strictly clears top-right buttons on all phones) */}
      {!anySystemModalOpen && !carousel.creatorDrawerOpen && (
        <button
          type="button"
          data-testid="gaze-focus-hud"
          aria-label={`Mi is ${liveGaze.verb} ${liveGaze.label}. Tap to open Mind's Eye POV.`}
          title="Tap to open Mind's Eye (first-person POV)"
          onClick={() => {
            soundEngine.unlock();
            soundEngine.playPaperPop();
            miFirstPersonVision.setActiveTab('vision');
            miFirstPersonVision.setInspectorOpen(true);
          }}
          style={{
            top: 'max(0.75rem, env(safe-area-inset-top))',
            left: 'max(0.75rem, env(safe-area-inset-left))',
          }}
          className={`fixed z-20 pointer-events-auto flex items-center gap-2 rounded-xl border-[1.5px] px-2.5 py-1.5 sm:px-3 max-w-[calc(100vw-164px)] sm:max-w-[232px] select-none cursor-pointer transition-colors ${
            isDarkSky
              ? 'bg-[#212438]/92 hover:bg-[#2a2e47] border-[#f6f5f0]/35 text-[#f6f5f0]'
              : 'bg-white/94 hover:bg-white border-[#1E1D20] text-[#1E1D20]'
          } shadow-[0_3px_10px_rgba(30,29,32,0.08)]`}
        >
          <span className="relative flex items-center justify-center shrink-0">
            <Eye
              className="w-3.5 h-3.5 shrink-0"
              style={{ color: isDarkSky ? '#93c5fd' : activeGazeColor }}
            />
            {liveGaze.locked && (
              <span
                className="absolute -top-0.5 -right-0.5 w-1.5 h-1.5 rounded-full"
                style={{ backgroundColor: isDarkSky ? '#38bdf8' : activeGazeColor }}
              />
            )}
          </span>
          <div className="min-w-0 flex flex-col text-left leading-tight">
            <span
              className={`text-[8px] sm:text-[8.5px] font-sketch-mono uppercase tracking-[0.08em] ${
                isDarkSky ? 'text-[#b7bdd6]' : 'text-[#64616c]'
              }`}
            >
              {liveGaze.verb}
            </span>
            <span
              data-testid="gaze-focus-hud-label"
              className="text-[10.5px] sm:text-[11px] font-sketch-mono font-semibold lowercase truncate"
            >
              {liveGaze.label}
            </span>
          </div>
        </button>
      )}

      {/* 2. Discreet Top-Right Corner Controls: Polaroid Shutter + Cinema Mode + Creator Drawer */}
      {!anySystemModalOpen && (
        <div
          className="fixed z-30 flex items-center gap-1.5"
          style={{
            top: 'max(0.75rem, env(safe-area-inset-top))',
            right: 'max(0.75rem, env(safe-area-inset-right))',
          }}
        >
          {!carousel.creatorDrawerOpen && (
            <>
              <button
                type="button"
                data-testid="polaroid-shutter-btn"
                aria-label="Snap sketchbook Polaroid photo"
                title="Snap Sketchbook Polaroid"
                onClick={handleSnapPolaroid}
                className={`w-[42px] h-[42px] rounded-xl flex items-center justify-center border-[1.5px] transition-all cursor-pointer ${
                  isDarkSky
                    ? 'bg-[#272a3e]/80 text-[#f6f5f0] border-[#f6f5f0]/35 hover:bg-[#323650]'
                    : 'bg-white/75 text-[#1E1D20] border-[#1E1D20]/30 hover:bg-white/95 hover:border-[#1E1D20]'
                } shadow-[0_2px_10px_rgba(30,29,32,0.08)]`}
              >
                <Camera className="w-[17px] h-[17px]" />
              </button>
              <button
                type="button"
                data-testid="carousel-zen-btn"
                aria-label="Enter Cinema / Zen mode"
                title="Cinema / Photo Mode (H)"
                onClick={() => {
                  soundEngine.unlock();
                  soundEngine.playPaperPop();
                  worldStore.setZenMode(true);
                }}
                className={`w-[42px] h-[42px] rounded-xl flex items-center justify-center border-[1.5px] transition-all cursor-pointer ${
                  isDarkSky
                    ? 'bg-[#272a3e]/80 text-[#f6f5f0] border-[#f6f5f0]/35 hover:bg-[#323650]'
                    : 'bg-white/75 text-[#1E1D20] border-[#1E1D20]/30 hover:bg-white/95 hover:border-[#1E1D20]'
                } shadow-[0_2px_10px_rgba(30,29,32,0.08)]`}
              >
                <EyeOff className="w-[17px] h-[17px]" />
              </button>
            </>
          )}
          <button
            type="button"
            data-testid="carousel-creator-btn"
            aria-label={carousel.creatorDrawerOpen ? 'Close creator tools' : 'Open creator tools'}
            onClick={() => {
              soundEngine.unlock();
              soundEngine.playPaperPop();
              carouselStore.setCreatorDrawerOpen(!carousel.creatorDrawerOpen);
            }}
            className={`w-[42px] h-[42px] rounded-xl flex items-center justify-center border-[1.5px] transition-all cursor-pointer ${
              isDarkSky
                ? 'bg-[#272a3e]/80 text-[#f6f5f0] border-[#f6f5f0]/35 hover:bg-[#323650]'
                : 'bg-white/75 text-[#1E1D20] border-[#1E1D20]/30 hover:bg-white/95 hover:border-[#1E1D20]'
            } shadow-[0_2px_10px_rgba(30,29,32,0.08)]`}
          >
            {carousel.creatorDrawerOpen ? (
              <X className="w-[18px] h-[18px]" />
            ) : (
              <Menu className="w-[18px] h-[18px]" />
            )}
          </button>
        </div>
      )}

      {/* 3. Tilted Handwritten `!mail` Viewer Postcard (`ep04_mail_card.png`) */}
      {activeMail && !anySystemModalOpen && (
        <div
          className="fixed inset-0 z-30 pointer-events-auto"
          onClick={() => {
            carouselStore.openMailCard(null);
            worldStore.clearHeldPropSilently('letter');
          }}
        >
          <article
            role="dialog"
            aria-label={`Mail from ${activeMail.author}`}
            data-testid="carousel-mail-card"
            onClick={(e) => e.stopPropagation()}
            className="fixed left-1/2 top-[44%] -translate-x-1/2 -translate-y-1/2 sm:left-auto sm:translate-x-0 sm:right-6 sm:top-1/2 w-[min(332px,calc(100vw-32px))] rounded-[10px] bg-[#FAF8F2] border-[1.5px] border-[#1E1D20] px-5 pt-4 pb-4 shadow-[0_14px_36px_rgba(30,29,32,0.18)] -rotate-[1.6deg] animate-bubble-pop"
          >
            <div className="flex items-center justify-between gap-2 pb-2 border-b border-[#1E1D20]/15">
              <div className="flex items-center gap-1.5 text-[11px] font-sketch-mono uppercase tracking-[0.08em] text-[#5e5c64]">
                <Mail className="w-3.5 h-3.5 text-[#1E1D20]" />
                <span>!mail</span>
                {carousel.mailArchive.length > 1 && activeMailIndex >= 0 && (
                  <span className="text-[#8a8890]">
                    {activeMailIndex + 1}/{carousel.mailArchive.length}
                  </span>
                )}
              </div>
              <div className="flex items-center gap-1">
                {carousel.mailArchive.length > 1 && (
                  <>
                    <button
                      type="button"
                      aria-label="Previous letter"
                      onClick={() => stepMail(-1)}
                      className="w-8 h-8 rounded-lg flex items-center justify-center text-[#1E1D20] hover:bg-[#1E1D20]/10 cursor-pointer"
                    >
                      <ChevronLeft className="w-4 h-4" />
                    </button>
                    <button
                      type="button"
                      aria-label="Next letter"
                      onClick={() => stepMail(1)}
                      className="w-8 h-8 rounded-lg flex items-center justify-center text-[#1E1D20] hover:bg-[#1E1D20]/10 cursor-pointer"
                    >
                      <ChevronRight className="w-4 h-4" />
                    </button>
                  </>
                )}
                <button
                  type="button"
                  data-testid="close-mail-card"
                  aria-label="Close letter"
                  onClick={() => {
                    carouselStore.openMailCard(null);
                    worldStore.clearHeldPropSilently('letter');
                  }}
                  className="w-8 h-8 rounded-lg flex items-center justify-center text-[#1E1D20] hover:bg-[#1E1D20]/10 cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>

            <p className="mt-3 font-mail-hand text-[23px] sm:text-[25px] leading-[1.32] text-[#1E1D20] whitespace-pre-wrap break-words">
              {activeMail.text}
            </p>

            <div className="mt-4 flex items-center justify-between gap-2">
              <span className="text-[10px] font-sketch-mono text-[#8a8890]">sketchbook mail</span>
              <span className="font-mail-hand text-[20px] text-[#3a3842] italic">
                — {activeMail.author}
              </span>
            </div>
          </article>
        </div>
      )}

      {/* 3b. Interactive Winter Pine Tree Keepsake Notes Card */}
      {carousel.pineNotesOpen && !anySystemModalOpen && (
        <div
          className="fixed inset-0 z-30 pointer-events-auto"
          onClick={() => carouselStore.setPineNotesOpen(false)}
        >
          <article
            role="dialog"
            aria-label="Winter pine tree keepsake notes"
            data-testid="pine-notes-card"
            onClick={(e) => e.stopPropagation()}
            className="fixed left-1/2 top-[44%] -translate-x-1/2 -translate-y-1/2 sm:left-auto sm:translate-x-0 sm:right-6 sm:top-1/2 w-[min(340px,calc(100vw-32px))] rounded-[10px] bg-[#FAF8F2] border-[1.5px] border-[#1E1D20] px-5 pt-4 pb-4 shadow-[0_14px_36px_rgba(30,29,32,0.18)] rotate-[1.1deg] animate-bubble-pop"
          >
            <div className="flex items-center justify-between gap-2 pb-2 border-b border-[#1E1D20]/15">
              <div className="flex items-center gap-1.5 text-[11px] font-sketch-mono uppercase tracking-[0.08em] text-[#5e5c64]">
                <span>{carousel.season} pine notes</span>
                <span className="text-[#8a8890]">{carousel.treeNotes.length}/6</span>
              </div>
              <button
                type="button"
                data-testid="close-pine-notes-card"
                aria-label="Close pine notes"
                onClick={() => carouselStore.setPineNotesOpen(false)}
                className="w-8 h-8 rounded-lg flex items-center justify-center text-[#1E1D20] hover:bg-[#1E1D20]/10 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <ul className="mt-3 space-y-1.5 max-h-[210px] overflow-y-auto pr-0.5">
              {carousel.treeNotes.map((note, idx) => (
                <li
                  key={`${note}_${idx}`}
                  className="rounded-md bg-white/85 border border-[#1E1D20]/18 px-3 py-1.5 font-mail-hand text-[19px] leading-snug text-[#1E1D20] flex items-center gap-2"
                >
                  <span className="text-[11px] font-sketch-mono text-[#8a8890] shrink-0">
                    #{idx + 1}
                  </span>
                  <span className="break-words">{note}</span>
                </li>
              ))}
            </ul>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                const pinned = carouselStore.pinTreeNote(pineNoteDraft);
                if (!pinned) return;
                setPineNoteDraft('');
                soundEngine.unlock();
                soundEngine.playPaperPop();
                worldStore.addMemory(`pinned note on the winter pine: "${pinned}"`, 'fact');
                worldStore.recordPhysicalEvent(`[user pinned a handwritten note on the winter pine: "${pinned}"]`);
                worldStore.commandWalkTo(
                  CAROUSEL_ANCHORS.pineTree[0] - 1.15,
                  CAROUSEL_ANCHORS.pineTree[2] + 0.9,
                  false,
                );
                worldStore.anim.lookTarget = [
                  CAROUSEL_ANCHORS.pineTree[0],
                  1.55,
                  CAROUSEL_ANCHORS.pineTree[2],
                ];
                worldStore.speakReaction({
                  text: `"${pinned}"... pinned it right on the pine branch. i'll read it whenever snow falls.`,
                  mood: 'happy',
                  gesture: 'tilt',
                  hearts: true,
                  durationMs: 4600,
                });
              }}
              className="mt-3 pt-2.5 border-t border-[#1E1D20]/15 flex items-center gap-1.5"
            >
              <input
                type="text"
                data-testid="pine-note-input"
                maxLength={40}
                value={pineNoteDraft}
                onChange={(e) => setPineNoteDraft(e.target.value)}
                placeholder="pin a short note to the tree..."
                className="flex-1 rounded-lg bg-white border border-[#1E1D20]/30 px-2.5 py-1.5 font-sketch-mono text-[11.5px] text-[#1E1D20] placeholder:text-[#8a8890] focus:outline-none focus:border-[#1E1D20]"
              />
              <button
                type="submit"
                data-testid="pine-note-submit"
                disabled={!pineNoteDraft.trim()}
                className="px-3 py-1.5 rounded-lg bg-[#1E1D20] text-[#FAF8F2] font-sketch-mono text-[11px] font-medium hover:bg-[#323038] disabled:opacity-40 transition-colors cursor-pointer"
              >
                Pin
              </button>
            </form>
          </article>
        </div>
      )}

      {/* 4. Bottom-Center Pure Project Carousel Smart Chips + Subtitle + White Input Box */}
      {!anySystemModalOpen && !carousel.creatorDrawerOpen && (
        <div
          className="fixed bottom-0 left-1/2 -translate-x-1/2 z-20 w-[min(436px,calc(100vw-24px))] flex flex-col items-center gap-2 pointer-events-none"
          style={{
            paddingBottom: 'max(0.85rem, env(safe-area-inset-bottom))',
          }}
        >
          {/* Lift ALL transient chips (Teach Mi, Hug Offer, Errors, Local Route, Subtitle)
              cleanly above the mobile AvatarActionOverlay strip when visible */}
          <div
            className={`w-full flex flex-col items-center gap-2 ${
              hasMobileActionBar ? 'mb-[54px] sm:mb-0' : ''
            }`}
          >
          {/* Transient 8s Autonomous Hug Offer Prompt */}
          {showHugOfferPrompt && agency.pendingHugOffer && (
            <div
              role="dialog"
              aria-label="Mi is asking for a hug"
              data-testid="mi-hug-offer-prompt"
              className="pointer-events-auto self-center max-w-full px-3 sm:px-3.5 py-2 rounded-2xl bg-[#fffdf8]/96 backdrop-blur-md border-[1.5px] border-[#1E1D20]/80 shadow-[0_10px_26px_rgba(30,29,32,0.16)] flex flex-wrap items-center justify-center gap-x-2.5 gap-y-1.5 animate-whisper-fade"
            >
              <div className="flex items-center gap-1.5 min-w-0 max-w-full">
                <Heart className="w-3.5 h-3.5 text-[#b84c65] fill-[#b84c65]/25 shrink-0" />
                <span className="font-sketch-mono text-[11px] text-[#1E1D20] truncate max-w-[230px]">
                  {agency.pendingHugOffer.speechLine}
                </span>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  data-testid="mi-hug-offer-accept"
                  onClick={() => {
                    soundEngine.unlock();
                    miAgencyEngine.acceptHugOffer();
                  }}
                  className="px-2.5 py-1 rounded-full bg-[#b84c65] hover:bg-[#9f3d55] text-[#fffdf8] border border-[#8c3248] font-sketch-mono text-[10.5px] font-semibold whitespace-nowrap transition-colors cursor-pointer"
                >
                  Hug Back
                </button>
                <button
                  type="button"
                  data-testid="mi-hug-offer-decline"
                  onClick={() => {
                    soundEngine.unlock();
                    miAgencyEngine.declineHugOffer('not_now');
                  }}
                  className="px-2.5 py-1 rounded-full bg-[#f4f0e6] hover:bg-[#eae3d3] text-[#1E1D20] border border-[#1E1D20]/30 font-sketch-mono text-[10.5px] font-medium whitespace-nowrap transition-colors cursor-pointer"
                >
                  Not Now
                </button>
              </div>
            </div>
          )}

          {/* Transient Connection / Model Error Banner */}
          {statusError && (
            <div
              role="alert"
              data-testid="connection-error-banner"
              className="pointer-events-auto w-full px-3.5 py-2.5 rounded-2xl bg-[#FAF8F2]/96 border-[1.5px] border-[#1E1D20]/75 text-[#1E1D20] shadow-[0_6px_20px_rgba(30,29,32,0.14)] flex items-start gap-2 animate-whisper-fade"
            >
              <p className="flex-1 min-w-0 font-sketch-mono text-[11px] leading-snug text-[#5a2f52] break-words">
                {statusError}
              </p>
              <button
                type="button"
                onClick={() => worldStore.setActiveDrawer('settings')}
                className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#1E1D20]/10 text-[10px] font-sketch-mono text-[#1E1D20] hover:bg-[#1E1D20]/18 cursor-pointer"
              >
                <SlidersHorizontal className="w-3 h-3" />
                <span>Fix</span>
              </button>
              <button
                type="button"
                aria-label="Dismiss error"
                onClick={() => worldStore.setStatusError(null)}
                className="shrink-0 p-1 rounded-full hover:bg-[#1E1D20]/10 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {/* Transient Local Route Feedback + Inline Teach Action Chip */}
          {localFeedback && !statusError && !carousel.creatorDrawerOpen && (
            <div
              data-testid="local-route-feedback-chip"
              className="pointer-events-auto self-center max-w-[min(360px,100%)] px-2.5 py-1.5 rounded-2xl bg-white/94 border border-[#1E1D20]/35 shadow-[0_4px_14px_rgba(30,29,32,0.1)] flex flex-col gap-1"
            >
              <div className="flex flex-wrap items-center justify-between gap-1.5 font-sketch-mono text-[10px] text-[#43414c]">
                <span className="truncate">
                  <strong className="text-[#1E1D20]">
                    local {localFeedback.backend === 'onnx' ? 'onnx' : 'brain'} · {localFeedback.latencyMs}ms
                  </strong>{' '}
                  ({localFeedback.intentLabel})
                </span>
                <div className="flex items-center gap-1 shrink-0">
                  <button
                    type="button"
                    data-testid="ask-gemini-instead-btn"
                    onClick={() => {
                      setTeachMenuOpen(false);
                      void actionRunner.escalateLastToGemini(localFeedback.userText);
                    }}
                    className="px-2 py-0.5 rounded-full bg-[#1E1D20]/8 hover:bg-[#1E1D20]/15 text-[#1E1D20] cursor-pointer"
                  >
                    ask Gemini instead
                  </button>
                  <button
                    type="button"
                    data-testid="teach-action-toggle-btn"
                    onClick={() => {
                      setTeachIntent(localFeedback.intent as EarsIntentId);
                      setTeachMenuOpen((v) => !v);
                    }}
                    className="px-2 py-0.5 rounded-full bg-[#1E1D20]/8 hover:bg-[#1E1D20]/15 text-[#1E1D20] cursor-pointer"
                  >
                    teach action
                  </button>
                  <button
                    type="button"
                    aria-label="Dismiss local route note"
                    onClick={() => {
                      setTeachMenuOpen(false);
                      worldStore.setLastLocalRouteFeedback(null);
                    }}
                    className="p-0.5 rounded-full hover:bg-[#1E1D20]/10 text-[#6c6a74] cursor-pointer"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              </div>
              {teachMenuOpen && (
                <div className="flex items-center gap-1.5 pt-1 border-t border-[#1E1D20]/12">
                  <select
                    aria-label="Choose action to teach Mi"
                    value={teachIntent}
                    onChange={(e) => setTeachIntent(e.target.value as EarsIntentId)}
                    className="flex-1 min-w-0 px-2 py-1 rounded-lg bg-[#FAF8F2] border border-[#1E1D20]/25 font-sketch-mono text-[10px] text-[#1E1D20]"
                  >
                    {EARS_INTENTS.map((id) => (
                      <option key={id} value={id}>
                        {EARS_INTENT_LABELS[id]}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    data-testid="save-taught-action-btn"
                    onClick={() => {
                      setTeachMenuOpen(false);
                      void actionRunner.teachLastPhraseAndExecute(
                        localFeedback.userText,
                        teachIntent,
                      );
                    }}
                    className="px-2.5 py-1 rounded-full bg-[#1E1D20] text-[#FAF8F2] font-sketch-mono text-[10px] cursor-pointer shrink-0"
                  >
                    Learn
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Transient 8-Second Quick-Teach Sketch Chip (ONLY right after finishing a drawing) */}
          {showQuickTeachChip && (
            <div
              data-testid="quick-teach-chip"
              className="pointer-events-auto self-center max-w-full px-3 py-1.5 rounded-2xl sm:rounded-full bg-white/95 border border-[#1E1D20]/45 shadow-[0_4px_14px_rgba(30,29,32,0.12)] flex flex-wrap sm:flex-nowrap items-center justify-center gap-x-2 gap-y-1 animate-whisper-fade"
            >
              {!quickTeachOpen ? (
                <>
                  <Tag className="w-3.5 h-3.5 text-[#1E1D20] shrink-0" />
                  <span className="text-[11px] font-medium text-[#1E1D20] truncate">
                    {doodlePrompt?.guess
                      ? `Mi guesses "${doodlePrompt.guess}"`
                      : 'Name this sketch for Mi?'}
                  </span>
                  {doodlePrompt?.guess && (
                    <button
                      type="button"
                      onClick={() => {
                        soundEngine.unlock();
                        miCortexRuntime.confirmCurrentDoodleGuess();
                        setQuickTeachDismissedAt(Date.now());
                      }}
                      className="px-2 py-0.5 rounded-full bg-emerald-700/12 text-emerald-800 text-[10.5px] font-medium inline-flex items-center gap-0.5 whitespace-nowrap cursor-pointer"
                    >
                      <Check className="w-3 h-3" />
                      <span>Yes</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setQuickTeachOpen(true)}
                    className="px-2.5 py-0.5 rounded-full bg-[#1E1D20] text-[#FAF8F2] text-[10.5px] font-medium whitespace-nowrap cursor-pointer"
                  >
                    Teach Mi
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      miFirstPersonVision.setActiveTab('vision');
                      miFirstPersonVision.setInspectorOpen(true);
                      setQuickTeachDismissedAt(Date.now());
                    }}
                    className="text-[10.5px] text-[#1E1D20]/75 hover:text-[#1E1D20] underline underline-offset-2 whitespace-nowrap cursor-pointer"
                  >
                    Vision
                  </button>
                  <button
                    type="button"
                    aria-label="Dismiss quick teach prompt"
                    onClick={() => setQuickTeachDismissedAt(Date.now())}
                    className="p-0.5 rounded-full text-[#1E1D20]/60 hover:bg-[#1E1D20]/10 cursor-pointer"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </>
              ) : (
                <form onSubmit={handleQuickTeachSubmit} className="flex items-center gap-1.5 w-full">
                  <input
                    type="text"
                    autoFocus
                    value={quickTeachDraft}
                    onChange={(e) => setQuickTeachDraft(e.target.value)}
                    placeholder="What did you draw?"
                    maxLength={28}
                    className="w-40 sm:w-48 bg-transparent text-xs text-[#1E1D20] placeholder:text-[#1E1D20]/45 focus:outline-none"
                  />
                  <button
                    type="submit"
                    disabled={!quickTeachDraft.trim()}
                    className="px-2.5 py-0.5 rounded-full bg-[#1E1D20] text-[#FAF8F2] text-[10.5px] font-medium disabled:opacity-40 cursor-pointer"
                  >
                    Save
                  </button>
                  <button
                    type="button"
                    aria-label="Close quick teach input"
                    onClick={() => {
                      setQuickTeachOpen(false);
                      setQuickTeachDismissedAt(Date.now());
                    }}
                    className="p-0.5 rounded-full text-[#1E1D20]/60 hover:bg-[#1E1D20]/10 cursor-pointer"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </form>
              )}
            </div>
          )}

          {/* Pale translucent creator subtitle line */}
          {userSubtitle && (
            <div
              data-testid="carousel-user-subtitle"
              className={`max-w-full px-3.5 py-1 rounded-full text-[13px] font-medium text-center truncate animate-whisper-fade ${
                isDarkSky
                  ? 'bg-[#181b2c]/70 text-[#f6f5f0]/90'
                  : 'bg-white/62 text-[#1E1D20]/78'
              }`}
            >
              {userSubtitle}
            </div>
          )}
          </div>

          {/* ONE crisp minimalist white rounded-rectangle input box with Android touch send button */}
          <form
            onSubmit={handleChatSubmit}
            className="w-full pointer-events-auto flex items-center gap-1.5 rounded-[12px] bg-white/96 border-[1.5px] border-[#1E1D20] pl-3.5 pr-1.5 py-1 shadow-[0_3px_14px_rgba(30,29,32,0.1)]"
          >
            <input
              type="text"
              data-testid="chat-input"
              aria-label="Talk to Mi"
              value={inputText}
              onFocus={() => {
                worldStore.anim.chatFocused = true;
                worldStore.anim.userTypingAt = performance.now();
                miAutonomousLife.yieldToUser('chat_typing');
              }}
              onBlur={() => {
                worldStore.anim.chatFocused = false;
              }}
              onChange={(e) => {
                const nextVal = e.target.value;
                worldStore.anim.userTypingAt = performance.now();
                if (nextVal.length > inputText.length) {
                  soundEngine.unlock();
                  soundEngine.playKeyClick();
                  miAutonomousLife.yieldToUser('chat_typing');
                }
                setInputText(nextVal);
              }}
              disabled={isTurnActive}
              placeholder={isTurnActive ? 'mi is speaking...' : 'say something...'}
              maxLength={280}
              enterKeyHint="send"
              className="flex-1 min-w-0 min-h-[38px] bg-transparent text-[15px] text-[#1E1D20] placeholder:text-[#8c8a92] focus:outline-none disabled:opacity-55"
            />
            <button
              type="submit"
              data-testid="chat-send-btn"
              aria-label="Send message"
              disabled={isTurnActive || inputText.trim().length === 0}
              className="w-[38px] h-[38px] shrink-0 rounded-[9px] flex items-center justify-center bg-[#1E1D20] text-white disabled:bg-[#1E1D20]/15 disabled:text-[#1E1D20]/40 transition-colors cursor-pointer disabled:cursor-default"
            >
              <ArrowUp className="w-4 h-4" />
            </button>
          </form>

          {/* Compact Mobile-First Phone Quick-Touch Dock (crisp Project Carousel paper style) */}
          <nav
            aria-label="Quick world controls"
            data-testid="carousel-phone-dock"
            className="w-full pointer-events-auto flex items-center justify-between gap-1 sm:gap-1.5"
          >
            <button
              type="button"
              aria-label="Toggle Draw Mode"
              onClick={() => {
                soundEngine.unlock();
                worldStore.setDrawMode(true);
              }}
              className="flex-1 min-w-0 min-h-[36px] sm:min-h-[38px] px-1.5 sm:px-2 rounded-full bg-white/92 hover:bg-white border-[1.25px] border-[#1E1D20]/35 hover:border-[#1E1D20] text-[#1E1D20] flex items-center justify-center gap-1 text-[10.5px] sm:text-[11px] font-medium whitespace-nowrap shadow-[0_2px_8px_rgba(30,29,32,0.08)] cursor-pointer"
            >
              <PenTool className="w-3.5 h-3.5 shrink-0" />
              <span>Draw</span>
            </button>

            <button
              type="button"
              aria-label="Open Pocket and Toys"
              onClick={() => {
                soundEngine.unlock();
                worldStore.setActiveDrawer('gift');
              }}
              className="flex-1 min-w-0 min-h-[36px] sm:min-h-[38px] px-1.5 sm:px-2 rounded-full bg-white/92 hover:bg-white border-[1.25px] border-[#1E1D20]/35 hover:border-[#1E1D20] text-[#1E1D20] flex items-center justify-center gap-1 text-[10.5px] sm:text-[11px] font-medium whitespace-nowrap shadow-[0_2px_8px_rgba(30,29,32,0.08)] cursor-pointer"
            >
              <Gift className="w-3.5 h-3.5 shrink-0" />
              <span>Pocket</span>
            </button>

            <button
              type="button"
              aria-label="Open Notebook"
              onClick={() => {
                soundEngine.unlock();
                worldStore.setActiveDrawer('notebook');
              }}
              className="flex-1 min-w-0 min-h-[36px] sm:min-h-[38px] px-1.5 sm:px-2 rounded-full bg-white/92 hover:bg-white border-[1.25px] border-[#1E1D20]/35 hover:border-[#1E1D20] text-[#1E1D20] flex items-center justify-center gap-1 text-[10.5px] sm:text-[11px] font-medium whitespace-nowrap shadow-[0_2px_8px_rgba(30,29,32,0.08)] cursor-pointer"
            >
              <BookOpen className="w-3.5 h-3.5 shrink-0" />
              <span>Notes</span>
            </button>

            <button
              type="button"
              data-testid="carousel-dock-cam-btn"
              aria-label={`Cycle Camera Focus (current: ${CAMERA_LABELS[cameraFocus]})`}
              onClick={() => {
                soundEngine.unlock();
                worldStore.cycleCameraFocus();
              }}
              className={`min-h-[36px] sm:min-h-[38px] px-2 sm:px-2.5 rounded-full border-[1.25px] flex items-center justify-center gap-1 text-[10.5px] sm:text-[11px] font-sketch-mono whitespace-nowrap shrink-0 shadow-[0_2px_8px_rgba(30,29,32,0.08)] cursor-pointer ${
                cameraFocus === 'free' ||
                cameraFocus === 'avatar' ||
                cameraFocus === 'together' ||
                cameraFocus === 'first_person'
                  ? 'bg-[#1E1D20] text-[#FAF8F2] border-[#1E1D20]'
                  : 'bg-white/92 hover:bg-white text-[#1E1D20] border-[#1E1D20]/35 hover:border-[#1E1D20]'
              }`}
            >
              <Camera className="w-3.5 h-3.5 shrink-0" />
              <span>{CAMERA_LABELS[cameraFocus]}</span>
            </button>

            <button
              type="button"
              data-testid="carousel-dock-avatar-btn"
              aria-label={avatarEnabled ? 'Remove my character' : 'Bring my character'}
              aria-pressed={avatarEnabled}
              title={avatarEnabled ? 'Remove my character from the world' : 'Bring my character into the world'}
              onClick={() => {
                soundEngine.unlock();
                soundEngine.playPaperPop();
                const next = !avatarEnabled;
                setAvatarWalkModeEnabled(next);
                if (!next) {
                  miTuneStore.updateParam('camera', 'showCameraJoystick', false);
                }
              }}
              className={`min-h-[36px] min-w-[36px] sm:min-h-[38px] sm:min-w-[38px] rounded-full border-[1.25px] flex items-center justify-center shrink-0 shadow-[0_2px_8px_rgba(30,29,32,0.08)] cursor-pointer ${
                avatarEnabled
                  ? 'bg-[#7D426C] text-[#FAF8F2] border-[#1E1D20]'
                  : 'bg-white/92 hover:bg-white text-[#1E1D20] border-[#1E1D20]/35 hover:border-[#1E1D20]'
              }`}
            >
              {avatarEnabled ? (
                <UserX className="w-3.5 h-3.5" />
              ) : (
                <PersonStanding className="w-3.5 h-3.5" />
              )}
            </button>

            <button
              type="button"
              data-testid="carousel-dock-joystick-btn"
              aria-label={showJoystick ? 'Hide Joystick' : 'Show Joystick'}
              aria-pressed={showJoystick}
              title="Toggle thumb joystick"
              onClick={() => {
                soundEngine.unlock();
                soundEngine.playPaperPop();
                miTuneStore.updateCategory('camera', { showCameraJoystick: !showJoystick });
              }}
              className={`min-h-[36px] min-w-[36px] sm:min-h-[38px] sm:min-w-[38px] rounded-full border-[1.25px] flex items-center justify-center shrink-0 shadow-[0_2px_8px_rgba(30,29,32,0.08)] cursor-pointer ${
                showJoystick
                  ? 'bg-[#1E1D20] text-[#FAF8F2] border-[#1E1D20]'
                  : 'bg-white/92 hover:bg-white text-[#1E1D20] border-[#1E1D20]/35 hover:border-[#1E1D20]'
              }`}
            >
              <Gamepad2 className="w-3.5 h-3.5" />
            </button>

            <button
              type="button"
              aria-label={muted ? 'Unmute sound' : 'Mute sound'}
              aria-pressed={muted}
              onClick={() => {
                soundEngine.unlock();
                const next = !muted;
                worldStore.updateSettings({ muted: next });
                soundEngine.setMuted(next);
              }}
              className="min-h-[36px] min-w-[36px] sm:min-h-[38px] sm:min-w-[38px] rounded-full bg-white/92 hover:bg-white border-[1.25px] border-[#1E1D20]/35 hover:border-[#1E1D20] text-[#1E1D20] flex items-center justify-center shrink-0 shadow-[0_2px_8px_rgba(30,29,32,0.08)] cursor-pointer"
            >
              {muted ? (
                <VolumeX className="w-3.5 h-3.5 text-[#7D426C]" />
              ) : (
                <Volume2 className="w-3.5 h-3.5" />
              )}
            </button>
          </nav>
        </div>
      )}

      {/* 5. Slide-Over Touch-Friendly Creator Drawer */}
      {carousel.creatorDrawerOpen && !anySystemModalOpen && (
        <div
          className="fixed inset-0 z-50 bg-[#1E1D20]/18"
          onClick={() => carouselStore.setCreatorDrawerOpen(false)}
        >
          <aside
            role="dialog"
            aria-label="Sketchbook World Controls"
            data-testid="carousel-creator-drawer"
            onClick={(e) => e.stopPropagation()}
            className="fixed top-0 right-0 bottom-0 w-[min(346px,90vw)] bg-[#FAF8F2] border-l-[1.5px] border-[#1E1D20] shadow-[-10px_0_32px_rgba(30,29,32,0.16)] flex flex-col"
            style={{
              paddingTop: 'max(0.85rem, env(safe-area-inset-top))',
              paddingBottom: 'max(0.85rem, env(safe-area-inset-bottom))',
            }}
          >
            <div className="flex items-center justify-between px-4 pb-3 border-b border-[#1E1D20]/15">
              <div>
                <h2 className="text-[15px] font-semibold text-[#1E1D20] tracking-[-0.01em]">
                  Sketchbook World
                </h2>
                <p className="text-[11px] font-sketch-mono text-[#6a6870]">
                  seasons & tools · mi
                </p>
              </div>
              <button
                type="button"
                aria-label="Close drawer"
                onClick={() => carouselStore.setCreatorDrawerOpen(false)}
                className="w-9 h-9 rounded-xl flex items-center justify-center border border-[#1E1D20]/25 text-[#1E1D20] hover:bg-white cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto sketch-scroll px-4 py-3.5 space-y-5">
              {/* Section A: 4 Seasons & Starry Twilight */}
              <section>
                <div className="flex items-center justify-between mb-2">
                  <h3 className="text-[10px] font-sketch-mono uppercase tracking-[0.12em] text-[#6a6870]">
                    World Seasons & Sky
                  </h3>
                  <span className="text-[10px] font-sketch-mono text-[#73707a] lowercase">
                    {carousel.era === 'white_void'
                      ? 'blank void'
                      : formatSeasonTag(carousel.season, carousel.twilightMode)}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  {SEASON_OPTIONS.map((opt) => {
                    const active = carousel.era !== 'white_void' && carousel.season === opt.id;
                    const SeasonIcon =
                      opt.id === 'winter'
                        ? Snowflake
                        : opt.id === 'spring'
                          ? Flower2
                          : opt.id === 'summer'
                            ? Sun
                            : Leaf;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        data-testid={`season-btn-${opt.id}`}
                        onClick={() => handleSelectSeason(opt.id)}
                        className={`text-left px-2.5 py-2 rounded-xl border-[1.5px] transition-colors cursor-pointer ${
                          active
                            ? 'bg-[#1E1D20] text-[#FAF8F2] border-[#1E1D20]'
                            : 'bg-white text-[#1E1D20] border-[#1E1D20]/25 hover:border-[#1E1D20]'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1.5">
                          <div className="flex items-center gap-1.5">
                            <span
                              className="w-2 h-2 rounded-full shrink-0 border border-[#1E1D20]/25"
                              style={{ backgroundColor: opt.dot }}
                            />
                            <span className="text-[12px] font-semibold leading-tight">
                              {opt.label}
                            </span>
                          </div>
                          <SeasonIcon className="w-3.5 h-3.5 opacity-75 shrink-0" />
                        </div>
                        <div
                          className={`mt-0.5 text-[10px] font-sketch-mono leading-tight ${
                            active ? 'text-[#FAF8F2]/75' : 'text-[#73707a]'
                          }`}
                        >
                          {opt.sub}
                        </div>
                      </button>
                    );
                  })}
                </div>
                <div className="mt-2 grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    data-testid="toggle-twilight-btn"
                    onClick={handleToggleTwilight}
                    className={`min-h-[38px] px-2.5 py-1.5 rounded-xl border-[1.5px] text-[11.5px] font-medium flex items-center justify-center gap-1.5 transition-colors cursor-pointer ${
                      carousel.twilightMode && carousel.era !== 'white_void'
                        ? 'bg-[#232742] text-[#f6f5f0] border-[#1E1D20]'
                        : 'bg-white text-[#1E1D20] border-[#1E1D20]/30 hover:border-[#1E1D20]'
                    }`}
                  >
                    {carousel.twilightMode ? (
                      <Moon className="w-3.5 h-3.5 shrink-0 text-[#fde68a]" />
                    ) : (
                      <Sun className="w-3.5 h-3.5 shrink-0 text-[#d97706]" />
                    )}
                    <span className="truncate">
                      {carousel.twilightMode ? 'Starry Twilight' : 'Daylight Sky'}
                    </span>
                  </button>
                  <button
                    type="button"
                    data-testid="open-polaroid-album-btn"
                    onClick={() => {
                      soundEngine.unlock();
                      soundEngine.playPaperPop();
                      carouselStore.setCreatorDrawerOpen(false);
                      carouselStore.setPolaroidAlbumOpen(true);
                    }}
                    className="min-h-[38px] px-2.5 py-1.5 rounded-xl bg-white border-[1.5px] border-[#1E1D20]/30 hover:border-[#1E1D20] text-[11.5px] font-medium text-[#1E1D20] flex items-center justify-center gap-1.5 cursor-pointer"
                  >
                    <Images className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Album ({polaroids.length})</span>
                  </button>
                </div>
                <p className="mt-1.5 text-[10px] font-sketch-mono text-[#7c7984] leading-snug">
                  Tip: tap the Twilight sky to sketch stars, or tap Daylight sky to stir a seasonal breeze.
                </p>
              </section>

              {/* Section B: Co-Play, Avatar & Camera (All Legacy Upgrades!) */}
              <section>
                <h3 className="text-[10px] font-sketch-mono uppercase tracking-[0.12em] text-[#6a6870] mb-2">
                  Co-Play & Camera
                </h3>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    data-testid="carousel-walk-with-yumi-btn"
                    onClick={() => {
                      soundEngine.unlock();
                      soundEngine.playPaperPop();
                      const next = !avatarEnabled;
                      setAvatarWalkModeEnabled(next);
                      if (next) {
                        carouselStore.setCreatorDrawerOpen(false);
                      } else {
                        miTuneStore.updateParam('camera', 'showCameraJoystick', false);
                      }
                    }}
                    className={`min-h-[42px] px-2.5 py-1.5 rounded-xl border text-[12px] font-medium flex items-center gap-2 cursor-pointer ${
                      avatarEnabled
                        ? 'bg-[#7D426C] text-white border-[#1E1D20]'
                        : 'bg-white text-[#1E1D20] border-[#1E1D20]/30 hover:border-[#1E1D20]'
                    }`}
                  >
                    {avatarEnabled ? (
                      <UserX className="w-3.5 h-3.5 shrink-0" />
                    ) : (
                      <PersonStanding className="w-3.5 h-3.5 shrink-0" />
                    )}
                    <span className="truncate">
                      {avatarEnabled ? 'Remove Character' : 'Bring Character'}
                    </span>
                  </button>
                  <button
                    type="button"
                    data-testid="carousel-first-person-btn"
                    onClick={() => {
                      soundEngine.unlock();
                      soundEngine.playPaperPop();
                      setFirstPersonPovEnabled(!firstPersonEnabled);
                      if (!firstPersonEnabled) {
                        carouselStore.setCreatorDrawerOpen(false);
                      }
                    }}
                    className={`min-h-[42px] px-2.5 py-1.5 rounded-xl border text-[12px] font-medium flex items-center gap-2 cursor-pointer ${
                      firstPersonEnabled
                        ? 'bg-[#4D3248] text-white border-[#1E1D20]'
                        : 'bg-white text-[#1E1D20] border-[#1E1D20]/30 hover:border-[#1E1D20]'
                    }`}
                  >
                    <Eye className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">{firstPersonEnabled ? '1st POV: On' : '1st-Person POV'}</span>
                  </button>
                  <button
                    type="button"
                    data-testid="carousel-joystick-toggle-btn"
                    onClick={() => {
                      soundEngine.unlock();
                      soundEngine.playPaperPop();
                      miTuneStore.updateCategory('camera', { showCameraJoystick: !showJoystick });
                    }}
                    className={`min-h-[42px] px-2.5 py-1.5 rounded-xl border text-[12px] font-medium flex items-center gap-2 cursor-pointer ${
                      showJoystick
                        ? 'bg-[#1E1D20] text-white border-[#1E1D20]'
                        : 'bg-white text-[#1E1D20] border-[#1E1D20]/30 hover:border-[#1E1D20]'
                    }`}
                  >
                    <Gamepad2 className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">{showJoystick ? 'Joystick: On' : 'Joystick: Off'}</span>
                  </button>
                  <button
                    type="button"
                    data-testid="carousel-camera-focus-btn"
                    onClick={() => {
                      soundEngine.unlock();
                      soundEngine.playPaperPop();
                      worldStore.cycleCameraFocus();
                    }}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <Camera className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Cam: {CAMERA_LABELS[cameraFocus]}</span>
                  </button>
                  <button
                    type="button"
                    data-testid="carousel-coplay-panel-btn"
                    onClick={() => {
                      soundEngine.unlock();
                      soundEngine.playPaperPop();
                      carouselStore.setCreatorDrawerOpen(false);
                      openAvatarActionsPanel('actions');
                    }}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <Users className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Co-Play & Look</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      soundEngine.unlock();
                      carouselStore.setCreatorDrawerOpen(false);
                      worldStore.setZenMode(true);
                    }}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <EyeOff className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Cinema Mode</span>
                  </button>
                </div>
              </section>

              {/* Section C: Sketching, Pocket & World Tools */}
              <section>
                <h3 className="text-[10px] font-sketch-mono uppercase tracking-[0.12em] text-[#6a6870] mb-2">
                  Sketching, Pocket & Layout
                </h3>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      soundEngine.unlock();
                      carouselStore.setCreatorDrawerOpen(false);
                      worldStore.setActiveCanvas('easel');
                      worldStore.setDrawMode(true);
                    }}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <PenTool className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Draw Easel</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      soundEngine.unlock();
                      carouselStore.setCreatorDrawerOpen(false);
                      worldStore.setActiveCanvas('floor');
                      worldStore.setDrawMode(true);
                    }}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <PenTool className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Draw Floor</span>
                  </button>
                  <button
                    type="button"
                    disabled={isTurnActive}
                    onClick={() => {
                      soundEngine.unlock();
                      carouselStore.setCreatorDrawerOpen(false);
                      void miCortexRuntime.triggerTestSketchNow();
                    }}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 disabled:opacity-45 cursor-pointer"
                  >
                    <Sparkles className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Mi Sketch</span>
                  </button>
                  <button
                    type="button"
                    data-testid="carousel-pocket-btn"
                    onClick={() => {
                      soundEngine.unlock();
                      carouselStore.setCreatorDrawerOpen(false);
                      worldStore.setActiveDrawer('gift');
                    }}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <Gift className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Pocket & Toys</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      soundEngine.unlock();
                      carouselStore.setCreatorDrawerOpen(false);
                      worldStore.triggerMiPoke();
                    }}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <Hand className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Poke Mi</span>
                  </button>
                  <button
                    type="button"
                    data-testid="carousel-edit-layout-btn"
                    onClick={() => {
                      soundEngine.unlock();
                      carouselStore.setCreatorDrawerOpen(false);
                      worldEditStore.setEditMode(true);
                    }}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <Move className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Edit Layout</span>
                  </button>
                </div>
              </section>

              {/* Section D: Send !mail Postcard */}
              <section>
                <div className="flex items-center justify-between mb-2">
                  <h3 className="text-[10px] font-sketch-mono uppercase tracking-[0.12em] text-[#6a6870]">
                    Viewer !mail
                  </h3>
                  <button
                    type="button"
                    data-testid="open-latest-mail-btn"
                    onClick={() => {
                      soundEngine.unlock();
                      soundEngine.playPaperPop();
                      carouselStore.setCreatorDrawerOpen(false);
                      carouselStore.openLatestMail();
                    }}
                    className="text-[11px] font-sketch-mono text-[#1E1D20] underline underline-offset-2 cursor-pointer"
                  >
                    open mailbox ({carousel.mailArchive.length})
                  </button>
                </div>
                <form onSubmit={handleMailComposerSubmit} className="space-y-1.5">
                  <div className="flex gap-1.5">
                    <input
                      type="text"
                      value={mailAuthor}
                      onChange={(e) => setMailAuthor(e.target.value)}
                      placeholder="@viewer"
                      maxLength={28}
                      className="w-28 px-2.5 py-1.5 rounded-lg bg-white border border-[#1E1D20]/30 text-[12px] font-sketch-mono text-[#1E1D20]"
                    />
                    <input
                      type="text"
                      value={mailDraft}
                      onChange={(e) => setMailDraft(e.target.value)}
                      placeholder="Write a note for Mi..."
                      maxLength={220}
                      className="flex-1 min-w-0 px-2.5 py-1.5 rounded-lg bg-white border border-[#1E1D20]/30 text-[12px] text-[#1E1D20]"
                    />
                  </div>
                  <button
                    type="submit"
                    disabled={mailDraft.trim().length === 0}
                    className="w-full min-h-[38px] rounded-xl bg-white border-[1.5px] border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] hover:bg-[#1E1D20] hover:text-white disabled:opacity-40 transition-colors flex items-center justify-center gap-1.5 cursor-pointer"
                  >
                    <Mail className="w-3.5 h-3.5" />
                    <span>Deliver !mail Postcard</span>
                  </button>
                </form>
              </section>

              {/* Section E: Interactive World Props & Mini-Games */}
              <section>
                <h3 className="text-[10px] font-sketch-mono uppercase tracking-[0.12em] text-[#6a6870] mb-2">
                  Props & Mini-Games
                </h3>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      soundEngine.unlock();
                      const wasActive = carouselActive;
                      worldStore.toggleCarousel('user');
                      carouselStore.setCreatorDrawerOpen(false);
                      if (!wasActive) {
                        speakSyncedHudReaction('carousel', 'happy', 3800);
                      }
                    }}
                    className={`min-h-[42px] px-2.5 py-1.5 rounded-xl border text-[12px] font-medium flex items-center gap-2 cursor-pointer ${
                      carouselActive
                        ? 'bg-[#1E1D20] text-white border-[#1E1D20]'
                        : 'bg-white text-[#1E1D20] border-[#1E1D20]/30 hover:border-[#1E1D20]'
                    }`}
                  >
                    <Sparkles className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">
                      {carouselActive ? 'Stop Carousel' : 'Wind Carousel'}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      soundEngine.unlock();
                      carouselStore.startShellGame();
                      carouselStore.setCreatorDrawerOpen(false);
                      worldStore.commandWalkTo(
                        CAROUSEL_ANCHORS.shellCups[0] - 0.78,
                        CAROUSEL_ANCHORS.shellCups[2] - 0.65,
                        false,
                      );
                      speakSyncedHudReaction('shell_cups', 'smug', 4000);
                    }}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <CupSoda className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Shell Cups</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      soundEngine.unlock();
                      carouselStore.resetTicTacToe();
                      carouselStore.setCreatorDrawerOpen(false);
                      speakSyncedHudReaction('tictactoe', 'curious', 3400);
                    }}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <Grid3X3 className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Reset Tic-Tac-Toe</span>
                  </button>
                  <button
                    type="button"
                    data-testid="carousel-toggle-hat-btn"
                    onClick={() => {
                      soundEngine.unlock();
                      const nextHat = !carousel.yumiWearHat;
                      carouselStore.setYumiWearHat(nextHat);
                      worldStore.updateSettings({ wearHat: nextHat });
                      soundEngine.playPaperPop();
                      speakSyncedHudReaction('hat_and_style', nextHat ? 'happy' : 'curious', 3400);
                    }}
                    className={`min-h-[42px] px-2.5 py-1.5 rounded-xl border text-[12px] font-medium flex items-center gap-2 cursor-pointer ${
                      carousel.yumiWearHat
                        ? 'bg-[#4D3248] text-white border-[#1E1D20]'
                        : 'bg-white text-[#1E1D20] border-[#1E1D20]/30'
                    }`}
                  >
                    <Sparkles className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">{carousel.yumiWearHat ? 'Hat: On' : 'Hat: Off'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      soundEngine.unlock();
                      worldStore.togglePortableLantern('toggle_carry');
                      speakSyncedHudReaction('lantern', 'happy', 3400);
                    }}
                    className={`min-h-[42px] px-2.5 py-1.5 rounded-xl border text-[12px] font-medium flex items-center gap-2 cursor-pointer ${
                      portableLanternCarried
                        ? 'bg-[#c97c24] text-white border-[#1E1D20]'
                        : 'bg-white text-[#1E1D20] border-[#1E1D20]/30'
                    }`}
                  >
                    <Flame className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">
                      {portableLanternCarried ? 'Set Lantern' : 'Carry Lantern'}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      soundEngine.unlock();
                      worldStore.equipHeldProp(heldProp === 'net' ? 'none' : 'net', 'user');
                    }}
                    className={`min-h-[42px] px-2.5 py-1.5 rounded-xl border text-[12px] font-medium flex items-center gap-2 cursor-pointer ${
                      heldProp === 'net'
                        ? 'bg-[#1E1D20] text-white border-[#1E1D20]'
                        : 'bg-white text-[#1E1D20] border-[#1E1D20]/30'
                    }`}
                  >
                    <Sparkles className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">
                      {heldProp === 'net' ? 'Stow Net' : 'Butterfly Net'}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      soundEngine.unlock();
                      worldStore.dropPhysicsBlock(true);
                    }}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <Boxes className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Drop Block</span>
                  </button>
                  <button
                    type="button"
                    data-testid="carousel-plant-flower-btn"
                    onClick={handlePlantFlower}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <Flower2 className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Plant Flower</span>
                  </button>
                </div>
              </section>

              {/* Section E2: Music Tracks (Custom .mp3/.wav/.ogg/.m4a saved locally) */}
              <section>
                <h3 className="text-[10px] font-sketch-mono uppercase tracking-[0.12em] text-[#6a6870] mb-2">
                  Music Tracks
                </h3>
                <input
                  ref={defaultAudioInputRef}
                  type="file"
                  accept="audio/*,.mp3,.wav,.ogg,.m4a"
                  className="hidden"
                  onChange={(e) => {
                    void handleUploadCustomTrack('default_bgm', e);
                  }}
                />
                <input
                  ref={carouselAudioInputRef}
                  type="file"
                  accept="audio/*,.mp3,.wav,.ogg,.m4a"
                  className="hidden"
                  onChange={(e) => {
                    void handleUploadCustomTrack('carousel_bgm', e);
                  }}
                />
                <div className="space-y-2">
                  {/* Default Ambient Music */}
                  <div className="rounded-xl bg-white border border-[#1E1D20]/30 p-2.5 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <Music className="w-3.5 h-3.5 shrink-0 text-[#1E1D20]" />
                        <span className="text-[12px] font-medium text-[#1E1D20]">
                          Default Music
                        </span>
                      </div>
                      <span className="px-1.5 py-0.5 rounded-md border border-[#1E1D20]/20 text-[9px] font-sketch-mono uppercase tracking-wider text-[#525059] shrink-0">
                        {customMusic.default_bgm.source === 'uploaded'
                          ? 'Custom'
                          : customMusic.default_bgm.source === 'bundled'
                            ? 'Bundled'
                            : 'Synth'}
                      </span>
                    </div>
                    <p
                      className="text-[11px] font-sketch-mono text-[#6a6870] truncate"
                      title={customMusic.default_bgm.name}
                    >
                      {customMusic.default_bgm.name}
                    </p>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={musicBusySlot === 'default_bgm'}
                        onClick={() => defaultAudioInputRef.current?.click()}
                        className="flex-1 min-h-[34px] px-2.5 rounded-lg bg-[#1E1D20] text-white text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                      >
                        <Upload className="w-3 h-3 shrink-0" />
                        <span>
                          {musicBusySlot === 'default_bgm' ? 'Loading…' : 'Upload Audio'}
                        </span>
                      </button>
                      {customMusic.default_bgm.source === 'uploaded' && (
                        <button
                          type="button"
                          disabled={musicBusySlot === 'default_bgm'}
                          onClick={() => {
                            void handleResetCustomTrack('default_bgm');
                          }}
                          className="min-h-[34px] px-2.5 rounded-lg bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[11px] font-medium text-[#1E1D20] cursor-pointer disabled:opacity-50"
                        >
                          Reset
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Carousel Wind-Up Music */}
                  <div className="rounded-xl bg-white border border-[#1E1D20]/30 p-2.5 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <Music className="w-3.5 h-3.5 shrink-0 text-[#1E1D20]" />
                        <span className="text-[12px] font-medium text-[#1E1D20]">
                          Carousel Music
                        </span>
                      </div>
                      <span className="px-1.5 py-0.5 rounded-md border border-[#1E1D20]/20 text-[9px] font-sketch-mono uppercase tracking-wider text-[#525059] shrink-0">
                        {customMusic.carousel_bgm.source === 'uploaded'
                          ? 'Custom'
                          : customMusic.carousel_bgm.source === 'bundled'
                            ? 'Bundled'
                            : 'Synth'}
                      </span>
                    </div>
                    <p
                      className="text-[11px] font-sketch-mono text-[#6a6870] truncate"
                      title={customMusic.carousel_bgm.name}
                    >
                      {customMusic.carousel_bgm.name}
                    </p>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={musicBusySlot === 'carousel_bgm'}
                        onClick={() => carouselAudioInputRef.current?.click()}
                        className="flex-1 min-h-[34px] px-2.5 rounded-lg bg-[#1E1D20] text-white text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                      >
                        <Upload className="w-3 h-3 shrink-0" />
                        <span>
                          {musicBusySlot === 'carousel_bgm' ? 'Loading…' : 'Upload Audio'}
                        </span>
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          soundEngine.unlock();
                          worldStore.toggleCarousel('user');
                          if (!carouselActive) {
                            carouselStore.setCreatorDrawerOpen(false);
                          }
                        }}
                        className={`min-h-[34px] px-2.5 rounded-lg border text-[11px] font-medium flex items-center gap-1 cursor-pointer ${
                          carouselActive
                            ? 'bg-[#7D426C] text-white border-[#1E1D20]'
                            : 'bg-white border-[#1E1D20]/30 hover:border-[#1E1D20] text-[#1E1D20]'
                        }`}
                        title={
                          carouselActive
                            ? 'Stop the spinning carousel'
                            : 'Wind the carousel to test its music & slowdown'
                        }
                      >
                        <Play className="w-3 h-3 shrink-0" />
                        <span>{carouselActive ? 'Stop' : 'Spin'}</span>
                      </button>
                      {customMusic.carousel_bgm.source === 'uploaded' && (
                        <button
                          type="button"
                          disabled={musicBusySlot === 'carousel_bgm'}
                          onClick={() => {
                            void handleResetCustomTrack('carousel_bgm');
                          }}
                          className="min-h-[34px] px-2 rounded-lg bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[11px] font-medium text-[#1E1D20] cursor-pointer disabled:opacity-50"
                        >
                          Reset
                        </button>
                      )}
                    </div>
                  </div>
                </div>

                {musicNotice && (
                  <p
                    className={`mt-1.5 text-[11px] font-sketch-mono ${
                      musicNotice.kind === 'err' ? 'text-[#9e2a2b]' : 'text-[#3c5a3e]'
                    }`}
                  >
                    {musicNotice.text}
                  </p>
                )}

                <p className="mt-1.5 text-[10px] font-sketch-mono text-[#7c7984] leading-snug">
                  Supports .mp3, .wav, .ogg, .m4a (saved locally). Carousel music automatically slows down &amp; droops in pitch until it stops.
                </p>
              </section>

              {/* Section F: Panels & System */}
              <section>
                <h3 className="text-[10px] font-sketch-mono uppercase tracking-[0.12em] text-[#6a6870] mb-2">
                  Memory, Brain & Android Engines
                </h3>
                <div className="space-y-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      carouselStore.setCreatorDrawerOpen(false);
                      worldStore.setActiveDrawer('notebook');
                    }}
                    className="w-full min-h-[42px] px-3 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[13px] font-medium text-[#1E1D20] flex items-center gap-2.5 cursor-pointer"
                  >
                    <BookOpen className="w-4 h-4 shrink-0" />
                    <span>Notebook & Quiet Log</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      carouselStore.setCreatorDrawerOpen(false);
                      miFirstPersonVision.setInspectorOpen(true);
                    }}
                    className="w-full min-h-[42px] px-3 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[13px] font-medium text-[#1E1D20] flex items-center gap-2.5 cursor-pointer"
                  >
                    <Brain className="w-4 h-4 shrink-0" />
                    <span>Brain Observatory</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      carouselStore.setCreatorDrawerOpen(false);
                      worldStore.setActiveDrawer('settings');
                    }}
                    className="w-full min-h-[42px] px-3 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[13px] font-medium text-[#1E1D20] flex items-center gap-2.5 cursor-pointer"
                  >
                    <Settings className="w-4 h-4 shrink-0" />
                    <span>Settings & On-Device AI</span>
                  </button>
                </div>

                <div className="mt-2.5 grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      const next = !muted;
                      worldStore.updateSettings({ muted: next });
                      soundEngine.setMuted(next);
                    }}
                    className="min-h-[40px] px-2.5 rounded-xl bg-white border border-[#1E1D20]/25 text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    {muted ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
                    <span>{muted ? 'Muted' : 'Audio On'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      worldStore.setCameraFocus('auto');
                      carouselStore.setCreatorDrawerOpen(false);
                    }}
                    className="min-h-[40px] px-2.5 rounded-xl bg-white border border-[#1E1D20]/25 text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    <span>Reset View</span>
                  </button>
                </div>

                <div className="mt-3 pt-3 border-t border-[#1E1D20]/15 space-y-2">
                  <button
                    type="button"
                    onClick={() =>
                      carouselStore.setShowEp1StatusCard(!carousel.showEp1StatusCard)
                    }
                    className="w-full min-h-[38px] px-3 rounded-xl bg-white border border-[#1E1D20]/25 text-[12px] font-sketch-mono text-[#1E1D20] flex items-center justify-between cursor-pointer"
                  >
                    <span>Mood Status Card</span>
                    <span className="font-semibold">
                      {carousel.showEp1StatusCard ? 'ON' : 'OFF'}
                    </span>
                  </button>
                  <button
                    type="button"
                    data-testid="toggle-blank-void-btn"
                    onClick={() => {
                      soundEngine.unlock();
                      soundEngine.playPaperPop();
                      if (carousel.era === 'white_void') {
                        carouselStore.setSeason(carousel.season);
                      } else {
                        carouselStore.setEra('white_void');
                      }
                    }}
                    className="w-full min-h-[38px] px-3 rounded-xl bg-white border border-[#1E1D20]/25 text-[12px] font-sketch-mono text-[#1E1D20] flex items-center justify-between cursor-pointer"
                  >
                    <span>Minimal Blank Void</span>
                    <span className="font-semibold">
                      {carousel.era === 'white_void' ? 'ON' : 'OFF'}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      carouselStore.setCreatorDrawerOpen(false);
                      carouselStore.setEnabled(false);
                    }}
                    className="w-full min-h-[38px] px-3 rounded-xl bg-transparent border border-dashed border-[#1E1D20]/35 text-[12px] font-sketch-mono text-[#525059] hover:text-[#1E1D20] hover:border-[#1E1D20] flex items-center justify-center gap-1.5 cursor-pointer"
                  >
                    <Eye className="w-3.5 h-3.5" />
                    <span>Switch to Legacy Meadow</span>
                  </button>
                  <p className="text-[10px] font-sketch-mono text-[#7c7984] text-center">
                    Use the top-left ← Sketchbook World button to return anytime.
                  </p>
                </div>
              </section>
            </div>
          </aside>
        </div>
      )}

      {/* 6. Tilted Sketchbook Polaroid Preview Toast (6.8s after shutter snap — cleanly clears speech bubbles, status card & action dock) */}
      {latestPolaroid && !anySystemModalOpen && !carousel.creatorDrawerOpen && (
        <aside
          data-testid="polaroid-preview-toast"
          aria-label="New Sketchbook Polaroid snapshot"
          className="fixed z-30 left-3 top-[68px] md:top-auto md:bottom-5 md:left-4 w-[156px] sm:w-[172px] rounded-[10px] bg-[#FAF8F2] border-[1.5px] border-[#1E1D20] p-2 shadow-[0_12px_28px_rgba(30,29,32,0.2)] -rotate-[1.8deg] animate-bubble-pop"
        >
          <button
            type="button"
            aria-label="Dismiss Polaroid preview"
            onClick={() => setLatestPolaroid(null)}
            className="absolute -top-2 -right-2 w-6 h-6 rounded-full bg-[#1E1D20] text-[#FAF8F2] flex items-center justify-center shadow cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
          <img
            src={latestPolaroid.dataUrl}
            alt={latestPolaroid.caption}
            className="w-full rounded-[6px] border border-[#1E1D20]/20 block"
          />
          <div className="mt-1.5 flex items-center gap-1">
            <button
              type="button"
              data-testid="polaroid-toast-save-btn"
              onClick={() => handleDownloadPolaroid(latestPolaroid)}
              className="flex-1 py-1 rounded-lg bg-[#1E1D20] text-[#FAF8F2] font-sketch-mono text-[10px] font-medium flex items-center justify-center gap-1 cursor-pointer"
            >
              <Download className="w-3 h-3" />
              <span>Save</span>
            </button>
            <button
              type="button"
              data-testid="polaroid-toast-album-btn"
              onClick={() => {
                setLatestPolaroid(null);
                carouselStore.setPolaroidAlbumOpen(true);
              }}
              className="flex-1 py-1 rounded-lg bg-white border border-[#1E1D20]/35 hover:border-[#1E1D20] text-[#1E1D20] font-sketch-mono text-[10px] font-medium flex items-center justify-center gap-1 cursor-pointer"
            >
              <Images className="w-3 h-3" />
              <span>Album</span>
            </button>
          </div>
        </aside>
      )}

      {/* 7. Sketchbook Polaroid Keepsake Album Modal */}
      {carousel.polaroidAlbumOpen && (
        <div
          className="fixed inset-0 z-50 bg-[#1E1D20]/28 backdrop-blur-[2px] flex items-center justify-center p-3 sm:p-6"
          onClick={() => carouselStore.setPolaroidAlbumOpen(false)}
        >
          <section
            role="dialog"
            aria-label="Sketchbook Polaroid Album"
            data-testid="polaroid-album-modal"
            onClick={(e) => e.stopPropagation()}
            className="w-[min(640px,100%)] max-h-[86vh] rounded-2xl bg-[#FAF8F2] border-[1.5px] border-[#1E1D20] shadow-[0_18px_48px_rgba(30,29,32,0.24)] flex flex-col overflow-hidden"
          >
            <div className="flex items-center justify-between gap-2 px-4 py-3 border-b border-[#1E1D20]/15 bg-white/70">
              <div>
                <h2 className="text-[15px] font-semibold text-[#1E1D20]">
                  Sketchbook Polaroid Album
                </h2>
                <p className="text-[11px] font-sketch-mono text-[#6a6870]">
                  {polaroids.length} keepsake{polaroids.length === 1 ? '' : 's'} · stored locally
                </p>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  data-testid="polaroid-album-snap-btn"
                  onClick={() => {
                    carouselStore.setPolaroidAlbumOpen(false);
                    window.setTimeout(() => handleSnapPolaroid(), 80);
                  }}
                  className="px-2.5 py-1.5 rounded-xl bg-[#1E1D20] text-[#FAF8F2] text-[11.5px] font-medium flex items-center gap-1.5 cursor-pointer"
                >
                  <Camera className="w-3.5 h-3.5" />
                  <span>Snap New</span>
                </button>
                <button
                  type="button"
                  data-testid="close-polaroid-album-btn"
                  aria-label="Close Polaroid album"
                  onClick={() => carouselStore.setPolaroidAlbumOpen(false)}
                  className="w-9 h-9 rounded-xl flex items-center justify-center border border-[#1E1D20]/25 text-[#1E1D20] hover:bg-white cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>

            <div className="flex-1 overflow-y-auto sketch-scroll p-4">
              {polaroids.length === 0 ? (
                <div className="py-12 text-center space-y-2">
                  <Camera className="w-8 h-8 mx-auto text-[#8a8890]" />
                  <p className="text-[13px] font-medium text-[#1E1D20]">
                    No sketchbook Polaroids yet
                  </p>
                  <p className="text-[11px] font-sketch-mono text-[#6a6870] max-w-[280px] mx-auto">
                    Tap the camera button in the top-right corner anytime to capture Mi across all 4 seasons!
                  </p>
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  {polaroids.map((snap, idx) => (
                    <figure
                      key={snap.id}
                      data-testid="polaroid-album-item"
                      className={`rounded-xl bg-white border-[1.5px] border-[#1E1D20]/85 p-2.5 shadow-[0_6px_18px_rgba(30,29,32,0.1)] ${
                        idx % 2 === 0 ? '-rotate-[0.6deg]' : 'rotate-[0.6deg]'
                      }`}
                    >
                      <img
                        src={snap.dataUrl}
                        alt={snap.caption}
                        className="w-full rounded-md border border-[#1E1D20]/15 block"
                      />
                      <div className="mt-2 flex items-center justify-between gap-2">
                        <span className="text-[10px] font-sketch-mono text-[#6a6870] truncate lowercase">
                          {formatSeasonTag(snap.season, snap.twilight)}
                        </span>
                        <div className="flex items-center gap-1 shrink-0">
                          <button
                            type="button"
                            onClick={() => handleDownloadPolaroid(snap)}
                            className="px-2 py-1 rounded-lg bg-[#FAF8F2] border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[#1E1D20] font-sketch-mono text-[10px] flex items-center gap-1 cursor-pointer"
                          >
                            <Download className="w-3 h-3" />
                            <span>Save</span>
                          </button>
                          <button
                            type="button"
                            aria-label="Delete Polaroid"
                            onClick={() => miPolaroidAlbum.deleteSnapshot(snap.id)}
                            className="p-1.5 rounded-lg bg-[#FAF8F2] border border-[#1E1D20]/25 hover:border-[#9e2a2b] hover:text-[#9e2a2b] text-[#6a6870] cursor-pointer"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        </div>
                      </div>
                    </figure>
                  ))}
                </div>
              )}
            </div>
          </section>
        </div>
      )}
    </>
  );
}
