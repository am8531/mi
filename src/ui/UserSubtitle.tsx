import { useEffect, useRef, useState, type FormEvent } from 'react';
import {
  Brain,
  Camera,
  ChevronDown,
  Clock,
  CloudFog,
  CloudRain,
  Eye,
  EyeOff,
  Gamepad2,
  Mail,
  Menu,
  MessageSquareText,
  Moon,
  Music,
  Send,
  Settings,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Trash2,
  UserRound,
  Wind,
  Wrench,
  X,
} from 'lucide-react';
import type { CameraFocusMode, GardenWeather, TimeOfDay } from '../types';
import { worldStore, useWorldStore } from '../store/worldStore';
import { worldEditStore, useWorldEditStore } from '../store/worldEditStore';
import { actionRunner } from '../ai/actionRunner';
import {
  formatMinimalStatusPill,
  type MinimalStatusPill,
} from '../brain/miMindStream';
import {
  miFirstPersonVision,
  useFirstPersonVision,
} from '../brain/miFirstPersonVision';
import { miWorldModel } from '../brain/miWorldModel';
import {
  miDistillationStore,
  useDistillationSnapshot,
} from '../brain/miDistillationStore';
import {
  formatDynamicStateHeader,
  formatPacketToCompactJson,
  YUMI_STATIC_SYSTEM_PROMPT,
} from '../brain/cognitiveJsonSchema';
import { soundEngine } from '../audio/soundEngine';
import { miConfigRef, miTuneStore, useMiTuneConfig } from '../config/miTuneConfig';
import {
  resolveSocialThoughtLabel,
  userAvatarPresence,
  useUserAvatarPresence,
} from '../character/userAvatarPresence';
import { useLiveGazeFocus } from '../character/miGazeFocusHud';
import { miEmotionState } from '../brain/miEmotionState';
import { miBuiltInCortex } from '../brain/miBuiltInCortex';
import { miAgencyEngine } from '../brain/miAgencyEngine';
import { getEffectiveButterflyCount } from '../scene/raycastVisibility';
import { setAvatarWalkModeEnabled } from './settings/AvatarCoPlayTab';
import { openAvatarActionsPanel } from '../components/AvatarActionOverlay';
import type { SkyThemePreset } from '../config/miTuneConfig';

const TIME_OPTIONS: {
  id: TimeOfDay;
  label: string;
  icon: typeof Sun;
}[] = [
  { id: 'golden', label: 'Paper', icon: Sun },
  { id: 'morning', label: 'Mist', icon: CloudFog },
  { id: 'twilight', label: 'Dusk', icon: Moon },
];

const WEATHER_ORDER: GardenWeather[] = ['breeze', 'petals', 'drizzle'];

const WEATHER_META: Record<GardenWeather, { label: string; icon: typeof Wind }> = {
  breeze: { label: 'Quiet', icon: Wind },
  petals: { label: 'Flecks', icon: Sparkles },
  drizzle: { label: 'Rain', icon: CloudRain },
};

const SKY_PRESET_OPTIONS: { id: SkyThemePreset; label: string }[] = [
  { id: 'paper_daylight', label: 'Auto' },
  { id: 'overcast', label: 'Mist' },
  { id: 'night', label: 'Night' },
  { id: 'dream', label: 'Dream' },
];

const CAMERA_LABEL: Record<CameraFocusMode, string> = {
  auto: 'Auto',
  mi: 'Mi',
  wide: 'Wide',
  focus: 'Focus',
  free: 'Free',
  floor: 'Floor',
  easel: 'Easel',
  avatar: 'Avatar',
  together: 'Pair',
  first_person: '1st POV',
};

/**
 * Minimalist paper-and-ink top overlay layer:
 * 1. Top-left Paper / Mist / Dusk atmosphere toggle & Quiet / Flecks / Rain weather cycler.
 * 2. Borderless warm-paper whisper strip for the user's latest message near top center.
 * 3. Top-right Felt Piano, Settings, Zen, & Transcript controls.
 * 4. Selected-prop context bar, tin mailbox postcard box, and subtle hover caption.
 */
export function UserSubtitle() {
  const [letterDraft, setLetterDraft] = useState('');
  const [localCaptureIds, setLocalCaptureIds] = useState<Record<string, string>>({});
  const [openTopMenu, setOpenTopMenu] = useState<'none' | 'world' | 'menu'>('none');
  const headerRef = useRef<HTMLDivElement | null>(null);
  const userSubtitle = useWorldStore((s) => s.userSubtitle);
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  const transcript = useWorldStore((s) => s.transcript);
  const selectedPropId = useWorldStore((s) => s.selectedPropId);
  const props = useWorldStore((s) => s.props);
  const drawMode = useWorldStore((s) => s.drawMode);
  const cameraFocus = useWorldStore((s) => s.cameraFocus);
  const timeOfDay = useWorldStore((s) => s.settings.timeOfDay);
  const clockMode = useWorldStore((s) => s.settings.clockMode);
  const weather = useWorldStore((s) => s.settings.weather);
  const ambientMusic = useWorldStore((s) => s.settings.ambientMusic);
  const muted = useWorldStore((s) => s.settings.muted);
  const mailboxOpen = useWorldStore((s) => s.mailboxOpen);
  const mailboxLetters = useWorldStore((s) => s.mailboxLetters);
  const hoveredLabel = useWorldStore((s) => s.hoveredLabel);
  const showAiStateCard = useWorldStore((s) => s.settings.showAiStateCard);
  const visionSnap = useFirstPersonVision();
  const distillation = useDistillationSnapshot();
  const editMode = useWorldEditStore().editMode;
  const tuneCfg = useMiTuneConfig();
  const showCameraJoystick = tuneCfg.camera.showCameraJoystick;
  const avatarEnabled = tuneCfg.avatar.avatarEnabled;
  const skyPreset = tuneCfg.world.skyPreset;
  const avatarPresence = useUserAvatarPresence();
  const liveGaze = useLiveGazeFocus(
    !drawMode && !editMode && activeDrawer === 'none' && !visionSnap.inspectorOpen,
  );

  // Close open top HUD popovers on outside click, Escape, or when entering draw/drawer mode
  useEffect(() => {
    if (openTopMenu === 'none') return;
    const onPointerDown = (e: PointerEvent) => {
      if (headerRef.current && !headerRef.current.contains(e.target as Node)) {
        setOpenTopMenu('none');
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpenTopMenu('none');
    };
    window.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [openTopMenu]);

  useEffect(() => {
    if (drawMode || activeDrawer !== 'none' || visionSnap.inspectorOpen) {
      setOpenTopMenu('none');
    }
  }, [drawMode, activeDrawer, visionSnap.inspectorOpen]);

  const [statusPill, setStatusPill] = useState<MinimalStatusPill>({
    label: 'Quiet in the clearing',
    category: 'Observing',
    active: false,
  });

  useEffect(() => {
    if (!showAiStateCard) return;
    const sync = () => {
      const st = worldStore.getState();
      const anim = worldStore.anim;
      const vSnap = miFirstPersonVision.getSnapshot();
      const perceived = miWorldModel.getPerceivedObjects();
      const taught = miWorldModel.getTaughtMemories();
      const cortexSnap = miBuiltInCortex.getSnapshot();
      const socialThought = resolveSocialThoughtLabel(userAvatarPresence, {
        grudgeScore: miEmotionState.getGrudgeScore(),
        shyness: cortexSnap.moeWeights.shy ?? 0.25,
        isListening: st.isThinking,
        isPlayingBallWithUser:
          anim.autonomousActivityLabel === 'Catching your pass!' ||
          anim.autonomousActivityLabel === 'Passing the ball back!',
      });
      const next = formatMinimalStatusPill({
        isThinking: st.isThinking,
        isDrawing: anim.isDrawing,
        isWindingCarousel: anim.isWindingCarousel || st.carouselWinding,
        isSwingingNet: anim.isSwingingNet,
        carouselSpinning: st.carouselSpinning,
        carouselTimeLeftSec: Math.max(0, Math.round(st.carouselEnergy * 35)),
        isSitting: anim.isSitting && !anim.isMoving,
        isWalking: anim.isMoving,
        isNapping: anim.isNapping,
        heldProp: st.heldProp,
        butterflyPerchOnMi: anim.butterflyPerchOnMi,
        hasCaughtButterfly: Boolean(st.caughtButterfly),
        caughtButterflyGrey: st.caughtButterfly?.greyProgress ?? 0,
        mood: st.mood,
        primaryFocus: vSnap.primaryFocus,
        topClip: vSnap.clipInterpretations[0] ?? null,
        perceivedObjects: perceived,
        recentTaughtLabel: taught.length > 0 ? taught[taught.length - 1].label : null,
        autonomousActivityLabel:
          miAgencyEngine.getSnapshot().hudLabel ?? anim.autonomousActivityLabel,
        autonomousActivityCategory: miAgencyEngine.getSnapshot().hudLabel
          ? 'Warmth'
          : anim.autonomousActivityCategory,
        socialPresenceLabel: socialThought?.label ?? null,
        socialPresenceCategory:
          socialThought?.category === 'hug'
            ? 'Warmth'
            : socialThought?.category === 'walk'
              ? 'Together'
              : socialThought?.category === 'gaze'
                ? 'Watching'
                : socialThought
                  ? 'Together'
                  : null,
        butterfliesPresent:
          getEffectiveButterflyCount(
            miConfigRef.current.world.butterflyCount,
            st.settings.ambientLife,
          ) > 0,
      });
      setStatusPill((prev) =>
        prev.label === next.label && prev.active === next.active ? prev : next,
      );
    };
    sync();
    const id = window.setInterval(sync, 500);
    return () => clearInterval(id);
  }, [
    showAiStateCard,
    avatarPresence.active,
    avatarPresence.hugPhase,
    avatarPresence.hugHudLabel,
    avatarPresence.isMiLookingAtUser,
    avatarPresence.isUserLookingAtMi,
    avatarPresence.isFirstPerson,
    avatarPresence.isUserSitting,
    avatarPresence.isMiSitting,
    avatarPresence.followMeActive,
    avatarPresence.activeUserGesture,
  ]);

  const selectedProp = props.find((p) => p.id === selectedPropId) ?? null;
  const WeatherIcon = WEATHER_META[weather].icon;

  const handleCycleWeather = () => {
    soundEngine.unlock();
    const idx = WEATHER_ORDER.indexOf(weather);
    const next = WEATHER_ORDER[(idx + 1) % WEATHER_ORDER.length];
    worldStore.updateSettings({ weather: next });
    soundEngine.playWindWhoosh();
  };

  const handleCycleCameraMode = () => {
    soundEngine.unlock();
    const cycle: CameraFocusMode[] = avatarEnabled
      ? ['avatar', 'together', 'first_person', 'mi', 'wide', 'free']
      : ['auto', 'mi', 'wide', 'free'];
    const idx = cycle.indexOf(cameraFocus);
    const next = cycle[(idx + 1) % cycle.length];
    if (next === 'first_person') {
      miTuneStore.updateParam('avatar', 'firstPersonEnabled', true);
    } else if (cameraFocus === 'first_person') {
      miTuneStore.updateParam('avatar', 'firstPersonEnabled', false);
    }
    worldStore.setCameraFocus(next);
  };

  const ActiveTimeIcon = TIME_OPTIONS.find((t) => t.id === timeOfDay)?.icon ?? Sun;

  const handleSendLetter = (e: FormEvent) => {
    e.preventDefault();
    const clean = letterDraft.trim();
    if (!clean) return;
    soundEngine.unlock();
    worldStore.leaveMailboxNote(clean);
    setLetterDraft('');
  };

  if (editMode) return null;

  return (
    <>
      {/* De-cramped Safe-Area Top HUD: two breathable clusters that never collide on 360px mobile or desktop */}
      {!drawMode && (
        <header
          ref={headerRef}
          data-testid="top-hud-bar"
          className="fixed top-0 inset-x-0 z-20 pt-[max(0.75rem,env(safe-area-inset-top))] px-3 pointer-events-none flex items-start justify-between gap-2"
        >
          {/* Top-Left Cluster: Camera Mode + Walk With Mi + World Popover */}
          <div className="pointer-events-auto relative flex items-center gap-1.5 sm:gap-2 shrink-0">
            <button
              type="button"
              data-testid="top-camera-cycle-btn"
              aria-label={`Camera view: ${CAMERA_LABEL[cameraFocus] ?? 'Auto'} (tap to cycle)`}
              onClick={handleCycleCameraMode}
              className="min-h-[36px] px-2.5 sm:px-3 rounded-full frosted-paper-btn flex items-center gap-1.5 text-[11.5px] font-medium text-[#27315A] whitespace-nowrap shrink-0 cursor-pointer"
              title="Tap to cycle camera angle"
            >
              <Camera className="w-3.5 h-3.5 shrink-0" />
              <span>{CAMERA_LABEL[cameraFocus] ?? 'Auto'}</span>
            </button>

            <button
              type="button"
              aria-label={avatarEnabled ? 'Leave Walk With Mi Avatar Mode' : 'Walk With Mi (3D Avatar)'}
              aria-pressed={avatarEnabled}
              data-testid="toggle-avatar-btn"
              onClick={() => {
                soundEngine.unlock();
                setAvatarWalkModeEnabled(!avatarEnabled);
              }}
              className={`min-h-[36px] min-w-[36px] sm:px-2.5 flex items-center justify-center gap-1.5 rounded-full frosted-paper-btn text-[11.5px] font-medium whitespace-nowrap shrink-0 cursor-pointer ${
                avatarEnabled ? 'frosted-paper-btn-active' : 'text-[#27315A]'
              }`}
              title={avatarEnabled ? 'Walk With Mi: On' : 'Walk With Mi (spawn your 3D avatar)'}
            >
              <UserRound className="w-3.5 h-3.5 shrink-0" />
              <span className="hidden sm:inline">{avatarEnabled ? 'Walking' : 'Walk'}</span>
            </button>

            <button
              type="button"
              data-testid="top-world-menu-btn"
              aria-expanded={openTopMenu === 'world'}
              aria-label="World atmosphere, weather, clock, and ground edit"
              onClick={() => {
                soundEngine.unlock();
                setOpenTopMenu((m) => (m === 'world' ? 'none' : 'world'));
              }}
              className={`min-h-[36px] px-2.5 rounded-full frosted-paper-btn flex items-center gap-1 text-[11.5px] font-medium whitespace-nowrap shrink-0 cursor-pointer ${
                openTopMenu === 'world' ? 'frosted-paper-btn-active' : 'text-[#27315A]'
              }`}
              title="Sky, weather, clock sync & ground edit"
            >
              <ActiveTimeIcon className="w-3.5 h-3.5 shrink-0" />
              <span>World</span>
              <ChevronDown
                className={`w-3 h-3 shrink-0 transition-transform ${
                  openTopMenu === 'world' ? 'rotate-180' : ''
                }`}
              />
            </button>

            {/* Tidy Collapsible World Popover */}
            {openTopMenu === 'world' && (
              <div
                role="dialog"
                aria-label="World atmosphere controls"
                data-testid="top-world-popover"
                className="absolute left-0 top-full mt-2 w-[min(288px,calc(100vw-24px))] rounded-2xl frosted-paper-surface p-3 space-y-3 shadow-lg animate-whisper-fade"
              >
                {/* Paper Time Presets */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="font-sketch-mono text-[10.5px] uppercase tracking-wider text-[#27315A]/65">
                      Time of Day
                    </span>
                    <button
                      type="button"
                      data-testid="world-clock-sync-btn"
                      aria-pressed={clockMode === 'realtime'}
                      onClick={() => {
                        soundEngine.unlock();
                        worldStore.updateSettings({
                          clockMode: clockMode === 'realtime' ? 'accelerated' : 'realtime',
                          sunHeight: null,
                        });
                      }}
                      className={`px-2 py-0.5 rounded-full text-[10.5px] font-medium flex items-center gap-1 cursor-pointer transition-colors ${
                        clockMode === 'realtime'
                          ? 'bg-[#27315A] text-[#FAF8F3]'
                          : 'bg-[#27315A]/8 text-[#27315A] hover:bg-[#27315A]/15'
                      }`}
                    >
                      <Clock className="w-3 h-3" />
                      <span>{clockMode === 'realtime' ? 'Real Clock' : 'Cozy Cycle'}</span>
                    </button>
                  </div>
                  <div className="grid grid-cols-3 gap-1.5">
                    {TIME_OPTIONS.map((opt) => {
                      const Icon = opt.icon;
                      const active = timeOfDay === opt.id && skyPreset === 'paper_daylight';
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          aria-label={`${opt.label} atmosphere`}
                          aria-pressed={active}
                          data-testid={`time-${opt.id}`}
                          onClick={() => {
                            soundEngine.unlock();
                            miTuneStore.updateParam('world', 'skyPreset', 'paper_daylight');
                            worldStore.updateSettings({ timeOfDay: opt.id });
                            soundEngine.playWindWhoosh();
                          }}
                          className={`min-h-[34px] px-2 rounded-xl flex items-center justify-center gap-1.5 text-xs font-medium transition-colors cursor-pointer ${
                            active
                              ? 'bg-[#27315A] text-[#FAF8F3]'
                              : 'bg-white/75 text-[#27315A] border border-[#27315A]/14 hover:bg-white'
                          }`}
                        >
                          <Icon className="w-3.5 h-3.5 shrink-0" />
                          <span>{opt.label}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Sky Tone Presets */}
                <div className="space-y-1.5">
                  <span className="font-sketch-mono text-[10.5px] uppercase tracking-wider text-[#27315A]/65">
                    Sky Mood
                  </span>
                  <div className="grid grid-cols-4 gap-1">
                    {SKY_PRESET_OPTIONS.map((p) => {
                      const active = skyPreset === p.id;
                      return (
                        <button
                          key={p.id}
                          type="button"
                          data-testid={`sky-preset-${p.id}`}
                          aria-pressed={active}
                          onClick={() => {
                            soundEngine.unlock();
                            miTuneStore.updateParam('world', 'skyPreset', p.id);
                          }}
                          className={`min-h-[30px] rounded-lg text-[11px] font-medium transition-colors cursor-pointer ${
                            active
                              ? 'bg-[#27315A] text-[#FAF8F3]'
                              : 'bg-white/75 text-[#27315A] border border-[#27315A]/12 hover:bg-white'
                          }`}
                        >
                          {p.label}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Weather + Piano + Ground Edit */}
                <div className="grid grid-cols-2 gap-1.5 pt-1 border-t border-[#27315A]/12">
                  <button
                    type="button"
                    aria-label={`Weather: ${WEATHER_META[weather].label} (tap to cycle)`}
                    data-testid="cycle-weather-btn"
                    onClick={handleCycleWeather}
                    className="min-h-[36px] px-2.5 rounded-xl bg-white/75 border border-[#27315A]/14 hover:bg-white flex items-center justify-center gap-1.5 text-xs font-medium text-[#27315A] cursor-pointer"
                  >
                    <WeatherIcon className="w-3.5 h-3.5 shrink-0" />
                    <span>{WEATHER_META[weather].label}</span>
                  </button>

                  <button
                    type="button"
                    aria-label={ambientMusic ? 'Pause ambient piano' : 'Play ambient piano'}
                    aria-pressed={ambientMusic && !muted}
                    data-testid="toggle-music-btn"
                    onClick={() => {
                      soundEngine.unlock();
                      const nextMusic = !ambientMusic;
                      worldStore.updateSettings({
                        ambientMusic: nextMusic,
                        ...(nextMusic && muted ? { muted: false } : {}),
                      });
                    }}
                    className={`min-h-[36px] px-2.5 rounded-xl border flex items-center justify-center gap-1.5 text-xs font-medium cursor-pointer transition-colors ${
                      ambientMusic && !muted
                        ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                        : 'bg-white/75 text-[#4d4c59] border-[#27315A]/14 hover:bg-white'
                    }`}
                  >
                    <Music className="w-3.5 h-3.5 shrink-0" />
                    <span>{ambientMusic && !muted ? 'Piano On' : 'Piano Off'}</span>
                  </button>

                  <button
                    type="button"
                    aria-label="Enter World Edit Mode"
                    aria-pressed={editMode}
                    data-testid="toggle-edit-mode-btn"
                    onClick={() => {
                      soundEngine.unlock();
                      setOpenTopMenu('none');
                      if (visionSnap.inspectorOpen) miFirstPersonVision.setInspectorOpen(false);
                      worldEditStore.toggleEditMode();
                    }}
                    className="col-span-2 min-h-[36px] px-3 rounded-xl bg-white/85 border border-[#27315A]/18 hover:bg-white flex items-center justify-center gap-1.5 text-xs font-medium text-[#27315A] cursor-pointer"
                  >
                    <Wrench className="w-3.5 h-3.5 shrink-0" />
                    <span>Ground Edit Mode (Move / Add Props)</span>
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Top-Right Cluster: Mi Live Thought Pill + Clean Spaced Desktop Controls + Compact Mobile Menu */}
          <div className="pointer-events-auto relative flex items-center gap-1.5 sm:gap-2 min-w-0 justify-end">
            {showAiStateCard && activeDrawer === 'none' && !visionSnap.inspectorOpen && (
              <button
                type="button"
                data-testid="live-ai-state-card"
                aria-expanded={visionSnap.inspectorOpen}
                aria-label={`Mi's Mind — ${statusPill.label}`}
                onClick={() => {
                  soundEngine.unlock();
                  setOpenTopMenu('none');
                  miFirstPersonVision.setActiveTab('live');
                  miFirstPersonVision.setInspectorOpen(true);
                }}
                title={`Mi's Mind: ${statusPill.label}`}
                className="min-h-[36px] px-2.5 sm:px-3 rounded-full frosted-paper-pill flex items-center gap-1.5 max-w-[104px] min-[400px]:max-w-[138px] sm:max-w-[195px] md:max-w-[220px] min-w-0 hover:border-[#27315A]/30 transition-colors cursor-pointer"
              >
                <span
                  className={`w-2 h-2 rounded-full bg-[#27315A] shrink-0 ${
                    statusPill.active ? 'observatory-pulse-dot' : 'opacity-65'
                  }`}
                />
                <span className="text-[11px] sm:text-[11.5px] font-medium text-[#27315A]/90 truncate">
                  {statusPill.label}
                </span>
              </button>
            )}

            {/* Wide-screen quick access (never crowds narrow mobile!) */}
            <button
              type="button"
              aria-label="Toggle Mi's Mind Brain Observatory"
              aria-expanded={visionSnap.inspectorOpen}
              data-testid="top-observatory-btn"
              onClick={() => {
                soundEngine.unlock();
                setOpenTopMenu('none');
                if (activeDrawer !== 'none') worldStore.setActiveDrawer('none');
                miFirstPersonVision.toggleInspector();
              }}
              className={`hidden md:flex min-h-[36px] min-w-[36px] items-center justify-center rounded-full frosted-paper-btn shrink-0 cursor-pointer ${
                visionSnap.inspectorOpen ? 'frosted-paper-btn-active' : 'text-[#27315A]'
              }`}
              title="Mi's Mind Observatory"
            >
              <Brain className="w-4 h-4" />
            </button>

            <button
              type="button"
              aria-label="Open Settings"
              aria-expanded={activeDrawer === 'settings'}
              data-testid="open-settings-btn"
              onClick={() => {
                soundEngine.unlock();
                setOpenTopMenu('none');
                if (visionSnap.inspectorOpen) miFirstPersonVision.setInspectorOpen(false);
                worldStore.setActiveDrawer(
                  activeDrawer === 'settings' ? 'none' : 'settings',
                );
              }}
              className={`hidden md:flex min-h-[36px] px-3 items-center justify-center gap-1.5 rounded-full frosted-paper-btn text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer ${
                activeDrawer === 'settings' ? 'frosted-paper-btn-active' : 'text-[#27315A]'
              }`}
              title="Deep Control Center & Settings"
            >
              <Settings className="w-3.5 h-3.5 shrink-0" />
              <span>Settings</span>
            </button>

            {/* Compact Menu (☰) Popover Trigger — always >= 36x36px */}
            <button
              type="button"
              data-testid="top-more-menu-btn"
              aria-label="Open menu"
              aria-expanded={openTopMenu === 'menu'}
              onClick={() => {
                soundEngine.unlock();
                setOpenTopMenu((m) => (m === 'menu' ? 'none' : 'menu'));
              }}
              className={`min-h-[36px] min-w-[36px] flex items-center justify-center rounded-full frosted-paper-btn shrink-0 cursor-pointer ${
                openTopMenu === 'menu' ? 'frosted-paper-btn-active' : 'text-[#27315A]'
              }`}
              title="Menu (Brain, Settings, Notes, Joystick, Zen)"
            >
              {openTopMenu === 'menu' ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
            </button>

            {/* Tidy Collapsible Top-Right Menu Popover */}
            {openTopMenu === 'menu' && (
              <div
                role="menu"
                aria-label="Quick menu"
                data-testid="top-more-menu-popover"
                className="absolute right-0 top-full mt-2 w-[236px] rounded-2xl frosted-paper-surface p-2 space-y-1 shadow-lg animate-whisper-fade"
              >
                <button
                  type="button"
                  role="menuitem"
                  data-testid="menu-observatory-btn"
                  onClick={() => {
                    soundEngine.unlock();
                    setOpenTopMenu('none');
                    if (activeDrawer !== 'none') worldStore.setActiveDrawer('none');
                    miFirstPersonVision.toggleInspector();
                  }}
                  className="w-full min-h-[36px] px-2.5 rounded-xl flex items-center gap-2.5 text-xs font-medium text-[#27315A] hover:bg-[#27315A]/8 cursor-pointer transition-colors"
                >
                  <Brain className="w-4 h-4 shrink-0" />
                  <span>Mi&apos;s Mind Observatory</span>
                </button>

                <button
                  type="button"
                  role="menuitem"
                  data-testid="menu-settings-btn"
                  onClick={() => {
                    soundEngine.unlock();
                    setOpenTopMenu('none');
                    if (visionSnap.inspectorOpen) miFirstPersonVision.setInspectorOpen(false);
                    worldStore.setActiveDrawer(
                      activeDrawer === 'settings' ? 'none' : 'settings',
                    );
                  }}
                  className="w-full min-h-[36px] px-2.5 rounded-xl flex items-center gap-2.5 text-xs font-medium text-[#27315A] hover:bg-[#27315A]/8 cursor-pointer transition-colors"
                >
                  <Settings className="w-4 h-4 shrink-0" />
                  <span>Settings &amp; Controls</span>
                </button>

                <button
                  type="button"
                  role="menuitem"
                  data-testid="menu-customize-buttons-btn"
                  onClick={() => {
                    soundEngine.unlock();
                    setOpenTopMenu('none');
                    openAvatarActionsPanel('shortcuts');
                  }}
                  className="w-full min-h-[36px] px-2.5 rounded-xl flex items-center gap-2.5 text-xs font-medium text-[#27315A] hover:bg-[#27315A]/8 cursor-pointer transition-colors"
                >
                  <SlidersHorizontal className="w-4 h-4 shrink-0" />
                  <span>Customize Mi Buttons</span>
                </button>

                <button
                  type="button"
                  role="menuitem"
                  data-testid="menu-transcript-btn"
                  onClick={() => {
                    soundEngine.unlock();
                    setOpenTopMenu('none');
                    if (visionSnap.inspectorOpen) miFirstPersonVision.setInspectorOpen(false);
                    worldStore.setActiveDrawer(
                      activeDrawer === 'transcript' ? 'none' : 'transcript',
                    );
                  }}
                  className="w-full min-h-[36px] px-2.5 rounded-xl flex items-center gap-2.5 text-xs font-medium text-[#27315A] hover:bg-[#27315A]/8 cursor-pointer transition-colors"
                >
                  <MessageSquareText className="w-4 h-4 shrink-0" />
                  <span>Conversation Notes</span>
                </button>

                <div className="my-1 border-t border-[#27315A]/10" />

                <button
                  type="button"
                  role="menuitem"
                  data-testid="toggle-joystick-btn"
                  aria-pressed={showCameraJoystick}
                  onClick={() => {
                    soundEngine.unlock();
                    miTuneStore.updateParam('camera', 'showCameraJoystick', !showCameraJoystick);
                    setOpenTopMenu('none');
                  }}
                  className="w-full min-h-[36px] px-2.5 rounded-xl flex items-center justify-between gap-2 text-xs font-medium text-[#27315A] hover:bg-[#27315A]/8 cursor-pointer transition-colors"
                >
                  <span className="flex items-center gap-2.5">
                    <Gamepad2 className="w-4 h-4 shrink-0" />
                    <span>Joystick</span>
                  </span>
                  <span
                    className={`px-1.5 py-0.5 rounded-md text-[10px] font-sketch-mono ${
                      showCameraJoystick
                        ? 'bg-[#27315A] text-[#FAF8F3]'
                        : 'bg-[#27315A]/10 text-[#27315A]/75'
                    }`}
                  >
                    {showCameraJoystick ? 'ON' : 'OFF'}
                  </span>
                </button>

                <button
                  type="button"
                  role="menuitem"
                  data-testid="toggle-zen-btn"
                  onClick={() => {
                    soundEngine.unlock();
                    setOpenTopMenu('none');
                    worldStore.setZenMode(true);
                  }}
                  className="w-full min-h-[36px] px-2.5 rounded-xl flex items-center gap-2.5 text-xs font-medium text-[#27315A] hover:bg-[#27315A]/8 cursor-pointer transition-colors"
                >
                  <EyeOff className="w-4 h-4 shrink-0" />
                  <span>Photo / Zen View</span>
                </button>
              </div>
            )}
          </div>
        </header>
      )}

      {/* Top-Right Live Gaze / Focus Pill (Legacy HUD mode) */}
      {!drawMode && openTopMenu === 'none' && activeDrawer === 'none' && !visionSnap.inspectorOpen && (
        <button
          type="button"
          data-testid="gaze-focus-hud"
          aria-label={`Mi is ${liveGaze.verb} ${liveGaze.label}. Tap to open Mind's Eye POV.`}
          title="Tap to open Mind's Eye (first-person POV)"
          onClick={() => {
            soundEngine.unlock();
            miFirstPersonVision.setActiveTab('vision');
            miFirstPersonVision.setInspectorOpen(true);
          }}
          className="fixed top-[60px] right-3 z-20 flex items-center gap-2 px-3 py-1.5 rounded-xl frosted-paper-btn max-w-[216px] text-[#27315A] cursor-pointer"
        >
          <Eye className="w-3.5 h-3.5 shrink-0 text-[#3c4080]" />
          <div className="min-w-0 flex flex-col text-left leading-tight">
            <span className="text-[8.5px] font-sketch-mono uppercase tracking-[0.08em] text-[#5e6480]">
              {liveGaze.verb}
            </span>
            <span
              data-testid="gaze-focus-hud-label"
              className="text-[11px] font-sketch-mono font-semibold lowercase truncate"
            >
              {liveGaze.label}
            </span>
          </div>
        </button>
      )}

      {/* Borderless translucent paper whisper strip for user's spoken line */}
      {userSubtitle && !drawMode && (
        <div
          data-testid="user-subtitle"
          className="fixed top-[60px] left-1/2 -translate-x-1/2 z-20 pointer-events-none max-w-[84vw] sm:max-w-md px-4 py-1.5 rounded-full frosted-paper-pill animate-whisper-fade"
        >
          <p className="font-sketch-mono text-[12px] leading-snug text-[#242329] text-center truncate">
            {userSubtitle}
          </p>
        </div>
      )}

      {/* Tin Mailbox Postcard Card when user clicks the 3D mailbox */}
      {mailboxOpen && !selectedProp && !drawMode && activeDrawer === 'none' && (
        <aside
          aria-label="Tin mailbox letters"
          data-testid="mailbox-card"
          className="fixed top-[64px] left-3 z-20 w-[min(312px,calc(100vw-24px))] rounded-xl ink-paper p-3.5 space-y-2.5 animate-whisper-fade"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-xs font-sketch-mono font-medium text-[#242329]">
              <Mail className="w-3.5 h-3.5 text-[#313466]" />
              <span>tin mailbox · {mailboxLetters.length}</span>
            </div>
            <button
              type="button"
              aria-label="Close mailbox"
              onClick={() => worldStore.checkMailbox()}
              className="p-1.5 rounded-lg hover:bg-[#e5e2da] cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="space-y-1.5 max-h-32 overflow-y-auto sketch-scroll">
            {mailboxLetters.slice(-3).map((letter, idx) => (
              <p
                key={`letter_${idx}`}
                className="px-2.5 py-2 rounded-lg bg-white border border-[#242329]/25 font-sketch-mono text-[11px] leading-snug text-[#242329]"
              >
                {letter}
              </p>
            ))}
          </div>
          <form onSubmit={handleSendLetter} className="flex items-center gap-1.5">
            <input
              type="text"
              value={letterDraft}
              onChange={(e) => setLetterDraft(e.target.value)}
              placeholder="slip a small note inside..."
              aria-label="Leave a note in Mi's mailbox"
              maxLength={120}
              className="flex-1 min-w-0 px-2.5 py-1.5 rounded-lg bg-white border border-[#242329]/45 font-sketch-mono text-[11px] text-[#242329] placeholder:text-[#7c7985] focus:outline-none"
            />
            <button
              type="submit"
              aria-label="Drop note in mailbox"
              disabled={!letterDraft.trim()}
              className="min-h-[34px] min-w-[34px] rounded-lg ink-btn-active flex items-center justify-center disabled:opacity-40 cursor-pointer"
            >
              <Send className="w-3.5 h-3.5" />
            </button>
          </form>
        </aside>
      )}

      {/* Mini transcript popover */}
      {activeDrawer === 'transcript' && (
        <aside
          aria-label="Recent conversation"
          className="fixed top-16 right-3 z-30 w-[min(332px,calc(100vw-24px))] max-h-[54vh] flex flex-col rounded-xl ink-paper overflow-hidden animate-whisper-fade"
        >
          <div className="flex items-center justify-between px-4 py-3 border-b border-[#242329]/18">
            <span className="font-sketch-mono text-xs font-medium text-[#242329]">
              quiet log
            </span>
            <button
              type="button"
              aria-label="Close transcript"
              onClick={() => worldStore.setActiveDrawer('none')}
              className="p-1.5 rounded-lg hover:bg-[#e5e2da] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          <div className="p-3.5 space-y-2.5 overflow-y-auto sketch-scroll font-sketch-mono text-xs">
            {transcript.length === 0 ? (
              <p className="text-[#6c6a74] italic">
                still quiet. poke mi, wind the music box, or say hello.
              </p>
            ) : (
              transcript.slice(-20).map((item, idx, arr) => {
                const tierLabel =
                  item.sourceLabel ||
                  (item.tier === 'mi_brain'
                    ? 'mi brain'
                    : item.tier === 'cloud_llm'
                      ? 'cloud llm'
                      : null);
                const isStageEvent = item.role === 'event';
                const canStar =
                  item.role === 'companion' || (isStageEvent && Boolean(item.captureId));
                const effectiveCaptureId = item.captureId || localCaptureIds[item.id];
                const isStarred = Boolean(
                  effectiveCaptureId && distillation.starredIds.includes(effectiveCaptureId),
                );
                const displayStageText = isStageEvent
                  ? item.text.replace(/^\*+|\*+$/g, '').trim()
                  : item.text;

                const handleToggleStar = () => {
                  if (effectiveCaptureId) {
                    void miDistillationStore.toggleStarCapture(effectiveCaptureId);
                    return;
                  }
                  // Legacy transcript entry without a staged captureId: build a compact turn on demand
                  let prevUser = 'hi';
                  for (let k = idx - 1; k >= 0; k--) {
                    if (arr[k].role === 'user') {
                      prevUser = arr[k].text;
                      break;
                    }
                  }
                  const header = formatDynamicStateHeader({
                    near: 'paper clearing',
                    mood: item.mood ?? 'curious',
                  });
                  const newId = miDistillationStore.recordCompletedTurn({
                    sourceModel: tierLabel || 'mi',
                    isCloudApi: item.tier === 'cloud_llm',
                    messages: [
                      { role: 'system', content: YUMI_STATIC_SYSTEM_PROMPT },
                      { role: 'user', content: `${header}\n${prevUser}` },
                      {
                        role: 'assistant',
                        content: formatPacketToCompactJson({
                          thought: '',
                          mood: 'curious',
                          action: 'none',
                          target: 'none',
                          memory: '',
                          reply: item.text,
                        }),
                      },
                    ],
                  });
                  setLocalCaptureIds((prev) => ({ ...prev, [item.id]: newId }));
                  void miDistillationStore.toggleStarCapture(newId);
                };

                const isCompanion = item.role === 'companion';
                return (
                  <div
                    key={item.id}
                    data-testid={
                      isCompanion
                        ? 'quiet-log-companion-row'
                        : isStageEvent
                          ? 'quiet-log-event-row'
                          : 'quiet-log-user-row'
                    }
                    className="leading-relaxed"
                  >
                    {isCompanion || isStageEvent ? (
                      <>
                        <div className="flex items-center justify-between flex-wrap gap-1">
                          <span className="text-[#6c6a74]">
                            {isCompanion ? 'mi:' : 'scene:'}
                          </span>
                          <div className="flex items-center gap-1 ml-auto">
                            {tierLabel && (
                              <span
                                data-testid={`tier-tag-${item.tier}`}
                                className="text-[10px] text-[#7c7985] whitespace-nowrap tabular-nums"
                              >
                                {tierLabel}
                                {typeof item.latencyMs === 'number'
                                  ? ` · ${item.latencyMs}ms`
                                  : ''}
                              </span>
                            )}
                            {canStar && (
                              <button
                                type="button"
                                data-testid="quiet-log-star-btn"
                                aria-label={
                                  isStarred
                                    ? 'Unstar Mi reply from training captures'
                                    : 'Star Mi reply for training dataset'
                                }
                                aria-pressed={isStarred}
                                onClick={handleToggleStar}
                                title={
                                  isStarred
                                    ? 'Saved to distillation dataset'
                                    : 'Star as gold turn'
                                }
                                className={`px-1 rounded text-[13px] leading-none transition-colors cursor-pointer ${
                                  isStarred
                                    ? 'text-[#b57c1a]'
                                    : 'text-[#9c98a3] hover:text-[#313466]'
                                }`}
                              >
                                {isStarred ? '★' : '☆'}
                              </button>
                            )}
                          </div>
                        </div>
                        {isStageEvent ? (
                          <div
                            data-testid="quiet-log-stage-line"
                            className="w-full block mt-1 whitespace-pre-wrap break-words text-[#6c6a74] italic"
                          >
                            {displayStageText}
                          </div>
                        ) : (
                          <div
                            data-testid="quiet-log-companion-text"
                            className="w-full block mt-1 whitespace-pre-wrap break-words text-[#242329] font-medium"
                          >
                            {item.text}
                          </div>
                        )}
                      </>
                    ) : (
                      <div className="w-full whitespace-pre-wrap break-words">
                        <span className="text-[#6c6a74] mr-1.5">you:</span>
                        <span className="text-[#4e4c56]">{item.text}</span>
                      </div>
                    )}
                    {item.actionSummary && (
                      <div className="text-[10px] text-[#7c7985] mt-1 truncate">
                        ↳ {item.actionSummary}
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </aside>
      )}

      {/* Selected Prop Context Bar */}
      {selectedProp && !drawMode && activeDrawer === 'none' && (
        <div className="fixed top-16 left-3 z-20 flex items-center gap-2 px-3 py-2 rounded-xl ink-card max-w-[calc(100vw-24px)] animate-whisper-fade">
          <div className="flex flex-col min-w-0 pr-1">
            <span className="font-sketch-mono text-xs font-medium text-[#242329] truncate max-w-[148px]">
              {selectedProp.name}
              {selectedProp.kind === 'dice' && selectedProp.diceValue
                ? ` · ${selectedProp.diceValue}`
                : ''}
            </span>
            <span className="font-sketch-mono text-[10px] text-[#6c6a74] whitespace-nowrap">
              tap to use · drag to move
            </span>
          </div>
          <button
            type="button"
            aria-label={`Ask Mi about ${selectedProp.name}`}
            onClick={() => {
              soundEngine.unlock();
              actionRunner.handleTurn(
                `look at the ${selectedProp.name}${
                  selectedProp.diceValue
                    ? ` (it rolled ${selectedProp.diceValue})`
                    : ''
                }`,
              );
              worldStore.selectProp(null);
            }}
            className="min-h-[34px] px-2.5 py-1 text-[11px] font-sketch-mono rounded-lg ink-btn-sage flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Sparkles className="w-3 h-3" />
            <span>show mi</span>
          </button>
          <button
            type="button"
            aria-label={`Remove ${selectedProp.name}`}
            onClick={() => worldStore.removeProp(selectedProp.id)}
            className="p-1.5 rounded-lg hover:bg-[#e5e2da] text-[#6c6a74] hover:text-[#242329] cursor-pointer"
            title="Put away prop"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            aria-label="Deselect prop"
            onClick={() => worldStore.selectProp(null)}
            className="p-1.5 rounded-lg hover:bg-[#e5e2da] cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Subtle desktop hover-target caption */}
      {hoveredLabel && !drawMode && activeDrawer === 'none' && (
        <div
          data-testid="hover-hint"
          className="hidden sm:flex fixed bottom-5 left-4 z-10 pointer-events-none px-3 py-1.5 rounded-lg bg-[#f8f7f3]/95 border border-[#242329]/35 animate-whisper-fade"
        >
          <span className="font-sketch-mono text-[11px] text-[#3a3842] whitespace-nowrap">
            {hoveredLabel}
          </span>
        </div>
      )}
    </>
  );
}
