import { useEffect, useState, type FormEvent } from 'react';
import {
  Brain,
  CloudFog,
  CloudRain,
  EyeOff,
  Gamepad2,
  Mail,
  MessageSquareText,
  Moon,
  Music,
  Send,
  Settings,
  Sparkles,
  Sun,
  Trash2,
  UserRound,
  Wind,
  Wrench,
  X,
} from 'lucide-react';
import type { GardenWeather, TimeOfDay } from '../types';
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
import { miEmotionState } from '../brain/miEmotionState';
import { miBuiltInCortex } from '../brain/miBuiltInCortex';
import { getEffectiveButterflyCount } from '../scene/raycastVisibility';
import { setAvatarWalkModeEnabled } from './settings/AvatarCoPlayTab';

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
  const userSubtitle = useWorldStore((s) => s.userSubtitle);
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  const transcript = useWorldStore((s) => s.transcript);
  const selectedPropId = useWorldStore((s) => s.selectedPropId);
  const props = useWorldStore((s) => s.props);
  const drawMode = useWorldStore((s) => s.drawMode);
  const timeOfDay = useWorldStore((s) => s.settings.timeOfDay);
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
  const avatarPresence = useUserAvatarPresence();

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
        autonomousActivityLabel: anim.autonomousActivityLabel,
        autonomousActivityCategory: anim.autonomousActivityCategory,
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
      {/* Top-left Frosted-Paper Atmosphere & Weather switcher */}
      {!drawMode && (
        <div
          role="group"
          aria-label="Paper world atmosphere and weather"
          className="fixed top-3 left-3 z-20 flex items-center gap-0.5 sm:gap-1 p-1 rounded-full frosted-paper-pill"
        >
          <span className="hidden md:inline font-sketch-mono text-[12px] font-medium tracking-[-0.01em] text-[#27315A] pl-2.5 pr-2 border-r border-[#27315A]/15 whitespace-nowrap">
            mi
          </span>
          {TIME_OPTIONS.map((opt) => {
            const Icon = opt.icon;
            const active = timeOfDay === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                aria-label={`${opt.label} atmosphere`}
                aria-pressed={active}
                data-testid={`time-${opt.id}`}
                onClick={() => {
                  soundEngine.unlock();
                  worldStore.updateSettings({ timeOfDay: opt.id });
                  soundEngine.playWindWhoosh();
                }}
                className={`min-h-[32px] px-2 sm:px-2.5 rounded-full flex items-center justify-center gap-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#27315A] text-[#FAF8F3]'
                    : 'text-[#43414c] hover:bg-[#27315A]/8 hover:text-[#242329]'
                }`}
                title={`${opt.label} paper tone`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span className="hidden sm:inline">{opt.label}</span>
              </button>
            );
          })}
          <span className="h-4 w-px bg-[#27315A]/14 mx-0.5 hidden sm:inline-block" />
          <button
            type="button"
            aria-label={`Weather: ${WEATHER_META[weather].label} (tap to cycle)`}
            data-testid="cycle-weather-btn"
            onClick={handleCycleWeather}
            className="min-h-[32px] px-2 sm:px-2.5 rounded-full flex items-center justify-center gap-1 text-xs font-medium text-[#27315A] hover:bg-[#27315A]/8 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
            title={`Weather: ${WEATHER_META[weather].label} (click to cycle)`}
          >
            <WeatherIcon className="w-3.5 h-3.5 shrink-0" />
            <span className="hidden lg:inline">{WEATHER_META[weather].label}</span>
          </button>
        </div>
      )}

      {/* Borderless translucent paper whisper strip for user's spoken line */}
      {userSubtitle && !drawMode && (
        <div
          data-testid="user-subtitle"
          className="fixed top-[60px] md:top-3.5 left-1/2 -translate-x-1/2 z-20 pointer-events-none max-w-[84vw] sm:max-w-md px-4 py-1.5 rounded-full frosted-paper-pill animate-whisper-fade"
        >
          <p className="font-sketch-mono text-[12px] leading-snug text-[#242329] text-center truncate">
            {userSubtitle}
          </p>
        </div>
      )}

      {/* Minimal top-right Brain Observatory, Piano, Settings, Zen & Transcript controls */}
      <div
        className={`fixed top-3 right-3 z-20 items-center gap-1.5 ${
          drawMode ? 'hidden md:flex' : 'flex'
        }`}
      >
        <button
          type="button"
          aria-label="Toggle Mi's Mind Brain Observatory"
          aria-expanded={visionSnap.inspectorOpen}
          data-testid="top-observatory-btn"
          onClick={() => {
            soundEngine.unlock();
            if (activeDrawer !== 'none') worldStore.setActiveDrawer('none');
            miFirstPersonVision.toggleInspector();
          }}
          className={`min-h-[40px] min-w-[40px] flex items-center justify-center rounded-full frosted-paper-btn shrink-0 cursor-pointer ${
            visionSnap.inspectorOpen ? 'frosted-paper-btn-active' : 'text-[#27315A]'
          }`}
          title="Mi's Mind Observatory"
        >
          <Brain className="w-4 h-4" />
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
          className={`min-h-[40px] min-w-[40px] flex items-center justify-center rounded-full frosted-paper-btn shrink-0 cursor-pointer ${
            ambientMusic && !muted ? 'text-[#27315A]' : 'text-[#8c8a94]'
          }`}
          title={ambientMusic ? 'Quiet piano: On' : 'Quiet piano: Off'}
        >
          <Music className="w-4 h-4" />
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
          className={`min-h-[40px] min-w-[40px] flex items-center justify-center rounded-full frosted-paper-btn shrink-0 cursor-pointer ${
            avatarEnabled ? 'frosted-paper-btn-active' : 'text-[#27315A]'
          }`}
          title={avatarEnabled ? 'Walk With Mi: On' : 'Walk With Mi (spawn your 3D avatar)'}
        >
          <UserRound className="w-4 h-4" />
        </button>

        <button
          type="button"
          aria-label={showCameraJoystick ? 'Hide Camera Joystick' : 'Show Camera Joystick'}
          aria-pressed={showCameraJoystick}
          data-testid="toggle-joystick-btn"
          onClick={() => {
            soundEngine.unlock();
            miTuneStore.updateParam('camera', 'showCameraJoystick', !showCameraJoystick);
          }}
          className={`min-h-[40px] min-w-[40px] flex items-center justify-center rounded-full frosted-paper-btn shrink-0 cursor-pointer ${
            showCameraJoystick ? 'frosted-paper-btn-active' : 'text-[#27315A]'
          }`}
          title={showCameraJoystick ? 'Hide Camera Joystick' : 'Show Camera Joystick'}
        >
          <Gamepad2 className="w-4 h-4" />
        </button>

        <button
          type="button"
          aria-label="Enter World Edit Mode"
          aria-pressed={editMode}
          data-testid="toggle-edit-mode-btn"
          onClick={() => {
            soundEngine.unlock();
            if (visionSnap.inspectorOpen) miFirstPersonVision.setInspectorOpen(false);
            worldEditStore.toggleEditMode();
          }}
          className="min-h-[40px] px-3 flex items-center justify-center gap-1.5 rounded-full frosted-paper-btn text-xs font-medium text-[#27315A] whitespace-nowrap shrink-0 cursor-pointer"
          title="Move, rotate, scale, add, or lock ground props"
        >
          <Wrench className="w-3.5 h-3.5 shrink-0" />
          <span className="hidden sm:inline">Edit</span>
        </button>

        <button
          type="button"
          aria-label="Open Settings"
          aria-expanded={activeDrawer === 'settings'}
          data-testid="open-settings-btn"
          onClick={() => {
            soundEngine.unlock();
            if (visionSnap.inspectorOpen) miFirstPersonVision.setInspectorOpen(false);
            worldStore.setActiveDrawer(
              activeDrawer === 'settings' ? 'none' : 'settings',
            );
          }}
          className={`min-h-[40px] px-3 flex items-center justify-center gap-1.5 rounded-full frosted-paper-btn text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer ${
            activeDrawer === 'settings' ? 'frosted-paper-btn-active' : ''
          }`}
          title="Deep Control Center & Settings"
        >
          <Settings className="w-4 h-4 shrink-0" />
          <span className="hidden sm:inline">Settings</span>
        </button>

        <button
          type="button"
          aria-label="Hide interface for photo view"
          data-testid="toggle-zen-btn"
          onClick={() => {
            soundEngine.unlock();
            worldStore.setZenMode(true);
          }}
          className="hidden sm:flex min-h-[40px] min-w-[40px] items-center justify-center rounded-full frosted-paper-btn shrink-0 cursor-pointer"
          title="Clean view (H)"
        >
          <EyeOff className="w-4 h-4" />
        </button>

        <button
          type="button"
          aria-label="Toggle conversation transcript"
          aria-expanded={activeDrawer === 'transcript'}
          onClick={() => {
            soundEngine.unlock();
            if (visionSnap.inspectorOpen) miFirstPersonVision.setInspectorOpen(false);
            worldStore.setActiveDrawer(
              activeDrawer === 'transcript' ? 'none' : 'transcript',
            );
          }}
          className={`min-h-[40px] min-w-[40px] flex items-center justify-center rounded-full frosted-paper-btn shrink-0 cursor-pointer ${
            activeDrawer === 'transcript' ? 'frosted-paper-btn-active' : ''
          }`}
          title="Recent words"
        >
          <MessageSquareText className="w-4 h-4" />
        </button>
      </div>

      {/* Whisper-Soft Translucent Top Status Pill — tapping opens Mi's Mind Observatory */}
      {showAiStateCard && !drawMode && activeDrawer === 'none' && !visionSnap.inspectorOpen && (
        <button
          type="button"
          data-testid="live-ai-state-card"
          aria-expanded={visionSnap.inspectorOpen}
          aria-label={`Mi's Mind — ${statusPill.label}`}
          onClick={() => {
            soundEngine.unlock();
            miFirstPersonVision.setActiveTab('live');
            miFirstPersonVision.setInspectorOpen(true);
          }}
          title="Open Mi's Mind Observatory"
          className="fixed top-[58px] right-3 z-20 px-3 py-1.5 rounded-full frosted-paper-pill flex items-center gap-2 max-w-[min(280px,calc(100vw-24px))] hover:border-[#27315A]/30 transition-colors cursor-pointer"
        >
          <span
            className={`w-2 h-2 rounded-full bg-[#27315A] shrink-0 ${
              statusPill.active ? 'observatory-pulse-dot' : 'opacity-65'
            }`}
          />
          <span className="text-[11.5px] font-medium text-[#27315A]/90 truncate">
            {statusPill.label}
          </span>
        </button>
      )}

      {/* Tin Mailbox Postcard Card when user clicks the 3D mailbox */}
      {mailboxOpen && !selectedProp && !drawMode && activeDrawer === 'none' && (
        <aside
          aria-label="Tin mailbox letters"
          data-testid="mailbox-card"
          className="fixed top-16 left-3 z-20 w-[min(312px,calc(100vw-24px))] rounded-xl ink-paper p-3.5 space-y-2.5 animate-whisper-fade"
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

                return (
                  <div key={item.id} className="leading-relaxed">
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        {isStageEvent ? (
                          <span
                            data-testid="quiet-log-stage-line"
                            className="text-[#6c6a74] italic"
                          >
                            {displayStageText}
                          </span>
                        ) : (
                          <>
                            <span className="text-[#6c6a74] mr-1.5">
                              {item.role === 'user' ? 'you:' : 'mi:'}
                            </span>
                            <span
                              className={
                                item.role === 'user'
                                  ? 'text-[#4e4c56]'
                                  : 'text-[#242329] font-medium'
                              }
                            >
                              {item.text}
                            </span>
                          </>
                        )}
                      </div>
                      <div className="shrink-0 flex items-center gap-1 pt-0.5">
                        {(item.role === 'companion' || isStageEvent) && tierLabel && (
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
                            title={isStarred ? 'Saved to distillation dataset' : 'Star as gold turn'}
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
                    {item.actionSummary && (
                      <div className="text-[10px] text-[#7c7985] pl-7 mt-0.5 truncate">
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
