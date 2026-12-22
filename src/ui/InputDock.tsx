import { useEffect, useRef, useState, type FormEvent } from 'react';
import {
  ArrowUp,
  Armchair,
  BookOpen,
  Camera,
  Check,
  Gift,
  Grid3X3,
  Hand,
  Heart,
  PenTool,
  SlidersHorizontal,
  Sparkles,
  Tag,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import { worldStore, useWorldStore } from '../store/worldStore';
import { actionRunner } from '../ai/actionRunner';
import { soundEngine } from '../audio/soundEngine';
import { LANDMARKS } from '../utils/navigation';
import { miCortexRuntime } from '../brain/miCortexRuntime';
import { miFirstPersonVision } from '../brain/miFirstPersonVision';
import {
  QUICK_TEACH_CHIP_TTL_MS,
  isQuickTeachChipVisible,
} from '../brain/observatoryMath';
import {
  EARS_INTENTS,
  EARS_INTENT_LABELS,
  type EarsIntentId,
} from '../brain/miEarsBrain';
import { miAgencyEngine, useAgencySnapshot } from '../brain/miAgencyEngine';
import { miAutonomousLife } from '../brain/miAutonomousLife';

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

/**
 * Full-bleed translucent warm frosted-paper bottom Dock:
 * - Zero permanently pinned Teach box above the chat bar (reclaims 35%+ viewport height)
 * - Subtle dismissible 8-second quick-teach chip appearing ONLY right after finishing a drawing
 * - Floating frosted-paper "say something..." input bar + 5-button pill dock
 */
export function InputDock() {
  const [text, setText] = useState('');
  const [teachMenuOpen, setTeachMenuOpen] = useState(false);
  const [teachIntent, setTeachIntent] = useState<EarsIntentId>('landmark_lamp');
  const [quickTeachOpen, setQuickTeachOpen] = useState(false);
  const [quickTeachDraft, setQuickTeachDraft] = useState('');
  const [drawingFinishedAt, setDrawingFinishedAt] = useState<number | null>(null);
  const [quickTeachDismissedAt, setQuickTeachDismissedAt] = useState<number | null>(null);
  const [nowTick, setNowTick] = useState<number>(() => Date.now());

  const drawMode = useWorldStore((s) => s.drawMode);
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  const cameraFocus = useWorldStore((s) => s.cameraFocus);
  const muted = useWorldStore((s) => s.settings.muted);
  const isThinking = useWorldStore((s) => s.isThinking);
  const isChatBusy = useWorldStore((s) => s.isChatBusy);
  const isTurnActive = isThinking || isChatBusy;
  const statusError = useWorldStore((s) => s.statusError);
  const localFeedback = useWorldStore((s) => s.lastLocalRouteFeedback);
  const doodlePrompt = useWorldStore((s) => s.doodleTeachPrompt);
  const floorDataUrl = useWorldStore((s) => s.floorDataUrl);
  const easelDataUrl = useWorldStore((s) => s.easelDataUrl);
  const lastActiveCanvas = useWorldStore((s) => s.lastActiveCanvas);
  const agency = useAgencySnapshot();

  const prevDrawModeRef = useRef(drawMode);
  const prevPromptRef = useRef(doodlePrompt);

  const resolvedTeachCanvas: 'easel' | 'floor' =
    lastActiveCanvas === 'easel' && easelDataUrl
      ? 'easel'
      : floorDataUrl
        ? 'floor'
        : easelDataUrl
          ? 'easel'
          : doodlePrompt?.canvas ?? 'floor';

  // Detect finishing a drawing (Draw Mode exit with a sketch, or freshly detected sketch)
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

  // Auto-expire the 8-second quick-teach chip unless the user opened the inline input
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
    (quickTeachOpen || isQuickTeachChipVisible(drawingFinishedAt, quickTeachDismissedAt, nowTick));

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = text.trim();
    if (!trimmed || isTurnActive) return;
    soundEngine.unlock();
    setText('');
    if (drawMode) {
      worldStore.setDrawMode(false);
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

  const showHugOfferPrompt =
    Boolean(agency.pendingHugOffer) &&
    !drawMode &&
    activeDrawer === 'none' &&
    !statusError;

  return (
    <div className="fixed bottom-3 sm:bottom-5 left-1/2 -translate-x-1/2 z-20 w-[min(452px,calc(100vw-24px))] flex flex-col gap-2 pointer-events-auto">
      {/* Subtle 8-second Sketchbook Hug Offer Prompt when Mi asks for a hug */}
      {showHugOfferPrompt && agency.pendingHugOffer && (
        <div
          role="dialog"
          aria-label="Mi is asking for a hug"
          data-testid="mi-hug-offer-prompt"
          className="self-center max-w-full px-3 sm:px-3.5 py-2 rounded-2xl bg-[#fffdf8]/95 backdrop-blur-md border-[1.5px] border-[#1E2442]/75 shadow-[0_10px_26px_rgba(30,36,66,0.18)] flex flex-wrap items-center justify-center gap-x-2.5 gap-y-1.5 animate-whisper-fade"
        >
          <div className="flex items-center gap-1.5 min-w-0 max-w-full">
            <Heart className="w-3.5 h-3.5 text-[#b84c65] fill-[#b84c65]/25 shrink-0" />
            <span className="font-sketch-mono text-[11px] text-[#1E2442] truncate max-w-[230px] sm:max-w-[245px]">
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
              className="px-2.5 py-1 rounded-full bg-[#f4f0e6] hover:bg-[#eae3d3] text-[#1E2442] border border-[#1E2442]/30 font-sketch-mono text-[10.5px] font-medium whitespace-nowrap transition-colors cursor-pointer"
            >
              Not Now
            </button>
          </div>
        </div>
      )}
      {statusError && (
        <div
          role="alert"
          data-testid="connection-error-banner"
          className="px-3.5 py-2.5 rounded-2xl frosted-paper-surface text-[#242329] flex items-start gap-2 animate-whisper-fade"
        >
          <p className="flex-1 min-w-0 font-sketch-mono text-[11px] leading-snug text-[#5a2f52] break-words">
            {statusError}
          </p>
          <button
            type="button"
            onClick={() => worldStore.setActiveDrawer('settings')}
            className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#27315A]/8 text-[10px] font-sketch-mono text-[#27315A] hover:bg-[#27315A]/15 cursor-pointer"
          >
            <SlidersHorizontal className="w-3 h-3" />
            <span>Fix</span>
          </button>
          <button
            type="button"
            aria-label="Dismiss error"
            onClick={() => worldStore.setStatusError(null)}
            className="shrink-0 p-1 rounded-full hover:bg-[#27315A]/10 cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Non-intrusive Local Route Feedback Chip */}
      {localFeedback && activeDrawer === 'none' && !statusError && (
        <div
          data-testid="local-route-feedback-chip"
          className="px-3 py-1.5 rounded-2xl frosted-paper-pill flex flex-col gap-1.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-1.5 font-sketch-mono text-[10px] text-[#43414c]">
            <span className="truncate">
              <strong className="text-[#27315A]">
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
                className="px-2 py-0.5 rounded-full bg-[#27315A]/8 hover:bg-[#27315A]/14 text-[#242329] cursor-pointer"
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
                className="px-2 py-0.5 rounded-full bg-[#27315A]/8 hover:bg-[#27315A]/14 text-[#27315A] cursor-pointer"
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
                className="p-0.5 rounded-full hover:bg-[#27315A]/10 text-[#6c6a74] cursor-pointer"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
          </div>

          {teachMenuOpen && (
            <div className="flex items-center gap-1.5 pt-1 border-t border-[#27315A]/10">
              <select
                aria-label="Choose action to teach Mi"
                value={teachIntent}
                onChange={(e) => setTeachIntent(e.target.value as EarsIntentId)}
                className="flex-1 min-w-0 px-2 py-1 rounded-lg bg-white/80 border border-[#27315A]/18 font-sketch-mono text-[10px] text-[#242329]"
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
                className="px-2.5 py-1 rounded-full bg-[#27315A] text-[#FAF8F3] font-sketch-mono text-[10px] cursor-pointer shrink-0"
              >
                Learn
              </button>
            </div>
          )}
        </div>
      )}

      {/* Subtle Dismissible 8-Second Quick-Teach Chip — ONLY right after finishing a drawing */}
      {showQuickTeachChip && (
        <div
          data-testid="quick-teach-chip"
          className="self-center max-w-full px-3 py-1.5 rounded-full frosted-paper-pill flex items-center gap-2 animate-whisper-fade"
        >
          {!quickTeachOpen ? (
            <>
              <Tag className="w-3.5 h-3.5 text-[#27315A] shrink-0" />
              <span className="text-[11px] font-medium text-[#242329] truncate">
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
                className="px-2.5 py-0.5 rounded-full bg-[#27315A] text-[#FAF8F3] text-[10.5px] font-medium whitespace-nowrap cursor-pointer"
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
                className="text-[10.5px] text-[#27315A]/75 hover:text-[#27315A] underline underline-offset-2 whitespace-nowrap cursor-pointer"
              >
                Vision
              </button>
              <button
                type="button"
                aria-label="Dismiss quick teach prompt"
                onClick={() => setQuickTeachDismissedAt(Date.now())}
                className="p-0.5 rounded-full text-[#27315A]/60 hover:bg-[#27315A]/10 cursor-pointer"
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
                className="w-40 sm:w-48 bg-transparent text-xs text-[#242329] placeholder:text-[#27315A]/45 focus:outline-none"
              />
              <button
                type="submit"
                disabled={!quickTeachDraft.trim()}
                className="px-2.5 py-0.5 rounded-full bg-[#27315A] text-[#FAF8F3] text-[10.5px] font-medium disabled:opacity-40 cursor-pointer"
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
                className="p-0.5 rounded-full text-[#27315A]/60 hover:bg-[#27315A]/10 cursor-pointer"
              >
                <X className="w-3 h-3" />
              </button>
            </form>
          )}
        </div>
      )}

      {/* Subtle desktop quick actions */}
      {!drawMode && activeDrawer === 'none' && !statusError && (
        <div className="hidden sm:flex items-center justify-center gap-1.5">
          <button
            type="button"
            data-testid="quick-pat-btn"
            onClick={() => {
              soundEngine.unlock();
              worldStore.triggerMiPoke();
            }}
            className="px-2.5 py-1 rounded-full frosted-paper-btn flex items-center gap-1 text-[11px] font-sketch-mono whitespace-nowrap cursor-pointer"
          >
            <Hand className="w-3 h-3 text-[#7D426C]" />
            <span>poke</span>
          </button>
          <button
            type="button"
            data-testid="quick-bench-btn"
            onClick={() => {
              soundEngine.unlock();
              worldStore.commandWalkTo(LANDMARKS.benchSeat.x, LANDMARKS.benchSeat.z, true);
            }}
            className="px-2.5 py-1 rounded-full frosted-paper-btn flex items-center gap-1 text-[11px] font-sketch-mono whitespace-nowrap cursor-pointer"
          >
            <Armchair className="w-3 h-3 text-[#27315A]" />
            <span>bench</span>
          </button>
          <button
            type="button"
            data-testid="quick-draw-me-btn"
            disabled={isTurnActive}
            onClick={() => {
              soundEngine.unlock();
              void miCortexRuntime.triggerTestSketchNow();
            }}
            className="px-2.5 py-1 rounded-full frosted-paper-btn flex items-center gap-1 text-[11px] font-sketch-mono whitespace-nowrap disabled:opacity-45 cursor-pointer"
          >
            <Sparkles className="w-3 h-3 text-[#43414c]" />
            <span>draw me</span>
          </button>
          <button
            type="button"
            data-testid="quick-ttt-btn"
            disabled={isTurnActive}
            onClick={() => {
              soundEngine.unlock();
              void miCortexRuntime.playOfflineTicTacToeTurn('floor', true);
            }}
            className="px-2.5 py-1 rounded-full frosted-paper-btn flex items-center gap-1 text-[11px] font-sketch-mono whitespace-nowrap disabled:opacity-45 cursor-pointer"
          >
            <Grid3X3 className="w-3 h-3 text-[#27315A]" />
            <span>tic-tac-toe</span>
          </button>
        </div>
      )}

      {/* Translucent warm frosted-paper chat pill */}
      {!drawMode && (
        <form
          onSubmit={handleSubmit}
          className="flex items-center gap-1.5 pl-3 pr-1.5 py-1.5 rounded-full frosted-paper-pill"
        >
          <input
            type="text"
            value={text}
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
              if (nextVal.length > text.length) {
                soundEngine.unlock();
                soundEngine.playKeyClick();
                miAutonomousLife.yieldToUser('chat_typing');
              }
              setText(nextVal);
            }}
            placeholder="say something..."
            aria-label="Say something to Mi"
            maxLength={240}
            className="flex-1 min-w-0 bg-transparent px-1.5 py-1 text-sm font-sketch-mono text-[#242329] placeholder:text-[#27315A]/45 focus:outline-none"
          />
          <button
            type="submit"
            aria-label="Send message"
            data-testid="send-chat-btn"
            disabled={!text.trim() || isTurnActive}
            className="min-h-[36px] min-w-[36px] flex items-center justify-center rounded-full bg-[#27315A] text-[#FAF8F3] hover:bg-[#1f274a] disabled:opacity-30 transition-colors shrink-0 cursor-pointer"
          >
            <ArrowUp className="w-4 h-4" />
          </button>
        </form>
      )}

      {/* Floating 5-button warm frosted-paper dock (hidden in Draw Mode to keep 80%+ canvas open) */}
      {!drawMode && (
        <nav
          aria-label="Paper world controls"
          className="flex items-center justify-between gap-1 sm:gap-1.5"
        >
          <button
            type="button"
            aria-label="Toggle Draw Mode"
            aria-pressed={drawMode}
            onClick={() => {
              soundEngine.unlock();
              worldStore.setDrawMode(!drawMode);
            }}
            className="flex-1 min-w-0 min-h-[40px] px-2 sm:px-2.5 rounded-full frosted-paper-btn flex items-center justify-center gap-1 sm:gap-1.5 text-[11px] sm:text-xs font-medium whitespace-nowrap cursor-pointer"
          >
            <PenTool className="w-3.5 h-3.5 sm:w-4 sm:h-4 shrink-0" />
            <span>Draw</span>
          </button>

          <button
            type="button"
            aria-label="Open Pocket and Toys"
            aria-expanded={activeDrawer === 'gift'}
            onClick={() => {
              soundEngine.unlock();
              worldStore.setActiveDrawer(activeDrawer === 'gift' ? 'none' : 'gift');
            }}
            className={`flex-1 min-w-0 min-h-[40px] px-2 sm:px-2.5 rounded-full frosted-paper-btn flex items-center justify-center gap-1 sm:gap-1.5 text-[11px] sm:text-xs font-medium whitespace-nowrap cursor-pointer ${
              activeDrawer === 'gift' ? 'frosted-paper-btn-active' : ''
            }`}
          >
            <Gift className="w-3.5 h-3.5 sm:w-4 sm:h-4 shrink-0" />
            <span>Pocket</span>
          </button>

          <button
            type="button"
            aria-label="Open Notebook"
            aria-expanded={activeDrawer === 'notebook'}
            onClick={() => {
              soundEngine.unlock();
              worldStore.setActiveDrawer(
                activeDrawer === 'notebook' ? 'none' : 'notebook',
              );
            }}
            className={`flex-1 min-w-0 min-h-[40px] px-2 sm:px-2.5 rounded-full frosted-paper-btn flex items-center justify-center gap-1 sm:gap-1.5 text-[11px] sm:text-xs font-medium whitespace-nowrap cursor-pointer ${
              activeDrawer === 'notebook' ? 'frosted-paper-btn-active' : ''
            }`}
          >
            <BookOpen className="w-3.5 h-3.5 sm:w-4 sm:h-4 shrink-0" />
            <span>Notes</span>
          </button>

          <button
            type="button"
            data-testid="camera-focus-btn"
            aria-label={`Cycle Camera Focus (current: ${CAMERA_LABELS[cameraFocus]})`}
            onClick={() => {
              soundEngine.unlock();
              worldStore.cycleCameraFocus();
            }}
            className={`min-h-[40px] px-2.5 rounded-full frosted-paper-btn flex items-center justify-center gap-1 text-[11px] sm:text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer ${
              cameraFocus === 'free' ||
              cameraFocus === 'avatar' ||
              cameraFocus === 'together' ||
              cameraFocus === 'first_person'
                ? 'frosted-paper-btn-active'
                : ''
            }`}
            title={
              cameraFocus === 'free'
                ? 'Free-roam camera active — tap to smoothly re-center'
                : 'Cycle camera focus'
            }
          >
            <Camera className="w-3.5 h-3.5 sm:w-4 sm:h-4 shrink-0" />
            <span className="font-sketch-mono text-[11px]">
              {CAMERA_LABELS[cameraFocus]}
            </span>
          </button>

          <button
            type="button"
            aria-label={muted ? 'Unmute sound' : 'Mute sound'}
            aria-pressed={muted}
            onClick={() => {
              soundEngine.unlock();
              worldStore.updateSettings({ muted: !muted });
            }}
            className="min-h-[40px] min-w-[40px] rounded-full frosted-paper-btn flex items-center justify-center shrink-0 cursor-pointer"
            title={muted ? 'Unmute audio' : 'Mute audio'}
          >
            {muted ? (
              <VolumeX className="w-4 h-4 text-[#7D426C]" />
            ) : (
              <Volume2 className="w-4 h-4" />
            )}
          </button>
        </nav>
      )}
    </div>
  );
}
