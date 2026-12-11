import { useState, type FormEvent } from 'react';
import {
  ArrowUp,
  Armchair,
  BookOpen,
  Camera,
  Check,
  ChevronDown,
  ChevronUp,
  Gift,
  Grid3X3,
  Hand,
  PenTool,
  SlidersHorizontal,
  Sparkles,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import { worldStore, useWorldStore } from '../store/worldStore';
import { actionRunner } from '../ai/actionRunner';
import { soundEngine } from '../audio/soundEngine';
import { LANDMARKS } from '../utils/navigation';
import { miCortexRuntime, useCortexSnapshot } from '../brain/miCortexRuntime';
import {
  EARS_INTENTS,
  EARS_INTENT_LABELS,
  type EarsIntentId,
} from '../brain/miEarsBrain';

const CAMERA_LABELS = {
  auto: 'Auto',
  wide: 'Wide',
  floor: 'Floor',
  easel: 'Easel',
} as const;

/**
 * Minimalist stark white paper & black-ink bottom Dock:
 * - Subtle monochrome desktop quick actions (poke, bench, sketch, tic-tac-toe)
 * - Crisp stark white rectangular input bar + black ink send button
 * - Non-truncating single-row icon toolbar: Draw, Pocket, Notes, Camera Focus, Mute
 */
export function InputDock() {
  const [text, setText] = useState('');
  const [teachMenuOpen, setTeachMenuOpen] = useState(false);
  const [teachIntent, setTeachIntent] = useState<EarsIntentId>('landmark_lamp');
  const [doodleLabelDraft, setDoodleLabelDraft] = useState('');
  const [teachCollapsed, setTeachCollapsed] = useState(false);
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeCanvas = useWorldStore((s) => s.activeCanvas);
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
  const cortex = useCortexSnapshot();
  const hasEaselDrawing = Boolean(easelDataUrl);
  const hasGroundDrawing = Boolean(floorDataUrl);
  const hasBothDrawings = hasEaselDrawing && hasGroundDrawing;
  const hasAnyDrawing = Boolean(hasGroundDrawing || hasEaselDrawing || doodlePrompt);
  const resolvedTeachCanvas: 'easel' | 'floor' = hasBothDrawings
    ? lastActiveCanvas === 'easel'
      ? 'easel'
      : 'floor'
    : hasEaselDrawing
      ? 'easel'
      : hasGroundDrawing
        ? 'floor'
        : doodlePrompt?.canvas ?? (lastActiveCanvas === 'easel' ? 'easel' : 'floor');
  const teachCanvasLabel = resolvedTeachCanvas === 'easel' ? 'Easel' : 'Ground';
  const recentTaughtLabels = cortex.visionTaughtDoodles.slice(0, 4).map((d) => d.label);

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

  return (
    <div className="fixed bottom-3 sm:bottom-5 left-1/2 -translate-x-1/2 z-20 w-[min(452px,calc(100vw-24px))] flex flex-col gap-2 pointer-events-auto">
      {statusError && (
        <div
          role="alert"
          data-testid="connection-error-banner"
          className="px-3.5 py-2.5 rounded-xl bg-white border-[1.5px] border-[#242329] text-[#242329] flex items-start gap-2 shadow-[0_4px_14px_rgba(36,35,41,0.12)] animate-whisper-fade"
        >
          <p className="flex-1 min-w-0 font-sketch-mono text-[11px] leading-snug text-[#5a2f52] break-words">
            {statusError}
          </p>
          <button
            type="button"
            onClick={() => worldStore.setActiveDrawer('settings')}
            className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#f8f7f3] border border-[#242329]/45 text-[10px] font-sketch-mono hover:bg-[#e5e2da] cursor-pointer"
          >
            <SlidersHorizontal className="w-3 h-3" />
            <span>Fix</span>
          </button>
          <button
            type="button"
            aria-label="Dismiss error"
            onClick={() => worldStore.setStatusError(null)}
            className="shrink-0 p-1 rounded-lg hover:bg-[#e5e2da] cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Non-intrusive Local Route Feedback Chip (ask Gemini instead / teach action) */}
      {localFeedback && activeDrawer === 'none' && !statusError && (
        <div
          data-testid="local-route-feedback-chip"
          className="px-2.5 py-1.5 rounded-lg bg-white/95 border border-[#242329]/30 shadow-[0_2px_10px_rgba(36,35,41,0.08)] flex flex-col gap-1.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-1.5 font-sketch-mono text-[10px] text-[#43414c]">
            <span className="truncate">
              <strong className="text-[#2e6b4e]">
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
                className="px-1.5 py-0.5 rounded bg-[#f5f3ed] border border-[#242329]/25 hover:bg-[#e5e2da] text-[#242329] cursor-pointer"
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
                className="px-1.5 py-0.5 rounded bg-[#f5f3ed] border border-[#242329]/25 hover:bg-[#e5e2da] text-[#313466] cursor-pointer"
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
                className="p-0.5 rounded hover:bg-[#e5e2da] text-[#6c6a74] cursor-pointer"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
          </div>

          {teachMenuOpen && (
            <div className="flex items-center gap-1.5 pt-1 border-t border-[#242329]/12">
              <select
                aria-label="Choose action to teach Mi"
                value={teachIntent}
                onChange={(e) => setTeachIntent(e.target.value as EarsIntentId)}
                className="flex-1 min-w-0 px-1.5 py-1 rounded bg-[#f8f7f3] border border-[#242329]/30 font-sketch-mono text-[10px] text-[#242329]"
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
                className="px-2 py-1 rounded bg-[#242329] text-white font-sketch-mono text-[10px] hover:bg-[#313466] cursor-pointer shrink-0"
              >
                Learn
              </button>
            </div>
          )}
        </div>
      )}

      {/* Permanent Always-Available "Teach Mi" Pill Bar whenever ANY drawing exists (NEVER hidden by confidence!) */}
      {hasAnyDrawing && activeDrawer === 'none' && !statusError && (
        <div
          data-testid="teach-mi-doodle-pill"
          className="px-2.5 py-1.5 rounded-lg bg-white/95 border-[1.5px] border-[#242329]/45 shadow-[0_3px_12px_rgba(36,35,41,0.1)] flex flex-col gap-1.5"
        >
          <div className="flex items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5 min-w-0 font-sketch-mono text-[10px]">
              {hasBothDrawings ? (
                <button
                  type="button"
                  data-testid="teach-canvas-tag"
                  aria-label={`Teaching ${teachCanvasLabel} drawing — tap to switch`}
                  title="Switch between Easel and Ground drawing"
                  onClick={() => {
                    soundEngine.unlock();
                    worldStore.setLastActiveCanvas(
                      resolvedTeachCanvas === 'easel' ? 'ground' : 'easel',
                    );
                  }}
                  className="px-1.5 py-0.5 rounded bg-[#ebe8ff] border border-[#313466]/40 text-[#313466] hover:bg-[#ded9fb] font-sketch-mono text-[9.5px] font-semibold shrink-0 cursor-pointer"
                >
                  {teachCanvasLabel} ⇄
                </button>
              ) : (
                <span
                  data-testid="teach-canvas-tag"
                  className="px-1.5 py-0.5 rounded bg-[#f3f1ea] border border-[#242329]/25 text-[#43414c] font-sketch-mono text-[9.5px] font-semibold shrink-0"
                >
                  {teachCanvasLabel}
                </span>
              )}
              <span className="text-[#313466] font-semibold truncate">
                {doodlePrompt?.guess && doodlePrompt.canvas === resolvedTeachCanvas
                  ? `Mi thinks: ${doodlePrompt.guess} (${Math.round(doodlePrompt.confidence * 100)}%)`
                  : `Teach Mi`}
              </span>
              {doodlePrompt?.guess && doodlePrompt.canvas === resolvedTeachCanvas && (
                <button
                  type="button"
                  data-testid="teach-mi-confirm-yes-btn"
                  onClick={() => {
                    soundEngine.unlock();
                    miCortexRuntime.confirmCurrentDoodleGuess();
                  }}
                  className="px-1.5 py-0.5 rounded bg-[#e8f4ec] border border-[#265c3e]/35 text-[#265c3e] hover:bg-[#d7ecde] font-sketch-mono text-[10px] inline-flex items-center gap-0.5 shrink-0 cursor-pointer"
                >
                  <Check className="w-2.5 h-2.5" />
                  <span>Yes</span>
                </button>
              )}
            </div>
            <button
              type="button"
              data-testid="teach-mi-collapse-toggle"
              aria-expanded={!teachCollapsed}
              onClick={() => setTeachCollapsed((v) => !v)}
              className="px-1.5 py-0.5 rounded hover:bg-[#e5e2da] text-[#43414c] font-sketch-mono text-[10px] inline-flex items-center gap-0.5 shrink-0 cursor-pointer"
            >
              <span>Teach</span>
              {teachCollapsed ? (
                <ChevronUp className="w-3 h-3" />
              ) : (
                <ChevronDown className="w-3 h-3" />
              )}
            </button>
          </div>

          {!teachCollapsed && (
            <>
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const label = doodleLabelDraft.trim();
                  if (!label) return;
                  soundEngine.unlock();
                  void miCortexRuntime.teachCurrentCanvasByLabel(label, resolvedTeachCanvas);
                  setDoodleLabelDraft('');
                }}
                className="flex items-center gap-1.5"
              >
                <input
                  type="text"
                  data-testid="teach-mi-label-input"
                  value={doodleLabelDraft}
                  onChange={(e) => setDoodleLabelDraft(e.target.value)}
                  placeholder={`Teach Mi (${teachCanvasLabel.toLowerCase()})...`}
                  aria-label="Teach Mi what this is"
                  maxLength={28}
                  className="flex-1 min-w-0 px-2 py-1 rounded bg-[#f8f7f3] border border-[#242329]/30 font-sketch-mono text-[11px] text-[#242329] placeholder:text-[#86838f] focus:outline-none"
                />
                <button
                  type="submit"
                  data-testid="teach-mi-submit-btn"
                  disabled={!doodleLabelDraft.trim()}
                  className="px-2.5 py-1 rounded bg-[#242329] text-white font-sketch-mono text-[10px] font-semibold hover:bg-[#313466] disabled:opacity-35 cursor-pointer shrink-0"
                >
                  Teach
                </button>
              </form>

              {recentTaughtLabels.length > 0 && (
                <div className="flex items-center gap-1 flex-wrap">
                  <span className="font-sketch-mono text-[9px] text-[#6c6a74]">
                    recent:
                  </span>
                  {recentTaughtLabels.map((lbl) => (
                    <button
                      key={lbl}
                      type="button"
                      onClick={() => {
                        soundEngine.unlock();
                        void miCortexRuntime.teachCurrentCanvasByLabel(lbl, resolvedTeachCanvas);
                      }}
                      className="px-1.5 py-0.5 rounded bg-[#f5f3ed] border border-[#242329]/20 hover:bg-[#e5e2da] font-sketch-mono text-[9px] text-[#242329] cursor-pointer"
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* Subtle monochrome desktop quick actions */}
      {!drawMode && activeDrawer === 'none' && !statusError && (
        <div className="hidden sm:flex items-center justify-center gap-1.5">
          <button
            type="button"
            data-testid="quick-pat-btn"
            onClick={() => {
              soundEngine.unlock();
              worldStore.petPip();
            }}
            className="px-2.5 py-1 rounded-lg ink-chip flex items-center gap-1 text-[11px] font-sketch-mono whitespace-nowrap cursor-pointer"
          >
            <Hand className="w-3 h-3 text-[#5a2f52]" />
            <span>poke</span>
          </button>
          <button
            type="button"
            data-testid="quick-bench-btn"
            onClick={() => {
              soundEngine.unlock();
              worldStore.commandWalkTo(LANDMARKS.benchSeat.x, LANDMARKS.benchSeat.z, true);
            }}
            className="px-2.5 py-1 rounded-lg ink-chip flex items-center gap-1 text-[11px] font-sketch-mono whitespace-nowrap cursor-pointer"
          >
            <Armchair className="w-3 h-3 text-[#313466]" />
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
            className="px-2.5 py-1 rounded-lg ink-chip flex items-center gap-1 text-[11px] font-sketch-mono whitespace-nowrap disabled:opacity-45 cursor-pointer"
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
            className="px-2.5 py-1 rounded-lg ink-chip flex items-center gap-1 text-[11px] font-sketch-mono whitespace-nowrap disabled:opacity-45 cursor-pointer"
          >
            <Grid3X3 className="w-3 h-3 text-[#313466]" />
            <span>tic-tac-toe</span>
          </button>
        </div>
      )}

      {/* Stark white paper rectangular input bar with crisp black ink border */}
      <form
        onSubmit={handleSubmit}
        className="flex items-center gap-1.5 px-2 py-1.5 rounded-md bg-white border-[1.5px] border-[#242329] shadow-[0_2px_0_rgba(36,35,41,0.08)]"
      >
        <input
          type="text"
          value={text}
          onChange={(e) => {
            const nextVal = e.target.value;
            if (nextVal.length > text.length) {
              soundEngine.unlock();
              soundEngine.playKeyClick();
            }
            setText(nextVal);
          }}
          placeholder="say something..."
          aria-label="Say something to Mi"
          maxLength={240}
          className="flex-1 min-w-0 bg-transparent px-2 py-1.5 text-sm font-sketch-mono text-[#242329] placeholder:text-[#86838f] focus:outline-none"
        />
        <button
          type="submit"
          aria-label="Send message"
          data-testid="send-chat-btn"
          disabled={!text.trim() || isTurnActive}
          className="min-h-[38px] min-w-[38px] flex items-center justify-center rounded bg-[#242329] text-[#f8f7f3] hover:bg-[#313466] disabled:opacity-30 transition-colors shrink-0 cursor-pointer"
        >
          <ArrowUp className="w-4 h-4" />
        </button>
      </form>

      {/* Compact single-row monochrome toolbar */}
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
          className={`flex-1 min-w-0 min-h-[42px] px-1.5 sm:px-2.5 rounded-xl ink-btn flex items-center justify-center gap-1 sm:gap-1.5 text-[11px] sm:text-xs font-medium whitespace-nowrap cursor-pointer ${
            drawMode ? 'ink-btn-active' : ''
          }`}
        >
          <PenTool className="w-3.5 h-3.5 sm:w-4 sm:h-4 shrink-0" />
          <span>{drawMode ? 'Drawing' : 'Draw'}</span>
        </button>

        <button
          type="button"
          aria-label="Open Pocket and Toys"
          aria-expanded={activeDrawer === 'gift'}
          onClick={() => {
            soundEngine.unlock();
            worldStore.setActiveDrawer(activeDrawer === 'gift' ? 'none' : 'gift');
          }}
          className={`flex-1 min-w-0 min-h-[42px] px-1.5 sm:px-2.5 rounded-xl ink-btn flex items-center justify-center gap-1 sm:gap-1.5 text-[11px] sm:text-xs font-medium whitespace-nowrap cursor-pointer ${
            activeDrawer === 'gift' ? 'ink-btn-active' : ''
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
          className={`flex-1 min-w-0 min-h-[42px] px-1.5 sm:px-2.5 rounded-xl ink-btn flex items-center justify-center gap-1 sm:gap-1.5 text-[11px] sm:text-xs font-medium whitespace-nowrap cursor-pointer ${
            activeDrawer === 'notebook' ? 'ink-btn-active' : ''
          }`}
        >
          <BookOpen className="w-3.5 h-3.5 sm:w-4 sm:h-4 shrink-0" />
          <span>Notes</span>
        </button>

        <button
          type="button"
          aria-label={`Cycle Camera Focus (current: ${CAMERA_LABELS[cameraFocus]})`}
          onClick={() => {
            soundEngine.unlock();
            worldStore.cycleCameraFocus();
          }}
          className="min-h-[42px] px-2 sm:px-2.5 rounded-xl ink-btn flex items-center justify-center gap-1 text-[11px] sm:text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer"
          title="Cycle camera angle"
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
          className="min-h-[42px] min-w-[40px] sm:min-w-[42px] rounded-xl ink-btn flex items-center justify-center shrink-0 cursor-pointer"
          title={muted ? 'Unmute audio' : 'Mute audio'}
        >
          {muted ? (
            <VolumeX className="w-4 h-4 text-[#5a2f52]" />
          ) : (
            <Volume2 className="w-4 h-4" />
          )}
        </button>
      </nav>
    </div>
  );
}
