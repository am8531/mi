import { useEffect } from 'react';
import { Eye, WifiOff } from 'lucide-react';
import { SketchbookWorld } from './scene/SketchbookWorld';
import { SpeechBubble } from './ui/SpeechBubble';
import { UserSubtitle } from './ui/UserSubtitle';
import { DrawToolbar } from './ui/DrawToolbar';
import { GiftDrawer } from './ui/GiftDrawer';
import { NotebookModal } from './ui/NotebookModal';
import { SettingsModal } from './ui/SettingsModal';
import { InputDock } from './ui/InputDock';
import { MiMindInspector } from './components/MiMindInspector';
import { idleController } from './ai/idleController';
import { miBrainRuntime } from './brain/miBrainRuntime';
import { miCortexRuntime } from './brain/miCortexRuntime';
import { miFirstPersonVision } from './brain/miFirstPersonVision';
import { soundEngine } from './audio/soundEngine';
import { useOnlineStatus } from './hooks/usePWAInstall';
import { useWorldStore, worldStore } from './store/worldStore';

export default function App() {
  const mood = useWorldStore((s) => s.mood);
  const drawMode = useWorldStore((s) => s.drawMode);
  const propCount = useWorldStore((s) => s.props.length);
  const timeOfDay = useWorldStore((s) => s.settings.timeOfDay);
  const weather = useWorldStore((s) => s.settings.weather);
  const wearHat = useWorldStore((s) => s.settings.wearHat);
  const gardenBloomLevel = useWorldStore((s) => s.gardenBloomLevel);
  const paperGrainEnabled = useWorldStore((s) => s.settings.paperGrainEnabled);
  const ambientMusic = useWorldStore((s) => s.settings.ambientMusic);
  const mailboxOpen = useWorldStore((s) => s.mailboxOpen);
  const zenMode = useWorldStore((s) => s.zenMode);
  const isOnline = useOnlineStatus();

  useEffect(() => {
    idleController.start();
    if (import.meta.env.DEV) {
      (window as unknown as { __worldStore?: typeof worldStore }).__worldStore =
        worldStore;
      (
        window as unknown as { __miBrainRuntime?: typeof miBrainRuntime }
      ).__miBrainRuntime = miBrainRuntime;
      (
        window as unknown as { __miCortexRuntime?: typeof miCortexRuntime }
      ).__miCortexRuntime = miCortexRuntime;
    }
    const unlockAudio = () => soundEngine.unlock();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        const st = worldStore.getState();
        if (st.zenMode) {
          worldStore.setZenMode(false);
        } else if (st.activeDrawer !== 'none') {
          worldStore.setActiveDrawer('none');
        } else if (miFirstPersonVision.getSnapshot().inspectorOpen) {
          miFirstPersonVision.setInspectorOpen(false);
        }
        return;
      }
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.isContentEditable)
      ) {
        return;
      }
      if (e.key === 'h' || e.key === 'H') {
        const st = worldStore.getState();
        if (!st.drawMode && st.activeDrawer === 'none') {
          worldStore.setZenMode(!st.zenMode);
        }
      }
    };
    window.addEventListener('pointerdown', unlockAudio, { once: true });
    window.addEventListener('keydown', unlockAudio, { once: true });
    window.addEventListener('keydown', onKeyDown);
    return () => {
      idleController.stop();
      window.removeEventListener('pointerdown', unlockAudio);
      window.removeEventListener('keydown', unlockAudio);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  return (
    <main
      className="relative w-full h-full overflow-hidden bg-[#f8f7f3]"
      data-mood={mood}
      data-draw-mode={drawMode ? 'on' : 'off'}
      data-prop-count={propCount}
      data-time-of-day={timeOfDay}
      data-weather={weather}
      data-hat={wearHat ? 'on' : 'off'}
      data-bloom={gardenBloomLevel}
      data-ambient-music={ambientMusic ? 'on' : 'off'}
      data-mailbox-open={mailboxOpen ? 'on' : 'off'}
      data-zen={zenMode ? 'on' : 'off'}
      data-online={isOnline ? 'on' : 'off'}
    >
      {/* Full-viewport 3D floating sketchbook world */}
      <SketchbookWorld />

      {/* Subtle animated paper-grain texture overlay */}
      {paperGrainEnabled && (
        <div className="paper-grain-overlay" aria-hidden="true" />
      )}

      {/* Non-intrusive Offline Banner when network is disconnected */}
      {!isOnline && (
        <div
          role="status"
          data-testid="offline-banner"
          className="fixed bottom-20 left-3 z-20 flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#242329] text-[#f8f7f3] font-sketch-mono text-[11px] shadow-md max-w-[calc(100vw-24px)]"
        >
          <WifiOff className="w-3.5 h-3.5 shrink-0" />
          <span className="truncate">
            Offline — Mi’s neural brain is active; Gemini chat reconnects when online.
          </span>
        </div>
      )}

      {/* Minimalist tactile editorial UI overlays (hidden cleanly in Zen / Photo Mode) */}
      {!zenMode ? (
        <>
          <SpeechBubble />
          <UserSubtitle />
          {!drawMode && <MiMindInspector />}
          <DrawToolbar />
          <GiftDrawer />
          <NotebookModal />
          <SettingsModal />
          <InputDock />
        </>
      ) : (
        <button
          type="button"
          aria-label="Exit Zen photo mode"
          data-testid="exit-zen-btn"
          onClick={() => worldStore.setZenMode(false)}
          className="fixed top-3 right-3 z-20 min-h-[44px] px-3 flex items-center gap-1.5 rounded-xl ink-btn text-xs font-medium whitespace-nowrap cursor-pointer"
          title="Show interface (H)"
        >
          <Eye className="w-4 h-4 shrink-0" />
          <span>Show UI</span>
        </button>
      )}
    </main>
  );
}
