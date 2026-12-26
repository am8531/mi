import { useEffect, useRef } from 'react';
import { Eye, WifiOff } from 'lucide-react';
import { SketchbookWorld } from './scene/SketchbookWorld';
import { SpeechBubble } from './ui/SpeechBubble';
import { UserSubtitle } from './ui/UserSubtitle';
import { DrawToolbar } from './ui/DrawToolbar';
import { GiftDrawer } from './ui/GiftDrawer';
import { NotebookModal } from './ui/NotebookModal';
import { SettingsModal } from './ui/SettingsModal';
import { InputDock } from './ui/InputDock';
import { MiBrainObservatory } from './components/MiBrainObservatory';
import { WorldEditOverlay } from './components/WorldEditOverlay';
import { CameraJoystickOverlay } from './components/CameraJoystickOverlay';
import { AvatarActionOverlay } from './components/AvatarActionOverlay';
import { userAvatarState } from './character/userAvatarState';
import { useMiTuneConfig } from './config/miTuneConfig';
import { idleController } from './ai/idleController';
import { miBrainRuntime } from './brain/miBrainRuntime';
import { miCortexRuntime } from './brain/miCortexRuntime';
import { miEmotionState } from './brain/miEmotionState';
import { miFirstPersonVision, useFirstPersonVision } from './brain/miFirstPersonVision';
import { miPresence } from './brain/miPresence';
import { miBrainWorker } from './brain/miBrainWorker';
import { miAgencyEngine } from './brain/miAgencyEngine';
import { normalizeMemoryItemsToRecords } from './brain/miSemanticMemory';
import { soundEngine } from './audio/soundEngine';
import { useOnlineStatus } from './hooks/usePWAInstall';
import { useWorldStore, worldStore } from './store/worldStore';
import { useWorldEditStore, worldEditStore } from './store/worldEditStore';
import { carouselStore, useCarouselStore } from './store/carouselStore';
import { carouselYumiNet } from './brain/carouselYumiNet';
import { CarouselHud } from './ui/CarouselHud';
import { resolveSeasonAtmosphereSpec } from './scene/carouselMaterials';

interface CapacitorAppPluginLike {
  addListener?: (
    eventName: 'backButton',
    listenerFunc: (data?: { canGoBack?: boolean }) => void,
  ) => Promise<{ remove: () => Promise<void> | void }> | { remove: () => Promise<void> | void };
  exitApp?: () => Promise<void> | void;
}

function hasAnyOpenOverlay(): boolean {
  const st = worldStore.getState();
  const cs = carouselStore.getSnapshot();
  return (
    Boolean(cs.activeMailCard) ||
    cs.pineNotesOpen ||
    cs.polaroidAlbumOpen ||
    cs.creatorDrawerOpen ||
    st.zenMode ||
    st.activeDrawer !== 'none' ||
    st.drawMode ||
    worldEditStore.isEditMode() ||
    miFirstPersonVision.getSnapshot().inspectorOpen
  );
}

function closeTopOpenOverlay(): boolean {
  const cs = carouselStore.getSnapshot();
  if (cs.polaroidAlbumOpen) {
    carouselStore.setPolaroidAlbumOpen(false);
    return true;
  }
  if (cs.pineNotesOpen) {
    carouselStore.setPineNotesOpen(false);
    return true;
  }
  if (cs.activeMailCard) {
    carouselStore.openMailCard(null);
    return true;
  }
  if (cs.creatorDrawerOpen) {
    carouselStore.setCreatorDrawerOpen(false);
    return true;
  }
  const st = worldStore.getState();
  if (st.zenMode) {
    worldStore.setZenMode(false);
    return true;
  }
  if (st.activeDrawer !== 'none') {
    worldStore.setActiveDrawer('none');
    return true;
  }
  if (worldEditStore.isEditMode()) {
    worldEditStore.setEditMode(false);
    return true;
  }
  if (st.drawMode) {
    worldStore.setDrawMode(false);
    return true;
  }
  if (miFirstPersonVision.getSnapshot().inspectorOpen) {
    miFirstPersonVision.setInspectorOpen(false);
    return true;
  }
  return false;
}

export default function App() {
  const mood = useWorldStore((s) => s.mood);
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  const propCount = useWorldStore((s) => s.props.length);
  const timeOfDay = useWorldStore((s) => s.settings.timeOfDay);
  const weather = useWorldStore((s) => s.settings.weather);
  const wearHat = useWorldStore((s) => s.settings.wearHat);
  const gardenBloomLevel = useWorldStore((s) => s.gardenBloomLevel);
  const paperGrainEnabled = useWorldStore((s) => s.settings.paperGrainEnabled);
  const ambientMusic = useWorldStore((s) => s.settings.ambientMusic);
  const mailboxOpen = useWorldStore((s) => s.mailboxOpen);
  const zenMode = useWorldStore((s) => s.zenMode);
  const lastTouchInteraction = useWorldStore((s) => s.lastTouchInteraction);
  const heartBurstSeq = useWorldStore((s) => s.heartBurstSeq);
  const cameraFocus = useWorldStore((s) => s.cameraFocus);
  const avatarEnabled = useMiTuneConfig().avatar.avatarEnabled;
  const editMode = useWorldEditStore().editMode;
  const inspectorOpen = useFirstPersonVision().inspectorOpen;
  const carousel = useCarouselStore();
  const isOnline = useOnlineStatus();
  const hasOverlayGuardRef = useRef(false);

  const isCarouselHud = carousel.enabled && !carousel.showLegacyHud;
  const anyOverlayOpen =
    Boolean(carousel.activeMailCard) ||
    carousel.pineNotesOpen ||
    carousel.polaroidAlbumOpen ||
    carousel.creatorDrawerOpen ||
    zenMode ||
    activeDrawer !== 'none' ||
    drawMode ||
    editMode ||
    inspectorOpen;
  const mainBgHex = carousel.enabled
    ? resolveSeasonAtmosphereSpec(
        carousel.season,
        carousel.twilightMode,
        carousel.era === 'white_void',
      ).skyHex
    : '#f8f7f3';

  // Push a lightweight history guard state whenever an overlay opens so Android Back / browser Back
  // closes Settings, Draw, Notes, Pocket, or Inside Mi's Head before exiting the APK.
  useEffect(() => {
    if (typeof window === 'undefined' || !window.history?.pushState) return;
    if (anyOverlayOpen && !hasOverlayGuardRef.current) {
      const currentState = window.history.state as { miOverlayGuard?: boolean } | null;
      if (!currentState?.miOverlayGuard) {
        try {
          window.history.pushState({ miOverlayGuard: true }, '');
        } catch {
          /* ignore restricted history contexts */
        }
      }
      hasOverlayGuardRef.current = true;
    } else if (!anyOverlayOpen) {
      hasOverlayGuardRef.current = false;
    }
  }, [anyOverlayOpen]);

  useEffect(() => {
    idleController.start();
    miPresence.start();
    miBrainWorker.start();
    miBrainWorker.syncMemories(normalizeMemoryItemsToRecords(worldStore.getState().memories));
    if (import.meta.env.DEV) {
      (window as unknown as { __worldStore?: typeof worldStore }).__worldStore =
        worldStore;
      (
        window as unknown as { __miBrainRuntime?: typeof miBrainRuntime }
      ).__miBrainRuntime = miBrainRuntime;
      (
        window as unknown as { __miCortexRuntime?: typeof miCortexRuntime }
      ).__miCortexRuntime = miCortexRuntime;
      (
        window as unknown as { __miEmotionState?: typeof miEmotionState }
      ).__miEmotionState = miEmotionState;
      (
        window as unknown as { __userAvatarState?: typeof userAvatarState }
      ).__userAvatarState = userAvatarState;
      (
        window as unknown as { __miAgencyEngine?: typeof miAgencyEngine }
      ).__miAgencyEngine = miAgencyEngine;
      (
        window as unknown as { __miBrainWorker?: typeof miBrainWorker }
      ).__miBrainWorker = miBrainWorker;
      (
        window as unknown as { __carouselStore?: typeof carouselStore }
      ).__carouselStore = carouselStore;
      (
        window as unknown as { __carouselYumiNet?: typeof carouselYumiNet }
      ).__carouselYumiNet = carouselYumiNet;
    }
    const unlockAudio = () => soundEngine.unlock();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        closeTopOpenOverlay();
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

    const onPopState = () => {
      hasOverlayGuardRef.current = false;
      if (closeTopOpenOverlay()) {
        // If another overlay is still open underneath, arm the guard again for a second Back press
        if (hasAnyOpenOverlay() && window.history?.pushState) {
          try {
            window.history.pushState({ miOverlayGuard: true }, '');
            hasOverlayGuardRef.current = true;
          } catch {
            /* ignore */
          }
        }
      }
    };

    // Hook Capacitor Android hardware/gesture back button if present inside the APK runtime
    let capBackCleanup: (() => void) | null = null;
    const capApp = (
      window as unknown as {
        Capacitor?: { Plugins?: { App?: CapacitorAppPluginLike } };
      }
    ).Capacitor?.Plugins?.App;
    if (capApp && typeof capApp.addListener === 'function') {
      try {
        const handleOrPromise = capApp.addListener('backButton', () => {
          if (closeTopOpenOverlay()) {
            return;
          }
          void capApp.exitApp?.();
        });
        if (handleOrPromise && typeof (handleOrPromise as Promise<unknown>).then === 'function') {
          void (handleOrPromise as Promise<{ remove: () => Promise<void> | void }>)
            .then((h) => {
              capBackCleanup = () => {
                void h?.remove?.();
              };
            })
            .catch(() => {});
        } else if (handleOrPromise && 'remove' in handleOrPromise) {
          capBackCleanup = () => {
            void handleOrPromise.remove();
          };
        }
      } catch {
        /* ignore if Capacitor App plugin is unavailable */
      }
    }

    window.addEventListener('pointerdown', unlockAudio, { once: true });
    window.addEventListener('keydown', unlockAudio, { once: true });
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('popstate', onPopState);
    return () => {
      idleController.stop();
      miPresence.stop();
      capBackCleanup?.();
      window.removeEventListener('pointerdown', unlockAudio);
      window.removeEventListener('keydown', unlockAudio);
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('popstate', onPopState);
    };
  }, []);

  return (
    <main
      className="relative w-full h-full overflow-hidden"
      style={{ backgroundColor: mainBgHex }}
      data-carousel-mode={carousel.enabled ? carousel.era : 'legacy'}
      data-season={carousel.enabled ? carousel.season : 'legacy'}
      data-twilight={carousel.enabled && carousel.twilightMode ? 'on' : 'off'}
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
      data-edit-mode={editMode ? 'on' : 'off'}
      data-online={isOnline ? 'on' : 'off'}
      data-last-touch={lastTouchInteraction}
      data-heart-seq={heartBurstSeq}
      data-camera-focus={cameraFocus}
      data-avatar-mode={avatarEnabled ? 'on' : 'off'}
      data-first-person={cameraFocus === 'first_person' ? 'on' : 'off'}
    >
      {/* Full-viewport 3D floating sketchbook world */}
      <SketchbookWorld />

      {/* Subtle animated paper-grain texture overlay (Legacy Meadow only) */}
      {paperGrainEnabled && !carousel.enabled && (
        <div className="paper-grain-overlay" aria-hidden="true" />
      )}

      {/* Non-intrusive Offline Banner when network is disconnected */}
      {!isOnline && !editMode && (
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
        isCarouselHud ? (
          <>
            {!editMode && <SpeechBubble />}
            <WorldEditOverlay />
            {!editMode && <CarouselHud />}
            {!drawMode && !editMode && <MiBrainObservatory />}
            {!editMode && <DrawToolbar />}
            {!editMode && <GiftDrawer />}
            {!editMode && <NotebookModal />}
            <SettingsModal />
            <CameraJoystickOverlay />
            <AvatarActionOverlay />
          </>
        ) : (
          <>
            {!editMode && <SpeechBubble />}
            <UserSubtitle />
            <WorldEditOverlay />
            {!drawMode && !editMode && <MiBrainObservatory />}
            {!editMode && <DrawToolbar />}
            {!editMode && <GiftDrawer />}
            {!editMode && <NotebookModal />}
            <SettingsModal />
            <CameraJoystickOverlay />
            <AvatarActionOverlay />
            {!editMode && <InputDock />}
            {(!carousel.enabled || carousel.showLegacyHud) && !editMode && !drawMode && (
              <button
                type="button"
                data-testid="return-to-carousel-btn"
                onClick={() => {
                  carouselStore.setEnabled(true);
                  carouselStore.setShowLegacyHud(false);
                }}
                className="fixed top-[60px] left-3 z-30 min-h-[38px] px-3 py-1.5 rounded-xl bg-[#FAF8F2]/96 text-[#1E1D20] hover:bg-white text-[11.5px] font-sketch-mono font-semibold border-[1.5px] border-[#1E1D20] shadow-[0_4px_14px_rgba(0,0,0,0.2)] cursor-pointer transition-all"
              >
                ← Sketchbook World
              </button>
            )}
          </>
        )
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
