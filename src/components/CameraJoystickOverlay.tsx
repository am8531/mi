import { useEffect, useRef, type PointerEvent as ReactPointerEvent } from 'react';
import { LocateFixed, X } from 'lucide-react';
import { miTuneStore, useMiTuneConfig } from '../config/miTuneConfig';
import { useWorldStore, worldStore } from '../store/worldStore';
import { useWorldEditStore } from '../store/worldEditStore';
import { soundEngine } from '../audio/soundEngine';
import {
  cameraJoystickState,
  computeJoystickVector,
  resetCameraJoystick,
} from '../scene/cameraNavMath';

const JOYSTICK_BASE_SIZE = 96;
const JOYSTICK_MAX_TRAVEL = 32;

/**
 * Hide-able Project Carousel sketchbook digital joystick for free camera
 * movement across Mi's 30m meadow.
 *
 * Performance & multi-touch guarantees:
 * - Writes normalized deflection directly to `cameraJoystickState` mutable ref
 *   and moves the thumb nub via direct DOM `style.transform = translate3d(...)`
 *   (ZERO React `setState` during drag or inside `requestAnimationFrame`).
 * - Captures only its own pointerId with `touch-action: none` and stops event
 *   propagation so the user can steer with the left thumb while orbiting/zooming
 *   simultaneously with the right thumb.
 */
export function CameraJoystickOverlay() {
  const tuneCfg = useMiTuneConfig();
  const showCameraJoystick = tuneCfg.camera.showCameraJoystick;
  const avatarEnabled = tuneCfg.avatar.avatarEnabled;
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  const cameraFocus = useWorldStore((s) => s.cameraFocus);
  const editSnap = useWorldEditStore();

  const padRef = useRef<HTMLDivElement>(null);
  const nubRef = useRef<HTMLDivElement>(null);
  const ringGlowRef = useRef<HTMLDivElement>(null);
  const activePointerIdRef = useRef<number | null>(null);
  const centerRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });

  const visible = showCameraJoystick && !drawMode && activeDrawer === 'none';

  // Ensure joystick state resets cleanly whenever hidden or unmounted
  useEffect(() => {
    if (!visible) {
      activePointerIdRef.current = null;
      resetCameraJoystick();
    }
    return () => {
      activePointerIdRef.current = null;
      resetCameraJoystick();
    };
  }, [visible]);

  if (!visible) return null;

  const updateFromClientPos = (clientX: number, clientY: number) => {
    const dx = clientX - centerRef.current.x;
    const dy = clientY - centerRef.current.y;
    const vec = computeJoystickVector(dx, dy, JOYSTICK_MAX_TRAVEL, 0.1);

    cameraJoystickState.x = vec.x;
    cameraJoystickState.y = vec.y;
    cameraJoystickState.active = true;

    if (nubRef.current) {
      nubRef.current.style.transform = `translate3d(${vec.clampedDx.toFixed(1)}px, ${vec.clampedDy.toFixed(1)}px, 0)`;
    }
    if (ringGlowRef.current) {
      ringGlowRef.current.style.opacity = vec.magnitude > 0.02 ? '1' : '0';
    }
  };

  const releaseJoystick = (target?: HTMLDivElement | null, pointerId?: number) => {
    activePointerIdRef.current = null;
    resetCameraJoystick();

    if (target && typeof pointerId === 'number' && target.hasPointerCapture(pointerId)) {
      try {
        target.releasePointerCapture(pointerId);
      } catch {
        /* ignore if pointer already released */
      }
    }

    if (nubRef.current) {
      nubRef.current.style.transition = 'transform 140ms cubic-bezier(0.22, 1, 0.36, 1)';
      nubRef.current.style.transform = 'translate3d(0px, 0px, 0)';
    }
    if (ringGlowRef.current) {
      ringGlowRef.current.style.opacity = '0';
    }
  };

  const handlePointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    e.stopPropagation();
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    if (activePointerIdRef.current !== null) return;

    const pad = padRef.current;
    if (!pad) return;
    const rect = pad.getBoundingClientRect();
    centerRef.current.x = rect.left + rect.width * 0.5;
    centerRef.current.y = rect.top + rect.height * 0.5;
    activePointerIdRef.current = e.pointerId;

    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      /* ignore synthetic events without active pointer capture */
    }

    if (nubRef.current) {
      nubRef.current.style.transition = 'none';
    }
    soundEngine.unlock();
    updateFromClientPos(e.clientX, e.clientY);
  };

  const handlePointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (activePointerIdRef.current !== e.pointerId) return;
    e.stopPropagation();
    updateFromClientPos(e.clientX, e.clientY);
  };

  const handlePointerUpOrCancel = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (activePointerIdRef.current !== e.pointerId) return;
    e.stopPropagation();
    releaseJoystick(e.currentTarget, e.pointerId);
  };

  const handleLostPointerCapture = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (activePointerIdRef.current !== e.pointerId) return;
    releaseJoystick(null);
  };

  // Shift cleanly above InputDock (aligned with mobile action strip) OR WorldEditOverlay bottom card (Edit Mode)
  const positionClass = editSnap.editMode
    ? editSnap.selectedId
      ? 'bottom-[260px] lg:bottom-8 left-4 sm:left-5'
      : 'bottom-[68px] md:bottom-10 left-4 sm:left-5'
    : 'bottom-[calc(max(0.85rem,env(safe-area-inset-bottom))+108px)] sm:bottom-[158px] md:bottom-14 left-4 sm:left-5';

  const isFreeMode = cameraFocus === 'free';
  const avatarWalkMode = avatarEnabled && !editSnap.editMode;

  return (
    <aside
      data-testid="camera-joystick"
      aria-label={avatarWalkMode ? 'Avatar walking joystick' : 'Free-roam camera joystick'}
      className={`fixed ${positionClass} z-30 flex flex-col items-center gap-1.5 select-none pointer-events-auto transition-[bottom] duration-200`}
      onPointerDown={(e) => e.stopPropagation()}
    >
      {/* Compact companion micro-controls: re-center & hide */}
      <div className="flex items-center justify-center gap-1.5">
        <button
          type="button"
          data-testid="joystick-recenter-btn"
          aria-label={
            avatarWalkMode ? 'Center camera on your avatar' : 'Re-center camera on Mi'
          }
          onClick={() => {
            soundEngine.unlock();
            resetCameraJoystick();
            if (avatarWalkMode) {
              if (cameraFocus === 'first_person') {
                miTuneStore.updateParam('avatar', 'firstPersonEnabled', false);
                worldStore.setCameraFocus('avatar');
              } else {
                worldStore.setCameraFocus(cameraFocus === 'avatar' ? 'together' : 'avatar');
              }
            } else {
              worldStore.setCameraFocus('auto');
            }
          }}
          title={
            avatarWalkMode
              ? cameraFocus === 'first_person'
                ? 'Switch back to 3rd Person view'
                : cameraFocus === 'avatar'
                  ? 'Frame you & Mi together'
                  : 'Follow your avatar'
              : 'Re-center camera on Mi'
          }
          className={`h-7 px-2.5 rounded-full border text-[11px] font-sketch-mono font-medium inline-flex items-center gap-1 shadow-[0_2px_10px_rgba(30,36,66,0.12)] backdrop-blur-md transition-colors cursor-pointer ${
            isFreeMode || cameraFocus === 'first_person'
              ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A] hover:bg-[#1e2647]'
              : 'bg-[#fffdf8]/85 text-[#1E2442] border-[#1E2442]/35 hover:bg-[#fffdf8]'
          }`}
        >
          <LocateFixed className="w-3 h-3 shrink-0" />
          <span>
            {avatarWalkMode
              ? cameraFocus === 'first_person'
                ? '3rd'
                : cameraFocus === 'avatar'
                  ? 'Pair'
                  : 'You'
              : 'Mi'}
          </span>
        </button>

        <button
          type="button"
          data-testid="joystick-hide-btn"
          aria-label="Hide camera joystick"
          onClick={() => {
            soundEngine.unlock();
            resetCameraJoystick();
            miTuneStore.updateParam('camera', 'showCameraJoystick', false);
          }}
          title="Hide camera joystick"
          className="h-7 w-7 rounded-full border border-[#1E2442]/30 bg-[#fffdf8]/85 hover:bg-[#fffdf8] text-[#1E2442]/80 hover:text-[#1E2442] inline-flex items-center justify-center shadow-[0_2px_10px_rgba(30,36,66,0.1)] backdrop-blur-md transition-colors cursor-pointer"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Sketchbook 96px circular joystick ring + direct-DOM thumb nub */}
      <div
        ref={padRef}
        role="application"
        aria-label="Drag thumbstick to move camera across the meadow"
        data-testid="camera-joystick-pad"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUpOrCancel}
        onPointerCancel={handlePointerUpOrCancel}
        onLostPointerCapture={handleLostPointerCapture}
        style={{
          width: `${JOYSTICK_BASE_SIZE}px`,
          height: `${JOYSTICK_BASE_SIZE}px`,
          touchAction: 'none',
        }}
        className="relative rounded-full bg-[#fffdf8]/76 backdrop-blur-md border-[1.5px] border-[#1E2442]/80 shadow-[0_6px_22px_rgba(30,36,66,0.16)] flex items-center justify-center cursor-grab active:cursor-grabbing"
      >
        {/* Subtle active ink halo (toggled directly via ref, zero re-render) */}
        <div
          ref={ringGlowRef}
          aria-hidden="true"
          style={{ opacity: 0, transition: 'opacity 120ms ease-out' }}
          className="pointer-events-none absolute inset-1 rounded-full border border-[#27315A]/35 bg-[#27315A]/[0.05]"
        />

        {/* Crisp sketchbook compass tick marks & hairline guide ring */}
        <svg
          aria-hidden="true"
          viewBox="0 0 96 96"
          className="pointer-events-none absolute inset-0 w-full h-full"
        >
          <circle
            cx="48"
            cy="48"
            r="34"
            fill="none"
            stroke="#1E2442"
            strokeOpacity="0.18"
            strokeWidth="1"
            strokeDasharray="3 3"
          />
          {/* N / S / E / W ink ticks */}
          <path
            d="M48 7 L48 14 M48 82 L48 89 M7 48 L14 48 M82 48 L89 48"
            stroke="#1E2442"
            strokeOpacity="0.55"
            strokeWidth="1.5"
            strokeLinecap="round"
          />
          {/* Tiny forward arrow chevron at top */}
          <path
            d="M44.5 17.5 L48 14 L51.5 17.5"
            fill="none"
            stroke="#1E2442"
            strokeOpacity="0.48"
            strokeWidth="1.3"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>

        {/* Thumb nub — moved exclusively via translate3d() on nubRef */}
        <div
          ref={nubRef}
          data-testid="camera-joystick-nub"
          style={{
            transform: 'translate3d(0px, 0px, 0)',
            willChange: 'transform',
          }}
          className="pointer-events-none w-[38px] h-[38px] rounded-full bg-[#1E2442] border-2 border-[#fffdf8] shadow-[0_3px_10px_rgba(30,36,66,0.34)] flex items-center justify-center"
        >
          <span className="w-3.5 h-3.5 rounded-full border border-[#fffdf8]/55" />
        </div>
      </div>
    </aside>
  );
}
