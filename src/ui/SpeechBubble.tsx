import { useEffect, useLayoutEffect, useRef } from 'react';
import { worldStore, useWorldStore } from '../store/worldStore';
import { useCarouselStore } from '../store/carouselStore';
import { useFirstPersonVision } from '../brain/miFirstPersonVision';
import {
  clampSpeechBubblePosition,
  formatCompanionSpeechText,
} from './speechBubbleMath';

/**
 * Floating 2D screen-space Paper & Ink Speech Bubble & Ep 11–12 Spinning Thinking Ring
 * anchored cleanly above Yumi's 3D silhouette with strict ResizeObserver viewport clamping
 * and automatic fade-out whenever any modal, postcard, or drawer is open.
 */
export function SpeechBubble() {
  const speechText = useWorldStore((s) => s.speechText);
  const speechVisible = useWorldStore((s) => s.speechVisible);
  const speechSeq = useWorldStore((s) => s.speechSeq);
  const mood = useWorldStore((s) => s.mood);
  const isThinking = useWorldStore((s) => s.isThinking);
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  const mailboxOpen = useWorldStore((s) => s.mailboxOpen);
  const hasUserSubtitle = useWorldStore((s) => Boolean(s.userSubtitle));
  const inspectorOpen = useFirstPersonVision().inspectorOpen;
  const carousel = useCarouselStore();

  const bubbleRef = useRef<HTMLDivElement>(null);
  const tailRef = useRef<SVGSVGElement>(null);
  const smoothAnchorRef = useRef<{ x: number; y: number; init: boolean }>({
    x: 0,
    y: 0,
    init: false,
  });

  const isCarouselHud = carousel.enabled && !carousel.showLegacyHud;
  const isObscuredByOverlay =
    activeDrawer !== 'none' ||
    mailboxOpen ||
    inspectorOpen ||
    (isCarouselHud &&
      (carousel.creatorDrawerOpen ||
        Boolean(carousel.activeMailCard) ||
        carousel.pineNotesOpen ||
        carousel.polaroidAlbumOpen));

  const displayText = formatCompanionSpeechText(speechText, isCarouselHud);
  const hasTransitionSpeech = isThinking && speechVisible && displayText.length > 0;

  useLayoutEffect(() => {
    const updatePosition = (pos: { x: number; y: number; visible: boolean }) => {
      const el = bubbleRef.current;
      if (!el) return;
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const rect = el.getBoundingClientRect();
      const bw = rect.width || el.offsetWidth || 220;
      const bh = rect.height || el.offsetHeight || 56;

      const minTopClearance = isCarouselHud
        ? vw < 768
          ? 64
          : 44
        : hasUserSubtitle
          ? vw < 768
            ? 138
            : 84
          : vw < 768
            ? 116
            : 78;

      const bottomClearance = isCarouselHud ? (vw < 768 ? 148 : 132) : 210;

      const clamped = clampSpeechBubblePosition({
        anchorX: pos.x,
        anchorY: pos.y,
        bubbleWidth: bw,
        bubbleHeight: bh,
        viewportWidth: vw,
        viewportHeight: vh,
        edgePadding: 16,
        minTopClearance,
        bottomClearance,
      });

      const sa = smoothAnchorRef.current;
      if (!sa.init || Math.hypot(clamped.x - sa.x, clamped.y - sa.y) > 140) {
        sa.x = clamped.x;
        sa.y = clamped.y;
        sa.init = true;
      } else {
        sa.x += (clamped.x - sa.x) * 0.38;
        sa.y += (clamped.y - sa.y) * 0.38;
      }

      el.style.transform = `translate3d(${sa.x.toFixed(1)}px, ${sa.y.toFixed(1)}px, 0) translate(-50%, -100%)`;
      el.style.opacity = pos.visible && !isObscuredByOverlay ? '1' : '0';

      if (tailRef.current) {
        tailRef.current.style.transform = `translateX(calc(-50% + ${clamped.tailOffsetX.toFixed(1)}px))`;
      }
    };

    const raf = requestAnimationFrame(() => updatePosition(worldStore.speechAnchor));
    const unsub = worldStore.subscribeSpeechAnchor(updatePosition);
    const onResize = () => updatePosition(worldStore.speechAnchor);
    window.addEventListener('resize', onResize);

    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined' && bubbleRef.current) {
      ro = new ResizeObserver(() => updatePosition(worldStore.speechAnchor));
      ro.observe(bubbleRef.current);
    }

    return () => {
      cancelAnimationFrame(raf);
      unsub();
      window.removeEventListener('resize', onResize);
      ro?.disconnect();
    };
  }, [
    displayText,
    isThinking,
    speechVisible,
    drawMode,
    hasUserSubtitle,
    isCarouselHud,
    isObscuredByOverlay,
  ]);

  useEffect(() => {
    if (bubbleRef.current && isObscuredByOverlay) {
      bubbleRef.current.style.opacity = '0';
    }
  }, [isObscuredByOverlay]);

  if ((!speechVisible && !isThinking) || drawMode) {
    return null;
  }

  return (
    <div
      ref={bubbleRef}
      role="status"
      aria-live="polite"
      aria-hidden={isObscuredByOverlay ? 'true' : undefined}
      data-testid="speech-bubble"
      data-thinking={isThinking ? 'true' : 'false'}
      data-obscured={isObscuredByOverlay ? 'true' : 'false'}
      className="fixed top-0 left-0 z-20 pointer-events-none transition-opacity duration-200 will-change-transform"
      style={{
        transform: 'translate3d(50vw, 36vh, 0) translate(-50%, -100%)',
        opacity: isObscuredByOverlay ? 0 : undefined,
      }}
    >
      {isThinking && !hasTransitionSpeech ? (
        isCarouselHud ? (
          /* Ep 11–12 Project Carousel iconic spinning white ring loader above Yumi's head */
          <div
            data-testid="thinking-dots"
            aria-label="Mi is thinking"
            className="flex items-center justify-center p-1 animate-bubble-pop"
          >
            <span className="block w-9 h-9 rounded-full border-[3.5px] border-white border-t-[#1E1D20]/30 shadow-[0_0_0_1.5px_rgba(30,29,32,0.38),0_2px_8px_rgba(30,29,32,0.18)] animate-spin" />
          </div>
        ) : (
          /* Legacy comic hand-drawn thought cloud */
          <div className="relative flex flex-col items-center animate-bubble-pop">
            <div className="px-4 py-2 rounded-[26px] bg-white border-[2px] border-[#222026] shadow-[0_3px_0_rgba(34,32,38,0.12)]">
              <div
                data-testid="thinking-dots"
                aria-label="Mi is thinking"
                className="flex items-center gap-1.5 py-0.5"
              >
                <span className="w-1.5 h-1.5 rounded-full bg-[#222026] animate-bounce [animation-delay:0ms]" />
                <span className="w-1.5 h-1.5 rounded-full bg-[#222026]/70 animate-bounce [animation-delay:140ms]" />
                <span className="w-1.5 h-1.5 rounded-full bg-[#222026]/45 animate-bounce [animation-delay:280ms]" />
              </div>
            </div>
            <div className="flex flex-col items-center mt-1 gap-1">
              <span className="w-2.5 h-2.5 rounded-full bg-white border-[2px] border-[#222026]" />
              <span className="w-1.5 h-1.5 rounded-full bg-white border-[1.75px] border-[#222026] -ml-1.5" />
            </div>
          </div>
        )
      ) : (
        /* Crisp pure-white Project Carousel pill with subtle mood-matched paper nuance & dynamic tail */
        <div
          key={speechSeq}
          className={`relative max-w-[min(320px,calc(100vw-32px))] sm:max-w-[348px] px-4 py-2 rounded-[22px] border-[2px] shadow-[0_3px_0_rgba(30,29,32,0.12)] animate-bubble-pop ${
            mood === 'sleepy' || mood === 'sad'
              ? 'bg-[#FAF9F5]/95 border-[#1E1D20]/70'
              : mood === 'surprised'
                ? 'bg-white border-[#1E1D20] shadow-[0_4px_0_rgba(30,29,32,0.16)]'
                : 'bg-white border-[#1E1D20]'
          }`}
        >
          <p
            className={
              isCarouselHud
                ? `text-[14px] font-medium leading-[1.38] tracking-[-0.005em] text-center break-words ${
                    mood === 'sleepy' || mood === 'sad'
                      ? 'text-[#4a4854] italic'
                      : 'text-[#1E1D20]'
                  }`
                : 'font-sketch-mono text-[13px] font-medium leading-[1.42] text-[#222026] text-center break-words'
            }
          >
            {displayText}
          </p>

          {hasTransitionSpeech && (
            <div
              data-testid="thinking-dots"
              aria-label="Mi is thinking"
              className="flex items-center justify-center gap-1.5 pt-1"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-[#1E1D20]/80 animate-bounce [animation-delay:0ms]" />
              <span className="w-1.5 h-1.5 rounded-full bg-[#1E1D20]/55 animate-bounce [animation-delay:140ms]" />
              <span className="w-1.5 h-1.5 rounded-full bg-[#1E1D20]/30 animate-bounce [animation-delay:280ms]" />
            </div>
          )}

          <svg
            ref={tailRef}
            aria-hidden="true"
            width="18"
            height="11"
            viewBox="0 0 18 11"
            className="absolute left-1/2 -bottom-[10px] -translate-x-1/2"
          >
            <path d="M1.5 0 L9 9.5 L16.5 0 Z" fill="#ffffff" />
            <path
              d="M1.5 0 L9 9.5 L16.5 0"
              fill="none"
              stroke="#1E1D20"
              strokeWidth="2"
              strokeLinejoin="round"
            />
          </svg>
        </div>
      )}
    </div>
  );
}
