import { useEffect, useRef } from 'react';
import { worldStore, useWorldStore } from '../store/worldStore';

/**
 * Floating 2D screen-space Paper & Ink Speech Bubble and Thought Cloud
 * anchored cleanly above Pip's 3D silhouette with strict viewport clamping.
 * Styled to match a stark hand-drawn white pill with crisp charcoal ink outline.
 */
export function SpeechBubble() {
  const speechText = useWorldStore((s) => s.speechText);
  const speechVisible = useWorldStore((s) => s.speechVisible);
  const speechSeq = useWorldStore((s) => s.speechSeq);
  const isThinking = useWorldStore((s) => s.isThinking);
  const drawMode = useWorldStore((s) => s.drawMode);
  const hasUserSubtitle = useWorldStore((s) => Boolean(s.userSubtitle));
  const bubbleRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const updatePosition = (pos: { x: number; y: number; visible: boolean }) => {
      const el = bubbleRef.current;
      if (!el) return;
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const bw = el.offsetWidth || 240;
      const bh = el.offsetHeight || 66;

      // Guarantee the bubble NEVER overlaps the top HUD, Mind Inspector pill, or user whisper strip
      const minTopClearance = hasUserSubtitle
        ? vw < 768
          ? 138
          : 84
        : vw < 768
          ? 116
          : 78;
      const minY = minTopClearance + bh;
      const maxY = Math.max(minY, vh - 210);

      const padX = Math.min(vw * 0.46, bw / 2 + 14);
      const clampedX = Math.max(padX, Math.min(vw - padX, pos.x || vw / 2));
      const clampedY = Math.max(minY, Math.min(maxY, pos.y || vh * 0.36));

      el.style.transform = `translate3d(${clampedX}px, ${clampedY}px, 0) translate(-50%, -100%)`;
      el.style.opacity = pos.visible ? '1' : '0';
    };

    const raf = requestAnimationFrame(() => updatePosition(worldStore.speechAnchor));
    const unsub = worldStore.subscribeSpeechAnchor(updatePosition);
    const onResize = () => updatePosition(worldStore.speechAnchor);
    window.addEventListener('resize', onResize);
    return () => {
      cancelAnimationFrame(raf);
      unsub();
      window.removeEventListener('resize', onResize);
    };
  }, [speechText, isThinking, speechVisible, drawMode, hasUserSubtitle]);

  if ((!speechVisible && !isThinking) || drawMode) {
    return null;
  }

  const hasTransitionSpeech = isThinking && speechVisible && speechText.trim().length > 0;

  return (
    <div
      ref={bubbleRef}
      role="status"
      aria-live="polite"
      data-testid="speech-bubble"
      data-thinking={isThinking ? 'true' : 'false'}
      className="fixed top-0 left-0 z-20 pointer-events-none transition-opacity duration-200 will-change-transform"
      style={{
        transform: 'translate3d(50vw, 36vh, 0) translate(-50%, -100%)',
      }}
    >
      {isThinking && !hasTransitionSpeech ? (
        /* Crisp comic hand-drawn thought cloud */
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
      ) : (
        /* Crisp pure-white comic pill with bold #222026 ink border & pointed triangular tail */
        <div
          key={speechSeq}
          className="relative max-w-[268px] sm:max-w-[324px] px-4 py-2 rounded-[24px] bg-white border-[2px] border-[#222026] shadow-[0_3px_0_rgba(34,32,38,0.12)] animate-bubble-pop"
        >
          <p className="font-sketch-mono text-[13px] font-medium leading-[1.42] text-[#222026] text-center break-words">
            {speechText}
          </p>

          {hasTransitionSpeech && (
            <div
              data-testid="thinking-dots"
              aria-label="Mi is thinking"
              className="flex items-center justify-center gap-1.5 pt-1"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-[#222026]/80 animate-bounce [animation-delay:0ms]" />
              <span className="w-1.5 h-1.5 rounded-full bg-[#222026]/60 animate-bounce [animation-delay:140ms]" />
              <span className="w-1.5 h-1.5 rounded-full bg-[#222026]/35 animate-bounce [animation-delay:280ms]" />
            </div>
          )}

          <svg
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
              stroke="#222026"
              strokeWidth="2"
              strokeLinejoin="round"
            />
          </svg>
        </div>
      )}
    </div>
  );
}
