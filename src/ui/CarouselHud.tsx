import { useState, type FormEvent } from 'react';
import {
  ArrowUp,
  BookOpen,
  Boxes,
  Brain,
  ChevronLeft,
  ChevronRight,
  CupSoda,
  Eye,
  Flame,
  Flower2,
  Grid3X3,
  Mail,
  Menu,
  PenTool,
  RotateCcw,
  Settings,
  Sparkles,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import {
  CAROUSEL_ANCHORS,
  carouselStore,
  useCarouselStore,
  type CarouselEra,
} from '../store/carouselStore';
import { useWorldStore, worldStore } from '../store/worldStore';
import { actionRunner } from '../ai/actionRunner';
import { soundEngine } from '../audio/soundEngine';
import { miFirstPersonVision } from '../brain/miFirstPersonVision';

const ERA_OPTIONS: ReadonlyArray<{
  id: CarouselEra;
  label: string;
  sub: string;
}> = [
  { id: 'ep12_winter', label: 'Ep 12 Winter', sub: 'snow · pine · mirror · lantern' },
  { id: 'daylight_void', label: 'Daylight Void', sub: 'pure white · sketchy sun' },
  { id: 'white_void', label: 'White Void', sub: 'ep 7 · nothing here' },
  { id: 'twilight', label: 'Twilight', sub: 'indigo sky · warm lantern' },
];

/**
 * Pure, minimal, mobile-Android-first Project Carousel HUD:
 * - Bottom center: pale creator subtitle strip + ONE crisp minimalist white rounded input box
 * - Top-right: ONE discreet 42x42 touch button opening the Creator Drawer (plus optional Ep 1 status card)
 * - Right/center overlay: Tilted handwritten `!mail` viewer postcard (`ep04_mail_card.png`)
 */
export function CarouselHud() {
  const carousel = useCarouselStore();
  const userSubtitle = useWorldStore((s) => s.userSubtitle);
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  const isThinking = useWorldStore((s) => s.isThinking);
  const isChatBusy = useWorldStore((s) => s.isChatBusy);
  const muted = useWorldStore((s) => s.settings.muted);
  const heldProp = useWorldStore((s) => s.heldProp);
  const mood = useWorldStore((s) => s.mood);
  const portableLanternCarried = useWorldStore((s) => s.portableLanternCarried);

  const [inputText, setInputText] = useState('');
  const [mailDraft, setMailDraft] = useState('');
  const [mailAuthor, setMailAuthor] = useState('@viewer');
  const [flowerName, setFlowerName] = useState('');

  const isTurnActive = isThinking || isChatBusy;
  const anySystemModalOpen = activeDrawer !== 'none' || drawMode;

  const handleChatSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = inputText.trim();
    if (!trimmed || isTurnActive) return;
    soundEngine.unlock();
    setInputText('');

    // Project Carousel `!mail` convention: deliver tilted handwritten postcard directly
    if (/\s*!mail$/i.test(trimmed)) {
      const card = carouselStore.deliverNewMail(trimmed, '@creator');
      worldStore.equipHeldProp('letter', 'user');
      actionRunner.handleTurn(`You just received viewer mail from ${card.author}: "${card.text}"`);
      return;
    }

    actionRunner.handleTurn(trimmed);
  };

  const handleMailComposerSubmit = (e: FormEvent) => {
    e.preventDefault();
    const msg = mailDraft.trim();
    if (!msg) return;
    soundEngine.unlock();
    const card = carouselStore.deliverNewMail(msg, mailAuthor.trim() || '@viewer');
    setMailDraft('');
    carouselStore.setCreatorDrawerOpen(false);
    worldStore.equipHeldProp('letter', 'user');
    worldStore.speakReaction(
      {
        text: `...a letter from ${card.author.toLowerCase()}.`,
        mood: 'curious',
        gesture: 'tilt',
        durationMs: 4200,
      },
      'user',
    );
  };

  const handlePlantFlower = (e: FormEvent) => {
    e.preventDefault();
    soundEngine.unlock();
    const planter = flowerName.trim() || 'you';
    carouselStore.plantViewerFlower(planter);
    setFlowerName('');
    worldStore.commandWalkTo(
      CAROUSEL_ANCHORS.garden[0] + 1.55,
      CAROUSEL_ANCHORS.garden[2] - 0.15,
      false,
    );
    worldStore.speakReaction(
      {
        text: `...a new crayon flower. planted by ${planter.toLowerCase()}.`,
        mood: 'happy',
        gesture: 'hop',
        durationMs: 4200,
      },
      'user',
    );
  };

  const handleSelectEra = (era: CarouselEra) => {
    soundEngine.unlock();
    carouselStore.setEra(era);
    if (era === 'white_void') {
      worldStore.speakReaction(
        {
          text: "there's nothing here.",
          mood: 'confused',
          gesture: 'tilt',
          durationMs: 4400,
        },
        'user',
      );
    } else if (era === 'ep12_winter') {
      worldStore.speakReaction(
        {
          text: '...it is snowing again.',
          mood: 'curious',
          gesture: 'tilt',
          durationMs: 3600,
        },
        'user',
      );
    } else if (era === 'twilight') {
      worldStore.speakReaction(
        {
          text: '...the lantern looks warmer in the dark.',
          mood: 'happy',
          gesture: 'tilt',
          durationMs: 3800,
        },
        'user',
      );
    }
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

  const isDarkSky = carousel.era === 'twilight';

  return (
    <>
      {/* 1. Optional Ep 1 Top-Right Minimalist `YUMI · Active` Status Card */}
      {carousel.showEp1StatusCard && !anySystemModalOpen && !carousel.creatorDrawerOpen && (
        <div
          data-testid="carousel-ep1-status"
          className="fixed z-20 pointer-events-none select-none rounded-xl bg-white/92 border-[1.5px] border-[#1E1D20] px-3.5 py-2 shadow-[0_3px_12px_rgba(30,29,32,0.08)]"
          style={{
            top: 'max(0.75rem, env(safe-area-inset-top))',
            right: 'calc(max(0.75rem, env(safe-area-inset-right)) + 52px)',
          }}
        >
          <div className="flex items-center gap-2">
            <span className="text-[12px] font-semibold tracking-[0.08em] text-[#1E1D20]">YUMI</span>
            <span className="w-1.5 h-1.5 rounded-full bg-[#4a9b68]" />
            <span className="text-[11px] font-sketch-mono text-[#525059]">Active</span>
          </div>
          <p className="mt-0.5 text-[10px] font-sketch-mono text-[#6b6872] lowercase">
            mood: {mood}
          </p>
        </div>
      )}

      {/* 2. Single Discreet Top-Right Corner Touch Button (42x42px) */}
      {!anySystemModalOpen && (
        <button
          type="button"
          data-testid="carousel-creator-btn"
          aria-label={carousel.creatorDrawerOpen ? 'Close creator tools' : 'Open creator tools'}
          onClick={() => {
            soundEngine.unlock();
            soundEngine.playPaperPop();
            carouselStore.setCreatorDrawerOpen(!carousel.creatorDrawerOpen);
          }}
          className={`fixed z-30 w-[42px] h-[42px] rounded-xl flex items-center justify-center border-[1.5px] transition-all cursor-pointer ${
            isDarkSky
              ? 'bg-[#272a3e]/80 text-[#f6f5f0] border-[#f6f5f0]/35 hover:bg-[#323650]'
              : 'bg-white/75 text-[#1E1D20] border-[#1E1D20]/30 hover:bg-white/95 hover:border-[#1E1D20]'
          } shadow-[0_2px_10px_rgba(30,29,32,0.08)]`}
          style={{
            top: 'max(0.75rem, env(safe-area-inset-top))',
            right: 'max(0.75rem, env(safe-area-inset-right))',
          }}
        >
          {carousel.creatorDrawerOpen ? (
            <X className="w-[18px] h-[18px]" />
          ) : (
            <Menu className="w-[18px] h-[18px]" />
          )}
        </button>
      )}

      {/* 3. Tilted Handwritten `!mail` Viewer Postcard (`ep04_mail_card.png`) */}
      {activeMail && !anySystemModalOpen && (
        <div
          className="fixed inset-0 z-30 pointer-events-auto"
          onClick={() => carouselStore.openMailCard(null)}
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
                  onClick={() => carouselStore.openMailCard(null)}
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
              <span className="text-[10px] font-sketch-mono text-[#8a8890]">project carousel</span>
              <span className="font-mail-hand text-[20px] text-[#3a3842] italic">
                — {activeMail.author}
              </span>
            </div>
          </article>
        </div>
      )}

      {/* 4. Bottom-Center Pure Project Carousel Creator Subtitle + White Input Box */}
      {!anySystemModalOpen && (
        <div
          className="fixed bottom-0 left-1/2 -translate-x-1/2 z-20 w-[min(430px,calc(100vw-24px))] flex flex-col items-center gap-2 pointer-events-none"
          style={{
            paddingBottom: 'max(0.85rem, env(safe-area-inset-bottom))',
          }}
        >
          {/* Pale translucent creator subtitle line directly above the input box */}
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

          {/* ONE crisp minimalist white rounded-rectangle input box with Android touch send button */}
          <form
            onSubmit={handleChatSubmit}
            className="w-full pointer-events-auto flex items-center gap-1.5 rounded-[12px] bg-white/96 border-[1.5px] border-[#1E1D20] pl-3.5 pr-1.5 py-1 shadow-[0_3px_14px_rgba(30,29,32,0.1)]"
          >
            <input
              type="text"
              data-testid="chat-input"
              aria-label="Talk to Yumi"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              disabled={isTurnActive}
              placeholder="say something..."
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
        </div>
      )}

      {/* 5. Slide-Over Touch-Friendly Creator Drawer */}
      {carousel.creatorDrawerOpen && !anySystemModalOpen && (
        <div
          className="fixed inset-0 z-30 bg-[#1E1D20]/18"
          onClick={() => carouselStore.setCreatorDrawerOpen(false)}
        >
          <aside
            role="dialog"
            aria-label="Project Carousel Creator Tools"
            data-testid="carousel-creator-drawer"
            onClick={(e) => e.stopPropagation()}
            className="fixed top-0 right-0 bottom-0 w-[min(342px,90vw)] bg-[#FAF8F2] border-l-[1.5px] border-[#1E1D20] shadow-[-10px_0_32px_rgba(30,29,32,0.16)] flex flex-col"
            style={{
              paddingTop: 'max(0.85rem, env(safe-area-inset-top))',
              paddingBottom: 'max(0.85rem, env(safe-area-inset-bottom))',
            }}
          >
            <div className="flex items-center justify-between px-4 pb-3 border-b border-[#1E1D20]/15">
              <div>
                <h2 className="text-[15px] font-semibold text-[#1E1D20] tracking-[-0.01em]">
                  Project Carousel
                </h2>
                <p className="text-[11px] font-sketch-mono text-[#6a6870]">
                  creator tools · yumi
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
              {/* Section A: World Era */}
              <section>
                <h3 className="text-[10px] font-sketch-mono uppercase tracking-[0.12em] text-[#6a6870] mb-2">
                  World Era
                </h3>
                <div className="grid grid-cols-2 gap-2">
                  {ERA_OPTIONS.map((opt) => {
                    const active = carousel.era === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        data-testid={`era-btn-${opt.id}`}
                        onClick={() => handleSelectEra(opt.id)}
                        className={`text-left px-2.5 py-2 rounded-xl border-[1.5px] transition-colors cursor-pointer ${
                          active
                            ? 'bg-[#1E1D20] text-[#FAF8F2] border-[#1E1D20]'
                            : 'bg-white text-[#1E1D20] border-[#1E1D20]/25 hover:border-[#1E1D20]'
                        }`}
                      >
                        <div className="text-[12px] font-semibold leading-tight">{opt.label}</div>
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
              </section>

              {/* Section B: Send !mail Postcard */}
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
                      placeholder="Write a note for Yumi..."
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

              {/* Section C: Interactive World Props & Mini-Games */}
              <section>
                <h3 className="text-[10px] font-sketch-mono uppercase tracking-[0.12em] text-[#6a6870] mb-2">
                  Props & Mini-Games
                </h3>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      soundEngine.unlock();
                      worldStore.windCarousel('user');
                      carouselStore.setCreatorDrawerOpen(false);
                    }}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <Sparkles className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Wind Carousel</span>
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
                      worldStore.speakReaction(
                        {
                          text: '...watch closely. which cup has it?',
                          mood: 'smug',
                          gesture: 'tilt',
                          durationMs: 4000,
                        },
                        'user',
                      );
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
                      worldStore.speakReaction(
                        {
                          text: '...fresh grid. your turn.',
                          mood: 'curious',
                          gesture: 'tilt',
                          durationMs: 3200,
                        },
                        'user',
                      );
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
                      soundEngine.playPaperPop();
                      worldStore.speakReaction(
                        {
                          text: nextHat ? '...i like my hat.' : '...a little chilly without it.',
                          mood: nextHat ? 'happy' : 'curious',
                          gesture: 'tilt',
                          durationMs: 3200,
                        },
                        'user',
                      );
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
                    onClick={() => {
                      soundEngine.unlock();
                      carouselStore.setCreatorDrawerOpen(false);
                      worldStore.setActiveCanvas('easel');
                      worldStore.setDrawMode(true);
                    }}
                    className="min-h-[42px] px-2.5 py-1.5 rounded-xl bg-white border border-[#1E1D20]/30 hover:border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-2 cursor-pointer"
                  >
                    <PenTool className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">Sketch Easel</span>
                  </button>
                </div>

                {/* Plant a crayon flower with your name */}
                <form onSubmit={handlePlantFlower} className="mt-2 flex gap-1.5">
                  <input
                    type="text"
                    value={flowerName}
                    onChange={(e) => setFlowerName(e.target.value)}
                    placeholder="Your name to plant a flower..."
                    maxLength={22}
                    className="flex-1 min-w-0 px-2.5 py-1.5 rounded-lg bg-white border border-[#1E1D20]/30 text-[12px] text-[#1E1D20]"
                  />
                  <button
                    type="submit"
                    className="px-3 min-h-[36px] rounded-lg bg-white border-[1.5px] border-[#1E1D20] text-[12px] font-medium text-[#1E1D20] flex items-center gap-1 cursor-pointer hover:bg-[#1E1D20] hover:text-white transition-colors"
                  >
                    <Flower2 className="w-3.5 h-3.5" />
                    <span>Plant</span>
                  </button>
                </form>
              </section>

              {/* Section D: Panels & System */}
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
                    <span>Ep 1 Status Card</span>
                    <span className="font-semibold">
                      {carousel.showEp1StatusCard ? 'ON' : 'OFF'}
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
                </div>
              </section>
            </div>
          </aside>
        </div>
      )}
    </>
  );
}
