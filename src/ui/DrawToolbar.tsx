import { useState, type FormEvent } from 'react';
import {
  Bookmark,
  Check,
  Eraser,
  Grid3x3,
  LayoutGrid,
  MapPin,
  RotateCcw,
  Sparkles,
  Star,
  Tag,
  Trash2,
  X,
} from 'lucide-react';
import type { BrushSize, InkColor } from '../types';
import { worldStore, useWorldStore } from '../store/worldStore';
import { CAROUSEL_WALKABLE_RADIUS, carouselLiveRef } from '../store/carouselStore';
import { miCortexRuntime, useCortexSnapshot } from '../brain/miCortexRuntime';
import { soundEngine } from '../audio/soundEngine';
import { miConfigRef } from '../config/miTuneConfig';
import { groundPatchPoolStore } from '../world/miGroundCanvasPool';
import { collectMeadowSketchObstacles } from '../scene/FloorCanvas';

const INK_SWATCHES: { color: InkColor; label: string }[] = [
  { color: '#2a231d', label: 'Charcoal ink' },
  { color: '#3b5f8a', label: 'Indigo ink' },
  { color: '#42634c', label: 'Moss ink' },
  { color: '#c45335', label: 'Muted crimson ink' },
];

const BRUSH_SIZES: { id: BrushSize; label: string; dotClass: string }[] = [
  { id: 'fine', label: 'Fine nib', dotClass: 'w-1.5 h-1.5' },
  { id: 'medium', label: 'Medium nib', dotClass: 'w-2.5 h-2.5' },
  { id: 'bold', label: 'Bold brush', dotClass: 'w-3.5 h-3.5' },
];

/**
 * Clean Single-Bar Floating Drawing Mode Pill:
 * Keeps 80%+ of the viewport open for drawing with popovers for Templates & Teach Mi.
 */
export function DrawToolbar() {
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeCanvas = useWorldStore((s) => s.activeCanvas);
  const inkColor = useWorldStore((s) => s.inkColor);
  const brushSize = useWorldStore((s) => s.brushSize);
  const eraserMode = useWorldStore((s) => s.eraserMode);
  const cortex = useCortexSnapshot();

  const [openPopover, setOpenPopover] = useState<'none' | 'templates' | 'teach'>('none');
  const [drawLabel, setDrawLabel] = useState('');
  const [teachNotice, setTeachNotice] = useState<string | null>(null);

  if (!drawMode) return null;

  const currentBridge = () => worldStore.canvases[activeCanvas];
  const recentTaught = cortex.visionTaughtDoodles.slice(0, 5);

  const handleTeachFromPopover = async (e: FormEvent) => {
    e.preventDefault();
    const label = drawLabel.trim();
    if (!label) return;
    soundEngine.unlock();
    const proto = await miCortexRuntime.teachCurrentCanvasByLabel(label, activeCanvas);
    if (proto) {
      setTeachNotice(`Taught Mi "${proto.label}"`);
      setDrawLabel('');
      window.setTimeout(() => setTeachNotice(null), 2200);
    } else {
      setTeachNotice('Draw a line first so Mi can learn it.');
    }
  };

  return (
    <div
      role="toolbar"
      aria-label="Drawing tools"
      data-testid="draw-toolbar"
      className="fixed top-3 left-1/2 -translate-x-1/2 z-20 max-w-[calc(100vw-20px)] flex flex-col items-center gap-2"
    >
      {/* Clean Responsive Floating Top Pill (wraps neatly with zero off-screen clipping) */}
      <div className="rounded-2xl frosted-paper-pill px-2 py-1.5 flex flex-wrap items-center justify-center gap-1 max-w-full">
        {/* Surface: Floor | Easel */}
        <div className="flex items-center gap-0.5 p-0.5 rounded-full bg-[#27315A]/8 shrink-0">
          <button
            type="button"
            onClick={() => worldStore.setActiveCanvas('floor')}
            className={`px-2.5 py-1 text-xs font-medium rounded-full transition-colors whitespace-nowrap cursor-pointer ${
              activeCanvas === 'floor'
                ? 'bg-[#27315A] text-[#FAF8F3]'
                : 'text-[#27315A] hover:bg-white/70'
            }`}
          >
            Floor
          </button>
          <button
            type="button"
            onClick={() => worldStore.setActiveCanvas('easel')}
            className={`px-2.5 py-1 text-xs font-medium rounded-full transition-colors whitespace-nowrap cursor-pointer ${
              activeCanvas === 'easel'
                ? 'bg-[#27315A] text-[#FAF8F3]'
                : 'text-[#27315A] hover:bg-white/70'
            }`}
          >
            Easel
          </button>
        </div>

        {activeCanvas === 'floor' && (
          <button
            type="button"
            data-testid="draw-new-meadow-spot-btn"
            onClick={() => {
              soundEngine.unlock();
              groundPatchPoolStore.spawnFreshMeadowPatch({
                clearingRadius: carouselLiveRef.enabled
                  ? CAROUSEL_WALKABLE_RADIUS
                  : miConfigRef.current.world.clearingRadius,
                obstacles: collectMeadowSketchObstacles(),
                owner: 'user',
                forceFresh: true,
              });
              soundEngine.playPaperPop();
            }}
            className="h-7 px-2.5 rounded-full bg-white/80 border border-[#27315A]/18 text-[#27315A] hover:bg-white text-xs font-medium flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
            title="Move to a fresh clear spot anywhere on the 30m meadow"
          >
            <MapPin className="w-3.5 h-3.5 shrink-0" />
            <span>New Spot</span>
          </button>
        )}

        <span className="h-4 w-px bg-[#27315A]/15 shrink-0" />

        {/* 3 Ink Sizes + Eraser */}
        <div className="flex items-center gap-1 shrink-0">
          {BRUSH_SIZES.map((sz) => {
            const active = !eraserMode && brushSize === sz.id;
            return (
              <button
                key={sz.id}
                type="button"
                aria-label={sz.label}
                aria-pressed={active}
                onClick={() => {
                  worldStore.setEraserMode(false);
                  worldStore.setBrushSize(sz.id);
                }}
                className={`w-7 h-7 rounded-full flex items-center justify-center cursor-pointer transition-colors ${
                  active
                    ? 'bg-[#27315A] text-[#FAF8F3]'
                    : 'bg-white/70 text-[#242329] border border-[#27315A]/15 hover:bg-white'
                }`}
                title={sz.label}
              >
                <span
                  className={`${sz.dotClass} rounded-full ${
                    active ? 'bg-[#FAF8F3]' : 'bg-[#242329]'
                  }`}
                />
              </button>
            );
          })}

          <button
            type="button"
            aria-label="Eraser"
            aria-pressed={eraserMode}
            onClick={() => worldStore.setEraserMode(!eraserMode)}
            className={`w-7 h-7 rounded-full flex items-center justify-center cursor-pointer transition-colors ${
              eraserMode
                ? 'bg-[#27315A] text-[#FAF8F3]'
                : 'bg-white/70 text-[#242329] border border-[#27315A]/15 hover:bg-white'
            }`}
            title="Eraser"
          >
            <Eraser className="w-3.5 h-3.5" />
          </button>
        </div>

        <span className="h-4 w-px bg-[#27315A]/15 shrink-0" />

        {/* 4 Ink Swatches */}
        <div className="flex items-center gap-1 shrink-0">
          {INK_SWATCHES.map((swatch) => {
            const active = !eraserMode && inkColor === swatch.color;
            return (
              <button
                key={swatch.color}
                type="button"
                aria-label={swatch.label}
                aria-pressed={active}
                onClick={() => worldStore.setInkColor(swatch.color)}
                className={`w-6 h-6 rounded-full border border-[#242329]/30 cursor-pointer transition-transform ${
                  active ? 'scale-110 ring-2 ring-[#27315A] ring-offset-1' : ''
                }`}
                style={{ backgroundColor: swatch.color }}
                title={swatch.label}
              />
            );
          })}
        </div>

        <span className="h-4 w-px bg-[#27315A]/15 shrink-0" />

        {/* Templates Popover Trigger */}
        <button
          type="button"
          data-testid="draw-templates-popover-btn"
          aria-expanded={openPopover === 'templates'}
          onClick={() =>
            setOpenPopover((p) => (p === 'templates' ? 'none' : 'templates'))
          }
          className={`h-7 px-2.5 rounded-full text-xs font-medium flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
            openPopover === 'templates'
              ? 'bg-[#27315A] text-[#FAF8F3]'
              : 'text-[#27315A] hover:bg-[#27315A]/8'
          }`}
          title="Templates & Save"
        >
          <LayoutGrid className="w-3.5 h-3.5 shrink-0" />
          <span className="hidden sm:inline">Templates</span>
        </button>

        {/* Undo / Clear */}
        <button
          type="button"
          aria-label="Undo stroke"
          onClick={() => currentBridge()?.undo()}
          className="w-7 h-7 rounded-full text-[#27315A] hover:bg-[#27315A]/8 flex items-center justify-center shrink-0 cursor-pointer"
          title="Undo"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          aria-label="Clear canvas"
          onClick={() => {
            soundEngine.unlock();
            currentBridge()?.clear();
            worldStore.reactStudioAction('clear_canvas');
          }}
          className="w-7 h-7 rounded-full text-[#27315A] hover:bg-[#27315A]/8 flex items-center justify-center shrink-0 cursor-pointer"
          title="Clear"
        >
          <Trash2 className="w-3.5 h-3.5" />
        </button>

        <span className="h-4 w-px bg-[#27315A]/15 shrink-0" />

        {/* Show Mi */}
        <button
          type="button"
          data-testid="show-mi-drawing-btn"
          onClick={() => {
            soundEngine.unlock();
            setOpenPopover('none');
            worldStore.setDrawMode(false);
            void miCortexRuntime.showDrawingToMi(activeCanvas);
          }}
          className="h-7 px-2.5 rounded-full bg-[#27315A] text-[#FAF8F3] hover:bg-[#1f274a] text-xs font-medium flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Sparkles className="w-3.5 h-3.5 shrink-0" />
          <span>Show Mi</span>
        </button>

        {/* Teach Popover Button */}
        <button
          type="button"
          data-testid="draw-toolbar-quick-teach-btn"
          aria-expanded={openPopover === 'teach'}
          onClick={() => setOpenPopover((p) => (p === 'teach' ? 'none' : 'teach'))}
          className={`h-7 px-2.5 rounded-full text-xs font-medium flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
            openPopover === 'teach'
              ? 'bg-[#27315A] text-[#FAF8F3]'
              : 'border border-[#27315A]/20 text-[#27315A] hover:bg-[#27315A]/8'
          }`}
          title="Teach Mi what you drew"
        >
          <Tag className="w-3.5 h-3.5 shrink-0" />
          <span>Teach</span>
        </button>

        {/* Done */}
        <button
          type="button"
          aria-label="Done drawing"
          data-testid="draw-done-btn"
          onClick={() => {
            setOpenPopover('none');
            worldStore.setDrawMode(false);
          }}
          className="h-7 px-2.5 rounded-full bg-white/80 border border-[#27315A]/18 text-[#242329] hover:bg-white text-xs font-medium flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
          title="Exit Draw Mode"
        >
          <Check className="w-3.5 h-3.5 shrink-0" />
          <span className="hidden sm:inline">Done</span>
        </button>
      </div>

      {/* Templates & Save Popover */}
      {openPopover === 'templates' && (
        <div
          data-testid="draw-templates-popover"
          className="rounded-2xl frosted-paper-surface p-2 flex flex-wrap items-center justify-center gap-1.5 animate-whisper-fade"
        >
          <button
            type="button"
            onClick={() => {
              soundEngine.unlock();
              currentBridge()?.applyStamp('grid');
              worldStore.reactStudioAction('stamp_grid');
              setOpenPopover('none');
            }}
            className="px-2.5 py-1.5 rounded-full bg-white/80 border border-[#27315A]/15 hover:bg-white text-xs font-medium text-[#242329] flex items-center gap-1 whitespace-nowrap cursor-pointer"
          >
            <Grid3x3 className="w-3.5 h-3.5 text-[#27315A]" />
            <span>3x3 Grid</span>
          </button>
          <button
            type="button"
            onClick={() => {
              soundEngine.unlock();
              currentBridge()?.applyStamp('hangman');
              worldStore.reactStudioAction('stamp_hangman');
              setOpenPopover('none');
            }}
            className="px-2.5 py-1.5 rounded-full bg-white/80 border border-[#27315A]/15 hover:bg-white text-xs font-medium text-[#242329] whitespace-nowrap cursor-pointer"
          >
            Hangman
          </button>
          <button
            type="button"
            onClick={() => {
              soundEngine.unlock();
              currentBridge()?.applyStamp('star');
              worldStore.reactStudioAction('stamp_star');
              setOpenPopover('none');
            }}
            className="px-2.5 py-1.5 rounded-full bg-white/80 border border-[#27315A]/15 hover:bg-white text-xs font-medium text-[#242329] flex items-center gap-1 whitespace-nowrap cursor-pointer"
          >
            <Star className="w-3.5 h-3.5 text-[#27315A]" />
            <span>Star Dots</span>
          </button>
          <button
            type="button"
            onClick={() => {
              soundEngine.unlock();
              currentBridge()?.applyStamp('blank');
              worldStore.reactStudioAction('clear_canvas');
              setOpenPopover('none');
            }}
            className="px-2.5 py-1.5 rounded-full bg-white/80 border border-[#27315A]/15 hover:bg-white text-xs font-medium text-[#242329] whitespace-nowrap cursor-pointer"
          >
            Blank
          </button>
          <span className="h-4 w-px bg-[#27315A]/15" />
          <button
            type="button"
            aria-label="Save sketch to Notebook"
            onClick={() => {
              soundEngine.unlock();
              worldStore.saveCurrentSketch(activeCanvas);
              setOpenPopover('none');
            }}
            className="px-2.5 py-1.5 rounded-full bg-[#27315A] text-[#FAF8F3] text-xs font-medium flex items-center gap-1 whitespace-nowrap cursor-pointer"
          >
            <Bookmark className="w-3.5 h-3.5" />
            <span>Save</span>
          </button>
        </div>
      )}

      {/* Compact Teach Mi Popover */}
      {openPopover === 'teach' && (
        <div
          data-testid="draw-teach-popover"
          className="w-[min(360px,calc(100vw-24px))] rounded-2xl frosted-paper-surface p-3 space-y-2 animate-whisper-fade"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-[#27315A]">
              Teach Mi this {activeCanvas === 'easel' ? 'easel' : 'floor'} sketch
            </span>
            <button
              type="button"
              aria-label="Close Teach popover"
              onClick={() => setOpenPopover('none')}
              className="p-1 rounded-full text-[#27315A]/60 hover:bg-[#27315A]/10 cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <form onSubmit={(e) => void handleTeachFromPopover(e)} className="flex items-center gap-1.5">
            <input
              type="text"
              autoFocus
              data-testid="draw-toolbar-label-input"
              value={drawLabel}
              onChange={(e) => setDrawLabel(e.target.value)}
              placeholder="Name this sketch (e.g. cat, moon)..."
              aria-label="Label this drawing"
              maxLength={28}
              className="flex-1 min-w-0 px-2.5 py-1.5 rounded-xl bg-white/85 border border-[#27315A]/18 font-sketch-mono text-xs text-[#242329] placeholder:text-[#27315A]/45 focus:outline-none focus:border-[#27315A]"
            />
            <button
              type="submit"
              data-testid="draw-toolbar-teach-btn"
              disabled={!drawLabel.trim()}
              className="px-3 py-1.5 rounded-xl bg-[#27315A] text-[#FAF8F3] hover:bg-[#1f274a] disabled:opacity-35 text-xs font-medium whitespace-nowrap cursor-pointer shrink-0"
            >
              Teach
            </button>
          </form>
          {teachNotice && (
            <p className="text-[11px] text-[#27315A] bg-[#27315A]/8 px-2.5 py-1 rounded-lg">
              {teachNotice}
            </p>
          )}
          {recentTaught.length > 0 && (
            <div className="flex flex-wrap items-center gap-1">
              <span className="text-[10px] text-[#27315A]/55 mr-0.5">Recent:</span>
              {recentTaught.map((chip) => (
                <button
                  key={chip.id}
                  type="button"
                  onClick={() => {
                    soundEngine.unlock();
                    void miCortexRuntime.teachCurrentCanvasByLabel(chip.label, activeCanvas);
                    setTeachNotice(`Updated "${chip.label}"`);
                  }}
                  className="px-2 py-0.5 rounded-full bg-white/80 border border-[#27315A]/15 text-[10.5px] text-[#242329] hover:border-[#27315A]/40 cursor-pointer"
                >
                  {chip.label}
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
