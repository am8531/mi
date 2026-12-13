import { useRef, useState, type FormEvent } from 'react';
import {
  Bookmark,
  Check,
  Eraser,
  Grid3x3,
  RotateCcw,
  Sparkles,
  Star,
  Tag,
  Trash2,
} from 'lucide-react';
import type { BrushSize, InkColor } from '../types';
import { worldStore, useWorldStore } from '../store/worldStore';
import { miCortexRuntime } from '../brain/miCortexRuntime';
import { soundEngine } from '../audio/soundEngine';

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
 * Slim floating monochrome paper-and-ink toolbar visible when Draw Mode is active.
 */
export function DrawToolbar() {
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeCanvas = useWorldStore((s) => s.activeCanvas);
  const inkColor = useWorldStore((s) => s.inkColor);
  const brushSize = useWorldStore((s) => s.brushSize);
  const eraserMode = useWorldStore((s) => s.eraserMode);
  const [drawLabel, setDrawLabel] = useState('');
  const teachInputRef = useRef<HTMLInputElement | null>(null);

  if (!drawMode) return null;

  const currentBridge = () => worldStore.canvases[activeCanvas];

  const handleTeachFromToolbar = (e: FormEvent) => {
    e.preventDefault();
    const label = drawLabel.trim();
    if (!label) return;
    soundEngine.unlock();
    void miCortexRuntime.teachCurrentCanvasByLabel(label, activeCanvas);
    setDrawLabel('');
  };

  const handleQuickTeachClick = () => {
    soundEngine.unlock();
    const label = drawLabel.trim();
    if (label) {
      void miCortexRuntime.teachCurrentCanvasByLabel(label, activeCanvas);
      setDrawLabel('');
      return;
    }
    teachInputRef.current?.focus();
  };

  return (
    <div
      role="toolbar"
      aria-label="Drawing tools"
      data-testid="draw-toolbar"
      className="fixed top-3 left-1/2 -translate-x-1/2 z-20 w-[min(620px,calc(100vw-24px))] rounded-xl ink-card p-2 flex flex-col gap-2"
    >
      {/* Row 1: Floor/Easel target + Inks + Brush Weights + Eraser + Undo + Clear */}
      <div className="flex items-center justify-between gap-1.5 flex-wrap">
        <div className="flex items-center gap-0.5 p-0.5 rounded-lg bg-[#e5e2da]/70 border border-[#242329]/20">
          <button
            type="button"
            onClick={() => worldStore.setActiveCanvas('floor')}
            className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
              activeCanvas === 'floor'
                ? 'bg-[#242329] text-[#f8f7f3]'
                : 'text-[#242329] hover:bg-white'
            }`}
          >
            Floor
          </button>
          <button
            type="button"
            onClick={() => worldStore.setActiveCanvas('easel')}
            className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
              activeCanvas === 'easel'
                ? 'bg-[#242329] text-[#f8f7f3]'
                : 'text-[#242329] hover:bg-white'
            }`}
          >
            Easel
          </button>
        </div>

        {/* 4 Ink color swatches */}
        <div className="flex items-center gap-1.5">
          {INK_SWATCHES.map((swatch) => {
            const active = !eraserMode && inkColor === swatch.color;
            return (
              <button
                key={swatch.color}
                type="button"
                aria-label={swatch.label}
                aria-pressed={active}
                onClick={() => worldStore.setInkColor(swatch.color)}
                className={`w-7 h-7 rounded-full flex items-center justify-center border border-[#242329]/40 cursor-pointer transition-transform ${
                  active ? 'scale-110 ring-2 ring-[#313466] ring-offset-1' : ''
                }`}
                style={{ backgroundColor: swatch.color }}
                title={swatch.label}
              />
            );
          })}
        </div>

        {/* 3 Brush weights + Eraser */}
        <div className="flex items-center gap-1">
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
                className={`min-h-[34px] min-w-[34px] rounded-lg border border-[#242329]/30 flex items-center justify-center cursor-pointer transition-colors ${
                  active
                    ? 'bg-[#242329] text-[#f8f7f3]'
                    : 'bg-white text-[#242329] hover:bg-[#e5e2da]'
                }`}
                title={sz.label}
              >
                <span
                  className={`${sz.dotClass} rounded-full ${
                    active ? 'bg-[#f8f7f3]' : 'bg-[#242329]'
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
            className={`min-h-[34px] min-w-[34px] px-2 rounded-lg ink-btn flex items-center justify-center cursor-pointer ${
              eraserMode ? 'ink-btn-active' : ''
            }`}
            title="Eraser"
          >
            <Eraser className="w-4 h-4" />
          </button>
        </div>

        {/* Undo & Clear */}
        <div className="flex items-center gap-1">
          <button
            type="button"
            aria-label="Undo stroke"
            onClick={() => currentBridge()?.undo()}
            className="min-h-[34px] min-w-[34px] rounded-lg ink-btn flex items-center justify-center cursor-pointer"
            title="Undo"
          >
            <RotateCcw className="w-4 h-4" />
          </button>
          <button
            type="button"
            aria-label="Clear canvas"
            onClick={() => {
              soundEngine.unlock();
              currentBridge()?.clear();
              worldStore.reactStudioAction('clear_canvas');
            }}
            className="min-h-[34px] min-w-[34px] rounded-lg ink-btn flex items-center justify-center cursor-pointer"
            title="Clear"
          >
            <Trash2 className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Row 2: 4 Quick Stamps + Save + Show Pip + Done */}
      <div className="flex items-center justify-between gap-1.5 flex-wrap border-t border-[#242329]/16 pt-1.5">
        <div className="flex items-center gap-1 flex-wrap">
          <button
            type="button"
            onClick={() => {
              soundEngine.unlock();
              currentBridge()?.applyStamp('grid');
              worldStore.reactStudioAction('stamp_grid');
            }}
            className="px-2 py-1.5 rounded-lg ink-btn text-[11px] font-sketch-mono flex items-center gap-1 whitespace-nowrap cursor-pointer"
          >
            <Grid3x3 className="w-3.5 h-3.5" />
            <span>3x3 Grid</span>
          </button>
          <button
            type="button"
            onClick={() => {
              soundEngine.unlock();
              currentBridge()?.applyStamp('hangman');
              worldStore.reactStudioAction('stamp_hangman');
            }}
            className="px-2 py-1.5 rounded-lg ink-btn text-[11px] font-sketch-mono whitespace-nowrap cursor-pointer"
          >
            Hangman
          </button>
          <button
            type="button"
            onClick={() => {
              soundEngine.unlock();
              currentBridge()?.applyStamp('star');
              worldStore.reactStudioAction('stamp_star');
            }}
            className="px-2 py-1.5 rounded-lg ink-btn text-[11px] font-sketch-mono flex items-center gap-1 whitespace-nowrap cursor-pointer"
          >
            <Star className="w-3.5 h-3.5" />
            <span>Star Dots</span>
          </button>
          <button
            type="button"
            onClick={() => {
              soundEngine.unlock();
              currentBridge()?.applyStamp('blank');
              worldStore.reactStudioAction('clear_canvas');
            }}
            className="px-2 py-1.5 rounded-lg ink-btn text-[11px] font-sketch-mono whitespace-nowrap cursor-pointer"
          >
            Blank
          </button>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            aria-label="Save sketch to Notebook"
            onClick={() => {
              soundEngine.unlock();
              worldStore.saveCurrentSketch(activeCanvas);
            }}
            className="px-2 py-1.5 rounded-lg ink-btn text-[11px] font-medium flex items-center gap-1 whitespace-nowrap cursor-pointer"
            title="Save sketch to Notebook"
          >
            <Bookmark className="w-3.5 h-3.5" />
            <span>Save</span>
          </button>

          <button
            type="button"
            data-testid="draw-toolbar-quick-teach-btn"
            aria-label="Teach Mi this drawing"
            onClick={handleQuickTeachClick}
            className="px-2 py-1.5 rounded-lg ink-btn text-[11px] font-medium flex items-center gap-1 whitespace-nowrap cursor-pointer text-[#313466]"
            title="Teach Mi what you drew (Slot 2 EmbeddingGemma 2)"
          >
            <Tag className="w-3.5 h-3.5" />
            <span>Teach Mi</span>
          </button>

          <button
            type="button"
            data-testid="show-mi-drawing-btn"
            onClick={() => {
              soundEngine.unlock();
              worldStore.setDrawMode(false);
              void miCortexRuntime.showDrawingToMi(activeCanvas);
            }}
            className="px-2.5 py-1.5 rounded-lg ink-btn-active text-[11px] font-medium flex items-center gap-1 whitespace-nowrap cursor-pointer"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>Show Mi</span>
          </button>

          <button
            type="button"
            aria-label="Done drawing"
            onClick={() => worldStore.setDrawMode(false)}
            className="p-1.5 rounded-lg ink-btn flex items-center justify-center cursor-pointer"
            title="Exit Draw Mode"
          >
            <Check className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Row 3: Optional direct "Label this drawing" + Teach button inside Draw Mode */}
      <form
        onSubmit={handleTeachFromToolbar}
        className="flex items-center gap-1.5 border-t border-[#242329]/12 pt-1.5"
      >
        <Tag className="w-3.5 h-3.5 text-[#313466] shrink-0" />
        <input
          ref={teachInputRef}
          type="text"
          data-testid="draw-toolbar-label-input"
          value={drawLabel}
          onChange={(e) => setDrawLabel(e.target.value)}
          placeholder="Label this drawing (optional)..."
          aria-label="Label this drawing"
          maxLength={28}
          className="flex-1 min-w-0 px-2 py-1 rounded-md bg-white border border-[#242329]/25 font-sketch-mono text-[11px] text-[#242329] placeholder:text-[#86838f] focus:outline-none focus:border-[#313466]"
        />
        <button
          type="submit"
          data-testid="draw-toolbar-teach-btn"
          disabled={!drawLabel.trim()}
          className="px-2.5 py-1 rounded-md bg-[#242329] text-[#f8f7f3] hover:bg-[#313466] disabled:opacity-35 font-sketch-mono text-[10px] font-semibold whitespace-nowrap cursor-pointer shrink-0"
        >
          Teach
        </button>
      </form>
    </div>
  );
}
