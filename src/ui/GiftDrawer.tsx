import { useState, type FormEvent } from 'react';
import {
  Armchair,
  Bell,
  Bug,
  Camera,
  Circle,
  Coffee,
  Dices,
  Flower2,
  Hand,
  Home,
  Music,
  Music2,
  RotateCw,
  Send,
  Sparkles,
  StickyNote,
  Telescope,
  Wind,
  X,
} from 'lucide-react';
import type { BuiltInPropKind } from '../types';
import { worldStore, useWorldStore } from '../store/worldStore';
import { LANDMARKS } from '../utils/navigation';
import { actionRunner } from '../ai/actionRunner';
import { soundEngine } from '../audio/soundEngine';

const BUILTIN_GIFTS: {
  kind: BuiltInPropKind;
  label: string;
  caption: string;
  icon: typeof Music;
  featured?: boolean;
}[] = [
  {
    kind: 'ball',
    label: 'Gray Ball',
    caption: 'roll & bounce',
    icon: Circle,
  },
  {
    kind: 'dice',
    label: 'Paper Die',
    caption: 'roll 1 to 6',
    icon: Dices,
  },
  {
    kind: 'ukulele',
    label: 'Ukulele',
    caption: 'quiet chords',
    icon: Music2,
  },
  {
    kind: 'bubble_wand',
    label: 'Bubbles',
    caption: 'float & pop',
    icon: Sparkles,
  },
  {
    kind: 'camera',
    label: 'Camera',
    caption: 'snap & pose',
    icon: Camera,
  },
  {
    kind: 'paper_plane',
    label: 'Glider',
    caption: 'drift & loop',
    icon: Send,
  },
  {
    kind: 'teacup',
    label: 'Tea Cup',
    caption: 'quiet steam',
    icon: Coffee,
  },
  {
    kind: 'sticky_note',
    label: 'Signpost',
    caption: 'paper note',
    icon: StickyNote,
  },
  {
    kind: 'pinwheel',
    label: 'Pinwheel',
    caption: 'slow spin',
    icon: Wind,
  },
  {
    kind: 'bell',
    label: 'Small Bell',
    caption: 'calls mi',
    icon: Bell,
  },
  {
    kind: 'telescope',
    label: 'Telescope',
    caption: 'watch sky',
    icon: Telescope,
  },
];

/**
 * Monochrome Paper Pocket Drawer:
 * Trigger quick Pip gestures & hat toggle, drop any of 12 monochrome ink-outlined objects
 * (including the color-blooming Carousel Music Box), or craft a custom paper cutout standee.
 */
export function GiftDrawer() {
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  const props = useWorldStore((s) => s.props);
  const wearHat = useWorldStore((s) => s.settings.wearHat);
  const gazeboEnabled = useWorldStore((s) => s.settings.gazeboEnabled);
  const heldProp = useWorldStore((s) => s.heldProp);
  const caughtButterfly = useWorldStore((s) => s.caughtButterfly);
  const [noteInput, setNoteInput] = useState('');
  const [customIdea, setCustomIdea] = useState('');
  const [showNoteField, setShowNoteField] = useState(false);

  if (activeDrawer !== 'gift') return null;

  const removableProps = props.filter((p) => p.id !== 'ball_welcome');

  const handleDropGift = (kind: BuiltInPropKind) => {
    soundEngine.unlock();
    if (kind === 'music_box') {
      worldStore.windCarousel('user');
      worldStore.setActiveDrawer('none');
      worldStore.setAutoCameraTarget([LANDMARKS.carousel.x, 0.5, LANDMARKS.carousel.z]);
      return;
    }
    if (kind === 'sticky_note' && !showNoteField) {
      setShowNoteField(true);
      return;
    }
    const created = worldStore.spawnBuiltInProp(kind, noteInput);
    setNoteInput('');
    setShowNoteField(false);
    worldStore.setActiveDrawer('none');
    worldStore.setAutoCameraTarget([
      created.position[0],
      0.5,
      created.position[2],
    ]);
  };

  const handleCustomSubmit = (e: FormEvent) => {
    e.preventDefault();
    const idea = customIdea.trim();
    if (!idea) return;
    soundEngine.unlock();
    setCustomIdea('');
    worldStore.setActiveDrawer('none');
    actionRunner.handleTurn(`here, i made a small paper gift: ${idea}`);
  };

  return (
    <div
      role="dialog"
      aria-label="Pocket and Toys"
      data-testid="gift-drawer"
      className="fixed bottom-32 sm:bottom-36 left-1/2 -translate-x-1/2 z-30 w-[min(450px,calc(100vw-24px))] max-h-[70vh] overflow-y-auto sketch-scroll rounded-xl ink-paper p-4 flex flex-col gap-3"
    >
      <div className="flex items-center justify-between">
        <div>
          <h2 className="font-sketch-mono text-sm font-semibold text-[#242329]">
            pocket objects
          </h2>
          <p className="text-[11px] text-[#6c6a74] font-sketch-mono">
            tap objects to use · wind music box for color · drag to move
          </p>
        </div>
        <button
          type="button"
          aria-label="Close Pocket drawer"
          onClick={() => worldStore.setActiveDrawer('none')}
          className="min-h-[36px] min-w-[36px] flex items-center justify-center rounded-lg hover:bg-[#e5e2da] cursor-pointer"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Quick Play with Pip Row */}
      <div className="grid grid-cols-4 gap-1.5 pb-2.5 border-b border-[#242329]/16">
        <button
          type="button"
          onClick={() => {
            soundEngine.unlock();
            worldStore.doQuickEmote('wave', 'happy');
            worldStore.setActiveDrawer('none');
          }}
          className="py-2 px-1.5 rounded-lg ink-btn text-xs font-medium flex items-center justify-center gap-1 whitespace-nowrap cursor-pointer"
        >
          <Hand className="w-3.5 h-3.5 text-[#313466] shrink-0" />
          <span>Wave</span>
        </button>
        <button
          type="button"
          onClick={() => {
            soundEngine.unlock();
            worldStore.doQuickEmote('spin', 'happy');
            worldStore.setActiveDrawer('none');
          }}
          className="py-2 px-1.5 rounded-lg ink-btn text-xs font-medium flex items-center justify-center gap-1 whitespace-nowrap cursor-pointer"
        >
          <RotateCw className="w-3.5 h-3.5 text-[#313466] shrink-0" />
          <span>Spin</span>
        </button>
        <button
          type="button"
          data-testid="quick-toggle-hat"
          onClick={() => {
            soundEngine.unlock();
            worldStore.toggleHat();
          }}
          className={`py-2 px-1.5 rounded-lg text-xs font-medium flex items-center justify-center gap-1 whitespace-nowrap cursor-pointer ${
            wearHat ? 'ink-btn-active' : 'ink-btn'
          }`}
        >
          <span>{wearHat ? 'Hat: On' : 'Hat: Off'}</span>
        </button>
        <button
          type="button"
          onClick={() => {
            soundEngine.unlock();
            worldStore.doQuickEmote('sit', 'sad');
            worldStore.setActiveDrawer('none');
          }}
          className="py-2 px-1.5 rounded-lg ink-btn text-xs font-medium flex items-center justify-center gap-1 whitespace-nowrap cursor-pointer"
        >
          <Armchair className="w-3.5 h-3.5 text-[#5a2f52] shrink-0" />
          <span>Bench</span>
        </button>
      </div>

      {/* Project Carousel Story Props Row */}
      <div className="space-y-1.5 pb-2.5 border-b border-[#242329]/16">
        <div className="grid grid-cols-5 gap-1.5">
          <button
            type="button"
            data-testid="pocket-wind-carousel"
            onClick={() => {
              soundEngine.unlock();
              worldStore.windCarousel('user');
              worldStore.setActiveDrawer('none');
            }}
            className="py-2 px-1 rounded-lg ink-btn text-[11px] font-medium flex flex-col items-center justify-center gap-0.5 cursor-pointer"
          >
            <Music className="w-3.5 h-3.5 text-[#c94a58]" />
            <span>Carousel</span>
          </button>
          <button
            type="button"
            data-testid="pocket-toggle-net"
            onClick={() => {
              soundEngine.unlock();
              worldStore.equipHeldProp(heldProp === 'net' ? 'none' : 'net', 'user');
              worldStore.setActiveDrawer('none');
            }}
            className={`py-2 px-1 rounded-lg text-[11px] font-medium flex flex-col items-center justify-center gap-0.5 cursor-pointer ${
              heldProp === 'net' ? 'ink-btn-active' : 'ink-btn'
            }`}
          >
            <Bug className="w-3.5 h-3.5" />
            <span>Net</span>
          </button>
          <button
            type="button"
            data-testid="pocket-cozy-tea"
            onClick={() => {
              soundEngine.unlock();
              worldStore.equipHeldProp(heldProp === 'tea' ? 'none' : 'tea', 'user');
              worldStore.setActiveDrawer('none');
            }}
            className={`py-2 px-1 rounded-lg text-[11px] font-medium flex flex-col items-center justify-center gap-0.5 cursor-pointer ${
              heldProp === 'tea' ? 'ink-btn-active' : 'ink-btn'
            }`}
          >
            <Coffee className="w-3.5 h-3.5" />
            <span>Tea</span>
          </button>
          <button
            type="button"
            data-testid="pocket-water-garden"
            onClick={() => {
              soundEngine.unlock();
              worldStore.bloomFlowerGarden('user');
              worldStore.setActiveDrawer('none');
            }}
            className="py-2 px-1 rounded-lg ink-btn text-[11px] font-medium flex flex-col items-center justify-center gap-0.5 cursor-pointer"
          >
            <Flower2 className="w-3.5 h-3.5 text-[#5b8a57]" />
            <span>Garden</span>
          </button>
          <button
            type="button"
            data-testid="pocket-toggle-gazebo"
            onClick={() => {
              soundEngine.unlock();
              worldStore.toggleGazebo('user');
              worldStore.setActiveDrawer('none');
            }}
            className={`py-2 px-1 rounded-lg text-[11px] font-medium flex flex-col items-center justify-center gap-0.5 cursor-pointer ${
              gazeboEnabled ? 'ink-btn-active' : 'ink-btn'
            }`}
          >
            <Home className="w-3.5 h-3.5" />
            <span>Gazebo</span>
          </button>
        </div>

        {caughtButterfly && (
          <button
            type="button"
            data-testid="pocket-release-butterfly"
            onClick={() => {
              soundEngine.unlock();
              worldStore.releaseCaughtButterfly();
              worldStore.setActiveDrawer('none');
            }}
            className="w-full py-2 px-3 rounded-lg ink-btn-sage text-xs font-sketch-mono flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>Release caught butterfly</span>
          </button>
        )}
      </div>

      {/* 12 Built-in Interactive Objects */}
      <div className="grid grid-cols-3 gap-2">
        {BUILTIN_GIFTS.map((item) => {
          const Icon = item.icon;
          return (
            <button
              key={item.kind}
              type="button"
              data-testid={`spawn-${item.kind}`}
              onClick={() => handleDropGift(item.kind)}
              className={`p-2 rounded-lg ink-btn flex flex-col items-center text-center gap-0.5 cursor-pointer ${
                item.featured ? 'border-[#313466] bg-white' : ''
              }`}
            >
              <Icon
                className={`w-4 h-4 mb-0.5 ${
                  item.featured ? 'text-[#5a2f52]' : 'text-[#313466]'
                }`}
              />
              <span className="text-xs font-medium text-[#242329] whitespace-nowrap">
                {item.label}
              </span>
              <span className="text-[10px] font-sketch-mono text-[#6c6a74] leading-tight">
                {item.caption}
              </span>
            </button>
          );
        })}
      </div>

      {/* Optional Signpost Text Sub-Form */}
      {showNoteField && (
        <div className="flex items-center gap-1.5 pt-2 border-t border-[#242329]/16">
          <input
            type="text"
            value={noteInput}
            onChange={(e) => setNoteInput(e.target.value)}
            placeholder="write signpost text..."
            aria-label="Signpost text"
            maxLength={60}
            className="flex-1 min-w-0 px-3 py-2 text-xs font-sketch-mono rounded-lg bg-white border border-[#242329]/45 focus:outline-none"
          />
          <button
            type="button"
            onClick={() => handleDropGift('sticky_note')}
            className="px-3 py-2 text-xs font-medium rounded-lg ink-btn-active whitespace-nowrap cursor-pointer"
          >
            Place Sign
          </button>
        </div>
      )}

      {/* Placed toys on the ground — 1-tap remove any toy (e.g. paper plane) */}
      {removableProps.length > 0 && (
        <div className="pt-2 border-t border-[#242329]/16 space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-sketch-mono text-[#6c6a74]">
              placed toys ({removableProps.length}) · tap × to remove
            </span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {removableProps.map((p) => (
              <button
                key={p.id}
                type="button"
                data-testid={`remove-prop-${p.id}`}
                onClick={() => {
                  soundEngine.unlock();
                  soundEngine.playPaperPop();
                  worldStore.removeProp(p.id);
                }}
                className="px-2 py-1 rounded-full bg-white border border-[#242329]/30 hover:border-[#9e2a2b] hover:text-[#9e2a2b] text-[11px] font-sketch-mono text-[#242329] inline-flex items-center gap-1 cursor-pointer"
              >
                <span className="max-w-[120px] truncate">{p.name}</span>
                <X className="w-3 h-3 shrink-0" />
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Custom Paper Cutout Summoner */}
      <form
        onSubmit={handleCustomSubmit}
        className="pt-2.5 border-t border-[#242329]/16 flex flex-col gap-1.5"
      >
        <label
          htmlFor="custom-gift-input"
          className="text-xs font-sketch-mono text-[#6c6a74]"
        >
          fold a paper cutout (summons a monochrome standee)
        </label>
        <div className="flex items-center gap-1.5">
          <input
            id="custom-gift-input"
            type="text"
            value={customIdea}
            onChange={(e) => setCustomIdea(e.target.value)}
            placeholder="small ghost, teacup, rainy cat..."
            maxLength={60}
            className="flex-1 min-w-0 px-3 py-2 text-xs font-sketch-mono rounded-lg bg-white border border-[#242329]/45 placeholder:text-[#86838f] focus:outline-none"
          />
          <button
            type="submit"
            disabled={!customIdea.trim()}
            className="min-h-[38px] px-3 rounded-lg ink-btn-sage text-xs font-medium flex items-center gap-1 whitespace-nowrap disabled:opacity-40 cursor-pointer"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>Make</span>
          </button>
        </div>
      </form>
    </div>
  );
}
