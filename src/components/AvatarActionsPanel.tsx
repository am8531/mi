import {
  Armchair,
  ArrowDown,
  ArrowUp,
  Brush,
  Camera,
  Check,
  Eye,
  Footprints,
  Gamepad2,
  Hand,
  Heart,
  Palette,
  Pin,
  PinOff,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Smile,
  Sparkles,
  UserPlus,
  Users,
  X,
} from 'lucide-react';
import type { ComponentType } from 'react';
import {
  AVATAR_ACTION_REGISTRY,
  DEFAULT_AVATAR_SHORTCUT_ANCHOR,
  DEFAULT_AVATAR_SHORTCUT_LAYOUT,
  DEFAULT_AVATAR_SHORTCUT_SCALE,
  DEFAULT_AVATAR_SHORTCUT_STYLE,
  DEFAULT_PINNED_AVATAR_SHORTCUTS,
  MAX_PINNED_SHORTCUTS,
  reorderPinnedShortcut,
  togglePinShortcut,
  type AvatarActionId,
  type AvatarShortcutAnchor,
  type AvatarShortcutLayout,
  type AvatarShortcutStyle,
} from '../character/avatarActionRegistry';
import {
  AVATAR_COAT_PALETTES,
  AVATAR_HAIR_PALETTES,
  AVATAR_SCARF_PALETTES,
  miTuneStore,
  useMiTuneConfig,
  type AvatarHairStyle,
} from '../config/miTuneConfig';
import { notifyAvatarLookChanged } from '../character/userAvatarState';
import { soundEngine } from '../audio/soundEngine';

export type AvatarPanelTab = 'actions' | 'shortcuts';

export const AVATAR_ACTION_ICONS: Record<
  AvatarActionId,
  ComponentType<{ className?: string }>
> = {
  call_mi: UserPlus,
  hug: Heart,
  follow_me: Footprints,
  wave: Hand,
  sit: Armchair,
  sit_together: Users,
  toggle_pov: Eye,
  together_cam: Camera,
  clap: Sparkles,
  bow_nod: Smile,
  spin: RefreshCw,
  ask_draw: Brush,
  toggle_joystick: Gamepad2,
  look_customize: Palette,
};

const HAIR_STYLE_OPTIONS: ReadonlyArray<{ id: AvatarHairStyle; label: string }> = [
  { id: 'short_cropped', label: 'Short' },
  { id: 'messy_bob', label: 'Bob' },
  { id: 'long_wavy', label: 'Long' },
  { id: 'ponytail', label: 'Ponytail' },
];

const LAYOUT_OPTIONS: ReadonlyArray<{ id: AvatarShortcutLayout; label: string }> = [
  { id: 'row', label: 'Row' },
  { id: 'column', label: 'Column' },
  { id: 'grid2', label: '2-Col Grid' },
];

const ANCHOR_OPTIONS: ReadonlyArray<{ id: AvatarShortcutAnchor; label: string }> = [
  { id: 'bottom_left', label: 'Bottom Left' },
  { id: 'bottom_right', label: 'Bottom Right' },
  { id: 'left_edge', label: 'Left Edge' },
  { id: 'right_edge', label: 'Right Edge' },
  { id: 'top_right', label: 'Top Right' },
];

const STYLE_OPTIONS: ReadonlyArray<{ id: AvatarShortcutStyle; label: string }> = [
  { id: 'icon_text', label: 'Icon + Text' },
  { id: 'icon_only', label: 'Icon Only' },
  { id: 'compact', label: 'Compact' },
];

export interface AvatarActionsPanelProps {
  activeTab: AvatarPanelTab;
  onTabChange: (tab: AvatarPanelTab) => void;
  onClose: () => void;
  onExecuteAction: (actionId: AvatarActionId) => void;
  activeStates: Partial<Record<AvatarActionId, boolean>>;
  hugCooldownSec: number;
  isHugging: boolean;
}

export function AvatarActionsPanel({
  activeTab,
  onTabChange,
  onClose,
  onExecuteAction,
  activeStates,
  hugCooldownSec,
  isHugging,
}: AvatarActionsPanelProps) {
  const tuneCfg = useMiTuneConfig();
  const av = tuneCfg.avatar;
  const pinned = av.pinnedShortcuts;

  const handleTogglePin = (id: AvatarActionId) => {
    soundEngine.unlock();
    const next = togglePinShortcut(pinned, id);
    miTuneStore.updateParam('avatar', 'pinnedShortcuts', next);
    soundEngine.playPaperPop();
  };

  const handleReorder = (id: AvatarActionId, dir: -1 | 1) => {
    soundEngine.unlock();
    const next = reorderPinnedShortcut(pinned, id, dir);
    miTuneStore.updateParam('avatar', 'pinnedShortcuts', next);
    soundEngine.playPaperPop();
  };

  const handleResetDefaults = () => {
    soundEngine.unlock();
    miTuneStore.updateCategory('avatar', {
      pinnedShortcuts: [...DEFAULT_PINNED_AVATAR_SHORTCUTS],
      hugShortcutMigrated: true,
      shortcutLayout: DEFAULT_AVATAR_SHORTCUT_LAYOUT,
      shortcutAnchor: DEFAULT_AVATAR_SHORTCUT_ANCHOR,
      shortcutStyle: DEFAULT_AVATAR_SHORTCUT_STYLE,
      shortcutScale: DEFAULT_AVATAR_SHORTCUT_SCALE,
    });
    soundEngine.playPaperPop();
  };

  return (
    <div
      data-testid="avatar-actions-panel"
      role="dialog"
      aria-label="Avatar actions and shortcut customizer"
      onPointerDown={(e) => e.stopPropagation()}
      className="w-[min(342px,calc(100vw-24px))] max-h-[min(510px,calc(100dvh-195px))] flex flex-col rounded-2xl bg-[#fffdf8]/95 backdrop-blur-md border-[1.5px] border-[#1E2442]/80 shadow-[0_14px_34px_rgba(30,36,66,0.22)] overflow-hidden animate-whisper-fade"
    >
      {/* Header + 2-Tab Switcher */}
      <div className="px-3 pt-2.5 pb-2 border-b border-[#1E2442]/12 bg-[#FAF6EE]/90 shrink-0 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="font-sketch-mono text-[11px] font-bold tracking-tight text-[#1E2442]">
            avatar actions &amp; shortcuts
          </span>
          <button
            type="button"
            aria-label="Close avatar actions panel"
            data-testid="avatar-panel-close-btn"
            onClick={onClose}
            className="p-1 rounded-full hover:bg-[#1E2442]/10 text-[#1E2442]/75 cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>

        <div
          role="tablist"
          aria-label="Avatar panel tabs"
          className="grid grid-cols-2 gap-1 p-0.5 rounded-xl bg-[#1E2442]/8 border border-[#1E2442]/10"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'actions'}
            data-testid="avatar-panel-tab-actions"
            onClick={() => onTabChange('actions')}
            className={`py-1.5 px-2 rounded-lg font-sketch-mono text-[10.5px] font-semibold inline-flex items-center justify-center gap-1.5 transition-colors cursor-pointer ${
              activeTab === 'actions'
                ? 'bg-[#1E2442] text-[#FAF8F3] shadow-xs'
                : 'text-[#1E2442]/75 hover:text-[#1E2442]'
            }`}
          >
            <Sparkles className="w-3 h-3" />
            <span>Actions (14)</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'shortcuts'}
            data-testid="avatar-panel-tab-shortcuts"
            onClick={() => onTabChange('shortcuts')}
            className={`py-1.5 px-2 rounded-lg font-sketch-mono text-[10.5px] font-semibold inline-flex items-center justify-center gap-1.5 transition-colors cursor-pointer ${
              activeTab === 'shortcuts'
                ? 'bg-[#1E2442] text-[#FAF8F3] shadow-xs'
                : 'text-[#1E2442]/75 hover:text-[#1E2442]'
            }`}
          >
            <SlidersHorizontal className="w-3 h-3" />
            <span>Shortcuts &amp; Layout</span>
          </button>
        </div>
      </div>

      {/* Scrollable Body */}
      <div className="p-3 overflow-y-auto space-y-3">
        {activeTab === 'actions' ? (
          <>
            {/* All 14 Actions Grid */}
            <div
              data-testid="avatar-panel-actions-grid"
              className="grid grid-cols-2 gap-1.5"
            >
              {AVATAR_ACTION_REGISTRY.map((action) => {
                const Icon = AVATAR_ACTION_ICONS[action.id];
                const isActive = Boolean(activeStates[action.id]);
                const isHugAction = action.id === 'hug';
                const hugCooling = isHugAction && !isHugging && hugCooldownSec > 0;
                const displayLabel =
                  isHugAction && isHugging
                    ? 'Hugging…'
                    : hugCooling
                      ? `Hug (${hugCooldownSec}s)`
                      : action.id === 'toggle_pov' && isActive
                        ? '3rd Person'
                        : action.id === 'sit' && isActive
                          ? 'Stand Up'
                          : action.label;

                return (
                  <button
                    key={action.id}
                    type="button"
                    data-testid={`avatar-panel-action-${action.id}`}
                    aria-pressed={action.isToggle || isHugAction ? isActive : undefined}
                    disabled={hugCooling}
                    title={action.description}
                    onClick={() => onExecuteAction(action.id)}
                    className={`px-2.5 py-2 rounded-xl border text-left inline-flex items-center gap-2 font-sketch-mono text-[11px] font-medium transition-all cursor-pointer ${
                      isHugAction && isHugging
                        ? 'bg-[#b84c65] text-[#fffdf8] border-[#8c3248] shadow-[0_0_12px_rgba(184,76,101,0.35)]'
                        : isActive
                          ? 'bg-[#1E2442] text-[#FAF8F3] border-[#1E2442]'
                          : hugCooling
                            ? 'bg-[#f4f1ea] text-[#8a8896] border-[#1E2442]/15 cursor-not-allowed'
                            : 'bg-white text-[#1E2442] border-[#1E2442]/20 hover:bg-[#f4efe5] hover:border-[#1E2442]/45'
                    }`}
                  >
                    <Icon
                      className={`w-3.5 h-3.5 shrink-0 ${
                        isHugAction && !isHugging && !hugCooling ? 'text-[#b84c65]' : ''
                      }`}
                    />
                    <span className="truncate flex-1">{displayLabel}</span>
                    {action.isToggle && isActive && (
                      <span className="text-[9px] uppercase tracking-wider opacity-85">ON</span>
                    )}
                  </button>
                );
              })}
            </div>

            {/* Inline Quick Avatar Look Swatches */}
            <div className="pt-2 border-t border-[#1E2442]/12 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="font-sketch-mono text-[10.5px] font-semibold text-[#1E2442]">
                  quick avatar look
                </span>
                <span className="font-sketch-mono text-[9.5px] text-[#555463]">
                  live 3D update
                </span>
              </div>

              {/* Coat */}
              <div className="space-y-1">
                <span className="font-sketch-mono text-[9.5px] text-[#555463]">Coat</span>
                <div className="flex items-center gap-1.5 flex-wrap">
                  {AVATAR_COAT_PALETTES.map((p) => {
                    const selected = av.coatColor.toLowerCase() === p.hex.toLowerCase();
                    return (
                      <button
                        key={p.id}
                        type="button"
                        title={p.label}
                        aria-label={`Coat ${p.label}`}
                        onClick={() => {
                          miTuneStore.updateParam('avatar', 'coatColor', p.hex);
                          notifyAvatarLookChanged('coat');
                        }}
                        style={{ backgroundColor: p.hex }}
                        className={`w-5 h-5 rounded-full border-2 transition-transform cursor-pointer ${
                          selected
                            ? 'border-[#1E2442] scale-110 ring-2 ring-[#1E2442]/25'
                            : 'border-[#fffdf8] shadow-xs hover:scale-105'
                        }`}
                      />
                    );
                  })}
                </div>
              </div>

              {/* Hair Style & Hair Color */}
              <div className="space-y-1">
                <span className="font-sketch-mono text-[9.5px] text-[#555463]">Hair</span>
                <div className="grid grid-cols-4 gap-1">
                  {HAIR_STYLE_OPTIONS.map((opt) => {
                    const selected = av.hairStyle === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => {
                          miTuneStore.updateParam('avatar', 'hairStyle', opt.id);
                          notifyAvatarLookChanged('hair');
                        }}
                        className={`py-1 rounded-lg font-sketch-mono text-[9.5px] border cursor-pointer ${
                          selected
                            ? 'bg-[#1E2442] text-[#FAF8F3] border-[#1E2442]'
                            : 'bg-white text-[#1E2442] border-[#1E2442]/20 hover:bg-[#f2efe8]'
                        }`}
                      >
                        {opt.label}
                      </button>
                    );
                  })}
                </div>
                <div className="flex items-center gap-1.5 flex-wrap pt-1">
                  {AVATAR_HAIR_PALETTES.map((p) => {
                    const selected = av.hairColor.toLowerCase() === p.hex.toLowerCase();
                    return (
                      <button
                        key={p.id}
                        type="button"
                        title={p.label}
                        aria-label={`Hair color ${p.label}`}
                        onClick={() => {
                          miTuneStore.updateParam('avatar', 'hairColor', p.hex);
                          notifyAvatarLookChanged('hair');
                        }}
                        style={{ backgroundColor: p.hex }}
                        className={`w-5 h-5 rounded-full border-2 transition-transform cursor-pointer ${
                          selected
                            ? 'border-[#1E2442] scale-110 ring-2 ring-[#1E2442]/25'
                            : 'border-[#fffdf8] shadow-xs hover:scale-105'
                        }`}
                      />
                    );
                  })}
                </div>
              </div>

              {/* Scarf & Height */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="font-sketch-mono text-[9.5px] text-[#555463]">Knit Scarf</span>
                  <button
                    type="button"
                    onClick={() => {
                      miTuneStore.updateParam('avatar', 'scarfEnabled', !av.scarfEnabled);
                      notifyAvatarLookChanged('scarf');
                    }}
                    className={`px-2 py-0.5 rounded-full font-sketch-mono text-[9.5px] border cursor-pointer ${
                      av.scarfEnabled
                        ? 'bg-[#1E2442] text-[#FAF8F3] border-[#1E2442]'
                        : 'bg-white text-[#555463] border-[#1E2442]/20'
                    }`}
                  >
                    {av.scarfEnabled ? 'On' : 'Off'}
                  </button>
                </div>
                {av.scarfEnabled && (
                  <div className="flex items-center gap-1.5 flex-wrap">
                    {AVATAR_SCARF_PALETTES.map((p) => {
                      const selected = av.scarfColor.toLowerCase() === p.hex.toLowerCase();
                      return (
                        <button
                          key={p.id}
                          type="button"
                          title={p.label}
                          aria-label={`Scarf ${p.label}`}
                          onClick={() => {
                            miTuneStore.updateParam('avatar', 'scarfColor', p.hex);
                            notifyAvatarLookChanged('scarf');
                          }}
                          style={{ backgroundColor: p.hex }}
                          className={`w-5 h-5 rounded-full border-2 transition-transform cursor-pointer ${
                            selected
                              ? 'border-[#1E2442] scale-110 ring-2 ring-[#1E2442]/25'
                              : 'border-[#fffdf8] shadow-xs hover:scale-105'
                          }`}
                        />
                      );
                    })}
                  </div>
                )}

                <div className="pt-0.5 space-y-0.5">
                  <div className="flex items-center justify-between font-sketch-mono text-[9.5px] text-[#555463]">
                    <span>Height</span>
                    <span className="text-[#1E2442] font-semibold tabular-nums">
                      {av.avatarScale.toFixed(2)}×
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.95}
                    max={1.25}
                    step={0.01}
                    value={av.avatarScale}
                    onChange={(e) => {
                      miTuneStore.updateParam('avatar', 'avatarScale', Number(e.target.value));
                      notifyAvatarLookChanged('height');
                    }}
                    className="w-full accent-[#1E2442] cursor-pointer"
                  />
                </div>
              </div>
            </div>
          </>
        ) : (
          /* Tab 2: Shortcuts & Layout Customizer */
          <div data-testid="avatar-panel-shortcuts-tab" className="space-y-3">
            {/* Pinned Order Reorder List */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="font-sketch-mono text-[10.5px] font-semibold text-[#1E2442]">
                  Pinned Order ({pinned.length}/{MAX_PINNED_SHORTCUTS})
                </span>
                <span className="font-sketch-mono text-[9.5px] text-[#555463]">
                  updates live
                </span>
              </div>
              {pinned.length === 0 ? (
                <div className="px-2.5 py-2 rounded-xl border border-dashed border-[#1E2442]/25 font-sketch-mono text-[10px] text-[#555463] text-center">
                  No shortcuts pinned — tap any action below to pin it (More ⋯ always stays visible).
                </div>
              ) : (
                <div className="space-y-1">
                  {pinned.map((id, idx) => {
                    const meta = AVATAR_ACTION_REGISTRY.find((a) => a.id === id);
                    if (!meta) return null;
                    const Icon = AVATAR_ACTION_ICONS[id];
                    return (
                      <div
                        key={id}
                        data-testid={`pinned-order-item-${id}`}
                        className="flex items-center justify-between gap-1.5 px-2 py-1.5 rounded-xl bg-white border border-[#1E2442]/18"
                      >
                        <div className="flex items-center gap-1.5 min-w-0">
                          <Icon className="w-3.5 h-3.5 text-[#1E2442] shrink-0" />
                          <span className="font-sketch-mono text-[10.5px] font-medium text-[#1E2442] truncate">
                            {meta.label}
                          </span>
                        </div>
                        <div className="flex items-center gap-1 shrink-0">
                          <button
                            type="button"
                            aria-label={`Move ${meta.label} up`}
                            data-testid={`pinned-move-up-${id}`}
                            disabled={idx === 0}
                            onClick={() => handleReorder(id, -1)}
                            className="p-1 rounded-md border border-[#1E2442]/18 text-[#1E2442] disabled:opacity-30 hover:bg-[#f2efe8] cursor-pointer"
                          >
                            <ArrowUp className="w-3 h-3" />
                          </button>
                          <button
                            type="button"
                            aria-label={`Move ${meta.label} down`}
                            data-testid={`pinned-move-down-${id}`}
                            disabled={idx === pinned.length - 1}
                            onClick={() => handleReorder(id, 1)}
                            className="p-1 rounded-md border border-[#1E2442]/18 text-[#1E2442] disabled:opacity-30 hover:bg-[#f2efe8] cursor-pointer"
                          >
                            <ArrowDown className="w-3 h-3" />
                          </button>
                          <button
                            type="button"
                            aria-label={`Unpin ${meta.label}`}
                            data-testid={`pinned-unpin-${id}`}
                            onClick={() => handleTogglePin(id)}
                            className="p-1 rounded-md border border-[#1E2442]/18 text-[#9a4654] hover:bg-[#fdeff2] cursor-pointer"
                          >
                            <PinOff className="w-3 h-3" />
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Pin / Unpin All 14 Actions */}
            <div className="space-y-1.5 pt-2 border-t border-[#1E2442]/12">
              <span className="font-sketch-mono text-[10.5px] font-semibold text-[#1E2442]">
                Choose Pinned Actions (0–{MAX_PINNED_SHORTCUTS})
              </span>
              <div className="grid grid-cols-2 gap-1">
                {AVATAR_ACTION_REGISTRY.map((action) => {
                  const isPinned = pinned.includes(action.id);
                  const atLimit = !isPinned && pinned.length >= MAX_PINNED_SHORTCUTS;
                  return (
                    <button
                      key={action.id}
                      type="button"
                      data-testid={`toggle-pin-${action.id}`}
                      aria-pressed={isPinned}
                      disabled={atLimit}
                      onClick={() => handleTogglePin(action.id)}
                      className={`px-2 py-1.5 rounded-lg border font-sketch-mono text-[10px] inline-flex items-center justify-between gap-1 cursor-pointer transition-colors ${
                        isPinned
                          ? 'bg-[#1E2442] text-[#FAF8F3] border-[#1E2442]'
                          : atLimit
                            ? 'bg-[#f5f3ee] text-[#9c9aa6] border-[#1E2442]/10 cursor-not-allowed'
                            : 'bg-white text-[#1E2442] border-[#1E2442]/20 hover:bg-[#f2efe8]'
                      }`}
                    >
                      <span className="truncate">{action.label}</span>
                      {isPinned ? (
                        <Check className="w-3 h-3 shrink-0" />
                      ) : (
                        <Pin className="w-3 h-3 shrink-0 opacity-55" />
                      )}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Layout Mode */}
            <div className="space-y-1 pt-2 border-t border-[#1E2442]/12">
              <span className="font-sketch-mono text-[10px] font-semibold text-[#1E2442]">
                Shortcut Layout
              </span>
              <div className="grid grid-cols-3 gap-1">
                {LAYOUT_OPTIONS.map((opt) => {
                  const selected = av.shortcutLayout === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      data-testid={`shortcut-layout-${opt.id}`}
                      aria-pressed={selected}
                      onClick={() => miTuneStore.updateParam('avatar', 'shortcutLayout', opt.id)}
                      className={`py-1.5 px-1.5 rounded-lg font-sketch-mono text-[10px] border cursor-pointer ${
                        selected
                          ? 'bg-[#1E2442] text-[#FAF8F3] border-[#1E2442]'
                          : 'bg-white text-[#1E2442] border-[#1E2442]/20 hover:bg-[#f2efe8]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Anchor Placement */}
            <div className="space-y-1">
              <span className="font-sketch-mono text-[10px] font-semibold text-[#1E2442]">
                Screen Anchor
              </span>
              <div className="flex flex-wrap gap-1">
                {ANCHOR_OPTIONS.map((opt) => {
                  const selected = av.shortcutAnchor === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      data-testid={`shortcut-anchor-${opt.id}`}
                      aria-pressed={selected}
                      onClick={() => miTuneStore.updateParam('avatar', 'shortcutAnchor', opt.id)}
                      className={`py-1 px-2 rounded-lg font-sketch-mono text-[10px] border cursor-pointer ${
                        selected
                          ? 'bg-[#1E2442] text-[#FAF8F3] border-[#1E2442]'
                          : 'bg-white text-[#1E2442] border-[#1E2442]/20 hover:bg-[#f2efe8]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Button Style */}
            <div className="space-y-1">
              <span className="font-sketch-mono text-[10px] font-semibold text-[#1E2442]">
                Button Style
              </span>
              <div className="grid grid-cols-3 gap-1">
                {STYLE_OPTIONS.map((opt) => {
                  const selected = av.shortcutStyle === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      data-testid={`shortcut-style-${opt.id}`}
                      aria-pressed={selected}
                      onClick={() => miTuneStore.updateParam('avatar', 'shortcutStyle', opt.id)}
                      className={`py-1.5 px-1.5 rounded-lg font-sketch-mono text-[10px] border cursor-pointer ${
                        selected
                          ? 'bg-[#1E2442] text-[#FAF8F3] border-[#1E2442]'
                          : 'bg-white text-[#1E2442] border-[#1E2442]/20 hover:bg-[#f2efe8]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Scale Slider */}
            <div className="space-y-1">
              <div className="flex items-center justify-between font-sketch-mono text-[10px] text-[#555463]">
                <label htmlFor="avatar-shortcut-scale">Button Size</label>
                <span className="text-[#1E2442] font-semibold tabular-nums">
                  {av.shortcutScale.toFixed(2)}×
                </span>
              </div>
              <input
                id="avatar-shortcut-scale"
                data-testid="shortcut-scale-slider"
                type="range"
                min={0.85}
                max={1.2}
                step={0.05}
                value={av.shortcutScale}
                onChange={(e) =>
                  miTuneStore.updateParam('avatar', 'shortcutScale', Number(e.target.value))
                }
                className="w-full accent-[#1E2442] cursor-pointer"
              />
            </div>

            {/* Reset Default Layout */}
            <div className="pt-1">
              <button
                type="button"
                data-testid="shortcut-reset-default-btn"
                onClick={handleResetDefaults}
                className="w-full py-1.5 px-3 rounded-xl border border-[#1E2442]/25 bg-white hover:bg-[#f4efe5] text-[#1E2442] font-sketch-mono text-[10.5px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer transition-colors"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Reset Default Layout</span>
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
