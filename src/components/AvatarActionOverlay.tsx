import { useEffect, useState, useSyncExternalStore } from 'react';
import { MoreHorizontal, X } from 'lucide-react';
import {
  AVATAR_COAT_PALETTES,
  AVATAR_HAIR_PALETTES,
  AVATAR_SCARF_PALETTES,
  miConfigRef,
  miTuneStore,
  useMiTuneConfig,
  type AvatarHairStyle,
} from '../config/miTuneConfig';
import {
  getAvatarUiSnapshot,
  notifyAvatarLookChanged,
  subscribeAvatarUi,
  toggleAvatarFollowMe,
  toggleAvatarSit,
  triggerAvatarCallMi,
  triggerAvatarGesture,
  triggerAvatarSitTogether,
  triggerAvatarWave,
  userAvatarState,
} from '../character/userAvatarState';
import {
  AVATAR_ACTION_BY_ID,
  type AvatarActionId,
  type AvatarShortcutAnchor,
  type AvatarShortcutLayout,
  type AvatarShortcutStyle,
} from '../character/avatarActionRegistry';
import {
  getHugUiSnapshot,
  requestAvatarHug,
  subscribeHugUi,
} from '../character/avatarHugController';
import { useWorldStore, worldStore } from '../store/worldStore';
import { useWorldEditStore, worldEditStore } from '../store/worldEditStore';
import { setFirstPersonPovEnabled } from '../ui/settings/AvatarCoPlayTab';
import { LANDMARKS } from '../utils/navigation';
import { soundEngine } from '../audio/soundEngine';
import { miEmotionState } from '../brain/miEmotionState';
import { miBuiltInCortex } from '../brain/miBuiltInCortex';
import { miAutonomousLife } from '../brain/miAutonomousLife';
import {
  AVATAR_ACTION_ICONS,
  AvatarActionsPanel,
  type AvatarPanelTab,
} from './AvatarActionsPanel';

const HAIR_STYLE_OPTIONS: ReadonlyArray<{ id: AvatarHairStyle; label: string }> = [
  { id: 'short_cropped', label: 'Short' },
  { id: 'messy_bob', label: 'Bob' },
  { id: 'long_wavy', label: 'Long' },
  { id: 'ponytail', label: 'Ponytail' },
];

// Lightweight event bus so Settings -> Avatar & Co-Play can open the panel directly
type OpenPanelListener = (tab: AvatarPanelTab) => void;
const openPanelListeners = new Set<OpenPanelListener>();

export function openAvatarActionsPanel(tab: AvatarPanelTab = 'actions'): void {
  for (const fn of openPanelListeners) fn(tab);
}

const LEGACY_TEST_ID_MAP: Partial<Record<AvatarActionId, string>> = {
  call_mi: 'avatar-call-mi-btn',
  hug: 'avatar-hug-btn',
  wave: 'avatar-wave-btn',
  sit: 'avatar-sit-btn',
  toggle_pov: 'avatar-pov-btn',
  look_customize: 'avatar-look-btn',
};

function getAnchorPositionClasses(anchor: AvatarShortcutAnchor): string {
  switch (anchor) {
    case 'bottom_left':
      return 'bottom-[152px] sm:bottom-[168px] lg:bottom-6 left-4 sm:left-5 items-start';
    case 'left_edge':
      return 'top-1/2 -translate-y-1/2 left-3 sm:left-4 items-start';
    case 'right_edge':
      return 'top-1/2 -translate-y-1/2 right-3 sm:right-4 items-end';
    case 'top_right':
      return 'top-[62px] sm:top-[68px] right-3 sm:right-5 items-end';
    case 'bottom_right':
    default:
      return 'bottom-[152px] sm:bottom-[164px] lg:bottom-6 right-4 sm:right-5 items-end';
  }
}

function getLayoutContainerClasses(
  layout: AvatarShortcutLayout,
  anchor: AvatarShortcutAnchor,
): string {
  if (layout === 'column') {
    return 'flex flex-col gap-1.5';
  }
  if (layout === 'grid2') {
    return 'grid grid-cols-2 gap-1.5';
  }
  const justifyCls =
    anchor === 'bottom_left' || anchor === 'left_edge' ? 'justify-start' : 'justify-end';
  const widthCls =
    anchor === 'bottom_right'
      ? 'max-w-[min(calc(100vw-140px),340px)] sm:max-w-[340px] xl:max-w-[376px]'
      : 'max-w-[min(calc(100vw-24px),340px)] xl:max-w-[376px]';
  return `flex flex-wrap ${justifyCls} items-center gap-1.5 ${widthCls}`;
}

function getTransformOrigin(anchor: AvatarShortcutAnchor): string {
  if (anchor === 'bottom_left') return 'bottom left';
  if (anchor === 'left_edge') return 'center left';
  if (anchor === 'right_edge') return 'center right';
  if (anchor === 'top_right') return 'top right';
  return 'bottom right';
}

function resolveBenchAndPicnicCoords(): {
  bench: [number, number, number] | null;
  picnic: [number, number, number] | null;
} {
  const benchTr = worldEditStore.getBuiltInTransform('bench');
  const picnicTr = worldEditStore.getBuiltInTransform('picnic');
  const benchPos: [number, number, number] | null = benchTr.hidden
    ? null
    : [benchTr.x, benchTr.y, benchTr.z];
  const picnicPos: [number, number, number] | null = picnicTr.hidden
    ? null
    : [picnicTr.x, picnicTr.y, picnicTr.z];
  const resolvedBench: [number, number, number] | null = benchPos
    ? [benchPos[0], benchPos[1], benchPos[2]]
    : [LANDMARKS.benchSeat.x, 0, LANDMARKS.benchSeat.z];
  return { bench: resolvedBench, picnic: picnicPos };
}

/**
 * Customizable Sketchbook Avatar Shortcut Bar + expandable AvatarActionsPanel +
 * quick Look popover. Preserves all default shortcuts (`Call Mi`, `Hug`, `Wave`,
 * `Sit`, `1st Person`, `Look`) plus a crisp `More (⋯)` button.
 */
export function AvatarActionOverlay() {
  const [lookOpen, setLookOpen] = useState(false);
  const [panelOpen, setPanelOpen] = useState(false);
  const [panelTab, setPanelTab] = useState<AvatarPanelTab>('actions');

  const tuneCfg = useMiTuneConfig();
  const avatarCfg = tuneCfg.avatar;
  const showJoystick = tuneCfg.camera.showCameraJoystick;
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  const cameraFocus = useWorldStore((s) => s.cameraFocus);
  const editMode = useWorldEditStore().editMode;
  const isFirstPerson = cameraFocus === 'first_person';
  const isTogetherCam = cameraFocus === 'together';

  const avatarUi = useSyncExternalStore(
    subscribeAvatarUi,
    getAvatarUiSnapshot,
    getAvatarUiSnapshot,
  );
  const hugUi = useSyncExternalStore(
    subscribeHugUi,
    getHugUiSnapshot,
    getHugUiSnapshot,
  );

  useEffect(() => {
    const listener: OpenPanelListener = (tab) => {
      setLookOpen(false);
      setPanelTab(tab);
      setPanelOpen(true);
    };
    openPanelListeners.add(listener);
    return () => {
      openPanelListeners.delete(listener);
    };
  }, []);

  const visible =
    avatarCfg.avatarEnabled && !editMode && !drawMode && activeDrawer === 'none';

  if (!visible) return null;

  const hugCooldownSec = Math.ceil(hugUi.cooldownRemainingMs / 1000);

  const executeAvatarAction = (actionId: AvatarActionId) => {
    soundEngine.unlock();
    switch (actionId) {
      case 'call_mi':
        triggerAvatarCallMi();
        soundEngine.playPaperPop();
        break;
      case 'hug': {
        const miPos = worldStore.anim.position;
        const dist = Math.hypot(userAvatarState.x - miPos[0], userAvatarState.z - miPos[2]);
        const cortexSnap = miBuiltInCortex.getSnapshot();
        const st = worldStore.getState();
        const res = requestAvatarHug(
          {
            grudgeScore: miEmotionState.getGrudgeScore(),
            loneliness: cortexSnap.moeWeights.lonely ?? 0.15,
            shyness: cortexSnap.moeWeights.shy ?? 0.25,
            isFirstPerson,
            isNightOrSleepy:
              st.settings.timeOfDay === 'twilight' ||
              st.mood === 'sleepy',
            recentHugCount: hugUi.recentHugCount,
          },
          dist,
        );
        if (res.started) {
          soundEngine.playSoftChime(520);
        }
        break;
      }
      case 'follow_me':
        toggleAvatarFollowMe();
        soundEngine.playPaperPop();
        break;
      case 'wave':
        triggerAvatarWave();
        soundEngine.playPaperPop();
        break;
      case 'sit': {
        const { bench, picnic } = resolveBenchAndPicnicCoords();
        toggleAvatarSit(bench, picnic);
        soundEngine.playPaperPop();
        break;
      }
      case 'sit_together': {
        const { bench, picnic } = resolveBenchAndPicnicCoords();
        triggerAvatarSitTogether(bench, picnic);
        soundEngine.playPaperPop();
        break;
      }
      case 'toggle_pov':
        setFirstPersonPovEnabled(!isFirstPerson);
        soundEngine.playPaperPop();
        break;
      case 'together_cam':
        if (isFirstPerson) {
          setFirstPersonPovEnabled(false);
        }
        worldStore.setCameraFocus(isTogetherCam ? 'avatar' : 'together');
        soundEngine.playPaperPop();
        break;
      case 'clap':
        triggerAvatarGesture('clap');
        soundEngine.playPaperPop();
        break;
      case 'bow_nod':
        triggerAvatarGesture('nod');
        soundEngine.playPaperPop();
        break;
      case 'spin':
        triggerAvatarGesture('spin');
        soundEngine.playPaperPop();
        break;
      case 'ask_draw':
        miAutonomousLife.requestAutoDrawNow();
        soundEngine.playPaperPop();
        break;
      case 'toggle_joystick':
        miTuneStore.updateParam('camera', 'showCameraJoystick', !miConfigRef.current.camera.showCameraJoystick);
        soundEngine.playPaperPop();
        break;
      case 'look_customize':
        setPanelOpen(false);
        setLookOpen((v) => !v);
        soundEngine.playPaperPop();
        break;
    }
  };

  const activeStates: Partial<Record<AvatarActionId, boolean>> = {
    hug: hugUi.isHugging,
    follow_me: avatarUi.followMeActive,
    sit: avatarUi.isSitting,
    toggle_pov: isFirstPerson,
    together_cam: isTogetherCam,
    toggle_joystick: showJoystick,
    look_customize: lookOpen,
  };

  const anchor = avatarCfg.shortcutAnchor;
  const layout = avatarCfg.shortcutLayout;
  const style: AvatarShortcutStyle = avatarCfg.shortcutStyle;
  const scale = avatarCfg.shortcutScale;
  const isTopAnchor = anchor === 'top_right';

  const buttonHeightCls =
    style === 'compact' ? 'h-8 px-2.5 text-[10.5px]' : style === 'icon_only' ? 'h-9 w-9 justify-center px-0' : 'h-9 px-3 text-[11px]';

  const pinnedBar = (
    <div
      data-testid="avatar-shortcut-bar"
      style={{
        transform: `scale(${scale})`,
        transformOrigin: getTransformOrigin(anchor),
      }}
      className={getLayoutContainerClasses(layout, anchor)}
    >
      {avatarCfg.pinnedShortcuts.map((id) => {
        const meta = AVATAR_ACTION_BY_ID[id];
        if (!meta) return null;
        const Icon = AVATAR_ACTION_ICONS[id];
        const isActive = Boolean(activeStates[id]);
        const isHug = id === 'hug';
        const hugCooling = isHug && !hugUi.isHugging && hugCooldownSec > 0;

        const labelText =
          isHug && hugUi.isHugging
            ? 'Hugging…'
            : hugCooling
              ? `${hugCooldownSec}s`
              : id === 'toggle_pov' && isFirstPerson
                ? style === 'compact'
                  ? '3rd POV'
                  : '3rd Person'
                : id === 'sit' && avatarUi.isSitting
                  ? 'Stand'
                  : style === 'compact'
                    ? meta.shortLabel
                    : meta.label;

        const testId = LEGACY_TEST_ID_MAP[id] ?? `avatar-action-${id}`;

        return (
          <button
            key={id}
            type="button"
            data-testid={testId}
            data-action-id={id}
            aria-label={meta.label}
            aria-pressed={meta.isToggle || isHug ? isActive : undefined}
            disabled={hugCooling}
            title={meta.description}
            onClick={() => executeAvatarAction(id)}
            className={`${buttonHeightCls} rounded-full backdrop-blur-md border-[1.25px] shadow-[0_4px_14px_rgba(30,36,66,0.14)] inline-flex items-center gap-1.5 font-sketch-mono font-medium whitespace-nowrap cursor-pointer transition-colors ${
              isHug && hugUi.isHugging
                ? 'bg-[#b84c65] text-[#fffdf8] border-[#8c3248] shadow-[0_0_14px_rgba(184,76,101,0.4)]'
                : isActive
                  ? 'bg-[#1E2442] text-[#FAF8F3] border-[#1E2442]'
                  : hugCooling
                    ? 'bg-[#f4f1ea]/90 text-[#8a8896] border-[#1E2442]/25 cursor-not-allowed'
                    : 'bg-[#fffdf8]/88 hover:bg-[#fffdf8] text-[#1E2442] border-[#1E2442]/65'
            }`}
          >
            <Icon
              className={`w-3.5 h-3.5 shrink-0 ${
                isHug && !hugUi.isHugging && !hugCooling ? 'text-[#b84c65]' : ''
              }`}
            />
            {style !== 'icon_only' && <span>{labelText}</span>}
          </button>
        );
      })}

      {/* Permanent More (⋯) Button opening AvatarActionsPanel */}
      <button
        type="button"
        data-testid="avatar-more-btn"
        aria-label="More avatar actions and shortcut customizer"
        aria-expanded={panelOpen}
        title="All 14 avatar actions & shortcut layout customizer"
        onClick={() => {
          soundEngine.unlock();
          setLookOpen(false);
          setPanelOpen((v) => !v);
          soundEngine.playPaperPop();
        }}
        className={`${buttonHeightCls} rounded-full backdrop-blur-md border-[1.25px] shadow-[0_4px_14px_rgba(30,36,66,0.14)] inline-flex items-center gap-1.5 font-sketch-mono font-medium whitespace-nowrap cursor-pointer transition-colors ${
          panelOpen
            ? 'bg-[#1E2442] text-[#FAF8F3] border-[#1E2442]'
            : 'bg-[#fffdf8]/88 hover:bg-[#fffdf8] text-[#1E2442] border-[#1E2442]/65'
        }`}
      >
        <MoreHorizontal className="w-3.5 h-3.5 shrink-0" />
        {style !== 'icon_only' && <span>More</span>}
      </button>
    </div>
  );

  const floatingPopovers = (
    <>
      {panelOpen && (
        <AvatarActionsPanel
          activeTab={panelTab}
          onTabChange={setPanelTab}
          onClose={() => setPanelOpen(false)}
          onExecuteAction={executeAvatarAction}
          activeStates={activeStates}
          hugCooldownSec={hugCooldownSec}
          isHugging={hugUi.isHugging}
        />
      )}

      {/* Compact floating Look customization popover */}
      {lookOpen && (
        <div
          data-testid="avatar-look-popover"
          role="dialog"
          aria-label="Customize your avatar look"
          className="w-[min(278px,calc(100vw-32px))] rounded-2xl bg-[#fffdf8]/95 backdrop-blur-md border-[1.5px] border-[#1E2442]/80 shadow-[0_10px_28px_rgba(30,36,66,0.18)] p-3 space-y-2.5 animate-whisper-fade"
        >
          <div className="flex items-center justify-between pb-1 border-b border-[#1E2442]/12">
            <span className="font-sketch-mono text-[11px] font-semibold text-[#1E2442]">
              your sketchbook look
            </span>
            <button
              type="button"
              aria-label="Close look customizer"
              data-testid="avatar-look-close-btn"
              onClick={() => setLookOpen(false)}
              className="p-1 rounded-full hover:bg-[#1E2442]/10 text-[#1E2442]/75 cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Coat Palette */}
          <div className="space-y-1">
            <span className="font-sketch-mono text-[10px] text-[#555463]">Coat Color</span>
            <div className="flex items-center gap-1.5 flex-wrap">
              {AVATAR_COAT_PALETTES.map((p) => {
                const selected = avatarCfg.coatColor.toLowerCase() === p.hex.toLowerCase();
                return (
                  <button
                    key={p.id}
                    type="button"
                    data-testid={`avatar-coat-${p.id}`}
                    aria-label={`Coat color ${p.label}`}
                    aria-pressed={selected}
                    title={p.label}
                    onClick={() => {
                      miTuneStore.updateParam('avatar', 'coatColor', p.hex);
                      notifyAvatarLookChanged('coat');
                    }}
                    style={{ backgroundColor: p.hex }}
                    className={`w-6 h-6 rounded-full border-2 transition-transform cursor-pointer ${
                      selected
                        ? 'border-[#1E2442] scale-110 ring-2 ring-[#1E2442]/25'
                        : 'border-[#fffdf8] shadow-sm hover:scale-105'
                    }`}
                  />
                );
              })}
            </div>
          </div>

          {/* Hair Style */}
          <div className="space-y-1">
            <span className="font-sketch-mono text-[10px] text-[#555463]">Hair Style</span>
            <div className="grid grid-cols-4 gap-1">
              {HAIR_STYLE_OPTIONS.map((opt) => {
                const selected = avatarCfg.hairStyle === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    data-testid={`avatar-hairstyle-${opt.id}`}
                    aria-pressed={selected}
                    onClick={() => {
                      miTuneStore.updateParam('avatar', 'hairStyle', opt.id);
                      notifyAvatarLookChanged('hair');
                    }}
                    className={`py-1 px-1 rounded-lg font-sketch-mono text-[10px] font-medium border transition-colors cursor-pointer ${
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

          {/* Hair Color */}
          <div className="space-y-1">
            <span className="font-sketch-mono text-[10px] text-[#555463]">Hair Color</span>
            <div className="flex items-center gap-1.5 flex-wrap">
              {AVATAR_HAIR_PALETTES.map((p) => {
                const selected = avatarCfg.hairColor.toLowerCase() === p.hex.toLowerCase();
                return (
                  <button
                    key={p.id}
                    type="button"
                    data-testid={`avatar-haircolor-${p.id}`}
                    aria-label={`Hair color ${p.label}`}
                    aria-pressed={selected}
                    title={p.label}
                    onClick={() => {
                      miTuneStore.updateParam('avatar', 'hairColor', p.hex);
                      notifyAvatarLookChanged('hair');
                    }}
                    style={{ backgroundColor: p.hex }}
                    className={`w-6 h-6 rounded-full border-2 transition-transform cursor-pointer ${
                      selected
                        ? 'border-[#1E2442] scale-110 ring-2 ring-[#1E2442]/25'
                        : 'border-[#fffdf8] shadow-sm hover:scale-105'
                    }`}
                  />
                );
              })}
            </div>
          </div>

          {/* Knit Scarf Toggle + Color */}
          <div className="space-y-1">
            <div className="flex items-center justify-between">
              <span className="font-sketch-mono text-[10px] text-[#555463]">Knit Scarf</span>
              <button
                type="button"
                data-testid="avatar-scarf-toggle"
                aria-pressed={avatarCfg.scarfEnabled}
                onClick={() => {
                  miTuneStore.updateParam('avatar', 'scarfEnabled', !avatarCfg.scarfEnabled);
                  notifyAvatarLookChanged('scarf');
                }}
                className={`px-2 py-0.5 rounded-full font-sketch-mono text-[10px] border cursor-pointer ${
                  avatarCfg.scarfEnabled
                    ? 'bg-[#1E2442] text-[#FAF8F3] border-[#1E2442]'
                    : 'bg-white text-[#555463] border-[#1E2442]/20'
                }`}
              >
                {avatarCfg.scarfEnabled ? 'On' : 'Off'}
              </button>
            </div>
            {avatarCfg.scarfEnabled && (
              <div className="flex items-center gap-1.5 flex-wrap">
                {AVATAR_SCARF_PALETTES.map((p) => {
                  const selected =
                    avatarCfg.scarfColor.toLowerCase() === p.hex.toLowerCase();
                  return (
                    <button
                      key={p.id}
                      type="button"
                      data-testid={`avatar-scarf-${p.id}`}
                      aria-label={`Scarf color ${p.label}`}
                      aria-pressed={selected}
                      title={p.label}
                      onClick={() => {
                        miTuneStore.updateParam('avatar', 'scarfColor', p.hex);
                        notifyAvatarLookChanged('scarf');
                      }}
                      style={{ backgroundColor: p.hex }}
                      className={`w-5 h-5 rounded-full border-2 transition-transform cursor-pointer ${
                        selected
                          ? 'border-[#1E2442] scale-110 ring-2 ring-[#1E2442]/25'
                          : 'border-[#fffdf8] shadow-sm hover:scale-105'
                      }`}
                    />
                  );
                })}
              </div>
            )}
          </div>

          {/* Height Slider */}
          <div className="space-y-1">
            <div className="flex items-center justify-between font-sketch-mono text-[10px] text-[#555463]">
              <label htmlFor="avatar-quick-height">Height</label>
              <span className="text-[#1E2442] font-medium tabular-nums">
                {avatarCfg.avatarScale.toFixed(2)}×
              </span>
            </div>
            <input
              id="avatar-quick-height"
              data-testid="avatar-quick-height-slider"
              type="range"
              min={0.95}
              max={1.25}
              step={0.01}
              value={avatarCfg.avatarScale}
              onChange={(e) => {
                miTuneStore.updateParam('avatar', 'avatarScale', Number(e.target.value));
                notifyAvatarLookChanged('height');
              }}
              className="w-full accent-[#1E2442] cursor-pointer"
            />
          </div>
        </div>
      )}
    </>
  );

  return (
    <aside
      data-testid="avatar-action-overlay"
      aria-label="Avatar actions and appearance"
      onPointerDown={(e) => e.stopPropagation()}
      className={`fixed ${panelOpen || lookOpen ? 'z-40' : 'z-20'} flex flex-col gap-2 select-none pointer-events-auto ${getAnchorPositionClasses(anchor)}`}
    >
      {isTopAnchor ? (
        <>
          {pinnedBar}
          {floatingPopovers}
        </>
      ) : (
        <>
          {floatingPopovers}
          {pinnedBar}
        </>
      )}
    </aside>
  );
}
