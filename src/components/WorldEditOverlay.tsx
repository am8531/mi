import { useState } from 'react';
import {
  Check,
  Copy,
  Gamepad2,
  Grid2x2,
  Lock,
  Maximize2,
  Move,
  Plus,
  RotateCcw,
  RotateCw,
  Sparkles,
  Trash2,
  Undo2,
  Unlock,
  X,
} from 'lucide-react';
import {
  SPAWNABLE_PROP_CATALOG,
  useWorldEditStore,
  worldEditStore,
} from '../store/worldEditStore';
import {
  degToRadNormalized,
  radToDegNormalized,
} from '../scene/worldEditMath';
import { miTuneStore, useMiTuneConfig } from '../config/miTuneConfig';
import { SPACE_SIZE_PRESETS, matchSpaceSizePreset } from '../scene/worldSpaceMath';
import { soundEngine } from '../audio/soundEngine';

/**
 * Accident-proof Ground & World Edit Mode HUD overlay:
 * - Top Amber Edit Bar (EDIT MODE badge, Grid Snap, + Add Prop, Undo, Reset Layout w/ 2-step confirm, Done)
 * - Compact + Add / Restore Prop Drawer (spawnable catalog + hidden built-in props)
 * - Bottom Selected-Prop Inspector Card (X/Z nudge, Y height + Ground(0), Rotation + +45°, Scale + 1.0x, Duplicate, Lock, Delete)
 * - Instant Undo Toast
 */
export function WorldEditOverlay() {
  const edit = useWorldEditStore();
  const tune = useMiTuneConfig();
  const [confirmReset, setConfirmReset] = useState(false);
  const [spaceOpen, setSpaceOpen] = useState(false);

  if (!edit.editMode) return null;

  const w = tune.world;
  const activePreset = matchSpaceSizePreset(w.clearingRadius);

  const selected = worldEditStore.getSelectedInfo();
  const hiddenBuiltIns = worldEditStore.getHiddenBuiltInProps();
  const isLocked = Boolean(selected?.transform.locked);
  const rotDeg = selected ? Math.round(radToDegNormalized(selected.transform.rotY)) : 0;

  return (
    <div
      data-testid="world-edit-overlay"
      className="pointer-events-none fixed inset-0 z-30 flex flex-col justify-between p-3"
    >
      {/* 1. Top Amber Edit Bar */}
      <div className="flex flex-col items-center gap-2">
        <div
          data-testid="world-edit-topbar"
          className="pointer-events-auto flex flex-wrap items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-2xl bg-[#fef6e4]/96 border-[1.5px] border-[#b7791f] shadow-[0_6px_22px_rgba(36,35,41,0.16)] backdrop-blur-md max-w-[calc(100vw-24px)]"
        >
          <span
            data-testid="edit-mode-badge"
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#b7791f] text-[#fefcf7] font-sketch-mono text-[11px] font-semibold tracking-wider uppercase shrink-0"
          >
            <Move className="w-3.5 h-3.5" />
            <span>EDIT MODE</span>
          </span>

          <button
            type="button"
            data-testid="edit-grid-snap-btn"
            aria-pressed={edit.gridSnap}
            onClick={() => {
              soundEngine.unlock();
              worldEditStore.toggleGridSnap();
            }}
            className={`min-h-[34px] px-2.5 rounded-xl border text-xs font-sketch-mono flex items-center gap-1.5 transition-colors cursor-pointer shrink-0 ${
              edit.gridSnap
                ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                : 'bg-white text-[#242329] border-[#242329]/25 hover:bg-[#f3ede0]'
            }`}
            title="Toggle 0.25-unit grid snapping"
          >
            <Grid2x2 className="w-3.5 h-3.5" />
            <span>Snap: {edit.gridSnap ? 'On' : 'Off'}</span>
          </button>

          <button
            type="button"
            data-testid="edit-add-prop-btn"
            aria-expanded={edit.addDrawerOpen}
            onClick={() => {
              soundEngine.unlock();
              setConfirmReset(false);
              setSpaceOpen(false);
              worldEditStore.setAddDrawerOpen(!edit.addDrawerOpen);
            }}
            className={`min-h-[34px] px-2.5 rounded-xl border text-xs font-sketch-mono flex items-center gap-1 transition-colors cursor-pointer shrink-0 ${
              edit.addDrawerOpen
                ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                : 'bg-white text-[#242329] border-[#242329]/25 hover:bg-[#f3ede0]'
            }`}
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Add Prop</span>
            {hiddenBuiltIns.length > 0 && (
              <span className="ml-0.5 px-1.5 py-0.2 rounded-full bg-[#b7791f]/18 text-[#8a5710] text-[10px]">
                +{hiddenBuiltIns.length}
              </span>
            )}
          </button>

          <button
            type="button"
            data-testid="edit-space-btn"
            aria-expanded={spaceOpen}
            onClick={() => {
              soundEngine.unlock();
              setConfirmReset(false);
              worldEditStore.setAddDrawerOpen(false);
              setSpaceOpen((prev) => !prev);
            }}
            className={`min-h-[34px] px-2.5 rounded-xl border text-xs font-sketch-mono flex items-center gap-1 transition-colors cursor-pointer shrink-0 ${
              spaceOpen
                ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                : 'bg-white text-[#242329] border-[#242329]/25 hover:bg-[#f3ede0]'
            }`}
            title="Adjust meadow space size and prop spread"
          >
            <Maximize2 className="w-3.5 h-3.5" />
            <span>Space</span>
            <span
              className={`text-[10px] tabular-nums ${
                spaceOpen ? 'text-[#FAF8F3]/80' : 'text-[#6c6a74]'
              }`}
            >
              {Math.round(w.clearingRadius)}m
            </span>
          </button>

          <button
            type="button"
            data-testid="edit-toggle-joystick-btn"
            aria-pressed={tune.camera.showCameraJoystick}
            onClick={() => {
              soundEngine.unlock();
              miTuneStore.updateParam(
                'camera',
                'showCameraJoystick',
                !tune.camera.showCameraJoystick,
              );
            }}
            className={`min-h-[34px] px-2.5 rounded-xl border text-xs font-sketch-mono flex items-center gap-1 transition-colors cursor-pointer shrink-0 ${
              tune.camera.showCameraJoystick
                ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                : 'bg-white text-[#242329] border-[#242329]/25 hover:bg-[#f3ede0]'
            }`}
            title={
              tune.camera.showCameraJoystick
                ? 'Hide camera joystick'
                : 'Show camera joystick'
            }
          >
            <Gamepad2 className="w-3.5 h-3.5" />
            <span>Joy</span>
          </button>

          <button
            type="button"
            data-testid="edit-undo-btn"
            disabled={edit.undoCount === 0}
            onClick={() => {
              soundEngine.unlock();
              worldEditStore.undo();
            }}
            className="min-h-[34px] px-2.5 rounded-xl border border-[#242329]/25 bg-white text-[#242329] hover:bg-[#f3ede0] disabled:opacity-40 text-xs font-sketch-mono flex items-center gap-1 transition-colors cursor-pointer shrink-0"
            title="Undo last world layout change"
          >
            <Undo2 className="w-3.5 h-3.5" />
            <span>Undo</span>
            {edit.undoCount > 0 && (
              <span className="text-[10px] text-[#6c6a74] tabular-nums">({edit.undoCount})</span>
            )}
          </button>

          {!confirmReset ? (
            <button
              type="button"
              data-testid="edit-reset-layout-btn"
              onClick={() => setConfirmReset(true)}
              className="min-h-[34px] px-2.5 rounded-xl border border-[#962f26]/45 bg-white text-[#962f26] hover:bg-[#962f26]/10 text-xs font-sketch-mono flex items-center gap-1 transition-colors cursor-pointer shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset Layout</span>
            </button>
          ) : (
            <div
              data-testid="edit-reset-confirm"
              className="inline-flex items-center gap-1 px-2 py-1 rounded-xl bg-[#fff3f2] border border-[#962f26]/55 shrink-0"
            >
              <span className="font-sketch-mono text-[10.5px] text-[#962f26] font-medium">
                Reset all?
              </span>
              <button
                type="button"
                data-testid="edit-reset-confirm-yes"
                onClick={() => {
                  worldEditStore.resetLayout();
                  setConfirmReset(false);
                }}
                className="px-2 py-0.5 rounded-lg bg-[#962f26] text-white text-[10.5px] font-sketch-mono cursor-pointer"
              >
                Yes
              </button>
              <button
                type="button"
                data-testid="edit-reset-confirm-cancel"
                onClick={() => setConfirmReset(false)}
                className="px-2 py-0.5 rounded-lg bg-white border border-[#242329]/25 text-[#242329] text-[10.5px] font-sketch-mono cursor-pointer"
              >
                Cancel
              </button>
            </div>
          )}

          <button
            type="button"
            data-testid="edit-done-btn"
            onClick={() => {
              soundEngine.unlock();
              setConfirmReset(false);
              setSpaceOpen(false);
              worldEditStore.setEditMode(false);
            }}
            className="min-h-[34px] px-3 rounded-xl bg-[#27315A] text-[#FAF8F3] hover:bg-[#1e2647] text-xs font-sketch-mono font-semibold flex items-center gap-1 transition-colors cursor-pointer shrink-0"
          >
            <Check className="w-3.5 h-3.5" />
            <span>Done</span>
          </button>
        </div>

        {/* 1b. Compact Space Size & Prop Spread Popover */}
        {spaceOpen && (
          <section
            data-testid="edit-space-popover"
            aria-label="Space size and prop spread controls"
            className="pointer-events-auto w-[min(390px,calc(100vw-24px))] rounded-2xl bg-[#f8f7f3]/98 border-[1.5px] border-[#242329] shadow-xl p-3.5 space-y-3"
          >
            <div className="flex items-center justify-between gap-2">
              <div>
                <h3 className="font-sketch-mono text-xs font-semibold text-[#242329]">
                  Space Size &amp; Prop Spread
                </h3>
                <p className="font-sketch-mono text-[10px] text-[#6c6a74]">
                  expandable 6m–30m meadow · locked props never move
                </p>
              </div>
              <button
                type="button"
                aria-label="Close space controls"
                onClick={() => setSpaceOpen(false)}
                className="p-1.5 rounded-lg hover:bg-[#e5e2da] cursor-pointer"
              >
                <X className="w-4 h-4 text-[#242329]" />
              </button>
            </div>

            <div className="grid grid-cols-4 gap-1.5">
              {SPACE_SIZE_PRESETS.map((preset) => {
                const isActive = activePreset === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    data-testid={`edit-space-preset-${preset.id}`}
                    onClick={() => {
                      soundEngine.unlock();
                      miTuneStore.updateParam('world', 'clearingRadius', preset.radius);
                      miTuneStore.updateParam('world', 'propSpread', preset.spread);
                    }}
                    className={`py-1.5 px-1.5 rounded-xl border text-center transition-colors cursor-pointer ${
                      isActive
                        ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                        : 'bg-white text-[#242329] border-[#242329]/22 hover:bg-[#fef6e4]'
                    }`}
                  >
                    <div className="font-sketch-mono text-[10.5px] font-semibold leading-tight">
                      {preset.label}
                    </div>
                    <div
                      className={`font-sketch-mono text-[9.5px] tabular-nums ${
                        isActive ? 'text-[#FAF8F3]/80' : 'text-[#6c6a74]'
                      }`}
                    >
                      {preset.subtitle}
                    </div>
                  </button>
                );
              })}
            </div>

            <div className="space-y-1">
              <div className="flex items-center justify-between font-sketch-mono text-[11px]">
                <label htmlFor="edit-space-radius" className="text-[#242329]">
                  Space Radius
                </label>
                <span className="text-[#27315A] font-semibold tabular-nums">
                  {w.clearingRadius.toFixed(1)} m
                </span>
              </div>
              <input
                id="edit-space-radius"
                data-testid="edit-space-radius-slider"
                type="range"
                min={6.0}
                max={30.0}
                step={0.5}
                value={w.clearingRadius}
                onChange={(e) =>
                  miTuneStore.updateParam('world', 'clearingRadius', Number(e.target.value))
                }
                className="w-full accent-[#b7791f] cursor-pointer"
              />
            </div>

            <div className="space-y-1">
              <div className="flex items-center justify-between font-sketch-mono text-[11px]">
                <label htmlFor="edit-prop-spread" className="text-[#242329]">
                  Prop Spread
                </label>
                <span className="text-[#27315A] font-semibold tabular-nums">
                  {w.propSpread.toFixed(2)}×
                </span>
              </div>
              <input
                id="edit-prop-spread"
                data-testid="edit-prop-spread-slider"
                type="range"
                min={0.7}
                max={2.2}
                step={0.05}
                value={w.propSpread}
                onChange={(e) =>
                  miTuneStore.updateParam('world', 'propSpread', Number(e.target.value))
                }
                className="w-full accent-[#b7791f] cursor-pointer"
              />
            </div>

            <button
              type="button"
              data-testid="edit-spread-evenly-btn"
              onClick={() => {
                soundEngine.unlock();
                soundEngine.playPaperPop();
                worldEditStore.spreadPropsEvenly();
              }}
              className="w-full py-2 px-3 rounded-xl bg-[#27315A] hover:bg-[#1e2647] text-[#FAF8F3] font-sketch-mono text-xs font-semibold flex items-center justify-center gap-1.5 transition-colors cursor-pointer"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>Spread Evenly</span>
            </button>
          </section>
        )}

        {/* 2. Compact + Add / Restore Prop Drawer */}
        {edit.addDrawerOpen && (
          <section
            data-testid="edit-add-drawer"
            aria-label="Add or restore world props"
            className="pointer-events-auto w-[min(440px,calc(100vw-24px))] max-h-[54vh] overflow-y-auto sketch-scroll rounded-2xl bg-[#f8f7f3]/98 border-[1.5px] border-[#242329] shadow-xl p-3.5 space-y-3"
          >
            <div className="flex items-center justify-between gap-2">
              <div>
                <h3 className="font-sketch-mono text-xs font-semibold text-[#242329]">
                  Add Prop in Front of Camera
                </h3>
                <p className="font-sketch-mono text-[10px] text-[#6c6a74]">
                  spawns safely inside the clearing and auto-selects for placement
                </p>
              </div>
              <button
                type="button"
                aria-label="Close add prop drawer"
                onClick={() => worldEditStore.setAddDrawerOpen(false)}
                className="p-1.5 rounded-lg hover:bg-[#e5e2da] cursor-pointer"
              >
                <X className="w-4 h-4 text-[#242329]" />
              </button>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5">
              {SPAWNABLE_PROP_CATALOG.map((item) => (
                <button
                  key={item.kind}
                  type="button"
                  data-testid={`edit-spawn-${item.kind}`}
                  onClick={() => {
                    soundEngine.unlock();
                    soundEngine.playPaperPop();
                    worldEditStore.spawnPropInFrontOfCamera(item.kind, item.label, item.color);
                  }}
                  className="px-2.5 py-2 rounded-xl bg-white border border-[#242329]/22 hover:border-[#b7791f] hover:bg-[#fef6e4]/60 text-left flex items-center gap-2 transition-colors cursor-pointer"
                >
                  <span
                    className="w-3.5 h-3.5 rounded-full border border-[#242329]/40 shrink-0"
                    style={{ backgroundColor: item.color }}
                  />
                  <span className="font-sketch-mono text-[11px] text-[#242329] truncate">
                    {item.label}
                  </span>
                </button>
              ))}
            </div>

            {hiddenBuiltIns.length > 0 && (
              <div className="pt-2.5 border-t border-[#242329]/15 space-y-2">
                <div className="font-sketch-mono text-[10.5px] font-semibold text-[#8a5710] uppercase tracking-wide">
                  Restore Hidden Built-In Props ({hiddenBuiltIns.length})
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  {hiddenBuiltIns.map((def) => (
                    <button
                      key={def.id}
                      type="button"
                      data-testid={`edit-restore-${def.id}`}
                      onClick={() => {
                        soundEngine.unlock();
                        soundEngine.playPaperPop();
                        worldEditStore.restoreBuiltInProp(def.id);
                      }}
                      className="px-2.5 py-1.5 rounded-xl bg-[#fef6e4] border border-[#b7791f]/55 hover:bg-[#fce9be] text-left font-sketch-mono text-[11px] text-[#6b420a] flex items-center justify-between gap-1.5 cursor-pointer"
                    >
                      <span className="truncate">{def.label}</span>
                      <span className="text-[10px] font-semibold shrink-0">Restore</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </section>
        )}

        {/* Instant Undo Toast */}
        {edit.undoToast && (
          <div
            role="status"
            data-testid="edit-undo-toast"
            className="pointer-events-auto flex items-center gap-2.5 px-3.5 py-2 rounded-xl bg-[#242329] text-[#FAF8F3] shadow-lg font-sketch-mono text-xs"
          >
            <span>{edit.undoToast}</span>
            {edit.undoCount > 0 && (
              <button
                type="button"
                data-testid="edit-toast-undo-btn"
                onClick={() => worldEditStore.undo()}
                className="px-2 py-0.5 rounded-lg bg-[#e09f3e] text-[#1f1c16] font-semibold text-[11px] hover:bg-[#eab157] cursor-pointer"
              >
                Undo
              </button>
            )}
            <button
              type="button"
              aria-label="Dismiss toast"
              onClick={() => worldEditStore.clearUndoToast()}
              className="p-0.5 text-[#FAF8F3]/70 hover:text-white cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}
      </div>

      {/* 3. Bottom Selected-Prop Inspector Card OR Quiet Hint */}
      <div className="flex justify-center">
        {selected ? (
          <section
            data-testid="edit-inspector-card"
            aria-label={`Inspector for ${selected.label}`}
            className="pointer-events-auto w-[min(520px,calc(100vw-24px))] rounded-2xl bg-[#f8f7f3]/96 border-[1.5px] border-[#242329] shadow-[0_10px_30px_rgba(24,24,32,0.18)] backdrop-blur-md p-3.5 space-y-3"
          >
            {/* Card Header */}
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <span className="font-sketch-mono text-xs font-semibold text-[#242329] truncate">
                  {selected.label}
                </span>
                <span className="px-1.5 py-0.5 rounded bg-[#27315A]/10 text-[#27315A] font-sketch-mono text-[10px] shrink-0">
                  {selected.isBuiltIn ? 'world prop' : 'dropped item'}
                </span>
                {isLocked && (
                  <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-[#b7791f]/18 text-[#8a5710] font-sketch-mono text-[10px] shrink-0">
                    <Lock className="w-2.5 h-2.5" />
                    locked
                  </span>
                )}
              </div>
              <button
                type="button"
                aria-label="Deselect prop"
                onClick={() => worldEditStore.selectObject(null)}
                className="p-1.5 rounded-lg hover:bg-[#e5e2da] text-[#4a4854] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {/* X / Z Fine Nudge Controls */}
            <div className="grid grid-cols-2 gap-2">
              <div className="flex items-center justify-between gap-1 px-2 py-1.5 rounded-xl bg-white border border-[#242329]/18">
                <span className="font-sketch-mono text-[10.5px] text-[#6c6a74]">
                  X: <strong className="text-[#242329] tabular-nums">{selected.transform.x.toFixed(2)}</strong>
                </span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    data-testid="edit-nudge-x-minus"
                    disabled={isLocked}
                    onClick={() => worldEditStore.nudgeSelectedXZ(-0.1, 0)}
                    className="px-2 py-0.5 rounded-md bg-[#f1efe9] hover:bg-[#e5e2da] disabled:opacity-40 font-sketch-mono text-[10.5px] text-[#242329] cursor-pointer"
                  >
                    -0.1
                  </button>
                  <button
                    type="button"
                    data-testid="edit-nudge-x-plus"
                    disabled={isLocked}
                    onClick={() => worldEditStore.nudgeSelectedXZ(0.1, 0)}
                    className="px-2 py-0.5 rounded-md bg-[#f1efe9] hover:bg-[#e5e2da] disabled:opacity-40 font-sketch-mono text-[10.5px] text-[#242329] cursor-pointer"
                  >
                    +0.1
                  </button>
                </div>
              </div>

              <div className="flex items-center justify-between gap-1 px-2 py-1.5 rounded-xl bg-white border border-[#242329]/18">
                <span className="font-sketch-mono text-[10.5px] text-[#6c6a74]">
                  Z: <strong className="text-[#242329] tabular-nums">{selected.transform.z.toFixed(2)}</strong>
                </span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    data-testid="edit-nudge-z-minus"
                    disabled={isLocked}
                    onClick={() => worldEditStore.nudgeSelectedXZ(0, -0.1)}
                    className="px-2 py-0.5 rounded-md bg-[#f1efe9] hover:bg-[#e5e2da] disabled:opacity-40 font-sketch-mono text-[10.5px] text-[#242329] cursor-pointer"
                  >
                    -0.1
                  </button>
                  <button
                    type="button"
                    data-testid="edit-nudge-z-plus"
                    disabled={isLocked}
                    onClick={() => worldEditStore.nudgeSelectedXZ(0, 0.1)}
                    className="px-2 py-0.5 rounded-md bg-[#f1efe9] hover:bg-[#e5e2da] disabled:opacity-40 font-sketch-mono text-[10.5px] text-[#242329] cursor-pointer"
                  >
                    +0.1
                  </button>
                </div>
              </div>
            </div>

            {/* Sliders: Height Y, Rotation Y, Scale */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
              {/* Height Y */}
              <div className="space-y-1">
                <div className="flex items-center justify-between gap-1">
                  <label
                    htmlFor="edit-prop-y"
                    className="font-sketch-mono text-[10.5px] text-[#6c6a74] whitespace-nowrap"
                  >
                    Y: <strong className="text-[#242329] tabular-nums">{selected.transform.y.toFixed(2)}</strong>
                  </label>
                  <button
                    type="button"
                    data-testid="edit-ground-y-btn"
                    disabled={isLocked}
                    onClick={() => worldEditStore.snapSelectedToGround()}
                    className="px-1.5 py-0.5 rounded bg-[#f1efe9] hover:bg-[#e5e2da] disabled:opacity-40 font-sketch-mono text-[10px] text-[#27315A] whitespace-nowrap cursor-pointer"
                  >
                    Ground
                  </button>
                </div>
                <input
                  id="edit-prop-y"
                  data-testid="edit-prop-y-slider"
                  type="range"
                  disabled={isLocked}
                  min={-0.25}
                  max={2.0}
                  step={0.05}
                  value={selected.transform.y}
                  onChange={(e) =>
                    worldEditStore.updateSelectedTransform(
                      { y: Number(e.target.value) },
                      false,
                      'Adjust height',
                    )
                  }
                  className="w-full accent-[#b7791f] disabled:opacity-40"
                />
              </div>

              {/* Rotation Y */}
              <div className="space-y-1">
                <div className="flex items-center justify-between gap-1">
                  <label
                    htmlFor="edit-prop-rot"
                    className="font-sketch-mono text-[10.5px] text-[#6c6a74]"
                  >
                    Rot Y: <strong className="text-[#242329] tabular-nums">{rotDeg}°</strong>
                  </label>
                  <button
                    type="button"
                    data-testid="edit-rot-45-btn"
                    disabled={isLocked}
                    onClick={() => worldEditStore.rotateSelectedByDeg(45)}
                    className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-[#f1efe9] hover:bg-[#e5e2da] disabled:opacity-40 font-sketch-mono text-[10px] text-[#27315A] cursor-pointer"
                  >
                    <RotateCw className="w-2.5 h-2.5" />
                    <span>+45°</span>
                  </button>
                </div>
                <input
                  id="edit-prop-rot"
                  data-testid="edit-prop-rot-slider"
                  type="range"
                  disabled={isLocked}
                  min={0}
                  max={360}
                  step={5}
                  value={rotDeg}
                  onChange={(e) =>
                    worldEditStore.updateSelectedTransform(
                      { rotY: degToRadNormalized(Number(e.target.value)) },
                      false,
                      'Rotate prop',
                    )
                  }
                  className="w-full accent-[#b7791f] disabled:opacity-40"
                />
              </div>

              {/* Scale */}
              <div className="space-y-1">
                <div className="flex items-center justify-between gap-1">
                  <label
                    htmlFor="edit-prop-scale"
                    className="font-sketch-mono text-[10.5px] text-[#6c6a74]"
                  >
                    Scale: <strong className="text-[#242329] tabular-nums">{selected.transform.scale.toFixed(2)}×</strong>
                  </label>
                  <button
                    type="button"
                    data-testid="edit-scale-reset-btn"
                    disabled={isLocked}
                    onClick={() => worldEditStore.resetSelectedScale()}
                    className="px-1.5 py-0.5 rounded bg-[#f1efe9] hover:bg-[#e5e2da] disabled:opacity-40 font-sketch-mono text-[10px] text-[#27315A] cursor-pointer"
                  >
                    1.0×
                  </button>
                </div>
                <input
                  id="edit-prop-scale"
                  data-testid="edit-prop-scale-slider"
                  type="range"
                  disabled={isLocked}
                  min={0.35}
                  max={2.25}
                  step={0.05}
                  value={selected.transform.scale}
                  onChange={(e) =>
                    worldEditStore.updateSelectedTransform(
                      { scale: Number(e.target.value) },
                      false,
                      'Scale prop',
                    )
                  }
                  className="w-full accent-[#b7791f] disabled:opacity-40"
                />
              </div>
            </div>

            {/* Action Buttons: Duplicate, Lock/Unlock, Delete */}
            <div className="flex items-center gap-2 pt-1 border-t border-[#242329]/12">
              <button
                type="button"
                data-testid="edit-duplicate-btn"
                onClick={() => {
                  soundEngine.unlock();
                  soundEngine.playPaperPop();
                  worldEditStore.duplicateSelected();
                }}
                className="flex-1 min-h-[34px] px-2.5 rounded-xl bg-white border border-[#242329]/25 hover:bg-[#f1efe9] text-xs font-sketch-mono text-[#242329] flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Copy className="w-3.5 h-3.5" />
                <span>Duplicate</span>
              </button>

              <button
                type="button"
                data-testid="edit-lock-btn"
                aria-pressed={isLocked}
                onClick={() => worldEditStore.toggleLockSelected()}
                className={`flex-1 min-h-[34px] px-2.5 rounded-xl border text-xs font-sketch-mono flex items-center justify-center gap-1.5 cursor-pointer transition-colors ${
                  isLocked
                    ? 'bg-[#b7791f] text-white border-[#8a5710]'
                    : 'bg-white text-[#242329] border-[#242329]/25 hover:bg-[#f1efe9]'
                }`}
              >
                {isLocked ? <Unlock className="w-3.5 h-3.5" /> : <Lock className="w-3.5 h-3.5" />}
                <span>{isLocked ? 'Unlock' : 'Lock'}</span>
              </button>

              <button
                type="button"
                data-testid="edit-delete-btn"
                disabled={isLocked}
                onClick={() => worldEditStore.deleteSelected()}
                className="flex-1 min-h-[34px] px-2.5 rounded-xl border border-[#962f26]/55 bg-[#fff5f5] hover:bg-[#fee7e7] disabled:opacity-40 text-xs font-sketch-mono text-[#962f26] flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>Delete</span>
              </button>
            </div>
          </section>
        ) : (
          <div
            data-testid="edit-empty-hint"
            className="pointer-events-auto px-4 py-2 rounded-full bg-[#242329]/88 text-[#FAF8F3] font-sketch-mono text-[11px] shadow-md text-center max-w-[calc(100vw-24px)]"
          >
            Tap any ground prop to select · Drag selected prop to move · Drag empty space to orbit
          </div>
        )}
      </div>
    </div>
  );
}
