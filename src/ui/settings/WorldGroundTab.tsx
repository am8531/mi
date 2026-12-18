import { useState } from 'react';
import {
  Clock,
  CloudRain,
  Flower2,
  Maximize2,
  Moon,
  Pencil,
  RotateCcw,
  Sparkles,
  Sun,
  Sunset,
  Wind,
} from 'lucide-react';
import {
  miTuneStore,
  useMiTuneConfig,
  type PerimeterFenceStyle,
  type SkyThemePreset,
} from '../../config/miTuneConfig';
import {
  SPACE_SIZE_PRESETS,
  matchSpaceSizePreset,
} from '../../scene/worldSpaceMath';
import type { MeadowGrassDensity } from '../../world/miMeadowPolish';
import { getEffectiveButterflyCount } from '../../scene/raycastVisibility';
import { worldEditStore } from '../../store/worldEditStore';
import { worldStore, useWorldStore } from '../../store/worldStore';
import { useBrainSnapshot } from '../../brain/miBrainRuntime';
import { formatClockHour, getCircadianPhase } from '../../utils/circadian';
import type {
  CircadianClockMode,
  GardenWeather,
  StringLightsMode,
  TimeOfDay,
} from '../../types';
import {
  CategoryHeader,
  SectionCard,
  TuneSegmented,
  TuneSlider,
  TuneToggle,
} from './ControlPrimitives';

function CircadianClockReadout() {
  const brainSnap = useBrainSnapshot();
  return (
    <span className="font-sketch-mono text-xs text-[#27315A] font-medium tabular-nums">
      {brainSnap.circadianTime} · {brainSnap.circadianPhase}
    </span>
  );
}

const SKY_PRESET_OPTIONS: ReadonlyArray<{ value: SkyThemePreset; label: string }> = [
  { value: 'paper_daylight', label: 'Paper Day' },
  { value: 'overcast', label: 'Overcast' },
  { value: 'night', label: 'Night' },
  { value: 'dream', label: 'Dream' },
];

const FENCE_STYLE_OPTIONS: ReadonlyArray<{ value: PerimeterFenceStyle; label: string }> = [
  { value: 'partial_back', label: 'Partial Back' },
  { value: 'full_ring', label: 'Full Ring' },
  { value: 'open_horizon', label: 'Open Horizon' },
];

const MEADOW_GRASS_OPTIONS: ReadonlyArray<{ value: MeadowGrassDensity; label: string }> = [
  { value: 'off', label: 'Off' },
  { value: 'cozy', label: 'Cozy' },
  { value: 'lush', label: 'Lush' },
];

export function WorldGroundTab() {
  const tune = useMiTuneConfig();
  const w = tune.world;
  const settings = useWorldStore((s) => s.settings);
  const physicsBlockCount = useWorldStore((s) => s.physicsBlockCount);
  const portableLanternCarried = useWorldStore((s) => s.portableLanternCarried);

  const [confirmResetLayout, setConfirmResetLayout] = useState(false);

  return (
    <div className="space-y-3.5">
      <CategoryHeader
        title="World & Ground"
        subtitle="Clearing geometry, lighting, ink outlines, weather & ground layout"
        resetTestId="reset-category-world"
        onReset={() => miTuneStore.resetCategory('world')}
      />

      {/* Ground Edit Mode Quick Actions */}
      <SectionCard
        title="3D Ground Layout Editor"
        subtitle="Opt-in safe editing — move, elevate, rotate, scale, lock or spawn props"
        testId="settings-ground-edit-card"
      >
        <div className="flex flex-col gap-2">
          <button
            type="button"
            data-testid="settings-enter-edit-mode-btn"
            onClick={() => {
              worldStore.setActiveDrawer('none');
              worldEditStore.setEditMode(true);
            }}
            className="w-full py-2.5 px-3 rounded-xl bg-[#d97706] hover:bg-[#b45309] text-white font-sketch-mono text-xs font-semibold flex items-center justify-center gap-2 transition-colors cursor-pointer"
          >
            <Pencil className="w-3.5 h-3.5" />
            <span>Enter Ground Edit Mode</span>
          </button>

          {!confirmResetLayout ? (
            <button
              type="button"
              data-testid="settings-reset-layout-btn"
              onClick={() => setConfirmResetLayout(true)}
              className="w-full py-1.5 px-3 rounded-lg border border-[#242329]/22 bg-[#FAF8F3] hover:bg-[#ebe7dc] text-[#242329] font-sketch-mono text-[11px] flex items-center justify-center gap-1.5 cursor-pointer transition-colors"
            >
              <RotateCcw className="w-3 h-3" />
              <span>Reset Ground Layout to Default</span>
            </button>
          ) : (
            <div className="p-2 rounded-lg bg-[#fef2f2] border border-[#962f26]/35 space-y-1.5">
              <div className="font-sketch-mono text-[10.5px] text-[#962f26]">
                Restore all built-in props &amp; remove placed edits?
              </div>
              <div className="flex gap-1.5">
                <button
                  type="button"
                  data-testid="settings-reset-layout-confirm"
                  onClick={() => {
                    worldEditStore.resetLayout();
                    setConfirmResetLayout(false);
                  }}
                  className="flex-1 py-1.5 rounded-lg bg-[#962f26] text-white font-sketch-mono text-[11px] font-medium cursor-pointer"
                >
                  Yes, Restore
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmResetLayout(false)}
                  className="flex-1 py-1.5 rounded-lg bg-white border border-[#242329]/20 font-sketch-mono text-[11px] cursor-pointer"
                >
                  Cancel
                </button>
              </div>
            </div>
          )}
        </div>
      </SectionCard>

      {/* Space Size, Prop Spread, Fence & Living Meadow Details */}
      <SectionCard
        title="Space Size & Meadow"
        subtitle="Expandable open clearing (6m–30m), smart prop spread, fence & grass"
        testId="settings-world-space-card"
      >
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-[#242329] inline-flex items-center gap-1.5">
              <Maximize2 className="w-3.5 h-3.5 text-[#27315A]" />
              <span>Space Size Presets</span>
            </span>
            <span className="font-sketch-mono text-[10.5px] text-[#6c6a74] tabular-nums">
              {w.clearingRadius.toFixed(1)}m radius
            </span>
          </div>
          <div className="grid grid-cols-4 gap-1.5">
            {SPACE_SIZE_PRESETS.map((preset) => {
              const active = matchSpaceSizePreset(w.clearingRadius) === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  data-testid={`space-preset-${preset.id}`}
                  onClick={() => {
                    miTuneStore.updateParam('world', 'clearingRadius', preset.radius);
                    miTuneStore.updateParam('world', 'propSpread', preset.spread);
                  }}
                  className={`py-1.5 px-1.5 rounded-lg border text-center transition-colors cursor-pointer ${
                    active
                      ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                      : 'bg-[#FAF8F3] text-[#242329] border-[#242329]/20 hover:bg-[#e5e2da]'
                  }`}
                >
                  <div className="text-[11px] font-medium leading-tight">{preset.label}</div>
                  <div
                    className={`font-sketch-mono text-[9.5px] tabular-nums ${
                      active ? 'text-[#FAF8F3]/80' : 'text-[#6c6a74]'
                    }`}
                  >
                    {preset.subtitle}
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        <TuneSlider
          id="tune-clearing-radius"
          testId="slider-clearing-radius"
          label="Space Radius"
          value={w.clearingRadius}
          valueText={`${w.clearingRadius.toFixed(1)} m`}
          min={6.0}
          max={30.0}
          step={0.5}
          onChange={(v) => miTuneStore.updateParam('world', 'clearingRadius', v)}
        />

        <TuneSlider
          id="tune-prop-spread"
          testId="slider-prop-spread"
          label="Prop Spread"
          value={w.propSpread}
          valueText={`${w.propSpread.toFixed(2)}×`}
          min={0.7}
          max={2.2}
          step={0.05}
          onChange={(v) => miTuneStore.updateParam('world', 'propSpread', v)}
        />

        <TuneToggle
          label="Auto-Scale Unlocked Props"
          subtitle="Smoothly scale unlocked prop positions as Space Size changes (locked props stay put)"
          checked={w.autoScaleUnlockedProps}
          testId="toggle-auto-scale-props"
          onToggle={() =>
            miTuneStore.updateParam('world', 'autoScaleUnlockedProps', !w.autoScaleUnlockedProps)
          }
        />

        <button
          type="button"
          data-testid="settings-spread-props-btn"
          onClick={() => worldEditStore.spreadPropsEvenly()}
          className="w-full py-2 px-3 rounded-xl border border-[#27315A]/30 bg-[#eef1f8] hover:bg-[#dfe5f3] text-[#27315A] font-sketch-mono text-[11px] font-semibold flex items-center justify-center gap-1.5 transition-colors cursor-pointer"
        >
          <Sparkles className="w-3.5 h-3.5" />
          <span>Spread Props Out Evenly</span>
        </button>

        <div className="pt-1 border-t border-[#242329]/10 space-y-2.5">
          <TuneSegmented
            label="Perimeter Fence Style"
            value={w.fenceStyle}
            options={FENCE_STYLE_OPTIONS}
            testIdPrefix="fence-style"
            onChange={(next) => miTuneStore.updateParam('world', 'fenceStyle', next)}
          />

          <TuneSegmented
            label="Meadow Grass Density"
            value={w.meadowGrassDensity}
            options={MEADOW_GRASS_OPTIONS}
            testIdPrefix="meadow-grass-density"
            onChange={(next) => miTuneStore.updateParam('world', 'meadowGrassDensity', next)}
          />

          <TuneSlider
            id="tune-foliage-density"
            testId="slider-foliage-density"
            label="Ground Foliage Density"
            value={w.foliageDensity}
            valueText={`${w.foliageDensity}%`}
            min={0}
            max={100}
            step={5}
            onChange={(v) => miTuneStore.updateParam('world', 'foliageDensity', v)}
          />
        </div>
      </SectionCard>

      {/* Clearing, Lighting, Fog & Ink */}
      <SectionCard
        title="Lighting, Fog & Ink"
        subtitle="Live 60 FPS scene shader, adaptive fog, and outline controls"
      >
        <TuneSegmented
          label="Sky Theme Preset"
          value={w.skyPreset}
          options={SKY_PRESET_OPTIONS}
          testIdPrefix="sky-preset"
          onChange={(next) => miTuneStore.updateParam('world', 'skyPreset', next)}
        />

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-ambient-light"
            label="Ambient Light"
            value={w.ambientLightIntensity}
            valueText={`${Math.round(w.ambientLightIntensity * 100)}%`}
            min={0.2}
            max={2.2}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('world', 'ambientLightIntensity', v)}
          />
          <TuneSlider
            id="tune-dir-light"
            label="Key Sun Light"
            value={w.directionalLightIntensity}
            valueText={`${Math.round(w.directionalLightIntensity * 100)}%`}
            min={0.2}
            max={2.4}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('world', 'directionalLightIntensity', v)}
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-fog-density"
            label="Fog Density"
            value={w.fogDensity}
            valueText={w.fogDensity.toFixed(3)}
            min={0.0}
            max={0.08}
            step={0.002}
            onChange={(v) => miTuneStore.updateParam('world', 'fogDensity', v)}
          />
          <TuneSlider
            id="tune-exposure"
            label="Exposure"
            value={settings.exposure}
            valueText={settings.exposure.toFixed(2)}
            min={0.85}
            max={1.35}
            step={0.02}
            onChange={(v) => worldStore.updateSettings({ exposure: v })}
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-ink-thickness"
            label="Ink Outline Width"
            value={w.inkOutlineThickness}
            valueText={`${w.inkOutlineThickness.toFixed(2)}×`}
            min={0.6}
            max={1.6}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('world', 'inkOutlineThickness', v)}
          />
          <TuneSlider
            id="tune-ink-darkness"
            label="Ink Darkness"
            value={w.inkOutlineDarkness}
            valueText={`${Math.round(w.inkOutlineDarkness * 100)}%`}
            min={0.3}
            max={1.4}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('world', 'inkOutlineDarkness', v)}
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-lamp-glow"
            label="Streetlamp Glow"
            value={w.streetlampGlowIntensity}
            valueText={`${w.streetlampGlowIntensity.toFixed(2)}×`}
            min={0.1}
            max={2.5}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('world', 'streetlampGlowIntensity', v)}
          />
          <TuneSlider
            id="tune-carousel-speed"
            label="Carousel Spin"
            value={w.carouselSpinSpeed}
            valueText={`${w.carouselSpinSpeed.toFixed(2)}×`}
            min={0.2}
            max={2.5}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('world', 'carouselSpinSpeed', v)}
          />
        </div>

        <div className="pt-1 border-t border-[#242329]/10 space-y-2.5">
          <TuneToggle
            label="Soft Sun Shadows"
            subtitle="Real-time shadow maps on GPU devices"
            checked={settings.shadowsEnabled}
            onToggle={() =>
              worldStore.updateSettings({ shadowsEnabled: !settings.shadowsEnabled })
            }
          />
          <TuneToggle
            label="Animated Paper Grain"
            subtitle="Subtle living linen texture overlay"
            checked={settings.paperGrainEnabled}
            onToggle={() =>
              worldStore.updateSettings({
                paperGrainEnabled: !settings.paperGrainEnabled,
              })
            }
          />
          <TuneToggle
            label="Floating Dust & Petals"
            subtitle="Soft sketchbook flecks & sun motes drifting through the clearing"
            checked={w.floatingDustEnabled}
            onToggle={() =>
              miTuneStore.updateParam('world', 'floatingDustEnabled', !w.floatingDustEnabled)
            }
          />
          <TuneToggle
            label="Warm Paper Vignette"
            subtitle="Soft watercolor edge framing for gentle sketchbook depth"
            checked={w.warmPaperVignette}
            testId="toggle-warm-paper-vignette"
            onToggle={() =>
              miTuneStore.updateParam('world', 'warmPaperVignette', !w.warmPaperVignette)
            }
          />
        </div>
      </SectionCard>

      {/* Ambient Creatures & Props */}
      <SectionCard
        title="Garden Life, Weather & Props"
        subtitle="Butterflies, paper weather, fairy lights, gazebo & stone blocks"
      >
        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-butterfly-count"
            label="Butterfly Count"
            value={w.butterflyCount}
            valueText={`${w.butterflyCount}`}
            min={0}
            max={12}
            step={1}
            onChange={(v) => miTuneStore.updateParam('world', 'butterflyCount', v)}
          />
          <TuneSlider
            id="tune-butterfly-speed"
            label="Butterfly Speed"
            value={w.butterflySpeed}
            valueText={`${w.butterflySpeed.toFixed(2)}×`}
            min={0.3}
            max={2.2}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('world', 'butterflySpeed', v)}
          />
        </div>

        <div className="flex items-center justify-between gap-2">
          <div>
            <div className="text-xs font-medium text-[#242329]">
              Garden Butterflies &amp; Fireflies
            </div>
            <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
              {getEffectiveButterflyCount(w.butterflyCount, settings.ambientLife)} active around the clearing
            </div>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              data-testid="flutter-butterflies-btn"
              disabled={getEffectiveButterflyCount(w.butterflyCount, settings.ambientLife) <= 0}
              onClick={() => worldStore.scatterButterflies('user')}
              className="px-2.5 py-1 rounded-lg text-[11px] font-sketch-mono border border-[#242329]/25 bg-[#FAF8F3] hover:bg-[#e5e2da] disabled:opacity-45 disabled:cursor-not-allowed cursor-pointer"
            >
              Flutter
            </button>
            <button
              type="button"
              role="switch"
              aria-label="Garden Butterflies & Fireflies"
              aria-checked={settings.ambientLife}
              onClick={() =>
                worldStore.updateSettings({ ambientLife: !settings.ambientLife })
              }
              className={`px-3 py-1 rounded-lg text-xs font-sketch-mono border cursor-pointer ${
                settings.ambientLife
                  ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                  : 'bg-[#e5e2da] text-[#242329] border-[#242329]/25'
              }`}
            >
              {settings.ambientLife ? 'On' : 'Off'}
            </button>
          </div>
        </div>

        <div>
          <div className="text-xs font-medium text-[#242329] mb-1.5">Paper Weather</div>
          <div className="grid grid-cols-3 gap-1.5">
            {(
              [
                ['breeze', 'Quiet', Wind],
                ['petals', 'Flecks', Flower2],
                ['drizzle', 'Rain', CloudRain],
              ] as [GardenWeather, string, typeof Wind][]
            ).map(([id, label, Icon]) => (
              <button
                key={id}
                type="button"
                data-testid={`weather-${id}`}
                onClick={() => worldStore.updateSettings({ weather: id })}
                className={`py-1.5 px-2 rounded-lg text-xs font-medium border flex items-center justify-center gap-1.5 cursor-pointer ${
                  settings.weather === id
                    ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                    : 'bg-[#FAF8F3] text-[#242329] border-[#242329]/20 hover:bg-[#e5e2da]'
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span>{label}</span>
              </button>
            ))}
          </div>
        </div>

        <TuneSegmented
          label="Draped String Fairy Lights"
          value={settings.stringLights}
          options={
            [
              { value: 'auto', label: 'Auto' },
              { value: 'on', label: 'Always On' },
              { value: 'off', label: 'Off' },
            ] as ReadonlyArray<{ value: StringLightsMode; label: string }>
          }
          onChange={(next) => worldStore.updateSettings({ stringLights: next })}
        />

        <div className="pt-1 border-t border-[#242329]/10 space-y-2.5">
          <TuneToggle
            label="Free-Will Solo Activities"
            subtitle="Let Mi play chimes, spin pinwheels, sketch, kick the ball & stargaze solo"
            checked={tune.brain.freeWillActivitiesEnabled}
            testId="world-toggle-free-will-activities"
            onToggle={() =>
              miTuneStore.updateParam(
                'brain',
                'freeWillActivitiesEnabled',
                !tune.brain.freeWillActivitiesEnabled,
              )
            }
          />

          <TuneToggle
            label="Lantern Gazebo Pavilion"
            subtitle="Octagonal paper lantern roof over the bench"
            checked={settings.gazeboEnabled}
            testId="toggle-gazebo"
            onToggle={() => worldStore.toggleGazebo('user')}
          />

          <div className="flex items-center justify-between gap-2">
            <div>
              <div className="text-xs font-medium text-[#242329]">
                Warm Glowing Lantern
              </div>
              <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
                Hand-held amber glow in Mi&apos;s orb hand
              </div>
            </div>
            <button
              type="button"
              role="switch"
              aria-label="Warm Glowing Lantern"
              data-testid="toggle-portable-lantern"
              aria-checked={portableLanternCarried}
              onClick={() => worldStore.togglePortableLantern('toggle_carry')}
              className={`px-3 py-1 rounded-lg text-xs font-sketch-mono border cursor-pointer ${
                portableLanternCarried
                  ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                  : 'bg-[#e5e2da] text-[#242329] border-[#242329]/25'
              }`}
            >
              {portableLanternCarried ? 'Mi Carrying' : 'By Bench'}
            </button>
          </div>

          <div className="flex items-center justify-between gap-2">
            <div>
              <div className="text-xs font-medium text-[#242329]">
                Stackable Stone Blocks
              </div>
              <div
                data-testid="physics-block-count"
                className="font-sketch-mono text-[10px] text-[#6c6a74]"
              >
                {physicsBlockCount}/4 in clearing · can bonk or startle Mi
              </div>
            </div>
            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                data-testid="drop-block-btn"
                onClick={() => worldStore.dropPhysicsBlock(false)}
                className="px-2 py-1 rounded-lg text-[10.5px] font-sketch-mono border border-[#27315A] bg-[#27315A] text-[#FAF8F3] cursor-pointer"
              >
                Drop
              </button>
              <button
                type="button"
                data-testid="drop-block-mi-btn"
                onClick={() => worldStore.dropPhysicsBlock(true)}
                className="px-2 py-1 rounded-lg text-[10.5px] font-sketch-mono border border-[#242329]/25 bg-[#FAF8F3] hover:bg-[#e5e2da] cursor-pointer"
              >
                Near Mi
              </button>
              {physicsBlockCount > 0 && (
                <button
                  type="button"
                  data-testid="clear-blocks-btn"
                  onClick={() => worldStore.clearPhysicsBlocks()}
                  className="px-2 py-1 rounded-lg text-[10.5px] font-sketch-mono border border-[#242329]/25 bg-[#FAF8F3] text-[#6c6a74] hover:bg-[#e5e2da] cursor-pointer"
                >
                  Clear
                </button>
              )}
            </div>
          </div>
        </div>
      </SectionCard>

      {/* Continuous 24-Hour Circadian Clock */}
      <section
        data-testid="circadian-clock-section"
        className="p-3.5 rounded-xl bg-white border border-[#242329]/20 space-y-3"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Clock className="w-4 h-4 text-[#27315A]" />
            <div className="text-xs font-semibold text-[#242329]">
              24-Hour Circadian Clock &amp; Sun Arc
            </div>
          </div>
          <CircadianClockReadout />
        </div>

        <div className="grid grid-cols-3 gap-1.5">
          {(
            [
              ['realtime', 'Real Local'],
              ['accelerated', 'Cozy 12m'],
              ['manual', 'Manual'],
            ] as [CircadianClockMode, string][]
          ).map(([mode, label]) => (
            <button
              key={mode}
              type="button"
              data-testid={`clock-mode-${mode}`}
              onClick={() => worldStore.updateSettings({ clockMode: mode })}
              className={`py-1.5 px-2 rounded-lg text-xs font-medium border cursor-pointer ${
                settings.clockMode === mode
                  ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                  : 'bg-[#FAF8F3] text-[#242329] border-[#242329]/20 hover:bg-[#e5e2da]'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <TuneSlider
          id="circadian-manual-hour"
          testId="circadian-hour-slider"
          label="Sky & Sun/Moon Time"
          value={settings.manualHour}
          valueText={`${formatClockHour(settings.manualHour)} (${getCircadianPhase(settings.manualHour)})`}
          min={0}
          max={23.75}
          step={0.25}
          onChange={(v) =>
            worldStore.updateSettings({ clockMode: 'manual', manualHour: v })
          }
        />

        <div className="grid grid-cols-3 gap-1.5">
          {(
            [
              ['golden', 'Paper', Sun],
              ['morning', 'Mist', Sunset],
              ['twilight', 'Dusk', Moon],
            ] as [TimeOfDay, string, typeof Sun][]
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              type="button"
              onClick={() => worldStore.updateSettings({ timeOfDay: id })}
              className={`py-1.5 px-2 rounded-lg text-xs font-medium border flex items-center justify-center gap-1.5 cursor-pointer ${
                settings.timeOfDay === id && settings.clockMode === 'manual'
                  ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                  : 'bg-[#FAF8F3] text-[#242329] border-[#242329]/20 hover:bg-[#e5e2da]'
              }`}
            >
              <Icon className="w-3.5 h-3.5 shrink-0" />
              <span>{label}</span>
            </button>
          ))}
        </div>

        <div className="pt-2 border-t border-[#242329]/10 space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <div>
              <label
                htmlFor="sun-height-slider"
                className="text-xs font-medium text-[#242329] block"
              >
                Sun Height Override
              </label>
              <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
                {settings.sunHeight === null
                  ? 'auto circadian sky arc'
                  : `manual altitude ${Math.round(settings.sunHeight * 100)}%`}
              </div>
            </div>
            <button
              type="button"
              data-testid="sun-height-auto-btn"
              onClick={() => worldStore.updateSettings({ sunHeight: null })}
              className={`px-2.5 py-1 rounded-lg text-[11px] font-sketch-mono border cursor-pointer ${
                settings.sunHeight === null
                  ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                  : 'bg-[#FAF8F3] text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
              }`}
            >
              Auto
            </button>
          </div>
          <input
            id="sun-height-slider"
            type="range"
            data-testid="sun-height-slider"
            aria-label="Sun Height"
            min={0}
            max={1}
            step={0.01}
            value={settings.sunHeight ?? 0.65}
            onChange={(e) =>
              worldStore.updateSettings({ sunHeight: Number(e.target.value) })
            }
            className="w-full accent-[#27315A] cursor-pointer"
          />
        </div>
      </section>
    </div>
  );
}
