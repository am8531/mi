import { SlidersHorizontal } from 'lucide-react';
import {
  AVATAR_COAT_PALETTES,
  AVATAR_HAIR_PALETTES,
  AVATAR_SCARF_PALETTES,
  miConfigRef,
  miTuneStore,
  useMiTuneConfig,
  type AvatarHairStyle,
} from '../../config/miTuneConfig';
import {
  activateUserAvatar,
  deactivateUserAvatar,
  notifyAvatarLookChanged,
} from '../../character/userAvatarState';
import { useWorldStore, worldStore } from '../../store/worldStore';
import { openAvatarActionsPanel } from '../../components/AvatarActionOverlay';
import {
  CategoryHeader,
  SectionCard,
  TuneSegmented,
  TuneSlider,
  TuneToggle,
} from './ControlPrimitives';

const HAIR_OPTIONS: ReadonlyArray<{ value: AvatarHairStyle; label: string }> = [
  { value: 'short_cropped', label: 'Short' },
  { value: 'messy_bob', label: 'Bob' },
  { value: 'long_wavy', label: 'Long' },
  { value: 'ponytail', label: 'Ponytail' },
];

export function setAvatarWalkModeEnabled(enabled: boolean): void {
  if (enabled) {
    const miPos = worldStore.anim.position;
    activateUserAvatar(
      miPos[0],
      miPos[2],
      worldStore.anim.facingAngle,
      miConfigRef.current.world.clearingRadius,
      miConfigRef.current.avatar.avatarScale,
    );
    miTuneStore.updateParam('avatar', 'avatarEnabled', true);
    miTuneStore.updateParam('camera', 'showCameraJoystick', true);
    worldStore.setCameraFocus(
      miConfigRef.current.avatar.firstPersonEnabled ? 'first_person' : 'avatar',
    );
  } else {
    deactivateUserAvatar();
    miTuneStore.updateParam('avatar', 'avatarEnabled', false);
    miTuneStore.updateParam('avatar', 'firstPersonEnabled', false);
    const curFocus = worldStore.getState().cameraFocus;
    if (curFocus === 'avatar' || curFocus === 'together' || curFocus === 'first_person') {
      worldStore.setCameraFocus('auto');
    }
  }
}

export function setFirstPersonPovEnabled(enabled: boolean): void {
  if (enabled) {
    if (!miConfigRef.current.avatar.avatarEnabled) {
      const miPos = worldStore.anim.position;
      activateUserAvatar(
        miPos[0],
        miPos[2],
        worldStore.anim.facingAngle,
        miConfigRef.current.world.clearingRadius,
        miConfigRef.current.avatar.avatarScale,
      );
      miTuneStore.updateParam('avatar', 'avatarEnabled', true);
      miTuneStore.updateParam('camera', 'showCameraJoystick', true);
    }
    miTuneStore.updateParam('avatar', 'firstPersonEnabled', true);
    worldStore.setCameraFocus('first_person');
  } else {
    miTuneStore.updateParam('avatar', 'firstPersonEnabled', false);
    if (worldStore.getState().cameraFocus === 'first_person') {
      worldStore.setCameraFocus(miConfigRef.current.avatar.avatarEnabled ? 'avatar' : 'auto');
    }
  }
}

export function AvatarCoPlayTab() {
  const av = useMiTuneConfig().avatar;
  const cameraFocus = useWorldStore((s) => s.cameraFocus);
  const isFirstPersonActive = av.avatarEnabled && cameraFocus === 'first_person';

  return (
    <div className="space-y-3.5" data-testid="settings-avatar-tab-panel">
      <CategoryHeader
        title="Avatar & Co-Play"
        subtitle="Step into the 30m sketchbook meadow and walk alongside Mi"
        resetTestId="reset-category-avatar"
        onReset={() => {
          deactivateUserAvatar();
          miTuneStore.resetCategory('avatar');
          worldStore.setCameraFocus('auto');
        }}
      />

      <SectionCard
        title="Walk Alongside Mi"
        subtitle="Spawns your 3D sketchbook avatar, reveals the walking joystick, and lets Mi follow, wave, sit, and pass the ball with you"
      >
        <TuneToggle
          testId="settings-avatar-enabled-toggle"
          label="Walk With Mi (3D Avatar)"
          subtitle="Use the joystick or tap empty meadow ground to stroll; 1-finger drag orbits smoothly around you"
          checked={av.avatarEnabled}
          onToggle={() => setAvatarWalkModeEnabled(!av.avatarEnabled)}
        />

        <TuneToggle
          testId="settings-show-interaction-bar-toggle"
          label="Always Show Mi Interaction Bar"
          subtitle="Keep your customized Hug, Pat, Call Mi, Draw Here & Play Ball buttons visible even when not walking"
          checked={av.showInteractionBarWhenAvatarOff}
          onToggle={() =>
            miTuneStore.updateParam(
              'avatar',
              'showInteractionBarWhenAvatarOff',
              !av.showInteractionBarWhenAvatarOff,
            )
          }
        />

        <div className="pt-1 flex items-center justify-between gap-2 border-t border-[#1E2442]/10">
          <div className="min-w-0">
            <div className="font-sketch-mono text-[11px] font-medium text-[#242329]">
              Mi Interaction Buttons &amp; Layout
            </div>
            <div className="font-sketch-mono text-[10px] text-[#555463]">
              Pin up to 10 of 17 actions, reorder, drag anywhere, change layout, anchor, scale &amp; opacity
            </div>
          </div>
          <button
            type="button"
            data-testid="settings-customize-avatar-shortcuts-btn"
            onClick={() => {
              worldStore.setActiveDrawer('none');
              window.setTimeout(() => openAvatarActionsPanel('shortcuts'), 40);
            }}
            className="shrink-0 px-3 py-1.5 rounded-xl bg-[#1E2442] text-[#FAF8F3] hover:bg-[#2a325c] font-sketch-mono text-[10.5px] font-medium inline-flex items-center gap-1.5 cursor-pointer transition-colors"
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            <span>Customize Layout</span>
          </button>
        </div>
      </SectionCard>

      <SectionCard
        title="First-Person POV"
        subtitle="Walk through the 30m meadow at eye level and meet Mi face to face"
      >
        <TuneToggle
          testId="settings-fp-toggle"
          label="First-Person View"
          subtitle="Auto-enables Avatar Mode, hides your body to prevent clipping, and lets 1-finger drag look 360° around"
          checked={isFirstPersonActive}
          onToggle={() => setFirstPersonPovEnabled(!isFirstPersonActive)}
        />

        <TuneSlider
          id="settings-fp-sens"
          testId="settings-fp-sens-slider"
          label="First-Person Look Sensitivity"
          hint="Controls horizontal & vertical look speed while dragging on canvas"
          value={av.firstPersonLookSensitivity}
          valueText={`${av.firstPersonLookSensitivity.toFixed(2)}×`}
          min={0.4}
          max={2.2}
          step={0.05}
          onChange={(v) => miTuneStore.updateParam('avatar', 'firstPersonLookSensitivity', v)}
        />

        <TuneToggle
          testId="settings-fp-headbob-toggle"
          label="Gentle Walk Head-Bob"
          subtitle="Subtle ±2cm rhythmic step motion while walking in First-Person POV"
          checked={av.firstPersonHeadBob}
          onToggle={() =>
            miTuneStore.updateParam('avatar', 'firstPersonHeadBob', !av.firstPersonHeadBob)
          }
        />
      </SectionCard>

      <SectionCard
        title="Wardrobe & Hair"
        subtitle="Curated matte-pastel sketchbook palettes synced live to your 3D avatar"
      >
        <div className="space-y-1.5">
          <div className="font-sketch-mono text-[11px] font-medium text-[#242329]">
            Coat Palette
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {AVATAR_COAT_PALETTES.map((p) => {
              const selected = av.coatColor.toLowerCase() === p.hex.toLowerCase();
              return (
                <button
                  key={p.id}
                  type="button"
                  data-testid={`settings-coat-${p.id}`}
                  aria-pressed={selected}
                  onClick={() => {
                    miTuneStore.updateParam('avatar', 'coatColor', p.hex);
                    notifyAvatarLookChanged('coat');
                  }}
                  className={`px-2.5 py-1.5 rounded-lg border font-sketch-mono text-[10.5px] inline-flex items-center gap-1.5 cursor-pointer transition-colors ${
                    selected
                      ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                      : 'bg-white text-[#242329] border-[#242329]/20 hover:bg-[#f2efe8]'
                  }`}
                >
                  <span
                    className="w-3.5 h-3.5 rounded-full border border-white/80 shrink-0"
                    style={{ backgroundColor: p.hex }}
                  />
                  <span>{p.label}</span>
                </button>
              );
            })}
          </div>
        </div>

        <TuneSegmented
          label="Hair Style"
          value={av.hairStyle}
          options={HAIR_OPTIONS}
          testIdPrefix="settings-hairstyle"
          onChange={(next) => {
            miTuneStore.updateParam('avatar', 'hairStyle', next);
            notifyAvatarLookChanged('hair');
          }}
        />

        <div className="space-y-1.5">
          <div className="font-sketch-mono text-[11px] font-medium text-[#242329]">
            Hair Color
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {AVATAR_HAIR_PALETTES.map((p) => {
              const selected = av.hairColor.toLowerCase() === p.hex.toLowerCase();
              return (
                <button
                  key={p.id}
                  type="button"
                  data-testid={`settings-haircolor-${p.id}`}
                  aria-pressed={selected}
                  onClick={() => miTuneStore.updateParam('avatar', 'hairColor', p.hex)}
                  className={`px-2.5 py-1.5 rounded-lg border font-sketch-mono text-[10.5px] inline-flex items-center gap-1.5 cursor-pointer transition-colors ${
                    selected
                      ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                      : 'bg-white text-[#242329] border-[#242329]/20 hover:bg-[#f2efe8]'
                  }`}
                >
                  <span
                    className="w-3.5 h-3.5 rounded-full border border-white/80 shrink-0"
                    style={{ backgroundColor: p.hex }}
                  />
                  <span>{p.label}</span>
                </button>
              );
            })}
          </div>
        </div>

        <TuneToggle
          testId="settings-scarf-toggle"
          label="Cozy Knit Scarf"
          subtitle="Wrapped sketchbook neck scarf with draped front tail"
          checked={av.scarfEnabled}
          onToggle={() => miTuneStore.updateParam('avatar', 'scarfEnabled', !av.scarfEnabled)}
        />

        {av.scarfEnabled && (
          <div className="flex flex-wrap items-center gap-2">
            {AVATAR_SCARF_PALETTES.map((p) => {
              const selected = av.scarfColor.toLowerCase() === p.hex.toLowerCase();
              return (
                <button
                  key={p.id}
                  type="button"
                  data-testid={`settings-scarf-${p.id}`}
                  aria-pressed={selected}
                  onClick={() => miTuneStore.updateParam('avatar', 'scarfColor', p.hex)}
                  className={`px-2 py-1 rounded-lg border font-sketch-mono text-[10px] inline-flex items-center gap-1.5 cursor-pointer transition-colors ${
                    selected
                      ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                      : 'bg-white text-[#242329] border-[#242329]/20 hover:bg-[#f2efe8]'
                  }`}
                >
                  <span
                    className="w-3 h-3 rounded-full border border-white/80 shrink-0"
                    style={{ backgroundColor: p.hex }}
                  />
                  <span>{p.label}</span>
                </button>
              );
            })}
          </div>
        )}

        <TuneSlider
          id="settings-avatar-scale"
          testId="settings-avatar-scale-slider"
          label="Avatar Height Scale"
          hint="Default 1.08× stands naturally beside Mi"
          value={av.avatarScale}
          valueText={`${av.avatarScale.toFixed(2)}×`}
          min={0.95}
          max={1.25}
          step={0.01}
          onChange={(v) => miTuneStore.updateParam('avatar', 'avatarScale', v)}
        />
      </SectionCard>
    </div>
  );
}
