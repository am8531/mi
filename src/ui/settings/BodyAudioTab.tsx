import { Volume2, VolumeX } from 'lucide-react';
import { miTuneStore, useMiTuneConfig } from '../../config/miTuneConfig';
import { worldStore, useWorldStore } from '../../store/worldStore';
import type {
  CloakStyleOption,
  HairColorId,
  HatStyleOption,
  OutfitThemeId,
  VoicePitchOption,
  WalkSpeedOption,
} from '../../types';
import {
  CategoryHeader,
  SectionCard,
  TuneSegmented,
  TuneSlider,
  TuneToggle,
} from './ControlPrimitives';

const HAIR_SWATCHES: { id: HairColorId; label: string; hex: string }[] = [
  { id: 'midnight', label: 'Indigo', hex: '#1C1B28' },
  { id: 'espresso', label: 'Ink', hex: '#242329' },
  { id: 'walnut', label: 'Walnut', hex: '#563829' },
  { id: 'auburn', label: 'Auburn', hex: '#7a3d33' },
  { id: 'honey', label: 'Cream', hex: '#c5a578' },
];

const OUTFIT_SWATCHES: {
  id: OutfitThemeId;
  label: string;
  primary: string;
  accent: string;
}[] = [
  { id: 'cobalt', label: 'Twilight', primary: '#27315A', accent: '#5a2f52' },
  { id: 'plum', label: 'Plum', primary: '#5a2f52', accent: '#27315A' },
  { id: 'sage', label: 'Slate', primary: '#44555b', accent: '#6c6a74' },
  { id: 'terracotta', label: 'Rosewood', primary: '#7c454a', accent: '#3d3948' },
];

export function BodyAudioTab() {
  const tune = useMiTuneConfig();
  const ba = tune.bodyAudio;
  const settings = useWorldStore((s) => s.settings);

  return (
    <div className="space-y-3.5">
      <CategoryHeader
        title="Body, Motion & Audio"
        subtitle="Runtime animation tuning, speech pacing, audio mixer & wardrobe"
        resetTestId="reset-category-bodyAudio"
        onReset={() => {
          miTuneStore.resetCategory('bodyAudio');
          worldStore.updateSettings({
            muted: false,
            masterVolume: 0.72,
            walkSpeed: 'normal',
            voicePitch: 'warm',
          });
        }}
      />

      {/* Runtime-Only Motion Tuning */}
      <SectionCard
        title="Motion & Expression (Runtime Scalars)"
        subtitle="Adjust gait, head responsiveness, blink cadence & bubble timing without altering proportions"
      >
        <TuneSegmented
          label="Walking Pace Preset"
          value={settings.walkSpeed}
          options={
            [
              { value: 'relaxed', label: 'Relaxed' },
              { value: 'normal', label: 'Normal' },
              { value: 'lively', label: 'Lively' },
            ] as ReadonlyArray<{ value: WalkSpeedOption; label: string }>
          }
          onChange={(next) => {
            worldStore.updateSettings({ walkSpeed: next });
            const scale = next === 'relaxed' ? 0.75 : next === 'lively' ? 1.3 : 1.0;
            miTuneStore.updateParam('bodyAudio', 'walkSpeedScale', scale);
          }}
        />

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-walk-speed"
            testId="slider-walk-speed"
            label="Walk Speed Scale"
            value={ba.walkSpeedScale}
            valueText={`${ba.walkSpeedScale.toFixed(2)}×`}
            min={0.4}
            max={2.0}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('bodyAudio', 'walkSpeedScale', v)}
          />
          <TuneSlider
            id="tune-step-bounce"
            label="Step Bounce Scale"
            value={ba.stepBounceScale}
            valueText={`${ba.stepBounceScale.toFixed(2)}×`}
            min={0.0}
            max={1.5}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('bodyAudio', 'stepBounceScale', v)}
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-cloak-tilt"
            label="Max Cloak Tilt"
            value={ba.maxCloakTiltDeg}
            valueText={`${ba.maxCloakTiltDeg.toFixed(1)}°`}
            min={4.0}
            max={12.0}
            step={0.5}
            onChange={(v) => miTuneStore.updateParam('bodyAudio', 'maxCloakTiltDeg', v)}
          />
          <TuneSlider
            id="tune-head-turn"
            label="Head Turn Speed"
            value={ba.headTurnSpeed}
            valueText={`${ba.headTurnSpeed.toFixed(1)}`}
            min={3.5}
            max={20.0}
            step={0.5}
            onChange={(v) => miTuneStore.updateParam('bodyAudio', 'headTurnSpeed', v)}
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-body-follow"
            label="Body Follow Angle"
            value={ba.bodyFollowThroughDeg}
            valueText={`${ba.bodyFollowThroughDeg}°`}
            min={10}
            max={55}
            step={1}
            onChange={(v) =>
              miTuneStore.updateParam('bodyAudio', 'bodyFollowThroughDeg', v)
            }
          />
          <TuneSlider
            id="tune-blink-interval"
            label="Blink Interval"
            value={ba.blinkIntervalSec}
            valueText={`${ba.blinkIntervalSec.toFixed(1)}s`}
            min={1.5}
            max={8.0}
            step={0.1}
            onChange={(v) => miTuneStore.updateParam('bodyAudio', 'blinkIntervalSec', v)}
          />
        </div>

        <div className="grid grid-cols-3 gap-2 pt-1 border-t border-[#242329]/10">
          <TuneSlider
            id="tune-emote-ttl"
            label="Emote TTL"
            value={ba.emoteTtlSec}
            valueText={`${ba.emoteTtlSec.toFixed(1)}s`}
            min={0.8}
            max={4.5}
            step={0.1}
            onChange={(v) => miTuneStore.updateParam('bodyAudio', 'emoteTtlSec', v)}
          />
          <TuneSlider
            id="tune-typewriter"
            label="Typewriter"
            value={ba.typewriterMsPerChar}
            valueText={`${ba.typewriterMsPerChar}ms`}
            min={15}
            max={80}
            step={1}
            onChange={(v) =>
              miTuneStore.updateParam('bodyAudio', 'typewriterMsPerChar', v)
            }
          />
          <TuneSlider
            id="tune-speech-fade"
            label="Auto-Fade"
            value={ba.speechAutoFadeSec}
            valueText={`${ba.speechAutoFadeSec.toFixed(1)}s`}
            min={2.0}
            max={12.0}
            step={0.5}
            onChange={(v) =>
              miTuneStore.updateParam('bodyAudio', 'speechAutoFadeSec', v)
            }
          />
        </div>
      </SectionCard>

      {/* Facial Expression Rig & Living Micro-Habits */}
      <SectionCard
        title="Facial Expression & Micro-Habits"
        subtitle="28-channel procedural face expressiveness, brow asymmetry, lip-sync & sketchbook FX"
      >
        <TuneSlider
          id="tune-expression-intensity"
          testId="slider-expression-intensity"
          label="Expression Intensity"
          value={ba.expressionIntensity}
          valueText={`${ba.expressionIntensity.toFixed(2)}×`}
          min={0.4}
          max={1.5}
          step={0.05}
          onChange={(v) =>
            miTuneStore.updateParam('bodyAudio', 'expressionIntensity', v)
          }
        />

        <TuneSegmented
          label="Idle Micro-Habits Frequency"
          value={ba.idleMicroHabitsFreq}
          options={[
            { value: 'off', label: 'Off' },
            { value: 'subtle', label: 'Subtle' },
            { value: 'lively', label: 'Lively' },
          ]}
          onChange={(next) =>
            miTuneStore.updateParam('bodyAudio', 'idleMicroHabitsFreq', next)
          }
        />

        <div className="space-y-2 pt-1 border-t border-[#242329]/10">
          <TuneToggle
            label="Asymmetric Brows & Eyes"
            subtitle="Quizzical single raised brow, smug uneven lids & playful winks"
            checked={ba.asymmetricBrowsEyes}
            testId="toggle-asymmetric-brows"
            onToggle={() =>
              miTuneStore.updateParam(
                'bodyAudio',
                'asymmetricBrowsEyes',
                !ba.asymmetricBrowsEyes,
              )
            }
          />
          <TuneToggle
            label="Speech Lip-Sync"
            subtitle="Character-synced mouth shapes & gentle brow pulses while talking"
            checked={ba.speechLipSyncEnabled}
            testId="toggle-speech-lipsync"
            onToggle={() =>
              miTuneStore.updateParam(
                'bodyAudio',
                'speechLipSyncEnabled',
                !ba.speechLipSyncEnabled,
              )
            }
          />
          <TuneToggle
            label="Sketchbook Face FX (Blush ///, Sweat, Gloom, Tears)"
            subtitle="Hand-drawn coral blush hatch, forehead gloom lines, cheek puffs & sweat bead"
            checked={ba.sketchbookFaceFxEnabled}
            testId="toggle-sketchbook-face-fx"
            onToggle={() =>
              miTuneStore.updateParam(
                'bodyAudio',
                'sketchbookFaceFxEnabled',
                !ba.sketchbookFaceFxEnabled,
              )
            }
          />
        </div>
      </SectionCard>

      {/* Full Audio Mixer */}
      <SectionCard
        title="Full Audio Mixer & Voice Synth"
        subtitle="Master gain, voice blip timbre, footsteps, carousel & studio ambience"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            {settings.muted ? (
              <VolumeX className="w-4 h-4 text-[#6c6a74]" />
            ) : (
              <Volume2 className="w-4 h-4 text-[#27315A]" />
            )}
            <div>
              <div className="text-xs font-medium text-[#242329]">
                Master Studio Audio
              </div>
              <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
                Voice blips, chimes, ukulele &amp; footsteps
              </div>
            </div>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Master Studio Audio"
            aria-checked={!settings.muted}
            onClick={() => {
              const nextMuted = !settings.muted;
              worldStore.updateSettings({ muted: nextMuted });
              miTuneStore.updateParam('bodyAudio', 'muted', nextMuted);
            }}
            className={`px-3 py-1 rounded-lg text-xs font-sketch-mono border cursor-pointer ${
              !settings.muted
                ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                : 'bg-[#e5e2da] text-[#242329] border-[#242329]/25'
            }`}
          >
            {settings.muted ? 'Muted' : 'On'}
          </button>
        </div>

        <TuneSlider
          id="master-volume-range"
          label="Master Volume"
          value={ba.masterVolume}
          valueText={`${Math.round(ba.masterVolume * 100)}%`}
          min={0}
          max={1}
          step={0.05}
          onChange={(v) => {
            miTuneStore.updateParam('bodyAudio', 'masterVolume', v);
            worldStore.updateSettings({ masterVolume: v });
          }}
        />

        <TuneToggle
          label="Vocal Synth Blips"
          subtitle="Soft mood-pitched speech blips while Mi talks"
          checked={settings.voiceBlipsEnabled}
          testId="toggle-voice-blips"
          onToggle={() =>
            worldStore.updateSettings({
              voiceBlipsEnabled: !settings.voiceBlipsEnabled,
            })
          }
        />

        <TuneSegmented
          label="Voice Chime Pitch Preset"
          value={settings.voicePitch}
          options={
            [
              { value: 'low', label: 'Mellow' },
              { value: 'warm', label: 'Warm' },
              { value: 'bright', label: 'Bright' },
            ] as ReadonlyArray<{ value: VoicePitchOption; label: string }>
          }
          onChange={(next) => {
            worldStore.updateSettings({ voicePitch: next });
            const hz = next === 'low' ? 405 : next === 'bright' ? 540 : 470;
            miTuneStore.updateParam('bodyAudio', 'baseVoicePitchHz', hz);
          }}
        />

        <div className="grid grid-cols-3 gap-2">
          <TuneSlider
            id="tune-base-pitch"
            label="Base Hz"
            value={ba.baseVoicePitchHz}
            valueText={`${ba.baseVoicePitchHz}Hz`}
            min={340}
            max={640}
            step={5}
            onChange={(v) =>
              miTuneStore.updateParam('bodyAudio', 'baseVoicePitchHz', v)
            }
          />
          <TuneSlider
            id="tune-pitch-var"
            label="Variance"
            value={ba.pitchVarianceHz}
            valueText={`±${ba.pitchVarianceHz}Hz`}
            min={0}
            max={80}
            step={2}
            onChange={(v) =>
              miTuneStore.updateParam('bodyAudio', 'pitchVarianceHz', v)
            }
          />
          <TuneSlider
            id="tune-lp-warmth"
            label="Warmth LP"
            value={ba.lowPassWarmthHz}
            valueText={`${ba.lowPassWarmthHz}Hz`}
            min={450}
            max={1600}
            step={20}
            onChange={(v) =>
              miTuneStore.updateParam('bodyAudio', 'lowPassWarmthHz', v)
            }
          />
        </div>

        <div className="grid grid-cols-2 gap-3 pt-1 border-t border-[#242329]/10">
          <TuneSlider
            id="tune-blips-vol"
            label="Voice Blips Gain"
            value={ba.voiceBlipsVolume}
            valueText={`${Math.round(ba.voiceBlipsVolume * 100)}%`}
            min={0}
            max={1}
            step={0.05}
            onChange={(v) =>
              miTuneStore.updateParam('bodyAudio', 'voiceBlipsVolume', v)
            }
          />
          <TuneSlider
            id="tune-footstep-vol"
            label="Footstep Foley"
            value={ba.footstepVolume}
            valueText={`${Math.round(ba.footstepVolume * 100)}%`}
            min={0}
            max={1}
            step={0.05}
            onChange={(v) =>
              miTuneStore.updateParam('bodyAudio', 'footstepVolume', v)
            }
          />
          <TuneSlider
            id="tune-carousel-vol"
            label="Carousel Music Box"
            value={ba.carouselMusicVolume}
            valueText={`${Math.round(ba.carouselMusicVolume * 100)}%`}
            min={0}
            max={1}
            step={0.05}
            onChange={(v) =>
              miTuneStore.updateParam('bodyAudio', 'carouselMusicVolume', v)
            }
          />
          <TuneSlider
            id="tune-ambient-vol"
            label="Ambient Piano/Drone"
            value={ba.ambientDroneVolume}
            valueText={`${Math.round(ba.ambientDroneVolume * 100)}%`}
            min={0}
            max={1}
            step={0.05}
            onChange={(v) =>
              miTuneStore.updateParam('bodyAudio', 'ambientDroneVolume', v)
            }
          />
        </div>
      </SectionCard>

      {/* Preserved Wardrobe & Style Controls */}
      <SectionCard
        title="Wardrobe & Sketchbook Style"
        subtitle="Cloak silhouette, hat, halftone screen-tone, hair & palette swatches"
      >
        <div className="flex items-center justify-between gap-2">
          <div>
            <div className="text-xs font-medium text-[#242329]">Cloak Silhouette</div>
            <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
              Closed bell cloak or split-front cloak
            </div>
          </div>
          <div
            role="group"
            aria-label="Cloak Style"
            className="inline-flex rounded-lg border border-[#242329] overflow-hidden shrink-0"
          >
            {(
              [
                ['closed', 'Closed Bell'],
                ['split', 'Split Cloak'],
              ] as [CloakStyleOption, string][]
            ).map(([cloakVal, cloakLabel]) => {
              const active = settings.cloakStyle === cloakVal;
              return (
                <button
                  key={cloakVal}
                  type="button"
                  data-testid={`cloak-style-${cloakVal}`}
                  aria-pressed={active}
                  onClick={() => worldStore.updateSettings({ cloakStyle: cloakVal })}
                  className={`px-2.5 py-1 text-[11px] font-sketch-mono cursor-pointer transition-colors ${
                    active
                      ? 'bg-[#27315A] text-[#FAF8F3]'
                      : 'bg-[#f8f7f3] text-[#242329] hover:bg-[#e5e2da]'
                  }`}
                >
                  {cloakLabel}
                </button>
              );
            })}
          </div>
        </div>

        <div className="flex items-center justify-between gap-2 pt-2 border-t border-[#242329]/10">
          <div>
            <div className="text-xs font-medium text-[#242329]">Wear Hat</div>
            <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
              Tap Mi&apos;s hat in 3D or switch style
            </div>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <div
              role="group"
              aria-label="Hat Style"
              className="inline-flex rounded-lg border border-[#242329] overflow-hidden"
            >
              {(
                [
                  ['sunhat', 'Sun Hat'],
                  ['beret', 'Beret'],
                ] as [HatStyleOption, string][]
              ).map(([styleVal, styleLabel]) => {
                const active = settings.hatStyle === styleVal;
                return (
                  <button
                    key={styleVal}
                    type="button"
                    data-testid={`hat-style-${styleVal}`}
                    aria-pressed={active}
                    onClick={() => worldStore.updateSettings({ hatStyle: styleVal })}
                    className={`px-2 py-1 text-[11px] font-sketch-mono cursor-pointer transition-colors ${
                      active
                        ? 'bg-[#27315A] text-[#FAF8F3]'
                        : 'bg-[#f8f7f3] text-[#242329] hover:bg-[#e5e2da]'
                    }`}
                  >
                    {styleLabel}
                  </button>
                );
              })}
            </div>
            <button
              type="button"
              role="switch"
              aria-label="Wear Hat"
              data-testid="toggle-hat-switch"
              aria-checked={settings.wearHat}
              onClick={() => worldStore.toggleHat()}
              className={`px-2.5 py-1 rounded-lg text-xs font-sketch-mono border border-[#242329] cursor-pointer ${
                settings.wearHat
                  ? 'bg-[#5a2f52] text-[#f8f7f3]'
                  : 'bg-[#e5e2da] text-[#242329]'
              }`}
            >
              {settings.wearHat ? 'On' : 'Off'}
            </button>
          </div>
        </div>

        <TuneToggle
          label="Halftone Shading"
          subtitle="Comic screen-tone dots across Mi's cel shadows"
          checked={settings.halftoneEnabled}
          testId="toggle-halftone-shading"
          onToggle={() =>
            worldStore.updateSettings({ halftoneEnabled: !settings.halftoneEnabled })
          }
        />

        <div className="pt-2 border-t border-[#242329]/10 space-y-2">
          <div className="text-xs font-medium text-[#242329]">Hair Color</div>
          <div className="grid grid-cols-5 gap-1.5">
            {HAIR_SWATCHES.map((swatch) => {
              const active = settings.hairColor === swatch.id;
              return (
                <button
                  key={swatch.id}
                  type="button"
                  data-testid={`hair-${swatch.id}`}
                  onClick={() => worldStore.updateSettings({ hairColor: swatch.id })}
                  className={`p-1.5 rounded-xl border flex flex-col items-center gap-1 cursor-pointer transition-colors ${
                    active
                      ? 'bg-[#e5e2da] border-[#27315A] ring-1 ring-[#27315A]'
                      : 'bg-[#FAF8F3] border-[#242329]/20 hover:bg-[#e5e2da]'
                  }`}
                >
                  <span
                    className="w-5 h-5 rounded-full border border-[#242329]/40"
                    style={{ backgroundColor: swatch.hex }}
                  />
                  <span className="font-sketch-mono text-[9.5px] text-[#242329]">
                    {swatch.label}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="pt-2 border-t border-[#242329]/10 space-y-2">
          <div className="text-xs font-medium text-[#242329]">
            Cloak &amp; Dress Palette
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {OUTFIT_SWATCHES.map((theme) => {
              const active = settings.outfitTheme === theme.id;
              return (
                <button
                  key={theme.id}
                  type="button"
                  data-testid={`outfit-${theme.id}`}
                  onClick={() => worldStore.updateSettings({ outfitTheme: theme.id })}
                  className={`px-2.5 py-2 rounded-xl border flex items-center justify-between gap-2 cursor-pointer transition-colors ${
                    active
                      ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                      : 'bg-[#FAF8F3] text-[#242329] border-[#242329]/20 hover:bg-[#e5e2da]'
                  }`}
                >
                  <span className="text-xs font-medium">{theme.label}</span>
                  <span className="flex items-center gap-1">
                    <span
                      className="w-3.5 h-3.5 rounded-full border border-[#fbf8f2]/70"
                      style={{ backgroundColor: theme.primary }}
                    />
                    <span
                      className="w-3 h-3 rounded-full border border-[#fbf8f2]/70"
                      style={{ backgroundColor: theme.accent }}
                    />
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </SectionCard>
    </div>
  );
}
