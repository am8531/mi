import {
  miTuneStore,
  useMiTuneConfig,
  type DefaultCameraModeOption,
} from '../../config/miTuneConfig';
import { worldStore, useWorldStore } from '../../store/worldStore';
import {
  miFirstPersonVision,
  useFirstPersonVision,
} from '../../brain/miFirstPersonVision';
import {
  CategoryHeader,
  SectionCard,
  TuneSegmented,
  TuneSlider,
  TuneToggle,
} from './ControlPrimitives';

const CAMERA_MODE_OPTIONS: ReadonlyArray<{
  value: DefaultCameraModeOption;
  label: string;
}> = [
  { value: 'auto', label: 'Auto' },
  { value: 'mi', label: 'Mi' },
  { value: 'focus', label: 'Focus' },
  { value: 'wide', label: 'Wide' },
];

export function CameraFocusTab() {
  const tune = useMiTuneConfig();
  const c = tune.camera;
  const settings = useWorldStore((s) => s.settings);
  const visionSnap = useFirstPersonVision();

  const focusVisible = visionSnap.focusLineEnabled;

  const handleToggleFocus = () => {
    const next = !focusVisible;
    miFirstPersonVision.setFocusLineEnabled(next);
    miTuneStore.updateParam('camera', 'focusReticleEnabled', next);
  };

  return (
    <div className="space-y-3.5">
      <CategoryHeader
        title="Camera & 3D Focus"
        subtitle="Lens FOV, spring physics, orbit feel & sketchbook 3D gaze reticle"
        resetTestId="reset-category-camera"
        onReset={() => {
          miTuneStore.resetCategory('camera');
          miFirstPersonVision.setFocusLineEnabled(false);
        }}
      />

      {/* Framing & Lens */}
      <SectionCard
        title="Framing & Lens"
        subtitle="Default camera behavior, field of view, and vertical framing"
      >
        <TuneSegmented
          label="Default Camera Mode"
          value={c.defaultMode}
          options={CAMERA_MODE_OPTIONS}
          testIdPrefix="camera-mode"
          onChange={(next) => miTuneStore.updateParam('camera', 'defaultMode', next)}
        />

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-base-fov"
            testId="slider-base-fov"
            label="Base FOV"
            value={c.baseFov}
            valueText={`${Math.round(c.baseFov)}°`}
            min={32}
            max={65}
            step={1}
            onChange={(v) => {
              miTuneStore.updateParam('camera', 'baseFov', v);
              worldStore.updateSettings({
                cameraFov: Math.max(32, Math.min(50, Math.round(v))),
              });
            }}
          />
          <TuneSlider
            id="tune-portrait-fov"
            label="Portrait FOV"
            value={c.portraitFov}
            valueText={`${Math.round(c.portraitFov)}°`}
            min={26}
            max={48}
            step={1}
            onChange={(v) => miTuneStore.updateParam('camera', 'portraitFov', v)}
          />
        </div>

        <TuneSlider
          id="tune-vertical-offset"
          label="Vertical Framing Offset"
          value={c.verticalOffset}
          valueText={`${c.verticalOffset >= 0 ? '+' : ''}${c.verticalOffset.toFixed(2)} m`}
          min={-0.1}
          max={0.4}
          step={0.02}
          onChange={(v) => miTuneStore.updateParam('camera', 'verticalOffset', v)}
        />

        <div className="pt-1 border-t border-[#242329]/10 space-y-2.5">
          <TuneToggle
            label="Auto-Camera Follow"
            subtitle="Gently frame Mi while she walks or sketches"
            checked={settings.autoCameraFollow}
            onLabel="On"
            offLabel="Manual"
            onToggle={() =>
              worldStore.updateSettings({
                autoCameraFollow: !settings.autoCameraFollow,
              })
            }
          />
          <TuneToggle
            label="Live AI State Card"
            subtitle="Compact top-right activity badge"
            checked={settings.showAiStateCard}
            testId="toggle-ai-state-card"
            onToggle={() =>
              worldStore.updateSettings({
                showAiStateCard: !settings.showAiStateCard,
              })
            }
          />
        </div>
      </SectionCard>

      {/* Orbit, Zoom & Spring Physics */}
      <SectionCard
        title="Orbit, Zoom & Spring Rig"
        subtitle="Response stiffness, touch orbit drag, and zoom boundaries"
      >
        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-spring-stiffness"
            label="Spring Stiffness"
            value={c.springStiffness}
            valueText={`${Math.round(c.springStiffness)}`}
            min={8}
            max={48}
            step={1}
            onChange={(v) => miTuneStore.updateParam('camera', 'springStiffness', v)}
          />
          <TuneSlider
            id="tune-spring-damping"
            label="Spring Damping"
            value={c.springDamping}
            valueText={c.springDamping.toFixed(2)}
            min={0.55}
            max={1.5}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('camera', 'springDamping', v)}
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-orbit-sens"
            label="Orbit Sensitivity"
            value={c.orbitSensitivity}
            valueText={`${c.orbitSensitivity.toFixed(2)}×`}
            min={0.3}
            max={2.2}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('camera', 'orbitSensitivity', v)}
          />
          <TuneSlider
            id="tune-pinch-zoom"
            label="Pinch Zoom Speed"
            value={c.pinchZoomSpeed}
            valueText={`${c.pinchZoomSpeed.toFixed(2)}×`}
            min={0.3}
            max={2.4}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('camera', 'pinchZoomSpeed', v)}
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-min-zoom"
            label="Min Zoom Dist"
            value={c.minZoomDist}
            valueText={`${c.minZoomDist.toFixed(1)} m`}
            min={1.2}
            max={5.0}
            step={0.1}
            onChange={(v) => miTuneStore.updateParam('camera', 'minZoomDist', v)}
          />
          <TuneSlider
            id="tune-max-zoom"
            label="Max Zoom Dist"
            value={c.maxZoomDist}
            valueText={`${c.maxZoomDist.toFixed(1)} m`}
            min={8.0}
            max={30.0}
            step={0.5}
            onChange={(v) => miTuneStore.updateParam('camera', 'maxZoomDist', v)}
          />
        </div>
      </SectionCard>

      {/* Free-Roam Navigation & Touch */}
      <SectionCard
        title="Free-Roam Navigation & Touch"
        subtitle="On-screen sketchbook joystick and two-finger swipe camera panning across the meadow"
      >
        <TuneToggle
          label="Show Camera Joystick"
          subtitle="Hide-able bottom-left thumbstick for camera-relative ground movement"
          checked={c.showCameraJoystick}
          testId="toggle-camera-joystick"
          onToggle={() =>
            miTuneStore.updateParam('camera', 'showCameraJoystick', !c.showCameraJoystick)
          }
        />

        <TuneSlider
          id="tune-joystick-speed"
          testId="slider-joystick-speed"
          label="Joystick Move Speed"
          value={c.joystickMoveSpeed}
          valueText={`${c.joystickMoveSpeed.toFixed(2)}×`}
          min={0.4}
          max={2.5}
          step={0.05}
          onChange={(v) => miTuneStore.updateParam('camera', 'joystickMoveSpeed', v)}
        />

        <div className="pt-1 border-t border-[#242329]/10 space-y-2.5">
          <TuneToggle
            label="Two-Finger Swipe Pan"
            subtitle="Drag with two fingers to glide across the ground with rotation locked"
            checked={c.twoFingerSwipePan}
            testId="toggle-two-finger-pan"
            onToggle={() =>
              miTuneStore.updateParam('camera', 'twoFingerSwipePan', !c.twoFingerSwipePan)
            }
          />

          <TuneSlider
            id="tune-two-finger-pan-sens"
            testId="slider-two-finger-pan-sens"
            label="Two-Finger Pan Sensitivity"
            value={c.twoFingerPanSensitivity}
            valueText={`${c.twoFingerPanSensitivity.toFixed(2)}×`}
            min={0.4}
            max={2.5}
            step={0.05}
            onChange={(v) =>
              miTuneStore.updateParam('camera', 'twoFingerPanSensitivity', v)
            }
          />

          <TuneToggle
            label="Invert Pan Direction"
            subtitle="Reverse two-finger drag direction across the ground plane"
            checked={c.invertPanDirection}
            testId="toggle-invert-pan"
            onToggle={() =>
              miTuneStore.updateParam('camera', 'invertPanDirection', !c.invertPanDirection)
            }
          />
        </div>
      </SectionCard>

      {/* 3D Focus & Reticle */}
      <SectionCard
        title="3D Focus Indicator & Sightline"
        subtitle="Sketchbook ground ink reticle and gaze arc aligned to Mi's focus target"
      >
        <TuneToggle
          label="3D Focus Indicator"
          subtitle="Ground ink reticle & gaze sightline arc in the clearing"
          checked={focusVisible}
          testId="toggle-3d-focus"
          onToggle={handleToggleFocus}
        />

        <TuneSlider
          id="tune-reticle-opacity"
          label="Reticle Ink Opacity"
          value={c.reticleOpacity}
          valueText={`${Math.round(c.reticleOpacity * 100)}%`}
          min={0.1}
          max={1.0}
          step={0.05}
          onChange={(v) => miTuneStore.updateParam('camera', 'reticleOpacity', v)}
        />

        <TuneToggle
          label="Sightline Dashed Arc"
          subtitle="Curved ink arc connecting Mi's head to the focus target"
          checked={c.sightlineArcEnabled}
          onToggle={() =>
            miTuneStore.updateParam('camera', 'sightlineArcEnabled', !c.sightlineArcEnabled)
          }
        />

        <TuneToggle
          label="Tap-to-Focus"
          subtitle="Tap objects or ground during normal play to draw Mi's gaze"
          checked={c.tapToFocusEnabled}
          onToggle={() =>
            miTuneStore.updateParam('camera', 'tapToFocusEnabled', !c.tapToFocusEnabled)
          }
        />

        <TuneSlider
          id="tune-focus-vignette"
          label="Focus Vignette Strength"
          value={c.focusVignettePct}
          valueText={`${Math.round(c.focusVignettePct)}%`}
          min={0}
          max={45}
          step={1}
          onChange={(v) => miTuneStore.updateParam('camera', 'focusVignettePct', v)}
        />
      </SectionCard>
    </div>
  );
}
