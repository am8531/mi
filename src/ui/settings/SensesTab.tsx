import { miTuneStore, useMiTuneConfig } from '../../config/miTuneConfig';
import {
  miNativeSenses,
  useNativeSensesSnapshot,
} from '../../brain/miNativeSenses';
import {
  CategoryHeader,
  SectionCard,
  TuneSlider,
  TuneToggle,
} from './ControlPrimitives';

export function SensesTab() {
  const tune = useMiTuneConfig();
  const s = tune.senses;
  const nativeSenses = useNativeSensesSnapshot();

  const liveEyesOn = nativeSenses.liveEyesEnabled;

  const handleToggleLiveEyes = () => {
    const next = !liveEyesOn;
    miNativeSenses.setLiveEyesEnabled(next);
    miTuneStore.updateParam('senses', 'liveEyesEnabled', next);
  };

  return (
    <div className="space-y-3.5">
      <CategoryHeader
        title="Senses — Mind's Eye & Ears"
        subtitle="First-person POV capture cadence, duty cycle, gaze hysteresis & priority"
        resetTestId="reset-category-senses"
        onReset={() => {
          miTuneStore.resetCategory('senses');
          miNativeSenses.setLiveEyesEnabled(true);
        }}
      />

      {/* Live Eyes & Attention Priority */}
      <SectionCard
        title="Live Eyes & Attention Priority"
        subtitle="Control continuous vision capture and conversational gaze priority"
      >
        <TuneToggle
          label="Live Eyes Vision Loop"
          subtitle="Continuous first-person POV perception via Slot 2"
          checked={liveEyesOn}
          testId="toggle-live-eyes"
          onToggle={handleToggleLiveEyes}
        />

        <TuneToggle
          label="Pause Live Eyes During Slot 1 Reply"
          subtitle="Avoid CPU/GPU contention while Mi's brain LLM is streaming a reply"
          checked={s.pauseLiveEyesDuringReply}
          onToggle={() =>
            miTuneStore.updateParam(
              'senses',
              'pauseLiveEyesDuringReply',
              !s.pauseLiveEyesDuringReply,
            )
          }
        />

        <TuneToggle
          label="Look at User While Chatting"
          subtitle="Prioritize eye contact toward your camera when exchanging messages"
          checked={s.lookAtUserWhileChatting}
          onToggle={() =>
            miTuneStore.updateParam(
              'senses',
              'lookAtUserWhileChatting',
              !s.lookAtUserWhileChatting,
            )
          }
        />

        <TuneSlider
          id="tune-gaze-hysteresis"
          testId="slider-gaze-hysteresis"
          label="Gaze-Lock Hysteresis"
          value={s.gazeLockHysteresisSec}
          valueText={`${s.gazeLockHysteresisSec.toFixed(1)}s`}
          min={0.5}
          max={6.0}
          step={0.1}
          hint="Minimum dwell time before shifting attention to a different object"
          onChange={(v) =>
            miTuneStore.updateParam('senses', 'gazeLockHysteresisSec', v)
          }
        />
      </SectionCard>

      {/* Capture Cadence & Thermal Duty Cycle */}
      <SectionCard
        title="Capture Cadence & Thermal Guard"
        subtitle="Adaptive polling intervals, duty-cycle floor, and static-frame skipping"
      >
        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-active-scan"
            label="Active Scan Interval"
            value={s.activeScanIntervalMs}
            valueText={`${s.activeScanIntervalMs} ms`}
            min={350}
            max={3000}
            step={50}
            onChange={(v) =>
              miTuneStore.updateParam('senses', 'activeScanIntervalMs', v)
            }
          />
          <TuneSlider
            id="tune-idle-scan"
            label="Idle Scan Interval"
            value={s.idleScanIntervalMs}
            valueText={`${s.idleScanIntervalMs} ms`}
            min={1000}
            max={6000}
            step={100}
            onChange={(v) =>
              miTuneStore.updateParam('senses', 'idleScanIntervalMs', v)
            }
          />
        </div>

        <TuneSlider
          id="tune-duty-cycle"
          label="Thermal Duty-Cycle Multiplier"
          value={s.dutyCycleMultiplier}
          valueText={`${s.dutyCycleMultiplier.toFixed(1)}× latency`}
          min={2.0}
          max={5.0}
          step={0.1}
          hint="Cooldown floor = last embed latency × multiplier"
          onChange={(v) =>
            miTuneStore.updateParam('senses', 'dutyCycleMultiplier', v)
          }
        />

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-static-skip"
            label="Static-Frame Skip"
            value={s.staticSkipSensitivityPct}
            valueText={`${s.staticSkipSensitivityPct.toFixed(1)}%`}
            min={0.0}
            max={5.0}
            step={0.1}
            onChange={(v) =>
              miTuneStore.updateParam('senses', 'staticSkipSensitivityPct', v)
            }
          />
          <TuneSlider
            id="tune-jpeg-quality"
            label="Capture JPEG Quality"
            value={s.captureJpegQuality}
            valueText={`${Math.round(s.captureJpegQuality * 100)}%`}
            min={0.45}
            max={0.92}
            step={0.02}
            onChange={(v) =>
              miTuneStore.updateParam('senses', 'captureJpegQuality', v)
            }
          />
        </div>
      </SectionCard>
    </div>
  );
}
