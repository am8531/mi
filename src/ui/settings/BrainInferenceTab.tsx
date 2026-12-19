import { useState } from 'react';
import { Pencil, RotateCcw, Star } from 'lucide-react';
import { miTuneStore, useMiTuneConfig } from '../../config/miTuneConfig';
import { miBrainRuntime, useBrainSnapshot } from '../../brain/miBrainRuntime';
import { EXPERT_META } from '../../brain/miNeuralBrain';
import {
  formatCortexParamBadge,
  miBuiltInCortex,
  useBuiltInCortexSnapshot,
} from '../../brain/miBuiltInCortex';
import {
  miDistillationStore,
  useDistillationSnapshot,
} from '../../brain/miDistillationStore';
import { useEmotionStateSnapshot } from '../../brain/miEmotionState';
import { miAutonomousLife } from '../../brain/miAutonomousLife';
import { miAutoSketcher } from '../../character/miAutoSketcher';
import type { MiInitiativeLevel } from '../../brain/miAgencyEngine';
import { worldStore, useWorldStore } from '../../store/worldStore';
import type { DialogueStyleOption, MischiefLevel } from '../../types';
import {
  CategoryHeader,
  SectionCard,
  TuneSegmented,
  TuneSlider,
  TuneToggle,
} from './ControlPrimitives';

export function BrainInferenceTab() {
  const tune = useMiTuneConfig();
  const b = tune.brain;
  const brainSnap = useBrainSnapshot();
  const builtInCortex = useBuiltInCortexSnapshot();
  const emotionSnap = useEmotionStateSnapshot();
  const settings = useWorldStore((s) => s.settings);
  const distillation = useDistillationSnapshot();
  const [weightsResetNote, setWeightsResetNote] = useState(false);

  const moe = brainSnap.moeConfig;
  const isManualGate = moe.gateMode === 'manual';

  return (
    <div className="space-y-3.5">
      <CategoryHeader
        title="Brain & Active Inference"
        subtitle="Surprise dynamics, 6 MoE traits, affective mood & speech parameters"
        resetTestId="reset-category-brain"
        onReset={() => miTuneStore.resetCategory('brain')}
      />

      {/* Autonomy & Free-Play */}
      <SectionCard
        title="Autonomy & Free-Play"
        subtitle="Solo meadow activities, mood-driven play & live autonomous sketching"
      >
        <TuneToggle
          label="Free-Will Solo Activities"
          subtitle="Mi wanders, kicks the ball, plays chimes, peers at stars & rests on her own"
          checked={b.freeWillActivitiesEnabled}
          testId="toggle-free-will-activities"
          onToggle={() =>
            miTuneStore.updateParam(
              'brain',
              'freeWillActivitiesEnabled',
              !b.freeWillActivitiesEnabled,
            )
          }
        />

        <TuneToggle
          label="LLM Autonomous Decisions"
          subtitle="Let Mi's loaded Slot 1 NPU/GPU LLM choose her idle actions, expressions & rare remarks"
          checked={b.llmAutonomousDecisions}
          testId="toggle-llm-autonomous-decisions"
          onToggle={() =>
            miTuneStore.updateParam(
              'brain',
              'llmAutonomousDecisions',
              !b.llmAutonomousDecisions,
            )
          }
        />

        <TuneSlider
          id="tune-solo-activity-pace"
          testId="slider-solo-activity-pace"
          label="Solo Activity Pace"
          value={b.soloActivityPace}
          valueText={`${b.soloActivityPace.toFixed(2)}× · ${
            b.soloActivityPace < 0.8 ? 'Relaxed' : b.soloActivityPace > 1.3 ? 'Lively' : 'Balanced'
          }`}
          min={0.4}
          max={2.0}
          step={0.05}
          onChange={(v) => miTuneStore.updateParam('brain', 'soloActivityPace', v)}
        />

        <div data-testid="mi-initiative-level-control">
          <TuneSegmented
            label="Mi Autonomous Initiative"
            subtitle="How often Mi initiates hugs, ball games, show-and-tell & sitting together"
            value={b.miInitiativeLevel}
            options={
              [
                { value: 'quiet', label: 'Quiet' },
                { value: 'balanced', label: 'Balanced' },
                { value: 'affectionate', label: 'Affectionate' },
              ] as ReadonlyArray<{ value: MiInitiativeLevel; label: string }>
            }
            onChange={(next) => miTuneStore.updateParam('brain', 'miInitiativeLevel', next)}
          />
        </div>

        <div className="pt-1 border-t border-[#242329]/10 space-y-2.5">
          <TuneToggle
            label="Autonomous Drawing"
            subtitle="Mi walks to the easel or floor paper and sketches her own doodles live"
            checked={b.autonomousDrawingEnabled}
            testId="toggle-autonomous-drawing"
            onToggle={() =>
              miTuneStore.updateParam(
                'brain',
                'autonomousDrawingEnabled',
                !b.autonomousDrawingEnabled,
              )
            }
          />

          <TuneSlider
            id="tune-auto-draw-freq"
            testId="slider-auto-draw-frequency"
            label="Auto-Draw Frequency"
            value={b.autoDrawFrequency}
            valueText={`${b.autoDrawFrequency.toFixed(2)}× · ${
              b.autoDrawFrequency < 0.7 ? 'Rare' : b.autoDrawFrequency > 1.35 ? 'Frequent' : 'Balanced'
            }`}
            min={0.2}
            max={2.0}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('brain', 'autoDrawFrequency', v)}
          />

          <TuneToggle
            label="Allow Mi to Clear Old Sketches"
            subtitle="When off, Mi finds open paper space instead of wiping drawings"
            checked={b.allowMiClearOldSketches}
            testId="toggle-allow-clear-old-sketches"
            onToggle={() =>
              miTuneStore.updateParam(
                'brain',
                'allowMiClearOldSketches',
                !b.allowMiClearOldSketches,
              )
            }
          />

          <button
            type="button"
            data-testid="trigger-mi-draw-now-btn"
            onClick={() => {
              miAutonomousLife.yieldToUser('manual_draw_trigger');
              miAutoSketcher.triggerMiDrawNow();
            }}
            className="w-full py-2 px-3 rounded-xl border border-[#27315A] bg-[#27315A] hover:bg-[#1f284b] text-[#FAF8F3] font-sketch-mono text-[11px] font-semibold flex items-center justify-center gap-1.5 transition-colors cursor-pointer"
          >
            <Pencil className="w-3.5 h-3.5" />
            <span>Trigger Mi to Draw Now</span>
          </button>
        </div>
      </SectionCard>

      {/* Active Inference & Autonomy */}
      <SectionCard
        title="Active Inference & Curiosity"
        subtitle="Prediction error surprise thresholds and spontaneous wandering cadence"
      >
        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-surprise-threshold"
            testId="slider-surprise-threshold"
            label="Surprise Threshold"
            value={b.surpriseThresholdPct}
            valueText={`${b.surpriseThresholdPct}%`}
            min={15}
            max={85}
            step={1}
            onChange={(v) => miTuneStore.updateParam('brain', 'surpriseThresholdPct', v)}
          />
          <TuneSlider
            id="tune-familiarity-rate"
            label="Familiarity Rate"
            value={b.familiarityRate}
            valueText={b.familiarityRate.toFixed(2)}
            min={0.1}
            max={0.7}
            step={0.02}
            onChange={(v) => miTuneStore.updateParam('brain', 'familiarityRate', v)}
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-error-decay"
            label="Error Decay Speed"
            value={b.errorDecaySpeed}
            valueText={`${b.errorDecaySpeed.toFixed(2)}×`}
            min={0.3}
            max={2.5}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('brain', 'errorDecaySpeed', v)}
          />
          <TuneSlider
            id="tune-curiosity-gain"
            label="Curiosity Drive Gain"
            value={b.curiosityGain}
            valueText={`${b.curiosityGain.toFixed(2)}×`}
            min={0.2}
            max={2.2}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('brain', 'curiosityGain', v)}
          />
        </div>

        <TuneSlider
          id="tune-wander-freq"
          label="Wandering Frequency"
          value={b.wanderFrequency}
          valueText={`${b.wanderFrequency.toFixed(2)}×`}
          min={0.2}
          max={2.5}
          step={0.05}
          onChange={(v) => miTuneStore.updateParam('brain', 'wanderFrequency', v)}
        />

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-idle-min"
            label="Min Idle Pause"
            value={b.idlePauseMinSec}
            valueText={`${Math.round(b.idlePauseMinSec)}s`}
            min={2}
            max={24}
            step={1}
            onChange={(v) => miTuneStore.updateParam('brain', 'idlePauseMinSec', v)}
          />
          <TuneSlider
            id="tune-idle-max"
            label="Max Idle Pause"
            value={b.idlePauseMaxSec}
            valueText={`${Math.round(b.idlePauseMaxSec)}s`}
            min={3}
            max={30}
            step={1}
            onChange={(v) => miTuneStore.updateParam('brain', 'idlePauseMaxSec', v)}
          />
        </div>
      </SectionCard>

      {/* Deeper Built-In Neural Cortex (Pure Float32Array, Zero Downloads Required) */}
      <SectionCard
        title="Built-In Neural Cortex"
        subtitle={`Always-on ${formatCortexParamBadge(builtInCortex.paramCount)} (${builtInCortex.ramKb} KB) · 128-D encoder, 64-D GRU & 256-slot Hopfield memory`}
      >
        <div
          data-testid="builtin-cortex-settings-card"
          className="grid grid-cols-4 gap-1.5 text-center"
        >
          <div className="rounded-lg bg-[#FAF8F3] border border-[#242329]/15 px-2 py-1.5">
            <div className="font-sketch-mono text-[9px] uppercase text-[#6c6a74]">Params</div>
            <div className="font-sketch-mono text-[11px] font-semibold text-[#27315A] tabular-nums">
              {Math.round(builtInCortex.paramCount / 1000)}K
            </div>
          </div>
          <div className="rounded-lg bg-[#FAF8F3] border border-[#242329]/15 px-2 py-1.5">
            <div className="font-sketch-mono text-[9px] uppercase text-[#6c6a74]">GRU Norm</div>
            <div className="font-sketch-mono text-[11px] font-semibold text-[#27315A] tabular-nums">
              {builtInCortex.gruNorm.toFixed(2)}
            </div>
          </div>
          <div className="rounded-lg bg-[#FAF8F3] border border-[#242329]/15 px-2 py-1.5">
            <div className="font-sketch-mono text-[9px] uppercase text-[#6c6a74]">Hopfield</div>
            <div className="font-sketch-mono text-[11px] font-semibold text-[#27315A] tabular-nums">
              {builtInCortex.hopfieldCount}/{builtInCortex.hopfieldCapacity}
            </div>
          </div>
          <div className="rounded-lg bg-[#FAF8F3] border border-[#242329]/15 px-2 py-1.5">
            <div className="font-sketch-mono text-[9px] uppercase text-[#6c6a74]">Updates</div>
            <div
              data-testid="builtin-cortex-updates-count"
              className="font-sketch-mono text-[11px] font-semibold text-[#27315A] tabular-nums"
            >
              {builtInCortex.plasticityUpdates}
            </div>
          </div>
        </div>

        <TuneToggle
          label="Online Learning (Plasticity)"
          subtitle="Bounded Hebbian adaptation from caresses, pokes, drawings & ★ Gold Turns"
          checked={b.builtInPlasticityEnabled}
          testId="toggle-builtin-plasticity"
          onToggle={() =>
            miTuneStore.updateParam('brain', 'builtInPlasticityEnabled', !b.builtInPlasticityEnabled)
          }
        />

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-builtin-lr"
            testId="slider-builtin-learning-rate"
            label="Learning Rate"
            value={b.builtInLearningRate}
            valueText={b.builtInLearningRate.toFixed(2)}
            min={0.0}
            max={1.0}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('brain', 'builtInLearningRate', v)}
          />
          <TuneSlider
            id="tune-builtin-gru-momentum"
            testId="slider-builtin-gru-momentum"
            label="GRU Memory Momentum"
            value={b.builtInGruMomentum}
            valueText={b.builtInGruMomentum.toFixed(2)}
            min={0.2}
            max={0.95}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('brain', 'builtInGruMomentum', v)}
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-builtin-hopfield-beta"
            testId="slider-builtin-hopfield-beta"
            label="Hopfield Sharpness (Beta)"
            value={b.builtInHopfieldBeta}
            valueText={b.builtInHopfieldBeta.toFixed(1)}
            min={2.0}
            max={16.0}
            step={0.5}
            onChange={(v) => miTuneStore.updateParam('brain', 'builtInHopfieldBeta', v)}
          />
          <TuneSlider
            id="tune-builtin-influence"
            testId="slider-builtin-cortex-influence"
            label="Built-In Cortex Influence"
            value={b.builtInCortexInfluence}
            valueText={`${Math.round(b.builtInCortexInfluence * 100)}%`}
            min={0.0}
            max={1.0}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('brain', 'builtInCortexInfluence', v)}
          />
        </div>

        <div className="flex items-center justify-between gap-2 pt-1 border-t border-[#242329]/10">
          <span className="font-sketch-mono text-[10px] text-[#6c6a74] truncate">
            {weightsResetNote
              ? 'Learned deltaW weights reset (diary & world untouched)'
              : `Last: ${builtInCortex.lastPlasticityReason}`}
          </span>
          <button
            type="button"
            data-testid="reset-builtin-weights-btn"
            onClick={() => {
              miBuiltInCortex.resetLearnedWeights();
              setWeightsResetNote(true);
              setTimeout(() => setWeightsResetNote(false), 2600);
            }}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border border-[#242329]/25 bg-[#FAF8F3] hover:bg-[#ebe7dc] font-sketch-mono text-[10.5px] font-semibold text-[#242329] whitespace-nowrap cursor-pointer shrink-0"
          >
            <RotateCcw className="w-3 h-3" />
            <span>Reset Learned Weights</span>
          </button>
        </div>
      </SectionCard>

      {/* 6 MoE Personality Traits & OU Noise */}
      <SectionCard
        title="Mixture-of-Experts (6 Traits) & OU Noise"
        subtitle="Live neural trait gating, Solo/Mute overrides & stochastic drift"
      >
        <div className="flex items-center justify-between gap-2">
          <span className="font-sketch-mono text-[11px] text-[#4a4854]">
            Expert Gate Mode
          </span>
          <div className="inline-flex rounded-lg border border-[#242329]/25 overflow-hidden">
            {(['auto', 'manual'] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                onClick={() => miBrainRuntime.updateMoEConfig({ gateMode: mode })}
                className={`px-2.5 py-1 text-[11px] font-sketch-mono cursor-pointer ${
                  moe.gateMode === mode
                    ? 'bg-[#27315A] text-[#FAF8F3]'
                    : 'bg-[#FAF8F3] text-[#242329] hover:bg-[#e5e2da]'
                }`}
              >
                {mode === 'auto' ? 'Auto Gate' : 'Manual'}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-2">
          {EXPERT_META.map((exp) => {
            const liveWeight = brainSnap.expertWeights[exp.index] ?? 0;
            const manualVal = moe.manualExpertWeights[exp.index] ?? liveWeight;
            const isSolo = moe.soloExpert === exp.index;
            const isMuted = moe.mutedExperts[exp.index] ?? false;
            return (
              <div key={exp.id} className="space-y-0.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-sketch-mono text-[10.5px] text-[#242329] flex items-center gap-1.5 truncate">
                    <span
                      className="w-2 h-2 rounded-full shrink-0"
                      style={{ backgroundColor: exp.color }}
                    />
                    <span className="truncate">{exp.shortName}</span>
                    <span className="text-[#6c6a74] tabular-nums">
                      {Math.round(liveWeight * 100)}%
                    </span>
                  </span>
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      onClick={() => miBrainRuntime.toggleExpertSolo(exp.index)}
                      className={`px-1.5 py-0.5 rounded text-[9.5px] font-sketch-mono border cursor-pointer ${
                        isSolo
                          ? 'bg-[#27315A] text-white border-[#27315A]'
                          : 'bg-[#FAF8F3] text-[#4a4854] border-[#242329]/20'
                      }`}
                    >
                      S
                    </button>
                    <button
                      type="button"
                      onClick={() => miBrainRuntime.toggleExpertMute(exp.index)}
                      className={`px-1.5 py-0.5 rounded text-[9.5px] font-sketch-mono border cursor-pointer ${
                        isMuted
                          ? 'bg-[#962f26] text-white border-[#962f26]'
                          : 'bg-[#FAF8F3] text-[#4a4854] border-[#242329]/20'
                      }`}
                    >
                      M
                    </button>
                  </div>
                </div>
                <input
                  type="range"
                  aria-label={`${exp.shortName} weight`}
                  min={0}
                  max={1}
                  step={0.02}
                  value={isManualGate ? manualVal : liveWeight}
                  onChange={(e) =>
                    miBrainRuntime.setManualExpertWeight(
                      exp.index,
                      Number(e.target.value),
                    )
                  }
                  className="w-full accent-[#27315A] cursor-pointer"
                />
              </div>
            );
          })}
        </div>

        <div className="grid grid-cols-3 gap-2 pt-1 border-t border-[#242329]/10">
          <TuneSlider
            id="tune-ou-amp"
            label="OU Noise"
            value={moe.ouAmplitude}
            valueText={moe.ouAmplitude.toFixed(2)}
            min={0}
            max={1}
            step={0.02}
            onChange={(v) => miBrainRuntime.updateMoEConfig({ ouAmplitude: v })}
          />
          <TuneSlider
            id="tune-ou-drift"
            label="OU Drift"
            value={moe.ouDriftSpeed}
            valueText={`${moe.ouDriftSpeed.toFixed(1)}×`}
            min={0.2}
            max={2.5}
            step={0.1}
            onChange={(v) => miBrainRuntime.updateMoEConfig({ ouDriftSpeed: v })}
          />
          <TuneSlider
            id="tune-gate-temp"
            label="Gate Temp"
            value={moe.gateTemperature}
            valueText={moe.gateTemperature.toFixed(2)}
            min={0.3}
            max={2.5}
            step={0.05}
            onChange={(v) => miBrainRuntime.updateMoEConfig({ gateTemperature: v })}
          />
        </div>
      </SectionCard>

      {/* Affective Mood & Live Nudgers */}
      <SectionCard
        title="Affective Dynamics & Live Mood Nudge"
        subtitle="Mood drift rate, baseline lock, and instant valence/arousal nudges"
      >
        <TuneSlider
          id="tune-mood-drift"
          label="Mood Drift Speed"
          value={b.moodDriftSpeed}
          valueText={`${b.moodDriftSpeed.toFixed(2)}×`}
          min={0.2}
          max={2.5}
          step={0.05}
          onChange={(v) => miTuneStore.updateParam('brain', 'moodDriftSpeed', v)}
        />

        <TuneToggle
          label="Mood Baseline Lock"
          subtitle="Hold current valence & arousal steady without natural drift"
          checked={b.moodBaselineLock}
          onToggle={() =>
            miTuneStore.updateParam('brain', 'moodBaselineLock', !b.moodBaselineLock)
          }
        />

        <div className="grid grid-cols-2 gap-2 pt-1">
          <div className="p-2 rounded-lg bg-[#FAF8F3] border border-[#242329]/15 space-y-1.5">
            <div className="flex justify-between font-sketch-mono text-[10.5px]">
              <span className="text-[#4a4854]">Valence</span>
              <span className="font-semibold text-[#27315A] tabular-nums">
                {brainSnap.affective4D.valence >= 0 ? '+' : ''}
                {brainSnap.affective4D.valence.toFixed(2)}
              </span>
            </div>
            <div className="flex gap-1">
              <button
                type="button"
                data-testid="nudge-valence-down"
                onClick={() => miBrainRuntime.nudgeAffective(-0.2, 0)}
                className="flex-1 py-1 rounded bg-white border border-[#242329]/20 font-sketch-mono text-[10.5px] hover:bg-[#e5e2da] cursor-pointer"
              >
                -0.2
              </button>
              <button
                type="button"
                data-testid="nudge-valence-up"
                onClick={() => miBrainRuntime.nudgeAffective(0.2, 0)}
                className="flex-1 py-1 rounded bg-white border border-[#242329]/20 font-sketch-mono text-[10.5px] hover:bg-[#e5e2da] cursor-pointer"
              >
                +0.2
              </button>
            </div>
          </div>

          <div className="p-2 rounded-lg bg-[#FAF8F3] border border-[#242329]/15 space-y-1.5">
            <div className="flex justify-between font-sketch-mono text-[10.5px]">
              <span className="text-[#4a4854]">Arousal</span>
              <span className="font-semibold text-[#27315A] tabular-nums">
                {brainSnap.affective4D.arousal >= 0 ? '+' : ''}
                {brainSnap.affective4D.arousal.toFixed(2)}
              </span>
            </div>
            <div className="flex gap-1">
              <button
                type="button"
                data-testid="nudge-arousal-down"
                onClick={() => miBrainRuntime.nudgeAffective(0, -0.2)}
                className="flex-1 py-1 rounded bg-white border border-[#242329]/20 font-sketch-mono text-[10.5px] hover:bg-[#e5e2da] cursor-pointer"
              >
                -0.2
              </button>
              <button
                type="button"
                data-testid="nudge-arousal-up"
                onClick={() => miBrainRuntime.nudgeAffective(0, 0.2)}
                className="flex-1 py-1 rounded bg-white border border-[#242329]/20 font-sketch-mono text-[10.5px] hover:bg-[#e5e2da] cursor-pointer"
              >
                +0.2
              </button>
            </div>
          </div>
        </div>
      </SectionCard>

      {/* Emotional Continuity, Escalation & Anti-Jitter Smoothing */}
      <SectionCard
        title="Emotional Continuity & Smoothing"
        subtitle="Two-tier lingering mood/grudge memory, spring cross-fade & dwell hysteresis"
      >
        <div
          data-testid="emotion-continuity-readout"
          className="grid grid-cols-2 sm:grid-cols-4 gap-1.5 text-center"
        >
          <div className="rounded-lg bg-[#FAF8F3] border border-[#242329]/15 px-2 py-1.5">
            <div className="font-sketch-mono text-[9px] uppercase text-[#6c6a74]">Active Face</div>
            <div
              data-testid="emotion-readout-active-face"
              className="font-sketch-mono text-[10.5px] font-semibold text-[#27315A] truncate"
              title={emotionSnap.activeFace}
            >
              {emotionSnap.activeFace.replace(/_/g, ' ')}
            </div>
          </div>
          <div className="rounded-lg bg-[#FAF8F3] border border-[#242329]/15 px-2 py-1.5">
            <div className="font-sketch-mono text-[9px] uppercase text-[#6c6a74]">Lingering Mood</div>
            <div
              data-testid="emotion-readout-lingering-mood"
              className="font-sketch-mono text-[10.5px] font-semibold text-[#27315A] truncate"
              title={`${emotionSnap.lingeringMood} (${Math.round(emotionSnap.lingeringIntensity * 100)}%)`}
            >
              {emotionSnap.lingeringIntensity >= 0.12
                ? `${emotionSnap.lingeringMood.replace(/_/g, ' ')}`
                : 'calm'}
            </div>
          </div>
          <div className="rounded-lg bg-[#FAF8F3] border border-[#242329]/15 px-2 py-1.5">
            <div className="font-sketch-mono text-[9px] uppercase text-[#6c6a74]">Grudge</div>
            <div
              data-testid="emotion-readout-grudge"
              className={`font-sketch-mono text-[11px] font-semibold tabular-nums ${
                emotionSnap.grudgeScore >= 0.35 ? 'text-[#8c3c3c]' : 'text-[#27315A]'
              }`}
            >
              {Math.round(emotionSnap.grudgeScore * 100)}%
            </div>
          </div>
          <div className="rounded-lg bg-[#FAF8F3] border border-[#242329]/15 px-2 py-1.5">
            <div className="font-sketch-mono text-[9px] uppercase text-[#6c6a74]">Recent Pokes</div>
            <div
              data-testid="emotion-readout-pokes"
              className="font-sketch-mono text-[11px] font-semibold text-[#27315A] tabular-nums"
            >
              {emotionSnap.recentPokeCount}
            </div>
          </div>
        </div>

        <TuneSlider
          id="tune-emotional-persistence"
          testId="slider-emotional-persistence"
          label="Emotional Persistence (Mood/Grudge Hold)"
          value={b.emotionalPersistenceSec}
          valueText={
            b.emotionalPersistenceSec <= 25
              ? `${b.emotionalPersistenceSec}s · Short`
              : b.emotionalPersistenceSec >= 120
                ? `${b.emotionalPersistenceSec}s · Stubborn`
                : `${b.emotionalPersistenceSec}s · Natural`
          }
          min={15}
          max={180}
          step={5}
          onChange={(v) => miTuneStore.updateParam('brain', 'emotionalPersistenceSec', v)}
        />

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-emotion-smoothing"
            testId="slider-emotion-smoothing"
            label="Transition Smoothing"
            value={b.emotionTransitionSmoothing}
            valueText={
              b.emotionTransitionSmoothing <= 0.25
                ? 'Snappy'
                : b.emotionTransitionSmoothing >= 0.75
                  ? 'Silky'
                  : 'Balanced'
            }
            min={0.0}
            max={1.0}
            step={0.05}
            onChange={(v) => miTuneStore.updateParam('brain', 'emotionTransitionSmoothing', v)}
          />
          <TuneSlider
            id="tune-min-dwell-hysteresis"
            testId="slider-min-dwell-hysteresis"
            label="Min Dwell Hysteresis"
            value={b.minDwellHysteresisSec}
            valueText={`${b.minDwellHysteresisSec.toFixed(1)}s`}
            min={1.0}
            max={5.0}
            step={0.1}
            onChange={(v) => miTuneStore.updateParam('brain', 'minDwellHysteresisSec', v)}
          />
        </div>
      </SectionCard>

      {/* Whispers, LLM Sampling & Personality */}
      <SectionCard
        title="Whispers, LLM Sampling & Persona"
        subtitle="Spontaneous remarks, temperature, mischief & gold turn recording"
      >
        <TuneToggle
          label="Unprompted Whispers"
          subtitle="Allow Mi to speak spontaneous thoughts while exploring"
          checked={b.unpromptedWhispersEnabled}
          onToggle={() =>
            miTuneStore.updateParam(
              'brain',
              'unpromptedWhispersEnabled',
              !b.unpromptedWhispersEnabled,
            )
          }
        />

        <div className="grid grid-cols-2 gap-3">
          <TuneSlider
            id="tune-whisper-cd"
            label="Whisper Cooldown"
            value={b.whisperCooldownSec}
            valueText={`${b.whisperCooldownSec}s`}
            min={15}
            max={240}
            step={5}
            onChange={(v) => miTuneStore.updateParam('brain', 'whisperCooldownSec', v)}
          />
          <TuneSlider
            id="tune-max-words"
            label="Reply Word Bias"
            value={b.responseMaxWordsBias}
            valueText={`~${b.responseMaxWordsBias}w`}
            min={6}
            max={60}
            step={2}
            onChange={(v) => miTuneStore.updateParam('brain', 'responseMaxWordsBias', v)}
          />
        </div>

        <div className="grid grid-cols-3 gap-2">
          <TuneSlider
            id="tune-llm-temp"
            label="Temp"
            value={b.llmTemperature}
            valueText={b.llmTemperature.toFixed(2)}
            min={0.1}
            max={1.4}
            step={0.02}
            onChange={(v) => miTuneStore.updateParam('brain', 'llmTemperature', v)}
          />
          <TuneSlider
            id="tune-llm-topp"
            label="Top-P"
            value={b.llmTopP}
            valueText={b.llmTopP.toFixed(2)}
            min={0.4}
            max={1.0}
            step={0.02}
            onChange={(v) => miTuneStore.updateParam('brain', 'llmTopP', v)}
          />
          <TuneSlider
            id="tune-llm-tokens"
            label="Max Tok"
            value={b.llmMaxTokens}
            valueText={`${b.llmMaxTokens}`}
            min={48}
            max={512}
            step={8}
            onChange={(v) => miTuneStore.updateParam('brain', 'llmMaxTokens', v)}
          />
        </div>

        <TuneSegmented
          label="Rule-Bending Mischief"
          subtitle="How often Mi bends unspoken rules in drawn games"
          value={settings.mischiefLevel}
          options={
            [
              { value: 'polite', label: 'Polite' },
              { value: 'playful', label: 'Playful' },
              { value: 'chaotic', label: 'Chaotic' },
            ] as ReadonlyArray<{ value: MischiefLevel; label: string }>
          }
          onChange={(next) => worldStore.updateSettings({ mischiefLevel: next })}
        />

        <TuneSegmented
          label="Dialogue Rhythm"
          subtitle="Control Mi's speech bubble length"
          value={settings.dialogueStyle}
          options={
            [
              { value: 'terse', label: 'Terse' },
              { value: 'normal', label: 'Normal' },
              { value: 'expressive', label: 'Expressive' },
            ] as ReadonlyArray<{ value: DialogueStyleOption; label: string }>
          }
          onChange={(next) => worldStore.updateSettings({ dialogueStyle: next })}
        />

        <div>
          <label
            htmlFor="custom-persona-note"
            className="block text-xs font-medium text-[#242329] mb-1"
          >
            Custom Persona Note
          </label>
          <textarea
            id="custom-persona-note"
            rows={2}
            maxLength={240}
            value={settings.customPersonaNote}
            onChange={(e) =>
              worldStore.updateSettings({ customPersonaNote: e.target.value })
            }
            placeholder="e.g. loves apricot tea, teases gently about wobbly circles..."
            className="w-full px-3 py-2 text-xs font-sketch-mono rounded-lg bg-[#FAF8F3] border border-[#242329]/25 focus:outline-none focus:border-[#27315A] resize-none"
          />
        </div>

        {/* Record Gold Turns */}
        <div
          data-testid="distillation-mode-card"
          className="pt-2 border-t border-[#242329]/10 space-y-2"
        >
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="text-xs font-medium text-[#242329] flex items-center gap-1.5">
                <Star className="w-3.5 h-3.5 text-[#B8863B] fill-[#B8863B]" />
                <span>Record Gold Turns (★)</span>
              </div>
              <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
                Save prompt + JSON turns · export JSONL in Engines → Files
              </div>
            </div>
            <span
              data-testid="mind-distillation-count"
              className="px-2 py-0.5 rounded-full bg-[#FAF8F3] border border-[#27315A]/18 font-sketch-mono text-[10px] font-semibold text-[#27315A] tabular-nums shrink-0"
            >
              {distillation.savedCount} saved
            </span>
          </div>
          <div
            role="group"
            aria-label="Record Gold Turns capture mode"
            className="grid grid-cols-2 gap-1.5"
          >
            <button
              type="button"
              data-testid="distillation-mode-starred"
              aria-pressed={distillation.mode === 'starred_only'}
              onClick={() => miDistillationStore.setMode('starred_only')}
              className={`px-2 py-1.5 rounded-lg border font-sketch-mono text-[10px] font-medium cursor-pointer transition-colors ${
                distillation.mode === 'starred_only'
                  ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                  : 'bg-[#FAF8F3] text-[#242329] border-[#242329]/20 hover:bg-[#ebe7dc]'
              }`}
            >
              Starred Only (Default)
            </button>
            <button
              type="button"
              data-testid="distillation-mode-auto"
              aria-pressed={distillation.mode === 'auto_cloud'}
              onClick={() => miDistillationStore.setMode('auto_cloud')}
              className={`px-2 py-1.5 rounded-lg border font-sketch-mono text-[10px] font-medium cursor-pointer transition-colors ${
                distillation.mode === 'auto_cloud'
                  ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                  : 'bg-[#FAF8F3] text-[#242329] border-[#242329]/20 hover:bg-[#ebe7dc]'
              }`}
            >
              Auto-Save Cloud Turns
            </button>
          </div>
        </div>

        <div className="pt-2 border-t border-[#242329]/10 space-y-2.5">
          <TuneToggle
            label="Cursor Eye & Head Tracking"
            subtitle="Mi watches your pointer gently when idle"
            checked={settings.cursorTracking}
            onToggle={() =>
              worldStore.updateSettings({ cursorTracking: !settings.cursorTracking })
            }
          />
          <TuneToggle
            label="Thought/Mood Bubbles"
            subtitle="Floating comic glyphs (?, !, hearts, thinking clouds)"
            checked={settings.showEmoteGlyphs}
            testId="toggle-emote-glyphs"
            onToggle={() =>
              worldStore.updateSettings({
                showEmoteGlyphs: !settings.showEmoteGlyphs,
              })
            }
          />
          <TuneToggle
            label="Instant Offline Command Reflex"
            subtitle="Handle lamp, toy, sky & hat commands offline without cloud calls"
            checked={settings.localFastActions}
            testId="toggle-local-fast-actions"
            onToggle={() =>
              worldStore.updateSettings({
                localFastActions: !settings.localFastActions,
              })
            }
          />
        </div>
      </SectionCard>
    </div>
  );
}
