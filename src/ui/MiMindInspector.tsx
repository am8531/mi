import { useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react';
import {
  Brain,
  Download,
  Lock,
  RotateCcw,
  Scissors,
  Sparkles,
  Undo2,
  Unlock,
  Upload,
} from 'lucide-react';
import { miBrainRuntime, useBrainSnapshot } from '../brain/miBrainRuntime';
import { useLiveSyncedMood } from '../brain/miEmotionState';
import {
  miCortexRuntime,
  UNIFIED_LAYER_GROUPS,
  UNIFIED_LAYER_MAP,
  UNIFIED_NEURAL_LAYERS,
  useCortexSnapshot,
} from '../brain/miCortexRuntime';
import {
  EMOTION_METADATA,
  type InternalDrives,
  type MiAttitudeStance,
} from '../brain/miEmotions';
import {
  EXPERT_META,
  NAMED_SYNAPSE_SOURCES,
  NAMED_SYNAPSE_TARGETS,
} from '../brain/miNeuralBrain';
import { useWorldStore, worldStore } from '../store/worldStore';
import { formatBackendLabel } from '../brain/onnxSenses';
import { NeuralWeightHeatmap } from './NeuralWeightHeatmap';
import {
  EXPRESSION_FAMILY_META,
  MI_EXPRESSION_PRESET_LIST,
  type MiExpressionFamily,
  type MiExpressionPresetId,
} from '../character/miExpressionRig';

type MindSubTab = 'overview' | 'synapses' | 'weights';

const ATTITUDE_LABELS: Record<MiAttitudeStance, { label: string; color: string }> = {
  avoidant: { label: 'shy / avoidant', color: '#b34b68' },
  seeking_closeness: { label: 'seeking closeness', color: '#4e3c5c' },
  sulky: { label: 'pouty / sulky', color: '#8f3636' },
  playful: { label: 'playful / cheeky', color: '#6b3e73' },
  warm_attached: { label: 'warm & attached', color: '#3e644a' },
  quiet_observant: { label: 'quiet & observant', color: '#313466' },
};

const TESTABLE_DRIVES: Array<{
  key: keyof InternalDrives;
  label: string;
  color: string;
}> = [
  { key: 'shyness', label: 'Shyness', color: '#b34b68' },
  { key: 'loneliness', label: 'Loneliness', color: '#4e3c5c' },
  { key: 'trust', label: 'Trust', color: '#3e644a' },
  { key: 'playfulness', label: 'Playfulness', color: '#2e7d55' },
  { key: 'energy', label: 'Energy', color: '#7a5a2c' },
  { key: 'patience', label: 'Patience', color: '#313466' },
];

const EXPRESSION_FAMILIES: readonly MiExpressionFamily[] = [
  'calm',
  'curious',
  'warm_shy',
  'playful',
  'grumpy_melancholy',
];

const QUICK_SYNAPSE_PRESETS: Array<{
  label: string;
  sourceIdx: number;
  targetKey: string;
}> = [
  { label: 'Shy → Head Tilt', sourceIdx: 66, targetKey: 'rig:headTiltRollZ' },
  { label: 'Zoom → Blush', sourceIdx: 30, targetKey: 'expr:blushIntensity' },
  { label: 'OU 1 → Quirky', sourceIdx: 78, targetKey: 'expert:5' },
  { label: 'Lonely → Droop', sourceIdx: 64, targetKey: 'expr:eyelidDroop' },
];

const SOURCE_CATEGORIES = [
  'Drives',
  'Affect 4D',
  'Touch & Camera',
  'Environment',
  'OU Noise',
] as const;

const TARGET_CATEGORIES = [
  'Experts (Gate)',
  'Rig Channels',
  'Expressions',
  'Discrete Actions',
] as const;

const LAYER_GROUPS = UNIFIED_LAYER_GROUPS;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Live "Mi's Mind & Adjustable Neural Weights Lab" inside Settings -> Mind:
 * - Overview: Live 18-emotion + 4D affect banner, 6-expert MoE gate bars, Auto/Manual blend,
 *   Solo/Mute toggles, OU noise & rig scale sliders, interactive Drive/Emotion testers,
 *   top-3 impulses, learned habits, and Export/Import/Reset Mind.
 * - Synapses: Human-readable Named Synapse Weight Editor (Source -> Target, -5.0..+5.0).
 * - Weights Lab: Raw layer selector, interactive 2D color-coded heatmap canvas, cell inspector,
 *   Gaussian noise injection, scaling, pruning, per-layer Freeze lock, and 5-step Undo.
 */
export function MiMindInspector() {
  const snap = useBrainSnapshot();
  const cortex = useCortexSnapshot();
  const neuralAutonomyEnabled = useWorldStore(
    (s) => s.settings.neuralAutonomyEnabled,
  );

  const [subTab, setSubTab] = useState<MindSubTab>('overview');
  const [mindFeedback, setMindFeedback] = useState<string | null>(null);
  const [confirmResetMind, setConfirmResetMind] = useState(false);
  const [exprFamilyFilter, setExprFamilyFilter] = useState<'all' | MiExpressionFamily>('all');
  const [selectedPrimaryExpr, setSelectedPrimaryExpr] = useState<MiExpressionPresetId>('quizzical_onebrow');
  const [blendWithExpr, setBlendWithExpr] = useState<string>('');
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Named Synapse Editor state
  const [synSourceIdx, setSynSourceIdx] = useState<number>(66); // Shyness
  const [synTargetKey, setSynTargetKey] = useState<string>('rig:headTiltRollZ');
  const [synDraftStr, setSynDraftStr] = useState<string>('0.000');

  // Raw Weight Matrix Editor state (defaults to a richly trained MoE expert tensor!)
  const [layerId, setLayerId] = useState<string>('expert_0_w2');
  const [selRow, setSelRow] = useState<number>(0);
  const [selCol, setSelCol] = useState<number>(0);
  const [cellDraftStr, setCellDraftStr] = useState<string>('0.0000');
  const [noiseSigma, setNoiseSigma] = useState<number>(0.12);

  // Read exact current Named Synapse weight
  const synWeight = useMemo(() => {
    void snap.weightRevision;
    return miBrainRuntime.getNamedSynapseWeight(synSourceIdx, synTargetKey);
  }, [synSourceIdx, synTargetKey, snap.weightRevision]);

  useEffect(() => {
    setSynDraftStr(synWeight.toFixed(3));
  }, [synWeight]);

  const combinedWeightRevision = snap.weightRevision + cortex.cortexRevision * 1000;

  // Read selected layer descriptor, stats & cell weight across ALL 5 neural brains
  const layerDesc = UNIFIED_LAYER_MAP[layerId] ?? UNIFIED_NEURAL_LAYERS[0];
  const clampedRow = clamp(selRow, 0, Math.max(0, layerDesc.rows - 1));
  const clampedCol = clamp(selCol, 0, Math.max(0, layerDesc.cols - 1));

  const layerStats = useMemo(() => {
    void combinedWeightRevision;
    void snap.frozenLayers;
    void cortex.frozenCortexLayers;
    return miCortexRuntime.getLayerStats(layerDesc.id);
  }, [layerDesc.id, combinedWeightRevision, snap.frozenLayers, cortex.frozenCortexLayers]);

  const cellWeight = useMemo(() => {
    void combinedWeightRevision;
    return miCortexRuntime.getLayerWeight(layerDesc.id, clampedRow, clampedCol);
  }, [layerDesc.id, clampedRow, clampedCol, combinedWeightRevision]);

  useEffect(() => {
    setCellDraftStr(cellWeight.toFixed(4));
  }, [cellWeight]);

  // Live readout for selected Named Synapse Target
  const targetLiveReadout = useMemo(() => {
    if (synTargetKey.startsWith('expert:')) {
      const idx = Number(synTargetKey.slice(7));
      const pct = Math.round((snap.expertWeights[idx] ?? 0) * 100);
      return `${pct}% gate`;
    }
    if (synTargetKey.startsWith('rig:')) {
      const key = synTargetKey.slice(4) as keyof typeof snap.rig;
      return `${(snap.rig[key] ?? 0).toFixed(3)} rad/u`;
    }
    if (synTargetKey.startsWith('expr:')) {
      const key = synTargetKey.slice(5) as keyof typeof snap.expr;
      return `${(snap.expr[key] ?? 0).toFixed(3)}`;
    }
    if (synTargetKey.startsWith('action:')) {
      const id = synTargetKey.slice(7);
      const found = snap.topActions.find((a) => a.id === id);
      return found ? `${Math.round(found.prob * 100)}% (top 3)` : 'policy logit';
    }
    return '';
  }, [synTargetKey, snap.expertWeights, snap.rig, snap.expr, snap.topActions]);

  const domMeta = EMOTION_METADATA[snap.dominantEmotion];
  const secMeta = EMOTION_METADATA[snap.secondaryEmotion];
  const liveSynced = useLiveSyncedMood();
  const attMeta = ATTITUDE_LABELS[snap.attitudeStance];
  const isLayerFrozen = miCortexRuntime.isLayerFrozen(layerDesc.id);
  const activeUndoDepth = miCortexRuntime.getUndoDepthForLayer(layerDesc.id);

  const handleExportMind = () => {
    const data = miCortexRuntime.exportFullMind();
    const blob = new Blob([JSON.stringify(data, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `mi-neural-mind-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    setMindFeedback('Exported all 5 neural brains, learned slang & taught doodles.');
  };

  const handleImportMind = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const parsed = JSON.parse(String(reader.result || ''));
        const ok = await miCortexRuntime.importFullMind(parsed);
        setMindFeedback(
          ok
            ? 'Imported Mi’s hybrid 5-brain mind cleanly.'
            : 'Invalid Mi mind file (schema or weights mismatch).',
        );
      } catch {
        setMindFeedback('Could not read mind JSON file.');
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleResetMind = async () => {
    await miCortexRuntime.resetAllBrainsToNewborn();
    setConfirmResetMind(false);
    setMindFeedback('Reset all 5 brains back to fresh newborn instincts.');
  };

  const handleSelectLayer = (nextId: string) => {
    setLayerId(nextId);
    const nextDesc = UNIFIED_LAYER_MAP[nextId];
    if (nextDesc) {
      setSelRow(0);
      setSelCol(Math.min(selCol, Math.max(0, nextDesc.cols - 1)));
    }
  };

  const affectMeters = [
    {
      label: 'Valence',
      raw: snap.affective4D.valence,
      pct: Math.round(((snap.affective4D.valence + 1) * 0.5) * 100),
      color: snap.affective4D.valence >= 0 ? '#3e644a' : '#8f3636',
    },
    {
      label: 'Arousal',
      raw: snap.affective4D.arousal,
      pct: Math.round(snap.affective4D.arousal * 100),
      color: '#7a5a2c',
    },
    {
      label: 'Social',
      raw: snap.affective4D.socialOpenness,
      pct: Math.round(((snap.affective4D.socialOpenness + 1) * 0.5) * 100),
      color: snap.affective4D.socialOpenness >= 0 ? '#313466' : '#b34b68',
    },
    {
      label: 'Mischief',
      raw: snap.affective4D.mischief,
      pct: Math.round(snap.affective4D.mischief * 100),
      color: '#6b3e73',
    },
  ];

  return (
    <section
      data-testid="mi-mind-inspector"
      className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3"
    >
      {/* Header + Autonomy Switch */}
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-start gap-2 min-w-0">
          <div className="w-7 h-7 rounded-lg bg-[#313466] text-[#f8f7f3] flex items-center justify-center shrink-0 mt-0.5">
            <Brain className="w-4 h-4" />
          </div>
          <div className="min-w-0">
            <div className="text-sm font-medium text-[#242329] leading-tight">
              Mi’s Mind · Flagship 4-Tier Cortex
            </div>
            <div className="font-sketch-mono text-[10px] text-[#6c6a74] tabular-nums mt-0.5">
              {snap.bootstrapping
                ? 'waking up 4-tier flagship neural instincts...'
                : `${cortex.totalHybridParams.toLocaleString()} params · ${snap.lastForwardMs.toFixed(2)}ms · ${snap.totalLearningUpdates} updates`}
            </div>
          </div>
        </div>
        <button
          type="button"
          role="switch"
          data-testid="toggle-neural-autonomy"
          aria-checked={neuralAutonomyEnabled}
          onClick={() =>
            worldStore.updateSettings({
              neuralAutonomyEnabled: !neuralAutonomyEnabled,
            })
          }
          className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#242329] shrink-0 cursor-pointer ${
            neuralAutonomyEnabled
              ? 'bg-[#313466] text-[#f8f7f3]'
              : 'bg-[#e5e2da] text-[#242329]'
          }`}
        >
          {neuralAutonomyEnabled ? 'Active' : 'Paused'}
        </button>
      </div>

      {/* Live Hardware Status Badge: Active Backend (WebGPU GPU vs WASM CPU) + RAM + Trainable Params */}
      <div
        data-testid="mind-hardware-badge"
        className="flex flex-wrap items-center justify-between gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#f4f2ec] border border-[#242329]/18 font-sketch-mono text-[10px]"
      >
        <div className="flex items-center gap-1.5 min-w-0">
          <span
            className={`w-2 h-2 rounded-full shrink-0 ${
              cortex.onnx.activeBackend === 'webgpu' ||
              cortex.onnx.activeBackend === 'webnn-npu' ||
              cortex.onnx.activeBackend === 'webnn-gpu'
                ? 'bg-[#265c3e]'
                : 'bg-[#313466]'
            }`}
          />
          <span
            data-testid="mind-hardware-backend"
            className="font-semibold text-[#242329] truncate"
            title={cortex.onnx.gpuAdapterName || undefined}
          >
            Backend: {formatBackendLabel(cortex.onnx.activeBackend)}
          </span>
          {cortex.onnx.gpuAdapterName && cortex.onnx.activeBackend === 'webgpu' && (
            <span className="text-[#6c6a74] truncate hidden sm:inline">
              · {cortex.onnx.gpuAdapterName}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2 text-[#43414c] tabular-nums shrink-0">
          <span data-testid="mind-hardware-ram">
            ~{cortex.onnx.estimatedLoadedRamMb} MB RAM
          </span>
          <span className="text-[#242329]/30">·</span>
          <span data-testid="mind-hardware-params" className="text-[#313466] font-semibold">
            ~{(cortex.totalHybridParams / 1_000_000).toFixed(2)}M params
          </span>
        </div>
      </div>

      {/* Live 18-Emotion & 4D Affective Core Banner */}
      <div
        data-testid="mi-emotion-banner"
        className="p-2.5 rounded-lg bg-[#f8f7f3] border border-[#242329]/16 space-y-2"
      >
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex items-center gap-1.5 min-w-0">
            <span
              className="w-2.5 h-2.5 rounded-full shrink-0 border border-[#242329]/25"
              style={{ backgroundColor: liveSynced.color || domMeta.color }}
            />
            <span
              data-testid="mi-dominant-emotion"
              className="text-xs font-semibold text-[#242329] truncate capitalize"
            >
              {liveSynced.compoundLabel}
            </span>
            <span className="font-sketch-mono text-[10px] text-[#6c6a74] truncate">
              ({domMeta.shortLabel} + {secMeta.shortLabel} · {Math.round(liveSynced.intensity * 100)}%)
            </span>
          </div>
          <span
            data-testid="mi-attitude-stance"
            className="font-sketch-mono text-[10px] px-2 py-0.5 rounded-md border border-[#242329]/20 bg-white font-medium shrink-0"
            style={{ color: attMeta.color }}
          >
            {attMeta.label}
          </span>
        </div>

        {/* 4D Affective Core Compact Bars */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {affectMeters.map((m) => (
            <div key={m.label} className="space-y-0.5">
              <div className="flex items-center justify-between font-sketch-mono text-[9px] text-[#6c6a74]">
                <span>{m.label}</span>
                <span className="tabular-nums text-[#242329]">
                  {m.raw >= 0 ? m.raw.toFixed(2) : m.raw.toFixed(1)}
                </span>
              </div>
              <div className="h-1 w-full rounded-full bg-[#e4e1d8] overflow-hidden">
                <div
                  className="h-full rounded-full transition-all duration-200"
                  style={{ width: `${clamp(m.pct, 4, 100)}%`, backgroundColor: m.color }}
                />
              </div>
            </div>
          ))}
        </div>

        {/* Live rigEmotion + Categorized 39-Expression Showcase Grid & Secondary Blend Picker */}
        <div className="pt-1.5 border-t border-[#242329]/10 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <span
              data-testid="mi-live-rig-emotion"
              className="font-sketch-mono text-[10px] text-[#313466] bg-white px-2 py-0.5 rounded border border-[#242329]/18"
            >
              rigEmotion: <strong>{snap.liveRigEmotion}</strong>
              {snap.manualSecondaryEmotion ? ` + ${snap.manualSecondaryEmotion}` : ''}
              {snap.manualEmotionOverride ? ` (manual · ${snap.manualEmotionRemainingSec}s)` : ' (auto)'}
            </span>
            {snap.manualEmotionOverride && (
              <button
                type="button"
                data-testid="return-auto-emotion-btn"
                onClick={() => miBrainRuntime.clearManualEmotionOverride()}
                className="font-sketch-mono text-[10px] px-2 py-0.5 rounded bg-[#313466] text-[#f8f7f3] border border-[#242329] cursor-pointer hover:opacity-90"
              >
                Return to Auto
              </button>
            )}
          </div>

          {/* Blend With secondary picker + Hold 5s trigger */}
          <div className="flex flex-wrap items-center gap-1.5 bg-white/80 p-1.5 rounded-lg border border-[#242329]/15">
            <label
              htmlFor="dev-lab-blend-select"
              className="font-sketch-mono text-[10px] text-[#6c6a74] shrink-0"
            >
              Blend With:
            </label>
            <select
              id="dev-lab-blend-select"
              data-testid="dev-lab-blend-select"
              value={blendWithExpr}
              onChange={(e) => setBlendWithExpr(e.target.value)}
              className="flex-1 min-w-[130px] text-[10px] font-sketch-mono bg-[#FAF8F3] text-[#242329] border border-[#242329]/22 rounded px-1.5 py-1"
            >
              <option value="">None (MoE auto-tint)</option>
              {MI_EXPRESSION_PRESET_LIST.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label} ({EXPRESSION_FAMILY_META[p.family].label})
                </option>
              ))}
            </select>
            <button
              type="button"
              data-testid="dev-lab-hold-5s-btn"
              onClick={() =>
                miBrainRuntime.setManualEmotionOverride(
                  selectedPrimaryExpr,
                  5_000,
                  blendWithExpr || null,
                )
              }
              className="font-sketch-mono text-[10px] px-2.5 py-1 rounded bg-[#27315A] text-[#FAF8F3] border border-[#242329] cursor-pointer hover:opacity-90 shrink-0"
            >
              Hold 5s
            </button>
          </div>

          {/* Family filter bar */}
          <div className="flex flex-wrap gap-1" role="tablist" aria-label="Expression families">
            <button
              type="button"
              role="tab"
              aria-selected={exprFamilyFilter === 'all'}
              onClick={() => setExprFamilyFilter('all')}
              className={`px-2 py-0.5 rounded text-[10px] font-sketch-mono border cursor-pointer ${
                exprFamilyFilter === 'all'
                  ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                  : 'bg-white text-[#242329] border-[#242329]/20 hover:bg-[#e5e2da]'
              }`}
            >
              All ({MI_EXPRESSION_PRESET_LIST.length})
            </button>
            {EXPRESSION_FAMILIES.map((fam) => {
              const meta = EXPRESSION_FAMILY_META[fam];
              const count = MI_EXPRESSION_PRESET_LIST.filter((p) => p.family === fam).length;
              const active = exprFamilyFilter === fam;
              return (
                <button
                  key={fam}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => setExprFamilyFilter(fam)}
                  className={`px-2 py-0.5 rounded text-[10px] font-sketch-mono border cursor-pointer ${
                    active
                      ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                      : 'bg-white text-[#242329] border-[#242329]/20 hover:bg-[#e5e2da]'
                  }`}
                >
                  {meta.label} ({count})
                </button>
              );
            })}
          </div>

          {/* Categorized 39-Expression Showcase Grid */}
          <div
            data-testid="manual-emotion-tester"
            className="grid grid-cols-2 sm:grid-cols-3 gap-1 max-h-56 overflow-y-auto pr-0.5"
            aria-label="Preview Mi 39 procedural face expressions"
          >
            {MI_EXPRESSION_PRESET_LIST.filter(
              (p) => exprFamilyFilter === 'all' || p.family === exprFamilyFilter,
            ).map((opt) => {
              const famMeta = EXPRESSION_FAMILY_META[opt.family];
              const active = snap.manualEmotionOverride === opt.id;
              const selected = selectedPrimaryExpr === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  data-testid={`manual-emotion-${opt.id}`}
                  aria-pressed={active}
                  title={`${opt.label} (${famMeta.label}) · Pose: ${opt.handPose}`}
                  onClick={() => {
                    setSelectedPrimaryExpr(opt.id);
                    miBrainRuntime.setManualEmotionOverride(
                      opt.id,
                      5_000,
                      blendWithExpr || null,
                    );
                  }}
                  className={`flex items-center gap-1.5 px-2 py-1 rounded text-left text-[10px] font-sketch-mono border cursor-pointer ${
                    active
                      ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                      : selected
                        ? 'bg-[#efece4] text-[#242329] border-[#27315A]'
                        : 'bg-white text-[#242329] border-[#242329]/20 hover:bg-[#e5e2da]'
                  }`}
                >
                  <span
                    className="w-1.5 h-1.5 rounded-full shrink-0"
                    style={{ backgroundColor: active ? '#FAF8F3' : famMeta.accent }}
                  />
                  <span
                    className={`truncate ${active ? 'text-[#FAF8F3] font-medium' : 'text-[#242329]'}`}
                  >
                    {opt.label}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* 3-Subtab Switcher: Overview | Synapses | Weights Lab */}
      <div
        role="tablist"
        aria-label="Mind inspector views"
        className="grid grid-cols-3 gap-1 p-1 rounded-lg bg-[#f1efe9] border border-[#242329]/15"
      >
        {(
          [
            ['overview', 'Overview'],
            ['synapses', 'Synapses'],
            ['weights', 'Weights Lab'],
          ] as [MindSubTab, string][]
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            role="tab"
            data-testid={`mind-subtab-${id}`}
            aria-selected={subTab === id}
            onClick={() => setSubTab(id)}
            className={`py-1.5 px-1.5 rounded-md text-[11px] font-sketch-mono font-medium whitespace-nowrap cursor-pointer ${
              subTab === id
                ? 'bg-[#242329] text-[#f8f7f3]'
                : 'bg-transparent text-[#242329] hover:bg-white'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* ==================================================================== */}
      {/* SUBTAB 1: OVERVIEW (MoE Experts, Unpredictability & Drive Testers)   */}
      {/* ==================================================================== */}
      {subTab === 'overview' && (
        <div className="space-y-3.5">
          {/* MoE Gating Mode Toggle */}
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="font-sketch-mono text-[10px] uppercase tracking-wide text-[#6c6a74]">
                6 Specialist MoE Experts
              </div>
              <div className="inline-flex rounded-lg border border-[#242329]/25 overflow-hidden bg-[#f8f7f3] shrink-0">
                <button
                  type="button"
                  data-testid="moe-mode-auto"
                  onClick={() =>
                    miBrainRuntime.updateMoEConfig({
                      gateMode: 'auto',
                      soloExpert: null,
                    })
                  }
                  className={`px-2.5 py-1 text-[10px] font-sketch-mono whitespace-nowrap cursor-pointer ${
                    snap.moeConfig.gateMode === 'auto' &&
                    snap.moeConfig.soloExpert === null
                      ? 'bg-[#313466] text-[#f8f7f3]'
                      : 'text-[#242329] hover:bg-[#e5e2da]'
                  }`}
                >
                  Auto-Gate
                </button>
                <button
                  type="button"
                  data-testid="moe-mode-manual"
                  onClick={() =>
                    miBrainRuntime.updateMoEConfig({
                      gateMode: 'manual',
                      soloExpert: null,
                    })
                  }
                  className={`px-2.5 py-1 text-[10px] font-sketch-mono whitespace-nowrap cursor-pointer ${
                    snap.moeConfig.gateMode === 'manual' &&
                    snap.moeConfig.soloExpert === null
                      ? 'bg-[#313466] text-[#f8f7f3]'
                      : 'text-[#242329] hover:bg-[#e5e2da]'
                  }`}
                >
                  Manual
                </button>
              </div>
            </div>

            {/* 12 Specialist Expert Rows with Live Bars, Manual Blend Sliders, Solo & Mute */}
            <div data-testid="moe-expert-list" className="space-y-2">
              {EXPERT_META.map((exp) => {
                const livePct = Math.round((snap.expertWeights[exp.index] ?? 0) * 100);
                const manualVal = Math.round(
                  (snap.moeConfig.manualExpertWeights[exp.index] ?? 0) * 100,
                );
                const isSolo = snap.moeConfig.soloExpert === exp.index;
                const isMuted = snap.moeConfig.mutedExperts[exp.index];

                return (
                  <div
                    key={exp.id}
                    className={`p-2 rounded-lg border transition-colors ${
                      isSolo
                        ? 'bg-[#f4f2ec] border-[#313466]'
                        : isMuted
                          ? 'bg-[#f8f7f3]/60 border-[#242329]/12 opacity-65'
                          : 'bg-[#f8f7f3] border-[#242329]/14'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span
                          className="w-2 h-2 rounded-full shrink-0"
                          style={{ backgroundColor: exp.color }}
                        />
                        <span className="font-sketch-mono text-[11px] font-medium text-[#242329] truncate">
                          E{exp.index} · {exp.shortName}
                        </span>
                      </div>
                      <div className="flex items-center gap-1 shrink-0">
                        <span className="font-sketch-mono text-[10px] tabular-nums text-[#313466] font-semibold w-8 text-right">
                          {livePct}%
                        </span>
                        <button
                          type="button"
                          data-testid={`expert-solo-${exp.index}`}
                          aria-label={`Solo ${exp.shortName}`}
                          aria-pressed={isSolo}
                          onClick={() => miBrainRuntime.toggleExpertSolo(exp.index)}
                          className={`px-1.5 py-0.5 rounded text-[10px] font-sketch-mono border cursor-pointer ${
                            isSolo
                              ? 'bg-[#313466] text-[#f8f7f3] border-[#242329]'
                              : 'bg-white text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
                          }`}
                        >
                          S
                        </button>
                        <button
                          type="button"
                          data-testid={`expert-mute-${exp.index}`}
                          aria-label={`Mute ${exp.shortName}`}
                          aria-pressed={isMuted}
                          onClick={() => miBrainRuntime.toggleExpertMute(exp.index)}
                          className={`px-1.5 py-0.5 rounded text-[10px] font-sketch-mono border cursor-pointer ${
                            isMuted
                              ? 'bg-[#8f3636] text-[#f8f7f3] border-[#242329]'
                              : 'bg-white text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
                          }`}
                        >
                          M
                        </button>
                      </div>
                    </div>

                    {/* Live Activation Bar */}
                    <div className="h-1.5 w-full rounded-full bg-[#e4e1d8] overflow-hidden mt-1.5">
                      <div
                        className="h-full rounded-full transition-all duration-200"
                        style={{ width: `${livePct}%`, backgroundColor: exp.color }}
                      />
                    </div>

                    {/* Manual Blend Slider (dragging switches cleanly to Manual Blend) */}
                    {snap.moeConfig.gateMode === 'manual' && (
                      <div className="flex items-center gap-2 mt-1.5">
                        <input
                          type="range"
                          aria-label={`${exp.shortName} manual blend`}
                          min={0}
                          max={100}
                          step={1}
                          value={manualVal}
                          onChange={(e) =>
                            miBrainRuntime.setManualExpertWeight(
                              exp.index,
                              Number(e.target.value) / 100,
                            )
                          }
                          className="w-full h-1.5 accent-[#313466]"
                        />
                        <span className="font-sketch-mono text-[10px] tabular-nums text-[#6c6a74] w-7 text-right">
                          {manualVal}%
                        </span>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          {/* Unpredictability (OU Noise) & Rig Expression Sliders */}
          <div className="space-y-2 pt-2 border-t border-[#242329]/12">
            <div className="font-sketch-mono text-[10px] uppercase tracking-wide text-[#6c6a74]">
              Stochastic Drift &amp; Rig Dynamics
            </div>
            <div className="grid grid-cols-2 gap-x-3 gap-y-2">
              <div>
                <label
                  htmlFor="moe-ou-amp"
                  className="flex justify-between font-sketch-mono text-[10px] text-[#6c6a74]"
                >
                  <span>OU Noise Amp</span>
                  <span className="tabular-nums text-[#242329]">
                    {Math.round(snap.moeConfig.ouAmplitude * 100)}%
                  </span>
                </label>
                <input
                  id="moe-ou-amp"
                  type="range"
                  min={0}
                  max={180}
                  step={5}
                  value={Math.round(snap.moeConfig.ouAmplitude * 100)}
                  onChange={(e) =>
                    miBrainRuntime.updateMoEConfig({
                      ouAmplitude: Number(e.target.value) / 100,
                    })
                  }
                  className="w-full accent-[#313466]"
                />
              </div>

              <div>
                <label
                  htmlFor="moe-ou-speed"
                  className="flex justify-between font-sketch-mono text-[10px] text-[#6c6a74]"
                >
                  <span>Drift Speed</span>
                  <span className="tabular-nums text-[#242329]">
                    {snap.moeConfig.ouDriftSpeed.toFixed(2)}×
                  </span>
                </label>
                <input
                  id="moe-ou-speed"
                  type="range"
                  min={0.2}
                  max={2.5}
                  step={0.05}
                  value={snap.moeConfig.ouDriftSpeed}
                  onChange={(e) =>
                    miBrainRuntime.updateMoEConfig({
                      ouDriftSpeed: Number(e.target.value),
                    })
                  }
                  className="w-full accent-[#313466]"
                />
              </div>

              <div>
                <label
                  htmlFor="moe-gate-temp"
                  className="flex justify-between font-sketch-mono text-[10px] text-[#6c6a74]"
                >
                  <span>Gate Temp</span>
                  <span className="tabular-nums text-[#242329]">
                    {snap.moeConfig.gateTemperature.toFixed(2)}
                  </span>
                </label>
                <input
                  id="moe-gate-temp"
                  type="range"
                  min={0.25}
                  max={2.5}
                  step={0.05}
                  value={snap.moeConfig.gateTemperature}
                  onChange={(e) =>
                    miBrainRuntime.updateMoEConfig({
                      gateTemperature: Number(e.target.value),
                    })
                  }
                  className="w-full accent-[#313466]"
                />
              </div>

              <div>
                <label
                  htmlFor="moe-gate-smooth"
                  className="flex justify-between font-sketch-mono text-[10px] text-[#6c6a74]"
                >
                  <span>Gate Smooth</span>
                  <span className="tabular-nums text-[#242329]">
                    {Math.round(snap.moeConfig.gateSmoothing * 100)}%
                  </span>
                </label>
                <input
                  id="moe-gate-smooth"
                  type="range"
                  min={5}
                  max={96}
                  step={1}
                  value={Math.round(snap.moeConfig.gateSmoothing * 100)}
                  onChange={(e) =>
                    miBrainRuntime.updateMoEConfig({
                      gateSmoothing: Number(e.target.value) / 100,
                    })
                  }
                  className="w-full accent-[#313466]"
                />
              </div>

              <div>
                <label
                  htmlFor="moe-body-scale"
                  className="flex justify-between font-sketch-mono text-[10px] text-[#6c6a74]"
                >
                  <span>Body Scale</span>
                  <span className="tabular-nums text-[#242329]">
                    {Math.round(snap.moeConfig.bodyExpressionScale * 100)}%
                  </span>
                </label>
                <input
                  id="moe-body-scale"
                  type="range"
                  min={0}
                  max={200}
                  step={5}
                  value={Math.round(snap.moeConfig.bodyExpressionScale * 100)}
                  onChange={(e) =>
                    miBrainRuntime.updateMoEConfig({
                      bodyExpressionScale: Number(e.target.value) / 100,
                    })
                  }
                  className="w-full accent-[#5a2f52]"
                />
              </div>

              <div>
                <label
                  htmlFor="moe-face-scale"
                  className="flex justify-between font-sketch-mono text-[10px] text-[#6c6a74]"
                >
                  <span>Face Intensity</span>
                  <span className="tabular-nums text-[#242329]">
                    {Math.round(snap.moeConfig.facialExpressionScale * 100)}%
                  </span>
                </label>
                <input
                  id="moe-face-scale"
                  type="range"
                  min={0}
                  max={200}
                  step={5}
                  value={Math.round(snap.moeConfig.facialExpressionScale * 100)}
                  onChange={(e) =>
                    miBrainRuntime.updateMoEConfig({
                      facialExpressionScale: Number(e.target.value) / 100,
                    })
                  }
                  className="w-full accent-[#5a2f52]"
                />
              </div>
            </div>
          </div>

          {/* Interactive Live Drive / Emotion Test Sliders */}
          <div className="space-y-2 pt-2 border-t border-[#242329]/12">
            <div className="flex items-center justify-between font-sketch-mono text-[10px] text-[#6c6a74]">
              <span className="uppercase tracking-wide">
                Live Drive / Emotion Testers
              </span>
              <span className="truncate max-w-[160px]">{snap.lastRewardNote}</span>
            </div>
            <div className="grid grid-cols-2 gap-x-4 gap-y-2.5">
              {TESTABLE_DRIVES.map(({ key, label, color }) => {
                const pct = Math.round(snap.drives[key] * 100);
                return (
                  <div key={key} className="space-y-1">
                    <label
                      htmlFor={`drive-slider-${key}`}
                      className="flex items-center justify-between gap-2 font-sketch-mono text-[10.5px]"
                    >
                      <span className="text-[#242329] flex items-center gap-1.5 min-w-0 truncate">
                        <span
                          className="w-1.5 h-1.5 rounded-full shrink-0"
                          style={{ backgroundColor: color }}
                        />
                        <span>{label}</span>
                      </span>
                      <span className="tabular-nums text-[#6c6a74] shrink-0">{pct}%</span>
                    </label>
                    <input
                      id={`drive-slider-${key}`}
                      data-testid={`drive-slider-${key}`}
                      type="range"
                      min={2}
                      max={99}
                      step={1}
                      value={pct}
                      onChange={(e) =>
                        miBrainRuntime.setDriveTestValue(
                          key,
                          Number(e.target.value) / 100,
                        )
                      }
                      className="w-full h-1.5 accent-[#313466]"
                    />
                  </div>
                );
              })}
            </div>
          </div>

          {/* Live Top-3 Neural Policy Impulses */}
          <div className="space-y-1.5 pt-2 border-t border-[#242329]/12">
            <div className="flex items-center justify-between font-sketch-mono text-[10px] text-[#6c6a74]">
              <span>live top-3 neural impulses</span>
              <span className="truncate max-w-[150px] text-[#242329]">
                last: {snap.lastActionLabel}
              </span>
            </div>
            <div data-testid="mi-top-actions" className="space-y-1">
              {snap.topActions.map((act, idx) => {
                const pct = Math.round(act.prob * 100);
                return (
                  <div
                    key={act.id}
                    className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-[#f8f7f3] border border-[#242329]/12 font-sketch-mono text-[11px]"
                  >
                    <span className="text-[#242329] truncate">
                      {idx + 1}. {act.label}
                    </span>
                    <span className="tabular-nums text-[#313466] font-medium shrink-0">
                      {pct}%
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Learned Habits */}
          <div className="space-y-1 pt-2 border-t border-[#242329]/12">
            <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
              learned habits
            </div>
            <ul
              data-testid="mi-learned-habits"
              className="space-y-1 font-sketch-mono text-[11px] text-[#3a3842]"
            >
              {snap.learnedHabits.map((habit, i) => (
                <li key={`habit_${i}`} className="leading-snug">
                  · {habit}
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}

      {/* ==================================================================== */}
      {/* SUBTAB 2: NAMED SYNAPSE WEIGHT EDITOR                                */}
      {/* ==================================================================== */}
      {subTab === 'synapses' && (
        <div data-testid="synapse-editor-panel" className="space-y-3">
          <p className="font-sketch-mono text-[10px] text-[#6c6a74] leading-relaxed">
            Edit real direct-skip Float32 synapses from any drive, emotion, camera cue,
            or OU noise channel straight into Mi’s MoE experts, 3D rig, expressions, or
            actions.
          </p>

          {/* Quick Jump Presets */}
          <div className="flex flex-wrap gap-1.5">
            {QUICK_SYNAPSE_PRESETS.map((p) => {
              const active =
                synSourceIdx === p.sourceIdx && synTargetKey === p.targetKey;
              return (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => {
                    setSynSourceIdx(p.sourceIdx);
                    setSynTargetKey(p.targetKey);
                  }}
                  className={`px-2 py-1 rounded-md text-[10px] font-sketch-mono border cursor-pointer ${
                    active
                      ? 'bg-[#313466] text-[#f8f7f3] border-[#242329]'
                      : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/20 hover:bg-[#e5e2da]'
                  }`}
                >
                  {p.label}
                </button>
              );
            })}
          </div>

          {/* Source & Target Dropdowns */}
          <div className="space-y-2.5">
            <div>
              <label
                htmlFor="synapse-source-select"
                className="block font-sketch-mono text-[10px] text-[#6c6a74] mb-1"
              >
                Source Input (Drive / Emotion / Sensor / OU Noise)
              </label>
              <select
                id="synapse-source-select"
                data-testid="synapse-source-select"
                value={synSourceIdx}
                onChange={(e) => setSynSourceIdx(Number(e.target.value))}
                className="w-full px-2.5 py-2 rounded-lg bg-[#f8f7f3] border border-[#242329]/35 font-sketch-mono text-xs text-[#242329]"
              >
                {SOURCE_CATEGORIES.map((cat) => (
                  <optgroup key={cat} label={cat}>
                    {NAMED_SYNAPSE_SOURCES.filter((s) => s.category === cat).map(
                      (src) => (
                        <option key={src.index} value={src.index}>
                          [{src.index}] {src.label}
                        </option>
                      ),
                    )}
                  </optgroup>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="synapse-target-select"
                className="block font-sketch-mono text-[10px] text-[#6c6a74] mb-1"
              >
                Target (Expert Gate / Rig Channel / Expression / Action)
              </label>
              <select
                id="synapse-target-select"
                data-testid="synapse-target-select"
                value={synTargetKey}
                onChange={(e) => setSynTargetKey(e.target.value)}
                className="w-full px-2.5 py-2 rounded-lg bg-[#f8f7f3] border border-[#242329]/35 font-sketch-mono text-xs text-[#242329]"
              >
                {TARGET_CATEGORIES.map((cat) => (
                  <optgroup key={cat} label={cat}>
                    {NAMED_SYNAPSE_TARGETS.filter((t) => t.category === cat).map(
                      (tgt) => (
                        <option key={tgt.key} value={tgt.key}>
                          {tgt.label}
                        </option>
                      ),
                    )}
                  </optgroup>
                ))}
              </select>
            </div>
          </div>

          {/* Exact Synapse Weight Slider + Direct Numeric Input + Reset */}
          <div className="p-3 rounded-lg bg-[#f8f7f3] border border-[#242329]/18 space-y-2.5">
            <div className="flex items-center justify-between font-sketch-mono text-[11px]">
              <span className="text-[#242329] font-medium">Synapse Weight</span>
              <span className="text-[#313466] tabular-nums">
                live target: {targetLiveReadout}
              </span>
            </div>

            <input
              type="range"
              aria-label="Synapse weight slider"
              data-testid="synapse-weight-slider"
              min={-5}
              max={5}
              step={0.05}
              value={clamp(synWeight, -5, 5)}
              onChange={(e) => {
                const v = Number(e.target.value);
                setSynDraftStr(v.toFixed(3));
                miBrainRuntime.setNamedSynapseWeight(synSourceIdx, synTargetKey, v, true);
              }}
              className="w-full accent-[#313466]"
            />

            <div className="flex items-center gap-2">
              <input
                type="number"
                aria-label="Exact synapse weight"
                data-testid="synapse-weight-input"
                min={-5}
                max={5}
                step={0.05}
                value={synDraftStr}
                onChange={(e) => {
                  const raw = e.target.value;
                  setSynDraftStr(raw);
                  const parsed = Number(raw);
                  if (Number.isFinite(parsed)) {
                    miBrainRuntime.setNamedSynapseWeight(
                      synSourceIdx,
                      synTargetKey,
                      clamp(parsed, -5, 5),
                      true,
                    );
                  }
                }}
                className="flex-1 px-2.5 py-1.5 rounded-lg bg-white border border-[#242329]/35 font-sketch-mono text-xs tabular-nums text-[#242329]"
              />
              <button
                type="button"
                data-testid="synapse-reset-btn"
                onClick={() => {
                  const v = miBrainRuntime.resetNamedSynapseWeight(
                    synSourceIdx,
                    synTargetKey,
                  );
                  setSynDraftStr(v.toFixed(3));
                }}
                className="px-2.5 py-1.5 rounded-lg ink-btn text-xs font-sketch-mono flex items-center gap-1 cursor-pointer shrink-0"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Reset Synapse</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ==================================================================== */}
      {/* SUBTAB 3: RAW WEIGHT MATRIX & SINGLE-WEIGHT TENSOR LAB               */}
      {/* ==================================================================== */}
      {subTab === 'weights' && (
        <div data-testid="weights-lab-panel" className="space-y-3">
          {/* Layer Selector + Freeze + Undo */}
          <div className="space-y-2">
            <label
              htmlFor="weight-layer-select"
              className="block font-sketch-mono text-[10px] text-[#6c6a74]"
            >
              Unified 4-Tier Flagship Weight Matrix ({UNIFIED_NEURAL_LAYERS.length} trainable tensors)
            </label>
            <select
              id="weight-layer-select"
              data-testid="weight-layer-select"
              value={layerDesc.id}
              onChange={(e) => handleSelectLayer(e.target.value)}
              className="w-full px-2.5 py-2 rounded-lg bg-[#f8f7f3] border border-[#242329]/35 font-sketch-mono text-xs text-[#242329]"
            >
              {LAYER_GROUPS.map((grp) => (
                <optgroup key={grp} label={grp}>
                  {UNIFIED_NEURAL_LAYERS.filter((l) => l.group === grp).map((layer) => (
                    <option key={layer.id} value={layer.id}>
                      {layer.label}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>

            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                data-testid="layer-freeze-btn"
                aria-pressed={isLayerFrozen}
                onClick={() => miCortexRuntime.toggleFreezeLayer(layerDesc.id)}
                className={`py-1.5 px-2.5 rounded-lg border text-xs font-sketch-mono flex items-center justify-center gap-1.5 cursor-pointer ${
                  isLayerFrozen
                    ? 'bg-[#313466] text-[#f8f7f3] border-[#242329]'
                    : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/30 hover:bg-[#e5e2da]'
                }`}
              >
                {isLayerFrozen ? (
                  <Lock className="w-3.5 h-3.5" />
                ) : (
                  <Unlock className="w-3.5 h-3.5" />
                )}
                <span>{isLayerFrozen ? 'Frozen (RL Lock)' : 'Freeze Layer'}</span>
              </button>

              <button
                type="button"
                data-testid="undo-weight-btn"
                disabled={activeUndoDepth === 0}
                onClick={() => miCortexRuntime.undoLayerEdit(layerDesc.id)}
                className={`py-1.5 px-2.5 rounded-lg border text-xs font-sketch-mono flex items-center justify-center gap-1.5 ${
                  activeUndoDepth > 0
                    ? 'bg-[#f8f7f3] text-[#242329] border-[#242329]/30 hover:bg-[#e5e2da] cursor-pointer'
                    : 'bg-[#f1efe9] text-[#9b98a0] border-[#242329]/15 cursor-not-allowed'
                }`}
              >
                <Undo2 className="w-3.5 h-3.5" />
                <span>Undo ({activeUndoDepth}/5)</span>
              </button>
            </div>
          </div>

          {/* Live Layer Stats Strip */}
          {layerStats && (
            <div
              data-testid="layer-stats-strip"
              className="grid grid-cols-5 gap-1 p-2 rounded-lg bg-[#f8f7f3] border border-[#242329]/14 font-sketch-mono text-[10px] text-center"
            >
              <div>
                <div className="text-[#6c6a74]">min</div>
                <div className="text-[#242329] font-medium tabular-nums">
                  {layerStats.min.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-[#6c6a74]">max</div>
                <div className="text-[#242329] font-medium tabular-nums">
                  {layerStats.max.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-[#6c6a74]">mean</div>
                <div className="text-[#242329] font-medium tabular-nums">
                  {layerStats.mean.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-[#6c6a74]">std</div>
                <div className="text-[#242329] font-medium tabular-nums">
                  {layerStats.std.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-[#6c6a74]">active</div>
                <div className="text-[#313466] font-medium tabular-nums">
                  {Math.round(layerStats.activePct)}%
                </div>
              </div>
            </div>
          )}

          {/* Interactive 2D Weight Heatmap Canvas */}
          <NeuralWeightHeatmap
            layerId={layerDesc.id}
            selectedRow={clampedRow}
            selectedCol={clampedCol}
            weightRevision={combinedWeightRevision}
            onSelectCell={(r, c) => {
              setSelRow(r);
              setSelCol(c);
            }}
          />

          {/* Single-Weight Cell Inspector & Direct Editor */}
          <div className="p-2.5 rounded-lg bg-[#f8f7f3] border border-[#242329]/16 space-y-2">
            <div className="flex items-center justify-between font-sketch-mono text-[10px] text-[#6c6a74]">
              <span>single-weight inspector (click heatmap)</span>
              <span className="tabular-nums text-[#242329]">
                W[{clampedRow}, {clampedCol}]
              </span>
            </div>

            <div className="grid grid-cols-3 gap-2">
              <div>
                <label
                  htmlFor="cell-row-input"
                  className="block font-sketch-mono text-[9px] text-[#6c6a74]"
                >
                  Row (0..{layerDesc.rows - 1})
                </label>
                <input
                  id="cell-row-input"
                  data-testid="cell-row-input"
                  type="number"
                  min={0}
                  max={Math.max(0, layerDesc.rows - 1)}
                  value={clampedRow}
                  onChange={(e) =>
                    setSelRow(
                      clamp(Math.floor(Number(e.target.value) || 0), 0, layerDesc.rows - 1),
                    )
                  }
                  className="w-full px-2 py-1 rounded-md bg-white border border-[#242329]/30 font-sketch-mono text-xs tabular-nums"
                />
              </div>

              <div>
                <label
                  htmlFor="cell-col-input"
                  className="block font-sketch-mono text-[9px] text-[#6c6a74]"
                >
                  Col (0..{layerDesc.cols - 1})
                </label>
                <input
                  id="cell-col-input"
                  data-testid="cell-col-input"
                  type="number"
                  min={0}
                  max={Math.max(0, layerDesc.cols - 1)}
                  value={clampedCol}
                  onChange={(e) =>
                    setSelCol(
                      clamp(Math.floor(Number(e.target.value) || 0), 0, layerDesc.cols - 1),
                    )
                  }
                  className="w-full px-2 py-1 rounded-md bg-white border border-[#242329]/30 font-sketch-mono text-xs tabular-nums"
                />
              </div>

              <div>
                <label
                  htmlFor="cell-val-input"
                  className="block font-sketch-mono text-[9px] text-[#6c6a74]"
                >
                  Float Value
                </label>
                <input
                  id="cell-val-input"
                  data-testid="cell-val-input"
                  type="number"
                  min={-5}
                  max={5}
                  step={0.01}
                  value={cellDraftStr}
                  onChange={(e) => {
                    const raw = e.target.value;
                    setCellDraftStr(raw);
                    const parsed = Number(raw);
                    if (Number.isFinite(parsed)) {
                      miCortexRuntime.setLayerWeight(
                        layerDesc.id,
                        clampedRow,
                        clampedCol,
                        clamp(parsed, -5, 5),
                        true,
                      );
                    }
                  }}
                  className="w-full px-2 py-1 rounded-md bg-white border border-[#242329]/30 font-sketch-mono text-xs tabular-nums"
                />
              </div>
            </div>

            <input
              type="range"
              aria-label="Fine weight slider"
              data-testid="cell-val-slider"
              min={-5}
              max={5}
              step={0.01}
              value={clamp(cellWeight, -5, 5)}
              onChange={(e) => {
                const v = Number(e.target.value);
                setCellDraftStr(v.toFixed(4));
                miCortexRuntime.setLayerWeight(
                  layerDesc.id,
                  clampedRow,
                  clampedCol,
                  v,
                  true,
                );
              }}
              className="w-full accent-[#313466]"
            />
          </div>

          {/* Experimentation Tools: Gaussian Noise, Scale, Prune */}
          <div className="p-2.5 rounded-lg bg-[#f8f7f3] border border-[#242329]/16 space-y-2.5">
            <div className="font-sketch-mono text-[10px] uppercase tracking-wide text-[#6c6a74]">
              Layer Experimentation Tools
            </div>

            {/* Gaussian Noise Injection */}
            <div className="flex items-center gap-2">
              <div className="flex-1">
                <label
                  htmlFor="noise-sigma-slider"
                  className="flex justify-between font-sketch-mono text-[10px] text-[#6c6a74]"
                >
                  <span>Gaussian Noise σ</span>
                  <span className="tabular-nums text-[#242329]">
                    {noiseSigma.toFixed(2)}
                  </span>
                </label>
                <input
                  id="noise-sigma-slider"
                  type="range"
                  min={0.02}
                  max={0.5}
                  step={0.02}
                  value={noiseSigma}
                  onChange={(e) => setNoiseSigma(Number(e.target.value))}
                  className="w-full accent-[#5a2f52]"
                />
              </div>
              <button
                type="button"
                data-testid="inject-noise-btn"
                onClick={() => miCortexRuntime.injectLayerNoise(layerDesc.id, noiseSigma)}
                className="px-2.5 py-1.5 rounded-lg ink-btn text-[11px] font-sketch-mono flex items-center gap-1 cursor-pointer shrink-0"
              >
                <Sparkles className="w-3 h-3" />
                <span>Inject</span>
              </button>
            </div>

            {/* Scale Layer */}
            <div className="space-y-1">
              <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
                Scale Layer Weights
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                <button
                  type="button"
                  data-testid="scale-layer-half"
                  onClick={() => miCortexRuntime.scaleLayerWeights(layerDesc.id, 0.5)}
                  className="py-1.5 rounded-lg ink-btn text-[11px] font-sketch-mono cursor-pointer"
                >
                  0.5×
                </button>
                <button
                  type="button"
                  data-testid="scale-layer-boost"
                  onClick={() => miCortexRuntime.scaleLayerWeights(layerDesc.id, 1.25)}
                  className="py-1.5 rounded-lg ink-btn text-[11px] font-sketch-mono cursor-pointer"
                >
                  1.25×
                </button>
                <button
                  type="button"
                  data-testid="scale-layer-invert"
                  onClick={() => miCortexRuntime.scaleLayerWeights(layerDesc.id, -1)}
                  className="py-1.5 rounded-lg ink-btn text-[11px] font-sketch-mono cursor-pointer"
                >
                  Invert (−1×)
                </button>
              </div>
            </div>

            {/* Prune Small Weights */}
            <div className="space-y-1">
              <div className="font-sketch-mono text-[10px] text-[#6c6a74] flex items-center gap-1">
                <Scissors className="w-3 h-3" />
                <span>Prune Smallest Weights</span>
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                {[0.1, 0.25, 0.5].map((frac) => (
                  <button
                    key={frac}
                    type="button"
                    data-testid={`prune-layer-${Math.round(frac * 100)}`}
                    onClick={() =>
                      miCortexRuntime.pruneSmallLayerWeights(layerDesc.id, frac)
                    }
                    className="py-1.5 rounded-lg ink-btn text-[11px] font-sketch-mono cursor-pointer"
                  >
                    {Math.round(frac * 100)}%
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Always-Accessible Export / Import / Reset Mind */}
      <div className="pt-2.5 border-t border-[#242329]/12 space-y-2">
        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            data-testid="export-mind-btn"
            onClick={handleExportMind}
            className="py-2 px-2.5 rounded-lg ink-btn text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5 shrink-0" />
            <span>Export Mind</span>
          </button>
          <button
            type="button"
            data-testid="import-mind-btn"
            onClick={() => fileInputRef.current?.click()}
            className="py-2 px-2.5 rounded-lg ink-btn text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5 shrink-0" />
            <span>Import Mind</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="application/json"
            className="hidden"
            onChange={handleImportMind}
          />
        </div>

        {!confirmResetMind ? (
          <button
            type="button"
            data-testid="reset-mind-btn"
            onClick={() => setConfirmResetMind(true)}
            className="w-full py-1.5 px-3 rounded-lg border border-[#962f26]/65 text-[#962f26] hover:bg-[#962f26]/8 text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>Reset to Newborn</span>
          </button>
        ) : (
          <div className="flex items-center gap-2">
            <button
              type="button"
              data-testid="confirm-reset-mind-btn"
              onClick={handleResetMind}
              className="flex-1 py-1.5 rounded-lg bg-[#962f26] text-[#f8f7f3] text-xs font-medium cursor-pointer"
            >
              Yes, Reset Mind
            </button>
            <button
              type="button"
              onClick={() => setConfirmResetMind(false)}
              className="flex-1 py-1.5 rounded-lg ink-btn text-xs font-medium cursor-pointer"
            >
              Cancel
            </button>
          </div>
        )}

        {mindFeedback && (
          <p className="font-sketch-mono text-[10px] text-[#3e644a]">
            {mindFeedback}
          </p>
        )}
      </div>
    </section>
  );
}
