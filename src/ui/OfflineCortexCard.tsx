import { useState } from 'react';
import {
  Check,
  Copy,
  Cpu,
  Download,
  Ear,
  Eye,
  Grid3X3,
  MessageSquare,
  PenTool,
  RefreshCw,
  Terminal,
  Trash2,
  Zap,
} from 'lucide-react';
import { useBrainSnapshot } from '../brain/miBrainRuntime';
import { miCortexRuntime, useCortexSnapshot } from '../brain/miCortexRuntime';
import { EARS_INTENT_LABELS } from '../brain/miEarsBrain';
import { EXPERT_META } from '../brain/miNeuralBrain';
import {
  COMPUTE_BACKEND_OPTIONS,
  EARS_MODEL_OPTIONS,
  EYES_MODEL_OPTIONS,
  formatBackendLabel,
  formatRuntimeLogLine,
  LOCAL_LLM_OPTIONS,
  onnxSenses,
  type ComputeBackendPref,
  type EarsModelVariant,
  type EyesModelVariant,
  type LocalLlmModelId,
  type OnnxSenseState,
} from '../brain/onnxSenses';
import { useWorldStore, worldStore } from '../store/worldStore';

function formatSenseBadge(sense: OnnxSenseState): {
  text: string;
  tone: string;
} {
  if (sense.status === 'ready') {
    const dev = formatBackendLabel(sense.device);
    const ms = sense.lastLatencyMs > 0 ? ` · ${sense.lastLatencyMs}ms` : '';
    return {
      text: `Cached Offline · ${dev}${ms}`,
      tone: 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/30',
    };
  }
  if (sense.status === 'downloading') {
    return {
      text: `Downloading ${sense.progress}%`,
      tone: 'bg-[#eef1fa] text-[#313466] border-[#313466]/30',
    };
  }
  if (sense.status === 'error') {
    return {
      text: 'Offline Fallback',
      tone: 'bg-[#faecea] text-[#8f3636] border-[#8f3636]/30',
    };
  }
  return {
    text: 'Not Downloaded',
    tone: 'bg-[#f4f2ec] text-[#5e5c66] border-[#242329]/20',
  };
}

function fmtParams(n: number): string {
  if (n >= 1_000_000) return `~${(n / 1_000_000).toFixed(2)}M`;
  return `~${Math.round(n / 1_000)}K`;
}

/**
 * Flagship Mobile Brain Edition Dashboard inside Settings -> Mind -> Overview:
 * - Compute Backend selector (Auto WebGPU->WASM, WebGPU Only, WASM CPU)
 * - ~9.3M+ 4-Tier Custom Trainable Neural Brain live status (Tier A Motor, B1 Semantic, B2 World-Cog, B3 Episodic)
 * - 3-Tier Semantic Ears (MiniLM 22M / BGE-Base 109M / BGE-Large 335M)
 * - 3-Tier Visual Eyes (CLIP-B/32 / CLIP-B/16 / CLIP-L/14)
 * - 5-Option Offline Voice Generator (ALWAYS runs WITH 9.2M Neural + Ears + Eyes)
 */
export function OfflineCortexCard() {
  const moe = useBrainSnapshot();
  const cortex = useCortexSnapshot();
  const offlineFirstRouting = useWorldStore((s) => s.settings.offlineFirstRouting);
  const threshold = useWorldStore((s) => s.settings.earsEscalationThreshold);

  const [selectedSketch, setSelectedSketch] = useState<string>('heart');
  const [busyDownload, setBusyDownload] = useState(false);
  const [showSlangList, setShowSlangList] = useState(false);
  const [copiedLog, setCopiedLog] = useState(false);
  const [reprobing, setReprobing] = useState(false);

  const earsBadge = formatSenseBadge(cortex.onnx.ears);
  const eyesBadge = formatSenseBadge(cortex.onnx.eyes);
  const llmBadge = formatSenseBadge(cortex.onnx.llm);

  const activeEarsOpt =
    EARS_MODEL_OPTIONS.find((o) => o.id === cortex.onnx.earsVariant) ??
    EARS_MODEL_OPTIONS[1];
  const activeEyesOpt =
    EYES_MODEL_OPTIONS.find((o) => o.id === cortex.onnx.eyesVariant) ??
    EYES_MODEL_OPTIONS[1];
  const activeLlmOpt =
    LOCAL_LLM_OPTIONS.find((o) => o.id === cortex.onnx.localLlmModel) ??
    LOCAL_LLM_OPTIONS[0];

  const topExpertIdx = moe.expertWeights.reduce(
    (best, val, idx, arr) => (val > arr[best] ? idx : best),
    0,
  );
  const topExpert = EXPERT_META[topExpertIdx] ?? EXPERT_META[0];

  const handleDownloadAll = async () => {
    setBusyDownload(true);
    try {
      await onnxSenses.downloadAndCacheAll();
    } finally {
      setBusyDownload(false);
    }
  };

  const handleLoadLocalLlm = async () => {
    if (cortex.onnx.localLlmModel === 'none') return;
    await onnxSenses.loadLocalLlm(cortex.onnx.localLlmModel);
  };

  const handleAskSketchNow = () => {
    worldStore.setActiveDrawer('none');
    void miCortexRuntime.triggerTestSketchNow(selectedSketch);
  };

  const handleCopyRuntimeLog = async () => {
    const text = onnxSenses.formatRuntimeLogsForCopy();
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      /* clipboard may be restricted in headless iframe */
    }
    setCopiedLog(true);
    window.setTimeout(() => setCopiedLog(false), 1800);
  };

  const handleReprobeHardware = async () => {
    setReprobing(true);
    try {
      await onnxSenses.reprobeHardware();
    } finally {
      setReprobing(false);
    }
  };

  return (
    <div
      data-testid="offline-cortex-card"
      className="p-3 rounded-xl bg-[#f8f7f3] border border-[#242329]/20 space-y-3"
    >
      {/* Card Header + Live 4-Tier ~9.3M Parameter Breakdown */}
      <div className="space-y-2">
        <div className="flex items-start gap-2 min-w-0">
          <div className="w-6 h-6 rounded-md bg-[#242329] text-[#f8f7f3] flex items-center justify-center shrink-0 mt-0.5">
            <Cpu className="w-3.5 h-3.5" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="text-xs font-semibold text-[#242329]">
              Flagship 4-Tier Neural Brain &amp; ONNX Senses
            </div>
            <div
              data-testid="four-tier-param-breakdown"
              className="font-sketch-mono text-[10px] text-[#313466] tabular-nums leading-snug"
            >
              Motor: {fmtParams(cortex.motorParamCount)} · Semantic Ears:{' '}
              {fmtParams(cortex.semanticEarsParamCount)} · World-Cog:{' '}
              {fmtParams(cortex.worldCognitiveParamCount)} · Episodic:{' '}
              {fmtParams(cortex.episodicMemoryParamCount)} · Total Trainable:{' '}
              {fmtParams(cortex.totalHybridParams)} ({cortex.totalHybridParams.toLocaleString()})
            </div>
          </div>
        </div>

        {/* Live 4-Tier Telemetry Grid (Tier A / B1 / B2 / B3) */}
        <div className="grid grid-cols-2 gap-1.5 font-sketch-mono text-[9px] text-[#43414c]">
          <div
            data-testid="tier-a-card"
            className="px-2 py-1.5 rounded bg-white border border-[#242329]/14"
          >
            <div className="font-semibold text-[#242329]">
              Tier A · Motor MoE ({fmtParams(cortex.motorParamCount)})
            </div>
            <div className="tabular-nums">
              Top-2 [E{cortex.motorMicroActiveExperts[0]},E{cortex.motorMicroActiveExperts[1]}] ·{' '}
              {cortex.motorMicroForwardMs.toFixed(2)}ms (60 FPS)
            </div>
          </div>

          <div
            data-testid="tier-b1-card"
            className="px-2 py-1.5 rounded bg-white border border-[#242329]/14"
          >
            <div className="font-semibold text-[#242329]">
              Tier B1 · Semantic MoE ({fmtParams(cortex.semanticEarsParamCount)})
            </div>
            <div className="tabular-nums">
              Top-2 [E{cortex.semanticEarsActiveExperts[0]},E{cortex.semanticEarsActiveExperts[1]}] ·{' '}
              steps {cortex.semanticEarsSteps} · loss {cortex.semanticEarsLoss.toFixed(3)}
            </div>
          </div>

          <div
            data-testid="tier-b2-card"
            className="px-2 py-1.5 rounded bg-white border border-[#242329]/14"
          >
            <div className="font-semibold text-[#242329]">
              Tier B2 · World-Cog ({fmtParams(cortex.worldCognitiveParamCount)})
            </div>
            <div className="tabular-nums">
              Top-2 [E{cortex.worldCognitiveActiveExperts[0]},E{cortex.worldCognitiveActiveExperts[1]}] ·{' '}
              {cortex.worldCognitiveLastMs.toFixed(1)}ms · loss {cortex.worldCognitiveLoss.toFixed(3)}
            </div>
          </div>

          <div
            data-testid="tier-b3-card"
            className="px-2 py-1.5 rounded bg-white border border-[#242329]/14"
          >
            <div className="font-semibold text-[#242329]">
              Tier B3 · Episodic Net ({fmtParams(cortex.episodicMemoryParamCount)})
            </div>
            <div className="tabular-nums truncate">
              steps {cortex.episodicSteps} · loss {cortex.episodicLoss.toFixed(3)} · aff{' '}
              {cortex.episodicAffinity >= 0 ? '+' : ''}
              {cortex.episodicAffinity.toFixed(2)}
            </div>
          </div>
        </div>
      </div>

      {/* Compute Backend Selector (Auto WebGPU -> WASM Fallback / WebGPU Only / WASM CPU) */}
      <div
        data-testid="onnx-compute-backend-box"
        className="p-2 rounded-lg bg-white border border-[#242329]/14 space-y-1.5"
      >
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex items-center gap-1.5 min-w-0">
            <Zap className="w-3.5 h-3.5 text-[#313466] shrink-0" />
            <label
              htmlFor="compute-backend-select"
              className="text-[11px] font-medium text-[#242329]"
            >
              Compute Backend
            </label>
          </div>
          <span
            className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[9px] font-medium shrink-0 ${
              cortex.onnx.activeBackend === 'webgpu' ||
              cortex.onnx.activeBackend === 'webnn-npu' ||
              cortex.onnx.activeBackend === 'webnn-gpu'
                ? 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/30'
                : 'bg-[#f4f2ec] text-[#5e5c66] border-[#242329]/20'
            }`}
          >
            Active: {formatBackendLabel(cortex.onnx.activeBackend)}
          </span>
        </div>

        <select
          id="compute-backend-select"
          data-testid="compute-backend-select"
          value={cortex.onnx.computeBackend}
          onChange={(e) =>
            onnxSenses.setComputeBackend(e.target.value as ComputeBackendPref)
          }
          className="w-full px-1.5 py-1 rounded bg-[#f8f7f3] border border-[#242329]/25 font-sketch-mono text-[10px] text-[#242329]"
        >
          {COMPUTE_BACKEND_OPTIONS.map((opt) => (
            <option key={opt.id} value={opt.id}>
              {opt.label}
            </option>
          ))}
        </select>
      </div>

      {/* Dedicated Runtime & Hardware Log Card (WebGPU + WebNN Matrix, Active Model Table, 60-Entry Log) */}
      <div
        data-testid="runtime-hardware-log-card"
        className="p-2.5 rounded-lg bg-[#faf6ef] border border-[#2b2633]/24 space-y-2"
      >
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex items-center gap-1.5">
            <Terminal className="w-3.5 h-3.5 text-[#313466] shrink-0" />
            <span className="text-[11px] font-semibold text-[#2b2633]">
              Runtime &amp; Hardware Log
            </span>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              data-testid="reprobe-hardware-btn"
              disabled={reprobing}
              onClick={() => void handleReprobeHardware()}
              className="px-1.5 py-0.5 rounded bg-white border border-[#2b2633]/25 hover:bg-[#ebe4d7] disabled:opacity-50 font-sketch-mono text-[9px] text-[#2b2633] inline-flex items-center gap-1 cursor-pointer"
            >
              <RefreshCw className={`w-2.5 h-2.5 ${reprobing ? 'animate-spin' : ''}`} />
              <span>Re-Probe Hardware</span>
            </button>
            <button
              type="button"
              data-testid="copy-runtime-log-btn"
              onClick={() => void handleCopyRuntimeLog()}
              className="px-1.5 py-0.5 rounded bg-white border border-[#2b2633]/25 hover:bg-[#ebe4d7] font-sketch-mono text-[9px] text-[#2b2633] inline-flex items-center gap-1 cursor-pointer"
            >
              {copiedLog ? (
                <Check className="w-2.5 h-2.5 text-[#265c3e]" />
              ) : (
                <Copy className="w-2.5 h-2.5" />
              )}
              <span>{copiedLog ? 'Copied' : 'Copy Log'}</span>
            </button>
            <button
              type="button"
              data-testid="clear-runtime-log-btn"
              onClick={() => onnxSenses.clearRuntimeLogs()}
              className="px-1.5 py-0.5 rounded bg-white border border-[#2b2633]/25 hover:bg-[#faecea] font-sketch-mono text-[9px] text-[#8f3636] cursor-pointer"
            >
              Clear Log
            </button>
          </div>
        </div>

        {/* Live Hardware Matrix: WebGPU & WebNN */}
        <div
          data-testid="hardware-matrix"
          className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 font-sketch-mono text-[9px]"
        >
          <div className="p-1.5 rounded bg-white border border-[#2b2633]/15 space-y-0.5">
            <div className="flex items-center justify-between gap-1">
              <span className="font-semibold text-[#2b2633]">WebGPU</span>
              <span
                className={
                  cortex.onnx.hardware.webgpu.available
                    ? 'text-[#265c3e] font-semibold'
                    : 'text-[#8f3636]'
                }
              >
                {cortex.onnx.hardware.webgpu.available ? 'Ready' : 'Unavailable'}
              </span>
            </div>
            <div className="text-[#5c5766] truncate" title={cortex.onnx.hardware.webgpu.adapterName || cortex.onnx.hardware.webgpu.error || ''}>
              {cortex.onnx.hardware.webgpu.available
                ? `${cortex.onnx.hardware.webgpu.adapterName} · f16: ${cortex.onnx.hardware.webgpu.shaderF16 ? 'yes' : 'no'}`
                : cortex.onnx.hardware.webgpu.error ?? 'No adapter detected'}
            </div>
          </div>

          <div className="p-1.5 rounded bg-white border border-[#2b2633]/15 space-y-0.5">
            <div className="flex items-center justify-between gap-1">
              <span className="font-semibold text-[#2b2633]">WebNN</span>
              <span className="text-[#313466] tabular-nums">
                npu {cortex.onnx.hardware.webnn.npu.available ? '✓' : '✗'} · gpu{' '}
                {cortex.onnx.hardware.webnn.gpu.available ? '✓' : '✗'} · cpu{' '}
                {cortex.onnx.hardware.webnn.cpu.available ? '✓' : '✗'}
              </span>
            </div>
            <div className="text-[#5c5766] truncate">
              {cortex.onnx.hardware.webnn.androidLiteRtNote
                ? 'Android: WebNN npu may route via in-process LiteRT'
                : cortex.onnx.hardware.webnn.supported
                  ? 'navigator.ml context probed'
                  : cortex.onnx.hardware.webnn.npu.error ?? 'navigator.ml unavailable'}
            </div>
          </div>
        </div>

        {/* Active Model Table: Name | Confirmed Backend | Dtype | Speed */}
        <div
          data-testid="active-model-table"
          className="rounded bg-white border border-[#2b2633]/15 overflow-hidden"
        >
          <table className="w-full text-left font-sketch-mono text-[9px] border-collapse">
            <thead>
              <tr className="bg-[#f2ece0] text-[#5c5766] border-b border-[#2b2633]/12">
                <th className="py-1 px-1.5 font-semibold">Name</th>
                <th className="py-1 px-1.5 font-semibold">Backend</th>
                <th className="py-1 px-1.5 font-semibold">Dtype</th>
                <th className="py-1 px-1.5 font-semibold text-right">Speed</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#2b2633]/10 text-[#2b2633] tabular-nums">
              <tr>
                <td className="py-1 px-1.5 truncate max-w-[110px]">{activeEarsOpt.shortLabel}</td>
                <td className="py-1 px-1.5">
                  {cortex.onnx.ears.status === 'ready'
                    ? formatBackendLabel(cortex.onnx.ears.device)
                    : 'TS Fallback'}
                </td>
                <td className="py-1 px-1.5">{cortex.onnx.ears.dtype}</td>
                <td className="py-1 px-1.5 text-right">
                  {cortex.onnx.ears.lastLatencyMs > 0
                    ? `${cortex.onnx.ears.lastLatencyMs}ms`
                    : cortex.onnx.ears.loadTimeMs > 0
                      ? `${cortex.onnx.ears.loadTimeMs}ms`
                      : '—'}
                </td>
              </tr>
              <tr>
                <td className="py-1 px-1.5 truncate max-w-[110px]">{activeEyesOpt.shortLabel}</td>
                <td className="py-1 px-1.5">
                  {cortex.onnx.eyes.status === 'ready'
                    ? formatBackendLabel(cortex.onnx.eyes.device)
                    : 'TS Fallback'}
                </td>
                <td className="py-1 px-1.5">{cortex.onnx.eyes.dtype}</td>
                <td className="py-1 px-1.5 text-right">
                  {cortex.onnx.eyes.lastLatencyMs > 0
                    ? `${cortex.onnx.eyes.lastLatencyMs}ms`
                    : cortex.onnx.eyes.loadTimeMs > 0
                      ? `${cortex.onnx.eyes.loadTimeMs}ms`
                      : '—'}
                </td>
              </tr>
              <tr>
                <td className="py-1 px-1.5 truncate max-w-[110px]">
                  {cortex.onnx.localLlmModel === 'none'
                    ? 'Neural Voice 9.2M'
                    : activeLlmOpt.id.toUpperCase()}
                </td>
                <td className="py-1 px-1.5">
                  {cortex.onnx.localLlmModel === 'none'
                    ? 'Local JS'
                    : cortex.onnx.llm.status === 'ready'
                      ? formatBackendLabel(cortex.onnx.llm.device)
                      : 'Not Loaded'}
                </td>
                <td className="py-1 px-1.5">{cortex.onnx.llm.dtype}</td>
                <td className="py-1 px-1.5 text-right">
                  {cortex.onnx.llm.lastTokensPerSec
                    ? `${cortex.onnx.llm.lastTokensPerSec} tok/s`
                    : cortex.onnx.llm.lastLatencyMs > 0
                      ? `${cortex.onnx.llm.lastLatencyMs}ms`
                      : '—'}
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        {/* Timestamped Monospace Event Log (last 60 entries) */}
        <div
          data-testid="runtime-event-log"
          className="max-h-32 overflow-y-auto sketch-scroll rounded bg-[#fffdf9] border border-[#2b2633]/15 p-1.5 font-sketch-mono text-[8.8px] leading-snug space-y-0.5"
        >
          {cortex.onnx.runtimeLogs.length === 0 ? (
            <div className="text-[#6c6876]">No hardware events logged yet.</div>
          ) : (
            [...cortex.onnx.runtimeLogs].reverse().map((entry) => (
              <div
                key={entry.id}
                className={
                  entry.level === 'error'
                    ? 'text-[#8f3636]'
                    : entry.level === 'warn'
                      ? 'text-[#805224]'
                      : entry.level === 'ok'
                        ? 'text-[#265c3e]'
                        : 'text-[#3b3545]'
                }
              >
                {formatRuntimeLogLine(entry)}
              </div>
            ))
          )}
        </div>
      </div>

      {/* ONNX Semantic Ears (3 Tiers), Visual Eyes (3 Tiers), & Offline Voice Generator (5 Options) */}
      <div className="space-y-1.5">
        {/* Semantic Ears Row */}
        <div
          data-testid="onnx-status-ears"
          className="p-2 rounded-lg bg-white border border-[#242329]/14 space-y-1.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5 min-w-0">
              <Ear className="w-3.5 h-3.5 text-[#313466] shrink-0" />
              <span className="text-[11px] font-medium text-[#242329]">
                Semantic Ears
              </span>
              <span className="font-sketch-mono text-[9px] text-[#6c6a74] truncate">
                {activeEarsOpt.shortLabel} · {activeEarsOpt.nativeDim}→1024d (~
                {activeEarsOpt.approxSizeMb} MB)
              </span>
            </div>
            <span
              className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[9px] font-medium shrink-0 ${earsBadge.tone}`}
            >
              {earsBadge.text}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <label
              htmlFor="ears-variant-select"
              className="font-sketch-mono text-[9px] text-[#6c6a74] shrink-0"
            >
              Tier:
            </label>
            <select
              id="ears-variant-select"
              data-testid="ears-variant-select"
              value={cortex.onnx.earsVariant}
              onChange={(e) =>
                onnxSenses.setEarsVariant(e.target.value as EarsModelVariant)
              }
              className="flex-1 min-w-0 px-1.5 py-1 rounded bg-[#f8f7f3] border border-[#242329]/25 font-sketch-mono text-[10px] text-[#242329]"
            >
              {EARS_MODEL_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          {cortex.onnx.ears.status === 'downloading' && (
            <div className="space-y-0.5">
              <div className="h-1.5 w-full rounded-full bg-[#e5e2da] overflow-hidden">
                <div
                  className="h-full bg-[#313466] transition-all duration-200"
                  style={{ width: `${Math.max(4, cortex.onnx.ears.progress)}%` }}
                />
              </div>
              {cortex.onnx.ears.activeFile && (
                <div className="font-sketch-mono text-[9px] text-[#6c6a74] truncate">
                  {cortex.onnx.ears.activeFile}
                </div>
              )}
            </div>
          )}

          {cortex.onnx.ears.error && (
            <p className="font-sketch-mono text-[9px] text-[#8f3636] break-words">
              {cortex.onnx.ears.error} (instant 1024-dim pure-TS fallback active)
            </p>
          )}
        </div>

        {/* Visual Eyes Row (3 CLIP Tiers) */}
        <div
          data-testid="onnx-status-eyes"
          className="p-2 rounded-lg bg-white border border-[#242329]/14 space-y-1.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5 min-w-0">
              <Eye className="w-3.5 h-3.5 text-[#313466] shrink-0" />
              <span className="text-[11px] font-medium text-[#242329]">
                Visual Eyes
              </span>
              <span className="font-sketch-mono text-[9px] text-[#6c6a74] truncate">
                {activeEyesOpt.shortLabel} · {activeEyesOpt.nativeDim}→768d (~
                {activeEyesOpt.approxSizeMb} MB)
              </span>
            </div>
            <span
              className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[9px] font-medium shrink-0 ${eyesBadge.tone}`}
            >
              {eyesBadge.text}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <label
              htmlFor="eyes-variant-select"
              className="font-sketch-mono text-[9px] text-[#6c6a74] shrink-0"
            >
              Tier:
            </label>
            <select
              id="eyes-variant-select"
              data-testid="eyes-variant-select"
              value={cortex.onnx.eyesVariant}
              onChange={(e) =>
                onnxSenses.setEyesVariant(e.target.value as EyesModelVariant)
              }
              className="flex-1 min-w-0 px-1.5 py-1 rounded bg-[#f8f7f3] border border-[#242329]/25 font-sketch-mono text-[10px] text-[#242329]"
            >
              {EYES_MODEL_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          {cortex.onnx.eyes.status === 'downloading' && (
            <div className="space-y-0.5">
              <div className="h-1.5 w-full rounded-full bg-[#e5e2da] overflow-hidden">
                <div
                  className="h-full bg-[#313466] transition-all duration-200"
                  style={{ width: `${Math.max(4, cortex.onnx.eyes.progress)}%` }}
                />
              </div>
              {cortex.onnx.eyes.activeFile && (
                <div className="font-sketch-mono text-[9px] text-[#6c6a74] truncate">
                  {cortex.onnx.eyes.activeFile}
                </div>
              )}
            </div>
          )}

          {cortex.onnx.eyes.error && (
            <p className="font-sketch-mono text-[9px] text-[#8f3636] break-words">
              {cortex.onnx.eyes.error} (instant local visual fallback active)
            </p>
          )}
        </div>

        {/* Offline Voice Generator (ALWAYS runs WITH 9.2M Neural + Ears + Eyes) */}
        <div
          data-testid="onnx-status-local-llm"
          className="p-2 rounded-lg bg-white border border-[#242329]/14 space-y-1.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5 min-w-0">
              <MessageSquare className="w-3.5 h-3.5 text-[#313466] shrink-0" />
              <span className="text-[11px] font-medium text-[#242329]">
                Offline Voice Generator (Always runs WITH 9.2M Neural + Ears + Eyes)
              </span>
            </div>
            {cortex.onnx.localLlmModel !== 'none' && (
              <span
                className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[9px] font-medium shrink-0 ${llmBadge.tone}`}
              >
                {llmBadge.text}
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            <select
              aria-label="Select offline voice generator"
              data-testid="local-llm-select"
              value={cortex.onnx.localLlmModel}
              onChange={(e) =>
                onnxSenses.setLocalLlmModel(e.target.value as LocalLlmModelId)
              }
              className="flex-1 min-w-0 px-1.5 py-1 rounded bg-[#f8f7f3] border border-[#242329]/25 font-sketch-mono text-[10px] text-[#242329]"
            >
              {LOCAL_LLM_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
            {cortex.onnx.localLlmModel !== 'none' && (
              <button
                type="button"
                data-testid="load-local-llm-btn"
                disabled={cortex.onnx.llm.status === 'downloading'}
                onClick={() => void handleLoadLocalLlm()}
                className="px-2 py-1 rounded bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] disabled:opacity-45 font-sketch-mono text-[10px] shrink-0 cursor-pointer"
              >
                {cortex.onnx.llm.status === 'ready'
                  ? 'Loaded'
                  : cortex.onnx.llm.status === 'downloading'
                    ? `${cortex.onnx.llm.progress}%`
                    : 'Download'}
              </button>
            )}
          </div>

          <p className="font-sketch-mono text-[9px] text-[#6c6a74] leading-snug">
            {activeLlmOpt.description}
          </p>

          {cortex.onnx.llm.status === 'downloading' && (
            <div className="space-y-0.5">
              <div className="h-1.5 w-full rounded-full bg-[#e5e2da] overflow-hidden">
                <div
                  className="h-full bg-[#313466] transition-all duration-200"
                  style={{ width: `${Math.max(4, cortex.onnx.llm.progress)}%` }}
                />
              </div>
              {cortex.onnx.llm.activeFile && (
                <div className="font-sketch-mono text-[9px] text-[#6c6a74] truncate">
                  {cortex.onnx.llm.activeFile}
                </div>
              )}
            </div>
          )}

          {cortex.onnx.llm.error && (
            <p className="font-sketch-mono text-[9px] text-[#8f3636] break-words">
              {cortex.onnx.llm.error}
            </p>
          )}
        </div>
      </div>

      {/* Download / Clear ONNX Cache Controls */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
        <button
          type="button"
          data-testid="download-onnx-btn"
          disabled={
            busyDownload ||
            cortex.onnx.ears.status === 'downloading' ||
            cortex.onnx.eyes.status === 'downloading'
          }
          onClick={() => void handleDownloadAll()}
          className="py-1.5 px-2.5 rounded-lg bg-[#242329] text-[#f8f7f3] hover:bg-[#313466] disabled:opacity-45 text-[11px] font-sketch-mono flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Download className="w-3.5 h-3.5 shrink-0" />
          <span>Download &amp; Cache Senses</span>
        </button>
        <button
          type="button"
          data-testid="clear-onnx-btn"
          onClick={() => void onnxSenses.clearCachedModels()}
          className="py-1.5 px-2.5 rounded-lg ink-btn text-[11px] font-sketch-mono flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Trash2 className="w-3.5 h-3.5 shrink-0" />
          <span>Clear Cached Models</span>
        </button>
      </div>

      {/* Offline-First Routing Toggle + Escalation Confidence Threshold */}
      <div className="p-2.5 rounded-lg bg-white border border-[#242329]/14 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="text-[11px] font-medium text-[#242329]">
              Offline-First Routing
            </div>
            <div className="font-sketch-mono text-[9px] text-[#6c6a74]">
              handle commands, sketches, teaching &amp; games locally; Gemini for open chat
            </div>
          </div>
          <button
            type="button"
            role="switch"
            data-testid="toggle-offline-first-routing"
            aria-checked={offlineFirstRouting}
            onClick={() =>
              worldStore.updateSettings({
                offlineFirstRouting: !offlineFirstRouting,
              })
            }
            className={`px-2.5 py-1 rounded-md text-[10px] font-sketch-mono border border-[#242329] shrink-0 cursor-pointer ${
              offlineFirstRouting
                ? 'bg-[#2e6b4e] text-[#f8f7f3]'
                : 'bg-[#e5e2da] text-[#242329]'
            }`}
          >
            {offlineFirstRouting ? 'On' : 'Off'}
          </button>
        </div>

        <div className="space-y-0.5">
          <div className="flex items-center justify-between font-sketch-mono text-[10px]">
            <label htmlFor="ears-threshold-slider" className="text-[#43414c]">
              Escalation Confidence Threshold
            </label>
            <span className="tabular-nums font-medium text-[#242329]">
              {Math.round(threshold * 100)}%
            </span>
          </div>
          <input
            id="ears-threshold-slider"
            data-testid="ears-threshold-slider"
            type="range"
            min={0.3}
            max={0.9}
            step={0.02}
            value={threshold}
            onChange={(e) =>
              worldStore.updateSettings({
                earsEscalationThreshold: Number(e.target.value),
              })
            }
            className="w-full accent-[#313466]"
          />
        </div>
      </div>

      {/* Compact Live Summary Cards for Local Brains */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
        {/* 1. Embodied Motor MoE */}
        <div
          data-testid="brain-card-moe"
          className="p-2 rounded-lg bg-white border border-[#242329]/14 space-y-0.5"
        >
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-[#242329]">
              1. Motor MoE (60 FPS)
            </span>
            <span className="font-sketch-mono text-[9px] text-[#6c6a74] tabular-nums">
              {fmtParams(cortex.motorParamCount)}
            </span>
          </div>
          <div className="font-sketch-mono text-[10px] text-[#313466]">
            {topExpert.shortName} ({Math.round((moe.expertWeights[topExpertIdx] ?? 0) * 100)}%) ·{' '}
            {moe.dominantEmotion.replace('_', ' ')}
          </div>
        </div>

        {/* 2. Semantic Ears & Episodic Preferences */}
        <div
          data-testid="brain-card-ears"
          className="p-2 rounded-lg bg-white border border-[#242329]/14 space-y-1"
        >
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-[#242329]">
              2. Semantic &amp; Episodic
            </span>
            <span className="font-sketch-mono text-[9px] text-[#6c6a74] tabular-nums">
              {fmtParams(cortex.semanticEarsParamCount + cortex.episodicMemoryParamCount)}
            </span>
          </div>
          <div className="flex items-center justify-between font-sketch-mono text-[10px] text-[#43414c]">
            <span>
              {cortex.earsLearnedSlangCount} slang · {cortex.worldMemoriesCount} world facts
            </span>
            {cortex.earsLearnedSlangCount > 0 && (
              <button
                type="button"
                onClick={() => setShowSlangList((v) => !v)}
                className="underline text-[#313466] cursor-pointer"
              >
                {showSlangList ? 'hide' : 'view'}
              </button>
            )}
          </div>
          {cortex.episodicLikedTopics.length > 0 && (
            <div className="font-sketch-mono text-[9px] text-[#265c3e] truncate">
              likes: {cortex.episodicLikedTopics.map((t) => t.topic).join(', ')}
            </div>
          )}
          {showSlangList && cortex.earsLearnedSlang.length > 0 && (
            <div className="pt-1 border-t border-[#242329]/10 space-y-1 max-h-24 overflow-y-auto">
              {cortex.earsLearnedSlang.map((p) => (
                <div
                  key={p.id}
                  className="flex items-center justify-between gap-1 font-sketch-mono text-[9px]"
                >
                  <span className="truncate text-[#242329]">
                    “{p.phrase}” → {EARS_INTENT_LABELS[p.intent]}
                  </span>
                  <button
                    type="button"
                    aria-label={`Delete slang ${p.phrase}`}
                    onClick={() => miCortexRuntime.removeLearnedSlang(p.id)}
                    className="text-[#8f3636] hover:underline shrink-0 cursor-pointer"
                  >
                    ×
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* 3. Neural Eyes + User-Taught Doodles Gallery */}
        <div
          data-testid="brain-card-vision"
          className="p-2 rounded-lg bg-white border border-[#242329]/14 space-y-1.5 sm:col-span-2"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <span className="text-[11px] font-semibold text-[#242329]">
                3. CLIP Vision &amp; World-Cognitive
              </span>
              <span className="font-sketch-mono text-[9px] text-[#6c6a74]">
                {cortex.visionConceptCount} concepts · {cortex.visionTaughtDoodles.length} user-taught
              </span>
            </div>
            <button
              type="button"
              onClick={() => miCortexRuntime.retrainVisionFromPrototypes()}
              className="px-1.5 py-0.5 rounded bg-[#f5f3ed] border border-[#242329]/20 font-sketch-mono text-[9px] text-[#242329] hover:bg-[#e5e2da] inline-flex items-center gap-1 cursor-pointer"
            >
              <RefreshCw className="w-2.5 h-2.5" />
              <span>Retrain</span>
            </button>
          </div>

          {cortex.visionTaughtDoodles.length === 0 ? (
            <div className="font-sketch-mono text-[9px] text-[#6c6a74]">
              draw anything &amp; use the permanent Teach Mi bar (or Notes → Taught) to grow Mi&apos;s personal memory!
            </div>
          ) : (
            <div className="flex flex-wrap gap-1.5">
              {cortex.visionTaughtDoodles.map((d) => (
                <div
                  key={d.id}
                  className="flex items-center gap-1.5 px-1.5 py-1 rounded-md bg-[#f8f7f3] border border-[#242329]/18"
                >
                  {d.thumbnailDataUrl && (
                    <img
                      src={d.thumbnailDataUrl}
                      alt={d.label}
                      className="w-6 h-6 rounded border border-[#242329]/20 object-contain bg-white"
                    />
                  )}
                  <span className="font-sketch-mono text-[10px] text-[#242329]">
                    {d.label}
                  </span>
                  <button
                    type="button"
                    aria-label={`Delete taught doodle ${d.label}`}
                    onClick={() => miCortexRuntime.deleteTaughtDoodle(d.id)}
                    className="text-[#8f3636] hover:bg-[#faecea] rounded px-1 font-sketch-mono text-[10px] cursor-pointer"
                  >
                    ×
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* 4. Sketch Hand */}
        <div
          data-testid="brain-card-sketch"
          className="sm:col-span-2 p-2 rounded-lg bg-white border border-[#242329]/14 space-y-1.5"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold text-[#242329] flex items-center gap-1">
              <PenTool className="w-3 h-3 text-[#313466]" />
              <span>4. Sketch Hand (25+ Shapes + Taught)</span>
            </span>
            <span className="font-sketch-mono text-[9px] text-[#6c6a74] tabular-nums whitespace-nowrap">
              {(cortex.sketchParamCount / 1000).toFixed(1)}k w
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <select
              aria-label="Choose doodle concept for Mi to sketch"
              data-testid="sketch-concept-select"
              value={selectedSketch}
              onChange={(e) => setSelectedSketch(e.target.value)}
              className="flex-1 min-w-0 px-2 py-1 rounded bg-[#f8f7f3] border border-[#242329]/25 font-sketch-mono text-[10px] text-[#242329]"
            >
              {cortex.sketchConcepts.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
            <button
              type="button"
              data-testid="ask-mi-sketch-now-btn"
              onClick={handleAskSketchNow}
              className="px-2.5 py-1 rounded bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] font-sketch-mono text-[10px] whitespace-nowrap cursor-pointer shrink-0"
            >
              Ask Mi to Sketch Now
            </button>
          </div>
        </div>

        {/* 5. Game Brain */}
        <div
          data-testid="brain-card-game"
          className="sm:col-span-2 p-2 rounded-lg bg-white border border-[#242329]/14 space-y-1.5"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold text-[#242329] flex items-center gap-1">
              <Grid3X3 className="w-3 h-3 text-[#313466]" />
              <span>5. Game Brain</span>
            </span>
            <span className="font-sketch-mono text-[9px] text-[#6c6a74] tabular-nums whitespace-nowrap">
              W {cortex.gameStats.wins} · L {cortex.gameStats.losses} · D {cortex.gameStats.draws}
            </span>
          </div>

          <div className="flex items-center gap-2.5">
            <div
              data-testid="game-policy-heatmap-3x3"
              aria-label="Live 3x3 Tic-Tac-Toe neural policy heatmap"
              className="grid grid-cols-3 gap-0.5 p-1 rounded bg-[#f5f3ed] border border-[#242329]/20 shrink-0"
            >
              {cortex.gamePolicyHeatmap.map((p, idx) => {
                const alpha = Math.max(0.08, Math.min(1, p * 2.4));
                return (
                  <div
                    key={idx}
                    title={`Cell ${idx + 1}: ${Math.round(p * 100)}%`}
                    className="w-6 h-5 rounded-[3px] flex items-center justify-center font-sketch-mono text-[8px] tabular-nums border border-[#242329]/15"
                    style={{
                      backgroundColor: `rgba(49, 52, 102, ${alpha.toFixed(2)})`,
                      color: alpha > 0.48 ? '#ffffff' : '#242329',
                    }}
                  >
                    {Math.round(p * 100)}
                  </div>
                );
              })}
            </div>

            <div className="min-w-0 font-sketch-mono text-[9px] text-[#43414c] space-y-0.5">
              <div>{(cortex.gameParamCount / 1000).toFixed(1)}k policy+value w</div>
              <div>
                fair-play: {Math.round(cortex.gameStats.ruleAbidingScore * 100)}%
              </div>
              <div>{cortex.gameStats.learningUpdates} TD updates</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
