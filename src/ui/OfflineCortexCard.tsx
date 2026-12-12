import { useEffect, useState } from 'react';
import {
  ArrowRight,
  Check,
  Copy,
  Cpu,
  Download,
  Ear,
  Eye,
  Grid3X3,
  HardDrive,
  Layers,
  MessageSquare,
  PenTool,
  RefreshCw,
  Terminal,
  X,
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
  QUANTIZATION_META,
  UNIFIED_ALLOWED_DTYPES,
  UNIFIED_EMBEDDING_MODEL_ID,
  type ComputeBackendPref,
  type EarsModelVariant,
  type EyesModelVariant,
  type LocalLlmModelId,
  type OnnxSenseState,
  type QuantizationDtype,
  type SensesMode,
  type UnifiedBackendPref,
} from '../brain/onnxSenses';
import { useWorldStore, worldStore } from '../store/worldStore';
import {
  formatGgufProgress,
  formatGgufSize,
  miNativeLlm,
  NATIVE_GGUF_MODELS,
  useNativeLlmSnapshot,
} from '../brain/miNativeLlm';
import {
  miNativeSenses,
  NATIVE_SENSES_APPROX_TOTAL_MB,
  NATIVE_SENSES_FILES,
  useNativeSensesSnapshot,
} from '../brain/miNativeSenses';

function formatSenseBadge(
  sense: OnnxSenseState,
  nowMs: number,
): {
  text: string;
  tone: string;
} {
  if (sense.status === 'ready') {
    const dev = formatBackendLabel(sense.device);
    const ms = sense.lastLatencyMs > 0 ? ` · ${sense.lastLatencyMs}ms` : '';
    return {
      text: `Active in Memory · ${dev} · ${sense.dtype}${ms}`,
      tone: 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/30',
    };
  }
  if (sense.status === 'compiling') {
    const secs = sense.compileStartedAt
      ? Math.max(0, Math.floor((nowMs - sense.compileStartedAt) / 1000))
      : 0;
    return {
      text: `Compiling / Initializing (${secs}s)...`,
      tone: 'bg-[#f4ecfa] text-[#5a2f52] border-[#5a2f52]/30',
    };
  }
  if (sense.status === 'cached_on_disk') {
    const mb = sense.cachedSizeMb > 0 ? ` · ${sense.cachedSizeMb.toFixed(1)} MB` : '';
    return {
      text: `Cached on Disk${mb}`,
      tone: 'bg-[#e8f0fa] text-[#264b7a] border-[#264b7a]/30',
    };
  }
  if (sense.status === 'loading_cache') {
    return {
      text: 'Loading from local cache...',
      tone: 'bg-[#e8f0fa] text-[#264b7a] border-[#264b7a]/30',
    };
  }
  if (sense.status === 'downloading') {
    return {
      text: `Downloading ${Math.min(99, Math.round(sense.progress))}%`,
      tone: 'bg-[#eef1fa] text-[#313466] border-[#313466]/30',
    };
  }
  if (sense.status === 'error') {
    return {
      text: 'Offline Fallback',
      tone: 'bg-[#faecea] text-[#8f3636] border-[#8f3636]/30',
    };
  }
  if (sense.isPartialCache) {
    return {
      text: `Partial · ${sense.cachedSizeMb.toFixed(1)} MB`,
      tone: 'bg-[#fbf1df] text-[#805224] border-[#805224]/30',
    };
  }
  return {
    text: 'Not Downloaded',
    tone: 'bg-[#f4f2ec] text-[#5e5c66] border-[#242329]/20',
  };
}

function formatTableBackend(sense: OnnxSenseState, fallbackText: string): string {
  if (sense.status === 'ready') return formatBackendLabel(sense.device);
  if (sense.status === 'compiling') return 'Compiling...';
  if (sense.status === 'cached_on_disk') return 'Cached on Disk';
  if (sense.status === 'loading_cache') return 'Loading Cache';
  if (sense.status === 'downloading') return 'Downloading';
  return fallbackText;
}

function formatBytesMb(bytes: number): string {
  return (bytes / (1024 * 1024)).toFixed(1);
}

function fmtParams(n: number): string {
  if (n >= 1_000_000) return `~${(n / 1_000_000).toFixed(2)}M`;
  return `~${Math.round(n / 1_000)}K`;
}

function SenseProgressBar({
  sense,
  nowMs,
}: {
  sense: OnnxSenseState;
  nowMs: number;
}) {
  if (
    sense.status !== 'downloading' &&
    sense.status !== 'loading_cache' &&
    sense.status !== 'compiling'
  ) {
    return null;
  }
  const isCacheLoad = sense.status === 'loading_cache';
  const isCompiling = sense.status === 'compiling';
  const pct = isCompiling
    ? 100
    : Math.max(4, Math.min(99, Math.round(sense.progress)));
  const hasByteTotals = !isCacheLoad && !isCompiling && sense.totalBytes > 0;
  const compileSecs =
    isCompiling && sense.compileStartedAt
      ? Math.max(0, Math.floor((nowMs - sense.compileStartedAt) / 1000))
      : 0;

  return (
    <div className="space-y-0.5">
      <div className="h-1.5 w-full rounded-full bg-[#e5e2da] overflow-hidden">
        <div
          className={`h-full transition-all duration-200 ${
            isCompiling
              ? 'bg-[#5a2f52] animate-pulse'
              : isCacheLoad
                ? 'bg-[#264b7a]'
                : 'bg-[#313466]'
          }`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <div className="flex items-center justify-between gap-2 font-sketch-mono text-[9px] text-[#5c5766]">
        <span className="truncate" title={sense.activeFile || undefined}>
          {isCompiling
            ? `Compiling / Initializing (${compileSecs}s)...`
            : isCacheLoad
              ? 'Loading from local cache...'
              : hasByteTotals && sense.activeFile
                ? `${sense.activeFile} · ${formatBytesMb(sense.loadedBytes)} / ${formatBytesMb(sense.totalBytes)} MB (${pct}%)`
                : sense.activeFile || 'Downloading model weights...'}
        </span>
        <span className="tabular-nums shrink-0">
          {isCompiling
            ? `${compileSecs}s`
            : isCacheLoad
              ? `${pct}%`
              : hasByteTotals && !sense.activeFile
                ? `${formatBytesMb(sense.loadedBytes)} / ${formatBytesMb(sense.totalBytes)} MB (${pct}%)`
                : `${pct}%`}
        </span>
      </div>
    </div>
  );
}

function SenseActionButton({
  sense,
  testId,
  onLoad,
  onUnload,
  onCancel,
}: {
  sense: OnnxSenseState;
  testId: string;
  onLoad: () => void;
  onUnload: () => void;
  onCancel: () => void;
}) {
  if (sense.status === 'ready') {
    return (
      <button
        type="button"
        data-testid={testId}
        onClick={onUnload}
        className="px-2 py-1 rounded bg-[#f4f2ec] border border-[#242329]/25 text-[#242329] hover:bg-[#e5e2da] font-sketch-mono text-[10px] shrink-0 cursor-pointer"
      >
        Unload
      </button>
    );
  }
  if (
    sense.status === 'downloading' ||
    sense.status === 'compiling' ||
    sense.status === 'loading_cache'
  ) {
    return (
      <button
        type="button"
        data-testid={testId}
        onClick={onCancel}
        className="px-2 py-1 rounded bg-[#faecea] border border-[#8f3636]/35 text-[#8f3636] hover:bg-[#f4dad6] font-sketch-mono text-[10px] inline-flex items-center gap-1 shrink-0 cursor-pointer"
      >
        <X className="w-2.5 h-2.5" />
        <span>Cancel</span>
      </button>
    );
  }
  if (sense.status === 'cached_on_disk') {
    return (
      <button
        type="button"
        data-testid={testId}
        onClick={onLoad}
        className="px-2 py-1 rounded bg-[#264b7a] text-[#f8f7f3] hover:bg-[#1e3c63] font-sketch-mono text-[10px] shrink-0 cursor-pointer"
      >
        Load from Cache
      </button>
    );
  }
  return (
    <button
      type="button"
      data-testid={testId}
      onClick={onLoad}
      className="px-2 py-1 rounded bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] font-sketch-mono text-[10px] shrink-0 cursor-pointer"
    >
      Download
    </button>
  );
}

function QuantizationSelectorRow({
  id,
  testId,
  sense,
  onSelectDtype,
}: {
  id: string;
  testId: string;
  sense: OnnxSenseState;
  onSelectDtype: (dtype: QuantizationDtype) => void;
}) {
  const isBusy =
    sense.status === 'downloading' ||
    sense.status === 'compiling' ||
    sense.status === 'loading_cache';
  const meta = QUANTIZATION_META[sense.selectedDtype];

  return (
    <div className="space-y-1">
      <div className="flex items-center gap-1.5">
        <label
          htmlFor={id}
          className="font-sketch-mono text-[9px] text-[#6c6a74] shrink-0"
        >
          Quant:
        </label>
        <select
          id={id}
          data-testid={testId}
          disabled={isBusy}
          value={sense.selectedDtype}
          onChange={(e) => onSelectDtype(e.target.value as QuantizationDtype)}
          className="flex-1 min-w-0 px-1.5 py-1 rounded bg-[#f8f7f3] border border-[#242329]/22 font-sketch-mono text-[9.5px] text-[#242329] disabled:opacity-50"
        >
          {sense.availableDtypes.map((d) => {
            const optMeta = QUANTIZATION_META[d];
            const isCached = sense.cachedDtypes.includes(d) && !sense.isPartialCache;
            return (
              <option key={d} value={d}>
                {optMeta.label}
                {isCached ? ' · Cached on Disk' : ''}
              </option>
            );
          })}
        </select>
      </div>
      <p className="font-sketch-mono text-[8.8px] text-[#6c6a74] leading-snug">
        {meta.description}
      </p>
    </div>
  );
}

/**
 * Flagship Mobile Brain Edition Dashboard inside Settings -> Mind -> Overview:
 * - Compute Backend selector (Auto WebGPU->WASM, WebGPU Only, WASM CPU, WebNN)
 * - ~9.3M+ 4-Tier Custom Trainable Neural Brain live status (Tier A Motor, B1 Semantic, B2 World-Cog, B3 Episodic)
 * - 3-Tier Semantic Ears, 3-Tier Visual Eyes, 5-Option Offline Voice Generator with honest 3-state cache lifecycle
 * - Expandable "Manage Downloaded Models" storage panel inspecting real `transformers-cache`
 */
export function OfflineCortexCard({
  onOpenFilesTab,
}: { onOpenFilesTab?: () => void } = {}) {
  const moe = useBrainSnapshot();
  const cortex = useCortexSnapshot();
  const nativeLlm = useNativeLlmSnapshot();
  const nativeSenses = useNativeSensesSnapshot();
  const offlineFirstRouting = useWorldStore((s) => s.settings.offlineFirstRouting);
  const threshold = useWorldStore((s) => s.settings.earsEscalationThreshold);

  const [selectedSketch, setSelectedSketch] = useState<string>('heart');
  const [busyDownload, setBusyDownload] = useState(false);
  const [showSlangList, setShowSlangList] = useState(false);
  const [copiedLog, setCopiedLog] = useState(false);
  const [reprobing, setReprobing] = useState(false);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [liveProgress, setLiveProgress] = useState(() => onnxSenses.getProgressSnapshot());

  // Isolate rapid download/compile progress ticks inside Settings so top-level App & 3D world never re-render
  useEffect(() => {
    setLiveProgress(onnxSenses.getProgressSnapshot());
    return onnxSenses.subscribeProgress(() => {
      setLiveProgress(onnxSenses.getProgressSnapshot());
    });
  }, []);

  const earsSense: OnnxSenseState = { ...cortex.onnx.ears, ...liveProgress.ears };
  const eyesSense: OnnxSenseState = { ...cortex.onnx.eyes, ...liveProgress.eyes };
  const unifiedSense: OnnxSenseState = { ...cortex.onnx.unified, ...liveProgress.unified };
  const llmSense: OnnxSenseState = { ...cortex.onnx.llm, ...liveProgress.llm };

  // Tick 1s elapsed timer ONLY while any model is actively in the Compiling / Initializing stage
  const anyCompiling =
    earsSense.status === 'compiling' ||
    eyesSense.status === 'compiling' ||
    unifiedSense.status === 'compiling' ||
    llmSense.status === 'compiling';

  useEffect(() => {
    if (!anyCompiling) return;
    setNowMs(Date.now());
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [anyCompiling]);

  const earsBadge = formatSenseBadge(earsSense, nowMs);
  const eyesBadge = formatSenseBadge(eyesSense, nowMs);
  const unifiedBadge =
    nativeSenses.status === 'ready'
      ? {
          text: `Active · Native Sidecar (:${nativeSenses.port})${nativeSenses.lastLatencyMs > 0 ? ` · ${nativeSenses.lastLatencyMs}ms` : ''}`,
          tone: 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/30',
        }
      : formatSenseBadge(unifiedSense, nowMs);
  const llmBadge = formatSenseBadge(llmSense, nowMs);
  const cacheReport = cortex.onnx.cacheReport;
  const isUnifiedMode = cortex.onnx.sensesMode === 'unified';
  const isUnifiedActive = nativeSenses.status === 'ready' || unifiedSense.status === 'ready';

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

  const sensesBusy =
    busyDownload ||
    earsSense.status === 'downloading' ||
    earsSense.status === 'loading_cache' ||
    earsSense.status === 'compiling' ||
    eyesSense.status === 'downloading' ||
    eyesSense.status === 'loading_cache' ||
    eyesSense.status === 'compiling' ||
    unifiedSense.status === 'downloading' ||
    unifiedSense.status === 'loading_cache' ||
    unifiedSense.status === 'compiling';

  const bothSensesReady = isUnifiedMode
    ? unifiedSense.status === 'ready'
    : earsSense.status === 'ready' && eyesSense.status === 'ready';

  const bothSensesOnDiskOrReady = isUnifiedMode
    ? unifiedSense.status === 'cached_on_disk' || unifiedSense.status === 'ready'
    : (earsSense.status === 'cached_on_disk' || earsSense.status === 'ready') &&
      (eyesSense.status === 'cached_on_disk' || eyesSense.status === 'ready');

  const handleDownloadOrLoadAll = async () => {
    setBusyDownload(true);
    try {
      if (isUnifiedMode) {
        await onnxSenses.loadUnifiedSenses();
      } else {
        await onnxSenses.downloadAndCacheAll();
      }
    } finally {
      setBusyDownload(false);
    }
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

      {/* Compute Backend Selector */}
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

      {/* Dedicated Runtime & Hardware Log Card */}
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
            <div
              className="text-[#5c5766] truncate"
              title={
                cortex.onnx.hardware.webgpu.adapterName ||
                cortex.onnx.hardware.webgpu.error ||
                ''
              }
            >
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
              {isUnifiedActive || isUnifiedMode ? (
                <tr>
                  <td className="py-1 px-1.5 truncate max-w-[120px]">
                    EmbeddingGemma 2 (768d)
                  </td>
                  <td className="py-1 px-1.5">
                    {formatTableBackend(cortex.onnx.unified, 'TS Fallback')}
                  </td>
                  <td data-testid="table-unified-dtype" className="py-1 px-1.5">
                    {cortex.onnx.unified.status === 'ready'
                      ? cortex.onnx.unified.dtype
                      : cortex.onnx.unified.selectedDtype}
                  </td>
                  <td className="py-1 px-1.5 text-right">
                    {cortex.onnx.unified.lastLatencyMs > 0
                      ? `${cortex.onnx.unified.lastLatencyMs}ms`
                      : cortex.onnx.unified.loadTimeMs > 0
                        ? `${cortex.onnx.unified.loadTimeMs}ms`
                        : '—'}
                  </td>
                </tr>
              ) : (
                <>
                  <tr>
                    <td className="py-1 px-1.5 truncate max-w-[110px]">
                      {activeEarsOpt.shortLabel}
                    </td>
                    <td className="py-1 px-1.5">
                      {formatTableBackend(cortex.onnx.ears, 'TS Fallback')}
                    </td>
                    <td data-testid="table-ears-dtype" className="py-1 px-1.5">
                      {cortex.onnx.ears.status === 'ready'
                        ? cortex.onnx.ears.dtype
                        : cortex.onnx.ears.selectedDtype}
                    </td>
                    <td className="py-1 px-1.5 text-right">
                      {cortex.onnx.ears.lastLatencyMs > 0
                        ? `${cortex.onnx.ears.lastLatencyMs}ms`
                        : cortex.onnx.ears.loadTimeMs > 0
                          ? `${cortex.onnx.ears.loadTimeMs}ms`
                          : '—'}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-1 px-1.5 truncate max-w-[110px]">
                      {activeEyesOpt.shortLabel}
                    </td>
                    <td className="py-1 px-1.5">
                      {formatTableBackend(cortex.onnx.eyes, 'TS Fallback')}
                    </td>
                    <td data-testid="table-eyes-dtype" className="py-1 px-1.5">
                      {cortex.onnx.eyes.status === 'ready'
                        ? cortex.onnx.eyes.dtype
                        : cortex.onnx.eyes.selectedDtype}
                    </td>
                    <td className="py-1 px-1.5 text-right">
                      {cortex.onnx.eyes.lastLatencyMs > 0
                        ? `${cortex.onnx.eyes.lastLatencyMs}ms`
                        : cortex.onnx.eyes.loadTimeMs > 0
                          ? `${cortex.onnx.eyes.loadTimeMs}ms`
                          : '—'}
                    </td>
                  </tr>
                </>
              )}
              <tr>
                <td className="py-1 px-1.5 truncate max-w-[110px]">
                  {nativeLlm.activeModelLabel
                    ? nativeLlm.activeModelLabel
                    : cortex.onnx.localLlmModel === 'none'
                      ? 'Neural Voice 9.2M'
                      : activeLlmOpt.shortLabel}
                </td>
                <td className="py-1 px-1.5">
                  {nativeLlm.activeModelLabel
                    ? 'C++ llama.cpp'
                    : cortex.onnx.localLlmModel === 'none'
                      ? 'Local JS'
                      : formatTableBackend(cortex.onnx.llm, 'Not Loaded')}
                </td>
                <td data-testid="table-llm-dtype" className="py-1 px-1.5">
                  {nativeLlm.activeModelLabel
                    ? 'GGUF'
                    : cortex.onnx.localLlmModel === 'none'
                      ? 'fp32'
                      : cortex.onnx.llm.status === 'ready'
                        ? cortex.onnx.llm.dtype
                        : cortex.onnx.llm.selectedDtype}
                </td>
                <td className="py-1 px-1.5 text-right">
                  {nativeLlm.activeModelLabel
                    ? nativeLlm.lastTokensPerSec
                      ? `${nativeLlm.lastTokensPerSec} tok/s`
                      : nativeLlm.lastLatencyMs > 0
                        ? `${nativeLlm.lastLatencyMs}ms`
                        : '—'
                    : cortex.onnx.llm.lastTokensPerSec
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

      {/* Unified Multimodal Senses Mode (EmbeddingGemma 2 · Text + Vision) & Classic Senses */}
      <div className="space-y-1.5">
        {/* Senses Architecture Toggle + Unified EmbeddingGemma 2 Card */}
        <div
          data-testid="onnx-status-unified"
          className={`p-2 rounded-lg border space-y-1.5 ${
            isUnifiedMode || isUnifiedActive
              ? 'bg-[#faf6ef] border-[#313466]/45'
              : 'bg-white border-[#242329]/16'
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5 min-w-0">
              <Layers className="w-3.5 h-3.5 text-[#5a2f52] shrink-0" />
              <span className="text-[11px] font-semibold text-[#242329]">
                Unified Senses · EmbeddingGemma 2
              </span>
            </div>
            <span
              data-testid="unified-status-badge"
              className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[9px] font-medium shrink-0 ${unifiedBadge.tone}`}
            >
              {unifiedBadge.text}
            </span>
          </div>

          {/* Mode Toggle: Classic (BGE + CLIP) vs Unified (EmbeddingGemma 2) */}
          <div
            role="group"
            aria-label="Senses architecture mode"
            className="grid grid-cols-2 gap-1 p-0.5 rounded-md bg-[#f1ede4] border border-[#242329]/15"
          >
            {(
              [
                ['classic', 'Classic · BGE + CLIP'],
                ['unified', 'Unified · EmbeddingGemma 2'],
              ] as Array<[SensesMode, string]>
            ).map(([mode, label]) => {
              const selected = cortex.onnx.sensesMode === mode;
              return (
                <button
                  key={mode}
                  type="button"
                  data-testid={`senses-mode-${mode}`}
                  aria-pressed={selected}
                  onClick={() => onnxSenses.setSensesMode(mode)}
                  className={`py-1 px-1.5 rounded font-sketch-mono text-[9.5px] font-medium cursor-pointer transition-colors ${
                    selected
                      ? 'bg-[#2b2633] text-[#faf6ef]'
                      : 'text-[#3b3545] hover:bg-white'
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </div>

          <p className="font-sketch-mono text-[8.8px] text-[#5c5766] leading-snug">
            Shared 768-dim Text + Vision space — lets Mi recall diary entries, mailbox notes &amp;
            taught facts directly from what she sees. Audio encoder is skipped (0 MB). Activating
            Unified Senses automatically frees standalone BGE/CLIP memory.
          </p>

          {/* Native Android APK Sidecar: EmbeddingGemma 2 GGUF + Vision mmproj (127.0.0.1:18082) */}
          <div
            data-testid="native-apk-senses-card"
            className="p-2 rounded-md bg-white border border-[#313466]/24 space-y-1.5"
          >
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <div className="flex items-center gap-1.5 min-w-0">
                <Cpu className="w-3 h-3 text-[#5a2f52] shrink-0" />
                <span className="text-[10.5px] font-semibold text-[#242329]">
                  Native APK Unified Senses · llama.cpp (:{nativeSenses.port})
                </span>
              </div>
              <span
                data-testid="native-senses-status-badge"
                className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[8.5px] font-medium shrink-0 ${
                  nativeSenses.status === 'ready'
                    ? 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/30'
                    : nativeSenses.status === 'on_disk'
                      ? 'bg-[#e8f0fa] text-[#264b7a] border-[#264b7a]/30'
                      : nativeSenses.status === 'downloading' || nativeSenses.status === 'loading'
                        ? 'bg-[#f4ecfa] text-[#5a2f52] border-[#5a2f52]/30'
                        : 'bg-[#f4f2ec] text-[#5e5c66] border-[#242329]/20'
                }`}
              >
                {nativeSenses.status === 'ready'
                  ? `Active · Native 768d${nativeSenses.lastLatencyMs > 0 ? ` · ${nativeSenses.lastLatencyMs}ms` : ''}`
                  : nativeSenses.status === 'on_disk'
                    ? `On Disk · ${formatGgufSize(nativeSenses.totalDiskBytes)}`
                    : nativeSenses.status === 'downloading'
                      ? `Downloading ${nativeSenses.progressPercent}%`
                      : nativeSenses.status === 'loading'
                        ? 'Starting Sidecar...'
                        : nativeSenses.isNativePlatform
                          ? `Ready to Download (~${NATIVE_SENSES_APPROX_TOTAL_MB} MB)`
                          : 'Android APK Only · Web uses ONNX below'}
              </span>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="font-sketch-mono text-[8.5px] text-[#5c5766] leading-snug min-w-0 flex-1">
                {NATIVE_SENSES_FILES[0].filename} (~310 MB) + {NATIVE_SENSES_FILES[1].filename} (~109 MB) ·
                100% outside WebView (zero Adreno lag, zero audio).
              </div>
              <div className="shrink-0 flex items-center gap-1">
                {nativeSenses.status === 'ready' ? (
                  <button
                    type="button"
                    data-testid="native-senses-unload"
                    onClick={() => void miNativeSenses.unload()}
                    className="px-2 py-1 rounded bg-[#f4f2ec] border border-[#242329]/25 text-[#242329] hover:bg-[#e5e2da] font-sketch-mono text-[9px] cursor-pointer"
                  >
                    Unload
                  </button>
                ) : nativeSenses.status === 'on_disk' || nativeSenses.allFilesOnDisk ? (
                  <>
                    <button
                      type="button"
                      data-testid="native-senses-load"
                      disabled={!nativeSenses.isNativePlatform || nativeSenses.status === 'loading'}
                      onClick={() => void miNativeSenses.load()}
                      className="px-2 py-1 rounded bg-[#264b7a] text-[#f8f7f3] hover:bg-[#1e3c63] disabled:opacity-45 font-sketch-mono text-[9px] cursor-pointer"
                    >
                      Load Native
                    </button>
                    <button
                      type="button"
                      data-testid="native-senses-delete"
                      disabled={!nativeSenses.isNativePlatform || nativeSenses.status === 'loading'}
                      onClick={() => void miNativeSenses.deleteAllFiles()}
                      className="px-1.5 py-1 rounded bg-[#faecea] border border-[#8f3636]/30 text-[#8f3636] hover:bg-[#f4dad6] disabled:opacity-45 font-sketch-mono text-[9px] cursor-pointer"
                    >
                      Delete
                    </button>
                  </>
                ) : nativeSenses.status === 'downloading' ? (
                  <span className="px-2 py-1 rounded bg-[#eef1fa] border border-[#313466]/25 text-[#313466] font-sketch-mono text-[9px] tabular-nums">
                    {nativeSenses.progressPercent}%
                  </span>
                ) : nativeSenses.status === 'loading' ? (
                  <span className="px-2 py-1 rounded bg-[#f4ecfa] border border-[#5a2f52]/25 text-[#5a2f52] font-sketch-mono text-[9px]">
                    Starting...
                  </span>
                ) : (
                  <button
                    type="button"
                    data-testid="native-senses-download"
                    disabled={!nativeSenses.isNativePlatform}
                    title={
                      nativeSenses.isNativePlatform
                        ? 'Download EmbeddingGemma 2 GGUF + Vision mmproj directly to disk'
                        : 'Available inside Android APK build'
                    }
                    onClick={() => void miNativeSenses.downloadFiles()}
                    className="px-2 py-1 rounded bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] disabled:opacity-40 font-sketch-mono text-[9px] cursor-pointer disabled:cursor-not-allowed"
                  >
                    Download (~{NATIVE_SENSES_APPROX_TOTAL_MB} MB)
                  </button>
                )}
              </div>
            </div>

            {nativeSenses.status === 'downloading' && (
              <div className="space-y-0.5 pt-0.5">
                <div className="h-1.5 w-full rounded-full bg-[#e5e2da] overflow-hidden">
                  <div
                    className="h-full bg-[#5a2f52] transition-all duration-200"
                    style={{ width: `${Math.max(2, nativeSenses.progressPercent)}%` }}
                  />
                </div>
                <div className="flex items-center justify-between font-sketch-mono text-[8.5px] text-[#5c5766] tabular-nums">
                  <span className="truncate">{nativeSenses.activeFile || 'EmbeddingGemma 2'}</span>
                  <span className="shrink-0">
                    {formatGgufProgress(nativeSenses.downloadedBytes, nativeSenses.totalBytes).label}
                  </span>
                </div>
              </div>
            )}

            {nativeSenses.lastError && (
              <p className="font-sketch-mono text-[8.5px] text-[#8f3636] break-words">
                {nativeSenses.lastError}
              </p>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            <label
              htmlFor="unified-dtype-select"
              className="font-sketch-mono text-[9px] text-[#6c6a74] shrink-0"
            >
              Quant:
            </label>
            <select
              id="unified-dtype-select"
              data-testid="unified-dtype-select"
              disabled={
                unifiedSense.status === 'downloading' ||
                unifiedSense.status === 'compiling' ||
                unifiedSense.status === 'loading_cache'
              }
              value={unifiedSense.selectedDtype}
              onChange={(e) =>
                onnxSenses.setUnifiedDtype(e.target.value as QuantizationDtype)
              }
              className="flex-1 min-w-0 px-1.5 py-1 rounded bg-[#f8f7f3] border border-[#242329]/22 font-sketch-mono text-[9.5px] text-[#242329] disabled:opacity-50"
            >
              {UNIFIED_ALLOWED_DTYPES.map((d) => {
                const isCached =
                  unifiedSense.cachedDtypes.includes(d) &&
                  !unifiedSense.isPartialCache;
                const label =
                  d === 'q4'
                    ? 'q4 (~284 MB · Recommended & Fastest)'
                    : 'q8 (~520 MB · High Precision)';
                return (
                  <option key={d} value={d}>
                    {label}
                    {isCached ? ' · Cached on Disk' : ''}
                  </option>
                );
              })}
            </select>
            <SenseActionButton
              sense={unifiedSense}
              testId="unified-action-btn"
              onLoad={() => void onnxSenses.loadUnifiedSenses()}
              onUnload={() => void onnxSenses.unloadUnifiedSenses()}
              onCancel={() => onnxSenses.cancelActiveLoad('unified')}
            />
          </div>

          <div className="space-y-1">
            <div className="flex items-center justify-between gap-1.5">
              <span className="font-sketch-mono text-[9px] text-[#6c6a74]">
                Backend:
              </span>
              <span className="font-sketch-mono text-[8.5px] text-[#5c5766]">
                {cortex.onnx.unifiedBackend === 'wasm'
                  ? 'Adreno-free · Smooth 60 FPS'
                  : 'Runs on WebGPU · Fastest Glance'}
              </span>
            </div>
            <div
              role="group"
              aria-label="EmbeddingGemma 2 compute backend"
              className="grid grid-cols-2 gap-1 p-0.5 rounded-md bg-[#f1ede4] border border-[#242329]/15"
            >
              {(
                [
                  ['wasm', 'WASM · Smooth 60 FPS (Recommended)'],
                  ['webgpu', 'WebGPU · Fastest Glance'],
                ] as Array<[UnifiedBackendPref, string]>
              ).map(([backendOpt, label]) => {
                const selected = cortex.onnx.unifiedBackend === backendOpt;
                const disabled =
                  unifiedSense.status === 'downloading' ||
                  unifiedSense.status === 'compiling' ||
                  unifiedSense.status === 'loading_cache';
                return (
                  <button
                    key={backendOpt}
                    type="button"
                    data-testid={`unified-backend-${backendOpt}`}
                    aria-pressed={selected}
                    disabled={disabled}
                    onClick={() => onnxSenses.setUnifiedBackend(backendOpt)}
                    className={`py-1 px-1.5 rounded font-sketch-mono text-[9px] font-medium cursor-pointer transition-colors disabled:opacity-50 ${
                      selected
                        ? 'bg-[#2b2633] text-[#faf6ef]'
                        : 'text-[#3b3545] hover:bg-white'
                    }`}
                  >
                    {label}
                  </button>
                );
              })}
            </div>
          </div>

          <p className="font-sketch-mono text-[8.5px] text-[#6c6a74] leading-snug">
            Strict q4/q8 guard: fp16 &amp; q4f16 are disabled for EmbeddingGemma 2 to prevent float16
            NaN overflow.
          </p>

          <SenseProgressBar sense={unifiedSense} nowMs={nowMs} />

          {unifiedSense.error && (
            <p className="font-sketch-mono text-[9px] text-[#8f3636] break-words">
              {unifiedSense.error} (classic fallback remains active)
            </p>
          )}
        </div>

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
              data-testid="ears-status-badge"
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
            <SenseActionButton
              sense={earsSense}
              testId="ears-action-btn"
              onLoad={() => void onnxSenses.loadEars()}
              onUnload={() => void onnxSenses.unloadEars()}
              onCancel={() => onnxSenses.cancelActiveLoad('ears')}
            />
          </div>

          <QuantizationSelectorRow
            id="ears-dtype-select"
            testId="ears-dtype-select"
            sense={earsSense}
            onSelectDtype={(d) => onnxSenses.setEarsDtype(d)}
          />

          <SenseProgressBar sense={earsSense} nowMs={nowMs} />

          {cortex.onnx.ears.error && (
            <div className="space-y-1">
              <p className="font-sketch-mono text-[9px] text-[#8f3636] break-words">
                {cortex.onnx.ears.error} (instant 1024-dim pure-TS fallback active)
              </p>
              {cortex.onnx.ears.suggestedSwitchDtype && (
                <button
                  type="button"
                  data-testid="ears-switch-dtype-btn"
                  onClick={() => onnxSenses.setEarsDtype(cortex.onnx.ears.suggestedSwitchDtype!)}
                  className="px-2 py-0.5 rounded bg-[#313466] text-[#f8f7f3] font-sketch-mono text-[9px] cursor-pointer hover:bg-[#242329]"
                >
                  Switch Ears to {cortex.onnx.ears.suggestedSwitchDtype} for CPU
                </button>
              )}
            </div>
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
              data-testid="eyes-status-badge"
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
            <SenseActionButton
              sense={eyesSense}
              testId="eyes-action-btn"
              onLoad={() => void onnxSenses.loadEyes()}
              onUnload={() => void onnxSenses.unloadEyes()}
              onCancel={() => onnxSenses.cancelActiveLoad('eyes')}
            />
          </div>

          <QuantizationSelectorRow
            id="eyes-dtype-select"
            testId="eyes-dtype-select"
            sense={eyesSense}
            onSelectDtype={(d) => onnxSenses.setEyesDtype(d)}
          />

          <SenseProgressBar sense={eyesSense} nowMs={nowMs} />

          {cortex.onnx.eyes.error && (
            <div className="space-y-1">
              <p className="font-sketch-mono text-[9px] text-[#8f3636] break-words">
                {cortex.onnx.eyes.error} (instant local visual fallback active)
              </p>
              {cortex.onnx.eyes.suggestedSwitchDtype && (
                <button
                  type="button"
                  data-testid="eyes-switch-dtype-btn"
                  onClick={() => onnxSenses.setEyesDtype(cortex.onnx.eyes.suggestedSwitchDtype!)}
                  className="px-2 py-0.5 rounded bg-[#313466] text-[#f8f7f3] font-sketch-mono text-[9px] cursor-pointer hover:bg-[#242329]"
                >
                  Switch Eyes to {cortex.onnx.eyes.suggestedSwitchDtype} for CPU
                </button>
              )}
            </div>
          )}
        </div>

        {/* Native APK Engine · llama.cpp (1.2B–2.6B In-Process GGUF with GBNF Cognitive JSON) */}
        <div
          data-testid="native-apk-llm-card"
          className="p-2 rounded-lg bg-white border border-[#242329]/18 space-y-2"
        >
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5 min-w-0">
              <Cpu className="w-3.5 h-3.5 text-[#313466] shrink-0" />
              <span className="text-[11px] font-semibold text-[#242329]">
                Native APK Engine · llama.cpp
              </span>
            </div>
            <span
              data-testid="native-apk-status-badge"
              className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[9px] font-medium shrink-0 ${
                nativeLlm.activeModelLabel
                  ? 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/30'
                  : nativeLlm.isNativePlatform
                    ? 'bg-[#e8f0fa] text-[#264b7a] border-[#264b7a]/30'
                    : 'bg-[#f4f2ec] text-[#5e5c66] border-[#242329]/20'
              }`}
            >
              {nativeLlm.activeModelLabel
                ? `Active · ${nativeLlm.activeModelLabel} (:${nativeLlm.port})`
                : nativeLlm.isNativePlatform
                  ? `Sidecar Ready · KleidiAI · ${nativeLlm.nThreads}t`
                  : 'Android APK Only · Web uses ONNX below'}
            </span>
          </div>

          <p className="font-sketch-mono text-[8.8px] text-[#5e5c66] leading-snug">
            {nativeLlm.isNativePlatform
              ? `Latest upstream llama.cpp sidecar with Arm KleidiAI (127.0.0.1:${nativeLlm.port}, n_ctx=${nativeLlm.nCtx}, ${nativeLlm.nThreads} threads) streaming GGUF to disk with strict JSON Schema single-pass cognition.`
              : 'Inside the Android APK, run latest upstream llama.cpp (Arm KleidiAI, 127.0.0.1:18081) with 1.2B–2.6B LiquidAI GGUF models outside WebView RAM. Web Preview uses the ONNX Voice below.'}
          </p>

          <div className="space-y-1.5">
            {NATIVE_GGUF_MODELS.map((spec) => {
              const st = nativeLlm.models[spec.id];
              const isBusyOther =
                nativeLlm.busyModelKey !== null && nativeLlm.busyModelKey !== spec.id;
              const dlProg = formatGgufProgress(st.downloadedBytes, st.totalBytes);
              const badgeClass =
                spec.badgeTone === 'recommended'
                  ? 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/30'
                  : spec.badgeTone === 'flagship'
                    ? 'bg-[#e8f0fa] text-[#264b7a] border-[#264b7a]/30'
                    : 'bg-[#fbf1df] text-[#805224] border-[#805224]/30';

              return (
                <div
                  key={spec.id}
                  data-testid={`native-gguf-row-${spec.id}`}
                  className="p-2 rounded-md bg-[#faf9f5] border border-[#242329]/12 space-y-1"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0 flex-1 space-y-0.5">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-[10.5px] font-semibold text-[#242329]">
                          {spec.displayName}
                        </span>
                        <span className="font-sketch-mono text-[9px] text-[#6c6a74] tabular-nums">
                          {st.diskSizeBytes > 0
                            ? formatGgufSize(st.diskSizeBytes)
                            : `~${spec.approxSizeMb >= 1000 ? `${(spec.approxSizeMb / 1000).toFixed(2)} GB` : `${spec.approxSizeMb} MB`}`}
                        </span>
                      </div>
                      <div className="flex flex-wrap items-center gap-1">
                        <span
                          className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[8.5px] font-medium ${badgeClass}`}
                        >
                          {spec.badge}
                        </span>
                        {st.status === 'ready' && (
                          <span className="px-1.5 py-0.5 rounded border bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/30 font-sketch-mono text-[8.5px] font-semibold">
                            Active Sidecar
                          </span>
                        )}
                        {st.status === 'on_disk' && (
                          <span className="px-1.5 py-0.5 rounded border bg-[#e8f0fa] text-[#264b7a] border-[#264b7a]/30 font-sketch-mono text-[8.5px]">
                            On Disk
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="shrink-0 flex items-center gap-1">
                      {st.status === 'ready' ? (
                        <button
                          type="button"
                          data-testid={`native-unload-${spec.id}`}
                          onClick={() => void miNativeLlm.unloadModel()}
                          className="px-2 py-1 rounded bg-[#f4f2ec] border border-[#242329]/25 text-[#242329] hover:bg-[#e5e2da] font-sketch-mono text-[9.5px] cursor-pointer"
                        >
                          Unload
                        </button>
                      ) : st.status === 'on_disk' ? (
                        <button
                          type="button"
                          data-testid={`native-load-${spec.id}`}
                          disabled={!nativeLlm.isNativePlatform || isBusyOther}
                          onClick={() => void miNativeLlm.loadModel(spec.id)}
                          className="px-2 py-1 rounded bg-[#264b7a] text-[#f8f7f3] hover:bg-[#1e3c63] disabled:opacity-45 font-sketch-mono text-[9.5px] cursor-pointer"
                        >
                          Load Sidecar
                        </button>
                      ) : st.status === 'downloading' ? (
                        <span className="px-2 py-1 rounded bg-[#eef1fa] border border-[#313466]/25 text-[#313466] font-sketch-mono text-[9.5px] tabular-nums">
                          {dlProg.percent}%
                        </span>
                      ) : st.status === 'loading' ? (
                        <span className="px-2 py-1 rounded bg-[#f4ecfa] border border-[#5a2f52]/25 text-[#5a2f52] font-sketch-mono text-[9.5px] tabular-nums">
                          {st.loadProgressPercent}%
                        </span>
                      ) : (
                        <button
                          type="button"
                          data-testid={`native-download-${spec.id}`}
                          disabled={!nativeLlm.isNativePlatform || isBusyOther}
                          title={
                            nativeLlm.isNativePlatform
                              ? `Stream ${spec.filename} to device storage`
                              : 'Available inside Android APK build'
                          }
                          onClick={() => void miNativeLlm.downloadModel(spec.id)}
                          className="px-2 py-1 rounded bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] disabled:opacity-40 font-sketch-mono text-[9.5px] cursor-pointer disabled:cursor-not-allowed"
                        >
                          Download
                        </button>
                      )}
                    </div>
                  </div>

                  {st.status === 'downloading' && (
                    <div className="space-y-0.5 pt-0.5">
                      <div className="h-1.5 w-full rounded-full bg-[#e5e2da] overflow-hidden">
                        <div
                          className="h-full bg-[#313466] transition-all duration-200"
                          style={{ width: `${Math.max(2, dlProg.percent)}%` }}
                        />
                      </div>
                      <div className="flex items-center justify-between font-sketch-mono text-[8.8px] text-[#5c5766] tabular-nums">
                        <span className="truncate">{spec.filename}</span>
                        <span className="shrink-0">{dlProg.label}</span>
                      </div>
                    </div>
                  )}

                  {st.status === 'loading' && (
                    <div className="space-y-0.5 pt-0.5">
                      <div className="h-1.5 w-full rounded-full bg-[#e5e2da] overflow-hidden">
                        <div
                          className="h-full bg-[#5a2f52] animate-pulse transition-all duration-200"
                          style={{ width: `${Math.max(8, st.loadProgressPercent)}%` }}
                        />
                      </div>
                      <div className="font-sketch-mono text-[8.8px] text-[#5a2f52] tabular-nums">
                        Initializing native C++ context ({st.loadProgressPercent}%)...
                      </div>
                    </div>
                  )}

                  {st.error && (
                    <p className="font-sketch-mono text-[8.8px] text-[#8f3636] break-words">
                      {st.error}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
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
                data-testid="llm-status-badge"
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
              <SenseActionButton
                sense={llmSense}
                testId="load-local-llm-btn"
                onLoad={() => void onnxSenses.loadLocalLlm(cortex.onnx.localLlmModel)}
                onUnload={() => void onnxSenses.unloadLocalLlm()}
                onCancel={() => onnxSenses.cancelActiveLoad('llm')}
              />
            )}
          </div>

          {/* Android APK Stability Badge */}
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <span
              data-testid="llm-android-stability-badge"
              className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[8.8px] font-medium ${
                activeLlmOpt.androidTone === 'safe'
                  ? 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/30'
                  : activeLlmOpt.androidTone === 'caution'
                    ? 'bg-[#fbf1df] text-[#805224] border-[#805224]/30'
                    : 'bg-[#faecea] text-[#8f3636] border-[#8f3636]/30'
              }`}
            >
              {activeLlmOpt.androidBadge}
            </span>
            {cortex.onnx.localLlmModel !== 'none' && (
              <span className="font-sketch-mono text-[8.8px] text-[#6c6a74]">
                Isolated Voice Worker
              </span>
            )}
          </div>

          {activeLlmOpt.androidWarning && (
            <p className="font-sketch-mono text-[8.8px] text-[#805224] bg-[#fbf6ec] border border-[#805224]/20 rounded px-1.5 py-1 leading-snug">
              {activeLlmOpt.androidWarning}
            </p>
          )}

          {cortex.onnx.localLlmModel !== 'none' ? (
            <QuantizationSelectorRow
              id="llm-dtype-select"
              testId="llm-dtype-select"
              sense={llmSense}
              onSelectDtype={(d) => onnxSenses.setLlmDtype(d)}
            />
          ) : (
            <p className="font-sketch-mono text-[9px] text-[#6c6a74] leading-snug">
              {activeLlmOpt.description}
            </p>
          )}

          <SenseProgressBar sense={llmSense} nowMs={nowMs} />

          {cortex.onnx.llm.error && (
            <div className="space-y-1">
              <p className="font-sketch-mono text-[9px] text-[#8f3636] break-words">
                {cortex.onnx.llm.error}
              </p>
              {cortex.onnx.llm.suggestedSwitchDtype && (
                <button
                  type="button"
                  data-testid="llm-switch-dtype-btn"
                  onClick={() => onnxSenses.setLlmDtype(cortex.onnx.llm.suggestedSwitchDtype!)}
                  className="px-2 py-0.5 rounded bg-[#313466] text-[#f8f7f3] font-sketch-mono text-[9px] cursor-pointer hover:bg-[#242329]"
                >
                  Switch Voice to {cortex.onnx.llm.suggestedSwitchDtype} for CPU
                </button>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Primary Action + Compact "Manage Files ->" Chip */}
      <div className="flex flex-wrap items-center gap-1.5">
        <button
          type="button"
          data-testid="download-onnx-btn"
          disabled={sensesBusy || bothSensesReady}
          onClick={() => void handleDownloadOrLoadAll()}
          className="flex-1 min-w-[160px] py-1.5 px-2.5 rounded-lg bg-[#242329] text-[#f8f7f3] hover:bg-[#313466] disabled:opacity-45 text-[11px] font-sketch-mono flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Download className="w-3.5 h-3.5 shrink-0" />
          <span>
            {bothSensesReady
              ? isUnifiedMode
                ? 'Unified Senses Active'
                : 'Ears & Eyes Active'
              : bothSensesOnDiskOrReady
                ? isUnifiedMode
                  ? 'Load Cached Unified Senses'
                  : 'Load Cached Senses'
                : isUnifiedMode
                  ? 'Download Unified Senses'
                  : 'Download & Cache Senses'}
          </span>
        </button>

        {onOpenFilesTab && (
          <button
            type="button"
            data-testid="manage-files-link-chip"
            onClick={onOpenFilesTab}
            className="py-1.5 px-2.5 rounded-lg bg-white border border-[#242329]/25 hover:bg-[#e5e2da] text-[#242329] text-[10.5px] font-sketch-mono inline-flex items-center gap-1.5 shrink-0 cursor-pointer"
          >
            <HardDrive className="w-3 h-3 text-[#313466] shrink-0" />
            <span>
              Manage Files
              {cacheReport.totalCacheMb > 0 ? ` (${cacheReport.totalCacheMb.toFixed(1)} MB)` : ''}
            </span>
            <ArrowRight className="w-3 h-3 shrink-0" />
          </button>
        )}
      </div>

      {/* Offline-First Routing Toggle + Escalation Confidence Threshold */}
      <div className="p-2.5 rounded-lg bg-white border border-[#242329]/14 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="text-[11px] font-medium text-[#242329]">
              Offline-First Routing
            </div>
            <div className="font-sketch-mono text-[9px] text-[#6c6a74]">
              controls Local Brain vs. Gemini Cloud escalation (never disables a loaded Local Voice LLM)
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
