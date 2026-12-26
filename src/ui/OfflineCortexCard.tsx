import { useEffect, useState } from 'react';
import {
  ArrowRight,
  Check,
  Copy,
  Cpu,
  Download,
  Ear,
  Eye,
  EyeOff,
  Grid3X3,
  HardDrive,
  KeyRound,
  Layers,
  MessageSquare,
  Pause,
  PenTool,
  Play,
  RefreshCw,
  Terminal,
  Trash2,
  Upload,
  Wifi,
  Zap,
} from 'lucide-react';
import { useBrainSnapshot } from '../brain/miBrainRuntime';
import { useCortexSnapshot } from '../brain/miCortexRuntime';
import { EXPERT_META } from '../brain/miNeuralBrain';
import { formatRuntimeLogLine, onnxSenses } from '../brain/onnxSenses';
import { useLastTurnInspection } from '../brain/miLastTurnInspector';
import { useMiBondProfile, resolveBondTier } from '../brain/miEpisodicDistiller';
import { useMiGameBrainSnapshot } from '../brain/miGameStateEngine';
import { useWorldStore, worldStore } from '../store/worldStore';
import {
  formatGgufSize,
  LITERT_LLM_CATALOG,
  miNativeLlm,
  NATIVE_GGUF_MODELS,
  useNativeLlmSnapshot,
  type LiteRtLlmPreferredBackend,
  type NativeGgufModelState,
  type NativeLlmDiagnosticResult,
} from '../brain/miNativeLlm';
import {
  formatSlot2DiagnosticSummary,
  LITERT_SENSES_CATALOG,
  miNativeSenses,
  NATIVE_SENSES_APPROX_TOTAL_MB,
  NATIVE_SENSES_FILES,
  shouldShowSlot2CrashDiagnostic,
  useNativeSensesSnapshot,
  type LiteRtPreferredBackend,
  type NativeSensesSnapshot,
} from '../brain/miNativeSenses';
import {
  miDistillationStore,
  useDistillationSnapshot,
} from '../brain/miDistillationStore';
import {
  formatActiveDownloadMetrics,
  formatBytesHuman,
  formatReconnectingBanner,
  formatResumeButtonLabel,
  lookupPartialDownload,
  sumPartialsForFilenames,
  type DownloadTransferStatus,
} from '../brain/downloadResumeUtils';

function formatSlot1Badge(
  model: NativeGgufModelState,
  isNativePlatform: boolean,
  partialBytes = 0,
  activeStatus: DownloadTransferStatus | null = null,
): { text: string; tone: string } {
  if (!isNativePlatform) {
    return {
      text: 'Android APK Only',
      tone: 'bg-[#f4f2ec] text-[#5e5c66] border-[#242329]/20',
    };
  }
  if (model.status === 'ready') {
    return {
      text: 'Active · Slot 1',
      tone: 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/35',
    };
  }
  if (model.status === 'loading') {
    return {
      text: `Loading ${Math.min(99, model.loadProgressPercent)}%`,
      tone: 'bg-[#f4ecfa] text-[#5a2f52] border-[#5a2f52]/30',
    };
  }
  if (model.status === 'downloading') {
    if (activeStatus === 'retrying') {
      return {
        text: 'Reconnecting...',
        tone: 'bg-[#fdf3e3] text-[#805224] border-[#805224]/35',
      };
    }
    return {
      text: `Downloading ${Math.min(99, model.progressPercent)}%`,
      tone: 'bg-[#eef1fa] text-[#313466] border-[#313466]/30',
    };
  }
  if (model.status === 'on_disk') {
    return {
      text: `Downloaded · ${formatGgufSize(model.diskSizeBytes)}`,
      tone: 'bg-[#e8f0fa] text-[#264b7a] border-[#264b7a]/30',
    };
  }
  if (partialBytes > 0) {
    return {
      text: `Paused · ${formatBytesHuman(partialBytes)}`,
      tone: 'bg-[#fdf3e3] text-[#805224] border-[#805224]/35',
    };
  }
  if (model.status === 'error') {
    return {
      text: 'Error',
      tone: 'bg-[#faecea] text-[#8f3636] border-[#8f3636]/30',
    };
  }
  return {
    text: 'Not Downloaded',
    tone: 'bg-[#f4f2ec] text-[#5e5c66] border-[#242329]/20',
  };
}

const LITERT_LLM_BACKEND_OPTIONS: ReadonlyArray<{
  id: LiteRtLlmPreferredBackend;
  label: string;
}> = [
  { id: 'npu', label: 'NPU (Snapdragon)' },
  { id: 'gpu', label: 'GPU (Adreno)' },
  { id: 'auto', label: 'Auto' },
  { id: 'cpu', label: 'CPU' },
];

const LITERT_BACKEND_OPTIONS: ReadonlyArray<{
  id: LiteRtPreferredBackend;
  label: string;
}> = [
  { id: 'auto', label: 'Auto' },
  { id: 'npu', label: 'NPU' },
  { id: 'gpu', label: 'GPU' },
  { id: 'cpu', label: 'CPU' },
];

function formatSlot2Badge(
  nativeSenses: NativeSensesSnapshot,
  activeModePartialBytes = 0,
): { text: string; tone: string } {
  if (!nativeSenses.isNativePlatform) {
    return {
      text: 'Android APK Only',
      tone: 'bg-[#f4f2ec] text-[#5e5c66] border-[#242329]/20',
    };
  }
  if (nativeSenses.status === 'ready') {
    const badge =
      nativeSenses.activeAcceleratorBadge ||
      (nativeSenses.activeEngine === 'litert' ? 'LiteRT · AUTO' : 'llama.cpp · CPU');
    return {
      text: badge,
      tone: 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/35',
    };
  }
  if (nativeSenses.status === 'loading') {
    return {
      text: nativeSenses.engineMode === 'litert' ? 'Loading LiteRT...' : 'Starting Sidecar...',
      tone: 'bg-[#f4ecfa] text-[#5a2f52] border-[#5a2f52]/30',
    };
  }
  if (nativeSenses.status === 'downloading') {
    if (nativeSenses.activeDownload?.status === 'retrying') {
      return {
        text: 'Reconnecting...',
        tone: 'bg-[#fdf3e3] text-[#805224] border-[#805224]/35',
      };
    }
    return {
      text: `Downloading ${Math.min(99, nativeSenses.progressPercent)}%`,
      tone: 'bg-[#eef1fa] text-[#313466] border-[#313466]/30',
    };
  }
  if (nativeSenses.status === 'on_disk') {
    return {
      text: `Ready on Disk · ${formatGgufSize(nativeSenses.totalDiskBytes)}`,
      tone: 'bg-[#e8f0fa] text-[#264b7a] border-[#264b7a]/30',
    };
  }
  if (activeModePartialBytes > 0) {
    return {
      text: `Paused · ${formatBytesHuman(activeModePartialBytes)}`,
      tone: 'bg-[#fdf3e3] text-[#805224] border-[#805224]/35',
    };
  }
  if (nativeSenses.status === 'error') {
    return {
      text: 'Error',
      tone: 'bg-[#faecea] text-[#8f3636] border-[#8f3636]/30',
    };
  }
  return {
    text: 'Not Downloaded',
    tone: 'bg-[#f4f2ec] text-[#5e5c66] border-[#242329]/20',
  };
}

/**
 * 100% Native `llama.cpp` Engine Hub & Flagship 4-Tier 9.48M Local Cortex Card
 * inside `Settings -> Mind`:
 *  - Clean "Android APK Native Engine Only" badge in Web Preview (runs Mi's instant 9.48M JS brain)
 *  - Slot 1 (`127.0.0.1:18081`): LFM3-1.7B, LFM2.5-1.2B, LFM2.5-2.6B + Custom Imported `.gguf` models
 *  - Slot 2 (`127.0.0.1:18082`): Unified EmbeddingGemma 2 (Text + Vision `mmproj` ONLY, `--parallel 2`)
 *    + `Live Eyes: On / Pause` toggle (continuous 2.5s vision loop)
 *  - 4-Tier Flagship Neural Architecture telemetry + Offline-First Routing + Runtime Log
 */
export function OfflineCortexCard({
  onOpenFilesTab,
  mode = 'full',
}: {
  onOpenFilesTab?: () => void;
  mode?: 'slots_only' | 'full';
}) {
  const cortex = useCortexSnapshot();
  const brain = useBrainSnapshot();
  const nativeLlm = useNativeLlmSnapshot();
  const nativeSenses = useNativeSensesSnapshot();
  const distillation = useDistillationSnapshot();
  const offlineFirstRouting = useWorldStore((s) => s.settings.offlineFirstRouting);
  const earsEscalationThreshold = useWorldStore(
    (s) => s.settings.earsEscalationThreshold,
  );
  const [copiedLog, setCopiedLog] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const lastTurn = useLastTurnInspection();
  const bondProfile = useMiBondProfile();
  const gameBrain = useMiGameBrainSnapshot();
  const [testingLlm, setTestingLlm] = useState(false);
  const [llmTestResult, setLlmTestResult] = useState<NativeLlmDiagnosticResult | null>(null);
  const [showHfToken, setShowHfToken] = useState(false);
  const [confirmDiscardKey, setConfirmDiscardKey] = useState<string | null>(null);
  const [pausingKey, setPausingKey] = useState<string | null>(null);

  useEffect(() => {
    if (nativeSenses.isNativePlatform) {
      void miNativeSenses.refreshLastCrashInfo();
    }
  }, [nativeSenses.isNativePlatform]);

  const handleTestNativeLlm = async () => {
    if (testingLlm) return;
    setTestingLlm(true);
    try {
      const res = await miNativeLlm.runDiagnosticTest();
      setLlmTestResult(res);
    } finally {
      setTestingLlm(false);
    }
  };

  const handlePauseLlmDownload = async (filename: string) => {
    setPausingKey(filename);
    try {
      await miNativeLlm.pauseDownload(filename);
    } finally {
      setPausingKey((cur) => (cur === filename ? null : cur));
    }
  };

  const handleDiscardLlmPartial = async (filename: string) => {
    setConfirmDiscardKey(null);
    await miNativeLlm.deletePartialDownload(filename);
  };

  const handlePauseSensesDownload = async (filename?: string) => {
    const key = filename ?? 'slot2-active';
    setPausingKey(key);
    try {
      await miNativeSenses.pauseDownload(filename);
    } finally {
      setPausingKey((cur) => (cur === key ? null : cur));
    }
  };

  const handleDiscardSensesPartials = async (filenames: string[]) => {
    setConfirmDiscardKey(null);
    await miNativeSenses.deletePartialDownloads(filenames);
  };

  // Lazy read-only scan of native GGUF files + saved .part files whenever Settings -> Engines mounts
  useEffect(() => {
    void miNativeLlm.scanDiskModels();
    void miNativeSenses.scanDiskFiles();
    void miNativeLlm.refreshPartialDownloads();
    void miNativeSenses.refreshPartialDownloads();
  }, []);

  const topMotorExpertIdx = brain.expertWeights.reduce(
    (best, w, i, arr) => (w > arr[best] ? i : best),
    0,
  );
  const topMotorExpert = EXPERT_META[topMotorExpertIdx] ?? EXPERT_META[0];
  const totalGamesPlayed =
    cortex.gameStats.wins + cortex.gameStats.losses + cortex.gameStats.draws;

  const slot2LiteRtPartial = lookupPartialDownload(
    nativeSenses.partialDownloads,
    LITERT_SENSES_CATALOG.filename,
  );
  const slot2LiteRtPartialBytes = nativeSenses.liteRtCatalogOnDisk
    ? 0
    : (slot2LiteRtPartial?.partialBytes ?? 0);
  const slot2GgufPartials = sumPartialsForFilenames(
    nativeSenses.partialDownloads,
    NATIVE_SENSES_FILES.map((f) => f.filename),
  );
  const slot2ModePartialBytes =
    nativeSenses.engineMode === 'litert'
      ? slot2LiteRtPartialBytes
      : nativeSenses.allFilesOnDisk
        ? 0
        : slot2GgufPartials.totalSavedBytes;

  const slot2Badge = formatSlot2Badge(nativeSenses, slot2ModePartialBytes);

  const handleCopyRuntimeLog = async () => {
    const text = cortex.onnx.runtimeLogs.map(formatRuntimeLogLine).join('\n');
    try {
      await navigator.clipboard.writeText(text);
      setCopiedLog(true);
      window.setTimeout(() => setCopiedLog(false), 1600);
    } catch {
      /* clipboard may be restricted in headless iframe */
    }
  };

  return (
    <div
      data-testid="offline-cortex-card"
      className="p-3 rounded-xl bg-[#f8f7f3] border border-[#242329]/20 space-y-3"
    >
      {/* Header + Manage Files Shortcut */}
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-start gap-2 min-w-0">
          <div className="w-6 h-6 rounded-md bg-[#242329] text-[#f8f7f3] flex items-center justify-center shrink-0 mt-0.5">
            <Cpu className="w-3.5 h-3.5" />
          </div>
          <div className="min-w-0">
            <div className="text-xs font-semibold text-[#242329] leading-tight">
              Native llama.cpp Engine · 4-Tier Cortex
            </div>
            <div className="font-sketch-mono text-[9.5px] text-[#6c6a74] leading-snug">
              Embedded Arm64 sidecar (KleidiAI) + ~{(cortex.totalHybridParams / 1_000_000).toFixed(2)}M
              trainable local brain · zero WebView ONNX overhead
            </div>
          </div>
        </div>
        {onOpenFilesTab && (
          <button
            type="button"
            data-testid="mind-manage-files-btn"
            onClick={onOpenFilesTab}
            className="px-2 py-1 rounded-md bg-white hover:bg-[#ebe7dc] border border-[#242329]/25 font-sketch-mono text-[9.5px] text-[#313466] font-medium inline-flex items-center gap-1 shrink-0 cursor-pointer"
          >
            <HardDrive className="w-3 h-3 shrink-0" />
            <span>Manage Files</span>
            <ArrowRight className="w-2.5 h-2.5 shrink-0" />
          </button>
        )}
      </div>

      {/* Web / AI Studio Preview Notice Badge */}
      {!nativeLlm.isNativePlatform && (
        <div
          data-testid="android-native-only-badge"
          className="p-2.5 rounded-lg bg-[#eef1fa] border border-[#313466]/30 flex items-start justify-between gap-2"
        >
          <div className="space-y-0.5 min-w-0">
            <div className="flex items-center gap-1.5 flex-wrap">
              <span className="px-1.5 py-0.5 rounded bg-[#313466] text-[#f8f7f3] font-sketch-mono text-[9px] font-semibold">
                Android APK Native Engine Only
              </span>
              <span className="font-sketch-mono text-[9.5px] text-[#242329] font-medium">
                Web Preview Mode
              </span>
            </div>
            <p className="font-sketch-mono text-[9.5px] text-[#4c4b5c] leading-snug">
              Mi is running her instant built-in ~{(cortex.totalHybridParams / 1_000_000).toFixed(2)}M
              local JS brain right now. Install the Android APK to download, import, and run native
              GGUF models on Slot 1 &amp; Slot 2.
            </p>
          </div>
        </div>
      )}

      {/* =================================================================== */}
      {/* SLOT 1: NATIVE BRAIN LLM (127.0.0.1:18081)                          */}
      {/* =================================================================== */}
      <div
        data-testid="native-slot1-llm-card"
        className="p-2.5 rounded-lg bg-white border border-[#242329]/18 space-y-2.5"
      >
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-start gap-1.5 min-w-0">
            <MessageSquare className="w-3.5 h-3.5 text-[#313466] shrink-0 mt-0.5" />
            <div className="min-w-0">
              <div className="font-sketch-mono text-[10.5px] font-semibold text-[#242329]">
                Slot 1 · Native Brain LLM
              </div>
              <div className="font-sketch-mono text-[9px] text-[#6c6a74]">
                {nativeLlm.slot1EngineMode === 'litertlm'
                  ? 'LiteRT-LM 0.20.1 · NPU (Hexagon SM8750) / GPU / CPU · 4K Context'
                  : `127.0.0.1:${nativeLlm.port} · n_ctx=${nativeLlm.nCtx} · ${nativeLlm.nThreads} threads · JSON Schema Cognitive Packet`}
              </div>
            </div>
          </div>
          <div className="flex items-center gap-1.5 shrink-0 flex-wrap justify-end">
            {nativeLlm.activeSlot1Badge && (
              <span
                data-testid="slot1-accelerator-badge"
                className="px-1.5 py-0.5 rounded bg-[#e8f4ec] border border-[#265c3e]/35 font-sketch-mono text-[8.5px] font-semibold text-[#265c3e] shrink-0 tabular-nums"
              >
                {nativeLlm.activeSlot1Badge}
              </span>
            )}
            {nativeLlm.activeModelLabel && (
              <span
                data-testid="slot1-active-pill"
                className="px-1.5 py-0.5 rounded bg-[#eef1fa] border border-[#313466]/30 font-sketch-mono text-[8.5px] font-semibold text-[#313466] shrink-0 max-w-[180px] truncate"
                title={nativeLlm.activeModelLabel}
              >
                {nativeLlm.activeModelLabel}
                {nativeLlm.lastTokensPerSec ? ` · ${nativeLlm.lastTokensPerSec.toFixed(1)} t/s` : ''}
              </span>
            )}
            <button
              type="button"
              data-testid="test-native-llm-btn"
              disabled={testingLlm}
              onClick={() => void handleTestNativeLlm()}
              className="px-2 py-0.5 rounded-md bg-[#eef1fa] hover:bg-[#e1e6f7] border border-[#313466]/30 text-[#313466] disabled:opacity-50 font-sketch-mono text-[9px] font-semibold inline-flex items-center gap-1 cursor-pointer"
            >
              <Zap className="w-2.5 h-2.5 shrink-0" />
              <span>{testingLlm ? 'Testing...' : 'Test LLM'}</span>
            </button>
          </div>
        </div>

        {/* Slot 1 Engine Mode Switcher: llama.cpp CPU (Default) vs LiteRT-LM GPU (Experimental) */}
        <div
          role="radiogroup"
          aria-label="Slot 1 Engine Mode"
          className="grid grid-cols-1 sm:grid-cols-2 gap-1.5"
        >
          <button
            type="button"
            role="radio"
            aria-checked={nativeLlm.slot1EngineMode === 'llamacpp'}
            data-testid="slot1-mode-llamacpp"
            onClick={() => miNativeLlm.setSlot1EngineMode('llamacpp')}
            className={`px-2.5 py-1.5 rounded-md border text-left cursor-pointer ${
              nativeLlm.slot1EngineMode === 'llamacpp'
                ? 'bg-[#242329] border-[#242329] text-[#f8f7f3]'
                : 'bg-[#f8f7f3] border-[#242329]/20 text-[#242329] hover:bg-[#efede6]'
            }`}
          >
            <div className="flex items-center justify-between gap-1 font-sketch-mono text-[9.5px] font-semibold">
              <span>llama.cpp CPU</span>
              <span
                className={`text-[8px] px-1 py-0.2 rounded ${
                  nativeLlm.slot1EngineMode === 'llamacpp'
                    ? 'bg-white/20 text-[#f8f7f3]'
                    : 'bg-[#242329] text-[#f8f7f3]'
                }`}
              >
                GGUF · Default
              </span>
            </div>
            <div
              className={`font-sketch-mono text-[8.5px] ${
                nativeLlm.slot1EngineMode === 'llamacpp' ? 'text-[#d8d6cf]' : 'text-[#6c6a74]'
              }`}
            >
              Arm KleidiAI · 6 Catalog GGUFs + Custom Imports
            </div>
          </button>

          <button
            type="button"
            role="radio"
            aria-checked={nativeLlm.slot1EngineMode === 'litertlm'}
            data-testid="slot1-mode-litertlm"
            onClick={() => miNativeLlm.setSlot1EngineMode('litertlm')}
            className={`px-2.5 py-1.5 rounded-md border text-left cursor-pointer ${
              nativeLlm.slot1EngineMode === 'litertlm'
                ? 'bg-[#313466] border-[#242329] text-[#f8f7f3]'
                : 'bg-[#f8f7f3] border-[#242329]/20 text-[#242329] hover:bg-[#efede6]'
            }`}
          >
            <div className="flex items-center justify-between gap-1 font-sketch-mono text-[9.5px] font-semibold">
              <span>LiteRT-LM NPU/GPU</span>
              <span
                className={`text-[8px] px-1 py-0.2 rounded ${
                  nativeLlm.slot1EngineMode === 'litertlm'
                    ? 'bg-white/20 text-[#f8f7f3]'
                    : 'bg-[#313466] text-[#f8f7f3]'
                }`}
              >
                0.20.1
              </span>
            </div>
            <div
              className={`font-sketch-mono text-[8.5px] ${
                nativeLlm.slot1EngineMode === 'litertlm' ? 'text-[#dce0f5]' : 'text-[#6c6a74]'
              }`}
            >
              NPU (Snapdragon) / GPU / CPU · .litertlm + SM8750
            </div>
          </button>
        </div>

        {/* 1-Tap Diagnostic Result Box */}
        {llmTestResult && (
          <div
            data-testid="native-llm-test-result"
            className={`p-2 rounded-md border font-sketch-mono text-[9px] space-y-0.5 ${
              llmTestResult.ok
                ? 'bg-[#f3f9f5] border-[#265c3e]/35 text-[#214f35]'
                : 'bg-[#fdf5f4] border-[#8f3636]/30 text-[#7d2e2e]'
            }`}
          >
            <div className="flex items-center justify-between gap-2 font-semibold tabular-nums flex-wrap">
              <span>
                {llmTestResult.ok ? 'PASS' : 'INFO'}
                {llmTestResult.modelLabel ? ` · ${llmTestResult.modelLabel}` : ''}
                {llmTestResult.activeBackend ? ` · ${llmTestResult.activeBackend}` : ''}
                {llmTestResult.httpStatus !== null ? ` · HTTP ${llmTestResult.httpStatus}` : ''}
                {llmTestResult.attemptUsed ? ` · Attempt ${llmTestResult.attemptUsed}` : ''}
              </span>
              <span className="inline-flex items-center gap-1.5">
                {typeof llmTestResult.npuLibsFound === 'boolean' && (
                  <span
                    className={`px-1 py-0.2 rounded text-[8px] border ${
                      llmTestResult.npuLibsFound
                        ? 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/30'
                        : 'bg-[#fdf3e3] text-[#805224] border-[#805224]/30'
                    }`}
                  >
                    {llmTestResult.npuLibsFound ? 'NPU libs OK' : 'NPU libs missing'}
                  </span>
                )}
                {llmTestResult.latencyMs > 0 && <span>{llmTestResult.latencyMs}ms</span>}
              </span>
            </div>
            {llmTestResult.reply ? (
              <div className="text-[#242329] break-words">
                reply: “{llmTestResult.reply}”
              </div>
            ) : llmTestResult.error ? (
              <div className="break-words">{llmTestResult.error}</div>
            ) : null}
          </div>
        )}

        {nativeLlm.slot1EngineMode === 'litertlm' ? (
          /* =================== SLOT 1 MODE B: LITERT-LM NPU / GPU / CPU (.litertlm) =================== */
          <div data-testid="slot1-litertlm-panel" className="space-y-2.5">
            {/* LiteRT-LM Backend Selector */}
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <span className="font-sketch-mono text-[9px] text-[#5e5c66]">
                LiteRT-LM Execution Backend
              </span>
              <div
                data-testid="slot1-litert-backend-group"
                className="flex flex-wrap items-center gap-1 bg-[#f8f7f3] p-0.5 rounded-md border border-[#242329]/15"
              >
                {LITERT_LLM_BACKEND_OPTIONS.map((opt) => {
                  const selected = nativeLlm.liteRtPreferredBackend === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      data-testid={`slot1-litert-backend-${opt.id}`}
                      onClick={() => miNativeLlm.setLiteRtPreferredBackend(opt.id)}
                      className={`px-2 py-0.5 rounded font-sketch-mono text-[8.8px] font-medium cursor-pointer whitespace-nowrap ${
                        selected
                          ? 'bg-[#313466] text-[#f8f7f3]'
                          : 'text-[#5e5c66] hover:text-[#242329]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Optional Local Hugging Face Token for Gated Gemma Downloads */}
            <div className="p-2 rounded-lg bg-[#f8f7f3] border border-[#242329]/14 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor="slot1-hf-token-input"
                  className="font-sketch-mono text-[9px] font-semibold text-[#242329] inline-flex items-center gap-1"
                >
                  <KeyRound className="w-3 h-3 text-[#313466]" />
                  <span>Optional Hugging Face Token (for gated Gemma downloads)</span>
                </label>
                {nativeLlm.hfToken && (
                  <button
                    type="button"
                    data-testid="slot1-hf-token-clear"
                    onClick={() => miNativeLlm.setHfToken('')}
                    className="font-sketch-mono text-[8.5px] text-[#8f3636] hover:underline cursor-pointer"
                  >
                    Clear
                  </button>
                )}
              </div>
              <div className="flex items-center gap-1.5">
                <input
                  id="slot1-hf-token-input"
                  data-testid="slot1-hf-token-input"
                  type={showHfToken ? 'text' : 'password'}
                  value={nativeLlm.hfToken}
                  onChange={(e) => miNativeLlm.setHfToken(e.target.value)}
                  placeholder="hf_... (stored locally on device only)"
                  autoComplete="off"
                  spellCheck={false}
                  className="flex-1 min-w-0 px-2 py-1 rounded-md bg-white border border-[#242329]/22 font-sketch-mono text-[9.5px] text-[#242329] placeholder:text-[#8d8b96] focus:outline-none focus:border-[#313466]"
                />
                <button
                  type="button"
                  aria-label={showHfToken ? 'Hide Hugging Face token' : 'Show Hugging Face token'}
                  onClick={() => setShowHfToken((prev) => !prev)}
                  className="px-2 py-1 rounded-md bg-white border border-[#242329]/22 text-[#5e5c66] hover:text-[#242329] cursor-pointer"
                >
                  {showHfToken ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                </button>
              </div>
              <div className="font-sketch-mono text-[8.3px] text-[#6c6a74] leading-snug">
                Accept the Gemma license on huggingface.co to download directly, or import any
                offline .litertlm file in Settings → Files without a token.
              </div>
            </div>

            {/* Official LiteRT-LM Slot 1 Catalog Cards (Gemma 4 E2B SM8750 NPU + Gemma 3 1B GPU/CPU) */}
            <div className="space-y-2">
              {LITERT_LLM_CATALOG.map((entry) => {
                const diskEntry =
                  nativeLlm.liteRtDiskFiles.find(
                    (f) => f.filename.toLowerCase() === entry.filename.toLowerCase(),
                  ) ?? null;
                const isDownloading = nativeLlm.liteRtDownloadingFilename === entry.filename;
                const isLoading =
                  nativeLlm.busyCustomFilename?.toLowerCase() === entry.filename.toLowerCase();
                const isActive =
                  nativeLlm.activeEngine === 'litertlm' &&
                  nativeLlm.activeCustomFilename?.toLowerCase() === entry.filename.toLowerCase();
                const otherBusy =
                  nativeLlm.busyModelKey !== null ||
                  (nativeLlm.busyCustomFilename !== null && !isLoading) ||
                  (nativeLlm.liteRtDownloadingFilename !== null && !isDownloading);
                const partial = diskEntry
                  ? null
                  : lookupPartialDownload(nativeLlm.partialDownloads, entry.filename);
                const partialBytes = partial?.partialBytes ?? 0;
                const activeDl =
                  isDownloading &&
                  nativeLlm.activeDownload?.filename.toLowerCase() === entry.filename.toLowerCase()
                    ? nativeLlm.activeDownload
                    : null;
                const isRetrying = Boolean(isDownloading && activeDl?.status === 'retrying');
                const isConfirmingDiscard = confirmDiscardKey === entry.filename;
                const isNpuFeatured = entry.preferredBackend === 'npu';

                return (
                  <div
                    key={entry.id}
                    data-testid={`slot1-litert-row-${entry.id}`}
                    onClick={() => miNativeLlm.selectLiteRtCatalogModel(entry)}
                    className={`p-2 rounded-lg border space-y-1.5 transition-colors ${
                      isActive
                        ? 'bg-[#f3f9f5] border-[#265c3e]/40'
                        : isNpuFeatured
                          ? 'bg-[#f5f6fc] border-[#313466]/28 cursor-pointer hover:border-[#313466]/50'
                          : 'bg-[#f8f7f3] border-[#242329]/14'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0 space-y-0.5">
                        <div className="font-sketch-mono text-[10.5px] font-semibold text-[#242329] leading-snug">
                          {entry.displayName}
                        </div>
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <span
                            data-testid={`slot1-litert-badge-${entry.id}`}
                            className={`px-1.5 py-0.2 rounded border font-sketch-mono text-[8.3px] font-semibold ${
                              isNpuFeatured
                                ? 'bg-[#eef1fa] text-[#313466] border-[#313466]/30'
                                : 'bg-white text-[#313466] border-[#313466]/20'
                            }`}
                          >
                            {entry.badge}
                          </span>
                          <span className="font-sketch-mono text-[8.5px] text-[#5e5c66] tabular-nums">
                            {entry.sizeLabel} · {entry.contextLabel} Context
                          </span>
                        </div>
                        <div className="font-sketch-mono text-[8.3px] text-[#6c6a74] truncate">
                          {entry.filename}
                        </div>
                      </div>
                      <span
                        className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[8.5px] font-medium shrink-0 ${
                          !nativeLlm.isNativePlatform
                            ? 'bg-[#f4f2ec] text-[#5e5c66] border-[#242329]/20'
                            : isActive
                              ? 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/35'
                              : isRetrying
                                ? 'bg-[#fdf3e3] text-[#805224] border-[#805224]/35'
                                : isDownloading
                                  ? 'bg-[#eef1fa] text-[#313466] border-[#313466]/30'
                                  : diskEntry
                                    ? 'bg-[#e8f0fa] text-[#264b7a] border-[#264b7a]/30'
                                    : partialBytes > 0
                                      ? 'bg-[#fdf3e3] text-[#805224] border-[#805224]/35'
                                      : 'bg-[#f4f2ec] text-[#5e5c66] border-[#242329]/20'
                        }`}
                      >
                        {!nativeLlm.isNativePlatform
                          ? 'Android APK Only'
                          : isActive
                            ? nativeLlm.activeSlot1Badge || 'Active · LiteRT-LM'
                            : isLoading
                              ? 'Initializing...'
                              : isRetrying
                                ? 'Reconnecting...'
                                : isDownloading
                                  ? `Downloading ${Math.min(99, nativeLlm.liteRtDownloadPercent)}%`
                                  : diskEntry
                                    ? `On Disk · ${formatGgufSize(diskEntry.sizeBytes)}`
                                    : partialBytes > 0
                                      ? `Paused · ${formatBytesHuman(partialBytes)}`
                                      : 'Not Downloaded'}
                      </span>
                    </div>

                    {isDownloading && (
                      <div className="space-y-1">
                        <div className="h-1.5 w-full rounded-full bg-[#e4e1d8] overflow-hidden">
                          <div
                            className={`h-full rounded-full transition-all duration-200 ${
                              isRetrying ? 'bg-[#b37426]' : 'bg-[#313466]'
                            }`}
                            style={{ width: `${Math.max(3, nativeLlm.liteRtDownloadPercent)}%` }}
                          />
                        </div>
                        <div className="flex items-center justify-between gap-2 font-sketch-mono text-[8.5px] text-[#313466] tabular-nums">
                          <span className="truncate">
                            {formatActiveDownloadMetrics(
                              nativeLlm.liteRtDownloadedBytes,
                              nativeLlm.liteRtTotalBytes,
                              activeDl?.speedBytesPerSec ?? 0,
                            )}
                          </span>
                          <span className="shrink-0">{nativeLlm.liteRtDownloadPercent}%</span>
                        </div>
                        {isRetrying && activeDl && (
                          <div
                            data-testid={`slot1-litert-retrying-${entry.id}`}
                            className="px-2 py-1 rounded bg-[#fdf3e3] border border-[#805224]/30 font-sketch-mono text-[8.5px] text-[#805224] flex items-center gap-1.5"
                          >
                            <Wifi className="w-3 h-3 shrink-0" />
                            <span>
                              {formatReconnectingBanner(
                                activeDl.attempt,
                                activeDl.maxAttempts,
                                activeDl.downloadedBytes,
                              )}
                            </span>
                          </div>
                        )}
                      </div>
                    )}

                    <div className="flex items-center gap-1.5 flex-wrap">
                      {isDownloading ? (
                        <>
                          <button
                            type="button"
                            disabled={pausingKey === entry.filename}
                            onClick={(e) => {
                              e.stopPropagation();
                              void handlePauseLlmDownload(entry.filename);
                            }}
                            data-testid={`slot1-pause-litert-${entry.id}`}
                            className="px-2.5 py-1 rounded-md bg-white border border-[#805224]/40 text-[#805224] hover:bg-[#fdf3e3] disabled:opacity-50 font-sketch-mono text-[9.5px] font-medium inline-flex items-center gap-1 cursor-pointer"
                          >
                            <Pause className="w-3 h-3" />
                            <span>{pausingKey === entry.filename ? 'Pausing...' : 'Pause'}</span>
                          </button>
                          <span className="font-sketch-mono text-[8.8px] text-[#6c6a74]">
                            Resumable · progress saved on pause
                          </span>
                        </>
                      ) : isActive ? (
                        <>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              void miNativeLlm.unloadModel();
                            }}
                            className="px-2.5 py-1 rounded-md bg-white border border-[#8f3636]/35 text-[#8f3636] hover:bg-[#faecea] font-sketch-mono text-[9.5px] cursor-pointer"
                          >
                            Unload LiteRT-LM
                          </button>
                          <button
                            type="button"
                            disabled={testingLlm}
                            onClick={(e) => {
                              e.stopPropagation();
                              void handleTestNativeLlm();
                            }}
                            className="px-2.5 py-1 rounded-md bg-[#eef1fa] border border-[#313466]/35 text-[#313466] hover:bg-[#e1e6f7] disabled:opacity-50 font-sketch-mono text-[9.5px] inline-flex items-center gap-1 cursor-pointer"
                          >
                            <Zap className="w-3 h-3" />
                            <span>{testingLlm ? 'Testing...' : 'Test LLM'}</span>
                          </button>
                        </>
                      ) : diskEntry ? (
                        <button
                          type="button"
                          disabled={!nativeLlm.isNativePlatform || otherBusy || isLoading}
                          onClick={(e) => {
                            e.stopPropagation();
                            miNativeLlm.selectLiteRtCatalogModel(entry);
                            void miNativeLlm.loadLiteRtModel(entry.filename, entry.preferredBackend);
                          }}
                          data-testid={`slot1-load-litert-${entry.id}`}
                          className="px-2.5 py-1 rounded-md bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] disabled:opacity-45 font-sketch-mono text-[9.5px] inline-flex items-center gap-1 cursor-pointer"
                        >
                          <Zap className="w-3 h-3" />
                          <span>{isLoading ? 'Loading LiteRT-LM...' : 'Load LiteRT-LM'}</span>
                        </button>
                      ) : partialBytes > 0 ? (
                        <>
                          <button
                            type="button"
                            disabled={!nativeLlm.isNativePlatform || otherBusy}
                            onClick={(e) => {
                              e.stopPropagation();
                              void miNativeLlm.downloadLiteRtModel(entry);
                            }}
                            data-testid={`slot1-resume-litert-${entry.id}`}
                            className="px-2.5 py-1 rounded-md bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] disabled:opacity-40 font-sketch-mono text-[9.5px] font-medium inline-flex items-center gap-1 cursor-pointer"
                          >
                            <Play className="w-3 h-3" />
                            <span>{formatResumeButtonLabel(partialBytes)}</span>
                          </button>
                          {isConfirmingDiscard ? (
                            <div
                              onClick={(e) => e.stopPropagation()}
                              className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#faecea] border border-[#8f3636]/30 font-sketch-mono text-[8.8px]"
                            >
                              <span className="text-[#8f3636]">
                                Discard {formatBytesHuman(partialBytes)}?
                              </span>
                              <button
                                type="button"
                                onClick={() => void handleDiscardLlmPartial(entry.filename)}
                                className="px-1.5 py-0.5 rounded bg-[#8f3636] text-white hover:bg-[#732828] cursor-pointer"
                              >
                                Discard
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDiscardKey(null)}
                                className="px-1.5 py-0.5 rounded bg-white border border-[#242329]/20 text-[#242329] hover:bg-[#f4f2ec] cursor-pointer"
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              disabled={!nativeLlm.isNativePlatform || otherBusy}
                              onClick={(e) => {
                                e.stopPropagation();
                                setConfirmDiscardKey(entry.filename);
                              }}
                              data-testid={`slot1-discard-litert-${entry.id}`}
                              aria-label={`Discard partial download for ${entry.displayName}`}
                              title="Discard saved partial download"
                              className="p-1.5 rounded-md bg-white border border-[#8f3636]/30 text-[#8f3636] hover:bg-[#faecea] disabled:opacity-40 cursor-pointer"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          )}
                        </>
                      ) : (
                        <button
                          type="button"
                          disabled={!nativeLlm.isNativePlatform || otherBusy}
                          onClick={(e) => {
                            e.stopPropagation();
                            void miNativeLlm.downloadLiteRtModel(entry);
                          }}
                          data-testid={`slot1-download-litert-${entry.id}`}
                          className="px-2.5 py-1 rounded-md bg-[#242329] text-[#f8f7f3] hover:bg-[#313466] disabled:opacity-40 font-sketch-mono text-[9.5px] inline-flex items-center gap-1 cursor-pointer"
                        >
                          <Download className="w-3 h-3" />
                          <span>Download .litertlm ({entry.sizeLabel})</span>
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>

            {nativeLlm.lastError && (
              <div className="font-sketch-mono text-[9px] text-[#8f3636] break-words">
                {nativeLlm.lastError}
              </div>
            )}

            {/* Custom / Offline-Imported .litertlm LLM Files on Disk (excluding embeddinggemma*) */}
            <div
              data-testid="native-custom-litertlm-section"
              className="pt-2 border-t border-[#242329]/12 space-y-1.5"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-sketch-mono text-[9.5px] font-semibold text-[#242329] uppercase tracking-wide">
                  Detected .litertlm LLMs in models/ (Slot 1)
                </span>
                {onOpenFilesTab && (
                  <button
                    type="button"
                    onClick={onOpenFilesTab}
                    className="font-sketch-mono text-[9px] text-[#313466] hover:underline inline-flex items-center gap-1 cursor-pointer"
                  >
                    <Upload className="w-2.5 h-2.5" />
                    <span>Import .litertlm in Files</span>
                  </button>
                )}
              </div>

              {nativeLlm.liteRtDiskFiles.length === 0 ? (
                <div className="px-2 py-1.5 rounded-md bg-[#f8f7f3] border border-dashed border-[#242329]/18 font-sketch-mono text-[9px] text-[#6c6a74]">
                  No .litertlm LLM files on disk yet (embeddinggemma* bundles stay on Slot 2).
                  Download Gemma 3 1B above or import any .litertlm LLM via Settings → Files.
                </div>
              ) : (
                <div className="space-y-1.5">
                  {nativeLlm.liteRtDiskFiles.map((file) => {
                    const isLoaded = file.isLoaded;
                    const isLoading =
                      nativeLlm.busyCustomFilename?.toLowerCase() === file.filename.toLowerCase();
                    const otherBusy =
                      nativeLlm.busyModelKey !== null ||
                      (nativeLlm.busyCustomFilename !== null && !isLoading) ||
                      nativeLlm.liteRtDownloadingFilename !== null;
                    return (
                      <div
                        key={file.filename}
                        data-testid={`custom-litertlm-mind-row-${file.filename}`}
                        className={`p-2 rounded-lg border flex items-center justify-between gap-2 ${
                          isLoaded
                            ? 'bg-[#f3f9f5] border-[#265c3e]/40'
                            : 'bg-[#f8f7f3] border-[#242329]/14'
                        }`}
                      >
                        <div className="min-w-0 space-y-0.5">
                          <div className="flex items-center gap-1.5 flex-wrap">
                            <span className="font-sketch-mono text-[10px] font-semibold text-[#242329] truncate">
                              {file.displayName}
                            </span>
                            {file.isQualcommNpu && (
                              <span
                                data-testid={`sm8750-npu-badge-${file.filename}`}
                                className="px-1.5 py-0.2 rounded border bg-[#eef1fa] text-[#313466] border-[#313466]/30 font-sketch-mono text-[8px] font-semibold shrink-0"
                              >
                                SM8750 NPU
                              </span>
                            )}
                          </div>
                          <div className="font-sketch-mono text-[8.5px] text-[#6c6a74] truncate tabular-nums">
                            {file.filename} · {formatGgufSize(file.sizeBytes)}
                          </div>
                          {file.isQualcommNpu && nativeLlm.liteRtPreferredBackend !== 'npu' && (
                            <button
                              type="button"
                              data-testid={`suggest-npu-btn-${file.filename}`}
                              onClick={() => miNativeLlm.setLiteRtPreferredBackend('npu')}
                              className="font-sketch-mono text-[8.3px] text-[#313466] hover:underline cursor-pointer"
                            >
                              Suggested: switch backend to NPU (Snapdragon)
                            </button>
                          )}
                        </div>
                        <div className="shrink-0">
                          {isLoaded ? (
                            <button
                              type="button"
                              onClick={() => void miNativeLlm.unloadModel()}
                              className="px-2 py-1 rounded-md bg-white border border-[#8f3636]/35 text-[#8f3636] hover:bg-[#faecea] font-sketch-mono text-[9px] cursor-pointer"
                            >
                              Unload
                            </button>
                          ) : (
                            <button
                              type="button"
                              disabled={!nativeLlm.isNativePlatform || otherBusy || isLoading}
                              onClick={() =>
                                void miNativeLlm.loadLiteRtModel(
                                  file.filename,
                                  file.isQualcommNpu && nativeLlm.liteRtPreferredBackend === 'auto'
                                    ? 'npu'
                                    : undefined,
                                )
                              }
                              className="px-2 py-1 rounded-md bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] disabled:opacity-45 font-sketch-mono text-[9px] cursor-pointer"
                            >
                              {isLoading ? 'Loading...' : 'Load LiteRT-LM'}
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            <div className="font-sketch-mono text-[8.5px] text-[#6c6a74]">
              Mutual exclusion: starting LiteRT-LM automatically stops llama.cpp Slot 1 (18081) so
              device RAM is never doubled.
            </div>
          </div>
        ) : (
          /* =================== SLOT 1 MODE A: LLAMA.CPP CPU (GGUF · DEFAULT) =================== */
          <div data-testid="slot1-llamacpp-panel" className="space-y-2.5">
        {/* Catalog LLM Models */}
        <div className="space-y-2">
          {NATIVE_GGUF_MODELS.map((spec) => {
            const st = nativeLlm.models[spec.id];
            const partial =
              st.status === 'on_disk' || st.status === 'ready'
                ? null
                : lookupPartialDownload(nativeLlm.partialDownloads, spec.filename);
            const partialBytes = partial?.partialBytes ?? 0;
            const activeDl =
              st.status === 'downloading' &&
              nativeLlm.activeDownload?.filename.toLowerCase() === spec.filename.toLowerCase()
                ? nativeLlm.activeDownload
                : null;
            const isRetrying = Boolean(
              st.status === 'downloading' && activeDl?.status === 'retrying',
            );
            const badge = formatSlot1Badge(
              st,
              nativeLlm.isNativePlatform,
              partialBytes,
              activeDl?.status ?? null,
            );
            const anotherBusy =
              (nativeLlm.busyModelKey !== null && nativeLlm.busyModelKey !== spec.id) ||
              nativeLlm.busyCustomFilename !== null ||
              nativeLlm.liteRtDownloadingFilename !== null;
            const isActive = nativeLlm.activeModelKey === spec.id && st.status === 'ready';
            const isConfirmingDiscard = confirmDiscardKey === spec.filename;

            return (
              <div
                key={spec.id}
                data-testid={`native-llm-row-${spec.id}`}
                className={`p-2 rounded-lg border space-y-1.5 ${
                  isActive
                    ? 'bg-[#f3f9f5] border-[#265c3e]/40'
                    : 'bg-[#f8f7f3] border-[#242329]/14'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <span className="font-sketch-mono text-[10.5px] font-semibold text-[#242329]">
                        {spec.displayName}
                      </span>
                      <span className="font-sketch-mono text-[8.5px] text-[#6c6a74] tabular-nums">
                        ~{spec.approxSizeMb >= 1000
                          ? `${(spec.approxSizeMb / 1024).toFixed(2)} GB`
                          : `${spec.approxSizeMb} MB`}
                      </span>
                    </div>
                    <div className="font-sketch-mono text-[8.8px] text-[#5a2f52]">
                      {spec.badge}
                    </div>
                  </div>
                  <span
                    className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[8.5px] font-medium shrink-0 ${badge.tone}`}
                  >
                    {badge.text}
                  </span>
                </div>

                {/* Live Download Progress */}
                {st.status === 'downloading' && (
                  <div className="space-y-1">
                    <div className="h-1.5 w-full rounded-full bg-[#e4e1d8] overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-200 ${
                          isRetrying ? 'bg-[#b37426]' : 'bg-[#313466]'
                        }`}
                        style={{ width: `${Math.max(3, st.progressPercent)}%` }}
                      />
                    </div>
                    <div className="flex items-center justify-between gap-2 font-sketch-mono text-[8.5px] text-[#313466] tabular-nums">
                      <span className="truncate">
                        {formatActiveDownloadMetrics(
                          st.downloadedBytes,
                          st.totalBytes,
                          activeDl?.speedBytesPerSec ?? 0,
                        )}
                      </span>
                      <span className="shrink-0">{st.progressPercent}%</span>
                    </div>
                    {isRetrying && activeDl && (
                      <div
                        data-testid={`slot1-gguf-retrying-${spec.id}`}
                        className="px-2 py-1 rounded bg-[#fdf3e3] border border-[#805224]/30 font-sketch-mono text-[8.5px] text-[#805224] flex items-center gap-1.5"
                      >
                        <Wifi className="w-3 h-3 shrink-0" />
                        <span>
                          {formatReconnectingBanner(
                            activeDl.attempt,
                            activeDl.maxAttempts,
                            activeDl.downloadedBytes,
                          )}
                        </span>
                      </div>
                    )}
                  </div>
                )}

                {st.error && (
                  <div className="font-sketch-mono text-[9px] text-[#8f3636] break-words">
                    {st.error}
                  </div>
                )}

                {/* Action Buttons */}
                <div className="flex items-center gap-1.5 flex-wrap">
                  {st.status === 'downloading' ? (
                    <>
                      <button
                        type="button"
                        disabled={pausingKey === spec.filename}
                        onClick={() => void handlePauseLlmDownload(spec.filename)}
                        data-testid={`slot1-pause-gguf-${spec.id}`}
                        className="px-2.5 py-1 rounded-md bg-white border border-[#805224]/40 text-[#805224] hover:bg-[#fdf3e3] disabled:opacity-50 font-sketch-mono text-[9.5px] font-medium inline-flex items-center gap-1 cursor-pointer"
                      >
                        <Pause className="w-3 h-3" />
                        <span>{pausingKey === spec.filename ? 'Pausing...' : 'Pause'}</span>
                      </button>
                      <span className="font-sketch-mono text-[8.8px] text-[#6c6a74]">
                        Resumable · progress saved on pause
                      </span>
                    </>
                  ) : isActive ? (
                    <>
                      <button
                        type="button"
                        onClick={() => void miNativeLlm.unloadModel()}
                        className="px-2.5 py-1 rounded-md bg-white border border-[#8f3636]/35 text-[#8f3636] hover:bg-[#faecea] font-sketch-mono text-[9.5px] cursor-pointer"
                      >
                        Unload Sidecar
                      </button>
                      <button
                        type="button"
                        disabled={testingLlm}
                        onClick={() => void handleTestNativeLlm()}
                        className="px-2.5 py-1 rounded-md bg-[#eef1fa] border border-[#313466]/35 text-[#313466] hover:bg-[#e1e6f7] disabled:opacity-50 font-sketch-mono text-[9.5px] inline-flex items-center gap-1 cursor-pointer"
                      >
                        <Zap className="w-3 h-3" />
                        <span>{testingLlm ? 'Testing...' : 'Test LLM'}</span>
                      </button>
                    </>
                  ) : st.status === 'on_disk' ? (
                    <button
                      type="button"
                      disabled={!nativeLlm.isNativePlatform || anotherBusy}
                      onClick={() => void miNativeLlm.loadModel(spec.id)}
                      className="px-2.5 py-1 rounded-md bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] disabled:opacity-45 font-sketch-mono text-[9.5px] inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Zap className="w-3 h-3" />
                      <span>Load Sidecar</span>
                    </button>
                  ) : st.status === 'loading' ? (
                    <span className="font-sketch-mono text-[9.5px] text-[#5a2f52]">
                      Booting llama-server...
                    </span>
                  ) : partialBytes > 0 ? (
                    <>
                      <button
                        type="button"
                        disabled={!nativeLlm.isNativePlatform || anotherBusy}
                        onClick={() => void miNativeLlm.downloadModel(spec.id)}
                        data-testid={`slot1-resume-gguf-${spec.id}`}
                        className="px-2.5 py-1 rounded-md bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] disabled:opacity-40 font-sketch-mono text-[9.5px] font-medium inline-flex items-center gap-1 cursor-pointer"
                      >
                        <Play className="w-3 h-3" />
                        <span>{formatResumeButtonLabel(partialBytes)}</span>
                      </button>
                      {isConfirmingDiscard ? (
                        <div className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#faecea] border border-[#8f3636]/30 font-sketch-mono text-[8.8px]">
                          <span className="text-[#8f3636]">
                            Discard {formatBytesHuman(partialBytes)}?
                          </span>
                          <button
                            type="button"
                            onClick={() => void handleDiscardLlmPartial(spec.filename)}
                            className="px-1.5 py-0.5 rounded bg-[#8f3636] text-white hover:bg-[#732828] cursor-pointer"
                          >
                            Discard
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmDiscardKey(null)}
                            className="px-1.5 py-0.5 rounded bg-white border border-[#242329]/20 text-[#242329] hover:bg-[#f4f2ec] cursor-pointer"
                          >
                            Cancel
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          disabled={!nativeLlm.isNativePlatform || anotherBusy}
                          onClick={() => setConfirmDiscardKey(spec.filename)}
                          data-testid={`slot1-discard-gguf-${spec.id}`}
                          aria-label={`Discard partial download for ${spec.displayName}`}
                          title="Discard saved partial download"
                          className="p-1.5 rounded-md bg-white border border-[#8f3636]/30 text-[#8f3636] hover:bg-[#faecea] disabled:opacity-40 cursor-pointer"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      )}
                    </>
                  ) : (
                    <button
                      type="button"
                      disabled={!nativeLlm.isNativePlatform || anotherBusy}
                      onClick={() => void miNativeLlm.downloadModel(spec.id)}
                      className="px-2.5 py-1 rounded-md bg-[#242329] text-[#f8f7f3] hover:bg-[#313466] disabled:opacity-40 font-sketch-mono text-[9.5px] inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Download className="w-3 h-3" />
                      <span>Download GGUF</span>
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        {/* Custom Imported Models (User `.gguf` files on Slot 1) */}
        <div
          data-testid="native-custom-models-section"
          className="pt-2 border-t border-[#242329]/12 space-y-1.5"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="font-sketch-mono text-[9.5px] font-semibold text-[#242329] uppercase tracking-wide">
              Custom Imported Models (Slot 1)
            </span>
            {onOpenFilesTab && (
              <button
                type="button"
                onClick={onOpenFilesTab}
                className="font-sketch-mono text-[9px] text-[#313466] hover:underline inline-flex items-center gap-1 cursor-pointer"
              >
                <Upload className="w-2.5 h-2.5" />
                <span>Import .gguf in Files</span>
              </button>
            )}
          </div>

          {nativeLlm.customDiskFiles.length === 0 ? (
            <div className="px-2 py-1.5 rounded-md bg-[#f8f7f3] border border-dashed border-[#242329]/18 font-sketch-mono text-[9px] text-[#6c6a74]">
              No custom .gguf files imported yet. Use Settings → Files → Import .gguf to load any
              local llama.cpp model directly on Slot 1.
            </div>
          ) : (
            <div className="space-y-1.5">
              {nativeLlm.customDiskFiles.map((file) => {
                const isLoaded = nativeLlm.activeCustomFilename === file.filename;
                const isLoading = nativeLlm.busyCustomFilename === file.filename;
                const otherBusy =
                  nativeLlm.busyModelKey !== null ||
                  (nativeLlm.busyCustomFilename !== null &&
                    nativeLlm.busyCustomFilename !== file.filename);
                return (
                  <div
                    key={file.filename}
                    data-testid={`custom-gguf-mind-row-${file.filename}`}
                    className={`p-2 rounded-lg border flex items-center justify-between gap-2 ${
                      isLoaded
                        ? 'bg-[#f3f9f5] border-[#265c3e]/40'
                        : 'bg-[#f8f7f3] border-[#242329]/14'
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="font-sketch-mono text-[10px] font-semibold text-[#242329] truncate">
                        {file.displayName}
                      </div>
                      <div className="font-sketch-mono text-[8.5px] text-[#6c6a74] truncate tabular-nums">
                        {file.filename} · {formatGgufSize(file.sizeBytes)}
                      </div>
                    </div>
                    <div className="shrink-0">
                      {isLoaded ? (
                        <button
                          type="button"
                          onClick={() => void miNativeLlm.unloadModel()}
                          className="px-2 py-1 rounded-md bg-white border border-[#8f3636]/35 text-[#8f3636] hover:bg-[#faecea] font-sketch-mono text-[9px] cursor-pointer"
                        >
                          Unload
                        </button>
                      ) : (
                        <button
                          type="button"
                          disabled={!nativeLlm.isNativePlatform || otherBusy || isLoading}
                          onClick={() => void miNativeLlm.loadCustomModel(file.filename)}
                          className="px-2 py-1 rounded-md bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] disabled:opacity-45 font-sketch-mono text-[9px] cursor-pointer"
                        >
                          {isLoading ? 'Loading...' : 'Load Sidecar'}
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
          </div>
        )}
      </div>

      {/* =================================================================== */}
      {/* SLOT 2: HYBRID HARDWARE-ACCELERATED SENSES (LiteRT / llama.cpp)     */}
      {/* =================================================================== */}
      <div
        data-testid="native-slot2-senses-card"
        className="p-2.5 rounded-lg bg-white border border-[#242329]/18 space-y-2.5"
      >
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-start gap-1.5 min-w-0">
            <Eye className="w-3.5 h-3.5 text-[#5a2f52] shrink-0 mt-0.5" />
            <div className="min-w-0">
              <div className="font-sketch-mono text-[10.5px] font-semibold text-[#242329]">
                Slot 2 · Unified Multimodal Senses (EmbeddingGemma 2)
              </div>
              <div className="font-sketch-mono text-[9px] text-[#6c6a74]">
                Hybrid 768-D Text + Vision · LiteRT-LM EmbeddingEngine (CPU default · GPU text ·
                SM8750 NPU) or llama.cpp fallback
              </div>
            </div>
          </div>
          <span
            data-testid="slot2-accelerator-badge"
            className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[8.5px] font-medium shrink-0 tabular-nums ${slot2Badge.tone}`}
          >
            {slot2Badge.text}
          </span>
        </div>

        {/* Slot 2 Accelerator Selector */}
        <div
          role="radiogroup"
          aria-label="Slot 2 Accelerator Engine"
          className="grid grid-cols-1 sm:grid-cols-2 gap-1.5"
        >
          <button
            type="button"
            role="radio"
            aria-checked={nativeSenses.engineMode === 'litert'}
            data-testid="slot2-mode-litert"
            disabled={nativeSenses.status === 'downloading' || nativeSenses.status === 'loading'}
            onClick={() => miNativeSenses.setEngineMode('litert')}
            className={`px-2.5 py-1.5 rounded-md border text-left cursor-pointer disabled:opacity-50 ${
              nativeSenses.engineMode === 'litert'
                ? 'bg-[#313466] border-[#242329] text-[#f8f7f3]'
                : 'bg-[#f8f7f3] border-[#242329]/20 text-[#242329] hover:bg-[#efede6]'
            }`}
          >
            <div className="flex items-center justify-between gap-1 font-sketch-mono text-[9.5px] font-semibold">
              <span>LiteRT Hardware</span>
              <span
                className={`text-[8px] px-1 py-0.2 rounded ${
                  nativeSenses.engineMode === 'litert'
                    ? 'bg-white/20 text-[#f8f7f3]'
                    : 'bg-[#313466] text-[#f8f7f3]'
                }`}
              >
                Recommended
              </span>
            </div>
            <div
              className={`font-sketch-mono text-[8.5px] ${
                nativeSenses.engineMode === 'litert' ? 'text-[#dce0f5]' : 'text-[#6c6a74]'
              }`}
            >
              LiteRT-LM EmbeddingEngine · CPU / GPU / SM8750 NPU
            </div>
          </button>

          <button
            type="button"
            role="radio"
            aria-checked={nativeSenses.engineMode === 'llamacpp'}
            data-testid="slot2-mode-llamacpp"
            disabled={nativeSenses.status === 'downloading' || nativeSenses.status === 'loading'}
            onClick={() => miNativeSenses.setEngineMode('llamacpp')}
            className={`px-2.5 py-1.5 rounded-md border text-left cursor-pointer disabled:opacity-50 ${
              nativeSenses.engineMode === 'llamacpp'
                ? 'bg-[#5a2f52] border-[#242329] text-[#f8f7f3]'
                : 'bg-[#f8f7f3] border-[#242329]/20 text-[#242329] hover:bg-[#efede6]'
            }`}
          >
            <div className="font-sketch-mono text-[9.5px] font-semibold">
              llama.cpp CPU Fallback
            </div>
            <div
              className={`font-sketch-mono text-[8.5px] ${
                nativeSenses.engineMode === 'llamacpp' ? 'text-[#f0dce9]' : 'text-[#6c6a74]'
              }`}
            >
              Slot 2 · 127.0.0.1:{nativeSenses.port} · ~{NATIVE_SENSES_APPROX_TOTAL_MB} MB GGUF
            </div>
          </button>
        </div>

        {/* =================== MODE A: LITERT HARDWARE (.litertlm) =================== */}
        {nativeSenses.engineMode === 'litert' ? (
          <div data-testid="slot2-litert-panel" className="space-y-2">
            {/* Hardware Delegate Preference Pills (Auto / NPU / GPU / CPU) */}
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <span className="font-sketch-mono text-[9px] text-[#5e5c66]">
                Hardware Delegate Preference
              </span>
              <div className="inline-flex items-center gap-1 bg-[#f8f7f3] p-0.5 rounded-md border border-[#242329]/15">
                {LITERT_BACKEND_OPTIONS.map((opt) => {
                  const selected = nativeSenses.preferredBackend === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      data-testid={`slot2-backend-${opt.id}`}
                      onClick={() => miNativeSenses.setPreferredBackend(opt.id)}
                      className={`px-2 py-0.5 rounded font-sketch-mono text-[8.8px] font-medium cursor-pointer ${
                        selected
                          ? 'bg-[#313466] text-[#f8f7f3]'
                          : 'text-[#5e5c66] hover:text-[#242329]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Opt-in Vision & Audio Towers Toggle (default OFF for safe text-only boot) */}
            <div className="px-2.5 py-2 rounded-md bg-[#f8f7f3] border border-[#242329]/14 flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="font-sketch-mono text-[9.2px] font-semibold text-[#242329]">
                  Enable Vision &amp; Audio Towers
                </div>
                <div className="font-sketch-mono text-[8.3px] text-[#6c6a74] leading-snug">
                  {nativeSenses.multimodalTowersEnabled
                    ? 'Enabled: initializes Vision & Audio on CPU alongside text (reload Slot 2 to apply)'
                    : 'Off (Recommended safe boot): loads lightweight 130M text tower only first'}
                </div>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={nativeSenses.multimodalTowersEnabled}
                aria-label="Enable Vision and Audio Towers"
                data-testid="slot2-multimodal-towers-toggle"
                onClick={() =>
                  miNativeSenses.setMultimodalTowersEnabled(!nativeSenses.multimodalTowersEnabled)
                }
                className={`shrink-0 px-2 py-0.5 rounded font-sketch-mono text-[8.8px] font-medium border cursor-pointer transition-colors ${
                  nativeSenses.multimodalTowersEnabled
                    ? 'bg-[#313466] border-[#313466] text-[#f8f7f3]'
                    : 'bg-white border-[#242329]/25 text-[#5e5c66] hover:text-[#242329]'
                }`}
              >
                {nativeSenses.multimodalTowersEnabled ? 'On' : 'Off'}
              </button>
            </div>

            {/* Official Ungated .litertlm Catalog Entry */}
            <div className="p-2 rounded-md bg-[#f8f7f3] border border-[#242329]/14 space-y-1.5">
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="font-sketch-mono text-[9.5px] font-semibold text-[#242329] leading-snug">
                    {LITERT_SENSES_CATALOG.displayName}
                  </div>
                  <div className="font-sketch-mono text-[8.5px] text-[#6c6a74] truncate">
                    {LITERT_SENSES_CATALOG.filename}
                  </div>
                </div>
                <span
                  className={`shrink-0 font-sketch-mono text-[8.8px] tabular-nums ${
                    nativeSenses.liteRtCatalogOnDisk
                      ? 'text-[#265c3e] font-semibold'
                      : slot2LiteRtPartialBytes > 0
                        ? 'text-[#805224] font-semibold'
                        : 'text-[#6c6a74]'
                  }`}
                >
                  {nativeSenses.liteRtCatalogOnDisk
                    ? formatGgufSize(
                        nativeSenses.liteRtDiskFiles.find((f) => f.isOfficialCatalog)?.sizeBytes ||
                          0,
                      )
                    : slot2LiteRtPartialBytes > 0
                      ? `${formatBytesHuman(slot2LiteRtPartialBytes)} saved`
                      : `~${LITERT_SENSES_CATALOG.approxSizeMb} MB`}
                </span>
              </div>

              {/* Discovered .litertlm bundles on disk (official + offline-imported Qualcomm/custom bundles) */}
              {nativeSenses.liteRtDiskFiles.length > 0 && (
                <div className="space-y-1 pt-1 border-t border-[#242329]/10">
                  <div className="font-sketch-mono text-[8.5px] text-[#6c6a74]">
                    Available .litertlm bundles on device (tap to select):
                  </div>
                  {nativeSenses.liteRtDiskFiles.map((file) => {
                    const isSelected =
                      file.filename.toLowerCase() ===
                      nativeSenses.selectedLiteRtFilename.toLowerCase();
                    return (
                      <button
                        key={file.filename}
                        type="button"
                        onClick={() => miNativeSenses.selectLiteRtFile(file.filename)}
                        className={`w-full px-2 py-1 rounded border text-left flex items-center justify-between gap-2 font-sketch-mono text-[8.8px] cursor-pointer ${
                          isSelected
                            ? 'bg-white border-[#313466] text-[#242329]'
                            : 'bg-transparent border-[#242329]/12 text-[#5e5c66] hover:bg-white/70'
                        }`}
                      >
                        <span className="truncate font-medium" title={file.filename}>
                          {file.displayName}
                        </span>
                        <span className="shrink-0 tabular-nums text-[#265c3e]">
                          {file.isLoaded ? 'Active · ' : ''}
                          {formatGgufSize(file.sizeBytes)}
                        </span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Live Download Progress (LiteRT) */}
            {nativeSenses.status === 'downloading' && (
              <div className="space-y-1">
                <div className="h-1.5 w-full rounded-full bg-[#e4e1d8] overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-200 ${
                      nativeSenses.activeDownload?.status === 'retrying'
                        ? 'bg-[#b37426]'
                        : 'bg-[#313466]'
                    }`}
                    style={{ width: `${Math.max(3, nativeSenses.progressPercent)}%` }}
                  />
                </div>
                <div className="flex items-center justify-between gap-2 font-sketch-mono text-[8.5px] text-[#313466] tabular-nums">
                  <span className="truncate">
                    {nativeSenses.activeFile || 'Downloading .litertlm...'}
                  </span>
                  <span className="shrink-0">
                    {formatActiveDownloadMetrics(
                      nativeSenses.downloadedBytes,
                      nativeSenses.totalBytes,
                      nativeSenses.activeDownload?.speedBytesPerSec ?? 0,
                    )}
                  </span>
                </div>
                {nativeSenses.activeDownload?.status === 'retrying' && (
                  <div
                    data-testid="slot2-litert-retrying"
                    className="px-2 py-1 rounded bg-[#fdf3e3] border border-[#805224]/30 font-sketch-mono text-[8.5px] text-[#805224] flex items-center gap-1.5"
                  >
                    <Wifi className="w-3 h-3 shrink-0" />
                    <span>
                      {formatReconnectingBanner(
                        nativeSenses.activeDownload.attempt,
                        nativeSenses.activeDownload.maxAttempts,
                        nativeSenses.activeDownload.downloadedBytes,
                      )}
                    </span>
                  </div>
                )}
              </div>
            )}

            {nativeSenses.lastError && (
              <div
                role="alert"
                data-testid="slot2-error-banner"
                className="px-2.5 py-2 rounded-md bg-[#faecea] border border-[#8f3636]/35 font-sketch-mono text-[9px] text-[#8f3636] leading-relaxed whitespace-pre-wrap break-words"
              >
                <span className="font-semibold">Slot 2 Error: </span>
                {nativeSenses.lastError}
              </div>
            )}

            {shouldShowSlot2CrashDiagnostic(nativeSenses.lastCrashInfo) &&
              nativeSenses.lastCrashInfo && (
                <div
                  role="status"
                  data-testid="slot2-crash-diagnostic-box"
                  className="px-2.5 py-2 rounded-md bg-[#fdf3e3] border border-[#805224]/40 font-sketch-mono text-[8.8px] text-[#5e3a16] space-y-1 break-words"
                >
                  <div className="font-semibold text-[#805224]">
                    Last Slot 2 Load Diagnostic (stopped before stage_6_ready)
                  </div>
                  <div>{formatSlot2DiagnosticSummary(nativeSenses.lastCrashInfo)}</div>
                  {nativeSenses.lastCrashInfo.detail && (
                    <div className="text-[#6e3a20] whitespace-pre-wrap">
                      Detail: {nativeSenses.lastCrashInfo.detail}
                    </div>
                  )}
                  {nativeSenses.lastCrashInfo.exitInfo && (
                    <div className="pt-1 border-t border-[#805224]/20 space-y-0.5 text-[8.3px]">
                      <div>
                        Android Exit:{' '}
                        {nativeSenses.lastCrashInfo.exitInfo.reasonName ||
                          `reason ${nativeSenses.lastCrashInfo.exitInfo.reason}`}{' '}
                        · status {nativeSenses.lastCrashInfo.exitInfo.status}
                        {nativeSenses.lastCrashInfo.exitInfo.description
                          ? ` · ${nativeSenses.lastCrashInfo.exitInfo.description}`
                          : ''}
                      </div>
                      {nativeSenses.lastCrashInfo.exitInfo.trace && (
                        <pre className="mt-1 p-1.5 rounded bg-white/75 border border-[#805224]/20 text-[8px] max-h-28 overflow-y-auto whitespace-pre-wrap break-all">
                          {nativeSenses.lastCrashInfo.exitInfo.trace}
                        </pre>
                      )}
                    </div>
                  )}
                </div>
              )}

            {/* LiteRT Controls */}
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <div className="flex items-center gap-1.5 flex-wrap">
                {nativeSenses.status === 'downloading' ? (
                  <>
                    <button
                      type="button"
                      disabled={pausingKey === LITERT_SENSES_CATALOG.filename}
                      onClick={() =>
                        void handlePauseSensesDownload(LITERT_SENSES_CATALOG.filename)
                      }
                      data-testid="slot2-pause-litert-btn"
                      className="px-2.5 py-1 rounded-md bg-white border border-[#805224]/40 text-[#805224] hover:bg-[#fdf3e3] disabled:opacity-50 font-sketch-mono text-[9.5px] font-medium inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Pause className="w-3 h-3" />
                      <span>
                        {pausingKey === LITERT_SENSES_CATALOG.filename ? 'Pausing...' : 'Pause'}
                      </span>
                    </button>
                    <span className="font-sketch-mono text-[8.8px] text-[#6c6a74]">
                      Resumable · progress saved on pause
                    </span>
                  </>
                ) : nativeSenses.status === 'ready' && nativeSenses.activeEngine === 'litert' ? (
                  <button
                    type="button"
                    onClick={() => void miNativeSenses.unload()}
                    className="px-2.5 py-1 rounded-md bg-white border border-[#8f3636]/35 text-[#8f3636] hover:bg-[#faecea] font-sketch-mono text-[9.5px] cursor-pointer"
                  >
                    Unload LiteRT
                  </button>
                ) : nativeSenses.liteRtDiskFiles.length > 0 ? (
                  <button
                    type="button"
                    disabled={!nativeSenses.isNativePlatform || nativeSenses.status === 'loading'}
                    onClick={() => void miNativeSenses.load('litert')}
                    data-testid="slot2-load-litert-btn"
                    className="px-2.5 py-1 rounded-md bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] disabled:opacity-45 font-sketch-mono text-[9.5px] inline-flex items-center gap-1 cursor-pointer"
                  >
                    <Zap className="w-3 h-3" />
                    <span>
                      {nativeSenses.status === 'loading'
                        ? 'Loading LiteRT...'
                        : nativeSenses.activeEngine === 'llamacpp'
                          ? 'Switch to LiteRT'
                          : 'Load LiteRT'}
                    </span>
                  </button>
                ) : slot2LiteRtPartialBytes > 0 ? (
                  <>
                    <button
                      type="button"
                      disabled={!nativeSenses.isNativePlatform}
                      onClick={() => void miNativeSenses.downloadLiteRtModel()}
                      data-testid="slot2-resume-litert-btn"
                      className="px-2.5 py-1 rounded-md bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] disabled:opacity-40 font-sketch-mono text-[9.5px] font-medium inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Play className="w-3 h-3" />
                      <span>{formatResumeButtonLabel(slot2LiteRtPartialBytes)}</span>
                    </button>
                    {confirmDiscardKey === LITERT_SENSES_CATALOG.filename ? (
                      <div className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#faecea] border border-[#8f3636]/30 font-sketch-mono text-[8.8px]">
                        <span className="text-[#8f3636]">
                          Discard {formatBytesHuman(slot2LiteRtPartialBytes)}?
                        </span>
                        <button
                          type="button"
                          onClick={() =>
                            void handleDiscardSensesPartials([LITERT_SENSES_CATALOG.filename])
                          }
                          className="px-1.5 py-0.5 rounded bg-[#8f3636] text-white hover:bg-[#732828] cursor-pointer"
                        >
                          Discard
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDiscardKey(null)}
                          className="px-1.5 py-0.5 rounded bg-white border border-[#242329]/20 text-[#242329] hover:bg-[#f4f2ec] cursor-pointer"
                        >
                          Cancel
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        disabled={!nativeSenses.isNativePlatform}
                        onClick={() => setConfirmDiscardKey(LITERT_SENSES_CATALOG.filename)}
                        data-testid="slot2-discard-litert-btn"
                        aria-label="Discard partial LiteRT senses download"
                        title="Discard saved partial download"
                        className="p-1.5 rounded-md bg-white border border-[#8f3636]/30 text-[#8f3636] hover:bg-[#faecea] disabled:opacity-40 cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    )}
                  </>
                ) : (
                  <button
                    type="button"
                    disabled={!nativeSenses.isNativePlatform}
                    onClick={() => void miNativeSenses.downloadLiteRtModel()}
                    data-testid="slot2-download-litert-btn"
                    className="px-2.5 py-1 rounded-md bg-[#242329] text-[#f8f7f3] hover:bg-[#313466] disabled:opacity-40 font-sketch-mono text-[9.5px] inline-flex items-center gap-1 cursor-pointer"
                  >
                    <Download className="w-3 h-3" />
                    <span>Download LiteRT (~{LITERT_SENSES_CATALOG.approxSizeMb} MB)</span>
                  </button>
                )}

                {!nativeSenses.liteRtCatalogOnDisk &&
                  nativeSenses.liteRtDiskFiles.length > 0 &&
                  nativeSenses.status !== 'downloading' && (
                    <>
                      <button
                        type="button"
                        disabled={!nativeSenses.isNativePlatform}
                        onClick={() => void miNativeSenses.downloadLiteRtModel()}
                        className="px-2 py-1 rounded-md bg-[#f8f7f3] border border-[#242329]/22 text-[#242329] hover:bg-[#ebe7dc] disabled:opacity-40 font-sketch-mono text-[9px] inline-flex items-center gap-1 cursor-pointer"
                      >
                        {slot2LiteRtPartialBytes > 0 ? (
                          <>
                            <Play className="w-2.5 h-2.5" />
                            <span>{formatResumeButtonLabel(slot2LiteRtPartialBytes)}</span>
                          </>
                        ) : (
                          <>
                            <Download className="w-2.5 h-2.5" />
                            <span>Official 388 MB</span>
                          </>
                        )}
                      </button>
                      {slot2LiteRtPartialBytes > 0 &&
                        (confirmDiscardKey === LITERT_SENSES_CATALOG.filename ? (
                          <div className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#faecea] border border-[#8f3636]/30 font-sketch-mono text-[8.8px]">
                            <button
                              type="button"
                              onClick={() =>
                                void handleDiscardSensesPartials([LITERT_SENSES_CATALOG.filename])
                              }
                              className="px-1.5 py-0.5 rounded bg-[#8f3636] text-white hover:bg-[#732828] cursor-pointer"
                            >
                              Discard
                            </button>
                            <button
                              type="button"
                              onClick={() => setConfirmDiscardKey(null)}
                              className="px-1.5 py-0.5 rounded bg-white border border-[#242329]/20 text-[#242329] cursor-pointer"
                            >
                              Cancel
                            </button>
                          </div>
                        ) : (
                          <button
                            type="button"
                            disabled={!nativeSenses.isNativePlatform}
                            onClick={() => setConfirmDiscardKey(LITERT_SENSES_CATALOG.filename)}
                            aria-label="Discard partial official LiteRT download"
                            title="Discard saved partial download"
                            className="p-1 rounded-md bg-white border border-[#8f3636]/30 text-[#8f3636] hover:bg-[#faecea] disabled:opacity-40 cursor-pointer"
                          >
                            <Trash2 className="w-2.5 h-2.5" />
                          </button>
                        ))}
                    </>
                  )}
              </div>

              {nativeSenses.status === 'ready' && (
                <div className="font-sketch-mono text-[9px] text-[#313466] tabular-nums">
                  Ears {nativeSenses.earsLatencyMs > 0 ? `${nativeSenses.earsLatencyMs}ms` : 'ready'}{' '}
                  · Eyes{' '}
                  {nativeSenses.eyesLatencyMs > 0 ? `${nativeSenses.eyesLatencyMs}ms` : 'ready'}
                </div>
              )}
            </div>

            <div className="font-sketch-mono text-[8.5px] text-[#6c6a74] leading-snug">
              Android defaults generic bundles (e.g. embeddinggemma-2-740m.litertlm) to CPU
              (max 512 tokens, vision &amp; audio on CPU). Import an SM8750/Qualcomm .litertlm
              bundle in Settings → Files to enable Hexagon NPU.
            </div>
          </div>
        ) : (
          /* =================== MODE B: LLAMA.CPP CPU FALLBACK (18082) =================== */
          <div data-testid="slot2-llamacpp-panel" className="space-y-2">
            {/* Two GGUF Files Status Chips */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 font-sketch-mono text-[9px]">
              {NATIVE_SENSES_FILES.map((spec) => {
                const disk = nativeSenses.diskFiles.find((f) => f.filename === spec.filename);
                const present = Boolean(disk?.present);
                const chipPartial = present
                  ? null
                  : lookupPartialDownload(nativeSenses.partialDownloads, spec.filename);
                return (
                  <div
                    key={spec.id}
                    className="px-2 py-1.5 rounded-md bg-[#f8f7f3] border border-[#242329]/14 flex items-center justify-between gap-1.5"
                  >
                    <span className="truncate text-[#242329] font-medium" title={spec.filename}>
                      {spec.filename}
                    </span>
                    <span
                      className={`shrink-0 tabular-nums ${
                        present
                          ? 'text-[#265c3e] font-semibold'
                          : chipPartial
                            ? 'text-[#805224] font-semibold'
                            : 'text-[#6c6a74]'
                      }`}
                    >
                      {present && disk
                        ? formatGgufSize(disk.sizeBytes)
                        : chipPartial
                          ? `${formatBytesHuman(chipPartial.partialBytes)} saved`
                          : `~${spec.approxSizeMb} MB`}
                    </span>
                  </div>
                );
              })}
            </div>

            {/* Live Download Progress (llama.cpp) */}
            {nativeSenses.status === 'downloading' && (
              <div className="space-y-1">
                <div className="h-1.5 w-full rounded-full bg-[#e4e1d8] overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-200 ${
                      nativeSenses.activeDownload?.status === 'retrying'
                        ? 'bg-[#b37426]'
                        : 'bg-[#5a2f52]'
                    }`}
                    style={{ width: `${Math.max(3, nativeSenses.progressPercent)}%` }}
                  />
                </div>
                <div className="flex items-center justify-between gap-2 font-sketch-mono text-[8.5px] text-[#5a2f52] tabular-nums">
                  <span className="truncate">
                    {nativeSenses.activeFile || 'Downloading GGUF...'}
                  </span>
                  <span className="shrink-0">
                    {formatActiveDownloadMetrics(
                      nativeSenses.downloadedBytes,
                      nativeSenses.totalBytes,
                      nativeSenses.activeDownload?.speedBytesPerSec ?? 0,
                    )}
                  </span>
                </div>
                {nativeSenses.activeDownload?.status === 'retrying' && (
                  <div
                    data-testid="slot2-llamacpp-retrying"
                    className="px-2 py-1 rounded bg-[#fdf3e3] border border-[#805224]/30 font-sketch-mono text-[8.5px] text-[#805224] flex items-center gap-1.5"
                  >
                    <Wifi className="w-3 h-3 shrink-0" />
                    <span>
                      {formatReconnectingBanner(
                        nativeSenses.activeDownload.attempt,
                        nativeSenses.activeDownload.maxAttempts,
                        nativeSenses.activeDownload.downloadedBytes,
                      )}
                    </span>
                  </div>
                )}
              </div>
            )}

            {nativeSenses.lastError && (
              <div
                role="alert"
                data-testid="slot2-llamacpp-error-banner"
                className="px-2.5 py-2 rounded-md bg-[#faecea] border border-[#8f3636]/35 font-sketch-mono text-[9px] text-[#8f3636] leading-relaxed whitespace-pre-wrap break-words"
              >
                <span className="font-semibold">Slot 2 Error: </span>
                {nativeSenses.lastError}
              </div>
            )}

            {/* llama.cpp Fallback Controls + Live Latency Readout */}
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <div className="flex items-center gap-1.5 flex-wrap">
                {nativeSenses.status === 'downloading' ? (
                  <>
                    <button
                      type="button"
                      disabled={pausingKey === 'slot2-active'}
                      onClick={() => void handlePauseSensesDownload()}
                      data-testid="slot2-pause-llamacpp-btn"
                      className="px-2.5 py-1 rounded-md bg-white border border-[#805224]/40 text-[#805224] hover:bg-[#fdf3e3] disabled:opacity-50 font-sketch-mono text-[9.5px] font-medium inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Pause className="w-3 h-3" />
                      <span>{pausingKey === 'slot2-active' ? 'Pausing...' : 'Pause'}</span>
                    </button>
                    <span className="font-sketch-mono text-[8.8px] text-[#6c6a74]">
                      Resumable · progress saved on pause
                    </span>
                  </>
                ) : nativeSenses.status === 'ready' && nativeSenses.activeEngine === 'llamacpp' ? (
                  <button
                    type="button"
                    onClick={() => void miNativeSenses.unload()}
                    className="px-2.5 py-1 rounded-md bg-white border border-[#8f3636]/35 text-[#8f3636] hover:bg-[#faecea] font-sketch-mono text-[9.5px] cursor-pointer"
                  >
                    Unload Sidecar
                  </button>
                ) : nativeSenses.allFilesOnDisk ? (
                  <button
                    type="button"
                    disabled={!nativeSenses.isNativePlatform || nativeSenses.status === 'loading'}
                    onClick={() => void miNativeSenses.load('llamacpp')}
                    data-testid="slot2-load-llamacpp-btn"
                    className="px-2.5 py-1 rounded-md bg-[#5a2f52] text-[#f8f7f3] hover:bg-[#242329] disabled:opacity-45 font-sketch-mono text-[9.5px] inline-flex items-center gap-1 cursor-pointer"
                  >
                    <Zap className="w-3 h-3" />
                    <span>
                      {nativeSenses.status === 'loading'
                        ? 'Starting...'
                        : nativeSenses.activeEngine === 'litert'
                          ? 'Switch to llama.cpp'
                          : 'Load Sidecar'}
                    </span>
                  </button>
                ) : slot2GgufPartials.totalSavedBytes > 0 ? (
                  <>
                    <button
                      type="button"
                      disabled={!nativeSenses.isNativePlatform}
                      onClick={() => void miNativeSenses.downloadFiles()}
                      data-testid="slot2-resume-llamacpp-btn"
                      className="px-2.5 py-1 rounded-md bg-[#5a2f52] text-[#f8f7f3] hover:bg-[#242329] disabled:opacity-40 font-sketch-mono text-[9.5px] font-medium inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Play className="w-3 h-3" />
                      <span>{formatResumeButtonLabel(slot2GgufPartials.totalSavedBytes)}</span>
                    </button>
                    {confirmDiscardKey === 'slot2-llamacpp' ? (
                      <div className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#faecea] border border-[#8f3636]/30 font-sketch-mono text-[8.8px]">
                        <span className="text-[#8f3636]">
                          Discard {formatBytesHuman(slot2GgufPartials.totalSavedBytes)}?
                        </span>
                        <button
                          type="button"
                          onClick={() =>
                            void handleDiscardSensesPartials(slot2GgufPartials.matchingFilenames)
                          }
                          className="px-1.5 py-0.5 rounded bg-[#8f3636] text-white hover:bg-[#732828] cursor-pointer"
                        >
                          Discard
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDiscardKey(null)}
                          className="px-1.5 py-0.5 rounded bg-white border border-[#242329]/20 text-[#242329] hover:bg-[#f4f2ec] cursor-pointer"
                        >
                          Cancel
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        disabled={!nativeSenses.isNativePlatform}
                        onClick={() => setConfirmDiscardKey('slot2-llamacpp')}
                        data-testid="slot2-discard-llamacpp-btn"
                        aria-label="Discard partial EmbeddingGemma GGUF download"
                        title="Discard saved partial download"
                        className="p-1.5 rounded-md bg-white border border-[#8f3636]/30 text-[#8f3636] hover:bg-[#faecea] disabled:opacity-40 cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    )}
                  </>
                ) : (
                  <button
                    type="button"
                    disabled={!nativeSenses.isNativePlatform}
                    onClick={() => void miNativeSenses.downloadFiles()}
                    data-testid="slot2-download-llamacpp-btn"
                    className="px-2.5 py-1 rounded-md bg-[#242329] text-[#f8f7f3] hover:bg-[#5a2f52] disabled:opacity-40 font-sketch-mono text-[9.5px] inline-flex items-center gap-1 cursor-pointer"
                  >
                    <Download className="w-3 h-3" />
                    <span>Download CPU Fallback (~{NATIVE_SENSES_APPROX_TOTAL_MB} MB)</span>
                  </button>
                )}
              </div>

              {nativeSenses.status === 'ready' && (
                <div className="font-sketch-mono text-[9px] text-[#5a2f52] tabular-nums">
                  Ears {nativeSenses.earsLatencyMs > 0 ? `${nativeSenses.earsLatencyMs}ms` : 'ready'}{' '}
                  · Eyes{' '}
                  {nativeSenses.eyesLatencyMs > 0 ? `${nativeSenses.eyesLatencyMs}ms` : 'ready'}
                </div>
              )}
            </div>

            <div className="font-sketch-mono text-[8.5px] text-[#6c6a74]">
              CPU fallback runs llama-server on 127.0.0.1:{nativeSenses.port} (--parallel 2) and
              automatically unloads LiteRT so RAM is never doubled.
            </div>
          </div>
        )}

        {/* Continuous Live Eyes On / Pause Toggle (Default: On) */}
        <div className="pt-2 border-t border-[#242329]/12 flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="font-sketch-mono text-[10px] font-medium text-[#242329]">
              Live Eyes (Adaptive 350ms / 1s Vision Loop)
            </div>
            <div className="font-sketch-mono text-[8.8px] text-[#6c6a74]">
              Streams 192×192 JPEG POV frames to Slot 2 for perception, recall &amp; Active Inference
              (auto-pauses while Settings is open)
            </div>
          </div>
          <button
            type="button"
            role="switch"
            data-testid="toggle-live-eyes"
            aria-checked={nativeSenses.liveEyesEnabled}
            onClick={() => miNativeSenses.setLiveEyesEnabled(!nativeSenses.liveEyesEnabled)}
            className={`px-2.5 py-1 rounded-md border border-[#242329] font-sketch-mono text-[9.5px] font-medium shrink-0 cursor-pointer ${
              nativeSenses.liveEyesEnabled
                ? 'bg-[#265c3e] text-[#f8f7f3]'
                : 'bg-[#e5e2da] text-[#242329]'
            }`}
          >
            {nativeSenses.liveEyesEnabled ? 'On' : 'Pause'}
          </button>
        </div>
      </div>

      {mode !== 'slots_only' && (
        <>
      {/* =================================================================== */}
      {/* 4-TIER FLAGSHIP NEURAL ARCHITECTURE TELEMETRY (~9.48M PARAMS)       */}
      {/* =================================================================== */}
      <div className="p-2.5 rounded-lg bg-white border border-[#242329]/16 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 font-sketch-mono text-[10px] font-semibold text-[#242329]">
            <Layers className="w-3.5 h-3.5 text-[#313466]" />
            <span>Built-In 4-Tier Local Cortex (~{(cortex.totalHybridParams / 1_000_000).toFixed(2)}M)</span>
          </div>
          <span className="font-sketch-mono text-[9px] text-[#265c3e] font-medium">
            Always Online · 0ms Boot
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 font-sketch-mono text-[9px]">
          <div className="p-1.5 rounded-md bg-[#f8f7f3] border border-[#242329]/12 flex items-center justify-between gap-1.5">
            <span className="flex items-center gap-1 text-[#242329] truncate">
              <Zap className="w-3 h-3 text-[#313466] shrink-0" />
              <span>Tier A · Motor MoE</span>
            </span>
            <span className="text-[#313466] tabular-nums shrink-0">
              {topMotorExpert.shortName}
            </span>
          </div>

          <div className="p-1.5 rounded-md bg-[#f8f7f3] border border-[#242329]/12 flex items-center justify-between gap-1.5">
            <span className="flex items-center gap-1 text-[#242329] truncate">
              <Ear className="w-3 h-3 text-[#5a2f52] shrink-0" />
              <span>Tier B1 · Ears</span>
            </span>
            <span className="text-[#5a2f52] truncate">
              {cortex.earsLearnedSlangCount} slang · {cortex.earsAnchorsBackend === 'onnx' ? 'Native G2' : 'Local JS'}
            </span>
          </div>

          <div className="p-1.5 rounded-md bg-[#f8f7f3] border border-[#242329]/12 flex items-center justify-between gap-1.5">
            <span className="flex items-center gap-1 text-[#242329] truncate">
              <PenTool className="w-3 h-3 text-[#805224] shrink-0" />
              <span>Vision + Sketch</span>
            </span>
            <span className="text-[#805224] tabular-nums shrink-0">
              {cortex.visionTaughtDoodles.length} taught · {cortex.sketchConcepts.length} sketches
            </span>
          </div>

          <div className="p-1.5 rounded-md bg-[#f8f7f3] border border-[#242329]/12 flex items-center justify-between gap-1.5">
            <span className="flex items-center gap-1 text-[#242329] truncate">
              <Grid3X3 className="w-3 h-3 text-[#265c3e] shrink-0" />
              <span>Game &amp; Memory</span>
            </span>
            <span className="text-[#265c3e] tabular-nums shrink-0">
              {cortex.worldMemoriesCount} mems · {totalGamesPlayed} games
            </span>
          </div>
        </div>
      </div>

      {/* =================================================================== */}
      {/* OFFLINE-FIRST ROUTING & CONFIDENCE THRESHOLD                        */}
      {/* =================================================================== */}
      <div className="p-2.5 rounded-lg bg-white border border-[#242329]/16 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="font-sketch-mono text-[10px] font-semibold text-[#242329]">
              Offline-First Local Brain Routing
            </div>
            <div className="font-sketch-mono text-[8.8px] text-[#6c6a74]">
              Prefer Mi&apos;s native llama.cpp + 9.48M neural cortex before cloud fallback
            </div>
          </div>
          <button
            type="button"
            role="switch"
            data-testid="toggle-offline-first-brain"
            aria-checked={offlineFirstRouting}
            onClick={() =>
              worldStore.updateSettings({ offlineFirstRouting: !offlineFirstRouting })
            }
            className={`px-2.5 py-1 rounded-md border border-[#242329] font-sketch-mono text-[9.5px] shrink-0 cursor-pointer ${
              offlineFirstRouting
                ? 'bg-[#313466] text-[#f8f7f3]'
                : 'bg-[#e5e2da] text-[#242329]'
            }`}
          >
            {offlineFirstRouting ? 'On' : 'Off'}
          </button>
        </div>

        <div className="space-y-0.5">
          <label
            htmlFor="offline-confidence-threshold"
            className="flex items-center justify-between font-sketch-mono text-[9px] text-[#6c6a74]"
          >
            <span>Local Intent Confidence Threshold</span>
            <span className="tabular-nums text-[#242329] font-semibold">
              {Math.round(earsEscalationThreshold * 100)}%
            </span>
          </label>
          <input
            id="offline-confidence-threshold"
            type="range"
            min={35}
            max={90}
            step={5}
            value={Math.round(earsEscalationThreshold * 100)}
            onChange={(e) =>
              worldStore.updateSettings({
                earsEscalationThreshold: Number(e.target.value) / 100,
              })
            }
            className="w-full h-1.5 accent-[#313466]"
          />
        </div>
      </div>

      {/* =================================================================== */}
      {/* LIVE DISTILLATION DATASET CAPTURE MODE                              */}
      {/* =================================================================== */}
      <div
        data-testid="distillation-mode-card"
        className="p-2.5 rounded-lg bg-white border border-[#242329]/16 space-y-2"
      >
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <div className="font-sketch-mono text-[10px] font-semibold text-[#242329]">
              Record Gold Turns (Distillation)
            </div>
            <div className="font-sketch-mono text-[8.8px] text-[#6c6a74]">
              Save exact Mi prompt + JSON turns for fine-tuning · export JSONL in Settings → Files
            </div>
          </div>
          <span
            data-testid="mind-distillation-count"
            className="px-1.5 py-0.5 rounded bg-[#faf6ef] border border-[#242329]/20 font-sketch-mono text-[8.5px] font-semibold text-[#313466] tabular-nums shrink-0"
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
            className={`px-2 py-1.5 rounded-md border font-sketch-mono text-[9.5px] font-medium cursor-pointer transition-colors ${
              distillation.mode === 'starred_only'
                ? 'bg-[#242329] text-[#f8f7f3] border-[#242329]'
                : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/20 hover:bg-[#ebe7dc]'
            }`}
          >
            Starred Only (Default)
          </button>
          <button
            type="button"
            data-testid="distillation-mode-auto"
            aria-pressed={distillation.mode === 'auto_cloud'}
            onClick={() => miDistillationStore.setMode('auto_cloud')}
            className={`px-2 py-1.5 rounded-md border font-sketch-mono text-[9.5px] font-medium cursor-pointer transition-colors ${
              distillation.mode === 'auto_cloud'
                ? 'bg-[#313466] text-[#f8f7f3] border-[#313466]'
                : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/20 hover:bg-[#ebe7dc]'
            }`}
          >
            Auto-Save Cloud API Turns
          </button>
        </div>
      </div>

      {/* =================================================================== */}
      {/* LAST-TURN INSPECTOR + ACTIVE GAME & BOND TELEMETRY                  */}
      {/* =================================================================== */}
      <div
        data-testid="cortex-last-turn-inspector"
        className="p-2.5 rounded-lg bg-white border border-[#242329]/16 space-y-1.5"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 font-sketch-mono text-[9.5px] font-semibold text-[#242329] min-w-0">
            <Eye className="w-3.5 h-3.5 text-[#313466] shrink-0" />
            <span className="truncate">
              Last-Turn Inspector{lastTurn ? ` (#${lastTurn.turnSeq})` : ''}
            </span>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            {gameBrain.activeKind !== 'none' && (
              <span className="px-1.5 py-0.5 rounded bg-[#313466]/10 text-[#313466] font-sketch-mono text-[8.3px] font-semibold">
                {gameBrain.activeKind === 'twenty_questions'
                  ? `20Q · T${gameBrain.twentyQ.turnCount}`
                  : gameBrain.activeKind.replace(/_/g, ' ')}
              </span>
            )}
            <span className="px-1.5 py-0.5 rounded bg-[#f8f7f3] border border-[#242329]/15 text-[#43414c] font-sketch-mono text-[8.3px]">
              {resolveBondTier(bondProfile).label}
            </span>
            <button
              type="button"
              data-testid="toggle-turn-inspector-btn"
              onClick={() => setInspectorOpen((v) => !v)}
              className="px-1.5 py-0.5 rounded bg-[#f8f7f3] hover:bg-[#e8e4da] border border-[#242329]/20 font-sketch-mono text-[8.5px] text-[#242329] cursor-pointer"
            >
              {inspectorOpen ? 'Hide' : 'Inspect'}
            </button>
          </div>
        </div>

        {inspectorOpen && (
          <div className="rounded-md bg-[#f8f7f3] border border-[#242329]/12 p-2 font-sketch-mono text-[8.6px] text-[#242329] space-y-1">
            {!lastTurn ? (
              <div className="text-[#6c6a74]">
                Send a message with Slot 1 active to inspect exact prompt budget, game state, memories, and guards.
              </div>
            ) : (
              <>
                <div className="flex flex-wrap gap-x-2 gap-y-0.5 text-[#313466] font-semibold">
                  <span>{lastTurn.engine} ({lastTurn.backend})</span>
                  <span>· {lastTurn.latencyMs}ms</span>
                  {lastTurn.tokensPerSec && <span>· ~{lastTurn.tokensPerSec} tok/s</span>}
                  <span>· ~{lastTurn.promptTokensEst} prompt tok</span>
                  <span>· preset: {lastTurn.presetId}</span>
                </div>
                <div>
                  <span className="text-[#6c6a74]">User: </span>
                  <span>{lastTurn.userText}</span>
                </div>
                <div>
                  <span className="text-[#6c6a74]">Parsed: </span>
                  <span>
                    expr={lastTurn.parsedExpr ?? 'none'} · act={lastTurn.parsedAction} · echoSim={lastTurn.antiEchoSim.toFixed(2)}
                    {lastTurn.retryAdopted ? ' · RETRY ADOPTED' : ''}
                    {lastTurn.trimmedHistoryTurns > 0 ? ` · trimmed=${lastTurn.trimmedHistoryTurns} turns` : ''}
                  </span>
                </div>
                {lastTurn.guardsFired.length > 0 && (
                  <div className="text-[#805224]">
                    <span>Guards: </span>
                    <span>{lastTurn.guardsFired.join(', ')}</span>
                  </div>
                )}
                {lastTurn.activeGameLine && (
                  <div className="text-[#265c3e]">
                    <span>Game: </span>
                    <span>{lastTurn.activeGameLine}</span>
                  </div>
                )}
                {lastTurn.recalledMemories.length > 0 && (
                  <div>
                    <span className="text-[#6c6a74]">Memories: </span>
                    <span>{lastTurn.recalledMemories.join(' | ')}</span>
                  </div>
                )}
                {lastTurn.liveSceneText && (
                  <pre className="whitespace-pre-wrap break-words text-[8.2px] text-[#43414c] bg-white/80 rounded p-1.5 border border-[#242329]/10">
                    {lastTurn.liveSceneText}
                  </pre>
                )}
              </>
            )}
          </div>
        )}
      </div>

      {/* =================================================================== */}
      {/* RUNTIME LOG (NATIVE SIDECARS, EYES/EARS PULSES, TRANSFERS)          */}
      {/* =================================================================== */}
      <div
        data-testid="cortex-runtime-log-card"
        className="p-2.5 rounded-lg bg-white border border-[#242329]/16 space-y-1.5"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 font-sketch-mono text-[9.5px] font-semibold text-[#242329]">
            <Terminal className="w-3.5 h-3.5 text-[#313466]" />
            <span>Runtime Log ({cortex.onnx.runtimeLogs.length})</span>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              data-testid="toggle-verbose-log-btn"
              onClick={() => {
                onnxSenses.setVerboseDiagnostics(!cortex.onnx.verboseDiagnostics);
              }}
              className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[8.8px] inline-flex items-center gap-1 cursor-pointer ${
                cortex.onnx.verboseDiagnostics
                  ? 'bg-[#313466] text-[#f8f7f3] border-[#313466]'
                  : 'bg-[#f8f7f3] hover:bg-[#e8e4da] text-[#6c6a74] border-[#242329]/20'
              }`}
              title="Log every prompt, embedding, memory score, cortex state, guard, and retry"
            >
              <span>{cortex.onnx.verboseDiagnostics ? 'Verbose: ON' : 'Verbose: OFF'}</span>
            </button>
            <button
              type="button"
              data-testid="copy-runtime-log-btn"
              onClick={() => void handleCopyRuntimeLog()}
              className="px-1.5 py-0.5 rounded bg-[#f8f7f3] hover:bg-[#e8e4da] border border-[#242329]/20 font-sketch-mono text-[8.8px] text-[#242329] inline-flex items-center gap-1 cursor-pointer"
            >
              {copiedLog ? <Check className="w-2.5 h-2.5 text-[#265c3e]" /> : <Copy className="w-2.5 h-2.5" />}
              <span>{copiedLog ? 'Copied' : `Copy All (${cortex.onnx.runtimeLogs.length})`}</span>
            </button>
            <button
              type="button"
              data-testid="clear-runtime-log-btn"
              onClick={() => {
                onnxSenses.clearRuntimeLogs();
              }}
              className="px-1.5 py-0.5 rounded bg-[#f8f7f3] hover:bg-[#e8e4da] border border-[#242329]/20 font-sketch-mono text-[8.8px] text-[#6c6a74] inline-flex items-center gap-1 cursor-pointer"
            >
              <RefreshCw className="w-2.5 h-2.5" />
              <span>Clear</span>
            </button>
          </div>
        </div>

        <div
          data-testid="cortex-runtime-log-lines"
          className="max-h-72 overflow-y-auto sketch-scroll rounded-md bg-[#f8f7f3] border border-[#242329]/12 p-2 font-sketch-mono text-[8.6px] space-y-0.5"
        >
          {cortex.onnx.runtimeLogs.length === 0 ? (
            <div className="text-[#6c6a74]">No runtime events logged yet.</div>
          ) : (
            cortex.onnx.runtimeLogs
              .slice(-120)
              .reverse()
              .map((entry) => (
                <div
                  key={entry.id}
                  className={`leading-snug break-words whitespace-pre-wrap ${
                    entry.level === 'error'
                      ? 'text-[#8f3636]'
                      : entry.level === 'warn'
                        ? 'text-[#805224]'
                        : entry.level === 'ok'
                          ? 'text-[#265c3e]'
                          : 'text-[#3a3842]'
                  }`}
                >
                  {formatRuntimeLogLine(entry)}
                </div>
              ))
          )}
        </div>
      </div>
        </>
      )}
    </div>
  );
}
