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
  Upload,
  Zap,
} from 'lucide-react';
import { useBrainSnapshot } from '../brain/miBrainRuntime';
import { useCortexSnapshot } from '../brain/miCortexRuntime';
import { EXPERT_META } from '../brain/miNeuralBrain';
import { formatRuntimeLogLine, onnxSenses } from '../brain/onnxSenses';
import { useWorldStore, worldStore } from '../store/worldStore';
import {
  formatGgufProgress,
  formatGgufSize,
  miNativeLlm,
  NATIVE_GGUF_MODELS,
  useNativeLlmSnapshot,
  type NativeGgufModelState,
  type NativeLlmDiagnosticResult,
} from '../brain/miNativeLlm';
import {
  LITERT_SENSES_CATALOG,
  miNativeSenses,
  NATIVE_SENSES_APPROX_TOTAL_MB,
  NATIVE_SENSES_FILES,
  useNativeSensesSnapshot,
  type LiteRtPreferredBackend,
  type NativeSensesSnapshot,
} from '../brain/miNativeSenses';
import {
  miDistillationStore,
  useDistillationSnapshot,
} from '../brain/miDistillationStore';

function formatSlot1Badge(
  model: NativeGgufModelState,
  isNativePlatform: boolean,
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

const LITERT_BACKEND_OPTIONS: ReadonlyArray<{
  id: LiteRtPreferredBackend;
  label: string;
}> = [
  { id: 'auto', label: 'Auto' },
  { id: 'npu', label: 'NPU' },
  { id: 'gpu', label: 'GPU' },
  { id: 'cpu', label: 'CPU' },
];

function formatSlot2Badge(nativeSenses: NativeSensesSnapshot): { text: string; tone: string } {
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
  const [testingLlm, setTestingLlm] = useState(false);
  const [llmTestResult, setLlmTestResult] = useState<NativeLlmDiagnosticResult | null>(null);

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

  // Lazy read-only scan of native GGUF files on disk whenever Settings -> Mind mounts
  useEffect(() => {
    void miNativeLlm.scanDiskModels();
    void miNativeSenses.scanDiskFiles();
  }, []);

  const topMotorExpertIdx = brain.expertWeights.reduce(
    (best, w, i, arr) => (w > arr[best] ? i : best),
    0,
  );
  const topMotorExpert = EXPERT_META[topMotorExpertIdx] ?? EXPERT_META[0];
  const totalGamesPlayed =
    cortex.gameStats.wins + cortex.gameStats.losses + cortex.gameStats.draws;

  const slot2Badge = formatSlot2Badge(nativeSenses);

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
                127.0.0.1:{nativeLlm.port} · n_ctx={nativeLlm.nCtx} · {nativeLlm.nThreads} threads ·
                JSON Schema Cognitive Packet
              </div>
            </div>
          </div>
          <div className="flex items-center gap-1.5 shrink-0 flex-wrap justify-end">
            {nativeLlm.activeModelLabel && (
              <span
                data-testid="slot1-active-pill"
                className="px-1.5 py-0.5 rounded bg-[#e8f4ec] border border-[#265c3e]/35 font-sketch-mono text-[8.5px] font-semibold text-[#265c3e] shrink-0"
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
            <div className="flex items-center justify-between gap-2 font-semibold tabular-nums">
              <span>
                {llmTestResult.ok ? 'PASS' : 'INFO'}
                {llmTestResult.modelLabel ? ` · ${llmTestResult.modelLabel}` : ''}
                {llmTestResult.httpStatus !== null ? ` · HTTP ${llmTestResult.httpStatus}` : ''}
                {llmTestResult.attemptUsed ? ` · Attempt ${llmTestResult.attemptUsed}` : ''}
              </span>
              {llmTestResult.latencyMs > 0 && <span>{llmTestResult.latencyMs}ms</span>}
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

        {/* Catalog LLM Models */}
        <div className="space-y-2">
          {NATIVE_GGUF_MODELS.map((spec) => {
            const st = nativeLlm.models[spec.id];
            const badge = formatSlot1Badge(st, nativeLlm.isNativePlatform);
            const anotherBusy =
              (nativeLlm.busyModelKey !== null && nativeLlm.busyModelKey !== spec.id) ||
              nativeLlm.busyCustomFilename !== null;
            const isActive = nativeLlm.activeModelKey === spec.id && st.status === 'ready';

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
                        className="h-full rounded-full bg-[#313466] transition-all duration-200"
                        style={{ width: `${Math.max(3, st.progressPercent)}%` }}
                      />
                    </div>
                    <div className="flex items-center justify-between font-sketch-mono text-[8.5px] text-[#313466] tabular-nums">
                      <span>{formatGgufProgress(st.downloadedBytes, st.totalBytes).label}</span>
                      <span>{st.progressPercent}%</span>
                    </div>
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
                    <span className="font-sketch-mono text-[9.5px] text-[#313466]">
                      Streaming to private models/ folder...
                    </span>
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
                Hybrid 768-D Text + Vision · LiteRT Hardware (NPU → GPU → CPU) or llama.cpp CPU
                fallback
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
              Hybrid · Auto NPU → GPU → CPU · 388 MB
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
                      : 'text-[#6c6a74]'
                  }`}
                >
                  {nativeSenses.liteRtCatalogOnDisk
                    ? formatGgufSize(
                        nativeSenses.liteRtDiskFiles.find((f) => f.isOfficialCatalog)?.sizeBytes ||
                          0,
                      )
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
                    className="h-full rounded-full bg-[#313466] transition-all duration-200"
                    style={{ width: `${Math.max(3, nativeSenses.progressPercent)}%` }}
                  />
                </div>
                <div className="flex items-center justify-between font-sketch-mono text-[8.5px] text-[#313466] tabular-nums">
                  <span className="truncate">
                    {nativeSenses.activeFile || 'Downloading .litertlm...'}
                  </span>
                  <span className="shrink-0">
                    {formatGgufProgress(nativeSenses.downloadedBytes, nativeSenses.totalBytes).label}
                  </span>
                </div>
              </div>
            )}

            {nativeSenses.lastError && (
              <div className="font-sketch-mono text-[9px] text-[#8f3636] break-words">
                {nativeSenses.lastError}
              </div>
            )}

            {/* LiteRT Controls */}
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <div className="flex items-center gap-1.5 flex-wrap">
                {nativeSenses.status === 'downloading' ? (
                  <span className="font-sketch-mono text-[9.5px] text-[#313466]">
                    Streaming .litertlm bundle to disk...
                  </span>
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

                {!nativeSenses.liteRtCatalogOnDisk && nativeSenses.liteRtDiskFiles.length > 0 && (
                  <button
                    type="button"
                    disabled={!nativeSenses.isNativePlatform || nativeSenses.status === 'downloading'}
                    onClick={() => void miNativeSenses.downloadLiteRtModel()}
                    className="px-2 py-1 rounded-md bg-[#f8f7f3] border border-[#242329]/22 text-[#242329] hover:bg-[#ebe7dc] disabled:opacity-40 font-sketch-mono text-[9px] inline-flex items-center gap-1 cursor-pointer"
                  >
                    <Download className="w-2.5 h-2.5" />
                    <span>Official 388 MB</span>
                  </button>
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

            <div className="font-sketch-mono text-[8.5px] text-[#6c6a74]">
              Tip: Import Qualcomm-compiled .litertlm bundles in Settings → Files for direct NPU
              acceleration. Starting LiteRT automatically stops llama.cpp Slot 2.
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
                        present ? 'text-[#265c3e] font-semibold' : 'text-[#6c6a74]'
                      }`}
                    >
                      {present && disk ? formatGgufSize(disk.sizeBytes) : `~${spec.approxSizeMb} MB`}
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
                    className="h-full rounded-full bg-[#5a2f52] transition-all duration-200"
                    style={{ width: `${Math.max(3, nativeSenses.progressPercent)}%` }}
                  />
                </div>
                <div className="flex items-center justify-between font-sketch-mono text-[8.5px] text-[#5a2f52] tabular-nums">
                  <span className="truncate">
                    {nativeSenses.activeFile || 'Downloading GGUF...'}
                  </span>
                  <span className="shrink-0">
                    {formatGgufProgress(nativeSenses.downloadedBytes, nativeSenses.totalBytes).label}
                  </span>
                </div>
              </div>
            )}

            {nativeSenses.lastError && (
              <div className="font-sketch-mono text-[9px] text-[#8f3636] break-words">
                {nativeSenses.lastError}
              </div>
            )}

            {/* llama.cpp Fallback Controls + Live Latency Readout */}
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <div className="flex items-center gap-1.5 flex-wrap">
                {nativeSenses.status === 'downloading' ? (
                  <span className="font-sketch-mono text-[9.5px] text-[#5a2f52]">
                    Streaming EmbeddingGemma 2 GGUF to disk...
                  </span>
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
              Save exact Yumi prompt + JSON turns for fine-tuning · export JSONL in Settings → Files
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
              data-testid="copy-runtime-log-btn"
              onClick={() => void handleCopyRuntimeLog()}
              className="px-1.5 py-0.5 rounded bg-[#f8f7f3] hover:bg-[#e8e4da] border border-[#242329]/20 font-sketch-mono text-[8.8px] text-[#242329] inline-flex items-center gap-1 cursor-pointer"
            >
              {copiedLog ? <Check className="w-2.5 h-2.5 text-[#265c3e]" /> : <Copy className="w-2.5 h-2.5" />}
              <span>{copiedLog ? 'Copied' : 'Copy'}</span>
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
          className="max-h-32 overflow-y-auto sketch-scroll rounded-md bg-[#f8f7f3] border border-[#242329]/12 p-2 font-sketch-mono text-[8.8px] space-y-0.5"
        >
          {cortex.onnx.runtimeLogs.length === 0 ? (
            <div className="text-[#6c6a74]">No runtime events logged yet.</div>
          ) : (
            cortex.onnx.runtimeLogs
              .slice(-24)
              .reverse()
              .map((entry) => (
                <div
                  key={entry.id}
                  className={`leading-snug break-words ${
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
