import { useEffect, useState } from 'react';
import {
  Brain,
  Download,
  HardDrive,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react';
import {
  loadAllTaughtDrawings,
  loadAllWorldMemories,
} from '../brain/brainStorage';
import { miCortexRuntime, useCortexSnapshot } from '../brain/miCortexRuntime';
import {
  formatGgufSize,
  miNativeLlm,
  useNativeLlmSnapshot,
} from '../brain/miNativeLlm';
import {
  miNativeSenses,
  useNativeSensesSnapshot,
} from '../brain/miNativeSenses';
import { onnxSenses } from '../brain/onnxSenses';

function formatQuotaLabel(quotaMb: number): string {
  if (quotaMb >= 1024) return `${(quotaMb / 1024).toFixed(1)} GB`;
  return `${quotaMb.toFixed(0)} MB`;
}

/**
 * Top-Level `Settings -> Files` ("Manage Files & Storage") Tab:
 * - Storage Overview Card (live navigator.storage.estimate + ONNX / WASM / IndexedDB breakdown + Refresh Scan)
 * - Downloaded ONNX Models List (every cached model, per-dtype chips, Active in RAM / Cached / Partial badge, individual Delete)
 * - Cache Rules & Cleanup Tools (Replace older quantization toggle, Auto-load cached senses toggle, Clean Partial, Clear All Model Caches)
 * - Mi's Brain & Taught Memories (IndexedDB) Card (clearly separated from ONNX cache, Export Taught Memories .json, double-confirm Reset Neural Weights)
 */
export function SettingsFilesTab() {
  const cortex = useCortexSnapshot();
  const nativeLlm = useNativeLlmSnapshot();
  const nativeSenses = useNativeSensesSnapshot();
  const cacheReport = cortex.onnx.cacheReport;

  const [refreshingCache, setRefreshingCache] = useState(false);
  const [confirmDeleteModelId, setConfirmDeleteModelId] = useState<string | null>(null);
  const [deletingModelId, setDeletingModelId] = useState<string | null>(null);
  const [deletingDtypeKey, setDeletingDtypeKey] = useState<string | null>(null);
  const [confirmDeleteGguf, setConfirmDeleteGguf] = useState<string | null>(null);
  const [deletingGguf, setDeletingGguf] = useState<string | null>(null);
  const [confirmDeleteSensesGguf, setConfirmDeleteSensesGguf] = useState<string | null>(null);
  const [deletingSensesGguf, setDeletingSensesGguf] = useState<string | null>(null);
  const [cleaningPartial, setCleaningPartial] = useState(false);
  const [confirmClearAll, setConfirmClearAll] = useState(false);
  const [exportFeedback, setExportFeedback] = useState<string | null>(null);
  const [resetStep, setResetStep] = useState<0 | 1 | 2>(0);
  const [resettingWeights, setResettingWeights] = useState(false);

  // Lazy read-only disk cache & native GGUF scan ONLY when Files tab opens (ZERO network calls)
  useEffect(() => {
    void onnxSenses.refreshCacheInspection();
    void miNativeLlm.scanDiskModels();
    void miNativeSenses.scanDiskFiles();
  }, []);

  const presentNativeSensesFiles = nativeSenses.diskFiles.filter((f) => f.sizeBytes > 0);
  const combinedNativeGgufBytes = nativeLlm.totalDiskBytes + nativeSenses.totalDiskBytes;
  const combinedNativeGgufCount = nativeLlm.diskFiles.length + presentNativeSensesFiles.length;

  const neuralWeightsMb = (cortex.totalHybridParams * 4) / (1024 * 1024);
  const partialOrOrphanCount =
    cacheReport.partialModelIds.length + cacheReport.orphanedUrls.length;

  const isModelLoadedInRam = (modelId: string): boolean =>
    (cortex.onnx.ears.status === 'ready' && cortex.onnx.ears.modelId === modelId) ||
    (cortex.onnx.eyes.status === 'ready' && cortex.onnx.eyes.modelId === modelId) ||
    (cortex.onnx.unified.status === 'ready' && cortex.onnx.unified.modelId === modelId) ||
    (cortex.onnx.localLlmModel !== 'none' &&
      cortex.onnx.llm.status === 'ready' &&
      cortex.onnx.llm.modelId === modelId);

  const handleRefreshScan = async () => {
    setRefreshingCache(true);
    try {
      await Promise.all([
        onnxSenses.refreshCacheInspection(),
        miNativeLlm.scanDiskModels(),
        miNativeSenses.scanDiskFiles(),
      ]);
    } finally {
      setRefreshingCache(false);
    }
  };

  const handleConfirmDeleteGguf = async (filename: string) => {
    setDeletingGguf(filename);
    try {
      await miNativeLlm.deleteDiskFile(filename);
    } finally {
      setDeletingGguf(null);
      setConfirmDeleteGguf(null);
    }
  };

  const handleConfirmDeleteSensesGguf = async (filename: string) => {
    setDeletingSensesGguf(filename);
    try {
      await miNativeSenses.deleteDiskFile(filename);
    } finally {
      setDeletingSensesGguf(null);
      setConfirmDeleteSensesGguf(null);
    }
  };

  const handleConfirmDeleteModel = async (modelId: string) => {
    setDeletingModelId(modelId);
    try {
      await onnxSenses.deleteCachedModel(modelId);
    } finally {
      setDeletingModelId(null);
      setConfirmDeleteModelId(null);
    }
  };

  const handleDeleteSingleDtype = async (modelId: string, dtype: string) => {
    const key = `${modelId}:${dtype}`;
    setDeletingDtypeKey(key);
    try {
      await onnxSenses.deleteCachedModelDtype(modelId, dtype);
    } finally {
      setDeletingDtypeKey(null);
    }
  };

  const handleCleanPartial = async () => {
    setCleaningPartial(true);
    try {
      await onnxSenses.cleanPartialCachedFiles();
    } finally {
      setCleaningPartial(false);
    }
  };

  const handleClearAllCaches = async () => {
    setConfirmClearAll(false);
    await onnxSenses.clearCachedModels();
  };

  const handleExportTaughtMemories = async () => {
    try {
      const [taughtDrawings, worldMemories] = await Promise.all([
        loadAllTaughtDrawings(),
        loadAllWorldMemories(),
      ]);
      const payload = {
        schema: 'mi-taught-memories-v1',
        exportedAt: new Date().toISOString(),
        counts: {
          taughtDrawings: taughtDrawings.length,
          worldMemories: worldMemories.length,
          learnedSlang: cortex.earsLearnedSlang.length,
          likedTopics: cortex.episodicLikedTopics.length,
        },
        taughtDrawings: taughtDrawings.map((d) => ({
          id: d.id,
          label: d.label,
          sampleCount: d.sampleCount,
          strokes: d.strokes,
          thumbnailDataUrl: d.thumbnailDataUrl,
          createdAt: d.createdAt,
          updatedAt: d.updatedAt,
        })),
        worldMemories: worldMemories.map((m) => ({
          id: m.id,
          kind: m.kind,
          objectId: m.objectId ?? null,
          label: m.label,
          text: m.text,
          createdAt: m.createdAt,
          updatedAt: m.updatedAt,
        })),
        learnedSlang: cortex.earsLearnedSlang,
        likedTopics: cortex.episodicLikedTopics,
      };
      const blob = new Blob([JSON.stringify(payload, null, 2)], {
        type: 'application/json',
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `mi-taught-memories-${new Date().toISOString().slice(0, 10)}.json`;
      a.click();
      URL.revokeObjectURL(url);
      setExportFeedback(
        `Exported ${taughtDrawings.length} drawings, ${worldMemories.length} facts & ${cortex.earsLearnedSlang.length} slang phrases.`,
      );
    } catch {
      setExportFeedback('Could not export taught memories.');
    }
  };

  const handleFinalResetWeights = async () => {
    setResettingWeights(true);
    try {
      await miCortexRuntime.resetAllBrainsToNewborn();
      setExportFeedback('Reset Mi’s ~9.2M neural weights back to fresh newborn instincts.');
    } finally {
      setResettingWeights(false);
      setResetStep(0);
    }
  };

  const usagePct =
    cacheReport.storageEstimate.supported && cacheReport.storageEstimate.quotaBytes > 0
      ? Math.max(
          2,
          Math.min(
            100,
            (cacheReport.storageEstimate.usageBytes / cacheReport.storageEstimate.quotaBytes) *
              100,
          ),
        )
      : 0;

  return (
    <div data-testid="settings-files-tab" className="space-y-4">
      {/* Section Header */}
      <div className="px-1 pt-0.5 flex items-center justify-between gap-2">
        <div className="min-w-0">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-[#242329]">
            Manage Files &amp; Storage
          </h3>
          <p className="font-sketch-mono text-[10px] text-[#6b5e51]">
            offline ONNX caches, quantization rules &amp; IndexedDB memories
          </p>
        </div>
        <button
          type="button"
          data-testid="refresh-cache-btn"
          disabled={refreshingCache}
          onClick={() => void handleRefreshScan()}
          className="px-2 py-1 rounded-lg bg-white border border-[#242329]/25 hover:bg-[#e5e2da] disabled:opacity-50 font-sketch-mono text-[10px] text-[#242329] inline-flex items-center gap-1 shrink-0 cursor-pointer"
        >
          <RefreshCw className={`w-3 h-3 ${refreshingCache ? 'animate-spin' : ''}`} />
          <span>Refresh Scan</span>
        </button>
      </div>

      {/* 1. Storage Overview Card */}
      <section
        data-testid="files-storage-overview"
        className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-2.5"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <HardDrive className="w-4 h-4 text-[#313466] shrink-0" />
            <div className="text-sm font-medium text-[#242329]">Storage Overview</div>
          </div>
          {cortex.onnx.storagePersisted && (
            <span className="px-1.5 py-0.5 rounded bg-[#e8f4ec] border border-[#265c3e]/25 font-sketch-mono text-[9px] text-[#265c3e] shrink-0">
              Persistent
            </span>
          )}
        </div>

        {/* Browser Quota Bar */}
        <div className="p-2.5 rounded-lg bg-[#faf6ef] border border-[#242329]/15 space-y-1.5 font-sketch-mono text-[10px]">
          <div className="flex items-center justify-between gap-2 text-[#242329]">
            <span>Browser Storage Quota</span>
            <span data-testid="storage-estimate-summary" className="tabular-nums font-semibold">
              {cacheReport.storageEstimate.supported
                ? `${cacheReport.storageEstimate.usageMb.toFixed(1)} MB / ${formatQuotaLabel(
                    cacheReport.storageEstimate.quotaMb,
                  )}`
                : `${cacheReport.totalCacheMb.toFixed(1)} MB cached`}
            </span>
          </div>
          <div className="h-1.5 w-full rounded-full bg-[#e5e0d5] overflow-hidden">
            <div
              className="h-full bg-[#313466] transition-all duration-200"
              style={{ width: `${usagePct > 0 ? usagePct : 2}%` }}
            />
          </div>
        </div>

        {/* 3-Category Breakdown */}
        <div className="divide-y divide-[#242329]/10 font-sketch-mono text-[10px]">
          <div className="py-1.5 flex items-center justify-between gap-2">
            <span className="text-[#43414c]">
              Cached ONNX Models (transformers-cache)
            </span>
            <span
              data-testid="files-onnx-models-size"
              className="tabular-nums font-semibold text-[#242329] shrink-0"
            >
              {cacheReport.totalModelMb.toFixed(1)} MB ({cacheReport.models.length}{' '}
              {cacheReport.models.length === 1 ? 'model' : 'models'})
            </span>
          </div>
          <div className="py-1.5 flex items-center justify-between gap-2">
            <span className="text-[#43414c]">WASM Runtime Cache (.wasm / .mjs)</span>
            <span
              data-testid="files-wasm-runtime-size"
              className="tabular-nums font-semibold text-[#242329] shrink-0"
            >
              {cacheReport.runtimeMb.toFixed(1)} MB
            </span>
          </div>
          <div className="py-1.5 flex items-center justify-between gap-2">
            <span className="text-[#43414c]">
              Native APK GGUF Models (Brain + Unified Senses)
            </span>
            <span
              data-testid="files-native-gguf-size"
              className="tabular-nums font-semibold text-[#242329] shrink-0"
            >
              {formatGgufSize(combinedNativeGgufBytes)} ({combinedNativeGgufCount}{' '}
              {combinedNativeGgufCount === 1 ? 'file' : 'files'})
            </span>
          </div>
          <div className="py-1.5 flex items-center justify-between gap-2">
            <span className="text-[#43414c]">
              Mi&apos;s Brain &amp; Taught Memories (IndexedDB)
            </span>
            <span
              data-testid="files-indexeddb-size"
              className="tabular-nums font-semibold text-[#313466] shrink-0"
            >
              ~{neuralWeightsMb.toFixed(1)} MB · {cortex.visionTaughtDoodles.length} doodles ·{' '}
              {cortex.worldMemoriesCount} facts
            </span>
          </div>
        </div>
      </section>

      {/* 2. Native APK Brain Files (GGUF) */}
      <section
        data-testid="native-gguf-files-section"
        className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-2.5"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="text-sm font-medium text-[#242329]">
            Native APK Brain Files (GGUF)
          </div>
          <span className="font-sketch-mono text-[10px] text-[#6c6a74] tabular-nums">
            {formatGgufSize(nativeLlm.totalDiskBytes)} on disk
          </span>
        </div>

        {nativeLlm.diskFiles.length === 0 ? (
          <div
            data-testid="native-gguf-files-empty"
            className="p-3 rounded-lg bg-[#faf6ef] border border-[#242329]/12 font-sketch-mono text-[10px] text-[#6c6876] text-center"
          >
            {nativeLlm.isNativePlatform
              ? 'No native .gguf models stored in Directory.Data/models yet. Download 1.2B–2.6B brains from the Mind tab.'
              : 'Native APK storage (Directory.Data/models/*.gguf) — manage downloaded 1.2B–2.6B GGUF files here inside the Android APK build.'}
          </div>
        ) : (
          <div data-testid="native-gguf-files-list" className="space-y-2">
            {nativeLlm.diskFiles.map((file) => {
              const isConfirming = confirmDeleteGguf === file.filename;
              const isDeleting = deletingGguf === file.filename;
              return (
                <div
                  key={file.filename}
                  data-testid={`native-gguf-file-${file.filename}`}
                  className="p-2.5 rounded-lg bg-[#faf9f5] border border-[#242329]/14 space-y-1.5"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0 flex-1 space-y-0.5">
                      <div className="text-xs font-medium text-[#242329] truncate">
                        {file.displayName}
                      </div>
                      <div className="font-sketch-mono text-[9.5px] text-[#6c6a74] truncate">
                        models/{file.filename} · {formatGgufSize(file.sizeBytes)}
                      </div>
                    </div>
                    <span
                      className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[9px] font-medium shrink-0 ${
                        file.isLoaded
                          ? 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/30'
                          : 'bg-[#e8f0fa] text-[#264b7a] border-[#264b7a]/30'
                      }`}
                    >
                      {file.isLoaded ? 'Active in C++ RAM' : 'On Disk'}
                    </span>
                  </div>

                  <div className="flex items-center justify-end gap-1.5">
                    {isConfirming ? (
                      <>
                        <button
                          type="button"
                          disabled={isDeleting}
                          onClick={() => void handleConfirmDeleteGguf(file.filename)}
                          className="px-2 py-1 rounded bg-[#8f3636] text-[#f8f7f3] hover:bg-[#732a2a] disabled:opacity-50 font-sketch-mono text-[9.5px] cursor-pointer"
                        >
                          {isDeleting ? 'Deleting...' : `Confirm Delete (${formatGgufSize(file.sizeBytes)})`}
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteGguf(null)}
                          className="px-2 py-1 rounded bg-white border border-[#242329]/25 text-[#242329] hover:bg-[#e5e2da] font-sketch-mono text-[9.5px] cursor-pointer"
                        >
                          Cancel
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        data-testid={`delete-native-gguf-${file.filename}`}
                        onClick={() => setConfirmDeleteGguf(file.filename)}
                        className="px-2 py-1 rounded bg-[#faecea] border border-[#8f3636]/30 text-[#8f3636] hover:bg-[#f4dad6] font-sketch-mono text-[9.5px] inline-flex items-center gap-1 cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" />
                        <span>Delete</span>
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* 2B. Native APK Unified Senses Files (EmbeddingGemma 2 GGUF + Vision mmproj) */}
      <section
        data-testid="native-senses-gguf-section"
        className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-2.5"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="text-sm font-medium text-[#242329]">
            Native APK Unified Senses (EmbeddingGemma 2 GGUF)
          </div>
          <span className="font-sketch-mono text-[10px] text-[#6c6a74] tabular-nums">
            {formatGgufSize(nativeSenses.totalDiskBytes)} on disk
          </span>
        </div>

        {presentNativeSensesFiles.length === 0 ? (
          <div
            data-testid="native-senses-gguf-empty"
            className="p-3 rounded-lg bg-[#faf6ef] border border-[#242329]/12 font-sketch-mono text-[10px] text-[#6c6876] text-center"
          >
            {nativeSenses.isNativePlatform
              ? 'No native EmbeddingGemma 2 GGUF / mmproj files on disk yet. Download them from Settings -> Mind.'
              : 'Native APK Unified Senses (models/embeddinggemma-2-Q8_0.gguf + mmproj) — manage exact disk files here inside the Android APK build.'}
          </div>
        ) : (
          <div data-testid="native-senses-gguf-list" className="space-y-2">
            {presentNativeSensesFiles.map((file) => {
              const isConfirming = confirmDeleteSensesGguf === file.filename;
              const isDeleting = deletingSensesGguf === file.filename;
              return (
                <div
                  key={file.filename}
                  data-testid={`native-senses-file-${file.filename}`}
                  className="p-2.5 rounded-lg bg-[#faf9f5] border border-[#242329]/14 space-y-1.5"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0 flex-1 space-y-0.5">
                      <div className="text-xs font-medium text-[#242329] truncate">
                        {file.displayName}
                      </div>
                      <div className="font-sketch-mono text-[9.5px] text-[#6c6a74] truncate">
                        models/{file.filename} · {formatGgufSize(file.sizeBytes)}
                      </div>
                    </div>
                    <span
                      className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[9px] font-medium shrink-0 ${
                        file.isLoaded
                          ? 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/30'
                          : 'bg-[#e8f0fa] text-[#264b7a] border-[#264b7a]/30'
                      }`}
                    >
                      {file.isLoaded ? 'Active Sidecar (:18082)' : 'On Disk'}
                    </span>
                  </div>

                  <div className="flex items-center justify-end gap-1.5">
                    {isConfirming ? (
                      <>
                        <button
                          type="button"
                          disabled={isDeleting}
                          onClick={() => void handleConfirmDeleteSensesGguf(file.filename)}
                          className="px-2 py-1 rounded bg-[#8f3636] text-[#f8f7f3] hover:bg-[#732a2a] disabled:opacity-50 font-sketch-mono text-[9.5px] cursor-pointer"
                        >
                          {isDeleting
                            ? 'Deleting...'
                            : `Confirm Delete (${formatGgufSize(file.sizeBytes)})`}
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteSensesGguf(null)}
                          className="px-2 py-1 rounded bg-white border border-[#242329]/25 text-[#242329] hover:bg-[#e5e2da] font-sketch-mono text-[9.5px] cursor-pointer"
                        >
                          Cancel
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        data-testid={`delete-native-senses-${file.filename}`}
                        onClick={() => setConfirmDeleteSensesGguf(file.filename)}
                        className="px-2 py-1 rounded bg-[#faecea] border border-[#8f3636]/30 text-[#8f3636] hover:bg-[#f4dad6] font-sketch-mono text-[9.5px] inline-flex items-center gap-1 cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" />
                        <span>Delete</span>
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* 3. Downloaded ONNX Models List */}
      <section
        data-testid="downloaded-models-manager"
        className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-2.5"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="text-sm font-medium text-[#242329]">
            Downloaded ONNX Models
          </div>
          <span className="font-sketch-mono text-[10px] text-[#6c6a74] tabular-nums">
            {cacheReport.totalModelMb.toFixed(1)} MB on disk
          </span>
        </div>

        {cacheReport.models.length === 0 ? (
          <div
            data-testid="downloaded-models-empty"
            className="p-3 rounded-lg bg-[#faf6ef] border border-[#242329]/12 font-sketch-mono text-[10px] text-[#6c6876] text-center"
          >
            No ONNX models stored in transformers-cache yet. Download Unified EmbeddingGemma 2,
            Ears, Eyes, or Offline Voice from the Mind tab.
          </div>
        ) : (
          <div
            data-testid="downloaded-models-list"
            className="space-y-2 max-h-72 overflow-y-auto sketch-scroll pr-0.5"
          >
            {cacheReport.models.map((m) => {
              const loaded = isModelLoadedInRam(m.modelId);
              const isConfirming = confirmDeleteModelId === m.modelId;
              const isDeleting = deletingModelId === m.modelId;
              const statusLabel = loaded
                ? 'Active in RAM'
                : m.status === 'cached'
                  ? 'Cached on Disk'
                  : 'Partial / Incomplete';
              const statusTone = loaded
                ? 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/30'
                : m.status === 'cached'
                  ? 'bg-[#e8f0fa] text-[#264b7a] border-[#264b7a]/30'
                  : 'bg-[#fbf1df] text-[#805224] border-[#805224]/30';

              return (
                <div
                  key={m.modelId}
                  data-testid={`cached-model-row-${m.modelId}`}
                  className="p-2.5 rounded-lg bg-[#faf6ef] border border-[#2b2633]/18 space-y-1.5"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <div className="text-xs font-semibold text-[#242329] truncate">
                        {m.friendlyName}
                      </div>
                      <div className="font-sketch-mono text-[9px] text-[#6c6a74] truncate">
                        {m.modelId}
                      </div>
                    </div>
                    <span
                      className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[9px] font-medium shrink-0 ${statusTone}`}
                    >
                      {statusLabel}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-1.5 pt-0.5">
                    <div className="flex flex-wrap items-center gap-1 font-sketch-mono text-[9.5px] text-[#43414c] tabular-nums">
                      <span className="font-semibold text-[#242329]">
                        {m.sizeMb.toFixed(1)} MB
                      </span>
                      <span>
                        · {m.fileCount} {m.fileCount === 1 ? 'file' : 'files'}
                      </span>
                      {m.dtypes.length > 0 && (
                        <span className="inline-flex flex-wrap items-center gap-1">
                          {m.dtypes.map((d) => {
                            const dtypeBusy = deletingDtypeKey === `${m.modelId}:${d}`;
                            return (
                              <span
                                key={d}
                                className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-white border border-[#242329]/18 text-[9px] text-[#313466]"
                              >
                                <span>{d}</span>
                                {m.dtypes.length > 1 && (
                                  <button
                                    type="button"
                                    aria-label={`Delete ${d} weights for ${m.friendlyName}`}
                                    data-testid={`delete-dtype-${m.modelId}-${d}`}
                                    disabled={dtypeBusy}
                                    onClick={() => void handleDeleteSingleDtype(m.modelId, d)}
                                    className="text-[#8f3636] hover:bg-[#faecea] rounded px-0.5 cursor-pointer disabled:opacity-40"
                                  >
                                    <X className="w-2.5 h-2.5" />
                                  </button>
                                )}
                              </span>
                            );
                          })}
                        </span>
                      )}
                    </div>

                    {isConfirming ? (
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          data-testid={`confirm-delete-model-${m.modelId}`}
                          disabled={isDeleting}
                          onClick={() => void handleConfirmDeleteModel(m.modelId)}
                          className="px-2 py-0.5 rounded bg-[#8f3636] text-white hover:bg-[#732828] disabled:opacity-50 font-sketch-mono text-[9.5px] cursor-pointer"
                        >
                          {isDeleting ? 'Deleting...' : 'Confirm'}
                        </button>
                        <button
                          type="button"
                          disabled={isDeleting}
                          onClick={() => setConfirmDeleteModelId(null)}
                          className="px-2 py-0.5 rounded bg-white border border-[#242329]/25 text-[#242329] font-sketch-mono text-[9.5px] cursor-pointer"
                        >
                          Cancel
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        data-testid={`delete-model-btn-${m.modelId}`}
                        onClick={() => setConfirmDeleteModelId(m.modelId)}
                        className="px-2 py-0.5 rounded bg-white border border-[#8f3636]/30 text-[#8f3636] hover:bg-[#faecea] font-sketch-mono text-[9.5px] inline-flex items-center gap-1 shrink-0 cursor-pointer"
                      >
                        <Trash2 className="w-2.5 h-2.5" />
                        <span>Delete</span>
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* 3. Cache Rules & Cleanup Tools */}
      <section
        data-testid="files-cache-rules"
        className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3"
      >
        <div className="text-sm font-medium text-[#242329]">
          Cache Rules &amp; Cleanup Tools
        </div>

        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="text-xs font-medium text-[#242329]">
              Replace older quantization when switching dtype
            </div>
            <div className="font-sketch-mono text-[9.5px] text-[#6c6a74]">
              deletes old .onnx weight files for the same model so duplicates never pile up
            </div>
          </div>
          <button
            type="button"
            role="switch"
            data-testid="toggle-replace-older-quant"
            aria-checked={cortex.onnx.replaceOlderQuantization}
            onClick={() =>
              onnxSenses.setReplaceOlderQuantization(!cortex.onnx.replaceOlderQuantization)
            }
            className={`px-3 py-1 rounded-lg text-xs font-sketch-mono border border-[#242329] shrink-0 cursor-pointer ${
              cortex.onnx.replaceOlderQuantization
                ? 'bg-[#2e6b4e] text-[#f8f7f3]'
                : 'bg-[#e5e2da] text-[#242329]'
            }`}
          >
            {cortex.onnx.replaceOlderQuantization ? 'On' : 'Off'}
          </button>
        </div>

        <div className="border-t border-[#242329]/10 pt-2.5 flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="text-xs font-medium text-[#242329]">
              Auto-load cached Ears &amp; Eyes on startup
            </div>
            <div className="font-sketch-mono text-[9.5px] text-[#6c6a74]">
              loads already-cached models from disk automatically with zero network calls
            </div>
          </div>
          <button
            type="button"
            role="switch"
            data-testid="toggle-autoload-cached-senses"
            aria-checked={cortex.onnx.autoLoadCachedSenses}
            onClick={() =>
              onnxSenses.setAutoLoadCachedSenses(!cortex.onnx.autoLoadCachedSenses)
            }
            className={`px-3 py-1 rounded-lg text-xs font-sketch-mono border border-[#242329] shrink-0 cursor-pointer ${
              cortex.onnx.autoLoadCachedSenses
                ? 'bg-[#2e6b4e] text-[#f8f7f3]'
                : 'bg-[#e5e2da] text-[#242329]'
            }`}
          >
            {cortex.onnx.autoLoadCachedSenses ? 'On' : 'Off'}
          </button>
        </div>

        <div className="border-t border-[#242329]/10 pt-2.5 flex flex-col gap-2">
          <button
            type="button"
            data-testid="clean-partial-cache-btn"
            disabled={cleaningPartial}
            onClick={() => void handleCleanPartial()}
            className="w-full py-1.5 px-2.5 rounded-lg bg-[#faf6ef] border border-[#242329]/25 hover:bg-[#ebe4d7] disabled:opacity-50 font-sketch-mono text-[10.5px] text-[#242329] inline-flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <Sparkles className="w-3.5 h-3.5 text-[#805224] shrink-0" />
            <span>
              Clean Partial / Interrupted Downloads
              {partialOrOrphanCount > 0 ? ` (${partialOrOrphanCount})` : ''}
            </span>
          </button>

          {confirmClearAll ? (
            <div className="p-2 rounded-lg bg-[#faecea] border border-[#8f3636]/30 space-y-1.5">
              <div className="font-sketch-mono text-[9.5px] text-[#8f3636]">
                Clears transformers-cache only. Mi&apos;s IndexedDB taught memories stay 100% safe.
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  data-testid="confirm-clear-all-onnx-btn"
                  onClick={() => void handleClearAllCaches()}
                  className="flex-1 py-1 px-2 rounded bg-[#8f3636] text-white hover:bg-[#732828] font-sketch-mono text-[10px] cursor-pointer"
                >
                  Confirm Clear All Caches
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmClearAll(false)}
                  className="py-1 px-2.5 rounded bg-white border border-[#242329]/25 text-[#242329] font-sketch-mono text-[10px] cursor-pointer"
                >
                  Cancel
                </button>
              </div>
            </div>
          ) : (
            <button
              type="button"
              data-testid="clear-onnx-btn"
              disabled={cacheReport.totalCacheBytes === 0}
              onClick={() => setConfirmClearAll(true)}
              className="w-full py-1.5 px-2.5 rounded-lg bg-[#faecea]/70 border border-[#8f3636]/35 text-[#8f3636] hover:bg-[#faecea] disabled:opacity-40 font-sketch-mono text-[10.5px] inline-flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5 shrink-0" />
              <span>Clear All Model Caches</span>
            </button>
          )}
        </div>
      </section>

      {/* 4. Mi's Brain & Taught Memories (IndexedDB) Card */}
      <section
        data-testid="files-brain-memories-card"
        className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3"
      >
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-lg bg-[#313466] text-[#f8f7f3] flex items-center justify-center shrink-0">
            <Brain className="w-4 h-4" />
          </div>
          <div className="min-w-0">
            <div className="text-sm font-medium text-[#242329]">
              Mi&apos;s Brain &amp; Taught Memories (IndexedDB)
            </div>
            <div className="font-sketch-mono text-[9.5px] text-[#6c6a74]">
              mi_world_brain_db · ~{(cortex.totalHybridParams / 1_000_000).toFixed(2)}M trainable
              weights
            </div>
          </div>
        </div>

        <div className="p-2 rounded-lg bg-[#e8f4ec]/70 border border-[#265c3e]/25 flex items-start gap-2 font-sketch-mono text-[9.5px] text-[#265c3e]">
          <ShieldCheck className="w-3.5 h-3.5 shrink-0 mt-0.5" />
          <span>
            Stored separately from ONNX caches — deleting downloaded ONNX models never erases what
            you taught Mi.
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2 font-sketch-mono text-[10px]">
          <div className="p-2 rounded-lg bg-[#faf6ef] border border-[#242329]/12">
            <div className="text-[#6c6a74] text-[9px]">Taught Drawings</div>
            <div className="text-xs font-semibold text-[#242329] tabular-nums">
              {cortex.visionTaughtDoodles.length}
            </div>
          </div>
          <div className="p-2 rounded-lg bg-[#faf6ef] border border-[#242329]/12">
            <div className="text-[#6c6a74] text-[9px]">Facts &amp; Nicknames</div>
            <div className="text-xs font-semibold text-[#242329] tabular-nums">
              {cortex.worldMemoriesCount}
            </div>
          </div>
          <div className="p-2 rounded-lg bg-[#faf6ef] border border-[#242329]/12">
            <div className="text-[#6c6a74] text-[9px]">Learned Slang</div>
            <div className="text-xs font-semibold text-[#242329] tabular-nums">
              {cortex.earsLearnedSlangCount}
            </div>
          </div>
          <div className="p-2 rounded-lg bg-[#faf6ef] border border-[#242329]/12">
            <div className="text-[#6c6a74] text-[9px]">9.2M Neural Weights</div>
            <div className="text-xs font-semibold text-[#313466] tabular-nums">
              ~{neuralWeightsMb.toFixed(1)} MB
            </div>
          </div>
        </div>

        <div className="flex flex-col gap-2">
          <button
            type="button"
            data-testid="export-taught-memories-btn"
            onClick={() => void handleExportTaughtMemories()}
            className="w-full py-1.5 px-2.5 rounded-lg bg-[#242329] text-[#f8f7f3] hover:bg-[#313466] font-sketch-mono text-[10.5px] inline-flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5 shrink-0" />
            <span>Export Taught Memories (.json)</span>
          </button>

          {resetStep === 0 && (
            <button
              type="button"
              data-testid="reset-neural-weights-btn"
              onClick={() => setResetStep(1)}
              className="w-full py-1.5 px-2.5 rounded-lg bg-white border border-[#8f3636]/35 text-[#8f3636] hover:bg-[#faecea] font-sketch-mono text-[10.5px] inline-flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5 shrink-0" />
              <span>Reset Neural Weights</span>
            </button>
          )}

          {resetStep === 1 && (
            <div
              data-testid="reset-weights-step-1"
              className="p-2.5 rounded-lg bg-[#fbf1df] border border-[#805224]/30 space-y-2"
            >
              <div className="font-sketch-mono text-[9.5px] text-[#6b421a]">
                Step 1 of 2: Resetting will erase Mi&apos;s ~9.2M trained weights and return her to
                newborn instincts. Continue?
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  data-testid="reset-weights-continue-btn"
                  onClick={() => setResetStep(2)}
                  className="flex-1 py-1 px-2 rounded bg-[#805224] text-white font-sketch-mono text-[10px] cursor-pointer"
                >
                  Continue to Final Confirm
                </button>
                <button
                  type="button"
                  onClick={() => setResetStep(0)}
                  className="py-1 px-2.5 rounded bg-white border border-[#242329]/25 text-[#242329] font-sketch-mono text-[10px] cursor-pointer"
                >
                  Cancel
                </button>
              </div>
            </div>
          )}

          {resetStep === 2 && (
            <div
              data-testid="reset-weights-step-2"
              className="p-2.5 rounded-lg bg-[#faecea] border border-[#8f3636]/40 space-y-2"
            >
              <div className="font-sketch-mono text-[9.5px] text-[#8f3636] font-semibold">
                Final Confirm (2 of 2): Permanently reset Mi&apos;s 9.2M neural weights?
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  data-testid="reset-weights-final-confirm-btn"
                  disabled={resettingWeights}
                  onClick={() => void handleFinalResetWeights()}
                  className="flex-1 py-1 px-2 rounded bg-[#8f3636] text-white hover:bg-[#732828] disabled:opacity-50 font-sketch-mono text-[10px] cursor-pointer"
                >
                  {resettingWeights ? 'Resetting...' : 'Yes, Reset Weights'}
                </button>
                <button
                  type="button"
                  disabled={resettingWeights}
                  onClick={() => setResetStep(0)}
                  className="py-1 px-2.5 rounded bg-white border border-[#242329]/25 text-[#242329] font-sketch-mono text-[10px] cursor-pointer"
                >
                  Cancel
                </button>
              </div>
            </div>
          )}
        </div>

        {exportFeedback && (
          <div
            data-testid="files-brain-feedback"
            className="font-sketch-mono text-[9.5px] text-[#313466]"
          >
            {exportFeedback}
          </div>
        )}
      </section>
    </div>
  );
}
