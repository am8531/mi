import { useEffect, useState } from 'react';
import {
  Brain,
  Download,
  FolderDown,
  HardDrive,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Trash2,
  Upload,
  Zap,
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
  formatTransferProgressLabel,
  miNativeModelTransfer,
  useNativeModelTransferSnapshot,
} from '../brain/miNativeModelTransfer';
import {
  miNativeSenses,
  useNativeSensesSnapshot,
} from '../brain/miNativeSenses';
import {
  miDistillationStore,
  useDistillationSnapshot,
} from '../brain/miDistillationStore';

/**
 * Top-Level `Settings -> Files` ("Manage Files & Storage") Tab:
 * 100% Native GGUF Model Storage + Streaming Export/Import + Mi's IndexedDB Taught Memories.
 * Zero WebView ONNX / `transformers-cache` / WASM cache clutter.
 */
export function SettingsFilesTab() {
  const cortex = useCortexSnapshot();
  const nativeLlm = useNativeLlmSnapshot();
  const nativeSenses = useNativeSensesSnapshot();
  const transfer = useNativeModelTransferSnapshot();
  const distillation = useDistillationSnapshot();
  const [exportingJsonl, setExportingJsonl] = useState(false);
  const [confirmClearCaptures, setConfirmClearCaptures] = useState(false);

  const [refreshingScan, setRefreshingScan] = useState(false);
  const [confirmDeleteGguf, setConfirmDeleteGguf] = useState<string | null>(null);
  const [deletingGguf, setDeletingGguf] = useState<string | null>(null);
  const [confirmDeleteSensesGguf, setConfirmDeleteSensesGguf] = useState<string | null>(null);
  const [deletingSensesGguf, setDeletingSensesGguf] = useState<string | null>(null);
  const [exportFeedback, setExportFeedback] = useState<string | null>(null);
  const [resetStep, setResetStep] = useState<0 | 1 | 2>(0);
  const [resettingWeights, setResettingWeights] = useState(false);

  // Lazy read-only scan of native GGUF files ONLY when Files tab opens
  useEffect(() => {
    void miNativeLlm.scanDiskModels();
    void miNativeSenses.scanDiskFiles();
  }, []);

  const catalogLlmDiskFiles = nativeLlm.diskFiles.filter((f) => !f.isCustom);
  const customLlmDiskFiles = nativeLlm.customDiskFiles;
  const liteRtLlmDiskFiles = nativeLlm.liteRtDiskFiles;
  const presentLiteRtFiles = nativeSenses.liteRtDiskFiles;
  const presentNativeSensesFiles = nativeSenses.diskFiles.filter((f) => f.present && f.sizeBytes > 0);
  const combinedSensesRows = [
    ...presentLiteRtFiles.map((f) => ({
      filename: f.filename,
      displayName: f.displayName,
      sizeBytes: f.sizeBytes,
      isLoaded: f.isLoaded,
      kindLabel: 'LiteRT',
    })),
    ...presentNativeSensesFiles.map((f) => ({
      filename: f.filename,
      displayName: f.displayName,
      sizeBytes: f.sizeBytes,
      isLoaded: f.isLoaded,
      kindLabel: 'GGUF',
    })),
  ];
  const combinedNativeGgufBytes = nativeLlm.totalDiskBytes + nativeSenses.totalDiskBytes;
  const combinedNativeGgufCount =
    catalogLlmDiskFiles.length +
    customLlmDiskFiles.length +
    liteRtLlmDiskFiles.length +
    combinedSensesRows.length;
  const neuralWeightsMb = (cortex.totalHybridParams * 4) / (1024 * 1024);

  const handleRefreshScan = async () => {
    setRefreshingScan(true);
    try {
      await Promise.all([
        miNativeLlm.scanDiskModels(),
        miNativeSenses.scanDiskFiles(),
      ]);
    } finally {
      setRefreshingScan(false);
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

  const handleExportTaughtMemories = async () => {
    try {
      const [drawings, worldMemories] = await Promise.all([
        loadAllTaughtDrawings(),
        loadAllWorldMemories(),
      ]);
      const fullMind = miCortexRuntime.exportFullMind();
      const payload = {
        schema: 'mi_taught_memories_v1',
        exportedAt: new Date().toISOString(),
        taughtDrawingsCount: drawings.length,
        worldMemoriesCount: worldMemories.length,
        taughtDrawings: drawings,
        worldMemories,
        fullMind,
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
        `Exported ${drawings.length} taught drawings & ${worldMemories.length} facts/nicknames.`,
      );
    } catch {
      setExportFeedback('Could not export taught memories right now.');
    }
  };

  const handleFinalResetWeights = async () => {
    setResettingWeights(true);
    try {
      await miCortexRuntime.resetAllBrainsToNewborn();
      setResetStep(0);
      setExportFeedback('Reset Mi’s ~9.48M neural weights back to fresh newborn instincts.');
    } finally {
      setResettingWeights(false);
    }
  };

  const transferProgressText = formatTransferProgressLabel(transfer);

  return (
    <div data-testid="settings-files-tab" className="space-y-3.5">
      {/* 1. Top Native GGUF Transfer Action Bar + Storage Overview */}
      <section
        data-testid="files-gguf-action-bar"
        className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3"
      >
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-start gap-2 min-w-0">
            <div className="w-7 h-7 rounded-lg bg-[#242329] text-[#f8f7f3] flex items-center justify-center shrink-0 mt-0.5">
              <HardDrive className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <div className="text-sm font-medium text-[#242329] leading-tight">
                Native Model Storage (.gguf &amp; .litertlm)
              </div>
              <div className="font-sketch-mono text-[9.5px] text-[#6c6a74]">
                {combinedNativeGgufCount} {combinedNativeGgufCount === 1 ? 'file' : 'files'} ·{' '}
                {formatGgufSize(combinedNativeGgufBytes)} in app models folder
              </div>
            </div>
          </div>

          <button
            type="button"
            data-testid="refresh-files-scan-btn"
            disabled={refreshingScan || transfer.busy}
            onClick={() => void handleRefreshScan()}
            className="px-2 py-1 rounded-lg bg-[#f8f7f3] hover:bg-[#e5e2da] disabled:opacity-45 border border-[#242329]/25 font-sketch-mono text-[10px] text-[#242329] inline-flex items-center gap-1 shrink-0 cursor-pointer"
          >
            <RefreshCw className={`w-3 h-3 ${refreshingScan ? 'animate-spin' : ''}`} />
            <span>Refresh</span>
          </button>
        </div>

        {/* Primary Streaming Transfer Actions: Import .gguf / .litertlm & Export All */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          <button
            type="button"
            data-testid="import-gguf-btn"
            disabled={!nativeLlm.isNativePlatform || transfer.busy}
            onClick={() => void miNativeModelTransfer.importModels()}
            className="py-2 px-3 rounded-lg bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] disabled:opacity-45 font-sketch-mono text-[10.5px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5 shrink-0" />
            <span>Import .gguf / .litertlm</span>
          </button>

          <button
            type="button"
            data-testid="export-all-gguf-btn"
            disabled={
              !nativeLlm.isNativePlatform || transfer.busy || combinedNativeGgufCount === 0
            }
            onClick={() => void miNativeModelTransfer.exportAllModels()}
            className="py-2 px-3 rounded-lg bg-white hover:bg-[#ebe7dc] disabled:opacity-45 border border-[#242329]/30 text-[#242329] font-sketch-mono text-[10.5px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <FolderDown className="w-3.5 h-3.5 shrink-0 text-[#313466]" />
            <span>Export All to Downloads/MiModels</span>
          </button>
        </div>

        {!nativeLlm.isNativePlatform && (
          <div className="px-2.5 py-1.5 rounded-lg bg-[#eef1fa] border border-[#313466]/25 font-sketch-mono text-[9.2px] text-[#313466]">
            Android APK Native Engine Only — streaming .gguf / .litertlm import (including Qualcomm
            NPU bundles) and backup to Downloads/MiModels activate automatically inside the Android
            APK.
          </div>
        )}

        {/* Live 1MB-Chunked Streaming Copy Progress Bar */}
        {transfer.busy && (
          <div
            data-testid="gguf-transfer-progress"
            className="p-2.5 rounded-lg bg-[#f4f2ec] border border-[#313466]/30 space-y-1.5"
          >
            <div className="flex items-center justify-between gap-2 font-sketch-mono text-[9.5px] text-[#313466] font-semibold">
              <span className="truncate">{transferProgressText || 'Transferring GGUF...'}</span>
              <span className="tabular-nums shrink-0">{transfer.percent}%</span>
            </div>
            <div className="h-1.5 w-full rounded-full bg-[#e4e1d8] overflow-hidden">
              <div
                className="h-full rounded-full bg-[#313466] transition-all duration-150"
                style={{ width: `${Math.max(4, transfer.percent)}%` }}
              />
            </div>
          </div>
        )}

        {transfer.statusMessage && !transfer.busy && (
          <div
            data-testid="gguf-transfer-status"
            className="px-2.5 py-1.5 rounded-lg bg-[#e8f4ec] border border-[#265c3e]/30 font-sketch-mono text-[9.5px] text-[#265c3e]"
          >
            {transfer.statusMessage}
          </div>
        )}

        {transfer.error && !transfer.busy && (
          <div
            data-testid="gguf-transfer-error"
            className="px-2.5 py-1.5 rounded-lg bg-[#faecea] border border-[#8f3636]/30 font-sketch-mono text-[9.5px] text-[#8f3636]"
          >
            {transfer.error}
          </div>
        )}

        {/* Compact Storage Breakdown Tiles */}
        <div className="grid grid-cols-3 gap-2 font-sketch-mono text-[9.5px]">
          <div className="p-2 rounded-lg bg-[#faf6ef] border border-[#242329]/12">
            <div className="text-[#6c6a74] text-[8.5px]">Brain LLMs</div>
            <div className="text-xs font-semibold text-[#242329] tabular-nums">
              {catalogLlmDiskFiles.length + customLlmDiskFiles.length + liteRtLlmDiskFiles.length}
            </div>
          </div>
          <div className="p-2 rounded-lg bg-[#faf6ef] border border-[#242329]/12">
            <div className="text-[#6c6a74] text-[8.5px]">Senses Models</div>
            <div className="text-xs font-semibold text-[#5a2f52] tabular-nums">
              {combinedSensesRows.length}
            </div>
          </div>
          <div className="p-2 rounded-lg bg-[#faf6ef] border border-[#242329]/12">
            <div className="text-[#6c6a74] text-[8.5px]">Total Size</div>
            <div className="text-xs font-semibold text-[#313466] tabular-nums">
              {formatGgufSize(combinedNativeGgufBytes)}
            </div>
          </div>
        </div>
      </section>

      {/* 2. Native Brain LLM Files (Catalog Slot 1 GGUFs) */}
      <section
        data-testid="files-native-llm-card"
        className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-2.5"
      >
        <div className="flex items-center justify-between gap-2">
          <div>
            <div className="text-xs font-semibold text-[#242329]">
              Native Brain LLM Files (Slot 1 · GGUF)
            </div>
            <div className="font-sketch-mono text-[9px] text-[#6c6a74]">
              LFM3-1.7B, Gemma 3/4, Llama 3.2 &amp; LFM2.5 stored in app private models/
            </div>
          </div>
        </div>

        {catalogLlmDiskFiles.length === 0 ? (
          <div className="p-2.5 rounded-lg bg-[#f8f7f3] border border-dashed border-[#242329]/18 font-sketch-mono text-[9.5px] text-[#6c6a74]">
            No catalog Brain LLM .gguf files on disk yet. Download one in Settings → Mind or tap
            Import .gguf above.
          </div>
        ) : (
          <div className="space-y-2">
            {catalogLlmDiskFiles.map((file) => {
              const isConfirming = confirmDeleteGguf === file.filename;
              const isDeleting = deletingGguf === file.filename;
              return (
                <div
                  key={file.filename}
                  data-testid={`files-gguf-row-${file.filename}`}
                  className="p-2.5 rounded-lg bg-[#f8f7f3] border border-[#242329]/14 space-y-2"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="font-sketch-mono text-[10.5px] font-semibold text-[#242329] truncate">
                          {file.displayName}
                        </span>
                        {file.isLoaded && (
                          <span className="px-1.5 py-0.2 rounded bg-[#e8f4ec] border border-[#265c3e]/35 font-sketch-mono text-[8.5px] text-[#265c3e] font-semibold">
                            Active · Slot 1
                          </span>
                        )}
                      </div>
                      <div className="font-sketch-mono text-[9px] text-[#6c6a74] truncate tabular-nums">
                        {file.filename} · {formatGgufSize(file.sizeBytes)}
                      </div>
                    </div>

                    {!isConfirming && (
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          disabled={!nativeLlm.isNativePlatform || transfer.busy}
                          onClick={() => void miNativeModelTransfer.exportModel(file.filename)}
                          className="px-2 py-1 rounded-md bg-white hover:bg-[#ebe7dc] disabled:opacity-45 border border-[#242329]/25 font-sketch-mono text-[9px] text-[#313466] inline-flex items-center gap-1 cursor-pointer"
                        >
                          <Download className="w-3 h-3" />
                          <span>Export</span>
                        </button>
                        <button
                          type="button"
                          disabled={isDeleting || transfer.busy}
                          onClick={() => setConfirmDeleteGguf(file.filename)}
                          aria-label={`Delete ${file.filename}`}
                          className="px-2 py-1 rounded-md bg-white hover:bg-[#faecea] disabled:opacity-45 border border-[#8f3636]/35 font-sketch-mono text-[9px] text-[#8f3636] inline-flex items-center gap-1 cursor-pointer"
                        >
                          <Trash2 className="w-3 h-3" />
                          <span>Delete</span>
                        </button>
                      </div>
                    )}
                  </div>

                  {isConfirming && (
                    <div className="p-2 rounded bg-[#faecea] border border-[#8f3636]/35 flex items-center justify-between gap-2 font-sketch-mono text-[9px]">
                      <span className="text-[#8f3636]">
                        Delete {file.filename} ({formatGgufSize(file.sizeBytes)})?
                      </span>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          disabled={isDeleting}
                          onClick={() => void handleConfirmDeleteGguf(file.filename)}
                          className="px-2 py-0.5 rounded bg-[#8f3636] text-white cursor-pointer"
                        >
                          {isDeleting ? 'Deleting...' : 'Confirm'}
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteGguf(null)}
                          className="px-2 py-0.5 rounded bg-white border border-[#242329]/25 text-[#242329] cursor-pointer"
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* 3. Custom Imported Models (Slot 1 · Any User .gguf) */}
      <section
        data-testid="files-custom-gguf-card"
        className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-2.5"
      >
        <div>
          <div className="text-xs font-semibold text-[#242329]">
            Custom Imported Models (Slot 1 · GGUF)
          </div>
          <div className="font-sketch-mono text-[9px] text-[#6c6a74]">
            Any non-catalog .gguf imported from Android storage — loadable directly on Slot 1
          </div>
        </div>

        {customLlmDiskFiles.length === 0 ? (
          <div className="p-2.5 rounded-lg bg-[#f8f7f3] border border-dashed border-[#242329]/18 font-sketch-mono text-[9.5px] text-[#6c6a74]">
            No custom .gguf files imported yet. Tap Import .gguf above to add your own models from
            Downloads or SD storage.
          </div>
        ) : (
          <div className="space-y-2">
            {customLlmDiskFiles.map((file) => {
              const isConfirming = confirmDeleteGguf === file.filename;
              const isDeleting = deletingGguf === file.filename;
              const isLoading = nativeLlm.busyCustomFilename === file.filename;
              return (
                <div
                  key={file.filename}
                  data-testid={`files-custom-gguf-row-${file.filename}`}
                  className="p-2.5 rounded-lg bg-[#f8f7f3] border border-[#242329]/14 space-y-2"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="font-sketch-mono text-[10.5px] font-semibold text-[#242329] truncate">
                          {file.displayName}
                        </span>
                        {file.isLoaded && (
                          <span className="px-1.5 py-0.2 rounded bg-[#e8f4ec] border border-[#265c3e]/35 font-sketch-mono text-[8.5px] text-[#265c3e] font-semibold">
                            Active · Slot 1
                          </span>
                        )}
                      </div>
                      <div className="font-sketch-mono text-[9px] text-[#6c6a74] truncate tabular-nums">
                        {file.filename} · {formatGgufSize(file.sizeBytes)}
                      </div>
                    </div>

                    {!isConfirming && (
                      <div className="flex items-center gap-1 flex-wrap justify-end shrink-0">
                        {file.isLoaded ? (
                          <button
                            type="button"
                            onClick={() => void miNativeLlm.unloadModel()}
                            className="px-2 py-1 rounded-md bg-white border border-[#8f3636]/35 font-sketch-mono text-[9px] text-[#8f3636] cursor-pointer"
                          >
                            Unload
                          </button>
                        ) : (
                          <button
                            type="button"
                            disabled={!nativeLlm.isNativePlatform || isLoading || transfer.busy}
                            onClick={() => void miNativeLlm.loadCustomModel(file.filename)}
                            className="px-2 py-1 rounded-md bg-[#313466] text-[#f8f7f3] disabled:opacity-45 font-sketch-mono text-[9px] inline-flex items-center gap-1 cursor-pointer"
                          >
                            <Zap className="w-2.5 h-2.5" />
                            <span>{isLoading ? 'Loading...' : 'Load'}</span>
                          </button>
                        )}
                        <button
                          type="button"
                          disabled={!nativeLlm.isNativePlatform || transfer.busy}
                          onClick={() => void miNativeModelTransfer.exportModel(file.filename)}
                          className="px-2 py-1 rounded-md bg-white hover:bg-[#ebe7dc] disabled:opacity-45 border border-[#242329]/25 font-sketch-mono text-[9px] text-[#313466] inline-flex items-center gap-1 cursor-pointer"
                        >
                          <Download className="w-3 h-3" />
                          <span>Export</span>
                        </button>
                        <button
                          type="button"
                          disabled={isDeleting || transfer.busy}
                          onClick={() => setConfirmDeleteGguf(file.filename)}
                          aria-label={`Delete ${file.filename}`}
                          className="px-2 py-1 rounded-md bg-white hover:bg-[#faecea] disabled:opacity-45 border border-[#8f3636]/35 font-sketch-mono text-[9px] text-[#8f3636] inline-flex items-center gap-1 cursor-pointer"
                        >
                          <Trash2 className="w-3 h-3" />
                          <span>Delete</span>
                        </button>
                      </div>
                    )}
                  </div>

                  {isConfirming && (
                    <div className="p-2 rounded bg-[#faecea] border border-[#8f3636]/35 flex items-center justify-between gap-2 font-sketch-mono text-[9px]">
                      <span className="text-[#8f3636]">
                        Delete custom model {file.filename}?
                      </span>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          disabled={isDeleting}
                          onClick={() => void handleConfirmDeleteGguf(file.filename)}
                          className="px-2 py-0.5 rounded bg-[#8f3636] text-white cursor-pointer"
                        >
                          {isDeleting ? 'Deleting...' : 'Confirm'}
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteGguf(null)}
                          className="px-2 py-0.5 rounded bg-white border border-[#242329]/25 text-[#242329] cursor-pointer"
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* 3b. Experimental LiteRT-LM Brain LLMs (Slot 1 · .litertlm GPU/CPU) */}
      <section
        data-testid="files-litert-llm-card"
        className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-2.5"
      >
        <div>
          <div className="text-xs font-semibold text-[#242329]">
            LiteRT-LM Brain LLMs (Slot 1 · .litertlm)
          </div>
          <div className="font-sketch-mono text-[9px] text-[#6c6a74]">
            Gemma 3 1B IT &amp; custom .litertlm Brain LLM files (GPU OpenCL / CPU) stored in
            models/
          </div>
        </div>

        {liteRtLlmDiskFiles.length === 0 ? (
          <div className="p-2.5 rounded-lg bg-[#f8f7f3] border border-dashed border-[#242329]/18 font-sketch-mono text-[9.5px] text-[#6c6a74]">
            No Slot 1 .litertlm Brain LLM files on disk yet. Download Gemma 3 1B IT in Settings →
            Mind (LiteRT-LM GPU mode) or tap Import .gguf / .litertlm above.
          </div>
        ) : (
          <div className="space-y-2">
            {liteRtLlmDiskFiles.map((file) => {
              const isConfirming = confirmDeleteGguf === file.filename;
              const isDeleting = deletingGguf === file.filename;
              const isLoading = nativeLlm.busyCustomFilename === file.filename;
              return (
                <div
                  key={file.filename}
                  data-testid={`files-litert-llm-row-${file.filename}`}
                  className="p-2.5 rounded-lg bg-[#f8f7f3] border border-[#242329]/14 space-y-2"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="font-sketch-mono text-[10.5px] font-semibold text-[#242329] truncate">
                          {file.displayName}
                        </span>
                        <span className="px-1.5 py-0.2 rounded border bg-[#eef1fa] border-[#313466]/30 font-sketch-mono text-[8.2px] text-[#313466] font-semibold">
                          LiteRT-LM
                        </span>
                        {file.isLoaded && (
                          <span className="px-1.5 py-0.2 rounded bg-[#e8f4ec] border border-[#265c3e]/35 font-sketch-mono text-[8.5px] text-[#265c3e] font-semibold">
                            {nativeLlm.activeSlot1Badge || 'Active · Slot 1'}
                          </span>
                        )}
                      </div>
                      <div className="font-sketch-mono text-[9px] text-[#6c6a74] truncate tabular-nums">
                        {file.filename} · {formatGgufSize(file.sizeBytes)}
                      </div>
                    </div>

                    {!isConfirming && (
                      <div className="flex items-center gap-1 flex-wrap justify-end shrink-0">
                        {file.isLoaded ? (
                          <button
                            type="button"
                            onClick={() => void miNativeLlm.unloadModel()}
                            className="px-2 py-1 rounded-md bg-white border border-[#8f3636]/35 font-sketch-mono text-[9px] text-[#8f3636] cursor-pointer"
                          >
                            Unload
                          </button>
                        ) : (
                          <button
                            type="button"
                            disabled={!nativeLlm.isNativePlatform || isLoading || transfer.busy}
                            onClick={() => void miNativeLlm.loadLiteRtModel(file.filename)}
                            className="px-2 py-1 rounded-md bg-[#313466] text-[#f8f7f3] disabled:opacity-45 font-sketch-mono text-[9px] inline-flex items-center gap-1 cursor-pointer"
                          >
                            <Zap className="w-2.5 h-2.5" />
                            <span>{isLoading ? 'Loading...' : 'Load'}</span>
                          </button>
                        )}
                        <button
                          type="button"
                          disabled={!nativeLlm.isNativePlatform || transfer.busy}
                          onClick={() => void miNativeModelTransfer.exportModel(file.filename)}
                          className="px-2 py-1 rounded-md bg-white hover:bg-[#ebe7dc] disabled:opacity-45 border border-[#242329]/25 font-sketch-mono text-[9px] text-[#313466] inline-flex items-center gap-1 cursor-pointer"
                        >
                          <Download className="w-3 h-3" />
                          <span>Export</span>
                        </button>
                        <button
                          type="button"
                          disabled={isDeleting || transfer.busy}
                          onClick={() => setConfirmDeleteGguf(file.filename)}
                          aria-label={`Delete ${file.filename}`}
                          className="px-2 py-1 rounded-md bg-white hover:bg-[#faecea] disabled:opacity-45 border border-[#8f3636]/35 font-sketch-mono text-[9px] text-[#8f3636] inline-flex items-center gap-1 cursor-pointer"
                        >
                          <Trash2 className="w-3 h-3" />
                          <span>Delete</span>
                        </button>
                      </div>
                    )}
                  </div>

                  {isConfirming && (
                    <div className="p-2 rounded bg-[#faecea] border border-[#8f3636]/35 flex items-center justify-between gap-2 font-sketch-mono text-[9px]">
                      <span className="text-[#8f3636]">
                        Delete LiteRT-LM file {file.filename}?
                      </span>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          disabled={isDeleting}
                          onClick={() => void handleConfirmDeleteGguf(file.filename)}
                          className="px-2 py-0.5 rounded bg-[#8f3636] text-white cursor-pointer"
                        >
                          {isDeleting ? 'Deleting...' : 'Confirm'}
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteGguf(null)}
                          className="px-2 py-0.5 rounded bg-white border border-[#242329]/25 text-[#242329] cursor-pointer"
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* 4. Native Unified Senses Files (Slot 2 · .litertlm Hardware & .gguf Fallback) */}
      <section
        data-testid="files-native-senses-card"
        className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-2.5"
      >
        <div>
          <div className="text-xs font-semibold text-[#242329]">
            Native Unified Senses (Slot 2 · .litertlm &amp; .gguf)
          </div>
          <div className="font-sketch-mono text-[9px] text-[#6c6a74]">
            EmbeddingGemma 2 .litertlm hardware bundles (NPU/GPU/CPU) &amp; .gguf + mmproj CPU
            fallback files
          </div>
        </div>

        {combinedSensesRows.length === 0 ? (
          <div className="p-2.5 rounded-lg bg-[#f8f7f3] border border-dashed border-[#242329]/18 font-sketch-mono text-[9.5px] text-[#6c6a74]">
            No EmbeddingGemma 2 .litertlm or .gguf files on disk yet. Download in Settings → Mind
            or import backed up .litertlm / .gguf files above.
          </div>
        ) : (
          <div className="space-y-2">
            {combinedSensesRows.map((file) => {
              const isConfirming = confirmDeleteSensesGguf === file.filename;
              const isDeleting = deletingSensesGguf === file.filename;
              return (
                <div
                  key={file.filename}
                  data-testid={`files-senses-row-${file.filename}`}
                  className="p-2.5 rounded-lg bg-[#f8f7f3] border border-[#242329]/14 space-y-2"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="font-sketch-mono text-[10.5px] font-semibold text-[#242329] truncate">
                          {file.displayName}
                        </span>
                        <span
                          className={`px-1.5 py-0.2 rounded border font-sketch-mono text-[8.2px] font-semibold ${
                            file.kindLabel === 'LiteRT'
                              ? 'bg-[#eef1fa] border-[#313466]/30 text-[#313466]'
                              : 'bg-[#f6eef4] border-[#5a2f52]/30 text-[#5a2f52]'
                          }`}
                        >
                          {file.kindLabel}
                        </span>
                        {file.isLoaded && (
                          <span className="px-1.5 py-0.2 rounded bg-[#e8f4ec] border border-[#265c3e]/35 font-sketch-mono text-[8.5px] text-[#265c3e] font-semibold">
                            {nativeSenses.activeAcceleratorBadge || 'Active · Slot 2'}
                          </span>
                        )}
                      </div>
                      <div className="font-sketch-mono text-[9px] text-[#6c6a74] truncate tabular-nums">
                        {file.filename} · {formatGgufSize(file.sizeBytes)}
                      </div>
                    </div>

                    {!isConfirming && (
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          disabled={!nativeLlm.isNativePlatform || transfer.busy}
                          onClick={() => void miNativeModelTransfer.exportModel(file.filename)}
                          className="px-2 py-1 rounded-md bg-white hover:bg-[#ebe7dc] disabled:opacity-45 border border-[#242329]/25 font-sketch-mono text-[9px] text-[#313466] inline-flex items-center gap-1 cursor-pointer"
                        >
                          <Download className="w-3 h-3" />
                          <span>Export</span>
                        </button>
                        <button
                          type="button"
                          disabled={isDeleting || transfer.busy}
                          onClick={() => setConfirmDeleteSensesGguf(file.filename)}
                          aria-label={`Delete ${file.filename}`}
                          className="px-2 py-1 rounded-md bg-white hover:bg-[#faecea] disabled:opacity-45 border border-[#8f3636]/35 font-sketch-mono text-[9px] text-[#8f3636] inline-flex items-center gap-1 cursor-pointer"
                        >
                          <Trash2 className="w-3 h-3" />
                          <span>Delete</span>
                        </button>
                      </div>
                    )}
                  </div>

                  {isConfirming && (
                    <div className="p-2 rounded bg-[#faecea] border border-[#8f3636]/35 flex items-center justify-between gap-2 font-sketch-mono text-[9px]">
                      <span className="text-[#8f3636]">
                        Delete {file.filename} ({formatGgufSize(file.sizeBytes)})?
                      </span>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          disabled={isDeleting}
                          onClick={() => void handleConfirmDeleteSensesGguf(file.filename)}
                          className="px-2 py-0.5 rounded bg-[#8f3636] text-white cursor-pointer"
                        >
                          {isDeleting ? 'Deleting...' : 'Confirm'}
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteSensesGguf(null)}
                          className="px-2 py-0.5 rounded bg-white border border-[#242329]/25 text-[#242329] cursor-pointer"
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* 4b. Training Dataset (Live Distillation Captures -> JSONL) */}
      <section
        data-testid="files-distillation-card"
        className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-2.5"
      >
        <div className="flex items-start justify-between gap-2">
          <div>
            <div className="text-xs font-semibold text-[#242329]">
              Training Dataset (Distillation)
            </div>
            <div className="font-sketch-mono text-[9px] text-[#6c6a74]">
              Exports exact mi_yumi_dataset_v2.jsonl format (★ starred turns &amp; optional Cloud API auto-saves)
            </div>
          </div>
          <span
            data-testid="distillation-saved-count"
            className="px-2 py-0.5 rounded-md bg-[#faf6ef] border border-[#242329]/20 font-sketch-mono text-[9.5px] font-semibold text-[#313466] tabular-nums shrink-0"
          >
            {distillation.savedCount} {distillation.savedCount === 1 ? 'turn' : 'turns'}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2 font-sketch-mono text-[9.5px]">
          <div className="p-2 rounded-lg bg-[#faf6ef] border border-[#242329]/12">
            <div className="text-[#6c6a74] text-[8.5px]">Saved Captures</div>
            <div className="text-xs font-semibold text-[#242329] tabular-nums">
              {distillation.savedCount}
            </div>
          </div>
          <div className="p-2 rounded-lg bg-[#faf6ef] border border-[#242329]/12">
            <div className="text-[#6c6a74] text-[8.5px]">Starred (★)</div>
            <div className="text-xs font-semibold text-[#b57c1a] tabular-nums">
              {distillation.starredCount}
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          <button
            type="button"
            data-testid="export-distillation-jsonl-btn"
            disabled={exportingJsonl || distillation.savedCount === 0}
            onClick={async () => {
              setExportingJsonl(true);
              try {
                await miDistillationStore.exportCapturesJsonl();
              } finally {
                setExportingJsonl(false);
              }
            }}
            className="py-1.5 px-2.5 rounded-lg bg-[#242329] text-[#f8f7f3] hover:bg-[#313466] disabled:opacity-45 font-sketch-mono text-[10px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5 shrink-0" />
            <span>{exportingJsonl ? 'Exporting...' : 'Export JSONL'}</span>
          </button>

          {!confirmClearCaptures ? (
            <button
              type="button"
              data-testid="clear-distillation-btn"
              disabled={distillation.savedCount === 0}
              onClick={() => setConfirmClearCaptures(true)}
              className="py-1.5 px-2.5 rounded-lg bg-white border border-[#8f3636]/35 text-[#8f3636] hover:bg-[#faecea] disabled:opacity-40 font-sketch-mono text-[10px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5 shrink-0" />
              <span>Clear Captures</span>
            </button>
          ) : (
            <div className="flex items-center gap-1">
              <button
                type="button"
                data-testid="confirm-clear-distillation-btn"
                onClick={async () => {
                  await miDistillationStore.clearCaptures();
                  setConfirmClearCaptures(false);
                }}
                className="flex-1 py-1.5 px-2 rounded-lg bg-[#8f3636] text-white font-sketch-mono text-[10px] font-medium cursor-pointer"
              >
                Confirm Clear
              </button>
              <button
                type="button"
                onClick={() => setConfirmClearCaptures(false)}
                className="py-1.5 px-2 rounded-lg bg-white border border-[#242329]/25 text-[#242329] font-sketch-mono text-[10px] cursor-pointer"
              >
                Cancel
              </button>
            </div>
          )}
        </div>

        {distillation.lastExportMessage && (
          <div
            data-testid="distillation-export-feedback"
            className="px-2.5 py-1.5 rounded-lg bg-[#f4f2ec] border border-[#242329]/16 font-sketch-mono text-[9.2px] text-[#313466]"
          >
            {distillation.lastExportMessage}
          </div>
        )}
      </section>

      {/* 5. Mi's Brain & Taught Memories (IndexedDB) Card */}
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
            Stored separately from native GGUF models — deleting or swapping .gguf files never
            erases what you taught Mi.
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
            <div className="text-[#6c6a74] text-[9px]">9.48M Neural Weights</div>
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
                Step 1 of 2: Resetting will erase Mi&apos;s ~9.48M trained weights and return her to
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
                Final Confirm (2 of 2): Permanently reset Mi&apos;s 9.48M neural weights?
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
