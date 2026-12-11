/**
 * Pure Multi-File & External `.onnx_data` Download Progress Tracker
 * -----------------------------------------------------------------
 * Fixes premature "Compiling / Initializing..." transitions for split ONNX models
 * (such as `onnx-community/LFM2.5-350M-ONNX` where `onnx/model_q4.onnx` is ~140 KB
 * and the real weights live in `onnx/model_q4.onnx_data` or `*.onnx_data_0` shards).
 *
 * Pure module with zero worker/DOM globals so it is directly unit-tested with `node:test`.
 */

export const TINY_ONNX_GRAPH_BYTES = 5 * 1024 * 1024; // 5 MB
export const MIN_FULL_LLM_WEIGHT_BYTES = 10 * 1024 * 1024; // 10 MB
export const LARGE_MODEL_WEIGHT_BYTES = 50 * 1024 * 1024; // 50 MB

export interface TrackedDownloadFile {
  file: string;
  loaded: number;
  total: number;
  progress: number;
  done: boolean;
  isOnnxGraph: boolean;
  isExternalData: boolean;
  startedLogged: boolean;
  doneLogged: boolean;
}

export interface ProgressEventLike {
  status?: string;
  file?: string;
  progress?: number;
  loaded?: number;
  total?: number;
}

export interface TrackerLogNotice {
  kind: 'fetch_start' | 'fetch_done';
  file: string;
  loadedBytes: number;
  totalBytes: number;
  message: string;
}

export interface TrackerUpdateResult {
  /** Whether ALL tracked files are done AND weights are genuinely ready to compile. */
  readyToCompile: boolean;
  /** Aggregate downloaded bytes across tracked files. */
  sumLoaded: number;
  /** Aggregate total bytes across tracked files. */
  sumTotal: number;
  /** Clamped 0..99 download percentage (100 is reserved for Compiling / Initializing). */
  percent: number;
  /** Currently active (largest downloading or most recently updated) file path. */
  activeFile: string;
  /** Active file loaded bytes (or aggregate when multi-file). */
  displayLoadedBytes: number;
  /** Active file total bytes (or aggregate when multi-file). */
  displayTotalBytes: number;
  /** Human-readable status line like `onnx/model_q4.onnx_data · 64.2 / 255.0 MB (25%)`. */
  displayLine: string;
  /** Any fetch-start or fetch-done log notices emitted on this event. */
  logs: TrackerLogNotice[];
}

export function isOnnxGraphFile(file: string): boolean {
  return /\.onnx$/i.test(file.trim());
}

export function isOnnxExternalDataFile(file: string): boolean {
  return /\.onnx_data(?:_\d+)?$/i.test(file.trim());
}

export function isAnyOnnxWeightFile(file: string): boolean {
  return isOnnxGraphFile(file) || isOnnxExternalDataFile(file);
}

export function formatMegabytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0.0';
  return (bytes / (1024 * 1024)).toFixed(1);
}

/**
 * Formats a concise file + byte progress string for cards and runtime logs:
 * e.g. `onnx/model_q4.onnx_data · 64.2 / 255.0 MB (25%)`.
 */
export function formatFileDownloadDisplay(
  file: string,
  loadedBytes: number,
  totalBytes: number,
  percent: number,
): string {
  const cleanName = file.trim() || 'model weights';
  const clampedPct = Math.max(0, Math.min(99, Math.round(percent)));
  if (totalBytes > 0) {
    return `${cleanName} · ${formatMegabytes(loadedBytes)} / ${formatMegabytes(totalBytes)} MB (${clampedPct}%)`;
  }
  if (loadedBytes > 0) {
    return `${cleanName} · ${formatMegabytes(loadedBytes)} MB (${clampedPct}%)`;
  }
  return cleanName;
}

/**
 * Detects external-data errors thrown by ONNX Runtime when `.onnx_data` weights
 * were missing or not mounted alongside the `.onnx` graph.
 */
export function isMissingExternalDataError(err: unknown): boolean {
  const msg =
    err instanceof Error
      ? `${err.name} ${err.message}`
      : typeof err === 'string'
        ? err
        : String(err ?? '');
  return /external\s*data|onnx_data|deserialize\s*tensor|mounted\s*files|mountedfiles|cannot\s*find\s*file.*\.onnx_data|failed\s*to\s*load\s*external/i.test(
    msg,
  );
}

export class MultiFileDownloadTracker {
  private readonly files = new Map<string, TrackedDownloadFile>();
  private readonly isLlm: boolean;
  private readonly fromCache: boolean;
  private readonly logPrefix: string;
  private lastActiveFile = '';

  constructor(options: { isLlm: boolean; fromCache: boolean; logPrefix?: string }) {
    this.isLlm = options.isLlm;
    this.fromCache = options.fromCache;
    this.logPrefix = options.logPrefix ?? '[VOICE DL]';
  }

  public getTrackedFiles(): ReadonlyArray<TrackedDownloadFile> {
    return Array.from(this.files.values());
  }

  public getTotalDownloadedBytes(): number {
    let total = 0;
    for (const f of this.files.values()) {
      total += Math.max(f.loaded, f.done ? f.total : 0);
    }
    return total;
  }

  public hasCompletedExternalData(): boolean {
    for (const f of this.files.values()) {
      if (f.isExternalData && f.done) return true;
    }
    return false;
  }

  /**
   * Returns true if an uncached LLM finished `pipeline()` having transferred fewer
   * than 10 MB total — a strong signal that external `.onnx_data` weights were skipped.
   */
  public shouldRetryWithExternalDataFormat(): boolean {
    if (!this.isLlm || this.fromCache) return false;
    if (this.hasCompletedExternalData()) return false;
    return this.getTotalDownloadedBytes() < MIN_FULL_LLM_WEIGHT_BYTES;
  }

  public onProgress(evt: ProgressEventLike): TrackerUpdateResult {
    const logs: TrackerLogNotice[] = [];
    const file = typeof evt.file === 'string' ? evt.file.trim() : '';
    const status = String(evt.status ?? '').toLowerCase();

    const loaded =
      typeof evt.loaded === 'number' && Number.isFinite(evt.loaded) && evt.loaded >= 0
        ? evt.loaded
        : null;
    const total =
      typeof evt.total === 'number' && Number.isFinite(evt.total) && evt.total > 0
        ? evt.total
        : null;
    const rawProg =
      typeof evt.progress === 'number' && Number.isFinite(evt.progress)
        ? Math.max(0, Math.min(100, evt.progress))
        : loaded !== null && total !== null
          ? Math.max(0, Math.min(100, (loaded / total) * 100))
          : null;

    if (file) {
      let entry = this.files.get(file);
      if (!entry) {
        entry = {
          file,
          loaded: 0,
          total: 0,
          progress: 0,
          done: false,
          isOnnxGraph: isOnnxGraphFile(file),
          isExternalData: isOnnxExternalDataFile(file),
          startedLogged: false,
          doneLogged: false,
        };
        this.files.set(file, entry);
      }

      if (loaded !== null && loaded >= entry.loaded) {
        entry.loaded = loaded;
      }
      if (total !== null && total > entry.total) {
        entry.total = total;
      }
      if (rawProg !== null) {
        entry.progress = Math.max(entry.progress, rawProg);
      }

      // Log fetch start once we know total size (or on first download/progress event)
      if (
        !entry.startedLogged &&
        (status === 'download' ||
          status === 'initiate' ||
          status === 'progress' ||
          (status === 'done' && !entry.doneLogged))
      ) {
        const shouldLogNow =
          entry.total > 0 || status === 'download' || status === 'progress' || status === 'done';
        if (shouldLogNow) {
          entry.startedLogged = true;
          const sizeStr =
            entry.total > 0
              ? ` (${formatMegabytes(entry.total)} MB)`
              : entry.loaded > 0
                ? ` (${formatMegabytes(entry.loaded)} MB)`
                : '';
          logs.push({
            kind: 'fetch_start',
            file,
            loadedBytes: entry.loaded,
            totalBytes: entry.total,
            message: `${this.logPrefix} Fetching ${file}${sizeStr}...`,
          });
        }
      }

      if (status === 'done') {
        entry.done = true;
        entry.progress = 100;
        if (entry.total > 0 && entry.loaded < entry.total) {
          entry.loaded = entry.total;
        }
        if (!entry.doneLogged) {
          entry.doneLogged = true;
          const finalBytes = Math.max(entry.loaded, entry.total);
          logs.push({
            kind: 'fetch_done',
            file,
            loadedBytes: finalBytes,
            totalBytes: Math.max(entry.total, finalBytes),
            message: `${this.logPrefix} Done ${file} (${formatMegabytes(finalBytes)} MB)`,
          });
        }
      }

      if (!entry.done) {
        this.lastActiveFile = file;
      }
    }

    // Choose the most informative active file for UI display:
    // Prefer an in-progress external `.onnx_data*` file, then largest in-progress file,
    // then the most recent non-done file, then the largest tracked file.
    const allEntries = Array.from(this.files.values());
    const inProgress = allEntries.filter((e) => !e.done);

    let focusEntry: TrackedDownloadFile | null = null;
    if (inProgress.length > 0) {
      const activeExternal = inProgress.find((e) => e.isExternalData);
      if (activeExternal) {
        focusEntry = activeExternal;
      } else {
        // Largest known total among in-progress files, else latest updated
        focusEntry = inProgress.reduce((best, cur) => {
          const bestSize = Math.max(best.total, best.loaded);
          const curSize = Math.max(cur.total, cur.loaded);
          if (curSize > bestSize) return cur;
          if (curSize === bestSize && cur.file === this.lastActiveFile) return cur;
          return best;
        });
      }
    } else if (allEntries.length > 0) {
      focusEntry = allEntries.reduce((best, cur) =>
        Math.max(cur.total, cur.loaded) > Math.max(best.total, best.loaded) ? cur : best,
      );
    }

    let sumLoaded = 0;
    let sumTotal = 0;
    let avgPct = 0;
    for (const e of allEntries) {
      sumLoaded += e.loaded;
      sumTotal += e.total;
      avgPct += e.progress;
    }

    const displayLoadedBytes =
      focusEntry && focusEntry.isExternalData && focusEntry.total > 0
        ? focusEntry.loaded
        : sumLoaded;
    const displayTotalBytes =
      focusEntry && focusEntry.isExternalData && focusEntry.total > 0
        ? focusEntry.total
        : sumTotal;

    let percent = 0;
    if (displayTotalBytes > 0) {
      percent = (displayLoadedBytes / displayTotalBytes) * 100;
    } else if (sumTotal > 0) {
      percent = (sumLoaded / sumTotal) * 100;
    } else if (allEntries.length > 0) {
      percent = avgPct / allEntries.length;
    } else if (rawProg !== null) {
      percent = rawProg;
    }
    const clampedPct = Math.max(0, Math.min(99, percent));

    const readyToCompile = this.computeReadyToCompile(status, allEntries);
    const activeFileName = focusEntry?.file ?? (file || this.lastActiveFile);
    const displayLine = formatFileDownloadDisplay(
      activeFileName,
      displayLoadedBytes,
      displayTotalBytes,
      clampedPct,
    );

    return {
      readyToCompile,
      sumLoaded,
      sumTotal,
      percent: clampedPct,
      activeFile: activeFileName,
      displayLoadedBytes,
      displayTotalBytes,
      displayLine,
      logs,
    };
  }

  private computeReadyToCompile(
    latestStatus: string,
    allEntries: TrackedDownloadFile[],
  ): boolean {
    if (allEntries.length === 0) {
      return latestStatus === 'ready';
    }

    // NEVER enter Compiling while ANY tracked file is still downloading!
    if (allEntries.some((e) => !e.done)) {
      return false;
    }

    const completedWeightFiles = allEntries.filter((e) => e.isOnnxGraph || e.isExternalData);
    if (completedWeightFiles.length === 0) {
      // Only config / tokenizer JSON files finished so far — weights haven't started or finished yet!
      return false;
    }

    const hasExternalDataDone = completedWeightFiles.some((e) => e.isExternalData);
    const largestOnnxGraphBytes = completedWeightFiles
      .filter((e) => e.isOnnxGraph)
      .reduce((mx, e) => Math.max(mx, e.loaded, e.total), 0);
    const totalCompletedWeightBytes = completedWeightFiles.reduce(
      (sum, e) => sum + Math.max(e.loaded, e.total),
      0,
    );

    // CRITICAL FIX for split ONNX models (e.g. LFM2.5-350M where `model_q4.onnx` is ~140 KB
    // and weights live in `model_q4.onnx_data`):
    // NEVER enter Compiling when only a tiny (< 5 MB) `.onnx` graph file finished and
    // NO `.onnx_data*` file has completed yet!
    if (
      !hasExternalDataDone &&
      largestOnnxGraphBytes > 0 &&
      largestOnnxGraphBytes < TINY_ONNX_GRAPH_BYTES
    ) {
      // Even for non-LLM split models, a < 5 MB .onnx graph strongly indicates external data is coming.
      // Only allow `ready` signal or cached large total to proceed.
      if (this.isLlm) {
        if (totalCompletedWeightBytes < LARGE_MODEL_WEIGHT_BYTES && latestStatus !== 'ready') {
          return false;
        }
      } else if (latestStatus !== 'ready') {
        return false;
      }
    }

    if (this.isLlm) {
      if (hasExternalDataDone) return true;
      if (totalCompletedWeightBytes >= LARGE_MODEL_WEIGHT_BYTES) return true;
      if (this.fromCache && latestStatus === 'ready') return true;
      return latestStatus === 'ready' && totalCompletedWeightBytes >= MIN_FULL_LLM_WEIGHT_BYTES;
    }

    // For Ears (BGE/MiniLM) and Eyes (CLIP), once all tracked files are done and a real weight file
    // (>= 5 MB .onnx or any .onnx_data*) completed (or `ready` arrived), it's safe to compile.
    return (
      hasExternalDataDone ||
      largestOnnxGraphBytes >= TINY_ONNX_GRAPH_BYTES ||
      latestStatus === 'ready'
    );
  }
}
