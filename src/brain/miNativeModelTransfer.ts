/**
 * Native Streaming Model Export / Import Manager (`miNativeModelTransfer.ts`)
 * --------------------------------------------------------------------------
 * Coordinates zero-WebView-RAM streaming backup/restore via `MiLlamaServerPlugin.java`:
 *   - `exportModel(fileName)` -> `Download/MiModels/<fileName>` (MediaStore.Downloads, API 29+)
 *   - `exportAllModels()`     -> copies every `.gguf` & `.litertlm` in `filesDir/models/` to `Download/MiModels/`
 *   - `importModels()`        -> Android `ACTION_OPEN_DOCUMENT` multi-select `.gguf` / `.litertlm` picker
 *
 * Emits throttled live transfer progress (`Copying LFM3-1.7B-Q4_K_M.gguf · 420 / 1050 MB`)
 * and automatically refreshes BOTH `miNativeLlm` and `miNativeSenses` on completion.
 */

import { useSyncExternalStore } from 'react';
import { Capacitor, type PluginListenerHandle } from '@capacitor/core';
import {
  MiLlamaServer,
  type ModelTransferProgressEvent,
} from './miLlamaServerBridge';
import { formatGgufSize, miNativeLlm } from './miNativeLlm';
import { miNativeSenses } from './miNativeSenses';

export interface NativeModelTransferSnapshot {
  isNativePlatform: boolean;
  busy: boolean;
  mode: 'idle' | 'export' | 'import';
  fileName: string;
  bytesCopied: number;
  totalBytes: number;
  percent: number;
  statusMessage: string | null;
  error: string | null;
}

type TransferLogSink = (
  level: 'info' | 'ok' | 'warn' | 'error',
  category: 'CACHE',
  message: string,
) => void;

export function formatTransferProgressLabel(snap: {
  mode: 'idle' | 'export' | 'import';
  fileName: string;
  bytesCopied: number;
  totalBytes: number;
  percent: number;
}): string {
  if (!snap.fileName) return '';
  const verb = snap.mode === 'import' ? 'Importing' : 'Copying';
  const copiedMb = Math.round(snap.bytesCopied / (1024 * 1024));
  const totalMb = Math.round(snap.totalBytes / (1024 * 1024));
  if (totalMb > 0) {
    return `${verb} ${snap.fileName} · ${copiedMb} / ${totalMb} MB`;
  }
  return `${verb} ${snap.fileName} · ${copiedMb} MB`;
}

class MiNativeModelTransferManager {
  private readonly isNative: boolean;
  private busy = false;
  private mode: 'idle' | 'export' | 'import' = 'idle';
  private fileName = '';
  private bytesCopied = 0;
  private totalBytes = 0;
  private percent = 0;
  private statusMessage: string | null = null;
  private error: string | null = null;

  private logSink: TransferLogSink | null = null;
  private listeners = new Set<() => void>();
  private snapshotCache: NativeModelTransferSnapshot | null = null;

  constructor() {
    let native = false;
    try {
      native = Boolean(Capacitor.isNativePlatform());
    } catch {
      native = false;
    }
    this.isNative = native;
  }

  public setLogSink(sink: TransferLogSink): void {
    this.logSink = sink;
  }

  private log(level: 'info' | 'ok' | 'warn' | 'error', message: string): void {
    this.logSink?.(level, 'CACHE', message);
  }

  public subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(): void {
    this.snapshotCache = {
      isNativePlatform: this.isNative,
      busy: this.busy,
      mode: this.mode,
      fileName: this.fileName,
      bytesCopied: this.bytesCopied,
      totalBytes: this.totalBytes,
      percent: this.percent,
      statusMessage: this.statusMessage,
      error: this.error,
    };
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot(): NativeModelTransferSnapshot {
    if (!this.snapshotCache) this.emit();
    return this.snapshotCache!;
  }

  private async attachProgressListener(): Promise<PluginListenerHandle | null> {
    try {
      return await MiLlamaServer.addListener(
        'modelTransferProgress',
        (ev: ModelTransferProgressEvent) => {
          this.mode = ev.mode === 'import' ? 'import' : 'export';
          this.fileName = ev.fileName || this.fileName;
          this.bytesCopied = Math.max(0, Number(ev.bytesCopied) || 0);
          this.totalBytes = Math.max(this.bytesCopied, Number(ev.totalBytes) || 0);
          this.percent = Math.max(0, Math.min(100, Math.round(Number(ev.percent) || 0)));
          this.emit();
        },
      );
    } catch {
      return null;
    }
  }

  public async exportModel(fileName: string): Promise<boolean> {
    if (!this.isNative) {
      this.error = 'Model export is available inside the Android APK build.';
      this.emit();
      return false;
    }
    if (this.busy) return false;

    this.busy = true;
    this.mode = 'export';
    this.fileName = fileName;
    this.bytesCopied = 0;
    this.totalBytes = 0;
    this.percent = 0;
    this.error = null;
    this.statusMessage = null;
    this.emit();

    const handle = await this.attachProgressListener();
    try {
      const res = await MiLlamaServer.exportModel({ fileName });
      const msg = `Exported ${res.fileName} (${formatGgufSize(res.bytesCopied)}) to ${res.destination}.`;
      this.statusMessage = msg;
      this.log('ok', `[TRANSFER] ${msg}`);
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.error = msg;
      this.log('error', `[TRANSFER] Export failed for ${fileName}: ${msg}`);
      return false;
    } finally {
      if (handle) {
        try {
          await handle.remove();
        } catch {
          // ignore
        }
      }
      this.busy = false;
      this.mode = 'idle';
      this.fileName = '';
      this.bytesCopied = 0;
      this.totalBytes = 0;
      this.percent = 0;
      this.emit();
    }
  }

  public async exportAllModels(): Promise<boolean> {
    if (!this.isNative) {
      this.error = 'Model export is available inside the Android APK build.';
      this.emit();
      return false;
    }
    if (this.busy) return false;

    this.busy = true;
    this.mode = 'export';
    this.fileName = 'Scanning models...';
    this.bytesCopied = 0;
    this.totalBytes = 0;
    this.percent = 0;
    this.error = null;
    this.statusMessage = null;
    this.emit();

    const handle = await this.attachProgressListener();
    try {
      const res = await MiLlamaServer.exportAllModels();
      const count = res.exported?.length ?? 0;
      const totalBytes = (res.exported ?? []).reduce((acc, item) => acc + (item.bytesCopied || 0), 0);
      const msg =
        count > 0
          ? `Exported ${count} ${count === 1 ? 'model' : 'models'} (${formatGgufSize(totalBytes)}) to Downloads/MiModels.`
          : 'No downloaded .gguf or .litertlm files found to export.';
      this.statusMessage = msg;
      this.log('ok', `[TRANSFER] ${msg}`);
      return count > 0;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.error = msg;
      this.log('error', `[TRANSFER] Export All failed: ${msg}`);
      return false;
    } finally {
      if (handle) {
        try {
          await handle.remove();
        } catch {
          // ignore
        }
      }
      this.busy = false;
      this.mode = 'idle';
      this.fileName = '';
      this.bytesCopied = 0;
      this.totalBytes = 0;
      this.percent = 0;
      this.emit();
    }
  }

  public async importModels(): Promise<boolean> {
    if (!this.isNative) {
      this.error = 'Model import is available inside the Android APK build.';
      this.emit();
      return false;
    }
    if (this.busy) return false;

    this.busy = true;
    this.mode = 'import';
    this.fileName = 'Selecting .gguf / .litertlm files...';
    this.bytesCopied = 0;
    this.totalBytes = 0;
    this.percent = 0;
    this.error = null;
    this.statusMessage = null;
    this.emit();

    const handle = await this.attachProgressListener();
    try {
      const res = await MiLlamaServer.importModels();
      if (res.cancelled) {
        this.statusMessage = null;
        return false;
      }

      const imported = res.imported ?? [];
      const skipped = res.skipped ?? [];
      await Promise.all([miNativeLlm.scanDiskModels(), miNativeSenses.scanDiskFiles()]);

      if (imported.length > 0) {
        const names = imported.map((i) => i.fileName).join(', ');
        const msg =
          skipped.length > 0
            ? `Imported ${imported.length} model(s) (${names}); skipped ${skipped.length} unsupported file(s).`
            : `Imported ${imported.length} ${imported.length === 1 ? 'model' : 'models'}: ${names}.`;
        this.statusMessage = msg;
        this.log('ok', `[TRANSFER] ${msg}`);
        return true;
      }

      if (skipped.length > 0) {
        this.error = `Skipped ${skipped.length} unsupported file(s). Please select .gguf or .litertlm model files.`;
      }
      return false;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.error = msg;
      this.log('error', `[TRANSFER] Import failed: ${msg}`);
      return false;
    } finally {
      if (handle) {
        try {
          await handle.remove();
        } catch {
          // ignore
        }
      }
      this.busy = false;
      this.mode = 'idle';
      this.fileName = '';
      this.bytesCopied = 0;
      this.totalBytes = 0;
      this.percent = 0;
      this.emit();
    }
  }
}

export const miNativeModelTransfer = new MiNativeModelTransferManager();

export function useNativeModelTransferSnapshot(): NativeModelTransferSnapshot {
  return useSyncExternalStore(
    (cb) => miNativeModelTransfer.subscribe(cb),
    () => miNativeModelTransfer.getSnapshot(),
    () => miNativeModelTransfer.getSnapshot(),
  );
}
