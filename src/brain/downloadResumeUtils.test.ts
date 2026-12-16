import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  DEFAULT_DOWNLOAD_MAX_RETRIES,
  formatActiveDownloadMetrics,
  formatBytesHuman,
  formatDownloadSpeed,
  formatReconnectingBanner,
  formatResumeButtonLabel,
  lookupPartialDownload,
  normalizePartialDownloadsMap,
  sumPartialsForFilenames,
} from './downloadResumeUtils';

const JAVA_PLUGIN_PATH = path.resolve(
  process.cwd(),
  'native/android/MiLlamaServerPlugin.java',
);

describe('downloadResumeUtils — 64-bit size & speed formatting', () => {
  it('formats KB, MB, and >2.14 GB 64-bit model sizes cleanly', () => {
    assert.equal(formatBytesHuman(0), '0 MB');
    assert.equal(formatBytesHuman(-42), '0 MB');
    assert.equal(formatBytesHuman(64 * 1024), '64 KB');
    assert.equal(formatBytesHuman(42.5 * 1024 * 1024), '42.5 MB');
    assert.equal(formatBytesHuman(388 * 1024 * 1024), '388 MB');
    // > 2.14 GB (32-bit signed int overflow boundary)
    assert.equal(formatBytesHuman(Math.round(3.11 * 1024 * 1024 * 1024)), '3.11 GB');
    assert.equal(formatBytesHuman(Math.round(6.85 * 1024 * 1024 * 1024)), '6.85 GB');
  });

  it('formats transfer speeds in KB/s and MB/s', () => {
    assert.equal(formatDownloadSpeed(0), '');
    assert.equal(formatDownloadSpeed(-100), '');
    assert.equal(formatDownloadSpeed(48 * 1024), '48 KB/s');
    assert.equal(formatDownloadSpeed(8.4 * 1024 * 1024), '8.4 MB/s');
  });

  it('formats active download metrics with optional speed readout', () => {
    const down = Math.round(1.42 * 1024 * 1024 * 1024);
    const total = Math.round(3.11 * 1024 * 1024 * 1024);
    assert.equal(
      formatActiveDownloadMetrics(down, total, 8.4 * 1024 * 1024),
      '1.42 GB / 3.11 GB · 8.4 MB/s',
    );
    assert.equal(
      formatActiveDownloadMetrics(down, total, 0),
      '1.42 GB / 3.11 GB',
    );
    assert.equal(
      formatActiveDownloadMetrics(256 * 1024 * 1024, 0, 2.5 * 1024 * 1024),
      '256 MB downloaded · 2.5 MB/s',
    );
  });

  it('formats Resume CTA and Reconnecting banner text clearly', () => {
    const saved = Math.round(1.42 * 1024 * 1024 * 1024);
    assert.equal(formatResumeButtonLabel(saved), 'Resume (1.42 GB saved)');
    assert.equal(
      formatReconnectingBanner(3, DEFAULT_DOWNLOAD_MAX_RETRIES, saved),
      'Reconnecting (attempt 3/8) — keeping 1.42 GB saved...',
    );
  });
});

describe('downloadResumeUtils — partial downloads map & lookup', () => {
  it('normalizes entries case-insensitively and ignores zero/empty entries', () => {
    const map = normalizePartialDownloadsMap([
      { filename: 'ModelA.gguf', partialBytes: 512 * 1024 * 1024, updatedAt: 1700000000000 },
      { filename: 'Empty.gguf', partialBytes: 0, updatedAt: 1700000000000 },
      { filename: '  ', partialBytes: 1024, updatedAt: 1700000000000 },
    ]);

    assert.equal(Object.keys(map).length, 1);
    const found = lookupPartialDownload(map, 'modela.gguf');
    assert.ok(found);
    assert.equal(found.filename, 'ModelA.gguf');
    assert.equal(found.partialBytes, 512 * 1024 * 1024);
    assert.equal(lookupPartialDownload(map, 'missing.gguf'), null);
  });

  it('aggregates partial bytes across multi-file Slot 2 GGUF bundles', () => {
    const map = normalizePartialDownloadsMap([
      { filename: 'embeddinggemma-2-300m-q4_k_m.gguf', partialBytes: 120 * 1024 * 1024, updatedAt: 10 },
      { filename: 'mmproj-embeddinggemma-2-f16.gguf', partialBytes: 45 * 1024 * 1024, updatedAt: 20 },
    ]);
    const agg = sumPartialsForFilenames(map, [
      'embeddinggemma-2-300m-q4_k_m.gguf',
      'mmproj-embeddinggemma-2-f16.gguf',
    ]);
    assert.equal(agg.totalSavedBytes, 165 * 1024 * 1024);
    assert.deepEqual(agg.matchingFilenames, [
      'embeddinggemma-2-300m-q4_k_m.gguf',
      'mmproj-embeddinggemma-2-f16.gguf',
    ]);
  });
});

describe('MiLlamaServerPlugin.java — resumable Range downloader contract', () => {
  const javaSource = fs.readFileSync(JAVA_PLUGIN_PATH, 'utf8');

  it('uses 64-bit long sizes everywhere for >2.14 GB models', () => {
    assert.match(javaSource, /getContentLengthLong\(\)/);
    assert.match(javaSource, /optLong\(/);
    assert.match(javaSource, /long existingBytes/);
    assert.match(javaSource, /long downloadedBytes/);
  });

  it('implements manual redirects, strict initial-host auth, Accept-Encoding identity, and HTTP Range', () => {
    assert.match(javaSource, /setInstanceFollowRedirects\(false\)/);
    assert.match(javaSource, /setRequestProperty\("Accept-Encoding",\s*"identity"\)/);
    assert.match(javaSource, /setRequestProperty\("Range",\s*"bytes="\s*\+\s*rangeStart\s*\+\s*"-"\)/);
    assert.match(javaSource, /shouldSendAuthHeader/);
    assert.doesNotMatch(javaSource, /\.endsWith\("\.huggingface\.co"\)/);
  });

  it('handles HTTP 206 append, 200 restart, 416 range check, and 401/403/404 auth errors cleanly', () => {
    assert.match(javaSource, /HttpURLConnection\.HTTP_PARTIAL/);
    assert.match(javaSource, /HttpURLConnection\.HTTP_OK/);
    assert.match(javaSource, /status == 416/);
    assert.match(javaSource, /status == 401 \|\| status == 403/);
    assert.match(javaSource, /status == 404/);
    assert.match(javaSource, /new FileOutputStream\(partFile,\s*appendMode\)/);
    assert.match(javaSource, /parseContentRangeTotal/);
  });

  it('uses 256 KB streaming buffer, up to 8 retries, and 64 KB retry reset threshold', () => {
    assert.match(javaSource, /DOWNLOAD_BUFFER_BYTES\s*=\s*256\s*\*\s*1024/);
    assert.match(javaSource, /DOWNLOAD_MAX_RETRIES\s*=\s*8/);
    assert.match(javaSource, /DOWNLOAD_RETRY_RESET_BYTES\s*=\s*64L\s*\*\s*1024L/);
    assert.match(javaSource, /2000L,\s*4000L,\s*6000L,\s*10000L,\s*15000L,\s*20000L/);
  });

  it('exposes pauseDownload, deletePartialDownload, listPartialDownloads, and downloadProgress events', () => {
    assert.match(javaSource, /@PluginMethod\s+public void pauseDownload\(PluginCall call\)/);
    assert.match(javaSource, /@PluginMethod\s+public void deletePartialDownload\(PluginCall call\)/);
    assert.match(javaSource, /@PluginMethod\s+public void listPartialDownloads\(PluginCall call\)/);
    assert.match(javaSource, /notifyListeners\("downloadProgress"/);
  });

  it('has zero unguarded JSArray.put(double) calls that could trigger javac JSONException errors', () => {
    assert.doesNotMatch(javaSource, /\.put\(\(double\)/);
  });
});
