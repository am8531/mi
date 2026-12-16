package com.am8531.mi;

import android.app.Activity;
import android.content.ClipData;
import android.content.ContentResolver;
import android.content.ContentUris;
import android.content.ContentValues;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.MediaStore;
import android.provider.OpenableColumns;

import androidx.activity.result.ActivityResult;

import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.ActivityCallback;
import com.getcapacitor.annotation.CapacitorPlugin;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.json.JSONException;

import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Embedded Native Sidecar Plugin for upstream `llama.cpp` (`libllama_server.so`).
 *
 * Supports two independent loopback-only slots inside a single Android APK:
 *   - "llm"   (default port 18081): Native Brain LLM (LFM3-1.7B / LFM2.5-1.2B / LFM2.5-2.6B / custom .gguf)
 *   - "embed" (default port 18082): Native Unified Multimodal Senses (EmbeddingGemma 2 + mmproj, --parallel 2)
 *
 * Also provides zero-WebView-RAM streaming `.gguf` Export (`MediaStore.Downloads/MiModels`)
 * and Multi-Select Import (`ACTION_OPEN_DOCUMENT`) using 1 MB chunked buffers on a background thread.
 */
@CapacitorPlugin(name = "MiLlamaServer")
public class MiLlamaServerPlugin extends Plugin {

    private static final int MAX_LOG_LINES = 80;
    private static final int HEALTH_POLL_INTERVAL_MS = 250;
    private static final long HEALTH_TIMEOUT_MS = 60_000L;
    private static final int STREAM_BUFFER_BYTES = 1024 * 1024; // 1 MB chunked streaming buffer for export/import
    private static final int DOWNLOAD_BUFFER_BYTES = 256 * 1024; // 256 KB streaming buffer for resumable HTTP downloads
    private static final int DOWNLOAD_CONNECT_TIMEOUT_MS = 20_000;
    private static final int DOWNLOAD_READ_TIMEOUT_MS = 30_000;
    private static final int DOWNLOAD_MAX_REDIRECTS = 8;
    private static final int DOWNLOAD_MAX_RETRIES = 8;
    private static final long[] DOWNLOAD_RETRY_BACKOFF_MS = new long[]{
            2000L, 4000L, 6000L, 10000L, 15000L, 20000L
    };
    private static final long DOWNLOAD_RETRY_RESET_BYTES = 64L * 1024L; // Reset retry counter after >= 64 KB progress
    private static final long DOWNLOAD_FLUSH_INTERVAL_BYTES = 1024L * 1024L; // Periodic flush every ~1 MB
    private static final long PROGRESS_THROTTLE_MS = 200L;
    private static final String MODELS_DIR_NAME = "models";
    private static final String EXPORT_SUBDIR = "MiModels";
    private static final Pattern PID_PATTERN = Pattern.compile("pid=(\\d+)");
    private static final Pattern CONTENT_RANGE_PATTERN = Pattern.compile(
            "bytes\\s+(?:\\*|(\\d+)-(\\d+))/(\\d+|\\*)",
            Pattern.CASE_INSENSITIVE
    );

    private static final class ActiveDownloadControl {
        final AtomicBoolean paused = new AtomicBoolean(false);
        volatile HttpURLConnection currentConnection = null;
        volatile Thread workerThread = null;

        void requestPause() {
            paused.set(true);
            HttpURLConnection c = currentConnection;
            if (c != null) {
                try {
                    c.disconnect();
                } catch (Exception ignored) {
                    // ignore disconnect errors during pause
                }
            }
            Thread t = workerThread;
            if (t != null) {
                t.interrupt();
            }
        }
    }

    private static final class PausedDownloadException extends Exception {
        PausedDownloadException() {
            super("Download paused");
        }
    }

    private static final class PermanentDownloadException extends Exception {
        PermanentDownloadException(String message) {
            super(message);
        }
    }

    private static final class SlotHandle {
        final String slot;
        final int port;
        final Process process;
        final ArrayDeque<String> logRing = new ArrayDeque<>(MAX_LOG_LINES);
        final Thread drainThread;

        SlotHandle(String slot, int port, Process process) {
            this.slot = slot;
            this.port = port;
            this.process = process;
            this.drainThread = new Thread(this::drainOutput, "mi-llama-log-" + slot);
            this.drainThread.setDaemon(true);
            this.drainThread.start();
        }

        private void drainOutput() {
            try (BufferedReader reader = new BufferedReader(
                    new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8))) {
                String line;
                while ((line = reader.readLine()) != null) {
                    synchronized (logRing) {
                        if (logRing.size() >= MAX_LOG_LINES) {
                            logRing.pollFirst();
                        }
                        logRing.addLast(line);
                    }
                }
            } catch (IOException ignored) {
                // Stream closed when process exits
            }
        }

        List<String> tailLogs(int maxLines) {
            synchronized (logRing) {
                int size = logRing.size();
                int skip = Math.max(0, size - maxLines);
                List<String> out = new ArrayList<>(Math.min(size, maxLines));
                int idx = 0;
                for (String line : logRing) {
                    if (idx++ >= skip) {
                        out.add(line);
                    }
                }
                return out;
            }
        }

        boolean isRunning() {
            return process != null && process.isAlive();
        }

        void stop() {
            if (process != null) {
                try {
                    process.destroy();
                    if (!process.waitFor(450, TimeUnit.MILLISECONDS)) {
                        process.destroyForcibly();
                    }
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    process.destroyForcibly();
                } catch (Exception ignored) {
                    try {
                        process.destroyForcibly();
                    } catch (Exception ignored2) {
                        // ignore
                    }
                }
            }
        }
    }

    private final ConcurrentHashMap<String, SlotHandle> slots = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, ActiveDownloadControl> activeDownloads = new ConcurrentHashMap<>();
    private final ExecutorService executor = Executors.newCachedThreadPool();

    private static String normalizeSlot(String raw) {
        if (raw == null) return "llm";
        String trimmed = raw.trim().toLowerCase(Locale.ROOT);
        if ("embed".equals(trimmed)) return "embed";
        return "llm";
    }

    private static String stripFileScheme(String rawPath) {
        if (rawPath == null) return "";
        String p = rawPath.trim();
        if (p.startsWith("file://")) {
            p = p.substring("file://".length());
        }
        return p;
    }

    private static String sanitizeModelFileName(String rawName) {
        if (rawName == null) return null;
        String base = new File(rawName.trim()).getName().trim();
        if (base.isEmpty() || base.contains("..") || base.contains("/") || base.contains("\\")) {
            return null;
        }
        String lower = base.toLowerCase(Locale.ROOT);
        if (!lower.endsWith(".gguf") && !lower.endsWith(".litertlm")) {
            return null;
        }
        return base;
    }

    private static String sanitizeTextFileName(String rawName) {
        if (rawName == null) return null;
        String base = new File(rawName.trim()).getName().trim();
        if (base.isEmpty() || base.contains("..") || base.contains("/") || base.contains("\\")) {
            return null;
        }
        String lower = base.toLowerCase(Locale.ROOT);
        if (!lower.endsWith(".jsonl") && !lower.endsWith(".json") && !lower.endsWith(".txt")) {
            return null;
        }
        return base;
    }

    private static boolean isThinkingCapableModel(String modelPath, Boolean explicitFlag) {
        if (explicitFlag != null) {
            return explicitFlag;
        }
        String name = new File(modelPath).getName().toLowerCase(Locale.ROOT);
        return name.contains("lfm3")
                || name.contains("gemma-4")
                || name.contains("gemma_4")
                || name.contains("gemma4")
                || name.contains("qwen3")
                || name.contains("deepseek-r1");
    }

    private static long extractPid(Process process) {
        try {
            Matcher m = PID_PATTERN.matcher(process.toString());
            if (m.find()) {
                return Long.parseLong(m.group(1));
            }
        } catch (Exception ignored) {
            // fallback
        }
        return -1L;
    }

    private static boolean checkHealthReady(int port) {
        HttpURLConnection conn = null;
        try {
            URL url = new URL("http://127.0.0.1:" + port + "/health");
            conn = (HttpURLConnection) url.openConnection();
            conn.setRequestMethod("GET");
            conn.setConnectTimeout(1000);
            conn.setReadTimeout(1000);
            int code = conn.getResponseCode();
            if (code == 200) {
                String body = readStreamUtf8(conn.getInputStream());
                return body == null || !body.toLowerCase(Locale.ROOT).contains("loading");
            }
            return false;
        } catch (Exception ignored) {
            return false;
        } finally {
            if (conn != null) {
                conn.disconnect();
            }
        }
    }

    private static String readStreamUtf8(InputStream stream) throws IOException {
        if (stream == null) return "";
        try (InputStream in = stream; ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) != -1) {
                out.write(buf, 0, n);
            }
            return new String(out.toByteArray(), StandardCharsets.UTF_8);
        }
    }

    private File getModelsDir() {
        File dir = new File(getContext().getFilesDir(), MODELS_DIR_NAME);
        if (!dir.exists()) {
            dir.mkdirs();
        }
        return dir;
    }

    private void emitTransferProgress(
            String mode,
            String fileName,
            long bytesCopied,
            long totalBytes
    ) {
        int percent = totalBytes > 0
                ? (int) Math.max(0L, Math.min(100L, Math.round((bytesCopied * 100.0) / totalBytes)))
                : 0;
        JSObject payload = new JSObject();
        payload.put("mode", mode);
        payload.put("fileName", fileName);
        payload.put("bytesCopied", bytesCopied);
        payload.put("totalBytes", Math.max(bytesCopied, totalBytes));
        payload.put("percent", percent);
        notifyListeners("modelTransferProgress", payload);
    }

    private long streamCopyWithProgress(
            InputStream in,
            OutputStream out,
            String mode,
            String fileName,
            long totalBytes
    ) throws IOException {
        byte[] buffer = new byte[STREAM_BUFFER_BYTES];
        long copied = 0L;
        long lastEmitMs = 0L;
        emitTransferProgress(mode, fileName, 0L, totalBytes);

        int read;
        while ((read = in.read(buffer)) != -1) {
            out.write(buffer, 0, read);
            copied += read;
            long now = System.currentTimeMillis();
            if (now - lastEmitMs >= PROGRESS_THROTTLE_MS) {
                lastEmitMs = now;
                emitTransferProgress(mode, fileName, copied, totalBytes);
            }
        }
        out.flush();
        emitTransferProgress(mode, fileName, copied, Math.max(copied, totalBytes));
        return copied;
    }

    private long exportSingleFileInternal(File srcFile, String safeFileName) throws IOException {
        long totalBytes = srcFile.length();
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ContentResolver resolver = getContext().getContentResolver();
            String relativePath = Environment.DIRECTORY_DOWNLOADS + "/" + EXPORT_SUBDIR;
            String relativePathWithSlash = relativePath + "/";

            // Delete any existing copy with the same filename in Download/MiModels before writing
            String selection = MediaStore.Downloads.DISPLAY_NAME + "=? AND ("
                    + MediaStore.Downloads.RELATIVE_PATH + "=? OR "
                    + MediaStore.Downloads.RELATIVE_PATH + "=?)";
            String[] selectionArgs = new String[]{safeFileName, relativePathWithSlash, relativePath};
            try (Cursor cursor = resolver.query(
                    MediaStore.Downloads.EXTERNAL_CONTENT_URI,
                    new String[]{MediaStore.Downloads._ID},
                    selection,
                    selectionArgs,
                    null
            )) {
                if (cursor != null) {
                    int idCol = cursor.getColumnIndex(MediaStore.Downloads._ID);
                    while (cursor.moveToNext()) {
                        if (idCol >= 0) {
                            long existingId = cursor.getLong(idCol);
                            Uri existingUri = ContentUris.withAppendedId(
                                    MediaStore.Downloads.EXTERNAL_CONTENT_URI,
                                    existingId
                            );
                            resolver.delete(existingUri, null, null);
                        }
                    }
                }
            } catch (Exception ignored) {
                // Proceed to insert if prior cleanup query fails
            }

            ContentValues values = new ContentValues();
            values.put(MediaStore.Downloads.DISPLAY_NAME, safeFileName);
            values.put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream");
            values.put(MediaStore.Downloads.RELATIVE_PATH, relativePath);
            values.put(MediaStore.Downloads.IS_PENDING, 1);

            Uri targetUri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
            if (targetUri == null) {
                throw new IOException("MediaStore.Downloads.insert returned null for " + safeFileName);
            }

            try (InputStream in = new FileInputStream(srcFile);
                 OutputStream out = resolver.openOutputStream(targetUri, "w")) {
                if (out == null) {
                    throw new IOException("Could not open MediaStore output stream for " + safeFileName);
                }
                long copied = streamCopyWithProgress(in, out, "export", safeFileName, totalBytes);
                ContentValues publishValues = new ContentValues();
                publishValues.put(MediaStore.Downloads.IS_PENDING, 0);
                resolver.update(targetUri, publishValues, null, null);
                return copied;
            } catch (IOException | RuntimeException e) {
                try {
                    resolver.delete(targetUri, null, null);
                } catch (Exception ignored) {
                    // ignore cleanup failure
                }
                throw e;
            }
        } else {
            File downloadsDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS);
            File miModelsDir = new File(downloadsDir, EXPORT_SUBDIR);
            if (!miModelsDir.exists()) {
                miModelsDir.mkdirs();
            }
            File dstFile = new File(miModelsDir, safeFileName);
            try (InputStream in = new FileInputStream(srcFile);
                 OutputStream out = new FileOutputStream(dstFile, false)) {
                return streamCopyWithProgress(in, out, "export", safeFileName, totalBytes);
            }
        }
    }

    private void stopSlotInternal(String slot) {
        SlotHandle existing = slots.remove(slot);
        if (existing != null) {
            existing.stop();
        }
    }

    @PluginMethod
    public void startServer(PluginCall call) {
        final String slot = normalizeSlot(call.getString("slot", "llm"));
        final String rawModelPath = call.getString("modelPath", "");
        final String rawMmprojPath = call.getString("mmprojPath", null);
        final int defaultPort = "embed".equals(slot) ? 18082 : 18081;
        final int port = call.getInt("port", defaultPort);
        final int ctxSize = call.getInt("ctxSize", "embed".equals(slot) ? 8192 : 2048);
        final int threads = Math.max(1, Math.min(8, call.getInt("threads", "embed".equals(slot) ? 4 : 6)));
        final boolean embeddings = Boolean.TRUE.equals(call.getBoolean("embeddings", "embed".equals(slot)));
        final Boolean supportsThinking = call.getBoolean("supportsThinking");
        final Integer batchSizeObj = call.getInt("batchSize");
        final int batchSize = batchSizeObj != null ? batchSizeObj : (embeddings ? 2048 : 0);

        if (port < 1024 || port > 65535) {
            call.reject("Invalid loopback port: " + port);
            return;
        }

        final String modelPath = stripFileScheme(rawModelPath);
        if (modelPath.isEmpty()) {
            call.reject("modelPath is required");
            return;
        }

        final String mmprojPath = rawMmprojPath != null ? stripFileScheme(rawMmprojPath) : "";

        executor.execute(() -> {
            try {
                File modelFile = new File(modelPath);
                if (!modelFile.exists() || !modelFile.isFile()) {
                    call.reject("GGUF model file not found at: " + modelPath);
                    return;
                }

                if (!mmprojPath.isEmpty()) {
                    File mmprojFile = new File(mmprojPath);
                    if (!mmprojFile.exists() || !mmprojFile.isFile()) {
                        call.reject("mmproj GGUF file not found at: " + mmprojPath);
                        return;
                    }
                }

                String nativeLibDir = getContext().getApplicationInfo().nativeLibraryDir;
                File binary = new File(nativeLibDir, "libllama_server.so");
                if (!binary.exists()) {
                    call.reject("Bundled native binary not found at: " + binary.getAbsolutePath());
                    return;
                }

                // Stop any existing server running in this slot before spawning
                stopSlotInternal(slot);

                List<String> cmd = new ArrayList<>();
                cmd.add(binary.getAbsolutePath());
                cmd.add("-m");
                cmd.add(modelPath);
                cmd.add("--host");
                cmd.add("127.0.0.1");
                cmd.add("--port");
                cmd.add(String.valueOf(port));
                cmd.add("-c");
                cmd.add(String.valueOf(ctxSize));
                cmd.add("-t");
                cmd.add(String.valueOf(threads));
                cmd.add("--no-webui");

                if (batchSize > 0) {
                    cmd.add("-b");
                    cmd.add(String.valueOf(batchSize));
                    cmd.add("-ub");
                    cmd.add(String.valueOf(batchSize));
                }

                if (embeddings) {
                    cmd.add("--embeddings");
                    cmd.add("--parallel");
                    cmd.add("2");
                } else {
                    // Fast mobile KV-cache reuse + flash attention + GGUF Jinja chat templates.
                    cmd.add("--flash-attn");
                    cmd.add("auto");
                    cmd.add("--cache-reuse");
                    cmd.add("256");
                    cmd.add("--jinja");
                    // Only disable thinking budget on reasoning-capable models (LFM3 / Gemma 4 / Qwen3).
                    if (isThinkingCapableModel(modelPath, supportsThinking)) {
                        cmd.add("--reasoning-budget");
                        cmd.add("0");
                    }
                }

                if (!mmprojPath.isEmpty()) {
                    cmd.add("--mmproj");
                    cmd.add(mmprojPath);
                }

                ProcessBuilder pb = new ProcessBuilder(cmd);
                pb.redirectErrorStream(true);
                Map<String, String> env = pb.environment();
                String existingLd = env.get("LD_LIBRARY_PATH");
                env.put(
                        "LD_LIBRARY_PATH",
                        existingLd != null && !existingLd.isEmpty()
                                ? nativeLibDir + ":" + existingLd
                                : nativeLibDir
                );

                Process process = pb.start();
                SlotHandle handle = new SlotHandle(slot, port, process);
                slots.put(slot, handle);

                long deadline = System.currentTimeMillis() + HEALTH_TIMEOUT_MS;
                while (System.currentTimeMillis() < deadline) {
                    if (!process.isAlive()) {
                        try {
                            Thread.sleep(150);
                        } catch (InterruptedException ie) {
                            Thread.currentThread().interrupt();
                        }
                        int exitCode = process.exitValue();
                        slots.remove(slot, handle);
                        String tail = String.join("\n", handle.tailLogs(15));
                        call.reject(
                                "llama-server (" + slot + ") exited early with code " + exitCode
                                        + (tail.isEmpty() ? "" : "\n" + tail)
                        );
                        return;
                    }

                    if (checkHealthReady(port)) {
                        JSObject result = new JSObject();
                        result.put("ok", true);
                        result.put("port", port);
                        result.put("pid", extractPid(process));
                        call.resolve(result);
                        return;
                    }

                    try {
                        Thread.sleep(HEALTH_POLL_INTERVAL_MS);
                    } catch (InterruptedException ie) {
                        Thread.currentThread().interrupt();
                        handle.stop();
                        slots.remove(slot, handle);
                        call.reject("Interrupted while waiting for llama-server (" + slot + ") health check");
                        return;
                    }
                }

                // Timeout waiting for /health
                handle.stop();
                slots.remove(slot, handle);
                String tail = String.join("\n", handle.tailLogs(15));
                call.reject(
                        "Timed out waiting 60s for llama-server (" + slot + ") on port " + port
                                + (tail.isEmpty() ? "" : "\n" + tail)
                );
            } catch (Exception e) {
                call.reject("Failed to start llama-server (" + slot + "): " + e.getMessage(), e);
            }
        });
    }

    @PluginMethod
    public void stopServer(PluginCall call) {
        final String rawSlot = call.getString("slot", "llm");
        executor.execute(() -> {
            if ("all".equalsIgnoreCase(rawSlot)) {
                for (String key : new ArrayList<>(slots.keySet())) {
                    stopSlotInternal(key);
                }
            } else {
                stopSlotInternal(normalizeSlot(rawSlot));
            }
            JSObject result = new JSObject();
            result.put("ok", true);
            call.resolve(result);
        });
    }

    @PluginMethod
    public void getStatus(PluginCall call) {
        final String slot = normalizeSlot(call.getString("slot", "llm"));
        SlotHandle handle = slots.get(slot);
        boolean running = handle != null && handle.isRunning();
        int port = handle != null ? handle.port : ("embed".equals(slot) ? 18082 : 18081);

        JSArray logsArr = new JSArray();
        if (handle != null) {
            for (String line : handle.tailLogs(30)) {
                logsArr.put(line);
            }
        }

        JSObject result = new JSObject();
        result.put("running", running);
        result.put("port", port);
        result.put("logs", logsArr);
        call.resolve(result);
    }

    @PluginMethod
    public void httpRequest(PluginCall call) {
        final Integer portObj = call.getInt("port");
        final String path = call.getString("path", "/health");
        final String method = call.getString("method", "GET").trim().toUpperCase(Locale.ROOT);
        final String body = call.getString("body", null);
        final int timeoutMs = Math.max(2000, Math.min(180_000, call.getInt("timeoutMs", 45_000)));

        if (portObj == null || portObj < 1024 || portObj > 65535) {
            call.reject("Invalid port for loopback httpRequest");
            return;
        }
        if (path == null || !path.startsWith("/")) {
            call.reject("httpRequest path must start with '/'");
            return;
        }
        final int port = portObj;

        executor.execute(() -> {
            HttpURLConnection conn = null;
            try {
                URL url = new URL("http://127.0.0.1:" + port + path);
                conn = (HttpURLConnection) url.openConnection();
                conn.setRequestMethod(method);
                conn.setConnectTimeout(Math.min(10_000, timeoutMs));
                conn.setReadTimeout(timeoutMs);
                conn.setRequestProperty("Accept", "application/json");

                if (body != null && ("POST".equals(method) || "PUT".equals(method) || "PATCH".equals(method))) {
                    byte[] payload = body.getBytes(StandardCharsets.UTF_8);
                    conn.setDoOutput(true);
                    conn.setRequestProperty("Content-Type", "application/json; charset=utf-8");
                    conn.setFixedLengthStreamingMode(payload.length);
                    try (OutputStream os = conn.getOutputStream()) {
                        os.write(payload);
                    }
                }

                int status = conn.getResponseCode();
                InputStream stream = status >= 200 && status < 400
                        ? conn.getInputStream()
                        : conn.getErrorStream();
                String respBody = readStreamUtf8(stream);

                JSObject result = new JSObject();
                result.put("status", status);
                result.put("body", respBody);
                call.resolve(result);
            } catch (Exception e) {
                call.reject("Loopback HTTP request failed (127.0.0.1:" + port + path + "): " + e.getMessage(), e);
            } finally {
                if (conn != null) {
                    conn.disconnect();
                }
            }
        });
    }

    private static boolean shouldSendAuthHeader(URL targetUrl, String initialHost) {
        if (targetUrl == null || initialHost == null || initialHost.isEmpty()) return false;
        String host = targetUrl.getHost();
        if (host == null) return false;
        return host.toLowerCase(Locale.ROOT).equals(initialHost.toLowerCase(Locale.ROOT));
    }

    private static long optLongSafe(PluginCall call, String key, long fallback) {
        if (call == null || call.getData() == null) return fallback;
        try {
            if (call.getData().has(key) && !call.getData().isNull(key)) {
                long value = call.getData().optLong(key, fallback);
                if (value >= 0L) {
                    return value;
                }
            }
        } catch (Exception ignored) {
            // fallback
        }
        return fallback;
    }

    private static long parseContentRangeTotal(String contentRange) {
        if (contentRange == null || contentRange.trim().isEmpty()) return -1L;
        Matcher m = CONTENT_RANGE_PATTERN.matcher(contentRange.trim());
        if (!m.find()) return -1L;
        String totalStr = m.group(3);
        if (totalStr == null || "*".equals(totalStr)) return -1L;
        try {
            long total = Long.parseLong(totalStr);
            return total > 0L ? total : -1L;
        } catch (NumberFormatException ignored) {
            return -1L;
        }
    }

    private static void finalizePartFile(File partFile, File dstFile) throws IOException {
        if (dstFile.exists() && !dstFile.delete()) {
            throw new IOException("Could not replace existing model file: " + dstFile.getName());
        }
        if (partFile.renameTo(dstFile)) {
            return;
        }
        try (InputStream in = new FileInputStream(partFile);
             OutputStream out = new FileOutputStream(dstFile, false)) {
            byte[] buf = new byte[DOWNLOAD_BUFFER_BYTES];
            int n;
            while ((n = in.read(buf)) != -1) {
                out.write(buf, 0, n);
            }
            out.flush();
        } finally {
            partFile.delete();
        }
    }

    private void emitDownloadProgress(
            String filename,
            long downloadedBytes,
            long totalBytes,
            long speedBytesPerSec,
            String status,
            int attempt
    ) {
        long safeDown = Math.max(0L, downloadedBytes);
        long safeTotal = totalBytes > 0L ? Math.max(safeDown, totalBytes) : 0L;
        int percent = safeTotal > 0L
                ? (int) Math.max(0L, Math.min(100L, Math.round((safeDown * 100.0) / safeTotal)))
                : 0;
        JSObject payload = new JSObject();
        payload.put("filename", filename);
        payload.put("fileName", filename);
        payload.put("downloadedBytes", safeDown);
        payload.put("totalBytes", safeTotal);
        payload.put("speedBytesPerSec", Math.max(0L, speedBytesPerSec));
        payload.put("percent", percent);
        payload.put("status", status);
        payload.put("attempt", attempt);
        payload.put("maxAttempts", DOWNLOAD_MAX_RETRIES);
        notifyListeners("downloadProgress", payload);
    }

    private HttpURLConnection openConnectionWithManualRedirects(
            String originalUrl,
            String authToken,
            long rangeStart,
            ActiveDownloadControl control
    ) throws IOException, PausedDownloadException {
        URL currentUrl = new URL(originalUrl);
        String initialHost = currentUrl.getHost();
        int redirects = 0;

        while (redirects <= DOWNLOAD_MAX_REDIRECTS) {
            if (control.paused.get()) {
                throw new PausedDownloadException();
            }

            HttpURLConnection conn = (HttpURLConnection) currentUrl.openConnection();
            conn.setRequestMethod("GET");
            conn.setInstanceFollowRedirects(false);
            conn.setConnectTimeout(DOWNLOAD_CONNECT_TIMEOUT_MS);
            conn.setReadTimeout(DOWNLOAD_READ_TIMEOUT_MS);
            conn.setRequestProperty("User-Agent", "MiAndroidApp/1.0");
            conn.setRequestProperty("Accept-Encoding", "identity");

            if (!authToken.isEmpty() && shouldSendAuthHeader(currentUrl, initialHost)) {
                conn.setRequestProperty("Authorization", "Bearer " + authToken);
            }
            if (rangeStart > 0L) {
                conn.setRequestProperty("Range", "bytes=" + rangeStart + "-");
            }

            control.currentConnection = conn;
            int status;
            try {
                status = conn.getResponseCode();
            } catch (IOException ioe) {
                conn.disconnect();
                control.currentConnection = null;
                if (control.paused.get()) {
                    throw new PausedDownloadException();
                }
                throw ioe;
            }

            if (status == HttpURLConnection.HTTP_MOVED_PERM
                    || status == HttpURLConnection.HTTP_MOVED_TEMP
                    || status == HttpURLConnection.HTTP_SEE_OTHER
                    || status == 307
                    || status == 308) {
                String location = conn.getHeaderField("Location");
                conn.disconnect();
                control.currentConnection = null;
                if (location == null || location.trim().isEmpty()) {
                    throw new IOException("Redirect response missing Location header (HTTP " + status + ")");
                }
                currentUrl = new URL(currentUrl, location.trim());
                redirects++;
                continue;
            }

            return conn;
        }

        throw new IOException("Too many redirects (>" + DOWNLOAD_MAX_REDIRECTS + ") for download URL");
    }

    private static boolean sleepInterruptiblyForRetry(long delayMs, ActiveDownloadControl control) {
        long remaining = delayMs;
        while (remaining > 0L) {
            if (control.paused.get()) {
                return false;
            }
            long slice = Math.min(100L, remaining);
            try {
                Thread.sleep(slice);
            } catch (InterruptedException ie) {
                Thread.interrupted();
                if (control.paused.get()) {
                    return false;
                }
            }
            remaining -= slice;
        }
        return !control.paused.get();
    }

    /**
     * Streams a `.gguf` or `.litertlm` model file to `filesDir/models/<filename>.part` with:
     *  - 64-bit `long` sizes throughout (supports 3 GB–8 GB+ models cleanly)
     *  - True HTTP Range (`Range: bytes=<existingBytes>-`) resume across retries, pauses, and app restarts
     *  - Manual redirect following starting from the original URL on every retry (fresh CDN tokens)
     *  - Host-scoped `Authorization: Bearer <authToken>` (never leaked to cross-host signed CDNs)
     *  - Resilient auto-retry loop (up to 8 consecutive retries, reset after >= 64 KB progress)
     *  - Preserves `.part` on pause or network drop; verifies byte floor & total before atomic rename.
     */
    @PluginMethod
    public void downloadModel(PluginCall call) {
        final String rawUrl = call.getString("url", "");
        final String rawFilename = call.getString("filename", call.getString("fileName", ""));
        final String safeFileName = sanitizeModelFileName(rawFilename);
        final long minBytes = optLongSafe(call, "minBytes", 0L);
        final String rawAuthToken = call.getString("authToken", "");
        final String authToken = rawAuthToken != null ? rawAuthToken.trim() : "";

        if (rawUrl == null || (!rawUrl.startsWith("https://") && !rawUrl.startsWith("http://"))) {
            call.reject("Valid http(s) download URL is required");
            return;
        }
        if (safeFileName == null) {
            call.reject("Valid .gguf or .litertlm filename is required");
            return;
        }

        final ActiveDownloadControl control = new ActiveDownloadControl();
        if (activeDownloads.putIfAbsent(safeFileName, control) != null) {
            call.reject("A download is already in progress for " + safeFileName);
            return;
        }

        executor.execute(() -> {
            control.workerThread = Thread.currentThread();
            File modelsDir = getModelsDir();
            File partFile = new File(modelsDir, safeFileName + ".part");
            File dstFile = new File(modelsDir, safeFileName);
            long knownTotalBytes = Math.max(0L, minBytes);
            int consecutiveRetries = 0;
            boolean retriedAfter416 = false;

            try {
                while (true) {
                    if (control.paused.get()) {
                        throw new PausedDownloadException();
                    }

                    long existingBytes = partFile.exists() && partFile.isFile() ? partFile.length() : 0L;
                    long attemptBytesRead = 0L;
                    HttpURLConnection conn = null;

                    try {
                        conn = openConnectionWithManualRedirects(rawUrl, authToken, existingBytes, control);
                        int status = conn.getResponseCode();

                        if (status == 401 || status == 403) {
                            throw new PermanentDownloadException(
                                    "Auth required (HTTP " + status + ") — add HF Token or import file offline."
                            );
                        }
                        if (status == 404) {
                            throw new PermanentDownloadException(
                                    "Model file not found on server (HTTP 404) for " + safeFileName
                            );
                        }

                        if (status == 416) {
                            long rangeTotal = parseContentRangeTotal(conn.getHeaderField("Content-Range"));
                            conn.disconnect();
                            control.currentConnection = null;
                            conn = null;

                            if (rangeTotal > 0L
                                    && existingBytes == rangeTotal
                                    && (minBytes <= 0L || rangeTotal >= minBytes)) {
                                finalizePartFile(partFile, dstFile);
                                emitDownloadProgress(safeFileName, rangeTotal, rangeTotal, 0L, "downloading", consecutiveRetries + 1);
                                JSObject result = new JSObject();
                                result.put("ok", true);
                                result.put("paused", false);
                                result.put("fileName", safeFileName);
                                result.put("filename", safeFileName);
                                result.put("sizeBytes", rangeTotal);
                                result.put("path", dstFile.getAbsolutePath());
                                call.resolve(result);
                                return;
                            }

                            if (!retriedAfter416) {
                                retriedAfter416 = true;
                                if (partFile.exists()) {
                                    partFile.delete();
                                }
                                knownTotalBytes = Math.max(0L, minBytes);
                                continue;
                            }

                            if (partFile.exists()) {
                                partFile.delete();
                            }
                            throw new PermanentDownloadException(
                                    "Server rejected range request (HTTP 416) for " + safeFileName
                            );
                        }

                        boolean appendMode;
                        long expectedTotalFromServer;

                        if (status == HttpURLConnection.HTTP_PARTIAL) {
                            // 206 Partial Content: parse Content-Range total and open in append mode
                            long parsedTotal = parseContentRangeTotal(conn.getHeaderField("Content-Range"));
                            long contentLength = conn.getContentLengthLong();
                            expectedTotalFromServer = parsedTotal > 0L
                                    ? parsedTotal
                                    : (contentLength > 0L ? existingBytes + contentLength : 0L);
                            appendMode = true;
                        } else if (status == HttpURLConnection.HTTP_OK) {
                            // 200 OK: server ignored Range or fresh download; overwrite from byte 0
                            existingBytes = 0L;
                            long contentLength = conn.getContentLengthLong();
                            expectedTotalFromServer = contentLength > 0L ? contentLength : 0L;
                            appendMode = false;
                        } else {
                            throw new IOException("Server returned HTTP " + status + " for " + safeFileName);
                        }

                        if (expectedTotalFromServer > 0L) {
                            knownTotalBytes = expectedTotalFromServer;
                        } else if (knownTotalBytes < existingBytes) {
                            knownTotalBytes = existingBytes;
                        }

                        if (expectedTotalFromServer > 0L && minBytes > 0L && expectedTotalFromServer < minBytes) {
                            if (partFile.exists()) {
                                partFile.delete();
                            }
                            throw new PermanentDownloadException(
                                    "Remote file smaller than expected (" + expectedTotalFromServer + " < " + minBytes + " bytes)."
                            );
                        }

                        long downloadedBytes = existingBytes;
                        emitDownloadProgress(
                                safeFileName,
                                downloadedBytes,
                                knownTotalBytes,
                                0L,
                                "downloading",
                                consecutiveRetries + 1
                        );

                        byte[] buffer = new byte[DOWNLOAD_BUFFER_BYTES];
                        long lastEmitMs = System.currentTimeMillis();
                        long speedWindowStartMs = lastEmitMs;
                        long speedWindowBytes = 0L;
                        long speedBytesPerSec = 0L;
                        long bytesSinceFlush = 0L;

                        try (InputStream in = conn.getInputStream();
                             FileOutputStream fos = new FileOutputStream(partFile, appendMode)) {
                            int read;
                            while ((read = in.read(buffer)) != -1) {
                                if (control.paused.get()) {
                                    fos.flush();
                                    throw new PausedDownloadException();
                                }
                                fos.write(buffer, 0, read);
                                downloadedBytes += read;
                                attemptBytesRead += read;
                                speedWindowBytes += read;
                                bytesSinceFlush += read;

                                if (bytesSinceFlush >= DOWNLOAD_FLUSH_INTERVAL_BYTES) {
                                    fos.flush();
                                    bytesSinceFlush = 0L;
                                }

                                long now = System.currentTimeMillis();
                                long speedElapsedMs = now - speedWindowStartMs;
                                if (speedElapsedMs >= 500L) {
                                    speedBytesPerSec = (speedWindowBytes * 1000L) / Math.max(1L, speedElapsedMs);
                                    speedWindowStartMs = now;
                                    speedWindowBytes = 0L;
                                }

                                if (now - lastEmitMs >= PROGRESS_THROTTLE_MS) {
                                    lastEmitMs = now;
                                    long displayTotal = expectedTotalFromServer > 0L
                                            ? expectedTotalFromServer
                                            : Math.max(knownTotalBytes, downloadedBytes);
                                    emitDownloadProgress(
                                            safeFileName,
                                            downloadedBytes,
                                            displayTotal,
                                            speedBytesPerSec,
                                            "downloading",
                                            consecutiveRetries + 1
                                    );
                                }

                                if (control.paused.get()) {
                                    fos.flush();
                                    throw new PausedDownloadException();
                                }
                            }
                            fos.flush();
                        }

                        if (control.paused.get()) {
                            throw new PausedDownloadException();
                        }

                        long finalOnDisk = partFile.exists() ? partFile.length() : downloadedBytes;
                        if (expectedTotalFromServer > 0L && finalOnDisk < expectedTotalFromServer) {
                            throw new IOException(
                                    "Stream closed early at " + finalOnDisk + " / " + expectedTotalFromServer + " bytes"
                            );
                        }
                        if (minBytes > 0L && finalOnDisk < minBytes) {
                            throw new IOException(
                                    "Downloaded size (" + finalOnDisk + " bytes) below expected minimum (" + minBytes + " bytes)"
                            );
                        }

                        finalizePartFile(partFile, dstFile);
                        emitDownloadProgress(
                                safeFileName,
                                finalOnDisk,
                                finalOnDisk,
                                speedBytesPerSec,
                                "downloading",
                                consecutiveRetries + 1
                        );

                        JSObject result = new JSObject();
                        result.put("ok", true);
                        result.put("paused", false);
                        result.put("fileName", safeFileName);
                        result.put("filename", safeFileName);
                        result.put("sizeBytes", finalOnDisk);
                        result.put("path", dstFile.getAbsolutePath());
                        call.resolve(result);
                        return;
                    } catch (PausedDownloadException pe) {
                        throw pe;
                    } catch (PermanentDownloadException pde) {
                        throw pde;
                    } catch (IOException ioe) {
                        if (control.paused.get()) {
                            throw new PausedDownloadException();
                        }

                        // Reset consecutive retry counter whenever meaningful progress (>= 64 KB) was made
                        if (attemptBytesRead >= DOWNLOAD_RETRY_RESET_BYTES) {
                            consecutiveRetries = 0;
                        }
                        consecutiveRetries++;

                        long savedNow = partFile.exists() ? partFile.length() : existingBytes;
                        if (consecutiveRetries > DOWNLOAD_MAX_RETRIES) {
                            throw new PermanentDownloadException(
                                    "Network interrupted after " + DOWNLOAD_MAX_RETRIES
                                            + " retries (partial progress kept on disk — tap Resume): "
                                            + ioe.getMessage()
                            );
                        }

                        long delayMs = DOWNLOAD_RETRY_BACKOFF_MS[
                                Math.min(consecutiveRetries - 1, DOWNLOAD_RETRY_BACKOFF_MS.length - 1)
                        ];
                        emitDownloadProgress(
                                safeFileName,
                                savedNow,
                                knownTotalBytes,
                                0L,
                                "retrying",
                                consecutiveRetries
                        );

                        if (!sleepInterruptiblyForRetry(delayMs, control)) {
                            throw new PausedDownloadException();
                        }
                    } finally {
                        if (conn != null) {
                            try {
                                conn.disconnect();
                            } catch (Exception ignored) {
                                // ignore
                            }
                        }
                        control.currentConnection = null;
                    }
                }
            } catch (PausedDownloadException pe) {
                long savedBytes = partFile.exists() ? partFile.length() : 0L;
                emitDownloadProgress(
                        safeFileName,
                        savedBytes,
                        knownTotalBytes,
                        0L,
                        "paused",
                        Math.max(1, consecutiveRetries + 1)
                );
                JSObject pausedResult = new JSObject();
                pausedResult.put("ok", false);
                pausedResult.put("paused", true);
                pausedResult.put("fileName", safeFileName);
                pausedResult.put("filename", safeFileName);
                pausedResult.put("partialBytes", savedBytes);
                pausedResult.put("sizeBytes", savedBytes);
                pausedResult.put("path", "");
                call.resolve(pausedResult);
            } catch (PermanentDownloadException pde) {
                // Keep .part on disk unless already removed on unrecoverable 416/corrupt response
                call.reject(pde.getMessage());
            } catch (Exception e) {
                // Preserve .part on unexpected I/O / runtime errors so user never loses downloaded GBs
                call.reject("Download interrupted for " + safeFileName + " (partial saved): " + e.getMessage(), e);
            } finally {
                control.currentConnection = null;
                control.workerThread = null;
                activeDownloads.remove(safeFileName, control);
            }
        });
    }

    /**
     * Requests a clean pause for an active model download, flushing and keeping `<filename>.part` on disk.
     */
    @PluginMethod
    public void pauseDownload(PluginCall call) {
        final String rawFilename = call.getString("filename", call.getString("fileName", ""));
        final String safeFileName = sanitizeModelFileName(rawFilename);
        if (safeFileName == null) {
            call.reject("Valid .gguf or .litertlm filename is required");
            return;
        }

        executor.execute(() -> {
            ActiveDownloadControl control = activeDownloads.get(safeFileName);
            if (control != null) {
                control.requestPause();
            }
            File partFile = new File(getModelsDir(), safeFileName + ".part");
            long partialBytes = partFile.exists() && partFile.isFile() ? partFile.length() : 0L;

            JSObject res = new JSObject();
            res.put("paused", true);
            res.put("filename", safeFileName);
            res.put("partialBytes", partialBytes);
            call.resolve(res);
        });
    }

    /**
     * Safely pauses any active transfer for `<filename>` and deletes `filesDir/models/<filename>.part`.
     */
    @PluginMethod
    public void deletePartialDownload(PluginCall call) {
        final String rawFilename = call.getString("filename", call.getString("fileName", ""));
        final String safeFileName = sanitizeModelFileName(rawFilename);
        if (safeFileName == null) {
            call.reject("Valid .gguf or .litertlm filename is required");
            return;
        }

        executor.execute(() -> {
            ActiveDownloadControl control = activeDownloads.get(safeFileName);
            if (control != null) {
                control.requestPause();
                long waitDeadline = System.currentTimeMillis() + 1000L;
                while (activeDownloads.get(safeFileName) == control
                        && System.currentTimeMillis() < waitDeadline) {
                    try {
                        Thread.sleep(50L);
                    } catch (InterruptedException ie) {
                        Thread.currentThread().interrupt();
                        break;
                    }
                }
            }

            File partFile = new File(getModelsDir(), safeFileName + ".part");
            boolean deleted = false;
            if (partFile.exists() && partFile.isFile()) {
                deleted = partFile.delete();
            }

            JSObject res = new JSObject();
            res.put("deleted", deleted);
            res.put("filename", safeFileName);
            call.resolve(res);
        });
    }

    /**
     * Scans `filesDir/models/` for `*.part` files and returns `{ partials: [{ filename, partialBytes, updatedAt }] }`.
     */
    @PluginMethod
    public void listPartialDownloads(PluginCall call) {
        executor.execute(() -> {
            try {
                File modelsDir = getModelsDir();
                File[] listed = modelsDir.listFiles((dir, name) ->
                        name != null && name.endsWith(".part"));
                JSArray partialsArr = new JSArray();

                if (listed != null && listed.length > 0) {
                    Arrays.sort(listed, Comparator.comparing(File::getName));
                    for (File f : listed) {
                        if (!f.isFile()) continue;
                        long sizeBytes = f.length();
                        if (sizeBytes <= 0L) continue;
                        String rawName = f.getName();
                        String stripped = rawName.substring(0, rawName.length() - ".part".length());
                        String safeName = sanitizeModelFileName(stripped);
                        if (safeName == null) continue;

                        JSObject item = new JSObject();
                        item.put("filename", safeName);
                        item.put("partialBytes", sizeBytes);
                        item.put("updatedAt", f.lastModified());
                        partialsArr.put(item);
                    }
                }

                JSObject res = new JSObject();
                res.put("partials", partialsArr);
                call.resolve(res);
            } catch (Exception e) {
                call.reject("Failed to list partial downloads: " + e.getMessage(), e);
            }
        });
    }

    /**
     * Streams a single `.gguf` or `.litertlm` from `filesDir/models/<fileName>` to `Download/MiModels/<fileName>`
     * via MediaStore.Downloads (API 29+, zero storage permissions, survives APK uninstalls).
     */
    @PluginMethod
    public void exportModel(PluginCall call) {
        final String safeFileName = sanitizeModelFileName(call.getString("fileName", ""));
        if (safeFileName == null) {
            call.reject("Valid .gguf or .litertlm fileName is required");
            return;
        }

        executor.execute(() -> {
            try {
                File srcFile = new File(getModelsDir(), safeFileName);
                if (!srcFile.exists() || !srcFile.isFile()) {
                    call.reject("Model file not found in app storage: " + safeFileName);
                    return;
                }
                long copied = exportSingleFileInternal(srcFile, safeFileName);
                JSObject result = new JSObject();
                result.put("ok", true);
                result.put("fileName", safeFileName);
                result.put("bytesCopied", copied);
                result.put("destination", "Download/" + EXPORT_SUBDIR + "/" + safeFileName);
                call.resolve(result);
            } catch (Exception e) {
                call.reject("Failed to export " + safeFileName + ": " + e.getMessage(), e);
            }
        });
    }

    /**
     * Streams ALL `.gguf` and `.litertlm` files from `filesDir/models/` into `Download/MiModels/`.
     */
    @PluginMethod
    public void exportAllModels(PluginCall call) {
        executor.execute(() -> {
            try {
                File modelsDir = getModelsDir();
                File[] listed = modelsDir.listFiles((dir, name) ->
                        sanitizeModelFileName(name) != null);
                JSArray exportedArr = new JSArray();
                if (listed != null && listed.length > 0) {
                    Arrays.sort(listed, Comparator.comparing(File::getName));
                    for (File f : listed) {
                        if (!f.isFile()) continue;
                        String safeName = sanitizeModelFileName(f.getName());
                        if (safeName == null) continue;
                        long copied = exportSingleFileInternal(f, safeName);
                        JSObject item = new JSObject();
                        item.put("fileName", safeName);
                        item.put("bytesCopied", copied);
                        item.put("destination", "Download/" + EXPORT_SUBDIR + "/" + safeName);
                        exportedArr.put(item);
                    }
                }
                JSObject result = new JSObject();
                result.put("ok", true);
                result.put("exported", exportedArr);
                call.resolve(result);
            } catch (Exception e) {
                call.reject("Failed to export models: " + e.getMessage(), e);
            }
        });
    }

    /**
     * Writes a UTF-8 text/JSONL file (e.g. `mi_live_captures.jsonl`) into `Download/MiModels/`
     * via MediaStore.Downloads on Android 10+ (or public Downloads on API < 29).
     */
    @PluginMethod
    public void exportTextFile(PluginCall call) {
        final String safeFileName = sanitizeTextFileName(call.getString("fileName", ""));
        final String content = call.getString("content", "");
        if (safeFileName == null) {
            call.reject("Valid .jsonl, .json, or .txt fileName is required");
            return;
        }

        executor.execute(() -> {
            try {
                byte[] bytes = (content != null ? content : "").getBytes(StandardCharsets.UTF_8);
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    ContentResolver resolver = getContext().getContentResolver();
                    String relativePath = Environment.DIRECTORY_DOWNLOADS + "/" + EXPORT_SUBDIR;
                    String relativePathWithSlash = relativePath + "/";

                    String selection = MediaStore.Downloads.DISPLAY_NAME + "=? AND ("
                            + MediaStore.Downloads.RELATIVE_PATH + "=? OR "
                            + MediaStore.Downloads.RELATIVE_PATH + "=?)";
                    String[] selectionArgs = new String[]{safeFileName, relativePathWithSlash, relativePath};
                    try (Cursor cursor = resolver.query(
                            MediaStore.Downloads.EXTERNAL_CONTENT_URI,
                            new String[]{MediaStore.Downloads._ID},
                            selection,
                            selectionArgs,
                            null
                    )) {
                        if (cursor != null) {
                            int idCol = cursor.getColumnIndex(MediaStore.Downloads._ID);
                            while (cursor.moveToNext()) {
                                if (idCol >= 0) {
                                    long existingId = cursor.getLong(idCol);
                                    Uri existingUri = ContentUris.withAppendedId(
                                            MediaStore.Downloads.EXTERNAL_CONTENT_URI,
                                            existingId
                                    );
                                    resolver.delete(existingUri, null, null);
                                }
                            }
                        }
                    } catch (Exception ignored) {
                        // Proceed to insert
                    }

                    ContentValues values = new ContentValues();
                    values.put(MediaStore.Downloads.DISPLAY_NAME, safeFileName);
                    values.put(MediaStore.Downloads.MIME_TYPE, "application/x-ndjson");
                    values.put(MediaStore.Downloads.RELATIVE_PATH, relativePath);
                    values.put(MediaStore.Downloads.IS_PENDING, 1);

                    Uri targetUri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
                    if (targetUri == null) {
                        throw new IOException("MediaStore.Downloads.insert returned null for " + safeFileName);
                    }

                    try (OutputStream out = resolver.openOutputStream(targetUri, "w")) {
                        if (out == null) {
                            throw new IOException("Could not open MediaStore output stream for " + safeFileName);
                        }
                        out.write(bytes);
                        out.flush();
                        ContentValues publishValues = new ContentValues();
                        publishValues.put(MediaStore.Downloads.IS_PENDING, 0);
                        resolver.update(targetUri, publishValues, null, null);
                    } catch (IOException | RuntimeException e) {
                        try {
                            resolver.delete(targetUri, null, null);
                        } catch (Exception ignored) {
                            // ignore
                        }
                        throw e;
                    }
                } else {
                    File downloadsDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS);
                    File miModelsDir = new File(downloadsDir, EXPORT_SUBDIR);
                    if (!miModelsDir.exists()) {
                        miModelsDir.mkdirs();
                    }
                    File dstFile = new File(miModelsDir, safeFileName);
                    try (OutputStream out = new FileOutputStream(dstFile, false)) {
                        out.write(bytes);
                        out.flush();
                    }
                }

                JSObject result = new JSObject();
                result.put("ok", true);
                result.put("fileName", safeFileName);
                result.put("bytesWritten", bytes.length);
                result.put("destination", "Download/" + EXPORT_SUBDIR + "/" + safeFileName);
                call.resolve(result);
            } catch (Exception e) {
                call.reject("Failed to export text file " + safeFileName + ": " + e.getMessage(), e);
            }
        });
    }

    /**
     * Launches Android's native system file picker (`ACTION_OPEN_DOCUMENT`) with multi-select enabled
     * so the user can import `.gguf` files from `Downloads/MiModels` or anywhere on device storage.
     */
    @PluginMethod
    public void importModels(PluginCall call) {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
        startActivityForResult(call, intent, "handleImportModelsResult");
    }

    @ActivityCallback
    private void handleImportModelsResult(PluginCall call, ActivityResult result) {
        if (call == null) return;
        if (result == null || result.getResultCode() != Activity.RESULT_OK || result.getData() == null) {
            JSObject cancelled = new JSObject();
            cancelled.put("imported", new JSArray());
            cancelled.put("skipped", new JSArray());
            cancelled.put("cancelled", true);
            call.resolve(cancelled);
            return;
        }

        Intent data = result.getData();
        final List<Uri> uris = new ArrayList<>();
        ClipData clipData = data.getClipData();
        if (clipData != null && clipData.getItemCount() > 0) {
            for (int i = 0; i < clipData.getItemCount(); i++) {
                Uri u = clipData.getItemAt(i).getUri();
                if (u != null) {
                    uris.add(u);
                }
            }
        } else if (data.getData() != null) {
            uris.add(data.getData());
        }

        if (uris.isEmpty()) {
            JSObject empty = new JSObject();
            empty.put("imported", new JSArray());
            empty.put("skipped", new JSArray());
            empty.put("cancelled", true);
            call.resolve(empty);
            return;
        }

        executor.execute(() -> {
            ContentResolver resolver = getContext().getContentResolver();
            File modelsDir = getModelsDir();
            JSArray importedArr = new JSArray();
            JSArray skippedArr = new JSArray();

            try {
                for (Uri uri : uris) {
                    String displayName = null;
                    long declaredSize = 0L;
                    try (Cursor cursor = resolver.query(
                            uri,
                            new String[]{OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE},
                            null,
                            null,
                            null
                    )) {
                        if (cursor != null && cursor.moveToFirst()) {
                            int nameIdx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                            int sizeIdx = cursor.getColumnIndex(OpenableColumns.SIZE);
                            if (nameIdx >= 0) {
                                displayName = cursor.getString(nameIdx);
                            }
                            if (sizeIdx >= 0 && !cursor.isNull(sizeIdx)) {
                                declaredSize = Math.max(0L, cursor.getLong(sizeIdx));
                            }
                        }
                    }

                    if (displayName == null || displayName.trim().isEmpty()) {
                        String segment = uri.getLastPathSegment();
                        displayName = segment != null ? new File(segment).getName() : "";
                    }

                    String safeName = sanitizeModelFileName(displayName);
                    if (safeName == null) {
                        skippedArr.put(displayName != null ? displayName : uri.toString());
                        continue;
                    }

                    File dstFile = new File(modelsDir, safeName);
                    File tmpFile = new File(modelsDir, safeName + ".importing");
                    long copied;
                    try (InputStream in = resolver.openInputStream(uri);
                         OutputStream out = new FileOutputStream(tmpFile, false)) {
                        if (in == null) {
                            throw new IOException("Could not open input stream for " + safeName);
                        }
                        copied = streamCopyWithProgress(in, out, "import", safeName, declaredSize);
                    } catch (IOException | RuntimeException e) {
                        if (tmpFile.exists()) {
                            tmpFile.delete();
                        }
                        throw e;
                    }

                    if (dstFile.exists()) {
                        dstFile.delete();
                    }
                    if (!tmpFile.renameTo(dstFile)) {
                        // Fallback direct copy if rename across mount ever fails
                        try (InputStream in = new FileInputStream(tmpFile);
                             OutputStream out = new FileOutputStream(dstFile, false)) {
                            byte[] buf = new byte[STREAM_BUFFER_BYTES];
                            int n;
                            while ((n = in.read(buf)) != -1) {
                                out.write(buf, 0, n);
                            }
                        } finally {
                            tmpFile.delete();
                        }
                    }

                    JSObject item = new JSObject();
                    item.put("fileName", safeName);
                    item.put("sizeBytes", copied);
                    item.put("path", dstFile.getAbsolutePath());
                    importedArr.put(item);
                }

                JSObject res = new JSObject();
                res.put("imported", importedArr);
                res.put("skipped", skippedArr);
                res.put("cancelled", false);
                call.resolve(res);
            } catch (Exception e) {
                call.reject("Failed to import GGUF models: " + e.getMessage(), e);
            }
        });
    }

    @Override
    protected void handleOnDestroy() {
        for (ActiveDownloadControl control : activeDownloads.values()) {
            control.requestPause();
        }
        activeDownloads.clear();
        for (String key : new ArrayList<>(slots.keySet())) {
            stopSlotInternal(key);
        }
        executor.shutdownNow();
        super.handleOnDestroy();
    }
}
