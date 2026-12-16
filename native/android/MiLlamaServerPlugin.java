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
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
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
    private static final int STREAM_BUFFER_BYTES = 1024 * 1024; // 1 MB chunked streaming buffer
    private static final long PROGRESS_THROTTLE_MS = 200L;
    private static final String MODELS_DIR_NAME = "models";
    private static final String EXPORT_SUBDIR = "MiModels";
    private static final Pattern PID_PATTERN = Pattern.compile("pid=(\\d+)");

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
        if (targetUrl == null) return false;
        String host = targetUrl.getHost();
        if (host == null) return false;
        String lower = host.toLowerCase(Locale.ROOT);
        if (lower.equals("huggingface.co") || lower.endsWith(".huggingface.co")) {
            return true;
        }
        return initialHost != null && lower.equals(initialHost.toLowerCase(Locale.ROOT));
    }

    /**
     * Streams a `.gguf` or `.litertlm` model file directly to `filesDir/models/<filename>.part`
     * using 1 MB chunks, optional Hugging Face `Authorization: Bearer <authToken>` header
     * (preserving auth across HF redirects without leaking it to presigned CDN hosts),
     * atomic byte-size verification (`minBytes`), and rename to `<filename>`.
     */
    @PluginMethod
    public void downloadModel(PluginCall call) {
        final String rawUrl = call.getString("url", "");
        final String safeFileName = sanitizeModelFileName(call.getString("filename", ""));
        final long minBytes = call.getData().optLong("minBytes", 0L);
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

        executor.execute(() -> {
            File modelsDir = getModelsDir();
            File partFile = new File(modelsDir, safeFileName + ".part");
            File dstFile = new File(modelsDir, safeFileName);
            HttpURLConnection conn = null;

            try {
                if (partFile.exists()) {
                    partFile.delete();
                }

                URL currentUrl = new URL(rawUrl);
                String initialHost = currentUrl.getHost();
                int redirects = 0;
                int status = -1;

                while (redirects <= 8) {
                    conn = (HttpURLConnection) currentUrl.openConnection();
                    conn.setRequestMethod("GET");
                    conn.setInstanceFollowRedirects(false);
                    conn.setConnectTimeout(30_000);
                    conn.setReadTimeout(120_000);
                    conn.setRequestProperty("User-Agent", "MiAndroidApp/1.0");
                    if (!authToken.isEmpty() && shouldSendAuthHeader(currentUrl, initialHost)) {
                        conn.setRequestProperty("Authorization", "Bearer " + authToken);
                    }

                    status = conn.getResponseCode();
                    if (status == HttpURLConnection.HTTP_MOVED_PERM
                            || status == HttpURLConnection.HTTP_MOVED_TEMP
                            || status == HttpURLConnection.HTTP_SEE_OTHER
                            || status == 307
                            || status == 308) {
                        String location = conn.getHeaderField("Location");
                        conn.disconnect();
                        conn = null;
                        if (location == null || location.trim().isEmpty()) {
                            throw new IOException("Redirect response missing Location header (HTTP " + status + ")");
                        }
                        currentUrl = new URL(currentUrl, location.trim());
                        redirects++;
                        continue;
                    }
                    break;
                }

                if (status == 401 || status == 403) {
                    throw new IOException(
                            "HTTP " + status + " Unauthorized — this gated model requires a valid Hugging Face token (hf_...) with Gemma license accepted."
                    );
                }
                if (status < 200 || status >= 300) {
                    throw new IOException("Download failed with HTTP " + status + " for " + safeFileName);
                }

                long contentLength = Build.VERSION.SDK_INT >= Build.VERSION_CODES.N
                        ? conn.getContentLengthLong()
                        : conn.getContentLength();
                long expectedTotal = contentLength > 0L ? contentLength : Math.max(0L, minBytes);

                long copied;
                try (InputStream in = conn.getInputStream();
                     OutputStream out = new FileOutputStream(partFile, false)) {
                    copied = streamCopyWithProgress(in, out, "download", safeFileName, expectedTotal);
                }

                if (minBytes > 0L && copied < minBytes) {
                    partFile.delete();
                    throw new IOException(
                            "Downloaded file too small (" + copied + " bytes < expected minimum " + minBytes + " bytes)."
                    );
                }
                if (contentLength > 0L && copied < contentLength) {
                    partFile.delete();
                    throw new IOException(
                            "Download truncated (" + copied + " / " + contentLength + " bytes)."
                    );
                }

                if (dstFile.exists()) {
                    dstFile.delete();
                }
                if (!partFile.renameTo(dstFile)) {
                    try (InputStream in = new FileInputStream(partFile);
                         OutputStream out = new FileOutputStream(dstFile, false)) {
                        byte[] buf = new byte[STREAM_BUFFER_BYTES];
                        int n;
                        while ((n = in.read(buf)) != -1) {
                            out.write(buf, 0, n);
                        }
                    } finally {
                        partFile.delete();
                    }
                }

                JSObject result = new JSObject();
                result.put("ok", true);
                result.put("fileName", safeFileName);
                result.put("sizeBytes", copied);
                result.put("path", dstFile.getAbsolutePath());
                call.resolve(result);
            } catch (Exception e) {
                if (partFile.exists()) {
                    partFile.delete();
                }
                call.reject("Download failed for " + safeFileName + ": " + e.getMessage(), e);
            } finally {
                if (conn != null) {
                    conn.disconnect();
                }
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
        for (String key : new ArrayList<>(slots.keySet())) {
            stopSlotInternal(key);
        }
        executor.shutdownNow();
        super.handleOnDestroy();
    }
}
