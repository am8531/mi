package com.am8531.mi;

import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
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
 *   - "llm"   (default port 18081): Native Brain LLM (LFM3-1.7B / LFM2.5-1.2B / LFM2.5-2.6B)
 *   - "embed" (default port 18082): Native Unified Multimodal Senses (EmbeddingGemma 2 + mmproj)
 *
 * All HTTP traffic is routed natively over 127.0.0.1 via HttpURLConnection on a background
 * ExecutorService, bypassing Android WebView CORS / Mixed-Content restrictions on https://localhost.
 */
@CapacitorPlugin(name = "MiLlamaServer")
public class MiLlamaServerPlugin extends Plugin {

    private static final int MAX_LOG_LINES = 80;
    private static final int HEALTH_POLL_INTERVAL_MS = 250;
    private static final long HEALTH_TIMEOUT_MS = 60_000L;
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
        String trimmed = raw.trim().toLowerCase();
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
                return body == null || !body.toLowerCase().contains("loading");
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
        final int ctxSize = call.getInt("ctxSize", "embed".equals(slot) ? 8192 : 4096);
        final int threads = Math.max(1, Math.min(8, call.getInt("threads", 4)));
        final boolean embeddings = Boolean.TRUE.equals(call.getBoolean("embeddings", "embed".equals(slot)));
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
        final String method = call.getString("method", "GET").trim().toUpperCase();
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

    @Override
    protected void handleOnDestroy() {
        for (String key : new ArrayList<>(slots.keySet())) {
            stopSlotInternal(key);
        }
        executor.shutdownNow();
        super.handleOnDestroy();
    }
}
