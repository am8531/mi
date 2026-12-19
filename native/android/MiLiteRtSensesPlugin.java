package com.am8531.mi;

import android.content.Context;
import android.system.Os;
import android.util.Base64;
import android.util.Log;

import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;

import com.google.ai.edge.litertlm.Backend;
import com.google.ai.edge.litertlm.EmbeddingEngine;
import com.google.ai.edge.litertlm.EmbeddingEngineConfig;
import com.google.ai.edge.litertlm.EmbeddingOptions;
import com.google.ai.edge.litertlm.EmbeddingResponse;
import com.google.ai.edge.litertlm.InputData;

import java.io.File;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadFactory;

/**
 * MiLiteRtSensesPlugin — Native Slot 2 Multimodal Embeddings via LiteRT-LM EmbeddingEngine
 * ----------------------------------------------------------------------------------------
 * Direct `com.google.ai.edge.litertlm.EmbeddingEngine` integration (zero reflection,
 * direct typed SDK calls only).
 *
 * Key Android stability guarantees for `embeddinggemma-2-740m.litertlm` & SM8750 bundles:
 *  - Every `EmbeddingEngine` creation, `initialize()`, `computeEmbedding(...)`, and `close()`
 *    runs strictly on a dedicated single-thread background `ExecutorService`.
 *  - Non-null writable `cacheDir` ensured before engine creation.
 *  - `maxInputLength` capped at 512 tokens so Android never allocates an 8,192-token graph.
 *  - File existence, readability, and > 100 MB size validation before `initialize()`.
 *  - Generic bundles (without `sm8750` or `qualcomm` in filename) refuse NPU cleanly and
 *    always force `visionBackend = Backend.CPU()` and `audioBackend = Backend.CPU()`.
 *  - SM8750 / Qualcomm NPU bundles configure Hexagon DSP paths (`ADSP_LIBRARY_PATH` /
 *    `LD_LIBRARY_PATH`) identically to Slot 1 and keep `audioBackend = Backend.CPU()`.
 *  - Every plugin method catches `Throwable` and resolves `{ ok: false, error: ... }` so
 *    JNI / linkage / native errors never force-close the app.
 */
@CapacitorPlugin(name = "MiLiteRtSenses")
public class MiLiteRtSensesPlugin extends Plugin {
    private static final String TAG = "MiLiteRtSenses";
    private static final int DEFAULT_EMBED_DIM = 768;
    private static final int MAX_INPUT_LENGTH = 512;
    private static final long MIN_VALID_BUNDLE_BYTES = 100L * 1024L * 1024L;

    private static final String GENERIC_NPU_REFUSAL_ERROR =
        "Generic 485 MB bundle runs on CPU/GPU only; use CPU or import the SM8750 NPU bundle.";
    private static final String QUERY_TEXT_PREFIX = "task: search result | query: ";
    private static final String MEMORY_TEXT_PREFIX = "title: none | text: ";

    private static final String[] REQUIRED_QUALCOMM_NPU_LIBS = new String[] {
        "libLiteRtDispatch_Qualcomm.so",
        "libQnnHtp.so",
        "libQnnSystem.so",
    };

    private final ExecutorService executor = Executors.newSingleThreadExecutor(new ThreadFactory() {
        @Override
        public Thread newThread(Runnable r) {
            Thread t = new Thread(r, "MiLiteRtSensesWorker");
            t.setDaemon(true);
            return t;
        }
    });

    private EmbeddingEngine activeEngine = null;
    private volatile String activeBackend = null;
    private volatile String activeModelName = null;
    private volatile String lastError = null;

    @Override
    protected void handleOnDestroy() {
        super.handleOnDestroy();
        try {
            executor.execute(() -> {
                closeActiveEngineQuietly();
                activeBackend = null;
                activeModelName = null;
            });
            executor.shutdown();
        } catch (Throwable t) {
            Log.w(TAG, "Error during handleOnDestroy: " + formatThrowableError(t), t);
        }
    }

    private static String formatThrowableError(Throwable t) {
        if (t == null) {
            return "UnknownError: Unexpected null throwable";
        }
        String className = t.getClass().getSimpleName();
        if (className == null || className.isEmpty()) {
            className = t.getClass().getName();
        }
        String message = t.getMessage();
        if (message == null || message.trim().isEmpty()) {
            Throwable cause = t.getCause();
            if (cause != null && cause.getMessage() != null && !cause.getMessage().trim().isEmpty()) {
                message = cause.getClass().getSimpleName() + ": " + cause.getMessage().trim();
            } else {
                message = t.toString();
            }
        } else {
            message = message.trim();
        }
        return className + ": " + message;
    }

    private static JSObject errorResult(String message) {
        JSObject out = new JSObject();
        out.put("ok", false);
        out.put("error", message != null ? message : "Unknown LiteRT-LM Senses error");
        return out;
    }

    private static boolean isQualcommNpuBundle(String filename) {
        if (filename == null) return false;
        String lower = filename.trim().toLowerCase(Locale.US);
        return lower.contains("sm8750") || lower.contains("qualcomm");
    }

    private static String normalizePreferredBackend(String raw) {
        if (raw == null) return "cpu";
        String lower = raw.trim().toLowerCase(Locale.US);
        switch (lower) {
            case "npu":
                return "npu";
            case "gpu":
                return "gpu";
            case "auto":
                return "auto";
            case "cpu":
            default:
                return "cpu";
        }
    }

    private static String applyTextPrefix(String rawText, String purpose) {
        String clean = rawText == null ? "" : rawText.replaceAll("\\s+", " ").trim();
        if (clean.isEmpty()) return "";

        String lower = clean.toLowerCase(Locale.US);
        if (lower.startsWith("task:") || lower.startsWith("title:")) {
            return clean;
        }

        String normalizedPurpose = purpose == null ? "query" : purpose.trim().toLowerCase(Locale.US);
        if ("raw".equals(normalizedPurpose)) {
            return clean;
        }
        if ("document".equals(normalizedPurpose) || "memory".equals(normalizedPurpose)) {
            return MEMORY_TEXT_PREFIX + clean;
        }
        return QUERY_TEXT_PREFIX + clean;
    }

    private static String stripDataUrlPrefix(String raw) {
        if (raw == null) return "";
        String trimmed = raw.trim();
        if (!trimmed.startsWith("data:")) {
            return trimmed;
        }
        int commaIdx = trimmed.indexOf(',');
        return commaIdx >= 0 ? trimmed.substring(commaIdx + 1).trim() : trimmed;
    }

    private String resolveSafeCacheDir() {
        Context ctx = getContext();
        File cacheDir = ctx != null ? ctx.getCacheDir() : null;
        if (cacheDir == null && ctx != null) {
            cacheDir = new File(ctx.getFilesDir(), "litert_senses_cache");
        }
        if (cacheDir == null) {
            cacheDir = new File(System.getProperty("java.io.tmpdir", "/data/local/tmp"), "litert_senses_cache");
        }
        if (!cacheDir.exists()) {
            // Ensure directory exists before passing to EmbeddingEngineConfig.
            cacheDir.mkdirs();
        }
        return cacheDir.getAbsolutePath();
    }

    private File resolveModelFile(String rawPath) {
        if (rawPath == null || rawPath.trim().isEmpty()) {
            return null;
        }
        String trimmed = rawPath.trim();
        File direct = new File(trimmed);
        if (direct.isAbsolute() && direct.exists()) {
            return direct;
        }
        Context ctx = getContext();
        if (ctx != null) {
            File modelsCandidate = new File(new File(ctx.getFilesDir(), "models"), direct.getName());
            if (modelsCandidate.exists()) {
                return modelsCandidate;
            }
            File filesCandidate = new File(ctx.getFilesDir(), trimmed);
            if (filesCandidate.exists()) {
                return filesCandidate;
            }
        }
        return direct;
    }

    /**
     * Configures Qualcomm Hexagon DSP environment variables BEFORE NPU EmbeddingEngine initialization.
     * Mirrors Slot 1 (`MiLiteRtLlmPlugin.java`) identically.
     */
    private void configureHexagonDspEnv(String nativeLibDir) {
        if (nativeLibDir == null || nativeLibDir.trim().isEmpty()) {
            return;
        }
        try {
            String adspPath = nativeLibDir
                + ";/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp";
            Os.setenv("ADSP_LIBRARY_PATH", adspPath, true);

            String existingLd = System.getenv("LD_LIBRARY_PATH");
            String nextLd;
            if (existingLd == null || existingLd.trim().isEmpty()) {
                nextLd = nativeLibDir;
            } else if (existingLd.startsWith(nativeLibDir + ":") || existingLd.equals(nativeLibDir)) {
                nextLd = existingLd;
            } else {
                nextLd = nativeLibDir + ":" + existingLd;
            }
            Os.setenv("LD_LIBRARY_PATH", nextLd, true);
            Log.i(TAG, "Configured Hexagon DSP env: ADSP_LIBRARY_PATH=" + adspPath);
        } catch (Throwable err) {
            Log.w(TAG, "Failed to configure Hexagon DSP env via Os.setenv: " + formatThrowableError(err), err);
        }
    }

    private String verifyNpuLibraries(String nativeLibDir) {
        if (nativeLibDir == null || nativeLibDir.trim().isEmpty()) {
            return "Android nativeLibraryDir is empty — ensure android:extractNativeLibs=\"true\" and jniLibs.useLegacyPackaging = true.";
        }
        File dir = new File(nativeLibDir);
        if (!dir.exists() || !dir.isDirectory()) {
            return "nativeLibraryDir does not exist: " + nativeLibDir;
        }
        List<String> missing = new ArrayList<>();
        for (String libName : REQUIRED_QUALCOMM_NPU_LIBS) {
            File libFile = new File(dir, libName);
            if (!libFile.exists() || !libFile.isFile() || libFile.length() == 0L) {
                missing.add(libName);
            }
        }
        if (!missing.isEmpty()) {
            return "Missing Qualcomm Hexagon NPU native libraries in " + nativeLibDir + ": "
                + String.join(", ", missing)
                + " (check litert-npu-runtime-qualcomm:2.4.1, qnn-runtime:2.52.0, and useLegacyPackaging=true).";
        }
        return null;
    }

    private void closeEngineQuietly(EmbeddingEngine engine) {
        if (engine == null) {
            return;
        }
        try {
            if (engine.isInitialized()) {
                engine.close();
            }
        } catch (Throwable t) {
            Log.w(TAG, "Ignoring error while closing EmbeddingEngine: " + formatThrowableError(t), t);
        }
    }

    private void closeActiveEngineQuietly() {
        EmbeddingEngine prev = activeEngine;
        activeEngine = null;
        closeEngineQuietly(prev);
    }

    private static float[] l2NormalizeOrNull(float[] raw) {
        if (raw == null || raw.length == 0) {
            return null;
        }
        double normSq = 0.0;
        for (int i = 0; i < raw.length; i++) {
            float v = raw[i];
            if (Float.isNaN(v) || Float.isInfinite(v)) {
                return null;
            }
            normSq += (double) v * (double) v;
        }
        if (normSq < 1e-12 || Double.isNaN(normSq) || Double.isInfinite(normSq)) {
            return null;
        }
        float inv = (float) (1.0 / Math.sqrt(normSq));
        float[] out = new float[raw.length];
        for (int i = 0; i < raw.length; i++) {
            out[i] = raw[i] * inv;
        }
        return out;
    }

    private static JSArray toJsArray(float[] vec) {
        JSArray arr = new JSArray();
        for (float v : vec) {
            try {
                arr.put(Float.isFinite(v) ? (double) v : 0.0);
            } catch (org.json.JSONException ignored) {
                // Non-finite doubles cannot occur after Float.isFinite guard
            }
        }
        return arr;
    }

    @PluginMethod
    public void loadModel(final PluginCall call) {
        try {
            final String rawModelPath = call.getString("modelPath", "");
            final String preferredBackend = normalizePreferredBackend(call.getString("preferredBackend", "cpu"));

            if (rawModelPath == null || rawModelPath.trim().isEmpty()) {
                String err = "modelPath is required.";
                lastError = err;
                call.resolve(errorResult(err));
                return;
            }

            executor.execute(() -> {
                long startedAt = System.currentTimeMillis();
                EmbeddingEngine nextEngine = null;
                try {
                    File modelFile = resolveModelFile(rawModelPath);
                    if (modelFile == null || !modelFile.exists() || !modelFile.isFile()) {
                        String err = "Embedding bundle not found: "
                            + (modelFile != null ? modelFile.getAbsolutePath() : rawModelPath);
                        lastError = err;
                        call.resolve(errorResult(err));
                        return;
                    }
                    if (!modelFile.canRead()) {
                        String err = "Embedding bundle is not readable: " + modelFile.getAbsolutePath();
                        lastError = err;
                        call.resolve(errorResult(err));
                        return;
                    }
                    long fileBytes = modelFile.length();
                    if (fileBytes <= MIN_VALID_BUNDLE_BYTES) {
                        String err = "Embedding bundle is too small or incomplete ("
                            + (fileBytes / (1024L * 1024L))
                            + " MB; expected > 100 MB): "
                            + modelFile.getName();
                        lastError = err;
                        call.resolve(errorResult(err));
                        return;
                    }

                    final String filename = modelFile.getName();
                    final boolean isQualcommBundle = isQualcommNpuBundle(filename);
                    final String cacheDirPath = resolveSafeCacheDir();

                    final Backend mainBackend;
                    final Backend visionBackend;
                    final Backend audioBackend = new Backend.CPU();
                    final String selectedBackendLabel;

                    if (!isQualcommBundle) {
                        // Generic Android bundle (e.g. embeddinggemma-2-740m.litertlm):
                        // NEVER pass into Backend.NPU; force vision/audio towers to CPU.
                        if ("npu".equals(preferredBackend)) {
                            lastError = GENERIC_NPU_REFUSAL_ERROR;
                            call.resolve(errorResult(GENERIC_NPU_REFUSAL_ERROR));
                            return;
                        }
                        if ("gpu".equals(preferredBackend)) {
                            mainBackend = new Backend.GPU();
                            selectedBackendLabel = "GPU";
                        } else {
                            mainBackend = new Backend.CPU();
                            selectedBackendLabel = "CPU";
                        }
                        visionBackend = new Backend.CPU();
                    } else {
                        // SM8750 / Qualcomm NPU precompiled bundle
                        if ("npu".equals(preferredBackend) || "auto".equals(preferredBackend)) {
                            Context ctx = getContext();
                            String nativeLibDir = (ctx != null && ctx.getApplicationInfo() != null)
                                ? ctx.getApplicationInfo().nativeLibraryDir
                                : "";
                            configureHexagonDspEnv(nativeLibDir);
                            String npuLibErr = verifyNpuLibraries(nativeLibDir);
                            if (npuLibErr != null) {
                                if ("npu".equals(preferredBackend)) {
                                    lastError = npuLibErr;
                                    call.resolve(errorResult(npuLibErr));
                                    return;
                                }
                                Log.w(TAG, "SM8750 NPU libs missing during auto-select, falling back to CPU: " + npuLibErr);
                                mainBackend = new Backend.CPU();
                                visionBackend = new Backend.CPU();
                                selectedBackendLabel = "CPU";
                            } else {
                                mainBackend = new Backend.NPU(nativeLibDir);
                                visionBackend = new Backend.NPU(nativeLibDir);
                                selectedBackendLabel = "NPU";
                            }
                        } else if ("gpu".equals(preferredBackend)) {
                            mainBackend = new Backend.GPU();
                            visionBackend = new Backend.CPU();
                            selectedBackendLabel = "GPU";
                        } else {
                            mainBackend = new Backend.CPU();
                            visionBackend = new Backend.CPU();
                            selectedBackendLabel = "CPU";
                        }
                    }

                    // Properly close any previously loaded EmbeddingEngine before creating a new one.
                    closeActiveEngineQuietly();
                    activeBackend = null;
                    activeModelName = null;

                    Log.i(
                        TAG,
                        "Initializing LiteRT-LM EmbeddingEngine: model=" + filename
                            + " backend=" + selectedBackendLabel
                            + " vision=" + visionBackend.getName()
                            + " audio=" + audioBackend.getName()
                            + " maxInputLength=" + MAX_INPUT_LENGTH
                            + " cacheDir=" + cacheDirPath
                    );

                    EmbeddingEngineConfig config = new EmbeddingEngineConfig(
                        modelFile.getAbsolutePath(),
                        mainBackend,
                        visionBackend,
                        audioBackend,
                        cacheDirPath,
                        (Integer) null,
                        Integer.valueOf(MAX_INPUT_LENGTH)
                    );

                    nextEngine = new EmbeddingEngine(config);
                    nextEngine.initialize();

                    activeEngine = nextEngine;
                    activeBackend = selectedBackendLabel;
                    activeModelName = filename;
                    lastError = null;

                    long elapsedMs = System.currentTimeMillis() - startedAt;
                    JSObject res = new JSObject();
                    res.put("ok", true);
                    res.put("backend", selectedBackendLabel);
                    res.put("dim", DEFAULT_EMBED_DIM);
                    res.put("loadMs", elapsedMs);
                    res.put("modelName", filename);
                    res.put("maxInputLength", MAX_INPUT_LENGTH);
                    res.put("cacheDir", cacheDirPath);
                    call.resolve(res);
                } catch (Throwable t) {
                    closeEngineQuietly(nextEngine);
                    String errMsg = formatThrowableError(t);
                    lastError = errMsg;
                    Log.e(TAG, "loadModel failed: " + errMsg, t);
                    call.resolve(errorResult(errMsg));
                }
            });
        } catch (Throwable t) {
            String errMsg = formatThrowableError(t);
            lastError = errMsg;
            Log.e(TAG, "loadModel dispatch failed: " + errMsg, t);
            call.resolve(errorResult(errMsg));
        }
    }

    private void unloadInternal(final PluginCall call) {
        try {
            executor.execute(() -> {
                try {
                    closeActiveEngineQuietly();
                    activeBackend = null;
                    activeModelName = null;
                    JSObject res = new JSObject();
                    res.put("ok", true);
                    call.resolve(res);
                } catch (Throwable t) {
                    String errMsg = formatThrowableError(t);
                    lastError = errMsg;
                    Log.e(TAG, "unloadModel failed: " + errMsg, t);
                    call.resolve(errorResult(errMsg));
                }
            });
        } catch (Throwable t) {
            String errMsg = formatThrowableError(t);
            lastError = errMsg;
            Log.e(TAG, "unloadModel dispatch failed: " + errMsg, t);
            call.resolve(errorResult(errMsg));
        }
    }

    @PluginMethod
    public void unloadModel(final PluginCall call) {
        unloadInternal(call);
    }

    @PluginMethod
    public void unload(final PluginCall call) {
        unloadInternal(call);
    }

    @PluginMethod
    public void embedText(final PluginCall call) {
        try {
            final String rawText = call.getString("text", "");
            final String purpose = call.getString("purpose", "query");
            final String formatted = applyTextPrefix(rawText, purpose);
            if (formatted.isEmpty()) {
                String err = "text is required for embedText.";
                lastError = err;
                call.resolve(errorResult(err));
                return;
            }

            executor.execute(() -> {
                long startedAt = System.currentTimeMillis();
                try {
                    EmbeddingEngine engine = activeEngine;
                    if (engine == null || !engine.isInitialized()) {
                        String err = "LiteRT-LM EmbeddingEngine is not loaded.";
                        lastError = err;
                        call.resolve(errorResult(err));
                        return;
                    }

                    EmbeddingOptions options = new EmbeddingOptions(Boolean.TRUE, Boolean.TRUE);
                    EmbeddingResponse response = engine.computeEmbedding(
                        Collections.<InputData>singletonList(new InputData.Text(formatted)),
                        options
                    );

                    float[] normalized = l2NormalizeOrNull(response != null ? response.getEmbedding() : null);
                    if (normalized == null) {
                        String err = "EmbeddingEngine returned an empty or non-finite text vector.";
                        lastError = err;
                        call.resolve(errorResult(err));
                        return;
                    }

                    long elapsedMs = System.currentTimeMillis() - startedAt;
                    JSObject res = new JSObject();
                    res.put("ok", true);
                    res.put("embedding", toJsArray(normalized));
                    res.put("dim", normalized.length);
                    res.put("latencyMs", elapsedMs);
                    res.put("backend", activeBackend != null ? activeBackend : "CPU");
                    call.resolve(res);
                } catch (Throwable t) {
                    String errMsg = formatThrowableError(t);
                    lastError = errMsg;
                    Log.e(TAG, "embedText failed: " + errMsg, t);
                    call.resolve(errorResult(errMsg));
                }
            });
        } catch (Throwable t) {
            String errMsg = formatThrowableError(t);
            lastError = errMsg;
            Log.e(TAG, "embedText dispatch failed: " + errMsg, t);
            call.resolve(errorResult(errMsg));
        }
    }

    @PluginMethod
    public void embedImage(final PluginCall call) {
        try {
            String rawBase64 = call.getString("base64Jpeg", "");
            if (rawBase64 == null || rawBase64.trim().isEmpty()) {
                rawBase64 = call.getString("base64Image", "");
            }
            final String cleanBase64 = stripDataUrlPrefix(rawBase64);
            if (cleanBase64.isEmpty()) {
                String err = "base64Jpeg is required for embedImage.";
                lastError = err;
                call.resolve(errorResult(err));
                return;
            }

            executor.execute(() -> {
                long startedAt = System.currentTimeMillis();
                try {
                    EmbeddingEngine engine = activeEngine;
                    if (engine == null || !engine.isInitialized()) {
                        String err = "LiteRT-LM EmbeddingEngine is not loaded.";
                        lastError = err;
                        call.resolve(errorResult(err));
                        return;
                    }

                    byte[] imageBytes = Base64.decode(cleanBase64, Base64.DEFAULT);
                    if (imageBytes == null || imageBytes.length == 0) {
                        String err = "Decoded image byte payload is empty.";
                        lastError = err;
                        call.resolve(errorResult(err));
                        return;
                    }

                    // Raw image bytes only — NEVER prepend text task prefixes to image input.
                    EmbeddingOptions options = new EmbeddingOptions(Boolean.TRUE, Boolean.TRUE);
                    EmbeddingResponse response = engine.computeEmbedding(
                        Collections.<InputData>singletonList(new InputData.Image(imageBytes)),
                        options
                    );

                    float[] normalized = l2NormalizeOrNull(response != null ? response.getEmbedding() : null);
                    if (normalized == null) {
                        String err = "EmbeddingEngine returned an empty or non-finite image vector.";
                        lastError = err;
                        call.resolve(errorResult(err));
                        return;
                    }

                    long elapsedMs = System.currentTimeMillis() - startedAt;
                    JSObject res = new JSObject();
                    res.put("ok", true);
                    res.put("embedding", toJsArray(normalized));
                    res.put("dim", normalized.length);
                    res.put("latencyMs", elapsedMs);
                    res.put("backend", activeBackend != null ? activeBackend : "CPU");
                    call.resolve(res);
                } catch (Throwable t) {
                    String errMsg = formatThrowableError(t);
                    lastError = errMsg;
                    Log.e(TAG, "embedImage failed: " + errMsg, t);
                    call.resolve(errorResult(errMsg));
                }
            });
        } catch (Throwable t) {
            String errMsg = formatThrowableError(t);
            lastError = errMsg;
            Log.e(TAG, "embedImage dispatch failed: " + errMsg, t);
            call.resolve(errorResult(errMsg));
        }
    }

    @PluginMethod
    public void embedAudio(final PluginCall call) {
        try {
            String rawBase64 = call.getString("base64Audio", "");
            if (rawBase64 == null || rawBase64.trim().isEmpty()) {
                rawBase64 = call.getString("base64Wav", "");
            }
            final String cleanBase64 = stripDataUrlPrefix(rawBase64);
            if (cleanBase64.isEmpty()) {
                String err = "base64Audio is required for embedAudio.";
                lastError = err;
                call.resolve(errorResult(err));
                return;
            }

            executor.execute(() -> {
                long startedAt = System.currentTimeMillis();
                try {
                    EmbeddingEngine engine = activeEngine;
                    if (engine == null || !engine.isInitialized()) {
                        String err = "LiteRT-LM EmbeddingEngine is not loaded.";
                        lastError = err;
                        call.resolve(errorResult(err));
                        return;
                    }

                    byte[] audioBytes = Base64.decode(cleanBase64, Base64.DEFAULT);
                    if (audioBytes == null || audioBytes.length == 0) {
                        String err = "Decoded audio byte payload is empty.";
                        lastError = err;
                        call.resolve(errorResult(err));
                        return;
                    }

                    // Raw WAV audio bytes only — NEVER prepend text task prefixes to audio input.
                    EmbeddingOptions options = new EmbeddingOptions(Boolean.TRUE, Boolean.TRUE);
                    EmbeddingResponse response = engine.computeEmbedding(
                        Collections.<InputData>singletonList(new InputData.Audio(audioBytes)),
                        options
                    );

                    float[] normalized = l2NormalizeOrNull(response != null ? response.getEmbedding() : null);
                    if (normalized == null) {
                        String err = "EmbeddingEngine returned an empty or non-finite audio vector.";
                        lastError = err;
                        call.resolve(errorResult(err));
                        return;
                    }

                    long elapsedMs = System.currentTimeMillis() - startedAt;
                    JSObject res = new JSObject();
                    res.put("ok", true);
                    res.put("embedding", toJsArray(normalized));
                    res.put("dim", normalized.length);
                    res.put("latencyMs", elapsedMs);
                    res.put("backend", activeBackend != null ? activeBackend : "CPU");
                    call.resolve(res);
                } catch (Throwable t) {
                    String errMsg = formatThrowableError(t);
                    lastError = errMsg;
                    Log.e(TAG, "embedAudio failed: " + errMsg, t);
                    call.resolve(errorResult(errMsg));
                }
            });
        } catch (Throwable t) {
            String errMsg = formatThrowableError(t);
            lastError = errMsg;
            Log.e(TAG, "embedAudio dispatch failed: " + errMsg, t);
            call.resolve(errorResult(errMsg));
        }
    }

    @PluginMethod
    public void getStatus(final PluginCall call) {
        try {
            JSObject res = new JSObject();
            res.put("ok", true);
            EmbeddingEngine engine = activeEngine;
            boolean isLoaded = engine != null && engine.isInitialized();
            res.put("loaded", isLoaded);
            res.put("backend", isLoaded ? activeBackend : null);
            res.put("modelName", isLoaded ? activeModelName : null);
            res.put("lastError", lastError);
            call.resolve(res);
        } catch (Throwable t) {
            String errMsg = formatThrowableError(t);
            lastError = errMsg;
            call.resolve(errorResult(errMsg));
        }
    }
}
