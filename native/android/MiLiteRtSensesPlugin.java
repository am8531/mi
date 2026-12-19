package com.am8531.mi;

import android.app.ActivityManager;
import android.app.ApplicationExitInfo;
import android.content.Context;
import android.content.SharedPreferences;
import android.os.Build;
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

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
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
 * Key Android stability & crash-diagnostic guarantees:
 *  - Every `EmbeddingEngine` creation, `initialize()`, `computeEmbedding(...)`, and `close()`
 *    runs strictly on a dedicated single-thread background `ExecutorService` wrapped in
 *    `try { ... } catch (Throwable t)`.
 *  - Safe text-only boot by default (`multimodalTowers = false` -> `visionBackend = null`,
 *    `audioBackend = null`, `backend = Backend.CPU()`, `maxInputLength = 512`).
 *  - Opt-in multimodal mode (`multimodalTowers = true`) enables CPU vision & audio towers
 *    (or NPU vision + CPU audio on SM8750 bundles).
 *  - Pre-load disk guard verifies real local path (rejecting `content://`), readability,
 *    size > 50 MB, and exact 8-byte `"LITERTLM"` container header.
 *  - Synchronous `SharedPreferences.edit()...commit()` stage breadcrumbs (`stage_1_validate_file`
 *    through `stage_6_ready`) plus Android 11+ `ApplicationExitInfo` crash diagnostics via
 *    `getLastCrashInfo`.
 */
@CapacitorPlugin(name = "MiLiteRtSenses")
public class MiLiteRtSensesPlugin extends Plugin {
    private static final String TAG = "MiLiteRtSenses";
    private static final int DEFAULT_EMBED_DIM = 768;
    private static final int MAX_INPUT_LENGTH = 512;
    private static final long MIN_VALID_BUNDLE_BYTES = 50_000_000L;
    private static final String LITERTLM_MAGIC_HEADER = "LITERTLM";
    private static final int MAX_EXIT_TRACE_CHARS = 800;

    private static final String DIAG_PREFS_NAME = "mi_slot2_crash_diag_v1";
    private static final String KEY_DIAG_STAGE = "stage";
    private static final String KEY_DIAG_MODEL = "model_name";
    private static final String KEY_DIAG_BYTES = "file_bytes";
    private static final String KEY_DIAG_BACKEND = "backend";
    private static final String KEY_DIAG_MULTIMODAL = "multimodal_towers";
    private static final String KEY_DIAG_DETAIL = "detail";
    private static final String KEY_DIAG_TIMESTAMP = "timestamp";

    private static final String STAGE_1_VALIDATE = "stage_1_validate_file";
    private static final String STAGE_2_BUILD_CONFIG = "stage_2_build_config";
    private static final String STAGE_3_CONSTRUCT_ENGINE = "stage_3_construct_engine";
    private static final String STAGE_4_INITIALIZE = "stage_4_initialize";
    private static final String STAGE_5_WARMUP_EMBED = "stage_5_warmup_embed";
    private static final String STAGE_6_READY = "stage_6_ready";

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
    private volatile boolean activeMultimodalTowers = false;
    private volatile String lastError = null;

    @Override
    protected void handleOnDestroy() {
        super.handleOnDestroy();
        try {
            executor.execute(() -> {
                try {
                    closeActiveEngineQuietly();
                    activeBackend = null;
                    activeModelName = null;
                    activeMultimodalTowers = false;
                } catch (Throwable t) {
                    Log.w(TAG, "Error closing engine in handleOnDestroy: " + formatThrowableError(t), t);
                }
            });
            executor.shutdown();
        } catch (Throwable t) {
            Log.w(TAG, "Error during handleOnDestroy: " + formatThrowableError(t), t);
        }
    }

    /**
     * Writes a synchronous breadcrumb to SharedPreferences using `.commit()` (NOT `.apply()`)
     * so the exact pre-crash native stage survives an immediate C++ SIGABRT / SIGSEGV.
     */
    private void writeBreadcrumbSync(
        String stage,
        String modelName,
        long fileBytes,
        String backend,
        boolean multimodalTowers,
        String detail
    ) {
        Context ctx = getContext();
        if (ctx == null) {
            return;
        }
        try {
            SharedPreferences prefs = ctx.getSharedPreferences(DIAG_PREFS_NAME, Context.MODE_PRIVATE);
            prefs.edit()
                .putString(KEY_DIAG_STAGE, stage != null ? stage : "")
                .putString(KEY_DIAG_MODEL, modelName != null ? modelName : "")
                .putLong(KEY_DIAG_BYTES, fileBytes)
                .putString(KEY_DIAG_BACKEND, backend != null ? backend : "")
                .putBoolean(KEY_DIAG_MULTIMODAL, multimodalTowers)
                .putString(KEY_DIAG_DETAIL, detail != null ? detail : "")
                .putLong(KEY_DIAG_TIMESTAMP, System.currentTimeMillis())
                .commit();
        } catch (Throwable t) {
            Log.w(TAG, "Failed to persist Slot 2 breadcrumb (" + stage + "): " + formatThrowableError(t));
        }
    }

    private static String describeExitReason(int reason) {
        switch (reason) {
            case 1:
                return "EXIT_SELF";
            case 2:
                return "SIGNALED";
            case 3:
                return "LOW_MEMORY";
            case 4:
                return "APP_CRASH";
            case 5:
                return "NATIVE_CRASH";
            case 6:
                return "ANR";
            case 7:
                return "INITIALIZATION_FAILURE";
            case 8:
                return "PERMISSION_CHANGE";
            case 9:
                return "EXCESSIVE_RESOURCE_USAGE";
            case 10:
                return "USER_REQUESTED";
            case 11:
                return "USER_STOPPED";
            case 12:
                return "DEPENDENCY_DIED";
            case 13:
                return "OTHER";
            default:
                return "REASON_" + reason;
        }
    }

    private static String readTraceSnippet(InputStream stream, int maxChars) {
        if (stream == null || maxChars <= 0) {
            return "";
        }
        StringBuilder sb = new StringBuilder();
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8))) {
            char[] buf = new char[256];
            int remaining = maxChars;
            while (remaining > 0) {
                int read = reader.read(buf, 0, Math.min(buf.length, remaining));
                if (read < 0) {
                    break;
                }
                sb.append(buf, 0, read);
                remaining -= read;
            }
        } catch (Throwable ignored) {
            // Return whatever prefix was read safely
        }
        return sb.toString().trim();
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

    /**
     * Validates that the first 8 bytes of the file match the exact `.litertlm` container magic
     * (`LITERTLM`). Returns `null` when valid, or a clear user-facing error message if corrupt/HTML.
     */
    private static String validateLiteRtLmHeader(File modelFile) {
        byte[] header = new byte[8];
        int readCount = 0;
        try (FileInputStream fis = new FileInputStream(modelFile)) {
            while (readCount < header.length) {
                int n = fis.read(header, readCount, header.length - readCount);
                if (n < 0) {
                    break;
                }
                readCount += n;
            }
        } catch (Throwable t) {
            return "Failed to read .litertlm header: " + formatThrowableError(t);
        }

        if (readCount < header.length) {
            return "Imported .litertlm file is truncated or empty (could only read " + readCount + " header bytes).";
        }

        String magic = new String(header, StandardCharsets.US_ASCII);
        if (!LITERTLM_MAGIC_HEADER.equals(magic)) {
            String printable = magic.replaceAll("[^\\x20-\\x7E]", ".");
            return "Imported file is corrupted or HTML, not a valid .litertlm bundle (expected header 'LITERTLM', found '"
                + printable
                + "'). Re-download or re-import the file.";
        }
        return null;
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
            cacheDir.mkdirs();
        }
        return cacheDir.getAbsolutePath();
    }

    private File resolveModelFile(String rawPath) {
        if (rawPath == null || rawPath.trim().isEmpty()) {
            return null;
        }
        String trimmed = rawPath.trim();
        if (trimmed.startsWith("file://")) {
            trimmed = trimmed.substring("file://".length());
        }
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
            final boolean multimodalTowers = Boolean.TRUE.equals(call.getBoolean("multimodalTowers", false));

            if (rawModelPath == null || rawModelPath.trim().isEmpty()) {
                String err = "modelPath is required.";
                lastError = err;
                call.resolve(errorResult(err));
                return;
            }

            executor.execute(() -> {
                long startedAt = System.currentTimeMillis();
                EmbeddingEngine nextEngine = null;
                String currentStage = STAGE_1_VALIDATE;
                String diagModelName = new File(rawModelPath.trim()).getName();
                long diagFileBytes = 0L;
                String diagBackend = preferredBackend.toUpperCase(Locale.US);

                try {
                    writeBreadcrumbSync(
                        STAGE_1_VALIDATE,
                        diagModelName,
                        0L,
                        diagBackend,
                        multimodalTowers,
                        "Validating local path, size, and LITERTLM header"
                    );

                    String trimmedPath = rawModelPath.trim();
                    if (trimmedPath.toLowerCase(Locale.US).startsWith("content://")) {
                        String err = "modelPath must be a real local file path, not a content:// URI. Import the .litertlm file via Settings -> Files first.";
                        lastError = err;
                        writeBreadcrumbSync(STAGE_1_VALIDATE, diagModelName, 0L, diagBackend, multimodalTowers, err);
                        call.resolve(errorResult(err));
                        return;
                    }

                    File modelFile = resolveModelFile(trimmedPath);
                    if (modelFile == null || !modelFile.exists() || !modelFile.isFile()) {
                        String err = "Embedding bundle not found on disk: "
                            + (modelFile != null ? modelFile.getAbsolutePath() : trimmedPath);
                        lastError = err;
                        writeBreadcrumbSync(STAGE_1_VALIDATE, diagModelName, 0L, diagBackend, multimodalTowers, err);
                        call.resolve(errorResult(err));
                        return;
                    }
                    diagModelName = modelFile.getName();

                    if (!modelFile.canRead()) {
                        String err = "Embedding bundle is not readable: " + modelFile.getAbsolutePath();
                        lastError = err;
                        writeBreadcrumbSync(STAGE_1_VALIDATE, diagModelName, 0L, diagBackend, multimodalTowers, err);
                        call.resolve(errorResult(err));
                        return;
                    }

                    diagFileBytes = modelFile.length();
                    if (diagFileBytes <= MIN_VALID_BUNDLE_BYTES) {
                        String err = "Embedding bundle is too small or incomplete ("
                            + (diagFileBytes / (1024L * 1024L))
                            + " MB; expected > 50 MB): "
                            + diagModelName;
                        lastError = err;
                        writeBreadcrumbSync(STAGE_1_VALIDATE, diagModelName, diagFileBytes, diagBackend, multimodalTowers, err);
                        call.resolve(errorResult(err));
                        return;
                    }

                    String headerErr = validateLiteRtLmHeader(modelFile);
                    if (headerErr != null) {
                        lastError = headerErr;
                        writeBreadcrumbSync(STAGE_1_VALIDATE, diagModelName, diagFileBytes, diagBackend, multimodalTowers, headerErr);
                        call.resolve(errorResult(headerErr));
                        return;
                    }

                    final String filename = modelFile.getName();
                    final boolean isQualcommBundle = isQualcommNpuBundle(filename);
                    final String cacheDirPath = resolveSafeCacheDir();

                    final Backend mainBackend;
                    final Backend visionBackend;
                    final Backend audioBackend;
                    final String selectedBackendLabel;

                    if (!isQualcommBundle) {
                        // Generic Android bundle (e.g. embeddinggemma-2-740m.litertlm):
                        // NEVER pass into Backend.NPU; default safely to text-only CPU unless multimodalTowers=true.
                        if ("npu".equals(preferredBackend)) {
                            lastError = GENERIC_NPU_REFUSAL_ERROR;
                            writeBreadcrumbSync(
                                STAGE_2_BUILD_CONFIG,
                                filename,
                                diagFileBytes,
                                "NPU_BLOCKED",
                                multimodalTowers,
                                GENERIC_NPU_REFUSAL_ERROR
                            );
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
                        visionBackend = multimodalTowers ? new Backend.CPU() : null;
                        audioBackend = multimodalTowers ? new Backend.CPU() : null;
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
                                    writeBreadcrumbSync(
                                        STAGE_2_BUILD_CONFIG,
                                        filename,
                                        diagFileBytes,
                                        "NPU",
                                        multimodalTowers,
                                        npuLibErr
                                    );
                                    call.resolve(errorResult(npuLibErr));
                                    return;
                                }
                                Log.w(TAG, "SM8750 NPU libs missing during auto-select, falling back to CPU: " + npuLibErr);
                                mainBackend = new Backend.CPU();
                                visionBackend = multimodalTowers ? new Backend.CPU() : null;
                                audioBackend = multimodalTowers ? new Backend.CPU() : null;
                                selectedBackendLabel = "CPU";
                            } else {
                                mainBackend = new Backend.NPU(nativeLibDir);
                                visionBackend = multimodalTowers ? new Backend.NPU(nativeLibDir) : null;
                                audioBackend = multimodalTowers ? new Backend.CPU() : null;
                                selectedBackendLabel = "NPU";
                            }
                        } else if ("gpu".equals(preferredBackend)) {
                            mainBackend = new Backend.GPU();
                            visionBackend = multimodalTowers ? new Backend.CPU() : null;
                            audioBackend = multimodalTowers ? new Backend.CPU() : null;
                            selectedBackendLabel = "GPU";
                        } else {
                            mainBackend = new Backend.CPU();
                            visionBackend = multimodalTowers ? new Backend.CPU() : null;
                            audioBackend = multimodalTowers ? new Backend.CPU() : null;
                            selectedBackendLabel = "CPU";
                        }
                    }

                    diagBackend = selectedBackendLabel;

                    // Properly close any previously loaded EmbeddingEngine before creating a new one.
                    closeActiveEngineQuietly();
                    activeBackend = null;
                    activeModelName = null;
                    activeMultimodalTowers = false;

                    currentStage = STAGE_2_BUILD_CONFIG;
                    writeBreadcrumbSync(
                        STAGE_2_BUILD_CONFIG,
                        filename,
                        diagFileBytes,
                        selectedBackendLabel,
                        multimodalTowers,
                        "Building EmbeddingEngineConfig (maxInputLength=" + MAX_INPUT_LENGTH + ", multimodal=" + multimodalTowers + ")"
                    );

                    Log.i(
                        TAG,
                        "Initializing LiteRT-LM EmbeddingEngine: model=" + filename
                            + " bytes=" + diagFileBytes
                            + " backend=" + selectedBackendLabel
                            + " vision=" + (visionBackend != null ? visionBackend.getName() : "disabled")
                            + " audio=" + (audioBackend != null ? audioBackend.getName() : "disabled")
                            + " maxInputLength=" + MAX_INPUT_LENGTH
                            + " cacheDir=" + cacheDirPath
                    );

                    // Exact litertlm-android:0.20.1 EmbeddingEngineConfig @JvmOverloads 7-arg signature:
                    // (modelPath, backend, visionBackend, audioBackend, cacheDir, modelFd, maxInputLength)
                    EmbeddingEngineConfig config = new EmbeddingEngineConfig(
                        modelFile.getAbsolutePath(),
                        mainBackend,
                        visionBackend,
                        audioBackend,
                        cacheDirPath,
                        (Integer) null,
                        Integer.valueOf(MAX_INPUT_LENGTH)
                    );

                    currentStage = STAGE_3_CONSTRUCT_ENGINE;
                    writeBreadcrumbSync(
                        STAGE_3_CONSTRUCT_ENGINE,
                        filename,
                        diagFileBytes,
                        selectedBackendLabel,
                        multimodalTowers,
                        "Constructing EmbeddingEngine instance"
                    );
                    nextEngine = new EmbeddingEngine(config);

                    currentStage = STAGE_4_INITIALIZE;
                    writeBreadcrumbSync(
                        STAGE_4_INITIALIZE,
                        filename,
                        diagFileBytes,
                        selectedBackendLabel,
                        multimodalTowers,
                        "Running native EmbeddingEngine.initialize()"
                    );
                    nextEngine.initialize();

                    currentStage = STAGE_5_WARMUP_EMBED;
                    writeBreadcrumbSync(
                        STAGE_5_WARMUP_EMBED,
                        filename,
                        diagFileBytes,
                        selectedBackendLabel,
                        multimodalTowers,
                        "Running 1-token warmup text embedding"
                    );
                    EmbeddingOptions warmupOpts = new EmbeddingOptions(Boolean.TRUE, Boolean.TRUE);
                    EmbeddingResponse warmupResp = nextEngine.computeEmbedding(
                        Collections.<InputData>singletonList(new InputData.Text(QUERY_TEXT_PREFIX + "hi")),
                        warmupOpts
                    );
                    float[] warmupVec = l2NormalizeOrNull(warmupResp != null ? warmupResp.getEmbedding() : null);
                    int resolvedDim = warmupVec != null ? warmupVec.length : DEFAULT_EMBED_DIM;

                    activeEngine = nextEngine;
                    activeBackend = selectedBackendLabel;
                    activeModelName = filename;
                    activeMultimodalTowers = multimodalTowers;
                    lastError = null;

                    long elapsedMs = System.currentTimeMillis() - startedAt;
                    currentStage = STAGE_6_READY;
                    writeBreadcrumbSync(
                        STAGE_6_READY,
                        filename,
                        diagFileBytes,
                        selectedBackendLabel,
                        multimodalTowers,
                        "Ready in " + elapsedMs + "ms (dim=" + resolvedDim + ")"
                    );

                    JSObject res = new JSObject();
                    res.put("ok", true);
                    res.put("backend", selectedBackendLabel);
                    res.put("dim", resolvedDim);
                    res.put("loadMs", elapsedMs);
                    res.put("modelName", filename);
                    res.put("multimodalTowers", multimodalTowers);
                    res.put("maxInputLength", MAX_INPUT_LENGTH);
                    res.put("cacheDir", cacheDirPath);
                    call.resolve(res);
                } catch (Throwable t) {
                    closeEngineQuietly(nextEngine);
                    String errMsg = formatThrowableError(t);
                    lastError = errMsg;
                    writeBreadcrumbSync(
                        currentStage,
                        diagModelName,
                        diagFileBytes,
                        diagBackend,
                        multimodalTowers,
                        errMsg
                    );
                    Log.e(TAG, "loadModel failed at " + currentStage + ": " + errMsg, t);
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

    @PluginMethod
    public void getLastCrashInfo(final PluginCall call) {
        try {
            Context ctx = getContext();
            JSObject res = new JSObject();
            res.put("ok", true);

            String stage = "";
            String modelName = "";
            long fileBytes = 0L;
            String backend = "";
            boolean multimodalTowers = false;
            String detail = "";
            long timestamp = 0L;

            if (ctx != null) {
                SharedPreferences prefs = ctx.getSharedPreferences(DIAG_PREFS_NAME, Context.MODE_PRIVATE);
                stage = prefs.getString(KEY_DIAG_STAGE, "");
                modelName = prefs.getString(KEY_DIAG_MODEL, "");
                fileBytes = prefs.getLong(KEY_DIAG_BYTES, 0L);
                backend = prefs.getString(KEY_DIAG_BACKEND, "");
                multimodalTowers = prefs.getBoolean(KEY_DIAG_MULTIMODAL, false);
                detail = prefs.getString(KEY_DIAG_DETAIL, "");
                timestamp = prefs.getLong(KEY_DIAG_TIMESTAMP, 0L);
            }

            boolean crashedBeforeReady = stage != null
                && !stage.isEmpty()
                && !STAGE_6_READY.equals(stage);

            res.put("stage", stage);
            res.put("modelName", modelName);
            res.put("fileBytes", fileBytes);
            res.put("backend", backend);
            res.put("multimodalTowers", multimodalTowers);
            res.put("detail", detail);
            res.put("timestamp", timestamp);
            res.put("crashedBeforeReady", crashedBeforeReady);

            if (ctx != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                try {
                    ActivityManager am = (ActivityManager) ctx.getSystemService(Context.ACTIVITY_SERVICE);
                    if (am != null) {
                        List<ApplicationExitInfo> reasons =
                            am.getHistoricalProcessExitReasons(ctx.getPackageName(), 0, 3);
                        if (reasons != null && !reasons.isEmpty()) {
                            ApplicationExitInfo chosen = null;
                            for (ApplicationExitInfo info : reasons) {
                                int r = info.getReason();
                                if (
                                    r == ApplicationExitInfo.REASON_CRASH_NATIVE
                                        || r == ApplicationExitInfo.REASON_CRASH
                                        || r == ApplicationExitInfo.REASON_ANR
                                        || r == ApplicationExitInfo.REASON_LOW_MEMORY
                                        || r == ApplicationExitInfo.REASON_SIGNALED
                                ) {
                                    chosen = info;
                                    break;
                                }
                            }
                            if (chosen == null) {
                                chosen = reasons.get(0);
                            }

                            JSObject exitObj = new JSObject();
                            exitObj.put("reason", chosen.getReason());
                            exitObj.put("reasonName", describeExitReason(chosen.getReason()));
                            exitObj.put("status", chosen.getStatus());
                            exitObj.put("description", chosen.getDescription() != null ? chosen.getDescription() : "");
                            exitObj.put("timestamp", chosen.getTimestamp());
                            String trace = readTraceSnippet(chosen.getTraceInputStream(), MAX_EXIT_TRACE_CHARS);
                            exitObj.put("trace", trace);
                            res.put("exitInfo", exitObj);
                        }
                    }
                } catch (Throwable exitErr) {
                    res.put("exitInfoError", formatThrowableError(exitErr));
                }
            }

            call.resolve(res);
        } catch (Throwable t) {
            String errMsg = formatThrowableError(t);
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
                    activeMultimodalTowers = false;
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
                    if (!activeMultimodalTowers) {
                        String err = "Vision tower is disabled in safe Text-Only mode. Enable 'Vision & Audio Towers' in Settings -> Engines and reload Slot 2.";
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
                    if (!activeMultimodalTowers) {
                        String err = "Audio tower is disabled in safe Text-Only mode. Enable 'Vision & Audio Towers' in Settings -> Engines and reload Slot 2.";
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
            res.put("multimodalTowers", isLoaded && activeMultimodalTowers);
            res.put("lastError", lastError);
            call.resolve(res);
        } catch (Throwable t) {
            String errMsg = formatThrowableError(t);
            lastError = errMsg;
            call.resolve(errorResult(errMsg));
        }
    }
}
