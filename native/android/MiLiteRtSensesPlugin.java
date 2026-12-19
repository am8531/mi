package com.am8531.mi;

import android.app.ActivityManager;
import android.app.ApplicationExitInfo;
import android.content.Context;
import android.content.SharedPreferences;
import android.os.Build;
import android.os.Process;
import android.system.Os;
import android.util.Base64;
import android.util.Log;

import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;

import com.google.ai.edge.litertlm.ActivationDataType;
import com.google.ai.edge.litertlm.Backend;
import com.google.ai.edge.litertlm.EmbeddingEngine;
import com.google.ai.edge.litertlm.EmbeddingEngineConfig;
import com.google.ai.edge.litertlm.EmbeddingOptions;
import com.google.ai.edge.litertlm.EmbeddingResponse;
import com.google.ai.edge.litertlm.InputData;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.TimeUnit;
import java.util.regex.Pattern;

/**
 * MiLiteRtSensesPlugin — Native Slot 2 Multimodal Embeddings via LiteRT-LM EmbeddingEngine
 * ----------------------------------------------------------------------------------------
 * Direct `com.google.ai.edge.litertlm.EmbeddingEngine` integration (zero reflection,
 * direct typed SDK calls only).
 *
 * Key Android stability & crash-diagnostic guarantees:
 *  - Isolated per-model cache directory under `getCacheDir()/litert_senses_cache/<safeModelKey>`
 *    (never shares Slot 1's root cacheDir; auto-clears stale files inside cacheDir if the
 *    previous load died at `stage_4_initialize`).
 *  - Exact 9-arg `EmbeddingEngineConfig` (`litertlm-android:0.20.1`) leaving `maxInputLength`
 *    and `activationDataType` null, with explicit CPU vision/audio backends for 440M/740M bundles.
 *  - Runs `loadModel` on a dedicated 4 MB stack thread (`MiSensesInit`), fully wrapped in
 *    `try { ... } catch (Throwable t)`.
 *  - Synchronous `SharedPreferences.edit()...commit()` stage breadcrumbs (`stage_1_validate_file`
 *    through `stage_6_ready`) recording resolved config fields at `stage_2_build_config`.
 *  - Extracts readable ASCII crash frames from Android 11+ `ApplicationExitInfo` protobuf traces
 *    and appends filtered per-PID native `logcat` lines on `loadModel` exceptions.
 */
@CapacitorPlugin(name = "MiLiteRtSenses")
public class MiLiteRtSensesPlugin extends Plugin {
    private static final String TAG = "MiLiteRtSenses";
    private static final int DEFAULT_EMBED_DIM = 768;
    private static final long MIN_VALID_BUNDLE_BYTES = 50_000_000L;
    private static final String LITERTLM_MAGIC_HEADER = "LITERTLM";
    private static final long INIT_THREAD_STACK_BYTES = 4L * 1024L * 1024L;
    private static final int MAX_TRACE_SCAN_BYTES = 256 * 1024;
    private static final int MAX_TRACE_FRAMES = 40;
    private static final int MAX_LOGCAT_LINES = 12;

    private static final String DIAG_PREFS_NAME = "mi_slot2_crash_diag_v1";
    private static final String KEY_DIAG_STAGE = "stage";
    private static final String KEY_DIAG_MODEL = "model_name";
    private static final String KEY_DIAG_BYTES = "file_bytes";
    private static final String KEY_DIAG_BACKEND = "backend";
    private static final String KEY_DIAG_MULTIMODAL = "multimodal_towers";
    private static final String KEY_DIAG_DETAIL = "detail";
    private static final String KEY_DIAG_TIMESTAMP = "timestamp";
    private static final String KEY_DIAG_CACHE_DIR = "cache_dir";
    private static final String KEY_DIAG_CACHE_WRITABLE = "cache_dir_writable";
    private static final String KEY_DIAG_VISION_BACKEND = "vision_backend";
    private static final String KEY_DIAG_AUDIO_BACKEND = "audio_backend";
    private static final String KEY_DIAG_MAX_INPUT_LEN = "max_input_length";
    private static final String KEY_DIAG_LIB_LITERT_BYTES = "lib_litert_bytes";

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

    private static final String[] CRASH_FRAME_TOKENS = new String[] {
        "SIGSEGV",
        "SIGABRT",
        "SEGV_",
        "Abort",
        ".so",
        "liblitert",
        "libLiteRt",
        "libc++",
        "xnnpack",
        "tflite",
        "Embedding",
        "CompiledModel",
        "_Z",
        "Java_com_google",
    };

    private static final Pattern LOGCAT_FILTER_PATTERN = Pattern.compile(
        "ERROR|WARNING|litert|tflite|weight|cache|xnnpack|embedding|Failed",
        Pattern.CASE_INSENSITIVE
    );

    private final Object engineLock = new Object();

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
    private volatile boolean activeVisionReady = false;
    private volatile boolean activeAudioReady = false;
    private volatile String lastError = null;

    @Override
    protected void handleOnDestroy() {
        super.handleOnDestroy();
        try {
            executor.execute(() -> {
                try {
                    synchronized (engineLock) {
                        closeActiveEngineQuietly();
                        activeBackend = null;
                        activeModelName = null;
                        activeVisionReady = false;
                        activeAudioReady = false;
                    }
                } catch (Throwable t) {
                    Log.w(TAG, "Error closing engine in handleOnDestroy: " + formatThrowableError(t), t);
                }
            });
            executor.shutdown();
        } catch (Throwable t) {
            Log.w(TAG, "Error during handleOnDestroy: " + formatThrowableError(t), t);
        }
    }

    private String readPreviousBreadcrumbStage() {
        Context ctx = getContext();
        if (ctx == null) {
            return "";
        }
        try {
            SharedPreferences prefs = ctx.getSharedPreferences(DIAG_PREFS_NAME, Context.MODE_PRIVATE);
            String stage = prefs.getString(KEY_DIAG_STAGE, "");
            return stage != null ? stage : "";
        } catch (Throwable ignored) {
            return "";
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

    private long resolveLibLiteRtBytes() {
        try {
            Context ctx = getContext();
            if (ctx == null || ctx.getApplicationInfo() == null) {
                return -1L;
            }
            String nativeLibDir = ctx.getApplicationInfo().nativeLibraryDir;
            if (nativeLibDir == null || nativeLibDir.trim().isEmpty()) {
                return -1L;
            }
            File libFile = new File(nativeLibDir, "libLiteRt.so");
            return (libFile.exists() && libFile.isFile()) ? libFile.length() : 0L;
        } catch (Throwable ignored) {
            return -1L;
        }
    }

    private void writeStage2ConfigBreadcrumbSync(
        String modelPath,
        String modelName,
        long fileSizeBytes,
        String cacheDirPath,
        boolean cacheDirWritable,
        String backendLabel,
        String visionLabel,
        String audioLabel,
        String maxInputLengthLabel,
        long libLiteRtBytes,
        boolean multimodalTowers
    ) {
        String configDetail = "modelPath=" + modelPath
            + " | fileSizeBytes=" + fileSizeBytes
            + " | libLiteRtBytes=" + libLiteRtBytes
            + " | cacheDir=" + cacheDirPath
            + " | cacheDirWritable=" + cacheDirWritable
            + " | backend=" + backendLabel
            + " | visionBackend=" + visionLabel
            + " | audioBackend=" + audioLabel
            + " | maxInputLength=" + maxInputLengthLabel;

        Context ctx = getContext();
        if (ctx == null) {
            return;
        }
        try {
            SharedPreferences prefs = ctx.getSharedPreferences(DIAG_PREFS_NAME, Context.MODE_PRIVATE);
            prefs.edit()
                .putString(KEY_DIAG_STAGE, STAGE_2_BUILD_CONFIG)
                .putString(KEY_DIAG_MODEL, modelName != null ? modelName : "")
                .putLong(KEY_DIAG_BYTES, fileSizeBytes)
                .putString(KEY_DIAG_BACKEND, backendLabel != null ? backendLabel : "")
                .putBoolean(KEY_DIAG_MULTIMODAL, multimodalTowers)
                .putString(KEY_DIAG_DETAIL, configDetail)
                .putString(KEY_DIAG_CACHE_DIR, cacheDirPath != null ? cacheDirPath : "")
                .putBoolean(KEY_DIAG_CACHE_WRITABLE, cacheDirWritable)
                .putString(KEY_DIAG_VISION_BACKEND, visionLabel != null ? visionLabel : "null")
                .putString(KEY_DIAG_AUDIO_BACKEND, audioLabel != null ? audioLabel : "null")
                .putString(KEY_DIAG_MAX_INPUT_LEN, maxInputLengthLabel != null ? maxInputLengthLabel : "null")
                .putLong(KEY_DIAG_LIB_LITERT_BYTES, libLiteRtBytes)
                .putLong(KEY_DIAG_TIMESTAMP, System.currentTimeMillis())
                .commit();
        } catch (Throwable t) {
            Log.w(TAG, "Failed to persist stage_2_build_config breadcrumb: " + formatThrowableError(t));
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

    private static boolean matchesCrashFrameToken(String candidate) {
        if (candidate == null || candidate.length() < 6) {
            return false;
        }
        String lower = candidate.toLowerCase(Locale.US);
        for (String token : CRASH_FRAME_TOKENS) {
            if (candidate.contains(token) || lower.contains(token.toLowerCase(Locale.US))) {
                return true;
            }
        }
        return false;
    }

    /**
     * Reads up to 256 KB from `ApplicationExitInfo.getTraceInputStream()`, scans printable
     * ASCII runs (length >= 6, bytes 0x20..0x7E), and returns unique crash/library/symbol lines
     * instead of raw binary protobuf register bytes.
     */
    private static String extractReadableCrashFrames(InputStream stream) {
        if (stream == null) {
            return "";
        }
        byte[] rawBytes;
        try (InputStream in = stream; ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            byte[] buf = new byte[4096];
            int total = 0;
            while (total < MAX_TRACE_SCAN_BYTES) {
                int toRead = Math.min(buf.length, MAX_TRACE_SCAN_BYTES - total);
                int read = in.read(buf, 0, toRead);
                if (read < 0) {
                    break;
                }
                out.write(buf, 0, read);
                total += read;
            }
            rawBytes = out.toByteArray();
        } catch (Throwable ignored) {
            return "";
        }

        Set<String> matchedFrames = new LinkedHashSet<>();
        StringBuilder run = new StringBuilder();
        for (int i = 0; i < rawBytes.length; i++) {
            int b = rawBytes[i] & 0xFF;
            if (b >= 0x20 && b <= 0x7E) {
                run.append((char) b);
            } else {
                if (run.length() >= 6) {
                    String s = run.toString().trim();
                    if (s.length() >= 6 && matchesCrashFrameToken(s)) {
                        matchedFrames.add(s);
                        if (matchedFrames.size() >= MAX_TRACE_FRAMES) {
                            break;
                        }
                    }
                }
                run.setLength(0);
            }
        }
        if (run.length() >= 6 && matchedFrames.size() < MAX_TRACE_FRAMES) {
            String s = run.toString().trim();
            if (s.length() >= 6 && matchesCrashFrameToken(s)) {
                matchedFrames.add(s);
            }
        }

        if (matchedFrames.isEmpty()) {
            return "";
        }
        StringBuilder joined = new StringBuilder();
        for (String line : matchedFrames) {
            if (joined.length() > 0) {
                joined.append('\n');
            }
            joined.append(line);
        }
        return joined.toString();
    }

    /**
     * Captures the app's own recent native logcat lines (`logcat -d -t 150 --pid=<myPid>`)
     * filtered for LiteRT / TFLite / XNNPACK / weight / cache / error diagnostics, returning
     * up to the last 12 matching lines so C++ causes behind JNI errors are visible in UI.
     */
    private static String captureRecentNativeLogcat() {
        java.lang.Process proc = null;
        try {
            int myPid = Process.myPid();
            proc = new ProcessBuilder(
                "logcat",
                "-d",
                "-t",
                "150",
                "--pid=" + myPid
            ).redirectErrorStream(true).start();

            List<String> matched = new ArrayList<>();
            try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(proc.getInputStream(), StandardCharsets.UTF_8)
            )) {
                String line;
                while ((line = reader.readLine()) != null) {
                    String trimmed = line.trim();
                    if (!trimmed.isEmpty() && LOGCAT_FILTER_PATTERN.matcher(trimmed).find()) {
                        matched.add(trimmed);
                    }
                }
            }
            proc.waitFor(1500L, TimeUnit.MILLISECONDS);
            if (matched.isEmpty()) {
                return "";
            }
            int start = Math.max(0, matched.size() - MAX_LOGCAT_LINES);
            StringBuilder sb = new StringBuilder();
            for (int i = start; i < matched.size(); i++) {
                if (sb.length() > 0) {
                    sb.append('\n');
                }
                sb.append(matched.get(i));
            }
            return sb.toString();
        } catch (Throwable ignored) {
            return "";
        } finally {
            if (proc != null) {
                try {
                    proc.destroyForcibly();
                } catch (Throwable ignored) {
                    // ignore cleanup failure
                }
            }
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

    private static boolean isMultimodal440mOr740mBundle(String filename) {
        if (filename == null) return false;
        String lower = filename.trim().toLowerCase(Locale.US);
        return lower.contains("440m") || lower.contains("740m") || lower.contains("text-vision");
    }

    private static boolean is740mBundle(String filename) {
        if (filename == null) return false;
        return filename.trim().toLowerCase(Locale.US).contains("740m");
    }

    private static String buildSafeModelCacheKey(String filename) {
        if (filename == null || filename.trim().isEmpty()) {
            return "default_senses_model";
        }
        String cleaned = filename.trim().replaceAll("[^a-zA-Z0-9._-]", "_");
        if (cleaned.isEmpty() || ".".equals(cleaned) || "..".equals(cleaned)) {
            return "default_senses_model";
        }
        return cleaned;
    }

    private static void deleteRecursive(File target) {
        if (target == null || !target.exists()) {
            return;
        }
        if (target.isDirectory()) {
            File[] children = target.listFiles();
            if (children != null) {
                for (File child : children) {
                    deleteRecursive(child);
                }
            }
        }
        target.delete();
    }

    /**
     * Deletes all files inside `dir` while keeping `dir` itself intact and writable.
     */
    private static void clearDirectoryContents(File dir) {
        if (dir == null || !dir.exists() || !dir.isDirectory()) {
            return;
        }
        File[] children = dir.listFiles();
        if (children == null) {
            return;
        }
        for (File child : children) {
            deleteRecursive(child);
        }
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

    /**
     * Resolves an isolated per-model cache directory under `getCacheDir()/litert_senses_cache/<safeModelKey>`
     * so Slot 2 never collides with Slot 1's root cache directory.
     */
    private File resolveIsolatedCacheDir(String filename) {
        String safeModelKey = buildSafeModelCacheKey(filename);
        Context ctx = getContext();
        File baseCache = ctx != null ? ctx.getCacheDir() : null;
        if (baseCache == null && ctx != null) {
            baseCache = ctx.getFilesDir();
        }
        if (baseCache == null) {
            baseCache = new File(System.getProperty("java.io.tmpdir", "/data/local/tmp"));
        }
        File cacheDir = new File(baseCache, "litert_senses_cache/" + safeModelKey);
        if (!cacheDir.exists()) {
            cacheDir.mkdirs();
        }
        return cacheDir;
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

            Runnable loadRunnable = () -> {
                long startedAt = System.currentTimeMillis();
                EmbeddingEngine nextEngine = null;
                String currentStage = STAGE_1_VALIDATE;
                String diagModelName = new File(rawModelPath.trim()).getName();
                long diagFileBytes = 0L;
                String diagBackend = preferredBackend.toUpperCase(Locale.US);
                boolean diagMultimodal = multimodalTowers;

                try {
                    final String previousStage = readPreviousBreadcrumbStage();

                    writeBreadcrumbSync(
                        STAGE_1_VALIDATE,
                        diagModelName,
                        0L,
                        diagBackend,
                        diagMultimodal,
                        "Validating local path, size, and LITERTLM header"
                    );

                    String trimmedPath = rawModelPath.trim();
                    if (trimmedPath.toLowerCase(Locale.US).startsWith("content://")) {
                        String err = "modelPath must be a real local file path, not a content:// URI. Import the .litertlm file via Settings -> Files first.";
                        lastError = err;
                        writeBreadcrumbSync(STAGE_1_VALIDATE, diagModelName, 0L, diagBackend, diagMultimodal, err);
                        call.resolve(errorResult(err));
                        return;
                    }

                    File modelFile = resolveModelFile(trimmedPath);
                    if (modelFile == null || !modelFile.exists() || !modelFile.isFile()) {
                        String err = "Embedding bundle not found on disk: "
                            + (modelFile != null ? modelFile.getAbsolutePath() : trimmedPath);
                        lastError = err;
                        writeBreadcrumbSync(STAGE_1_VALIDATE, diagModelName, 0L, diagBackend, diagMultimodal, err);
                        call.resolve(errorResult(err));
                        return;
                    }
                    diagModelName = modelFile.getName();

                    if (!modelFile.canRead()) {
                        String err = "Embedding bundle is not readable: " + modelFile.getAbsolutePath();
                        lastError = err;
                        writeBreadcrumbSync(STAGE_1_VALIDATE, diagModelName, 0L, diagBackend, diagMultimodal, err);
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
                        writeBreadcrumbSync(STAGE_1_VALIDATE, diagModelName, diagFileBytes, diagBackend, diagMultimodal, err);
                        call.resolve(errorResult(err));
                        return;
                    }

                    String headerErr = validateLiteRtLmHeader(modelFile);
                    if (headerErr != null) {
                        lastError = headerErr;
                        writeBreadcrumbSync(STAGE_1_VALIDATE, diagModelName, diagFileBytes, diagBackend, diagMultimodal, headerErr);
                        call.resolve(errorResult(headerErr));
                        return;
                    }

                    final String filename = modelFile.getName();
                    final boolean isQualcommBundle = isQualcommNpuBundle(filename);
                    final boolean is440mOr740m = isMultimodal440mOr740mBundle(filename);
                    final boolean is740m = is740mBundle(filename);

                    // Isolated per-model cache directory (never share Slot 1's root cacheDir)
                    File cacheDir = resolveIsolatedCacheDir(filename);
                    if (STAGE_4_INITIALIZE.equals(previousStage)) {
                        Log.w(TAG, "Previous Slot 2 load died at stage_4_initialize — clearing files inside " + cacheDir.getAbsolutePath());
                        clearDirectoryContents(cacheDir);
                    }
                    cacheDir.mkdirs();
                    final String cacheDirPath = cacheDir.getAbsolutePath();
                    final boolean cacheDirWritable = cacheDir.exists() && cacheDir.isDirectory() && cacheDir.canWrite();

                    final long libLiteRtBytes = resolveLibLiteRtBytes();
                    final Backend mainBackend;
                    final Backend visionBackend;
                    final Backend audioBackend;
                    final String selectedBackendLabel;

                    if (!isQualcommBundle) {
                        // Generic Android bundle (e.g. embeddinggemma-2-440m / embeddinggemma-2-740m):
                        // NEVER pass into Backend.NPU.
                        if ("npu".equals(preferredBackend)) {
                            lastError = GENERIC_NPU_REFUSAL_ERROR;
                            writeBreadcrumbSync(
                                STAGE_2_BUILD_CONFIG,
                                filename,
                                diagFileBytes,
                                "NPU_BLOCKED",
                                diagMultimodal,
                                GENERIC_NPU_REFUSAL_ERROR + " | libLiteRtBytes=" + libLiteRtBytes
                            );
                            call.resolve(errorResult(GENERIC_NPU_REFUSAL_ERROR));
                            return;
                        }
                        if ("gpu".equals(preferredBackend) || ("auto".equals(preferredBackend) && is440mOr740m)) {
                            mainBackend = new Backend.GPU();
                            visionBackend = new Backend.GPU();
                            audioBackend = is740m ? new Backend.CPU() : null;
                            selectedBackendLabel = "GPU";
                        } else {
                            mainBackend = new Backend.CPU();
                            visionBackend = new Backend.CPU();
                            audioBackend = is740m ? new Backend.CPU() : null;
                            selectedBackendLabel = "CPU";
                        }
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
                                        diagMultimodal,
                                        npuLibErr + " | libLiteRtBytes=" + libLiteRtBytes
                                    );
                                    call.resolve(errorResult(npuLibErr));
                                    return;
                                }
                                Log.w(TAG, "SM8750 NPU libs missing during auto-select, falling back to CPU: " + npuLibErr);
                                mainBackend = new Backend.CPU();
                                visionBackend = new Backend.CPU();
                                audioBackend = is740m ? new Backend.CPU() : null;
                                selectedBackendLabel = "CPU";
                            } else {
                                mainBackend = new Backend.NPU(nativeLibDir);
                                visionBackend = new Backend.NPU(nativeLibDir);
                                audioBackend = is740m ? new Backend.CPU() : null;
                                selectedBackendLabel = "NPU";
                            }
                        } else if ("gpu".equals(preferredBackend)) {
                            mainBackend = new Backend.GPU();
                            visionBackend = new Backend.GPU();
                            audioBackend = is740m ? new Backend.CPU() : null;
                            selectedBackendLabel = "GPU";
                        } else {
                            mainBackend = new Backend.CPU();
                            visionBackend = new Backend.CPU();
                            audioBackend = is740m ? new Backend.CPU() : null;
                            selectedBackendLabel = "CPU";
                        }
                    }

                    diagBackend = selectedBackendLabel;
                    diagMultimodal = visionBackend != null || audioBackend != null;
                    final String visionLabel = visionBackend != null ? visionBackend.getName() : "null";
                    final String audioLabel = audioBackend != null ? audioBackend.getName() : "null";

                    synchronized (engineLock) {
                        // Properly close any previously loaded EmbeddingEngine before creating a new one.
                        closeActiveEngineQuietly();
                        activeBackend = null;
                        activeModelName = null;
                        activeVisionReady = false;
                        activeAudioReady = false;

                        currentStage = STAGE_2_BUILD_CONFIG;
                        writeStage2ConfigBreadcrumbSync(
                            modelFile.getAbsolutePath(),
                            filename,
                            diagFileBytes,
                            cacheDirPath,
                            cacheDirWritable,
                            selectedBackendLabel,
                            visionLabel,
                            audioLabel,
                            "null",
                            libLiteRtBytes,
                            diagMultimodal
                        );

                        Log.i(
                            TAG,
                            "Initializing LiteRT-LM EmbeddingEngine (4MB stack): model=" + filename
                                + " bytes=" + diagFileBytes
                                + " libLiteRtBytes=" + libLiteRtBytes
                                + " backend=" + selectedBackendLabel
                                + " vision=" + visionLabel
                                + " audio=" + audioLabel
                                + " maxInputLength=null"
                                + " cacheDir=" + cacheDirPath
                                + " cacheWritable=" + cacheDirWritable
                        );

                        // Exact litertlm-android:0.20.1 9-arg primary EmbeddingEngineConfig constructor:
                        // (modelPath, backend, visionBackend, audioBackend, cacheDir, modelFd,
                        //  maxInputLength, visionTokensPerImage, activationDataType)
                        EmbeddingEngineConfig config = new EmbeddingEngineConfig(
                            modelFile.getAbsolutePath(),
                            mainBackend,
                            visionBackend,
                            audioBackend,
                            cacheDirPath,
                            (Integer) null,
                            (Integer) null,
                            (Integer) null,
                            (ActivationDataType) null
                        );

                        currentStage = STAGE_3_CONSTRUCT_ENGINE;
                        writeBreadcrumbSync(
                            STAGE_3_CONSTRUCT_ENGINE,
                            filename,
                            diagFileBytes,
                            selectedBackendLabel,
                            diagMultimodal,
                            "Constructing EmbeddingEngine instance (libLiteRtBytes=" + libLiteRtBytes + ", cacheDir=" + cacheDirPath + ")"
                        );
                        nextEngine = new EmbeddingEngine(config);

                        currentStage = STAGE_4_INITIALIZE;
                        writeBreadcrumbSync(
                            STAGE_4_INITIALIZE,
                            filename,
                            diagFileBytes,
                            selectedBackendLabel,
                            diagMultimodal,
                            "Running native EmbeddingEngine.initialize() (backend=" + selectedBackendLabel + ", vision=" + visionLabel + ", audio=" + audioLabel + ", libLiteRtBytes=" + libLiteRtBytes + ", cacheWritable=" + cacheDirWritable + ")"
                        );
                        nextEngine.initialize();

                        currentStage = STAGE_5_WARMUP_EMBED;
                        writeBreadcrumbSync(
                            STAGE_5_WARMUP_EMBED,
                            filename,
                            diagFileBytes,
                            selectedBackendLabel,
                            diagMultimodal,
                            "Running 1-token warmup text embedding (libLiteRtBytes=" + libLiteRtBytes + ")"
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
                        activeVisionReady = visionBackend != null;
                        activeAudioReady = audioBackend != null;
                        lastError = null;

                        long elapsedMs = System.currentTimeMillis() - startedAt;
                        currentStage = STAGE_6_READY;
                        writeBreadcrumbSync(
                            STAGE_6_READY,
                            filename,
                            diagFileBytes,
                            selectedBackendLabel,
                            diagMultimodal,
                            "Ready in " + elapsedMs + "ms (dim=" + resolvedDim + ", backend=" + selectedBackendLabel + ", vision=" + visionLabel + ", audio=" + audioLabel + ", libLiteRtBytes=" + libLiteRtBytes + ")"
                        );

                        JSObject res = new JSObject();
                        res.put("ok", true);
                        res.put("backend", selectedBackendLabel);
                        res.put("dim", resolvedDim);
                        res.put("loadMs", elapsedMs);
                        res.put("modelName", filename);
                        res.put("multimodalTowers", diagMultimodal);
                        res.put("cacheDir", cacheDirPath);
                        res.put("libLiteRtBytes", libLiteRtBytes);
                        call.resolve(res);
                    }
                } catch (Throwable t) {
                    closeEngineQuietly(nextEngine);
                    long libLiteRtBytesOnErr = resolveLibLiteRtBytes();
                    String baseErr = formatThrowableError(t) + " [libLiteRtBytes=" + libLiteRtBytesOnErr + "]";
                    String nativeLogTail = captureRecentNativeLogcat();
                    String fullErr = nativeLogTail.isEmpty()
                        ? baseErr
                        : baseErr + "\n--- Native Logcat ---\n" + nativeLogTail;
                    lastError = fullErr;
                    writeBreadcrumbSync(
                        currentStage,
                        diagModelName,
                        diagFileBytes,
                        diagBackend,
                        diagMultimodal,
                        fullErr
                    );
                    Log.e(TAG, "loadModel failed at " + currentStage + ": " + baseErr, t);
                    call.resolve(errorResult(fullErr));
                }
            };

            // Dedicated 4 MB stack thread for native FlatBuffers / XNNPACK / LiteRT graph initialization.
            Thread initThread = new Thread(null, loadRunnable, "MiSensesInit", INIT_THREAD_STACK_BYTES);
            initThread.setDaemon(true);
            initThread.start();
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
            String cacheDir = "";
            boolean cacheDirWritable = false;
            String visionBackend = "";
            String audioBackend = "";
            String maxInputLength = "";
            long libLiteRtBytes = resolveLibLiteRtBytes();
            long timestamp = 0L;

            if (ctx != null) {
                SharedPreferences prefs = ctx.getSharedPreferences(DIAG_PREFS_NAME, Context.MODE_PRIVATE);
                stage = prefs.getString(KEY_DIAG_STAGE, "");
                modelName = prefs.getString(KEY_DIAG_MODEL, "");
                fileBytes = prefs.getLong(KEY_DIAG_BYTES, 0L);
                backend = prefs.getString(KEY_DIAG_BACKEND, "");
                multimodalTowers = prefs.getBoolean(KEY_DIAG_MULTIMODAL, false);
                detail = prefs.getString(KEY_DIAG_DETAIL, "");
                cacheDir = prefs.getString(KEY_DIAG_CACHE_DIR, "");
                cacheDirWritable = prefs.getBoolean(KEY_DIAG_CACHE_WRITABLE, false);
                visionBackend = prefs.getString(KEY_DIAG_VISION_BACKEND, "");
                audioBackend = prefs.getString(KEY_DIAG_AUDIO_BACKEND, "");
                maxInputLength = prefs.getString(KEY_DIAG_MAX_INPUT_LEN, "");
                long savedLibBytes = prefs.getLong(KEY_DIAG_LIB_LITERT_BYTES, -1L);
                if (libLiteRtBytes < 0L && savedLibBytes >= 0L) {
                    libLiteRtBytes = savedLibBytes;
                }
                timestamp = prefs.getLong(KEY_DIAG_TIMESTAMP, 0L);
            }

            if (detail != null && !detail.isEmpty() && !detail.contains("libLiteRtBytes=")) {
                detail = detail + " | libLiteRtBytes=" + libLiteRtBytes;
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
            res.put("cacheDir", cacheDir);
            res.put("cacheDirWritable", cacheDirWritable);
            res.put("visionBackend", visionBackend);
            res.put("audioBackend", audioBackend);
            res.put("maxInputLength", maxInputLength);
            res.put("libLiteRtBytes", libLiteRtBytes);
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
                            String readableFrames = extractReadableCrashFrames(chosen.getTraceInputStream());
                            exitObj.put("trace", readableFrames);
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
                    synchronized (engineLock) {
                        closeActiveEngineQuietly();
                        activeBackend = null;
                        activeModelName = null;
                        activeVisionReady = false;
                        activeAudioReady = false;
                    }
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
                    synchronized (engineLock) {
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
                    }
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
                    synchronized (engineLock) {
                        EmbeddingEngine engine = activeEngine;
                        if (engine == null || !engine.isInitialized()) {
                            String err = "LiteRT-LM EmbeddingEngine is not loaded.";
                            lastError = err;
                            call.resolve(errorResult(err));
                            return;
                        }
                        if (!activeVisionReady) {
                            String err = "Vision tower is not initialized for this Slot 2 bundle.";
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
                    }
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
                    synchronized (engineLock) {
                        EmbeddingEngine engine = activeEngine;
                        if (engine == null || !engine.isInitialized()) {
                            String err = "LiteRT-LM EmbeddingEngine is not loaded.";
                            lastError = err;
                            call.resolve(errorResult(err));
                            return;
                        }
                        if (!activeAudioReady) {
                            String err = "Audio tower is not initialized for this Slot 2 bundle.";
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
                    }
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
            res.put("multimodalTowers", isLoaded && (activeVisionReady || activeAudioReady));
            res.put("lastError", lastError);
            call.resolve(res);
        } catch (Throwable t) {
            String errMsg = formatThrowableError(t);
            lastError = errMsg;
            call.resolve(errorResult(errMsg));
        }
    }
}
