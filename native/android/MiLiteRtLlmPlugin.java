package com.am8531.mi;

import android.system.Os;
import android.util.Log;

import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import com.google.ai.edge.litertlm.Backend;
import com.google.ai.edge.litertlm.Contents;
import com.google.ai.edge.litertlm.Conversation;
import com.google.ai.edge.litertlm.ConversationConfig;
import com.google.ai.edge.litertlm.Engine;
import com.google.ai.edge.litertlm.EngineConfig;
import com.google.ai.edge.litertlm.Message;
import com.google.ai.edge.litertlm.SamplerConfig;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.regex.Pattern;

/**
 * MiLiteRtLlmPlugin
 * -----------------
 * Pure-Java Capacitor plugin hosting Google AI Edge LiteRT-LM (`litertlm-android:0.20.1`)
 * with Qualcomm Hexagon NPU (Snapdragon 8 Elite / SM8750), GPU (Adreno), Auto, and CPU support:
 *   - Configures Hexagon DSP `ADSP_LIBRARY_PATH` and `LD_LIBRARY_PATH` via `android.system.Os.setenv`
 *     before constructing `Engine` for NPU execution.
 *   - Verifies required Qualcomm QNN/HTP `.so` libraries in `nativeLibraryDir` with clear diagnostics.
 *   - Uses explicit `SamplerConfig(40, 0.95f, 0.8f, 0)`, `ConversationConfig` with `Contents.of(systemPrompt)`,
 *     disables Gemma 4 thinking scratchpad via `extraContext`, and strips any stray `<|thought|>` / `<thought>` blocks.
 *   - Runs all Engine/Conversation lifecycle work on a dedicated single-thread `ExecutorService`.
 *   - Enforces strict AutoCloseable safety: NEVER calls `close()` on an `Engine` whose `initialize()` threw,
 *     and always closes active `Conversation` and `Engine` before switching backends or models.
 */
@CapacitorPlugin(name = "MiLiteRtLlm")
public class MiLiteRtLlmPlugin extends Plugin {
    private static final String TAG = "MiLiteRtLlm";

    private static final String[] REQUIRED_QUALCOMM_NPU_LIBS = new String[] {
        "libLiteRtDispatch_Qualcomm.so",
        "libQnnHtp.so",
        "libQnnSystem.so",
        "libQnnHtpV79Stub.so",
        "libQnnHtpV79Skel.so"
    };

    private static final Pattern PIPE_THOUGHT_PATTERN =
        Pattern.compile("<\\|thought\\|>[\\s\\S]*?(?:<\\|thought\\|>|$)", Pattern.CASE_INSENSITIVE);
    private static final Pattern XML_THOUGHT_PATTERN =
        Pattern.compile("<(?:thought|think)>[\\s\\S]*?(?:</(?:thought|think)>|$)", Pattern.CASE_INSENSITIVE);
    private static final Pattern SPECIAL_TOKEN_PATTERN =
        Pattern.compile("<\\|?(?:turn|start_of_turn|end_of_turn|eot_id|eos|bos)\\|?>", Pattern.CASE_INSENSITIVE);

    private final ExecutorService executor = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "MiLiteRtLlm-Worker");
        t.setDaemon(true);
        return t;
    });

    private Engine engine = null;
    private Conversation conversation = null;
    private String activeSystemPrompt = null;
    private volatile boolean loaded = false;
    private volatile String activeBackend = null;
    private volatile String activeModelName = null;
    private volatile String lastError = null;
    private volatile boolean lastNpuLibsFound = false;

    @Override
    protected void handleOnDestroy() {
        executor.execute(this::closeAllLocked);
        executor.shutdown();
        super.handleOnDestroy();
    }

    private void closeConversationLocked() {
        Conversation oldConv = this.conversation;
        this.conversation = null;
        this.activeSystemPrompt = null;
        if (oldConv != null) {
            try {
                oldConv.close();
            } catch (Throwable err) {
                Log.w(TAG, "Error closing LiteRT-LM Conversation", err);
            }
        }
    }

    private void closeAllLocked() {
        closeConversationLocked();
        Engine oldEngine = this.engine;
        this.engine = null;
        if (oldEngine != null) {
            try {
                oldEngine.close();
            } catch (Throwable err) {
                Log.w(TAG, "Error closing LiteRT-LM Engine", err);
            }
        }
        this.loaded = false;
        this.activeBackend = null;
        this.activeModelName = null;
    }

    private File resolveModelFile(String rawPath) {
        if (rawPath == null) return null;
        String trimmed = rawPath.trim();
        if (trimmed.isEmpty()) return null;

        if (trimmed.startsWith("file://")) {
            trimmed = trimmed.substring("file://".length());
        }
        File direct = new File(trimmed);
        if (direct.isAbsolute()) {
            return direct;
        }
        if (trimmed.contains("..") || trimmed.contains("\\")) {
            return null;
        }
        File modelsDir = new File(getContext().getFilesDir(), "models");
        return new File(modelsDir, new File(trimmed).getName());
    }

    private boolean isQualcommNpuModelName(String modelName) {
        if (modelName == null) return false;
        String lower = modelName.toLowerCase(Locale.US);
        return lower.contains("qualcomm") || lower.contains("sm8750") || lower.contains("npu");
    }

    private List<String> buildBackendCascade(String preferredBackend, String modelName) {
        String pref = preferredBackend == null
            ? "gpu"
            : preferredBackend.trim().toLowerCase(Locale.US);
        switch (pref) {
            case "npu":
                return Arrays.asList("NPU");
            case "cpu":
                return Arrays.asList("CPU");
            case "auto":
                if (isQualcommNpuModelName(modelName)) {
                    return Arrays.asList("NPU", "GPU", "CPU");
                }
                return Arrays.asList("GPU", "CPU");
            case "gpu":
            default:
                return Arrays.asList("GPU");
        }
    }

    /**
     * Configures Qualcomm Hexagon DSP environment variables BEFORE Engine initialization.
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
            Log.w(TAG, "Failed to configure Hexagon DSP env via Os.setenv: " + err.getMessage(), err);
        }
    }

    /**
     * Startup diagnostic helper verifying required Qualcomm Hexagon NPU `.so` libraries
     * are extracted into `nativeLibraryDir`. Returns `null` if all libraries are present,
     * or a clear diagnostic error message listing missing `.so` files.
     */
    private String verifyNpuLibraries(String nativeLibDir) {
        if (nativeLibDir == null || nativeLibDir.trim().isEmpty()) {
            this.lastNpuLibsFound = false;
            return "Android nativeLibraryDir is empty — ensure android:extractNativeLibs=\"true\" and jniLibs.useLegacyPackaging = true.";
        }
        File dir = new File(nativeLibDir);
        if (!dir.exists() || !dir.isDirectory()) {
            this.lastNpuLibsFound = false;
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
            this.lastNpuLibsFound = false;
            return "Missing Qualcomm Hexagon NPU native libraries in " + nativeLibDir + ": "
                + String.join(", ", missing)
                + " (check litert-npu-runtime-qualcomm:2.4.1, qnn-runtime:2.52.0, and useLegacyPackaging=true).";
        }
        this.lastNpuLibsFound = true;
        return null;
    }

    private Backend createBackend(String backendName, String nativeLibDir) {
        if ("NPU".equals(backendName)) {
            return new Backend.NPU(nativeLibDir);
        }
        if ("GPU".equals(backendName)) {
            return new Backend.GPU();
        }
        return new Backend.CPU();
    }

    private ConversationConfig buildConversationConfig(String systemPrompt) {
        Contents systemInstruction = (systemPrompt != null && !systemPrompt.trim().isEmpty())
            ? Contents.Companion.of(systemPrompt.trim())
            : null;
        SamplerConfig samplerConfig = new SamplerConfig(40, 0.95f, 0.8f, 0);
        Map<String, Object> extraContext = new HashMap<>();
        extraContext.put("enable_thinking", Boolean.FALSE);
        return new ConversationConfig(
            systemInstruction,
            Collections.emptyList(),
            Collections.emptyList(),
            samplerConfig,
            true,
            null,
            extraContext
        );
    }

    private Conversation createConversationLocked(Engine targetEngine, String systemPrompt) {
        ConversationConfig convConfig = buildConversationConfig(systemPrompt);
        Conversation conv = targetEngine.createConversation(convConfig);
        this.activeSystemPrompt = systemPrompt != null ? systemPrompt.trim() : null;
        return conv;
    }

    private String cleanModelOutput(String rawText) {
        if (rawText == null) return "";
        String cleaned = PIPE_THOUGHT_PATTERN.matcher(rawText).replaceAll(" ");
        cleaned = XML_THOUGHT_PATTERN.matcher(cleaned).replaceAll(" ");
        cleaned = SPECIAL_TOKEN_PATTERN.matcher(cleaned).replaceAll(" ");
        return cleaned.replaceAll("\\s+", " ").trim();
    }

    private String formatActiveBackendDisplay(String backendCode) {
        if ("NPU".equals(backendCode)) {
            return "NPU (Hexagon SM8750)";
        }
        if ("GPU".equals(backendCode)) {
            return "GPU (Adreno)";
        }
        if ("CPU".equals(backendCode)) {
            return "CPU";
        }
        return backendCode != null ? backendCode : "Unknown";
    }

    @PluginMethod
    public void loadModel(PluginCall call) {
        final String modelPath = call.getString("modelPath", "");
        final String preferredBackend = call.getString("preferredBackend", "gpu");

        executor.execute(() -> {
            long tStart = System.currentTimeMillis();
            File modelFile = resolveModelFile(modelPath);
            if (modelFile == null || !modelFile.exists() || !modelFile.isFile() || modelFile.length() == 0) {
                String msg = "LiteRT-LM model file not found: " + modelPath;
                lastError = msg;
                call.reject(msg);
                return;
            }

            // Safely close any previously loaded Conversation then Engine before reloading or switching backends
            closeAllLocked();

            String absPath = modelFile.getAbsolutePath();
            String modelName = modelFile.getName();
            String nativeLibDir = getContext().getApplicationInfo().nativeLibraryDir;
            String cacheDir = getContext().getCacheDir().getAbsolutePath();
            List<String> cascade = buildBackendCascade(preferredBackend, modelName);
            List<String> failures = new ArrayList<>();

            // Check NPU library presence up front so getStatus() and diagnostics are always accurate
            String npuLibDiagnostic = verifyNpuLibraries(nativeLibDir);

            for (String backendName : cascade) {
                Engine candidate = null;
                boolean initialized = false;
                try {
                    if ("NPU".equals(backendName)) {
                        if (npuLibDiagnostic != null) {
                            Log.e(TAG, "NPU preflight failed: " + npuLibDiagnostic);
                            failures.add("NPU: " + npuLibDiagnostic);
                            continue;
                        }
                        configureHexagonDspEnv(nativeLibDir);
                    }

                    Backend backend = createBackend(backendName, nativeLibDir);
                    Log.i(TAG, "Initializing LiteRT-LM Engine (" + backendName + "): " + modelName);
                    EngineConfig config = new EngineConfig(
                        absPath,
                        backend,
                        null,
                        null,
                        null,
                        null,
                        cacheDir
                    );
                    candidate = new Engine(config);
                    candidate.initialize();
                    initialized = true;

                    Conversation conv = createConversationLocked(candidate, null);

                    // Only commit references AFTER both initialize() and createConversation() succeed
                    this.engine = candidate;
                    this.conversation = conv;
                    this.loaded = true;
                    this.activeBackend = backendName;
                    this.activeModelName = modelName;
                    this.lastError = null;

                    long loadMs = Math.max(1L, System.currentTimeMillis() - tStart);
                    Log.i(TAG, "LiteRT-LM ready on " + formatActiveBackendDisplay(backendName)
                        + " (" + modelName + ", loadMs=" + loadMs + ")");

                    JSObject res = new JSObject();
                    res.put("ok", true);
                    res.put("backend", backendName);
                    res.put("activeBackend", formatActiveBackendDisplay(backendName));
                    res.put("npuLibsFound", lastNpuLibsFound);
                    res.put("loadMs", loadMs);
                    res.put("modelName", modelName);
                    call.resolve(res);
                    return;
                } catch (Throwable err) {
                    // Strict AutoCloseable safety: NEVER call close() on an uninitialized Engine!
                    if (initialized && candidate != null) {
                        try {
                            candidate.close();
                        } catch (Throwable ignored) {
                            // ignore close error on post-init conversation failure
                        }
                    }
                    String errMsg = err.getMessage() != null ? err.getMessage() : err.getClass().getSimpleName();
                    Log.e(TAG, "LiteRT-LM backend " + backendName + " failed: " + errMsg, err);
                    failures.add(backendName + ": " + errMsg);
                }
            }

            String summary = "LiteRT-LM initialization failed (" + String.join(" | ", failures) + ")";
            lastError = summary;
            call.reject(summary);
        });
    }

    @PluginMethod
    public void generate(PluginCall call) {
        final String prompt = call.getString("prompt");
        final String systemPrompt = call.getString("systemPrompt", null);
        final boolean resetConversation = Boolean.TRUE.equals(call.getBoolean("resetConversation", false));

        if (prompt == null || prompt.trim().isEmpty()) {
            call.reject("prompt is required");
            return;
        }

        executor.execute(() -> {
            if (engine == null || !loaded) {
                call.reject("LiteRT-LM engine is not loaded");
                return;
            }

            long t0 = System.currentTimeMillis();
            try {
                String normalizedSystem = systemPrompt != null ? systemPrompt.trim() : null;
                boolean systemChanged = normalizedSystem != null
                    ? !normalizedSystem.equals(activeSystemPrompt)
                    : activeSystemPrompt != null;

                if (resetConversation || conversation == null || systemChanged) {
                    closeConversationLocked();
                    conversation = createConversationLocked(engine, normalizedSystem);
                }

                Message reply = conversation.sendMessage(prompt.trim());
                String raw = reply != null ? reply.toString() : "";
                String text = cleanModelOutput(raw);
                long latencyMs = Math.max(1L, System.currentTimeMillis() - t0);

                if (text.isEmpty()) {
                    // Close and recreate the conversation cleanly so subsequent turns never get stuck
                    Log.w(TAG, "LiteRT-LM returned empty reply; resetting conversation cleanly.");
                    closeConversationLocked();
                    conversation = createConversationLocked(engine, normalizedSystem);
                }

                JSObject res = new JSObject();
                res.put("text", text);
                res.put("rawText", raw);
                res.put("latencyMs", latencyMs);
                res.put("backend", activeBackend != null ? activeBackend : "CPU");
                res.put("activeBackend", formatActiveBackendDisplay(activeBackend));
                res.put("npuLibsFound", lastNpuLibsFound);
                call.resolve(res);
            } catch (Throwable err) {
                // Close and recreate the conversation cleanly so subsequent turns never get stuck
                closeConversationLocked();
                if (engine != null && loaded) {
                    try {
                        conversation = createConversationLocked(engine, null);
                    } catch (Throwable recreateErr) {
                        Log.w(TAG, "Failed recreating LiteRT-LM conversation after error", recreateErr);
                    }
                }
                String msg = "LiteRT-LM generate error: "
                    + (err.getMessage() != null ? err.getMessage() : err.toString());
                lastError = msg;
                call.reject(msg);
            }
        });
    }

    @PluginMethod
    public void testLlm(PluginCall call) {
        final String systemPrompt = call.getString(
            "systemPrompt",
            "You are Mi, a gentle companion in a quiet paper meadow. Reply in 1 short, natural lowercase sentence."
        );
        final String prompt = call.getString("prompt", "Hi Mi! Do you like night or day?");

        executor.execute(() -> {
            String nativeLibDir = getContext().getApplicationInfo().nativeLibraryDir;
            String npuDiag = verifyNpuLibraries(nativeLibDir);
            boolean libsFound = (npuDiag == null);

            if (engine == null || !loaded) {
                JSObject res = new JSObject();
                res.put("ok", false);
                res.put("rawText", "");
                res.put("activeBackend", activeBackend != null ? formatActiveBackendDisplay(activeBackend) : "Not Loaded");
                res.put("latencyMs", 0);
                res.put("npuLibsFound", libsFound);
                res.put("error", lastError != null ? lastError : (npuDiag != null ? npuDiag : "LiteRT-LM engine is not loaded."));
                call.resolve(res);
                return;
            }

            long t0 = System.currentTimeMillis();
            try {
                closeConversationLocked();
                conversation = createConversationLocked(engine, systemPrompt);
                Message reply = conversation.sendMessage(prompt);
                String raw = reply != null ? reply.toString() : "";
                String cleaned = cleanModelOutput(raw);
                long latencyMs = Math.max(1L, System.currentTimeMillis() - t0);

                if (cleaned.isEmpty()) {
                    closeConversationLocked();
                    conversation = createConversationLocked(engine, systemPrompt);
                }

                JSObject res = new JSObject();
                res.put("ok", !cleaned.isEmpty());
                res.put("rawText", cleaned.isEmpty() ? raw : cleaned);
                res.put("activeBackend", formatActiveBackendDisplay(activeBackend));
                res.put("latencyMs", latencyMs);
                res.put("npuLibsFound", libsFound);
                res.put("error", cleaned.isEmpty() ? "LiteRT-LM returned an empty reply on test turn." : null);
                call.resolve(res);
            } catch (Throwable err) {
                long latencyMs = Math.max(1L, System.currentTimeMillis() - t0);
                closeConversationLocked();
                if (engine != null && loaded) {
                    try {
                        conversation = createConversationLocked(engine, null);
                    } catch (Throwable ignored) {
                        // ignore
                    }
                }
                String msg = err.getMessage() != null ? err.getMessage() : err.toString();
                lastError = msg;

                JSObject res = new JSObject();
                res.put("ok", false);
                res.put("rawText", "");
                res.put("activeBackend", formatActiveBackendDisplay(activeBackend));
                res.put("latencyMs", latencyMs);
                res.put("npuLibsFound", libsFound);
                res.put("error", msg);
                call.resolve(res);
            }
        });
    }

    @PluginMethod
    public void resetConversation(PluginCall call) {
        executor.execute(() -> {
            try {
                closeConversationLocked();
                if (engine != null && loaded) {
                    conversation = createConversationLocked(engine, null);
                }
                JSObject res = new JSObject();
                res.put("ok", true);
                call.resolve(res);
            } catch (Throwable err) {
                String msg = "LiteRT-LM resetConversation error: "
                    + (err.getMessage() != null ? err.getMessage() : err.toString());
                lastError = msg;
                call.reject(msg);
            }
        });
    }

    @PluginMethod
    public void unloadModel(PluginCall call) {
        executor.execute(() -> {
            closeAllLocked();
            JSObject res = new JSObject();
            res.put("ok", true);
            call.resolve(res);
        });
    }

    @PluginMethod
    public void getStatus(PluginCall call) {
        String nativeLibDir = getContext().getApplicationInfo().nativeLibraryDir;
        String npuDiag = verifyNpuLibraries(nativeLibDir);
        JSObject res = new JSObject();
        res.put("loaded", loaded);
        res.put("backend", activeBackend);
        res.put("activeBackend", activeBackend != null ? formatActiveBackendDisplay(activeBackend) : null);
        res.put("modelName", activeModelName);
        res.put("npuLibsFound", npuDiag == null);
        res.put("npuDiagnostic", npuDiag);
        res.put("lastError", lastError);
        call.resolve(res);
    }
}
