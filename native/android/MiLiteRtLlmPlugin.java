package com.am8531.mi;

import android.util.Log;

import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import com.google.ai.edge.litertlm.Backend;
import com.google.ai.edge.litertlm.Conversation;
import com.google.ai.edge.litertlm.ConversationConfig;
import com.google.ai.edge.litertlm.Engine;
import com.google.ai.edge.litertlm.EngineConfig;
import com.google.ai.edge.litertlm.Message;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * MiLiteRtLlmPlugin
 * -----------------
 * Pure-Java Capacitor plugin hosting Google AI Edge LiteRT-LM (`litertlm-android:0.9.0-alpha02`)
 * as an experimental GPU/CPU engine for Slot 1 (Mi's Brain LLM):
 *   - Supports `gpu` (default), `auto` (`GPU -> CPU` cascade), and `cpu`.
 *   - Runs all engine init, conversation management, and generation on a dedicated
 *     single-thread `ExecutorService` so Android's main UI thread is never blocked.
 *   - Enforces strict AutoCloseable lifecycle safety:
 *       * NEVER calls `close()` on an `Engine` whose `initialize()` threw.
 *       * Nulls fields BEFORE calling `close()` so neither `Conversation` nor `Engine`
 *         is ever closed twice.
 */
@CapacitorPlugin(name = "MiLiteRtLlm")
public class MiLiteRtLlmPlugin extends Plugin {
    private static final String TAG = "MiLiteRtLlm";

    private final ExecutorService executor = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "MiLiteRtLlm-Worker");
        t.setDaemon(true);
        return t;
    });

    private Engine engine = null;
    private Conversation conversation = null;
    private volatile boolean loaded = false;
    private volatile String activeBackend = null;
    private volatile String activeModelName = null;
    private volatile String lastError = null;

    @Override
    protected void handleOnDestroy() {
        executor.execute(this::closeAllLocked);
        executor.shutdown();
        super.handleOnDestroy();
    }

    private void closeConversationLocked() {
        Conversation oldConv = this.conversation;
        this.conversation = null;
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

    private List<String> buildBackendCascade(String preferredBackend) {
        String pref = preferredBackend == null
            ? "gpu"
            : preferredBackend.trim().toLowerCase(Locale.US);
        switch (pref) {
            case "cpu":
                return Arrays.asList("CPU");
            case "auto":
                return Arrays.asList("GPU", "CPU");
            case "gpu":
            default:
                return Arrays.asList("GPU");
        }
    }

    private Backend createBackend(String backendName) {
        if ("GPU".equals(backendName)) {
            return new Backend.GPU();
        }
        return new Backend.CPU();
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

            // Safely close any previously loaded Conversation then Engine before reloading
            closeAllLocked();

            String absPath = modelFile.getAbsolutePath();
            String modelName = modelFile.getName();
            List<String> cascade = buildBackendCascade(preferredBackend);
            List<String> failures = new ArrayList<>();

            for (String backendName : cascade) {
                Engine candidate = null;
                boolean initialized = false;
                try {
                    Backend backend = createBackend(backendName);
                    Log.i(TAG, "Initializing LiteRT-LM Engine (" + backendName + "): " + modelName);
                    String cacheDir = getContext().getCacheDir().getAbsolutePath();
                    EngineConfig config = new EngineConfig(absPath, backend, null, null, null, null, cacheDir);
                    candidate = new Engine(config);
                    candidate.initialize();
                    initialized = true;

                    Conversation conv = candidate.createConversation(new ConversationConfig());

                    // Only commit references AFTER both initialize() and createConversation() succeed
                    this.engine = candidate;
                    this.conversation = conv;
                    this.loaded = true;
                    this.activeBackend = backendName;
                    this.activeModelName = modelName;
                    this.lastError = null;

                    long loadMs = Math.max(1L, System.currentTimeMillis() - tStart);
                    Log.i(TAG, "LiteRT-LM ready on " + backendName
                        + " (" + modelName + ", loadMs=" + loadMs + ")");

                    JSObject res = new JSObject();
                    res.put("ok", true);
                    res.put("backend", backendName);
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
                    Log.w(TAG, "LiteRT-LM backend " + backendName + " failed: " + errMsg);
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
                if (resetConversation || conversation == null) {
                    closeConversationLocked();
                    conversation = engine.createConversation(new ConversationConfig());
                }

                Message reply = conversation.sendMessage(prompt);
                String text = reply != null ? reply.toString() : "";
                long latencyMs = Math.max(1L, System.currentTimeMillis() - t0);

                JSObject res = new JSObject();
                res.put("text", text);
                res.put("latencyMs", latencyMs);
                res.put("backend", activeBackend != null ? activeBackend : "CPU");
                call.resolve(res);
            } catch (Throwable err) {
                String msg = "LiteRT-LM generate error: "
                    + (err.getMessage() != null ? err.getMessage() : err.toString());
                lastError = msg;
                call.reject(msg);
            }
        });
    }

    @PluginMethod
    public void resetConversation(PluginCall call) {
        executor.execute(() -> {
            try {
                closeConversationLocked();
                if (engine != null && loaded) {
                    conversation = engine.createConversation(new ConversationConfig());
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
        JSObject res = new JSObject();
        res.put("loaded", loaded);
        res.put("backend", activeBackend);
        res.put("modelName", activeModelName);
        res.put("lastError", lastError);
        call.resolve(res);
    }
}
