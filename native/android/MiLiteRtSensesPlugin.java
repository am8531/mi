package com.am8531.mi;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.util.Base64;
import android.util.Log;

import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.core.Delegate;
import com.google.mediapipe.tasks.retrieval.universalembedder.UniversalEmbedder;
import com.google.mediapipe.tasks.retrieval.universalembedder.UniversalEmbedderOptions;

import java.io.File;
import java.io.FileInputStream;
import java.lang.reflect.Method;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * MiLiteRtSensesPlugin
 * --------------------
 * Pure-Java Capacitor plugin hosting Google AI Edge's MediaPipe `UniversalEmbedder`
 * (`com.google.mediapipe:tasks-retrieval`) for hardware-accelerated `.litertlm`
 * multimodal embeddings (EmbeddingGemma 2 Text + Vision):
 *   - Supports `auto` (`NPU -> GPU -> CPU` cascade), `npu`, `gpu`, and `cpu`.
 *   - Runs all model loading, warm-up probes, and inference on a dedicated
 *     single-thread `ExecutorService` so Android's main UI thread is never blocked.
 *   - Releases resources cleanly in `unloadModel()` and `handleOnDestroy()`.
 */
@CapacitorPlugin(name = "MiLiteRtSenses")
public class MiLiteRtSensesPlugin extends Plugin {
    private static final String TAG = "MiLiteRtSenses";

    private final ExecutorService executor = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "MiLiteRtSenses-Worker");
        t.setDaemon(true);
        return t;
    });

    private UniversalEmbedder activeEmbedder = null;
    private volatile boolean loaded = false;
    private volatile String activeBackend = null;
    private volatile String activeModelName = null;
    private volatile String lastError = null;
    private volatile int activeDim = 0;

    @Override
    protected void handleOnDestroy() {
        executor.execute(this::closeActiveEmbedderLocked);
        executor.shutdown();
        super.handleOnDestroy();
    }

    private void closeActiveEmbedderLocked() {
        if (activeEmbedder != null) {
            try {
                activeEmbedder.close();
            } catch (Exception e) {
                Log.w(TAG, "Error closing UniversalEmbedder", e);
            } finally {
                activeEmbedder = null;
            }
        }
        loaded = false;
        activeBackend = null;
        activeModelName = null;
        activeDim = 0;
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
            ? "auto"
            : preferredBackend.trim().toLowerCase(Locale.US);
        switch (pref) {
            case "npu":
                return Arrays.asList("NPU");
            case "gpu":
                return Arrays.asList("GPU");
            case "cpu":
                return Arrays.asList("CPU");
            case "auto":
            default:
                return Arrays.asList("NPU", "GPU", "CPU");
        }
    }

    private Delegate resolveDelegate(String backendName) {
        if ("NPU".equals(backendName)) {
            // Compile-safe lookup for Delegate.NPU across MediaPipe tasks-core versions
            return Delegate.valueOf("NPU");
        }
        if ("GPU".equals(backendName)) {
            return Delegate.GPU;
        }
        return Delegate.CPU;
    }

    private void trySetL2Normalize(UniversalEmbedderOptions.Builder builder, boolean enable) {
        try {
            Method m = builder.getClass().getMethod("setL2Normalize", boolean.class);
            m.invoke(builder, enable);
        } catch (Exception ignored) {
            // Older/newer tasks-retrieval builds may normalize by default; Java safety pass always runs.
        }
    }

    private MappedByteBuffer mapFileReadOnly(File file) throws Exception {
        try (FileInputStream fis = new FileInputStream(file);
             FileChannel channel = fis.getChannel()) {
            return channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size());
        }
    }

    private UniversalEmbedder createEmbedderForBackend(File modelFile, Delegate delegate) throws Exception {
        String absPath = modelFile.getAbsolutePath();
        try {
            BaseOptions baseOptions = BaseOptions.builder()
                .setModelAssetPath(absPath)
                .setDelegate(delegate)
                .build();
            UniversalEmbedderOptions.Builder optBuilder = UniversalEmbedderOptions.builder()
                .setBaseOptions(baseOptions);
            trySetL2Normalize(optBuilder, true);
            return UniversalEmbedder.createFromOptions(getContext(), optBuilder.build());
        } catch (Exception assetPathError) {
            // Fallback to zero-copy read-only mmap buffer if AssetManager rejects absolute paths
            String msg = assetPathError.getMessage() != null
                ? assetPathError.getMessage().toLowerCase(Locale.US)
                : "";
            boolean looksLikeAssetLookup =
                msg.contains("asset") || msg.contains("no such file") || msg.contains("not found");
            if (!looksLikeAssetLookup) {
                throw assetPathError;
            }
            Log.i(TAG, "Retrying UniversalEmbedder load via read-only MappedByteBuffer for " + absPath);
            MappedByteBuffer buffer = mapFileReadOnly(modelFile);
            BaseOptions bufOptions = BaseOptions.builder()
                .setModelAssetBuffer(buffer)
                .setDelegate(delegate)
                .build();
            UniversalEmbedderOptions.Builder optBuilder = UniversalEmbedderOptions.builder()
                .setBaseOptions(bufOptions);
            trySetL2Normalize(optBuilder, true);
            return UniversalEmbedder.createFromOptions(getContext(), optBuilder.build());
        }
    }

    /**
     * Extracts the primary float[] embedding vector from MediaPipe's result container,
     * supporting both `result.embeddings().get(0).floatEmbedding()` and
     * `result.embeddingResult().embeddings().get(0).floatEmbedding()` / `floatArray()`.
     */
    @SuppressWarnings("unchecked")
    private float[] extractFloatEmbedding(Object embedResult) throws Exception {
        if (embedResult == null) {
            throw new IllegalStateException("UniversalEmbedder returned null result");
        }

        Object embeddingsListObj = null;
        try {
            Method mEmbeddings = embedResult.getClass().getMethod("embeddings");
            embeddingsListObj = mEmbeddings.invoke(embedResult);
        } catch (NoSuchMethodException ignored) {
            Method mInner = embedResult.getClass().getMethod("embeddingResult");
            Object inner = mInner.invoke(embedResult);
            if (inner != null) {
                Method mEmbeddings = inner.getClass().getMethod("embeddings");
                embeddingsListObj = mEmbeddings.invoke(inner);
            }
        }

        if (!(embeddingsListObj instanceof List)) {
            throw new IllegalStateException("UniversalEmbedder result contained no embeddings list");
        }
        List<Object> list = (List<Object>) embeddingsListObj;
        if (list.isEmpty()) {
            throw new IllegalStateException("UniversalEmbedder returned empty embeddings list");
        }

        Object first = list.get(0);
        if (first == null) {
            throw new IllegalStateException("UniversalEmbedder returned null embedding item");
        }

        try {
            Method mFloatEmb = first.getClass().getMethod("floatEmbedding");
            Object vec = mFloatEmb.invoke(first);
            if (vec instanceof float[]) {
                return (float[]) vec;
            }
        } catch (NoSuchMethodException ignored) {
            // Try floatArray() fallback
        }

        Method mFloatArr = first.getClass().getMethod("floatArray");
        Object vec = mFloatArr.invoke(first);
        if (vec instanceof float[]) {
            return (float[]) vec;
        }
        throw new IllegalStateException("Could not extract float[] vector from UniversalEmbedder result");
    }

    private float[] l2Normalize(float[] input) {
        if (input == null || input.length == 0) {
            return null;
        }
        double sumSq = 0.0;
        for (float v : input) {
            if (Float.isNaN(v) || Float.isInfinite(v)) {
                return null;
            }
            sumSq += (double) v * (double) v;
        }
        if (sumSq <= 1e-12) {
            return null;
        }
        float invNorm = (float) (1.0 / Math.sqrt(sumSq));
        float[] out = new float[input.length];
        for (int i = 0; i < input.length; i++) {
            out[i] = input[i] * invNorm;
        }
        return out;
    }

    private JSArray toJsArray(float[] vec) {
        JSArray arr = new JSArray();
        for (float v : vec) {
            arr.put(v);
        }
        return arr;
    }

    private String stripDataUrlPrefix(String rawBase64) {
        if (rawBase64 == null) return "";
        String trimmed = rawBase64.trim();
        int commaIdx = trimmed.indexOf(',');
        if (trimmed.startsWith("data:") && commaIdx >= 0) {
            return trimmed.substring(commaIdx + 1);
        }
        return trimmed;
    }

    @PluginMethod
    public void loadModel(PluginCall call) {
        final String modelPath = call.getString("modelPath", "");
        final String preferredBackend = call.getString("preferredBackend", "auto");

        executor.execute(() -> {
            long tStart = System.currentTimeMillis();
            File modelFile = resolveModelFile(modelPath);
            if (modelFile == null || !modelFile.exists() || !modelFile.isFile() || modelFile.length() == 0) {
                String msg = "LiteRT model file not found: " + modelPath;
                lastError = msg;
                call.reject(msg);
                return;
            }

            closeActiveEmbedderLocked();
            List<String> cascade = buildBackendCascade(preferredBackend);
            List<String> failures = new ArrayList<>();

            for (String backendName : cascade) {
                UniversalEmbedder candidate = null;
                try {
                    Delegate delegate = resolveDelegate(backendName);
                    Log.i(TAG, "Initializing UniversalEmbedder (" + backendName + "): " + modelFile.getName());
                    candidate = createEmbedderForBackend(modelFile, delegate);

                    // Warm-up probe to confirm delegate executes cleanly & verify embedding dimension
                    Object warmupResult = candidate.embedText("warmup");
                    float[] warmupVec = l2Normalize(extractFloatEmbedding(warmupResult));
                    if (warmupVec == null || warmupVec.length == 0) {
                        throw new IllegalStateException("Warm-up probe produced empty/NaN embedding");
                    }

                    activeEmbedder = candidate;
                    loaded = true;
                    activeBackend = backendName;
                    activeModelName = modelFile.getName();
                    activeDim = warmupVec.length;
                    lastError = null;

                    long loadMs = Math.max(1L, System.currentTimeMillis() - tStart);
                    Log.i(TAG, "UniversalEmbedder ready on " + backendName
                        + " (dim=" + activeDim + ", loadMs=" + loadMs + ")");

                    JSObject res = new JSObject();
                    res.put("ok", true);
                    res.put("backend", backendName);
                    res.put("dim", activeDim);
                    res.put("loadMs", loadMs);
                    call.resolve(res);
                    return;
                } catch (Throwable err) {
                    if (candidate != null) {
                        try {
                            candidate.close();
                        } catch (Exception ignored) {
                            // ignore close error on failed candidate
                        }
                    }
                    String errMsg = err.getMessage() != null ? err.getMessage() : err.getClass().getSimpleName();
                    Log.w(TAG, "UniversalEmbedder backend " + backendName + " failed: " + errMsg);
                    failures.add(backendName + ": " + errMsg);
                }
            }

            String summary = "LiteRT UniversalEmbedder failed (" + String.join(" | ", failures) + ")";
            lastError = summary;
            call.reject(summary);
        });
    }

    @PluginMethod
    public void unloadModel(PluginCall call) {
        executor.execute(() -> {
            closeActiveEmbedderLocked();
            JSObject res = new JSObject();
            res.put("ok", true);
            call.resolve(res);
        });
    }

    @PluginMethod
    public void embedText(PluginCall call) {
        final String text = call.getString("text");
        if (text == null || text.trim().isEmpty()) {
            call.reject("text is required");
            return;
        }

        executor.execute(() -> {
            if (activeEmbedder == null || !loaded) {
                call.reject("LiteRT UniversalEmbedder is not loaded");
                return;
            }
            long t0 = System.currentTimeMillis();
            try {
                Object result = activeEmbedder.embedText(text);
                float[] normalized = l2Normalize(extractFloatEmbedding(result));
                if (normalized == null) {
                    call.reject("LiteRT embedText returned invalid/zero vector");
                    return;
                }
                long latencyMs = Math.max(1L, System.currentTimeMillis() - t0);
                JSObject res = new JSObject();
                res.put("embedding", toJsArray(normalized));
                res.put("latencyMs", latencyMs);
                res.put("backend", activeBackend != null ? activeBackend : "CPU");
                call.resolve(res);
            } catch (Throwable err) {
                String msg = "LiteRT embedText error: " + (err.getMessage() != null ? err.getMessage() : err.toString());
                lastError = msg;
                call.reject(msg);
            }
        });
    }

    @PluginMethod
    public void embedImage(PluginCall call) {
        final String rawBase64 = call.getString("base64Jpeg");
        if (rawBase64 == null || rawBase64.trim().isEmpty()) {
            call.reject("base64Jpeg is required");
            return;
        }

        executor.execute(() -> {
            if (activeEmbedder == null || !loaded) {
                call.reject("LiteRT UniversalEmbedder is not loaded");
                return;
            }
            long t0 = System.currentTimeMillis();
            Bitmap decoded = null;
            Bitmap argbBitmap = null;
            try {
                String cleanB64 = stripDataUrlPrefix(rawBase64);
                byte[] jpegBytes = Base64.decode(cleanB64, Base64.DEFAULT);
                BitmapFactory.Options opts = new BitmapFactory.Options();
                opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
                decoded = BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.length, opts);
                if (decoded == null) {
                    call.reject("Failed to decode base64Jpeg into Bitmap");
                    return;
                }

                Bitmap targetBitmap = decoded;
                if (decoded.getConfig() != Bitmap.Config.ARGB_8888) {
                    argbBitmap = decoded.copy(Bitmap.Config.ARGB_8888, false);
                    if (argbBitmap != null) {
                        targetBitmap = argbBitmap;
                    }
                }

                MPImage mpImage = new BitmapImageBuilder(targetBitmap).build();
                Object result = activeEmbedder.embedImage(mpImage);
                float[] normalized = l2Normalize(extractFloatEmbedding(result));
                if (normalized == null) {
                    call.reject("LiteRT embedImage returned invalid/zero vector");
                    return;
                }
                long latencyMs = Math.max(1L, System.currentTimeMillis() - t0);
                JSObject res = new JSObject();
                res.put("embedding", toJsArray(normalized));
                res.put("latencyMs", latencyMs);
                res.put("backend", activeBackend != null ? activeBackend : "CPU");
                call.resolve(res);
            } catch (Throwable err) {
                String msg = "LiteRT embedImage error: " + (err.getMessage() != null ? err.getMessage() : err.toString());
                lastError = msg;
                call.reject(msg);
            } finally {
                if (argbBitmap != null && !argbBitmap.isRecycled()) {
                    argbBitmap.recycle();
                }
                if (decoded != null && !decoded.isRecycled()) {
                    decoded.recycle();
                }
            }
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
