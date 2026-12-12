import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

/**
 * Strips the broken `externalNativeBuild { cmake { ... ndkVersion "29.0.13113456" } }`
 * block from `llama-cpp-pro/android/build.gradle` so Android builds package the
 * prebuilt 16KB-aligned `src/main/jniLibs/arm64-v8a/libllama-cpp-arm64.so` directly
 * without requiring an unavailable preview NDK or triggering duplicate `.so` merges.
 */
export function patchLlamaCppBuildGradle(gradleContent) {
  let next = gradleContent;

  // Remove the externalNativeBuild { cmake { ... } } block (nested braces safe)
  const extIdx = next.indexOf('externalNativeBuild');
  if (extIdx !== -1) {
    const openBrace = next.indexOf('{', extIdx);
    if (openBrace !== -1) {
      let depth = 0;
      let endIdx = -1;
      for (let i = openBrace; i < next.length; i += 1) {
        if (next[i] === '{') depth += 1;
        else if (next[i] === '}') {
          depth -= 1;
          if (depth === 0) {
            endIdx = i + 1;
            break;
          }
        }
      }
      if (endIdx !== -1) {
        // Trim leading horizontal whitespace on the line of `externalNativeBuild`
        let startIdx = extIdx;
        while (startIdx > 0 && (next[startIdx - 1] === ' ' || next[startIdx - 1] === '\t')) {
          startIdx -= 1;
        }
        next =
          next.slice(0, startIdx) +
          '    // Patched: use prebuilt arm64-v8a/libllama-cpp-arm64.so from jniLibs\n' +
          next.slice(endIdx);
      }
    }
  }

  // Upgrade deprecated proguard-android.txt -> proguard-android-optimize.txt for AGP 8+/9+
  next = next.replace(
    /getDefaultProguardFile\(['"]proguard-android\.txt['"]\)/g,
    "getDefaultProguardFile('proguard-android-optimize.txt')",
  );

  // Explicitly ensure prebuilt jniLibs directory is declared in sourceSets.main
  if (!/jniLibs\s*\{/.test(next)) {
    next = next.replace(
      /(sourceSets\s*\{\s*main\s*\{\s*java\s*\{\s*srcDirs\s*=\s*\['src\/main\/java'\]\s*\})/,
      "$1\n            jniLibs {\n                srcDirs = ['src/main/jniLibs']\n            }",
    );
  }

  return next;
}

/**
 * Adds `android:largeHeap="true"` to `<application ...>` in AndroidManifest.xml
 * so native GGUF + ONNX + Three.js WebGL have ample memory headroom on Android.
 */
export function ensureLargeHeapInManifest(manifestXml) {
  if (/android:largeHeap\s*=/.test(manifestXml)) {
    return manifestXml;
  }
  return manifestXml.replace(
    /<application\b/,
    '<application\n        android:largeHeap="true"',
  );
}

/**
 * Ensures Gradle has sufficient JVM heap (`-Xmx4096m`) when bundling large WASM & .so assets.
 */
export function ensureGradleHeapSize(gradleProps) {
  const desired = 'org.gradle.jvmargs=-Xmx4096m -XX:MaxMetaspaceSize=1024m';
  if (/^org\.gradle\.jvmargs=.*$/m.test(gradleProps)) {
    return gradleProps.replace(/^org\.gradle\.jvmargs=.*$/m, desired);
  }
  const suffix = gradleProps.endsWith('\n') || gradleProps.length === 0 ? '' : '\n';
  return `${gradleProps}${suffix}${desired}\n`;
}

export function applyAndroidPatches(rootDir = process.cwd()) {
  const results = {
    llamaGradlePatched: false,
    manifestPatched: false,
    gradlePropsPatched: false,
  };

  // 1. Patch node_modules/llama-cpp-pro/android/build.gradle if prebuilt .so exists
  const llamaRoot = path.join(rootDir, 'node_modules', 'llama-cpp-pro', 'android');
  const llamaGradlePath = path.join(llamaRoot, 'build.gradle');
  const prebuiltSoPath = path.join(
    llamaRoot,
    'src',
    'main',
    'jniLibs',
    'arm64-v8a',
    'libllama-cpp-arm64.so',
  );

  if (fs.existsSync(llamaGradlePath)) {
    if (!fs.existsSync(prebuiltSoPath)) {
      throw new Error(
        `Prebuilt native library missing at ${prebuiltSoPath}; cannot skip CMake safely.`,
      );
    }
    const orig = fs.readFileSync(llamaGradlePath, 'utf8');
    const patched = patchLlamaCppBuildGradle(orig);
    if (patched !== orig) {
      fs.writeFileSync(llamaGradlePath, patched, 'utf8');
      results.llamaGradlePatched = true;
    }
  }

  // 2. Patch android/app/src/main/AndroidManifest.xml (if android/ has been generated)
  const manifestPath = path.join(rootDir, 'android', 'app', 'src', 'main', 'AndroidManifest.xml');
  if (fs.existsSync(manifestPath)) {
    const orig = fs.readFileSync(manifestPath, 'utf8');
    const patched = ensureLargeHeapInManifest(orig);
    if (patched !== orig) {
      fs.writeFileSync(manifestPath, patched, 'utf8');
      results.manifestPatched = true;
    }
  }

  // 3. Patch android/gradle.properties heap size (if android/ has been generated)
  const gradlePropsPath = path.join(rootDir, 'android', 'gradle.properties');
  if (fs.existsSync(gradlePropsPath)) {
    const orig = fs.readFileSync(gradlePropsPath, 'utf8');
    const patched = ensureGradleHeapSize(orig);
    if (patched !== orig) {
      fs.writeFileSync(gradlePropsPath, patched, 'utf8');
      results.gradlePropsPatched = true;
    }
  }

  return results;
}

const isMain =
  process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMain) {
  const res = applyAndroidPatches(process.cwd());
  console.log('[patch-android-plugins]', JSON.stringify(res));
}
