import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const MEDIAPIPE_RETRIEVAL_DEP = 'implementation("com.google.mediapipe:tasks-retrieval:latest.release")';
const LITERTLM_ANDROID_DEP = 'implementation("com.google.ai.edge.litertlm:litertlm-android:0.9.0-alpha02")';

/**
 * Patches `MainActivity.java` so Capacitor registers `MiLlamaServerPlugin.class`,
 * `MiLiteRtSensesPlugin.class`, and `MiLiteRtLlmPlugin.class` right BEFORE
 * `super.onCreate(savedInstanceState);`.
 * Idempotent: running multiple times produces the exact same output.
 */
export function patchMainActivityForMiLlamaServer(javaContent) {
  let next = javaContent;

  const needsLlama = !next.includes('registerPlugin(MiLlamaServerPlugin.class)');
  const needsLiteRt = !next.includes('registerPlugin(MiLiteRtSensesPlugin.class)');
  const needsLiteRtLlm = !next.includes('registerPlugin(MiLiteRtLlmPlugin.class)');
  if (!needsLlama && !needsLiteRt && !needsLiteRtLlm) {
    return next;
  }

  // Ensure android.os.Bundle import exists when injecting onCreate override
  if (!next.includes('import android.os.Bundle;')) {
    next = next.replace(
      /(package\s+[\w.]+;\s*\n)/,
      '$1\nimport android.os.Bundle;\n',
    );
  }

  const linesToInsert = [];
  if (needsLlama) linesToInsert.push('registerPlugin(MiLlamaServerPlugin.class);');
  if (needsLiteRt) linesToInsert.push('registerPlugin(MiLiteRtSensesPlugin.class);');
  if (needsLiteRtLlm) linesToInsert.push('registerPlugin(MiLiteRtLlmPlugin.class);');

  // Case 1: MainActivity already overrides onCreate -> insert missing registerPlugin calls right BEFORE super.onCreate(...)
  if (/super\.onCreate\s*\(\s*savedInstanceState\s*\)\s*;/.test(next)) {
    return next.replace(
      /([ \t]*)super\.onCreate\s*\(\s*savedInstanceState\s*\)\s*;/,
      (_, indent) => {
        const prefix = linesToInsert.map((line) => `${indent}${line}`).join('\n');
        return `${prefix}\n${indent}super.onCreate(savedInstanceState);`;
      },
    );
  }

  // Case 2: Standard Capacitor MainActivity (`public class MainActivity extends BridgeActivity {}`)
  const classBodyPattern = /(public\s+class\s+MainActivity\s+extends\s+BridgeActivity\s*\{)([\s\S]*?)(\}\s*)$/;
  if (classBodyPattern.test(next)) {
    const regBlock = linesToInsert.map((line) => `        ${line}`).join('\n');
    return next.replace(
      classBodyPattern,
      `$1\n    @Override\n    public void onCreate(Bundle savedInstanceState) {\n${regBlock}\n        super.onCreate(savedInstanceState);\n    }\n$2$3`,
    );
  }

  return next;
}

/**
 * Ensures any hardcoded `minSdkVersion` / `minSdk` inside `android/app/build.gradle`
 * is at least 28 (required by `com.google.mediapipe:tasks-retrieval`), while leaving
 * `rootProject.ext.minSdkVersion` references intact (handled via `variables.gradle`).
 */
export function ensureMinSdkVersionInAppBuildGradle(gradleContent, minSdk = 28) {
  return gradleContent.replace(
    /\b(minSdk(?:Version)?\s*(?:=\s*|\s+))(\d+)\b/g,
    (full, prefix, val) => {
      const current = Number.parseInt(val, 10);
      if (Number.isFinite(current) && current < minSdk) {
        return `${prefix}${minSdk}`;
      }
      return full;
    },
  );
}

/**
 * Injects both `com.google.mediapipe:tasks-retrieval:latest.release` and
 * `com.google.ai.edge.litertlm:litertlm-android:0.9.0-alpha02` into `android/app/build.gradle`'s
 * `dependencies { ... }` block, bumps any hardcoded minSdk/minSdkVersion to >= 28,
 * and ensures jniLibs `pickFirsts` (`libc++_shared.so` & `libLiteRt.so`) and
 * `useLegacyPackaging = true` are present.
 * Idempotent: running multiple times produces the exact same output.
 */
export function patchAppBuildGradleForLiteRt(gradleContent) {
  let next = ensureMinSdkVersionInAppBuildGradle(gradleContent, 28);

  const injectDep = (content, marker, depLine) => {
    if (content.includes(marker)) return content;
    const topLevelDepsPattern = /(^dependencies\s*\{)/m;
    const anyDepsPattern = /(dependencies\s*\{)/;
    if (topLevelDepsPattern.test(content)) {
      return content.replace(topLevelDepsPattern, `$1\n    ${depLine}`);
    }
    if (anyDepsPattern.test(content)) {
      return content.replace(anyDepsPattern, `$1\n    ${depLine}`);
    }
    const sep = content.endsWith('\n') || content.length === 0 ? '' : '\n';
    return `${content}${sep}\ndependencies {\n    ${depLine}\n}\n`;
  };

  next = next.replace(
    /com\.google\.ai\.edge\.litertlm:litertlm-android:0\.20\.1/g,
    'com.google.ai.edge.litertlm:litertlm-android:0.9.0-alpha02',
  );
  next = injectDep(next, 'com.google.mediapipe:tasks-retrieval', MEDIAPIPE_RETRIEVAL_DEP);
  next = injectDep(next, 'com.google.ai.edge.litertlm:litertlm-android', LITERTLM_ANDROID_DEP);

  if (!next.includes('useLegacyPackaging')) {
    const sep = next.endsWith('\n') || next.length === 0 ? '' : '\n';
    next = `${next}${sep}\nandroid {\n    packaging {\n        jniLibs {\n            pickFirsts.add("**/libc++_shared.so")\n            pickFirsts.add("**/libLiteRt.so")\n            useLegacyPackaging = true\n        }\n    }\n}\n`;
  } else {
    if (!next.includes('libc++_shared.so')) {
      next = next.replace(
        /(jniLibs\s*\{)/,
        `$1\n            pickFirsts.add("**/libc++_shared.so")`,
      );
    }
    if (!next.includes('libLiteRt.so')) {
      next = next.replace(
        /(jniLibs\s*\{)/,
        `$1\n            pickFirsts.add("**/libLiteRt.so")`,
      );
    }
  }

  return next;
}

/**
 * Ensures `minSdkVersion` in `android/variables.gradle` is at least 28
 * (required by `com.google.mediapipe:tasks-retrieval` and matching our NDK android-28 build).
 */
export function ensureMinSdkVersionInVariables(variablesGradle, minSdk = 28) {
  return variablesGradle.replace(
    /\b(minSdkVersion\s*(?:=\s*|\s+))(\d+)\b/,
    (full, prefix, val) => {
      const current = Number.parseInt(val, 10);
      if (Number.isFinite(current) && current < minSdk) {
        return `${prefix}${minSdk}`;
      }
      return full;
    },
  );
}

/**
 * Adds `android:largeHeap="true"` and LiteRT-LM GPU OpenCL `<uses-native-library>`
 * entries (`libOpenCL.so`, `libvndksupport.so`) to `<application ...>` in AndroidManifest.xml.
 */
export function ensureLargeHeapInManifest(manifestXml) {
  let next = manifestXml;
  if (!/android:largeHeap\s*=/.test(next)) {
    next = next.replace(
      /<application\b/,
      '<application\n        android:largeHeap="true"',
    );
  }
  return ensureOpenClNativeLibsInManifest(next);
}

/**
 * Ensures LiteRT-LM GPU OpenCL `<uses-native-library>` entries exist inside `<application ...>`
 * without duplicating them on repeated runs.
 */
export function ensureOpenClNativeLibsInManifest(manifestXml) {
  let next = manifestXml;
  const requiredLibs = ['libOpenCL.so', 'libvndksupport.so'];
  const missingTags = [];
  for (const lib of requiredLibs) {
    if (!next.includes(`android:name="${lib}"`)) {
      missingTags.push(`        <uses-native-library android:name="${lib}" android:required="false" />`);
    }
  }
  if (missingTags.length === 0) {
    return next;
  }
  if (/<\/application>/.test(next)) {
    return next.replace(
      /([ \t]*)<\/application>/,
      (_, indent) => `${missingTags.join('\n')}\n${indent}</application>`,
    );
  }
  return next;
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

function copyNativeJavaPluginIfChanged(rootDir, androidJavaPkgDir, fileName) {
  const srcPath = path.join(rootDir, 'native', 'android', fileName);
  const destPath = path.join(androidJavaPkgDir, fileName);
  if (!fs.existsSync(srcPath) || !fs.existsSync(path.join(rootDir, 'android'))) {
    return false;
  }
  fs.mkdirSync(androidJavaPkgDir, { recursive: true });
  const srcContent = fs.readFileSync(srcPath, 'utf8');
  const destContent = fs.existsSync(destPath) ? fs.readFileSync(destPath, 'utf8') : null;
  if (destContent !== srcContent) {
    fs.writeFileSync(destPath, srcContent, 'utf8');
    return true;
  }
  return false;
}

export function applyAndroidPatches(rootDir = process.cwd()) {
  const results = {
    pluginCopied: false,
    liteRtPluginCopied: false,
    liteRtLlmPluginCopied: false,
    mainActivityPatched: false,
    appBuildGradlePatched: false,
    variablesGradlePatched: false,
    manifestPatched: false,
    gradlePropsPatched: false,
  };

  const androidJavaPkgDir = path.join(
    rootDir,
    'android',
    'app',
    'src',
    'main',
    'java',
    'com',
    'am8531',
    'mi',
  );

  // 1. Copy MiLlamaServerPlugin.java, MiLiteRtSensesPlugin.java & MiLiteRtLlmPlugin.java
  results.pluginCopied = copyNativeJavaPluginIfChanged(
    rootDir,
    androidJavaPkgDir,
    'MiLlamaServerPlugin.java',
  );
  results.liteRtPluginCopied = copyNativeJavaPluginIfChanged(
    rootDir,
    androidJavaPkgDir,
    'MiLiteRtSensesPlugin.java',
  );
  results.liteRtLlmPluginCopied = copyNativeJavaPluginIfChanged(
    rootDir,
    androidJavaPkgDir,
    'MiLiteRtLlmPlugin.java',
  );

  // 2. Patch MainActivity.java to register all plugins BEFORE super.onCreate
  const mainActivityPath = path.join(androidJavaPkgDir, 'MainActivity.java');
  if (fs.existsSync(mainActivityPath)) {
    const orig = fs.readFileSync(mainActivityPath, 'utf8');
    const patched = patchMainActivityForMiLlamaServer(orig);
    if (patched !== orig) {
      fs.writeFileSync(mainActivityPath, patched, 'utf8');
      results.mainActivityPatched = true;
    }
  }

  // 3. Patch android/app/build.gradle to inject MediaPipe tasks-retrieval & keep jniLibs packaging
  const appBuildGradlePath = path.join(rootDir, 'android', 'app', 'build.gradle');
  if (fs.existsSync(appBuildGradlePath)) {
    const orig = fs.readFileSync(appBuildGradlePath, 'utf8');
    const patched = patchAppBuildGradleForLiteRt(orig);
    if (patched !== orig) {
      fs.writeFileSync(appBuildGradlePath, patched, 'utf8');
      results.appBuildGradlePatched = true;
    }
  }

  // 4. Patch android/variables.gradle minSdkVersion >= 28 for MediaPipe tasks-retrieval
  const variablesGradlePath = path.join(rootDir, 'android', 'variables.gradle');
  if (fs.existsSync(variablesGradlePath)) {
    const orig = fs.readFileSync(variablesGradlePath, 'utf8');
    const patched = ensureMinSdkVersionInVariables(orig, 28);
    if (patched !== orig) {
      fs.writeFileSync(variablesGradlePath, patched, 'utf8');
      results.variablesGradlePatched = true;
    }
  }

  // 5. Patch android/app/src/main/AndroidManifest.xml (if android/ has been generated)
  const manifestPath = path.join(rootDir, 'android', 'app', 'src', 'main', 'AndroidManifest.xml');
  if (fs.existsSync(manifestPath)) {
    const orig = fs.readFileSync(manifestPath, 'utf8');
    const patched = ensureLargeHeapInManifest(orig);
    if (patched !== orig) {
      fs.writeFileSync(manifestPath, patched, 'utf8');
      results.manifestPatched = true;
    }
  }

  // 6. Patch android/gradle.properties heap size (if android/ has been generated)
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
