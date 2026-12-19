import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const LITERTLM_ANDROID_DEP = 'implementation("com.google.ai.edge.litertlm:litertlm-android:0.20.1")';
const LITERT_NPU_QUALCOMM_DEP = `implementation("com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.4.1") {
        transitive = false
    }`;
const QNN_RUNTIME_DEP = 'implementation("com.qualcomm.qti:qnn-runtime:2.52.0")';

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
 * is at least 28 (required by LiteRT-LM / NDK android-28), while leaving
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
 * Ensures both `google()` and `mavenCentral()` exist inside `repositories { ... }` blocks
 * strictly in `android/build.gradle` (`buildscript` & `allprojects` — NEVER `settings.gradle`,
 * where `allprojects` is invalid Gradle Settings syntax and `dependencyResolutionManagement`
 * conflicts with Capacitor's `android/build.gradle`).
 * Idempotent: running multiple times produces the exact same output.
 */
export function ensureGoogleAndMavenCentralRepos(gradleContent) {
  let next = gradleContent;
  const repoBlockPattern = /(repositories\s*\{)([\s\S]*?)(\})/g;
  let foundRepoBlock = false;

  next = next.replace(repoBlockPattern, (full, open, body, close) => {
    foundRepoBlock = true;
    const hasGoogle = /\bgoogle\s*\(\s*\)/.test(body);
    const hasMavenCentral = /\bmavenCentral\s*\(\s*\)/.test(body);
    if (hasGoogle && hasMavenCentral) return full;

    const indentMatch = body.match(/\n([ \t]+)\S/);
    const indent = indentMatch ? indentMatch[1] : '        ';
    const additions = [];
    if (!hasGoogle) additions.push(`${indent}google()`);
    if (!hasMavenCentral) additions.push(`${indent}mavenCentral()`);
    const prefix = body.startsWith('\n') ? '' : '\n';
    return `${open}\n${additions.join('\n')}${prefix}${body}${close}`;
  });

  if (!foundRepoBlock && next.trim().length > 0) {
    const sep = next.endsWith('\n') ? '' : '\n';
    next = `${next}${sep}\nallprojects {\n    repositories {\n        google()\n        mavenCentral()\n    }\n}\n`;
  }

  return next;
}

/**
 * Keeps ONLY these three AI runtime dependencies in `android/app/build.gradle`:
 *   - `com.google.ai.edge.litertlm:litertlm-android:0.20.1`
 *     (which itself declares ABI-matched `litert:2.4.1` and `litert-gpu:2.4.1` in its POM)
 *   - `com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.4.1` (`transitive = false`)
 *   - `com.qualcomm.qti:qnn-runtime:2.52.0`
 * Strips any conflicting standalone `litert`, `litert-api`, `litert-gpu`, `litert-support`,
 * or unused `com.google.mediapipe:tasks-retrieval` declarations (which pulled in older
 * `litertlm-android:0.17.0-alpha1` / MediaPipe libs).
 * Bumps hardcoded `minSdk` to >= 28, ensures `defaultConfig { ndk { abiFilters 'arm64-v8a' } }`,
 * and ensures `packaging { jniLibs { pickFirsts... useLegacyPackaging = true } }`.
 * Idempotent: running multiple times produces the exact same output.
 */
export function patchAppBuildGradleForLiteRt(gradleContent) {
  let next = ensureMinSdkVersionInAppBuildGradle(gradleContent, 28);

  // Remove any standalone conflicting LiteRT or unused MediaPipe retrieval dependencies
  // so `litertlm-android:0.20.1` is the sole authority for `libLiteRt.so`.
  next = next.replace(
    /^[ \t]*implementation(?:\s*\(|\s+)["']com\.google\.ai\.edge\.litert:(?:litert|litert-api|litert-gpu|litert-support):[^"'\s)]+["']\)?(?:\s*\{[\s\S]*?\})?[ \t]*\r?\n?/gm,
    '',
  );
  next = next.replace(
    /^[ \t]*implementation(?:\s*\(|\s+)["']com\.google\.mediapipe:tasks-retrieval:[^"'\s)]+["']\)?(?:\s*\{[\s\S]*?\})?[ \t]*\r?\n?/gm,
    '',
  );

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

  // Pin exact compatible versions for Snapdragon 8 Elite (SM8750) Hexagon NPU
  next = next.replace(
    /com\.google\.ai\.edge\.litertlm:litertlm-android:[^\s"']+/g,
    'com.google.ai.edge.litertlm:litertlm-android:0.20.1',
  );
  next = next.replace(
    /com\.google\.ai\.edge\.litert:litert-npu-runtime-qualcomm:[^\s"']+/g,
    'com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.4.1',
  );
  next = next.replace(
    /com\.qualcomm\.qti:qnn-runtime:[^\s"']+/g,
    'com.qualcomm.qti:qnn-runtime:2.52.0',
  );

  // Normalize any pre-existing Qualcomm NPU runtime declaration (bare or block) to `transitive = false`
  next = next.replace(
    /^([ \t]*)implementation(?:\s*\(|\s+)["']com\.google\.ai\.edge\.litert:litert-npu-runtime-qualcomm:2\.4\.1["']\)?(?:\s*\{[\s\S]*?\})?[ \t]*$/gm,
    (_, indent) =>
      `${indent}implementation("com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.4.1") {\n${indent}    transitive = false\n${indent}}`,
  );

  next = injectDep(next, 'com.google.ai.edge.litertlm:litertlm-android', LITERTLM_ANDROID_DEP);
  next = injectDep(
    next,
    'com.google.ai.edge.litert:litert-npu-runtime-qualcomm',
    LITERT_NPU_QUALCOMM_DEP,
  );
  next = injectDep(next, 'com.qualcomm.qti:qnn-runtime', QNN_RUNTIME_DEP);

  // Ensure arm64-v8a ABI filter so non-arm64 ABIs don't bloat the APK
  if (!/abiFilters\s+['"]arm64-v8a['"]/.test(next) && !/abiFilters\.add\s*\(\s*['"]arm64-v8a['"]\s*\)/.test(next)) {
    if (/(defaultConfig\s*\{)/.test(next)) {
      next = next.replace(
        /(defaultConfig\s*\{)/,
        `$1\n        ndk {\n            abiFilters 'arm64-v8a'\n        }`,
      );
    } else {
      const sep = next.endsWith('\n') || next.length === 0 ? '' : '\n';
      next = `${next}${sep}\nandroid {\n    defaultConfig {\n        ndk {\n            abiFilters 'arm64-v8a'\n        }\n    }\n}\n`;
    }
  }

  // Ensure uncompressed native libs (`useLegacyPackaging = true`) + pickFirsts for libc++_shared.so & libLiteRt.so
  const hasLibCppPickFirst =
    /pickFirsts\.add\s*\(\s*["']\*\*\/libc\+\+_shared\.so["']\s*\)/.test(next) ||
    /pickFirst\s+["']\*\*\/libc\+\+_shared\.so["']/.test(next);
  const hasLibLiteRtPickFirst =
    /pickFirsts\.add\s*\(\s*["']\*\*\/libLiteRt\.so["']\s*\)/.test(next) ||
    /pickFirst\s+["']\*\*\/libLiteRt\.so["']/.test(next);

  if (!next.includes('useLegacyPackaging')) {
    const sep = next.endsWith('\n') || next.length === 0 ? '' : '\n';
    next = `${next}${sep}\nandroid {\n    packaging {\n        jniLibs {\n            pickFirsts.add("**/libc++_shared.so")\n            pickFirsts.add("**/libLiteRt.so")\n            useLegacyPackaging = true\n        }\n    }\n}\n`;
  } else if (/(jniLibs\s*\{)/.test(next)) {
    if (!hasLibCppPickFirst) {
      next = next.replace(
        /(jniLibs\s*\{)/,
        `$1\n            pickFirsts.add("**/libc++_shared.so")`,
      );
    }
    if (!hasLibLiteRtPickFirst) {
      next = next.replace(
        /(jniLibs\s*\{)/,
        `$1\n            pickFirsts.add("**/libLiteRt.so")`,
      );
    }
  } else if (!hasLibCppPickFirst || !hasLibLiteRtPickFirst) {
    const sep = next.endsWith('\n') || next.length === 0 ? '' : '\n';
    next = `${next}${sep}\nandroid {\n    packaging {\n        jniLibs {\n            pickFirsts.add("**/libc++_shared.so")\n            pickFirsts.add("**/libLiteRt.so")\n            useLegacyPackaging = true\n        }\n    }\n}\n`;
  }

  // Keep :app compileOptions at Java 21 (NEVER set options.release) while compiling :app with JDK 25
  // so javac can read Java 25 (class file version 69.0) bytecode from litertlm-android:0.20.1.
  if (!next.includes('compileOptions')) {
    const sep = next.endsWith('\n') || next.length === 0 ? '' : '\n';
    next = `${next}${sep}\nandroid {\n    compileOptions {\n        sourceCompatibility JavaVersion.VERSION_21\n        targetCompatibility JavaVersion.VERSION_21\n    }\n}\n`;
  }

  if (!next.includes('JavaLanguageVersion.of(25)')) {
    const sep = next.endsWith('\n') || next.length === 0 ? '' : '\n';
    next = `${next}${sep}\ntasks.withType(JavaCompile).configureEach {\n    javaCompiler = javaToolchains.compilerFor {\n        languageVersion = JavaLanguageVersion.of(25)\n    }\n}\n`;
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
 * Adds `android:largeHeap="true"`, `android:extractNativeLibs="true"`, and LiteRT-LM
 * GPU OpenCL + Qualcomm FastRPC (`libcdsprpc.so`) `<uses-native-library>` entries to
 * `<application ...>` in `AndroidManifest.xml`.
 * Idempotent: running multiple times produces the exact same output.
 */
export function ensureLargeHeapInManifest(manifestXml) {
  let next = manifestXml;
  if (!/android:largeHeap\s*=/.test(next)) {
    next = next.replace(
      /<application\b/,
      '<application\n        android:largeHeap="true"',
    );
  }
  if (!/android:extractNativeLibs\s*=/.test(next)) {
    next = next.replace(
      /<application\b/,
      '<application\n        android:extractNativeLibs="true"',
    );
  }
  return ensureOpenClNativeLibsInManifest(next);
}

/**
 * Ensures LiteRT-LM GPU OpenCL & Qualcomm Hexagon FastRPC (`libcdsprpc.so`)
 * `<uses-native-library>` entries exist inside `<application ...>` without duplicates.
 */
export function ensureOpenClNativeLibsInManifest(manifestXml) {
  let next = manifestXml;
  const requiredLibs = [
    'libOpenCL.so',
    'libOpenCL-car.so',
    'libOpenCL-pixel.so',
    'libvndksupport.so',
    'libcdsprpc.so',
  ];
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
  let srcContent = fs.readFileSync(srcPath, 'utf8');
  // Guarantee the copied Java plugin always matches android/app/src/main/java/com/am8531/mi/
  if (/^package\s+[\w.]+;/m.test(srcContent)) {
    srcContent = srcContent.replace(/^package\s+[\w.]+;/m, 'package com.am8531.mi;');
  } else {
    srcContent = `package com.am8531.mi;\n\n${srcContent}`;
  }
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
    rootBuildGradlePatched: false,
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

  // 2b. Ensure google() and mavenCentral() strictly in android/build.gradle
  // (NEVER touch android/settings.gradle: allprojects {} is invalid in Settings and
  // dependencyResolutionManagement conflicts with Capacitor's android/build.gradle.)
  const rootBuildGradlePath = path.join(rootDir, 'android', 'build.gradle');
  if (fs.existsSync(rootBuildGradlePath)) {
    const orig = fs.readFileSync(rootBuildGradlePath, 'utf8');
    const patched = ensureGoogleAndMavenCentralRepos(orig);
    if (patched !== orig) {
      fs.writeFileSync(rootBuildGradlePath, patched, 'utf8');
      results.rootBuildGradlePatched = true;
    }
  }

  // 3. Patch android/app/build.gradle for LiteRT-LM 0.20.1, Qualcomm NPU 2.4.1, QNN 2.52.0, arm64-v8a & jniLibs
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

  // 5. Patch android/app/src/main/AndroidManifest.xml (largeHeap, extractNativeLibs, OpenCL + libcdsprpc.so)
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
