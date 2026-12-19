import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  applyAndroidPatches,
  ensureGoogleAndMavenCentralRepos,
  ensureGradleHeapSize,
  ensureLargeHeapInManifest,
  ensureMinSdkVersionInAppBuildGradle,
  ensureMinSdkVersionInVariables,
  ensureOpenClNativeLibsInManifest,
  patchAppBuildGradleForLiteRt,
  patchMainActivityForMiLlamaServer,
} from './patch-android-plugins.mjs';

test('patchMainActivityForMiLlamaServer injects ALL THREE plugins BEFORE super.onCreate on default Capacitor MainActivity', () => {
  const defaultMainActivity = `package com.am8531.mi;

import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {}
`;

  const patched = patchMainActivityForMiLlamaServer(defaultMainActivity);
  assert.equal(patched.includes('import android.os.Bundle;'), true);
  assert.equal(patched.includes('registerPlugin(MiLlamaServerPlugin.class);'), true);
  assert.equal(patched.includes('registerPlugin(MiLiteRtSensesPlugin.class);'), true);
  assert.equal(patched.includes('registerPlugin(MiLiteRtLlmPlugin.class);'), true);
  const superIdx = patched.indexOf('super.onCreate(savedInstanceState);');
  assert.ok(patched.indexOf('registerPlugin(MiLlamaServerPlugin.class);') < superIdx);
  assert.ok(patched.indexOf('registerPlugin(MiLiteRtSensesPlugin.class);') < superIdx);
  assert.ok(patched.indexOf('registerPlugin(MiLiteRtLlmPlugin.class);') < superIdx);

  // Idempotent on second run
  assert.equal(patchMainActivityForMiLlamaServer(patched), patched);
});

test('patchMainActivityForMiLlamaServer injects missing MiLiteRtSensesPlugin and MiLiteRtLlmPlugin BEFORE existing super.onCreate', () => {
  const existingOnCreate = `package com.am8531.mi;

import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(MiLlamaServerPlugin.class);
        super.onCreate(savedInstanceState);
    }
}
`;

  const patched = patchMainActivityForMiLlamaServer(existingOnCreate);
  const llamaIdx = patched.indexOf('registerPlugin(MiLlamaServerPlugin.class);');
  const liteRtIdx = patched.indexOf('registerPlugin(MiLiteRtSensesPlugin.class);');
  const liteRtLlmIdx = patched.indexOf('registerPlugin(MiLiteRtLlmPlugin.class);');
  const superIdx = patched.indexOf('super.onCreate(savedInstanceState);');
  assert.ok(
    llamaIdx > 0 &&
      liteRtIdx > 0 &&
      liteRtLlmIdx > 0 &&
      superIdx > llamaIdx &&
      superIdx > liteRtIdx &&
      superIdx > liteRtLlmIdx,
  );
  assert.equal(patchMainActivityForMiLlamaServer(patched), patched);
});

test('patchAppBuildGradleForLiteRt injects ONLY the 3 LiteRT-LM/QNN runtime deps, strips conflicting litert/tasks-retrieval deps, and sets abiFilters, minSdk 28, and jniLibs packaging idempotently', () => {
  const baseGradle = `apply plugin: 'com.android.application'

android {
    namespace "com.am8531.mi"
    defaultConfig {
        minSdkVersion 24
        targetSdkVersion 35
    }
}

dependencies {
    implementation "androidx.appcompat:appcompat:$androidxAppCompatVersion"
    implementation "com.google.ai.edge.litert:litert:2.4.1"
    implementation("com.google.ai.edge.litert:litert-api:2.4.1")
    implementation "com.google.ai.edge.litert:litert-gpu:2.4.1"
    implementation "com.google.ai.edge.litert:litert-support:1.0.1"
    implementation("com.google.mediapipe:tasks-retrieval:latest.release")
}
`;

  const patched = patchAppBuildGradleForLiteRt(baseGradle);
  assert.equal(patched.includes('minSdkVersion 28'), true);
  assert.equal(patched.includes('minSdkVersion 24'), false);
  assert.equal(patched.includes('com.google.mediapipe:tasks-retrieval'), false);
  assert.equal(patched.includes('com.google.ai.edge.litert:litert:'), false);
  assert.equal(patched.includes('com.google.ai.edge.litert:litert-api:'), false);
  assert.equal(patched.includes('com.google.ai.edge.litert:litert-gpu:'), false);
  assert.equal(patched.includes('com.google.ai.edge.litert:litert-support:'), false);
  assert.equal(
    patched.includes('implementation("com.google.ai.edge.litertlm:litertlm-android:0.20.1")'),
    true,
  );
  assert.equal(
    patched.includes(
      'implementation("com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.4.1") {\n        transitive = false\n    }',
    ),
    true,
  );
  assert.equal(
    patched.includes('implementation("com.qualcomm.qti:qnn-runtime:2.52.0")'),
    true,
  );
  assert.equal(patched.includes("abiFilters 'arm64-v8a'"), true);
  assert.equal(patched.includes('pickFirsts.add("**/libc++_shared.so")'), true);
  assert.equal(patched.includes('pickFirsts.add("**/libLiteRt.so")'), true);
  assert.equal(patched.includes('useLegacyPackaging = true'), true);
  assert.equal(patchAppBuildGradleForLiteRt(patched), patched);
});

test('ensureGoogleAndMavenCentralRepos adds missing google() and mavenCentral() idempotently', () => {
  const rootGradle = `buildscript {\n    repositories {\n        google()\n    }\n}\nallprojects {\n    repositories {\n        mavenCentral()\n    }\n}\n`;
  const patched = ensureGoogleAndMavenCentralRepos(rootGradle);
  assert.equal((patched.match(/google\(\)/g) ?? []).length, 2);
  assert.equal((patched.match(/mavenCentral\(\)/g) ?? []).length, 2);
  assert.equal(ensureGoogleAndMavenCentralRepos(patched), patched);
});

test('ensureMinSdkVersionInAppBuildGradle bumps hardcoded minSdk/minSdkVersion < 28 while preserving rootProject.ext and >= 28', () => {
  const gradleExt = `android {\n    defaultConfig {\n        minSdkVersion rootProject.ext.minSdkVersion\n    }\n}\n`;
  assert.equal(ensureMinSdkVersionInAppBuildGradle(gradleExt, 28), gradleExt);

  const gradleHardcoded = `android {\n    defaultConfig {\n        minSdk = 23\n    }\n}\n`;
  assert.equal(
    ensureMinSdkVersionInAppBuildGradle(gradleHardcoded, 28).includes('minSdk = 28'),
    true,
  );

  const gradleHigher = `android {\n    defaultConfig {\n        minSdk 31\n    }\n}\n`;
  assert.equal(ensureMinSdkVersionInAppBuildGradle(gradleHigher, 28), gradleHigher);
});

test('ensureMinSdkVersionInVariables raises minSdkVersion below 28 and preserves >= 28', () => {
  const v24 = 'ext {\n    minSdkVersion = 24\n    compileSdkVersion = 35\n}\n';
  assert.equal(ensureMinSdkVersionInVariables(v24, 28).includes('minSdkVersion = 28'), true);

  const v30 = 'ext {\n    minSdkVersion = 30\n}\n';
  assert.equal(ensureMinSdkVersionInVariables(v30, 28), v30);
});

test('MiLiteRtSensesPlugin.java uses direct LiteRT-LM EmbeddingEngine imports, 4MB init thread, isolated cacheDir, crash-frame/logcat diagnostics, and Throwable safety', () => {
  const javaSrc = fs.readFileSync(
    path.resolve(process.cwd(), 'native/android/MiLiteRtSensesPlugin.java'),
    'utf8',
  );
  assert.equal(
    javaSrc.split(/\r?\n/)[0],
    'package com.am8531.mi;',
    'Line 1 of MiLiteRtSensesPlugin.java must be strictly `package com.am8531.mi;`',
  );
  const requiredSnippets = [
    '@CapacitorPlugin(name = "MiLiteRtSenses")',
    'public class MiLiteRtSensesPlugin extends Plugin',
    'import com.google.ai.edge.litertlm.ActivationDataType;',
    'import com.google.ai.edge.litertlm.Backend;',
    'import com.google.ai.edge.litertlm.EmbeddingEngine;',
    'import com.google.ai.edge.litertlm.EmbeddingEngineConfig;',
    'import com.google.ai.edge.litertlm.EmbeddingOptions;',
    'import com.google.ai.edge.litertlm.EmbeddingResponse;',
    'import com.google.ai.edge.litertlm.InputData;',
    'INIT_THREAD_STACK_BYTES = 4L * 1024L * 1024L',
    'new Thread(null, loadRunnable, "MiSensesInit", INIT_THREAD_STACK_BYTES)',
    'litert_senses_cache/',
    'clearDirectoryContents(cacheDir)',
    'MIN_VALID_BUNDLE_BYTES = 50_000_000L',
    'LITERTLM_MAGIC_HEADER = "LITERTLM"',
    'Generic 485 MB bundle runs on CPU/GPU only; use CPU or import the SM8750 NPU bundle.',
    '(ActivationDataType) null',
    'startsWith("content://")',
    'validateLiteRtLmHeader(modelFile)',
    'stage_1_validate_file',
    'stage_2_build_config',
    'stage_3_construct_engine',
    'stage_4_initialize',
    'stage_5_warmup_embed',
    'stage_6_ready',
    'cacheDirWritable=',
    'libLiteRtBytes=',
    'resolveLibLiteRtBytes()',
    'visionBackend = new Backend.GPU()',
    '.commit()',
    'MAX_TRACE_SCAN_BYTES = 256 * 1024',
    'extractReadableCrashFrames',
    'captureRecentNativeLogcat',
    '"CompiledModel"',
    'Java_com_google',
    'getHistoricalProcessExitReasons',
    'getTraceInputStream()',
    'public void getLastCrashInfo(final PluginCall call)',
    'getCacheDir()',
    'new EmbeddingEngineConfig(',
    'new EmbeddingEngine(config)',
    'nextEngine.initialize()',
    'new Backend.CPU()',
    'new Backend.GPU()',
    'new Backend.NPU(nativeLibDir)',
    'Os.setenv("ADSP_LIBRARY_PATH"',
    'new InputData.Text(',
    'new InputData.Image(',
    'new InputData.Audio(',
    'task: search result | query: ',
    'title: none | text: ',
    'catch (Throwable t)',
    'public void loadModel(final PluginCall call)',
    'public void unloadModel(final PluginCall call)',
    'public void unload(final PluginCall call)',
    'public void embedText(final PluginCall call)',
    'public void embedImage(final PluginCall call)',
    'public void embedAudio(final PluginCall call)',
    'public void getStatus(final PluginCall call)',
  ];
  for (const snippet of requiredSnippets) {
    assert.equal(
      javaSrc.includes(snippet),
      true,
      `Expected MiLiteRtSensesPlugin.java to include: ${snippet}`,
    );
  }
  assert.equal(javaSrc.includes('java.lang.reflect'), false);
  assert.equal(javaSrc.includes('Class.forName'), false);
  assert.equal(javaSrc.includes('UniversalEmbedder'), false);
  assert.equal(javaSrc.includes('import com.google.ai.edge.litert.CompiledModel'), false);
  assert.equal(javaSrc.includes('CompiledModel.create'), false);
});

test('MiLiteRtLlmPlugin.java uses pure-Java LiteRT-LM 0.20.1 Hexagon NPU runtime, SamplerConfig, ConversationConfig, and testLlm', () => {
  const javaSrc = fs.readFileSync(
    path.resolve(process.cwd(), 'native/android/MiLiteRtLlmPlugin.java'),
    'utf8',
  );
  const requiredSnippets = [
    '@CapacitorPlugin(name = "MiLiteRtLlm")',
    'import android.system.Os;',
    'import com.google.ai.edge.litertlm.Backend;',
    'import com.google.ai.edge.litertlm.Contents;',
    'import com.google.ai.edge.litertlm.Conversation;',
    'import com.google.ai.edge.litertlm.ConversationConfig;',
    'import com.google.ai.edge.litertlm.Engine;',
    'import com.google.ai.edge.litertlm.EngineConfig;',
    'import com.google.ai.edge.litertlm.Message;',
    'import com.google.ai.edge.litertlm.SamplerConfig;',
    'Os.setenv("ADSP_LIBRARY_PATH"',
    'Os.setenv("LD_LIBRARY_PATH"',
    'libLiteRtDispatch_Qualcomm.so',
    'libQnnHtp.so',
    'libQnnSystem.so',
    'libQnnHtpV79Stub.so',
    'libQnnHtpV79Skel.so',
    'new Backend.NPU(nativeLibDir)',
    'new Backend.GPU()',
    'new Backend.CPU()',
    'new SamplerConfig(40, 0.95f, 0.8f, 0)',
    'Contents.of(',
    'extraContext.put("enable_thinking", Boolean.FALSE)',
    'public void loadModel(PluginCall call)',
    'public void generate(PluginCall call)',
    'public void testLlm(PluginCall call)',
    'public void resetConversation(PluginCall call)',
    'public void unloadModel(PluginCall call)',
    'public void getStatus(PluginCall call)',
    'handleOnDestroy()',
  ];
  for (const snippet of requiredSnippets) {
    assert.equal(
      javaSrc.includes(snippet),
      true,
      `Expected MiLiteRtLlmPlugin.java to include: ${snippet}`,
    );
  }
  assert.equal(javaSrc.includes('java.lang.reflect'), false);
});

test('MiLlamaServerPlugin.java supports downloadModel with host-scoped Bearer authToken (no cross-host redirect leak) and atomic .part verification', () => {
  const javaSrc = fs.readFileSync(
    path.resolve(process.cwd(), 'native/android/MiLlamaServerPlugin.java'),
    'utf8',
  );
  assert.equal(javaSrc.includes('public void downloadModel(PluginCall call)'), true);
  assert.equal(javaSrc.includes('call.getString("authToken"'), true);
  assert.equal(javaSrc.includes('conn.setInstanceFollowRedirects(false);'), true);
  assert.equal(javaSrc.includes('shouldSendAuthHeader(currentUrl, initialHost)'), true);
  assert.equal(javaSrc.includes('"Authorization", "Bearer " + authToken'), true);
  assert.equal(javaSrc.includes('.part'), true);
});

test('applyAndroidPatches copies all three Java plugins and patches Android files end-to-end', () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'mi-android-patch-'));
  try {
    const realLlamaSrc = path.resolve(process.cwd(), 'native/android/MiLlamaServerPlugin.java');
    const realLiteRtSrc = path.resolve(process.cwd(), 'native/android/MiLiteRtSensesPlugin.java');
    const realLiteRtLlmSrc = path.resolve(process.cwd(), 'native/android/MiLiteRtLlmPlugin.java');
    assert.equal(fs.existsSync(realLlamaSrc), true);
    assert.equal(fs.existsSync(realLiteRtSrc), true);
    assert.equal(fs.existsSync(realLiteRtLlmSrc), true);

    fs.mkdirSync(path.join(tmpRoot, 'native', 'android'), { recursive: true });
    fs.copyFileSync(
      realLlamaSrc,
      path.join(tmpRoot, 'native', 'android', 'MiLlamaServerPlugin.java'),
    );
    fs.copyFileSync(
      realLiteRtSrc,
      path.join(tmpRoot, 'native', 'android', 'MiLiteRtSensesPlugin.java'),
    );
    fs.copyFileSync(
      realLiteRtLlmSrc,
      path.join(tmpRoot, 'native', 'android', 'MiLiteRtLlmPlugin.java'),
    );

    const pkgDir = path.join(tmpRoot, 'android', 'app', 'src', 'main', 'java', 'com', 'am8531', 'mi');
    fs.mkdirSync(pkgDir, { recursive: true });
    fs.writeFileSync(
      path.join(pkgDir, 'MainActivity.java'),
      'package com.am8531.mi;\n\nimport com.getcapacitor.BridgeActivity;\n\npublic class MainActivity extends BridgeActivity {}\n',
      'utf8',
    );
    fs.writeFileSync(
      path.join(tmpRoot, 'android', 'build.gradle'),
      'buildscript {\n    repositories {\n        google()\n    }\n}\nallprojects {\n    repositories {\n        google()\n    }\n}\n',
      'utf8',
    );
    const originalSettingsGradle =
      "include ':app'\ninclude ':capacitor-cordova-android-plugins'\napply from: 'capacitor.settings.gradle'\n";
    fs.writeFileSync(
      path.join(tmpRoot, 'android', 'settings.gradle'),
      originalSettingsGradle,
      'utf8',
    );
    fs.writeFileSync(
      path.join(tmpRoot, 'android', 'app', 'build.gradle'),
      'android {\n    defaultConfig {\n        minSdkVersion 24\n    }\n}\ndependencies {\n    implementation project(":capacitor-android")\n}\n',
      'utf8',
    );
    fs.writeFileSync(
      path.join(tmpRoot, 'android', 'variables.gradle'),
      'ext {\n    minSdkVersion = 24\n}\n',
      'utf8',
    );
    fs.writeFileSync(
      path.join(tmpRoot, 'android', 'app', 'src', 'main', 'AndroidManifest.xml'),
      '<manifest><application android:allowBackup="true"></application></manifest>',
      'utf8',
    );
    fs.writeFileSync(
      path.join(tmpRoot, 'android', 'gradle.properties'),
      'org.gradle.jvmargs=-Xmx1536m\n',
      'utf8',
    );

    const first = applyAndroidPatches(tmpRoot);
    assert.deepEqual(first, {
      pluginCopied: true,
      liteRtPluginCopied: true,
      liteRtLlmPluginCopied: true,
      mainActivityPatched: true,
      rootBuildGradlePatched: true,
      appBuildGradlePatched: true,
      variablesGradlePatched: true,
      manifestPatched: true,
      gradlePropsPatched: true,
    });
    assert.equal(fs.existsSync(path.join(pkgDir, 'MiLlamaServerPlugin.java')), true);
    assert.equal(fs.existsSync(path.join(pkgDir, 'MiLiteRtSensesPlugin.java')), true);
    assert.equal(fs.existsSync(path.join(pkgDir, 'MiLiteRtLlmPlugin.java')), true);

    // android/settings.gradle must NEVER be modified (no allprojects {}, no dependencyResolutionManagement)
    const settingsAfter = fs.readFileSync(path.join(tmpRoot, 'android', 'settings.gradle'), 'utf8');
    assert.equal(settingsAfter, originalSettingsGradle);
    assert.equal(settingsAfter.includes('allprojects'), false);
    assert.equal(settingsAfter.includes('dependencyResolutionManagement'), false);

    // android/app/build.gradle must include BOTH pickFirsts for libc++_shared.so and useLegacyPackaging = true
    const appGradleAfter = fs.readFileSync(
      path.join(tmpRoot, 'android', 'app', 'build.gradle'),
      'utf8',
    );
    assert.equal(appGradleAfter.includes('pickFirsts.add("**/libc++_shared.so")'), true);
    assert.equal(appGradleAfter.includes('useLegacyPackaging = true'), true);

    const manifestAfter = fs.readFileSync(
      path.join(tmpRoot, 'android', 'app', 'src', 'main', 'AndroidManifest.xml'),
      'utf8',
    );
    assert.equal(manifestAfter.includes('android:extractNativeLibs="true"'), true);
    assert.equal(manifestAfter.includes('android:name="libOpenCL.so"'), true);
    assert.equal(manifestAfter.includes('android:name="libOpenCL-car.so"'), true);
    assert.equal(manifestAfter.includes('android:name="libOpenCL-pixel.so"'), true);
    assert.equal(manifestAfter.includes('android:name="libvndksupport.so"'), true);
    assert.equal(manifestAfter.includes('android:name="libcdsprpc.so"'), true);

    // Second run is a clean no-op
    const second = applyAndroidPatches(tmpRoot);
    assert.deepEqual(second, {
      pluginCopied: false,
      liteRtPluginCopied: false,
      liteRtLlmPluginCopied: false,
      mainActivityPatched: false,
      rootBuildGradlePatched: false,
      appBuildGradlePatched: false,
      variablesGradlePatched: false,
      manifestPatched: false,
      gradlePropsPatched: false,
    });
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test('ensureLargeHeapInManifest and ensureOpenClNativeLibsInManifest add largeHeap, extractNativeLibs, OpenCL variants, and libcdsprpc.so once', () => {
  const manifest = `<manifest>\n    <application\n        android:allowBackup="true">\n    </application>\n</manifest>`;
  const patched = ensureLargeHeapInManifest(manifest);
  assert.equal(patched.includes('android:largeHeap="true"'), true);
  assert.equal(patched.includes('android:extractNativeLibs="true"'), true);
  for (const lib of [
    'libOpenCL.so',
    'libOpenCL-car.so',
    'libOpenCL-pixel.so',
    'libvndksupport.so',
    'libcdsprpc.so',
  ]) {
    assert.equal(
      patched.includes(`<uses-native-library android:name="${lib}" android:required="false" />`),
      true,
      `Expected manifest to include ${lib}`,
    );
  }
  assert.equal(ensureLargeHeapInManifest(patched), patched);
  assert.equal(ensureOpenClNativeLibsInManifest(patched), patched);
});

test('ensureGradleHeapSize updates or appends org.gradle.jvmargs', () => {
  const existing = 'org.gradle.jvmargs=-Xmx1536m\nandroid.useAndroidX=true\n';
  const updated = ensureGradleHeapSize(existing);
  assert.equal(
    updated.includes('org.gradle.jvmargs=-Xmx4096m -XX:MaxMetaspaceSize=1024m'),
    true,
  );
  assert.equal(updated.includes('-Xmx1536m'), false);

  const appended = ensureGradleHeapSize('android.useAndroidX=true\n');
  assert.equal(
    appended.includes('org.gradle.jvmargs=-Xmx4096m -XX:MaxMetaspaceSize=1024m'),
    true,
  );
});
