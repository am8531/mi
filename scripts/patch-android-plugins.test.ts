import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  applyAndroidPatches,
  ensureGradleHeapSize,
  ensureLargeHeapInManifest,
  ensureMinSdkVersionInVariables,
  patchAppBuildGradleForLiteRt,
  patchMainActivityForMiLlamaServer,
} from './patch-android-plugins.mjs';

test('patchMainActivityForMiLlamaServer injects BOTH MiLlamaServerPlugin and MiLiteRtSensesPlugin BEFORE super.onCreate on default Capacitor MainActivity', () => {
  const defaultMainActivity = `package com.am8531.mi;

import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {}
`;

  const patched = patchMainActivityForMiLlamaServer(defaultMainActivity);
  assert.equal(patched.includes('import android.os.Bundle;'), true);
  assert.equal(patched.includes('registerPlugin(MiLlamaServerPlugin.class);'), true);
  assert.equal(patched.includes('registerPlugin(MiLiteRtSensesPlugin.class);'), true);
  const superIdx = patched.indexOf('super.onCreate(savedInstanceState);');
  assert.ok(patched.indexOf('registerPlugin(MiLlamaServerPlugin.class);') < superIdx);
  assert.ok(patched.indexOf('registerPlugin(MiLiteRtSensesPlugin.class);') < superIdx);

  // Idempotent on second run
  assert.equal(patchMainActivityForMiLlamaServer(patched), patched);
});

test('patchMainActivityForMiLlamaServer injects missing MiLiteRtSensesPlugin BEFORE existing super.onCreate', () => {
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
  const superIdx = patched.indexOf('super.onCreate(savedInstanceState);');
  assert.ok(llamaIdx > 0 && liteRtIdx > 0 && superIdx > llamaIdx && superIdx > liteRtIdx);
  assert.equal(patchMainActivityForMiLlamaServer(patched), patched);
});

test('patchAppBuildGradleForLiteRt injects MediaPipe tasks-retrieval dependency and preserves jniLibs packaging idempotently', () => {
  const baseGradle = `apply plugin: 'com.android.application'

android {
    namespace "com.am8531.mi"
}

dependencies {
    implementation "androidx.appcompat:appcompat:$androidxAppCompatVersion"
}
`;

  const patched = patchAppBuildGradleForLiteRt(baseGradle);
  assert.equal(
    patched.includes('implementation("com.google.mediapipe:tasks-retrieval:latest.release")'),
    true,
  );
  assert.equal(patched.includes('pickFirsts.add("**/libc++_shared.so")'), true);
  assert.equal(patched.includes('useLegacyPackaging = true'), true);
  assert.equal(patchAppBuildGradleForLiteRt(patched), patched);
});

test('ensureMinSdkVersionInVariables raises minSdkVersion below 28 and preserves >= 28', () => {
  const v24 = 'ext {\n    minSdkVersion = 24\n    compileSdkVersion = 35\n}\n';
  assert.equal(ensureMinSdkVersionInVariables(v24, 28).includes('minSdkVersion = 28'), true);

  const v30 = 'ext {\n    minSdkVersion = 30\n}\n';
  assert.equal(ensureMinSdkVersionInVariables(v30, 28), v30);
});

test('applyAndroidPatches copies both Java plugins and patches Android files end-to-end', () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'mi-android-patch-'));
  try {
    const realLlamaSrc = path.resolve(process.cwd(), 'native/android/MiLlamaServerPlugin.java');
    const realLiteRtSrc = path.resolve(process.cwd(), 'native/android/MiLiteRtSensesPlugin.java');
    assert.equal(fs.existsSync(realLlamaSrc), true);
    assert.equal(fs.existsSync(realLiteRtSrc), true);

    fs.mkdirSync(path.join(tmpRoot, 'native', 'android'), { recursive: true });
    fs.copyFileSync(
      realLlamaSrc,
      path.join(tmpRoot, 'native', 'android', 'MiLlamaServerPlugin.java'),
    );
    fs.copyFileSync(
      realLiteRtSrc,
      path.join(tmpRoot, 'native', 'android', 'MiLiteRtSensesPlugin.java'),
    );

    const pkgDir = path.join(tmpRoot, 'android', 'app', 'src', 'main', 'java', 'com', 'am8531', 'mi');
    fs.mkdirSync(pkgDir, { recursive: true });
    fs.writeFileSync(
      path.join(pkgDir, 'MainActivity.java'),
      'package com.am8531.mi;\n\nimport com.getcapacitor.BridgeActivity;\n\npublic class MainActivity extends BridgeActivity {}\n',
      'utf8',
    );
    fs.writeFileSync(
      path.join(tmpRoot, 'android', 'app', 'build.gradle'),
      'dependencies {\n    implementation project(":capacitor-android")\n}\n',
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
      mainActivityPatched: true,
      appBuildGradlePatched: true,
      variablesGradlePatched: true,
      manifestPatched: true,
      gradlePropsPatched: true,
    });
    assert.equal(fs.existsSync(path.join(pkgDir, 'MiLlamaServerPlugin.java')), true);
    assert.equal(fs.existsSync(path.join(pkgDir, 'MiLiteRtSensesPlugin.java')), true);

    // Second run is a clean no-op
    const second = applyAndroidPatches(tmpRoot);
    assert.deepEqual(second, {
      pluginCopied: false,
      liteRtPluginCopied: false,
      mainActivityPatched: false,
      appBuildGradlePatched: false,
      variablesGradlePatched: false,
      manifestPatched: false,
      gradlePropsPatched: false,
    });
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test('ensureLargeHeapInManifest adds android:largeHeap once', () => {
  const manifest = `<manifest>\n    <application\n        android:allowBackup="true">\n    </application>\n</manifest>`;
  const patched = ensureLargeHeapInManifest(manifest);
  assert.equal(patched.includes('android:largeHeap="true"'), true);
  assert.equal(ensureLargeHeapInManifest(patched), patched);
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
