import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  applyAndroidPatches,
  ensureGradleHeapSize,
  ensureLargeHeapInManifest,
  patchMainActivityForMiLlamaServer,
} from './patch-android-plugins.mjs';

test('patchMainActivityForMiLlamaServer injects registerPlugin BEFORE super.onCreate on default Capacitor MainActivity', () => {
  const defaultMainActivity = `package com.am8531.mi;

import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {}
`;

  const patched = patchMainActivityForMiLlamaServer(defaultMainActivity);
  assert.equal(patched.includes('import android.os.Bundle;'), true);
  assert.equal(patched.includes('registerPlugin(MiLlamaServerPlugin.class);'), true);
  assert.equal(
    patched.indexOf('registerPlugin(MiLlamaServerPlugin.class);') <
      patched.indexOf('super.onCreate(savedInstanceState);'),
    true,
  );

  // Idempotent on second run
  assert.equal(patchMainActivityForMiLlamaServer(patched), patched);
});

test('patchMainActivityForMiLlamaServer injects registerPlugin BEFORE existing super.onCreate', () => {
  const existingOnCreate = `package com.am8531.mi;

import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
    }
}
`;

  const patched = patchMainActivityForMiLlamaServer(existingOnCreate);
  const regIdx = patched.indexOf('registerPlugin(MiLlamaServerPlugin.class);');
  const superIdx = patched.indexOf('super.onCreate(savedInstanceState);');
  assert.ok(regIdx > 0 && superIdx > regIdx);
  assert.equal(patchMainActivityForMiLlamaServer(patched), patched);
});

test('applyAndroidPatches copies MiLlamaServerPlugin.java and patches Android files end-to-end', () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'mi-android-patch-'));
  try {
    const realPluginSrc = path.resolve(process.cwd(), 'native/android/MiLlamaServerPlugin.java');
    assert.equal(fs.existsSync(realPluginSrc), true);

    fs.mkdirSync(path.join(tmpRoot, 'native', 'android'), { recursive: true });
    fs.copyFileSync(
      realPluginSrc,
      path.join(tmpRoot, 'native', 'android', 'MiLlamaServerPlugin.java'),
    );

    const pkgDir = path.join(tmpRoot, 'android', 'app', 'src', 'main', 'java', 'com', 'am8531', 'mi');
    fs.mkdirSync(pkgDir, { recursive: true });
    fs.writeFileSync(
      path.join(pkgDir, 'MainActivity.java'),
      'package com.am8531.mi;\n\nimport com.getcapacitor.BridgeActivity;\n\npublic class MainActivity extends BridgeActivity {}\n',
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
      mainActivityPatched: true,
      manifestPatched: true,
      gradlePropsPatched: true,
    });
    assert.equal(fs.existsSync(path.join(pkgDir, 'MiLlamaServerPlugin.java')), true);

    // Second run is a clean no-op
    const second = applyAndroidPatches(tmpRoot);
    assert.deepEqual(second, {
      pluginCopied: false,
      mainActivityPatched: false,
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
