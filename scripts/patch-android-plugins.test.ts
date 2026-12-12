import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  patchLlamaCppBuildGradle,
  ensureLargeHeapInManifest,
  ensureGradleHeapSize,
} from './patch-android-plugins.mjs';

test('patchLlamaCppBuildGradle removes broken externalNativeBuild ndkVersion block and adds jniLibs', () => {
  const sample = `android {
    namespace "ai.annadata.plugin.capacitor"
    defaultConfig {
        ndk {
            abiFilters 'arm64-v8a'
        }
    }

    externalNativeBuild {
        cmake {
            path "src/main/CMakeLists.txt"
            version "3.22.1"
            ndkVersion "29.0.13113456"
        }
    }

    buildTypes {
        release {
            proguardFiles getDefaultProguardFile('proguard-android.txt'), 'proguard-rules.pro'
        }
    }

    sourceSets {
        main {
            java {
                srcDirs = ['src/main/java']
            }
        }
    }
}`;

  const patched = patchLlamaCppBuildGradle(sample);
  assert.equal(patched.includes('externalNativeBuild'), false);
  assert.equal(patched.includes('29.0.13113456'), false);
  assert.equal(patched.includes("getDefaultProguardFile('proguard-android-optimize.txt')"), true);
  assert.equal(patched.includes("srcDirs = ['src/main/jniLibs']"), true);

  // Idempotent on second run
  const patchedTwice = patchLlamaCppBuildGradle(patched);
  assert.equal(patchedTwice, patched);
});

test('patchLlamaCppBuildGradle cleanly handles the real installed llama-cpp-pro build.gradle', () => {
  const realPath = path.resolve(process.cwd(), 'node_modules/llama-cpp-pro/android/build.gradle');
  assert.equal(fs.existsSync(realPath), true);
  const raw = fs.readFileSync(realPath, 'utf8');
  const patched = patchLlamaCppBuildGradle(raw);

  assert.equal(patched.includes('externalNativeBuild'), false);
  assert.equal(patched.includes('ndkVersion'), false);
  assert.equal(patched.includes("srcDirs = ['src/main/jniLibs']"), true);

  // Balanced braces check to ensure valid Groovy structure
  const openCount = (patched.match(/\{/g) || []).length;
  const closeCount = (patched.match(/\}/g) || []).length;
  assert.equal(openCount, closeCount);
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
