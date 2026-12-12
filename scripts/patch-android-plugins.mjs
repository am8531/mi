import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

/**
 * Patches `MainActivity.java` so Capacitor registers `MiLlamaServerPlugin.class`
 * right BEFORE `super.onCreate(savedInstanceState);`.
 * Idempotent: running multiple times produces the exact same output.
 */
export function patchMainActivityForMiLlamaServer(javaContent) {
  if (javaContent.includes('registerPlugin(MiLlamaServerPlugin.class)')) {
    return javaContent;
  }

  let next = javaContent;

  // Ensure android.os.Bundle import exists when injecting onCreate override
  if (!next.includes('import android.os.Bundle;')) {
    next = next.replace(
      /(package\s+[\w.]+;\s*\n)/,
      '$1\nimport android.os.Bundle;\n',
    );
  }

  // Case 1: MainActivity already overrides onCreate -> insert registerPlugin right BEFORE super.onCreate(...)
  if (/super\.onCreate\s*\(\s*savedInstanceState\s*\)\s*;/.test(next)) {
    return next.replace(
      /([ \t]*)super\.onCreate\s*\(\s*savedInstanceState\s*\)\s*;/,
      '$1registerPlugin(MiLlamaServerPlugin.class);\n$1super.onCreate(savedInstanceState);',
    );
  }

  // Case 2: Standard Capacitor MainActivity (`public class MainActivity extends BridgeActivity {}`)
  const classBodyPattern = /(public\s+class\s+MainActivity\s+extends\s+BridgeActivity\s*\{)([\s\S]*?)(\}\s*)$/;
  if (classBodyPattern.test(next)) {
    return next.replace(
      classBodyPattern,
      `$1\n    @Override\n    public void onCreate(Bundle savedInstanceState) {\n        registerPlugin(MiLlamaServerPlugin.class);\n        super.onCreate(savedInstanceState);\n    }\n$2$3`,
    );
  }

  return next;
}

/**
 * Adds `android:largeHeap="true"` to `<application ...>` in AndroidManifest.xml
 * so native GGUF sidecars + WebView + Three.js WebGL have ample memory headroom on Android.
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
    pluginCopied: false,
    mainActivityPatched: false,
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

  // 1. Copy native/android/MiLlamaServerPlugin.java into android/app/src/main/java/com/am8531/mi/
  const pluginSrcPath = path.join(rootDir, 'native', 'android', 'MiLlamaServerPlugin.java');
  const pluginDestPath = path.join(androidJavaPkgDir, 'MiLlamaServerPlugin.java');
  if (fs.existsSync(pluginSrcPath) && fs.existsSync(path.join(rootDir, 'android'))) {
    fs.mkdirSync(androidJavaPkgDir, { recursive: true });
    const srcContent = fs.readFileSync(pluginSrcPath, 'utf8');
    const destContent = fs.existsSync(pluginDestPath)
      ? fs.readFileSync(pluginDestPath, 'utf8')
      : null;
    if (destContent !== srcContent) {
      fs.writeFileSync(pluginDestPath, srcContent, 'utf8');
      results.pluginCopied = true;
    }
  }

  // 2. Patch MainActivity.java to call registerPlugin(MiLlamaServerPlugin.class) BEFORE super.onCreate
  const mainActivityPath = path.join(androidJavaPkgDir, 'MainActivity.java');
  if (fs.existsSync(mainActivityPath)) {
    const orig = fs.readFileSync(mainActivityPath, 'utf8');
    const patched = patchMainActivityForMiLlamaServer(orig);
    if (patched !== orig) {
      fs.writeFileSync(mainActivityPath, patched, 'utf8');
      results.mainActivityPatched = true;
    }
  }

  // 3. Patch android/app/src/main/AndroidManifest.xml (if android/ has been generated)
  const manifestPath = path.join(rootDir, 'android', 'app', 'src', 'main', 'AndroidManifest.xml');
  if (fs.existsSync(manifestPath)) {
    const orig = fs.readFileSync(manifestPath, 'utf8');
    const patched = ensureLargeHeapInManifest(orig);
    if (patched !== orig) {
      fs.writeFileSync(manifestPath, patched, 'utf8');
      results.manifestPatched = true;
    }
  }

  // 4. Patch android/gradle.properties heap size (if android/ has been generated)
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
