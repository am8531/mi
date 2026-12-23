# Permanent Workspace Rules

Follow these permanent rules when working in this repository:

## Protected Native Android & CI Files
- **DO NOT modify** `native/android/MiLiteRtLlmPlugin.java`, `native/android/MiLiteRtSensesPlugin.java`, `native/android/MiLlamaServerPlugin.java`, `scripts/patch-android-plugins.mjs`, or `.github/workflows/build-apk.yml` unless explicitly asked.

## Android AI Runtime & Native Build Pins
- Keep `litertlm-android:0.20.1`, `qnn-runtime:2.52.0`, and `litert-npu-runtime-qualcomm:2.4.1` with `transitive = false`.
- Never add a standalone `com.google.ai.edge.litert:litert` dependency.
- Keep `llama.cpp` on `-DANDROID_STL=c++_static`.

## Three.js / React Three Fiber Performance
- Keep Three.js / React Three Fiber animations at 60 FPS with zero per-frame allocations (`new THREE.Vector3`, `Matrix4`, etc.) inside `useFrame`.

## Reversibility
- Always make every change fully reversible: before any edits, create a git backup branch or checkpoint of the current state, and never delete or overwrite work without a way to restore it.

## Required Verification
- Always run `npx tsc --noEmit` and relevant unit tests after edits before finishing.
