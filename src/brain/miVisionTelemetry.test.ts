import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  flipRgbaRowsVertically,
  projectBoxToCanvas224,
} from './miFirstPersonVision';
import {
  buildGroundedStatusPill,
  miMindStream,
  type GroundedPillInput,
} from './miMindStream';
import {
  buildBackendFallbackChain,
  formatBackendLabel,
  formatRuntimeLogLine,
  type HardwareProbeReport,
} from './onnxSenses';

function makeBasePillInput(overrides: Partial<GroundedPillInput> = {}): GroundedPillInput {
  return {
    isThinking: false,
    isDrawing: false,
    isWindingCarousel: false,
    isSwingingNet: false,
    carouselSpinning: false,
    carouselTimeLeftSec: 0,
    isSitting: false,
    isWalking: false,
    isNapping: false,
    heldProp: 'none',
    butterflyPerchOnMi: 'none',
    hasCaughtButterfly: false,
    caughtButterflyGrey: 0,
    mood: 'neutral',
    primaryFocus: null,
    topClip: null,
    perceivedObjects: [],
    recentTaughtLabel: null,
    ...overrides,
  };
}

describe('First-person vision vertical Y-flip & 3D->2D projection', () => {
  it('flips RGBA rows bottom-to-top to top-to-bottom losslessly without corrupting RGB', () => {
    // 2x3 image (width=2, height=3)
    // Bottom row (row 0 in WebGL): red pixels
    // Middle row (row 1): green pixels
    // Top row (row 2 in WebGL): blue pixels
    const src = new Uint8Array([
      255, 0, 0, 255, 250, 10, 5, 255, // y=0 (bottom)
      0, 255, 0, 255, 10, 240, 20, 255, // y=1 (middle)
      0, 0, 255, 255, 5, 15, 250, 255, // y=2 (top)
    ]);

    const flipped = flipRgbaRowsVertically(src, 2, 3);
    assert.equal(flipped.length, src.length);
    // Top row of output should be blue row from src y=2
    assert.deepEqual(Array.from(flipped.slice(0, 8)), [0, 0, 255, 255, 5, 15, 250, 255]);
    // Middle row unchanged
    assert.deepEqual(Array.from(flipped.slice(8, 16)), [0, 255, 0, 255, 10, 240, 20, 255]);
    // Bottom row of output should be red row from src y=0
    assert.deepEqual(Array.from(flipped.slice(16, 24)), [255, 0, 0, 255, 250, 10, 5, 255]);

    // Target buffer reuse should return the exact same Uint8ClampedArray instance
    const reusable = new Uint8ClampedArray(src.length);
    const out2 = flipRgbaRowsVertically(src, 2, 3, reusable);
    assert.equal(out2, reusable);
    assert.deepEqual(Array.from(out2), Array.from(flipped));
  });

  it('projects centered NDC corners into a valid clamped 224x224 bounding box', () => {
    const res = projectBoxToCanvas224([
      { x: -0.5, y: -0.5, z: 0.2, inFront: true },
      { x: 0.5, y: 0.5, z: 0.2, inFront: true },
    ]);
    assert.equal(res.inView, true);
    assert.equal(res.rect.x, 56);
    assert.equal(res.rect.y, 56);
    assert.equal(res.rect.w, 112);
    assert.equal(res.rect.h, 112);
    assert.equal(res.rect.cx, 112);
    assert.equal(res.rect.cy, 112);
  });

  it('rejects objects strictly behind Mi or outside the camera frustum', () => {
    const behind = projectBoxToCanvas224([
      { x: 0, y: 0, z: 1.5, inFront: false },
      { x: 0.2, y: 0.2, z: 1.8, inFront: false },
    ]);
    assert.equal(behind.inView, false);

    const offRight = projectBoxToCanvas224([
      { x: 1.4, y: 0, z: 0.2, inFront: true },
      { x: 1.8, y: 0.3, z: 0.2, inFront: true },
    ]);
    assert.equal(offRight.inView, false);
  });
});

describe('Dual WebGPU + WebNN backend fallback chain', () => {
  const fullHw: Pick<HardwareProbeReport, 'webgpu' | 'webnn'> = {
    webgpu: {
      available: true,
      vendor: 'qualcomm',
      architecture: 'adreno',
      device: 'Adreno 830',
      description: 'Adreno 830',
      adapterName: 'Adreno 830',
      isFallbackAdapter: false,
      shaderF16: true,
      error: null,
    },
    webnn: {
      supported: true,
      npu: { available: true, error: null },
      gpu: { available: true, error: null },
      cpu: { available: true, error: null },
      androidLiteRtNote: false,
    },
  };

  const wasmOnlyHw: Pick<HardwareProbeReport, 'webgpu' | 'webnn'> = {
    webgpu: { ...fullHw.webgpu, available: false },
    webnn: {
      supported: false,
      npu: { available: false, error: 'unavailable' },
      gpu: { available: false, error: 'unavailable' },
      cpu: { available: false, error: 'unavailable' },
      androidLiteRtNote: true,
    },
  };

  it('returns exact canonical fallback orders for all 6 preferences', () => {
    assert.deepEqual(buildBackendFallbackChain('auto'), ['webgpu', 'webnn-gpu', 'wasm']);
    assert.deepEqual(buildBackendFallbackChain('experimental_webnn'), [
      'webnn-npu',
      'webnn-gpu',
      'webgpu',
      'wasm',
    ]);
    assert.deepEqual(buildBackendFallbackChain('webgpu'), ['webgpu']);
    assert.deepEqual(buildBackendFallbackChain('webnn_npu'), [
      'webnn-npu',
      'webnn-gpu',
      'webgpu',
      'wasm',
    ]);
    assert.deepEqual(buildBackendFallbackChain('webnn_gpu'), [
      'webnn-gpu',
      'webgpu',
      'wasm',
    ]);
    assert.deepEqual(buildBackendFallbackChain('wasm'), ['wasm']);
  });

  it('filters unavailable hardware cleanly while keeping wasm fallback unless webgpu-only is forced', () => {
    assert.deepEqual(buildBackendFallbackChain('experimental_webnn', fullHw), [
      'webnn-npu',
      'webnn-gpu',
      'webgpu',
      'wasm',
    ]);
    assert.deepEqual(buildBackendFallbackChain('experimental_webnn', wasmOnlyHw), ['wasm']);
    assert.deepEqual(buildBackendFallbackChain('auto', wasmOnlyHw), ['wasm']);
    assert.deepEqual(buildBackendFallbackChain('webgpu', wasmOnlyHw), []);
    assert.equal(formatBackendLabel('webnn-npu'), 'WebNN-NPU');
    assert.match(
      formatRuntimeLogLine({
        id: 1,
        ts: Date.UTC(2026, 0, 1, 9, 5, 3),
        level: 'ok',
        category: 'HW',
        message: 'Probe ok',
      }),
      /\[\d{2}:\d{2}:\d{2}\] \[HW\] Probe ok/,
    );
  });
});

describe('Grounded Top-Right Thought Pill & Mind Stream bounds', () => {
  it('produces grounded micro-thoughts and never emits vague filler copy', () => {
    const carousel = buildGroundedStatusPill(
      makeBasePillInput({ carouselSpinning: true, carouselTimeLeftSec: 18 }),
    );
    assert.equal(carousel.category, 'Listening');
    assert.match(carousel.detail, /18s left/);

    const perch = buildGroundedStatusPill(
      makeBasePillInput({ butterflyPerchOnMi: 'hat' }),
    );
    assert.equal(perch.category, 'Watching');
    assert.match(perch.detail, /beret/i);

    const nicknamed = buildGroundedStatusPill(
      makeBasePillInput({
        primaryFocus: {
          objectId: 'prop_gazebo',
          label: 'Cozy Dome',
          canonicalName: 'Paper Gazebo',
          taughtNickname: 'Cozy Dome',
          category: 'landmark',
          worldPos: [3, 1, -2],
          distance: 2.4,
          relativeDir: 'ahead',
          liveState: 'quiet',
          saliencePct: 84,
          isTaught: true,
        },
      }),
    );
    assert.equal(nicknamed.category, 'Thinking');
    assert.match(nicknamed.detail, /Cozy Dome/);
    assert.match(nicknamed.detail, /2\.4m/);

    const drawing = buildGroundedStatusPill(
      makeBasePillInput({
        primaryFocus: {
          objectId: 'drawing_1',
          label: 'Star Cat',
          canonicalName: 'Star Cat',
          taughtNickname: 'Star Cat',
          category: 'drawing',
          worldPos: [1, 0.4, 1],
          distance: 1.2,
          relativeDir: 'to my left',
          liveState: 'taught sketch',
          saliencePct: 91,
          isTaught: true,
        },
      }),
    );
    assert.equal(drawing.category, 'Remembering');
    assert.match(drawing.detail, /Star Cat/);

    for (const pill of [carousel, perch, nicknamed, drawing]) {
      assert.doesNotMatch(pill.detail, /Enjoying the paper world/i);
      assert.doesNotMatch(pill.detail, /Wandering around/i);
    }
  });

  it('caps thought stream at 40 entries and mood trail at 12 points', () => {
    miMindStream.clearThoughts();
    for (let i = 0; i < 55; i++) {
      miMindStream.pushThought('SEE', `Spotted paper landmark #${i}`);
    }
    const snap = miMindStream.getSnapshot();
    assert.equal(snap.thoughts.length, 40);
    assert.equal(snap.thoughts[snap.thoughts.length - 1].text, 'Spotted paper landmark #54');

    for (let i = 0; i < 20; i++) {
      miMindStream.recordMoodPoint(-0.8 + i * 0.08, 0.1 + i * 0.04);
    }
    const snap2 = miMindStream.getSnapshot();
    assert.ok(snap2.moodTrail.length <= 12);
    assert.ok(snap2.moodTrail.length >= 10);
  });
});
