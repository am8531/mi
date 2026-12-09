import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import type { NeuralExpressionChannels } from '../types';
import {
  renderComicFaceCanvas,
  resolveComicEyeMode,
  resolveMouthViseme,
  resolveRestingMouthMode,
} from './miFaceRenderer';

const BASE_EXPR: NeuralExpressionChannels = {
  eyelidDroop: 0.25,
  eyeSquintHappy: 0,
  browTilt: 0,
  mouthCurve: 0,
  mouthOpen: 0,
  blushIntensity: 0.25,
  blinkRateScale: 1,
};

function createMockCanvasContext() {
  const ops: string[] = [];
  const checkFinite = (nums: number[]) => {
    for (const n of nums) {
      assert.ok(Number.isFinite(n), `Expected finite canvas coordinate, got ${n}`);
    }
  };
  const ctx = {
    canvas: { width: 512, height: 512 },
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    lineCap: 'butt',
    lineJoin: 'miter',
    globalCompositeOperation: 'source-over',
    clearRect: (...a: number[]) => {
      checkFinite(a);
      ops.push('clearRect');
    },
    save: () => ops.push('save'),
    restore: () => ops.push('restore'),
    translate: (x: number, y: number) => checkFinite([x, y]),
    rotate: (r: number) => checkFinite([r]),
    beginPath: () => ops.push('beginPath'),
    closePath: () => ops.push('closePath'),
    moveTo: (x: number, y: number) => checkFinite([x, y]),
    lineTo: (x: number, y: number) => checkFinite([x, y]),
    quadraticCurveTo: (...a: number[]) => checkFinite(a),
    arc: (...a: number[]) => checkFinite(a),
    ellipse: (...a: number[]) => checkFinite(a),
    fillRect: (...a: number[]) => checkFinite(a),
    fill: () => ops.push('fill'),
    stroke: () => ops.push('stroke'),
    createRadialGradient: (...a: number[]) => {
      checkFinite(a);
      return { addColorStop: () => {} };
    },
  };
  return { ctx: ctx as unknown as CanvasRenderingContext2D, ops };
}

describe('miFaceRenderer pure comic expression & lip-sync logic', () => {
  it('maps speech characters to crisp 4-viseme comic lip-sync shapes', () => {
    assert.equal(resolveMouthViseme('', 0), 'closed');
    assert.equal(resolveMouthViseme(' ', 1), 'closed');
    assert.equal(resolveMouthViseme('.', 2), 'closed');
    assert.equal(resolveMouthViseme('!', 3), 'closed');
    assert.equal(resolveMouthViseme('m', 1), 'closed');
    assert.equal(resolveMouthViseme('b', 2), 'closed');
    assert.equal(resolveMouthViseme('p', 3), 'closed');
    assert.equal(resolveMouthViseme('a', 1), 'open_D');
    assert.equal(resolveMouthViseme('E', 2), 'open_D');
    assert.equal(resolveMouthViseme('i', 3), 'open_D');
    assert.equal(resolveMouthViseme('o', 1), 'small_o');
    assert.equal(resolveMouthViseme('u', 2), 'small_o');
    assert.equal(resolveMouthViseme('w', 3), 'small_o');
    assert.equal(resolveMouthViseme('t', 1), 'half_open');
    assert.equal(resolveMouthViseme('k', 4), 'small_o');
  });

  it('resolves all 6 iconic comic eye archetypes from mood, MoE emotion, and channels', () => {
    assert.equal(resolveComicEyeMode('neutral', 'curious', BASE_EXPR), 'neutral');
    assert.equal(resolveComicEyeMode('happy', 'happy', BASE_EXPR), 'happy_arcs');
    assert.equal(resolveComicEyeMode('neutral', 'joyful_giddy', BASE_EXPR), 'happy_arcs');
    assert.equal(resolveComicEyeMode('neutral', 'tender', BASE_EXPR), 'happy_arcs');
    assert.equal(
      resolveComicEyeMode('neutral', 'curious', { ...BASE_EXPR, eyeSquintHappy: 0.72 }),
      'happy_arcs',
    );
    assert.equal(resolveComicEyeMode('annoyed', 'pouty', BASE_EXPR), 'annoyed');
    assert.equal(resolveComicEyeMode('neutral', 'sulky', BASE_EXPR), 'annoyed');
    assert.equal(
      resolveComicEyeMode('neutral', 'curious', { ...BASE_EXPR, browTilt: 0.6 }),
      'annoyed',
    );
    assert.equal(resolveComicEyeMode('sad', 'sad', BASE_EXPR), 'sad');
    assert.equal(resolveComicEyeMode('neutral', 'lonely', BASE_EXPR), 'sad');
    assert.equal(resolveComicEyeMode('neutral', 'wistful', BASE_EXPR), 'sad');
    assert.equal(resolveComicEyeMode('surprised', 'startled', BASE_EXPR), 'surprised');
    assert.equal(resolveComicEyeMode('neutral', 'awe_struck', BASE_EXPR), 'surprised');
    assert.equal(resolveComicEyeMode('sleepy', 'sleepy_drowsy', BASE_EXPR), 'sleepy');
    assert.equal(resolveComicEyeMode('neutral', 'curious', BASE_EXPR, true), 'sleepy');
  });

  it('resolves resting comic mouth silhouettes cleanly', () => {
    assert.equal(resolveRestingMouthMode('neutral', 'curious', BASE_EXPR, 0.2), 'dash');
    assert.equal(resolveRestingMouthMode('happy', 'happy', BASE_EXPR, 0.2), 'smile');
    assert.equal(resolveRestingMouthMode('sad', 'lonely', BASE_EXPR, 0.2), 'pout');
    assert.equal(resolveRestingMouthMode('annoyed', 'pouty', BASE_EXPR, 0.2), 'pout');
    assert.equal(resolveRestingMouthMode('smug', 'mischievous', BASE_EXPR, 0.7), 'smirk');
    assert.equal(resolveRestingMouthMode('surprised', 'startled', BASE_EXPR, 0.2), 'open_awe');
  });

  it('renders every eye archetype, blink, and speaking viseme without NaN coordinates', () => {
    const cases = [
      { mood: 'neutral' as const, dominantEmotion: 'curious' as const, isTypingSpeech: false, speechChar: '', blinkAmount: 0 },
      { mood: 'neutral' as const, dominantEmotion: 'curious' as const, isTypingSpeech: false, speechChar: '', blinkAmount: 1 },
      { mood: 'happy' as const, dominantEmotion: 'joyful_giddy' as const, isTypingSpeech: true, speechChar: 'a', blinkAmount: 0 },
      { mood: 'annoyed' as const, dominantEmotion: 'pouty' as const, isTypingSpeech: true, speechChar: 'o', blinkAmount: 0 },
      { mood: 'sad' as const, dominantEmotion: 'lonely' as const, isTypingSpeech: true, speechChar: 't', blinkAmount: 0 },
      { mood: 'surprised' as const, dominantEmotion: 'startled' as const, isTypingSpeech: true, speechChar: 'm', blinkAmount: 0 },
      { mood: 'sleepy' as const, dominantEmotion: 'sleepy_drowsy' as const, isTypingSpeech: false, speechChar: '', blinkAmount: 0 },
    ];

    for (let i = 0; i < cases.length; i++) {
      const c = cases[i];
      const { ctx, ops } = createMockCanvasContext();
      const result = renderComicFaceCanvas(ctx, {
        mood: c.mood,
        dominantEmotion: c.dominantEmotion,
        blinkAmount: c.blinkAmount,
        gazeX: 0.4,
        gazeY: -0.2,
        isTypingSpeech: c.isTypingSpeech,
        speechChar: c.speechChar,
        speechCharIndex: i + 1,
        expr: BASE_EXPR,
        mischiefLevel: 0.3,
        isNapping: false,
      });
      assert.ok(ops.includes('clearRect'));
      assert.ok(ops.includes('stroke'));
      if (c.isTypingSpeech) {
        assert.ok(result.viseme !== null);
      } else {
        assert.equal(result.viseme, null);
      }
    }
  });
});
