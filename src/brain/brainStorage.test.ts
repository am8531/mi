import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeTensorMapChecksum,
  createDenseTierRecord,
  DENSE_TIER_STORAGE_KEYS,
  validateDenseTierRecord,
  type DenseTierMeta,
} from './brainStorage';

const SAMPLE_META: DenseTierMeta = {
  trainSteps: 12,
  lastLoss: 0.042,
  frozenLayers: [],
};

test('DENSE_TIER_STORAGE_KEYS defines all 4 independent per-tier IndexedDB keys', () => {
  assert.deepEqual(DENSE_TIER_STORAGE_KEYS, {
    A: 'weights_tier_A',
    B1: 'weights_tier_B1',
    B2: 'weights_tier_B2',
    B3: 'weights_tier_B3',
  });
});

test('createDenseTierRecord + validateDenseTierRecord roundtrips valid tensor maps cleanly', () => {
  const tensors = {
    w1: new Float32Array([0.25, -0.5, 1.125, 0.0]),
    b1: new Float32Array([0.1, -0.2]),
  };
  const record = createDenseTierRecord('B2', tensors, SAMPLE_META, 123456);
  const sig = computeTensorMapChecksum(tensors);
  assert.equal(record.tier, 'B2');
  assert.equal(record.tensorCount, 2);
  assert.equal(record.totalElements, 6);
  assert.equal(record.checksum, sig.checksum);
  const validated = validateDenseTierRecord(record, 'B2');
  assert.ok(validated !== null);
  assert.equal(validated.tier, 'B2');
  assert.equal(validated.totalElements, 6);
});

test('validateDenseTierRecord rejects corrupted weights, wrong tier, length mismatch, and NaN values', () => {
  const tensors = {
    w1: new Float32Array([0.25, -0.5, 1.125, 0.0]),
    b1: new Float32Array([0.1, -0.2]),
  };
  const valid = createDenseTierRecord('B1', tensors, SAMPLE_META);

  // Wrong expected tier -> rejected
  assert.equal(validateDenseTierRecord(valid, 'B2'), null);

  // Silent bit-flip inside Float32Array without updating checksum -> rejected
  const mutated = createDenseTierRecord(
    'B1',
    {
      w1: new Float32Array(tensors.w1),
      b1: new Float32Array(tensors.b1),
    },
    SAMPLE_META,
  );
  mutated.tensors.w1[2] = 9.999;
  assert.equal(validateDenseTierRecord(mutated, 'B1'), null);

  // Non-finite NaN inside weight tensor -> rejected even if checksum was computed on NaN
  const nanTensors = {
    w1: new Float32Array([0.25, Number.NaN, 1.0]),
  };
  const nanRecord = createDenseTierRecord('B3', nanTensors, SAMPLE_META);
  assert.equal(validateDenseTierRecord(nanRecord, 'B3'), null);

  // Truncated totalElements header -> rejected
  const badHeader = { ...valid, totalElements: 999 };
  assert.equal(validateDenseTierRecord(badHeader, 'B1'), null);
});
