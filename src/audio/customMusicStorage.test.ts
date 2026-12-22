import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  deleteCustomMusicTrack,
  loadCustomMusicTrack,
  saveCustomMusicTrack,
  validateAudioArrayBuffer,
} from './customMusicStorage.ts';
import { soundEngine } from './soundEngine.ts';

function makeBuffer(prefixBytes: number[], totalLen = 256): ArrayBuffer {
  const buf = new ArrayBuffer(totalLen);
  const view = new Uint8Array(buf);
  for (let i = 0; i < prefixBytes.length && i < totalLen; i++) {
    view[i] = prefixBytes[i];
  }
  return buf;
}

function makeTextBuffer(text: string, totalLen = 256): ArrayBuffer {
  const encoded = new TextEncoder().encode(text);
  const buf = new ArrayBuffer(Math.max(totalLen, encoded.length));
  new Uint8Array(buf).set(encoded);
  return buf;
}

describe('customMusicStorage', () => {
  it('rejects empty buffers and SPA HTML fallback payloads', () => {
    assert.equal(validateAudioArrayBuffer(new ArrayBuffer(0), 'audio/mpeg'), false);
    assert.equal(validateAudioArrayBuffer(new ArrayBuffer(32), 'audio/mpeg'), false);
    assert.equal(
      validateAudioArrayBuffer(makeTextBuffer('<!doctype html><html></html>'), 'text/html'),
      false,
    );
    assert.equal(
      validateAudioArrayBuffer(makeTextBuffer('  <!DOCTYPE html><html><head>'), 'audio/mpeg'),
      false,
    );
    assert.equal(
      validateAudioArrayBuffer(makeTextBuffer('<html><body>404</body></html>'), null),
      false,
    );
  });

  it('accepts valid binary audio containers and audio MIME types', () => {
    // ID3 MP3 header
    assert.equal(validateAudioArrayBuffer(makeBuffer([0x49, 0x44, 0x33, 0x03]), ''), true);
    // RIFF WAV header
    assert.equal(validateAudioArrayBuffer(makeBuffer([0x52, 0x49, 0x46, 0x46]), ''), true);
    // OggS header
    assert.equal(validateAudioArrayBuffer(makeBuffer([0x4f, 0x67, 0x67, 0x53]), ''), true);
    // MP4 / M4A ftyp box
    assert.equal(
      validateAudioArrayBuffer(makeBuffer([0x00, 0x00, 0x00, 0x20, 0x66, 0x74, 0x79, 0x70]), ''),
      true,
    );
    // Generic non-HTML payload with explicit audio/* content-type
    assert.equal(validateAudioArrayBuffer(makeBuffer([0x11, 0x22, 0x33, 0x44]), 'audio/mpeg'), true);
  });

  it('no-ops cleanly in headless Node when indexedDB is unavailable', async () => {
    const mp3 = makeBuffer([0x49, 0x44, 0x33, 0x04]);
    const saved = await saveCustomMusicTrack('default_bgm', 'test.mp3', 'audio/mpeg', mp3);
    assert.equal(saved.slot, 'default_bgm');
    assert.equal(saved.name, 'test.mp3');
    const loaded = await loadCustomMusicTrack('default_bgm');
    assert.equal(loaded, null);
    await deleteCustomMusicTrack('default_bgm');
  });

  it('exposes stable custom music snapshot and safe dispose in Node', () => {
    const snap1 = soundEngine.getCustomMusicState();
    const snap2 = soundEngine.getCustomMusicState();
    assert.equal(snap1, snap2, 'useSyncExternalStore requires referentially stable snapshots');
    assert.equal(snap1.default_bgm.source, 'synth');
    assert.equal(snap1.carousel_bgm.source, 'synth');
    const unsub = soundEngine.subscribeCustomMusic(() => {});
    unsub();
    soundEngine.disposeAllMusic();
  });
});
