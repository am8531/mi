import test from 'node:test';
import assert from 'node:assert/strict';
import { sanitizeStandeeSvg } from './svgSanitizer';

test('preserves valid monochrome and accent vector geometry', () => {
  const input = `<svg viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg"><circle cx="100" cy="100" r="45" fill="#7fa67a" stroke="#1e1e1e" stroke-width="4"/><path d="M80 110 Q100 130 120 110" fill="none" stroke="#1e1e1e" stroke-width="4"/></svg>`;
  const out = sanitizeStandeeSvg(input);
  assert.match(out, /^<svg viewBox="0 0 200 200"/);
  assert.match(out, /<circle /);
  assert.match(out, /fill="#7fa67a"/);
  assert.match(out, /<path /);
});

test('strips script tags, event handlers, foreignObject, and javascript URLs', () => {
  const hostile = `<svg viewBox="0 0 200 200" onload="alert(1)"><script>alert("xss")</script><foreignObject><div>bad</div></foreignObject><circle cx="100" cy="100" r="40" onclick="steal()" fill="url(https://evil.com/x)" stroke="#1e1e1e"/><rect x="20" y="20" width="30" height="30" fill="#1e1e1e"/></svg>`;
  const out = sanitizeStandeeSvg(hostile);
  assert.equal(out.includes('script'), false);
  assert.equal(out.includes('onload'), false);
  assert.equal(out.includes('onclick'), false);
  assert.equal(out.includes('foreignObject'), false);
  assert.equal(out.includes('evil.com'), false);
  assert.match(out, /<rect /);
});

test('falls back safely when SVG has no valid shapes', () => {
  const out = sanitizeStandeeSvg('<script>evil()</script>', '#d98a6c');
  assert.match(out, /^<svg viewBox="0 0 200 200"/);
  assert.match(out, /fill="#d98a6c"/);
});
