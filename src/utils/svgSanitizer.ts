/**
 * Strict pure-function SVG sanitizer for AI-generated custom paper standees.
 * Runs cleanly in both Node (unit tests) and browser without DOM/XSS execution.
 */

const ALLOWED_TAGS = new Set([
  'svg',
  'g',
  'path',
  'circle',
  'ellipse',
  'rect',
  'line',
  'polyline',
  'polygon',
  'defs',
  'clippath',
]);

const ALLOWED_ATTRS = new Set([
  'viewbox',
  'xmlns',
  'width',
  'height',
  'd',
  'cx',
  'cy',
  'r',
  'rx',
  'ry',
  'x',
  'y',
  'x1',
  'y1',
  'x2',
  'y2',
  'points',
  'fill',
  'fill-opacity',
  'fill-rule',
  'stroke',
  'stroke-width',
  'stroke-linecap',
  'stroke-linejoin',
  'stroke-dasharray',
  'stroke-opacity',
  'opacity',
  'transform',
  'id',
  'clip-path',
]);

const SAFE_COLOR_RE =
  /^(none|transparent|currentcolor|#[0-9a-f]{3,8}|rgb\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*\)|rgba\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*(0|1|0?\.\d+)\s*\)|[a-z]{3,20})$/i;

const SAFE_NUMBER_LIST_RE = /^[-+0-9.,\s%eE]+$/;
const SAFE_PATH_RE = /^[MmLlHhVvCcSsQqTtAaZz0-9.,\s+\-eE]+$/;
const SAFE_TRANSFORM_RE =
  /^(\s*(translate|scale|rotate|skewX|skewY|matrix)\s*\([-+0-9.,\s]+\)\s*)+$/;
const SAFE_ID_RE = /^[a-zA-Z0-9_-]{1,40}$/;

function isSafeAttributeValue(attrName: string, rawVal: string): boolean {
  const val = rawVal.trim();
  const lower = val.toLowerCase();

  // Strictly reject scriptable schemes, external URLs, or CSS expressions
  if (
    lower.includes('javascript:') ||
    lower.includes('vbscript:') ||
    lower.includes('data:') ||
    lower.includes('http://') ||
    lower.includes('https://') ||
    lower.includes('//') ||
    lower.includes('expression(') ||
    lower.includes('@import')
  ) {
    return false;
  }

  if (attrName === 'clip-path') {
    return /^url\(#([a-zA-Z0-9_-]{1,40})\)$/.test(val);
  }
  if (lower.includes('url(')) {
    return false;
  }

  switch (attrName) {
    case 'xmlns':
      return val === 'http://www.w3.org/2000/svg';
    case 'fill':
    case 'stroke':
      return SAFE_COLOR_RE.test(val);
    case 'd':
      return val.length <= 4000 && SAFE_PATH_RE.test(val);
    case 'transform':
      return SAFE_TRANSFORM_RE.test(val);
    case 'id':
      return SAFE_ID_RE.test(val);
    case 'stroke-linecap':
      return /^(butt|round|square)$/.test(val);
    case 'stroke-linejoin':
      return /^(miter|round|bevel)$/.test(val);
    case 'fill-rule':
      return /^(nonzero|evenodd)$/.test(val);
    default:
      return val.length <= 400 && SAFE_NUMBER_LIST_RE.test(val);
  }
}

function escapeAttr(val: string): string {
  return val
    .replace(/&/g, '&amp;')
    .replace(/"/g, '&quot;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

export function buildFallbackStandeeSvg(accentColor = '#8c9c7c'): string {
  const safeAccent = SAFE_COLOR_RE.test(accentColor) ? accentColor : '#8c9c7c';
  return `<svg viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg"><path d="M55 155 Q48 95 100 50 Q152 95 145 155 Z" fill="${safeAccent}" fill-opacity="0.35" stroke="#1e1e1e" stroke-width="5" stroke-linejoin="round"/><circle cx="84" cy="108" r="5" fill="#1e1e1e"/><circle cx="116" cy="108" r="5" fill="#1e1e1e"/><path d="M90 124 Q100 132 110 124" fill="none" stroke="#1e1e1e" stroke-width="4" stroke-linecap="round"/></svg>`;
}

/**
 * Sanitizes an untrusted SVG string into a safe 200x200 inline SVG.
 * Strips scripts, foreignObject, event handlers, external refs, and unsafe attributes.
 */
export function sanitizeStandeeSvg(
  rawSvg: string,
  fallbackAccent = '#8c9c7c',
): string {
  if (typeof rawSvg !== 'string' || rawSvg.trim().length === 0) {
    return buildFallbackStandeeSvg(fallbackAccent);
  }

  // Strip XML prologs, DOCTYPE, comments, CDATA, and dangerous container tags with their bodies
  let cleaned = rawSvg
    .replace(/<\?[\s\S]*?\?>/g, '')
    .replace(/<!DOCTYPE[\s\S]*?>/gi, '')
    .replace(/<!--[\s\S]*?-->/g, '')
    .replace(/<!\[CDATA\[[\s\S]*?\]\]>/gi, '')
    .replace(
      /<(script|style|foreignObject|iframe|object|embed|audio|video|image|use|text|title|desc|metadata|animate[a-z]*|set)\b[^>]*>[\s\S]*?<\/\1>/gi,
      '',
    )
    .replace(
      /<(script|style|foreignObject|iframe|object|embed|audio|video|image|use|animate[a-z]*|set)\b[^>]*\/?>/gi,
      '',
    );

  // Extract content inside <svg ...>...</svg> if present
  const svgMatch = cleaned.match(/<svg\b[^>]*>([\s\S]*?)<\/svg>/i);
  const innerSource = svgMatch ? svgMatch[1] : cleaned;

  const tagRegex = /<\/?([a-zA-Z][a-zA-Z0-9:-]*)([^>]*?)(\/?)>/g;
  const attrRegex =
    /([a-zA-Z_:][a-zA-Z0-9_.:-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;

  const safeParts: string[] = [];
  const openStack: string[] = [];
  let match: RegExpExecArray | null;
  let elementCount = 0;

  while ((match = tagRegex.exec(innerSource)) !== null) {
    const fullMatch = match[0];
    const isClosing = fullMatch.startsWith('</');
    const tagLower = match[1].toLowerCase();
    const rawAttrStr = match[2] || '';
    const selfClosing = match[3] === '/';

    if (!ALLOWED_TAGS.has(tagLower) || tagLower === 'svg') {
      continue;
    }

    if (isClosing) {
      const idx = openStack.lastIndexOf(tagLower);
      if (idx !== -1) {
        while (openStack.length > idx) {
          const popped = openStack.pop()!;
          safeParts.push(`</${popped === 'clippath' ? 'clipPath' : popped}>`);
        }
      }
      continue;
    }

    elementCount++;
    if (elementCount > 60) break;

    const safeAttrs: string[] = [];
    let attrMatch: RegExpExecArray | null;
    attrRegex.lastIndex = 0;
    while ((attrMatch = attrRegex.exec(rawAttrStr)) !== null) {
      const attrName = attrMatch[1].toLowerCase();
      const attrVal = attrMatch[2] ?? attrMatch[3] ?? '';
      if (attrName.startsWith('on')) continue;
      if (!ALLOWED_ATTRS.has(attrName)) continue;
      if (!isSafeAttributeValue(attrName, attrVal)) continue;

      const canonicalName = attrName === 'viewbox' ? 'viewBox' : attrName;
      safeAttrs.push(`${canonicalName}="${escapeAttr(attrVal.trim())}"`);
    }

    const outTag = tagLower === 'clippath' ? 'clipPath' : tagLower;
    const attrSuffix = safeAttrs.length > 0 ? ' ' + safeAttrs.join(' ') : '';
    if (selfClosing) {
      safeParts.push(`<${outTag}${attrSuffix}/>`);
    } else {
      safeParts.push(`<${outTag}${attrSuffix}>`);
      openStack.push(tagLower);
    }
  }

  while (openStack.length > 0) {
    const popped = openStack.pop()!;
    safeParts.push(`</${popped === 'clippath' ? 'clipPath' : popped}>`);
  }

  const body = safeParts.join('');
  if (elementCount === 0 || body.trim().length === 0) {
    return buildFallbackStandeeSvg(fallbackAccent);
  }

  return `<svg viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg">${body}</svg>`;
}
