import type {
  ActionStep,
  BuiltInPropKind,
  CanvasTemplateKind,
  CompanionMood,
  CompanionResponse,
  DrawOperation,
  GardenWeather,
  HairColorId,
  LandmarkTarget,
  OutfitThemeId,
  TimeOfDay,
} from '../types';
import { VALID_MOODS } from '../utils/saveValidation';
import { sanitizeStandeeSvg } from '../utils/svgSanitizer';

const VALID_GESTURES = new Set([
  'none',
  'hop',
  'tilt',
  'wave',
  'sit',
  'spin',
  'shrug',
]);

const VALID_INTERACTIONS = new Set([
  'wind',
  'inspect',
  'kick',
  'roll',
  'sip',
  'toggle_color',
]);

const VALID_LANDMARKS = new Set<LandmarkTarget>([
  'tree',
  'lamp',
  'puddle',
  'sprout',
  'books',
  'sun',
  'mailbox',
]);

const VALID_BUILTIN_PROPS = new Set<BuiltInPropKind>([
  'music_box',
  'dice',
  'ball',
  'paper_plane',
  'teacup',
  'sticky_note',
  'pinwheel',
  'bell',
  'telescope',
  'bubble_wand',
  'ukulele',
  'camera',
]);

const VALID_TIME_OF_DAY = new Set<TimeOfDay>(['morning', 'golden', 'twilight']);
const VALID_WEATHERS = new Set<GardenWeather>(['breeze', 'petals', 'drizzle']);
const VALID_HAIR_COLORS = new Set<HairColorId>([
  'walnut',
  'espresso',
  'auburn',
  'honey',
  'midnight',
]);
const VALID_OUTFIT_THEMES = new Set<OutfitThemeId>([
  'sage',
  'terracotta',
  'cobalt',
  'plum',
]);
const VALID_TEMPLATES = new Set<CanvasTemplateKind>([
  'grid',
  'hangman',
  'star',
  'blank',
]);

const VALID_DRAW_OPS = new Set([
  'line',
  'polyline',
  'circle',
  'arc',
  'text',
  'scribble',
  'erase_region',
  'clear',
]);

const GESTURE_LIST = ['hop', 'tilt', 'wave', 'sit', 'spin', 'shrug', 'none'] as const;

function normalizeLandmarkTarget(raw: unknown): LandmarkTarget | null {
  if (typeof raw !== 'string') return null;
  const k = raw.trim().toLowerCase().replace(/[\s-]+/g, '_');
  if (VALID_LANDMARKS.has(k as LandmarkTarget)) return k as LandmarkTarget;
  if (k.includes('chime') || k.includes('tree')) return 'tree';
  if (k.includes('lamp') || k.includes('lantern') || k.includes('light')) return 'lamp';
  if (k.includes('puddle') || k.includes('boat') || k.includes('water')) return 'puddle';
  if (k.includes('sprout') || k.includes('plant') || k.includes('pot') || k.includes('flower')) return 'sprout';
  if (k.includes('book') || k.includes('notebook') || k.includes('pencil')) return 'books';
  if (k.includes('sun')) return 'sun';
  if (k.includes('mail') || k.includes('post') || k.includes('letter')) return 'mailbox';
  return null;
}

function normalizeBuiltInPropKind(raw: unknown): BuiltInPropKind | null {
  if (typeof raw !== 'string') return null;
  const k = raw.trim().toLowerCase().replace(/[\s-]+/g, '_');
  if (VALID_BUILTIN_PROPS.has(k as BuiltInPropKind)) return k as BuiltInPropKind;
  if (k.includes('music')) return 'music_box';
  if (k.includes('die') || k.includes('dice')) return 'dice';
  if (k.includes('ball')) return 'ball';
  if (k.includes('plane')) return 'paper_plane';
  if (k.includes('tea') || k.includes('cup') || k.includes('matcha')) return 'teacup';
  if (k.includes('note') || k.includes('sign')) return 'sticky_note';
  if (k.includes('pinwheel')) return 'pinwheel';
  if (k.includes('bell')) return 'bell';
  if (k.includes('telescope') || k.includes('spyglass')) return 'telescope';
  if (k.includes('bubble')) return 'bubble_wand';
  if (k.includes('ukulele') || k.includes('guitar')) return 'ukulele';
  if (k.includes('camera') || k.includes('photo')) return 'camera';
  return null;
}

function normalizeTimeOfDay(raw: unknown): TimeOfDay | undefined {
  if (typeof raw !== 'string') return undefined;
  const k = raw.trim().toLowerCase();
  if (VALID_TIME_OF_DAY.has(k as TimeOfDay)) return k as TimeOfDay;
  if (k === 'paper' || k === 'day' || k === 'bright') return 'golden';
  if (k === 'mist' || k === 'fog' || k === 'overcast') return 'morning';
  if (k === 'dusk' || k === 'night' || k === 'evening') return 'twilight';
  return undefined;
}

function normalizeWeather(raw: unknown): GardenWeather | undefined {
  if (typeof raw !== 'string') return undefined;
  const k = raw.trim().toLowerCase();
  if (VALID_WEATHERS.has(k as GardenWeather)) return k as GardenWeather;
  if (k === 'quiet' || k === 'calm' || k === 'clear') return 'breeze';
  if (k === 'rain' || k === 'rainy' || k === 'ink_rain') return 'drizzle';
  if (k === 'flecks' || k === 'snow' || k === 'paper') return 'petals';
  return undefined;
}

export const FALLBACK_ERROR_PHRASES = [
  '...my ink jammed. say that again?',
  '...cloud thoughts drifted away for a second.',
  '...lost my train of thought. try again?',
  '...signal blinked out. still here though.',
  '...quiet right now — offline mode.',
];

/**
 * Strips stray markup, tool/control tags, or fenced artifacts from spoken dialogue.
 */
export function sanitizeSpokenText(raw: string): string {
  if (typeof raw !== 'string') return '';
  return raw
    .replace(/<[^>]+>/g, ' ')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/\(\s*gen\s*=\s*\d+\s*\)/gi, '')
    .replace(/\b(?:original|replacement)\s*#\d+\b/gi, '')
    .replace(/\bprop_[a-z0-9_-]+\b/gi, '')
    .replace(/\s+([.,?!])/g, '$1')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 220);
}

function clamp01(n: unknown, fallback = 0.5): number {
  const v = Number(n);
  if (!Number.isFinite(v)) return fallback;
  return Math.max(0.01, Math.min(0.99, v));
}

function normalizeHexColor(raw: unknown, fallback = '#1e1e1e'): string {
  if (typeof raw !== 'string') return fallback;
  const trimmed = raw.trim();
  if (/^#[0-9a-f]{3}$/i.test(trimmed) || /^#[0-9a-f]{6}$/i.test(trimmed)) {
    return trimmed;
  }
  // Small quantized models occasionally emit 7- or 8-digit hex typos (e.g. #2a2311d or #2a233b5f)
  const hexDigits = trimmed.replace(/^#/, '').replace(/[^0-9a-f]/gi, '');
  if (hexDigits.length >= 6) {
    return `#${hexDigits.slice(0, 6)}`;
  }
  if (hexDigits.length >= 3) {
    return `#${hexDigits.slice(0, 3)}`;
  }
  return fallback;
}

function normalizeGesture(
  raw: unknown,
): 'none' | 'hop' | 'tilt' | 'wave' | 'sit' | 'spin' | 'shrug' {
  if (typeof raw !== 'string') return 'none';
  const cleaned = raw.trim().toLowerCase();
  if (VALID_GESTURES.has(cleaned)) {
    return cleaned as 'none' | 'hop' | 'tilt' | 'wave' | 'sit' | 'spin' | 'shrug';
  }
  // Handle glitches like `tilt"head`, `tilt_head`, `wave hand`, etc.
  for (const g of GESTURE_LIST) {
    if (cleaned.startsWith(g) || cleaned.includes(g)) {
      return g;
    }
  }
  return 'none';
}

function normalizeDrawOp(raw: unknown): DrawOperation | null {
  if (!raw || typeof raw !== 'object') return null;
  const o = raw as Record<string, unknown>;
  const op = String(o.op || '').trim().toLowerCase();
  if (!VALID_DRAW_OPS.has(op)) return null;

  const color = normalizeHexColor(o.color, '#1e1e1e');

  if (op === 'clear') return { op: 'clear' };

  if (op === 'polyline') {
    const pts: [number, number][] = [];
    if (Array.isArray(o.points)) {
      for (const pt of o.points.slice(0, 60)) {
        if (Array.isArray(pt) && pt.length >= 2) {
          pts.push([clamp01(pt[0]), clamp01(pt[1])]);
        } else if (pt && typeof pt === 'object') {
          const obj = pt as Record<string, unknown>;
          pts.push([clamp01(obj.x), clamp01(obj.y)]);
        }
      }
    }
    if (pts.length < 2) return null;
    return { op: 'polyline', points: pts, color };
  }

  if (op === 'line') {
    return {
      op: 'line',
      x: clamp01(o.x, 0.2),
      y: clamp01(o.y, 0.2),
      x2: clamp01(o.x2, 0.8),
      y2: clamp01(o.y2, 0.8),
      color,
    };
  }

  if (op === 'circle') {
    return {
      op: 'circle',
      x: clamp01(o.x, 0.5),
      y: clamp01(o.y, 0.5),
      r: Math.max(0.015, Math.min(0.42, Number(o.r) || 0.08)),
      color,
    };
  }

  if (op === 'arc') {
    return {
      op: 'arc',
      x: clamp01(o.x, 0.5),
      y: clamp01(o.y, 0.5),
      r: Math.max(0.015, Math.min(0.42, Number(o.r) || 0.1)),
      startAngle: Number.isFinite(Number(o.startAngle))
        ? Number(o.startAngle)
        : 0,
      endAngle: Number.isFinite(Number(o.endAngle))
        ? Number(o.endAngle)
        : Math.PI,
      color,
    };
  }

  if (op === 'text') {
    const val = typeof o.value === 'string' ? o.value.trim().slice(0, 32) : '';
    if (!val) return null;
    return {
      op: 'text',
      x: clamp01(o.x, 0.5),
      y: clamp01(o.y, 0.5),
      value: val,
      size: Math.max(0.035, Math.min(0.16, Number(o.size) || 0.075)),
      color,
    };
  }

  if (op === 'scribble') {
    return {
      op: 'scribble',
      x: clamp01(o.x, 0.5),
      y: clamp01(o.y, 0.5),
      r: Math.max(0.025, Math.min(0.28, Number(o.r) || 0.07)),
      color,
    };
  }

  if (op === 'erase_region') {
    return {
      op: 'erase_region',
      x: clamp01(o.x, 0.5),
      y: clamp01(o.y, 0.5),
      r: Math.max(0.02, Math.min(0.28, Number(o.r) || 0.08)),
    };
  }

  return null;
}

function extractFirstJsonObject(text: string): string | null {
  const start = text.indexOf('{');
  if (start === -1) return null;
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = start; i < text.length; i++) {
    const ch = text[i];
    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }
    if (ch === '"') {
      inString = true;
    } else if (ch === '{') {
      depth++;
    } else if (ch === '}') {
      depth--;
      if (depth === 0) {
        return text.slice(start, i + 1);
      }
    }
  }
  return null;
}

type JsonTokenType =
  | 'brace_open'
  | 'brace_close'
  | 'bracket_open'
  | 'bracket_close'
  | 'colon'
  | 'comma'
  | 'string'
  | 'primitive';

interface JsonToken {
  type: JsonTokenType;
  raw: string;
}

function skipWs(src: string, index: number): number {
  let j = index;
  while (j < src.length && /\s/.test(src[j])) j++;
  return j;
}

function looksLikeKeyAt(src: string, index: number): boolean {
  if (src[index] !== '"') return false;
  let j = index + 1;
  let count = 0;
  while (j < src.length && count < 48) {
    const ch = src[j];
    if (ch === '\\' || ch === '\n' || ch === '\r') return false;
    if (ch === '"') {
      const after = skipWs(src, j + 1);
      return src[after] === ':';
    }
    j++;
    count++;
  }
  return false;
}

/**
 * Tokenizes mildly broken JSON (such as outputs from small quantized on-device models with
 * speculative decoding) while fixing:
 * - Double-decimal numbers (`0.0.1` -> `0.01`)
 * - Stray trailing quotes on numbers (`0.085",` -> `0.085,`)
 * - Unescaped inner quotes inside string values (`"tilt"head"` -> `"tilt\"head"`)
 * - Raw control newlines inside strings
 */
function tokenizeTolerantJson(src: string): JsonToken[] {
  const tokens: JsonToken[] = [];
  let i = 0;
  const len = src.length;

  while (i < len) {
    const ch = src[i];
    if (/\s/.test(ch)) {
      i++;
      continue;
    }

    if (ch === '{') {
      tokens.push({ type: 'brace_open', raw: '{' });
      i++;
      continue;
    }
    if (ch === '}') {
      tokens.push({ type: 'brace_close', raw: '}' });
      i++;
      continue;
    }
    if (ch === '[') {
      tokens.push({ type: 'bracket_open', raw: '[' });
      i++;
      continue;
    }
    if (ch === ']') {
      tokens.push({ type: 'bracket_close', raw: ']' });
      i++;
      continue;
    }
    if (ch === ':') {
      tokens.push({ type: 'colon', raw: ':' });
      i++;
      continue;
    }
    if (ch === ',') {
      tokens.push({ type: 'comma', raw: ',' });
      i++;
      continue;
    }

    // Stray quote right after a number/primitive before `,`, `}`, or `]` (e.g. `"r":0.085",`)
    if (ch === '"') {
      const prev = tokens[tokens.length - 1];
      const nextNonWs = skipWs(src, i + 1);
      const nextCh = src[nextNonWs];
      if (
        prev?.type === 'primitive' &&
        (nextCh === ',' || nextCh === '}' || nextCh === ']' || nextCh === undefined)
      ) {
        i++;
        continue;
      }

      // Scan string with inner-quote recovery
      let out = '"';
      i++;
      while (i < len) {
        const c = src[i];
        if (c === '\\') {
          const nxt = src[i + 1];
          if (nxt === undefined) {
            i++;
            break;
          }
          if ('"\\/bfnrtu'.includes(nxt)) {
            out += '\\' + nxt;
          } else {
            // Invalid JSON escape such as \' -> emit the char directly
            out += nxt;
          }
          i += 2;
          continue;
        }
        if (c === '\n') {
          out += '\\n';
          i++;
          continue;
        }
        if (c === '\r') {
          out += '\\r';
          i++;
          continue;
        }
        if (c === '\t') {
          out += '\\t';
          i++;
          continue;
        }
        if (c === '"') {
          const after = skipWs(src, i + 1);
          const afterCh = src[after];
          const isClosingQuote =
            after >= len ||
            afterCh === ':' ||
            afterCh === ',' ||
            afterCh === '}' ||
            afterCh === ']' ||
            looksLikeKeyAt(src, after);

          if (isClosingQuote) {
            out += '"';
            i++;
            break;
          }
          // Unescaped inner quote inside string value (e.g. `"tilt"head"`)
          out += '\\"';
          i++;
          continue;
        }
        out += c;
        i++;
      }
      if (!out.endsWith('"') || out.length === 1) {
        out += '"';
      }
      tokens.push({ type: 'string', raw: out });
      continue;
    }

    // Number (including malformed double-decimal like `0.0.1` or `-0.2.5`)
    if (ch === '-' || (ch >= '0' && ch <= '9')) {
      const start = i;
      if (src[i] === '-') i++;
      while (i < len && /[0-9.]/.test(src[i])) i++;
      if (i < len && (src[i] === 'e' || src[i] === 'E')) {
        i++;
        if (i < len && (src[i] === '+' || src[i] === '-')) i++;
        while (i < len && /[0-9]/.test(src[i])) i++;
      }
      let numRaw = src.slice(start, i);
      // Collapse extra decimal points: `0.0.1` -> `0.01`
      const firstDot = numRaw.indexOf('.');
      if (firstDot !== -1) {
        numRaw =
          numRaw.slice(0, firstDot + 1) +
          numRaw.slice(firstDot + 1).replace(/\./g, '');
      }
      if (numRaw.endsWith('.')) numRaw += '0';
      if (numRaw === '-' || numRaw === '-.0' || !Number.isFinite(Number(numRaw))) {
        numRaw = '0';
      }
      tokens.push({ type: 'primitive', raw: numRaw });
      continue;
    }

    // Keywords: true / false / null (or unquoted identifier fallback)
    if (/[a-zA-Z_]/.test(ch)) {
      const start = i;
      while (i < len && /[a-zA-Z0-9_-]/.test(src[i])) i++;
      const word = src.slice(start, i);
      if (word === 'true' || word === 'false' || word === 'null') {
        tokens.push({ type: 'primitive', raw: word });
      } else {
        // Quote bare unquoted keys/words
        tokens.push({ type: 'string', raw: JSON.stringify(word) });
      }
      continue;
    }

    // Skip stray junk characters outside strings
    i++;
  }

  return tokens;
}

/**
 * Repairs common small-model JSON punctuation & bracket glitches:
 * - Trailing commas, repeated commas, leading commas
 * - Double decimals (`0.0.1`) and stray numeric quotes (`0.085",`)
 * - Unescaped inner quotes (`"tilt"head"`)
 * - Extra `}` inside arrays, missing `}` before `]`, `}` closing `[` arrays, extra trailing `}`
 * - Truncated/unclosed structures
 */
export function repairMalformedJson(raw: string): string {
  const firstBrace = raw.indexOf('{');
  if (firstBrace === -1) return raw;
  const slice = raw.slice(firstBrace);
  const tokens = tokenizeTolerantJson(slice);
  if (tokens.length === 0) return raw;

  const stack: Array<'{' | '['> = [];
  const out: JsonToken[] = [];

  const prev = (): JsonToken | undefined => out[out.length - 1];
  const isValueEnd = (t: JsonToken | undefined): boolean =>
    t !== undefined &&
    (t.type === 'brace_close' ||
      t.type === 'bracket_close' ||
      t.type === 'string' ||
      t.type === 'primitive');

  const popTrailingComma = (): boolean => {
    let popped = false;
    while (prev()?.type === 'comma') {
      out.pop();
      popped = true;
    }
    return popped;
  };

  const cleanupDanglingObjectEntry = () => {
    popTrailingComma();
    // Handle truncated `"key":` or dangling `"key"` right before `}`
    if (prev()?.type === 'colon') {
      out.pop();
      if (prev()?.type === 'string') out.pop();
      popTrailingComma();
    } else if (
      stack[stack.length - 1] === '{' &&
      prev()?.type === 'string' &&
      out.length >= 2 &&
      out[out.length - 2].type !== 'colon'
    ) {
      out.pop();
      popTrailingComma();
    }
  };

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const top = stack[stack.length - 1];

    if (tok.type === 'comma') {
      const p = prev();
      if (
        !p ||
        p.type === 'comma' ||
        p.type === 'brace_open' ||
        p.type === 'bracket_open' ||
        p.type === 'colon'
      ) {
        continue;
      }
      out.push(tok);
      continue;
    }

    if (tok.type === 'brace_open') {
      if (stack.length === 0 && out.length > 0) break;
      if (top === '[' && isValueEnd(prev())) {
        out.push({ type: 'comma', raw: ',' });
      }
      stack.push('{');
      out.push(tok);
      continue;
    }

    if (tok.type === 'bracket_open') {
      if (stack.length === 0 && out.length > 0) break;
      if (top === '[' && isValueEnd(prev())) {
        out.push({ type: 'comma', raw: ',' });
      }
      stack.push('[');
      out.push(tok);
      continue;
    }

    if (tok.type === 'colon') {
      if (prev()?.type === 'colon') continue;
      out.push(tok);
      continue;
    }

    if (tok.type === 'string' || tok.type === 'primitive') {
      const p = prev();
      if (isValueEnd(p)) {
        const nextIsColon = tokens[i + 1]?.type === 'colon';
        if (top === '[' || (top === '{' && tok.type === 'string' && nextIsColon)) {
          out.push({ type: 'comma', raw: ',' });
        }
      }
      out.push(tok);
      continue;
    }

    if (tok.type === 'brace_close') {
      if (stack.length === 0) break;

      if (top === '{') {
        cleanupDanglingObjectEntry();
        stack.pop();
        out.push(tok);
        if (stack.length === 0) break;
        continue;
      }

      // top === '[' — decide whether `}` is a stray brace inside the array,
      // a typo for `]`, or a collapsed `]}` closing an inner array + object.
      const hadPrecedingComma = popTrailingComma();
      const next = tokens[i + 1];
      const next2 = tokens[i + 2];
      const next3 = tokens[i + 3];
      const next4 = tokens[i + 4];

      // Check if next tokens look like a parent object property: `, "key":`
      const nextIsObjectKey =
        next?.type === 'comma' &&
        next2?.type === 'string' &&
        next3?.type === 'colon';

      // Check if next tokens look like a new step `{ "type": ... }` when we are inside nested `operations: [`
      const nextIsStepInOuterArray =
        stack.length >= 4 &&
        stack[stack.length - 2] === '{' &&
        stack[stack.length - 3] === '[' &&
        next?.type === 'comma' &&
        next2?.type === 'brace_open' &&
        next3?.type === 'string' &&
        next3.raw === '"type"' &&
        next4?.type === 'colon';

      // Check if next tokens look like another element belonging to THIS same array
      const nextContinuesSameArray =
        next?.type === 'comma' &&
        next2 !== undefined &&
        !nextIsObjectKey &&
        !nextIsStepInOuterArray &&
        (next2.type === 'brace_open' ||
          next2.type === 'bracket_open' ||
          next2.type === 'primitive' ||
          next2.type === 'string');

      if (nextIsStepInOuterArray) {
        // Model wrote a single `}` to close both `operations: [` AND the parent `draw` step `{`
        stack.pop(); // pop '['
        out.push({ type: 'bracket_close', raw: ']' });
        stack.pop(); // pop '{'
        out.push({ type: 'brace_close', raw: '}' });
        continue;
      }

      if (nextContinuesSameArray) {
        // Stray duplicate `}` inside an array (e.g. `{ "type": "move_to" }, }, { "type": "draw" }`)
        // Drop this stray `}` and let the following `,` connect the next element.
        continue;
      }

      if (
        hadPrecedingComma &&
        next?.type === 'bracket_close'
      ) {
        // Stray `}` right before `]` (e.g. `{...}, }, ]`) -> drop stray `}`
        continue;
      }

      // Otherwise treat `}` as a typo for `]` closing the current array
      stack.pop();
      out.push({ type: 'bracket_close', raw: ']' });
      continue;
    }

    if (tok.type === 'bracket_close') {
      if (stack.length === 0) continue;
      popTrailingComma();

      if (top === '[') {
        stack.pop();
        out.push(tok);
        continue;
      }

      // top === '{' — missing `}` before `]` (e.g. `{ "op": "circle", ... "color": "#2a231d" ]`)
      if (stack.includes('[')) {
        while (stack.length > 0 && stack[stack.length - 1] === '{') {
          cleanupDanglingObjectEntry();
          stack.pop();
          out.push({ type: 'brace_close', raw: '}' });
        }
        if (stack[stack.length - 1] === '[') {
          stack.pop();
          out.push(tok);
        }
      }
      continue;
    }
  }

  // Close any unclosed containers cleanly
  while (stack.length > 0) {
    const open = stack[stack.length - 1];
    if (open === '{') {
      cleanupDanglingObjectEntry();
      stack.pop();
      out.push({ type: 'brace_close', raw: '}' });
    } else {
      popTrailingComma();
      stack.pop();
      out.push({ type: 'bracket_close', raw: ']' });
    }
  }

  return out.map((t) => t.raw).join('');
}

function unescapeJsonFragment(s: string): string {
  return s
    .replace(/\\"/g, '"')
    .replace(/\\n/g, ' ')
    .replace(/\\t/g, ' ')
    .replace(/\\\\/g, '\\')
    .trim();
}

/**
 * Last-resort step extractor when even repaired JSON fails to parse.
 * Only activates when the payload clearly contains companion step keys (`"type": "speak"`, etc.),
 * so pure garbage like `not-valid-json{{{` still safely falls back to `confused`.
 */
function recoverResponseFromBrokenJson(text: string): CompanionResponse | null {
  if (!/"(?:steps|type)"\s*:/.test(text)) return null;

  const moodMatch = text.match(/"mood"\s*:\s*"([a-zA-Z]+)"/);
  const rawMood = moodMatch?.[1]?.toLowerCase() as CompanionMood | undefined;
  const mood: CompanionMood =
    rawMood && VALID_MOODS.has(rawMood) ? rawMood : 'curious';

  const indexedSteps: Array<{ idx: number; step: ActionStep }> = [];

  // Recover move_to steps
  const moveRegex =
    /"type"\s*:\s*"move_to"[^}]*?"target"\s*:\s*"([^"\\]{1,64})"/gi;
  for (const m of text.matchAll(moveRegex)) {
    indexedSteps.push({
      idx: m.index ?? 0,
      step: { type: 'move_to', target: m[1].trim() || 'center' },
    });
  }

  // Recover speak steps (type before text, or text before type)
  const speakRegex =
    /"type"\s*:\s*"speak"[^}]*?"text"\s*:\s*"((?:[^"\\]|\\.)+)"(?:[^}]*?"emotion"\s*:\s*"([a-zA-Z]+)")?/gi;
  for (const m of text.matchAll(speakRegex)) {
    const spoken = unescapeJsonFragment(m[1]).slice(0, 220);
    if (!spoken) continue;
    const emo = m[2]?.toLowerCase() as CompanionMood | undefined;
    indexedSteps.push({
      idx: m.index ?? 0,
      step: {
        type: 'speak',
        text: spoken,
        emotion: emo && VALID_MOODS.has(emo) ? emo : mood,
      },
    });
  }

  // Recover emote steps
  const emoteRegex =
    /"type"\s*:\s*"emote"[^}]*?(?:"emotion"\s*:\s*"([a-zA-Z]+)"[^}]*?)?(?:"gesture"\s*:\s*"([^",}\]]+)")?/gi;
  for (const m of text.matchAll(emoteRegex)) {
    const emo = m[1]?.toLowerCase() as CompanionMood | undefined;
    indexedSteps.push({
      idx: m.index ?? 0,
      step: {
        type: 'emote',
        emotion: emo && VALID_MOODS.has(emo) ? emo : mood,
        gesture: normalizeGesture(m[2]),
      },
    });
  }

  // Recover interact_prop steps
  const propRegex =
    /"type"\s*:\s*"interact_prop"[^}]*?"propId"\s*:\s*"([^"\\]{1,64})"[^}]*?"interaction"\s*:\s*"([a-z_]+)"/gi;
  for (const m of text.matchAll(propRegex)) {
    const interaction = m[2].toLowerCase();
    if (VALID_INTERACTIONS.has(interaction)) {
      indexedSteps.push({
        idx: m.index ?? 0,
        step: {
          type: 'interact_prop',
          propId: m[1].trim(),
          interaction: interaction as
            | 'wind'
            | 'inspect'
            | 'kick'
            | 'roll'
            | 'sip'
            | 'toggle_color',
        },
      });
    }
  }

  // Recover draw steps by extracting individual operation objects
  const drawHeaderRegex = /"type"\s*:\s*"draw"[^{]*?"canvas"\s*:\s*"([^"\\]+)"/gi;
  for (const m of text.matchAll(drawHeaderRegex)) {
    const startIdx = m.index ?? 0;
    const windowText = text.slice(startIdx, startIdx + 2400);
    const canvas = m[1].trim().toLowerCase().startsWith('easel')
      ? 'easel'
      : 'floor';
    const ops: DrawOperation[] = [];
    const opMatches = windowText.matchAll(/\{[^{}]*"op"\s*:\s*"[a-z_]+"[^{}]*\}/gi);
    for (const om of opMatches) {
      try {
        const repairedOp = repairMalformedJson(om[0]);
        const normalized = normalizeDrawOp(JSON.parse(repairedOp));
        if (normalized) ops.push(normalized);
      } catch {
        /* skip unrecoverable draw op */
      }
      if (ops.length >= 24) break;
    }
    if (ops.length > 0) {
      indexedSteps.push({
        idx: startIdx,
        step: { type: 'draw', canvas, operations: ops },
      });
    }
  }

  if (indexedSteps.length === 0) return null;
  indexedSteps.sort((a, b) => a.idx - b.idx);

  return {
    mood,
    steps: indexedSteps.slice(0, 12).map((item) => item.step),
  };
}

/**
 * Safely parses and normalizes the structured JSON payload returned by Gemini or local OpenAI models.
 */
export function parseCompanionResponse(rawText: string): CompanionResponse {
  const withoutThoughts = rawText
    .replace(/<(?:think|thought)>[\s\S]*?<\/(?:think|thought)>/gi, '')
    .trim();

  const cleaned = withoutThoughts
    .replace(/^```json\s*/i, '')
    .replace(/^```\s*/i, '')
    .replace(/```$/i, '')
    .trim();

  let parsed: unknown;
  try {
    parsed = JSON.parse(cleaned);
  } catch {
    const extracted = extractFirstJsonObject(cleaned);
    if (extracted) {
      try {
        parsed = JSON.parse(extracted);
      } catch {
        parsed = undefined;
      }
    }

    // Attempt tolerant JSON repair for small local models (trailing commas, stray braces, etc.)
    if (parsed === undefined && cleaned.includes('{')) {
      try {
        const repaired = repairMalformedJson(cleaned);
        parsed = JSON.parse(repaired);
      } catch {
        parsed = undefined;
      }
    }

    if (parsed === undefined) {
      // Last-resort structural recovery for severely broken companion JSON payloads
      const recovered = recoverResponseFromBrokenJson(cleaned);
      if (recovered) {
        return recovered;
      }

      // If a small on-device local model replied in plain prose (no malformed JSON braces),
      // let Pip actually speak that line instead of discarding it.
      const looksLikeBrokenJson = cleaned.includes('{') || cleaned.includes('}');
      const plain = cleaned.replace(/\s+/g, ' ').trim();
      if (!looksLikeBrokenJson && plain.length > 0) {
        return {
          mood: 'curious',
          steps: [
            {
              type: 'speak',
              text: plain.slice(0, 220),
              emotion: 'curious',
            },
          ],
        };
      }

      return {
        mood: 'confused',
        steps: [
          {
            type: 'speak',
            text: '...my ink jammed. say that again?',
            emotion: 'confused',
          },
        ],
      };
    }
  }

  if (!parsed || typeof parsed !== 'object') {
    return {
      mood: 'neutral',
      steps: [{ type: 'speak', text: 'hm.', emotion: 'neutral' }],
    };
  }

  const obj = parsed as Record<string, unknown>;
  const rawMood = typeof obj.mood === 'string' ? obj.mood.trim().toLowerCase() : '';
  const mood: CompanionMood = VALID_MOODS.has(rawMood as CompanionMood)
    ? (rawMood as CompanionMood)
    : 'neutral';

  const steps: ActionStep[] = [];
  if (Array.isArray(obj.steps)) {
    for (const rawStep of obj.steps.slice(0, 16)) {
      if (!rawStep || typeof rawStep !== 'object') continue;
      const s = rawStep as Record<string, unknown>;
      const rawType = String(s.type || '').trim().toLowerCase();
      const type =
        rawType === 'move'
          ? 'move_to'
          : rawType === 'say'
            ? 'speak'
            : rawType === 'interact'
              ? 'interact_prop'
              : rawType === 'landmark' || rawType === 'use_landmark'
                ? 'interact_landmark'
                : rawType === 'spawn_toy' || rawType === 'create_prop'
                  ? 'spawn_prop'
                  : rawType === 'look' || rawType === 'gaze'
                    ? 'look_at'
                    : rawType === 'set_weather' || rawType === 'atmosphere'
                      ? 'set_atmosphere'
                      : rawType === 'change_outfit' || rawType === 'toggle_hat' || rawType === 'wardrobe'
                        ? 'change_appearance'
                        : rawType === 'write_note' || rawType === 'leave_note' || rawType === 'mailbox_note'
                          ? 'write_mailbox_note'
                          : rawType === 'stamp'
                            ? 'stamp_template'
                            : rawType === 'scoot_prop' || rawType === 'push_prop'
                              ? 'move_prop'
                              : rawType;

      if (type === 'move_to') {
        steps.push({
          type: 'move_to',
          target: typeof s.target === 'string' ? s.target.trim().slice(0, 64) : 'center',
          x: Number.isFinite(Number(s.x)) ? Number(s.x) : undefined,
          z: Number.isFinite(Number(s.z)) ? Number(s.z) : undefined,
        });
      } else if (type === 'speak') {
        const text = typeof s.text === 'string' ? s.text.trim().slice(0, 220) : '';
        if (text) {
          const rawEmo =
            typeof s.emotion === 'string' ? s.emotion.trim().toLowerCase() : '';
          const emotion = VALID_MOODS.has(rawEmo as CompanionMood)
            ? (rawEmo as CompanionMood)
            : mood;
          steps.push({ type: 'speak', text, emotion });
        }
      } else if (type === 'draw') {
        const rawCanvas =
          typeof s.canvas === 'string' ? s.canvas.trim().toLowerCase() : '';
        const canvas = rawCanvas.startsWith('easel') ? 'easel' : 'floor';
        const ops = Array.isArray(s.operations)
          ? s.operations
              .slice(0, 24)
              .map(normalizeDrawOp)
              .filter((op): op is DrawOperation => op !== null)
          : [];
        if (ops.length > 0) {
          steps.push({ type: 'draw', canvas, operations: ops });
        }
      } else if (type === 'interact_prop') {
        const propId = typeof s.propId === 'string' ? s.propId.trim().slice(0, 64) : '';
        const interaction = String(s.interaction || 'inspect').trim().toLowerCase();
        if (propId && VALID_INTERACTIONS.has(interaction)) {
          steps.push({
            type: 'interact_prop',
            propId,
            interaction: interaction as
              | 'wind'
              | 'inspect'
              | 'kick'
              | 'roll'
              | 'sip'
              | 'toggle_color',
          });
        }
      } else if (type === 'interact_landmark') {
        const landmark = normalizeLandmarkTarget(s.landmark ?? s.target);
        if (landmark) {
          steps.push({ type: 'interact_landmark', landmark });
        }
      } else if (type === 'spawn_prop') {
        const propKind = normalizeBuiltInPropKind(s.propKind ?? s.kind ?? s.name);
        if (propKind) {
          const noteText =
            typeof s.noteText === 'string' && s.noteText.trim()
              ? s.noteText.trim().slice(0, 80)
              : typeof s.note === 'string' && s.note.trim()
                ? s.note.trim().slice(0, 80)
                : undefined;
          steps.push({
            type: 'spawn_prop',
            propKind,
            ...(noteText ? { noteText } : {}),
          });
        }
      } else if (type === 'look_at') {
        const target =
          typeof s.target === 'string' && s.target.trim()
            ? s.target.trim().slice(0, 64)
            : 'user';
        const ms = Number.isFinite(Number(s.ms))
          ? Math.max(300, Math.min(3500, Number(s.ms)))
          : undefined;
        steps.push({
          type: 'look_at',
          target,
          ...(ms !== undefined ? { ms } : {}),
        });
      } else if (type === 'set_atmosphere') {
        const timeOfDay = normalizeTimeOfDay(s.timeOfDay);
        const weather = normalizeWeather(s.weather);
        if (timeOfDay || weather) {
          steps.push({
            type: 'set_atmosphere',
            ...(timeOfDay ? { timeOfDay } : {}),
            ...(weather ? { weather } : {}),
          });
        }
      } else if (type === 'change_appearance') {
        const wearHat =
          typeof s.wearHat === 'boolean' ? s.wearHat : undefined;
        const rawHair =
          typeof s.hairColor === 'string' ? s.hairColor.trim().toLowerCase() : '';
        const hairColor = VALID_HAIR_COLORS.has(rawHair as HairColorId)
          ? (rawHair as HairColorId)
          : undefined;
        const rawOutfit =
          typeof s.outfitTheme === 'string' ? s.outfitTheme.trim().toLowerCase() : '';
        const outfitTheme = VALID_OUTFIT_THEMES.has(rawOutfit as OutfitThemeId)
          ? (rawOutfit as OutfitThemeId)
          : undefined;
        if (wearHat !== undefined || hairColor || outfitTheme) {
          steps.push({
            type: 'change_appearance',
            ...(wearHat !== undefined ? { wearHat } : {}),
            ...(hairColor ? { hairColor } : {}),
            ...(outfitTheme ? { outfitTheme } : {}),
          });
        }
      } else if (type === 'write_mailbox_note') {
        const note =
          typeof s.note === 'string'
            ? s.note.trim().slice(0, 120)
            : typeof s.text === 'string'
              ? s.text.trim().slice(0, 120)
              : '';
        if (note) {
          steps.push({ type: 'write_mailbox_note', note });
        }
      } else if (type === 'stamp_template') {
        const rawCanvas =
          typeof s.canvas === 'string' ? s.canvas.trim().toLowerCase() : '';
        const canvas = rawCanvas.startsWith('easel') ? 'easel' : 'floor';
        const rawTpl = String(s.template || '').trim().toLowerCase();
        const template: CanvasTemplateKind | null = VALID_TEMPLATES.has(
          rawTpl as CanvasTemplateKind,
        )
          ? (rawTpl as CanvasTemplateKind)
          : rawTpl.includes('tic') || rawTpl.includes('grid')
            ? 'grid'
            : rawTpl.includes('hang')
              ? 'hangman'
              : rawTpl.includes('star')
                ? 'star'
                : rawTpl.includes('clear') || rawTpl.includes('blank')
                  ? 'blank'
                  : null;
        if (template) {
          steps.push({ type: 'stamp_template', canvas, template });
        }
      } else if (type === 'move_prop') {
        const propId = typeof s.propId === 'string' ? s.propId.trim().slice(0, 64) : '';
        const x = Number(s.x);
        const z = Number(s.z);
        if (propId && Number.isFinite(x) && Number.isFinite(z)) {
          steps.push({
            type: 'move_prop',
            propId,
            x: Math.max(-8, Math.min(8, x)),
            z: Math.max(-8, Math.min(8, z)),
          });
        }
      } else if (type === 'spawn_standee') {
        const name =
          typeof s.name === 'string' && s.name.trim()
            ? s.name.trim().slice(0, 40)
            : 'paper doodle';
        const accentColor = normalizeHexColor(s.accentColor, '#8fa68a');
        const svg = sanitizeStandeeSvg(
          typeof s.svg === 'string' ? s.svg : '',
          accentColor,
        );
        steps.push({
          type: 'spawn_standee',
          name,
          svg,
          accentColor,
        });
      } else if (type === 'emote') {
        const rawEmo =
          typeof s.emotion === 'string' ? s.emotion.trim().toLowerCase() : '';
        const emotion = VALID_MOODS.has(rawEmo as CompanionMood)
          ? (rawEmo as CompanionMood)
          : mood;
        const gesture = normalizeGesture(s.gesture);
        steps.push({ type: 'emote', emotion, gesture });
      } else if (type === 'wait') {
        steps.push({
          type: 'wait',
          ms: Math.max(150, Math.min(2400, Number(s.ms) || 500)),
        });
      }
    }
  }

  if (steps.length === 0) {
    steps.push({ type: 'emote', emotion: mood, gesture: 'tilt' });
  }

  const rawMemCandidate =
    (obj.memoryUpdate && typeof obj.memoryUpdate === 'object'
      ? obj.memoryUpdate
      : obj.memory && typeof obj.memory === 'object'
        ? obj.memory
        : undefined) as Record<string, unknown> | undefined;

  const rawAddFact =
    rawMemCandidate?.addFact ??
    rawMemCandidate?.fact ??
    rawMemCandidate?.Fact ??
    rawMemCandidate?.add;
  const rawDiaryEntry =
    rawMemCandidate?.diaryEntry ??
    rawMemCandidate?.entry ??
    rawMemCandidate?.Entry;

  const addFact =
    typeof rawAddFact === 'string' ? rawAddFact.trim().slice(0, 180) : '';
  const diaryEntry =
    typeof rawDiaryEntry === 'string' ? rawDiaryEntry.trim().slice(0, 180) : '';

  return {
    mood,
    steps,
    memoryUpdate:
      addFact || diaryEntry
        ? {
            addFact: addFact || undefined,
            diaryEntry: diaryEntry || undefined,
          }
        : undefined,
  };
}
