import 'dotenv/config';
import express from 'express';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import {
  buildCompanionContextPrompt,
  buildEffectiveSystemPrompt,
} from './src/ai/promptBuilder.ts';
import { sanitizeAiStudioModelSlug } from './src/utils/saveValidation.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function resolvePort(): number {
  const envPort = Number(process.env.PORT);
  if (Number.isFinite(envPort) && envPort > 0) return envPort;
  const idx = process.argv.indexOf('--port');
  if (idx !== -1) {
    const argPort = Number(process.argv[idx + 1]);
    if (Number.isFinite(argPort) && argPort > 0) return argPort;
  }
  return 3000;
}

const PORT = resolvePort();
const isProd = process.env.NODE_ENV === 'production';

// Response schema for choreographed multi-step companion behavior (Cloud Gemini)
const COMPANION_RESPONSE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    mood: {
      type: Type.STRING,
      description:
        'One of: neutral, curious, happy, smug, annoyed, confused, sad, surprised, sleepy, focused',
    },
    steps: {
      type: Type.ARRAY,
      description: 'Ordered sequential actions the companion performs one by one.',
      items: {
        type: Type.OBJECT,
        properties: {
          type: {
            type: Type.STRING,
            description:
              'One of: move_to, speak, draw, interact_prop, interact_landmark, spawn_prop, spawn_standee, look_at, set_atmosphere, change_appearance, write_mailbox_note, stamp_template, move_prop, emote, wait',
          },
          target: {
            type: Type.STRING,
            description:
              'For move_to: floor, easel, bench, mailbox, tree, lamp, puddle, sprout, books, center, or a prop id. For look_at: user, floor, easel, bench, tree, lamp, puddle, sprout, books, sun, mailbox, sky, scan_floor, survey_world, or a prop id.',
          },
          x: {
            type: Type.NUMBER,
            description: 'Optional world X coordinate for move_to or move_prop (-8 to 8).',
          },
          z: {
            type: Type.NUMBER,
            description: 'Optional world Z coordinate for move_to or move_prop (-8 to 8).',
          },
          text: { type: Type.STRING, description: 'For speak: short lowercase dialogue.' },
          emotion: { type: Type.STRING, description: 'Expression during speak or emote.' },
          gesture: {
            type: Type.STRING,
            description: 'For emote: none, hop, tilt, wave, sit, spin, shrug.',
          },
          canvas: { type: Type.STRING, description: 'For draw or stamp_template: floor or easel.' },
          template: {
            type: Type.STRING,
            description: 'For stamp_template: grid, hangman, star, or blank.',
          },
          operations: {
            type: Type.ARRAY,
            description: 'For draw: vector drawing commands in [0..1] coordinates.',
            items: {
              type: Type.OBJECT,
              properties: {
                op: {
                  type: Type.STRING,
                  description:
                    'One of: line, polyline, circle, arc, text, scribble, erase_region, clear',
                },
                x: { type: Type.NUMBER },
                y: { type: Type.NUMBER },
                x2: { type: Type.NUMBER },
                y2: { type: Type.NUMBER },
                r: { type: Type.NUMBER },
                startAngle: { type: Type.NUMBER },
                endAngle: { type: Type.NUMBER },
                points: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.ARRAY,
                    items: { type: Type.NUMBER },
                  },
                },
                value: { type: Type.STRING },
                size: { type: Type.NUMBER },
                color: { type: Type.STRING },
              },
              required: ['op'],
            },
          },
          propId: { type: Type.STRING, description: 'For interact_prop or move_prop: exact prop id.' },
          interaction: {
            type: Type.STRING,
            description: 'For interact_prop: wind, inspect, kick, roll, sip, toggle_color.',
          },
          landmark: {
            type: Type.STRING,
            description: 'For interact_landmark: tree, lamp, puddle, sprout, books, sun, or mailbox.',
          },
          propKind: {
            type: Type.STRING,
            description:
              'For spawn_prop: music_box, dice, ball, paper_plane, teacup, sticky_note, pinwheel, bell, telescope, bubble_wand, ukulele, or camera.',
          },
          noteText: {
            type: Type.STRING,
            description: 'For spawn_prop when propKind is sticky_note: short message on the note.',
          },
          timeOfDay: {
            type: Type.STRING,
            description: 'For set_atmosphere: golden (Paper), morning (Mist), or twilight (Dusk).',
          },
          weather: {
            type: Type.STRING,
            description: 'For set_atmosphere: breeze (Quiet), petals (Paper flecks), or drizzle (Ink rain).',
          },
          wearHat: {
            type: Type.BOOLEAN,
            description: 'For change_appearance: true to put beret on, false to take it off.',
          },
          hairColor: {
            type: Type.STRING,
            description: 'For change_appearance: walnut, espresso, auburn, honey, or midnight.',
          },
          outfitTheme: {
            type: Type.STRING,
            description: 'For change_appearance: sage, terracotta, cobalt, or plum.',
          },
          note: {
            type: Type.STRING,
            description: 'For write_mailbox_note: short lowercase letter to slip into the tin mailbox.',
          },
          name: { type: Type.STRING, description: 'For spawn_standee: short prop name.' },
          svg: {
            type: Type.STRING,
            description:
              'For spawn_standee: clean inline SVG string with viewBox="0 0 200 200", crisp #242329 strokes, no scripts.',
          },
          accentColor: {
            type: Type.STRING,
            description: 'For spawn_standee: optional hex accent color like #313466 or #5a2f52.',
          },
          ms: {
            type: Type.NUMBER,
            description: 'For wait (150-2400) or look_at (300-3500): duration in ms.',
          },
        },
        required: ['type'],
      },
    },
    memoryUpdate: {
      type: Type.OBJECT,
      properties: {
        addFact: {
          type: Type.STRING,
          description: 'Optional short permanent fact or learned rule, or empty string.',
        },
        diaryEntry: {
          type: Type.STRING,
          description: 'Optional one-line journal note, or empty string.',
        },
      },
    },
  },
  required: ['mood', 'steps'],
};

function getServerGeminiKey(): string | null {
  const key = process.env.GEMINI_API_KEY?.trim();
  if (!key || key === 'MY_GEMINI_API_KEY') return null;
  return key;
}

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = getServerGeminiKey();
  if (!apiKey) return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function extractBase64Image(
  dataUrl: unknown,
): { mimeType: string; data: string } | null {
  if (typeof dataUrl !== 'string' || dataUrl.length > 1_800_000) return null;
  const match = dataUrl.match(/^data:(image\/(?:jpeg|png|webp));base64,([A-Za-z0-9+/=]+)$/);
  if (!match) return null;
  return { mimeType: match[1], data: match[2] };
}

function mapThinkingLevel(level: unknown): ThinkingLevel | undefined {
  if (level === 'low') return ThinkingLevel.LOW;
  if (level === 'medium') return ThinkingLevel.MEDIUM;
  if (level === 'high') return ThinkingLevel.HIGH;
  return undefined;
}

async function generateGeminiWithRetry(
  ai: GoogleGenAI,
  model: string,
  systemInstruction: string,
  thinkingLevel: ThinkingLevel | undefined,
  parts: Array<
    | { text: string }
    | { inlineData: { mimeType: string; data: string } }
  >,
) {
  let lastError: unknown;
  const supportsThinkingLevel = /^gemini-(?:3|4)/i.test(model);

  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const config: Record<string, unknown> = {
        systemInstruction,
        responseMimeType: 'application/json',
        responseSchema: COMPANION_RESPONSE_SCHEMA,
      };
      if (supportsThinkingLevel && thinkingLevel) {
        config.thinkingConfig = { thinkingLevel };
      }

      const response = await ai.models.generateContent({
        model,
        contents: { parts },
        config,
      });
      return response.text ?? '';
    } catch (err) {
      lastError = err;
      const msg = String(err instanceof Error ? err.message : err);
      if (
        attempt === 0 &&
        (msg.includes('503') || msg.includes('429') || msg.includes('UNAVAILABLE'))
      ) {
        await new Promise((r) => setTimeout(r, 650));
        continue;
      }
      throw err;
    }
  }
  throw lastError;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '4mb' }));

  app.get('/api/health', (_req, res) => {
    const hasGeminiKey = Boolean(getServerGeminiKey());
    res.json({
      ok: true,
      hasKey: hasGeminiKey,
      hasGeminiKey,
    });
  });

  app.post('/api/companion', async (req, res) => {
    const body = req.body as Record<string, unknown> | undefined;
    if (!body || typeof body !== 'object') {
      res.status(400).json({ error: 'Invalid request body.' });
      return;
    }

    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error:
          'Gemini API key is not configured on the server. Add GEMINI_API_KEY in Settings > Secrets.',
        code: 'MISSING_API_KEY',
      });
      return;
    }

    const userInput =
      typeof body.userInput === 'string' ? body.userInput.trim().slice(0, 600) : '';
    const somaticContext =
      typeof body.somaticContext === 'string'
        ? body.somaticContext.trim().slice(0, 1200)
        : undefined;
    const worldState =
      body.worldState && typeof body.worldState === 'object' ? body.worldState : {};
    const memories = Array.isArray(body.memories)
      ? body.memories.slice(0, 40).map((m) => String(m).slice(0, 200))
      : [];
    const history = Array.isArray(body.history)
      ? body.history.slice(-24).map((h) => {
          const item = h as Record<string, unknown>;
          return `${String(item.role || 'user')}: ${String(item.text || '').slice(0, 260)}`;
        })
      : [];

    const floorImg = extractBase64Image(body.floorSnapshot);
    const easelImg = extractBase64Image(body.easelSnapshot);

    const contextPrompt = buildCompanionContextPrompt({
      worldState,
      memories,
      history,
      userInput,
      somaticContext,
    });

    const model =
      sanitizeAiStudioModelSlug(body.model) || 'gemini-4-hydrogen';
    const thinkingLevel = mapThinkingLevel(body.thinkingLevel);

    const parts: Array<
      | { text: string }
      | { inlineData: { mimeType: string; data: string } }
    > = [];

    if (floorImg) {
      parts.push({
        text: 'Attached image 1: Current FLOOR canvas with [0..1] coordinate grid overlay.',
      });
      parts.push({
        inlineData: { mimeType: floorImg.mimeType, data: floorImg.data },
      });
    }

    if (easelImg) {
      parts.push({
        text: 'Attached image 2: Current EASEL canvas with [0..1] coordinate grid overlay.',
      });
      parts.push({
        inlineData: { mimeType: easelImg.mimeType, data: easelImg.data },
      });
    }

    parts.push({ text: contextPrompt });

    const systemInstruction = buildEffectiveSystemPrompt({
      mischiefLevel: body.mischiefLevel,
      dialogueStyle: body.dialogueStyle,
      customPersonaNote: body.customPersonaNote,
    });

    try {
      const rawJson = await generateGeminiWithRetry(
        ai,
        model,
        systemInstruction,
        thinkingLevel,
        parts,
      );
      res.json({ raw: rawJson, model });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Gemini request failed.';
      console.error('[companion api error]', message);
      res.status(502).json({ error: message, code: 'UPSTREAM_ERROR' });
    }
  });

  const httpServer = http.createServer(app);

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const enableHmr =
      process.env.ENABLE_HMR === 'true' && process.env.DISABLE_HMR !== 'true';

    if (!enableHmr) {
      const noHmrClientJs = `
const sheetsMap = new Map();
export function updateStyle(id, content) {
  if (typeof document === 'undefined') return;
  let style = sheetsMap.get(id);
  if (!style) {
    style = document.createElement('style');
    style.setAttribute('type', 'text/css');
    style.setAttribute('data-vite-dev-id', id);
    style.textContent = content;
    document.head.appendChild(style);
    sheetsMap.set(id, style);
  } else {
    style.textContent = content;
  }
}
export function removeStyle(id) {
  if (typeof document === 'undefined') return;
  const style = sheetsMap.get(id);
  if (style) {
    document.head.removeChild(style);
    sheetsMap.delete(id);
  }
}
export function createHotContext() {
  const data = {};
  return {
    get data() { return data; },
    accept() {},
    acceptExports() {},
    dispose() {},
    prune() {},
    decline() {},
    invalidate() {},
    on() {},
    off() {},
    send() {},
  };
}
export function injectQuery(url, queryToInject) {
  if (!url || (!url.startsWith('.') && !url.startsWith('/'))) return url;
  const pathname = url.replace(/[?#].*$/, '');
  const { search, hash } = new URL(url, 'http://vite.local');
  return \`\${pathname}?\${queryToInject}\${search ? '&' + search.slice(1) : ''}\${hash || ''}\`;
}
const BaseElement = typeof HTMLElement !== 'undefined' ? HTMLElement : class {};
export class ErrorOverlay extends BaseElement {}
`;
      app.get('/@vite/client', (_req, res) => {
        res.type('application/javascript').send(noHmrClientJs);
      });
    }

    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: enableHmr ? { server: httpServer } : false,
        ws: enableHmr ? undefined : false,
        watch: enableHmr ? {} : null,
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);

    const shutdown = () => {
      void vite.close().finally(() => {
        httpServer.close(() => process.exit(0));
      });
    };
    process.once('SIGTERM', shutdown);
    process.once('SIGINT', shutdown);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found.');
      }
    });

    const shutdown = () => {
      httpServer.close(() => process.exit(0));
    };
    process.once('SIGTERM', shutdown);
    process.once('SIGINT', shutdown);
  }

  httpServer.on('error', (err: NodeJS.ErrnoException) => {
    if (err.code === 'EADDRINUSE') {
      console.error(`Port ${PORT} is already in use.`);
    } else {
      console.error('HTTP server error:', err);
    }
    process.exit(1);
  });

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`Mi Paper World server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
