import 'dotenv/config';
import express from 'express';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import {
  buildCloudConversationPayload,
  buildEffectiveSystemPrompt,
} from './src/ai/promptBuilder.ts';
import {
  COGNITIVE_ACTIONS,
  COGNITIVE_MOODS,
  COGNITIVE_TARGETS,
} from './src/brain/cognitiveJsonSchema.ts';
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

// Compact JSON response schema unified with Native Slot 1 & mi_yumi_dataset_v2.jsonl
const COMPACT_COGNITIVE_RESPONSE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    th: {
      type: Type.STRING,
      description: 'Short private inner thought (under 15 words).',
    },
    m: {
      type: Type.STRING,
      enum: [...COGNITIVE_MOODS],
      description: 'Current mood: happy, shy, curious, cozy, sleepy, pouty, or excited.',
    },
    a: {
      type: Type.STRING,
      enum: [...COGNITIVE_ACTIONS],
      description: 'Physical action in the clearing, or none.',
    },
    t: {
      type: Type.STRING,
      enum: [...COGNITIVE_TARGETS],
      description: 'World target for the action, or none.',
    },
    mem: {
      type: Type.STRING,
      description: 'Short fact to remember, or empty string "".',
    },
    r: {
      type: Type.STRING,
      description: 'Short lowercase direct reply, or empty string "" when a silent action says enough.',
    },
  },
  required: ['th', 'm', 'a', 't', 'mem', 'r'],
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
  contents: Array<{
    role: 'user' | 'model';
    parts: Array<
      | { text: string }
      | { inlineData: { mimeType: string; data: string } }
    >;
  }>,
) {
  let lastError: unknown;
  const supportsThinkingLevel = /^gemini-(?:3|4)/i.test(model);

  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const config: Record<string, unknown> = {
        systemInstruction,
        responseMimeType: 'application/json',
        responseSchema: COMPACT_COGNITIVE_RESPONSE_SCHEMA,
      };
      if (supportsThinkingLevel && thinkingLevel) {
        config.thinkingConfig = { thinkingLevel };
      }

      const response = await ai.models.generateContent({
        model,
        contents,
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
    const headerInput =
      body.dynamicHeader && typeof body.dynamicHeader === 'object'
        ? (body.dynamicHeader as {
            near?: string | null;
            mood?: string | null;
            sees?: string | null;
            recalled?: string | null;
            surprisePct?: number | null;
            returnNote?: string | null;
            verifiedFact?: string | null;
          })
        : {};
    const rawHistory = Array.isArray(body.history)
      ? body.history.slice(-6).map((h) => {
          const item = h as Record<string, unknown>;
          return {
            role: String(item.role || 'user'),
            text: String(item.text || '').slice(0, 260),
          };
        })
      : [];

    const floorImg = extractBase64Image(body.floorSnapshot);
    const easelImg = extractBase64Image(body.easelSnapshot);

    const cloudPayload = buildCloudConversationPayload({
      headerInput,
      history: rawHistory,
      userInput,
    });

    const model =
      sanitizeAiStudioModelSlug(body.model) || 'gemini-4-hydrogen';
    const thinkingLevel = mapThinkingLevel(body.thinkingLevel);

    const contents: Array<{
      role: 'user' | 'model';
      parts: Array<
        | { text: string }
        | { inlineData: { mimeType: string; data: string } }
      >;
    }> = [];

    for (const msg of cloudPayload.historyMessages) {
      contents.push({
        role: msg.role === 'user' ? 'user' : 'model',
        parts: [{ text: msg.content }],
      });
    }

    const currentParts: Array<
      | { text: string }
      | { inlineData: { mimeType: string; data: string } }
    > = [];
    if (floorImg) {
      currentParts.push({
        inlineData: { mimeType: floorImg.mimeType, data: floorImg.data },
      });
    }
    if (easelImg) {
      currentParts.push({
        inlineData: { mimeType: easelImg.mimeType, data: easelImg.data },
      });
    }
    currentParts.push({ text: cloudPayload.currentUserMessage });
    contents.push({ role: 'user', parts: currentParts });

    const systemInstruction = buildEffectiveSystemPrompt();

    try {
      const rawJson = await generateGeminiWithRetry(
        ai,
        model,
        systemInstruction,
        thinkingLevel,
        contents,
      );
      res.json({
        raw: rawJson,
        model,
        messages: [
          { role: 'system', content: systemInstruction },
          ...cloudPayload.historyMessages,
          { role: 'user', content: cloudPayload.currentUserMessage },
        ],
      });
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
