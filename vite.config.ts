import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import path from 'path';
import { defineConfig } from 'vite';
import { VitePWA } from 'vite-plugin-pwa';

function copyOrtWasmRuntimeFiles(targetDir: string): void {
  const sourceDirs = [
    path.resolve(__dirname, 'node_modules/onnxruntime-web/dist'),
    path.resolve(__dirname, 'node_modules/@huggingface/transformers/dist'),
  ];
  fs.mkdirSync(targetDir, { recursive: true });
  for (const srcDir of sourceDirs) {
    if (!fs.existsSync(srcDir)) continue;
    for (const entry of fs.readdirSync(srcDir)) {
      if (!/\.wasm$/i.test(entry) && !/^ort-wasm.*\.mjs$/i.test(entry)) {
        continue;
      }
      const srcPath = path.join(srcDir, entry);
      const dstPath = path.join(targetDir, entry);
      try {
        const srcStat = fs.statSync(srcPath);
        if (!srcStat.isFile()) continue;
        if (fs.existsSync(dstPath)) {
          const dstStat = fs.statSync(dstPath);
          if (dstStat.size === srcStat.size && dstStat.mtimeMs >= srcStat.mtimeMs) {
            continue;
          }
        }
        fs.copyFileSync(srcPath, dstPath);
      } catch {
        /* ignore transient copy errors */
      }
    }
  }
}

export default defineConfig(() => {
  return {
    plugins: [
      react(),
      tailwindcss(),
      VitePWA({
        registerType: 'autoUpdate',
        includeAssets: [
          'icon.svg',
          'apple-touch-icon.png',
          'pwa-192x192.png',
          'pwa-512x512.png',
          'pwa-maskable-512x512.png',
        ],
        manifest: {
          id: '/',
          name: 'Mi — Embodied Paper World',
          short_name: 'Mi',
          description:
            'Interactive 3D sketchbook world with Mi’s on-device embodied neural brain and Cloud Gemini.',
          theme_color: '#f8f7f3',
          background_color: '#f8f7f3',
          display: 'standalone',
          scope: '/',
          start_url: '/',
          icons: [
            {
              src: '/pwa-192x192.png',
              sizes: '192x192',
              type: 'image/png',
              purpose: 'any',
            },
            {
              src: '/pwa-512x512.png',
              sizes: '512x512',
              type: 'image/png',
              purpose: 'any',
            },
            {
              src: '/pwa-maskable-512x512.png',
              sizes: '512x512',
              type: 'image/png',
              purpose: 'maskable',
            },
          ],
        },
        workbox: {
          globPatterns: ['**/*.{js,css,html,ico,png,svg,woff,woff2}'],
          maximumFileSizeToCacheInBytes: 8 * 1024 * 1024,
          runtimeCaching: [
            {
              urlPattern: /^https:\/\/fonts\.googleapis\.com\/.*/i,
              handler: 'CacheFirst',
              options: {
                cacheName: 'google-fonts-cache',
                expiration: {
                  maxEntries: 10,
                  maxAgeSeconds: 60 * 60 * 24 * 365,
                },
                cacheableResponse: {
                  statuses: [0, 200],
                },
              },
            },
            {
              urlPattern: /^https:\/\/fonts\.gstatic\.com\/.*/i,
              handler: 'CacheFirst',
              options: {
                cacheName: 'gstatic-fonts-cache',
                expiration: {
                  maxEntries: 10,
                  maxAgeSeconds: 60 * 60 * 24 * 365,
                },
                cacheableResponse: {
                  statuses: [0, 200],
                },
              },
            },
          ],
        },
        devOptions: {
          enabled: true,
          type: 'module',
        },
      }),
      // Copies ONNX Runtime WebAssembly binaries (*.wasm) and loaders (ort-wasm*.mjs)
      // locally into /ort/ (public/ort in dev, dist/ort in build) so Android APKs never
      // need to fetch WASM runtimes from external CDNs.
      {
        name: 'bundle-ort-wasm-runtime',
        buildStart(): void {
          copyOrtWasmRuntimeFiles(path.resolve(__dirname, 'public/ort'));
        },
        configureServer(server): void {
          const publicOrtDir = path.resolve(__dirname, 'public/ort');
          copyOrtWasmRuntimeFiles(publicOrtDir);
          server.middlewares.use('/ort', (req, res, next) => {
            const rawUrl = (req.url ?? '').split('?')[0].split('#')[0];
            const fileName = path.basename(rawUrl);
            if (!fileName || (!fileName.endsWith('.wasm') && !fileName.endsWith('.mjs'))) {
              next();
              return;
            }
            const fullPath = path.join(publicOrtDir, fileName);
            if (!fs.existsSync(fullPath)) {
              next();
              return;
            }
            const stat = fs.statSync(fullPath);
            res.setHeader(
              'Content-Type',
              fileName.endsWith('.wasm') ? 'application/wasm' : 'application/javascript; charset=utf-8',
            );
            res.setHeader('Content-Length', String(stat.size));
            res.setHeader('Cache-Control', 'public, max-age=31536000, immutable');
            if (req.method === 'HEAD') {
              res.end();
              return;
            }
            fs.createReadStream(fullPath).pipe(res);
          });
        },
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const distDir = path.resolve(__dirname, 'dist');
          if (fs.existsSync(distDir)) {
            copyOrtWasmRuntimeFiles(path.resolve(distDir, 'ort'));
          }
        },
      },
      // Copies src/assets into dist/ so root-relative URLs like
      // "/src/assets/images/..." (e.g. generate_image output) still resolve
      // in production builds. Do not remove.
      {
        name: 'copy-unbundled-src-assets',
        apply: 'build',
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const distDir = path.resolve(__dirname, 'dist');
          const srcAssets = path.resolve(__dirname, 'src/assets');
          const distAssets = path.resolve(distDir, 'src/assets');
          if (fs.existsSync(distDir) && fs.existsSync(srcAssets)) {
            fs.cpSync(srcAssets, distAssets, { recursive: true, force: true });
          }
        },
      },
    ],
    resolve: {
      alias: {
        '@': path.resolve(__dirname, '.'),
      },
    },
    server: {
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify—file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
  };
});
