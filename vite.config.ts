import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import path from 'path';
import {defineConfig} from 'vite';

export default defineConfig(() => {
  return {
    base: process.env.VITE_BASE_PATH || '/',
    plugins: [
      react(),
      tailwindcss(),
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
            fs.cpSync(srcAssets, distAssets, {recursive: true, force: true});
          }
        },
      },
    ],
    resolve: {
      alias: {
        '@': path.resolve(__dirname, '.'),
      },
    },
    build: {
      rollupOptions: {
        output: {
          manualChunks(id) {
            if (
              id.includes('/node_modules/react/') ||
              id.includes('/node_modules/react-dom/') ||
              id.includes('/node_modules/scheduler/')
            ) {
              return 'vendor-react';
            }
            if (
              id.includes('/node_modules/motion/') ||
              id.includes('/node_modules/framer-motion/')
            ) {
              return 'vendor-motion';
            }
            if (id.includes('/node_modules/@bjorn3/browser_wasi_shim/')) {
              return 'vendor-wasi';
            }
            if (id.includes('/node_modules/katex/')) return 'vendor-katex';
            if (id.includes('/node_modules/lucide-react/')) return 'vendor-icons';
            if (id.includes('/node_modules/@xterm/')) return 'vendor-xterm';
            if (
              id.includes('/src/engine/uorlWasmSimd128Full') ||
              id.includes('/src/engine/uorlh2WasmEngine') ||
              id.includes('/src/engine/uorlV10E8') ||
              id.includes('/src/engine/uorHopf2IWasm') ||
              id.includes('/src/engine/uorHopf2IWebGpu') ||
              id.includes('/src/engine/geometricWeightCodes') ||
              id.includes('/src/engine/uorLutLoader') ||
              id.includes('/src/engine/uorLutWasmEngine') ||
              id.includes('/src/engine/uorDistillSchema')
            ) {
              return 'engine-uor-wasm';
            }
            if (
              id.includes('/src/engine/webGpuTernaryEngine') ||
              id.includes('/src/engine/convertedUorR4Model') ||
              id.includes('/src/engine/ternaryBitPlaneKernel') ||
              id.includes('/src/engine/incrementalDecoder') ||
              id.includes('/src/engine/safetensorsConverter') ||
              id.includes('/src/engine/uorBinaryExport')
            ) {
              return 'engine-webgpu-ternary';
            }
            if (
              id.includes('/src/engine/wasmBrowserShell') ||
              id.includes('/src/engine/agentToolHarness') ||
              id.includes('/src/engine/chatRuntimeLogic') ||
              id.includes('/src/engine/browserIndexedDbFs') ||
              id.includes('/src/engine/browserVmRouter') ||
              id.includes('/src/engine/browserOpenAiGateway') ||
              id.includes('/src/engine/githubBrowserClient') ||
              id.includes('/src/engine/d11Runtime')
            ) {
              return 'engine-sandbox-tools';
            }
            if (id.includes('/src/components/CursorChatPanel')) {
              return 'ui-chat-panel';
            }
            if (
              id.includes('/src/components/GitHubPrDrawer') ||
              id.includes('/src/components/UnifiedRightInspector')
            ) {
              return 'ui-inspector-pr';
            }
            return undefined;
          },
        },
      },
    },
    server: {
      headers: {
        'Cross-Origin-Opener-Policy': 'same-origin',
        'Cross-Origin-Embedder-Policy': 'credentialless',
      },
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify—file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
    preview: {
      headers: {
        'Cross-Origin-Opener-Policy': 'same-origin',
        'Cross-Origin-Embedder-Policy': 'credentialless',
      },
    },
  };
});
