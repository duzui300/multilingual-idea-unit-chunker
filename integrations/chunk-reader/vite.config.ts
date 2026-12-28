import { copyFileSync, mkdirSync, readdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build as esbuild } from 'esbuild';
import { defineConfig, type Plugin } from 'vite';

const rootDir = fileURLToPath(new URL('.', import.meta.url));
const distDir = resolve(rootDir, 'dist');

/**
 * Content scripts in Manifest V3 are classic scripts, so they cannot contain
 * static `import` statements. Vite's multi-entry build would hoist shared
 * modules into separate chunks, which would break content.js. We therefore
 * bundle content/background with esbuild (IIFE) and let Vite own the popup.
 */
async function bundleExtensionScripts(): Promise<void> {
  mkdirSync(distDir, { recursive: true });

  await Promise.all([
    esbuild({
      entryPoints: [resolve(rootDir, 'src/content/content.ts')],
      outfile: resolve(distDir, 'content.js'),
      bundle: true,
      format: 'iife',
      target: 'chrome105',
      minify: true,
      sourcemap: false,
      logLevel: 'silent'
    }),
    esbuild({
      entryPoints: [resolve(rootDir, 'src/background/service-worker.ts')],
      outfile: resolve(distDir, 'service-worker.js'),
      bundle: true,
      format: 'iife',
      target: 'chrome105',
      minify: true,
      sourcemap: false,
      logLevel: 'silent'
    })
  ]);

  copyFileSync(resolve(rootDir, 'manifest.json'), resolve(distDir, 'manifest.json'));
  copyFileSync(resolve(rootDir, 'src/content/content.css'), resolve(distDir, 'content.css'));
}

function collectSourceFiles(directory: string): string[] {
  const files: string[] = [];

  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const fullPath = resolve(directory, entry.name);
    if (entry.isDirectory()) {
      files.push(...collectSourceFiles(fullPath));
    } else if (/\.(ts|css|html)$/.test(entry.name)) {
      files.push(fullPath);
    }
  }

  return files;
}

function extensionBundlerPlugin(): Plugin {
  return {
    name: 'chunk-reader-extension-bundler',
    buildStart() {
      // Rollup only watches the popup graph; register the esbuild entries and
      // all source files so `vite build --watch` also rebuilds the scripts.
      for (const file of collectSourceFiles(resolve(rootDir, 'src'))) {
        this.addWatchFile(file);
      }
      this.addWatchFile(resolve(rootDir, 'manifest.json'));
    },
    async writeBundle() {
      await bundleExtensionScripts();
    }
  };
}

export default defineConfig({
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    target: 'chrome105',
    rollupOptions: {
      input: {
        popup: resolve(rootDir, 'src/popup/popup.html')
      }
    }
  },
  plugins: [extensionBundlerPlugin()]
});
