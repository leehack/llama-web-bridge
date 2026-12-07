#!/usr/bin/env node
// E10: which WebGPU adapter headless Chromium offers on this host, per flag set.
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { serveIsolated, webGpuLaunchArgs } from '../../../scripts/smoke/support.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const { chromium } = createRequire(path.join(here, '../../../package.json'))('playwright');

const base = webGpuLaunchArgs();
const flagSets = {
  bridge: base,
  bridge_swiftshader: [...base, '--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader'],
  bridge_angle_swiftshader: [...base, '--use-angle=swiftshader', '--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader'],
  bridge_vulkan_ignore_blocklist: [...base, '--ignore-gpu-blocklist', '--enable-unsafe-swiftshader'],
};

const server = await serveIsolated(here, {});
const results = {};
for (const [name, args] of Object.entries(flagSets)) {
  const browser = await chromium.launch({ args });
  try {
    const page = await browser.newPage();
    await page.goto(server.url.replace(/\/?$/, '/'), { waitUntil: 'load' }).catch(() => {});
    results[name] = await page.evaluate(async (fallback) => {
      if (!navigator.gpu) return { gpu: false };
      const out = {};
      for (const powerPreference of [undefined]) {
        const adapter = await navigator.gpu.requestAdapter(fallback ? { forceFallbackAdapter: true } : {});
        if (!adapter) return { gpu: true, adapter: null };
        out.info = { vendor: adapter.info?.vendor, architecture: adapter.info?.architecture, description: adapter.info?.description, isFallbackAdapter: adapter.info?.isFallbackAdapter };
        out.shaderF16 = adapter.features.has('shader-f16');
        out.maxBufferSize = adapter.limits.maxBufferSize;
        out.maxStorageBufferBindingSize = adapter.limits.maxStorageBufferBindingSize;
        void powerPreference;
      }
      return { gpu: true, adapter: out, crossOriginIsolated };
    }, false);
    results[`${name}_forceFallback`] = await page.evaluate(async () => {
      const adapter = await navigator.gpu?.requestAdapter({ forceFallbackAdapter: true });
      return adapter ? { vendor: adapter.info?.vendor, shaderF16: adapter.features.has('shader-f16'), maxBufferSize: adapter.limits.maxBufferSize } : null;
    });
    results[`${name}_version`] = browser.version();
  } catch (error) {
    results[name] = { error: String(error) };
  } finally {
    await browser.close();
  }
}
await server.close?.();
console.log(JSON.stringify({ platform: process.platform, results }, null, 1));
