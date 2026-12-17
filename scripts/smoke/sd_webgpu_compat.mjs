#!/usr/bin/env node
// Real-model WebGPU smoke of the stable-diffusion.cpp core against browsers whose
// adapter limits or WGSL language features differ from the host's (#443): a
// 2^32 `maxBufferSize` (Chromium 141) and no `subgroup_id` (Chromium 134-143).

import fsp from 'node:fs/promises';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

import { PINNED, psnr, readPpm } from './image_generation.mjs';
import {
  ensure,
  env,
  isDirectory,
  isFile,
  parseSmokeArgs,
  resolvePath,
  resolvePinnedFile,
  runMain,
  runPollingPlaywright,
  stageFile,
  webGpuLaunchArgs,
  withServer,
  withTempDir,
  writeStdout,
} from './support.mjs';
import { SUBGROUP_WGSL } from './subgroup_id.mjs';

const DESCRIPTION = 'Real-model SDXS smoke of the stable-diffusion.cpp WebGPU core with the adapter limits and WGSL features of older Chromium builds.';
const CHANNEL = 'sd-webgpu-compat-smoke';
const PROBE_FILENAME = 'sd-compat-probe.js';
const PROMPT = 'a red fox in autumn leaves';
const BRIDGE_FILES = ['llama_webgpu_image_bridge.js', 'llama_webgpu_image_bridge_worker.js'];
const CORE_FILES = ['sd_webgpu_core.js', 'sd_webgpu_core.wasm'];
const WORKER_FILENAME = 'llama_webgpu_image_bridge_worker.js';
const GIB_4 = 4294967296;
export const CASES = Object.freeze({
  native: { maxBufferSize: null, hideSubgroupId: false },
  'max-buffer-4g-no-subgroup-id': { maxBufferSize: GIB_4, hideSubgroupId: true },
});
const SHADERS_ON_CPU_FALLBACK = 2;

// Imported first by the page and by the bridge worker, which creates its own
// GPU objects out of reach of Playwright's init scripts. The core is told the
// overridden limit, while device creation requests only what the adapter has.
export function renderProbe({ maxBufferSize, hideSubgroupId }) {
  return `
const channel = new BroadcastChannel('${CHANNEL}');
const gpu = navigator.gpu;
if (gpu) {
  const native = [...gpu.wgslLanguageFeatures];
  globalThis.__nativeSubgroupId = native.includes('subgroup_id');
  if (${hideSubgroupId}) {
    Object.defineProperty(gpu, 'wgslLanguageFeatures', {
      value: new Set(native.filter((name) => name !== 'subgroup_id')),
    });
  }
  const requestAdapter = GPU.prototype.requestAdapter;
  GPU.prototype.requestAdapter = async function (...args) {
    const adapter = await requestAdapter.apply(this, args);
    if (adapter && ${maxBufferSize}) {
      const real = adapter.limits;
      const realMaxBufferSize = real.maxBufferSize;
      Object.defineProperty(adapter, 'limits', {
        value: new Proxy(real, {
          get(target, name) {
            if (name === 'maxBufferSize') return ${maxBufferSize};
            const value = Reflect.get(target, name, target);
            return typeof value === 'function' ? value.bind(target) : value;
          },
        }),
      });
      Object.defineProperty(adapter, '__realMaxBufferSize', { value: realMaxBufferSize });
    }
    if (adapter) channel.postMessage({ maxBufferSize: adapter.limits.maxBufferSize });
    return adapter;
  };
  const requestDevice = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (descriptor, ...rest) {
    const limits = descriptor?.requiredLimits;
    if (limits && this.__realMaxBufferSize !== undefined && limits.maxBufferSize > this.__realMaxBufferSize) {
      descriptor = { ...descriptor, requiredLimits: { ...limits, maxBufferSize: this.__realMaxBufferSize } };
    }
    const device = await requestDevice.call(this, descriptor, ...rest);
    device.addEventListener('uncapturederror', (event) => channel.postMessage({ error: event.error.message }));
    device.lost.then((info) => {
      if (info.reason !== 'destroyed') channel.postMessage({ error: 'device lost: ' + info.message });
    });
    return device;
  };
  const createShaderModule = GPUDevice.prototype.createShaderModule;
  GPUDevice.prototype.createShaderModule = function (descriptor) {
    const module = createShaderModule.call(this, descriptor);
    channel.postMessage({ subgroup: ${SUBGROUP_WGSL}.test(descriptor.code) });
    module.getCompilationInfo().then((info) => {
      for (const message of info.messages) {
        if (message.type === 'error') channel.postMessage({ error: message.message });
      }
    });
    return module;
  };
}
`;
}

export function renderHarness() {
  return `
<!doctype html>
<meta charset="utf-8">
<title>llama-web-bridge SD WebGPU compat smoke</title>
<script type="module">
import '/${PROBE_FILENAME}';
const shaders = { total: 0, subgroup: 0 };
const deviceErrors = [];
const limits = [];
let abort;
const aborted = new Promise((_, reject) => { abort = reject; });
aborted.catch(() => {});
const settle = (promise) => Promise.race([promise, aborted]);
new BroadcastChannel('${CHANNEL}').onmessage = ({ data }) => {
  if (data.error !== undefined) {
    deviceErrors.push(data.error);
    abort(new Error('device error: ' + data.error));
  } else if (data.maxBufferSize !== undefined) {
    limits.push(data.maxBufferSize);
  } else {
    shaders.total += 1;
    if (data.subgroup) shaders.subgroup += 1;
  }
};
const base64 = (bytes) => {
  let text = '';
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(text);
};
const result = { ok: false, shaders, deviceErrors, limits };
let bridge = null;
try {
  const adapter = await navigator.gpu?.requestAdapter();
  result.adapterSubgroups = Boolean(adapter?.features.has('subgroups'));
  result.nativeSubgroupId = Boolean(globalThis.__nativeSubgroupId);
  result.userAgent = navigator.userAgent;
  const { LlamaWebGpuImageBridge } = await import('/bridge/llama_webgpu_image_bridge.js');
  bridge = new LlamaWebGpuImageBridge({ assetBaseUrl: '/bridge/' });
  const capabilities = await bridge.getImageGenerationCapabilities();
  result.supported = capabilities.supported;
  result.unsupportedReasons = capabilities.unsupportedReasons;
  window.__smokeStage = 'prefetch';
  await settle(bridge.prefetchImageModel('/models/sdxs.gguf'));
  window.__smokeStage = 'load';
  const load = await settle(bridge.loadImageModel({ files: { model: '/models/sdxs.gguf' } }));
  result.loadMs = load.loadMs;
  const generate = () => settle(bridge.generateImage({ prompt: ${JSON.stringify(PROMPT)}, seed: 42, steps: 1, width: 512, height: 512 }));
  window.__smokeStage = 'generate';
  const cold = await generate();
  window.__smokeStage = 'generate-warm';
  const warm = await generate();
  result.coldMs = cold.generationMs;
  result.warmMs = warm.generationMs;
  result.image = { width: warm.width, height: warm.height, channels: warm.channels, pixels: base64(warm.pixels) };
  result.ok = true;
} catch (error) {
  result.error = String(error?.message ?? error);
  if (error?.cause) result.cause = String(error.cause?.stack ?? error.cause);
} finally {
  await Promise.race([
    bridge?.dispose().catch(() => {}),
    new Promise((resolve) => setTimeout(resolve, 5000)),
  ]);
  await new Promise((resolve) => setTimeout(resolve, 500));
  window.__smokeResult = result;
}
</script>
`;
}

export function validateRun({ caseName, result, psnr: measured, minPsnr }) {
  const failures = [];
  const check = (condition, message) => {
    if (!condition) failures.push(`${caseName}: ${message}`);
  };
  check(result.ok === true, `harness failed: ${result.error}`);
  check(result.deviceErrors?.length === 0, `device errors: ${result.deviceErrors?.slice(0, 3).join(' | ')}`);
  if (result.ok !== true) return failures;
  check(result.shaders.total > SHADERS_ON_CPU_FALLBACK,
    `${result.shaders.total} shader modules: the model ran on the CPU backend`);
  if (caseName === 'native' && result.adapterSubgroups && result.nativeSubgroupId) {
    check(result.shaders.subgroup > 0, 'no subgroup shaders although the browser has subgroup_id');
  } else {
    check(result.shaders.subgroup === 0, `${result.shaders.subgroup} shaders use subgroups without subgroup_id`);
  }
  if (CASES[caseName].maxBufferSize !== null) {
    check(result.limits.includes(CASES[caseName].maxBufferSize),
      `the adapter did not report maxBufferSize ${CASES[caseName].maxBufferSize}: ${JSON.stringify(result.limits)}`);
  }
  check(measured >= minPsnr, `PSNR ${measured.toFixed(2)} dB < ${minPsnr} dB against the native reference`);
  return failures;
}

export function parseArgs(argv) {
  return parseSmokeArgs(argv, {
    prog: 'sd_webgpu_compat.mjs',
    description: DESCRIPTION,
    options: [
      { flag: '--dist-dir', type: 'path', default: () => env.path('BRIDGE_DIST_DIR', 'dist') },
      { flag: '--sdxs-model', type: 'path', default: () => null, help: 'SDXS GGUF (default: pinned download).' },
      {
        flag: '--model-cache-dir',
        type: 'path',
        default: () => env.path('LLAMA_WEBGPU_IMAGE_MODEL_CACHE', '~/.cache/llama-web-bridge/image-smoke-models'),
      },
      { flag: '--sdxs-reference', type: 'path', required: true, help: 'Native SDXS image for seed 42, 1 step, 512x512 as binary PPM.' },
      { flag: '--case', type: 'string', choices: ['all', ...Object.keys(CASES)], default: () => 'all' },
      { flag: '--min-psnr', type: 'float', default: () => 40 },
      {
        flag: '--browser-executable',
        type: 'path',
        default: () => null,
        help: 'Chromium executable; defaults to the Playwright headless shell.',
      },
      { flag: '--timeout-ms', type: 'int', default: () => 600000 },
      { flag: '--artifacts-dir', type: 'path', default: () => null },
    ],
  });
}

export async function main(argv = process.argv.slice(2)) {
  const args = parseArgs(argv);
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
  const distDir = resolvePath(args.distDir);
  ensure(isDirectory(distDir), `dist directory does not exist: ${distDir}`);
  for (const name of CORE_FILES) ensure(isFile(path.join(distDir, name)), `missing ${name} in ${distDir}`);
  const artifactsDir = args.artifactsDir !== null ? resolvePath(args.artifactsDir) : null;
  const reference = readPpm(await fsp.readFile(resolvePath(args.sdxsReference)));
  const model = await resolvePinnedFile({
    filePath: args.sdxsModel !== null ? resolvePath(args.sdxsModel) : null,
    url: PINNED.sdxs.url,
    expectedSha256: PINNED.sdxs.sha256,
    cacheDir: args.modelCacheDir,
    label: 'SDXS model',
  });
  const { chromium } = await import('playwright');
  const launchBrowser = () => chromium.launch({
    args: webGpuLaunchArgs(),
    ...(args.browserExecutable !== null && { executablePath: resolvePath(args.browserExecutable) }),
  });
  const caseNames = args.case === 'all' ? Object.keys(CASES) : [args.case];

  const runs = await withTempDir('sd-webgpu-compat-', async (webRoot) => {
    await fsp.mkdir(path.join(webRoot, 'bridge'));
    await fsp.mkdir(path.join(webRoot, 'models'));
    for (const name of BRIDGE_FILES) await stageFile(path.join(root, 'js', name), path.join(webRoot, 'bridge', name));
    for (const name of CORE_FILES) await stageFile(path.join(distDir, name), path.join(webRoot, 'bridge', name));
    await stageFile(model, path.join(webRoot, 'models', 'sdxs.gguf'));
    const workerPath = path.join(webRoot, 'bridge', WORKER_FILENAME);
    const workerSource = await fsp.readFile(workerPath, 'utf8');
    // stageFile may hard-link the checked-in worker, so replace the link instead of writing through it.
    await fsp.rm(workerPath);
    await fsp.writeFile(workerPath, `import '/${PROBE_FILENAME}';\n${workerSource}`);
    await fsp.writeFile(path.join(webRoot, 'index.html'), renderHarness());
    return withServer(webRoot, async (url) => {
      const results = [];
      for (const caseName of caseNames) {
        await fsp.writeFile(path.join(webRoot, PROBE_FILENAME), renderProbe(CASES[caseName]));
        const result = await runPollingPlaywright(url, args.timeoutMs, artifactsDir, {
          artifactPrefix: `sd-webgpu-compat-${caseName}`,
          stageMarker: 'SD_COMPAT_STAGE',
          stagePrefix: caseName,
          launchBrowser,
        });
        delete result.console;
        results.push({ caseName, result });
      }
      return results;
    });
  });

  const failures = [];
  const summary = runs.map(({ caseName, result }) => {
    const image = result.image;
    delete result.image;
    let measured = Number.NEGATIVE_INFINITY;
    if (image) {
      ensure(image.width === reference.width && image.height === reference.height && image.channels === 3,
        `${caseName}: ${image.width}x${image.height}x${image.channels}`);
      measured = psnr(reference.pixels, Buffer.from(image.pixels, 'base64'));
    }
    failures.push(...validateRun({ caseName, result, psnr: measured, minPsnr: args.minPsnr }));
    return { caseName, psnr: Number(measured.toFixed(2)), ...result };
  });
  writeStdout(`${JSON.stringify(summary, null, 2)}\n`);
  for (const failure of failures) process.stderr.write(`sd_webgpu_compat browser smoke: ${failure}\n`);
  return failures.length ? 1 : 0;
}

if (import.meta.main) await runMain('sd_webgpu_compat', main);
