#!/usr/bin/env node
// Browser smoke for the image generation entry (llama_webgpu_image_bridge.js).

import fs from 'node:fs/promises';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

import {
  ensure,
  isFile,
  resolvePinnedFile,
  stageFile,
  webGpuLaunchArgs,
  withServer,
  withTempDir,
} from './support.mjs';

const USAGE = `Usage: node scripts/smoke/image_generation.mjs [--dist-dir DIR] [--gpu ...]

Model-free cases (any Chromium, the default): a launch with WebGPU disabled reports
image generation unsupported, rejects loadImageModel with code UNSUPPORTED and
never requests sd_webgpu_core.*, while prefetch, size and range reads of a
small file still work through the worker's OPFS store.

--gpu adds the WebGPU cases, which need an adapter with shader-f16: SDXS
prefetched into OPFS, loaded and generated (seed 42, 1 step, 512x512) with a
PSNR check against the native reference image; unload and reload from OPFS
reproduce the same pixels; SD-Turbo with TAESD (4 steps) is cancelled between
steps through an AbortSignal and through cancelImageGeneration(), then
generates and matches its native reference.

  --dist-dir DIR          sd_webgpu_core.{js,wasm} (default: dist)
  --stale-core-dir DIR    assert a published older SD core is rejected (requires WebGPU)
  --gpu                   run the WebGPU cases
  --sdxs-model PATH       SDXS GGUF (default: pinned download)
  --sdxs-reference PPM    native SDXS image for the same request (required with --gpu)
  --turbo-model PATH      SD-Turbo GGUF (default: pinned download)
  --taesd PATH            TAESD safetensors (default: pinned download)
  --turbo-reference PPM   native SD-Turbo+TAESD image (required with --gpu)
  --full-vae              also generate SD-Turbo with its full VAE (requires --gpu)
  --full-vae-reference PPM      native Metal full-VAE SD-Turbo image (required with --full-vae)
  --full-vae-cpu-reference PPM  also report PSNR against the native CPU full-VAE image
  --model-cache-dir DIR   download cache (default: ${'~/.cache/llama-web-bridge/image-smoke-models'})
  --min-psnr DB           (default: 40)
  --out-dir DIR           write the generated images as PPM
  --timeout-ms MS         per browser step (default: 600000)`;

// The files of llamadart's image validation profiles.
export const PINNED = {
  sdxs: {
    url: 'https://huggingface.co/concedo/sdxs-512-tinySDdistilled-GGUF/resolve/3144d898d61492f8382ffcabec055733fc5b2a0e/sdxs-512-tinySDdistilled_Q8_0.gguf',
    sha256: '409ab23582ee074c6b9d5395784fc0741b0599fb9d138686c69087c71678eb6a',
  },
  turbo: {
    url: 'https://huggingface.co/Green-Sky/SD-Turbo-GGUF/resolve/19a31586d02d64a73b4419bc193b3ecfaf38e1f0/sd_turbo-f16-q8_0.gguf',
    sha256: 'd50be7655f0a554cf8041c145d88b210bd5f3c545423119dee62ae08cae51580',
  },
  taesd: {
    url: 'https://huggingface.co/madebyollin/taesd/resolve/614f76814bbe30edbe2e627ace1c2234c81a2c0e/diffusion_pytorch_model.safetensors',
    sha256: 'db169d69145ec4ff064e49d99c95fa05d3eb04ee453de35824a6d0f325513549',
  },
};
const PROMPT = 'a red fox in autumn leaves';
const BRIDGE_FILES = ['llama_webgpu_image_bridge.js', 'llama_webgpu_image_bridge_worker.js'];
const CORE_FILES = ['sd_webgpu_core.js', 'sd_webgpu_core.wasm'];
const SMALL_FILE_BYTES = 3 * 1024 * 1024 + 17;

const INDEX_HTML = `<!doctype html>
<script type="module">
import { LlamaWebGpuImageBridge, ImageGenerationError } from '/bridge/llama_webgpu_image_bridge.js';
window.ImageGenerationError = ImageGenerationError;
window.LlamaWebGpuImageBridge = LlamaWebGpuImageBridge;
window.newBridge = (config) => new LlamaWebGpuImageBridge({ assetBaseUrl: '/bridge/', ...config });
window.bridge = window.newBridge();
window.errorOf = async (promise) => {
  try {
    await promise;
    return null;
  } catch (error) {
    return { name: error.name, code: error.code ?? null, reasons: error.unsupportedReasons ?? null, message: error.message };
  }
};
window.base64 = (bytes) => {
  let text = '';
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(text);
};
window.pageReady = true;
</script>`;

export function readPpm(bytes) {
  const header = [];
  let pos = 0;
  while (header.length < 4) {
    while (/\s/.test(String.fromCharCode(bytes[pos]))) pos += 1;
    let token = '';
    while (!/\s/.test(String.fromCharCode(bytes[pos]))) token += String.fromCharCode(bytes[pos++]);
    header.push(token);
  }
  ensure(header[0] === 'P6' && header[3] === '255', 'reference must be a binary 8-bit PPM');
  const [width, height] = [Number(header[1]), Number(header[2])];
  return { width, height, pixels: bytes.subarray(pos + 1, pos + 1 + width * height * 3) };
}

export function psnr(reference, pixels) {
  ensure(reference.length === pixels.length, `image has ${pixels.length} bytes, reference ${reference.length}`);
  let squared = 0;
  for (let i = 0; i < reference.length; i += 1) squared += (reference[i] - pixels[i]) ** 2;
  const mse = squared / reference.length;
  return mse === 0 ? Infinity : 10 * Math.log10((255 * 255) / mse);
}

export async function withPage(webRoot, launchArgs, timeoutMs, run, { launchPersistentContext } = {}) {
  const launch = launchPersistentContext
    ?? (async (profileDir, options) => (await import('playwright')).chromium.launchPersistentContext(profileDir, options));
  const requests = [];
  return withTempDir('image-smoke-profile-', (profileDir) => withServer(webRoot, async (url) => {
    const context = await launch(profileDir, { args: launchArgs });
    try {
      const page = context.pages()[0] ?? await context.newPage();
      page.setDefaultTimeout(timeoutMs);
      const consoleLines = [];
      page.on('console', (message) => consoleLines.push(`${message.type()}: ${message.text()}`));
      page.on('pageerror', (error) => consoleLines.push(`pageerror: ${error.message}`));
      await page.goto(url);
      await page.waitForFunction(() => window.pageReady === true);
      try {
        return await run(page, requests);
      } catch (error) {
        error.message += consoleLines.length > 0 ? `\nconsole:\n${consoleLines.slice(-20).join('\n')}` : '';
        throw error;
      }
    } finally {
      await context.close();
    }
  }, { onRequest: (req) => requests.push(req.url) }));
}

export async function clearOriginOpfs(page) {
  await page.evaluate(async () => {
    const root = await navigator.storage.getDirectory();
    for await (const name of root.keys()) await root.removeEntry(name, { recursive: true });
  });
}

const coreRequests = (requests) => requests.filter((url) => /\/sd_webgpu_core\./.test(url));

// Headless Chromium may keep navigator.gpu without an adapter, and a hosted
// runner may grant a SwiftShader adapter without shader-f16.
const GPU_REASONS = ['WEBGPU_UNAVAILABLE', 'WEBGPU_ADAPTER_UNAVAILABLE', 'SHADER_F16_UNAVAILABLE'];

async function modelFreeCases(webRoot, timeoutMs) {
  return withPage(webRoot, ['--disable-blink-features=WebGPU'], timeoutMs, async (page, requests) => {
    const result = await page.evaluate(async ({ smallBytes }) => {
      const capabilities = await bridge.getImageGenerationCapabilities();
      const generateBeforeLoad = await errorOf(bridge.generateImage({ prompt: 'x' }));
      const load = await errorOf(bridge.loadImageModel({ files: { model: '/models/missing.gguf' } }));
      const first = await bridge.prefetchImageModel('/models/small.bin');
      const second = await bridge.prefetchImageModel('/models/small.bin');
      const size = await bridge.imageModelSize('/models/small.bin');
      const missingSize = await bridge.imageModelSize('/models/absent.bin');
      const range = Array.from(await bridge.readImageModelRange('/models/small.bin', smallBytes - 5, 5));
      const pastEnd = await errorOf(bridge.readImageModelRange('/models/small.bin', smallBytes - 4, 5));
      const notStored = await errorOf(bridge.readImageModelRange('/models/absent.bin', 0, 1));
      const missingDownload = await errorOf(bridge.prefetchImageModel('/models/absent.bin'));
      const aborted = new AbortController();
      aborted.abort();
      const abortedPrefetch = await errorOf(bridge.prefetchImageModel('/models/small.bin', { signal: aborted.signal }));
      await bridge.dispose();
      const afterDispose = await errorOf(bridge.imageModelSize('/models/small.bin'));
      return {
        capabilities, supportsFullVaeDecode: LlamaWebGpuImageBridge.supportsFullVaeDecode, generateBeforeLoad, load, first, second, size, missingSize, range,
        pastEnd, notStored, missingDownload, abortedPrefetch, afterDispose,
      };
    }, { smallBytes: SMALL_FILE_BYTES });
    const tail = [...Array(5).keys()].map((i) => (SMALL_FILE_BYTES - 5 + i) % 251);
    const { capabilities } = result;
    ensure(capabilities.imageGenerationApiVersion === 1, 'capabilities report API version 1');
    ensure(result.supportsFullVaeDecode === true, 'the bridge exposes the full-VAE decode static');
    ensure(capabilities.fullVaeDecode === true, 'capabilities report full-VAE decode support');
    ensure(capabilities.supported === false, 'a launch without WebGPU is unsupported');
    const gpuReasons = capabilities.unsupportedReasons.filter((reason) => GPU_REASONS.includes(reason));
    ensure(gpuReasons.length === 1, `one WebGPU reason reported: ${capabilities.unsupportedReasons}`);
    ensure(capabilities.worker && capabilities.opfs, 'the page has Worker and OPFS');
    ensure(result.generateBeforeLoad?.code === 'NO_MODEL_LOADED', `generate before load: ${JSON.stringify(result.generateBeforeLoad)}`);
    ensure(result.load?.code === 'UNSUPPORTED' && result.load.reasons.includes(gpuReasons[0]), `load: ${JSON.stringify(result.load)}`);
    ensure(result.first.downloaded === true && result.first.bytes === SMALL_FILE_BYTES, `first prefetch: ${JSON.stringify(result.first)}`);
    ensure(result.second.downloaded === false && result.second.bytes === SMALL_FILE_BYTES, `second prefetch: ${JSON.stringify(result.second)}`);
    ensure(result.size === SMALL_FILE_BYTES && result.missingSize === null, 'imageModelSize reports the stored size');
    ensure(JSON.stringify(result.range) === JSON.stringify(tail), `range read ${result.range} != ${tail}`);
    ensure(result.pastEnd?.name === 'RangeError', `a range past the end: ${JSON.stringify(result.pastEnd)}`);
    ensure(result.notStored?.code === 'MODEL_NOT_PREFETCHED', `range of a missing file: ${JSON.stringify(result.notStored)}`);
    ensure(result.missingDownload?.code === 'DOWNLOAD_FAILED', `prefetch of a 404: ${JSON.stringify(result.missingDownload)}`);
    ensure(result.abortedPrefetch?.name === 'AbortError', `aborted prefetch: ${JSON.stringify(result.abortedPrefetch)}`);
    ensure(result.afterDispose?.code === 'DISPOSED', `call after dispose: ${JSON.stringify(result.afterDispose)}`);
    ensure(requests.some((url) => url.endsWith('/llama_webgpu_image_bridge_worker.js')), 'the worker started');
    ensure(coreRequests(requests).length === 0, `sd_webgpu_core was requested: ${coreRequests(requests)}`);
    return { unsupportedReasons: capabilities.unsupportedReasons, coreRequests: 0 };
  });
}

async function staleCoreCase(webRoot, timeoutMs) {
  return withPage(webRoot, webGpuLaunchArgs(), timeoutMs, async (page, requests) => {
    const result = await page.evaluate(async () => {
      const stale = newBridge({
        coreModuleUrl: new URL('/stale-core/sd_webgpu_core.js', location.href).href,
        wasmUrl: new URL('/stale-core/sd_webgpu_core.wasm', location.href).href,
      });
      const model = '/models/small.bin';
      try {
        await stale.prefetchImageModel(model);
        return await errorOf(stale.loadImageModel({ files: { model } }));
      } finally {
        await stale.dispose();
      }
    });
    ensure(result?.code === 'MODEL_LOAD_FAILED' && /does not report full-VAE decode support/.test(result.message),
      `stale core: ${JSON.stringify(result)}`);
    for (const name of CORE_FILES) {
      ensure(requests.includes(`/stale-core/${name}`), `the stale ${name} was requested`);
    }
    return result;
  });
}

async function gpuCases(webRoot, { timeoutMs, minPsnr, references, outDir }) {
  return withPage(webRoot, webGpuLaunchArgs(), timeoutMs, async (page, requests) => {
    const { capabilities, supportsFullVaeDecode } = await page.evaluate(async () => ({
      capabilities: await bridge.getImageGenerationCapabilities(),
      supportsFullVaeDecode: LlamaWebGpuImageBridge.supportsFullVaeDecode,
    }));
    ensure(supportsFullVaeDecode === true, 'the bridge exposes the full-VAE decode static');
    ensure(capabilities.fullVaeDecode === true, 'capabilities report full-VAE decode support');
    ensure(capabilities.supported === true, `WebGPU image generation is unsupported here: ${capabilities.unsupportedReasons}`);
    ensure(coreRequests(requests).length === 0, 'the capability probe requested the core');

    const check = async (label, image, reference) => {
      const pixels = Buffer.from(image.pixels, 'base64');
      ensure(image.width === reference.width && image.height === reference.height && image.channels === 3,
        `${label}: ${image.width}x${image.height}x${image.channels}`);
      if (outDir) {
        await fs.mkdir(outDir, { recursive: true });
        await fs.writeFile(path.join(outDir, `${label}.ppm`), Buffer.concat([Buffer.from(`P6\n${image.width} ${image.height}\n255\n`), pixels]));
      }
      const value = psnr(reference.pixels, pixels);
      ensure(value >= minPsnr, `${label}: PSNR ${value.toFixed(2)} dB < ${minPsnr} dB against the native reference`);
      return { psnr: Number(value.toFixed(2)), ms: Math.round(image.generationMs), pixels };
    };

    const sdxs = await page.evaluate(async ({ prompt }) => {
      const progress = [];
      const prefetch = await bridge.prefetchImageModel('/models/sdxs.gguf', { progressCallback: (p) => progress.push(p) });
      const load = await bridge.loadImageModel({ files: { model: '/models/sdxs.gguf' } });
      const steps = [];
      const generate = () => bridge.generateImage(
        { prompt, seed: 42, steps: 1, width: 512, height: 512 },
        { onProgress: (p) => steps.push(p) },
      );
      const cold = await generate();
      const image = await generate();
      const running = generate();
      const busy = await errorOf(bridge.unloadImageModel());
      await running;
      const loadTwice = await errorOf(bridge.loadImageModel({ files: { model: '/models/sdxs.gguf' } }));
      await bridge.unloadImageModel();
      const afterUnload = await errorOf(generate());
      const again = await bridge.prefetchImageModel('/models/sdxs.gguf');
      const reload = await bridge.loadImageModel({ files: { model: '/models/sdxs.gguf' } });
      const reloaded = await generate();
      await bridge.unloadImageModel();
      const encode = ({ pixels, ...rest }) => ({ ...rest, pixels: base64(pixels) });
      return {
        prefetch, progressEvents: progress.length, load, stages: [...new Set(steps.map((p) => p.stage))],
        coldMs: cold.generationMs, image: encode(image), busy, loadTwice, afterUnload, again, reload, reloaded: encode(reloaded),
      };
    }, { prompt: PROMPT });
    ensure(sdxs.prefetch.downloaded === true && sdxs.progressEvents > 0, `SDXS prefetch: ${JSON.stringify(sdxs.prefetch)}`);
    ensure(sdxs.stages.includes('sampling'), `generation progress stages: ${sdxs.stages}`);
    ensure(sdxs.busy?.code === 'BUSY', `unload during a generation: ${JSON.stringify(sdxs.busy)}`);
    ensure(sdxs.loadTwice?.code === 'MODEL_ALREADY_LOADED', `second load: ${JSON.stringify(sdxs.loadTwice)}`);
    ensure(sdxs.afterUnload?.code === 'NO_MODEL_LOADED', `generate after unload: ${JSON.stringify(sdxs.afterUnload)}`);
    ensure(sdxs.again.downloaded === false, 'the reload reads SDXS from OPFS');
    const first = await check('sdxs', sdxs.image, references.sdxs);
    const reloaded = await check('sdxs-reloaded', sdxs.reloaded, references.sdxs);
    ensure(first.pixels.equals(reloaded.pixels), 'a reload from OPFS reproduces the same pixels');
    await clearOriginOpfs(page);

    const turbo = await page.evaluate(async ({ prompt, fullVae }) => {
      await bridge.prefetchImageModel('/models/sd_turbo.gguf');
      await bridge.prefetchImageModel('/models/taesd.safetensors');
      const load = await bridge.loadImageModel({ files: { model: '/models/sd_turbo.gguf', taesd: '/models/taesd.safetensors' } });
      const request = { prompt, seed: 42, steps: 4, width: 512, height: 512 };
      const cancelAfterFirstStep = async (cancel) => {
        const steps = [];
        const controller = new AbortController();
        const error = await errorOf(bridge.generateImage(request, {
          signal: controller.signal,
          onProgress: (p) => {
            steps.push(p);
            if (p.stage === 'sampling' && p.completed >= 1) cancel(controller);
          },
        }));
        const sampled = steps.filter((p) => p.stage === 'sampling');
        return { error, sampled: Math.max(0, ...sampled.map((p) => p.completed)), total: sampled[0]?.total ?? null, stages: [...new Set(steps.map((p) => p.stage))] };
      };
      const bySignal = await cancelAfterFirstStep((controller) => controller.abort());
      const byMethod = await cancelAfterFirstStep(() => bridge.cancelImageGeneration());
      const image = await bridge.generateImage(request);
      await bridge.unloadImageModel();
      const encode = ({ pixels, ...rest }) => ({ ...rest, pixels: base64(pixels) });
      let fullVaeRun;
      if (fullVae) {
        const load = await bridge.loadImageModel({ files: { model: '/models/sd_turbo.gguf' } });
        fullVaeRun = { load, image: encode(await bridge.generateImage(request)) };
        await bridge.unloadImageModel();
      }
      await bridge.dispose();
      return { load, bySignal, byMethod, image: encode(image), fullVaeRun };
    }, { prompt: PROMPT, fullVae: Boolean(references.fullVae) });
    for (const [label, run] of [['signal', turbo.bySignal], ['cancelImageGeneration', turbo.byMethod]]) {
      ensure(run.error?.name === 'AbortError', `cancel by ${label}: ${JSON.stringify(run)}`);
      ensure(run.total === 4 && run.sampled >= 1 && run.sampled < 4, `cancel by ${label} stops between steps: ${JSON.stringify(run)}`);
      ensure(!run.stages.includes('vae_decode'), `cancel by ${label} skips the decode: ${run.stages}`);
    }
    const turboImage = await check('sd-turbo-taesd', turbo.image, references.turbo);
    let fullVae;
    if (references.fullVae) {
      const { load, image } = turbo.fullVaeRun;
      const result = await check('sd-turbo-full-vae', image, references.fullVae);
      fullVae = { loadMs: Math.round(load.loadMs), ms: result.ms, psnr: result.psnr };
      if (references.fullVaeCpu) {
        const cpu = references.fullVaeCpu;
        ensure(cpu.width === image.width && cpu.height === image.height,
          `sd-turbo-full-vae CPU reference: ${cpu.width}x${cpu.height}, expected ${image.width}x${image.height}`);
        fullVae.cpuPsnr = Number(psnr(cpu.pixels, result.pixels).toFixed(2));
      }
    }

    return {
      adapter: capabilities.adapter,
      sdxs: { loadMs: Math.round(sdxs.load.loadMs), coldMs: Math.round(sdxs.coldMs), warmMs: first.ms, psnr: first.psnr, reloadLoadMs: Math.round(sdxs.reload.loadMs) },
      turbo: { loadMs: Math.round(turbo.load.loadMs), ms: turboImage.ms, psnr: turboImage.psnr, cancelledAfter: [turbo.bySignal.sampled, turbo.byMethod.sampled] },
      ...(fullVae ? { fullVae } : {}),
    };
  });
}

async function main() {
  const { values } = parseArgs({
    options: {
      'dist-dir': { type: 'string', default: 'dist' },
      'stale-core-dir': { type: 'string' },
      gpu: { type: 'boolean', default: false },
      'sdxs-model': { type: 'string' },
      'sdxs-reference': { type: 'string' },
      'turbo-model': { type: 'string' },
      taesd: { type: 'string' },
      'turbo-reference': { type: 'string' },
      'full-vae': { type: 'boolean', default: false },
      'full-vae-reference': { type: 'string' },
      'full-vae-cpu-reference': { type: 'string' },
      'model-cache-dir': { type: 'string', default: '~/.cache/llama-web-bridge/image-smoke-models' },
      'min-psnr': { type: 'string', default: '40' },
      'out-dir': { type: 'string' },
      'timeout-ms': { type: 'string', default: '600000' },
      help: { type: 'boolean', default: false },
    },
  });
  if (values.help) {
    process.stdout.write(`${USAGE}\n`);
    return;
  }
  if (values['full-vae']) {
    ensure(values.gpu && values['full-vae-reference'], '--full-vae needs --gpu and --full-vae-reference');
  } else {
    for (const option of ['full-vae-reference', 'full-vae-cpu-reference']) {
      ensure(values[option] === undefined, `--${option} needs --full-vae`);
    }
  }
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
  const distDir = path.resolve(values['dist-dir']);
  const timeoutMs = Number(values['timeout-ms']);
  const summary = {};
  await withTempDir('image-smoke-', async (webRoot) => {
    await fs.mkdir(path.join(webRoot, 'bridge'));
    await fs.mkdir(path.join(webRoot, 'models'));
    await fs.writeFile(path.join(webRoot, 'index.html'), INDEX_HTML);
    for (const name of BRIDGE_FILES) await stageFile(path.join(root, 'js', name), path.join(webRoot, 'bridge', name));
    for (const name of CORE_FILES) {
      ensure(isFile(path.join(distDir, name)), `missing ${name} in ${distDir}`);
      await stageFile(path.join(distDir, name), path.join(webRoot, 'bridge', name));
    }
    await fs.writeFile(path.join(webRoot, 'models', 'small.bin'), Uint8Array.from({ length: SMALL_FILE_BYTES }, (_, i) => i % 251));
    summary.modelFree = await modelFreeCases(webRoot, timeoutMs);

    if (values['stale-core-dir']) {
      const staleDir = path.resolve(values['stale-core-dir']);
      await fs.mkdir(path.join(webRoot, 'stale-core'));
      for (const name of CORE_FILES) {
        await stageFile(path.join(staleDir, name), path.join(webRoot, 'stale-core', name));
      }
      summary.staleCore = await staleCoreCase(webRoot, timeoutMs);
    }

    if (values.gpu) {
      ensure(values['sdxs-reference'] && values['turbo-reference'], '--gpu needs --sdxs-reference and --turbo-reference');
      const cacheDir = values['model-cache-dir'];
      const pinned = (key, filePath, label) => resolvePinnedFile({
        filePath: filePath ?? null, url: PINNED[key].url, expectedSha256: PINNED[key].sha256, cacheDir, label,
      });
      await stageFile(await pinned('sdxs', values['sdxs-model'], 'SDXS model'), path.join(webRoot, 'models', 'sdxs.gguf'));
      await stageFile(await pinned('turbo', values['turbo-model'], 'SD-Turbo model'), path.join(webRoot, 'models', 'sd_turbo.gguf'));
      await stageFile(await pinned('taesd', values.taesd, 'TAESD'), path.join(webRoot, 'models', 'taesd.safetensors'));
      const references = {
        sdxs: readPpm(await fs.readFile(values['sdxs-reference'])),
        turbo: readPpm(await fs.readFile(values['turbo-reference'])),
      };
      if (values['full-vae']) {
        references.fullVae = readPpm(await fs.readFile(values['full-vae-reference']));
      }
      if (values['full-vae-cpu-reference']) {
        references.fullVaeCpu = readPpm(await fs.readFile(values['full-vae-cpu-reference']));
      }
      summary.gpu = await gpuCases(webRoot, {
        timeoutMs, minPsnr: Number(values['min-psnr']), references, outDir: values['out-dir'],
      });
    }
  });
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((error) => {
    process.stderr.write(`image generation browser smoke failed: ${error?.stack ?? error}\n`);
    process.exitCode = 1;
  });
}
