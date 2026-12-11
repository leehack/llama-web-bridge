import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';

import { readPin } from '../../scripts/build/stable_diffusion_cpp_pin.mjs';
import { stageFile, webGpuLaunchArgs, withServer, withTempDir } from '../../scripts/smoke/support.mjs';

// GGUF v3 with F32 tensors and no metadata. The fourth tensor has five
// dimensions, which ggml's own parser rejects, so stable-diffusion.cpp must
// read every tensor offset itself. Offsets are 64-bit in the file.
const TENSORS = [
  { name: 'first.weight', dims: [4] },
  { name: 'second.weight', dims: [8, 2] },
  { name: 'third.weight', dims: [3] },
  { name: 'wide.weight', dims: [2, 2, 2, 2, 2] },
];

export function syntheticGguf() {
  const parts = [];
  const u32 = (value) => { const b = Buffer.alloc(4); b.writeUInt32LE(value); parts.push(b); };
  const u64 = (value) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(value)); parts.push(b); };
  const str = (text) => { u64(Buffer.byteLength(text)); parts.push(Buffer.from(text)); };
  parts.push(Buffer.from('GGUF'));
  u32(3);
  u64(TENSORS.length);
  u64(0);
  let offset = 0;
  const layout = [];
  for (const { name, dims } of TENSORS) {
    str(name);
    u32(dims.length);
    for (const dim of dims) u64(dim);
    u32(0);
    u64(offset);
    layout.push({ name, dims, offset });
    offset += Math.ceil(dims.reduce((a, b) => a * b, 1) * 4 / 32) * 32;
  }
  let header = Buffer.concat(parts);
  header = Buffer.concat([header, Buffer.alloc((32 - (header.length % 32)) % 32)]);
  return {
    bytes: Buffer.concat([header, Buffer.alloc(offset)]),
    expected: layout.map(({ name, dims, offset: tensorOffset }) => ({
      name,
      offset: header.length + tensorOffset,
      // stable-diffusion.cpp folds dimensions past the fourth into the fourth.
      shape: dims.length > 4 ? [...dims.slice(0, 3), dims.slice(3).reduce((a, b) => a * b, 1)] : dims,
    })),
  };
}

const WORKER = `
const call = (core, name, ret, types, args) => core.ccall(name, ret, types, args, { async: true });
self.onmessage = async ({ data }) => {
  try {
    const { default: createCore } = await import('/sd_webgpu_core.js');
    const logs = [];
    const core = await createCore({ print: (l) => logs.push(l), printErr: (l) => logs.push(l) });
    const result = { apiVersion: core.ccall('llamadart_sd_webgpu_api_version', 'number', [], []) };
    if (data.scenario !== 'gguf') {
      result.capabilities = JSON.parse(await call(core, 'llamadart_sd_webgpu_capabilities_json', 'string', [], []));
    }
    if (data.scenario === 'gguf') {
      core.FS.writeFile('/synthetic.gguf', new Uint8Array(await (await fetch('/synthetic.gguf')).arrayBuffer()));
      result.gguf = JSON.parse(core.ccall('llamadart_sd_webgpu_test_gguf_tensors_json', 'string', ['string'], ['/synthetic.gguf']));
    } else if (data.scenario === 'generate') {
      core.FS.writeFile('/model.gguf', new Uint8Array(await (await fetch('/model.gguf')).arrayBuffer()));
      result.load = await call(core, 'llamadart_sd_webgpu_load', 'number', ['string'], [JSON.stringify({ model_path: '/model.gguf' })]);
      result.loadError = core.ccall('llamadart_sd_webgpu_last_error', 'string', [], []);
      const runs = [];
      for (let i = 0; result.load === 0 && i < 2; i += 1) {
        const started = performance.now();
        const text = await call(core, 'llamadart_sd_webgpu_generate', 'string', ['string'],
          [JSON.stringify({ prompt: 'a red fox in autumn leaves', seed: 42, steps: 1, width: 512, height: 512 })]);
        const ms = performance.now() - started;
        if (!text) {
          runs.push({ error: core.ccall('llamadart_sd_webgpu_last_error', 'string', [], []) });
          break;
        }
        const image = JSON.parse(text);
        runs.push({ ms, image, progress: JSON.parse(core.ccall('llamadart_sd_webgpu_progress_json', 'string', [], [])) });
        if (i === 1) result.pixels = core.HEAPU8.slice(image.data, image.data + image.bytes);
      }
      result.runs = runs;
      core.ccall('llamadart_sd_webgpu_shutdown', null, [], []);
    }
    result.logTail = logs.slice(-20);
    self.postMessage({ result });
  } catch (error) {
    self.postMessage({ error: String(error?.stack ?? error) });
  }
};
`;

async function runScenario(scenario, files) {
  const distDir = path.resolve(process.env.SD_CORE_DIST_DIR || process.env.BRIDGE_DIST_DIR || 'dist');
  const { chromium } = await import('playwright');
  return withTempDir('sd-core-browser-', async (webRoot) => {
    for (const name of ['sd_webgpu_core.js', 'sd_webgpu_core.wasm']) {
      await stageFile(path.join(distDir, name), path.join(webRoot, name));
    }
    for (const [name, source] of Object.entries(files)) {
      if (Buffer.isBuffer(source)) await fs.writeFile(path.join(webRoot, name), source);
      else await stageFile(source, path.join(webRoot, name));
    }
    await fs.writeFile(path.join(webRoot, 'index.html'), '<!doctype html>');
    await fs.writeFile(path.join(webRoot, 'worker.js'), WORKER);
    const browser = await chromium.launch({ args: webGpuLaunchArgs() });
    try {
      return await withServer(webRoot, async (url) => {
        const page = await browser.newPage();
        await page.goto(url);
        const reply = await page.evaluate((name) => new Promise((resolve) => {
          const worker = new Worker('/worker.js', { type: 'module' });
          worker.onmessage = ({ data }) => {
            if (data.result?.pixels) data.result.pixels = Array.from(data.result.pixels);
            resolve(data);
          };
          worker.onerror = (event) => resolve({ error: event.message });
          worker.postMessage({ scenario: name });
        }), scenario);
        if (reply.error) throw new Error(reply.error);
        return reply.result;
      });
    } finally {
      await browser.close();
    }
  });
}

test('the SD core reads every 64-bit tensor offset of a GGUF on wasm32', {
  skip: process.env.LLAMADART_SD_CORE_BROWSER_SMOKE !== '1',
  timeout: 120_000,
}, async () => {
  const { bytes, expected } = syntheticGguf();
  const result = await runScenario('gguf', { 'synthetic.gguf': bytes });
  assert.equal(result.apiVersion, 1);
  assert.deepEqual(result.gguf, { ok: true, error: '', tensors: expected }, JSON.stringify(result.logTail));
});

test('the production SD core reports full-VAE decode without loading a model', {
  skip: process.env.LLAMADART_SD_CORE_BROWSER_SMOKE !== '1',
  timeout: 120_000,
}, async () => {
  const result = await runScenario('capabilities', {});
  assert.equal(result.capabilities?.full_vae_decode, true, JSON.stringify(result.capabilities));
});

// Local qualification on a WebGPU adapter with shader-f16; hosted runners have
// none. SD_CORE_SDXS_MODEL_PATH is sdxs-512-tinySDdistilled_Q8_0.gguf; with
// SD_CORE_SDXS_REFERENCE_PPM (the native Metal image for the same request) the
// output must match within 40 dB PSNR.
test('the SD core generates an SDXS image on WebGPU', {
  skip: !process.env.SD_CORE_SDXS_MODEL_PATH,
  timeout: 300_000,
}, async () => {
  const result = await runScenario('generate', { 'model.gguf': path.resolve(process.env.SD_CORE_SDXS_MODEL_PATH) });
  const pin = readPin();
  assert.equal(result.apiVersion, 1);
  assert.ok(pin.upstream_commit.startsWith(result.capabilities.upstream_commit), JSON.stringify(result.capabilities));
  assert.equal(result.capabilities.n_threads, 1);
  assert.equal(result.capabilities.full_vae_decode, true);
  assert.ok(result.capabilities.devices.some(({ name }) => name === 'WebGPU'), JSON.stringify(result.capabilities));
  assert.equal(result.load, 0, result.loadError);
  assert.equal(result.runs.length, 2, JSON.stringify(result.runs));
  for (const run of result.runs) {
    assert.deepEqual([run.image.width, run.image.height, run.image.channels, run.image.bytes], [512, 512, 3, 512 * 512 * 3]);
  }
  const pixels = Uint8Array.from(result.pixels);
  const mean = pixels.reduce((sum, value) => sum + value, 0) / pixels.length;
  assert.ok(mean > 10 && mean < 245, `mean pixel ${mean}`);
  console.log(JSON.stringify({ warm_ms: result.runs[1].ms, progress: result.runs[1].progress, mean }));
  if (process.env.SD_CORE_SDXS_REFERENCE_PPM) {
    const ppm = await fs.readFile(process.env.SD_CORE_SDXS_REFERENCE_PPM);
    const reference = ppm.subarray(ppm.length - pixels.length);
    let squared = 0;
    for (let i = 0; i < pixels.length; i += 1) squared += (pixels[i] - reference[i]) ** 2;
    const psnr = 10 * Math.log10(255 ** 2 / (squared / pixels.length));
    console.log(JSON.stringify({ psnr }));
    assert.ok(psnr >= 40, `PSNR ${psnr} dB against the native reference`);
  }
});
