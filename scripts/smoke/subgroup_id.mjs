#!/usr/bin/env node
// Real-model WebGPU smoke for browsers with the `subgroups` adapter feature but
// without the WGSL `subgroup_id` language feature, or whose adapter reports a
// 2^32 `maxBufferSize` (#448).

import fsp from 'node:fs/promises';
import path from 'node:path';
import process from 'node:process';

import {
  copyBridgeArtifacts,
  copyMemory64Artifacts,
  ensure,
  env,
  isDirectory,
  parseSmokeArgs,
  resolvePath,
  resolvePinnedModel,
  runMain,
  runPollingPlaywright,
  stageFile,
  webGpuLaunchArgs,
  withServer,
  withTempDir,
  writeStdout,
} from './support.mjs';

const DESCRIPTION = 'Real-model WebGPU smoke with and without the WGSL subgroup_id language feature, and with a 2^32 maxBufferSize.';
const MODEL_FILENAME = 'subgroup-id-smoke-model.gguf';
const PROBE_FILENAME = 'subgroup-probe.js';
const CHANNEL = 'subgroup-id-smoke';
const RUNTIME_MODES = Object.freeze(['direct', 'worker']);
const MEMORY_MODES = Object.freeze(['wasm32', 'wasm64']);
const GIB_4 = 4294967296;
export const CASES = Object.freeze({
  'no-subgroup-id': { hideSubgroupId: true, maxBufferSize: null },
  'auto-fa-fallback': { hideSubgroupId: true, maxBufferSize: null, checkAutoFaFallback: true },
  native: { hideSubgroupId: false, maxBufferSize: null },
  'max-buffer-4g': { hideSubgroupId: false, maxBufferSize: GIB_4 },
  'max-buffer-4g-minus-4': { hideSubgroupId: false, maxBufferSize: GIB_4 - 4 },
});
const FEATURE_CASES = Object.freeze(Object.keys(CASES));
const STORAGE_BUFFER_USAGE = 0x80;
const BUFFER_COUNT_SLACK = 8;
export const SUBGROUP_WGSL = /\benable\s+subgroups\b|\bsubgroup_id\b|\bnum_subgroups\b/;
export const AUTO_FA_RECREATE_LOG = 'flash attention disabled, recreating the memory with transposed V';
export const FLASH_ATTN_ENABLED_LOG = 'resolve_fused_ops: Flash Attention enabled';

// Imported first by the page and by the bridge worker, which creates its own
// GPU objects out of reach of Playwright's init scripts. The core is told the
// overridden limit, while device creation requests only what the adapter has.
export function renderProbe({ hideSubgroupId, maxBufferSize }) {
  return `
const channel = new BroadcastChannel('${CHANNEL}');
for (const method of ['log', 'info', 'warn', 'error']) {
  const original = console[method];
  if (typeof original !== 'function') continue;
  console[method] = function (...args) {
    const text = args.map((value) => String(value ?? '')).join(' ');
    if (text.includes(${JSON.stringify(AUTO_FA_RECREATE_LOG)})) {
      channel.postMessage({ autoFaRecreate: true });
    }
    if (text.includes(${JSON.stringify(FLASH_ATTN_ENABLED_LOG)})) {
      channel.postMessage({ flashAttnEnabled: true });
    }
    return original.apply(this, args);
  };
}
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
      Object.defineProperty(adapter, 'limits', {
        value: new Proxy(real, {
          get(target, name) {
            if (name === 'maxBufferSize') return ${maxBufferSize};
            const value = Reflect.get(target, name, target);
            return typeof value === 'function' ? value.bind(target) : value;
          },
        }),
      });
      Object.defineProperty(adapter, '__realMaxBufferSize', { value: real.maxBufferSize });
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
  const createBuffer = GPUDevice.prototype.createBuffer;
  GPUDevice.prototype.createBuffer = function (descriptor) {
    channel.postMessage({ buffer: Boolean(descriptor.usage & ${STORAGE_BUFFER_USAGE}) });
    return createBuffer.call(this, descriptor);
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

export function renderHarness(runtimeMode, memoryMode, featureCaseConfig = {}) {
  const checkAutoFaFallback = Boolean(featureCaseConfig.checkAutoFaFallback);
  return `
<!doctype html>
<meta charset="utf-8">
<title>llama-web-bridge subgroup_id smoke</title>
<script type="module">
import '/${PROBE_FILENAME}';
const shaders = { total: 0, subgroup: 0 };
const buffers = { total: 0, storage: 0 };
const limits = [];
const deviceErrors = [];
let autoFaRecreateLogs = 0;
let flashAttnEnabled = false;
let abort;
const aborted = new Promise((_, reject) => { abort = reject; });
aborted.catch(() => {});
// An aborted core can leave its pending calls unsettled.
const settle = (promise) => Promise.race([promise, aborted]);
new BroadcastChannel('${CHANNEL}').onmessage = ({ data }) => {
  if (data.error !== undefined) {
    deviceErrors.push(data.error);
    abort(new Error('device error: ' + data.error));
  } else if (data.autoFaRecreate !== undefined) {
    autoFaRecreateLogs += 1;
  } else if (data.flashAttnEnabled !== undefined) {
    flashAttnEnabled = true;
  } else if (data.maxBufferSize !== undefined) {
    limits.push(data.maxBufferSize);
  } else if (data.buffer !== undefined) {
    buffers.total += 1;
    if (data.buffer) buffers.storage += 1;
  } else {
    shaders.total += 1;
    if (data.subgroup) shaders.subgroup += 1;
  }
};
const result = { ok: false, shaders, buffers, limits, deviceErrors };
const prompt = 'The capital of France is';
const completeWith = (instance) => settle(instance.createCompletion(prompt, {
  nPredict: 16, temp: 0, topK: 1, seed: 1, reusePromptPrefix: false, tokenEventEncoding: 'text',
}));
const disposeBounded = (instance) => Promise.race([
  instance?.dispose().catch(() => {}),
  new Promise((resolve) => setTimeout(resolve, 5000)),
]);
let bridge = null;
try {
  const adapter = await navigator.gpu?.requestAdapter();
  result.adapterSubgroups = Boolean(adapter?.features.has('subgroups'));
  result.nativeSubgroupId = Boolean(globalThis.__nativeSubgroupId);
  result.userAgent = navigator.userAgent;
  const { LlamaWebGpuBridge } = await import('/llama_webgpu_bridge.js');
  const createBridge = () => new LlamaWebGpuBridge({
    disableWorker: ${runtimeMode === 'direct'},
    preferMemory64: ${memoryMode === 'wasm64'},
    logLevel: 2,
  });
  let disabledState = null;
  let promptTokens = null;
  if (${checkAutoFaFallback}) {
    const disabledBridge = createBridge();
    try {
      window.__smokeStage = 'load-disabled';
      await settle(disabledBridge.loadModelFromUrl('/${MODEL_FILENAME}', {
        nCtx: 512, nThreads: 2, nGpuLayers: 99, flashAttention: 0, useCache: false, forceRemoteFetchBackend: false,
      }));
      await new Promise((resolve) => setTimeout(resolve, 100));
      result.disabledRecreateLogs = autoFaRecreateLogs;
      result.disabledBackend = disabledBridge.getBackendName();
      result.disabledBackends = disabledBridge.getModelMetadata()['llamadart.webgpu.backends'];
      promptTokens = await settle(disabledBridge.tokenize(prompt, true));
      window.__smokeStage = 'complete-disabled';
      result.disabledOutput = await completeWith(disabledBridge);
      disabledState = await settle(disabledBridge.stateSaveBytes(promptTokens));
      result.disabledStateBytes = disabledState.byteLength;
    } finally {
      await disposeBounded(disabledBridge);
    }
    await new Promise((resolve) => setTimeout(resolve, 100));
    shaders.total = 0;
    shaders.subgroup = 0;
    buffers.total = 0;
    buffers.storage = 0;
    autoFaRecreateLogs = 0;
    flashAttnEnabled = false;
  }
  bridge = createBridge();
  window.__smokeStage = 'load';
  await settle(bridge.loadModelFromUrl('/${MODEL_FILENAME}', {
    nCtx: 512, nThreads: 2, nGpuLayers: 99,
    ${checkAutoFaFallback ? 'flashAttention: -1, ' : ''}useCache: false, forceRemoteFetchBackend: false,
  }));
  await new Promise((resolve) => setTimeout(resolve, 100));
  result.autoFaRecreateLogs = autoFaRecreateLogs;
  result.flashAttnEnabled = flashAttnEnabled;
  window.__smokeStage = 'complete';
  result.outputs = [await completeWith(bridge), await completeWith(bridge)];
  if (${checkAutoFaFallback}) {
    window.__smokeStage = 'restore-disabled-state';
    try {
      const restored = await settle(bridge.stateLoadBytes(disabledState.slice(), bridge.getContextSize()));
      const matches = Array.isArray(restored?.tokens)
        && restored.tokens.length === promptTokens.length
        && restored.tokens.every((token, index) => token === promptTokens[index]);
      if (!matches) {
        result.disabledStateLoaded = false;
        result.disabledStateLoadError = 'restored tokens did not match saved prompt tokens';
      } else {
        result.disabledStateLoaded = true;
      }
    } catch (error) {
      result.disabledStateLoaded = false;
      result.disabledStateLoadError = String(error?.message ?? error);
    }
  }
  result.backend = bridge.getBackendName();
  const metadata = bridge.getModelMetadata();
  result.backends = metadata['llamadart.webgpu.backends'];
  result.coreVariant = metadata['llamadart.webgpu.core_variant'] ?? null;
  result.execution = metadata['llamadart.webgpu.execution'] ?? null;
  result.workerFallbackReason = metadata['llamadart.webgpu.worker_fallback_reason'] ?? null;
  result.ok = true;
} catch (error) {
  result.error = String(error?.message ?? error);
} finally {
  await disposeBounded(bridge);
  await new Promise((resolve) => setTimeout(resolve, 500));
  window.__smokeResult = result;
}
</script>
`;
}

export function validateRun(run) {
  const { featureCase, runtimeMode, memoryMode, result } = run;
  const failures = [];
  const check = (condition, message) => {
    if (!condition) failures.push(`${featureCase} ${runtimeMode}: ${message}`);
  };
  check(result.adapterSubgroups === true, 'the adapter lacks the subgroups feature');
  check(result.ok === true, `harness failed: ${result.error}`);
  check(result.deviceErrors?.length === 0, `device errors: ${result.deviceErrors?.slice(0, 3).join(' | ')}`);
  if (result.ok !== true) return failures;
  check(result.coreVariant === memoryMode, `loaded the ${result.coreVariant} core`);
  check(result.backend === 'WebGPU, CPU', `unexpected backend label: ${result.backend}`);
  check(result.backends === 'WebGPU,CPU', `unexpected backend metadata: ${result.backends}`);
  check(result.execution === (runtimeMode === 'worker' ? 'worker' : 'main-thread'), `ran as ${result.execution}`);
  check(!result.workerFallbackReason, `worker fell back: ${result.workerFallbackReason}`);
  check(result.outputs[0].length > 0, 'empty completion');
  check(result.outputs[0] === result.outputs[1], 'completions differ between runs');
  check(result.shaders.total > 0, 'no shader modules were recorded');
  const featureConfig = CASES[featureCase];
  if (!featureConfig.hideSubgroupId && result.nativeSubgroupId) {
    check(result.shaders.subgroup > 0, 'no subgroup shaders although the browser has subgroup_id');
  } else {
    check(result.shaders.subgroup === 0, `${result.shaders.subgroup} shaders use subgroups without subgroup_id`);
  }
  if (featureConfig.hideSubgroupId) {
    check(result.autoFaRecreateLogs === 1, `expected 1 auto FA recreate log, got ${result.autoFaRecreateLogs}`);
  } else if (result.flashAttnEnabled === true) {
    check(result.autoFaRecreateLogs === 0, `unexpected auto FA recreate log when Flash Attention enabled: ${result.autoFaRecreateLogs}`);
  }
  if (featureConfig.checkAutoFaFallback) {
    check(result.disabledBackend === 'WebGPU, CPU', `unexpected disabled backend label: ${result.disabledBackend}`);
    check(result.disabledBackends === 'WebGPU,CPU', `unexpected disabled backend metadata: ${result.disabledBackends}`);
    check(result.disabledRecreateLogs === 0, `expected 0 disabled FA recreate logs, got ${result.disabledRecreateLogs}`);
    check(result.disabledStateBytes > 0, 'disabled baseline saved empty state');
    check(Boolean(result.disabledOutput?.length > 0), 'disabled baseline returned empty completion');
    check(result.outputs[0] === result.disabledOutput, 'auto completion differs from explicit disabled completion');
    check(
      result.disabledStateLoaded === true,
      `disabled state failed to load under auto: ${result.disabledStateLoadError ?? 'unknown error'}`,
    );
  }
  const { maxBufferSize } = featureConfig;
  if (maxBufferSize !== null) {
    check(result.limits.includes(maxBufferSize), `the adapter did not report maxBufferSize ${maxBufferSize}: ${JSON.stringify(result.limits)}`);
  }
  return failures;
}

// Chromium 141's 2^32 limit wraps to 0 in a 32-bit core; every tensor then gets
// its own storage buffer, where the 2^32 - 4 limit of later Chromium builds
// shares them.
export function validateBufferCounts(runs) {
  const failures = [];
  const storage = (featureCase, runtimeMode, memoryMode) => runs.find((run) => run.featureCase === featureCase
    && run.runtimeMode === runtimeMode && run.memoryMode === memoryMode)?.result.buffers?.storage;
  for (const { featureCase, runtimeMode, memoryMode } of runs) {
    if (featureCase !== 'max-buffer-4g') continue;
    const limited = storage('max-buffer-4g', runtimeMode, memoryMode);
    const control = storage('max-buffer-4g-minus-4', runtimeMode, memoryMode);
    if (control === undefined || limited === undefined) continue;
    if (!(limited <= control + Math.max(BUFFER_COUNT_SLACK, Math.ceil(control / 10)))) {
      failures.push(`max-buffer-4g ${runtimeMode}: ${limited} storage buffers against ${control} with the 2^32 - 4 limit`);
    }
  }
  return failures;
}

export function parseArgs(argv) {
  return parseSmokeArgs(argv, {
    prog: 'subgroup_id.mjs',
    description: DESCRIPTION,
    options: [
      { flag: '--dist-dir', type: 'path', default: () => env.path('BRIDGE_DIST_DIR', 'dist') },
      { flag: '--model-path', type: 'path', default: () => env.optionalPath('LLAMA_WEBGPU_MULTIMODAL_MODEL_PATH') },
      { flag: '--model-url', type: 'string', default: () => env.string('LLAMA_WEBGPU_MULTIMODAL_MODEL_URL') },
      { flag: '--model-sha256', type: 'string', default: () => env.string('LLAMA_WEBGPU_MULTIMODAL_MODEL_SHA256') },
      {
        flag: '--model-cache-dir',
        type: 'path',
        default: () => env.path('LLAMA_WEBGPU_MULTIMODAL_MODEL_CACHE', '~/.cache/llama-web-bridge/multimodal-smoke-models'),
      },
      { flag: '--memory-mode', type: 'string', choices: MEMORY_MODES, default: () => 'wasm32' },
      { flag: '--case', type: 'string', choices: ['all', ...FEATURE_CASES], default: () => 'all' },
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
  const distDir = resolvePath(args.distDir);
  ensure(isDirectory(distDir), `dist directory does not exist: ${distDir}`);
  const artifactsDir = args.artifactsDir !== null ? resolvePath(args.artifactsDir) : null;
  const model = await resolvePinnedModel(args);
  const { chromium } = await import('playwright');
  const launchBrowser = () => chromium.launch({
    args: webGpuLaunchArgs(),
    ...(args.browserExecutable !== null && { executablePath: resolvePath(args.browserExecutable) }),
  });

  const runs = await withTempDir('subgroup-id-smoke-', async (webRoot) => {
    await copyBridgeArtifacts(distDir, webRoot);
    if (args.memoryMode === 'wasm64') await copyMemory64Artifacts(distDir, webRoot);
    await stageFile(model, path.join(webRoot, MODEL_FILENAME));
    const workerPath = path.join(webRoot, 'llama_webgpu_bridge_worker.js');
    await fsp.writeFile(workerPath, `import './${PROBE_FILENAME}';\n${await fsp.readFile(workerPath, 'utf8')}`);
    return withServer(webRoot, async (url) => {
      const results = [];
      for (const featureCase of args.case === 'all' ? FEATURE_CASES : [args.case]) {
        await fsp.writeFile(path.join(webRoot, PROBE_FILENAME), renderProbe(CASES[featureCase]));
        for (const runtimeMode of RUNTIME_MODES) {
          await fsp.writeFile(path.join(webRoot, 'index.html'), renderHarness(runtimeMode, args.memoryMode, CASES[featureCase]));
          const result = await runPollingPlaywright(url, args.timeoutMs, artifactsDir, {
            artifactPrefix: `subgroup-id-${featureCase}-${runtimeMode}`,
            stageMarker: 'SUBGROUP_STAGE',
            stagePrefix: `${featureCase} ${runtimeMode}`,
            launchBrowser,
          });
          delete result.console;
          results.push({ featureCase, runtimeMode, memoryMode: args.memoryMode, result });
        }
      }
      return results;
    });
  });

  writeStdout(`${JSON.stringify(runs, null, 2)}\n`);
  const failures = [...runs.flatMap(validateRun), ...validateBufferCounts(runs)];
  const outputs = new Set(runs.map(({ result }) => result.outputs?.[0]));
  if (failures.length === 0 && outputs.size !== 1) {
    failures.push(`completions differ across runs: ${JSON.stringify([...outputs])}`);
  }
  for (const failure of failures) process.stderr.write(`subgroup_id browser smoke: ${failure}\n`);
  return failures.length ? 1 : 0;
}

if (import.meta.main) await runMain('subgroup_id', main);
