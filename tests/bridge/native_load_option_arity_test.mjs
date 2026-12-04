import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { LlamaWebGpuBridge as BundledBridge } from '../../js/llama_webgpu_bridge.js';
import { LlamaWebGpuBridge } from '../../js/src/llama_webgpu_bridge.js';
import { createStubCore } from './bridge_operation_queue_fixtures.mjs';
import { readNativeCoreSource } from './native_core_source.mjs';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const coreSource = readNativeCoreSource();
const bridgeSources = ['js/src/runtime.ts', 'js/llama_webgpu_bridge.js'];

const expectedSites = {
  llamadart_webgpu_load_model: 1,
  llamadart_webgpu_load_model_from_url: 2,
};
const typesSpread = '...this._nativeLoadOptionTypes()';
const valuesSpread = '...this._nativeLoadOptionValues()';

const optionParameters = [
  { name: 'n_seq_max', field: '_nSeqMax', input: 21, expected: 21 },
  { name: 'use_mmap', field: '_useMmap', input: false, expected: 0 },
  { name: 'use_mlock', field: '_useMlock', input: true, expected: 1 },
  { name: 'flash_attn_type', field: '_flashAttention', input: 24, expected: 24 },
  { name: 'type_k', field: '_cacheTypeK', input: 25, expected: 25 },
  { name: 'type_v', field: '_cacheTypeV', input: 26, expected: 26 },
  { name: 'kv_unified', field: '_kvUnified', input: 27, expected: 27 },
  { name: 'rope_freq_base', field: '_ropeFrequencyBase', input: 28.5, expected: 28.5 },
  { name: 'rope_freq_scale', field: '_ropeFrequencyScale', input: 29.5, expected: 29.5 },
  { name: 'split_mode', field: '_splitMode', input: 30, expected: 30 },
  { name: 'main_gpu', field: '_mainGpu', input: 31, expected: 31 },
  { name: 'load_mtp', field: '_loadMtp', input: true, expected: 1 },
  { name: 'n_rs_seq', field: '_speculativeRollbackTokenMax', input: 33, expected: 33 },
];

const leadingValueTokens = {
  model_path: ['this._modelPath'],
  model_url: ['remoteFetchUrl', 'reloadUrl'],
  n_ctx: ['this._nCtx'],
  n_threads: ['this._threads'],
  n_threads_batch: ['this._threadsBatch'],
  n_batch: ['this._nBatch'],
  n_ubatch: ['this._nUbatch'],
  n_gpu_layers: ['this._effectiveGpuLayers', 'gpuLayers', 'candidateLayers'],
  chunk_size: ['chunkBytes', 'remoteFetchReloadChunkBytes'],
};

function nativeParameters(name) {
  const match = coreSource.match(
    new RegExp(`EMSCRIPTEN_KEEPALIVE\\s+int32_t\\s+${name}\\(([^)]*)\\)`),
  );
  assert.ok(match, `${name} is not exported from src/llama_webgpu_core.cpp`);
  return match[1]
    .split(',')
    .map((parameter) => parameter.trim())
    .filter(Boolean)
    .map((parameter) => ({
      name: parameter.match(/([A-Za-z_][A-Za-z0-9_]*)\s*$/)[1],
      type: parameter.includes('*') ? 'string' : 'number',
    }));
}

function readArrayLiteral(source, start) {
  const open = source.indexOf('[', start);
  assert.notEqual(open, -1, 'ccall argument array not found');
  const entries = [];
  let entry = '';
  let depth = 0;
  const pushEntry = () => {
    const text = entry.replace(/\s+/g, ' ').trim();
    if (text) entries.push(text);
    entry = '';
  };
  let index = open + 1;
  while (index < source.length) {
    const char = source[index];
    const next = source[index + 1];
    if (char === '/' && next === '/') {
      const lineEnd = source.indexOf('\n', index);
      assert.notEqual(lineEnd, -1, 'unterminated ccall argument array');
      index = lineEnd;
      continue;
    }
    if (char === '/' && next === '*') {
      const close = source.indexOf('*/', index + 2);
      assert.notEqual(close, -1, 'unterminated block comment in ccall argument array');
      index = close + 2;
      continue;
    }
    if (char === '"' || char === "'" || char === '`') {
      let close = index + 1;
      while (close < source.length && source[close] !== char) {
        close += source[close] === '\\' ? 2 : 1;
      }
      assert.ok(close < source.length, 'unterminated string in ccall argument array');
      entry += source.slice(index, close + 1);
      index = close + 1;
      continue;
    }
    if ('([{'.includes(char)) {
      depth += 1;
    } else if (')]}'.includes(char)) {
      if (depth === 0) {
        assert.equal(char, ']', 'malformed ccall argument array');
        pushEntry();
        return { entries, end: index + 1 };
      }
      depth -= 1;
    } else if (char === ',' && depth === 0) {
      pushEntry();
      index += 1;
      continue;
    }
    entry += char;
    index += 1;
  }
  throw new Error('unterminated ccall argument array');
}

function ccallSites(source, name) {
  const sites = [];
  const pattern = new RegExp(`ccall\\(\\s*["']${name}["']\\s*,\\s*["']number["']\\s*,`, 'g');
  for (const match of source.matchAll(pattern)) {
    const types = readArrayLiteral(source, match.index + match[0].length);
    const values = readArrayLiteral(source, types.end);
    sites.push({
      types: types.entries.map((entry) => entry.replace(/^["']|["']$/g, '')),
      values: values.entries,
    });
  }
  return sites;
}

function createRuntime() {
  return LlamaWebGpuBridge.prototype._createRuntime.call({ _config: {} });
}

const runtime = createRuntime();
const optionValues = runtime._nativeLoadOptionValues();
const optionTypes = runtime._nativeLoadOptionTypes();
assert.equal(optionTypes.length, optionValues.length);
assert.equal(optionValues.length, optionParameters.length);
assert.ok(optionTypes.every((type) => type === 'number'));
assert.ok(optionValues.every((value) => typeof value === 'number'));

const orderedRuntime = createRuntime();
for (const { field, input } of optionParameters) {
  assert.ok(field in orderedRuntime, `runtime has no ${field} field`);
  orderedRuntime[field] = input;
}
assert.deepEqual(
  orderedRuntime._nativeLoadOptionValues(),
  optionParameters.map(({ expected }) => expected),
  'option values are not emitted in native parameter order',
);

const derivedRuntime = createRuntime();
derivedRuntime._nativeLoadOptionValues = () => [1, 2, 3];
assert.deepEqual(
  derivedRuntime._nativeLoadOptionTypes(),
  ['number', 'number', 'number'],
  'option types must be derived from the option values',
);

for (const [name, expectedCount] of Object.entries(expectedSites)) {
  const nativeTypes = nativeParameters(name);
  const leadingCount = nativeTypes.length - optionParameters.length;
  assert.ok(leadingCount > 0, `${name} native signature is shorter than the option list`);
  assert.deepEqual(
    nativeTypes.slice(leadingCount).map(({ name: parameter }) => parameter),
    optionParameters.map(({ name: parameter }) => parameter),
    `${name} native trailing parameters do not match the option list`,
  );
  const leadingParameters = nativeTypes.slice(0, leadingCount);

  for (const sourcePath of bridgeSources) {
    const source = readFileSync(path.join(rootDir, sourcePath), 'utf8');
    const sites = ccallSites(source, name);
    assert.equal(sites.length, expectedCount, `${sourcePath}: ${name} ccall site count`);
    for (const [index, site] of sites.entries()) {
      const label = `${sourcePath}: ${name} site ${index + 1}`;
      assert.equal(site.types.at(-1), typesSpread, `${label} types must end with the option spread`);
      assert.equal(site.values.at(-1), valuesSpread, `${label} values must end with the option spread`);
      const leadingTypes = site.types.slice(0, -1);
      const leadingValues = site.values.slice(0, -1);
      assert.equal(leadingTypes.length, leadingValues.length, `${label} leading arity`);
      assert.deepEqual(
        [...leadingTypes, ...optionTypes],
        nativeTypes.map(({ type }) => type),
        `${label} argument types do not match the native signature`,
      );
      if (sourcePath === 'js/src/runtime.ts') {
        for (const [position, value] of leadingValues.entries()) {
          const parameter = leadingParameters[position].name;
          assert.ok(leadingValueTokens[parameter]?.includes(value), `${label}: ${parameter}=${value}`);
        }
      }
    }
  }
}

for (const remote of [false, true]) {
  const core = createStubCore();
  const calls = [];
  const ccall = core.ccall.bind(core);
  core.ccall = (name, result, types, args, ...rest) => {
    if (name === 'llamadart_webgpu_supports_pthreads') return 1;
    if (name === 'llamadart_webgpu_pthread_pool_size') return 4;
    if (name === 'llamadart_webgpu_probe') return 1;
    if (name === 'llamadart_webgpu_backends_json') return '["WebGPU","CPU"]';
    if (Object.hasOwn(expectedSites, name)) {
      calls.push({ name, types, args });
      return 0;
    }
    return ccall(name, result, types, args, ...rest);
  };
  const bundledRuntime = BundledBridge.prototype._createRuntime.call({
    _config: { coreModuleFactory: async () => core },
  });
  const url = 'https://models.test/model.gguf';
  const resolvedUrl = 'https://models.test/redirected.gguf';
  const name = remote ? 'llamadart_webgpu_load_model_from_url' : 'llamadart_webgpu_load_model';
  const localPath = '/models/model.gguf';
  const chunkBytes = 1048576;
  bundledRuntime._isSafari = true;
  bundledRuntime._canUseRemoteFetchBackend = () => remote;
  bundledRuntime._resolveRemoteFetchUrl = async () => ({ resolvedUrl, sizeBytes: 3 });
  bundledRuntime._getCachedModelResponse = async () => new Response(new Uint8Array([1, 2, 3]));
  bundledRuntime._resolveNativeLoadOptions = () => {
    for (const { field, input } of optionParameters) bundledRuntime[field] = input;
  };
  bundledRuntime.createCompletion = async () => {
    if (calls.length === 1) throw new Error('Test Safari GPU retry');
    return 'A valid completion.';
  };
  try {
    await bundledRuntime.loadModelFromUrl(url, {
      nCtx: 271, nThreads: 2, nThreadsBatch: 3, nBatch: 96, nUbatch: 64, nGpuLayers: 7,
      safariMaxGpuLayers: 7,
      forceRemoteFetchBackend: remote, remoteFetchChunkBytes: chunkBytes,
      modelBytesHint: 3, useCache: false, jsBackedModelStaging: false,
    });
    assert.equal(calls.length, 2, `${name}: initial and Safari retry call count`);
    for (const [index, call] of calls.entries()) {
      const layers = index === 0 ? 7 : 1;
      assert.equal(call.name, name);
      assert.deepEqual(call.types, nativeParameters(name).map(({ type }) => type));
      assert.deepEqual(call.args, [
        remote ? (index === 0 ? resolvedUrl : url) : localPath, 271, 2, 3, 96, 64, layers,
        ...(remote ? [chunkBytes] : []),
        ...optionParameters.map(({ expected }) => expected),
      ], `${name}: bundled native argument order at ${layers} GPU layers`);
    }
  } finally {
    await bundledRuntime.dispose();
  }
}

console.log('Native load option arity tests passed');
