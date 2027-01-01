import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  SPECULATIVE_DECODING_STRATEGIES,
  completionCapabilitiesFrom,
  resolveCompletionSamplingOptions,
} from '../../js/src/internal/completion_options.ts';
import * as smoke from '../../scripts/smoke/speculative.mjs';
import { createDirectBridge, createWorkerBridge } from './bridge_operation_queue_fixtures.mjs';
import { readNativeCoreSource } from './native_core_source.mjs';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const coreSource = readNativeCoreSource();
const cmake = readFileSync(path.join(rootDir, 'CMakeLists.txt'), 'utf8');
const wrappers = readFileSync(path.join(rootDir, 'src/llama_webgpu_speculative.cpp'), 'utf8');
const dts = readFileSync(path.join(rootDir, 'js/src/llama_webgpu_bridge.d.ts'), 'utf8');

const ALL_STRATEGIES = Object.fromEntries(SPECULATIVE_DECODING_STRATEGIES.map((name) => [name, true]));
const CAPABILITIES = JSON.stringify({ minP: true, presencePenalty: true, thinkingBudget: true, speculativeDecoding: ALL_STRATEGIES });
const SPECULATIVE_USAGE = { draftTokens: 9, acceptedDraftTokens: 6, draftAttempts: 4, verifyTokens: 13, replayTokens: 2 };

function resolve(speculativeDecoding, extra = {}) {
  return resolveCompletionSamplingOptions({ speculativeDecoding, ...extra }).speculative;
}

function functionBody(signature) {
  const start = coreSource.indexOf(signature);
  assert.ok(start >= 0, `${signature} not found in the native core`);
  return coreSource.slice(start, coreSource.indexOf('\n}\n', start));
}

function nativeParameterNames(name) {
  const match = coreSource.match(new RegExp(`EMSCRIPTEN_KEEPALIVE\\s+int32_t\\s+${name}\\(([^)]*)\\)`));
  assert.ok(match, `${name} is not exported`);
  return match[1].split(',').map((parameter) => parameter.trim().match(/(\w+)$/)[1]);
}

// A direct bridge whose stub core reports every strategy, records the
// speculative setter and begin calls in order, and reports `usage`.
function directBridge({ capabilities = CAPABILITIES, usage = null, setterRc = 0 } = {}) {
  const { bridge, core } = createDirectBridge({ hello: ['a', 'b'] });
  const calls = [];
  const ccall = core.ccall.bind(core);
  core.ccall = (name, returnType, argTypes, args) => {
    if (name === 'llamadart_webgpu_completion_capabilities_json') {
      return capabilities;
    }
    if (name === 'llamadart_webgpu_set_next_speculative') {
      calls.push({ name, argTypes, args, files: [...core.files()] });
      if (setterRc !== 0) core.lastError = 'Unknown speculative decoding strategy: x';
      return setterRc;
    }
    if (name === 'llamadart_webgpu_begin_generation_bytes') {
      calls.push({ name, files: [...core.files()] });
    }
    if (name === 'llamadart_webgpu_last_generation_usage_json' && usage) {
      return JSON.stringify({ ...core.usage, speculative: usage });
    }
    return ccall(name, returnType, argTypes, args);
  };
  const files = new Map();
  core.FS.writeFile = (file, bytes) => files.set(file, bytes);
  core.FS.unlink = (file) => files.delete(file);
  core.files = () => files.keys();
  core.fileBytes = files;
  core._llamadart_webgpu_completion_capabilities_json = () => 0;
  return { bridge, core, calls };
}

const CASES = [
  ['draftTokenMax resolves per strategy as native llamadart resolves it', () => {
    assert.equal(resolve({ strategies: ['draft-simple'] }).draftTokenMax, 3);
    assert.deepEqual(resolve({ strategies: ['draft-dflash2'] }).strategies, ['draft-dflash2']);
    assert.equal(resolve({ strategies: ['draft-mtp'], draftTokenMax: 5 }).draftTokenMax, 5);
    assert.equal(resolve({ strategies: ['ngram-simple'] }).draftTokenMax, 48);
    assert.equal(resolve({ strategies: ['ngram-map-k'], ngramSizeM: 8 }).draftTokenMax, 8);
    assert.equal(resolve({ strategies: ['ngram-cache'] }).draftTokenMax, 8);
    const mod = resolve({ strategies: ['ngram-mod'] });
    assert.equal(mod.draftTokenMax, 64);
    assert.equal(mod.ngramTokenMax, 0);
    const modWithMax = resolve({ strategies: ['ngram-mod'], draftTokenMax: 10 });
    assert.equal(modWithMax.draftTokenMax, 10);
    assert.equal(modWithMax.ngramTokenMax, 10, 'ngram-mod inherits draftTokenMax');
    assert.equal(resolve({ strategies: ['ngram-mod'], ngramTokenMax: 16, draftTokenMax: 4 }).draftTokenMax, 16);
    assert.equal(resolve({ strategies: ['ngram-mod'], ngramTokenMax: 0 }).draftTokenMax, 64, 'a zero maximum falls back to 64');
    assert.equal(resolve({ strategies: ['draft-simple'], draftTokenMax: 0 }).draftTokenMax, 64, 'as native llamadart resolves it');
    assert.equal(resolve({ strategies: ['ngram-simple'], draftTokenMax: 4 }).ngramTokenMax, 0);
    assert.equal(resolve({ strategies: ['ngram-mod', 'draft-simple'] }).draftTokenMax, 64);
  }],

  ['strategies keep their order without duplicates and unset knobs keep llama.cpp defaults', () => {
    assert.deepEqual(resolve({ strategies: ['ngram-mod', 'draft-eagle3', 'ngram-mod'] }), {
      strategies: ['ngram-mod', 'draft-eagle3'],
      draftTokenMax: 64,
      draftTokenMin: 0,
      minProbability: -1,
      draftSplitProbability: -1,
      ngramSizeN: 0,
      ngramSizeM: 0,
      ngramMinHits: 0,
      ngramMatch: 0,
      ngramTokenMin: -1,
      ngramTokenMax: 0,
      ngramCacheStatic: null,
      ngramCacheDynamic: null,
    });
    assert.equal(resolve(null), null);
    assert.equal(resolve(undefined), null);
  }],

  ['invalid configurations reject with the native llamadart rules', () => {
    const invalid = [
      [{ strategies: [] }, TypeError, /strategies must be a non-empty array/],
      [{ strategies: 'ngram-mod' }, TypeError, /strategies must be a non-empty array/],
      [{ strategies: ['mtp'] }, TypeError, /unknown strategy "mtp"/],
      [{ strategies: ['draft-lilicorr'] }, TypeError, /unknown strategy "draft-lilicorr"/],
      [{ strategies: ['draft-dflash', 'draft-dflash2'] }, Error, /at most one draft-\* strategy/],
      [{ strategies: ['ngram-mod'], draftTokenMax: -1 }, RangeError, /draftTokenMax must be an integer from 0/],
      [{ strategies: ['ngram-mod'], draftTokenMax: 1.5 }, RangeError, /draftTokenMax/],
      [{ strategies: ['draft-simple'], minProbability: 1.5 }, RangeError, /minProbability must be a number from 0 to 1/],
      [{ strategies: ['draft-simple'], draftSplitProbability: Number.NaN }, RangeError, /draftSplitProbability/],
      [{ strategies: ['ngram-simple'], ngramSizeN: 65536 }, RangeError, /ngramSizeN must be an integer from 1 to 65535/],
      [{ strategies: ['ngram-mod'], ngramMatch: 65536 }, RangeError, /ngramMatch must be an integer from 1 to 65535/],
      [{ strategies: ['ngram-mod'], ngramTokenMin: 9, ngramTokenMax: 8 }, RangeError, /ngramTokenMin \(9\) must not exceed ngramTokenMax \(8\)/],
      [{ strategies: ['draft-simple'], draftTokenMin: 4 }, RangeError, /draftTokenMin \(4\) must not exceed the draft token maximum \(3\)/],
      [{ strategies: ['ngram-cache'], ngramCacheStatic: 3 }, TypeError, /ngramCacheStatic must be a URL string/],
      [{ strategies: ['ngram-cache'], ngramCacheStatic: new Uint8Array() }, TypeError, /ngramCacheStatic is empty/],
      [{ strategies: ['draft-simple', 'draft-mtp'] }, Error, /at most one draft-\* strategy/],
      [{ strategies: ['ngram-mod'], draftTokenMin: 1 }, Error, /do not support draftTokenMin/],
      [{ strategies: ['ngram-mod'], minProbability: 0.5 }, Error, /minProbability/],
      [{ strategies: ['ngram-mod'], ngramCacheStatic: 'cache.lcs' }, Error, /need the ngram-cache strategy/],
    ];
    for (const [config, type, message] of invalid) {
      assert.throws(() => resolve(config), (error) => {
        assert.equal(error.constructor, type, `${JSON.stringify(config)} threw ${error.name}`);
        assert.match(error.message, message);
        return true;
      });
    }
    assert.throws(() => resolve(8), TypeError);
    const mtp = { strategies: ['draft-mtp'] };
    assert.throws(() => resolve(mtp, { parts: [{ type: 'image', bytes: new Uint8Array([1]) }] }), /text-only prompts/);
    assert.throws(
      () => resolve(mtp, { thinkingBudget: { maxTokens: 1, startTag: '<think>', endTag: '</think>' } }),
      /cannot be combined with CompletionOptions\.thinkingBudget/,
    );
    assert.throws(() => resolve(mtp, { grammar: 'root ::= "a"' }), /does not support CompletionOptions\.grammar/);
    assert.equal(resolve(mtp, { grammar: '' }).strategies[0], 'draft-mtp');
  }],

  ['the core consumes the settings in the begin call that follows them', async () => {
    const { bridge, core, calls } = directBridge({ usage: SPECULATIVE_USAGE });
    let usage = null;
    const cache = new Int32Array([1, 2, -1, -1, 1, 3, 1]);
    const text = await bridge.createCompletion('hello', {
      nPredict: 7,
      speculativeDecoding: {
        strategies: ['ngram-cache', 'draft-simple'],
        draftTokenMin: 1,
        minProbability: 0.25,
        draftSplitProbability: 0.5,
        ngramSizeN: 3,
        ngramSizeM: 5,
        ngramMinHits: 2,
        ngramMatch: 4,
        ngramTokenMin: 1,
        ngramTokenMax: 6,
        ngramCacheStatic: cache,
        ngramCacheDynamic: cache.buffer,
      },
      onUsage: (value) => {
        usage = value;
      },
    });
    assert.equal(text, 'ab');
    assert.deepEqual(calls.map(({ name }) => name), [
      'llamadart_webgpu_set_next_speculative',
      'llamadart_webgpu_begin_generation_bytes',
    ]);

    const [setter, begin] = calls;
    const names = nativeParameterNames('llamadart_webgpu_set_next_speculative');
    assert.equal(setter.args.length, names.length);
    assert.equal(setter.argTypes.length, names.length);
    const arg = (name) => setter.args[names.indexOf(name)];
    assert.equal(arg('type_names'), 'ngram-cache,draft-simple');
    assert.deepEqual(
      ['draft_n_max', 'draft_n_min', 'p_min', 'p_split', 'ngram_size_n', 'ngram_size_m', 'ngram_min_hits',
        'ngram_match', 'ngram_n_min', 'ngram_n_max', 'max_tokens'].map(arg),
      [8, 1, 0.25, 0.5, 3, 5, 2, 4, 1, 6, 7],
    );
    assert.deepEqual(
      names.map((name, index) => [name, setter.argTypes[index]]).filter(([, type]) => type === 'string').map(([name]) => name),
      ['type_names', 'cache_static_path', 'cache_dynamic_path'],
    );
    assert.deepEqual(setter.files, [arg('cache_static_path'), arg('cache_dynamic_path')]);
    assert.deepEqual([...begin.files], setter.files, 'the caches stay staged until the begin call');
    assert.deepEqual([...core.files()], [], 'the staged caches are deleted');
    assert.deepEqual(usage.speculative, SPECULATIVE_USAGE);
  }],

  ['n-gram cache bytes reach the core unchanged', async () => {
    const { bridge, core } = directBridge();
    const written = [];
    const writeFile = core.FS.writeFile;
    core.FS.writeFile = (file, bytes) => {
      written.push([...bytes]);
      writeFile(file, bytes);
    };
    const words = new Int32Array([7, 8, -1, -1, 1, 9, 2]);
    const view = new Uint8Array(words.buffer, 4, 8);
    await bridge.createCompletion('hello', { speculativeDecoding: { strategies: ['ngram-cache'], ngramCacheStatic: view } });
    assert.deepEqual(written, [[...view]]);
  }],

  ['the generation ends through an async core call', async () => {
    const { bridge, core } = directBridge();
    const ends = [];
    const ccall = core.ccall;
    core.ccall = (name, returnType, argTypes, args, opts) => {
      if (name === 'llamadart_webgpu_end_generation') ends.push(opts);
      return ccall(name, returnType, argTypes, args, opts);
    };
    await bridge.createCompletion('hello', { speculativeDecoding: { strategies: ['ngram-mod'] } });
    assert.deepEqual(ends, [{ async: true }]);
  }],

  ['a completion without speculative decoding reports no speculative usage and never calls the setter', async () => {
    const { bridge, calls } = directBridge();
    let usage = null;
    await bridge.createCompletion('hello', { onUsage: (value) => { usage = value; } });
    assert.deepEqual(calls.map(({ name }) => name), ['llamadart_webgpu_begin_generation_bytes']);
    assert.equal('speculative' in usage, false);
  }],

  ['a rejected setter call rejects before generation and deletes staged caches', async () => {
    const { bridge, core, calls } = directBridge({ setterRc: -1 });
    await assert.rejects(
      bridge.createCompletion('hello', {
        speculativeDecoding: { strategies: ['ngram-cache'], ngramCacheStatic: new Uint8Array([1]) },
      }),
      /Failed to configure speculative decoding: Unknown speculative decoding strategy/,
    );
    assert.deepEqual(calls.map(({ name }) => name), ['llamadart_webgpu_set_next_speculative']);
    assert.deepEqual([...core.files()], []);
  }],

  ['a strategy the core does not report reads as unsupported', () => {
    const flags = completionCapabilitiesFrom('{"speculativeDecoding":{"draft-dflash":true}}').speculativeDecoding;
    assert.equal(flags['draft-dflash'], true);
    assert.equal(flags['draft-dflash2'], false);
  }],

  ['a core without speculative strategies rejects speculative decoding', async () => {
    const { bridge, calls } = directBridge({ capabilities: JSON.stringify({ minP: true }) });
    await assert.rejects(
      bridge.createCompletion('hello', { speculativeDecoding: { strategies: ['ngram-mod'] } }),
      /does not support CompletionOptions\.speculativeDecoding\.$/,
    );
    assert.deepEqual(calls, []);
  }],

  ['a speculative generation failure never reloads the model on the CPU', async () => {
    const { bridge, core } = directBridge();
    core.scripts.hello = [new Error('failed to decode')];
    let recoveries = 0;
    bridge._runtime._shouldAttemptGenerationRecovery = () => true;
    bridge._runtime._recoverGenerationWithCpuFallback = async () => {
      recoveries += 1;
      return false;
    };
    await assert.rejects(
      bridge.createCompletion('hello', { speculativeDecoding: { strategies: ['ngram-mod'] } }),
      /failed to decode/,
    );
    assert.equal(recoveries, 0);
    await assert.rejects(bridge.createCompletion('hello'), /failed to decode/);
    assert.equal(recoveries, 1, 'a plain completion still recovers');
  }],

  ['an invalid configuration rejects before a worker request and a valid one is forwarded', async () => {
    const calls = [];
    const bridge = createWorkerBridge({
      _callWorker: async (method, args) => {
        calls.push([method, structuredClone(args)]);
        return 'x';
      },
    });
    await assert.rejects(bridge.createCompletion('hello', { speculativeDecoding: { strategies: [] } }), TypeError);
    await assert.rejects(
      bridge.createCompletion('hello', { grammar: 'root ::= "a"', speculativeDecoding: { strategies: ['ngram-mod'] } }),
      /does not support CompletionOptions\.grammar/,
    );
    assert.deepEqual(calls, []);
    const bytes = new Uint8Array([1, 2, 3]);
    await bridge.createCompletion('hello', {
      speculativeDecoding: { strategies: ['ngram-cache'], ngramCacheStatic: bytes },
    });
    assert.equal(calls[0][0], 'createCompletion');
    assert.deepEqual([...calls[0][1][1].speculativeDecoding.ngramCacheStatic], [1, 2, 3]);

    globalThis.window = { location: { href: 'https://app.example/page/index.html' } };
    try {
      await bridge.createCompletion('hello', {
        speculativeDecoding: { strategies: ['ngram-cache'], ngramCacheStatic: 'caches/a.lcs', ngramCacheDynamic: '/b.lcs' },
      });
    } finally {
      delete globalThis.window;
    }
    const forwarded = calls[1][1][1].speculativeDecoding;
    assert.equal(forwarded.ngramCacheStatic, 'https://app.example/page/caches/a.lcs', 'relative to the page, not the worker');
    assert.equal(forwarded.ngramCacheDynamic, 'https://app.example/b.lcs');
  }],

  ['a worker draft load sends an absolute URL, forwards progress and is remembered until the model changes', async () => {
    const calls = [];
    const bridge = createWorkerBridge({
      _callWorker: async (method, args, onEvent) => {
        calls.push([method, structuredClone(args)]);
        onEvent?.({ event: 'progress', payload: { loaded: 1, total: 2 } });
        return { architecture: 'llama' };
      },
    });
    const progress = [];
    const controller = new AbortController();
    const info = await bridge.loadDraftModel('https://example.invalid/draft.gguf', {
      useCache: false,
      signal: controller.signal,
      progressCallback: (event) => progress.push(event),
    });
    assert.deepEqual(info, { architecture: 'llama' });
    assert.deepEqual(calls, [['loadDraftModel', ['https://example.invalid/draft.gguf', { useCache: false }]]]);
    assert.deepEqual(progress, [{ loaded: 1, total: 2 }]);
    assert.deepEqual(bridge._loadedDraftModel, { url: 'https://example.invalid/draft.gguf', options: { useCache: false } });

    calls.length = 0;
    bridge._workerModelMissing = false;
    await bridge._loadRememberedModelIntoWorker({ nGpuLayers: 0 });
    assert.deepEqual(calls.map(([method]) => method), ['loadModelFromUrl', 'loadMultimodalProjector', 'loadDraftModel']);
    assert.deepEqual(calls[2][1], ['https://example.invalid/draft.gguf', { useCache: false }]);

    bridge._rememberLoadedModel('other.gguf', {});
    assert.equal(bridge._loadedDraftModel, null, 'a new target model drops the draft');
  }],

  ['a failed draft reload after a worker restart forgets the draft instead of failing the model reload', async () => {
    const warnings = [];
    const bridge = createWorkerBridge({
      _loadedDraftModel: { url: 'https://example.invalid/draft.gguf', options: {} },
      _emitBridgeWarn: (message) => warnings.push(message),
      _callWorker: async (method) => {
        if (method === 'loadDraftModel') throw new Error('Failed to fetch draft model: 404 Not Found');
        return 1;
      },
    });
    await bridge._loadRememberedModelIntoWorker({ nGpuLayers: 0 });
    assert.equal(bridge._loadedDraftModel, null);
    assert.match(warnings.join('\n'), /draft model reload failed .*404 Not Found.*call loadDraftModel again/);
  }],

  ['a worker restart and a CPU fallback restore both the draft model and the applied LoRA adapters', async () => {
    const workerCalls = [];
    const runtimeCalls = [];
    const runtime = {
      _modelBytes: 0,
      _runtimeNotes: [],
      _draftModel: null,
      nextHandle: 90,
      async loadModelFromUrl(url) {
        runtimeCalls.push(['loadModelFromUrl', url]);
        this._modelBytes = 1;
        this._draftModel = null;
      },
      async loadDraftModel(url, options) {
        runtimeCalls.push(['loadDraftModel', url, options.useCache]);
        this._draftModel = { url };
        return { architecture: 'llama' };
      },
      getLoraAdapterCapabilities: () => ({ apiVersion: 1, supported: true, from: 'runtime' }),
      async loadLoraAdapter(source) {
        runtimeCalls.push(['loadLoraAdapter', source]);
        return { handle: this.nextHandle++ };
      },
      async setLoraAdapter(handle, scale) {
        runtimeCalls.push(['setLoraAdapter', handle, scale]);
      },
      async clearLoraAdapters() {
        runtimeCalls.push(['clearLoraAdapters']);
      },
      async tokenize(text) {
        runtimeCalls.push(['tokenize', text]);
        return [1];
      },
    };
    let workerDies = false;
    const bridge = createWorkerBridge({
      _loadedMmProjUrl: null,
      _createRuntime: () => runtime,
      _callWorker: async (method, args) => {
        if (workerDies) throw new Error('Bridge worker request failed: worker terminated');
        workerCalls.push([method, ...args]);
        if (method === 'loadLoraAdapter') return { handle: 70 + workerCalls.length };
        if (method === 'loadDraftModel') return { architecture: 'llama' };
        return undefined;
      },
    });
    await bridge.loadDraftModel('https://example.invalid/draft.gguf', { useCache: false });
    const adapter = await bridge.loadLoraAdapter('https://example.invalid/a.gguf');
    await bridge.setLoraAdapter(adapter.handle, 0.5);

    workerCalls.length = 0;
    bridge._workerProxy = { dispose: async () => {} };
    bridge._workerModelMissing = true;
    await bridge.tokenize('x');
    assert.deepEqual(workerCalls.map(([method]) => method), [
      'loadModelFromUrl',
      'loadDraftModel',
      'clearLoraAdapters',
      'loadLoraAdapter',
      'setLoraAdapter',
      'tokenize',
    ], 'a restarted worker gets the model, the draft and the applied adapter back');
    assert.deepEqual(workerCalls[1].slice(1), ['https://example.invalid/draft.gguf', { useCache: false }]);
    assert.deepEqual(workerCalls[4].slice(2), [0.5]);

    workerDies = true;
    await bridge.tokenize('y');
    assert.equal(bridge._workerProxy, null);
    const restored = [
      ['loadModelFromUrl', 'model.gguf'],
      ['clearLoraAdapters'],
      ['loadLoraAdapter', 'https://example.invalid/a.gguf'],
      ['setLoraAdapter', 90, 0.5],
      ['loadDraftModel', 'https://example.invalid/draft.gguf', false],
    ];
    assert.deepEqual(runtimeCalls, [...restored, ['tokenize', 'y']],
      'the main-thread runtime gets the model, the applied adapter and the draft before the retried call');
    assert.deepEqual(bridge._loadedDraftModel, { url: 'https://example.invalid/draft.gguf', options: { useCache: false } });

    runtimeCalls.length = 0;
    await bridge._ensureRuntimeReadyAfterWorkerFallback({ _llamadartForceRuntimeReload: true }, null);
    assert.deepEqual(runtimeCalls, [
      ['loadModelFromUrl', 'model.gguf'],
      ['clearLoraAdapters'],
      ['loadLoraAdapter', 'https://example.invalid/a.gguf'],
      ['setLoraAdapter', 91, 0.5],
      ['loadDraftModel', 'https://example.invalid/draft.gguf', false],
    ], 'a forced CPU reload restores both again');

    runtimeCalls.length = 0;
    await bridge._ensureRuntimeReadyAfterWorkerFallback({}, null);
    assert.deepEqual(runtimeCalls, [], 'a runtime that still holds both reloads neither');
  }],

  ['unloading a draft forgets it', async () => {
    const calls = [];
    const bridge = createWorkerBridge({
      _loadedDraftModel: { url: 'https://example.invalid/draft.gguf', options: {} },
      _callWorker: async (method) => {
        calls.push(method);
      },
    });
    await bridge.unloadDraftModel();
    assert.deepEqual(calls, ['unloadDraftModel']);
    assert.equal(bridge._loadedDraftModel, null);
  }],

  ['a draft that cannot fit names the memory64 core on wasm32', async () => {
    for (const [variant, pattern] of [
      ['wasm32', /The draft model needs about 1 MiB but only 0 MiB of WebAssembly memory is left; the wasm32 core addresses at most 4 GiB; memory64 is required/],
      ['wasm64', /only 0 MiB of WebAssembly memory is left; free memory by unloading other models or use a smaller draft model\.$/],
    ]) {
      const { bridge, core } = directBridge();
      const runtime = bridge._runtime;
      runtime._coreVariant = variant;
      const ccall = core.ccall;
      const trace = [];
      core.ccall = (name, ...rest) => {
        trace.push(name);
        if (name === 'llamadart_webgpu_heap_headroom_bytes') return 1000;
        if (name === 'llamadart_webgpu_draft_model_free') return 0;
        return ccall(name, ...rest);
      };
      runtime._getCachedModelResponse = async () => new Response(new Uint8Array(5000), {
        headers: { 'content-length': '5000' },
      });
      await assert.rejects(runtime.loadDraftModel('https://example.invalid/draft.gguf'), pattern);
      assert.equal(trace.includes('llamadart_webgpu_draft_model_load'), false);
      assert.equal(runtime._draftModel, null);
    }
  }],

  ['a direct draft load stages the file, loads it, deletes it and keeps the target cache fields', async () => {
    const { bridge, core } = directBridge();
    const runtime = bridge._runtime;
    runtime._coreVariant = 'wasm32';
    runtime._modelSource = 'cache';
    runtime._modelCacheState = 'hit';
    runtime._modelCacheName = 'target-cache';
    const opened = [];
    core.FS.open = (file) => {
      opened.push(file);
      return 1;
    };
    const ccall = core.ccall;
    const loads = [];
    core.ccall = (name, returnType, argTypes, args, ...rest) => {
      if (name === 'llamadart_webgpu_heap_headroom_bytes') return 1 << 30;
      if (name === 'llamadart_webgpu_draft_model_free') return 0;
      if (name === 'llamadart_webgpu_draft_model_load') {
        loads.push(args[0]);
        return Promise.resolve(0);
      }
      if (name === 'llamadart_webgpu_draft_model_info_json') return '{"architecture":"dflash","strategy":"draft-dspark"}';
      return ccall(name, returnType, argTypes, args, ...rest);
    };
    runtime._getCachedModelResponse = async (_url, options) => {
      assert.equal(options.useCache, false);
      assert.equal(options.requireReadableStream, true);
      runtime._modelSource = 'network';
      runtime._modelCacheState = 'disabled';
      runtime._modelCacheName = 'other';
      return new Response(new Uint8Array(16), { headers: { 'content-length': '16' } });
    };
    const info = await bridge.loadDraftModel('https://example.invalid/models/draft.gguf', { useCache: false });
    assert.deepEqual(info, { architecture: 'dflash', strategy: 'draft-dspark' });
    assert.deepEqual(loads, ['/draft/draft.gguf']);
    assert.deepEqual(opened, ['/draft/draft.gguf']);
    assert.deepEqual(
      [runtime._modelSource, runtime._modelCacheState, runtime._modelCacheName],
      ['cache', 'hit', 'target-cache'],
    );
    assert.equal(runtime._draftModel.url, 'https://example.invalid/models/draft.gguf');
    assert.deepEqual(bridge._loadedDraftModel, { url: 'https://example.invalid/models/draft.gguf', options: { useCache: false } });
  }],

  ['an EAGLE3 or DFlash draft for another hidden size is rejected at load', async () => {
    const load = functionBody('static int32_t load_draft_model(');
    const gate = load.indexOf('if (draft_hidden_size >= 0 && draft_hidden_size != target_hidden_size) {');
    assert.ok(gate > 0 && gate < load.indexOf('g_draft_model = model;'), 'the draft is never kept');
    assert.match(load.slice(gate), /^[^}]*llama_model_free\(model\);[^}]*return -5;/);
    const width = functionBody('int64_t draft_target_hidden_size(');
    assert.match(width, /architecture == "dflash"\) \{\s*return llama_model_n_embd\(draft_model\);/);
    assert.match(width, /"eagle3\.target_hidden_size"/);
    assert.ok(
      smoke.GROUPS.smollm2.rejections.some((rejection) => rejection.draft && /hidden size is 960/.test(rejection.error)),
      'the smoke loads a 1024-wide draft for the 960-wide SmolLM2 target',
    );

    const { bridge, core } = directBridge();
    const runtime = bridge._runtime;
    const message = "The dflash draft model reads target hidden states of size 1024, but the loaded model's hidden size is 960";
    const ccall = core.ccall;
    core.ccall = (name, returnType, argTypes, args, ...rest) => {
      if (name === 'llamadart_webgpu_heap_headroom_bytes') return 1 << 30;
      if (name === 'llamadart_webgpu_draft_model_free') return 0;
      if (name === 'llamadart_webgpu_draft_model_load') return Promise.resolve(-5);
      if (name === 'llamadart_webgpu_last_error') return message;
      return ccall(name, returnType, argTypes, args, ...rest);
    };
    runtime._getCachedModelResponse = async () => new Response(new Uint8Array(16), { headers: { 'content-length': '16' } });
    await assert.rejects(
      bridge.loadDraftModel('https://example.invalid/draft.gguf'),
      (error) => error.message === `Failed to load draft model: ${message}`,
    );
    assert.equal(runtime._draftModel, null);
    assert.equal(bridge._loadedDraftModel, null);
  }],

  ['a core that does not list a strategy rejects it, alone or mixed', async () => {
    const { 'draft-dflash2': _, ...older } = ALL_STRATEGIES;
    for (const strategies of [['draft-dflash2'], ['ngram-mod', 'draft-dflash2']]) {
      const { bridge, calls } = directBridge({ capabilities: JSON.stringify({ speculativeDecoding: older }) });
      await assert.rejects(
        bridge.createCompletion('hello', { speculativeDecoding: { strategies } }),
        /WebGPU core does not support the draft-dflash2 speculative decoding strategy.*Update the core assets/,
      );
      assert.deepEqual(calls, []);
    }
    // A listed but unavailable strategy keeps the core's own diagnosis.
    const { bridge, calls } = directBridge({
      capabilities: JSON.stringify({ speculativeDecoding: { ...ALL_STRATEGIES, 'draft-dflash2': false } }),
    });
    await bridge.createCompletion('hello', { speculativeDecoding: { strategies: ['draft-dflash2'] } });
    assert.deepEqual(calls.map(({ name }) => name), [
      'llamadart_webgpu_set_next_speculative',
      'llamadart_webgpu_begin_generation_bytes',
    ]);
  }],

  ['the browser smoke covers every strategy with pinned files and fails a mismatch', () => {
    const covered = new Set(Object.values(smoke.GROUPS).flatMap((group) => group.runs.flatMap((run) => run.strategies)));
    assert.deepEqual([...covered].sort(), [...SPECULATIVE_DECODING_STRATEGIES].sort());
    for (const group of Object.values(smoke.GROUPS)) {
      for (const key of smoke.groupFiles(group)) {
        assert.ok(key === 'smoke_model' || /^[0-9a-f]{64}$/.test(smoke.FILES[key]?.sha256), `${key} is not pinned`);
      }
    }
    const entry = {
      group: 'tiny',
      mode: 'wasm32 direct',
      failures: [],
      coreVariant: 'wasm32',
      execution: 'main-thread',
    };
    assert.deepEqual(smoke.validatePayload({ ok: true, modeResults: [entry] }, ['tiny'], ['wasm32'], ['direct']), []);
    assert.deepEqual(
      smoke.validatePayload({ ok: true, modeResults: [entry] }, ['tiny'], ['wasm32'], ['direct'], true),
      ['tiny wasm32 direct: shared draft buffer growth case did not run'],
    );
    assert.deepEqual(
      smoke.validatePayload(
        { ok: true, modeResults: [{ ...entry, failures: ['ngram-mod: output differs from the baseline'] }] },
        ['tiny'],
        ['wasm32'],
        ['direct'],
      ),
      ['tiny wasm32 direct: ngram-mod: output differs from the baseline'],
    );
    assert.match(
      smoke.validatePayload({ ok: true, modeResults: [] }, ['tiny'], ['wasm32'], ['direct'])[0],
      /mode results missing/,
    );
    const html = smoke.renderHarness([{ name: 'tiny', ...smoke.GROUPS.tiny }], 256, ['wasm32'], ['direct'], 99);
    assert.match(html, /speculativeDecoding\[strategy\] === true/);
    assert.match(html, /"gpuLayers":99/);
    assert.equal(smoke.parseArgs([]).group, 'tiny');
    assert.equal(smoke.parseArgs([]).gpuLayers, 0);
  }],

  ['the declared strategies, capability flags and core strategy names agree', () => {
    const union = dts.match(/export type SpeculativeDecodingStrategy =([^;]+);/)[1];
    assert.deepEqual([...union.matchAll(/'([a-z0-9-]+)'/g)].map(([, name]) => name), SPECULATIVE_DECODING_STRATEGIES);
    const body = functionBody('llamadart_webgpu_completion_capabilities_json()');
    assert.deepEqual([...body.matchAll(/\{"([a-z0-9-]+)",/g)].map(([, name]) => name), SPECULATIVE_DECODING_STRATEGIES);
    const upstream = readFileSync(
      path.join(rootDir, 'src/core/exports_speculative.inc'),
      'utf8',
    );
    assert.match(upstream, /common_speculative_type_from_name\(name\)/, 'the core maps names through llama.cpp');
  }],

  ['the exception allowlist is limited to the bridge wrappers and required native unwind frames', () => {
    const allowed = cmake.match(/-sEXCEPTION_CATCHING_ALLOWED=\[([^\]]*)\]/)[1];
    const names = allowed.split(',').map((name) => name.trim().replace(/^'|'$/g, ''));
    const speculativeWrappers = [
      'llamadart_webgpu_draft_model_load_file',
      'llamadart_webgpu_draft_context_init',
      'llamadart_webgpu_speculative_init',
    ];
    const llamaUnwind = [
      'llama_sampler_init_dry',
      '_ZNK11llama_vocab4impl8tokenizeERKNSt3__212basic_stringIcNS1_11char_traitsIcEENS1_9allocatorIcEEEEbb',
      '_ZN25llm_tokenizer_spm_session9resegmentER10llm_symbolRNSt3__26vectorIiNS2_9allocatorIiEEEE',
      '_Z22unicode_cpts_from_utf8RKNSt3__212basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEE',
      '_ZL17llama_decode_textRKNSt3__212basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEE',
      '_ZN11llama_vocab4impl4loadER18llama_model_loaderRK6LLM_KV',
      '_ZN25llm_tokenizer_ugm_session16normalize_prefixERKNSt3__212basic_stringIcNS0_11char_traitsIcEENS0_9allocatorIcEEEEm',
      '_ZN18llama_model_arwkv717load_arch_tensorsER18llama_model_loader',
    ];
    assert.deepEqual(names, [
      'llamadart_webgpu_grammar_sampler_init',
      'llamadart_webgpu_grammar_sampler_accept',
      'llamadart_webgpu_dry_sampler_init',
      ...llamaUnwind,
      'llamadart_webgpu_lora_adapter_init',
      ...speculativeWrappers,
      'llamadart_webgpu_state_set_data',
      'llamadart_webgpu_state_read_file',
      'llamadart_webgpu_read_media_embedding',
      'llama_init_from_model',
      '_ZN13llama_contextC2ERK11llama_model20llama_context_params',
      '_ZN13llama_context13sched_reserveEv',
      '_ZL31llama_model_load_from_file_implP12gguf_contextPFvP11ggml_tensorPvES3_RKNSt3__212basic_stringIcNS6_11char_traitsIcEENS6_9allocatorIcEEEERNS6_6vectorISC_NSA_ISC_EEEEP8_IO_FILE18llama_model_params',
      '_ZL16llama_model_loadP12gguf_contextPFvP11ggml_tensorPvES3_RKNSt3__212basic_stringIcNS6_11char_traitsIcEENS6_9allocatorIcEEEERNS6_6vectorISC_NSA_ISC_EEEEP8_IO_FILER18llama_model_params',
      '_ZN18llama_model_loaderC1EP12gguf_contextPFvP11ggml_tensorPvES4_RKNSt3__212basic_stringIcNS7_11char_traitsIcEENS7_9allocatorIcEEEERNS7_6vectorISD_NSB_ISD_EEEEP8_IO_FILE15llama_load_modebbbPK23llama_model_kv_overridePK32llama_model_tensor_buft_override',
      '_ZN18llama_model_loaderC2EP12gguf_contextPFvP11ggml_tensorPvES4_RKNSt3__212basic_stringIcNS7_11char_traitsIcEENS7_9allocatorIcEEEERNS7_6vectorISD_NSB_ISD_EEEEP8_IO_FILE15llama_load_modebbbPK23llama_model_kv_overridePK32llama_model_tensor_buft_override',
      '_ZN18llama_model_loader13load_all_dataEP12ggml_contextRNSt3__26vectorIP19ggml_backend_bufferNS2_9allocatorIS5_EEEEPNS3_INS2_10unique_ptrI11llama_mlockNS2_14default_deleteISB_EEEENS6_ISE_EEEEPFbfPvESI_',
      '_ZN16llama_model_base12load_tensorsER18llama_model_loader',
      'mtmd_init_from_file',
      '_ZN12mtmd_contextC2EPKcPK11llama_modelRK19mtmd_context_paramsb',
      '_Z15mtmd_model_loadPKcRK17mtmd_model_paramsP24ggml_backend_buffer_type',
      '_ZZ15mtmd_model_loadPKcRK17mtmd_model_paramsP24ggml_backend_buffer_typeENK3$_0clE13mtmd_modality',
      '_ZN17mtmd_model_loaderC2EPKcbPFbfPvES2_',
      '_ZN17mtmd_model_loader12load_tensorsER10mtmd_modelP24ggml_backend_buffer_typeb',
      'mtmd_tokenize',
      'mtmd_tokenize_from_parts',
      'mtmd_encode_chunk',
      'mtmd_encode',
      'mtmd_gen_audio_process',
      'mtmd_batch_encode',
      '_ZN14mtmd_tokenizer9add_mediaERNSt3__26vectorIPK11mtmd_bitmapNS0_9allocatorIS4_EEEE',
      'gguf_init_from_file',
    ]);
    // The unwind verifiers select names by substring, so each selector must
    // keep matching exactly the intended set.
    assert.deepEqual(names.filter((name) => name.includes('gguf_init_from_file')), ['gguf_init_from_file']);
    assert.equal(names.filter((name) => name.includes('mtmd')).length, 13);
    const llamaFilter = cmake.match(/"-DFILTER=\((llama_sampler_init_dry[^)]+)\)"/)[1];
    assert.deepEqual(names.filter((name) => new RegExp(llamaFilter).test(name)), llamaUnwind);
    assert.deepEqual(names.filter((name) => name.includes('gguf')), [
      '_ZL31llama_model_load_from_file_implP12gguf_contextPFvP11ggml_tensorPvES3_RKNSt3__212basic_stringIcNS6_11char_traitsIcEENS6_9allocatorIcEEEERNS6_6vectorISC_NSA_ISC_EEEEP8_IO_FILE18llama_model_params',
      '_ZL16llama_model_loadP12gguf_contextPFvP11ggml_tensorPvES3_RKNSt3__212basic_stringIcNS6_11char_traitsIcEENS6_9allocatorIcEEEERNS6_6vectorISC_NSA_ISC_EEEEP8_IO_FILER18llama_model_params',
      names.find((name) => name.startsWith('_ZN18llama_model_loaderC1')),
      names.find((name) => name.startsWith('_ZN18llama_model_loaderC2')),
      'gguf_init_from_file',
    ], 'a bare -DFILTER=gguf would select the model-load frames the gguf archive does not define');
    for (const name of speculativeWrappers) {
      assert.match(wrappers, new RegExp(`extern "C" __attribute__\\(\\(noinline\\)\\)[^\\n]*\\n${name}\\(`), `${name} must stay noinline`);
    }
    const exported = cmake.match(/-sEXPORTED_FUNCTIONS=\[([^\]]*)\]/)[1];
    const speculativeExports = readFileSync(path.join(rootDir, 'src/core/exports_speculative.inc'), 'utf8');
    for (const [, name] of speculativeExports.matchAll(/EMSCRIPTEN_KEEPALIVE [^(]*?\b(llamadart_webgpu_\w+)\(/g)) {
      assert.ok(exported.includes(`'_${name}'`), `${name} is not in EXPORTED_FUNCTIONS`);
    }
  }],

  ['required upstream tokenizer and ARWKV files compile with exception catching', () => {
    const sourceProperties = /set_property\(\s*SOURCE\s+((?:"[^"]+"\s+)+)DIRECTORY\s+"\$\{LLAMA_CPP_DIR\}\/src"\s+APPEND\s+PROPERTY\s+COMPILE_OPTIONS\s+"\$\{LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED\}"\s*\)/g;
    const sources = new Set();
    for (const [, paths] of cmake.matchAll(sourceProperties)) {
      for (const [, source] of paths.matchAll(/"\$\{LLAMA_CPP_DIR\}\/src\/([^"]+)"/g)) {
        sources.add(source);
      }
    }
    for (const source of ['llama-sampler.cpp', 'llama-vocab.cpp', 'unicode.cpp', 'models/arwkv7.cpp']) {
      assert.ok(sources.has(source), source + ' must compile with EXCEPTION_CATCHING_ALLOWED');
    }
  }],

  ['native model failures unwind through the loader and preserve draft diagnostics', () => {
    assert.match(cmake, /function\(llamadart_enable_model_load_unwind filename\)[\s\S]*?set_property\(SOURCE "\$\{source\}" DIRECTORY "\$\{LLAMA_CPP_DIR\}\/src"\s+APPEND PROPERTY COMPILE_OPTIONS "\$\{LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED\}"\)/);
    for (const marker of [
      String.raw`llamadart_enable_model_load_unwind(llama.cpp
    "llama_model_load\\(struct gguf_context"
    "llama_model_load_from_file_impl\\("
    "error loading model: %s")`,
      String.raw`llamadart_enable_model_load_unwind(llama-model-loader.cpp
    "llama_model_loader::llama_model_loader\\("
    "bool llama_model_loader::load_all_data\\(")`,
      String.raw`llamadart_enable_model_load_unwind(llama-model.cpp
    "bool llama_model_base::load_tensors\\(")`,
    ]) {
      assert.ok(cmake.includes(marker), `configuration does not check ${marker}`);
    }
    const loadDraft = wrappers.slice(
      wrappers.indexOf('llamadart_webgpu_draft_model_load_file('),
      wrappers.indexOf('llamadart_webgpu_draft_context_init('),
    );
    assert.match(loadDraft, /const init_failure_log log\(kModelLoadFailure\);\s+llama_model \* model = llama_model_load_from_file/);
    assert.match(loadDraft, /"the draft model does not fit in memory: " \+ reason/);
  }],

  ['projector load failures unwind through mtmd and the build checks every allowed mtmd name', () => {
    assert.match(cmake, /function\(llamadart_enable_projector_load_unwind filename\)[\s\S]*?PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON\)\s+set_property\(SOURCE "\$\{source\}" DIRECTORY "\$\{MTMD_DIR\}"\s+APPEND PROPERTY COMPILE_OPTIONS "\$\{LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED\}"\)/);
    for (const marker of [
      String.raw`llamadart_enable_projector_load_unwind(mtmd.cpp
    "mtmd_context \\* mtmd_init_from_file\\(const char \\* mmproj_fname,"
    "try {[ \t\r\n]*return new mtmd_context\\(mmproj_fname, text_model, ctx_params\\)"`,
      String.raw`"models = mtmd_model_load\\(mmproj_fname, model_params, buft\\)"`,
      String.raw`llamadart_enable_projector_load_unwind(mtmd-model.cpp`,
      String.raw`"auto load = \\[&\\]\\(mtmd_modality modality\\) {"`,
      String.raw`"void load_tensors\\(mtmd_model & model, ggml_backend_buffer_type_t buft, bool no_alloc\\) {")`,
    ]) {
      assert.ok(cmake.includes(marker), `configuration does not check ${marker}`);
    }
    assert.match(cmake, /add_custom_target\(llamadart_projector_unwind_symbols ALL[\s\S]*?"-DARCHIVE=\$<TARGET_FILE:mtmd>"[\s\S]*?-DFILTER=mtmd[\s\S]*?cmake\/verify_unwind_symbols\.cmake"[\s\S]*?DEPENDS mtmd\s+VERBATIM\)/);
    const verify = readFileSync(path.join(rootDir, 'cmake/verify_unwind_symbols.cmake'), 'utf8');
    assert.match(verify, /execute_process\(COMMAND "\$\{NM\}" --defined-only "\$\{ARCHIVE\}"/);
    assert.match(verify, /message\(FATAL_ERROR "EXCEPTION_CATCHING_ALLOWED names \$\{name\}, which \$\{ARCHIVE\} does not define"\)/);
  }],

  ['mtmd tokenize and encode entries catch, and the gguf file owner closes its file on a reader exception', () => {
    const projector = cmake.slice(
      cmake.indexOf('llamadart_enable_projector_load_unwind(mtmd.cpp'),
      cmake.indexOf('llamadart_enable_projector_load_unwind(mtmd-model.cpp'),
    );
    for (const marker of [
      String.raw`"int32_t add_media\\(std::vector<const mtmd_bitmap \\*> & bitmaps\\) {"`,
      String.raw`"try {[ \t\r\n]*mtmd_tokenizer tokenizer\\(ctx, text, bitmaps, n_bitmaps\\)"`,
      String.raw`"try {[ \t\r\n]*mtmd_tokenizer tokenizer\\(ctx, parts, n_parts, add_special\\)"`,
      String.raw`"try {[ \t\r\n]*return mtmd_encode_chunk_impl\\(ctx, chunk, ctx->output\\)"`,
      String.raw`"try {[ \t\r\n]*ctx->output\\.release_buffer\\(\\)[;][ \t\r\n]*return mtmd_encode_impl\\(ctx, image_tokens, ctx->output\\)"`,
      String.raw`"try {[ \t\r\n]*return mtmd_gen_audio_process_impl\\(ctx, state, inp, out\\)"`,
      String.raw`"try {[ \t\r\n]*const int32_t ret = mtmd_batch_encode_impl\\(batch\\)")`,
    ]) {
      assert.ok(projector.includes(marker), `configuration does not check ${marker}`);
    }

    const gguf = cmake.slice(
      cmake.indexOf('function(llamadart_enable_gguf_file_unwind)'),
      cmake.indexOf('add_custom_target(llamadart_projector_unwind_symbols'),
    );
    for (const marker of [
      String.raw`"struct gguf_context \\* gguf_init_from_file\\(const char \\* fname, struct gguf_init_params params\\) {"`,
      String.raw`"gguf_init_from_file_ptr\\(file, params\\)"`,
      'set(patched "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp-patched/ggml/src/gguf.cpp")',
      'if ("${patched}" IN_LIST base_sources)',
      'set_source_files_properties("${source}" DIRECTORY "${LLAMA_CPP_DIR}/ggml/src"\n        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)',
      'set_property(SOURCE "${source}" DIRECTORY "${LLAMA_CPP_DIR}/ggml/src"\n        APPEND PROPERTY COMPILE_OPTIONS "${LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED}")',
    ]) {
      assert.ok(gguf.includes(marker), `the gguf block does not contain ${marker}`);
    }
    assert.ok(cmake.indexOf('llamadart_enable_gguf_file_unwind()\n') > cmake.indexOf('llamadart_apply_llama_cpp_patches'));

    // A bare -DFILTER=gguf also selects the model-load frames, which the
    // ggml-base archive does not define.
    assert.match(cmake, /add_custom_target\(llamadart_gguf_unwind_symbols ALL[\s\S]*?"-DARCHIVE=\$<TARGET_FILE:ggml-base>"[\s\S]*?-DFILTER=gguf_init_from_file\n[\s\S]*?cmake\/verify_unwind_symbols\.cmake"[\s\S]*?DEPENDS ggml-base\s+VERBATIM\)/);

    const series = JSON.parse(readFileSync(path.join(rootDir, 'patches/llama.cpp/series.json'), 'utf8')).patches;
    const entry = series.find(({ file }) => file === '0003-gguf-close-file-on-reader-exception.patch');
    assert.equal(entry.target, 'ggml-base');
    assert.equal(entry.wasm_marker, 'after a GGUF reader exception');
    assert.equal(entry.tracking, 'https://github.com/leehack/llama-web-bridge/issues/369');
  }],

  ['a draft context that cannot be allocated is freed by llama.cpp and names smaller batches or memory64', () => {
    assert.match(
      cmake,
      /get_target_property\(LLAMADART_CONTEXT_LLAMA_SOURCES llama SOURCES\)\s+set\(LLAMADART_CONTEXT_CARRIED_PATCH "\$\{CMAKE_CURRENT_BINARY_DIR\}\/llama\.cpp-patched\/src\/llama-context\.cpp"\)\s+if \(DEFINED LLAMADART_CONTEXT_PATCHED\)\s+set\(LLAMADART_CONTEXT_INIT_SOURCE "\$\{LLAMADART_CONTEXT_PATCHED\}"\)\s+elseif \("\$\{LLAMADART_CONTEXT_CARRIED_PATCH\}" IN_LIST LLAMADART_CONTEXT_LLAMA_SOURCES\)\s+set\(LLAMADART_CONTEXT_INIT_SOURCE "\$\{LLAMADART_CONTEXT_CARRIED_PATCH\}"\)\s+endif\(\)\s+set_property\(SOURCE "\$\{LLAMADART_CONTEXT_INIT_SOURCE\}" DIRECTORY "\$\{LLAMA_CPP_DIR\}\/src"\s+APPEND PROPERTY COMPILE_OPTIONS "\$\{LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED\}"\)/,
      'llama-context.cpp, or its patched copy, is compiled with the context names allowed to catch',
    );
    assert.ok(cmake.indexOf('include(cmake/embedding_mode_reserve.cmake)') < cmake.indexOf('if (DEFINED LLAMADART_CONTEXT_PATCHED)'));
    assert.ok(cmake.indexOf('llamadart_apply_llama_cpp_patches') < cmake.indexOf('LLAMADART_CONTEXT_CARRIED_PATCH'));
    for (const marker of [
      String.raw`"llama_context::llama_context\\([ \t\r\n]*const llama_model & model,[ \t\r\n]*llama_context_params params\\)"`,
      String.raw`"void llama_context::sched_reserve\\(\\) {"`,
      '"failed to initialize the context: %s"',
    ]) {
      assert.ok(cmake.includes(marker), `configuration does not check ${marker}`);
    }
    assert.match(wrappers, /constexpr const char \* kContextInitFailure = "failed to initialize the context: ";/);
    const draftContext = wrappers.slice(wrappers.indexOf('llamadart_webgpu_draft_context_init('));
    assert.ok(
      draftContext.indexOf('const init_failure_log log(kContextInitFailure);') < draftContext.indexOf('llama_init_from_model(model, params)'),
      'the failure reason is captured around context creation',
    );

    const pressure = smoke.GROUPS.tiny.draftContextPressure;
    assert.ok(pressure.attempts > 1, 'repeated failures expose a leak');
    const hint = pressure.wasm32UnsharedError.split('failed to allocate compute pp buffers. ')[1];
    const create = functionBody('llama_context * create_draft_context(').replace(/"\s+"/g, '');
    assert.ok(hint && create.includes(`". ${hint}`), 'the smoke expects the core\'s wasm32 hint');
    assert.ok(create.includes(`: ". ${pressure.gpuError}";`), 'the smoke accepts the core\'s generic hint on WebGPU');
    assert.ok(functionBody('int32_t load_model_internal(').includes(`set_error("${pressure.oversizedError}");`),
      'the smoke expects the target context error');
  }],

  ['the unshared draft control sets the upstream opt-out before Emscripten reads the environment', () => {
    const loader = 'function factory() { var ENV = {}; return getenv(ENV); }';
    assert.equal(smoke.withUnsharedDraftBuffers(loader),
      'function factory() { var ENV = { LLAMA_SHARE_COMPUTE_BUFFERS: "0" }; return getenv(ENV); }');
    assert.throws(() => smoke.withUnsharedDraftBuffers(''), /exactly one Emscripten ENV declaration/);
    assert.throws(() => smoke.withUnsharedDraftBuffers(loader + loader), /exactly one Emscripten ENV declaration/);
  }],

  ['the core validates a speculative request before it changes generation state', () => {
    const body = functionBody('int32_t begin_generation_impl(');
    const consume = body.indexOf('const speculative_request speculative = std::move(g_next_speculative);');
    const activeCheck = body.indexOf('if (g_generation_active) {');
    const validate = body.indexOf('!validate_speculative_request(');
    const firstSideEffect = body.indexOf('end_generation_state();');
    assert.ok(consume >= 0 && consume < activeCheck, 'a rejected begin still consumes the request');
    assert.ok(validate > 0 && validate < firstSideEffect);
    const validation = functionBody('bool validate_speculative_request(');
    assert.match(validation, /request\.draft_n_max > n_ctx \|\| request\.ngram_n_max > n_ctx/,
      'upstream allocates draft buffers of these sizes and aborts on bad_alloc');
    assert.match(validation, /!is_ngram_size\(request\.ngram_match\)/, 'upstream narrows ngram_match to uint16_t');
  }],
];

for (const [name, run] of CASES) {
  try {
    await run();
  } catch (error) {
    console.error(`FAIL: ${name}`);
    throw error;
  }
  console.log(`ok - ${name}`);
}
