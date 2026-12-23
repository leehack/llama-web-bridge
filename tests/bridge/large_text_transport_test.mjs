import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

import {
  EmbeddingError,
  LlamaWebGpuBridge,
  RerankingError,
  enableBridgeWorkerHost,
} from '../../js/src/llama_webgpu_bridge.js';
import { guardCore, isCoreRetired } from '../../js/src/internal/core_guard.ts';
import { createImageWorkerHost } from '../../js/src/image_worker_host.ts';
import {
  createDirectBridge,
  createRealWorkerBridge,
  settleQuietly,
  withStubWorkerEnvironment,
  workerDriver,
} from './bridge_operation_queue_fixtures.mjs';

const corePostSource = readFileSync(new URL('../../src/llama_webgpu_core_post.js', import.meta.url), 'utf8');
const utf8 = new TextEncoder();

function createCorePostSandbox({
  withHeapHelpers = true,
  wasm64 = false,
  nextPtrs = null,
  startPtr = 4096,
  ccallImpl = null,
} = {}) {
  const heap = new Uint8Array(4 * 1024 * 1024);
  const allocations = [];
  const freed = [];
  const calls = [];
  let cursor = startPtr;
  let allocIndex = 0;

  class CppException extends Error {
    constructor(ptr) {
      super('CppException');
      this.excPtr = ptr;
    }
  }

  const sandbox = {
    Module: {},
    ABORT: false,
    CppException,
    WebAssembly,
    Uint8Array,
    RangeError,
    Error,
    Promise,
    Object,
    Array,
    Number,
    BigInt,
    llamadartJsModelFsFiles: () => new Map(),
    llamadartJsModelFsHandles: () => new Map(),
    abort() {
      sandbox.ABORT = true;
      throw new WebAssembly.RuntimeError('Aborted()');
    },
    ccall(ident, returnType, argTypes, args, opts) {
      const recordedTypes = Array.isArray(argTypes) ? [...argTypes] : argTypes;
      const recordedArgs = Array.isArray(args) ? [...args] : args;
      calls.push({ ident, returnType, argTypes: recordedTypes, args: recordedArgs, opts });
      if (wasm64 && Array.isArray(argTypes)) {
        for (let i = 0; i < argTypes.length; i += 1) {
          if (argTypes[i] === 'pointer') {
            recordedArgs[i] = BigInt(recordedArgs[i]);
          }
        }
      }
      if (ccallImpl) {
        return ccallImpl({ ident, returnType, argTypes: recordedTypes, args: recordedArgs, opts, heap, sandbox });
      }
      return opts?.async ? Promise.resolve(0) : 0;
    },
  };

  if (withHeapHelpers) {
    sandbox._malloc = (size) => {
      if (nextPtrs) {
        const ptr = nextPtrs[allocIndex++];
        allocations.push({ size, ptr });
        return ptr;
      }
      const ptr = cursor;
      cursor += Math.max(8, (size + 7) & ~7);
      allocations.push({ size, ptr });
      return ptr;
    };
    sandbox._free = (ptr) => {
      freed.push(ptr);
    };
    sandbox.lengthBytesUTF8 = (str) => utf8.encode(str).length;
    sandbox.stringToUTF8 = (str, outPtr, maxBytesToWrite) => {
      const bytes = utf8.encode(str);
      const offset = outPtr >>> 0;
      if (maxBytesToWrite <= 0) return 0;
      const limit = Math.min(bytes.length, maxBytesToWrite - 1);
      if (offset + limit < heap.length) {
        heap.set(bytes.subarray(0, limit), offset);
        heap[offset + limit] = 0;
      }
      return limit;
    };
    sandbox.writeArrayToMemory = (array, buffer) => {
      const offset = buffer >>> 0;
      if (offset + array.length <= heap.length) {
        heap.set(array, offset);
      }
    };
  }

  vm.runInNewContext(corePostSource, sandbox);
  return { sandbox, heap, allocations, freed, calls, CppException };
}

test('core_post sets llamadartHeapCcall only when heap helpers exist', () => {
  const withHelpers = createCorePostSandbox({ withHeapHelpers: true });
  assert.equal(withHelpers.sandbox.Module.llamadartHeapCcall, true);

  const withoutHelpers = createCorePostSandbox({ withHeapHelpers: false });
  assert.equal('llamadartHeapCcall' in withoutHelpers.sandbox.Module, false);
});

test('core_post keeps small calls on the stack without calling _malloc', () => {
  const { sandbox, allocations, freed, calls } = createCorePostSandbox();
  const rc = sandbox.Module.ccall(
    'llamadart_webgpu_tokenize_to_json',
    'number',
    ['string', 'number'],
    ['hello', 1],
  );
  assert.equal(rc, 0);
  assert.deepEqual(allocations, []);
  assert.deepEqual(freed, []);
  assert.deepEqual(calls[0].argTypes, ['string', 'number']);
  assert.deepEqual(calls[0].args, ['hello', 1]);
});

test('core_post marshals single large string/array and combined >=64 KiB args through heap and frees', () => {
  const largeText = 'a'.repeat(70 * 1024);
  {
    const { sandbox, heap, allocations, freed, calls } = createCorePostSandbox();
    const rc = sandbox.Module.ccall('fn_str', 'number', ['string', 'string'], [largeText, null]);
    assert.equal(rc, 0);
    assert.equal(allocations.length, 1);
    assert.equal(allocations[0].size, largeText.length + 1);
    assert.deepEqual(calls[0].argTypes, ['pointer', 'pointer']);
    assert.equal(calls[0].args[0], allocations[0].ptr);
    assert.equal(calls[0].args[1], 0);
    assert.equal(heap[allocations[0].ptr + largeText.length], 0);
    assert.deepEqual(freed, [allocations[0].ptr]);
  }
  {
    const bytes = new Uint8Array(70 * 1024).fill(65);
    const { sandbox, allocations, freed, calls } = createCorePostSandbox();
    sandbox.Module.ccall('fn_arr', 'number', ['array', 'number'], [bytes, bytes.length]);
    assert.equal(allocations.length, 1);
    assert.equal(allocations[0].size, bytes.length);
    assert.deepEqual(calls[0].argTypes, ['pointer', 'number']);
    assert.deepEqual(freed, [allocations[0].ptr]);
  }
  {
    const partA = 'x'.repeat(40 * 1024);
    const partB = new Uint8Array(30 * 1024).fill(66);
    const empty = new Uint8Array(0);
    const { sandbox, allocations, freed, calls } = createCorePostSandbox();
    sandbox.Module.ccall('fn_multi', 'number', ['string', 'array', 'array'], [partA, partB, empty]);
    assert.deepEqual(allocations.map((a) => a.size), [partA.length + 1, partB.length, 1]);
    assert.deepEqual(calls[0].argTypes, ['pointer', 'pointer', 'pointer']);
    assert.ok(calls[0].args[2] > 0);
    assert.deepEqual(freed, [allocations[2].ptr, allocations[1].ptr, allocations[0].ptr]);
  }
});

test('core_post frees heap buffers on sync error and skips _free on CppException or RuntimeError', () => {
  const large = 'b'.repeat(70 * 1024);
  {
    const { sandbox, allocations, freed } = createCorePostSandbox({
      ccallImpl: () => { throw new Error('boom'); },
    });
    assert.throws(() => sandbox.Module.ccall('fn', 'number', ['string'], [large]), /boom/);
    assert.deepEqual(freed, [allocations[0].ptr]);
  }
  {
    const ctx = createCorePostSandbox({
      ccallImpl: ({ sandbox }) => { throw new sandbox.CppException(123); },
    });
    assert.throws(
      () => ctx.sandbox.Module.ccall('fn', 'number', ['string'], [large]),
      (error) => error instanceof WebAssembly.RuntimeError,
    );
    assert.equal(ctx.sandbox.ABORT, true);
    assert.deepEqual(ctx.freed, []);
  }
  {
    const { sandbox, freed } = createCorePostSandbox({
      ccallImpl: () => { throw new WebAssembly.RuntimeError('trap'); },
    });
    assert.throws(
      () => sandbox.Module.ccall('fn', 'number', ['string'], [large]),
      (error) => error instanceof WebAssembly.RuntimeError,
    );
    assert.deepEqual(freed, []);
  }
});

test('core_post keeps async heap buffers allocated until promise settles', async () => {
  const large = 'c'.repeat(70 * 1024);
  for (const outcome of ['resolve', 'reject-error', 'reject-trap', 'reject-cpp']) {
    let settle;
    const ctx = createCorePostSandbox({
      ccallImpl: () => new Promise((resolve, reject) => {
        settle = () => {
          if (outcome === 'resolve') resolve(42);
          else if (outcome === 'reject-error') reject(new Error('async boom'));
          else if (outcome === 'reject-trap') reject(new WebAssembly.RuntimeError('async trap'));
          else reject(new ctx.CppException(7));
        };
      }),
    });
    const pending = ctx.sandbox.Module.ccall('fn_async', 'number', ['string'], [large], { async: true });
    assert.equal(ctx.allocations.length, 1);
    assert.deepEqual(ctx.freed, [], `${outcome}: must stay allocated while pending`);
    settle();
    if (outcome === 'resolve') {
      assert.equal(await pending, 42);
      assert.deepEqual(ctx.freed, [ctx.allocations[0].ptr]);
    } else if (outcome === 'reject-error') {
      await assert.rejects(pending, /async boom/);
      assert.deepEqual(ctx.freed, [ctx.allocations[0].ptr]);
    } else {
      await assert.rejects(pending, (e) => e instanceof WebAssembly.RuntimeError);
      assert.deepEqual(ctx.freed, []);
    }
  }
});

test('core_post frees partial allocations on _malloc failure, guards >0x7fffffff, handles signed i32 pointers, and supports wasm64', () => {
  const half = 'd'.repeat(40 * 1024);
  {
    const { sandbox, freed, calls } = createCorePostSandbox({ nextPtrs: [4096, 0] });
    assert.throws(
      () => sandbox.Module.ccall('fn_oom', 'number', ['string', 'string'], [half, half]),
      (error) => error instanceof RangeError && error.code === 'CORE_INPUT_TOO_LARGE' && !error.message.includes('fn_oom'),
    );
    assert.equal(calls.length, 0);
    assert.equal(sandbox.ABORT, false);
    assert.deepEqual(freed, [4096]);
  }
  {
    const fakeHuge = { length: 0x80000000 };
    const { sandbox, allocations, calls } = createCorePostSandbox();
    assert.throws(
      () => sandbox.Module.ccall('fn_huge', 'number', ['array'], [fakeHuge]),
      (error) => error instanceof RangeError && error.code === 'CORE_INPUT_TOO_LARGE' && !error.message.includes('fn_huge'),
    );
    assert.equal(allocations.length, 0);
    assert.equal(calls.length, 0);
  }
  {
    const highPtr = -2147479552; // 0x80001000 as signed i32
    const { sandbox, freed, calls } = createCorePostSandbox({ nextPtrs: [highPtr] });
    const rc = sandbox.Module.ccall('fn', 'number', ['string'], ['e'.repeat(70 * 1024)]);
    assert.equal(rc, 0);
    assert.equal(calls[0].args[0], highPtr);
    assert.deepEqual(freed, [highPtr]);
  }
  {
    const { sandbox, allocations, freed, calls } = createCorePostSandbox({ wasm64: true });
    sandbox.Module.ccall('fn64', 'number', ['string'], ['f'.repeat(70 * 1024)]);
    assert.deepEqual(calls[0].argTypes, ['pointer']);
    assert.equal(typeof calls[0].args[0], 'bigint');
    assert.equal(calls[0].args[0], BigInt(allocations[0].ptr));
    assert.deepEqual(freed, [allocations[0].ptr]);
  }
});

function addRerankingStubs(core, { rerankBeginRc = 0, rerankAddRc = 2, overflow = null } = {}) {
  core._llamadart_webgpu_reranking_capabilities_json = () => {};
  core._llamadart_webgpu_create_reranking_context = () => {};
  core._llamadart_webgpu_rerank_begin = () => {};
  core._llamadart_webgpu_rerank_add_document = () => {};
  core._llamadart_webgpu_rerank_step = () => {};
  core._llamadart_webgpu_rerank_error_json = () => {};
  core._llamadart_webgpu_rerank_result_json = () => {};
  core._llamadart_webgpu_rerank_end = () => {};
  core._llamadart_webgpu_embedding_capabilities_json = () => {};
  core._llamadart_webgpu_embed_parts_to_json = () => {};
  core._llamadart_webgpu_tts_api_version = () => {};
  core._llamadart_webgpu_tts_info_json = () => {};
  core._llamadart_webgpu_tts_start = () => {};
  core._llamadart_webgpu_tts_step = () => {};
  core._llamadart_webgpu_tts_progress_json = () => {};
  core._llamadart_webgpu_tts_write_pcm = () => {};
  core._llamadart_webgpu_tts_reset = () => {};
  const original = core.ccall.bind(core);
  let docCount = 0;
  let stepped = false;
  core.ccall = (name, ret, types, args = [], opts) => {
    switch (name) {
      case 'llamadart_webgpu_rerank_begin':
        core.trace.push(['rerank_begin', args[1]]);
        return rerankBeginRc;
      case 'llamadart_webgpu_rerank_add_document':
        core.trace.push(['rerank_add_document', args[1]]);
        if (overflow) return -35;
        docCount += 1;
        return rerankAddRc;
      case 'llamadart_webgpu_rerank_step':
        stepped = true;
        return 0;
      case 'llamadart_webgpu_rerank_error_json':
        return JSON.stringify(overflow);
      case 'llamadart_webgpu_rerank_result_json':
        return JSON.stringify({
          scores: Array.from({ length: docCount }, () => [0.5]),
          classifierLabels: [null],
        });
      case 'llamadart_webgpu_rerank_end':
        core.trace.push(['rerank_end', stepped]);
        docCount = 0;
        stepped = false;
        return undefined;
      case 'llamadart_webgpu_embedding_capabilities_json':
        return JSON.stringify({ apiVersion: 1, text: true, image: false, audio: false });
      case 'llamadart_webgpu_embed_parts_to_json':
        core.trace.push(['embed_parts', args[2]]);
        core.lastEmbeddingJson = JSON.stringify([0.1, 0.2]);
        return 2;
      case 'llamadart_webgpu_tts_api_version':
        return 1;
      case 'llamadart_webgpu_tts_info_json':
        return JSON.stringify({ apiVersion: 1, supported: true, sampleRate: 24000, channels: 1 });
      case 'llamadart_webgpu_tts_start':
        core.trace.push(['tts_start', args[0].length]);
        return 0;
      case 'llamadart_webgpu_tts_step':
        return 0;
      case 'llamadart_webgpu_tts_progress_json':
        return JSON.stringify({ state: 3, promptTokensRemaining: 0, framesGenerated: 1, truncated: false });
      case 'llamadart_webgpu_tts_write_pcm':
        core.FS.writeFile(args[0], new Uint8Array(new Float32Array([0.25]).buffer));
        return 0;
      case 'llamadart_webgpu_tts_reset':
        return 0;
      default:
        return original(name, ret, types, args, opts);
    }
  };
}

test('heap-ccall core accepts >1 MiB inputs across text paths and rerank in direct mode', async () => {
  const big = 'x'.repeat(1_100_000);
  const { bridge, core } = createDirectBridge({ [big]: ['ok'] });
  core.llamadartHeapCcall = true;
  addRerankingStubs(core);
  bridge._runtime._core = guardCore(core, () => assert.fail('must not retire heap core'));
  bridge._runtime.getCompletionCapabilities = () => ({
    presencePenalty: true, minP: true, thinkingBudget: true, thinkingBudgetPauseGrammar: true,
    thinkingBudgetMultiEnd: true, penaltyPromptTokens: true, penaltyPromptTokensWithGrammar: true,
    lazyGrammar: true, ignoreEos: true, typicalP: true, topNSigma: true, xtc: true, dynatemp: true,
    mirostat: true, dry: true, logitBias: true, topLogprobs: true, speculativeDecoding: {},
  });

  assert.equal((await bridge.tokenize(big, false)).length, big.length);
  assert.equal(await bridge.createCompletion(big, {
    grammar: `root ::= "${big}"`,
    thinkingBudget: { maxTokens: 1, startTag: big, endTag: big, forcedMessage: big },
  }), 'ok');
  assert.equal((await bridge.embed(big)).length, big.length);
  assert.deepEqual(await bridge.embedBatch([big, [{ type: 'text', text: big }]]), [
    Array.from({ length: big.length }, () => 120),
    [0.1, 0.2],
  ]);
  assert.equal((await bridge.scoreNextToken(big, { topK: 1, candidates: new Array(100_000).fill(1) })).promptTokens, big.length);
  assert.equal((await bridge.detokenize(new Array(20_000).fill(97))).length, 20_000);
  assert.equal(await bridge.stateSaveFile('/states/s.bin', new Array(20_000).fill(1)), true);
  assert.equal((await bridge.synthesizeSpeech({ text: big })).pcm.length, 1);
  assert.deepEqual((await bridge.rerank(big, [big])).scores, [[0.5]]);
  assert.equal(isCoreRetired(bridge._runtime._core), false);
});

test('heap-ccall rerank forwards >1 MiB overflow from core with typed token counts', async () => {
  const big = 'y'.repeat(1_100_000);
  const { bridge, core } = createDirectBridge();
  core.llamadartHeapCcall = true;
  addRerankingStubs(core, { overflow: { index: 0, tokenCount: 275000, maxInputTokens: 512 } });
  bridge._runtime._core = guardCore(core, () => assert.fail('must not retire heap core'));
  await assert.rejects(
    bridge.rerank(big, ['doc']),
    (e) => e instanceof RerankingError && e.code === 'RERANKING_INPUT_TOO_LARGE' && e.tokenCount === 275000 && e.maxInputTokens === 512,
  );
  assert.equal(core.trace.filter(([k]) => k.startsWith('rerank_')).at(-1)[0], 'rerank_end');
});

test('stack-only core accepts 900,000 bytes, rejects >900,000 bytes without export names, and keeps rerank at 512 KiB', async () => {
  const over = 'z'.repeat(900_001);
  const { bridge, core } = createDirectBridge();
  addRerankingStubs(core);
  let retired = false;
  const guarded = guardCore(core, () => { retired = true; });
  bridge._runtime._core = guarded;

  const isTooLarge = (e) => (
    e instanceof RangeError
    && e.code === 'CORE_INPUT_TOO_LARGE'
    && !/llamadart_webgpu_/.test(e.message)
  );
  // Just at the 900,000-byte combined limit (byte-array path has no NUL byte).
  assert.equal((await bridge.tokenize('a'.repeat(900_000), false)).length, 900_000);
  assert.equal(await bridge.stateSaveFile('/states/s.bin', new Array(150_000).fill(1)), true);
  // Just above the 900,000-byte combined limit.
  await assert.rejects(bridge.tokenize(over, false), isTooLarge);
  // Legacy C-string path includes the NUL terminator (+1 byte).
  const savedBytesExport = core._llamadart_webgpu_tokenize_bytes_to_json;
  delete core._llamadart_webgpu_tokenize_bytes_to_json;
  try {
    assert.equal((await bridge.tokenize('a'.repeat(899_999), false)).length, 899_999);
    await assert.rejects(bridge.tokenize('a'.repeat(900_000), false), isTooLarge);
  } finally {
    core._llamadart_webgpu_tokenize_bytes_to_json = savedBytesExport;
  }
  await assert.rejects(bridge.createCompletion(over), isTooLarge);
  await assert.rejects(
    bridge.embed(over),
    (e) => e instanceof EmbeddingError && e.code === 'EMBEDDING_INPUT_TOO_LARGE' && !e.message.includes('llamadart_webgpu_embed_to_json'),
  );
  await assert.rejects(
    bridge.embed([{ type: 'text', text: over }]),
    (e) => e instanceof EmbeddingError && e.code === 'EMBEDDING_INPUT_TOO_LARGE' && !/llamadart_webgpu_/.test(e.message),
  );
  await assert.rejects(bridge.scoreNextToken(over, { topK: 1 }), isTooLarge);
  await assert.rejects(bridge.detokenize(new Array(200_000).fill(10000)), isTooLarge);
  await assert.rejects(bridge.stateSaveFile('/states/s.bin', new Array(200_000).fill(10000)), isTooLarge);
  await assert.rejects(bridge.synthesizeSpeech({ text: over }), isTooLarge);
  // Older cores keep the 512 KiB per-input rerank limit.
  assert.deepEqual((await bridge.rerank('a'.repeat(512 * 1024), ['ok'])).scores, [[0.5]]);
  await assert.rejects(
    bridge.rerank('a'.repeat(512 * 1024 + 1), ['ok']),
    (e) => e instanceof RerankingError && e.code === 'RERANKING_INPUT_TOO_LARGE',
  );
  assert.equal(retired, false);
  assert.equal(isCoreRetired(guarded), false);
  assert.deepEqual(await bridge.tokenize('hi', false), [104, 105]);
});

test('real worker host and proxy handle oversized text on heap cores and reject >900,000 bytes on stack-only cores', async (t) => {
  const prevSelf = globalThis.self;
  const prevWorker = globalThis.Worker;
  const prevFactory = globalThis.__bridge489WorkerCoreFactory;
  t.after(() => {
    if (prevSelf !== undefined) Object.defineProperty(globalThis, 'self', { configurable: true, value: prevSelf });
    else delete globalThis.self;
    if (prevWorker !== undefined) Object.defineProperty(globalThis, 'Worker', { configurable: true, value: prevWorker });
    else delete globalThis.Worker;
    if (prevFactory !== undefined) globalThis.__bridge489WorkerCoreFactory = prevFactory;
    else delete globalThis.__bridge489WorkerCoreFactory;
  });

  const runRealWorkerCase = async (withHeapHelpers) => {
    const fakeFs = {
      readdir: () => ['states'],
      analyzePath: () => ({ exists: true }),
      mkdir: () => {},
      writeFile: () => {},
      readFile: () => new Uint8Array([1, 2, 3]),
      unlink: () => {},
      stat: () => ({ size: 3 }),
      open: () => 1,
      write: () => {},
      close: () => {},
    };
    let lastTokensJson = '[]';
    const ctx = createCorePostSandbox({
      withHeapHelpers,
      ccallImpl: ({ ident, argTypes, args, heap }) => {
        if (ident === 'llamadart_webgpu_probe') return 1;
        if (ident === 'llamadart_webgpu_supports_pthreads') return 0;
        if (ident === 'llamadart_webgpu_pthread_pool_size') return 0;
        if (ident === 'llamadart_webgpu_backends_json') return '[]';
        if (ident === 'llamadart_webgpu_load_model') return 0;
        if (ident === 'llamadart_webgpu_free_model') return 0;
        if (ident === 'llamadart_webgpu_get_context_size') return 128;
        if (ident === 'llamadart_webgpu_model_meta_json') return '{}';
        if (ident === 'llamadart_webgpu_last_error') return '';
        if (ident === 'llamadart_webgpu_tokenize_bytes_to_json') {
          const len = Number(args[1]);
          lastTokensJson = JSON.stringify(new Array(len === 2 ? 2 : 1).fill(7));
          if (argTypes[0] === 'pointer') {
            assert.equal(heap[Number(args[0])], 'a'.charCodeAt(0));
          }
          return len;
        }
        if (ident === 'llamadart_webgpu_last_tokens_json') return lastTokensJson;
        if (ident === 'llamadart_webgpu_rerank_begin') return 0;
        if (ident === 'llamadart_webgpu_rerank_add_document') return 2;
        if (ident === 'llamadart_webgpu_rerank_step') return 0;
        if (ident === 'llamadart_webgpu_rerank_result_json') return JSON.stringify({ scores: [[0.5]], classifierLabels: [null] });
        if (ident === 'llamadart_webgpu_rerank_end') return undefined;
        return 0;
      },
    });
    const core = ctx.sandbox.Module;
    core._llamadart_webgpu_tokenize_bytes_to_json = () => {};
    core._llamadart_webgpu_reranking_capabilities_json = () => {};
    core._llamadart_webgpu_create_reranking_context = () => {};
    core._llamadart_webgpu_rerank_begin = () => {};
    core._llamadart_webgpu_rerank_add_document = () => {};
    core._llamadart_webgpu_rerank_step = () => {};
    core._llamadart_webgpu_rerank_error_json = () => {};
    core._llamadart_webgpu_rerank_result_json = () => {};
    core._llamadart_webgpu_rerank_end = () => {};
    core.wasmMemory = { buffer: new ArrayBuffer(1024) };
    core.FS = fakeFs;
    globalThis.__bridge489WorkerCoreFactory = async () => core;

    let workerInstance = null;
    const workerSelf = {
      location: { href: 'https://example.test/llama_webgpu_bridge_worker.js?__llamadartBridgeWorker=1' },
      postMessage: (data) => {
        queueMicrotask(() => workerInstance?.onmessage?.({ data }));
      },
    };
    class InMemoryWorker {
      constructor() {
        workerInstance = this;
        this.onmessage = null;
        this.onerror = null;
      }
      postMessage(data) {
        queueMicrotask(() => workerSelf.onmessage?.({ data }));
      }
      terminate() {}
    }
    Object.defineProperty(globalThis, 'self', { configurable: true, value: workerSelf });
    Object.defineProperty(globalThis, 'Worker', { configurable: true, value: InMemoryWorker });
    enableBridgeWorkerHost();

    const coreUrl = `data:text/javascript,${encodeURIComponent('export default (o) => globalThis.__bridge489WorkerCoreFactory(o);')}`;
    const bridge = new LlamaWebGpuBridge({
      workerUrl: 'https://example.test/llama_webgpu_bridge_worker.js',
      coreModuleUrl: coreUrl,
      wasmUrl: 'https://example.test/llama_webgpu_core.wasm',
      preferMemory64: false,
      allowSingleThreadCore: true,
    });
    const proxy = bridge._workerProxy;
    bridge._disableWorkerFallback = () => assert.fail('must not fall back to main thread');
    const prevFetch = globalThis.fetch;
    globalThis.fetch = async () => new Response(new Uint8Array([1, 2, 3, 4]), { headers: { 'content-length': '4' } });
    t.after(() => { globalThis.fetch = prevFetch; });
    try {
      await bridge.loadModelFromUrl('https://example.test/m.gguf', { nCtx: 64, nGpuLayers: 0, useCache: false });
      if (withHeapHelpers) {
        const big = 'a'.repeat(1_100_000);
        assert.deepEqual(await bridge.tokenize(big, false), [7]);
        assert.deepEqual((await bridge.rerank(big, [big])).scores, [[0.5]]);
        assert.equal(ctx.allocations.length > 0, true);
        assert.equal(ctx.freed.length, ctx.allocations.length);
      } else {
        assert.deepEqual(await bridge.tokenize('a'.repeat(900_000), false), [7]);
        await assert.rejects(
          bridge.tokenize('a'.repeat(900_001), false),
          (e) => e instanceof RangeError && e.code === 'CORE_INPUT_TOO_LARGE' && !/llamadart_webgpu_/.test(e.message),
        );
      }
      assert.equal(bridge._workerProxy, proxy);
      assert.deepEqual(await bridge.tokenize('hi', false), [7, 7]);
    } finally {
      await bridge.dispose();
    }
  };

  await runRealWorkerCase(true);
  await runRealWorkerCase(false);
});

test('runtime RGB and audio heap paths handle negative wasm32 pointers, >4 GiB wasm64 pointers, pointer argTypes, and OOM', () => {
  const { bridge, core } = createDirectBridge();
  const heap = new Uint8Array(4096);
  const writes = [];
  const calls = [];
  const freed = [];
  let nextPtr = -2147479552; // 0x80001000 as signed i32
  core._malloc = () => nextPtr;
  core._free = (ptr) => freed.push(ptr);
  core.HEAPU8 = {
    set(data, offset) {
      writes.push({ len: data.length, offset, first: data[0] });
      if (offset >= 0 && offset + data.length <= heap.length) heap.set(data, offset);
    },
  };
  core.ccall = (name, ret, argTypes, args) => {
    calls.push({ name, argTypes, args });
    return 0;
  };

  const rgb = new Uint8Array([11, 22, 33]);
  const audio = new Float32Array([0.5, -0.5]);
  bridge._runtime._addRawRgbMediaBytes(rgb, 1, 1);
  bridge._runtime._addAudioSamples(audio);
  assert.deepEqual(writes.map((w) => w.offset), [0x80001000, 0x80001000]);
  assert.deepEqual(calls.map((c) => c.argTypes), [
    ['number', 'number', 'pointer', 'number'],
    ['pointer', 'number'],
  ]);
  assert.deepEqual(calls.map((c) => c.args[c.name.includes('rgb') ? 2 : 0]), [nextPtr, nextPtr]);
  assert.deepEqual(freed, [nextPtr, nextPtr]);

  // Positive wasm64 pointer > 2^32 must not be truncated with >>> 0
  nextPtr = 0x100001000;
  writes.length = 0;
  bridge._runtime._addRawRgbMediaBytes(rgb, 1, 1);
  bridge._runtime._addAudioSamples(audio);
  assert.deepEqual(writes.map((w) => w.offset), [0x100001000, 0x100001000]);

  // ptr === 0 throws without calling _free
  nextPtr = 0;
  freed.length = 0;
  assert.throws(() => bridge._runtime._addRawRgbMediaBytes(rgb, 1, 1), /Failed to allocate/);
  assert.throws(() => bridge._runtime._addAudioSamples(audio), /Failed to allocate/);
  assert.deepEqual(freed, []);
});

test('_shouldFallbackToMainThread excludes oversized input, unsupported worker method, and legacy missing-method errors only without methods list', () => {
  const { bridge } = createDirectBridge();
  const tooLarge = Object.assign(new RangeError('bridge worker input too large'), { code: 'CORE_INPUT_TOO_LARGE' });
  const unsupported = Object.assign(new Error('bridge worker is outdated: foo is not a function.'), {
    code: 'WORKER_METHOD_UNSUPPORTED',
    unsupportedMethod: 'foo',
  });
  const legacyTimedOut = new Error("e[c] is not a function. (In 'e[c](timed out)', 'e[c]' is undefined)");

  bridge._workerProxy = { _supportedMethods: null };
  assert.equal(bridge._shouldFallbackToMainThread(tooLarge), false);
  assert.equal(bridge._shouldFallbackToMainThread(unsupported), false);
  assert.equal(bridge._shouldFallbackToMainThread(legacyTimedOut), false);

  // When worker advertised methods, legacy text matching must not fire.
  bridge._workerProxy = { _supportedMethods: new Set(['tokenize']) };
  assert.equal(bridge._shouldFallbackToMainThread(tooLarge), false);
  assert.equal(bridge._shouldFallbackToMainThread(unsupported), false);
  assert.equal(bridge._shouldFallbackToMainThread(legacyTimedOut), true);
});

test('heap allocation failure maps to typed errors and keeps worker alive without fallback', async (t) => {
  await withStubWorkerEnvironment(async ({ workers }) => {
    const bridge = createRealWorkerBridge();
    bridge._restoreWorkerModelIfMissing = async () => {};
    bridge._disableWorkerFallback = () => assert.fail('CORE_INPUT_TOO_LARGE must not disable worker');
    const driver = workerDriver(bridge._workerProxy, workers[0]);
    driver.ready();

    const failCall = async (method, args, extra = {}) => {
      const pending = settleQuietly(bridge[method](...args));
      await driver.settle();
      const [req] = driver.calls(method).slice(-1);
      bridge._workerProxy._worker.onmessage({
        data: { type: 'error', id: req.id, message: 'input too large', errorCode: 'CORE_INPUT_TOO_LARGE', ...extra },
      });
      return pending;
    };

    await assert.rejects(
      failCall('tokenize', ['a'.repeat(10), false]),
      (e) => e instanceof RangeError && e.code === 'CORE_INPUT_TOO_LARGE',
    );
    await assert.rejects(
      failCall('rerank', ['q', ['d']], { rerankingErrorCode: 'RERANKING_INPUT_TOO_LARGE' }),
      (e) => e instanceof RerankingError && e.code === 'RERANKING_INPUT_TOO_LARGE',
    );
    await assert.rejects(
      failCall('embed', ['x'], { embeddingErrorCode: 'EMBEDDING_INPUT_TOO_LARGE' }),
      (e) => e instanceof EmbeddingError && e.code === 'EMBEDDING_INPUT_TOO_LARGE',
    );
    assert.ok(bridge._workerProxy);
    const disposal = bridge.dispose();
    await driver.settle();
    driver.reply(driver.calls('dispose')[0].id);
    await disposal;
  });

  // Also test worker_host forwarding CORE_INPUT_TOO_LARGE and direct runtime mapping
  const posted = [];
  const prevSelf = globalThis.self;
  Object.defineProperty(globalThis, 'self', {
    configurable: true,
    value: { postMessage: (msg) => posted.push(msg) },
  });
  t.after(() => {
    if (prevSelf !== undefined) Object.defineProperty(globalThis, 'self', { configurable: true, value: prevSelf });
    else delete globalThis.self;
  });
  const err = Object.assign(new RangeError('Input too large'), { code: 'CORE_INPUT_TOO_LARGE' });
  t.mock.method(LlamaWebGpuBridge.prototype, 'tokenize', async () => { throw err; });
  enableBridgeWorkerHost();
  await globalThis.self.onmessage({ data: { type: 'init', config: {} } });
  await globalThis.self.onmessage({ data: { type: 'call', id: 7, method: 'tokenize', args: ['x', false] } });
  const msg = posted.find((m) => m.id === 7 && m.type === 'error');
  assert.equal(msg?.errorCode, 'CORE_INPUT_TOO_LARGE');

  const { bridge, core } = createDirectBridge();
  core.llamadartHeapCcall = true;
  addRerankingStubs(core);
  const orig = core.ccall.bind(core);
  core.ccall = (name, ret, types, args, opts) => {
    if (name === 'llamadart_webgpu_rerank_begin' || name === 'llamadart_webgpu_embed_bytes_to_json' || name === 'llamadart_webgpu_embed_parts_to_json') {
      throw Object.assign(new RangeError('heap alloc failed'), { code: 'CORE_INPUT_TOO_LARGE' });
    }
    return orig(name, ret, types, args, opts);
  };
  await assert.rejects(bridge.rerank('q', ['d']), (e) => e instanceof RerankingError && e.code === 'RERANKING_INPUT_TOO_LARGE');
  await assert.rejects(bridge.embed('q'), (e) => e instanceof EmbeddingError && e.code === 'EMBEDDING_INPUT_TOO_LARGE');
  await assert.rejects(bridge.embed([{ type: 'text', text: 'q' }]), (e) => e instanceof EmbeddingError && e.code === 'EMBEDDING_INPUT_TOO_LARGE');
});

test('image_worker_host marshals >64 KiB generate requestJson through heap and frees on settle', async (t) => {
  const saved = {};
  for (const name of ['navigator', 'crossOriginIsolated', 'Worker', 'fetch', '__sdLargeTestFactory', 'FileSystemFileHandle']) {
    saved[name] = Object.getOwnPropertyDescriptor(globalThis, name);
  }
  t.after(() => {
    for (const [name, desc] of Object.entries(saved)) {
      if (desc) Object.defineProperty(globalThis, name, desc);
      else delete globalThis[name];
    }
  });

  const modelBytes = new Uint8Array([1, 2, 3, 4]);
  class SyncHandle {
    constructor(file) { this.file = file; }
    read(buf, { at }) { const s = this.file.bytes.subarray(at, at + buf.byteLength); buf.set(s); return s.byteLength; }
    write(buf, { at }) {
      const end = at + buf.byteLength;
      if (end > this.file.bytes.byteLength) {
        const grown = new Uint8Array(end);
        grown.set(this.file.bytes);
        this.file.bytes = grown;
      }
      this.file.bytes.set(buf, at);
      return buf.byteLength;
    }
    truncate(size) { this.file.bytes = this.file.bytes.slice(0, size); }
    getSize() { return this.file.bytes.byteLength; }
    flush() {}
    close() {}
  }
  class FileHandle {
    kind = 'file';
    constructor() { this.file = { bytes: new Uint8Array(0) }; }
    async getFile() { return new Blob([this.file.bytes]); }
    async createSyncAccessHandle() { return new SyncHandle(this.file); }
    async createWritable() {
      const parts = [];
      return {
        write: async (data) => { parts.push(typeof data === 'string' ? utf8.encode(data) : data); },
        close: async () => { this.file.bytes = new Uint8Array(await new Blob(parts).arrayBuffer()); },
        abort: async () => {},
      };
    }
  }
  class Dir {
    constructor() { this.entries = new Map(); }
    async getDirectoryHandle(name) {
      if (!this.entries.has(name)) this.entries.set(name, new Dir());
      return this.entries.get(name);
    }
    async getFileHandle(name) {
      if (!this.entries.has(name)) this.entries.set(name, new FileHandle());
      return this.entries.get(name);
    }
    async removeEntry(name) { this.entries.delete(name); }
    async *keys() { yield* this.entries.keys(); }
  }
  const root = new Dir();
  Object.defineProperty(globalThis, 'FileSystemFileHandle', { configurable: true, value: FileHandle });
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: class {} });
  Object.defineProperty(globalThis, 'crossOriginIsolated', { configurable: true, value: true });
  Object.defineProperty(globalThis, 'fetch', {
    configurable: true,
    value: async () => new Response(modelBytes, { headers: { 'content-length': String(modelBytes.length) } }),
  });
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: {
      gpu: {
        requestAdapter: async () => ({
          features: new Set(['shader-f16']),
          limits: { maxBufferSize: 4096, maxStorageBufferBindingSize: 2048 },
          info: { vendor: 't', architecture: 'f', isFallbackAdapter: false },
        }),
      },
      storage: { getDirectory: async () => root },
      locks: { request: (_n, _o, cb) => Promise.resolve(cb({ name: _n })) },
    },
  });

  const heap = new Uint8Array(2 * 1024 * 1024);
  const allocs = [];
  const frees = [];
  const calls = [];
  let nextPtr = 4096;
  let mode = 'ok';
  let resolvePending = null;
  let rejectPending = null;
  let pendingStarted = null;

  Object.defineProperty(globalThis, '__sdLargeTestFactory', {
    configurable: true,
    value: async () => ({
      HEAPU8: heap,
      FS: { unlink() {} },
      llamadartJsModelFsBindExternal() { return 0; },
      _malloc(size) {
        if (mode === 'oom') { allocs.push({ size, ptr: 0 }); return 0; }
        const ptr = nextPtr;
        nextPtr += Math.max(8, (size + 7) & ~7);
        allocs.push({ size, ptr });
        return ptr;
      },
      _free(ptr) { frees.push(ptr); },
      ccall(name, _ret, argTypes, args) {
        calls.push({ name, argTypes, args });
        if (name === 'llamadart_sd_webgpu_api_version') return 1;
        if (name === 'llamadart_sd_webgpu_capabilities_json') return Promise.resolve(JSON.stringify({ api_version: 1, full_vae_decode: true }));
        if (name === 'llamadart_webgpu_mount_js_model_fs') return 0;
        if (name === 'llamadart_webgpu_js_model_fs_mount_id') return 7;
        if (name === 'llamadart_webgpu_js_model_fs_open_external') return 1;
        if (name === 'llamadart_webgpu_js_model_fs_close_direct') return undefined;
        if (name === 'llamadart_sd_webgpu_load') return Promise.resolve(0);
        if (name === 'llamadart_sd_webgpu_progress_json') return '{}';
        if (name === 'llamadart_sd_webgpu_last_error') return '';
        if (name === 'llamadart_sd_webgpu_generate') {
          if (mode === 'ok') {
            return new Promise((resolve, reject) => {
              resolvePending = resolve;
              rejectPending = reject;
              pendingStarted?.();
            });
          }
          if (mode === 'reject') return Promise.reject(new Error('sd fail'));
          if (mode === 'trap') return Promise.reject(new WebAssembly.RuntimeError('unreachable'));
        }
        return undefined;
      },
    }),
  });

  const coreUrl = `data:text/javascript,${encodeURIComponent('export default (o) => globalThis.__sdLargeTestFactory(o);')}`;
  const messages = [];
  const waiters = new Map();
  const host = createImageWorkerHost((msg) => {
    messages.push(msg);
    if ((msg.type === 'result' || msg.type === 'error' || msg.type === 'ready') && waiters.has(msg.id ?? 'ready')) {
      waiters.get(msg.id ?? 'ready')(msg);
      waiters.delete(msg.id ?? 'ready');
    }
  });
  const send = (msg) => new Promise((resolve) => {
    waiters.set(msg.id ?? 'ready', resolve);
    void host(msg);
  });

  await send({ type: 'init', coreModuleUrl: coreUrl, cacheName: 'c' });
  const prefetched = await send({ type: 'call', id: 0, method: 'prefetch', args: ['https://example.test/m.gguf'] });
  assert.equal(prefetched.type, 'result', JSON.stringify(prefetched));
  const loaded = await send({ type: 'call', id: 1, method: 'load', args: [{ model: 'https://example.test/m.gguf' }] });
  assert.equal(loaded.type, 'result', JSON.stringify(loaded));

  const bigJson = JSON.stringify({ prompt: 'p'.repeat(70 * 1024) });
  const expectedLen = utf8.encode(bigJson).length + 1;

  // Resolve case: stays allocated while pending, freed after settle
  let startedResolve;
  pendingStarted = () => startedResolve();
  const startedPromise = new Promise((r) => { startedResolve = r; });
  const genPromise = send({ type: 'call', id: 2, method: 'generate', args: [bigJson] });
  await startedPromise;
  const genCall = calls.filter((c) => c.name === 'llamadart_sd_webgpu_generate').at(-1);
  assert.deepEqual(genCall.argTypes, ['number']);
  assert.equal(allocs.length, 1);
  assert.equal(allocs[0].size, expectedLen);
  assert.equal(heap[(allocs[0].ptr >>> 0) + expectedLen - 1], 0);
  assert.deepEqual(frees, []);
  heap.set([1, 2, 3], 100);
  resolvePending(JSON.stringify({ width: 1, height: 1, channels: 3, data: 100, bytes: 3, seed: 1 }));
  assert.equal((await genPromise).type, 'result');
  assert.deepEqual(frees, [allocs[0].ptr]);

  // OOM: typed GENERATION_FAILED, model stays loaded
  mode = 'oom';
  const oomMsg = await send({ type: 'call', id: 3, method: 'generate', args: [bigJson] });
  assert.equal(oomMsg.type, 'error');
  assert.equal(oomMsg.error.code, 'GENERATION_FAILED');
  assert.deepEqual(frees, [allocs[0].ptr]);

  // Reject (non-trap): frees buffer
  mode = 'reject';
  assert.equal((await send({ type: 'call', id: 4, method: 'generate', args: [bigJson] })).type, 'error');
  assert.equal(frees.length, 2);

  // Trap on a freshly loaded model: skips _free
  assert.equal((await send({ type: 'call', id: 5, method: 'load', args: [{ model: 'https://example.test/m.gguf' }] })).type, 'result');
  mode = 'trap';
  assert.equal((await send({ type: 'call', id: 6, method: 'generate', args: [bigJson] })).type, 'error');
  assert.equal(frees.length, 2);
});
