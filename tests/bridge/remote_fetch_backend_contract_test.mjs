import assert from 'node:assert/strict';
import { test } from 'node:test';

import { LlamaWebGpuBridgeRuntime } from '../../js/src/runtime.ts';
import { installBridgeWorkerHost } from '../../js/src/worker_host.ts';
import { createDirectBridge, createStubCore } from './bridge_operation_queue_fixtures.mjs';
import { readNativeCoreSource } from './native_core_source.mjs';
import { readFileSync } from 'node:fs';

const MODEL = 'https://models.test/mm/tiny.gguf';
const SIGNED_MODEL = `${MODEL}?sig=a/b&token=${'x'.repeat(280)}`;
const OPTIONS = { nGpuLayers: 0, useCache: false, forceRemoteFetchBackend: true, modelBytesHint: 3 };
const FETCH = 'llamadart_webgpu_load_model_from_url';
const STAGE = 'llamadart_webgpu_load_model';

function trackLoads(t, core) {
  const loads = [];
  const ccall = core.ccall.bind(core);
  t.mock.method(core, 'ccall', (name, result, types, args, ...rest) => {
    if (name === 'llamadart_webgpu_supports_pthreads') return 1;
    if (name === 'llamadart_webgpu_pthread_pool_size') return 4;
    if (name === 'llamadart_webgpu_probe' || name === 'llamadart_webgpu_free_model') return 0;
    if (name === 'llamadart_webgpu_backends_json') return '[]';
    if (name === FETCH || name === STAGE) {
      loads.push({ name, path: args[0] });
      return 0;
    }
    return ccall(name, result, types, args, ...rest);
  });
  return loads;
}

function stubWorkerScope(t, self) {
  const descriptors = Object.fromEntries(['WorkerGlobalScope', 'self'].map((key) => [
    key, Object.getOwnPropertyDescriptor(globalThis, key),
  ]));
  t.after(() => {
    for (const [key, descriptor] of Object.entries(descriptors)) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    }
  });
  globalThis.WorkerGlobalScope = class {
    static [Symbol.hasInstance](value) { return value === globalThis; }
  };
  globalThis.self = self;
}

function stubModelRequests(t) {
  t.mock.method(LlamaWebGpuBridgeRuntime.prototype, '_resolveRemoteFetchUrl',
    async (url) => ({ resolvedUrl: url, sizeBytes: 3 }));
  t.mock.method(LlamaWebGpuBridgeRuntime.prototype, '_getCachedModelResponse',
    async () => new Response(new Uint8Array([1, 2, 3])));
}

test('native WasmFS fetch uses the complete model URL and a synthetic local mount', () => {
  const source = readNativeCoreSource();
  const loader = source.match(/EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_load_model_from_url\([\s\S]*?^}/m)?.[0];
  assert.ok(loader, 'missing native model URL loader');
  assert.doesNotMatch(loader, /wasmfs_create_fetch_backend\(/);
  assert.doesNotMatch(loader, /\.(?:rfind|substr)\(/);
  const retry = loader.match(/\bdo\s*\{([^}]*)\}\s*while\s*\(fd\s*==\s*-EEXIST\)/);
  assert.ok(retry, 'the synthetic mount must retry on EEXIST');
  assert.equal([...loader.matchAll(/create_shared_fetch_file\(/g)].length, 1);
  assert.match(retry[1], /fetch_file_path\s*=\s*"\/remote_model_"\s*\+\s*std::to_string\(\+\+\w+\)\s*\+\s*"\.gguf"/);
  assert.match(retry[1], /fd\s*=\s*llamadart_webgpu::create_shared_fetch_file\(\s*fetch_file_path\.c_str\(\),\s*model_url,\s*effective_chunk_size\)/);
  assert.match(loader, /unlink\(fetch_file_path\.c_str\(\)\)/);
});

test('the core capability probe matches the native cancel export and its pthreads gate', () => {
  assert.match(readFileSync('CMakeLists.txt', 'utf8'), /'_llamadart_webgpu_remote_fetch_cancel_begin'/);
  const fetchFs = readFileSync('src/llama_webgpu_fetch_fs.cpp', 'utf8');
  assert.match(fetchFs, /#if defined\(__EMSCRIPTEN_PTHREADS__\)[\s\S]*?begin_remote_fetch_cancel/);
  const runtime = readFileSync('js/src/runtime.ts', 'utf8');
  assert.match(runtime, /remoteFetchAbort: threading === 'threaded'\s*&& typeof candidateCore\._llamadart_webgpu_remote_fetch_cancel_begin === 'function'/);
});

test('the app-owned worker passes plain and signed model URLs intact to native fetch', async (t) => {
  stubWorkerScope(t, globalThis);
  stubModelRequests(t);
  const { bridge, core } = createDirectBridge();
  const loads = trackLoads(t, core);
  try {
    await bridge.loadModelFromUrl(MODEL, OPTIONS);
    await bridge.loadModelFromUrl(SIGNED_MODEL, OPTIONS);
    assert.deepEqual(loads, [MODEL, SIGNED_MODEL].map((path) => ({ name: FETCH, path })));
  } finally {
    await bridge.dispose();
  }
});

test('the bridge-owned worker host passes the complete signed URL to native fetch', async (t) => {
  const replies = [];
  const scope = { postMessage: (message) => replies.push(message) };
  stubWorkerScope(t, scope);
  stubModelRequests(t);
  const core = createStubCore();
  const loads = trackLoads(t, core);
  installBridgeWorkerHost();
  const send = (data) => scope.onmessage({ data });
  await send({ type: 'init', config: { coreModuleFactory: async () => core } });
  try {
    await send({ type: 'call', id: 1, method: 'loadModelFromUrl', args: [SIGNED_MODEL, OPTIONS] });
    const reply = replies.find(({ id, type }) => id === 1 && type !== 'event');
    assert.equal(reply?.type, 'result', reply?.message);
    assert.deepEqual(loads, [{ name: FETCH, path: SIGNED_MODEL }]);
  } finally {
    await send({ type: 'call', id: 2, method: 'dispose' });
  }
});

test('page-thread loading stages the model even when remote fetch is forced', async (t) => {
  stubModelRequests(t);
  const { bridge, core } = createDirectBridge();
  const loads = trackLoads(t, core);
  try {
    await bridge.loadModelFromUrl(MODEL, OPTIONS);
    assert.deepEqual(loads.map(({ name }) => name), [STAGE]);
  } finally {
    await bridge.dispose();
  }
});

test('the worker stages both inferred and explicit split GGUFs with forced remote fetch', async (t) => {
  stubWorkerScope(t, globalThis);
  stubModelRequests(t);
  const { bridge, core } = createDirectBridge();
  const loads = trackLoads(t, core);
  try {
    for (const model of [
      'https://models.test/mm/m-00001-of-00002.gguf',
      ['https://models.test/mm/a.gguf', 'https://models.test/mm/b.gguf'],
    ]) {
      await bridge.loadModelFromUrl(model, OPTIONS);
      assert.ok(bridge.getModelMetadata()['llamadart.webgpu.runtime_notes'].split(';')
        .includes('model_fetch_backend_skipped_split'));
    }
    assert.deepEqual(loads.map(({ name }) => name), [STAGE, STAGE]);
  } finally {
    await bridge.dispose();
  }
});

const BEGIN = 'llamadart_webgpu_remote_fetch_cancel_begin';
const CANCEL = 'llamadart_webgpu_request_cancel';
const FS_ABORT = 'model_fs_write_abort';

// A core whose fetch-backed load runs `onLoad`, with the cancel handle the native begin export publishes.
function armedCore(t, core, { onLoad = async () => 0, onStage = async () => 0, begin = true } = {}) {
  const calls = [];
  const ccall = core.ccall.bind(core);
  let token = 0;
  t.mock.method(core, 'ccall', (name, result, types, args, ...rest) => {
    if (name === 'llamadart_webgpu_supports_pthreads') return 1;
    if (name === 'llamadart_webgpu_pthread_pool_size') return 4;
    if (name === 'llamadart_webgpu_probe' || name === 'llamadart_webgpu_free_model') return 0;
    if (name === 'llamadart_webgpu_backends_json') return '[]';
    if (name === BEGIN) {
      calls.push(name);
      if (!begin) throw new TypeError('func is not a function');
      token += 1;
      core.llamadartRemoteFetchCancelHandle = { view: new Int32Array(new SharedArrayBuffer(4)), token };
      return token;
    }
    if (name === CANCEL) calls.push(name);
    if (name === FETCH || name === STAGE) {
      calls.push(name);
      return name === FETCH ? onLoad(token) : onStage(token);
    }
    return ccall(name, result, types, args, ...rest);
  });
  return calls;
}

function notesOf(bridge) {
  return bridge._runtime._runtimeNotes;
}

test('native -8 aborts the load without staging, a staging fetch or a write abort', async (t) => {
  stubWorkerScope(t, globalThis);
  const staged = [];
  t.mock.method(LlamaWebGpuBridgeRuntime.prototype, '_resolveRemoteFetchUrl',
    async (url) => ({ resolvedUrl: url, sizeBytes: 3 }));
  t.mock.method(LlamaWebGpuBridgeRuntime.prototype, '_getCachedModelResponse', async () => {
    staged.push('fetch');
    return new Response(new Uint8Array([1, 2, 3]));
  });
  const { bridge, core } = createDirectBridge();
  const calls = armedCore(t, core, { onLoad: async () => -8 });
  try {
    await assert.rejects(bridge.loadModelFromUrl(MODEL, OPTIONS), { name: 'AbortError' });
    assert.deepEqual(calls.filter((name) => name === FETCH || name === STAGE), [FETCH]);
    assert.deepEqual(staged, []);
    assert.ok(notesOf(bridge).includes('model_fetch_backend_cancelled'));
    assert.ok(!notesOf(bridge).includes('model_fetch_backend_failed'));
    assert.ok(!notesOf(bridge).includes(FS_ABORT));
    assert.ok(!core.trace.some((entry) => String(entry).includes(FS_ABORT)));
  } finally {
    await bridge.dispose();
  }
});

test('the cancel handle callback is awaited before the native call and arms the load', async (t) => {
  stubWorkerScope(t, globalThis);
  stubModelRequests(t);
  const { bridge, core } = createDirectBridge();
  const order = [];
  armedCore(t, core, { onLoad: async () => { order.push('native'); return 0; } });
  let received;
  try {
    await bridge.loadModelFromUrl(MODEL, {
      ...OPTIONS,
      onRemoteFetchCancelHandle: async (handle) => {
        received = handle;
        await new Promise((resolve) => setTimeout(resolve, 10));
        order.push('handle');
      },
    });
    assert.deepEqual(order, ['handle', 'native']);
    assert.equal(received.token, 1);
    assert.ok(received.view instanceof Int32Array);
    assert.ok(notesOf(bridge).includes('model_fetch_backend_cancel_armed'));
    assert.ok(!notesOf(bridge).includes('model_fetch_backend_cancel_unavailable'));
    assert.equal(core.llamadartRemoteFetchCancelHandle, undefined);
  } finally {
    await bridge.dispose();
  }
});

test('an abort while the handle callback runs never reaches the native call', async (t) => {
  stubWorkerScope(t, globalThis);
  stubModelRequests(t);
  const { bridge, core } = createDirectBridge();
  const calls = armedCore(t, core);
  const controller = new AbortController();
  try {
    await assert.rejects(bridge.loadModelFromUrl(MODEL, {
      ...OPTIONS,
      signal: controller.signal,
      onRemoteFetchCancelHandle: async () => controller.abort(),
    }), { name: 'AbortError' });
    // The facade rejects at the abort, so give the runtime time to start the native call if it would.
    await new Promise((resolve) => setTimeout(resolve, 30));
    assert.ok(!calls.includes(FETCH));
    assert.ok(!calls.includes(STAGE));
  } finally {
    await bridge.dispose();
  }
});

test('the runtime itself refuses to start the native call after a cancel handled during the handle callback', async (t) => {
  stubWorkerScope(t, globalThis);
  stubModelRequests(t);
  for (const cancelWith of ['signal', 'cancel()']) {
    const { bridge, core } = createDirectBridge();
    const calls = armedCore(t, core);
    const controller = new AbortController();
    try {
      // A bridge-owned worker has no signal: its facade cancels through the runtime's cancel().
      const options = {
        ...OPTIONS,
        ...(cancelWith === 'signal' ? { signal: controller.signal } : {}),
        onRemoteFetchCancelHandle: () => (cancelWith === 'signal' ? controller.abort() : bridge._runtime.cancel()),
      };
      await assert.rejects(bridge._runtime.loadModelFromUrl(MODEL, options), { name: 'AbortError' }, cancelWith);
      assert.ok(!calls.includes(FETCH), cancelWith);
      assert.ok(!calls.includes(STAGE), cancelWith);
    } finally {
      await bridge.dispose();
    }
  }
});

test('a core without the begin export loads unarmed and never calls the handle callback', async (t) => {
  stubWorkerScope(t, globalThis);
  stubModelRequests(t);
  const { bridge, core } = createDirectBridge();
  const calls = armedCore(t, core, { begin: false });
  let called = false;
  try {
    await bridge.loadModelFromUrl(MODEL, { ...OPTIONS, onRemoteFetchCancelHandle: () => { called = true; } });
    assert.ok(calls.includes(FETCH));
    assert.equal(called, false);
    assert.ok(notesOf(bridge).includes('model_fetch_backend_cancel_unavailable'));
    assert.ok(!notesOf(bridge).includes('model_fetch_backend_cancel_armed'));
  } finally {
    await bridge.dispose();
  }
});

test('a handle callback that fails leaves the load unarmed, and one that never ran leaves no armed note', async (t) => {
  stubWorkerScope(t, globalThis);
  stubModelRequests(t);
  const { bridge, core } = createDirectBridge();
  const calls = armedCore(t, core);
  try {
    await bridge.loadModelFromUrl(MODEL, {
      ...OPTIONS,
      onRemoteFetchCancelHandle: () => { throw new DOMException('not cloneable', 'DataCloneError'); },
    });
    assert.ok(calls.includes(FETCH));
    assert.ok(notesOf(bridge).includes('model_fetch_backend_cancel_unavailable'));
    await bridge.loadModelFromUrl(MODEL, OPTIONS);
    assert.ok(!notesOf(bridge).includes('model_fetch_backend_cancel_armed'));
  } finally {
    await bridge.dispose();
  }
});

test('the signal of a direct load requests a native cancel while the native call is in flight', async (t) => {
  stubWorkerScope(t, globalThis);
  stubModelRequests(t);
  const { bridge, core } = createDirectBridge();
  let finish;
  const calls = armedCore(t, core, { onLoad: () => new Promise((resolve) => { finish = resolve; }) });
  const controller = new AbortController();
  try {
    const load = bridge.loadModelFromUrl(MODEL, { ...OPTIONS, signal: controller.signal });
    const settled = assert.rejects(load, { name: 'AbortError' });
    while (!finish) await new Promise((resolve) => setTimeout(resolve, 1));
    assert.ok(!calls.includes(CANCEL));
    controller.abort();
    assert.ok(calls.includes(CANCEL));
    finish(-8);
    await settled;
    assert.ok(notesOf(bridge).includes('model_fetch_backend_cancelled'));
  } finally {
    await bridge.dispose();
  }
});

test('a staged native -8 rejects with AbortError and a following load succeeds', async (t) => {
  stubModelRequests(t);
  const { bridge, core } = createDirectBridge();
  let first = true;
  const calls = armedCore(t, core, {
    onStage: async () => {
      if (!first) return 0;
      first = false;
      return -8;
    },
  });
  try {
    await assert.rejects(bridge.loadModelFromUrl(MODEL, OPTIONS), { name: 'AbortError' });
    assert.deepEqual(calls.filter((name) => name === FETCH || name === STAGE), [STAGE]);
    assert.ok(notesOf(bridge).includes('model_load_cancelled'));
    assert.ok(!notesOf(bridge).includes('model_fetch_backend_cancelled'));
    await bridge.loadModelFromUrl(MODEL, OPTIONS);
    assert.deepEqual(calls.filter((name) => name === STAGE), [STAGE, STAGE]);
  } finally {
    await bridge.dispose();
  }
});

test('the staged load awaits the handle callback after cancel_begin and before the native call', async (t) => {
  stubModelRequests(t);
  const { bridge, core } = createDirectBridge();
  const order = [];
  armedCore(t, core, { onStage: async () => { order.push('native'); return 0; } });
  const ccall = core.ccall;
  t.mock.method(core, 'ccall', (name, ...rest) => {
    if (name === BEGIN) order.push('begin');
    return ccall(name, ...rest);
  });
  let received;
  try {
    await bridge.loadModelFromUrl(MODEL, {
      ...OPTIONS,
      onRemoteFetchCancelHandle: async (handle) => {
        received = handle;
        await new Promise((resolve) => setTimeout(resolve, 10));
        order.push('handle');
      },
    });
    assert.deepEqual(order, ['begin', 'handle', 'native']);
    assert.equal(received.token, 1);
    assert.ok(received.view instanceof Int32Array);
    assert.ok(notesOf(bridge).includes('model_load_cancel_armed'));
    assert.ok(!notesOf(bridge).includes('model_fetch_backend_cancel_unavailable'));
    assert.equal(core.llamadartRemoteFetchCancelHandle, undefined);
  } finally {
    await bridge.dispose();
  }
});

test('an abort while the staged handle callback runs never reaches the native call', async (t) => {
  stubModelRequests(t);
  const { bridge, core } = createDirectBridge();
  const calls = armedCore(t, core);
  const controller = new AbortController();
  try {
    await assert.rejects(bridge.loadModelFromUrl(MODEL, {
      ...OPTIONS,
      signal: controller.signal,
      onRemoteFetchCancelHandle: async () => controller.abort(),
    }), { name: 'AbortError' });
    await new Promise((resolve) => setTimeout(resolve, 30));
    assert.ok(!calls.includes(STAGE));
    assert.ok(!calls.includes(FETCH));
  } finally {
    await bridge.dispose();
  }
});

test('a staged load on a core without a handle loads unarmed and records no unavailable note', async (t) => {
  stubModelRequests(t);
  for (const begin of [false, true]) {
    const { bridge, core } = createDirectBridge();
    const calls = armedCore(t, core, { begin });
    let called = false;
    try {
      const options = begin ? OPTIONS : { ...OPTIONS, onRemoteFetchCancelHandle: () => { called = true; } };
      await bridge.loadModelFromUrl(MODEL, options);
      assert.ok(calls.includes(BEGIN));
      assert.ok(calls.includes(STAGE));
      assert.equal(called, false);
      assert.ok(!notesOf(bridge).includes('model_fetch_backend_cancel_unavailable'));
      assert.ok(!notesOf(bridge).includes('model_load_cancel_armed'));
    } finally {
      await bridge.dispose();
    }
  }
});

test('the staged native export is armed by the cancel handshake and reports -8', () => {
  const source = readNativeCoreSource();
  const loader = source.match(/EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_load_model\([\s\S]*?^}/m)?.[0];
  assert.ok(loader, 'missing native staged loader');
  assert.match(loader, /enter_remote_fetch_load\(\);/);
  assert.match(loader, /~leave_load\(\) \{ llamadart_webgpu::leave_remote_fetch_load\(\); \}/);
  assert.match(loader, /return -2;/);
  assert.equal([...loader.matchAll(/return -8;/g)].length, 2);
  assert.match(loader, /rc != 0 && model_load_cancelled\(\)/);

  const internal = source.match(/^int32_t load_model_internal\([\s\S]*?\n\}\n/m)?.[0];
  assert.ok(internal, 'missing load_model_internal');
  const callback = internal.indexOf('mparams.progress_callback = [](float, void *) -> bool');
  assert.ok(callback > 0 && callback < internal.indexOf('g_test_fail_next_model_load'));
  assert.match(internal.slice(callback, callback + 120), /return !model_load_cancelled\(\);/);
  assert.match(internal, /model_load_cancelled\(\)\) \{\s*free_runtime\(\);[\s\S]*?return -8;/);
  assert.match(
    source.match(/bool model_load_cancelled\(\) \{[\s\S]*?\n\}/)?.[0],
    /g_cancel_requested \|\| llamadart_webgpu::remote_fetch_cancelled\(\)/,
  );
  const runtime = readFileSync(new URL('../../js/src/runtime.ts', import.meta.url), 'utf8');
  assert.equal([...runtime.matchAll(/this\._armNativeLoadCancel\(/g)].length, 2);
});

test('the size and URL probes carry a signal, and an aborted probe cancels the load', async (t) => {
  stubWorkerScope(t, globalThis);
  const { bridge, core } = createDirectBridge();
  const calls = armedCore(t, core);
  const seen = [];
  t.mock.method(LlamaWebGpuBridgeRuntime.prototype, '_fetchWithTimeout', (url, init) => {
    seen.push(init.signal);
    return new Promise((_, reject) => {
      init.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')));
    });
  });
  const controller = new AbortController();
  try {
    const load = bridge.loadModelFromUrl(MODEL, {
      nGpuLayers: 0, useCache: false, forceRemoteFetchBackend: true, signal: controller.signal,
    });
    const settled = assert.rejects(load, { name: 'AbortError' });
    while (seen.length === 0) await new Promise((resolve) => setTimeout(resolve, 1));
    assert.ok(seen[0] instanceof AbortSignal);
    controller.abort();
    await settled;
    await new Promise((resolve) => setTimeout(resolve, 30));
    assert.ok(seen.every((signal) => signal.aborted));
    assert.ok(!calls.includes(FETCH));
    assert.ok(!calls.includes(STAGE));
  } finally {
    await bridge.dispose();
  }
});

test('each probe request carries the load signal', async (t) => {
  stubWorkerScope(t, globalThis);
  const { bridge } = createDirectBridge();
  const runtime = bridge._runtime;
  const seen = [];
  t.mock.method(runtime, '_fetchWithTimeout', (url, init) => {
    seen.push([init.method ?? 'GET', init.signal]);
    return Promise.reject(new Error('network failure'));
  });
  const signal = new AbortController().signal;
  await runtime._tryHeadContentLength(MODEL, signal);
  await runtime._resolveRemoteFetchUrl(MODEL, signal);
  assert.deepEqual(seen.map(([method]) => method), ['HEAD', 'GET', 'GET']);
  assert.ok(seen.every(([, probeSignal]) => probeSignal === signal));
  await bridge.dispose();
});

test('probes keep returning their best-effort result when they fail without a cancel', async (t) => {
  stubWorkerScope(t, globalThis);
  const { bridge } = createDirectBridge();
  const runtime = bridge._runtime;
  t.mock.method(runtime, '_fetchWithTimeout', () => Promise.reject(new Error('network failure')));
  const signal = new AbortController().signal;
  assert.equal(await runtime._tryHeadContentLength(MODEL, signal), null);
  assert.equal(await runtime._resolveRemoteFetchUrl(MODEL, signal), null);
  const aborted = new AbortController();
  aborted.abort();
  await assert.rejects(runtime._tryHeadContentLength(MODEL, aborted.signal), { name: 'AbortError' });
  await assert.rejects(runtime._resolveRemoteFetchUrl(MODEL, aborted.signal), { name: 'AbortError' });
  await bridge.dispose();
});

test('both native fetch-backed load sites go through one helper and the contract names -8', () => {
  const runtime = readFileSync(new URL('../../js/src/runtime.ts', import.meta.url), 'utf8');
  assert.equal([...runtime.matchAll(/'llamadart_webgpu_load_model_from_url'/g)].length, 1);
  assert.equal([...runtime.matchAll(/this\._callNativeRemoteFetchLoad\(/g)].length, 2);
  const helper = runtime.match(/async _callNativeRemoteFetchLoad\([\s\S]*?\n  \}\n/)?.[0];
  assert.ok(helper?.includes("'llamadart_webgpu_load_model_from_url'"));
  assert.ok(helper.includes('REMOTE_FETCH_CANCELLED_RC'));
  assert.match(runtime, /const REMOTE_FETCH_CANCELLED_RC = -8;/);

  const source = readNativeCoreSource();
  const loader = source.match(/EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_load_model_from_url\([\s\S]*?^}/m)[0];
  assert.equal([...loader.matchAll(/return -8;/g)].length, 2);
  assert.match(loader, /enter_remote_fetch_load\(\);/);
  assert.match(loader, /~leave_load\(\) \{ llamadart_webgpu::leave_remote_fetch_load\(\); \}/);
  const beforeFile = loader.slice(0, loader.indexOf('create_shared_fetch_file('));
  assert.match(beforeFile, /remote_fetch_cancelled\(\)[\s\S]*return -8;/);
  assert.match(source, /llamadart_webgpu_remote_fetch_cancel_begin\(\) \{\s*return llamadart_webgpu::begin_remote_fetch_cancel\(\);/);
  assert.match(
    source.match(/void llamadart_webgpu_request_cancel\(\) \{[\s\S]*?\n\}/)[0],
    /cancel_active_remote_fetch\(\)/,
  );
  const cmake = readFileSync(new URL('../../CMakeLists.txt', import.meta.url), 'utf8');
  assert.ok(cmake.includes("'_llamadart_webgpu_remote_fetch_cancel_begin'"));
});
