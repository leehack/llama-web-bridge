import assert from 'node:assert/strict';
import { test } from 'node:test';

import { LlamaWebGpuBridgeRuntime } from '../../js/src/runtime.ts';
import { BridgeWorkerProxy } from '../../js/src/worker_proxy.ts';
import { createDirectBridge, createWorkerBridge } from './bridge_operation_queue_fixtures.mjs';

const MODEL = 'https://models.test/mm/tiny.gguf';
const OTHER = 'https://models.test/mm/other.gguf';
const FETCH = 'llamadart_webgpu_load_model_from_url';
const PROBE_MS = 100;

function stubWorkerScope(t) {
  const saved = Object.fromEntries(['WorkerGlobalScope', 'self'].map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]));
  t.after(() => {
    for (const [k, v] of Object.entries(saved)) { if (v) Object.defineProperty(globalThis, k, v); else delete globalThis[k]; }
  });
  globalThis.WorkerGlobalScope = class { static [Symbol.hasInstance](v) { return v === globalThis; } };
  globalThis.self = globalThis;
}

// Direct bridge in a worker scope whose fetches take PROBE_MS and record which URLs were aborted.
function setup(t) {
  stubWorkerScope(t);
  const aborted = [];
  t.mock.method(globalThis, 'fetch', (url, init = {}) => new Promise((resolve, reject) => {
    const timer = setTimeout(() => resolve(new Response(null, {
      status: 206, headers: { 'content-range': 'bytes 0-0/3', 'content-length': '1' },
    })), PROBE_MS);
    init.signal?.addEventListener('abort', () => {
      clearTimeout(timer);
      aborted.push(String(url));
      reject(new DOMException('aborted', 'AbortError'));
    });
  }));
  const { bridge, core } = createDirectBridge();
  const nativeLoads = [];
  const ccall = core.ccall.bind(core);
  t.mock.method(core, 'ccall', (name, r, ty, args, ...rest) => {
    if (name === 'llamadart_webgpu_supports_pthreads') return 1;
    if (name === 'llamadart_webgpu_pthread_pool_size') return 4;
    if (name === 'llamadart_webgpu_probe' || name === 'llamadart_webgpu_free_model') return 0;
    if (name === 'llamadart_webgpu_backends_json') return '[]';
    if (name === FETCH || name === 'llamadart_webgpu_load_model') { nativeLoads.push(name); return 0; }
    return ccall(name, r, ty, args, ...rest);
  });
  t.after(() => bridge.dispose());
  return { bridge, aborted, nativeLoads };
}

const loadOptions = { nGpuLayers: 0, useCache: false, forceRemoteFetchBackend: true, modelBytesHint: 3 };
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

test('a prefetch started during a fetch-backed load does not abort the load', async (t) => {
  const { bridge, nativeLoads } = setup(t);
  const load = bridge.loadModelFromUrl(MODEL, loadOptions);
  await pause(30);
  const prefetch = bridge.prefetchModelToCache(OTHER, { useCache: false }).catch(() => null);
  await load;
  await prefetch;
  assert.deepEqual(nativeLoads, [FETCH]);
});

test('a fetch-backed load started during a prefetch does not abort the prefetch', async (t) => {
  const { bridge, aborted } = setup(t);
  const prefetch = bridge.prefetchModelToCache(OTHER, { useCache: false }).catch(() => null);
  await pause(30);
  await bridge.loadModelFromUrl(MODEL, loadOptions);
  await prefetch;
  assert.deepEqual(aborted.filter((url) => url === OTHER), []);
});

test('cancel() and dispose() still abort the fetch-backed probes', async (t) => {
  for (const stop of ['cancel', 'dispose']) {
    const { bridge, nativeLoads } = setup(t);
    const load = bridge.loadModelFromUrl(MODEL, loadOptions).then(() => 'loaded', (e) => e?.name);
    await pause(30);
    if (stop === 'cancel') bridge._runtime.cancel(); else await bridge._runtime.dispose();
    assert.equal(await load, 'AbortError', stop);
    assert.deepEqual(nativeLoads, [], stop);
  }
});

test('a worker-mode load strips the cancel-handle callback before posting', async (t) => {
  const posted = [];
  class FakeWorker {
    postMessage(message) { posted.push(structuredClone(message)); }
    terminate() {}
  }
  const saved = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  t.after(() => { if (saved) Object.defineProperty(globalThis, 'Worker', saved); else delete globalThis.Worker; });
  globalThis.Worker = FakeWorker;
  const proxy = new BridgeWorkerProxy({ moduleUrl: 'https://cdn.test/w.js', config: { workerRequestTimeoutMs: 600000 } });
  t.after(() => proxy._clearReadyTimeout());
  proxy._worker.onmessage({ data: { type: 'ready', supportsRemoteFetchAbort: true } });
  const bridge = createWorkerBridge({ _workerProxy: proxy });
  const load = bridge._loadModelFromUrlOnTarget(MODEL, { onRemoteFetchCancelHandle: () => {} }, {});
  const rejected = load.then(() => null, (e) => e);
  await pause(5);
  const call = posted.find((m) => m.type === 'call' && m.method === 'loadModelFromUrl');
  assert.ok(call, 'the load was posted');
  assert.equal('onRemoteFetchCancelHandle' in call.args[1], false);
  proxy._worker.onmessage({ data: { type: 'result', id: call.id, value: 1 } });
  assert.equal(await rejected, null);
});

function createProxy(t, timeoutMs = 600000) {
  class FakeWorker { postMessage() {} terminate() {} }
  const saved = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  t.after(() => { if (saved) Object.defineProperty(globalThis, 'Worker', saved); else delete globalThis.Worker; });
  globalThis.Worker = FakeWorker;
  const proxy = new BridgeWorkerProxy({ moduleUrl: 'https://cdn.test/w.js', config: { workerRequestTimeoutMs: timeoutMs } });
  t.after(() => proxy._clearReadyTimeout());
  proxy._worker.onmessage({ data: { type: 'ready', supportsRemoteFetchAbort: true } });
  return proxy;
}

test('a cancel for an operation with no call in flight leaves no marker', async (t) => {
  const proxy = createProxy(t);
  proxy.cancelRemoteFetch(41);
  assert.equal(proxy._remoteFetchCancelled.size, 0);

  const pending = proxy.call('loadModelFromUrl', ['u', {}], null, [], { operationId: 42 });
  await pause(1);
  proxy.cancelRemoteFetch(42);
  assert.equal(proxy._remoteFetchCancelled.size, 1);
  proxy._worker.onmessage({ data: { type: 'result', id: 1, value: 1 } });
  await pending;
  assert.equal(proxy._remoteFetchCancelled.size, 0);
});

test('a timed-out call fires and drops its handle', async (t) => {
  const proxy = createProxy(t, 50);
  const handle = { view: new Int32Array(new SharedArrayBuffer(4)), token: 3 };
  const pending = proxy.call('loadModelFromUrl', ['u', {}], null, [], { operationId: 7 });
  const failure = assert.rejects(pending, /timeout/);
  await pause(1);
  proxy._worker.onmessage({ data: { type: 'remote-fetch-cancel', id: 1, operationId: 7, handle } });
  assert.equal(proxy._remoteFetchHandles.size, 1);
  await failure;
  assert.equal(proxy._remoteFetchHandles.size, 0);
  assert.equal(handle.view[0], 3);
});
