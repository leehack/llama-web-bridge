import assert from 'node:assert/strict';
import { test } from 'node:test';

import { LlamaWebGpuBridge } from '../../js/src/bridge.ts';
import { BridgeWorkerProxy } from '../../js/src/worker_proxy.ts';
import { installBridgeWorkerHost } from '../../js/src/worker_host.ts';
import { createWorkerBridge, createStubCore } from './bridge_operation_queue_fixtures.mjs';

const MODEL = 'https://models.test/mm/tiny.gguf';
const FETCH = 'llamadart_webgpu_load_model_from_url';
const BEGIN = 'llamadart_webgpu_remote_fetch_cancel_begin';

function newHandle(token) {
  return { view: new Int32Array(new SharedArrayBuffer(4)), token };
}

function stubGlobals(t, values) {
  const originals = Object.fromEntries(Object.keys(values).map((key) => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
  for (const [key, value] of Object.entries(values)) {
    Object.defineProperty(globalThis, key, { value, writable: true, configurable: true });
  }
  t.after(() => {
    for (const [key, descriptor] of Object.entries(originals)) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor); else delete globalThis[key];
    }
  });
}

// A proxy over a fake Worker. `watch` snapshots each posted message with the cancel word at post time.
function createProxy(t, handles = []) {
  const posted = [];
  class FakeWorker {
    constructor() { this.terminated = false; }
    postMessage(message) {
      posted.push({ message, words: handles.map((handle) => handle.view[0]) });
    }
    terminate() { this.terminated = true; }
  }
  stubGlobals(t, { Worker: FakeWorker });
  const proxy = new BridgeWorkerProxy({
    moduleUrl: 'https://cdn.test/llama_webgpu_bridge_worker.js',
    config: { workerRequestTimeoutMs: 600000 },
  });
  t.after(() => { proxy._clearReadyTimeout(); });
  const reply = (data) => proxy._worker.onmessage({ data });
  reply({ type: 'ready', supportsRemoteFetchAbort: true, supportsCorePreflight: true });
  return { proxy, posted, reply };
}

const settle = () => new Promise((resolve) => setImmediate(resolve));
const acks = (posted) => posted.filter(({ message }) => message.type === 'remote-fetch-ack');

test('the init message declares the capability and the ready reply stores the worker flag', async (t) => {
  const { proxy, posted, reply } = createProxy(t);
  assert.equal(posted[0].message.type, 'init');
  assert.equal(posted[0].message.supportsRemoteFetchAbort, true);
  assert.equal(proxy._supportsRemoteFetchAbort, true);

  const old = createProxy(t);
  old.proxy._supportsRemoteFetchAbort = undefined;
  old.reply({ type: 'ready' });
  assert.equal(old.proxy._supportsRemoteFetchAbort, false);
  reply({ type: 'ready' });
  assert.equal(proxy._supportsRemoteFetchAbort, false);
});

test('a cancel after the handle arrives raises its word at once, and only for that operation', async (t) => {
  const first = newHandle(3);
  const second = newHandle(4);
  const { proxy, posted, reply } = createProxy(t, [first, second]);
  const pending = proxy.call('loadModelFromUrl', [MODEL, {}], null, [], { operationId: 7 });
  const other = proxy.call('loadModelFromUrl', [MODEL, {}], null, [], { operationId: 8 });
  reply({ type: 'remote-fetch-cancel', id: 1, operationId: 7, handle: first });
  reply({ type: 'remote-fetch-cancel', id: 2, operationId: 8, handle: second });
  await settle();
  assert.deepEqual(acks(posted).map(({ message }) => message.id), [1, 2]);
  assert.equal(first.view[0], 0);

  proxy.cancelRemoteFetch(7);
  assert.equal(first.view[0], 3);
  assert.equal(second.view[0], 0);

  proxy.cancelRemoteFetch(undefined);
  assert.equal(second.view[0], 4);

  reply({ type: 'result', id: 1, value: 1 });
  reply({ type: 'result', id: 2, value: 1 });
  await Promise.all([pending, other]);
});

test('a cancel before the handle arrives is applied before the ack is posted', async (t) => {
  const handle = newHandle(5);
  const { proxy, posted, reply } = createProxy(t, [handle]);
  const pending = proxy.call('loadModelFromUrl', [MODEL, {}], null, [], { operationId: 7 });
  await settle();
  proxy.cancelRemoteFetch(7);
  assert.equal(handle.view[0], 0);
  reply({ type: 'remote-fetch-cancel', id: 1, operationId: 7, handle });
  assert.equal(handle.view[0], 5);
  const [ack] = acks(posted);
  assert.deepEqual(ack.message, { type: 'remote-fetch-ack', id: 1 });
  assert.deepEqual(ack.words, [5], 'the word was raised when the ack went out');
  reply({ type: 'result', id: 1, value: 1 });
  await pending;
});

test('the handle does not travel through the call event callback, so a cancelling operation still gets it', async (t) => {
  const handle = newHandle(2);
  const { proxy, reply } = createProxy(t, [handle]);
  const events = [];
  const pending = proxy.call('loadModelFromUrl', [MODEL, {}], (event) => events.push(event), [], { operationId: 7 });
  await settle();
  reply({ type: 'remote-fetch-cancel', id: 1, operationId: 7, handle });
  assert.deepEqual(events, []);
  proxy.cancelRemoteFetch(7);
  assert.equal(handle.view[0], 2);
  reply({ type: 'result', id: 1, value: 1 });
  await pending;
});

test('handles and cancelled operations are dropped when their call settles', async (t) => {
  const handle = newHandle(2);
  const { proxy, reply } = createProxy(t, [handle]);
  const ok = proxy.call('loadModelFromUrl', [MODEL, {}], null, [], { operationId: 7 });
  await settle();
  reply({ type: 'remote-fetch-cancel', id: 1, operationId: 7, handle });
  proxy.cancelRemoteFetch(7);
  assert.equal(proxy._remoteFetchHandles.size, 1);
  assert.equal(proxy._remoteFetchCancelled.size, 1);
  reply({ type: 'result', id: 1, value: 1 });
  await ok;
  assert.equal(proxy._remoteFetchHandles.size, 0);
  assert.equal(proxy._remoteFetchCancelled.size, 0);

  const failed = proxy.call('loadModelFromUrl', [MODEL, {}], null, [], { operationId: 9 });
  const failure = assert.rejects(failed, /boom/);
  await settle();
  reply({ type: 'remote-fetch-cancel', id: 2, operationId: 9, handle: newHandle(3) });
  reply({ type: 'error', id: 2, message: 'boom' });
  await failure;
  assert.equal(proxy._remoteFetchHandles.size, 0);
});

test('a malformed handle is acknowledged but never stored', async (t) => {
  const { proxy, posted, reply } = createProxy(t);
  const pending = proxy.call('loadModelFromUrl', [MODEL, {}], null, [], { operationId: 7 });
  await settle();
  reply({ type: 'remote-fetch-cancel', id: 1, operationId: 7, handle: { view: [0], token: 1 } });
  assert.equal(acks(posted).length, 1);
  assert.equal(proxy._remoteFetchHandles.size, 0);
  reply({ type: 'result', id: 1, value: 1 });
  await pending;
});

test('the facade raises the cancel word before it posts the worker cancel', () => {
  const order = [];
  const bridge = createWorkerBridge();
  bridge._sendWorkerCancel({
    cancelRemoteFetch: (operationId) => order.push(['word', operationId]),
    call: (method, args, onEvent, transfers, meta) => {
      order.push([method, meta.operationId]);
      return Promise.resolve();
    },
  }, { id: 11 });
  assert.deepEqual(order, [['word', 11], ['cancel', 11]]);

  const legacy = [];
  bridge._sendWorkerCancel({ call: () => { legacy.push('cancel'); return Promise.resolve(); } }, { id: 12 });
  assert.deepEqual(legacy, ['cancel'], 'a proxy without the hook still gets the message');
});

test('the capability is a static flag and an instance probe that follows the worker handshake', () => {
  assert.equal(LlamaWebGpuBridge.supportsRemoteFetchAbort, true);
  assert.equal(new LlamaWebGpuBridge({ disableWorker: true }).supportsRemoteFetchAbort(), true);
  const bridge = createWorkerBridge({ _workerProxy: { _supportsRemoteFetchAbort: false } });
  assert.equal(bridge.supportsRemoteFetchAbort(), false);
  bridge._workerProxy._supportsRemoteFetchAbort = true;
  assert.equal(bridge.supportsRemoteFetchAbort(), true);
});

test('cancelRemoteFetch raises the word to the token, never lowers it, and rejects malformed handles', () => {
  const handle = newHandle(5);
  assert.equal(LlamaWebGpuBridge.cancelRemoteFetch(handle), true);
  assert.equal(handle.view[0], 5);
  assert.equal(LlamaWebGpuBridge.cancelRemoteFetch({ view: handle.view, token: 3 }), true);
  assert.equal(handle.view[0], 5, 'a stale cancel leaves the word alone');
  assert.equal(LlamaWebGpuBridge.cancelRemoteFetch({ view: handle.view, token: 9 }), true);
  assert.equal(handle.view[0], 9);
  for (const malformed of [
    null, undefined, {}, { view: handle.view }, { token: 2 }, { view: [0], token: 2 },
    { view: new Int32Array(0), token: 2 }, { view: handle.view, token: 0 },
    { view: handle.view, token: -1 }, { view: handle.view, token: 1.5 }, { view: handle.view, token: '2' },
  ]) {
    assert.equal(LlamaWebGpuBridge.cancelRemoteFetch(malformed), false);
  }
  assert.equal(handle.view[0], 9);
});

// The bridge-owned worker host: the load must not enter the native call before the facade acknowledged the handle.
async function hostLoad(t, { facadeFlag, failPost = false }) {
  const replies = [];
  const scope = {
    postMessage(message) {
      if (failPost && message.type === 'remote-fetch-cancel') throw new DOMException('no clone', 'DataCloneError');
      replies.push(message);
    },
  };
  stubGlobals(t, { WorkerGlobalScope: class { static [Symbol.hasInstance](value) { return value === globalThis; } }, self: scope });
  const core = createStubCore();
  const calls = [];
  const ccall = core.ccall.bind(core);
  let token = 0;
  t.mock.method(core, 'ccall', (name, result, types, args, ...rest) => {
    if (name === 'llamadart_webgpu_supports_pthreads') return 1;
    if (name === 'llamadart_webgpu_pthread_pool_size') return 4;
    if (name === 'llamadart_webgpu_probe' || name === 'llamadart_webgpu_free_model') return 0;
    if (name === 'llamadart_webgpu_backends_json') return '[]';
    if (name === BEGIN) {
      core.llamadartRemoteFetchCancelHandle = newHandle(++token);
      return token;
    }
    if (name === FETCH) { calls.push(FETCH); return 0; }
    return ccall(name, result, types, args, ...rest);
  });
  t.mock.method(
    (await import('../../js/src/runtime.ts')).LlamaWebGpuBridgeRuntime.prototype,
    '_resolveRemoteFetchUrl',
    async (url) => ({ resolvedUrl: url, sizeBytes: 3 }),
  );
  installBridgeWorkerHost();
  const send = (data) => scope.onmessage({ data });
  await send({
    type: 'init',
    config: { coreModuleFactory: async () => core },
    ...(facadeFlag ? { supportsRemoteFetchAbort: true } : {}),
  });
  const options = { nGpuLayers: 0, useCache: false, forceRemoteFetchBackend: true, modelBytesHint: 3 };
  const load = send({ type: 'call', id: 1, method: 'loadModelFromUrl', operationId: 4, args: [MODEL, options] });
  return { replies, calls, send, load, core };
}

test('the worker host posts the handle and holds the native load until the facade acknowledges it', async (t) => {
  const { replies, calls, send, load } = await hostLoad(t, { facadeFlag: true });
  assert.equal(replies.find(({ type }) => type === 'ready').supportsRemoteFetchAbort, true);
  while (!replies.some(({ type }) => type === 'remote-fetch-cancel')) {
    await new Promise((resolve) => setTimeout(resolve, 1));
  }
  const handleMessage = replies.find(({ type }) => type === 'remote-fetch-cancel');
  assert.equal(handleMessage.id, 1);
  assert.equal(handleMessage.operationId, 4);
  assert.equal(handleMessage.handle.token, 1);
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.deepEqual(calls, [], 'no native call before the ack');
  await send({ type: 'remote-fetch-ack', id: 2 });
  await new Promise((resolve) => setTimeout(resolve, 5));
  assert.deepEqual(calls, [], 'an ack for another call is ignored');
  await send({ type: 'remote-fetch-ack', id: 1 });
  await load;
  assert.deepEqual(calls, [FETCH]);
  assert.equal(replies.find(({ id, type }) => id === 1 && type === 'result')?.type, 'result');
  await send({ type: 'call', id: 9, method: 'dispose' });
});

test('an old facade that sent no flag is never asked to acknowledge and the load runs unarmed', async (t) => {
  const { replies, calls, load, send } = await hostLoad(t, { facadeFlag: false });
  await load;
  assert.deepEqual(calls, [FETCH]);
  assert.ok(!replies.some(({ type }) => type === 'remote-fetch-cancel'));
  await send({ type: 'call', id: 9, method: 'dispose' });
});

test('a handle the page cannot clone leaves the load unarmed instead of failing it', async (t) => {
  const { replies, calls, load, send } = await hostLoad(t, { facadeFlag: true, failPost: true });
  await load;
  assert.deepEqual(calls, [FETCH]);
  assert.equal(replies.find(({ id, type }) => id === 1 && type !== 'event')?.type, 'result');
  await send({ type: 'call', id: 9, method: 'dispose' });
});
