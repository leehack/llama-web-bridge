import assert from 'node:assert/strict';
import test from 'node:test';
import { setImmediate } from 'node:timers/promises';

import { LlamaWebGpuBridge } from '../../js/src/llama_webgpu_bridge.js';
import { installBridgeWorkerHost } from '../../js/src/worker_host.ts';
import { createDirectBridge, createWorkerBridge } from './bridge_operation_queue_fixtures.mjs';

const contextExport = 'llamadart_webgpu_state_context_json';
const identity = (contextSize) => ({
  runtimeBuild: 'fixture-build', sessionFormatVersion: 11, contextSize,
  typeK: 'f16', typeV: 'f16', flashAttn: 'auto', nSeqMax: 1, kvUnified: true,
  swaFull: false, ropeFreqBase: 0, ropeFreqScale: Math.fround(0.1),
});

function directBridge(t, read) {
  const { bridge, core } = createDirectBridge();
  const ccall = core.ccall;
  core[`_${contextExport}`] = () => {};
  core.ccall = (method, ...args) => {
    if (method === contextExport) {
      assert.deepEqual(args, ['string', [], []]);
      return read();
    }
    return ccall(method, ...args);
  };
  t.after(() => bridge.dispose());
  return bridge;
}

test('direct state identity reads the core on every call', async (t) => {
  const read = t.mock.fn(() => JSON.stringify(identity(128)));
  const bridge = directBridge(t, read);
  const first = await bridge.getStateIdentity();
  const second = await bridge.getStateIdentity();
  assert.deepEqual(first, identity(128));
  assert.deepEqual(second, first);
  assert.notEqual(second, first);
  assert.equal(read.mock.callCount(), 2);
});

test('state identity settles after an active completion', async (t) => {
  const entered = Promise.withResolvers();
  const unblock = Promise.withResolvers();
  const read = t.mock.fn(() => JSON.stringify(identity(128)));
  const bridge = directBridge(t, read);
  assert.equal(typeof bridge.getStateIdentity, 'function');
  bridge._createCompletionUnlocked = async () => {
    entered.resolve();
    await unblock.promise;
    return 'done';
  };
  const completion = bridge.createCompletion('prompt');
  await entered.promise;
  const pending = bridge.getStateIdentity();
  try {
    await setImmediate();
    assert.equal(read.mock.callCount(), 0);
  } finally {
    unblock.resolve();
    await completion;
    await pending;
  }
  assert.deepEqual(await pending, identity(128));
});

test('state identity rejects malformed JSON and invalid fields', async (t) => {
  let response = 'not json';
  const bridge = directBridge(t, () => response);
  await assert.rejects(bridge.getStateIdentity(), SyntaxError);
  for (const [field, value] of Object.entries({
    runtimeBuild: 1, sessionFormatVersion: 0, contextSize: -1, typeK: false,
    typeV: null, flashAttn: 'bogus', nSeqMax: '1', kvUnified: 1, swaFull: 0,
    ropeFreqBase: '0.1', ropeFreqScale: null,
  })) {
    response = JSON.stringify({ ...identity(128), [field]: value });
    await assert.rejects(bridge.getStateIdentity(), /Invalid state identity/, field);
  }
});

test('worker facade reads every state identity from the worker', async (t) => {
  const replies = [identity(128), identity(256), null, new Error('identity read failed')];
  const call = t.mock.fn(async () => {
    const reply = replies.shift();
    if (reply instanceof Error) throw reply;
    return reply;
  });
  const bridge = createWorkerBridge({ _callWorker: call });
  assert.deepEqual(await bridge.getStateIdentity(), identity(128));
  assert.deepEqual(await bridge.getStateIdentity(), identity(256));
  assert.equal(await bridge.getStateIdentity(), null);
  await assert.rejects(bridge.getStateIdentity(), /identity read failed/);
  assert.deepEqual(call.mock.calls.map(({ arguments: args }) => args),
    Array.from({ length: 4 }, () => ['getStateIdentity', []]));
});

test('worker state identity waits for the missing model to reload', async (t) => {
  const modelUrl = 'model.gguf';
  const modelOptions = { nCtx: 256, nGpuLayers: 0 };
  const expected = identity(256);
  let modelLoaded = false;
  const call = t.mock.fn(async (method) => {
    if (method === 'loadModelFromUrl') {
      await setImmediate();
      modelLoaded = true;
      return 1;
    }
    assert.equal(method, 'getStateIdentity');
    assert.ok(modelLoaded, 'the worker has no model when asked for its state identity');
    return expected;
  });
  const bridge = createWorkerBridge({
    _workerModelMissing: true,
    _loadedModelUrl: modelUrl,
    _loadedModelOptions: modelOptions,
    _loadedMmProjUrl: null,
    _callWorker: call,
  });

  assert.deepEqual(await bridge.getStateIdentity(), expected);
  assert.deepEqual(await bridge.getStateIdentity(), expected);
  assert.deepEqual(call.mock.calls.map(({ arguments: args }) => args), [
    ['loadModelFromUrl', [modelUrl, modelOptions]],
    ['getStateIdentity', []],
    ['getStateIdentity', []],
  ]);
});

test('worker host returns a state identity as a generic response', async (t) => {
  const previousSelf = globalThis.self;
  const replies = [];
  const host = { postMessage: (message) => replies.push(structuredClone(message)) };
  globalThis.self = host;
  t.after(() => {
    if (previousSelf === undefined) delete globalThis.self;
    else globalThis.self = previousSelf;
  });
  const result = identity(128);
  t.mock.method(LlamaWebGpuBridge.prototype, 'getStateIdentity', async () => result);
  installBridgeWorkerHost();
  await host.onmessage({ data: { type: 'init' } });
  await host.onmessage({ data: { type: 'call', id: 1, method: 'getStateIdentity', args: [] } });
  assert.deepEqual(replies.at(-1), { type: 'result', id: 1, value: result });
  await host.onmessage({ data: { type: 'call', id: 2, method: 'dispose', args: [] } });
});
