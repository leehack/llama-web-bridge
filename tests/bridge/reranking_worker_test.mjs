import assert from 'node:assert/strict';
import { test } from 'node:test';
import { enableBridgeWorkerHost, LlamaWebGpuBridge, RerankingError } from '../../js/src/llama_webgpu_bridge.js';
import { createRealWorkerBridge, createWorkerBridge, settleQuietly,
  withStubWorkerEnvironment, workerDriver } from './bridge_operation_queue_fixtures.mjs';

test('a replaced worker reloads the explicit RANK context option', async () => {
  const reloads = [];
  const bridge = createWorkerBridge({
    async _restoreWorkerModelIfMissing() { reloads.push(this._loadedModelOptions.rerankingContext); },
    async _callWorker(method) {
      if (method === 'createRerankingContext') return;
      assert.equal(method, 'rerank');
      return { scores: [[1]], classifierLabels: [null] };
    },
  });
  await bridge.createRerankingContext();
  assert.deepEqual(await bridge.rerank('q', ['d']), { scores: [[1]], classifierLabels: [null] });
  assert.deepEqual(reloads, [undefined, true]);
});

test('an older worker reports the typed capability error', async () => {
  const bridge = createWorkerBridge({
    async _restoreWorkerModelIfMissing() {},
    async _callWorker() { throw new TypeError('bridge[method] is not a function'); },
  });
  await assert.rejects(bridge.getRerankingCapabilities(), { code: 'RERANKING_CAPABILITY_UNAVAILABLE' });
});

test('worker progress extends the deadline and overflow preserves typed details', async t => {
  await withStubWorkerEnvironment(async ({ workers }) => {
    const bridge = createRealWorkerBridge({ workerRequestTimeoutMs: 5000 });
    const proxy = bridge._workerProxy;
    const driver = workerDriver(proxy, workers[0]);
    driver.ready();
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const pending = settleQuietly(bridge.rerank('q', ['d', 'overflow']));
    for (let i = 0; i < 20 && !driver.calls('rerank').length; i++) await Promise.resolve();
    const [call] = driver.calls('rerank');
    assert.ok(call, 'the worker received the rerank request');
    t.mock.timers.tick(4000);
    proxy._worker.onmessage({ data: { type: 'event', id: call.id, event: 'progress', payload: { completed: 1 } } });
    t.mock.timers.tick(4000);
    proxy._worker.onmessage({ data: {
      type: 'error', id: call.id, message: 'pair too long',
      rerankingErrorCode: 'RERANKING_INPUT_TOO_LARGE',
      rerankingInputSize: { index: 1, tokenCount: 65, maxInputTokens: 64 },
    } });
    await assert.rejects(pending, error => error instanceof RerankingError &&
      error.code === 'RERANKING_INPUT_TOO_LARGE' && error.index === 1 &&
      error.tokenCount === 65 && error.maxInputTokens === 64);
    const disposal = proxy.dispose();
    for (let i = 0; i < 20 && !driver.calls('dispose').length; i++) await Promise.resolve();
    driver.reply(driver.calls('dispose')[0].id);
    await disposal;
  });
});

test('worker cancellation retires the active rerank and leaves its queued successor usable', async () => {
  const calls = [];
  let release;
  const score = { scores: [[1]], classifierLabels: [null] };
  const bridge = createWorkerBridge({
    async _restoreWorkerModelIfMissing() {},
    async _callWorker(method, args) {
      calls.push(method === 'rerank' ? args[1][0] : method);
      if (method === 'cancel') return;
      if (args[1][0] === 'queued') return score;
      return new Promise(resolve => { release = resolve; });
    },
  });
  const active = settleQuietly(bridge.rerank('q', ['active']));
  await new Promise(resolve => setTimeout(resolve, 0));
  const queued = bridge.rerank('q', ['queued']);
  bridge.cancel();
  assert.deepEqual(calls, ['active', 'cancel']);
  release(score);
  await assert.rejects(active, { name: 'AbortError' });
  assert.deepEqual(await queued, score);
  assert.deepEqual(calls, ['active', 'cancel', 'queued']);
});

test('the worker host posts rerank progress and a typed overflow', async t => {
  const posted = [];
  const self = { postMessage: value => posted.push(value) };
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'self');
  Object.defineProperty(globalThis, 'self', { configurable: true, value: self });
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, 'self', previous);
    else delete globalThis.self;
  });
  t.mock.method(LlamaWebGpuBridge.prototype, 'rerank', async (_query, docs, progress) => {
    if (docs.length === 2) throw new RerankingError('RERANKING_INPUT_TOO_LARGE', 'pair too long',
      { index: 1, tokenCount: 65, maxInputTokens: 64 });
    progress?.({ completed: 1, total: 1 });
    return { scores: [[1]], classifierLabels: [null] };
  });

  enableBridgeWorkerHost();
  await self.onmessage({ data: { type: 'init', config: {} } });
  for (const [id, docs] of [[1, ['d']], [2, ['d', 'overflow']]]) {
    await self.onmessage({ data: { type: 'call', id, method: 'rerank', args: ['q', docs] } });
  }
  assert.deepEqual(posted.filter(message => message.type === 'event'), [
    { type: 'event', id: 1, event: 'progress', payload: { completed: 1, total: 1 } },
  ]);
  const overflow = posted.find(message => message.type === 'error' && message.id === 2);
  assert.equal(overflow?.rerankingErrorCode, 'RERANKING_INPUT_TOO_LARGE');
  assert.deepEqual(overflow?.rerankingInputSize, { index: 1, tokenCount: 65, maxInputTokens: 64 });
});

test('an unusable worker reloads the RANK model before retrying on the main thread', async () => {
  const events = [];
  const score = { scores: [[1]], classifierLabels: [null] };
  const error = new Error('Worker request timeout (rerank, 5000ms)');
  const bridge = createWorkerBridge({
    _loadedModelOptions: { nGpuLayers: 0, rerankingContext: true },
    async _restoreWorkerModelIfMissing() { events.push('worker restore'); },
    async _callWorker() { throw error; },
    _disableWorkerFallback(reason) {
      assert.equal(reason, error);
      this._workerProxy = null;
      events.push('disable worker');
    },
    async _waitForWorkerDisposal() { events.push('dispose worker'); },
    async _ensureRuntimeReadyAfterWorkerFallback(_options, reason) {
      assert.equal(reason, error);
      assert.equal(this._loadedModelOptions.rerankingContext, true);
      events.push('main-thread reload');
      this._runtime = { async rerank() { events.push('main-thread rerank'); return score; } };
    },
  });
  assert.deepEqual(await bridge.rerank('q', ['d']), score);
  assert.deepEqual(events, ['worker restore', 'disable worker', 'dispose worker', 'main-thread reload', 'main-thread rerank']);
});

test('a typed reranking refusal keeps the current worker', async () => {
  const refusal = new RerankingError('RERANKING_UNSUPPORTED', 'WebGPU reranking is disabled.');
  const bridge = createWorkerBridge({
    async _restoreWorkerModelIfMissing() {},
    async _callWorker() { throw refusal; },
    _disableWorkerFallback() { assert.fail('typed refusal must not trigger worker fallback'); },
  });
  await assert.rejects(bridge.rerank('q', ['d']), error => error === refusal);
});
