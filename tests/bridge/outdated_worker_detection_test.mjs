import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  EmbeddingError,
  LlamaWebGpuBridge,
  RerankingError,
} from '../../js/llama_webgpu_bridge.js';
import {
  settleQuietly,
  withStubWorkerEnvironment,
  workerDriver,
} from './bridge_operation_queue_fixtures.mjs';

const makeBridge = (config = {}) => new LlamaWebGpuBridge({
  workerUrl: 'https://example.invalid/v0.1.999/llama_webgpu_bridge_worker.js',
  ...config,
});

test('minified worker advertises methods and returns typed WORKER_METHOD_UNSUPPORTED', async (t) => {
  const posted = [];
  const prevSelf = globalThis.self;
  const prevInstalled = globalThis[Symbol.for('llamadart.bridgeWorkerHostInstalled')];
  const workerSelf = {
    postMessage: (msg) => posted.push(msg),
    location: { href: 'https://example.test/llama_webgpu_bridge_worker.js?__llamadartBridgeWorker=1' },
  };
  Object.defineProperty(globalThis, 'self', { configurable: true, value: workerSelf });
  t.after(() => {
    if (prevSelf !== undefined) Object.defineProperty(globalThis, 'self', { configurable: true, value: prevSelf });
    else delete globalThis.self;
    if (prevInstalled !== undefined) workerSelf[Symbol.for('llamadart.bridgeWorkerHostInstalled')] = prevInstalled;
  });

  await import(`../../js/llama_webgpu_bridge_worker.js?t=${Date.now()}`);
  await workerSelf.onmessage({ data: { type: 'init', config: {} } });
  const ready = posted.find((m) => m.type === 'ready');
  assert.ok(ready, 'minified worker posted ready');
  assert.ok(Array.isArray(ready.methods), 'ready must include methods list');
  for (const name of [
    'getRerankingCapabilities',
    'createRerankingContext',
    'rerank',
    'getEmbeddingCapabilities',
    'tokenize',
    'applyChatTemplate',
    'dispose',
  ]) {
    assert.ok(ready.methods.includes(name), `missing method ${name}`);
  }
  assert.equal(ready.methods.includes('constructor'), false);
  assert.equal(ready.methods.some((name) => name.startsWith('_')), false);

  posted.length = 0;
  await workerSelf.onmessage({
    data: { type: 'call', id: 9, method: 'futureMethodNotInWorker', args: [] },
  });
  const reply = posted.find((m) => m.id === 9 && m.type === 'error');
  assert.equal(reply?.errorCode, 'WORKER_METHOD_UNSUPPORTED');
  assert.equal(reply?.unsupportedMethod, 'futureMethodNotInWorker');
  assert.match(String(reply?.message ?? ''), /futureMethodNotInWorker is not a function/);
  assert.equal(String(reply?.message ?? '').endsWith(' is not a function'), false);
  assert.doesNotMatch(String(reply?.message ?? '').toLowerCase(), /bridge worker/);

  posted.length = 0;
  await workerSelf.onmessage({
    data: { type: 'call', id: 10, method: '_internalSecret', args: [] },
  });
  const internalReply = posted.find((m) => m.id === 10 && m.type === 'error');
  assert.equal(internalReply?.errorCode, 'WORKER_METHOD_UNSUPPORTED');
});

test('proxy rejects absent methods from ready handshake without posting to worker and preserves worker', async () => {
  await withStubWorkerEnvironment(async ({ workers }) => {
    const bridge = makeBridge();
    bridge._disableWorkerFallback = () => assert.fail('unsupported method must not fall back');
    bridge._restoreWorkerModelIfMissing = async () => {};
    const proxy = bridge._workerProxy;
    const driver = workerDriver(proxy, workers[0]);
    driver.ready({ bridgeVersion: 'v0.1.114', methods: ['tokenize', 'applyChatTemplate', 'dispose'] });

    const assertNoWorkerCall = async (fn, check) => {
      const pending = settleQuietly(fn());
      await driver.settle();
      const posted = workers[0].posted.filter((m) => m.type === 'call');
      if (posted.length > 0) {
        driver.error(posted.at(-1).id, 'unexpected call to worker');
      }
      await assert.rejects(pending, check);
    };

    await assertNoWorkerCall(
      () => bridge.getRerankingCapabilities(),
      (e) => e instanceof RerankingError && e.code === 'RERANKING_CAPABILITY_UNAVAILABLE' && /v0\.1\.114/.test(e.message),
    );
    await assertNoWorkerCall(
      () => bridge.createRerankingContext(),
      (e) => e instanceof RerankingError && e.code === 'RERANKING_CAPABILITY_UNAVAILABLE',
    );
    await assertNoWorkerCall(
      () => bridge.rerank('q', ['d']),
      (e) => e instanceof RerankingError && e.code === 'RERANKING_CAPABILITY_UNAVAILABLE',
    );
    await assertNoWorkerCall(
      () => bridge.getEmbeddingCapabilities(),
      (e) => e instanceof EmbeddingError && e.code === 'EMBEDDING_CAPABILITY_UNAVAILABLE' && /v0\.1\.114/.test(e.message),
    );
    await assertNoWorkerCall(
      () => bridge.getStateIdentity(),
      (e) => e?.code === 'WORKER_METHOD_UNSUPPORTED'
        && e.unsupportedMethod === 'getStateIdentity'
        && /getStateIdentity is not a function/.test(e.message)
        && !e.message.endsWith(' is not a function')
        && !/bridge worker/i.test(e.message),
    );
    assert.deepEqual(
      workers[0].posted.filter((m) => m.type === 'call').map((m) => m.method),
      [],
    );
    assert.equal(bridge._workerProxy, proxy);

    const disposal = bridge.dispose();
    await driver.settle();
    driver.reply(driver.calls('dispose')[0].id);
    await disposal;
  });
});

test('minified bridge detects legacy minified and unminified missing-method errors from workers without methods list', async () => {
  const legacyMessages = [
    'e[c] is not a function',
    'a[b] is not a function',
    "e[c] is not a function. (In 'e[c](...m||[])', 'e[c]' is undefined)",
    'bridge[method] is not a function',
    "bridge[method] is not a function. (In 'bridge[method](...(args || []))', 'bridge[method]' is undefined)",
  ];
  for (const rawMessage of legacyMessages) {
    await withStubWorkerEnvironment(async ({ workers }) => {
      const bridge = new LlamaWebGpuBridge({
        workerUrl: 'https://example.invalid/v0.1.114/llama_webgpu_bridge_worker.js',
      });
      bridge._disableWorkerFallback = () => assert.fail(`${rawMessage} must not fall back`);
      bridge._restoreWorkerModelIfMissing = async () => {};
      const proxy = bridge._workerProxy;
      const driver = workerDriver(proxy, workers[0]);
      driver.ready({ supportsRemoteFetchAbort: true });

      const capPending = settleQuietly(bridge.getRerankingCapabilities());
      await driver.settle();
      driver.error(driver.calls('getRerankingCapabilities').at(-1).id, rawMessage);
      await assert.rejects(
        capPending,
        (e) => e instanceof RerankingError && e.code === 'RERANKING_CAPABILITY_UNAVAILABLE',
        rawMessage,
      );

      const embPending = settleQuietly(bridge.getEmbeddingCapabilities());
      await driver.settle();
      driver.error(driver.calls('getEmbeddingCapabilities').at(-1).id, rawMessage);
      await assert.rejects(
        embPending,
        (e) => e instanceof EmbeddingError && e.code === 'EMBEDDING_CAPABILITY_UNAVAILABLE',
        rawMessage,
      );

      assert.equal(bridge._workerProxy, proxy);
      const disposal = bridge.dispose();
      await driver.settle();
      driver.reply(driver.calls('dispose')[0].id);
      await disposal;
    });
  }
});

test('unrelated is-not-a-function errors and typed errors are not misclassified as missing worker methods', async () => {
  const unrelated = [
    'this._rerankingCore is not a function',
    'foo.bar is not a function',
    'cb is not a function',
    'arr[0] is not a function',
  ];
  for (const rawMessage of unrelated) {
    await withStubWorkerEnvironment(async ({ workers }) => {
      const bridge = makeBridge();
      bridge._disableWorkerFallback = () => assert.fail('must not fall back');
      bridge._restoreWorkerModelIfMissing = async () => {};
      const driver = workerDriver(bridge._workerProxy, workers[0]);
      driver.ready({ supportsRemoteFetchAbort: true });

      const pending = settleQuietly(bridge.getRerankingCapabilities());
      await driver.settle();
      driver.error(driver.calls('getRerankingCapabilities').at(-1).id, rawMessage);
      await assert.rejects(
        pending,
        (e) => !(e instanceof RerankingError) && e.code !== 'WORKER_METHOD_UNSUPPORTED' && e.message === rawMessage,
        rawMessage,
      );

      const disposal = bridge.dispose();
      await driver.settle();
      driver.reply(driver.calls('dispose')[0].id);
      await disposal;
    });
  }

  await withStubWorkerEnvironment(async ({ workers }) => {
    const bridge = makeBridge();
    bridge._disableWorkerFallback = () => assert.fail('must not fall back');
    bridge._restoreWorkerModelIfMissing = async () => {};
    const driver = workerDriver(bridge._workerProxy, workers[0]);
    driver.ready({ supportsRemoteFetchAbort: true });

    const pending = settleQuietly(bridge.getRerankingCapabilities());
    await driver.settle();
    const [req] = driver.calls('getRerankingCapabilities');
    bridge._workerProxy._worker.onmessage({
      data: { type: 'error', id: req.id, message: 'e[c] is not a function', rerankingErrorCode: 'RERANKING_FAILED' },
    });
    await assert.rejects(
      pending,
      (e) => e instanceof RerankingError && e.code === 'RERANKING_FAILED',
    );

    const disposal = bridge.dispose();
    await driver.settle();
    driver.reply(driver.calls('dispose')[0].id);
    await disposal;
  });
});

test('workers that advertise methods do not trigger legacy missing-method detection in proxy or bridge', async () => {
  await withStubWorkerEnvironment(async ({ workers }) => {
    const bridge = makeBridge();
    bridge._disableWorkerFallback = () => assert.fail('must not fall back');
    bridge._restoreWorkerModelIfMissing = async () => {};
    const driver = workerDriver(bridge._workerProxy, workers[0]);
    driver.ready({
      bridgeVersion: 'v0.1.999',
      methods: ['tokenize', 'getRerankingCapabilities', 'getEmbeddingCapabilities', 'dispose'],
    });

    const tokPending = settleQuietly(bridge.tokenize('hi', false));
    await driver.settle();
    driver.error(driver.calls('tokenize').at(-1).id, 'e[c] is not a function');
    await assert.rejects(
      tokPending,
      (e) => !(e instanceof RerankingError) && !(e instanceof EmbeddingError) && e.code === undefined && e.message === 'e[c] is not a function',
    );

    const rerankPending = settleQuietly(bridge.getRerankingCapabilities());
    await driver.settle();
    driver.error(driver.calls('getRerankingCapabilities').at(-1).id, 'e[c] is not a function');
    await assert.rejects(
      rerankPending,
      (e) => !(e instanceof RerankingError) && e.code === undefined && e.message === 'e[c] is not a function',
    );

    const embedPending = settleQuietly(bridge.getEmbeddingCapabilities());
    await driver.settle();
    driver.error(driver.calls('getEmbeddingCapabilities').at(-1).id, 'e[c] is not a function');
    await assert.rejects(
      embedPending,
      (e) => !(e instanceof EmbeddingError) && e.code === undefined && e.message === 'e[c] is not a function',
    );

    const disposal = bridge.dispose();
    await driver.settle();
    driver.reply(driver.calls('dispose')[0].id);
    await disposal;
  });
});
