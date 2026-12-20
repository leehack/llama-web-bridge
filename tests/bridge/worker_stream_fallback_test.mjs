import assert from 'node:assert/strict';
import test from 'node:test';

import {
  MODEL_STATE,
  api,
  createBridge,
  createProxy,
  createRuntime,
  healthyImpl,
  outcome,
} from './core_retirement_fixtures.mjs';

const parts = [{ type: 'image', bytes: new Uint8Array(1) }];

function streamToken(onEvent, pieceText) {
  onEvent({ type: 'event', event: 'token', payload: { pieceText } });
}

function createFailingCompletion(t, {
  failure = 'crash', emitToken = true, logprobs = false, nGpuLayers = 99, load = async () => {},
  createReplacement = () => createProxy('replacement', healthyImpl),
} = {}) {
  const error = new Error(failure === 'retired' ? 'Aborted()' : `Worker ${failure}`);
  if (failure === 'crash') error.llamadartWorkerCrash = true;
  if (failure === 'timeout') error.llamadartWorkerTimeout = true;

  const worker = createProxy('original', healthyImpl);
  worker.hasModel = true;
  worker._supportsTokenLogprobs = logprobs;
  t.mock.method(worker, 'call', async (method, args, onEvent) => {
    if (method === 'getCompletionCapabilities') return { value: { topLogprobs: logprobs } };
    if (method !== 'createCompletion') return healthyImpl(method, args, worker);
    if (emitToken) streamToken(onEvent, 'a');
    if (logprobs) {
      onEvent({
        event: 'token-logprobs',
        payload: { entries: [{ sampled: { token: 42, bytes: [97], logprob: -1 }, top: [] }] },
      });
    }
    if (failure === 'retired') worker.coreRetired = true;
    throw error;
  });
  const disposal = t.mock.method(worker, 'dispose', async () => {
    await new Promise((resolve) => setImmediate(resolve));
    worker.disposeCalls += 1;
  });

  const directCompletion = t.mock.fn(async function (_prompt, options) {
    if (!(this._modelBytes > 0)) throw new Error('No model loaded. Call loadModelFromUrl first.');
    options.onToken?.('a');
    options.onToken?.('b');
    return 'ab';
  });
  const replacementCompletion = t.mock.fn((onEvent) => {
    streamToken(onEvent, 'a');
    streamToken(onEvent, 'b');
    return { value: 'ab', state: MODEL_STATE };
  });
  const runtimeLoads = t.mock.fn(load);
  const runtimes = [];
  const { bridge, created, warnings } = createBridge({
    proxy: worker,
    nextProxy() {
      const replacement = createReplacement();
      const call = replacement.call.bind(replacement);
      replacement.call = async (method, args, onEvent) => {
        if (method !== 'createCompletion') return call(method, args);
        if (!replacement.hasModel) return call(method, args);
        return replacementCompletion(onEvent);
      };
      return replacement;
    },
    overrides: {
      _loadedModelUrl: 'model.gguf',
      _loadedModelOptions: { nGpuLayers },
      _loadedMmProjUrl: 'mmproj.gguf',
      _multimodalWorkerCpuMode: true,
      _createRuntime: () => {
        const runtime = createRuntime({
          createCompletion: directCompletion,
          async loadModelFromUrl(url, options) {
            assert.equal(worker.disposeCalls, 1, 'reload must wait for worker disposal');
            await runtimeLoads(options, url);
            runtime._modelBytes = 1;
            return 1;
          },
          loadMultimodalProjector: t.mock.fn(async () => {}),
          dispose: t.mock.fn(async () => { runtime._modelBytes = 0; }),
        });
        runtimes.push(runtime);
        return runtime;
      },
    },
  });
  t.after(() => bridge.dispose());
  return {
    bridge, created, worker, error, disposal, directCompletion, replacementCompletion,
    runtimeLoads, runtimes, warnings,
  };
}

for (const [label, failure, media, nGpuLayers] of [
  ['text worker crash', 'crash', false, 99],
  ['text worker timeout', 'timeout', false, 99],
  ['multimodal worker crash', 'crash', true, 99],
  ['CPU multimodal worker crash', 'crash', true, 0],
  ['multimodal core retirement', 'retired', true, 99],
]) {
  test(`${label} after streamed text rejects without replaying`, async (t) => {
    const { bridge, worker, created, error, disposal, directCompletion, replacementCompletion, runtimes } =
      createFailingCompletion(t, { failure, nGpuLayers });
    const tokens = [];
    const result = await outcome(bridge.createCompletion('prompt', {
      parts: media ? parts : undefined,
      onToken: (piece) => tokens.push(piece),
    }));

    assert.deepEqual(tokens, ['a']);
    assert.equal(result.error, error);
    assert.equal(directCompletion.mock.callCount(), 0);
    assert.equal(replacementCompletion.mock.callCount(), 0);
    assert.equal(disposal.mock.callCount(), 1);
    assert.equal(worker.disposeCalls, 1, 'waits for worker disposal before rejecting');
    if (failure === 'retired') {
      assert.equal(error.llamadartCoreRetired, true);
      assert.equal(created.length, 1);
      assert.equal(bridge._workerProxy, created[0]);
      assert.equal(created[0].hasModel, false);
    } else if (media && nGpuLayers === 0) {
      assert.equal(created.length, 1);
      assert.equal(bridge._workerProxy, created[0]);
      assert.equal(created[0].hasModel, true);
    } else {
      assert.equal(bridge._workerProxy, null);
      assert.equal(created.length, 0);
      if (media) assert.equal(runtimes[0].loadMultimodalProjector.mock.callCount(), 1);
    }
  });
}

test('worker crash before the first token falls back and streams the retry', async (t) => {
  const { bridge, worker, directCompletion } =
    createFailingCompletion(t, { failure: 'crash', emitToken: false });
  const tokens = [];
  const text = await bridge.createCompletion('prompt', { onToken: (piece) => tokens.push(piece) });
  assert.equal(text, 'ab');
  assert.deepEqual(tokens, ['a', 'b']);
  assert.equal(directCompletion.mock.callCount(), 1);
  assert.equal(bridge._workerProxy, null);
  assert.equal(worker.disposeCalls, 1);
});

test('worker crash after a token event without a callback still falls back', async (t) => {
  const { bridge, directCompletion } = createFailingCompletion(t, { failure: 'crash' });
  assert.equal(await bridge.createCompletion('prompt'), 'ab');
  assert.equal(directCompletion.mock.callCount(), 1);
});

for (const failEager of [false, true]) {
  test(`CPU multimodal recovery keeps only a worker model ${failEager ? 'after retry' : 'after eager recovery'}`, async (t) => {
    let workerStarts = 0;
    const { bridge, error, created, runtimeLoads, runtimes } = createFailingCompletion(t, {
      nGpuLayers: 0,
      createReplacement() {
        if (++workerStarts === 1 && failEager) throw new Error('worker could not start');
        return createProxy('replacement', healthyImpl);
      },
    });
    await assert.rejects(bridge.createCompletion('first', { parts, onToken() {} }), (failure) => failure === error);
    const afterCrash = runtimes.map((runtime) => runtime._modelBytes);
    assert.equal(await bridge.createCompletion('text next'), 'ab');
    assert.equal(await bridge.createCompletion('media next', { parts }), 'ab');
    assert.ok(afterCrash.every((size) => size === 0), 'no direct model after the worker crash');
    assert.ok(runtimes.every((runtime) => runtime._modelBytes === 0), 'no direct model after next media request');
    assert.equal(runtimeLoads.mock.callCount(), 0);
    assert.equal(created.length, 1);
    assert.deepEqual(created[0].calls, ['loadModelFromUrl', 'loadMultimodalProjector']);
  });
}

for (const logprobs of [false, true]) {
  test(`worker crash after ${logprobs ? 'logprob-only' : 'text'} delivery rebuilds before the queued next turn`, async (t) => {
    const { bridge, error, runtimeLoads, directCompletion } = createFailingCompletion(t, {
      emitToken: !logprobs, logprobs,
    });
    if (!logprobs) {
      bridge._runtime = bridge._createRuntime();
      bridge._runtime._modelBytes = 1;
    }
    const received = [];
    const interrupted = bridge.createCompletion('first', logprobs
      ? { topLogprobs: 0, onTokenLogprobs: (entries) => received.push(...entries.map(({ sampled }) => sampled.token)) }
      : { onToken: (piece) => received.push(piece) });
    const next = bridge.createCompletion('second');
    await Promise.all([
      assert.rejects(interrupted, (failure) => failure === error),
      assert.doesNotReject(async () => assert.equal(await next, 'ab')),
    ]);
    assert.deepEqual(received, logprobs ? [42] : ['a']);
    assert.equal(runtimeLoads.mock.callCount(), 1);
    assert.deepEqual(directCompletion.mock.calls.map(({ arguments: [prompt] }) => prompt), ['second']);
  });
}

test('a failed eager rebuild preserves the crash error and the next request retries', async (t) => {
  const loadError = new Error('eager load failed');
  let attempts = 0;
  const { bridge, error, warnings, runtimes, directCompletion } = createFailingCompletion(t, {
    async load() {
      if (++attempts === 1) throw loadError;
    },
  });
  Object.freeze(error);
  await assert.rejects(bridge.createCompletion('first', { onToken() {} }), (failure) => failure === error);
  assert.equal(attempts, 1);
  assert.equal(runtimes[0].dispose.mock.callCount(), 1);
  assert.ok(warnings.some((message) => message.includes(loadError.message)));
  assert.equal(await bridge.createCompletion('second'), 'ab');
  assert.equal(attempts, 2);
  assert.deepEqual(directCompletion.mock.calls.map(({ arguments: [prompt] }) => prompt), ['second']);
});

for (const explicitFails of [false, true]) {
  test(`an explicit ${explicitFails ? 'failed' : 'successful'} load supersedes the pending recovery`, async (t) => {
    const oldFailure = new api.ModelStagingError('MODEL_READ_FAILED', 'old model failed');
    const newFailure = new Error('new model failed');
    const { bridge, error, runtimeLoads } = createFailingCompletion(t, {
      async load(_options, url) {
        if (url === 'model.gguf') throw oldFailure;
        if (explicitFails) throw newFailure;
      },
    });
    await assert.rejects(bridge.createCompletion('first', { onToken() {} }), (failure) => failure === error);
    const explicit = bridge.loadModelFromUrl('new-model.gguf', { nGpuLayers: 0 });
    if (explicitFails) {
      await assert.rejects(explicit, (failure) => failure === newFailure);
      assert.equal(bridge._streamRecovery, undefined);
      assert.equal(bridge._loadedModelUrl, null);
      await assert.rejects(bridge.createCompletion('second'), /No model loaded/);
    } else {
      assert.equal(await explicit, 1);
      assert.equal(await bridge.createCompletion('second'), 'ab');
    }
    assert.deepEqual(runtimeLoads.mock.calls.map(({ arguments: [, url] }) => url), ['model.gguf', 'new-model.gguf']);
  });
}

test('a failed explicit load on the replacement worker discards the old CPU model source', async (t) => {
  const modelLoads = [];
  const oldFailure = new api.ModelStagingError('MODEL_SOURCE_CHANGED', 'old model changed');
  const newFailure = new Error('new model failed');
  const { bridge, error } = createFailingCompletion(t, {
    nGpuLayers: 0,
    createReplacement: () => createProxy('replacement', (method, args, proxy) => {
      if (method !== 'loadModelFromUrl') return healthyImpl(method, args, proxy);
      const [url] = args;
      modelLoads.push(url);
      throw url === 'model.gguf' ? oldFailure : newFailure;
    }),
  });
  bridge._metadata = MODEL_STATE.metadata;
  await assert.rejects(bridge.createCompletion('first', { parts, onToken() {} }), (failure) => failure === error);
  await assert.rejects(bridge.loadModelFromUrl('new-model.gguf'), (failure) => failure === newFailure);
  assert.equal(bridge._loadedModelUrl, null);
  await assert.rejects(bridge.createCompletion('next'), /No model loaded/);
  assert.deepEqual(modelLoads, ['model.gguf', 'new-model.gguf']);
});

test('a native core abort during the eager rebuild preserves the model source for retry', async (t) => {
  const coreAbort = new WebAssembly.RuntimeError('native core aborted during load');
  let attempts = 0;
  const { bridge, error, runtimes } = createFailingCompletion(t, {
    async load() {
      if (++attempts === 1) {
        await bridge._runtime.dispose();
        bridge._handleRuntimeCoreRetired(bridge._runtime);
        throw coreAbort;
      }
    },
  });
  await assert.rejects(bridge.createCompletion('first', { onToken() {} }), (failure) => failure === error);
  assert.equal(bridge._loadedModelUrl, 'model.gguf');
  assert.equal(runtimes[0].dispose.mock.callCount(), 1);
  assert.equal(await bridge.createCompletion('second'), 'ab');
  assert.equal(attempts, 2);
});

test('cancel at the end of a queued rebuild stops the queued generation', async (t) => {
  let attempts = 0;
  const { bridge, error, directCompletion } = createFailingCompletion(t, {
    async load() {
      if (++attempts === 1) throw new Error('eager load failed');
    },
  });
  const rebuild = bridge._rebuildAfterWorkerStreamFailure.bind(bridge);
  t.mock.method(bridge, '_rebuildAfterWorkerStreamFailure', async () => {
    await rebuild();
    bridge.cancel();
  });
  await assert.rejects(bridge.createCompletion('first', { onToken() {} }), (failure) => failure === error);
  await assert.rejects(bridge.createCompletion('second'), { name: 'AbortError' });
  assert.equal(await bridge.createCompletion('third'), 'ab');
  assert.deepEqual(directCompletion.mock.calls.map(({ arguments: [prompt] }) => prompt), ['third']);
});

for (const typed of [false, true]) {
  test(`a failed retry surfaces ${typed ? 'the typed load failure' : 'a typed error with the runtime failure as cause'}`, async (t) => {
    const cause = new Error('underlying read failure');
    const loadError = typed
      ? new api.ModelStagingError('MODEL_READ_FAILED', 'retry load failed')
      : new Error('retry load failed');
    if (typed) loadError.cause = cause;
    let attempts = 0;
    const { bridge, error, runtimes, directCompletion } = createFailingCompletion(t, {
      async load() {
        if (++attempts <= 2) throw loadError;
      },
    });
    await assert.rejects(bridge.createCompletion('first', { onToken() {} }), (failure) => failure === error);
    await assert.rejects(bridge.createCompletion('second'), (failure) => typed
      ? failure === loadError && failure.cause === cause
      : failure instanceof api.ModelUnloadedError
        && failure.code === 'MODEL_UNLOADED_AFTER_WORKER_FALLBACK'
        && failure.cause === loadError);
    assert.equal(attempts, 2);
    assert.deepEqual(runtimes.slice(0, 2).map((runtime) => runtime.dispose.mock.callCount()), [1, 1]);
    assert.equal(await bridge.createCompletion('third'), 'ab');
    assert.equal(attempts, 3);
    assert.deepEqual(directCompletion.mock.calls.map(({ arguments: [prompt] }) => prompt), ['third']);
  });
}

test('disposal releases the rebuilt runtime', async (t) => {
  const { bridge, error, runtimes } = createFailingCompletion(t);
  await assert.rejects(bridge.createCompletion('first', { onToken() {} }), (failure) => failure === error);
  assert.equal(runtimes[0]._modelBytes, 1);
  await bridge.dispose();
  assert.equal(runtimes[0].dispose.mock.callCount(), 1);
  assert.equal(bridge._runtime, null);
  await assert.rejects(bridge.createCompletion('second'), /Bridge has been disposed/);
});

test('abort from the stream callback cannot mask the worker crash or strand the next request', async (t) => {
  const controller = new AbortController();
  const { bridge, error, runtimeLoads, directCompletion } = createFailingCompletion(t);
  await assert.rejects(bridge.createCompletion('first', {
    signal: controller.signal,
    onToken: () => controller.abort(),
  }), (failure) => failure === error);
  assert.equal(runtimeLoads.mock.callCount(), 0);
  assert.equal(await bridge.createCompletion('second'), 'ab');
  assert.equal(runtimeLoads.mock.callCount(), 1);
  assert.deepEqual(directCompletion.mock.calls.map(({ arguments: [prompt] }) => prompt), ['second']);
});

for (const control of ['cancel', 'abort', 'dispose']) {
  test(`${control} during rebuild preserves the crash error and releases the runtime`, async (t) => {
    const controller = new AbortController();
    const started = Promise.withResolvers();
    const release = Promise.withResolvers();
    let recoverySignal;
    let attempts = 0;
    const { bridge, error, runtimes, directCompletion, warnings } = createFailingCompletion(t, {
      async load({ signal }) {
        if (++attempts !== 1) return;
        recoverySignal = signal;
        started.resolve();
        await release.promise;
        if (control === 'abort') signal.throwIfAborted();
      },
    });
    const interrupted = outcome(bridge.createCompletion('first', { parts, signal: controller.signal, onToken() {} }));
    await Promise.race([started.promise, interrupted]);
    let dispose;
    try {
      assert.ok(recoverySignal, 'the eager rebuild has started');
      if (control === 'dispose') {
        dispose = bridge.dispose();
        assert.equal(runtimes[0].dispose.mock.callCount(), 0, 'dispose waits for the owning operation');
      } else {
        if (control === 'cancel') bridge.cancel();
        else controller.abort();
        assert.equal(recoverySignal.aborted, true);
      }
    } finally {
      release.resolve();
    }
    assert.equal((await interrupted).error, error);
    await dispose;
    assert.equal(runtimes[0].dispose.mock.callCount(), 1);
    assert.equal(runtimes[0].loadMultimodalProjector.mock.callCount(), 0);
    assert.equal(directCompletion.mock.callCount(), 0);
    if (control === 'dispose') {
      assert.equal(runtimes.length, 1);
      assert.equal(bridge._streamRecovery, undefined);
      assert.ok(!warnings.some((message) => message.includes('runtime rebuild failed')));
      await assert.rejects(bridge.createCompletion('second'), /Bridge has been disposed/);
    } else {
      assert.equal(await bridge.createCompletion('second'), 'ab');
      assert.equal(attempts, 2);
    }
  });
}
