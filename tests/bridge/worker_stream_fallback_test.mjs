import assert from 'node:assert/strict';
import test from 'node:test';

import {
  MODEL_STATE,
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

function createFailingCompletion(t, { failure, emitToken = true, nGpuLayers = 99 }) {
  const error = new Error(failure === 'retired' ? 'Aborted()' : `Worker ${failure}`);
  if (failure === 'crash') error.llamadartWorkerCrash = true;
  if (failure === 'timeout') error.llamadartWorkerTimeout = true;

  const worker = createProxy('original', healthyImpl);
  worker.hasModel = true;
  t.mock.method(worker, 'call', async (method, args, onEvent) => {
    if (method !== 'createCompletion') return healthyImpl(method, args, worker);
    if (emitToken) streamToken(onEvent, 'a');
    if (failure === 'retired') worker.coreRetired = true;
    throw error;
  });
  const disposal = t.mock.method(worker, 'dispose', async () => {
    await new Promise((resolve) => setImmediate(resolve));
    worker.disposeCalls += 1;
  });

  const directCompletion = t.mock.fn(async (_prompt, options) => {
    options.onToken?.('a');
    options.onToken?.('b');
    return 'ab';
  });
  const replacementCompletion = t.mock.fn((onEvent) => {
    streamToken(onEvent, 'a');
    streamToken(onEvent, 'b');
    return { value: 'ab', state: MODEL_STATE };
  });
  const { bridge, created } = createBridge({
    proxy: worker,
    nextProxy() {
      const replacement = createProxy('replacement', healthyImpl);
      const call = replacement.call.bind(replacement);
      replacement.call = async (method, args, onEvent) => (
        method === 'createCompletion' ? replacementCompletion(onEvent) : call(method, args)
      );
      return replacement;
    },
    overrides: {
      _loadedModelUrl: 'model.gguf',
      _loadedModelOptions: { nGpuLayers },
      _multimodalWorkerCpuMode: true,
      _createRuntime: () => createRuntime({ createCompletion: directCompletion }),
    },
  });
  t.after(() => bridge.dispose());
  return { bridge, created, worker, error, disposal, directCompletion, replacementCompletion };
}

for (const [label, failure, media, nGpuLayers] of [
  ['text worker crash', 'crash', false, 99],
  ['text worker timeout', 'timeout', false, 99],
  ['multimodal worker crash', 'crash', true, 99],
  ['CPU multimodal worker crash', 'crash', true, 0],
  ['multimodal core retirement', 'retired', true, 99],
]) {
  test(`${label} after streamed text rejects without replaying`, async (t) => {
    const { bridge, worker, created, error, disposal, directCompletion, replacementCompletion } =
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
    } else {
      assert.equal(bridge._workerProxy, null);
      assert.equal(created.length, 0);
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
