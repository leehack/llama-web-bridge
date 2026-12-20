import assert from 'node:assert/strict';
import test from 'node:test';

import {
  LlamaWebGpuBridge,
  enableBridgeWorkerHost,
} from '../../js/src/llama_webgpu_bridge.js';
import {
  createDirectBridge,
  createRealWorkerBridge,
  createStubCore,
  withStubWorkerEnvironment,
  workerDriver,
} from './bridge_operation_queue_fixtures.mjs';
import { createBridge, createProxy, healthyImpl, outcome } from './core_retirement_fixtures.mjs';

const SETTER = 'llamadart_webgpu_set_next_top_logprobs';
const GETTER = 'llamadart_webgpu_last_token_logprobs_json';
const CAPABILITIES = 'llamadart_webgpu_completion_capabilities_json';
const scripts = {
  prompt: [Uint8Array.of(0xc3), new Uint8Array(), Uint8Array.of(0xa9), Uint8Array.of(0x21)],
  empty: Array(32).fill(new Uint8Array()),
};
const decoder = new TextDecoder();

function installStubLogprobs(core, caps = { topLogprobs: true }) {
  const ccall = core.ccall;
  const calls = [];
  let activeTop = null;
  let nextTop = null;
  let last = '';
  core[`_${SETTER}`] = () => {};
  core[`_${GETTER}`] = () => {};
  core[`_${CAPABILITIES}`] = () => {};
  core.ccall = (name, ...args) => {
    switch (name) {
      case CAPABILITIES:
        return JSON.stringify(caps);
      case SETTER:
        calls.push(args[2][0]);
        nextTop = args[2][0];
        return;
      case GETTER:
        return last;
      case 'llamadart_webgpu_begin_generation_bytes':
        activeTop = nextTop;
        nextTop = null;
        last = '';
        break;
      case 'llamadart_webgpu_next_token': {
        const bytes = core.pending[0];
        last = '';
        const rc = ccall(name, ...args);
        if (rc > 0 && activeTop != null) {
          const sampled = { token: core.usage.completionTokens, bytes: [...bytes], logprob: -2 };
          const top = Array.from({ length: activeTop }, (_, i) => ({
            token: 100 + i, bytes: i === 0 ? [255] : [], logprob: i === 0 ? -1 : null,
          }));
          last = JSON.stringify({ sampled, top });
        }
        return rc;
      }
    }
    return ccall(name, ...args);
  };
  return calls;
}

async function withConnectedWorker(t, core, run) {
  const originalCapabilities = LlamaWebGpuBridge.prototype.getCompletionCapabilities;
  const originalCompletion = LlamaWebGpuBridge.prototype.createCompletion;
  const installCore = (bridge) => {
    if (bridge._config?.disableWorker && !bridge._runtime._core) {
      bridge._runtime._core = core;
      bridge._runtime._modelBytes = 1;
      bridge._runtime._nCtx = 128;
    }
  };
  t.mock.method(LlamaWebGpuBridge.prototype, 'getCompletionCapabilities', function () {
    installCore(this);
    return originalCapabilities.call(this);
  });
  t.mock.method(LlamaWebGpuBridge.prototype, 'createCompletion', function (...args) {
    installCore(this);
    return originalCompletion.apply(this, args);
  });

  const originalSelf = globalThis.self;
  try {
    await withStubWorkerEnvironment(async ({ workers }) => {
      const bridge = createRealWorkerBridge();
      const worker = workers.at(-1);
      const init = worker.posted[0];
      globalThis.self = {
        postMessage(message) {
          const copy = structuredClone(message);
          setTimeout(() => worker.onmessage({ data: copy }), 0);
        },
      };
      enableBridgeWorkerHost();
      worker.postMessage = (message) => {
        const copy = structuredClone(message);
        worker.posted.push(copy);
        setTimeout(() => globalThis.self.onmessage({ data: copy }), 0);
      };
      try {
        await globalThis.self.onmessage({ data: structuredClone(init) });
        await run(bridge, worker);
      } finally {
        await bridge.dispose();
      }
    });
  } finally {
    globalThis.self = originalSelf;
  }
}

async function withStreamingBridge(t, worker, run) {
  if (worker) {
    const core = createStubCore(scripts);
    const setters = installStubLogprobs(core);
    return withConnectedWorker(t, core, (bridge, transport) => run(bridge, core, setters, transport));
  }
  const { bridge, core } = createDirectBridge(scripts);
  const setters = installStubLogprobs(core);
  try {
    await run(bridge, core, setters);
  } finally {
    await bridge.dispose();
  }
}

for (const worker of [false, true]) {
  const runtime = worker ? 'worker' : 'direct';
  test(`${runtime}: logprobs precede their UTF-8 text in generation order`, async (t) => {
    await withStreamingBridge(t, worker, async (bridge, _core, setters, transport) => {
      assert.equal(LlamaWebGpuBridge.supportsTokenLogprobs, true);
      assert.equal((await bridge.getCompletionCapabilities()).topLogprobs, true);
      for (const [topLogprobs, tokenEventFlushMs, tokenEventFlushChars, tokenEventEncoding] of [
        [0, 0, 0, 'bytes'],
        [2, 200, 0, 'text'],
        [2, 200, 1, 'bytes'],
        [2, 200, 1, 'text'],
      ]) {
        const metadata = [];
        const chunks = [];
        const batches = [];
        let offset = 0;
        const text = await bridge.createCompletion('prompt', {
          topLogprobs,
          tokenEventEncoding,
          tokenEventFlushMs,
          tokenEventFlushChars,
          onTokenLogprobs(entries) {
            batches.push(entries.length);
            metadata.push(...entries);
          },
          onToken(piece) {
            const chunk = typeof piece === 'string' ? piece : decoder.decode(piece);
            const bytes = new TextEncoder().encode(chunk);
            const reported = metadata.flatMap(({ sampled }) => [...sampled.bytes]);
            assert.deepEqual(reported.slice(offset, offset + bytes.length), [...bytes]);
            offset += bytes.length;
            chunks.push(chunk);
          },
        });
        assert.equal(setters.at(-1), topLogprobs);
        assert.equal(text, 'é!');
        assert.equal(chunks.join(''), text);
        assert.deepEqual(metadata.map(({ sampled }) => sampled.token), [1, 2, 3, 4]);
        assert.deepEqual(metadata.map(({ sampled }) => [...sampled.bytes]), [[0xc3], [], [0xa9], [0x21]]);
        for (const { sampled, top } of metadata) {
          assert.ok(sampled.bytes instanceof Uint8Array);
          assert.equal(top.length, topLogprobs);
          if (topLogprobs !== 0) {
            assert.deepEqual(top[0].bytes, Uint8Array.of(255));
            assert.equal(top[0].logprob, -1);
            assert.equal(top[1].logprob, -Infinity);
          }
        }
        if (worker && tokenEventFlushMs > 0 && tokenEventFlushChars === 0) {
          assert.deepEqual(batches, [4]);
        }
        if (worker) {
          const call = transport.posted.filter(({ method }) => method === 'createCompletion').at(-1);
          assert.equal('onTokenLogprobs' in call.args[1], false);
        }
      }

      const recorded = setters.length;
      assert.equal(await bridge.createCompletion('prompt', { topLogprobs: 20 }), 'é!');
      assert.equal(setters.length, recorded, 'no capture without a callback');
      for (const topLogprobs of [null, undefined]) {
        await bridge.createCompletion('prompt', {
          topLogprobs,
          onTokenLogprobs: () => assert.fail('disabled logprobs emitted'),
        });
      }
      assert.equal(setters.length, recorded);
    });
  });

  test(`${runtime}: scheduled cancellation flushes logprobs even with no text`, async (t) => {
    await withStreamingBridge(t, worker, async (bridge, core) => {
      let steps = 0;
      let timer;
      const ccall = core.ccall;
      core.ccall = (name, ...args) => {
        if (name === 'llamadart_webgpu_next_token' && ++steps === 1) {
          if (worker) {
            queueMicrotask(() => bridge.cancel());
          } else {
            timer = setTimeout(() => bridge.cancel(), 0);
          }
        }
        return ccall(name, ...args);
      };
      const entries = [];
      let usage;
      try {
        assert.equal(await bridge.createCompletion('empty', {
          nPredict: 32,
          topLogprobs: 2,
          tokenEventFlushMs: 200,
          onToken: () => assert.fail('empty text was emitted'),
          onTokenLogprobs: (batch) => entries.push(...batch),
          onUsage: (value) => { usage = value; },
        }), '');
        assert.equal(usage.finishReason, 'cancelled');
        assert.ok(steps > 0 && steps <= 4, `decoded ${steps} empty-byte tokens`);
        assert.deepEqual(entries.map(({ sampled }) => [...sampled.bytes]), Array.from({ length: steps }, () => []));
        assert.equal(await bridge.createCompletion('prompt', {
          onTokenLogprobs: () => assert.fail('recording leaked into the next completion'),
        }), 'é!');
      } finally {
        clearTimeout(timer);
      }
    });
  });
}

test('rejects invalid topLogprobs and speculative decoding before generation', async () => {
  const { bridge, core } = createDirectBridge(scripts);
  installStubLogprobs(core);
  try {
    for (const topLogprobs of [-1, 21, 1.5, '2', NaN]) {
      await assert.rejects(bridge.createCompletion('prompt', { topLogprobs }), {
        name: 'RangeError', message: /CompletionOptions.topLogprobs must be an integer from 0 to 20/,
      });
    }
    await assert.rejects(bridge.createCompletion('prompt', {
      topLogprobs: 0,
      speculativeDecoding: { strategies: ['ngram-simple'] },
    }), /CompletionOptions.topLogprobs cannot be combined with speculativeDecoding/);
    assert.equal(core.trace.some(([kind]) => kind === 'begin'), false);
  } finally {
    await bridge.dispose();
  }
});

for (const stepRc of [0, -4]) {
  test(`direct: delivers the tail token's logprobs once when decode returns ${stepRc}`, async () => {
    const { bridge, core } = createDirectBridge(scripts);
    installStubLogprobs(core);
    const ccall = core.ccall;
    core.ccall = (name, ...args) => {
      const result = ccall(name, ...args);
      if (name === 'llamadart_webgpu_next_token' && core.usage.completionTokens === 3) {
        core.lastError = 'failed to find a memory slot for batch';
        return stepRc;
      }
      return result;
    };
    const events = [];
    try {
      const text = await bridge.createCompletion('prompt', {
        topLogprobs: 0,
        onTokenLogprobs: (batch) => events.push(...batch.map(({ sampled }) => sampled.token)),
        onToken: (piece) => events.push(decoder.decode(piece)),
      });
      assert.equal(text, 'é');
      assert.deepEqual(events, [1, 2, 3, 'é']);
    } finally {
      await bridge.dispose();
    }
  });
}

for (const missing of [CAPABILITIES, SETTER, GETTER, 'JSON flag', 'boolean JSON flag']) {
  test(`core capability requires ${missing}`, async () => {
    const { bridge, core } = createDirectBridge(scripts);
    const flag = missing === 'JSON flag' ? undefined : missing === 'boolean JSON flag' ? 1 : true;
    installStubLogprobs(core, { topLogprobs: flag });
    if (missing.startsWith('llamadart_')) delete core[`_${missing}`];
    try {
      assert.equal((await bridge.getCompletionCapabilities()).topLogprobs, false);
      await assert.rejects(bridge.createCompletion('prompt', { topLogprobs: 0 }), /core does not support CompletionOptions.topLogprobs/);
      assert.equal(core.trace.some(([kind]) => kind === 'begin'), false);
    } finally {
      await bridge.dispose();
    }
  });
}

test('old worker handshake clears the flag from a new core and blocks dispatch', async () => {
  await withStubWorkerEnvironment(async ({ workers }) => {
    const bridge = createRealWorkerBridge();
    const worker = workers[0];
    const driver = workerDriver(bridge._workerProxy, worker);
    const postMessage = worker.postMessage.bind(worker);
    worker.postMessage = (message) => {
      postMessage(message);
      if (message.method === 'getCompletionCapabilities') {
        queueMicrotask(() => driver.reply(message.id, { topLogprobs: true }));
      }
      if (message.method === 'createCompletion') {
        queueMicrotask(() => driver.reply(message.id, 'wrong'));
      }
      if (message.method === 'dispose') {
        queueMicrotask(() => driver.reply(message.id, true));
      }
    };
    driver.ready();
    try {
      assert.equal((await bridge.getCompletionCapabilities()).topLogprobs, false);
      await assert.rejects(bridge.createCompletion('prompt', { topLogprobs: 0 }), /core does not support CompletionOptions.topLogprobs/);
      assert.equal(driver.calls('createCompletion').length, 0);
    } finally {
      await bridge.dispose();
    }
  });
});

for (const failure of ['crash', 'timeout', 'retired', 'empty']) {
  test(`worker ${failure} after logprobs before text does not replay`, async (t) => {
    const error = new Error(`test worker ${failure}`);
    if (failure === 'crash') error.llamadartWorkerCrash = true;
    if (failure === 'timeout') error.llamadartWorkerTimeout = true;
    const worker = createProxy('original', healthyImpl);
    worker.hasModel = true;
    worker._supportsTokenLogprobs = true;
    const invoke = worker.call.bind(worker);
    worker.call = async (method, args, onEvent) => {
      if (method === 'getCompletionCapabilities') return { value: { topLogprobs: true } };
      if (method !== 'createCompletion') return invoke(method, args);
      onEvent({
        event: 'token-logprobs',
        payload: { entries: [{ sampled: { token: 1, bytes: new Uint8Array(), logprob: -1 }, top: [] }] },
      });
      if (failure === 'empty') return { value: '' };
      if (failure === 'retired') worker.coreRetired = true;
      throw error;
    };
    const { bridge, created, runtimes } = createBridge({
      proxy: worker,
      nextProxy: () => {
        const replacement = createProxy('retry', healthyImpl);
        replacement._supportsTokenLogprobs = true;
        const call = replacement.call.bind(replacement);
        replacement.call = async (method, args) => method === 'getCompletionCapabilities'
          ? { value: { topLogprobs: true } } : call(method, args);
        return replacement;
      },
      overrides: {
        _loadedModelUrl: 'model.gguf',
        _loadedModelOptions: { nGpuLayers: 99 },
        _multimodalWorkerCpuMode: true,
      },
    });
    t.after(() => bridge.dispose());
    const entries = [];
    const result = await outcome(bridge.createCompletion('prompt', {
      parts: failure === 'retired' || failure === 'empty'
        ? [{ type: 'image', bytes: Uint8Array.of(0) }] : undefined,
      topLogprobs: 0,
      onTokenLogprobs: (batch) => entries.push(...batch),
    }));
    assert.equal(entries.length, 1);
    assert.equal(runtimes.flatMap((runtime) => runtime.calls).filter(([method]) => method === 'createCompletion').length, 0);
    assert.equal(created.length, failure === 'retired' ? 1 : 0);
    assert.equal(created.some((replacement) => replacement.calls.includes('createCompletion')), false);
    if (failure === 'empty') {
      assert.deepEqual(result, { ok: true, value: '' });
    } else {
      assert.equal(result.error, error);
      assert.equal(worker.disposeCalls, 1);
    }
  });
}
