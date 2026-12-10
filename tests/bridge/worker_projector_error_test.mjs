import assert from 'node:assert/strict';
import test from 'node:test';

import { createModelTransferLengthError } from '../../js/src/internal/download.ts';
import {
  LlamaWebGpuBridge, ModelStagingError, MultimodalWorkerUnsupportedError,
} from '../../js/src/llama_webgpu_bridge.js';
import { LlamaWebGpuBridgeRuntime } from '../../js/src/runtime.ts';
import { installBridgeWorkerHost } from '../../js/src/worker_host.ts';
import {
  createDirectBridge, createRealWorkerBridge, createStubCore, withStubWorkerEnvironment,
} from './bridge_operation_queue_fixtures.mjs';

const MODEL = 'https://models.test/model.gguf';
const PROJECTOR = 'https://models.test/mmproj.gguf';
const transferCode = 'MODEL_TRANSFER_LENGTH_ERROR';
const transferMessage = 'Model response ended before its declared byte length.';
const transferError = (message = transferMessage) => Object.assign(createModelTransferLengthError(message), {
  llamadartLoadedBytes: 3,
  llamadartFilePath: '/mmproj/local.gguf',
});
const stagingCodes = [
  'MODEL_STAGING_ALLOCATION_FAILED',
  'MODEL_TENSOR_SIZE_LIMIT_EXCEEDED',
  'MODEL_STAGING_MOUNT_FAILED',
  'MODEL_STAGING_UNSUPPORTED',
];

async function withWorkerProjector(t, nGpuLayers, loadProjector, run, loadModel = async () => 1) {
  t.mock.method(LlamaWebGpuBridgeRuntime.prototype, 'loadModelFromUrl', loadModel);
  const load = t.mock.method(LlamaWebGpuBridgeRuntime.prototype, 'loadMultimodalProjector', loadProjector);
  await withStubWorkerEnvironment(async ({ workers }) => {
    const bridge = createRealWorkerBridge({ jsBackedModelStaging: true, logLevel: 0 });
    const oldSelf = globalThis.self;
    const replies = [];
    const errorReplies = [];
    const connectHost = async (worker) => {
      const host = {
        postMessage: (reply) => {
          const data = structuredClone(reply);
          replies.push(data);
          if (data.type === 'error') errorReplies.push(data);
          worker.onmessage({ data });
        },
      };
      globalThis.self = host;
      installBridgeWorkerHost();
      worker.postMessage = (request) => {
        worker.posted.push(request);
        return host.onmessage({ data: structuredClone(request) });
      };
      await host.onmessage({ data: structuredClone(worker.posted[0]) });
    };
    const replace = bridge._replaceWorkerProxyForMultimodalCpuMode.bind(bridge);
    t.mock.method(bridge, '_replaceWorkerProxyForMultimodalCpuMode', async () => {
      await replace();
      await connectHost(workers.at(-1));
    });
    try {
      await connectHost(workers[0]);
      await bridge.loadModelFromUrl(MODEL, { nGpuLayers });
      assert.equal(bridge._isCpuModelMode(), nGpuLayers === 0);
      const workerLoads = () => workers.flatMap((worker) => worker.posted)
        .filter((request) => request.method === 'loadMultimodalProjector').length;
      await run({ bridge, workers, workerLoads, totalLoads: () => load.mock.callCount(), errorReplies, replies });
    } finally {
      try {
        await bridge.dispose();
      } finally {
        if (oldSelf === undefined) delete globalThis.self;
        else globalThis.self = oldSelf;
      }
    }
  });
}

const failures = [
  [transferCode, transferError, Error, 'ModelTransferLengthError', transferMessage],
  ...stagingCodes.map((code) => [
    code, () => new ModelStagingError(code, 'Projector staging failed.'), ModelStagingError,
    'ModelStagingError', 'Projector staging failed.',
  ]),
];

for (const [nGpuLayers, mode] of [[0, 'CPU'], [1, 'non-CPU']]) {
  for (const [code, makeError, errorClass, name, message] of failures) {
    test(`worker projector rejects ${code} on the first ${mode} load`, async (t) => {
      await withWorkerProjector(t, nGpuLayers, async () => { throw makeError(); },
        async ({ bridge, workers, workerLoads, totalLoads }) => {
          const proxy = bridge._workerProxy;
          const err = await bridge.loadMultimodalProjector(PROJECTOR)
            .then(() => assert.fail('projector load should reject'), (error) => error);
          assert.equal(totalLoads(), 1);
          assert.equal(workerLoads(), 1);
          assert.equal(workers.length, 1);
          assert.equal(bridge._workerProxy, proxy);
          assert.equal(bridge._runtime, null);
          assert.equal(err.constructor, errorClass);
          assert.deepEqual({ name: err.name, message: err.message, code: err.code }, { name, message, code });
          assert.equal(err.llamadartLoadedBytes, undefined);
          assert.equal(err.llamadartFilePath, undefined);
        });
    });
  }

  test(`worker projector keeps the worker when the core rejects the projector in ${mode} mode`, async (t) => {
    const message = 'Failed to load multimodal projector: Failed to load multimodal projector';
    await withWorkerProjector(t, nGpuLayers, async () => { throw new Error(message); },
      async ({ bridge, workers, workerLoads, totalLoads }) => {
        const proxy = bridge._workerProxy;
        await assert.rejects(bridge.loadMultimodalProjector(PROJECTOR), { message });
        assert.equal(totalLoads(), 1);
        assert.equal(workerLoads(), 1);
        assert.equal(workers.length, 1);
        assert.equal(bridge._workerProxy, proxy);
        assert.equal(bridge._runtime, null);
        assert.equal(bridge._workerFallbackReason, null);
      });
  });

  test(`worker projector recovers from a generic timeout in ${mode} mode`, async (t) => {
    let calls = 0;
    await withWorkerProjector(t, nGpuLayers, async () => {
      if (++calls === 1) throw new Error('Worker request timed out');
      return 1;
    }, async ({ bridge, workers, workerLoads, totalLoads }) => {
      assert.equal(await bridge.loadMultimodalProjector(PROJECTOR), 1);
      assert.equal(totalLoads(), 2);
      const cpu = nGpuLayers === 0;
      assert.equal(workerLoads(), cpu ? 2 : 1);
      assert.equal(workers.length, cpu ? 2 : 1);
      assert.equal(bridge._workerProxy?._worker ?? null, cpu ? workers[1] : null);
    });
  });
}

test('worker projector preserves a transfer length error on the CPU retry', async (t) => {
  let calls = 0;
  await withWorkerProjector(t, 0, async () => {
    if (++calls === 1) throw new Error('Worker request timed out');
    throw transferError();
  }, async ({ bridge, workers, workerLoads, totalLoads }) => {
    await assert.rejects(bridge.loadMultimodalProjector(PROJECTOR), {
      name: 'ModelTransferLengthError', message: transferMessage, code: transferCode,
    });
    assert.equal(totalLoads(), 2);
    assert.equal(workerLoads(), 2);
    assert.equal(workers.length, 2);
  });
});

for (const [code, makeError] of [
  [transferCode, transferError],
  ['MODEL_STAGING_MOUNT_FAILED', () => new ModelStagingError('MODEL_STAGING_MOUNT_FAILED', 'Projector staging failed.')],
  [null, () => new Error('Worker request timed out')],
]) {
  test(`worker projector restore ${code ? `preserves ${code}` : 'recovers from a generic timeout'}`, async (t) => {
    const error = makeError();
    const nextProjector = 'https://models.test/next-mmproj.gguf';
    let rememberedLoads = 0;
    await withWorkerProjector(t, 0, async (url) => {
      if (url === PROJECTOR) {
        rememberedLoads += 1;
        if (rememberedLoads === 2 || (code && rememberedLoads > 2)) throw error;
      }
      return 1;
    }, async ({ bridge, workers, workerLoads }) => {
      await bridge.loadMultimodalProjector(PROJECTOR);
      await bridge._replaceWorkerProxyForMultimodalCpuMode();
      const restoreWorker = bridge._workerProxy;
      const workersBeforeRestore = workers.length;
      const load = bridge.loadMultimodalProjector(nextProjector);
      if (code) {
        await assert.rejects(load, { name: error.name, code });
        assert.equal(rememberedLoads - 1, 1, 'remembered projector restore attempts');
        assert.equal(workers.length - workersBeforeRestore, 0, 'extra worker restarts');
        assert.equal(workerLoads(), 2);
        assert.equal(bridge._workerProxy, restoreWorker);
      } else {
        assert.equal(await load, 1);
        assert.equal(rememberedLoads - 1, 2, 'remembered projector restore attempts');
        assert.equal(workers.length - workersBeforeRestore, 1, 'extra worker restarts');
        assert.equal(workerLoads(), 4);
      }
    });
  });
}

test('worker projector preserves a transfer length error during the CPU retry restore', async (t) => {
  const nextProjector = 'https://models.test/next-mmproj.gguf';
  let rememberedLoads = 0;
  await withWorkerProjector(t, 0, async () => {
    if (++rememberedLoads > 1) throw transferError();
    return 1;
  }, async ({ bridge, workers, workerLoads }) => {
    await bridge.loadMultimodalProjector(PROJECTOR);
    const proxy = bridge._workerProxy;
    const call = proxy.call.bind(proxy);
    t.mock.method(proxy, 'call', (method, args, ...rest) => {
      if (method === 'loadMultimodalProjector' && args[0] === nextProjector) {
        return Promise.reject(new Error('Worker request timed out'));
      }
      return call(method, args, ...rest);
    });
    await assert.rejects(bridge.loadMultimodalProjector(nextProjector), {
      name: 'ModelTransferLengthError', code: transferCode,
    });
    assert.equal(rememberedLoads - 1, 1, 'remembered projector restore attempts');
    assert.equal(workers.length, 2, 'only the initial projector failure should restart the worker');
    assert.equal(workerLoads(), 2);
  });
});

test('an empty-message transfer error keeps download fields off the worker wire', async (t) => {
  await withWorkerProjector(t, 0, async () => { throw transferError(''); },
    async ({ bridge, errorReplies }) => {
      const error = await bridge.loadMultimodalProjector(PROJECTOR)
        .then(() => assert.fail('projector load should reject'), (err) => err);
      assert.equal(errorReplies.length, 1);
      const [reply] = errorReplies;
      assert.doesNotMatch(JSON.stringify(reply), /llamadartLoadedBytes|llamadartFilePath|local\.gguf/);
      assert.equal(reply.errorCode, transferCode);
      assert.equal(reply.message, 'ModelTransferLengthError');
      assert.deepEqual(
        { name: error.name, code: error.code, message: error.message },
        { name: 'ModelTransferLengthError', code: transferCode, message: 'ModelTransferLengthError' },
      );
    });
});

test('transfer length errors match by either name or code with staging disabled', () => {
  const bridge = Object.create(LlamaWebGpuBridge.prototype);
  bridge._config = { jsBackedModelStaging: false };
  assert.equal(bridge._isNonRetryableLoadError({ name: 'ModelTransferLengthError' }), true);
  assert.equal(bridge._isNonRetryableLoadError({ code: transferCode }), true);
  assert.equal(bridge._isNonRetryableLoadError(new Error('Worker request timed out')), false);
});

for (const [code, makeError, , name] of [
  ...failures,
  [undefined, () => new Error('Projector setup failed'), Error, 'Error'],
]) {
  test(`direct projector preserves ${code ?? 'a generic error'}`, async (t) => {
    const error = makeError();
    const load = t.mock.method(LlamaWebGpuBridgeRuntime.prototype, 'loadMultimodalProjector', async () => {
      throw error;
    });
    const bridge = new LlamaWebGpuBridge({ disableWorker: true, jsBackedModelStaging: true });
    try {
      await assert.rejects(bridge.loadMultimodalProjector(PROJECTOR), (err) => {
        assert.equal(err, error);
        assert.equal(err.name, name);
        assert.equal(err.code, code);
        return true;
      });
      assert.equal(load.mock.callCount(), 1);
    } finally {
      await bridge.dispose();
    }
  });
}


const REPLACEMENT = 'https://models.test/replacement.gguf';
const PROJECTOR_OPTIONS = { useCache: true, cacheName: 'projectors' };
const IMAGE = { type: 'image', bytes: [255, 0, 0], width: 1, height: 1 };

function projectorCore(runtime, core, replacement, nativeLoads, media) {
  runtime._core = core;
  runtime._modelBytes = 1;
  runtime._config.jsBackedModelStaging = false;
  core.FS.open = (path) => path;
  core.FS.write = (file, _bytes, _offset, length) => {
    if (replacement === 'staging' && file === '/mmproj/replacement.gguf') throw transferError();
    return length;
  };
  runtime._fetchWithTimeout = async (url) => {
    if (url === PROJECTOR) return new Response('old');
    if (replacement === 'http') return new Response(null, { status: 404, statusText: 'Not Found' });
    return new Response('replacement');
  };
  let activeProjector = null;
  const call = core.ccall;
  core.ccall = (name, type, types, args) => {
    switch (name) {
      case 'llamadart_webgpu_mmproj_load':
        nativeLoads.push(args[0]);
        if (replacement === 'retired' && args[0] === '/mmproj/replacement.gguf') {
          activeProjector = null;
          const error = new Error('Failed to load multimodal projector: core aborted');
          runtime._handleCoreRetired(error);
          throw error;
        }
        activeProjector = args[0] === '/mmproj/mmproj.gguf' ? 'old'
          : replacement === 'native' ? null : 'new';
        return activeProjector ? 0 : -3;
      case 'llamadart_webgpu_mmproj_supports_vision':
        return Number(activeProjector === 'old');
      case 'llamadart_webgpu_mmproj_supports_audio':
        return Number(activeProjector === 'old');
      case 'llamadart_webgpu_media_add_rgb':
        media.push(activeProjector);
        return activeProjector === 'old' ? 0 : -1;
      default:
        return call(name, type, types, args);
    }
  };
}

for (const [worker, cancelled] of [[false, false], [true, false], [true, true]]) {
  const replacements = cancelled ? ['http', 'native'] : ['http', 'staging', 'native', 'retired', 'success'];
  for (const replacement of replacements) {
    const mode = worker ? 'worker' : 'direct';
    test(`${mode} projector replacement state after ${cancelled ? 'cancelled ' : ''}${replacement}`, async (t) => {
      const nativeLoads = [];
      const media = [];
      let runtime;
      const setup = (target, core) => {
        core.scripts.hello = ['image'];
        runtime = target;
        projectorCore(target, core, replacement, nativeLoads, media);
      };
      const run = async ({ bridge, replies, workers }) => {
        assert.equal(await bridge.loadMultimodalProjector(PROJECTOR, PROJECTOR_OPTIONS), 1);
        assert.equal(bridge.supportsVision(), true);
        assert.equal(bridge.supportsAudio(), true);
        const previousPath = runtime._mmProjPath;
        const previousState = replies?.at(-1).state;
        const previousMetadata = bridge.getModelMetadata();
        const preNative = replacement === 'http' || replacement === 'staging';
        const success = replacement === 'success';
        const mediaOptions = { parts: [IMAGE], nPredict: 1 };
        if (success) {
          assert.equal(await bridge.loadMultimodalProjector(REPLACEMENT), 1);
        } else {
          const message = replacement === 'http' ? /404 Not Found/
            : replacement === 'staging' ? /ended before its declared byte length/
              : /Failed to load multimodal projector/;
          const options = replacement === 'http' ? { useCache: true, cacheName: 'replacement-cache' } : undefined;
          if (cancelled) {
            const fetch = runtime._fetchWithTimeout;
            t.mock.method(runtime, '_fetchWithTimeout', (url) => {
              if (url === REPLACEMENT) bridge.cancel();
              return fetch(url);
            });
          }
          await assert.rejects(bridge.loadMultimodalProjector(REPLACEMENT, options),
            cancelled ? { name: 'AbortError' } : message);
        }
        assert.deepEqual(nativeLoads, preNative ? [previousPath] : [previousPath, '/mmproj/replacement.gguf']);
        assert.equal(runtime._mmProjPath, preNative ? previousPath : success ? '/mmproj/replacement.gguf' : null);
        assert.equal(runtime._mmProjSourceUrl, preNative ? PROJECTOR : success ? REPLACEMENT : null);
        assert.deepEqual(runtime._mmProjSourceOptions, preNative ? PROJECTOR_OPTIONS : undefined);
        assert.equal(runtime.supportsVision(), preNative);
        assert.equal(runtime.supportsAudio(), preNative);
        assert.equal(bridge.supportsVision(), preNative);
        assert.equal(bridge.supportsAudio(), preNative);
        assert.equal(bridge.getModelMetadata()['llamadart.webgpu.mmproj_loaded'], preNative || success ? '1' : '0');
        if (cancelled) {
          const metadata = bridge.getModelMetadata();
          assert.equal(metadata['llamadart.webgpu.supports_vision'], preNative ? '1' : '0');
          assert.equal(metadata['llamadart.webgpu.supports_audio'], preNative ? '1' : '0');
        }
        assert.equal(bridge._loadedMmProjUrl, preNative ? PROJECTOR : success ? REPLACEMENT : null);
        assert.deepEqual(bridge._loadedMmProjOptions, preNative ? PROJECTOR_OPTIONS : undefined);
        if (worker) {
          const state = replies.findLast((reply) => reply.state).state;
          assert.equal(state.hasMultimodalProjector, preNative || success);
          assert.equal(state.supportsVision, preNative);
          assert.equal(state.supportsAudio, preNative);
          if (preNative) assert.deepEqual(state, previousState);
          assert.equal(workers.length, replacement === 'retired' ? 2 : 1);
        }

        if (preNative) {
          assert.deepEqual(bridge.getModelMetadata(), previousMetadata);
          assert.equal(await bridge.createCompletion('hello', mediaOptions), 'image');
          assert.deepEqual(media, ['old']);
        } else if (!success) {
          await assert.rejects(runtime._stageMultimodalParts([IMAGE]), /requires a loaded projector/);
          if (worker) {
            if (replacement !== 'retired') await bridge._replaceWorkerProxyForMultimodalCpuMode();
            await bridge._ensureWorkerMultimodalCpuMode({ nonRetryableTyped: true });
            assert.ok(workers[1].posted.some(({ method }) => method === 'loadModelFromUrl'));
            assert.ok(!workers[1].posted.some(({ method }) => method === 'loadMultimodalProjector'));
          }
        }
      };

      if (worker) {
        await withWorkerProjector(t, 0, LlamaWebGpuBridgeRuntime.prototype.loadMultimodalProjector, run,
          async function () {
            setup(this, createStubCore());
            return 1;
          });
      } else {
        const { bridge, core } = createDirectBridge();
        setup(bridge._runtime, core);
        try {
          await run({ bridge });
        } finally {
          await bridge.dispose();
        }
      }
    });
  }
}

// The message iOS 18.3 WebKit rejects the worker projector load with.
const stackOverflow = () => new RangeError('Maximum call stack size exceeded.');
const assertWorkerUnsupported = (error) => {
  assert.ok(error instanceof MultimodalWorkerUnsupportedError);
  assert.equal(error.name, 'MultimodalWorkerUnsupportedError');
  assert.equal(error.code, 'MULTIMODAL_WORKER_UNSUPPORTED');
  assert.match(error.message, /^Multimodal projector loading is unsupported in this bridge worker/);
  assert.match(error.message, /iOS 18\.3/);
  assert.match(error.message, /disableWorker: true/);
  return true;
};

test('a CPU worker projector stack overflow is typed, not retried, and drops that worker', async (t) => {
  await withWorkerProjector(t, 0, async () => { throw stackOverflow(); },
    async ({ bridge, workers, workerLoads, totalLoads }) => {
      await assert.rejects(bridge.loadMultimodalProjector(PROJECTOR), assertWorkerUnsupported);
      assert.equal(totalLoads(), 1);
      assert.equal(workerLoads(), 1);
      assert.equal(workers.length, 2);
      assert.equal(workers[0].terminated, 1);
      assert.equal(bridge._workerProxy._worker, workers[1]);
      assert.equal(bridge._workerModelMissing, true);
      assert.equal(bridge._runtime, null);
    });
});

test('a CPU worker projector stack overflow forgets the projector it replaced', async (t) => {
  const nextProjector = 'https://models.test/next-mmproj.gguf';
  await withWorkerProjector(t, 0, async (url) => {
    if (url === nextProjector) throw stackOverflow();
    return 1;
  }, async ({ bridge }) => {
    await bridge.loadMultimodalProjector(PROJECTOR);
    bridge._supportsVision = true;
    await assert.rejects(bridge.loadMultimodalProjector(nextProjector), assertWorkerUnsupported);
    assert.equal(bridge._loadedMmProjUrl, null);
    assert.equal(bridge.supportsVision(), false);
    assert.equal(bridge.getModelMetadata()['llamadart.webgpu.mmproj_loaded'], '0');
  });
});

test('a stack overflow on the CPU worker retry is typed', async (t) => {
  let calls = 0;
  await withWorkerProjector(t, 0, async () => {
    throw ++calls === 1 ? new Error('Worker request timed out') : stackOverflow();
  }, async ({ bridge, totalLoads }) => {
    await assert.rejects(bridge.loadMultimodalProjector(PROJECTOR), assertWorkerUnsupported);
    assert.equal(totalLoads(), 2);
  });
});

test('a non-CPU worker projector stack overflow still falls back to the main thread', async (t) => {
  let calls = 0;
  await withWorkerProjector(t, 1, async () => {
    if (++calls === 1) throw stackOverflow();
    return 1;
  }, async ({ bridge, totalLoads }) => {
    assert.equal(await bridge.loadMultimodalProjector(PROJECTOR), 1);
    assert.equal(totalLoads(), 2);
    assert.equal(bridge._workerProxy, null);
  });
});
