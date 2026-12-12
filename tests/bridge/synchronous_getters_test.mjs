import assert from 'node:assert/strict';
import test from 'node:test';

import { LlamaWebGpuBridge, ModelStagingError } from '../../js/src/llama_webgpu_bridge.js';
import { installBridgeWorkerHost } from '../../js/src/worker_host.ts';
import {
  createRealWorkerBridge, createStubCore, withStubWorkerEnvironment,
} from './bridge_operation_queue_fixtures.mjs';

const origin = 'https://models.test/';
const key = (name) => 'llamadart.webgpu.' + name;
const load = (bridge, name, nCtx, nGpuLayers = 0) => bridge.loadModelFromUrl(origin + name + '.gguf', {
  nCtx, nGpuLayers, useCache: false, forceRemoteFetchBackend: false,
});
const loadProjector = (bridge, name) => bridge.loadMultimodalProjector(origin + name + '.gguf');

function modelCore({ heapResident = true, unloadedMetadata = '{}' } = {}) {
  const core = createStubCore();
  const ccall = core.ccall;
  let contextSize = 0;
  let model;
  let projector;
  let calls = 0;
  let metadataCalls = 0;
  core.backendLabels = '["WebGPU", "CPU"]';
  const clear = () => {
    contextSize = 0;
    model = projector = undefined;
  };
  core._llamadart_webgpu_state_context_json = () => {};
  core._llamadart_webgpu_js_model_fs_heap_resident_bytes = () => {};
  core.llamadartRetire = clear;
  core.ccall = (name, result, types, args) => {
    calls++;
    switch (name) {
      case 'llamadart_webgpu_probe': return 1;
      case 'llamadart_webgpu_backends_json': return core.backendLabels;
      case 'llamadart_webgpu_supports_pthreads': return 1;
      case 'llamadart_webgpu_js_model_fs_heap_resident_bytes': return heapResident && model ? 65536 : 0;
      case 'llamadart_webgpu_get_context_size': return contextSize;
      case 'llamadart_webgpu_model_meta_json':
        metadataCalls++;
        if (core.trapOnMetadata) throw new WebAssembly.RuntimeError('metadata trap');
        return model ? JSON.stringify({ 'general.name': model }) : unloadedMetadata;
      case 'llamadart_webgpu_state_context_json':
        return contextSize ? JSON.stringify({
          runtimeBuild: 'fixture-build', sessionFormatVersion: 9, contextSize,
          typeK: 'f16', typeV: 'f16', flashAttn: 'auto', nSeqMax: 1, kvUnified: false,
          swaFull: true, ropeFreqBase: 0, ropeFreqScale: 0,
        }) : '';
      case 'llamadart_webgpu_tokenize_bytes_to_json':
        if (core.trap) throw new WebAssembly.RuntimeError('fixture trap');
        break;
      case 'llamadart_webgpu_load_model':
        if (args[0].endsWith('/busy.gguf')) return -2;
        clear();
        if (args[0].endsWith('/invalid-header.gguf')) return -2;
        if (args[0].endsWith('/invalid.gguf')) return -3;
        contextSize = args[1];
        model = args[0].split('/').at(-1).replace('.gguf', '');
        return 0;
      case 'llamadart_webgpu_load_model_from_url':
        assert.match(args[0], /\/missing\.gguf$/);
        clear();
        return -3;
      case 'llamadart_webgpu_free_model':
      case 'llamadart_webgpu_shutdown':
        clear();
        return 0;
      case 'llamadart_webgpu_mmproj_load': {
        const filename = args[0].split('/').at(-1);
        const refused = /^refused-([124])\.gguf$/.exec(filename);
        if (refused) return -Number(refused[1]);
        projector = undefined;
        if (filename === 'invalid.gguf') return -3;
        projector = filename;
        return 0;
      }
      case 'llamadart_webgpu_mmproj_supports_vision':
        return Number(projector === 'vision.gguf' || projector === 'both.gguf');
      case 'llamadart_webgpu_mmproj_supports_audio':
        return Number(projector === 'audio.gguf' || projector === 'both.gguf');
      case 'llamadart_webgpu_mmproj_free':
        projector = undefined;
        return 0;
    }
    return ccall(name, result, types, args);
  };
  return { core, calls: () => calls, metadataCalls: () => metadataCalls };
}

function stubExternalStaging(core, onLoad) {
  const mounts = new Map();
  let nextMount = 1;
  let reader;
  for (const name of [
    'js_model_fs_api_version', 'js_model_fs_mount_id', 'mount_js_model_fs',
    'unmount_js_model_fs', 'js_model_fs_prealloc_next', 'js_model_fs_open_direct',
    'js_model_fs_close_direct', 'js_model_fs_consume_oom_bytes',
    'js_model_fs_allocated_bytes', 'js_model_fs_release_mount_chunks',
    'js_model_fs_open_external',
  ]) {
    core['_llamadart_webgpu_' + name] = () => {};
  }
  core.llamadartJsModelFsWriteDirect = (handle, chunk) => chunk.byteLength;
  core.llamadartJsModelFsBindExternal = (handle, mountId, boundReader) => {
    reader = boundReader;
    return 0;
  };
  core.FS.lstat = (path) => {
    if (!mounts.has(path)) throw Object.assign(new Error('No such file'), { errno: 44 });
    return {};
  };
  core.FS.rmdir = () => {};
  const ccall = core.ccall;
  core.ccall = (name, result, types, args) => {
    switch (name) {
      case 'llamadart_webgpu_js_model_fs_api_version': return 5;
      case 'llamadart_webgpu_mount_js_model_fs':
        mounts.set(args[0], nextMount++);
        return 0;
      case 'llamadart_webgpu_unmount_js_model_fs':
        mounts.delete(args[0]);
        reader?.close();
        return 0;
      case 'llamadart_webgpu_js_model_fs_mount_id': return mounts.get(args[0]) ?? 0;
      case 'llamadart_webgpu_js_model_fs_open_external': return 1;
      case 'llamadart_webgpu_js_model_fs_close_direct': return 0;
      case 'llamadart_webgpu_load_model':
        if (args[0].startsWith('/jsmodels-')) onLoad(reader);
        break;
    }
    return ccall(name, result, types, args);
  };
}

function minimalGguf() {
  const header = Buffer.alloc(24);
  header.write('GGUF', 0);
  header.writeUInt32LE(3, 4);
  return header;
}

function direct(t, core) {
  const bridge = new LlamaWebGpuBridge({
    disableWorker: true, jsBackedModelStaging: false, coreModuleFactory: async () => core, logLevel: 0,
  });
  t.after(() => bridge.dispose());
  return bridge;
}

async function withWorker(core, run) {
  await withStubWorkerEnvironment(async ({ workers }) => {
    const bridge = createRealWorkerBridge({ logLevel: 0 });
    const previousSelf = globalThis.self;
    const worker = workers[0];
    const host = {
      postMessage: (data) => worker.onmessage({ data: structuredClone(data) }),
    };
    globalThis.self = host;
    try {
      installBridgeWorkerHost();
      await host.onmessage({ data: {
        ...worker.posted[0],
        config: { ...worker.posted[0].config, coreModuleFactory: async () => core },
      } });
      worker.postMessage = (data) => host.onmessage({ data: structuredClone(data) });
      await run(bridge, worker);
    } finally {
      try {
        await bridge.dispose();
      } finally {
        if (previousSelf === undefined) delete globalThis.self;
        else globalThis.self = previousSelf;
      }
    }
  });
}

function mockDownloads(t, beforeMissing = () => {}) {
  t.mock.method(globalThis, 'fetch', async (url) => {
    const name = String(url).split('/').at(-1);
    if (name === 'missing.gguf') {
      beforeMissing();
      return new Response(null, { status: 404, statusText: 'Not Found' });
    }
    const bytes = name === 'model-b.gguf' ? 5 : 3;
    return new Response(new Uint8Array(bytes), { headers: { 'content-length': String(bytes) } });
  });
}

function assertGetters(bridge, {
  contextSize = 0, model, bytes = contextSize ? '3' : '0',
  gpuActive = false, vision = false, audio = false,
} = {}) {
  const metadata = bridge.getModelMetadata();
  assert.deepEqual({
    contextSize: bridge.getContextSize(),
    gpuActive: bridge.isGpuActive(),
    backendName: bridge.getBackendName(),
    vision: bridge.supportsVision(),
    audio: bridge.supportsAudio(),
    model: metadata['general.name'],
    bytes: metadata[key('model_bytes')],
  }, {
    contextSize, gpuActive, backendName: gpuActive ? 'WebGPU, CPU' : 'WASM (Prototype bridge)',
    vision, audio, model, bytes: bytes ?? undefined,
  });
  if (bytes !== null) assert.equal(metadata[key('mmproj_loaded')], vision || audio ? '1' : '0');
}

const modelA = { contextSize: 128, model: 'model-a' };
const modelB = { contextSize: 512, model: 'model-b', bytes: '5', gpuActive: true };

test('direct getters start unloaded', async (t) => {
  const { core, calls } = modelCore();
  const bridge = direct(t, core);
  assertGetters(bridge);
  await bridge.preflightCore();
  const before = calls();
  assertGetters(bridge);
  assert.equal(calls(), before);
});

test('an unloaded runtime reports CPU defaults even after probing an available GPU', async (t) => {
  const { core } = modelCore();
  const bridge = direct(t, core);
  const runtime = bridge._runtime;
  assert.equal(await runtime._probeBackends(), true);
  assert.equal(runtime.isGpuActive(), false);
  assert.equal(runtime.getBackendName(), 'WASM (Prototype bridge)');
  assertGetters(bridge);
});

test('unloaded metadata capture skips stale native model metadata', async (t) => {
  const { core, metadataCalls } = modelCore({ unloadedMetadata: '{"general.name":"stale"}' });
  const bridge = direct(t, core);
  await bridge.preflightCore();
  assert.equal(metadataCalls(), 0);
  assertGetters(bridge);
});

test('worker getters stay unloaded through preflight', async () => {
  const { core } = modelCore();
  await withWorker(core, async (bridge) => {
    assertGetters(bridge, { bytes: null });
    await bridge.preflightCore();
    assertGetters(bridge);
    assert.equal(bridge.getModelMetadata()[key('core_variant')], 'wasm32');
    assert.equal(bridge.getModelMetadata()[key('execution')], 'worker');
  });
});

test('backend name stays unloaded when disposal races failed worker recovery', async (t) => {
  const { core: workerCore } = modelCore();
  const { core: fallbackCore } = modelCore();
  const shutdownStarted = Promise.withResolvers();
  const finishShutdown = Promise.withResolvers();
  const ccall = fallbackCore.ccall;
  fallbackCore.ccall = (name, result, types, args) => {
    if (name === 'llamadart_webgpu_load_model') return -3;
    if (name === 'llamadart_webgpu_shutdown') {
      shutdownStarted.resolve();
      return finishShutdown.promise;
    }
    return ccall(name, result, types, args);
  };
  mockDownloads(t);
  await withWorker(workerCore, async (bridge, worker) => {
    // Installing the direct factory earlier would prevent worker startup.
    bridge._config.coreModuleFactory = async () => fallbackCore;
    await load(bridge, 'model-a', 128, 99);
    assert.equal(bridge.getBackendName(), 'WebGPU, CPU');
    const postMessage = worker.postMessage;
    worker.postMessage = (message) => {
      if (message.method === 'tokenize') {
        worker.onerror({ message: 'Bridge worker crashed' });
        return;
      }
      return postMessage(message);
    };
    const active = bridge.tokenize('alpha').catch((error) => ({
      error,
      backendName: bridge.getBackendName(),
    }));
    const queued = assert.rejects(bridge.tokenize('beta'), /disposed/i);
    let disposal;
    try {
      const earlyResult = await Promise.race([shutdownStarted.promise, active]);
      assert.equal(earlyResult, undefined, 'fallback must enter native shutdown before rejecting');
      disposal = bridge.dispose();
    } finally {
      finishShutdown.resolve();
      await Promise.allSettled([active, queued, disposal]);
    }
    const { error, backendName } = await active;
    assert.match(error.message, /Failed to load GGUF model/);
    assert.equal(backendName, 'WASM (Prototype bridge)');
    await queued;
    await disposal;
    assert.equal(bridge.getBackendName(), 'WASM (Prototype bridge)');
  });
});

for (const worker of [false, true]) {
  for (const [name, message] of [['missing', /404/], ['invalid', /Failed to load GGUF model/]]) {
    test(`${worker ? 'worker' : 'direct'} getters clear after ${name} replacement`, async (t) => {
      const { core } = modelCore();
      mockDownloads(t);
      const run = async (bridge) => {
        await load(bridge, 'model-a', 128, 99);
        await loadProjector(bridge, 'vision');
        assertGetters(bridge, { ...modelA, gpuActive: true, vision: true });
        await assert.rejects(load(bridge, name, 256, 99), message);
        assertGetters(bridge);
        assert.match(bridge.getModelMetadata()[key('runtime_notes')], /previous_model_released/);
      };
      if (worker) await withWorker(core, run);
      else await run(direct(t, core));
    });
  }
}

test('failure before releasing a CPU model preserves its backend and context', async (t) => {
  const { core } = modelCore();
  mockDownloads(t);
  const bridge = direct(t, core);
  await load(bridge, 'model-a', 128);
  core.backendLabels = '["CPU"]';
  await assert.rejects(bridge.loadModelFromUrl('', { nGpuLayers: 99 }), /Model URL is empty/);
  assertGetters(bridge, modelA);
  // The facade reads the shared snapshot even if its runtime lost the backend state.
  assertGetters(bridge._runtime, modelA);
  assert.equal(bridge._runtime.getModelMetadata()[key('backends')], 'WebGPU,CPU');
});

test('retirement clears loaded getters and preserves retirement diagnostics', async (t) => {
  const { core, calls } = modelCore();
  mockDownloads(t);
  const bridge = direct(t, core);
  const peer = direct(t, core);
  await load(bridge, 'model-a', 128, 99);
  await peer.preflightCore();
  assertGetters(peer, { ...modelA, gpuActive: true });
  core.trap = true;
  await assert.rejects(bridge.tokenize('hello'), /fixture trap/);
  const before = calls();
  for (const instance of [bridge, peer]) {
    assertGetters(instance);
    assert.match(instance.getModelMetadata()[key('runtime_notes')], /core_retired/);
  }
  assert.equal(calls(), before);
});

test('retirement during snapshot capture clears the facade immediately', async (t) => {
  const { core } = modelCore();
  mockDownloads(t);
  const bridge = direct(t, core);
  await load(bridge, 'model-a', 128);
  core.trapOnMetadata = true;
  assert.equal((await bridge.getStateIdentity()).contextSize, 128);
  assertGetters(bridge);
  assert.match(bridge.getModelMetadata()[key('runtime_notes')], /core_retired/);
});

test('shared-core getters follow model, projector, and teardown without entering Wasm', async (t) => {
  const { core, calls } = modelCore();
  const first = direct(t, core);
  const second = direct(t, core);
  const observer = direct(t, core);
  const check = (bridges, expected) => {
    const before = calls();
    for (const bridge of bridges) assertGetters(bridge, expected);
    assert.equal(calls(), before);
  };
  let duringDownload;
  mockDownloads(t, () => duringDownload?.());
  await load(first, 'model-a', 128);
  await loadProjector(first, 'vision');
  await observer.preflightCore();
  check([first, observer], { ...modelA, vision: true });
  await assert.rejects(observer.getStateIdentity(), /No model loaded/);

  await load(second, 'model-b', 512, 99);
  check([first, second, observer], modelB);
  assert.equal((await first.getStateIdentity()).contextSize, 512);
  check([first], modelB);

  await loadProjector(second, 'audio');
  check([first, second, observer], { ...modelB, audio: true });
  // A bridge with a stale local projector path can still unload the live projector.
  await first.unloadMultimodalProjector();
  check([first, second, observer], modelB);
  await loadProjector(second, 'audio');
  await assert.rejects(loadProjector(second, 'invalid'), /Failed to load multimodal projector/);
  check([first, second, observer], modelB);

  duringDownload = () => check([first, second, observer]);
  await assert.rejects(load(second, 'missing', 1024), /404/);
  check([first, second, observer]);
  await load(second, 'model-b', 512, 99);
  check([first, observer], modelB);
  await second.dispose();
  check([first, observer]);

  const firstRuntime = first._runtime;
  await first.dispose();
  const third = direct(t, core);
  await load(third, 'model-c', 768);
  check([first], { bytes: null });
  check([observer], { contextSize: 768, model: 'model-c' });
  // Exercise the lifecycle guard independently of disposal clearing the runtime.
  first._runtime = firstRuntime;
  try {
    check([first], { bytes: null });
  } finally {
    first._runtime = null;
  }
});

test('shared non-heap model survives a fetch failure but clears on native failure', async (t) => {
  const { core } = modelCore({ heapResident: false });
  const first = direct(t, core);
  const second = direct(t, core);
  mockDownloads(t);
  await load(first, 'model-a', 128);
  await assert.rejects(load(second, 'missing', 512), /404/);
  assertGetters(first, modelA);
  assertGetters(second, modelA);
  // Both native failures return -2, but only a bad GGUF destroys the old context.
  await assert.rejects(load(second, 'busy', 512), /Failed to load GGUF model/);
  assertGetters(first, modelA);
  assertGetters(second, modelA);
  await assert.rejects(load(second, 'invalid-header', 512), /Failed to load GGUF model/);
  assertGetters(first);
  assertGetters(second);
});

test('projector load refusals preserve the live projector across direct bridges', async (t) => {
  const { core } = modelCore();
  mockDownloads(t);
  const first = direct(t, core);
  const peer = direct(t, core);
  await load(first, 'model-a', 128);
  await loadProjector(first, 'vision');
  await peer.preflightCore();
  for (const code of [1, 2, 4]) {
    await assert.rejects(loadProjector(first, 'refused-' + code), /Failed to load multimodal projector/);
    assertGetters(first, { ...modelA, vision: true });
    assertGetters(peer, { ...modelA, vision: true });
  }
});

for (const code of ['MODEL_READ_FAILED', 'MODEL_SOURCE_CHANGED']) {
  test(`shared getters clear when native load succeeds but caller source reports ${code}`, async (t) => {
    const { core } = modelCore({ heapResident: false });
    mockDownloads(t);
    const first = direct(t, core);
    const second = direct(t, core);
    const bytes = minimalGguf();
    let lastModified = 100;
    const source = code === 'MODEL_READ_FAILED' ? new Blob([bytes]) : {
      kind: 'file',
      getFile: async () => new File([bytes], 'model.gguf', { lastModified }),
    };
    stubExternalStaging(core, (reader) => {
      if (code === 'MODEL_READ_FAILED') {
        reader.failure = { code: 5, error: new Error('Blob is damaged') };
      } else {
        lastModified++;
      }
    });
    await load(first, 'model-a', 128);
    await assert.rejects(
      second.loadModelFromSource(source, { useCache: false, forceRemoteFetchBackend: false }),
      (error) => error instanceof ModelStagingError && error.code === code,
    );
    assertGetters(first);
    assertGetters(second);
  });
}

test('shared getters clear after fetch-backed native load destroys the previous model', async (t) => {
  const { core } = modelCore({ heapResident: false });
  mockDownloads(t);
  const first = direct(t, core);
  const second = direct(t, core);
  await load(first, 'model-a', 128, 99);
  t.mock.method(second._runtime, '_isWorkerRuntime', () => true);
  await assert.rejects(second.loadModelFromUrl(origin + 'missing.gguf', {
    nCtx: 256, nGpuLayers: 99, useCache: false, forceRemoteFetchBackend: true, modelBytesHint: 16,
  }), /404/);
  assertGetters(first);
  assertGetters(second);
});

test('a failed load clears stale runtime state after a peer released the shared model', async (t) => {
  const { core } = modelCore();
  mockDownloads(t);
  const first = direct(t, core);
  const second = direct(t, core);
  await load(first, 'model-a', 128, 99);
  await loadProjector(first, 'both');
  assertGetters(first._runtime, { ...modelA, gpuActive: true, vision: true, audio: true });
  await assert.rejects(load(second, 'missing', 256), /404/);
  await assert.rejects(first.loadModelFromUrl('', { nGpuLayers: 99 }), /Model URL is empty/);
  assertGetters(first._runtime);
});

test('the shared model owner keeps peer projector updates when capturing runtime metadata', async (t) => {
  const { core } = modelCore();
  mockDownloads(t);
  const first = direct(t, core);
  const second = direct(t, core);
  await load(first, 'model-a', 128);
  await load(second, 'model-b', 512, 99);
  await load(first, 'model-a', 128);
  await loadProjector(second, 'vision');
  await first.getStateIdentity();
  assertGetters(first, { ...modelA, vision: true });
  await loadProjector(first, 'audio');
  await second.unloadMultimodalProjector();
  await first.getStateIdentity();
  assertGetters(first, modelA);
});
