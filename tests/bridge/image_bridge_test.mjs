import assert from 'node:assert/strict';
import { afterEach, beforeEach, test } from 'node:test';

import { LlamaWebGpuImageBridge } from '../../js/src/llama_webgpu_image_bridge.js';
import { createImageWorkerHost } from '../../js/src/image_worker_host.ts';
import { opfsModelReader } from '../../js/src/internal/external_model_reader.ts';
import { probeImageGenerationCapabilities } from '../../js/src/internal/image_capabilities.ts';

// The image facade, its real worker host and the OPFS store over in-memory
// fakes of OPFS, Web Locks, WebGPU and the stable-diffusion.cpp core.

class FakeSyncHandle {
  constructor(file) { this.file = file; }
  read(buffer, { at }) {
    const bytes = this.file.bytes.subarray(at, at + buffer.byteLength);
    buffer.set(bytes);
    this.file.reads += 1;
    globalThis.__fakeSdCoreState?.syncReads.push(buffer.byteLength);
    return bytes.byteLength;
  }
  write(buffer, { at }) {
    if (at + buffer.byteLength > this.file.bytes.byteLength) {
      const grown = new Uint8Array(at + buffer.byteLength);
      grown.set(this.file.bytes);
      this.file.bytes = grown;
    }
    this.file.bytes.set(buffer, at);
    return buffer.byteLength;
  }
  truncate(size) { this.file.bytes = this.file.bytes.slice(0, size); }
  getSize() { return this.file.bytes.byteLength; }
  flush() {}
  close() {}
}

class FakeFileHandle {
  constructor(name) {
    this.kind = 'file';
    this.name = name;
    this.file = { bytes: new Uint8Array(0), reads: 0 };
  }
  async getFile() { return new Blob([this.file.bytes]); }
  async createSyncAccessHandle() { return new FakeSyncHandle(this.file); }
  async createWritable() {
    const parts = [];
    return {
      write: async (data) => { parts.push(typeof data === 'string' ? new TextEncoder().encode(data) : data); },
      close: async () => { this.file.bytes = new Uint8Array(await new Blob(parts).arrayBuffer()); },
      abort: async () => {},
    };
  }
}

class FakeDirectory {
  constructor() { this.entries = new Map(); }
  async getDirectoryHandle(name, { create = false } = {}) {
    if (!this.entries.has(name)) {
      if (!create) throw new DOMException('missing', 'NotFoundError');
      this.entries.set(name, new FakeDirectory());
    }
    return this.entries.get(name);
  }
  async getFileHandle(name, { create = false } = {}) {
    if (!this.entries.has(name)) {
      if (!create) throw new DOMException('missing', 'NotFoundError');
      this.entries.set(name, new FakeFileHandle(name));
    }
    return this.entries.get(name);
  }
  async removeEntry(name) {
    if (!this.entries.delete(name)) throw new DOMException('missing', 'NotFoundError');
  }
  async *keys() { yield* this.entries.keys(); }
}

function fakeLocks() {
  const held = new Map();
  return {
    held,
    request(name, { mode, ifAvailable }, callback) {
      const current = held.get(name);
      const free = !current || (mode === 'shared' && current.mode === 'shared');
      if (!free) return Promise.resolve(callback(null));
      held.set(name, { mode, count: (current?.count ?? 0) + 1 });
      return Promise.resolve(callback({ name, mode })).finally(() => {
        const entry = held.get(name);
        if (--entry.count === 0) held.delete(name);
      });
    },
  };
}

// The stable-diffusion.cpp core as llamadart_sd_webgpu_* exports.
function fakeCore(state) {
  const files = new Map();
  const handles = new Map();
  let nextHandle = 1;
  let progress = { stage: '', completed: 0, total: 0 };
  let cancelled = false;
  let lastError = '';
  const module = {
    HEAPU8: new Uint8Array(1024),
    FS: {
      unlink(path) {
        const reader = files.get(path);
        if (!reader) throw new Error('ENOENT');
        files.delete(path);
        reader.close();
      },
    },
    llamadartJsModelFsBindExternal(handle, mountId, reader) {
      assert.equal(mountId, 7);
      files.set(handles.get(handle), reader);
      return 0;
    },
    ccall(name, _ret, _types, args) {
      state.calls.push(name);
      switch (name) {
        case 'llamadart_sd_webgpu_api_version': return state.apiVersion ?? 1;
        case 'llamadart_webgpu_mount_js_model_fs': return 0;
        case 'llamadart_webgpu_js_model_fs_mount_id': return 7;
        case 'llamadart_webgpu_js_model_fs_open_external': handles.set(nextHandle, args[0]); return nextHandle++;
        case 'llamadart_webgpu_js_model_fs_close_direct': return undefined;
        case 'llamadart_sd_webgpu_last_error': return lastError;
        case 'llamadart_sd_webgpu_progress_json': return JSON.stringify({ ...progress, cancel_requested: cancelled });
        case 'llamadart_sd_webgpu_request_cancel': cancelled = true; return undefined;
        case 'llamadart_sd_webgpu_free': return Promise.resolve();
        case 'llamadart_sd_webgpu_load': return (async () => {
          const request = JSON.parse(args[0]);
          if (state.loadRc) {
            lastError = 'bad model';
            return state.loadRc;
          }
          state.loadRequest = request;
          const reader = files.get(request.model_path);
          const head = new Uint8Array(4);
          await reader.read(0, 4, (bytes) => head.set(bytes));
          state.modelHead = Array.from(head);
          return 0;
        })();
        case 'llamadart_sd_webgpu_generate': return (async () => {
          const request = JSON.parse(args[0]);
          if (request.prompt === 'trap') throw new WebAssembly.RuntimeError('unreachable');
          state.generateRequest = request;
          cancelled = false;
          lastError = '';
          for (let step = 1; step <= request.steps; step += 1) {
            if (cancelled) {
              lastError = 'generation cancelled';
              return null;
            }
            progress = { stage: 'sampling', completed: step, total: request.steps };
            // The real core yields to the event loop while it waits on the GPU.
            await new Promise((resolve) => setTimeout(resolve, 80));
          }
          if (cancelled) {
            lastError = 'generation cancelled';
            return null;
          }
          progress = { stage: 'vae_decode', completed: 0, total: 0 };
          await new Promise((resolve) => setTimeout(resolve, 80));
          module.HEAPU8.set([1, 2, 3, 4, 5, 6], 100);
          return JSON.stringify({ width: 1, height: 2, channels: 3, data: 100, bytes: 6, seed: request.seed ?? 42 });
        })();
        default: throw new Error(`unexpected ccall ${name}`);
      }
    },
  };
  return module;
}

const savedGlobals = {};
const GLOBALS = ['navigator', 'crossOriginIsolated', 'Worker', 'FileSystemFileHandle', 'fetch', '__fakeSdCoreFactory', '__fakeSdCoreState'];
let testNumber = 0;
let state;

function adapter({ shaderF16 = true } = {}) {
  return {
    features: new Set(shaderF16 ? ['shader-f16'] : []),
    limits: { maxBufferSize: 4096, maxStorageBufferBindingSize: 2048 },
    info: { vendor: 'test', architecture: 'fake', isFallbackAdapter: false },
  };
}

class FakeWorker {
  constructor(url, options) {
    state.workers.push(this);
    this.url = url;
    this.options = options;
    // Like a browser, a terminated worker neither receives nor sends messages.
    this.host = createImageWorkerHost((message, transfer = []) => {
      if (this.terminated) return;
      const copy = structuredClone(message, { transfer });
      setTimeout(() => { if (!this.terminated) this.onmessage?.({ data: copy }); }, 0);
    });
    if (state.startupError) {
      setTimeout(() => this.onerror?.({ message: state.startupError, preventDefault() {} }), 0);
    }
  }
  postMessage(message) {
    if (this.terminated || state.startupError) return;
    const copy = structuredClone(message);
    setTimeout(() => { if (!this.terminated) void this.host(copy); }, 0);
  }
  terminate() { this.terminated = true; }
}

function setGlobal(name, value) {
  Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
}

// A distinct module per test, so an import that never calls the factory still counts.
let coreUrl;
const coreModuleSource = (n) => `globalThis.__fakeSdCoreState.moduleLoads += 1; // ${n}
export default (options) => globalThis.__fakeSdCoreFactory(options);`;
const MODEL_BYTES = Uint8Array.from({ length: 1000 }, (_, i) => i % 251);

beforeEach(() => {
  for (const name of GLOBALS) savedGlobals[name] = Object.getOwnPropertyDescriptor(globalThis, name);
  state = { calls: [], syncReads: [], workers: [], coreImports: 0, moduleLoads: 0, fetches: [], adapter: adapter() };
  setGlobal('__fakeSdCoreState', state);
  coreUrl = `data:text/javascript,${encodeURIComponent(coreModuleSource(testNumber += 1))}`;
  const root = new FakeDirectory();
  state.root = root;
  state.locks = fakeLocks();
  setGlobal('navigator', {
    gpu: { requestAdapter: async () => state.adapter },
    storage: { getDirectory: async () => root },
    locks: state.locks,
  });
  setGlobal('crossOriginIsolated', true);
  setGlobal('Worker', FakeWorker);
  setGlobal('FileSystemFileHandle', FakeFileHandle);
  setGlobal('fetch', async (url) => {
    state.fetches.push(String(url));
    if (!String(url).endsWith('.gguf')) return new Response('missing', { status: 404 });
    return new Response(MODEL_BYTES, { headers: { 'content-length': String(MODEL_BYTES.byteLength) } });
  });
  setGlobal('__fakeSdCoreFactory', async () => {
    state.coreImports += 1;
    return fakeCore(state);
  });
});

afterEach(() => {
  for (const name of GLOBALS) {
    if (savedGlobals[name]) Object.defineProperty(globalThis, name, savedGlobals[name]);
    else delete globalThis[name];
  }
});

const newBridge = () => new LlamaWebGpuImageBridge({ coreModuleUrl: coreUrl, workerUrl: 'https://example.test/w.js' });
const MODEL = 'https://example.test/models/model.gguf';

async function rejection(promise) {
  try {
    await promise;
  } catch (error) {
    return error;
  }
  assert.fail('expected a rejection');
}

test('capabilities report support only with WebGPU, shader-f16, isolation, Worker and OPFS', async () => {
  const supported = await probeImageGenerationCapabilities();
  assert.equal(supported.supported, true);
  assert.deepEqual(supported.unsupportedReasons, []);
  assert.deepEqual(supported.adapter, {
    shaderF16: true, isFallbackAdapter: false, vendor: 'test', architecture: 'fake',
    limits: { maxBufferSize: 4096, maxStorageBufferBindingSize: 2048 },
  });
  assert.equal(supported.upstream.commit, '5dcfa79801213f23e27b3e83617350ebb8ea93aa');

  state.adapter = adapter({ shaderF16: false });
  const noF16 = await probeImageGenerationCapabilities();
  assert.equal(noF16.supported, false);
  assert.deepEqual(noF16.unsupportedReasons, ['SHADER_F16_UNAVAILABLE']);
  assert.equal(noF16.adapter.shaderF16, false);

  state.adapter = null;
  assert.deepEqual((await probeImageGenerationCapabilities()).unsupportedReasons, ['WEBGPU_ADAPTER_UNAVAILABLE']);
  navigator.gpu.requestAdapter = async () => { throw new Error('lost'); };
  assert.deepEqual((await probeImageGenerationCapabilities()).unsupportedReasons, ['WEBGPU_ADAPTER_UNAVAILABLE']);

  delete navigator.gpu;
  setGlobal('crossOriginIsolated', false);
  setGlobal('Worker', undefined);
  delete navigator.locks;
  const nothing = await probeImageGenerationCapabilities();
  assert.deepEqual(nothing.unsupportedReasons, [
    'WEBGPU_UNAVAILABLE', 'CROSS_ORIGIN_ISOLATION_REQUIRED', 'WORKER_UNAVAILABLE', 'OPFS_UNAVAILABLE',
  ]);
  assert.equal(nothing.adapter, null);
  assert.equal(nothing.worker, false);
  assert.equal(nothing.opfs, false);
});

test('a worker needs OPFS sync access handles; a page only OPFS', async () => {
  setGlobal('FileSystemFileHandle', class {});
  assert.equal((await probeImageGenerationCapabilities()).supported, true);
  assert.deepEqual((await probeImageGenerationCapabilities(globalThis, { syncAccess: true })).unsupportedReasons, ['OPFS_UNAVAILABLE']);
});

test('the capability probe and an unsupported load start no worker and import no core', async () => {
  state.adapter = adapter({ shaderF16: false });
  const bridge = newBridge();
  assert.equal((await bridge.getImageGenerationCapabilities()).supported, false);
  const error = await rejection(bridge.loadImageModel({ files: { model: MODEL } }));
  assert.equal(error.code, 'UNSUPPORTED');
  assert.deepEqual(error.unsupportedReasons, ['SHADER_F16_UNAVAILABLE']);
  assert.equal(state.workers.length, 0);
  assert.equal(state.moduleLoads, 0);
  assert.deepEqual(state.fetches, []);
});

test('the worker checks support itself before it imports the core', async () => {
  const replies = [];
  const host = createImageWorkerHost((message) => replies.push(message));
  await host({ type: 'init', coreModuleUrl: coreUrl, wasmUrl: '', cacheName: 'c' });
  state.adapter = adapter({ shaderF16: false });
  await host({ type: 'call', id: 1, method: 'load', args: [{ model: MODEL }] });
  assert.equal(replies.at(-1).error.code, 'UNSUPPORTED');
  assert.deepEqual(replies.at(-1).error.unsupportedReasons, ['SHADER_F16_UNAVAILABLE']);
  assert.equal(state.moduleLoads, 0);
});

test('prefetch, size and range reads go through OPFS in the worker', async () => {
  const bridge = newBridge();
  const progress = [];
  const first = await bridge.prefetchImageModel(MODEL, { progressCallback: (p) => progress.push(p) });
  assert.deepEqual(first, { url: MODEL, bytes: 1000, downloaded: true });
  assert.deepEqual(progress.at(-1), { url: MODEL, loaded: 1000, total: 1000 });
  assert.deepEqual(await bridge.prefetchImageModel(MODEL), { url: MODEL, bytes: 1000, downloaded: false });
  assert.equal(state.fetches.length, 1);
  assert.equal(await bridge.imageModelSize(MODEL), 1000);
  assert.equal(await bridge.imageModelSize('https://example.test/other.gguf'), null);
  assert.deepEqual(Array.from(await bridge.readImageModelRange(MODEL, 995, 5)), [242, 243, 244, 245, 246]);
  assert.equal((await rejection(bridge.readImageModelRange(MODEL, 996, 5))).name, 'RangeError');
  assert.equal((await rejection(bridge.readImageModelRange(MODEL, 0, 16 * 1024 * 1024 + 1))).name, 'RangeError');
  assert.equal((await rejection(bridge.readImageModelRange('https://example.test/x.gguf', 0, 1))).code, 'MODEL_NOT_PREFETCHED');
  assert.equal((await rejection(bridge.prefetchImageModel('https://example.test/x.bin'))).code, 'DOWNLOAD_FAILED');
  assert.equal(state.coreImports, 0);
  assert.equal(state.locks.held.size, 0);
  await bridge.dispose();
});

test('load mounts the OPFS files, generates, cancels between steps and unloads', async () => {
  const bridge = newBridge();
  assert.equal((await rejection(bridge.loadImageModel({ files: { model: MODEL } }))).code, 'MODEL_NOT_PREFETCHED');
  assert.equal(state.coreImports, 0);
  await bridge.prefetchImageModel(MODEL);

  const loaded = await bridge.loadImageModel({ files: { model: MODEL } });
  assert.deepEqual(loaded.files, { model: 1000 });
  assert.deepEqual(state.loadRequest, { model_path: '/sdmodels/model-model.gguf' });
  assert.deepEqual(state.modelHead, [0, 1, 2, 3]);
  assert.equal(state.locks.held.size, 1, 'a loaded model keeps its OPFS entry locked');
  assert.equal((await rejection(bridge.loadImageModel({ files: { model: MODEL } }))).code, 'MODEL_ALREADY_LOADED');

  const steps = [];
  const image = await bridge.generateImage(
    { prompt: 'fox', seed: 7, steps: 2, cfgScale: 1.5, negativePrompt: '' },
    { onProgress: (p) => steps.push(p) },
  );
  assert.deepEqual(state.generateRequest, { prompt: 'fox', negative_prompt: '', seed: 7, steps: 2, cfg_scale: 1.5 });
  assert.deepEqual({ ...image, generationMs: 0 }, {
    width: 1, height: 2, channels: 3, pixels: Uint8Array.of(1, 2, 3, 4, 5, 6), seed: 7, generationMs: 0,
  });
  assert.ok(steps.some((p) => p.stage === 'sampling' && p.completed === 2 && p.total === 2), JSON.stringify(steps));

  const controller = new AbortController();
  const cancelled = bridge.generateImage({ prompt: 'fox', steps: 4 }, {
    signal: controller.signal,
    onProgress: (p) => { if (p.completed >= 1) controller.abort(); },
  });
  assert.equal((await rejection(cancelled)).name, 'AbortError');
  assert.ok(state.calls.includes('llamadart_sd_webgpu_request_cancel'));

  const byMethod = bridge.generateImage({ prompt: 'fox', steps: 4 }, {
    onProgress: (p) => { if (p.completed >= 1) bridge.cancelImageGeneration(); },
  });
  assert.equal((await rejection(byMethod)).name, 'AbortError');
  assert.equal((await bridge.generateImage({ prompt: 'fox', steps: 1 })).width, 1);

  const running = bridge.generateImage({ prompt: 'fox', steps: 2 });
  assert.equal((await rejection(bridge.unloadImageModel())).code, 'BUSY');
  await running;
  await bridge.unloadImageModel();
  assert.equal(state.locks.held.size, 0, 'unload closes the OPFS readers');
  assert.equal((await rejection(bridge.generateImage({ prompt: 'fox' }))).code, 'NO_MODEL_LOADED');
  await bridge.loadImageModel({ files: { model: MODEL } });
  assert.equal(state.coreImports, 1, 'a reload reuses the core');
  await bridge.dispose();
  assert.equal(state.workers[0].terminated, true);
  assert.equal((await rejection(bridge.imageModelSize(MODEL))).code, 'DISPOSED');
  assert.equal((await rejection(bridge.unloadImageModel())).code, 'DISPOSED');
  assert.equal((await rejection(bridge.generateImage({ prompt: 'fox' }))).code, 'DISPOSED');
});

async function settlesWithin(promise, ms = 500) {
  let timer;
  const timeout = new Promise((resolve) => { timer = setTimeout(() => resolve('PENDING'), ms); });
  try {
    return await Promise.race([promise.then(() => 'RESOLVED', (error) => error), timeout]);
  } finally {
    clearTimeout(timer);
  }
}

test('dispose while the worker is starting rejects every waiting call with DISPOSED', async () => {
  const bridge = newBridge();
  const calls = [
    bridge.imageModelSize(MODEL),
    bridge.prefetchImageModel(MODEL),
    bridge.readImageModelRange(MODEL, 0, 1),
  ];
  await bridge.dispose();
  for (const call of calls) assert.equal((await settlesWithin(call)).code, 'DISPOSED');
  assert.equal(state.workers.length, 1);
  assert.equal(state.workers[0].terminated, true);
  assert.equal((await rejection(bridge.imageModelSize(MODEL))).code, 'DISPOSED');
  assert.equal(state.workers.length, 1, 'a disposed bridge starts no worker');
});

// _call awaits a started worker before posting; dispose() in that gap must
// still report DISPOSED, not that the worker stopped.
test('a call made after the worker is ready and disposed in the same turn rejects with DISPOSED', async () => {
  const bridge = newBridge();
  assert.equal(await bridge.imageModelSize(MODEL), null);
  const call = bridge.imageModelSize(MODEL);
  const disposed = bridge.dispose();
  assert.equal((await settlesWithin(call)).code, 'DISPOSED');
  await disposed;
  assert.equal(state.workers.length, 1);
  assert.equal(state.workers[0].terminated, true);
});

test('a worker that fails while starting rejects its calls and the next call starts a fresh worker', async () => {
  const bridge = newBridge();
  state.startupError = 'boom';
  const calls = [bridge.imageModelSize(MODEL), bridge.prefetchImageModel(MODEL)];
  for (const call of calls) {
    const error = await settlesWithin(call);
    assert.equal(error.code, 'WORKER_FAILED');
    assert.match(error.message, /boom/);
  }
  assert.equal(state.workers[0].terminated, true);
  state.startupError = undefined;
  assert.equal(await bridge.imageModelSize(MODEL), null);
  assert.equal(state.workers.length, 2);
  await bridge.dispose();
});

test('a failed core load and a missing second file release every OPFS reader', async () => {
  const bridge = newBridge();
  const TAESD = 'https://example.test/models/taesd.gguf';
  await bridge.prefetchImageModel(MODEL);
  state.loadRc = 3;
  const failed = await rejection(bridge.loadImageModel({ files: { model: MODEL } }));
  assert.equal(failed.code, 'MODEL_LOAD_FAILED');
  assert.match(failed.message, /bad model/);
  assert.equal(state.locks.held.size, 0, 'a rejected core load closes and unlinks its files');
  state.loadRc = 0;

  const missing = await rejection(bridge.loadImageModel({ files: { model: MODEL, taesd: TAESD } }));
  assert.equal(missing.code, 'MODEL_NOT_PREFETCHED');
  assert.equal(state.locks.held.size, 0, 'a reader opened before the missing file is closed');

  assert.deepEqual((await bridge.loadImageModel({ files: { model: MODEL } })).files, { model: 1000 });
  await bridge.dispose();
});

test('load reads the model through the read-ahead window', async () => {
  const bridge = newBridge();
  await bridge.prefetchImageModel(MODEL);
  await bridge.loadImageModel({ files: { model: MODEL } });
  assert.deepEqual(state.modelHead, [0, 1, 2, 3]);
  assert.deepEqual(state.syncReads, [1000], 'the 4-byte loader read is served by one window read');
  await bridge.dispose();
});

test('a pending generation rejects with DISPOSED when the bridge is disposed', async () => {
  const bridge = newBridge();
  await bridge.prefetchImageModel(MODEL);
  await bridge.loadImageModel({ files: { model: MODEL } });
  const pending = bridge.generateImage({ prompt: 'fox', steps: 4 });
  await new Promise((resolve) => setTimeout(resolve, 20));
  await bridge.dispose();
  assert.equal((await rejection(pending)).code, 'DISPOSED');
});

test('a core that traps is replaced by a fresh worker on the next call', async () => {
  const bridge = newBridge();
  await bridge.prefetchImageModel(MODEL);
  await bridge.loadImageModel({ files: { model: MODEL } });
  const error = await rejection(bridge.generateImage({ prompt: 'trap' }));
  assert.equal(error.code, 'WORKER_FAILED');
  assert.match(error.message, /unreachable/);
  assert.equal(state.workers[0].terminated, true);
  await bridge.loadImageModel({ files: { model: MODEL } });
  assert.equal(state.workers.length, 2);
  assert.equal((await bridge.generateImage({ prompt: 'fox', steps: 1 })).width, 1);
  await bridge.dispose();
});

test('requests are validated before they reach the worker', async () => {
  const bridge = newBridge();
  await assert.rejects(bridge.generateImage({ prompt: 3 }), TypeError);
  await assert.rejects(bridge.generateImage({ prompt: 'x', steps: 0 }), RangeError);
  await assert.rejects(bridge.generateImage({ prompt: 'x', width: 1.5 }), RangeError);
  await assert.rejects(bridge.generateImage({ prompt: 'x', cfgScale: Number.NaN }), RangeError);
  await assert.rejects(bridge.loadImageModel({ files: {} }), TypeError);
  await assert.rejects(bridge.readImageModelRange(MODEL, -1, 1), RangeError);
  assert.equal(state.workers.length, 0);
});

test('the OPFS reader serves small reads from its read-ahead window', () => {
  const file = { bytes: Uint8Array.from({ length: 100 }, (_, i) => i), reads: 0 };
  const reader = opfsModelReader(new FakeSyncHandle(file), 100, null, 32);
  const read = (offset, length) => {
    let out;
    reader.read(offset, length, (bytes) => { out = Array.from(bytes); });
    return out;
  };
  assert.deepEqual(read(0, 4), [0, 1, 2, 3]);
  assert.deepEqual(read(4, 4), [4, 5, 6, 7]);
  assert.deepEqual(read(28, 4), [28, 29, 30, 31]);
  assert.equal(file.reads, 1);
  assert.deepEqual(read(30, 4), [30, 31, 32, 33]);
  assert.equal(file.reads, 2);
  assert.deepEqual(read(96, 4), [96, 97, 98, 99]);
  assert.deepEqual(read(0, 40), Array.from({ length: 40 }, (_, i) => i), 'reads past the window go direct');
  assert.equal(file.reads, 4);
  let windowBuffer;
  reader.read(4, 4, (bytes) => { windowBuffer = bytes.buffer; });
  reader.close();
  assert.equal(windowBuffer.byteLength, 0, 'closing releases the read-ahead window');
});
