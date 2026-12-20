import assert from 'node:assert/strict';
import { afterEach, beforeEach, test } from 'node:test';

import { LlamaWebGpuImageBridge } from '../../js/src/llama_webgpu_image_bridge.js';
import { createImageWorkerHost } from '../../js/src/image_worker_host.ts';
import { opfsModelReader } from '../../js/src/internal/external_model_reader.ts';
import { probeImageGenerationCapabilities } from '../../js/src/internal/image_capabilities.ts';
import { PTHREAD_WORKER_HOOK } from '../../js/src/internal/worker_start.ts';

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
    const count = state.opfsWriteResult?.(buffer, at) ?? buffer.byteLength;
    if (!Number.isInteger(count) || count <= 0 || count > buffer.byteLength) return count;
    const end = at + count;
    if (end > this.file.bytes.byteLength) {
      const grown = new Uint8Array(end);
      grown.set(this.file.bytes);
      this.file.bytes = grown;
    }
    this.file.bytes.set(buffer.subarray(0, count), at);
    return count;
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
  let lastError = state.capabilitiesError ?? '';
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
    ccall(name, _ret, _types, args, options) {
      state.calls.push(name);
      state.onCall?.(name);
      switch (name) {
        case 'llamadart_sd_webgpu_api_version': return state.apiVersion ?? 1;
        case 'llamadart_sd_webgpu_capabilities_json':
          assert.equal(options?.async, true);
          return state.capabilities ? state.capabilities() : Promise.resolve(JSON.stringify(FULL_VAE_CAPABILITIES));
        case 'llamadart_webgpu_mount_js_model_fs': return state.mountRc ?? 0;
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

const FULL_VAE_CAPABILITIES = { api_version: 1, full_vae_decode: true };
const savedGlobals = {};
const GLOBALS = ['origin', 'navigator', 'crossOriginIsolated', 'Worker', 'FileSystemFileHandle', 'fetch', '__fakeSdCoreFactory', '__fakeSdCoreState'];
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
      const response = message.type === 'ready' ? state.ready ?? message : message;
      const copy = structuredClone(response, { transfer });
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
  assert.equal(supported.fullVaeDecode, true);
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
  assert.equal(nothing.fullVaeDecode, true);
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

test('Chromium image prefetch uses BYOB and preserves the OPFS bytes', async () => {
  navigator.userAgent = 'Mozilla/5.0 AppleWebKit/537.36 Chrome/141.0.0.0 Safari/537.36';
  const modes = [];
  setGlobal('fetch', async () => {
    const response = new Response(MODEL_BYTES);
    const getReader = response.body.getReader.bind(response.body);
    response.body.getReader = (options) => {
      modes.push(options?.mode ?? 'default');
      return getReader(options);
    };
    return response;
  });
  const bridge = newBridge();
  try {
    assert.deepEqual(await bridge.prefetchImageModel(MODEL), { url: MODEL, bytes: 1000, downloaded: true });
    assert.deepEqual(modes, ['byob']);
    assert.deepEqual(await bridge.readImageModelRange(MODEL, 0, MODEL_BYTES.length), MODEL_BYTES);
  } finally {
    await bridge.dispose();
  }
});

function trackDownloadBody() {
  let cancellations = 0;
  setGlobal('fetch', async () => {
    const body = new ReadableStream({
      type: 'bytes',
      start(controller) { controller.enqueue(MODEL_BYTES.slice()); },
      pull(controller) { controller.close(); },
      cancel() { cancellations += 1; },
    });
    return new Response(body, { headers: { 'content-length': String(MODEL_BYTES.byteLength) } });
  });
  return () => cancellations;
}

for (const [quota, usage, available] of [[10_000, 9_001, 999], [1_000, 1_200, 0]]) {
  test(`prefetch rejects before writing when the estimate leaves ${available} bytes available`, async () => {
    navigator.storage.estimate = async () => ({ quota, usage });
    const cancellations = trackDownloadBody();
    let writes = 0;
    state.opfsWriteResult = () => { writes += 1; };
    const bridge = newBridge();
    try {
      const error = await rejection(bridge.prefetchImageModel(MODEL));
      assert.equal(error.code, 'STORAGE_QUOTA_EXCEEDED');
      assert.match(error.message, /needs 1000 bytes/);
      assert.ok(error.message.includes(`${available} bytes available`));
      assert.match(error.message, /Free site storage or retry in a regular browser profile/);
      assert.equal(cancellations(), 1);
      assert.equal(writes, 0);
      assert.equal(state.root.entries.size, 0);
      assert.equal(state.locks.held.size, 0);
    } finally {
      await bridge.dispose();
    }
  });
}

test('prefetch accepts an exact quota fit and reuses the cached model even when the quota is full', async () => {
  let estimates = 0;
  navigator.storage.estimate = async () => {
    estimates += 1;
    return { quota: 10_000, usage: 9_000 };
  };
  const bridge = newBridge();
  try {
    assert.deepEqual(await bridge.prefetchImageModel(MODEL), { url: MODEL, bytes: 1000, downloaded: true });
    assert.equal(estimates, 1);
    navigator.storage.estimate = async () => {
      estimates += 1;
      return { quota: 10_000, usage: 10_000 };
    };
    assert.deepEqual(await bridge.prefetchImageModel(MODEL), { url: MODEL, bytes: 1000, downloaded: false });
    assert.equal(estimates, 1);
    assert.equal(state.fetches.length, 1);
  } finally {
    await bridge.dispose();
  }
});

const unavailableEstimate = async () => { throw new Error('unavailable'); };
for (const [label, estimate] of [
  ['missing', undefined],
  ['rejecting', unavailableEstimate],
  ['non-finite', async () => ({ quota: 0, usage: Infinity })],
  ['negative', async () => ({ quota: -1, usage: 0 })],
]) {
  test(`prefetch proceeds with a ${label} quota estimate`, async () => {
    navigator.storage.estimate = estimate;
    const bridge = newBridge();
    try {
      assert.deepEqual(await bridge.prefetchImageModel(MODEL), { url: MODEL, bytes: 1000, downloaded: true });
    } finally {
      await bridge.dispose();
    }
  });
}

for (const [label, headers] of [
  ['missing content length', {}],
  ['encoded content', { 'content-encoding': 'gzip', 'content-length': '200' }],
]) {
  test(`prefetch skips the quota estimate for ${label}`, async () => {
    let estimates = 0;
    navigator.storage.estimate = async () => {
      estimates += 1;
      return { quota: 0, usage: 0 };
    };
    setGlobal('fetch', async () => new Response(MODEL_BYTES, { headers }));
    const bridge = newBridge();
    try {
      assert.deepEqual(await bridge.prefetchImageModel(MODEL), { url: MODEL, bytes: 1000, downloaded: true });
      assert.equal(estimates, 0);
    } finally {
      await bridge.dispose();
    }
  });
}

test('prefetch aborts while awaiting the preflight quota estimate', async () => {
  const controller = new AbortController();
  const cancellations = trackDownloadBody();
  const fetch = globalThis.fetch;
  let workerSignal;
  setGlobal('fetch', async (url, { signal }) => {
    workerSignal = signal;
    return fetch(url);
  });
  navigator.storage.estimate = async () => {
    const aborted = new Promise((resolve) => workerSignal.addEventListener('abort', resolve, { once: true }));
    controller.abort();
    await aborted;
    return { quota: 0, usage: 0 };
  };
  let writes = 0;
  state.opfsWriteResult = () => { writes += 1; };
  const bridge = newBridge();
  try {
    const error = await rejection(bridge.prefetchImageModel(MODEL, { signal: controller.signal }));
    assert.equal(error.name, 'AbortError');
    assert.equal(cancellations(), 1);
    assert.equal(writes, 0);
    assert.equal(state.root.entries.size, 0);
    assert.equal(state.locks.held.size, 0);
  } finally {
    await bridge.dispose();
  }
});

test('Chromium image prefetch cancels the response body on a write-time quota exception', async () => {
  navigator.userAgent = 'Chrome/141.0.0.0';
  navigator.storage.estimate = async () => ({ quota: 10_737_418_240, usage: 0 });
  const cancellations = trackDownloadBody();
  let attempts = 0;
  state.opfsWriteResult = () => {
    attempts += 1;
    throw new DOMException('No space available for this operation', 'QuotaExceededError');
  };
  const bridge = newBridge();
  try {
    const error = await rejection(bridge.prefetchImageModel(MODEL));
    assert.equal(attempts, 1);
    assert.equal(error.code, 'STORAGE_QUOTA_EXCEEDED');
    assert.match(error.message, /OPFS model storage ran out of space/);
    assert.match(error.message, /Free site storage or retry in a regular browser profile/);
    assert.doesNotMatch(error.message, /No space available for this operation/);
    assert.equal(cancellations(), 1);
    const cache = state.root.entries.get('llamadart-model-cache-v1');
    assert.equal(cache.entries.get('files').entries.size, 0);
    assert.equal(state.locks.held.size, 0);
  } finally {
    await bridge.dispose();
  }
});

test('prefetch retries Chromium’s wrapped no-space result at the same offset after a partial write', async () => {
  navigator.userAgent = 'Chrome/141.0.0.0';
  navigator.storage.estimate = async () => ({ quota: 10_000, usage: 400 });
  const writes = [];
  state.opfsWriteResult = (buffer, at) => {
    writes.push([at, buffer.byteLength]);
    if (writes.length === 1) return 400;
    if (writes.length <= 3) return 0xfffffff8;
  };
  const bridge = newBridge();
  try {
    assert.deepEqual(await bridge.prefetchImageModel(MODEL), { url: MODEL, bytes: 1000, downloaded: true });
    assert.deepEqual(writes, [[0, 1000], [400, 600], [400, 600], [400, 600]]);
    assert.deepEqual(await bridge.readImageModelRange(MODEL, 0, MODEL_BYTES.length), MODEL_BYTES);
    assert.equal(state.fetches.length, 1);
  } finally {
    await bridge.dispose();
  }
});

const ampleQuota = async () => ({ quota: 10_000, usage: 0 });

test('prefetch resets the retry budget after a successful short write', async () => {
  navigator.userAgent = 'Chrome/141.0.0.0';
  navigator.storage.estimate = ampleQuota;
  const results = [400, 0xfffffff8, 0xfffffff8, 300, 0xfffffff8, 300];
  const writes = [];
  state.opfsWriteResult = (buffer, at) => {
    writes.push([at, buffer.byteLength]);
    return results[writes.length - 1];
  };
  const bridge = newBridge();
  try {
    assert.deepEqual(await bridge.prefetchImageModel(MODEL), { url: MODEL, bytes: 1000, downloaded: true });
    assert.deepEqual(writes, [[0, 1000], [400, 600], [400, 600], [400, 600], [700, 300], [700, 300]]);
    assert.deepEqual(await bridge.readImageModelRange(MODEL, 0, MODEL_BYTES.length), MODEL_BYTES);
  } finally {
    await bridge.dispose();
  }
});

test('prefetch aborts before retrying a wrapped no-space result', async () => {
  const controller = new AbortController();
  let workerSignal;
  setGlobal('fetch', async (_url, { signal }) => {
    workerSignal = signal;
    return new Response(MODEL_BYTES);
  });
  navigator.storage.estimate = async () => {
    const aborted = new Promise((resolve) => workerSignal.addEventListener('abort', resolve, { once: true }));
    controller.abort();
    await aborted;
    return ampleQuota();
  };
  let attempts = 0;
  state.opfsWriteResult = () => {
    if (++attempts === 1) return 0xfffffff8;
  };
  const bridge = newBridge();
  try {
    const error = await rejection(bridge.prefetchImageModel(MODEL, { signal: controller.signal }));
    assert.equal(error.name, 'AbortError');
    assert.equal(attempts, 1);
    assert.equal(state.locks.held.size, 0);
    assert.equal(await bridge.imageModelSize(MODEL), null);
  } finally {
    await bridge.dispose();
  }
});

const failQuota = () => { throw new DOMException('browser-private diagnostic', 'QuotaExceededError'); };
const wrappedNoSpace = () => 0xfffffff8;
for (const [label, estimate, failWrite, failedAttempts] of [
  ['a quota exception', ampleQuota, failQuota, 1],
  ['a wrapped no-space result with insufficient quota', async () => ({ quota: 10_000, usage: 9_001 }), wrappedNoSpace, 1],
  ['a wrapped no-space result without a quota estimate', undefined, wrappedNoSpace, 1],
  ['a wrapped no-space result when the quota estimate rejects', unavailableEstimate, wrappedNoSpace, 1],
  ['a wrapped no-space result that persists through the retry limit', ampleQuota, wrappedNoSpace, 3],
]) {
  test(`prefetch reports ${label} and allows a clean retry`, async () => {
    navigator.userAgent = 'Chrome/141.0.0.0';
    const bridge = newBridge();
    let attempts = 0;
    navigator.storage.estimate = estimate && (async () => attempts === 0 ? ampleQuota() : estimate());
    state.opfsWriteResult = () => {
      attempts += 1;
      if (attempts <= failedAttempts) return failWrite();
    };
    try {
      const error = await rejection(bridge.prefetchImageModel(MODEL));
      assert.equal(attempts, failedAttempts);
      assert.equal(error.code, 'STORAGE_QUOTA_EXCEEDED');
      assert.match(error.message, /OPFS model storage ran out of space/);
      assert.match(error.message, /Free site storage or retry in a regular browser profile/);
      assert.doesNotMatch(error.message, /browser-private diagnostic/);
      assert.equal(await bridge.imageModelSize(MODEL), null);
      const cache = state.root.entries.get('llamadart-model-cache-v1');
      assert.equal(cache.entries.get('files').entries.size, 0);
      assert.equal(state.locks.held.size, 0);

      navigator.storage.estimate = ampleQuota;
      assert.deepEqual(await bridge.prefetchImageModel(MODEL), { url: MODEL, bytes: 1000, downloaded: true });
    } finally {
      await bridge.dispose();
    }
  });
}

test('prefetch rejects other invalid OPFS write results without attributing them to storage space', async () => {
  navigator.storage.estimate = ampleQuota;
  const bridge = newBridge();
  let attempts = 0;
  state.opfsWriteResult = () => {
    if (++attempts === 1) return 0xfffffff7;
  };
  try {
    const error = await rejection(bridge.prefetchImageModel(MODEL));
    assert.equal(attempts, 1);
    assert.equal(error.code, 'DOWNLOAD_FAILED');
    assert.match(error.message, /OPFS model storage could not accept the download/);
  } finally {
    await bridge.dispose();
  }
});

test('prefetch preserves the generic OPFS error when write throws a non-quota exception', async () => {
  const bridge = newBridge();
  state.opfsWriteResult = () => { throw new DOMException('browser-private diagnostic', 'InvalidStateError'); };
  try {
    const error = await rejection(bridge.prefetchImageModel(MODEL));
    assert.equal(error.code, 'DOWNLOAD_FAILED');
    assert.equal(error.message, 'The image model download failed: OPFS model storage could not accept the download.');
  } finally {
    await bridge.dispose();
  }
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

for (const fullVaeDecode of [undefined, false, 'true', 1]) {
  test(`a stale worker handshake rejects all callers and allows retry: ${JSON.stringify(fullVaeDecode)}`, async () => {
    const bridge = newBridge();
    state.ready = fullVaeDecode === undefined ? { type: 'ready' } : { type: 'ready', fullVaeDecode };
    const first = await Promise.all([
      settlesWithin(bridge.prefetchImageModel(MODEL)),
      settlesWithin(bridge.imageModelSize(MODEL)),
    ]);
    const third = await settlesWithin(bridge.prefetchImageModel(MODEL));
    for (const error of [...first, third]) {
      assert.equal(error.code, 'WORKER_FAILED');
      assert.match(error.message, /full-VAE decode/);
    }
    assert.equal(state.workers.length, 2);
    assert.ok(state.workers.every((worker) => worker.terminated));
    assert.deepEqual(state.fetches, []);
    assert.equal(state.moduleLoads, 0);

    state.ready = undefined;
    assert.equal((await bridge.prefetchImageModel(MODEL)).downloaded, true);
    assert.equal(state.workers.length, 3);
    await bridge.dispose();
  });
}

test('late events from a stale worker do not stop its replacement', async () => {
  const bridge = newBridge();
  state.ready = { type: 'ready' };
  assert.equal((await settlesWithin(bridge.imageModelSize(MODEL))).code, 'WORKER_FAILED');
  const [stale] = state.workers;
  assert.equal(stale.terminated, true);

  state.ready = undefined;
  assert.equal(await bridge.imageModelSize(MODEL), null);
  const live = state.workers[1];
  const pending = bridge.imageModelSize(MODEL);
  await Promise.resolve();
  stale.onmessage({ data: { type: 'error', id: 2, error: { name: 'Error', message: 'late', code: 'WORKER_FAILED' } } });
  stale.onerror({ message: 'late', preventDefault() {} });
  assert.equal(await pending, null);
  assert.ok(!live.terminated);
  assert.equal(await bridge.imageModelSize(MODEL), null);
  assert.equal(state.workers.length, 2);
  await bridge.dispose();
});

for (const [cause, overrides, message] of [
  ['stale capabilities', { capabilities: () => JSON.stringify({ api_version: 1, text_to_image: true }) }, /does not report full-VAE decode support/],
  ['malformed capabilities JSON', { capabilities: () => '{' }, /does not report full-VAE decode support/],
  ['an empty capability result without a native error', { capabilities: () => '' }, /does not report full-VAE decode support/],
  ['a synchronous capability trap', { capabilities: () => { throw new WebAssembly.RuntimeError('capability trap'); } }, /could not start: capability trap/],
  ['an asynchronous capability trap', { capabilities: async () => { throw new WebAssembly.RuntimeError('async capability trap'); } }, /could not start: async capability trap/],
  ['a native capability failure', { capabilities: () => null, capabilitiesError: 'device enumeration failed' }, /could not start: device enumeration failed/],
  ['an empty capability result with a native error', { capabilities: () => '', capabilitiesError: 'device enumeration failed' }, /could not start: device enumeration failed/],
  ['an incompatible API version', { apiVersion: 2 }, /speaks API version 2/],
  ['a failed mount', { mountRc: 2 }, /filesystem could not be mounted/],
]) {
  test(`two core startups rejected for ${cause} release their workers and readers before retry`, async () => {
    const bridge = newBridge();
    const pthreads = [];
    setGlobal('Worker', class {
      constructor(url, options) {
        if (options?.name !== 'em-pthread') return new FakeWorker(url, options);
        this.terminated = false;
        pthreads.push(this);
      }
      terminate() { this.terminated = true; }
    });
    setGlobal('__fakeSdCoreFactory', async (options) => {
      state.coreImports += 1;
      for (let i = 0; i < 4; i += 1) {
        new options[PTHREAD_WORKER_HOOK]('https://cdn.test/sd/sd_webgpu_core.js', { type: 'module', name: 'em-pthread' });
      }
      return fakeCore(state);
    });
    await bridge.prefetchImageModel(MODEL);
    const fetchModel = globalThis.fetch;
    const otherModel = 'https://example.test/models/other.gguf';
    setGlobal('fetch', (url, options) => url === otherModel ? new Promise(() => {}) : fetchModel(url, options));
    Object.assign(state, overrides);

    for (let n = 1; n <= 2; n += 1) {
      const fetch = settlesWithin(bridge.prefetchImageModel(otherModel));
      const load = await settlesWithin(bridge.loadImageModel({ files: { model: MODEL } }));
      assert.equal(load.code, 'MODEL_LOAD_FAILED');
      assert.match(load.message, message);
      assert.equal((await fetch).code, 'WORKER_FAILED');
      assert.equal(state.workers.length, n);
      assert.ok(state.workers.every((worker) => worker.terminated));
      assert.equal(pthreads.length, n * 4);
      assert.ok(pthreads.every((worker) => worker.terminated));
      assert.equal(state.locks.held.size, 0);
      assert.ok(!state.calls.includes('llamadart_sd_webgpu_load'));
    }

    for (const key of Object.keys(overrides)) delete state[key];
    assert.deepEqual((await bridge.loadImageModel({ files: { model: MODEL } })).files, { model: MODEL_BYTES.byteLength });
    assert.equal(state.workers.length, 3);
    assert.equal(pthreads.length, 12);
    assert.ok(pthreads.slice(8).every((worker) => !worker.terminated));
    await bridge.unloadImageModel();
    await bridge.dispose();
  });
}

async function racingCoreStart() {
  const race = { pthreads: [], checks: [], replies: [], factory: Promise.withResolvers(), probe: Promise.withResolvers() };
  setGlobal('origin', 'https://app.test');
  setGlobal('Worker', class extends EventTarget {
    constructor(url, options) {
      super();
      this.terminated = false;
      if (race.refuseConstruct) throw new TypeError('This document requires TrustedScriptURL assignment');
      (options?.name === 'em-pthread' ? race.pthreads : race.checks).push(this);
    }
    terminate() { this.terminated = true; }
  });
  setGlobal('__fakeSdCoreFactory', (options) => {
    state.coreImports += 1;
    race.spawn = () => new options[PTHREAD_WORKER_HOOK]('https://cdn.test/sd/sd_webgpu_core.js', { type: 'module', name: 'em-pthread' });
    for (let i = 0; i < 4; i += 1) race.spawn();
    return race.factory.promise;
  });
  state.capabilities = () => race.probe.promise;
  race.turn = async () => { for (let i = 0; i < 5; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
  race.until = async (done) => { for (let i = 0; i < 200 && !done(); i += 1) await new Promise((resolve) => setTimeout(resolve, 1)); };
  race.terminated = () => race.pthreads.filter((worker) => worker.terminated).length;
  race.reply = () => race.replies.find((message) => message.id === 2 && message.type !== 'event');
  // F, P and E in one turn reach the host before the refusal timer can fire.
  race.F = () => race.factory.resolve(fakeCore(state));
  race.P = (json = FULL_VAE_CAPABILITIES) => race.probe.resolve(JSON.stringify(json));
  race.E = () => { race.pthreads[2].dispatchEvent(new Event('error')); };
  race.T = () => race.until(() => race.checks.length === 1);
  race.C = () => { race.checks[0].dispatchEvent(new Event('message')); };

  const host = createImageWorkerHost((message) => race.replies.push(message));
  await host({ type: 'init', coreModuleUrl: coreUrl, wasmUrl: '', cacheName: 'c' });
  await host({ type: 'call', id: 1, method: 'prefetch', args: [MODEL] });
  void host({ type: 'call', id: 2, method: 'load', args: [{ model: MODEL }] });
  await race.until(() => race.pthreads.length === 4);
  assert.equal(race.pthreads.length, 4);
  assert.equal(state.locks.held.size, 1, 'the load holds its OPFS reader while the core starts');
  return race;
}

// Steps joined by a space run in the same turn.
const REFUSED_ORDERINGS = {
  'F E P T C (probe resolves before the refusal timer)': ['F', 'E P', 'T', 'C'],
  'F E T P C (probe resolves while the classifier runs)': ['F', 'E', 'T', 'P', 'C'],
  'E F T C (factory resolves before the refusal timer)': ['E F', 'T', 'C'],
  'E T F C (factory resolves while the classifier runs)': ['E', 'T', 'F', 'C'],
  'F E T C P (classified before the probe resolves)': ['F', 'E', 'T', 'C', 'P'],
  'E T C F (classified before the factory resolves)': ['E', 'T', 'C', 'F'],
};

function assertRejectedStartup(race, message) {
  const reply = race.reply();
  assert.equal(reply?.type, 'error', 'the load is rejected');
  assert.equal(reply.error.code, 'MODEL_LOAD_FAILED');
  assert.match(reply.error.message, message);
  assert.equal(reply.stopWorker, true);
  assert.equal(race.terminated(), 4);
  assert.equal(state.locks.held.size, 0);
  assert.ok(!state.calls.includes('llamadart_sd_webgpu_load'));
}

for (const [name, order] of Object.entries(REFUSED_ORDERINGS)) {
  test(`a core is never adopted past a recorded pthread refusal: ${name}`, async () => {
    const race = await racingCoreStart();
    const classified = order.indexOf('C');
    for (const turn of order.slice(0, classified)) {
      for (const step of turn.split(' ')) await race[step]();
      // A turn that ends on E must reach T before anything else runs.
      if (!turn.endsWith('E')) await race.turn();
      assert.equal(race.reply(), undefined, `still starting after ${turn}`);
      if (turn === 'T') assert.equal(race.terminated(), 4, 'the refusal timer stops the pool');
    }
    race.C();
    await race.turn();
    assertRejectedStartup(race, /could not start: The core pthread workers must start from a blob: URL/);
    const before = [...state.calls];
    for (const step of order.slice(classified + 1)) {
      race[step]();
      await race.turn();
    }
    assert.deepEqual(state.calls, before, 'a step that ends after the rejection reaches no core call');
    assert.ok(!state.calls.includes('llamadart_webgpu_mount_js_model_fs'));
    if (order.join(' ').indexOf('E') < order.join(' ').indexOf('F')) {
      assert.deepEqual(state.calls.filter((call) => call.startsWith('llamadart_')), [], 'a core refused before its factory resolved is never called');
    }
    assert.equal(race.replies.filter((message) => message.id === 2).length, 1);
  });
}

test('without a refusal the core is adopted and a later pthread error leaves it alone', async () => {
  const race = await racingCoreStart();
  race.F();
  race.P();
  await race.turn();
  assert.equal(race.reply()?.type, 'result');
  assert.equal(race.terminated(), 0);

  race.E();
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(race.terminated(), 0);
  assert.equal(race.checks.length, 0);
  assert.equal(state.coreImports, 1);
});

test('a pthread start refused inside the last core call prevents adoption', async () => {
  const race = await racingCoreStart();
  state.onCall = (name) => {
    if (name === 'llamadart_webgpu_js_model_fs_mount_id') {
      race.refuseConstruct = true;
      assert.throws(race.spawn, TypeError);
    }
  };
  race.F();
  race.P();
  await race.turn();
  assertRejectedStartup(race, /could not start: .*cannot start module workers from blob: URLs/);
});

test('a factory that fails beside an unclassified refusal keeps its error', async () => {
  const race = await racingCoreStart();
  race.E();
  race.factory.reject(new Error('wasm instantiate failed'));
  await race.turn();
  assertRejectedStartup(race, /could not start: wasm instantiate failed/);

  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(race.checks.length, 0);
});

test('a probe that fails beside an unclassified refusal waits for classification', async () => {
  const race = await racingCoreStart();
  race.F();
  await race.turn();
  assert.ok(state.calls.includes('llamadart_sd_webgpu_capabilities_json'));
  race.E();
  race.probe.reject(new Error('capability probe failed'));
  await race.T();
  assert.equal(race.reply(), undefined);
  race.C();
  await race.turn();
  assertRejectedStartup(race, /could not start: The core pthread workers must start from a blob: URL/);
});

for (const capabilities of [
  { api_version: 1, text_to_image: true },
  { full_vae_decode: false },
  { full_vae_decode: 'true' },
  { full_vae_decode: 1 },
  null,
  [],
]) {
  test(`a core rejected for its capabilities releases the pool: ${JSON.stringify(capabilities)}`, async () => {
    const race = await racingCoreStart();
    race.F();
    race.P(capabilities);
    await race.turn();
    assertRejectedStartup(race, /does not report full-VAE decode support/);
    assert.equal(race.checks.length, 0);
  });
}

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
