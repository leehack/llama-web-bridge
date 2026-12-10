// New behaviour: how the runtime offers the hook and reports the start.
import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import { test } from 'node:test';
import { setImmediate } from 'node:timers/promises';
import { LlamaWebGpuBridgeRuntime } from '../../js/src/runtime.ts';
import { BlobWorkerBlockedError } from '../../js/src/internal/worker_start.ts';
const HOOK = Symbol.for('llamadart.pthreadWorker');
const CORE = 'https://cdn.test/core.js';

// A fake core in the shape of the Emscripten output: it starts its pool through
// the hook when given one, as src/llama_webgpu_core_pthread_pre.js does.
let coreSerial = 0;
function fakeCore(t, { scriptUrl, pool = 4, ready = 'on-load', wrap = '(options) => options', check = 'message', wasmPrefix } = {}) {
  const state = { calls: 0, workers: [], checks: [], blobs: [], ccalls: [], retired: 0 };
  const moduleUrl = `fake-core:${coreSerial += 1}`;
  globalThis.__fakeCore = { state, scriptUrl, pool, ready, wasmPrefix };
  const source = `
    const wrap = ${wrap};
    export default async (given) => {
      const options = wrap(given);
      const { state, scriptUrl, pool, ready, wasmPrefix } = globalThis.__fakeCore;
      state.calls += 1;
      const Worker = options[Symbol.for('llamadart.pthreadWorker')] || globalThis.Worker;
      state.Worker = Worker;
      if (wasmPrefix) options.locateFile('core.wasm', wasmPrefix);
      if (scriptUrl) {
        let workers = [];
        try {
          workers = Array.from({ length: pool }, () => new Worker(new URL(scriptUrl), { type: 'module', name: 'em-pthread' }));
        } catch (error) {
          if (ready !== 'throw-caught') throw error;
        }
        if (ready === 'never') await new Promise(() => {});
        if (ready === 'manual') await new Promise((resolve, reject) => Object.assign(state, { resolveFactory: resolve, rejectFactory: reject }));
        // Nothing may be awaited after a caught throw: the factory has to settle before the refusal does.
        else if (ready !== 'throw-caught') await Promise.all(workers.map((worker) => worker.loaded));
      }
      return { ccall: (name) => { state.ccalls.push(name); return 0; }, llamadartRetire: () => { state.retired += 1; } };
    };`;
  const hook = registerHooks({
    resolve: (specifier, context, next) => (specifier === CORE ? { url: moduleUrl, shortCircuit: true } : next(specifier, context)),
    load: (url, context, next) => (url === moduleUrl ? { format: 'module', source, shortCircuit: true } : next(url, context)),
  });
  const globals = {
    origin: 'https://app.test',
    Worker: class extends EventTarget {
      constructor(url, options) {
        super();
        Object.assign(this, { url, options, terminated: false });
        if (options?.name !== 'em-pthread') {
          state.checks.push(this);
          if (check === 'message') queueMicrotask(() => this.dispatchEvent(new Event('message')));
          return;
        }
        this.loaded = new Promise((resolve) => { this.load = resolve; });
        state.workers.push(this);
        if (ready.startsWith('throw') && String(url).startsWith('blob:')) throw new TypeError('This document requires TrustedScriptURL assignment');
        if (ready === 'on-load') this.load();
        if (ready === 'error') queueMicrotask(() => { this.dispatchEvent(new Event('error')); this.onerror?.({}); });
      }
      terminate() { this.terminated = true; }
    },
  };
  const originals = Object.fromEntries(Object.keys(globals).map((key) => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
  for (const [key, value] of Object.entries(globals)) Object.defineProperty(globalThis, key, { value, writable: true, configurable: true });
  t.mock.method(URL, 'createObjectURL', (blob) => { state.blobs.push(blob); return `blob:https://app.test/${state.blobs.length}`; });
  t.mock.method(URL, 'revokeObjectURL', () => {});
  t.after(() => {
    hook.deregister();
    delete globalThis.__fakeCore;
    for (const [key, descriptor] of Object.entries(originals)) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor); else delete globalThis[key];
    }
  });
  return state;
}
const runtimeFor = (config = {}) => new LlamaWebGpuBridgeRuntime({ allowSingleThreadCore: true, coreInitTimeoutMs: 10_000, coreModuleUrl: CORE, ...config });

test('a core that starts no worker: one factory call, no worker, no blob', async (t) => {
  const state = fakeCore(t, {});
  const runtime = runtimeFor();
  await runtime._ensureCore();
  assert.deepEqual([state.calls, state.workers.length, state.blobs.length], [1, 0, 0]);
  assert.equal(runtime._pthreadStart, 'direct');
});

test('a same-origin pthread script: the pool is constructed from the core\'s own URL', async (t) => {
  const state = fakeCore(t, { scriptUrl: 'https://app.test/assets/core.js' });
  const runtime = runtimeFor();
  await runtime._ensureCore();
  assert.deepEqual([state.calls, state.workers.length, state.blobs.length], [1, 4, 0]);
  assert.ok(state.workers.every((worker) => worker.url instanceof URL && worker.url.href === 'https://app.test/assets/core.js'));
  assert.equal(runtime._pthreadStart, 'direct');
});

test('a cross-origin pthread script: the pool starts from the blob wrapper of the URL the core used', async (t) => {
  // The factory was imported from CORE, but its worker script is a sibling file: the hook sees the real one.
  const state = fakeCore(t, { scriptUrl: 'https://cdn.test/other/llama_webgpu_core.js' });
  const runtime = runtimeFor();
  await runtime._ensureCore();
  assert.deepEqual([state.calls, state.workers.length, state.blobs.length], [1, 4, 1]);
  assert.equal(await state.blobs[0].text(), 'import "https://cdn.test/other/llama_webgpu_core.js";\n');
  assert.ok(state.workers.every((worker) => worker.url === 'blob:https://app.test/1' && worker.options.name === 'em-pthread'));
  assert.equal(runtime._pthreadStart, 'blob');
});

test('a wrapper that copies its argument keeps the hook', async (t) => {
  const state = fakeCore(t, { scriptUrl: 'https://cdn.test/copy/core.js', wrap: '(options) => ({ ...options })' });
  const runtime = runtimeFor();
  await runtime._ensureCore();
  assert.equal(state.blobs.length, 1);
  assert.equal(runtime._pthreadStart, 'blob');
});

test('a wrapper that drops the hook behaves as on main', async (t) => {
  const state = fakeCore(t, { scriptUrl: 'https://cdn.test/drop/core.js', wrap: '({ locateFile, print, printErr, onAbort }) => ({ locateFile, print, printErr, onAbort })' });
  const runtime = runtimeFor();
  await runtime._ensureCore();
  assert.equal(state.blobs.length, 0);
  assert.ok(state.workers.every((worker) => worker.url.href === 'https://cdn.test/drop/core.js'));
  assert.equal(runtime._pthreadStart, 'direct');
});

test('a refused blob start rejects the load once with the typed error, well before the init timeout', async (t) => {
  const state = fakeCore(t, { scriptUrl: 'https://cdn.test/blocked/core.js', ready: 'error' });
  const runtime = runtimeFor();
  const started = performance.now();
  await assert.rejects(runtime.loadModelFromUrl('https://models.test/m.gguf'), (error) => error instanceof BlobWorkerBlockedError
    && error.target === 'pthread' && error.reason === 'script');
  assert.ok(performance.now() - started < 3000);
  assert.equal(state.calls, 1);
  assert.equal(runtime._core, null);
  assert.equal(state.workers.length, 4);
  assert.ok(state.workers.every((worker) => worker.terminated));
});

function assertPoolAbandoned(state, scriptUrl) {
  assert.deepEqual(state.workers.map((worker) => worker.terminated), [true, true, true, true]);
  assert.throws(() => new state.Worker(new URL(scriptUrl), { type: 'module', name: 'em-pthread' }),
    /core initialization was abandoned/);
}

test('a blob start that never answers ends in the caller\'s own init timeout, untyped', async (t) => {
  const scriptUrl = 'https://cdn.test/slow/core.js';
  const state = fakeCore(t, { scriptUrl, ready: 'never' });
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const runtime = runtimeFor({ coreInitTimeoutMs: 12_000 });
  const start = assert.rejects(runtime._ensureCore(), /Bridge core init timeout \(12000ms\)/);
  for (let i = 0; i < 20; i += 1) await Promise.resolve();
  t.mock.timers.tick(12_000);
  await start;
  assert.equal(state.calls, 1);
  assertPoolAbandoned(state, scriptUrl);
});

for (const memory64 of [false, true]) {
  test(`a ${memory64 ? 'memory64' : 'wasm32'} factory rejection stops the blob pool`, async (t) => {
    const scriptUrl = 'https://cdn.test/rejected/core.js';
    const state = fakeCore(t, { scriptUrl, ready: 'manual' });
    const runtime = runtimeFor(memory64 ? {
      preferMemory64: true, coreModuleUrlMem64: CORE,
      coreModuleUrl: 'data:text/javascript,export default async () => ({ ccall: () => 0 });',
    } : {});
    runtime._preferMemory64 = memory64;
    const error = new Error('factory rejected without a worker refusal');
    const pending = runtime._ensureCore();
    const outcome = memory64 ? pending : assert.rejects(pending, (caught) => caught === error);
    await setImmediate();
    state.rejectFactory(error);
    await outcome;
    assert.equal(state.checks.length, 0);
    assertPoolAbandoned(state, scriptUrl);
    if (memory64) {
      assert.equal(runtime._coreVariant, 'wasm32');
      assert.equal(runtime._memory64FallbackReason, 'init_error');
    } else {
      assert.equal(runtime._core, null);
    }
  });
}

test('a pending classifier is stopped at the 10-second core-init deadline', async (t) => {
  const state = fakeCore(t, { scriptUrl: 'https://cdn.test/deadline/core.js', ready: 'never', check: 'silent' });
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const startTimer = t.mock.method(globalThis, 'setTimeout');
  const clearTimer = t.mock.method(globalThis, 'clearTimeout');
  const runtime = runtimeFor();
  let error;
  const started = runtime._ensureCore().catch((caught) => { error = caught; });
  await setImmediate();

  t.mock.timers.tick(9900);
  state.workers[0].dispatchEvent(new Event('error'));
  t.mock.timers.tick(99);
  await setImmediate();
  const [classifier] = state.checks;
  assert.ok(classifier);
  assert.equal(classifier.terminated, false);
  assert.equal(error, undefined);

  t.mock.timers.tick(1);
  await setImmediate();
  assert.equal(error?.name, 'Error');
  assert.equal(error.message, 'Bridge core init timeout (10000ms)');
  const initTimer = startTimer.mock.calls.find(({ arguments: args }) => args[1] === 10_000).result;
  assert.ok(clearTimer.mock.calls.some(({ arguments: args }) => args[0] === initTimer));
  assert.equal(classifier.terminated, true);
  await started;
});

test('a pending classifier cannot delay or replace a factory error', async (t) => {
  const state = fakeCore(t, { scriptUrl: 'https://cdn.test/factory-error/core.js', ready: 'manual', check: 'silent' });
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const runtime = runtimeFor();
  let error;
  const started = runtime._ensureCore().catch((caught) => { error = caught; });
  await setImmediate();

  state.workers[0].dispatchEvent(new Event('error'));
  t.mock.timers.tick(1);
  await setImmediate();
  const [classifier] = state.checks;
  assert.ok(classifier);
  assert.equal(classifier.terminated, false);

  const factoryError = new Error('factory failed independently');
  state.rejectFactory(factoryError);
  await setImmediate();
  assert.equal(error, factoryError);
  assert.equal(classifier.terminated, true);
  classifier.dispatchEvent(new Event('message'));
  await started;
});

test('a completed classification wins against a pending factory and init timer', async (t) => {
  const state = fakeCore(t, { scriptUrl: 'https://cdn.test/classified/core.js', ready: 'never', check: 'silent' });
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const runtime = runtimeFor();
  let error;
  const started = runtime._ensureCore().catch((caught) => { error = caught; });
  await setImmediate();

  state.workers[0].dispatchEvent(new Event('error'));
  t.mock.timers.tick(1);
  await setImmediate();
  state.checks[0].dispatchEvent(new Event('message'));
  await setImmediate();
  assert.ok(error instanceof BlobWorkerBlockedError);
  assert.equal(error.reason, 'script');
  await started;
});

for (const [mode, origin] of [['blob', 'https://cdn.test'], ['direct', 'https://app.test']]) {
  test(`disposing a runtime abandons a pending ${mode} pool and prevents late worker creation`, async (t) => {
    const scriptUrl = `${origin}/disposed-pool/core.js`;
    const state = fakeCore(t, { scriptUrl, ready: 'manual' });
    const runtime = runtimeFor();
    const failure = new Error('factory stopped');
    const start = assert.rejects(runtime._ensureCore(), (error) => error === failure);
    await setImmediate();
    assert.equal(state.workers.length, 4);
    assert.ok(state.workers.every((worker) => !worker.terminated));
    await runtime.dispose();

    assert.ok(state.workers.every((worker) => worker.terminated));
    assert.throws(() => new state.Worker(new URL(scriptUrl), { type: 'module', name: 'em-pthread' }),
      /core initialization was abandoned/);
    assert.equal(state.workers.length, 4);
    state.rejectFactory(failure);
    await start;
  });
}

test('a refused memory64 start falls back to the wasm32 core like any other init error', async (t) => {
  const state = fakeCore(t, { scriptUrl: 'https://cdn.test/mem64/core.js', ready: 'error' });
  const runtime = new LlamaWebGpuBridgeRuntime({
    allowSingleThreadCore: true, coreInitTimeoutMs: 10_000, preferMemory64: true, coreModuleUrlMem64: CORE,
    coreModuleUrl: 'data:text/javascript,export default async () => ({ ccall: () => 0 });',
  });
  runtime._preferMemory64 = true;
  await runtime._ensureCore();
  assert.equal(runtime._coreVariant, 'wasm32');
  assert.ok(runtime._runtimeNotes.includes('core_mem64_unavailable:init_error'));
  assert.equal(runtime._pthreadStart, 'direct');
  assert.equal(state.calls, 1);
});

test('a blob constructor that throws inside the core rejects the load with the typed error, not the browser one', async (t) => {
  const state = fakeCore(t, { scriptUrl: 'https://cdn.test/tt/core.js', ready: 'throw' });
  const runtime = runtimeFor();
  await assert.rejects(runtime.loadModelFromUrl('https://models.test/m.gguf'), (error) => error instanceof BlobWorkerBlockedError && error.reason === 'unavailable');
  assert.equal(state.calls, 1);
});

// A refusal is recorded at the worker's error event and classified later (a
// 0 ms timer, then a check worker). The factory can resolve anywhere in between.
const BLOCKED = 'https://cdn.test/gap/core.js';
const WASM_PREFIX = 'https://assets.test/';

async function startInGap(t, { stage, runtime, ...core }) {
  const state = fakeCore(t, { scriptUrl: BLOCKED, ready: 'manual', check: 'silent', ...core });
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const fetched = t.mock.method(globalThis, 'fetch', async () => new Response('', { status: 404 }));
  const outcome = {};
  const started = runtime._ensureCore().then((core) => { outcome.core = core; }, (error) => { outcome.error = error; });
  await setImmediate();
  assert.equal(state.workers.length, 4);
  state.workers[0].dispatchEvent(new Event('error'));
  if (stage === 'classifying') {
    t.mock.timers.tick(0);
    await setImmediate();
    assert.equal(state.checks.length, 1);
    assert.ok(state.workers.every((worker) => worker.terminated));
  } else {
    assert.ok(state.workers.every((worker) => !worker.terminated));
  }
  state.resolveFactory();
  await setImmediate();
  return { state, outcome, started, fetched };
}

const assertRefusedCoreUnused = (runtime, state) => {
  assert.equal(runtime._core, null);
  assert.equal(state.retired, 1);
  assert.deepEqual(state.ccalls, []);
  assert.ok(state.workers.every((worker) => worker.terminated));
  assert.equal(runtime._pendingPthreadStarts.size, 0);
  assert.equal(runtime._coreInitAbandonWaiters.size, 0);
};

for (const stage of ['unclassified', 'classifying']) {
  test(`a core that resolves while its refused start is ${stage} is not adopted`, async (t) => {
    const runtime = runtimeFor();
    const { state, outcome, started, fetched } = await startInGap(t, { stage, runtime, wasmPrefix: WASM_PREFIX });
    assert.deepEqual(outcome, {});
    if (stage === 'unclassified') {
      t.mock.timers.tick(0);
      await setImmediate();
    }
    assert.deepEqual(outcome, {});
    state.checks[0].dispatchEvent(new Event('message'));
    await setImmediate();

    assert.ok(outcome.error instanceof BlobWorkerBlockedError);
    assert.deepEqual([outcome.error.reason, outcome.error.target], ['script', 'pthread']);
    assertRefusedCoreUnused(runtime, state);
    assert.equal(state.checks[0].terminated, true);
    assert.equal(fetched.mock.callCount(), 0);
    await started;
  });

  test(`a refused memory64 start that is ${stage} when its core resolves still falls back to wasm32`, async (t) => {
    const runtime = runtimeFor({
      preferMemory64: true, coreModuleUrlMem64: CORE,
      coreModuleUrl: 'data:text/javascript,export default async () => ({ ccall: () => 0 });',
    });
    runtime._preferMemory64 = true;
    const { state, outcome, started } = await startInGap(t, { stage, runtime });
    if (stage === 'unclassified') {
      t.mock.timers.tick(0);
      await setImmediate();
    }
    state.checks[0].dispatchEvent(new Event('message'));
    await started;

    assert.equal(outcome.error, undefined);
    assert.equal(runtime._core, outcome.core);
    assert.equal(runtime._coreVariant, 'wasm32');
    assert.equal(runtime._memory64FallbackReason, 'init_error');
    assert.ok(runtime._runtimeNotes.includes('core_mem64_unavailable:init_error'));
    assert.equal(state.retired, 1);
    assert.deepEqual(state.ccalls, []);
  });

  test(`disposal while a refused start is ${stage} rejects at once, without probing the wasm`, async (t) => {
    const runtime = runtimeFor();
    const { state, outcome, started, fetched } = await startInGap(t, { stage, runtime, wasmPrefix: WASM_PREFIX });
    assert.deepEqual(outcome, {});
    await runtime.dispose();
    await setImmediate();

    assert.equal(outcome.error?.message, 'Bridge core initialization was abandoned');
    assert.equal(fetched.mock.callCount(), 0);
    assertRefusedCoreUnused(runtime, state);
    assert.ok(state.checks.every((worker) => worker.terminated));
    await started;
  });

  test(`disposal while a refused memory64 start is ${stage} rejects at once, without the wasm32 fallback`, async (t) => {
    const held = globalThis.__heldCoreLoader = { imports: 0, release: Promise.withResolvers() };
    t.after(() => {
      held.release.resolve();
      delete globalThis.__heldCoreLoader;
    });
    // The stage keeps the module URL unique: a cached module would not be imported again.
    const wasm32 = `// ${stage}
      globalThis.__heldCoreLoader.imports += 1;
      await globalThis.__heldCoreLoader.release.promise;
      export default async () => ({ ccall: () => 0 });`;
    const runtime = runtimeFor({
      preferMemory64: true, coreModuleUrlMem64: CORE,
      coreModuleUrl: `data:text/javascript,${encodeURIComponent(wasm32)}`,
    });
    runtime._preferMemory64 = true;
    const { state, outcome, started } = await startInGap(t, { stage, runtime });
    assert.deepEqual(outcome, {});
    await runtime.dispose();
    await setImmediate();

    assert.equal(outcome.error?.message, 'Bridge core initialization was abandoned');
    assert.equal(held.imports, 0);
    assert.ok(!runtime._runtimeNotes.includes('core_mem64_unavailable'));
    assertRefusedCoreUnused(runtime, state);
    assert.ok(state.checks.every((worker) => worker.terminated));
    await started;
  });
}

test('a core that returns after catching a throwing blob constructor is not adopted', async (t) => {
  const state = fakeCore(t, { scriptUrl: 'https://cdn.test/tt-caught/core.js', ready: 'throw-caught' });
  const runtime = runtimeFor();
  await assert.rejects(runtime._ensureCore(), (error) => error instanceof BlobWorkerBlockedError && error.reason === 'unavailable');
  assert.equal(runtime._core, null);
  assert.equal(state.retired, 1);
  assert.deepEqual(state.ccalls, []);
});

test('the init deadline ends the wait for a refusal that is still being classified', async (t) => {
  const state = fakeCore(t, { scriptUrl: BLOCKED, ready: 'manual', check: 'silent' });
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const runtime = runtimeFor();
  const outcome = {};
  const started = runtime._ensureCore().then((core) => { outcome.core = core; }, (error) => { outcome.error = error; });
  await setImmediate();

  t.mock.timers.tick(9900);
  state.workers[0].dispatchEvent(new Event('error'));
  t.mock.timers.tick(0);
  await setImmediate();
  state.resolveFactory();
  await setImmediate();
  t.mock.timers.tick(99);
  await setImmediate();
  assert.deepEqual(outcome, {});
  assert.equal(state.checks[0].terminated, false);

  t.mock.timers.tick(1);
  await setImmediate();
  assert.equal(outcome.error?.message, 'Bridge core init timeout (10000ms)');
  assertRefusedCoreUnused(runtime, state);
  assert.equal(state.checks[0].terminated, true);
  await started;
});

test('disposal while a custom factory promise is pending prevents it from being called', async (t) => {
  const factory = Promise.withResolvers();
  const createCore = t.mock.fn(() => ({ ccall: () => 0 }));
  const runtime = runtimeFor({ coreModuleFactory: factory.promise });
  const outcome = assert.rejects(runtime._ensureCore(), /Bridge core initialization was abandoned/);
  await runtime.dispose();
  factory.resolve(createCore);
  await outcome;
  assert.equal(createCore.mock.callCount(), 0);
  assert.equal(runtime._core, null);
});

for (const memory64 of [false, true]) {
  test(`a ${memory64 ? 'memory64' : 'wasm32'} core that resolves after disposal ends the load without a fallback or a wasm probe`, async (t) => {
    const held = globalThis.__heldCoreLoader = { imports: 0, release: Promise.withResolvers() };
    t.after(() => {
      held.release.resolve();
      delete globalThis.__heldCoreLoader;
    });
    const wasm32 = `// late ${memory64}
      globalThis.__heldCoreLoader.imports += 1;
      await globalThis.__heldCoreLoader.release.promise;
      export default async () => ({ ccall: () => 0 });`;
    const state = fakeCore(t, { scriptUrl: 'https://app.test/late/core.js', ready: 'manual', wasmPrefix: WASM_PREFIX });
    const fetched = t.mock.method(globalThis, 'fetch', async () => new Response('', { status: 404 }));
    const runtime = runtimeFor(memory64
      ? { preferMemory64: true, coreModuleUrlMem64: CORE, coreModuleUrl: `data:text/javascript,${encodeURIComponent(wasm32)}` }
      : {});
    runtime._preferMemory64 = memory64;
    const outcome = {};
    const started = runtime._ensureCore().then((core) => { outcome.core = core; }, (error) => { outcome.error = error; });
    await setImmediate();
    await runtime.dispose();
    state.resolveFactory();
    await setImmediate();

    assert.equal(outcome.error?.message, 'Bridge core initialization was abandoned');
    assert.deepEqual([fetched.mock.callCount(), held.imports, state.retired], [0, 0, 1]);
    assert.ok(!runtime._runtimeNotes.includes('core_mem64_unavailable'));
    await started;
  });
}

for (const stage of ['unclassified', 'classifying']) {
  test(`loadModelFromUrl disposal while a refused start is ${stage} rejects at once without recreating the core`, async (t) => {
    const state = fakeCore(t, { scriptUrl: BLOCKED, ready: 'manual', check: 'silent', wasmPrefix: WASM_PREFIX });
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const fetched = t.mock.method(globalThis, 'fetch', async () => new Response('', { status: 404 }));
    const runtime = runtimeFor();
    const outcome = {};
    const started = runtime.loadModelFromUrl('https://models.test/model.gguf', { useCache: false })
      .then(() => { outcome.loaded = true; }, (error) => { outcome.error = error; });
    await setImmediate();
    state.workers[0].dispatchEvent(new Event('error'));
    if (stage === 'classifying') {
      t.mock.timers.tick(0);
      await setImmediate();
    }
    state.resolveFactory();
    await setImmediate();
    assert.deepEqual(outcome, {});

    await runtime.dispose();
    await setImmediate();

    assert.equal(outcome.error?.message, 'Bridge core initialization was abandoned');
    assert.equal(state.calls, 1);
    assert.equal(fetched.mock.callCount(), 0);
    assertRefusedCoreUnused(runtime, state);
    assert.ok(state.checks.every((worker) => worker.terminated));
    await started;
  });
}
