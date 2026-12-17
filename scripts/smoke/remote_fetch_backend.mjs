#!/usr/bin/env node

import assert from 'node:assert/strict';
import fsp from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';

import {
  DEFAULT_MODEL_CACHE, ISOLATION_HEADERS, contentType, copyBridgeArtifacts, copyMemory64Artifacts,
  env, isFile, parseSmokeArgs, resolvePinnedModel, runMain, runPollingPlaywright, translatePath,
  withTempDir,
} from './support.mjs';

const MODEL_PATH = '/mm/tiny.gguf';
const SIGNED_MODEL_PATH = `${MODEL_PATH}?sig=a/b&token=${'x'.repeat(280)}`;
const ABORT_MODEL_PATH = MODEL_PATH + '?load=abort';
const MOUNT_PROBE_PATH = '/fetch-mount-probe';
const CHUNK_SIZE = 64 * 1024;
const LARGE_CHUNK_SIZE = 2 * CHUNK_SIZE;

export function repeatedLoads(modelPath) {
  return [
    { modelPath, chunkSize: CHUNK_SIZE },
    ...Array.from({ length: 5 }, (_, index) => {
      const signed = index % 2 === 0;
      const url = signed ? SIGNED_MODEL_PATH : MODEL_PATH;
      return {
        modelPath: `${url}${signed ? '&' : '?'}load=${index + 2}`,
        chunkSize: signed ? LARGE_CHUNK_SIZE : CHUNK_SIZE,
      };
    }),
  ];
}

export function parseArgs(argv) {
  return parseSmokeArgs(argv, {
    prog: 'remote_fetch_backend.mjs',
    description: 'Load a GGUF through the WasmFS range backend in both Chromium worker modes.',
    options: [
      { flag: '--dist-dir', type: 'path', default: () => env.path('BRIDGE_DIST_DIR', 'dist') },
      { flag: '--memory-mode', type: 'string', choices: ['wasm32', 'wasm64'], default: () => 'wasm32' },
      { flag: '--model-path', type: 'path', default: () => env.optionalPath('LLAMA_WEBGPU_SMOKE_MODEL_PATH') },
      { flag: '--model-url', type: 'string', default: () => env.string('LLAMA_WEBGPU_SMOKE_MODEL_URL') },
      { flag: '--model-sha256', type: 'string', default: () => env.string('LLAMA_WEBGPU_SMOKE_MODEL_SHA256') },
      { flag: '--model-cache-dir', type: 'path', default: () => env.path('LLAMA_WEBGPU_SMOKE_MODEL_CACHE', DEFAULT_MODEL_CACHE) },
      { flag: '--artifacts-dir', type: 'path' },
      { flag: '--timeout-ms', type: 'int', default: () => 90_000 },
    ],
  });
}

function sendModel(req, res, model) {
  const headers = { 'Accept-Ranges': 'bytes', 'Content-Type': 'application/octet-stream' };
  const { range } = req.headers;
  if (req.method === 'HEAD' || range === undefined) {
    res.writeHead(200, { ...headers, 'Content-Length': model.length });
    res.end(req.method === 'HEAD' ? undefined : model);
    return;
  }

  const match = /^bytes=(\d+)-(\d*)$/.exec(range);
  const start = Number(match?.[1]);
  const end = Math.min(match?.[2] ? Number(match[2]) : model.length - 1, model.length - 1);
  if (!match || start > end) {
    res.writeHead(416, { ...headers, 'Content-Range': `bytes */${model.length}` });
    res.end();
    return;
  }

  res.writeHead(206, {
    ...headers,
    'Content-Range': `bytes ${start}-${end}/${model.length}`,
    'Content-Length': end - start + 1,
  });
  res.end(model.subarray(start, end + 1));
}

// A model URL with `?cancel=<name>&hold=<mode>` has one response held back, so a
// test can cancel while it is in flight: `head` holds the first HEAD, `body` the
// first range GET after it sent part of its body, and `second` the second range
// GET. The size probe (`bytes=0-0`) is never held. `/hold-*` endpoints let the
// page see and release the held response and put marks in the event timeline.
function createHolds(model) {
  const events = [];
  const states = new Map();
  const stateOf = (name, mode) => {
    if (!states.has(name)) states.set(name, { mode, gets: 0, held: false, release: null });
    return states.get(name);
  };
  const intercept = (name, mode, req, res) => {
    const state = stateOf(name, mode);
    const { method } = req;
    const { range } = req.headers;
    events.push({ name, event: 'request', method, range });
    if (range === 'bytes=0-0' || state.held) return false;
    if (method === 'GET' && range) state.gets += 1;
    const hold = (state.mode === 'head' && method === 'HEAD')
      || (state.mode === 'body' && method === 'GET' && range && state.gets === 1)
      || (state.mode === 'second' && method === 'GET' && range && state.gets === 2);
    if (!hold) return false;
    state.held = true;
    const partial = state.mode === 'body';
    if (partial) {
      const match = /^bytes=(\d+)-(\d+)$/.exec(range);
      const start = Number(match[1]);
      const end = Math.min(Number(match[2]), model.length - 1);
      res.writeHead(206, {
        'Accept-Ranges': 'bytes',
        'Content-Type': 'application/octet-stream',
        'Content-Range': `bytes ${start}-${end}/${model.length}`,
        'Content-Length': end - start + 1,
      });
      res.write(model.subarray(start, start + 1000));
      state.rest = model.subarray(start + 1000, end + 1);
    }
    res.on('close', () => events.push({ name, event: 'held-closed', finished: res.writableFinished }));
    state.release = () => {
      if (res.destroyed) return;
      if (partial) res.end(state.rest);
      else sendModel(req, res, model);
    };
    events.push({ name, event: 'held', method, range });
    return true;
  };
  const control = (pathname, searchParams, res) => {
    const name = searchParams.get('name');
    const state = states.get(name);
    if (pathname === '/hold-mark') events.push({ name, event: searchParams.get('event') });
    if (pathname === '/hold-release') {
      events.push({ name, event: 'release' });
      state?.release?.();
    }
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ held: state?.held === true }));
  };
  return { events, intercept, control };
}

export async function withModelRangeServer(webRoot, model, run) {
  const requests = [];
  const mounts = [];
  const holds = createHolds(model);
  const server = http.createServer(async (req, res) => {
    for (const [name, value] of ISOLATION_HEADERS) res.setHeader(name, value);
    try {
      const { method, url } = req;
      const { pathname, searchParams } = new URL(url, 'http://localhost');
      if (pathname.startsWith('/mm')) requests.push({ method, url, pathname, range: req.headers.range });
      if (pathname.startsWith('/hold-')) {
        holds.control(pathname, searchParams, res);
      } else if (method !== 'GET' && method !== 'HEAD') {
        res.writeHead(405, { Allow: 'GET, HEAD' }).end();
      } else if (pathname === MODEL_PATH) {
        const name = searchParams.get('cancel');
        if (!name || !holds.intercept(name, searchParams.get('hold'), req, res)) sendModel(req, res, model);
      } else if (pathname === MOUNT_PROBE_PATH) {
        mounts.push({
          core: searchParams.get('core'),
          url: searchParams.get('url'),
          files: searchParams.getAll('file'),
        });
        res.writeHead(204).end();
      } else {
        const file = translatePath(webRoot, pathname);
        if (pathname.startsWith('/mm') || !isFile(file)) {
          res.writeHead(404).end();
          return;
        }
        const body = await fsp.readFile(file);
        res.writeHead(200, { 'Content-Type': contentType(file), 'Content-Length': body.length });
        res.end(method === 'HEAD' ? undefined : body);
      }
    } catch (error) {
      res.destroy(error);
    }
  });

  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  try {
    return await run(`http://127.0.0.1:${server.address().port}/index.html`, requests, mounts, holds.events);
  } finally {
    await new Promise((resolve) => {
      server.close(resolve);
      server.closeAllConnections();
    });
  }
}

export function assertModelRequests(requests, modelPath, chunkSize = CHUNK_SIZE) {
  const unexpected = requests.filter(({ url }) => url !== modelPath);
  assert.equal(unexpected.length, 0, `unexpected model URL in ${JSON.stringify(unexpected)}`);
  assert.ok(requests.some(({ method, range }) => method === 'HEAD' && range === 'bytes=0-'),
    'missing WasmFS HEAD with Range: bytes=0-');
  assert.ok(requests.some(({ method, range }) => method === 'GET' && range === `bytes=0-${chunkSize - 1}`),
    'missing WasmFS chunk GET');
}

export function renderTrackedCore(coreName) {
  return `import createCore from '/${coreName}.js';
export default async (options) => {
  const core = await createCore(options);
  const coreId = crypto.randomUUID();
  const ccall = core.ccall.bind(core);
  core.ccall = (name, ...args) => {
    if (name !== 'llamadart_webgpu_load_model_from_url') return ccall(name, ...args);
    const url = new URL(args[2][0]);
    const modelPath = url.pathname + url.search;
    if (modelPath === '${ABORT_MODEL_PATH}') {
      ccall('llamadart_webgpu_test_abort_next_model_load', null, [], []);
    }
    return Promise.resolve(ccall(name, ...args)).then(async (rc) => {
      const query = new URLSearchParams({ core: coreId, url: modelPath });
      for (const file of core.FS.readdir('/')) {
        if (/^remote_model_\\d+\\.gguf$/.test(file)) query.append('file', file);
      }
      await fetch('${MOUNT_PROBE_PATH}?' + query);
      return rc;
    });
  };
  return core;
};
`;
}

async function runBrowserCase(settings, disableWorker) {
  const result = { ok: false, crossOriginIsolated, loads: [] };
  let bridge;
  try {
    if (!crossOriginIsolated) throw new Error('Expected cross-origin isolation');
    const { LlamaWebGpuBridge } = await import('/llama_webgpu_bridge.js');
    const { occupiedPaths, loads, abortLoad, recoveryLoad, nThreads } = settings;
    const config = {
      disableWorker,
      preferMemory64: settings.memoryMode === 'wasm64',
      coreModuleUrl: occupiedPaths ? '/llama_webgpu_core.js' : '/tracked-core.js',
      wasmUrl: '/llama_webgpu_core.wasm',
      coreModuleUrlMem64: occupiedPaths ? '/llama_webgpu_core_mem64.js' : '/tracked-core-mem64.js',
      wasmUrlMem64: '/llama_webgpu_core_mem64.wasm',
    };
    let appCore;
    if (occupiedPaths) {
      const moduleUrl = config.preferMemory64 ? config.coreModuleUrlMem64 : config.coreModuleUrl;
      if (config.preferMemory64) config.wasmUrl = config.wasmUrlMem64;
      config.coreModuleFactory = async (options) => {
        const { default: createCore } = await import(moduleUrl);
        appCore = await createCore(options);
        for (const [index, file] of occupiedPaths.entries()) {
          appCore.FS.writeFile(file, Uint8Array.of(index + 1));
        }
        return appCore;
      };
    }
    bridge = new LlamaWebGpuBridge(config);
    const nativeLoad = ({ modelPath, chunkSize }) => bridge.loadModelFromUrl(location.origin + modelPath, {
      nCtx: 64, nThreads, nGpuLayers: 0, useCache: false,
      forceRemoteFetchBackend: true, remoteFetchChunkBytes: chunkSize,
    });
    const snapshot = async () => {
      const metadata = bridge.getModelMetadata();
      return {
        variant: metadata['llamadart.webgpu.core_variant'],
        execution: metadata['llamadart.webgpu.execution'],
        source: metadata['llamadart.webgpu.model_source'],
        notes: (metadata['llamadart.webgpu.runtime_notes'] || '').split(';'),
        nThreads: Number(metadata['llamadart.webgpu.n_threads']),
        retirements: bridge._coreRetirements,
        tokens: Array.from(await bridge.tokenize('Hello', true)),
      };
    };
    const complete = () => bridge.createCompletion('Hello', { nPredict: 1, temp: 0, seed: 1 });
    for (const [index, load] of loads.entries()) {
      console.log(`REMOTE_FETCH_SMOKE ${settings.scenario} load ${index + 1}/${loads.length}`);
      await nativeLoad(load);
      result.loads.push(await snapshot());
    }
    if (appCore) {
      result.occupiedContents = occupiedPaths.map((file) => Array.from(appCore.FS.readFile(file)));
      result.remoteModelFiles = appCore.FS.readdir('/').filter((file) => file.startsWith('remote_model_')).sort();
    }
    result.completion = await complete();
    if (abortLoad) {
      console.log(`REMOTE_FETCH_SMOKE ${settings.scenario} abort`);
      try {
        await nativeLoad(abortLoad);
      } catch (error) {
        result.abortMessage = error.message;
      }
      result.afterAbortRetirements = bridge._coreRetirements;
      if (!result.abortMessage || result.afterAbortRetirements !== 1) {
        throw new Error(`Expected a native core abort and one retirement, got ${result.abortMessage} and ${result.afterAbortRetirements}`);
      }
      await nativeLoad(recoveryLoad);
      result.recovery = await snapshot();
      result.recoveryCompletion = await complete();
    }
    result.ok = true;
  } catch (error) {
    result.error = String(error?.stack || error);
  } finally {
    try {
      await bridge?.dispose();
    } catch (error) {
      result.ok = false;
      result.disposeError = String(error?.stack || error);
    }
  }
  return result;
}

export const CANCEL_CASES = Object.freeze([
  { name: 'held-head', hold: 'head' },
  { name: 'held-body', hold: 'body' },
  { name: 'held-second-range', hold: 'second' },
  { name: 'before-load', hold: 'none', early: true },
]);

// A staged load blocks the app-owned worker in the same way, so its cancel also
// goes through the handle. The cancel lands before the native call, which
// observes it up front, and the same worker then stages the next model.
export const STAGED_CANCEL_CASE = Object.freeze({ name: 'staged-before-load', hold: 'none', early: true, staged: true });

// Cancels fetch-backed loads at four points (and a staged load in the app-owned worker) and checks that each rejects with an
// AbortError while the native load is blocked, then that the same bridge loads
// again. A bridge-owned worker is cancelled through `signal`. An app-owned
// worker is blocked in the load, so it hands the cancel handle to the page,
// which calls LlamaWebGpuBridge.cancelRemoteFetch.
async function runCancelScenario(settings) {
  const result = { ok: false, crossOriginIsolated, cases: [] };
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  // The server keeps its hold state per tag for its whole life.
  const tagOf = (name) => `${settings.scenario}.${name}`;
  const control = async (verb, name, event = '') =>
    (await fetch(`/hold-${verb}?name=${tagOf(name)}&event=${event}`)).json();
  const urlOf = (name, hold = 'none') =>
    `${location.origin}${settings.modelPath}?cancel=${tagOf(name)}&hold=${hold}`;
  const within = (promise, ms, what) => Promise.race([
    promise,
    new Promise((_, reject) => setTimeout(() => reject(new Error(`timed out waiting for ${what}`)), ms)),
  ]);
  let driver;
  try {
    if (!crossOriginIsolated) throw new Error('Expected cross-origin isolation');
    const { LlamaWebGpuBridge } = await import('/llama_webgpu_bridge.js');
    const wasm64 = settings.memoryMode === 'wasm64';
    const config = {
      preferMemory64: wasm64,
      coreModuleUrl: '/llama_webgpu_core.js',
      wasmUrl: '/llama_webgpu_core.wasm',
      coreModuleUrlMem64: '/llama_webgpu_core_mem64.js',
      wasmUrlMem64: '/llama_webgpu_core_mem64.wasm',
    };
    const options = {
      nCtx: 64, nThreads: 4, nGpuLayers: 0, useCache: false, forceRemoteFetchBackend: true,
      remoteFetchChunkBytes: settings.chunkSize, modelBytesHint: settings.modelBytes,
    };
    const outcomeOf = (promise) => promise.then(
      () => ({ name: 'ok' }), (error) => ({ name: error.name, message: error.message }));
    if (settings.scenario === 'app-worker-cancel') {
      const worker = new Worker('/app_cancel_worker.mjs', { type: 'module' });
      const calls = new Map();
      let nextId = 0;
      worker.onmessage = ({ data }) => calls.get(data.id)?.[data.type](data);
      const send = (message) => {
        const id = ++nextId;
        const call = {};
        const handle = new Promise((resolve) => { call.handle = resolve; });
        const done = new Promise((resolve) => { call.done = resolve; });
        calls.set(id, call);
        worker.postMessage({ ...message, id });
        return { handle, done };
      };
      await send({ cmd: 'init', config: { ...config, disableWorker: true } }).done;
      driver = {
        load(url, early, staged) {
          const call = send({
            cmd: 'load', url, early, options: staged ? { ...options, forceRemoteFetchBackend: false } : options,
          });
          return {
            cancel: async () => LlamaWebGpuBridge.cancelRemoteFetch((await call.handle).handle),
            settled: call.done.then(({ outcome }) => outcome),
          };
        },
        snapshot: (withTokens) => send({ cmd: 'snapshot', withTokens }).done,
        dispose: async () => { await send({ cmd: 'dispose' }).done; worker.terminate(); },
      };
    } else {
      const bridge = new LlamaWebGpuBridge({ ...config, disableWorker: false });
      driver = {
        load(url, early) {
          const abort = new AbortController();
          return {
            cancel: async () => abort.abort(),
            settled: outcomeOf(bridge.loadModelFromUrl(url, {
              ...options,
              signal: abort.signal,
              ...(early ? { progressCallback: () => abort.abort() } : {}),
            })),
          };
        },
        async snapshot(withTokens) {
          const metadata = bridge.getModelMetadata();
          return {
            notes: (metadata['llamadart.webgpu.runtime_notes'] || '').split(';'),
            retirements: bridge._coreRetirements ?? 0,
            execution: metadata['llamadart.webgpu.execution'],
            ...(withTokens ? { tokens: Array.from(await bridge.tokenize('Hello', true)) } : {}),
          };
        },
        dispose: () => bridge.dispose(),
      };
    }

    window.__smokeStage = 'baseline';
    const baseline = driver.load(urlOf('baseline'), false);
    result.baseline = { outcome: await within(baseline.settled, 60000, 'the baseline load') };
    result.baseline.snapshot = await driver.snapshot(true);
    for (const spec of settings.cases) {
      window.__smokeStage = spec.name;
      console.log(`REMOTE_FETCH_SMOKE ${settings.scenario} ${spec.name}`);
      const before = await driver.snapshot(false);
      await control('mark', spec.name, 'case-start');
      const run = driver.load(urlOf(spec.name, spec.hold), spec.early === true, spec.staged === true);
      if (!spec.early) {
        for (let attempt = 0; !(await control('status', spec.name)).held; attempt += 1) {
          if (attempt > 3000) throw new Error(`${spec.name}: the request was never held`);
          await sleep(10);
        }
        await control('mark', spec.name, 'cancel');
        await run.cancel();
      }
      const outcome = await within(run.settled, 20000, `${spec.name} to settle`);
      await sleep(400);
      await control('release', spec.name);
      await sleep(200);
      const after = await driver.snapshot(false);
      const next = await within(
        driver.load(urlOf(`${spec.name}-next`), false, spec.staged === true).settled, 60000, 'the next load');
      result.cases.push({
        ...spec, outcome, before, after, next, nextSnapshot: await driver.snapshot(true),
      });
    }
    await driver.dispose();
    driver = null;
    result.ok = true;
  } catch (error) {
    result.error = String(error?.stack || error);
  } finally {
    try {
      await driver?.dispose();
    } catch (error) {
      result.ok = false;
      result.disposeError = String(error?.stack || error);
    }
  }
  return result;
}

export function renderAppCancelWorker() {
  return `import { LlamaWebGpuBridge } from '/llama_webgpu_bridge.js';
let bridge;
const snapshot = async (withTokens) => {
  const metadata = bridge.getModelMetadata();
  return {
    notes: (metadata['llamadart.webgpu.runtime_notes'] || '').split(';'),
    retirements: bridge._coreRetirements ?? 0,
    execution: metadata['llamadart.webgpu.execution'],
    ...(withTokens ? { tokens: Array.from(await bridge.tokenize('Hello', true)) } : {}),
  };
};
self.onmessage = async ({ data }) => {
  const { id, cmd } = data;
  try {
    if (cmd === 'init') {
      bridge = new LlamaWebGpuBridge(data.config);
      self.postMessage({ id, type: 'done' });
    } else if (cmd === 'load') {
      const onRemoteFetchCancelHandle = (handle) => {
        if (data.early) LlamaWebGpuBridge.cancelRemoteFetch(handle);
        else self.postMessage({ id, type: 'handle', handle });
      };
      let outcome = { name: 'ok' };
      try {
        await bridge.loadModelFromUrl(data.url, { ...data.options, onRemoteFetchCancelHandle });
      } catch (error) {
        outcome = { name: error.name, message: error.message };
      }
      self.postMessage({ id, type: 'done', outcome });
    } else if (cmd === 'snapshot') {
      self.postMessage({ id, type: 'done', ...(await snapshot(data.withTokens)) });
    } else if (cmd === 'dispose') {
      await bridge?.dispose();
      self.postMessage({ id, type: 'done' });
    }
  } catch (error) {
    self.postMessage({ id, type: 'done', outcome: { name: 'HarnessError', message: String(error?.stack || error) } });
  }
};
`;
}

export function renderAppWorker() {
  return `const runBrowserCase = ${runBrowserCase.toString()};
self.onmessage = async ({ data: settings }) => self.postMessage(await runBrowserCase(settings, true));
`;
}

export function renderHarness(settings) {
  const run = settings.cancel ? `
const runCancelScenario = ${runCancelScenario.toString()};
window.__smokeResult = await runCancelScenario(settings);` : settings.scenario === 'bridge-worker' ? `
const runBrowserCase = ${runBrowserCase.toString()};
window.__smokeResult = await runBrowserCase(settings, false);` : `
const worker = new Worker('/app_worker.mjs', { type: 'module' });
try {
  window.__smokeResult = await new Promise((resolve) => {
    worker.onmessage = ({ data }) => resolve(data);
    worker.onerror = (event) => resolve({ ok: false, error: event.message });
    worker.postMessage(settings);
  });
} finally {
  worker.terminate();
}`;
  return `<!doctype html>
<meta charset="utf-8">
<title>Remote fetch backend</title>
<script type="module">
const settings = ${JSON.stringify(settings)};
window.__smokeStage = settings.scenario;
${run}
</script>
`;
}

// Asserts one cancel scenario from its page result and the server's event timeline.
export function assertCancelScenario(result, { scenario, cases }) {
  assert.equal(result.ok, true, [result.error, result.disposeError].filter(Boolean).join('\n'));
  assert.equal(result.crossOriginIsolated, true);
  assert.equal(result.baseline.outcome.name, 'ok');
  assert.ok(result.baseline.snapshot.tokens.length > 0);
  assert.equal(result.cases.length, cases.length);
  for (const spec of cases) {
    const entry = result.cases.find(({ name }) => name === spec.name);
    const events = result.holdEvents.filter(({ name }) => name === `${scenario}.${spec.name}`);
    const index = (event) => events.findIndex((candidate) => candidate.event === event);
    const label = `${scenario} ${spec.name}`;
    assert.ok(entry, `${label}: no result`);
    assert.equal(entry.outcome.name, 'AbortError', `${label}: ${JSON.stringify(entry.outcome)}`);
    assert.equal(entry.next.name, 'ok', `${label}: the next load failed ${JSON.stringify(entry.next)}`);
    assert.deepEqual(entry.nextSnapshot.tokens, result.baseline.snapshot.tokens, `${label}: tokens differ`);
    assert.equal(entry.after.retirements, entry.before.retirements, `${label}: a core was retired`);
    const staged = spec.staged === true;
    for (const note of ['model_fs_write_abort', 'model_fetch_backend_failed', ...(staged ? [] : ['model_staging_js_backed'])]) {
      assert.ok(!entry.after.notes.includes(note), `${label}: unexpected note ${note}`);
    }
    const [armed, cancelled, other] = staged
      ? ['model_load_cancel_armed', 'model_load_cancelled', 'model_fetch_backend_cancel_armed']
      : ['model_fetch_backend_cancel_armed', 'model_fetch_backend_cancelled', 'model_load_cancel_armed'];
    assert.ok(entry.after.notes.includes(armed), `${label}: the load was not armed`);
    assert.ok(!entry.after.notes.includes(other), `${label}: armed through the other load path`);
    // The bridge-owned facade keeps the previous model's notes; the app-owned worker reports the failed load's.
    if (scenario === 'app-worker-cancel') {
      assert.ok(entry.after.notes.includes(cancelled), `${label}: no cancelled note`);
    }
    if (staged) {
      assert.ok(!events.some(({ event }) => event === 'held'), `${label}: a response was held`);
      continue;
    }
    // Nothing the cancelled load did may follow the cancel mark. An early cancel
    // lands before the native call, so only the JS size probe may precede it.
    const mark = index(spec.early ? 'case-start' : 'cancel');
    assert.ok(mark >= 0, `${label}: no cancel mark`);
    const afterMark = events.slice(mark + 1).filter(({ event }) => event === 'request');
    const allowed = spec.early ? (request) => request.method === 'GET' && request.range === 'bytes=0-0' : () => false;
    assert.deepEqual(afterMark.filter((request) => !allowed(request)), [], `${label}: requests after the cancel`);
    if (!spec.early) {
      const held = events.find(({ event }) => event === 'held');
      assert.ok(held, `${label}: no held request`);
      assert.equal(held.method, spec.hold === 'head' ? 'HEAD' : 'GET');
      const closed = index('held-closed');
      assert.ok(closed > index('cancel') && closed < index('release'), `${label}: held response did not close before release`);
      assert.equal(events[closed].finished, false, `${label}: held response was released, not aborted`);
    } else {
      assert.ok(!events.some(({ method, range }) => method === 'HEAD' || (method === 'GET' && range !== 'bytes=0-0')),
        `${label}: a WasmFS request was issued`);
    }
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const model = await fsp.readFile(await resolvePinnedModel(args));
  assert.ok(model.length > 2 * LARGE_CHUNK_SIZE, 'Use a model larger than two chunks to trigger WasmFS range fetches');
  const abortLoad = { modelPath: ABORT_MODEL_PATH, chunkSize: CHUNK_SIZE };
  const recoveryLoad = { modelPath: `${MODEL_PATH}?load=recovery`, chunkSize: LARGE_CHUNK_SIZE };
  const scenarios = [
    { scenario: 'app-worker', loads: repeatedLoads(MODEL_PATH), nThreads: 4, abortLoad, recoveryLoad },
    { scenario: 'bridge-worker', loads: repeatedLoads(SIGNED_MODEL_PATH), nThreads: 4, abortLoad, recoveryLoad },
    ...['bridge-worker-cancel', 'app-worker-cancel'].map((scenario) => ({
      scenario,
      cancel: true,
      cases: scenario === 'app-worker-cancel' ? [...CANCEL_CASES, STAGED_CANCEL_CASE] : CANCEL_CASES,
      modelPath: MODEL_PATH,
      modelBytes: model.length,
      chunkSize: CHUNK_SIZE,
      loads: [],
    })),
    {
      scenario: 'app-worker-collision',
      loads: [{ modelPath: MODEL_PATH, chunkSize: CHUNK_SIZE }],
      nThreads: 1,
      occupiedPaths: ['/remote_model_1.gguf', '/remote_model_2.gguf'],
    },
  ];
  const results = await withTempDir('remote-fetch-backend-', async (webRoot) => {
    await copyBridgeArtifacts(args.distDir, webRoot);
    if (args.memoryMode === 'wasm64') await copyMemory64Artifacts(args.distDir, webRoot);
    await fsp.writeFile(path.join(webRoot, 'app_worker.mjs'), renderAppWorker());
    await fsp.writeFile(path.join(webRoot, 'app_cancel_worker.mjs'), renderAppCancelWorker());
    await fsp.writeFile(path.join(webRoot, 'tracked-core.js'), renderTrackedCore('llama_webgpu_core'));
    if (args.memoryMode === 'wasm64') {
      await fsp.writeFile(path.join(webRoot, 'tracked-core-mem64.js'), renderTrackedCore('llama_webgpu_core_mem64'));
    }
    return withModelRangeServer(webRoot, model, async (url, requests, mounts, holdEvents) => {
      const cases = {};
      for (const entry of scenarios) {
        requests.length = 0;
        mounts.length = 0;
        holdEvents.length = 0;
        const { scenario } = entry;
        const settings = { ...entry, memoryMode: args.memoryMode };
        await fsp.writeFile(path.join(webRoot, 'index.html'), renderHarness(settings));
        const result = await runPollingPlaywright(url, args.timeoutMs, args.artifactsDir, {
          artifactPrefix: `remote-fetch-${args.memoryMode}-${scenario}`,
          stageMarker: 'REMOTE_FETCH_SMOKE',
          stagePrefix: scenario,
          transform(payload) {
            payload.requests = requests.slice();
            payload.mounts = mounts.slice();
            payload.holdEvents = holdEvents.slice();
          },
        }).catch((error) => ({ ok: false, error: String(error?.stack || error), requests: requests.slice() }));
        cases[scenario] = result;
      }
      return cases;
    });
  });

  const failures = [];
  const assertLoad = (load, { scenario, nThreads, occupiedPaths }, retirements, tokens) => {
    // The custom factory selects its core directly, outside variant detection.
    if (!occupiedPaths) assert.equal(load.variant, args.memoryMode);
    if (scenario === 'bridge-worker') assert.equal(load.execution, 'worker');
    assert.equal(load.source, 'network-fetch');
    assert.ok(load.notes.includes('model_source_fetch_backend'));
    assert.ok(!load.notes.some((note) => note.startsWith('model_fetch_backend_failed')));
    assert.equal(load.nThreads, nThreads);
    assert.equal(load.retirements, retirements);
    assert.ok(load.tokens.length > 0, 'tokenize returned no tokens');
    assert.deepEqual(load.tokens, tokens);
  };
  for (const entry of scenarios) {
    const { scenario, loads, occupiedPaths, abortLoad, recoveryLoad } = entry;
    const result = results[scenario];
    if (entry.cancel) {
      try {
        assertCancelScenario(result, entry);
      } catch (error) {
        failures.push(`${scenario}: ${error.message}\nHold events: ${JSON.stringify(result.holdEvents)}`);
      }
      continue;
    }
    try {
      assert.equal(result.ok, true, [result.error, result.disposeError].filter(Boolean).join('\n'));
      assert.equal(result.crossOriginIsolated, true);
      assert.equal(result.loads.length, loads.length);
      const tokens = result.loads[0].tokens;
      for (const load of result.loads) assertLoad(load, entry, 0, tokens);
      assert.ok(result.completion?.length > 0, 'completion returned no text');
      if (occupiedPaths) {
        assert.deepEqual(result.occupiedContents, occupiedPaths.map((_, index) => [index + 1]));
        assert.deepEqual(result.remoteModelFiles, occupiedPaths.map((file) => path.basename(file)));
      }
      const expectedRequests = [...loads];
      if (abortLoad) {
        assert.match(result.abortMessage, /^Aborted\(/);
        assert.equal(result.afterAbortRetirements, 1);
        assertLoad(result.recovery, entry, 1, tokens);
        assert.equal(result.recoveryCompletion, result.completion);
        assert.deepEqual(result.mounts.map(({ url }) => url),
          [...loads, recoveryLoad].map(({ modelPath }) => modelPath));
        const originalCore = result.mounts[0].core;
        assert.ok(originalCore);
        for (const mount of result.mounts.slice(0, -1)) assert.equal(mount.core, originalCore);
        assert.ok(result.mounts.at(-1).core);
        assert.notEqual(result.mounts.at(-1).core, originalCore);
        for (const mount of result.mounts) assert.deepEqual(mount.files, []);
        expectedRequests.push(abortLoad, recoveryLoad);
      }
      const expectedPaths = new Set(expectedRequests.map(({ modelPath }) => modelPath));
      assert.ok(result.requests.every(({ url }) => expectedPaths.has(url)), 'unexpected model URL');
      for (const { modelPath, chunkSize } of expectedRequests) {
        assertModelRequests(result.requests.filter(({ url }) => url === modelPath), modelPath, chunkSize);
      }
    } catch (error) {
      failures.push(`${scenario}: ${error.message}\nRequests: ${JSON.stringify(result.requests)}`);
    }
  }
  assert.equal(failures.length, 0, failures.join('\n'));
  for (const scenario of ['bridge-worker-cancel', 'app-worker-cancel']) {
    assert.deepEqual(results[scenario].baseline.snapshot.tokens, results['app-worker'].loads[0].tokens);
  }
  assert.deepEqual(results['bridge-worker'].loads[0].tokens, results['app-worker'].loads[0].tokens);
  assert.deepEqual(results['app-worker-collision'].loads[0].tokens, results['app-worker'].loads[0].tokens);
  console.log(JSON.stringify({ ok: true, memoryMode: args.memoryMode, scenarios: Object.keys(results) }));
}

if (import.meta.main) await runMain('remote fetch backend', main);
