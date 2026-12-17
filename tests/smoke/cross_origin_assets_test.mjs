import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

import {
  coreFileStem, coreWithoutWorkerHook, parseArgs, renderHarness, verifyScenario,
} from '../../scripts/smoke/cross_origin_assets.mjs';

function result({ single = false, direct = false, notes = [] } = {}) {
  return {
    isolated: !single,
    sharedMemory: single ? 'undefined' : 'function',
    violations: [],
    completionTokens: 6,
    metadata: {
      'llamadart.webgpu.execution': direct ? 'main-thread' : 'worker',
      'llamadart.webgpu.n_threads': single ? '1' : '4',
      'llamadart.webgpu.core_variant': 'wasm32',
      'llamadart.webgpu.runtime_notes': [...(single ? ['core_single_thread'] : []), ...notes].join(';'),
    },
  };
}

test('the smoke selects a memory mode and accepts one case or the full matrix', () => {
  const options = parseArgs(['--dist-dir', '/tmp/build', '--case', 'old-core', '--memory-mode', 'wasm64']);
  assert.equal(options.distDir, '/tmp/build');
  assert.equal(options.case, 'old-core');
  assert.equal(options.memoryMode, 'wasm64');
  assert.equal(parseArgs([]).case, null);
  assert.throws(() => parseArgs(['--case', 'unknown']));
  assert.equal(coreFileStem('wasm64', true), 'llama_webgpu_core_mem64_st');
});

test('the harness serves bridge and core from the CDN and monitors security violations', () => {
  const cdn = 'http://127.0.0.1:3001';
  const single = renderHarness('plain-st-direct', cdn, 'wasm32');
  assert.match(single, /"disableWorker":true/);
  assert.match(single, /"allowSingleThreadCore":true/);
  assert.ok(single.includes(cdn + '/llama_webgpu_core_st.js'));
  assert.match(single, /securitypolicyviolation/);
  assert.match(single, /nGpuLayers: 0/);
  assert.match(renderHarness('plain-st', cdn, 'wasm32'), /"workerUrl":"http:[^"]+\/llama_webgpu_bridge\.js"/);
  assert.match(renderHarness('relative-st', cdn, 'wasm32'), /"coreModuleUrl":"\.\/llama_webgpu_core_st\.js"/);
  assert.match(renderHarness('old-core', cdn, 'wasm64'), /\/old\/llama_webgpu_core_mem64\.js/);
});

test('the harness waits for queued CSP events before publishing the result', async () => {
  const window = {};
  const error = Object.assign(new Error('CSP denied a pthread worker'), {
    name: 'BlobWorkerBlockedError', code: 'BLOB_WORKER_BLOCKED', reason: 'csp', target: 'pthread',
  });
  let onViolation;
  class LlamaWebGpuBridge {
    async loadModelFromUrl() { throw error; }
    async dispose() {
      setTimeout(() => onViolation({ effectiveDirective: 'worker-src', blockedURI: 'blob' }), 0);
    }
  }
  const source = renderHarness('csp-threaded', 'http://cdn.test', 'wasm64')
    .replace(/const \{ .+ \} = await import\(.+\);/, '');
  await runInNewContext(`(async () => {${source}})()`, {
    window, LlamaWebGpuBridge, BlobWorkerBlockedError: Error, crossOriginIsolated: true,
    addEventListener: (_name, listener) => { onViolation = listener; },
    clearInterval, setInterval, setTimeout, performance,
  });
  assert.equal(window.__crossOriginSmoke.violations.length, 1);
  assert.equal(window.__crossOriginSmoke.error.typed, true);
});

const directWorker = 'var worker;worker=new Worker(new URL("llama_webgpu_core.js",import.meta.url),{type:"module"});';
const hookAssignment = 'var Worker=Module[Symbol.for("llamadart.pthreadWorker")]||';
for (const [label, fallback] of [
  ['captured', 'globalThis.Worker;'],
  ['dynamic', '(typeof globalThis.Worker==="function"?function(u,o){return new globalThis.Worker(u,o)}:undefined);'],
]) {
  test(`the legacy control removes the ${label} hook and keeps the direct worker branch`, () => {
    assert.equal(coreWithoutWorkerHook(hookAssignment + fallback + directWorker), directWorker);
  });
}

test('the legacy control rejects a core without a recognized worker hook', () => {
  assert.throws(() => coreWithoutWorkerHook(directWorker), /could not find the generated pthread hook/);
  assert.throws(() => coreWithoutWorkerHook(hookAssignment + 'otherWorker;' + directWorker),
    /could not find the generated pthread hook/);
});

test('the direct single-thread acceptance rejects an extra worker or CSP violation', () => {
  const direct = result({ single: true, direct: true });
  verifyScenario('plain-st-direct', 'wasm32', direct, [], 1);
  verifyScenario('csp-st-direct', 'wasm32', direct, [], 1);
  assert.throws(() => verifyScenario('plain-st-direct', 'wasm32', direct, ['blob:x'], 1), /worker count/);
  const blocked = { ...direct, violations: [{ directive: 'worker-src', blocked: 'blob' }] };
  assert.throws(() => verifyScenario('csp-st-direct', 'wasm32', blocked, [], 1));
});

test('the threaded acceptance checks the requested topology and one Wasm load', () => {
  const worker = result({ notes: ['worker_start:blob', 'pthread_start:blob'] });
  const workers = Array(7).fill('blob:http://example.test/worker');
  verifyScenario('isolated-threaded', 'wasm32', worker, workers, 1);
  verifyScenario('isolated-threaded', 'wasm32', worker, workers, 1, 'firefox');
  assert.throws(() => verifyScenario('isolated-threaded', 'wasm32', worker, workers, 2), /Wasm requests/);
  assert.throws(() => verifyScenario('isolated-threaded', 'wasm32', worker, ['http://app.test/worker', ...workers], 1));
});

test('CSP acceptance requires a prompt typed pthread rejection', () => {
  const blocked = {
    isolated: true,
    sharedMemory: 'function',
    violations: [{ directive: 'worker-src', blocked: 'blob' }],
    error: { name: 'BlobWorkerBlockedError', code: 'BLOB_WORKER_BLOCKED', reason: 'csp', target: 'pthread', typed: true, elapsedMs: 50 },
  };
  verifyScenario('csp-threaded', 'wasm32', blocked, [], 0);
  verifyScenario('csp-threaded', 'wasm64', { ...blocked, violations: Array(8).fill(blocked.violations[0]) }, [], 0);
  const slow = { ...blocked, error: { ...blocked.error, elapsedMs: 2000 } };
  assert.throws(() => verifyScenario('csp-threaded', 'wasm32', slow, [], 0), /did not reject promptly/);
  const untyped = { ...blocked, error: { ...blocked.error, typed: false } };
  assert.throws(() => verifyScenario('csp-threaded', 'wasm32', untyped, [], 0));
});

test('Firefox CSP checks cap pthread attempts even when some violations are unreported', () => {
  const blocked = {
    isolated: true,
    sharedMemory: 'function',
    violations: Array(7).fill({ directive: 'worker-src', blocked: 'blob' }),
    error: { name: 'BlobWorkerBlockedError', code: 'BLOB_WORKER_BLOCKED', reason: 'csp', target: 'pthread', typed: true, elapsedMs: 50 },
  };
  const workers = ['blob:http://app.test/bridge', ...Array(8).fill('blob:http://app.test/pthread')];
  verifyScenario('csp-threaded-worker', 'wasm64', blocked, workers, 2, 'firefox');
  assert.throws(() => verifyScenario('csp-threaded-worker', 'wasm64',
    blocked, [...workers, workers.at(-1)], 2, 'firefox'), /unexpected blob worker/);
  assert.throws(() => verifyScenario('csp-threaded-worker', 'wasm64',
    { ...blocked, violations: [] }, workers, 2, 'firefox'), /worker-src CSP violations/);
});

test('a worker response CSP reports csp in Chromium and unavailable in Firefox', () => {
  const error = {
    name: 'BlobWorkerBlockedError', code: 'BLOB_WORKER_BLOCKED', reason: 'csp',
    target: 'pthread', typed: true, elapsedMs: 50,
  };
  const blocked = { isolated: true, sharedMemory: 'function', violations: [], error };
  const firefox = { ...blocked, error: { ...error, reason: 'unavailable' } };
  verifyScenario('csp-threaded-worker-response', 'wasm32', blocked, ['http://app.test/worker.js'], 0, 'chromium');
  verifyScenario('csp-threaded-worker-response', 'wasm32', firefox, ['http://app.test/worker.js'], 0, 'firefox');
  assert.throws(() => verifyScenario('csp-threaded-worker-response', 'wasm32', blocked, [], 0, 'firefox'));
  assert.throws(() => verifyScenario('csp-threaded-worker-response', 'wasm32', firefox, [], 0, 'chromium'));
  assert.equal(parseArgs(['--browser', 'firefox']).browser, 'firefox');
  const docs = readFileSync(new URL('../../docs/api.md', import.meta.url), 'utf8');
  assert.match(docs, /reason` is best-effort[\s\S]*Firefox reports `unavailable`/);
  assert.match(docs, /one CSP violation per pool worker/);
});

test('Firefox uses the CDN blob worker when the core assets resolve the same way', () => {
  const worker = result({ single: true, notes: ['worker_start:blob'] });
  const fallback = result({ single: true, direct: true, notes: ['worker_start_blocked:csp'] });
  fallback.metadata['llamadart.webgpu.worker_fallback_reason'] = 'Bridge worker crashed';
  fallback.fallbackMs = 100;
  const blob = ['blob:http://app.test/worker'];
  verifyScenario('plain-st-default-worker', 'wasm32', worker, blob, 1, 'firefox');
  assert.throws(() => verifyScenario('plain-st-default-worker', 'wasm32', fallback, blob, 1, 'firefox'), /main-thread/);

  fallback.violations = [{ directive: 'worker-src', blocked: 'blob' }];
  verifyScenario('csp-st', 'wasm32', fallback, blob, 1, 'firefox');
  fallback.violations = [];
  fallback.metadata['llamadart.webgpu.runtime_notes'] = 'core_single_thread';
  for (const name of ['relative-st', 'relative-wasm-st', 'split-relative-core-st']) {
    verifyScenario(name, 'wasm32', fallback, ['http://cdn.test/attempt'], 1, 'firefox');
    assert.throws(() => verifyScenario(name, 'wasm32', fallback, blob, 1, 'firefox'), /worker URL origins/);
  }
});
