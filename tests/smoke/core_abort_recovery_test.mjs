import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';

import {
  parseArgs, renameProjectorTensor, renderHarness, renderInstrumentedCore, runDist, selectCases,
} from '../../scripts/smoke/core_abort_recovery.mjs';
import { REQUIRED_ARTIFACTS, withTempDir } from '../../scripts/smoke/support.mjs';

test('abort recovery smoke defaults to every runtime mode on the threaded wasm32 core', () => {
  const args = parseArgs([]);
  assert.equal(args.threading, 'default');
  assert.equal(args.memoryMode, 'wasm32');
  assert.equal(args.runtimeMode, 'all');
  assert.equal(args.case, null);
});

test('abort recovery smoke accepts pinned single-thread, baseline and case selections', () => {
  const args = parseArgs([
    '--dist-dir', 'dist', '--baseline-dist-dir', 'main-dist', '--threading', 'single',
    '--memory-mode', 'wasm64', '--runtime-mode', 'direct', '--case', 'older-iframe',
  ]);
  assert.equal(args.distDir, 'dist');
  assert.equal(args.baselineDistDir, 'main-dist');
  assert.equal(args.threading, 'single');
  assert.equal(args.memoryMode, 'wasm64');
  assert.equal(args.runtimeMode, 'direct');
  assert.equal(args.case, 'older-iframe');
  assert.throws(() => parseArgs(['--case', 'invalid']), /invalid choice/);
  assert.throws(() => parseArgs(['--runtime-mode', 'invalid']), /invalid choice/);
});

test('the instrumented core hides the exported RuntimeError only for the older-core case', () => {
  const current = renderInstrumentedCore('llama_webgpu_core_st');
  assert.match(current, /import createCore from '\/llama_webgpu_core_st\.js'/);
  assert.match(current, /\{"hideRuntimeError":false\}/);
  assert.match(renderInstrumentedCore('llama_webgpu_core', { hideRuntimeError: true }), /\{"hideRuntimeError":true\}/);
});

test('the harness page embeds its scenario settings', () => {
  const page = renderHarness({ scenario: 'next-token', worker: true, single: false });
  assert.match(page, /await runBrowserCase\(\{"scenario":"next-token","worker":true,"single":false\}\)/);
});

test('the projector case runs only when selected, in both runtimes', () => {
  const scenarios = (argv) => selectCases(parseArgs(argv)).map(({ scenario, worker }) => `${worker ? 'worker' : 'direct'}:${scenario}`);
  assert.ok(!scenarios([]).some((name) => name.endsWith(':projector')));
  assert.deepEqual(scenarios(['--case', 'projector']), ['direct:projector', 'worker:projector']);
  assert.deepEqual(scenarios(['--case', 'projector', '--runtime-mode', 'worker']), ['worker:projector']);
});

test('the projector case reads the multimodal fixtures from flags or the multimodal smoke environment', () => {
  const names = ['MODEL_PATH', 'MODEL_URL', 'MODEL_SHA256', 'MMPROJ_PATH', 'MMPROJ_URL', 'MMPROJ_SHA256', 'MODEL_CACHE']
    .map((name) => `LLAMA_WEBGPU_MULTIMODAL_${name}`);
  const saved = Object.fromEntries(names.map((name) => [name, process.env[name]]));
  try {
    for (const name of names) delete process.env[name];
    const defaults = parseArgs([]);
    assert.equal(defaults.multimodalModelPath, null);
    assert.equal(defaults.mmprojSha256, '');
    assert.equal(defaults.multimodalModelCacheDir, '~/.cache/llama-web-bridge/multimodal-smoke-models');
    process.env.LLAMA_WEBGPU_MULTIMODAL_MODEL_URL = 'https://models.test/model.gguf';
    process.env.LLAMA_WEBGPU_MULTIMODAL_MMPROJ_SHA256 = 'abc';
    const fromEnv = parseArgs([]);
    assert.equal(fromEnv.multimodalModelUrl, 'https://models.test/model.gguf');
    assert.equal(fromEnv.mmprojSha256, 'abc');
    const fromFlags = parseArgs(['--case', 'projector', '--multimodal-model-path', 'm.gguf', '--mmproj-path', 'p.gguf',
      '--multimodal-model-sha256', 'def', '--mmproj-url', 'https://models.test/p.gguf']);
    assert.deepEqual(
      [fromFlags.case, fromFlags.multimodalModelPath, fromFlags.mmprojPath, fromFlags.multimodalModelSha256, fromFlags.mmprojUrl],
      ['projector', 'm.gguf', 'p.gguf', 'def', 'https://models.test/p.gguf'],
    );
  } finally {
    for (const [name, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[name];
      else process.env[name] = value;
    }
  }
});

test('the missing-tensor projector renames only the patch embedding', () => {
  const name = Buffer.from('v.patch_embd.weight');
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(name.length));
  const original = Buffer.concat([Buffer.from('GGUF....'), length, name, Buffer.from('tail')]);
  const patched = renameProjectorTensor(original);
  assert.equal(patched.length, original.length);
  assert.equal(patched.toString('latin1'), original.toString('latin1').replace('v.patch_embd.weight', 'v.patch_embX.weight'));
  assert.equal(original.includes(name), true, 'the source buffer is not modified');
  assert.throws(() => renameProjectorTensor(Buffer.from('GGUF without the tensor')), /no v\.patch_embd\.weight tensor/);
});

test('the projector harness page embeds the projector fixtures', () => {
  const page = renderHarness({ scenario: 'projector', worker: false, projector: { failures: 5, leakTolerance: 4096 } });
  assert.match(page, /"projector":\{"failures":5,"leakTolerance":4096\}/);
  assert.match(page, /if \(scenario === 'projector'\)/);
});

async function withTimedCases(testCases) {
  await withTempDir('core-abort-budget-test-', async (dist) => {
    const model = path.join(dist, 'model.gguf');
    await Promise.all([...REQUIRED_ARTIFACTS.map((file) => path.join(dist, file)), model]
      .map((file) => writeFile(file, '')));
    await testCases((elapsedMs, timeoutMs = 90000, payload = { ok: true, parity: { tokens: [42] } }) => {
      let clock = 0;
      const args = parseArgs(['--timeout-ms', String(timeoutMs)]);
      const cases = [{ scenario: 'parity', worker: false, staging: false }];
      return runDist(args, dist, model, cases, null, {
        now: () => clock,
        launchBrowser: async () => ({
          close: async () => {},
          newContext: async () => ({
            close: async () => {},
            newPage: async () => ({
              on() {},
              async goto() { clock += elapsedMs; },
              async evaluate() { return { ...payload }; },
            }),
          }),
        }),
      });
    });
  });
}

test('runDist rejects passing cases over half the default timeout', () => withTimedCases(async (runCase) => {
  for (const elapsedMs of [70000, 66000, 45001]) {
    await assert.rejects(runCase(elapsedMs), {
      message: `default-wasm32-direct-parity: passed in ${elapsedMs}ms, exceeding half of --timeout-ms (45000ms of 90000ms)`,
    });
  }
}));

test('runDist accepts the half-timeout boundary and keeps parity results deterministic', () => withTimedCases(async (runCase) => {
  const expected = { 'default-wasm32-direct-parity': { tokens: [42] } };
  assert.deepEqual(await runCase(44999), expected);
  assert.deepEqual(await runCase(45000), expected);
  assert.deepEqual(await runCase(60000, 120000), expected);
  await assert.rejects(runCase(60001, 120000), /60001ms.*--timeout-ms \(60000ms of 120000ms\)/);
}));

test('runDist reports the browser error when a slow case fails', () => withTimedCases(async (runCase) => {
  await assert.rejects(runCase(70000, 90000, { ok: false, error: 'native regression', events: ['failed to load'] }),
    /default-wasm32-direct-parity: native regression\n\["failed to load"\]/);
}));

test('the native cancel reader case runs in both runtimes as a staged reader case', () => {
  assert.deepEqual(
    selectCases(parseArgs(['--case', 'reader-native-cancel'])).map(({ scenario, worker, staging }) => [scenario, worker, staging]),
    [['reader-native-cancel', false, true], ['reader-native-cancel', true, true]],
  );
  assert.ok(selectCases(parseArgs([])).some(({ scenario }) => scenario === 'reader-native-cancel'));
});
