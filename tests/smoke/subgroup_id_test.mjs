import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  AUTO_FA_RECREATE_LOG,
  CASES,
  FLASH_ATTN_ENABLED_LOG,
  SUBGROUP_WGSL,
  parseArgs,
  renderHarness,
  renderProbe,
  validateBufferCounts,
  validateRun,
} from '../../scripts/smoke/subgroup_id.mjs';

const passing = (subgroup, overrides = {}) => ({
  ok: true,
  adapterSubgroups: true,
  nativeSubgroupId: true,
  deviceErrors: [],
  shaders: { total: 4, subgroup },
  buffers: { total: 40, storage: 12 },
  limits: [4294967292],
  outputs: ['Paris', 'Paris'],
  autoFaRecreateLogs: 0,
  flashAttnEnabled: true,
  coreVariant: 'wasm32',
  backend: 'WebGPU, CPU',
  backends: 'WebGPU,CPU',
  execution: 'worker',
  workerFallbackReason: null,
  ...overrides,
});
const autoFaPassing = (overrides = {}) => passing(0, {
  autoFaRecreateLogs: 1,
  flashAttnEnabled: false,
  disabledBackend: 'WebGPU, CPU',
  disabledBackends: 'WebGPU,CPU',
  disabledRecreateLogs: 0,
  disabledStateBytes: 1024,
  disabledOutput: 'Paris',
  disabledStateLoaded: true,
  ...overrides,
});
const run = (featureCase, result) => validateRun({ featureCase, runtimeMode: 'worker', memoryMode: 'wasm32', result });

test('subgroup WGSL detection covers the directive and both builtins', () => {
  for (const code of ['enable subgroups;', '@builtin(subgroup_id) i: u32', '@builtin(num_subgroups) n: u32']) {
    assert.match(code, SUBGROUP_WGSL);
  }
  assert.doesNotMatch('@compute @workgroup_size(64) fn main() {}', SUBGROUP_WGSL);
});

test('subgroup shaders are required only where the browser has subgroup_id', () => {
  assert.deepEqual(run('no-subgroup-id', passing(0, { autoFaRecreateLogs: 1, flashAttnEnabled: false })), []);
  assert.deepEqual(run('native', passing(2)), []);
  assert.deepEqual(run('native', { ...passing(0), nativeSubgroupId: false }), []);
  assert.match(run('no-subgroup-id', passing(2, { autoFaRecreateLogs: 1, flashAttnEnabled: false }))[0], /2 shaders use subgroups/);
  assert.match(run('native', passing(0))[0], /no subgroup shaders/);
});

test('auto FA fallback requires exactly one recreate log, parity, and disabled-state restore', () => {
  assert.deepEqual(run('auto-fa-fallback', autoFaPassing()), []);
  assert.match(run('no-subgroup-id', passing(0, { autoFaRecreateLogs: 0 }))[0], /expected 1 auto FA recreate log, got 0/);
  assert.match(run('auto-fa-fallback', autoFaPassing({ autoFaRecreateLogs: 0 }))[0], /expected 1 auto FA recreate log, got 0/);
  assert.match(run('auto-fa-fallback', autoFaPassing({ autoFaRecreateLogs: 2 }))[0], /expected 1 auto FA recreate log, got 2/);
  assert.match(run('auto-fa-fallback', autoFaPassing({ disabledRecreateLogs: 1 }))[0], /expected 0 disabled FA recreate logs, got 1/);
  assert.match(run('auto-fa-fallback', autoFaPassing({ disabledBackend: 'WASM (Prototype bridge)' }))[0], /unexpected disabled backend label/);
  assert.match(run('auto-fa-fallback', autoFaPassing({ disabledStateBytes: 0 }))[0], /disabled baseline saved empty state/);
  assert.match(run('auto-fa-fallback', autoFaPassing({ disabledOutput: '' }))[0], /disabled baseline returned empty completion/);
  assert.match(run('auto-fa-fallback', autoFaPassing({ disabledOutput: 'Lyon' }))[0], /auto completion differs from explicit disabled completion/);
  assert.match(
    run('auto-fa-fallback', autoFaPassing({ disabledStateLoaded: false, disabledStateLoadError: 'incompatible V transposition' }))[0],
    /disabled state failed to load under auto: incompatible V transposition/,
  );
  assert.match(run('native', passing(2, { autoFaRecreateLogs: 1, flashAttnEnabled: true }))[0], /unexpected auto FA recreate log/);
  assert.deepEqual(run('native', passing(2, { autoFaRecreateLogs: 0, flashAttnEnabled: false })), []);
});

test('device errors, a CPU fallback and a missing adapter feature fail', () => {
  assert.match(run('native', { ...passing(1), deviceErrors: ['bad shader'] })[0], /device errors/);
  assert.match(run('native', { ...passing(1), backend: 'WASM (Prototype bridge)' })[0], /unexpected backend label/);
  assert.match(run('native', { ...passing(1), adapterSubgroups: false })[0], /lacks the subgroups feature/);
});

test('direct and worker smoke reject numbered WebGPU backend labels', () => {
  for (const runtimeMode of ['direct', 'worker']) {
    const result = passing(2, {
      execution: runtimeMode === 'direct' ? 'main-thread' : 'worker',
      backend: 'WebGPU (WebGPU0), CPU',
      backends: 'WebGPU (WebGPU0),CPU',
    });
    const failures = validateRun({ featureCase: 'native', runtimeMode, memoryMode: 'wasm32', result });
    assert.match(failures[0], /unexpected backend label/);
    assert.match(failures[1], /unexpected backend metadata/);
  }
});

test('the buffer limit cases require the overridden limit to reach the core', () => {
  assert.deepEqual(run('max-buffer-4g', passing(2, { limits: [4294967296] })), []);
  assert.deepEqual(run('max-buffer-4g-minus-4', passing(2)), []);
  assert.match(run('max-buffer-4g', passing(2))[0], /did not report maxBufferSize 4294967296/);
  assert.match(run('max-buffer-4g', { ...passing(2), limits: [] })[0], /did not report maxBufferSize 4294967296/);
  assert.match(run('max-buffer-4g', { ...passing(2, { limits: [4294967296] }), backend: 'WASM (Prototype bridge)' })[0], /unexpected backend label/);
});

test('the cases pin what each one overrides', () => {
  assert.deepEqual(CASES['no-subgroup-id'], { hideSubgroupId: true, maxBufferSize: null });
  assert.deepEqual(CASES['auto-fa-fallback'], { hideSubgroupId: true, maxBufferSize: null, checkAutoFaFallback: true });
  assert.deepEqual(CASES.native, { hideSubgroupId: false, maxBufferSize: null });
  assert.deepEqual(CASES['max-buffer-4g'], { hideSubgroupId: false, maxBufferSize: 4294967296 });
  assert.deepEqual(CASES['max-buffer-4g-minus-4'], { hideSubgroupId: false, maxBufferSize: 4294967292 });
  assert.equal(parseArgs(['--case', 'max-buffer-4g']).case, 'max-buffer-4g');
  assert.equal(parseArgs(['--case', 'auto-fa-fallback']).case, 'auto-fa-fallback');
  assert.throws(() => parseArgs(['--case', 'unknown']));
});

test('the probe overrides the adapter limit only for the core, counts storage buffers and intercepts FA logs', () => {
  const probe = renderProbe(CASES['max-buffer-4g']);
  assert.match(probe, /if \(adapter && 4294967296\) \{/);
  assert.match(probe, /if \(name === 'maxBufferSize'\) return 4294967296;/);
  assert.match(probe, /maxBufferSize: this\.__realMaxBufferSize/);
  assert.match(probe, /buffer: Boolean\(descriptor\.usage & 128\)/);
  assert.equal(FLASH_ATTN_ENABLED_LOG, 'resolve_fused_ops: Flash Attention enabled');
  assert.ok(probe.includes(JSON.stringify(AUTO_FA_RECREATE_LOG)));
  assert.ok(probe.includes(JSON.stringify(FLASH_ATTN_ENABLED_LOG)));
  assert.match(probe, /for \(const method of \['log', 'info', 'warn', 'error'\]\)/);
  assert.match(probe, /return original\.apply\(this, args\);/);
  assert.match(renderProbe(CASES.native), /if \(adapter && null\) \{/);
  assert.match(renderProbe(CASES['no-subgroup-id']), /if \(true\) \{/);
  const harness = renderHarness('worker', 'wasm32', CASES['auto-fa-fallback']);
  assert.match(harness, /flashAttention: 0/);
  assert.match(harness, /flashAttention: -1/);
  assert.match(harness, /logLevel: 2/);
  assert.match(harness, /stateSaveBytes/);
  assert.match(harness, /stateLoadBytes/);
});

const counted = (featureCase, storage, runtimeMode = 'worker') => ({
  featureCase, runtimeMode, memoryMode: 'wasm32', result: { buffers: { total: storage + 20, storage } },
});

test('a 2^32 limit may not create more storage buffers than the 2^32 - 4 limit', () => {
  assert.deepEqual(validateBufferCounts([counted('max-buffer-4g', 12), counted('max-buffer-4g-minus-4', 12)]), []);
  assert.deepEqual(validateBufferCounts([counted('max-buffer-4g', 20), counted('max-buffer-4g-minus-4', 12)]), []);
  assert.deepEqual(validateBufferCounts([counted('max-buffer-4g', 12)]), []);
  assert.match(validateBufferCounts([counted('max-buffer-4g', 321), counted('max-buffer-4g-minus-4', 12)])[0],
    /max-buffer-4g worker: 321 storage buffers against 12/);
  assert.deepEqual(validateBufferCounts([
    counted('max-buffer-4g', 12, 'direct'), counted('max-buffer-4g-minus-4', 12, 'direct'),
    counted('max-buffer-4g', 321, 'worker'), counted('max-buffer-4g-minus-4', 12, 'worker'),
  ]).length, 1);
});
