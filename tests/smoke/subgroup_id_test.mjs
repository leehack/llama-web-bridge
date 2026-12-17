import assert from 'node:assert/strict';
import { test } from 'node:test';

import { CASES, SUBGROUP_WGSL, parseArgs, renderProbe, validateBufferCounts, validateRun } from '../../scripts/smoke/subgroup_id.mjs';

const passing = (subgroup, overrides = {}) => ({
  ok: true,
  adapterSubgroups: true,
  nativeSubgroupId: true,
  deviceErrors: [],
  shaders: { total: 4, subgroup },
  buffers: { total: 40, storage: 12 },
  limits: [4294967292],
  outputs: ['Paris', 'Paris'],
  coreVariant: 'wasm32',
  backend: 'WebGPU (Prototype bridge)',
  execution: 'worker',
  workerFallbackReason: null,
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
  assert.deepEqual(run('no-subgroup-id', passing(0)), []);
  assert.deepEqual(run('native', passing(2)), []);
  assert.deepEqual(run('native', { ...passing(0), nativeSubgroupId: false }), []);
  assert.match(run('no-subgroup-id', passing(2))[0], /2 shaders use subgroups/);
  assert.match(run('native', passing(0))[0], /no subgroup shaders/);
});

test('device errors, a CPU fallback and a missing adapter feature fail', () => {
  assert.match(run('native', { ...passing(1), deviceErrors: ['bad shader'] })[0], /device errors/);
  assert.match(run('native', { ...passing(1), backend: 'WASM (Prototype bridge)' })[0], /GPU is not active/);
  assert.match(run('native', { ...passing(1), adapterSubgroups: false })[0], /lacks the subgroups feature/);
});

test('the buffer limit cases require the overridden limit to reach the core', () => {
  assert.deepEqual(run('max-buffer-4g', passing(2, { limits: [4294967296] })), []);
  assert.deepEqual(run('max-buffer-4g-minus-4', passing(2)), []);
  assert.match(run('max-buffer-4g', passing(2))[0], /did not report maxBufferSize 4294967296/);
  assert.match(run('max-buffer-4g', { ...passing(2), limits: [] })[0], /did not report maxBufferSize 4294967296/);
  assert.match(run('max-buffer-4g', { ...passing(2, { limits: [4294967296] }), backend: 'WASM (Prototype bridge)' })[0], /GPU is not active/);
});

test('the cases pin what each one overrides', () => {
  assert.deepEqual(CASES['no-subgroup-id'], { hideSubgroupId: true, maxBufferSize: null });
  assert.deepEqual(CASES.native, { hideSubgroupId: false, maxBufferSize: null });
  assert.deepEqual(CASES['max-buffer-4g'], { hideSubgroupId: false, maxBufferSize: 4294967296 });
  assert.deepEqual(CASES['max-buffer-4g-minus-4'], { hideSubgroupId: false, maxBufferSize: 4294967292 });
  assert.equal(parseArgs(['--case', 'max-buffer-4g']).case, 'max-buffer-4g');
  assert.throws(() => parseArgs(['--case', 'unknown']));
});

test('the probe overrides the adapter limit only for the core and counts storage buffers', () => {
  const probe = renderProbe(CASES['max-buffer-4g']);
  assert.match(probe, /if \(adapter && 4294967296\) \{/);
  assert.match(probe, /if \(name === 'maxBufferSize'\) return 4294967296;/);
  assert.match(probe, /maxBufferSize: this\.__realMaxBufferSize/);
  assert.match(probe, /buffer: Boolean\(descriptor\.usage & 128\)/);
  assert.match(renderProbe(CASES.native), /if \(adapter && null\) \{/);
  assert.match(renderProbe(CASES['no-subgroup-id']), /if \(true\) \{/);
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
