import assert from 'node:assert/strict';
import { test } from 'node:test';

import { SUBGROUP_WGSL, validateRun } from '../../scripts/smoke/subgroup_id.mjs';

const passing = (subgroup) => ({
  ok: true,
  adapterSubgroups: true,
  nativeSubgroupId: true,
  deviceErrors: [],
  shaders: { total: 4, subgroup },
  outputs: ['Paris', 'Paris'],
  coreVariant: 'wasm32',
  backend: 'WebGPU (Prototype bridge)',
  execution: 'worker',
  workerFallbackReason: null,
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
