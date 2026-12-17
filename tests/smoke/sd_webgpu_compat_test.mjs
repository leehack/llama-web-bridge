import assert from 'node:assert/strict';
import { test } from 'node:test';

import { CASES, parseArgs, renderHarness, renderProbe, validateRun } from '../../scripts/smoke/sd_webgpu_compat.mjs';

const passing = (subgroup, overrides = {}) => ({
  ok: true,
  adapterSubgroups: true,
  nativeSubgroupId: true,
  deviceErrors: [],
  shaders: { total: 31, subgroup },
  limits: [4294967292, 4294967296],
  ...overrides,
});
const run = (caseName, result, psnr = 50) => validateRun({ caseName, result, psnr, minPsnr: 40 });

test('the native case needs subgroup shaders only where the browser has subgroup_id', () => {
  assert.deepEqual(run('native', passing(5)), []);
  assert.deepEqual(run('native', passing(0, { nativeSubgroupId: false })), []);
  assert.deepEqual(run('native', passing(0, { adapterSubgroups: false })), []);
  assert.match(run('native', passing(0))[0], /no subgroup shaders/);
  assert.match(run('native', passing(3, { nativeSubgroupId: false }))[0], /3 shaders use subgroups without subgroup_id/);
});

test('the 4 GiB case runs on the GPU without subgroup shaders', () => {
  assert.deepEqual(run('max-buffer-4g-no-subgroup-id', passing(0)), []);
  assert.match(run('max-buffer-4g-no-subgroup-id', passing(2))[0], /2 shaders use subgroups/);
  assert.match(run('max-buffer-4g-no-subgroup-id', passing(0, { limits: [4294967292] }))[0], /did not report maxBufferSize 4294967296/);
});

test('a CPU fallback, device errors and a low PSNR fail', () => {
  assert.match(run('native', passing(0, { shaders: { total: 2, subgroup: 0 } }))[0], /ran on the CPU backend/);
  assert.match(run('native', passing(5, { deviceErrors: ['bad shader'] }))[0], /device errors: bad shader/);
  assert.match(run('native', passing(5), 25.84)[0], /PSNR 25\.84 dB < 40 dB/);
  assert.match(run('native', { ok: false, error: 'boom', deviceErrors: [] })[0], /harness failed: boom/);
});

test('the probe overrides the adapter limit only for the core and hides subgroup_id on request', () => {
  const probe = renderProbe({ maxBufferSize: 4294967296, hideSubgroupId: true });
  assert.match(probe, /if \(true\) \{/);
  assert.match(probe, /if \(name === 'maxBufferSize'\) return 4294967296;/);
  assert.match(probe, /maxBufferSize: this\.__realMaxBufferSize/);
  assert.match(renderProbe({ maxBufferSize: null, hideSubgroupId: false }), /if \(false\) \{/);
  assert.match(renderHarness(), /import '\/sd-compat-probe\.js';/);
});

test('the reference image is required', () => {
  assert.throws(() => parseArgs([]), /--sdxs-reference/);
  assert.equal(parseArgs(['--sdxs-reference', 'x.ppm', '--case', 'native']).case, 'native');
});

test('the cases pin what each one overrides', () => {
  assert.deepEqual(CASES.native, { maxBufferSize: null, hideSubgroupId: false });
  assert.deepEqual(CASES['max-buffer-4g-no-subgroup-id'], { maxBufferSize: 4294967296, hideSubgroupId: true });
});
