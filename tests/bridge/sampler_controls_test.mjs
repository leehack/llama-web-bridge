import assert from 'node:assert/strict';
import { test } from 'node:test';

import { createDirectBridge, createWorkerBridge } from './bridge_operation_queue_fixtures.mjs';

const SET_CONTROLS = 'llamadart_webgpu_set_next_sampler_controls';
const ADD_BIAS = 'llamadart_webgpu_add_next_logit_bias';
const BEGIN = 'llamadart_webgpu_begin_generation_bytes';
const CAPS = { mirostat: true, dry: true, logitBias: true };
const OPTIONS = {
  mirostat: 2,
  mirostatTau: 6,
  mirostatEta: 0.2,
  dryMultiplier: 0.8,
  dryBase: 2,
  dryAllowedLength: 3,
  dryPenaltyLastN: 12,
  drySequenceBreakers: ['🎉', ':', ':'],
  logitBias: { 4: 15, 7: -Infinity },
};

function setup(worker, capabilities, hasSetter, hasBias) {
  const { bridge, core } = createDirectBridge({ hello: ['a'] });
  const calls = [];
  const ccall = core.ccall.bind(core);
  core._llamadart_webgpu_completion_capabilities_json = () => 0;
  if (hasSetter) core[`_${SET_CONTROLS}`] = () => {};
  if (hasBias) core[`_${ADD_BIAS}`] = () => {};
  core.ccall = (name, returnType, argTypes, args, options) => {
    if (name === 'llamadart_webgpu_completion_capabilities_json') {
      return JSON.stringify(capabilities);
    }
    if (name === SET_CONTROLS || name === ADD_BIAS) {
      calls.push([name, args]);
      return;
    }
    if (name === BEGIN) calls.push([name]);
    return ccall(name, returnType, argTypes, args, options);
  };
  return {
    bridge: worker ? createWorkerBridge({
      _callWorker: async (method, args) => bridge._runtime[method](...structuredClone(args)),
    }) : bridge,
    calls,
  };
}

for (const worker of [false, true]) {
  const mode = worker ? 'worker' : 'direct';
  test(`${mode} sends sampler controls only for opt-in requests`, async () => {
    const { bridge, calls } = setup(worker, CAPS, true, true);
    const capabilities = await bridge.getCompletionCapabilities();
    for (const flag of Object.keys(CAPS)) assert.equal(capabilities[flag], true);
    assert.equal(await bridge.createCompletion('hello', OPTIONS), 'a');
    assert.equal(await bridge.createCompletion('hello', {
      mirostat: 0, mirostatTau: 5, mirostatEta: 0.1, dryMultiplier: 0, logitBias: {},
    }), 'a');
    assert.deepEqual(calls, [
      [SET_CONTROLS, [2, 6, 0.2, 0.8, 2, 3, 12, '["🎉",":"]']],
      [ADD_BIAS, [4, 15]],
      [ADD_BIAS, [7, -Infinity]],
      [BEGIN],
      [BEGIN],
    ]);
  });

  test(`${mode} needs both a literal capability and its core export`, async () => {
    for (const [capabilities, setter, bias] of [[{}, true, true], [CAPS, false, false]]) {
      const { bridge, calls } = setup(worker, capabilities, setter, bias);
      for (const [option, value] of Object.entries({
        mirostat: 1, dryMultiplier: 0.8, logitBias: { 4: 1 },
      })) {
        await assert.rejects(bridge.createCompletion('hello', { [option]: value }),
          new RegExp(`does not support CompletionOptions\\.${option}`));
      }
      assert.deepEqual(calls, []);
    }
  });
}

test('sampler constraints reject before dispatch', async () => {
  const bridge = createWorkerBridge({
    _callWorker: async (method) => assert.fail(`unexpected worker call ${method}`),
  });
  for (const [options, error] of [
    [{ mirostat: 3 }, /mirostat/],
    [{ mirostat: 1, mirostatEta: 1e-100 }, /mirostatEta/],
    [{ mirostat: 1, temp: 0 }, /mirostat.*temp/],
    [{ mirostatTau: 7 }, /mirostatTau/],
    [{ mirostat: 2, typicalP: 0.9 }, /mirostat.*typicalP/],
    [{ dryMultiplier: 1e-100 }, /dryMultiplier/],
    [{ dryMultiplier: 1, dryBase: 101 }, /dryBase/],
    [{ dryMultiplier: 1, dryAllowedLength: 4, dryPenaltyLastN: 4 }, /dryAllowedLength/],
    [{ dryMultiplier: 1, drySequenceBreakers: ['\0'] }, /drySequenceBreakers/],
    [{ dryMultiplier: 1, drySequenceBreakers: ['\ud800'] }, /drySequenceBreakers/],
    [{ logitBias: { '-1': 1 } }, /logitBias/],
    [{ logitBias: { 1: Infinity } }, /logitBias/],
    [{ logitBias: { 1: -Infinity }, grammar: 'root ::= "x"' }, /logitBias.*grammar/],
    [{ logitBias: { 1: -Infinity }, dynatempRange: 0.1 }, /dynatempRange/],
  ]) {
    await assert.rejects(bridge.createCompletion('hello', options), error);
  }
});
