import assert from 'node:assert/strict';
import { test } from 'node:test';

import { createDirectBridge, createWorkerBridge } from './bridge_operation_queue_fixtures.mjs';

const SET_IGNORE_EOS = 'llamadart_webgpu_set_next_ignore_eos';
const BEGIN = 'llamadart_webgpu_begin_generation_bytes';
const OPT_IN = { ignoreEos: true };
const UNSUPPORTED = /does not support CompletionOptions\.ignoreEos/;

function setup(worker, capability, hasExport) {
  const { bridge, core } = createDirectBridge({ hello: ['a'] });
  const calls = [];
  const ccall = core.ccall.bind(core);
  core._llamadart_webgpu_completion_capabilities_json = () => 0;
  if (hasExport) core[`_${SET_IGNORE_EOS}`] = () => {};
  core.ccall = (name, returnType, argTypes, args, options) => {
    if (name === 'llamadart_webgpu_completion_capabilities_json') {
      return JSON.stringify({ ignoreEos: capability });
    }
    if (name === SET_IGNORE_EOS) {
      calls.push(name);
      assert.deepEqual(args, []);
      return;
    }
    if (name === BEGIN) calls.push(name);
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
  test(`${mode} completion opts in before begin, per request`, async () => {
    const { bridge, calls } = setup(worker, true, true);
    assert.equal((await bridge.getCompletionCapabilities()).ignoreEos, true);
    assert.equal(await bridge.createCompletion('hello', { ...OPT_IN, grammar: '' }), 'a');
    assert.equal(await bridge.createCompletion('hello'), 'a');
    assert.equal(await bridge.createCompletion('hello', { ignoreEos: false }), 'a');
    assert.equal(await bridge.createCompletion('hello', { ignoreEos: null }), 'a');
    assert.deepEqual(calls, [SET_IGNORE_EOS, BEGIN, BEGIN, BEGIN, BEGIN]);
  });

  test(`${mode} completion checks both the literal capability and the export`, async () => {
    for (const [capability, hasExport] of [
      [undefined, false], [undefined, true], [false, true], ['true', true], [true, false],
    ]) {
      const { bridge, calls } = setup(worker, capability, hasExport);
      assert.equal((await bridge.getCompletionCapabilities()).ignoreEos, false);
      await assert.rejects(bridge.createCompletion('hello', OPT_IN), UNSUPPORTED);
      assert.deepEqual(calls, []);
      assert.equal(await bridge.createCompletion('hello'), 'a');
      assert.deepEqual(calls, [BEGIN]);
    }
  });
}

test('invalid ignoreEos options reject before dispatching to a worker', async () => {
  const bridge = createWorkerBridge({
    _callWorker: async (method) => assert.fail(`unexpected worker call ${method}`),
  });
  for (const ignoreEos of [1, 'true', {}, []]) {
    await assert.rejects(bridge.createCompletion('hello', { ignoreEos }), TypeError);
  }
  await assert.rejects(
    bridge.createCompletion('hello', { ...OPT_IN, grammar: 'root ::= "yes"' }),
    /ignoreEos cannot be combined with a nonempty grammar/,
  );
});

test('an older worker wrapper cannot silently ignore the option', async () => {
  const calls = [];
  const bridge = createWorkerBridge({
    _callWorker: async (method) => {
      calls.push(method);
      return {};
    },
  });
  await assert.rejects(bridge.createCompletion('hello', OPT_IN), UNSUPPORTED);
  assert.deepEqual(calls, ['getCompletionCapabilities']);
});
