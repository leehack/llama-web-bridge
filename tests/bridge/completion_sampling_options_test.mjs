import assert from 'node:assert/strict';

import {
  NO_COMPLETION_CAPABILITIES,
  SPECULATIVE_DECODING_STRATEGIES,
  completionCapabilitiesFrom,
} from '../../js/src/internal/completion_options.ts';
import { LlamaWebGpuBridge } from '../../js/src/llama_webgpu_bridge.js';
import { createDirectBridge, createWorkerBridge } from './bridge_operation_queue_fixtures.mjs';
import { readNativeCoreSource } from './native_core_source.mjs';

const coreSource = readNativeCoreSource();
const NO_SPECULATIVE = NO_COMPLETION_CAPABILITIES.speculativeDecoding;
const OLD_SAMPLING_SHAPE = {
  typicalP: false, topNSigma: false, xtc: false, dynatemp: false,
  mirostat: false, dry: false, logitBias: false, topLogprobs: false,
};
const CONTROL_CAPS = { mirostat: true, dry: true, logitBias: true };
const SUPPORTED = {
  ...OLD_SAMPLING_SHAPE,
  presencePenalty: true,
  ignoreEos: true,
  minP: true,
  thinkingBudget: true,
  thinkingBudgetPauseGrammar: true,
  thinkingBudgetMultiEnd: true,
  penaltyPromptTokens: true,
  penaltyPromptTokensWithGrammar: true,
  lazyGrammar: true,
  speculativeDecoding: NO_SPECULATIVE,
  diffusionModel: null,
};
const NONE = {
  ...OLD_SAMPLING_SHAPE,
  presencePenalty: false,
  ignoreEos: false,
  minP: false,
  thinkingBudget: false,
  thinkingBudgetPauseGrammar: false,
  thinkingBudgetMultiEnd: false,
  penaltyPromptTokens: false,
  penaltyPromptTokensWithGrammar: false,
  lazyGrammar: false,
  speculativeDecoding: NO_SPECULATIVE,
  diffusionModel: null,
};
const SHAPE = {
  typicalP: 0.8, topNSigma: 1.5, xtcProbability: 0.5, xtcThreshold: 0.15,
  dynatempRange: 0.2, dynatempExponent: 2,
};
const SHAPE_CAPS = { typicalP: true, topNSigma: true, xtc: true, dynatemp: true };
const SHAPE_SETTER = 'llamadart_webgpu_set_next_sampling_shape';
const BUDGET = { maxTokens: 8, startTag: '<think>', endTag: '</think>' };
const BUDGET_PARAMETERS = [
  'thinking_budget_tokens',
  'thinking_start_tag',
  'thinking_end_tag',
  'thinking_forced_message',
];
const SAMPLING_PARAMETERS = ['min_p', 'presence_penalty', ...BUDGET_PARAMETERS, 'prompt_penalty_mode'];

function functionBody(signature) {
  const start = coreSource.indexOf(signature);
  assert.ok(start >= 0, `${signature} not found in the native core`);
  return coreSource.slice(start, coreSource.indexOf('\n}\n', start));
}

function nativeParameterNames(name) {
  const match = coreSource.match(
    new RegExp(`EMSCRIPTEN_KEEPALIVE\\s+int32_t\\s+${name}\\(([^)]*)\\)`),
  );
  assert.ok(match, `${name} is not exported`);
  return match[1].split(',').map((parameter) => parameter.trim().match(/(\w+)$/)[1]);
}

// The capability string the core returns with no MTP head and no draft
// model: its fixed flags from the C++ literal, and each strategy flag false
// unless the C++ table sets it to the literal true.
function coreCapabilityJson() {
  const body = functionBody('llamadart_webgpu_completion_capabilities_json()');
  const literal = body.match(
    /"\{\\"presencePenalty\\":true,\\"minP\\":true,\\"thinkingBudget\\":true,"\s*"\\"thinkingBudgetPauseGrammar\\":true,\\"thinkingBudgetMultiEnd\\":true,"\s*"\\"penaltyPromptTokens\\":true,\\"penaltyPromptTokensWithGrammar\\":true,\\"lazyGrammar\\":true,"/,
  );
  assert.ok(literal, 'the capability export must start with its fixed flags');
  const strategies = [...body.matchAll(/\{"([a-z0-9-]+)",\s*([^}]*)\}/g)];
  assert.deepEqual(strategies.map(([, name]) => name), SPECULATIVE_DECODING_STRATEGIES);
  return JSON.stringify({
    presencePenalty: true,
    ...Object.fromEntries(Object.keys({ ...SHAPE_CAPS, ...CONTROL_CAPS }).map((name) =>
      [name, body.includes(String.raw`\"${name}\":true`)])),
    ignoreEos: body.includes(String.raw`\"ignoreEos\":true`),
    topLogprobs: body.includes(String.raw`\"topLogprobs\":true`),
    minP: true,
    thinkingBudget: true,
    thinkingBudgetPauseGrammar: true,
    thinkingBudgetMultiEnd: true,
    penaltyPromptTokens: true,
    penaltyPromptTokensWithGrammar: true,
    lazyGrammar: true,
    speculativeDecoding: Object.fromEntries(
      strategies.map(([, name, flag]) => [name, flag.trim() === 'true']),
    ),
  });
}

// A direct bridge whose stub core records begin_generation_bytes' arguments and,
// when capabilityJson is given, exports the completion capability probe.
function directBridge(capabilityJson) {
  const { bridge, core } = createDirectBridge({ hello: ['a'] });
  const begins = [];
  const ccall = core.ccall.bind(core);
  core.ccall = (name, returnType, argTypes, args) => {
    if (name === 'llamadart_webgpu_begin_generation_bytes') {
      begins.push({ argTypes, args });
    }
    if (name === 'llamadart_webgpu_completion_capabilities_json') {
      return capabilityJson;
    }
    if (name === SHAPE_SETTER) return undefined;
    return ccall(name, returnType, argTypes, args);
  };
  if (capabilityJson !== undefined) {
    core._llamadart_webgpu_completion_capabilities_json = () => 0;
  }
  return { bridge, core, begins };
}

const INVALID = [
  [{ typicalP: 0 }, /CompletionOptions\.typicalP/],
  [{ typicalP: 1e-80 }, /CompletionOptions\.typicalP/],
  [{ topNSigma: 0 }, /CompletionOptions\.topNSigma/],
  [{ topNSigma: Infinity }, /CompletionOptions\.topNSigma/],
  [{ xtcProbability: 1e-80 }, /CompletionOptions\.xtcProbability/],
  [{ xtcThreshold: 0.6, xtcProbability: 1 }, /CompletionOptions\.xtcThreshold/],
  [{ xtcThreshold: 0.2 }, /CompletionOptions\.xtcThreshold/],
  [{ dynatempExponent: 0, dynatempRange: 0.2 }, /CompletionOptions\.dynatempExponent/],
  [{ dynatempExponent: 2 }, /CompletionOptions\.dynatempExponent/],
  [{ temp: 0.2, dynatempRange: 0.2 }, /dynatempRange/],
  [{ minP: -0.01 }, /CompletionOptions\.minP must be a finite number from 0 to 1; got -0\.01/],
  [{ minP: 1.01 }, /CompletionOptions\.minP/],
  [{ minP: Number.NaN }, /CompletionOptions\.minP/],
  [{ minP: Number.POSITIVE_INFINITY }, /CompletionOptions\.minP/],
  [{ minP: '0.1' }, /CompletionOptions\.minP/],
  [{ presencePenalty: Number.NaN }, /CompletionOptions\.presencePenalty must be a finite number; got NaN/],
  [{ presencePenalty: Number.NEGATIVE_INFINITY }, /CompletionOptions\.presencePenalty/],
  [{ presencePenalty: '1' }, /CompletionOptions\.presencePenalty/],
  [{ presencePenalty: 1e39 }, /CompletionOptions\.presencePenalty must be a finite number; got 1e\+39/],
  [{ thinkingBudget: { ...BUDGET, maxTokens: -1 } }, /thinkingBudget\.maxTokens must be an integer from 0 to 2147483647; got -1/],
  [{ thinkingBudget: { ...BUDGET, maxTokens: 1.5 } }, /thinkingBudget\.maxTokens/],
  [{ thinkingBudget: { ...BUDGET, maxTokens: 2147483648 } }, /thinkingBudget\.maxTokens/],
  [{ thinkingBudget: { ...BUDGET, maxTokens: '8' } }, /thinkingBudget\.maxTokens/],
  [{ thinkingBudget: { ...BUDGET, maxTokens: undefined } }, /thinkingBudget\.maxTokens/],
];

const INVALID_TYPES = [
  [{ thinkingBudget: 8 }, /CompletionOptions\.thinkingBudget must be an object/],
  [{ thinkingBudget: { ...BUDGET, startTag: '' } }, /thinkingBudget\.startTag must be a non-empty string/],
  [{ thinkingBudget: { ...BUDGET, startTag: ' \n' } }, /thinkingBudget\.startTag/],
  [{ thinkingBudget: { maxTokens: 1, startTag: '<think>' } }, /thinkingBudget\.endTag must be a non-empty string/],
  [{ thinkingBudget: { ...BUDGET, forcedMessage: 3 } }, /thinkingBudget\.forcedMessage must be a string/],
  [{ penaltyPromptTokens: 'false' }, /CompletionOptions\.penaltyPromptTokens must be a boolean; got false\./],
  [{ penaltyPromptTokens: 0 }, /CompletionOptions\.penaltyPromptTokens must be a boolean; got 0\./],
];

const MEDIA_BUDGET = {
  thinkingBudget: BUDGET,
  parts: [{ type: 'image', bytes: new Uint8Array([1]) }],
};

const CASES = [
  ['advanced sampling is configured immediately before begin and omitted on the next call', async () => {
    const { bridge, core } = directBridge(JSON.stringify(SHAPE_CAPS));
    core[`_${SHAPE_SETTER}`] = () => {};
    const ccall = core.ccall.bind(core);
    const calls = [];
    core.ccall = (name, returnType, argTypes, args) => {
      if (name === SHAPE_SETTER || name === 'llamadart_webgpu_begin_generation_bytes') {
        calls.push({ name, args });
      }
      return ccall(name, returnType, argTypes, args);
    };

    assert.equal(await bridge.createCompletion('hello', SHAPE), 'a');
    assert.equal(await bridge.createCompletion('hello'), 'a');
    assert.deepEqual(calls.map(({ name }) => name), [
      SHAPE_SETTER, 'llamadart_webgpu_begin_generation_bytes', 'llamadart_webgpu_begin_generation_bytes',
    ]);
    assert.deepEqual(calls[0].args, Object.values(SHAPE));
  }],

  ['a stale core cannot silently ignore the new sampling controls', async () => {
    for (const caps of [{}, SHAPE_CAPS]) {
      const { bridge, begins } = directBridge(JSON.stringify(caps));
      for (const name of ['typicalP', 'topNSigma', 'xtcProbability', 'dynatempRange']) {
        await assert.rejects(bridge.createCompletion('hello', { [name]: SHAPE[name] }), new RegExp(name));
      }
      assert.deepEqual(begins, []);
      assert.equal(await bridge.createCompletion('hello', {
        typicalP: 1, topNSigma: -1, xtcProbability: 0, xtcThreshold: 0.1,
        dynatempRange: 0, dynatempExponent: 1,
      }), 'a');
    }
  }],

  ['advanced sampling probes the worker before forwarding its options', async () => {
    const calls = [];
    let capabilities = {};
    const bridge = createWorkerBridge({
      _callWorker: async (method, args) => {
        calls.push([method, structuredClone(args)]);
        return method === 'getCompletionCapabilities' ? capabilities : 'x';
      },
    });
    await assert.rejects(bridge.createCompletion('hello', SHAPE), /CompletionOptions\.typicalP/);
    assert.deepEqual(calls, [['getCompletionCapabilities', []]]);
    calls.length = 0;
    capabilities = SHAPE_CAPS;
    assert.equal(await bridge.createCompletion('hello', SHAPE), 'x');
    assert.deepEqual(calls, [['getCompletionCapabilities', []], ['createCompletion', ['hello', SHAPE]]]);
  }],

  ['dynamic temperature rejects grammar, reasoning budget, and ignoreEos masks', async () => {
    const { bridge, core } = directBridge(JSON.stringify(SHAPE_CAPS));
    core[`_${SHAPE_SETTER}`] = () => {};
    for (const masking of [{ grammar: 'root ::= "a"' }, { thinkingBudget: BUDGET }, { ignoreEos: true }]) {
      await assert.rejects(bridge.createCompletion('hello', { dynatempRange: 0.2, ...masking }), /dynatempRange/);
    }
    assert.deepEqual(core.trace, []);
  }],

  ['begin_generation receives the sampling options after the existing arguments', async () => {
    const { bridge, begins } = directBridge(coreCapabilityJson());
    assert.equal(
      await bridge.createCompletion('hello', {
        minP: 0.05,
        presencePenalty: -1.5,
        seed: 3,
        thinkingBudget: { ...BUDGET, forcedMessage: 'Done.' },
      }),
      'a',
    );

    const names = nativeParameterNames('llamadart_webgpu_begin_generation_bytes');
    assert.deepEqual(names.slice(-SAMPLING_PARAMETERS.length), SAMPLING_PARAMETERS);
    const [{ argTypes, args }] = begins;
    assert.equal(argTypes.length, names.length);
    assert.equal(args.length, names.length);
    const arg = (name) => args[names.indexOf(name)];
    const type = (name) => argTypes[names.indexOf(name)];
    assert.equal(arg('min_p'), 0.05);
    assert.equal(arg('presence_penalty'), -1.5);
    assert.equal(arg('seed'), 3);
    assert.deepEqual([type('prompt'), type('prompt_length')], ['array', 'number']);
    assert.deepEqual([...arg('prompt')], [...new TextEncoder().encode('hello')]);
    assert.equal(arg('prompt_length'), 5);
    assert.deepEqual(BUDGET_PARAMETERS.map(arg), [8, '<think>', '</think>', 'Done.']);
    assert.equal(arg('prompt_penalty_mode'), 0);
    assert.deepEqual(
      SAMPLING_PARAMETERS.map(type),
      ['number', 'number', 'number', 'string', 'string', 'string', 'number'],
    );
  }],

  ['omitted, null and zero options pass defaults and need no capability', async () => {
    const { bridge, begins } = directBridge(undefined);
    await bridge.createCompletion('hello');
    await bridge.createCompletion('hello', { minP: null, presencePenalty: null, thinkingBudget: null });
    await bridge.createCompletion('hello', { minP: 0, presencePenalty: 0 });
    await bridge.createCompletion('hello', { penaltyPromptTokens: null });
    const disabled = [0, 0, 0, null, null, null, 0];
    assert.deepEqual(begins.map(({ args }) => args.slice(-7)), [disabled, disabled, disabled, disabled]);
  }],

  ['the range ends are accepted and forcedMessage defaults to empty', async () => {
    const { bridge, begins } = directBridge(JSON.stringify(SUPPORTED));
    await bridge.createCompletion('hello', { minP: 1, presencePenalty: 1e6, thinkingBudget: { ...BUDGET, maxTokens: 0 } });
    await bridge.createCompletion('hello', { thinkingBudget: { ...BUDGET, maxTokens: 2147483647 } });
    assert.deepEqual(begins[0].args.slice(-7), [1, 1e6, 0, '<think>', '</think>', '', 0]);
    assert.equal(begins[1].args.at(-5), 2147483647);
  }],

  ['an invalid value rejects before the direct runtime touches the core', async () => {
    const { bridge, core, begins } = directBridge(JSON.stringify(SUPPORTED));
    for (const [options, message] of INVALID) {
      await assert.rejects(bridge.createCompletion('hello', options), (error) => {
        assert.equal(error.name, 'RangeError');
        assert.match(error.message, message);
        return true;
      });
    }
    for (const [options, message] of INVALID_TYPES) {
      await assert.rejects(bridge.createCompletion('hello', options), (error) => {
        assert.equal(error.name, 'TypeError');
        assert.match(error.message, message);
        return true;
      });
    }
    await assert.rejects(
      bridge.createCompletion('hello', MEDIA_BUDGET),
      /CompletionOptions\.thinkingBudget supports text-only prompts/,
    );
    assert.deepEqual(begins, []);
    assert.deepEqual(core.trace, []);
    assert.equal(await bridge.createCompletion('hello'), 'a', 'the bridge stays usable');
  }],

  ['an invalid value rejects before a worker request', async () => {
    const calls = [];
    const bridge = createWorkerBridge({
      _callWorker: async (method) => {
        calls.push(method);
        return 'x';
      },
    });
    for (const [options] of INVALID) {
      await assert.rejects(bridge.createCompletion('hello', options), RangeError);
    }
    for (const [options] of INVALID_TYPES) {
      await assert.rejects(bridge.createCompletion('hello', options), TypeError);
    }
    // A worker media failure would otherwise move the bridge to the main thread.
    await assert.rejects(bridge.createCompletion('hello', MEDIA_BUDGET), /text-only prompts/);
    assert.deepEqual(calls, []);
  }],

  ['a worker completion forwards the options', async () => {
    let sent = null;
    const bridge = createWorkerBridge({
      _callWorker: async (method, args) => {
        assert.equal(method, 'createCompletion');
        sent = args[1];
        return 'x';
      },
    });
    await bridge.createCompletion('hello', { minP: 0.1, presencePenalty: 0.5, thinkingBudget: BUDGET });
    assert.equal(structuredClone(sent).minP, 0.1);
    assert.equal(structuredClone(sent).presencePenalty, 0.5);
    assert.deepEqual(structuredClone(sent).thinkingBudget, BUDGET);
  }],

  ['thinkingBudget.pauseGrammar false is sent to the core after the grammar and before begin', async () => {
    const pauseBudget = (pauseGrammar) => ({ ...BUDGET, pauseGrammar });
    const grammar = 'root ::= think-body "</think>" "ok"\nthink-body ::= [^<]*\ncall ::= "ok"';
    const caps = '{"thinkingBudget":true,"thinkingBudgetPauseGrammar":true,"lazyGrammar":true}';
    const trace = (capabilityJson) => {
      const { bridge, core } = directBridge(capabilityJson);
      const calls = [];
      const ccall = core.ccall.bind(core);
      core.ccall = (name, returnType, argTypes, args) => {
        if (name === 'llamadart_webgpu_set_next_grammar') {
          calls.push([name, args]);
          return 0;
        }
        if (name === 'llamadart_webgpu_set_next_grammar_reasoning_pause') {
          calls.push([name, args]);
          return undefined;
        }
        if (name === 'llamadart_webgpu_begin_generation_bytes') {
          calls.push([name]);
        }
        return ccall(name, returnType, argTypes, args);
      };
      return { bridge, calls };
    };
    {
      const { bridge, calls } = trace(caps);
      await bridge.createCompletion('hello', { grammar, grammarRoot: 'call', thinkingBudget: pauseBudget(false) });
      assert.deepEqual(calls, [
        ['llamadart_webgpu_set_next_grammar', ['call', 0]],
        ['llamadart_webgpu_set_next_grammar_reasoning_pause', [0]],
        ['llamadart_webgpu_begin_generation_bytes'],
      ]);
    }
    for (const pauseGrammar of [undefined, null, true]) {
      const { bridge, calls } = trace(caps);
      await bridge.createCompletion('hello', { grammar, thinkingBudget: pauseBudget(pauseGrammar) });
      assert.deepEqual(calls, [['llamadart_webgpu_begin_generation_bytes']]);
    }
    const { bridge, calls } = trace('{"thinkingBudget":true}');
    await assert.rejects(
      bridge.createCompletion('hello', { grammar, thinkingBudget: pauseBudget(false) }),
      /^Error: The loaded WebGPU core does not support CompletionOptions\.thinkingBudget\.pauseGrammar\.$/,
    );
    await bridge.createCompletion('hello', { grammar, thinkingBudget: pauseBudget(true) });
    assert.deepEqual(calls, [['llamadart_webgpu_begin_generation_bytes']]);
    await assert.rejects(
      bridge.createCompletion('hello', { thinkingBudget: pauseBudget(0) }),
      /^TypeError: CompletionOptions\.thinkingBudget\.pauseGrammar must be a boolean; got 0\.$/,
    );
    assert.equal((await bridge.getCompletionCapabilities()).thinkingBudgetPauseGrammar, false);
  }],

  ['an older worker wrapper cannot silently ignore thinkingBudget.pauseGrammar false', async () => {
    const calls = [];
    const bridge = createWorkerBridge({
      _callWorker: async (method) => {
        calls.push(method);
        return method === 'getCompletionCapabilities' ? { thinkingBudget: true } : 'ignored';
      },
    });
    calls.length = 0;
    await assert.rejects(
      bridge.createCompletion('hello', { thinkingBudget: { ...BUDGET, pauseGrammar: false } }),
      /CompletionOptions\.thinkingBudget\.pauseGrammar\.$/,
    );
    assert.deepEqual(calls, ['getCompletionCapabilities']);
  }],

  ['a worker completion forwards thinkingBudget.pauseGrammar', async () => {
    let sent = null;
    const bridge = createWorkerBridge({
      _callWorker: async (method, args) => {
        if (method === 'getCompletionCapabilities') {
          return { thinkingBudget: true, thinkingBudgetPauseGrammar: true };
        }
        sent = args[1];
        return 'x';
      },
    });
    await bridge.createCompletion('hello', { thinkingBudget: { ...BUDGET, pauseGrammar: false } });
    assert.deepEqual(structuredClone(sent).thinkingBudget, { ...BUDGET, pauseGrammar: false });
  }],

  ['multi-end budgets require the advertised core and checked export', async () => {
    const ends = ['\n</think>', '</think>', '<tool_call>'];
    const thinkingBudget = { ...BUDGET, naturalEndTags: ends, grammarReplayEndIndex: 2 };
    const exportName = 'llamadart_webgpu_begin_generation_multi_end_bytes';
    for (const bit of [undefined, false, 'true', 1, true]) {
      const { bridge, core, begins } = directBridge(JSON.stringify({
        thinkingBudget: true,
        thinkingBudgetMultiEnd: bit,
      }));
      if (bit !== true) {
        core[`_${exportName}`] = () => 0;
      }
      await assert.rejects(
        bridge.createCompletion('hello', { thinkingBudget }),
        /does not support CompletionOptions\.thinkingBudget\.naturalEndTags\.$/,
      );
      assert.equal((await bridge.getCompletionCapabilities()).thinkingBudgetMultiEnd, false);
      await bridge.createCompletion('hello', { thinkingBudget: BUDGET });
      assert.equal(begins.length, 1);
    }

    const { bridge, core, begins } = directBridge('{"thinkingBudget":true,"thinkingBudgetMultiEnd":true}');
    core[`_${exportName}`] = () => 0;
    const ccall = core.ccall.bind(core);
    const multi = [];
    core.ccall = (name, returnType, argTypes, args) => {
      if (name === exportName) {
        multi.push({ argTypes, args });
        return ccall('llamadart_webgpu_begin_generation_bytes', returnType, argTypes.slice(0, -2), args.slice(0, -2));
      }
      return ccall(name, returnType, argTypes, args);
    };
    assert.equal((await bridge.getCompletionCapabilities()).thinkingBudgetMultiEnd, true);
    await bridge.createCompletion('hello', { thinkingBudget });
    assert.deepEqual(multi[0].argTypes.slice(-2), ['string', 'number']);
    assert.deepEqual(multi[0].args.slice(-2), [JSON.stringify(ends), 2]);
    await bridge.createCompletion('hello', { thinkingBudget: BUDGET });
    assert.equal(multi.length, 1);
    assert.equal(begins.length, 2);
  }],

  ['workers validate and forward the complete multi-end request', async () => {
    const ends = ['\n</think>', '</think>', '<tool_call>'];
    const thinkingBudget = { ...BUDGET, naturalEndTags: ends, grammarReplayEndIndex: 2 };
    for (const bit of [undefined, false, 'true', true]) {
      const calls = [];
      const bridge = createWorkerBridge({
        _callWorker: async (method, args) => {
          calls.push(method);
          if (method === 'getCompletionCapabilities') {
            return { thinkingBudget: true, thinkingBudgetMultiEnd: bit };
          }
          assert.deepEqual(structuredClone(args[1]).thinkingBudget.naturalEndTags, ends);
          assert.equal(args[1].thinkingBudget.grammarReplayEndIndex, 2);
          return 'x';
        },
      });
      for (const fields of [
        { naturalEndTags: [] }, { naturalEndTags: [null] },
        { naturalEndTags: ['  '] }, { naturalEndTags: ['text\0tail'] },
        { naturalEndTags: Array(2) }, { naturalEndTags: 'text' },
        { grammarReplayEndIndex: -2 }, { grammarReplayEndIndex: ends.length },
        { grammarReplayEndIndex: 1.5 }, { naturalEndTags: undefined },
      ]) {
        await assert.rejects(
          bridge.createCompletion('hello', { thinkingBudget: { ...thinkingBudget, ...fields } }),
          /thinkingBudget\.(naturalEndTags|grammarReplayEndIndex)/,
        );
      }
      assert.deepEqual(calls, []);
      if (bit === true) {
        assert.equal(await bridge.createCompletion('hello', { thinkingBudget }), 'x');
        assert.deepEqual(calls, ['getCompletionCapabilities', 'createCompletion']);
      } else {
        await assert.rejects(
          bridge.createCompletion('hello', { thinkingBudget }),
          /does not support CompletionOptions\.thinkingBudget\.naturalEndTags\.$/,
        );
        assert.deepEqual(calls, ['getCompletionCapabilities']);
      }
    }
  }],

  ['a core without the probe reports nothing and rejects a nonzero option', async () => {
    const { bridge, begins } = directBridge(undefined);
    assert.deepEqual(await bridge.getCompletionCapabilities(), NONE);
    await assert.rejects(
      bridge.createCompletion('hello', { minP: 0.1 }),
      /does not support CompletionOptions\.minP\.$/,
    );
    await assert.rejects(
      bridge.createCompletion('hello', { minP: 0.1, presencePenalty: 1 }),
      /does not support CompletionOptions\.minP or CompletionOptions\.presencePenalty\.$/,
    );
    await assert.rejects(
      bridge.createCompletion('hello', { thinkingBudget: BUDGET }),
      /does not support CompletionOptions\.thinkingBudget\.$/,
    );
    assert.deepEqual(begins, []);
  }],

  ['a core reporting one option rejects only the other', async () => {
    const { bridge, begins } = directBridge(JSON.stringify({ minP: true }));
    assert.deepEqual(
      await bridge.getCompletionCapabilities(),
      { ...NONE, minP: true },
    );
    await bridge.createCompletion('hello', { minP: 0.1 });
    await assert.rejects(
      bridge.createCompletion('hello', { presencePenalty: 1 }),
      /does not support CompletionOptions\.presencePenalty\.$/,
    );
    assert.equal(begins.length, 1);
  }],

  ['the core literal reports every option and the n-gram strategies', async () => {
    const expected = {
      ...SUPPORTED,
      ...SHAPE_CAPS,
      ...CONTROL_CAPS,
      topLogprobs: true,
      speculativeDecoding: Object.fromEntries(
        SPECULATIVE_DECODING_STRATEGIES.map((name) => [name, name.startsWith('ngram-')]),
      ),
    };
    assert.deepEqual(completionCapabilitiesFrom(coreCapabilityJson()), expected);
    const { bridge, core } = directBridge(coreCapabilityJson());
    core._llamadart_webgpu_begin_generation_multi_end_bytes = () => 0;
    core._llamadart_webgpu_set_next_ignore_eos = () => {};
    core[`_${SHAPE_SETTER}`] = () => {};
    core._llamadart_webgpu_set_next_sampler_controls = () => {};
    core._llamadart_webgpu_add_next_logit_bias = () => {};
    core._llamadart_webgpu_set_next_top_logprobs = () => {};
    core._llamadart_webgpu_last_token_logprobs_json = () => {};
    assert.deepEqual(await bridge.getCompletionCapabilities(), expected);
  }],

  ['diffusionModel is unknown unless the core reports a boolean', async () => {
    for (const value of [true, false]) {
      assert.equal(completionCapabilitiesFrom(JSON.stringify({ diffusionModel: value })).diffusionModel, value);
    }
    for (const raw of ['{}', '{"diffusionModel":1}', '{"diffusionModel":"true"}', '{', null]) {
      assert.equal(completionCapabilitiesFrom(raw).diffusionModel, null, String(raw));
    }
  }],

  ['a malformed or non-boolean capability response reports nothing', async () => {
    assert.deepEqual(completionCapabilitiesFrom('{'), NONE);
    assert.deepEqual(completionCapabilitiesFrom(null), NONE);
    assert.deepEqual(completionCapabilitiesFrom('{"minP":1,"presencePenalty":"true","thinkingBudget":{}}'), NONE);
  }],

  ['capabilities before a core exists report nothing', async () => {
    const bridge = new LlamaWebGpuBridge({ disableWorker: true });
    assert.deepEqual(await bridge.getCompletionCapabilities(), NONE);
    const unloaded = createWorkerBridge({ _workerProxy: null });
    assert.deepEqual(await unloaded.getCompletionCapabilities(), NONE);
  }],

  ['a worker answers the capability probe', async () => {
    const calls = [];
    const bridge = createWorkerBridge({
      _callWorker: async (method, args) => {
        calls.push([method, args]);
        return SUPPORTED;
      },
    });
    assert.deepEqual(await bridge.getCompletionCapabilities(), SUPPORTED);
    assert.deepEqual(calls, [['getCompletionCapabilities', []]]);
  }],

  ['the native chain adds penalties for either penalty and orders min-p after top-p', async () => {
    const body = functionBody('llama_sampler * create_sampler(');
    assert.match(body, /if \(repeat_penalty != 1\.0f \|\| presence_penalty != 0\.0f\)/);
    assert.match(
      body,
      /llama_sampler_init_penalties\(\s*vocab_size, 64, repeat_penalty, 0\.0f, presence_penalty\)/,
    );
    assert.match(body, /if \(min_p > 0\.0f\) \{\s*llama_sampler_chain_add\(sampler, llama_sampler_init_min_p\(min_p, 1\)\);/);
    const order = [
      'llama_sampler_init_penalties',
      'owned_reasoning_budget.release()',
      'llama_sampler_init_top_n_sigma',
      'llama_sampler_init_top_k',
      'llama_sampler_init_typical',
      'llama_sampler_init_top_p',
      'llama_sampler_init_min_p',
      'llama_sampler_init_xtc',
      'llama_sampler_init_temp_ext',
      'llama_sampler_init_temp(',
      'llama_sampler_init_dist',
    ].map((name) => body.lastIndexOf(name));
    assert.ok(order.every((index) => index >= 0), 'every sampler is in the chain');
    assert.deepEqual([...order].sort((a, b) => a - b), order);
  }],

  ['only the history samplers accept prompt tokens', async () => {
    const body = functionBody('llama_sampler * create_sampler(');
    assert.match(
      body,
      /llama_sampler \* penalties = llama_sampler_init_penalties\(\s*vocab_size, 64, repeat_penalty, 0\.0f, presence_penalty\);\s*for \(const llama_token token : penalty_prompt_tokens\) \{\s*llama_sampler_accept\(penalties, token\);\s*\}\s*llama_sampler_chain_add\(sampler, penalties\);/,
    );
    assert.match(body, /for \(const llama_token token : penalty_prompt_tokens\) \{\s*llama_sampler_accept\(dry\.get\(\), token\);/);
    assert.equal(body.match(/llama_sampler_accept\(/g).length, 2);
  }],

  ['a text prompt seeds the penalties whole unless a grammar is set; a media prompt seeds nothing', async () => {
    const body = functionBody('int32_t begin_generation_impl(');
    const at = (text, from = 0) => {
      const index = body.indexOf(text, from);
      assert.ok(index >= 0, `begin_generation_impl must contain ${text}`);
      return index;
    };
    const media = at('if (!g_pending_media.empty()) {\n    llama_memory_clear(');
    const speculative = at('} else if (speculative.active) {', media);
    const text = at('} else {\n    std::vector<llama_token> prompt_tokens;', speculative);
    const grammarGate = at(
      'if ((grammar != nullptr && prompt_penalty_mode != 2) ||\n      prompt_penalty_mode == 1) {\n    penalty_prompt_tokens.clear();\n  }',
      text,
    );
    const create = at('g_active_sampler = create_sampler(', grammarGate);
    const seed = 'penalty_prompt_tokens = std::move(prompt_tokens);';

    assert.ok(!body.slice(media, speculative).includes('penalty_prompt_tokens'), 'a media prompt seeds nothing');
    const speculativeSeed = at(seed, speculative);
    assert.ok(speculativeSeed > at('evaluate_speculative_prompt(prompt_tokens)', speculative) && speculativeSeed < text);
    const textSeed = at(seed, text);
    assert.ok(textSeed > at('reasoning_budget_initial_state(reasoning_budget, prompt_tokens)', text));
    assert.ok(textSeed < grammarGate);
    assert.ok(at('evaluate_prompt_tokens(prompt_tokens, true, &reused_tokens)', text) < textSeed,
      'the cached prefix is part of the seeded prompt');
    assert.match(body.slice(create), /^g_active_sampler = create_sampler\([^;]*reasoning_budget_sampler\.release\(\),\s*penalty_prompt_tokens,\s*controls,\s*std::move\(dry_sampler\)\);/);
    assert.equal(body.match(/penalty_prompt_tokens/g).length, 5);
  }],

  ['penaltyPromptTokens: false reaches the core and needs no capability', async () => {
    const { bridge, begins } = directBridge(undefined);
    await bridge.createCompletion('hello', { penaltyPromptTokens: false });
    await bridge.createCompletion('hello', { penaltyPromptTokens: true });
    const names = nativeParameterNames('llamadart_webgpu_begin_generation_bytes');
    assert.deepEqual(begins.map(({ args }) => args[names.indexOf('prompt_penalty_mode')]), [1, 0]);
  }],

  ['every generation export forwards prompt_penalty_mode to the core', async () => {
    for (const name of [
      'llamadart_webgpu_generate',
      'llamadart_webgpu_begin_generation_bytes',
      'llamadart_webgpu_begin_generation',
    ]) {
      assert.equal(nativeParameterNames(name).at(-1), 'prompt_penalty_mode', name);
      assert.match(
        functionBody(`EMSCRIPTEN_KEEPALIVE int32_t ${name}(`),
        /begin_generation_impl\([^;]*thinking_forced_message,\s*prompt_penalty_mode\);/,
        name,
      );
    }
  }],

  ['a worker completion forwards penaltyPromptTokens', async () => {
    let sent = null;
    const bridge = createWorkerBridge({
      _callWorker: async (method, args) => {
        sent = args[1];
        return 'x';
      },
    });
    await bridge.createCompletion('hello', { penaltyPromptTokens: false });
    assert.equal(structuredClone(sent).penaltyPromptTokens, false);
  }],

  ['an empty grammar reaches the core as a grammar; an omitted one as null', async () => {
    const { bridge, begins } = directBridge(undefined);
    await bridge.createCompletion('hello', { grammar: '' });
    await bridge.createCompletion('hello');
    const names = nativeParameterNames('llamadart_webgpu_begin_generation_bytes');
    assert.deepEqual(begins.map(({ args }) => args[names.indexOf('grammar')]), ['', null]);
  }],

  ['only a literal true reports penaltyPromptTokens', async () => {
    assert.deepEqual(completionCapabilitiesFrom('{"penaltyPromptTokens":true}'), { ...NONE, penaltyPromptTokens: true });
    assert.deepEqual(completionCapabilitiesFrom('{"penaltyPromptTokens":1}'), NONE);
  }],

  ['the native core rejects invalid values before it changes generation state', async () => {
    const body = functionBody('int32_t begin_generation_impl(');
    const checks = [
      body.indexOf('!std::isfinite(min_p) || min_p < 0.0f || min_p > 1.0f'),
      body.indexOf('!std::isfinite(presence_penalty)'),
      body.indexOf('set_error("thinking budget supports text-only prompts");'),
      body.indexOf('!resolve_reasoning_budget('),
    ];
    const firstSideEffect = body.indexOf('end_generation_state();');
    assert.ok(checks.every((index) => index > 0 && index < firstSideEffect));
  }],

  ['the native grammar pauses while the reasoning budget is inside a block', async () => {
    const gate = functionBody('bool grammar_is_active()');
    assert.match(gate, /!g_active_grammar_pauses_while_reasoning/);
    assert.match(gate, /return state == REASONING_BUDGET_IDLE \|\| state == REASONING_BUDGET_DONE;/);
    const sample = functionBody('llama_token sample_next_token(');
    const gateIndex = sample.indexOf('const bool use_grammar = grammar_is_active();');
    assert.ok(gateIndex >= 0, 'the gate is read once per token');
    assert.ok(gateIndex < sample.indexOf('llama_sampler_accept(g_active_sampler, token);'),
      'the gate is read before the budget accepts the token');
    assert.doesNotMatch(sample, /g_active_grammar != nullptr/);
  }],
];

for (const [name, run] of CASES) {
  try {
    await run();
  } catch (error) {
    console.error(`FAIL: ${name}`);
    throw error;
  }
  console.log(`ok - ${name}`);
}
