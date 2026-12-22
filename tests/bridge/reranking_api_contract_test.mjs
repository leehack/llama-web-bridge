import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createDirectBridge } from './bridge_operation_queue_fixtures.mjs';

const labels = ['yes', null];
const supported = { apiVersion: 1, supported: true, classifierLabels: labels, maxInputTokens: 16, maxParallelSequences: 2 };
const exportNames = ['reranking_capabilities_json', 'create_reranking_context',
  'rerank_begin', 'rerank_add_document', 'rerank_step', 'rerank_error_json',
  'rerank_result_json', 'rerank_end'];

function fixture(responses = {}) {
  const { bridge, core } = createDirectBridge();
  const runtime = bridge._runtime;
  const trace = [];
  const ccall = core.ccall.bind(core);
  for (const name of exportNames) core['_llamadart_webgpu_' + name] = () => {};
  core.ccall = (fullName, type, argTypes, args, options) => {
    const name = fullName.replace('llamadart_webgpu_', '');
    if (!exportNames.includes(name)) return ccall(fullName, type, argTypes, args, options);
    trace.push([name, args, options]);
    if (Object.hasOwn(responses, name)) {
      return typeof responses[name] === 'function' ? responses[name]() : responses[name];
    }
    if (name === 'reranking_capabilities_json') return JSON.stringify(supported);
    if (name === 'rerank_result_json') return JSON.stringify({ scores: [[0.8, 0.2], [0.1, 0.9]], classifierLabels: labels });
    return 0;
  };
  return { bridge, core, runtime, trace };
}

test('reranking uses a strict versioned probe and reports disabled WebGPU', async () => {
  const { bridge } = fixture();
  assert.deepEqual(await bridge.getRerankingCapabilities(), supported);
  const unsupported = { apiVersion: 1, supported: false, reason: 'GPU_DISABLED',
    classifierLabels: [], maxInputTokens: 0, maxParallelSequences: 0 };
  const gpu = fixture({
    reranking_capabilities_json: JSON.stringify(unsupported), create_reranking_context: -38, rerank_begin: -38,
  }).bridge;
  assert.deepEqual(await gpu.getRerankingCapabilities(), unsupported);
  await assert.rejects(gpu.createRerankingContext(), { code: 'RERANKING_UNSUPPORTED' });
  await assert.rejects(gpu.rerank('a', ['b']), { code: 'RERANKING_UNSUPPORTED' });
  const wrong = fixture({ reranking_capabilities_json: JSON.stringify({ ...supported, apiVersion: 2 }) });
  await assert.rejects(wrong.bridge.getRerankingCapabilities(), { code: 'RERANKING_CAPABILITY_UNAVAILABLE' });
  delete wrong.core._llamadart_webgpu_rerank_step;
  await assert.rejects(wrong.bridge.rerank('q', ['d']), { code: 'RERANKING_CAPABILITY_UNAVAILABLE' });
});

test('documents are snapshotted and preflight completes before the first pass', async () => {
  const { bridge, trace } = fixture();
  const docs = ['one', 'two'];
  const pending = bridge.rerank('q', docs);
  docs[0] = 'changed';
  assert.deepEqual(await pending, { scores: [[0.8, 0.2], [0.1, 0.9]], classifierLabels: labels });
  assert.deepEqual(trace.map(row => row[0]), ['rerank_begin', 'rerank_add_document',
    'rerank_add_document', 'rerank_step', 'rerank_result_json', 'rerank_end']);
  assert.equal(new TextDecoder().decode(trace[1][1][0]), 'one');
  assert.equal(trace[3][2].async, true);
  await assert.rejects(bridge.rerank('q', [, 'two']), { code: 'INVALID_RERANKING_INPUT' });
  await assert.rejects(bridge.rerank(3, ['two']), { code: 'INVALID_RERANKING_INPUT' });
});

test('overflow reports the offending pair and ends without inference', async () => {
  let adds = 0;
  const { bridge, trace } = fixture({
    rerank_add_document: () => ++adds === 2 ? -35 : 4,
    rerank_error_json: '{"index":1,"tokenCount":25,"maxInputTokens":16}',
  });
  await assert.rejects(bridge.rerank('q', ['one', 'two']), {
    code: 'RERANKING_INPUT_TOO_LARGE', index: 1, tokenCount: 25, maxInputTokens: 16,
  });
  assert.equal(trace.some(row => row[0] === 'rerank_step'), false);
  assert.equal(trace.at(-1)[0], 'rerank_end');
});

test('empty input runs no pass and a failed pass releases preparation', async () => {
  const empty = fixture({ rerank_result_json: JSON.stringify({ scores: [], classifierLabels: labels }) });
  assert.deepEqual(await empty.bridge.rerank('q', []), { scores: [], classifierLabels: labels });
  assert.equal(empty.trace.some(row => row[0] === 'rerank_step'), false);
  const failed = fixture({ rerank_step: -36 });
  await assert.rejects(failed.bridge.rerank('q', ['d']), { code: 'RERANKING_FAILED' });
  assert.equal(failed.trace.at(-1)[0], 'rerank_end');
});

test('the RANK load option creates the context before publishing and releases it on failure', async () => {
  for (const rc of [0, -34]) {
    const { runtime, trace } = fixture({ create_reranking_context: rc });
    let released = 0;
    let loaded = false;
    runtime._loadModelFromUrl = async () => {
      loaded = true;
      return 128;
    };
    runtime._releaseLoadedModel = async () => { released++; runtime._modelBytes = 0; };
    const pending = runtime.loadModelFromUrl('model.gguf', { rerankingContext: true });
    if (rc === 0) assert.equal(await pending, 1);
    else await assert.rejects(pending, { code: 'RERANKING_CONTEXT_FAILED' });
    assert.equal(loaded, true);
    assert.deepEqual(trace.map(row => row[0]), ['create_reranking_context']);
    assert.equal(released, rc === 0 ? 0 : 1);
  }
});

test('a lost replacement context releases the loaded model', async () => {
  const { bridge, core, runtime } = fixture({ create_reranking_context: -39 });
  const released = [];
  runtime._releaseLoadedModel = async loadedCore => { released.push(loadedCore); runtime._modelBytes = 0; };
  await assert.rejects(bridge.createRerankingContext(), { code: 'RERANKING_CONTEXT_FAILED' });
  assert.deepEqual(released, [core]);
  assert.equal((await bridge.getRerankingCapabilities()).reason, 'NO_MODEL');
});

test('cancellation delivered between passes avoids the next native step', async () => {
  const { bridge, trace } = fixture({ rerank_step: () => trace.filter(([name]) => name === 'rerank_step').length === 1 ? 1 : 0 });
  await assert.rejects(bridge.rerank('q', ['one', 'two'], () => setTimeout(() => bridge.cancel(), 0)),
    { name: 'AbortError' });
  assert.equal(trace.filter(([name]) => name === 'rerank_step').length, 1);
  assert.equal(trace.at(-1)[0], 'rerank_end');
});

test('oversized rerank text is rejected by UTF-8 byte length before crossing into Wasm', async () => {
  const { bridge, trace } = fixture();
  const tooLarge = '雪'.repeat(180_000);
  const error = { code: 'RERANKING_INPUT_TOO_LARGE' };
  await assert.rejects(bridge.rerank(tooLarge, ['ok']), error);
  assert.deepEqual(trace, []);
  await assert.rejects(bridge.rerank('q', [tooLarge]), error);
  assert.deepEqual(trace.map(([name]) => name), ['rerank_begin', 'rerank_end']);
  assert.equal((await bridge.rerank('q', ['a', 'b'])).scores.length, 2);
});

test('reranking with no model reports that no model is loaded', async () => {
  const { bridge, runtime } = fixture();
  runtime._modelBytes = 0;
  for (const work of [() => bridge.createRerankingContext(), () => bridge.rerank('q', ['d'])]) {
    await assert.rejects(work(), { code: 'RERANKING_CONTEXT_UNAVAILABLE', message: /no model loaded/i });
  }
});

test('CPU generation recovery restores an explicitly created RANK context', async () => {
  const { bridge, runtime } = fixture();
  runtime._loadedModelUrl = 'model.gguf';
  const options = [];
  runtime.loadModelFromUrl = async (_, opts) => { options.push(opts); };
  await bridge.createRerankingContext();
  assert.equal(await runtime._recoverGenerationWithCpuFallback(), true);
  assert.equal(options[0].nGpuLayers, 0);
  assert.equal(options[0].rerankingContext, true);
});

test('CPU generation recovery does not reuse RANK after loading an ordinary model', async () => {
  const { bridge, core, runtime, trace } = fixture();
  const ccall = core.ccall;
  core.ccall = (name, ...args) => name === 'llamadart_webgpu_free_model' ? 0 : ccall(name, ...args);
  const loads = [];
  runtime._loadModelFromUrl = async (url, options) => {
    await runtime._releaseLoadedModel(core);
    runtime._loadedModelUrl = url;
    runtime._modelBytes = 1;
    loads.push([url, options]);
    return 128;
  };

  await bridge.createRerankingContext();
  await runtime.loadModelFromUrl('ordinary.gguf');
  assert.equal(await runtime._recoverGenerationWithCpuFallback(), true);
  const [url, options] = loads[1];
  assert.equal(url, 'ordinary.gguf');
  assert.equal(options.nGpuLayers, 0);
  assert.equal(options.rerankingContext, false);
  assert.deepEqual(trace.map(([name]) => name), ['create_reranking_context']);
});
