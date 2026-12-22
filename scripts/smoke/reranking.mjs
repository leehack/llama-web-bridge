#!/usr/bin/env node
import { constants } from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import {
  copyBridgeArtifacts, copyMemory64Artifacts, copySingleThreadArtifacts, ensure,
  parseSmokeArgs, resolvePinnedFile, runMain, runPollingPlaywright, stageFile,
  webGpuLaunchArgs, withServer, withTempDir,
} from './support.mjs';

const models = {
  bge: { sha: 'a43c7c9b11a4c1517e5bf95151960e1621d1b72f7a493364b01e386cf1aaa1d3', cpu: 0.166, gpu: 0.0055, labels: [null] },
  jina: { sha: 'ad9f450c1053a431e2e3746d1f9f7768fb9183cf0796e046983a3449dca093c2', cpu: 2.8192996978759766e-5, gpu: 2.8192996978759766e-5, labels: [null] },
  qwen3: { sha: '22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48', cpu: 0.393, gpu: 0.018, labels: ['yes', 'no'] },
};

function compare(actual, reference, gate, model) {
  const width = model === 'qwen3' ? 2 : 1;
  const raw = row => {
    if (row.length !== width || !row.every(Number.isFinite)) throw new Error('Invalid classifier vector');
    const score = width === 2 ? Math.log(row[0] / row[1]) : row[0];
    if (!Number.isFinite(score)) throw new Error('Invalid raw logit');
    return score;
  };
  if (actual.length !== reference.length) throw new Error('Rerank count differs from reference');
  const values = actual.map(raw);
  const expected = reference.map(raw);
  const differences = values.map((value, i) => Math.abs(value - expected[i]));
  const inversions = [];
  for (let i = 0; i < expected.length; i++) {
    for (let j = i + 1; j < expected.length; j++) {
      const referenceOrder = expected[i] - expected[j];
      if (Math.abs(referenceOrder) > gate && Math.sign(referenceOrder) !== Math.sign(values[i] - values[j])) {
        inversions.push([i, j]);
      }
    }
  }
  const maxAbs = Math.max(0, ...differences);
  return { differences, maxAbs, inversions, pass: maxAbs <= gate && inversions.length === 0 };
}

async function stageContextSwitchModel(source, target) {
  await fsp.copyFile(source, target, constants.COPYFILE_FICLONE);
  const file = await fsp.open(target, 'r+');
  try {
    const header = Buffer.alloc(4096);
    const { bytesRead } = await file.read(header, 0, header.length, 0);
    const metadata = header.subarray(0, bytesRead);
    const pooling = Buffer.from('qwen3.pooling_type');
    const poolOffset = metadata.indexOf(pooling);
    ensure(poolOffset >= 8 && metadata.readBigUInt64LE(poolOffset - 8) === BigInt(pooling.length)
      && metadata.readUInt32LE(poolOffset + pooling.length) === 4
      && metadata.readUInt32LE(poolOffset + pooling.length + 4) === 4, 'Unexpected pinned Qwen3 pooling metadata');
    // Rename the key to force real context replacement without changing weights or GGUF offsets.
    await file.write(Buffer.from('qwen3.test_pooling'), 0, pooling.length, poolOffset);
    const labels = Buffer.from('qwen3.classifier.output_labels');
    const labelOffset = metadata.indexOf(labels) + labels.length;
    ensure(metadata.readUInt32LE(labelOffset) === 9 && metadata.readUInt32LE(labelOffset + 4) === 8
      && metadata.readBigUInt64LE(labelOffset + 8) === 2n && metadata.readBigUInt64LE(labelOffset + 16) === 3n
      && metadata.toString('utf8', labelOffset + 24, labelOffset + 27) === 'yes', 'Unexpected pinned Qwen3 labels');
    await file.write(Buffer.from([0xff]), 0, 1, labelOffset + 24);
  } finally {
    await file.close();
  }
}

function renderHarness(args) {
  const { model, memoryMode, runtimeMode, singleThread, gpu, sequences, lifecycle, flashOff, projectorPath, contextSwitch } = args;
  const mode = { model, memoryMode, runtimeMode, singleThread, gpu, sequences, lifecycle, flashOff, contextSwitch, projector: Boolean(projectorPath) };
  return `<!doctype html><meta charset="utf-8"><pre id="result">pending</pre><script type="module">
import { LlamaWebGpuBridge, RerankingError } from '/llama_webgpu_bridge.js';
const mode = ${JSON.stringify(mode)};
const model = ${JSON.stringify(models[model])};
const compare = ${compare.toString()};
const row = { ...mode, gate: mode.gpu === 'cpu' ? model.cpu : model.gpu, cases: [], checks: {} };
const check = (condition, message) => { if (!condition) throw new Error(message); };
const stage = value => { window.__smokeStage = value; console.log('RERANK_STAGE '+value); };
const expect = async (run, matches, label) => {
  try { await run(); } catch (error) {
    check(matches(error), label + ': ' + error.name + ' ' + error.code + ' ' + error.message);
    return error;
  }
  throw new Error(label + ': request resolved');
};
const code = expected => error => error instanceof RerankingError && error.code === expected;
const equal = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const bridge = new LlamaWebGpuBridge({
  disableWorker: mode.runtimeMode === 'direct', preferMemory64: mode.memoryMode === 'wasm64',
  logLevel: 2, allowSingleThreadCore: mode.singleThread,
});
const options = {nCtx:512,nBatch:512,nUbatch:512,nSeqMax:mode.sequences,
  nThreads:2,nThreadsBatch:2,nGpuLayers:mode.gpu === 'cpu' ? 0 : 99,kvUnified:true,
  useCache:false,forceRemoteFetchBackend:false,...(mode.flashOff?{flashAttention:0}:{})};
const finish = () => {
  window.__smokeResult = row;
  document.querySelector('pre').textContent = JSON.stringify(row);
};

try {
  check(crossOriginIsolated !== mode.singleThread, 'wrong isolation mode');
  if (mode.gpu !== 'cpu') {
    const a = await navigator.gpu?.requestAdapter();
    row.adapter = a && { vendor: a.info.vendor, architecture: a.info.architecture,
      fallback: a.info.isFallbackAdapter, shaderF16: a.features.has('shader-f16') };
    check(row.adapter && row.adapter.fallback === false && row.adapter.shaderF16, 'physical shader-f16 adapter required');
  }
  stage('load');
  await bridge.loadModelFromUrl('/model.gguf', options);
  row.metadata = bridge.getModelMetadata();
  const meta = key => bridge.getModelMetadata()['llamadart.webgpu.' + key];
  const checkRuntime = () => {
    check(meta('core_variant') === mode.memoryMode, 'memory mode fallback');
    check(meta('execution') === (mode.runtimeMode === 'worker' ? 'worker' : 'main-thread'), 'worker fallback');
    check(meta('runtime_notes').includes('core_pthreads:' + (mode.singleThread ? 0 : 1)), 'wrong core threading mode');
    check(bridge.isGpuActive() === (mode.gpu !== 'cpu'), 'incorrect GPU activity');
    if (mode.gpu !== 'cpu') check(/WebGPU/i.test(bridge.getBackendName()), 'WebGPU backend label required');
  };
  checkRuntime();
  row.backend = bridge.getBackendName();
  row.gpuActive = bridge.isGpuActive();
  if (mode.gpu === 'refuse') {
    row.capabilities = await bridge.getRerankingCapabilities();
    check(!row.capabilities.supported && row.capabilities.reason === 'GPU_DISABLED', 'GPU refusal reason');
    await expect(() => bridge.createRerankingContext(), code('RERANKING_UNSUPPORTED'), 'GPU context refusal');
    await expect(() => bridge.rerank('q', ['d']), code('RERANKING_UNSUPPORTED'), 'GPU scoring refusal');
    await expect(() => bridge.loadModelFromUrl('/model.gguf', {...options,rerankingContext:true}),
      code('RERANKING_UNSUPPORTED'), 'GPU load option refusal');
    check((await bridge.getRerankingCapabilities()).reason === 'NO_MODEL', 'failed GPU load did not clear model');
    row.checks.gpuRefusal = true;
    row.ok = true;
  } else {
    const corpus = await (await fetch('/cases.json')).json();
    const reference = await (await fetch('/reference.json')).json();
    stage('rank context');
    await bridge.createRerankingContext();
    row.capabilities = await bridge.getRerankingCapabilities();
    check(row.capabilities.apiVersion === 1 && row.capabilities.supported &&
      row.capabilities.maxInputTokens === 512 && row.capabilities.maxParallelSequences === mode.sequences &&
      equal(row.capabilities.classifierLabels, model.labels), 'wrong RANK capabilities');
    for (const test of corpus.cases) {
      stage('score ' + test.id);
      const actual = await bridge.rerank(test.query, test.documents);
      const expected = reference.cases.find(item => item.id === test.id).single;
      check(equal(actual.classifierLabels, model.labels), 'wrong classifier labels');
      row.cases.push({id:test.id, scores:actual.scores, reference:expected,
        ...compare(actual.scores, expected, row.gate, mode.model)});
    }
    row.maxAbs = Math.max(...row.cases.map(test => test.maxAbs));
    row.parityPass = row.cases.every(test => test.pass);

    if (mode.lifecycle) {
      stage('overflow, empty, and embed refusal');
      const first = corpus.cases[0];
      const docs = [first.documents[0]];
      const run = () => bridge.rerank(first.query, docs);
      const baseline = await run();
      const overflow = await expect(() => bridge.rerank(first.query, [...docs, 'word '.repeat(3000)]),
        code('RERANKING_INPUT_TOO_LARGE'), 'overflow');
      check(overflow.index === 1 && overflow.tokenCount > 512 && overflow.maxInputTokens === 512, 'overflow details');
      const oversized = '雪'.repeat(400000);
      await expect(() => bridge.rerank(oversized, docs), code('RERANKING_INPUT_TOO_LARGE'), 'UTF-8 query byte limit');
      await expect(() => bridge.rerank(first.query, [oversized]), code('RERANKING_INPUT_TOO_LARGE'), 'UTF-8 document byte limit');
      check(equal(await run(), baseline), 'oversized UTF-8 text damaged the context');
      row.checks.oversizedUtf8Refused = true;
      row.checks.overflow = { index:overflow.index, tokenCount:overflow.tokenCount, maxInputTokens:overflow.maxInputTokens };
      check(equal((await bridge.rerank(first.query, [])).scores, []), 'empty request');
      await expect(() => bridge.embed(first.query), error => /RANK|rank.pool/i.test(error.message), 'rank embedding refusal');
      await expect(() => bridge.embedBatch([first.query]), error => /RANK|rank.pool/i.test(error.message), 'rank batch embedding refusal');
      row.checks.embedRefusal = true;

      stage('active cancel and reuse');
      let cancelledAtProgress = false;
      const cancel = () => { cancelledAtProgress = true; bridge.cancel(); };
      const input = docs.concat(Array(8).fill(first.documents[1]));
      const proxy = bridge._workerProxy;
      const call = proxy?.call;
      if (proxy) proxy.call = function(method, args, onEvent, ...rest) {
        return call.call(this, method, args, event => {
          if (method === 'rerank' && event.event === 'progress') cancel();
          onEvent?.(event);
        }, ...rest);
      };
      try {
        await expect(() => bridge.rerank(first.query, input, proxy ? undefined : cancel),
          error => error.name === 'AbortError', 'active cancellation');
      } finally {
        if (proxy) proxy.call = call;
      }
      check(cancelledAtProgress && equal(await run(), baseline), 'active cancel/reuse');
      row.checks.cancelled = true;
      if (proxy) {
        stage('retire actual worker and reload RANK');
        const thread = proxy._worker;
        thread.terminate();
        thread.onmessage({data:{type:'core-retired'}});
        check(equal(await run(), baseline) && bridge._workerProxy !== proxy, 'worker RANK restore');
        checkRuntime();
        row.checks.workerRestart = true;
      }

      if (mode.model === 'qwen3') {
        stage('generation after rerank');
        const prompt = 'The capital of France is';
        const complete = () => bridge.createCompletion(prompt, {nPredict:4, temperature:0, seed:8});
        const generated = await complete();
        await run();
        const reused = await complete();
        check(generated.length > 0 && generated === reused, 'generation after rerank differs or is empty');
        row.checks.generation = reused;
      }
    }
    if (mode.contextSwitch) {
      stage('load Qwen3 without default RANK pooling');
      await bridge.loadModelFromUrl('/context-switch.gguf', options);
      checkRuntime();
      check((await bridge.getRerankingCapabilities()).reason === 'NOT_RANK_POOLED', 'expected a context that needs replacement');
      const prompt = 'The capital of France is';
      const complete = () => bridge.createCompletion(prompt, { nPredict:4, temperature:0, seed:8 });
      const score = async () => {
        const { top, promptTokens } = await bridge.scoreNextToken(prompt, { topK:4, reusePromptPrefix:false });
        return { top:top.map(token => ({ ...token, bytes:Array.from(token.bytes) })), promptTokens };
      };
      const before = { completion: await complete(), nextToken: await score() };
      check(before.completion.length > 0 && before.nextToken.top.length === 4, 'missing pre-switch output');
      await bridge.createRerankingContext();
      const replacementLabels = ['�es', 'no'];
      const caps = await bridge.getRerankingCapabilities();
      check(caps.supported && equal(caps.classifierLabels, replacementLabels), 'invalid UTF-8 in capability labels');
      stage('generate and score on the replacement before reranking');
      const after = { completion: await complete(), nextToken: await score() };
      check(equal(after, before), 'completion or next-token scores changed after context replacement');
      row.checks.immediateGenerationAndScores = after;
      const first = corpus.cases[0];
      const result = await bridge.rerank(first.query, [first.documents[0]]);
      check(equal(result.classifierLabels, replacementLabels), 'invalid UTF-8 in result labels');
      check(compare(result.scores, [reference.cases[0].single[0]], row.gate, mode.model).pass, 'replacement rerank parity');
      checkRuntime();
      row.checks.contextSwitchExecution = meta('execution');
      row.checks.invalidUtf8Label = result.classifierLabels;
    }
    if (mode.projector) {
      stage('projector attachment refusal');
      await bridge.loadModelFromUrl('/projector-model.gguf', { ...options, nGpuLayers: 0 });
      const noRank = await bridge.getRerankingCapabilities();
      check(!noRank.supported && noRank.reason === 'NOT_RANK_POOLED', 'ordinary model reported reranking');
      await expect(() => bridge.createRerankingContext(), code('RERANKING_UNSUPPORTED'), 'ordinary model refusal');
      await bridge.loadMultimodalProjector('/projector.gguf');
      check(bridge.supportsVision(), 'projector did not attach');
      await expect(() => bridge.createRerankingContext(), code('RERANKING_CONTEXT_UNAVAILABLE'), 'projector refusal');
      check(bridge.supportsVision(), 'context refusal detached projector');
      row.checks.projectorRefusal = true;
    }
    row.ok = row.parityPass;
  }
} catch (error) {
  row.ok = false;
  row.error = String(error.stack || error.message || error);
} finally {
  try { await bridge.dispose(); } catch (error) { row.ok = false; row.disposeError = String(error); }
  finish();
}
</script>`;
}

async function main(argv = process.argv.slice(2)) {
  const args = parseSmokeArgs(argv, {
    prog: 'reranking.mjs',
    description: 'Score pinned local GGUFs against the frozen F32 native reference.',
    options: [
      { flag: '--dist-dir', type: 'path', required: true },
      { flag: '--model-path', type: 'path', required: true },
      { flag: '--model', type: 'string', choices: Object.keys(models), required: true },
      { flag: '--cases-path', type: 'path', required: true },
      { flag: '--reference-path', type: 'path', required: true },
      { flag: '--memory-mode', type: 'string', choices: ['wasm32', 'wasm64'], default: () => 'wasm32' },
      { flag: '--runtime-mode', type: 'string', choices: ['direct', 'worker'], default: () => 'direct' },
      { flag: '--gpu', type: 'string', choices: ['cpu', 'qualify', 'refuse'], default: () => 'cpu' },
      { flag: '--sequences', type: 'int', default: () => 4 },
      { flag: '--single-thread', type: 'flag', default: () => false },
      { flag: '--lifecycle', type: 'flag', default: () => false },
      { flag: '--context-switch', type: 'flag', default: () => false },
      { flag: '--projector-model-path', type: 'path' },
      { flag: '--projector-path', type: 'path' },
      { flag: '--flash-off', type: 'flag', default: () => false },
      { flag: '--artifacts-dir', type: 'path', required: true },
      { flag: '--timeout-ms', type: 'int', default: () => 180000 },
    ],
  });
  ensure(Boolean(args.projectorPath) === Boolean(args.projectorModelPath), 'Supply both projector paths');
  ensure(!args.projectorPath || args.gpu === 'cpu', 'Run projector refusal on CPU');
  ensure(!args.contextSwitch || (args.model === 'qwen3' && args.gpu === 'cpu'), 'Context-switch checks require Qwen3 on CPU');
  ensure(args.sequences === 1 || args.sequences === 4, 'Expected one or four sequences');
  const { singleThread, memoryMode, model, distDir, artifactsDir } = args;
  const modelPath = await resolvePinnedFile({
    filePath: args.modelPath, expectedSha256: models[model].sha, label: model,
  });
  await fsp.mkdir(artifactsDir, { recursive: true });
  const payload = await withTempDir('reranking-browser-', async root => {
    await copyBridgeArtifacts(distDir, root);
    if (memoryMode === 'wasm64') await copyMemory64Artifacts(distDir, root);
    if (singleThread) await copySingleThreadArtifacts(distDir, root, { memory64: memoryMode === 'wasm64' });
    await stageFile(modelPath, path.join(root, 'model.gguf'));
    if (args.contextSwitch) await stageContextSwitchModel(modelPath, path.join(root, 'context-switch.gguf'));
    if (args.projectorPath) {
      await stageFile(args.projectorModelPath, path.join(root, 'projector-model.gguf'));
      await stageFile(args.projectorPath, path.join(root, 'projector.gguf'));
    }
    await fsp.copyFile(args.casesPath, path.join(root, 'cases.json'));
    await fsp.copyFile(args.referencePath, path.join(root, 'reference.json'));
    await fsp.writeFile(path.join(root, 'index.html'), renderHarness(args));
    const prefix = [model, memoryMode, args.runtimeMode, singleThread ? 'single' : 'threaded',
      args.gpu, args.sequences, args.flashOff ? 'flash-off' : 'flash-auto', args.lifecycle ? 'lifecycle' : 'parity', ...(args.projectorPath ? ['projector'] : []),
      ...(args.contextSwitch ? ['context-switch'] : [])].join('-');
    return withServer(root, url => runPollingPlaywright(url, args.timeoutMs, artifactsDir, {
      artifactPrefix: prefix, stageMarker: 'RERANK_STAGE', stagePrefix: 'reranking',
      launchArgs: webGpuLaunchArgs(process.platform, { sharedArrayBuffer: !singleThread }),
    }), { isolated: !singleThread });
  });
  process.stdout.write(JSON.stringify(payload, null, 2) + '\n');
  return payload.ok === true ? 0 : 1;
}

if (import.meta.main) await runMain('reranking', main);
