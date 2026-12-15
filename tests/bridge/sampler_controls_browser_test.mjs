import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { test } from 'node:test';

import { DEFAULT_MODEL_CACHE, resolvePinnedModel, stageFile, withServer, withTempDir } from '../../scripts/smoke/support.mjs';

async function generate({ core, worker }) {
  const { LlamaWebGpuBridge } = await import('/llama_webgpu_bridge.js');
  const coreModuleUrl = `${location.origin}/${core}.js`;
  const wasmUrl = `${location.origin}/${core}.wasm`;
  const bridge = new LlamaWebGpuBridge({
    disableWorker: !worker,
    allowSingleThreadCore: core.endsWith('_st'),
    preferMemory64: core.includes('_mem64'),
    coreModuleUrl,
    coreModuleUrlMem64: coreModuleUrl,
    wasmUrl,
    wasmUrlMem64: wasmUrl,
  });
  const errorOf = (promise) => promise.then(() => null, (error) => error.message);
  try {
    await bridge.loadModelFromUrl('/tiny.gguf', {
      nCtx: 128, nThreads: 1, nGpuLayers: 0, useCache: false, forceRemoteFetchBackend: false,
    });
    const metadata = bridge.getModelMetadata();
    const { mirostat, dry, logitBias } = await bridge.getCompletionCapabilities();
    const execution = metadata['llamadart.webgpu.execution'];
    const variant = metadata['llamadart.webgpu.core_variant'];
    const notes = metadata['llamadart.webgpu.runtime_notes'].split(';');
    const prompt = ' hello'.repeat(8);
    const history = await bridge.tokenize(prompt, false);
    const other = (await bridge.tokenize(' world', false)).at(-1);
    const repeated = history.at(-1);
    if (history.length < 8 || history.slice(-8).some((token) => token !== repeated) || other === repeated) {
      throw new Error('DRY fixture must repeat exactly one vocabulary token');
    }
    const repeatedText = await bridge.detokenize([repeated]);
    const otherText = await bridge.detokenize([other]);
    const greedy = { nPredict: 1, temp: 0, topK: 1, penalty: 1, seed: 11 };
    const biases = { [repeated]: 1000, [other]: 900 };
    const dryOptions = {
      logitBias: biases, dryMultiplier: 100, dryBase: 2, dryAllowedLength: 1, drySequenceBreakers: [],
    };
    const run = (options) => bridge.createCompletion(prompt, { ...greedy, ...options });
    const before = await run({});
    const biased = await run({ logitBias: biases });
    const banned = await run({ logitBias: { ...biases, [repeated]: -Infinity } });
    const dried = await run(dryOptions);
    const dryOptOut = await run({ ...dryOptions, penaltyPromptTokens: false });
    // llama.cpp's DRY vocabulary scan detokenizes each token as standalone text.
    const withBreaker = await run({ ...dryOptions, drySequenceBreakers: [repeatedText.trimStart()] });
    const badBias = await errorOf(run({ logitBias: { [2147483647]: 1 } }));
    const badDry = await errorOf(run({ dryMultiplier: 100, dryBase: 100, grammar: 'root ::= "yes"' }));
    const after = await run({});
    const sampled = { temp: 1, nPredict: 12, seed: 11, topK: 0, topP: 1, penalty: 1 };
    const samplePrompt = 'Here is a long list of animals, colors, and cities:';
    const sample = (options) => bridge.createCompletion(samplePrompt, { ...sampled, ...options });
    const plain = await sample({});
    const mirostatRuns = [];
    for (const mode of [1, 2]) {
      const options = { mirostat: mode };
      mirostatRuns.push({
        text: await sample(options),
        replacedFilters: await sample({ ...options, topK: 1, topP: 0.2, minP: 1 }),
        grammar: await sample({ ...options, grammar: 'root ::= "yes"' }),
      });
    }
    return {
      mirostat, dry, logitBias, execution, variant, notes, repeatedText, otherText, before, biased, banned,
      dried, dryOptOut, withBreaker, badBias, badDry, after, plain, mirostatRuns,
    };
  } finally {
    await bridge.dispose();
  }
}

test('sampler controls run against the pinned GGUF in direct and worker mode', {
  skip: process.env.LLAMADART_BROWSER_SAMPLER_CONTROLS !== '1',
  timeout: 120_000,
}, async (t) => {
  const dist = path.resolve(process.env.BRIDGE_DIST_DIR || 'dist');
  const model = await resolvePinnedModel({
    modelPath: process.env.LLAMA_WEBGPU_SMOKE_MODEL_PATH || null,
    modelUrl: 'https://huggingface.co/aladar/llama-2-tiny-random-GGUF/resolve/main/llama-2-tiny-random.gguf',
    modelSha256: '81f226c62d28ed4a1a9b9fa080fcd9f0cc40e0f9d5680036583ff98fbcd035cb',
    modelCacheDir: DEFAULT_MODEL_CACHE,
  });
  const { chromium } = await import('playwright');
  await withTempDir('sampler-controls-', async (webRoot) => {
    for (const name of ['llama_webgpu_bridge.js', 'llama_webgpu_bridge_worker.js']) {
      await stageFile(path.join(dist, name), path.join(webRoot, name));
    }
    await stageFile(model, path.join(webRoot, 'tiny.gguf'));
    await fs.writeFile(path.join(webRoot, 'index.html'), '<!doctype html>');
    const browser = await chromium.launch();
    try {
      for (const [suffix, variant] of [
        ['', 'wasm32'], ['_mem64', 'wasm64'], ['_st', 'wasm32_st'], ['_mem64_st', 'wasm64_st'],
      ]) {
        const core = 'llama_webgpu_core' + suffix;
        for (const ext of ['js', 'wasm']) {
          await stageFile(path.join(dist, `${core}.${ext}`), path.join(webRoot, `${core}.${ext}`));
        }
        await withServer(webRoot, async (url) => {
          for (const worker of [false, true]) {
            const execution = worker ? 'worker' : 'main-thread';
            await t.test(`${variant} ${execution}`, async () => {
              const page = await browser.newPage();
              try {
                await page.goto(url);
                const result = await page.evaluate(generate, { core, worker });
                assert.equal(result.execution, execution);
                assert.equal(result.variant, variant.split('_')[0]);
                assert.ok(result.notes.includes(`core_pthreads:${suffix.endsWith('_st') ? 0 : 1}`));
                assert.ok(result.mirostat && result.dry && result.logitBias);
                assert.equal(result.biased, result.repeatedText, 'positive bias selects the repeated token');
                assert.equal(result.banned, result.otherText, 'negative infinity bans the repeated token');
                assert.equal(result.dried, result.otherText, 'DRY penalizes the prompt repetition');
                assert.equal(result.dryOptOut, result.repeatedText);
                assert.equal(result.withBreaker, result.repeatedText, 'sequence breaker cancels the repetition penalty');
                assert.match(result.badBias, /logitBias.*vocabulary/);
                assert.match(result.badDry, /dryMultiplier.*no finite candidate/);
                assert.equal(result.after, result.before);
                for (const run of result.mirostatRuns) {
                  assert.ok(run.text.length > 0);
                  assert.notEqual(run.text, result.plain);
                  assert.equal(run.replacedFilters, run.text);
                  assert.equal(run.grammar, 'yes');
                }
              } finally {
                await page.close();
              }
            });
          }
        }, { isolated: !suffix.endsWith('_st') });
      }
    } finally {
      await browser.close();
    }
  });
});
