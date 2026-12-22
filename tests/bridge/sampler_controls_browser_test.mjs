import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { test } from 'node:test';

import { tokenizerMetadataFixture } from '../../scripts/smoke/state_persistence.mjs';
import { DEFAULT_MODEL_CACHE, resolvePinnedModel, stageFile, withServer, withTempDir } from '../../scripts/smoke/support.mjs';
import { byteBpeFixture, spmWithoutLinefeedFixture, ugmDryFixture, ungatedArwkvFixture } from './tokenizer_exception_fixture.mjs';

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
    await bridge.loadModelFromUrl('/tokenizer_metadata.gguf', {
      nCtx: 64, nThreads: 1, nGpuLayers: 0, useCache: false, forceRemoteFetchBackend: false,
    });
    const tinyOptions = { temp: 0, nPredict: 1, ignoreEos: true, dryMultiplier: 0.8 };
    const validDry = await bridge.createCompletion('a', { ...tinyOptions, drySequenceBreakers: ['a'] });
    // The SPM vocabulary has 'a' but no byte fallback for '!', so DRY's
    // overlap scan throws when it tries to tokenize the tail of this breaker.
    const badDryInit = await errorOf(bridge.createCompletion('a', { ...tinyOptions, drySequenceBreakers: ['a!'] }));
    const afterDryInit = await bridge.createCompletion('a', tinyOptions).catch((error) => error.message);
    await bridge.loadModelFromUrl('/bpe.gguf', {
      nCtx: 128, nThreads: 1, nGpuLayers: 0, useCache: false, forceRemoteFetchBackend: false,
    });
    // DRY tokenizes each tail of a breaker, and a tail can start inside a
    // multi-byte character, which the byte-level BPE tokenizer rejects.
    const bpeOptions = { temp: 0, nPredict: 1, ignoreEos: true, dryMultiplier: 0.8 };
    const bpeDryInit = await errorOf(bridge.createCompletion('hello', { ...bpeOptions, drySequenceBreakers: ['é'] }));
    const afterBpeDryInit = await bridge.createCompletion('hello', bpeOptions).then(() => 'ok', (error) => error.message);
    const fixtureOptions = {
      nCtx: 64, nThreads: 1, nGpuLayers: 0, useCache: false, forceRemoteFetchBackend: false,
    };
    await bridge.loadModelFromUrl('/byte-bpe.gguf', fixtureOptions);
    const byteBpeIds = await bridge.tokenize('ac', false);
    const byteBpeText = await bridge.detokenize([7]);
    await bridge.loadModelFromUrl('/spm-no-linefeed.gguf', fixtureOptions);
    const spmIds = await bridge.tokenize('a', false);
    const spmText = await bridge.detokenize(spmIds);
    await bridge.loadModelFromUrl('/ugm.gguf', fixtureOptions);
    const ugmDry = await bridge.createCompletion('a', {
      ...tinyOptions, drySequenceBreakers: ['é'], logitBias: { 4: 10 },
    });
    await bridge.loadModelFromUrl('/arwkv-ungated.gguf', fixtureOptions);
    const arwkvIds = await bridge.tokenize('a', false);
    return {
      mirostat, dry, logitBias, execution, variant, notes, repeatedText, otherText, before, biased, banned,
      dried, dryOptOut, withBreaker, badBias, badDry, after, plain, mirostatRuns,
      validDry, badDryInit, afterDryInit, bpeDryInit, afterBpeDryInit,
      byteBpeIds, byteBpeText, spmIds, spmText, ugmDry, arwkvIds,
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
  const bpeModel = await resolvePinnedModel({
    modelPath: process.env.LLAMA_WEBGPU_SMOKE_BPE_MODEL_PATH || null,
    modelUrl: 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf',
    modelSha256: '5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83',
    modelCacheDir: DEFAULT_MODEL_CACHE,
  });
  const { chromium } = await import('playwright');
  await withTempDir('sampler-controls-', async (webRoot) => {
    for (const name of ['llama_webgpu_bridge.js', 'llama_webgpu_bridge_worker.js']) {
      await stageFile(path.join(dist, name), path.join(webRoot, name));
    }
    await stageFile(model, path.join(webRoot, 'tiny.gguf'));
    await stageFile(bpeModel, path.join(webRoot, 'bpe.gguf'));
    await fs.writeFile(path.join(webRoot, 'tokenizer_metadata.gguf'), tokenizerMetadataFixture());
    await fs.writeFile(path.join(webRoot, 'byte-bpe.gguf'), byteBpeFixture());
    await fs.writeFile(path.join(webRoot, 'spm-no-linefeed.gguf'), spmWithoutLinefeedFixture());
    await fs.writeFile(path.join(webRoot, 'ugm.gguf'), ugmDryFixture());
    await fs.writeFile(path.join(webRoot, 'arwkv-ungated.gguf'), ungatedArwkvFixture());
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
                assert.equal(result.validDry, 'a');
                assert.match(result.badDryInit, /Failed to initialize DRY sampler/);
                assert.equal(result.afterDryInit, 'a');
                assert.equal(result.bpeDryInit, null);
                assert.equal(result.afterBpeDryInit, 'ok');
                assert.deepEqual(result.byteBpeIds, [4, 6]);
                assert.equal(result.byteBpeText, '[UNK_BYTE_0xf09f9982🙂]');
                assert.deepEqual(result.spmIds, [3, 4]);
                assert.equal(result.spmText, ' a');
                assert.equal(result.ugmDry, 'a');
                assert.deepEqual(result.arwkvIds, [3, 4]);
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
