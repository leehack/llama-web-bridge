#!/usr/bin/env node
// Browser smoke test for bridge state-persistence API wiring.
//
// Ported from state_persistence_browser_smoke.py with the same flags,
// environment variables, harness page and output.

import fsp from 'node:fs/promises';
import path from 'node:path';
import process from 'node:process';
import { gunzipSync } from 'node:zlib';

import {
  DEFAULT_MODEL_CACHE,
  copyBridgeArtifacts,
  copyMemory64Artifacts,
  copySingleThreadArtifacts,
  downloadToCache,
  ensure,
  env,
  expandHome,
  isDirectory,
  isFile,
  isPyInt,
  parseSmokeArgs,
  pyEquals,
  pyGet,
  pyJson,
  resolvePath,
  runMain,
  runPlaywright,
  validateHash,
  withServer,
  withTempDir,
  writeStdout,
} from './support.mjs';

const DESCRIPTION = `Browser smoke test for bridge state-persistence API wiring.

The default smoke stays lightweight by verifying API shape and clean pre-load
failures in Chromium. When a tiny GGUF model is supplied, the same harness also
loads the model in both direct and worker runtimes, verifies finite embeddings,
evaluates a prompt, saves a state snapshot as bytes, mutates the context, reloads
the snapshot, verifies restored token metadata, and checks that truncated and
corrupt snapshots reject without changing the restored state. It also checks
that tokenize, embed, scoreNextToken and completion prompts keep the text after
U+0000. CI supplies an
integrity-pinned tiny model so core API regressions are caught without large
downloads.`;

export const REQUIRED_METHODS = Object.freeze([
  'getStateIdentity',
  'stateSaveFile',
  'stateLoadFile',
  'stateSaveBytes',
  'stateLoadBytes',
]);
const MODES = Object.freeze(['direct runtime', 'worker runtime']);
const MODEL_FILENAME = 'state-smoke-model.gguf';
const LLAMA2_MODEL_SHA256 = '81f226c62d28ed4a1a9b9fa080fcd9f0cc40e0f9d5680036583ff98fbcd035cb';
const METADATA_FIXTURE = 'tokenizer_metadata.gguf';
const METADATA_FIXTURE_SHA256 = '6ad349a21a7bfec9807a230b97f25fb8f8edbaaa82f8e9cf4c13eaf9e472f79f';
// Inline the fixture so the release harness digest covers its bytes.
const METADATA_FIXTURE_GZIP_BASE64 = [
  'H4sIAAAAAAAA/+1UzXLTMBB2fhpSaJlCKdPyM5MDA6d6cuPCBHOhD8BwVhVrY3ssS0aRm4QTvARPwWvwIjwJciK1cuIfZsIN',
  'fzM7slbft7tar3119fljz3GcI2eDJ1trAAwEpi4WfhhJ8GUmYKj8B/qcUpzgoy0yw8ma9Er7P62YDEFG/kjyGFj0FcQoAYkJ',
  'lng0i5Z50Nd2QBdLCUxGnLkUr0AgxkWCRDJHkM4jytlAMX/+evPWlHkb1w2ChLoJJ0B3yjwrJ6+380N1MNTmWMp3GYsnx2aj',
  'i72c8vnk4bbzAShvT3t///je0Y94Rw5cTsypPzCn4+X4w6SiyLnPBayLHFhFNuGi5sZIrlI41Dc1AbvKeto62sxznvi8PKBq',
  'B1q78jinmiPwIu/TZUqxDyGnBESFHKrkUJS/KJdjQtBtBfdyghmLzTD5nElYSkSBBTLsK7+n7GmBA8kUCIlYYLHyah4VWFPK',
  '/Rj5PGOyr7tyUSDMAAiacbHAgliRTpQ9KxDvBjwETIohXzYyUXxjyMWwgqfgkihRA60Ud2HzqzxveHcoIiZoBRW2qN06qixQ',
  'D6xebvyq48RdQBSEsmtNYNloP9Yrz2SayfXPQCs72wr9VR0XFA1pRlpkJmJKY3ec953VpRp1N+vprupLQ0KvWho3SXuV0psm',
  'aX+znu9K/6pNnv4lnhX0s1ltl7xBlSjAEkoynlji60ox4QtmiY3Iznw9LOtULs7Sprz3rc23904t/ofzOtsXnrefvrGGPeO3',
  'aNGiRYsWLVq0aPHv8AdNEDG5gBMAAA==',
].join('');

export function tokenizerMetadataFixture() {
  return gunzipSync(Buffer.from(METADATA_FIXTURE_GZIP_BASE64, 'base64'));
}

export function renderHarness(
  modelFilename, memoryMode = 'wasm32', threading = 'pthreads', checkTokenizerMetadata = false, bridgeVersion = null,
) {
  const methodsJson = pyJson(REQUIRED_METHODS);
  const modelUrlJson = pyJson(modelFilename ? `/${modelFilename}` : null);
  const singleThread = threading === 'single';
  const isolationCheck = singleThread
    ? `    if (window.crossOriginIsolated !== false) {
      throw new Error('single-thread test page must not be cross-origin isolated');
    }
    if (typeof SharedArrayBuffer !== 'undefined') {
      throw new Error('single-thread test page must not expose SharedArrayBuffer');
    }`
    : `    if (!window.crossOriginIsolated) {
      throw new Error('test page is not cross-origin isolated');
    }`;
  const defaultMemoryOptions = memoryMode === 'wasm64' ? {
    preferMemory64: true,
    coreModuleUrlMem64: '/llama_webgpu_core_mem64.js',
    wasmUrlMem64: '/llama_webgpu_core_mem64.wasm',
  } : { preferMemory64: false };
  const memoryOptions = singleThread
    ? (memoryMode === 'wasm64' ? {
      preferMemory64: true,
      allowSingleThreadCore: true,
      coreModuleUrl: '/llama_webgpu_core_st.js',
      wasmUrl: '/llama_webgpu_core_st.wasm',
      coreModuleUrlMem64: '/llama_webgpu_core_mem64_st.js',
      wasmUrlMem64: '/llama_webgpu_core_mem64_st.wasm',
    } : {
      preferMemory64: false,
      allowSingleThreadCore: true,
      coreModuleUrl: '/llama_webgpu_core_st.js',
      wasmUrl: '/llama_webgpu_core_st.wasm',
    })
    : defaultMemoryOptions;
  return `
<!doctype html>
<meta charset="utf-8">
<title>llama-web-bridge state smoke</title>
<pre id="result">pending</pre>
<script type="module">
(async () => {
  const result = document.getElementById('result');
  const finish = (payload) => {
    result.textContent = JSON.stringify(payload);
    window.__smokeResult = payload;
  };
  const assert = (condition, message) => {
    if (!condition) {
      throw new Error(message);
    }
  };
  const arraysEqual = (left, right) => (
    Array.isArray(left) && Array.isArray(right)
      && left.length === right.length
      && left.every((value, index) => value === right[index])
  );
  const assertCompletionUsage = (usages, promptTokens, label) => {
    assert(usages.length === 1, \`\${label} reported usage \${usages.length} times\`);
    const [usage] = usages;
    assert(usage.promptTokens === promptTokens, \`\${label} reported \${usage.promptTokens} prompt tokens, expected \${promptTokens}\`);
    assert(
      Number.isInteger(usage.cachedPromptTokens) && usage.cachedPromptTokens >= 0 && usage.cachedPromptTokens < promptTokens,
      \`\${label} reported \${usage.cachedPromptTokens} cached prompt tokens\`,
    );
    assert(usage.completionTokens >= 0 && usage.completionTokens <= 1, \`\${label} reported \${usage.completionTokens} completion tokens\`);
    assert(
      usage.finishReason === (usage.completionTokens === 1 ? 'length' : 'stop'),
      \`\${label} finished with \${usage.finishReason} after \${usage.completionTokens} tokens\`,
    );
    assert(Number.isFinite(usage.durationMs) && usage.durationMs >= 0, \`\${label} reported duration \${usage.durationMs}\`);
    assert(
      usage.timeToFirstTokenMs === null
        || (usage.timeToFirstTokenMs >= 0 && usage.timeToFirstTokenMs <= usage.durationMs),
      \`\${label} reported time to first token \${usage.timeToFirstTokenMs}\`,
    );
  };
  try {
${isolationCheck}
    const module = await import('/llama_webgpu_bridge.js');
    const LlamaWebGpuBridge = module.LlamaWebGpuBridge || window.LlamaWebGpuBridge;
    if (typeof LlamaWebGpuBridge !== 'function') {
      throw new Error('LlamaWebGpuBridge export was not registered');
    }
    const expectedVersion = ${pyJson(bridgeVersion)};
    if (expectedVersion !== null) {
      assert(module.LlamaWebGpuBridge?.version === expectedVersion, 'ESM bridge version does not match the release tag');
      assert(window.LlamaWebGpuBridge === module.LlamaWebGpuBridge, 'window and ESM bridge constructors differ');
    }
    const methods = ${methodsJson};
    const modelUrl = ${modelUrlJson};
    const modeResults = [];

    const verifyPreloadStateApi = async (bridge, mode) => {
      const missing = methods.filter((name) => typeof bridge[name] !== 'function');
      assert(missing.length === 0, \`\${mode} missing public state methods: \${missing.join(', ')}\`);

      let identityRejected = false;
      try {
        await bridge.getStateIdentity();
      } catch (error) {
        identityRejected = String(error?.message ?? error).includes('No model loaded');
      }
      assert(identityRejected, \`\${mode} getStateIdentity did not reject cleanly before model load\`);

      let saveRejected = false;
      try {
        await bridge.stateSaveBytes([]);
      } catch (error) {
        saveRejected = String(error && error.message ? error.message : error).includes('No model loaded');
      }
      assert(saveRejected, \`\${mode} stateSaveBytes did not reject cleanly before model load\`);

      let loadRejected = false;
      try {
        await bridge.stateLoadBytes(new Uint8Array([0]), 1);
      } catch (error) {
        loadRejected = String(error && error.message ? error.message : error).includes('No model loaded');
      }
      assert(loadRejected, \`\${mode} stateLoadBytes did not reject cleanly before model load\`);
    };

    const verifyModelRoundTrip = async (bridge, mode) => {
      const progress = [];
      const singleWorker = ${pyJson(singleThread)} && mode === 'worker runtime';
      const modelOptions = {
        nCtx: 64,
        nThreads: 1,
        nGpuLayers: 0,
        nBatch: 32,
        nUbatch: 32,
        useCache: false,
      };
      if (singleWorker) {
        const workerBeforeRejection = bridge._workerProxy;
        let rejected;
        try {
          await bridge.loadModelFromUrl(modelUrl, { ...modelOptions, forceRemoteFetchBackend: true });
        } catch (error) {
          rejected = error;
        }
        assert(
          rejected instanceof module.SingleThreadCoreError
            && rejected.code === 'SINGLE_THREAD_CORE_UNSUPPORTED'
            && rejected.feature === 'remote_fetch_backend',
          'forced fetch did not reject with SingleThreadCoreError: ' + rejected,
        );
        assert(bridge._workerProxy === workerBeforeRejection, 'forced fetch rejection replaced the worker');
      }
      await bridge.loadModelFromUrl(modelUrl, {
        ...modelOptions,
        ...(singleWorker ? {} : { forceRemoteFetchBackend: false }),
        progressCallback: (event) => progress.push(event || {}),
      });

      const stateIdentity = await bridge.getStateIdentity();
      const { buildIdentity } = await bridge.preflightCore();
      assert(typeof buildIdentity === 'string' && buildIdentity.length > 0 && stateIdentity?.runtimeBuild === buildIdentity,
        \`\${mode} did not report matching build and state identities\`);
      assert(buildIdentity.split(';').includes('target=${memoryMode},${singleThread ? 'single' : 'threaded'}'),
        \`\${mode} build identity reported the wrong core variant\`);
      assert(stateIdentity.sessionFormatVersion > 0 && stateIdentity.contextSize === bridge.getContextSize(),
        \`\${mode} did not report the live context and session version\`);

      const metadata = bridge.getModelMetadata();
      if (${pyJson(checkTokenizerMetadata)}) {
        for (const [key, expected] of Object.entries({
          bos_token: '<s>', eos_token: '</s>', add_bos_token: 'true',
        })) {
          const actual = metadata['tokenizer.ggml.' + key];
          assert(actual === expected,
            \`\${mode} tokenizer.ggml.\${key} expected \${JSON.stringify(expected)}, got \${JSON.stringify(actual)}\`);
        }
      }
      assert(metadata['llamadart.webgpu.core_variant'] === ${pyJson(memoryMode)},
        \`\${mode} did not use the requested ${memoryMode} core\`);
      assert(metadata['llamadart.webgpu.execution'] === (mode === 'worker runtime' ? 'worker' : 'main-thread'),
        \`\${mode} silently changed execution path\`);
      if (${pyJson(singleThread)}) {
        assert(metadata['llamadart.webgpu.n_threads'] === '1',
          \`\${mode} single-thread load reported n_threads=\${metadata['llamadart.webgpu.n_threads']}\`);
        const notes = String(metadata['llamadart.webgpu.runtime_notes'] || '').split(';');
        assert(notes.includes('core_pthreads:0'),
          \`\${mode} single-thread load missing core_pthreads:0 note: \${metadata['llamadart.webgpu.runtime_notes']}\`);
        assert(notes.includes('threads_capped_no_coi'),
          \`\${mode} single-thread load missing threads_capped_no_coi note: \${metadata['llamadart.webgpu.runtime_notes']}\`);
        assert(notes.includes('core_single_thread'), 'single-thread load missing core_single_thread');
        assert(notes.includes('model_fetch_backend_requires_pthreads') === singleWorker,
          'single-thread load reported an unexpected fetch fallback note');
        assert(metadata['llamadart.webgpu.model_source'] === 'network', 'single-thread load did not stream into staging');
      }

      const prompt = 'Hello';
      const mutationPrompt = 'Completely different prompt';
      const tokens = await bridge.tokenize(prompt, true);
      assert(Array.isArray(tokens) && tokens.length > 0, \`\${mode} tokenization returned no tokens\`);
      if (mode === 'direct runtime') {
        assert(bridge._runtime?._core?.llamadartHeapCcall === true,
          \`\${mode} core did not enable llamadartHeapCcall\`);
      }
      const oversizedTokens = await bridge.tokenize('a'.repeat(1_100_000), false);
      assert(Array.isArray(oversizedTokens) && oversizedTokens.length > 0,
        \`\${mode} oversized tokenization returned no tokens\`);
      assert(arraysEqual(await bridge.tokenize(prompt, true), tokens),
        \`\${mode} tokenization changed after oversized input\`);

      const embedding = await bridge.embed(prompt);
      assert(Array.isArray(embedding) && embedding.length > 0, \`\${mode} embedding returned no components\`);
      assert(embedding.every(Number.isFinite), \`\${mode} embedding returned non-finite components\`);
      assert(embedding.some((value) => value !== 0), \`\${mode} embedding was rounded entirely to zero\`);

      const embeddingBatch = await bridge.embedBatch([prompt, mutationPrompt]);
      assert(Array.isArray(embeddingBatch) && embeddingBatch.length === 2, \`\${mode} embedding batch shape was invalid\`);
      assert(embeddingBatch.every((values) => (
        Array.isArray(values)
          && values.length === embedding.length
          && values.every(Number.isFinite)
      )), \`\${mode} embedding batch contained invalid vectors\`);
      assert(arraysEqual(embeddingBatch[0], embedding), \`\${mode} batch embedding differed from the single embedding\`);

      const usages = [];
      const firstText = await bridge.createCompletion(prompt, {
        nPredict: 1,
        temp: 0,
        topK: 1,
        topP: 1,
        seed: 1,
        tokenEventEncoding: 'text',
        onUsage: (usage) => usages.push(usage),
      });
      assert(typeof firstText === 'string', \`\${mode} initial completion did not return text\`);
      assertCompletionUsage(usages, tokens.length, \`\${mode} initial completion\`);
      const initialUsage = usages[0];

      const snapshot = await bridge.stateSaveBytes(tokens);
      assert(snapshot instanceof Uint8Array, \`\${mode} stateSaveBytes did not return Uint8Array\`);
      assert(snapshot.byteLength > 0, \`\${mode} stateSaveBytes returned empty snapshot\`);

      await bridge.createCompletion(mutationPrompt, {
        nPredict: 1,
        temp: 0,
        topK: 1,
        topP: 1,
        seed: 2,
        tokenEventEncoding: 'text',
      });
      const mutationTokens = await bridge.tokenize(mutationPrompt, true);
      const mutatedSnapshot = await bridge.stateSaveBytes(mutationTokens);

      let restored;
      let detachedAfterLoadTransfer = null;
      if (mode === 'worker runtime' && bridge._workerProxy && typeof bridge._callWorker === 'function') {
        const transferableBytes = snapshot.slice();
        restored = await bridge._callWorker(
          'stateLoadBytes',
          [transferableBytes, bridge.getContextSize()],
          null,
          [transferableBytes.buffer],
        );
        detachedAfterLoadTransfer = transferableBytes.buffer.byteLength === 0;
      } else {
        restored = await bridge.stateLoadBytes(snapshot.slice(), bridge.getContextSize());
      }

      assert(restored && arraysEqual(restored.tokens, tokens), \`\${mode} restored tokens did not match saved prompt tokens\`);

      const rejectsCleanly = async (label, operation, expected) => {
        let message = null;
        try {
          await operation();
        } catch (error) {
          message = String(error && error.message ? error.message : error);
        }
        assert(
          message !== null && [expected].flat().every((text) => message.includes(text)),
          \`\${mode} \${label} did not reject cleanly: \${message}\`,
        );
      };

      // A truncated or corrupt snapshot must reject without aborting the core
      // and keep the restored state, which the completion below then reuses.
      // The corrupt snapshots come from the mutated state, so a load that is
      // applied even in part changes the restored state.
      const workerBeforeCorruptSnapshots = bridge._workerProxy;
      const stateBeforeCorruptSnapshots = [...await bridge.stateSaveBytes(tokens)];
      const source = mutatedSnapshot;
      const prefixLengths = new Set([source.byteLength - 1]);
      for (let length = 1; length <= Math.min(512, source.byteLength - 1); length += 1) prefixLengths.add(length);
      for (let part = 1; part < 64; part += 1) prefixLengths.add(Math.floor((source.byteLength * part) / 64));
      const corruptSnapshots = [...prefixLengths]
        .filter((length) => length > 0)
        .sort((a, b) => a - b)
        .map((length) => [\`\${length}-byte prefix of a \${source.byteLength}-byte snapshot\`, source.slice(0, length)]);
      const withTrailingByte = new Uint8Array(source.byteLength + 1);
      withTrailingByte.set(source);
      const withUint32 = (offset, value) => {
        const copy = source.slice();
        new DataView(copy.buffer).setUint32(offset, value, true);
        return copy;
      };
      // Session layout: magic, version, token count, tokens, then the
      // architecture name's length and bytes.
      const archOffset = 12 + 4 * mutationTokens.length;
      corruptSnapshots.push(
        ['snapshot with a trailing byte', withTrailingByte],
        ['snapshot with a wrong magic', withUint32(0, 0), 'is not a llama.cpp session'],
        ['snapshot with a huge token count', withUint32(8, 0xffffffff), 'more than tokenCapacity'],
        // Rejected before llama.cpp allocates the name, which can exhaust the heap.
        ['snapshot with a huge architecture name', withUint32(archOffset, 0xffffffff), 'ends inside its token list or model architecture'],
        ['snapshot from another architecture', withUint32(archOffset + 4, 0x6f6f6f6f), 'wrong model arch'],
      );
      for (const [label, bytes, reason = []] of corruptSnapshots) {
        await rejectsCleanly(
          \`stateLoadBytes of a \${label}\`,
          () => bridge.stateLoadBytes(bytes, bridge.getContextSize()),
          ['The current context state was kept', reason].flat(),
        );
        assert(
          arraysEqual([...await bridge.stateSaveBytes(tokens)], stateBeforeCorruptSnapshots),
          \`\${mode} stateLoadBytes of a \${label} changed the context state\`,
        );
      }
      assert(bridge._workerProxy === workerBeforeCorruptSnapshots, \`\${mode} corrupt state snapshot replaced the runtime\`);

      // The core's copies of the snapshot and of the current state are
      // optional. Without them (bit 1 and bit 2 of the test hook), or without
      // heap room for them and their restore (bit 4), a snapshot still loads
      // and a rejected one still rejects: the current state is kept while its
      // copy exists and cleared, as before, when it does not.
      let allocationFallbacks = null;
      if (mode === 'direct runtime') {
        const core = bridge._runtime && bridge._runtime._core;
        assert(core && typeof core.ccall === 'function', \`\${mode} core is not reachable for the allocation test hook\`);
        const failAllocations = (failures) => core.ccall('llamadart_webgpu_test_state_load_failures', null, ['number'], [failures]);
        const truncated = source.slice(0, source.byteLength - 1);
        allocationFallbacks = 0;
        try {
          for (const [failures, keepsState] of [[1, false], [2, false], [3, false], [4, false]]) {
            failAllocations(failures);
            const label = \`without allocations \${failures}\`;
            const reloaded = await bridge.stateLoadBytes(snapshot.slice(), bridge.getContextSize());
            assert(arraysEqual(reloaded.tokens, tokens), \`\${mode} snapshot did not load \${label}\`);
            assert(
              arraysEqual([...await bridge.stateSaveBytes(tokens)], stateBeforeCorruptSnapshots),
              \`\${mode} snapshot loaded \${label} did not restore the saved state\`,
            );
            await rejectsCleanly(
              \`stateLoadBytes of a snapshot with a wrong magic \${label}\`,
              () => bridge.stateLoadBytes(withUint32(0, 0), bridge.getContextSize()),
              'The current context state was kept',
            );
            await rejectsCleanly(
              \`stateLoadBytes of a truncated snapshot \${label}\`,
              () => bridge.stateLoadBytes(truncated, bridge.getContextSize()),
              keepsState ? 'The current context state was kept' : 'The current context state could not be kept',
            );
            assert(
              arraysEqual([...await bridge.stateSaveBytes(tokens)], stateBeforeCorruptSnapshots) === keepsState,
              \`\${mode} truncated snapshot \${label} \${keepsState ? 'changed' : 'did not clear'} the context state\`,
            );
            allocationFallbacks += 1;
          }
        } finally {
          failAllocations(0);
        }
        await bridge.stateLoadBytes(snapshot.slice(), bridge.getContextSize());
        assert(
          arraysEqual([...await bridge.stateSaveBytes(tokens)], stateBeforeCorruptSnapshots),
          \`\${mode} snapshot did not reload after the allocation fallbacks\`,
        );
      }

      usages.length = 0;
      const afterRestoreText = await bridge.createCompletion(prompt, {
        nPredict: 1,
        temp: 0,
        topK: 1,
        topP: 1,
        seed: 3,
        tokenEventEncoding: 'text',
        onUsage: (usage) => usages.push(usage),
      });
      assert(typeof afterRestoreText === 'string', \`\${mode} completion after state restore did not return text\`);
      assertCompletionUsage(usages, tokens.length, \`\${mode} completion after state restore\`);
      assert(
        usages[0].cachedPromptTokens === tokens.length - 1,
        \`\${mode} completion after state restore reused \${usages[0].cachedPromptTokens} of \${tokens.length} prompt tokens\`,
      );
      const restoredUsage = usages[0];

      // A path the core cannot open must reject without aborting the core.
      const workerBeforeMissingFile = bridge._workerProxy;
      const cannotOpen = 'Cannot open state file';
      await rejectsCleanly('stateLoadFile of a missing file', () => bridge.stateLoadFile('/missing-state.bin', tokens.length), cannotOpen);
      await rejectsCleanly('stateLoadFile of a directory', () => bridge.stateLoadFile('/', tokens.length), cannotOpen);
      await rejectsCleanly('stateSaveFile into a missing directory', () => bridge.stateSaveFile('/missing-dir/state.bin', tokens), cannotOpen);
      assert(bridge._workerProxy === workerBeforeMissingFile, \`\${mode} missing state file replaced the runtime\`);

      // A repeated prompt keeps all but its last token.
      const longPrompt = 'The quick brown fox jumps over the lazy dog';
      const longTokens = await bridge.tokenize(longPrompt, true);
      const longOptions = {
        nPredict: 1,
        temp: 0,
        topK: 1,
        topP: 1,
        seed: 5,
        tokenEventEncoding: 'text',
        onUsage: (usage) => usages.push(usage),
      };
      usages.length = 0;
      await bridge.createCompletion(longPrompt, longOptions);
      await bridge.createCompletion(longPrompt, longOptions);
      assert(usages.length === 2, \`\${mode} repeated prompt reported usage \${usages.length} times\`);
      assert(
        usages.every((usage) => usage.promptTokens === longTokens.length),
        \`\${mode} repeated prompt reported \${usages.map((usage) => usage.promptTokens)} prompt tokens, expected \${longTokens.length}\`,
      );
      assert(
        longTokens.length > 2 && usages[1].cachedPromptTokens === longTokens.length - 1,
        \`\${mode} repeated prompt reused \${usages[1].cachedPromptTokens} of \${longTokens.length} prompt tokens\`,
      );
      const repeatedUsage = usages[1];

      // Stop sequences abort the signal mid-generation: the direct runtime
      // resolves with the partial text, worker mode rejects, and both report
      // the cancelled generation's usage.
      usages.length = 0;
      const abortController = new AbortController();
      let abortOutcome;
      try {
        await bridge.createCompletion(prompt, {
          nPredict: 128,
          temp: 0,
          topK: 1,
          topP: 1,
          seed: 4,
          tokenEventEncoding: 'text',
          signal: abortController.signal,
          onToken: () => abortController.abort(),
          onUsage: (usage) => usages.push(usage),
        });
        abortOutcome = 'resolved';
      } catch (error) {
        abortOutcome = error?.name === 'AbortError' ? 'rejected' : \`failed: \${error}\`;
      }
      assert(
        abortOutcome === (mode === 'worker runtime' ? 'rejected' : 'resolved'),
        \`\${mode} aborted completion \${abortOutcome}\`,
      );
      assert(usages.length === 1, \`\${mode} aborted completion reported usage \${usages.length} times\`);
      assert(usages[0].finishReason === 'cancelled', \`\${mode} aborted completion finished with \${usages[0].finishReason}\`);
      assert(
        usages[0].completionTokens >= 1 && usages[0].completionTokens < 128,
        \`\${mode} aborted completion reported \${usages[0].completionTokens} completion tokens\`,
      );
      const abortedUsage = usages[0];

      // A second load replaces the model in place. WASMFS analyzePath('/models')
      // used to throw a bare "FS error" here, which restarted the worker.
      const workerBeforeReload = bridge._workerProxy;
      await bridge.loadModelFromUrl(modelUrl, {
        nCtx: 64,
        nThreads: 1,
        nGpuLayers: 0,
        nBatch: 32,
        nUbatch: 32,
        useCache: false,
        forceRemoteFetchBackend: false,
      });
      assert(bridge._workerProxy === workerBeforeReload, \`\${mode} model reload replaced the runtime\`);
      assert(JSON.stringify(await bridge.getStateIdentity()) === JSON.stringify(stateIdentity),
        \`\${mode} state identity changed after model reload\`);
      const reloadedTokens = await bridge.tokenize(prompt, true);
      assert(arraysEqual(reloadedTokens, tokens), \`\${mode} tokenization changed after model reload\`);

      // Text after U+0000 reaches the core, not just the C string before it.
      const nulText = 'ab\\u0000cd';
      const nulTokens = await bridge.tokenize(nulText, false);
      const nulPrefixTokens = await bridge.tokenize('ab', false);
      assert(nulTokens.length > nulPrefixTokens.length,
        \`\${mode} tokenize dropped the text after U+0000: \${JSON.stringify(nulTokens)}\`);
      const nulPromptTokens = await bridge.tokenize(nulText, true);
      assert(!arraysEqual(await bridge.embed(nulText), await bridge.embed('ab')),
        \`\${mode} embed dropped the text after U+0000\`);
      const nulScores = await bridge.scoreNextToken(nulText, { topK: 1 });
      assert(nulScores.promptTokens === nulPromptTokens.length,
        \`\${mode} scoreNextToken read \${nulScores.promptTokens} of \${nulPromptTokens.length} prompt tokens\`);
      const nulUsages = [];
      await bridge.createCompletion(nulText, {
        nPredict: 1,
        temp: 0,
        topK: 1,
        topP: 1,
        seed: 1,
        tokenEventEncoding: 'text',
        onUsage: (usage) => nulUsages.push(usage),
      });
      assert(nulUsages[0]?.promptTokens === nulPromptTokens.length,
        \`\${mode} completion read \${nulUsages[0]?.promptTokens} of \${nulPromptTokens.length} prompt tokens\`);

      const workerSaveSnapshotReturned = mode === 'worker runtime'
        ? snapshot instanceof Uint8Array && snapshot.byteLength > 0
        : null;
      return {
        progressEvents: progress.length,
        stateIdentity,
        embedding,
        embeddingComponents: embedding.length,
        embeddingBatchSize: embeddingBatch.length,
        savedBytes: snapshot.byteLength,
        oversizedTokenCount: oversizedTokens.length,
        restoredTokens: restored.tokens.length,
        rejectedSnapshots: corruptSnapshots.length,
        allocationFallbacks,
        initialUsage,
        restoredUsage,
        repeatedUsage,
        abortOutcome,
        abortedUsage,
        detachedAfterLoadTransfer,
        workerSaveSnapshotReturned,
      };
    };

    const verifyIgnoreEos = async (bridge, mode) => {
      const options = { nPredict: 3, temp: 0, topK: 1, penalty: 1, seed: 1 };
      assert(await bridge.createCompletion('a', options) === '', mode + ' did not stop at EOS');
      const continued = await bridge.createCompletion('a', { ...options, ignoreEos: true });
      assert(continued === 'aaa', mode + ' did not suppress both EOS and EOT: ' + JSON.stringify(continued));
      assert((await bridge.getCompletionCapabilities()).ignoreEos === true, mode + ' lacked ignoreEos capability');
      assert(await bridge.createCompletion('a', options) === '', mode + ' kept suppressing EOG after opt-in');
    };

    const verifyUniqueTokenizerMetadata = (bridge) => {
      const core = bridge._runtime?._core;
      assert(core && typeof core.ccall === 'function', 'direct core unavailable for raw metadata check');
      const raw = core.ccall('llamadart_webgpu_model_meta_json', 'string', [], []);
      const metadata = JSON.parse(raw);
      for (const [key, expected] of Object.entries({
        bos_token: '<fixture-bos>', eos_token: '<fixture-\\u000beos>', add_bos_token: 'false',
      })) {
        const fullKey = 'tokenizer.ggml.' + key;
        // JSON.parse keeps the last value when a key is repeated.
        const occurrences = raw.split(JSON.stringify(fullKey) + ':').length - 1;
        assert(occurrences === 1, \`raw metadata contains \${occurrences} occurrences of \${fullKey}\`);
        assert(metadata[fullKey] === expected, \`unexpected fixture metadata for \${fullKey}\`);
      }
    };

    const verifyBridgeStateApi = async (bridge, mode) => {
      try {
        await verifyPreloadStateApi(bridge, mode);
        const modeResult = { mode, preload: true };
        if (modelUrl) {
          Object.assign(modeResult, await verifyModelRoundTrip(bridge, mode));
          if (${pyJson(checkTokenizerMetadata)}) {
            await bridge.loadModelFromUrl('/${METADATA_FIXTURE}', {
              nCtx: 64, nThreads: 1, nGpuLayers: 0, useCache: false, forceRemoteFetchBackend: false,
            });
            if (mode === 'direct runtime') verifyUniqueTokenizerMetadata(bridge);
            await verifyIgnoreEos(bridge, mode);
            const metadata = bridge.getModelMetadata();
            assert(metadata['llamadart.webgpu.execution'] === (mode === 'worker runtime' ? 'worker' : 'main-thread'),
              mode + ' changed execution path for the ignoreEos fixture');
            assert(metadata['llamadart.webgpu.core_variant'] === ${pyJson(memoryMode)},
              mode + ' changed core variant for the ignoreEos fixture');
          }
        }
        modeResults.push(modeResult);
      } finally {
        await bridge.dispose();
      }
    };

    if (${pyJson(singleThread)}) {
      const defaultMemoryOptions = ${pyJson(defaultMemoryOptions)};
      for (const [disableWorker, label] of [[true, 'direct runtime'], [false, 'worker runtime']]) {
        const defaultBridge = new LlamaWebGpuBridge({ ...defaultMemoryOptions, disableWorker });
        let rejectedCode = null;
        try {
          await defaultBridge.loadModelFromUrl(modelUrl || '/missing.gguf', {
            nCtx: 64,
            nThreads: 1,
            nGpuLayers: 0,
          });
        } catch (error) {
          rejectedCode = error && error.code ? error.code : String(error && error.message ? error.message : error);
        } finally {
          await defaultBridge.dispose();
        }
        assert(
          rejectedCode === 'CROSS_ORIGIN_ISOLATION_REQUIRED',
          \`\${label} default threaded core did not reject with CROSS_ORIGIN_ISOLATION_REQUIRED: \${rejectedCode}\`,
        );
      }
    }

    const memoryOptions = ${pyJson(memoryOptions)};
    await verifyBridgeStateApi(new LlamaWebGpuBridge({ ...memoryOptions, disableWorker: true }), 'direct runtime');
    await verifyBridgeStateApi(new LlamaWebGpuBridge({
      ...memoryOptions,
      disableWorker: false,
      ...(${pyJson(singleThread)} ? { allowAutoRemoteFetchBackend: true } : {}),
    }), 'worker runtime');

    if (modelUrl) {
      const direct = modeResults.find((entry) => entry.mode === 'direct runtime');
      const worker = modeResults.find((entry) => entry.mode === 'worker runtime');
      assert(direct && worker && arraysEqual(direct.embedding, worker.embedding), 'direct and worker embeddings differed');
      assert(JSON.stringify(direct.stateIdentity) === JSON.stringify(worker.stateIdentity),
        'direct and worker state identities differed');
      delete direct.embedding;
      delete worker.embedding;
      assert(worker && worker.detachedAfterLoadTransfer === true, 'worker stateLoadBytes transfer did not detach transferred buffer');
      assert(worker && worker.workerSaveSnapshotReturned === true, 'worker stateSaveBytes did not return a byte snapshot');
    }

    finish({ ok: true, methods, modes: ['direct runtime', 'worker runtime'], modelBacked: Boolean(modelUrl), modeResults });
  } catch (error) {
    finish({ ok: false, error: String(error && error.stack ? error.stack : error) });
  }
})();
</script>
`;
}

export function parseArgs(argv) {
  return parseSmokeArgs(argv, {
    prog: 'state_persistence.mjs',
    description: DESCRIPTION,
    options: [
      {
        flag: '--dist-dir',
        type: 'path',
        default: () => env.path('BRIDGE_DIST_DIR', 'dist'),
        help: 'Directory containing built bridge artifacts.',
      },
      {
        flag: '--bridge-version',
        type: 'string',
        default: () => env.string('BRIDGE_EXPECTED_VERSION', null),
        help: 'Expected JavaScript release tag, checked before constructing a bridge.',
      },
      {
        flag: '--memory-mode',
        type: 'string',
        default: () => 'wasm32',
        choices: ['wasm32', 'wasm64'],
        help: 'Core memory mode to test; wasm64 requires the memory64 artifacts.',
      },
      {
        flag: '--threading',
        type: 'string',
        default: () => 'pthreads',
        choices: ['pthreads', 'single'],
        help: 'Core threading mode to test; single serves without COOP/COEP and tests the _st cores.',
      },
      {
        flag: '--timeout-ms',
        type: 'int',
        default: () => env.int('LLAMA_WEBGPU_SMOKE_TIMEOUT_MS', '120000'),
        help: 'Browser operation timeout in milliseconds.',
      },
      {
        flag: '--model-url',
        type: 'string',
        default: () => env.string('LLAMA_WEBGPU_SMOKE_MODEL_URL'),
        help: 'Optional tiny GGUF URL for model-backed state round-trip smoke.',
      },
      {
        flag: '--model-path',
        type: 'path',
        default: () => env.optionalPath('LLAMA_WEBGPU_SMOKE_MODEL_PATH'),
        help: 'Optional local tiny GGUF path for model-backed state round-trip smoke.',
      },
      {
        flag: '--model-sha256',
        type: 'string',
        default: () => env.string('LLAMA_WEBGPU_SMOKE_MODEL_SHA256'),
        help: 'Expected SHA-256 for the optional smoke model.',
      },
      {
        flag: '--model-cache-dir',
        type: 'path',
        default: () => env.path('LLAMA_WEBGPU_SMOKE_MODEL_CACHE', DEFAULT_MODEL_CACHE),
        help: 'Cache directory used when --model-url is supplied.',
      },
      {
        flag: '--artifacts-dir',
        type: 'path',
        default: () => env.optionalPath('LLAMA_WEBGPU_SMOKE_ARTIFACTS_DIR'),
        help: 'Directory for JSON/console/screenshot diagnostics.',
      },
    ],
  });
}

// The model is optional here: without one the smoke checks the API only. Unlike
// the other smokes, --model-path is not `~`-expanded (as in the Python smoke).
async function resolveModel(args) {
  if (args.modelPath !== null) {
    const modelPath = resolvePath(args.modelPath);
    ensure(isFile(modelPath), `model path does not exist: ${modelPath}`);
    await validateHash(modelPath, args.modelSha256);
    return modelPath;
  }
  if (args.modelUrl) {
    return downloadToCache(args.modelUrl, resolvePath(expandHome(args.modelCacheDir)), args.modelSha256);
  }
  return null;
}

// Checks that run after the payload is printed.
export function checkPayload(payload, modelBacked) {
  ensure(pyEquals(pyGet(payload, 'methods'), REQUIRED_METHODS), 'smoke methods payload mismatch');
  ensure(pyEquals(pyGet(payload, 'modes'), MODES), 'smoke modes payload mismatch');
  if (!modelBacked) return;
  ensure(pyGet(payload, 'modelBacked') === true, 'model-backed smoke did not run');
  const modeResults = pyGet(payload, 'modeResults');
  ensure(Array.isArray(modeResults) && modeResults.length === 2, 'model-backed mode results missing');
  // isinstance(value, int) accepts a bool, as the Python checks did.
  const positiveInt = (value) => (typeof value === 'boolean' || isPyInt(value)) && Number(value) > 0;
  for (const entry of modeResults) {
    ensure(positiveInt(pyGet(entry, 'embeddingComponents')), 'embedding vector was empty');
    ensure(pyEquals(pyGet(entry, 'embeddingBatchSize'), 2), 'embedding batch result was incomplete');
    ensure(positiveInt(pyGet(entry, 'savedBytes')), 'state snapshot was empty');
    ensure(positiveInt(pyGet(entry, 'oversizedTokenCount')), 'oversized tokenize was not checked');
    ensure(positiveInt(pyGet(entry, 'restoredTokens')), 'restored token metadata missing');
    ensure(positiveInt(pyGet(entry, 'rejectedSnapshots')), 'corrupt state snapshots were not checked');
    ensure(
      pyGet(entry, 'allocationFallbacks') === (pyGet(entry, 'mode') === 'direct runtime' ? 4 : null),
      'state load allocation fallbacks were not checked',
    );
  }
}

export async function main(argv = process.argv.slice(2)) {
  const args = parseArgs(argv);
  const distDir = resolvePath(args.distDir);
  ensure(isDirectory(distDir), `dist directory does not exist: ${distDir}`);
  const artifactsDir = args.artifactsDir !== null ? resolvePath(args.artifactsDir) : null;

  const singleThread = args.threading === 'single';
  const modelPath = await resolveModel(args);
  const checkTokenizerMetadata = modelPath !== null && args.modelSha256?.toLowerCase() === LLAMA2_MODEL_SHA256;
  const payload = await withTempDir('llama-web-bridge-smoke-', async (webRoot) => {
    await copyBridgeArtifacts(distDir, webRoot);
    if (args.memoryMode === 'wasm64') await copyMemory64Artifacts(distDir, webRoot);
    if (singleThread) await copySingleThreadArtifacts(distDir, webRoot, { memory64: args.memoryMode === 'wasm64' });
    let modelFilename = null;
    if (modelPath !== null) {
      await fsp.copyFile(modelPath, path.join(webRoot, MODEL_FILENAME));
      modelFilename = MODEL_FILENAME;
    }
    if (checkTokenizerMetadata) {
      const fixturePath = path.join(webRoot, METADATA_FIXTURE);
      await fsp.writeFile(fixturePath, tokenizerMetadataFixture());
      await validateHash(fixturePath, METADATA_FIXTURE_SHA256);
    }
    const harness = renderHarness(
      modelFilename, args.memoryMode, args.threading, checkTokenizerMetadata, args.bridgeVersion,
    );
    await fsp.writeFile(path.join(webRoot, 'index.html'), harness, 'utf8');
    if (artifactsDir !== null) {
      await fsp.mkdir(artifactsDir, { recursive: true });
      await fsp.copyFile(path.join(webRoot, 'index.html'), path.join(artifactsDir, 'index.html'));
    }
    return withServer(webRoot, (url) => runPlaywright(url, args.timeoutMs, artifactsDir), { isolated: !singleThread });
  });

  writeStdout(`${pyJson(payload, { indent: 2, sortKeys: true })}\n`);
  if (payload.ok !== true) return 1;
  checkPayload(payload, modelPath !== null);
  return 0;
}

if (import.meta.main) {
  await runMain('state persistence', main);
}
