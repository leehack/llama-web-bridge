// Tests of scripts/release/manifest.mjs, one test per test method of
// scripts/generate_release_manifest_test.py, with the same names and
// assertions.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';

import { ContractError } from '../../scripts/release/contract.mjs';
import { parseArguments } from '../../scripts/release/cli.mjs';
import { ARTIFACTS, MAX_NPM_CDN_FILE_BYTES, OPTIONS, generate, renderManifestFiles } from '../../scripts/release/manifest.mjs';
import { pyJsonDumps, pyJsonLoads } from '../../scripts/release/json.mjs';
import { SD_MANIFEST_ARGS, artifactBytes, coreWasm } from './core_wasm_fixture.mjs';
import * as V0_1_53 from './manifest_v0_1_53_fixture.mjs';
import { loadCandidate } from './publication_fixtures.mjs';

// The capabilities of every published schema-v2 manifest before the image
// core, which a candidate must keep claiming.
const PUBLISHED_CAPABILITIES = {
  wasm32: true,
  memory64: true,
  state_persistence: { direct: true, worker: true },
  multimodal: { direct: true, worker: true },
  speech_to_text: {
    advertised: true,
    direct: true,
    worker: true,
    wasm32: true,
    memory64: true,
  },
  text_to_speech: {
    advertised: true,
    direct: true,
    worker: true,
    wasm32: false,
    memory64: true,
  },
};

function withTemporaryDirectory(fn) {
  const directory = mkdtempSync(path.join(tmpdir(), 'release-manifest-'));
  try {
    return fn(directory);
  } finally {
    rmSync(directory, { recursive: true, force: true });
  }
}

function manifestArgs(outDir) {
  ARTIFACTS.forEach((name, index) => writeFileSync(path.join(outDir, name), artifactBytes(name, `artifact-${index}`)));
  return {
    outDir,
    releaseTag: 'v0.2.0-1',
    releaseRebuild: 1,
    assetsRepo: 'leehack/llama-web-bridge-assets',
    bridgeRepo: 'leehack/llama-web-bridge',
    bridgeCommit: 'a'.repeat(40),
    upstreamRepo: 'ggml-org/llama.cpp',
    upstreamTag: 'v0.2.0',
    upstreamCommit: 'b'.repeat(40),
    nativeRepo: 'leehack/llamadart-native',
    nativeReleaseTag: 'v0.2.0-1',
    nativeManifestSha256: 'c'.repeat(64),
    nativeCommit: 'd'.repeat(40),
    ...SD_MANIFEST_ARGS,
    emscriptenVersion: '6.0.8',
    orchestratorCorrelationId: 'llamadart-pin:run-123',
    githubRunId: '123456789',
    githubRunUrl: 'https://github.com/leehack/llama-web-bridge/actions/runs/123456789',
  };
}

test('candidates keep every published capability and add worker-only wasm32 image generation', () => {
  withTemporaryDirectory((outDir) => {
    generate(manifestArgs(outDir));
    const manifestPath = path.join(outDir, 'manifest.json');
    const manifest = pyJsonLoads(readFileSync(manifestPath, 'utf8'));
    const capabilities = {
      ...PUBLISHED_CAPABILITIES,
      image_generation: { advertised: true, direct: false, worker: true, wasm32: true, memory64: false },
    };
    assert.deepEqual(manifest.capabilities, capabilities);
    const [loaded] = loadCandidate(outDir);
    assert.deepEqual(loaded.capabilities, capabilities);
    manifest.capabilities = PUBLISHED_CAPABILITIES;
    writeFileSync(manifestPath, pyJsonDumps(manifest));
    assert.throws(() => loadCandidate(outDir), /candidate manifest capabilities mismatch/);
  });
});

test('test_generates_schema_v2_with_legacy_aliases_and_checksums', () => {
  withTemporaryDirectory((outDir) => {
    const args = manifestArgs(outDir);
    const manifest = generate(args);
    const firstBytes = readFileSync(path.join(outDir, 'manifest.json'));
    generate(args);
    assert.deepEqual(readFileSync(path.join(outDir, 'manifest.json')), firstBytes);
    assert.equal(manifest.schema_version, 2);
    assert.equal(manifest.release_tag, 'v0.2.0-1');
    assert.equal(manifest.bridge_commit, 'a'.repeat(40));
    assert.equal(manifest.upstream_commit, 'b'.repeat(40));
    assert.equal(manifest.native_commit, 'd'.repeat(40));
    assert.equal(manifest.bridge_assets_tag, 'v0.2.0-1');
    assert.equal(manifest.orchestrator_correlation_id, 'llamadart-pin:run-123');
    assert.equal(manifest.github_run_id, '123456789');
    assert.equal(manifest.github_run_url, 'https://github.com/leehack/llama-web-bridge/actions/runs/123456789');
    // Heavy real-model gates never run in the candidate workflow, so the
    // manifest states the automated-qualification requirement instead of
    // claiming a pass this candidate run never produced.
    assert.deepEqual(manifest.qualification_gates, {
      state_persistence: 'passed',
      multimodal: 'passed',
      speech_to_text: 'required-automated-qualification',
      text_to_speech: 'required-automated-qualification',
    });
    assert.deepEqual(manifest.unproven_capabilities, {
      hardware_gpu_acceleration: 'unavailable-on-hosted-runners',
      image_generation_webgpu: 'unavailable-on-hosted-runners',
      real_device_intelligibility: 'unproven',
      real_device_playback: 'unproven',
      speaker_reference_fidelity: 'unproven',
      wasm32_text_to_speech: 'unsupported',
    });
    assert.equal(manifest.capabilities.speech_to_text.advertised, true);
    assert.equal(manifest.capabilities.text_to_speech.advertised, true);
    assert.equal(Object.hasOwn(manifest, 'generated_at_utc'), false);

    const payload = pyJsonLoads(readFileSync(path.join(outDir, 'manifest.json'), 'utf8'));
    const artifact = ARTIFACTS[0];
    const expected = createHash('sha256').update(readFileSync(path.join(outDir, artifact))).digest('hex');
    assert.equal(payload.artifacts[artifact].sha256, expected);
    const sums = readFileSync(path.join(outDir, 'sha256sums.txt'), 'utf8');
    assert.ok(sums.includes(`${expected}  ${artifact}`));
    assert.ok(!sums.includes('manifest.json'));

    for (const invalidRunId of ['0', '01', '١٢٣', true, null]) {
      const runId = invalidRunId === true ? 'True' : invalidRunId === null ? 'None' : invalidRunId;
      assert.throws(
        () => generate({
          ...args,
          githubRunId: invalidRunId,
          githubRunUrl: `https://github.com/leehack/llama-web-bridge/actions/runs/${runId}`,
        }),
        ContractError,
        String(invalidRunId),
      );
    }
  });
});

// The real v0.1.53 candidate (see manifest_v0_1_53_fixture.mjs): Python's
// manifest.json and sha256sums.txt bytes, the arguments that produced them,
// and the digest and size of each built file. The fields added since (the
// image generation capability, its unproven entry and the stable_diffusion
// block) are removed before the comparison; every other byte must match.
test('the Node generator reproduces the published v0.1.53 manifest.json and sha256sums.txt byte for byte', () => {
  const sha256 = (text) => createHash('sha256').update(text, 'utf8').digest('hex');
  assert.equal(sha256(V0_1_53.MANIFEST_JSON), V0_1_53.MANIFEST_JSON_SHA256);
  assert.equal(sha256(V0_1_53.SHA256SUMS), V0_1_53.SHA256SUMS_SHA256);
  assert.deepEqual(ARTIFACTS.slice(7), [
    'llama_webgpu_core_st.js',
    'llama_webgpu_core_st.wasm',
    'llama_webgpu_core_mem64_st.js',
    'llama_webgpu_core_mem64_st.wasm',
    'llama_webgpu_image_bridge.js',
    'llama_webgpu_image_bridge_worker.js',
    'llama_webgpu_image_bridge.d.ts',
    'sd_webgpu_core.js',
    'sd_webgpu_core.wasm',
  ]);
  const sdArgv = [
    '--sd-native-release-tag', SD_MANIFEST_ARGS.sdNativeReleaseTag,
    '--sd-native-manifest-sha256', SD_MANIFEST_ARGS.sdNativeManifestSha256,
    '--sd-native-commit', SD_MANIFEST_ARGS.sdNativeCommit,
    '--source-dir', SD_MANIFEST_ARGS.sourceDir,
  ];
  const args = parseArguments(['--out-dir', 'unused', ...V0_1_53.ARGV, ...sdArgv], { prog: 'generate_release_manifest.py', options: OPTIONS });
  assert.deepEqual(V0_1_53.ARTIFACTS.map(({ name }) => name), ARTIFACTS.slice(0, 7));
  const rendered = renderManifestFiles(args, V0_1_53.ARTIFACTS);
  const manifest = pyJsonLoads(rendered['manifest.json']);
  delete manifest.capabilities.image_generation;
  delete manifest.unproven_capabilities.image_generation_webgpu;
  delete manifest.stable_diffusion;
  assert.equal(`${pyJsonDumps(manifest, { indent: 2, sortKeys: true })}\n`, V0_1_53.MANIFEST_JSON);
  assert.equal(rendered['sha256sums.txt'], V0_1_53.SHA256SUMS);
  // The measured digests are the ones the published manifest records.
  const published = pyJsonLoads(V0_1_53.MANIFEST_JSON);
  for (const { name, sha256: digest, sizeBytes } of V0_1_53.ARTIFACTS) {
    assert.deepEqual({ ...published.files[name] }, { sha256: digest, size_bytes: sizeBytes }, name);
  }
});

// The capabilities claim a wasm32 and a memory64 core, so generation reads each
// core's memories and refuses a build whose binary disagrees (#108).
test('generation refuses a core binary that contradicts its claimed address type', () => {
  const emptyModule = Buffer.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
  const cases = [
    ['llama_webgpu_core_mem64.wasm', coreWasm('i32'), 'llama_webgpu_core_mem64.wasm memories are [i32], expected only i64'],
    ['llama_webgpu_core_mem64.wasm', coreWasm(['i64', 'i32']), 'llama_webgpu_core_mem64.wasm memories are [i64, i32], expected only i64'],
    ['llama_webgpu_core_mem64.wasm', emptyModule, 'llama_webgpu_core_mem64.wasm memories are [], expected only i64'],
    ['llama_webgpu_core_mem64.wasm', Buffer.from('not wasm'), 'llama_webgpu_core_mem64.wasm: malformed wasm at byte 1'],
    ['llama_webgpu_core.wasm', coreWasm('i64'), 'llama_webgpu_core.wasm memories are [i64], expected only i32'],
    ['llama_webgpu_core.wasm', coreWasm({ addressType: 'i32', shared: false }), 'llama_webgpu_core.wasm memories are [unshared], expected only shared'],
    ['llama_webgpu_core_mem64.wasm', coreWasm({ addressType: 'i64', shared: false }), 'llama_webgpu_core_mem64.wasm memories are [unshared], expected only shared'],
    ['llama_webgpu_core_st.wasm', coreWasm({ addressType: 'i32', shared: true }), 'llama_webgpu_core_st.wasm memories are [shared], expected only unshared'],
    ['llama_webgpu_core_mem64_st.wasm', coreWasm({ addressType: 'i64', shared: true }), 'llama_webgpu_core_mem64_st.wasm memories are [shared], expected only unshared'],
    ['llama_webgpu_core_mem64_st.wasm', coreWasm({ addressType: 'i32', shared: false }), 'llama_webgpu_core_mem64_st.wasm memories are [i32], expected only i64'],
    ['llama_webgpu_core_st.wasm', coreWasm({ addressType: 'i64', shared: false }), 'llama_webgpu_core_st.wasm memories are [i64], expected only i32'],
  ];
  for (const [name, bytes, message] of cases) {
    withTemporaryDirectory((outDir) => {
      const args = manifestArgs(outDir);
      writeFileSync(path.join(outDir, name), bytes);
      assert.throws(
        () => generate(args),
        (error) => error instanceof ContractError && error.message.startsWith(message),
        message,
      );
      assert.equal(existsSync(path.join(outDir, 'manifest.json')), false, name);
    });
  }
});

// jsDelivr's npm route is the only CDN route for sd_webgpu_core.wasm, and it
// refuses files over its per-file limit.
test('manifest rendering refuses an artifact too large for the jsDelivr npm route', () => {
  withTemporaryDirectory((outDir) => {
    const args = manifestArgs(outDir);
    const artifacts = (sizeFor) => ARTIFACTS.map((name, index) => ({
      name,
      sha256: createHash('sha256').update(`artifact-${index}`).digest('hex'),
      sizeBytes: sizeFor(name),
    }));
    const sdCoreSize = (size) => (name) => (name === 'sd_webgpu_core.wasm' ? size : 1);
    assert.doesNotThrow(() => renderManifestFiles(args, artifacts(sdCoreSize(MAX_NPM_CDN_FILE_BYTES))));
    assert.throws(
      () => renderManifestFiles(args, artifacts(sdCoreSize(MAX_NPM_CDN_FILE_BYTES + 1))),
      (error) => error instanceof ContractError
        && error.message.startsWith(`sd_webgpu_core.wasm is ${MAX_NPM_CDN_FILE_BYTES + 1} bytes, over the`),
    );
  });
});
