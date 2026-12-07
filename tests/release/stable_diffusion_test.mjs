// Contract tests for scripts/release/stable_diffusion.mjs and the
// stable_diffusion block the release manifest carries.

import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';

import { ContractError } from '../../scripts/release/contract.mjs';
import { pyJsonDumps, pyJsonLoads } from '../../scripts/release/json.mjs';
import { ARTIFACTS, CAPABILITIES, generate } from '../../scripts/release/manifest.mjs';
import {
  BLOCK_KEYS,
  SD_NATIVE_REPOSITORY,
  SD_UPSTREAM_REPOSITORY,
  readSource,
  stableDiffusionBlock,
  validateBlock,
  validateNativeRelease,
  verifyCandidateBlock,
} from '../../scripts/release/stable_diffusion.mjs';
import { SD_MANIFEST_ARGS, artifactBytes } from './core_wasm_fixture.mjs';
import { loadCandidate } from './publication_fixtures.mjs';

const ROOT = SD_MANIFEST_ARGS.sourceDir;
const CLI = path.join(ROOT, 'scripts/release/stable_diffusion.mjs');
const PIN = Object.fromEntries(readFileSync(path.join(ROOT, 'stable_diffusion_cpp.version'), 'utf8')
  .trim().split('\n').map((line) => line.split('=')));
const SERIES = JSON.parse(readFileSync(path.join(ROOT, 'patches/stable-diffusion.cpp/series.json'), 'utf8'));
const NATIVE = {
  nativeReleaseTag: SD_MANIFEST_ARGS.sdNativeReleaseTag,
  nativeManifestSha256: SD_MANIFEST_ARGS.sdNativeManifestSha256,
  nativeCommit: SD_MANIFEST_ARGS.sdNativeCommit,
};

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');

function withTemporaryDirectory(t) {
  const directory = mkdtempSync(path.join(tmpdir(), 'w969b3-sd-release-'));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  return directory;
}

// A stable-diffusion-native manifest.json in the shape v0.4.0-2 publishes,
// and the GitHub release record for it.
function nativeRelease(changes = {}) {
  const manifest = {
    schemaVersion: 1,
    package: 'stable-diffusion-native',
    tag: PIN.stable_diffusion_native_tag,
    source: { repository: SD_NATIVE_REPOSITORY, commit: SD_MANIFEST_ARGS.sdNativeCommit },
    upstream: { repository: SD_UPSTREAM_REPOSITORY, commit: PIN.upstream_commit, patches: ['native.patch'] },
    artifacts: [],
    ...changes,
  };
  const manifestBytes = Buffer.from(`${JSON.stringify(manifest, null, 2)}\n`);
  const release = {
    tag_name: PIN.stable_diffusion_native_tag,
    draft: false,
    prerelease: true,
    assets: [
      { name: 'manifest.json', state: 'uploaded', digest: `sha256:${sha256(manifestBytes)}`, size: manifestBytes.length },
      { name: 'SHA256SUMS', state: 'uploaded', digest: `sha256:${'0'.repeat(64)}`, size: 1 },
    ],
  };
  return {
    manifestBytes,
    release,
    manifestSha256: sha256(manifestBytes),
    nativeReleaseTag: PIN.stable_diffusion_native_tag,
    nativeTagCommit: SD_MANIFEST_ARGS.sdNativeCommit,
    source: readSource(ROOT),
  };
}

function rejects(fn, pattern) {
  assert.throws(fn, (error) => error instanceof ContractError && pattern.test(error.message), String(pattern));
}

test('the block records the pinned native release, upstream and ggml commits and the carried patches', () => {
  const block = stableDiffusionBlock(readSource(ROOT), NATIVE);
  assert.deepEqual(Object.keys(block), BLOCK_KEYS);
  assert.deepEqual(block, {
    native_repository: 'leehack/stable-diffusion-native',
    native_release_tag: PIN.stable_diffusion_native_tag,
    native_manifest_sha256: SD_MANIFEST_ARGS.sdNativeManifestSha256,
    native_commit: SD_MANIFEST_ARGS.sdNativeCommit,
    upstream_repository: 'leejet/stable-diffusion.cpp',
    upstream_tag: PIN.upstream_tag,
    upstream_commit: PIN.upstream_commit,
    ggml_commit: PIN.ggml_commit,
    patches: SERIES.patches.map(({ file }) => file),
  });
  assert.ok(block.patches.length > 0);
  rejects(() => stableDiffusionBlock(readSource(ROOT), { ...NATIVE, nativeReleaseTag: 'v0.4.0-1' }),
    /differs from stable_diffusion_cpp\.version/);
  rejects(() => stableDiffusionBlock(readSource(ROOT), { ...NATIVE, nativeManifestSha256: 'A'.repeat(64) }),
    /native_manifest_sha256/);
  rejects(() => stableDiffusionBlock(readSource(ROOT), { ...NATIVE, nativeCommit: 'abc' }), /native_commit/);
});

test('the manifest ships the image entry and SD core and claims worker-only wasm32 image generation', (t) => {
  for (const name of [
    'llama_webgpu_image_bridge.js', 'llama_webgpu_image_bridge_worker.js', 'llama_webgpu_image_bridge.d.ts',
    'sd_webgpu_core.js', 'sd_webgpu_core.wasm',
  ]) {
    assert.ok(ARTIFACTS.includes(name), name);
  }
  assert.deepEqual(CAPABILITIES.image_generation, {
    advertised: true, direct: false, worker: true, wasm32: true, memory64: false,
  });
  const outDir = withTemporaryDirectory(t);
  ARTIFACTS.forEach((name, index) => writeFileSync(path.join(outDir, name), artifactBytes(name, `sd-${index}`)));
  const args = {
    outDir,
    releaseTag: 'v0.2.0',
    releaseRebuild: 0,
    assetsRepo: 'leehack/llama-web-bridge-assets',
    bridgeRepo: 'leehack/llama-web-bridge',
    bridgeCommit: 'a'.repeat(40),
    upstreamRepo: 'ggml-org/llama.cpp',
    upstreamTag: 'v0.2.0',
    upstreamCommit: 'b'.repeat(40),
    nativeRepo: 'leehack/llamadart-native',
    nativeReleaseTag: 'v0.2.0',
    nativeManifestSha256: 'c'.repeat(64),
    nativeCommit: 'd'.repeat(40),
    ...SD_MANIFEST_ARGS,
    emscriptenVersion: '6.0.8',
    orchestratorCorrelationId: 'sd-release-test',
    githubRunId: '1',
    githubRunUrl: 'https://github.com/leehack/llama-web-bridge/actions/runs/1',
  };
  const manifest = generate(args);
  assert.deepEqual(manifest.stable_diffusion, stableDiffusionBlock(readSource(ROOT), NATIVE));
  assert.equal(manifest.unproven_capabilities.image_generation_webgpu, 'unavailable-on-hosted-runners');
  assert.deepEqual(loadCandidate(outDir)[0].stable_diffusion, manifest.stable_diffusion);
  assert.deepEqual(verifyCandidateBlock(manifest, readSource(ROOT), NATIVE), manifest.stable_diffusion);

  // The SD core claim holds only for a wasm32 core with shared memory.
  writeFileSync(path.join(outDir, 'sd_webgpu_core.wasm'), artifactBytes('llama_webgpu_core_mem64.wasm', 'sd'));
  rejects(() => generate(args), /sd_webgpu_core\.wasm memories are \[i64\], expected only i32/);
  writeFileSync(path.join(outDir, 'sd_webgpu_core.wasm'), artifactBytes('llama_webgpu_core_st.wasm', 'sd'));
  rejects(() => generate(args), /sd_webgpu_core\.wasm memories are \[unshared\], expected only shared/);
  writeFileSync(path.join(outDir, 'sd_webgpu_core.wasm'), artifactBytes('sd_webgpu_core.wasm', 'sd'));

  rejects(() => generate({ ...args, sdNativeReleaseTag: 'v0.4.0-1' }), /differs from stable_diffusion_cpp\.version/);
  rejects(() => generate({ ...args, sourceDir: null }), /bridge source directory is required/);

  rmSync(path.join(outDir, 'sd_webgpu_core.js'));
  rejects(() => generate(args), /required artifact is missing: sd_webgpu_core\.js/);
});

test('publication refuses a candidate whose stable_diffusion block is missing or malformed', (t) => {
  const outDir = withTemporaryDirectory(t);
  ARTIFACTS.forEach((name, index) => writeFileSync(path.join(outDir, name), artifactBytes(name, `sd-${index}`)));
  generate({
    outDir,
    releaseTag: 'v0.2.0',
    releaseRebuild: 0,
    assetsRepo: 'leehack/llama-web-bridge-assets',
    bridgeRepo: 'leehack/llama-web-bridge',
    bridgeCommit: 'a'.repeat(40),
    upstreamRepo: 'ggml-org/llama.cpp',
    upstreamTag: 'v0.2.0',
    upstreamCommit: 'b'.repeat(40),
    nativeRepo: 'leehack/llamadart-native',
    nativeReleaseTag: 'v0.2.0',
    nativeManifestSha256: 'c'.repeat(64),
    nativeCommit: 'd'.repeat(40),
    ...SD_MANIFEST_ARGS,
    emscriptenVersion: '6.0.8',
    orchestratorCorrelationId: 'sd-release-test',
    githubRunId: '1',
    githubRunUrl: 'https://github.com/leehack/llama-web-bridge/actions/runs/1',
  });
  const manifestPath = path.join(outDir, 'manifest.json');
  const original = readFileSync(manifestPath, 'utf8');
  const edit = (change) => {
    const manifest = pyJsonLoads(original);
    change(manifest);
    writeFileSync(manifestPath, pyJsonDumps(manifest, { indent: 2, sortKeys: true }));
  };
  edit((manifest) => delete manifest.stable_diffusion);
  rejects(() => loadCandidate(outDir), /schema has missing or unexpected fields/);
  for (const [change, pattern] of [
    [(block) => delete block.ggml_commit, /missing or unexpected fields/],
    [(block) => { block.extra = 1; }, /missing or unexpected fields/],
    [(block) => { block.native_repository = 'leehack/llamadart-native'; }, /native_repository/],
    [(block) => { block.upstream_repository = 'ggml-org/ggml'; }, /upstream_repository/],
    [(block) => { block.native_release_tag = 'master'; }, /unsupported release tag/],
    [(block) => { block.native_manifest_sha256 = 'x'; }, /native_manifest_sha256/],
    [(block) => { block.upstream_commit = 'f'.repeat(40); }, /upstream_tag must be master-N-<short commit> naming upstream_commit/],
    [(block) => { block.ggml_commit = 'F'.repeat(40); }, /ggml_commit/],
    [(block) => { block.patches = ['0001-x.patch', '0001-x.patch']; }, /patches/],
    [(block) => { block.patches = '0001-x.patch'; }, /patches/],
  ]) {
    edit((manifest) => change(manifest.stable_diffusion));
    rejects(() => loadCandidate(outDir), pattern);
  }
  writeFileSync(manifestPath, original);
  assert.ok(loadCandidate(outDir));
  rejects(() => validateBlock(null), /stable_diffusion must be a JSON object/);
});

test('a candidate block must equal the one its source and native release produce', () => {
  const source = readSource(ROOT);
  const manifest = { stable_diffusion: stableDiffusionBlock(source, NATIVE) };
  for (const [key, value] of [
    ['upstream_commit', `${PIN.upstream_commit.slice(0, 7)}${'0'.repeat(33)}`],
    ['ggml_commit', '0'.repeat(40)],
    ['patches', manifest.stable_diffusion.patches.slice(1)],
    ['native_commit', '0'.repeat(40)],
    ['native_manifest_sha256', '0'.repeat(64)],
  ]) {
    rejects(() => verifyCandidateBlock({ stable_diffusion: { ...manifest.stable_diffusion, [key]: value } }, source, NATIVE),
      new RegExp(`stable_diffusion ${key} mismatch`));
  }
  rejects(() => verifyCandidateBlock({}, source, NATIVE), /stable_diffusion must be a JSON object/);
  rejects(() => verifyCandidateBlock(manifest, source, { ...NATIVE, nativeCommit: '0'.repeat(40) }), /native_commit mismatch/);
});

test('the native release must match its digest, GitHub record, tag commit and the pinned upstream commit', () => {
  assert.deepEqual(validateNativeRelease(nativeRelease()), {
    native_release_tag: PIN.stable_diffusion_native_tag,
    native_commit: SD_MANIFEST_ARGS.sdNativeCommit,
    upstream_commit: PIN.upstream_commit,
  });

  // The SD commit the bridge builds must be the one the native release names.
  const drifted = nativeRelease({
    upstream: { repository: SD_UPSTREAM_REPOSITORY, commit: 'da1c031c'.padEnd(40, '0') },
  });
  rejects(() => validateNativeRelease(drifted),
    /stable-diffusion-native manifest upstream commit "da1c031c0+" differs from stable_diffusion_cpp\.version/);

  const valid = nativeRelease();
  rejects(() => validateNativeRelease({ ...valid, manifestSha256: '0'.repeat(64) }), /manifest SHA-256 mismatch/);
  rejects(() => validateNativeRelease({ ...valid, nativeReleaseTag: 'v0.4.0-1' }), /differs from stable_diffusion_cpp\.version/);
  rejects(() => validateNativeRelease({ ...valid, nativeTagCommit: '0'.repeat(40) }), /tag commit does not match the manifest source commit/);
  rejects(() => validateNativeRelease({ ...valid, release: { ...valid.release, draft: true } }), /identity\/draft/);
  rejects(() => validateNativeRelease({ ...valid, release: { ...valid.release, tag_name: 'v0.4.0' } }), /identity\/draft/);
  rejects(() => validateNativeRelease({ ...valid, release: { ...valid.release, assets: valid.release.assets.slice(1) } }),
    /exactly one manifest\.json/);
  const wrongDigest = structuredClone(valid.release);
  wrongDigest.assets[0].digest = `sha256:${'0'.repeat(64)}`;
  rejects(() => validateNativeRelease({ ...valid, release: wrongDigest }), /GitHub release digest\/size/);
  const wrongSize = structuredClone(valid.release);
  wrongSize.assets[0].size += 1;
  rejects(() => validateNativeRelease({ ...valid, release: wrongSize }), /GitHub release digest\/size/);

  for (const [changes, pattern] of [
    [{ tag: 'v0.4.0-1' }, /manifest tag "v0\.4\.0-1" does not match/],
    [{ schemaVersion: 2 }, /schemaVersion 1/],
    [{ package: 'other' }, /schemaVersion 1/],
    [{ source: { repository: 'leehack/llamadart-native', commit: SD_MANIFEST_ARGS.sdNativeCommit } }, /source repository/],
    [{ upstream: { repository: 'leehack/stable-diffusion.cpp', commit: PIN.upstream_commit } }, /upstream repository/],
  ]) {
    const changed = nativeRelease(changes);
    rejects(() => validateNativeRelease(changed), pattern);
  }

  const duplicate = Buffer.from(`{"schemaVersion": 1, "schemaVersion": 1}`);
  const release = structuredClone(valid.release);
  release.assets[0] = { ...release.assets[0], digest: `sha256:${sha256(duplicate)}`, size: duplicate.length };
  rejects(() => validateNativeRelease({ ...valid, manifestBytes: duplicate, manifestSha256: sha256(duplicate), release }),
    /duplicate JSON key/);
});

test('the CLI verifies a native release and a candidate block against an explicit source checkout', (t) => {
  const directory = withTemporaryDirectory(t);
  const valid = nativeRelease();
  const manifestPath = path.join(directory, 'manifest.json');
  const releasePath = path.join(directory, 'release.json');
  writeFileSync(manifestPath, valid.manifestBytes);
  writeFileSync(releasePath, JSON.stringify(valid.release));
  const run = (args) => spawnSync(process.execPath, [CLI, ...args], { encoding: 'utf8' });
  const validate = (overrides = {}) => run(['validate-native-release', ...Object.entries({
    '--manifest': manifestPath,
    '--release-json': releasePath,
    '--manifest-sha256': valid.manifestSha256,
    '--native-release-tag': valid.nativeReleaseTag,
    '--native-tag-commit': valid.nativeTagCommit,
    '--source-dir': ROOT,
    ...overrides,
  }).flat()]);
  const request = (tag, digest) => run(['validate-native-request', '--native-release-tag', tag,
    '--manifest-sha256', digest, '--source-dir', ROOT]);
  assert.equal(request(valid.nativeReleaseTag, valid.manifestSha256).status, 0);
  for (const [tag, digest, pattern] of [
    ['v0.4.0-1', valid.manifestSha256, /differs from stable_diffusion_cpp\.version/],
    ['master-1104-5dcfa79', valid.manifestSha256, /unsupported release tag/],
    [valid.nativeReleaseTag, valid.manifestSha256.toUpperCase(), /manifest_sha256 must be a lowercase 64-character SHA-256/],
  ]) {
    const rejected = request(tag, digest);
    assert.equal(rejected.status, 1, tag);
    assert.match(rejected.stderr, pattern);
  }

  const ok = validate();
  assert.equal(ok.status, 0, ok.stderr);
  assert.equal(JSON.parse(ok.stdout).native_commit, SD_MANIFEST_ARGS.sdNativeCommit);

  // A source whose pin names another upstream commit refuses the release.
  const source = path.join(directory, 'source');
  cpSync(path.join(ROOT, 'stable_diffusion_cpp.version'), path.join(source, 'stable_diffusion_cpp.version'));
  cpSync(path.join(ROOT, 'patches/stable-diffusion.cpp/series.json'), path.join(source, 'patches/stable-diffusion.cpp/series.json'));
  const pinPath = path.join(source, 'stable_diffusion_cpp.version');
  const nextCommit = `${PIN.upstream_commit.slice(0, 7)}${'1'.repeat(33)}`;
  writeFileSync(pinPath, readFileSync(pinPath, 'utf8').replace(PIN.upstream_commit, nextCommit));
  const drifted = validate({ '--source-dir': source });
  assert.equal(drifted.status, 1);
  assert.match(drifted.stderr, /^error: stable-diffusion-native manifest upstream commit .* differs from stable_diffusion_cpp\.version/);
  const missing = run(['validate-native-release', '--manifest', manifestPath, '--release-json', releasePath,
    '--manifest-sha256', valid.manifestSha256, '--native-release-tag', valid.nativeReleaseTag,
    '--native-tag-commit', valid.nativeTagCommit]);
  assert.equal(missing.status, 2);
  assert.match(missing.stderr, /--source-dir/);

  const candidatePath = path.join(directory, 'candidate-manifest.json');
  writeFileSync(candidatePath, JSON.stringify({ stable_diffusion: stableDiffusionBlock(readSource(ROOT), NATIVE) }));
  const verify = (sourceDir) => run(['verify-candidate', '--candidate-manifest', candidatePath,
    '--native-release-tag', NATIVE.nativeReleaseTag, '--native-manifest-sha256', NATIVE.nativeManifestSha256,
    '--native-commit', NATIVE.nativeCommit, '--source-dir', sourceDir]);
  const verified = verify(ROOT);
  assert.equal(verified.status, 0, verified.stderr);
  const mismatch = verify(source);
  assert.equal(mismatch.status, 1);
  assert.match(mismatch.stderr, /^error: candidate manifest stable_diffusion upstream_commit mismatch/);
});
