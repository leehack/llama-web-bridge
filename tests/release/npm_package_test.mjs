import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import * as npmPackage from '../../scripts/release/npm_package.mjs';
import { ARTIFACTS, renderManifestFiles } from '../../scripts/release/manifest.mjs';
import { SD_MANIFEST_ARGS } from './core_wasm_fixture.mjs';

const root = fileURLToPath(new URL('../../', import.meta.url));
const templatePath = path.join(root, 'packaging/npm/package.template.json');
const script = path.join(root, 'scripts/release/npm_package.mjs');
const releaseArgs = {
  releaseTag: 'v0.1.90',
  releaseRebuild: 0,
  assetsRepo: 'leehack/llama-web-bridge-assets',
  bridgeRepo: 'leehack/llama-web-bridge',
  bridgeCommit: 'a'.repeat(40),
  upstreamRepo: 'ggml-org/llama.cpp',
  upstreamTag: 'v1.0.0',
  upstreamCommit: 'b'.repeat(40),
  nativeRepo: 'leehack/llamadart-native',
  nativeReleaseTag: 'v1.0.0',
  nativeManifestSha256: 'c'.repeat(64),
  nativeCommit: 'd'.repeat(40),
  ...SD_MANIFEST_ARGS,
  emscriptenVersion: '6.0.8',
  orchestratorCorrelationId: 'npm-package-test',
  githubRunId: '123',
  githubRunUrl: 'https://github.com/leehack/llama-web-bridge/actions/runs/123',
};

function run(command, args, options = {}) {
  return spawnSync(command, args, { encoding: 'utf8', ...options });
}

function succeeded(result) {
  assert.equal(result.status, 0, result.error?.message ?? result.stderr);
  return result.stdout;
}

const cli = (...args) => run(process.execPath, [script, ...args]);

function fixture(t, { marked = false } = {}) {
  const temp = mkdtempSync(path.join(tmpdir(), 'lane-npm2-contract-'));
  t.after(() => rmSync(temp, { recursive: true, force: true }));
  const dist = path.join(temp, 'dist');
  const staged = path.join(temp, 'staged');
  mkdirSync(dist);
  const records = ARTIFACTS.map((name) => {
    const bytes = name.endsWith('.d.ts')
      ? readFileSync(path.join(root, 'js', name))
      : Buffer.from(`fixture ${name}\n`);
    writeFileSync(path.join(dist, name), bytes);
    return { name, sizeBytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') };
  });
  const rendered = renderManifestFiles(releaseArgs, records);
  const manifest = marked ? {
    test_fixture: true,
    release_tag: 'v0.0.0',
    release_channel: 'stable',
    release_rebuild: 0,
    artifacts: rendered.manifest.artifacts,
  } : rendered.manifest;
  const manifestPath = path.join(dist, 'manifest.json');
  const saveManifest = () => writeFileSync(manifestPath, JSON.stringify(manifest));
  saveManifest();
  writeFileSync(path.join(dist, 'sha256sums.txt'), rendered['sha256sums.txt']);
  const stage = (...flags) => cli('stage', '--dist-dir', dist, '--out-dir', staged,
    '--release-tag', manifest.release_tag, '--release-rebuild', '0',
    '--license', path.join(root, 'LICENSE'), '--readme', path.join(root, 'README.md'), ...flags);
  const pack = () => {
    const [packed] = JSON.parse(succeeded(run('npm', ['pack', '--ignore-scripts', '--json', staged], { cwd: temp })));
    return { ...packed, tarball: path.join(temp, packed.filename) };
  };
  const verify = (tarball) => cli('verify-tarball', '--tarball', tarball, '--dist-dir', dist,
    '--expected-version', manifest.release_tag.slice(1));
  return { temp, dist, staged, manifest, stage, pack, verify, saveManifest };
}

test('files and exports are explicit and stable', () => {
  const template = JSON.parse(readFileSync(templatePath, 'utf8'));
  assert.deepEqual(template.files, [
    'dist/llama_webgpu_bridge.js',
    'dist/llama_webgpu_bridge_worker.js',
    'dist/llama_webgpu_bridge.d.ts',
    'dist/llama_webgpu_core.js',
    'dist/llama_webgpu_core.wasm',
    'dist/llama_webgpu_core_mem64.js',
    'dist/llama_webgpu_core_mem64.wasm',
    'dist/llama_webgpu_core_st.js',
    'dist/llama_webgpu_core_st.wasm',
    'dist/llama_webgpu_core_mem64_st.js',
    'dist/llama_webgpu_core_mem64_st.wasm',
    'dist/llama_webgpu_image_bridge.js',
    'dist/llama_webgpu_image_bridge_worker.js',
    'dist/llama_webgpu_image_bridge.d.ts',
    'dist/sd_webgpu_core.js',
    'dist/sd_webgpu_core.wasm',
    'dist/manifest.json',
    'dist/sha256sums.txt',
    'types/core.d.ts',
    'types/worker.d.ts',
    'LICENSE',
    'README.md',
  ]);
  const js = (types, runtime) => ({ types, import: runtime, default: runtime });
  assert.deepEqual(template.exports, {
    '.': js('./dist/llama_webgpu_bridge.d.ts', './dist/llama_webgpu_bridge.js'),
    './worker': js('./types/worker.d.ts', './dist/llama_webgpu_bridge_worker.js'),
    './core': js('./types/core.d.ts', './dist/llama_webgpu_core.js'),
    './core.wasm': './dist/llama_webgpu_core.wasm',
    './core-mem64': js('./types/core.d.ts', './dist/llama_webgpu_core_mem64.js'),
    './core-mem64.wasm': './dist/llama_webgpu_core_mem64.wasm',
    './core-st': js('./types/core.d.ts', './dist/llama_webgpu_core_st.js'),
    './core-st.wasm': './dist/llama_webgpu_core_st.wasm',
    './core-mem64-st': js('./types/core.d.ts', './dist/llama_webgpu_core_mem64_st.js'),
    './core-mem64-st.wasm': './dist/llama_webgpu_core_mem64_st.wasm',
    './image': js('./dist/llama_webgpu_image_bridge.d.ts', './dist/llama_webgpu_image_bridge.js'),
    './image-worker': js('./types/worker.d.ts', './dist/llama_webgpu_image_bridge_worker.js'),
    './sd-core': './dist/sd_webgpu_core.js',
    './sd-core.wasm': './dist/sd_webgpu_core.wasm',
    './manifest.json': './dist/manifest.json',
    './sha256sums.txt': './dist/sha256sums.txt',
    './package.json': './package.json',
  });
  for (const field of ['private', 'scripts', 'engines', 'dependencies', 'devDependencies']) {
    assert.ok(!Object.hasOwn(template, field), `published package contains ${field}`);
  }
  assert.equal(JSON.parse(readFileSync(path.join(root, 'package.json'), 'utf8')).private, true);
});

test('npm version mapping allows only unsuffixed stable tags with rebuild zero', () => {
  const resolve = (tag, rebuild) => cli('resolve-version', '--release-tag', tag, '--release-rebuild', rebuild);
  assert.deepEqual(JSON.parse(succeeded(resolve('v0.1.90', '0'))), { version: '0.1.90', distTag: 'latest' });
  for (const [tag, rebuild] of [['v0.1.90-1', '1'], ['v0.1.90', '1'], ['b9165', '0'], ['v0.1.90-rc.1', '0'],
    ['v00.1.90', '0'], ['v0.1.90-0', '0'], ['v0.1.90', '00']]) {
    assert.equal(resolve(tag, rebuild).status, 1, `${tag}, rebuild ${rebuild}`);
  }
});

test('staging requires explicit opt-in for marked smoke metadata', (t) => {
  const f = fixture(t, { marked: true });
  const rejected = f.stage();
  assert.notEqual(rejected.status, 0);
  assert.match(rejected.stderr, /test fixture.*--allow-test-fixture/);
  assert.ok(!existsSync(f.staged));

  const record = f.manifest.artifacts['llama_webgpu_core.wasm'];
  record.github_run_id = '123';
  f.saveManifest();
  assert.match(f.stage('--allow-test-fixture').stderr, /artifact metadata.*llama_webgpu_core\.wasm/);
  delete record.github_run_id;
  f.saveManifest();
  succeeded(f.stage('--allow-test-fixture'));
  const packed = f.pack();
  const proof = JSON.parse(succeeded(f.verify(packed.tarball)));
  assert.equal(proof.file_count, 23);
  assert.equal(proof.packed_bytes, packed.size);
  assert.equal(proof.unpacked_bytes, packed.unpackedSize);
  assert.equal(proof.tarball_integrity, packed.integrity);
});

test('release-shaped manifests need provenance and a stable channel', (t) => {
  const f = fixture(t);
  const { github_run_id: runId } = f.manifest;
  delete f.manifest.github_run_id;
  f.saveManifest();
  assert.match(f.stage('--allow-test-fixture').stderr, /provenance|github_run_id/);
  f.manifest.github_run_id = runId;
  const { emscripten_version: version } = f.manifest;
  f.manifest.emscripten_version = null;
  f.saveManifest();
  assert.match(f.stage().stderr, /emscripten_version/);
  f.manifest.emscripten_version = version;
  f.manifest.release_channel = 'development';
  f.saveManifest();
  assert.match(f.stage().stderr, /release_channel|stable/);
});

test('npm pack includes every exported path and declarations resolve for TypeScript consumers', (t) => {
  const f = fixture(t);
  succeeded(f.stage());
  const packed = f.pack();
  const pkg = JSON.parse(readFileSync(path.join(f.staged, 'package.json'), 'utf8'));
  const actual = packed.files.map(({ path: name }) => name).sort();
  for (const target of Object.values(pkg.exports).flatMap((entry) =>
    typeof entry === 'string' ? [entry] : Object.values(entry))) {
    assert.ok(actual.includes(target.slice(2)), `export missing from tarball: ${target}`);
  }
  assert.deepEqual(actual, [...pkg.files, 'package.json'].sort());
  succeeded(f.verify(packed.tarball));

  const installed = path.join(f.temp, 'node_modules', pkg.name);
  mkdirSync(installed, { recursive: true });
  succeeded(run('tar', ['-xzf', packed.tarball, '--strip-components', '1', '-C', installed]));
  const consumer = path.join(f.temp, 'consumer.mts');
  writeFileSync(consumer, `
import { LlamaWebGpuBridge } from 'llama-web-bridge';
import type { LlamaCoreModuleFactory } from 'llama-web-bridge';
import core from 'llama-web-bridge/core';
import coreMem64 from 'llama-web-bridge/core-mem64';
import coreSt from 'llama-web-bridge/core-st';
import coreMem64St from 'llama-web-bridge/core-mem64-st';
import * as worker from 'llama-web-bridge/worker';
import { LlamaWebGpuImageBridge } from 'llama-web-bridge/image';
import type { ImageGenerationCapabilities } from 'llama-web-bridge/image';
import * as imageWorker from 'llama-web-bridge/image-worker';
const factories: LlamaCoreModuleFactory[] = [core, coreMem64, coreSt, coreMem64St];
new LlamaWebGpuBridge({ coreModuleFactory: factories[0] });
const capabilities: Promise<ImageGenerationCapabilities> = new LlamaWebGpuImageBridge({ assetBaseUrl: '/bridge/' }).getImageGenerationCapabilities();
void worker;
void imageWorker;
void capabilities;
`);
  for (const [resolution, module] of [['bundler', 'esnext'], ['node16', 'node16']]) {
    const result = run(process.execPath, [path.join(root, 'node_modules/typescript/bin/tsc'),
      '--strict', '--noEmit', '--target', 'es2022', '--module', module, '--moduleResolution', resolution, consumer]);
    assert.equal(result.status, 0, result.stdout + result.stderr);
  }
});

test('staging and tarball verification reject changed core bytes', (t) => {
  const f = fixture(t, { marked: true });
  succeeded(f.stage('--allow-test-fixture'));
  const core = 'llama_webgpu_core.wasm';
  writeFileSync(path.join(f.staged, 'dist', core), 'changed');
  assert.match(f.verify(f.pack().tarball).stderr, /checksum mismatch.*llama_webgpu_core\.wasm/);
  rmSync(f.staged, { recursive: true });
  writeFileSync(path.join(f.dist, core), 'changed');
  assert.match(f.stage('--allow-test-fixture').stderr, /checksum mismatch.*llama_webgpu_core\.wasm/);
  assert.ok(!existsSync(f.staged));
});

test('staging attempt proof binds the artifact to the first attempt', (t) => {
  const runId = '44973583662';
  const artifactId = '14734128295';
  const headSha = 'f266d06c3d997831ae10c578c562244ed6e4e63f';
  const job = {
    id: 137058465254,
    name: 'stage-and-verify-package',
    run_id: Number(runId),
    run_attempt: 1,
    head_sha: headSha,
    status: 'completed',
    conclusion: 'success',
    started_at: '2026-11-22T01:54:18Z',
    completed_at: '2026-11-22T01:55:39Z',
  };
  const artifact = {
    id: Number(artifactId),
    name: 'verified-npm-package',
    expired: false,
    created_at: '2026-11-22T01:55:35Z',
    workflow_run: { id: Number(runId), head_sha: headSha },
  };
  const jobs = { total_count: 1, jobs: [job] };
  const request = { jobs, artifact, runId, artifactId, headSha };
  const verify = npmPackage.verifyStagingAttempt;
  const evidence = {
    staging_job_id: job.id, staged_artifact_id: artifact.id, staged_at: artifact.created_at, staged_run_attempt: 1,
  };
  assert.equal(typeof verify, 'function');
  assert.deepEqual(verify(request), evidence);
  const changeJob = (fields) => ({ jobs: { ...jobs, jobs: [{ ...job, ...fields }] } });
  const changeArtifact = (fields) => ({ artifact: { ...artifact, ...fields } });
  const mutations = [
    [changeJob({ conclusion: 'failure' }), /did not succeed on the first attempt/],
    [changeJob({ status: 'in_progress' }), /did not succeed on the first attempt/],
    [changeJob({ run_attempt: 2 }), /does not belong to the first attempt/],
    [changeJob({ run_id: 1 }), /does not belong to the first attempt/],
    [changeJob({ head_sha: 'a'.repeat(40) }), /does not belong to the first attempt/],
    [{ jobs: { total_count: 0, jobs: [] } }, /exactly one/],
    [{ jobs: { total_count: 2, jobs: [job, job] } }, /exactly one/],
    [{ jobs: { ...jobs, total_count: 2 } }, /list is missing or incomplete/],
    [changeArtifact({ id: 1 }), /does not belong to this run/],
    [changeArtifact({ name: 'other-package' }), /does not belong to this run/],
    [changeArtifact({ expired: true }), /does not belong to this run/],
    [changeArtifact({ workflow_run: { ...artifact.workflow_run, id: 1 } }), /does not belong to this run/],
    [changeArtifact({ workflow_run: { ...artifact.workflow_run, head_sha: 'b'.repeat(40) } }), /does not belong to this run/],
    [changeArtifact({ created_at: '2026-11-22T01:54:17Z' }), /was not uploaded by the first-attempt staging job/],
    [changeArtifact({ created_at: '2026-11-22T01:55:40Z' }), /was not uploaded by the first-attempt staging job/],
    [changeArtifact({ created_at: '2026-11-22' }), /was not uploaded by the first-attempt staging job/],
    [{ runId: '0' }, /run ID, artifact ID and head SHA must be exact/],
    [{ artifactId: '01' }, /run ID, artifact ID and head SHA must be exact/],
    [{ headSha: 'ABC' }, /run ID, artifact ID and head SHA must be exact/],
  ];
  for (const [mutation, expected] of mutations) {
    assert.throws(() => verify({ ...request, ...mutation }), expected, JSON.stringify(mutation));
  }
  for (const created_at of [job.started_at, job.completed_at]) {
    assert.deepEqual(verify({ ...request, ...changeArtifact({ created_at }) }), { ...evidence, staged_at: created_at });
  }

  const temp = mkdtempSync(path.join(tmpdir(), 'laneD-group2-staging-proof-'));
  t.after(() => rmSync(temp, { recursive: true, force: true }));
  const jobsJson = path.join(temp, 'jobs.json');
  const artifactJson = path.join(temp, 'artifact.json');
  writeFileSync(jobsJson, JSON.stringify(jobs));
  writeFileSync(artifactJson, JSON.stringify(artifact));
  const args = ['verify-staging-attempt', '--jobs-json', jobsJson, '--artifact-json', artifactJson,
    '--run-id', runId, '--artifact-id', artifactId, '--head-sha', headSha];
  assert.deepEqual(JSON.parse(succeeded(cli(...args))), evidence);
  writeFileSync(artifactJson, JSON.stringify({ ...artifact, expired: true }));
  const rejected = cli(...args);
  assert.equal(rejected.status, 1, rejected.stderr);
  assert.match(rejected.stderr, /staged artifact does not belong to this run/);
});
