import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtemp, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = fileURLToPath(new URL('../..', import.meta.url));
const builder = path.join(root, 'scripts/build/build_js_bridge.mjs');

async function versionFrom(bridgeUrl, t) {
  t.mock.method(globalThis, 'fetch', () => assert.fail('reading the bridge version fetched a resource'));
  globalThis.window = {};
  try {
    const { LlamaWebGpuBridge } = await import(bridgeUrl);
    assert.equal(window.LlamaWebGpuBridge, LlamaWebGpuBridge);
    return LlamaWebGpuBridge.version;
  } finally {
    delete globalThis.window;
  }
}

test('the checked-in development entry has no release version', async (t) => {
  const bridgeUrl = new URL('../../js/llama_webgpu_bridge.js', import.meta.url);
  assert.equal(await versionFrom(bridgeUrl, t), undefined);
});

for (const releaseTag of ['v3.18.42', 'b1234']) {
  test(`the release ESM and window entries expose ${releaseTag} without a core`, async (t) => {
    const outDir = await mkdtemp(path.join(tmpdir(), 'bridge-build-version-'));
    t.after(() => rm(outDir, { recursive: true, force: true }));
    const built = spawnSync(process.execPath, [
      builder, '--release-tag', releaseTag, '--out-dir', outDir,
    ], { cwd: root, encoding: 'utf8' });
    assert.equal(built.status, 0, built.stderr);
    // The candidate and npm package accept exactly these wrappers.
    assert.deepEqual((await readdir(outDir)).sort(), [
      'llama_webgpu_bridge.d.ts', 'llama_webgpu_bridge.js', 'llama_webgpu_bridge_worker.js',
      'llama_webgpu_image_bridge.d.ts', 'llama_webgpu_image_bridge.js', 'llama_webgpu_image_bridge_worker.js',
    ]);
    const bridgeUrl = pathToFileURL(path.join(outDir, 'llama_webgpu_bridge.js'));
    assert.equal(await versionFrom(bridgeUrl, t), releaseTag);
  });
}

test('version stamping rejects noncanonical, oversized or suffixed release tags', async (t) => {
  const outDir = await mkdtemp(path.join(tmpdir(), 'bridge-build-version-invalid-'));
  t.after(() => rm(outDir, { recursive: true, force: true }));
  for (const releaseTag of [
    '3.18.42', 'v03.18.42', 'v3.18.42-1', 'b01', 'v9007199254740992.0.0', 'v3.18.42\n',
  ]) {
    const built = spawnSync(process.execPath, [
      builder, '--release-tag', releaseTag, '--out-dir', outDir,
    ], { cwd: root, encoding: 'utf8' });
    assert.equal(built.status, 1);
    assert.match(built.stderr, /Expected an unsuffixed canonical bridge release tag/);
  }
});
