import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { copyFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import ts from 'typescript';

import { readPin } from '../../scripts/build/stable_diffusion_cpp_pin.mjs';
import { LlamaWebGpuImageBridge } from '../../js/src/llama_webgpu_image_bridge.js';
import { createImageWorkerHost } from '../../js/src/image_worker_host.ts';
import { IMAGE_WORKER_METHODS } from '../../js/src/image_worker_protocol.ts';
import { SD_UPSTREAM } from '../../js/src/internal/sd_pin.ts';

// The image entry's public API (js/src/llama_webgpu_image_bridge.d.ts), its
// implementation and the worker protocol between them must agree.

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const read = (file) => readFileSync(path.join(rootDir, file), 'utf8');

function declaredMembers(className) {
  const file = 'js/src/llama_webgpu_image_bridge.d.ts';
  const source = ts.createSourceFile(file, read(file), ts.ScriptTarget.ES2022, true);
  const declaration = source.statements.find((node) => ts.isClassDeclaration(node) && node.name?.text === className);
  assert.ok(declaration, `${className} is declared`);
  const isStatic = (member) => (ts.getModifiers(member) || []).some((m) => m.kind === ts.SyntaxKind.StaticKeyword);
  return {
    methods: declaration.members.filter((m) => ts.isMethodDeclaration(m) && !isStatic(m)).map((m) => m.name.getText(source)).sort(),
    statics: declaration.members.filter(isStatic).map((m) => m.name.getText(source)).sort(),
  };
}

test('the class exposes exactly the declared methods and API version 1', () => {
  const { methods, statics } = declaredMembers('LlamaWebGpuImageBridge');
  const implemented = Object.getOwnPropertyNames(LlamaWebGpuImageBridge.prototype)
    .filter((name) => name !== 'constructor' && !name.startsWith('_'))
    .sort();
  assert.deepEqual(implemented, methods);
  assert.deepEqual(statics, ['imageGenerationApiVersion', 'supportsFullVaeDecode']);
  assert.equal(LlamaWebGpuImageBridge.imageGenerationApiVersion, 1);
  assert.equal(LlamaWebGpuImageBridge.supportsFullVaeDecode, true);
});

test('the facade calls only worker methods the host answers', async () => {
  const source = read('js/src/image_bridge.ts');
  const called = [...source.matchAll(/this\._call\('([A-Za-z]+)'/g)].map((match) => match[1]);
  assert.deepEqual([...new Set(called)].sort(), [...IMAGE_WORKER_METHODS].sort());

  const replies = [];
  const host = createImageWorkerHost((message) => replies.push(message));
  await host({ type: 'init', coreModuleUrl: 'data:text/javascript,', wasmUrl: '', cacheName: 'contract' });
  for (const [id, method] of [...IMAGE_WORKER_METHODS, 'nope'].entries()) {
    await host({ type: 'call', id, method, args: [] });
  }
  const unknown = replies.filter((reply) => reply.type === 'error' && /Unknown image worker method/.test(reply.error.message));
  assert.deepEqual(unknown.map((reply) => reply.id), [IMAGE_WORKER_METHODS.length]);
});

test('the capability report names the pinned stable-diffusion.cpp build', () => {
  const pin = readPin();
  assert.deepEqual({ ...SD_UPSTREAM }, {
    stableDiffusionNativeTag: pin.stable_diffusion_native_tag,
    tag: pin.upstream_tag,
    commit: pin.upstream_commit,
    ggmlCommit: pin.ggml_commit,
  });
});

test('only the image worker bundle loads a core, and the chat bundles never name the image assets', () => {
  const dynamicImports = (file) => (read(file).match(/\bimport\s*\(/g) || []).length;
  assert.equal(dynamicImports('js/llama_webgpu_image_bridge.js'), 0);
  assert.equal(dynamicImports('js/llama_webgpu_image_bridge_worker.js'), 1);
  for (const file of ['js/llama_webgpu_bridge.js', 'js/llama_webgpu_bridge_worker.js']) {
    assert.doesNotMatch(read(file), /sd_webgpu_core|llama_webgpu_image_bridge|LlamaWebGpuImageBridge/, file);
  }
  for (const file of ['js/llama_webgpu_image_bridge.js', 'js/llama_webgpu_image_bridge_worker.js']) {
    assert.doesNotMatch(read(file), /llama_webgpu_core\w*\.wasm|llama_webgpu_bridge_worker/, file);
  }
});

test('the declaration compiles for consumers and rejects misuse', () => {
  const temporaryDir = mkdtempSync(path.join(tmpdir(), 'llama-web-bridge-image-types-'));
  try {
    copyFileSync(path.join(rootDir, 'js/src/llama_webgpu_image_bridge.d.ts'), path.join(temporaryDir, 'image.d.ts'));
    writeFileSync(path.join(temporaryDir, 'tsconfig.json'), JSON.stringify({
      compilerOptions: {
        target: 'ES2022', module: 'ESNext', moduleResolution: 'Bundler', strict: true, noEmit: true, lib: ['ES2022', 'DOM'], types: [],
      },
      include: ['consumer.ts'],
    }));
    writeFileSync(path.join(temporaryDir, 'consumer.ts'), `
import { ImageGenerationError, LlamaWebGpuImageBridge } from './image.js';
import type { GeneratedImage, ImageGenerationCapabilities, ImageGenerationUnsupportedReason } from './image.js';

export const version: 1 = LlamaWebGpuImageBridge.imageGenerationApiVersion;
export const supportsFullVaeDecode: true = LlamaWebGpuImageBridge.supportsFullVaeDecode;
const bridge = new LlamaWebGpuImageBridge({ assetBaseUrl: '/bridge/', cacheName: 'images' });
export const capabilities: Promise<ImageGenerationCapabilities> = bridge.getImageGenerationCapabilities();
export const supported = async () => (await capabilities).supported === true;
export const fullVaeDecode = async (): Promise<boolean> => (await capabilities).fullVaeDecode === true;
export const legacyCapabilities: ImageGenerationCapabilities = {
  imageGenerationApiVersion: 1,
  supported: false,
  unsupportedReasons: ['WEBGPU_UNAVAILABLE'],
  adapter: null,
  crossOriginIsolated: true,
  worker: true,
  opfs: true,
  upstream: { stableDiffusionNativeTag: '', tag: '', commit: '', ggmlCommit: '' },
};
export const reason: ImageGenerationUnsupportedReason = 'SHADER_F16_UNAVAILABLE';
export const prefetched = bridge.prefetchImageModel('/m.gguf', { signal: new AbortController().signal, progressCallback: (p) => p.loaded + (p.total ?? 0) });
export const loaded = bridge.loadImageModel({ files: { model: '/m.gguf', taesd: '/taesd.safetensors' } });
export const image: Promise<GeneratedImage> = bridge.generateImage(
  { prompt: 'a fox', seed: 42, steps: 4, cfgScale: 1 },
  { onProgress: (p) => p.completed / p.total },
);
export const bytes: Promise<Uint8Array> = bridge.readImageModelRange('/m.gguf', 0, 4);
export const size: Promise<number | null> = bridge.imageModelSize('/m.gguf');
export const error = new ImageGenerationError('UNSUPPORTED', 'no', ['WEBGPU_UNAVAILABLE']);
export const quotaError = new ImageGenerationError('STORAGE_QUOTA_EXCEEDED', 'out of space');
bridge.cancelImageGeneration();
// @ts-expect-error the request needs a prompt.
bridge.generateImage({ seed: 1 });
// @ts-expect-error loads take model URLs, not bytes.
bridge.loadImageModel({ files: { model: new Uint8Array(1) } });
// @ts-expect-error unknown error code.
new ImageGenerationError('NOPE', 'no');
// @ts-expect-error unknown reason.
export const badReason: ImageGenerationUnsupportedReason = 'NO_GPU';
`);
    const compilation = spawnSync(process.execPath, [path.join(rootDir, 'node_modules/typescript/bin/tsc'), '-p', '.'], {
      cwd: temporaryDir, encoding: 'utf8',
    });
    assert.equal(compilation.status, 0, `${compilation.stdout}${compilation.stderr}`);
  } finally {
    rmSync(temporaryDir, { recursive: true, force: true });
  }
});
