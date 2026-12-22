import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import ts from 'typescript';

const root = new URL('../../', import.meta.url);
const cmake = readFileSync(new URL('CMakeLists.txt', root), 'utf8');
const publicConstructors = [
  'BlobWorkerBlockedError', 'CoreAssetError', 'CrossOriginIsolationError', 'EmbeddingError',
  'LlamaWebGpuBridge', 'ModelStagingError', 'ModelUnloadedError', 'MultimodalWorkerUnsupportedError',
  'RerankingError', 'SingleThreadCoreError', 'TextToSpeechStreamingUnsupportedError',
];
const publicNames = {
  'llama_webgpu_bridge.js': [...publicConstructors, 'enableBridgeWorkerHost'].sort(),
  'llama_webgpu_bridge_worker.js': [...publicConstructors, 'enableBridgeWorkerHost'].sort(),
  'llama_webgpu_image_bridge.js': ['ImageGenerationError', 'LlamaWebGpuImageBridge'],
  'llama_webgpu_image_bridge_worker.js': ['BlobWorkerBlockedError', 'ImageGenerationError'],
};
// `Error` marks a subclass that sets no name and inherits Error.prototype.name.
const textErrorNames = [
  'BlobWorkerBlockedError', 'CoreAssetError', 'CrossOriginIsolationError', 'EmbeddingError', 'Error',
  'Error', 'Error', 'ExternalReadRetry', 'ModelCacheEntryError', 'ModelStagingError',
  'ModelUnloadedError', 'MultimodalWorkerUnsupportedError', 'RerankingError', 'SingleThreadCoreError',
  'TextToSpeechStreamingUnsupportedError',
];
const errorNames = {
  'llama_webgpu_bridge.js': textErrorNames,
  'llama_webgpu_bridge_worker.js': textErrorNames,
  'llama_webgpu_image_bridge.js': ['ImageGenerationError'],
  'llama_webgpu_image_bridge_worker.js': ['BlobWorkerBlockedError', 'Error', 'Error', 'ImageGenerationError'],
};
const bundle = (file) => readFileSync(new URL(`js/${file}`, root), 'utf8');

function errorSubclassNames(code) {
  const names = [];
  const errorClasses = new Set(['Error', 'TypeError', 'RangeError']);
  function assignedName(node) {
    if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.EqualsToken
      && ts.isPropertyAccessExpression(node.left) && node.left.name.text === 'name'
      && node.left.expression.kind === ts.SyntaxKind.ThisKeyword) {
      assert.ok(ts.isStringLiteralLike(node.right), 'error names must be string literals');
      return node.right.text;
    }
    return ts.forEachChild(node, assignedName);
  }
  function visit(node) {
    if (ts.isClassLike(node)) {
      const parent = node.heritageClauses?.[0].types[0].expression.getText();
      if (errorClasses.has(parent)) {
        if (node.name) errorClasses.add(node.name.text);
        names.push(ts.forEachChild(node, assignedName) ?? 'Error');
      }
    }
    ts.forEachChild(node, visit);
  }
  visit(ts.createSourceFile('bundle.js', code, ts.ScriptTarget.ESNext, true));
  return names.sort();
}

test('WebGPU reranking is off by default', () => {
  assert.match(cmake, /^option\(LLAMADART_WEBGPU_ENABLE_GPU_RERANKING "[^"]+" OFF\)$/m);
});

test('Release sizes model and bridge code while leaving CPU kernels at CMake defaults', () => {
  const targets = cmake.match(/foreach\(target IN ITEMS ([^)]+)\)\s+target_compile_options\(\$\{target\} PRIVATE "\$<\$<CONFIG:Release>:-Os>"\)/);
  assert.ok(targets, 'missing per-target Release -Os options');
  assert.deepEqual(targets[1].split(/\s+/).sort(), [
    'ggml-webgpu', 'llama', 'llama-common', 'llama-common-base', 'llama_webgpu_core', 'mtmd',
  ]);
  assert.match(cmake, /target_link_options\(llama_webgpu_core PRIVATE "\$<\$<CONFIG:Release>:-Os>"\s+\$\{LLAMADART_WEBGPU_LINK_OPTIONS\}\)/);
  assert.doesNotMatch(cmake, /CMAKE_(?:C|CXX)_FLAGS_RELEASE|add_compile_options\([^)]*-O[sz]|target_compile_options\(ggml-(?:cpu|base)[^)]*-O[sz]/);
});

test('the bridge leaves upstream ggml-webgpu exception flags intact for unwind cleanup', () => {
  const commands = cmake.replace(/^\s*#.*$/gm, '');
  assert.match(commands, /set\(GGML_WEBGPU ON CACHE BOOL "" FORCE\)/);
  assert.match(commands, /set\(GGML_WEBGPU_JSPI OFF CACHE BOOL "" FORCE\)/);
  assert.match(commands, /add_subdirectory\("\$\{LLAMA_CPP_DIR\}" "\$\{CMAKE_BINARY_DIR\}\/llama_cpp"\)/);
  assert.doesNotMatch(commands, /-(?:f(?:no-)?(?:wasm-)?)?exceptions\b/);
});

for (const file of ['llama_webgpu_bridge.js', 'llama_webgpu_bridge_worker.js']) {
  test(`${file} is minified and keeps the core import hints`, () => {
    const code = readFileSync(new URL(`js/${file}`, root), 'utf8');
    assert.ok(Buffer.byteLength(code) < 288 * 1024, 'expected a minified bundle below 288 KiB');
    assert.match(code, /\bimport\(\/\* @vite-ignore \*\/ \/\* webpackIgnore: true \*\/\s*[$\w]+\)/);
  });
}

test('the build leaves global keepNames off', () => {
  const build = readFileSync(new URL('scripts/build/build_js_bridge.mjs', root), 'utf8');
  assert.match(build, /\bkeepNames: false,/);
});

for (const [file, expected] of Object.entries(publicNames)) {
  test(`${file} defines .name only for its public constructors and functions`, () => {
    const code = bundle(file);
    // A second definition means esbuild's own keepNames helper is back.
    assert.equal(code.split('"name",{value:').length - 1, 1, 'expected one name helper');
    const [, helper] = code.match(
      /function ([$\w]+)\(([$\w]+),([$\w]+)\)\{return Object\.defineProperty\(\2,"name",\{value:\3,configurable:!0\}\)\}/,
    ) ?? assert.fail('missing keepPublicName');
    const call = new RegExp(`(?<![$\\w.])${helper.replaceAll('$', '\\$')}\\([$\\w]+,"([$\\w]+)"\\)`, 'g');
    assert.deepEqual([...code.matchAll(call)].map((match) => match[1]).sort(), expected);
  });

  test(`${file} keeps the exact name of every error class`, () => {
    const code = bundle(file);
    assert.deepEqual(errorSubclassNames(code), errorNames[file]);
    // Worker replies and the Dart consumer match these on plain Error objects.
    if (!file.includes('image')) assert.match(code, /name:"ModelTransferLengthError"/);
    assert.match(code, /\.name="AbortError"/);
  });
}

for (const file of ['llama_webgpu_bridge.js', 'llama_webgpu_image_bridge.js']) {
  test(`${file} preserves the name of every export`, async () => {
    const exports = await import(new URL(`js/${file}`, root));
    assert.deepEqual(Object.keys(exports).sort(), publicNames[file]);
    for (const [name, value] of Object.entries(exports)) {
      assert.deepEqual(Object.getOwnPropertyDescriptor(value, 'name'), {
        value: name, writable: false, enumerable: false, configurable: true,
      });
    }
  });
}

test('exported error instances report their class name', async () => {
  const bridge = await import(new URL('js/llama_webgpu_bridge.js', root));
  const image = await import(new URL('js/llama_webgpu_image_bridge.js', root));
  const instances = {
    BlobWorkerBlockedError: new bridge.BlobWorkerBlockedError('script', 'm'),
    CoreAssetError: new bridge.CoreAssetError('code', 'm', { asset: 'loader' }),
    CrossOriginIsolationError: new bridge.CrossOriginIsolationError('m'),
    EmbeddingError: new bridge.EmbeddingError('code', 'm'),
    ImageGenerationError: new image.ImageGenerationError('code', 'm'),
    ModelStagingError: new bridge.ModelStagingError('code', 'm'),
    ModelUnloadedError: new bridge.ModelUnloadedError(),
    RerankingError: new bridge.RerankingError('RERANKING_FAILED', 'm'),
    SingleThreadCoreError: new bridge.SingleThreadCoreError('m'),
    TextToSpeechStreamingUnsupportedError: new bridge.TextToSpeechStreamingUnsupportedError(),
    MultimodalWorkerUnsupportedError: new bridge.MultimodalWorkerUnsupportedError(),
  };
  for (const [name, error] of Object.entries(instances)) {
    assert.equal(error.name, name);
  }
});

test('the standalone worker retains the same constructor name metadata', () => {
  const code = bundle('llama_webgpu_bridge_worker.js');
  for (const name of publicConstructors) {
    // The standalone worker installs the host without exporting its constructors.
    assert.ok(new RegExp(`,\\s*"${name}"\\s*\\)`).test(code), `missing worker name for ${name}`);
  }
});
