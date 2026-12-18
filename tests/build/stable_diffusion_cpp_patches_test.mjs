import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { parsePin, readPin } from '../../scripts/build/stable_diffusion_cpp_pin.mjs';
import { applySeries, loadSeries, verifyReleaseLinks } from '../../scripts/build/stable_diffusion_cpp_patches.mjs';

const root = fileURLToPath(new URL('../..', import.meta.url));
const seriesDir = path.join(root, 'patches/stable-diffusion.cpp');
const marker = 'patched header marker';
const header = 'struct info {\n    unsigned offset;\n};\nconst char * name = "old";\n';
const headerPatch = `--- a/src/io/reader.h
+++ b/src/io/reader.h
@@ -2,1 +2,1 @@
-    unsigned offset;
+    unsigned long long offset;
@@ -4,1 +4,1 @@
-const char * name = "old";
+const char * name = "${marker}";
`;

function fixture(t, files) {
  const dir = mkdtempSync(path.join(tmpdir(), 'sd-cpp-patches-test-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const upstream = path.join(dir, 'upstream');
  const patches = path.join(dir, 'patches');
  mkdirSync(patches);
  const all = {
    'src/io/reader.h': header,
    'src/io/reader.cpp': '#include "reader.h"\nint read_all() { return 0; }\n',
    'src/io/other.cpp': '#include "other.h"\n',
    'src/io/other.h': '// unrelated\n',
    ...files,
  };
  for (const [relative, text] of Object.entries(all)) {
    if (text === null) continue;
    mkdirSync(path.dirname(path.join(upstream, relative)), { recursive: true });
    writeFileSync(path.join(upstream, relative), text);
  }
  writeFileSync(path.join(patches, '0001-reader-offset.patch'), headerPatch);
  writeFileSync(path.join(patches, 'series.json'), JSON.stringify({
    patches: [{
      file: '0001-reader-offset.patch',
      target: 'stable-diffusion',
      tracking: 'https://github.com/leehack/llama-web-bridge/issues/TRACKING-ISSUE-PENDING',
      upstream: 'https://github.com/leejet/stable-diffusion.cpp/issues/UPSTREAM-ISSUE-PENDING',
      wasm_marker: marker,
    }],
  }));
  return { dir, upstream, patches };
}

test('the series names the owner issues and pins each patch to its upstream source', () => {
  const pin = readPin();
  const series = loadSeries();
  assert.deepEqual(series.map(({ file }) => file),
    ['0001-gguf-tensor-offset-uint64.patch', '0002-loader-calling-thread.patch', '0003-webgpu-copy-2d-dispatch.patch',
      '0004-webgpu-clamp-max-buffer-size.patch', '0005-webgpu-require-subgroup-id.patch']);
  verifyReleaseLinks();
  for (const entry of series) {
    const upstreamPath = entry.target === 'ggml-webgpu'
      ? `leejet/ggml/blob/${pin.ggml_commit}/src/ggml-webgpu/`
      : `leejet/stable-diffusion.cpp/blob/${pin.upstream_commit}/`;
    assert.ok(entry.upstream.startsWith(`https://github.com/${upstreamPath}`),
      `${entry.file} must link the pinned upstream commit`);
  }
});

test('patch 0001 reads GGUF tensor offsets as 64 bits', () => {
  const added = readFileSync(path.join(seriesDir, '0001-gguf-tensor-offset-uint64.patch'), 'utf8');
  assert.match(added, /^-    size_t offset;$/m);
  assert.match(added, /^\+    uint64_t offset;$/m);
  assert.match(added, /^\+.*"read 64-bit GGUF tensor offset failed"/m);
});

test('patch 0002 loads tensors on the calling thread on Emscripten', () => {
  const added = readFileSync(path.join(seriesDir, '0002-loader-calling-thread.patch'), 'utf8')
    .split('\n').filter((line) => line.startsWith('+')).map((line) => line.slice(1)).join('\n');
  assert.match(added, /#ifdef __EMSCRIPTEN__[\s\S]*n_threads = 1;[\s\S]*#endif/);
  assert.match(added, /if \(n_threads == 1\) \{\s+load_worker\(\);\s+\} else \{/);
});

test('the copy shader uses the same flattened index for bounds, input and output', () => {
  const { file, wasm_marker: marker } = loadSeries().find(({ file }) => file === '0003-webgpu-copy-2d-dispatch.patch');
  const added = readFileSync(path.join(seriesDir, file), 'utf8')
    .split('\n').filter((line) => line.startsWith('+')).map((line) => line.slice(1)).join('\n');
  assert.ok(added.includes('@builtin(num_workgroups) num_wg: vec3<u32>'));
  assert.ok(added.includes(marker));
  assert.match(added, /if \(linear_cpy_index >= params\.ne\)/);
  assert.match(added, /var i = linear_cpy_index;/);
  assert.match(added, /var j = linear_cpy_index;/);
});

const webgpuSource = 'ggml/src/ggml-webgpu/ggml-webgpu.cpp';
const webgpuPatches = ['0004-webgpu-clamp-max-buffer-size.patch', '0005-webgpu-require-subgroup-id.patch'];
const addedLines = (file) => readFileSync(path.join(seriesDir, file), 'utf8')
  .split('\n').filter((line) => line.startsWith('+') && !line.startsWith('+++')).map((line) => line.slice(1)).join('\n');
const beforeLines = (file) => readFileSync(path.join(seriesDir, file), 'utf8')
  .split('\n@@ ').slice(1)
  .flatMap((hunk) => hunk.split('\n').slice(1).filter((line) => /^[ -]/.test(line)).map((line) => line.slice(1)));

test('patch 0004 clamps the WebGPU buffer limit to the address space', () => {
  const [file] = webgpuPatches;
  const entry = loadSeries().find((patch) => patch.file === file);
  assert.equal(entry?.target, 'ggml-webgpu');
  assert.equal(entry.tracking, 'https://github.com/leehack/llama-web-bridge/issues/443');
  assert.ok(!('upstream_fix' in entry), 'no upstream repair is known');
  const added = addedLines(file);
  assert.match(added, /static inline size_t ggml_webgpu_limit_to_size_t\(uint64_t limit\) \{\n    const size_t max_size = SIZE_MAX & ~static_cast<size_t>\(WEBGPU_STORAGE_BUF_BINDING_MULT - 1\);\n    return limit > static_cast<uint64_t>\(max_size\) \? max_size : static_cast<size_t>\(limit\);\n\}/);
  assert.match(added, /const uint64_t reported = dev_ctx->webgpu_global_ctx->capabilities\.limits\.maxBufferSize;/);
  assert.match(added, /const size_t\s+limit\s+= ggml_webgpu_limit_to_size_t\(reported\);/);
  assert.match(added, /\n    return limit;/);
  assert.doesNotMatch(added, /^\s*#\s*(?:if|ifdef|ifndef|elif|else)\b/m,
    'the clamp and its marker must be compiled into every core, not only where SIZE_MAX truncates');
  assert.match(added, /const size_t max_bind_size = ggml_webgpu_limit_to_size_t\(ctx->capabilities\.limits\.maxStorageBufferBindingSize\);/);
  assert.match(added, /const size_t max_binding_size = ggml_webgpu_limit_to_size_t\(ctx->capabilities\.limits\.maxStorageBufferBindingSize\);/);
  assert.ok(added.includes(entry.wasm_marker));
});

test('patch 0005 requires the WGSL subgroup_id feature before enabling subgroups', () => {
  const [, file] = webgpuPatches;
  const entry = loadSeries().find((patch) => patch.file === file);
  assert.equal(entry?.target, 'ggml-webgpu');
  assert.equal(entry.tracking, 'https://github.com/leehack/llama-web-bridge/issues/443');
  const added = addedLines(file);
  assert.match(added, /HasWGSLLanguageFeature\(\s*wgpu::WGSLLanguageFeatureName::SubgroupId\)/);
  assert.match(added, /capabilities\.supports_subgroups = has_subgroups && has_subgroup_id;/);
  assert.ok(added.includes(entry.wasm_marker));
});

test('the WebGPU patches apply in order to one source and retire only when upstream gates both subgroup features', (t) => {
  const entries = webgpuPatches.map((file) => loadSeries().find((patch) => patch.file === file));
  const dir = mkdtempSync(path.join(tmpdir(), 'sd-cpp-webgpu-patches-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const upstream = path.join(dir, 'upstream');
  const patches = path.join(dir, 'patches');
  mkdirSync(path.dirname(path.join(upstream, webgpuSource)), { recursive: true });
  mkdirSync(patches);
  for (const file of webgpuPatches) writeFileSync(path.join(patches, file), readFileSync(path.join(seriesDir, file)));
  writeFileSync(path.join(patches, 'series.json'), JSON.stringify({ patches: entries }));
  const source = webgpuPatches.flatMap(beforeLines).join('\n') + '\n';
  const target = path.join(upstream, webgpuSource);
  writeFileSync(target, source);

  const { applied, satisfiedPatches } = applySeries(upstream, patches);
  assert.deepEqual(applied.map(({ file }) => file), webgpuPatches);
  assert.deepEqual(satisfiedPatches, webgpuPatches);
  const { text } = applied[1];
  assert.ok(entries.every(({ wasm_marker: marker }) => text.includes(marker)));
  assert.match(text, /\n    return limit;/);
  assert.doesNotMatch(text, /size_t\s+max_bind(?:ing)?_size\s+= ctx->capabilities\.limits\.maxStorageBufferBindingSize;/,
    'a 2^32 maxStorageBufferBindingSize must not be stored in a 32-bit size_t unclamped');
  assert.equal(text.match(/ggml_webgpu_limit_to_size_t\(/g).length, 4);
  assert.match(text, /capabilities\.supports_subgroups = has_subgroups && has_subgroup_id;/);
  assert.ok(!applied[0].text.includes(entries[1].wasm_marker));

  const assignment = '    ctx->webgpu_global_ctx->capabilities.supports_subgroups =';
  const adapterCheck = 'ctx->webgpu_global_ctx->adapter.HasFeature(wgpu::FeatureName::Subgroups)';
  const languageCheck = 'ctx->webgpu_global_ctx->instance.HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId)';
  const gatedAssignment = `${assignment}\n        ${adapterCheck} &&\n        ${languageCheck};\n`;
  for (const unrelated of [
    `    const bool has_subgroup_id =\n        ${languageCheck};\n`,
    `    const bool both =\n        ${adapterCheck} &&\n        ${languageCheck};\n`,
    gatedAssignment.trimEnd().replace(/^/gm, '// ') + '\n',
  ]) {
    writeFileSync(target, source + unrelated);
    assert.deepEqual(applySeries(upstream, patches).applied.map(({ file }) => file), webgpuPatches, unrelated);
  }

  const upstreamFix = entries[1].upstream_fix;
  assert.ok(upstreamFix.startsWith(`\n${assignment}\n`));
  assert.ok(upstreamFix.includes(adapterCheck));
  assert.ok(upstreamFix.includes(languageCheck));

  const fixed = source.replace(`${assignment}\n        ${adapterCheck};\n`, gatedAssignment);
  assert.notEqual(fixed, source);
  writeFileSync(target, fixed);
  const retired = applySeries(upstream, patches);
  assert.deepEqual(retired.applied.map(({ file }) => file), [webgpuPatches[0]]);
  assert.deepEqual(retired.skipped, []);
  assert.deepEqual(retired.satisfiedPatches, webgpuPatches);
  assert.ok(retired.applied[0].text.includes(gatedAssignment));
  assert.ok(!retired.applied[0].text.includes(entries[1].wasm_marker));
});

test('the patch tool stages WebGPU shader changes for the embedder without rewriting the upstream file', (t) => {
  const { dir, upstream, patches } = fixture(t);
  const relative = 'ggml/src/ggml-webgpu/wgsl-shaders/sample.wgsl';
  const original = path.join(upstream, relative);
  mkdirSync(path.dirname(original), { recursive: true });
  writeFileSync(original, 'let index = gid.x;\n');
  const entry = {
    file: '0002-sample-copy.patch',
    target: 'ggml-webgpu',
    tracking: 'https://github.com/leehack/llama-web-bridge/issues/387',
    upstream: `https://github.com/leejet/ggml/blob/${'a'.repeat(40)}/src/ggml-webgpu/wgsl-shaders/sample.wgsl#L1`,
    wasm_marker: 'let index = gid.x + gid.y;',
    upstream_fix: 'let upstream_index = gid.x + gid.y;',
  };
  const seriesPath = path.join(patches, 'series.json');
  const series = JSON.parse(readFileSync(seriesPath, 'utf8'));
  series.patches.push(entry);
  writeFileSync(seriesPath, JSON.stringify(series));
  writeFileSync(path.join(patches, entry.file), `--- a/${relative}
+++ b/${relative}
@@ -1 +1 @@
-let index = gid.x;
+${entry.wasm_marker}
`);
  const output = path.join(dir, 'patched');
  const configure = (...options) => spawnSync(process.execPath, [
    path.join(root, 'scripts/build/stable_diffusion_cpp_patches.mjs'), ...options, 'configure', upstream, patches, output,
  ], { encoding: 'utf8' });
  const result = configure();
  assert.equal(result.status, 0, result.stderr);
  const { webgpuShaders, replacements, satisfiedPatches } = JSON.parse(result.stdout);
  assert.deepEqual(webgpuShaders, [relative]);
  assert.deepEqual(replacements, [{ relative: 'src/io/reader.cpp', target: 'stable-diffusion' }]);
  assert.equal(readFileSync(path.join(output, relative), 'utf8'), entry.wasm_marker + '\n');
  assert.equal(readFileSync(original, 'utf8'), 'let index = gid.x;\n');
  const appliedPatches = [series.patches[0].file, entry.file];
  assert.deepEqual(satisfiedPatches, appliedPatches);

  writeFileSync(original, entry.upstream_fix + '\n');
  const alreadyFixed = configure();
  assert.equal(alreadyFixed.status, 0, alreadyFixed.stderr);
  const fixedConfiguration = JSON.parse(alreadyFixed.stdout);
  assert.deepEqual(fixedConfiguration.webgpuShaders, []);
  assert.deepEqual(fixedConfiguration.satisfiedPatches, appliedPatches);

  writeFileSync(original, 'let index = gid.y;\n');
  const skipped = configure('--qualification');
  assert.equal(skipped.status, 0, skipped.stderr);
  assert.match(skipped.stderr, /Skipped 0002-sample-copy\.patch/);
  const skippedConfiguration = JSON.parse(skipped.stdout);
  assert.deepEqual(skippedConfiguration.webgpuShaders, []);
  assert.deepEqual(skippedConfiguration.satisfiedPatches, [series.patches[0].file]);

  entry.target = 'stable-diffusion';
  entry.upstream = `https://github.com/leejet/stable-diffusion.cpp/blob/${'a'.repeat(40)}/src/placeholder.cpp#L1`;
  writeFileSync(seriesPath, JSON.stringify(series));
  assert.match(configure().stderr, /WebGPU shader patches must use the ggml-webgpu target/);
});

test('the series applies to the pinned stable-diffusion.cpp checkout', { skip: !process.env.SD_CPP_DIR }, () => {
  const { applied, includers } = applySeries(process.env.SD_CPP_DIR);
  assert.deepEqual(applied.map(({ file }) => file), loadSeries().map(({ file }) => file));
  assert.deepEqual(includers.map(({ relative }) => relative), ['src/model_io/gguf_io.cpp']);
});

test('a patched header compiles its same-directory includers from the patched copy', (t) => {
  const f = fixture(t);
  const { applied, includers, sources } = applySeries(f.upstream, f.patches);
  assert.equal(applied[0].relative, 'src/io/reader.h');
  assert.deepEqual(includers.map(({ relative, target }) => [relative, target]), [['src/io/reader.cpp', 'stable-diffusion']]);
  assert.deepEqual(sources, ['src/io/reader.h', 'src/io/reader.cpp']);
  assert.equal(readFileSync(path.join(f.upstream, 'src/io/reader.h'), 'utf8'), header);
});

for (const [name, files, pattern] of [
  ['an includer in another directory', { 'src/model/use.cpp': '#include "io/reader.h"\n' }, /src\/model\/use\.cpp includes io\/reader\.h/],
  ['an angle-bracket include', { 'src/io/angle.cpp': '#include <reader.h>\n' }, /src\/io\/angle\.cpp includes reader\.h/],
  ['a header that includes it', { 'src/io/wrapper.h': '#  include "reader.h"\n' }, /src\/io\/wrapper\.h includes reader\.h/],
  ['no includer', { 'src/io/reader.cpp': 'int read_all() { return 0; }\n' }, /no translation unit includes src\/io\/reader\.h/],
]) {
  test(`a patched header is refused with ${name}`, (t) => {
    const f = fixture(t, files);
    assert.throws(() => applySeries(f.upstream, f.patches), pattern);
  });
}

test('CMake compiles the includer next to the patched header', (t) => {
  const f = fixture(t);
  const build = path.join(f.dir, 'build');
  const project = path.join(f.dir, 'project');
  mkdirSync(project);
  writeFileSync(path.join(f.upstream, 'CMakeLists.txt'),
    'add_library(stable-diffusion STATIC src/io/reader.cpp src/io/other.cpp src/io/reader.h)\n'
    + 'target_include_directories(stable-diffusion PUBLIC src)\n');
  writeFileSync(path.join(project, 'CMakeLists.txt'), `cmake_minimum_required(VERSION 3.20)
project(sd_patch_fixture CXX)
add_subdirectory("${f.upstream}" upstream)
include("${root}/cmake/source_patches.cmake")
llamadart_apply_source_patches("stable-diffusion.cpp" "${root}/scripts/build/stable_diffusion_cpp_patches.mjs"
    "${f.upstream}" "${f.patches}" "\${CMAKE_BINARY_DIR}/stable-diffusion.cpp-patched" "")
if (NOT "0001-reader-offset.patch" IN_LIST LLAMADART_SATISFIED_PATCHES)
    message(FATAL_ERROR "Patch status is missing from the caller scope")
endif()
`);
  const configured = spawnSync('cmake', ['-S', project, '-B', build, '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'], { encoding: 'utf8' });
  if (configured.error?.code === 'ENOENT') {
    t.skip('cmake is not available on PATH');
    return;
  }
  assert.equal(configured.status, 0, configured.stderr);
  assert.match(configured.stdout, /stable-diffusion\.cpp patches: stable-diffusion compiles patched src\/io\/reader\.cpp/);
  const patched = path.join(build, 'stable-diffusion.cpp-patched');
  assert.match(readFileSync(path.join(patched, 'src/io/reader.h'), 'utf8'), /unsigned long long offset;/);
  const files = JSON.parse(readFileSync(path.join(build, 'compile_commands.json'), 'utf8')).map(({ file }) => file).sort();
  assert.deepEqual(files, [path.join(f.upstream, 'src/io/other.cpp'), path.join(patched, 'src/io/reader.cpp')].sort());
  const preprocessed = spawnSync('c++', ['-E', '-I', path.join(f.upstream, 'src'), path.join(patched, 'src/io/reader.cpp')], { encoding: 'utf8' });
  if (preprocessed.error?.code !== 'ENOENT') {
    assert.equal(preprocessed.status, 0, preprocessed.stderr);
    assert.match(preprocessed.stdout, new RegExp(marker));
  }
});

test('the pin names one stable-diffusion-native release, its upstream tag and commits', () => {
  const pin = readPin();
  assert.deepEqual(Object.keys(pin), ['stable_diffusion_native_tag', 'upstream_tag', 'upstream_commit', 'ggml_commit']);
  const text = readFileSync(path.join(root, 'stable_diffusion_cpp.version'), 'utf8');
  for (const broken of [
    text.replace(/^upstream_tag=master-(\d+)-[0-9a-f]{7}$/m, 'upstream_tag=master-$1-0000000'),
    text.replace(/^ggml_commit=.*\n/m, ''),
    text + 'ggml_commit=' + pin.ggml_commit + '\n',
    text.replace('upstream_commit=', 'upstream_commit= '),
    text + 'extra=value\n',
  ]) {
    assert.throws(() => parsePin(broken), /stable_diffusion_cpp\.version/);
  }
});
