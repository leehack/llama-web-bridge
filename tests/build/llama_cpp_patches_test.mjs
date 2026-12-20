import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { applySeries, loadSeries, verifyMarkers, verifyReleaseLinks } from '../../scripts/build/llama_cpp_patches.mjs';

const root = fileURLToPath(new URL('../..', import.meta.url));
const patchFile = '0001-edit-upload.patch';
const sourceFile = 'src/upload.cpp';
const marker = 'flushing upload batch';
const original = 'int head;\nint old_a;\nint separator;\nint old_b;\nint tail;\n';
const patch = `--- a/${sourceFile}
+++ b/${sourceFile}
@@ -1,2 +1,2 @@
 int head;
-int old_a;
+int new_a;
@@ -4,2 +4,2 @@
-int old_b;
+const char * name = "${marker}";
 int tail;
`;

function fixture(t, { source = original, diff = patch, entry = {} } = {}) {
  const dir = mkdtempSync(path.join(tmpdir(), 'llama-cpp-patches-test-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const upstream = path.join(dir, 'upstream');
  const patches = path.join(dir, 'patches');
  const target = path.join(upstream, sourceFile);
  mkdirSync(path.dirname(target), { recursive: true });
  mkdirSync(patches);
  writeFileSync(target, source);
  writeFileSync(path.join(patches, patchFile), diff);
  const series = [{
    file: patchFile,
    target: 'ggml-webgpu',
    tracking: 'https://github.com/leehack/llama-web-bridge/issues/TRACKING-ISSUE-PENDING',
    upstream: 'https://github.com/ggml-org/llama.cpp/issues/UPSTREAM-ISSUE-PENDING',
    wasm_marker: marker,
    ...entry,
  }];
  writeFileSync(path.join(patches, 'series.json'), JSON.stringify({ patches: series }));
  return { dir, upstream, target, patches };
}

test('unique whole-line hunks apply at shifted offsets without editing upstream', (t) => {
  const source = 'int extra;\n' + original;
  const f = fixture(t, { source });
  const result = applySeries(f.upstream, f.patches);
  assert.equal(result.applied[0].text, source.replace('old_a', 'new_a')
    .replace('int old_b;', `const char * name = "${marker}";`));
  assert.equal(readFileSync(f.target, 'utf8'), source);
});

for (const [name, source, count] of [
  ['missing context', original.replace('int old_b;', 'int foreign;'), 0],
  ['duplicate context', original + 'int old_b;\nint tail;\n', 2],
  ['context inside a line', original.replace('int old_b;', '// int old_b;'), 0],
]) {
  test(`${name} fails strict and skips the whole patch for qualification`, (t) => {
    const f = fixture(t, { source });
    assert.throws(() => applySeries(f.upstream, f.patches), new RegExp(`matches ${count} times`));
    const result = applySeries(f.upstream, f.patches, { qualification: true });
    assert.deepEqual(result.applied, []);
    assert.match(result.skipped[0], new RegExp(`matches ${count} times`));
    assert.equal(readFileSync(f.target, 'utf8'), source);
  });
}

test('CMake uses the patched copy and warns only during qualification on a source mismatch', (t) => {
  const f = fixture(t);
  const build = path.join(f.dir, 'build');
  const cmakeSource = path.join(f.dir, 'project');
  mkdirSync(cmakeSource);
  writeFileSync(path.join(f.upstream, 'CMakeLists.txt'), 'add_library(ggml-webgpu STATIC src/upload.cpp)\n');
  writeFileSync(path.join(cmakeSource, 'CMakeLists.txt'), `cmake_minimum_required(VERSION 3.20)
project(patch_fixture CXX)
set(LLAMA_CPP_DIR "${f.upstream}")
add_subdirectory("${f.upstream}" upstream)
include("${root}/cmake/llama_cpp_patches.cmake")
llamadart_apply_llama_cpp_patches("${root}" "${f.patches}")
`);
  const config = (qualification) => spawnSync('cmake', ['-S', cmakeSource, '-B', build,
    `-DLLAMADART_LLAMA_CPP_PATCH_QUALIFICATION=${qualification}`, '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'], { encoding: 'utf8' });
  const applied = config('OFF');
  if (applied.error?.code === 'ENOENT') {
    t.skip('cmake is not available on PATH');
    return;
  }
  assert.ifError(applied.error);
  assert.equal(applied.status, 0, applied.stderr);
  assert.match(applied.stdout, /ggml-webgpu compiles patched src\/upload\.cpp/);
  assert.equal(readFileSync(f.target, 'utf8'), original);
  assert.match(readFileSync(path.join(build, 'llama.cpp-patched', sourceFile), 'utf8'), /int new_a;/);
  const sources = JSON.parse(readFileSync(path.join(build, 'compile_commands.json'), 'utf8'));
  assert.deepEqual(sources.map(({ file }) => file), [path.join(build, 'llama.cpp-patched', sourceFile)]);
  writeFileSync(f.target, original.replace('int old_b;', 'int foreign;'));
  const strict = config('OFF');
  assert.equal(strict.status, 1, strict.stderr);
  assert.match(strict.stderr, /CMake Error[\s\S]*matches 0\s+times/);
  const permissive = config('ON');
  assert.equal(permissive.status, 0, permissive.stderr);
  assert.match(permissive.stderr, /CMake Warning[\s\S]*matches 0\s+times/);
  assert.doesNotMatch(permissive.stdout, /compiles patched/);
});

test('series schema requires owner/upstream links and a marker', (t) => {
  for (const entry of [
    { tracking: 'https://github.com/another/repo/issues/1' },
    { tracking: undefined }, { upstream: undefined },
    { wasm_marker: '' }, { target: 'one;other' }, { extra: 'typo' },
  ]) {
    const f = fixture(t, { entry });
    assert.throws(() => loadSeries(f.patches), /series\.json/);
  }
  assert.ok(loadSeries(path.join(root, 'patches/llama.cpp')).length > 0);
});

test('refuses malformed hunks and edits outside existing C/C++ sources even for qualification', (t) => {
  for (const diff of [
    patch.replace('@@ -1,2 +1,2 @@', '@@ -1,3 +1,2 @@'),
    patch.replaceAll(sourceFile, 'src/upload.h'),
    patch.replaceAll(sourceFile, '../upload.cpp'),
    patch + patch,
  ]) {
    const f = fixture(t, { diff });
    assert.throws(() => applySeries(f.upstream, f.patches, { qualification: true }), /0001-edit-upload/);
  }
});

test('every requested Wasm must carry each active patch marker', (t) => {
  const f = fixture(t);
  const { applied } = applySeries(f.upstream, f.patches);
  const withMarker = path.join(f.dir, 'with.wasm');
  const withoutMarker = path.join(f.dir, 'without.wasm');
  writeFileSync(withMarker, '\0asm\x01\0\0\0' + marker);
  writeFileSync(withoutMarker, '\0asm\x01\0\0\0');
  verifyMarkers(applied, [withMarker]);
  assert.throws(() => verifyMarkers(applied, [withMarker, withoutMarker]), /without\.wasm.*0001-edit-upload/);
});

test('a marker already present upstream cannot certify an applied patch', (t) => {
  const f = fixture(t, { source: original + `// ${marker}\n` });
  assert.throws(() => applySeries(f.upstream, f.patches, { qualification: true }), /marker already present/);
});

test('retirement applies only when the untouched source contains the upstream fix', (t) => {
  const upstreamFix = 'int upstream_batches_uploads;';
  const f = fixture(t, { entry: { upstream_fix: upstreamFix } });
  assert.equal(applySeries(f.upstream, f.patches).applied.length, 1);
  writeFileSync(f.target, upstreamFix + '\n');
  const { applied, skipped } = applySeries(f.upstream, f.patches);
  assert.deepEqual(applied, []);
  assert.deepEqual(skipped, []);
  const wasm = path.join(f.dir, 'unpatched.wasm');
  writeFileSync(wasm, '\0asm\x01\0\0\0');
  verifyMarkers(applied, [wasm]);
  rmSync(f.target);
  assert.throws(() => applySeries(f.upstream, f.patches), /does not exist/);
});

test('release candidates require an owner issue and an upstream issue, PR, or pinned source link', (t) => {
  const links = {
    tracking: 'https://github.com/leehack/llama-web-bridge/issues/1',
    upstream: 'https://github.com/ggml-org/llama.cpp/pull/2',
  };
  assert.throws(() => verifyReleaseLinks(fixture(t).patches), /pending tracking issue URL/);
  assert.throws(() => verifyReleaseLinks(fixture(t, { entry: { tracking: links.tracking } }).patches),
    /pending upstream issue URL/);
  assert.throws(() => verifyReleaseLinks(fixture(t, { entry: { ...links, upstream: undefined } }).patches), /series\.json/);
  verifyReleaseLinks(fixture(t, { entry: links }).patches);
  const commit = 'a'.repeat(40);
  const blob = 'https://github.com/ggml-org/llama.cpp/blob/';
  for (const anchor of ['#L2-L4', '#L2', '#L4-L4']) {
    verifyReleaseLinks(fixture(t, { entry: { ...links, upstream: blob + commit + '/src/upload.cpp' + anchor } }).patches);
  }
  for (const upstream of [
    blob + 'main/src/upload.cpp#L2-L4',
    blob + commit + '/src/upload.cpp',
    'https://gitlab.com/ggml-org/llama.cpp/blob/' + commit + '/src/upload.cpp#L2-L4',
    'https://github.com/other-org/llama.cpp/blob/' + commit + '/src/upload.cpp#L2-L4',
    blob + commit + '/src/../upload.cpp#L2-L4',
    blob + commit + '/./src/upload.cpp#L2',
    blob + commit + '/src//upload.cpp#L2',
    blob + commit + '/src/upload.cpp/#L2',
    blob + commit + '/src\\upload.cpp#L2',
    blob + commit + '/src/upload.cpp#L10-L2',
  ]) {
    assert.throws(() => verifyReleaseLinks(fixture(t, { entry: { ...links, upstream } }).patches), /series\.json/);
  }
});

test('series lists all patch files exactly once in order', (t) => {
  const { patches } = fixture(t);
  const second = '0002-edit-upload.patch';
  writeFileSync(path.join(patches, second), patch);
  const seriesPath = path.join(patches, 'series.json');
  const list = JSON.parse(readFileSync(seriesPath, 'utf8'));
  assert.throws(() => loadSeries(patches), /exactly once in filename order/);
  const [first] = list.patches;
  const next = { ...first, file: second, wasm_marker: 'second marker' };
  writeFileSync(seriesPath, JSON.stringify({ patches: [next, first] }));
  assert.throws(() => loadSeries(patches), /exactly once in filename order/);
  writeFileSync(seriesPath, JSON.stringify({ patches: [first, next] }));
  assert.equal(loadSeries(patches).length, 2);
});

test('overlapping hunks cannot apply even when both contexts occur once', (t) => {
  const diff = patch.replace('@@ -4,2 +4,2 @@\n-int old_b;\n', '@@ -2,2 +2,2 @@\n-int old_a;\n')
    .replace(' int tail;\n', ' int separator;\n');
  const { upstream, patches } = fixture(t, { diff });
  assert.throws(() => applySeries(upstream, patches), /overlaps or precedes another hunk/);
});

test('patch must introduce its Wasm marker into the source', (t) => {
  const { upstream, patches } = fixture(t, { diff: patch.replace(marker, 'different text') });
  assert.throws(() => applySeries(upstream, patches), /patched source lacks its Wasm marker/);
});

test('marker certificate needs a nonempty list of Wasm binaries', (t) => {
  const { dir, upstream, patches } = fixture(t);
  const { applied } = applySeries(upstream, patches);
  const artifact = path.join(dir, 'not-wasm.wasm');
  writeFileSync(artifact, marker);
  assert.throws(() => verifyMarkers(applied, [artifact]), /expected a Wasm binary/);
  assert.throws(() => verifyMarkers(applied, []), /expected at least one Wasm file/);
});

test('build input cannot escape the upstream checkout through a symlink', (t) => {
  const { dir, upstream, target, patches } = fixture(t);
  const outside = path.join(dir, 'outside.cpp');
  renameSync(target, outside);
  try {
    symlinkSync(outside, target, 'file');
  } catch (error) {
    if (process.platform !== 'win32' || error.code !== 'EPERM') throw error;
    t.skip('file symlinks require permission on this Windows host');
    return;
  }
  assert.throws(() => applySeries(upstream, patches), /must not resolve through a symlink/);
});

test('the carried WebGPU patch drains the queue before resetting its weight byte budget', () => {
  const file = path.join(root, 'patches/llama.cpp/0001-webgpu-weight-upload-batching.patch');
  const added = readFileSync(file, 'utf8').split('\n').filter((line) => line.startsWith('+'))
    .map((line) => line.slice(1)).join('\n');
  assert.match(added, /ctx->weight_upload_bytes == batch_bytes\) \{[^}]*ggml_backend_webgpu_wait_queue\(ctx\);\s*ctx->weight_upload_bytes = 0;/);
});

test('the carried loader patch bounds the tensor read buffer and keeps WebGPU uploads aligned', () => {
  const file = path.join(root, 'patches/llama.cpp/0002-chunked-model-loader-read.patch');
  const added = readFileSync(file, 'utf8').split('\n').filter((line) => line.startsWith('+'))
    .map((line) => line.slice(1)).join('\n');
  assert.match(added, /#if defined\(__EMSCRIPTEN__\)/);
  assert.match(added, /constexpr size_t max_chunk_bytes = 16 \* 1024 \* 1024;/);
  assert.match(added, /check_tensors \? std::lcm\(size_t\(4\), ggml_type_size\(cur->type\)\) : 4/);
  assert.match(added, /ggml_backend_tensor_set\(cur, data, pos, count\);/);
  assert.match(added, /ggml_validate_row_data\(cur->type, data, count\)/);
  assert.match(added, /progress_callback\(float\(size_done \+ pos\) \/ size_data/);
  const series = JSON.parse(readFileSync(path.join(root, 'patches/llama.cpp/series.json'), 'utf8')).patches;
  const entry = series.find(({ file: name }) => name === '0002-chunked-model-loader-read.patch');
  assert.equal(entry.target, 'llama');
  assert.equal(entry.tracking, 'https://github.com/leehack/llama-web-bridge/issues/346');
  assert.match(entry.upstream, /^https:\/\/github\.com\/ggml-org\/llama\.cpp\/blob\/[0-9a-f]{40}\/src\/llama-model-loader\.cpp#L\d+-L\d+$/);
  assert.match(added, new RegExp(entry.wasm_marker));
});

test('the carried gguf patch closes the file when the header parser throws', (t) => {
  const file = path.join(root, 'patches/llama.cpp/0003-gguf-close-file-on-reader-exception.patch');
  const text = readFileSync(file, 'utf8');
  const added = text.split('\n').filter((line) => line.startsWith('+') && !line.startsWith('+++'))
    .map((line) => line.slice(1)).join('\n');
  assert.match(added, /try \{\s+result = gguf_init_from_file_ptr\(file, params\);\s+\} catch \(\.\.\.\) \{[^}]*fclose\(file\);\s+throw;\s+\}/);
  assert.match(added, /after a GGUF reader exception/);

  const upstream = mkdtempSync(path.join(tmpdir(), 'llama-cpp-gguf-upstream-'));
  t.after(() => rmSync(upstream, { recursive: true, force: true }));
  const target = path.join(upstream, 'ggml/src/gguf.cpp');
  mkdirSync(path.dirname(target), { recursive: true });
  writeFileSync(target, `int unrelated;
struct gguf_context * gguf_init_from_file(const char * fname, struct gguf_init_params params) {
    FILE * file = ggml_fopen(fname, "rb");

    if (!file) {
        GGML_LOG_ERROR("%s: failed to open GGUF file '%s' (%s)\\n", __func__, fname, strerror(errno));
        return nullptr;
    }

    struct gguf_context * result = gguf_init_from_file_ptr(file, params);
    fclose(file);
    return result;
}
`);
  const patches = path.join(upstream, 'patches');
  mkdirSync(patches);
  writeFileSync(path.join(patches, path.basename(file)), text);
  const entry = JSON.parse(readFileSync(path.join(root, 'patches/llama.cpp/series.json'), 'utf8'))
    .patches.find(({ file: name }) => name === path.basename(file));
  writeFileSync(path.join(patches, 'series.json'), JSON.stringify({ patches: [entry] }));
  const result = applySeries(upstream, patches);
  assert.equal(result.applied.length, 1);
  assert.equal(result.applied[0].relative, 'ggml/src/gguf.cpp');
  assert.ok(result.applied[0].text.includes(entry.wasm_marker));
  assert.ok(!result.applied[0].text.includes('struct gguf_context * result = gguf_init_from_file_ptr'));
});

test('the carried mtmd patch defers the resize destination allocation', (t) => {
  const file = '0004-mtmd-defer-resize-dst-allocation.patch';
  const patchDir = path.join(root, 'patches/llama.cpp');
  const entry = loadSeries(patchDir).find((patch) => patch.file === file);
  assert.ok(entry, 'resize patch must be registered');
  assert.equal(entry.target, 'mtmd');
  verifyReleaseLinks(patchDir);

  const upstream = mkdtempSync(path.join(tmpdir(), 'llama-cpp-mtmd-upstream-'));
  t.after(() => rmSync(upstream, { recursive: true, force: true }));
  const target = path.join(upstream, 'tools/mtmd/mtmd-image.cpp');
  mkdirSync(path.dirname(target), { recursive: true });
  writeFileSync(target, `            resize_algo algo,
            pad_style padding = PAD_CEIL,
            std::array<uint8_t, 3> pad_color = {0, 0, 0}) {
        dst.set_size(target_resolution, src.is_placeholder());

        if (src.is_placeholder()) {
            // no-op for placeholder image, just set the size and return
            return;
        }

        if (dst.get_size() == src.get_size()) {
            // no resize needed, simple copy
            dst.cpy_buf(src.get_ro_buf());
            return;
        }

        if (padding == PAD_NONE) {
            // direct resize
            resize_pillow(src, dst, target_resolution.width, target_resolution.height, algo);
        } else {
            // resize with padding
            mtmd_image_u8 resized_image;
            }

            resize_pillow(src, resized_image, new_width, new_height, algo);

            // fill dst with pad_color
            fill(dst, pad_color);

        // sanity check on the target size
        if (target_width <= 0 || target_width > 65536 || target_height <= 0 || target_height > 65536) {
            throw std::runtime_error("resize target " + std::to_string(target_width) + "x" +
                                     std::to_string(target_height) + " is out of range (max 65536)");
        }
`);
  const patches = path.join(upstream, 'patches');
  mkdirSync(patches);
  writeFileSync(path.join(patches, file), readFileSync(path.join(patchDir, file)));
  writeFileSync(path.join(patches, 'series.json'), JSON.stringify({ patches: [entry] }));
  const { applied: [{ text }] } = applySeries(upstream, patches);
  assert.doesNotMatch(text, /dst\.set_size\(target_resolution, src\.is_placeholder\(\)\)/);
  assert.match(text, /resize_pillow\(src, resized_image, new_width, new_height, algo\);\s+dst\.set_size\(target_resolution, false\);/);
  assert.ok(text.includes(entry.wasm_marker));
});

test('the carried subgroup_id patch applies after the upload patch and gates subgroups on both features', (t) => {
  const patchDir = path.join(root, 'patches/llama.cpp');
  const files = ['0001-webgpu-weight-upload-batching.patch', '0005-webgpu-require-subgroup-id.patch'];
  const entries = files.map((file) => loadSeries(patchDir).find((patch) => patch.file === file));
  assert.equal(entries[1]?.target, 'ggml-webgpu');
  verifyReleaseLinks(patchDir);

  const upstream = mkdtempSync(path.join(tmpdir(), 'llama-cpp-subgroup-upstream-'));
  t.after(() => rmSync(upstream, { recursive: true, force: true }));
  const target = path.join(upstream, 'ggml/src/ggml-webgpu/ggml-webgpu.cpp');
  mkdirSync(path.dirname(target), { recursive: true });
  const patches = path.join(upstream, 'patches');
  mkdirSync(patches);
  for (const file of files) writeFileSync(path.join(patches, file), readFileSync(path.join(patchDir, file)));
  writeFileSync(path.join(patches, 'series.json'), JSON.stringify({ patches: entries }));
  const source = files.flatMap((file) => readFileSync(path.join(patchDir, file), 'utf8')
    .split('\n@@ ').slice(1)
    .flatMap((hunk) => hunk.split('\n').slice(1).filter((line) => /^[ -]/.test(line)).map((line) => line.slice(1))))
    .join('\n') + '\n';
  writeFileSync(target, source);

  const { applied } = applySeries(upstream, patches);
  assert.deepEqual(applied.map(({ file }) => file), files);
  const { text } = applied[1];
  assert.match(text, /HasWGSLLanguageFeature\(\s*wgpu::WGSLLanguageFeatureName::SubgroupId\)/);
  assert.match(text, /capabilities\.supports_subgroups = has_subgroups && has_subgroup_id;/);
  assert.match(text, /WGSLLanguageFeatureName::Packed4x8IntegerDotProduct/);
  assert.ok(text.includes(entries[1].wasm_marker));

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
    assert.deepEqual(applySeries(upstream, patches).applied.map(({ file }) => file), files, unrelated);
  }

  const upstreamFix = entries[1].upstream_fix;
  assert.ok(upstreamFix.startsWith(`\n${assignment}\n`));
  assert.ok(upstreamFix.includes(adapterCheck));
  assert.ok(upstreamFix.includes(languageCheck));

  const upstreamAssignment = `${assignment}\n        ${adapterCheck};\n`;
  const fixed = source.replace(upstreamAssignment, gatedAssignment);
  assert.notEqual(fixed, source);
  writeFileSync(target, fixed);
  const retired = applySeries(upstream, patches);
  assert.deepEqual(retired.applied.map(({ file }) => file), [files[0]]);
  assert.deepEqual(retired.skipped, []);
  assert.deepEqual(retired.satisfiedPatches, files);
  assert.ok(retired.applied[0].text.includes(gatedAssignment));
  assert.ok(!retired.applied[0].text.includes(entries[1].wasm_marker));
});

test('the carried buffer limit patch clamps maxBufferSize on every core and applies after the other WebGPU patches', (t) => {
  const patchDir = path.join(root, 'patches/llama.cpp');
  const files = [
    '0001-webgpu-weight-upload-batching.patch',
    '0005-webgpu-require-subgroup-id.patch',
    '0006-webgpu-clamp-max-buffer-size.patch',
  ];
  const entries = files.map((file) => loadSeries(patchDir).find((patch) => patch.file === file));
  const entry = entries[2];
  assert.equal(entry?.target, 'ggml-webgpu');
  assert.equal(entry.tracking, 'https://github.com/leehack/llama-web-bridge/issues/448');
  assert.match(entry.upstream, /^https:\/\/github\.com\/ggml-org\/llama\.cpp\/blob\/7b923e60af99239b876f33c192b736623ab573cf\/ggml\/src\/ggml-webgpu\/ggml-webgpu\.cpp#L4718-L4722$/);
  verifyReleaseLinks(patchDir);

  const added = readFileSync(path.join(patchDir, files[2]), 'utf8')
    .split('\n').filter((line) => line.startsWith('+') && !line.startsWith('+++')).map((line) => line.slice(1)).join('\n');
  assert.match(added, /static inline size_t ggml_webgpu_limit_to_size_t\(uint64_t limit\) \{\n    const size_t max_size = SIZE_MAX & ~static_cast<size_t>\(WEBGPU_STORAGE_BUF_BINDING_MULT - 1\);\n    return limit > static_cast<uint64_t>\(max_size\) \? max_size : static_cast<size_t>\(limit\);\n\}/);
  assert.match(added, /const uint64_t reported = dev_ctx->webgpu_global_ctx->capabilities\.limits\.maxBufferSize;/);
  assert.match(added, /const size_t\s+limit\s+= ggml_webgpu_limit_to_size_t\(reported\);/);
  assert.match(added, /\n    return limit;/);
  assert.match(added, /const size_t max_bind_size = ggml_webgpu_limit_to_size_t\(ctx->capabilities\.limits\.maxStorageBufferBindingSize\);/);
  assert.match(added, /const size_t max_binding_size = ggml_webgpu_limit_to_size_t\(ctx->capabilities\.limits\.maxStorageBufferBindingSize\);/);
  assert.ok(added.includes(entry.wasm_marker));
  assert.doesNotMatch(added, /^\s*#\s*(?:if|ifdef|ifndef|elif|else)\b/m,
    'the marker must be compiled into the wasm64 core, where SIZE_MAX does not truncate, as well');

  const upstream = mkdtempSync(path.join(tmpdir(), 'llama-cpp-max-buffer-upstream-'));
  t.after(() => rmSync(upstream, { recursive: true, force: true }));
  const target = path.join(upstream, 'ggml/src/ggml-webgpu/ggml-webgpu.cpp');
  mkdirSync(path.dirname(target), { recursive: true });
  const patches = path.join(upstream, 'patches');
  mkdirSync(patches);
  for (const file of files) writeFileSync(path.join(patches, file), readFileSync(path.join(patchDir, file)));
  writeFileSync(path.join(patches, 'series.json'), JSON.stringify({ patches: entries }));
  const source = files.flatMap((file) => readFileSync(path.join(patchDir, file), 'utf8')
    .split('\n@@ ').slice(1)
    .flatMap((hunk) => hunk.split('\n').slice(1).filter((line) => /^[ -]/.test(line)).map((line) => line.slice(1))))
    .join('\n') + '\n';
  writeFileSync(target, source);

  const { applied } = applySeries(upstream, patches);
  assert.deepEqual(applied.map(({ file }) => file), files);
  const { text } = applied[2];
  assert.ok(text.includes(entry.wasm_marker));
  assert.ok(text.includes('HasWGSLLanguageFeature'), 'the subgroup patch keeps its edit');
  assert.ok(!text.includes('return dev_ctx->webgpu_global_ctx->capabilities.limits.maxBufferSize;'));
  assert.doesNotMatch(text, /size_t\s+max_bind(?:ing)?_size\s+= ctx->capabilities\.limits\.maxStorageBufferBindingSize;/,
    'a 2^32 maxStorageBufferBindingSize must not be stored in a 32-bit size_t unclamped');
  assert.equal(text.match(/ggml_webgpu_limit_to_size_t\(/g).length, 4);

  const signature = 'static size_t ggml_backend_webgpu_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {\n'
    + '    ggml_backend_webgpu_device_context * dev_ctx =\n'
    + '        static_cast<ggml_backend_webgpu_device_context *>(buft->device->context);\n';
  const unfixedReturn = '    return dev_ctx->webgpu_global_ctx->capabilities.limits.maxBufferSize;\n';
  const clamped = '    return std::min<uint64_t>(dev_ctx->webgpu_global_ctx->capabilities.limits.maxBufferSize, SIZE_MAX & ~static_cast<size_t>(3));\n';
  assert.equal(entry.upstream_fix, `${signature}${clamped}}\n`);
  assert.ok(source.includes(`${signature}${unfixedReturn}}\n`));

  const appliedFiles = (mutated, options) => {
    writeFileSync(target, mutated);
    return applySeries(upstream, patches, options).applied.map(({ file }) => file);
  };

  const lookalikes = [
    ['the same clamp in another function',
      `${source}${signature.replace('get_max_size', 'get_free_size')}${clamped}}\n`],
    ['a commented repair', source.replace(signature, `${entry.upstream_fix.trimEnd().replace(/^/gm, '// ')}\n${signature}`)],
  ];
  for (const [name, mutated] of lookalikes) {
    assert.ok(!mutated.includes(entry.upstream_fix), name);
    assert.deepEqual(appliedFiles(mutated), files, name);
  }

  const displaced = source.replace(unfixedReturn, `    (void) buft;\n${clamped}`);
  assert.ok(!displaced.includes(entry.upstream_fix));
  writeFileSync(target, displaced);
  assert.throws(() => applySeries(upstream, patches), new RegExp(`${files[2]}.*matches 0 times`));

  const fixed = source.replace(unfixedReturn, clamped);
  assert.ok(fixed.includes(entry.upstream_fix));
  writeFileSync(target, fixed);
  const retired = applySeries(upstream, patches);
  assert.deepEqual(retired.applied.map(({ file }) => file), files.slice(0, 2));
  assert.deepEqual(retired.skipped, []);
  assert.deepEqual(retired.satisfiedPatches, files);
  assert.ok(!retired.applied[1].text.includes(entry.wasm_marker));
  assert.ok(retired.applied[1].text.includes(clamped));

  for (const [from, to] of [
    ['uint64_t', 'uint32_t'],
    ['SIZE_MAX', 'UINT32_MAX'],
    ['limits.maxBufferSize', 'limits.maxStorageBufferBindingSize'],
    ['get_max_size', 'get_max_bytes'],
    ['std::min', 'std::max'],
  ]) {
    const mutated = `${signature}${clamped}}\n`.replace(from, to);
    assert.ok(!mutated.includes(entry.upstream_fix), `${from} -> ${to}`);
    const text = source.replace(`${signature}${unfixedReturn}}\n`, mutated);
    assert.notEqual(text, source, `${from} -> ${to}`);
    writeFileSync(target, text);
    assert.throws(() => applySeries(upstream, patches), new RegExp(`${files[2]}.*matches 0 times`), `${from} -> ${to}`);
    assert.deepEqual(applySeries(upstream, patches, { qualification: true }).applied.map(({ file }) => file),
      files.slice(0, 2), `${from} -> ${to}`);
  }
});

test('the carried auto flash-attention patch recreates the KV cache on fallback and retires on upstream #26460', (t) => {
  const patchDir = path.join(root, 'patches/llama.cpp');
  const file = '0007-auto-fa-recreate-kv-cache.patch';
  const entry = loadSeries(patchDir).find((patch) => patch.file === file);
  assert.ok(entry, 'auto FA KV-layout patch must be registered');
  assert.equal(entry.target, 'llama');
  assert.equal(entry.tracking, 'https://github.com/leehack/llama-web-bridge/issues/484');
  assert.equal(entry.upstream, 'https://github.com/ggml-org/llama.cpp/pull/26460');
  assert.equal(entry.wasm_marker, 'flash attention disabled, recreating the memory with transposed V');
  assert.equal(
    entry.upstream_fix,
    'bool llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs)',
  );
  verifyReleaseLinks(patchDir);

  const dir = mkdtempSync(path.join(tmpdir(), 'llama-cpp-auto-fa-upstream-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const upstream = path.join(dir, 'upstream');
  const target = path.join(upstream, 'src/llama-context.cpp');
  mkdirSync(path.dirname(target), { recursive: true });
  const patches = path.join(dir, 'patches');
  mkdirSync(patches);
  const patchText = readFileSync(path.join(patchDir, file), 'utf8');
  writeFileSync(path.join(patches, file), patchText);
  writeFileSync(path.join(patches, 'series.json'), JSON.stringify({ patches: [entry] }));

  const hunkLines = patchText.split('\n@@ ').slice(1)
    .flatMap((hunk) => hunk.split('\n').slice(1).filter((line) => /^[ -]/.test(line)).map((line) => line.slice(1)));
  const source = `void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {\n}\n${hunkLines.join('\n')}\n`;
  writeFileSync(target, source);

  const { applied } = applySeries(upstream, patches);
  assert.deepEqual(applied.map(({ file: name }) => name), [file]);
  const { text } = applied[0];
  assert.ok(text.includes(entry.wasm_marker));
  assert.ok(text.includes('llamadart_ctor_memory_params_scope'));
  assert.ok(text.includes('model.create_memory(*llamadart_active_ctor_memory_params.params, cparams)'));
  assert.equal(readFileSync(target, 'utf8'), source, 'upstream source must remain untouched');

  const withMarker = path.join(dir, 'with.wasm');
  const withoutMarker = path.join(dir, 'without.wasm');
  writeFileSync(withMarker, '\0asm\x01\0\0\0' + entry.wasm_marker);
  writeFileSync(withoutMarker, '\0asm\x01\0\0\0');
  verifyMarkers(applied, [withMarker]);
  assert.throws(() => verifyMarkers(applied, [withoutMarker]), /0007-auto-fa-recreate-kv-cache\.patch/);

  const drifted = source.replace('resolve_fused_ops(mctx.get(), n_seqs);', 'changed_resolve_fused_ops(mctx.get(), n_seqs);');
  writeFileSync(target, drifted);
  assert.throws(() => applySeries(upstream, patches), new RegExp(`${file}.*matches 0 times`));
  const qual = applySeries(upstream, patches, { qualification: true });
  assert.deepEqual(qual.applied, []);
  assert.match(qual.skipped[0], new RegExp(`${file}.*matches 0 times`));

  const lookalike = source;
  assert.ok(!lookalike.includes(entry.upstream_fix));
  writeFileSync(target, lookalike);
  assert.deepEqual(applySeries(upstream, patches).applied.map(({ file: name }) => name), [file]);

  const fixed = drifted.replace(
    'void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs)',
    entry.upstream_fix,
  );
  assert.ok(fixed.includes(entry.upstream_fix));
  writeFileSync(target, fixed);
  const retired = applySeries(upstream, patches);
  assert.deepEqual(retired.applied, []);
  assert.deepEqual(retired.skipped, []);
  assert.deepEqual(retired.satisfiedPatches, [file]);
  verifyMarkers(retired.applied, [withoutMarker]);
});

test('CMake applies context-init unwind options to a carried-patched llama-context.cpp', (t) => {
  const cmake = readFileSync(path.join(root, 'CMakeLists.txt'), 'utf8');
  const match = cmake.match(
    /get_target_property\(LLAMADART_CONTEXT_LLAMA_SOURCES llama SOURCES\)\s+set\(LLAMADART_CONTEXT_CARRIED_PATCH "\$\{CMAKE_CURRENT_BINARY_DIR\}\/llama\.cpp-patched\/src\/llama-context\.cpp"\)\s+if \(DEFINED LLAMADART_CONTEXT_PATCHED\)\s+set\(LLAMADART_CONTEXT_INIT_SOURCE "\$\{LLAMADART_CONTEXT_PATCHED\}"\)\s+elseif \("\$\{LLAMADART_CONTEXT_CARRIED_PATCH\}" IN_LIST LLAMADART_CONTEXT_LLAMA_SOURCES\)\s+set\(LLAMADART_CONTEXT_INIT_SOURCE "\$\{LLAMADART_CONTEXT_CARRIED_PATCH\}"\)\s+endif\(\)\s+set_property\(SOURCE "\$\{LLAMADART_CONTEXT_INIT_SOURCE\}" DIRECTORY "\$\{LLAMA_CPP_DIR\}\/src"\s+APPEND PROPERTY COMPILE_OPTIONS "\$\{LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED\}"\)/,
  );
  assert.ok(match, 'CMakeLists.txt must attach context-init unwind options to llama.cpp-patched/src/llama-context.cpp');

  const dir = mkdtempSync(path.join(tmpdir(), 'llama-cpp-context-unwind-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const upstream = path.join(dir, 'upstream');
  const upstreamSrc = path.join(upstream, 'src');
  const patches = path.join(dir, 'patches');
  const project = path.join(dir, 'project');
  mkdirSync(upstreamSrc, { recursive: true });
  mkdirSync(patches);
  mkdirSync(project);

  const contextSource = 'int llama_context_stub() { return 0; }\n';
  writeFileSync(path.join(upstreamSrc, 'llama-context.cpp'), contextSource);
  writeFileSync(path.join(upstream, 'CMakeLists.txt'), 'add_subdirectory(src)\n');
  writeFileSync(path.join(upstreamSrc, 'CMakeLists.txt'), 'add_library(llama STATIC llama-context.cpp)\n');
  writeFileSync(path.join(patches, '0001-context-marker.patch'), `--- a/src/llama-context.cpp
+++ b/src/llama-context.cpp
@@ -1 +1 @@
-int llama_context_stub() { return 0; }
+const char * llama_context_stub() { return "context marker"; }
`);
  writeFileSync(path.join(patches, 'series.json'), JSON.stringify({
    patches: [{
      file: '0001-context-marker.patch',
      target: 'llama',
      tracking: 'https://github.com/leehack/llama-web-bridge/issues/484',
      upstream: 'https://github.com/ggml-org/llama.cpp/pull/26460',
      wasm_marker: 'context marker',
    }],
  }));

  const configureWith = (extraLogic, buildName) => {
    const build = path.join(dir, buildName);
    writeFileSync(path.join(project, 'CMakeLists.txt'), `cmake_minimum_required(VERSION 3.20)
project(context_unwind_fixture CXX)
set(LLAMA_CPP_DIR "${upstream}")
add_subdirectory("${upstream}" upstream)
include("${root}/cmake/llama_cpp_patches.cmake")
llamadart_apply_llama_cpp_patches("${root}" "${patches}")
set(LLAMADART_CONTEXT_INIT_SOURCE "\${LLAMA_CPP_DIR}/src/llama-context.cpp")
set(LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED "-DTEST_CONTEXT_UNWIND=1")
${extraLogic}
set_property(SOURCE "\${LLAMADART_CONTEXT_INIT_SOURCE}" DIRECTORY "\${LLAMA_CPP_DIR}/src"
    APPEND PROPERTY COMPILE_OPTIONS "\${LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED}")
`);
    const result = spawnSync('cmake', ['-S', project, '-B', build, '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'], { encoding: 'utf8' });
    if (result.error?.code === 'ENOENT') return null;
    assert.ifError(result.error);
    assert.equal(result.status, 0, result.stderr);
    return {
      build,
      commands: JSON.parse(readFileSync(path.join(build, 'compile_commands.json'), 'utf8')),
    };
  };

  const withoutFix = configureWith('', 'build-without-fix');
  if (withoutFix === null) {
    t.skip('cmake is not available on PATH');
    return;
  }
  assert.deepEqual(
    withoutFix.commands.map(({ file }) => file),
    [path.join(withoutFix.build, 'llama.cpp-patched/src/llama-context.cpp')],
  );
  assert.doesNotMatch(withoutFix.commands[0].command, /-DTEST_CONTEXT_UNWIND=1/);

  const withFix = configureWith(`
get_target_property(LLAMADART_CONTEXT_LLAMA_SOURCES llama SOURCES)
set(LLAMADART_CONTEXT_CARRIED_PATCH "\${CMAKE_CURRENT_BINARY_DIR}/llama.cpp-patched/src/llama-context.cpp")
if (DEFINED LLAMADART_CONTEXT_PATCHED)
    set(LLAMADART_CONTEXT_INIT_SOURCE "\${LLAMADART_CONTEXT_PATCHED}")
elseif ("\${LLAMADART_CONTEXT_CARRIED_PATCH}" IN_LIST LLAMADART_CONTEXT_LLAMA_SOURCES)
    set(LLAMADART_CONTEXT_INIT_SOURCE "\${LLAMADART_CONTEXT_CARRIED_PATCH}")
endif()
`, 'build-with-fix');
  assert.deepEqual(
    withFix.commands.map(({ file }) => file),
    [path.join(withFix.build, 'llama.cpp-patched/src/llama-context.cpp')],
  );
  assert.match(withFix.commands[0].command, /-DTEST_CONTEXT_UNWIND=1/);
});

test('a replaced llama.cpp source keeps its compile options and stays out of unity builds', () => {
  const cmake = readFileSync(path.join(root, 'CMakeLists.txt'), 'utf8');
  assert.match(cmake, /get_target_property\(llama_sources llama SOURCES\)\s+set\(patched "\$\{CMAKE_CURRENT_BINARY_DIR\}\/llama\.cpp-patched\/src\/\$\{filename\}"\)\s+if \("\$\{patched\}" IN_LIST llama_sources\)\s+set\(source "\$\{patched\}"\)/);
  const patches = readFileSync(path.join(root, 'cmake/source_patches.cmake'), 'utf8');
  assert.match(patches, /set_source_files_properties\("\$\{output_dir\}\/\$\{relative\}"\s+DIRECTORY "\$\{source_dir\}" PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON\)/);
});
