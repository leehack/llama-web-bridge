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

test('the series carries the two Phase 0 patches with resolved owner issues and pinned upstream lines', () => {
  const pin = readPin();
  const series = loadSeries();
  assert.deepEqual(series.map(({ file }) => file),
    ['0001-gguf-tensor-offset-uint64.patch', '0002-loader-calling-thread.patch']);
  verifyReleaseLinks();
  for (const entry of series) {
    assert.equal(entry.target, 'stable-diffusion');
    assert.ok(entry.upstream.startsWith(`https://github.com/leejet/stable-diffusion.cpp/blob/${pin.upstream_commit}/`),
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
