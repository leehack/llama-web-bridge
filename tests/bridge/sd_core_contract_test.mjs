import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../..', import.meta.url));
const read = (file) => readFileSync(path.join(root, file), 'utf8');
const cmake = read('sd/CMakeLists.txt').replace(/^[ \t]*#.*$/gm, '');
const core = read('src/sd/sd_webgpu_core.cpp');

const listSetting = (name) => {
  const match = new RegExp(`"-s${name}=\\[([^\\]]*)\\]"`).exec(cmake);
  assert.ok(match, `sd/CMakeLists.txt must set ${name}`);
  return match[1].split(',').map((item) => item.trim().replace(/^'|'$/g, ''));
};
const definedExports = (source) => new Set(
  [...source.matchAll(/^EMSCRIPTEN_KEEPALIVE\s+[^(]*?\b(llamadart_[a-z0-9_]+)\s*\(/gm)].map(([, name]) => name),
);

const REQUIRED = [
  'llamadart_sd_webgpu_api_version',
  'llamadart_sd_webgpu_capabilities_json',
  'llamadart_sd_webgpu_load',
  'llamadart_sd_webgpu_generate',
  'llamadart_sd_webgpu_progress_json',
  'llamadart_sd_webgpu_request_cancel',
  'llamadart_sd_webgpu_free',
  'llamadart_sd_webgpu_last_error',
  'llamadart_sd_webgpu_shutdown',
];

test('the SD core exports exactly the C surface it defines', () => {
  const exported = listSetting('EXPORTED_FUNCTIONS').map((name) => name.replace(/^_/, ''));
  const sd = exported.filter((name) => name.startsWith('llamadart_sd_webgpu_'));
  assert.deepEqual(new Set(sd), definedExports(core));
  for (const name of REQUIRED) assert.ok(sd.includes(name), `${name} must be exported`);
  assert.equal(new Set(exported).size, exported.length, 'no duplicate exports');
  const modelFs = definedExports(read('src/llama_webgpu_js_model_fs.cpp'));
  for (const name of exported.filter((item) => item.startsWith('llamadart_webgpu_'))) {
    assert.ok(modelFs.has(name), `${name} must be defined by the JS model filesystem`);
  }
  assert.deepEqual(exported.filter((name) => !name.startsWith('llamadart_')), ['malloc', 'free']);
  assert.deepEqual(listSetting('EXPORTED_RUNTIME_METHODS'),
    ['FS', 'ccall', 'UTF8ToString', 'HEAPU8', 'llamadartJsModelFsWriteDirect', 'llamadartJsModelFsBindExternal']);
});

test('the SD core advertises full-VAE decode when CMake verifies the copy shader patch', () => {
  const start = core.indexOf('llamadart_sd_webgpu_capabilities_json()');
  const end = core.indexOf('\nEMSCRIPTEN_KEEPALIVE', start);
  assert.match(core.slice(start, end), /\{"full_vae_decode", LLAMADART_SD_WEBGPU_FULL_VAE_DECODE != 0\}/);
  assert.match(cmake, /if \("0003-webgpu-copy-2d-dispatch\.patch" IN_LIST LLAMADART_SATISFIED_PATCHES\)\s+set\(LLAMADART_SD_WEBGPU_FULL_VAE_DECODE 1\)\s+else\(\)\s+set\(LLAMADART_SD_WEBGPU_FULL_VAE_DECODE 0\)\s+endif\(\)/);
  assert.match(cmake, /target_compile_definitions\(sd_webgpu_core PRIVATE\s+[^)]*LLAMADART_SD_WEBGPU_FULL_VAE_DECODE=\$\{LLAMADART_SD_WEBGPU_FULL_VAE_DECODE\}/);
});

test('the SD core defaults to no full-VAE decode without the build definition', () => {
  assert.match(core, /^#ifndef LLAMADART_SD_WEBGPU_FULL_VAE_DECODE\r?\n#define LLAMADART_SD_WEBGPU_FULL_VAE_DECODE 0\r?\n#endif$/m);
});

test('the image API documents worker retirement on a startup mount failure', () => {
  const runtime = read('docs/api.md').split('### Runtime model').at(-1).split('### Configuration')[0];
  assert.match(runtime, /fails to mount the image model filesystem,\s+the load rejects with `MODEL_LOAD_FAILED`\. In each case the bridge ends the\s+worker, rejects other calls in flight with `WORKER_FAILED`, and starts a\s+fresh worker on the next call\./);
});

test('the SD core links as its own wasm32 pthread module with the Phase 0 settings', () => {
  for (const setting of [
    '"-sWASMFS=1"', '"-sASYNCIFY=1"', '"-sMODULARIZE=1"', '"-sEXPORT_ES6=1"',
    '"-sEXPORT_NAME=createSdWebGpuCoreModule"', '"-sENVIRONMENT=web,worker"', '"-sALLOW_MEMORY_GROWTH=1"',
    '"-sMAXIMUM_MEMORY=4294967296"', '"-sPTHREAD_POOL_SIZE=${LLAMADART_SD_WEBGPU_PTHREAD_POOL_SIZE}"',
    '"$<$<CONFIG:Release>:-O3>"', '"--no-entry"',
  ]) {
    assert.ok(cmake.includes(setting), `missing link setting ${setting}`);
  }
  const initial = Number(/"-sINITIAL_MEMORY=(\d+)"/.exec(cmake)?.[1]);
  assert.ok(initial >= 64 * 1024 * 1024, 'INITIAL_MEMORY holds the embedded tokenizer vocabularies');
  assert.match(cmake, /set\(LLAMADART_SD_WEBGPU_PTHREAD_POOL_SIZE "4" CACHE STRING/);
  assert.ok(!/-Os\b|-m64|MEMORY64|JSPI=ON/.test(cmake), 'the SD core is a wasm32 -O3 ASYNCIFY build');
  for (const [option, value] of [
    ['GGML_WEBGPU', 'ON'], ['GGML_WEBGPU_JSPI', 'OFF'], ['SD_WEBP', 'OFF'], ['SD_WEBM', 'OFF'],
    ['SD_USE_UPSTREAM_GGML', 'OFF'], ['SD_USE_SYSTEM_GGML', 'OFF'], ['SD_BUILD_EXAMPLES', 'OFF'],
  ]) {
    assert.match(cmake, new RegExp(`set\\(${option} ${value} CACHE BOOL "" FORCE\\)`));
  }
});

test('the SD core catches exceptions everywhere and runs one compute thread', () => {
  assert.match(cmake, /add_compile_options\("-fexceptions"\)\s+add_link_options\("-fexceptions"\)/);
  assert.ok(!/EXCEPTION_CATCHING_ALLOWED|DISABLE_EXCEPTION_CATCHING|-fwasm-exceptions/.test(cmake),
    'the SD core catches exceptions in every function');
  assert.match(core, /constexpr int kThreads = 1;/);
  assert.match(core, /params\.n_threads = kThreads;/);
  for (const name of REQUIRED.filter((item) => !['llamadart_sd_webgpu_api_version', 'llamadart_sd_webgpu_last_error',
    'llamadart_sd_webgpu_request_cancel', 'llamadart_sd_webgpu_shutdown'].includes(item))) {
    const body = core.slice(core.indexOf(`${name}(`));
    const end = body.indexOf('\nEMSCRIPTEN_KEEPALIVE');
    assert.match(body.slice(0, end === -1 ? undefined : end), /catch \(const std::exception & error\)/,
      `${name} must not let a C++ exception escape`);
  }
});

test('the SD core applies and verifies its own patch series and never joins the llama core', () => {
  assert.match(cmake, /llamadart_apply_source_patches\("stable-diffusion\.cpp" "\$\{LLAMADART_SD_PATCH_TOOL\}" "\$\{SD_CPP_DIR\}"\s+"\$\{LLAMADART_BRIDGE_DIR\}\/patches\/stable-diffusion\.cpp"/);
  assert.match(cmake, /llamadart_verify_source_patches\(sd_cpp_patch_markers "\$\{LLAMADART_SD_PATCH_TOOL\}"[^)]*sd_webgpu_core\)/);
  const llama = read('CMakeLists.txt');
  assert.ok(!/stable.diffusion|sd_webgpu|src\/sd\/|add_subdirectory\(sd\b/i.test(llama),
    'the llama core must not build or link the SD core');
});

test('the SD build resolves a relative SD_CPP_DIR before CMake, which would anchor it under sd/', () => {
  const script = read('scripts/build/build_bridge.sh');
  const resolve = script.indexOf('SD_CPP_DIR="$(cd "$SD_CPP_DIR" && pwd)"');
  assert.ok(resolve > script.indexOf('stable-diffusion.cpp source not found'), 'resolve only an existing checkout');
  assert.ok(resolve < script.indexOf('stable_diffusion_cpp_pin.mjs" verify'), 'resolve before verifying');
  assert.ok(resolve < script.indexOf('-DSD_CPP_DIR="$SD_CPP_DIR"'), 'resolve before configuring');
});
