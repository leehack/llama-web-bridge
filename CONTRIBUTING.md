# Contributing to llama-web-bridge

Thanks for contributing.

## Purpose

This repo builds the reusable JS/WASM bridge runtime for llama.cpp web usage.
Versioned browser assets are published to `llama-web-bridge-assets`.
`llamadart` owns the loading and fallback behavior for its integration.

## Prerequisites

- Emscripten SDK (`emcmake`, `emcc`) matching `emsdk.version`
- Node.js 22.18+ or 24.2+ (CI uses 24) and npm, for JS bridge bundling and
  type-checking; the tests run the `.ts` sources through Node's built-in type
  stripping
- CMake toolchain
- A host C++17 compiler (`c++`, or `$CXX`): `npm run check:js` compiles the
  media-helper compatibility contract with it
- Access to a llama.cpp checkout matching `llama_cpp.version`

## Setup

```bash
git clone https://github.com/leehack/llama-web-bridge.git
cd llama-web-bridge
npm ci
./scripts/build/build_bridge.sh --help
```

## Local Build

```bash
npm run check:js
./scripts/build/build_bridge.sh
# or
LLAMA_CPP_DIR=../llama.cpp OUT_DIR=dist ./scripts/build/build_bridge.sh
```

`./scripts/build/build_bridge.sh --help` is the complete list of environment
variables the build reads, with their defaults; the docs do not repeat the
list.

The stable-diffusion.cpp WebGPU core for web image generation is a separate
CMake project in `sd/`. Check out the upstream tag in
`stable_diffusion_cpp.version` with its `ggml` submodule and build it on its own:

```bash
node scripts/build/stable_diffusion_cpp_pin.mjs clone ../stable-diffusion.cpp
SD_CPP_DIR=../stable-diffusion.cpp OUT_DIR=dist WEBGPU_BRIDGE_VARIANT=sd ./scripts/build/build_bridge.sh
LLAMADART_SD_CORE_BROWSER_SMOKE=1 SD_CORE_DIST_DIR=dist node --test tests/bridge/sd_core_browser_test.mjs
```

The browser test's model-free case runs in any Chromium. On a host with a
`shader-f16` WebGPU adapter, set `SD_CORE_SDXS_MODEL_PATH` (and optionally
`SD_CORE_SDXS_REFERENCE_PPM`, the native Metal image for the same request) to
generate an SDXS image. [patches/stable-diffusion.cpp](patches/stable-diffusion.cpp/README.md)
describes its carried patches.

The image generation entry (`js/llama_webgpu_image_bridge.js` and its worker)
runs on that core. Its smoke runs the model-free cases in any Chromium; CI runs
them in the `build-sd-core` job. `--gpu` adds SDXS and SD-Turbo with TAESD
generation, unload and reload from OPFS, and cancellation between steps on a
host with a `shader-f16` adapter. It downloads the checksum-pinned models
unless `--sdxs-model`, `--turbo-model` and `--taesd` name local copies, and
compares each image with a stable-diffusion-native `v0.4.0-2` image for the
same request (prompt `a red fox in autumn leaves`, seed 42, 512x512, cfg 1;
SDXS 1 step, SD-Turbo with TAESD 4 steps) as a binary PPM:

```bash
node scripts/smoke/image_generation.mjs --dist-dir dist
node scripts/smoke/image_generation.mjs --dist-dir dist --gpu \
  --sdxs-reference /path/to/sdxs_metal.ppm \
  --turbo-reference /path/to/sdturbo_taesd_metal.ppm
```

Add `--full-vae --full-vae-reference /path/to/sdturbo_vae_metal.ppm` to
qualify SD-Turbo's full decoder against the native Metal result for the same
request without TAESD. Use `--full-vae-cpu-reference` to also report PSNR
against a native CPU reference.

Bridge wrapper source lives under `js/src/`. `npm run build:js` regenerates the
checked-in minified browser ESM bundles and declarations under `js/` and
preserves the Vite and webpack ignore comments on the runtime core import.
`npm run check:js`
runs the same generator plus TypeScript and syntax checks, so commit any updated
`js/` outputs after source changes. It ends with `npm test`, which runs every
`tests/**/*_test.mjs` contract test in parallel through Node's test runner,
including the static state-persistence, text-to-speech, and decision API
contracts, the media-helper compatibility contract, the wasm64 runtime patch
and memory64 contract for `scripts/build/patch_wasm64_runtime.mjs`, and the CI
change selector.
Run one test file directly with `node tests/<area>/<name>_test.mjs`.

`js/src/llama_webgpu_bridge.js` is the public entry. It re-exports the API,
supports worker host auto-boot, and sets the `window.LlamaWebGpuBridge` global.
`js/src/llama_webgpu_bridge_worker.js` installs the worker host when loaded.
`bridge.ts` is the facade, `runtime.ts` the direct runtime, `worker_proxy.ts`,
`worker_host.ts`, and `worker_protocol.ts` the worker path, and `internal/`
holds shared helpers, with internal-only types in `internal/types.ts`.

Every module except the two entries (`llama_webgpu_bridge.js` and
`llama_webgpu_bridge_worker.js`, which are bundled separately) is TypeScript,
type-checked with `strict` (`tsconfig.strict.json`). The entries keep the
lenient `checkJs` pass (`tsconfig.bridge.json`), and `npm run typecheck:js` runs
both. `LlamaWebGpuBridge` implements the published `llama_webgpu_bridge.d.ts`
class, and `public_api_check.ts` (types only, never bundled) compares every
public method with strict parameter variance, so the compiler rejects an
implementation that accepts less or returns more than the declared API.
TypeScript here is limited to erasable syntax (`erasableSyntaxOnly`): types,
`import type`, `declare` fields, and casts only, no enums, namespaces, or
parameter properties. A class field without an initializer is `declare`d,
because a plain field declaration emits code;
`tests/bridge/declared_class_fields_test.mjs` enforces that. esbuild and Node both
strip the types without changing the code, so the tests run the `.ts` sources
directly. A type change must not change behaviour: with comments and whitespace
stripped, the bundle stays byte-identical. Import modules by their `.ts` path.

Keep `default_assets.ts` beside the entry modules so its static asset paths
resolve relative to each generated bundle.

The native core is one translation unit. `src/llama_webgpu_core.cpp` holds the
headers, the anonymous namespace, the `extern "C"` block with
`llamadart_webgpu_shutdown`, and `main`, and includes its parts from `src/core/`
inside the namespace and the block. The `exports_*.inc` parts hold the other
exported `llamadart_webgpu_*` functions grouped by feature; the remaining parts
hold the state and internal helpers they use. A part is not a standalone file:
it relies on everything included before it, so keep the include order. The
static contract checks read the core with its parts expanded
(`tests/bridge/native_core_source.mjs`), which is how the compiler sees it. It fails
if a part is not included exactly once as a plain `#include` line. The JS API
contract tests read the bridge the same way: `tests/bridge/bridge_js_source.mjs`
joins every `js/src` module in the order the former single-file source declared
them.

Growable cores link with `--wrap=mmap` and `--wrap=munmap` so llama.cpp can
map a heap-backed file directly. JS model FS ABI version 4 adds
`llamadart_webgpu_js_model_fs_supports_heap_resident` so fixed-memory builds
continue to use JS chunks. It also adds
`llamadart_webgpu_js_model_fs_open_direct_heap` and the
`llamadart_webgpu_js_model_fs_heap_resident_bytes` diagnostic. Production
cores also export `llamadart_webgpu_test_fail_next_model_load`,
`llamadart_webgpu_test_abort_next_model_load` (`std::abort()` during load) and
`llamadart_webgpu_test_throw_next_model_load` (an uncaught C++ exception, which
`src/llama_webgpu_core_post.js` must turn into an abort) for the abort and
load failure smokes.

JS model FS ABI version 5 adds `llamadart_webgpu_js_model_fs_open_external` and
the `llamadartJsModelFsBindExternal` runtime method. They make a staging file
read-only and answer its reads from a JS reader (`js/src/internal/external_model_reader.ts`)
that copies at most 16 MiB per call. A mode `0` reader answers synchronously
(OPFS). A mode `1` reader returns a promise and the read suspends the core
through ASYNCIFY (Blob and Cache Storage parts). Every failed read records
`reader.failure` and returns `-errno`, so the loader can classify a native load
that fails afterwards. Check `reader.failure` after any native call that opens a
file by path, successful or not, because some llama.cpp readers do not check every
read and a memory-mapped load finishes over the bytes a failed read left zeroed.
For the same reason a failed read of an external file returns `-errno`, never a
partial count.

Release builds compile `llama`, `llama-common`, `llama-common-base`, `mtmd`,
`ggml-webgpu`, and the bridge sources with `-Os` and link the core with
`-Os`. `ggml-cpu` and `ggml-base` keep the Release `-O3` defaults for CPU
throughput. The bridge keeps ggml-webgpu's upstream exception flags so
partially initialized WebGPU contexts unwind safely on allocation failure.

For local agent/maintainer validation, prefer external build and cache paths so
generated files do not dirty the checkout:

```bash
export CCACHE_DIR=/private/tmp/llama_web_bridge_ccache
export EM_CACHE=/private/tmp/llama_web_bridge_emcache
BUILD_DIR=/private/tmp/llama_web_bridge_build \
MEM64_BUILD_DIR=/private/tmp/llama_web_bridge_build_mem64 \
SINGLE_THREAD_BUILD_DIR=/private/tmp/llama_web_bridge_build_st \
SINGLE_THREAD_MEM64_BUILD_DIR=/private/tmp/llama_web_bridge_build_mem64_st \
OUT_DIR=/private/tmp/llama_web_bridge_dist \
WEBGPU_BRIDGE_BUILD_MEM64=1 \
WEBGPU_BRIDGE_BUILD_SINGLE_THREAD=1 \
./scripts/build/build_bridge.sh
```

CMake applies the [carried llama.cpp patches](patches/llama.cpp/README.md)
to build-directory source copies and verifies their markers in each Wasm core.

## Validate Outputs

### Expected build outputs

The build writes these files to `OUT_DIR`.

- `llama_webgpu_bridge.js`
- `llama_webgpu_bridge_worker.js`
- `llama_webgpu_bridge.d.ts`
- `llama_webgpu_core.js`
- `llama_webgpu_core.wasm`
- `llama_webgpu_core_mem64.js` (only with `WEBGPU_BRIDGE_BUILD_MEM64=1`, as
  above and in CI)
- `llama_webgpu_core_mem64.wasm` (same condition)
- `llama_webgpu_core_st.js` (only with `WEBGPU_BRIDGE_BUILD_SINGLE_THREAD=1`,
  as above and in CI)
- `llama_webgpu_core_st.wasm` (same condition)
- `llama_webgpu_core_mem64_st.js` (only with both
  `WEBGPU_BRIDGE_BUILD_SINGLE_THREAD=1` and `WEBGPU_BRIDGE_BUILD_MEM64=1`)
- `llama_webgpu_core_mem64_st.wasm` (same condition)

`WEBGPU_BRIDGE_VARIANT=sd` writes only `sd_webgpu_core.js` and
`sd_webgpu_core.wasm`. `npm run build:js` writes the image entry
(`llama_webgpu_image_bridge.js`, `llama_webgpu_image_bridge_worker.js` and
`llama_webgpu_image_bridge.d.ts`) beside the chat wrappers. A release carries
all sixteen files.

### Asyncify denylist

`cmake/asyncify_remove.cmake` is the only source of `-sASYNCIFY_REMOVE`; every
pattern carries the call-graph reason it cannot reach an async import
(`env.emwgpuWaitAny`, `env._llamadart_js_model_fs_read_async`). Asyncify
instruments every function that can reach one, so an entry that is wrong fails
at runtime, not at build time, on the first WebGPU wait or external read that
unwinds through it: an assertions build traps, and a release build
(`ASSERTIONS=0`) silently corrupts the Asyncify stack.
`scripts/build/asyncify_audit_config.mjs` records the reviewed facts behind the
patterns: the async imports, the dispatchers treated
as async, the families that must stay instrumented, and one reviewed target set
per indirect call the removed code can make.

Graph construction, vocabulary, tokenizer sessions and grammar stay
instrumented. The verifier treats generic backend allocation and free as
potential suspension points, including the calls that graph construction
can now reach. The CPU compute thread is still removed. CMake checks that
the MoE and QSA internal operations have null CPU callbacks, because Binaryen can
fold the callback operand away before the binary audit checks the callers.

Re-audit after editing the list, bumping llama.cpp or Emscripten, adding an
async import, or adding code to a removed family. CI runs the same check on
every built core and every candidate build, so a pin bump that makes a
wildcard match a new upstream function fails there. Run it locally after
`build_bridge.sh` with the same `*_BUILD_DIR` variables, once per variant:

```bash
scripts/build/verify_asyncify_denylist.sh wasm32   # wasm64, wasm32_st, wasm64_st
```

The script relinks that core with `EMCC_DEBUG=1 EMCC_DEBUG_SAVE=1` (only the
final link, so the compile stays quiet), restores the built artifacts, and
runs the two steps below, which you can also run by hand (`$TMPDIR` is the
scratch directory the relink used):

```bash
node scripts/build/verify_asyncify_remove.mjs capture "$TMPDIR/emscripten_temp" "$TMPDIR/pre.wasm"
node scripts/build/verify_asyncify_remove.mjs verify "$TMPDIR/pre.wasm" --link-log "$TMPDIR/link.log" [--shapes]
```

`capture` replays the optimizer passes that precede `--asyncify` on the saved
`emcc-*-wasm-emscripten-finalize.wasm`. It hard-codes those passes and
features, so after an Emscripten bump compare them with the
`wasm-opt ... --asyncify` line in the `EMCC_DEBUG` log and update `capture`
when they differ. `verify` fails on a pattern that matches no function (Binaryen only
warns), a removed function that reaches an async import, a boundary or a
retained family, and any indirect call in the removed closure that has no
audit. It also reads the `asyncify-imports` and `asyncify-removelist` lists
from the `EMCC_DEBUG` link log (`--link-log`, required) and fails when the
module imports a function emcc marked async (`__async: true` in a JS library)
that `ASYNC_IMPORTS` lacks, when `ASYNC_IMPORTS` names one emcc does not pass,
or when the removal list emcc used differs from `cmake/asyncify_remove.cmake`.
A new audit needs the call's possible targets and the reason the list is
complete, and every `call_indirect` audit constrains the table-index shape,
so on wasm32 it cannot claim a different call in the same function (`--shapes`
lists what each audit claims; sites several audits claim get the union of their
targets). On the memory64 cores the verifier checks an audit's `index64`
shapes when present. The `std::function` audits use the widened vtable slots
to distinguish copies from invocations, including out-of-line calls.
Audits without `index64` rely on the wasm32 index check because vtable and
struct offsets differ.
The memory64 signature comparison uses parameter and result counts.
Declare a target pattern that matches nothing only through a `NEVER_CALLED`
guard. Give a guard `allowedCallers` only for callers reviewed to install no
callback, and name each in the guard. When a reason depends on one function
having run before another (an edge summary that skips a one-time
initializer), pin the direct calls it relies on in `REQUIRED_CALLS` and list
the entry in `requires`. Do not widen a pattern to silence an error. The contract test also
rejects any pattern that overlaps `FORBIDDEN_REMOVALS` (backend dispatchers,
samplers, speculative drivers, the loader, the KV cache), whether or not it
matches a function today.

### Lightweight contracts

Before opening or updating a PR, run the lightweight contracts:

```bash
npm run check:js
node scripts/ci/verify_ci_reliability.mjs
```

### Core, state, and runtime smokes

Browser smokes use Node and the locked `playwright` dev dependency. After
`npm ci --ignore-scripts`, install Chromium once with
`npx --no-install playwright install --only-shell chromium`. Node's `fetch`
ignores `HTTP(S)_PROXY` unless `NODE_USE_ENV_PROXY=1` is set.

For state-persistence, worker, or workflow changes, also run the browser smoke
against a built dist directory. Point `OUT_DIR` at the build output for the
commands below. Use a checksum-pinned tiny model and keep caches and artifacts
outside the repository.

```bash
node scripts/smoke/state_persistence.mjs \
  --dist-dir /private/tmp/llama_web_bridge_dist \
  --model-url https://huggingface.co/aladar/llama-2-tiny-random-GGUF/resolve/main/llama-2-tiny-random.gguf \
  --model-sha256 81f226c62d28ed4a1a9b9fa080fcd9f0cc40e0f9d5680036583ff98fbcd035cb \
  --model-cache-dir ~/.cache/llama-web-bridge/state-smoke-models \
  --artifacts-dir /tmp/llama-web-bridge-state-smoke
```

Run the same state smoke with `--memory-mode wasm64` as well. Both runs
exercise extraction toggles, generation and state restore through direct and
worker paths; metadata assertions reject memory-mode or worker fallback. CI
and candidate qualification require both runs.

The pinned tiny model also checks the vocabulary's BOS and EOS text and
effective automatic BOS setting in both runtimes. The direct runtime then
checks that the raw JSON has one copy of each key and preserves a vertical tab
in the EOS token text. The 4,992-byte GGUF v3 fixture contains one Llama
layer and eight synthetic tokens. Its raw GGUF metadata uses placeholder BOS
and EOS strings and explicitly disables automatic BOS. The fixture ranks EOS
first, EOT second, and a text token third. Both runtimes must stop immediately
by default, produce three text tokens with `ignoreEos: true`, and stop
immediately again on the next default completion.

Regenerate the GGUF with the standalone Python standard-library script:

```bash
python3 scripts/smoke/generate_tokenizer_metadata_fixture.py /tmp/tokenizer_metadata.gguf
shasum -a 256 /tmp/tokenizer_metadata.gguf
```

The state smoke embeds the fixture as gzip-compressed base64 so the release
harness digest covers its bytes. Compare the regenerated SHA-256 with
`METADATA_FIXTURE_SHA256` in the [state smoke](scripts/smoke/state_persistence.mjs).

To validate the single-thread `_st` cores on a non-isolated page
(`crossOriginIsolated === false` and no `SharedArrayBuffer`):

```bash
node scripts/smoke/state_persistence.mjs \
  --dist-dir /private/tmp/llama_web_bridge_dist \
  --threading single \
  --model-url "$LLAMA_WEBGPU_SMOKE_MODEL_URL" \
  --model-sha256 "$LLAMA_WEBGPU_SMOKE_MODEL_SHA256" \
  --model-cache-dir ~/.cache/llama-web-bridge/state-smoke-models \
  --artifacts-dir /tmp/llama-web-bridge-state-smoke-st
```

Run the same single-thread smoke with `--memory-mode wasm64` as well. Both
non-isolated runs check that the worker rejects a forced fetch-backend load,
and that auto mode stages the model. CI and candidate qualification require both runs.

For worker startup or core URL changes, use the same checksum-pinned model:

```bash
node scripts/smoke/cross_origin_assets.mjs \
  --dist-dir "$OUT_DIR" \
  --model-url "$LLAMA_WEBGPU_SMOKE_MODEL_URL" \
  --model-sha256 "$LLAMA_WEBGPU_SMOKE_MODEL_SHA256"
```

Rerun with `--memory-mode wasm64` for memory64 and `--browser firefox`
with Playwright Firefox installed.

The resume integrity smoke uses the same checksum-pinned model as state
persistence and downloads it on a cache miss. Set the model URL, SHA-256 and
cache directory to the same values as the state smoke and run:

```bash
node scripts/smoke/resume_integrity.mjs --dist-dir "$OUT_DIR" --baseline-dist-dir "$OUT_DIR"
```

Repeat with `--threading single`, `--js-backed-model-staging`, and both flags
together. Repeat the JS-backed cases with `--no-mmap` to exercise JS chunks.
The baseline flag enables direct and worker comparisons for the
control cases. CI passes the built dist as its own baseline. To compare two
revisions locally, pass a separately built dist as the baseline.

For core disposal or retirement changes, use the same state-smoke model URL,
SHA-256, and cache directory to check that Chromium can collect the old core
after disposal or a native abort:

```bash
node scripts/smoke/core_release.mjs --dist-dir "$OUT_DIR"
```

Repeat with `--memory-mode wasm64`, `--threading single`, and both flags together.

For native abort recovery, use the same model environment variables. The
default cases include `staged-load-no-mmap` to cover retirement of JS-chunk
staging mounts.

```bash
node scripts/smoke/core_abort_recovery.mjs --dist-dir "$OUT_DIR"
node scripts/smoke/core_abort_recovery.mjs --dist-dir "$OUT_DIR" --threading single
```

The opt-in `projector` case checks that rejected multimodal projectors leave
the core, the worker and the heap in place: a projector that does not match the
text model, a truncated header, and a missing tensor, each five times, then the
valid projector. It needs the multimodal smoke fixtures, read from
`--multimodal-model-path`/`-url`/`-sha256`, `--mmproj-path`/`-url`/`-sha256` and
`--multimodal-model-cache-dir`, or the `LLAMA_WEBGPU_MULTIMODAL_*` variables.
Run it on both memory modes and both threading modes, with a longer timeout:

```bash
for threading in default single; do
  for memory in wasm32 wasm64; do
    node scripts/smoke/core_abort_recovery.mjs --dist-dir "$OUT_DIR" --case projector \
      --threading "$threading" --memory-mode "$memory" --timeout-ms 900000
  done
done
```

To check collection while a stale decision handle is still live, pass a local
Laya encoder and a head with embedded `laya.config` metadata:

```bash
node scripts/smoke/core_release.mjs --dist-dir "$OUT_DIR" --case decision-abort \
  --decision-model-path /path/to/laya-Q8_0.gguf \
  --decision-head-path /path/to/laya-head.safetensors
```

The WasmFS remote-fetch smoke uses the same pinned model to check six consecutive
fetch-backed loads on one core, varying the URLs and chunk sizes with
`nThreads: 4`. It verifies inference and recovery after a native abort in both
application-owned and bridge-owned workers. With the state-smoke model environment
variables set, run both threaded memory modes.

```bash
node scripts/smoke/remote_fetch_backend.mjs --dist-dir "$OUT_DIR"
node scripts/smoke/remote_fetch_backend.mjs --dist-dir "$OUT_DIR" --memory-mode wasm64
```

The shared-core staging regression uses the same pinned model and cache. Run it
against a dist with all four cores to verify that a new bridge can load after
an earlier bridge leaves a busy staging mount, when the application occupies
the next path or leaves a native registration there, and when the root
directory allows mounting but denies listing.

```bash
BRIDGE_DIST_DIR="$OUT_DIR" \
LLAMA_WEBGPU_SMOKE_MODEL_URL="$LLAMA_WEBGPU_SMOKE_MODEL_URL" \
LLAMA_WEBGPU_SMOKE_MODEL_SHA256="$LLAMA_WEBGPU_SMOKE_MODEL_SHA256" \
LLAMA_WEBGPU_SMOKE_MODEL_CACHE=~/.cache/llama-web-bridge/state-smoke-models \
LLAMADART_BROWSER_STAGING_MOUNT_SMOKE=1 \
node --test tests/bridge/js_model_staging_shared_core_browser_test.mjs
```

For local WebGPU acceptance on a non-isolated page, use the model and checksum
for each memory mode in the [single-thread measurements](docs/single_thread.md):

```bash
node scripts/smoke/single_thread.mjs \
  --dist-dir /private/tmp/llama_web_bridge_dist \
  --model-path "$MODEL_PATH" --model-sha256 "$MODEL_SHA256" \
  --memory-mode wasm32 --runtime-mode worker --gpu-layers 999 \
  --artifacts-dir /private/tmp/llama-web-bridge-single-thread-smoke
```

Run each memory mode in worker and direct mode, with and without
`--js-backed-model-staging`. Use separate artifact directories to retain each
run's staged byte count and peak wasm heap. The worker run also calls the
native URL loader directly and checks that it returns `-7`. This is a local
acceptance check.

For the heap-staging lifecycle check, run the same command with
`--js-backed-model-staging --gpu-layers 0 --heap-staging-lifecycle`. It checks
a same-core failed load, replacement, full-offload controls and output parity
with staging off. Use `--heap-staging-reuse` instead for a tightly capped core
to check an identical replacement without growing wasm memory or staging JS
chunks. To check fallback, pass
`--expect-heap-fallback unsupported` with a fixed-memory core or
`--expect-heap-fallback allocation` with a model larger than a growable
core's maximum heap size.

For the v0.7.0 embedding scheduler repair, the build compiles a
fingerprint-checked copy of `llama-context.cpp` under `BUILD_DIR/generated`.
The repair applies only to the affected guard and leaves the checkout untouched. See
[the CMake repair](cmake/embedding_mode_reserve.cmake) and
[llamadart-native #114](https://github.com/leehack/llamadart-native/issues/114).

### WebGPU without `subgroup_id` or with a 4 GiB buffer limit

For changes to the WebGPU backend's subgroup use or buffer limit, load the
multimodal smoke model with full GPU offload, once with the WGSL `subgroup_id`
language feature hidden and once as the browser reports it, through direct and
worker runtimes. The `auto-fa-fallback` case also hides `subgroup_id` so auto
flash attention resolves to disabled, checks that the recreate log fires once,
verifies greedy output parity against explicit `flashAttention: 0`, and
verifies that a state saved under `flashAttention: 0` restores cleanly under
`auto` (llama.cpp [#26460](https://github.com/ggml-org/llama.cpp/pull/26460)).
Two more cases override `maxBufferSize` to
4,294,967,296, as Chromium 141 reports it, and to 4,294,967,292, as later
Chromium builds do. The first may not create more storage buffers than the
second (wasm32 cores wrap the larger limit to 0 without carried patch `0006`,
which gives every tensor its own buffer). `--case <name>` runs one case;
`--case max-buffer-4g` alone skips the buffer-count comparison because its
control case is absent. It needs an adapter with `subgroups`, so it is a local
check:

```bash
node scripts/smoke/subgroup_id.mjs \
  --dist-dir "$OUT_DIR" \
  --model-path /path/to/Qwen3.5-0.8B-Q4_K_M.gguf \
  --model-sha256 "$LLAMA_WEBGPU_MULTIMODAL_MODEL_SHA256" \
  --artifacts-dir /tmp/llama-web-bridge-subgroup-id-smoke
```

Pass `--browser-executable` to run a Chromium 134-143 build.

### Stable Diffusion WebGPU without `subgroup_id` or with a 4 GiB buffer limit

For changes to the SD core's carried WebGPU patches, generate the SDXS image
(seed 42, 1 step, 512x512) in two cases and compare it with the native Metal
image: as the browser reports its adapter, and with `maxBufferSize` raised to
4,294,967,296 and `subgroup_id` hidden, as Chromium 141 reports them. A case
fails on device errors, on 2 shader modules (the CPU fallback), on a missing
or unexpected subgroup shader, and below 40 dB PSNR. It needs a `shader-f16`
adapter, so it is a local check:

```bash
node scripts/smoke/sd_webgpu_compat.mjs \
  --dist-dir "$OUT_DIR" \
  --sdxs-reference /path/to/sdxs_metal.ppm \
  --artifacts-dir /tmp/llama-web-bridge-sd-compat-smoke
```

Pass `--browser-executable` to run Chromium 141 and a current Chromium, and
`--sdxs-model` to skip the pinned download.

### npm bundler packaging

Use a dist with all four cores, the SD core, and the state-smoke model
environment variables. The smoke stages a local npm tarball and exercises Vite,
webpack, esbuild, and cross-origin browser ESM on isolated and non-isolated
pages.

```bash
npm ci --ignore-scripts --prefix scripts/smoke/bundler_deps
node scripts/smoke/bundler_packaging.mjs --dist-dir "$OUT_DIR" \
  --model-url "$LLAMA_WEBGPU_SMOKE_MODEL_URL" \
  --model-sha256 "$LLAMA_WEBGPU_SMOKE_MODEL_SHA256"
```

### Reranking qualification

Build all four cores with the pinned emsdk. Supply local GGUF files and the
frozen full-class reference for each model.

| Model ID | Repository and GGUF |
| --- | --- |
| `bge` | `gpustack/bge-reranker-v2-m3-GGUF`, `bge-reranker-v2-m3-Q8_0.gguf` |
| `jina` | `ggml-org/models`, `jina-reranker-v1-tiny-en/ggml-model-f16.gguf` |
| `qwen3` | `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF`, `qwen3-reranker-0.6b-q8_0.gguf` |

The smoke validates each model SHA-256. Use the shared
`llamadart/test/fixtures/reranking/cases.json` corpus. To produce a reference,
use the pinned native `llama-quantize --allow-requantize MODEL.gguf F32.gguf F32`,
then compile `scripts/smoke/reranking_reference.cpp` against the pinned native
llama.cpp `llama` and `llama-common` libraries, with the `include`,
`ggml/include`, `common`, and `vendor` headers. Run it as
`reranking-reference F32.gguf cases.json > reference.json`.
The reference driver reads the full class vector on CPU, one document per pass,
with F32 KV where the model has a KV cache.

```sh
node scripts/smoke/reranking.mjs --dist-dir dist --model qwen3 \
  --model-path /path/to/qwen3-reranker-0.6b-q8_0.gguf \
  --cases-path /path/to/cases.json --reference-path /path/to/reference.json \
  --memory-mode wasm32 --runtime-mode worker --sequences 4 --lifecycle \
  --artifacts-dir /path/to/receipts
```

Repeat with `--runtime-mode direct`, `--memory-mode wasm64`, `--single-thread`,
and both `--sequences 1` and `--sequences 4`. Use `--projector-model-path` and
`--projector-path` with a matching vision model and projector to check
attachment refusal. On CPU Qwen3, `--context-switch` derives a fixture from the
pinned model to check generation and next-token scoring immediately after a
real context replacement, and to check invalid UTF-8 in classifier labels.
Use `--gpu refuse` with the
default build to exercise the explicit refusal on the physical GPU.
For local GPU parity qualification, build a separate core with CMake
`-DLLAMADART_WEBGPU_ENABLE_GPU_RERANKING=ON` and use `--gpu qualify`.
A score outside its frozen gate makes the smoke fail and retains the raw
classifier vectors and console trace. `--flash-off` is a BGE diagnostic.
Use the default auto flash-attention setting for the release decision.

### Multimodal embedding qualification

The opt-in embedding smoke uses existing local model/projector files and an
independent upstream-only CPU reference. It never downloads weights. See
[the embedding qualification record](docs/multimodal_embeddings.md) for source
identity, model revision, checksums, tolerance and results. Export the checksum
variables from that record. Keep all outputs outside the repository.

Build the reference against that exact llama.cpp checkout (`LLAMA_CPP_DIR`):

```bash
cmake -S "$LLAMA_CPP_DIR" -B "$TMPDIR/embedding-native" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_OPENSSL=OFF
CCACHE_DIR="$TMPDIR/embedding-ccache" \
  cmake --build "$TMPDIR/embedding-native" --target mtmd -j 8
c++ -std=c++17 -O2 \
  -I"$LLAMA_CPP_DIR/include" -I"$LLAMA_CPP_DIR/ggml/include" \
  -I"$LLAMA_CPP_DIR/tools/mtmd" scripts/smoke/embedding_reference.cpp \
  "$TMPDIR/embedding-native/tools/mtmd/libmtmd.a" \
  "$TMPDIR/embedding-native/src/libllama.a" \
  "$TMPDIR/embedding-native/ggml/src/libggml.a" \
  "$TMPDIR/embedding-native/ggml/src/libggml-cpu.a" \
  "$TMPDIR/embedding-native/ggml/src/libggml-base.a" \
  "$TMPDIR/embedding-native/vendor/hash/libvendor-hash.a" \
  -framework Accelerate -o "$TMPDIR/embedding-reference"
"$TMPDIR/embedding-reference" \
  ~/llamadart-qa-models/embeddinggemma-2/gguf/embeddinggemma-2-BF16.gguf \
  ~/llamadart-qa-models/embeddinggemma-2/gguf/mmproj-embeddinggemma-2-BF16.gguf \
  "$TMPDIR/embedding-reference.json"
node scripts/smoke/multimodal_embeddings.mjs \
  --dist-dir "$OUT_DIR" \
  --model-path ~/llamadart-qa-models/embeddinggemma-2/gguf/embeddinggemma-2-BF16.gguf \
  --model-sha256 "$EMBEDDING_MODEL_SHA256" \
  --mmproj-path ~/llamadart-qa-models/embeddinggemma-2/gguf/mmproj-embeddinggemma-2-BF16.gguf \
  --mmproj-sha256 "$EMBEDDING_PROJECTOR_SHA256" \
  --reference-path "$TMPDIR/embedding-reference.json" \
  --baseline-path "$TMPDIR/baseline-text/baseline-text-result.json" \
  --memory-mode wasm64 --artifacts-dir "$TMPDIR/embedding-browser"
```

The native commands above target macOS CPU. The qualification record includes
CPU precision controls and numerical comparisons. Pass criteria are cosine >=
0.9998 and relative L2 < 2% per input against native CPU, exact direct/worker
parity, and exact legacy string parity with pre-task baseline vectors. Set
`--baseline-path` to the saved pre-task direct/worker JSON. Max-absolute
differences are informational. WebGPU GPU-kernel qualification was not run.
The browser smoke checks both
direct and worker paths, exact runtime selection, 768-wide raw/normalized
outputs, synthetic media sensitivity, interleaving, batch order, adjacent text,
overflow, projector unload/reload, cancellation and text reuse. It does not
qualify retrieval quality or publish assets. If the supplied BF16 pair exceeds
browser memory, record the runtime's exact limit and stop; do not substitute or
download other weights.

### Multimodal completion, samplers, and speculative decoding

For llama.cpp pin or multimodal changes, run checksum-pinned real image
inference through both direct and worker runtimes:

```bash
node scripts/smoke/multimodal.mjs \
  --dist-dir /private/tmp/llama_web_bridge_dist \
  --model-path /path/to/Qwen3.5-0.8B-Q4_K_M.gguf \
  --model-sha256 bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517 \
  --mmproj-path /path/to/mmproj-F16.gguf \
  --mmproj-sha256 56e4c6cfe73b0c82e3e82bc518d7591997e61d81f723fc41a586f4fa69ea2453 \
  --artifacts-dir /tmp/llama-web-bridge-multimodal-smoke
```

For sampler or grammar changes, run grammar-constrained completion, the
seeded `minP`/`presencePenalty` checks, the prompt-penalty check and the greedy
`thinkingBudget` checks through direct and worker runtimes on both memory modes.
The same smoke checks the grammar prompt-penalty opt-in against the no-grammar
baseline, including a trigger present in the prompt that must remain inactive,
and confirms a generated trigger still constrains the suffix. Default grammar
and empty-grammar runs remain separate controls.
CI runs it twice: with the state-persistence model, then with the multimodal
model. Pass each model's `--model-url` (or `--model-path`) and `--model-sha256`
pin from the commands above; the smoke defaults to the
`LLAMA_WEBGPU_SMOKE_MODEL_URL` and `LLAMA_WEBGPU_SMOKE_MODEL_SHA256` environment
variables. Its end-tag-rejecting grammar check reproduces the original bug
only with the multimodal (Qwen3.5) model; the tiny model passes it either way:

```bash
node scripts/smoke/grammar.mjs \
  --dist-dir /private/tmp/llama_web_bridge_dist \
  --model-url "$LLAMA_WEBGPU_SMOKE_MODEL_URL" \
  --model-sha256 "$LLAMA_WEBGPU_SMOKE_MODEL_SHA256" \
  --artifacts-dir /tmp/llama-web-bridge-grammar-smoke
```

To check Mirostat, DRY and logit bias with all four built cores and both runtimes:

```bash
LLAMADART_BROWSER_SAMPLER_CONTROLS=1 BRIDGE_DIST_DIR="$OUT_DIR" \
  node --test tests/bridge/sampler_controls_browser_test.mjs
```

It also loads SmolLM2-135M-Instruct Q8_0 (a byte-level BPE vocabulary) to check a
non-ASCII DRY breaker. It downloads the checksum-pinned file into the model
cache unless `LLAMA_WEBGPU_SMOKE_BPE_MODEL_PATH` names a local copy;
`LLAMA_WEBGPU_SMOKE_MODEL_PATH` does the same for the tiny SPM model.

The smoke reports `GRAMMAR_STAGE` markers and uses available browser threads
up to its configured ceiling. Supported models reuse saved prompt prefixes in
repeated cases. Each mode still exercises prompt evaluation from scratch.

For next-token scoring changes, run `scoreNextToken` through direct and worker
runtimes on both memory modes with the state-persistence model:

```bash
node scripts/smoke/next_token_scores.mjs \
  --dist-dir /private/tmp/llama_web_bridge_dist \
  --model-url "$LLAMA_WEBGPU_SMOKE_MODEL_URL" \
  --model-sha256 "$LLAMA_WEBGPU_SMOKE_MODEL_SHA256" \
  --artifacts-dir /tmp/llama-web-bridge-next-token-scores-smoke
```

For speculative decoding changes, run greedy completions with and without each
strategy through direct and worker runtimes on both memory modes. The `tiny`
group runs the n-gram strategies and `draft-simple` on the state-persistence
model. On CPU wasm32, it checks that shared draft buffers fit and that an
oversized target still fails. It also uses a four-head draft to force the
shared compute pool to outgrow the wasm32 heap, then checks that the same
target and runtime still produce the baseline text and token count. The
direct runtime verifies that the failed growth freed the original pool.
A separate browser pass sets llama.cpp's
`LLAMA_SHARE_COMPUTE_BUFFERS=0` in a temporary loader for the same Wasm binary
and checks that the draft allocation fails and the target can still generate.
Both checks exercise the direct and worker runtimes.
`--group all` adds real-weight groups for every strategy, read from
`--models-dir` at the paths in the script's `FILES` table. Place the n-gram
cache there and use the following snapshots to regenerate the F16 draft
fixtures with the llama.cpp v1.2.0 converter. Keep the snapshot directory
names shown below since the converter writes model metadata.

| Draft snapshot | Target tokenizer snapshot |
| --- | --- |
| [SGLang-EAGLE3-Qwen3-0.6B-SpecForge](https://huggingface.co/GavinLucky/SGLang-EAGLE3-Qwen3-0.6B-SpecForge/tree/5fe9c43a50078119bfa38e5f30969475be314315) | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) |
| [Qwen3.5-0.8B-DFlash](https://huggingface.co/Moonlight556/Qwen3.5-0.8B-DFlash/tree/0c2dde05fc9f75dfd259b4eb0028bf04fed3abd5) | [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) |

Download `config.json` and `model.safetensors` for each draft and
`config.json`, `tokenizer.json`, `tokenizer_config.json`, `merges.txt` and
`vocab.json` for each target. With the converter dependencies installed and
the snapshots in the current directory, run:

```bash
models_dir=~/.cache/llama-web-bridge/speculative-smoke-models
mkdir -p "$models_dir/eagle3" "$models_dir/dflash"
python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" SGLang-EAGLE3-Qwen3-0.6B-SpecForge \
  --target-model-dir Qwen3-0.6B --outtype f16 \
  --outfile "$models_dir/eagle3/SGLang-EAGLE3-Qwen3-0.6B-SpecForge-F16.gguf"
python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" Qwen3.5-0.8B-DFlash \
  --target-model-dir Qwen3.5-0.8B --outtype f16 \
  --outfile "$models_dir/dflash/Qwen3.5-0.8B-DFlash-Moonlight556-F16.gguf"
```

The `block_dflash2` group needs no conversion: it downloads the LFM3-1.7B
target (1.1 GB) and its DFlash2 draft (206 MB) from their pinned revisions.
Both are under the LFM Open License.

The smoke checks the SHA-256 of each GGUF before loading it.

```bash
node scripts/smoke/speculative.mjs \
  --dist-dir /private/tmp/llama_web_bridge_dist \
  --group all \
  --models-dir ~/.cache/llama-web-bridge/speculative-smoke-models \
  --artifacts-dir /tmp/llama-web-bridge-speculative-smoke
```

### Hosted speech qualification and opt-in smokes

Heavy Qwen3-ASR and Qwen3-TTS gates run in the hosted automated
qualification workflow, not in ordinary CI or the candidate build. Before
publishing, `.github/workflows/bridge_qualification.yml` runs them against the
exact candidate artifact built by `.github/workflows/bridge_candidate.yml`.
The workflow proves the candidate's workflow/run/source identity and unique
artifact ID, verifies every downloaded input checksum, installs Node.js 24 with
the candidate source's locked npm dependencies and Playwright Chromium, requires
GitHub Actions `github-hosted` runner identity, and emits one canonical
attestation. That attestation binds the candidate artifact ID/run/attempt/workflow/digest and the
producing qualification run ID/attempt/workflow/source SHA. The combined
`scripts/release/qualification.mjs qualify` command is therefore workflow-only.

For local reproduction, run the individual smokes directly:

```bash
node scripts/smoke/speech_to_text.mjs \
  --dist-dir /private/tmp/llama_web_bridge_dist \
  --model-path /path/to/Qwen3-ASR-0.6B-Q8_0.gguf \
  --model-sha256 bca259818b50ca7c4c05e9bdb35a5dc04fa039653a6d6f3f0f331f96f6aa1971 \
  --mmproj-path /path/to/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf \
  --mmproj-sha256 41a342b5e4c514e968cb756de6cd1b7be39eff43c44c57a2ef5fc6522e36603d \
  --artifacts-dir /tmp/llama-web-bridge-speech-smoke
```

```bash
node scripts/smoke/text_to_speech.mjs \
  --dist-dir /private/tmp/llama_web_bridge_dist \
  --model-path /path/to/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf \
  --model-sha256 8d18c94acb2addd042f97da63c98be144eafa76d0d9495177eab65130cf85129 \
  --mmproj-path /path/to/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf \
  --mmproj-sha256 6fd65188839bcd6ecc91b277ad471e22a0edfada4699a0fe82f1165c18cfcce2 \
  --memory-mode wasm64 \
  --runtime-mode all \
  --gpu-layers 99 \
  --artifacts-dir /tmp/llama-web-bridge-text-to-speech-smoke
```

For decision-head changes, compare a Laya encoder and head with the Laya
reference fixture (llamadart's
`test/fixtures/decision/laya_0_3_5_reference.json`) through both runtimes and
memory modes. Pass `--config-path` with `rl_agent_config.json` for a head
without `laya.config` metadata, such as the official `model.safetensors`, and
`--gpu-layers 0` to check the CPU path:

```bash
node scripts/smoke/decision.mjs \
  --dist-dir /private/tmp/llama_web_bridge_dist \
  --model-path /path/to/laya-Q8_0.gguf \
  --head-path /path/to/laya-head.safetensors \
  --fixture-path /path/to/laya_0_3_5_reference.json \
  --gpu-layers 99 \
  --artifacts-dir /tmp/llama-web-bridge-decision-smoke
```

For LoRA adapter changes, run a base model and a LoRA adapter trained on it
through both runtimes and memory modes. The smoke defaults to a checksum-pinned
stories15M base and Shakespeare adapter and loads the adapter onto the
state-persistence model to check the mismatch error. The default
`--gpu-layers 0` runs on the CPU. A nonzero value enables WebGPU and skips the
model reload check, because reloading a model on one bridge aborts in headless
Chromium with WebGPU enabled, with or without adapters:

```bash
node scripts/smoke/lora_adapter.mjs \
  --dist-dir /private/tmp/llama_web_bridge_dist \
  --mismatch-model-url "$LLAMA_WEBGPU_SMOKE_MODEL_URL" \
  --mismatch-model-sha256 "$LLAMA_WEBGPU_SMOKE_MODEL_SHA256" \
  --artifacts-dir /tmp/llama-web-bridge-lora-smoke
```

If the smoke downloads from a URL, errors and diagnostics must redact userinfo,
query strings, and fragments before printing the location.

## Agent Workflow Guardrails

- Update `scripts/ci/verify_ci_reliability.mjs` when changing CI, candidate,
  qualification, asset publication, or npm publication workflows or their
  model pins. It checks permissions, environment gates, credential handling,
  pins, failure guards, contract execution, and the ban on Python in workflows.
  Name runnable tests under `tests/` with the `*_test.mjs` suffix. Other files
  there must be helpers imported by a test.
- Rotate the seven model/projector pins together in this guide, `ci.yml`, and
  `bridge_candidate.yml`. `scripts/release/qualification.mjs` carries those
  seven plus the ASR audio pin. Rotate the five speech, TTS, and ASR audio
  pins in `bridge_qualification.yml` too. Update the audio URL and SHA-256 in
  `scripts/smoke/speech_to_text_fixture.json`. The qualification pin test
  compares the audio digest, so check its URL by hand.
- The verifier matches each workflow URL and digest by role against
  `EXPECTED_MODEL_PINS` and matches each literal smoke digest here to its
  preceding model or projector filename. Workflow URLs for a role must match.
  It checks the inventory of mutable Hugging Face refs (the state and
  multimodal models) and the unversioned ASR audio URL. Keep model pins out of
  `README.md` and `AGENTS.md`.
- Run checksum-pinned multimodal inference through direct and worker runtimes
  in normal CI for every llama.cpp pin update, and re-audit the Asyncify
  denylist on all four cores with `scripts/build/verify_asyncify_denylist.sh`
  (CI runs it for every built core and every candidate build, including an
  out-of-pin upstream tag). After an Emscripten bump, also compare
  `capture`'s hard-coded pre-Asyncify passes with the logged `wasm-opt` line.
- Hosted speech qualification rejects memory-mode and worker fallback. The
  candidate manifest must match the compiled core memories and mark speech
  and TTS `required-automated-qualification`. Keep real-device playback,
  intelligibility, speaker-reference fidelity, and WebGPU image generation in
  `unproven_capabilities`.
- Keep the ordinary development and CI pin in `llama_cpp.version`. It holds
  one upstream tag, either stable `vMAJOR.MINOR.PATCH` or development `bNNNN`.
  Publication leaves that pin alone. CI and candidate builds verify the active
  `emcc` against `emsdk.version`. Publication verifies the manifest compiler
  against the exact bridge source's pin.
- Preserve `FORCE_JAVASCRIPT_ACTIONS_TO_NODE24` in CI and publication workflows.
  Upload state-persistence diagnostics only on failure.
- Pass workflow dispatch inputs through `env` and use quoted shell expansions.
  Keep `${{ inputs.* }}` out of workflow `run` scripts.
- Only push branches or tags or publish assets from local agent work when the
  maintainer explicitly requests it.

## Publish Process

Releases are manual: the repository owner dispatches four workflows from
`main`, in order, each after the previous run succeeds. The first three stages
and the preliminary npm jobs require the first attempt. See
[npm publication retries](#npm-publication-retries) for retrying the final job.
After a failed build or qualification, diagnose it and dispatch a new candidate
with the same inputs.
Use one correlation ID for the first three stages, 1–128 characters of `A-Za-z0-9._:-`
starting alphanumeric, such as `manual-v0.1.83`. The input keeps its historical
name `orchestrator_correlation_id` because published manifests and release
notes record it.

The candidate workflow builds all four WebGPU cores and the stable-diffusion.cpp
core in parallel from clean source without CI artifacts or compiler caches. It
runs the JS contract checks once, then packages the verified wrappers, the
image entry and the compiled cores after running the hosted smoke gates. No
hosted gate generates an image: hosted runners have no WebGPU adapter, so the
manifest lists `image_generation_webgpu` under `unproven_capabilities`. The
qualification workflow runs the ASR and TTS gates in parallel against that
candidate, then assembles and re-verifies the canonical attestation. Every job in both workflows checks that it is
running on the first attempt.

Before dispatching `bridge_candidate.yml` for `vX.Y.Z`, merge a release-prep
PR that moves the changelog entries under `## Unreleased` to
`## vX.Y.Z - YYYY-MM-DD` using the planned release date. Keep an empty
`## Unreleased` at the top. Set the candidate's `bridge_source_sha` to a
commit on `main` that includes the changelog update and the candidate gate.
The candidate and npm publication check the committed `CHANGELOG.md` with
`scripts/release/contract.mjs validate-changelog`. It must use LF line endings
and have exactly one `## <release_tag> - YYYY-MM-DD` section for the release tag
with a real calendar date and release notes. The candidate runs the validator
from `bridge_source_sha`.

The candidate builds its JavaScript wrappers with the selected release tag and
checks `LlamaWebGpuBridge.version` in Chromium before loading a core. Asset and
npm publication carry those same candidate bytes. Normal development builds
leave the version undefined.

Gather the inputs. Use the newest stable `llamadart-native` release: the
candidate and publish workflows reject a development (`bNNNN`) native tag, but
nothing checks that native releases are published in order. The
stable-diffusion-native release is the one `stable_diffusion_cpp.version` at
`bridge_source_sha` names; both workflows refuse another tag, a manifest whose
digest differs, and a release whose `upstream.commit` is not the pinned
stable-diffusion.cpp commit. Substitute the actual tags and run IDs for the
examples below.

```bash
NATIVE_TAG=v0.8.0-1
gh release download "$NATIVE_TAG" -R leehack/llamadart-native -p assets.json -O assets.json
jq -r '.llama_cpp_tag, .llama_cpp_commit' assets.json  # upstream_tag, upstream_commit
shasum -a 256 assets.json                              # native_manifest_sha256
SD_NATIVE_TAG="$(node scripts/build/stable_diffusion_cpp_pin.mjs print stable_diffusion_native_tag)"
gh release download "$SD_NATIVE_TAG" -R leehack/stable-diffusion-native -p manifest.json -O sd-manifest.json
shasum -a 256 sd-manifest.json                         # stable_diffusion_native_manifest_sha256
git ls-remote https://github.com/leehack/llama-web-bridge refs/heads/main  # bridge_source_sha
gh api repos/leehack/llama-web-bridge-assets/releases --jq '.[].tag_name' \
  | sort -V | tail -1  # release_tag: the next patch above this
gh api repos/leehack/llama-web-bridge-assets/immutable-releases  # must be enabled
```

1. Build Exact Bridge Candidate:

   ```bash
   gh workflow run bridge_candidate.yml -R leehack/llama-web-bridge --ref main \
     -f orchestrator_correlation_id=manual-v0.1.83 \
     -f bridge_source_sha=<main SHA> \
     -f upstream_tag=<llama_cpp_tag> -f upstream_commit=<llama_cpp_commit> \
     -f native_release_tag="$NATIVE_TAG" -f native_manifest_sha256=<assets.json SHA-256> \
     -f stable_diffusion_native_tag="$SD_NATIVE_TAG" \
     -f stable_diffusion_native_manifest_sha256=<sd-manifest.json SHA-256> \
     -f release_tag=v0.1.83 -f release_rebuild=0 \
     -f assets_immutable_releases_enabled=true
   ```

2. Qualify Exact Bridge Candidate, with the candidate's run ID:

   ```bash
   gh workflow run bridge_qualification.yml -R leehack/llama-web-bridge --ref main \
     -f orchestrator_correlation_id=manual-v0.1.83 -f candidate_run_id=<candidate run ID>
   ```

3. Publish Exact Qualified Bridge Assets, with the step 1 inputs except
   `assets_immutable_releases_enabled`, plus both run IDs (add
   `-f allow_upstream_tag_override=true` only when `upstream_tag` intentionally
   differs from `bridge_source_sha`'s `llama_cpp.version`):

   ```bash
   gh workflow run publish_assets.yml -R leehack/llama-web-bridge --ref main \
     -f orchestrator_correlation_id=manual-v0.1.83 \
     -f bridge_source_sha=<main SHA> \
     -f upstream_tag=<llama_cpp_tag> -f upstream_commit=<llama_cpp_commit> \
     -f native_release_tag="$NATIVE_TAG" -f native_manifest_sha256=<assets.json SHA-256> \
     -f stable_diffusion_native_tag="$SD_NATIVE_TAG" \
     -f stable_diffusion_native_manifest_sha256=<sd-manifest.json SHA-256> \
     -f release_tag=v0.1.83 -f release_rebuild=0 \
     -f candidate_run_id=<candidate run ID> -f qualification_run_id=<qualification run ID> \
     -f publish_approved=true
   ```

4. Publish Exact Qualified Bridge to npm, using the immutable assets release
   from step 3. Complete the one-time setup below before the first dispatch.

   ```bash
   gh workflow run publish_npm.yml -R leehack/llama-web-bridge --ref main \
     -f release_tag=v0.1.83 -f publish_approved=true
   ```

`gh run list -R leehack/llama-web-bridge -w <workflow file> -L 1` shows a run's
ID. Each stage re-verifies everything it consumes: the candidate resolves the
upstream and native tags and checks the native `assets.json` digest and
inventory, and the stable-diffusion-native `manifest.json` digest, tag commit
and upstream commit, which the manifest's `stable_diffusion` block records with
the ggml commit and the carried patches; qualification proves the candidate run and that its manifest carries
the same correlation ID; asset publication re-proves both runs and binds the
attestation to the release inputs, and checks the candidate's
`stable_diffusion` block against the stable-diffusion-native release and the
bridge source. npm publication authenticates the immutable
release, verifies the candidate and publication runs, and downloads the
unexpired qualification attestation by artifact ID to confirm it covers the
exact release files. Dispatch step 4 while the qualification artifacts are
still available.

### Asset publication invariants

- **Immutable-release governance.** The candidate lacks permission to query
  assets repository governance. It requires and records the dispatch assertion
  `assets_immutable_releases_enabled=true`. Publication binds that assertion
  to the exact run-owned prequalification record and checks the
  live `immutable-releases` endpoint before ref or release mutation. The
  response must be HTTP 200 with the exact `enabled` and `enforced_by_owner`
  fields and boolean `enabled: true`.
- **Environment and credentials.** Set up `bridge-assets-publication` with
  administrator bypass disabled, custom deployment branches limited to
  `main`, and the environment-scoped `WEBGPU_BRIDGE_ASSETS_PAT`. The
  solo-maintainer contract requires no reviewers or self-review rule.
  `publish_approved=true` is the owner’s explicit approval. The default job
  token verifies the environment before the privileged job and again before
  its first PAT-bearing step, using the trusted workflow commit’s validator.
  Each PAT-bearing step
  requires a nonempty value without printing it. The PAT needs read access to
  provenance repositories plus write access and Administration read on
  `leehack/llama-web-bridge-assets`. It needs no permission to dispatch
  workflows in the bridge repository.
- **Exact inputs.** The candidate is the only build of publishable bytes.
  Its manifest embeds its run ID and URL, so a rebuild cannot reuse an
  attestation. Asset publication downloads candidate and qualification
  artifacts by immutable ID and verifies both runs and the attestation before
  and inside the privileged job. The trusted workflow commit supplies the
  publication policy. The selected bridge source supplies the exact
  harness, toolchain pin, and build identity.
- **Readback.** Every complete release, including a published noop, must
  resolve the exact tag commit. Independent reads by tag and release ID must
  agree on the published release identity and report boolean `immutable: true`.
  Verify the published digests with
  `gh release verify <tag> --repo leehack/llama-web-bridge-assets --format json`.
  The attestation must use `https://in-toto.io/attestation/release/v0.2`, the
  signer `https://dotcom.releases.github.com`, and the live release database
  ID. A mismatch is non-retryable `immutable-publication-unverified`.
- **Recovery.** Publication evaluates release histories by channel. It can
  recover exact ref-only partial states. Incomplete or mismatched published
  releases are never filled in, deleted, retagged, or overwritten. A failed
  post-mutation query records retryable `mutation-unknown` instead of guessing.
  Retry partial publication with a fresh first-attempt dispatch and the same
  candidate and qualification IDs. Each output tag belongs to one candidate.

New bridge asset tags are npm-shaped `vMAJOR.MINOR.PATCH` with rebuild `0`:
take the next free patch version above the newest published tag.
`scripts/release/contract.mjs validate-release` rejects
a new `-N` tag in the candidate and publish workflows, because npm orders
`vMAJOR.MINOR.PATCH-N` as a prerelease. Earlier `-N` bridge tags, the native
forms `vMAJOR.MINOR.PATCH-N`, `bNNNN` and `bNNNN-N`, historical
`bNNNN-llamadart.N` and prior wrapper forms are read-only compatibility inputs.

### One-time npm setup

1. In the bridge repository's GitHub settings, create the
   `bridge-npm-publication` environment. Disable administrator bypass, choose
   **Selected branches and tags**, and add only the branch `main`. Leave the
   environment without required reviewers or secrets.
2. Claim `llama-web-bridge` on npm from the maintainer's account. npm requires an
   existing package before it can bind a Trusted Publisher. For the initial
   claim, use a minimal `0.0.0-claim.0` package in a scratch directory under the
   `bootstrap` dist-tag, then deprecate that version. The first qualified
   release will set `latest`.
3. In the package's npm access settings, add a GitHub Actions Trusted Publisher
   with organization or user `leehack`, repository `llama-web-bridge`, workflow
   filename `publish_npm.yml`, and environment `bridge-npm-publication`. Allow
   publishing. After the first successful OIDC publish, set the package's
   publishing access to require two-factor authentication and disallow tokens.

The workflow accepts stable unsuffixed tags with rebuild `0` and rejects
`v0.0.0` and fixture manifests. It requires an HTTP 404 for the version before
running `npm publish` once with npm's fetch retries disabled. After publishing,
it polls version metadata, dist-tags, and attestations, then polls the tarball
under the same 30-minute deadline. It backs off from 15 to 60 seconds for 404s,
transient server failures, and transient network errors. Metadata or digest
mismatches fail immediately. The workflow verifies the tarball's digests, the
`latest` tag, and signed provenance before uploading a
`bridge-npm-publication-outcome` receipt.

### npm publication retries

The `validate-request`, `verify-npm-environment`, and `stage-and-verify-package`
jobs run only on the first attempt. If any of these jobs fails or is rerun,
that workflow run can no longer publish, even if the job succeeded on the
first attempt. Dispatch `publish_npm.yml` again. **Re-run all jobs** fails
the first-attempt check.

If `publish-npm` fails before or during publication, fix the cause and use
**Re-run failed jobs**. Only the repository owner can retry from `main`. The
job verifies its first-attempt staging record and artifact metadata before
downloading the same artifact by ID. It rechecks the tarball digests and
publication environment, requires the registry to return HTTP 404 for the
version, and verifies provenance for the attempt that published.

If npm accepted the publish and only readback failed, check the published
version and its provenance on npm.

## CI change selection and compiler cache

CI always runs the shared JS and workflow contracts. An explicit allowlist in
`scripts/ci/ci_scope.mjs` lets known documentation and tooling-only changes avoid the
WASM builds. Runtime JS, C++, browser harnesses, build inputs, workflows, pins,
and unknown paths retain the pinned build/smoke lane. Rename and
deletion comparisons include both paths. The `CI validation` result always
reports and rejects failed, cancelled, missing, or unexpectedly skipped work.
Only superseded PR runs are cancelled; main/manual runs remain independent.

CI builds the four core variants in parallel. Each variant can restore its
generated core JS and WASM using an exact key for the runner OS and architecture,
Emscripten version, verified llama.cpp commit, and a Git tree fingerprint. The
fingerprint covers tracked paths, modes, and blob IDs for the bridge native
sources, CMake inputs, the build scripts and their local imports, and the CI
workflow. Every selected run combines the cores with the checked-in JS wrappers
and runs the browser smokes. The separate JS checks verify the wrappers against
their sources.

On a core cache miss, CI restores a per-variant Emscripten sysroot cache
(`EM_CACHE`) keyed by runner OS, architecture, and exact SDK version. The
per-variant ccache key also includes the llama.cpp commit and native build
inputs. It can reuse objects from the same toolchain and upstream commit
because ccache verifies compiler contents, source inputs, and compile flags.
Only pushes to `main` save missing core, Emscripten, and ccache entries.
The `build-sd-core` job builds the stable-diffusion.cpp core the same way,
keyed by the verified stable-diffusion.cpp commit and a fingerprint of its own
inputs, so a change to the llama.cpp cores alone restores it. It runs the
model-free browser cases; hosted runners have no WebGPU adapter that can
generate.
Candidate and publication workflows do not consume these CI caches or use this
change selector.
