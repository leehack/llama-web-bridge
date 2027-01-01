# Carried llama.cpp patches

Prefer a llama.cpp release that contains the fix. Carry a small patch when a
bridge build has a reproduced runtime problem that cannot be repaired in the
bridge's own source or build settings.

Each `series.json` entry names a patch, the CMake `target` that compiles its
source, the bridge `tracking` issue, and a `wasm_marker` compiled by the patch.
Use an upstream issue or PR for `upstream` when one exists. Otherwise use a
GitHub permalink with the full upstream commit SHA and the source line or
line range. The release candidate workflow runs `verify-release` before
compiling any core to reject unresolved placeholders.
A patch is a unified diff of one existing
`.c` or `.cpp` translation unit. Edit a scratch copy to produce the diff and
leave the upstream checkout intact.

CMake checks the series in filename order. Every hunk needs one exact,
whole-line match, and each patch applies as a unit. The target builds the
resulting source from `<build>/llama.cpp-patched/`. A default build fails on
a mismatch. When explicitly qualifying another upstream in a separate build
directory, pass `-DLLAMADART_LLAMA_CPP_PATCH_QUALIFICATION=ON` to
`emcmake cmake` to warn and skip a non-applicable patch. Keep strict mode for
CI and release candidate builds.

A build checks the Wasm binary for every applied patch's marker. CI checks
each core again before uploading or saving it, including on a core cache
hit. To check all local outputs against the pinned source:

```sh
node scripts/build/llama_cpp_patches.mjs verify "$LLAMA_CPP_DIR" "$OUT_DIR"/llama_webgpu_core*.wasm
```

When a tested upstream repair lands, optionally set `upstream_fix` to a
literal source fragment that identifies the repair. Builds skip the carry and
its marker only if the untouched source for that entry contains the exact
fragment. A fragment can span multiple lines with `\n` and must include enough
context to identify the repaired behavior.
Use the original affected model and backend to verify that the new upstream
works without the carry before removing it. The release candidate already
records the bridge source commit containing the series and the exact
upstream commit it built.

## llama.cpp v1.3.0

Patches 0001–0006 apply unchanged to v1.3.0
(`f1abd29bce8675f9c57a8d970e8a520b37f87b2a`). The source links in
`series.json` point to the affected paths in that release.
The Asyncify verifier accounts for the new upstream call paths without an additional carry.

| Patch | Why it still applies |
| --- | --- |
| 0001 | The WebGPU tensor upload still issues one `WriteBuffer` for the aligned payload without a queue drain. |
| 0002 | The staging buffer can shrink between tensors, but each non-host tensor still needs one full read. |
| 0003 | The GGUF file closes only after the parser returns. |
| 0004 | The MTMD resize allocates its destination before validating dimensions. Wuffs replaces the image decoder, and this code runs after decoding. |
| 0005 | `supports_subgroups` still checks only the adapter feature. The retirement fragment does not match. |
| 0006 | `get_max_size` still returns the raw limit, and memset and batched tensor uploads still narrow the binding limit to `size_t`. The retirement fragment does not match. |

## WebGPU weight uploads

`0001-webgpu-weight-upload-batching.patch` splits browser WebGPU weight writes
into at most 32 MiB each and waits for queue completion after every 64 MiB of
aligned weight writes on that queue. It uses the backend's existing timed
`WaitAny` path, which Emdawnwebgpu fulfills asynchronously through
`GPUQueue.onSubmittedWorkDone()`. Bridge model loads enter Wasm through
async `ccall`, and the bridge serializes operations on the core while the
load yields.

## Model file reads in WebAssembly

`0002-chunked-model-loader-read.patch` caps the non-host tensor upload
scratch allocation at 16 MiB. It keeps WebGPU upload offsets four-byte
aligned and validates complete quantization blocks when tensor checks are
enabled. Retire it after verifying the original Gemma 4 E2B and Voxtral 4B
loads against an upstream implementation that bounds this scratch allocation.

## GGUF file close

`0003-gguf-close-file-on-reader-exception.patch` makes `gguf_init_from_file`
close its `FILE` in a `catch (...)` and rethrow when the header parser throws.
The bridge cannot reach that `FILE` from its own source: a corrupt or oversized
header would otherwise leave the staged file open until the core is disposed.
The rethrow keeps the existing error path to the model and projector loaders.
Retire it when upstream owns the `FILE` with RAII or catches around the parse.

## Multimodal image resize

`0004-mtmd-defer-resize-dst-allocation.patch` defers allocating the destination
until the resize dimensions pass validation. This keeps a rejected resize from
leaving its destination buffer in the Wasm heap when a preprocessor frame is
skipped during exception handling. Retire it when upstream defers the
allocation or validates the dimensions before allocating in `img_tool::resize`.

## WebGPU subgroup_id support

`0005-webgpu-require-subgroup-id.patch` uses subgroup shaders only when the
browser has both the adapter `subgroups` feature and the WGSL `subgroup_id`
language feature. Chromium 134-143 have only the former, and the core aborted
while parsing shaders that use `@builtin(subgroup_id)`. The fallback shaders
need neither. The retirement fragment matches a full `supports_subgroups`
assignment that requires both features. If upstream uses a different form,
review the patch during the pin update. Verify Chromium 141's fallback and
Chromium 147 or later's subgroup path before removing the carry.

## WebGPU buffer limit on wasm32 (#448)

`0006-webgpu-clamp-max-buffer-size.patch` clamps `maxBufferSize` to
`SIZE_MAX & ~3` before ggml-webgpu returns it from `get_max_size` as a
`size_t`. The multiple of 4 keeps `alloc_buffer`'s round-up to a multiple of 4
from wrapping a request of 4,294,967,293 bytes or more to 0 on wasm32. It
clamps `maxStorageBufferBindingSize` the same way where `buffer_memset` and
`buffer_set_tensor_n` store it in a `size_t`, since 2^32 would wrap to 0
there too (#452).

Chromium 141 reports a `maxBufferSize` of 4,294,967,296, which wraps to 0 in
the 32-bit core. Loading does not fall back to the CPU, but
`ggml_backend_buft_alloc_buffer_n_plan` then puts every tensor in its own
`wgpu::Buffer`, and the graph allocator opens a chunk per tensor.
Qwen3.5-0.8B Q4_K_M created 385 storage buffers on Chromium 141.0.7390.37
without the patch and 5 with it or with a 4,294,967,292 limit, which Chromium
147 and later report.
The patch logs the effective limit once at debug level. That message is its
marker, compiled into the wasm64 cores too, where the clamp does nothing.
The retirement fragment is the whole `get_max_size` function returning
`std::min<uint64_t>(...maxBufferSize, SIZE_MAX & ~static_cast<size_t>(3))`,
because retiring the carry also drops the binding-size clamps. Any other
spelling of the repair keeps the carry, and the patch then fails to apply if
upstream changed the return, so review it during the pin update. Verify
Chromium 141 with a 4 GiB `maxBufferSize` and Chromium 147 or later before
removing the carry.

## Auto flash-attention fallback KV layout (#484)

`0007-auto-fa-recreate-kv-cache.patch` adapts
[ggml-org/llama.cpp#26460](https://github.com/ggml-org/llama.cpp/pull/26460)
(`8f3abefc738d5bd2a69160ec861281716094ece5`, mirroring
[llamadart-native#362](https://github.com/leehack/llamadart-native/issues/362)
/ [#363](https://github.com/leehack/llamadart-native/pull/363)) to
`src/llama-context.cpp` alone. When `LLAMA_FLASH_ATTN_TYPE_AUTO` resolves to
disabled during the constructor's initial `sched_reserve()` — such as on WebGPU
without the adapter `subgroups` feature or WGSL `subgroup_id` — pinned v1.2.0
keeps the non-transposed V cache (`v_trans = 0`) allocated before
`resolve_fused_ops()` ran, paying per-layer V transposes and rejecting states
saved under explicit `flashAttention: 0` (`disabled`).

Because the bridge carries single-file translation-unit patches only (no
headers), a trivially destructible `thread_local` pointer scope exposes
`params_mem` to the constructor's initial `sched_reserve()`, which resets and
recreates the empty memory module with `v_trans = 1` and logs
`flash attention disabled, recreating the memory with transposed V`. State
interoperability between `disabled` and auto-fallback contexts is restored;
pre-fix serialized states saved by an affected auto-fallback context store
`v_trans = 0` and are rejected on load (`failed to restore kv cache`;
llama.cpp logs `incompatible V transposition`). The patch
retires automatically via `upstream_fix` once upstream defines
`bool llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs)`.
Verify `scripts/smoke/subgroup_id.mjs` before removing the carry.
