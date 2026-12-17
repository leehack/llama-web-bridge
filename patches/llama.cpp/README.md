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
