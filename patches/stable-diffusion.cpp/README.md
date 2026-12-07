# Carried stable-diffusion.cpp patches

The stable-diffusion.cpp WebGPU core (`sd/`, tracked in #379) builds the
upstream commit named by `stable_diffusion_cpp.version`, which is the commit a
stable-diffusion-native release builds. Carry a small patch only when that
commit has a reproduced WebAssembly problem the bridge cannot repair in its
own source or build settings. Upstream reports are filed by the maintainer.

The series uses the same format and tooling as the
[llama.cpp series](../llama.cpp/README.md), through
`scripts/build/stable_diffusion_cpp_patches.mjs`: one `tracking` issue, an
upstream issue, PR or pinned `leejet/stable-diffusion.cpp` permalink, the
CMake `target`, and a `wasm_marker` per patch. Unlike the llama.cpp series, a
patch may edit a header. The tool then compiles every `.c` or `.cpp` file next
to that header that includes it by its quoted name from the patched copy, and
refuses the patch when anything else under the header's top-level directory
includes a file of that name.

To check a local build against the pinned checkout:

```sh
node scripts/build/stable_diffusion_cpp_patches.mjs verify "$SD_CPP_DIR" "$OUT_DIR"/sd_webgpu_core.wasm
```

Pass `-DLLAMADART_SD_CPP_PATCH_QUALIFICATION=ON` to `emcmake cmake -S sd` to
warn and skip non-applicable patches when qualifying another upstream commit.

Recheck every patch when `stable_diffusion_cpp.version` moves to a new
stable-diffusion-native release, and retire it once that upstream contains a
tested fix.

## 64-bit GGUF tensor offsets (#380)

`0001-gguf-tensor-offset-uint64.patch` stores the tensor offset read by
stable-diffusion.cpp's own GGUF reader as `uint64_t`. GGUF stores it as 64
bits; with `size_t` a wasm32 build reads 4 bytes and misparses every following
tensor. The loader then falls back to ggml's parser, which needs a caught
throw, peaks 1.75 GB higher and loads five times slower, and a tensor with more
than four dimensions cannot load at all. `tests/bridge/sd_core_browser_test.mjs`
enumerates such a GGUF in Chromium and fails without the patch.

## Loading tensors on the calling thread (#381)

`0002-loader-calling-thread.patch` loads tensors with one thread on
Emscripten and runs a single loader thread on the caller instead of a
`std::thread`. WebGPU objects belong to the thread that created the device, so
a weight upload from a worker fails (`reading 'writeBuffer'`). Hosted CI has
no WebGPU adapter with `shader-f16`; the WebGPU case of
`tests/bridge/sd_core_browser_test.mjs` checks this patch locally.
