# Carried stable-diffusion.cpp patches

The stable-diffusion.cpp WebGPU core (`sd/`, tracked in #379) builds the
upstream commit named by `stable_diffusion_cpp.version`, which is the commit a
stable-diffusion-native release builds. Carry a small patch only when that
commit has a reproduced WebAssembly problem the bridge cannot repair in its
own source or build settings. Upstream reports are filed by the maintainer.

The series uses the same format and tooling as the
[llama.cpp series](../llama.cpp/README.md), through
`scripts/build/stable_diffusion_cpp_patches.mjs`: one `tracking` issue, an
upstream issue, PR or pinned source permalink, the
CMake `target`, and a `wasm_marker` per patch. Unlike the llama.cpp series, a
patch may edit a header. The tool then compiles every `.c` or `.cpp` file next
to that header that includes it by its quoted name from the patched copy, and
refuses the patch when anything else under the header's top-level directory
includes a file of that name. A patch against the bundled WebGPU shaders
links the pinned `leejet/ggml` source. CMake embeds those patches in the SD core
using the bundled shader generator and a copy of the shader inputs in the build
directory.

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

## Two-dimensional WebGPU tensor copies (#387)

`0003-webgpu-copy-2d-dispatch.patch` flattens the two dispatch dimensions before
copying a tensor. At 512 × 512, SD-Turbo's full VAE copies 67,108,864 floats in
its final upsample. A device running 1,024 threads per workgroup dispatches
32,768 × 2 workgroups for that tensor. The old shader wrote the first half
twice and left the rest unwritten. The patch carries the indexing fix from
[llama.cpp #32576](https://github.com/ggml-org/llama.cpp/pull/32576). Run the
image-generation smoke with `--gpu --full-vae --full-vae-reference` to qualify
this path against a native reference.

## WebGPU buffer limit on wasm32 (#443)

`0004-webgpu-clamp-max-buffer-size.patch` clamps `maxBufferSize` to
`SIZE_MAX & ~3` before ggml returns it as a `size_t`. The multiple of 4 keeps
`alloc_buffer`'s round-up to a multiple of 4 from wrapping a request of
4,294,967,293 bytes or more to 0 on wasm32. It clamps
`maxStorageBufferBindingSize` the same way where `buffer_memset` and
`buffer_set_tensor_n` store it in a `size_t` (#463).

Chromium 141 reports 4,294,967,296, which
wraps to 0 in the 32-bit core. `backend_can_allocate_op` then rejects every
tensor and stable-diffusion.cpp runs CLIP, the UNet and the VAE on the CPU
backend: SDXS took about 70 s per image instead of 0.3 s, with 2 shader modules
and 25.8 dB PSNR against the native image. Chromium 147 and
160 report 4,294,967,292 and were unaffected (verified). Retire it only once
upstream ggml also clamps `maxStorageBufferBindingSize` where it is stored in a
`size_t`, because retiring the carry drops those clamps too.

## WGSL subgroup_id (#443)

`0005-webgpu-require-subgroup-id.patch` is the stable-diffusion.cpp copy of
[llama.cpp patch 0005](../llama.cpp/README.md): ggml-webgpu used shaders with
`@builtin(subgroup_id)` and `@builtin(num_subgroups)` whenever the adapter has
`subgroups`, but Chromium 134-143 lack the WGSL `subgroup_id` language feature.
It was hidden behind 0004 on Chromium 141, because the CPU fallback compiled no
subgroup shader. The retirement fragment matches a full `supports_subgroups`
assignment that requires both features. If upstream uses a different form,
review the patch during the pin update. Verify Chromium 141's fallback and
Chromium 147 or later's subgroup path before removing the carry.

Qualify both patches with `scripts/smoke/sd_webgpu_compat.mjs` against the
native SDXS image (seed 42, 1 step, 512 × 512) on Chromium 141 and on a current
Chromium. Its `max-buffer-4g-no-subgroup-id` case overrides the adapter limit
and hides `subgroup_id`, so each patch fails it on any Chromium. A Chromium 141
run with both patches measured 31 shader modules, 0.29 s warm and 51 dB PSNR.
