# stable-diffusion.cpp on WebGPU: Phase 0 harness (llamadart#969)

Experiment code for Phase 0 of the llamadart#969 plan. Not shipped, not part
of the bridge build or CI. Results live in
`llamadart-evidence/plan-969/phase0/`.

- `patches/`: candidate carried patches against stable-diffusion.cpp
  `5dcfa798` (the `stable-diffusion-native` `v0.4.0-2` pin). They apply in
  numeric order.
- `sd_phase0.cpp`: C surface (`w969_*`) over `stable-diffusion.h`; the same
  file builds natively as a CLI for the Metal reference.
- `gguf_probe.cpp`: reports what stable-diffusion.cpp's `GGUFReader` and
  ggml's `gguf` parser read from a file (E1).
- `web/`: worker runner, page and Playwright driver. Storage modes:
  `memfs`, `wasmfs-opfs` (WasmFS OPFS backend), `bridge-opfs` (the bridge's
  `llama_webgpu_js_model_fs` external reader over an OPFS sync access handle,
  `readAhead=<bytes>` adds a read-ahead window).
- `tools/`: PSNR compare (writes PNGs) and a synthetic GGUF writer.

```bash
export W969_ROOT=~/.cache/w969-phase0     # sdcpp/, models/, variants/, ccache/
git clone --filter=blob:none https://github.com/leejet/stable-diffusion.cpp.git $W969_ROOT/sdcpp
git -C $W969_ROOT/sdcpp checkout 5dcfa79801213f23e27b3e83617350ebb8ea93aa
git -C $W969_ROOT/sdcpp submodule update --init ggml

# Emscripten 6.0.8 from ~/.cache/emsdk; <patches> is a comma list or "none".
spike/sd-phase0/build.sh wasm-p12 1,2 [-DW969_PTHREAD_POOL_SIZE=8 ...]
# Native reference against the stable-diffusion-native runtime tarball:
spike/sd-phase0/build.sh native-sdn none -DW969_SDN_RUNTIME=<extracted runtime>

node spike/sd-phase0/web/run_browser.mjs --build $W969_ROOT/variants/wasm-p12/build \
  --model <sdxs.gguf> --out <dir> --name <label> storage=bridge-opfs readAhead=16777216 runs=4
node spike/sd-phase0/tools/compare.mjs <reference.ppm> <dir>/<label>.ppm
```

`run_matrix.sh <out-dir>` runs the timed E3–E9 rows against the built
variants (`W969_REF_SDXS` and `W969_REF_TURBO` name the native reference
PPMs); `tools/e10_adapter.mjs` lists the WebGPU adapter per flag set and runs
on hosted Ubuntu through `.github/workflows/w969_e10_adapter.yml`.
