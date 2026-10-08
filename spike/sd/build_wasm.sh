#!/usr/bin/env bash
# llamadart#780 spike: builds one sd_spike wasm variant with the emsdk pinned in emsdk.version.
#
#   third_party/sdcpp          stable-diffusion.cpp 3f8527a46c + ggml 89c4413f, with spike/sd/patches applied
#   third_party/llama_cpp_v060 `git archive v0.6.0 ggml` of llama.cpp (only for -DSD_SPIKE_GGML_DIR)
#
# usage: build_wasm.sh <build-dir> [cmake -D args...]
#   bridge-like:        -DSD_SPIKE_EXCEPTIONS=none -DSD_SPIKE_PTHREAD_POOL_SIZE=16
#   JSPI:               -DSD_SPIKE_EXCEPTIONS=wasm -DSD_SPIKE_JSPI=ON -DSD_SPIKE_PTHREAD_POOL_SIZE=16
#   llama.cpp v0.6.0:   -DSD_SPIKE_GGML_DIR=$PWD/third_party/llama_cpp_v060/ggml
#   memory64:           -DSD_SPIKE_MEM64=ON
# Run a build with: node spike/sd/web/run_browser.mjs --build <build-dir> --model <gguf> --out <dir> --name <label> \
#   backend=webgpu|cpu threads=4 runs=6 gnMode=0|1 storage=memfs|opfs schedStats=0|1
set -euo pipefail
root="$(git rev-parse --show-toplevel)"
build_dir="$1"
shift
emcmake cmake -S "$root/spike/sd" -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$build_dir" -j "$(sysctl -n hw.logicalcpu 2>/dev/null || nproc)"
