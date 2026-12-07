#!/usr/bin/env bash
# llamadart#969 Phase 0: builds one stable-diffusion.cpp WebGPU harness variant.
#
#   build.sh <variant> <patches> [cmake -D args...]
#
# <patches> is a comma list of patch numbers from patches/ (e.g. 1,2,4) or "none".
# Sources: $W969_ROOT/sdcpp (stable-diffusion.cpp 5dcfa798 with its ggml
# submodule) is cloned per variant into $W969_ROOT/variants/<variant>/sdcpp,
# so the pristine checkout is never patched.
# A variant named native-* builds for macOS/Metal instead of Emscripten.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="${W969_ROOT:-$HOME/.cache/w969-phase0}"
variant="$1"
patches="$2"
shift 2

dir="$root/variants/$variant"
rm -rf "$dir/sdcpp"
mkdir -p "$dir"
cp -c -R "$root/sdcpp" "$dir/sdcpp" 2>/dev/null || cp -R "$root/sdcpp" "$dir/sdcpp"
if [[ "$patches" != none ]]; then
  IFS=, read -ra numbers <<<"$patches"
  for n in "${numbers[@]}"; do
    file=$(ls "$here"/patches/000"$n"-*.patch)
    git -C "$dir/sdcpp" apply "$file"
    echo "applied $(basename "$file")"
  done
fi

export CCACHE_DIR="$root/ccache"
export CCACHE_BASEDIR="$dir"
export CCACHE_NOHASHDIR=1
jobs="${W969_JOBS:-10}"
if [[ "$variant" == native-* ]]; then
  cmake -S "$here" -B "$dir/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    -DW969_SDCPP_DIR="$dir/sdcpp" "$@" >"$dir/configure.log"
else
  export PATH="$HOME/.cache/emsdk/upstream/emscripten:$HOME/.cache/emsdk/upstream/bin:$PATH"
  export EM_CONFIG="$HOME/.cache/emsdk/.emscripten"
  export EM_CACHE="$root/emcache"
  emcc --version | head -1
  emcmake cmake -S "$here" -B "$dir/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    -DW969_SDCPP_DIR="$dir/sdcpp" -DW969_BRIDGE_SRC="$here/../../src" "$@" >"$dir/configure.log"
fi
start=$(date +%s)
cmake --build "$dir/build" -j "$jobs" >"$dir/build.log" 2>&1 || { tail -40 "$dir/build.log"; exit 1; }
echo "built $variant in $(( $(date +%s) - start ))s"
ls -l "$dir/build"/sd_phase0* 2>/dev/null || true
