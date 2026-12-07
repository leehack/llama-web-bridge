#!/usr/bin/env bash
# llamadart#969 Phase 0: runs the timed browser matrix (E3-E9) against built
# variants. Run on a quiet machine; each row is one fresh Chromium.
#   run_matrix.sh <evidence-dir> [row-filter-regex]
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="${W969_ROOT:-$HOME/.cache/w969-phase0}"
out="$1"
filter="${2:-.}"
M="$root/models"
V="$root/variants"
SDXS="$M/sdxs-512-tinySDdistilled_Q8_0.gguf"
TURBO="$M/sd_turbo-f16-q8_0.gguf"
profile="$root/profile-opfs"
mkdir -p "$out" "$profile"

row() {
  local name="$1" variant="$2" model="$3" timeout="$4"
  shift 4
  [[ "$name" =~ $filter ]] || return 0
  local extra=()
  [[ "$model" == "$TURBO" ]] && extra=(--taesd "$M/taesd.safetensors")
  node "$here/web/run_browser.mjs" --build "$V/$variant/build" --model "$model" ${extra[@]+"${extra[@]}"} \
    --profile "$profile" --out "$out" --name "$name" --timeout "$timeout" "$@" 2>&1 | grep -E '^\{|^FAILED' || true
  local ref
  if [[ -f "$out/$name.ppm" ]]; then
    ref="$W969_REF_SDXS"
    [[ "$model" == "$TURBO" ]] && ref="$W969_REF_TURBO"
    node "$here/tools/compare.mjs" "$ref" "$out/$name.ppm" | sed "s/^/  /"
  fi
}

# E3/E5/E8/E9: SDXS 512x512, 1 step, memfs staging, 5 runs (run 0 is cold).
row e3-p12-sdxs            wasm-p12         "$SDXS" 240 storage=memfs threads=1 runs=5
row e5-p12-exnone-sdxs     wasm-p12-exnone  "$SDXS" 240 storage=memfs threads=1 runs=5
row e8-p12-upggml-sdxs     wasm-p12-upggml  "$SDXS" 240 storage=memfs threads=1 runs=5
row e9-p12-os-sdxs         wasm-p12-os      "$SDXS" 240 storage=memfs threads=1 runs=5

# E4: 651 MiB load from OPFS (twice per row so the second is warm).
for pass in 1 2; do
  row e4-p12-wasmfsopfs-$pass         wasm-p12  "$SDXS" 600 storage=wasmfs-opfs threads=1 runs=2
  row e4-p124-wasmfsopfs-$pass        wasm-p124 "$SDXS" 600 storage=wasmfs-opfs threads=1 runs=2
  row e4-p12-bridgeopfs-ra0-$pass     wasm-p12  "$SDXS" 600 storage=bridge-opfs readAhead=0 threads=1 runs=2
  row e4-p12-bridgeopfs-ra16m-$pass   wasm-p12  "$SDXS" 600 storage=bridge-opfs readAhead=16777216 threads=1 runs=2
  row e4-p124-bridgeopfs-ra0-$pass    wasm-p124 "$SDXS" 600 storage=bridge-opfs readAhead=0 threads=1 runs=2
done

# E6: n_threads against the pthread pool (a hang shows as a timeout).
row e6-pool4-t1    wasm-p12        "$SDXS" 180 storage=memfs threads=1 runs=3
row e6-pool4-t2    wasm-p12        "$SDXS" 180 storage=memfs threads=2 runs=3
row e6-pool4-t3    wasm-p12        "$SDXS" 180 storage=memfs threads=3 runs=3
row e6-pool4-t4    wasm-p12        "$SDXS" 180 storage=memfs threads=4 runs=3
row e6-pool8-t4    wasm-p12-pool8  "$SDXS" 180 storage=memfs threads=4 runs=3
row e6-pool8-t8    wasm-p12-pool8  "$SDXS" 180 storage=memfs threads=8 runs=3
row e6-pool16-t4   wasm-p12-pool16 "$SDXS" 180 storage=memfs threads=4 runs=3
row e6-pool16-t8   wasm-p12-pool16 "$SDXS" 180 storage=memfs threads=8 runs=3

# E7: SD-Turbo Q8 + TAESD from OPFS, 4 steps, auto_fit on and off.
row e7-p12-turbo-taesd-fit1 wasm-p12 "$TURBO" 900 storage=bridge-opfs readAhead=16777216 threads=1 runs=3 steps=4 taesd=1 autoFit=1
row e7-p12-turbo-taesd-fit0 wasm-p12 "$TURBO" 900 storage=bridge-opfs readAhead=16777216 threads=1 runs=3 steps=4 taesd=1 autoFit=0
