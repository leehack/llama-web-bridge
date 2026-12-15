#!/usr/bin/env bash
# Re-links one built core under EMCC_DEBUG, captures the module Binaryen hands
# to --asyncify and verifies cmake/asyncify_remove.cmake against it. Run it
# after build_bridge.sh with the same *_BUILD_DIR variables; the built
# artifacts are restored afterwards.
set -euo pipefail

ROOT_DIR="$(git rev-parse --show-toplevel)"
VARIANT="${1:-${WEBGPU_BRIDGE_VARIANT:-}}"

case "$VARIANT" in
  wasm32) BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/.build/webgpu_bridge}"; CORE=llama_webgpu_core ;;
  wasm64) BUILD_DIR="${MEM64_BUILD_DIR:-$ROOT_DIR/.build/webgpu_bridge_mem64}"; CORE=llama_webgpu_core_mem64 ;;
  wasm32_st) BUILD_DIR="${SINGLE_THREAD_BUILD_DIR:-$ROOT_DIR/.build/webgpu_bridge_st}"; CORE=llama_webgpu_core_st ;;
  wasm64_st) BUILD_DIR="${SINGLE_THREAD_MEM64_BUILD_DIR:-$ROOT_DIR/.build/webgpu_bridge_mem64_st}"; CORE=llama_webgpu_core_mem64_st ;;
  *) echo "usage: verify_asyncify_denylist.sh wasm32|wasm64|wasm32_st|wasm64_st" >&2; exit 2 ;;
esac

if [[ ! -f "$BUILD_DIR/artifacts/$CORE.wasm" ]]; then
  echo "error: $BUILD_DIR/artifacts/$CORE.wasm is missing; build the $VARIANT core first" >&2
  exit 1
fi

SCRATCH="$(mktemp -d)"
mkdir "$SCRATCH/built"
cp -p "$BUILD_DIR/artifacts/$CORE.js" "$BUILD_DIR/artifacts/$CORE.wasm" "$SCRATCH/built/"
restore() {
  cp -p "$SCRATCH/built/$CORE.js" "$SCRATCH/built/$CORE.wasm" "$BUILD_DIR/artifacts/"
  rm -rf "$SCRATCH"
}
trap restore EXIT

echo "[asyncify] relinking $VARIANT under EMCC_DEBUG"
rm -f "$BUILD_DIR/artifacts/$CORE.js" "$BUILD_DIR/artifacts/$CORE.wasm"
TMPDIR="$SCRATCH" EMCC_DEBUG=1 EMCC_DEBUG_SAVE=1 cmake --build "$BUILD_DIR" > "$SCRATCH/link.log" 2>&1 || {
  tail -n 40 "$SCRATCH/link.log" >&2
  exit 1
}

node "$ROOT_DIR/scripts/build/verify_asyncify_remove.mjs" capture "$SCRATCH/emscripten_temp" "$SCRATCH/pre-asyncify.wasm"
node "$ROOT_DIR/scripts/build/verify_asyncify_remove.mjs" verify "$SCRATCH/pre-asyncify.wasm" --link-log "$SCRATCH/link.log"
