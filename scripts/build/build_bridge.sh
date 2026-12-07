#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(git rev-parse --show-toplevel)"
BRIDGE_DIR="$ROOT_DIR"

DEFAULT_LLAMA_CPP_DIR="$ROOT_DIR/third_party/llama_cpp"
SIBLING_LLAMA_CPP_DIR="$ROOT_DIR/../llama.cpp"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$DEFAULT_LLAMA_CPP_DIR}"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/.build/webgpu_bridge}"
MEM64_BUILD_DIR="${MEM64_BUILD_DIR:-$ROOT_DIR/.build/webgpu_bridge_mem64}"
SINGLE_THREAD_BUILD_DIR="${SINGLE_THREAD_BUILD_DIR:-$ROOT_DIR/.build/webgpu_bridge_st}"
SINGLE_THREAD_MEM64_BUILD_DIR="${SINGLE_THREAD_MEM64_BUILD_DIR:-$ROOT_DIR/.build/webgpu_bridge_mem64_st}"
DEFAULT_SD_CPP_DIR="$ROOT_DIR/third_party/stable_diffusion_cpp"
SIBLING_SD_CPP_DIR="$ROOT_DIR/../stable-diffusion.cpp"
SD_CPP_DIR="${SD_CPP_DIR:-$DEFAULT_SD_CPP_DIR}"
SD_BUILD_DIR="${SD_BUILD_DIR:-$ROOT_DIR/.build/sd_webgpu_core}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/dist}"
CMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"
SKIP_JS_CHECK="${WEBGPU_BRIDGE_SKIP_JS_CHECK:-0}"
VARIANT="${WEBGPU_BRIDGE_VARIANT:-}"
BUILD_MEM64="${WEBGPU_BRIDGE_BUILD_MEM64:-0}"
BUILD_SINGLE_THREAD="${WEBGPU_BRIDGE_BUILD_SINGLE_THREAD:-0}"
MEM64_MAX_MEMORY="${WEBGPU_BRIDGE_MEM64_MAX_MEMORY:-12884901888}"
STACK_SIZE="${WEBGPU_BRIDGE_STACK_SIZE:-1048576}"
ENABLE_PTHREADS="${WEBGPU_BRIDGE_PTHREADS:-1}"
PTHREAD_POOL_SIZE="${WEBGPU_BRIDGE_PTHREAD_POOL_SIZE:-4}"
PTHREAD_POOL_SIZE_STRICT="${WEBGPU_BRIDGE_PTHREAD_POOL_SIZE_STRICT:-0}"
ALLOW_MEMORY_GROWTH="${WEBGPU_BRIDGE_ALLOW_MEMORY_GROWTH:-1}"
INITIAL_MEMORY="${WEBGPU_BRIDGE_INITIAL_MEMORY:-0}"

if [[ "$ENABLE_PTHREADS" == "0" ]]; then
  CMAKE_PTHREADS="OFF"
else
  CMAKE_PTHREADS="ON"
fi

if [[ "$ALLOW_MEMORY_GROWTH" == "0" ]]; then
  CMAKE_ALLOW_MEMORY_GROWTH="OFF"
else
  CMAKE_ALLOW_MEMORY_GROWTH="ON"
fi

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'USAGE'
Build llama-web-bridge wasm/js artifacts.

Requirements:
  node, npm         JS bridge bundling/type-checking, the emsdk.version check and the wasm64 runtime patch
  c++, git          Host C++17 compiler and git for the npm run check:js contracts
  emcmake, emcc     Emscripten SDK matching emsdk.version in PATH
  cmake             CMake configure/build driver
  llama.cpp         Source checkout via LLAMA_CPP_DIR or ../llama.cpp
  stable-diffusion.cpp  For WEBGPU_BRIDGE_VARIANT=sd: checkout matching stable_diffusion_cpp.version,
                    with its ggml submodule, via SD_CPP_DIR or ../stable-diffusion.cpp

Environment variables:
  LLAMA_CPP_DIR      Path to llama.cpp source checkout (default: third_party/llama_cpp, then ../llama.cpp)
  BUILD_DIR          CMake build directory (default: .build/webgpu_bridge)
  MEM64_BUILD_DIR    CMake build directory for the optional wasm64 build (default: .build/webgpu_bridge_mem64)
  SINGLE_THREAD_BUILD_DIR  CMake build directory for the optional single-thread wasm32 build (default: .build/webgpu_bridge_st)
  SINGLE_THREAD_MEM64_BUILD_DIR  CMake build directory for the optional single-thread wasm64 build (default: .build/webgpu_bridge_mem64_st)
  SD_CPP_DIR         Path to stable-diffusion.cpp source checkout (default: third_party/stable_diffusion_cpp, then ../stable-diffusion.cpp)
  SD_BUILD_DIR       CMake build directory for the stable-diffusion.cpp core (default: .build/sd_webgpu_core)
  OUT_DIR            Output directory for built assets (default: dist)
  CMAKE_BUILD_TYPE   CMake build type (default: Release)
  WEBGPU_BRIDGE_SKIP_JS_CHECK  Skip JS checks and use the checked-in wrappers (default: 0)
  WEBGPU_BRIDGE_VARIANT  Build one core: wasm32, wasm64, wasm32_st, wasm64_st, or sd for the
                     stable-diffusion.cpp core (default: empty, the llama.cpp cores only)
  WEBGPU_BRIDGE_BUILD_MEM64  Build optional wasm64 artifacts (1/0)
  WEBGPU_BRIDGE_BUILD_SINGLE_THREAD  Build optional no-pthreads _st artifacts (1/0)
  WEBGPU_BRIDGE_MEM64_MAX_MEMORY  wasm64 max linear memory bytes (default: 12884901888)
  WEBGPU_BRIDGE_STACK_SIZE  Wasm stack size in bytes (default: 1048576)
  WEBGPU_BRIDGE_PTHREADS  Enable pthread runtime support (default: 1)
  WEBGPU_BRIDGE_PTHREAD_POOL_SIZE  PThread pool size when enabled (default: 4)
  WEBGPU_BRIDGE_PTHREAD_POOL_SIZE_STRICT  PThread strictness when enabled (default: 0)
  WEBGPU_BRIDGE_ALLOW_MEMORY_GROWTH  Allow wasm memory growth (default: 1)
  WEBGPU_BRIDGE_INITIAL_MEMORY  Fixed wasm memory bytes when growth disabled

Example:
  LLAMA_CPP_DIR="$PWD/../llama.cpp" ./scripts/build/build_bridge.sh
USAGE
  exit 0
fi

case "$VARIANT" in
  ""|wasm32|wasm64|wasm32_st|wasm64_st|sd) ;;
  *) echo "error: invalid WEBGPU_BRIDGE_VARIANT: $VARIANT" >&2; exit 1 ;;
esac

if ! command -v emcmake >/dev/null 2>&1; then
  echo "error: emcmake not found in PATH"
  exit 1
fi

if ! command -v emcc >/dev/null 2>&1; then
  echo "error: emcc not found in PATH"
  exit 1
fi

# The Node tools run their main only under import.meta.main (Node 22.18+ or
# 24.2+); on an older Node they would exit 0 without checking anything.
if ! node -e '
const [major, minor] = process.versions.node.split(".").map(Number);
if (!(major > 24 || (major === 24 && minor >= 2) || (major === 22 && minor >= 18))) {
  console.error(`error: Node.js ${process.versions.node} is too old; the build tools need Node.js 22.18+ or 24.2+`);
  process.exit(1);
}'; then
  exit 1
fi

echo "[bridge] verifying Emscripten SDK pin"
node "$BRIDGE_DIR/scripts/build/verify_emscripten_version.mjs"

if ! command -v cmake >/dev/null 2>&1; then
  echo "error: cmake not found in PATH"
  exit 1
fi

if [[ "$VARIANT" == "sd" ]]; then
  if [[ ! -f "$SD_CPP_DIR/CMakeLists.txt" && -f "$SIBLING_SD_CPP_DIR/CMakeLists.txt" ]]; then
    SD_CPP_DIR="$SIBLING_SD_CPP_DIR"
  fi
  if [[ ! -f "$SD_CPP_DIR/CMakeLists.txt" ]]; then
    echo "error: stable-diffusion.cpp source not found at: $SD_CPP_DIR"
    exit 1
  fi
  SD_CPP_DIR="$(cd "$SD_CPP_DIR" && pwd)"
  echo "[bridge] verifying the stable-diffusion.cpp checkout against stable_diffusion_cpp.version"
  node "$BRIDGE_DIR/scripts/build/stable_diffusion_cpp_pin.mjs" verify "$SD_CPP_DIR"

  mkdir -p "$SD_BUILD_DIR" "$OUT_DIR"
  echo "[bridge] configuring the stable-diffusion.cpp core with emcmake"
  emcmake cmake \
    -S "$BRIDGE_DIR/sd" \
    -B "$SD_BUILD_DIR" \
    -DSD_CPP_DIR="$SD_CPP_DIR" \
    -DCMAKE_BUILD_TYPE="$CMAKE_BUILD_TYPE" \
    -DLLAMADART_SD_WEBGPU_STACK_SIZE="$STACK_SIZE" \
    -DLLAMADART_SD_WEBGPU_PTHREAD_POOL_SIZE="$PTHREAD_POOL_SIZE"

  echo "[bridge] building the stable-diffusion.cpp core"
  cmake --build "$SD_BUILD_DIR" -j "$(nproc 2>/dev/null || sysctl -n hw.logicalcpu 2>/dev/null || echo 4)"

  for file in sd_webgpu_core.js sd_webgpu_core.wasm; do
    if [[ ! -f "$SD_BUILD_DIR/artifacts/$file" ]]; then
      echo "error: expected build output $file was not found"
      exit 1
    fi
    cp "$SD_BUILD_DIR/artifacts/$file" "$OUT_DIR/$file"
  done
  echo "[bridge] done"
  echo "  - $OUT_DIR/sd_webgpu_core.js"
  echo "  - $OUT_DIR/sd_webgpu_core.wasm"
  exit 0
fi

if [[ ! -f "$LLAMA_CPP_DIR/CMakeLists.txt" && -f "$SIBLING_LLAMA_CPP_DIR/CMakeLists.txt" ]]; then
  LLAMA_CPP_DIR="$SIBLING_LLAMA_CPP_DIR"
fi

if [[ ! -f "$LLAMA_CPP_DIR/CMakeLists.txt" ]]; then
  echo "error: llama.cpp source not found at: $LLAMA_CPP_DIR"
  exit 1
fi

if [[ "$SKIP_JS_CHECK" != "1" ]]; then
  if ! command -v npm >/dev/null 2>&1; then
    echo "error: npm not found in PATH"
    exit 1
  fi

  if [[ ! -d "$BRIDGE_DIR/node_modules" ]]; then
    echo "[bridge] installing JS build dependencies"
    (cd "$BRIDGE_DIR" && npm ci --include=dev --ignore-scripts)
  fi

  echo "[bridge] building JS bridge wrapper"
  (cd "$BRIDGE_DIR" && npm run check:js)
fi

if [[ -z "$VARIANT" || "$VARIANT" == "wasm32" ]]; then
  mkdir -p "$BUILD_DIR"
  mkdir -p "$OUT_DIR"

  echo "[bridge] configuring with emcmake"
  emcmake cmake \
    -S "$BRIDGE_DIR" \
    -B "$BUILD_DIR" \
    -DLLAMA_CPP_DIR="$LLAMA_CPP_DIR" \
    -DCMAKE_BUILD_TYPE="$CMAKE_BUILD_TYPE" \
    -DLLAMADART_WEBGPU_STACK_SIZE="$STACK_SIZE" \
    -DLLAMADART_WEBGPU_PTHREADS="$CMAKE_PTHREADS" \
    -DLLAMADART_WEBGPU_PTHREAD_POOL_SIZE="$PTHREAD_POOL_SIZE" \
    -DLLAMADART_WEBGPU_PTHREAD_POOL_SIZE_STRICT="$PTHREAD_POOL_SIZE_STRICT" \
    -DLLAMADART_WEBGPU_ALLOW_MEMORY_GROWTH="$CMAKE_ALLOW_MEMORY_GROWTH" \
    -DLLAMADART_WEBGPU_INITIAL_MEMORY="$INITIAL_MEMORY"

  echo "[bridge] building"
  cmake --build "$BUILD_DIR" -j "$(nproc 2>/dev/null || sysctl -n hw.logicalcpu 2>/dev/null || echo 4)"

  CORE_JS="$BUILD_DIR/artifacts/llama_webgpu_core.js"
  CORE_WASM="$BUILD_DIR/artifacts/llama_webgpu_core.wasm"
  BRIDGE_JS="$BRIDGE_DIR/js/llama_webgpu_bridge.js"
  BRIDGE_WORKER_JS="$BRIDGE_DIR/js/llama_webgpu_bridge_worker.js"
  BRIDGE_DTS="$BRIDGE_DIR/js/llama_webgpu_bridge.d.ts"

  if [[ ! -f "$CORE_JS" || ! -f "$CORE_WASM" || ! -f "$BRIDGE_JS" || ! -f "$BRIDGE_WORKER_JS" || ! -f "$BRIDGE_DTS" ]]; then
    echo "error: expected build outputs were not found"
    exit 1
  fi

  cp "$CORE_JS" "$OUT_DIR/llama_webgpu_core.js"
  cp "$CORE_WASM" "$OUT_DIR/llama_webgpu_core.wasm"
  cp "$BRIDGE_JS" "$OUT_DIR/llama_webgpu_bridge.js"
  cp "$BRIDGE_WORKER_JS" "$OUT_DIR/llama_webgpu_bridge_worker.js"
  cp "$BRIDGE_DTS" "$OUT_DIR/llama_webgpu_bridge.d.ts"
else
  mkdir -p "$OUT_DIR"
fi

if [[ ( -z "$VARIANT" && "$BUILD_MEM64" == "1" ) || "$VARIANT" == "wasm64" ]]; then
  mkdir -p "$MEM64_BUILD_DIR"

  echo "[bridge] configuring optional wasm64 build"
  emcmake cmake \
    -S "$BRIDGE_DIR" \
    -B "$MEM64_BUILD_DIR" \
    -DLLAMA_CPP_DIR="$LLAMA_CPP_DIR" \
    -DCMAKE_BUILD_TYPE="$CMAKE_BUILD_TYPE" \
    -DLLAMADART_WEBGPU_MEM64=ON \
    -DLLAMADART_WEBGPU_MEM64_MAX_MEMORY="$MEM64_MAX_MEMORY" \
    -DLLAMADART_WEBGPU_STACK_SIZE="$STACK_SIZE" \
    -DLLAMADART_WEBGPU_PTHREADS="$CMAKE_PTHREADS" \
    -DLLAMADART_WEBGPU_PTHREAD_POOL_SIZE="$PTHREAD_POOL_SIZE" \
    -DLLAMADART_WEBGPU_PTHREAD_POOL_SIZE_STRICT="$PTHREAD_POOL_SIZE_STRICT" \
    -DLLAMADART_WEBGPU_ALLOW_MEMORY_GROWTH="$CMAKE_ALLOW_MEMORY_GROWTH" \
    -DLLAMADART_WEBGPU_INITIAL_MEMORY="$INITIAL_MEMORY"

  echo "[bridge] building optional wasm64 artifacts"
  cmake --build "$MEM64_BUILD_DIR" -j "$(nproc 2>/dev/null || sysctl -n hw.logicalcpu 2>/dev/null || echo 4)"

  CORE_MEM64_JS="$MEM64_BUILD_DIR/artifacts/llama_webgpu_core_mem64.js"
  CORE_MEM64_WASM="$MEM64_BUILD_DIR/artifacts/llama_webgpu_core_mem64.wasm"

  if [[ ! -f "$CORE_MEM64_JS" || ! -f "$CORE_MEM64_WASM" ]]; then
    echo "error: expected wasm64 build outputs were not found"
    exit 1
  fi

  cp "$CORE_MEM64_JS" "$OUT_DIR/llama_webgpu_core_mem64.js"
  cp "$CORE_MEM64_WASM" "$OUT_DIR/llama_webgpu_core_mem64.wasm"

  echo "[bridge] verifying memory64 and applying wasm64 runtime bigint interop patch"
  patch_summary="$(node "$BRIDGE_DIR/scripts/build/patch_wasm64_runtime.mjs" \
    "$OUT_DIR/llama_webgpu_core_mem64.js")"
  echo "$patch_summary"
  # Fail closed if the patcher returned without patching.
  if [[ "$patch_summary" != "Patched wasm64 generated JavaScript: "* ]]; then
    echo "[bridge] error: wasm64 runtime patch did not report a patched file" >&2
    exit 1
  fi
fi

if [[ ( -z "$VARIANT" && "$BUILD_SINGLE_THREAD" == "1" ) || "$VARIANT" == "wasm32_st" ]]; then
  mkdir -p "$SINGLE_THREAD_BUILD_DIR"

  echo "[bridge] configuring optional single-thread wasm32 build"
  emcmake cmake \
    -S "$BRIDGE_DIR" \
    -B "$SINGLE_THREAD_BUILD_DIR" \
    -DLLAMA_CPP_DIR="$LLAMA_CPP_DIR" \
    -DCMAKE_BUILD_TYPE="$CMAKE_BUILD_TYPE" \
    -DLLAMADART_WEBGPU_CORE_OUTPUT_SUFFIX="_st" \
    -DLLAMADART_WEBGPU_STACK_SIZE="$STACK_SIZE" \
    -DLLAMADART_WEBGPU_PTHREADS=OFF \
    -DLLAMADART_WEBGPU_PTHREAD_POOL_SIZE="$PTHREAD_POOL_SIZE" \
    -DLLAMADART_WEBGPU_PTHREAD_POOL_SIZE_STRICT="$PTHREAD_POOL_SIZE_STRICT" \
    -DLLAMADART_WEBGPU_ALLOW_MEMORY_GROWTH="$CMAKE_ALLOW_MEMORY_GROWTH" \
    -DLLAMADART_WEBGPU_INITIAL_MEMORY="$INITIAL_MEMORY"

  echo "[bridge] building optional single-thread wasm32 artifacts"
  cmake --build "$SINGLE_THREAD_BUILD_DIR" -j "$(nproc 2>/dev/null || sysctl -n hw.logicalcpu 2>/dev/null || echo 4)"

  CORE_ST_JS="$SINGLE_THREAD_BUILD_DIR/artifacts/llama_webgpu_core_st.js"
  CORE_ST_WASM="$SINGLE_THREAD_BUILD_DIR/artifacts/llama_webgpu_core_st.wasm"

  if [[ ! -f "$CORE_ST_JS" || ! -f "$CORE_ST_WASM" ]]; then
    echo "error: expected single-thread wasm32 build outputs were not found"
    exit 1
  fi

  cp "$CORE_ST_JS" "$OUT_DIR/llama_webgpu_core_st.js"
  cp "$CORE_ST_WASM" "$OUT_DIR/llama_webgpu_core_st.wasm"
fi

if [[ ( -z "$VARIANT" && "$BUILD_SINGLE_THREAD" == "1" && "$BUILD_MEM64" == "1" ) || "$VARIANT" == "wasm64_st" ]]; then
  mkdir -p "$SINGLE_THREAD_MEM64_BUILD_DIR"

  echo "[bridge] configuring optional single-thread wasm64 build"
  emcmake cmake \
    -S "$BRIDGE_DIR" \
    -B "$SINGLE_THREAD_MEM64_BUILD_DIR" \
    -DLLAMA_CPP_DIR="$LLAMA_CPP_DIR" \
    -DCMAKE_BUILD_TYPE="$CMAKE_BUILD_TYPE" \
    -DLLAMADART_WEBGPU_MEM64=ON \
    -DLLAMADART_WEBGPU_MEM64_MAX_MEMORY="$MEM64_MAX_MEMORY" \
    -DLLAMADART_WEBGPU_CORE_OUTPUT_SUFFIX="_st" \
    -DLLAMADART_WEBGPU_STACK_SIZE="$STACK_SIZE" \
    -DLLAMADART_WEBGPU_PTHREADS=OFF \
    -DLLAMADART_WEBGPU_PTHREAD_POOL_SIZE="$PTHREAD_POOL_SIZE" \
    -DLLAMADART_WEBGPU_PTHREAD_POOL_SIZE_STRICT="$PTHREAD_POOL_SIZE_STRICT" \
    -DLLAMADART_WEBGPU_ALLOW_MEMORY_GROWTH="$CMAKE_ALLOW_MEMORY_GROWTH" \
    -DLLAMADART_WEBGPU_INITIAL_MEMORY="$INITIAL_MEMORY"

  echo "[bridge] building optional single-thread wasm64 artifacts"
  cmake --build "$SINGLE_THREAD_MEM64_BUILD_DIR" -j "$(nproc 2>/dev/null || sysctl -n hw.logicalcpu 2>/dev/null || echo 4)"

  CORE_MEM64_ST_JS="$SINGLE_THREAD_MEM64_BUILD_DIR/artifacts/llama_webgpu_core_mem64_st.js"
  CORE_MEM64_ST_WASM="$SINGLE_THREAD_MEM64_BUILD_DIR/artifacts/llama_webgpu_core_mem64_st.wasm"

  if [[ ! -f "$CORE_MEM64_ST_JS" || ! -f "$CORE_MEM64_ST_WASM" ]]; then
    echo "error: expected single-thread wasm64 build outputs were not found"
    exit 1
  fi

  cp "$CORE_MEM64_ST_JS" "$OUT_DIR/llama_webgpu_core_mem64_st.js"
  cp "$CORE_MEM64_ST_WASM" "$OUT_DIR/llama_webgpu_core_mem64_st.wasm"

  echo "[bridge] verifying single-thread memory64 and applying wasm64 runtime bigint interop patch"
  patch_summary_st="$(node "$BRIDGE_DIR/scripts/build/patch_wasm64_runtime.mjs" \
    "$OUT_DIR/llama_webgpu_core_mem64_st.js")"
  echo "$patch_summary_st"
  # Fail closed if the patcher returned without patching.
  if [[ "$patch_summary_st" != "Patched wasm64 generated JavaScript: "* ]]; then
    echo "[bridge] error: single-thread wasm64 runtime patch did not report a patched file" >&2
    exit 1
  fi
fi

echo "[bridge] done"
if [[ -z "$VARIANT" || "$VARIANT" == "wasm32" ]]; then
  echo "  - $OUT_DIR/llama_webgpu_bridge.js"
  echo "  - $OUT_DIR/llama_webgpu_bridge_worker.js"
  echo "  - $OUT_DIR/llama_webgpu_bridge.d.ts"
  echo "  - $OUT_DIR/llama_webgpu_core.js"
  echo "  - $OUT_DIR/llama_webgpu_core.wasm"
fi
if [[ ( -z "$VARIANT" && "$BUILD_MEM64" == "1" ) || "$VARIANT" == "wasm64" ]]; then
  echo "  - $OUT_DIR/llama_webgpu_core_mem64.js"
  echo "  - $OUT_DIR/llama_webgpu_core_mem64.wasm"
fi
if [[ ( -z "$VARIANT" && "$BUILD_SINGLE_THREAD" == "1" ) || "$VARIANT" == "wasm32_st" ]]; then
  echo "  - $OUT_DIR/llama_webgpu_core_st.js"
  echo "  - $OUT_DIR/llama_webgpu_core_st.wasm"
fi
if [[ ( -z "$VARIANT" && "$BUILD_SINGLE_THREAD" == "1" && "$BUILD_MEM64" == "1" ) || "$VARIANT" == "wasm64_st" ]]; then
  echo "  - $OUT_DIR/llama_webgpu_core_mem64_st.js"
  echo "  - $OUT_DIR/llama_webgpu_core_mem64_st.wasm"
fi
