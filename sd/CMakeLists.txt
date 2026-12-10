cmake_minimum_required(VERSION 3.20)
project(llamadart_sd_webgpu_core C CXX)

# The stable-diffusion.cpp WebGPU core. A separate project and Wasm module:
# it brings its own ggml and is never linked into llama_webgpu_core.

if (NOT EMSCRIPTEN)
    message(FATAL_ERROR "This project must be configured with emcmake/emcc")
endif()

get_filename_component(LLAMADART_BRIDGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." REALPATH)

if (NOT DEFINED SD_CPP_DIR)
    set(SD_CPP_DIR "${LLAMADART_BRIDGE_DIR}/third_party/stable_diffusion_cpp")
endif()
get_filename_component(SD_CPP_DIR "${SD_CPP_DIR}" REALPATH BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
if (NOT EXISTS "${SD_CPP_DIR}/CMakeLists.txt" OR NOT EXISTS "${SD_CPP_DIR}/ggml/CMakeLists.txt")
    message(FATAL_ERROR "SD_CPP_DIR is not a stable-diffusion.cpp checkout with its ggml submodule: ${SD_CPP_DIR}")
endif()

option(LLAMADART_SD_CPP_PATCH_QUALIFICATION
    "Warn and skip non-applicable stable-diffusion.cpp patches when qualifying another upstream" OFF)
# A thread count equal to the pool hangs (n - 1 executor workers plus n - 1
# ggml-cpu workers outnumber the pool); the core runs one thread.
set(LLAMADART_SD_WEBGPU_PTHREAD_POOL_SIZE "4" CACHE STRING "PThread pool size for the SD core")
set(LLAMADART_SD_WEBGPU_STACK_SIZE "1048576" CACHE STRING "Wasm stack size in bytes")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/artifacts")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

add_compile_options("-pthread")
add_link_options("-pthread")
set(CMAKE_HAVE_LIBC_PTHREAD ON CACHE BOOL "Emscripten pthread availability" FORCE)

# stable-diffusion.cpp catches throws in generation, graph execution, model
# parsing and its tokenizers (54 catch sites at the pin); an allowlist would
# skip RAII cleanup in every unlisted frame. Whole-core catching costs about
# 1.5% warm generation time and 4 MB of Wasm (llamadart#969 Phase 0, E5).
add_compile_options("-fexceptions")
add_link_options("-fexceptions")

set(SD_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SD_WEBP OFF CACHE BOOL "" FORCE)
set(SD_WEBM OFF CACHE BOOL "" FORCE)
set(SD_USE_UPSTREAM_GGML OFF CACHE BOOL "" FORCE)
set(SD_USE_SYSTEM_GGML OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_WEBGPU ON CACHE BOOL "" FORCE)
set(GGML_WEBGPU_JSPI OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)

add_subdirectory("${SD_CPP_DIR}" "${CMAKE_BINARY_DIR}/stable_diffusion_cpp")

set(LLAMADART_SD_PATCH_MODE "")
if (LLAMADART_SD_CPP_PATCH_QUALIFICATION)
    set(LLAMADART_SD_PATCH_MODE --qualification)
endif()
set(LLAMADART_SD_PATCH_TOOL "${LLAMADART_BRIDGE_DIR}/scripts/build/stable_diffusion_cpp_patches.mjs")
include("${LLAMADART_BRIDGE_DIR}/cmake/source_patches.cmake")
llamadart_apply_source_patches("stable-diffusion.cpp" "${LLAMADART_SD_PATCH_TOOL}" "${SD_CPP_DIR}"
    "${LLAMADART_BRIDGE_DIR}/patches/stable-diffusion.cpp" "${CMAKE_BINARY_DIR}/stable-diffusion.cpp-patched"
    "${LLAMADART_SD_PATCH_MODE}")

if ("0003-webgpu-copy-2d-dispatch.patch" IN_LIST LLAMADART_SATISFIED_PATCHES)
    set(LLAMADART_SD_WEBGPU_FULL_VAE_DECODE 1)
else()
    set(LLAMADART_SD_WEBGPU_FULL_VAE_DECODE 0)
endif()

add_executable(sd_webgpu_core
    "${LLAMADART_BRIDGE_DIR}/src/sd/sd_webgpu_core.cpp"
    "${LLAMADART_BRIDGE_DIR}/src/llama_webgpu_js_model_fs.cpp"
)
target_compile_features(sd_webgpu_core PRIVATE cxx_std_17)
target_compile_definitions(sd_webgpu_core PRIVATE
    LLAMADART_SD_WEBGPU_PTHREAD_POOL_SIZE=${LLAMADART_SD_WEBGPU_PTHREAD_POOL_SIZE}
    LLAMADART_SD_WEBGPU_FULL_VAE_DECODE=${LLAMADART_SD_WEBGPU_FULL_VAE_DECODE}
    LLAMADART_WEBGPU_ALLOW_MEMORY_GROWTH=1
)
target_include_directories(sd_webgpu_core PRIVATE
    "${SD_CPP_DIR}/include"
    "${SD_CPP_DIR}/src"
    "${SD_CPP_DIR}/thirdparty"
    "${LLAMADART_BRIDGE_DIR}/src"
    "${EMSCRIPTEN_ROOT_PATH}/system/lib/wasmfs"
)
target_link_libraries(sd_webgpu_core PRIVATE stable-diffusion)

set(LLAMADART_SD_WEBGPU_JS_MODEL_FS "${LLAMADART_BRIDGE_DIR}/src/llama_webgpu_js_model_fs.js")
set(LLAMADART_SD_WEBGPU_PTHREAD_PRE_JS "${LLAMADART_BRIDGE_DIR}/src/llama_webgpu_core_pthread_pre.js")
set_target_properties(sd_webgpu_core PROPERTIES
    OUTPUT_NAME "sd_webgpu_core"
    SUFFIX ".js"
    LINK_DEPENDS "${LLAMADART_SD_WEBGPU_JS_MODEL_FS};${LLAMADART_SD_WEBGPU_PTHREAD_PRE_JS}")

# -O3, not -Os: -Os saves 4% of the Wasm and costs about 3% of warm
# generation time (llamadart#969 Phase 0, E9).
target_link_options(sd_webgpu_core PRIVATE
    "$<$<CONFIG:Release>:-O3>"
    "-sWASMFS=1"
    "-sASYNCIFY=1"
    "-sASYNCIFY_STACK_SIZE=65536"
    "-sFORCE_FILESYSTEM=1"
    "-sASSERTIONS=0"
    "-sSTACK_SIZE=${LLAMADART_SD_WEBGPU_STACK_SIZE}"
    "-sMODULARIZE=1"
    "-sEXPORT_ES6=1"
    "-sEXPORT_NAME=createSdWebGpuCoreModule"
    "-sENVIRONMENT=web,worker"
    "-sEXPORTED_RUNTIME_METHODS=['FS','ccall','UTF8ToString','HEAPU8','llamadartJsModelFsWriteDirect','llamadartJsModelFsBindExternal']"
    "-sEXPORTED_FUNCTIONS=['_malloc','_free','_llamadart_sd_webgpu_api_version','_llamadart_sd_webgpu_capabilities_json','_llamadart_sd_webgpu_load','_llamadart_sd_webgpu_generate','_llamadart_sd_webgpu_progress_json','_llamadart_sd_webgpu_request_cancel','_llamadart_sd_webgpu_free','_llamadart_sd_webgpu_last_error','_llamadart_sd_webgpu_shutdown','_llamadart_sd_webgpu_test_gguf_tensors_json','_llamadart_webgpu_js_model_fs_api_version','_llamadart_webgpu_js_model_fs_mount_id','_llamadart_webgpu_mount_js_model_fs','_llamadart_webgpu_unmount_js_model_fs','_llamadart_webgpu_js_model_fs_prealloc_next','_llamadart_webgpu_js_model_fs_open_direct','_llamadart_webgpu_js_model_fs_open_external','_llamadart_webgpu_js_model_fs_close_direct','_llamadart_webgpu_js_model_fs_consume_oom_bytes','_llamadart_webgpu_js_model_fs_allocated_bytes','_llamadart_webgpu_js_model_fs_release_mount_chunks']"
    "--js-library=${LLAMADART_SD_WEBGPU_JS_MODEL_FS}"
    "--pre-js=${LLAMADART_SD_WEBGPU_PTHREAD_PRE_JS}"
    "--no-entry"
    "-sALLOW_MEMORY_GROWTH=1"
    "-Wl,--wrap=mmap"
    "-Wl,--wrap=munmap"
    # stable-diffusion.cpp embeds its tokenizer vocabularies as static data.
    "-sINITIAL_MEMORY=134217728"
    "-sMAXIMUM_MEMORY=4294967296"
    "-sMIN_SAFARI_VERSION=170400"
    "-sPTHREAD_POOL_SIZE_STRICT=0"
    "-sPTHREAD_POOL_SIZE=${LLAMADART_SD_WEBGPU_PTHREAD_POOL_SIZE}"
)

llamadart_verify_source_patches(sd_cpp_patch_markers "${LLAMADART_SD_PATCH_TOOL}" "${SD_CPP_DIR}"
    "${LLAMADART_SD_PATCH_MODE}" sd_webgpu_core)
