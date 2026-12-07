cmake_minimum_required(VERSION 3.20)
project(sd_phase0 C CXX)

# llamadart#969 Phase 0 harness: stable-diffusion.cpp on ggml-webgpu with the
# bridge's Emscripten settings. Not shippable; see README.md.
set(W969_SDCPP_DIR "" CACHE PATH "stable-diffusion.cpp checkout (patched copy)")
set(W969_BRIDGE_SRC "" CACHE PATH "llama-web-bridge src/ (JS model FS sources)")
set(W969_GGML_DIR "" CACHE PATH "ggml overriding the bundled one (implies SD_USE_UPSTREAM_GGML)")
set(W969_SDN_RUNTIME "" CACHE PATH "Native only: link the stable-diffusion-native runtime in this directory instead of building")
set(W969_PTHREAD_POOL_SIZE "4" CACHE STRING "PThread pool size")
set(W969_EXCEPTIONS "all" CACHE STRING "all | allowlist | none")
set(W969_EXCEPTION_ALLOWLIST "" CACHE STRING "Comma-separated mangled names for W969_EXCEPTIONS=allowlist")
option(W969_OS "Compile stable-diffusion and ggml-webgpu with -Os and link with -Os" OFF)
option(W969_PROFILING_FUNCS "Keep wasm function names" OFF)

if (EMSCRIPTEN)
    add_compile_options("-pthread")
    add_link_options("-pthread")
    set(CMAKE_HAVE_LIBC_PTHREAD ON CACHE BOOL "" FORCE)
    if (W969_EXCEPTIONS STREQUAL "all")
        add_compile_options("-fexceptions")
        add_link_options("-fexceptions")
    elseif (W969_EXCEPTIONS STREQUAL "allowlist")
        add_compile_options("-sDISABLE_EXCEPTION_CATCHING=0")
        add_link_options("-sEXCEPTION_CATCHING_ALLOWED=[${W969_EXCEPTION_ALLOWLIST}]")
        add_compile_options("-sEXCEPTION_CATCHING_ALLOWED=[${W969_EXCEPTION_ALLOWLIST}]")
    endif()
endif()

if (NOT W969_SDN_RUNTIME)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(SD_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(SD_WEBP OFF CACHE BOOL "" FORCE)
    set(SD_WEBM OFF CACHE BOOL "" FORCE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
    if (W969_GGML_DIR)
        set(SD_GGML_SOURCE_DIR "${W969_GGML_DIR}" CACHE PATH "" FORCE)
        set(SD_USE_UPSTREAM_GGML ON CACHE BOOL "" FORCE)
    endif()
    if (EMSCRIPTEN)
        set(GGML_WEBGPU ON CACHE BOOL "" FORCE)
        set(GGML_WEBGPU_JSPI OFF CACHE BOOL "" FORCE)
        set(GGML_METAL OFF CACHE BOOL "" FORCE)
        set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
        set(GGML_BLAS OFF CACHE BOOL "" FORCE)
    else()
        set(SD_METAL ON CACHE BOOL "" FORCE)
        set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)
    endif()
    add_subdirectory("${W969_SDCPP_DIR}" sd)
endif()

if (EMSCRIPTEN)
    add_executable(sd_phase0 sd_phase0.cpp gguf_probe.cpp "${W969_BRIDGE_SRC}/llama_webgpu_js_model_fs.cpp")
    target_compile_definitions(sd_phase0 PRIVATE LLAMADART_WEBGPU_ALLOW_MEMORY_GROWTH=1)
    target_include_directories(sd_phase0 PRIVATE
        "${W969_SDCPP_DIR}/src"
        "${EMSCRIPTEN_ROOT_PATH}/system/lib/wasmfs"
        "${W969_BRIDGE_SRC}")
else()
    add_executable(sd_phase0 sd_phase0.cpp)
endif()
target_compile_features(sd_phase0 PRIVATE cxx_std_17)
if (W969_SDN_RUNTIME)
    target_include_directories(sd_phase0 PRIVATE "${W969_SDN_RUNTIME}/include")
    target_link_libraries(sd_phase0 PRIVATE "${W969_SDN_RUNTIME}/lib/libstable-diffusion.dylib")
    set_target_properties(sd_phase0 PROPERTIES BUILD_RPATH "${W969_SDN_RUNTIME}/lib")
else()
    target_link_libraries(sd_phase0 PRIVATE stable-diffusion)
endif()

if (EMSCRIPTEN)
    if (W969_OS)
        foreach(target IN ITEMS stable-diffusion ggml-webgpu sd_phase0)
            if (TARGET ${target})
                target_compile_options(${target} PRIVATE "$<$<CONFIG:Release>:-Os>")
            endif()
        endforeach()
        target_link_options(sd_phase0 PRIVATE "-Os")
    endif()
    set(W969_LINK_OPTIONS
        "-sWASMFS=1"
        "-sFORCE_FILESYSTEM=1"
        "-sASSERTIONS=0"
        "-sSTACK_SIZE=1048576"
        "-sMODULARIZE=1"
        "-sEXPORT_ES6=1"
        "-sEXPORT_NAME=createSdPhase0Module"
        "-sENVIRONMENT=web,worker"
        "-sEXPORTED_RUNTIME_METHODS=['FS','ccall','UTF8ToString','HEAPU8','llamadartJsModelFsBindExternal']"
        "-sEXPORTED_FUNCTIONS=['_malloc','_free','_llamadart_webgpu_mount_js_model_fs','_llamadart_webgpu_js_model_fs_mount_id','_llamadart_webgpu_js_model_fs_open_external','_llamadart_webgpu_js_model_fs_close_direct']"
        "-sALLOW_MEMORY_GROWTH=1"
        "-Wl,--wrap=mmap"
        "-Wl,--wrap=munmap"
        # stable-diffusion.cpp embeds its tokenizer vocabularies as static data.
        "-sINITIAL_MEMORY=134217728"
        "-sMAXIMUM_MEMORY=4294967296"
        "-sPTHREAD_POOL_SIZE_STRICT=0"
        "-sPTHREAD_POOL_SIZE=${W969_PTHREAD_POOL_SIZE}"
        "-sASYNCIFY=1"
        "-sASYNCIFY_STACK_SIZE=65536"
        "--js-library=${W969_BRIDGE_SRC}/llama_webgpu_js_model_fs.js"
        "--no-entry"
    )
    if (W969_PROFILING_FUNCS)
        list(APPEND W969_LINK_OPTIONS "--profiling-funcs")
    endif()
    target_link_options(sd_phase0 PRIVATE ${W969_LINK_OPTIONS})
    set_target_properties(sd_phase0 PROPERTIES SUFFIX ".js")
endif()
