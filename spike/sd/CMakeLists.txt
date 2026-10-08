cmake_minimum_required(VERSION 3.20)
project(sd_webgpu_spike C CXX)

# llamadart#780 feasibility spike. Not a shippable target: it reuses the
# bridge's Emscripten settings on stable-diffusion.cpp to measure them.
set(SD_SPIKE_SDCPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/sdcpp" CACHE PATH "stable-diffusion.cpp checkout")
set(SD_SPIKE_GGML_DIR "" CACHE PATH "ggml source overriding the bundled one (implies SD_USE_UPSTREAM_GGML)")
option(SD_SPIKE_WEBGPU "Enable ggml-webgpu" ON)
option(SD_SPIKE_MEM64 "wasm64/memory64" OFF)
option(SD_SPIKE_JSPI "Use JSPI instead of ASYNCIFY" OFF)
set(SD_SPIKE_PTHREAD_POOL_SIZE "4" CACHE STRING "PThread pool size")
set(SD_SPIKE_EXCEPTIONS "js" CACHE STRING "js | wasm | none")
option(SD_SPIKE_PROFILING_FUNCS "Keep wasm function names for stack traces" OFF)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(SD_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SD_WEBP OFF CACHE BOOL "" FORCE)
set(SD_WEBM OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)

if (SD_SPIKE_GGML_DIR)
    set(SD_GGML_SOURCE_DIR "${SD_SPIKE_GGML_DIR}" CACHE PATH "" FORCE)
    set(SD_USE_UPSTREAM_GGML ON CACHE BOOL "" FORCE)
endif()

if (EMSCRIPTEN)
    # Same toolchain shape as the bridge's CMakeLists.txt.
    add_compile_options("-pthread")
    add_link_options("-pthread")
    set(CMAKE_HAVE_LIBC_PTHREAD ON CACHE BOOL "" FORCE)
    if (SD_SPIKE_MEM64)
        add_compile_options("-m64")
        add_link_options("-m64")
    endif()
    if (SD_SPIKE_EXCEPTIONS STREQUAL "js")
        add_compile_options("-fexceptions")
        add_link_options("-fexceptions")
    elseif (SD_SPIKE_EXCEPTIONS STREQUAL "wasm")
        add_compile_options("-fwasm-exceptions")
        add_link_options("-fwasm-exceptions")
    endif()
    set(GGML_WEBGPU ${SD_SPIKE_WEBGPU} CACHE BOOL "" FORCE)
    set(GGML_WEBGPU_JSPI ${SD_SPIKE_JSPI} CACHE BOOL "" FORCE)
    set(GGML_METAL OFF CACHE BOOL "" FORCE)
    set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
    set(GGML_BLAS OFF CACHE BOOL "" FORCE)
else()
    set(SD_METAL ON CACHE BOOL "" FORCE)
    set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)
endif()

add_subdirectory("${SD_SPIKE_SDCPP_DIR}" sd)

add_executable(sd_spike sd_spike.cpp)
target_compile_features(sd_spike PRIVATE cxx_std_17)
target_link_libraries(sd_spike PRIVATE stable-diffusion)

if (EMSCRIPTEN)
    set(SD_SPIKE_LINK_OPTIONS
        "-sWASMFS=1"
        "-sFORCE_FILESYSTEM=1"
        "-sASSERTIONS=0"
        "-sSTACK_SIZE=1048576"
        "-sMODULARIZE=1"
        "-sEXPORT_ES6=1"
        "-sEXPORT_NAME=createSdSpikeModule"
        "-sENVIRONMENT=web,worker"
        "-sEXPORTED_RUNTIME_METHODS=['FS','ccall','UTF8ToString','HEAPU8','ENV']"
        "-sEXPORTED_FUNCTIONS=['_malloc','_free']"
        "-sALLOW_MEMORY_GROWTH=1"
        # stable-diffusion.cpp embeds its tokenizer vocabularies: 33 MB of static data.
        "-sINITIAL_MEMORY=134217728"
        "-sPTHREAD_POOL_SIZE_STRICT=0"
        "-sPTHREAD_POOL_SIZE=${SD_SPIKE_PTHREAD_POOL_SIZE}"
        "--no-entry"
    )
    if (SD_SPIKE_JSPI)
        list(APPEND SD_SPIKE_LINK_OPTIONS "-sJSPI=1"
            "-sJSPI_EXPORTS=['sdspike_load','sdspike_generate','sdspike_free','sdspike_system_info','sdspike_mount_opfs']")
    else()
        list(APPEND SD_SPIKE_LINK_OPTIONS "-sASYNCIFY=1" "-sASYNCIFY_STACK_SIZE=65536")
    endif()
    if (SD_SPIKE_MEM64)
        list(APPEND SD_SPIKE_LINK_OPTIONS "-sMAXIMUM_MEMORY=12884901888")
    else()
        list(APPEND SD_SPIKE_LINK_OPTIONS "-sMAXIMUM_MEMORY=4294967296")
    endif()
    if (SD_SPIKE_PROFILING_FUNCS)
        list(APPEND SD_SPIKE_LINK_OPTIONS "--profiling-funcs")
    endif()
    target_link_options(sd_spike PRIVATE ${SD_SPIKE_LINK_OPTIONS})
    set_target_properties(sd_spike PROPERTIES SUFFIX ".js")
endif()
