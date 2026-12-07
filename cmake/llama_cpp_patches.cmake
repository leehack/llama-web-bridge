option(LLAMADART_LLAMA_CPP_PATCH_QUALIFICATION
    "Warn and skip non-applicable llama.cpp patches when qualifying another upstream" OFF)

set(LLAMADART_PATCH_MODE "")
if (LLAMADART_LLAMA_CPP_PATCH_QUALIFICATION)
    set(LLAMADART_PATCH_MODE --qualification)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/source_patches.cmake")

function(llamadart_apply_llama_cpp_patches bridge_dir patches_dir)
    llamadart_apply_source_patches("llama.cpp" "${bridge_dir}/scripts/build/llama_cpp_patches.mjs"
        "${LLAMA_CPP_DIR}" "${patches_dir}" "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp-patched" "${LLAMADART_PATCH_MODE}")
endfunction()

function(llamadart_verify_llama_cpp_patches target)
    llamadart_verify_source_patches(llama_cpp_patch_markers
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build/llama_cpp_patches.mjs"
        "${LLAMA_CPP_DIR}" "${LLAMADART_PATCH_MODE}" "${target}")
endfunction()
