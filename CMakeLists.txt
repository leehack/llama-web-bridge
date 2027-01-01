cmake_minimum_required(VERSION 3.20)
project(llamadart_webgpu_bridge C CXX)

if (NOT EMSCRIPTEN)
    message(FATAL_ERROR "This project must be configured with emcmake/emcc")
endif()

if (NOT DEFINED LLAMA_CPP_DIR)
    set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama_cpp")
endif()

get_filename_component(LLAMA_CPP_DIR "${LLAMA_CPP_DIR}" REALPATH BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
if (NOT EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "LLAMA_CPP_DIR is invalid: ${LLAMA_CPP_DIR}")
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/artifacts")

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
set(LLAMA_HTTPLIB OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_HTML OFF CACHE BOOL "" FORCE)
set(LLAMA_WASM_SINGLE_FILE OFF CACHE BOOL "" FORCE)
set(LLAMA_WASM_MEM64 OFF CACHE BOOL "" FORCE)

option(LLAMADART_WEBGPU_MEM64 "Build WebGPU bridge core with wasm64/memory64" OFF)
set(LLAMADART_WEBGPU_MEM64_MAX_MEMORY "12884901888" CACHE STRING "Max wasm64 linear memory in bytes")
set(LLAMADART_WEBGPU_STACK_SIZE "1048576" CACHE STRING "Wasm stack size in bytes")
option(LLAMADART_WEBGPU_PTHREADS "Enable pthread support for bridge runtime" ON)
set(LLAMADART_WEBGPU_PTHREAD_POOL_SIZE "4" CACHE STRING "PThread pool size for bridge runtime")
set(LLAMADART_WEBGPU_PTHREAD_POOL_SIZE_STRICT "0" CACHE STRING "PThread pool strictness for bridge runtime")
option(LLAMADART_WEBGPU_ALLOW_MEMORY_GROWTH "Allow wasm linear memory growth" ON)
set(LLAMADART_WEBGPU_INITIAL_MEMORY "0" CACHE STRING "Initial wasm linear memory in bytes when growth is disabled")

if (LLAMADART_WEBGPU_PTHREADS)
    add_compile_options("-pthread")
    add_link_options("-pthread")
endif()

# Emscripten controls pthread support through compile/link flags. Newer local
# toolchains can fail CMake's libc pthread probe before llama.cpp configures.
set(CMAKE_HAVE_LIBC_PTHREAD ON CACHE BOOL "Emscripten pthread availability" FORCE)

if (LLAMADART_WEBGPU_MEM64)
    add_compile_options("-m64")
    add_link_options("-m64")
endif()

set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_WEBGPU ON CACHE BOOL "" FORCE)
set(GGML_WEBGPU_JSPI OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)

add_subdirectory("${LLAMA_CPP_DIR}" "${CMAKE_BINARY_DIR}/llama_cpp")

include(cmake/embedding_mode_reserve.cmake)
include(cmake/llama_cpp_patches.cmake)
include(cmake/asyncify_remove.cmake)
include(cmake/verify_internal_custom_ops.cmake)
llamadart_apply_llama_cpp_patches("${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama.cpp")

include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_INCLUDES
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
    "${LLAMA_CPP_DIR}/tools/mtmd")
# Recheck when a build directory is reused with a different upstream checkout.
unset(LLAMADART_MTMD_HELPER_HAS_OPTIONS CACHE)
# Inspect declarations without calling upstream symbols or running target code.
check_cxx_source_compiles("
#include <mtmd-helper.h>
int main() { return sizeof(decltype(mtmd_helper_init_opt_default())) == 0; }
" LLAMADART_MTMD_HELPER_HAS_OPTIONS)
cmake_pop_check_state()

cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_INCLUDES "${LLAMA_CPP_DIR}/include" "${LLAMA_CPP_DIR}/ggml/include")
unset(LLAMADART_WEBGPU_HAS_MIXED_EMBEDDINGS CACHE)
check_cxx_source_compiles("
#include <llama.h>
int main() {
  return sizeof(decltype(&llama_batch_ext_init)) + sizeof(decltype(&llama_batch_ext_add_token)) +
    sizeof(decltype(&llama_batch_ext_add_embd)) + sizeof(decltype(&llama_batch_ext_set_pos)) +
    sizeof(decltype(&llama_batch_ext_set_output_embd)) + sizeof(decltype(&llama_process)) == 0;
}
" LLAMADART_WEBGPU_HAS_MIXED_EMBEDDINGS)
cmake_pop_check_state()

cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_INCLUDES
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
    "${LLAMA_CPP_DIR}/common")
set(CMAKE_REQUIRED_FLAGS "-std=c++17")
unset(LLAMADART_WEBGPU_SPECULATIVE_HAS_COMMON_BATCH CACHE)
check_cxx_source_compiles("
#include <speculative.h>
#include <type_traits>
static_assert(std::is_same<decltype(&common_speculative_process),
    bool (*)(common_speculative *, const common_batch &)>::value);
int main() { return 0; }
" LLAMADART_WEBGPU_SPECULATIVE_HAS_COMMON_BATCH)
cmake_pop_check_state()

set(MTMD_DIR "${LLAMA_CPP_DIR}/tools/mtmd")
set(MTMD_AUDIO_SRC "${MTMD_DIR}/mtmd-audio.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${MTMD_AUDIO_SRC}")
file(READ "${MTMD_AUDIO_SRC}" MTMD_AUDIO_CONTENT)
string(FIND "${MTMD_AUDIO_CONTENT}" "mtmd_audio_log_mel(params," MTMD_AUDIO_SCHEDULER_INDEX)
if (MTMD_AUDIO_SCHEDULER_INDEX EQUAL -1)
    message(FATAL_ERROR "mtmd-audio.cpp thread markers not found; recheck the wasm thread budget")
endif()

# A persistent projector pool holds workers needed by text decode on the same core.
# Leave ggml to allocate workers per graph with the configured thread count.
set(MTMD_REPLACED_SOURCE "${MTMD_DIR}/mtmd-subcontext.cpp")
set(MTMD_PATCHED_NAME "mtmd-subcontext-disposable-threads.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${MTMD_REPLACED_SOURCE}")
file(READ "${MTMD_REPLACED_SOURCE}" MTMD_SUBCONTEXT_CONTENT)
string(REGEX MATCHALL "threadpool = mtmd_threadpool_init\\(n_threads\\);"
    MTMD_THREADPOOL_INIT_MATCHES "${MTMD_SUBCONTEXT_CONTENT}")
if (NOT MTMD_THREADPOOL_INIT_MATCHES STREQUAL "threadpool = mtmd_threadpool_init(n_threads);")
    message(FATAL_ERROR "mtmd-subcontext.cpp pool initialization changed; recheck the wasm thread budget")
endif()
string(REPLACE "threadpool = mtmd_threadpool_init(n_threads);" "(void) n_threads;"
    MTMD_PATCHED_CONTENT "${MTMD_SUBCONTEXT_CONTENT}")

set(MTMD_PATCHED_SOURCE "${CMAKE_BINARY_DIR}/generated/${MTMD_PATCHED_NAME}")
file(CONFIGURE OUTPUT "${MTMD_PATCHED_SOURCE}" CONTENT "${MTMD_PATCHED_CONTENT}" @ONLY)
set_source_files_properties("${MTMD_REPLACED_SOURCE}" DIRECTORY "${MTMD_DIR}"
    PROPERTIES HEADER_FILE_ONLY TRUE)
set_source_files_properties("${MTMD_PATCHED_SOURCE}" DIRECTORY "${MTMD_DIR}"
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
target_sources(mtmd PRIVATE "${MTMD_PATCHED_SOURCE}")

add_executable(llama_webgpu_core
    src/llama_webgpu_core.cpp
    src/llama_webgpu_decision.cpp
    src/llama_webgpu_fetch_fs.cpp
    src/llama_webgpu_grammar.cpp
    src/llama_webgpu_js_model_fs.cpp
    src/llama_webgpu_lora.cpp
    src/llama_webgpu_sampler.cpp
    src/llama_webgpu_speculative.cpp
    src/llama_webgpu_state.cpp
    src/llama_webgpu_tts.cpp
)

# llama.cpp throws on invalid GBNF or trigger patterns, when a lazy grammar
# rejects the text that fired it, and on a LoRA adapter it rejects, and draft
# model loading, draft context creation and speculative setup throw on rejected
# drafts or allocation failures. State restore throws on truncated or
# mismatched snapshots, and DRY init can throw when a breaker cannot tokenize.
# Emscripten keeps catching disabled in every other function, so upstream code
# and the sampling hot paths stay free of invoke_* trampolines and the ASYNCIFY
# instrumentation they would pull in. The link setting also changes how every
# other throw surfaces; llama_webgpu_core_post.js turns those back into aborts.
set(LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED
    "-sEXCEPTION_CATCHING_ALLOWED=['llamadart_webgpu_grammar_sampler_init','llamadart_webgpu_grammar_sampler_accept','llamadart_webgpu_dry_sampler_init','llama_sampler_init_dry','_ZNK11llama_vocab4impl8tokenizeERKNSt3__212basic_stringIcNS1_11char_traitsIcEENS1_9allocatorIcEEEEbb','_ZN25llm_tokenizer_spm_session9resegmentER10llm_symbolRNSt3__26vectorIiNS2_9allocatorIiEEEE','_Z22unicode_cpts_from_utf8RKNSt3__212basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEE','_ZL17llama_decode_textRKNSt3__212basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEE','_ZN11llama_vocab4impl4loadER18llama_model_loaderRK6LLM_KV','_ZN25llm_tokenizer_ugm_session16normalize_prefixERKNSt3__212basic_stringIcNS0_11char_traitsIcEENS0_9allocatorIcEEEEm','_ZN18llama_model_arwkv717load_arch_tensorsER18llama_model_loader','llamadart_webgpu_lora_adapter_init','llamadart_webgpu_draft_model_load_file','llamadart_webgpu_draft_context_init','llamadart_webgpu_speculative_init','llamadart_webgpu_state_set_data','llamadart_webgpu_state_read_file','llamadart_webgpu_read_media_embedding','llama_init_from_model','_ZN13llama_contextC2ERK11llama_model20llama_context_params','_ZN13llama_context13sched_reserveEv','_ZL31llama_model_load_from_file_implP12gguf_contextPFvP11ggml_tensorPvES3_RKNSt3__212basic_stringIcNS6_11char_traitsIcEENS6_9allocatorIcEEEERNS6_6vectorISC_NSA_ISC_EEEEP8_IO_FILE18llama_model_params','_ZL16llama_model_loadP12gguf_contextPFvP11ggml_tensorPvES3_RKNSt3__212basic_stringIcNS6_11char_traitsIcEENS6_9allocatorIcEEEERNS6_6vectorISC_NSA_ISC_EEEEP8_IO_FILER18llama_model_params','_ZN18llama_model_loaderC1EP12gguf_contextPFvP11ggml_tensorPvES4_RKNSt3__212basic_stringIcNS7_11char_traitsIcEENS7_9allocatorIcEEEERNS7_6vectorISD_NSB_ISD_EEEEP8_IO_FILE15llama_load_modebbbPK23llama_model_kv_overridePK32llama_model_tensor_buft_override','_ZN18llama_model_loaderC2EP12gguf_contextPFvP11ggml_tensorPvES4_RKNSt3__212basic_stringIcNS7_11char_traitsIcEENS7_9allocatorIcEEEERNS7_6vectorISD_NSB_ISD_EEEEP8_IO_FILE15llama_load_modebbbPK23llama_model_kv_overridePK32llama_model_tensor_buft_override','_ZN18llama_model_loader13load_all_dataEP12ggml_contextRNSt3__26vectorIP19ggml_backend_bufferNS2_9allocatorIS5_EEEEPNS3_INS2_10unique_ptrI11llama_mlockNS2_14default_deleteISB_EEEENS6_ISE_EEEEPFbfPvESI_','_ZN16llama_model_base12load_tensorsER18llama_model_loader','mtmd_init_from_file','_ZN12mtmd_contextC2EPKcPK11llama_modelRK19mtmd_context_paramsb','_Z15mtmd_model_loadPKcRK17mtmd_model_paramsP24ggml_backend_buffer_type','_ZZ15mtmd_model_loadPKcRK17mtmd_model_paramsP24ggml_backend_buffer_typeENK3$_0clE13mtmd_modality','_ZN17mtmd_model_loaderC2EPKcbPFbfPvES2_','_ZN17mtmd_model_loader12load_tensorsER10mtmd_modelP24ggml_backend_buffer_typeb','mtmd_tokenize','mtmd_tokenize_from_parts','mtmd_encode_chunk','mtmd_encode','mtmd_gen_audio_process','mtmd_batch_encode','_ZN14mtmd_tokenizer9add_mediaERNSt3__26vectorIPK11mtmd_bitmapNS0_9allocatorIS4_EEEE','gguf_init_from_file']")
set(LLAMADART_WEBGPU_CORE_POST_JS "${CMAKE_CURRENT_SOURCE_DIR}/src/llama_webgpu_core_post.js")
set_source_files_properties(src/llama_webgpu_core.cpp src/llama_webgpu_grammar.cpp src/llama_webgpu_lora.cpp src/llama_webgpu_sampler.cpp src/llama_webgpu_speculative.cpp src/llama_webgpu_state.cpp PROPERTIES
    COMPILE_OPTIONS "${LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED}")

# DRY init tokenizes every tail of a breaker, so a missing SPM byte token throws
# and a tail starting inside a multi-byte character reaches the BPE tokenizer's
# invalid-UTF-8 path. Catching in the SPM tokenize/resegment frames frees their
# temporary buffers, and unicode_cpts_from_utf8 replaces invalid bytes as
# upstream does. These entries apply to all tokenization. Prior measurements
# showed +14% SPM, +20% BPE and +33% Qwen3 tokenizer time on 234 KB. UGM's
# normalize_prefix repairs split UTF-8 and measured 1.13 to 1.80 ms on 20 KB
# (+59%) on busy-host wasm32. Vocabulary load preserves upstream's byte-BPE
# unknown-character marker and SPM newline fallback.
include(cmake/verify_tokenizer_catches.cmake)
set_property(SOURCE "${LLAMA_CPP_DIR}/src/llama-sampler.cpp" "${LLAMA_CPP_DIR}/src/llama-vocab.cpp" "${LLAMA_CPP_DIR}/src/unicode.cpp"
    DIRECTORY "${LLAMA_CPP_DIR}/src"
    APPEND PROPERTY COMPILE_OPTIONS "${LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED}")

# Ungated ARWKV tensors have five fused slices. The loader retries that shape
# after its six-slice lookup fails.
set_property(SOURCE "${LLAMA_CPP_DIR}/src/models/arwkv7.cpp"
    DIRECTORY "${LLAMA_CPP_DIR}/src"
    APPEND PROPERTY COMPILE_OPTIONS "${LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED}")

# A context llama.cpp cannot create, such as one whose compute or KV buffers do
# not fit, throws from llama_context's constructor. Without catching there the
# throw skips every destructor, so each failure leaks the partial context until
# the heap is exhausted. Catching in llama_init_from_model, the constructor and
# sched_reserve (the mangled names above) runs llama.cpp's own cleanup and
# nullptr return, as a native build does.
set(LLAMADART_CONTEXT_INIT_SOURCE "${LLAMA_CPP_DIR}/src/llama-context.cpp")
file(READ "${LLAMADART_CONTEXT_INIT_SOURCE}" LLAMADART_CONTEXT_INIT_CONTENT)
foreach(LLAMADART_CONTEXT_INIT_MARKER
    "llama_context::llama_context\\([ \t\r\n]*const llama_model & model,[ \t\r\n]*llama_context_params params\\)"
    "void llama_context::sched_reserve\\(\\) {"
    "llama_context \\* llama_init_from_model\\("
    "failed to initialize the context: %s")
    string(REGEX MATCH "${LLAMADART_CONTEXT_INIT_MARKER}" LLAMADART_CONTEXT_INIT_MATCH
        "${LLAMADART_CONTEXT_INIT_CONTENT}")
    if (NOT LLAMADART_CONTEXT_INIT_MATCH)
        message(FATAL_ERROR "llama-context.cpp no longer matches '${LLAMADART_CONTEXT_INIT_MARKER}'; "
            "update the llama_context names in EXCEPTION_CATCHING_ALLOWED and the draft context log capture")
    endif()
endforeach()
get_target_property(LLAMADART_CONTEXT_LLAMA_SOURCES llama SOURCES)
set(LLAMADART_CONTEXT_CARRIED_PATCH "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp-patched/src/llama-context.cpp")
if (DEFINED LLAMADART_CONTEXT_PATCHED)
    set(LLAMADART_CONTEXT_INIT_SOURCE "${LLAMADART_CONTEXT_PATCHED}")
elseif ("${LLAMADART_CONTEXT_CARRIED_PATCH}" IN_LIST LLAMADART_CONTEXT_LLAMA_SOURCES)
    set(LLAMADART_CONTEXT_INIT_SOURCE "${LLAMADART_CONTEXT_CARRIED_PATCH}")
endif()
set_property(SOURCE "${LLAMADART_CONTEXT_INIT_SOURCE}" DIRECTORY "${LLAMA_CPP_DIR}/src"
    APPEND PROPERTY COMPILE_OPTIONS "${LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED}")
message(STATUS "llama.cpp context-init unwind: ${LLAMADART_CONTEXT_INIT_SOURCE}")
# Run llama.cpp's own unwind and error return when a model cannot be loaded.
# The loader and tensor allocation frames need cleanup even if they only rethrow.
function(llamadart_enable_model_load_unwind filename)
    set(source "${LLAMA_CPP_DIR}/src/${filename}")
    file(READ "${source}" content)
    # A carried patch compiles a build-directory copy in place of the original.
    get_target_property(llama_sources llama SOURCES)
    set(patched "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp-patched/src/${filename}")
    if ("${patched}" IN_LIST llama_sources)
        set(source "${patched}")
    endif()
    foreach(marker IN LISTS ARGN)
        string(REGEX MATCH "${marker}" match "${content}")
        if (NOT match)
            message(FATAL_ERROR "${filename} no longer matches '${marker}'; "
                "update the model-load names in EXCEPTION_CATCHING_ALLOWED")
        endif()
    endforeach()
    set_property(SOURCE "${source}" DIRECTORY "${LLAMA_CPP_DIR}/src"
        APPEND PROPERTY COMPILE_OPTIONS "${LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED}")
    message(STATUS "llama.cpp model-load unwind: ${source}")
endfunction()

llamadart_enable_model_load_unwind(llama.cpp
    "llama_model_load\\(struct gguf_context"
    "llama_model_load_from_file_impl\\("
    "error loading model: %s")
llamadart_enable_model_load_unwind(llama-model-loader.cpp
    "llama_model_loader::llama_model_loader\\("
    "bool llama_model_loader::load_all_data\\(")
llamadart_enable_model_load_unwind(llama-model.cpp
    "bool llama_model_base::load_tensors\\(")

# Run mtmd's own catch and unwind when a projector cannot be read or is rejected.
function(llamadart_enable_projector_load_unwind filename)
    set(source "${MTMD_DIR}/${filename}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
    get_target_property(mtmd_sources mtmd SOURCES)
    if (NOT "${filename}" IN_LIST mtmd_sources AND NOT "${source}" IN_LIST mtmd_sources)
        message(FATAL_ERROR "mtmd no longer compiles ${filename}; "
            "update the projector-load names in EXCEPTION_CATCHING_ALLOWED")
    endif()
    file(READ "${source}" content)
    foreach(marker IN LISTS ARGN)
        string(REGEX MATCH "${marker}" match "${content}")
        if (NOT match)
            message(FATAL_ERROR "${filename} no longer matches '${marker}'; "
                "update the projector-load names in EXCEPTION_CATCHING_ALLOWED")
        endif()
    endforeach()
    set_source_files_properties("${source}" DIRECTORY "${MTMD_DIR}"
        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    set_property(SOURCE "${source}" DIRECTORY "${MTMD_DIR}"
        APPEND PROPERTY COMPILE_OPTIONS "${LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED}")
    message(STATUS "mtmd projector-load unwind: ${source}")
endfunction()

llamadart_enable_projector_load_unwind(mtmd.cpp
    "mtmd_context \\* mtmd_init_from_file\\(const char \\* mmproj_fname,"
    "try {[ \t\r\n]*return new mtmd_context\\(mmproj_fname, text_model, ctx_params\\)"
    "mtmd_context\\(const char \\* mmproj_fname,[ \t\r\n]*const llama_model \\* text_model,[ \t\r\n]*const mtmd_context_params & ctx_params,[ \t\r\n]*bool no_alloc = false\\)"
    "float \\* mtmd_get_output_embd\\(mtmd_context \\* ctx\\) {[ \t\r\n]*float \\* data = ctx->output\\.data\\(\\)[;][ \t\r\n]*ctx->output\\.release_buffer\\(\\)[;][ \t\r\n]*return data[;]"
    "models = mtmd_model_load\\(mmproj_fname, model_params, buft\\)"
    "int32_t add_media\\(std::vector<const mtmd_bitmap \\*> & bitmaps\\) {"
    "try {[ \t\r\n]*mtmd_tokenizer tokenizer\\(ctx, text, bitmaps, n_bitmaps\\)"
    "try {[ \t\r\n]*mtmd_tokenizer tokenizer\\(ctx, parts, n_parts, add_special\\)"
    "try {[ \t\r\n]*return mtmd_encode_chunk_impl\\(ctx, chunk, ctx->output\\)"
    "try {[ \t\r\n]*ctx->output\\.release_buffer\\(\\)[;][ \t\r\n]*return mtmd_encode_impl\\(ctx, image_tokens, ctx->output\\)"
    "try {[ \t\r\n]*return mtmd_gen_audio_process_impl\\(ctx, state, inp, out\\)"
    "try {[ \t\r\n]*const int32_t ret = mtmd_batch_encode_impl\\(batch\\)")
llamadart_enable_projector_load_unwind(mtmd-model.cpp
    "mtmd_models mtmd_model_load\\(const char \\* fname, const mtmd_model_params & params, ggml_backend_buffer_type_t buft\\) {"
    "auto load = \\[&\\]\\(mtmd_modality modality\\) {"
    "mtmd_model_loader\\(const char \\* fname,[ \t\r\n]*bool skip_tensors = false,[ \t\r\n]*mtmd_progress_callback progress_cb = nullptr,[ \t\r\n]*void \\* progress_user_data = nullptr\\)"
    "void load_tensors\\(mtmd_model & model, ggml_backend_buffer_type_t buft, bool no_alloc\\) {")

# The bridge catches allocation failure when this getter copies device output.
set(LLAMADART_MTMD_READBACK_SOURCE "${MTMD_DIR}/mtmd-subcontext.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${LLAMADART_MTMD_READBACK_SOURCE}")
file(READ "${LLAMADART_MTMD_READBACK_SOURCE}" LLAMADART_MTMD_READBACK_TEXT)
if(NOT LLAMADART_MTMD_READBACK_TEXT MATCHES
        "float \\* mtmd_output::data\\(\\) {[ \t\r\n]*if \\(tensor && host\\.empty\\(\\)\\) {[ \t\r\n]*host\\.resize\\(ggml_nelements\\(tensor\\)\\)[;]")
    message(FATAL_ERROR "Re-audit GPU projector output readback in ${LLAMADART_MTMD_READBACK_SOURCE}")
endif()

# gguf_init_from_file owns the FILE it opens; patch 0003 closes it when the
# header parser throws. The parser frames stay unlisted: they hold no file.
function(llamadart_enable_gguf_file_unwind)
    set(source "${LLAMA_CPP_DIR}/ggml/src/gguf.cpp")
    file(READ "${source}" content)
    foreach(marker
        "struct gguf_context \\* gguf_init_from_file\\(const char \\* fname, struct gguf_init_params params\\) {"
        "gguf_init_from_file_ptr\\(file, params\\)")
        string(REGEX MATCH "${marker}" match "${content}")
        if (NOT match)
            message(FATAL_ERROR "gguf.cpp no longer matches '${marker}'; "
                "update gguf_init_from_file in EXCEPTION_CATCHING_ALLOWED")
        endif()
    endforeach()
    get_target_property(base_sources ggml-base SOURCES)
    set(patched "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp-patched/ggml/src/gguf.cpp")
    if ("${patched}" IN_LIST base_sources)
        set(source "${patched}")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${LLAMA_CPP_DIR}/ggml/src/gguf.cpp")
    set_source_files_properties("${source}" DIRECTORY "${LLAMA_CPP_DIR}/ggml/src"
        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    set_property(SOURCE "${source}" DIRECTORY "${LLAMA_CPP_DIR}/ggml/src"
        APPEND PROPERTY COMPILE_OPTIONS "${LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED}")
    message(STATUS "gguf file-close unwind: ${source}")
endfunction()

llamadart_enable_gguf_file_unwind()

set(LLAMADART_EXCEPTION_CATCHING_ALLOWED_FILE "${CMAKE_BINARY_DIR}/generated/exception_catching_allowed.txt")
file(WRITE "${LLAMADART_EXCEPTION_CATCHING_ALLOWED_FILE}" "${LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED}")
add_custom_target(llamadart_llama_unwind_symbols ALL
    COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}" "-DARCHIVE=$<TARGET_FILE:llama>"
        "-DALLOWED_FILE=${LLAMADART_EXCEPTION_CATCHING_ALLOWED_FILE}"
        "-DFILTER=(llama_sampler_init_dry|11llama_vocab4impl8tokenize|llm_tokenizer_spm_session9resegment|22unicode_cpts_from_utf8|17llama_decode_text|11llama_vocab4impl4loadER|25llm_tokenizer_ugm_session16normalize_prefix|18llama_model_arwkv717load_arch_tensors)"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/verify_unwind_symbols.cmake"
    DEPENDS llama
    VERBATIM)
add_custom_target(llamadart_projector_unwind_symbols ALL
    COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}" "-DARCHIVE=$<TARGET_FILE:mtmd>"
        "-DALLOWED_FILE=${LLAMADART_EXCEPTION_CATCHING_ALLOWED_FILE}" -DFILTER=mtmd
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/verify_unwind_symbols.cmake"
    DEPENDS mtmd
    VERBATIM)
add_custom_target(llamadart_gguf_unwind_symbols ALL
    COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}" "-DARCHIVE=$<TARGET_FILE:ggml-base>"
        "-DALLOWED_FILE=${LLAMADART_EXCEPTION_CATCHING_ALLOWED_FILE}" -DFILTER=gguf_init_from_file
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/verify_unwind_symbols.cmake"
    DEPENDS ggml-base
    VERBATIM)

set_target_properties(llama_webgpu_core PROPERTIES
    LINK_DEPENDS "${LLAMADART_WEBGPU_CORE_POST_JS};${CMAKE_CURRENT_SOURCE_DIR}/src/llama_webgpu_js_model_fs.js")
set_property(TARGET llama_webgpu_core APPEND PROPERTY LINK_DEPENDS "${LLAMADART_ASYNCIFY_REMOVE_FILE}")

set(build_identity_header "${CMAKE_BINARY_DIR}/generated/llama_webgpu_build_identity.h")
add_custom_target(llamadart_webgpu_build_identity_header ALL
    COMMAND "${LLAMADART_PATCH_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build/build_identity.mjs" write
        --source "${CMAKE_CURRENT_SOURCE_DIR}"
        --upstream "${LLAMA_CPP_DIR}"
        --output "${build_identity_header}"
        --config "$<CONFIG>"
        --emcc-path "${CMAKE_C_COMPILER}"
        --target "$<IF:$<BOOL:${LLAMADART_WEBGPU_MEM64}>,wasm64,wasm32>,$<IF:$<BOOL:${LLAMADART_WEBGPU_PTHREADS}>,threaded,single>"
        --option "MEM64=$<BOOL:${LLAMADART_WEBGPU_MEM64}>"
        --option "MEM64_MAX_MEMORY=${LLAMADART_WEBGPU_MEM64_MAX_MEMORY}"
        --option "STACK_SIZE=${LLAMADART_WEBGPU_STACK_SIZE}"
        --option "PTHREADS=$<BOOL:${LLAMADART_WEBGPU_PTHREADS}>"
        --option "PTHREAD_POOL_SIZE=${LLAMADART_WEBGPU_PTHREAD_POOL_SIZE}"
        --option "PTHREAD_POOL_SIZE_STRICT=${LLAMADART_WEBGPU_PTHREAD_POOL_SIZE_STRICT}"
        --option "ALLOW_MEMORY_GROWTH=$<BOOL:${LLAMADART_WEBGPU_ALLOW_MEMORY_GROWTH}>"
        --option "INITIAL_MEMORY=${LLAMADART_WEBGPU_INITIAL_MEMORY}"
        --option "C_FLAGS=${CMAKE_C_FLAGS}"
        --option "CXX_FLAGS=${CMAKE_CXX_FLAGS}"
        --option "EXE_LINKER_FLAGS=${CMAKE_EXE_LINKER_FLAGS}"
        ${LLAMADART_PATCH_MODE}
    BYPRODUCTS "${build_identity_header}"
    VERBATIM)
add_dependencies(llama_webgpu_core llamadart_webgpu_build_identity_header)

target_compile_features(llama_webgpu_core PRIVATE cxx_std_17)

option(LLAMADART_WEBGPU_ENABLE_GPU_RERANKING "Enable WebGPU reranking" OFF)

target_compile_definitions(llama_webgpu_core PRIVATE
    LLAMADART_WEBGPU_ENABLE_GPU_RERANKING=$<BOOL:${LLAMADART_WEBGPU_ENABLE_GPU_RERANKING}>
    LLAMADART_MTMD_HELPER_HAS_OPTIONS=$<BOOL:${LLAMADART_MTMD_HELPER_HAS_OPTIONS}>
    LLAMADART_WEBGPU_HAS_MIXED_EMBEDDINGS=$<BOOL:${LLAMADART_WEBGPU_HAS_MIXED_EMBEDDINGS}>
    LLAMADART_WEBGPU_SPECULATIVE_HAS_COMMON_BATCH=$<BOOL:${LLAMADART_WEBGPU_SPECULATIVE_HAS_COMMON_BATCH}>
    LLAMADART_WEBGPU_PTHREAD_POOL_SIZE=${LLAMADART_WEBGPU_PTHREAD_POOL_SIZE}
    LLAMADART_WEBGPU_ALLOW_MEMORY_GROWTH=$<BOOL:${LLAMADART_WEBGPU_ALLOW_MEMORY_GROWTH}>
)

target_include_directories(llama_webgpu_core PRIVATE
    "${CMAKE_BINARY_DIR}/generated"
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
    "${LLAMA_CPP_DIR}/tools/mtmd"
    "${LLAMA_CPP_DIR}/vendor"
    "${LLAMA_CPP_DIR}/src"
    "${EMSCRIPTEN_ROOT_PATH}/system/lib/wasmfs"
)

target_link_libraries(llama_webgpu_core PRIVATE llama llama-common mtmd)

# Keep the Release optimization defaults on ggml-cpu and ggml-base for CPU throughput.
foreach(target IN ITEMS llama mtmd llama-common llama-common-base ggml-webgpu llama_webgpu_core)
    target_compile_options(${target} PRIVATE "$<$<CONFIG:Release>:-Os>")
endforeach()

set(LLAMADART_WEBGPU_LINK_OPTIONS
    "-sWASMFS=1"
    "-sASYNCIFY=1"
    "${LLAMADART_ASYNCIFY_REMOVE_LINK_OPTION}"
    "-sFORCE_FILESYSTEM=1"
    "-sASSERTIONS=0"
    "-sSTACK_SIZE=${LLAMADART_WEBGPU_STACK_SIZE}"
    "-sMODULARIZE=1"
    "-sEXPORT_ES6=1"
    "-sEXPORT_NAME=createLlamaWebGpuCoreModule"
    "-sENVIRONMENT=web,worker"
    "-sEXPORTED_RUNTIME_METHODS=['FS','ccall','UTF8ToString','llamadartJsModelFsWriteDirect','llamadartJsModelFsBindExternal']"
    "-sEXPORTED_FUNCTIONS=['_main','_malloc','_free','_llamadart_webgpu_probe','_llamadart_webgpu_supports_pthreads','_llamadart_webgpu_pthread_pool_size','_llamadart_webgpu_backends_json','_llamadart_webgpu_last_error','_llamadart_webgpu_set_log_level','_llamadart_webgpu_load_model','_llamadart_webgpu_load_model_from_url','_llamadart_webgpu_remote_fetch_cancel_begin','_llamadart_webgpu_free_model','_llamadart_webgpu_mmproj_load','_llamadart_webgpu_mmproj_free','_llamadart_webgpu_mmproj_supports_vision','_llamadart_webgpu_mmproj_supports_audio','_llamadart_webgpu_media_clear_pending','_llamadart_webgpu_media_add_file','_llamadart_webgpu_media_add_encoded','_llamadart_webgpu_media_add_rgb','_llamadart_webgpu_media_add_audio_f32','_llamadart_webgpu_tokenize_to_json','_llamadart_webgpu_tokenize_bytes_to_json','_llamadart_webgpu_last_tokens_json','_llamadart_webgpu_build_identity','_llamadart_webgpu_state_context_json','_llamadart_webgpu_state_save_file','_llamadart_webgpu_state_load_file','_llamadart_webgpu_test_state_load_failures','_llamadart_webgpu_detokenize_from_json','_llamadart_webgpu_last_detokenized','_llamadart_webgpu_last_detokenized_bytes_json','_llamadart_webgpu_embed_to_json','_llamadart_webgpu_embed_bytes_to_json','_llamadart_webgpu_embed_parts_to_json','_llamadart_webgpu_embedding_capabilities_json','_llamadart_webgpu_reranking_capabilities_json','_llamadart_webgpu_create_reranking_context','_llamadart_webgpu_rerank_begin','_llamadart_webgpu_rerank_add_document','_llamadart_webgpu_rerank_step','_llamadart_webgpu_rerank_error_json','_llamadart_webgpu_rerank_result_json','_llamadart_webgpu_rerank_end','_llamadart_webgpu_last_embedding_json','_llamadart_webgpu_score_next_token_to_json','_llamadart_webgpu_score_next_token_bytes_to_json','_llamadart_webgpu_last_next_token_scores_json','_llamadart_webgpu_generate','_llamadart_webgpu_begin_generation','_llamadart_webgpu_begin_generation_bytes','_llamadart_webgpu_begin_generation_multi_end_bytes','_llamadart_webgpu_next_token','_llamadart_webgpu_last_piece','_llamadart_webgpu_end_generation','_llamadart_webgpu_request_cancel','_llamadart_webgpu_last_output','_llamadart_webgpu_last_output_bytes_json','_llamadart_webgpu_last_generation_usage_json','_llamadart_webgpu_completion_capabilities_json','_llamadart_webgpu_set_next_speculative','_llamadart_webgpu_set_next_ignore_eos','_llamadart_webgpu_set_next_top_logprobs','_llamadart_webgpu_last_token_logprobs_json','_llamadart_webgpu_set_next_sampling_shape','_llamadart_webgpu_set_next_sampler_controls','_llamadart_webgpu_add_next_logit_bias','_llamadart_webgpu_set_next_grammar','_llamadart_webgpu_add_next_grammar_trigger','_llamadart_webgpu_set_next_grammar_reasoning_pause','_llamadart_webgpu_draft_model_load','_llamadart_webgpu_draft_model_load_external','_llamadart_webgpu_draft_model_free','_llamadart_webgpu_draft_model_info_json','_llamadart_webgpu_heap_headroom_bytes','_llamadart_webgpu_get_context_size','_llamadart_webgpu_model_meta_json','_llamadart_webgpu_tts_api_version','_llamadart_webgpu_tts_info_json','_llamadart_webgpu_tts_start','_llamadart_webgpu_tts_step','_llamadart_webgpu_tts_progress_json','_llamadart_webgpu_tts_write_pcm','_llamadart_webgpu_tts_write_pcm_chunk','_llamadart_webgpu_tts_reset','_llamadart_webgpu_decision_api_version','_llamadart_webgpu_decision_capabilities_json','_llamadart_webgpu_decision_load','_llamadart_webgpu_decision_head_info_json','_llamadart_webgpu_decision_run','_llamadart_webgpu_decision_free','_llamadart_webgpu_lora_api_version','_llamadart_webgpu_lora_load','_llamadart_webgpu_lora_set','_llamadart_webgpu_lora_remove','_llamadart_webgpu_lora_clear','_llamadart_webgpu_js_model_fs_api_version','_llamadart_webgpu_js_model_fs_mount_id','_llamadart_webgpu_mount_js_model_fs','_llamadart_webgpu_unmount_js_model_fs','_llamadart_webgpu_js_model_fs_prealloc_next','_llamadart_webgpu_js_model_fs_open_direct','_llamadart_webgpu_js_model_fs_open_external','_llamadart_webgpu_js_model_fs_close_direct','_llamadart_webgpu_js_model_fs_consume_oom_bytes','_llamadart_webgpu_js_model_fs_allocated_bytes','_llamadart_webgpu_js_model_fs_release_mount_chunks','_llamadart_webgpu_js_model_fs_supports_heap_resident','_llamadart_webgpu_js_model_fs_open_direct_heap','_llamadart_webgpu_js_model_fs_heap_resident_bytes','_llamadart_webgpu_test_fail_next_model_load','_llamadart_webgpu_test_abort_next_model_load','_llamadart_webgpu_test_throw_next_model_load','_llamadart_webgpu_shutdown']"
    "--js-library=${CMAKE_CURRENT_SOURCE_DIR}/src/llama_webgpu_js_model_fs.js"
    "${LLAMADART_WEBGPU_EXCEPTION_CATCHING_ALLOWED}"
    "--post-js=${LLAMADART_WEBGPU_CORE_POST_JS}"
)

if (LLAMADART_WEBGPU_ALLOW_MEMORY_GROWTH)
    list(APPEND LLAMADART_WEBGPU_LINK_OPTIONS
        "-sALLOW_MEMORY_GROWTH=1"
        "-Wl,--wrap=mmap"
        "-Wl,--wrap=munmap"
    )
else()
    list(APPEND LLAMADART_WEBGPU_LINK_OPTIONS "-sALLOW_MEMORY_GROWTH=0")
    if (LLAMADART_WEBGPU_INITIAL_MEMORY)
        list(APPEND LLAMADART_WEBGPU_LINK_OPTIONS "-sINITIAL_MEMORY=${LLAMADART_WEBGPU_INITIAL_MEMORY}")
        list(APPEND LLAMADART_WEBGPU_LINK_OPTIONS "-sMAXIMUM_MEMORY=${LLAMADART_WEBGPU_INITIAL_MEMORY}")
    endif()
endif()

if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    list(REMOVE_ITEM LLAMADART_WEBGPU_LINK_OPTIONS "-sASSERTIONS=0")
    list(APPEND LLAMADART_WEBGPU_LINK_OPTIONS "-sASSERTIONS=1")
endif()

if (LLAMADART_WEBGPU_PTHREADS)
    set(LLAMADART_WEBGPU_CORE_PTHREAD_PRE_JS "${CMAKE_CURRENT_SOURCE_DIR}/src/llama_webgpu_core_pthread_pre.js")
    set(LLAMADART_WEBGPU_FETCH_FS_JS "${CMAKE_CURRENT_SOURCE_DIR}/src/llama_webgpu_fetch_fs.js")
    set_property(TARGET llama_webgpu_core APPEND PROPERTY LINK_DEPENDS "${LLAMADART_WEBGPU_CORE_PTHREAD_PRE_JS}")
    set_property(TARGET llama_webgpu_core APPEND PROPERTY LINK_DEPENDS "${LLAMADART_WEBGPU_FETCH_FS_JS}")
    list(APPEND LLAMADART_WEBGPU_LINK_OPTIONS
        "--pre-js=${LLAMADART_WEBGPU_CORE_PTHREAD_PRE_JS}"
        "--js-library=${LLAMADART_WEBGPU_FETCH_FS_JS}"
        "-sPTHREAD_POOL_SIZE_STRICT=${LLAMADART_WEBGPU_PTHREAD_POOL_SIZE_STRICT}"
        "-sPTHREAD_POOL_SIZE=${LLAMADART_WEBGPU_PTHREAD_POOL_SIZE}"
    )
endif()

if (LLAMADART_WEBGPU_MEM64)
    list(APPEND LLAMADART_WEBGPU_LINK_OPTIONS
        "-m64"
        "-sMAXIMUM_MEMORY=${LLAMADART_WEBGPU_MEM64_MAX_MEMORY}"
    )
else()
    list(APPEND LLAMADART_WEBGPU_LINK_OPTIONS
        "-sMIN_SAFARI_VERSION=170400"
        "-sMAXIMUM_MEMORY=4294967296"
    )
endif()

target_link_options(llama_webgpu_core PRIVATE "$<$<CONFIG:Release>:-Os>"
    ${LLAMADART_WEBGPU_LINK_OPTIONS})

set(LLAMADART_WEBGPU_CORE_OUTPUT_SUFFIX "" CACHE STRING "Optional suffix for core output name")
set(LLAMADART_WEBGPU_CORE_OUTPUT_NAME "llama_webgpu_core")
if (LLAMADART_WEBGPU_MEM64)
    set(LLAMADART_WEBGPU_CORE_OUTPUT_NAME "llama_webgpu_core_mem64")
endif()
if (LLAMADART_WEBGPU_CORE_OUTPUT_SUFFIX)
    set(LLAMADART_WEBGPU_CORE_OUTPUT_NAME "${LLAMADART_WEBGPU_CORE_OUTPUT_NAME}${LLAMADART_WEBGPU_CORE_OUTPUT_SUFFIX}")
endif()

set_target_properties(llama_webgpu_core PROPERTIES
    OUTPUT_NAME "${LLAMADART_WEBGPU_CORE_OUTPUT_NAME}"
    SUFFIX ".js"
)
llamadart_verify_llama_cpp_patches(llama_webgpu_core)
