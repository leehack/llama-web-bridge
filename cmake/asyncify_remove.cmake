# Reviewed ASYNCIFY_REMOVE denylist, shared by every Wasm core.
#
# Asyncify instruments each function that can reach an async import, which in
# these cores means almost everything that can reach a call_indirect. Only
# env.emwgpuWaitAny (WebGPU waits) and env._llamadart_js_model_fs_read_async
# (external model reads) suspend, so the entries below drop the instrumentation
# from code that provably cannot reach either one.
#
# One pattern per call, each with the reason it cannot reach an async import.
# Patterns match wasm function names (demangled C++ names, `*` wildcard). A
# pattern that matches nothing is a Binaryen warning and a verifier failure.
# Add or change an entry only together with
# `node scripts/build/verify_asyncify_remove.mjs` (CONTRIBUTING.md, "Asyncify
# denylist"): an unsound entry fails at runtime on the first WebGPU or external
# read that unwinds through it (an assertions build traps; a release build
# silently corrupts the Asyncify stack).
set(LLAMADART_ASYNCIFY_REMOVE_PATTERNS "")

macro(llamadart_asyncify_remove pattern)
    list(APPEND LLAMADART_ASYNCIFY_REMOVE_PATTERNS "${pattern}")
endmacro()

# The CPU compute thread dispatches only to ggml_compute_forward_*, the
# ggml_vec_dot_* and row-conversion kernels, the internal-op kernels, the
# repack traits and the abort callback; no op reads or writes a backend buffer.
llamadart_asyncify_remove("ggml_graph_compute_thread")
# Per-op CPU kernels called from the compute thread call only other kernels
# and the type-trait function pointers audited for it.
llamadart_asyncify_remove("ggml_compute_forward_*")
# Quantization kernels fill memory-resident blocks and call no backend.
llamadart_asyncify_remove("quantize_*")

# Unicode tables and fast splitters work on strings and heap vectors.
llamadart_asyncify_remove("unicode_*")
# JSON parse and serialize touch strings and heap containers; the only
# callbacks are the output adapter and the reasoning-budget parser lambda.
llamadart_asyncify_remove("nlohmann::*")

# ggml_abort prints through the log sink and calls abort; no abort callback is
# ever installed.
llamadart_asyncify_remove("ggml_abort")
# The ggml log sink formats into memory and calls one of the synchronous log
# callbacks (bridge console writer, init failure capture, llama.cpp default).
llamadart_asyncify_remove("ggml_log_internal")
# The llama log sink makes the same calls as ggml_log_internal.
llamadart_asyncify_remove("llama_log_internal*")
# The mtmd log sink makes the same calls as ggml_log_internal.
llamadart_asyncify_remove("mtmd_log_internal*")
# The mtmd-helper logger makes the same calls as ggml_log_internal.
llamadart_asyncify_remove("mtmd_helper_logger::log*")

# operator new has no new_handler installed and ends in the allocator or abort.
llamadart_asyncify_remove("operator new(unsigned long)")
# musl printf formats into memory or writes through the FILE callbacks, which
# are the console writers and wasmfs files; none waits on an async import.
llamadart_asyncify_remove("__vfprintf_internal")
# printf_core formats numbers and strings in memory and calls fmt_fp.
llamadart_asyncify_remove("printf_core")
# __fwritex copies into the stream buffer or calls the FILE write callback.
llamadart_asyncify_remove("__fwritex")
# fflush calls the FILE write and seek callbacks (console writers, lseek).
llamadart_asyncify_remove("fflush")
# pop_arg reads one printf argument and may call pop_arg_long_double.
llamadart_asyncify_remove("pop_arg")

set(LLAMADART_ASYNCIFY_REMOVE_FILE "${CMAKE_BINARY_DIR}/generated/asyncify_remove.txt")
list(JOIN LLAMADART_ASYNCIFY_REMOVE_PATTERNS "\n" llamadart_asyncify_remove_lines)
file(CONFIGURE OUTPUT "${LLAMADART_ASYNCIFY_REMOVE_FILE}"
    CONTENT "${llamadart_asyncify_remove_lines}\n" NEWLINE_STYLE UNIX @ONLY)
set(LLAMADART_ASYNCIFY_REMOVE_LINK_OPTION "-sASYNCIFY_REMOVE=@${LLAMADART_ASYNCIFY_REMOVE_FILE}")
