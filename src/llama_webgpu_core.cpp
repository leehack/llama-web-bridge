#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <limits>
#include <map>
#include <memory>
#include <regex>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include <malloc.h>

#include <emscripten/emscripten.h>
#include <emscripten/heap.h>
#include <emscripten/threading.h>

#include "ggml-backend.h"
#include "llama-cpp.h"
#include "llama-ext.h"
#include "llama-model.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"
#include "ngram-cache.h"
#include "nlohmann/json.hpp"
#include "reasoning-budget.h"
#include "speculative.h"

#include "llama_webgpu_batch_compat.h"
#if __has_include("llama_webgpu_build_identity.h")
#include "llama_webgpu_build_identity.h"
#endif
#ifndef LLAMADART_WEBGPU_BUILD_IDENTITY
#define LLAMADART_WEBGPU_BUILD_IDENTITY ""
#endif

#include "llama_webgpu_decision.h"
#include "llama_webgpu_embedding_json.h"
#include "llama_webgpu_embedding.h"
#include "llama_webgpu_fetch_fs.h"
#include "llama_webgpu_grammar.h"
#include "llama_webgpu_lora.h"
#include "llama_webgpu_mtmd_compat.h"
#include "llama_webgpu_next_token_scores.h"
#include "llama_webgpu_reranking.h"
#include "llama_webgpu_sampler.h"
#include "llama_webgpu_speculative.h"
#include "llama_webgpu_state.h"
#include "llama_webgpu_tts.h"

extern "C" bool llamadart_webgpu_is_js_model_path(const char * path);
extern "C" bool llamadart_webgpu_is_heap_model_path(const char * path);
extern "C" void llamadart_webgpu_release_heap_model_mappings();

namespace {

#include "core/state.inc"

#include "core/support.inc"

#include "core/model_info.inc"

#include "core/tokens.inc"

#include "core/multimodal.inc"

#include "core/speculative.inc"

#include "core/generation.inc"

#include "core/model_load.inc"

#include "core/lora.inc"

}  // namespace

extern "C" {

#include "core/exports_runtime.inc"

#include "core/exports_model.inc"

#include "core/exports_multimodal.inc"

#include "core/exports_context.inc"

#include "core/exports_embedding.inc"

#include "core/exports_reranking.inc"

#include "core/exports_generation.inc"

#include "core/exports_speculative.inc"

#include "core/exports_tts.inc"

#include "core/exports_decision.inc"

#include "core/exports_lora.inc"

EMSCRIPTEN_KEEPALIVE void llamadart_webgpu_shutdown() {
  free_runtime();

  if (g_backend_initialized) {
    llama_backend_free();
    g_backend_initialized = false;
  }

  g_has_webgpu = false;
  g_backend_json = "[]";
}

}  // extern "C"

int main() {
  return 0;
}
