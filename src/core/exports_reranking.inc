// Part of llama_webgpu_core.cpp, included inside its extern "C" block.

using namespace llamadart_webgpu_detail;

static const char * rerank_model_refusal() {
  if (!g_state.model || !g_state.ctx) return "NO_MODEL";
  if (g_model_uses_gpu_ops && !LLAMADART_WEBGPU_ENABLE_GPU_RERANKING) return "GPU_DISABLED";
  if (llama_model_has_encoder(g_state.model) && llama_model_has_decoder(g_state.model)) {
    return "ENCODER_DECODER";
  }
  const auto * head = g_state.model->cls_out ? g_state.model->cls_out : g_state.model->cls;
  if (!head || !rerank_classifier_shape(head->ne[0], head->ne[1], llama_model_n_cls_out(g_state.model))) {
    return "NO_CLASSIFIER_OUTPUTS";
  }
  return nullptr;
}

static nlohmann::json rerank_classifier_labels() {
  auto labels = nlohmann::json::array();
  const uint32_t classes = llama_model_n_cls_out(g_state.model);
  for (uint32_t i = 0; i < classes; ++i) {
    if (const char * label = llama_model_cls_label(g_state.model, i)) labels.push_back(label);
    else labels.push_back(nullptr);
  }
  return labels;
}

EMSCRIPTEN_KEEPALIVE const char * llamadart_webgpu_reranking_capabilities_json() {
  static std::string output;
  const char * reason = rerank_model_refusal();
  if (reason && g_state.ctx && std::strcmp(reason, "NO_CLASSIFIER_OUTPUTS") == 0 &&
      llama_pooling_type(g_state.ctx) != LLAMA_POOLING_TYPE_RANK) {
    reason = "NOT_RANK_POOLED";
  }
  if (!reason && llama_pooling_type(g_state.ctx) != LLAMA_POOLING_TYPE_RANK) reason = "NOT_RANK_POOLED";
  nlohmann::json capabilities = {{"apiVersion", 1}, {"supported", reason == nullptr},
      {"classifierLabels", reason ? nlohmann::json::array() : rerank_classifier_labels()},
      {"maxInputTokens", reason ? 0 : rerank_capacity(g_state.ctx)},
      {"maxParallelSequences", reason ? 0 : llama_n_seq_max(g_state.ctx)}};
  if (reason) capabilities["reason"] = reason;
  output = capabilities.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  return output.c_str();
}

EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_create_reranking_context() {
  if (!g_state.ctx || !g_state.model) return rerank_context_unavailable;
  if (g_generation_active || g_tts_active || g_state.mm_ctx || g_draft_model ||
      g_speculative || !g_active_loras.empty() || !g_pending_media.empty() || g_reranking.active) {
    return rerank_context_unavailable;
  }
  if (const char * reason = rerank_model_refusal()) {
    return std::strcmp(reason, "GPU_DISABLED") == 0 ? rerank_gpu_disabled : rerank_unsupported;
  }
  if (llama_pooling_type(g_state.ctx) == LLAMA_POOLING_TYPE_RANK) return 0;

  auto params = g_context_params;
  params.pooling_type = LLAMA_POOLING_TYPE_RANK;
  params.embeddings = true;
  end_generation_state();
  g_cached_prompt_tokens.clear();
  llama_free(g_state.ctx);
  g_state.ctx = llama_init_from_model(g_state.model, params);
  const bool replaced = g_state.ctx != nullptr;
  if (!replaced) g_state.ctx = llama_init_from_model(g_state.model, g_context_params);
  if (!g_state.ctx) {
    free_runtime();
    return rerank_context_lost;
  }
  if (replaced) {
    g_context_params = params;
    llama_set_embeddings(g_state.ctx, false);
  }
  g_state.n_ctx = llama_n_ctx(g_state.ctx);
  llama_set_abort_callback(g_state.ctx, should_abort_callback, nullptr);
  return replaced ? 0 : rerank_context_failed;
}

EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_rerank_begin(const char * query, int32_t length) {
  if (length < 0 || (!query && length)) return rerank_invalid;
  if (const char * reason = rerank_model_refusal()) {
    return std::strcmp(reason, "GPU_DISABLED") == 0 ? rerank_gpu_disabled : rerank_unsupported;
  }
  if (llama_pooling_type(g_state.ctx) != LLAMA_POOLING_TYPE_RANK) return rerank_unsupported;
  if (g_generation_active || g_tts_active || !g_pending_media.empty() || g_reranking.active) {
    return rerank_context_unavailable;
  }
  g_reranking = {};
  g_reranking.active = true;
  if (length > 0) g_reranking.query.assign(query, length);
  g_cancel_requested = false;
  return 0;
}

EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_rerank_add_document(const char * document, int32_t length) {
  if (!g_reranking.active || g_reranking.overflow || !g_reranking.scores.empty() ||
      length < 0 || (!document && length)) return rerank_invalid;
  if (g_cancel_requested) return rerank_cancelled;
  return rerank_add_pair(g_reranking, g_state.ctx, g_state.model,
      std::string_view(document ? document : "", length));
}

EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_rerank_step() {
  if (!g_reranking.active || g_reranking.overflow) return rerank_invalid;
  if (g_cancel_requested) return rerank_cancelled;
  if (g_reranking.scores.size() < g_reranking.pairs.size()) g_cached_prompt_tokens.clear();
  const int rc = rerank_pass(g_reranking, g_state.ctx, g_state.model);
  return g_cancel_requested ? rerank_cancelled : rc;
}

EMSCRIPTEN_KEEPALIVE const char * llamadart_webgpu_rerank_error_json() {
  static std::string output;
  output = nlohmann::json({{"index", g_reranking.pairs.size()}, {"tokenCount", g_reranking.overflow_tokens},
      {"maxInputTokens", g_state.ctx ? rerank_capacity(g_state.ctx) : 0}}).dump();
  return output.c_str();
}

EMSCRIPTEN_KEEPALIVE const char * llamadart_webgpu_rerank_result_json() {
  if (!g_reranking.active || g_cancel_requested || g_reranking.overflow ||
      g_reranking.scores.size() != g_reranking.pairs.size()) return "null";
  static std::string output;
  output = nlohmann::json({{"scores", g_reranking.scores}, {"classifierLabels", rerank_classifier_labels()}})
      .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  return output.c_str();
}

EMSCRIPTEN_KEEPALIVE void llamadart_webgpu_rerank_end() {
  g_cancel_requested = false;
  g_reranking = {};
}
