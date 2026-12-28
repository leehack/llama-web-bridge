// Exports: text generation and model queries.
// Part of llama_webgpu_core.cpp, included inside its extern "C" block;
// not a standalone translation unit.

EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_generate(
    const char * prompt,
    int32_t n_predict,
    float temp,
    int32_t top_k,
    float top_p,
    float repeat_penalty,
    const char * grammar,
    uint32_t seed,
    float min_p,
    float presence_penalty,
    int32_t thinking_budget_tokens,
    const char * thinking_start_tag,
    const char * thinking_end_tag,
    const char * thinking_forced_message,
    int32_t prompt_penalty_mode) {
  if (n_predict <= 0) {
    n_predict = 128;
  }

  const int32_t begin_rc = begin_generation_impl(
      prompt,
      c_string_length(prompt),
      temp,
      top_k,
      top_p,
      repeat_penalty,
      grammar,
      seed,
      min_p,
      presence_penalty,
      thinking_budget_tokens,
      thinking_start_tag,
      thinking_end_tag,
      thinking_forced_message,
      prompt_penalty_mode);
  if (begin_rc != 0) {
    return begin_rc;
  }

  for (int32_t i = 0; i < n_predict; ++i) {
    const int32_t step_rc = next_token_impl();
    if (step_rc == 0) {
      break;
    }

    if (step_rc < 0) {
      end_generation_state();
      return step_rc;
    }
  }

  end_generation_state();
  return 0;
}

EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_begin_generation_bytes(
    const char * prompt,
    int32_t prompt_length,
    float temp,
    int32_t top_k,
    float top_p,
    float repeat_penalty,
    const char * grammar,
    uint32_t seed,
    float min_p,
    float presence_penalty,
    int32_t thinking_budget_tokens,
    const char * thinking_start_tag,
    const char * thinking_end_tag,
    const char * thinking_forced_message,
    int32_t prompt_penalty_mode) {
  return begin_generation_impl(
      prompt,
      prompt_length,
      temp,
      top_k,
      top_p,
      repeat_penalty,
      grammar,
      seed,
      min_p,
      presence_penalty,
      thinking_budget_tokens,
      thinking_start_tag,
      thinking_end_tag,
      thinking_forced_message,
      prompt_penalty_mode);
}

EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_begin_generation_multi_end_bytes(
    const char * prompt,
    int32_t prompt_length,
    float temp,
    int32_t top_k,
    float top_p,
    float repeat_penalty,
    const char * grammar,
    uint32_t seed,
    float min_p,
    float presence_penalty,
    int32_t thinking_budget_tokens,
    const char * thinking_start_tag,
    const char * thinking_end_tag,
    const char * thinking_forced_message,
    int32_t prompt_penalty_mode,
    const char * natural_end_tags_json,
    int32_t grammar_replay_end_index) {
  return begin_generation_impl(
      prompt,
      prompt_length,
      temp,
      top_k,
      top_p,
      repeat_penalty,
      grammar,
      seed,
      min_p,
      presence_penalty,
      thinking_budget_tokens,
      thinking_start_tag,
      thinking_end_tag,
      thinking_forced_message,
      prompt_penalty_mode,
      natural_end_tags_json,
      grammar_replay_end_index,
      true);
}

EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_begin_generation(
    const char * prompt,
    float temp,
    int32_t top_k,
    float top_p,
    float repeat_penalty,
    const char * grammar,
    uint32_t seed,
    float min_p,
    float presence_penalty,
    int32_t thinking_budget_tokens,
    const char * thinking_start_tag,
    const char * thinking_end_tag,
    const char * thinking_forced_message,
    int32_t prompt_penalty_mode) {
  return begin_generation_impl(
      prompt,
      c_string_length(prompt),
      temp,
      top_k,
      top_p,
      repeat_penalty,
      grammar,
      seed,
      min_p,
      presence_penalty,
      thinking_budget_tokens,
      thinking_start_tag,
      thinking_end_tag,
      thinking_forced_message,
      prompt_penalty_mode);
}

// Consumed by the next begin or generate call, including a rejected begin.
EMSCRIPTEN_KEEPALIVE void llamadart_webgpu_set_next_ignore_eos() {
  g_next_ignore_eos = true;
}

EMSCRIPTEN_KEEPALIVE void llamadart_webgpu_set_next_top_logprobs(int32_t top_k) {
  g_next_top_logprobs = top_k;
}

EMSCRIPTEN_KEEPALIVE const char * llamadart_webgpu_last_token_logprobs_json() {
  return g_last_token_logprobs_json.c_str();
}

// A separate one-shot setter keeps existing begin-generation exports compatible.
EMSCRIPTEN_KEEPALIVE void llamadart_webgpu_set_next_sampling_shape(
    float typical_p,
    float top_n_sigma,
    float xtc_probability,
    float xtc_threshold,
    float dynatemp_range,
    float dynatemp_exponent) {
  g_next_sampling_shape = {
      typical_p, top_n_sigma, xtc_probability, xtc_threshold, dynatemp_range, dynatemp_exponent,
  };
}

EMSCRIPTEN_KEEPALIVE void llamadart_webgpu_set_next_sampler_controls(
    int32_t mirostat, float tau, float eta, float dry_multiplier, float dry_base,
    int32_t dry_allowed_length, int32_t dry_penalty_last_n, const char * dry_breakers_json) {
  g_next_sampler_controls.mirostat = mirostat;
  g_next_sampler_controls.mirostat_tau = tau;
  g_next_sampler_controls.mirostat_eta = eta;
  g_next_sampler_controls.dry_multiplier = dry_multiplier;
  g_next_sampler_controls.dry_base = dry_base;
  g_next_sampler_controls.dry_allowed_length = dry_allowed_length;
  g_next_sampler_controls.dry_penalty_last_n = dry_penalty_last_n;
  g_next_sampler_controls.dry_breakers_json = dry_breakers_json ? dry_breakers_json : "[]";
}

EMSCRIPTEN_KEEPALIVE void llamadart_webgpu_add_next_logit_bias(int32_t token, float bias) {
  g_next_sampler_controls.logit_bias[token] = bias;
}

// Sets the grammar root and laziness that the next begin_generation or
// generate call consumes, and clears its triggers. A strict grammar starting
// at "root" needs no call. Returns 0, or -1 after set_error() for an empty
// root.
EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_set_next_grammar(
    const char * root,
    int32_t lazy) {
  clear_error();
  g_next_grammar = grammar_request();
  if (root == nullptr || root[0] == '\0') {
    set_error("The grammar root is empty");
    return -1;
  }
  g_next_grammar.root = root;
  g_next_grammar.lazy = lazy != 0;
  return 0;
}

// Adds a trigger, a common_grammar_trigger_type with its text or token, to
// the grammar set by llamadart_webgpu_set_next_grammar. Returns 0, or -1 after
// set_error() for an unknown type; the next grammar then reverts to a strict
// grammar starting at "root".
EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_add_next_grammar_trigger(
    int32_t type,
    const char * value,
    int32_t token) {
  clear_error();
  common_grammar_trigger trigger;
  switch (type) {
    case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
      trigger.token = token;
      break;
    case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
    case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
    case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
      trigger.value = value == nullptr ? "" : value;
      break;
    default:
      g_next_grammar = grammar_request();
      set_error("Unknown grammar trigger type: " + std::to_string(type));
      return -1;
  }
  trigger.type = static_cast<common_grammar_trigger_type>(type);
  g_next_grammar.triggers.push_back(std::move(trigger));
  return 0;
}

// Sets whether the grammar of the next begin_generation or generate call
// pauses inside a thinking-budget reasoning block. Call it after
// llamadart_webgpu_set_next_grammar, which restores the default, pausing.
EMSCRIPTEN_KEEPALIVE void llamadart_webgpu_set_next_grammar_reasoning_pause(
    int32_t pause) {
  g_next_grammar.pause_while_reasoning = pause != 0;
}

// Strategy flags report what the loaded models can run: draft-mtp needs the
// target's MTP head, and draft-model strategies a matching draft model.
EMSCRIPTEN_KEEPALIVE const char * llamadart_webgpu_completion_capabilities_json() {
  const bool has_draft = g_draft_model != nullptr && g_state.model != nullptr;
  const bool is_dflash = g_draft_model_architecture == "dflash";
  const bool fits = has_draft && draft_layer_ids_fit_target(g_draft_model);
  const std::pair<const char *, bool> strategies[] = {
      {"draft-simple",
       has_draft && !is_dflash && g_draft_model_architecture != "eagle3" &&
           !model_has_recurrent_state(g_draft_model)},
      {"draft-eagle3", fits && g_draft_model_architecture == "eagle3"},
      {"draft-mtp", target_has_mtp_head()},
      {"draft-dflash",
       fits && g_draft_model_block_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
      {"draft-dspark",
       fits && g_draft_model_block_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
      {"draft-dflash2",
       fits && g_draft_model_block_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
      {"ngram-simple", true},
      {"ngram-map-k", true},
      {"ngram-map-k4v", true},
      {"ngram-mod", true},
      {"ngram-cache", true},
  };
  g_completion_capabilities_json =
      "{\"presencePenalty\":true,\"minP\":true,\"thinkingBudget\":true,"
      "\"thinkingBudgetPauseGrammar\":true,\"thinkingBudgetMultiEnd\":true,"
      "\"penaltyPromptTokens\":true,\"penaltyPromptTokensWithGrammar\":true,\"lazyGrammar\":true,"
      "\"ignoreEos\":true,\"typicalP\":true,\"topNSigma\":true,\"xtc\":true,\"dynatemp\":true,"
      "\"mirostat\":true,\"dry\":true,\"logitBias\":true,\"topLogprobs\":true,"
      "\"speculativeDecoding\":{";
  bool first = true;
  for (const auto & strategy : strategies) {
    if (!first) {
      g_completion_capabilities_json += ",";
    }
    first = false;
    g_completion_capabilities_json += std::string("\"") + strategy.first +
        "\":" + (strategy.second ? "true" : "false");
  }
  g_completion_capabilities_json += "}";
  if (g_state.model != nullptr) {
    g_completion_capabilities_json += std::string(",\"diffusionModel\":") +
        (llama_model_is_diffusion(g_state.model) ? "true" : "false");
  }
  g_completion_capabilities_json += "}";
  return g_completion_capabilities_json.c_str();
}

EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_next_token() {
  return next_token_impl();
}

EMSCRIPTEN_KEEPALIVE const char * llamadart_webgpu_last_piece() {
  return g_last_piece.c_str();
}

EMSCRIPTEN_KEEPALIVE void llamadart_webgpu_end_generation() {
  end_generation_state();
}

EMSCRIPTEN_KEEPALIVE void llamadart_webgpu_request_cancel() {
  g_cancel_requested = true;
  llamadart_webgpu::cancel_active_remote_fetch();
  llama_webgpu_tts_cancel(g_tts);
}

EMSCRIPTEN_KEEPALIVE const char * llamadart_webgpu_last_output() {
  return g_last_output.c_str();
}

EMSCRIPTEN_KEEPALIVE const char * llamadart_webgpu_last_output_bytes_json(
    int32_t offset) {
  g_last_output_bytes_json = serialize_bytes_json(g_last_output, offset);
  return g_last_output_bytes_json.c_str();
}

EMSCRIPTEN_KEEPALIVE const char * llamadart_webgpu_last_generation_usage_json() {
  g_generation_usage_json =
      "{\"promptTokens\":" + std::to_string(g_usage_prompt_tokens) +
      ",\"cachedPromptTokens\":" +
      std::to_string(g_usage_cached_prompt_tokens) +
      ",\"completionTokens\":" +
      std::to_string(g_usage_completion_tokens);
  if (g_speculative_usage.ran) {
    g_generation_usage_json +=
        ",\"speculative\":{\"draftTokens\":" +
        std::to_string(g_speculative_usage.draft_tokens) +
        ",\"acceptedDraftTokens\":" +
        std::to_string(g_speculative_usage.accepted_draft_tokens) +
        ",\"draftAttempts\":" +
        std::to_string(g_speculative_usage.draft_attempts) +
        ",\"verifyTokens\":" +
        std::to_string(g_speculative_usage.verify_tokens) +
        ",\"replayTokens\":" +
        std::to_string(g_speculative_usage.replay_tokens) + "}";
  }
  g_generation_usage_json += "}";
  return g_generation_usage_json.c_str();
}

EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_get_context_size() {
  if (g_state.ctx == nullptr) {
    return 0;
  }
  return static_cast<int32_t>(llama_n_ctx(g_state.ctx));
}

EMSCRIPTEN_KEEPALIVE const char * llamadart_webgpu_model_meta_json() {
  return g_model_meta_json.c_str();
}
