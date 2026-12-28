// Samplers, grammar-constrained sampling, and token generation.
// Part of llama_webgpu_core.cpp, included inside its anonymous namespace;
// not a standalone translation unit.

struct multi_end_reasoning_budget {
  const llama_vocab * vocab;
  llama_tokens start_tokens;
  std::vector<llama_tokens> end_tokens;
  llama_tokens forced_tokens;
  int32_t max_tokens;
  llama_sampler_ptr child;
  bool forcing = false;

  void set_natural_child(common_reasoning_budget_state state) {
    forcing = false;
    child.reset(common_reasoning_budget_init(
        vocab, {start_tokens}, end_tokens, forced_tokens, max_tokens, state));
    enter_forcing_if_needed();
  }

  void enter_forcing_if_needed() {
    if (common_reasoning_budget_get_state(child.get()) == REASONING_BUDGET_FORCING) {
      // The upstream FORCING state completes on any end match. The forced
      // payload can contain delimiters, so only its last token may end it.
      child.reset(common_reasoning_budget_init(
          vocab, {}, {}, forced_tokens, 0, REASONING_BUDGET_FORCING));
      forcing = true;
    }
  }

  void accept(llama_token token) {
    llama_sampler_accept(child.get(), token);
    if (!forcing) {
      enter_forcing_if_needed();
    } else if (common_reasoning_budget_get_state(child.get()) == REASONING_BUDGET_DONE) {
      set_natural_child(REASONING_BUDGET_DONE);
    }
  }
};

multi_end_reasoning_budget & multi_end_budget_context(llama_sampler * sampler) {
  return *static_cast<multi_end_reasoning_budget *>(sampler->ctx);
}

llama_sampler_i multi_end_reasoning_budget_interface = {
    /* .name */ [](const llama_sampler *) { return "webgpu-multi-end-reasoning-budget"; },
    /* .accept */ [](llama_sampler * sampler, llama_token token) {
      multi_end_budget_context(sampler).accept(token);
    },
    /* .apply */ [](llama_sampler * sampler, llama_token_data_array * candidates) {
      llama_sampler_apply(multi_end_budget_context(sampler).child.get(), candidates);
    },
    /* .reset */ [](llama_sampler * sampler) {
      multi_end_budget_context(sampler).set_natural_child(REASONING_BUDGET_IDLE);
    },
    /* .clone */ [](const llama_sampler * sampler) {
      const auto & budget = *static_cast<const multi_end_reasoning_budget *>(sampler->ctx);
      auto cloned = std::make_unique<multi_end_reasoning_budget>(multi_end_reasoning_budget{
          budget.vocab, budget.start_tokens, budget.end_tokens, budget.forced_tokens,
          budget.max_tokens, llama_sampler_ptr(llama_sampler_clone(budget.child.get())), budget.forcing});
      return llama_sampler_init(sampler->iface, cloned.release());
    },
    /* .free */ [](llama_sampler * sampler) {
      delete &multi_end_budget_context(sampler);
    },
};

llama_sampler * active_reasoning_budget_child() {
  if (g_active_reasoning_budget != nullptr &&
      g_active_reasoning_budget->iface == &multi_end_reasoning_budget_interface) {
    return multi_end_budget_context(g_active_reasoning_budget).child.get();
  }
  return g_active_reasoning_budget;
}

// Takes ownership of reasoning_budget, which may be null. The penalty window
// starts with penalty_prompt_tokens, which only the history samplers see.
llama_sampler * create_sampler(
    const float temp,
    const int32_t top_k,
    const float top_p,
    const float min_p,
    const float repeat_penalty,
    const float presence_penalty,
    const uint32_t seed,
    const bool ignore_eos,
    const sampling_shape & shape,
    llama_sampler * reasoning_budget,
    const std::vector<llama_token> & penalty_prompt_tokens,
    const sampler_controls & controls,
    llama_sampler_ptr dry) {
  llama_sampler_ptr owned_reasoning_budget(reasoning_budget);
  llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
  llama_sampler * sampler = llama_sampler_chain_init(sparams);
  if (sampler == nullptr) {
    return nullptr;
  }

  const int32_t vocab_size = llama_vocab_n_tokens(g_state.vocab);
  if (!controls.logit_bias.empty()) {
    std::vector<llama_logit_bias> bias;
    bias.reserve(controls.logit_bias.size());
    for (const auto & [token, value] : controls.logit_bias) {
      bias.push_back({token, value});
    }
    llama_sampler_chain_add(sampler, llama_sampler_init_logit_bias(
        vocab_size, bias.size(), bias.data()));
  }

  if (ignore_eos) {
    std::vector<llama_logit_bias> bias;
    for (llama_token token = 0; token < vocab_size; ++token) {
      if (llama_vocab_is_eog(g_state.vocab, token)) {
        bias.push_back({token, -INFINITY});
      }
    }
    if (!bias.empty()) {
      llama_sampler_chain_add(sampler, llama_sampler_init_logit_bias(
          vocab_size, bias.size(), bias.data()));
    }
  }

  if (repeat_penalty != 1.0f || presence_penalty != 0.0f) {
    llama_sampler * penalties = llama_sampler_init_penalties(
        vocab_size, 64, repeat_penalty, 0.0f, presence_penalty);
    for (const llama_token token : penalty_prompt_tokens) {
      llama_sampler_accept(penalties, token);
    }
    llama_sampler_chain_add(sampler, penalties);
  }

  if (dry) {
    for (const llama_token token : penalty_prompt_tokens) {
      llama_sampler_accept(dry.get(), token);
    }
    llama_sampler_chain_add(sampler, dry.release());
  }

  if (owned_reasoning_budget) {
    llama_sampler_chain_add(sampler, owned_reasoning_budget.release());
  }

  if (controls.mirostat != 0) {
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(sampler, controls.mirostat == 1
        ? llama_sampler_init_mirostat(vocab_size, seed, controls.mirostat_tau, controls.mirostat_eta, 100)
        : llama_sampler_init_mirostat_v2(seed, controls.mirostat_tau, controls.mirostat_eta));
    return sampler;
  }

  if (shape.top_n_sigma > 0.0f) {
    llama_sampler_chain_add(sampler, llama_sampler_init_top_n_sigma(shape.top_n_sigma));
  }

  if (top_k > 0) {
    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(top_k));
  }

  if (shape.typical_p < 1.0f) {
    llama_sampler_chain_add(sampler, llama_sampler_init_typical(shape.typical_p, 1));
  }

  if (top_p < 1.0f) {
    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(top_p, 1));
  }

  if (min_p > 0.0f) {
    llama_sampler_chain_add(sampler, llama_sampler_init_min_p(min_p, 1));
  }

  if (shape.xtc_probability > 0.0f) {
    llama_sampler_chain_add(sampler, llama_sampler_init_xtc(
        shape.xtc_probability, shape.xtc_threshold, 1, seed));
  }

  llama_sampler_chain_add(sampler, shape.dynatemp_range > 0.0f
      ? llama_sampler_init_temp_ext(temp, shape.dynatemp_range, shape.dynatemp_exponent)
      : llama_sampler_init_temp(temp));
  llama_sampler_chain_add(sampler, llama_sampler_init_dist(seed));

  return sampler;
}

// Mirrors llamadart-native's reasoning-budget sampler: the grammar pauses
// while a reasoning block is open or its end is being forced, unless the
// request keeps it applied (pause_grammar_while_reasoning there).
bool grammar_is_active() {
  if (g_active_grammar == nullptr) {
    return false;
  }
  if (g_active_reasoning_budget == nullptr ||
      !g_active_grammar_pauses_while_reasoning) {
    return true;
  }
  const common_reasoning_budget_state state =
      common_reasoning_budget_get_state(active_reasoning_budget_child());
  return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
}

bool grammar_accepts_token(const llama_token token) {
  llama_token_data single_token = {token, 1.0f, 0.0f};
  llama_token_data_array single_token_array = {&single_token, 1, -1, false};
  llama_sampler_apply(g_active_grammar, &single_token_array);
  return single_token_array.data[0].logit != -INFINITY;
}

bool accept_generation_grammar(const llama_token token) {
  if (!g_active_grammar_lazy) {
    llama_sampler_accept(g_active_grammar, token);
    return true;
  }
  std::string grammar_error;
  if (!llamadart_webgpu_grammar_sampler_accept(g_active_grammar, token, &grammar_error)) {
    set_error("The lazy grammar rejected the text that triggered it: " + grammar_error);
    return false;
  }
  return true;
}

bool replay_natural_reasoning_end(const common_reasoning_budget_state previous_state) {
  if (previous_state != REASONING_BUDGET_COUNTING &&
      previous_state != REASONING_BUDGET_WAITING_UTF8) {
    return true;
  }
  const llama_sampler * child = active_reasoning_budget_child();
  if (common_reasoning_budget_get_state(child) != REASONING_BUDGET_DONE) {
    return true;
  }
  const llama_tokens * matched = common_reasoning_budget_get_end_match(child);
  if (matched == nullptr || *matched != g_active_grammar_replay_end) {
    return true;
  }
  for (const llama_token token : *matched) {
    if (!g_active_grammar_lazy && !grammar_accepts_token(token)) {
      set_error("The paused grammar rejected the thinking budget's natural end");
      return false;
    }
    if (!accept_generation_grammar(token)) {
      return false;
    }
  }
  return true;
}

// Fills cur_p from the logits of batch_index (-1: the last output) and runs
// the samplers over it. Returns false after set_error() when the logits are
// missing or nothing is selected.
bool apply_generation_samplers(
    const bool grammar_first,
    llama_token_data_array & cur_p,
    const int32_t batch_index) {
  const float * logits = llama_get_logits_ith(g_state.ctx, batch_index);
  if (logits == nullptr) {
    set_error("Failed to read logits for sampling");
    return false;
  }

  const int32_t n_vocab = llama_vocab_n_tokens(g_state.vocab);
  g_sampler_candidates.resize(static_cast<size_t>(n_vocab));
  for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
    g_sampler_candidates[token_id] =
        llama_token_data{token_id, logits[token_id], 0.0f};
  }
  cur_p = {
      g_sampler_candidates.data(),
      g_sampler_candidates.size(),
      -1,
      false,
  };

  if (grammar_first) {
    llama_sampler_apply(g_active_grammar, &cur_p);
  }
  llama_sampler_apply(g_active_sampler, &cur_p);

  if (cur_p.selected < 0 ||
      cur_p.selected >= static_cast<int64_t>(cur_p.size)) {
    set_error("Sampler selected no token");
    return false;
  }
  return true;
}

// Mirrors llama.cpp common_sampler_sample(): sample with the chain alone,
// check the pick against the grammar, and on rejection resample with the
// grammar applied before truncation. Running the grammar after top-k/top-p
// can leave only rejected tokens, and llama_grammar_accept on a rejected
// token aborts the Wasm core. Returns LLAMA_TOKEN_NULL after set_error().
llama_token sample_next_token(const int32_t batch_index = -1) {
  const bool use_grammar = grammar_is_active();
  llama_token_data_array cur_p = {};
  // A discarded pick would also update Mirostat's running surprise estimate.
  const bool grammar_first = use_grammar && g_active_mirostat;
  if (!apply_generation_samplers(grammar_first, cur_p, batch_index)) {
    return LLAMA_TOKEN_NULL;
  }
  if (g_active_ignore_eos && !std::isfinite(cur_p.data[cur_p.selected].logit)) {
    set_error("No finite candidate remains with ignoreEos");
    return LLAMA_TOKEN_NULL;
  }
  llama_token token = cur_p.data[cur_p.selected].id;

  const bool resample = use_grammar && !grammar_first && !grammar_accepts_token(token);
  if (resample) {
    if (!apply_generation_samplers(true, cur_p, batch_index)) {
      return LLAMA_TOKEN_NULL;
    }
    token = cur_p.data[cur_p.selected].id;
  }
  // Accepting a rejected token would abort the Wasm core.
  if ((grammar_first || resample) &&
      (cur_p.data[cur_p.selected].logit == -INFINITY || !grammar_accepts_token(token))) {
    set_error("Grammar rejected every candidate token");
    return LLAMA_TOKEN_NULL;
  }
  if (g_active_custom_penalties && !std::isfinite(cur_p.data[cur_p.selected].logit)) {
    set_error("No finite candidate remains with the configured sampler controls");
    return LLAMA_TOKEN_NULL;
  }

  if (use_grammar && !accept_generation_grammar(token)) {
    return LLAMA_TOKEN_NULL;
  }
  const bool may_replay = !use_grammar && !g_active_grammar_replay_end.empty();
  const auto previous_state = may_replay
      ? common_reasoning_budget_get_state(active_reasoning_budget_child())
      : REASONING_BUDGET_IDLE;
  llama_sampler_accept(g_active_sampler, token);
  if (may_replay && !replay_natural_reasoning_end(previous_state)) {
    return LLAMA_TOKEN_NULL;
  }
  return token;
}

// Converts lazy grammar triggers into the patterns and tokens
// llama_sampler_init_grammar_lazy_patterns takes, as llama.cpp's
// common_sampler_init does. Returns false with error_out set for a trigger
// llama.cpp would assert on or never fire.
bool lazy_grammar_triggers(
    const std::vector<common_grammar_trigger> & triggers,
    std::vector<std::string> & patterns,
    std::vector<llama_token> & tokens,
    std::string & error_out) {
  if (triggers.empty()) {
    error_out = "a lazy grammar needs at least one trigger";
    return false;
  }
  const int32_t n_vocab = llama_vocab_n_tokens(g_state.vocab);
  for (const common_grammar_trigger & trigger : triggers) {
    switch (trigger.type) {
      case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
        patterns.push_back(regex_escape(trigger.value));
        break;
      case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
        patterns.push_back(trigger.value);
        break;
      case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL: {
        const std::string & pattern = trigger.value;
        std::string anchored = "^$";
        if (!pattern.empty()) {
          anchored = (pattern.front() != '^' ? "^" : "") + pattern +
              (pattern.back() != '$' ? "$" : "");
        }
        patterns.push_back(anchored);
        break;
      }
      case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
        if (trigger.token < 0 || trigger.token >= n_vocab) {
          error_out = "grammar trigger token " + std::to_string(trigger.token) +
              " is outside the vocabulary of " + std::to_string(n_vocab) +
              " tokens";
          return false;
        }
        tokens.push_back(trigger.token);
        break;
    }
  }
  return true;
}

// Decodes prompt_tokens into sequence 0, keeping the longest prefix shared
// with the previous prompt when reuse_prefix is true. At least one token is
// decoded, so the last position always has logits. Sets *reused_tokens, when
// given, to the number of leading tokens kept rather than decoded. Returns
// false after decode_tokens() records the error.
bool evaluate_prompt_tokens(
    const std::vector<llama_token> & prompt_tokens,
    const bool reuse_prefix,
    size_t * reused_tokens = nullptr) {
  size_t prefix = 0;
  if (reuse_prefix) {
    const size_t max_prefix =
        std::min(g_cached_prompt_tokens.size(), prompt_tokens.size());
    while (prefix < max_prefix &&
           g_cached_prompt_tokens[prefix] == prompt_tokens[prefix]) {
      prefix++;
    }
  }

  if (prefix == prompt_tokens.size() && prefix > 0) {
    prefix--;
  }

  if (prefix == 0) {
    llama_memory_clear(llama_get_memory(g_state.ctx), false);
  } else {
    const bool removed = llama_memory_seq_rm(
        llama_get_memory(g_state.ctx),
        0,
        static_cast<llama_pos>(prefix),
        -1);
    if (!removed) {
      prefix = 0;
      llama_memory_clear(llama_get_memory(g_state.ctx), false);
    }
  }

  if (prefix < prompt_tokens.size()) {
    std::vector<llama_token> eval_tokens(
        prompt_tokens.begin() + prefix,
        prompt_tokens.end());
    if (!decode_tokens(eval_tokens)) {
      g_cached_prompt_tokens.clear();
      return false;
    }
  }

  g_cached_prompt_tokens = prompt_tokens;
  if (reused_tokens != nullptr) {
    *reused_tokens = prefix;
  }
  return true;
}

// Tokenized reasoning-budget tags, as llamadart-native's
// llama_dart_sampler_init_reasoning_budget tokenizes them.
struct reasoning_budget_config {
  int32_t max_tokens = 0;
  llama_tokens start_tokens;
  std::vector<llama_tokens> end_tokens;
  llama_tokens forced_tokens;
};

struct reasoning_budget_ends {
  std::vector<std::string> tags;
  int32_t grammar_replay_index = -1;
};

bool parse_reasoning_budget_ends(
    const char * tags_json,
    const int32_t grammar_replay_index,
    reasoning_budget_ends & ends) {
  using json = nlohmann::json;
  // Reject nested values without building a recursively owned value tree.
  bool nested = false;
  const auto flat_array = [&nested](int depth, json::parse_event_t event, json &) {
    if (depth > 0 && (event == json::parse_event_t::array_start ||
                      event == json::parse_event_t::object_start)) {
      nested = true;
    }
    return !nested;
  };
  const auto parsed = tags_json == nullptr ? json() : json::parse(tags_json, flat_array, false);
  if (nested || !parsed.is_array() || parsed.empty()) {
    set_error("thinking budget natural end tags must be a non-empty JSON array of strings");
    return false;
  }
  if (grammar_replay_index < -1 ||
      (grammar_replay_index >= 0 && static_cast<size_t>(grammar_replay_index) >= parsed.size())) {
    set_error("thinking budget grammar replay index must be -1 or an index into the natural end tags");
    return false;
  }
  for (const auto & value : parsed) {
    if (!value.is_string()) {
      set_error("thinking budget natural end tags must be strings");
      return false;
    }
    const auto & tag = value.get_ref<const std::string &>();
    if (tag.find_first_not_of(" \t\r\n\v\f") == std::string::npos ||
        tag.find('\0') != std::string::npos) {
      set_error("thinking budget natural end tags must be non-empty strings without NUL bytes");
      return false;
    }
    ends.tags.push_back(tag);
  }
  ends.grammar_replay_index = grammar_replay_index;
  return true;
}

// Returns false after set_error() when a tag is empty or yields no tokens.
bool resolve_reasoning_budget(
    const int32_t max_tokens,
    const char * start_tag,
    const char * end_tag,
    const char * forced_message,
    const reasoning_budget_ends & natural_ends,
    reasoning_budget_config & out) {
  if (max_tokens < 0) {
    set_error("thinking budget max_tokens must be non-negative");
    return false;
  }
  if (end_tag == nullptr || start_tag[0] == '\0' || end_tag[0] == '\0') {
    set_error("thinking budget start and end tags must be non-empty");
    return false;
  }
  out.max_tokens = max_tokens;
  out.start_tokens = common_tokenize(g_state.vocab, start_tag, false, true);
  const auto tokenize_end = [&](const std::string & tag) {
    out.end_tokens.push_back(common_tokenize(g_state.vocab, tag, false, true));
  };
  if (natural_ends.tags.empty()) {
    tokenize_end(end_tag);
  } else {
    for (const auto & tag : natural_ends.tags) {
      tokenize_end(tag);
    }
  }
  std::string forced_text = forced_message == nullptr ? "" : forced_message;
  forced_text += end_tag;
  out.forced_tokens = common_tokenize(g_state.vocab, forced_text, false, true);
  if (out.start_tokens.empty() || out.forced_tokens.empty() ||
      std::any_of(out.end_tokens.begin(), out.end_tokens.end(),
                  [](const llama_tokens & end) { return end.empty(); })) {
    set_error("thinking budget tags produce no tokens for this vocabulary");
    return false;
  }
  return true;
}

bool token_sequence_at(
    const std::vector<llama_token> & tokens,
    const size_t start,
    const llama_tokens & sequence) {
  return sequence.size() <= tokens.size() - start &&
      std::equal(sequence.begin(), sequence.end(), tokens.begin() + start);
}

// A prompt that ends inside an opened reasoning block starts the budget
// counting, as llamadart-native derives it.
common_reasoning_budget_state reasoning_budget_initial_state(
    const reasoning_budget_config & config,
    const std::vector<llama_token> & prompt_tokens) {
  common_reasoning_budget_state state = REASONING_BUDGET_IDLE;
  for (size_t index = 0; index < prompt_tokens.size();) {
    if (token_sequence_at(prompt_tokens, index, config.start_tokens)) {
      state = REASONING_BUDGET_COUNTING;
      index += config.start_tokens.size();
      continue;
    }
    const auto end = std::find_if(
        config.end_tokens.begin(), config.end_tokens.end(),
        [&](const llama_tokens & tokens) { return token_sequence_at(prompt_tokens, index, tokens); });
    if (end != config.end_tokens.end()) {
      state = REASONING_BUDGET_IDLE;
      index += end->size();
    } else {
      index++;
    }
  }
  return state;
}

bool validate_sampling_shape(const sampling_shape & shape, float temp, bool has_mask) {
  if (!(shape.typical_p > 0.0f && shape.typical_p <= 1.0f)) {
    set_error("typicalP must be greater than 0 and at most 1");
  } else if (shape.top_n_sigma != -1.0f &&
             !(std::isfinite(shape.top_n_sigma) && shape.top_n_sigma > 0.0f)) {
    set_error("topNSigma must be -1 or positive and finite");
  } else if (!(shape.xtc_probability >= 0.0f && shape.xtc_probability <= 1.0f) ||
             !(shape.xtc_threshold > 0.0f && shape.xtc_threshold <= 0.5f) ||
             (shape.xtc_probability == 0.0f && shape.xtc_threshold != 0.1f)) {
    set_error("Invalid xtcProbability or xtcThreshold");
  } else if (!(std::isfinite(shape.dynatemp_range) && shape.dynatemp_range >= 0.0f) ||
             !(std::isfinite(shape.dynatemp_exponent) && shape.dynatemp_exponent > 0.0f) ||
             (shape.dynatemp_range == 0.0f && shape.dynatemp_exponent != 1.0f)) {
    set_error("Invalid dynatempRange or dynatempExponent");
  } else if (shape.dynatemp_range > 0.0f &&
             !(temp <= 1e6f && temp - shape.dynatemp_range >= 0.01f)) {
    set_error("dynatempRange requires temp at most 1000000 and temp minus dynatempRange at least 0.01");
  } else if (shape.dynatemp_range > 0.0f && has_mask) {
    set_error("dynatempRange cannot be combined with a nonempty grammar, thinkingBudget, ignoreEos, or a logitBias token ban");
  } else {
    return true;
  }
  return false;
}

bool validate_sampler_controls(
    sampler_controls & controls, const sampling_shape & shape, float temp,
    float repeat_penalty, float presence_penalty, bool has_grammar, bool has_budget,
    bool ignore_eos, bool & bans_tokens, std::vector<std::string> & dry_breakers) {
  const auto & s = controls;
  if (s.mirostat < 0 || s.mirostat > 2 ||
      !(std::isfinite(s.mirostat_tau) && s.mirostat_tau > 0.0f) ||
      !(std::isfinite(s.mirostat_eta) && s.mirostat_eta > 0.0f) ||
      (s.mirostat == 0 && (s.mirostat_tau != 5.0f || s.mirostat_eta != 0.1f))) {
    set_error("Invalid mirostat, mirostatTau or mirostatEta");
    return false;
  }
  if (s.mirostat != 0 && !(temp > 0.0f && shape.typical_p == 1.0f &&
                           shape.top_n_sigma == -1.0f && shape.xtc_probability == 0.0f &&
                           shape.dynatemp_range == 0.0f)) {
    set_error("mirostat requires positive temp and replaces typicalP, topNSigma, XTC, and dynatemp");
    return false;
  }
  if (s.mirostat == 0 && s.dry_multiplier == 0.0f && s.logit_bias.empty()) {
    return true;
  }
  // Bound float32 logit arithmetic when custom controls can mask candidates.
  if (!std::isfinite(temp) || (temp > 0.0f && !(temp >= 1e-6f && temp <= 1e6f)) ||
      !(repeat_penalty >= 0.001f && repeat_penalty <= 100.0f) ||
      std::abs(presence_penalty) > 100.0f) {
    set_error("Invalid temp, penalty or presencePenalty for sampler controls");
    return false;
  }

  const int32_t vocab_size = llama_vocab_n_tokens(g_state.vocab);
  int32_t masked = 0;
  for (const auto & [token, value] : s.logit_bias) {
    if (token < 0 || token >= vocab_size || (value != -INFINITY && !(value >= -10000.0f && value <= 10000.0f))) {
      set_error("logitBias requires a token ID in the loaded vocabulary and a bias from -10000 to 10000 or negative infinity");
      return false;
    }
    if (value == -INFINITY) ++masked;
  }
  bans_tokens = masked > 0;
  if (bans_tokens && (has_grammar || has_budget)) {
    set_error("logitBias cannot ban tokens with a nonempty grammar or thinkingBudget");
    return false;
  }
  if (ignore_eos) {
    for (llama_token token = 0; token < vocab_size; ++token) {
      if (!llama_vocab_is_eog(g_state.vocab, token)) continue;
      const auto it = s.logit_bias.find(token);
      if (it == s.logit_bias.end() || it->second != -INFINITY) ++masked;
    }
  }
  if (masked == vocab_size) {
    set_error("logitBias and runtime suppression leave no token to sample");
    return false;
  }
  if (s.dry_multiplier == 0.0f) {
    return true;
  }
  controls.dry_penalty_last_n = std::min(s.dry_penalty_last_n, static_cast<int32_t>(g_state.n_ctx));
  if (!(s.dry_multiplier > 0.0f && s.dry_multiplier <= 100.0f &&
        s.dry_base >= 1.0f && s.dry_base <= 100.0f) ||
      s.dry_allowed_length < 0 || s.dry_allowed_length >= s.dry_penalty_last_n) {
    set_error("Invalid DRY settings: dryAllowedLength must be smaller than the effective dryPenaltyLastN window");
    return false;
  }
  const auto parsed = nlohmann::json::parse(s.dry_breakers_json, nullptr, false);
  if (!parsed.is_array() || parsed.size() > 64) {
    set_error("drySequenceBreakers requires an array of at most 64 strings");
    return false;
  }
  for (const auto & item : parsed) {
    const auto * breaker = item.get_ptr<const std::string *>();
    if (breaker == nullptr || breaker->empty() || breaker->size() > 40 || breaker->find('\0') != std::string::npos) {
      set_error("drySequenceBreakers requires nonempty strings of at most 40 UTF-8 bytes without NUL");
      return false;
    }
    dry_breakers.push_back(*breaker);
  }
  if (has_grammar || has_budget || masked > 0) {
    const int32_t remaining = has_grammar || has_budget ? 1 : vocab_size - masked;
    const int32_t pairs = remaining / 2;
    // As in native llamadart, each distinct continuation needs its own shift;
    // every second match must start at least one repeat length further back.
    const int32_t max_repeat = std::min(s.dry_penalty_last_n - remaining,
        (s.dry_penalty_last_n - pairs - remaining % 2) / (pairs + 1));
    const int32_t exponent = max_repeat - s.dry_allowed_length;
    if (exponent >= 0) {
      const double penalty = s.dry_multiplier * std::pow(static_cast<double>(s.dry_base), exponent);
      const double scale = temp > 0.0f ? std::min(temp, 1.0f) : 1.0f;
      if (2 * penalty / scale > std::numeric_limits<float>::max()) {
        set_error("dryMultiplier can leave no finite candidate with grammar, thinkingBudget or token bans");
        return false;
      }
    }
  }
  return true;
}

int32_t begin_generation_impl(
    const char * prompt,
    const int32_t prompt_length,
    float temp,
    int32_t top_k,
    float top_p,
    float repeat_penalty,
    const char * grammar,
    uint32_t seed,
    const float min_p,
    const float presence_penalty,
    const int32_t thinking_budget_tokens,
    const char * thinking_start_tag,
    const char * thinking_end_tag,
    const char * thinking_forced_message,
    const int32_t prompt_penalty_mode,
    const char * natural_end_tags_json = nullptr,
    const int32_t grammar_replay_end_index = -1,
    const bool multi_end = false) {
  // Defence in depth behind the bridge's single-writer queue: reject before
  // touching any shared state, so a stray second begin cannot destroy the
  // in-flight generation's output, sampler, or g_last_error. The caller maps
  // -7 to a fixed message instead of reading g_last_error.
  // The speculative request belongs to this call, even a rejected one.
  const speculative_request speculative = std::move(g_next_speculative);
  g_next_speculative = speculative_request();
  const grammar_request grammar_options = std::move(g_next_grammar);
  g_next_grammar = grammar_request();
  const bool ignore_eos = g_next_ignore_eos;
  g_next_ignore_eos = false;
  const int32_t top_logprobs = g_next_top_logprobs;
  g_next_top_logprobs = -1;
  auto controls = std::move(g_next_sampler_controls);
  g_next_sampler_controls = {};
  const sampling_shape shape = g_next_sampling_shape;
  g_next_sampling_shape = {};
  if (g_generation_active) {
    return -7;
  }

  clear_error();
  g_last_output.clear();
  g_last_token_logprobs_json.clear();
  g_last_piece.clear();
  g_usage_prompt_tokens = 0;
  g_usage_cached_prompt_tokens = 0;
  g_usage_completion_tokens = 0;
  g_speculative_usage = speculative_usage();

  if (!ensure_loaded()) {
    return -1;
  }
  if (!ensure_autoregressive_model("Text generation")) {
    return -8;
  }

  if (top_logprobs < -1 || top_logprobs > 20) {
    set_error("topLogprobs must be an integer from 0 to 20");
    return -2;
  }
  if (top_logprobs >= 0 && speculative.active) {
    set_error("topLogprobs cannot be combined with speculativeDecoding");
    return -2;
  }

  if (g_tts_active) {
    set_error("Text-to-speech synthesis is active");
    return -6;
  }

  std::string prompt_text;
  if (!text_from_bytes(prompt, prompt_length, "Prompt", prompt_text)) {
    return -2;
  }

  if (temp < 0.0f) {
    temp = 0.0f;
  }

  if (top_k < 0) {
    top_k = 0;
  }

  if (top_p <= 0.0f || top_p > 1.0f) {
    top_p = 1.0f;
  }

  if (repeat_penalty <= 0.0f) {
    repeat_penalty = 1.0f;
  }

  if (!std::isfinite(min_p) || min_p < 0.0f || min_p > 1.0f) {
    set_error("min_p must be a finite number from 0 to 1");
    return -2;
  }

  if (!std::isfinite(presence_penalty)) {
    set_error("presence_penalty must be a finite number");
    return -2;
  }

  // 0 preserves the historical default; 1 opts out; 2 explicitly counts a
  // text prompt with an attached grammar. Keep the existing export ABI.
  if (prompt_penalty_mode < 0 || prompt_penalty_mode > 2 ||
      (prompt_penalty_mode == 2 &&
       (grammar == nullptr || !g_pending_media.empty()))) {
    set_error("Invalid prompt penalty mode or non-text grammar opt-in");
    return -2;
  }

  if (ignore_eos && grammar != nullptr && grammar[0] != '\0') {
    set_error("ignoreEos cannot be combined with a nonempty grammar");
    return -2;
  }

  const bool has_reasoning_budget = thinking_start_tag != nullptr;
  const bool has_grammar = grammar != nullptr && grammar[0] != '\0';
  bool bans_tokens = false;
  std::vector<std::string> dry_breaker_storage;
  if (!validate_sampler_controls(controls, shape, temp, repeat_penalty, presence_penalty,
          has_grammar, has_reasoning_budget, ignore_eos, bans_tokens, dry_breaker_storage) ||
      !validate_sampling_shape(shape, temp,
          ignore_eos || has_reasoning_budget || has_grammar || bans_tokens)) {
    return -2;
  }
  reasoning_budget_ends natural_ends;
  if (multi_end) {
    if (!has_reasoning_budget) {
      set_error("thinking budget start and end tags must be non-empty");
      return -2;
    }
    if (!parse_reasoning_budget_ends(natural_end_tags_json, grammar_replay_end_index, natural_ends)) {
      return -2;
    }
  }
  reasoning_budget_config reasoning_budget;
  if (has_reasoning_budget) {
    if (!g_pending_media.empty()) {
      set_error("thinking budget supports text-only prompts");
      return -2;
    }
    if (!resolve_reasoning_budget(
            thinking_budget_tokens,
            thinking_start_tag,
            thinking_end_tag,
            thinking_forced_message,
            natural_ends,
            reasoning_budget)) {
      return -2;
    }
  }

  if (speculative.active &&
      !validate_speculative_request(
          speculative,
          grammar != nullptr && grammar[0] != '\0',
          has_reasoning_budget)) {
    return -2;
  }

  end_generation_state();

  // Parse the grammar before the prompt touches the KV cache, so an invalid
  // grammar rejects without side effects.
  llama_sampler_ptr grammar_sampler;
  if (grammar != nullptr && grammar[0] != '\0') {
    std::string grammar_error;
    std::vector<std::string> trigger_patterns;
    std::vector<llama_token> trigger_tokens;
    if (grammar_options.lazy &&
        !lazy_grammar_triggers(
            grammar_options.triggers,
            trigger_patterns,
            trigger_tokens,
            grammar_error)) {
      set_error(
          "Failed to initialize sampler chain (invalid grammar): " +
          grammar_error);
      return -5;
    }
    std::vector<const char *> trigger_pattern_ptrs;
    for (const std::string & pattern : trigger_patterns) {
      trigger_pattern_ptrs.push_back(pattern.c_str());
    }
    grammar_sampler.reset(llamadart_webgpu_grammar_sampler_init(
        g_state.vocab,
        grammar,
        grammar_options.root.c_str(),
        grammar_options.lazy,
        trigger_pattern_ptrs.data(),
        trigger_pattern_ptrs.size(),
        trigger_tokens.data(),
        trigger_tokens.size(),
        &grammar_error));
    if (!grammar_sampler) {
      set_error(
          "Failed to initialize sampler chain (invalid grammar): " +
          grammar_error);
      return -5;
    }
  }

  llama_sampler_ptr dry_sampler;
  if (controls.dry_multiplier > 0.0f) {
    std::vector<const char *> dry_breakers;
    dry_breakers.reserve(dry_breaker_storage.size());
    for (const auto & breaker : dry_breaker_storage) {
      dry_breakers.push_back(breaker.c_str());
    }
    dry_sampler.reset(llamadart_webgpu_dry_sampler_init(
        g_state.vocab, controls.dry_multiplier, controls.dry_base, controls.dry_allowed_length,
        controls.dry_penalty_last_n, dry_breakers.data(), dry_breakers.size()));
    if (!dry_sampler) {
      set_error("Failed to initialize DRY sampler: the model vocabulary cannot tokenize a drySequenceBreakers entry");
      return -5;
    }
  }

  g_cancel_requested = false;
  g_generation_has_qwen3_asr_audio =
      g_model_is_qwen3_asr &&
      g_state.mm_ctx != nullptr &&
      mtmd_support_audio(g_state.mm_ctx) &&
      !mtmd_support_vision(g_state.mm_ctx) &&
      !g_pending_media.empty();

  llama_sampler_ptr reasoning_budget_sampler;
  llama_tokens grammar_replay_end;
  std::vector<llama_token> penalty_prompt_tokens;
  if (!g_pending_media.empty()) {
    llama_memory_clear(llama_get_memory(g_state.ctx), false);
    g_cached_prompt_tokens.clear();

    llama_pos n_past = 0;
    if (!decode_multimodal_prompt(prompt_text, &n_past)) {
      return -3;
    }
    g_usage_prompt_tokens = static_cast<int32_t>(n_past);
  } else if (speculative.active) {
    // As native llamadart does, speculative generation evaluates the whole
    // prompt, so every draft state sees it.
    llama_memory_clear(llama_get_memory(g_state.ctx), false);
    g_cached_prompt_tokens.clear();

    std::vector<llama_token> prompt_tokens;
    if (!tokenize_text(prompt_text, true, prompt_tokens)) {
      return -3;
    }
    if (prompt_tokens.empty()) {
      set_error("Prompt produced no tokens");
      return -3;
    }
    if (!begin_speculative_session(speculative)) {
      return -5;
    }
    if (!evaluate_speculative_prompt(prompt_tokens)) {
      free_speculative_session();
      return -4;
    }
    g_cached_prompt_tokens = prompt_tokens;
    g_usage_prompt_tokens = static_cast<int32_t>(prompt_tokens.size());
    g_speculative_usage.ran = true;
    penalty_prompt_tokens = std::move(prompt_tokens);
  } else {
    std::vector<llama_token> prompt_tokens;
    if (!tokenize_text(prompt_text, true, prompt_tokens)) {
      return -3;
    }

    size_t reused_tokens = 0;
    if (!evaluate_prompt_tokens(prompt_tokens, true, &reused_tokens)) {
      return -4;
    }
    g_usage_prompt_tokens = static_cast<int32_t>(prompt_tokens.size());
    g_usage_cached_prompt_tokens = static_cast<int32_t>(reused_tokens);

    if (has_reasoning_budget) {
      const auto initial_state = reasoning_budget_initial_state(reasoning_budget, prompt_tokens);
      if (multi_end) {
        if (grammar_sampler && grammar_options.pause_while_reasoning &&
            natural_ends.grammar_replay_index >= 0) {
          grammar_replay_end = reasoning_budget.end_tokens[natural_ends.grammar_replay_index];
        }
        auto budget = std::make_unique<multi_end_reasoning_budget>(multi_end_reasoning_budget{
            g_state.vocab, std::move(reasoning_budget.start_tokens),
            std::move(reasoning_budget.end_tokens), std::move(reasoning_budget.forced_tokens),
            reasoning_budget.max_tokens, nullptr});
        budget->set_natural_child(initial_state);
        reasoning_budget_sampler.reset(llama_sampler_init(&multi_end_reasoning_budget_interface, budget.release()));
      } else {
        reasoning_budget_sampler.reset(common_reasoning_budget_init(
            g_state.vocab,
            {reasoning_budget.start_tokens},
            reasoning_budget.end_tokens,
            reasoning_budget.forced_tokens,
            reasoning_budget.max_tokens,
            initial_state));
      }
      if (!reasoning_budget_sampler) {
        set_error("Failed to initialize the thinking budget sampler");
        return -5;
      }
    }
    penalty_prompt_tokens = std::move(prompt_tokens);
  }

  // Only mode 2 opts a grammar into prompt penalties. Seeding only the
  // history samplers keeps prompt triggers from activating the grammar.
  if ((grammar != nullptr && prompt_penalty_mode != 2) ||
      prompt_penalty_mode == 1) {
    penalty_prompt_tokens.clear();
  }

  llama_sampler * reasoning_budget_ptr = reasoning_budget_sampler.get();
  g_active_sampler = create_sampler(
      temp,
      top_k,
      top_p,
      min_p,
      repeat_penalty,
      presence_penalty,
      seed,
      ignore_eos,
      shape,
      reasoning_budget_sampler.release(),
      penalty_prompt_tokens,
      controls,
      std::move(dry_sampler));
  if (g_active_sampler == nullptr) {
    free_speculative_session();
    set_error("Failed to initialize sampler chain");
    return -5;
  }

  g_active_reasoning_budget = reasoning_budget_ptr;
  g_active_grammar_replay_end = std::move(grammar_replay_end);
  g_active_grammar = grammar_sampler.release();
  g_active_grammar_lazy = g_active_grammar != nullptr && grammar_options.lazy;
  g_active_grammar_pauses_while_reasoning = grammar_options.pause_while_reasoning;
  g_active_ignore_eos = ignore_eos;
  g_active_top_logprobs = top_logprobs;
  g_active_mirostat = controls.mirostat != 0;
  g_active_custom_penalties = controls.dry_multiplier > 0.0f || !controls.logit_bias.empty();
  g_generation_active = true;
  return 0;
}

// Decodes [id_last, draft...] at the end of the target memory and returns the
// target's picks, as llama.cpp's common_sampler_sample_and_accept_n does: one
// sample per position until a pick differs from the draft, plus one after a
// fully accepted draft. Returns false after set_error(); *rc is the decode
// result when decoding failed.
bool verify_speculative_draft(
    std::vector<llama_token> & accepted,
    int32_t * rc) {
  speculative_session & session = *g_speculative;
  const llama_pos n_past = static_cast<llama_pos>(session.history.size());
  llama_webgpu_batch_clear(session.batch);
  llama_webgpu_batch_add(session.batch, session.id_last, n_past, true);
  for (size_t i = 0; i < session.draft.size(); ++i) {
    llama_webgpu_batch_add(
        session.batch,
        session.draft[i],
        n_past + 1 + static_cast<llama_pos>(i),
        true);
  }
  *rc = decode_speculative_batch();
  if (*rc != 0) {
    return false;
  }
  g_speculative_usage.verify_tokens += session.batch.n_tokens;

  accepted.clear();
  for (size_t i = 0; i <= session.draft.size(); ++i) {
    const llama_token token = sample_next_token(static_cast<int32_t>(i));
    if (token == LLAMA_TOKEN_NULL) {
      return false;
    }
    accepted.push_back(token);
    if (i < session.draft.size() && token != session.draft[i]) {
      break;
    }
  }
  return true;
}

// Drops the rejected draft tokens from the target memory. A recurrent target
// without rollback snapshots restores the state saved before verification and
// decodes the accepted tokens again, as native llamadart does. Returns false
// after set_error(); *rc is the decode result when replaying failed.
bool roll_back_speculative_target(
    const std::vector<llama_token> & accepted,
    int32_t * rc) {
  speculative_session & session = *g_speculative;
  const llama_pos n_past = static_cast<llama_pos>(session.history.size());
  const llama_pos keep = n_past + static_cast<llama_pos>(accepted.size());
  llama_memory_t memory = llama_get_memory(g_state.ctx);
  if (llama_memory_seq_rm(memory, 0, keep, -1)) {
    return true;
  }
  if (!session.needs_checkpoint || session.checkpoint.empty()) {
    set_error(
        "Speculative decoding could not roll back the target memory; reload "
        "the model with speculativeRollbackTokenMax of at least the draft "
        "length");
    return false;
  }
  const size_t restored = llama_state_seq_set_data_ext(
      g_state.ctx,
      session.checkpoint.data(),
      session.checkpoint.size(),
      0,
      LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
  if (restored != session.checkpoint.size() ||
      !llama_memory_seq_rm(memory, 0, n_past, -1)) {
    set_error("Speculative decoding could not restore the target state");
    return false;
  }

  llama_webgpu_batch_clear(session.batch);
  llama_webgpu_batch_add(session.batch, session.id_last, n_past, false);
  for (size_t i = 0; i + 1 < accepted.size(); ++i) {
    llama_webgpu_batch_add(
        session.batch,
        accepted[i],
        n_past + 1 + static_cast<llama_pos>(i),
        false);
  }
  *rc = decode_speculative_batch();
  if (*rc != 0) {
    return false;
  }
  g_speculative_usage.replay_tokens += session.batch.n_tokens;
  return true;
}

// Samples at least one token into the session output: the first token after
// the prompt, or id_last decoded with a verified draft. Returns 1, 0 when the
// generation was cancelled, or a negative code after set_error().
int32_t speculative_step() {
  speculative_session & session = *g_speculative;
  const auto decode_failure = [](const int32_t rc) -> int32_t {
    if (rc == -100) {
      return -4;
    }
    if (g_cancel_requested) {
      return 0;
    }
    set_error("llama_decode failed while generating tokens");
    return -4;
  };

  if (session.id_last == LLAMA_TOKEN_NULL) {
    const llama_token token = sample_next_token();
    if (token == LLAMA_TOKEN_NULL) {
      return -3;
    }
    session.id_last = token;
    session.output.push_back(token);
    return 1;
  }

  const int32_t n_past = static_cast<int32_t>(session.history.size());
  int32_t n_draft_max = std::min(
      session.draft_max,
      std::min(
          static_cast<int32_t>(g_state.n_ctx) - n_past - 2,
          session.batch_capacity - 1));
  const int32_t n_rs_seq = static_cast<int32_t>(llama_n_rs_seq(g_state.ctx));
  if (n_rs_seq > 0) {
    n_draft_max = std::min(n_draft_max, n_rs_seq);
  }
  if (session.max_tokens > 0) {
    n_draft_max = std::min(
        n_draft_max,
        session.max_tokens - static_cast<int32_t>(session.output.size()) - 1);
  }

  session.draft.clear();
  if (n_draft_max > 0) {
    g_speculative_usage.draft_attempts++;
    common_speculative_get_draft_params(session.spec, 0) = {
        /* .drafting = */ true,
        /* .n_max    = */ n_draft_max,
        /* .pos0     = */ n_past,
        /* .id_last  = */ session.id_last,
        /* .prompt   = */ &session.history,
        /* .result   = */ &session.draft,
    };
    common_speculative_draft(session.spec);
    if (session.ctx_dft != nullptr &&
        !llama_memory_seq_rm(llama_get_memory(session.ctx_dft), 0, n_past, -1)) {
      set_error("Speculative decoding could not roll back the draft context");
      return -4;
    }
    // A draft vocabulary may be larger than the target's.
    const int32_t n_vocab = llama_vocab_n_tokens(g_state.vocab);
    for (size_t i = 0; i < session.draft.size(); ++i) {
      if (session.draft[i] < 0 || session.draft[i] >= n_vocab) {
        session.draft.resize(i);
        break;
      }
    }
    g_speculative_usage.draft_tokens +=
        static_cast<int64_t>(session.draft.size());
  }

  if (session.draft.empty()) {
    llama_webgpu_batch_clear(session.batch);
    llama_webgpu_batch_add(session.batch, session.id_last, n_past, true);
    const int32_t rc = decode_speculative_batch();
    if (rc != 0) {
      return decode_failure(rc);
    }
    session.history.push_back(session.id_last);
    const llama_token token = sample_next_token();
    if (token == LLAMA_TOKEN_NULL) {
      return -3;
    }
    session.id_last = token;
    session.output.push_back(token);
    return 1;
  }

  if (session.needs_checkpoint) {
    llama_synchronize(g_state.ctx);
    session.checkpoint.resize(llama_state_seq_get_size_ext(
        g_state.ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    const size_t written = llama_state_seq_get_data_ext(
        g_state.ctx,
        session.checkpoint.data(),
        session.checkpoint.size(),
        0,
        LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (written != session.checkpoint.size()) {
      set_error("Speculative decoding could not save the target state");
      return -4;
    }
  }

  std::vector<llama_token> accepted;
  int32_t rc = 0;
  if (!verify_speculative_draft(accepted, &rc)) {
    return rc != 0 ? decode_failure(rc) : -3;
  }
  const size_t n_accepted = accepted.size() - 1;
  if (n_accepted < session.draft.size() &&
      !roll_back_speculative_target(accepted, &rc)) {
    return rc != 0 ? decode_failure(rc) : -4;
  }
  common_speculative_accept(session.spec, 0, static_cast<uint16_t>(n_accepted));
  g_speculative_usage.accepted_draft_tokens += static_cast<int64_t>(n_accepted);

  const llama_pos keep = static_cast<llama_pos>(n_past) +
      static_cast<llama_pos>(accepted.size());
  if (session.ctx_dft != nullptr &&
      !llama_memory_seq_rm(llama_get_memory(session.ctx_dft), 0, keep, -1)) {
    set_error("Speculative decoding could not roll back the draft context");
    return -4;
  }

  session.history.push_back(session.id_last);
  session.history.insert(
      session.history.end(), accepted.begin(), accepted.end() - 1);
  session.id_last = accepted.back();
  session.output.insert(session.output.end(), accepted.begin(), accepted.end());
  return 1;
}

// Returns the session's next sampled token as next_token_impl() does.
int32_t speculative_next_token() {
  speculative_session & session = *g_speculative;
  if (session.output_index == session.output.size()) {
    const int32_t rc = speculative_step();
    if (rc <= 0) {
      end_generation_state();
      return rc;
    }
  }

  const llama_token token = session.output[session.output_index++];
  if (llama_vocab_is_eog(g_state.vocab, token)) {
    end_generation_state();
    return 0;
  }
  g_last_piece = token_to_piece(token, true);
  g_last_output += g_last_piece;
  g_usage_completion_tokens++;
  return 1;
}

bool record_token_logprobs(llama_token token, const std::string & sampled_bytes, int32_t top_k) {
  using namespace llamadart_webgpu_detail;
  const float * logits = llama_get_logits_ith(g_state.ctx, -1);
  if (logits == nullptr) {
    set_error("No logits available for token logprobs");
    return false;
  }
  const int32_t n_vocab = llama_vocab_n_tokens(g_state.vocab);
  const double log_sum = log_sum_exp(logits, n_vocab);
  const ScoredToken sampled{token, sampled_bytes, rank_logit(logits[token]) - log_sum};
  const auto ids = top_token_ids(logits, n_vocab, top_k);
  std::vector<ScoredToken> top;
  top.reserve(ids.size());
  for (const int32_t id : ids) {
    top.push_back({id, token_to_piece(id, true), rank_logit(logits[id]) - log_sum});
  }
  g_last_token_logprobs_json = serialize_token_logprobs_json(sampled, top);
  return true;
}

int32_t next_token_impl() {
  clear_error();
  g_last_token_logprobs_json.clear();

  if (!ensure_loaded()) {
    return -1;
  }

  if (!g_generation_active || g_active_sampler == nullptr) {
    set_error("Generation is not active");
    return -2;
  }

  if (g_cancel_requested) {
    end_generation_state();
    return 0;
  }

  if (g_speculative != nullptr) {
    return speculative_next_token();
  }

  while (true) {
    const bool is_prefix_token =
        g_qwen3_asr_prefix_token_index < g_qwen3_asr_prefix_tokens.size();
    llama_token token = is_prefix_token
        ? g_qwen3_asr_prefix_tokens[g_qwen3_asr_prefix_token_index++]
        : sample_next_token();
    if (token == LLAMA_TOKEN_NULL) {
      // sample_next_token() has already recorded the error.
      end_generation_state();
      return -3;
    }

    if (!is_prefix_token &&
        llama_vocab_is_eog(g_state.vocab, token) &&
        g_last_output.empty() &&
        g_generation_has_qwen3_asr_audio &&
        !g_qwen3_asr_prefix_seed_attempted) {
      // The WASM path can select EOG at the first decoding step for short,
      // clearly decodable speech. Seed Qwen3-ASR's output boundary once and
      // let the model decide whether transcript text follows. The prefix is
      // consumed internally, so silence can still terminate with no output.
      g_qwen3_asr_prefix_seed_attempted = true;
      if (tokenize_text(
              "<asr_text>", false, g_qwen3_asr_prefix_tokens) &&
          !g_qwen3_asr_prefix_tokens.empty()) {
        g_qwen3_asr_prefix_token_index = 0;
        continue;
      }
    }

    if (llama_vocab_is_eog(g_state.vocab, token)) {
      end_generation_state();
      return 0;
    }

    g_last_piece = is_prefix_token ? "" : token_to_piece(token, true);
    if (!is_prefix_token) {
      // Decoding the sampled token replaces the raw logits for this position.
      if (g_active_top_logprobs >= 0 &&
          !record_token_logprobs(token, g_last_piece, g_active_top_logprobs)) {
        end_generation_state();
        return -3;
      }
      g_last_output += g_last_piece;
      g_usage_completion_tokens++;
    }

    llama_token token_for_decode = token;
    const int rc =
        llama_decode(g_state.ctx, llama_batch_get_one(&token_for_decode, 1));
    if (rc != 0) {
      if (g_cancel_requested) {
        end_generation_state();
        return 0;
      }
      set_error("llama_decode failed while generating tokens");
      end_generation_state();
      return -4;
    }

    if (is_prefix_token) {
      // The prefix is internal, not generated output, so like llama.cpp's
      // common_sampler_accept(is_generated=false) it bypasses the grammar.
      llama_sampler_accept(g_active_sampler, token);
    } else {
      return 1;
    }
  }
}
