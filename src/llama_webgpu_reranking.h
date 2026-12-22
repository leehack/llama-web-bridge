#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "llama.h"
#include "llama_webgpu_embedding.h"

namespace llamadart_webgpu_detail {

enum rerank_status : int32_t {
  rerank_invalid = -31,
  rerank_unsupported = -32,
  rerank_context_unavailable = -33,
  rerank_context_failed = -34,
  rerank_overflow = -35,
  rerank_failed = -36,
  rerank_cancelled = -37,
  rerank_gpu_disabled = -38,
  rerank_context_lost = -39,
};

inline bool rerank_classifier_shape(int64_t width, int64_t rows, uint32_t classes) {
  return width > 0 && classes > 0 && rows == classes;
}

inline uint32_t rerank_capacity(llama_context * ctx) {
  return std::min({llama_n_ctx(ctx), llama_n_ctx_seq(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx)});
}

inline std::string rerank_prompt_from_template(std::string_view format,
    std::string_view query, std::string_view document) {
  std::string prompt;
  prompt.reserve(format.size());
  while (!format.empty()) {
    if (format.substr(0, 7) == "{query}") {
      prompt += query;
      format.remove_prefix(7);
    } else if (format.substr(0, 10) == "{document}") {
      prompt += document;
      format.remove_prefix(10);
    } else {
      prompt += format.front();
      format.remove_prefix(1);
    }
  }
  return prompt;
}

inline int rerank_append_tokens(const llama_vocab * vocab, std::string_view text,
    bool parse_special, std::vector<llama_token> & pair) {
  if (text.size() > INT32_MAX) return rerank_failed;
  const int32_t size = static_cast<int32_t>(text.size());
  const int needed = llama_tokenize(vocab, text.data(), size, nullptr, 0, false, parse_special);
  if (needed == 0) return 0;
  if (needed > 0 || needed == INT32_MIN || pair.size() + static_cast<size_t>(-needed) > INT32_MAX) {
    return rerank_failed;
  }
  const size_t offset = pair.size();
  pair.resize(offset + static_cast<size_t>(-needed));
  return llama_tokenize(vocab, text.data(), size, pair.data() + offset, -needed, false, parse_special) == -needed
      ? 0 : rerank_failed;
}

inline int rerank_prepare_pair(const llama_model * model, std::string_view query,
    std::string_view document, std::vector<llama_token> & pair) {
  const auto * vocab = llama_model_get_vocab(model);
  if (const char * format = llama_model_chat_template(model, "rerank")) {
    return rerank_append_tokens(vocab, rerank_prompt_from_template(format, query, document), true, pair);
  }
  const bool add_bos = llama_vocab_get_add_bos(vocab);
  const bool add_eos = llama_vocab_get_add_eos(vocab);
  const bool add_sep = llama_vocab_get_add_sep(vocab);
  const auto bos = llama_vocab_bos(vocab);
  const auto sep = llama_vocab_sep(vocab);
  auto eos = llama_vocab_eos(vocab);
  if (eos == LLAMA_TOKEN_NULL) eos = sep;
  if ((add_bos && bos == LLAMA_TOKEN_NULL) || (add_eos && eos == LLAMA_TOKEN_NULL) ||
      (add_sep && sep == LLAMA_TOKEN_NULL)) return rerank_unsupported;
  if (add_bos) pair.push_back(bos);
  if (const int rc = rerank_append_tokens(vocab, query, false, pair); rc != 0) return rc;
  if (add_eos) pair.push_back(eos);
  if (add_sep) pair.push_back(sep);
  if (const int rc = rerank_append_tokens(vocab, document, false, pair); rc != 0) return rc;
  if (add_eos) pair.push_back(eos);
  return 0;
}

struct rerank_request {
  bool active = false;
  std::string query;
  std::vector<std::vector<llama_token>> pairs;
  std::vector<std::vector<float>> scores;
  size_t overflow_tokens = 0;
  bool overflow = false;
};

inline int rerank_add_pair(rerank_request & request, llama_context * ctx,
    const llama_model * model, std::string_view document) {
  std::vector<llama_token> pair;
  if (const int rc = rerank_prepare_pair(model, request.query, document, pair); rc != 0) return rc;
  if (pair.empty() || pair.size() > rerank_capacity(ctx)) {
    request.overflow = true;
    request.overflow_tokens = pair.size();
    return rerank_overflow;
  }
  const int count = static_cast<int>(pair.size());
  request.pairs.push_back(std::move(pair));
  return count;
}

inline int rerank_pass(rerank_request & request, llama_context * ctx, const llama_model * model) {
  const size_t start = request.scores.size();
  if (start == request.pairs.size()) return 0;
  const size_t capacity = rerank_capacity(ctx);
  const size_t sequences = llama_n_seq_max(ctx);
  size_t end = start;
  size_t tokens = 0;
  for (; end < request.pairs.size() && end - start < sequences; ++end) {
    const auto count = request.pairs[end].size();
    if (count > capacity - tokens) break;
    tokens += count;
  }
  if (end == start || tokens > INT32_MAX) return rerank_failed;
  auto batch = llama_batch_init(static_cast<int32_t>(tokens), 0, 1);
  struct batch_cleanup { llama_batch batch; ~batch_cleanup() { llama_batch_free(batch); } } cleanup{batch};
  if (!batch.token || !batch.pos || !batch.n_seq_id || !batch.seq_id || !batch.logits) return rerank_failed;
  batch.n_tokens = static_cast<int32_t>(tokens);
  size_t row = 0;
  for (size_t item = start; item < end; ++item) {
    const auto & pair = request.pairs[item];
    for (size_t pos = 0; pos < pair.size(); ++pos, ++row) {
      batch.token[row] = pair[pos];
      batch.pos[row] = static_cast<llama_pos>(pos);
      batch.n_seq_id[row] = 1;
      batch.seq_id[row][0] = static_cast<llama_seq_id>(item - start);
      batch.logits[row] = 1;
    }
  }

  embedding_scope scope(ctx);
  const int rc = llama_model_has_encoder(model) ? llama_encode(ctx, batch) : llama_decode(ctx, batch);
  if (rc != 0) return rerank_failed;
  const auto width = llama_model_n_cls_out(model);
  for (size_t item = start; item < end; ++item) {
    const float * scores = llama_get_embeddings_seq(ctx, static_cast<llama_seq_id>(item - start));
    if (!scores || !std::all_of(scores, scores + width, [](float x) { return std::isfinite(x); })) {
      return rerank_failed;
    }
    request.scores.emplace_back(scores, scores + width);
  }
  return static_cast<int32_t>(request.pairs.size() - end);
}

}  // namespace llamadart_webgpu_detail
