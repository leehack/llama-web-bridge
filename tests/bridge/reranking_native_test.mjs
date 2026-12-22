import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';

const root = fileURLToPath(new URL('../../', import.meta.url));
const exports = readFileSync(path.join(root, 'src/core/exports_reranking.inc'), 'utf8');
const refusalGuard = exports.slice(
  exports.indexOf('static const char * rerank_model_refusal()'),
  exports.indexOf('static nlohmann::json rerank_classifier_labels()'),
);
const rerankOperations = exports.slice(
  exports.indexOf('EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_rerank_begin('),
  exports.indexOf('EMSCRIPTEN_KEEPALIVE const char * llamadart_webgpu_rerank_error_json()'),
);
const createContext = exports.slice(
  exports.indexOf('EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_create_reranking_context()'),
  exports.indexOf('EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_rerank_begin('),
);
const vendor = process.env.LLAMA_CPP_DIR && path.join(process.env.LLAMA_CPP_DIR, 'vendor');
const source = String.raw`
#include <cassert>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#ifdef RERANKING_JSON_TEST
#include "nlohmann/json.hpp"
#endif

using llama_token = int;
using llama_pos = int;
using llama_seq_id = int;
constexpr int LLAMA_TOKEN_NULL = -1;
enum llama_pooling_type { LLAMA_POOLING_TYPE_NONE, LLAMA_POOLING_TYPE_MEAN, LLAMA_POOLING_TYPE_CLS, LLAMA_POOLING_TYPE_RANK, LLAMA_POOLING_TYPE_LAST };
struct llama_context {
  unsigned n_ctx = 14, n_ctx_seq = 13, n_batch = 12, n_ubatch = 10, n_seq = 2;
  bool embeddings = false, fail = false, nonfinite = false;
  llama_pooling_type pool = LLAMA_POOLING_TYPE_RANK;
  int encodes = 0, decodes = 0, clears = 0;
  std::vector<int> positions, sequences;
};
struct llama_vocab { bool add_bos = true, add_eos = true, add_sep = true; int bos = 1, eos = 2, sep = 3; };
struct classifier_tensor { int ne[2] = {4, 2}; };
struct llama_model {
  llama_vocab vocab;
  const char * format = nullptr;
  bool encoder = true;
  const classifier_tensor * cls_out = nullptr;
  const classifier_tensor * cls = nullptr;
};
struct llama_batch { int n_tokens; int * token; int * pos; int * n_seq_id; int ** seq_id; char * logits; };
struct mtmd_context;
struct mtmd_bitmap;

int llama_model_n_embd_out(const llama_model *) { return 3; }
unsigned llama_model_n_cls_out(const llama_model *) { return 2; }
int llama_model_meta_val_str(const llama_model *, const char *, char *, size_t) { return -1; }
bool llama_model_has_encoder(const llama_model * m) { return m->encoder; }
bool llama_model_has_decoder(const llama_model * m) { return !m->encoder; }
llama_pooling_type llama_pooling_type(llama_context * c) { return c->pool; }
const char * llama_model_chat_template(const llama_model * m, const char * name) {
  assert(std::strcmp(name, "rerank") == 0);
  return m->format;
}
const llama_vocab * llama_model_get_vocab(const llama_model * m) { return &m->vocab; }
bool llama_vocab_get_add_bos(const llama_vocab * v) { return v->add_bos; }
bool llama_vocab_get_add_eos(const llama_vocab * v) { return v->add_eos; }
bool llama_vocab_get_add_sep(const llama_vocab * v) { return v->add_sep; }
int llama_vocab_bos(const llama_vocab * v) { return v->bos; }
int llama_vocab_eos(const llama_vocab * v) { return v->eos; }
int llama_vocab_sep(const llama_vocab * v) { return v->sep; }
static std::vector<std::string> tokenized;
static std::vector<bool> parsed_special;
int llama_tokenize(const llama_vocab *, const char * text, int n, int * out, int cap, bool add, bool parse) {
  assert(!add);
  if (!out) return -n;
  assert(cap == n);
  tokenized.emplace_back(text, n);
  parsed_special.push_back(parse);
  for (int i = 0; i < n; ++i) out[i] = static_cast<unsigned char>(text[i]) + (parse ? 256 : 0);
  return n;
}
unsigned llama_n_ctx(llama_context * c) { return c->n_ctx; }
unsigned llama_n_ctx_seq(llama_context * c) { return c->n_ctx_seq; }
unsigned llama_n_batch(llama_context * c) { return c->n_batch; }
unsigned llama_n_ubatch(llama_context * c) { return c->n_ubatch; }
unsigned llama_n_seq_max(llama_context * c) { return c->n_seq; }
void llama_synchronize(llama_context *) {}
llama_context * llama_get_memory(llama_context * c) { return c; }
void llama_memory_clear(llama_context * c, bool) { ++c->clears; }
void llama_set_embeddings(llama_context * c, bool enabled) { c->embeddings = enabled; }
llama_batch llama_batch_init(int n, int embd, int sequences) {
  assert(n > 0 && embd == 0 && sequences == 1);
  llama_batch b{n, new int[n], new int[n], new int[n], new int*[n], new char[n]};
  for (int i = 0; i < n; ++i) b.seq_id[i] = new int[1];
  return b;
}
void llama_batch_free(llama_batch b) {
  for (int i = 0; i < b.n_tokens; ++i) delete[] b.seq_id[i];
  delete[] b.token; delete[] b.pos; delete[] b.n_seq_id; delete[] b.seq_id; delete[] b.logits;
}
static bool g_cancel_requested = false, cancel_during_pass = false;
int forward(llama_context * c, llama_batch b) {
  assert(c->embeddings);
  c->positions.clear();
  c->sequences.clear();
  for (int i = 0; i < b.n_tokens; ++i) {
    assert(b.logits[i] && b.n_seq_id[i] == 1);
    c->positions.push_back(b.pos[i]);
    c->sequences.push_back(b.seq_id[i][0]);
  }
  if (cancel_during_pass) g_cancel_requested = true;
  return c->fail ? 1 : 0;
}
int llama_encode(llama_context * c, llama_batch b) { ++c->encodes; return forward(c, b); }
int llama_decode(llama_context * c, llama_batch b) { ++c->decodes; return forward(c, b); }
float * llama_get_embeddings_seq(llama_context * c, int sequence) {
  static float scores[3];
  scores[0] = sequence + 1;
  scores[1] = c->nonfinite ? std::numeric_limits<float>::infinity() : sequence + 2;
  scores[2] = 99;
  return scores;
}

#include "src/llama_webgpu_reranking.h"
using namespace llamadart_webgpu_detail;

static struct {
  llama_context * ctx = nullptr;
  llama_model * model = nullptr;
  int n_ctx = 0;
  bool mm_ctx = false;
} g_state;
static struct context_params {
  enum llama_pooling_type pooling_type = LLAMA_POOLING_TYPE_MEAN;
  bool embeddings = false;
  int batch = 14;
} g_context_params;
static bool g_generation_active = false, g_tts_active = false, g_draft_model = false, g_speculative = false;
static std::vector<int> g_active_loras, g_pending_media, g_cached_prompt_tokens;
static rerank_request g_reranking;
static bool context_alive = false;
static int fail_allocations = 0;
static std::vector<std::string> lifecycle;
static bool g_model_uses_gpu_ops = false;

void end_generation_state() { lifecycle.push_back("end-generation"); }
void llama_free(llama_context * c) {
  assert(context_alive && c);
  context_alive = false;
  lifecycle.push_back("free");
  delete c;
}
llama_context * llama_init_from_model(llama_model * m, context_params params) {
  assert(!context_alive && m && params.batch == 14);
  assert(params.embeddings == (params.pooling_type == LLAMA_POOLING_TYPE_RANK));
  lifecycle.push_back(params.embeddings ? "allocate-rank" : "allocate-original");
  if (fail_allocations > 0) {
    --fail_allocations;
    return nullptr;
  }
  auto * c = new llama_context;
  c->n_ctx = params.batch;
  c->pool = params.pooling_type;
  c->embeddings = params.embeddings;
  context_alive = true;
  return c;
}
bool should_abort_callback(void *) { return false; }
void llama_set_abort_callback(llama_context * c, bool (*cb)(void *), void * user) {
  assert(context_alive && c && cb == should_abort_callback && user == nullptr);
  lifecycle.push_back("abort-callback");
}
void free_runtime() {
  assert(!context_alive);
  g_state = {};
  lifecycle.push_back("unload");
}
#define EMSCRIPTEN_KEEPALIVE
#define LLAMADART_WEBGPU_ENABLE_GPU_RERANKING 0
#ifdef RERANKING_JSON_TEST
const char * llama_model_cls_label(const llama_model *, uint32_t index) {
  return index == 0 ? "\xff" "es" : nullptr;
}
#include "src/core/exports_reranking.inc"
#else
${refusalGuard}
${createContext}
${rerankOperations}
#endif

int main(int argc, char ** argv) {
  assert(argc == 2);
  std::string name = argv[1];
  llama_context ctx;
  classifier_tensor head;
  llama_model model;
  model.cls = &head;
  rerank_request request;
  if (name == "framing") {
    std::vector<llama_token> pair;
    model.format = "<{query}>|{document}";
    assert(rerank_prepare_pair(&model, "a {document}", "b {query}", pair) == 0);
    assert((tokenized == std::vector<std::string>{"<a {document}>|b {query}"}));
    assert((parsed_special == std::vector<bool>{true}));
    model.format = nullptr;
    pair.clear();
    assert(rerank_prepare_pair(&model, "Q", "D", pair) == 0);
    assert((pair == std::vector<int>{1, 'Q', 2, 3, 'D', 2}));
    assert((parsed_special == std::vector<bool>{true, false, false}));
  } else if (name == "fallback") {
    std::vector<llama_token> pair;
    model.vocab.eos = LLAMA_TOKEN_NULL;
    assert(rerank_prepare_pair(&model, "Q", "D", pair) == 0);
    assert((pair == std::vector<int>{1, 'Q', 3, 3, 'D', 3}));
    model.vocab.sep = LLAMA_TOKEN_NULL;
    assert(rerank_prepare_pair(&model, "Q", "D", pair) == rerank_unsupported);
    model.vocab.add_sep = model.vocab.add_eos = model.vocab.add_bos = false;
    pair.clear();
    assert(rerank_prepare_pair(&model, "Q", "D", pair) == 0);
    assert((pair == std::vector<int>{'Q', 'D'}));
  } else if (name == "capacity") {
    assert(rerank_capacity(&ctx) == 10);
    ctx.n_ctx_seq = 3; assert(rerank_capacity(&ctx) == 3);
    ctx.n_batch = 2; assert(rerank_capacity(&ctx) == 2);
    ctx.n_ctx = 1; assert(rerank_capacity(&ctx) == 1);
    assert(rerank_add_pair(request, &ctx, &model, "D") == rerank_overflow);
    assert(request.overflow && request.overflow_tokens == 5 && request.pairs.empty());
    model.format = "";
    assert(rerank_add_pair(request, &ctx, &model, "") == rerank_overflow);
    assert(request.overflow_tokens == 0 && ctx.encodes == 0 && ctx.decodes == 0);
  } else if (name == "packing") {
    request.pairs = {{4, 5, 6}, {7, 8}, {9}, {10, 11, 12, 13, 14, 15, 16, 17, 18, 19}, {20}};
    assert(rerank_pass(request, &ctx, &model) == 3);
    assert((ctx.positions == std::vector<int>{0, 1, 2, 0, 1}));
    assert((ctx.sequences == std::vector<int>{0, 0, 0, 1, 1}));
    assert((request.scores == std::vector<std::vector<float>>{{1, 2}, {2, 3}}));
    assert(ctx.encodes == 1 && ctx.decodes == 0 && ctx.clears == 1 && !ctx.embeddings);
    model.encoder = false;
    assert(rerank_pass(request, &ctx, &model) == 2);
    assert(rerank_pass(request, &ctx, &model) == 1);
    assert(rerank_pass(request, &ctx, &model) == 0);
    assert(ctx.encodes == 1 && ctx.decodes == 3 && ctx.clears == 4 && !ctx.embeddings);
  } else if (name == "failure") {
    request.pairs = {{4}};
    ctx.fail = true;
    assert(rerank_pass(request, &ctx, &model) == rerank_failed && !ctx.embeddings);
    ctx.fail = false;
    ctx.nonfinite = true;
    assert(rerank_pass(request, &ctx, &model) == rerank_failed && !ctx.embeddings);
    assert(request.scores.empty());
  } else if (name == "context-refusals") {
    assert(llamadart_webgpu_create_reranking_context() == rerank_context_unavailable);
    g_state = {new llama_context, &model};
    context_alive = true;
    for (auto * active : {&g_generation_active, &g_tts_active, &g_state.mm_ctx,
                         &g_draft_model, &g_speculative, &g_reranking.active}) {
      *active = true;
      assert(llamadart_webgpu_create_reranking_context() == rerank_context_unavailable);
      *active = false;
    }
    for (auto * attachment : {&g_active_loras, &g_pending_media}) {
      attachment->push_back(1);
      assert(llamadart_webgpu_create_reranking_context() == rerank_context_unavailable);
      attachment->clear();
    }
    g_model_uses_gpu_ops = true;
    assert(llamadart_webgpu_create_reranking_context() == rerank_gpu_disabled);
    g_model_uses_gpu_ops = false;
    model.cls = nullptr;
    assert(llamadart_webgpu_create_reranking_context() == rerank_unsupported);
    assert(lifecycle.empty() && context_alive);
    llama_free(g_state.ctx);
  } else if (name == "context-replacement") {
    for (int failures = 0; failures <= 2; ++failures) {
      g_context_params = {};
      auto * original = new llama_context;
      original->pool = LLAMA_POOLING_TYPE_MEAN;
      g_state = {original, &model};
      context_alive = true;
      fail_allocations = failures;
      g_cached_prompt_tokens = {42};
      lifecycle.clear();
      const int rc = llamadart_webgpu_create_reranking_context();
      assert(g_cached_prompt_tokens.empty());
      std::vector<std::string> events = {"end-generation", "free", "allocate-rank"};
      if (failures > 0) events.push_back("allocate-original");
      if (failures == 2) {
        events.push_back("unload");
        assert(!context_alive && !g_state.model && rc == rerank_context_lost);
      } else {
        events.push_back("abort-callback");
        assert(context_alive && g_state.n_ctx == 14 && g_state.model == &model);
        assert(g_state.ctx->pool == g_context_params.pooling_type);
        assert(!g_state.ctx->embeddings);
        assert(g_context_params.embeddings == (failures == 0));
        assert(rc == (failures == 0 ? 0 : rerank_context_failed));
      }
      assert(lifecycle == events);
      if (context_alive) llama_free(g_state.ctx);
    }
  } else if (name == "begin-gpu-disabled") {
    g_state = {&ctx, &model};
    assert(llama_pooling_type(g_state.ctx) == LLAMA_POOLING_TYPE_RANK);
    g_model_uses_gpu_ops = true;
    assert(llamadart_webgpu_rerank_begin("q", 1) == rerank_gpu_disabled);
    assert(!g_reranking.active);
#ifdef RERANKING_JSON_TEST
  } else if (name == "invalid-classifier-label") {
    g_state = {&ctx, &model};
    const auto expected = nlohmann::json::array({"\xef\xbf\xbd" "es", nullptr});
    const auto capabilities = nlohmann::json::parse(llamadart_webgpu_reranking_capabilities_json());
    assert(capabilities.at("classifierLabels") == expected);
    assert(llamadart_webgpu_rerank_begin("q", 1) == 0);
    assert(llamadart_webgpu_rerank_add_document("d", 1) > 0);
    assert(llamadart_webgpu_rerank_step() == 0);
    const auto result = nlohmann::json::parse(llamadart_webgpu_rerank_result_json());
    assert(result.at("classifierLabels") == expected);
#endif
  } else if (name == "begin-pooling") {
    g_state = {&ctx, &model};
    ctx.pool = LLAMA_POOLING_TYPE_MEAN;
    assert(llamadart_webgpu_rerank_begin("q", 1) == rerank_unsupported);
    assert(!g_reranking.active);
  } else if (name == "begin-active") {
    g_state = {&ctx, &model};
    for (auto * active : {&g_generation_active, &g_tts_active, &g_reranking.active}) {
      *active = true;
      assert(llamadart_webgpu_rerank_begin("q", 1) == rerank_context_unavailable);
      *active = false;
    }
    g_pending_media = {1};
    assert(llamadart_webgpu_rerank_begin("q", 1) == rerank_context_unavailable);
  } else if (name == "cancel-after-pass") {
    g_state = {&ctx, &model};
    assert(llamadart_webgpu_rerank_begin("q", 1) == 0);
    assert(llamadart_webgpu_rerank_add_document("d", 1) > 0);
    cancel_during_pass = true;
    assert(llamadart_webgpu_rerank_step() == rerank_cancelled);
    assert(ctx.encodes == 1 && !ctx.embeddings);
  } else if (name == "classifier") {
    assert(rerank_classifier_shape(1024, 1, 1));
    assert(rerank_classifier_shape(384, 1, 1));
    assert(rerank_classifier_shape(1024, 2, 2));
    assert(!rerank_classifier_shape(1024, 1024, 1));
    assert(!rerank_classifier_shape(0, 0, 0));
  } else {
    assert(false);
  }
}
`;

test('native reranking against the upstream-API stub', async t => {
  const dir = mkdtempSync(path.join(tmpdir(), 'reranking-native-'));
  try {
    writeFileSync(path.join(dir, 'llama.h'), '');
    writeFileSync(path.join(dir, 'mtmd.h'), '');
    writeFileSync(path.join(dir, 'test.cpp'), source);
    const binary = path.join(dir, 'test');
    execFileSync(process.env.CXX || 'c++', ['-std=c++17', '-I', dir, '-I', root,
      ...(vendor ? ['-I', vendor, '-DRERANKING_JSON_TEST'] : []), path.join(dir, 'test.cpp'), '-o', binary]);
    for (const name of ['framing', 'fallback', 'capacity', 'packing', 'failure', 'classifier', 'context-refusals', 'context-replacement',
      'begin-gpu-disabled', 'begin-pooling', 'begin-active', 'cancel-after-pass']) {
      await t.test(name, () => execFileSync(binary, [name], { cwd: dir }));
    }
    await t.test('classifier label JSON replaces invalid UTF-8 in capabilities and results', () => {
      if (vendor) {
        execFileSync(binary, ['invalid-classifier-label'], { cwd: dir });
      } else {
        // The standalone JS CI job has no llama.cpp checkout or vendored JSON header.
        for (const [entry, next] of [
          ['reranking_capabilities_json()', 'create_reranking_context()'],
          ['rerank_result_json()', 'rerank_end()'],
        ]) {
          const body = exports.slice(exports.indexOf(`llamadart_webgpu_${entry}`),
            exports.indexOf(`llamadart_webgpu_${next}`));
          assert.match(body, /\.dump\([^;]*error_handler_t::replace\)/, entry);
        }
      }
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
