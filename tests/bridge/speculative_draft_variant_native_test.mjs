import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test, { after, before } from 'node:test';

import { readNativeCoreSource } from './native_core_source.mjs';

const source = readNativeCoreSource();
function body(signature) {
  const start = source.indexOf(signature);
  assert.ok(start >= 0, signature);
  return source.slice(start, source.indexOf('\n}\n', start) + 2);
}
const state = source.slice(
  source.indexOf('llama_model * g_draft_model = nullptr;'),
  source.indexOf('speculative_request g_next_speculative;'),
);

const fixture = [
  String.raw`
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#define EMSCRIPTEN_KEEPALIVE
enum llama_dflash_variant : int {
  LLAMA_DFLASH_VARIANT_NONE = -1,
  LLAMA_DFLASH_VARIANT_DFLASH,
  LLAMA_DFLASH_VARIANT_DFLASH2,
  LLAMA_DFLASH_VARIANT_DSPARK,
  LLAMA_DFLASH_VARIANT_LILICORR,
};
enum common_speculative_type {
  COMMON_SPECULATIVE_TYPE_NONE,
  COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE,
  COMMON_SPECULATIVE_TYPE_DRAFT_MTP,
  COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,
  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,
  COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,
  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,
};
using llama_token = int32_t;
struct llama_vocab { llama_token mask; int32_t n_tokens; };
struct llama_model { llama_dflash_variant variant; llama_vocab vocab; bool own_embeddings; };
static llama_model target{LLAMA_DFLASH_VARIANT_NONE, {-1, 100}, true};
struct { llama_model * model = &target; int ctx = 0; } g_state;
static llama_vocab draft_vocab{7, 100};
static bool draft_own_embeddings = false;
static bool draft_layers_fit = true;
static const llama_vocab * llama_model_get_vocab(const llama_model * model) { return &model->vocab; }
static llama_token llama_vocab_mask(const llama_vocab * vocab) { return vocab->mask; }
static int32_t llama_vocab_n_tokens(const llama_vocab * vocab) { return vocab->n_tokens; }
static uint32_t llama_model_get_tok_embd(const llama_model * model, float *) {
  return model->own_embeddings ? static_cast<uint32_t>(model->vocab.n_tokens) * 1024 : 0;
}
static const char * architecture = "dflash";
static std::string error;
static int draft_allocations = 0;
enum llama_load_mode { LLAMA_LOAD_MODE_NONE, LLAMA_LOAD_MODE_MMAP };
struct llama_model_params { llama_load_mode load_mode; };
static llama_model_params g_model_params{LLAMA_LOAD_MODE_MMAP};
static auto expected_load_mode = LLAMA_LOAD_MODE_MMAP;
static bool g_generation_active = false, g_tts_active = false;
static std::vector<int> g_pending_media;

static void clear_error() { error.clear(); }
static void set_error(const std::string & message) { error = message; }
static bool ensure_loaded() { return g_state.model != nullptr; }
static void free_speculative_session() {}
static bool target_has_mtp_head() { return false; }
static bool llama_model_is_diffusion(const llama_model *) { return false; }
static bool draft_layer_ids_fit_target(const llama_model *) { return draft_layers_fit; }
static bool model_has_recurrent_state(const llama_model *) { return false; }
static int llama_model_n_embd(const llama_model *) { return 1024; }
static int draft_target_hidden_size(const llama_model *, const std::string &) { return 1024; }
static bool validate_ngram_cache_file(const std::string &, const char *) { return true; }
static int llama_n_rs_seq(int) { return 16; }
static int llama_n_ctx(int) { return 256; }
static std::string escape_json(const std::string & value) { return value; }
static llama_dflash_variant llama_model_dflash_variant(const llama_model * model) { return model->variant; }
static int llama_model_meta_val_str(const llama_model *, const char *, char * out, size_t size) {
  assert(std::strlen(architecture) < size);
  std::strcpy(out, architecture);
  return std::strlen(out);
}
static llama_model * llamadart_webgpu_draft_model_load_file(const char * path, llama_model_params params, std::string *) {
  assert(params.load_mode == expected_load_mode);
  ++draft_allocations;
  return new llama_model{static_cast<llama_dflash_variant>(std::atoi(path)), draft_vocab, draft_own_embeddings};
}
static void llama_model_free(llama_model * model) { --draft_allocations; delete model; }
static std::vector<common_speculative_type> common_speculative_types_from_gguf(const char *) {
  return {COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH};
}
static std::string common_speculative_type_to_str(common_speculative_type type) {
  switch (type) {
    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH: return "draft-dflash";
    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK: return "draft-dspark";
    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2: return "draft-dflash2";
    case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: return "draft-eagle3";
    case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: return "draft-simple";
    default: return "none";
  }
}
static std::string g_completion_capabilities_json;

struct llama_context {};
struct llama_context_params {
  uint32_t n_ctx, n_seq_max, n_rs_seq, n_outputs_max, n_outputs_max_per_seq;
  bool embeddings;
  int pooling_type, type_k, type_v, ctx_type, ctx_other;
  void * samplers;
  size_t n_samplers;
};
enum { GGML_TYPE_F16, LLAMA_POOLING_TYPE_UNSPECIFIED, LLAMA_CONTEXT_TYPE_DEFAULT, LLAMA_CONTEXT_TYPE_MTP };
static llama_context_params g_context_params{};
static llama_context_params draft_cparams{};
static bool g_model_uses_gpu_ops = false;
static bool should_abort_callback(void *) { return false; }
static void llama_set_abort_callback(llama_context *, bool (*)(void *), void *) {}
static llama_context * llamadart_webgpu_draft_context_init(llama_model *, llama_context_params params, std::string *) {
  static llama_context context;
  draft_cparams = params;
  return &context;
}
`,
  state,
  body('void free_draft_model() {'),
  body('bool is_block_draft_type('),
  body('bool is_draft_model_type('),
  body('bool needs_draft_context('),
  body('bool validate_speculative_request('),
  body('bool block_draft_mask_token_usable('),
  body('llama_context * create_draft_context('),
  body('static int32_t load_draft_model('),
  body('EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_draft_model_load('),
  body('EMSCRIPTEN_KEEPALIVE int32_t llamadart_webgpu_draft_model_load_external('),
  body('EMSCRIPTEN_KEEPALIVE const char * llamadart_webgpu_completion_capabilities_json('),
  String.raw`
int main(int argc, const char * argv[]) {
  assert(argc == 3 || argc == 6);
  architecture = argv[2];
  if (argc == 6) {
    draft_vocab = {std::atoi(argv[3]), std::atoi(argv[4])};
    draft_own_embeddings = std::atoi(argv[5]) != 0;
  }
  expected_load_mode = LLAMA_LOAD_MODE_NONE;
  llamadart_webgpu_draft_model_load_external(argv[1]);
  assert(g_model_params.load_mode == LLAMA_LOAD_MODE_MMAP);
  free_draft_model();
  expected_load_mode = LLAMA_LOAD_MODE_MMAP;
  const auto rc = llamadart_webgpu_draft_model_load(argv[1]);
  std::cout << rc << '\n' << error << '\n' << g_draft_model_json << '\n'
            << llamadart_webgpu_completion_capabilities_json() << '\n';
  for (const auto type : {COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,
                          COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2}) {
    speculative_request request{};
    request.draft_n_max = 7;
    request.types = {type};
    clear_error();
    const auto valid = validate_speculative_request(request, false, false);
    std::cout << (valid ? "accepted" : error) << '\n';
  }
  for (const auto type : {COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,
                          COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2}) {
    speculative_request request{};
    request.draft_n_max = 7;
    request.types = {type};
    assert(create_draft_context(request, g_draft_model, false) != nullptr);
    std::cout << draft_cparams.n_outputs_max << '/' << draft_cparams.n_outputs_max_per_seq << ' ';
  }
  std::cout << '\n';
  draft_layers_fit = false;
  std::cout << llamadart_webgpu_completion_capabilities_json() << '\n';
  draft_layers_fit = true;
  if (rc != 0) assert(draft_allocations == 0);
  free_draft_model();
  assert(draft_allocations == 0);
  speculative_request unloaded{};
  unloaded.draft_n_max = 7;
  unloaded.types = {COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK};
  assert(!validate_speculative_request(unloaded, false, false));
  assert(error == "draft-dspark needs a draft model: call loadDraftModel first");
  unloaded.types = {COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2};
  assert(!validate_speculative_request(unloaded, false, false));
  assert(error == "draft-dflash2 needs a draft model: call loadDraftModel first");
}
`,
].join('\n');

const dir = mkdtempSync(path.join(tmpdir(), 'b1-draft-variant-'));
const bin = path.join(dir, 'fixture');
before(() => {
  const cpp = path.join(dir, 'fixture.cpp');
  writeFileSync(cpp, fixture);
  execFileSync(process.env.CXX || 'c++', ['-std=c++17', cpp, '-o', bin], { stdio: 'pipe' });
});
after(() => rmSync(dir, { recursive: true, force: true }));

function loadDraft(...args) {
  const [rc, loadError, info, capabilities, dflash, dspark, dflash2, outputs, misfit] =
    execFileSync(bin, args, { encoding: 'utf8' }).split('\n');
  return { rc, loadError, info, capabilities, dflash, dspark, dflash2, outputs, misfit };
}

test('loaded draft variants determine the bridge strategy, capabilities and request validation', () => {
    for (const [variant, architecture, strategy, unsupported] of [
      ['0', 'dflash', 'draft-dflash', null],
      ['2', 'dflash', 'draft-dspark', null],
      ['1', 'dflash', 'draft-dflash2', null],
      ['3', 'dflash', null, 'LiliCorr'],
      ['-1', 'dflash', null, 'Unknown DFlash variant (-1)'],
      ['42', 'dflash', null, 'Unknown DFlash variant (42)'],
      ['-1', 'llama', null, null],
    ]) {
      const { rc, loadError, info, capabilities, dflash, dspark, dflash2, outputs, misfit } =
        loadDraft(variant, architecture);
      assert.equal(Number(rc), unsupported ? -6 : 0, variant);
      assert.equal(loadError, unsupported ? unsupported + ' is unsupported by this bridge version' : '');
      assert.deepEqual(JSON.parse(info), unsupported ? {} : {
        architecture, ...(strategy ? { strategy } : {}),
      });
      const flags = JSON.parse(capabilities).speculativeDecoding;
      assert.equal(flags['draft-dflash'], strategy === 'draft-dflash');
      assert.equal(flags['draft-dspark'], strategy === 'draft-dspark');
      assert.equal(flags['draft-dflash2'], strategy === 'draft-dflash2');
      for (const [name, result] of [
        ['draft-dflash', dflash], ['draft-dspark', dspark], ['draft-dflash2', dflash2],
      ]) {
        if (unsupported) assert.equal(result, loadError);
        else if (name === strategy) assert.equal(result, 'accepted');
        else assert.match(result, new RegExp('^' + name + ' needs a ' + name.slice(6) + ' draft model'));
      }
      if (unsupported) continue;
      assert.equal(outputs.trim(), '1/1 8/8 8/8 8/8', 'every block draft reads one output per block token');
      const misfitFlags = JSON.parse(misfit).speculativeDecoding;
      for (const name of ['draft-eagle3', 'draft-dflash', 'draft-dspark', 'draft-dflash2']) {
        assert.equal(misfitFlags[name], false, name + ' needs target layers that fit');
      }
    }
});

test('a block draft without a usable mask token is rejected at load', () => {
  // The fixture target has 100 tokens.
  for (const [mask, draftTokens, ownEmbeddings, usable] of [
    [-1, 100, 0, false],
    [99, 100, 0, true],
    [100, 101, 0, false],
    [100, 101, 1, true],
    [101, 101, 1, false],
    [99, 99, 1, false],
  ]) {
    for (const [variant, strategy] of [['0', 'draft-dflash'], ['1', 'draft-dflash2'], ['2', 'draft-dspark']]) {
      const { rc, loadError, info } = loadDraft(variant, 'dflash', String(mask), String(draftTokens), String(ownEmbeddings));
      const label = `${strategy} mask ${mask} of ${draftTokens}, own embeddings ${ownEmbeddings}`;
      assert.equal(Number(rc), usable ? 0 : -7, label);
      if (usable) continue;
      assert.match(loadError, new RegExp(`^The ${strategy} draft model has no usable mask token`), label);
      assert.deepEqual(JSON.parse(info), {}, label);
    }
  }
  const other = loadDraft('-1', 'llama', '-1', '100', '1');
  assert.equal(Number(other.rc), 0, 'only block drafts use a mask token');
});
