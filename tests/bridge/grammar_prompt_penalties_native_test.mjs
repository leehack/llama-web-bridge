import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { readNativeCoreSource } from './native_core_source.mjs';

const source = readNativeCoreSource();
const body = (signature) => {
  const start = source.indexOf(signature);
  assert.ok(start >= 0);
  return source.slice(start, source.indexOf('\n}\n', start) + 2);
};
const sampler = body('llama_sampler * create_sampler(');
const shapeStart = source.indexOf('struct sampling_shape {');
assert.ok(shapeStart >= 0);
const samplingShape = source.slice(shapeStart, source.indexOf('};', shapeStart) + 2);
const controls = source.match(/struct sampler_controls \{[^]*?\n};/)?.[0];
assert.ok(controls);
const begin = body('int32_t begin_generation_impl(');
assert.match(
  begin,
  /const sampling_shape shape = g_next_sampling_shape;\s*g_next_sampling_shape = \{\};\s*if \(g_generation_active\)/,
  'begin consumes the one-shot sampling shape even when generation is already active',
);
assert.match(begin, /auto controls = std::move\(g_next_sampler_controls\);\s*g_next_sampler_controls = \{\};[^]*?if \(g_generation_active\)/);
assert.match(body('void free_runtime() {'), /g_next_sampler_controls = \{\};/);
assert.match(
  body('void free_runtime() {'),
  /g_next_sampling_shape = \{\};/,
  'freeing the runtime discards the pending sampling shape',
);
const validateSamplingShape = body('bool validate_sampling_shape(');
const validateControls = body('bool validate_sampler_controls(');
// The browser test exercises the real breaker parser. Compile the numeric
// guard with a fixed parsed breaker so the host fixture needs no llama.cpp headers.
const breakerParser = validateControls.match(/  const auto parsed = nlohmann::json::parse[^]*?    dry_breakers\.push_back\(\*breaker\);\n  }/);
assert.ok(breakerParser);
const validateControlsFixture = validateControls.replace(breakerParser[0], '  dry_breakers.push_back("*");');
const gate = begin.match(/  if \(\(grammar != nullptr[^]*?penalty_prompt_tokens\.clear\(\);\n  }/)?.[0];
const validation = begin.match(/  if \(prompt_penalty_mode < 0[^]*?return -2;\n  }/)?.[0];
assert.ok(gate && validation, 'actual production mode selection and validation must be compiled');
const fixture = `
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>
struct llama_sampler {
  int kind;
  std::vector<int> accepted;
  std::vector<llama_sampler *> children;
  ~llama_sampler() { for (auto * child : children) delete child; }
};
using llama_token = int;
using llama_sampler_ptr = std::unique_ptr<llama_sampler>;
struct llama_sampler_chain_params {};
struct llama_logit_bias { llama_token token; float bias; };
struct { void * vocab = nullptr; uint32_t n_ctx = 16; } g_state;
std::vector<int> g_pending_media;
std::string last_error;
void set_error(const char * message) { last_error = message; }
llama_sampler_chain_params llama_sampler_chain_default_params() { return {}; }
llama_sampler * llama_sampler_chain_init(llama_sampler_chain_params) { return new llama_sampler{0, {}, {}}; }
int llama_vocab_n_tokens(void *) { return 100; }
bool llama_vocab_is_eog(void *, llama_token token) { return token == 2 || token == 17; }
llama_sampler * llama_sampler_init_logit_bias(int vocab, int count, const llama_logit_bias * bias) {
  assert(vocab == 100);
  if (count == 1) {
    assert(bias[0].token == 4 && bias[0].bias == 2.0f);
    return new llama_sampler{14, {}, {}};
  }
  assert(count == 2);
  assert(bias[0].token == 2 && bias[0].bias == -INFINITY);
  assert(bias[1].token == 17 && bias[1].bias == -INFINITY);
  return new llama_sampler{9, {}, {}};
}
llama_sampler * llama_sampler_init_penalties(int, int, float, float, float) { return new llama_sampler{1, {}, {}}; }
void llama_sampler_accept(llama_sampler * s, int token) { s->accepted.push_back(token); }
void llama_sampler_chain_add(llama_sampler * s, llama_sampler * child) { s->children.push_back(child); }
llama_sampler * llama_sampler_init_top_k(int) { return new llama_sampler{3, {}, {}}; }
llama_sampler * llama_sampler_init_top_p(float, int) { return new llama_sampler{4, {}, {}}; }
llama_sampler * llama_sampler_init_min_p(float, int) { return new llama_sampler{5, {}, {}}; }
llama_sampler * llama_sampler_init_temp(float) { return new llama_sampler{6, {}, {}}; }
llama_sampler * llama_sampler_init_dist(uint32_t) { return new llama_sampler{7, {}, {}}; }
llama_sampler * llama_sampler_init_top_n_sigma(float n) {
  assert(n == 1.5f);
  return new llama_sampler{10, {}, {}};
}
llama_sampler * llama_sampler_init_typical(float p, size_t min_keep) {
  assert(p == 0.8f && min_keep == 1);
  return new llama_sampler{11, {}, {}};
}
llama_sampler * llama_sampler_init_xtc(float probability, float threshold, size_t min_keep, uint32_t seed) {
  assert(probability == 0.5f && threshold == 0.15f && min_keep == 1 && seed == 1);
  return new llama_sampler{12, {}, {}};
}
llama_sampler * llama_sampler_init_temp_ext(float temp, float delta, float exponent) {
  assert(temp == 0.8f && delta == 0.2f && exponent == 2.0f);
  return new llama_sampler{13, {}, {}};
}
llama_sampler * llama_sampler_init_dry(void *, float multiplier, float base, int allowed, int window,
    const char ** breakers, size_t count) {
  assert(multiplier == 0.8f && base == 2.0f && allowed == 1 && window == 9);
  assert(count == 1 && std::string(breakers[0]) == "*");
  return new llama_sampler{15, {}, {}};
}
llama_sampler * llama_sampler_init_mirostat(int vocab, uint32_t seed, float tau, float eta, int m) {
  assert(vocab == 100 && seed == 1 && tau == 6.0f && eta == 0.2f && m == 100);
  return new llama_sampler{16, {}, {}};
}
llama_sampler * llama_sampler_init_mirostat_v2(uint32_t seed, float tau, float eta) {
  assert(seed == 1 && tau == 6.0f && eta == 0.2f);
  return new llama_sampler{17, {}, {}};
}
${samplingShape}
${controls}
std::vector<const char *> no_breakers;
${sampler}
${validateSamplingShape}
${validateControlsFixture}
int validate(const char * grammar, int prompt_penalty_mode) {
${validation}
  return 0;
}
void check(const char * grammar, int prompt_penalty_mode, bool seeds) {
  std::vector<int> penalty_prompt_tokens{7, 42, 99};
${gate}
  llama_sampler grammar_sampler{8, {}, {}};
  llama_sampler_ptr chain(create_sampler(0.8f, 40, 0.95f, 0.1f, 1.1f, 0.5f, 1,
      false, {}, new llama_sampler{2, {}, {}}, penalty_prompt_tokens, {}, no_breakers));
  assert(chain->children.front()->kind == 1);
  bool saw_penalties = false, saw_reasoning = false;
  for (auto * child : chain->children) {
    if (child->kind == 1) {
      saw_penalties = true;
      assert(child->accepted == (seeds ? std::vector<int>{7,42,99} : std::vector<int>{}));
    } else {
      saw_reasoning |= child->kind == 2;
      assert(child->accepted.empty());
    }
  }
  assert(saw_penalties && saw_reasoning && grammar_sampler.accepted.empty());
}
int main() {
  llama_sampler_ptr biased(create_sampler(0.8f, 40, 0.95f, 0.1f, 1.1f, 0.5f, 1,
      true, {}, nullptr, {}, {}, no_breakers));
  assert(biased->children.front()->kind == 9);
  llama_sampler_ptr shaped(create_sampler(0.8f, 40, 0.95f, 0.1f, 1.1f, 0.5f, 1,
      false, {0.8f, 1.5f, 0.5f, 0.15f, 0.2f, 2.0f}, nullptr, {}, {}, no_breakers));
  std::vector<int> kinds;
  for (auto * child : shaped->children) kinds.push_back(child->kind);
  assert((kinds == std::vector<int>{1, 10, 3, 11, 4, 5, 12, 13, 7}));
  sampler_controls opt_in;
  opt_in.logit_bias.emplace(4, 2.0f);
  opt_in.dry_multiplier = 0.8f;
  opt_in.dry_base = 2.0f;
  opt_in.dry_allowed_length = 1;
  opt_in.dry_penalty_last_n = 9;
  opt_in.mirostat_tau = 6.0f;
  opt_in.mirostat_eta = 0.2f;
  std::vector<const char *> breakers{"*"};
  for (int mode : {1, 2}) {
    opt_in.mirostat = mode;
    llama_sampler_ptr configured(create_sampler(0.8f, 40, 0.95f, 0.1f, 1.1f, 0.5f, 1,
        true, {}, new llama_sampler{2, {}, {}}, {7, 42, 99}, opt_in, breakers));
    kinds.clear();
    for (auto * child : configured->children) {
      kinds.push_back(child->kind);
      assert(child->accepted == ((child->kind == 1 || child->kind == 15) ?
          std::vector<int>{7,42,99} : std::vector<int>{}));
    }
    assert((kinds == std::vector<int>{14, 9, 1, 15, 2, 6, 15 + mode}));
  }
  bool bans_tokens = false;
  std::vector<std::string> parsed_breakers;
  const auto validate_controls = [&](sampler_controls & input, bool grammar, bool ignore_eos) {
    last_error.clear();
    return validate_sampler_controls(input, {}, 0.8f, 1.1f, 0.5f, grammar, false,
        ignore_eos, bans_tokens, parsed_breakers);
  };
  sampler_controls dry_window;
  dry_window.dry_multiplier = 0.8f;
  assert(validate_controls(dry_window, false, false) && dry_window.dry_penalty_last_n == 16);
  dry_window.dry_penalty_last_n = 64;
  dry_window.dry_allowed_length = 16;
  assert(!validate_controls(dry_window, false, false));
  assert(last_error.find("effective dryPenaltyLastN") != std::string::npos);

  sampler_controls bans;
  bans.logit_bias[4] = -INFINITY;
  assert(validate_controls(bans, false, false) && bans_tokens);
  assert(!validate_controls(bans, true, false));
  assert(last_error.find("nonempty grammar") != std::string::npos);
  for (int token = 0; token < 100; ++token) bans.logit_bias[token] = -INFINITY;
  bans.logit_bias.erase(2);
  bans.logit_bias.erase(17);
  assert(validate_controls(bans, false, false));
  assert(!validate_controls(bans, false, true));
  assert(last_error.find("leave no token to sample") != std::string::npos);
  sampling_shape dynamic;
  dynamic.dynatemp_range = 0.2f;
  assert(validate_sampling_shape(dynamic, 0.8f, false));
  assert(!validate_sampling_shape(dynamic, 0.8f, true));
  check(nullptr, 0, true);
  check(nullptr, 1, false);
  check("root", 0, false);
  check("", 0, false);
  check("root", 1, false);
  check("root", 2, true);
  check("", 2, true);
  assert(validate("root", -1) == -2);
  assert(validate("root", 3) == -2);
  assert(validate(nullptr, 2) == -2);
  assert(validate("root", 0) == 0 && validate("root", 1) == 0 && validate("root", 2) == 0);
  g_pending_media.push_back(1);
  assert(validate("root", 2) == -2);
}
`;
const directory = mkdtempSync(path.join(tmpdir(), 'bridge-grammar-penalties-'));
try {
  const cpp = path.join(directory, 'contract.cpp');
  const executable = path.join(directory, 'contract');
  writeFileSync(cpp, fixture);
  const compiled = spawnSync(process.env.CXX || 'c++', ['-std=c++17', cpp, '-o', executable], { encoding: 'utf8' });
  assert.equal(compiled.status, 0, compiled.stderr);
  const ran = spawnSync(executable, [], { encoding: 'utf8' });
  assert.equal(ran.status, 0, `${ran.signal}: ${ran.stderr}`);
} finally {
  rmSync(directory, { recursive: true, force: true });
}
