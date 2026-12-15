#include "llama_webgpu_sampler.h"

#include <exception>

// Keep the catch in the function named by EXCEPTION_CATCHING_ALLOWED.
extern "C" __attribute__((noinline)) llama_sampler * llamadart_webgpu_dry_sampler_init(
    const llama_vocab * vocab, float multiplier, float base, int32_t allowed_length,
    int32_t penalty_last_n, const char ** breakers, size_t num_breakers) {
  try {
    return llama_sampler_init_dry(
        vocab, multiplier, base, allowed_length, penalty_last_n, breakers, num_breakers);
  } catch (const std::exception &) {
    return nullptr;
  }
}
