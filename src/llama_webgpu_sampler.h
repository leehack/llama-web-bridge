#pragma once

#include "llama.h"

extern "C" llama_sampler * llamadart_webgpu_dry_sampler_init(
    const llama_vocab * vocab, float multiplier, float base, int32_t allowed_length,
    int32_t penalty_last_n, const char ** breakers, size_t num_breakers);
