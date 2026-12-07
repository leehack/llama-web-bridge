// E1: what stable-diffusion.cpp's own GGUF reader and ggml's gguf parser
// return for a file, so a wasm32 offset misparse shows without a real model.
#include <cstdio>
#include <exception>
#include <string>

#include <emscripten/emscripten.h>

#include "ggml.h"
#include "gguf.h"
#include "model_io/gguf_reader_ext.h"

namespace {
std::string g_out;
}

extern "C" EMSCRIPTEN_KEEPALIVE const char* w969_gguf_probe(const char* path) {
    g_out = "{\"sd_reader\":";
    try {
        GGUFReader reader;
        const bool ok = reader.load(path);
        g_out += "{\"ok\":" + std::string(ok ? "true" : "false") + ",\"tensors\":[";
        bool first = true;
        for (const auto& info : reader.tensors()) {
            g_out += first ? "" : ",";
            first = false;
            g_out += "{\"name\":\"" + info.name + "\",\"offset\":" + std::to_string(static_cast<unsigned long long>(info.offset)) + "}";
        }
        g_out += "]}";
    } catch (const std::exception& e) {
        g_out += "{\"threw\":\"" + std::string(e.what()) + "\"}";
    }
    g_out += ",\"ggml\":";
    ggml_context* meta = nullptr;
    gguf_context* ctx  = gguf_init_from_file(path, {true, &meta});
    if (ctx == nullptr) {
        g_out += "null";
    } else {
        g_out += "[";
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx); ++i) {
            g_out += i == 0 ? "" : ",";
            g_out += "{\"name\":\"" + std::string(gguf_get_tensor_name(ctx, i)) + "\",\"offset\":" +
                     std::to_string(static_cast<unsigned long long>(gguf_get_tensor_offset(ctx, i))) + "}";
        }
        g_out += "]";
        gguf_free(ctx);
        ggml_free(meta);
    }
    g_out += "}";
    return g_out.c_str();
}
