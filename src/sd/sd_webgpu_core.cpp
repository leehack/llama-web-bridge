// C surface of the stable-diffusion.cpp WebGPU core (sd_webgpu_core). One
// context per core; text-to-image only. Every entry catches C++ exceptions and
// reports them through llamadart_sd_webgpu_last_error().
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include <emscripten/emscripten.h>

#include "json.hpp"
#include "model_io/gguf_io.h"
#include "stable-diffusion.h"

#ifndef LLAMADART_SD_WEBGPU_PTHREAD_POOL_SIZE
#error "LLAMADART_SD_WEBGPU_PTHREAD_POOL_SIZE must be defined"
#endif

#ifndef LLAMADART_SD_WEBGPU_FULL_VAE_DECODE
#define LLAMADART_SD_WEBGPU_FULL_VAE_DECODE 0
#endif

namespace {

using json = nlohmann::json;

constexpr int32_t kApiVersion = 1;
// ggml-cpu and stable-diffusion.cpp's executor each keep n - 1 workers while
// the caller blocks, so n_threads equal to the pthread pool hangs. Only
// TIMESTEP_EMBEDDING runs on the CPU, so more threads gain nothing.
constexpr int kThreads = 1;

sd_ctx_t * g_ctx = nullptr;
sd_image_generation_result_t * g_result = nullptr;
std::string g_last_error;
std::string g_json;

struct Progress {
    std::string stage;
    int64_t completed = 0;
    int64_t total = 0;
    int sample_pass = 0;
    bool cancel_requested = false;
} g_progress;

void on_log(enum sd_log_level_t level, const char * text, void *) {
    if (text == nullptr) {
        return;
    }
    if (level >= SD_LOG_WARN) {
        fputs(text, stderr);
    }
    if (level >= SD_LOG_ERROR) {
        g_last_error = text;
        while (!g_last_error.empty() && (g_last_error.back() == '\n' || g_last_error.back() == '\r')) {
            g_last_error.pop_back();
        }
    }
}

void on_progress(const sd_generation_progress_t * progress, void *) {
    g_progress.stage = progress->stage != nullptr ? progress->stage : "";
    g_progress.completed = progress->completed;
    g_progress.total = progress->total;
    g_progress.sample_pass = progress->sample_pass;
}

void free_result() {
    if (g_result != nullptr) {
        free_sd_image_generation_result(g_result);
        g_result = nullptr;
    }
}

void free_context() {
    free_result();
    if (g_ctx != nullptr) {
        free_sd_ctx(g_ctx);
        g_ctx = nullptr;
    }
}

const char * dump(const json & value) {
    g_json = value.dump(-1, ' ', false, json::error_handler_t::replace);
    return g_json.c_str();
}

json parse_request(const char * text) {
    json request = json::parse(text != nullptr ? text : "");
    if (!request.is_object()) {
        throw std::invalid_argument("expected a JSON object");
    }
    return request;
}

std::string optional_string(const json & request, const char * key) {
    const auto it = request.find(key);
    if (it == request.end() || it->is_null()) {
        return "";
    }
    if (!it->is_string()) {
        throw std::invalid_argument(std::string(key) + " must be a string");
    }
    return it->get<std::string>();
}

template <typename T>
T optional_number(const json & request, const char * key, T fallback) {
    const auto it = request.find(key);
    if (it == request.end() || it->is_null()) {
        return fallback;
    }
    if (!it->is_number()) {
        throw std::invalid_argument(std::string(key) + " must be a number");
    }
    return it->get<T>();
}

json device_list() {
    char buffer[4096] = {0};
    const size_t length = sd_list_devices(buffer, sizeof(buffer));
    const std::string text(buffer, length < sizeof(buffer) ? length : sizeof(buffer) - 1);
    json devices = json::array();
    size_t start = 0;
    while (start < text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string::npos) {
            end = text.size();
        }
        const std::string line = text.substr(start, end - start);
        if (!line.empty()) {
            const size_t tab = line.find('\t');
            devices.push_back({
                {"name", line.substr(0, tab)},
                {"description", tab == std::string::npos ? "" : line.substr(tab + 1)},
            });
        }
        start = end + 1;
    }
    return devices;
}

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE int32_t llamadart_sd_webgpu_api_version() {
    return kApiVersion;
}

EMSCRIPTEN_KEEPALIVE const char * llamadart_sd_webgpu_capabilities_json() {
    try {
        return dump({
            {"api_version", kApiVersion},
            {"upstream_commit", sd_commit()},
            {"upstream_version", sd_version()},
            {"text_to_image", true},
            {"full_vae_decode", LLAMADART_SD_WEBGPU_FULL_VAE_DECODE != 0},
            {"n_threads", kThreads},
            {"pthread_pool_size", LLAMADART_SD_WEBGPU_PTHREAD_POOL_SIZE},
            {"devices", device_list()},
        });
    } catch (const std::exception & error) {
        g_last_error = error.what();
        return nullptr;
    }
}

EMSCRIPTEN_KEEPALIVE const char * llamadart_sd_webgpu_last_error() {
    return g_last_error.c_str();
}

// {"model_path": required, "vae_path", "taesd_path", "backend",
//  "conditioning_cache_size"}. Returns 0, or 1 for an invalid request, 2 when a
// model is already loaded and 3 when stable-diffusion.cpp rejects the model.
EMSCRIPTEN_KEEPALIVE int32_t llamadart_sd_webgpu_load(const char * params_json) {
    g_last_error.clear();
    try {
        const json request = parse_request(params_json);
        const std::string model_path = optional_string(request, "model_path");
        const std::string vae_path = optional_string(request, "vae_path");
        const std::string taesd_path = optional_string(request, "taesd_path");
        const std::string backend = optional_string(request, "backend");
        if (model_path.empty()) {
            throw std::invalid_argument("model_path is required");
        }
        if (g_ctx != nullptr) {
            g_last_error = "a model is already loaded";
            return 2;
        }
        sd_set_log_callback(on_log, nullptr);

        sd_ctx_params_t params;
        sd_ctx_params_init(&params);
        params.model_path = model_path.c_str();
        params.vae_path = vae_path.empty() ? nullptr : vae_path.c_str();
        params.taesd_path = taesd_path.empty() ? nullptr : taesd_path.c_str();
        params.backend = backend.empty() ? nullptr : backend.c_str();
        params.n_threads = kThreads;
        params.eager_load = true;
        params.batched_cfg = false;
        params.flash_attn_mode = "off";
        params.conv_direct_mode = "off";
        params.conditioning_cache_size = optional_number<int>(request, "conditioning_cache_size", 0);
        g_ctx = new_sd_ctx(&params);
        if (g_ctx == nullptr) {
            if (g_last_error.empty()) {
                g_last_error = "stable-diffusion.cpp could not load the model";
            }
            return 3;
        }
        sd_set_generation_progress_callback(g_ctx, on_progress, nullptr);
        return 0;
    } catch (const std::exception & error) {
        g_last_error = error.what();
        return 1;
    }
}

// {"prompt": required, "negative_prompt", "width", "height", "seed", "steps",
//  "cfg_scale", "sample_method", "scheduler"}. Returns {"width", "height",
// "channels", "data", "bytes", "seed"}, where data is the address of the
// pixels, valid until the next generation or free; null on failure.
EMSCRIPTEN_KEEPALIVE const char * llamadart_sd_webgpu_generate(const char * request_json) {
    g_last_error.clear();
    try {
        const json request = parse_request(request_json);
        if (g_ctx == nullptr) {
            throw std::invalid_argument("no model is loaded");
        }
        const auto prompt = request.find("prompt");
        if (prompt == request.end() || !prompt->is_string()) {
            throw std::invalid_argument("prompt is required");
        }
        const std::string prompt_text = prompt->get<std::string>();
        const std::string negative_prompt = optional_string(request, "negative_prompt");
        const std::string sample_method = optional_string(request, "sample_method");
        const std::string scheduler = optional_string(request, "scheduler");

        free_result();
        g_progress = Progress{};
        sd_cancel_generation(g_ctx, SD_CANCEL_RESET);

        sd_img_gen_params_t params;
        sd_img_gen_params_init(&params);
        params.prompt = prompt_text.c_str();
        params.negative_prompt = negative_prompt.c_str();
        params.width = optional_number<int>(request, "width", 512);
        params.height = optional_number<int>(request, "height", 512);
        params.seed = optional_number<int64_t>(request, "seed", 42);
        params.batch_count = 1;
        params.sample_params.sample_steps = optional_number<int>(request, "steps", params.sample_params.sample_steps);
        params.sample_params.guidance.txt_cfg = optional_number<float>(request, "cfg_scale", 1.0f);
        if (!sample_method.empty()) {
            params.sample_params.sample_method = str_to_sample_method(sample_method.c_str());
            if (params.sample_params.sample_method == SAMPLE_METHOD_COUNT) {
                throw std::invalid_argument("unknown sample_method " + sample_method);
            }
        }
        if (!scheduler.empty()) {
            params.sample_params.scheduler = str_to_scheduler(scheduler.c_str());
            if (params.sample_params.scheduler == SCHEDULER_COUNT) {
                throw std::invalid_argument("unknown scheduler " + scheduler);
            }
        }

        const bool ok = generate_image(g_ctx, &params, &g_result);
        const sd_image_t * image =
            ok && g_result != nullptr && g_result->count > 0 ? &g_result->items[0].image : nullptr;
        if (image == nullptr || image->data == nullptr) {
            free_result();
            if (g_last_error.empty()) {
                g_last_error = g_progress.cancel_requested ? "generation cancelled" : "generation failed";
            }
            return nullptr;
        }
        const size_t bytes = static_cast<size_t>(image->width) * image->height * image->channel;
        return dump({
            {"width", image->width},
            {"height", image->height},
            {"channels", image->channel},
            {"data", reinterpret_cast<uintptr_t>(image->data)},
            {"bytes", bytes},
            {"seed", params.seed},
        });
    } catch (const std::exception & error) {
        free_result();
        g_last_error = error.what();
        return nullptr;
    }
}

EMSCRIPTEN_KEEPALIVE const char * llamadart_sd_webgpu_progress_json() {
    try {
        return dump({
            {"stage", g_progress.stage},
            {"completed", g_progress.completed},
            {"total", g_progress.total},
            {"sample_pass", g_progress.sample_pass},
            {"cancel_requested", g_progress.cancel_requested},
        });
    } catch (const std::exception & error) {
        g_last_error = error.what();
        return nullptr;
    }
}

EMSCRIPTEN_KEEPALIVE void llamadart_sd_webgpu_request_cancel() {
    if (g_ctx != nullptr) {
        g_progress.cancel_requested = true;
        sd_cancel_generation(g_ctx, SD_CANCEL_ALL);
    }
}

EMSCRIPTEN_KEEPALIVE void llamadart_sd_webgpu_free() {
    try {
        free_context();
    } catch (const std::exception & error) {
        g_last_error = error.what();
    }
}

EMSCRIPTEN_KEEPALIVE void llamadart_sd_webgpu_shutdown() {
    llamadart_sd_webgpu_free();
    sd_set_log_callback(nullptr, nullptr);
}

// Test hook: the tensors stable-diffusion.cpp's loader reads from a GGUF.
EMSCRIPTEN_KEEPALIVE const char * llamadart_sd_webgpu_test_gguf_tensors_json(const char * path) {
    try {
        sd_set_log_callback(on_log, nullptr);
        std::vector<TensorStorage> tensors;
        std::string error;
        const bool ok = read_gguf_file(path != nullptr ? path : "", tensors, &error);
        json list = json::array();
        for (const TensorStorage & tensor : tensors) {
            json shape = json::array();
            for (int i = 0; i < tensor.n_dims; ++i) {
                shape.push_back(tensor.ne[i]);
            }
            list.push_back({{"name", tensor.name}, {"offset", tensor.offset}, {"shape", shape}});
        }
        return dump({{"ok", ok}, {"error", error}, {"tensors", list}});
    } catch (const std::exception & error) {
        return dump({{"ok", false}, {"error", error.what()}, {"tensors", json::array()}});
    }
}

}  // extern "C"
