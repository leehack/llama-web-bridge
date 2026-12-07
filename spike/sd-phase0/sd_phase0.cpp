// llamadart#969 Phase 0 harness: one C surface over stable-diffusion.cpp that
// builds for Emscripten/WebGPU and natively (Metal, or the stable-diffusion-native
// runtime), so the same load/generate path is timed and compared everywhere.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

#include "stable-diffusion.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#include <emscripten/heap.h>
#include <emscripten/wasmfs.h>
#define W969_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define W969_EXPORT
#endif

namespace {

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

sd_ctx_t* g_ctx      = nullptr;
sd_image_generation_result_t* g_result = nullptr;
std::map<std::string, double> g_marks;
double g_t0      = 0;
bool g_verbose   = false;
bool g_auto_fit  = true;
int g_cond_cache = 0;
std::string g_taesd_path;
std::string g_json;
std::string g_last_error;
std::string g_load_line;

void mark(const char* name) {
    g_marks[name] = now_ms() - g_t0;
}

void on_log(enum sd_log_level_t level, const char* text, void*) {
    if (text == nullptr) {
        return;
    }
    if (g_verbose || level >= SD_LOG_WARN) {
        fputs(text, stderr);
    }
    if (level >= SD_LOG_ERROR) {
        g_last_error = text;
    }
    if (strstr(text, "loading tensors completed") != nullptr) {
        g_load_line = text;
    } else if (strstr(text, "get_learned_condition completed") != nullptr) {
        mark("text_encode_done");
    } else if (strstr(text, "sampling completed") != nullptr) {
        mark("sampling_done");
    } else if (strstr(text, "decode_first_stage completed") != nullptr) {
        mark("decode_done");
    }
}

void append_json_string(std::string& out, const std::string& value) {
    out += '"';
    for (char c : value) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (c == '\n') {
            out += "\\n";
        } else if (static_cast<unsigned char>(c) >= 0x20) {
            out += c;
        }
    }
    out += '"';
}

void free_images() {
    if (g_result != nullptr) {
        free_sd_image_generation_result(g_result);
        g_result = nullptr;
    }
}

const sd_image_t* first_image() {
    return g_result != nullptr && g_result->count > 0 ? &g_result->items[0].image : nullptr;
}

}  // namespace

extern "C" {

W969_EXPORT void w969_set_verbose(int verbose) {
    g_verbose = verbose != 0;
}

// 0 runs the text encoder on every generation; stable-diffusion.cpp defaults to 4.
W969_EXPORT void w969_set_conditioning_cache(int size) {
    g_cond_cache = size;
}

W969_EXPORT void w969_set_auto_fit(int enabled) {
    g_auto_fit = enabled != 0;
}

W969_EXPORT void w969_set_taesd_path(const char* path) {
    g_taesd_path = path != nullptr ? path : "";
}

W969_EXPORT const char* w969_system_info() {
    static std::string out;
    out = sd_get_system_info();
    out += "\ncommit: ";
    out += sd_commit();
    out += "\nsizeof(size_t)=" + std::to_string(sizeof(size_t)) + "\ndevices:\n";
    char buffer[4096] = {0};
    size_t n          = sd_list_devices(buffer, sizeof(buffer));
    out += std::string(buffer, n < sizeof(buffer) ? n : sizeof(buffer) - 1);
    return out.c_str();
}

// Matches llamadart's applyStableDiffusionContextParams for a single-file model.
W969_EXPORT int w969_load(const char* model_path, const char* backend, int n_threads) {
    sd_set_log_callback(on_log, nullptr);
    g_marks.clear();
    g_last_error.clear();
    g_load_line.clear();
    g_t0 = now_ms();

    sd_ctx_params_t params;
    sd_ctx_params_init(&params);
    params.model_path = model_path;
    if (backend != nullptr && backend[0] != '\0') {
        params.backend = backend;
    }
    if (n_threads > 0) {
        params.n_threads = n_threads;
    }
    if (!g_taesd_path.empty()) {
        params.taesd_path = g_taesd_path.c_str();
    }
    params.eager_load              = true;
    params.batched_cfg             = false;
    params.flash_attn_mode         = "off";
    params.conv_direct_mode        = "off";
    params.auto_fit                = g_auto_fit;
    params.conditioning_cache_size = g_cond_cache;
    g_ctx                          = new_sd_ctx(&params);
    mark("load_done");
    return g_ctx != nullptr ? 0 : 1;
}

W969_EXPORT int w969_generate(const char* prompt, int seed, int steps, int width, int height) {
    if (g_ctx == nullptr) {
        return 2;
    }
    free_images();
    g_marks.clear();
    g_t0 = now_ms();

    sd_img_gen_params_t params;
    sd_img_gen_params_init(&params);
    params.prompt                         = prompt;
    params.negative_prompt                = "";
    params.width                          = width;
    params.height                         = height;
    params.seed                           = seed;
    params.batch_count                    = 1;
    params.sample_params.sample_steps     = steps;
    params.sample_params.guidance.txt_cfg = 1.0f;

    const bool ok = generate_image(g_ctx, &params, &g_result);
    mark("generate_done");
    return ok && first_image() != nullptr && first_image()->data != nullptr ? 0 : 3;
}

W969_EXPORT const uint8_t* w969_image_data() {
    return first_image() != nullptr ? first_image()->data : nullptr;
}
W969_EXPORT int w969_image_width() {
    return first_image() != nullptr ? static_cast<int>(first_image()->width) : 0;
}
W969_EXPORT int w969_image_height() {
    return first_image() != nullptr ? static_cast<int>(first_image()->height) : 0;
}
W969_EXPORT int w969_image_channels() {
    return first_image() != nullptr ? static_cast<int>(first_image()->channel) : 0;
}

W969_EXPORT const char* w969_last_error() {
    return g_last_error.c_str();
}

W969_EXPORT const char* w969_stats_json() {
    std::string out = "{\"marks_ms\":{";
    bool first      = true;
    for (const auto& [name, value] : g_marks) {
        out += first ? "" : ",";
        first = false;
        append_json_string(out, name);
        out += ":" + std::to_string(value);
    }
    out += "},\"load_line\":";
    append_json_string(out, g_load_line);
#ifdef __EMSCRIPTEN__
    out += ",\"wasm_heap_bytes\":" + std::to_string(emscripten_get_heap_size());
#endif
    out += "}";
    g_json = out;
    return g_json.c_str();
}

#ifdef __EMSCRIPTEN__
// WasmFS's own OPFS backend: every operation is proxied to a dedicated thread.
W969_EXPORT int w969_mount_wasmfs_opfs(const char* mount_point) {
    backend_t opfs = wasmfs_create_opfs_backend();
    if (opfs == nullptr) {
        return 1;
    }
    return wasmfs_create_directory(mount_point, 0777, opfs) == 0 ? 0 : 2;
}
#endif

W969_EXPORT void w969_free() {
    free_images();
    if (g_ctx != nullptr) {
        free_sd_ctx(g_ctx);
        g_ctx = nullptr;
    }
}

}  // extern "C"

#ifndef __EMSCRIPTEN__
// sd_phase0 <model> <backend|""> <threads> <runs> <steps> <out.ppm> <stats.json> [prompt]
// Env: W969_TAESD=<path>, W969_AUTO_FIT=0|1, W969_VERBOSE=1, W969_SEED, W969_SIZE.
int main(int argc, char** argv) {
    if (argc < 8) {
        fprintf(stderr, "usage: %s model backend threads runs steps out.ppm stats.json [prompt]\n", argv[0]);
        return 64;
    }
    const char* prompt = argc > 8 ? argv[8] : "a red fox in autumn leaves";
    const int seed     = getenv("W969_SEED") ? atoi(getenv("W969_SEED")) : 42;
    const int size     = getenv("W969_SIZE") ? atoi(getenv("W969_SIZE")) : 512;
    w969_set_verbose(getenv("W969_VERBOSE") != nullptr);
    if (const char* fit = getenv("W969_AUTO_FIT")) {
        w969_set_auto_fit(atoi(fit));
    }
    if (const char* taesd = getenv("W969_TAESD")) {
        w969_set_taesd_path(taesd);
    }
    fprintf(stderr, "%s\n", w969_system_info());
    const double load_start = now_ms();
    if (w969_load(argv[1], argv[2], atoi(argv[3])) != 0) {
        fprintf(stderr, "load failed: %s\n", w969_last_error());
        return 1;
    }
    const double load_ms = now_ms() - load_start;
    std::string all      = "{\"load_ms\":" + std::to_string(load_ms) + ",\"runs\":[";
    const int runs       = atoi(argv[4]);
    for (int i = 0; i < runs; ++i) {
        const double start = now_ms();
        const int rc       = w969_generate(prompt, seed, atoi(argv[5]), size, size);
        const double total = now_ms() - start;
        if (rc != 0) {
            fprintf(stderr, "generate failed rc=%d: %s\n", rc, w969_last_error());
            return 1;
        }
        fprintf(stderr, "run %d: %.1f ms\n", i, total);
        all += i == 0 ? "" : ",";
        all += "{\"total_ms\":" + std::to_string(total) + ",\"stats\":" + w969_stats_json() + "}";
    }
    all += "]}";
    if (FILE* f = fopen(argv[7], "w")) {
        fputs(all.c_str(), f);
        fclose(f);
    }
    if (FILE* f = fopen(argv[6], "wb")) {
        const int w = w969_image_width(), h = w969_image_height(), c = w969_image_channels();
        fprintf(f, "P6\n%d %d\n255\n", w, h);
        const uint8_t* data = w969_image_data();
        for (int i = 0; i < w * h; ++i) {
            fwrite(data + static_cast<size_t>(i) * c, 1, 3, f);
        }
        fclose(f);
    }
    w969_free();
    return 0;
}
#endif
