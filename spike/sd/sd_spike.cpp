// Feasibility-spike harness for llamadart#780: one C surface over
// stable-diffusion.cpp that builds natively and with Emscripten, so the same
// load/generate/measure path runs on Metal, native CPU, wasm CPU and WebGPU.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "ggml.h"
#include "stable-diffusion.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#include <emscripten/heap.h>
#include <emscripten/wasmfs.h>
#define SPIKE_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define SPIKE_EXPORT
#endif

extern "C" {
// Defined in the spike's ggml-backend.cpp patch; absent when it is not applied.
__attribute__((weak)) const char* ggml_spike_sched_stats_json(void);
__attribute__((weak)) void ggml_spike_sched_stats_reset(void);
__attribute__((weak)) void ggml_spike_sched_stats_enable(int enabled);
// Defined in the spike's stable-diffusion.cpp patch.
__attribute__((weak)) void sd_spike_set_group_norm_mode(int mode);
}

namespace {

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

struct OpStat {
    int64_t count = 0;
    double ms     = 0;
    int64_t elems = 0;
};

sd_ctx_t* g_ctx = nullptr;
std::string g_phase = "load";
std::map<std::string, std::map<std::string, OpStat>> g_ops;
std::map<std::string, double> g_marks;
double g_t0        = 0;
double g_node_t0   = 0;
bool g_verbose     = false;
bool g_instrument  = false;
int g_cond_cache   = 0;
std::string g_taesd_path;
bool g_auto_fit = true;
sd_image_t* g_images = nullptr;
int g_image_count    = 0;
std::string g_json;
std::string g_last_log;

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
        g_last_log = text;
    }
    if (strstr(text, "get_learned_condition completed") != nullptr) {
        mark("text_encode_done");
        g_phase = "unet";
    } else if (strstr(text, "sampling completed") != nullptr) {
        mark("unet_done");
        g_phase = "vae_decode";
    } else if (strstr(text, "decode_first_stage completed") != nullptr) {
        mark("vae_decode_done");
        g_phase = "post";
    }
}

bool on_eval(struct ggml_tensor* t, bool ask, void*) {
    if (ask) {
        g_node_t0 = now_ms();
        return true;
    }
    const double elapsed = now_ms() - g_node_t0;
    std::string key      = ggml_op_desc(t);
    key += "|";
    key += ggml_type_name(t->type);
    for (int i = 0; i < 2; ++i) {
        key += "|";
        key += t->src[i] != nullptr ? ggml_type_name(t->src[i]->type) : "-";
    }
    OpStat& stat = g_ops[g_phase][key];
    stat.count += 1;
    stat.ms += elapsed;
    stat.elems += ggml_nelements(t);
    return true;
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

}  // namespace

extern "C" {

SPIKE_EXPORT void sdspike_set_verbose(int verbose) {
    g_verbose = verbose != 0;
}

// 0 runs the text encoder on every generation; stable-diffusion.cpp's default is 4.
SPIKE_EXPORT void sdspike_set_conditioning_cache(int size) {
    g_cond_cache = size;
}

// stable-diffusion.cpp's automatic device/disk placement of weights; on by default.
SPIKE_EXPORT void sdspike_set_auto_fit(int enabled) {
    g_auto_fit = enabled != 0;
}

// Decodes with a separate TAESD file instead of the checkpoint's VAE.
SPIKE_EXPORT void sdspike_set_taesd_path(const char* path) {
    g_taesd_path = path != nullptr ? path : "";
}

// 0 = GGML_OP_GROUP_NORM, 1 = reshape + GGML_OP_NORM. Set before loading.
SPIKE_EXPORT void sdspike_set_group_norm_mode(int mode) {
    if (sd_spike_set_group_norm_mode != nullptr) {
        sd_spike_set_group_norm_mode(mode);
    }
}

SPIKE_EXPORT const char* sdspike_system_info() {
    return sd_get_system_info();
}

// instrument=1 evaluates every graph node on its own and times it, which only
// works when one backend runs the whole graph (CPU).
SPIKE_EXPORT int sdspike_load(const char* model_path, const char* backend, int n_threads, int instrument) {
    sd_set_log_callback(on_log, nullptr);
    g_instrument = instrument != 0;
    sd_set_backend_eval_callback(g_instrument ? on_eval : nullptr, nullptr);
    g_ops.clear();
    g_marks.clear();
    g_phase = "load";
    g_t0    = now_ms();

    sd_ctx_params_t params;
    sd_ctx_params_init(&params);
    params.model_path = model_path;
    if (backend != nullptr && backend[0] != '\0') {
        params.backend = backend;
    }
    if (n_threads > 0) {
        params.n_threads = n_threads;
    }
    // Matches llamadart's applyStableDiffusionContextParams.
    if (!g_taesd_path.empty()) {
        params.taesd_path = g_taesd_path.c_str();
    }
    params.auto_fit                = g_auto_fit;
    params.eager_load              = true;
    params.conditioning_cache_size = g_cond_cache;
    g_ctx             = new_sd_ctx(&params);
    mark("load_done");
    return g_ctx != nullptr ? 0 : 1;
}

SPIKE_EXPORT int sdspike_generate(const char* prompt, int seed, int steps, int width, int height) {
    if (g_ctx == nullptr) {
        return 2;
    }
    if (g_images != nullptr) {
        free_sd_images(g_images, g_image_count);
        g_images      = nullptr;
        g_image_count = 0;
    }
    g_ops.clear();
    g_marks.clear();
    g_phase = "text_encode";
    if (ggml_spike_sched_stats_reset != nullptr) {
        ggml_spike_sched_stats_reset();
    }
    g_t0 = now_ms();

    sd_img_gen_params_t params;
    sd_img_gen_params_init(&params);
    params.prompt                        = prompt;
    params.negative_prompt               = "";
    params.width                         = width;
    params.height                        = height;
    params.seed                          = seed;
    params.batch_count                   = 1;
    params.sample_params.sample_steps    = steps;
    params.sample_params.guidance.txt_cfg = 1.0f;

    const bool ok = generate_image(g_ctx, &params, &g_images, &g_image_count);
    mark("generate_done");
    return ok && g_images != nullptr && g_image_count > 0 && g_images[0].data != nullptr ? 0 : 3;
}

SPIKE_EXPORT const uint8_t* sdspike_image_data() {
    return g_images != nullptr ? g_images[0].data : nullptr;
}
SPIKE_EXPORT int sdspike_image_width() {
    return g_images != nullptr ? static_cast<int>(g_images[0].width) : 0;
}
SPIKE_EXPORT int sdspike_image_height() {
    return g_images != nullptr ? static_cast<int>(g_images[0].height) : 0;
}
SPIKE_EXPORT int sdspike_image_channels() {
    return g_images != nullptr ? static_cast<int>(g_images[0].channel) : 0;
}

SPIKE_EXPORT const char* sdspike_last_error() {
    return g_last_log.c_str();
}

SPIKE_EXPORT void sdspike_sched_stats_enable(int enabled) {
    if (ggml_spike_sched_stats_enable != nullptr) {
        ggml_spike_sched_stats_enable(enabled);
    }
}

SPIKE_EXPORT const char* sdspike_stats_json() {
    std::string out = "{\"marks_ms\":{";
    bool first      = true;
    for (const auto& [name, value] : g_marks) {
        out += first ? "" : ",";
        first = false;
        append_json_string(out, name);
        out += ":" + std::to_string(value);
    }
    out += "},\"ops\":{";
    first = true;
    for (const auto& [phase, ops] : g_ops) {
        out += first ? "" : ",";
        first = false;
        append_json_string(out, phase);
        out += ":{";
        bool first_op = true;
        for (const auto& [key, stat] : ops) {
            out += first_op ? "" : ",";
            first_op = false;
            append_json_string(out, key);
            out += ":{\"count\":" + std::to_string(stat.count) + ",\"ms\":" + std::to_string(stat.ms) +
                   ",\"elems\":" + std::to_string(stat.elems) + "}";
        }
        out += "}";
    }
    out += "}";
    if (ggml_spike_sched_stats_json != nullptr) {
        out += ",\"sched\":";
        out += ggml_spike_sched_stats_json();
    }
#ifdef __EMSCRIPTEN__
    out += ",\"wasm_heap_bytes\":" + std::to_string(emscripten_get_heap_size());
#endif
    out += "}";
    g_json = out;
    return g_json.c_str();
}

#ifdef __EMSCRIPTEN__
SPIKE_EXPORT int sdspike_mount_opfs(const char* mount_point) {
    backend_t opfs = wasmfs_create_opfs_backend();
    if (opfs == nullptr) {
        return 1;
    }
    return wasmfs_create_directory(mount_point, 0777, opfs) == 0 ? 0 : 2;
}
#endif

SPIKE_EXPORT void sdspike_free() {
    if (g_images != nullptr) {
        free_sd_images(g_images, g_image_count);
        g_images      = nullptr;
        g_image_count = 0;
    }
    if (g_ctx != nullptr) {
        free_sd_ctx(g_ctx);
        g_ctx = nullptr;
    }
}

}  // extern "C"

#ifndef __EMSCRIPTEN__
// sd_spike <model> <backend|""> <threads> <instrument 0|1> <runs> <out.ppm> <stats.json> [prompt]
int main(int argc, char** argv) {
    if (argc < 8) {
        fprintf(stderr, "usage: %s model backend threads instrument runs out.ppm stats.json [prompt]\n", argv[0]);
        return 64;
    }
    const char* prompt = argc > 8 ? argv[8] : "a red fox in autumn leaves";
    sdspike_set_verbose(getenv("SDSPIKE_VERBOSE") != nullptr);
    sdspike_sched_stats_enable(getenv("SDSPIKE_SCHED_STATS") != nullptr);
    if (const char* fit = getenv("SDSPIKE_AUTO_FIT")) {
        sdspike_set_auto_fit(atoi(fit));
    }
    if (const char* taesd = getenv("SDSPIKE_TAESD")) {
        sdspike_set_taesd_path(taesd);
    }
    if (const char* mode = getenv("SDSPIKE_GN_MODE")) {
        sdspike_set_group_norm_mode(atoi(mode));
    }
    if (const char* cache = getenv("SDSPIKE_COND_CACHE")) {
        sdspike_set_conditioning_cache(atoi(cache));
    }
    const double load_start = now_ms();
    if (sdspike_load(argv[1], argv[2], atoi(argv[3]), atoi(argv[4])) != 0) {
        fprintf(stderr, "load failed: %s\n", sdspike_last_error());
        return 1;
    }
    const double load_ms = now_ms() - load_start;
    std::string all      = "{\"load_ms\":" + std::to_string(load_ms) + ",\"runs\":[";
    const int runs       = atoi(argv[5]);
    for (int i = 0; i < runs; ++i) {
        const double start = now_ms();
        const int rc       = sdspike_generate(prompt, 42, 1, 512, 512);
        const double total = now_ms() - start;
        if (rc != 0) {
            fprintf(stderr, "generate failed rc=%d: %s\n", rc, sdspike_last_error());
            return 1;
        }
        fprintf(stderr, "run %d: %.1f ms\n", i, total);
        all += i == 0 ? "" : ",";
        all += "{\"total_ms\":" + std::to_string(total) + ",\"stats\":" + sdspike_stats_json() + "}";
    }
    all += "]}";
    if (FILE* f = fopen(argv[7], "w")) {
        fputs(all.c_str(), f);
        fclose(f);
    }
    if (FILE* f = fopen(argv[6], "wb")) {
        const int w = sdspike_image_width(), h = sdspike_image_height(), c = sdspike_image_channels();
        fprintf(f, "P6\n%d %d\n255\n", w, h);
        const uint8_t* data = sdspike_image_data();
        for (int i = 0; i < w * h; ++i) {
            fwrite(data + static_cast<size_t>(i) * c, 1, 3, f);
        }
        fclose(f);
    }
    sdspike_free();
    return 0;
}
#endif
