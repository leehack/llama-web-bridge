// Reviewed facts behind cmake/asyncify_remove.cmake, checked by
// verify_asyncify_remove.mjs against the module Binaryen hands to --asyncify.
// Every name is a wasm function name (demangled C++), `*` matches any text.

// Imports that suspend: `-sASYNCIFY_IMPORTS` in the link line minus the
// invoke_* wrappers, which only forward to a table function.
export const ASYNC_IMPORTS = ['env.emwgpuWaitAny', 'env._llamadart_js_model_fs_read_async'];

// Emscripten's own asyncify-imports list; one of these appearing means a new
// way to suspend that the audits below know nothing about.
export const KNOWN_ASYNC_IMPORT_PATTERNS = [
  '*.__asyncjs__*', '*.emscripten_promise_await*', '*._wasmfs_opfs_*', '*.emscripten_idb_*',
  '*.emscripten_sleep', '*.emscripten_wget_data', '*.emscripten_scan_registers', '*.emscripten_fiber_swap',
];

// Dispatchers that reach an async import through a backend or filesystem
// function table, which the static call graph cannot see.
export const BOUNDARIES = [
  'llama_decode', 'llama_encode', 'llama_process',
  'ggml_backend_tensor_get', 'ggml_backend_tensor_set', 'ggml_backend_tensor_memset', 'ggml_backend_tensor_copy',
  'ggml_backend_buffer_free', 'ggml_backend_buft_alloc_buffer', 'ggml_backend_synchronize',
  'ggml_backend_graph_compute_async', 'ggml_backend_event_synchronize', 'ggml_backend_sched_synchronize',
  'ggml_backend_sched_graph_compute', 'ggml_backend_sched_graph_compute_async',
  'fread', 'read', '__wasi_fd_read', 'wasmfs::DataFile::Handle::read(*',
];

// Families that must keep their Asyncify instrumentation.
export const RETAINED = [
  'common_speculative*', 'llama_model_*::load_arch_tensors*', 'mtmd_graph_*', 'llama_sampler_*', 'llm_graph_input_*',
  'wuffs_*', 'ma_*', 'pre_wgsl::*', 'gguf_*', 'llama_kv_*', 'llama_memory*', 'ggml_backend_cpu_*',
  'std::__2::__shared_weak_count::__release_weak()', '_emscripten_thread_exit', 'emscripten_futex_wait',
];

// Retained functions that only exist when the core has pthreads, and the
// reviewed audits that therefore have no call site in a single-thread core.
export const ABSENT_OK = ['_emscripten_thread_exit', 'emscripten_futex_wait'];

// Names and prefixes no denylist pattern may overlap, even with a pattern that
// matches no function today: a new upstream function with a matching name would
// lose its instrumentation. These are the dispatchers into a backend or the
// model loader, the sampler and speculative drivers, the memory/KV cache, the
// GGUF reader and the WebGPU backend, plus everything in RETAINED and BOUNDARIES.
export const FORBIDDEN_REMOVALS = [
  ...BOUNDARIES,
  ...RETAINED,
  'llama_sampler_*', 'llama_decode*', 'llama_encode*', 'llama_process*', 'llama_context::*', 'llama_init_from_*',
  'llama_model_load*', 'llama_model_loader*', 'llama_state_*', 'llama_adapter_*', 'llama_batch*', 'llama_kv_*', 'llama_memory*',
  'gguf_*', 'ggml_backend_*', 'ggml_gallocr_*', 'ggml_webgpu_*', 'wgpu*', 'emwgpu*', 'common_*',
  'mtmd_init*', 'mtmd_context*', 'mtmd_encode*', 'mtmd_helper_eval*', 'mtmd_helper_decode*', 'mtmd_helper_bitmap_init*',
  'mtmd_graph_*', 'mtmd_subcontext*', 'mtmd_model_load*', '_llamadart_*', 'llamadart_*',
  'fread', 'fgets', 'fgetc', 'read', 'pread*', '__wasi_fd_read', '__wasi_fd_pread', 'emscripten_futex_wait', 'emscripten_sleep',
  'emscripten_proxy_*', 'emscripten_promise_*', 'wasmfs::*::read*', 'wasmfs::*::pread*',
];

const GRAPH_CODE = [
  'llama_model_*::build_arch_graph*', 'llama_model_*::graph*', 'llm_build_*', 'llm_graph_context::*', 'llm_graph_result::*',
];

// One entry per kind of indirect call (`call_indirect`, or the `invoke_*`
// trampolines that wrap one) the removed code can make. `in` names the
// functions that make it, `sig` and `index` narrow it (`index` summarizes the
// table-index expression: `load@8(load@0(L))` is a vtable slot, `L` a function
// pointer held in a local), and `targets` is the reviewed set of callees; the
// verifier then walks those targets as well. `family: true` widens one entry
// over every signature for library code whose dispatch is a closed class
// hierarchy (libc++ regex, std::function, wasmfs files). `requires` ties an
// entry to a NEVER_CALLED guard when the reason is "nothing installs this".
export const INDIRECT_AUDITS = [
  {
    id: 'graph-owned-objects', kind: 'call_indirect', sig: '(param i32)', index: 'load@4(load@0(L))',
    in: [...GRAPH_CODE, 'std::__2::vector<std::__2::unique_ptr<llm_graph_input_i*', 'std::__2::unique_ptr<llm_graph_input_i*'],
    targets: [
      'llm_graph_input_*::~llm_graph_input_*()*', 'llm_graph_result::~llm_graph_result()*',
      'llm_graph_context::~llm_graph_context()*', 'llama_model_*::graph*::~graph*',
    ],
    reason: 'Graph code deletes graph objects and graph inputs through their virtual destructors.',
  },
  {
    id: 'rope-params', kind: 'call_indirect', sig: '(param i32 i32 i32 i32)', index: 'load@*(load@0(L))',
    in: ['llm_graph_context::build_rope*', 'llama_model::get_rope_params_indexer*'],
    targets: ['llama_model*::get_rope_params*'],
    reason: 'build_rope reads the architecture RoPE parameters through the virtual llama_model::get_rope_params*.',
  },
  {
    id: 'graph-callback', kind: 'call_indirect', sig: '(param i32 i32 i32 i32 i32)', index: 'load@24(load@0(L))',
    in: ['std::__2::function<void (llama_ubatch const&, ggml_tensor*, char const*, int)>::operator()*'],
    targets: ['std::__2::__function::__func<llama_context::graph_get_cb() const::$_0,*::operator()(*'],
    reason: 'The only llm_graph_cb value is llama_context::graph_get_cb, which names tensors and assigns them to a scheduler backend.',
  },
  {
    id: 'cpu-vec-dot', kind: 'call_indirect', sig: '(param i32 i32 i32 i32 i32 i32 i32 i32)', index: 'L',
    in: ['ggml_graph_compute_thread', 'ggml_compute_forward_*'],
    targets: ['ggml_vec_dot_*'],
    reason: 'type_traits_cpu[type].vec_dot holds only ggml_vec_dot_* kernels.',
  },
  {
    id: 'cpu-row-conversion', kind: 'call_indirect', sig: '(param i32 i32 i64)', index: 'L',
    in: ['ggml_graph_compute_thread', 'ggml_compute_forward_*', 'ggml::cpu::repack::tensor_traits<*'],
    targets: ['quantize_row_*', 'dequantize_row_*', 'ggml_cpu_fp32_to_*', 'ggml_fp16_to_fp32_row', 'ggml_fp32_to_fp16_row', 'ggml_bf16_to_fp32_row'],
    reason: 'from_float and to_float in the type traits hold only row conversion kernels.',
  },
  {
    id: 'cpu-triangle-predicate', kind: 'call_indirect', sig: '(param i32 i32) (result i32)', index: 'L',
    in: ['ggml_graph_compute_thread'],
    targets: ['void ggml_compute_forward_tri_t<*'],
    reason: 'ggml_compute_forward_tri passes one of its own comparison lambdas.',
  },
  {
    id: 'cpu-extra-traits', kind: 'call_indirect', sig: '(param i32 i32 i32) (result i32)', index: 'load@12(load@0(L))',
    in: ['ggml_graph_compute_thread'],
    targets: ['ggml::cpu::repack::tensor_traits<*>::compute_forward*'],
    reason: 'The only CPU extra buffer type in these cores is the repack buffer; its traits run the repack kernels.',
  },
  {
    id: 'cpu-custom-op', kind: 'call_indirect', sig: '(param i32 i32 i32 i32)', index: 'L',
    in: ['ggml_graph_compute_thread'], targets: [], requires: ['internal-custom-ops-only'],
    reason: 'A GGML_OP_CUSTOM node calls a function pointer only when its builder passed one, and every builder in the module passes NULL (an internal op).',
  },
  {
    id: 'cpu-internal-op', kind: 'call_indirect', sig: '(param i32 i32)', index: 'L',
    in: ['ggml_graph_compute_thread'],
    targets: ['ggml_compute_forward_internal_saxpy*', 'ggml_compute_forward_top_k_rows*'],
    reason: 'A GGML_OP_CUSTOM node without a function pointer runs the ggml_internal_ops entry named by its userdata; both entries are CPU kernels.',
  },
  {
    id: 'cpu-map-custom-op', kind: 'call_indirect', in: ['ggml_graph_compute_thread'], index: 'load@60(L)',
    targets: [], requires: ['no-map-custom-ops'],
    reason: 'GGML_OP_MAP_CUSTOM1-3 nodes exist only when ggml_map_custom1-3 runs, and nothing in the module calls them.',
  },
  {
    id: 'cpu-abort-callback', kind: 'call_indirect', sig: '(param i32) (result i32)', index: 'L',
    in: ['ggml_graph_compute_thread'],
    targets: ['(anonymous namespace)::should_abort_callback(void*)*'],
    reason: 'The bridge installs should_abort_callback as the only llama_context abort callback.',
  },

  {
    id: 'graph-backend-queries', kind: 'call_indirect', sig: '(param i32 i32) (result i32)', index: 'load@36(L)',
    in: ['ggml_backend_supports_op'],
    targets: ['ggml_backend_cpu_device_supports_op*', 'ggml_backend_webgpu_device_supports_op*'],
    reason: 'ggml_backend_supports_op asks a CPU or WebGPU device whether it runs an op; neither answer touches the GPU queue.',
  },
  {
    id: 'moe-cache-offload-op', kind: 'call_indirect', sig: '(param i32 i32) (result i32)', index: 'L',
    in: ['llama_moe_cache::impl::offloads*'], targets: [], requires: ['no-device-offload-op'],
    reason: 'offloads() inlines ggml_backend_offload_op, which calls the device offload_op only when one is set; the CPU, WebGPU and meta devices leave it null.',
  },
  {
    id: 'device-type', kind: 'call_indirect', sig: '(param i32) (result i32)', index: 'load@12(L)',
    in: ['ggml_backend_dev_type'], targets: ['ggml_backend_*_device_get_type*'],
    reason: 'Device get_type callbacks return a constant. Binaryen folds the CPU and WebGPU ones into other constant functions, so only the meta device callback keeps its name.',
  },
  {
    id: 'cpu-proc-address', kind: 'call_indirect', sig: '(param i32 i32) (result i32)', index: 'L',
    in: ['ggml_backend_reg_get_proc_address'], targets: ['ggml_backend_cpu_get_proc_address*'],
    reason: 'Only the CPU registration installs get_proc_address; it compares the name and returns a function address.',
  },
  {
    id: 'moe-cache-cpu-extra-bufts', kind: 'call_indirect', sig: '(param i32) (result i32)', index: 'L',
    in: ['(anonymous namespace)::llama_moe_cache_is_cpu_weight*'], targets: ['ggml_backend_cpu_device_get_extra_buffers_type*'],
    reason: 'is_cpu_weight inlines llama_moe_cache_is_cpu_extra_buft, which calls the "ggml_backend_dev_get_extra_bufts" entry of the CPU registration.',
  },
  {
    id: 'buffer-is-host', kind: 'call_indirect', sig: '(param i32) (result i32)', index: 'L',
    in: ['ggml_backend_buffer_is_host', 'ggml_backend_buft_is_host'],
    targets: ['ggml_backend_meta_buffer_type_is_host*'],
    reason: 'Only the meta buffer type installs an is_host callback; the CPU and WebGPU buffer types leave it null.',
  },
  {
    id: 'memory-context-queries', kind: 'call_indirect', sig: '(param i32) (result i32)', index: 'load@16(load@0(L))',
    in: ['llama_memory_recurrent_context::get_rs_in_place*'],
    targets: ['llama_*context::get_ubatch*'],
    reason: 'get_rs_in_place reads the current ubatch through the virtual llama_memory_context_i::get_ubatch.',
  },
  {
    id: 'kv-context-position', kind: 'call_indirect', sig: '(param i32 i32) (result i32)', index: 'load@52(load@0(L))',
    in: ['llama_kv_cache_msa_context::get_n_pos*', 'llama_kv_cache*::seq_pos_max*', 'llama_memory_*::seq_pos_max*'],
    targets: ['llama_kv_cache*::seq_pos_max*', 'llama_memory_*::seq_pos_max*'],
    reason: 'get_n_pos asks the cache for the highest position of each sequence through llama_memory_i::seq_pos_max.',
  },
  {
    id: 'log-callback', kind: 'call_indirect', sig: '(param i32 i32 i32)', index: 'load@0(#*)',
    in: ['ggml_log_internal', 'llama_log_internal*', 'mtmd_log_internal*', 'mtmd_helper_logger::log*'],
    targets: [
      '(anonymous namespace)::webgpu_log_callback*', '(anonymous namespace)::init_failure_log::capture*', 'llama_log_callback_default*',
      'mtmd_log_callback_default*', 'mtmd_helper_logger::*', '*stub_log_callback*',
    ],
    optionalTargets: ['mtmd_log_callback_default*', 'mtmd_helper_logger::*', '*stub_log_callback*'],
    reason: 'Log sinks are the bridge callback, the speculative init capture and llama.cpp default callbacks, which format into memory or the console.',
  },
  {
    id: 'stdio-write', kind: 'call_indirect', sig: '(param i32 i32 i32) (result i32)', index: 'load@36(L)',
    in: ['__vfprintf_internal', '__fwritex', 'fflush', '__toread', '__overflow'],
    targets: ['__stdio_write*', 'sn_write*'],
    reason: 'FILE write callbacks are the console writer and the snprintf memory writer.',
  },
  {
    id: 'stdio-overflow-write', kind: 'call_indirect', sig: '(param i32 i32 i32) (result i32)', index: 'load@0(#*)',
    in: ['__overflow'], targets: ['__stdio_write*', 'sn_write*'],
    reason: 'putc on stdout or stderr ends in the console writer.',
  },
  {
    id: 'stdio-seek', kind: 'call_indirect', sig: '(param i32 i64 i32) (result i64)', index: 'load@*(L)',
    in: ['fflush'], targets: ['__stdio_seek*', '__emscripten_stdout_seek*'],
    reason: 'fflush seeks a read stream back with the FILE seek callback, a plain lseek.',
  },
  {
    id: 'stdio-string-read', kind: 'call_indirect', sig: '(param i32 i32 i32) (result i32)', index: 'load@32(L)',
    in: ['__shgetc'], targets: ['string_read*'],
    reason: 'The number scanner reads memory-backed FILEs only (strtod, sscanf); a fd-backed FILE never reaches __shgetc from removed code.',
  },
  {
    id: 'printf-float', kind: 'call_indirect', sig: '(param i32 f64 i32 i32 i32 i32 i32) (result i32)', index: 'L',
    in: ['printf_core'], targets: ['fmt_fp*'],
    reason: 'printf_core receives fmt_fp as its float formatter.',
  },
  {
    id: 'printf-long-double', kind: 'call_indirect', sig: '(param i32 i32)', index: 'L',
    in: ['pop_arg'], targets: ['pop_arg_long_double*'],
    reason: 'Emscripten musl passes pop_arg_long_double into pop_arg for long double arguments.',
  },
  {
    id: 'new-handler', kind: 'call_indirect', sig: '', index: 'L', in: ['operator new(unsigned long)'], targets: [], requires: ['no-new-handler'],
    reason: 'No code installs a new_handler, so operator new never calls one.',
  },
  {
    id: 'abort-callback-unset', kind: 'call_indirect', sig: '(param i32)', index: 'L', in: ['ggml_abort'], targets: [], requires: ['no-abort-callback'],
    reason: 'ggml_abort calls g_abort_callback only after ggml_set_abort_callback, which nothing calls.',
  },
  {
    id: 'libcxx-regex', kind: 'call_indirect', family: true, index: 'load@*(load@0(L))',
    in: ['*regex*', '*__bracket_expression*', '*std::__2::__wrap_iter*', 'std::__2::locale::__imp::*', 'std::__2::__*<char>::__exec(*', 'std::__2::__*<wchar_t>::__exec(*'],
    targets: ['std::__2::ctype<*>::do_*', 'std::__2::collate<*>::do_*', 'std::__2::__*<char>::__exec(*', 'std::__2::__*<wchar_t>::__exec(*', 'std::__2::__*<char>::__exec_split(*', 'std::__2::__empty_state<*>::~__empty_state()*', 'std::__2::__loop<*>::~__loop()*'],
    reason: 'libc++ regex dispatches only through its own node, facet and shared-count virtuals.',
  },
  {
    id: 'owned-object-destructors', kind: 'call_indirect', family: true, sig: '(param i32)', index: 'load@*(load@0(L))',
    in: [
      '*::~*', 'std::__2::__shared_ptr_*::__on_zero_shared*', 'llama_vocab::impl::tokenize*', 'llama_grammar_init_impl*', 'unicode_regex_split*',
      'std::__2::shared_ptr*', 'void std::__2::shared_ptr*', 'std::__2::unique_ptr*', 'std::__2::__shared_weak_count::__release_weak*',
      'nlohmann::*', '*nlohmann::json_abi_v3_12_0::*', 'std::__2::__function::__value_func*',
    ],
    targets: [
      'llm_graph_input_*::~llm_graph_input_*()*', 'llama_kv_cache*_context::~llama_kv_cache*_context()*',
      'llama_memory_*context::~llama_memory_*context()*', 'llm_tokenizer_*::~llm_tokenizer_*()*',
      'std::__2::__empty_state<*>::~__empty_state()*', 'std::__2::__loop<*>::~__loop()*',
      'std::__2::__shared_ptr_pointer<std::__2::__empty_state<*', 'std::__2::__shared_ptr_emplace<nlohmann::*',
      'std::__2::__shared_ptr_emplace<llama_ubatch::data_t*', 'std::__2::__shared_ptr_emplace<std::__2::vector<*',
    ],
    reason: 'Objects built inside removed code are released through virtual destructors and shared_ptr control blocks of types that only free memory.',
  },
  {
    id: 'std-function-calls', kind: 'call_indirect', family: true, index: 'load@24(load@0(L))',
    index64: 'load@48(load@0(L))',
    in: ['std::__2::function<*', 'std::__2::__function::__value_func<*>::operator()(*', 'llm_graph_context::build_rs*', 'emscripten::ProxyingQueue::runWithCtx*'],
    targets: ['std::__2::__function::__func<*>::operator()(*'],
    reason: 'Calling a std::function runs operator() of the __func wrapper stored in it (vtable slot 6); every wrapper of a matching signature is checked for async reach.',
  },
  {
    id: 'std-function-copies', kind: 'call_indirect', family: true,
    index: ['load@8(load@0(L))', 'load@12(load@0(L))', 'load@16(load@0(L))'],
    index64: ['load@16(load@0(L))', 'load@24(load@0(L))', 'load@24(load@8(L))', 'load@32(load@0(L))'],
    in: ['*std::__2::__function::__value_func*', '*nlohmann::json_abi_v3_12_0::*'],
    targets: [
      'std::__2::__function::__func<*>::__clone() const', 'std::__2::__function::__func<*>::__clone(std::__2::__function::__base<*>*) const',
      'std::__2::__function::__func<*>::destroy()*',
    ],
    reason: 'Copying, moving or swapping a std::function calls __clone or destroy on its __func wrapper (vtable slots 2 to 4); the memory64 swap also loads a wrapper vtable from the second word. A wrapper whose call signature matches __clone() is not a target.',
  },
  {
    id: 'error-category-message', absentOk: true, kind: 'call_indirect', sig: '(param i32 i32 i32)', index: 'load@24(load@0(L))',
    in: ['std::__2::error_code::message*', 'std::__2::(anonymous namespace)::make_error_str*'],
    targets: ['std::__2::__*_category::message(*'],
    reason: 'Error categories build their message text in memory.',
  },
  {
    id: 'cpu-extra-supports-op', kind: 'call_indirect', sig: '(param i32 i32 i32) (result i32)', index: 'load@8(load@0(L))',
    in: ['ggml_backend_cpu_device_supports_op*'], targets: ['ggml::cpu::repack::extra_buffer_type::supports_op*'],
    reason: 'The repack extra buffer type is the only CPU extra buffer type; its supports_op only inspects tensors.',
  },
  {
    id: 'cpu-extra-get-traits', kind: 'call_indirect', sig: '(param i32 i32) (result i32)', index: 'load@12(load@0(L))',
    in: ['ggml_graph_compute_thread'], targets: ['ggml::cpu::repack::extra_buffer_type::get_tensor_traits*'],
    reason: 'The repack extra buffer type is the only CPU extra buffer type; get_tensor_traits only inspects tensors.',
  },
  {
    id: 'json-write-character', kind: 'call_indirect', sig: '(param i32 i32)', index: ['load@0(load@0(L))', 'load@0(L)'],
    in: ['*nlohmann::json_abi_v3_12_0::detail::serializer<*', '*nlohmann::json_abi_v3_12_0::basic_json<*'],
    targets: ['nlohmann::json_abi_v3_12_0::detail::output_string_adapter<*>::write_character(*'],
    reason: 'The serializer writes through output_string_adapter, the only output adapter the module instantiates.',
  },
  {
    id: 'json-write-characters', kind: 'call_indirect', sig: '(param i32 i32 i32)', index: ['load@4(load@0(L))', 'load@4(L)', 'L'],
    in: ['*nlohmann::json_abi_v3_12_0::detail::serializer<*', '*nlohmann::json_abi_v3_12_0::basic_json<*'],
    targets: ['nlohmann::json_abi_v3_12_0::detail::output_string_adapter<*>::write_characters(*'],
    reason: 'The serializer writes through output_string_adapter, the only output adapter the module instantiates.',
  },
  {
    id: 'std-function-destroy', kind: 'call_indirect', sig: '(param i32)', index: 'load@0(add(load@0(L)L))',
    index64: 'load@0(add(load@0(L)L))',
    in: ['*'], targets: ['std::__2::__function::__func<*>::destroy()*', 'std::__2::__function::__func<*>::destroy_deallocate()*'],
    reason: 'A std::function destructor calls destroy on an inline target and destroy_deallocate on a heap target, selecting the vtable slot at run time. A one-parameter virtual call through a run-time offset (a pointer to member function) would share the shape; none exists in the closure today, and the verifier would still follow these targets only.',
  },
  {
    id: 'tokenizer-sessions', kind: 'invoke', sig: '(param i32 i32 i32)',
    in: ['llama_vocab::impl::tokenize*'], targets: ['llm_tokenizer_*_session::tokenize(*'],
    reason: 'llama_vocab::impl::tokenize hands the text to the tokenizer session of the vocabulary type.',
  },
  {
    id: 'terminate-handler', kind: 'invoke', sig: '', in: ['std::terminate*'], targets: ['abort'], requires: ['no-terminate-handler'],
    reason: 'No code installs a terminate handler, so std::terminate calls abort.',
  },
  {
    id: 'locale-once', kind: 'invoke', sig: '(param i32)', in: ['std::__2::__call_once*'],
    targets: ['void std::__2::__call_once_proxy*locale::id::__get()*'],
    reason: 'Removed code reaches call_once only through std::locale::id::__get.',
  },
  {
    id: 'proxy-tasks', absentOk: true, kind: 'call_indirect', sig: '(param i32)', index: ['L', 'load@4(L)'],
    in: ['em_task_queue_execute*', 'em_task_queue_cancel*', '_emscripten_thread_exit*'],
    targets: ['call_with_ctx', 'cancel_ctx', 'run_js_func', 'proxied_raise', 'receive_notification', 'cancel_notification'],
    reason: 'emscripten_proxy_* enqueue only these task wrappers; a thread waiting on a contended static initializer runs them from futex_wait.',
  },
  {
    id: 'wasmfs-files', kind: 'call_indirect', family: true, index: ['load@*(load@0(L))', 'load@*(load@16(L))'],
    optionalTargets: ['(anonymous namespace)::SharedFetchFile::write(*', '(anonymous namespace)::SharedFetchFile::~*'],
    in: [
      '*wasmfs::*', '(anonymous namespace)::SharedFetchFile::*', '(anonymous namespace)::ChunkedJsModelFile::*', 'writeAtOffset*', '__wasi_fd_seek*', '__wasi_fd_write*',
      'std::__2::__shared_ptr_emplace<(anonymous namespace)::*'],
    targets: [
      'wasmfs::*::write(unsigned char const*, *', '(anonymous namespace)::ChunkedJsModelFile::write(*', '(anonymous namespace)::SharedFetchFile::write(*',
      'wasmfs::*::getSize()*', '(anonymous namespace)::*File::getSize()*', 'wasmfs::*::getTarget() const*',
      'wasmfs::*::~*', '(anonymous namespace)::ChunkedJsModelFile::~*', '(anonymous namespace)::SharedFetchFile::~*',
      'std::__2::__shared_ptr_emplace<wasmfs::*::__on_zero_shared*', 'std::__2::__shared_ptr_emplace<(anonymous namespace)::*::__on_zero_shared*',
    ],
    reason: 'Console and memory writes go through wasmfs file objects; none of their write, size or release methods waits on an async import.',
  },
  {
    id: 'json-adapter-release', kind: 'call_indirect', sig: '(param i32) (result i32)', index: 'load@8(load@12(L))',
    in: ['std::__2::__shared_ptr_emplace<nlohmann::*'], targets: ['std::__2::__shared_ptr_emplace<nlohmann::*'],
    reason: 'The control block destroys its own output_string_adapter, whose virtual destructor is folded into the control block.',
  },
  {
    id: 'heap-block-release', kind: 'call_indirect', sig: '(param i32)', index: 'load@0(L)',
    in: ['llamadart_webgpu::HeapModelBlocks::*'], targets: ['emscripten_builtin_free'],
    reason: 'heap_model_blocks() builds HeapModelBlocks with the default std::free release function.',
  },
  {
    id: 'proxy-task-callbacks', absentOk: true, kind: 'call_indirect', sig: '(param i32 i32)', index: 'load@0(L)',
    in: ['call_with_ctx'],
    targets: ['emscripten::ProxyingQueue::runWithCtx(*', 'run_js_func_with_ctx', 'call_then_finish_task'],
    reason: 'emscripten_proxy_* hand wrapper callbacks to the proxying queue; the module builds them from ProxyingQueue::runWithCtx and the JS runner.',
  },
  {
    id: 'log-forward', kind: 'call_indirect', sig: '(param i32 i32 i32)', index: 'L',
    in: ['(anonymous namespace)::init_failure_log::capture*'],
    targets: ['(anonymous namespace)::webgpu_log_callback*', 'llama_log_callback_default*'],
    reason: 'init_failure_log forwards to the callback it replaced, which is the bridge callback or the llama.cpp default.',
  },
  {
    id: 'proxy-sync-task', absentOk: true, kind: 'call_indirect', sig: '(param i32)', index: 'load@0(L)',
    in: ['call_then_finish_task'], targets: ['run_js_func'],
    reason: '_emscripten_run_js_on_main_thread is the only caller of emscripten_proxy_sync, and it passes run_js_func.',
  },
  {
    id: 'signal-handlers', absentOk: true, kind: 'call_indirect', index: ['L', 'load@0(L)'], in: ['raise'], targets: [], requires: ['no-signal-handlers'],
    reason: 'raise reaches a handler only after signal or sigaction installed one, and the module never calls them.',
  },
];
export const EDGE_SUMMARIES = [
  {
    id: 'cpu-repack-device', caller: ['ggml_backend_cpu_repack_buffer_type*', 'ggml::cpu::repack::extra_buffer_type::*'], callee: 'ggml_backend_reg_dev_get',
    targets: ['ggml_backend_cpu_reg_get_device*'],
    reason: 'The repack buffer type asks the CPU registry, never the WebGPU one, for its device.',
  },
  {
    id: 'moe-cache-cpu-device', caller: ['(anonymous namespace)::llama_moe_cache_is_cpu_weight*'], callee: 'ggml_backend_dev_by_type',
    targets: ['ggml_backend_dev_type'], requires: ['model-load-builds-registry'],
    reason: 'ggml_backend_dev_by_type constructs the function-local backend registry on first use, which waits for the WebGPU adapter. is_cpu_weight reaches it only for an expert tensor of a loaded model, and llama_model_load_from_file_impl has called ggml_backend_reg_count() before it loads a tensor, so the registry exists and the call only reads each device type.',
  },
];
export const CLOSED_WORLD = [];
// Direct calls a reason relies on, as a chain of caller -> callee patterns.
export const REQUIRED_CALLS = [
  {
    id: 'model-load-builds-registry',
    chain: ['llama_model_load_from_file_impl*', 'ggml_backend_reg_count', 'ggml_backend_registry::ggml_backend_registry()'],
  },
];
export const NEVER_CALLED = [
  {
    // Builders of internal ops: each passes fun == NULL and the op name as userdata (ggml.h, "Internal ops").
    id: 'internal-custom-ops-only', callees: ['ggml_custom_4d', 'ggml_custom_inplace'],
    allowedCallers: [
      'llama_moe_cache::impl::build_assign*', 'llama_moe_cache::impl::build_book*', 'llama_moe_cache::impl::init_dev*',
      'llm_graph_context::build_moe_ffn*', 'qsa_top_k_rows*',
    ],
  },
  { id: 'no-map-custom-ops', callees: ['ggml_map_custom*'], allowedCallers: [] },
  { id: 'no-device-offload-op', callees: ['ggml_backend_*_device_offload_op*'], allowedCallers: [] },
  { id: 'no-new-handler', callees: ['std::set_new_handler*', 'std::__2::set_new_handler*'], allowedCallers: [] },
  { id: 'no-terminate-handler', callees: ['std::set_terminate*', 'std::__2::set_terminate*'], allowedCallers: [] },
  {
    id: 'no-signal-handlers',
    callees: ['signal', 'sigaction', '__libc_sigaction', '__sigaction', 'bsd_signal', '__sysv_signal', '__syscall_rt_sigaction'],
    allowedCallers: [],
  },
  { id: 'no-abort-callback', callees: ['ggml_set_abort_callback*'], allowedCallers: [] },
];
