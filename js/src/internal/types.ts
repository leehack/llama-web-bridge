// Types shared across bridge modules. Types only: this module has no runtime code.

import type { EmscriptenFs } from './download.ts';

// Logger method names the runtime routes core and bridge output through.
export type LogMethod = 'log' | 'warn' | 'error';

// Emscripten `ccall` argument type names the runtime passes.
export type CcallArgType = 'number' | 'pointer' | 'string' | 'array';

// Emscripten `ccall` argument values: 'array' takes bytes, 'string' may be null.
export type CcallArg = number | string | Uint8Array | null;

// Core exports that take text as UTF-8 bytes and a length instead of a C string.
export type TextBytesExport =
  | 'llamadart_webgpu_tokenize_bytes_to_json'
  | 'llamadart_webgpu_embed_bytes_to_json'
  | 'llamadart_webgpu_score_next_token_bytes_to_json'
  | 'llamadart_webgpu_begin_generation_bytes'
  | 'llamadart_webgpu_begin_generation_multi_end_bytes';

// The Emscripten FS subset the runtime uses, on top of the download helpers'.
export interface LlamaCoreFs extends EmscriptenFs {
  lstat(path: string): unknown;
  readFile(path: string): Uint8Array;
}

// Emscripten pthread pool internals, inspected only as a fallback thread-count
// probe.
export interface LlamaCorePThread {
  unusedWorkers?: unknown;
  runningWorkers?: unknown;
  allocateUnusedWorker?: unknown;
}

// The instantiated llama_webgpu_core module surface the runtime uses. The
// build exports only `FS`, `ccall`, and the bridge's C entry points; the
// optional members are probed before use.
export interface LlamaCoreModule {
  ccall(
    ident: string,
    returnType: 'number',
    argTypes: readonly CcallArgType[],
    args: readonly CcallArg[],
    opts: { async: true },
  ): Promise<number>;
  ccall(
    ident: string,
    returnType: 'number',
    argTypes: readonly CcallArgType[],
    args: readonly CcallArg[],
  ): number;
  ccall(
    ident: string,
    returnType: 'string',
    argTypes: readonly CcallArgType[],
    args: readonly CcallArg[],
  ): string | null;
  ccall(
    ident: string,
    returnType: null,
    argTypes: readonly CcallArgType[],
    args: readonly CcallArg[],
    opts: { async: true },
  ): Promise<void>;
  ccall(
    ident: string,
    returnType: null,
    argTypes: readonly CcallArgType[],
    args: readonly CcallArg[],
  ): void;
  FS: LlamaCoreFs;
  HEAP8?: Int8Array;
  HEAPU8?: Uint8Array;
  wasmMemory?: WebAssembly.Memory;
  PThread?: LlamaCorePThread;
  _malloc?: (size: number) => number;
  _free?: (ptr: number) => void;
  llamadartHeapCcall?: boolean;
  // Present only in builds that include decision heads.
  _llamadart_webgpu_decision_capabilities_json?: unknown;
  _llamadart_webgpu_remote_fetch_cancel_begin?: unknown;
  _llamadart_webgpu_build_identity?: unknown;
  _llamadart_webgpu_state_context_json?: unknown;
  // Present only in builds that apply presence penalty and Min-P.
  _llamadart_webgpu_completion_capabilities_json?: unknown;
  _llamadart_webgpu_set_next_ignore_eos?: unknown;
  _llamadart_webgpu_set_next_top_logprobs?: unknown;
  _llamadart_webgpu_last_token_logprobs_json?: unknown;
  _llamadart_webgpu_set_next_sampling_shape?: unknown;
  _llamadart_webgpu_set_next_sampler_controls?: unknown;
  _llamadart_webgpu_add_next_logit_bias?: unknown;
  _llamadart_webgpu_embedding_capabilities_json?: unknown;
  _llamadart_webgpu_embed_parts_to_json?: unknown;
  _llamadart_webgpu_reranking_capabilities_json?: unknown;
  _llamadart_webgpu_create_reranking_context?: unknown;
  _llamadart_webgpu_rerank_begin?: unknown;
  _llamadart_webgpu_rerank_add_document?: unknown;
  _llamadart_webgpu_rerank_step?: unknown;
  _llamadart_webgpu_rerank_error_json?: unknown;
  _llamadart_webgpu_rerank_result_json?: unknown;
  _llamadart_webgpu_rerank_end?: unknown;
  // Present only in builds that return generated and detokenized text as bytes.
  _llamadart_webgpu_last_output_bytes_json?: unknown;
  _llamadart_webgpu_last_detokenized_bytes_json?: unknown;
  // Present only in builds that take text after a U+0000.
  _llamadart_webgpu_tokenize_bytes_to_json?: unknown;
  _llamadart_webgpu_embed_bytes_to_json?: unknown;
  _llamadart_webgpu_score_next_token_bytes_to_json?: unknown;
  _llamadart_webgpu_begin_generation_bytes?: unknown;
  _llamadart_webgpu_begin_generation_multi_end_bytes?: unknown;
  // Present only in builds that include LoRA adapters.
  _llamadart_webgpu_lora_api_version?: unknown;
  _llamadart_webgpu_draft_model_load_external?: unknown;
  // Present only in builds that include chunked JS-backed model staging with per-mount identity & release.
  _llamadart_webgpu_js_model_fs_api_version?: unknown;
  _llamadart_webgpu_js_model_fs_mount_id?: unknown;
  _llamadart_webgpu_mount_js_model_fs?: unknown;
  _llamadart_webgpu_unmount_js_model_fs?: unknown;
  _llamadart_webgpu_js_model_fs_prealloc_next?: unknown;
  _llamadart_webgpu_js_model_fs_open_direct?: unknown;
  _llamadart_webgpu_js_model_fs_close_direct?: unknown;
  _llamadart_webgpu_js_model_fs_consume_oom_bytes?: unknown;
  _llamadart_webgpu_js_model_fs_allocated_bytes?: unknown;
  _llamadart_webgpu_js_model_fs_release_mount_chunks?: unknown;
  _llamadart_webgpu_js_model_fs_supports_heap_resident?: unknown;
  _llamadart_webgpu_js_model_fs_open_direct_heap?: unknown;
  _llamadart_webgpu_js_model_fs_heap_resident_bytes?: unknown;
  llamadartJsModelFsWriteDirect?: (handle: number, source: Uint8Array, offset: number) => number;
  // Present only in builds with JS model FS ABI version 5.
  _llamadart_webgpu_js_model_fs_open_external?: unknown;
  llamadartJsModelFsBindExternal?: (handle: number, mountId: number, reader: unknown) => number;
}
