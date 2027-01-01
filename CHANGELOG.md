# Changelog

## Unreleased

## v0.1.118 - 2027-01-01

- Update the Web inference cores to llama.cpp v1.3.0. Its upstream fallback preserves the flash-attention state restore behavior shipped in v0.1.114. Raw inference Wasm files are about 8% larger than v0.1.117.
- Keep Asyncify enabled during graph construction, tokenization and grammar parsing.
- Update tokenization for GPT-4o, Tekken, AFMoE, SuperBPE, Tiny Aya, Laguna, DeepSeek LLM, Youtu and Granite multilingual embedding. Qwen3 reranker scores can also change for inputs containing literal markers after a space, such as ` </s>`.
- Preserve the `WebGPU, CPU` backend label and report GPU projector readback allocation failures through the existing multimodal embedding error.

## v0.1.117 - 2026-12-28

- Run DFlash2 block drafts with the `draft-dflash2` strategy in direct and worker runtimes. LiliCorr drafts still reject (#350).
- Reject a DFlash, DSpark or DFlash2 draft without a usable mask token in `loadDraftModel()`. Completions with such a draft aborted, except DSpark at `draftTokenMax: 1`, which is now refused too (#498).
- Reject text generation and next-token scoring on diffusion language models (LLaDA, Dream), which previously returned meaningless text, and report them as `getCompletionCapabilities().diffusionModel`. Embeddings keep working (#497).
- Reject lazy grammar trigger strings over 4096 UTF-8 bytes with `CORE_INPUT_TOO_LARGE` and keep the model loaded. The shared limit also rejects some triggers above 4 KiB that direct mode previously accepted, up to about 12 KiB in Chromium (#494).

## v0.1.116 - 2026-12-23

- Fix a crash that unloaded the model when a call received about 1 MiB or more of text. With an older core, inputs above 900,000 bytes (512 KiB per reranking input) fail with `CORE_INPUT_TOO_LARGE` and keep the model loaded (#489).
- Detect outdated worker files in published, minified builds. Calling a method the worker lacks fails with `WORKER_METHOD_UNSUPPORTED`, or with the existing capability error for reranking and media embeddings (#492).

## v0.1.115 - 2026-12-22

- Add CPU Wasm reranking through `getRerankingCapabilities()`, `createRerankingContext()`, `rerank()`, and `LoadModelOptions.rerankingContext` in direct and worker runtimes. Embedding methods continue to reject rank-pooled contexts.
- Load byte-BPE GGUFs with unmapped vocabulary characters, including the Jina reranker. Restore the load fallbacks for SPM vocabularies without a newline token and ungated ARWKV weights. Preserve UGM's UTF-8 recovery when DRY splits a multi-byte breaker (#487).

## v0.1.114 - 2026-12-20

- Recreate the empty KV cache with transposed V when `flashAttention` auto resolves to disabled (for example on WebGPU without `subgroup_id`), via carried llama.cpp patch `0007-auto-fa-recreate-kv-cache.patch` adapting upstream #26460. Restores state interoperability between explicit disabled and auto-fallback contexts; pre-fix auto-fallback states (`v_trans = 0`) are rejected with the generic `failed to restore kv cache` state-load error (llama.cpp logs `incompatible V transposition`) (#484).

## v0.1.113 - 2026-12-20

- Recover the bridge for the next request after a worker fails after delivering text or token logprobs. The interrupted completion rejects with the original worker error. If a recovery retry fails with an untyped load error, it reports `MODEL_UNLOADED_AFTER_WORKER_FALLBACK` with the underlying cause (#481).

## v0.1.112 - 2026-12-20

- Stream sampled-token logprobs and up to 20 alternatives from raw model logits in direct and worker completions. Raise the minified bridge bundle guard to 280 KiB (#388).
- Reject worker failures after streamed text with the original error, and allow scheduled cancellation during runs of empty-byte tokens. A cancelled stream may end in U+FFFD when cancellation interrupts a held-back UTF-8 character (#476).
- Check available OPFS space before prefetching image models of known size and report `STORAGE_QUOTA_EXCEEDED` for preflight and write-time quota failures. The image smoke uses a temporary disk-backed Chromium profile and clears OPFS between SDXS and SD-Turbo (#425).

## v0.1.111 - 2026-12-18

- Build the llama.cpp WebGPU cores with v1.2.0, including Wuffs image decoding (#467).
- The Wasm image decoder accepts BMP, GIF, JPEG, Netpbm (PNM), PNG, and TGA. The switch from stb_image to Wuffs removes PSD, Radiance HDR, and Softimage PIC decoding from the core (#467).

## v0.1.110 - 2026-12-18

- Harden the carried stable-diffusion.cpp WebGPU buffer-limit patch against 32-bit `size_t` wraps: `maxBufferSize` is clamped to a multiple of 4 so `alloc_buffer`'s round-up cannot wrap to 0, and `maxStorageBufferBindingSize` is clamped where memset and batched tensor uploads store it (#463).
- Harden the carried llama.cpp WebGPU buffer-limit patch against 32-bit `size_t` wraps: `maxBufferSize` is clamped to a multiple of 4 so `alloc_buffer`'s round-up cannot wrap to 0, and `maxStorageBufferBindingSize` is clamped where memset and batched tensor uploads store it (#452).
- Retry transient Chromium 141 OPFS writes during image model prefetch when the browser reports enough quota for the chunk. Keep the out-of-space diagnostic when quota is insufficient or the retries fail (#456).

## v0.1.109 - 2026-12-17

- Cancel a staged native model load while llama.cpp is loading weights (#353). The load used to ignore `signal`, `cancel()` and the cancel handle until the native call returned. It now checks the cancel state in llama.cpp's load progress callback and before context creation, frees the model and rejects with `AbortError` (native code `-8`, notes `model_load_cancel_armed` and `model_load_cancelled`). `onRemoteFetchCancelHandle` is now called before every native load, including staged and Safari probe reloads. Cancellation reaches the core only where the load yields to the event loop, so a CPU-only single-thread load, synchronous page-thread reads and context creation stay uninterruptible. Raise the minified text bundle size guard to 275 KiB.
- Start CDN-hosted bridge workers in Firefox through a same-origin module blob when core asset URLs can be preserved (#275).

## v0.1.108 - 2026-12-17

- Clamp the llama.cpp WebGPU `maxBufferSize` to the 32-bit address space in the wasm32 cores, where Chromium 141's 4 GiB limit wrapped to zero and split every tensor into its own GPU buffer (#448).
- Reuse a bounded download buffer on Chromium for model downloads that write directly to staging or OPFS (#272).
- Explain how to recover when browser storage runs out of space during an image model download, including Chromium's private browsing write error (#425).

## v0.1.107 - 2026-12-17

- Run stable-diffusion.cpp on the GPU on Chromium 141, where a 4 GiB `maxBufferSize` wrapped to zero in the wasm32 core and moved SDXS to the CPU backend (about 70 s instead of 0.3 s), and require WGSL `subgroup_id` before the SD core uses subgroup shaders (#443).
- Keep applying the WebGPU subgroup compatibility patch when llama.cpp checks for WGSL `subgroup_id` elsewhere without gating `supports_subgroups` (#444).

## v0.1.106 - 2026-12-16

- Report caller-file loading support through `callerModelSource` and `callerModelSourceListsAndCompanions` in `preflightCore()`, using the selected core and worker capabilities.

## v0.1.105 - 2026-12-16

- Run the llama.cpp WebGPU core on Chromium 134-143, which has `subgroups` but not WGSL `subgroup_id`, by using the non-subgroup shaders there instead of aborting (#440).

## v0.1.104 - 2026-12-15

- Remove Asyncify instrumentation from graph construction, the CPU kernels, the tokenizer, grammar and JSON code, log sinks and musl printf in every Wasm core through a reviewed `ASYNCIFY_REMOVE` list checked by `scripts/build/verify_asyncify_remove.mjs`, which CI and candidate builds run on every core. The four cores shrink by 12.7–13.7% raw and 12.0–12.9% gzipped, with unchanged throughput (#334).
- Reject a completion when the model tokenizer cannot process a DRY sequence breaker, and accept non-ASCII breakers on byte-level BPE vocabularies, instead of aborting the Wasm core (#435).
- Add Mirostat 1 and 2, DRY repetition penalties, and per-token logit bias to `CompletionOptions` in direct and worker mode. The loaded core advertises support with `mirostat`, `dry`, and `logitBias` in `getCompletionCapabilities()`. Raise the minified text bundle size guard to 274 KiB (#388).
- Use zero effective GPU layers when the WebGPU probe finds no device, so eligible loads use heap-resident staging. Keep the requested count for later loads (#271).
- Add `typicalP`, `topNSigma`, `xtcProbability`, `xtcThreshold`, `dynatempRange`, and `dynatempExponent` to `CompletionOptions`. The loaded core reports support through the `typicalP`, `topNSigma`, `xtc`, and `dynatemp` flags in `getCompletionCapabilities()` (#388).
- Default to CPU for Safari below 27 with an iOS or iPadOS user agent. Explicit GPU layer requests still use the Safari cap and probe (#265).
- Report `WASM (Prototype bridge)` from `getBackendName()` when disposal races cleanup after a failed worker fallback (#429).
- Report unloaded values from the synchronous getters before load, after a failed replacement that unloads the previous model, and after core retirement. Keep all six getters in sync across direct bridges sharing a `coreModuleFactory` core (#421).
- Accept ordered GGUF shard lists in `loadModelFromSource()` and caller files in `loadMultimodalProjector()` and `loadDraftModel()`. Each file keeps on-demand reads, snapshot checks, and replay on worker restart or CPU fallback. Caller drafts use the new `llamadart_webgpu_draft_model_load_external` core export to skip mmap. Workers advertise the new inputs through `supportsCallerModelSourceListsAndCompanions`. The minified text bundle size guard rises to 270 KiB (#357).

## v0.1.103 - 2026-12-10

- Report image core capability-probe failures during startup and advertise full-VAE decode in the core only when its WebGPU copy fix is present (#403). The TypeScript `fullVaeDecode` field is now optional. Use `fullVaeDecode === true` to get a boolean.
- Release a shared core's heap-staged model before staging its replacement through another bridge (#276).
- Report the actual bridge worker start mode and honor changes to the page's Worker constructor after a threaded core initializes (#279).
- Report the Wasm core's build identity as `preflightCore().buildIdentity` and add `getStateIdentity()`, which reads the loaded context's state identity from the core on every call (#389).

## v0.1.102 - 2026-12-09

- Report multimodal projector loading that overflows the bridge worker's call stack as `MultimodalWorkerUnsupportedError` (`MULTIMODAL_WORKER_UNSUPPORTED`) instead of advising a smaller image (#295). It applies to CPU-loaded models, as on an iPhone with iOS 18.3.2, and does not retry; `disableWorker: true` loaded the projector on that device.
- Reclaim 8.5 KiB in each minified text bridge bundle by disabling global esbuild `keepNames` and keeping `.name` only on public constructors and functions (#410). The image bridge and worker bundles shrink by 0.5 KiB and 1.5 KiB. Public API and error names are unchanged; internal function and class names in stack traces are now minified.

## v0.1.101 - 2026-12-09

- Report whether the loaded core can cancel a fetch-backed model load (#406). `preflightCore()` returns `remoteFetchAbort`, and `supportsRemoteFetchAbort()` is `false` once a core older than `v0.1.99` or a single-thread core is loaded, in direct and worker mode (the worker posts a `core-capabilities` message). A worker load cancelled on such a core keeps `model_fetch_backend_cancel_unavailable` in `getModelMetadata()`.
- Clear the worker bridge's projector capabilities and metadata when a cancelled replacement fails during native loading.
- Preserve Wasm heap headroom when multimodal preprocessing rejects an oversized image by deferring the resize buffer allocation.
- Stop the text bridge from adopting a core whose pthread worker start was refused but not yet classified (#401). Startup now waits for the classification, within `coreInitTimeoutMs`, and rejects with `BlobWorkerBlockedError`; a refused memory64 core still falls back to wasm32. Disposing a runtime during core startup no longer tries the wasm32 core or probes the Wasm URL, and a start waiting on that classification rejects at once.
- Stop an in-flight `loadModelFromUrl()` on a disposed runtime from constructing a second core or probing a shutting-down core (#405).

## v0.1.100 - 2026-12-08

- Expose full-VAE decode through `LlamaWebGpuImageBridge.supportsFullVaeDecode` and `capabilities.fullVaeDecode`. Reject mismatched image workers and SD cores, and keep `imageGenerationApiVersion` at 1.

## v0.1.99 - 2026-12-08

- Keep the WebGPU core usable when llama.cpp's multimodal tokenizer or encoder throws, for example on an image wider than the preprocessor accepts. `mtmd_tokenize`, `mtmd_tokenize_from_parts`, `mtmd_encode_chunk`, `mtmd_encode`, `mtmd_gen_audio_process` and `mtmd_batch_encode` now return their error instead of aborting and retiring the core, and a rejected image frees its bitmap copy.
- Close the GGUF file when llama.cpp cannot parse a model header (for example a string array larger than the heap), so repeated rejected loads no longer leave file handles open. Carried patch `0003-gguf-close-file-on-reader-exception.patch` does this in `gguf_init_from_file`.
- Cancel a WasmFS remote-fetch model load while its requests are in flight (#347). The native load blocked its worker, so no `cancel` message or `AbortSignal` could reach it and a cancelled load still downloaded the whole model, then fell back to staging it. A cancel word in the core's shared Wasm memory, raised by any thread and polled by the proxy thread every 20 ms, now aborts the pending request, starts no further one, and rejects the load with `AbortError` (native code `-8`) without staging or retiring the core. A bridge-owned worker is cancelled through `signal`, `cancel()` and `dispose()`. An application-owned worker receives an opaque handle in `onRemoteFetchCancelHandle` and cancels with `LlamaWebGpuBridge.cancelRemoteFetch(handle)`. New `LlamaWebGpuBridge.supportsRemoteFetchAbort` and `supportsRemoteFetchAbort()`, runtime notes `model_fetch_backend_cancel_armed`, `model_fetch_backend_cancel_unavailable` and `model_fetch_backend_cancelled`, and a worker handshake flag. A bridge, worker or core from an older release loads unarmed. The size and URL probes of the fetch-backed path now also honor the signal. The threaded wasm32 and wasm64 cores grow by 802 and 815 bytes, and the JavaScript bundle by 3.2 KB (the bundle size guard is now 264 KiB).
- Keep the active multimodal projector when a replacement fails before native loading, and clear its capabilities and remembered source when native loading rejects the replacement.
- Repair incomplete WebKit model caches on prefetch, reject empty prefetch responses, and report damaged cache retries accurately.
- Fix all-white SD-Turbo full-VAE images by indexing both WebGPU copy dispatch dimensions. The SD core Wasm remains below 48 MiB.

## v0.1.98 - 2026-12-07

- Publish the image generation entry: release assets and the npm package now carry `llama_webgpu_image_bridge.js`, its worker and declaration, and the stable-diffusion.cpp core `sd_webgpu_core.{js,wasm}` (npm subpaths `llama-web-bridge/image`, `llama-web-bridge/image-worker`, `llama-web-bridge/sd-core` and `llama-web-bridge/sd-core.wasm`). The manifest advertises worker-only wasm32 `capabilities.image_generation`, records the stable-diffusion-native release, the stable-diffusion.cpp and ggml commits and the carried patches under `stable_diffusion`, and lists `image_generation_webgpu` as unproven on hosted runners, which have no WebGPU adapter. The candidate and asset publication workflows take the stable-diffusion-native tag and the SHA-256 of its `manifest.json` and verify both against that release and `stable_diffusion_cpp.version`; `HARNESS_VERSION` is `5.6.0`.
- Keep a model on CPU after generation recovery when a replacement worker or the main-thread fallback reloads it, instead of reloading it on the GPU and failing again.
- Refuse to render a release manifest for an artifact over 48 MiB, so `sd_webgpu_core.wasm` (46,408,097 bytes today) stays under jsDelivr's per-file limit for the npm route, the only CDN route for that core. The README now shows how to load it from there.
- Image generation qualification, recorded on an Apple M4 Max (Metal WebGPU adapter with `shader-f16`) against stable-diffusion-native `v0.4.0-2` Metal images for the same prompt and seed, 512x512: SDXS with 1 step took about 335 ms warm (about 446 ms cold) at PSNR 51.53 dB, and SD-Turbo with TAESD at 4 steps took about 2.1 s at PSNR 50.43 dB. Unload and reload from OPFS reproduced the pixels, and cancellation between steps followed by a new generation succeeded. Hosted runners have no WebGPU adapter, so `image_generation_webgpu` stays listed as unproven in the manifest.

## v0.1.97 - 2026-12-04

- Update the runtime to llama.cpp v1.1.1, which brings upstream WebGPU weight scales for matrix multiplication, faster flash-attention prefill and `CONV_TRANSPOSE_1D`. The bounded weight-upload and chunked tensor-read carries still apply.
- Keep the WebGPU core and its worker for another load when llama.cpp rejects a multimodal projector it has read (`Failed to load multimodal projector`) or an external reader still cannot read it on retry (`MODEL_READ_FAILED`, `Failed to read the multimodal projector:`).
- Keep mmap disabled when Safari reloads a model backed by an external reader after a failed GPU probe. If the reader fails during the reload, replace a damaged cache entry once or report `MODEL_READ_FAILED`.
- Expose the loaded JavaScript release tag as `LlamaWebGpuBridge.version`. Builds from a checkout without release metadata return `undefined`.
- Add `ignoreEos` to completion options and capabilities. It suppresses all end-of-generation tokens in target sampling and rejects a nonempty grammar.
- Keep log-level updates working while a retired bridge worker is being replaced.
- Require an absolute `assetBaseUrl` in blob workers so webpack does not resolve relative asset paths against build-machine files.
- Stop the pthread workers and retire the Wasm core of a bridge-loaded core whose initialization timed out or was abandoned by `dispose()`, including same-origin threaded and single-thread cores. A disposed runtime no longer adopts a core that finishes initializing afterwards.

## v0.1.96 - 2026-11-27

- Update the runtime to llama.cpp v1.1.0 and retain bounded WebGPU weight uploads. Text-to-speech uses the model's normal speaking speed and respects the context's prompt batch limit.
- Preserve separate DFlash and DSpark draft strategies on llama.cpp v1.1.0 and report unsupported draft variants by name.
- Report omitted and negative GPU layer counts as full offload, run Safari's probe and one-layer retry for those requests, and reject GPU layer counts outside the signed 32-bit integer range.
- Keep the WebGPU core usable for another load when llama.cpp rejects a model or cannot read its GGUF. A cached model that cannot be read is replaced and retried once, or rejected with `ModelStagingError` code `MODEL_READ_FAILED`.
- Read JS-backed models and projectors on demand from OPFS or Cache Storage instead of staging them in JS chunks, and bound the native tensor read buffer to 16 MiB so a large tensor no longer grows the Wasm heap permanently.
- Add `loadModelFromSource()` to load one GGUF from a `Blob`, `File` or `FileSystemFileHandle` the page already holds. The core reads it on demand without copying it. A worker restart or CPU fallback reloads the same source. A handle is checked by size, modification time and a sampled content fingerprint on every reload and after the native load, and a worker keeps an exclusive lock on an OPFS file while a model loaded from it exists, refusing one that another context holds open (`MODEL_SOURCE_BUSY`). Only that lock guarantees the bytes. `preflightCore()` reports `externalModelReader` and the bridge `supportsCallerModelSource` for feature detection.

## v0.1.95 - 2026-11-26

- Expose the vocabulary's BOS and EOS token text and effective automatic BOS setting in model metadata so chat templates can use the loaded tokenizer.

## v0.1.94 - 2026-11-23

- Upload WebGPU model weights in bounded batches to reduce browser transfer memory during model load. Apps that share one core through `coreModuleFactory` must serialize calls across those bridges.
- Turn off llama.cpp lazy tensor reads on both core memory modes. On wasm32, the 4 GiB threshold wrapped to zero and aborted JS-backed staging for models such as Gemma 4. On memory64, disabling lazy reads avoids forced full-file WasmFS copies for lazy tensors over 4 GiB, and large JS-backed reads now copy all requested bytes.
- Reduce memory use during model loading by releasing private JS staging buffers promptly and reserving WasmFS capacity for large memory64 downloads with a known length that fits the core's heap.

## v0.1.93 - 2026-11-22

- Add `LlamaWebGpuBridge.prototype.preflightCore()`, `LlamaWebGpuBridge.supportsCorePreflight` and `CoreAssetError` (`CORE_ASSET_UNAVAILABLE`, `CORE_PREFLIGHT_UNSUPPORTED`). `preflightCore()` initializes and verifies the selected core's loader and Wasm before any model transfer, in the active execution mode. It follows the memory64 fallback and finds Wasm binaries next to the loader. The bridge skips the wasm32 loader when memory64 initializes successfully. `loadModelFromUrl()` reuses the verified core and reports missing or unreachable core assets with the same `CoreAssetError`, including a redacted URL and the HTTP status when available.
- Redact complete URL queries and fragments in core initialization logs and passthrough errors. Separate URLs with whitespace or redact each URL before joining them.
- During multimodal `createCompletion()`, a worker-side `ModelTransferLengthError` or active `ModelStagingError` ends the completion during setup, empty-response restore, or request handling. Regular calls reject with the typed error and warmups return `''`. If the failure also retires the native core, the bridge attempts to replace the worker.
- During `loadMultimodalProjector()`, surface typed transfer and staging errors from a remembered-projector restore without restarting the worker again.
- Shrink Release Wasm cores with size optimization outside the CPU kernels. Minify the browser and worker bundles while preserving runtime core loading in Vite and webpack.
- Build WebGPU release cores in parallel and qualify speech recognition and synthesis concurrently.

## v0.1.92 - 2026-11-22

- Add `LlamaWebGpuBridge.supportsJsBackedModelStaging`. Explicit JS-backed model and projector loads reject with `MODEL_STAGING_UNSUPPORTED` when the worker lacks the staging capability flag.
- Worker projector loads no longer retry `ModelTransferLengthError` or `ModelStagingError`. They reject with the original typed error, and `ModelTransferLengthError` now carries `code: 'MODEL_TRANSFER_LENGTH_ERROR'`. A worker error with an empty message now reports its error name as the message.
- Give npm registry metadata and tarball readback a shared 30-minute retry window after publishing. Fail immediately on digest mismatches and disable retries on the publish request. (#319)

## v0.1.91 - 2026-11-22

README updated for npm.

## v0.1.90 - 2026-11-21

- Apply the one-layer cap to omitted and negative GPU layer counts on Apple Safari before 27. The cap is recomputed for each load, and `safariMaxGpuLayers: Infinity` opts out. (#270)
- Resolve sibling worker and core assets automatically, including hashed bundler filenames and single-thread variants. Set `assetBaseUrl` to serve the assets from a separate directory.
- Reuse one WasmFS fetch worker per threaded core. Each model mount keeps its own URL and chunk size, so the fifth consecutive fetch-backed load no longer stalls. (#301)
- Use the full GGUF URL, including its query string, for forced and automatic WasmFS fetch-backed model loads. Mount the model at a short local path so long signed URLs can load. (#288)

## v0.1.89 - 2026-11-21

- End a threaded core's pthread runtime when a direct-mode bridge is disposed or its core retires, so Chromium can collect the core and its memory. A core supplied through `coreModuleFactory` keeps running after `dispose()`. (#262)
- Keep `setLogLevel()` updates in the bridge configuration when the worker core retires. Queued operations own worker replacement and apply the saved level to the new worker. (#261)
- Skip worker dispatch and reject with `AbortError` when one-shot `synthesizeSpeech()` is cancelled while awaiting worker readiness. (#268)
- Resume interrupted model downloads when Safari reports `TypeError: Load failed`. (#278)
- Add `isModelCached()` and `supportsModelCacheQuery` so applications can query the bridge cache on every engine. `loadMultimodalProjector()` accepts opt-in `useCache` and `cacheName` options. (#290)
- Restrict model and projector caching to HTTP(S) URLs. This prevents the orphaned WebKit cache parts that `blob:` and `data:` loads could leave after #281. Deleting the affected Cache Storage cache removes any existing orphaned parts.
- WebKit now uses JS-backed staging for models and projectors by default on supported cores. Set `jsBackedModelStaging: false` to opt out in either direct or worker mode. Staging failures can raise `ModelStagingError` with the option unset. With heap staging active, an iPhone 17 Pro loaded the 805 MB Q8 model at 0 or 1 GPU layer. (#263)

## v0.1.88 - 2026-11-21

- Cache WebKit model downloads and prefetches in 16 MiB parts. Cache hits read one part at a time. If a cached part is missing or damaged, `loadModelFromUrl()` can retry from the network. `loadDraftModel()` rejects that call with an error named `ModelCacheEntryError` in direct mode. The bridge drops the damaged entry for the next call when it can acquire the cache lock. (#257)
- Start cross-origin core pthreads through module blob workers. Report blocked pthread starts as `BlobWorkerBlockedError` and record worker startup routes in the runtime notes. (#223)
- Clear the core initialization timer when initialization settles so it cannot keep a disposed or retired core in memory.
- Stream Qwen3-TTS PCM through `onProgress` with `streamAudio`. The bridge reports `supportsIncrementalAudio` and rejects worker failures after delivery begins so callers never receive replayed audio. (#220)
- Retire the native core after its abort callback or a genuine WebAssembly runtime error. Direct callers receive `ModelUnloadedError` on later model operations until a load succeeds. Worker mode replaces the worker and restores the remembered model and its active LoRA adapters. Media completion and speech synthesis on a GPU-loaded model retry once on the replacement worker with a CPU-only restore. Abort-like error text alone no longer restarts a worker or selects CPU offload. All four cores expose their realm's `WebAssembly.RuntimeError` and a hook that releases pthreads and JS-backed staging data. Older cross-realm cores without the constructor export retire through `onAbort`. Use bridge JS and the worker script from the same release.
- JS-backed staging downloads a single model file into one memory-mapped wasm heap block when its decoded size is known and the effective GPU layer count is 0 or 1. Cache hits take the same path, and skipped cases report `model_staging_heap_resident_unavailable:<reason>`. This reduces peak memory on iOS Safari. Pass `useMmap: false` to keep JS-chunk staging.

## v0.1.87 - 2026-11-20

- Thinking budgets accept an ordered list of natural ends. A tool opener can close reasoning and activate the paused tool grammar, and an exhausted budget emits the full forced close. The loaded core reports support through `thinkingBudgetMultiEnd`.
- Escape control characters in tensor names in wasm32 GGUF size errors and report an overflowed declared size as at least 2^64 bytes.
- Keep both memory64 fallback notes in metadata for later loads that reuse the fallback wasm32 core.
- Document the single loaded model slot for bridges sharing a `coreModuleFactory` core instance.
- Allocate JS-backed staging paths per core and skip occupied filesystem paths. A bridge sharing a core through `coreModuleFactory` can load a model even when an earlier bridge left a busy staging mount or stale native registration.
- Carry strong ETag and expected size evidence across repeated streamed GGUF interruptions. Restart overlong interrupted ranges, and enforce the declared span and consistent totals when a full GET returns an identity-encoded byte range starting at zero.
- Treat visible empty `Content-Encoding` lists as identity and compare coding lists independent of spacing and case. Worker model downloads preserve the `ModelTransferLengthError` name on rejected transfers.
- Report the tensor name, declared byte size, and accumulated bytes when wasm32 GGUF tensor preflight rejects a model.
- Recognized Safari 27 and newer lift the default one-layer GPU cap. In a macOS Safari 27 worker test, Qwen3.5-0.8B went from 17 to 31 tokens per second with 99 layers requested. Older and unidentified Safari versions keep the one-layer cap. `safariMaxGpuLayers` overrides either default.
- On Apple Safari, the GPU probe checks two distinct normalized embeddings for pooled-embedding models and reports `safari_gpu_probe_embedding`. This keeps EmbeddingGemma-2 on the GPU when its embeddings pass the probe.
- The Safari embedding probe tries shorter inputs for small microbatches and keeps the loaded GPU layers if the shorter inputs still exceed the limit. It also rejects single-axis embeddings and vectors with the wrong native dimension.
- Validate streamed GGUF resumes against the final URL, visible validators, and range metadata. Restart a shard when the response contradicts the original download and reject incorrect resumed byte counts before native load. Progress can decrease on a restart.
- When memory64 initialization fails, report `core_mem64_unavailable:<reason>` in model metadata and log the same reason at warn level before trying wasm32. The existing `core_mem64_unavailable` note remains available.
- Add opt-in `jsBackedModelStaging: true` (`LlamaWebGpuBridgeConfig`) for >1 GB `wasm32` models or large `memory64` models to stream fetched GGUFs directly into 64 MiB JS `Uint8Array` chunks under a private per-operation `wasmfs::Backend` mount (`/jsmodels-<n>`) without copying through WASMFS, working with both threaded and no-pthreads `wasm32` and `memory64` cores across direct and worker runtimes and emitting the `model_staging_js_backed` runtime note. All staged chunks for a mount are unmounted and freed per mount on completion, failure, or `dispose()`, JS staging OOM, missing core exports, mount path collisions (never adopting existing mounts), and single or split >4 GiB wasm32 GGUF tensor payloads surface as typed `ModelStagingError` (`MODEL_STAGING_ALLOCATION_FAILED`, `MODEL_STAGING_UNSUPPORTED`, `MODEL_STAGING_MOUNT_FAILED`, `MODEL_TENSOR_SIZE_LIMIT_EXCEEDED`), and real non-isolated WebGPU runs (`crossOriginIsolated === false`, `typeof SharedArrayBuffer === 'undefined'`, `threads_capped_no_coi`) cut Qwen3-0.6B `wasm32` peak wasm heap from 2.00 GiB to 349 MiB, unblock Qwen3-4B-Q4_K_M on `wasm32` (2.33 GiB, direct and worker), and cut `memory64` Qwen3-4B-Q4_K_M peak wasm heap from 8.01 GiB (8.60 GB) to 656 MiB (0.69 GB) up to Chrome's ~4.4 GB JS heap / 4 GiB wasm32 tensor limits.
- Build and inventory single-thread (`WEBGPU_BRIDGE_PTHREADS=0`) cores (`llama_webgpu_core_st.{js,wasm}` and `llama_webgpu_core_mem64_st.{js,wasm}`) in `CMakeLists.txt`, `scripts/build/build_bridge.sh`, `scripts/release/manifest.mjs` (with per-core `{ addressType, shared }` memory validation), CI, candidate, and publish workflows; add non-isolated `--threading single` validation in `scripts/smoke/state_persistence.mjs` and bump `HARNESS_VERSION` to `5.5.0`.
- Report `core_single_thread` when a load uses a single-thread core. In worker mode, a forced native fetch-backed load rejects with `SingleThreadCoreError` (`SINGLE_THREAD_CORE_UNSUPPORTED`). With automatic fetch-backed loading enabled, the bridge streams into staging and records `model_fetch_backend_requires_pthreads`.
- Bump the default `llama.cpp` pin in `llama_cpp.version` from `v0.5.0` to `v1.0.0` (verified in CI at `b1b770d90d94cad9e9ea5b993bdbc383a522fb28`), retire the separate `v1.0.0` CI matrix lane, remove the `v0.5.0`-only `mtmd-audio.cpp` mel-worker CMake workaround while retaining `mtmd-subcontext.cpp` per-graph worker handling, and make `publish_assets.yml` fail early if `upstream_tag` differs from `llama_cpp.version` unless `allow_upstream_tag_override=true` is set.

## v0.1.86 - 2026-11-18

Assets built against llama.cpp v1.0.0, with projector workers released between graphs.

## v0.1.85 - 2026-11-14

- A load on a page that is not cross-origin isolated rejects at once with `CrossOriginIsolationError`, which names `Cross-Origin-Embedder-Policy: require-corp` and that `credentialless` does not isolate Safari, instead of hanging until the core init timeout. The `threads_capped_no_coi` note now appears only for a core loaded with `allowSingleThreadCore`.
- A load with `nGpuLayers: 0` keeps WebGPU out of the model and context backends, so CPU decoding on Firefox no longer waits on its 100 ms WebGPU queue ticks at every sync (about 50x faster on a small model). `splitMode: 3` at 0 layers still loads.
- A load with `nGpuLayers > 0` that ends up on the CPU adds the runtime note `gpu_unavailable:<reason>` and one warning, such as `adapter_missing_shader_f16` for Chrome on NVIDIA drivers older than 615.71.
- `allowSingleThreadCore: true` lets a `coreModuleUrl` core built without pthreads load on a page that is not cross-origin isolated, capped to one thread.

## v0.1.84 - 2026-11-12

- `CompletionOptions.thinkingBudget.pauseGrammar: false` keeps a grammar applied inside a reasoning block, so a grammar that takes the block and its end tag itself, such as one for a prompt that ends inside the block, sees the budget's forced `</think>`. It needs the new `thinkingBudgetPauseGrammar` capability; omitted, the grammar pauses as before.

## v0.1.83 - 2026-11-08

- WebGPU text-to-speech applies the GGUF's suppress tokens in the talker sampler, as upstream does.
  Qwen3-TTS no longer fails with `code out of range` when a codec control token is sampled.

## v0.1.82 - 2026-11-03

- `createCompletion` can explicitly count prompt tokens in penalties with a grammar using `penaltyPromptTokensWithGrammar`; a matching loaded-core capability is required, and existing grammar defaults stay unchanged.

## v0.1.81 - 2026-11-02

- Large wasm32 streamed model files use bounded size hints to reserve filesystem capacity, avoiding geometric file-growth allocation failures at 1 GiB without treating hidden compression metadata as a decoded-size contract.

## v0.1.80 - 2026-11-01

Assets rebuilt with llamadart-native v0.8.0-1 and the same bridge source.

## v0.1.79 - 2026-10-30

Assets rebuilt against llama.cpp v0.8.0.

## v0.1.78 - 2026-10-30

- In worker mode, `embed` and `embedBatch` with image or audio parts get a 10-minute request
  budget instead of 2 minutes, and `embedBatch`, text or media, restarts its budget after each
  finished input.
  A CPU/WASM media batch, such as EmbeddingGemma-2 BF16 at `nCtx`/`nBatch`/`nUbatch` 4096 on
  memory64, no longer times out and reruns on the main thread. `workerRequestTimeoutMs` still
  overrides the budget.

## v0.1.77 - 2026-10-28

Release tooling accepts native hook contract 2 for llamadart-native v0.7.0-3.

## v0.1.76 - 2026-10-27

- `loadMultimodalProjector` frees its downloaded GGUF once the projector is loaded instead of
  keeping a second copy in the wasm heap. On the wasm32 core, repeated media `embedBatch` calls
  with EmbeddingGemma-2 BF16 at `nCtx`/`nBatch`/`nUbatch` 4096 no longer abort with
  `Aborted(undefined)` from a compute buffer allocation failure.

## v0.1.75 - 2026-10-27

- A speculative draft context that cannot be allocated, such as an EAGLE3 draft at
  `nBatch`/`nUbatch` 2048 on the wasm32 core, is freed instead of leaking, so repeated
  attempts and later model loads no longer abort the runtime. Its error names smaller
  `nBatch` and `nUbatch` or the memory64 core. A model whose context does not fit now rejects
  its load instead of aborting.
- `createCompletion` takes `grammarLazy`, `grammarTriggers` (word, pattern, full-pattern and
  token triggers) and `grammarRoot`, which apply llama.cpp's lazy grammar and start symbol;
  `getCompletionCapabilities` reports `lazyGrammar`. An invalid trigger pattern or token rejects
  instead of aborting the core.

## v0.1.74 - 2026-10-25

- Drop the unused reads of `__llamadartFetchBackendLastError` and `__llamadartFetchBackendStats`;
  the stock `-lwasmfs_fetch.js` never sets them, so the `model_fetch_js_error` and
  `model_fetch_stats` runtime notes were never emitted.
- On a model cache miss, `loadModelFromUrl` and `loadDraftModel` report progress as the model
  downloads instead of only after the whole file is in Cache Storage, and a cancelled or failed
  load no longer leaves the model cached.

## v0.1.73 - 2026-10-24

- String `embed`/`embedBatch` reject rank-pooled models (rerankers) instead of returning
  a vector padded with out-of-bounds memory, and reject input longer than `nUbatch` when
  the model must embed it in one micro-batch instead of aborting the runtime.
- `getModelMetadata()` keeps `llamadart.webgpu.worker_fallback_reason` when a CPU-mode audio or
  image request later moves the model to a new worker, and qualification fails such a worker
  ASR or TTS mode.

## v0.1.72 - 2026-10-23

- Give every decision API rejection a stable string `code`, such as `head-lost`, `busy` or
  `context`, in direct and worker mode, so callers need not match its unchanged message.
- Reject `synthesizeSpeech` `text` or `language` holding U+0000 with a `TypeError` instead
  of speaking only the text before it, and keep the whole file name of a decision head URL
  holding U+0000 in its load errors.
- Fail qualification when a requested worker ASR or TTS mode fell back to the main
  thread instead of recording it as a worker run.
- `penalty` and `presencePenalty` count the prompt's last tokens in their 64-token window, as
  native llamadart does, unless a `grammar` (even an empty one) or media `parts` are set.
  Output for the same seed changes whenever `penalty` is not 1, including the default 1.1,
  or `presencePenalty` is not 0. The new `penaltyPromptTokens: false` option keeps the
  prompt out, and `getCompletionCapabilities` reports `penaltyPromptTokens`.
- Fail the release manifest build when a core's memories contradict its `wasm32` or
  `memory64` capability, and fail qualification when a requested wasm64 ASR or TTS
  mode fell back to the wasm32 core instead of recording it as wasm64.
- Keep the text after U+0000 in `tokenize`, string `embed`/`embedBatch` inputs and
  `scoreNextToken`/`createCompletion` prompts instead of dropping it; a grammar or
  thinking-budget tag holding U+0000 now rejects.
- Fail the wasm64 build when `llama_webgpu_core_mem64.wasm` is not memory64, instead of
  shipping a wasm32 core whose patched `FS.read` and `FS.write` throw on BigInt arguments.
- In worker mode, reload the model before `getDecisionCapabilities` and `runDecision`
  when a cancelled multimodal setup or a failed worker-restart reload left the worker
  without it: the probe no longer reports decision heads unsupported, and a run asks
  for its head to be loaded again instead of failing with "No model loaded".

## v0.1.71 - 2026-10-23

- In worker mode, scope each `cancel()` to the operation it targets: a cancel issued
  as a call starts now stops it, as in direct mode, and one that reaches the worker
  after its call returned is dropped instead of setting the runtime's cancel flag. A
  multimodal completion cancelled before its first token returns empty instead of
  restarting the worker and generating again.
- In worker mode, keep streaming the pieces generated before the worker reads a
  `cancel()`, so they add up to the returned text; an aborted `signal` still stops
  the stream and rejects.

## v0.1.70 - 2026-10-23

- Stream a character that the model splits across tokens intact at the start of a
  response, instead of wrong characters and repeated text, and return U+FFFD from a
  short `detokenize` result that ends mid-character; invalid bytes become U+FFFD.
- Remove the unreferenced `js/wasmfs_fetch_patch.js`; the build already links the stock
  `-lwasmfs_fetch.js`, so shipped assets are unchanged.

## v0.1.69 - 2026-10-21

Reject truncated state snapshots instead of aborting the core.

## v0.1.67 - 2026-10-21

Resolve relative worker model and media URLs against the page, await WebGPU teardown, and reject unreadable state files.

## v0.1.66 - 2026-10-18

Forward worker and core timeout settings and preserve resolved model settings during CPU recovery.

## v0.1.65 - 2026-10-17

Assets rebuilt with llamadart-native v0.7.0-1 and the same bridge source.

## v0.1.64 - 2026-10-17

- Add ordered text/image/audio parts to `embed` and `embedBatch`, with a versioned
  `getEmbeddingCapabilities` probe and typed, payload-free `EmbeddingError` codes
  in direct and worker runtimes. Existing string embedding behavior is unchanged.
- Add a guarded mixed mtmd/extended-batch path: validate expanded capacity, copy
  each media row into the batch, decode once and return the full pooled output. Unsupported
  upstream builds report media false without changing the source/toolchain pins.
- Add opt-in, local-weight Chromium qualification against an independent native
  reference, plus ordering, buffer ownership, lifecycle and capacity regressions.
  The BF16 CPU wasm memory64 path passes cosine >= 0.9998 and relative L2 < 2%
  against native CPU, exact direct/worker parity and pre-task string-path parity.
  WebGPU GPU-kernel qualification was not run; assets remain unpublished.
- Preserve worker recovery signals during embedding capability probing and core
  aborts, restore loaded projectors on fallback, marshal exact UTF-8 bytes, reject
  unsupported M-RoPE media, and retain legacy coercion/disposal behavior.
- Use the existing string-embedding model reload options and main-thread GPU
  policy for every embedding fallback. Eagerly restore a remembered projector
  best effort, including after string fallback; a failed restore warns and keeps
  the model usable. Later media calls and capability probes retry once per call;
  failed media calls return `EMBEDDING_PROJECTOR_MISSING` and probes report the
  actual unavailable modalities. Generation fallback retains its existing policy.

Earlier releases are recorded only in the [assets releases](https://github.com/leehack/llama-web-bridge-assets/releases).
