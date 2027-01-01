# LlamaWebGpuBridge public API

This document describes the browser-facing JavaScript API exported by
`llama_webgpu_bridge.js`. It is the reference for applications that use the
bridge assets directly instead of going through a higher-level SDK such as
`llamadart`.

The TypeScript declaration shipped with the browser asset is
`llama_webgpu_bridge.d.ts`; this page explains the runtime behavior behind those
signatures.

## Contents

- [Importing the bridge](#importing-the-bridge)
- [Minimal usage](#minimal-usage)
- [Runtime model](#runtime-model)
- [Operation serialization](#operation-serialization)
- [Constructor](#constructor)
- [Model loading and cache helpers](#model-loading-and-cache-helpers)
- [Text generation](#text-generation)
- [Draft models](#draft-models)
- [Tokenization and chat templates](#tokenization-and-chat-templates)
- [State persistence](#state-persistence)
- [Embeddings](#embeddings)
- [Next-token scoring](#next-token-scoring)
- [Multimodal projector APIs](#multimodal-projector-apis)
- [Text-to-speech](#text-to-speech)
- [Decision heads](#decision-heads)
- [LoRA adapters](#lora-adapters)
- [Runtime metadata and diagnostics](#runtime-metadata-and-diagnostics)
- [Worker host entrypoint](#worker-host-entrypoint)
- [Browser and asset requirements](#browser-and-asset-requirements)
- [Image generation](#image-generation)

## Importing the bridge

```js
import {
  LlamaWebGpuBridge,
  enableBridgeWorkerHost,
} from './webgpu_bridge/llama_webgpu_bridge.js';
```

A browser page that imports the bridge also receives `window.LlamaWebGpuBridge`
and `window.CoreAssetError` when those globals are absent. Worker bootstrap code can either import
`llama_webgpu_bridge_worker.js` or import `llama_webgpu_bridge.js` and call
`enableBridgeWorkerHost()`.

The same module exports these error classes for callers to import:

| Export | Reference |
| --- | --- |
| `CoreAssetError` | [Core asset errors](#coreasseterror) |
| `ModelUnloadedError` | [Worker failures after streamed output](#worker-failures-after-streamed-output), [native core aborts](#native-core-aborts) |
| `EmbeddingError` | [Embeddings](#embeddings) |
| `CrossOriginIsolationError` | [Browser and asset requirements](#browser-and-asset-requirements) |
| `SingleThreadCoreError` | [Model loading options](#loadmodelfromurlurl-options) |
| `ModelStagingError` | [Browser and asset requirements](#browser-and-asset-requirements) |
| `MultimodalWorkerUnsupportedError` | [Multimodal projector APIs](#loadmultimodalprojectorurl-options) |
| `TextToSpeechStreamingUnsupportedError` | [Streamed audio](#streamed-audio) |
| `BlobWorkerBlockedError` | [Blocked blob workers](#blobworkerblockederror) |

## Minimal usage

```js
const bridge = new LlamaWebGpuBridge({
  coreModuleUrl: './webgpu_bridge/llama_webgpu_core.js',
  wasmUrl: './webgpu_bridge/llama_webgpu_core.wasm',
  workerUrl: './webgpu_bridge/llama_webgpu_bridge_worker.js',
  threads: 2,
});

try {
  await bridge.loadModelFromUrl('./models/model.gguf', {
    nCtx: 2048,
    nGpuLayers: 0,
    progressCallback: ({ loaded, total }) => {
      if (total) {
        console.log(`loaded ${Math.round((loaded / total) * 100)}%`);
      }
    },
  });

  const answer = await bridge.createCompletion('2+2 =', {
    nPredict: 16,
    temp: 0,
    onToken: (piece, currentText) => {
      const text = typeof piece === 'string'
        ? piece
        : new TextDecoder().decode(piece);
      console.log('token', text, currentText);
    },
  });
  console.log(answer);
} finally {
  await bridge.dispose();
}
```

## Loaded JavaScript version

Read `LlamaWebGpuBridge.version` from the ESM export or from the constructor on
`window` before creating an instance. The value is the asset release tag, such
as `v0.1.97`. It uses `vMAJOR.MINOR.PATCH` for stable releases or `bNNNN` for
published development releases. Each numeric component is a decimal safe
integer without leading zeros. An ordinary build from a checkout returns
`undefined`. This identifies the JavaScript wrapper. Core and worker
compatibility are checked separately.

## Runtime model

`LlamaWebGpuBridge` is a facade over two execution modes:

- **Worker mode** is the default when a worker can be created. Model loading,
  generation, tokenization, embeddings, state APIs, and multimodal operations run
  in the worker runtime.
- **Direct runtime mode** is used when `disableWorker: true`, when a custom
  `coreModuleFactory` is supplied, or after recoverable worker setup/load errors.

Some APIs deliberately keep worker and direct runtime state separate. In
particular, worker WASMFS paths and direct-runtime WASMFS paths are not shared.
Use the byte state APIs when an application needs to persist data outside the
active bridge runtime.

Most methods require a model loaded by `loadModelFromUrl()` and reject with
`Error` when the model or runtime capability is unavailable.

### Worker failures after streamed output

If a completion's worker crashes or stalls after text or token logprobs reach
the caller, the bridge tries to reload the model on the main thread. CPU
multimodal completions instead recover on a replacement worker. The interrupted
completion rejects with the original worker error, even if its signal was
aborted when the worker failed or while recovery was running. Its prompt and
stream callbacks are never replayed.

If that rebuild fails or is cancelled, the next queued request retries it once.
A failed retry rejects with the original typed load error when available, or
with `ModelUnloadedError` (code `MODEL_UNLOADED_AFTER_WORKER_FALLBACK`) and the
load failure as its `cause`. A later request can retry again. Starting an
explicit load through `loadModelFromUrl()` or `loadModelFromSource()` discards
pending recovery for the previous model. `dispose()` releases the runtime and
discards pending recovery.

### Native core aborts

If llama.cpp rejects a model, cannot read its GGUF, or reports an allocation
failure during load, `loadModelFromUrl()` rejects and the core stays usable for
another load. If the failed load released the previous model, load a model
again before running inference.

If llama.cpp rejects a multimodal projector it has read,
`loadMultimodalProjector()` rejects with an `Error` whose message starts with
`Failed to load multimodal projector`.

If an external reader (OPFS or Cache Storage) fails to read the projector and
the retry also fails to read it, `loadMultimodalProjector()` rejects with a
`ModelStagingError` with code `MODEL_READ_FAILED` and a message starting with
`Failed to read the multimodal projector:`.

In both cases, the core and its worker stay usable. Load a valid projector
before using media again.

The bridge retires a core after its native abort callback or a
`WebAssembly.RuntimeError`. It stops calling that core, ends its pthread
runtime when available, and releases its JS-backed staging data.

- In direct mode, the call fails with the original error and the model is
  unloaded. Calls that need a model reject with `ModelUnloadedError` (code
  `MODEL_UNLOADED_AFTER_CORE_ABORT`) until `loadModelFromUrl()` succeeds again.
  LoRA handles from the retired core are stale.
- In worker mode, the bridge attempts to replace the worker. A call that needs
  a model can restore a source the bridge still remembers. An abort during a
  model switch can leave the previous source remembered, but a failed
  replacement or a load retry that already discarded it can leave no model to
  restore. LoRA handles can be restored from retained sources for the
  remembered model. A regular media completion or speech synthesis can retry
  once with a CPU-only restore if a replacement worker and a remembered model
  are available and the model is classified as non-CPU. Speech also requires
  that no PCM chunk has been delivered. See [draft restoration](#loaddraftmodelurl-options)
  for an abort during an empty-response retry.

Decision heads stay tied to their original core and report `head-lost` after
retirement. State file paths also belong to that core. Applications can keep
serialized state bytes outside it.

Runtime notes include `core_retired`, `core_retired_threads:<n>` when a
pthread pool was stopped, and `core_retired_staged_bytes:<n>` for released
staging data. Older cores without a retirement hook report
`core_retired_threads_unavailable`. These notes appear only in direct mode.
Worker mode never shows them: the replacement worker starts with no notes.

### Oversized inputs and mismatched workers

Cores built with heap-marshalled `ccall` (`Module.llamadartHeapCcall === true`)
copy `ccall` string and byte-array arguments totaling 64 KiB or more through
the Wasm heap instead of the 1 MiB Wasm stack, and free those buffers after
completion (including async/Asyncify suspension and non-trapping errors). Heap
allocation failures or inputs exceeding `0x7fffffff` bytes reject with a
`RangeError` whose `code` is `CORE_INPUT_TOO_LARGE` (without native export
names in the message), keeping the model and worker loaded. Older cores without
heap marshalling reject `ccall` calls whose combined string and array arguments
exceed 900,000 bytes with `CORE_INPUT_TOO_LARGE` before entering Wasm (rerank
keeps its 512 KiB per-input limit on older cores). `embed()`/`embedBatch()` and
`rerank()` map `CORE_INPUT_TOO_LARGE` to `EMBEDDING_INPUT_TOO_LARGE` and
`RERANKING_INPUT_TOO_LARGE`, respectively. Neither triggers core retirement or
worker fallback.

Bridge workers advertise their supported public method names (`methods`) and
optional `bridgeVersion` on the `ready` message. If a call targets a method not
in that list (or a mismatched worker rejects an absent method), the bridge
rejects with an `Error` carrying `code: 'WORKER_METHOD_UNSUPPORTED'` and
`unsupportedMethod`, with a message containing `<method> is not a function` for
compatibility with existing consumers. For workers that omit `methods` (older
published releases), the proxy detects minified and unminified missing-method
errors when no typed error code is set. Capability-probed APIs map unsupported
worker methods to `EMBEDDING_CAPABILITY_UNAVAILABLE` or
`RERANKING_CAPABILITY_UNAVAILABLE`. Missing-method errors do not trigger
main-thread fallback.

## Operation serialization

Runtime-backed methods execute through a per-instance single-writer FIFO queue in
both worker and direct runtime modes:

`preflightCore`, `loadModelFromUrl`, `loadMultimodalProjector`, `unloadMultimodalProjector`,
`loadDraftModel`, `unloadDraftModel`, `getTextToSpeechCapabilities`,
`synthesizeSpeech`, `getDecisionCapabilities`, `loadDecisionHead`,
`runDecision`, `freeDecisionHead`, `getLoraAdapterCapabilities`,
`loadLoraAdapter`, `setLoraAdapter`, `removeLoraAdapter`, `clearLoraAdapters`,
`createCompletion`, `getCompletionCapabilities`, `tokenize`, `detokenize`,
`stateSaveFile`, `stateLoadFile`, `stateSaveBytes`,
`stateLoadBytes`, `getEmbeddingCapabilities`, `embed`, `embedBatch`,
`scoreNextToken`, `applyChatTemplate`.

Overlapping calls wait their turn and run in call order. A failing operation
releases the queue for the calls behind it, and separate bridge instances never
block each other.

These methods are deliberately **not** queued:

| Method | Observable guarantee |
| --- | --- |
| `cancel()` | Out-of-band control signal that reaches the running operation immediately, scoped to the active operation, including any worker generation or runtime it acquires during recovery. |
| `setLogLevel(level)` | Synchronous, best-effort control signal. Finite numeric values are truncated and clamped to `0..4`. Delivery failures are absorbed without switching execution modes. After disposal, it throws `Bridge has been disposed.` |
| `prefetchModelToCache()`, `evictModelFromCache()`, `isModelCached()` | Cache and network operations that do not enter the model runtime. |
| `getModelMetadata()`, `getContextSize()`, `isGpuActive()`, `getBackendName()`, `supportsVision()`, `supportsAudio()` | Synchronous accessors that read the current published state without entering Wasm. Direct bridges that have initialized the same `coreModuleFactory` core share its published model and projector state. |

### Cancellation while queued

`loadModelFromUrl()`, `loadDraftModel()`, `loadLoraAdapter()`,
`createCompletion()`, and `synthesizeSpeech()` accept a `signal`. An already
aborted signal or an abort while the call waits in the queue rejects the call
with an `AbortError` `DOMException`. The bridge skips the call's slot when its
turn arrives, leaving the active operation unaffected.

Once an operation has started, cancellation is scoped to that operation.
Aborting its `signal`, or calling `cancel()` while it owns the runtime,
targets the worker generations and direct runtimes associated with that
operation, including a replacement it has acquired during recovery. If it
dispatches another worker call after cancellation, the bridge sends that call
a cancellation request too. A queued successor dispatches normally once the
cancelled operation settles.

Cancellation remains cooperative, not preemptive. A direct model transfer is
checked before each stream read/write and immediately before native model-load
entry; an abort that arrives before that entry skips the native call and removes
partial files. Once an unpreemptible native call has started, cancellation waits
for it to return and then discards and cleans up its result. A load that reads
its model through an external reader (see `jsBackedModelStaging`) checks the
signal before every bounded read. An abort that arrives while llama.cpp waits on
an asynchronous read ends the load early with an `AbortError`, and the core stays
usable. A synchronous OPFS read cannot be interrupted, so that load finishes
first.

### Disposal

`dispose()` marks the bridge disposed synchronously and then tears down on the
queue. Calls made after disposal, and calls still waiting in the queue, reject
with `Bridge has been disposed.` The operation that was already running is not
interrupted by disposal — it settles first, and teardown follows. `dispose()` is
idempotent and repeated calls return the identical promise object.

## Constructor

```ts
new LlamaWebGpuBridge(config?: LlamaWebGpuBridgeConfig)
```

Creates a bridge instance. The constructor may start a worker proxy immediately,
but the llama.cpp core is initialized lazily by the first operation that needs
it.

### `LlamaWebGpuBridgeConfig`

| Option | Type | Description |
| --- | --- | --- |
| `assetBaseUrl` | `string` | Directory for omitted bridge worker, core JS and Wasm URLs. Relative values resolve against the document base or the calling worker's URL. Use an absolute directory URL in `blob:` workers and other contexts without a resolvable base URL. The trailing slash is optional. Explicit per-file URLs take precedence. |
| `coreModuleUrl` | `string` | URL for the wasm32 Emscripten JS loader, usually `llama_webgpu_core.js`. |
| `coreModuleUrlMem64` | `string` | URL for the optional wasm64 Emscripten JS loader. |
| `wasmUrl` | `string` | URL for the wasm32 `llama_webgpu_core.wasm` binary. |
| `wasmUrlMem64` | `string` | URL for the optional wasm64 wasm binary. |
| `coreModuleFactory` | `LlamaCoreModuleFactory \| Promise<LlamaCoreModuleFactory>` | Preloaded Emscripten factory. Supplying this disables worker mode because factories cannot be transferred to the worker. It also skips the default isolation check. A core that starts a pthread pool can hit `coreInitTimeoutMs` if the page cannot share memory with workers. See [the custom core contract](#custom-core-factory). A core instance holds one loaded model. Bridges that share the same core instance must serialize their calls across bridges and must not hold models at the same time. A load on either bridge releases the model in that core. When a second bridge replaces a heap-staged model, it frees the first bridge's model before downloading the replacement, even if the new load later fails. Return a separate core instance for each bridge that needs an independent model. |
| `workerUrl` | `string` | URL for `llama_webgpu_bridge_worker.js`. Defaults to a sibling of the bridge module when possible. |
| `disableWorker` | `boolean` | Force direct runtime mode. |
| `allowSingleThreadCore` | `boolean` | Set to `true` to select the single-thread defaults on pages without cross-origin isolation. When supplying core URLs, point them at single-thread cores for those pages. Single-thread cores use one CPU thread and report `core_single_thread`. A core that starts a pthread pool can still hit `Bridge core init timeout` if the page cannot share memory with workers. See [single-thread setup and timeout behavior](single_thread.md). |
| `jsBackedModelStaging` | `boolean` | Unset enables JS-backed staging on WebKit when the core supports it. `false` opts out on any browser. `true` requires JS-backed staging support. JS-backed staging places models and projectors in a private per-operation `/jsmodels-<n>` mount. A supported core stages a single model file of known decoded size in one memory-mapped wasm heap block when the effective GPU layer count is 0 or 1. Other JS-backed loads use 64 MiB JS `Uint8Array` chunks. A core with JS model FS ABI version 5 instead reads a cached model on demand, without staging it, from an OPFS file or a Cache Storage response. In a worker, a download that needs caching streams into an OPFS file under `llamadart-model-cache-v1/` instead. Neither the OPFS names nor its manifests contain the URL. A model loaded from OPFS keeps its exclusive lock while it stays loaded, so another tab loads the same model without the cache until it is released. Only the main-thread cold download, a load with `useCache: false` outside a worker and an environment without OPFS still use chunks. |
| `preferMemory64` | `boolean` | Prefer the wasm64 core when available. Defaults to `true`; the runtime can still fall back to wasm32. |
| `workerRequestTimeoutMs` | `number` | Default timeout for worker RPC calls, 2 minutes unless a method has its own default. It also sets the `embed`/`embedBatch` budget, which defaults to 10 minutes when an input has image or audio parts. |
| `workerInitTimeoutMs` | `number` | Timeout for worker initialization. |
| `workerModelLoadTimeoutMs` | `number` | Worker `loadModelFromUrl()` and `loadDraftModel()` request timeout. Defaults to 3 minutes. |
| `workerMmprojLoadTimeoutMs` | `number` | Worker `loadMultimodalProjector()` request timeout. Defaults to 8 minutes. |
| `workerCompletionTimeoutMs` | `number` | Worker `createCompletion()` request timeout. Defaults to 6 minutes. |
| `workerTextToSpeechTimeoutMs` | `number` | Timeout for a worker text-to-speech request. Defaults to 20 minutes and is refreshed by progress events. |
| `workerGenerationStallTimeoutMs` | `number` | Worker generation timeout without token events. Explicit positive values are clamped to 5 seconds–5 minutes. Without an override, the timeout is 90 seconds for text and 180 seconds for media. The media timer is disabled when the remembered `nGpuLayers` request is zero, or when the request is absent and metadata reports zero GPU layers. |
| `coreInitTimeoutMs` | `number` | Timeout while initializing the Emscripten core module. A core the bridge loaded that finishes after the timeout, or after `dispose()`, is retired with its pthread workers; a `coreModuleFactory` core is left to the application. |
| `cacheName` | `string` | Cache Storage name used by model prefetch/load helpers. Defaults to `llamadart-webgpu-model-cache-v1`. |
| `threads` | `number` | Requested llama.cpp thread count. The bridge caps this to the compiled pthread pool, and to one thread for a single-thread core on a page that is not isolated. |
| `threadsBatch` | `number` | Requested batch thread count; defaults to `threads`. |
| `threadPoolSize` | `number` | Hint for the compiled pthread pool size, used before the core can report it. |
| `nBatch` | `number` | llama.cpp batch size override. |
| `nUbatch` | `number` | llama.cpp micro-batch size override. |
| `nGpuLayers` | `number` | Default GPU layer request as a signed 32-bit integer. An invalid value throws `RangeError`. `0` selects CPU/WASM execution. If omitted, Safari below 27 with an iOS/iPadOS user agent defaults to `0`; other browsers default to full offload, subject to the Safari cap. A negative count requests full offload, also subject to the cap. An effective count of `0` or `1` enables heap staging for eligible JS-backed loads, including the WebKit default. |
| `userAgent` | `string` | User-agent override for automatic WebKit staging, the Safari GPU layer default and its cap. The Safari version check requires an Apple platform and Safari's product tokens. |
| `remoteFetchThresholdBytes` | `number` | Size threshold for trying the native remote-fetch backend for large single-file models. |
| `remoteFetchChunkBytes` | `number` | Chunk size used by remote-fetch streaming paths. |
| `mediaMaxImagePixels` | `number` | Maximum image pixel count before multimodal image downscaling. |
| `mediaMaxImageEdge` | `number` | Maximum image width/height before multimodal image downscaling. |
| `disableImageDownscale` | `boolean` | Disable bridge-side image downscaling for multimodal image parts. |
| `allowAutoRemoteFetchBackend` | `boolean` | Allow automatic selection of the native remote-fetch backend in a pthread worker when a single-file model qualifies. A single-thread worker uses streamed staging and reports `model_fetch_backend_requires_pthreads`. |
| `logLevel` | `string \| number` | Bridge/core logging level. Numeric values are clamped to the supported core range. |

Unknown config keys are accepted and may be consumed by current or future bridge
internals.

Worker timeout options are forwarded to the proxy, and `coreInitTimeoutMs` also
reaches the runtime inside the worker. Positive request budgets are truncated
and clamped to 5 seconds–1 hour; per-method settings override the global request
budget. Non-positive or non-finite settings retain the existing fallback
budgets. Worker initialization uses a 3-second–2-minute clamp (20-second
default), and core initialization uses 10 seconds–10 minutes (90-second default).
`embedBatch` restarts its budget after each finished input, so the budget bounds
one input rather than the batch.

Some operations, including text completion and embeddings, replay on the main
thread when they classify a worker failure as unusable. A native core
retirement follows the [core abort path](#native-core-aborts). CPU-mode media
completion, synthesis, and decision calls have their own recovery rules.
A switch to the main thread logs a `falling back to main thread` warning and
sets `llamadart.webgpu.execution` to `main-thread` and
`llamadart.webgpu.worker_fallback_reason` in `getModelMetadata()`.
CDN bridge workers start from a same-origin module `blob:` when core loader
URLs and any Wasm URL overrides are absolute. Use the default asset URLs or an
`assetBaseUrl` to resolve them together. The bridge keeps the direct worker
attempt with relative core URLs or when only `workerUrl` is set, without
core URLs or an `assetBaseUrl`. Firefox falls back to the page if that attempt
fails, or if the browser blocks the blob worker or its import. With
cross-origin isolation, a supported CDN pthread core can still run on the page.

### Custom core factory

Return an Emscripten module with writable or configurable `ccall`, `cwrap`,
`FS`, and filesystem method properties. The bridge wraps these properties to
prevent further native calls once the core retires.

A core instantiated in another JavaScript realm must expose that realm's
genuine `WebAssembly.RuntimeError` constructor as
`Module.llamadartWasmRuntimeError` for bare traps to retire the core. The
bridge trusts the supplied constructor. Built cores expose it. An older
cross-realm core without this export still retires through `onAbort` and
rethrows a bare trap with the core left in use.

Wrappers loaded through `coreModuleUrl` or `coreModuleUrlMem64` can use
cross-origin pthread startup by forwarding the factory options, including the
symbol-keyed hook, to a core built with support for it. Older cores, supplied
`coreModuleFactory` factories, and wrappers that drop the hook use the
core's original worker startup.

### Static properties

#### `LlamaWebGpuBridge.supportsSafariAdaptiveGpu`

`boolean` flag indicating that the bridge supports Safari's load-time GPU probe
and can retry with one GPU layer or on the CPU. Safari versions older than 27
and unidentified Safari versions default to a one-layer cap.

#### `LlamaWebGpuBridge.supportsCompletionUsage`

`true` when `createCompletion` accepts `onUsage`. Bridges before v0.1.54 lack
the flag; through v0.1.52 their worker mode rejects a function option with a
`DataCloneError`. Check it before passing `onUsage`.

#### `LlamaWebGpuBridge.supportsModelCacheQuery`

`true` when the bridge exposes `isModelCached()` and accepts `useCache` in
`loadMultimodalProjector()`. Earlier bridges lack the flag.

#### `LlamaWebGpuBridge.supportsJsBackedModelStaging`

`true` when the bridge honors `jsBackedModelStaging`, checks worker support
before dispatching an explicit staging load, and validates the core ABI before
staging. Bridges before v0.1.92 lack the flag. Bridges before v0.1.87 ignore
the option.

#### `LlamaWebGpuBridge.supportsCallerModelSource`

`true` when the bridge has `loadModelFromSource()`. In worker mode, the bridge
also checks that the worker declared the same flag before it dispatches a
source load, and rejects with `ModelStagingError` (`MODEL_SOURCE_UNSUPPORTED`)
when the scripts come from different releases. The core must support it too:
check `externalModelReader` in the `preflightCore()` result.

#### `LlamaWebGpuBridge.supportsRemoteFetchAbort`

`true` when the bridge can cancel a fetch-backed (WasmFS) model load while its
network requests are in flight, see
[cancelling a model load](#cancelling-a-model-load). In worker
mode the worker declares the same flag in its handshake; `supportsRemoteFetchAbort()`
on an instance returns `true` until a core is loaded, then whether that core can
cancel the load: `false` for a core older than `v0.1.99` or a single-thread core
(`preflightCore()` reports it as `remoteFetchAbort`). In worker mode it is also
`false` until the worker is ready, and the worker reports its core when it loads.
A load cancelled on a core that cannot cancel it still keeps the runtime note
`model_fetch_backend_cancel_unavailable` in `getModelMetadata()`, although the
cancelled load otherwise leaves the previous model's metadata alone. A bridge script and worker script from
different releases never fail a load: it runs unarmed and cancellation behaves
as before, waiting for the whole transfer.

#### `LlamaWebGpuBridge.cancelRemoteFetch(handle)`

Cancels the fetch-backed load that issued `handle` and returns `true`, or
returns `false` for a malformed handle. It can be called from any thread that
holds the handle.

#### `LlamaWebGpuBridge.supportsCorePreflight`

`true` when the bridge exposes `preflightCore()`. Bridges before v0.1.93 lack
the flag. In worker mode, the bridge also checks the worker's support before
dispatching preflight.

## Model loading and cache helpers

When text generation on wasm64/WebGPU qualifies for CPU recovery, the reload
preserves the model's resolved native load settings, including sequence count,
batch sizes, memory mapping/locking, KV cache types, flash attention, RoPE and
device split settings. It changes GPU placement to CPU and retains the existing
memory32 preference and transfer safeguards for recovery. Thread counts remain
subject to the replacement core's pool. Recovery
continues to refuse active LoRA adapters and speculative generation. A replacement worker or the main-thread fallback
reloads a recovered model on CPU as well.

### `preflightCore()`

```ts
preflightCore(): Promise<CorePreflightResult>
```

Initializes the selected core before any model transfer, using the same core
selection, threading configuration, and memory64 fallback as a model load.
It does not probe WebGPU. A successful preflight downloads and compiles Wasm
once, and subsequent model loads reuse that core. Repeated preflights return
copies of the cached result. You can retry after a Wasm or transient core
initialization failure. The browser caches a failed loader import by URL. To
retry that import, reload the page or use a different loader URL.

| Field | Value |
| --- | --- |
| `variant` | `wasm32` or `memory64`. |
| `threading` | `threaded` or `single-thread`, based on the initialized core. |
| `execution` | `worker` or `main-thread`, reflecting the execution mode used. |
| `fallback` | Whether memory64 initialization fell back to wasm32. |
| `fallbackReason` | `unsupported`, `timeout`, or `init_error` for a memory64 fallback. Otherwise `null`. |
| `loaderUrl` | The selected loader URL or specifier. `null` for `coreModuleFactory`. |
| `wasmUrl` | The Wasm URL from the explicit override, resolved assets, or the loader's `locateFile` call. `null` if unavailable. |
| `externalModelReader` | `true` when the core reads a model on demand (JS model filesystem API version 5), which `loadModelFromSource()` needs. Absent from a bridge before this field, and from a worker script that predates it. |
| `callerModelSource` | `true` when the core and the selected execution path can load a single GGUF from a caller-held Blob, File, or file handle. |
| `callerModelSourceListsAndCompanions` | `true` when the selected execution path supports caller-held GGUF shard lists, projectors, and drafts, and the core supports both the external reader and the external draft loader. A worker must advertise list and companion support and report the core check. |
| `remoteFetchAbort` | `true` when the core can cancel a fetch-backed model load: it exports the cancel word and is threaded. `false` for an older or single-thread core. Absent from a bridge before this field, and from a worker script that predates it. |
| `buildIdentity` | The compiled core's [build identity](build_identity.md). An unidentified build returns `''`. An older core without the export returns `null`. Older bridges and worker scripts omit the field. |

Core retirement invalidates the cached result. The next preflight initializes
the replacement core without restoring the previous model. After `dispose()`,
preflight rejects with `Bridge has been disposed.`

### `CoreAssetError`

`preflightCore()` and model loads can report `CoreAssetError` when a diagnostic
GET finds that the final core candidate's loader or Wasm is missing, unreachable,
or served with a response type that indicates the wrong asset. A preflight
against a worker that lacks the capability flag also rejects with this error.
The class and its fields are preserved across the worker boundary.

| Field | Value |
| --- | --- |
| `code` | `CORE_ASSET_UNAVAILABLE` for an asset failure or `CORE_PREFLIGHT_UNSUPPORTED` for an older worker. |
| `asset` | `loader`, `wasm`, or `worker`. |
| `url` | Asset URL with credentials, search, and fragment removed, or `null`. The error message uses the same redaction. |
| `httpStatus` | HTTP status if a diagnostic response was received. Otherwise `null`. |
| `variant` | `wasm32`, `memory64`, or `null` when the error is independent of the core. |

Core initialization logs and passthrough errors also redact core asset URLs.
In passthrough errors and logs, the query and fragment of an absolute URL are
removed up to the next whitespace, quote, or angle bracket, so separate URLs
with whitespace or redact each URL before joining them.
Loader syntax or reference errors, missing factory exports, isolation and
pthread worker errors, and core initialization timeouts retain their original
classification. A plausible asset response also preserves the initialization
error, for example a `WebAssembly.CompileError` caused by corrupt Wasm.

### `loadModelFromUrl(url, options?)`

```ts
loadModelFromUrl(url: string | string[], options?: LoadModelOptions): Promise<unknown>
```

Loads a GGUF model from one URL, an explicit shard URL array, or an auto-expanded
split GGUF URL such as `model-00001-of-00002.gguf`. The bridge streams model
bytes into the active WASM filesystem unless the native remote-fetch backend is
used for a qualifying large single-file model.
For full wasm32 responses with a valid `Content-Length` hint between 1 GiB
and 2 GiB minus one byte, the writer attempts to reserve filesystem capacity before streaming. It resets
the logical file length before writing and falls back to incremental writes if
the reservation fails. A CORS response can hide compression headers, so its
length is only an allocation hint when the encoding is unknown. Visibly
encoded, resumed and unknown-size responses keep incremental writes.

For an interrupted streamed download, the bridge validates an open-ended
range response using a matching strong ETag, the same final URL, and a
consistent identity-encoded `Content-Range`. When `Content-Range` is hidden,
a matching identity-encoded `Content-Length` for a known remainder also
verifies the range. A changed URL, differing comparable strong ETags, or
contradictory byte lengths or offsets restart the shard at byte zero.
The bridge remembers the first comparable strong ETag for each encoding
across interruptions. A tag first seen on a range can detect a later change
for that encoding while the original prefix stays unvalidated.
Missing or weak ETags and lengths measured with different or unknown
encodings can leave a resume unvalidated. A same-size revision change can
go undetected on this path.

The bridge checks the staged byte count against any known decoded size
before initializing the model. Earlier responses' declared ends still bound
the minimum size when a later range is shorter or omits size metadata. If an
interrupted range runs past its declared end, the bridge restarts the shard
from byte zero. An identity-encoded `206` response to a full GET that declares
a range starting at byte zero must match its declared span, including when
the total is `*`. If the response exposes numeric totals in both
`Content-Range` and `X-Linked-Size`, they must agree. For cross-origin
downloads, expose `ETag`, `Content-Range`, and any `Content-Encoding` with
`Access-Control-Expose-Headers`. When `Content-Encoding` is absent, the bridge
can establish identity encoding if it can read an exposure list that includes
`Content-Encoding` or `*`. If the encoding is unknown, HTTP length headers
are hints and the bridge resumes without range validation.

Relative URLs resolve against the page's base URL (`document.baseURI`, so a
`<base href>` applies) in both runtimes; worker mode resolves them before
posting them to the worker.

Common `options` keys:

| Option | Description |
| --- | --- |
| `progressCallback(progress)` | Receives aggregate `{ loaded, total }` events. Split models may also include shard progress metadata. `loaded` can decrease when a shard restarts from zero. |
| `signal` | `AbortSignal` used to cancel model transfer and native loading. A native load blocks its worker, see [cancelling a model load](#cancelling-a-model-load) for what it can interrupt. |
| `onRemoteFetchCancelHandle(handle)` | Called, and awaited, before each native model load (fetch-backed or staged, including Safari probe reloads) in the realm that hosts the core. See [cancelling a model load](#cancelling-a-model-load). The bridge-owned worker sets it itself. |
| `nCtx` | Context size. Defaults to the bridge runtime default, initially 4096. |
| `nThreads`, `nThreadsBatch` | Per-load thread overrides, capped to the active runtime. |
| `nGpuLayers` | GPU layer request as a signed 32-bit integer. An invalid value rejects the load with `RangeError`. Use `0` for CPU/WASM mode or a negative value to request full offload. If omitted, the runtime uses its current request, starting with the configured count or the browser default above. The GPU probe sets the effective count to `0` when WebGPU is unavailable. Otherwise Apple Safari applies its per-load cap. Both keep the stored request. An effective count of `0` or `1` selects heap staging for eligible JS-backed model loads. Uncapped full offload uses JS chunks when JS-backed staging is enabled. |
| `useMmap` | Pass `false` to keep eligible JS-backed model loads on JS chunks. |
| `safariMaxGpuLayers` | Per-load Safari GPU layer cap. Apple Safari before 27 or with an unknown version defaults to one layer, including for full-offload requests. Safari 27 and newer default to no cap. On Apple Safari, finite values up to `2147483647` set a maximum (rounded down to an integer of at least `1`). Larger values, including `Infinity`, opt out. |
| `safariGpuProbe` | Set to `false` to skip the Safari load-time GPU probe. |
| `nBatch`, `nUbatch` | Per-load batch and micro-batch overrides. |
| `rerankingContext` | Create a [RANK context](#reranking) before returning. A failure rejects the load and releases the loaded model. |
| `useCache`, `force` | Cache Storage controls for HTTP(S) model responses. A cache miss writes the model to Cache Storage during the download. If the cache write fails, the download can still finish and load the model. Cancellation during transfer discards the incomplete entry. WebKit stores 16 MiB parts and a manifest. A Web Lock allows one context to store a given model in a given cache at a time. When a load needs to download a model and the lock is busy, Web Locks are unavailable, or `crypto.randomUUID()` is unavailable, the load proceeds uncached. The cache layout is private on every engine. Use `isModelCached()` to check for a cached model. |
| `streamResumeRetries` | Maximum retry count per shard for resuming or restarting a streamed model download. |
| `remoteFetchThresholdBytes`, `remoteFetchChunkBytes` | Per-load remote-fetch tuning. |
| `forceRemoteFetchBackend` | Force the native fetch backend for a single-file model in a worker. On a single-thread worker, the load rejects with `SingleThreadCoreError` (`code: 'SINGLE_THREAD_CORE_UNSUPPORTED'`, `feature: 'remote_fetch_backend'`). Page-thread loads use streamed staging. |
| `loadMtp` | Loads the model's MTP layers, which `draft-mtp` speculative decoding needs. Defaults to `false`. |
| `speculativeRollbackTokenMax` | llama.cpp's `n_rs_seq`: rollback snapshots per sequence. A model with recurrent state, such as Qwen3.5, needs at least the draft length for `draft-*` speculative decoding. Defaults to `0`. |

#### Cancelling a model load

A fetch-backed load runs one native call that blocks the thread hosting the
core until every WasmFS request has finished. No JavaScript runs on that thread
meanwhile, so neither a `cancel` message, an `AbortSignal` listener nor
`cancel()` can act inside the worker. The load is cancelled through a shared
cancel word in the core's Wasm memory instead: any thread raises it, and the
core's proxy thread polls it while a request is in flight, aborts that request,
and starts no further one. The load rejects with an `AbortError`, never falls
back to streamed staging, and the core and a following load are unaffected.

- **Bridge-owned worker** (the default): the bridge hands the handle to the
  page before the worker blocks, and `signal`, `cancel()` and `dispose()` raise the word.
  Nothing else is needed.
- **Application-owned worker** (`disableWorker: true` inside your own worker):
  `signal` works at every point where the worker's event loop runs: before the load and
  while `onRemoteFetchCancelHandle` is awaited. It cannot fire while WasmFS blocks the worker.
  For that window, pass the handle to a thread that stays free (`postMessage` it to the page)
  and call `LlamaWebGpuBridge.cancelRemoteFetch(handle)` there.

```js
// in the application's worker
await bridge.loadModelFromUrl(url, {
  forceRemoteFetchBackend: true,
  onRemoteFetchCancelHandle: (handle) => postMessage({ type: 'cancel-handle', handle }),
});

// on the page
cancelButton.onclick = () => LlamaWebGpuBridge.cancelRemoteFetch(handle);
```

Treat the handle as opaque: its `view` is backed by the core's whole Wasm
memory, so pass it only to code that already trusts the core. A cancel after the
load finished has no effect, and a handle only ever cancels the load that issued
it or an earlier one. The poll period is 20 ms while the page is in the
foreground; a hidden tab can throttle timers and delay the abort of a request
that is already in flight. No request starts after the cancel in any case.
A core built before this release has no handle: the callback is not called, the
load runs unarmed, and the note `model_fetch_backend_cancel_unavailable` is recorded.

The same handle cancels a staged load (JS-chunk, heap or caller-source staging)
while llama.cpp loads the model. llama.cpp's load progress callback checks the
cancel word, and the `cancel()` request, after each tensor and, when the file is
read without mmap, between 16 MiB reads (an mmap load checks per tensor). A
cancelled load frees the model and rejects with an `AbortError` (native code
`-8`, note `model_load_cancelled`; the note `model_load_cancel_armed` marks a
load whose handle was handed out). Through a bridge-owned worker, a cancel that
reaches only the native load (not `signal`, `cancel()` or `dispose()`) can
reject with a plain `Error('Model load was cancelled.')` instead of an
`AbortError`. On a single-thread core the cancel must be requested from code
that runs while the load yields to the event loop, so these parts stay
uninterruptible and finish before the rejection:

- a CPU-only (`nGpuLayers: 0`) load on a single-thread core, and loads that read
  the file synchronously on the page thread;
- context creation after the weights are loaded;
- projector, draft-model and LoRA loads.

A staged load never records `model_fetch_backend_cancel_unavailable`; a core
without a handle loads unarmed.

The default Safari cap uses the major version from a standalone numeric
`Version/` product in the Apple Safari user agent. Safari-like user agents
that match the legacy detector continue to use its one-layer default cap and
completion probe. For a pooled-embedding model on recognized Apple Safari,
the probe runs two distinct prompts. If a prompt exceeds the effective
microbatch, the bridge tries a shorter pair. If that pair still exceeds the
microbatch, the bridge keeps the current GPU layers and records
`safari_gpu_probe_skipped_input_too_long`. Each embedding must match the native
output dimension, contain only finite values and have at least two components
with magnitude 0.001 or higher. Each L2 norm must differ from 1 by less than
0.01, and the cosine similarity must be below 0.999. Text models and older
cores without embedding capabilities use the completion probe. If the probe
fails, the bridge retries at one GPU layer when possible, then on the CPU.

Returns the underlying load result from the active runtime. After a successful
load, metadata and capability helpers reflect the loaded model.

A model or projector transfer that fails length validation rejects with an error
named `ModelTransferLengthError` and `code: 'MODEL_TRANSFER_LENGTH_ERROR'` in both
direct and worker modes.

Calling it again replaces the loaded model in the same runtime, in both direct
and worker modes. The bridge first frees the current model, its multimodal
projector and any remaining filesystem copies, then downloads the new model, so both
never occupy the WASM heap at once. If the download or native load then
fails after release, that runtime has no loaded model. In worker mode, see
[native core aborts](#native-core-aborts) for when the previous source can
still be restored. If no source remains, call `loadModelFromUrl()` again.
The core refuses the release while a generation or speech synthesis is
active, and the current model stays loaded. Load a projector, LoRA adapters and a draft model again
after switching models.

### `loadModelFromSource(source, options?)`

```ts
loadModelFromSource(
  source: ModelFileSource | readonly ModelFileSource[],
  options?: LoadModelFromSourceOptions,
): Promise<unknown>
```

Loads a GGUF that the page already holds. Each `ModelFileSource` is a `Blob`,
a `File`, or a `FileSystemFileHandle` from the origin private file system
or a file picker. For a split GGUF, pass every shard in order, starting with
`split.no = 0`. Each shard's `split.count` must equal the list length and
its `split.no` must match its zero-based position. Caller filenames may be
arbitrary. A list containing one source loads like a single source.

The core reads each file on demand in bounded 16 MiB steps. The bridge neither
downloads nor caches it and avoids staging a full copy in JavaScript or the
Wasm heap. Other options are those of `loadModelFromUrl()`, except that the cache
and download options (`useCache`, `cacheName`, `force`, and the fetch, resume
and remote-fetch options) and `jsBackedModelStaging` have no effect and
`useMmap: true` is ignored (`model_mmap_disabled:external_reader`): a mapping
would copy the whole file into the heap. `signal` and `progressCallback`
(one event with the total byte size of all sources) work as for a URL load.

Call [`preflightCore()`](#preflightcore) and check `callerModelSource === true`
for a single GGUF, or `callerModelSourceListsAndCompanions === true` for shard
lists and caller projectors or drafts. An older facade can omit these fields.
An older worker that supports single sources can still report
`callerModelSource: true`, while the combined flag is false if the worker
omits the external draft loader check. A core without the external reader
rejects with `MODEL_SOURCE_UNSUPPORTED` before the loaded model is released.

**Lifetime.** Keep the source valid and unchanged while the model is loaded. The
bridge keeps a reference to your source, not a copy, and reads it again for any
reload it performs itself: a worker restart, the fallback to the main thread and
CPU recovery after a generation failure. It never writes to your handle, never
closes it, and never reads another file. Loading another model, `dispose()` and
a core abort release the reference.

- A `Blob` or `File` is an immutable snapshot. A reload reads the same bytes. If
  the browser can no longer read the underlying file, the load rejects with
  `MODEL_READ_FAILED`. A `File` that came from an OPFS handle's `getFile()` is not
  a snapshot in every browser; pass the handle instead.
- A `FileSystemFileHandle` is a live file. The bridge records its size,
  `lastModified` and a content fingerprint when you call `loadModelFromSource()`.
  The fingerprint hashes the first and last 64 KiB and 16 evenly spaced 64 KiB
  stripes between them, so its cost does not grow with the file; a file of
  1 MiB or less is hashed whole. The bridge compares all three at every open,
  including a reload after a restart, and once more when the native load returns.
  A difference rejects with `MODEL_SOURCE_CHANGED` and the model is freed.
- **Only an exclusive lock guarantees the bytes.** In a worker the bridge opens
  its own `FileSystemSyncAccessHandle` on an OPFS handle and keeps it open for as
  long as a model loaded from it exists. Nothing, including you, can write the
  file in that time: `createWritable()` and `createSyncAccessHandle()` reject with
  `NoModificationAllowedError`, so a reload inside the same worker (CPU recovery)
  reads the bytes it loaded. A restart replaces the worker, which ends the lock;
  until the new worker reopens the file it can be written, and the reload is
  checked only by the size, `lastModified` and fingerprint described below. The bridge closes the handle when the model unloads (another
  load replaces it, `dispose()`, a core abort or the worker ending) and when a
  load fails or is cancelled. Close your own handles and any writer before you
  call `loadModelFromSource()`, and load another model or dispose the bridge
  before you edit the file. If another context already holds a sync access handle
  on an OPFS file, the load rejects with `MODEL_SOURCE_BUSY` whatever error name
  the browser reports, and never reads a file that can change.
- **Everything else is best effort.** On the main thread, or for a handle outside
  OPFS such as a file picker handle (a worker's sync access handle is refused there
  for a reason other than a lock), the bridge holds no lock and reads the live
  file (`caller_opfs_blob`). Detection then rests on the size, `lastModified` and
  the sampled fingerprint. Some browsers keep the size and `lastModified` across
  an in-place write (Chromium's in-memory OPFS, in private windows and Playwright,
  does), and an edit in bytes between the sampled stripes changes none of the
  three, so such an edit is not detected and the model can load changed bytes.
  Do not write a source while a model loaded from it can still be reloaded.
  Your handle is untouched either way.

**Errors.** All are `ModelStagingError` and keep their `code` across the worker.
The core stays usable for another load after each, and a failed load leaves no
model loaded.

| Code | Meaning |
| --- | --- |
| `MODEL_SOURCE_INVALID` | The source or list is empty, the source is unreadable, its type cannot be used or sent to the worker, its GGUF metadata is invalid or truncated, or the shard metadata disagrees with the number or order of sources. |
| `MODEL_SOURCE_UNSUPPORTED` | The core or the worker script cannot read a caller source. |
| `MODEL_SOURCE_SPLIT_UNSUPPORTED` | A single-source load received one shard of a split GGUF (`split.count` above 1). For a target model, pass the full ordered list. Projector and draft loads accept one GGUF file. |
| `MODEL_SOURCE_CHANGED` | A handle's file no longer has the size, modification time or sampled content it had when you handed it over, at an open or when the native load returned. The loaded model is freed. |
| `MODEL_SOURCE_BUSY` | In a worker, the bridge could not open a sync access handle on an OPFS file, normally because another context holds one (the message names the browser's error). Close that handle and load again. A worker that replaces another worker can see this briefly in Firefox. |
| `MODEL_READ_FAILED` | A read of the source failed during the native load. A caller source has no cache entry to replace, so there is no retry. |

### `prefetchModelToCache(url, options?)`

```ts
prefetchModelToCache(url: string | string[], options?: LoadModelOptions): Promise<unknown>
```

Fetches model URL(s) into Cache Storage without loading them into llama.cpp.
A later JS-backed load reads the Cache Storage entry on demand.
This uses a direct runtime helper even when the main bridge instance is currently
worker-backed. Use it to warm the browser cache before calling
`loadModelFromUrl()`. After a successful cache-enabled HTTP(S) prefetch with
Cache Storage available, [`isModelCached()`](#ismodelcachedurl-options) reports
the committed record in the same cache. Other URL schemes load uncached.
Prefetch rejects empty responses, including HTTP 204, before storing them.
If a committed WebKit record is missing a part, prefetch downloads it again.

If a WebKit prefetch needs to download a model and cannot acquire its cache
lock or generate a UUID, it downloads the body and then rejects with the
message `Failed to store prefetched model in browser cache.`

### `evictModelFromCache(url, options?)`

```ts
evictModelFromCache(url: string | string[], options?: Record<string, unknown>): Promise<unknown>
```

Removes one model URL, explicit shard array, or expanded split-model URL set from
Cache Storage, including both whole-body entries and WebKit part entries, and
from OPFS when a worker stored it there. An OPFS entry that a reader holds open
stays until that reader closes.
Eviction skips a model while an active store or cache cleanup holds its lock.
This includes cleanup in the same context immediately after cancellation.
Removing part entries requires Web Locks. Returns whether any requested model
or shard was removed. After successful eviction of an individual URL,
`isModelCached()` for that URL returns `false` unless another writer commits it.

### `isModelCached(url, options?)`

```ts
isModelCached(url: string | string[], options?: ModelCacheQueryOptions): Promise<boolean>
```

Resolves `true` when the bridge cache holds a committed record for every HTTP(S)
URL. A committed OPFS file counts on every engine. WebKit also counts a
whole-body entry or a committed manifest with every expected part key. On other
engines, only the whole-body entry counts in Cache Storage. Pass `options.cacheName` to select a cache.
The default is the bridge's configured `cacheName`.

An explicit shard array or a split GGUF filename requires every shard. Relative
URLs resolve against the document base URL or the app-owned worker's script URL.
URL fragments are ignored. Empty input, missing entries, unavailable Cache
Storage, and lookup errors resolve `false`.

The query leaves Cache Storage and loaded-model metadata unchanged. It uses no
Web Lock and consumes no response bodies. It can run during another bridge
operation, including when the bridge is worker-backed. An in-progress part store
becomes visible after its manifest commits. An older committed manifest stays
visible during a refresh. The query checks part keys without reading their
contents. A cache-enabled model load that finds a damaged part can recover
from the network.

## Text generation

### `createCompletion(prompt, options?)`

```ts
createCompletion(prompt: string, options?: CompletionOptions): Promise<string>
```

Runs llama.cpp generation for a loaded model and resolves to the final generated
text. The bridge cleans up active generation state before returning or throwing.
Once a worker delivers text or logprobs, a worker failure rejects the completion
with the original error. Automatic fallback can restart before either callback
has delivered output.

Common `options` keys:

| Option | Description |
| --- | --- |
| `nPredict` | Maximum number of generated tokens. Defaults to `256`. |
| `temp` | Sampling temperature. Defaults to `0.8`. |
| `topK` | Top-k sampling. Defaults to `40`. |
| `topP` | Top-p sampling. Defaults to `0.95`. |
| `minP` | Min-P threshold from `0` to `1`, applied after top-p. Defaults to `0`, which disables it. |
| `penalty` | Repetition penalty over the last 64 tokens of the prompt and this completion, as in native llamadart: the prompt counts only for a text prompt without `penaltyPromptTokens: false` and either no `grammar` string or an explicit `penaltyPromptTokensWithGrammar: true`. Defaults to `1.1`; `1` disables it. |
| `presencePenalty` | Subtracted once from the logit of each token in the same 64-token window as `penalty`. Defaults to `0`, which disables it. |
| `penaltyPromptTokens` | `false` keeps the prompt out of the `penalty` and `presencePenalty` window, as a `grammar` does. It exists for callers that drop a grammar native llamadart keeps: llamadart drops a lazy tool-call grammar on a core without `lazyGrammar` and sets this so the output matches native, which does not count the prompt when a lazy grammar is set. Omitted or `null` means `true`; any other non-boolean rejects with a `TypeError`. A core whose `getCompletionCapabilities()` lacks `penaltyPromptTokens` never counts the prompt. |
| `typicalP` | Typical sampling mass, above 0 and at most 1. Runs after top-k. Defaults to 1 (disabled). Requires the `typicalP` capability when enabled. |
| `topNSigma` | Positive top-n-sigma multiplier. Runs before top-k. Defaults to -1 (disabled). Requires the `topNSigma` capability when enabled. |
| `xtcProbability`, `xtcThreshold` | XTC runs after min-p. With the given probability (0 to 1, default 0), it removes all candidates at or above the threshold except the least likely of those candidates. The threshold must be above 0 and at most 0.5 (default 0.1). A custom threshold requires a positive probability and the `xtc` capability. |
| `dynatempRange`, `dynatempExponent` | Dynamic temperature replaces fixed temperature with an entropy-dependent value. The range is nonnegative (default 0, disabled) and the exponent is positive (default 1). A custom exponent requires a positive range. When enabled, requires the `dynatemp` capability, `temp` at most 1000000, and `temp - dynatempRange` at least 0.01. Rejects a nonempty grammar, `thinkingBudget`, `ignoreEos`, and token bans from `logitBias`. |
| `mirostat`, `mirostatTau`, `mirostatEta` | Set `mirostat` to 1 or 2 to run the corresponding version after fixed positive `temp`. It replaces top-k, top-p, min-p and the distribution sampler. Requires `mirostat` capability and rejects enabled typical sampling, top-n-sigma, XTC or dynamic temperature. Mode 0 (default) disables it and requires the defaults for target surprise (5) and learning rate (0.1). Both parameters must be positive. |
| `dryMultiplier`, `dryBase`, `dryAllowedLength`, `dryPenaltyLastN`, `drySequenceBreakers` | DRY penalizes repeated sequences after the regular penalties. Multiplier 0 (default) disables it. With a multiplier above 0 and at most 100, requires `dry` capability. The base ranges from 1 to 100 (default 1.75). The allowed repeated length is a nonnegative integer (default 2) smaller than the history window (default 64), capped at context size. DRY follows the same prompt policy as the regular penalties. Breakers default to newline, colon, double quote and asterisk. An empty list uses none. Use at most 64 distinct nonempty breakers of at most 40 UTF-8 bytes without NUL. Settings that could overflow the remaining logits under a grammar, thinking budget or token bans reject. |
| `logitBias` | Record from vocabulary token IDs to biases from -10000 to 10000, applied before the regular penalties. Negative infinity bans the token and cannot be combined with a nonempty grammar, a thinking budget or dynamic temperature. At least one token must remain after bans and `ignoreEos`. Requires `logitBias` capability for a nonempty record. |
| `ignoreEos` | Suppress all end-of-generation tokens in target sampling. Omitted, `null`, or `false` preserves normal stopping. Requires the loaded runtime to report `ignoreEos: true` and rejects a nonempty grammar. The token limit and cancellation still apply. Speculative draft samplers can propose end-of-generation tokens, which the target rejects. |
| `penaltyPromptTokensWithGrammar` | Explicitly counts a text prompt in the penalties window while a grammar string is attached. Only the history samplers receive prompt tokens; prompt trigger text cannot activate grammar or advance the reasoning sampler. Omitted, `null`, or `false` preserves grammar defaults. Requires the loaded core's same-name capability to be literal `true`; a missing/false probe rejects before generation. Missing grammar, media parts, and `penaltyPromptTokens: false` reject. |
| `grammar` | Optional llama.cpp GBNF grammar with a `root` rule, or the `grammarRoot` rule. An invalid grammar rejects before generation starts with an error containing `(invalid grammar)`; worker mode rethrows it without falling back to the main thread. Each rejection leaks the partly parsed grammar (a few KiB at most for typical grammars), so validate generated grammars before sending them in a loop. |
| `grammarRoot` | Rule the `grammar` starts from. Defaults to `root`; a grammar without that rule rejects with `(invalid grammar)`. |
| `grammarLazy` | `true` applies `grammar` only after a `grammarTriggers` entry fires, as llama.cpp's lazy grammar (`llama-server`'s `grammar_lazy`) does; see [Lazy grammars](#lazy-grammars). Needs a non-empty `grammar` and at least one trigger. Omitted or `null` means `false`. |
| `grammarTriggers` | Array of `{ type: 'word' \| 'pattern' \| 'pattern-full', value }` or `{ type: 'token', token }` that fire a lazy grammar. Always validated; applied only when `grammarLazy` is `true`. |
| `seed` | Integer seed; random when omitted. |
| `thinkingBudget` | `{ maxTokens, startTag, endTag, forcedMessage?, pauseGrammar? }`: llama.cpp's reasoning budget. After `maxTokens` tokens inside a block opened by `startTag`, plus any that finish a UTF-8 character, the sampler forces `forcedMessage` (default empty) and `endTag`. A block the prompt leaves open counts from the start of generation, so `maxTokens: 0` forces the end at once. Each new `startTag` gets a fresh budget. A grammar constrains `startTag` like any other text, then pauses until a natural end or the forced close completes, unless `pauseGrammar` is `false`: that keeps the grammar applied inside the block, for one that takes the block and `endTag` itself (such as one written for a prompt that ends inside the block; paused, it resumes at its start and takes the reply as reasoning) and so accepts `forcedMessage` and `endTag` wherever the budget can run out; a kept grammar that rejects the forced end tag fails the generation with `Grammar rejected every candidate token`. Omitted, `null` or `true` pauses it; `false` needs the `thinkingBudgetPauseGrammar` capability. `maxTokens` is an integer from `0` to `2147483647`; the tags must be non-empty. Each tag is tokenized on its own, as native llamadart does: with a vocabulary that adds a leading space to text, such as Llama 2's SentencePiece, a tag in the prompt matches only after a space, and the forced end tag starts with one. Text-only prompts: with `parts` it rejects. |
| `onUsage(usage)` | Called at most once, before the promise resolves or rejects with `AbortError`, if an attempt reported `CompletionUsage`. See [Completion usage](#completion-usage). |
| `onToken(piece, currentText)` | Token callback. By default `piece` is a `Uint8Array` containing complete UTF-8 characters; see [Streamed text](#streamed-text). `currentText` is the text streamed so far. Direct runtime mode provides it by default; worker mode provides `''` unless `emitCurrentTextOnToken: true` is set. |
| `topLogprobs` | Integer from 0 to 20. `0` reports the sampled token only. A positive value also reports up to that many highest-scoring tokens. Omit or pass `null` to disable. Requires `getCompletionCapabilities()` to report `topLogprobs: true` and rejects speculative decoding. |
| `onTokenLogprobs(entries)` | Receives `TokenLogprobs[]` in generation order before the corresponding `onToken` text and before the completion settles. The runtime computes logprobs only when both this callback and `topLogprobs` are supplied. |
| `signal` | `AbortSignal` for this operation. An abort before dispatch or during worker generation rejects with `AbortError`. An abort during active direct generation can resolve with partial text. |
| `warmup` | Marks a warmup generation. Some multimodal worker setup failures return an empty string instead of failing warmup. |
| `emitCurrentTextOnToken` | Direct runtime defaults to current text and uses `null` when set to `false`; worker mode sends current text only when this is `true` and otherwise sends `''`. |
| `tokenEventEncoding` | `'bytes'` (default) sends `Uint8Array` pieces; `'text'` sends string pieces. Worker events may already provide text pieces. |
| `tokenEventFlushMs` | Worker mode coalesces token events for up to this many milliseconds, for both byte and text encoding. `0` (default) disables coalescing. Values are clamped to `0..200`. |
| `tokenEventFlushChars` | When worker coalescing is enabled, flush once the buffered decoded text reaches this many JavaScript characters. `0` (default) disables the size threshold. Values are clamped to `1..1024` when positive. |
| `parts` | Optional multimodal parts after a projector is loaded. Image parts require `{ type: 'image', bytes }` or `{ type: 'image', url }`; audio parts require `{ type: 'audio', samples }`, `{ type: 'audio', bytes }`, or `{ type: 'audio', url }`. `bytes` and `samples` accept an `ArrayBuffer`, any `ArrayBuffer` view, or a number array. Image `width` and `height` identify raw RGB bytes when their dimensions match the byte length. |
| `mediaMaxPredict` | Cap for multimodal generation token count. |
| `speculativeDecoding` | `{ strategies, ... }`: llama.cpp speculative decoding; see [Speculative decoding](#speculative-decoding). |

With Mirostat, DRY or logit bias enabled, `penalty` must be from 0.001 to 100,
`presencePenalty` from -100 to 100, and a positive `temp` from 0.000001 to
1000000.

The Wasm image decoder accepts BMP, GIF, JPEG, Netpbm (PNM), PNG, and TGA.
The switch from stb_image to Wuffs in llama.cpp v1.2.0 removes PSD,
Radiance HDR, and Softimage PIC decoding from the core. When image downscaling
is enabled, the bridge can also convert browser-supported formats to PNG.

When multimodal worker setup, restore, or completion fails with
`ModelTransferLengthError` or a `ModelStagingError` while JS-backed staging is
enabled or automatic, a regular `createCompletion()` rejects with the typed
error. These errors do not trigger a recovery retry or a main-thread replay. A
multimodal warmup (`warmup: true`) returns `''` instead. If the failure also
retires the native core, the bridge still replaces that worker when possible.
This applies to the target model and projector; a remembered draft model is
reloaded on a best-effort basis, as described under [Draft models](#draft-models).

`thinkingBudget.naturalEndTags` is the complete ordered list of natural ends,
including any normal close. Supply a non-empty array to use this option, which
requires `thinkingBudgetMultiEnd`. By default only `endTag` closes the block.
The forced close still uses `forcedMessage` followed by `endTag`.
`thinkingBudget.grammarReplayEndIndex` selects the natural end that a paused
tool grammar must accept when the reasoning block closes. Supply an index in
`naturalEndTags`. Omit the index or set it to `-1` to disable replay.

Call `cancel()` or abort the supplied signal to request a best-effort stop.
A bare `cancel()` can resolve with partial or empty text if generation
returns normally. If a worker call fails after cancellation, it can reject
with `AbortError`.

#### Streamed text

The bridge decodes the generated bytes itself, so the pieces always add up to
the returned text:

- A character split across tokens is held back until it completes, and
  `currentText` never includes that incomplete tail.
- Bytes that can no longer form a character stream as U+FFFD at once. An
  incomplete character left when generation stops, is cancelled or reaches
  `nPredict` is delivered as U+FFFD in the last piece.
- A leading U+FEFF is kept, and output after a NUL byte is delivered.
- After `cancel()`, pieces generated before the runtime reads it still stream
  until the call returns, in worker mode too. An aborted `signal` stops worker
  pieces at once and rejects with an `AbortError`.

Cores built before this behavior lack `llamadart_webgpu_last_output_bytes_json`.
With them the bridge keeps its previous behavior: it reads the output as a C
string, which stops at a NUL byte and can decode a split character in the first
16 bytes as a wrong one.

#### Streamed token logprobs

Each `TokenLogprobs` has `sampled: ScoredToken` and `top: ScoredToken[]`.
A `ScoredToken` holds a token ID, the raw token bytes as a `Uint8Array`, and
the natural-log probability from the same raw distribution as `scoreNextToken()`.
Grammar, penalties, temperature, and other sampler settings can change which
token is sampled. The scores still describe the model distribution before those
transforms. Non-finite results are reported as `-Infinity`. The top list can
include the sampled token and ranks equal scores by ascending token ID.

End-of-generation tokens are omitted. Empty-byte tokens are reported in order,
and byte pieces can begin or end inside a UTF-8 character. Worker batching uses
the token flush options and delivers pending scores even if there is no text.

Check `LlamaWebGpuBridge.supportsTokenLogprobs` before passing the callback to a
bridge of unknown version. Read `topLogprobs` from `getCompletionCapabilities()`
to verify the loaded core and, in worker mode, the active worker script.

An invalid `minP`, a `presencePenalty` that is not finite as a 32-bit float,
an invalid `thinkingBudget`, or a malformed `grammarLazy`, `grammarTriggers` or
`grammarRoot` rejects with a `RangeError` or `TypeError` before generation
starts, and `grammarLazy: true` or another `grammarRoot` without a non-empty
`grammar`, or a lazy grammar without triggers, with an `Error`. A nonzero
`minP` or `presencePenalty`, any `thinkingBudget`,
`thinkingBudget.pauseGrammar: false`, `thinkingBudget.naturalEndTags`,
`grammarLazy: true`, and a `grammarRoot` other than `root` each reject when the
loaded core lacks the corresponding capability.

#### Lazy grammars

With `grammarLazy: true` the output is unconstrained until a trigger fires, then
`grammar` constrains it from where the trigger starts, so the grammar must
accept the trigger text. This is llama.cpp's
`llama_sampler_init_grammar_lazy_patterns`, with triggers converted as
`common_sampler_init` does:

| `type` | Fires when |
| --- | --- |
| `word` | `value` appears in the output. |
| `pattern` | The output contains a match of `value`, a C++ `std::regex` ECMAScript expression: no lookbehind, named groups or flags. The grammar starts at its first non-empty capture group, else at the match. |
| `pattern-full` | The whole output so far matches `value`, anchored with `^` and `$`; the grammar starts as for `pattern`. |
| `token` | The model samples token id `token`, an integer from `0` to `2147483647`. |

```js
await bridge.createCompletion(prompt, {
  grammar: 'root ::= "<tool_call>" call "</tool_call>"\ncall ::= ...',
  grammarLazy: true,
  grammarTriggers: [{ type: 'word', value: '<tool_call>' }],
});
```

A `value` must be a non-empty string without U+0000. With `grammarLazy: true`,
each string trigger is limited to 4096 UTF-8 bytes by the bridge. Longer
triggers reject with a `RangeError` whose `code` is `CORE_INPUT_TOO_LARGE`
and the model stays loaded. A pattern that is not a
valid regular expression or a token outside the vocabulary rejects before
generation starts with an error containing `(invalid grammar)`, as an invalid
grammar does. When a trigger fires but the grammar rejects the trigger text, the
completion rejects with `The lazy grammar rejected the text that triggered it`.
The core stays usable after either, and worker mode rethrows both without
falling back to the main thread; like an invalid grammar, each rejection leaks
a few KiB at most. Triggers match only generated text, not the
prompt, and a `thinkingBudget` block pauses a lazy grammar (unless `pauseGrammar` is `false`), so text inside the
block fires no trigger. The bridge streams every special token's text, so
llama.cpp's `preserved_tokens` has no equivalent here.

#### Completion usage

| Field | Description |
| --- | --- |
| `promptTokens` | Prompt tokens in the context when generation started, including `cachedPromptTokens`. For a multimodal prompt, the context positions it filled. |
| `cachedPromptTokens` | Leading prompt tokens kept from the previous prompt or a loaded state instead of being evaluated again; `0` for a multimodal prompt. |
| `completionTokens` | Generated tokens in the returned text. The end-of-generation token is not counted. |
| `timeToFirstTokenMs` | Milliseconds from the runtime starting the completion to its first streamed text, or `null` when it streamed none. |
| `durationMs` | Milliseconds from the runtime starting the completion to its end. |
| `finishReason` | `stop` at an end-of-generation token, `length` at `nPredict` or the context limit, `cancelled` when generation observes cancellation before it finishes. In worker mode an abort that reaches the worker only after generation ended still rejects with an `AbortError`, but the usage keeps that generation's `stop` or `length`. |
| `speculative` | Present only for a `speculativeDecoding` completion: `{ draftTokens, acceptedDraftTokens, draftAttempts, verifyTokens, replayTokens }`, the drafted and accepted tokens, draft steps (including those that drafted nothing), target tokens decoded to verify drafts, and target tokens decoded again after restoring a recurrent-state checkpoint. |

Both times are measured by the runtime that generates, inside the worker in
worker mode. They include staging media and evaluating the prompt, and exclude
time queued behind another operation. After an internal retry or main-thread
fallback, the bridge uses the latest usage it received. If no attempt reports
usage, the callback is skipped, including a warmup skipped before generation
or a worker failure before the usage event. Rejections other than `AbortError`
also skip the callback. An aborted signal rejects worker generation even if
the worker returns text. In active direct generation, it can resolve with
partial text. When either runtime reports usage for a generation that stopped
on cancellation, the callback receives `finishReason: 'cancelled'`.

### `getCompletionCapabilities()`

```ts
getCompletionCapabilities(): Promise<CompletionCapabilities>
```

Returns `{ presencePenalty, minP, thinkingBudget, thinkingBudgetPauseGrammar,
thinkingBudgetMultiEnd, penaltyPromptTokens, penaltyPromptTokensWithGrammar, ignoreEos,
typicalP, topNSigma, xtc, dynatemp, mirostat, dry, logitBias, topLogprobs,
lazyGrammar, speculativeDecoding, diffusionModel }`. The flags indicate whether the loaded core
applies each `createCompletion` option. `thinkingBudgetMultiEnd` covers ordered
natural ends and the complete forced close. `lazyGrammar`
covers `grammarLazy`, `grammarTriggers` and `grammarRoot`.
`topLogprobs` requires both the native scoring exports and a runtime that can
deliver the scores to the caller.
`penaltyPromptTokensWithGrammar` separately permits the explicit grammar opt-in;
interface presence and an asset tag do not prove it.
`penaltyPromptTokens` also means the penalties count the prompt; without it they
never do. Every flag is
`false` until a model load initializes the core. `speculativeDecoding` maps each
strategy to whether the loaded models can run it now: the n-gram strategies need
only a speculative-capable core, `draft-mtp` needs a model with MTP layers
loaded with `loadMtp: true`, and the other `draft-*` strategies need a matching
draft from `loadDraftModel()`.

`diffusionModel` is `true` for a diffusion language model such as LLaDA or Dream.
These fill in masked tokens instead of continuing text, so `createCompletion`
and `scoreNextToken` reject them, naming `general.architecture`; embeddings work.
It is `null` before a model load and with a core that cannot tell, which does not
reject.

### Speculative decoding

`speculativeDecoding` drafts tokens and verifies them with the loaded model, as
llama.cpp's `llama-server` does. Every sampled token comes from the target
model, so greedy sampling (`temp: 0` or `topK: 1`) produces the same tokens as a
completion without it. Strategies use llama.cpp's `--spec-type` names:

| Strategy | Drafts from |
| --- | --- |
| `ngram-simple`, `ngram-map-k`, `ngram-map-k4v` | Matches of the last `ngramSizeN` tokens in the prompt and output. |
| `ngram-mod` | A hashed pool of earlier n-grams. |
| `ngram-cache` | Prompt and output n-grams, optionally with `ngramCacheStatic`/`ngramCacheDynamic` files from `llama-lookup-create`. |
| `draft-simple` | A standalone draft model from `loadDraftModel()` that shares the target's vocabulary. |
| `draft-eagle3` | An EAGLE3 draft from `loadDraftModel()`. |
| `draft-dflash`, `draft-dspark`, `draft-dflash2` | A plain DFlash, DSpark or DFlash2 block draft, respectively. The strategy must match the loaded draft variant reported by llama.cpp. LiliCorr drafts are rejected at load. DFlash2 can be slower than no drafting, notably on CPU. |
| `draft-mtp` | The target's own MTP layers; load the model with `loadMtp: true`. |

A completion naming a strategy that the loaded core does not list, because the
core is older than the JavaScript bridge, rejects even when another named
strategy could run.

`strategies` combines any n-gram strategies with at most one `draft-*`
strategy. The other keys are optional; omitted ones keep llama.cpp's defaults:

| Key | Description |
| --- | --- |
| `draftTokenMax` | Maximum draft tokens per step, an integer from `0`. `draft-*` strategies use it or 3, `ngram-simple`/`ngram-map-k`/`ngram-map-k4v` use `ngramSizeM` or 48, `ngram-mod` uses `ngramTokenMax`, then it, then 64, and `ngram-cache` uses it or 8. The largest applies; 0 becomes 64. The resolved value must not exceed the context size. |
| `draftTokenMin`, `minProbability`, `draftSplitProbability` | Draft-model minimum length, minimum token probability and split probability. They need a `draft-*` strategy. |
| `ngramSizeN`, `ngramSizeM`, `ngramMinHits` | Lookup size, draft size and minimum hits of `ngram-simple`, `ngram-map-k` and `ngram-map-k4v`, from `1` to `65535`. |
| `ngramMatch`, `ngramTokenMin`, `ngramTokenMax` | Lookup length (`1` to `65535`) and draft length bounds of `ngram-mod`. `ngramTokenMax` defaults to `draftTokenMax` and must not exceed the context size. |
| `ngramCacheStatic`, `ngramCacheDynamic` | `ngram-cache` files as a URL string, `ArrayBuffer` or typed array. The dynamic cache is read, never written back. A malformed file rejects. |

The rules are those of native llamadart's `SpeculativeDecodingConfig`, and an
invalid combination rejects with a `TypeError`, `RangeError` or `Error` before
any work. Speculative decoding needs a text-only prompt and rejects with
`grammar`, `thinkingBudget` or `parts`. It evaluates the whole prompt instead of
reusing a cached prefix, and each step drafts at most `nPredict` minus the
tokens generated so far, minus one.

A model with recurrent state cannot drop rejected draft tokens from its memory.
With the n-gram strategies the bridge saves that state before each verification
and replays the accepted tokens after a rejection (`replayTokens`). The
`draft-*` strategies instead need the model loaded with
`speculativeRollbackTokenMax` of at least the draft length, and each draft is
capped at that value. A request the loaded models cannot run, such as
`draft-mtp` without MTP layers or `draft-dflash` with a DSpark draft, rejects
with a message naming what is missing.

The draft context inherits the target's `nBatch` and `nUbatch`. When its
buffers do not fit, generation rejects, the partial context is freed and the
target stays usable; reload the model with a smaller `nBatch` and `nUbatch`, or
use the memory64 core on wasm32.

## Draft models

<a id="loaddraftmodelurl-options"></a>

### `loadDraftModel(source, options?)`

```ts
loadDraftModel(source: string | ModelFileSource, options?: DraftModelLoadOptions): Promise<DraftModelInfo>
```

Loads a draft GGUF with the target model's load settings,
replacing any draft. `options` takes `progressCallback`, `signal`, `useCache`
and `force`, as `loadModelFromUrl()` does. Resolves to `{ architecture,
strategy? }`: the GGUF's `general.architecture` and the recognized block draft
strategy. Plain DFlash reports `draft-dflash`, a DSpark draft reports
`draft-dspark` and a DFlash2 draft reports `draft-dflash2`. LiliCorr and
unrecognized DFlash variants reject with a diagnostic naming the unsupported
variant. A DFlash, DSpark or DFlash2 draft rejects when its
`tokenizer.ggml.mask_token_id` (or its tokenizer's default) does not name a
token of the draft's vocabulary, and of the loaded model's vocabulary when the
draft has no token embeddings of its own. An EAGLE3 or DFlash draft built
for a different hidden size than the loaded model's rejects, naming both sizes.
Loading a new target model unloads the draft. When the bridge restores the
remembered target on a replacement worker or during main-thread fallback, it
tries to reload the remembered draft. A draft reload failure logs a warning
and drops the remembered draft. A failure classified as cancellation preserves
it while the target remains remembered.

If a draft reload retires the core during initial media setup, a regular
completion can retry on CPU under the [core abort rules](#native-core-aborts).
CPU mode is determined from the remembered `nGpuLayers` request if set,
otherwise from the reported GPU layers. During setup for a retry after empty
media output, the bridge logs the draft abort and continues on a replacement
with the same model load options and without the failed draft. If that setup
is cancelled, the operation remains cancelled. An aborted caller signal
rejects a worker completion with `AbortError`. A bare `cancel()` can still
return text if the retried worker call completes normally.

The runtime also tries to reload its draft during wasm64 generation CPU
recovery and records `generation_recovery_draft_reload_failed` if it fails.

The URL path stages the draft in the WASM heap before it loads. When the server reports
the draft's size and it would not fit in the memory left, the call rejects
before reading the body; on the wasm32 core, whose heap is limited to 4 GiB, the
message says a memory64 core is required.

A caller source uses the same reads, snapshots and lifetime as
[`loadModelFromSource()`](#loadmodelfromsourcesource-options). It takes one GGUF
file, skips download and cache options, and reads it without mmap. Progress
reports the file size once and `signal` can cancel the load. This needs a core
that exports the external draft loader in addition to the external file reader.

When a cached WebKit part is missing or damaged, the draft load rejects. In
direct mode the error's `name` is `ModelCacheEntryError`. In worker mode the
call rejects with an `Error` carrying the same message. The bridge removes the
damaged entry for the next call when it acquires the cache lock and the entry
is still current.

### `unloadDraftModel()`

```ts
unloadDraftModel(): Promise<void>
```

Frees the draft model. `draft-simple`, `draft-eagle3`, `draft-dflash`,
`draft-dspark` and `draft-dflash2` then reject until a draft is loaded again.

## Tokenization and chat templates

### `tokenize(text, addSpecial?)`

```ts
tokenize(text: string, addSpecial = true): Promise<number[]>
```

Tokenizes text with the loaded model. `addSpecial` controls whether llama.cpp
adds model-specific special tokens. Text after U+0000 is kept; see
[Text with U+0000](#text-with-u0000).

### Text with U+0000

`tokenize`, string inputs to `embed` and `embedBatch`, and the `scoreNextToken`
and `createCompletion` prompts keep the text after U+0000: the bridge passes the
core UTF-8 bytes and their length, not a C string. A lone surrogate becomes
U+FFFD.

- `grammar`, `grammarRoot`, string values in `grammarTriggers`, the tags in
  `thinkingBudget` (including `naturalEndTags`), `thinkingBudget.forcedMessage`,
  and `synthesizeSpeech` options `text` and `language` reject U+0000 with a
  `TypeError` before the core runs.
- Decision head load errors name a URL head whose file name holds U+0000 with
  `%00` in its place, as a parsed URL path does.
- Cores built before this behavior lack `llamadart_webgpu_tokenize_bytes_to_json`
  and the other `*_bytes` text exports. With them the bridge keeps the C-string
  call for text without U+0000 and rejects text that holds one.

### `detokenize(tokens, special?)`

```ts
detokenize(tokens: number[] | ArrayLike<number>, special = false): Promise<string>
```

Converts token IDs back to text. Non-array inputs are converted with
`Array.from()`. Bytes that do not form a complete UTF-8 character, such as a
byte-fallback token without the rest of its character, become U+FFFD; a
leading U+FEFF is kept. Cores without
`llamadart_webgpu_last_detokenized_bytes_json` keep the previous C-string read,
which stops at a NUL byte and can return a wrong character for a result of 16
bytes or fewer.

### `applyChatTemplate(messages, addAssistant?, customTemplate?)`

```ts
applyChatTemplate(
  messages: Array<Record<string, unknown>>,
  addAssistant = true,
  customTemplate: string | null = null,
): Promise<string>
```

Formats plain text without a loaded model. It converts each message to a
`role: content` line, with `user` and an empty string as the defaults for a
missing role or content. It joins lines with `\n` and appends `assistant: `
(with a trailing space) as the final line when `addAssistant` is true.
It ignores `customTemplate`. It never reads model metadata or executes Jinja.

#### Rendering a model's chat template

`createCompletion()` accepts pre-formatted prompt text. For an instruction-tuned
model, load it, get its template and tokenizer strings from
[`getModelMetadata()`](#getmodelmetadata), and render the prompt before calling
`createCompletion()`. This example uses
[`@huggingface/jinja`](https://github.com/huggingface/huggingface.js/tree/main/packages/jinja).

```js
import { Template } from '@huggingface/jinja';

// After loading the model into bridge.
const metadata = bridge.getModelMetadata();
const source = metadata?.['tokenizer.chat_template'];
if (typeof source !== 'string' || !source.trim()) {
  throw new Error('Supply a chat template for this model.');
}

const prompt = new Template(source).render({
  messages: [{ role: 'user', content: 'Why is the sky blue?' }],
  bos_token: metadata?.['tokenizer.ggml.bos_token'] ?? '',
  eos_token: metadata?.['tokenizer.ggml.eos_token'] ?? '',
  add_generation_prompt: true,
});
const reply = await bridge.createCompletion(prompt);
```

If the GGUF lacks the template, use the model's published template or documented
prompt format. Choose a renderer that supports that template's syntax and pass
any model-specific inputs it expects, such as tool definitions. The metadata
key `tokenizer.ggml.add_bos_token` describes the tokenizer's automatic BOS
behavior. Account for it when deciding which special tokens your prompt needs.

## State persistence

The bridge exposes llama.cpp state/session save and load helpers after a model is
loaded. State snapshots are tied to the same model, llama.cpp build, and
compatible load parameters.

`stateSave*` snapshots the current llama.cpp context. Save after evaluating the
prompt or prefix you want to restore and pass its exact token list. The
`tokens` argument is stored as metadata in the state file and returned by
`stateLoad*`. Saving neither evaluates the tokens nor checks them against the
KV cache. A mismatched list can cause incorrect prompt-prefix reuse after
restoring state. An empty list leaves no prefix metadata to reuse.

State save and load calls share the operation queue with generation. After a
successful load, reissuing the same prompt can reuse the restored KV state.

### `getStateIdentity()`

```ts
getStateIdentity(): Promise<StateIdentityInfo | null>
```

Reads the core on every call in the bridge's operation queue. The result
describes the context used by state save and load.

| Field | Value |
| --- | --- |
| `runtimeBuild` | The core's [build identity](build_identity.md). A core built without identifiable git checkouts reports `''`. |
| `sessionFormatVersion` | The loaded core's llama.cpp session format version. |
| `contextSize` | Allocated context size in tokens. |
| `typeK`, `typeV` | ggml types for the key and value caches. |
| `flashAttn` | Flash attention setting. One of `auto`, `disabled`, or `enabled`. |
| `nSeqMax` | Maximum number of sequences in the context parameters. |
| `kvUnified`, `swaFull` | Unified KV cache and full-size sliding-window cache settings. |
| `ropeFreqBase`, `ropeFreqScale` | RoPE frequency base and scale in the context parameters. Zero selects the model default. |

An older or custom core without the state identity export returns `null`.
The call rejects with `No model loaded. Call loadModelFromUrl first.` when
there is no model context to read, or with `ModelUnloadedError` after a core
abort until a new model is loaded.

### `stateSaveFile(path, tokens?)`

```ts
stateSaveFile(path: string, tokens?: number[] | ArrayLike<number>): Promise<true>
```

Saves the current llama.cpp session to a path inside the active runtime's WASMFS
and stores the supplied token list in the session metadata. The method returns
`true` on success. A path the runtime cannot create, such as one in a missing
directory, rejects with `Cannot open state file <path>: <reason>`.

### `stateLoadFile(path, tokenCapacity?)`

```ts
stateLoadFile(path: string, tokenCapacity = bridge.getContextSize()): Promise<{ tokens: number[] }>
```

Loads a state/session file from the active runtime's WASMFS. A `tokenCapacity`
whose numeric conversion is greater than zero is truncated and used. All other
values fall back to the active context size. The resolved capacity must be at
least large enough for the stored token list and no larger than the active
context size. The resolved `{ tokens }` value is the token list stored at save
time. A missing or unreadable path rejects with `Cannot open state file <path>:
<reason>` and keeps the current context state. A truncated snapshot, or one
llama.cpp rejects (another format version, model architecture or cache
layout), rejects with a message ending in `The current context state was
kept.`, and the context and its prompt cache are unchanged. Keeping them needs
memory for a copy of the current state; without it, a snapshot llama.cpp
rejects clears them instead, with `The current context state could not be
kept`. Snapshots carry no checksum, so corrupt bytes inside a well-formed
snapshot are not detected. WASMFS paths do not survive a page reload; use
`stateSaveBytes()` and `stateLoadBytes()` for durable state.

### `stateSaveBytes(tokens?)`

```ts
stateSaveBytes(tokens?: number[] | ArrayLike<number>): Promise<Uint8Array>
```

Saves the current state to a temporary runtime file and returns its bytes. This
is the preferred API for durable browser storage because the application can
then store the bytes in IndexedDB, OPFS, Cache API, or another app-managed store.

### `stateLoadBytes(bytes, tokenCapacity?)`

```ts
stateLoadBytes(
  bytes: Uint8Array | ArrayBuffer | ArrayLike<number>,
  tokenCapacity = bridge.getContextSize(),
): Promise<{ tokens: number[] }>
```

Loads state from bytes by staging them into a temporary runtime file. It uses the
same `tokenCapacity` resolution and snapshot rejection as `stateLoadFile()`. Empty input is rejected.
Worker mode transfers an internal copy to the worker, so caller-owned
`ArrayBuffer` or `Uint8Array` inputs are not detached.

## Embeddings

### `getEmbeddingCapabilities()`

```ts
getEmbeddingCapabilities(): Promise<{
  apiVersion: 1; text: boolean; image: boolean; audio: boolean;
}>
```

Probes the loaded model, allocated context, projector and mixed-batch API in
the active runtime. An unloaded model returns all false. Probe again after
projector load/unload; completion vision/audio support alone does not enable
media embeddings. Pooled embedding models support text; mixed media requires
a noncausal decoder with MEAN pooling and the extended batch API. Audio also
requires a 16 kHz projector. The current source pin exposes the mixed-batch API.
Use this probe to check the loaded assets and models. The local BF16 CPU
results use v0.7.0. [Qualification record](multimodal_embeddings.md)

An absent, malformed or unknown capability protocol throws a typed
`EmbeddingError` with `code: 'EMBEDDING_CAPABILITY_UNAVAILABLE'`; legacy string
embeddings remain available through their existing route.

After an unusable worker, embedding operations reload the model on the main
thread with the same options and GPU policy as existing string embeddings.
After the model restore succeeds, the bridge attempts to restore a remembered
projector before replaying string, parts, batch and probe calls. A projector
restore failure that is neither cancellation nor disposal logs a payload-free
warning and keeps the model loaded and projector URL remembered. Capabilities report actual
loaded support, so image/audio remain false after failure. Each subsequent media
embedding or capability probe makes one further restoration attempt if the
projector is still unloaded. A failed media attempt rejects with
`EMBEDDING_PROJECTOR_MISSING`; strings and text-only parts remain usable without
retrying the projector. An already loaded or explicitly unloaded projector is
not retried. Cancellation during a restore rejects with `AbortError`; if the
bridge is disposed while a restore fails, a media call may reject with
`EMBEDDING_PROJECTOR_MISSING`.

### `embed(input, options?)`

```ts
type EmbedPart =
  | { type: 'text'; text: string }
  | { type: 'image'; bytes?: Uint8Array; url?: string; width?: number; height?: number }
  | { type: 'audio'; samples?: Float32Array; bytes?: Uint8Array; url?: string };
type EmbedInput = string | EmbedPart[];
embed(input: EmbedInput, options?: { normalize?: boolean }): Promise<number[]>
```

One string or one ordered parts array produces one full pooled vector. Strings
retain the existing execution route and defaults. A string must fit one physical
microbatch (`nUbatch`) when the model is encoder-only or memoryless, its
attention is noncausal, or its pooling is MEAN or CLS; a longer string rejects
before inference. Other strings may span several batches. Rank-pooled models
reject strings too.
Adjacent text is concatenated verbatim, including empty strings, whitespace and
Unicode. No task prefix, separator, chat template, truncation or per-part
averaging is added. Empty parts arrays and sparse arrays reject. The literal `<__media__>` marker is reserved
in parts text, because it would make media ordering ambiguous.

For each media part provide exactly one source. Encoded image/audio bytes and
URLs use the completion media decoder and configured image downscaling limits;
raw RGB bytes use `width * height * 3` as in completion input. PCM must be finite
mono 16 kHz `Float32Array` samples. Browser filesystem paths and video parts are
unsupported. URL inputs use the completion fetch behavior and require browser
fetch/CORS access; support for a modality does not guarantee every codec/source.
Caller buffers remain attached and unchanged; worker requests use structured
clone without transferring the caller's buffers. Lists and part descriptors are
snapshotted when queued. Keep buffers unchanged until the promise settles.

The entire expanded parts input must fit the actual context, per-sequence
context, logical batch and physical microbatch, with at least one sequence.
Overflow rejects before media encoding or model inference; the bridge never
chunks a parts input. Each mixed input uses one extended batch and one decode,
copying each media row into the batch before mtmd reuses its output buffer. Output width comes from
the pooled model output, which can differ from token embedding width.
Vectors are L2-normalized unless `normalize === false`; zero/nonfinite handling
matches the string path. Rank-pooled classifiers and encoder-decoder models
are unsupported by the parts API. Media capabilities are false for M-RoPE
projectors requiring multiple positions per embedding row.

```js
const capabilities = await bridge.getEmbeddingCapabilities();
if (capabilities.apiVersion === 1 && capabilities.image) {
  const vector = await bridge.embed([
    { type: 'text', text: 'A document: ' },
    { type: 'image', bytes: imageBytes },
  ]);
}
```

Parts failures are payload-free `EmbeddingError` instances with a stable code:

| Code | Meaning |
| --- | --- |
| `INVALID_EMBEDDING_INPUT` | Empty/malformed parts, ambiguous media sources or reserved marker |
| `EMBEDDING_CAPABILITY_UNAVAILABLE` | Missing/unknown bridge or mixed-batch API |
| `MODEL_NOT_EMBEDDING` | Unsupported model, pooling or attention configuration |
| `EMBEDDING_PROJECTOR_MISSING` | Media requires a loaded projector |
| `EMBEDDING_MODALITY_UNSUPPORTED` | Unsupported part, projector modality or PCM rate |
| `EMBEDDING_INPUT_TOO_LARGE` | Expanded input exceeds allocated capacity |
| `EMBEDDING_FAILED` | Media preparation, format, batch construction or inference failure |

Worker transport preserves these error types/codes. `cancel()` keeps the
existing best-effort semantics: observed cancellation rejects with `AbortError`,
and work that finishes before observing it can still resolve. Active work settles
before cleanup, disposal or the next operation. Interrupt latency is not guaranteed.
A subsequent text request can reuse the runtime.

### `embedBatch(inputs, options?)`

```ts
embedBatch(inputs: EmbedInput[], options?: { normalize?: boolean }): Promise<number[][]>
```

Returns one vector per input, in input order. Empty input resolves to `[]`
without inference. Part shapes and requested modalities across the batch are
checked before the first embedding; expanded capacity/format is checked for
each input before that input's inference. Execution is sequential; worker mode
forwards the batch as one request, whose timeout restarts after each finished
input. Each parts array is one vector.

## Reranking

Load a classifier GGUF on CPU Wasm and create its RANK context before scoring.

```js
await bridge.loadModelFromUrl('/reranker.gguf', {
  nGpuLayers: 0,
  nSeqMax: 4,
  rerankingContext: true,
});
const { supported } = await bridge.getRerankingCapabilities();
if (supported) {
  const { scores, classifierLabels } = await bridge.rerank(
    'What is the capital of France?',
    ['Paris is the capital of France.', 'A banana is a yellow fruit.'],
  );
}
```

### `getRerankingCapabilities()`

Returns API version `1`, `supported`, the output count and order through
`classifierLabels` (one string or `null` for each class),
`maxInputTokens` per full pair, and `maxParallelSequences`. The limit includes
the query, document, and template or framing tokens. Unsupported contexts
return empty labels, zero limits, and a `reason` of `NO_MODEL`,
`NOT_RANK_POOLED`, `NO_CLASSIFIER_OUTPUTS`, `ENCODER_DECODER`, or
`GPU_DISABLED`. Use `nGpuLayers: 0` to rerank with the shipped bridge.

### `createRerankingContext()`

Reuses an existing RANK context. Switching the loaded classifier model to
RANK pooling discards its previous context and cached state. The bridge refuses the switch while
generation or speech synthesis is active or while a projector, draft model,
speculative session, or applied LoRA adapter is present. A failed switch
attempts to recreate the original context. If that also fails, the bridge
unloads the model. Save and restore a state file using the same context type
and settings. The state identity omits pooling type.

### `rerank(query, documents)`

Returns `{ scores, classifierLabels }`, with one finite vector in model class
order per document. Score interpretation depends on the model. For example,
the pinned two-class Qwen3 reranker returns probabilities in `yes`, `no`
order. The named `rerank` template substitutes the original placeholders
once. The fallback frames the pair with the model's vocabulary markers.

An empty document array returns an empty score array. The bridge checks every
full pair for overflow before scoring, then packs pairs by token capacity and
sequence limit. On cores with heap-marshalled `ccall` (`llamadartHeapCcall`),
queries and documents above 64 KiB are copied through the Wasm heap and are
bounded by available heap memory and token limits. Older cores without heap
marshalling keep the 512 KiB UTF-8 byte limit per query or document before they
cross into Wasm. Inference clears context memory and the cached prompt. A
subsequent compatible completion re-evaluates its prompt. `embed` and
`embedBatch` reject RANK contexts. Direct and worker runtimes serialize the
request with other bridge operations. `cancel()` can interrupt the active
rerank between passes and rejects it with `AbortError`. A later request can
reuse the context.

`RerankingError.code` describes a rejected request.

| Code | Condition |
| --- | --- |
| `RERANKING_CAPABILITY_UNAVAILABLE` | The loaded assets lack reranking API version 1. |
| `RERANKING_UNSUPPORTED` | The model or backend cannot rerank, or the context lacks RANK pooling. |
| `RERANKING_CONTEXT_UNAVAILABLE` | The model is absent or an incompatible operation or attachment is active. |
| `RERANKING_CONTEXT_FAILED` | The bridge could not switch to RANK pooling. |
| `INVALID_RERANKING_INPUT` | Expected a query string and an array of document strings. |
| `RERANKING_INPUT_TOO_LARGE` | A pair exceeds the token limit (carrying zero-based `index`, `tokenCount`, and `maxInputTokens`), heap allocation failed for an oversized input, or on older cores without heap-marshalling the query or document exceeds 512 KiB of UTF-8. |
| `RERANKING_FAILED` | The native pass or classifier readback failed. |

## Next-token scoring

### `scoreNextToken(prompt, options?)`

```ts
scoreNextToken(
  prompt: string,
  options?: {
    candidates?: ArrayLike<number>;
    topK?: number;
    reusePromptPrefix?: boolean;
  },
): Promise<{
  candidates: { token: number; bytes: Uint8Array; logprob: number }[];
  top: { token: number; bytes: Uint8Array; logprob: number }[];
  promptTokens: number;
}>
```

Evaluates `prompt` (tokenized with special tokens, like `createCompletion`) and
returns natural-log probabilities for the next position without generating. The
values are a softmax over the raw logits, like llama-server `n_probs`; sampling
settings do not apply.

- `candidates` scores the given token ids, in request order.
- `topK` returns the most probable tokens, highest first; ties keep the lower id.
  Defaults to 0.
- `reusePromptPrefix` keeps the KV cache prefix shared with the previous prompt
  or completion. Defaults to `true`.
- `bytes` is the token's text as raw bytes; one piece can hold part of a UTF-8
  sequence. `logprob` is `-Infinity` for a zero probability, or when a
  non-finite logit leaves it undefined.

Each returned token costs a piece conversion, so keep `topK` small; values up to
the vocabulary size are accepted.

Pass `candidates`, a positive `topK`, or both. The call rejects when a token id
or `topK` is outside the vocabulary (the message contains
`is outside the vocabulary`), when media is pending, for encoder and diffusion
language models, and
when the prompt exceeds the context. A `cancel()` issued while idle does not
affect later calls.

## Multimodal projector APIs

<a id="loadmultimodalprojectorurl-options"></a>

### `loadMultimodalProjector(source, options?)`

```ts
loadMultimodalProjector(source: string | ModelFileSource, options?: MultimodalProjectorLoadOptions): Promise<unknown>
```

Loads a multimodal projector (`mmproj`) file and updates the vision/audio
capability helpers. A relative URL resolves against the page's base URL, as
for `loadModelFromUrl()`. A caller source uses the same reads, snapshots and
lifetime as [`loadModelFromSource()`](#loadmodelfromsourcesource-options). It
takes one GGUF file and skips the cache options. Once loaded, the staged file is freed from the
core filesystem, so it does not occupy the WASM heap. Multimodal generation uses `createCompletion(prompt,
{ parts })` after this succeeds. The bridge may restart or switch worker/direct
execution modes to satisfy projector constraints. If a replacement fails during
download, validation or staging, the previous projector stays usable. If native
loading rejects the replacement, the bridge clears the remembered projector and
its vision/audio capabilities. In worker mode,
`ModelTransferLengthError` bypasses recovery in every staging mode.
`ModelStagingError` bypasses it when JS-backed staging is enabled or automatic.
This applies to errors from restoring a remembered projector as well as the
requested load. If the error also retires the core, the bridge still attempts
to replace the worker and surfaces the typed error.

Loading a projector in a bridge worker is unsupported where it overflows the
worker's call stack, as on an iPhone with iOS 18.3.2. For a CPU-loaded model,
the call rejects with `MultimodalWorkerUnsupportedError` (code
`MULTIMODAL_WORKER_UNSUPPORTED`), the projector is forgotten and the worker is
replaced; text inference reloads the model there. To use the projector, create a
bridge with `disableWorker: true` and load both again. That runs inference on the
main thread. Projector loading passed that way on this device; media inference
after it was not tested.

| Option | Behavior |
| --- | --- |
| `useCache` | Set to `true` to use the bridge cache for HTTP(S) projectors. The default is `false`, which preserves the `no-store` request for existing callers, including callers with credential-bearing URLs. |
| `cacheName` | Cache Storage cache name when `useCache` is enabled. Defaults to the bridge's configured `cacheName`. |

With caching enabled, this loads a prefetched projector from Cache Storage or
stores it while downloading. Use the same URL and cache name for prefetch and
load. If a WebKit part is missing or damaged, the bridge records
`mmproj_cache_entry_invalid` and retries from the network. Other URL schemes,
including `blob:` and `data:`, load uncached.

### `unloadMultimodalProjector()`

```ts
unloadMultimodalProjector(): Promise<unknown>
```

Unloads the active multimodal projector and clears cached multimodal capability
state.

### `supportsVision()` and `supportsAudio()`

```ts
supportsVision(): boolean
supportsAudio(): boolean
```

Return the multimodal capabilities reported by the loaded projector. They return
`false` before a projector is loaded or after it is unloaded.

## Text-to-speech

Text-to-speech is a versioned, capability-gated bridge feature. It requires a
compatible text model and generated-audio projector; ordinary audio-capable
multimodal models are not automatically TTS models.

The Qwen3-TTS 1.7B Q4 model plus Q8 projector used by the real-model smoke is
about 1.48 GB before runtime buffers. It is not practical in the wasm32 runtime.
Use the published memory64 core on a cross-origin-isolated Chromium page and
warn users that synthesis has a high browser-memory and latency cost. The
generated-audio path is experimental upstream. The checksum-pinned real-model
gate passes with WebGPU selected in both direct and worker runtimes. CPU/WASM is
a functional fallback, but it is considerably slower for this model pair.

### `getTextToSpeechCapabilities()`

```ts
getTextToSpeechCapabilities(): Promise<TextToSpeechCapabilities>
```

Returns the versioned capability record for the loaded model/projector. Check
`supported` before showing synthesis controls. `supportsLanguage` and
`supportsSpeakerReference` describe optional request inputs; `sampleRate` and
`channels` describe generated PCM. `reason` explains an unsupported state.
Check `supportsIncrementalAudio === true` before enabling streamed audio.
Older bridge assets may omit this capability.

### `synthesizeSpeech(options)`

```ts
synthesizeSpeech(options: TextToSpeechOptions): Promise<TextToSpeechResult>
```

Worker synthesis gets at most one main-thread retry, before delivering any
PCM chunk, if the model was not already loaded CPU-only and the error matches
one of these classifiers:

- WebGPU failure: `dispatch workgroup count`, `max compute workgroups per
  dimension`, `invalid commandbuffer`, or `ggml_webgpu: device error`.
- Worker timeout: `worker request timeout`, `worker init timeout`, or `worker
  timed out`.

The bridge disposes the worker and reloads the remembered model and projector
before retrying. WebGPU failures and timeouts recognized by the CPU fallback
check reload CPU-only and emit a warning. The plain `worker request timeout`
and `worker init timeout` messages alone qualify for replay and preserve the
original GPU offload settings. A request timeout can dispose the worker even
when no replay runs.

A retired core follows the [core abort rules](#native-core-aborts). The CPU
retry uses a replacement worker and requires a retained model source, a
non-CPU configuration and no delivered PCM. Other failures surface to the
caller.

Cancellation is classified before recovery. An aborted caller signal rejects
with `AbortError`. A non-retirement worker error containing `cancel` also
rejects with `AbortError`. A bare `cancel()` can still resolve if non-streamed
worker synthesis completes before observing it.
Streamed synthesis checks for cancellation before returning the result.

Synthesizes speech and returns mono `Float32Array` PCM plus its sample rate,
sample count, generated-frame count, and truncation flag. The bridge does not
play or encode the audio. Applications can create a WAV or Web Audio buffer
from the returned PCM.

| Option | Description |
| --- | --- |
| `text` | Required non-empty text to speak. |
| `language` | Optional model language code, such as `en`; accepted values remain model-specific. |
| `speakerAudio` | Optional encoded reference-audio bytes when `supportsSpeakerReference` is true. |
| `promptBatchSize` | Prompt-processing batch size. Defaults to `512`. |
| `maxFrames` | Maximum generated audio frames. Defaults to `512`; a completed result reports `truncated` when this cap is reached. |
| `topK`, `topP`, `minP`, `temperature`, `seed` | Model sampling controls. Defaults are `40`, `0.95`, `0`, `0.8`, and a random seed. |
| `signal` | `AbortSignal` for cancellation. Cancellation rejects with `AbortError`. |
| `streamAudio` | Opt in to incremental PCM. Requires an `onProgress` callback. Defaults to `false`. |
| `onProgress` | Receives task state, remaining prompt tokens, generated frames, and truncation state. When streamed PCM is available, the event also carries `pcm`, `sampleOffset`, `sampleRate`, and `channels`. |

Direct and worker modes use the same API, and worker mode transfers the output
PCM buffer to the caller. Streamed synthesis follows the rules below.

A second synthesis is not rejected. It — and any other shared-runtime operation
issued while synthesis is running — waits in the FIFO queue and runs in call
order; see [Operation serialization](#operation-serialization).

#### Streamed audio

With `streamAudio: true`, Qwen3-TTS delivers about 5.76 seconds of PCM per full
chunk. Any remaining tail arrives on the completing progress event. Concatenate
the chunks in `sampleOffset` order to obtain the same PCM as a non-streamed
request with the same sampling seed and settings. The result's `pcm` is empty
and its `sampleCount` reports the total number of samples.

Worker mode transfers each chunk to the caller. Cancellation stops chunk
delivery and rejects with `AbortError` if observed before the request settles,
including from the completing progress callback. After the first chunk reaches
the caller, a worker failure rejects the request without replaying synthesis.
A worker script without `supportsIncrementalAudio` rejects a streaming request
with `TextToSpeechStreamingUnsupportedError` (`TTS_STREAMING_UNSUPPORTED`).
Use bridge and worker scripts from the same release.

## Decision heads

Decision heads run Laya-style decision models: a ModernBERT encoder GGUF loaded
with `loadModelFromUrl()` plus a safetensors head that scores the options of a
question. The bridge returns raw scores; tokenizing prompts and turning scores
into answers (temperatures, probabilities, act thresholds) belong to the
caller, for example llamadart's `DecisionEngine`.

The loaded model must report `general.architecture` `modern-bert`, CLS (BOS),
SEP and MASK tokens, non-empty MASK text, and last-hidden-state output. The head
file holds F32, F16 or BF16 tensors under Laya's PyTorch names; the official
Laya `model.safetensors` checkpoint works too, and its `encoder.*` tensors are
ignored. The head's width must match the encoder's hidden size.

Each loaded head owns a private encoder context of the config's `max_len`
tokens (512 for Laya) on the loaded model, plus its weights (about 100 MB for
Laya). The head runs on WebGPU when the model was loaded with GPU layers and on
the CPU otherwise; `deviceName` reports which. Sequences run one at a time.

### `getDecisionCapabilities()`

```ts
getDecisionCapabilities(): Promise<DecisionCapabilities>
```

Returns `{ apiVersion, supported, reason? }` for the loaded model. `reason`
explains an unsupported state, such as no model, a model that is not a
ModernBERT encoder, a missing special token, or a core build without decision
heads.

### `loadDecisionHead(source, options?)`

```ts
loadDecisionHead(
  source: string | ArrayBuffer | ArrayBufferView,
  options?: {
    configJson?: string | null;
    onProgress?: (progress: { loaded: number; total: number }) => void;
  },
): Promise<DecisionHeadInfo>
```

Loads a head from a URL or from bytes and returns its handle, hidden size,
CLS/SEP/MASK token ids, MASK text, config text and head device. `configJson`
is the head's `rl_agent_config.json` text; without it the bridge reads the
head's `laya.config` safetensors metadata, and a head with neither is rejected.
The config sets `max_len` (default 512), which must not exceed the encoder's
trained context, and `head_layers` (default 2).

URL heads are fetched into the runtime's in-memory WASMFS and deleted after
loading, so peak memory includes the whole file: the official checkpoint is
about 800 MB. `onProgress` reports the download of a URL head. Worker mode
resolves a relative URL against the page and sends the worker a copy of byte
sources, so caller buffers are not detached. By default, a worker head load
times out after 10 minutes without download progress. Use
`workerRequestTimeoutMs` to override the budget.

### `runDecision(handle, sequences)`

```ts
runDecision(handle: number, sequences: readonly DecisionSequence[]): Promise<DecisionOutput[]>
```

Each sequence has `tokens` (the full token ids, including CLS and SEP),
`markers` (the token index of each option marker, in option order) and
`questionType` (`0` choice, `1` score, `2` noul). Each output has `logits`,
one raw value per marker, and the act head's `actLogits`, both `Float32Array`;
worker mode transfers them to the caller.

The bridge rejects non-integer values before calling the core. The core then
checks every sequence before its first encoder pass: 1 to `max_len` tokens, ids
inside the vocabulary, 1 to token-count markers, markers inside the sequence,
and a question type from 0 to 2. One invalid sequence rejects the whole call.

`cancel()` does not interrupt a native decision run. Later operations wait for
it to finish. In worker mode, if a decision RPC fails after a cancel request,
the bridge reports an `AbortError` with code `cancelled`. A worker run defaults
to a timeout of 10 minutes plus 1 minute per sequence. `workerRequestTimeoutMs`
overrides that budget. A timeout that matches the worker fallback classifier
can move the session to the main thread as described below.

### `freeDecisionHead(handle)`

```ts
freeDecisionHead(handle: number): Promise<void>
```

Frees a head. Freeing an unknown or already-freed handle does nothing.

Handles are not durable. `dispose()`, a worker restart, a fallback to the
main-thread runtime, and any model load that reaches the core, even one that
then fails, free every head, and a later
`runDecision()` with such a handle rejects with code `head-lost`. When the
worker fails during `runDecision()` and the error qualifies for main-thread
fallback, the bridge attempts to reload the model there for later calls. On
successful restore, the original run rejects with `head-lost`. A failed
restore surfaces its error. A core retirement replaces the worker and can
surface the original run error. In either case, reload the head before
running it again. Handles are never reused within one bridge instance.

### Decision errors

Every rejection of the four decision methods has a string `code`
(`DecisionErrorCode`), in both direct and worker mode. The error keeps its
message and, as before, its type and name: cancellation is an `AbortError`,
whose numeric DOMException `code` this replaces, and an error from the worker is
a plain `Error`. Branch on `code`; messages may change.

| Code | Meaning |
| --- | --- |
| `head-lost` | The handle's head was freed, its model was unloaded, or the runtime that held it restarted or failed. Load the head again. |
| `no-model` | No model is loaded. |
| `disposed` | The bridge was disposed. |
| `cancelled` | The bridge classified a decision error as cancellation, for example a worker RPC failure after `cancel()`. A successful native decision run can still return its result. |
| `busy` | Generation or text-to-speech synthesis holds the runtime. |
| `context` | The head's private encoder context cannot be created, or its pooling or batch size cannot serve the head. |
| `invalid-argument` | A malformed handle, source, `configJson` or sequence, such as a non-integer token id. |
| `unsupported` | The core build or the loaded model cannot run decision heads. |
| `model` | The head or its config cannot be fetched or read, is malformed, or does not fit the encoder. |
| `inference` | The core rejected a sequence for the loaded encoder (length, token ids, markers or question type), or the encoder or head failed or returned malformed output. |
| `invalid-state` | Another runtime state rejected the call, such as exhausted head handles. |
| `runtime` | Any other failure, such as a worker or Wasm failure the bridge could not recover from. |

New codes may be added; treat an unknown code like `runtime`.

## LoRA adapters

LoRA adapters change the loaded model's output without reloading it, through
llama.cpp's `llama_adapter_lora_init_from_file_ptr` and
`llama_set_adapters_lora`, with native llamadart's `setLora`, `removeLora` and
`clearLoras` semantics. An
adapter is a GGUF LoRA file made for the loaded base model. Several adapters
apply at once, each at its own scale, to completions, embeddings and
next-token scores; decision heads use their own contexts and are unaffected.
Changing the applied set drops the cached prompt, so the next call evaluates
its whole prompt.

### `getLoraAdapterCapabilities()`

```ts
getLoraAdapterCapabilities(): Promise<LoraAdapterCapabilities>
```

Returns `{ apiVersion, supported, reason? }`. `supported` is true when the
core build implements the bridge's LoRA API version. Before the first model
load the core has not started, so it is false with `reason` `WebGPU core is not
initialized`. Gate LoRA support on this probe rather than on the asset tag.

### `loadLoraAdapter(source, options?)`

```ts
loadLoraAdapter(
  source: string | ArrayBuffer | ArrayBufferView,
  options?: LoraAdapterLoadOptions,
): Promise<LoraAdapterInfo>
```

Loads an adapter from a URL or from bytes and returns its `handle`. Loading
does not apply it; `setLoraAdapter()` does.

| Option | Description |
| --- | --- |
| `progressCallback(progress)` | Receives `{ loaded, total }` download events for a URL adapter. |
| `signal` | Cancels the download. A load whose adapter already reached the runtime still completes. |
| `useCache` | Reads and stores a URL adapter in Cache Storage, as models are. Defaults to true. |
| `cacheName` | Cache Storage cache for a URL adapter; defaults to the bridge's `cacheName`. |

The adapter is staged in the runtime's in-memory WASMFS and deleted after
loading. Worker mode resolves a relative URL against the page and sends the
worker a copy of byte sources, so caller buffers are not detached. A worker
adapter load times out after 10 minutes without download progress by default.
Use `workerRequestTimeoutMs` to override the budget.

The load rejects, and the runtime stays usable, for a file llama.cpp rejects,
including an adapter made for another base model (for example `tensor
'blk.0.attn_k.weight' has incorrect shape (hint: maybe wrong base model?)`),
and for an aLoRA adapter, which must activate only once its invocation tokens
appear in the prompt. Errors never include the adapter URL.

### `setLoraAdapter(handle, scale?)`

```ts
setLoraAdapter(handle: number, scale?: number): Promise<void>
```

Applies the adapter at `scale`, 1 by default. Setting an applied adapter again
changes its scale. A scale of 0 gives the same output as not applying the
adapter. `scale` must be a finite number and `handle` a positive integer, or
the call rejects with a `TypeError`. The core applies `scale` as a 32-bit
float, so a finite scale outside that range rejects with a `RangeError`.

### `removeLoraAdapter(handle)` and `clearLoraAdapters()`

```ts
removeLoraAdapter(handle: number): Promise<void>
clearLoraAdapters(): Promise<void>
```

`removeLoraAdapter()` stops applying one adapter and `clearLoraAdapters()`
stops applying all of them. Adapters stay loaded and can be set again.

Handles belong to the loaded model. `dispose()` and any model load that reaches
the core, even one that then fails, free every adapter, and a later call with
such a handle rejects and asks for the adapter to be loaded again. There is no
per-adapter free. Handles are never reused within one bridge instance.

When the bridge reloads the model itself, after a worker restart, a fallback
to the main-thread runtime or during multimodal recovery, it restores applied
adapters at their previous scales. Inactive adapters reload when next set.
Worker restore failures go through the calling operation's recovery rules.
A later call can try again if the model is still remembered. With the worker
enabled, the bridge retains a copy of byte sources for reloads.

The runtime's internal wasm64/WebGPU generation retry skips its CPU reload
while native LoRA adapters are loaded. Bridge-level worker recovery can still
reload the model on CPU and restore the applied adapters before retrying.

## Runtime metadata and diagnostics

### `getModelMetadata()`

```ts
getModelMetadata(): Record<string, unknown> | null
```

Returns model metadata from llama.cpp plus bridge diagnostic keys. Useful keys
include:

| Key | Meaning |
| --- | --- |
| `tokenizer.chat_template` | The GGUF's Jinja chat template string, when present. |
| `tokenizer.ggml.bos_token` | Vocabulary beginning-of-sequence token text. Empty if the vocabulary lacks a BOS token or its text is empty or unreadable. |
| `tokenizer.ggml.eos_token` | Vocabulary end-of-sequence token text. Empty if the vocabulary lacks an EOS token or its text is empty or unreadable. |
| `tokenizer.ggml.add_bos_token` | The string `"true"` or `"false"` for llama.cpp's effective automatic BOS setting, including tokenizer defaults. |
| `llamadart.webgpu.execution` | `worker` or `main-thread`. |
| `llamadart.webgpu.backends` | Comma-separated backend labels detected by the bridge. |
| `llamadart.webgpu.model_bytes` | Loaded model byte count. |
| `llamadart.webgpu.n_threads` | Active llama.cpp thread count. |
| `llamadart.webgpu.n_threads_batch` | Active batch thread count. |
| `llamadart.webgpu.thread_pool_size` | Detected or configured pthread pool size. |
| `llamadart.webgpu.n_gpu_layers` | Active GPU layer count. |
| `llamadart.webgpu.core_variant` | `wasm32`, `wasm64`, or initialization state. |
| `llamadart.webgpu.model_source` | Model load source, such as network/cache/remote fetch, or `caller` for `loadModelFromSource()`. |
| `llamadart.webgpu.model_cache_state` | Cache Storage state for the loaded model. |
| `llamadart.webgpu.runtime_notes` | Semicolon-separated bridge diagnostics. See [Runtime notes](#runtime-notes). |
| `llamadart.webgpu.mmproj_loaded` | `1` when a projector is loaded. |
| `llamadart.webgpu.supports_vision` | `1` when the active projector supports vision. |
| `llamadart.webgpu.supports_audio` | `1` when the active projector supports audio. |
| `llamadart.webgpu.worker_fallback_reason` | Present from a fallback from worker mode to direct runtime until `dispose()`, even when a later CPU-mode media request moves the model to a new worker. |

#### Runtime notes

| Note | Meaning |
| --- | --- |
| `core_mem64_unavailable`, `core_mem64_unavailable:<reason>` | A memory64 attempt failed. The bridge logs the reason before trying wasm32. `unsupported` means the engine failed a memory64 feature probe after the factory failed. `timeout` means initialization timed out. `init_error` covers other failures, including module import. |
| `core_single_thread`, `core_pthreads:0` | A single-thread core is active. |
| `worker_start:direct`, `worker_start:blob` | The bridge worker started from its URL or a module blob. |
| `pthread_start:direct`, `pthread_start:blob` | The bridge forwarded the core's pthread worker URL or supplied a module blob. |
| `worker_start_blocked:<reason>` | A blocked bridge worker blob start can leave this note on the page-thread runtime. |
| `model_fetch_backend_requires_pthreads` | Automatic fetch-backed loading on a single-thread worker uses streamed staging. |
| `model_fetch_backend_cancel_armed` | The fetch-backed load handed its cancel handle to the caller before it blocked: facade, worker and core all took part. |
| `model_fetch_backend_cancel_unavailable` | The core has no cancel handle (built before it existed) or the handle could not be handed out, so the fetch-backed load cannot be cancelled while it blocks. |
| `model_fetch_backend_cancelled` | A fetch-backed load was cancelled and rejected with `AbortError`. |
| `model_staging_js_backed` | The load uses JS-backed staging. |
| `model_staging_js_backed_default_unavailable` | WebKit used standard WASMFS staging because the core lacked a required export or supported staging API version. |
| `model_staging_heap_resident` | A wasm heap block backs the staged model file. |
| `model_staging_heap_resident_unavailable:<reason>` | An eligible load used JS chunks. Reasons include `unknown_size` for an unverified decoded size, `unsupported` for an older or fixed-memory core, or a native allocation error code. |
| `model_stream_resume_validated`, `model_stream_resume_unvalidated` | The model stream resumed with or without sufficient validation. |
| `model_stream_restart:<reason>` | The shard download restarted at byte zero. `model_stream_restart:cache` identifies a retry after a cache entry error. |
| `model_cache_parts` | The operation read or stored a WebKit part entry. |
| `model_cache_entry_invalid`, `mmproj_cache_entry_invalid` | A missing or damaged cache part, or a cached model that could not be read during the native load, caused a model or projector retry. The entry is removed and the retry restages from the network once. |
| `model_reader:<kind>` | JS-backed staging on a core with JS model FS ABI version 5 read the model on demand instead of copying it into JS chunks. `opfs_sync` reads a committed OPFS file synchronously in a worker, `opfs_blob` reads the same file as a Blob, `blob_cache` reads a Cache Storage response, and `cache_parts` reads WebKit's part entry. `mmproj_reader:<kind>` reports the same for a projector. A caller source reports `caller_blob`, `caller_file`, `caller_opfs_sync` (a locked read in a worker) or `caller_opfs_blob` (a live file read with no lock). |
| `model_source:caller`, `model_fetch_backend_skipped_caller_source` | The model came from `loadModelFromSource()`. The fetch backend, the cache and the download are not used. |
| `model_source_changed_during_load` | A handle's file changed while the native load ran. The model was freed and the load rejected with `MODEL_SOURCE_CHANGED`. |
| `model_opfs_download`, `model_cache_opfs` | A worker streamed the model into an OPFS file instead of JS chunks. `model_cache_opfs` means the file is now a cache entry. |
| `model_opfs_fallback:<reason>` | OPFS could not accept the download, and the load staged the model in JS chunks instead. |
| `model_read_failed` | A read of the staged model failed during the native load. |
| `model_reader_bind_failed` | The core could not attach a reader to a cached model's staging file, so the load staged the model in JS chunks. A failed bind after a worker OPFS cold download rejects with `MODEL_STAGING_MOUNT_FAILED` instead. |
| `model_mmap_disabled:external_reader` | `useMmap: true` was ignored because the model is read through an external reader. A mapping would copy the whole file into the heap. |
| `gpu_unavailable:<reason>` | A load requesting GPU offload uses the CPU and logs a warning. Reasons are `no_webgpu`, `no_adapter`, `adapter_missing_shader_f16`, and `unknown`. |
| `safari_gpu_layers_capped:<n>` | A Safari cap or successful probe retry lowered effective offload to `n` layers. This includes capped full-offload requests on Apple Safari. |
| `safari_gpu_probe_embedding` | Safari probed the GPU with embeddings. |
| `safari_gpu_probe_passed`, `safari_gpu_probe_failed` | Result of the initial Safari GPU probe. |
| `safari_gpu_probe_skipped_input_too_long` | Both embedding prompt pairs exceeded the effective microbatch. |
| `safari_fallback_cpu` | A probe retry loaded the model on the CPU. |
`worker_start_blocked:<reason>` note on the page-thread runtime.

### `getContextSize()`

```ts
getContextSize(): number
```

Returns the active llama.cpp context size. Direct and worker-backed bridges
return `0` when unloaded, including before the first load, after a failed
replacement that unloaded the previous model, and after disposal completes. A
retired direct core also reports `0` until a model loads again.

### `isGpuActive()`

```ts
isGpuActive(): boolean
```

Returns whether the loaded model is actively using the WebGPU backend. Returns
`false` when no model is loaded.

### `getBackendName()`

```ts
getBackendName(): string
```

Returns a user-facing backend label such as `WebGPU (Prototype bridge)`,
`WASM (Prototype bridge)`, or detected backend labels joined by comma. An
unloaded bridge returns `WASM (Prototype bridge)`.

### `setLogLevel(level)`

```ts
setLogLevel(level: string | number): void
```

Updates the bridge/core logging level. Finite numeric values are truncated and
clamped to `0..4`. String values are accepted for compatibility with callers
and may be interpreted by current or future bridge internals. After `dispose()`,
this method throws `Bridge has been disposed.`

### `cancel()`

```ts
cancel(): void
```

Requests best-effort cancellation for active model, draft, and LoRA transfers
(`loadModelFromUrl()`, `loadDraftModel()`, `loadLoraAdapter()`), token generation,
text-to-speech synthesis, and `embed()` and `embedBatch()` calls. It aborts the
active operation's transfer controller and asks its worker generations and
direct runtimes to stop, including a replacement acquired during recovery.
The request bypasses the queue. The worker applies it only to the matching
operation's call. After disposal, `cancel()` is a no-op.

Decision operations continue to run after `cancel()`. See
[runDecision](#rundecisionhandle-sequences) for the worker failure and queue
behavior.

### `dispose()`

```ts
dispose(): Promise<void>
```

Terminates the worker proxy, shuts down the direct runtime if it exists, unloads
model/projector state, and clears cached metadata. Call this when an application
is done with a bridge instance.

With updated bridge and core assets, direct-mode disposal also ends the pthread
runtime of a core loaded through `coreModuleUrl` or `coreModuleUrlMem64`, so
the browser can reclaim its memory. A core supplied through `coreModuleFactory`
belongs to the application and keeps running after disposal.

## Worker host entrypoint

### `enableBridgeWorkerHost()`

```ts
enableBridgeWorkerHost(): void
```

Installs the worker-side message handler used by `LlamaWebGpuBridge` worker
mode. Applications normally import `llama_webgpu_bridge_worker.js`, which calls
this automatically. Custom worker bundles can import the bridge module and call
this function themselves.

## Browser and asset requirements

- Use a secure context for WebGPU.
- The default pthread cores require
  cross-origin isolation (`Cross-Origin-Opener-Policy: same-origin` and
  `Cross-Origin-Embedder-Policy: require-corp`) so `SharedArrayBuffer` is
  available. `credentialless` does not isolate Safari. On a page that cannot
  share memory with workers, loading the default core configuration rejects
  with `CrossOriginIsolationError` (`code: 'CROSS_ORIGIN_ISOLATION_REQUIRED'`).
- The bridge can load the worker and cores from assets beside its module, or
  from an `assetBaseUrl` such as `'/webgpu_bridge/'`. Bundlers that process
  static `new URL(..., import.meta.url)` references can emit these assets with
  hashed names. On pages without isolation, set `allowSingleThreadCore: true`
  to select the `_st` variants. When passing explicit core URLs, use the
  single-thread loaders and supply matching Wasm URLs if served separately.
  Single-thread cores support vision, speech recognition and speech synthesis.
  See the [size measurements and limits](single_thread.md).
- On the Vite 7 dev server, use `optimizeDeps: { exclude: ['llama-web-bridge'] }`
  with the installed package name so its worker and core files stay beside the module.
- Serve both the core JS and Wasm from URLs reachable by the page and worker.
  For a threaded core on another origin, matching bridge and core assets start
  the core's pthread workers from a same-origin module `blob:` that imports
  the core. The page must be cross-origin isolated and the CDN must serve
  assets with CORS and a compatible `Cross-Origin-Resource-Policy`.
- With CSP, allow `worker-src blob: <asset-origin>`,
  `script-src <asset-origin> 'wasm-unsafe-eval'`, and `connect-src` for the
  asset and model hosts alongside the application's existing sources.
- Keep `llama_webgpu_bridge.js`, `llama_webgpu_bridge_worker.js`, the core JS,
  and wasm files from the same published bridge asset set.
- Use `dispose()` before dropping references when switching models or tearing
  down a page component.
- See [JS-backed model staging](#js-backed-model-staging) for browser defaults,
  memory limits, and staging errors.

### JS-backed model staging

WebKit uses JS-backed staging by default when the core exposes the required
exports and reports JS model filesystem API version 3 or later. Otherwise it
uses standard WASMFS staging under `/models` or `/mmproj`. Set
`jsBackedModelStaging: false` to opt out on any browser or `true` to require
a staging-capable core.

If a mismatched worker script omits `supportsJsBackedModelStaging` from its
ready message, explicit `jsBackedModelStaging: true` model and projector loads
reject with `ModelStagingError` (`MODEL_STAGING_UNSUPPORTED`) before dispatch.

Heap-resident staging requires API version 4 or later and a growable core
with heap staging support. It needs a single model file of known decoded
size, an effective GPU layer count of 0 or 1 after the WebGPU availability
probe and any Safari cap, mmap enabled, and mlock disabled. The model uses one
memory-mapped wasm heap block that stays resident for the model's lifetime.
Other JS-backed loads, including split GGUFs and projectors, stage into 64 MiB
JavaScript chunks that can hold the entire model until the core loads it. On
WebKit, standalone model streams release consumed whole buffers where supported.

Both paths use a private `/jsmodels-<n>` mount. Bridges from the same bundle
that share a core through `coreModuleFactory` share a path counter. Each load
checks up to 64 candidates and skips paths or native mounts that are already
in use. Each bridge cleans up only its own mounts. The WasmFS backend table
retains each created backend for the core's lifetime.

A core holds one loaded model. To keep multiple models loaded, give each
bridge a separate core instance. When a second bridge replaces a heap-staged
model on the same core, it releases the previous model's heap block before
staging the replacement. On a shared core, `getStateIdentity()` describes the
model the core holds now, including one another bridge loaded. It rejects with
`No model loaded` if another bridge released or disposed the model.
Once a direct bridge initializes a shared core, its six synchronous model
and runtime getters reflect the latest published model and projector on that
core. If another bridge releases or disposes the model, the getters report an
unloaded context, no active WebGPU or projector capability, and no GGUF metadata.
Read the identity and save the state without another bridge's load in between.

A staging failure may be a `ModelStagingError` even when the option is unset
on WebKit. Use its `code` to distinguish these cases.

| Code | Meaning |
| --- | --- |
| `MODEL_STAGING_ALLOCATION_FAILED` | JS memory allocation failed during staging. |
| `MODEL_STAGING_UNSUPPORTED` | The worker lacks the capability flag for an explicit staging load, or the selected core lacks a required export or supported API version. |
| `MODEL_STAGING_MOUNT_FAILED` | The bridge could not allocate or verify its private staging mount, or lost ownership during the load. |
| `MODEL_TENSOR_SIZE_LIMIT_EXCEEDED` | The single-file or split GGUF tensor payload exceeds the wasm32 4 GiB address bound. |
| `MODEL_READ_FAILED` | A read of the staged model failed during the native load and a retry was not possible. The core stays usable for another load. |
| `MODEL_SOURCE_INVALID`, `MODEL_SOURCE_UNSUPPORTED`, `MODEL_SOURCE_SPLIT_UNSUPPORTED`, `MODEL_SOURCE_CHANGED`, `MODEL_SOURCE_BUSY` | A caller source was refused. See [`loadModelFromSource()`](#loadmodelfromsourcesource-options). |

See the [Chromium measurements](single_thread.md#chromium-webgpu-measurements)
and [iOS Safari results](single_thread.md#ios-safari) for observed limits and
heap costs.

### `BlobWorkerBlockedError`

When cross-origin pthread startup fails and the bridge can classify the
failure before initialization ends, it rejects with
`BlobWorkerBlockedError` (`code: 'BLOB_WORKER_BLOCKED'`, `target: 'pthread'`).
The error propagates to the caller from either execution mode. If the
core factory fails first or its deadline expires first, the caller receives
the original error.

The `reason` is best-effort. The bridge reports `csp` when it observes an
enforced blob-worker policy violation, `unavailable` when it cannot start or
confirm a module blob worker, and `script` when the module blob starts but
cannot import its core script. Firefox reports `unavailable` when a policy on
the bridge worker's response blocks its pthreads and Firefox does not deliver
the violation event to that worker. A blocked pthread start can report up to
one CSP violation per pool worker, four with the default pool size.

## Image generation

`llama_webgpu_image_bridge.js` is a separate entry for text-to-image with
stable-diffusion.cpp on WebGPU. It never loads the llama.cpp core, and the chat
entry never loads it or its core (`sd_webgpu_core.{js,wasm}`). Its declaration
is `llama_webgpu_image_bridge.d.ts`. Release assets carry the entry, its
worker and the core; the npm package exports them as `llama-web-bridge/image`,
`llama-web-bridge/image-worker`, `llama-web-bridge/sd-core` and
`llama-web-bridge/sd-core.wasm`.

```js
import { LlamaWebGpuImageBridge } from './webgpu_bridge/llama_webgpu_image_bridge.js';

const bridge = new LlamaWebGpuImageBridge();
const capabilities = await bridge.getImageGenerationCapabilities();
if (capabilities.supported === true) {
  await bridge.prefetchImageModel(modelUrl, { progressCallback: (p) => console.log(p.loaded, p.total) });
  await bridge.loadImageModel({ files: { model: modelUrl } });
  const image = await bridge.generateImage({ prompt: 'a red fox in autumn leaves', seed: 42, steps: 1 });
  // image.pixels: image.width * image.height * image.channels bytes, row-major RGB.
}
```

### Runtime model

- Everything runs in one dedicated module worker
  (`llama_webgpu_image_bridge_worker.js`), started on the first call that needs
  it. There is no direct runtime: model files are read through OPFS sync
  access handles, which only dedicated workers have, and a load or generation
  would block the page.
- Model files live in the origin private file system. `prefetchImageModel()`
  downloads a file there; `loadImageModel()` only reads files already there and
  keeps them open, read on demand and locked in OPFS, until
  `unloadImageModel()`.
- One model is loaded at a time. A load, generation or unload while another
  of them runs rejects with `BUSY`; `MODEL_ALREADY_LOADED` asks for an unload
  first.
- The core is fetched on the first `loadImageModel()` that passes the
  capability checks and finds its files, and is reused after an unload.
- A failed worker handshake or a failed dynamic import of the core module
  rejects with `WORKER_FAILED`. If the core factory fails to instantiate or
  the core fails its compatibility checks (including `full_vae_decode: true`)
  or fails to mount the image model filesystem,
  the load rejects with `MODEL_LOAD_FAILED`. In each case the bridge ends the
  worker, rejects other calls in flight with `WORKER_FAILED`, and starts a
  fresh worker on the next call.
- Requirements: WebGPU with an adapter that has `shader-f16`, a cross-origin
  isolated page, Workers and OPFS with Web Locks. The core is wasm32 with
  pthreads (pool 4) and runs one compute thread.

### Configuration

`new LlamaWebGpuImageBridge(config?)` takes `assetBaseUrl` (the directory with
the worker and core; defaults to the entry's own directory), `workerUrl`,
`coreModuleUrl` and `wasmUrl` overrides, `cacheName` (the OPFS namespace,
default `llamadart-webgpu-image-model-cache-v1`), and `logger(level, message)`
for core log lines, which are dropped without one. A worker URL the browser
refuses to start directly (cross-origin) starts through a same-origin `blob:`
module wrapper.

### `LlamaWebGpuImageBridge.imageGenerationApiVersion`

`1`. A consumer gates on this value and on
`getImageGenerationCapabilities()` reporting `supported: true`, not on a
release tag.

### `LlamaWebGpuImageBridge.supportsFullVaeDecode`

`true` in builds that support full-VAE decoding. Check it before starting the
worker, fetching the core, or downloading model files. To use full-VAE decoding,
first require `capabilities.supported === true`, then check that both
`LlamaWebGpuImageBridge.supportsFullVaeDecode` and `capabilities.fullVaeDecode`
are strictly `true`. The image generation API version remains `1`.

### `getImageGenerationCapabilities()`

Probes the calling context without starting the worker or fetching the core.
Resolves to `{ imageGenerationApiVersion: 1, fullVaeDecode, supported,
unsupportedReasons, adapter, crossOriginIsolated, worker, opfs, upstream }`.
`fullVaeDecode` reports support in the bridge build even on an unsupported
page. `supported` is true only when `unsupportedReasons` is empty. Reasons
include `WEBGPU_UNAVAILABLE` (no `navigator.gpu`),
`WEBGPU_ADAPTER_UNAVAILABLE`, `SHADER_F16_UNAVAILABLE`,
`CROSS_ORIGIN_ISOLATION_REQUIRED`, `WORKER_UNAVAILABLE`, `OPFS_UNAVAILABLE`.
`adapter` reports `shaderF16`, `isFallbackAdapter`, `vendor`, `architecture`
and the `maxBufferSize` and `maxStorageBufferBindingSize` limits. The core
splits weights across several GPU buffers, so a model's total size is not
bounded by `maxBufferSize`. `upstream` names the stable-diffusion-native tag,
upstream tag, commit and ggml commit the core is built from.

The worker repeats the check, including OPFS sync access handles, before it
imports the core.

### `prefetchImageModel(url, options?)`

Downloads `url` into OPFS and resolves to `{ url, bytes, downloaded }`;
`downloaded` is false when the file was already stored. `progressCallback`
receives `{ url, loaded, total }` (`total` is null without a usable
`Content-Length`). `signal` cancels the download with an `AbortError` and
leaves nothing stored. A failed request, a truncated body or a second
download of the same URL in progress rejects with `DOWNLOAD_FAILED`. Needs
only a Worker and OPFS.

With a known `Content-Length` and identity encoding, prefetch calls
`navigator.storage.estimate()` before creating the OPFS download. If the
estimated remaining space is smaller than the file, prefetch cancels the
response body and rejects with `STORAGE_QUOTA_EXCEEDED`. If the estimate is
unavailable, the download proceeds.

A write-time `QuotaExceededError` rejects immediately with
`STORAGE_QUOTA_EXCEEDED`. Chromium 141 can also return a transient no-space
write result (`0xfffffff8`). When the estimate covers the chunk, prefetch
retries that write at most twice with a short delay. An unavailable or
insufficient estimate or exhausted retries produces the same error code.
Chromium reports a static quota of usage plus 10 GiB in private browsing,
so a lower enforced limit can surface only at write time.

### `imageModelSize(url)` and `readImageModelRange(url, offset, length)`

`imageModelSize()` resolves to the stored size or null. `readImageModelRange()`
reads up to 16 MiB of a stored file, for example to inspect GGUF headers
before a load. A range past the end rejects with `RangeError`; a file that is
not stored rejects with `MODEL_NOT_PREFETCHED`.

### `loadImageModel({ files, signal? })`

`files` names stored URLs: `model` (required), and optionally `vae` and
`taesd`. Resolves to `{ files, loadMs }` with each file's size. Rejects with
`UNSUPPORTED` (and `unsupportedReasons`) before anything is fetched when the
capability check fails, `MODEL_NOT_PREFETCHED` when a file is not stored, and
`MODEL_LOAD_FAILED` with stable-diffusion.cpp's last error when the core
rejects the model. `signal` rejects the load with an `AbortError` until the
core starts loading; the core cannot be interrupted, so a later abort is
ignored and the load resolves.

SD-Turbo can use a separate tiny decoder when `taesd` is supplied. SDXS uses
its built-in tiny decoder. SD-Turbo's full VAE at 512 × 512 was qualified
with `model` alone on Apple M4 Max at 1,024 invocations per workgroup.
Adapters with `maxStorageBufferBindingSize` below 256 MiB are unverified for
full-VAE decode.

### `generateImage(request, options?)`

`request`: `prompt` (required), `negativePrompt`, `width`, `height` (default
512), `seed` (default 42), `steps`, `cfgScale` (default
1), `sampleMethod` and `scheduler` (stable-diffusion.cpp names). Resolves to
`{ width, height, channels, pixels, seed, generationMs }`. `onProgress`
receives `{ stage, completed, total }` as stable-diffusion.cpp reports it
(`sampling` counts steps). `signal` and `cancelImageGeneration()` cancel
between sampling steps and before the decode; the call rejects with an
`AbortError`, and the next generation runs normally. A single step cannot be
interrupted. `cancelImageGeneration()` only reaches a generation already
running in the worker, so it does nothing when called before one starts (for
example right after `generateImage()` returns); pass `signal` to cancel from
the start. A failed generation rejects with `GENERATION_FAILED`.

### `unloadImageModel()` and `dispose()`

`unloadImageModel()` frees the image context and closes its files; the core
stays for the next load. `dispose()` terminates the worker, including one that
is still starting; pending calls and later calls, including
`unloadImageModel()`, reject with `DISPOSED`.

### `ImageGenerationError`

Every refusal above is an `ImageGenerationError` with a `code`
(`UNSUPPORTED`, `MODEL_NOT_PREFETCHED`, `MODEL_ALREADY_LOADED`,
`NO_MODEL_LOADED`, `MODEL_LOAD_FAILED`, `GENERATION_FAILED`,
`DOWNLOAD_FAILED`, `STORAGE_QUOTA_EXCEEDED`, `BUSY`, `WORKER_FAILED`,
`DISPOSED`) and, for `UNSUPPORTED`, `unsupportedReasons`.
`WORKER_FAILED` means the worker or its core failed: the bridge terminates
that worker, and the next call starts a fresh one, so the model must be
loaded again. Invalid arguments reject with `TypeError` or `RangeError`
before anything reaches the worker; cancellation is an `AbortError`.
