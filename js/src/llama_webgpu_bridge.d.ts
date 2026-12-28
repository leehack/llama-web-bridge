export type LlamaCoreModuleFactory = (options?: Record<string, unknown>) => unknown | Promise<unknown>;

export interface LlamaWebGpuBridgeConfig {
  /** Directory URL for omitted bridge worker and core assets. Relative URLs use the calling document or worker URL. Explicit per-file URLs take precedence. */
  assetBaseUrl?: string;
  coreModuleUrl?: string;
  coreModuleUrlMem64?: string;
  wasmUrl?: string;
  wasmUrlMem64?: string;
  /** A custom factory skips the cross-origin isolation check, so a custom pthread core on a page that is not isolated still waits for `coreInitTimeoutMs`. */
  coreModuleFactory?: LlamaCoreModuleFactory | Promise<LlamaCoreModuleFactory>;
  /** Select single-thread default cores or allow an explicitly selected core built without pthreads to load on a page without cross-origin isolation. */
  allowSingleThreadCore?: boolean;
  /**
   * Stage fetched model and projector files in a private WASMFS mount.
   * Defaults to enabled on WebKit when the core supports it, and disabled
   * elsewhere. Set false to opt out or true to require a staging-capable core.
   * A single-file model GGUF
   * with a known decoded size and 0 or 1 effective GPU layers is staged once
   * in the wasm heap and memory-mapped on supported cores. Other loads use JS chunks.
   */
  jsBackedModelStaging?: boolean;
  workerUrl?: string;
  disableWorker?: boolean;
  preferMemory64?: boolean;
  workerRequestTimeoutMs?: number;
  workerInitTimeoutMs?: number;
  workerModelLoadTimeoutMs?: number;
  workerMmprojLoadTimeoutMs?: number;
  workerCompletionTimeoutMs?: number;
  workerTextToSpeechTimeoutMs?: number;
  workerGenerationStallTimeoutMs?: number;
  coreInitTimeoutMs?: number;
  cacheName?: string;
  threads?: number;
  threadsBatch?: number;
  threadPoolSize?: number;
  nBatch?: number;
  nUbatch?: number;
  /** Signed 32-bit default GPU layer count. Unset selects CPU on Safari below 27 with an iOS/iPadOS user agent, and requests full offload elsewhere, subject to the Safari cap. Zero selects CPU. A negative value requests full offload. */
  nGpuLayers?: number;
  userAgent?: string;
  remoteFetchThresholdBytes?: number;
  remoteFetchChunkBytes?: number;
  mediaMaxImagePixels?: number;
  mediaMaxImageEdge?: number;
  disableImageDownscale?: boolean;
  allowAutoRemoteFetchBackend?: boolean;
  logLevel?: string | number;
  [key: string]: unknown;
}

export interface BridgeProgressEvent {
  loaded?: number;
  total?: number;
  shard?: number;
  shards?: number;
  url?: string;
  [key: string]: unknown;
}

/**
 * Opaque handle to the shared cancel word of one fetch-backed model load. It structured-clones to
 * another thread and `LlamaWebGpuBridge.cancelRemoteFetch` accepts it there. Its `view` is backed by
 * the core's whole Wasm memory, so hand it only to code that already trusts the core.
 */
export interface RemoteFetchCancelHandle {
  readonly view: Int32Array;
  readonly token: number;
}

export interface LoadModelOptions {
  /** Replace the loaded model context with RANK pooling before returning. */
  rerankingContext?: boolean;
  progressCallback?: (progress: BridgeProgressEvent) => void;
  signal?: AbortSignal;
  /**
   * Called before each native model load (fetch-backed or staged, including Safari probe reloads), in the realm
   * that hosts the core, and awaited. Pass the handle to a thread that stays free while the load blocks this one,
   * which then calls `LlamaWebGpuBridge.cancelRemoteFetch(handle)`. A staged load stops at the next tensor upload
   * or read that yields to the event loop; a CPU-only single-thread load does not. The bridge-owned worker sets
   * this itself. Without a core that supports it the callback is not called.
   */
  onRemoteFetchCancelHandle?: (handle: RemoteFetchCancelHandle) => void | Promise<void>;
  /** Signed 32-bit GPU layer count for this load. Omit to keep the runtime's current request. Zero selects CPU. A negative value requests full offload, subject to the Safari cap. */
  nGpuLayers?: number;
  remoteFetchThresholdBytes?: number;
  remoteFetchChunkBytes?: number;
  /** Pass false to keep JS-chunk staging when jsBackedModelStaging is enabled. */
  useMmap?: boolean;
  /** Overrides the Safari GPU layer cap for this load. Apple Safari applies it to full-offload requests and treats values above 2147483647, including Infinity, as uncapped. Safari 27+ is uncapped by default. */
  safariMaxGpuLayers?: number;
  /** Set to false to skip the Safari load-time GPU probe. */
  safariGpuProbe?: boolean;
  /** Load the model's MTP layers, which `draft-mtp` speculative decoding needs. Defaults to false. */
  loadMtp?: boolean;
  /** Rollback snapshots per sequence, llama.cpp's `n_rs_seq`: a model with recurrent state needs at least the draft length for `draft-*` speculative decoding. Defaults to 0. */
  speculativeRollbackTokenMax?: number;
  [key: string]: unknown;
}

/** Options for `loadModelFromSource`. Cache and download options (`useCache`, `cacheName`, `force`, the fetch and remote-fetch options) have no effect, and `useMmap: true` is ignored. */
export type LoadModelFromSourceOptions = Omit<LoadModelOptions, 'callerModelSource'>;

/** A GGUF file the caller already holds. File extends Blob. */
export type ModelFileSource = Blob | FileSystemFileHandle;

export interface ModelCacheQueryOptions {
  /** Cache Storage cache to inspect. Defaults to the bridge's `cacheName`. */
  cacheName?: string;
}

export interface MultimodalProjectorLoadOptions {
  /** Read and store the projector in Cache Storage. Defaults to false. */
  useCache?: boolean;
  /** Cache Storage cache to use. Defaults to the bridge's `cacheName`. */
  cacheName?: string;
}

/** Options for `loadDraftModel`. */
export interface DraftModelLoadOptions {
  /** Receives `{ loaded, total }` download progress. */
  progressCallback?: (progress: BridgeProgressEvent) => void;
  /** Cancels the download. */
  signal?: AbortSignal;
  /** Use Cache Storage for the draft GGUF. Defaults to true. */
  useCache?: boolean;
  /** Refetch even when Cache Storage holds the draft GGUF. */
  force?: boolean;
}

/** The loaded draft model. */
export interface DraftModelInfo {
  /** The GGUF's `general.architecture`. */
  architecture: string;
  /** `draft-dflash`, `draft-dspark` or `draft-dflash2` for a DFlash-architecture draft, as llama.cpp reads its metadata; absent otherwise. */
  strategy?: 'draft-dflash' | 'draft-dspark' | 'draft-dflash2';
}

export type TokenEventEncoding = 'bytes' | 'text' | (string & {});

export type CompletionMediaData = ArrayBuffer | ArrayBufferView | readonly number[];

export type CompletionImagePart = {
  type: 'image';
  width?: number;
  height?: number;
} & (
  | { bytes: CompletionMediaData; url?: string }
  | { bytes?: CompletionMediaData; url: string }
);

export type CompletionAudioPart = {
  type: 'audio';
} & (
  | { samples: CompletionMediaData; bytes?: CompletionMediaData; url?: string }
  | { samples?: CompletionMediaData; bytes: CompletionMediaData; url?: string }
  | { samples?: CompletionMediaData; bytes?: CompletionMediaData; url: string }
);

export type CompletionMediaPart = CompletionImagePart | CompletionAudioPart;

/** Why a completion stopped. */
export type CompletionFinishReason = 'stop' | 'length' | 'cancelled';

/** Token counts and timings of one completion. */
export interface CompletionUsage {
  /** Prompt tokens in the context when generation started, including `cachedPromptTokens`; context positions for a multimodal prompt. */
  promptTokens: number;
  /** Leading prompt tokens kept from the previous prompt or a loaded state instead of being evaluated again; 0 for a multimodal prompt. */
  cachedPromptTokens: number;
  /** Generated tokens in the returned text; the end-of-generation token is not counted. */
  completionTokens: number;
  /** Milliseconds from the runtime starting the completion to its first streamed text; null when it streamed none. */
  timeToFirstTokenMs: number | null;
  /** Milliseconds from the runtime starting the completion to its end. */
  durationMs: number;
  /** `stop` at an end-of-generation token, `length` at `nPredict` or the context limit, `cancelled` after `cancel()` or an abort. */
  finishReason: CompletionFinishReason;
  /** Speculative decoding counters; present only when the completion used `speculativeDecoding`. */
  speculative?: SpeculativeDecodingUsage;
}

/** Speculative decoding counters of one completion. */
export interface SpeculativeDecodingUsage {
  /** Draft tokens proposed. */
  draftTokens: number;
  /** Draft tokens the target model accepted. */
  acceptedDraftTokens: number;
  /** Draft steps attempted, including those that proposed no tokens. */
  draftAttempts: number;
  /** Target-model tokens decoded to verify drafts. */
  verifyTokens: number;
  /** Target-model tokens decoded again after restoring a recurrent-state checkpoint. */
  replayTokens: number;
}

/** llama.cpp speculative decoding strategies, by their `--spec-type` names. */
export type SpeculativeDecodingStrategy =
  | 'draft-simple'
  | 'draft-eagle3'
  | 'draft-mtp'
  | 'draft-dflash'
  | 'draft-dspark'
  | 'draft-dflash2'
  | 'ngram-simple'
  | 'ngram-map-k'
  | 'ngram-map-k4v'
  | 'ngram-mod'
  | 'ngram-cache';

/** An n-gram cache file from `llama-lookup-create`: a URL, or its bytes. */
export type NgramCacheSource = string | ArrayBuffer | ArrayBufferView;

/** llama.cpp speculative decoding for one completion. Omitted numbers use llama.cpp's defaults. */
export interface SpeculativeDecodingOptions {
  /** Strategies to combine: any n-gram strategies plus at most one `draft-*` strategy. */
  strategies: readonly SpeculativeDecodingStrategy[];
  /** Maximum draft tokens per step, from 0, resolved as native llamadart resolves it: `draft-*` strategies use this or 3, `ngram-simple`/`ngram-map-k`/`ngram-map-k4v` use `ngramSizeM` or 48, `ngram-mod` uses `ngramTokenMax`, then this, then 64, and `ngram-cache` uses this or 8. The largest applies; 0 becomes 64. The resolved value must not exceed the context size. */
  draftTokenMax?: number;
  /** Minimum draft tokens a draft model must propose, from 0 to the resolved `draftTokenMax`. Needs a `draft-*` strategy. */
  draftTokenMin?: number;
  /** Minimum draft-token probability, from 0 to 1. Needs a `draft-*` strategy. */
  minProbability?: number;
  /** Draft split probability, from 0 to 1. Needs a `draft-*` strategy. */
  draftSplitProbability?: number;
  /** Lookup n-gram size for `ngram-simple`, `ngram-map-k` and `ngram-map-k4v`, from 1 to 65535. */
  ngramSizeN?: number;
  /** Draft m-gram size for `ngram-simple`, `ngram-map-k` and `ngram-map-k4v`, from 1 to 65535; also their draft length. */
  ngramSizeM?: number;
  /** Minimum lookup hits before `ngram-map-k`/`ngram-map-k4v` propose an m-gram, from 1 to 65535. */
  ngramMinHits?: number;
  /** Lookup length for `ngram-mod`, from 1 to 65535. */
  ngramMatch?: number;
  /** Minimum draft length for `ngram-mod`, from 0. */
  ngramTokenMin?: number;
  /** Maximum draft length for `ngram-mod`, from 0 to the context size; defaults to `draftTokenMax` when `ngram-mod` is enabled. */
  ngramTokenMax?: number;
  /** Static n-gram cache for `ngram-cache`. */
  ngramCacheStatic?: NgramCacheSource;
  /** Dynamic n-gram cache for `ngram-cache`, read once; the bridge does not write it back. */
  ngramCacheDynamic?: NgramCacheSource;
}

export interface CompletionOptions {
  onToken?: (piece: string | Uint8Array, currentText: string | null) => void;
  /** Reports sampled-token logprobs and 0 to 20 alternatives from raw model logits. Omit or pass null to disable. Requires runtime support and is incompatible with speculative decoding. */
  topLogprobs?: number | null;
  /** Batches in generation order, delivered before their text and before completion settles. Requires `topLogprobs`. */
  onTokenLogprobs?: (entries: TokenLogprobs[]) => void;
  /** Called at most once, with the usage of the last attempt whose generation returned, before `createCompletion` resolves or rejects with an `AbortError`. Not called when no generation returned: other rejections, a skipped multimodal warmup, or a worker failure after a cancel. */
  onUsage?: (usage: CompletionUsage) => void;
  signal?: AbortSignal;
  warmup?: boolean;
  emitCurrentTextOnToken?: boolean;
  tokenEventEncoding?: TokenEventEncoding;
  tokenEventFlushMs?: number;
  tokenEventFlushChars?: number;
  nPredict?: number;
  mediaMaxPredict?: number;
  parts?: readonly CompletionMediaPart[];
  temp?: number;
  topK?: number;
  topP?: number;
  /** Min-P threshold from 0 to 1, applied after top-p; 0, the default, disables it. A value outside that range rejects. */
  minP?: number;
  /** Typical probability from above 0 to 1. Applied after top-k. Defaults to 1 (disabled). */
  typicalP?: number;
  /** Positive top-n-sigma multiplier, applied before top-k. Defaults to -1 (disabled). */
  topNSigma?: number;
  /** Probability from 0 to 1 of applying XTC after min-p. Defaults to 0 (disabled). */
  xtcProbability?: number;
  /** XTC candidate probability threshold, above 0 and at most 0.5. Defaults to 0.1. */
  xtcThreshold?: number;
  /** Dynamic temperature range, at least 0. Defaults to 0 (disabled). Rejects a nonempty grammar, thinkingBudget, ignoreEos and logitBias token bans. */
  dynatempRange?: number;
  /** Positive exponent for dynamic temperature. Defaults to 1. */
  dynatempExponent?: number;
  /** 1 or 2 selects that Mirostat version and replaces the distribution filters. 0 (default) disables it. */
  mirostat?: 0 | 1 | 2;
  /** Positive Mirostat target surprise. Defaults to 5. */
  mirostatTau?: number;
  /** Positive Mirostat learning rate. Defaults to 0.1. */
  mirostatEta?: number;
  /** DRY sequence repetition penalty multiplier, from 0 to 100. 0 (default) disables it. */
  dryMultiplier?: number;
  /** DRY exponential base, from 1 to 100. Defaults to 1.75. */
  dryBase?: number;
  /** Repeated length allowed by DRY. Defaults to 2. */
  dryAllowedLength?: number;
  /** DRY history window, capped at context size. Defaults to 64. */
  dryPenaltyLastN?: number;
  /** DRY sequence breakers. Defaults to newline, colon, double quote, and asterisk. */
  drySequenceBreakers?: readonly string[];
  /** Bias by vocabulary token ID, from -10000 to 10000. Negative infinity bans a token. */
  logitBias?: Readonly<Record<number, number>>;
  /** Repetition penalty over the last 64 tokens of the prompt and this completion; the prompt counts only for a text prompt with `penaltyPromptTokens` not false and either no `grammar` string or `penaltyPromptTokensWithGrammar: true`. Defaults to 1.1; 1 disables it. */
  penalty?: number;
  /** Subtracted once from the logit of each token in the same 64-token window as `penalty`. 0, the default, disables it. A value that is not finite as a 32-bit float rejects. */
  presencePenalty?: number;
  /** Suppresses every end-of-generation token in target sampling. Omitted, null or false preserves normal stopping. Requires the loaded core's `ignoreEos` capability and rejects a nonempty grammar. Draft samplers may still propose suppressed tokens, which the target rejects. */
  ignoreEos?: boolean | null;
  /** `false` keeps a text prompt out of the `penalty` and `presencePenalty` window, as a `grammar` does. For a caller that drops a grammar native llamadart would keep, such as llamadart dropping a lazy tool-call grammar on a core without `lazyGrammar`, so its output matches native, which does not count the prompt with a lazy grammar. Omitted or null means true; any other non-boolean rejects. */
  penaltyPromptTokens?: boolean | null;
  /** Explicitly seeds a text prompt into only the history samplers while a grammar string is attached. Grammar and reasoning samplers never accept these prompt tokens. Defaults to false; needs the loaded core's matching capability. Rejects media parts, a missing grammar, or penaltyPromptTokens: false. */
  penaltyPromptTokensWithGrammar?: boolean | null;
  /** GBNF grammar the output must match. An empty string constrains nothing. */
  grammar?: string;
  /** `true` applies `grammar` only after one of `grammarTriggers` fires, as llama.cpp's lazy grammar does: text before the trigger is unconstrained, and the grammar starts at the trigger. Needs a non-empty `grammar` and at least one trigger. Omitted or null means false. */
  grammarLazy?: boolean | null;
  /** Activations for a lazy grammar. Always validated; applied only when `grammarLazy` is true. */
  grammarTriggers?: readonly GrammarTrigger[] | null;
  /** The `grammar` rule generation starts from. Defaults to `root`. */
  grammarRoot?: string | null;
  seed?: number;
  /** Caps the tokens generated inside each reasoning block; text-only prompts. */
  thinkingBudget?: ThinkingBudgetOptions | null;
  /** Drafts tokens and verifies them with the loaded model; text-only prompts without `grammar` or `thinkingBudget`. With greedy sampling the output matches a completion without it. */
  speculativeDecoding?: SpeculativeDecodingOptions | null;
}

/**
 * Fires a lazy grammar, as llama.cpp's `common_grammar_trigger` does. The grammar
 * then constrains the output from where the trigger starts, so it must accept
 * the trigger text. When `grammarLazy` is true, a string trigger over 4096 UTF-8
 * bytes rejects with a `RangeError` whose `code` is `CORE_INPUT_TOO_LARGE`.
 *
 * - `word`: `value` appears in the output.
 * - `pattern`: the output contains a match of `value`, a C++ `std::regex`
 *   ECMAScript expression (no lookbehind, named groups or flags); the grammar starts at its first non-empty capture group, else at
 *   the match.
 * - `pattern-full`: the whole output so far matches `value`, anchored with `^`
 *   and `$`; the grammar starts as for `pattern`.
 * - `token`: the model samples the token id `token`, which must be in the
 *   vocabulary.
 */
export type GrammarTrigger =
  | { type: 'word' | 'pattern' | 'pattern-full'; value: string }
  | { type: 'token'; token: number };

/** llama.cpp's reasoning budget: after `maxTokens` tokens inside a reasoning block, plus any that finish a UTF-8 character, the sampler forces `forcedMessage` and `endTag`. A grammar pauses after `startTag` until a natural end or the forced close completes, unless `pauseGrammar` is false. */
export interface ThinkingBudgetOptions {
  /** Integer from 0 to 2147483647. 0 forces the end as soon as a block opens, or at once when the prompt ends inside one. */
  maxTokens: number;
  /** Opens a reasoning block, such as `<think>`. */
  startTag: string;
  /** Closes a reasoning block, such as `</think>`. */
  endTag: string;
  /** Text forced before `endTag` when the budget runs out; empty by default. */
  forcedMessage?: string;
  /** Complete ordered list of natural ends, including any normal close. Omit to use only `endTag`. Needs `thinkingBudgetMultiEnd`. */
  naturalEndTags?: string[];
  /** Index of the natural end that a paused tool grammar must accept when thinking closes. Omit or pass -1 to disable replay. */
  grammarReplayEndIndex?: number;
  /** `false` keeps `grammar` applied inside a reasoning block, for a grammar that takes the block and `endTag` itself, such as one written for a prompt that ends inside the block; paused, it would resume at its start and take the reply as reasoning. It must accept `forcedMessage` and `endTag` wherever the budget can run out. Omitted, null or true pauses the grammar. Needs the `thinkingBudgetPauseGrammar` capability. */
  pauseGrammar?: boolean | null;
}

/** Completion options the loaded core applies. Every flag is false until a model load initializes the core. */
export interface CompletionCapabilities {
  /** The core and active runtime support streaming `CompletionOptions.topLogprobs`. */
  topLogprobs: boolean;
  /** `CompletionOptions.presencePenalty` is applied. */
  presencePenalty: boolean;
  /** The loaded runtime supports `CompletionOptions.ignoreEos`. */
  ignoreEos: boolean;
  /** `CompletionOptions.minP` is applied. */
  minP: boolean;
  /** The loaded runtime supports `CompletionOptions.typicalP`. */
  typicalP: boolean;
  /** The loaded runtime supports `CompletionOptions.topNSigma`. */
  topNSigma: boolean;
  /** The loaded runtime supports `CompletionOptions.xtcProbability` and `xtcThreshold`. */
  xtc: boolean;
  /** The loaded runtime supports `CompletionOptions.dynatempRange` and `dynatempExponent`. */
  dynatemp: boolean;
  /** The loaded runtime supports Mirostat 1 and 2. */
  mirostat: boolean;
  /** The loaded runtime supports DRY repetition penalties. */
  dry: boolean;
  /** The loaded runtime supports per-token logit biases. */
  logitBias: boolean;
  /** `CompletionOptions.thinkingBudget` is applied. */
  thinkingBudget: boolean;
  /** `CompletionOptions.thinkingBudget.pauseGrammar` is applied. A core without it pauses every grammar inside a reasoning block. */
  thinkingBudgetPauseGrammar: boolean;
  /** The core applies ordered natural ends and emits the complete forced close. */
  thinkingBudgetMultiEnd: boolean;
  /** The penalties count the prompt, and `CompletionOptions.penaltyPromptTokens` is applied. A core without it never counts the prompt, so `penaltyPromptTokens: false` holds there too. */
  penaltyPromptTokens: boolean;
  /** The loaded core applies CompletionOptions.penaltyPromptTokensWithGrammar. Only literal true permits the opt-in. */
  penaltyPromptTokensWithGrammar: boolean;
  /** `CompletionOptions.grammarLazy`, `grammarTriggers` and `grammarRoot` are applied. */
  lazyGrammar: boolean;
  /** Each speculative strategy the loaded models can run now: `draft-mtp` needs a model loaded with `loadMtp` that has MTP layers, and the other `draft-*` strategies a matching `loadDraftModel` draft. */
  speculativeDecoding: Record<SpeculativeDecodingStrategy, boolean>;
  /** The loaded model is a diffusion language model, so `createCompletion` and `scoreNextToken` reject and only embeddings work. `null` without a loaded model, or with a core that cannot tell. */
  diffusionModel: boolean | null;
}

export interface EmbedOptions {
  normalize?: boolean;
}

export type EmbedPart =
  | { type: 'text'; text: string }
  | { type: 'image'; bytes?: Uint8Array; url?: string; width?: number; height?: number }
  | { type: 'audio'; samples?: Float32Array; bytes?: Uint8Array; url?: string };
export type EmbedInput = string | EmbedPart[];
export interface RerankingCapabilities {
  apiVersion: 1;
  supported: boolean;
  reason?: 'NO_MODEL' | 'NOT_RANK_POOLED' | 'ENCODER_DECODER' | 'NO_CLASSIFIER_OUTPUTS' | 'GPU_DISABLED';
  classifierLabels: (string | null)[];
  maxInputTokens: number;
  maxParallelSequences: number;
}
export interface RerankOutput {
  scores: number[][];
  classifierLabels: (string | null)[];
}
export type RerankingErrorCode = 'RERANKING_CAPABILITY_UNAVAILABLE' | 'INVALID_RERANKING_INPUT'
  | 'RERANKING_UNSUPPORTED' | 'RERANKING_CONTEXT_UNAVAILABLE' | 'RERANKING_CONTEXT_FAILED'
  | 'RERANKING_INPUT_TOO_LARGE' | 'RERANKING_FAILED';
export interface RerankingInputSize {
  index: number;
  tokenCount: number;
  maxInputTokens: number;
}
export class RerankingError extends Error {
  code: RerankingErrorCode;
  index?: number;
  tokenCount?: number;
  maxInputTokens?: number;
  constructor(code: RerankingErrorCode, message: string, input?: RerankingInputSize);
}

export interface EmbeddingCapabilities {
  apiVersion: 1;
  text: boolean;
  image: boolean;
  audio: boolean;
}
export type EmbeddingErrorCode = 'INVALID_EMBEDDING_INPUT' | 'EMBEDDING_CAPABILITY_UNAVAILABLE'
  | 'MODEL_NOT_EMBEDDING' | 'EMBEDDING_PROJECTOR_MISSING' | 'EMBEDDING_MODALITY_UNSUPPORTED'
  | 'EMBEDDING_INPUT_TOO_LARGE' | 'EMBEDDING_FAILED';
export class EmbeddingError extends Error {
  code: EmbeddingErrorCode;
  constructor(code: EmbeddingErrorCode, message: string);
}

/** A threaded core on another origin could not start its pthread workers from a module blob. */
export class BlobWorkerBlockedError extends Error {
  readonly code: 'BLOB_WORKER_BLOCKED';
  readonly reason: 'csp' | 'unavailable' | 'script';
  readonly target: 'pthread';
  constructor(reason: 'csp' | 'unavailable' | 'script', message?: string);
}

export type CrossOriginIsolationErrorCode = 'CROSS_ORIGIN_ISOLATION_REQUIRED';
/** Thrown by a load or core init on a page that cannot share memory with workers, before the core starts. */
export class CrossOriginIsolationError extends Error {
  code: CrossOriginIsolationErrorCode;
  constructor(message?: string);
}

/** Thrown when a worker load forces the fetch backend on a single-thread core. */
export class SingleThreadCoreError extends Error {
  readonly code: 'SINGLE_THREAD_CORE_UNSUPPORTED';
  readonly feature: 'remote_fetch_backend';
  constructor(message?: string);
}

/** Thrown when a native abort unloaded the model or when retrying worker recovery could not rebuild it. */
export class ModelUnloadedError extends Error {
  readonly code: 'MODEL_UNLOADED_AFTER_CORE_ABORT' | 'MODEL_UNLOADED_AFTER_WORKER_FALLBACK';
  constructor(message?: string, options?: { cause?: unknown; code?: 'MODEL_UNLOADED_AFTER_WORKER_FALLBACK' });
}

export interface ModelTransferLengthError extends Error {
  readonly name: 'ModelTransferLengthError';
  readonly code: 'MODEL_TRANSFER_LENGTH_ERROR';
}

export type ModelStagingErrorCode =
  | 'MODEL_STAGING_ALLOCATION_FAILED'
  | 'MODEL_TENSOR_SIZE_LIMIT_EXCEEDED'
  | 'MODEL_STAGING_MOUNT_FAILED'
  | 'MODEL_STAGING_UNSUPPORTED'
  | 'MODEL_READ_FAILED'
  | 'MODEL_SOURCE_INVALID'
  | 'MODEL_SOURCE_UNSUPPORTED'
  | 'MODEL_SOURCE_SPLIT_UNSUPPORTED'
  | 'MODEL_SOURCE_CHANGED'
  | 'MODEL_SOURCE_BUSY';
/** Thrown when JS-backed model staging fails, is unsupported by the core, collides on mount, or exceeds the wasm32 4 GiB tensor limit. */
export class ModelStagingError extends Error {
  code: ModelStagingErrorCode;
  constructor(code: ModelStagingErrorCode, message: string);
}

export interface NextTokenScoreOptions {
  /** Token ids to score, in the order the result lists them. */
  candidates?: ArrayLike<number>;
  /** How many of the most probable tokens to return; 0 returns none. */
  topK?: number;
  /** Reuse the KV cache prefix shared with the previous prompt. Defaults to true. */
  reusePromptPrefix?: boolean;
}

export interface ScoredToken {
  token: number;
  /** The token's text as raw bytes; a piece may split a UTF-8 sequence. */
  bytes: Uint8Array;
  /** Natural-log probability; -Infinity when it is zero or a non-finite logit makes it undefined. */
  logprob: number;
}

export interface TokenLogprobs {
  /** The sampled token before UTF-8 decoding. */
  sampled: ScoredToken;
  /** Alternatives in descending logprob order, with lower token IDs first on ties. */
  top: ScoredToken[];
}

export interface NextTokenScores {
  candidates: ScoredToken[];
  top: ScoredToken[];
  promptTokens: number;
}

/**
 * Thrown when loading a multimodal projector overflows the bridge worker's call
 * stack on a CPU-loaded model.
 */
export class MultimodalWorkerUnsupportedError extends Error {
  readonly code: 'MULTIMODAL_WORKER_UNSUPPORTED';
  constructor();
}

/** Thrown when a worker script does not declare streamed PCM support. */
export class TextToSpeechStreamingUnsupportedError extends Error {
  readonly code: 'TTS_STREAMING_UNSUPPORTED';
  constructor();
}

export interface TextToSpeechCapabilities {
  apiVersion: number;
  supported: boolean;
  modelType: number;
  capabilities: number;
  supportsLanguage: boolean;
  supportsSpeakerReference: boolean;
  supportsIncrementalAudio: boolean;
  sampleRate: number;
  channels: number;
  reason: string;
}

export interface TextToSpeechProgress {
  state: number;
  promptTokensRemaining: number;
  framesGenerated: number;
  truncated: boolean;
  /** PCM decoded since the previous chunk, present only with streamAudio. */
  pcm?: Float32Array;
  /** Index of the first PCM sample in the utterance. */
  sampleOffset?: number;
  sampleRate?: number;
  channels?: number;
}

export interface TextToSpeechOptions {
  text: string;
  language?: string;
  speakerAudio?: Uint8Array | ArrayBuffer | ArrayLike<number>;
  promptBatchSize?: number;
  maxFrames?: number;
  topK?: number;
  topP?: number;
  minP?: number;
  temperature?: number;
  seed?: number;
  signal?: AbortSignal;
  /** Deliver PCM chunks via onProgress, which is required when enabled. */
  streamAudio?: boolean;
  onProgress?: (progress: TextToSpeechProgress) => void;
}

export interface TextToSpeechResult {
  /** Empty with streamAudio. In that case sampleCount is the streamed total. */
  pcm: Float32Array;
  sampleRate: number;
  channels: number;
  sampleCount: number;
  framesGenerated: number;
  truncated: boolean;
}

export interface DecisionCapabilities {
  apiVersion: number;
  supported: boolean;
  /** Why the loaded model cannot run decision heads; absent when supported. */
  reason?: string;
}

export interface DecisionHeadOptions {
  /** Laya `rl_agent_config.json` text; omit to read the head's `laya.config` metadata. */
  configJson?: string | null;
  /** Download progress of a URL head, in bytes. */
  onProgress?: (progress: { loaded: number; total: number }) => void;
}

export interface DecisionHeadInfo {
  apiVersion: number;
  handle: number;
  hiddenSize: number;
  clsToken: number;
  sepToken: number;
  maskToken: number;
  maskText: string;
  configJson: string;
  deviceName: string;
}

/** 0 = choice, 1 = score, 2 = noul. */
export type DecisionQuestionType = 0 | 1 | 2;

export interface DecisionSequence {
  tokens: Int32Array | readonly number[];
  /** Token indexes of the option markers, in option order. */
  markers: Int32Array | readonly number[];
  questionType: DecisionQuestionType;
}

export interface DecisionOutput {
  /** One raw logit per marker. */
  logits: Float32Array;
  actLogits: Float32Array;
}

/**
 * The `code` of every `getDecisionCapabilities`, `loadDecisionHead`,
 * `runDecision` and `freeDecisionHead` rejection; docs/api.md lists what each
 * means. The error keeps its type, name and message, so branch on `code`
 * rather than on the message.
 */
export type DecisionErrorCode =
  | 'head-lost' | 'no-model' | 'disposed' | 'cancelled' | 'busy' | 'context'
  | 'invalid-argument' | 'unsupported' | 'model' | 'inference' | 'invalid-state'
  | 'runtime';

export interface LoraAdapterCapabilities {
  apiVersion: number;
  supported: boolean;
  /** Why this bridge cannot load LoRA adapters; absent when supported. */
  reason?: string;
}

export interface LoraAdapterLoadOptions {
  /** Download progress of a URL adapter, in bytes. */
  progressCallback?: (progress: BridgeProgressEvent) => void;
  /** Cancels the download of a URL adapter. A load whose adapter already reached the runtime still completes. */
  signal?: AbortSignal;
  /** Read and store a URL adapter in the Cache API, as models are. Defaults to true. */
  useCache?: boolean;
  /** Cache API cache name for a URL adapter; defaults to the bridge's `cacheName`. */
  cacheName?: string;
}

export interface LoraAdapterInfo {
  /** Identifies the adapter until its model is unloaded or replaced. */
  handle: number;
}

export type ModelMetadata = Record<string, unknown>;

export interface StateIdentityInfo {
  runtimeBuild: string;
  sessionFormatVersion: number;
  contextSize: number;
  typeK: string;
  typeV: string;
  flashAttn: 'auto' | 'disabled' | 'enabled';
  nSeqMax: number;
  kvUnified: boolean;
  swaFull: boolean;
  ropeFreqBase: number;
  ropeFreqScale: number;
}

export interface StateLoadResult {
  tokens: number[];
}

export function enableBridgeWorkerHost(): void;

/**
 * Runtime-backed async operations use a per-instance FIFO queue. Queued aborts
 * skip dispatch without cancelling the active owner; `cancel` and `setLogLevel`
 * remain out of band; disposal rejects queued/new work while active work settles
 * first. See docs/api.md "Operation serialization".
 */
export type CoreMemoryVariant = 'wasm32' | 'memory64';
export type CoreThreadingMode = 'threaded' | 'single-thread';
export type CoreExecutionMode = 'worker' | 'main-thread';
export type CoreFallbackReason = 'unsupported' | 'timeout' | 'init_error';

export interface CorePreflightResult {
  variant: CoreMemoryVariant;
  threading: CoreThreadingMode;
  execution: CoreExecutionMode;
  fallback: boolean;
  fallbackReason: CoreFallbackReason | null;
  loaderUrl: string | null;
  wasmUrl: string | null;
  /**
   * The core reads a model on demand from a Blob, an OPFS file or a caller source
   * (JS model filesystem API version 5). Absent from a bridge before this flag.
   */
  externalModelReader?: boolean;
  /** This bridge can load a single GGUF from a caller-held Blob, File or file handle. */
  callerModelSource?: boolean;
  /**
   * This bridge accepts caller-held GGUF shard lists, projectors and draft models.
   * Requires the core's external reader and external draft loader, and worker support in worker mode.
   * Treat an absent field from an older bridge as unsupported.
   */
  callerModelSourceListsAndCompanions?: boolean;
  /**
   * The core can cancel an in-flight fetch-backed (WasmFS) model load through a shared cancel word.
   * `false` for an older or single-thread core. Absent from a bridge or worker before this flag.
   */
  remoteFetchAbort?: boolean;
  /**
   * The loaded core's build identity. Empty for an unidentified build, null for a core
   * without the export, and absent from a bridge or worker before this field.
   */
  buildIdentity?: string | null;
}

export type CoreAssetErrorCode = 'CORE_ASSET_UNAVAILABLE' | 'CORE_PREFLIGHT_UNSUPPORTED';
export type CoreAssetKind = 'loader' | 'wasm' | 'worker';

export interface CoreAssetErrorDetails {
  asset: CoreAssetKind;
  url?: string | null;
  httpStatus?: number | null;
  variant?: CoreMemoryVariant | null;
}

export class CoreAssetError extends Error {
  readonly code: CoreAssetErrorCode;
  readonly asset: CoreAssetKind;
  readonly url: string | null;
  readonly httpStatus: number | null;
  readonly variant: CoreMemoryVariant | null;
  constructor(code: CoreAssetErrorCode, message: string, details: CoreAssetErrorDetails);
}

export class LlamaWebGpuBridge {
  /** Release tag of the loaded JavaScript, `vMAJOR.MINOR.PATCH` or `bNNNN`. Development builds without a release tag return undefined. Available before constructing a bridge. */
  static readonly version: string | undefined;
  static supportsSafariAdaptiveGpu: boolean;
  /** `true` when `createCompletion` accepts `onUsage`. Bridges before v0.1.54 lack it; through v0.1.52 their worker mode rejects a function option with a `DataCloneError`. */
  static supportsCompletionUsage: boolean;
  /** The JavaScript bridge accepts `onTokenLogprobs`. Check `getCompletionCapabilities()` for runtime support. */
  static supportsTokenLogprobs: boolean;
  /** This bridge supports cache queries and opt-in projector caching. */
  static supportsModelCacheQuery: boolean;
  /** This bridge honors `jsBackedModelStaging` and validates worker/core staging support. */
  static supportsJsBackedModelStaging: boolean;
  static supportsCorePreflight: boolean;
  /** This bridge has `loadModelFromSource()`. The core must also report `externalModelReader` from `preflightCore()`. */
  static supportsCallerModelSource: boolean;
  /** This bridge can cancel a fetch-backed (WasmFS) model load while its network requests are in flight. See `cancelRemoteFetch`. */
  static supportsRemoteFetchAbort: boolean;
  /**
   * Cancels the fetch-backed load that issued `handle`. Callable from any thread; returns false for a malformed handle.
   * Once raised, that load and every earlier one stay cancelled. A load that already finished is unaffected.
   */
  static cancelRemoteFetch(handle: RemoteFetchCancelHandle): boolean;

  constructor(config?: LlamaWebGpuBridgeConfig);

  /**
   * Initializes the selected core before model transfer. Wasm and transient core initialization failures can be retried.
   * The browser caches a failed loader import by URL. To retry that import, reload the page or use a different loader URL.
   */
  preflightCore(): Promise<CorePreflightResult>;
  /** Can reject with `ModelTransferLengthError` if transfer length validation fails. */
  loadModelFromUrl(url: string | string[], options?: LoadModelOptions): Promise<unknown>;
  /**
   * Loads one GGUF or the full ordered list of its shards as Blobs, Files or file handles.
   * The core reads it on demand and never copies it, so the caller must keep the source valid, and a
   * handle unchanged, while a model loaded from it can be reloaded. The bridge never writes to or closes
   * the caller's handle.
   *
   * A `Blob` or `File` is a snapshot. A handle is a live file. In a worker the bridge keeps an exclusive
   * sync access handle on an OPFS file for as long as a model loaded from it exists, so the file cannot be
   * written then (`MODEL_SOURCE_BUSY` if another context already holds one). Otherwise (main thread, a
   * handle outside OPFS) the bridge compares size, `lastModified` and a sampled content fingerprint at
   * every open and after the native load, and an in-place edit that keeps all of them (including one
   * between the sampled stripes) is not detected.
   *
   * Rejects with `ModelStagingError` (`MODEL_SOURCE_INVALID`, `MODEL_SOURCE_UNSUPPORTED`,
   * `MODEL_SOURCE_SPLIT_UNSUPPORTED`, `MODEL_SOURCE_CHANGED`, `MODEL_SOURCE_BUSY` or `MODEL_READ_FAILED`).
   */
  loadModelFromSource(source: ModelFileSource | readonly ModelFileSource[], options?: LoadModelFromSourceOptions): Promise<unknown>;
  prefetchModelToCache(url: string | string[], options?: LoadModelOptions): Promise<unknown>;
  evictModelFromCache(url: string | string[], options?: Record<string, unknown>): Promise<unknown>;
  /**
   * Reports whether the named cache holds a committed record for every model URL.
   * A WebKit manifest or a whole-body entry counts. The query leaves Cache Storage
   * unchanged and does not consume response bodies or verify individual parts.
   * A later cache-enabled load can recover missing or damaged parts from the network.
   */
  isModelCached(url: string | string[], options?: ModelCacheQueryOptions): Promise<boolean>;

  createCompletion(prompt: string, options?: CompletionOptions): Promise<string>;
  getCompletionCapabilities(): Promise<CompletionCapabilities>;
  /** Loads a draft GGUF by URL or caller source, replacing any draft. A model load unloads it. */
  loadDraftModel(source: string | ModelFileSource, options?: DraftModelLoadOptions): Promise<DraftModelInfo>;
  unloadDraftModel(): Promise<void>;
  tokenize(text: string, addSpecial?: boolean): Promise<number[]>;
  detokenize(tokens: number[] | ArrayLike<number>, special?: boolean): Promise<string>;
  applyChatTemplate(
    messages: Array<Record<string, unknown>>,
    addAssistant?: boolean,
    customTemplate?: string | null,
  ): Promise<string>;

  getStateIdentity(): Promise<StateIdentityInfo | null>;
  stateSaveFile(path: string, tokens?: number[] | ArrayLike<number>): Promise<true>;
  stateLoadFile(path: string, tokenCapacity?: number): Promise<StateLoadResult>;
  stateSaveBytes(tokens?: number[] | ArrayLike<number>): Promise<Uint8Array>;
  stateLoadBytes(bytes: Uint8Array | ArrayBuffer | ArrayLike<number>, tokenCapacity?: number): Promise<StateLoadResult>;

  getRerankingCapabilities(): Promise<RerankingCapabilities>;
  createRerankingContext(): Promise<void>;
  rerank(query: string, documents: string[]): Promise<RerankOutput>;
  getEmbeddingCapabilities(): Promise<EmbeddingCapabilities>;
  /** A parts array produces one pooled vector. No template or task prefix is inserted. */
  embed(input: EmbedInput, options?: EmbedOptions): Promise<number[]>;
  embedBatch(inputs: EmbedInput[], options?: EmbedOptions): Promise<number[][]>;
  scoreNextToken(prompt: string, options?: NextTokenScoreOptions): Promise<NextTokenScores>;

  /** Loads a projector by URL or caller source. Can reject with `ModelTransferLengthError` if a URL transfer fails length validation. */
  loadMultimodalProjector(source: string | ModelFileSource, options?: MultimodalProjectorLoadOptions): Promise<unknown>;
  unloadMultimodalProjector(): Promise<unknown>;
  supportsVision(): boolean;
  supportsAudio(): boolean;
  /** `true` when a fetch-backed model load can be cancelled through this instance: in direct mode, `false` only for a loaded core that cannot cancel it (older or single-thread); in worker mode, once the worker declares it (false until it is ready) and unless its loaded core cannot. */
  supportsRemoteFetchAbort(): boolean;
  getTextToSpeechCapabilities(): Promise<TextToSpeechCapabilities>;
  synthesizeSpeech(options: TextToSpeechOptions): Promise<TextToSpeechResult>;
  getDecisionCapabilities(): Promise<DecisionCapabilities>;
  loadDecisionHead(
    source: string | ArrayBuffer | ArrayBufferView,
    options?: DecisionHeadOptions,
  ): Promise<DecisionHeadInfo>;
  runDecision(handle: number, sequences: readonly DecisionSequence[]): Promise<DecisionOutput[]>;
  freeDecisionHead(handle: number): Promise<void>;
  getLoraAdapterCapabilities(): Promise<LoraAdapterCapabilities>;
  loadLoraAdapter(
    source: string | ArrayBuffer | ArrayBufferView,
    options?: LoraAdapterLoadOptions,
  ): Promise<LoraAdapterInfo>;
  setLoraAdapter(handle: number, scale?: number): Promise<void>;
  removeLoraAdapter(handle: number): Promise<void>;
  clearLoraAdapters(): Promise<void>;

  getModelMetadata(): ModelMetadata | null;
  getContextSize(): number;
  isGpuActive(): boolean;
  getBackendName(): string;
  setLogLevel(level: string | number): void;
  cancel(): void;
  dispose(): Promise<void>;
}

declare global {
  interface Window {
    LlamaWebGpuBridge?: typeof LlamaWebGpuBridge;
  }
}
