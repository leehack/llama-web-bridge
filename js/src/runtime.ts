// Direct (same-thread) runtime that drives the Emscripten core.

import { missingRerankingCapability, missingRerankingModel, noRerankingModel, RerankingError, rerankingCapabilitiesFrom,
  rerankingCoreError, snapshotRerank } from './internal/reranking.ts';
import type { RerankingProgress } from './internal/reranking.ts';
import type { RerankOutput, RerankingCapabilities, RerankingInputSize } from './llama_webgpu_bridge.d.ts';
import { createAbortError, throwIfAborted } from './internal/abort.ts';
import {
  GENERATION_ALREADY_ACTIVE_MESSAGE,
  GENERATION_ALREADY_ACTIVE_RC,
  PROJECTOR_LOAD_FAILED_TEXT,
  defaultModelCacheName,
} from './internal/constants.ts';
import {
  NO_COMPLETION_CAPABILITIES,
  completionCapabilitiesFrom,
  requireCompletionCapabilities,
  requireListedStrategies,
  resolveCompletionSamplingOptions,
} from './internal/completion_options.ts';
import { importCoreFactory, MissingCoreFactoryExportError, resolveCoreLoaderUrl } from './internal/core_loader.ts';
import { CoreAssetError, createCoreAssetUrlRedactor, hasMemory64Candidate, probeUnavailableCoreAsset, resolveCoreInitTimeoutMs } from './internal/core_preflight.ts';
import { isBridgeResolvedAsset, resolveCoreAssets } from './default_assets.ts';
import type { BridgeConfig } from './default_assets.ts';
import {
  DECISION_API_VERSION,
  decisionCoreStatusCode,
  decisionError,
  decisionHandleFrom,
  decodeDecisionOutputs,
  encodeDecisionSequences,
  invalidDecisionArgument,
  withDecisionErrorCode,
} from './internal/decision.ts';
import {
  captureResumeIdentity,
  classifyResumeResponse,
  createModelTransferLengthError,
  drainResponseWithProgress,
  ensureFsDirectory,
  hasReadableResponseStream,
  inferResponseTotalBytes,
  isRetryableStreamNetworkError,
  sumProgressValues,
  deleteModelCacheParts,
  hasCommittedModelCacheManifest,
  ModelCacheEntryError,
  openModelCacheParts,
  pruneCachedModelSizes,
  readCachedModelPartsSize,
  readCachedModelSize,
  requireNonemptyPrefetchResponse,
  startModelCachePartStore,
  startModelCacheStore,
  unlinkFsFile,
  writeResponseToFsFileWithProgress,
} from './internal/download.ts';
import {
  canPostSharedMemory,
  capSafariGpuLayers,
  defaultGpuLayers,
  describeWebGpuUnavailable,
  isAppleSafariUserAgent,
  isWebKitUserAgent,
  isMemory64Unsupported,
  isSafariUserAgent,
  safariDefaultMaxGpuLayers,
} from './internal/environment.ts';
import {
  guardCore, isCoreInputTooLargeError, isCoreRetired, ModelUnloadedError, releaseCore, retireCore, unguardedCore,
} from './internal/core_guard.ts';
import {
  projectorMetadata, publishSharedCoreProjectorState, publishSharedCoreState, publishSharedCoreUnloaded,
  readSharedCoreState,
} from './internal/shared_core_state.ts';
import { CrossOriginIsolationError, SingleThreadCoreError } from './internal/isolation.ts';
import { BlobWorkerBlockedError, PTHREAD_WORKER_HOOK, createPthreadWorkerStart } from './internal/worker_start.ts';
import type { PthreadWorkerStart, WorkerStartMode } from './internal/worker_start.ts';
import { INTERNAL_WORKER_START } from './worker_protocol.ts';
import type { WorkerBridgeConfig } from './worker_protocol.ts';
import { decodeImageBytesToRgb } from './internal/image.ts';
import {
  EmbeddingError, EMPTY_EMBEDDING_CAPABILITIES, EMBEDDING_MEDIA_MARKER,
  EMBED_BATCH_PROGRESS_OPTION, embeddingAssetVersion, embeddingCapabilitiesFrom, embeddingCoreError,
  missingEmbeddingCapability, requireEmbeddingModalities, snapshotEmbedInput,
} from './internal/embedding.ts';
import { logLevelForName, logThresholdForConfiguredLevel } from './internal/logging.ts';
import {
  LORA_API_VERSION,
  LORA_LOAD_ABORT_MESSAGE,
  loraHandleFrom,
  loraScaleFrom,
} from './internal/lora.ts';
import {
  basenameFromUrl,
  cloneModelSource,
  expandModelShardUrls,
  hasModelSource,
  normalizeAbsoluteUrl,
} from './internal/model_source.ts';
import {
  ModelStagingError,
  effectiveOffloadedGpuLayers,
  isJsAllocationError,
  isSupportedJsModelStagingApiVersion,
  isWasm32TensorLimitText,
  jsBackedStagingMode,
  missingJsModelStagingExports,
  shouldUseHeapResidentStaging,
  supportsExternalModelReader,
  supportsHeapResidentStaging,
  supportsJsBackedStaging,
} from './internal/model_staging.ts';
import {
  callerModelShardUrls,
  inspectCallerModel,
  isCallerModelSource,
  isCallerModelSourceList,
  openCallerModelSource,
} from './internal/caller_model_source.ts';
import type {
  CallerModelSource, CallerModelSources, CallerSourceOptions, CallerSplitShard, OpenedCallerModelSource,
} from './internal/caller_model_source.ts';
import { ExternalReadRetry, externalReadFailure, openCachedExternalModel } from './internal/external_model_source.ts';
import type { ExternalModelReader } from './internal/external_model_reader.ts';
import { createOpfsModelDownload, evictOpfsModel, hasOpfsModel, OpfsWriteError } from './internal/opfs_model_store.ts';
import type { OpfsModelDownload } from './internal/opfs_model_store.ts';
import { nextTokenCandidateIds, scoredTokensFrom, tokenLogprobsFrom } from './internal/next_token_scores.ts';
import { REMOTE_FETCH_CANCEL_UNAVAILABLE_NOTE } from './internal/remote_fetch.ts';
import {
  parseBooleanFlag,
  parseEnumValue,
  parseInteger,
  parseOptionalBooleanFlag,
  parsePositiveInteger,
  parsePositiveNumber,
} from './internal/parse.ts';
import {
  buildPromptFromMessages,
  looksLikeCorruptedGeneration,
  trimUnstableUtf8Tail,
} from './internal/text.ts';
import { bufferSourceBytes, isInt32, toFloat32Array, toUint8Array } from './internal/typed_values.ts';
import { TEXT_TO_SPEECH_CANCELLED, withTextToSpeechStreaming } from './internal/text_to_speech.ts';
import type { ResolvedGrammarOptions, ResolvedSpeculativeOptions } from './internal/completion_options.ts';
import type { DirectFileChunkWriter, ProgressCallback, ResumeIdentity } from './internal/download.ts';
import type { EmbedBatchProgressHook } from './internal/embedding.ts';
import type { ModelSource } from './internal/model_source.ts';
import type { CcallArg, CcallArgType, LlamaCoreModule, LogMethod, TextBytesExport } from './internal/types.ts';
import type {
  CompletionCapabilities,
  CompletionFinishReason,
  CompletionOptions,
  CoreFallbackReason,
  CorePreflightResult,
  DecisionCapabilities,
  DecisionHeadInfo,
  DecisionHeadOptions,
  DraftModelInfo,
  DraftModelLoadOptions,
  EmbedOptions,
  EmbedInput,
  EmbeddingCapabilities,
  LoadModelOptions,
  LoraAdapterCapabilities,
  LoraAdapterInfo,
  LoraAdapterLoadOptions,
  ModelCacheQueryOptions,
  MultimodalProjectorLoadOptions,
  NextTokenScoreOptions,
  RemoteFetchCancelHandle,
  StateIdentityInfo,
  TextToSpeechOptions,
  TextToSpeechProgress,
} from './llama_webgpu_bridge.d.ts';

// The optional `logger` config entry: any subset of the console methods.
type BridgeLogger = Partial<Record<LogMethod, (message: unknown) => void>>;

type ModelCacheStoreOutcome = 'stored' | 'store_failed';

function isModelCacheUrl(url: string): boolean {
  return /^https?:\/\//i.test(url);
}

// Cache stores still being written from a response the caller is reading.
const cachedModelSizes = new WeakMap<Response, number>();
const pendingModelCacheStores = new WeakMap<Response, Promise<ModelCacheStoreOutcome>>();
// Responses whose chunks a cache tee also reads.
const teedModelResponses = new WeakSet<Response>();

const SAFARI_EMBEDDING_PROBE_MAX_COSINE = 0.999;
const SAFARI_EMBEDDING_PROBE_MIN_COMPONENT = 0.001;

type SafariGpuProbeResult = 'passed' | 'failed' | 'skipped';

class EmbeddingInputTooLongError extends Error {}

// Fetch and cache knobs read from a load, prefetch or request options bag.
// Callers may pass anything, so each value is coerced where it is read.
// Load options as the bridge passes them: a null signal means none.
export type RuntimeLoadModelOptions = {
  [K in keyof LoadModelOptions as K extends 'signal' ? never : K]: LoadModelOptions[K];
} & { signal?: AbortSignal | null };

type RuntimeProjectorLoadOptions = MultimodalProjectorLoadOptions & CallerSourceOptions;
type RuntimeDraftLoadOptions = DraftModelLoadOptions & CallerSourceOptions;
type StagedCallerSource = OpenedCallerModelSource & { hold: ExternalModelReader | null };

function closeCallerSourceHold(hold: ExternalModelReader | null) {
  try {
    hold?.close();
  } catch (_) {
    // The handle is already unusable.
  }
}

// Primitive native inputs already resolved for the loaded model. Keep native
// sentinels (notably kvUnified=-1 and GPU batch sizes of zero) out of the
// public option parser on a recovery reload.
type ResolvedLoadState = Pick<LlamaWebGpuBridgeRuntime,
  | '_nCtx' | '_threads' | '_threadsBatch' | '_nBatch' | '_nUbatch'
  | '_nSeqMax' | '_useMmap' | '_useMmapDisabled' | '_useMlock' | '_flashAttention'
  | '_cacheTypeK' | '_cacheTypeV' | '_kvUnified'
  | '_ropeFrequencyBase' | '_ropeFrequencyScale' | '_splitMode' | '_mainGpu'
  | '_loadMtp' | '_speculativeRollbackTokenMax'>;

interface TransferOptions {
  cacheName?: unknown;
  fetchTimeoutMs?: unknown;
  streamChunkTimeoutMs?: unknown;
  remoteFetchThresholdBytes?: unknown;
  remoteFetchChunkBytes?: unknown;
  forceRemoteFetchBackend?: unknown;
}

// A model shard request: the load options plus the resume/stream controls
// the loader adds per attempt.
interface CachedModelResponseOptions extends RuntimeLoadModelOptions {
  readDecodedCacheSize?: boolean;
  requireReadableStream?: boolean;
  requestHeaders?: Record<string, string> | null;
}

// LoRA load options as the bridge passes them: a null signal means none, and
// the fetch knobs a model load reads are honoured too.
type RuntimeLoraAdapterLoadOptions = {
  [K in keyof LoraAdapterLoadOptions as K extends 'signal' ? never : K]: LoraAdapterLoadOptions[K];
} & { signal?: AbortSignal | null } & TransferOptions;

// Per-request image downscale limits; they override the configured ones.
interface MediaImageLimitOptions {
  disableImageDownscale?: unknown;
  mediaMaxImagePixels?: unknown;
  mediaMaxImageEdge?: unknown;
}

// Completion options as the runtime reads them: the public ones, the media
// limits, the chunk size a CPU-fallback reload reuses, and the recursion guard
// a recovery retry sets.
interface RuntimeCompletionOptions extends CompletionOptions, MediaImageLimitOptions {
  remoteFetchChunkBytes?: unknown;
  _llamadartGenerationRecoveryAttempted?: boolean;
}

// A multimodal part as received. Parts are not validated upstream, so every
// field is read defensively.
interface MediaPartInput {
  type?: unknown;
  bytes?: unknown;
  samples?: unknown;
  url?: unknown;
  width?: unknown;
  height?: unknown;
}

// What a ranged probe learns about a remote model before a fetch-backed load.
interface RemoteFetchProbe {
  resolvedUrl: string | null;
  sizeBytes: number | null;
}

const textEncoder = new TextEncoder();
// A core can outlive a bridge and retain its staging mounts.
const jsStagingMountCounters = new WeakMap<LlamaCoreModule, number>();
const MAX_JS_STAGING_PATH_PROBES = 64;
const REMOTE_FETCH_ABORT_MESSAGE = 'Model load was cancelled.';
const REMOTE_FETCH_CANCELLED_RC = -8;
const WASMFS_EEXIST = 20;
const WASMFS_ENOENT = 44;
const CORE_INIT_ABANDONED_MESSAGE = 'Bridge core initialization was abandoned';

let nextRuntimeId = 1;

export class LlamaWebGpuBridgeRuntime {
  declare readonly _runtimeId: number;
  declare _config: BridgeConfig;
  declare _core: LlamaCoreModule | null;
  declare _ownsCore: boolean;
  declare _backendLabels: string[];
  declare _gpuActive: boolean;
  declare _modelPath: string | null;
  declare _modelPaths: string[];
  declare _ownedModelPaths: string[];
  declare _ownedModelMount: { mountPath: string; mountId: number } | null;
  declare _modelFilesUseJsStaging: boolean;
  declare _jsBackedStagingMounted: boolean;
  declare _activeJsStagingMounts: Map<string, number>;
  declare _failedUnmountJsStagingMounts: Map<string, number>;
  declare _modelBytes: number;
  declare _mmProjPath: string | null;
  declare _ownedMmProjPath: string | null;
  declare _ownedMmProjMount: { mountPath: string; mountId: number } | null;
  declare _mmProjUsesJsStaging: boolean;
  declare _mmSupportsVision: boolean;
  declare _mmSupportsAudio: boolean;
  declare _mediaFileCounter: number;
  declare _stateFileCounter: number;
  declare _decisionFileCounter: number;
  declare _loraFileCounter: number;
  declare _loraAdaptersLoaded: boolean;
  declare _stagedMediaPaths: string[];
  declare _nCtx: number;
  declare _abortRequested: boolean;
  declare _textToSpeechActive: boolean;
  declare _textToSpeechDone: Promise<void> | null;
  declare _resolveTextToSpeechDone: (() => void) | null;
  declare _runtimeNotes: string[];
  declare _startNotes: string[];
  declare _pthreadStart: WorkerStartMode;
  declare _pendingPthreadStarts: Set<PthreadWorkerStart>;
  declare _pthreadStartGeneration: number;
  declare _coreInitAbandonWaiters: Set<() => void>;
  declare _threadPoolSizeHint: number | null;
  declare _threads: number;
  declare _threadsBatch: number;
  declare _nBatch: number;
  declare _nUbatch: number;
  declare _nGpuLayers: number;
  declare _effectiveGpuLayers: number;
  declare _nSeqMax: number;
  declare _useMmap: boolean;
  declare _useMlock: boolean;
  declare _useMmapDisabled: boolean;
  declare _externalModelLoad: boolean;
  declare _jsModelStagingApiVersion: number;
  declare _flashAttention: number;
  declare _cacheTypeK: number;
  declare _cacheTypeV: number;
  declare _kvUnified: number;
  declare _ropeFrequencyBase: number;
  declare _ropeFrequencyScale: number;
  declare _splitMode: number;
  declare _mainGpu: number;
  declare _loadMtp: boolean;
  declare _speculativeRollbackTokenMax: number;
  declare _isSafari: boolean;
  declare _isAppleSafari: boolean;
  declare _isWebKit: boolean;
  declare _safariDefaultMaxGpuLayers: number;
  declare _coreVariant: string;
  declare _corePreflight: CorePreflightResult | null;
  declare _coreRetired: boolean;
  declare _onCoreRetired: ((runtime: LlamaWebGpuBridgeRuntime, cause: unknown) => void) | null;
  declare _onCoreCaps: ((remoteFetchAbort: boolean) => void) | null;
  declare _memory64FallbackReason: string | null;
  declare _preferMemory64: boolean;
  declare _modelSource: string;
  declare _modelCacheState: string;
  declare _modelCacheName: string;
  declare _loadedModelUrl: ModelSource | null;
  declare _rerankingContext: boolean;
  declare _loadedCallerSource: CallerModelSources | null;
  declare _callerSourceHolds: ExternalModelReader[];
  declare _mmProjSourceUrl: string | null;
  declare _mmProjSourceOptions: RuntimeProjectorLoadOptions | undefined;
  declare _mmProjCallerSourceHold: ExternalModelReader | null;
  declare _draftModel: { url: string; options: RuntimeDraftLoadOptions; info: DraftModelInfo } | null;
  declare _draftCallerSourceHold: ExternalModelReader | null;
  declare _speculativeFileCounter: number;
  declare _suppressedWarmupWarningCount: number;
  declare _didReportWarmupWarningSuppression: boolean;
  declare _remoteFetchThresholdBytes: number;
  declare _remoteFetchChunkBytes: number;
  declare _mediaMaxImagePixels: number;
  declare _mediaMaxImageEdge: number;
  declare _disableImageDownscale: boolean;
  declare _activeTransferAbortController: AbortController | null;
  declare _remoteFetchProbeAbortController: AbortController | null;
  declare _lastCoreErrorText: string;
  declare _lastCoreErrorHint: string;
  declare _logLevel: number;

  constructor(config: WorkerBridgeConfig = {}) {
    this._runtimeId = nextRuntimeId++;
    this._config = config;
    this._core = null;
    this._corePreflight = null;
    this._ownsCore = false;
    this._backendLabels = [];
    this._gpuActive = false;
    this._modelPath = null;
    this._modelPaths = [];
    this._ownedModelPaths = [];
    this._ownedModelMount = null;
    this._modelFilesUseJsStaging = false;
    this._jsBackedStagingMounted = false;
    this._activeJsStagingMounts = new Map();
    this._failedUnmountJsStagingMounts = new Map();
    this._modelBytes = 0;
    this._mmProjPath = null;
    this._ownedMmProjPath = null;
    this._ownedMmProjMount = null;
    this._mmProjUsesJsStaging = false;
    this._mmSupportsVision = false;
    this._mmSupportsAudio = false;
    this._mediaFileCounter = 0;
    this._stateFileCounter = 0;
    this._decisionFileCounter = 0;
    this._loraFileCounter = 0;
    this._loraAdaptersLoaded = false;
    this._stagedMediaPaths = [];
    this._nCtx = 4096;
    this._abortRequested = false;
    this._textToSpeechActive = false;
    this._textToSpeechDone = null;
    this._resolveTextToSpeechDone = null;
    this._runtimeNotes = [];
    const workerStart = config[INTERNAL_WORKER_START];
    this._startNotes = workerStart === 'direct' || workerStart === 'blob' ? [`worker_start:${workerStart}`] : [];
    this._pthreadStart = 'direct';
    this._pendingPthreadStarts = new Set();
    this._pthreadStartGeneration = 0;
    this._coreInitAbandonWaiters = new Set();
    this._threadPoolSizeHint = Number(config.threadPoolSize) > 0
      ? Math.max(1, Math.trunc(Number(config.threadPoolSize)))
      : null;
    const requestedThreads = Number(config.threads) > 0
      ? Number(config.threads)
      : this._resolveAutoThreadCount();
    this._threads = this._capThreadsToPool(requestedThreads);
    const requestedThreadsBatch = Number(config.threadsBatch) > 0
      ? Number(config.threadsBatch)
      : this._threads;
    this._threadsBatch = this._capThreadsToPool(
      requestedThreadsBatch,
      { noteTag: 'threads_batch_capped_pool' },
    );
    this._nBatch = Number(config.nBatch) > 0
      ? Math.max(32, Math.trunc(Number(config.nBatch)))
      : 0;
    this._nUbatch = Number(config.nUbatch) > 0
      ? Math.max(32, Math.trunc(Number(config.nUbatch)))
      : 0;
    const userAgent = this._config.userAgent ?? globalThis.navigator?.userAgent ?? '';
    this._nGpuLayers = Number.isFinite(config.nGpuLayers)
      ? Number(config.nGpuLayers)
      : defaultGpuLayers(userAgent);
    this._effectiveGpuLayers = this._nGpuLayers;
    this._nSeqMax = 0;
    this._useMmap = false;
    this._useMlock = false;
    this._useMmapDisabled = false;
    this._externalModelLoad = false;
    this._jsModelStagingApiVersion = 0;
    this._flashAttention = -1;
    this._cacheTypeK = 1;
    this._cacheTypeV = 1;
    this._kvUnified = -1;
    this._ropeFrequencyBase = 0;
    this._ropeFrequencyScale = 0;
    this._splitMode = -1;
    this._mainGpu = -1;
    this._loadMtp = false;
    this._speculativeRollbackTokenMax = 0;
    this._isSafari = isSafariUserAgent(userAgent);
    this._isAppleSafari = isAppleSafariUserAgent(userAgent);
    this._isWebKit = isWebKitUserAgent(userAgent);
    this._safariDefaultMaxGpuLayers = safariDefaultMaxGpuLayers(userAgent);
    this._coreVariant = 'uninitialized';
    this._coreRetired = false;
    this._onCoreRetired = null;
    this._onCoreCaps = null;
    this._memory64FallbackReason = null;
    this._preferMemory64 = this._config.preferMemory64 !== false;
    this._modelSource = 'network';
    this._modelCacheState = 'disabled';
    this._modelCacheName = defaultModelCacheName;
    this._loadedModelUrl = null;
    this._rerankingContext = false;
    this._loadedCallerSource = null;
    this._callerSourceHolds = [];
    this._mmProjSourceUrl = null;
    this._mmProjSourceOptions = undefined;
    this._mmProjCallerSourceHold = null;
    this._draftCallerSourceHold = null;
    this._draftModel = null;
    this._speculativeFileCounter = 0;
    this._suppressedWarmupWarningCount = 0;
    this._didReportWarmupWarningSuppression = false;
    this._remoteFetchThresholdBytes = Number(config.remoteFetchThresholdBytes) > 0
      ? Number(config.remoteFetchThresholdBytes)
      : 1900 * 1024 * 1024;
    this._remoteFetchChunkBytes = Number(config.remoteFetchChunkBytes) > 0
      ? Number(config.remoteFetchChunkBytes)
      : 16 * 1024 * 1024;
    this._mediaMaxImagePixels = Number(config.mediaMaxImagePixels) > 0
      ? Math.max(65536, Math.min(33554432, Math.trunc(Number(config.mediaMaxImagePixels))))
      : (1024 * 1024);
    this._mediaMaxImageEdge = Number(config.mediaMaxImageEdge) > 0
      ? Math.max(64, Math.min(16384, Math.trunc(Number(config.mediaMaxImageEdge))))
      : 1280;
    this._disableImageDownscale = config.disableImageDownscale === true;
    this._activeTransferAbortController = null;
    this._remoteFetchProbeAbortController = null;
    this._lastCoreErrorText = '';
    this._lastCoreErrorHint = '';
    this._logLevel = Number.isFinite(config.logLevel)
      ? Math.max(0, Math.min(4, Math.trunc(config.logLevel as number)))
      : 2;
  }

  static supportsSafariAdaptiveGpu = true;

  _pushRuntimeNote(note: string) {
    if (typeof note !== 'string' || note.length === 0) {
      return;
    }

    if (!Array.isArray(this._runtimeNotes)) {
      this._runtimeNotes = [];
    }

    if (!this._runtimeNotes.includes(note)) {
      this._runtimeNotes.push(note);
    }
  }

  _detectThreadPoolSizeFromCore() {
    if (!this._coreSupportsPthreads()) {
      return 1;
    }

    const core = this._core;
    if (!core || typeof core !== 'object') {
      return null;
    }

    try {
      if (typeof core.ccall === 'function') {
        const compiledPoolSize = Number(
          core.ccall('llamadart_webgpu_pthread_pool_size', 'number', [], []),
        );
        if (Number.isFinite(compiledPoolSize) && compiledPoolSize > 0) {
          return Math.max(1, Math.trunc(compiledPoolSize));
        }
      }
    } catch (_) {
      // Ignore lookup failures and fall back to runtime heuristics.
    }

    try {
      const pThread = core.PThread;
      if (!pThread || typeof pThread !== 'object') {
        return null;
      }

      const unused = Array.isArray(pThread.unusedWorkers)
        ? pThread.unusedWorkers.length
        : 0;
      const running = Array.isArray(pThread.runningWorkers)
        ? pThread.runningWorkers.length
        : 0;
      const total = unused + running;
      return total > 0 ? total : null;
    } catch (_) {
      return null;
    }
  }

  _coreSupportsPthreads() {
    const core = this._core;
    if (!core || typeof core !== 'object') {
      return false;
    }

    try {
      if (typeof core.ccall === 'function') {
        const compiledWithPthreads = Number(
          core.ccall('llamadart_webgpu_supports_pthreads', 'number', [], []),
        );
        if (Number.isFinite(compiledWithPthreads)) {
          return compiledWithPthreads !== 0;
        }
      }
    } catch (_) {
      // Ignore lookup failures and fall back to runtime heuristics.
    }

    try {
      const wasmBuffer = core.wasmMemory?.buffer;
      if (
        typeof SharedArrayBuffer === 'function'
        && wasmBuffer instanceof SharedArrayBuffer
      ) {
        return true;
      }
    } catch (_) {
      // Ignore wasmMemory inspection failures and fall back.
    }

    try {
      const heapBuffer = core.HEAP8?.buffer || core.HEAPU8?.buffer;
      if (
        typeof SharedArrayBuffer === 'function'
        && heapBuffer instanceof SharedArrayBuffer
      ) {
        return true;
      }
    } catch (_) {
      // Ignore HEAP buffer inspection failures and fall back.
    }

    try {
      const pThread = core.PThread;
      if (!pThread || typeof pThread !== 'object') {
        return false;
      }

      return Array.isArray(pThread.unusedWorkers)
        || Array.isArray(pThread.runningWorkers)
        || typeof pThread.allocateUnusedWorker === 'function';
    } catch (_) {
      return false;
    }
  }

  _syncThreadPoolSizeHintFromCore() {
    const detected = this._detectThreadPoolSizeFromCore();
    if (!Number.isFinite(detected) || detected! <= 0) {
      return;
    }

    this._threadPoolSizeHint = Math.max(1, Math.trunc(detected!));
  }

  _resolveAutoThreadCount() {
    const hardwareThreads = Number(globalThis.navigator?.hardwareConcurrency);
    if (Number.isFinite(hardwareThreads) && hardwareThreads > 0) {
      return Math.max(1, Math.min(8, Math.trunc(hardwareThreads)));
    }

    return 4;
  }

  _capThreadsToPool(candidate: number, { noteTag = 'threads_capped_pool' }: { noteTag?: string } = {}) {
    let resolved = Number(candidate);
    if (!Number.isFinite(resolved) || resolved <= 0) {
      resolved = 1;
    }

    resolved = Math.max(1, Math.trunc(resolved));
    const poolSize = Number(this._threadPoolSizeHint);
    if (Number.isFinite(poolSize) && poolSize > 0 && resolved > poolSize) {
      if (noteTag) {
        this._pushRuntimeNote(`${noteTag}:${poolSize}`);
      }
      return poolSize;
    }

    return resolved;
  }

  _isVerboseWarmupWarning(text: string) {
    const lowered = String(text || '').toLowerCase();
    if (lowered.length === 0) {
      return false;
    }

    if (lowered.includes('warmup:')) {
      return true;
    }
    if (lowered.includes('please report this on github as an issue')) {
      return true;
    }
    if (lowered.includes('warning: ref:')) {
      return true;
    }
    if (lowered.includes('github.com/ggml-org/llama.cpp/pull/')) {
      return true;
    }
    if (lowered.includes('****************')) {
      return true;
    }

    return false;
  }

  _emitSuppressedWarmupWarningSummaryIfNeeded() {
    if (this._suppressedWarmupWarningCount <= 0) {
      return;
    }

    if (this._logLevel <= 2) {
      this._emitLogger(
        'log',
        `info: suppressed ${this._suppressedWarmupWarningCount} verbose warmup log lines (set bridge/runtime log level to Debug to inspect full warmup trace).`,
      );
    }
    this._suppressedWarmupWarningCount = 0;
  }

  _shouldAttemptGenerationRecovery(
    errorText: string,
    options: RuntimeCompletionOptions = {},
    generated = 0,
  ) {
    if (generated > 0) {
      return false;
    }

    if (this._effectiveGpuLayers <= 0) {
      return false;
    }

    if (this._coreVariant !== 'wasm64') {
      return false;
    }

    if (!hasModelSource(this._loadedModelUrl)) {
      return false;
    }

    if (options._llamadartGenerationRecoveryAttempted === true) {
      return false;
    }

    if (Array.isArray(options.parts) && options.parts.length > 0) {
      return false;
    }

    const lowered = String(errorText || '').toLowerCase();
    if (lowered.includes('failed to decode')) {
      return true;
    }
    if (lowered.includes('failed to compute graph')) {
      return true;
    }
    if (lowered.includes('ggml_backend_sched_graph_compute_async failed')) {
      return true;
    }

    return false;
  }

  _isContextLimitGenerationError(errorText = '') {
    const lowered = [
      String(errorText || ''),
      String(this._lastCoreErrorText || ''),
      String(this._lastCoreErrorHint || ''),
    ]
      .join(' ')
      .toLowerCase();

    return (
      lowered.includes('failed to find a memory slot for batch')
      || lowered.includes('failed to prepare attention batches')
      || lowered.includes('context overflow')
      || lowered.includes('context full')
      || lowered.includes('kv cache full')
      || lowered.includes('insufficient kv')
      || lowered.includes('no kv slot')
    );
  }

  async _recoverGenerationWithCpuFallback(options: RuntimeCompletionOptions = {}) {
    const modelUrl = cloneModelSource(this._loadedModelUrl);
    if (!hasModelSource(modelUrl)) {
      return false;
    }
    // A reload frees the model's LoRA adapters, so the retry would silently
    // generate without them.
    if (this._loraAdaptersLoaded) {
      this._runtimeNotes.push('generation_recovery_cpu_skipped_lora');
      return false;
    }

    this._runtimeNotes.push('generation_recovery_cpu_attempt');
    this._emitLogger(
      'warn',
      'warning: generation failed on wasm64/WebGPU; retrying by reloading model with CPU fallback for stability.',
    );

    const previousPreferMemory64 = this._preferMemory64;
    const previousMMProjSourceUrl = this._mmProjSourceUrl;
    const previousMMProjSourceOptions = this._mmProjSourceOptions;
    const previousDraftModel = this._draftModel;
    const resolvedLoadState = this._resolvedLoadState();

    try {
      this._preferMemory64 = false;
      await this.loadModelFromUrl(modelUrl, {
        ...(this._loadedCallerSource ? { callerModelSource: this._loadedCallerSource } : {}),
        nCtx: this._nCtx,
        nThreads: this._threads,
        nGpuLayers: 0,
        rerankingContext: this._rerankingContext,
        useCache: true,
        forceRemoteFetchBackend: false,
        remoteFetchChunkBytes: this._resolveRemoteFetchChunkBytes(options),
        safariGpuProbe: false,
        signal: options.signal,
      }, resolvedLoadState);

      if (typeof previousMMProjSourceUrl === 'string' && previousMMProjSourceUrl.length > 0) {
        try {
          await this.loadMultimodalProjector(previousMMProjSourceUrl, previousMMProjSourceOptions);
        } catch (_) {
          this._runtimeNotes.push('generation_recovery_mmproj_reload_failed');
        }
      }

      if (previousDraftModel) {
        try {
          await this.loadDraftModel(previousDraftModel.url, previousDraftModel.options);
        } catch (_) {
          this._runtimeNotes.push('generation_recovery_draft_reload_failed');
        }
      }

      this._runtimeNotes.push('generation_recovery_cpu_applied');
      return true;
    } catch (_) {
      this._runtimeNotes.push('generation_recovery_cpu_failed');
      return false;
    } finally {
      this._preferMemory64 = previousPreferMemory64;
    }
  }

  _loggerFor(level: LogMethod) {
    const logger = this._config?.logger as BridgeLogger | undefined;
    const fallback = (typeof console !== 'undefined') ? console : null;

    if (logger && typeof logger[level] === 'function') {
      return logger[level]!.bind(logger);
    }

    if (!fallback) {
      return () => {};
    }

    if (typeof fallback[level] === 'function') {
      return fallback[level].bind(fallback);
    }

    if (typeof fallback.log === 'function') {
      return fallback.log.bind(fallback);
    }

    return () => {};
  }

  _shouldEmitLoggerLevel(level: LogMethod) {
    const current = Number(this._logLevel);
    if (!Number.isFinite(current) || current < 0) {
      return true;
    }

    const threshold = logThresholdForConfiguredLevel(
      Math.max(0, Math.min(4, Math.trunc(current))),
    );
    if (threshold > 3) {
      return false;
    }

    return logLevelForName(level) >= threshold;
  }

  _emitLogger(level: LogMethod, message: unknown) {
    if (!this._shouldEmitLoggerLevel(level)) {
      return;
    }

    try {
      this._loggerFor(level)(message);
    } catch (_) {
      // Logger callbacks are best-effort only.
    }
  }

  _classifyCoreErrorLine(text: string) {
    const trimmed = String(text ?? '').trim();
    if (trimmed.length === 0) {
      return 'ignore';
    }

    if (this._isVerboseWarmupWarning(trimmed)) {
      return 'warmup';
    }

    const lowered = trimmed.toLowerCase();
    if (
      lowered.startsWith('warning')
      || lowered.startsWith('warn:')
      || lowered.includes(' warning:')
    ) {
      return 'warn';
    }

    if (
      lowered.startsWith('error')
      || lowered.startsWith('err:')
      || lowered.includes(' error:')
      || lowered.includes('failed')
      || lowered.includes('exception')
      || lowered.includes('abort')
      || lowered.includes('fatal')
      || lowered.includes('out of memory')
      || lowered.includes('invalid')
    ) {
      return 'error';
    }

    return 'info';
  }

  _applyCoreLogLevel() {
    if (!this._core) {
      return;
    }

    try {
      this._core.ccall(
        'llamadart_webgpu_set_log_level',
        null,
        ['number'],
        [this._logLevel],
      );
    } catch (_) {
      // Older core builds may not expose log-level setter.
    }
  }

  _coreErrorMessage(prefix: string, fallbackCode = 0) {
    try {
      const err = this._core?.ccall('llamadart_webgpu_last_error', 'string', [], []);
      if (err) {
        return `${prefix}: ${err}`;
      }
    } catch (_) {
      // Ignore nested error retrieval failures.
    }
    return `${prefix} (code=${fallbackCode})`;
  }

  _resolveCacheName(options: TransferOptions = {}) {
    if (typeof options.cacheName === 'string' && options.cacheName.trim().length > 0) {
      return options.cacheName.trim();
    }

    if (typeof this._config.cacheName === 'string' && this._config.cacheName.trim().length > 0) {
      return this._config.cacheName.trim();
    }

    return defaultModelCacheName;
  }

  _isWorkerRuntime() {
    return typeof WorkerGlobalScope !== 'undefined'
      && globalThis instanceof WorkerGlobalScope;
  }

  _resolveRemoteFetchThresholdBytes(options: TransferOptions = {}) {
    const candidate = Number(options.remoteFetchThresholdBytes);
    if (Number.isFinite(candidate) && candidate > 0) {
      return Math.trunc(candidate);
    }
    return Math.trunc(this._remoteFetchThresholdBytes);
  }

  _resolveRemoteFetchChunkBytes(options: TransferOptions = {}) {
    const candidate = Number(options.remoteFetchChunkBytes);
    if (Number.isFinite(candidate) && candidate > 0) {
      return Math.max(16 * 1024, Math.trunc(candidate));
    }
    return Math.max(16 * 1024, Math.trunc(this._remoteFetchChunkBytes));
  }

  _canUseRemoteFetchBackend(options: TransferOptions = {}) {
    if (options.forceRemoteFetchBackend === false) {
      return false;
    }

    if (!this._isWorkerRuntime()) {
      return false;
    }

    if (options.forceRemoteFetchBackend === true) {
      return true;
    }

    return this._config.allowAutoRemoteFetchBackend === true;
  }

  async _tryHeadContentLength(url: string, signal: AbortSignal | null = null) {
    function parseSizeFromHeaders(headers: Headers | null | undefined) {
      if (!headers) {
        return 0;
      }

      const length = Number(headers.get('content-length')) || 0;
      if (length > 0) {
        return length;
      }

      const linkedSize = Number(headers.get('x-linked-size')) || 0;
      if (linkedSize > 0) {
        return linkedSize;
      }

      const contentRange = String(headers.get('content-range') || '');
      const slash = contentRange.lastIndexOf('/');
      if (slash >= 0 && slash + 1 < contentRange.length) {
        const total = Number(contentRange.slice(slash + 1)) || 0;
        if (total > 0) {
          return total;
        }
      }

      return 0;
    }

    try {
      const response = await this._fetchWithTimeout(url, {
        method: 'HEAD',
        cache: 'no-store',
        ...(signal ? { signal } : {}),
      }, 45000);
      if (!response.ok) {
        throw new Error('HEAD request failed');
      }

      const size = parseSizeFromHeaders(response.headers);
      if (size > 0) {
        return size;
      }
    } catch (error) {
      // ignore best-effort HEAD failures, but never a cancelled load
      throwIfAborted(signal, REMOTE_FETCH_ABORT_MESSAGE);
    }

    try {
      const probe = await this._fetchWithTimeout(url, {
        headers: {
          Range: 'bytes=0-0',
        },
        cache: 'no-store',
        ...(signal ? { signal } : {}),
      }, 45000);

      if (!(probe.ok || probe.status === 206)) {
        return null;
      }

      const size = parseSizeFromHeaders(probe.headers);
      if (size > 0) {
        this._runtimeNotes.push('model_fetch_size_probe');
        return size;
      }
    } catch (error) {
      // ignore best-effort range probe failures, but never a cancelled load
      throwIfAborted(signal, REMOTE_FETCH_ABORT_MESSAGE);
    }

    return null;
  }

  async _resolveRemoteFetchUrl(
    url: string,
    signal: AbortSignal | null = null,
  ): Promise<RemoteFetchProbe | null> {
    function parseSizeFromHeaders(headers: Headers | null | undefined) {
      if (!headers) {
        return 0;
      }

      const contentRange = String(headers.get('content-range') || '');
      const slash = contentRange.lastIndexOf('/');
      if (slash >= 0 && slash + 1 < contentRange.length) {
        const total = Number(contentRange.slice(slash + 1)) || 0;
        if (total > 0) {
          return total;
        }
      }

      const linkedSize = Number(headers.get('x-linked-size')) || 0;
      if (linkedSize > 0) {
        return linkedSize;
      }

      const length = Number(headers.get('content-length')) || 0;
      if (length > 0) {
        return length;
      }

      return 0;
    }

    try {
      const probe = await this._fetchWithTimeout(url, {
        headers: {
          Range: 'bytes=0-0',
        },
        cache: 'no-store',
        ...(signal ? { signal } : {}),
      }, 45000);

      if (!(probe.ok || probe.status === 206)) {
        return null;
      }

      const resolvedUrl =
        typeof probe.url === 'string' && probe.url.length > 0
          ? probe.url
          : null;
      const sizeBytes = parseSizeFromHeaders(probe.headers);

      return {
        resolvedUrl,
        sizeBytes: sizeBytes > 0 ? sizeBytes : null,
      };
    } catch (error) {
      throwIfAborted(signal, REMOTE_FETCH_ABORT_MESSAGE);
      return null;
    }
  }

  _resolveNativeLoadOptions(options: RuntimeLoadModelOptions = {}) {
    this._nSeqMax = parsePositiveInteger(options.nSeqMax);
    this._useMmap = parseBooleanFlag(options.useMmap, false);
    // An explicit false, unlike the default, opts out of heap-resident staging.
    this._useMmapDisabled = !parseBooleanFlag(options.useMmap, true);
    this._useMlock = parseBooleanFlag(options.useMlock, false);
    this._flashAttention = parseEnumValue(options.flashAttention, [-1, 0, 1], -1);
    this._cacheTypeK = parseEnumValue(options.cacheTypeK, [1, 2, 8], 1);
    this._cacheTypeV = parseEnumValue(options.cacheTypeV, [1, 2, 8], 1);
    this._kvUnified = parseOptionalBooleanFlag(options.kvUnified);
    this._ropeFrequencyBase = parsePositiveNumber(options.ropeFrequencyBase);
    this._ropeFrequencyScale = parsePositiveNumber(options.ropeFrequencyScale);
    this._splitMode = parseEnumValue(options.splitMode, [0, 1, 2, 3], -1);
    this._mainGpu = parseInteger(options.mainGpu, -1);
    if (this._mainGpu < 0) {
      this._mainGpu = -1;
    }
    this._loadMtp = parseBooleanFlag(options.loadMtp, false);
    this._speculativeRollbackTokenMax = parsePositiveInteger(options.speculativeRollbackTokenMax);

    const wantsQuantizedKvCache = this._cacheTypeK !== 1 || this._cacheTypeV !== 1;
    if (this._flashAttention === 0 && wantsQuantizedKvCache) {
      throw new Error(
        'Non-F16 KV cache requires flashAttention to be auto or enabled.',
      );
    }
    if (this._flashAttention === -1 && wantsQuantizedKvCache) {
      this._flashAttention = 1;
      this._runtimeNotes.push('flash_attention:auto_enabled_for_kv_cache');
    }
    if (this._kvUnified < 0 && this._nSeqMax > 1) {
      this._kvUnified = 1;
      this._runtimeNotes.push('kv_unified:auto_enabled_for_sequences');
    }
  }

  _nativeLoadOptionValues() {
    return [
      this._nSeqMax,
      this._useMmap && !this._externalModelLoad ? 1 : 0,
      this._useMlock ? 1 : 0,
      this._flashAttention,
      this._cacheTypeK,
      this._cacheTypeV,
      this._kvUnified,
      this._ropeFrequencyBase,
      this._ropeFrequencyScale,
      this._splitMode,
      this._mainGpu,
      this._loadMtp ? 1 : 0,
      this._speculativeRollbackTokenMax,
    ];
  }

  _nativeLoadOptionTypes() {
    return this._nativeLoadOptionValues().map(() => 'number' as CcallArgType);
  }

  _resolvedLoadState(): ResolvedLoadState {
    return {
      _nCtx: this._nCtx,
      _threads: this._threads,
      _threadsBatch: this._threadsBatch,
      _nBatch: this._nBatch,
      _nUbatch: this._nUbatch,
      _nSeqMax: this._nSeqMax,
      _useMmap: this._useMmap,
      _useMmapDisabled: this._useMmapDisabled,
      _useMlock: this._useMlock,
      _flashAttention: this._flashAttention,
      _cacheTypeK: this._cacheTypeK,
      _cacheTypeV: this._cacheTypeV,
      _kvUnified: this._kvUnified,
      _ropeFrequencyBase: this._ropeFrequencyBase,
      _ropeFrequencyScale: this._ropeFrequencyScale,
      _splitMode: this._splitMode,
      _mainGpu: this._mainGpu,
      _loadMtp: this._loadMtp,
      _speculativeRollbackTokenMax: this._speculativeRollbackTokenMax,
    };
  }

  async _tryLoadModelFromRemoteFetchBackend(
    core: LlamaCoreModule,
    url: string,
    options: RuntimeLoadModelOptions = {},
  ) {
    if (!this._canUseRemoteFetchBackend(options)) {
      return { loaded: false, sizeBytes: null };
    }

    // Not the transfer controller: prefetchModelToCache is unqueued and shares it.
    const operationSignal = options.signal || null;
    const controller = typeof AbortController === 'function' ? new AbortController() : null;
    const onCallerAbort = () => controller?.abort();
    operationSignal?.addEventListener('abort', onCallerAbort, { once: true });
    this._remoteFetchProbeAbortController = controller;
    try {
      return await this._loadModelFromRemoteFetchBackend(
        core, url, options, controller?.signal ?? operationSignal);
    } finally {
      operationSignal?.removeEventListener('abort', onCallerAbort);
      if (this._remoteFetchProbeAbortController === controller) {
        this._remoteFetchProbeAbortController = null;
      }
    }
  }

  async _loadModelFromRemoteFetchBackend(
    core: LlamaCoreModule,
    url: string,
    options: RuntimeLoadModelOptions,
    probeSignal: AbortSignal | null,
  ) {
    const forceRemote = options.forceRemoteFetchBackend === true;
    if (!this._coreSupportsPthreads()) {
      if (forceRemote) throw new SingleThreadCoreError();
      this._pushRuntimeNote('model_fetch_backend_requires_pthreads');
      return { loaded: false, sizeBytes: null };
    }

    const thresholdBytes = this._resolveRemoteFetchThresholdBytes(options);
    const chunkBytes = this._resolveRemoteFetchChunkBytes(options);

    let sizeBytes: number | null = Number(options.modelBytesHint);
    if (!Number.isFinite(sizeBytes) || sizeBytes <= 0) {
      sizeBytes = await this._tryHeadContentLength(url, probeSignal);
    }

    if (!forceRemote) {
      if (Number.isFinite(sizeBytes) && sizeBytes! > 0 && sizeBytes! < thresholdBytes) {
        this._runtimeNotes.push('model_fetch_backend_skipped_small');
        return { loaded: false, sizeBytes: sizeBytes };
      }

      if (!Number.isFinite(sizeBytes) || sizeBytes! <= 0) {
        this._runtimeNotes.push('model_fetch_backend_size_unknown');
        this._runtimeNotes.push('model_fetch_backend_unknown_size_attempt');
      }
    }

    this._runtimeNotes.push('model_fetch_backend_attempt');
    this._runtimeNotes.push(`model_fetch_chunk:${chunkBytes}`);
    this._lastCoreErrorHint = '';

    let remoteFetchUrl = url;
    const resolvedProbe = await this._resolveRemoteFetchUrl(url, probeSignal);
    if (resolvedProbe?.resolvedUrl) {
      remoteFetchUrl = resolvedProbe.resolvedUrl;
      if (remoteFetchUrl !== url) {
        this._runtimeNotes.push('model_fetch_backend_resolved_url');
      }
    }
    if ((!Number.isFinite(sizeBytes) || sizeBytes! <= 0) &&
        Number.isFinite(resolvedProbe?.sizeBytes) &&
        resolvedProbe!.sizeBytes! > 0) {
      sizeBytes = resolvedProbe!.sizeBytes;
    }

    if (typeof options.progressCallback === 'function') {
      options.progressCallback({ loaded: 0, total: Number.isFinite(sizeBytes) ? sizeBytes! : 0 });
    }

    try {
      const rc = await this._callNativeRemoteFetchLoad(
        core, remoteFetchUrl, this._effectiveGpuLayers, chunkBytes, options);

      if (rc === -7) {
        throw new SingleThreadCoreError(this._coreErrorMessage('Fetch-backed model load failed', rc));
      }
      if (rc !== 0) {
        throw new Error(this._coreErrorMessage('Fetch-backed model load failed', rc));
      }

      this._modelSource = 'network-fetch';
      this._modelPath = null;
      this._modelBytes = Number.isFinite(sizeBytes) && sizeBytes! > 0 ? Math.trunc(sizeBytes!) : 1;
      this._runtimeNotes.push('model_source_fetch_backend');

      if (typeof options.progressCallback === 'function') {
        const resolved = Number.isFinite(sizeBytes) && sizeBytes! > 0 ? sizeBytes! : 1;
        options.progressCallback({ loaded: resolved, total: resolved });
      }

      return {
        loaded: true,
        sizeBytes: Number.isFinite(sizeBytes) ? sizeBytes : null,
      };
    } catch (error) {
      if (error instanceof SingleThreadCoreError) {
        if (forceRemote) throw error;
        this._pushRuntimeNote('model_fetch_backend_requires_pthreads');
        return { loaded: false, sizeBytes };
      }

      const text = String(error || '').toLowerCase();

      if (text.includes('aborted(native code called abort())')) {
        try {
          const stderrText = String(
            this._lastCoreErrorHint || this._lastCoreErrorText || '',
          ).trim();
          if (stderrText.length > 0) {
            const token = stderrText
              .slice(0, 120)
              .replace(/[\s;=]+/g, '_')
              .replace(/[^a-zA-Z0-9._:-]/g, '');
            if (token.length > 0) {
              this._runtimeNotes.push(`model_core_stderr:${token}`);
            }
          }
        } catch (_) {
          // ignore stderr capture failures on abort path
        }

        try {
          const coreError = String(
            this._core?.ccall('llamadart_webgpu_last_error', 'string', [], []) || '',
          ).trim();
          if (coreError.length > 0) {
            const token = coreError
              .slice(0, 120)
              .replace(/[\s;=]+/g, '_')
              .replace(/[^a-zA-Z0-9._:-]/g, '');
            if (token.length > 0) {
              this._runtimeNotes.push(`model_fetch_core_error:${token}`);
            }
          }
        } catch (_) {
          // ignore last-error probing failures on abort path
        }

        this._runtimeNotes.push('model_fetch_backend_abort');
        throw error;
      }

      if (text.includes('fetch-backed model load failed')) {
        this._runtimeNotes.push('model_fetch_backend_failed');
        return {
          loaded: false,
          sizeBytes: Number.isFinite(sizeBytes) ? sizeBytes : null,
        };
      }

      if (
        text.includes('load_model_from_url')
        && (text.includes('not found')
          || text.includes('undefined symbol')
          || text.includes('missing function'))
      ) {
        this._runtimeNotes.push('model_fetch_backend_unavailable');
        return {
          loaded: false,
          sizeBytes: Number.isFinite(sizeBytes) ? sizeBytes : null,
        };
      }

      if (text.includes('worker-thread bridge runtime')) {
        this._runtimeNotes.push('model_fetch_backend_requires_worker');
        return {
          loaded: false,
          sizeBytes: Number.isFinite(sizeBytes) ? sizeBytes : null,
        };
      }

      throw error;
    }
  }

  /**
   * Hands the cancel handle of the next native load to `onRemoteFetchCancelHandle`
   * and waits for it. The host thread blocks inside a load, so any thread holding
   * the handle can raise the shared cancel word that the load observes. A staged
   * load stays unarmed without a handle, silently; a fetch-backed one notes it.
   */
  async _armNativeLoadCancel(
    core: LlamaCoreModule,
    options: RuntimeLoadModelOptions,
    kind: 'fetch' | 'staged',
  ): Promise<void> {
    const operationSignal = options.signal || null;
    const handleHolder = core as LlamaCoreModule & {
      llamadartRemoteFetchCancelHandle?: RemoteFetchCancelHandle;
    };
    let handle: RemoteFetchCancelHandle | null = null;
    try {
      const token = Number(core.ccall('llamadart_webgpu_remote_fetch_cancel_begin', 'number', [], []));
      const published = handleHolder.llamadartRemoteFetchCancelHandle;
      handleHolder.llamadartRemoteFetchCancelHandle = undefined;
      if (token > 0 && published?.token === token && published.view instanceof Int32Array) {
        handle = published;
      }
    } catch (_) {
      // A core built before the export exists loads unarmed.
    }

    if (!handle) {
      if (kind === 'fetch') this._runtimeNotes.push(REMOTE_FETCH_CANCEL_UNAVAILABLE_NOTE);
    } else if (typeof options.onRemoteFetchCancelHandle === 'function') {
      try {
        await options.onRemoteFetchCancelHandle(handle);
        this._runtimeNotes.push(
          kind === 'fetch' ? 'model_fetch_backend_cancel_armed' : 'model_load_cancel_armed');
      } catch (error) {
        throwIfAborted(operationSignal, REMOTE_FETCH_ABORT_MESSAGE);
        if ((error as Error | null)?.name === 'AbortError') throw error;
        if (kind === 'fetch') this._runtimeNotes.push(REMOTE_FETCH_CANCEL_UNAVAILABLE_NOTE);
      }
    }

    // A cancel handled while the handle was handed out must not start the load.
    throwIfAborted(operationSignal, REMOTE_FETCH_ABORT_MESSAGE);
    if (this._abortRequested) throw createAbortError(REMOTE_FETCH_ABORT_MESSAGE);
  }

  /** Runs one fetch-backed native load. */
  async _callNativeRemoteFetchLoad(
    core: LlamaCoreModule,
    url: string,
    gpuLayers: number,
    chunkBytes: number,
    options: RuntimeLoadModelOptions,
  ): Promise<number> {
    const operationSignal = options.signal || null;
    await this._armNativeLoadCancel(core, options, 'fetch');

    const requestCancel = () => {
      try {
        core.ccall('llamadart_webgpu_request_cancel', null, [], []);
      } catch (_) {
        // best-effort: the load keeps running
      }
    };
    operationSignal?.addEventListener('abort', requestCancel, { once: true });
    let rc: number;
    try {
      rc = Number(
        await core.ccall(
          'llamadart_webgpu_load_model_from_url',
          'number',
          [
            'string',
            'number',
            'number',
            'number',
            'number',
            'number',
            'number',
            'number',
            ...this._nativeLoadOptionTypes(),
          ],
          [
            url,
            this._nCtx,
            this._threads,
            this._threadsBatch,
            this._nBatch,
            this._nUbatch,
            gpuLayers,
            chunkBytes,
            ...this._nativeLoadOptionValues(),
          ],
          { async: true },
        ),
      );
    } finally {
      operationSignal?.removeEventListener('abort', requestCancel);
    }

    this._publishFailedNativeLoad(core, rc);
    if (rc === REMOTE_FETCH_CANCELLED_RC) {
      this._runtimeNotes.push('model_fetch_backend_cancelled');
      throw createAbortError(REMOTE_FETCH_ABORT_MESSAGE);
    }
    return rc;
  }

  _beginTransferAbortController() {
    if (typeof AbortController !== 'function') {
      this._activeTransferAbortController = null;
      return null;
    }

    if (this._activeTransferAbortController) {
      try {
        this._activeTransferAbortController.abort();
      } catch (_) {
        // ignore abort failures on stale controllers
      }
    }

    const controller = new AbortController();
    this._activeTransferAbortController = controller;
    return controller;
  }

  _clearTransferAbortController(controller: AbortController | null) {
    if (this._activeTransferAbortController === controller) {
      this._activeTransferAbortController = null;
    }
  }

  _resolveFetchTimeoutMs(options: TransferOptions = {}, defaultTimeoutMs = 180000) {
    const configured = Number(options.fetchTimeoutMs);
    if (Number.isFinite(configured) && configured > 0) {
      return Math.max(10000, Math.min(1800000, Math.trunc(configured)));
    }

    return defaultTimeoutMs;
  }

  _resolveStreamChunkTimeoutMs(options: TransferOptions = {}, defaultTimeoutMs = 90000) {
    const configured = Number(options.streamChunkTimeoutMs);
    if (Number.isFinite(configured) && configured > 0) {
      return Math.max(5000, Math.min(300000, Math.trunc(configured)));
    }

    return defaultTimeoutMs;
  }

  _resolveCoreInitTimeoutMs() {
    return resolveCoreInitTimeoutMs(this._config.coreInitTimeoutMs);
  }

  _resolveMediaImageMaxPixels(options: MediaImageLimitOptions = {}) {
    if (options.disableImageDownscale === true || this._disableImageDownscale) {
      return 0;
    }

    const configured = Number(options.mediaMaxImagePixels);
    if (Number.isFinite(configured) && configured > 0) {
      return Math.max(65536, Math.min(33554432, Math.trunc(configured)));
    }

    return this._mediaMaxImagePixels;
  }

  _resolveMediaImageMaxEdge(options: MediaImageLimitOptions = {}) {
    if (options.disableImageDownscale === true || this._disableImageDownscale) {
      return 0;
    }

    const configured = Number(options.mediaMaxImageEdge);
    if (Number.isFinite(configured) && configured > 0) {
      return Math.max(64, Math.min(16384, Math.trunc(configured)));
    }

    return this._mediaMaxImageEdge;
  }

  async _fetchWithTimeout(url: string, init: RequestInit = {}, timeoutMs = 0) {
    const resolvedTimeout = Number(timeoutMs);
    if (!Number.isFinite(resolvedTimeout) || resolvedTimeout <= 0) {
      return fetch(url, init);
    }

    if (typeof AbortController !== 'function') {
      return Promise.race([
        fetch(url, init),
        new Promise<never>((_, reject) => {
          globalThis.setTimeout(
            () => reject(new Error(`fetch timeout (${resolvedTimeout}ms)`)),
            resolvedTimeout,
          );
        }),
      ]);
    }

    const timeoutController = new AbortController();
    const externalSignal = init.signal;
    let didTimeout = false;
    let timeoutHandle = null;
    const onExternalAbort = () => {
      try {
        timeoutController.abort();
      } catch (_) {
        // ignore abort races
      }
    };

    if (externalSignal && typeof externalSignal.addEventListener === 'function') {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true });
      if (externalSignal.aborted) {
        onExternalAbort();
      }
    }

    timeoutHandle = globalThis.setTimeout(() => {
      didTimeout = true;
      try {
        timeoutController.abort();
      } catch (_) {
        // ignore abort races
      }
    }, resolvedTimeout);

    try {
      return await fetch(url, {
        ...init,
        signal: timeoutController.signal,
      });
    } catch (error) {
      if (didTimeout) {
        throw new Error(`fetch timeout (${resolvedTimeout}ms)`);
      }
      throw error;
    } finally {
      if (timeoutHandle != null) {
        globalThis.clearTimeout(timeoutHandle);
      }
      if (externalSignal && typeof externalSignal.removeEventListener === 'function') {
        externalSignal.removeEventListener('abort', onExternalAbort);
      }
    }
  }

  _unlinkDecisionFile(path: string | null) {
    if (!this._core || typeof path !== 'string' || path.length === 0) {
      return;
    }
    try {
      this._core.FS.unlink(path);
    } catch (_) {
      // ignore best-effort cleanup failures
    }
  }

  _deleteFsFile(path: string | null) {
    if (!this._core || typeof path !== 'string' || path.length === 0) {
      return false;
    }

    return unlinkFsFile(this._core.FS, path);
  }

  _usesJsBackedStaging(core: LlamaCoreModule): boolean {
    const mode = jsBackedStagingMode(this._config);
    if (mode !== 'auto') return mode === 'on';
    if (supportsJsBackedStaging(core)) return true;
    this._pushRuntimeNote('model_staging_js_backed_default_unavailable');
    return false;
  }

  _mountJsBackedStaging(core: LlamaCoreModule, noteTag: string): string {
    const missingExports = missingJsModelStagingExports(core);
    if (missingExports.length > 0) {
      this._pushRuntimeNote('model_staging_js_backed_unsupported');
      throw new ModelStagingError(
        'MODEL_STAGING_UNSUPPORTED',
        `JS-backed model staging ('jsBackedModelStaging' / 'model_staging_js_backed') is not supported by this core binary (missing exports: ${missingExports.join(', ')}). Update the core build or disable jsBackedModelStaging.`,
      );
    }
    const apiVersion = Number(
      core.ccall('llamadart_webgpu_js_model_fs_api_version', 'number', [], []),
    );
    if (!isSupportedJsModelStagingApiVersion(apiVersion)) {
      this._pushRuntimeNote('model_staging_js_backed_unsupported');
      throw new ModelStagingError(
        'MODEL_STAGING_UNSUPPORTED',
        `JS-backed model staging requires native ABI version >= 3 (got ${apiVersion}). Update the core build or disable jsBackedModelStaging.`,
      );
    }
    this._jsModelStagingApiVersion = apiVersion;
    const mountPath = this._mountAtFreeJsStagingPath(core);
    const mountId = Number(
      core.ccall('llamadart_webgpu_js_model_fs_mount_id', 'number', ['string'], [mountPath]),
    );
    if (!Number.isInteger(mountId) || mountId <= 0) {
      try {
        core.ccall('llamadart_webgpu_unmount_js_model_fs', 'number', ['string'], [mountPath]);
      } catch (_) {
        // ignore best-effort rollback
      }
      this._pushRuntimeNote('model_staging_mount_failed');
      throw new ModelStagingError(
        'MODEL_STAGING_MOUNT_FAILED',
        `Failed to verify native mount identity for ${mountPath} (mountId=${mountId}).`,
      );
    }
    this._activeJsStagingMounts.set(mountPath, mountId);
    this._jsBackedStagingMounted = true;
    this._pushRuntimeNote(noteTag);
    return mountPath;
  }

  _mountAtFreeJsStagingPath(core: LlamaCoreModule): string {
    const counterKey = unguardedCore(core);
    const previousMountNumber = jsStagingMountCounters.get(counterKey) ?? 0;
    for (let offset = 1; offset <= MAX_JS_STAGING_PATH_PROBES; offset += 1) {
      const mountNumber = previousMountNumber + offset;
      const mountPath = `/jsmodels-${mountNumber}`;
      try {
        core.FS.lstat(mountPath);
        continue;
      } catch (error) {
        if (!(error && typeof error === 'object' && 'errno' in error && error.errno === WASMFS_ENOENT)) {
          this._pushRuntimeNote('model_staging_mount_failed');
          throw new ModelStagingError(
            'MODEL_STAGING_MOUNT_FAILED',
            `Failed to inspect JS-backed model staging path ${mountPath} (${String(error)}).`,
          );
        }
      }
      jsStagingMountCounters.set(counterKey, mountNumber);
      const mountRc = Number(
        core.ccall('llamadart_webgpu_mount_js_model_fs', 'number', ['string'], [mountPath]),
      );
      if (mountRc === 0) return mountPath;
      // The native registry can retain a mount after its path disappears.
      if (mountRc === -WASMFS_EEXIST) continue;
      this._pushRuntimeNote('model_staging_mount_failed');
      const detail = mountRc === -17
        ? `the ${mountPath} path already exists under another filesystem backend`
        : `rc=${mountRc}`;
      throw new ModelStagingError(
        'MODEL_STAGING_MOUNT_FAILED',
        `Failed to mount JS-backed model filesystem at ${mountPath} (${detail}).`,
      );
    }
    this._pushRuntimeNote('model_staging_mount_failed');
    throw new ModelStagingError(
      'MODEL_STAGING_MOUNT_FAILED',
      `No free JS-backed model staging path among the next ${MAX_JS_STAGING_PATH_PROBES} candidates.`,
    );
  }

  _isJsStagingMountOwned(
    core: LlamaCoreModule | null,
    mountPath: string | null | undefined,
    expectedMountId: number | null | undefined,
  ): boolean {
    if (!core || !mountPath || !expectedMountId || expectedMountId <= 0) {
      return false;
    }
    try {
      const liveMountId = Number(
        core.ccall('llamadart_webgpu_js_model_fs_mount_id', 'number', ['string'], [mountPath]),
      );
      return Number.isInteger(liveMountId) && liveMountId > 0 && liveMountId === expectedMountId;
    } catch (_) {
      return false;
    }
  }

  _openDirectJsWriter(
    core: LlamaCoreModule,
    filePath: string,
    preallocBytes: number,
    append: boolean,
    assertMountOwned: () => void,
    heapBytes = 0,
  ): DirectFileChunkWriter {
    // The native open unlinks or truncates the destination synchronously.
    assertMountOwned();
    let heapResident = false;
    let heapUnavailableReason: string | undefined;
    let directHandle = 0;
    if (heapBytes > 0 && !append) {
      if (supportsHeapResidentStaging(core, this._jsModelStagingApiVersion)) {
        directHandle = Number(
          core.ccall(
            'llamadart_webgpu_js_model_fs_open_direct_heap',
            'number',
            ['string', 'number'],
            [filePath, heapBytes],
          ),
        );
        heapResident = Number.isInteger(directHandle) && directHandle > 0;
        if (!heapResident) {
          // The heap cannot hold the block; JS chunks still can.
          heapUnavailableReason = String(directHandle);
        }
      } else {
        heapUnavailableReason = 'unsupported';
      }
    }
    if (!heapResident) {
      directHandle = Number(
        core.ccall(
          'llamadart_webgpu_js_model_fs_open_direct',
          'number',
          ['string', 'number', 'number'],
          [filePath, preallocBytes, append ? 1 : 0],
        ),
      );
    }
    if (!Number.isInteger(directHandle) || directHandle <= 0) {
      const openErr = new Error(
        `Failed to open direct JS-backed model file (rc=${directHandle}).`,
      ) as Error & { errno?: number; code?: string };
      if (directHandle < 0) {
        openErr.errno = -directHandle;
        if (directHandle === -12 || directHandle === -48) {
          openErr.code = 'ENOMEM';
        }
      }
      throw openErr;
    }
    let closed = false;
    const close = () => {
      if (closed) {
        return;
      }
      closed = true;
      if (isCoreRetired(core)) {
        return;
      }
      assertMountOwned();
      try {
        core.ccall('llamadart_webgpu_js_model_fs_close_direct', null, ['number'], [directHandle]);
      } catch (_) {
        // ignore best-effort direct handle cleanup
      }
    };
    const writeDirect = core.llamadartJsModelFsWriteDirect!;
    return {
      writeChunk(chunk: Uint8Array, position: number) {
        assertMountOwned();
        const rc = Number(writeDirect(directHandle, chunk, position));
        if (!Number.isFinite(rc) || !Number.isInteger(rc) || rc < 0 || rc > chunk.byteLength) {
          const writeErr = new Error(
            `Failed to write direct JS-backed model chunk (rc=${rc}).`,
          ) as Error & { errno?: number; code?: string };
          if (rc < 0) {
            writeErr.errno = -rc;
            if (rc === -12 || rc === -48) {
              writeErr.code = 'ENOMEM';
            }
          }
          throw writeErr;
        }
        return rc;
      },
      close,
      assertMountOwned,
      heapResident,
      heapUnavailableReason,
    };
  }

  _supportsExternalReaders(core: LlamaCoreModule): boolean {
    return supportsExternalModelReader(core, this._jsModelStagingApiVersion);
  }

  // Makes the reader the read-only content of a file in the staging mount. The
  // file owns the reader from then on and closes it when the file is unlinked.
  _bindExternalModelFile(
    core: LlamaCoreModule,
    filePath: string,
    mountId: number,
    reader: ExternalModelReader,
    assertMountOwned: () => void,
  ): boolean {
    assertMountOwned();
    const handle = Number(
      core.ccall(
        'llamadart_webgpu_js_model_fs_open_external',
        'number',
        ['string', 'number', 'number'],
        [filePath, reader.size, reader.mode],
      ),
    );
    if (!Number.isInteger(handle) || handle <= 0) {
      reader.close();
      this._pushRuntimeNote('model_reader_bind_failed');
      return false;
    }
    let bound = false;
    try {
      bound = core.llamadartJsModelFsBindExternal!(handle, mountId, reader) === 0;
    } finally {
      core.ccall('llamadart_webgpu_js_model_fs_close_direct', null, ['number'], [handle]);
    }
    if (!bound) {
      reader.close();
      this._deleteFsFile(filePath);
      this._pushRuntimeNote('model_reader_bind_failed');
    }
    return bound;
  }

  _assertJsStagingMountOwned(core: LlamaCoreModule, mountPath: string, mountId: number) {
    if (!this._isJsStagingMountOwned(core, mountPath, mountId)) {
      throw new ModelStagingError(
        'MODEL_STAGING_MOUNT_FAILED',
        `JS-backed model staging lost ownership of ${mountPath} during load.`,
      );
    }
  }

  _consumeStagingAllocFailure(
    core: LlamaCoreModule,
    error: unknown,
    fallbackBytes: number,
  ): ModelStagingError | null {
    let jsOomBytes = 0;
    try {
      jsOomBytes = Number(
        core.ccall('llamadart_webgpu_js_model_fs_consume_oom_bytes', 'number', [], []),
      ) || 0;
    } catch (_) {
      jsOomBytes = 0;
    }
    if (jsOomBytes <= 0 && !isJsAllocationError(error)) {
      return null;
    }
    this._runtimeNotes.push('model_fs_write_arraybuffer_oom');
    const detailBytes = jsOomBytes > 0 ? jsOomBytes : fallbackBytes;
    const detailText = detailBytes > 0 ? ` (${detailBytes} bytes)` : '';
    return new ModelStagingError(
      'MODEL_STAGING_ALLOCATION_FAILED',
      `Failed to allocate JavaScript memory while staging the model${detailText}. Close other tabs or use a smaller quantization.`,
    );
  }

  _releaseJsStagingMountChunks(core: LlamaCoreModule, mountId: number) {
    try {
      core.ccall('llamadart_webgpu_js_model_fs_release_mount_chunks', null, ['number'], [mountId]);
    } catch (_) {
      // ignore best-effort chunk cleanup failures
    }
  }

  _releaseJsModelStaging(
    core: LlamaCoreModule | null = this._core,
    mountPath: string | null = null,
  ) {
    if (this._activeJsStagingMounts.size === 0 && this._failedUnmountJsStagingMounts.size === 0) {
      return;
    }

    const targets = new Map<string, number>();
    for (const [failedPath, failedId] of this._failedUnmountJsStagingMounts) {
      targets.set(failedPath, failedId);
    }
    if (mountPath) {
      const activeId = this._activeJsStagingMounts.get(mountPath);
      if (activeId) {
        targets.set(mountPath, activeId);
      }
    } else {
      for (const [activeMount, activeId] of this._activeJsStagingMounts) {
        targets.set(activeMount, activeId);
      }
    }

    if (targets.size === 0) {
      return;
    }

    if (!core || isCoreRetired(core)) {
      for (const targetMount of targets.keys()) {
        this._activeJsStagingMounts.delete(targetMount);
        this._failedUnmountJsStagingMounts.delete(targetMount);
      }
      this._jsBackedStagingMounted = this._activeJsStagingMounts.size > 0;
      return;
    }

    for (const [targetMount, expectedMountId] of targets) {
      if (!this._isJsStagingMountOwned(core, targetMount, expectedMountId)) {
        this._releaseJsStagingMountChunks(core, expectedMountId);
        this._activeJsStagingMounts.delete(targetMount);
        this._failedUnmountJsStagingMounts.delete(targetMount);
        continue;
      }

      let unmounted = false;
      try {
        unmounted = Number(
          core.ccall('llamadart_webgpu_unmount_js_model_fs', 'number', ['string'], [targetMount]),
        ) === 0;
      } catch (_) {
        // retry on the next staging cleanup
      }
      if (unmounted) {
        this._activeJsStagingMounts.delete(targetMount);
        this._failedUnmountJsStagingMounts.delete(targetMount);
      } else {
        this._activeJsStagingMounts.set(targetMount, expectedMountId);
        this._failedUnmountJsStagingMounts.set(targetMount, expectedMountId);
      }
    }
    this._jsBackedStagingMounted = this._activeJsStagingMounts.size > 0;
  }

  _releaseModelFiles(mountPath: string | null = null, assertMountOwned?: () => void) {
    if (this._modelFilesUseJsStaging) {
      const paths = [...this._ownedModelPaths];
      const ownedMount = this._ownedModelMount;

      let removed = 0;
      for (const path of paths) {
        if (assertMountOwned) {
          assertMountOwned();
        } else if (!this._isJsStagingMountOwned(this._core, ownedMount?.mountPath, ownedMount?.mountId)) {
          break;
        }
        if (this._deleteFsFile(path)) {
          removed += 1;
        }
      }

      this._ownedModelPaths = [];
      this._ownedModelMount = null;
      this._modelFilesUseJsStaging = false;
      this._modelPaths = [];
      this._modelPath = null;
      if (mountPath) {
        this._releaseJsModelStaging(this._core, mountPath);
      }
      return removed;
    }

    const paths = Array.isArray(this._modelPaths) && this._modelPaths.length > 0
      ? [...this._modelPaths]
      : (this._modelPath ? [this._modelPath] : []);

    let removed = 0;
    for (const path of paths) {
      if (this._deleteFsFile(path)) {
        removed += 1;
      }
    }

    this._modelPaths = [];
    return removed;
  }

  // A worker keeps the sync access handle of a caller's OPFS file open for as long
  // as a model loaded from it exists, so nothing else can write the file and the
  // bridge's own reload reads the bytes it loaded.
  _releaseModelCallerSourceHolds() {
    const holds = this._callerSourceHolds;
    this._callerSourceHolds = [];
    for (const hold of holds) closeCallerSourceHold(hold);
  }

  _releaseProjectorCallerSourceHold() {
    const hold = this._mmProjCallerSourceHold;
    this._mmProjCallerSourceHold = null;
    closeCallerSourceHold(hold);
  }

  _releaseDraftCallerSourceHold() {
    const hold = this._draftCallerSourceHold;
    this._draftCallerSourceHold = null;
    closeCallerSourceHold(hold);
  }

  _forgetCallerSources() {
    this._releaseModelCallerSourceHolds();
    this._releaseProjectorCallerSourceHold();
    this._releaseDraftCallerSourceHold();
    if (this._loadedCallerSource) this._loadedModelUrl = null;
    this._loadedCallerSource = null;
    if (this._mmProjSourceOptions?.callerModelSource) this._mmProjSourceUrl = null;
    this._mmProjSourceOptions = undefined;
    this._draftModel = null;
  }

  _coreHeapResidentBytes(core: LlamaCoreModule): number {
    if (typeof core._llamadart_webgpu_js_model_fs_heap_resident_bytes !== 'function') return 0;
    try {
      const bytes = Number(core.ccall('llamadart_webgpu_js_model_fs_heap_resident_bytes', 'number', [], []));
      return Number.isFinite(bytes) ? bytes : 0;
    } catch (_) {
      return 0;
    }
  }

  // A load replaces the current model. Free it, its projector and their FS files
  // before downloading the next model so both never occupy the wasm heap at once.
  // The core refuses while a generation or speech synthesis is still active,
  // which leaves the current model untouched.
  async _releaseLoadedModel(core: LlamaCoreModule) {
    const projectorPath = this._mmProjPath;
    const hasModelFiles = this._ownedModelPaths.length > 0
      || (Array.isArray(this._modelPaths) && this._modelPaths.length > 0);
    // A different bridge may have loaded the model that owns the heap block.
    if (this._modelBytes <= 0 && !projectorPath && !this._ownedMmProjPath
      && !hasModelFiles && this._coreHeapResidentBytes(core) <= 0) {
      return false;
    }

    // Freeing a WebGPU context synchronizes the device, which suspends the core
    // under ASYNCIFY; a synchronous ccall would return before the free finished.
    const rc = Number(await core.ccall('llamadart_webgpu_free_model', 'number', [], [], { async: true }));
    if (rc !== 0) {
      throw new Error(this._coreErrorMessage('Failed to release the loaded model', rc));
    }

    this._forgetCallerSources();
    this._loraAdaptersLoaded = false;
    this._clearStagedMediaFiles();
    if (
      !this._mmProjUsesJsStaging
      || (
        projectorPath
        && this._ownedMmProjPath === projectorPath
        && this._isJsStagingMountOwned(
          core,
          this._ownedMmProjMount?.mountPath,
          this._ownedMmProjMount?.mountId,
        )
      )
    ) {
      this._deleteFsFile(projectorPath);
    }
    this._ownedMmProjPath = null;
    this._ownedMmProjMount = null;
    this._mmProjUsesJsStaging = false;
    this._releaseModelFiles();
    this._releaseJsModelStaging(core);
    this._modelPath = null;
    this._modelBytes = 0;
    this._rerankingContext = false;
    this._modelSource = 'network';
    this._mmProjPath = null;
    this._mmSupportsVision = false;
    this._mmSupportsAudio = false;
    this._draftModel = null;
    this._gpuActive = false;
    this._runtimeNotes.push('previous_model_released');
    publishSharedCoreUnloaded(core, this.getModelMetadata());
    return true;
  }

  async _getCachedModelResponse(url: string, options: CachedModelResponseOptions = {}, recordCacheMetadata = true) {
    const cacheKey = normalizeAbsoluteUrl(url);
    const cacheName = this._resolveCacheName(options);
    let useCache = options.useCache !== false && isModelCacheUrl(cacheKey);
    const forceRefresh = options.force === true;
    const requireReadableStream = options.requireReadableStream === true;
    const requestHeaders =
      options.requestHeaders && typeof options.requestHeaders === 'object'
        ? options.requestHeaders
        : null;

    if (requestHeaders && Object.keys(requestHeaders).length > 0) {
      useCache = false;
    }

    const fetchOptions = {
      ...(options.signal ? { signal: options.signal } : {}),
      ...(requestHeaders ? { headers: requestHeaders } : {}),
    };
    const fetchTimeoutMs = this._resolveFetchTimeoutMs(options, 180000);
    const recordCacheState = (state: string, source?: string) => {
      if (!recordCacheMetadata) return;
      this._modelCacheState = state;
      if (source !== undefined) this._modelSource = source;
    };
    recordCacheState(useCache ? 'unavailable' : 'disabled', 'network');
    if (recordCacheMetadata) this._modelCacheName = cacheName;

    if (!useCache) {
      const response = await this._fetchWithTimeout(url, {
        cache: 'no-store',
        ...fetchOptions,
      }, fetchTimeoutMs);
      recordCacheState('disabled');
      if (requireReadableStream) {
        this._runtimeNotes.push(
          hasReadableResponseStream(response)
            ? 'model_network_stream'
            : 'model_network_no_stream',
        );
      }
      return response;
    }

    if (!globalThis.caches || typeof globalThis.caches.open !== 'function') {
      recordCacheState('unavailable');
      const response = await this._fetchWithTimeout(url, fetchOptions, fetchTimeoutMs);
      if (requireReadableStream) {
        this._runtimeNotes.push(
          hasReadableResponseStream(response)
            ? 'model_network_stream'
            : 'model_network_no_stream',
        );
      }
      return response;
    }

    try {
      const cache = await globalThis.caches.open(cacheName);
      const parts = forceRefresh || !this._isWebKit
        ? null
        : await openModelCacheParts(cache, cacheKey, cacheName);
      if (parts) {
        recordCacheState('hit', 'cache');
        this._runtimeNotes.push('model_cache_hit');
        this._runtimeNotes.push('model_cache_parts');
        if (requireReadableStream) {
          this._runtimeNotes.push('model_cache_stream');
        }
        cachedModelSizes.set(parts.response, parts.decodedBytes);
        return parts.response;
      }
      const cached = forceRefresh ? null : await cache.match(cacheKey);
      if (cached) {
        const cacheHasStream = hasReadableResponseStream(cached);
        if (!requireReadableStream || cacheHasStream) {
          recordCacheState('hit', 'cache');
          this._runtimeNotes.push('model_cache_hit');
          if (requireReadableStream) {
            this._runtimeNotes.push('model_cache_stream');
          }
          if (options.readDecodedCacheSize) {
            const decodedSize = await readCachedModelSize(cache, cacheKey, cached);
            if (decodedSize !== null) cachedModelSizes.set(cached, decodedSize);
          }
          return cached;
        }

        this._runtimeNotes.push('model_cache_hit_no_stream');
        recordCacheState('refresh', 'network');
        const refreshed = await this._fetchWithTimeout(url, {
          cache: 'no-store',
          ...fetchOptions,
        }, fetchTimeoutMs);

        this._runtimeNotes.push(
          hasReadableResponseStream(refreshed)
            ? 'model_network_stream'
            : 'model_network_no_stream',
        );
        return refreshed.ok
          ? await this._storeModelResponse(cache, cacheName, cacheKey, refreshed, recordCacheState)
          : refreshed;
      }

      recordCacheState(forceRefresh ? 'refresh' : 'miss');
      const response = await this._fetchWithTimeout(url, fetchOptions, fetchTimeoutMs);

      if (requireReadableStream) {
        this._runtimeNotes.push(
          hasReadableResponseStream(response)
            ? 'model_network_stream'
            : 'model_network_no_stream',
        );
      }

      return response.ok
        ? await this._storeModelResponse(cache, cacheName, cacheKey, response, recordCacheState)
        : response;
    } catch (_) {
      recordCacheState('error');
      this._runtimeNotes.push('model_cache_error');
      const response = await this._fetchWithTimeout(url, fetchOptions, fetchTimeoutMs);
      if (requireReadableStream) {
        this._runtimeNotes.push(
          hasReadableResponseStream(response)
            ? 'model_network_stream'
            : 'model_network_no_stream',
        );
      }
      return response;
    }
  }

  /**
   * Stores an ok network response in the cache and returns the response to
   * read. A streamed body is written to the cache while the caller reads it, so
   * progress follows the download; `_settleModelCacheStore` then waits for the
   * store. Without a stream, the store completes before this returns.
   */
  async _storeModelResponse(
    cache: Cache,
    cacheName: string,
    cacheKey: string,
    response: Response,
    recordCacheState: (state: string) => void,
  ): Promise<Response> {
    const recordFailure = (error: unknown): ModelCacheStoreOutcome => {
      this._runtimeNotes.push('model_cache_store_failed');
      this._emitLogger('warn', `Model was not cached: ${error instanceof Error ? error.message : String(error)}`);
      return 'store_failed';
    };
    if (!hasReadableResponseStream(response)) {
      if (response.body === null) return response;
      try {
        await cache.put(cacheKey, response.clone());
        recordCacheState('stored');
        this._runtimeNotes.push('model_cache_stored');
      } catch (error) {
        recordCacheState(recordFailure(error));
      }
      return response;
    }

    if (this._isWebKit) {
      const store = startModelCachePartStore(cache, cacheKey, response, cacheName);
      pendingModelCacheStores.set(store.response, store.stored.then(
        (): ModelCacheStoreOutcome => {
          this._runtimeNotes.push('model_cache_stored');
          this._runtimeNotes.push('model_cache_parts');
          return 'stored';
        },
        (error: unknown): ModelCacheStoreOutcome => (store.cancelled ? 'store_failed' : recordFailure(error)),
      ));
      return store.response;
    }

    const { tee, stored: cacheStore } = startModelCacheStore(cache, cacheKey, response);
    const stored = cacheStore.then(
      (): ModelCacheStoreOutcome => {
        this._runtimeNotes.push('model_cache_stored');
        return 'stored';
      },
      (error: unknown): ModelCacheStoreOutcome => {
        // A load that gave up on the body has already failed; its rejected
        // store may settle during the next load, so record nothing.
        return tee.cancelled ? 'store_failed' : recordFailure(error);
      },
    );
    pendingModelCacheStores.set(tee.response, stored);
    teedModelResponses.add(tee.response);
    return tee.response;
  }

  // Waits for the cache store a model response feeds, once the caller has read
  // its body; a failed store leaves the model uncached and the load intact.
  async _settleModelCacheStore(response: Response, recordState = true) {
    const stored = pendingModelCacheStores.get(response);
    if (!stored) {
      return;
    }
    pendingModelCacheStores.delete(response);
    const outcome = await stored;
    if (recordState) {
      this._modelCacheState = outcome;
    }
  }

  async prefetchModelToCache(url: string | string[], options: LoadModelOptions = {}) {
    const modelUrls = expandModelShardUrls(url);
    const useCache = options.useCache !== false && modelUrls.some(isModelCacheUrl);
    const cacheName = this._resolveCacheName(options);
    this._modelSource = 'network';
    this._modelCacheState = useCache ? 'unavailable' : 'disabled';
    this._modelCacheName = cacheName;

    const progressCallback = typeof options.progressCallback === 'function'
      ? options.progressCallback
      : null;

    if (modelUrls.length === 0) {
      throw new Error('Model URL is empty.');
    }

    if (modelUrls.length > 1) {
      this._runtimeNotes.push(`model_split_cache_prefetch:${modelUrls.length}`);
    }

    const shardLoaded = new Array(modelUrls.length).fill(0);
    const shardTotals = new Array(modelUrls.length).fill(0);
    const emitAggregateProgress = () => {
      if (!progressCallback) {
        return;
      }

      const loaded = sumProgressValues(shardLoaded);
      const total = sumProgressValues(shardTotals);
      progressCallback({
        loaded,
        total: total > 0 ? total : loaded,
      });
    };

    const controller = this._beginTransferAbortController();

    try {
      const fetchOptions: RequestInit = {
        cache: 'no-store',
        ...(controller?.signal ? { signal: controller.signal } : {}),
      };
      const fetchTimeoutMs = this._resolveFetchTimeoutMs(options, 180000);
      const chunkTimeoutMs = this._resolveStreamChunkTimeoutMs(options, 90000);

      const storageCache = (useCache && globalThis.caches && typeof globalThis.caches.open === 'function')
        ? await globalThis.caches.open(cacheName)
        : null;

      if (!storageCache) {
        this._modelCacheState = useCache ? 'unavailable' : 'disabled';
      }

      for (let shardIndex = 0; shardIndex < modelUrls.length; shardIndex += 1) {
        const shardUrl = modelUrls[shardIndex];
        const cacheKey = normalizeAbsoluteUrl(shardUrl);
        const cache = isModelCacheUrl(cacheKey) ? storageCache : null;
        let response;
        let headerTotal = 0;

        if (cache) {
          const partsBytes = options.force === true || !this._isWebKit
            ? null
            : await readCachedModelPartsSize(cache, cacheKey, cacheName);
          const cached = options.force === true || partsBytes !== null ? null : await cache.match(cacheKey);
          if (hasReadableResponseStream(cached) || typeof partsBytes === 'number') {
            this._modelSource = 'cache';
            this._modelCacheState = 'hit';
            this._runtimeNotes.push('model_cache_hit');
            if (typeof partsBytes === 'number') this._runtimeNotes.push('model_cache_parts');

            headerTotal = typeof partsBytes === 'number' ? partsBytes
              : (cached ? await readCachedModelSize(cache, cacheKey, cached) : null)
                ?? (Number(cached?.headers.get('content-length')) || 0);
            const resolved = headerTotal > 0 ? headerTotal : 1;
            shardLoaded[shardIndex] = resolved;
            shardTotals[shardIndex] = resolved;
            emitAggregateProgress();
            continue;
          }

          this._modelSource = 'network';
          this._modelCacheState = options.force === true ? 'refresh' : 'miss';
        }

        response = await this._fetchWithTimeout(shardUrl, fetchOptions, fetchTimeoutMs);
        if (!response.ok) {
          throw new Error(
            `Failed to prefetch model shard: ${response.status} ${response.statusText}`,
          );
        }

        response = await requireNonemptyPrefetchResponse(response, chunkTimeoutMs);
        headerTotal = Number(response.headers.get('content-length')) || 0;
        if (headerTotal > 0) {
          shardTotals[shardIndex] = headerTotal;
        }

        let cacheStore: Promise<void> | null = null;
        let releaseConsumedChunks = this._isWebKit;
        let storedInParts = false;
        if (cache && this._isWebKit) {
          const store = startModelCachePartStore(cache, cacheKey, response, cacheName);
          response = store.response;
          cacheStore = store.stored;
          storedInParts = true;
        } else if (cache) {
          const { tee, stored } = startModelCacheStore(cache, cacheKey, response);
          response = tee.response;
          cacheStore = stored;
          releaseConsumedChunks = false;
        }
        const putPromise = cacheStore
          ?.then(() => ({ ok: true, error: null }))
          .catch((error) => ({ ok: false, error }));

        await drainResponseWithProgress(
          response,
          progressCallback
              ? (progress) => {
                  const loaded = Number(progress?.loaded) || 0;
                  const total = Number(progress?.total) || 0;
                  shardLoaded[shardIndex] = loaded;
                  if (total > 0) {
                    shardTotals[shardIndex] = total;
                  }
                  emitAggregateProgress();
                }
              : null,
          { chunkTimeoutMs, releaseConsumedChunks },
        );

        const finalLoaded = shardLoaded[shardIndex] > 0
          ? shardLoaded[shardIndex]
          : (shardTotals[shardIndex] > 0 ? shardTotals[shardIndex] : headerTotal);
        shardLoaded[shardIndex] = finalLoaded;
        if (finalLoaded > 0 && shardTotals[shardIndex] < finalLoaded) {
          shardTotals[shardIndex] = finalLoaded;
        }
        emitAggregateProgress();

        if (putPromise) {
          const putResult = await putPromise;
          if (putResult.ok) {
            this._modelCacheState = 'stored';
            this._runtimeNotes.push('model_cache_stored');
            if (storedInParts) this._runtimeNotes.push('model_cache_parts');
          } else {
            const putErrorText = String(putResult.error || '').toLowerCase();
            if (putErrorText.includes('abort') || putErrorText.includes('cancel')) {
              throw putResult.error || new Error('Model cache prefetch was aborted.');
            }

            this._modelCacheState = 'store_failed';
            this._runtimeNotes.push('model_cache_store_failed');
            throw new Error('Failed to store prefetched model in browser cache.');
          }
        }
      }

      if (modelUrls.length > 1) {
        this._runtimeNotes.push('model_split_cache_prefetched');
      }
      return 1;
    } catch (error) {
      this._modelCacheState = 'error';

      const text = String(error || '').toLowerCase();
      if (text.includes('abort')) {
        this._runtimeNotes.push('model_cache_prefetch_aborted');
      } else if (text.includes('quota') || text.includes('storage')) {
        this._runtimeNotes.push('model_cache_quota_exceeded');
      } else {
        this._runtimeNotes.push('model_cache_error');
      }

      throw error;
    } finally {
      this._clearTransferAbortController(controller);
    }
  }

  async evictModelFromCache(url: string | string[], options: Record<string, unknown> = {}) {
    const cacheName = this._resolveCacheName(options);
    this._modelCacheName = cacheName;

    const modelUrls = expandModelShardUrls(url);
    if (modelUrls.length === 0) {
      return false;
    }

    const hasCacheStorage = !!globalThis.caches && typeof globalThis.caches.open === 'function';
    const removedOpfs = new Set<string>();
    for (const modelUrl of modelUrls) {
      const cacheKey = normalizeAbsoluteUrl(modelUrl);
      try {
        if (await evictOpfsModel(cacheName, cacheKey)) removedOpfs.add(cacheKey);
      } catch (_) {
        // A browser without OPFS has no entry to remove.
      }
    }
    if (!hasCacheStorage && removedOpfs.size === 0) {
      this._modelCacheState = 'unavailable';
      return false;
    }

    try {
      const cache = hasCacheStorage ? await globalThis.caches.open(cacheName) : null;
      let removedCount = 0;
      for (const modelUrl of modelUrls) {
        const cacheKey = normalizeAbsoluteUrl(modelUrl);
        let removed = false;
        let removedParts: boolean | null = false;
        if (cache) {
          removedParts = await deleteModelCacheParts(cache, cacheKey, cacheName);
          if (removedParts === null) {
            if (removedOpfs.has(cacheKey)) removedCount += 1;
            continue;
          }
          removed = await cache.delete(cacheKey);
          if (removed) {
            await pruneCachedModelSizes(cache, cacheKey);
          }
        }
        if (removed || removedParts || removedOpfs.has(cacheKey)) {
          removedCount += 1;
        }
      }

      const removedAny = removedCount > 0;
      this._modelCacheState = removedAny ? 'evicted' : 'miss';
      if (removedAny) {
        this._runtimeNotes.push('model_cache_evicted');
      }
      if (modelUrls.length > 1) {
        this._runtimeNotes.push(`model_split_cache_evicted:${removedCount}/${modelUrls.length}`);
      }
      return removedAny;
    } catch (_) {
      this._modelCacheState = 'error';
      this._runtimeNotes.push('model_cache_error');
      return false;
    }
  }

  async isModelCached(url: string | string[], options: ModelCacheQueryOptions = {}): Promise<boolean> {
    try {
      const modelUrls = expandModelShardUrls(url);
      const cache = globalThis.caches;
      if (modelUrls.length === 0) return false;

      const cacheName = this._resolveCacheName(options);
      for (const modelUrl of modelUrls) {
        const cacheKey = normalizeAbsoluteUrl(modelUrl);
        if (!isModelCacheUrl(cacheKey)) return false;
        if (await hasOpfsModel(cacheName, cacheKey)) continue;
        if (typeof cache?.match !== 'function') return false;
        if (this._isWebKit && await hasCommittedModelCacheManifest(cache, cacheKey, cacheName)) continue;

        const response = await cache.match(cacheKey, { cacheName });
        if (!hasReadableResponseStream(response)) return false;
        void response?.body?.cancel().catch(() => {});
      }
      return true;
    } catch (_) {
      return false;
    }
  }

  _handleCoreRetired(cause: unknown, stats?: { threads: number; stagedBytes: number }) {
    if (this._coreRetired) {
      return;
    }
    this._coreRetired = true;
    this._corePreflight = null;
    this._forgetCallerSources();
    this._runtimeNotes.push('core_retired');
    if (!stats) {
      this._runtimeNotes.push('core_retired_threads_unavailable');
    } else {
      if (stats.threads >= 0) {
        this._runtimeNotes.push(`core_retired_threads:${stats.threads}`);
      }
      this._runtimeNotes.push(`core_retired_staged_bytes:${stats.stagedBytes}`);
    }
    if (this._core) this._publishCoreUnloaded(this._core);
    this._onCoreRetired?.(this, cause);
  }

  _assertCoreLive(core: LlamaCoreModule) {
    if (this._coreRetired || isCoreRetired(core)) throw new ModelUnloadedError();
  }

  async _ensureCore(diagnosticUrls?: Set<string>, redact = createCoreAssetUrlRedactor()) {
    if (this._core) {
      this._applyCoreLogLevel();
      this._assertCoreLive(this._core);
      return this._core;
    }

    if (!this._config.coreModuleFactory && this._config.allowSingleThreadCore !== true && !canPostSharedMemory()) {
      throw new CrossOriginIsolationError();
    }

    const { coreModuleUrl, coreModuleUrlMem64, wasmUrl, wasmUrlMem64, _coreAssetSources } = resolveCoreAssets(this._config);
    for (const url of [coreModuleUrl, coreModuleUrlMem64]) {
      if (typeof url === 'string') redact.remember(url, resolveCoreLoaderUrl(url));
    }
    for (const url of [wasmUrl, wasmUrlMem64, this._config.workerUrl, ...(this._config._coreWorkerUrls ?? [])]) {
      if (typeof url === 'string') redact.remember(url, normalizeAbsoluteUrl(url));
    }

    const candidates = [];
    const factory = this._config.coreModuleFactory;
    if (factory) {
      candidates.push({
        variant: 'custom',
        loaderUrl: null,
        loadFactory: () => Promise.resolve(factory),
        wasmUrl: this._config.wasmUrl,
      });
    } else {
      const bridgeResolved64 = isBridgeResolvedAsset(_coreAssetSources.wasm64);
      if (hasMemory64Candidate(this._preferMemory64, coreModuleUrlMem64)) {
        const factoryPromise = importCoreFactory(coreModuleUrlMem64);
        candidates.push({
          variant: 'wasm64',
          loaderUrl: coreModuleUrlMem64,
          loadFactory: () => factoryPromise,
          wasmUrl: wasmUrlMem64 || wasmUrl,
          pthreadScriptUrl: bridgeResolved64 ? coreModuleUrlMem64 : undefined,
        });
      }

      const moduleUrl = coreModuleUrl ?? './llama_webgpu_core.js';
      const bridgeResolved32 = isBridgeResolvedAsset(_coreAssetSources.wasm32);
      candidates.push({
        variant: 'wasm32',
        loaderUrl: moduleUrl,
        loadFactory: () => importCoreFactory(moduleUrl),
        wasmUrl,
        pthreadScriptUrl: bridgeResolved32 ? coreModuleUrl : undefined,
      });
    }

    const pthreadStartGeneration = this._pthreadStartGeneration;
    let lastError = null;
    let memory64FallbackReason: CoreFallbackReason | null = null;
    for (const candidate of candidates) {
      if (candidate.variant === 'wasm64') {
        this._runtimeNotes.push('core_mem64_attempt');
      }

      let factoryLoaded = false;
      let locatedWasmUrl: string | null = null;
      let initTimeoutError: Error | null = null;
      const loaderUrl = candidate.loaderUrl === null ? null : resolveCoreLoaderUrl(candidate.loaderUrl);
      if (candidate.loaderUrl !== null && loaderUrl !== null) redact.remember(candidate.loaderUrl, loaderUrl);
      // Set once this candidate's core is adopted. A candidate that was
      // discarded keeps its callbacks, which must not reach the adopted core.
      let candidateCore: LlamaCoreModule | null = null;
      let initTimer: ReturnType<typeof globalThis.setTimeout> | undefined;
      const pthreadStart = candidate.variant === 'custom'
        ? null
        : createPthreadWorkerStart({ pthreadScriptUrl: candidate.pthreadScriptUrl });
      if (pthreadStart) {
        if (pthreadStartGeneration === this._pthreadStartGeneration) {
          this._pendingPthreadStarts.add(pthreadStart);
        } else {
          pthreadStart.settle(false);
        }
      }
      // A factory that settles after its candidate was abandoned still owns a
      // running core and pthread pool; the bridge retires the ones it loaded.
      const ownsCandidate = candidate.variant !== 'custom';
      let abandoned = false;
      let resolvedRawCore: LlamaCoreModule | null = null;
      const retireAbandonedRawCore = (rawCore: LlamaCoreModule | null) => {
        if (!ownsCandidate || !rawCore) return;
        try {
          (rawCore as { llamadartRetire?: () => unknown }).llamadartRetire?.();
        } catch (_) {
          // Best-effort cleanup of a core nothing uses.
        }
      };
      const retireIfAbandonedLate = (pending: Promise<unknown>) => {
        pending.then(
          (rawCore) => {
            if (abandoned) {
              retireAbandonedRawCore(rawCore as LlamaCoreModule);
            } else {
              resolvedRawCore = rawCore as LlamaCoreModule;
            }
          },
          () => {},
        );
        return pending;
      };
      const checkNotAbandoned = () => {
        if (pthreadStartGeneration !== this._pthreadStartGeneration) {
          throw new Error(CORE_INIT_ABANDONED_MESSAGE);
        }
        pthreadStart?.checkNotAbandoned();
      };
      try {
        const moduleFactory = await candidate.loadFactory();
        factoryLoaded = true;
        checkNotAbandoned();
        const initTimeoutMs = this._resolveCoreInitTimeoutMs();
        const initTimeout = new Promise<never>((_, reject) => {
          initTimer = globalThis.setTimeout(() => {
            initTimeoutError = new Error(`Bridge core init timeout (${initTimeoutMs}ms)`);
            reject(initTimeoutError);
          }, initTimeoutMs);
        });
        candidateCore = guardCore(await Promise.race([
          retireIfAbandonedLate(Promise.resolve(moduleFactory({
          ...(pthreadStart ? { [PTHREAD_WORKER_HOOK]: pthreadStart.Worker } : {}),
          locateFile: (path: string, prefix: string) => {
            const isWasm = path.endsWith('.wasm');
            const resolved = (isWasm && candidate.wasmUrl) || `${prefix}${path}`;
            if (isWasm) locatedWasmUrl = resolved;
            redact.remember(resolved, normalizeAbsoluteUrl(resolved));
            return resolved;
          },
          print: (msg: unknown) => {
            this._emitLogger('log', typeof msg === 'string' ? redact.text(msg) : msg);
          },
          printErr: (msg: unknown) => {
            const text = redact.text(String(msg ?? ''));
            this._lastCoreErrorText = text;
            const trimmed = text.trim();
            if (trimmed.length > 0) {
              const loweredTrimmed = trimmed.toLowerCase();
              const isGenericAbort =
                loweredTrimmed === 'aborted(native code called abort())'
                || loweredTrimmed === 'native code called abort()'
                || loweredTrimmed === 'aborted';
              if (!isGenericAbort) {
                this._lastCoreErrorHint = trimmed;
              }
            }
            const classification = this._classifyCoreErrorLine(text);
            if (classification === 'ignore') {
              return;
            }

            if (classification === 'warmup') {
              if (this._logLevel >= 2) {
                this._suppressedWarmupWarningCount += 1;
                if (!this._didReportWarmupWarningSuppression) {
                  this._didReportWarmupWarningSuppression = true;
                  if (this._logLevel <= 2) {
                    this._emitLogger(
                      'log',
                      'info: suppressing verbose warmup op logs; set bridge/runtime log level to Debug to inspect all warmup details.',
                    );
                  }
                }
                this._pushRuntimeNote('warmup_warning_suppressed');
                return;
              }

              this._emitLogger('log', trimmed.length > 0 ? trimmed : text);
              return;
            }

            if (classification === 'warn') {
              this._emitLogger('warn', trimmed.length > 0 ? trimmed : text);
              return;
            }

            if (classification === 'info') {
              this._emitLogger('log', trimmed.length > 0 ? trimmed : text);
              return;
            }

            this._emitLogger('error', trimmed.length > 0 ? trimmed : text);
          },
          onAbort: (reason: unknown) => {
            const text = redact.text(String(reason ?? '')).trim();
            if (text.length > 0) {
              const token = text
                .slice(0, 120)
                .replace(/[\s;=]+/g, '_')
                .replace(/[^a-zA-Z0-9._:-]/g, '');
              if (token.length > 0) {
                this._runtimeNotes.push(`core_abort:${token}`);
              }
              this._emitLogger('error', `core abort: ${text}`);
            } else {
              this._runtimeNotes.push('core_abort');
              this._emitLogger('error', 'core abort');
            }
            retireCore(candidateCore, text);
          },
          }))),
          initTimeout,
          ...(pthreadStart ? [pthreadStart.failed] : []),
        ]) as LlamaCoreModule, (cause, stats) => this._handleCoreRetired(cause, stats));
        checkNotAbandoned();
        if (pthreadStart?.refused()) {
          // The refusal is classified later and `failed` rejects only then.
          // Disposal stops the classifier, so it has to end this wait itself.
          let wake!: () => void;
          const abandonedWait = new Promise<void>((resolve) => { wake = resolve; });
          this._coreInitAbandonWaiters.add(wake);
          try {
            await Promise.race([pthreadStart.failed, initTimeout, abandonedWait]);
          } finally {
            this._coreInitAbandonWaiters.delete(wake);
          }
          checkNotAbandoned();
        }
        this._core = candidateCore;
        this._ownsCore = candidate.variant !== 'custom';
        this._pthreadStart = pthreadStart?.mode() ?? 'direct';

        this._coreVariant = candidate.variant === 'wasm64' ? 'wasm64' : 'wasm32';
        this._memory64FallbackReason = memory64FallbackReason;
        const threading = this._coreSupportsPthreads() ? 'threaded' : 'single-thread';
        this._applyCoreLogLevel();
        this._assertCoreLive(candidateCore);
        this._corePreflight = {
          variant: candidate.variant === 'wasm64' ? 'memory64' : 'wasm32',
          threading,
          execution: 'main-thread',
          fallback: memory64FallbackReason !== null,
          fallbackReason: memory64FallbackReason,
          loaderUrl,
          wasmUrl: locatedWasmUrl ?? candidate.wasmUrl ?? null,
          remoteFetchAbort: threading === 'threaded'
            && typeof candidateCore._llamadart_webgpu_remote_fetch_cancel_begin === 'function',
        };
        this._onCoreCaps?.(this._corePreflight.remoteFetchAbort!);
        if (candidate.variant === 'wasm64') {
          this._runtimeNotes.push('core_mem64_active');
        } else if (candidate.variant === 'wasm32') {
          this._runtimeNotes.push('core_wasm32_active');
        }

        break;
      } catch (caught) {
        const error = pthreadStart && caught !== initTimeoutError ? pthreadStart.failure(caught) : caught;
        // A disposed runtime has no use for another core or an asset diagnosis.
        if (this._coreRetired || isCoreRetired(candidateCore)
          || pthreadStartGeneration !== this._pthreadStartGeneration) throw redact.error(error);
        lastError = error;
        if (candidate.variant === 'wasm64') {
          const reason = initTimeoutError && error === initTimeoutError
            ? 'timeout'
            : factoryLoaded && isMemory64Unsupported() ? 'unsupported' : 'init_error';
          memory64FallbackReason = reason;
          this._runtimeNotes.push('core_mem64_unavailable');
          this._runtimeNotes.push(`core_mem64_unavailable:${reason}`);
          this._emitLogger('warn', `Memory64 core unavailable (${reason}). Trying the wasm32 core.`);
          continue;
        }
      } finally {
        const adopted = candidateCore !== null && this._core === candidateCore && !isCoreRetired(candidateCore);
        if (!adopted) {
          abandoned = true;
          if (candidateCore !== null) {
            if (ownsCandidate) {
              try {
                releaseCore(candidateCore);
              } catch (_) {
                // Best-effort cleanup of a core nothing uses.
              }
            }
          } else {
            retireAbandonedRawCore(resolvedRawCore);
          }
        }
        resolvedRawCore = null;
        // The pending timer would keep the core reachable after disposal or retirement.
        if (initTimer !== undefined) globalThis.clearTimeout(initTimer);
        if (pthreadStart) {
          pthreadStart.settle(adopted);
          this._pendingPthreadStarts.delete(pthreadStart);
        }
      }

      const asset = factoryLoaded ? 'wasm' : 'loader';
      const assetUrl = factoryLoaded ? locatedWasmUrl : candidate.loaderUrl;
      const skipDiagnostic = factoryLoaded
        ? (initTimeoutError !== null && lastError === initTimeoutError)
          || lastError instanceof CrossOriginIsolationError || lastError instanceof BlobWorkerBlockedError
        : lastError instanceof SyntaxError || lastError instanceof ReferenceError
          || lastError instanceof MissingCoreFactoryExportError;
      if (assetUrl !== null && !skipDiagnostic) {
        const url = asset === 'loader' ? resolveCoreLoaderUrl(assetUrl) : normalizeAbsoluteUrl(assetUrl);
        if (!diagnosticUrls?.has(url)) {
          diagnosticUrls?.add(url);
          const assetError = await probeUnavailableCoreAsset(url, asset, 'wasm32', redact.remember);
          if (assetError) throw assetError;
        }
      }
      throw redact.error(lastError);
    }

    if (!this._core) {
      throw lastError || new Error('Failed to initialize bridge core module');
    }

    return this._core;
  }

  async preflightCore(): Promise<CorePreflightResult> {
    const core = await this._ensureCore();
    this._assertCoreLive(core);
    const externalModelReader = this._coreReadsExternalModels(core);
    return {
      ...this._corePreflight!,
      externalModelReader,
      callerModelSource: externalModelReader,
      callerModelSourceListsAndCompanions: externalModelReader
        && typeof core._llamadart_webgpu_draft_model_load_external === 'function',
      buildIdentity: this._coreBuildIdentity(core),
    };
  }

  _coreBuildIdentity(core: LlamaCoreModule): string | null {
    if (typeof core._llamadart_webgpu_build_identity !== 'function') return null;
    const identity = core.ccall('llamadart_webgpu_build_identity', 'string', [], []);
    if (typeof identity !== 'string') throw new Error('Invalid build identity from the Wasm core.');
    return identity;
  }

  _coreReadsExternalModels(core: LlamaCoreModule): boolean {
    try {
      const apiVersion = typeof core._llamadart_webgpu_js_model_fs_api_version === 'function'
        ? Number(core.ccall('llamadart_webgpu_js_model_fs_api_version', 'number', [], []))
        : 0;
      return supportsExternalModelReader(core, apiVersion);
    } catch (_) {
      return false;
    }
  }

  _requireCallerModelSource(core: LlamaCoreModule, value: unknown): CallerModelSource {
    if (!isCallerModelSource(value)) {
      throw new ModelStagingError(
        'MODEL_SOURCE_INVALID',
        'A model source must be a Blob, a File or a FileSystemFileHandle.',
      );
    }
    this._requireExternalModelReader(core);
    return value;
  }

  _requireExternalModelReader(core: LlamaCoreModule) {
    if (!this._coreReadsExternalModels(core)) {
      throw new ModelStagingError(
        'MODEL_SOURCE_UNSUPPORTED',
        'This core cannot read a model from a caller source. It needs JS model filesystem API version 5 or later.',
      );
    }
  }

  async _stageCallerModelSource(
    core: LlamaCoreModule,
    modelPath: string,
    mountId: number,
    assertMountOwned: () => void,
    source: CallerModelSource,
    signal: AbortSignal | null,
    split?: CallerSplitShard,
  ): Promise<StagedCallerSource> {
    const opened = await openCallerModelSource(source, { worker: this._isWorkerRuntime(), signal });
    try {
      await inspectCallerModel(opened.reader, split);
      // Unlinking the staging file ends its reads. The worker's OPFS lock stays
      // open until the object loaded from it is freed.
      const hold = opened.kind === 'caller_opfs_sync' ? opened.reader : null;
      const reader = hold ? { ...opened.reader, close() {} } : opened.reader;
      if (!this._bindExternalModelFile(core, modelPath, mountId, reader, assertMountOwned)) {
        throw new ModelStagingError(
          'MODEL_STAGING_MOUNT_FAILED',
          'The model source could not be attached to the staging mount.',
        );
      }
      return { ...opened, reader, hold };
    } catch (error) {
      closeCallerSourceHold(opened.reader);
      throw error;
    }
  }

  async _probeBackends(diagnosticUrls: Set<string>, redact: ReturnType<typeof createCoreAssetUrlRedactor>) {
    const pthreadStartGeneration = this._pthreadStartGeneration;
    try {
      const core = await this._ensureCore(diagnosticUrls, redact);
      if (pthreadStartGeneration !== this._pthreadStartGeneration) {
        throw new Error(CORE_INIT_ABANDONED_MESSAGE);
      }
      const probeResult = Number(
        await core.ccall('llamadart_webgpu_probe', 'number', [], [], { async: true }),
      );
      if (pthreadStartGeneration !== this._pthreadStartGeneration) {
        throw new Error(CORE_INIT_ABANDONED_MESSAGE);
      }
      const json = core.ccall('llamadart_webgpu_backends_json', 'string', [], []);

      let parsed = [];
      try {
        parsed = JSON.parse(json || '[]');
      } catch (_) {
        parsed = [];
      }

      this._backendLabels = Array.isArray(parsed)
        ? parsed.map((v) => String(v))
        : [];
      this._gpuActive = probeResult === 1;
    } catch (error) {
      this._backendLabels = [];
      this._gpuActive = false;
      if (error instanceof BlobWorkerBlockedError || error instanceof CoreAssetError
        || error instanceof CrossOriginIsolationError || error instanceof ModelUnloadedError
        || pthreadStartGeneration !== this._pthreadStartGeneration) throw error;
    }

    return this._gpuActive;
  }

  async loadModelFromUrl(
    url: ModelSource,
    options: RuntimeLoadModelOptions = {},
    resolvedLoadState: ResolvedLoadState | null = null,
  ) {
    const previousGpuActive = this._gpuActive;
    const previousBackendLabels = this._backendLabels;
    try {
      let contextSize = await this._loadModelFromUrl(url, options, resolvedLoadState);
      const core = this._core!;
      if (options.rerankingContext === true) {
        try {
          await this._createRerankingContext(false);
          contextSize = this._nCtx;
        } catch (error) {
          if (!this._coreRetired && this._modelBytes > 0) await this._releaseLoadedModel(core);
          throw error;
        }
      }
      const metadata = this.getModelMetadata();
      this._assertCoreLive(core);
      publishSharedCoreState(core, {
        ownerId: this._runtimeId,
        loaded: true,
        metadata,
        contextSize,
        gpuActive: this.isGpuActive(),
        backendName: this.getBackendName(),
        supportsVision: false,
        supportsAudio: false,
      });
      return 1;
    } catch (error) {
      const core = this._core;
      if (!this._coreRetired) {
        const unloaded = core && readSharedCoreState(core)?.loaded === false;
        if (unloaded) {
          this._modelBytes = 0;
          this._mmProjPath = null;
          this._mmSupportsVision = false;
          this._mmSupportsAudio = false;
        }
        this._gpuActive = this._modelBytes > 0 && previousGpuActive;
        if (this._modelBytes > 0) this._backendLabels = previousBackendLabels;
      }
      throw error;
    }
  }

  async _loadModelFromUrl(
    url: ModelSource,
    options: RuntimeLoadModelOptions,
    resolvedLoadState: ResolvedLoadState | null,
  ) {
    const operationSignal = options?.signal || null;
    const abortMessage = 'Model load was cancelled.';
    throwIfAborted(operationSignal, abortMessage);
    this._abortRequested = false;
    this._runtimeNotes = [
      ...this._startNotes,
      ...(this._core && this._memory64FallbackReason
        ? ['core_mem64_unavailable', `core_mem64_unavailable:${this._memory64FallbackReason}`]
        : []),
    ];
    this._suppressedWarmupWarningCount = 0;
    this._didReportWarmupWarningSuppression = false;
    // Backend probing can swallow a failed initialization and retry below.
    const diagnosticUrls = new Set<string>();
    const redact = createCoreAssetUrlRedactor();
    await this._probeBackends(diagnosticUrls, redact);
    const gpuAvailable = this._gpuActive;
    throwIfAborted(operationSignal, abortMessage);

    const core = await this._ensureCore(diagnosticUrls, redact);
    throwIfAborted(operationSignal, abortMessage);

    const suppliedSource = options.callerModelSource;
    const callerSource = suppliedSource === undefined
      ? null
      : isCallerModelSourceList(suppliedSource)
        ? suppliedSource
        : this._requireCallerModelSource(core, suppliedSource);
    const callerShards = callerSource ? [callerSource].flat() : null;
    if (Array.isArray(callerSource)) this._requireExternalModelReader(core);
    const modelUrls = callerShards ? callerModelShardUrls(callerShards.length) : expandModelShardUrls(url);
    if (modelUrls.length === 0) {
      throw new Error('Model URL is empty.');
    }
    // Release before any per-load option below changes, so a refused release
    // leaves the current model and its configuration intact.
    await this._releaseLoadedModel(core);
    this._gpuActive = gpuAvailable;
    this._mmProjSourceUrl = null;
    this._mmProjSourceOptions = undefined;

    const configuredPoolHint = Number(this._threadPoolSizeHint);
    this._syncThreadPoolSizeHintFromCore();
    const coreSupportsPthreads = this._coreSupportsPthreads();
    this._pushRuntimeNote(`core_pthreads:${coreSupportsPthreads ? 1 : 0}`);
    if (coreSupportsPthreads) {
      this._pushRuntimeNote(`pthread_start:${this._pthreadStart}`);
    } else {
      this._pushRuntimeNote('core_single_thread');
    }
    if (
      !coreSupportsPthreads
      && Number.isFinite(configuredPoolHint)
      && configuredPoolHint > 1
    ) {
      this._runtimeNotes.push('threads_capped_no_pthread');
    }

    this._nCtx = Number(options.nCtx) > 0 ? Number(options.nCtx) : this._nCtx;

    const requestedThreads = Number(options.nThreads);
    if (Number.isFinite(requestedThreads) && requestedThreads > 0) {
      this._threads = this._capThreadsToPool(requestedThreads);
    } else {
      this._threads = this._capThreadsToPool(this._resolveAutoThreadCount());
    }

    const requestedThreadsBatch = Number(options.nThreadsBatch);
    if (Number.isFinite(requestedThreadsBatch) && requestedThreadsBatch > 0) {
      this._threadsBatch = this._capThreadsToPool(
        requestedThreadsBatch,
        { noteTag: 'threads_batch_capped_pool' },
      );
    } else {
      this._threadsBatch = this._threads;
    }

    const requestedGpuLayers = Number(options.nGpuLayers);
    if (Number.isFinite(requestedGpuLayers)) {
      this._nGpuLayers = Math.trunc(requestedGpuLayers);
    }

    if (effectiveOffloadedGpuLayers(this._nGpuLayers) > 0 && !gpuAvailable) {
      const unavailable = await describeWebGpuUnavailable();
      throwIfAborted(operationSignal, abortMessage);
      this._pushRuntimeNote(`gpu_unavailable:${unavailable.reason}`);
      const detail = {
        no_webgpu: 'this browser has no navigator.gpu',
        no_adapter: 'the browser returned no WebGPU adapter',
        adapter_missing_shader_f16: `the ${unavailable.adapter || 'WebGPU'} adapter lacks shader-f16`,
        unknown: 'the core registered no WebGPU device',
      }[unavailable.reason];
      this._emitLogger('warn', `WebGPU is unavailable (${detail}); loading on the WebAssembly CPU runtime.`);
    }

    const isCpuModelMode = this._nGpuLayers === 0;

    const requestedBatch = Number(options.nBatch);
    this._nBatch = Number.isFinite(requestedBatch) && requestedBatch > 0
      ? Math.max(32, Math.trunc(requestedBatch))
      : (isCpuModelMode ? Math.min(this._nCtx, 512) : 0);

    const requestedUbatch = Number(options.nUbatch);
    this._nUbatch = Number.isFinite(requestedUbatch) && requestedUbatch > 0
      ? Math.max(32, Math.trunc(requestedUbatch))
      : (isCpuModelMode ? Math.min(this._nBatch || 256, 256) : 0);

    if (this._nBatch > 0 && this._nBatch > this._nCtx) {
      this._nBatch = this._nCtx;
    }
    if (this._nUbatch > 0 && this._nBatch > 0 && this._nUbatch > this._nBatch) {
      this._nUbatch = this._nBatch;
    }

    if (resolvedLoadState) {
      Object.assign(this, resolvedLoadState);
      // A replacement core can have a smaller pool; retain its safety cap.
      this._threads = this._capThreadsToPool(this._threads);
      this._threadsBatch = this._capThreadsToPool(this._threadsBatch, { noteTag: 'threads_batch_capped_pool' });
    } else {
      this._resolveNativeLoadOptions(options);
    }

    if (Number.isFinite(this._threadPoolSizeHint) && this._threadPoolSizeHint! > 0) {
      this._pushRuntimeNote(`thread_pool_size:${this._threadPoolSizeHint}`);
    }

    // Only a core that never posts shared memory gets here without isolation.
    if (!canPostSharedMemory()) {
      this._runtimeNotes.push('threads_capped_no_coi');
      this._threads = Math.min(this._threads, 1);
      this._threadsBatch = Math.min(this._threadsBatch, 1);
    }

    this._pushRuntimeNote(`threads_batch:${this._threadsBatch}`);
    if (this._nBatch > 0) {
      this._pushRuntimeNote(`n_batch:${this._nBatch}`);
    }
    if (this._nUbatch > 0) {
      this._pushRuntimeNote(`n_ubatch:${this._nUbatch}`);
    }
    if (this._nSeqMax > 0) {
      this._pushRuntimeNote(`n_seq_max:${this._nSeqMax}`);
    }
    if (!resolvedLoadState && isCpuModelMode && !Number.isFinite(requestedBatch) && !Number.isFinite(requestedUbatch)) {
      this._runtimeNotes.push('cpu_batch_tuned_default');
    }

    this._effectiveGpuLayers = this._nGpuLayers;
    if (!gpuAvailable) {
      this._effectiveGpuLayers = 0;
    } else if (this._isAppleSafari) {
      const capped = capSafariGpuLayers(this._nGpuLayers, this._safariDefaultMaxGpuLayers, options.safariMaxGpuLayers);
      this._effectiveGpuLayers = capped.effective;
      if (capped.capped) {
        this._runtimeNotes.push(`safari_gpu_layers_capped:${capped.effective}`);
      }
    } else if (this._isSafari && this._nGpuLayers > 0) {
      const requestedSafariMaxLayers = Number(options.safariMaxGpuLayers);
      const safariMaxGpuLayers = Number.isFinite(requestedSafariMaxLayers)
        ? Math.max(1, Math.trunc(requestedSafariMaxLayers))
        : this._safariDefaultMaxGpuLayers;

      if (this._nGpuLayers > safariMaxGpuLayers) {
        this._nGpuLayers = safariMaxGpuLayers;
        this._effectiveGpuLayers = safariMaxGpuLayers;
        this._runtimeNotes.push(`safari_gpu_layers_capped:${safariMaxGpuLayers}`);
      }
    }

    this._loadedModelUrl = cloneModelSource(url);
    this._loadedCallerSource = callerSource;
    if (modelUrls.length > 1) {
      this._runtimeNotes.push(`model_split_detected:${modelUrls.length}`);
    }

    let loadedViaRemoteFetch = false;
    let remoteFetchReloadUrl = null;
    const remoteFetchReloadChunkBytes = this._resolveRemoteFetchChunkBytes(options);
    if (callerSource) {
      this._runtimeNotes.push('model_fetch_backend_skipped_caller_source');
    } else if (modelUrls.length === 1) {
      const remoteResult = await this._tryLoadModelFromRemoteFetchBackend(
        core,
        modelUrls[0],
        options,
      );
      loadedViaRemoteFetch = remoteResult.loaded === true;
      if (loadedViaRemoteFetch) {
        remoteFetchReloadUrl = modelUrls[0];
      }
    } else {
      this._runtimeNotes.push('model_fetch_backend_skipped_split');
    }

    let effectiveNctx: number | null;
    let stagingMountPath: string | null = null;
    let useJsBackedStaging = false;
    let assertMountOwned: (() => void) | undefined;
    try {
      if (loadedViaRemoteFetch) {
        await this._runSafariGpuProbe(core, options, { jsBacked: false, remoteFetch: true }, async (candidateLayers) => {
          const reloadUrl = remoteFetchReloadUrl || modelUrls[0] || null;
          if (!reloadUrl) {
            return -1;
          }

          this._runtimeNotes.push(`safari_probe_remote_fetch_retry:${candidateLayers}`);
          return this._callNativeRemoteFetchLoad(
            core, reloadUrl, candidateLayers, remoteFetchReloadChunkBytes, options);
        });
      } else {
      useJsBackedStaging = callerSource ? true : this._usesJsBackedStaging(core);
      let modelDir = '/models';
      let stagingMountId = 0;
      if (useJsBackedStaging) {
        const mountPath = this._mountJsBackedStaging(core, 'model_staging_js_backed');
        stagingMountPath = mountPath;
        stagingMountId = this._activeJsStagingMounts.get(mountPath) || 0;
        assertMountOwned = () => this._assertJsStagingMountOwned(core, mountPath, stagingMountId);
        modelDir = mountPath;
      } else {
        ensureFsDirectory(core.FS, '/models');
      }
      const heapResidentStaging = shouldUseHeapResidentStaging({
        jsBackedStaging: useJsBackedStaging,
        nativeGpuLayers: this._effectiveGpuLayers,
        useMmapDisabled: this._useMmapDisabled,
        useMlock: this._useMlock,
        shardCount: modelUrls.length,
      });

      const progressCallback = typeof options.progressCallback === 'function'
        ? options.progressCallback
        : null;
      const shardLoaded = new Array(modelUrls.length).fill(0);
      const shardTotals = callerShards?.map(({ size }) => size) ?? new Array(modelUrls.length).fill(0);
      const emitAggregateProgress = () => {
        if (!progressCallback) {
          return;
        }

        const loaded = sumProgressValues(shardLoaded);
        const total = sumProgressValues(shardTotals);
        progressCallback({
          loaded,
          total: total > 0 ? total : loaded,
        });
      };

      const modelPaths = [];
      const ownedPaths: string[] = [];
      if (useJsBackedStaging) {
        this._ownedModelPaths = ownedPaths;
        this._ownedModelMount = stagingMountPath && stagingMountId > 0
          ? { mountPath: stagingMountPath, mountId: stagingMountId }
          : null;
      } else {
        this._ownedModelPaths = [];
        this._ownedModelMount = null;
      }
      this._modelFilesUseJsStaging = useJsBackedStaging;
      let totalModelBytes = 0;
      const cacheName = this._resolveCacheName(options);
      const externalCapable = useJsBackedStaging && this._supportsExternalReaders(core);
      const externalReaders: ExternalModelReader[] = [];
      const verifyCallerSources: Array<() => Promise<void>> = [];
      const cachedReaders = new Set<ExternalModelReader>();
      let useCachedReaders = externalCapable;
      let bypassCacheOnRetry = false;
      const maxStreamResumeRetries = Number.isFinite(options.streamResumeRetries)
        ? Math.max(0, Math.trunc(options.streamResumeRetries as number))
        : 8;
      const streamChunkTimeoutMs = this._resolveStreamChunkTimeoutMs(
        options,
        90000,
      );

      const loadStagedModel = async (gpuLayers: number) => {
        await this._armNativeLoadCancel(core, options, 'staged');
        this._externalModelLoad = externalReaders.length > 0;
        try {
          const rc = Number(
            await core.ccall(
              'llamadart_webgpu_load_model',
              'number',
              [
                'string',
                'number',
                'number',
                'number',
                'number',
                'number',
                'number',
                ...this._nativeLoadOptionTypes(),
              ],
              [
                this._modelPath,
                this._nCtx,
                this._threads,
                this._threadsBatch,
                this._nBatch,
                this._nUbatch,
                gpuLayers,
                ...this._nativeLoadOptionValues(),
              ],
              { async: true },
            ),
          );
          this._publishFailedNativeLoad(core, rc);
          if (rc === REMOTE_FETCH_CANCELLED_RC) {
            this._runtimeNotes.push('model_load_cancelled');
            throw createAbortError(abortMessage);
          }
          return rc;
        } finally {
          this._externalModelLoad = false;
        }
      };

      const checkStagedModelRead = async (rc: number, loadAttempt: number) => {
        const readFailure = externalReadFailure(externalReaders);
        if (readFailure) {
          if (rc === 0) {
            // Discard the model if the native load returned success after a failed read.
            await this._discardNativeModel(core);
          }
          this._pushRuntimeNote('model_read_failed');
          if (loadAttempt === 0 && [...cachedReaders].some((reader) => reader.failure)) {
            this._pushRuntimeNote('model_cache_entry_invalid');
            throw new ExternalReadRetry();
          }
          const prefix = 'Failed to load GGUF model';
          const errorMessage = rc === 0 ? prefix : this._coreErrorMessage(prefix, rc);
          const reason = readFailure.error instanceof Error ? readFailure.error.message : String(readFailure.error);
          throw new ModelStagingError('MODEL_READ_FAILED', `${errorMessage} (model read failed: ${reason})`);
        }
        if (rc === 0 && verifyCallerSources.length > 0) {
          try {
            for (const verify of verifyCallerSources) await verify();
          } catch (error) {
            await this._discardNativeModel(core);
            this._pushRuntimeNote('model_source_changed_during_load');
            throw error;
          }
        }
      };
      const resolvedGpuLayers = this._nGpuLayers;
      const initialGpuLayers = this._effectiveGpuLayers;
      for (let loadAttempt = 0; ; loadAttempt += 1) {
      let initialModelLoaded = false;
      try {
        for (let shardIndex = 0; shardIndex < modelUrls.length; shardIndex += 1) {
          const shardUrl = modelUrls[shardIndex];
          const fileName = basenameFromUrl(shardUrl);
          const modelPath = `${modelDir}/${fileName}`;
          modelPaths.push(modelPath);

          let shardBytes = 0;
          let resumeOffset = 0;
          let resumeAttempt = 0;
          let activeShardUrl = shardUrl;
          let knownTotalBytes = 0;
          let resumeIdentity: ResumeIdentity | null = null;
          let minimumShardBytes = 0;
          let heapFileBytes: number | null = null;
          let heapUnavailableReason: string | undefined;
          let bypassShardCache = bypassCacheOnRetry;
          let opfsDownload: OpfsModelDownload | null = null;
          let externalStaged = false;
          const shardCacheKey = normalizeAbsoluteUrl(shardUrl);
          const cacheable = !callerSource && options.useCache !== false && isModelCacheUrl(shardCacheKey);

          const restartShard = (reason: 'url' | 'range' | 'etag' | 'cache' | 'opfs') => {
            this._runtimeNotes.push('model_stream_restart:' + reason);
            if (opfsDownload && reason !== 'opfs') {
              try {
                opfsDownload.reset();
              } catch (_) {
                void opfsDownload.dispose();
                opfsDownload = null;
                this._runtimeNotes.push('model_opfs_fallback:reset');
              }
            }
            if (resumeAttempt >= maxStreamResumeRetries) {
              if (reason === 'cache') {
                throw new Error('Cached model entry remained damaged and the retry limit was reached.');
              }
              throw new Error('Model shard changed during download and the retry limit was reached.');
            }
            resumeAttempt += 1;
            activeShardUrl = shardUrl;
            resumeOffset = 0;
            knownTotalBytes = 0;
            resumeIdentity = null;
            minimumShardBytes = 0;
            shardLoaded[shardIndex] = 0;
            shardTotals[shardIndex] = 0;
            emitAggregateProgress();
          };

          let activeOpfsDownload: OpfsModelDownload | null = null;
          try {
            const source = callerShards?.[shardIndex];
            if (source) {
              if (!ownedPaths.includes(modelPath)) ownedPaths.push(modelPath);
              const split = modelUrls.length > 1 ? { index: shardIndex, count: modelUrls.length } : undefined;
              const opened = await this._stageCallerModelSource(
                core, modelPath, stagingMountId, assertMountOwned!, source, operationSignal, split,
              );
              externalReaders.push(opened.reader);
              if (opened.hold) this._callerSourceHolds.push(opened.hold);
              verifyCallerSources.push(opened.verify);
              shardBytes = opened.reader.size;
              externalStaged = true;
              this._modelCacheState = 'disabled';
              this._modelSource = 'caller';
              this._pushRuntimeNote('model_source:caller');
              this._pushRuntimeNote('model_reader:' + opened.kind);
            }
            if (!externalStaged && useCachedReaders && cacheable && options.force !== true) {
              const cached = await openCachedExternalModel(cacheName, shardCacheKey, {
                worker: this._isWorkerRuntime(),
                wholeBody: !this._isWebKit,
                signal: operationSignal,
              });
              if (cached) {
                if (!ownedPaths.includes(modelPath)) ownedPaths.push(modelPath);
                if (this._bindExternalModelFile(core, modelPath, stagingMountId, cached.reader, assertMountOwned!)) {
                  externalReaders.push(cached.reader);
                  cachedReaders.add(cached.reader);
                  shardBytes = cached.reader.size;
                  externalStaged = true;
                  this._modelCacheState = 'hit';
                  this._modelSource = 'cache';
                  this._pushRuntimeNote('model_cache_hit');
                  this._pushRuntimeNote('model_reader:' + cached.kind);
                }
              }
            }
            if (!externalStaged && externalCapable && cacheable && !bypassShardCache && this._isWorkerRuntime()) {
              try {
                opfsDownload = await createOpfsModelDownload(cacheName, shardCacheKey, operationSignal);
              } catch (error) {
                if (operationSignal?.aborted) throw error;
                opfsDownload = null;
              }
              if (opfsDownload) this._pushRuntimeNote('model_opfs_download');
            }
            while (!externalStaged) {
              throwIfAborted(operationSignal, abortMessage);
              const requestHeaders = resumeOffset > 0
                ? { Range: `bytes=${resumeOffset}-` }
                : null;

              const response = await this._getCachedModelResponse(activeShardUrl, {
                ...options,
                requireReadableStream: true,
                readDecodedCacheSize: heapResidentStaging && !opfsDownload,
                useCache: requestHeaders || bypassShardCache || opfsDownload ? false : options.useCache,
                force: requestHeaders ? true : options.force,
                requestHeaders,
              });
              if (bypassShardCache) this._modelCacheState = 'bypassed';
              if (!response.ok) {
                throw new Error(
                  `Failed to fetch model shard: ${response.status} ${response.statusText}`,
                );
              }

              const responseUrl =
                typeof response.url === 'string' && response.url.length > 0
                  ? response.url
                  : activeShardUrl;
              if (responseUrl !== activeShardUrl) {
                activeShardUrl = responseUrl;
                if (resumeOffset > 0) {
                  this._runtimeNotes.push('model_stream_resume_redirect');
                }
              }

              if (resumeOffset > 0 && response.status !== 206) {
                this._runtimeNotes.push(`model_stream_resume_status:${response.status}`);
                throw new Error(
                  `Range resume not honored for model shard: ${response.status} ${response.statusText}`,
                );
              }

              let expectedShardBytes: number | null = null;
              if (resumeOffset > 0 && resumeIdentity) {
                const resume = classifyResumeResponse(
                  resumeIdentity, response, responseUrl, resumeOffset, minimumShardBytes,
                );
                if (resume.verdict === 'changed') {
                  await response.body?.cancel().catch(() => {});
                  restartShard(resume.reason);
                  continue;
                }
                this._runtimeNotes.push('model_stream_resume_' + resume.verdict);
                expectedShardBytes = resume.expectedBytes;
                resumeIdentity.total = resume.total;
                if (resume.validator) {
                  resumeIdentity.resumedStrongEtags.set(resume.validator.encoding, resume.validator.etag);
                }
              }

              if (!hasReadableResponseStream(response)) {
                this._runtimeNotes.push('model_response_nostream');
                const declaredBytes = inferResponseTotalBytes(response, 0);
                const declaredText = declaredBytes > 0 ? `${declaredBytes} bytes` : 'unknown size';
                throw new Error(
                  `Model response did not expose a readable stream (${declaredText}).`,
                );
              }
              this._runtimeNotes.push('model_response_stream');

              const decodedCacheSize = cachedModelSizes.get(response);
              const responseTotal = decodedCacheSize ?? inferResponseTotalBytes(response, knownTotalBytes);
              let fullGetSpanBytes: number | null = null;
              if (resumeOffset === 0) {
                resumeIdentity = captureResumeIdentity(response, responseUrl);
                if (!resumeIdentity) {
                  await response.body?.cancel().catch(() => {});
                  throw createModelTransferLengthError('Model response reported conflicting Content-Range and X-Linked-Size totals.');
                }
                resumeIdentity.total ??= decodedCacheSize ?? null;
                expectedShardBytes = resumeIdentity.total;
                fullGetSpanBytes = resumeIdentity.initialSpanBytes;
              }
              const responseEndBytes = response.status === 206 ? fullGetSpanBytes ?? expectedShardBytes : null;
              // A declared end from an earlier partial response is a lower bound on the shard size.
              minimumShardBytes = Math.max(minimumShardBytes, expectedShardBytes ?? 0, fullGetSpanBytes ?? 0);
              if (responseTotal > 0) {
                knownTotalBytes = responseTotal;
                shardTotals[shardIndex] = responseTotal;
              }

              try {
                if (useJsBackedStaging && !ownedPaths.includes(modelPath)) {
                  ownedPaths.push(modelPath);
                }
                const download = opfsDownload;
                const directWriter = download
                  ? {
                      writeChunk: (chunk: Uint8Array, position: number) => download.writeChunk(chunk, position),
                      assertMountOwned,
                    }
                  : assertMountOwned
                  ? this._openDirectJsWriter(
                      core,
                      modelPath,
                      resumeOffset === 0 && knownTotalBytes > 0 ? knownTotalBytes : 0,
                      resumeOffset > 0,
                      assertMountOwned,
                      // The block cannot grow, so it needs the exact decoded size.
                      heapResidentStaging && resumeOffset === 0 && expectedShardBytes !== null
                        ? expectedShardBytes
                        : 0,
                    )
                  : null;
                if (resumeOffset === 0) {
                  heapFileBytes = directWriter?.heapResident ? expectedShardBytes : null;
                  heapUnavailableReason = heapResidentStaging && !download && expectedShardBytes === null
                    ? 'unknown_size'
                    : directWriter?.heapUnavailableReason;
                }
                const exclusiveResponse = !teedModelResponses.has(response);
                shardBytes = await writeResponseToFsFileWithProgress(
                  response,
                  core.FS,
                  modelPath,
                  progressCallback
                    ? (progress) => {
                        const loaded = Number(progress?.loaded) || 0;
                        const total = Number(progress?.total) || 0;
                        shardLoaded[shardIndex] = loaded;
                        if (total > 0) {
                          shardTotals[shardIndex] = total;
                        }
                        emitAggregateProgress();
                      }
                    : null,
                  {
                    useBigIntPosition: this._coreVariant === 'wasm64',
                    skipMemoryReservation: useJsBackedStaging,
                    memory64ReservationLimitBytes: this._coreVariant === 'wasm64' && !useJsBackedStaging && resumeOffset === 0
                      ? this._heapHeadroomBytes(core)
                      : null,
                    directWriter,
                    // The cache tee and staging writer share each network buffer.
                    useByob: exclusiveResponse,
                    releaseConsumedChunks: exclusiveResponse,
                    startOffset: resumeOffset,
                    heapFileBytes,
                    preservePartialOnError: true,
                    totalBytes: knownTotalBytes,
                    chunkTimeoutMs: streamChunkTimeoutMs,
                    signal: operationSignal,
                    abortMessage,
                  },
                );
                const expectedBytes = fullGetSpanBytes !== null && shardBytes !== fullGetSpanBytes
                  ? fullGetSpanBytes
                  : expectedShardBytes;
                if (expectedBytes !== null && shardBytes !== expectedBytes) {
                  throw createModelTransferLengthError(
                    'Model response staged ' + shardBytes + ' bytes, expected ' + expectedBytes + '.',
                  );
                }
                if (shardBytes < minimumShardBytes) {
                  throw createModelTransferLengthError(
                    'Model response staged ' + shardBytes + ' bytes, expected at least ' + minimumShardBytes + '.',
                  );
                }
                await this._settleModelCacheStore(response);
                if (heapFileBytes !== null) {
                  this._pushRuntimeNote('model_staging_heap_resident');
                } else if (heapUnavailableReason) {
                  this._pushRuntimeNote(`model_staging_heap_resident_unavailable:${heapUnavailableReason}`);
                }
                break;
              } catch (error) {
                if (assertMountOwned && !isCoreRetired(core)) {
                  assertMountOwned();
                }
                const text = String(error || '').toLowerCase();
                const loadedBytes = Number(
                  (error as { llamadartLoadedBytes?: unknown } | null | undefined)?.llamadartLoadedBytes,
                );
                const rangeOverrun = responseEndBytes !== null && loadedBytes > responseEndBytes;
                if (Number.isFinite(loadedBytes) && loadedBytes >= 0) {
                  const normalizedLoaded = Math.trunc(loadedBytes);
                  this._runtimeNotes.push(`model_fs_write_loaded:${normalizedLoaded}`);
                  if (!rangeOverrun && normalizedLoaded > resumeOffset) {
                    resumeOffset = normalizedLoaded;
                    shardLoaded[shardIndex] = normalizedLoaded;
                    if (knownTotalBytes > 0 && shardTotals[shardIndex] < knownTotalBytes) {
                      shardTotals[shardIndex] = knownTotalBytes;
                    }
                    emitAggregateProgress();
                  }
                }

                const stagingAllocError = useJsBackedStaging
                  ? this._consumeStagingAllocFailure(
                      core,
                      error,
                      knownTotalBytes > 0 ? knownTotalBytes : resumeOffset,
                    )
                  : null;

                if (opfsDownload && error instanceof OpfsWriteError) {
                  this._runtimeNotes.push('model_opfs_fallback:write');
                  void opfsDownload.dispose();
                  opfsDownload = null;
                  restartShard('opfs');
                  continue;
                }

                if (!stagingAllocError && error instanceof ModelCacheEntryError) {
                  this._runtimeNotes.push('model_cache_entry_invalid');
                  bypassShardCache = error.retryWithoutCache;
                  if (bypassShardCache) this._pushRuntimeNote('model_cache_busy_bypass');
                  restartShard('cache');
                  continue;
                }

                const retryableNetworkError = isRetryableStreamNetworkError(error);
                if (!stagingAllocError && retryableNetworkError && rangeOverrun) {
                  restartShard('range');
                  continue;
                }

                const shouldRetryResume =
                  !stagingAllocError
                  && retryableNetworkError
                  && resumeOffset > 0
                  && resumeAttempt < maxStreamResumeRetries;
                if (shouldRetryResume) {
                  resumeAttempt += 1;
                  this._runtimeNotes.push(`model_stream_resume_retry:${resumeAttempt}`);
                  this._runtimeNotes.push(`model_stream_resume_offset:${resumeOffset}`);
                  continue;
                }

                if (stagingAllocError) {
                  throw stagingAllocError;
                }

                if (text.includes('bigint')) {
                  this._runtimeNotes.push('model_fs_write_bigint_error');
                } else if (text.includes('abort')) {
                  this._runtimeNotes.push('model_fs_write_abort');
                } else if (text.includes('array buffer allocation failed')) {
                  this._runtimeNotes.push('model_fs_write_arraybuffer_oom');
                } else if (retryableNetworkError) {
                  this._runtimeNotes.push('model_fs_write_network_error');
                  this._runtimeNotes.push('model_fs_write_failed');
                } else {
                  this._runtimeNotes.push('model_fs_write_failed');
                }
                throw error;
              }
            }
            if (opfsDownload) {
              const finished = opfsDownload;
              const reader = await finished.finish(shardBytes);
              activeOpfsDownload = finished;
              if (!ownedPaths.includes(modelPath)) ownedPaths.push(modelPath);
              if (!this._bindExternalModelFile(core, modelPath, stagingMountId, reader, assertMountOwned!)) {
                throw new ModelStagingError(
                  'MODEL_STAGING_MOUNT_FAILED',
                  'The downloaded model could not be attached to the staging mount.',
                );
              }
              externalReaders.push(reader);
              this._pushRuntimeNote('model_reader:' + (reader.mode === 0 ? 'opfs_sync' : 'opfs_blob'));
              if (finished.committed) {
                this._modelCacheState = 'stored';
                this._pushRuntimeNote('model_cache_stored');
                this._pushRuntimeNote('model_cache_opfs');
              } else {
                this._modelCacheState = 'disabled';
              }
            }
          } finally {
            if (opfsDownload && activeOpfsDownload !== opfsDownload) await opfsDownload.dispose();
          }

          shardLoaded[shardIndex] = shardBytes;
          if (shardTotals[shardIndex] < shardBytes) {
            shardTotals[shardIndex] = shardBytes;
          }
          totalModelBytes += shardBytes;
          if (!callerShards || shardIndex === modelUrls.length - 1) emitAggregateProgress();
        }

        this._modelPaths = modelPaths;
        this._modelPath = modelPaths[0] || null;
        this._modelBytes = totalModelBytes;

        if (this._useMmap && externalReaders.length > 0) {
          // A mapping would copy the whole file into the heap and defeat reading on demand.
          this._pushRuntimeNote('model_mmap_disabled:external_reader');
        }

        let rc = 0;
        let nativeLoadStarted = false;
        let nativeAbortCleanupDone = false;
        try {
          throwIfAborted(operationSignal, abortMessage);
          assertMountOwned?.();
          nativeLoadStarted = true;
          rc = await loadStagedModel(this._effectiveGpuLayers);
          if (operationSignal?.aborted) {
            try {
              await this._shutdownNativeCore(core);
              nativeAbortCleanupDone = true;
            } catch (_) {
              // best-effort cleanup after an unpreemptible native load
            }
            throw createAbortError(abortMessage);
          }
        } catch (error) {
          if (operationSignal?.aborted && nativeLoadStarted && !nativeAbortCleanupDone) {
            try {
              await this._shutdownNativeCore(core);
              nativeAbortCleanupDone = true;
            } catch (_) {
              // best-effort cleanup after an unpreemptible native load
            }
            error = createAbortError(abortMessage);
          }
          const text = String(error || '').toLowerCase();
          if (text.includes('bigint')) {
            this._runtimeNotes.push('model_load_ccall_bigint_error');
          } else if (text.includes('abort')) {
            this._runtimeNotes.push('model_load_ccall_abort');
          } else {
            this._runtimeNotes.push('model_load_ccall_failed');
          }
          throw error;
        }

        await checkStagedModelRead(rc, loadAttempt);
        if (rc !== 0) {
          const errorMessage = this._coreErrorMessage('Failed to load GGUF model', rc);
          if (useJsBackedStaging) {
            const combined = `${errorMessage} ${this._lastCoreErrorHint} ${this._lastCoreErrorText}`;
            if (rc === -4 || isWasm32TensorLimitText(combined)) {
              throw new ModelStagingError('MODEL_TENSOR_SIZE_LIMIT_EXCEEDED', errorMessage);
            }
          }
          throw new Error(errorMessage);
        }

        if (modelUrls.length > 1) {
          this._runtimeNotes.push(`model_split_loaded:${modelUrls.length}`);
        }
        initialModelLoaded = true;
        assertMountOwned?.();
        await this._runSafariGpuProbe(core, options, { jsBacked: useJsBackedStaging, remoteFetch: false }, async (candidateLayers) => {
          assertMountOwned?.();
          const retryRc = await loadStagedModel(candidateLayers);
          await checkStagedModelRead(retryRc, loadAttempt);
          return retryRc;
        });
        break;
      } catch (error) {
        if (error instanceof ExternalReadRetry) {
          // The damaged entry is removed once the readers holding it are closed.
          this._releaseModelFiles(null, assertMountOwned);
          externalReaders.length = 0;
          cachedReaders.clear();
          ownedPaths.length = 0;
          modelPaths.length = 0;
          shardLoaded.fill(0);
          shardTotals.fill(0);
          totalModelBytes = 0;
          this._nGpuLayers = resolvedGpuLayers;
          this._effectiveGpuLayers = initialGpuLayers;
          this._ownedModelPaths = ownedPaths;
          this._ownedModelMount = { mountPath: stagingMountPath!, mountId: stagingMountId };
          this._modelFilesUseJsStaging = true;
          this._pushRuntimeNote('model_stream_restart:cache');
          const evicted = await this.evictModelFromCache(modelUrls, options);
          bypassCacheOnRetry = !evicted;
          useCachedReaders = false;
          emitAggregateProgress();
          continue;
        }
        if (initialModelLoaded && error instanceof ModelStagingError && error.code === 'MODEL_STAGING_MOUNT_FAILED') {
          throw error;
        }
        this._modelBytes = 0;
        this._modelPath = null;
        this._modelPaths = [];
        if (operationSignal?.aborted) {
          this._loadedModelUrl = null;
          this._loadedCallerSource = null;
        }
        if (useJsBackedStaging) {
          try {
            if (!isCoreRetired(core)) {
              assertMountOwned?.();
            }
          } finally {
            this._releaseModelFiles(stagingMountPath);
          }
        } else {
          this._ownedModelPaths = [];
          this._ownedModelMount = null;
          this._modelFilesUseJsStaging = false;
          for (const modelPath of modelPaths) {
            this._deleteFsFile(modelPath);
          }
        }
        throw error;
      }
      }
    }

    effectiveNctx = this._readNativeContextSize(core);
    if (effectiveNctx !== null && effectiveNctx > 0) this._nCtx = effectiveNctx;

    this._mmProjPath = null;
    this._ownedMmProjPath = null;
    this._mmProjUsesJsStaging = false;
    this._mmSupportsVision = false;
    this._mmSupportsAudio = false;
    this._mediaFileCounter = 0;
    this._stateFileCounter = 0;
    this._stagedMediaPaths = [];
    this._gpuActive = this._gpuActive && effectiveOffloadedGpuLayers(this._effectiveGpuLayers) > 0;

      if (this._releaseModelFiles(stagingMountPath, assertMountOwned) > 0) {
        this._runtimeNotes.push('model_file_released');
      }
    } catch (error) {
      this._releaseModelCallerSourceHolds();
      if (callerSource) {
        this._loadedModelUrl = null;
        this._loadedCallerSource = null;
      }
      if (assertMountOwned && this._modelBytes > 0 && error instanceof ModelStagingError
          && error.code === 'MODEL_STAGING_MOUNT_FAILED') {
        try {
          await this._releaseLoadedModel(core);
        } catch (_) {
          // Preserve the staging failure if native cleanup also fails.
        }
      }
      throw error;
    } finally {
      if (useJsBackedStaging) {
        this._releaseModelFiles(stagingMountPath);
        this._releaseJsModelStaging(core, stagingMountPath);
      }
    }

    this._emitSuppressedWarmupWarningSummaryIfNeeded();

    return effectiveNctx ?? this._nCtx;
  }

  async _runSafariGpuProbe(
    core: LlamaCoreModule,
    options: RuntimeLoadModelOptions,
    staging: { jsBacked: boolean; remoteFetch: boolean },
    reload: (gpuLayers: number) => Promise<number>,
  ) {
    const shouldProbeSafariGpu = this._isSafari
      && effectiveOffloadedGpuLayers(this._effectiveGpuLayers) > 0
      && options.safariGpuProbe !== false;

    if (!shouldProbeSafariGpu) return;
    if (staging.remoteFetch) {
      this._runtimeNotes.push('safari_probe_on_fetch_backend');
    }

    const defaultProbePrompts = [
      'user: hi\nassistant:',
      'user: say hello in one short sentence\nassistant:',
    ];

    const probePrompts = Array.isArray(options.safariProbePrompts)
      ? options.safariProbePrompts
        .map((v) => String(v || '').trim())
        .filter((v) => v.length > 0)
      : (typeof options.safariProbePrompt === 'string' && options.safariProbePrompt.trim().length > 0
          ? [options.safariProbePrompt.trim()]
          : defaultProbePrompts);

    const probeTokensRaw = Number(options.safariProbeTokens);
    const probeTokens = Number.isFinite(probeTokensRaw) && probeTokensRaw > 0
      ? Math.min(Math.trunc(probeTokensRaw), 96)
      : 48;

    // Pooled embedding models can return empty text or repeated `<pad>` tokens
    // in a completion, so the completion probe cannot validate them.
    let probesEmbedding = false;
    if (this._isAppleSafari) {
      try {
        probesEmbedding = (await this.getEmbeddingCapabilities()).text === true;
      } catch (_) {
        // A core without the embedding exports keeps the completion probe.
      }
    }
    if (probesEmbedding) {
      this._runtimeNotes.push('safari_gpu_probe_embedding');
    }

    const runProbe = async (seedOffset: number): Promise<SafariGpuProbeResult> => {
      try {
        if (probesEmbedding) {
          return await this._probeSafariEmbeddings();
        }
        for (const [index, prompt] of probePrompts.entries()) {
          const probeOutput = await this.createCompletion(prompt, {
            nPredict: probeTokens,
            temp: 0,
            topK: 1,
            topP: 1,
            penalty: 1,
            seed: index + seedOffset,
            // The probe retries with the current staging mount. Generation recovery would release it.
            ...(this._isAppleSafari && staging.jsBacked
              ? { _llamadartGenerationRecoveryAttempted: true }
              : {}),
          });
          if (looksLikeCorruptedGeneration(probeOutput)) return 'failed';
        }
        return 'passed';
      } catch (_) {
        return 'failed';
      }
    };

    const probeResult = await runProbe(1);
    if (probeResult === 'failed') {
      this._pushRuntimeNote('safari_gpu_probe_failed');

      const retryCandidates = [];
      if (effectiveOffloadedGpuLayers(this._effectiveGpuLayers) > 1) {
        retryCandidates.push(1);
      }
      retryCandidates.push(0);

      let stabilized = false;
      for (const candidateLayers of retryCandidates) {
        try {
          await this._shutdownNativeCore(core);
        } catch (_) {
          // ignore shutdown retries
        }

        const retryRc = await reload(candidateLayers);

        if (retryRc !== 0) {
          continue;
        }

        this._nGpuLayers = candidateLayers;
        this._effectiveGpuLayers = candidateLayers;
        if (candidateLayers === 0) {
          this._runtimeNotes.push('safari_fallback_cpu');
          stabilized = true;
          break;
        }

        if (await runProbe(11) !== 'failed') {
          this._runtimeNotes.push(`safari_gpu_layers_capped:${candidateLayers}`);
          stabilized = true;
          break;
        }
      }

      if (!stabilized) {
        throw new Error('Safari GPU probe failed and fallback attempts were unsuccessful.');
      }
    } else if (probeResult === 'passed') {
      this._runtimeNotes.push('safari_gpu_probe_passed');
    }
  }

  async loadMultimodalProjector(url: string, options: RuntimeProjectorLoadOptions = {}) {
    if (!this._core || this._modelBytes <= 0) {
      throw new Error('No model loaded. Call loadModelFromUrl first.');
    }

    if (typeof url !== 'string' || url.length === 0) {
      throw new Error('Multimodal projector URL/path is empty.');
    }

    const core = await this._ensureCore();
    const callerSource = options.callerModelSource === undefined
      ? null
      : this._requireCallerModelSource(core, options.callerModelSource);
    const useJsBackedStaging = callerSource !== null || this._usesJsBackedStaging(core);
    const fileName = basenameFromUrl(url);
    const fetchTimeoutMs = this._resolveFetchTimeoutMs({}, 180000);
    const chunkTimeoutMs = this._resolveStreamChunkTimeoutMs({}, 90000);
    if (!useJsBackedStaging) {
      ensureFsDirectory(core.FS, '/mmproj');
    }
    let lastError = null;
    let bypassCache = false;

    for (let attempt = 0; attempt < 2; attempt += 1) {
      const useCache = !callerSource && options.useCache === true && !bypassCache;
      let stagingMountPath: string | null = null;
      let stagingMountId = 0;
      let mmprojPath = `/mmproj/${fileName}`;
      let createdMmprojPath: string | null = null;
      let assertMountOwned: (() => void) | undefined;
      let nativeLoadAttempted = false;
      let projectorLoaded = false;
      let response: Response | null = null;
      let externalReader: ExternalModelReader | null = null;
      let opened: StagedCallerSource | null = null;
      const controller = callerSource ? this._beginTransferAbortController() : null;
      const signal = controller?.signal ?? null;
      const abortMessage = 'Projector operation was cancelled.';
      try {
        if (useJsBackedStaging) {
          const mountPath = this._mountJsBackedStaging(core, 'mmproj_staging_js_backed');
          stagingMountPath = mountPath;
          stagingMountId = this._activeJsStagingMounts.get(mountPath) || 0;
          assertMountOwned = () => this._assertJsStagingMountOwned(core, mountPath, stagingMountId);
          mmprojPath = `${mountPath}/${fileName}`;
        }

        if (callerSource) {
          createdMmprojPath = mmprojPath;
          opened = await this._stageCallerModelSource(
            core, mmprojPath, stagingMountId, assertMountOwned!, callerSource, signal,
          );
          externalReader = opened.reader;
          this._pushRuntimeNote('mmproj_reader:' + opened.kind);
        }

        if (useCache && assertMountOwned && this._supportsExternalReaders(core) && isModelCacheUrl(normalizeAbsoluteUrl(url))) {
          const cached = await openCachedExternalModel(
            this._resolveCacheName(options),
            normalizeAbsoluteUrl(url),
            { worker: this._isWorkerRuntime(), wholeBody: !this._isWebKit, signal: null },
          );
          if (cached) {
            createdMmprojPath = mmprojPath;
            if (this._bindExternalModelFile(core, mmprojPath, stagingMountId, cached.reader, assertMountOwned)) {
              externalReader = cached.reader;
              this._pushRuntimeNote('mmproj_reader:' + cached.kind);
            }
          }
        }

        if (!externalReader) {
          if (useCache) {
            response = await this._getCachedModelResponse(url, {
              useCache: true,
              cacheName: options.cacheName,
              requireReadableStream: true,
              readDecodedCacheSize: true,
            }, false);
          } else {
            response = await this._fetchWithTimeout(url, { cache: 'no-store' }, fetchTimeoutMs);
          }
          if (!response.ok) {
            throw new Error(
              `Failed to fetch multimodal projector: ${response.status} ${response.statusText}`,
            );
          }
        }

        if (response) {
          if (assertMountOwned) createdMmprojPath = mmprojPath;
          const knownTotalBytes = useCache || assertMountOwned
            ? (cachedModelSizes.get(response) ?? inferResponseTotalBytes(response, 0))
            : 0;
          let directWriter: DirectFileChunkWriter | null = null;
          if (assertMountOwned) {
            directWriter = this._openDirectJsWriter(core, mmprojPath, knownTotalBytes, false, assertMountOwned);
          }
          await writeResponseToFsFileWithProgress(
            response,
            core.FS,
            mmprojPath,
            null,
            {
              useBigIntPosition: this._coreVariant === 'wasm64',
              skipMemoryReservation: useJsBackedStaging,
              directWriter,
              ...(useJsBackedStaging || useCache ? { totalBytes: knownTotalBytes } : {}),
              releaseConsumedChunks: useCache && this._isWebKit && !teedModelResponses.has(response),
              chunkTimeoutMs,
            },
          );
          if (useCache) await this._settleModelCacheStore(response, false);
        }

        assertMountOwned?.();
        throwIfAborted(signal, abortMessage);
        nativeLoadAttempted = true;
        const rc = Number(
          await core.ccall(
            'llamadart_webgpu_mmproj_load',
            'number',
            ['string'],
            [mmprojPath],
            { async: true },
          ),
        );
        // Native validation can reject before freeing the old projector.
        nativeLoadAttempted = rc === 0 || rc === -3;
        projectorLoaded = rc === 0;
        throwIfAborted(signal, abortMessage);
        // mtmd does not check every read, so a failed read can leave a
        // projector that loaded from damaged bytes.
        if (externalReader?.failure) {
          if (rc === 0) {
            core.ccall('llamadart_webgpu_mmproj_free', 'number', [], []);
            projectorLoaded = false;
          }
          this._pushRuntimeNote('mmproj_read_failed');
          const reason = externalReader.failure.error instanceof Error
            ? externalReader.failure.error.message
            : String(externalReader.failure.error);
          if (!callerSource && attempt === 0) {
            this._deleteFsFile(mmprojPath);
            const evicted = await this.evictModelFromCache([url], { cacheName: options.cacheName });
            throw new ModelCacheEntryError('Cached multimodal projector could not be read: ' + reason, !evicted);
          }
          throw new ModelStagingError('MODEL_READ_FAILED', 'Failed to read the multimodal projector: ' + reason);
        }
        if (rc !== 0) {
          throw new Error(this._coreErrorMessage(PROJECTOR_LOAD_FAILED_TEXT, rc));
        }
        if (opened) await opened.verify();
        throwIfAborted(signal, abortMessage);

        const supportsVision = Number(
          core.ccall('llamadart_webgpu_mmproj_supports_vision', 'number', [], []),
        ) === 1;
        const supportsAudio = Number(
          core.ccall('llamadart_webgpu_mmproj_supports_audio', 'number', [], []),
        ) === 1;
        // mtmd has copied the tensors into its own buffers. A resident GGUF
        // copy leaves wasm32 too little heap to re-reserve the context's
        // compute buffer, which every embedding call does.
        assertMountOwned?.();
        if (this._deleteFsFile(mmprojPath)) {
          this._runtimeNotes.push('mmproj_file_released');
        }
        this._mmProjPath = mmprojPath;
        this._mmProjUsesJsStaging = useJsBackedStaging;
        this._mmSupportsVision = supportsVision;
        this._mmSupportsAudio = supportsAudio;
        this._mmProjSourceUrl = url;
        this._mmProjSourceOptions = callerSource
          ? { callerModelSource: callerSource }
          : options.useCache === true
          ? { useCache: true, cacheName: options.cacheName }
          : undefined;
        this._releaseProjectorCallerSourceHold();
        this._mmProjCallerSourceHold = opened?.hold ?? null;
        opened = null;
        this._ownedMmProjPath = null;
        this._ownedMmProjMount = null;
        publishSharedCoreProjectorState(core, { loaded: true, supportsVision, supportsAudio });
        return 1;
      } catch (error) {
        lastError = error;
        // Fetching and staging are local to this attempt. Native loading may
        // already have freed the previous projector even when it rejects.
        if (nativeLoadAttempted) {
          this._releaseProjectorCallerSourceHold();
          publishSharedCoreProjectorState(core, { loaded: false, supportsVision: false, supportsAudio: false });
          this._mmProjPath = null;
          this._ownedMmProjPath = null;
          this._ownedMmProjMount = null;
          this._mmProjUsesJsStaging = false;
          this._mmSupportsVision = false;
          this._mmSupportsAudio = false;
          this._mmProjSourceUrl = null;
          this._mmProjSourceOptions = undefined;
        }
        if (projectorLoaded && !isCoreRetired(core)) {
          try {
            core.ccall('llamadart_webgpu_mmproj_free', 'number', [], []);
          } catch (_) {
            // Preserve the load failure if native cleanup also fails.
          }
        }
        if (!useJsBackedStaging) {
          this._deleteFsFile(mmprojPath);
        } else if (createdMmprojPath && this._isJsStagingMountOwned(core, stagingMountPath, stagingMountId)) {
          this._deleteFsFile(createdMmprojPath);
        }
        if (assertMountOwned && !isCoreRetired(core)) {
          assertMountOwned();
        }

        const stagingAllocError = useJsBackedStaging
          ? this._consumeStagingAllocFailure(core, error, 0)
          : null;
        if (stagingAllocError) {
          throw stagingAllocError;
        }
        if (useJsBackedStaging && error instanceof ModelStagingError) {
          throw error;
        }

        if (error instanceof ModelCacheEntryError && attempt === 0) {
          this._runtimeNotes.push('mmproj_cache_entry_invalid');
          bypassCache = error.retryWithoutCache;
          continue;
        }

        const retryable = isRetryableStreamNetworkError(error);
        if (!retryable || attempt >= 1) {
          throw error;
        }

        this._runtimeNotes.push(`mmproj_load_retry:${attempt + 1}`);
      } finally {
        if (options.useCache === true && response?.body && !response.body.locked) {
          void response.body.cancel().catch(() => {});
        }
        closeCallerSourceHold(opened?.hold ?? null);
        if (controller) this._clearTransferAbortController(controller);
        this._releaseJsModelStaging(core, stagingMountPath);
      }
    }

    if (lastError) {
      throw lastError;
    }

    throw new Error('Failed to load multimodal projector');
  }

  async unloadMultimodalProjector() {
    if (!this._core) {
      this._releaseProjectorCallerSourceHold();
      this._mmProjPath = null;
      this._ownedMmProjPath = null;
      this._ownedMmProjMount = null;
      this._mmProjUsesJsStaging = false;
      this._mmSupportsVision = false;
      this._mmSupportsAudio = false;
      this._mmProjSourceUrl = null;
      this._mmProjSourceOptions = undefined;
      return;
    }

    const mmprojPath = this._mmProjPath;
    const rc = Number(
      this._core.ccall('llamadart_webgpu_mmproj_free', 'number', [], []),
    );
    if (rc !== 0) {
      throw new Error(this._coreErrorMessage('Failed to unload multimodal projector', rc));
    }
    this._releaseProjectorCallerSourceHold();
    publishSharedCoreProjectorState(this._core, { loaded: false, supportsVision: false, supportsAudio: false });
    if (
      !this._mmProjUsesJsStaging
      || (
        mmprojPath
        && this._ownedMmProjPath === mmprojPath
        && this._isJsStagingMountOwned(
          this._core,
          this._ownedMmProjMount?.mountPath,
          this._ownedMmProjMount?.mountId,
        )
      )
    ) {
      this._deleteFsFile(mmprojPath);
    }
    this._ownedMmProjPath = null;
    this._ownedMmProjMount = null;
    this._mmProjUsesJsStaging = false;
    this._mmProjPath = null;
    this._mmSupportsVision = false;
    this._mmSupportsAudio = false;
    this._mmProjSourceUrl = null;
    this._mmProjSourceOptions = undefined;
  }

  // Bytes the core heap can still allocate, or null for a core without the
  // probe.
  _heapHeadroomBytes(core: LlamaCoreModule): number | null {
    try {
      const value = Number(core.ccall('llamadart_webgpu_heap_headroom_bytes', 'number', [], []));
      return Number.isFinite(value) && value >= 0 ? value : null;
    } catch (_) {
      return null;
    }
  }

  // Throws when `bytes` more would not fit in the core heap, naming the
  // memory64 core when the wasm32 core's 4 GiB limit is the reason.
  _requireHeapHeadroom(core: LlamaCoreModule, bytes: number, what: string) {
    const headroom = this._heapHeadroomBytes(core);
    if (headroom == null || !(bytes > headroom)) {
      return;
    }
    const mib = (value: number, round: (value: number) => number) => `${round(value / (1024 * 1024))} MiB`;
    const detail = this._coreVariant === 'wasm32'
      ? 'the wasm32 core addresses at most 4 GiB; memory64 is required: load the bridge with '
        + 'coreModuleUrlMem64 and preferMemory64 in a browser with WebAssembly memory64 support'
      : 'free memory by unloading other models or use a smaller draft model';
    throw new Error(
      `${what} needs about ${mib(bytes, Math.ceil)} but only ${mib(headroom, Math.floor)} of WebAssembly memory `
      + `is left; ${detail}.`,
    );
  }

  async loadDraftModel(url: string, options: RuntimeDraftLoadOptions = {}): Promise<DraftModelInfo> {
    if (!this._core || this._modelBytes <= 0) {
      throw new Error('No model loaded. Call loadModelFromUrl first.');
    }
    if (typeof url !== 'string' || url.length === 0) {
      throw new Error('Draft model URL is empty.');
    }
    const core = this._core;
    const abortMessage = 'Draft model load was cancelled.';
    throwIfAborted(options.signal || null, abortMessage);
    const callerSource = options.callerModelSource === undefined
      ? null
      : this._requireCallerModelSource(core, options.callerModelSource);
    if (callerSource && typeof core._llamadart_webgpu_draft_model_load_external !== 'function') {
      throw new ModelStagingError(
        'MODEL_SOURCE_UNSUPPORTED',
        'This core cannot read a draft model from a caller source. Use a core with the external draft loader.',
      );
    }

    // Async: freeing a draft context waits for the WebGPU device, which
    // suspends the core under ASYNCIFY.
    const rc = Number(await core.ccall('llamadart_webgpu_draft_model_free', 'number', [], [], { async: true }));
    if (rc !== 0) {
      throw new Error(this._coreErrorMessage('Failed to release the draft model', rc));
    }
    this._draftModel = null;
    this._releaseDraftCallerSourceHold();

    const fileName = basenameFromUrl(url);
    let draftPath = `/draft/${fileName}`;
    let stagingMountPath: string | null = null;
    let stagingMountId = 0;
    let opened: StagedCallerSource | null = null;
    let draftLoaded = false;
    // cancel() aborts the transfer controller, the caller's signal aborts it too.
    const controller = this._beginTransferAbortController();
    const onCallerAbort = () => controller?.abort();
    options.signal?.addEventListener('abort', onCallerAbort, { once: true });
    const signal = controller?.signal ?? options.signal ?? null;
    // The target model's cache bookkeeping describes the target, not the draft.
    const targetCacheFields = [this._modelSource, this._modelCacheState, this._modelCacheName] as const;
    let response: Response | null = null;
    try {
      const progressCallback = typeof options.progressCallback === 'function' ? options.progressCallback : null;
      if (callerSource) {
        const mountPath = this._mountJsBackedStaging(core, 'draft_staging_js_backed');
        stagingMountPath = mountPath;
        stagingMountId = this._activeJsStagingMounts.get(mountPath) || 0;
        const assertMountOwned = () => this._assertJsStagingMountOwned(core, mountPath, stagingMountId);
        draftPath = `${mountPath}/${fileName}`;
        opened = await this._stageCallerModelSource(
          core, draftPath, stagingMountId, assertMountOwned, callerSource, signal,
        );
        progressCallback?.({ loaded: callerSource.size, total: callerSource.size });
        assertMountOwned();
      } else {
        ensureFsDirectory(core.FS, '/draft');
        try {
          response = await this._getCachedModelResponse(url, {
            useCache: options.useCache,
            force: options.force,
            signal,
            requireReadableStream: true,
          });
        } finally {
          [this._modelSource, this._modelCacheState, this._modelCacheName] = targetCacheFields;
        }
        if (!response.ok) {
          throw new Error(`Failed to fetch draft model: ${response.status} ${response.statusText}`);
        }
        const totalBytes = inferResponseTotalBytes(response, 0);
        if (totalBytes > 0) {
          this._requireHeapHeadroom(
            core,
            this._effectiveGpuLayers === 0 ? totalBytes * 2 : totalBytes,
            'The draft model',
          );
        }
        await writeResponseToFsFileWithProgress(
          response,
          core.FS,
          draftPath,
          progressCallback as ProgressCallback | null,
          {
            useBigIntPosition: this._coreVariant === 'wasm64',
            totalBytes,
            chunkTimeoutMs: this._resolveStreamChunkTimeoutMs({}, 90000),
            signal,
            abortMessage,
          },
        );
        await this._settleModelCacheStore(response, false);
      }
      throwIfAborted(signal, abortMessage);

      const loadRc = Number(
        await core.ccall(
          callerSource ? 'llamadart_webgpu_draft_model_load_external' : 'llamadart_webgpu_draft_model_load',
          'number',
          ['string'],
          [draftPath],
          { async: true },
        ),
      );
      draftLoaded = loadRc === 0;
      if (callerSource) {
        throwIfAborted(signal, abortMessage);
        const failure = opened?.reader.failure;
        if (failure) {
          const reason = failure.error instanceof Error ? failure.error.message : String(failure.error);
          throw new ModelStagingError('MODEL_READ_FAILED', 'Failed to read the draft model: ' + reason);
        }
        if (draftLoaded) await opened?.verify();
        throwIfAborted(signal, abortMessage);
        this._assertJsStagingMountOwned(core, stagingMountPath!, stagingMountId);
      }
      if (loadRc !== 0) {
        let message = this._coreErrorMessage('Failed to load draft model', loadRc);
        if (this._coreVariant === 'wasm32' && /memory|alloc/i.test(message)) {
          message += '; the wasm32 core addresses at most 4 GiB, so a larger draft model needs the memory64 core';
        }
        throw new Error(message);
      }
      const info = JSON.parse(
        core.ccall('llamadart_webgpu_draft_model_info_json', 'string', [], []) || '{}',
      ) as DraftModelInfo;
      this._draftModel = {
        url,
        options: callerSource ? { callerModelSource: callerSource } : { useCache: options.useCache, force: false },
        info,
      };
      this._draftCallerSourceHold = opened?.hold ?? null;
      opened = null;
      return { ...info };
    } catch (error) {
      if (callerSource && draftLoaded && !isCoreRetired(core)) {
        try {
          await core.ccall('llamadart_webgpu_draft_model_free', 'number', [], [], { async: true });
        } catch (_) {
          // Preserve the load error if native cleanup also fails.
        }
      }
      throw error;
    } finally {
      // An unread body would hold the download, and its cache store, open.
      if (response?.body && !response.body.locked) {
        response.body.cancel().catch(() => {});
      }
      options.signal?.removeEventListener('abort', onCallerAbort);
      this._clearTransferAbortController(controller);
      closeCallerSourceHold(opened?.hold ?? null);
      if (!callerSource || this._isJsStagingMountOwned(core, stagingMountPath, stagingMountId)) {
        this._deleteFsFile(draftPath);
      }
      if (stagingMountPath) this._releaseJsModelStaging(core, stagingMountPath);
    }
  }

  async unloadDraftModel(): Promise<void> {
    if (!this._core) {
      this._draftModel = null;
      this._releaseDraftCallerSourceHold();
      return;
    }
    const rc = Number(
      await this._core.ccall('llamadart_webgpu_draft_model_free', 'number', [], [], { async: true }),
    );
    if (rc !== 0) {
      throw new Error(this._coreErrorMessage('Failed to unload the draft model', rc));
    }
    this._draftModel = null;
    this._releaseDraftCallerSourceHold();
  }

  // Writes one n-gram cache source to the core filesystem and returns its
  // path; the caller deletes it.
  async _stageNgramCache(source: string | ArrayBuffer | ArrayBufferView, name: string): Promise<string> {
    const core = this._core!;
    ensureFsDirectory(core.FS, '/speculative');
    this._speculativeFileCounter += 1;
    const path = `/speculative/${name}_${Date.now()}_${this._speculativeFileCounter}.lcs`;
    if (typeof source === 'string') {
      const response = await this._fetchWithTimeout(
        source,
        { cache: 'no-store' },
        this._resolveFetchTimeoutMs({}, 180000),
      );
      if (!response.ok) {
        throw new Error(`Failed to fetch the ${name} n-gram cache: ${response.status} ${response.statusText}`);
      }
      core.FS.writeFile(path, new Uint8Array(await response.arrayBuffer()));
    } else {
      const bytes = source instanceof ArrayBuffer
        ? new Uint8Array(source)
        : new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
      core.FS.writeFile(path, bytes);
    }
    return path;
  }

  // Passes the speculative settings to the core for the next
  // begin_generation, which consumes them. Returns the staged cache files.
  async _setNextSpeculative(
    speculative: ResolvedSpeculativeOptions,
    maxTokens: number,
    stagedPaths: string[],
  ) {
    const core = this._core!;
    const staticPath = speculative.ngramCacheStatic == null
      ? ''
      : await this._stageNgramCache(speculative.ngramCacheStatic, 'static');
    if (staticPath) {
      stagedPaths.push(staticPath);
    }
    const dynamicPath = speculative.ngramCacheDynamic == null
      ? ''
      : await this._stageNgramCache(speculative.ngramCacheDynamic, 'dynamic');
    if (dynamicPath) {
      stagedPaths.push(dynamicPath);
    }
    const rc = Number(core.ccall(
      'llamadart_webgpu_set_next_speculative',
      'number',
      [
        'string', 'number', 'number', 'number', 'number', 'number', 'number', 'number', 'number',
        'number', 'number', 'string', 'string', 'number',
      ],
      [
        speculative.strategies.join(','),
        speculative.draftTokenMax,
        speculative.draftTokenMin,
        speculative.minProbability,
        speculative.draftSplitProbability,
        speculative.ngramSizeN,
        speculative.ngramSizeM,
        speculative.ngramMinHits,
        speculative.ngramMatch,
        speculative.ngramTokenMin,
        speculative.ngramTokenMax,
        staticPath,
        dynamicPath,
        maxTokens,
      ],
    ));
    if (rc !== 0) {
      throw new Error(this._coreErrorMessage('Failed to configure speculative decoding', rc));
    }
  }

  // Passes a lazy grammar or grammar root to the core for the next
  // begin_generation, which consumes it.
  _setNextGrammar(grammarOptions: ResolvedGrammarOptions) {
    const core = this._core!;
    const fail = (rc: number) => {
      throw new Error(this._coreErrorMessage('Failed to configure the grammar', rc));
    };
    const rc = Number(core.ccall(
      'llamadart_webgpu_set_next_grammar',
      'number',
      ['string', 'number'],
      [grammarOptions.root, grammarOptions.lazy ? 1 : 0],
    ));
    if (rc !== 0) {
      fail(rc);
    }
    for (const trigger of grammarOptions.triggers) {
      const triggerRc = Number(core.ccall(
        'llamadart_webgpu_add_next_grammar_trigger',
        'number',
        ['number', 'string', 'number'],
        [trigger.type, trigger.value, trigger.token],
      ));
      if (triggerRc !== 0) {
        fail(triggerRc);
      }
    }
  }

  supportsVision() {
    return this._mmSupportsVision;
  }

  supportsAudio() {
    return this._mmSupportsAudio;
  }

  getTextToSpeechCapabilities() {
    if (!this._core) {
      return {
        apiVersion: 0,
        supported: false,
        modelType: 0,
        capabilities: 0,
        supportsLanguage: false,
        supportsSpeakerReference: false,
        supportsIncrementalAudio: false,
        sampleRate: 0,
        channels: 0,
        reason: 'WebGPU core is not initialized',
      };
    }
    const raw = this._core.ccall(
      'llamadart_webgpu_tts_info_json',
      'string',
      [],
      [],
    ) || '{}';
    try {
      return withTextToSpeechStreaming(JSON.parse(raw));
    } catch (_) {
      return {
        apiVersion: 0,
        supported: false,
        modelType: 0,
        capabilities: 0,
        supportsLanguage: false,
        supportsSpeakerReference: false,
        supportsIncrementalAudio: false,
        sampleRate: 0,
        channels: 0,
        reason: 'WebGPU TTS capability response is invalid',
      };
    }
  }

  _ensureTextToSpeechDir() {
    try {
      this._core!.FS.mkdir('/tts');
    } catch (_) {
      // Shared directory. The following file operation reports real failures.
    }
  }

  private _takeTextToSpeechChunk(path: string): Float32Array | null {
    const samples = Number(this._core!.ccall(
      'llamadart_webgpu_tts_write_pcm_chunk', 'number', ['string'], [path],
    ));
    if (samples < 0) {
      throw new Error(this._coreErrorMessage('Failed to read synthesized speech', samples));
    }
    if (samples === 0) {
      return null;
    }
    const bytes = this._core!.FS.readFile(path);
    if (!(bytes instanceof Uint8Array) || bytes.byteLength !== samples * Float32Array.BYTES_PER_ELEMENT) {
      throw new Error('Synthesized PCM chunk is malformed.');
    }
    const chunk = new Float32Array(new Uint8Array(bytes).buffer);
    this._deleteFsFile(path);
    return chunk;
  }

  async synthesizeSpeech(options: Partial<TextToSpeechOptions>, streamAudio: boolean) {
    if (this._modelBytes <= 0) {
      throw new Error('No model loaded. Call loadModelFromUrl first.');
    }
    if (options.signal?.aborted) {
      throw new DOMException('Text-to-speech synthesis was cancelled.', 'AbortError');
    }
    const capabilities = this.getTextToSpeechCapabilities();
    if (streamAudio && capabilities.supportsIncrementalAudio !== true) {
      throw new Error('Loaded text-to-speech runtime cannot stream audio.');
    }
    if (capabilities.supported !== true) {
      throw new Error(
        capabilities.reason || 'Loaded model/projector does not support text-to-speech.',
      );
    }

    const text = typeof options.text === 'string' ? options.text : '';
    if (text.length === 0) {
      throw new Error('Text-to-speech input text is empty.');
    }
    if (this._textToSpeechActive) {
      throw new Error('Text-to-speech synthesis is already active.');
    }
    this._ensureTextToSpeechDir();
    const taskId = `${Date.now()}_${++this._mediaFileCounter}`;
    const speakerPath = `/tts/speaker_${taskId}.bin`;
    const outputPath = `/tts/output_${taskId}.pcm`;
    const chunkPath = `/tts/chunk_${taskId}.pcm`;
    const speakerBytes = toUint8Array(options.speakerAudio);
    if (speakerBytes && speakerBytes.length > 0) {
      this._core!.FS.writeFile(speakerPath, speakerBytes);
    }

    const promptBatchSize = Number(options.promptBatchSize) > 0
      ? Math.max(1, Math.trunc(Number(options.promptBatchSize)))
      : 512;
    const maxFrames = Number(options.maxFrames) > 0
      ? Math.max(1, Math.trunc(Number(options.maxFrames)))
      : 512;
    const topK = Number.isFinite(options.topK)
      ? Math.max(0, Math.trunc(Number(options.topK)))
      : 40;
    const topP = Number.isFinite(options.topP) ? Number(options.topP) : 0.95;
    const minP = Number.isFinite(options.minP) ? Number(options.minP) : 0.0;
    const temperature = Number.isFinite(options.temperature)
      ? Number(options.temperature)
      : 0.8;
    const seed = Number.isInteger(options.seed)
      ? Number(options.seed) >>> 0
      : Math.floor(Math.random() * 0xffffffff) >>> 0;
    const language = typeof options.language === 'string' ? options.language : '';
    let started = false;

    this._textToSpeechActive = true;
    this._textToSpeechDone = new Promise<void>((resolve) => {
      this._resolveTextToSpeechDone = resolve;
    });

    try {
      this._abortRequested = false;
      const startRc = Number(
        await this._core!.ccall(
          'llamadart_webgpu_tts_start',
          'number',
          ['string', 'string', 'string', 'number', 'number', 'number', 'number', 'number', 'number', 'number', 'number'],
          [
            text,
            language,
            speakerBytes && speakerBytes.length > 0 ? speakerPath : null,
            promptBatchSize,
            maxFrames,
            topK,
            topP,
            minP,
            temperature,
            seed,
            streamAudio ? 1 : 0,
          ],
          { async: true },
        ),
      );
      if (startRc !== 0) {
        throw new Error(this._coreErrorMessage('Failed to start text-to-speech synthesis', startRc));
      }
      started = true;

      // Each step replaces this with the core's progress before it is read.
      let progress = {} as TextToSpeechProgress;
      let streamedSampleCount = 0;
      for (;;) {
        if (this._abortRequested || options.signal?.aborted) {
          this.cancel();
        }
        const stepRc = Number(
          await this._core!.ccall(
            'llamadart_webgpu_tts_step',
            'number',
            [],
            [],
            { async: true },
          ),
        );
        if (streamAudio && (this._abortRequested || options.signal?.aborted)) {
          throw createAbortError(TEXT_TO_SPEECH_CANCELLED);
        }
        const rawProgress = this._core!.ccall(
          'llamadart_webgpu_tts_progress_json',
          'string',
          [],
          [],
        ) || '{}';
        progress = JSON.parse(rawProgress);
        let chunk: Float32Array | null = null;
        if (streamAudio && stepRc === 0 && (progress.state === 2 || progress.state === 3)) {
          chunk = this._takeTextToSpeechChunk(chunkPath);
          if (chunk) {
            progress.pcm = chunk;
            progress.sampleOffset = streamedSampleCount;
            progress.sampleRate = Number(capabilities.sampleRate) || 0;
            progress.channels = Number(capabilities.channels) || 1;
            streamedSampleCount += chunk.length;
          }
        }
        options.onProgress?.(streamAudio ? { ...progress } : progress);
        if (chunk && (this._abortRequested || options.signal?.aborted)) {
          throw createAbortError(TEXT_TO_SPEECH_CANCELLED);
        }
        if (stepRc === -6 || progress.state === 4) {
          throw new DOMException('Text-to-speech synthesis was cancelled.', 'AbortError');
        }
        if (stepRc !== 0) {
          throw new Error(this._coreErrorMessage('Text-to-speech synthesis failed', stepRc));
        }
        if (progress.state === 3) {
          break;
        }
        await new Promise((resolve) => setTimeout(resolve, 0));
      }

      let pcm: Float32Array;
      if (streamAudio) {
        if (streamedSampleCount === 0) {
          throw new Error('Synthesized PCM output is empty or malformed.');
        }
        pcm = new Float32Array(0);
      } else {
        const outputRc = Number(
          this._core!.ccall(
            'llamadart_webgpu_tts_write_pcm',
            'number',
            ['string'],
            [outputPath],
          ),
        );
        if (outputRc !== 0) {
          throw new Error(this._coreErrorMessage('Failed to read synthesized speech', outputRc));
        }
        const bytes = this._core!.FS.readFile(outputPath);
        if (!(bytes instanceof Uint8Array) || bytes.byteLength === 0 || (bytes.byteLength % 4) !== 0) {
          throw new Error('Synthesized PCM output is empty or malformed.');
        }
        const copy = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
        pcm = new Float32Array(copy);
      }
      return {
        pcm,
        sampleRate: Number(capabilities.sampleRate) || 0,
        channels: Number(capabilities.channels) || 1,
        sampleCount: streamAudio ? streamedSampleCount : pcm.length,
        framesGenerated: Number(progress.framesGenerated) || 0,
        truncated: progress.truncated === true,
      };
    } finally {
      if (started) {
        try {
          this._core!.ccall('llamadart_webgpu_tts_reset', 'number', [], []);
        } catch (_) {
          // best-effort task cleanup
        }
      }
      this._deleteFsFile(speakerPath);
      this._deleteFsFile(outputPath);
      if (streamAudio) {
        this._deleteFsFile(chunkPath);
      }
      this._textToSpeechActive = false;
      this._resolveTextToSpeechDone?.();
      this._resolveTextToSpeechDone = null;
      this._textToSpeechDone = null;
    }
  }

  getDecisionCapabilities() {
    const unsupported = (reason: string) => ({
      apiVersion: DECISION_API_VERSION,
      supported: false,
      reason,
    });
    const core = this._core;
    if (!core) {
      return unsupported('WebGPU core is not initialized');
    }
    if (typeof core._llamadart_webgpu_decision_capabilities_json !== 'function') {
      return unsupported('This WebGPU core build does not include decision heads.');
    }
    const coreVersion = Number(
      core.ccall('llamadart_webgpu_decision_api_version', 'number', [], []),
    );
    if (coreVersion !== DECISION_API_VERSION) {
      return unsupported(
        `The WebGPU core implements decision API version ${coreVersion}; `
        + `this bridge needs version ${DECISION_API_VERSION}.`,
      );
    }
    const raw = core.ccall(
      'llamadart_webgpu_decision_capabilities_json',
      'string',
      [],
      [],
    ) || '{}';
    try {
      return JSON.parse(raw) as DecisionCapabilities;
    } catch (_) {
      return unsupported('WebGPU decision capability response is invalid');
    }
  }

  _ensureDecisionDir() {
    try {
      this._core!.FS.mkdir('/decision');
    } catch (_) {
      // Shared directory. The following file operation reports real failures.
    }
  }

  async _stageDecisionHeadFromUrl(
    url: string,
    headPath: string,
    onProgress: DecisionHeadOptions['onProgress'],
  ) {
    const fetchTimeoutMs = this._resolveFetchTimeoutMs({}, 180000);
    const chunkTimeoutMs = this._resolveStreamChunkTimeoutMs({}, 90000);
    for (let attempt = 0; ; attempt += 1) {
      try {
        const response = await this._fetchWithTimeout(
          url,
          { cache: 'no-store' },
          fetchTimeoutMs,
        );
        if (!response.ok) {
          throw new Error(
            `Failed to fetch decision head: ${response.status} ${response.statusText}`,
          );
        }
        await writeResponseToFsFileWithProgress(
          response,
          this._core!.FS,
          headPath,
          typeof onProgress === 'function' ? onProgress as ProgressCallback : null,
          {
            useBigIntPosition: this._coreVariant === 'wasm64',
            chunkTimeoutMs,
          },
        );
        return;
      } catch (error) {
        this._unlinkDecisionFile(headPath);
        if (!isRetryableStreamNetworkError(error) || attempt >= 1) {
          throw error;
        }
        this._runtimeNotes.push(`decision_head_fetch_retry:${attempt + 1}`);
      }
    }
  }

  async loadDecisionHead(
    source: string | ArrayBuffer | ArrayBufferView,
    options: DecisionHeadOptions = {},
  ) {
    if (!this._core || this._modelBytes <= 0) {
      throw decisionError('no-model', 'No model loaded. Call loadModelFromUrl first.');
    }
    const configJson = options?.configJson ?? null;
    if (configJson !== null && typeof configJson !== 'string') {
      throw invalidDecisionArgument('Decision head configJson must be a string.');
    }
    let bytes = null;
    if (typeof source === 'string') {
      if (source.length === 0) {
        throw decisionError('invalid-argument', 'Decision head URL is empty.');
      }
    } else {
      bytes = bufferSourceBytes(source);
      if (!bytes) {
        throw invalidDecisionArgument('Decision head source must be a URL string, an ArrayBuffer or a typed array.');
      }
      if (bytes.byteLength === 0) {
        throw decisionError('invalid-argument', 'Decision head bytes are empty.');
      }
    }
    const capabilities = this.getDecisionCapabilities();
    if (capabilities.supported !== true) {
      throw decisionError(
        'unsupported',
        capabilities.reason || 'The loaded model does not support decision heads.',
      );
    }

    const core = this._core;
    this._ensureDecisionDir();
    const taskId = `${Date.now()}_${++this._decisionFileCounter}`;
    const headPath = `/decision/head_${taskId}.safetensors`;
    // configJson travels as a file: ccall copies string arguments onto the
    // fixed-size wasm stack.
    const configPath = configJson === null ? null : `/decision/config_${taskId}.json`;
    try {
      let label = 'decision head bytes';
      if (bytes) {
        core.FS.writeFile(headPath, bytes);
      } else {
        // An unparsable URL's basename keeps a raw U+0000, which would end the
        // core's C-string label; a parsed URL path percent-encodes it.
        label = basenameFromUrl(source).replaceAll('\0', '%00').slice(0, 256);
        try {
          await this._stageDecisionHeadFromUrl(source as string, headPath, options?.onProgress);
        } catch (error) {
          throw error && typeof error === 'object' ? withDecisionErrorCode(error, 'model') : error;
        }
      }
      if (configPath !== null) {
        core.FS.writeFile(configPath, textEncoder.encode(configJson!));
      }
      const handle = Number(
        await core.ccall(
          'llamadart_webgpu_decision_load',
          'number',
          ['string', 'string', 'string'],
          [headPath, label, configPath],
          { async: true },
        ),
      );
      if (handle <= 0) {
        throw decisionError(
          decisionCoreStatusCode(handle),
          this._coreErrorMessage('Failed to load decision head', handle),
        );
      }
      const raw = core.ccall(
        'llamadart_webgpu_decision_head_info_json',
        'string',
        ['number'],
        [handle],
      ) || '{}';
      return JSON.parse(raw) as DecisionHeadInfo;
    } finally {
      this._unlinkDecisionFile(headPath);
      this._unlinkDecisionFile(configPath);
    }
  }

  async runDecision(handle: number, sequences: unknown) {
    const nativeHandle = decisionHandleFrom(handle);
    const input = encodeDecisionSequences(sequences);
    if (!this._core || this._modelBytes <= 0) {
      throw decisionError('no-model', 'No model loaded. Call loadModelFromUrl first.');
    }
    const core = this._core;
    this._ensureDecisionDir();
    const taskId = `${Date.now()}_${++this._decisionFileCounter}`;
    const inputPath = `/decision/input_${taskId}.bin`;
    const outputPath = `/decision/output_${taskId}.bin`;
    try {
      core.FS.writeFile(inputPath, input);
      const count = Number(
        await core.ccall(
          'llamadart_webgpu_decision_run',
          'number',
          ['number', 'string', 'string'],
          [nativeHandle, inputPath, outputPath],
          { async: true },
        ),
      );
      if (count < 0) {
        throw decisionError(
          decisionCoreStatusCode(count),
          this._coreErrorMessage('Decision run failed', count),
        );
      }
      return decodeDecisionOutputs(core.FS.readFile(outputPath), count);
    } finally {
      this._unlinkDecisionFile(inputPath);
      this._unlinkDecisionFile(outputPath);
    }
  }

  async freeDecisionHead(handle: number) {
    const nativeHandle = decisionHandleFrom(handle);
    if (!this._core) {
      return;
    }
    await this._core.ccall(
      'llamadart_webgpu_decision_free',
      'number',
      ['number'],
      [nativeHandle],
      { async: true },
    );
  }

  getLoraAdapterCapabilities(): LoraAdapterCapabilities {
    const unsupported = (reason: string) => ({
      apiVersion: LORA_API_VERSION,
      supported: false,
      reason,
    });
    const core = this._core;
    if (!core) {
      return unsupported('WebGPU core is not initialized');
    }
    if (typeof core._llamadart_webgpu_lora_api_version !== 'function') {
      return unsupported('This WebGPU core build does not include LoRA adapters.');
    }
    const coreVersion = Number(
      core.ccall('llamadart_webgpu_lora_api_version', 'number', [], []),
    );
    if (coreVersion !== LORA_API_VERSION) {
      return unsupported(
        `The WebGPU core implements LoRA API version ${coreVersion}; `
        + `this bridge needs version ${LORA_API_VERSION}.`,
      );
    }
    return { apiVersion: LORA_API_VERSION, supported: true };
  }

  _requireLoraCore() {
    if (!this._core || this._modelBytes <= 0) {
      throw new Error('No model loaded. Call loadModelFromUrl first.');
    }
    const capabilities = this.getLoraAdapterCapabilities();
    if (capabilities.supported !== true) {
      throw new Error(capabilities.reason || 'This bridge cannot load LoRA adapters.');
    }
    return this._core;
  }

  /**
   * Downloads a URL adapter into `adapterPath`, through the Cache API unless
   * `options.useCache` is false. A cache miss stores the response while it is
   * written, so progress starts with the first chunk.
   */
  async _stageLoraAdapterFromUrl(
    url: string,
    adapterPath: string,
    options: RuntimeLoraAdapterLoadOptions,
  ) {
    const core = this._core!;
    const signal = options.signal || null;
    const progressCallback = typeof options.progressCallback === 'function'
      ? options.progressCallback
      : null;
    const fetchTimeoutMs = this._resolveFetchTimeoutMs(options, 180000);
    const chunkTimeoutMs = this._resolveStreamChunkTimeoutMs(options, 90000);
    const fetchInit: RequestInit = signal ? { signal } : {};
    const cacheKey = normalizeAbsoluteUrl(url);
    let cache: Cache | null = null;
    if (options.useCache !== false && typeof globalThis.caches?.open === 'function') {
      try {
        cache = await globalThis.caches.open(this._resolveCacheName(options));
      } catch (_) {
        this._runtimeNotes.push('lora_cache_error');
      }
    }
    for (let attempt = 0; ; attempt += 1) {
      throwIfAborted(signal, LORA_LOAD_ABORT_MESSAGE);
      try {
        let response: Response | null = null;
        if (cache) {
          try {
            response = (await cache.match(cacheKey)) || null;
          } catch (_) {
            this._runtimeNotes.push('lora_cache_error');
          }
        }
        let stored: Promise<void> | null = null;
        if (!response) {
          response = await this._fetchWithTimeout(
            url,
            cache ? fetchInit : { cache: 'no-store', ...fetchInit },
            fetchTimeoutMs,
          );
          if (!response.ok) {
            throw new Error(
              `Failed to fetch LoRA adapter: ${response.status} ${response.statusText}`,
            );
          }
          if (cache) {
            stored = cache.put(cacheKey, response.clone()).then(
              () => {
                this._runtimeNotes.push('lora_cache_stored');
              },
              () => {
                this._runtimeNotes.push('lora_cache_store_failed');
              },
            );
          }
        }
        await writeResponseToFsFileWithProgress(
          response,
          core.FS,
          adapterPath,
          progressCallback,
          {
            useBigIntPosition: this._coreVariant === 'wasm64',
            chunkTimeoutMs,
            signal,
            abortMessage: LORA_LOAD_ABORT_MESSAGE,
          },
        );
        await stored;
        return;
      } catch (error) {
        this._deleteFsFile(adapterPath);
        throwIfAborted(signal, LORA_LOAD_ABORT_MESSAGE);
        if (!isRetryableStreamNetworkError(error) || attempt >= 1) {
          throw error;
        }
        this._runtimeNotes.push(`lora_fetch_retry:${attempt + 1}`);
      }
    }
  }

  async loadLoraAdapter(
    source: string | ArrayBuffer | ArrayBufferView,
    options: RuntimeLoraAdapterLoadOptions = {},
  ): Promise<LoraAdapterInfo> {
    let bytes = null;
    if (typeof source === 'string') {
      if (source.length === 0) {
        throw new Error('LoRA adapter URL is empty.');
      }
    } else {
      bytes = bufferSourceBytes(source);
      if (!bytes) {
        throw new TypeError('LoRA adapter source must be a URL string, an ArrayBuffer or a typed array.');
      }
      if (bytes.byteLength === 0) {
        throw new Error('LoRA adapter bytes are empty.');
      }
    }
    const core = this._requireLoraCore();
    const signal = options.signal || null;
    throwIfAborted(signal, LORA_LOAD_ABORT_MESSAGE);
    ensureFsDirectory(core.FS, '/lora');
    const adapterPath = `/lora/adapter_${++this._loraFileCounter}.gguf`;
    try {
      if (bytes) {
        core.FS.writeFile(adapterPath, bytes);
      } else {
        await this._stageLoraAdapterFromUrl(source as string, adapterPath, options);
      }
      throwIfAborted(signal, LORA_LOAD_ABORT_MESSAGE);
      const handle = Number(
        await core.ccall(
          'llamadart_webgpu_lora_load',
          'number',
          ['string'],
          [adapterPath],
          { async: true },
        ),
      );
      if (handle <= 0) {
        throw new Error(this._coreErrorMessage('Failed to load LoRA adapter', handle));
      }
      this._loraAdaptersLoaded = true;
      return { handle };
    } finally {
      this._deleteFsFile(adapterPath);
    }
  }

  async _callLoraCore(name: string, argTypes: CcallArgType[], args: number[], failure: string) {
    const core = this._requireLoraCore();
    const rc = Number(await core.ccall(name, 'number', argTypes, args, { async: true }));
    if (rc !== 0) {
      throw new Error(this._coreErrorMessage(failure, rc));
    }
  }

  async setLoraAdapter(handle: number, scale = 1) {
    await this._callLoraCore(
      'llamadart_webgpu_lora_set',
      ['number', 'number'],
      [loraHandleFrom(handle), loraScaleFrom(scale)],
      'Failed to apply LoRA adapter',
    );
  }

  async removeLoraAdapter(handle: number) {
    await this._callLoraCore(
      'llamadart_webgpu_lora_remove',
      ['number'],
      [loraHandleFrom(handle)],
      'Failed to remove LoRA adapter',
    );
  }

  async clearLoraAdapters() {
    await this._callLoraCore(
      'llamadart_webgpu_lora_clear',
      [],
      [],
      'Failed to clear LoRA adapters',
    );
  }

  _clearStagedMediaFiles() {
    if (!this._core || this._stagedMediaPaths.length === 0) {
      this._stagedMediaPaths = [];
      return;
    }

    for (const mediaPath of this._stagedMediaPaths) {
      try {
        this._core.FS.unlink(mediaPath);
      } catch (_) {
        // ignore best-effort cleanup failures
      }
    }

    this._stagedMediaPaths = [];
  }

  _clearPendingMedia() {
    this._core?.ccall('llamadart_webgpu_media_clear_pending', null, [], []);
    this._clearStagedMediaFiles();
  }

  _persistMediaBytes(bytes: Uint8Array, extension = '.bin') {
    if (!this._core) {
      throw new Error('WebGPU core is not initialized.');
    }

    try {
      this._core.FS.mkdir('/media');
    } catch (_) {
      // The directory is shared across requests. A following write reports any
      // real filesystem failure without relying on wasm64 analyzePath support.
    }

    this._mediaFileCounter += 1;
    const suffix = typeof extension === 'string' && extension.startsWith('.')
      ? extension
      : '.bin';
    const mediaPath = `/media/input_${Date.now()}_${this._mediaFileCounter}${suffix}`;
    this._core.FS.writeFile(mediaPath, bytes);
    this._stagedMediaPaths.push(mediaPath);
    return mediaPath;
  }

  _addMediaFile(mediaPath: string) {
    const rc = Number(
      this._core!.ccall(
        'llamadart_webgpu_media_add_file',
        'number',
        ['string'],
        [mediaPath],
      ),
    );
    if (rc !== 0) {
      throw new Error(this._coreErrorMessage('Failed to add media file', rc));
    }
  }

  _addRawRgbMediaBytes(bytes: Uint8Array, width: number, height: number) {
    const useHeapBuffer =
      this._core
      && typeof this._core._malloc === 'function'
      && typeof this._core._free === 'function'
      && this._core.HEAPU8
      && typeof this._core.HEAPU8.set === 'function';

    let rc = 0;
    if (useHeapBuffer) {
      const ptr = this._core!._malloc!(bytes.length);
      if (!ptr) {
        throw new Error('Failed to allocate core heap buffer for RGB media bytes');
      }

      try {
        this._core!.HEAPU8!.set(bytes, ptr < 0 ? ptr >>> 0 : ptr);
        rc = Number(
          this._core!.ccall(
            'llamadart_webgpu_media_add_rgb',
            'number',
            ['number', 'number', 'pointer', 'number'],
            [width, height, ptr, bytes.length],
          ),
        );
      } finally {
        this._core!._free!(ptr);
      }
    } else {
      rc = Number(
        this._core!.ccall(
          'llamadart_webgpu_media_add_rgb',
          'number',
          ['number', 'number', 'array', 'number'],
          [width, height, bytes, bytes.length],
        ),
      );
    }

    if (rc !== 0) {
      throw new Error(this._coreErrorMessage('Failed to add raw RGB media bytes', rc));
    }
  }

  _addAudioSamples(samples: Float32Array) {
    const sampleBytes = new Uint8Array(samples.buffer, samples.byteOffset, samples.byteLength);
    const useHeapBuffer =
      this._core
      && typeof this._core._malloc === 'function'
      && typeof this._core._free === 'function'
      && this._core.HEAPU8
      && typeof this._core.HEAPU8.set === 'function';

    let rc = 0;
    if (useHeapBuffer) {
      const ptr = this._core!._malloc!(sampleBytes.length);
      if (!ptr) {
        throw new Error('Failed to allocate core heap buffer for audio samples');
      }

      try {
        this._core!.HEAPU8!.set(sampleBytes, ptr < 0 ? ptr >>> 0 : ptr);
        rc = Number(
          this._core!.ccall(
            'llamadart_webgpu_media_add_audio_f32',
            'number',
            ['pointer', 'number'],
            [ptr, samples.length],
          ),
        );
      } finally {
        this._core!._free!(ptr);
      }
    } else {
      rc = Number(
        this._core!.ccall(
          'llamadart_webgpu_media_add_audio_f32',
          'number',
          ['array', 'number'],
          [sampleBytes, samples.length],
        ),
      );
    }

    if (rc !== 0) {
      throw new Error(this._coreErrorMessage('Failed to add audio samples', rc));
    }
  }

  async _fetchMediaBytes(url: string) {
    const response = await this._fetchWithTimeout(
      url,
      { cache: 'no-store' },
      this._resolveFetchTimeoutMs({}, 120000),
    );
    if (!response.ok) {
      throw new Error(`Failed to fetch media: ${response.status} ${response.statusText}`);
    }

    return new Uint8Array(await response.arrayBuffer());
  }

  async _prepareImageBytesForMultimodal(bytes: Uint8Array, options: MediaImageLimitOptions = {}) {
    const maxPixels = this._resolveMediaImageMaxPixels(options);
    const maxEdge = this._resolveMediaImageMaxEdge(options);
    if (maxPixels <= 0 && maxEdge <= 0) {
      return null;
    }

    return decodeImageBytesToRgb(bytes, {
      maxPixels,
      maxEdge,
    });
  }

  async _stageMultimodalParts(
    parts: readonly MediaPartInput[] | undefined,
    options: MediaImageLimitOptions = {},
  ) {
    this._clearPendingMedia();

    const mediaParts = Array.isArray(parts) ? parts : [];
    if (mediaParts.length === 0) {
      return;
    }

    if (!this._mmProjPath) {
      throw new Error(
        'Multimodal input requires a loaded projector. Call loadMultimodalProjector first.',
      );
    }

    for (const rawPart of mediaParts) {
      const part = (rawPart && typeof rawPart === 'object' ? rawPart : {}) as MediaPartInput;
      const type = String(part.type || '').toLowerCase();

      if (type === 'image') {
        const bytes = toUint8Array(part.bytes);
        if (bytes && bytes.length > 0) {
          const width = Number(part.width);
          const height = Number(part.height);
          const isRawRgb = Number.isInteger(width)
            && Number.isInteger(height)
            && width > 0
            && height > 0
            && bytes.length === (width * height * 3);

          if (isRawRgb) {
            this._addRawRgbMediaBytes(bytes, width, height);
          } else {
            const prepared = await this._prepareImageBytesForMultimodal(bytes, options);
            if (prepared && prepared.bytes && prepared.bytes.length > 0) {
              const mediaPath = this._persistMediaBytes(prepared.bytes, '.img');
              this._addMediaFile(mediaPath);
              if (prepared.resized) {
                this._runtimeNotes.push(
                  `media_image_resized:${prepared.sourceWidth}x${prepared.sourceHeight}->${prepared.width}x${prepared.height}`,
                );
              }
            } else {
              const mediaPath = this._persistMediaBytes(bytes, '.img');
              this._addMediaFile(mediaPath);
            }
          }
          continue;
        }

        if (typeof part.url !== 'string' || part.url.length === 0) {
          throw new Error('Image part must provide bytes or url.');
        }

        const fetched = await this._fetchMediaBytes(part.url);
        const prepared = await this._prepareImageBytesForMultimodal(fetched, options);
        if (prepared && prepared.bytes && prepared.bytes.length > 0) {
          const mediaPath = this._persistMediaBytes(prepared.bytes, '.img');
          this._addMediaFile(mediaPath);
          if (prepared.resized) {
            this._runtimeNotes.push(
              `media_image_resized:${prepared.sourceWidth}x${prepared.sourceHeight}->${prepared.width}x${prepared.height}`,
            );
          }
        } else {
          const mediaPath = this._persistMediaBytes(fetched, '.img');
          this._addMediaFile(mediaPath);
        }
        continue;
      }

      if (type === 'audio') {
        const samples = toFloat32Array(part.samples);
        if (samples && samples.length > 0) {
          this._addAudioSamples(samples);
          continue;
        }

        const bytes = toUint8Array(part.bytes);
        if (bytes && bytes.length > 0) {
          const mediaPath = this._persistMediaBytes(bytes, '.aud');
          this._addMediaFile(mediaPath);
          continue;
        }

        if (typeof part.url !== 'string' || part.url.length === 0) {
          throw new Error('Audio part must provide samples, bytes, or url.');
        }

        const fetched = await this._fetchMediaBytes(part.url);
        const mediaPath = this._persistMediaBytes(fetched, '.aud');
        this._addMediaFile(mediaPath);
      }
    }
  }

  getCompletionCapabilities(): CompletionCapabilities {
    const core = this._core;
    if (!core || typeof core._llamadart_webgpu_completion_capabilities_json !== 'function') {
      return { ...NO_COMPLETION_CAPABILITIES };
    }
    const capabilities = completionCapabilitiesFrom(
      core.ccall('llamadart_webgpu_completion_capabilities_json', 'string', [], []),
    );
    if (typeof core._llamadart_webgpu_begin_generation_multi_end_bytes !== 'function') {
      capabilities.thinkingBudgetMultiEnd = false;
    }
    if (typeof core._llamadart_webgpu_set_next_ignore_eos !== 'function') {
      capabilities.ignoreEos = false;
    }
    if (typeof core._llamadart_webgpu_set_next_top_logprobs !== 'function'
        || typeof core._llamadart_webgpu_last_token_logprobs_json !== 'function') {
      capabilities.topLogprobs = false;
    }
    if (typeof core._llamadart_webgpu_set_next_sampling_shape !== 'function') {
      capabilities.typicalP = false;
      capabilities.topNSigma = false;
      capabilities.xtc = false;
      capabilities.dynatemp = false;
    }
    if (typeof core._llamadart_webgpu_set_next_sampler_controls !== 'function') {
      capabilities.mirostat = false;
      capabilities.dry = false;
    }
    if (typeof core._llamadart_webgpu_add_next_logit_bias !== 'function') {
      capabilities.logitBias = false;
    }
    return capabilities;
  }

  async createCompletion(prompt: string, options: RuntimeCompletionOptions = {}): Promise<string> {
    if (this._modelBytes <= 0) {
      throw new Error('No model loaded. Call loadModelFromUrl first.');
    }
    const sampling = resolveCompletionSamplingOptions(options);
    requireCompletionCapabilities(sampling, this.getCompletionCapabilities());
    if (sampling.speculative) {
      requireListedStrategies(
        sampling.speculative,
        this._core!.ccall('llamadart_webgpu_completion_capabilities_json', 'string', [], []) as string,
      );
    }
    const onTokenLogprobs = options.onTokenLogprobs;
    const streamTopLogprobs = sampling.topLogprobs != null && typeof onTokenLogprobs === 'function';
    const budget = sampling.thinkingBudget;
    const naturalEndTags = budget?.naturalEndTags;
    const input = this._coreText(
      String(prompt),
      naturalEndTags == null
        ? 'llamadart_webgpu_begin_generation_bytes'
        : 'llamadart_webgpu_begin_generation_multi_end_bytes',
      'llamadart_webgpu_begin_generation',
    );

    this._abortRequested = false;
    const startedAt = performance.now();
    let firstTokenAt: number | null = null;

    let nPredict = Number(options.nPredict) > 0 ? Number(options.nPredict) : 256;
    const hasMediaParts = Array.isArray(options.parts) && options.parts.length > 0;
    if (hasMediaParts) {
      const requestedMediaCap = Number(options.mediaMaxPredict);
      const mediaCap = Number.isFinite(requestedMediaCap) && requestedMediaCap > 0
        ? Math.max(32, Math.trunc(requestedMediaCap))
        : 256;
      if (nPredict > mediaCap) {
        nPredict = mediaCap;
        this._runtimeNotes.push(`media_n_predict_capped:${mediaCap}`);
      }
    }
    const temp = Number.isFinite(options.temp) ? Number(options.temp) : 0.8;
    const topK = Number.isFinite(options.topK) ? Number(options.topK) : 40;
    const topP = Number.isFinite(options.topP) ? Number(options.topP) : 0.95;
    const penalty = Number.isFinite(options.penalty) ? Number(options.penalty) : 1.1;
    // An empty grammar constrains nothing, but native llamadart then keeps
    // the prompt out of the penalties, so it reaches the core.
    const grammar = typeof options.grammar === 'string' ? options.grammar : null;
    const seed = Number.isInteger(options.seed)
      ? Number(options.seed)
      : Math.floor(Math.random() * 0xffffffff);

    await this._stageMultimodalParts(options.parts, options);

    let generationStarted = false;
    const speculativePaths: string[] = [];

    try {
      if (sampling.speculative) {
        await this._setNextSpeculative(sampling.speculative, nPredict, speculativePaths);
      }
      if (sampling.grammarOptions) {
        this._setNextGrammar(sampling.grammarOptions);
      }
      if (sampling.thinkingBudget?.pauseGrammar === false) {
        // After _setNextGrammar, which restores the default.
        this._core!.ccall('llamadart_webgpu_set_next_grammar_reasoning_pause', null, ['number'], [0]);
      }
      if (sampling.ignoreEos) {
        this._core!.ccall('llamadart_webgpu_set_next_ignore_eos', null, [], []);
      }
      if (sampling.shape) {
        const { typicalP, topNSigma, xtcProbability, xtcThreshold, dynatempRange, dynatempExponent } = sampling.shape;
        this._core!.ccall(
          'llamadart_webgpu_set_next_sampling_shape', null,
          ['number', 'number', 'number', 'number', 'number', 'number'],
          [typicalP, topNSigma, xtcProbability, xtcThreshold, dynatempRange, dynatempExponent],
        );
      }
      if (sampling.controls) {
        const { mirostat, mirostatTau, mirostatEta, dryMultiplier, dryBase,
          dryAllowedLength, dryPenaltyLastN, drySequenceBreakers } = sampling.controls;
        this._core!.ccall(
          'llamadart_webgpu_set_next_sampler_controls', null,
          ['number', 'number', 'number', 'number', 'number', 'number', 'number', 'string'],
          [mirostat, mirostatTau, mirostatEta, dryMultiplier, dryBase, dryAllowedLength, dryPenaltyLastN,
            JSON.stringify(drySequenceBreakers)],
        );
      }
      for (const [token, bias] of sampling.logitBias) {
        this._core!.ccall('llamadart_webgpu_add_next_logit_bias', null, ['number', 'number'], [token, bias]);
      }
      if (streamTopLogprobs) {
        this._core!.ccall('llamadart_webgpu_set_next_top_logprobs', null, ['number'], [sampling.topLogprobs]);
      }
      const beginRc = Number(
        await this._core!.ccall(
          input.exportName,
          'number',
          [
            ...input.argTypes, 'number', 'number', 'number', 'number', 'string', 'number', 'number', 'number',
            'number', 'string', 'string', 'string', 'number',
            ...(naturalEndTags == null ? [] : ['string', 'number'] as const),
          ],
          [
            ...input.args,
            temp,
            topK,
            topP,
            penalty,
            grammar,
            seed >>> 0,
            sampling.minP,
            sampling.presencePenalty,
            budget?.maxTokens ?? 0,
            budget?.startTag ?? null,
            budget?.endTag ?? null,
            budget?.forcedMessage ?? null,
            sampling.penaltyPromptTokensWithGrammar ? 2 : sampling.penaltyPromptTokens ? 0 : 1,
            ...(naturalEndTags == null
              ? [] : [JSON.stringify(naturalEndTags), budget?.grammarReplayEndIndex ?? -1]),
          ],
          { async: true },
        ),
      );

      if (beginRc === GENERATION_ALREADY_ACTIVE_RC) {
        throw new Error(GENERATION_ALREADY_ACTIVE_MESSAGE);
      }

      if (beginRc !== 0) {
        throw new Error(this._coreErrorMessage('Failed to start generation', beginRc));
      }

      generationStarted = true;
      for (const path of speculativePaths.splice(0)) {
        this._deleteFsFile(path);
      }

      let generated = 0;
      const shouldEmitCurrentText = options.emitCurrentTextOnToken !== false;
      const tokenEventEncoding = typeof options.tokenEventEncoding === 'string'
        ? String(options.tokenEventEncoding || '').toLowerCase()
        : 'bytes';
      const emitTokenText = tokenEventEncoding === 'text';
      // Yield in workers as well as on the main thread. Without a macrotask
      // boundary, worker token events and cancellation messages remain queued
      // until generation has already completed.
      const yieldInterval = 4;
      // The streaming decoder holds back an incomplete trailing character.
      // Cores without the bytes export keep the string read and U+FFFD trim.
      // ignoreBOM: a leading U+FEFF is generated text, not a byte order mark.
      const readsOutputBytes =
        typeof this._core!._llamadart_webgpu_last_output_bytes_json === 'function';
      const outputDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
      let outputByteLength = 0;
      let legacyEmittedText = '';
      let text = '';
      const readOutputDelta = (final: boolean): string => {
        if (!readsOutputBytes) {
          text = this._core!.ccall('llamadart_webgpu_last_output', 'string', [], []) || (final ? text : '');
          const stableText = final ? text : trimUnstableUtf8Tail(text);
          if (!stableText.startsWith(legacyEmittedText)) {
            if (final) {
              return '';
            }
            legacyEmittedText = '';
          }
          const delta = stableText.slice(legacyEmittedText.length);
          legacyEmittedText = stableText;
          return delta;
        }
        const bytes = this._coreTextBytes('llamadart_webgpu_last_output_bytes_json', [outputByteLength]);
        outputByteLength += bytes.length;
        const delta = outputDecoder.decode(bytes, { stream: !final });
        text += delta;
        return delta;
      };
      let finishReason: CompletionFinishReason = 'length';
      const emitPendingLogprobs = () => {
        if (streamTopLogprobs) {
          const raw = this._core!.ccall('llamadart_webgpu_last_token_logprobs_json', 'string', [], []);
          if (raw) {
            onTokenLogprobs([tokenLogprobsFrom(JSON.parse(raw))]);
          }
        }
      };

      while (generated < nPredict) {
        if (this._abortRequested || options.signal?.aborted) {
          finishReason = 'cancelled';
          break;
        }

        const stepRc = Number(
          await this._core!.ccall(
            'llamadart_webgpu_next_token',
            'number',
            [],
            [],
            { async: true },
          ),
        );
        if (stepRc === 0) {
          emitPendingLogprobs();
          finishReason = this._abortRequested || options.signal?.aborted
            ? 'cancelled'
            : 'stop';
          break;
        }

        if (stepRc < 0) {
          const stepErrorText = this._coreErrorMessage('Generation step failed', stepRc);

          if (generated > 0 && this._isContextLimitGenerationError(stepErrorText)) {
            emitPendingLogprobs();
            this._runtimeNotes.push('generation_stopped_context_limit');
            this._emitLogger(
              'warn',
              'warning: generation reached context/memory limit; returning partial output.',
            );
            break;
          }

          if (
            sampling.speculative == null
            && this._shouldAttemptGenerationRecovery(stepErrorText, options, generated)
          ) {
            const recovered = await this._recoverGenerationWithCpuFallback(options);
            if (recovered) {
              if (generationStarted) {
                try {
                  this._core!.ccall('llamadart_webgpu_end_generation', null, [], []);
                } catch (_) {
                  // best-effort cleanup before retry
                }
                generationStarted = false;
              }
              this._clearPendingMedia();

              const retryOptions = {
                ...options,
                _llamadartGenerationRecoveryAttempted: true,
              };
              return await this.createCompletion(prompt, retryOptions);
            }
          }

          throw new Error(stepErrorText);
        }

        generated += 1;
        emitPendingLogprobs();
        const deltaText = readOutputDelta(false);
        if (deltaText.length > 0) {
          firstTokenAt ??= performance.now();

          if (typeof options.onToken === 'function') {
            const piecePayload = emitTokenText
              ? deltaText
              : textEncoder.encode(deltaText);
            options.onToken(piecePayload, shouldEmitCurrentText ? text : null);
          }
        }

        if (yieldInterval > 0 && (generated % yieldInterval) === 0) {
          await new Promise((resolve) => setTimeout(resolve, 0));
        }
      }

      const tailText = readOutputDelta(true);
      if (tailText.length > 0) {
        firstTokenAt ??= performance.now();
        if (typeof options.onToken === 'function') {
          const piecePayload = emitTokenText
            ? tailText
            : textEncoder.encode(tailText);
          options.onToken(piecePayload, shouldEmitCurrentText ? text : null);
        }
      }
      if (typeof options.onUsage === 'function') {
        const counts = JSON.parse(
          this._core!.ccall('llamadart_webgpu_last_generation_usage_json', 'string', [], []) || '{}',
        );
        const speculative = counts?.speculative;
        options.onUsage({
          promptTokens: Number(counts?.promptTokens) || 0,
          cachedPromptTokens: Number(counts?.cachedPromptTokens) || 0,
          completionTokens: Number(counts?.completionTokens) || 0,
          timeToFirstTokenMs: firstTokenAt == null ? null : firstTokenAt - startedAt,
          durationMs: performance.now() - startedAt,
          finishReason,
          ...(speculative && typeof speculative === 'object'
            ? {
                speculative: {
                  draftTokens: Number(speculative.draftTokens) || 0,
                  acceptedDraftTokens: Number(speculative.acceptedDraftTokens) || 0,
                  draftAttempts: Number(speculative.draftAttempts) || 0,
                  verifyTokens: Number(speculative.verifyTokens) || 0,
                  replayTokens: Number(speculative.replayTokens) || 0,
                },
              }
            : {}),
        });
      }
      return text;
    } finally {
      if (generationStarted) {
        // Async: ending a speculative generation frees its draft context,
        // which waits for the WebGPU device and suspends the core under
        // ASYNCIFY. A synchronous ccall would return before the free ends.
        await this._core!.ccall('llamadart_webgpu_end_generation', null, [], [], { async: true });
      }
      for (const path of speculativePaths) {
        this._deleteFsFile(path);
      }
      this._clearPendingMedia();
    }
  }

  async tokenize(text: string, _addSpecial = true) {
    if (this._modelBytes <= 0) {
      throw new Error('No model loaded. Call loadModelFromUrl first.');
    }

    const input = this._coreText(String(text), 'llamadart_webgpu_tokenize_bytes_to_json', 'llamadart_webgpu_tokenize_to_json');
    const rc = Number(
      await this._core!.ccall(
        input.exportName,
        'number',
        [...input.argTypes, 'number'],
        [...input.args, _addSpecial ? 1 : 0],
        { async: true },
      ),
    );

    if (rc < 0) {
      throw new Error(this._coreErrorMessage('Tokenization failed', rc));
    }

    const raw = this._core!.ccall('llamadart_webgpu_last_tokens_json', 'string', [], []) || '[]';
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? parsed.map((v) => Number(v) | 0)
      : [];
  }

  _ensureStateDir() {
    const core = this._core;
    if (!core?.FS) {
      throw new Error('Bridge filesystem is not initialized');
    }

    ensureFsDirectory(core.FS, '/states');
  }

  _normalizeStateTokens(tokens: number[] | ArrayLike<number> | null | undefined) {
    const normalized = Array.isArray(tokens)
      ? tokens
      : Array.from(tokens || []);
    return normalized.map((value) => Number(value) | 0);
  }

  _nextStateTempPath() {
    this._ensureStateDir();
    this._stateFileCounter += 1;
    return `/states/state_${Date.now()}_${this._stateFileCounter}.bin`;
  }

  getStateIdentity(): StateIdentityInfo | null {
    const core = this._core;
    if (this._modelBytes <= 0 || !core) {
      throw new Error('No model loaded. Call loadModelFromUrl first.');
    }
    if (typeof core._llamadart_webgpu_state_context_json !== 'function') return null;

    const raw = core.ccall('llamadart_webgpu_state_context_json', 'string', [], []);
    if (raw === '') throw new Error('No model loaded. Call loadModelFromUrl first.');

    const identity = raw === null ? null : JSON.parse(raw) as Partial<StateIdentityInfo> | null;
    if (!identity
      || typeof identity.runtimeBuild !== 'string'
      || typeof identity.sessionFormatVersion !== 'number'
      || !Number.isInteger(identity.sessionFormatVersion) || identity.sessionFormatVersion <= 0
      || typeof identity.contextSize !== 'number'
      || !Number.isInteger(identity.contextSize) || identity.contextSize <= 0
      || typeof identity.typeK !== 'string' || typeof identity.typeV !== 'string'
      || (identity.flashAttn !== 'auto' && identity.flashAttn !== 'disabled' && identity.flashAttn !== 'enabled')
      || typeof identity.nSeqMax !== 'number' || !Number.isInteger(identity.nSeqMax) || identity.nSeqMax <= 0
      || typeof identity.kvUnified !== 'boolean' || typeof identity.swaFull !== 'boolean'
      || typeof identity.ropeFreqBase !== 'number' || !Number.isFinite(identity.ropeFreqBase)
      || typeof identity.ropeFreqScale !== 'number' || !Number.isFinite(identity.ropeFreqScale)) {
      throw new Error('Invalid state identity from the Wasm core.');
    }
    return {
      runtimeBuild: identity.runtimeBuild,
      sessionFormatVersion: identity.sessionFormatVersion,
      contextSize: identity.contextSize,
      typeK: identity.typeK,
      typeV: identity.typeV,
      flashAttn: identity.flashAttn,
      nSeqMax: identity.nSeqMax,
      kvUnified: identity.kvUnified,
      swaFull: identity.swaFull,
      ropeFreqBase: identity.ropeFreqBase,
      ropeFreqScale: identity.ropeFreqScale,
    };
  }

  async stateSaveFile(path: string, tokens: number[] | ArrayLike<number> = []): Promise<true> {
    if (this._modelBytes <= 0) {
      throw new Error('No model loaded. Call loadModelFromUrl first.');
    }
    if (typeof path !== 'string' || path.length === 0) {
      throw new Error('State file path is empty.');
    }

    const normalized = this._normalizeStateTokens(tokens);
    const tokenText = JSON.stringify(normalized);
    const rc = Number(
      await this._core!.ccall(
        'llamadart_webgpu_state_save_file',
        'number',
        ['string', 'string'],
        [path, tokenText],
        { async: true },
      ),
    );

    if (rc < 0) {
      throw new Error(this._coreErrorMessage('State save failed', rc));
    }

    return true;
  }

  async stateLoadFile(path: string, tokenCapacity = this.getContextSize()) {
    if (this._modelBytes <= 0) {
      throw new Error('No model loaded. Call loadModelFromUrl first.');
    }
    if (typeof path !== 'string' || path.length === 0) {
      throw new Error('State file path is empty.');
    }

    const capacity = Number(tokenCapacity) > 0
      ? Math.trunc(Number(tokenCapacity))
      : this.getContextSize();
    const rc = Number(
      await this._core!.ccall(
        'llamadart_webgpu_state_load_file',
        'number',
        ['string', 'number'],
        [path, capacity],
        { async: true },
      ),
    );

    if (rc < 0) {
      throw new Error(this._coreErrorMessage('State load failed', rc));
    }

    const raw = this._core!.ccall('llamadart_webgpu_last_tokens_json', 'string', [], []) || '[]';
    const parsed = JSON.parse(raw);
    const restoredTokens = Array.isArray(parsed)
      ? parsed.map((v) => Number(v) | 0)
      : [];

    return { tokens: restoredTokens };
  }

  async stateSaveBytes(tokens: number[] | ArrayLike<number> = []) {
    if (this._modelBytes <= 0) {
      throw new Error('No model loaded. Call loadModelFromUrl first.');
    }

    const tempPath = this._nextStateTempPath();
    try {
      await this.stateSaveFile(tempPath, tokens);
      const bytes = this._core!.FS.readFile(tempPath);
      return bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes || []);
    } finally {
      this._deleteFsFile(tempPath);
    }
  }

  async stateLoadBytes(
    bytes: Uint8Array | ArrayBuffer | ArrayLike<number>,
    tokenCapacity = this.getContextSize(),
  ) {
    if (this._modelBytes <= 0) {
      throw new Error('No model loaded. Call loadModelFromUrl first.');
    }

    const normalizedBytes = toUint8Array(bytes);
    if (!normalizedBytes || normalizedBytes.length === 0) {
      throw new Error('State bytes are empty.');
    }

    const tempPath = this._nextStateTempPath();
    try {
      this._core!.FS.writeFile(tempPath, normalizedBytes);
      return await this.stateLoadFile(tempPath, tokenCapacity);
    } finally {
      this._deleteFsFile(tempPath);
    }
  }

  async detokenize(tokens: number[] | ArrayLike<number>, _special = false) {
    if (this._modelBytes <= 0) {
      throw new Error('No model loaded. Call loadModelFromUrl first.');
    }

    const normalized = Array.isArray(tokens)
      ? tokens
      : Array.from(tokens || []);
    const tokenText = JSON.stringify(normalized.map((v) => Number(v) | 0));

    const rc = Number(
      await this._core!.ccall(
        'llamadart_webgpu_detokenize_from_json',
        'number',
        ['string', 'number'],
        [tokenText, _special ? 1 : 0],
        { async: true },
      ),
    );

    if (rc < 0) {
      throw new Error(this._coreErrorMessage('Detokenization failed', rc));
    }

    if (typeof this._core!._llamadart_webgpu_last_detokenized_bytes_json === 'function') {
      return new TextDecoder('utf-8', { ignoreBOM: true })
        .decode(this._coreTextBytes('llamadart_webgpu_last_detokenized_bytes_json'));
    }
    return this._core!.ccall('llamadart_webgpu_last_detokenized', 'string', [], []) || '';
  }

  // A 'string' ccall argument reaches the core as a C string, which ends at the
  // first U+0000, so text goes as UTF-8 bytes and a length when the core can
  // take them. An older core would silently drop the rest of the text.
  _coreText(text: string, bytesExport: TextBytesExport, stringExport: string): {
    exportName: string;
    argTypes: CcallArgType[];
    args: CcallArg[];
  } {
    if (typeof this._core![`_${bytesExport}`] === 'function') {
      const bytes = textEncoder.encode(text);
      return { exportName: bytesExport, argTypes: ['array', 'number'], args: [bytes, bytes.length] };
    }
    if (text.includes('\0')) {
      throw new Error(
        `Text contains U+0000, which this core cannot read: it lacks ${bytesExport}. `
        + 'Use the core from the same bridge release.',
      );
    }
    return { exportName: stringExport, argTypes: ['string'], args: [text] };
  }

  // Core text as raw bytes: a 'string' ccall hand-decodes 16 bytes or fewer
  // and turns an incomplete or invalid UTF-8 sequence into wrong but valid
  // code points instead of U+FFFD.
  _coreTextBytes(exportName: string, args: number[] = []): Uint8Array {
    const argTypes = args.map((): CcallArgType => 'number');
    return Uint8Array.from(JSON.parse(this._core!.ccall(exportName, 'string', argTypes, args) || '[]'));
  }

  _embeddingAssetVersion() {
    return embeddingAssetVersion(this._coreVariant === 'wasm64'
      ? this._config.coreModuleUrlMem64 : this._config.coreModuleUrl);
  }

  _rerankingCore() {
    const core = this._core;
    const prefix = 'llamadart_webgpu_';
    const names = ['reranking_capabilities_json', 'create_reranking_context', 'rerank_begin',
      'rerank_add_document', 'rerank_step', 'rerank_error_json', 'rerank_result_json', 'rerank_end'];
    if (!core || !names.every(name => typeof core[('_' + prefix + name) as keyof LlamaCoreModule] === 'function')) {
      throw missingRerankingCapability(this._embeddingAssetVersion());
    }
    return core;
  }

  async getRerankingCapabilities(): Promise<RerankingCapabilities> {
    if (this._modelBytes <= 0) return { ...noRerankingModel, classifierLabels: [] };
    const core = this._rerankingCore();
    let value: unknown;
    try {
      value = JSON.parse(core.ccall('llamadart_webgpu_reranking_capabilities_json', 'string', [], []) || 'null');
    } catch (error) {
      if (error instanceof WebAssembly.RuntimeError) throw error;
      throw missingRerankingCapability(this._embeddingAssetVersion());
    }
    return rerankingCapabilitiesFrom(value, this._embeddingAssetVersion());
  }

  async _createRerankingContext(publish: boolean): Promise<void> {
    if (this._modelBytes <= 0) throw missingRerankingModel();
    const core = this._rerankingCore();
    const rc = Number(await core.ccall('llamadart_webgpu_create_reranking_context', 'number', [], [], { async: true }));
    if (rc === -39) {
      await this._releaseLoadedModel(core);
    }
    if (rc !== 0 && rc !== -34) throw rerankingCoreError(rc);
    this._nCtx = this._readNativeContextSize(core) ?? this._nCtx;
    const state = readSharedCoreState(core);
    if (publish && state?.loaded && state.ownerId === this._runtimeId) {
      publishSharedCoreState(core, { ...state, contextSize: this._nCtx });
    }
    if (rc !== 0) throw rerankingCoreError(rc);
    this._rerankingContext = true;
  }

  createRerankingContext(): Promise<void> {
    return this._createRerankingContext(true);
  }

  async rerank(query: string, documents: string[], progress?: RerankingProgress): Promise<RerankOutput> {
    const inputs = snapshotRerank(query, documents);
    if (this._modelBytes <= 0) throw missingRerankingModel();
    const core = this._rerankingCore();
    this._abortRequested = false;
    const check = (rc = 0) => {
      if (this._abortRequested) throw rerankingCoreError(-37);
      if (rc < 0) {
        const size = rc === -35
          ? JSON.parse(core.ccall('llamadart_webgpu_rerank_error_json', 'string', [], []) || 'null') as RerankingInputSize
          : undefined;
        throw rerankingCoreError(rc, size);
      }
    };
    const textCall = (name: string, text: string) => {
      const limit = 512 * 1024;
      const useHeap = core.llamadartHeapCcall === true;
      const bytes = useHeap || text.length <= limit ? textEncoder.encode(text) : null;
      if (!bytes || (!useHeap && bytes.length > limit)) {
        throw new RerankingError('RERANKING_INPUT_TOO_LARGE', 'A reranking query or document must fit in 512 KiB of UTF-8.');
      }
      try {
        return Number(core.ccall('llamadart_webgpu_rerank_' + name, 'number', ['array', 'number'], [bytes, bytes.length]));
      } catch (error) {
        if (isCoreInputTooLargeError(error)) {
          throw new RerankingError('RERANKING_INPUT_TOO_LARGE', error.message);
        }
        throw error;
      }
    };

    const began = textCall('begin', query);
    if (began < 0) check(began);
    try {
      check();
      for (const text of inputs) check(textCall('add_document', text));
      for (let remaining = inputs.length; remaining > 0;) {
        const next = Number(await core.ccall('llamadart_webgpu_rerank_step', 'number', [], [], { async: true }));
        check(next);
        if (!Number.isInteger(next) || next >= remaining) throw rerankingCoreError(-36);
        remaining = next;
        progress?.({ completed: inputs.length - remaining, total: inputs.length });
        // A Wasm CPU pass can finish before the worker can receive a cancel message.
        await new Promise(resolve => setTimeout(resolve, 0));
        check();
      }
      const result = JSON.parse(core.ccall('llamadart_webgpu_rerank_result_json', 'string', [], []) || 'null') as RerankOutput;
      if (!Array.isArray(result?.scores) || result.scores.length !== inputs.length
          || !Array.isArray(result.classifierLabels) || !result.classifierLabels.length
          || !result.scores.every(row => Array.isArray(row) && row.length === result.classifierLabels.length && row.every(Number.isFinite))) {
        throw rerankingCoreError(-36);
      }
      return result;
    } finally {
      if (this._core === core && !this._coreRetired) core.ccall('llamadart_webgpu_rerank_end', null, [], []);
    }
  }

  async getEmbeddingCapabilities(): Promise<EmbeddingCapabilities> {
    if (this._modelBytes <= 0) return { ...EMPTY_EMBEDDING_CAPABILITIES };
    if (typeof this._core?._llamadart_webgpu_embedding_capabilities_json !== 'function'
      || typeof this._core?._llamadart_webgpu_embed_parts_to_json !== 'function') {
      throw missingEmbeddingCapability(this._embeddingAssetVersion());
    }
    return embeddingCapabilitiesFrom(
      this._core.ccall('llamadart_webgpu_embedding_capabilities_json', 'string', [], []),
      this._embeddingAssetVersion(),
    );
  }

  async _preflightEmbeddingInputs(inputs: EmbedInput[]) {
    if (!inputs.some(Array.isArray)) return;
    const caps = await this.getEmbeddingCapabilities();
    for (const input of inputs) requireEmbeddingModalities(input, caps, !!this._mmProjPath);
  }

  async _embedParts(parts: Exclude<EmbedInput, string>, options: EmbedOptions) {
    const prompt = parts.map((part) => part.type === 'text' ? part.text : EMBEDDING_MEDIA_MARKER).join('');
    const promptBytes = textEncoder.encode(prompt);
    const media = parts.filter((part) => part.type !== 'text');
    try {
      await this._stageMultimodalParts(media);
      if (this._abortRequested) throw createAbortError('Embedding was cancelled.');
      const rc = Number(await this._core!.ccall('llamadart_webgpu_embed_parts_to_json', 'number',
        ['array', 'number', 'number'], [promptBytes, options?.normalize !== false ? 1 : 0, promptBytes.length], { async: true }));
      if (this._abortRequested) throw createAbortError('Embedding was cancelled.');
      if (rc < 0) throw embeddingCoreError(rc, this._embeddingAssetVersion());
      const raw = this._core!.ccall('llamadart_webgpu_last_embedding_json', 'string', [], []) || '[]';
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed.map((v) => Number.isFinite(Number(v)) ? Number(v) : 0) : [];
    } catch (error) {
      if (error instanceof WebAssembly.RuntimeError) throw error;
      if (isCoreInputTooLargeError(error)) {
        throw new EmbeddingError('EMBEDDING_INPUT_TOO_LARGE', error.message);
      }
      if (error instanceof EmbeddingError || (error as Error)?.name === 'AbortError') throw error;
      // Decoders/fetchers can include URLs or paths; never expose those here.
      throw new EmbeddingError('EMBEDDING_FAILED', 'Embedding media preparation or execution failed.');
    } finally {
      this._clearPendingMedia();
    }
  }

  async _probeSafariEmbeddings(): Promise<SafariGpuProbeResult> {
    const readProbeVector = async (prompt: string) => {
      const { dimension, values } = await this._readTextEmbedding(prompt, { normalize: true }, true);
      if (values.length !== dimension || !values.every((value): value is number => Number.isFinite(value))) {
        return null;
      }

      // Native normalization can give a collapsed vector unit norm.
      const significantComponents = values.filter((value) => Math.abs(value) >= SAFARI_EMBEDDING_PROBE_MIN_COMPONENT);
      const norm = Math.hypot(...values);
      return significantComponents.length >= 2 && Math.abs(norm - 1) < 0.01 ? { values, norm } : null;
    };

    // The native overflow check uses the effective microbatch after context setup.
    const promptPairs = [
      ['The Eiffel Tower is in Paris.', 'WebGPU runs matrix math on the GPU.'],
      ['cat', 'dog'],
    ];
    for (const [firstPrompt, secondPrompt] of promptPairs) {
      try {
        const first = await readProbeVector(firstPrompt);
        if (!first) return 'failed';
        const second = await readProbeVector(secondPrompt);
        if (!second || first.values.length !== second.values.length) return 'failed';

        const dot = first.values.reduce((sum, value, index) => sum + value * second.values[index], 0);
        return dot / (first.norm * second.norm) < SAFARI_EMBEDDING_PROBE_MAX_COSINE ? 'passed' : 'failed';
      } catch (error) {
        if (!(error instanceof EmbeddingInputTooLongError)) throw error;
      }
    }
    this._runtimeNotes.push('safari_gpu_probe_skipped_input_too_long');
    return 'skipped';
  }

  async _readTextEmbedding(
    text: string,
    options: EmbedOptions,
    classifyOverflow = false,
  ): Promise<{ dimension: number; values: unknown[] }> {
    if (this._modelBytes <= 0) {
      throw new Error('No model loaded. Call loadModelFromUrl first.');
    }

    const normalize = options?.normalize !== false;
    const input = this._coreText(String(text), 'llamadart_webgpu_embed_bytes_to_json', 'llamadart_webgpu_embed_to_json');
    let rc: number;
    try {
      rc = Number(
        await this._core!.ccall(
          input.exportName,
          'number',
          [...input.argTypes, 'number'],
          [...input.args, normalize ? 1 : 0],
          { async: true },
        ),
      );
    } catch (error) {
      if (isCoreInputTooLargeError(error)) {
        throw new EmbeddingError('EMBEDDING_INPUT_TOO_LARGE', error.message);
      }
      throw error;
    }

    if (rc < 0) {
      const message = this._coreErrorMessage('Embedding generation failed', rc);
      if (classifyOverflow && rc === -12) throw new EmbeddingInputTooLongError(message);
      throw new Error(message);
    }

    const raw = this._core!.ccall('llamadart_webgpu_last_embedding_json', 'string', [], []) || '[]';
    const parsed = JSON.parse(raw);
    return { dimension: rc, values: Array.isArray(parsed) ? parsed : [] };
  }

  async embed(text: EmbedInput, options: EmbedOptions = {}) {
    if (Array.isArray(text)) {
      const parts = snapshotEmbedInput(text) as Exclude<EmbedInput, string>;
      this._abortRequested = false;
      await this._preflightEmbeddingInputs([parts]);
      if (this._abortRequested) throw createAbortError('Embedding was cancelled.');
      return this._embedParts(parts, options);
    }
    const { values } = await this._readTextEmbedding(text, options);
    return values.map((value) => {
      const numeric = Number(value);
      return Number.isFinite(numeric) ? numeric : 0;
    });
  }

  async embedBatch(texts: EmbedInput[], options: EmbedOptions = {}) {
    const normalized = Array.isArray(texts)
      ? texts
      : Array.from(texts || []) as EmbedInput[];
    if (normalized.length === 0) {
      return [];
    }

    const inputs = normalized.map((input) => typeof input === 'string' ? input : snapshotEmbedInput(input));
    this._abortRequested = false;
    await this._preflightEmbeddingInputs(inputs);

    const normalize = options?.normalize !== false;
    const onProgress = (options as Record<string, unknown> | undefined)?.[EMBED_BATCH_PROGRESS_OPTION];
    const vectors = [];
    for (const text of inputs) {
      if (this._abortRequested) throw createAbortError('Batch embedding was cancelled.');
      vectors.push(await (typeof text === 'string'
        ? this.embed(text, { normalize }) : this._embedParts(text, { normalize })));
      if (typeof onProgress === 'function') {
        (onProgress as EmbedBatchProgressHook)({ completed: vectors.length, total: inputs.length });
      }
    }
    return vectors;
  }

  async scoreNextToken(prompt: string, options: NextTokenScoreOptions = {}) {
    if (this._modelBytes <= 0) {
      throw new Error('No model loaded. Call loadModelFromUrl first.');
    }
    if (typeof prompt !== 'string') {
      throw new TypeError('Next-token scoring prompt must be a string.');
    }

    const candidates = nextTokenCandidateIds(options?.candidates);
    const topK = options?.topK ?? 0;
    if (!isInt32(topK)) {
      throw new TypeError(`Next-token topK is ${String(topK)}; expected a 32-bit integer.`);
    }
    const reusePromptPrefix = options?.reusePromptPrefix !== false;

    const input = this._coreText(
      prompt,
      'llamadart_webgpu_score_next_token_bytes_to_json',
      'llamadart_webgpu_score_next_token_to_json',
    );
    const rc = Number(
      await this._core!.ccall(
        input.exportName,
        'number',
        [...input.argTypes, 'string', 'number', 'number'],
        [...input.args, JSON.stringify(candidates), topK, reusePromptPrefix ? 1 : 0],
        { async: true },
      ),
    );

    if (rc < 0) {
      throw new Error(this._coreErrorMessage('Next-token scoring failed', rc));
    }

    const raw = this._core!.ccall('llamadart_webgpu_last_next_token_scores_json', 'string', [], []) || '{}';
    const parsed = JSON.parse(raw);
    return {
      candidates: scoredTokensFrom(parsed?.candidates),
      top: scoredTokensFrom(parsed?.top),
      promptTokens: Number(parsed?.promptTokens) || 0,
    };
  }

  getModelMetadata() {
    let modelMetadata = {};

    try {
      const raw = this._modelBytes > 0
        ? this._core?.ccall('llamadart_webgpu_model_meta_json', 'string', [], [])
        : null;
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === 'object') {
          modelMetadata = parsed;
        }
      }
    } catch (_) {
      // Keep fallback metadata only.
    }

    return {
      ...modelMetadata,
      'llamadart.webgpu.prototype': '1',
      'llamadart.webgpu.backends': this._backendLabels.join(','),
      'llamadart.webgpu.model_bytes': String(this._modelBytes),
      'llamadart.webgpu.n_threads': String(this._threads),
      'llamadart.webgpu.n_threads_batch': String(this._threadsBatch),
      'llamadart.webgpu.n_batch': this._nBatch > 0 ? String(this._nBatch) : '',
      'llamadart.webgpu.n_ubatch': this._nUbatch > 0 ? String(this._nUbatch) : '',
      'llamadart.webgpu.n_seq_max': this._nSeqMax > 0 ? String(this._nSeqMax) : '',
      'llamadart.webgpu.flash_attention': String(this._flashAttention),
      'llamadart.webgpu.cache_type_k': String(this._cacheTypeK),
      'llamadart.webgpu.cache_type_v': String(this._cacheTypeV),
      'llamadart.webgpu.kv_unified':
        this._kvUnified >= 0 ? String(this._kvUnified) : '',
      'llamadart.webgpu.rope_freq_base':
        this._ropeFrequencyBase > 0 ? String(this._ropeFrequencyBase) : '',
      'llamadart.webgpu.rope_freq_scale':
        this._ropeFrequencyScale > 0 ? String(this._ropeFrequencyScale) : '',
      'llamadart.webgpu.split_mode':
        this._splitMode >= 0 ? String(this._splitMode) : '',
      'llamadart.webgpu.main_gpu':
        this._mainGpu >= 0 ? String(this._mainGpu) : '',
      'llamadart.webgpu.thread_pool_size':
        Number.isFinite(this._threadPoolSizeHint) && this._threadPoolSizeHint! > 0
          ? String(this._threadPoolSizeHint)
          : '',
      'llamadart.webgpu.n_gpu_layers': String(this._effectiveGpuLayers),
      'llamadart.webgpu.core_variant': this._coreVariant,
      'llamadart.webgpu.model_source': this._modelSource,
      'llamadart.webgpu.model_cache_state': this._modelCacheState,
      'llamadart.webgpu.model_cache_name': this._modelCacheName,
      'llamadart.webgpu.runtime_notes': this._runtimeNotes.join(';'),
      ...projectorMetadata(!!this._mmProjPath, this._mmSupportsVision, this._mmSupportsAudio),
    };
  }

  _readNativeContextSize(core: LlamaCoreModule) {
    try {
      const nctx = Number(core.ccall('llamadart_webgpu_get_context_size', 'number', [], []));
      if (Number.isFinite(nctx) && nctx >= 0) return nctx;
    } catch (_) {
      // A custom core may lack this export.
    }
    return null;
  }

  _publishCoreUnloaded(core: LlamaCoreModule) {
    publishSharedCoreUnloaded(core, {
      'llamadart.webgpu.prototype': '1',
      'llamadart.webgpu.core_variant': this._coreVariant,
      'llamadart.webgpu.runtime_notes': this._runtimeNotes.join(';'),
    });
  }

  _publishFailedNativeLoad(core: LlamaCoreModule, rc: number) {
    // -2 can mean either a refusal before free_runtime or a failed GGUF load.
    if (rc !== 0 && readSharedCoreState(core)?.loaded && this._readNativeContextSize(core) === 0) {
      this._publishCoreUnloaded(core);
    }
  }

  async _discardNativeModel(core: LlamaCoreModule) {
    const rc = Number(await core.ccall('llamadart_webgpu_free_model', 'number', [], [], { async: true }));
    if (rc === 0) this._publishCoreUnloaded(core);
  }

  async _shutdownNativeCore(core: LlamaCoreModule) {
    await core.ccall('llamadart_webgpu_shutdown', null, [], [], { async: true });
    this._publishCoreUnloaded(core);
  }

  getContextSize() {
    if (!this._core) return 0;
    return this._readNativeContextSize(this._core) ?? (this._modelBytes > 0 ? this._nCtx : 0);
  }

  isGpuActive() {
    return this._modelBytes > 0 && this._gpuActive;
  }

  getBackendName() {
    if (this._modelBytes <= 0 || this._nGpuLayers === 0) {
      return 'WASM (Prototype bridge)';
    }

    if (this._backendLabels.length > 0) {
      return this._backendLabels.join(', ');
    }
    return this._gpuActive
      ? 'WebGPU (Prototype bridge)'
      : 'WASM (Prototype bridge)';
  }

  setLogLevel(level: string | number) {
    if (Number.isFinite(level)) {
      this._logLevel = Math.max(0, Math.min(4, Math.trunc(level as number)));
    }
    this._applyCoreLogLevel();
  }

  cancel() {
    this._abortRequested = true;

    this._abortRemoteFetchProbes();

    if (this._activeTransferAbortController) {
      try {
        this._activeTransferAbortController.abort();
      } catch (_) {
        // ignore best-effort transfer abort failures
      }
      this._activeTransferAbortController = null;
    }

    try {
      this._core?.ccall('llamadart_webgpu_request_cancel', null, [], []);
    } catch (_) {
      // ignore best-effort cancel failures
    }
  }

  _abortRemoteFetchProbes() {
    const controller = this._remoteFetchProbeAbortController;
    this._remoteFetchProbeAbortController = null;
    try {
      controller?.abort();
    } catch (_) {
      // ignore best-effort probe abort failures
    }
  }

  async dispose() {
    this._abortRemoteFetchProbes();
    this._forgetCallerSources();
    this._corePreflight = null;
    this._pthreadStartGeneration += 1;
    for (const start of this._pendingPthreadStarts) start.settle(false);
    this._pendingPthreadStarts.clear();
    for (const wake of this._coreInitAbandonWaiters) wake();

    if (this._textToSpeechActive && this._textToSpeechDone) {
      this.cancel();
      await this._textToSpeechDone;
    }

    if (this._activeTransferAbortController) {
      try {
        this._activeTransferAbortController.abort();
      } catch (_) {
        // ignore best-effort transfer abort failures
      }
      this._activeTransferAbortController = null;
    }

    const core = this._core;
    if (core) {
      let cleanupFailed = false;
      try {
        for (const mountId of this._activeJsStagingMounts.values()) {
          this._releaseJsStagingMountChunks(core, mountId);
        }
        this._clearPendingMedia();
        const mmprojPath = this._mmProjPath;
        const mmprojFreeRc = Number(
          core.ccall('llamadart_webgpu_mmproj_free', 'number', [], []),
        );
        if (mmprojFreeRc !== 0) {
          this._emitLogger(
            'warn',
            this._coreErrorMessage('Failed to unload multimodal projector during dispose', mmprojFreeRc),
          );
        }
        await this._shutdownNativeCore(core);
        if (!this._mmProjUsesJsStaging) {
          this._deleteFsFile(mmprojPath);
        }
      } catch (error) {
        cleanupFailed = true;
        throw error;
      } finally {
        // A coreModuleFactory core belongs to the application and may serve another bridge.
        if (this._ownsCore) {
          this._core = null;
          try {
            releaseCore(core);
          } catch (error) {
            if (!cleanupFailed) throw error;
          }
        }
      }
    }
    this._modelPath = null;
    this._modelPaths = [];
    this._modelBytes = 0;
    this._gpuActive = false;
    this._modelSource = 'network';
    this._modelCacheState = 'disabled';
    this._loadedModelUrl = null;
    this._loadedCallerSource = null;
    this._mmProjPath = null;
    this._mmProjSourceUrl = null;
    this._mmProjSourceOptions = undefined;
    this._mmSupportsVision = false;
    this._mmSupportsAudio = false;
    this._loraAdaptersLoaded = false;
    this._abortRequested = false;
    this._textToSpeechActive = false;
    this._textToSpeechDone = null;
    this._resolveTextToSpeechDone = null;
    this._activeTransferAbortController = null;
    this._suppressedWarmupWarningCount = 0;
    this._didReportWarmupWarningSuppression = false;
  }

  async applyChatTemplate(
    messages: Array<Record<string, unknown>>,
    addAssistant = true,
    _customTemplate: string | null = null,
  ) {
    return buildPromptFromMessages(messages, addAssistant);
  }
}
