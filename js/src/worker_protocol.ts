// State and error shapes shared by the worker host and the bridge facade.

import type { BridgeConfig } from './default_assets.ts';
import type {
  DecisionErrorCode,
  EmbeddingErrorCode,
  RerankingErrorCode,
  RerankingInputSize,
  LlamaWebGpuBridge,
  LlamaWebGpuBridgeConfig,
  ModelMetadata,
  ModelStagingErrorCode,
  TokenLogprobs,
} from './llama_webgpu_bridge.d.ts';
import type { BlobWorkerBlockReason } from './internal/worker_start.ts';
import type { CoreAssetErrorPayload } from './internal/core_preflight.ts';

export const INTERNAL_WORKER_START = Symbol('llamadart.workerStart');

export interface WorkerBridgeConfig extends BridgeConfig {
  [INTERNAL_WORKER_START]?: unknown;
}

// Model state a worker reports so the facade can answer synchronous getters.
export interface BridgeStateSnapshot {
  metadata: ModelMetadata | null;
  contextSize: number;
  gpuActive: boolean;
  backendName: string;
  supportsVision: boolean;
  supportsAudio: boolean;
  hasMultimodalProjector: boolean;
  hasDraftModel?: boolean;
}

// A message from the worker host: a result, an error, or a progress, token or usage event.
export interface WorkerResponse {
  type: string;
  supportsIncrementalAudio?: boolean;
  supportsTokenLogprobs?: boolean;
  supportsJsBackedModelStaging?: boolean;
  supportsCorePreflight?: boolean;
  supportsCallerModelSource?: boolean;
  supportsCallerModelSourceListsAndCompanions?: boolean;
  supportsRemoteFetchAbort?: boolean;
  // `core-capabilities`: whether the core the worker loaded can cancel a fetch-backed load.
  remoteFetchAbort?: boolean;
  id?: number;
  // `remote-fetch-cancel`: the cancel handle of the fetch-backed load of call `id`.
  handle?: unknown;
  operationId?: unknown;
  value?: unknown;
  state?: BridgeStateSnapshot;
  message?: string;
  embeddingErrorCode?: EmbeddingErrorCode;
  rerankingErrorCode?: RerankingErrorCode;
  rerankingInputSize?: RerankingInputSize;
  decisionErrorCode?: DecisionErrorCode;
  modelStagingErrorCode?: ModelStagingErrorCode;
  coreAssetError?: CoreAssetErrorPayload;
  bridgeVersion?: string;
  methods?: string[];
  unsupportedMethod?: string;
  errorCode?: 'CROSS_ORIGIN_ISOLATION_REQUIRED' | 'SINGLE_THREAD_CORE_UNSUPPORTED' | 'MODEL_TRANSFER_LENGTH_ERROR'
    | 'MODEL_UNLOADED_AFTER_CORE_ABORT' | 'BLOB_WORKER_BLOCKED' | 'CORE_INPUT_TOO_LARGE'
    | 'WORKER_METHOD_UNSUPPORTED';
  blobWorkerBlockReason?: BlobWorkerBlockReason;
  event?: string;
  payload?: unknown;
}

export type WorkerEventHandler = (message: WorkerResponse) => void;

export interface WorkerTokenLogprobsPayload {
  entries: TokenLogprobs[];
}

// A message to the worker host: `init` with the bridge config, or a `call`
// of a bridge method by name. Its fields come from another thread, so the
// host validates them rather than trusting these types.
export interface WorkerRequest {
  type?: string;
  id?: number;
  config?: LlamaWebGpuBridgeConfig & { workerStart?: unknown };
  workerStart?: unknown;
  coreWorkerUrls?: string[];
  // `init`: the facade holds the cancel handle and acknowledges it (`remote-fetch-ack`) before the worker blocks.
  supportsRemoteFetchAbort?: boolean;
  method?: unknown;
  args?: unknown;
  // The facade operation that made the call; on a `cancel`, the one it targets.
  operationId?: unknown;
}

// A failed worker request: the worker's state at the failure, or a flag that
// marks the worker itself as crashed or stalled.
export interface WorkerRequestError extends Error {
  state?: BridgeStateSnapshot;
  llamadartWorkerCrash?: boolean;
  llamadartWorkerTimeout?: boolean;
  // The worker reported that its core aborted; the facade already replaced it.
  llamadartCoreRetired?: boolean;
}

type BridgeStateSource = Pick<
  LlamaWebGpuBridge,
  | 'getModelMetadata'
  | 'getContextSize'
  | 'isGpuActive'
  | 'getBackendName'
  | 'supportsVision'
  | 'supportsAudio'
> & { _loadedMmProjUrl: string | null };

export function serializeWorkerError(error: unknown): string {
  if (!error) {
    return 'Unknown worker error';
  }

  if (typeof error === 'string') {
    return error;
  }

  if (typeof (error as Partial<Error>).message === 'string' && (error as Error).message.length > 0) {
    return (error as Error).message;
  }

  try {
    return JSON.stringify(error);
  } catch (_) {
    return String(error);
  }
}

// Whether `_callWorker` marked this error as the reply of a worker whose core aborted.
export function isCoreRetiredError(error: unknown): boolean {
  return !!error && typeof error === 'object'
    && (error as WorkerRequestError).llamadartCoreRetired === true;
}

export const WORKER_METHOD_UNSUPPORTED = 'WORKER_METHOD_UNSUPPORTED';

const LEGACY_MISSING_METHOD_RE =
  /^([$A-Za-z_][$\w]*\[[$A-Za-z_][$\w]*\]) is not a function(?:\. \(In '\1\([^']*\)', '\1' is undefined\))?$/;

export function workerMethodUnsupportedError(
  method: string,
  workerVersion?: string,
  detail?: string,
): Error & { code: typeof WORKER_METHOD_UNSUPPORTED; unsupportedMethod: string } {
  const message = detail || (workerVersion
    ? `Worker version ${workerVersion} lacks method ${method}. Bridge and worker scripts must come from the same release.`
    : `The worker lacks method ${method}. Bridge and worker scripts must come from the same release.`);
  return Object.assign(new Error(message), {
    code: WORKER_METHOD_UNSUPPORTED as typeof WORKER_METHOD_UNSUPPORTED,
    unsupportedMethod: method,
  });
}

export function isWorkerMethodUnsupportedError(error: unknown): boolean {
  return !!error && typeof error === 'object'
    && (error as { code?: unknown }).code === WORKER_METHOD_UNSUPPORTED;
}

export function isLegacyMissingWorkerMethodMessage(message: string): boolean {
  return LEGACY_MISSING_METHOD_RE.test(message);
}

export function isLegacyMissingWorkerMethodError(error: unknown): boolean {
  return error instanceof Error
    && !(error as { code?: unknown }).code
    && (error as WorkerRequestError).llamadartWorkerCrash !== true
    && isLegacyMissingWorkerMethodMessage(error.message);
}

export const bridgeWorkerModeParam = '__llamadartBridgeWorker';

// The snapshot of a bridge that holds no model.
export function emptyBridgeState(): BridgeStateSnapshot {
  return {
    metadata: {},
    contextSize: 0,
    gpuActive: false,
    backendName: 'WASM (Prototype bridge)',
    supportsVision: false,
    supportsAudio: false,
    hasMultimodalProjector: false,
  };
}

export function snapshotBridgeState(target: BridgeStateSource): BridgeStateSnapshot {
  return {
    metadata: target.getModelMetadata(),
    contextSize: target.getContextSize(),
    gpuActive: target.isGpuActive(),
    backendName: target.getBackendName(),
    supportsVision: target.supportsVision(),
    supportsAudio: target.supportsAudio(),
    hasMultimodalProjector: target._loadedMmProjUrl !== null,
  };
}
