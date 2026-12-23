// Main-thread proxy that forwards bridge calls to a dedicated worker.

import {
  DECISION_WORKER_TIMEOUT_PER_SEQUENCE_MS,
  isDecisionErrorCode,
  withDecisionErrorCode,
} from './internal/decision.ts';
import { createModelTransferLengthError } from './internal/download.ts';
import { RerankingError } from './internal/reranking.ts';
import { EMBEDDING_MEDIA_WORKER_TIMEOUT_MS, EmbeddingError, hasEmbeddingMediaParts } from './internal/embedding.ts';
import {
  CROSS_ORIGIN_ISOLATION_REQUIRED,
  CrossOriginIsolationError,
  SINGLE_THREAD_CORE_UNSUPPORTED,
  SingleThreadCoreError,
} from './internal/isolation.ts';
import {
  CORE_INPUT_TOO_LARGE,
  MODEL_UNLOADED_AFTER_CORE_ABORT,
  ModelUnloadedError,
  coreInputTooLargeError,
} from './internal/core_guard.ts';
import { resolveCoreLoaderUrl } from './internal/core_loader.ts';
import {
  CORE_PREFLIGHT_UNSUPPORTED,
  PREFLIGHT_DIAGNOSTIC_TIMEOUT_MS,
  CoreAssetError,
  createCoreAssetUrlRedactor,
  hasMemory64Candidate,
  isCoreAssetErrorPayload,
  resolveCoreInitTimeoutMs,
} from './internal/core_preflight.ts';
import { normalizeAbsoluteUrl } from './internal/model_source.ts';
import { ModelStagingError, isModelStagingErrorCode, jsBackedStagingMode } from './internal/model_staging.ts';
import { cancelRemoteFetchHandle, isRemoteFetchCancelHandle } from './internal/remote_fetch.ts';
import { TextToSpeechStreamingUnsupportedError } from './internal/text_to_speech.ts';
import type { LlamaWebGpuBridgeConfig, RemoteFetchCancelHandle, TextToSpeechOptions } from './llama_webgpu_bridge.d.ts';
import {
  BLOB_WORKER_BLOCKED, BlobWorkerBlockedError, blobStartBlockReason, isCrossOriginScriptUrl, markBlobStartBlocked, watchBlobWorkerCsp,
} from './internal/worker_start.ts';
import type { WorkerStartMode } from './internal/worker_start.ts';
import {
  bridgeWorkerModeParam,
  isLegacyMissingWorkerMethodMessage,
  WORKER_METHOD_UNSUPPORTED,
  workerMethodUnsupportedError,
} from './worker_protocol.ts';
import type { WorkerEventHandler, WorkerResponse } from './worker_protocol.ts';

// A request waiting for the worker's result.
interface PendingRequest {
  method: string;
  operationId?: unknown;
  hasCallerSource: boolean;
  resolve: (message: WorkerResponse) => void;
  reject: (error: unknown) => void;
  onEvent: WorkerEventHandler;
}

function createBridgeWorkerSource(moduleUrl: string): string {
  return `import * as workerModule from ${JSON.stringify(moduleUrl)};\nif (workerModule && typeof workerModule.enableBridgeWorkerHost === 'function') { workerModule.enableBridgeWorkerHost(); }\n`;
}

function parseWorkerUrl(moduleUrl: unknown): URL | null {
  if (typeof moduleUrl !== 'string' || moduleUrl.length === 0) {
    return null;
  }

  try {
    const base = (typeof window !== 'undefined' && window.location?.href)
      ? window.location.href
      : undefined;
    return new URL(moduleUrl, base);
  } catch (_) {
    return null;
  }
}

function canStartCrossOriginBlobWorker(config: LlamaWebGpuBridgeConfig): boolean {
  const { coreModuleUrl, coreModuleUrlMem64, wasmUrl, wasmUrlMem64, preferMemory64 } = config;
  const usesMemory64 = hasMemory64Candidate(preferMemory64 !== false, coreModuleUrlMem64);

  // A worker import may redirect to a different directory, and a blob
  // worker has no relative fetch base.
  try {
    if ([wasmUrl, usesMemory64 && wasmUrlMem64].some((url) => url && new URL(url).href !== normalizeAbsoluteUrl(url))) {
      return false;
    }
    const loaders = [coreModuleUrl ?? '', ...(usesMemory64 ? [coreModuleUrlMem64] : [])];
    return loaders.every((url) => new URL(url).href === resolveCoreLoaderUrl(url));
  } catch (_) {
    return false;
  }
}

export class BridgeWorkerProxy {
  declare _config: LlamaWebGpuBridgeConfig;
  declare _nextId: number;
  declare _pending: Map<number, PendingRequest>;
  declare _workerBlobUrl: string | null;
  declare _stopCspWatch: (() => boolean) | null;
  declare startMode: WorkerStartMode;
  declare _worker: Worker;
  declare _ready: Promise<void>;
  declare _readyResolve: () => void;
  declare _readyReject: (reason?: unknown) => void;
  declare _readyTimeoutHandle: ReturnType<typeof setTimeout> | null;
  declare _supportsIncrementalAudio: boolean;
  declare _supportsTokenLogprobs: boolean;
  declare _supportsJsBackedModelStaging: boolean;
  declare _supportsCorePreflight: boolean;
  declare _supportsCallerModelSource: boolean;
  declare _supportsCallerModelSourceListsAndCompanions: boolean;
  declare _supportsRemoteFetchAbort: boolean;
  declare _workerVersion: string | undefined;
  declare _supportedMethods: Set<string> | null;
  declare _coreRemoteFetchAbort: boolean | null;
  // Cancel handles of the fetch-backed loads in flight, by call id, and the
  // operations cancelled before their handle arrived.
  declare _remoteFetchHandles: Map<number, { operationId: unknown; handle: RemoteFetchCancelHandle }>;
  declare _remoteFetchCancelled: Set<unknown>;
  // Set once the worker reports that its core aborted. It never clears: the
  // facade replaces this worker.
  declare coreRetired: boolean;

  constructor({ moduleUrl, config }: { moduleUrl: string; config: LlamaWebGpuBridgeConfig }) {
    this._config = config && typeof config === 'object' ? config : {};
    this._nextId = 1;
    this._pending = new Map();
    this._workerBlobUrl = null;
    this._stopCspWatch = null;
    this.startMode = 'direct';
    this._supportsIncrementalAudio = false;
    this._supportsTokenLogprobs = false;
    this._supportsJsBackedModelStaging = false;
    this._supportsCorePreflight = false;
    this._supportsCallerModelSource = false;
    this._supportsCallerModelSourceListsAndCompanions = false;
    this._supportsRemoteFetchAbort = false;
    this._workerVersion = undefined;
    this._supportedMethods = null;
    this._coreRemoteFetchAbort = null;
    this._remoteFetchHandles = new Map();
    this._remoteFetchCancelled = new Set();
    this.coreRetired = false;

    let workerInitError: unknown = null;
    const moduleCandidates = [moduleUrl];
    const entry = parseWorkerUrl(moduleUrl);
    if (entry?.pathname.endsWith('_worker.js')) {
      entry.pathname = entry.pathname.replace(/_worker\.js$/, '.js');
      entry.searchParams.delete(bridgeWorkerModeParam);
      moduleCandidates.push(entry.href);
    }
    const workerUrls = new Set(moduleCandidates);
    const redact = createCoreAssetUrlRedactor();
    for (const url of workerUrls) redact.remember(url);

    for (const [index, candidate] of moduleCandidates.entries()) {
      if (this._worker) {
        break;
      }

      const url = parseWorkerUrl(candidate);
      if (!url) {
        continue;
      }
      const startWithBlob = isCrossOriginScriptUrl(url.href) && canStartCrossOriginBlobWorker(this._config);
      if (!startWithBlob && !url.pathname.endsWith('_worker.js')) url.searchParams.set(bridgeWorkerModeParam, '1');
      const directWorkerUrl = url.href;
      workerUrls.add(directWorkerUrl);
      redact.remember(directWorkerUrl);
      if (startWithBlob) {
        moduleCandidates[index] = directWorkerUrl;
        continue;
      }

      try {
        this._worker = new Worker(directWorkerUrl, { type: 'module' });
      } catch (error) {
        workerInitError = error;
      }
    }

    for (const candidate of moduleCandidates) {
      if (this._worker) {
        break;
      }

      const source = createBridgeWorkerSource(candidate);
      this._workerBlobUrl = URL.createObjectURL(
        new Blob([source], { type: 'text/javascript' }),
      );

      this._stopCspWatch ??= watchBlobWorkerCsp();
      try {
        this._worker = new Worker(this._workerBlobUrl, { type: 'module' });
        this.startMode = 'blob';
      } catch (error) {
        workerInitError = error;
        URL.revokeObjectURL(this._workerBlobUrl);
        this._workerBlobUrl = null;
      }
    }

    if (!this._worker) {
      const error = redact.error(workerInitError || new Error('Failed to initialize bridge worker'));
      if (this._stopCspWatch && error && typeof error === 'object') {
        markBlobStartBlocked(error, blobStartBlockReason(this._endCspWatch(), true));
      }
      throw error;
    }

    this._ready = new Promise((resolve, reject) => {
      this._readyResolve = resolve;
      this._readyReject = reject;
    });
    this._readyTimeoutHandle = null;
    this._armReadyTimeout();

    this._worker.onmessage = (event: MessageEvent) => {
      const message: WorkerResponse = event.data || {};
      const type = message.type;
      if (type === 'ready') {
        this._supportsIncrementalAudio = message.supportsIncrementalAudio === true;
        this._supportsTokenLogprobs = message.supportsTokenLogprobs === true;
        this._supportsJsBackedModelStaging = message.supportsJsBackedModelStaging === true;
        this._supportsCorePreflight = message.supportsCorePreflight === true;
        this._supportsCallerModelSource = message.supportsCallerModelSource === true;
        this._supportsCallerModelSourceListsAndCompanions = message.supportsCallerModelSourceListsAndCompanions === true;
        this._supportsRemoteFetchAbort = message.supportsRemoteFetchAbort === true;
        this._workerVersion = typeof message.bridgeVersion === 'string' && message.bridgeVersion.length > 0
          ? message.bridgeVersion
          : undefined;
        this._supportedMethods = Array.isArray(message.methods)
          ? new Set(message.methods.filter((name): name is string => typeof name === 'string'))
          : null;
        this._clearReadyTimeout();
        this._endCspWatch();
        this._readyResolve?.();
        return;
      }
      if (type === 'core-retired') {
        this.coreRetired = true;
        return;
      }
      if (type === 'core-capabilities') {
        if (typeof message.remoteFetchAbort === 'boolean') this._coreRemoteFetchAbort = message.remoteFetchAbort;
        return;
      }
      if (type === 'remote-fetch-cancel') {
        this._acceptRemoteFetchHandle(message);
        return;
      }

      const id = Number(message.id || 0);
      const pending = this._pending.get(id);
      if (!pending) {
        return;
      }

      if (type === 'event') {
        pending.onEvent?.(message);
        return;
      }

      this._pending.delete(id);
      if (type === 'error') {
        const errorMessage = String(message.message || 'Worker request failed');
        const callerStagingError = pending.hasCallerSource && isModelStagingErrorCode(message.modelStagingErrorCode);
        const workerError: Error & { state?: unknown; llamadartCallerSource?: boolean } = isCoreAssetErrorPayload(message.coreAssetError)
          ? new CoreAssetError(message.coreAssetError.code, errorMessage, message.coreAssetError)
          : message.rerankingErrorCode
          ? new RerankingError(message.rerankingErrorCode, errorMessage, message.rerankingInputSize)
          : message.embeddingErrorCode
          ? new EmbeddingError(message.embeddingErrorCode, errorMessage)
          : ((pending.hasCallerSource || jsBackedStagingMode(this._config) !== 'off')
            && isModelStagingErrorCode(message.modelStagingErrorCode))
            ? new ModelStagingError(message.modelStagingErrorCode, errorMessage)
            : message.errorCode === CROSS_ORIGIN_ISOLATION_REQUIRED
              ? new CrossOriginIsolationError(errorMessage)
              : message.errorCode === SINGLE_THREAD_CORE_UNSUPPORTED
                ? new SingleThreadCoreError(errorMessage)
                : message.errorCode === BLOB_WORKER_BLOCKED
                  ? new BlobWorkerBlockedError(message.blobWorkerBlockReason ?? 'script', errorMessage)
                : message.errorCode === MODEL_UNLOADED_AFTER_CORE_ABORT
                  ? new ModelUnloadedError(errorMessage)
                  : message.errorCode === CORE_INPUT_TOO_LARGE
                  ? coreInputTooLargeError(errorMessage)
                  : message.errorCode === WORKER_METHOD_UNSUPPORTED
                  ? workerMethodUnsupportedError(
                    typeof message.unsupportedMethod === 'string' ? message.unsupportedMethod : pending.method,
                    this._workerVersion,
                    errorMessage,
                  )
                  : message.errorCode === 'MODEL_TRANSFER_LENGTH_ERROR'
                  ? createModelTransferLengthError(errorMessage)
                  : (this._supportedMethods == null
                    && !message.errorCode
                    && !message.embeddingErrorCode
                    && !message.rerankingErrorCode
                    && !message.decisionErrorCode
                    && !message.modelStagingErrorCode
                    && !message.coreAssetError
                    && isLegacyMissingWorkerMethodMessage(errorMessage))
                  ? workerMethodUnsupportedError(pending.method, this._workerVersion)
                  : new Error(errorMessage);
        if (isDecisionErrorCode(message.decisionErrorCode)) {
          withDecisionErrorCode(workerError, message.decisionErrorCode);
        }
        if (message.state && typeof message.state === 'object') {
          workerError.state = message.state;
        }
        if (callerStagingError) workerError.llamadartCallerSource = true;
        pending.reject(workerError);
        return;
      }

      pending.resolve(message);
    };

    this._worker.onerror = (event) => {
      const message = event?.message || 'Bridge worker crashed';
      // The uncaught error's text is arbitrary, so the flag is what marks the
      // worker itself as gone.
      const error: Error & { llamadartWorkerCrash?: boolean } = new Error(redact.text(String(message)));
      error.llamadartWorkerCrash = true;

      this._clearReadyTimeout();
      const stopWatch = this._stopCspWatch;
      if (stopWatch) {
        this._stopCspWatch = null;
        // Keep observing for one task after the routing decision.
        markBlobStartBlocked(error, new Promise((resolve) => {
          globalThis.setTimeout(() => resolve(blobStartBlockReason(stopWatch(), false)), 0);
        }));
      }
      this._readyReject?.(error);

      for (const pending of this._pending.values()) {
        pending.reject(error);
      }
      this._pending.clear();
    };

    this._worker.postMessage({
      type: 'init',
      // Older worker hosts read the start mode from config.
      config: { ...config, workerStart: this.startMode },
      workerStart: this.startMode,
      coreWorkerUrls: [...workerUrls],
      supportsRemoteFetchAbort: true,
    });
  }

  // Out of band, not through the call's event callback: the facade drops the
  // events of a cancelling operation, and that is when the handle matters.
  // The worker blocks in the native load once it gets the ack, so a cancel that
  // arrived first is applied before the ack is posted.
  _acceptRemoteFetchHandle(message: WorkerResponse) {
    const id = Number(message.id || 0);
    try {
      if (isRemoteFetchCancelHandle(message.handle)) {
        const entry = { operationId: message.operationId, handle: message.handle };
        this._remoteFetchHandles.set(id, entry);
        if (this._remoteFetchCancelled.has(entry.operationId)) {
          cancelRemoteFetchHandle(entry.handle);
        }
      }
    } finally {
      this._worker.postMessage({ type: 'remote-fetch-ack', id });
    }
  }

  // Raises the cancel word of the operation's fetch-backed load, or of every load
  // in flight when no operation is named. A load whose handle has not arrived yet
  // is cancelled when it does.
  cancelRemoteFetch(operationId?: unknown) {
    // A marker is only useful while a call of the operation is left to settle it.
    if (operationId !== undefined && this._hasPendingOperation(operationId)) {
      this._remoteFetchCancelled.add(operationId);
    }
    for (const entry of this._remoteFetchHandles.values()) {
      if (operationId === undefined || entry.operationId === operationId) {
        cancelRemoteFetchHandle(entry.handle);
      }
    }
  }

  _hasPendingOperation(operationId: unknown) {
    for (const pending of this._pending.values()) {
      if (pending.operationId === operationId) return true;
    }
    return false;
  }

  _settleRemoteFetch(id: number, operationId: unknown) {
    this._remoteFetchHandles.delete(id);
    if (operationId !== undefined) {
      this._remoteFetchCancelled.delete(operationId);
    }
  }

  async call(
    method: string,
    args: unknown[],
    onEvent?: WorkerEventHandler | null,
    transferList: Transferable[] = [],
    operationMeta: Record<string, unknown> | null = null,
    beforePost?: () => void,
  ): Promise<WorkerResponse> {
    await this._ready;
    if (this._supportedMethods != null && !this._supportedMethods.has(method)) {
      throw workerMethodUnsupportedError(method, this._workerVersion);
    }
    if (method === 'preflightCore' && !this._supportsCorePreflight) {
      throw new CoreAssetError(
        CORE_PREFLIGHT_UNSUPPORTED,
        'The worker did not declare supportsCorePreflight. The bridge and worker scripts must come from the same release.',
        { asset: 'worker' },
      );
    }
    if (
      method === 'synthesizeSpeech'
      && (args[0] as Partial<TextToSpeechOptions> | undefined)?.streamAudio === true
      && !this._supportsIncrementalAudio
    ) {
      throw new TextToSpeechStreamingUnsupportedError();
    }
    const callerSource = method === 'loadModelFromUrl' || method === 'loadMultimodalProjector' || method === 'loadDraftModel'
      ? (args[1] as { callerModelSource?: unknown } | undefined)?.callerModelSource
      : undefined;
    const hasCallerSource = callerSource !== undefined;
    const supportsCallerSource = method === 'loadModelFromUrl' && !Array.isArray(callerSource)
      ? this._supportsCallerModelSource
      : this._supportsCallerModelSourceListsAndCompanions;
    if (hasCallerSource && !supportsCallerSource) {
      throw new ModelStagingError(
        'MODEL_SOURCE_UNSUPPORTED',
        'The worker does not support this caller source. The bridge and worker scripts must come from the same release.',
      );
    }
    if (
      !hasCallerSource
      && (method === 'loadModelFromUrl' || method === 'loadMultimodalProjector')
      && this._config.jsBackedModelStaging === true
      && !this._supportsJsBackedModelStaging
    ) {
      throw new ModelStagingError(
        'MODEL_STAGING_UNSUPPORTED',
        'The worker did not declare supportsJsBackedModelStaging. The bridge and worker scripts must come from the same release.',
      );
    }
    const id = this._nextId++;
    const timeoutMs = this._resolveRequestTimeoutMs(method, args);
    const transfers = Array.isArray(transferList)
      ? transferList.filter((item) => item != null)
      : [];

    beforePost?.();
    return new Promise((resolve, reject) => {
      let timeoutHandle: ReturnType<typeof setTimeout> | null = null;
      const clearTimer = () => {
        if (timeoutHandle != null) {
          globalThis.clearTimeout(timeoutHandle);
          timeoutHandle = null;
        }
      };

      const armTimer = () => {
        clearTimer();
        if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
          return;
        }

        timeoutHandle = globalThis.setTimeout(() => {
          this._pending.delete(id);
          const entry = this._remoteFetchHandles.get(id);
          if (entry) cancelRemoteFetchHandle(entry.handle);
          this._settleRemoteFetch(id, operationMeta?.operationId);
          reject(new Error(`Worker request timeout (${method}, ${timeoutMs}ms)`));
        }, timeoutMs);
      };

      armTimer();
      this._pending.set(id, {
        method,
        operationId: operationMeta?.operationId,
        hasCallerSource,
        resolve: (value: WorkerResponse) => {
          clearTimer();
          this._settleRemoteFetch(id, operationMeta?.operationId);
          resolve(value);
        },
        reject: (error: unknown) => {
          clearTimer();
          this._settleRemoteFetch(id, operationMeta?.operationId);
          reject(error);
        },
        onEvent: (event: WorkerResponse) => {
          armTimer();
          onEvent?.(event);
        },
      });
      const message = { type: 'call', id, method, args };
      if (operationMeta && typeof operationMeta === 'object') {
        Object.assign(message, operationMeta);
      }
      try {
        this._worker.postMessage(message, transfers);
      } catch (error) {
        if (!hasCallerSource || (error as { name?: string } | null)?.name !== 'DataCloneError') throw error;
        clearTimer();
        this._pending.delete(id);
        reject(new ModelStagingError(
          'MODEL_SOURCE_INVALID',
          'The model source cannot be sent to the worker. Pass a Blob, a File or a native FileSystemFileHandle.',
        ));
      }
    });
  }

  _resolveWorkerReadyTimeoutMs() {
    const configured = Number(this._config.workerInitTimeoutMs);
    if (!Number.isFinite(configured) || configured <= 0) {
      return 20000;
    }

    return Math.max(3000, Math.min(120000, Math.trunc(configured)));
  }

  _endCspWatch() {
    const refused = this._stopCspWatch?.() ?? false;
    this._stopCspWatch = null;
    return refused;
  }

  _clearReadyTimeout() {
    if (this._readyTimeoutHandle != null) {
      globalThis.clearTimeout(this._readyTimeoutHandle);
      this._readyTimeoutHandle = null;
    }
  }

  _armReadyTimeout() {
    this._clearReadyTimeout();
    const timeoutMs = this._resolveWorkerReadyTimeoutMs();
    this._readyTimeoutHandle = globalThis.setTimeout(() => {
      this._readyTimeoutHandle = null;
      this._endCspWatch();
      const timeoutError = new Error(`Bridge worker init timeout (${timeoutMs}ms)`);
      this._readyReject?.(timeoutError);
      try {
        this._worker?.terminate();
      } catch (_) {
        // best-effort termination only
      }
    }, timeoutMs);
  }

  _resolveRequestTimeoutMs(method: string, args: unknown[] = []): number {
    const explicitGlobal = Number(this._config.workerRequestTimeoutMs);
    if (method === 'preflightCore') {
      if (Number.isFinite(explicitGlobal) && explicitGlobal > 0) return explicitGlobal;
      const hasMemory64 = hasMemory64Candidate(this._config.preferMemory64 !== false, this._config.coreModuleUrlMem64);
      const candidateCount = hasMemory64 ? 2 : 1;
      const coreInitTimeout = resolveCoreInitTimeoutMs(this._config.coreInitTimeoutMs);
      return Math.max(180_000, candidateCount * coreInitTimeout + PREFLIGHT_DIAGNOSTIC_TIMEOUT_MS + 30_000);
    }

    const clamp = (value: number, fallback: number): number => {
      if (!Number.isFinite(value) || value <= 0) {
        return fallback;
      }
      return Math.max(5000, Math.min(3600000, Math.trunc(value)));
    };

    if (method === 'loadModelFromUrl' || method === 'loadDraftModel') {
      return clamp(Number(this._config.workerModelLoadTimeoutMs), clamp(explicitGlobal, 3 * 60 * 1000));
    }

    if (method === 'loadMultimodalProjector') {
      return clamp(Number(this._config.workerMmprojLoadTimeoutMs), clamp(explicitGlobal, 8 * 60 * 1000));
    }

    if (method === 'createCompletion') {
      return clamp(Number(this._config.workerCompletionTimeoutMs), clamp(explicitGlobal, 6 * 60 * 1000));
    }

    if (method === 'synthesizeSpeech') {
      return clamp(Number(this._config.workerTextToSpeechTimeoutMs), clamp(explicitGlobal, 20 * 60 * 1000));
    }

    if (method === 'loadDecisionHead' || method === 'loadLoraAdapter') {
      // Download progress events re-arm this timer, so it bounds a stall.
      return clamp(explicitGlobal, 10 * 60 * 1000);
    }

    if (method === 'runDecision') {
      // A run reports no progress, so its budget grows with the batch size.
      const sequences = Array.isArray(args?.[1]) ? args[1].length : 0;
      return clamp(explicitGlobal, 10 * 60 * 1000 + sequences * DECISION_WORKER_TIMEOUT_PER_SEQUENCE_MS);
    }

    if (method === 'embed' || method === 'embedBatch') {
      // embedBatch progress re-arms this timer after each input.
      const inputs = method === 'embed' ? [args?.[0]] : (Array.isArray(args?.[0]) ? args[0] : []);
      if (inputs.some(hasEmbeddingMediaParts)) {
        return clamp(explicitGlobal, EMBEDDING_MEDIA_WORKER_TIMEOUT_MS);
      }
    }

    return clamp(explicitGlobal, 120000);
  }

  async dispose() {
    this._clearReadyTimeout();
    this._endCspWatch();
    let didTimeout = false;
    try {
      await Promise.race([
        this.call('dispose', []),
        new Promise((resolve) => {
          globalThis.setTimeout(() => {
            didTimeout = true;
            resolve(null);
          }, 800);
        }),
      ]);
    } catch (_) {
      // best-effort disposal
    }

    if (didTimeout) {
      // Worker became unresponsive; terminate below.
    }

    for (const pending of this._pending.values()) {
      pending.reject(new Error('Bridge worker disposed'));
    }
    this._pending.clear();
    this._remoteFetchHandles.clear();
    this._remoteFetchCancelled.clear();

    this._worker.terminate();
    if (this._workerBlobUrl) {
      URL.revokeObjectURL(this._workerBlobUrl);
      this._workerBlobUrl = null;
    }
  }
}
