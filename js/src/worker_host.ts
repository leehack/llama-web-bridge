// Worker-side message host that runs a bridge inside a dedicated worker.

import { LlamaWebGpuBridge } from './bridge.ts';
import { resolveCoreAssets } from './default_assets.ts';
import { decisionErrorCodeOf } from './internal/decision.ts';
import { RerankingError } from './internal/reranking.ts';
import { EMBED_BATCH_PROGRESS_OPTION, EmbeddingError } from './internal/embedding.ts';
import { CORE_INPUT_TOO_LARGE, isCoreInputTooLargeError, ModelUnloadedError } from './internal/core_guard.ts';
import { CoreAssetError } from './internal/core_preflight.ts';
import { CrossOriginIsolationError, SingleThreadCoreError } from './internal/isolation.ts';
import { ModelStagingError } from './internal/model_staging.ts';
import { textToSpeechProgressTransfers } from './internal/text_to_speech.ts';
import { BlobWorkerBlockedError } from './internal/worker_start.ts';
import type { EmbedBatchProgressHook } from './internal/embedding.ts';
import { toUint8Array } from './internal/typed_values.ts';
import {
  bridgeWorkerModeParam,
  emptyBridgeState,
  INTERNAL_WORKER_START,
  serializeWorkerError,
  snapshotBridgeState,
  WORKER_METHOD_UNSUPPORTED,
  workerMethodUnsupportedError,
} from './worker_protocol.ts';
import type { WorkerBridgeConfig, WorkerRequest, WorkerTokenLogprobsPayload } from './worker_protocol.ts';
import type {
  CompletionOptions,
  CompletionUsage,
  DecisionHeadOptions,
  DecisionSequence,
  DraftModelLoadOptions,
  EmbedInput,
  EmbedOptions,
  LoadModelOptions,
  LoraAdapterLoadOptions,
  MultimodalProjectorLoadOptions,
  TextToSpeechOptions,
  TokenLogprobs,
} from './llama_webgpu_bridge.d.ts';
import { keepPublicName } from './internal/public_name.ts';

const textDecoder = new TextDecoder();

// The standalone and public bundles can both be loaded in the same worker.
const workerHostInstalled = Symbol.for('llamadart.bridgeWorkerHostInstalled');

export function installBridgeWorkerHost() {
  if (typeof self === 'undefined' || typeof self.postMessage !== 'function') {
    throw new Error('Bridge worker host can only run inside a worker context');
  }

  const scope = self as typeof self & { [workerHostInstalled]?: true };
  if (scope[workerHostInstalled]) return;
  scope[workerHostInstalled] = true;
  let bridge: LlamaWebGpuBridge | null = null;

  const postError = (id: unknown, error: unknown, method: unknown) => {
    let state;
    try {
      state = bridge ? snapshotBridgeState(bridge) : undefined;
      if (state && method === 'loadDraftModel') state.hasDraftModel = bridge?._loadedDraftModel != null;
    } catch (_) {
      state = undefined;
    }

    const message = error instanceof Error
      ? error.message || error.name || 'Worker request failed'
      : serializeWorkerError(error);
    const decisionErrorCode = decisionErrorCodeOf(error);
    self.postMessage({
      type: 'error',
      id,
      message,
      ...(error instanceof EmbeddingError ? { embeddingErrorCode: error.code } : {}),
      ...(error instanceof RerankingError ? {
        rerankingErrorCode: error.code,
        ...(error.index === undefined ? {} : { rerankingInputSize: {
          index: error.index, tokenCount: error.tokenCount, maxInputTokens: error.maxInputTokens,
        } }),
      } : {}),
      ...(error instanceof CrossOriginIsolationError || error instanceof SingleThreadCoreError
        || error instanceof ModelUnloadedError
        ? { errorCode: error.code } : {}),
      ...(error instanceof Error && error.name === 'ModelTransferLengthError'
        ? { errorCode: 'MODEL_TRANSFER_LENGTH_ERROR' } : {}),
      ...(error instanceof ModelStagingError ? { modelStagingErrorCode: error.code } : {}),
      ...(error instanceof CoreAssetError ? {
        coreAssetError: {
          code: error.code, asset: error.asset, url: error.url,
          httpStatus: error.httpStatus, variant: error.variant,
        },
      } : {}),
      ...(isCoreInputTooLargeError(error) ? { errorCode: CORE_INPUT_TOO_LARGE } : {}),
      ...(error instanceof BlobWorkerBlockedError ? { errorCode: error.code, blobWorkerBlockReason: error.reason } : {}),
      ...(decisionErrorCode ? { decisionErrorCode } : {}),
      state,
    });
  };

  // Whether the facade acknowledges cancel handles, and the acks it owes.
  let facadeAcksRemoteFetchHandle = false;
  const remoteFetchAcks = new Map<number, () => void>();

  // Calls running per facade operation id; untagged calls count under `undefined`.
  const callsInFlight = new Map<unknown, number>();
  const isCallInFlight = (operationId: unknown) => (
    operationId === undefined ? callsInFlight.size > 0 : callsInFlight.has(operationId)
  );

  const handleMessage = async (message: WorkerRequest) => {
    const type = message.type;
    const id = message.id ?? 0;

    try {
      if (type === 'init') {
        facadeAcksRemoteFetchHandle = message.supportsRemoteFetchAbort === true;
        const { workerStart: legacyWorkerStart, ...config } = message.config ?? {};
        const workerUrls = Array.isArray(message.coreWorkerUrls)
          ? message.coreWorkerUrls.filter((url) => typeof url === 'string') : [];
        if (scope.location?.href) workerUrls.push(scope.location.href);
        const workerConfig: WorkerBridgeConfig = {
          ...config,
          ...resolveCoreAssets(config, false),
          [INTERNAL_WORKER_START]: message.workerStart ?? legacyWorkerStart,
          _coreWorkerUrls: workerUrls,
          disableWorker: true,
        };
        bridge = new LlamaWebGpuBridge(workerConfig);
        // Posted when the core retires, so it reaches the facade before the
        // reply of the call that hit the abort, whatever that reply carries.
        bridge._onCoreRetired = () => self.postMessage({ type: 'core-retired' });
        bridge._onCoreCaps = (remoteFetchAbort) => self.postMessage({ type: 'core-capabilities', remoteFetchAbort });
        const methods = Object.getOwnPropertyNames(LlamaWebGpuBridge.prototype)
          .filter((name) => name !== 'constructor' && !name.startsWith('_')
            && typeof Object.getOwnPropertyDescriptor(LlamaWebGpuBridge.prototype, name)?.value === 'function')
          .sort();
        self.postMessage({
          type: 'ready',
          ...(LlamaWebGpuBridge.version ? { bridgeVersion: LlamaWebGpuBridge.version } : {}),
          methods,
          supportsIncrementalAudio: true,
          supportsTokenLogprobs: true,
          supportsJsBackedModelStaging: true,
          supportsCorePreflight: true,
          supportsCallerModelSource: true,
          supportsCallerModelSourceListsAndCompanions: true,
          supportsRemoteFetchAbort: true,
        });
        return;
      }

      if (type === 'remote-fetch-ack') {
        remoteFetchAcks.get(id)?.();
        return;
      }

      if (type !== 'call') {
        return;
      }

      if (!bridge) {
        throw new Error('Bridge worker is not initialized');
      }

      const method = String(message.method || '');
      const args: unknown[] = Array.isArray(message.args) ? message.args : [];

      if (method === 'cancel') {
        // Applied only while a call of the named operation runs here: on an idle
        // worker it would only set the runtime's cancel flag, which the next call
        // clears on entry. The facade resends it behind each later call of a
        // cancelled operation.
        if (isCallInFlight(message.operationId)) {
          bridge.cancel();
        }
        self.postMessage({ type: 'result', id, value: undefined });
        return;
      }

      if (method === 'preflightCore') {
        const value = await bridge.preflightCore();
        self.postMessage({ type: 'result', id, value, state: snapshotBridgeState(bridge) });
        return;
      }

      if (method === 'loadModelFromUrl') {
        const url = args[0] as string | string[];
        const options: LoadModelOptions = (args[1] && typeof args[1] === 'object') ? { ...args[1] } : {};
        options.progressCallback = (progress: unknown) => {
          self.postMessage({ type: 'event', id, event: 'progress', payload: progress || {} });
        };
        // The load blocks this worker, so the facade must hold the handle and
        // acknowledge it before the native call starts.
        if (facadeAcksRemoteFetchHandle) {
          options.onRemoteFetchCancelHandle = async (handle) => {
            const acknowledged = new Promise<void>((resolve) => remoteFetchAcks.set(id, resolve));
            try {
              self.postMessage({
                type: 'remote-fetch-cancel', id, operationId: message.operationId, handle,
              });
            } catch (error) {
              // A handle that cannot be cloned leaves the load unarmed.
              remoteFetchAcks.delete(id);
              throw error;
            }
            await acknowledged;
          };
        }

        let value;
        try {
          value = await bridge.loadModelFromUrl(url, options);
        } finally {
          remoteFetchAcks.delete(id);
        }
        self.postMessage({ type: 'result', id, value, state: snapshotBridgeState(bridge) });
        return;
      }

      if (method === 'loadDraftModel') {
        const options: DraftModelLoadOptions = (args[1] && typeof args[1] === 'object') ? { ...args[1] } : {};
        delete options.signal;
        options.progressCallback = (progress: unknown) => {
          self.postMessage({ type: 'event', id, event: 'progress', payload: progress || {} });
        };
        const value = await bridge.loadDraftModel(args[0] as string, options);
        self.postMessage({ type: 'result', id, value });
        return;
      }

      if (method === 'createCompletion') {
        const prompt = args[0] as string;
        const options: CompletionOptions = (args[1] && typeof args[1] === 'object') ? { ...args[1] } : {};
        delete options.signal;
        let usage = null as CompletionUsage | null;
        options.onUsage = (value: CompletionUsage) => {
          usage = value;
        };
        const tokenEventEncoding = typeof options.tokenEventEncoding === 'string'
          ? String(options.tokenEventEncoding || '').toLowerCase()
          : 'bytes';
        const flushMsRaw = Number(options.tokenEventFlushMs);
        const tokenEventFlushMs = Number.isFinite(flushMsRaw) && flushMsRaw >= 0
          ? Math.max(0, Math.min(200, Math.trunc(flushMsRaw)))
          : 0;
        const flushCharsRaw = Number(options.tokenEventFlushChars);
        const tokenEventFlushChars = Number.isFinite(flushCharsRaw) && flushCharsRaw > 0
          ? Math.max(1, Math.min(1024, Math.trunc(flushCharsRaw)))
          : 0;
        const shouldEmitCurrentText = options.emitCurrentTextOnToken === true;

        let pendingPieceText = '';
        let pendingLogprobs: TokenLogprobs[] = [];
        let pendingPieceBytes: Uint8Array[] = [];
        let pendingPieceByteLength = 0;
        let pendingPieceCharLength = 0;
        let pendingPieceCharDecoder = tokenEventFlushChars > 0
          ? new TextDecoder()
          : null;
        let pendingCurrentText = '';
        let flushTimer: ReturnType<typeof setTimeout> | null = null;

        const flushLogprobsPayload = () => {
          if (pendingLogprobs.length > 0) {
            const payload: WorkerTokenLogprobsPayload = { entries: pendingLogprobs };
            self.postMessage({ type: 'event', id, event: 'token-logprobs', payload });
            pendingLogprobs = [];
          }
        };

        const flushTokenTextPayload = () => {
          if (pendingPieceText.length === 0) {
            return;
          }

          flushLogprobsPayload();
          self.postMessage({
            type: 'event',
            id,
            event: 'token',
            payload: {
              pieceText: pendingPieceText,
              currentText: shouldEmitCurrentText ? pendingCurrentText : '',
            },
          });
          pendingPieceText = '';
          pendingCurrentText = '';
        };

        const flushTokenBytePayload = () => {
          if (pendingPieceByteLength === 0) {
            return;
          }

          const piece = new Uint8Array(pendingPieceByteLength);
          let offset = 0;
          for (const chunk of pendingPieceBytes) {
            piece.set(chunk, offset);
            offset += chunk.byteLength;
          }

          flushLogprobsPayload();
          self.postMessage({
            type: 'event',
            id,
            event: 'token',
            payload: {
              piece: Array.from(piece),
              currentText: shouldEmitCurrentText ? pendingCurrentText : '',
            },
          });
          pendingPieceBytes = [];
          pendingPieceByteLength = 0;
          pendingPieceCharLength = 0;
          pendingCurrentText = '';
        };

        const flushTokenPayload = () => {
          flushLogprobsPayload();
          if (tokenEventEncoding === 'text') {
            flushTokenTextPayload();
            return;
          }
          flushTokenBytePayload();
        };

        const scheduleTokenFlush = () => {
          if (tokenEventFlushMs <= 0 || flushTimer != null) {
            return;
          }

          flushTimer = globalThis.setTimeout(() => {
            flushTimer = null;
            flushTokenPayload();
          }, tokenEventFlushMs);
        };

        if (options.topLogprobs != null) {
          options.onTokenLogprobs = (entries) => {
            pendingLogprobs.push(...entries);
            if (tokenEventFlushMs > 0) {
              scheduleTokenFlush();
            } else {
              flushLogprobsPayload();
            }
          };
        }

        options.onToken = (piece: unknown, currentText: unknown) => {
          if (tokenEventEncoding === 'text') {
            const pieceText = typeof piece === 'string'
              ? piece
              : textDecoder.decode(toUint8Array(piece) || new Uint8Array());
            if (pieceText.length === 0) {
              return;
            }

            if (tokenEventFlushMs > 0) {
              pendingPieceText += pieceText;
              if (shouldEmitCurrentText) {
                pendingCurrentText = String(currentText || '');
              }

              if (tokenEventFlushChars > 0 && pendingPieceText.length >= tokenEventFlushChars) {
                if (flushTimer != null) {
                  globalThis.clearTimeout(flushTimer);
                  flushTimer = null;
                }
                flushTokenTextPayload();
                return;
              }

              scheduleTokenFlush();
              return;
            }

            self.postMessage({
              type: 'event',
              id,
              event: 'token',
              payload: {
                pieceText,
                currentText: shouldEmitCurrentText ? String(currentText || '') : '',
              },
            });
            return;
          }

          const normalizedPieceBytes = toUint8Array(piece) || new Uint8Array();
          if (normalizedPieceBytes.byteLength === 0) {
            return;
          }

          if (tokenEventFlushMs > 0) {
            const pieceBytes = Array.isArray(piece)
              ? normalizedPieceBytes
              : Uint8Array.from(normalizedPieceBytes);
            pendingPieceBytes.push(pieceBytes);
            pendingPieceByteLength += pieceBytes.byteLength;
            if (pendingPieceCharDecoder != null) {
              pendingPieceCharLength += pendingPieceCharDecoder.decode(
                pieceBytes,
                { stream: true },
              ).length;
            }
            if (shouldEmitCurrentText) {
              pendingCurrentText = String(currentText || '');
            }

            if (
              tokenEventFlushChars > 0
              && pendingPieceCharLength >= tokenEventFlushChars
            ) {
              if (flushTimer != null) {
                globalThis.clearTimeout(flushTimer);
                flushTimer = null;
              }
              flushTokenBytePayload();
              return;
            }

            scheduleTokenFlush();
            return;
          }

          self.postMessage({
            type: 'event',
            id,
            event: 'token',
            payload: {
              piece: Array.from(normalizedPieceBytes),
              currentText: shouldEmitCurrentText ? String(currentText || '') : '',
            },
          });
        };

        let value;
        try {
          value = await bridge.createCompletion(prompt, options);
        } finally {
          if (flushTimer != null) {
            globalThis.clearTimeout(flushTimer);
            flushTimer = null;
          }
          flushTokenPayload();
        }
        flushTokenTextPayload();
        if (usage != null) {
          self.postMessage({ type: 'event', id, event: 'usage', payload: usage });
        }
        self.postMessage({ type: 'result', id, value, state: snapshotBridgeState(bridge) });
        return;
      }

      if (method === 'loadMultimodalProjector') {
        const value = await bridge.loadMultimodalProjector(
          args[0] as string,
          args[1] as MultimodalProjectorLoadOptions | undefined,
        );
        self.postMessage({ type: 'result', id, value, state: snapshotBridgeState(bridge) });
        return;
      }

      if (method === 'synthesizeSpeech') {
        const options: Partial<TextToSpeechOptions> = (args[0] && typeof args[0] === 'object') ? { ...args[0] } : {};
        delete options.signal;
        options.onProgress = (progress) => {
          const event = { type: 'event', id, event: 'progress', payload: progress || {} };
          const transfers = textToSpeechProgressTransfers(progress);
          if (transfers.length > 0) {
            self.postMessage(event, transfers);
          } else {
            self.postMessage(event);
          }
        };
        const value = await bridge.synthesizeSpeech(options);
        const transfers = value?.pcm?.buffer instanceof ArrayBuffer
          ? [value.pcm.buffer]
          : [];
        self.postMessage(
          { type: 'result', id, value, state: snapshotBridgeState(bridge) },
          transfers,
        );
        return;
      }

      if (method === 'loadDecisionHead') {
        const options: DecisionHeadOptions = (args[1] && typeof args[1] === 'object') ? { ...args[1] } : {};
        options.onProgress = (progress: unknown) => {
          self.postMessage({ type: 'event', id, event: 'progress', payload: progress || {} });
        };
        const value = await bridge.loadDecisionHead(args[0] as string | ArrayBuffer | ArrayBufferView, options);
        self.postMessage({ type: 'result', id, value });
        return;
      }

      if (method === 'loadLoraAdapter') {
        const options: LoraAdapterLoadOptions = (args[1] && typeof args[1] === 'object') ? { ...args[1] } : {};
        delete options.signal;
        options.progressCallback = (progress: unknown) => {
          self.postMessage({ type: 'event', id, event: 'progress', payload: progress || {} });
        };
        const value = await bridge.loadLoraAdapter(args[0] as string | ArrayBuffer | ArrayBufferView, options);
        self.postMessage({ type: 'result', id, value });
        return;
      }

      if (method === 'rerank' || method === 'createRerankingContext') {
        const value = method === 'rerank'
          ? await bridge.rerank(args[0] as string, args[1] as string[], (payload) => {
            self.postMessage({ type: 'event', id, event: 'progress', payload });
          })
          : await bridge.createRerankingContext();
        self.postMessage({ type: 'result', id, value, state: snapshotBridgeState(bridge) });
        return;
      }

      if (method === 'embedBatch') {
        const options: EmbedOptions & Record<string, unknown> = (args[1] && typeof args[1] === 'object') ? { ...args[1] } : {};
        const onProgress: EmbedBatchProgressHook = (progress) => {
          self.postMessage({ type: 'event', id, event: 'progress', payload: progress });
        };
        options[EMBED_BATCH_PROGRESS_OPTION] = onProgress;
        const value = await bridge.embedBatch(args[0] as EmbedInput[], options);
        self.postMessage({ type: 'result', id, value });
        return;
      }

      if (method === 'runDecision') {
        const value = await bridge.runDecision(args[0] as number, args[1] as DecisionSequence[]);
        const transfers: ArrayBuffer[] = [];
        for (const output of Array.isArray(value) ? value : []) {
          for (const values of [output?.logits, output?.actLogits]) {
            const buffer = values?.buffer;
            if (buffer instanceof ArrayBuffer && !transfers.includes(buffer)) {
              transfers.push(buffer);
            }
          }
        }
        self.postMessage({ type: 'result', id, value }, transfers);
        return;
      }

      if (method === 'unloadMultimodalProjector') {
        const value = await bridge.unloadMultimodalProjector();
        self.postMessage({ type: 'result', id, value, state: snapshotBridgeState(bridge) });
        return;
      }

      if (method === 'stateSaveBytes') {
        const value = await bridge.stateSaveBytes(args[0] as number[] | undefined);
        const transfers = value && value.buffer instanceof ArrayBuffer
          ? [value.buffer]
          : [];
        self.postMessage({ type: 'result', id, value }, transfers);
        return;
      }

      if (method === 'stateLoadBytes') {
        const value = await bridge.stateLoadBytes(args[0] as Uint8Array, args[1] as number | undefined);
        self.postMessage({ type: 'result', id, value });
        return;
      }

      if (method === 'dispose') {
        const value = await bridge.dispose();
        self.postMessage({
          type: 'result',
          id,
          value,
          state: emptyBridgeState(),
        });
        return;
      }

      // Any other bridge method, called by name with the caller's arguments.
      const target = !method.startsWith('_') && method !== 'constructor'
        ? (bridge as unknown as Record<string, unknown>)[method]
        : undefined;
      if (typeof target !== 'function') {
        self.postMessage({
          type: 'error',
          id,
          errorCode: WORKER_METHOD_UNSUPPORTED,
          unsupportedMethod: method,
          message: workerMethodUnsupportedError(method, LlamaWebGpuBridge.version).message,
          state: snapshotBridgeState(bridge),
        });
        return;
      }
      const value = await (target as (...callArgs: unknown[]) => unknown).apply(bridge, args || []);
      self.postMessage({ type: 'result', id, value });
    } catch (error) {
      postError(id, error, message.method);
    }
  };

  self.onmessage = async (event: MessageEvent) => {
    const message: WorkerRequest = event.data || {};
    if (message.type !== 'call' || message.method === 'cancel') {
      await handleMessage(message);
      return;
    }

    const operationId = message.operationId;
    callsInFlight.set(operationId, (callsInFlight.get(operationId) ?? 0) + 1);
    try {
      await handleMessage(message);
    } finally {
      const remaining = (callsInFlight.get(operationId) ?? 1) - 1;
      if (remaining > 0) {
        callsInFlight.set(operationId, remaining);
      } else {
        callsInFlight.delete(operationId);
      }
    }
  };
}

export function shouldAutoBootBridgeWorkerHost() {
  if (typeof WorkerGlobalScope === 'undefined' || !(globalThis instanceof WorkerGlobalScope)) {
    return false;
  }

  try {
    const href = String(globalThis.location?.href || '');
    if (!href) {
      return false;
    }
    const url = new URL(href);
    return url.searchParams.get(bridgeWorkerModeParam) === '1';
  } catch (_) {
    return false;
  }
}

export function enableBridgeWorkerHost() {
  installBridgeWorkerHost();
}

keepPublicName(enableBridgeWorkerHost, 'enableBridgeWorkerHost');
