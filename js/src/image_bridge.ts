// LlamaWebGpuImageBridge: the page-side facade of the image generation worker.

import { createAbortError, throwIfAborted } from './internal/abort.ts';
import { probeImageGenerationCapabilities, storageUnsupportedReasons } from './internal/image_capabilities.ts';
import { ImageGenerationError, unsupportedError } from './internal/image_errors.ts';
import { normalizeAbsoluteUrl } from './internal/model_source.ts';
import { resolveImageAssets } from './image_assets.ts';
import type { ImageAssetUrls } from './image_assets.ts';
import { deserializeImageError, MAX_IMAGE_MODEL_RANGE_BYTES } from './image_worker_protocol.ts';
import type { ImageWorkerMethod, ImageWorkerRequest, ImageWorkerResponse } from './image_worker_protocol.ts';
import type {
  GeneratedImage,
  ImageGenerationCapabilities,
  ImageGenerationOptions,
  ImageGenerationProgress,
  ImageGenerationRequest,
  ImageModelDownloadProgress,
  ImageModelFiles,
  ImageModelLoadOptions,
  ImageModelLoadResult,
  ImageModelPrefetchOptions,
  ImageModelPrefetchResult,
  LlamaWebGpuImageBridgeConfig,
} from './llama_webgpu_image_bridge.d.ts';
import { keepPublicName } from './internal/public_name.ts';

const DEFAULT_IMAGE_CACHE_NAME = 'llamadart-webgpu-image-model-cache-v1';

interface PendingCall {
  resolve: (value: unknown) => void;
  reject: (error: unknown) => void;
  onEvent?: (payload: unknown) => void;
  cleanup: () => void;
}

interface CallOptions {
  signal?: AbortSignal;
  onEvent?: (payload: unknown) => void;
}

function requireUrl(value: unknown, name: string): string {
  if (typeof value !== 'string' || value.trim().length === 0) throw new TypeError(`${name} must be a non-empty URL string.`);
  return normalizeAbsoluteUrl(value.trim());
}

function modelFiles(files: unknown): ImageModelFiles {
  if (!files || typeof files !== 'object') throw new TypeError('loadImageModel needs options.files with a model URL.');
  const { model, vae, taesd } = files as Record<string, unknown>;
  return {
    model: requireUrl(model, 'files.model'),
    ...(vae === undefined ? {} : { vae: requireUrl(vae, 'files.vae') }),
    ...(taesd === undefined ? {} : { taesd: requireUrl(taesd, 'files.taesd') }),
  };
}

// The core's JSON request (src/sd/sd_webgpu_core.cpp).
function coreRequest(request: ImageGenerationRequest): string {
  if (!request || typeof request !== 'object') throw new TypeError('generateImage needs a request object.');
  if (typeof request.prompt !== 'string') throw new TypeError('request.prompt must be a string.');
  const out: Record<string, unknown> = { prompt: request.prompt };
  const text = (key: keyof ImageGenerationRequest, name: string) => {
    const value = request[key];
    if (value === undefined) return;
    if (typeof value !== 'string') throw new TypeError(`request.${key} must be a string.`);
    out[name] = value;
  };
  const integer = (key: keyof ImageGenerationRequest, name: string, min: number) => {
    const value = request[key];
    if (value === undefined) return;
    if (!Number.isSafeInteger(value) || (value as number) < min) {
      throw new RangeError(`request.${key} must be an integer of at least ${min}.`);
    }
    out[name] = value;
  };
  text('negativePrompt', 'negative_prompt');
  integer('width', 'width', 1);
  integer('height', 'height', 1);
  integer('seed', 'seed', Number.MIN_SAFE_INTEGER);
  integer('steps', 'steps', 1);
  if (request.cfgScale !== undefined) {
    if (typeof request.cfgScale !== 'number' || !Number.isFinite(request.cfgScale)) {
      throw new RangeError('request.cfgScale must be a finite number.');
    }
    out.cfg_scale = request.cfgScale;
  }
  text('sampleMethod', 'sample_method');
  text('scheduler', 'scheduler');
  return JSON.stringify(out);
}

export class LlamaWebGpuImageBridge {
  static readonly imageGenerationApiVersion = 1 as const;
  static readonly supportsFullVaeDecode = true as const;

  declare _assets: ImageAssetUrls;
  declare _cacheName: string;
  declare _logger: LlamaWebGpuImageBridgeConfig['logger'] | undefined;
  declare _worker: Worker | null;
  declare _workerBlobUrl: string | null;
  declare _ready: Promise<void> | null;
  declare _rejectReady: ((error: Error) => void) | null;
  declare _pending: Map<number, PendingCall>;
  declare _nextId: number;
  declare _disposed: boolean;

  constructor(config: LlamaWebGpuImageBridgeConfig = {}) {
    const options = config && typeof config === 'object' ? config : {};
    this._assets = resolveImageAssets(options);
    this._cacheName = typeof options.cacheName === 'string' && options.cacheName.trim()
      ? options.cacheName.trim()
      : DEFAULT_IMAGE_CACHE_NAME;
    this._logger = typeof options.logger === 'function' ? options.logger : undefined;
    this._worker = null;
    this._workerBlobUrl = null;
    this._ready = null;
    this._rejectReady = null;
    this._pending = new Map();
    this._nextId = 1;
    this._disposed = false;
  }

  async getImageGenerationCapabilities(): Promise<ImageGenerationCapabilities> {
    return probeImageGenerationCapabilities(globalThis);
  }

  async prefetchImageModel(url: string, options: ImageModelPrefetchOptions = {}): Promise<ImageModelPrefetchResult> {
    const modelUrl = requireUrl(url, 'url');
    this._requireStorage();
    const progressCallback = typeof options.progressCallback === 'function' ? options.progressCallback : undefined;
    return await this._call('prefetch', [modelUrl], {
      signal: options.signal,
      onEvent: progressCallback && ((payload) => progressCallback(payload as ImageModelDownloadProgress)),
    }) as ImageModelPrefetchResult;
  }

  async imageModelSize(url: string): Promise<number | null> {
    const modelUrl = requireUrl(url, 'url');
    this._requireStorage();
    return await this._call('size', [modelUrl]) as number | null;
  }

  async readImageModelRange(url: string, offset: number, length: number): Promise<Uint8Array> {
    const modelUrl = requireUrl(url, 'url');
    if (!Number.isSafeInteger(offset) || offset < 0) throw new RangeError('offset must be a non-negative integer.');
    if (!Number.isSafeInteger(length) || length < 0 || length > MAX_IMAGE_MODEL_RANGE_BYTES) {
      throw new RangeError(`length must be an integer from 0 to ${MAX_IMAGE_MODEL_RANGE_BYTES}.`);
    }
    this._requireStorage();
    return await this._call('readRange', [modelUrl, offset, length]) as Uint8Array;
  }

  async loadImageModel(options: ImageModelLoadOptions): Promise<ImageModelLoadResult> {
    const files = modelFiles(options?.files);
    const capabilities = await this.getImageGenerationCapabilities();
    if (!capabilities.supported) throw unsupportedError(capabilities.unsupportedReasons);
    return await this._call('load', [files], { signal: options.signal }) as ImageModelLoadResult;
  }

  async generateImage(request: ImageGenerationRequest, options: ImageGenerationOptions = {}): Promise<GeneratedImage> {
    const json = coreRequest(request);
    const onProgress = typeof options.onProgress === 'function' ? options.onProgress : undefined;
    this._requireNotDisposed();
    if (!this._worker) throw new ImageGenerationError('NO_MODEL_LOADED', 'Load an image model before generating.');
    return await this._call('generate', [json], {
      signal: options.signal,
      onEvent: onProgress && ((payload) => onProgress(payload as ImageGenerationProgress)),
    }) as GeneratedImage;
  }

  cancelImageGeneration(): void {
    this._post({ type: 'cancelGeneration' });
  }

  async unloadImageModel(): Promise<void> {
    this._requireNotDisposed();
    if (!this._worker) return;
    await this._call('unload', []);
  }

  async dispose(): Promise<void> {
    if (this._disposed) return;
    this._disposed = true;
    this._stopWorker(new ImageGenerationError('DISPOSED', 'The image bridge was disposed.'));
  }

  _requireNotDisposed() {
    if (this._disposed) throw new ImageGenerationError('DISPOSED', 'The image bridge was disposed.');
  }

  _requireStorage() {
    const reasons = storageUnsupportedReasons(globalThis, false);
    if (reasons.length > 0) throw unsupportedError(reasons);
  }

  _post(message: ImageWorkerRequest) {
    this._worker?.postMessage(message);
  }

  _startWorker(): Promise<void> {
    if (this._ready) return this._ready;
    const { workerUrl, coreModuleUrl, wasmUrl } = this._assets;
    let worker: Worker;
    try {
      try {
        worker = new Worker(workerUrl, { type: 'module' });
      } catch (_) {
        // A cross-origin worker script must start from a same-origin wrapper.
        this._workerBlobUrl = URL.createObjectURL(new Blob([`import ${JSON.stringify(workerUrl)};\n`], { type: 'text/javascript' }));
        worker = new Worker(this._workerBlobUrl, { type: 'module' });
      }
    } catch (error) {
      return Promise.reject(new ImageGenerationError('WORKER_FAILED', `The image worker could not start: ${String((error as Error)?.message ?? error)}`));
    }
    this._worker = worker;
    const ready = new Promise<void>((resolve, reject) => {
      this._rejectReady = reject;
      worker.onmessage = (event: MessageEvent<ImageWorkerResponse>) => {
        if (this._worker !== worker) return;
        const message = event.data;
        if (message?.type !== 'ready') {
          this._onMessage(message);
          return;
        }
        if (message.fullVaeDecode !== true) {
          this._stopWorker(new ImageGenerationError('WORKER_FAILED', 'The image worker does not report full-VAE decode support; update llama_webgpu_image_bridge_worker.js to match this bridge.'));
          return;
        }
        resolve();
      };
      worker.onerror = (event: ErrorEvent) => {
        if (this._worker !== worker) return;
        event.preventDefault?.();
        const error = new ImageGenerationError('WORKER_FAILED', `The image worker failed: ${event.message || 'script error'}`);
        reject(error);
        this._stopWorker(error);
      };
    });
    this._ready = ready;
    worker.postMessage({ type: 'init', coreModuleUrl, wasmUrl, cacheName: this._cacheName } satisfies ImageWorkerRequest);
    return ready;
  }

  _stopWorker(error: Error) {
    const worker = this._worker;
    this._worker = null;
    this._ready = null;
    // A call still waiting for `ready` is not pending yet; settle it here.
    this._rejectReady?.(error);
    this._rejectReady = null;
    worker?.terminate();
    if (this._workerBlobUrl) URL.revokeObjectURL(this._workerBlobUrl);
    this._workerBlobUrl = null;
    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const call of pending) {
      call.cleanup();
      call.reject(error);
    }
  }

  _onMessage(message: ImageWorkerResponse) {
    if (!message || typeof message !== 'object') return;
    if (message.type === 'log') {
      this._logger?.(message.level, message.message);
      return;
    }
    if (message.type !== 'result' && message.type !== 'error' && message.type !== 'event') return;
    const call = this._pending.get(message.id);
    if (!call) return;
    if (message.type === 'event') {
      try {
        call.onEvent?.(message.payload);
      } catch (_) {
        // A throwing callback must not break the call.
      }
      return;
    }
    this._pending.delete(message.id);
    call.cleanup();
    if (message.type === 'result') {
      call.resolve(message.value);
      return;
    }
    const error = deserializeImageError(message.error);
    call.reject(error);
    // The worker's core failed; the next call starts a fresh worker.
    if (message.error.code === 'WORKER_FAILED') this._stopWorker(error);
    // A core that failed to start keeps its memory until its worker ends.
    else if (message.stopWorker === true) this._stopWorker(new ImageGenerationError('WORKER_FAILED', error.message));
  }

  async _call(method: ImageWorkerMethod, args: unknown[], { signal, onEvent }: CallOptions = {}): Promise<unknown> {
    this._requireNotDisposed();
    throwIfAborted(signal, 'Image bridge call was cancelled.');
    await this._startWorker();
    this._requireNotDisposed();
    const worker = this._worker;
    if (!worker) throw new ImageGenerationError('WORKER_FAILED', 'The image worker stopped.');
    if (signal?.aborted) throw createAbortError('Image bridge call was cancelled.');
    const id = this._nextId++;
    return new Promise((resolve, reject) => {
      // The worker settles an aborted call once the operation has stopped.
      const onAbort = () => this._post({ type: 'abort', id });
      signal?.addEventListener('abort', onAbort, { once: true });
      this._pending.set(id, { resolve, reject, onEvent, cleanup: () => signal?.removeEventListener('abort', onAbort) });
      worker.postMessage({ type: 'call', id, method, args } satisfies ImageWorkerRequest);
    });
  }
}

keepPublicName(LlamaWebGpuImageBridge, 'LlamaWebGpuImageBridge');
