// Worker side of LlamaWebGpuImageBridge: owns the stable-diffusion.cpp core,
// the OPFS model files and the one image context.

import { createAbortError, throwIfAborted } from './internal/abort.ts';
import { importCoreFactory } from './internal/core_loader.ts';
import type { ExternalModelReader } from './internal/external_model_reader.ts';
import { probeImageGenerationCapabilities, storageUnsupportedReasons } from './internal/image_capabilities.ts';
import { ImageGenerationError, unsupportedError } from './internal/image_errors.ts';
import { basenameFromUrl } from './internal/model_source.ts';
import { type ModelStreamReader, tryModelByobReader } from './internal/model_stream_reader.ts';
import { createOpfsModelDownload, openOpfsModel, opfsModelSize, OpfsWriteError } from './internal/opfs_model_store.ts';
import { createPthreadWorkerStart, PTHREAD_WORKER_HOOK } from './internal/worker_start.ts';
import { serializeImageError } from './image_worker_protocol.ts';
import type {
  ImageWorkerInit,
  ImageWorkerMethod,
  ImageWorkerRequest,
  ImageWorkerResponse,
} from './image_worker_protocol.ts';
import type {
  GeneratedImage,
  ImageGenerationProgress,
  ImageModelFiles,
  ImageModelLoadResult,
  ImageModelPrefetchResult,
} from './llama_webgpu_image_bridge.d.ts';

const SD_CORE_API_VERSION = 1;
const MOUNT_PATH = '/sdmodels';
// stable-diffusion.cpp's loader reads 4 KiB at a time; one 16 MiB window cut
// SDXS's load from OPFS from 751 to 552 ms (llamadart#969 Phase 0, E4).
const READ_AHEAD_BYTES = 16 * 1024 * 1024;
const PROGRESS_POLL_MS = 50;
const DOWNLOAD_PROGRESS_MS = 100;
const OPFS_WRITE_RETRIES = 2;
const OPFS_RETRY_BACKOFF_MS = 25;

async function estimateOpfsAvailableBytes(): Promise<number | null> {
  try {
    const { quota, usage } = await navigator.storage.estimate?.() ?? {};
    if (typeof quota !== 'number' || !Number.isFinite(quota) || quota < 0
        || typeof usage !== 'number' || !Number.isFinite(usage) || usage < 0) {
      return null;
    }
    return quota - usage;
  } catch (_) {
    return null;
  }
}

async function hasOpfsWriteQuota(bytes: number): Promise<boolean> {
  const available = await estimateOpfsAvailableBytes();
  return available !== null && available >= bytes;
}

type CcallType = 'number' | 'string' | null;

interface SdCoreModule {
  ccall(name: string, returnType: CcallType, argTypes: CcallType[], args: unknown[], options?: { async?: boolean }): unknown;
  FS: { unlink(path: string): void };
  HEAPU8: Uint8Array;
  _malloc?: (size: number) => number;
  _free?: (ptr: number) => void;
  llamadartJsModelFsBindExternal?: (handle: number, mountId: number, reader: ExternalModelReader) => number;
}

type SdCoreFactory = (options: Record<string | symbol, unknown>) => Promise<SdCoreModule>;
type Post = (message: ImageWorkerResponse, transfer?: Transferable[]) => void;
type Role = keyof ImageModelFiles;

const ROLES: Role[] = ['model', 'vae', 'taesd'];

interface CallContext {
  id: number;
  signal: AbortSignal;
}

// A message handler for one worker. `installImageWorkerHost` connects it to the
// worker's global scope.
export function createImageWorkerHost(post: Post): (message: ImageWorkerRequest) => Promise<void> {
  let config: ImageWorkerInit | null = null;
  let core: SdCoreModule | null = null;
  let coreStarting: Promise<SdCoreModule> | null = null;
  let mountId = 0;
  let loadedPaths: string[] | null = null;
  let coreBusy = false;
  let generation: { id: number; cancelled: boolean } | null = null;
  const controllers = new Map<number, AbortController>();
  const workerStoppingErrors = new WeakSet<object>();

  const log = (level: 'log' | 'warn' | 'error', message: unknown) => {
    post({ type: 'log', level, message: String(message ?? '') });
  };

  const requireSupport = async () => {
    const capabilities = await probeImageGenerationCapabilities(globalThis, { syncAccess: true });
    if (!capabilities.supported) throw unsupportedError(capabilities.unsupportedReasons);
  };

  const requireStorage = () => {
    const reasons = storageUnsupportedReasons(globalThis, true);
    if (reasons.length > 0) throw unsupportedError(reasons);
  };

  const startCore = async (): Promise<SdCoreModule> => {
    const { coreModuleUrl, wasmUrl } = config!;
    const factory = await importCoreFactory(coreModuleUrl) as unknown as SdCoreFactory;
    const pthreadStart = createPthreadWorkerStart();
    const startFailed = (error: unknown) => new ImageGenerationError(
      'MODEL_LOAD_FAILED',
      `The image core could not start: ${serializeImageError(pthreadStart.failure(error)).message}`,
    );
    // A refused pthread start is recorded before it is classified and `failed`
    // rejects only then, so every step below is followed by a `refused()` check.
    const refusal = async () => startFailed(await pthreadStart.failed.catch((error: unknown) => error));
    let adopted = false;
    try {
      let module: SdCoreModule;
      try {
        module = await Promise.race([
          factory({
            [PTHREAD_WORKER_HOOK]: pthreadStart.Worker,
            locateFile: (path: string, prefix: string) => (path.endsWith('.wasm') && wasmUrl ? wasmUrl : `${prefix}${path}`),
            print: (line: unknown) => log('log', line),
            printErr: (line: unknown) => log('warn', line),
          }),
          pthreadStart.failed,
        ]);
      } catch (error) {
        throw startFailed(error);
      }
      if (pthreadStart.refused()) throw await refusal();
      const apiVersion = Number(module.ccall('llamadart_sd_webgpu_api_version', 'number', [], []));
      if (apiVersion !== SD_CORE_API_VERSION || typeof module.llamadartJsModelFsBindExternal !== 'function') {
        throw new ImageGenerationError('MODEL_LOAD_FAILED', `The image core speaks API version ${apiVersion}; this bridge needs ${SD_CORE_API_VERSION}.`);
      }
      let rawCapabilities: unknown;
      let detail = '';
      try {
        // Listing devices suspends the core while ggml-webgpu starts.
        rawCapabilities = await Promise.race([
          Promise.resolve(module.ccall('llamadart_sd_webgpu_capabilities_json', 'string', [], [], { async: true })),
          pthreadStart.failed,
        ]);
        if (!pthreadStart.refused() && (rawCapabilities == null || rawCapabilities === '')) {
          detail = lastError(module);
        }
      } catch (error) {
        if (pthreadStart.refused()) throw await refusal();
        throw startFailed(error);
      }
      if (pthreadStart.refused()) throw await refusal();
      if (detail) throw startFailed(new Error(detail));
      let capabilities: { full_vae_decode?: unknown } | null = null;
      try {
        capabilities = JSON.parse(String(rawCapabilities));
      } catch (_) {
        // A core without a valid capability report needs matching assets.
      }
      if (capabilities?.full_vae_decode !== true) {
        throw new ImageGenerationError('MODEL_LOAD_FAILED', 'The image core does not report full-VAE decode support; update sd_webgpu_core.wasm to match this bridge.');
      }
      const rc = Number(module.ccall('llamadart_webgpu_mount_js_model_fs', 'number', ['string'], [MOUNT_PATH]));
      const id = Number(module.ccall('llamadart_webgpu_js_model_fs_mount_id', 'number', ['string'], [MOUNT_PATH]));
      if (rc !== 0 || !Number.isInteger(id) || id <= 0) {
        throw new ImageGenerationError('MODEL_LOAD_FAILED', `The image model filesystem could not be mounted (rc=${rc}).`);
      }
      // Nothing may await between this check and the return.
      if (pthreadStart.refused()) throw await refusal();
      mountId = id;
      adopted = true;
      return module;
    } catch (error) {
      if (error && typeof error === 'object') workerStoppingErrors.add(error);
      throw error;
    } finally {
      pthreadStart.settle(adopted);
    }
  };

  const ensureCore = async (): Promise<SdCoreModule> => {
    if (core) return core;
    coreStarting ??= startCore().finally(() => { coreStarting = null; });
    core = await coreStarting;
    return core;
  };

  const lastError = (module: SdCoreModule) => String(module.ccall('llamadart_sd_webgpu_last_error', 'string', [], []) || '');
  const callJson = async (
    module: SdCoreModule,
    name: string,
    returnType: 'number' | 'string',
    json: string,
    errorCode: 'MODEL_LOAD_FAILED' | 'GENERATION_FAILED',
  ): Promise<unknown> => {
    const bytes = new TextEncoder().encode(json);
    const size = bytes.length + 1;
    if (size < 64 * 1024) {
      return module.ccall(name, returnType, ['string'], [json], { async: true });
    }
    if (typeof module._malloc !== 'function' || typeof module._free !== 'function' || !module.HEAPU8) {
      if (size > 512 * 1024) {
        throw new ImageGenerationError(errorCode, 'Image request JSON exceeds the 512 KiB stack limit of this core build.');
      }
      return module.ccall(name, returnType, ['string'], [json], { async: true });
    }
    if (size > 0x7fffffff) {
      throw new ImageGenerationError(errorCode, 'Image request JSON exceeds maximum size.');
    }
    const ptr = module._malloc(size);
    if (!ptr) {
      throw new ImageGenerationError(errorCode, `Image core heap allocation failed (${size} bytes).`);
    }
    let trapped = false;
    try {
      const offset = ptr >>> 0;
      module.HEAPU8.set(bytes, offset);
      module.HEAPU8[offset + bytes.length] = 0;
      return await module.ccall(name, returnType, ['number'], [ptr], { async: true });
    } catch (error) {
      trapped = error instanceof WebAssembly.RuntimeError;
      throw error;
    } finally {
      if (!trapped) {
        try {
          module._free(ptr);
        } catch (_) {
          // Best-effort cleanup after a non-trapping call.
        }
      }
    }
  };

  const unlink = (module: SdCoreModule, path: string) => {
    try {
      module.FS.unlink(path);
    } catch (_) {
      // Already gone; the file closed its reader when it was removed.
    }
  };

  // The file owns the reader from here on and closes it when it is unlinked.
  const bind = (module: SdCoreModule, path: string, reader: ExternalModelReader) => {
    const handle = Number(module.ccall(
      'llamadart_webgpu_js_model_fs_open_external', 'number', ['string', 'number', 'number'], [path, reader.size, reader.mode],
    ));
    if (!Number.isInteger(handle) || handle <= 0) {
      reader.close();
      throw new ImageGenerationError('MODEL_LOAD_FAILED', `The image model file ${path} could not be opened (rc=${handle}).`);
    }
    let bound = false;
    try {
      bound = module.llamadartJsModelFsBindExternal!(handle, mountId, reader) === 0;
    } finally {
      module.ccall('llamadart_webgpu_js_model_fs_close_direct', null, ['number'], [handle]);
    }
    if (!bound) {
      reader.close();
      unlink(module, path);
      throw new ImageGenerationError('MODEL_LOAD_FAILED', `The image model file ${path} could not be mounted.`);
    }
  };

  const exclusive = async <T>(run: () => Promise<T>): Promise<T> => {
    if (coreBusy) throw new ImageGenerationError('BUSY', 'Another image model load, generation or unload is running.');
    coreBusy = true;
    try {
      return await run();
    } catch (error) {
      if (error instanceof ImageGenerationError || (error as Error)?.name === 'AbortError') throw error;
      // A trap or abort leaves the core unusable; the facade replaces this worker.
      core = null;
      loadedPaths = null;
      throw new ImageGenerationError('WORKER_FAILED', `The image core failed: ${serializeImageError(error).message}`);
    } finally {
      coreBusy = false;
    }
  };

  const prefetch = async ({ id, signal }: CallContext, url: string): Promise<ImageModelPrefetchResult> => {
    requireStorage();
    const { cacheName } = config!;
    const stored = await opfsModelSize(cacheName, url);
    if (stored !== null) return { url, bytes: stored, downloaded: false };

    let response: Response;
    try {
      response = await fetch(url, { signal });
    } catch (error) {
      throwIfAborted(signal, 'Image model download was cancelled.');
      throw new ImageGenerationError('DOWNLOAD_FAILED', `The image model could not be fetched: ${serializeImageError(error).message}`);
    }
    if (!response.ok || !response.body) {
      void response.body?.cancel().catch(() => {});
      throw new ImageGenerationError('DOWNLOAD_FAILED', `The image model request failed with HTTP ${response.status}.`);
    }
    const encoding = response.headers.get('content-encoding');
    const announced = Number(response.headers.get('content-length'));
    const total = (!encoding || encoding === 'identity') && Number.isSafeInteger(announced) && announced > 0 ? announced : null;

    if (total !== null) {
      const available = await estimateOpfsAvailableBytes();
      if (signal.aborted) {
        void response.body.cancel().catch(() => {});
        throwIfAborted(signal, 'Image model download was cancelled.');
      }
      if (available !== null && available < total) {
        void response.body.cancel().catch(() => {});
        throw new ImageGenerationError(
          'STORAGE_QUOTA_EXCEEDED',
          `OPFS model storage does not have enough space for this image model (needs ${total} bytes, browser estimates ${Math.max(0, Math.floor(available))} bytes available). Free site storage or retry in a regular browser profile if using private browsing.`,
        );
      }
    }

    const download = await createOpfsModelDownload(cacheName, url, signal);
    if (!download) {
      void response.body.cancel().catch(() => {});
      throw new ImageGenerationError('DOWNLOAD_FAILED', 'OPFS could not store the image model; another download of it may be running.');
    }
    let reader: ModelStreamReader | undefined;
    let position = 0;
    let lastProgress = 0;
    const progress = () => post({ type: 'event', id, payload: { url, loaded: position, total } });
    try {
      reader = tryModelByobReader(response.body) ?? response.body.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        let written = 0;
        let retries = 0;
        while (written < value.byteLength) {
          const chunk = value.subarray(written);
          try {
            written += download.writeChunk(chunk, position + written);
            retries = 0;
          } catch (error) {
            if (!(error instanceof OpfsWriteError) || error.reason !== 'wrapped-no-space'
                || retries >= OPFS_WRITE_RETRIES || !await hasOpfsWriteQuota(chunk.byteLength)) throw error;
            retries += 1;
            await new Promise((resolve) => setTimeout(resolve, OPFS_RETRY_BACKOFF_MS * retries));
            throwIfAborted(signal, 'Image model download was cancelled.');
          }
        }
        position += value.byteLength;
        if (performance.now() - lastProgress >= DOWNLOAD_PROGRESS_MS) {
          lastProgress = performance.now();
          progress();
        }
      }
      if (position === 0 || (total !== null && position !== total)) {
        throw new ImageGenerationError('DOWNLOAD_FAILED', `The image model download ended after ${position} of ${total ?? 'unknown'} bytes.`);
      }
      progress();
      const stored = await download.finish(position);
      stored.close();
      if (!download.committed) {
        throw new ImageGenerationError('DOWNLOAD_FAILED', 'OPFS could not record the downloaded image model.');
      }
      return { url, bytes: position, downloaded: true };
    } catch (error) {
      void reader?.cancel().catch(() => {});
      throwIfAborted(signal, 'Image model download was cancelled.');
      if (error instanceof ImageGenerationError) throw error;
      if (error instanceof OpfsWriteError && error.reason !== 'write-failed') {
        throw new ImageGenerationError('STORAGE_QUOTA_EXCEEDED', `The image model download failed: ${error.message}`);
      }
      throw new ImageGenerationError('DOWNLOAD_FAILED', `The image model download failed: ${serializeImageError(error).message}`);
    } finally {
      await download.dispose();
    }
  };

  const size = async (_: CallContext, url: string): Promise<number | null> => {
    requireStorage();
    return opfsModelSize(config!.cacheName, url);
  };

  const readRange = async (_: CallContext, url: string, offset: number, length: number): Promise<Uint8Array> => {
    requireStorage();
    const reader = await openOpfsModel(config!.cacheName, url, true, null);
    if (!reader) throw new ImageGenerationError('MODEL_NOT_PREFETCHED', `${url} is not in OPFS; prefetch it first.`);
    try {
      if (offset + length > reader.size) {
        throw new RangeError(`The range ends at byte ${offset + length}, past the ${reader.size}-byte model.`);
      }
      const bytes = new Uint8Array(length);
      if (length > 0) await reader.read(offset, length, (chunk) => bytes.set(chunk));
      return bytes;
    } finally {
      reader.close();
    }
  };

  const load = ({ signal }: CallContext, files: ImageModelFiles): Promise<ImageModelLoadResult> => exclusive(async () => {
    // Before anything that could fetch the core.
    await requireSupport();
    if (loadedPaths) throw new ImageGenerationError('MODEL_ALREADY_LOADED', 'An image model is loaded; unload it first.');
    const readers = new Map<Role, ExternalModelReader>();
    const paths: string[] = [];
    let module: SdCoreModule | null = null;
    try {
      for (const role of ROLES) {
        const url = files[role];
        if (url === undefined) continue;
        const reader = await openOpfsModel(config!.cacheName, url, true, signal, READ_AHEAD_BYTES);
        if (!reader) throw new ImageGenerationError('MODEL_NOT_PREFETCHED', `${url} is not in OPFS; prefetch it first.`);
        readers.set(role, reader);
      }
      throwIfAborted(signal, 'Image model load was cancelled.');
      module = await ensureCore();
      const request: Record<string, string> = {};
      const sizes: ImageModelLoadResult['files'] = { model: 0 };
      for (const [role, reader] of readers) {
        const path = `${MOUNT_PATH}/${role}-${basenameFromUrl(files[role]).replace(/[^A-Za-z0-9._-]/g, '_')}`;
        readers.delete(role);
        bind(module, path, reader);
        paths.push(path);
        request[`${role}_path`] = path;
        sizes[role] = reader.size;
      }
      throwIfAborted(signal, 'Image model load was cancelled.');
      const started = performance.now();
      const rc = Number(await callJson(module, 'llamadart_sd_webgpu_load', 'number', JSON.stringify(request), 'MODEL_LOAD_FAILED'));
      if (rc !== 0) {
        const detail = lastError(module);
        throwIfAborted(signal, 'Image model load was cancelled.');
        throw new ImageGenerationError('MODEL_LOAD_FAILED', `stable-diffusion.cpp could not load the image model${detail ? `: ${detail}` : ` (rc=${rc})`}.`);
      }
      loadedPaths = paths;
      return { files: sizes, loadMs: performance.now() - started };
    } catch (error) {
      for (const reader of readers.values()) reader.close();
      if (module) for (const path of paths) unlink(module, path);
      throw error;
    }
  });

  const generate = ({ id, signal }: CallContext, requestJson: string): Promise<GeneratedImage> => exclusive(async () => {
    const module = core;
    if (!module || !loadedPaths) throw new ImageGenerationError('NO_MODEL_LOADED', 'Load an image model before generating.');
    throwIfAborted(signal, 'Image generation was cancelled.');
    const current = { id, cancelled: false };
    generation = current;
    let lastProgress = '';
    const reportProgress = () => {
      let text: string;
      try {
        text = String(module.ccall('llamadart_sd_webgpu_progress_json', 'string', [], []) || '');
      } catch (_) {
        return;
      }
      const value = JSON.parse(text || '{}') as { stage?: string; completed?: number; total?: number };
      if (!value.stage) return;
      const payload: ImageGenerationProgress = {
        stage: value.stage, completed: Number(value.completed), total: Number(value.total),
      };
      const key = JSON.stringify(payload);
      if (key === lastProgress) return;
      lastProgress = key;
      post({ type: 'event', id, payload });
    };
    // The event loop runs while the core waits on the GPU, so progress polls
    // and cancel requests land between sampling steps.
    const timer = setInterval(reportProgress, PROGRESS_POLL_MS);
    const started = performance.now();
    let text: string;
    try {
      text = String(await callJson(module, 'llamadart_sd_webgpu_generate', 'string', requestJson, 'GENERATION_FAILED') || '');
    } finally {
      clearInterval(timer);
      generation = null;
    }
    const generationMs = performance.now() - started;
    reportProgress();
    if (current.cancelled) throw createAbortError('Image generation was cancelled.');
    if (!text) {
      const detail = lastError(module);
      throw new ImageGenerationError('GENERATION_FAILED', `Image generation failed${detail ? `: ${detail}` : '.'}`);
    }
    const result = JSON.parse(text) as { width: number; height: number; channels: number; data: number; bytes: number; seed: number };
    return {
      width: result.width,
      height: result.height,
      channels: result.channels,
      pixels: module.HEAPU8.slice(result.data, result.data + result.bytes),
      seed: result.seed,
      generationMs,
    };
  });

  const unload = (): Promise<void> => exclusive(async () => {
    const module = core;
    const paths = loadedPaths;
    if (!module || !paths) return;
    loadedPaths = null;
    await module.ccall('llamadart_sd_webgpu_free', null, [], [], { async: true });
    for (const path of paths) unlink(module, path);
  });

  const cancelGeneration = (id?: number) => {
    if (!generation || (id !== undefined && generation.id !== id) || !core) return;
    generation.cancelled = true;
    core.ccall('llamadart_sd_webgpu_request_cancel', null, [], []);
  };

  const handlers: Record<ImageWorkerMethod, (context: CallContext, ...args: never[]) => Promise<unknown>> = {
    prefetch, size, readRange, load, generate, unload,
  };

  return async (message) => {
    if (message.type === 'init') {
      config = message;
      post({ type: 'ready', fullVaeDecode: true });
      return;
    }
    if (message.type === 'cancelGeneration') {
      cancelGeneration();
      return;
    }
    if (message.type === 'abort') {
      controllers.get(message.id)?.abort();
      cancelGeneration(message.id);
      return;
    }
    if (message.type !== 'call') return;
    const { id, method, args } = message;
    const controller = new AbortController();
    controllers.set(id, controller);
    try {
      if (!config) throw new ImageGenerationError('WORKER_FAILED', 'The image worker was not initialized.');
      const handler = Object.hasOwn(handlers, method) ? handlers[method] : undefined;
      if (!handler) throw new ImageGenerationError('WORKER_FAILED', `Unknown image worker method ${String(method)}.`);
      const value = await handler({ id, signal: controller.signal }, ...(args as never[]));
      const transfer = value && typeof value === 'object' && 'pixels' in value
        ? [(value as GeneratedImage).pixels.buffer]
        : value instanceof Uint8Array ? [value.buffer] : [];
      post({ type: 'result', id, value }, transfer as Transferable[]);
    } catch (error) {
      const stopWorker = !!error && typeof error === 'object' && workerStoppingErrors.has(error);
      post({ type: 'error', id, error: serializeImageError(error), ...(stopWorker ? { stopWorker: true } : {}) });
    } finally {
      controllers.delete(id);
    }
  };
}

const hostInstalled = Symbol.for('llamadart.imageWorkerHostInstalled');

export function installImageWorkerHost(): void {
  const scope = self as typeof self & { [hostInstalled]?: true };
  if (typeof scope?.postMessage !== 'function') {
    throw new Error('The image worker host can only run inside a worker.');
  }
  if (scope[hostInstalled]) return;
  scope[hostInstalled] = true;
  const handle = createImageWorkerHost((message, transfer = []) => scope.postMessage(message, transfer));
  scope.addEventListener('message', (event: MessageEvent<ImageWorkerRequest>) => {
    void handle(event.data);
  });
}
