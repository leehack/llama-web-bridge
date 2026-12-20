// Public API of the image generation bridge entry (llama_webgpu_image_bridge.js):
// text-to-image with stable-diffusion.cpp on WebGPU, in a dedicated worker.

export type ImageGenerationUnsupportedReason =
  | 'WEBGPU_UNAVAILABLE'
  | 'WEBGPU_ADAPTER_UNAVAILABLE'
  | 'SHADER_F16_UNAVAILABLE'
  | 'CROSS_ORIGIN_ISOLATION_REQUIRED'
  | 'WORKER_UNAVAILABLE'
  | 'OPFS_UNAVAILABLE';

export interface ImageGenerationAdapterInfo {
  shaderF16: boolean;
  isFallbackAdapter: boolean;
  vendor: string;
  architecture: string;
  limits: {
    maxBufferSize: number;
    maxStorageBufferBindingSize: number;
  };
}

export interface ImageGenerationUpstream {
  /** The stable-diffusion-native release whose upstream commit the core builds. */
  stableDiffusionNativeTag: string;
  tag: string;
  commit: string;
  ggmlCommit: string;
}

export interface ImageGenerationCapabilities {
  imageGenerationApiVersion: 1;
  /** Whether the bridge supports full-VAE decoding. Check `supported` for the current page. */
  fullVaeDecode?: boolean;
  /** True only when every requirement holds; `unsupportedReasons` is then empty. */
  supported: boolean;
  unsupportedReasons: ImageGenerationUnsupportedReason[];
  /** The WebGPU adapter of the calling context, or null when none was granted. */
  adapter: ImageGenerationAdapterInfo | null;
  crossOriginIsolated: boolean;
  worker: boolean;
  opfs: boolean;
  upstream: ImageGenerationUpstream;
}

export type ImageGenerationErrorCode =
  | 'UNSUPPORTED'
  | 'MODEL_NOT_PREFETCHED'
  | 'MODEL_ALREADY_LOADED'
  | 'NO_MODEL_LOADED'
  | 'MODEL_LOAD_FAILED'
  | 'GENERATION_FAILED'
  | 'DOWNLOAD_FAILED'
  | 'STORAGE_QUOTA_EXCEEDED'
  | 'BUSY'
  | 'WORKER_FAILED'
  | 'DISPOSED';

export declare class ImageGenerationError extends Error {
  readonly code: ImageGenerationErrorCode;
  /** Set when `code` is `UNSUPPORTED`. */
  readonly unsupportedReasons: ImageGenerationUnsupportedReason[];
  constructor(code: ImageGenerationErrorCode, message: string, unsupportedReasons?: ImageGenerationUnsupportedReason[]);
}

export interface LlamaWebGpuImageBridgeConfig {
  /** Directory holding the image worker and `sd_webgpu_core.{js,wasm}`; defaults to this module's directory. */
  assetBaseUrl?: string;
  workerUrl?: string;
  coreModuleUrl?: string;
  wasmUrl?: string;
  /** OPFS namespace for image model files. */
  cacheName?: string;
  /** Receives core log lines; they are dropped without one. */
  logger?: (level: 'log' | 'warn' | 'error', message: string) => void;
}

export interface ImageModelDownloadProgress {
  url: string;
  loaded: number;
  /** Bytes the server announced, or null without a usable Content-Length. */
  total: number | null;
}

export interface ImageModelPrefetchOptions {
  signal?: AbortSignal;
  progressCallback?: (progress: ImageModelDownloadProgress) => void;
}

export interface ImageModelPrefetchResult {
  url: string;
  bytes: number;
  /** False when the file was already in OPFS. */
  downloaded: boolean;
}

export interface ImageModelFiles {
  /** URL of the checkpoint (GGUF or safetensors), prefetched into OPFS. */
  model: string;
  vae?: string;
  /** A tiny autoencoder for decoding. */
  taesd?: string;
}

export interface ImageModelLoadOptions {
  files: ImageModelFiles;
  /**
   * Aborting rejects with an `AbortError` until the core starts loading the
   * model. The core cannot be interrupted, so a later abort is ignored and the
   * load still resolves.
   */
  signal?: AbortSignal;
}

export interface ImageModelLoadResult {
  /** Size in bytes of each mounted file. */
  files: { model: number; vae?: number; taesd?: number };
  loadMs: number;
}

export interface ImageGenerationRequest {
  prompt: string;
  negativePrompt?: string;
  width?: number;
  height?: number;
  seed?: number;
  steps?: number;
  cfgScale?: number;
  sampleMethod?: string;
  scheduler?: string;
}

export interface ImageGenerationProgress {
  /** stable-diffusion.cpp's stage name, such as `conditioning`, `sampling` or `vae_decode`. */
  stage: string;
  completed: number;
  total: number;
}

export interface ImageGenerationOptions {
  /** Aborting cancels the generation between sampling steps, including before it starts. */
  signal?: AbortSignal;
  onProgress?: (progress: ImageGenerationProgress) => void;
}

export interface GeneratedImage {
  width: number;
  height: number;
  channels: number;
  /** Row-major pixels, `channels` bytes each. */
  pixels: Uint8Array;
  seed: number;
  generationMs: number;
}

export declare class LlamaWebGpuImageBridge {
  static readonly imageGenerationApiVersion: 1;
  /** Full-VAE decode support can be checked before starting the worker or fetching the core. */
  static readonly supportsFullVaeDecode: true;
  constructor(config?: LlamaWebGpuImageBridgeConfig);
  /** Probes the calling context. Never starts the worker or fetches the core. */
  getImageGenerationCapabilities(): Promise<ImageGenerationCapabilities>;
  /** Downloads a model file into OPFS, or reports the stored copy. */
  prefetchImageModel(url: string, options?: ImageModelPrefetchOptions): Promise<ImageModelPrefetchResult>;
  /** Size of the OPFS copy of a model file, or null when it is not stored. */
  imageModelSize(url: string): Promise<number | null>;
  /** Reads at most 16 MiB from the OPFS copy of a model file. */
  readImageModelRange(url: string, offset: number, length: number): Promise<Uint8Array>;
  /** Mounts prefetched files and loads them. SD-Turbo can use the checkpoint's full VAE or a separate TAESD file. */
  loadImageModel(options: ImageModelLoadOptions): Promise<ImageModelLoadResult>;
  generateImage(request: ImageGenerationRequest, options?: ImageGenerationOptions): Promise<GeneratedImage>;
  /**
   * Cancels the running generation between sampling steps; it rejects with an
   * `AbortError`. A no-op when none is running in the worker yet, including
   * right after `generateImage()` returns its promise; use `signal` for that.
   */
  cancelImageGeneration(): void;
  /** Rejects with code `DISPOSED` after `dispose()`. */
  unloadImageModel(): Promise<void>;
  /** Terminates the worker. Pending calls and later calls reject with code `DISPOSED`. */
  dispose(): Promise<void>;
}
