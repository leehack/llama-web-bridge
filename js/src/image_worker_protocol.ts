// Messages between LlamaWebGpuImageBridge and its worker host.

import { createAbortError } from './internal/abort.ts';
import { ImageGenerationError } from './internal/image_errors.ts';
import type {
  ImageGenerationErrorCode,
  ImageGenerationUnsupportedReason,
} from './llama_webgpu_image_bridge.d.ts';

// Every method the worker host answers; the facade calls no other.
export const IMAGE_WORKER_METHODS = Object.freeze([
  'prefetch',
  'size',
  'readRange',
  'load',
  'generate',
  'unload',
] as const);

export type ImageWorkerMethod = typeof IMAGE_WORKER_METHODS[number];

// Bounded by the external model reader's 16 MiB bounce buffer.
export const MAX_IMAGE_MODEL_RANGE_BYTES = 16 * 1024 * 1024;

export interface ImageWorkerInit {
  type: 'init';
  coreModuleUrl: string;
  wasmUrl: string;
  cacheName: string;
}

export type ImageWorkerRequest =
  | ImageWorkerInit
  | { type: 'call'; id: number; method: ImageWorkerMethod; args: unknown[] }
  // Aborts the call with this id: a download, a load or a generation.
  | { type: 'abort'; id: number }
  | { type: 'cancelGeneration' };

export interface SerializedImageError {
  name: string;
  message: string;
  code?: ImageGenerationErrorCode;
  unsupportedReasons?: ImageGenerationUnsupportedReason[];
}

export type ImageWorkerResponse =
  | { type: 'ready'; fullVaeDecode?: boolean }
  | { type: 'result'; id: number; value: unknown }
  | { type: 'error'; id: number; error: SerializedImageError; stopWorker?: boolean }
  | { type: 'event'; id: number; payload: unknown }
  | { type: 'log'; level: 'log' | 'warn' | 'error'; message: string };

export function serializeImageError(error: unknown): SerializedImageError {
  if (error instanceof ImageGenerationError) {
    return {
      name: error.name,
      message: error.message,
      code: error.code,
      unsupportedReasons: error.unsupportedReasons,
    };
  }
  if (error && typeof error === 'object') {
    const { name, message } = error as { name?: unknown; message?: unknown };
    return {
      name: typeof name === 'string' ? name : 'Error',
      message: typeof message === 'string' && message ? message : String(error),
    };
  }
  return { name: 'Error', message: String(error) };
}

export function deserializeImageError(error: SerializedImageError): Error {
  if (error.code) return new ImageGenerationError(error.code, error.message, error.unsupportedReasons);
  if (error.name === 'AbortError') return createAbortError(error.message);
  if (error.name === 'TypeError') return new TypeError(error.message);
  if (error.name === 'RangeError') return new RangeError(error.message);
  return new Error(error.message);
}
