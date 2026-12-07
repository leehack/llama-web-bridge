// Compile-time proof that the image bridge matches its published API; see
// public_api_check.ts for why methods are compared as function-typed properties.

import type { LlamaWebGpuImageBridge as PublicLlamaWebGpuImageBridge } from './llama_webgpu_image_bridge.d.ts';
import type { ImageGenerationError as PublicImageGenerationError } from './llama_webgpu_image_bridge.d.ts';
import type { LlamaWebGpuImageBridge } from './image_bridge.ts';
import type { ImageGenerationError } from './internal/image_errors.ts';

type StrictMethods<T> = {
  [K in keyof T]: T[K] extends (...args: infer A) => infer R ? (...args: A) => R : T[K];
};

type Assert<T extends true> = T;

export type ImageImplementationMatchesPublicApi = Assert<
  LlamaWebGpuImageBridge extends StrictMethods<PublicLlamaWebGpuImageBridge> ? true : false
>;

export type ImageStaticsMatchPublicApi = Assert<
  typeof LlamaWebGpuImageBridge extends Omit<typeof PublicLlamaWebGpuImageBridge, 'prototype'> ? true : false
>;

export type ImageErrorMatchesPublicApi = Assert<
  ImageGenerationError extends PublicImageGenerationError ? true : false
>;
