// Public entry point of the image generation bridge. Bundled by
// scripts/build/build_js_bridge.mjs; never imported by the chat entry.

import { LlamaWebGpuImageBridge } from './image_bridge.ts';
import { ImageGenerationError } from './internal/image_errors.ts';

if (typeof window !== 'undefined') {
  const browserWindow = /** @type {Window & typeof globalThis & { LlamaWebGpuImageBridge?: typeof LlamaWebGpuImageBridge, ImageGenerationError?: typeof ImageGenerationError }} */ (window);
  browserWindow.LlamaWebGpuImageBridge ??= LlamaWebGpuImageBridge;
  browserWindow.ImageGenerationError ??= ImageGenerationError;
}

export { ImageGenerationError, LlamaWebGpuImageBridge };
