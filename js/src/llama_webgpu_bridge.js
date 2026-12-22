// Public entry point of the WebGPU bridge. Bundled by scripts/build/build_js_bridge.mjs.
// Modules under js/src/ are side-effect free; this file owns the load-time effects.

import { LlamaWebGpuBridge } from './bridge.ts';
import { CoreAssetError } from './internal/core_preflight.ts';
import {
  enableBridgeWorkerHost,
  installBridgeWorkerHost,
  shouldAutoBootBridgeWorkerHost,
} from './worker_host.ts';

if (shouldAutoBootBridgeWorkerHost()) {
  installBridgeWorkerHost();
}

if (typeof window !== 'undefined') {
  const browserWindow = /** @type {Window & typeof globalThis & { LlamaWebGpuBridge?: typeof LlamaWebGpuBridge, CoreAssetError?: typeof CoreAssetError }} */ (window);
  if (!browserWindow.LlamaWebGpuBridge) {
    browserWindow.LlamaWebGpuBridge = LlamaWebGpuBridge;
  }
  if (!browserWindow.CoreAssetError) {
    browserWindow.CoreAssetError = CoreAssetError;
  }
}

export { CoreAssetError, LlamaWebGpuBridge, enableBridgeWorkerHost };
export { ModelUnloadedError } from './internal/core_guard.ts';
export { RerankingError } from './internal/reranking.ts';
export { EmbeddingError } from './internal/embedding.ts';
export { CrossOriginIsolationError, SingleThreadCoreError } from './internal/isolation.ts';
export { ModelStagingError } from './internal/model_staging.ts';
export { MultimodalWorkerUnsupportedError } from './internal/multimodal.ts';
export { TextToSpeechStreamingUnsupportedError } from './internal/text_to_speech.ts';
export { BlobWorkerBlockedError } from './internal/worker_start.ts';
