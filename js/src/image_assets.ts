// Asset URLs of the image entry. Kept out of default_assets.ts so the chat
// bundle never names the image worker or core.

import { resolveAsset, resolveAssetBaseUrl } from './default_assets.ts';
import { normalizeAbsoluteUrl } from './internal/model_source.ts';
import type { LlamaWebGpuImageBridgeConfig } from './llama_webgpu_image_bridge.d.ts';

const imageAssets = {
  worker: ['llama_webgpu_image_bridge_worker.js', () => new URL('./llama_webgpu_image_bridge_worker.js', import.meta.url).href],
  core: ['sd_webgpu_core.js', () => new URL('./sd_webgpu_core.js', import.meta.url).href],
  wasm: ['sd_webgpu_core.wasm', () => new URL('./sd_webgpu_core.wasm', import.meta.url).href],
} as const;

export interface ImageAssetUrls {
  workerUrl: string;
  coreModuleUrl: string;
  wasmUrl: string;
}

// Absolute, so the worker resolves them the same wherever it starts.
export function resolveImageAssets(config: LlamaWebGpuImageBridgeConfig): ImageAssetUrls {
  const base = resolveAssetBaseUrl(config);
  const pick = (asset: readonly [string, () => string], explicitUrl: string | undefined) => (
    normalizeAbsoluteUrl(resolveAsset(asset, explicitUrl?.trim() || undefined, base).url)
  );
  return {
    workerUrl: pick(imageAssets.worker, config.workerUrl),
    coreModuleUrl: pick(imageAssets.core, config.coreModuleUrl),
    wasmUrl: pick(imageAssets.wasm, config.wasmUrl),
  };
}
