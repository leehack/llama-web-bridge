// Image generation requirements, checked without loading the core.

import type {
  ImageGenerationAdapterInfo,
  ImageGenerationCapabilities,
  ImageGenerationUnsupportedReason,
} from '../llama_webgpu_image_bridge.d.ts';
import { SD_UPSTREAM } from './sd_pin.ts';

interface AdapterLike {
  features?: { has(name: string): boolean };
  limits?: { maxBufferSize?: number; maxStorageBufferBindingSize?: number };
  info?: { vendor?: string; architecture?: string; isFallbackAdapter?: boolean };
  isFallbackAdapter?: boolean;
}

type ProbeScope = typeof globalThis & {
  navigator?: Navigator & { gpu?: { requestAdapter?: () => Promise<AdapterLike | null> } };
  FileSystemFileHandle?: { prototype?: object };
};

function describeAdapter(adapter: AdapterLike): ImageGenerationAdapterInfo {
  return {
    // ggml-webgpu requires ShaderF16 on Emscripten.
    shaderF16: adapter.features?.has('shader-f16') === true,
    isFallbackAdapter: (adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter) === true,
    vendor: String(adapter.info?.vendor ?? ''),
    architecture: String(adapter.info?.architecture ?? ''),
    limits: {
      maxBufferSize: Number(adapter.limits?.maxBufferSize ?? 0),
      maxStorageBufferBindingSize: Number(adapter.limits?.maxStorageBufferBindingSize ?? 0),
    },
  };
}

// Model files are read through OPFS sync access handles, which exist only in
// dedicated workers, so a page can only check for OPFS itself.
export function hasOpfs(scope: ProbeScope, syncAccess: boolean): boolean {
  if (typeof scope.navigator?.storage?.getDirectory !== 'function' || !scope.navigator.locks) return false;
  if (!syncAccess) return true;
  const prototype = scope.FileSystemFileHandle?.prototype as { createSyncAccessHandle?: unknown } | undefined;
  return typeof prototype?.createSyncAccessHandle === 'function';
}

export function storageUnsupportedReasons(scope: ProbeScope, syncAccess: boolean): ImageGenerationUnsupportedReason[] {
  const reasons: ImageGenerationUnsupportedReason[] = [];
  if (typeof scope.Worker !== 'function') reasons.push('WORKER_UNAVAILABLE');
  if (!hasOpfs(scope, syncAccess)) reasons.push('OPFS_UNAVAILABLE');
  return reasons;
}

export async function probeImageGenerationCapabilities(
  scope: ProbeScope = globalThis as ProbeScope,
  { syncAccess = false }: { syncAccess?: boolean } = {},
): Promise<ImageGenerationCapabilities> {
  const reasons: ImageGenerationUnsupportedReason[] = [];
  let adapter: ImageGenerationAdapterInfo | null = null;
  const gpu = scope.navigator?.gpu;
  if (typeof gpu?.requestAdapter !== 'function') {
    reasons.push('WEBGPU_UNAVAILABLE');
  } else {
    let granted: AdapterLike | null = null;
    try {
      granted = await gpu.requestAdapter();
    } catch (_) {
      granted = null;
    }
    if (!granted) {
      reasons.push('WEBGPU_ADAPTER_UNAVAILABLE');
    } else {
      adapter = describeAdapter(granted);
      if (!adapter.shaderF16) reasons.push('SHADER_F16_UNAVAILABLE');
    }
  }
  const crossOriginIsolated = scope.crossOriginIsolated === true;
  if (!crossOriginIsolated) reasons.push('CROSS_ORIGIN_ISOLATION_REQUIRED');
  const storageReasons = storageUnsupportedReasons(scope, syncAccess);
  reasons.push(...storageReasons);
  return {
    imageGenerationApiVersion: 1,
    fullVaeDecode: true,
    supported: reasons.length === 0,
    unsupportedReasons: reasons,
    adapter,
    crossOriginIsolated,
    worker: !storageReasons.includes('WORKER_UNAVAILABLE'),
    opfs: !storageReasons.includes('OPFS_UNAVAILABLE'),
    upstream: { ...SD_UPSTREAM },
  };
}
