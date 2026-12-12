import { unguardedCore } from './core_guard.ts';
import type { ModelMetadata } from '../llama_webgpu_bridge.d.ts';

export interface SharedCoreSnapshot {
  readonly generation: number;
  readonly ownerId: number | null;
  readonly loaded: boolean;
  readonly metadata: ModelMetadata;
  readonly contextSize: number;
  readonly gpuActive: boolean;
  readonly backendName: string;
  readonly supportsVision: boolean;
  readonly supportsAudio: boolean;
}

const states = new WeakMap<object, SharedCoreSnapshot>();

export function readSharedCoreState(core: object | null | undefined) {
  return core ? states.get(unguardedCore(core)) : undefined;
}

export function publishSharedCoreState(core: object, snapshot: Omit<SharedCoreSnapshot, 'generation'>) {
  const key = unguardedCore(core);
  states.set(key, { ...snapshot, generation: (states.get(key)?.generation ?? 0) + 1 });
}

export function projectorMetadata(loaded: boolean, supportsVision: boolean, supportsAudio: boolean) {
  return {
    'llamadart.webgpu.mmproj_loaded': loaded ? '1' : '0',
    'llamadart.webgpu.supports_vision': supportsVision ? '1' : '0',
    'llamadart.webgpu.supports_audio': supportsAudio ? '1' : '0',
  };
}

export function publishSharedCoreProjectorState(
  core: object,
  { loaded, supportsVision, supportsAudio }: {
    loaded: boolean;
    supportsVision: boolean;
    supportsAudio: boolean;
  },
) {
  const current = readSharedCoreState(core);
  if (!current?.loaded) return;
  publishSharedCoreState(core, {
    ...current,
    metadata: { ...current.metadata, ...projectorMetadata(loaded, supportsVision, supportsAudio) },
    supportsVision,
    supportsAudio,
  });
}

export function publishSharedCoreUnloaded(core: object, metadata: ModelMetadata) {
  publishSharedCoreState(core, {
    ownerId: null,
    loaded: false,
    metadata: {
      ...metadata,
      'llamadart.webgpu.model_bytes': '0',
      ...projectorMetadata(false, false, false),
    },
    contextSize: 0,
    gpuActive: false,
    backendName: 'WASM (Prototype bridge)',
    supportsVision: false,
    supportsAudio: false,
  });
}
