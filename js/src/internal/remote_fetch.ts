// Cancel handle of a fetch-backed model load: a view of one word in the core's shared Wasm memory.

import type { RemoteFetchCancelHandle } from '../llama_webgpu_bridge.d.ts';

export const REMOTE_FETCH_CANCEL_UNAVAILABLE_NOTE = 'model_fetch_backend_cancel_unavailable';

export function isRemoteFetchCancelHandle(handle: unknown): handle is RemoteFetchCancelHandle {
  const candidate = handle as Partial<RemoteFetchCancelHandle> | null;
  return !!candidate
    && candidate.view instanceof Int32Array
    && candidate.view.length >= 1
    && Number.isInteger(candidate.token)
    && candidate.token! > 0;
}

// Raises the word to the token and never lowers it, so a stale cancel cannot undo a newer one.
export function cancelRemoteFetchHandle(handle: unknown): boolean {
  if (!isRemoteFetchCancelHandle(handle)) {
    return false;
  }

  const { view, token } = handle;
  for (let current = Atomics.load(view, 0); current < token;) {
    const seen = Atomics.compareExchange(view, 0, current, token);
    if (seen === current) break;
    current = seen;
  }
  return true;
}
