// Funnel for every call into a Wasm core, and the errors of a core that aborted.

import { keepPublicName } from './public_name.ts';

export const MODEL_UNLOADED_AFTER_CORE_ABORT = 'MODEL_UNLOADED_AFTER_CORE_ABORT';

export const MODEL_UNLOADED_AFTER_CORE_ABORT_MESSAGE =
  'The native core aborted and was replaced, which unloaded the model. Call loadModelFromUrl again.';

export const CORE_INPUT_TOO_LARGE = 'CORE_INPUT_TOO_LARGE';
export const STACK_CCALL_LIMIT_BYTES = 512 * 1024;

export function coreInputTooLargeError(message: string): RangeError & { code: typeof CORE_INPUT_TOO_LARGE } {
  return Object.assign(new RangeError(message), { code: CORE_INPUT_TOO_LARGE as typeof CORE_INPUT_TOO_LARGE });
}

export function isCoreInputTooLargeError(error: unknown): error is RangeError & { code: typeof CORE_INPUT_TOO_LARGE } {
  return !!error && typeof error === 'object'
    && (error as { code?: unknown }).code === CORE_INPUT_TOO_LARGE;
}

function utf8ByteLength(text: string): number {
  let bytes = 0;
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code <= 0x7f) bytes += 1;
    else if (code <= 0x7ff) bytes += 2;
    else if (code >= 0xd800 && code <= 0xdbff) { bytes += 4; i += 1; }
    else bytes += 3;
  }
  return bytes;
}

export function measureCcallStackBytes(argTypes: unknown, args: unknown): number {
  if (!Array.isArray(argTypes) || !Array.isArray(args)) return 0;
  let total = 0;
  for (let i = 0; i < argTypes.length && i < args.length; i += 1) {
    const type = argTypes[i];
    const value = args[i];
    if (type === 'string' && value !== null && value !== undefined && value !== 0) {
      total += utf8ByteLength(String(value)) + 1;
    } else if (type === 'array' && value != null && typeof (value as ArrayLike<number>).length === 'number') {
      total += (value as ArrayLike<number>).length;
    }
  }
  return total;
}

export class ModelUnloadedError extends Error {
  declare readonly code: 'MODEL_UNLOADED_AFTER_CORE_ABORT' | 'MODEL_UNLOADED_AFTER_WORKER_FALLBACK';

  constructor(
    message = MODEL_UNLOADED_AFTER_CORE_ABORT_MESSAGE,
    options?: ErrorOptions & { code?: 'MODEL_UNLOADED_AFTER_WORKER_FALLBACK' },
  ) {
    super(message, options);
    this.name = 'ModelUnloadedError';
    this.code = options?.code ?? MODEL_UNLOADED_AFTER_CORE_ABORT;
  }
}

keepPublicName(ModelUnloadedError, 'ModelUnloadedError');

/**
 * A trap or abort() surfaces as a WebAssembly.RuntimeError of the realm that
 * instantiated the core, which is not this realm for an iframe core. Such a
 * core hands over its own realm's class as `llamadartWasmRuntimeError`; an
 * error is never classified by its name.
 */
export function isWasmRuntimeError(error: unknown, coreRuntimeError: unknown = null): boolean {
  if (typeof WebAssembly !== 'undefined' && error instanceof WebAssembly.RuntimeError) {
    return true;
  }
  if (typeof coreRuntimeError !== 'function') {
    return false;
  }
  try {
    return error instanceof coreRuntimeError;
  } catch (_) {
    // Not a constructor `instanceof` accepts.
    return false;
  }
}

interface CoreGuardState {
  retired: boolean;
  cause: unknown;
  retire: (cause: unknown, fromThrow: boolean) => void;
  release: () => void;
}

interface CoreRetirementStats {
  threads: number;
  stagedBytes: number;
}

const guardStates = new WeakMap<object, CoreGuardState>();
const rawCores = new WeakMap<object, object>();

// Per-core state must survive a second bridge guarding the same core.
export function unguardedCore<T extends object>(core: T): T {
  return (rawCores.get(core) as T | undefined) ?? core;
}

export function isCoreRetired(core: unknown): boolean {
  return !!core && typeof core === 'object' && guardStates.get(core)?.retired === true;
}

// Disposal uses the retirement hook without triggering abort recovery.
export function releaseCore(core: unknown): void {
  if (core && typeof core === 'object') {
    guardStates.get(core)?.release();
  }
}

// Retires a guarded core for an abort no guarded call observed (onAbort).
export function retireCore(core: unknown, reason: unknown): void {
  if (core && typeof core === 'object') {
    guardStates.get(core)?.retire(new Error(`Aborted(${String(reason ?? '')})`), false);
  }
}

/**
 * Wraps a core module so every function read from it, from its `FS`, and every
 * function such a function returns (`cwrap`) goes through one check: a retired
 * core is never called again, and a call that traps retires it.
 */
export function guardCore<T extends object>(
  rawModule: T,
  onRetired: (cause: unknown, stats: CoreRetirementStats | undefined) => void,
): T {
  const wrappers = new WeakMap<object, unknown>();
  const coreRuntimeError = (rawModule as { llamadartWasmRuntimeError?: unknown }).llamadartWasmRuntimeError;
  const isTrap = (error: unknown) => isWasmRuntimeError(error, coreRuntimeError);
  const runRetireHook = () =>
    (rawModule as { llamadartRetire?: () => CoreRetirementStats }).llamadartRetire?.();
  const state: CoreGuardState = {
    retired: false,
    cause: null,
    retire(cause, fromThrow) {
      if (state.retired) {
        // onAbort runs before abort() throws; keep the error the caller saw.
        if (fromThrow && !isTrap(state.cause)) {
          state.cause = cause;
        }
        return;
      }
      state.retired = true;
      state.cause = cause;
      let stats: CoreRetirementStats | undefined;
      try {
        stats = runRetireHook();
      } catch (_) {
        // A release failure must not hide the abort.
      }
      onRetired(cause, stats);
    },
    release() {
      if (state.retired) {
        return;
      }
      state.retired = true;
      state.cause = new Error('The bridge core was disposed');
      runRetireHook();
    },
  };

  const observe = (error: unknown) => {
    if (isTrap(error)) {
      state.retire(error, true);
    }
  };

  const wrapValue = (value: unknown, owner: object, checkStackLimit = false): unknown => {
    if (typeof value !== 'function') {
      return value;
    }
    const cached = checkStackLimit ? undefined : wrappers.get(value);
    if (cached) {
      return cached;
    }
    const wrapped = function guarded(this: unknown, ...args: unknown[]) {
      if (state.retired) {
        throw state.cause;
      }
      if (
        checkStackLimit
        && (rawModule as { llamadartHeapCcall?: unknown }).llamadartHeapCcall !== true
        && measureCcallStackBytes(args[2], args[3]) > STACK_CCALL_LIMIT_BYTES
      ) {
        throw coreInputTooLargeError(
          `Input for ${String(args[0])} exceeds the 512 KiB stack limit of this core build.`,
        );
      }
      let result: unknown;
      try {
        result = Reflect.apply(value, this === proxy || this === fsProxy ? owner : this, args);
      } catch (error) {
        observe(error);
        throw error;
      }
      if (typeof result === 'function') {
        return wrapValue(result, owner);
      }
      if (result && typeof (result as PromiseLike<unknown>).then === 'function') {
        return (result as PromiseLike<unknown>).then(
          (settled) => settled,
          (error) => {
            observe(error);
            throw error;
          },
        );
      }
      return result;
    };
    if (!checkStackLimit) wrappers.set(value, wrapped);
    return wrapped;
  };

  let fsProxy: object | null = null;
  let ccallWrapper: unknown = null;
  let ccallTarget: unknown = null;
  const proxy: T = new Proxy(rawModule, {
    get(target, property) {
      const value = Reflect.get(target, property, target);
      if (property === 'FS' && value && typeof value === 'object') {
        fsProxy ??= new Proxy(value, {
          get(fsTarget, fsProperty) {
            return wrapValue(Reflect.get(fsTarget, fsProperty, fsTarget), fsTarget);
          },
        });
        return fsProxy;
      }
      if (property === 'ccall' && typeof value === 'function') {
        if (ccallTarget !== value) {
          ccallTarget = value;
          ccallWrapper = wrapValue(value, target, true);
        }
        return ccallWrapper;
      }
      return wrapValue(value, target);
    },
  });
  guardStates.set(proxy, state);
  rawCores.set(proxy, rawModule);
  return proxy;
}
