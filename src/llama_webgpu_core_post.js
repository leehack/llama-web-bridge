// Linked with --post-js. Exception catching is enabled only for the functions
// in EXCEPTION_CATCHING_ALLOWED (CMakeLists.txt), but that link setting also
// makes every other C++ throw escape ccall as a CppException instead of
// aborting. Restore the abort, so an uncaught throw still reaches onAbort and
// rejects with "Aborted(...)" as it does in a build without exception
// catching. This covers every bridge call, since the bridge enters the core
// only through ccall; a throw on a pthread or in main() is outside it.
{
  const catchingCcall = ccall;
  const HEAP_CCALL_THRESHOLD = 64 * 1024;
  const MAX_HEAP_CCALL_BYTES = 0x7fffffff;
  const hasHeapCcall =
    typeof _malloc === 'function'
    && typeof _free === 'function'
    && typeof lengthBytesUTF8 === 'function'
    && typeof stringToUTF8 === 'function'
    && typeof writeArrayToMemory === 'function';
  if (hasHeapCcall) {
    Module['llamadartHeapCcall'] = true;
  }
  const inputTooLarge = (message) => Object.assign(new RangeError(message), { code: 'CORE_INPUT_TOO_LARGE' });
  const isCoreTrap = (error) => (
    (typeof ABORT === 'boolean' && ABORT)
    || (typeof WebAssembly !== 'undefined' && error instanceof WebAssembly.RuntimeError)
    || (typeof CppException === 'function' && error instanceof CppException)
  );
  const freePointers = (ptrs, error) => {
    if (ptrs.length === 0 || isCoreTrap(error)) return;
    for (let i = ptrs.length - 1; i >= 0; i -= 1) {
      try {
        _free(ptrs[i]);
      } catch (_) {
        // Best-effort cleanup after a non-trapping call.
      }
    }
  };
  const abortOnUncaughtCppException = (error) => {
    if (typeof CppException === 'function' && error instanceof CppException) {
      abort();
    }
    throw error;
  };
  const invoke = (ident, returnType, argTypes, args, opts, ptrs) => {
    let result;
    try {
      result = catchingCcall(ident, returnType, argTypes, args, opts);
    } catch (error) {
      try {
        abortOnUncaughtCppException(error);
      } finally {
        freePointers(ptrs, error);
      }
    }
    if (result instanceof Promise) {
      return result.then(
        (value) => {
          freePointers(ptrs, null);
          return value;
        },
        (error) => {
          try {
            abortOnUncaughtCppException(error);
          } finally {
            freePointers(ptrs, error);
          }
        },
      );
    }
    freePointers(ptrs, null);
    return result;
  };
  Module['ccall'] = (ident, returnType, argTypes, args, opts) => {
    if (hasHeapCcall && Array.isArray(argTypes) && Array.isArray(args) && argTypes.length > 0) {
      let totalBytes = 0;
      const sizes = [];
      for (let i = 0; i < argTypes.length && i < args.length; i += 1) {
        const type = argTypes[i];
        const value = args[i];
        let size = -1;
        if (type === 'string' && value !== null && value !== undefined && value !== 0) {
          const text = String(value);
          if (text.length > MAX_HEAP_CCALL_BYTES) {
            throw inputTooLarge(`Input for ${ident} exceeds maximum size.`);
          }
          size = lengthBytesUTF8(text) + 1;
        } else if (type === 'array' && value != null) {
          size = value.length;
        }
        if (size > MAX_HEAP_CCALL_BYTES) {
          throw inputTooLarge(`Input for ${ident} exceeds maximum size.`);
        }
        sizes.push(size);
        if (size > 0) totalBytes += size;
      }
      if (totalBytes >= HEAP_CCALL_THRESHOLD) {
        const nextTypes = argTypes.slice();
        const nextArgs = args.slice();
        const ptrs = [];
        try {
          for (let i = 0; i < sizes.length; i += 1) {
            const type = argTypes[i];
            if (type !== 'string' && type !== 'array') continue;
            const value = args[i];
            if (type === 'string' && (value === null || value === undefined || value === 0)) {
              nextTypes[i] = 'pointer';
              nextArgs[i] = 0;
              continue;
            }
            const size = sizes[i];
            const allocSize = type === 'array' && size === 0 ? 1 : size;
            const ptr = _malloc(allocSize);
            if (!ptr) {
              throw inputTooLarge(`Core heap allocation failed for ${ident} (${allocSize} bytes).`);
            }
            ptrs.push(ptr);
            if (type === 'string') {
              stringToUTF8(String(value), ptr, size);
            } else if (size > 0) {
              writeArrayToMemory(value, ptr);
            }
            nextTypes[i] = 'pointer';
            nextArgs[i] = ptr;
          }
        } catch (error) {
          freePointers(ptrs, null);
          throw error;
        }
        return invoke(ident, returnType, nextTypes, nextArgs, opts, ptrs);
      }
    }
    return invoke(ident, returnType, argTypes, args, opts, []);
  };
}

Module['llamadartWasmRuntimeError'] = WebAssembly.RuntimeError;

Module['llamadartRetire'] = () => {
  let threads = -1;
  if (typeof PThread !== 'undefined') {
    threads = Object.keys(PThread.pthreads).length + PThread.unusedWorkers.length;
    // Besides the pool, this wakes the calling thread's mailbox
    // Atomics.waitAsync. The browser keeps a pending wait alive, and with it
    // this module and its memory.
    try {
      PThread.terminateRuntime();
    } catch (_) {
      PThread.terminateAllThreads();
    }
  }
  let stagedBytes = 0;
  const files = llamadartJsModelFsFiles();
  for (const file of files.values()) {
    if (file.externalMode === undefined) stagedBytes += file.size;
    llamadartJsModelFsDiscardFile(file);
  }
  files.clear();
  llamadartJsModelFsHandles().clear();
  return { threads, stagedBytes };
};
