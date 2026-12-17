const MODEL_BYOB_BYTES = 256 * 1024;

export type ModelStreamReader = Pick<ReadableStreamDefaultReader<Uint8Array>, 'read' | 'cancel'>;

export function tryModelByobReader(body: ReadableStream<Uint8Array>): ModelStreamReader | null {
  if (!/\b(?:Chrome|Chromium|HeadlessChrome)\//.test(globalThis.navigator?.userAgent ?? '')) return null;

  let reader: ReadableStreamBYOBReader;
  try {
    reader = body.getReader({ mode: 'byob' });
  } catch (error) {
    if (error instanceof TypeError && !body.locked) return null;
    throw error;
  }

  let scratch: Uint8Array<ArrayBuffer> | undefined;
  return {
    async read() {
      const result = await reader.read(scratch ?? new Uint8Array(MODEL_BYOB_BYTES));
      // A BYOB read detaches the supplied view. Reuse its backing store from
      // the returned view after the writer has copied the data synchronously.
      scratch = result.done ? undefined : new Uint8Array(result.value.buffer);
      return result;
    },
    cancel: () => reader.cancel(),
  };
}
