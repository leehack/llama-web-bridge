import assert from 'node:assert/strict';
import { test } from 'node:test';

import { writeResponseToFsFileWithProgress } from '../../js/src/internal/download.ts';

const chrome = 'Mozilla/5.0 AppleWebKit/537.36 Chrome/141.0.0.0 Safari/537.36';
const headlessChrome = chrome.replace('Chrome/', 'HeadlessChrome/');

function setAgent(t, userAgent) {
  t.mock.method(globalThis, 'navigator', () => ({ userAgent }), { getter: true });
}

function trackReaders(body) {
  const modes = [];
  const getReader = body.getReader.bind(body);
  body.getReader = (options) => {
    modes.push(options?.mode ?? 'default');
    return getReader(options);
  };
  return modes;
}

test('Chromium reuses a bounded BYOB buffer for synchronous writes at a resume offset', async (t) => {
  setAgent(t, chrome);
  const parts = [[1, 2, 3], [4, 5], [6]];
  const sizes = [];
  const markers = [];
  const body = new ReadableStream({
    type: 'bytes',
    pull(controller) {
      const part = parts.shift();
      const request = controller.byobRequest;
      if (!part) {
        controller.close();
        request?.respond(0);
      } else if (request) {
        const { view } = request;
        sizes.push(view.byteLength);
        markers.push(view.at(-1));
        view.set(part);
        view[view.byteLength - 1] = 99;
        request.respond(part.length);
      } else {
        controller.enqueue(Uint8Array.from(part));
      }
    },
  });
  const modes = trackReaders(body);
  const bytes = [];
  const offsets = [];
  const progress = [];
  const loaded = await writeResponseToFsFileWithProgress(
    new Response(body, { status: 206 }), {}, '/model.gguf',
    (event) => progress.push(event.loaded),
    {
      useByob: true,
      releaseConsumedChunks: true,
      startOffset: 4,
      totalBytes: 10,
      directWriter: {
        writeChunk(chunk, position) {
          offsets.push(position);
          bytes.push(chunk[0]);
          return 1;
        },
      },
    },
  );
  assert.equal(loaded, 10);
  assert.deepEqual(modes, ['byob']);
  assert.deepEqual(sizes, [256 * 1024, 256 * 1024, 256 * 1024]);
  assert.deepEqual(markers, [0, 99, 99]);
  assert.deepEqual(bytes, [1, 2, 3, 4, 5, 6]);
  assert.deepEqual(offsets, [4, 5, 6, 7, 8, 9]);
  assert.deepEqual(progress, [5, 6, 7, 8, 9, 10, 10]);
});

test('a full Chromium BYOB chunk keeps its backing store for the next read', async (t) => {
  setAgent(t, headlessChrome);
  const bufferBytes = 256 * 1024;
  const bytes = new Uint8Array(bufferBytes + 1);
  const response = new Response(bytes);
  const modes = trackReaders(response.body);
  const chunks = [];
  const loaded = await writeResponseToFsFileWithProgress(response, {}, '/model.gguf', null, {
    useByob: true,
    releaseConsumedChunks: true,
    directWriter: { writeChunk(chunk) { chunks.push(chunk.byteLength); } },
  });
  assert.equal(loaded, bytes.length);
  assert.deepEqual(modes, ['byob']);
  assert.deepEqual(chunks, [bufferBytes, 1]);
});

for (const [label, userAgent, useByob, byteStream, modes] of [
  ['Chromium with a non-byte stream', chrome, true, false, ['byob', 'default']],
  ['Firefox with a byte stream', 'Mozilla/5.0 Firefox/145.0', true, true, ['default']],
  ['Chromium with a shared reader', chrome, false, true, ['default']],
]) {
  test(`uses the default model reader on ${label}`, async (t) => {
    setAgent(t, userAgent);
    const body = new ReadableStream({
      ...(byteStream ? { type: 'bytes' } : {}),
      start(controller) {
        controller.enqueue(Uint8Array.of(12, 34));
        controller.close();
      },
    });
    const actualModes = trackReaders(body);
    const bytes = [];
    const loaded = await writeResponseToFsFileWithProgress(new Response(body), {}, '/model.gguf', null, {
      useByob,
      directWriter: { writeChunk(chunk) { bytes.push(...chunk); } },
    });
    assert.equal(loaded, 2);
    assert.deepEqual(bytes, [12, 34]);
    assert.deepEqual(actualModes, modes);
  });
}

test('a Chromium BYOB read timeout cancels the reader and preserves the written resume offset', async (t) => {
  setAgent(t, chrome);
  let pulls = 0;
  let cancelled = false;
  const body = new ReadableStream({
    type: 'bytes',
    pull(controller) {
      if (++pulls !== 1) return;
      if (controller.byobRequest) {
        controller.byobRequest.view.set([1, 2, 3]);
        controller.byobRequest.respond(3);
      } else {
        controller.enqueue(Uint8Array.of(1, 2, 3));
      }
    },
    cancel() { cancelled = true; },
  });
  const modes = trackReaders(body);
  await assert.rejects(
    writeResponseToFsFileWithProgress(new Response(body), {}, '/model.gguf', null, {
      useByob: true,
      chunkTimeoutMs: 10,
      preservePartialOnError: true,
      startOffset: 5,
      directWriter: { writeChunk() {} },
    }),
    { message: 'response file read timeout (10ms)', llamadartLoadedBytes: 8, llamadartFilePath: '/model.gguf' },
  );
  assert.deepEqual(modes, ['byob']);
  assert.equal(cancelled, true);
});
