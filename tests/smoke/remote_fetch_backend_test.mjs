import assert from 'node:assert/strict';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { test } from 'node:test';

import {
  CANCEL_CASES, STAGED_CANCEL_CASE, assertCancelScenario, assertModelRequests, parseArgs, renderAppCancelWorker, renderAppWorker,
  renderHarness, renderTrackedCore, repeatedLoads, withModelRangeServer,
} from '../../scripts/smoke/remote_fetch_backend.mjs';
import { withTempDir } from '../../scripts/smoke/support.mjs';

test('remote fetch smoke defaults to wasm32 and accepts only supported memory modes', () => {
  assert.equal(parseArgs([]).memoryMode, 'wasm32');
  assert.equal(parseArgs([]).timeoutMs, 90_000);
  assert.equal(parseArgs(['--dist-dir', '/tmp/dist', '--memory-mode', 'wasm64']).distDir, '/tmp/dist');
  assert.equal(parseArgs(['--memory-mode', 'wasm64']).memoryMode, 'wasm64');
  assert.throws(() => parseArgs(['--memory-mode', 'wasm128']), /invalid choice/);
});

test('remote fetch smoke runs distinct app-worker and bridge-worker entry points', () => {
  assert.match(renderAppWorker(), /runBrowserCase\(settings, true\)/);
  assert.match(renderHarness({ scenario: 'app-worker' }), /new Worker\('\/app_worker\.mjs', \{ type: 'module' \}\)/);
  const bridgeHarness = renderHarness({ scenario: 'bridge-worker', memoryMode: 'wasm64' });
  assert.match(bridgeHarness, /"memoryMode":"wasm64"/);
  assert.match(bridgeHarness, /runBrowserCase\(settings, false\)/);
});

test('repeated loads use six unique routes and alternate chunk sizes', () => {
  for (const first of ['/mm/tiny.gguf', '/mm/tiny.gguf?sig=a/b']) {
    const loads = repeatedLoads(first);
    assert.equal(loads[0].modelPath, first);
    assert.equal(new Set(loads.map(({ modelPath }) => modelPath)).size, 6);
    assert.deepEqual(loads.map(({ chunkSize }) => chunkSize), [65536, 131072, 65536, 131072, 65536, 131072]);
    assert.match(loads[1].modelPath, /\?sig=a\/b&token=x{280}&load=2$/);
    assert.match(loads[2].modelPath, /tiny\.gguf\?load=3$/);
  }
});

test('isolated model server supports exact-path HEAD and byte ranges without a directory fallback', async () => {
  const model = Buffer.from(Array.from({ length: 65541 }, (_, i) => i % 251));
  await withTempDir('remote-fetch-test-', async (webRoot) => {
    await fsp.writeFile(path.join(webRoot, 'index.html'), '<title>fixture</title>');
    await withModelRangeServer(webRoot, model, async (url, requests) => {
      assert.equal(await (await fetch(url)).text(), '<title>fixture</title>');
      const request = (pathname, options) => fetch(new URL(pathname, url), { redirect: 'manual', ...options });
      for (const [method, pathname] of [['HEAD', '/mm'], ['GET', '/mm'], ['GET', '/mm/'], ['GET', '/mm/other.gguf']]) {
        const response = await request(pathname, { method });
        assert.equal(response.status, 404);
        assert.equal(response.headers.get('location'), null);
        assert.equal(response.headers.get('cross-origin-embedder-policy'), 'require-corp');
      }

      const head = await request('/mm/tiny.gguf', { method: 'HEAD', headers: { Range: 'bytes=0-' } });
      assert.equal(head.status, 200);
      assert.equal(head.headers.get('accept-ranges'), 'bytes');
      assert.equal(head.headers.get('content-length'), String(model.length));
      assert.equal(head.headers.get('content-type'), 'application/octet-stream');
      assert.equal((await head.arrayBuffer()).byteLength, 0);

      const signedPath = `/mm/tiny.gguf?sig=a/b&token=${'x'.repeat(280)}`;
      for (const [range, start, end] of [
        ['bytes=0-0', 0, 0],
        ['bytes=0-65535', 0, 65535],
        ['bytes=65536-69999', 65536, model.length - 1],
        ['bytes=65536-', 65536, model.length - 1],
      ]) {
        const reply = await request(signedPath, { headers: { Range: range } });
        assert.equal(reply.status, 206);
        assert.equal(reply.headers.get('content-range'), `bytes ${start}-${end}/${model.length}`);
        assert.equal(reply.headers.get('content-length'), String(end - start + 1));
        assert.deepEqual(Buffer.from(await reply.arrayBuffer()), model.subarray(start, end + 1));
        assert.deepEqual(requests.at(-1), { method: 'GET', url: signedPath, pathname: '/mm/tiny.gguf', range });
      }

      const full = await request('/mm/tiny.gguf');
      assert.equal(full.status, 200);
      assert.deepEqual(Buffer.from(await full.arrayBuffer()), model);
      for (const range of ['bytes=65541-', 'bytes=2-1', 'bytes=bad']) {
        const invalid = await request('/mm/tiny.gguf', { headers: { Range: range } });
        assert.equal(invalid.status, 416);
        assert.equal(invalid.headers.get('content-range'), `bytes */${model.length}`);
      }
    });
  });
});

test('the isolated server serves the native abort fixture and captures mounts from either worker', async () => {
  const model = Buffer.alloc(1_500_000, 42);
  assert.match(renderTrackedCore('llama_webgpu_core_mem64'), /import createCore from '\/llama_webgpu_core_mem64\.js'/);
  await withTempDir('lane301-remote-fetch-test-', (webRoot) => withModelRangeServer(webRoot, model, async (url, requests, mounts) => {
    const head = await fetch(new URL('/mm/tiny.gguf?load=abort', url), {
      method: 'HEAD', headers: { Range: 'bytes=0-' },
    });
    assert.equal(head.headers.get('content-length'), '1500000');
    const reply = await fetch(new URL('/mm/tiny.gguf?load=abort', url), { headers: { Range: 'bytes=1499998-1500001' } });
    assert.equal(reply.status, 206);
    assert.deepEqual(new Uint8Array(await reply.arrayBuffer()), new Uint8Array([42, 42]));
    assert.equal(requests.length, 2);
    const probe = new URL('/fetch-mount-probe', url);
    probe.search = new URLSearchParams({
      core: 'test-id', url: '/mm/tiny.gguf?sig=a/b', file: 'remote_model_1.gguf',
    });
    assert.equal((await fetch(probe)).status, 204);
    assert.deepEqual(mounts, [{ core: 'test-id', url: '/mm/tiny.gguf?sig=a/b', files: ['remote_model_1.gguf'] }]);
  }));
});

test('the smoke requires the exact model URL and both native range requests', () => {
  const url = '/mm/tiny.gguf?sig=a/b';
  const expected = [
    { url, method: 'HEAD', range: 'bytes=0-' },
    { url, method: 'GET', range: 'bytes=0-65535' },
  ];
  assert.doesNotThrow(() => assertModelRequests(expected, url));
  assert.throws(() => assertModelRequests(expected, url, 131072), /missing WasmFS chunk GET/);
  for (const unexpected of ['/mm', '/mm/', '/mm/tiny.gguf']) {
    assert.throws(() => assertModelRequests([...expected, { url: unexpected }], url), /unexpected model URL/);
  }
  assert.throws(() => assertModelRequests(expected.slice(1), url), /missing WasmFS HEAD/);
  assert.throws(() => assertModelRequests(expected.slice(0, 1), url), /missing WasmFS chunk GET/);
});

test('the hold server holds one response per cancel tag and reports it to the page', async () => {
  const model = Buffer.alloc(300_000, 7);
  await withTempDir('remote-fetch-hold-test-', (webRoot) => withModelRangeServer(webRoot, model, async (url, requests, mounts, events) => {
    const at = (pathname, options) => fetch(new URL(pathname, url), options);
    const status = async (name) => (await (await at(`/hold-status?name=${name}`)).json()).held;
    const head = { method: 'HEAD', headers: { Range: 'bytes=0-' } };

    // The size probe and the other modes are never held.
    assert.equal((await at('/mm/tiny.gguf?cancel=probe&hold=head', { headers: { Range: 'bytes=0-0' } })).status, 206);
    assert.equal(await status('probe'), false);
    assert.equal((await at('/mm/tiny.gguf?cancel=off&hold=none', head)).status, 200);
    assert.equal((await at('/mm/tiny.gguf?load=plain', head)).status, 200);

    const controller = new AbortController();
    const held = at('/mm/tiny.gguf?cancel=h&hold=head', { ...head, signal: controller.signal }).catch((error) => error.name);
    while (!(await status('h'))) await new Promise((resolve) => setTimeout(resolve, 5));
    await at('/hold-mark?name=h&event=cancel');
    controller.abort();
    assert.equal(await held, 'AbortError');
    while (!events.some(({ event }) => event === 'held-closed')) await new Promise((resolve) => setTimeout(resolve, 5));
    await at('/hold-release?name=h');
    assert.deepEqual(events.filter(({ name }) => name === 'h').map(({ event, finished }) => [event, finished]), [
      ['request', undefined], ['held', undefined], ['cancel', undefined], ['held-closed', false], ['release', undefined],
    ]);

    // The body mode sends part of the first range GET and the second mode holds the second one.
    const body = await at('/mm/tiny.gguf?cancel=b&hold=body', { headers: { Range: 'bytes=0-65535' } });
    assert.equal(body.status, 206);
    const reader = body.body.getReader();
    assert.equal((await reader.read()).value.length, 1000);
    await at('/hold-release?name=b');
    let total = 1000;
    for (let chunk = await reader.read(); !chunk.done; chunk = await reader.read()) total += chunk.value.length;
    assert.equal(total, 65536);
    assert.equal((await at('/mm/tiny.gguf?cancel=s&hold=second', { headers: { Range: 'bytes=0-65535' } })).status, 206);
    const second = at('/mm/tiny.gguf?cancel=s&hold=second', { headers: { Range: 'bytes=65536-131071' } });
    while (!(await status('s'))) await new Promise((resolve) => setTimeout(resolve, 5));
    await at('/hold-release?name=s');
    assert.equal((await second).status, 206);
  }));
});

function cancelResult(scenario, mutate = () => {}, specs = CANCEL_CASES) {
  const fetchSnapshot = { notes: ['model_fetch_backend_cancel_armed', 'model_fetch_backend_cancelled'], retirements: 0 };
  const stagedSnapshot = { notes: ['model_load_cancel_armed', 'model_load_cancelled'], retirements: 0 };
  const tokens = [1, 2];
  const holdEvents = [];
  const cases = specs.map((spec) => {
    const snapshot = spec.staged ? stagedSnapshot : fetchSnapshot;
    const name = `${scenario}.${spec.name}`;
    holdEvents.push({ name, event: 'case-start' }, { name, event: 'request', method: 'GET', range: 'bytes=0-0' });
    if (!spec.early) {
      holdEvents.push(
        { name, event: 'request', method: spec.hold === 'head' ? 'HEAD' : 'GET', range: 'bytes=0-' },
        { name, event: 'held', method: spec.hold === 'head' ? 'HEAD' : 'GET' },
        { name, event: 'cancel' },
        { name, event: 'held-closed', finished: false },
      );
    }
    holdEvents.push({ name, event: 'release' });
    return {
      ...spec, outcome: { name: 'AbortError' }, before: snapshot, after: snapshot, next: { name: 'ok' },
      nextSnapshot: { ...snapshot, tokens },
    };
  });
  const result = {
    ok: true, crossOriginIsolated: true, cases, holdEvents,
    baseline: { outcome: { name: 'ok' }, snapshot: { ...fetchSnapshot, tokens } },
  };
  mutate(result);
  return result;
}

test('the cancel smoke accepts a timeline that stops at the cancel and rejects every deviation', () => {
  for (const scenario of ['bridge-worker-cancel', 'app-worker-cancel']) {
    const entry = { scenario, cases: CANCEL_CASES };
    assert.doesNotThrow(() => assertCancelScenario(cancelResult(scenario), entry));
    const mutations = {
      'a request after the cancel': (result) => result.holdEvents.splice(
        result.holdEvents.findIndex(({ event }) => event === 'cancel') + 1, 0,
        { name: `${scenario}.held-head`, event: 'request', method: 'GET', range: 'bytes=0-65535' }),
      'a held response that was released rather than aborted': (result) => {
        result.holdEvents.find(({ event }) => event === 'held-closed').finished = true;
      },
      'no close before the release': (result) => {
        result.holdEvents = result.holdEvents.filter(({ event }) => event !== 'held-closed');
      },
      'a resolved load': (result) => { result.cases[1].outcome = { name: 'ok' }; },
      'a failed following load': (result) => { result.cases[2].next = { name: 'Error' }; },
      'different tokens after the cancel': (result) => { result.cases[0].nextSnapshot.tokens = [9]; },
      'a retired core': (result) => { result.cases[0].after = { ...result.cases[0].after, retirements: 1 }; },
      'a staged fallback note': (result) => {
        result.cases[0].after = { ...result.cases[0].after, notes: ['model_fs_write_abort'] };
      },
      'an unarmed load': (result) => { result.cases[0].after = { ...result.cases[0].after, notes: [] }; },
      'a WasmFS request before an early cancel': (result) => result.holdEvents.splice(
        result.holdEvents.findIndex(({ event, name }) => event === 'case-start' && name.endsWith('before-load')) + 1, 0,
        { name: `${scenario}.before-load`, event: 'request', method: 'HEAD', range: 'bytes=0-' }),
    };
    for (const [label, mutate] of Object.entries(mutations)) {
      assert.throws(() => assertCancelScenario(cancelResult(scenario, mutate), entry), undefined, `${scenario}: ${label}`);
    }
  }
});

test('the staged cancel case checks its own notes and rejects a fetch-backed arm', () => {
  assert.equal(STAGED_CANCEL_CASE.staged, true);
  assert.equal(STAGED_CANCEL_CASE.early, true);
  const scenario = 'app-worker-cancel';
  const specs = [...CANCEL_CASES, STAGED_CANCEL_CASE];
  const entry = { scenario, cases: specs };
  const staged = (result) => result.cases.at(-1);
  assert.doesNotThrow(() => assertCancelScenario(cancelResult(scenario, () => {}, specs), entry));
  const mutations = {
    'a resolved staged load': (result) => { staged(result).outcome = { name: 'ok' }; },
    'a failed following staged load': (result) => { staged(result).next = { name: 'Error' }; },
    'a staged load armed through the fetch path': (result) => {
      staged(result).after = { ...staged(result).after, notes: ['model_fetch_backend_cancel_armed', 'model_load_cancelled'] };
    },
    'an unarmed staged load': (result) => { staged(result).after = { ...staged(result).after, notes: ['model_load_cancelled'] }; },
    'a staged load without a cancelled note': (result) => {
      staged(result).after = { ...staged(result).after, notes: ['model_load_cancel_armed'] };
    },
    'a retired core': (result) => { staged(result).after = { ...staged(result).after, retirements: 1 }; },
    'a held response': (result) => result.holdEvents.push({ name: `${scenario}.${STAGED_CANCEL_CASE.name}`, event: 'held' }),
  };
  for (const [label, mutate] of Object.entries(mutations)) {
    assert.throws(() => assertCancelScenario(cancelResult(scenario, mutate, specs), entry), undefined, label);
  }
});

test('the cancel scenarios render their own harness and app worker', () => {
  const harness = renderHarness({ scenario: 'app-worker-cancel', cancel: true, cases: CANCEL_CASES });
  assert.match(harness, /runCancelScenario\(settings\)/);
  assert.doesNotMatch(harness, /runBrowserCase\(/);
  const worker = renderAppCancelWorker();
  assert.match(worker, /onRemoteFetchCancelHandle/);
  assert.match(worker, /cancelRemoteFetch\(handle\)/);
});
