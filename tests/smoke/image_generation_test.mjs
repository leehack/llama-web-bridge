import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import fs, { readFile, stat } from 'node:fs/promises';
import test from 'node:test';
import { setImmediate } from 'node:timers/promises';

import * as imageSmoke from '../../scripts/smoke/image_generation.mjs';

for (const runFails of [false, true]) {
  test(`image smoke closes its temporary persistent profile before cleanup when run ${runFails ? 'throws' : 'succeeds'}`, async (t) => {
    const launchArgs = ['--disable-blink-features=WebGPU'];
    const timeoutMs = 1000;
    const events = [];
    let profileDir;
    let profileExistsAtClose;
    const rm = fs.rm;
    t.mock.method(fs, 'rm', async (dir, options) => {
      if (dir === profileDir) events.push('remove');
      await rm(dir, options);
    });
    const page = {
      setDefaultTimeout: (ms) => assert.equal(ms, timeoutMs),
      on() {},
      async goto(url) { assert.match(url, /^http:\/\/127\.0\.0\.1:/); },
      async waitForFunction() {},
    };
    const launchPersistentContext = async (dir, options) => {
      profileDir = dir;
      assert.ok((await stat(dir)).isDirectory());
      assert.deepEqual(options, { args: launchArgs });
      events.push('launch');
      return {
        pages: () => runFails ? [] : [page],
        newPage: async () => {
          assert.ok(runFails, 'use the initial page if the context has one');
          return page;
        },
        close: async () => {
          await setImmediate();
          profileExistsAtClose = existsSync(dir);
          events.push('close');
        },
      };
    };
    const failure = new Error('run failed');
    const result = imageSmoke.withPage('.', launchArgs, timeoutMs, async (smokePage, requests) => {
      assert.equal(smokePage, page);
      assert.deepEqual(requests, []);
      events.push('run');
      if (runFails) throw failure;
      return 'result';
    }, { launchPersistentContext });
    if (runFails) await assert.rejects(result, (error) => error === failure);
    else assert.equal(await result, 'result');
    assert.deepEqual(events, ['launch', 'run', 'close', 'remove']);
    assert.equal(profileExistsAtClose, true);
    assert.match(profileDir, /image-smoke-profile-/);
    await assert.rejects(stat(profileDir), { code: 'ENOENT' });
  });
}

test('image smoke clears OPFS after verifying the SDXS reload and before SD-Turbo', async () => {
  const source = await readFile(new URL('../../scripts/smoke/image_generation.mjs', import.meta.url), 'utf8');
  assert.equal(/\bchromium\.launch\s*\(/.test(source), false, 'use a persistent Chromium context');
  const gpuCases = source.slice(source.indexOf('async function gpuCases('), source.indexOf('async function main('));
  assert.match(gpuCases, /const reloaded = await generate\(\);\s*await bridge\.unloadImageModel\(\);/);
  assert.ok(/first\.pixels\.equals\(reloaded\.pixels\)[\s\S]+await clearOriginOpfs\(page\);[\s\S]+bridge\.prefetchImageModel\('\/models\/sd_turbo\.gguf'\)/.test(gpuCases),
    'clear OPFS between SDXS reload verification and SD-Turbo prefetch');
});

test('image smoke removes all OPFS root entries recursively', async () => {
  const entries = new Map([['cache', {}], ['other', {}]]);
  const root = {
    keys: async function* () { yield* entries.keys(); },
    removeEntry: async (name, options) => {
      assert.deepEqual(options, { recursive: true });
      assert.ok(entries.delete(name));
    },
  };
  const navigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: { storage: { getDirectory: async () => root } },
  });
  try {
    await imageSmoke.clearOriginOpfs({ evaluate: (fn) => fn() });
    assert.equal(entries.size, 0);
  } finally {
    Object.defineProperty(globalThis, 'navigator', navigator);
  }
});
