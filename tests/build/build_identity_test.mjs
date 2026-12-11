import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, utimesSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import { buildIdentity, verifyWasmIdentity, writeHeader } from '../../scripts/build/build_identity.mjs';

function checkout(root, files) {
  mkdirSync(root, { recursive: true });
  for (const [name, contents] of Object.entries(files)) {
    const file = path.join(root, name);
    mkdirSync(path.dirname(file), { recursive: true });
    writeFileSync(file, contents);
  }
  const git = (...args) => execFileSync('git', ['-C', root, ...args], { encoding: 'utf8' }).trim();
  git('init', '--quiet', '--initial-branch=main');
  git('add', '.');
  const signature = 'Build Fixture <fixture@example.invalid> 946684800 +0000';
  const commit = execFileSync('git', ['-C', root, 'hash-object', '-t', 'commit', '--stdin', '-w'], {
    input: `tree ${git('write-tree')}
author ${signature}
committer ${signature}

fixture
`,
    encoding: 'utf8',
  }).trim();
  git('update-ref', 'HEAD', commit);
  return git('rev-parse', 'HEAD');
}

function fixture(t) {
  const root = mkdtempSync(path.join(os.tmpdir(), 'b389-build-identity-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const source = path.join(root, 'bridge');
  const upstream = path.join(root, 'upstream');
  const owner = checkout(source, { 'bridge.txt': 'bridge\n' });
  const commit = checkout(upstream, { 'ggml/fixture.cpp': 'int fixture = 0;\n' });
  return { root, source, upstream, owner, commit, options: ['MEM64=OFF', 'PTHREADS=ON'],
    config: 'Release', compiler: '6.0.8', target: 'wasm32,threaded' };
}

test('clean build identity is stable across checkout directories and option ordering', (t) => {
  const first = fixture(t);
  const second = fixture(t);
  const identity = buildIdentity(first);
  assert.match(identity, new RegExp(
    `^llama-web-bridge-build/1;owner=${first.owner};llama.cpp=${first.commit};ggml=[a-f0-9]{40};patches=none;`
    + 'config=Release;compiler=emcc-6\\.0\\.8;target=wasm32,threaded;backends=cpu,webgpu;options=[a-f0-9]{16}$',
  ));
  assert.equal(buildIdentity({ ...second, options: second.options.toReversed() }), identity);
  assert.notEqual(buildIdentity({ ...first, options: ['MEM64=OFF', 'PTHREADS=OFF'] }), identity);
});

test('tracked changes identify each dirty checkout independently', (t) => {
  const { source, upstream, ...options } = fixture(t);
  writeFileSync(path.join(source, 'bridge.txt'), 'bridge changed\n');
  writeFileSync(path.join(upstream, 'ggml/fixture.cpp'), 'int fixture = 1;\n');
  assert.match(buildIdentity({ source, upstream, ...options }),
    /;owner=[a-f0-9]{40}\+dirty\.[a-f0-9]{16};llama\.cpp=[a-f0-9]{40}\+dirty\.[a-f0-9]{16};ggml=/);
});

test('non-git and nested source directories are unidentified', (t) => {
  const args = fixture(t);
  assert.equal(buildIdentity({ ...args, source: args.root }), '');
  assert.equal(buildIdentity({ ...args, upstream: path.join(args.upstream, 'ggml') }), '');
});

test('build identity fields reject paths and special characters', (t) => {
  const args = fixture(t);
  for (const config of ['a/b', 'x:y', 'with space', 'x";bad=1', 'Release\n']) {
    assert.throws(() => buildIdentity({ ...args, config }), /invalid build identity config/);
  }
});

test('identity records the patched source and rewrites the header only when needed', (t) => {
  const args = fixture(t);
  const patches = path.join(args.source, 'patches', 'llama.cpp');
  mkdirSync(patches, { recursive: true });
  const patchName = '0001-fixture.patch';
  const marker = 'llamadart_fixture_marker';
  writeFileSync(path.join(patches, 'series.json'), JSON.stringify({ patches: [{
    file: patchName, target: 'ggml-base', wasm_marker: marker,
    tracking: 'https://github.com/leehack/llama-web-bridge/issues/389',
    upstream: 'https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/fixture.cpp#L1',
  }] }));
  const patch = (value) => [
    'diff --git a/ggml/fixture.cpp b/ggml/fixture.cpp', '--- a/ggml/fixture.cpp',
    '+++ b/ggml/fixture.cpp', '@@ -1 +1 @@', '-int fixture = 0;',
    `+int ${marker} = ${value};`, '',
  ].join('\n');
  writeFileSync(path.join(patches, patchName), patch(1));
  const first = buildIdentity(args);
  assert.match(first, /;patches=[a-f0-9]{16};/);
  writeFileSync(path.join(patches, patchName), patch(2));
  const second = buildIdentity(args);
  assert.notEqual(second, first);

  const output = path.join(args.root, 'generated', 'identity.h');
  writeHeader(output, first);
  const timestamp = new Date('2000-01-01T00:00:00Z');
  utimesSync(output, timestamp, timestamp);
  writeHeader(output, first);
  assert.equal(statSync(output).mtimeMs, timestamp.getTime());
  writeHeader(output, second);
  assert.ok(readFileSync(output, 'utf8').includes(second));
});

test('candidate rejects missing, dirty, ambiguous, or mismatched embedded identities', (t) => {
  const args = fixture(t);
  const expected = { ...args, variant: 'wasm32' };
  const identity = buildIdentity(args);
  const embedded = (value) => Buffer.from(`\0asm\x01\0\0\0${value}\0`, 'latin1');
  assert.equal(verifyWasmIdentity(embedded(identity), expected), identity);
  assert.throws(() => verifyWasmIdentity(embedded(''), expected), /one build identity/);
  assert.throws(() => verifyWasmIdentity(embedded(`${identity}\0${identity}`), expected), /one build identity/);
  for (const value of [
    identity.replace(args.owner, `${args.owner}+dirty.0123456789abcdef`),
    identity.replace(args.owner, '0'.repeat(40)),
    identity.replace(args.commit, '0'.repeat(40)),
    identity.replace('emcc-6.0.8', 'emcc-6.0.9'),
    identity.replace('wasm32,threaded', 'wasm64,threaded'),
  ]) {
    assert.throws(() => verifyWasmIdentity(embedded(value), expected), /does not match/);
  }
});
