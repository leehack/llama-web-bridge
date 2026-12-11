#!/usr/bin/env node

import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { devNull } from 'node:os';
import path from 'node:path';
import { parseArgs } from 'node:util';

import { applySeries } from './llama_cpp_patches.mjs';
import { resolveEmccVersion } from './verify_emscripten_version.mjs';

const FORMAT = 'llama-web-bridge-build/1';
const DIFF_OPTIONS = [
  '--binary', '--full-index', '--no-color', '--no-ext-diff', '--no-textconv',
  '--no-renames', '--no-relative', '--submodule=short', '--diff-algorithm=myers',
  '--no-indent-heuristic', '--unified=3', '--src-prefix=a/', '--dst-prefix=b/',
  '--inter-hunk-context=0',
];
const VARIANTS = {
  wasm32: 'wasm32,threaded',
  wasm64: 'wasm64,threaded',
  wasm32_st: 'wasm32,single',
  wasm64_st: 'wasm64,single',
};

function digest(bytes) {
  return createHash('sha256').update(bytes).digest('hex').slice(0, 16);
}

function git(root, ...args) {
  const command = [
    '-c', 'core.quotePath=true', '-c', `diff.orderFile=${devNull}`,
    '-c', 'diff.suppressBlankEmpty=false', '-C', root, ...args,
  ];
  const result = spawnSync('git', command, { maxBuffer: Infinity });
  return result.status === 0 ? result.stdout : null;
}

function gitRevision(root) {
  const top = git(root, 'rev-parse', '--show-toplevel');
  if (!top || realpathSync(top.toString().trim()) !== realpathSync(root)) return null;
  const commit = git(root, 'rev-parse', '--verify', 'HEAD^{commit}');
  const diff = git(root, 'diff', ...DIFF_OPTIONS, 'HEAD', '--');
  if (!commit || !diff) return null;
  const revision = commit.toString().trim();
  return diff.length === 0 ? revision : `${revision}+dirty.${digest(diff)}`;
}

function patchesDigest(source, upstream, qualification) {
  const patches = path.join(source, 'patches', 'llama.cpp');
  if (!existsSync(patches)) return 'none';
  const { applied } = applySeries(upstream, patches, { qualification });
  if (!applied.length) return 'none';
  // Multiple patches to one source compile only the last resulting copy.
  const sources = Object.fromEntries(applied.map(({ relative, text }) => [relative, text]));
  return digest(Object.keys(sources).sort().map((name) => `${name}\0${sources[name]}\0`).join(''));
}

export function buildIdentity({ source, upstream, config, compiler, target, options, qualification = false }) {
  const ownerRevision = gitRevision(source);
  const upstreamRevision = gitRevision(upstream);
  const ggml = upstreamRevision && git(upstream, 'rev-parse', '--verify', 'HEAD:ggml');
  if (!ownerRevision || !upstreamRevision || !ggml) return '';

  const fields = {
    owner: ownerRevision,
    'llama.cpp': upstreamRevision,
    ggml: ggml.toString().trim(),
    patches: patchesDigest(source, upstream, qualification),
    config: config || 'none',
    compiler: `emcc-${compiler}`,
    target,
    backends: 'cpu,webgpu',
    options: digest(JSON.stringify([...options].sort())),
  };
  for (const [name, value] of Object.entries(fields)) {
    if (!value || /[^A-Za-z0-9._+,-]/.test(value)) throw new Error(`invalid build identity ${name}`);
  }
  return [FORMAT, ...Object.entries(fields).map(([key, value]) => `${key}=${value}`)].join(';');
}

export function writeHeader(output, identity) {
  const text = `#pragma once\n#define LLAMADART_WEBGPU_BUILD_IDENTITY "${identity}"\n`;
  if (existsSync(output) && readFileSync(output, 'utf8') === text) return;
  mkdirSync(path.dirname(output), { recursive: true });
  writeFileSync(output, text);
}

export function verifyWasmIdentity(wasm, { owner, commit, compiler, variant }) {
  const target = Object.hasOwn(VARIANTS, variant) ? VARIANTS[variant] : undefined;
  if (!target) throw new Error('unknown WebGPU core variant');
  if (!wasm.subarray(0, 8).equals(Buffer.from([0, 97, 115, 109, 1, 0, 0, 0]))) {
    throw new Error('expected a Wasm module');
  }
  const prefix = `${FORMAT};`;
  const identities = [];
  for (let start = wasm.indexOf(prefix); start >= 0; start = wasm.indexOf(prefix, start + prefix.length)) {
    const end = wasm.indexOf(0, start);
    if (end >= 0) identities.push(wasm.toString('latin1', start, end));
  }
  if (identities.length !== 1) throw new Error('expected exactly one build identity in Wasm');
  const [identity] = identities;
  const format = /^llama-web-bridge-build\/1;owner=([a-f0-9]{40});llama\.cpp=([a-f0-9]{40});ggml=[a-f0-9]{40};patches=(?:[a-f0-9]{16}|none);config=[A-Za-z0-9._+,-]+;compiler=emcc-([0-9]+\.[0-9]+\.[0-9]+);target=([a-z0-9,]+);backends=cpu,webgpu;options=[a-f0-9]{16}$/;
  const match = format.exec(identity);
  if (!match || match[1] !== owner || match[2] !== commit || match[3] !== compiler || match[4] !== target) {
    throw new Error('Wasm build identity does not match the clean candidate source, compiler and variant');
  }
  return identity;
}

function main([command, ...args]) {
  const writing = command === 'write';
  if (!writing && command !== 'verify') throw new Error('expected write or verify');
  const required = writing ? ['source', 'upstream', 'output', 'target'] : ['wasm', 'owner', 'commit', 'compiler', 'variant'];
  const { values } = parseArgs({
    args,
    options: {
      ...Object.fromEntries(required.map((name) => [name, { type: 'string' }])),
      ...(writing ? {
        config: { type: 'string', default: '' },
        option: { type: 'string', multiple: true, default: [] },
        qualification: { type: 'boolean', default: false },
        'emcc-path': { type: 'string', default: 'emcc' },
      } : {}),
    },
  });
  for (const name of required) {
    if (!values[name]) throw new Error(`missing --${name}`);
  }
  if (writing) {
    const compiler = resolveEmccVersion(values['emcc-path']);
    writeHeader(values.output, buildIdentity({ ...values, compiler, options: values.option }));
  } else {
    console.log(verifyWasmIdentity(readFileSync(values.wasm), values));
  }
}

if (import.meta.main) {
  try {
    main(process.argv.slice(2));
  } catch (error) {
    console.error(`error: ${error.message}`);
    process.exitCode = 1;
  }
}
