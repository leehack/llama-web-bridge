#!/usr/bin/env node
// The stable-diffusion.cpp provenance of a release: the manifest's
// `stable_diffusion` block and the checks that bind it to a
// stable-diffusion-native release.
//
// The SD core builds the upstream commit that a stable-diffusion-native release
// names (stable_diffusion_cpp.version). The bridge uses nothing else from that
// release, so the dispatcher supplies its tag and the SHA-256 of its
// manifest.json, and the candidate and publication runs verify both against the
// release before the block is written or published.

import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { isDeepStrictEqual } from 'node:util';

import { parsePin } from '../build/stable_diffusion_cpp_pin.mjs';
import {
  ArgparseExit, SystemExitError, parseCommandLine, progName, runCli,
} from './cli.mjs';
import {
  ContractError, parseReleaseTag, requireSha256, strictJsonLoads,
} from './contract.mjs';

export const SD_NATIVE_REPOSITORY = 'leehack/stable-diffusion-native';
export const SD_UPSTREAM_REPOSITORY = 'leejet/stable-diffusion.cpp';
export const PIN_PATH = 'stable_diffusion_cpp.version';
export const SERIES_PATH = 'patches/stable-diffusion.cpp/series.json';
export const BLOCK_KEYS = Object.freeze([
  'native_repository',
  'native_release_tag',
  'native_manifest_sha256',
  'native_commit',
  'upstream_repository',
  'upstream_tag',
  'upstream_commit',
  'ggml_commit',
  'patches',
]);

const COMMIT_RE = /^[0-9a-f]{40}$/u;
const UPSTREAM_TAG_RE = /^master-[0-9]+-([0-9a-f]{7})$/u;
const PATCH_FILE_RE = /^[0-9]{4}-[a-z0-9][a-z0-9-]*\.patch$/u;

const repr = (value) => JSON.stringify(value) ?? String(value);
const isObject = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);

function requireThat(condition, message) {
  if (!condition) throw new ContractError(message);
}

function requireCommit(value, field) {
  requireThat(typeof value === 'string' && COMMIT_RE.test(value), `${field} must be a lowercase full 40-character commit SHA`);
  return value;
}

function requirePatches(value, field) {
  requireThat(Array.isArray(value) && value.every((name) => typeof name === 'string' && PATCH_FILE_RE.test(name))
    && new Set(value).size === value.length, `${field} must be a list of distinct NNNN-name.patch file names`);
  return value;
}

function readText(file, label) {
  try {
    return readFileSync(file, 'utf8');
  } catch (error) {
    throw new ContractError(`could not read ${label}: ${error.message}`, { cause: error });
  }
}

// The pin and the carried patch series at a bridge source checkout.
export function readSource(sourceDir) {
  requireThat(typeof sourceDir === 'string' && sourceDir !== '', 'a bridge source directory is required');
  let pin;
  try {
    pin = parsePin(readText(path.join(sourceDir, PIN_PATH), PIN_PATH));
  } catch (error) {
    if (error instanceof ContractError) throw error;
    throw new ContractError(error.message, { cause: error });
  }
  const series = strictJsonLoads(readText(path.join(sourceDir, SERIES_PATH), SERIES_PATH), SERIES_PATH);
  requireThat(isObject(series) && Array.isArray(series.patches) && series.patches.every(isObject),
    `${SERIES_PATH} must hold a patches list`);
  const patches = requirePatches(series.patches.map((patch) => patch.file), `${SERIES_PATH} patch files`);
  return { pin, patches };
}

// The manifest block for a verified stable-diffusion-native release and the
// source the core was built from.
export function stableDiffusionBlock({ pin, patches }, { nativeReleaseTag, nativeManifestSha256, nativeCommit }) {
  requireThat(nativeReleaseTag === pin.stable_diffusion_native_tag,
    `stable-diffusion-native release ${repr(nativeReleaseTag)} differs from ${PIN_PATH} (${repr(pin.stable_diffusion_native_tag)})`);
  return validateBlock({
    native_repository: SD_NATIVE_REPOSITORY,
    native_release_tag: nativeReleaseTag,
    native_manifest_sha256: nativeManifestSha256,
    native_commit: nativeCommit,
    upstream_repository: SD_UPSTREAM_REPOSITORY,
    upstream_tag: pin.upstream_tag,
    upstream_commit: pin.upstream_commit,
    ggml_commit: pin.ggml_commit,
    patches: [...patches],
  });
}

// A manifest's `stable_diffusion` block on its own: exact fields and formats.
// What it must equal is checked where the source and the native release are
// at hand (verifyCandidateBlock).
export function validateBlock(block) {
  const label = 'manifest stable_diffusion';
  requireThat(isObject(block), `${label} must be a JSON object`);
  const keys = Object.keys(block);
  requireThat(keys.length === BLOCK_KEYS.length && BLOCK_KEYS.every((key) => Object.hasOwn(block, key)),
    `${label} has missing or unexpected fields`);
  requireThat(block.native_repository === SD_NATIVE_REPOSITORY, `${label} native_repository must be ${SD_NATIVE_REPOSITORY}`);
  requireThat(block.upstream_repository === SD_UPSTREAM_REPOSITORY, `${label} upstream_repository must be ${SD_UPSTREAM_REPOSITORY}`);
  requireThat(typeof block.native_release_tag === 'string', `${label} native_release_tag must be a string`);
  parseReleaseTag(block.native_release_tag);
  requireSha256(block.native_manifest_sha256, `${label} native_manifest_sha256`);
  requireCommit(block.native_commit, `${label} native_commit`);
  requireCommit(block.upstream_commit, `${label} upstream_commit`);
  requireCommit(block.ggml_commit, `${label} ggml_commit`);
  const tag = typeof block.upstream_tag === 'string' ? UPSTREAM_TAG_RE.exec(block.upstream_tag) : null;
  requireThat(tag !== null && block.upstream_commit.startsWith(tag[1]),
    `${label} upstream_tag must be master-N-<short commit> naming upstream_commit`);
  requirePatches(block.patches, `${label} patches`);
  return block;
}

// The dispatcher's stable-diffusion-native inputs, before any network request.
export function validateNativeRequest({ nativeReleaseTag, manifestSha256, source }) {
  requireSha256(manifestSha256, 'stable_diffusion_native_manifest_sha256');
  parseReleaseTag(nativeReleaseTag);
  requireThat(nativeReleaseTag === source.pin.stable_diffusion_native_tag,
    `stable-diffusion-native release ${repr(nativeReleaseTag)} differs from ${PIN_PATH} (${repr(source.pin.stable_diffusion_native_tag)})`);
  return { native_release_tag: nativeReleaseTag };
}

// Verify a stable-diffusion-native release against the dispatcher's tag and
// manifest digest and the bridge source's pin: the manifest.json bytes, the
// GitHub release record for them, the tag commit, and the upstream commit.
export function validateNativeRelease({ manifestBytes, release, manifestSha256, nativeReleaseTag, nativeTagCommit, source }) {
  validateNativeRequest({ nativeReleaseTag, manifestSha256, source });
  requireCommit(nativeTagCommit, 'stable_diffusion_native_tag_commit');
  const { pin } = source;

  const digest = createHash('sha256').update(manifestBytes).digest('hex');
  requireThat(digest === manifestSha256,
    `stable-diffusion-native manifest SHA-256 mismatch: expected ${manifestSha256}, got ${digest}`);

  requireThat(isObject(release) && release.tag_name === nativeReleaseTag && release.draft === false,
    'stable-diffusion-native GitHub release identity/draft state is not canonical');
  const records = Array.isArray(release.assets) ? release.assets.filter((asset) => asset?.name === 'manifest.json') : [];
  requireThat(records.length === 1, 'stable-diffusion-native GitHub release must carry exactly one manifest.json');
  const [record] = records;
  requireThat(record.state === 'uploaded' && record.digest === `sha256:${digest}` && record.size === manifestBytes.length,
    'stable-diffusion-native manifest.json bytes do not match the GitHub release digest/size');

  let text;
  try {
    text = new TextDecoder('utf-8', { fatal: true }).decode(manifestBytes);
  } catch (error) {
    throw new ContractError(`could not read stable-diffusion-native manifest: ${error.message}`, { cause: error });
  }
  const manifest = strictJsonLoads(text, 'stable-diffusion-native manifest');
  requireThat(isObject(manifest), 'stable-diffusion-native manifest root must be a JSON object');
  requireThat(manifest.schemaVersion === 1 && manifest.package === 'stable-diffusion-native',
    'stable-diffusion-native manifest must be schemaVersion 1 of package stable-diffusion-native');
  requireThat(manifest.tag === nativeReleaseTag,
    `stable-diffusion-native manifest tag ${repr(manifest.tag)} does not match release ${repr(nativeReleaseTag)}`);
  const { source: nativeSource, upstream } = manifest;
  requireThat(isObject(nativeSource) && nativeSource.repository === SD_NATIVE_REPOSITORY,
    `stable-diffusion-native manifest source repository must be ${SD_NATIVE_REPOSITORY}`);
  const nativeCommit = requireCommit(nativeSource.commit, 'stable-diffusion-native manifest source commit');
  requireThat(nativeCommit === nativeTagCommit,
    'resolved stable-diffusion-native release tag commit does not match the manifest source commit');
  requireThat(isObject(upstream) && upstream.repository === SD_UPSTREAM_REPOSITORY,
    `stable-diffusion-native manifest upstream repository must be ${SD_UPSTREAM_REPOSITORY}`);
  requireThat(upstream.commit === pin.upstream_commit,
    `stable-diffusion-native manifest upstream commit ${repr(upstream.commit)} differs from ${PIN_PATH} (${pin.upstream_commit})`);
  return { native_release_tag: nativeReleaseTag, native_commit: nativeCommit, upstream_commit: pin.upstream_commit };
}

// Require a candidate manifest's block to be exactly the one this source and
// verified native release produce.
export function verifyCandidateBlock(manifest, source, native) {
  requireThat(isObject(manifest), 'candidate manifest root must be a JSON object');
  const actual = validateBlock(manifest.stable_diffusion);
  const expected = stableDiffusionBlock(source, native);
  for (const key of BLOCK_KEYS) {
    requireThat(isDeepStrictEqual(actual[key], expected[key]),
      `candidate manifest stable_diffusion ${key} mismatch: expected ${repr(expected[key])}, got ${repr(actual[key])}`);
  }
  return actual;
}

const required = (flag, type = 'str') => ({ flag, required: true, type });

export const COMMANDS = Object.freeze({
  'validate-native-request': {
    options: [
      required('--native-release-tag'),
      required('--manifest-sha256'),
      required('--source-dir', 'path'),
    ],
  },
  'validate-native-release': {
    options: [
      required('--manifest', 'path'),
      required('--release-json', 'path'),
      required('--manifest-sha256'),
      required('--native-release-tag'),
      required('--native-tag-commit'),
      required('--source-dir', 'path'),
    ],
  },
  'verify-candidate': {
    options: [
      required('--candidate-manifest', 'path'),
      required('--native-release-tag'),
      required('--native-manifest-sha256'),
      required('--native-commit'),
      required('--source-dir', 'path'),
    ],
  },
});

function runCommand(command, args, write) {
  const source = readSource(args.sourceDir);
  if (command === 'validate-native-request') {
    write(`${JSON.stringify(validateNativeRequest({
      nativeReleaseTag: args.nativeReleaseTag,
      manifestSha256: args.manifestSha256,
      source,
    }))}\n`);
  } else if (command === 'validate-native-release') {
    let manifestBytes;
    try {
      manifestBytes = readFileSync(args.manifest);
    } catch (error) {
      throw new ContractError(`could not read stable-diffusion-native manifest: ${error.message}`, { cause: error });
    }
    const release = strictJsonLoads(readText(args.releaseJson, 'stable-diffusion-native GitHub release'), 'stable-diffusion-native GitHub release');
    write(`${JSON.stringify(validateNativeRelease({
      manifestBytes,
      release,
      manifestSha256: args.manifestSha256,
      nativeReleaseTag: args.nativeReleaseTag,
      nativeTagCommit: args.nativeTagCommit,
      source,
    }))}\n`);
  } else {
    const manifest = strictJsonLoads(readText(args.candidateManifest, 'candidate manifest'), 'candidate manifest');
    write(`${JSON.stringify(verifyCandidateBlock(manifest, source, {
      nativeReleaseTag: args.nativeReleaseTag,
      nativeManifestSha256: args.nativeManifestSha256,
      nativeCommit: args.nativeCommit,
    }))}\n`);
  }
}

// `error: <message>` and exit status 1 on a contract error.
export function main(argv, write) {
  const { command, args } = parseCommandLine(argv, { prog: progName(import.meta.url), commands: COMMANDS });
  try {
    runCommand(command, args, write);
  } catch (error) {
    if (error instanceof ContractError) throw new SystemExitError(`error: ${error.message}`);
    throw error;
  }
  return 0;
}

export { ArgparseExit };

if (import.meta.main) runCli(main);
