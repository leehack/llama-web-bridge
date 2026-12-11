#!/usr/bin/env node
// Static checks for the publication-safety invariants of the CI, candidate,
// qualification and publication workflows: permissions,
// immutability, environment gates, publication PAT handling, model and
// toolchain pins, fail-closed guards, first-attempt-only runs, artifact
// download by immutable ID, and that CI runs the contract tests.
//
// It checks facts, not wording: workflows are parsed with `yaml`, and commands
// are looked for in resolved `run` scripts, so indentation, comments and step
// names may change freely unless a check names a step as an anchor.

import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

import { isMap, isScalar, parse as parseYaml, parseDocument } from 'yaml';

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');

const WORKFLOWS = {
  ci: '.github/workflows/ci.yml',
  candidate: '.github/workflows/bridge_candidate.yml',
  qualification: '.github/workflows/bridge_qualification.yml',
  publish: '.github/workflows/publish_assets.yml',
  publishNpm: '.github/workflows/publish_npm.yml',
};

// ---------------------------------------------------------------------------
// Model pins
// ---------------------------------------------------------------------------

// These files hand-copy the model/projector SHA-256 pins. A rotation that misses
// one leaves CI green while a contributor hits an opaque checksum failure -- or,
// for bridge_candidate.yml, while the candidate job that consumes the pins fails.
// publish_assets.yml neither builds nor smokes anything, so it holds no pins.
export const MODEL_SHA_PIN_FILES = ['CONTRIBUTING.md', WORKFLOWS.ci, WORKFLOWS.candidate];
export const EXPECTED_MODEL_SHA_PIN_COUNT = 7;
const SHA256_HEX = /(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])/g;
// A pin is a 64-hex literal introduced by a `--<name>-sha256` smoke CLI flag or a
// `*_SHA256:` workflow env key, joined to it by spacing, `=`, quotes, or a shell
// line continuation. A bare newline never joins the two, so an empty env value
// cannot adopt the next 64-hex line. Any other 64-hex literal is reported and
// skipped, never compared as a model pin. Without the m flag `$` is the end of
// the input, like Python's `\Z`.
const MODEL_SHA_PIN_MARKER = /(--[A-Za-z0-9][A-Za-z0-9-]*-sha256|_SHA256:)(?:[ \t="'`]|\\\r?\n)+$/;
// The set check above is role-blind: swapping two pins between roles inside one
// file keeps every value present and passes. Both workflows name the role in
// the env key, and every workflow pin is compared against EXPECTED_MODEL_PINS
// in scripts/release/qualification.mjs, which every attestation's model_pins
// must equal, so a swap applied identically everywhere still fails.
// CONTRIBUTING.md's bare `--model-sha256` / `--mmproj-sha256` flags carry no
// role; it lives in the `--model-url` / `--model-path` / `--mmproj-path` value
// beside each flag, which names a distinct model or projector file.
export const WORKFLOW_MODEL_SHA_PIN_FILES = [WORKFLOWS.ci, WORKFLOWS.candidate];
const WORKFLOW_MODEL_SHA_PIN_ASSIGNMENT = /^[ \t]*([A-Z][A-Z0-9_]*_SHA256):[ \t]*["']?([0-9a-fA-F]{64})["']?[ \t]*$/gm;
// bridge_qualification.yml hand-copies its own five-role subset: the speech,
// TTS and audio inputs the heavy gates download. Without the roster a dropped
// `<ROLE>_URL` + `<ROLE>_SHA256` pair would pass, because ci.yml still binds the
// canonical role. Its speech audio pin is the eighth role, documented in no
// command block, which is why the canonical map holds eight names against
// EXPECTED_MODEL_SHA_PIN_COUNT.
export const MODEL_PIN_ROLE_FILES = [WORKFLOWS.ci, WORKFLOWS.candidate, WORKFLOWS.qualification];
export const QUALIFICATION_MODEL_PIN_FILE = WORKFLOWS.qualification;
export const QUALIFICATION_MODEL_PIN_ROLES = [
  'LLAMA_WEBGPU_SPEECH_AUDIO_SHA256',
  'LLAMA_WEBGPU_SPEECH_MMPROJ_SHA256',
  'LLAMA_WEBGPU_SPEECH_MODEL_SHA256',
  'LLAMA_WEBGPU_TTS_MMPROJ_SHA256',
  'LLAMA_WEBGPU_TTS_MODEL_SHA256',
];
// The canonical name of a role does not follow mechanically from its env key:
// LLAMA_WEBGPU_SMOKE_MODEL_SHA256 is state_smoke_model_sha256. Mutable, so a
// test can add a name and remove it again.
export const CANONICAL_MODEL_PIN_NAMES = {
  LLAMA_WEBGPU_MULTIMODAL_MMPROJ_SHA256: 'multimodal_mmproj_sha256',
  LLAMA_WEBGPU_MULTIMODAL_MODEL_SHA256: 'multimodal_model_sha256',
  LLAMA_WEBGPU_SMOKE_MODEL_SHA256: 'state_smoke_model_sha256',
  LLAMA_WEBGPU_SPEECH_AUDIO_SHA256: 'speech_audio_sha256',
  LLAMA_WEBGPU_SPEECH_MMPROJ_SHA256: 'speech_mmproj_sha256',
  LLAMA_WEBGPU_SPEECH_MODEL_SHA256: 'speech_model_sha256',
  LLAMA_WEBGPU_TTS_MMPROJ_SHA256: 'tts_mmproj_sha256',
  LLAMA_WEBGPU_TTS_MODEL_SHA256: 'tts_model_sha256',
};
const MODEL_URL_ASSIGNMENT = /^[ \t]*(LLAMA_WEBGPU_[A-Z0-9_]*)_URL:[ \t]*["']?(\S+?)["']?(?:[ \t]+#[^\n]*)?[ \t]*$/gm;
const HUGGING_FACE_REVISION_SEGMENT = /\/resolve\/([^/]+)\//;
const IMMUTABLE_REVISION = /^[0-9a-f]{40}$/;
// These three roles resolve through the mutable `main` branch of a third-party
// repository, so the pinned SHA gates the bytes but names no retrievable
// revision once upstream moves. Listing them keeps a newly introduced mutable
// URL from joining them unnoticed.
export const MUTABLE_REVISION_MODEL_URL_ROLES = [
  'LLAMA_WEBGPU_MULTIMODAL_MMPROJ',
  'LLAMA_WEBGPU_MULTIMODAL_MODEL',
  'LLAMA_WEBGPU_SMOKE_MODEL',
];
// The speech audio sample is not a Hugging Face object and carries no revision
// segment at all.
export const UNVERSIONED_MODEL_URL_ROLES = ['LLAMA_WEBGPU_SPEECH_AUDIO'];
const MARKDOWN_MODEL_ROLE_FLAG = /--(?:model-url|model-path|mmproj-path)[ \t]+(\S+)/;
const MARKDOWN_MODEL_PIN_FLAG = /--[A-Za-z0-9][A-Za-z0-9-]*-sha256[ \t]+([0-9a-fA-F]{64})/;
export const EXPECTED_CANONICAL_MODEL_PIN_COUNT = 8;

// Python's str.splitlines() boundaries, so line numbers match the Python tools.
const LINE_BREAKS = '\\n\\r\\v\\f\\x1c\\x1d\\x1e\\x85\\u2028\\u2029';
const LINE_BREAK = new RegExp(`\\r\\n|[${LINE_BREAKS}]`);
const LINE_WITH_END = new RegExp(`[^${LINE_BREAKS}]*(?:\\r\\n|[${LINE_BREAKS}])|[^${LINE_BREAKS}]+$`, 'g');

function splitLines(text) {
  const lines = text.split(LINE_BREAK);
  if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
  return lines;
}

function lineNumberAt(content, index) {
  let line = 1;
  for (let i = content.indexOf('\n'); i !== -1 && i < index; i = content.indexOf('\n', i + 1)) line += 1;
  return line;
}

const sorted = (values) => [...values].sort();
const sameList = (left, right) => left.length === right.length && left.every((value, i) => value === right[i]);
const has = (object, key) => Object.prototype.hasOwnProperty.call(object, key);

// The qualification module whose EXPECTED_MODEL_PINS every pin is checked
// against.
export const QUALIFICATION_MODULE = 'scripts/release/qualification.mjs';

/**
 * Reads EXPECTED_MODEL_PINS from scripts/release/qualification.mjs: its
 * `export const NAME_SHA256 = '<hex>';` constants and the
 * `export const EXPECTED_MODEL_PINS = Object.freeze({ role: NAME_SHA256, ... });`
 * literal naming them. Throws unless it resolves exactly eight distinct
 * names, each to a 64-hex constant.
 */
export function parseExpectedModelPins(source) {
  const constants = new Map();
  const constant = /^export[ \t]+const[ \t]+([A-Z][A-Z0-9_]*_SHA256)[ \t]*=[ \t]*(['"])([0-9a-fA-F]{64})\2[ \t]*;[ \t]*$/gm;
  for (const match of source.matchAll(constant)) {
    if (constants.has(match[1])) throw new Error(`qualification.mjs defines ${match[1]} twice`);
    constants.set(match[1], match[3]);
  }
  const blocks = [...source.matchAll(/^export[ \t]+const[ \t]+EXPECTED_MODEL_PINS[ \t]*=[ \t]*Object\.freeze\([ \t]*\{([^}]*)\}[ \t]*\)[ \t]*;/gm)];
  if (blocks.length === 0) throw new Error('qualification.mjs has no export const EXPECTED_MODEL_PINS = Object.freeze({...}); literal');
  if (blocks.length > 1) throw new Error('qualification.mjs defines EXPECTED_MODEL_PINS twice');
  const body = blocks[0][1].replace(/\/\/[^\n]*/g, '');
  const entry = /(?:([a-z0-9_]+)|(['"])([a-z0-9_]+)\2)\s*:\s*([A-Z][A-Z0-9_]*)\s*(?:,|$)/g;
  const leftover = body.replace(entry, '').trim();
  if (leftover) throw new Error(`EXPECTED_MODEL_PINS has an entry this reader cannot resolve: ${leftover.split('\n')[0]}`);
  const pins = {};
  for (const [, bare, , quoted, reference] of body.matchAll(entry)) {
    const name = bare ?? quoted;
    if (has(pins, name)) throw new Error(`EXPECTED_MODEL_PINS names ${name} twice`);
    if (!constants.has(reference)) {
      throw new Error(`EXPECTED_MODEL_PINS maps ${name} to ${reference}, which is not a 64-hex constant`);
    }
    pins[name] = constants.get(reference);
  }
  const found = Object.keys(pins).length;
  if (found !== EXPECTED_CANONICAL_MODEL_PIN_COUNT) {
    throw new Error(`EXPECTED_MODEL_PINS declares ${found} pins, expected ${EXPECTED_CANONICAL_MODEL_PIN_COUNT}`);
  }
  return pins;
}

let expectedModelPinsError = '';
function loadExpectedModelPins() {
  try {
    return parseExpectedModelPins(fs.readFileSync(path.join(ROOT, QUALIFICATION_MODULE), 'utf8'));
  } catch (error) {
    expectedModelPinsError = `cannot read EXPECTED_MODEL_PINS from ${QUALIFICATION_MODULE}: ${error.message}`;
    return {};
  }
}
export const EXPECTED_MODEL_PINS = Object.freeze(loadExpectedModelPins());

export function extractModelShaPins(relativePath, content, errors) {
  const pins = [];
  for (const match of content.matchAll(SHA256_HEX)) {
    if (!MODEL_SHA_PIN_MARKER.test(content.slice(0, match.index))) {
      errors.push(
        `${relativePath}:${lineNumberAt(content, match.index)} has 64-hex literal ${match[0]} that is not a `
        + '--<name>-sha256 argument or a *_SHA256 workflow env value; the model '
        + 'pin consistency check only understands model pins',
      );
      continue;
    }
    pins.push(match[0]);
  }
  const duplicates = sorted(new Set(pins.filter((pin, i) => pins.indexOf(pin) !== i)));
  if (duplicates.length > 0) {
    errors.push(
      `${relativePath} repeats model SHA-256 pin(s) ${duplicates.join(', ')}; `
      + 'each pinned model/projector must appear exactly once per file',
    );
  }
  if (pins.length !== EXPECTED_MODEL_SHA_PIN_COUNT) {
    errors.push(
      `${relativePath} declares ${pins.length} model SHA-256 pins, expected `
      + `${EXPECTED_MODEL_SHA_PIN_COUNT}; update EXPECTED_MODEL_SHA_PIN_COUNT in `
      + 'scripts/ci/verify_ci_reliability.mjs when the pinned model set changes',
    );
  }
  return new Set(pins);
}

export function requireIdenticalModelShaPins(pinsByFile, errors) {
  const entries = Object.entries(pinsByFile);
  if (new Set(entries.map(([, pins]) => sorted(pins).join(','))).size <= 1) return;
  const reported = errors.length;
  for (const [relativePath, pins] of entries) {
    const others = entries.filter(([other]) => other !== relativePath).map(([, other]) => other);
    if (others.length === 0) continue;
    const unique = sorted([...pins].filter((pin) => others.every((other) => !other.has(pin))));
    const missing = sorted([...others[0]].filter((pin) => others.every((other) => other.has(pin)) && !pins.has(pin)));
    if (unique.length === 0 && missing.length === 0) continue;
    const details = [];
    if (unique.length > 0) details.push(`only in this file: ${unique.join(', ')}`);
    if (missing.length > 0) details.push(`present everywhere else but missing here: ${missing.join(', ')}`);
    errors.push(
      `${relativePath} model SHA-256 pins diverge (${details.join('; ')}); `
      + `every pin must be byte-identical across ${MODEL_SHA_PIN_FILES.join(', ')}`,
    );
  }
  if (errors.length === reported) {
    errors.push(
      `model SHA-256 pins differ across ${MODEL_SHA_PIN_FILES.join(', ')} with partially overlapping sets: `
      + entries.map(([file, pins]) => `${file}=[${sorted(pins).join(', ')}]`).join('; '),
    );
  }
}

export function extractModelShaPinRoles(relativePath, content, errors) {
  const roles = {};
  for (const match of content.matchAll(WORKFLOW_MODEL_SHA_PIN_ASSIGNMENT)) {
    const [, key, pin] = match;
    if (has(roles, key)) {
      errors.push(
        `${relativePath}:${lineNumberAt(content, match.index)} redefines model SHA-256 env key ${key} `
        + `(was ${roles[key]}, now ${pin}); each role must be declared once`,
      );
    }
    roles[key] = pin;
  }
  return roles;
}

export function requireCompleteWorkflowModelShaPinRoles(relativePath, roles, errors) {
  const declared = Object.keys(roles).length;
  if (declared !== EXPECTED_MODEL_SHA_PIN_COUNT) {
    errors.push(
      `${relativePath} declares ${declared} role-bearing model SHA-256 env keys, expected `
      + `${EXPECTED_MODEL_SHA_PIN_COUNT}; every pin must be a literal \`<ROLE>_SHA256: <64-hex>\` `
      + 'assignment so the role-to-hash check can compare it across workflows',
    );
  }
}

export function requireQualificationModelShaPinRoles(roles, errors) {
  const declared = sorted(Object.keys(roles));
  const expected = sorted(QUALIFICATION_MODEL_PIN_ROLES);
  if (!sameList(declared, expected)) {
    errors.push(
      `${QUALIFICATION_MODEL_PIN_FILE} declares model SHA-256 env keys ${declared.join(', ') || 'none'}, `
      + `expected ${expected.join(', ')}; the heavy gates download every one of them, so a dropped `
      + 'role would run them against an unpinned file',
    );
  }
}

export function requireIdenticalWorkflowModelShaPinRoles(rolesByFile, errors) {
  const [basePath, ...otherPaths] = Object.keys(rolesByFile);
  const base = rolesByFile[basePath];
  for (const otherPath of otherPaths) {
    const other = rolesByFile[otherPath];
    for (const key of sorted(new Set([...Object.keys(base), ...Object.keys(other)]))) {
      const basePin = has(base, key) ? base[key] : 'absent';
      const otherPin = has(other, key) ? other[key] : 'absent';
      if (basePin !== otherPin) {
        errors.push(
          `model SHA-256 env key ${key} is bound to ${basePin} in ${basePath} but to ${otherPin} `
          + `in ${otherPath}; each role must carry the same pin in both workflows because every `
          + 'SHA is paired with a role-specific model URL',
        );
      }
    }
  }
}

export function modelFileName(urlOrPath) {
  const trimmed = urlOrPath.split('?', 1)[0].split('#', 1)[0].replace(/\/+$/, '');
  return trimmed.slice(trimmed.lastIndexOf('/') + 1);
}

export function extractModelUrls(relativePath, content, errors) {
  const urls = {};
  for (const match of content.matchAll(MODEL_URL_ASSIGNMENT)) {
    const [, role, url] = match;
    if (has(urls, role)) {
      errors.push(
        `${relativePath}:${lineNumberAt(content, match.index)} redefines model URL env key `
        + `${role}_URL (was ${urls[role]}, now ${url}); each role must be declared once`,
      );
    }
    urls[role] = url;
  }
  return urls;
}

export function requireCanonicalModelShaPins(rolesByFile, errors) {
  const unmapped = sorted(new Set(Object.values(CANONICAL_MODEL_PIN_NAMES)))
    .filter((name) => !has(EXPECTED_MODEL_PINS, name));
  if (unmapped.length > 0) {
    errors.push(
      `CANONICAL_MODEL_PIN_NAMES maps to canonical pin name(s) ${unmapped.join(', ')} `
      + `that EXPECTED_MODEL_PINS in ${QUALIFICATION_MODULE} does not declare`,
    );
  }
  const covered = new Set();
  for (const relativePath of sorted(Object.keys(rolesByFile))) {
    const roles = rolesByFile[relativePath];
    for (const key of sorted(Object.keys(roles))) {
      if (!has(CANONICAL_MODEL_PIN_NAMES, key)) {
        errors.push(
          `${relativePath} binds model SHA-256 env key ${key} that CANONICAL_MODEL_PIN_NAMES does `
          + `not name; add the role there and to EXPECTED_MODEL_PINS in ${QUALIFICATION_MODULE} so the `
          + 'pin is compared against a canonical value',
        );
        continue;
      }
      const name = CANONICAL_MODEL_PIN_NAMES[key];
      covered.add(name);
      const expected = has(EXPECTED_MODEL_PINS, name) ? EXPECTED_MODEL_PINS[name] : 'absent';
      if (roles[key] !== expected) {
        errors.push(
          `${relativePath} binds ${key} to ${roles[key]} but canonical ${name} is ${expected}; `
          + `every workflow copy must equal the pin ${QUALIFICATION_MODULE} checks the `
          + 'attestation against, so a role swap repeated across workflows still fails here',
        );
      }
    }
  }
  const missing = sorted(Object.keys(EXPECTED_MODEL_PINS)).filter((name) => !covered.has(name));
  if (missing.length > 0) {
    errors.push(
      `canonical model pin(s) ${missing.join(', ')} are declared in `
      + `EXPECTED_MODEL_PINS in ${QUALIFICATION_MODULE} but bound by no <ROLE>_SHA256 env key in `
      + MODEL_PIN_ROLE_FILES.join(', '),
    );
  }
}

export function requirePairedModelUrlsAndPins(urlsByFile, rolesByFile, errors) {
  for (const relativePath of sorted(Object.keys(urlsByFile))) {
    const urls = urlsByFile[relativePath];
    const roles = rolesByFile[relativePath];
    const unpinned = sorted(Object.keys(urls)).filter((role) => !has(roles, `${role}_SHA256`));
    if (unpinned.length > 0) {
      errors.push(
        `${relativePath} declares model URL env key(s) ${unpinned.map((role) => `${role}_URL`).join(', ')} `
        + 'with no matching <ROLE>_SHA256 pin; an unpinned download is never checksum-verified',
      );
    }
    const undownloaded = sorted(Object.keys(roles)).filter((key) => !has(urls, key.replace(/_SHA256$/, '')));
    if (undownloaded.length > 0) {
      errors.push(
        `${relativePath} declares model SHA-256 env key(s) ${undownloaded.join(', ')} with no `
        + 'matching <ROLE>_URL; a pin with no URL beside it cannot be checked for role parity',
      );
    }
  }
}

export function requireIdenticalModelUrls(urlsByFile, errors) {
  const roles = sorted(new Set(Object.values(urlsByFile).flatMap((urls) => Object.keys(urls))));
  for (const role of roles) {
    const bound = sorted(Object.keys(urlsByFile))
      .filter((file) => has(urlsByFile[file], role))
      .map((file) => [file, urlsByFile[file][role]]);
    if (new Set(bound.map(([, value]) => value)).size > 1) {
      errors.push(
        `model URL env key ${role}_URL requests different bytes per workflow (`
        + bound.map(([file, value]) => `${value} in ${file}`).join('; ')
        + '); every workflow that downloads a role must request the same object',
      );
    }
  }
}

export function requirePinnedModelUrlRevisions(urlsByFile, errors) {
  const mutable = new Set();
  const unversioned = new Set();
  for (const urls of Object.values(urlsByFile)) {
    for (const [role, url] of Object.entries(urls)) {
      const segment = HUGGING_FACE_REVISION_SEGMENT.exec(url);
      if (segment === null) unversioned.add(role);
      else if (!IMMUTABLE_REVISION.test(segment[1])) mutable.add(role);
    }
  }
  if (!sameList(sorted(mutable), sorted(MUTABLE_REVISION_MODEL_URL_ROLES))) {
    errors.push(
      `model URL env keys resolving through a mutable revision are ${sorted(mutable).join(', ') || 'none'}, `
      + `expected ${sorted(MUTABLE_REVISION_MODEL_URL_ROLES).join(', ')}; update `
      + 'MUTABLE_REVISION_MODEL_URL_ROLES when a role gains or loses an immutable 40-hex revision',
    );
  }
  if (!sameList(sorted(unversioned), sorted(UNVERSIONED_MODEL_URL_ROLES))) {
    errors.push(
      `model URL env keys carrying no revision segment are ${sorted(unversioned).join(', ') || 'none'}, `
      + `expected ${sorted(UNVERSIONED_MODEL_URL_ROLES).join(', ')}; update `
      + 'UNVERSIONED_MODEL_URL_ROLES when a role moves to or from a revisioned host',
    );
  }
}

export function modelFileNameRoles(urlsByFile, errors) {
  const names = {};
  for (const relativePath of sorted(Object.keys(urlsByFile))) {
    const urls = urlsByFile[relativePath];
    for (const role of sorted(Object.keys(urls))) {
      if (!has(CANONICAL_MODEL_PIN_NAMES, `${role}_SHA256`)) continue;
      const name = CANONICAL_MODEL_PIN_NAMES[`${role}_SHA256`];
      const fileName = modelFileName(urls[role]);
      if (!has(names, fileName)) names[fileName] = name;
      if (names[fileName] !== name) {
        errors.push(
          `${relativePath} binds ${role}_URL to a file named ${fileName} that canonical ${names[fileName]} `
          + 'also downloads; every role must download a distinctly named file so a documented '
          + 'command that names the file names its role',
        );
      }
    }
  }
  return names;
}

export function requireMarkdownModelPinRoles(relativePath, content, fileNameRoles, errors) {
  let pending = null;
  const paired = new Map();
  splitLines(content).forEach((line, index) => {
    const lineNumber = index + 1;
    const roleFlag = MARKDOWN_MODEL_ROLE_FLAG.exec(line);
    if (roleFlag !== null) pending = modelFileName(roleFlag[1]);
    const pinFlag = MARKDOWN_MODEL_PIN_FLAG.exec(line);
    if (pinFlag === null) return;
    const pin = pinFlag[1];
    const fileName = pending;
    pending = null;
    if (fileName === null) {
      errors.push(
        `${relativePath}:${lineNumber} pins ${pin} with no preceding `
        + '--model-url/--model-path/--mmproj-path naming the file it pins; '
        + 'the bare --*-sha256 flag carries no role',
      );
      return;
    }
    if (!has(fileNameRoles, fileName)) {
      errors.push(
        `${relativePath}:${lineNumber} pins ${pin} for ${fileName}, which no <ROLE>_URL in `
        + `${MODEL_PIN_ROLE_FILES.join(', ')} downloads; documented commands must name a file `
        + 'some workflow pins',
      );
      return;
    }
    const name = fileNameRoles[fileName];
    if (paired.has(name)) {
      errors.push(
        `${relativePath}:${lineNumber} pins canonical ${name} again (first at line `
        + `${paired.get(name)}); each role must be documented once`,
      );
    } else {
      paired.set(name, lineNumber);
    }
    const expected = has(EXPECTED_MODEL_PINS, name) ? EXPECTED_MODEL_PINS[name] : 'absent';
    if (pin !== expected) {
      errors.push(
        `${relativePath}:${lineNumber} pins ${fileName} at ${pin} but canonical ${name} is `
        + `${expected}; a documented pin must match the role named by the `
        + '--model-url/--model-path/--mmproj-path value beside it',
      );
    }
  });
  if (paired.size !== EXPECTED_MODEL_SHA_PIN_COUNT) {
    errors.push(
      `${relativePath} pairs ${paired.size} documented model SHA-256 pins with a role, expected `
      + `${EXPECTED_MODEL_SHA_PIN_COUNT}; every pin must sit on or after the line naming the file it pins`,
    );
  }
}

// ---------------------------------------------------------------------------
// Publication PAT contract
// ---------------------------------------------------------------------------

export const PUBLICATION_PAT_NAME = 'WEBGPU_BRIDGE_ASSETS_PAT';
const PUBLICATION_PAT_REFERENCE = /secrets\s*(?:\.\s*WEBGPU_BRIDGE_ASSETS_PAT|\[\s*['"]WEBGPU_BRIDGE_ASSETS_PAT['"]\s*\])/;
export const PUBLICATION_PAT_GUARD_ERROR = 'error: WEBGPU_BRIDGE_ASSETS_PAT is required for asset publication';
export const EXPECTED_PUBLICATION_PAT_STEPS = [
  ['publish-assets', 'Verify source ancestry and classify exact remote state'],
  ['publish-assets', 'Apply only the classified ref mutation'],
  ['publish-assets', 'Re-fetch and finish or safely classify partial publication'],
];
const READ_ONLY_ACTIONS_PERMISSIONS = { actions: 'read', contents: 'read' };
const SECRETS_CONTEXT = /\bsecrets\b/i;

const isMapping = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const mapping = (value) => (isMapping(value) ? value : {});

function containsMatch(value, pattern) {
  if (typeof value === 'string') return pattern.test(value);
  if (Array.isArray(value)) return value.some((item) => containsMatch(item, pattern));
  if (isMapping(value)) return Object.values(value).some((item) => containsMatch(item, pattern));
  return value !== null && value !== undefined && pattern.test(String(value));
}
const containsPat = (value) => containsMatch(value, PUBLICATION_PAT_REFERENCE);

/**
 * Resolves every step with its effective env (workflow, then job, then step,
 * YAML merge keys applied), and reports each PAT reference outside an env
 * mapping value, since only env values can be checked for the fail-closed guard.
 */
export function resolveWorkflowSteps(workflow) {
  let root;
  try {
    root = mapping(parseYaml(workflow, { merge: true }));
  } catch (error) {
    return { steps: [], patOutsideEnv: [], errors: [`workflow YAML cannot be resolved: ${error.message}`] };
  }
  const patOutsideEnv = [];
  const { env: rootEnv, jobs, ...rootOutsideEnv } = root;
  const defaultShell = (defaults) => mapping(mapping(defaults).run).shell;
  if (containsPat(rootOutsideEnv) || (!isMapping(rootEnv) && containsPat(rootEnv))) {
    patOutsideEnv.push('workflow root properties');
  }
  const steps = [];
  for (const [jobName, rawJob] of Object.entries(mapping(jobs))) {
    const { env: jobEnv, steps: rawSteps, ...jobOutsideEnv } = mapping(rawJob);
    if (containsPat(jobOutsideEnv) || (!isMapping(jobEnv) && containsPat(jobEnv))) {
      patOutsideEnv.push(`job ${jobName} properties`);
    }
    const inheritedEnv = { ...mapping(rootEnv), ...mapping(jobEnv) };
    const job = mapping(rawJob);
    const jobShell = defaultShell(job.defaults) ?? defaultShell(root.defaults);
    const container = typeof job.container === 'string' ? job.container : mapping(job.container).image;
    (Array.isArray(rawSteps) ? rawSteps : []).forEach((rawStep, index) => {
      const step = mapping(rawStep);
      const { env: stepEnv, ...stepOutsideEnv } = step;
      const name = typeof step.name === 'string' ? step.name : '';
      steps.push({
        job: jobName,
        index,
        name,
        id: typeof step.id === 'string' ? step.id : '',
        uses: typeof step.uses === 'string' ? step.uses : '',
        with: mapping(step.with),
        env: { ...inheritedEnv, ...mapping(stepEnv) },
        run: typeof step.run === 'string' ? step.run : '',
        // The shell the run script runs in, and the job container image.
        shell: String(step.shell ?? jobShell ?? ''),
        container: typeof container === 'string' ? container : '',
        raw: step,
        patOutsideEnv: containsPat(stepOutsideEnv) || (!isMapping(stepEnv) && containsPat(stepEnv))
          ? `step ${jobName}/${name || index} properties`
          : '',
      });
    });
  }
  return { steps, patOutsideEnv, errors: [] };
}

const escapeRegExp = (value) => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

function shellVariableReference(variable) {
  const escaped = escapeRegExp(variable);
  return new RegExp(`\\$(?:\\{${escaped}(?:[^A-Za-z0-9_][^}]*)?\\}|${escaped}\\b)`);
}

function failClosedGuardEnd(script, variable) {
  const blankOrComment = '[ \\t]*(?:#[^\\r\\n]*)?\\r?\\n';
  // No m flag: ^ is the start of the script and $ its end.
  const guard = new RegExp(
    `^(?:${blankOrComment})*`
    + '[ \\t]*set[ \\t]+-euo[ \\t]+pipefail[ \\t]*\\r?\\n'
    + `(?:${blankOrComment})*`
    + `[ \\t]*if[ \\t]+\\[[ \\t]+-z[ \\t]+"\\$\\{${escapeRegExp(variable)}\\}"[ \\t]+\\];`
    + '[ \\t]+then[ \\t]*\\r?\\n'
    + `[ \\t]*echo[ \\t]+"${escapeRegExp(PUBLICATION_PAT_GUARD_ERROR)}"[ \\t]*\\r?\\n`
    + '[ \\t]*exit[ \\t]+[1-9][0-9]*[ \\t]*\\r?\\n'
    + '[ \\t]*fi(?:[ \\t]*\\r?\\n|[ \\t]*$)',
  );
  const match = guard.exec(script);
  return match ? match[0].length : -1;
}

function firstSensitiveCommand(script) {
  let offset = 0;
  for (const line of script.match(LINE_WITH_END) ?? []) {
    const code = line.trimStart();
    if (!code || code.startsWith('#')) {
      offset += line.length;
      continue;
    }
    const matches = [
      /\b(?:gh|curl|wget)\b/.exec(code),
      /\bgit\b[^\n]*?\b(?:clone|fetch|pull|push|ls-remote|remote|add|commit|tag)\b/.exec(code),
    ].filter((match) => match !== null);
    if (matches.length > 0) {
      const match = matches.reduce((first, item) => (item.index < first.index ? item : first));
      return [offset + line.length - code.length + match.index, match[0]];
    }
    offset += line.length;
  }
  return null;
}

function credentialLoggingErrors(script, variables) {
  const collapsed = script.replace(/\\\r?\n/g, ' ');
  const found = [];
  if (/^\s*set\s+(?:-[A-Za-z]*x[A-Za-z]*\b|-o\s+xtrace\b)/m.test(collapsed)) found.push('set -x/xtrace');
  if (/\bprintenv\b/.test(collapsed)) found.push('printenv');
  if (/(?:^|[;&|])\s*(?:command\s+)?["']?(?:env|\/(?:[^/\s;&|]+\/)*env)["']?\s*(?:$|[;&|>])/m.test(collapsed)) {
    found.push('bare env');
  }
  const lines = splitLines(collapsed);
  for (const variable of variables) {
    const reference = shellVariableReference(variable);
    if (lines.some((line) => /\b(?:echo|printf)\b/.test(line) && reference.test(line))) {
      found.push(`echo/printf of ${variable}`);
    }
  }
  return found;
}

/**
 * The publication PAT may be bound only through a step's resolved env, and only
 * in the expected steps. Each such step must open with `set -euo pipefail` and
 * the canonical empty-token guard, run no network command before it, and never
 * print the credential.
 */
export function validatePublicationPatContract(workflow, expectedSteps) {
  const resolved = resolveWorkflowSteps(workflow);
  if (resolved.errors.length > 0) return resolved.errors;
  const errors = resolved.patOutsideEnv.map(
    (location) => `${location} references ${PUBLICATION_PAT_NAME} outside resolved env`,
  );
  const patSteps = [];
  for (const step of resolved.steps) {
    if (step.patOutsideEnv) {
      errors.push(`${step.patOutsideEnv} references ${PUBLICATION_PAT_NAME} outside resolved env`);
    }
    const variables = Object.entries(step.env).filter(([, value]) => containsPat(value)).map(([key]) => key);
    if (variables.length > 0) patSteps.push([step, variables]);
  }
  const actual = patSteps.map(([step]) => [step.job, step.name]);
  const keys = (pairs) => pairs.map((pair) => JSON.stringify(pair)).sort();
  if (!sameList(keys(actual), keys(expectedSteps))) {
    errors.push(`PAT-bearing steps are ${JSON.stringify(actual)}, expected exactly ${JSON.stringify(expectedSteps)}`);
  }
  for (const [step, variables] of patSteps) {
    const where = `${step.job}/${step.name}`;
    for (const variable of variables) {
      if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(variable)) {
        errors.push(`${where} binds the PAT to invalid shell variable ${JSON.stringify(variable)}`);
        continue;
      }
      const guardEnd = failClosedGuardEnd(step.run, variable);
      if (guardEnd < 0) {
        errors.push(
          `${where} must start with set -euo pipefail followed immediately by the canonical `
          + `executable empty-token guard for ${variable}`,
        );
        continue;
      }
      const sensitive = firstSensitiveCommand(step.run);
      if (sensitive !== null && sensitive[0] < guardEnd) {
        errors.push(`${where} runs sensitive command '${sensitive[1]}' before its ${variable} credential guard`);
      }
    }
    for (const leak of credentialLoggingErrors(step.run, variables)) {
      errors.push(`${where} exposes the PAT through ${leak}`);
    }
  }
  return errors;
}

// ---------------------------------------------------------------------------
// Workflow model
// ---------------------------------------------------------------------------

export class Workflow {
  constructor(relativePath, text, errors) {
    this.path = relativePath;
    this.text = text;
    this.data = {};
    this.document = null;
    try {
      this.document = parseDocument(text, { merge: true });
      if (this.document.errors.length > 0) throw this.document.errors[0];
      this.data = mapping(this.document.toJS({ maxAliasCount: 100 }));
    } catch (error) {
      errors.push(`${relativePath}: invalid YAML: ${error.message}`);
    }
    const resolved = resolveWorkflowSteps(text);
    this.steps = resolved.steps;
    this.patOutsideEnv = [...resolved.patOutsideEnv, ...resolved.steps.map((step) => step.patOutsideEnv).filter(Boolean)];
    // Every run script, so a command in a YAML comment or a description never counts.
    this.runText = this.steps.map((step) => step.run).join('\n');
  }

  jobRunText(name) {
    return this.jobSteps(name).map((step) => step.run).join('\n');
  }

  stepIndex(job, predicate) {
    const step = this.jobSteps(job).find(predicate);
    return step === undefined ? -1 : step.index;
  }

  get jobs() {
    return mapping(this.data.jobs);
  }

  job(name) {
    return mapping(this.jobs[name]);
  }

  jobSteps(name) {
    return this.steps.filter((step) => step.job === name);
  }

  step(job, name) {
    return this.steps.find((step) => step.job === job && step.name === name);
  }

  // The job's source text, located through the YAML tree rather than indentation.
  jobSource(name) {
    const jobs = this.document?.get('jobs', true);
    if (!isMap(jobs)) return '';
    const pair = jobs.items.find((item) => isScalar(item.key) && item.key.value === name);
    if (!pair?.value?.range) return '';
    return this.text.slice(pair.key.range[0], pair.value.range[2]);
  }

  needs(name) {
    const needs = this.job(name).needs;
    if (typeof needs === 'string') return [needs];
    return Array.isArray(needs) ? needs.filter((need) => typeof need === 'string') : [];
  }

  transitiveNeeds(name, seen = new Set()) {
    for (const need of this.needs(name)) {
      if (!seen.has(need)) {
        seen.add(need);
        this.transitiveNeeds(need, seen);
      }
    }
    return seen;
  }
}

const deepEqual = (left, right) => JSON.stringify(left) === JSON.stringify(right);
const occurrences = (text, needle) => text.split(needle).length - 1;
const normalizeSpace = (text) => (typeof text === 'string' ? text.replace(/\s+/g, ' ').trim() : '');
// A run script with its backslash-newline continuations joined and runs of
// blanks collapsed, so a command matches however its arguments are wrapped.
const shellCommands = (text) => String(text).replace(/\\\n/g, ' ').replace(/[ \t]+/g, ' ');
const quoteAll = (values) => values.map((value) => JSON.stringify(value)).join(', ');

function checker(errors) {
  return {
    require(condition, message) {
      if (!condition) errors.push(message);
    },
    includes(label, text, needles, purpose) {
      const missing = needles.filter((needle) => !text.includes(needle));
      if (missing.length > 0) errors.push(`${label} must ${purpose}; missing: ${quoteAll(missing)}`);
    },
    excludes(label, text, needles, purpose) {
      const found = needles.filter((needle) => text.includes(needle));
      if (found.length > 0) errors.push(`${label} must ${purpose}; found: ${quoteAll(found)}`);
    },
  };
}

// `validator` is the command that runs the release contract CLI, such as
// `node scripts/release/contract.mjs` or
// `node publication-policy/scripts/release/contract.mjs`. Commands are matched
// with shell line continuations joined.
function environmentValidationMissing(run, validator) {
  const commands = shellCommands(run);
  return [
    'gh api "repos/${BRIDGE_REPO}/environments/bridge-assets-publication"',
    'gh api "repos/${BRIDGE_REPO}/environments/bridge-assets-publication/deployment-branch-policies"',
    `${validator} validate-environment`,
    '--branch-policies-json',
  ].filter((needle) => !commands.includes(needle));
}

// ---------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------

// R1: `npm run check:js` runs every contract test. `npm test` hands Node's
// test runner one glob over tests/, so a new *_test.mjs runs without being
// registered. Every other file under tests/ must be a helper that a test
// reaches through relative imports, so a misnamed test cannot sit there unrun.
export const TEST_COMMAND = "node --test 'tests/**/*_test.mjs'";

// Static imports, re-exports, bare imports and literal dynamic imports.
const RELATIVE_IMPORT = /(?:\bfrom|\bimport)\s*\(?\s*(['"`])(\.\.?\/[^'"`$]+)\1/g;

function relativeImports(from, text) {
  return [...String(text).matchAll(RELATIVE_IMPORT)]
    .map((match) => path.posix.normalize(path.posix.join(path.posix.dirname(from), match[2])));
}

export function checkJsContractTestsRegistered(packageJson, testFiles, errors) {
  let scripts = {};
  try {
    scripts = mapping(mapping(JSON.parse(packageJson)).scripts);
  } catch (error) {
    errors.push(`package.json is not valid JSON: ${error.message}`);
  }
  if (scripts.test !== TEST_COMMAND) {
    errors.push(`npm test must be exactly "${TEST_COMMAND}"`);
  }
  const steps = String(scripts['check:js'] ?? '').split(' && ');
  if (!steps.includes('npm test') && !steps.includes('npm run test')) {
    errors.push('npm run check:js must run npm test');
  }
  const paths = Object.keys(testFiles).sort();
  const pending = paths.filter((relativePath) => relativePath.endsWith('_test.mjs'));
  if (pending.length === 0) errors.push('tests/ has no *_test.mjs contract tests');
  const reached = new Set(pending);
  while (pending.length > 0) {
    const from = pending.pop();
    for (const target of relativeImports(from, testFiles[from])) {
      if (Object.hasOwn(testFiles, target) && !reached.has(target)) {
        reached.add(target);
        pending.push(target);
      }
    }
  }
  for (const relativePath of paths) {
    if (!reached.has(relativePath)) {
      errors.push(`${relativePath} is neither a *_test.mjs test nor a helper a test imports, so npm test never runs it`);
    }
  }
}

// R4: the publication PAT is the only secret, referenced only by the
// publication workflow. Every workflow file is scanned, so a new one cannot
// escape.
function checkSecretReferences(workflows, errors) {
  const reference = new RegExp(`^${PUBLICATION_PAT_REFERENCE.source}`);
  for (const workflow of workflows) {
    const allowed = workflow.path === WORKFLOWS.publish;
    for (const match of workflow.text.matchAll(new RegExp(SECRETS_CONTEXT.source, 'gi'))) {
      if (!allowed || !reference.test(workflow.text.slice(match.index))) {
        errors.push(
          `${workflow.path}:${lineNumberAt(workflow.text, match.index)} references the secrets context; only `
          + `${WORKFLOWS.publish} may, and only as secrets.${PUBLICATION_PAT_NAME}`,
        );
      }
    }
  }
}

// Every workflow and job grants the token read access at most; write access
// would let a compromised step mutate the repository without the PAT.
const readOnlyPermissions = (value) => value === undefined || value === 'read-all' || (isMapping(value)
  && Object.values(value).every((level) => level === 'read' || level === 'none'));

function checkPermissions(workflows, errors) {
  for (const workflow of workflows) {
    if (!isMapping(workflow.data.permissions) || !readOnlyPermissions(workflow.data.permissions)) {
      errors.push(`${workflow.path} must declare read-only top-level permissions`);
    }
    for (const name of Object.keys(workflow.jobs)) {
      if (workflow.path === WORKFLOWS.publishNpm && name === 'publish-npm') {
        const permissions = mapping(workflow.job(name).permissions);
        if (Object.keys(permissions).length !== 3 || permissions.actions !== 'read'
          || permissions.contents !== 'read' || permissions['id-token'] !== 'write') {
          errors.push(`${workflow.path} job ${name} must grant exactly actions: read, contents: read and id-token: write`);
        }
        continue;
      }
      if (!readOnlyPermissions(workflow.job(name).permissions)) {
        errors.push(`${workflow.path} job ${name} must not grant write permissions`);
      }
    }
  }
}

// A step or job that may fail without failing the run would turn any guard
// into a warning. The one exception lets a failed ref mutation reach the live
// re-query that classifies it.
const ALLOWED_CONTINUE_ON_ERROR = [[WORKFLOWS.publish, 'publish-assets', 'mutate']];

function checkNoContinueOnError(workflows, errors) {
  for (const workflow of workflows) {
    for (const name of Object.keys(workflow.jobs)) {
      if (workflow.job(name)['continue-on-error'] !== undefined) {
        errors.push(`${workflow.path} job ${name} must not set continue-on-error`);
      }
    }
    for (const step of workflow.steps) {
      const allowed = ALLOWED_CONTINUE_ON_ERROR.some(([file, job, id]) => file === workflow.path && job === step.job && id === step.id);
      if (step.raw['continue-on-error'] !== undefined && !allowed) {
        errors.push(`${workflow.path} step ${step.job}/${step.name || step.index} must not set continue-on-error`);
      }
    }
  }
}

// The Node suites that replaced the Python release contract suites the
// candidate and publish workflows ran before the harness moved to Node.
export const RELEASE_CONTRACT_SUITES = Object.freeze([
  'tests/build/verify_emscripten_version_test.mjs',
  'tests/release/archive_test.mjs',
  'tests/release/contract_test.mjs',
  'tests/release/manifest_test.mjs',
  'tests/release/npm_package_test.mjs',
  'tests/release/npm_registry_readback_test.mjs',
  'tests/release/npm_release_test.mjs',
  'tests/release/publication_state_test.mjs',
  'tests/release/qualification_attestation_test.mjs',
  'tests/release/qualification_harness_test.mjs',
  'tests/release/qualification_pins_test.mjs',
  'tests/release/qualification_run_test.mjs',
]);

// No workflow runs Python: the release harness, its contracts and the
// Emscripten verifier are Node, so a Python interpreter or package tool
// (python3, pip, pipx, uv, pytest, poetry, ...), a *.py script, a python
// shell, a Python or uv image, or a Python or uv setup action in any workflow
// is a regression.
const PYTHON_COMMAND = new RegExp(
  String.raw`(?<![\w.-])(?:i?python[0-9.]*|pypy[0-9.]*|py|pipx?[0-9.]*|pipenv|poetry|uvx?|pytest|py_compile|conda|mamba|tox|hatch|pdm)(?![\w.-])`
  + String.raw`|(?<![\w./-])[\w./-]*[\w-]\.py[cz]?(?![\w-])`,
);
const PYTHON_IMAGE = /(?:^|[/:])(?:python|pypy|uv(?![\w-]))/;
const PYTHON_SETUP = /(?:^|\/)setup-(?:python|uv)@/;

export function checkNoPython(workflows, errors) {
  for (const workflow of workflows) {
    for (const step of workflow.steps) {
      const match = PYTHON_COMMAND.exec(step.run);
      const culprit = match !== null ? JSON.stringify(match[0])
        : PYTHON_SETUP.test(step.uses) || (/^docker:\/\//.test(step.uses) && PYTHON_IMAGE.test(step.uses)) ? step.uses
          : PYTHON_COMMAND.test(step.shell) ? `shell: ${step.shell}`
            : PYTHON_IMAGE.test(step.container) ? `container: ${step.container}` : '';
      if (culprit) {
        errors.push(
          `${workflow.path} step ${step.job}/${step.name || step.index} runs Python (${culprit}); `
          + 'no workflow may run a Python interpreter or package tool, a *.py script, a python shell or a Python image',
        );
      }
    }
  }
}

function checkCiRunsContracts({ ci, candidate, qualification, publish }, testFiles, errors) {
  const check = checker(errors);
  // Row 41: CI, candidate and publish run the JS contract tests without npm
  // lifecycle scripts and prove the tracked generated bridge matches its source.
  for (const workflow of [ci, candidate, publish]) {
    const commands = workflow === candidate ? workflow.jobRunText('validate-js') : workflow.runText;
    check.includes(workflow.path, commands, [
      'npm ci --ignore-scripts',
      'npm run check:js',
      'git ls-files --error-unmatch js/llama_webgpu_bridge.js js/llama_webgpu_bridge_worker.js js/llama_webgpu_bridge.d.ts',
      'git diff --exit-code -- js/llama_webgpu_bridge.js js/llama_webgpu_bridge_worker.js js/llama_webgpu_bridge.d.ts',
    ], 'install dependencies without lifecycle scripts, run npm run check:js, and prove the tracked generated bridge outputs are current');
  }
  // The release workflows ship the image entry, so they prove it current too.
  for (const workflow of [ci, candidate, publish]) {
    const commands = workflow === candidate ? workflow.jobRunText('validate-js') : workflow.runText;
    check.includes(workflow.path, commands, [
      'git ls-files --error-unmatch js/llama_webgpu_image_bridge.js js/llama_webgpu_image_bridge_worker.js js/llama_webgpu_image_bridge.d.ts',
      'git diff --exit-code -- js/llama_webgpu_image_bridge.js js/llama_webgpu_image_bridge_worker.js js/llama_webgpu_image_bridge.d.ts',
    ], 'prove the tracked generated image bridge outputs are current');
  }
  // R2 and row 105: CI runs this contract (npm run check:js, above, runs every
  // contract test).
  check.includes(ci.path, ci.runText, ['node scripts/ci/verify_ci_reliability.mjs'], 'run the CI reliability contract');
  // R3: the privileged workflows run the release contract suites from their
  // own checkout. They are Node tests under tests/, which npm run check:js
  // (row 41) runs through npm test's glob; each named suite must exist.
  for (const workflow of [candidate, publish]) {
    const commands = workflow === candidate ? workflow.jobRunText('validate-js') : workflow.runText;
    check.includes(workflow.path, commands, [
      'npm run check:js',
      'node scripts/ci/verify_ci_reliability.mjs',
    ], 'run the release contract suites (through npm run check:js) and the CI reliability contract');
  }
  const missingSuites = RELEASE_CONTRACT_SUITES.filter((suite) => !has(testFiles, suite));
  check.require(
    missingSuites.length === 0,
    `the release contract suites npm run check:js must run are missing: ${missingSuites.join(', ')}`,
  );
  // Rows 21, 22, 101, 103: CI runs all checksum-pinned browser smokes.
  const smokeCommands = {
    'smoke-core': [
      'npm ci --ignore-scripts --prefix scripts/smoke/bundler_deps',
      'node scripts/smoke/bundler_packaging.mjs',
      'node scripts/smoke/state_persistence.mjs',
      'node scripts/smoke/state_persistence.mjs --memory-mode wasm64',
      'node scripts/smoke/state_persistence.mjs --threading single',
      'node scripts/smoke/state_persistence.mjs --threading single --memory-mode wasm64',
      'node scripts/smoke/cross_origin_assets.mjs',
      'node --test tests/bridge/js_model_staging_shared_core_browser_test.mjs',
      'node scripts/smoke/core_abort_recovery.mjs',
      'node scripts/smoke/core_abort_recovery.mjs --threading single',
      'node scripts/smoke/core_release.mjs',
      'node scripts/smoke/core_release.mjs --memory-mode wasm64',
      'node scripts/smoke/core_release.mjs --threading single',
      'node scripts/smoke/remote_fetch_backend.mjs',
      'node scripts/smoke/remote_fetch_backend.mjs --memory-mode wasm64',
    ],
    'smoke-resume': ['', ' --threading single'].flatMap((threading) =>
      ['', ' --js-backed-model-staging', ' --js-backed-model-staging --no-mmap'].map((staging) =>
        'node scripts/smoke/resume_integrity.mjs --baseline-dist-dir "$BRIDGE_DIST_DIR"' + threading + staging)),
    'smoke-multimodal': [
      'node scripts/smoke/multimodal.mjs',
      'node scripts/smoke/grammar.mjs --artifacts-dir "$LLAMA_WEBGPU_GRAMMAR_ARTIFACTS_DIR/state-smoke-model"',
      'node scripts/smoke/next_token_scores.mjs',
      'node scripts/smoke/speculative.mjs --group tiny',
    ],
    'smoke-grammar-qwen': [[
      'node scripts/smoke/grammar.mjs',
      '--model-url "$LLAMA_WEBGPU_MULTIMODAL_MODEL_URL"',
      '--model-sha256 "$LLAMA_WEBGPU_MULTIMODAL_MODEL_SHA256"',
      '--model-cache-dir "$LLAMA_WEBGPU_MULTIMODAL_MODEL_CACHE"',
      '--timeout-ms "$LLAMA_WEBGPU_GRAMMAR_MULTIMODAL_TIMEOUT_MS"',
      '--artifacts-dir "$LLAMA_WEBGPU_GRAMMAR_ARTIFACTS_DIR/multimodal-model"',
      '--memory-mode "$GRAMMAR_MEMORY_MODE"',
      '--runtime-mode "$GRAMMAR_RUNTIME_MODE"',
    ].join(' ')],
  };
  const smokeModels = {
    'smoke-grammar-qwen': ['LLAMA_WEBGPU_MULTIMODAL_MODEL'],
    'node scripts/smoke/multimodal.mjs': ['LLAMA_WEBGPU_MULTIMODAL_MODEL', 'LLAMA_WEBGPU_MULTIMODAL_MMPROJ'],
  };
  for (const [job, commands] of Object.entries(smokeCommands)) {
    for (const command of commands) {
      const step = ci.jobSteps(job).find((step) => shellCommands(step.run).trim() === command
        && step.raw.if === undefined && step.raw['continue-on-error'] === undefined);
      check.require(
        step !== undefined,
        `${ci.path} job ${job} must run "${command}" unconditionally without continue-on-error`,
      );
      if (!step || !command.startsWith('node ')) continue;
      for (const model of smokeModels[job] ?? smokeModels[command] ?? ['LLAMA_WEBGPU_SMOKE_MODEL']) {
        const checksum = `${model}_SHA256`;
        const modelPath = job === 'smoke-grammar-qwen' ? 'LLAMA_WEBGPU_SMOKE_MODEL_PATH' : `${model}_PATH`;
        check.require(
          /^https:\/\//.test(step.env[`${model}_URL`]) && !step.env[modelPath]
            && step.env[checksum] === EXPECTED_MODEL_PINS[CANONICAL_MODEL_PIN_NAMES[checksum]],
          `${ci.path} job ${job} step ${step.name} must use a downloadable checksum-pinned ${model}`,
        );
      }
    }
  }
  const build = mapping(ci.job('build-core').strategy);
  const qwen = mapping(ci.job('smoke-grammar-qwen').strategy);
  const exactMatrix = (matrix, axes) => {
    const actual = mapping(matrix);
    return Object.keys(actual).length === Object.keys(axes).length
      && Object.entries(axes).every(([name, values]) => Array.isArray(actual[name])
        && sorted(actual[name]).join(',') === sorted(values).join(','));
  };
  check.require(
    build['fail-fast'] === true
      && exactMatrix(build.matrix, { variant: ['wasm32', 'wasm64', 'wasm32_st', 'wasm64_st'] }),
    `${ci.path} must run the four core build variants`,
  );
  const qwenStep = ci.jobSteps('smoke-grammar-qwen')
    .find((step) => shellCommands(step.run).trim() === smokeCommands['smoke-grammar-qwen'][0]);
  check.require(
    qwen['fail-fast'] === false
      && exactMatrix(qwen.matrix, { memory: ['wasm32', 'wasm64'], runtime: ['direct', 'worker'] })
      && qwenStep?.env.GRAMMAR_MEMORY_MODE === '${{ matrix.memory }}'
      && qwenStep?.env.GRAMMAR_RUNTIME_MODE === '${{ matrix.runtime }}',
    `${ci.path} must run all four Qwen grammar cells with their selected memory and runtime modes`,
  );
  const corePath = '${{ runner.temp }}/webgpu_bridge_dist';
  const coreSaveKey = '${{ steps.core-cache.outputs.cache-primary-key }}';
  const coreCacheSteps = ci.steps.filter((step) => /^actions\/cache(?:\/[^@]+)?@/.test(step.uses)
    && (step.with.path === corePath || step.with.key === coreSaveKey
      || String(step.with.key ?? '').startsWith('webgpu-core-')));
  const coreCache = coreCacheSteps.find((step) => step.job === 'build-core' && step.id === 'core-cache');
  const buildSteps = ci.jobSteps('build-core');
  const checkout = buildSteps.find((step) => step.uses === 'actions/checkout@v4');
  const nativeInputs = buildSteps.find((step) => step.id === 'native-inputs');
  const fingerprintCommands = shellCommands(nativeInputs?.run ?? '').split('\n').map((line) => line.trim());
  const fingerprintCommand = 'fingerprint="$(git ls-tree -r -z HEAD -- src CMakeLists.txt cmake patches/llama.cpp scripts/build '
    + 'scripts/release/cli.mjs scripts/release/errors.mjs scripts/release/json.mjs '
    + 'scripts/release/python_compat.mjs scripts/release/unicode15.mjs .github/workflows/ci.yml | sha256sum)"';
  check.require(
    checkout !== undefined && nativeInputs !== undefined && coreCache !== undefined
      && checkout.index < nativeInputs.index && nativeInputs.index < coreCache.index
      && nativeInputs.raw.if === undefined && nativeInputs.raw['continue-on-error'] === undefined
      && fingerprintCommands.includes('set -euo pipefail') && fingerprintCommands.includes(fingerprintCommand)
      && fingerprintCommands.includes('echo "sha256=${fingerprint%% *}" >> "$GITHUB_OUTPUT"'),
    `${ci.path} must fingerprint the checked-out native input tree, including carried patches, scripts/build, its local imports, and the workflow, before restoring the core cache`,
  );
  const coreKey = 'webgpu-core-v1-${{ runner.os }}-${{ runner.arch }}-${{ matrix.variant }}'
    + '-${{ env.EMSCRIPTEN_VERSION }}-${{ steps.compiler-cache.outputs.upstream }}-'
    + '${{ steps.native-inputs.outputs.sha256 }}';
  check.require(
    coreCache?.uses === 'actions/cache/restore@v4' && coreCache.with.key === coreKey
      && coreCache.with.path === corePath && !has(coreCache.with, 'restore-keys'),
    `${ci.path} must restore the exact-key core cache using the native input tree fingerprint and no restore-keys`,
  );
  const coreSave = coreCacheSteps.find((step) => step.uses === 'actions/cache/save@v4');
  const coreBuild = ci.step('build-core', 'Build bridge artifacts');
  const verifyPatches = ci.step('build-core', 'Verify carried patches in built core');
  check.require(
    verifyPatches !== undefined && coreBuild !== undefined && coreSave !== undefined
      && coreBuild.index < verifyPatches.index && verifyPatches.index < coreSave.index
      && verifyPatches.raw.if === undefined && verifyPatches.raw['continue-on-error'] === undefined
      && shellCommands(verifyPatches.run).trim() === 'node scripts/build/llama_cpp_patches.mjs verify third_party/llama_cpp "$RUNNER_TEMP"/webgpu_bridge_dist/llama_webgpu_core*.wasm',
    `${ci.path} must verify carried-patch markers in restored and newly built cores before caching them`,
  );
  check.require(
    coreCacheSteps.length === 2 && coreSave?.job === 'build-core' && coreBuild !== undefined
      && coreSave.index > coreBuild.index && coreSave.with.path === corePath && coreSave.with.key === coreSaveKey
      && coreSave.raw.if === "steps.core-cache.outputs.cache-hit != 'true' && github.event_name == 'push' && github.ref == 'refs/heads/main'",
    `${ci.path} must save the core cache only on a main push after copying the core files, using the restore key on a miss`,
  );
  for (const workflow of [ci, candidate, qualification, publish]) {
    check.require(
      workflow.steps.every((step) => (workflow === ci && step.job === 'smoke-core')
        || !/scripts\/smoke\/(?:bundler_deps|bundler_packaging\.mjs)/.test(step.run)),
      `${workflow.path} bundler smoke dependencies and execution must stay in smoke-core`,
    );
  }
  // Row 57: CI builds the llama.cpp pin.
  check.includes(ci.path, ci.runText, ["tr -d '[:space:]' < llama_cpp.version"], 'resolve the llama.cpp tag from llama_cpp.version');
  // Row 61: ordinary CI never dispatches publication or holds actions: write.
  check.excludes(ci.path, ci.text, ['dispatch-publish-assets:', 'gh workflow run'], 'never dispatch publication');
  const permissions = [ci.data.permissions, ...Object.keys(ci.jobs).map((name) => ci.job(name).permissions)];
  check.require(
    permissions.every((value) => value !== 'write-all' && mapping(value).actions !== 'write'),
    `${ci.path} must never grant actions: write`,
  );
}

function checkToolchainPins({ ci, candidate, publish }, files, errors) {
  const check = checker(errors);
  // Row 42: the ordinary pin follows release_contract.parse_upstream_tag. One
  // trailing newline is stripped; no other CR or LF is allowed.
  const contents = files['llama_cpp.version'];
  const version = contents.endsWith('\n') ? contents.slice(0, -1) : contents;
  check.require(
    /^(?:v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)|b(?:0|[1-9][0-9]*))$/.test(version),
    'llama_cpp.version must contain one exact llama.cpp release tag: stable vMAJOR.MINOR.PATCH like v0.2.0 or development bNNNN like b9165',
  );
  // Row 43.
  check.require(
    /^[0-9]+\.[0-9]+\.[0-9]+$/.test(files['emsdk.version'].trim()),
    'emsdk.version must contain one exact Emscripten semantic version',
  );
  // Row 44: install exactly the pinned emsdk and verify the resolved emcc.
  // An install is setup-emsdk or an emsdk install/activate command; each one
  // must name the resolved pin.
  for (const workflow of [ci, candidate]) {
    const setup = workflow.steps.filter((step) => /(?:^|\/)setup-emsdk@/.test(step.uses));
    const commands = [...workflow.runText.matchAll(/\bemsdk"?\s+(install|activate)\b(.*)/g)];
    check.require(
      setup.length + commands.length > 0
        && setup.every((step) => step.with.version === '${{ env.EMSCRIPTEN_VERSION }}')
        && commands.every(([, , rest]) => /^\s+"\$\{?EMSCRIPTEN_VERSION\}?"\s*$/.test(rest)),
      `${workflow.path} must install the resolved emsdk.version: setup-emsdk with version: \${{ env.EMSCRIPTEN_VERSION }}, or emsdk install/activate "$EMSCRIPTEN_VERSION"`,
    );
    check.includes(workflow.path, workflow.runText, [
      `${EMSCRIPTEN_VERIFIER_COMMAND} --print-pin`,
      `${EMSCRIPTEN_VERIFIER_COMMAND} --emit-github-env "$GITHUB_ENV"`,
    ], 'resolve emsdk.version and verify the resolved emcc version before building');
  }
  // Row 45: the verifier compares emcc with emsdk.version and gates direct
  // builds before anything is configured.
  const verifier = files[EMSCRIPTEN_VERIFIER];
  const build = files['scripts/build/build_bridge.sh'];
  const buildGate = build.indexOf(`node "$BRIDGE_DIR/${EMSCRIPTEN_VERIFIER}"`);
  check.require(
    verifier.includes("const PIN_NAME = 'emsdk.version';")
      && verifier.includes("resolveEmccVersion(emcc = 'emcc')")
      && verifier.includes("spawnSync(emcc, ['--version']")
      && verifier.includes('if (resolved !== expected)')
      && verifier.includes('`EMSCRIPTEN_VERSION=${resolved}\\n`')
      && buildGate >= 0
      && buildGate < build.indexOf('echo "[bridge] configuring with emcmake"'),
    'the Emscripten verifier must compare emcc against emsdk.version, export the resolved compiler identity, and gate direct builds',
  );
  // Row 46: the manifest records the verified compiler.
  check.require(
    candidate.runText.includes('--emscripten-version "${EMSCRIPTEN_VERSION}"')
      && publish.runText.includes('--emscripten-version "${EMSCRIPTEN_VERSION}"')
      && shellCommands(candidate.runText).includes(`${RELEASE_MANIFEST_COMMAND} --out-dir "\${OUT_DIR}"`)
      && files[RELEASE_MANIFEST_MODULE].includes('emscripten_version: args.emscriptenVersion,'),
    'the asset manifest must record the runtime-verified Emscripten compiler version',
  );
}

// The release and build CLIs the candidate, qualification and publish
// workflows run, and the trusted-checkout forms publish-assets runs.
export const RELEASE_CONTRACT_COMMAND = 'node scripts/release/contract.mjs';
const SD_RELEASE_COMMAND = 'node scripts/release/stable_diffusion.mjs';
export const RELEASE_QUALIFICATION_COMMAND = 'node scripts/release/qualification.mjs';
export const RELEASE_MANIFEST_MODULE = 'scripts/release/manifest.mjs';
export const RELEASE_MANIFEST_COMMAND = `node ${RELEASE_MANIFEST_MODULE}`;
export const PUBLICATION_STATE_COMMAND = 'node scripts/release/publication_state.mjs';
export const EMSCRIPTEN_VERIFIER = 'scripts/build/verify_emscripten_version.mjs';
export const EMSCRIPTEN_VERIFIER_COMMAND = `node ${EMSCRIPTEN_VERIFIER}`;
export const POLICY_CONTRACT_COMMAND = 'node publication-policy/scripts/release/contract.mjs';
export const POLICY_QUALIFICATION_COMMAND = 'node publication-policy/scripts/release/qualification.mjs';
export const POLICY_PUBLICATION_STATE_COMMAND = 'node publication-policy/scripts/release/publication_state.mjs';
export const EXTRACT_ARTIFACT_COMMAND = `${RELEASE_QUALIFICATION_COMMAND} extract-artifact`;
// qualify runs the candidate's own harness, from its checkout.
export const QUALIFY_PHASE_COMMAND = 'node candidate-source/scripts/release/qualification.mjs qualify-phase';
export const ASSEMBLE_ATTESTATION_COMMAND = 'node candidate-source/scripts/release/qualification.mjs assemble-attestation';
const NODE_COMMAND = /(?:^|[\s;&|(`$])node\s/;
const PACKAGE_COMMAND = /\b(?:npm|pnpm|yarn|npx|pip3?|corepack)\b/;
const hasFullActionSha = (uses) => /^[\w./-]+@[0-9a-f]{40}$/.test(uses);

/**
 * A job that runs a node command must set up Node.js 24 with
 * actions/setup-node@v4 before its first one. A `privileged` job (it holds
 * or gates the publication credential) must also set it up without a package
 * cache and never install or run packages, since the release modules it runs
 * are zero-dependency.
 */
export function nodeSetupErrors(workflow, jobName, { privileged = false, pinned = false } = {}) {
  const steps = workflow.jobSteps(jobName);
  const errors = [];
  const firstNode = steps.find((step) => NODE_COMMAND.test(step.run));
  if (firstNode !== undefined) {
    const setups = steps.filter((step) => /^actions\/setup-node@/.test(step.uses));
    const uncached = (step) => !has(step.with, 'cache') && !has(step.with, 'cache-dependency-path');
    const validSetup = (step) => pinned ? hasFullActionSha(step.uses) : step.uses === 'actions/setup-node@v4';
    if (!(setups.length > 0
      && setups[0].index < firstNode.index
      && setups.every((step) => validSetup(step) && String(step.with['node-version']) === '24'
        && (!privileged || uncached(step))))) {
      const reference = pinned ? 'actions/setup-node pinned to a full commit SHA' : 'actions/setup-node@v4';
      errors.push(
        `${workflow.path} job ${jobName} must set up Node.js 24 with ${reference} before its first node command`
          + (privileged ? ', without a package cache' : ''),
      );
    }
  }
  if (privileged && steps.some((step) => PACKAGE_COMMAND.test(step.run))) {
    errors.push(
      `${workflow.path} job ${jobName} must never install or run packages (npm, npx, pnpm, yarn, pip, corepack); `
        + 'the release modules it runs are zero-dependency',
    );
  }
  return errors;
}

// The publish jobs that hold or gate the publication credential.
export const PRIVILEGED_PUBLISH_JOBS = Object.freeze(['validate-request', 'verify-publication-environment', 'publish-assets']);

// Every job of the CI and release stage workflows sets up Node.js 24 before
// it runs node; the privileged publish jobs install nothing.
export function checkNodeSetup({ ci, candidate, qualification, publish }, errors) {
  for (const workflow of [ci, candidate, qualification, publish]) {
    for (const name of Object.keys(workflow.jobs)) {
      const privileged = (workflow === publish && PRIVILEGED_PUBLISH_JOBS.includes(name))
        || (workflow === qualification && name === 'attest');
      errors.push(...nodeSetupErrors(workflow, name, { privileged }));
    }
  }
  const unlisted = PRIVILEGED_PUBLISH_JOBS.filter((name) => !has(publish.jobs, name));
  if (unlisted.length > 0) errors.push(`${publish.path} has no job ${unlisted.join(', ')}; update PRIVILEGED_PUBLISH_JOBS`);
}

function checkPublication({ publish, candidate }, errors) {
  const check = checker(errors);
  const { text, runText } = publish;
  const publishJob = publish.jobRunText('publish-assets');

  // Rows 62 and 64: dispatch-only, with an explicit approval input, and no
  // automatic trigger or reusable entry point.
  const on = mapping(publish.data.on);
  const dispatchInputs = mapping(mapping(on.workflow_dispatch).inputs);
  check.require(
    sameList(Object.keys(on), ['workflow_dispatch'])
      && has(dispatchInputs, 'publish_approved'),
    `${publish.path} must be triggered only by workflow_dispatch (no push, schedule or workflow_call) and take a publish_approved input`,
  );
  const overrideInput = mapping(dispatchInputs.allow_upstream_tag_override);
  check.require(
    has(dispatchInputs, 'allow_upstream_tag_override')
      && overrideInput.type === 'boolean'
      && overrideInput.required === false
      && overrideInput.default === false,
    `${publish.path} must define allow_upstream_tag_override as an optional boolean input defaulting to false`,
  );
  const approval = publish.steps.find((step) => step.run.includes('if [ "${PUBLISH_APPROVED}" != "true" ]'));
  check.require(
    approval !== undefined
      && publish.transitiveNeeds('publish-assets').has(approval.job)
      && publish.transitiveNeeds('verify-publication-environment').has(approval.job)
      && approval.env.PUBLISH_APPROVED === '${{ inputs.publish_approved }}'
      && approval.run.includes('publish_approved=true is required before publication'),
    `${publish.path} must refuse to publish unless the publish_approved input is true`,
  );
  const assetsRepo = publish.steps.find((step) => step.run.includes('if [ "${REQUESTED_ASSETS_REPO}" != "${APPROVED_ASSETS_REPO}" ]'));
  check.require(
    assetsRepo !== undefined
      && assetsRepo.env.REQUESTED_ASSETS_REPO === '${{ inputs.assets_repo }}'
      && assetsRepo.env.APPROVED_ASSETS_REPO === 'leehack/llama-web-bridge-assets',
    `${publish.path} must refuse any assets_repo other than leehack/llama-web-bridge-assets`,
  );
  const validateInputs = publish.step('verify-candidate-and-qualification', 'Validate exact bridge and release inputs');
  const upstreamLookupStep = publish.step('verify-candidate-and-qualification', 'Resolve immutable upstream and native release tag commits');
  const expectedPinGuard = `${RELEASE_CONTRACT_COMMAND} validate-upstream-pin --pin-file bridge-source/llama_cpp.version --upstream-tag "\${UPSTREAM_TAG}" --allow-override "\${ALLOW_UPSTREAM_TAG_OVERRIDE}"`;
  check.require(
    validateInputs !== undefined
      && upstreamLookupStep !== undefined
      && validateInputs.index < upstreamLookupStep.index
      && validateInputs.env.UPSTREAM_TAG === '${{ inputs.upstream_tag }}'
      && validateInputs.env.ALLOW_UPSTREAM_TAG_OVERRIDE === '${{ inputs.allow_upstream_tag_override }}'
      && shellCommands(validateInputs.run).includes(expectedPinGuard)
      && !/\b(?:UPSTREAM_TAG|ALLOW_UPSTREAM_TAG_OVERRIDE)=/.test(runText),
    `${publish.path} must fail early via ${expectedPinGuard}, without deriving UPSTREAM_TAG or ALLOW_UPSTREAM_TAG_OVERRIDE in shell`,
  );
  check.includes(publish.path, runText, [
    'if [ "${GITHUB_REPOSITORY}" != "${BRIDGE_REPO}" ]',
    'if [ "${GITHUB_REF}" != "refs/heads/${bridge_default}" ]',
  ], 'run only in the bridge repository, dispatched from its default branch');

  // Row 63: publication always checks out and verifies the owning repository.
  check.require(
    mapping(publish.data.env).BRIDGE_REPO === 'leehack/llama-web-bridge',
    `${publish.path} must pin BRIDGE_REPO to leehack/llama-web-bridge`,
  );
  const checkouts = publish.steps.filter((step) => /^actions\/checkout@/.test(step.uses));
  check.require(
    checkouts.length > 0 && checkouts.every((step) => step.with['persist-credentials'] === false && (
      step.with.repository === 'leehack/llama-web-bridge-assets'
      || (step.with.repository === 'leehack/llama-web-bridge'
        && ['${{ github.sha }}', '${{ env.BRIDGE_SOURCE_SHA }}'].includes(step.with.ref)))),
    `${publish.path}: every checkout must name leehack/llama-web-bridge at github.sha or BRIDGE_SOURCE_SHA (or the fixed assets repository) and not persist credentials`,
  );
  check.require(
    candidate.runText.includes('--bridge-repo "${BRIDGE_REPO}"')
      && !text.includes('repos/${GITHUB_REPOSITORY}')
      && !candidate.text.includes('repos/${GITHUB_REPOSITORY}'),
    'candidate and publication must verify the owning bridge repository, never the executing one',
  );

  // Row 64: the job token proves the environment policy after the approval
  // check; the privileged job reaches the environment only through that proof.
  const verifyJob = publish.job('verify-publication-environment');
  const verifyStep = publish.jobSteps('verify-publication-environment')
    .find((step) => step.run.includes('echo "environment_name=bridge-assets-publication" >> "${GITHUB_OUTPUT}"'));
  check.require(
    deepEqual(verifyJob.permissions, READ_ONLY_ACTIONS_PERMISSIONS)
      && !containsMatch(verifyJob, SECRETS_CONTEXT)
      && verifyStep !== undefined
      && verifyStep.env.GH_TOKEN === '${{ github.token }}'
      && environmentValidationMissing(verifyStep.run, RELEASE_CONTRACT_COMMAND).length === 0
      && verifyStep.id !== ''
      && mapping(verifyJob.outputs).environment_name === `\${{ steps.${verifyStep.id}.outputs.environment_name }}`
      && publish.transitiveNeeds('verify-publication-environment').has('validate-request'),
    `${publish.path} job verify-publication-environment must run after the approval check with read-only permissions and no secret, validate the environment and its deployment branch policies with github.token and ${RELEASE_CONTRACT_COMMAND} validate-environment, and only then output the environment name`,
  );
  const environmentJobs = Object.keys(publish.jobs).filter((name) => publish.job(name).environment !== undefined);
  check.require(
    sameList(environmentJobs, ['publish-assets'])
      && deepEqual(publish.job('publish-assets').environment, { name: '${{ needs.verify-publication-environment.outputs.environment_name }}' })
      && publish.needs('publish-assets').includes('verify-publication-environment'),
    `${publish.path}: only publish-assets may enter an environment, and only by the name verify-publication-environment outputs`,
  );

  // Row 71: the privileged job revalidates the policy with the job token in the
  // step immediately before its first PAT-bearing step.
  const revalidate = publish.step('publish-assets', 'Revalidate publication environment policy before using PAT');
  const firstPat = publish.jobSteps('publish-assets').find((step) => containsPat(step.raw) || Object.values(step.env).some(containsPat));
  check.require(
    deepEqual(publish.job('publish-assets').permissions, READ_ONLY_ACTIONS_PERMISSIONS)
      && revalidate !== undefined
      && firstPat !== undefined
      && firstPat.index === revalidate.index + 1
      && revalidate.env.GH_TOKEN === '${{ github.token }}'
      && !containsMatch(revalidate.raw, SECRETS_CONTEXT)
      && environmentValidationMissing(revalidate.run, POLICY_CONTRACT_COMMAND).length === 0,
    `${publish.path}: publish-assets must have read-only permissions and revalidate the environment policy with github.token and the trusted publication-policy validator (${POLICY_CONTRACT_COMMAND} validate-environment) in the step immediately before its first PAT-bearing step`,
  );

  // Row 72: the PAT is fail-closed, never printed, and used only by the
  // expected steps.
  errors.push(...validatePublicationPatContract(text, EXPECTED_PUBLICATION_PAT_STEPS));

  // Rows 73-75: exact provenance identities, fetched by immutable asset id,
  // with inputs validated before the first native network request.
  const commands = shellCommands(runText);
  check.includes(publish.path, commands, [
    `${RELEASE_CONTRACT_COMMAND} validate-native-release`,
    '"repos/${NATIVE_REPO}/releases/assets/${asset_id}"',
    '--checksums "${RUNNER_TEMP}/native-release/SHA256SUMS"',
    '--manifest-sha256 "${NATIVE_MANIFEST_SHA256}"',
    'git clone --depth 1 --branch "${UPSTREAM_TAG}"',
    'git clone --depth 1 --branch "${NATIVE_RELEASE_TAG}"',
    'checked-out bridge source does not match the requested full SHA',
    'git ls-remote https://github.com/ggml-org/llama.cpp.git',
    '"refs/tags/${UPSTREAM_TAG}" "refs/tags/${UPSTREAM_TAG}^{}"',
    'resolved upstream tag commit does not match upstream_commit',
    'git ls-remote "https://github.com/${NATIVE_REPO}.git"',
    '"refs/tags/${NATIVE_RELEASE_TAG}" "refs/tags/${NATIVE_RELEASE_TAG}^{}"',
    `${RELEASE_CONTRACT_COMMAND} resolve-tag-commit`,
    '--native-tag-commit "${NATIVE_TAG_COMMIT}"',
    `${RELEASE_CONTRACT_COMMAND} require-correlation-id --orchestrator-correlation-id "\${ORCHESTRATOR_CORRELATION_ID}"`,
    `${RELEASE_CONTRACT_COMMAND} require-repository --repository "\${ASSETS_REPO}" --field assets_repo`,
    `${RELEASE_CONTRACT_COMMAND} require-repository --repository "\${NATIVE_REPO}" --field native_repo`,
  ], 'verify the exact bridge, upstream tag/commit, native tag/commit and native manifest checksum identities, the correlation id and both repositories');
  check.require(
    occurrences(commands, `${RELEASE_CONTRACT_COMMAND} resolve-tag-commit`) >= 3
      && publish.steps.some((step) => step.run.includes('--native-tag-commit "${NATIVE_TAG_COMMIT}"')
        && step.env.NATIVE_TAG_COMMIT === '${{ steps.native_tag.outputs.native_tag_commit }}'),
    `${publish.path} must resolve the upstream and native tag commits itself and check the manifest against the resolved native tag commit (steps.native_tag)`,
  );
  // validate-native-request also rejects a development native release, so
  // both workflows that take native inputs must run it.
  for (const workflow of [publish, candidate]) {
    const nativeRequest = workflow.runText.indexOf(`${RELEASE_CONTRACT_COMMAND} validate-native-request`);
    const upstreamLookup = workflow.runText.indexOf('git ls-remote https://github.com/ggml-org/llama.cpp.git');
    const nativeLookup = workflow.runText.indexOf('git ls-remote "https://github.com/${NATIVE_REPO}.git"');
    const requestSpan = workflow.runText.slice(nativeRequest, nativeLookup);
    check.require(
      nativeRequest >= 0 && nativeRequest < upstreamLookup && upstreamLookup < nativeLookup
        && requestSpan.includes('--native-release-tag "${NATIVE_RELEASE_TAG}"')
        && requestSpan.includes('--upstream-commit "${UPSTREAM_COMMIT}"')
        && requestSpan.includes('--manifest-sha256 "${NATIVE_MANIFEST_SHA256}"'),
      `${workflow.path} must validate native tag, upstream commit, and manifest SHA-256 inputs before the first native network request`,
    );
  }
  // Row 76: preflight and recovery resolve existing asset tags strictly.
  for (const name of ['Verify source ancestry and classify exact remote state', 'Re-fetch and finish or safely classify partial publication']) {
    const step = publish.step('publish-assets', name);
    check.require(
      step !== undefined
        && step.run.includes(`${POLICY_CONTRACT_COMMAND} resolve-tag-commit`)
        && step.run.includes('fetched asset release tag changed after immutable resolution'),
      `${publish.path} step ${name} must resolve the existing asset tag with the strict trusted parser and verify the fetched ref did not change`,
    );
  }
  check.excludes(publish.path, text, ["awk '$2 ~ /\\^\\{\\}$/ {print $1}'"], 'never fall back to an awk tag parser');
  // Row 77: publishes are serialized.
  const concurrency = mapping(publish.data.concurrency);
  check.require(
    concurrency.group === 'publish-bridge-assets-leehack-llama-web-bridge-assets' && concurrency['cancel-in-progress'] === false,
    `${publish.path} must serialize asset publishes (group publish-bridge-assets-leehack-llama-web-bridge-assets, cancel-in-progress: false)`,
  );
  // Row 78: fail-closed classification, honest gates, checksum verification
  // and an atomic push.
  check.includes(publish.path, commands, [
    `${POLICY_PUBLICATION_STATE_COMMAND} classify`,
    `${POLICY_PUBLICATION_STATE_COMMAND} state-changed`,
    `${POLICY_PUBLICATION_STATE_COMMAND} mutation-unknown`,
    `${POLICY_PUBLICATION_STATE_COMMAND} validate-target`,
    'recoverable-partial',
    'publication_outcome',
    'cp "${RUNNER_TEMP}/preflight.json" "${RUNNER_TEMP}/publication-outcome.json"',
    'state_changed()',
    'mutation-unknown',
    'ref-requery-failed',
    'release-requery-failed',
    'classify_remote() (',
    '.reason_code != "invalid-input-or-state"',
    '.orchestrator_correlation_id == env.ORCHESTRATOR_CORRELATION_ID',
    '.candidate_fingerprint == env.CANDIDATE_FINGERPRINT',
    'sha256sum --check sha256sums.txt',
    'git -C assets-repo push --atomic',
  ], 'classify exact retry states, reject failed classifier re-queries, emit outcomes, and recheck after mutation');
  check.require(
    occurrences(runText, '.qualification_gates == {state_persistence:"passed",multimodal:"passed",') >= 3
      && occurrences(runText, 'speech_to_text:"required-automated-qualification",') >= 3
      && !text.includes('speech_to_text:"passed"')
      && !text.includes('text_to_speech:"passed"'),
    `${publish.path} must compare every re-queried manifest with the honest candidate gates, never a candidate-run speech or TTS pass`,
  );
  // Row 79: immutable-release governance is proven before any ref mutation.
  const firstRefMutation = publish.stepIndex('publish-assets', (step) => step.name === 'Apply only the classified ref mutation');
  const governanceCheck = publish.stepIndex('publish-assets',
    (step) => shellCommands(step.run).includes(`${POLICY_CONTRACT_COMMAND} validate-immutable-release-governance`));
  check.require(
    occurrences(publishJob, '"repos/${ASSETS_REPO}/immutable-releases"') >= 3
      && occurrences(shellCommands(publishJob), `${POLICY_CONTRACT_COMMAND} validate-immutable-release-governance`) >= 3
      && publishJob.includes('--repository "${ASSETS_REPO}"')
      && governanceCheck >= 0 && firstRefMutation >= 0 && governanceCheck < firstRefMutation
      && publishJob.includes('immutable-governance-unverified')
      && mapping(publish.data.env).CANDIDATE_PREQUALIFICATION_ARTIFACT_NAME === 'bridge-candidate-prequalification'
      && runText.includes('CANDIDATE_PREQUALIFICATION_ARTIFACT_ID')
      && runText.includes('candidate-prequalification.zip')
      && runText.includes('validate-candidate-prequalification'),
    `${publish.path} must prove immutable-release governance through the repository API before the first ref mutation and bind the candidate's prequalification record`,
  );
  const governanceAssertion = candidate.steps.find((step) => step.run.includes('"${ASSETS_IMMUTABLE_RELEASES_ENABLED}" != "true"'));
  check.require(
    governanceAssertion !== undefined
      && governanceAssertion.env.ASSETS_IMMUTABLE_RELEASES_ENABLED === '${{ inputs.assets_immutable_releases_enabled }}'
      && candidate.runText.includes('--argjson immutable "${ASSETS_IMMUTABLE_RELEASES_ENABLED}"')
      && candidate.runText.includes('assets_immutable_releases_enabled:$immutable'),
    `${candidate.path} must refuse to build unless the dispatcher asserts immutable releases are enabled, and record that assertion`,
  );
  // Row 80: the published release is read back immutable and attested.
  check.includes(`${publish.path} (publish-assets)`, shellCommands(publishJob), [
    '"repos/${ASSETS_REPO}/releases/tags/${RELEASE_TAG}"',
    '"repos/${ASSETS_REPO}/releases/${published_release_id}"',
    'gh release verify "${RELEASE_TAG}" --repo "${ASSETS_REPO}"',
    '--format json',
    `${POLICY_PUBLICATION_STATE_COMMAND} verify-immutable-publication`,
    '--release-by-id-json "${RUNNER_TEMP}/published-release-by-id.json"',
    'immutable-publication-unverified',
    'touch "${RUNNER_TEMP}/ref-push-attempted"',
    'touch "${RUNNER_TEMP}/release-mutation-attempted"',
    'fallback_state="mutation-unknown"',
    'fallback_mutated=null',
  ], "read the new release back by tag and by id, require immutable: true, and verify GitHub's signed release attestation over the exact assets");
  // A failed mutation step (it may continue on error) must still reach the
  // live re-query that decides the outcome.
  const requery = publish.jobSteps('publish-assets').find((step) => step.index > firstRefMutation
    && normalizeSpace(String(step.raw.if ?? '')).includes("steps.mutate.outcome == 'failure'"));
  check.require(
    firstRefMutation >= 0 && requery !== undefined && requery.run.includes(`${POLICY_PUBLICATION_STATE_COMMAND} classify`),
    `${publish.path} must re-query the remote state after a failed ref mutation`,
  );
  const formatProbe = publish.stepIndex('publish-assets', (step) => step.run.includes("gh release verify --help | grep -F -- '--format'"));
  const noopBranch = publishJob.indexOf('elif [ "${post_action}" = "none" ]');
  const finalCheck = publishJob.indexOf('Every complete state is verified');
  check.require(
    formatProbe >= 0 && firstRefMutation >= 0 && formatProbe < firstRefMutation
      && noopBranch >= 0 && finalCheck >= 0 && noopBranch < finalCheck,
    `${publish.path} must probe gh release verify --format support before the first ref mutation and verify every complete state, including the no-op path`,
  );
  // Row 81: an immutable release is never repaired.
  check.excludes(publish.path, text, [
    'gh release delete', 'gh release edit', 'gh release upload', 'upload-release-assets',
    'git push --delete', '--force-with-lease', 'push --force', '-X DELETE',
  ], 'never delete, retag, overwrite or repair a release');
}

function checkNpmPublication(workflow, errors) {
  const { require, includes, excludes } = checker(errors);
  const label = workflow.path;
  const requestJob = 'validate-request';
  const environmentJob = 'verify-npm-environment';
  const stageJob = 'stage-and-verify-package';
  const publishJob = 'publish-npm';
  const expectedJobs = [requestJob, environmentJob, stageJob, publishJob];
  const environment = 'bridge-npm-publication';
  const commandsFor = (job) => shellCommands(workflow.jobRunText(job));
  const triggers = mapping(workflow.data.on);
  const inputs = mapping(mapping(triggers.workflow_dispatch).inputs);
  require(Object.keys(triggers).length === 1 && has(triggers, 'workflow_dispatch')
    && Object.keys(inputs).length === 2
    && inputs.release_tag?.type === 'string' && inputs.release_tag.required === true
    && inputs.publish_approved?.type === 'boolean' && inputs.publish_approved.required === true
    && inputs.publish_approved.default === false,
  `${label} must only dispatch with release_tag and explicit boolean publish_approved inputs`);
  require(deepEqual(workflow.data.permissions, { contents: 'read' }),
    `${label} must grant only contents: read at the workflow level`);
  require(workflow.data.concurrency?.group === 'publish-bridge-npm-llama-web-bridge'
    && workflow.data.concurrency['cancel-in-progress'] === false,
  `${label} must serialize npm publication without canceling an in-progress run`);
  require(deepEqual(Object.keys(workflow.jobs).sort(), [...expectedJobs].sort())
    && deepEqual(workflow.needs(environmentJob), [requestJob])
    && deepEqual(workflow.needs(stageJob), [environmentJob])
    && deepEqual(workflow.needs(publishJob).sort(), [environmentJob, stageJob].sort())
    && workflow.job(publishJob).environment?.name === '${{ needs.verify-npm-environment.outputs.environment_name }}',
  `${label} must depend on the verified environment and staged artifact`);
  require(expectedJobs.every((job) => workflow.job(job).if === undefined
    && workflow.job(job)['runs-on'] === 'ubuntu-latest'
    && workflow.jobSteps(job).every((step) => step.raw.if === undefined)),
  `${label} must run its gates unconditionally on GitHub-hosted Linux`);
  require(workflow.data.env?.BRIDGE_REPO === 'leehack/llama-web-bridge'
    && workflow.data.env?.ASSETS_REPO === 'leehack/llama-web-bridge-assets'
    && workflow.data.env?.RELEASE_TAG === '${{ inputs.release_tag }}',
  `${label} must use the fixed bridge and assets repositories and requested tag`);
  require(!/\b(?:NPM_TOKEN|NODE_AUTH_TOKEN|NPM_AUTH_TOKEN|NPM_CONFIG__AUTH(?:TOKEN)?)\b|:_authToken\b/i.test(workflow.text),
    `${label} must not configure an npm token`);
  excludes(label, workflow.runText, ['--allow-test-fixture'], 'never allow test fixtures');
  const uses = workflow.steps.map((step) => step.uses).filter(Boolean);
  for (const ref of uses) {
    require(hasFullActionSha(ref), `${label} must pin ${ref.split('@')[0]} to a full commit SHA`);
  }
  excludes(label, `${workflow.runText}\n${uses.join('\n')}`, ['build_bridge.sh', 'setup-emsdk'], 'never build release assets');

  const request = commandsFor(requestJob);
  const requestEnv = workflow.jobSteps(requestJob)[0]?.env;
  require(requestEnv?.PUBLISH_APPROVED === '${{ inputs.publish_approved }}'
    && requestEnv?.DISPATCHING_ACTOR === '${{ github.triggering_actor }}'
    && /if \[\[ "\$\{PUBLISH_APPROVED\}" != "true" \]\]; then\n[^\n]+\n exit 1\nfi/.test(request),
  `${label} must require explicit publication approval`);
  includes(label, request, [
    '"${GITHUB_REPOSITORY}" != "${BRIDGE_REPO}"', '"${GITHUB_REF}" != "refs/heads/main"',
    '"${GITHUB_ACTOR}" != "leehack"', '"${DISPATCHING_ACTOR}" != "leehack"', '"${GITHUB_RUN_ATTEMPT}" != "1"',
  ], 'restrict publication to the owner’s first attempt on main');
  includes(label, request, ['"${RELEASE_TAG}" == "v0.0.0" ]]; then'], 'reject fixture version v0.0.0');

  for (const job of [environmentJob, stageJob]) {
    const guard = workflow.jobSteps(job)[0];
    require(isRequiredStep(guard) && guard.uses === ''
      && /if \[\[ "\$\{GITHUB_RUN_ATTEMPT\}" != "1" \]\]; then\n[^\n]+\n exit 1\nfi/.test(shellCommands(guard.run)),
    `${label} job ${job} must refuse any run attempt other than 1 in its first step`);
  }
  const retryBoundary = workflow.jobSteps(publishJob)[0];
  const retryCommands = shellCommands(retryBoundary?.run ?? '').replaceAll(' ||\n ', ' || ');
  const retryCondition = /^if \[\[ (.+) \]\]; then\n echo [^\n]+\n exit 1\nfi$/m.exec(retryCommands)?.[1];
  const expectedRetryCondition = [
    '"\${GITHUB_REPOSITORY}" != "\${BRIDGE_REPO}"', '"\${GITHUB_REF}" != "refs/heads/main"',
    '"\${GITHUB_ACTOR}" != "leehack"', '"\${DISPATCHING_ACTOR}" != "leehack"',
  ].join(' || ');
  require(isRequiredStep(retryBoundary) && retryBoundary.uses === ''
    && retryBoundary.env.DISPATCHING_ACTOR === '\${{ github.triggering_actor }}'
    && retryCondition === expectedRetryCondition,
  `${label} job ${publishJob} must restrict publication and its retries to the owner on main in its first step`);

  for (const job of [environmentJob, stageJob, publishJob]) {
    const checkout = workflow.jobSteps(job)[1];
    require(checkout?.uses.startsWith('actions/checkout@') && checkout.with.ref === '${{ github.sha }}'
      && checkout.with['persist-credentials'] === false && !has(checkout.with, 'repository'),
    `${label} job ${job} must check out the trusted workflow commit without persisting credentials`);
    errors.push(...nodeSetupErrors(workflow, job, { pinned: true }));
  }

  const publish = commandsFor(publishJob);
  for (const job of [environmentJob, publishJob]) {
    const validation = workflow.jobSteps(job).find((step) => step.run.includes('validate-environment'));
    require(validation?.env.GH_TOKEN === '${{ github.token }}',
      `${label} job ${job} must validate the environment with the default job token`);
    includes(`${label} job ${job}`, shellCommands(validation?.run ?? ''), [
      'gh api "repos/${BRIDGE_REPO}/environments/bridge-npm-publication"',
      'gh api "repos/${BRIDGE_REPO}/environments/bridge-npm-publication/deployment-branch-policies"',
      `${RELEASE_CONTRACT_COMMAND} validate-environment --environment-name ${environment}`,
      '--branch-policies-json',
    ], `validate ${environment} with the trusted contract`);
  }
  require(workflow.job(environmentJob).outputs?.environment_name === '${{ steps.environment.outputs.environment_name }}'
    && commandsFor(environmentJob).includes('echo "environment_name=bridge-npm-publication" >> "${GITHUB_OUTPUT}"'),
  `${label} must pass the verified environment identity to the publish job`);

  const stage = commandsFor(stageJob);
  includes(label, stage, [
    'npm ci --ignore-scripts', 'npm run check:js', 'node scripts/ci/verify_ci_reliability.mjs',
    'gh release verify "${RELEASE_TAG}" --repo "${ASSETS_REPO}" --format json',
    'node scripts/release/npm_release.mjs --release-tag "${RELEASE_TAG}"', 'sha256sum --check sha256sums.txt',
    'git merge-base --is-ancestor "${SOURCE}" "${GITHUB_SHA}"',
  ], 'authenticate the immutable release, qualification and checksums before staging');
  includes(label, stage, [
    'node scripts/release/npm_package.mjs stage', '--release-rebuild 0',
    'npm pack "${RUNNER_TEMP}/staged" --ignore-scripts', 'node scripts/release/npm_package.mjs verify-tarball',
  ], 'stage, pack and verify the exact release');
  const upload = workflow.jobSteps(stageJob).find((step) => step.uses.startsWith('actions/upload-artifact@'));
  const download = workflow.jobSteps(publishJob).find((step) => step.uses.startsWith('actions/download-artifact@'));
  require(upload?.id === 'package' && upload.with['if-no-files-found'] === 'error'
    && workflow.job(stageJob).outputs?.artifact_id === '${{ steps.package.outputs.artifact-id }}'
    && download?.with['artifact-ids'] === '${{ needs.stage-and-verify-package.outputs.artifact_id }}'
    && download.with['merge-multiple'] === true,
  `${label} must transfer the verified package by immutable artifact ID`);

  const proof = workflow.jobSteps(publishJob).find((step) => step.run.includes('verify-staging-attempt'));
  require(isRequiredStep(proof) && proof.env.GH_TOKEN === '${{ github.token }}'
    && proof.env.ARTIFACT_ID === '${{ needs.stage-and-verify-package.outputs.artifact_id }}'
    && proof.index < download?.index,
  `${label} must prove first-attempt staging with the default job token before downloading the package`);
  includes(label, shellCommands(proof?.run ?? ''), [
    'if [[ ! "${ARTIFACT_ID}" =~ ^[1-9][0-9]*$ ]]; then',
    'gh api "repos/${BRIDGE_REPO}/actions/runs/${GITHUB_RUN_ID}/attempts/1/jobs?per_page=100"',
    'gh api "repos/${BRIDGE_REPO}/actions/artifacts/${ARTIFACT_ID}"',
    'node scripts/release/npm_package.mjs verify-staging-attempt',
    '--run-id "${GITHUB_RUN_ID}" --artifact-id "${ARTIFACT_ID}" --head-sha "${GITHUB_SHA}"',
  ], 'bind the staged artifact to the first attempt of this run');
  const changelogIndex = workflow.stepIndex(stageJob, (step) => step.run.includes('validate-changelog'));
  includes(label, stage, [
    'git show "${SOURCE}:CHANGELOG.md" > "${RUNNER_TEMP}/CHANGELOG.md"',
    `${RELEASE_CONTRACT_COMMAND} validate-changelog --changelog "\${RUNNER_TEMP}/CHANGELOG.md" --release-tag "\${RELEASE_TAG}"`,
  ], 'require the release changelog section at the signed source commit');
  require(changelogIndex !== -1
    && changelogIndex < workflow.stepIndex(stageJob, (step) => step.run.includes('npm_package.mjs stage')),
  `${label} must check the release changelog before staging the package`);

  includes(label, publish, ['if [[ "${VERSION}" == "0.0.0" || "v${VERSION}" != "${RELEASE_TAG}" ]]; then'],
    'reject fixture version 0.0.0');
  includes(label, publish, [
    'node scripts/release/npm_package.mjs verify-tarball', 'npm --version', 'npm >= 11.5.1',
    'jq -e --arg sha "${EXPECTED_TARBALL_SHA256}" --arg version "${VERSION}"',
    '.tarball_integrity == $checked[0].tarball_integrity',
    '.tarball_sha256 == $sha and .tarball_sha256 == $checked[0].tarball_sha256',
  ], 're-verify the tarball and minimum npm CLI before publishing');
  require(!/(?:^|[\n;&|(`])\s*(?:npm\s+(?!--version\b|publish\b)|npx\s|pnpm\s|yarn\s|corepack\s)/.test(publish)
    && workflow.jobSteps(publishJob).every((step) => !has(step.with, 'cache') && !has(step.with, 'registry-url')),
  `${label} must never install or run other npm packages in the OIDC job`);
  require(workflow.jobSteps(publishJob).filter((step) => /npm (?:publish |--version)/.test(step.run)).every((step) =>
    step.env.NPM_CONFIG_GLOBALCONFIG === '/dev/null'
    && step.env.NPM_CONFIG_USERCONFIG === '${{ runner.temp }}/npm-oidc-user.npmrc'),
  `${label} must isolate npm user and global configuration with distinct paths`);
  includes(label, publish, ['if [[ "${STATUS}" != "404" ]]; then', 'https://registry.npmjs.org/llama-web-bridge/${VERSION}'],
    'refuse to publish an existing or unconfirmed version');
  const publishStep = workflow.jobSteps(publishJob).find((step) => step.run.includes('npm publish '));
  const publishCommand = shellCommands(publishStep?.run ?? '').split('\n').find((line) => line.startsWith('npm publish '));
  includes(label, publishCommand ?? '', ['npm publish "./llama-web-bridge-${VERSION}.tgz" --provenance --access public --tag latest --registry https://registry.npmjs.org --ignore-scripts'],
    'publish the exact tarball with OIDC');
  require(publishCommand?.endsWith(' --fetch-retries=0'), `${label} must disable npm CLI retries on the publish command`);
  require(occurrences(workflow.runText, 'npm publish ') === 1,
    `${label} must publish only from the OIDC job`);
  includes(label, publish, [
    '/actions/runs/${GITHUB_RUN_ID}/attempts/${GITHUB_RUN_ATTEMPT}"',
    'SHA512="$(node scripts/release/npm_registry_readback.mjs)"', 'gh attestation verify "${RUNNER_TEMP}/registry.tgz"',
    '--signer-workflow "${BRIDGE_REPO}/.github/workflows/publish_npm.yml"',
    '.subject == [{name: $subject, digest: {sha512: $sha}}]', '.signature.certificate.runInvocationURI == $run',
    '.predicate.runDetails.metadata.invocationId == $run', 'bridge-npm-publication-outcome.json',
  ], 'read back exact registry bytes and provenance');
  const provenanceCommand = publish.split('\n').find((line) => line.trimStart().startsWith('gh attestation verify ')) ?? '';
  includes(label, ` ${provenanceCommand} `, [
    ' --source-ref refs/heads/main ', ' --source-digest "${GITHUB_SHA}" ', ' --deny-self-hosted-runners ',
  ], 'bind npm provenance to main, the workflow commit and a GitHub-hosted runner');
  const envIndex = workflow.stepIndex(publishJob, (step) => step.run.includes('validate-environment'));
  const verifyIndex = workflow.stepIndex(publishJob, (step) => step.run.includes('verify-tarball'));
  const readbackStep = workflow.jobSteps(publishJob).find((step) => step.run.includes('npm_registry_readback.mjs'));
  require(readbackStep?.env.EXPECTED_INTEGRITY === '${{ steps.tarball.outputs.integrity }}'
    && workflow.job(publishJob).env?.EXPECTED_TARBALL_SHA256 === '${{ needs.stage-and-verify-package.outputs.tarball_sha256 }}',
  `${label} must pass both verified digests to the npm registry readback`);
  require(verifyIndex > download?.index && envIndex > verifyIndex && publishStep?.index > envIndex && readbackStep?.index > publishStep?.index,
    `${label} must verify the artifact and live environment before publishing, then read back the registry`);
}

function checkCandidateAndQualification({ candidate, qualification, publish }, errors) {
  const check = checker(errors);
  const candidateJobs = ['validate-inputs', 'validate-js', 'build-core', 'build-sd-core', 'gate-and-package'];
  check.require(
    sameList(sorted(Object.keys(candidate.jobs)), sorted(candidateJobs)),
    `${candidate.path} must declare the input, JS, core, SD core and packaging jobs`,
  );
  for (const job of candidateJobs) {
    const boundary = candidate.jobSteps(job)[0];
    check.require(
      hasReleaseBoundary(boundary, [
        '"${GITHUB_RUN_ATTEMPT_STRING}" != "1"',
        '"${ASSETS_IMMUTABLE_RELEASES_ENABLED}" != "true"',
        '"${ORCHESTRATOR_CORRELATION_ID}"',
        '"${BRIDGE_SOURCE_SHA}"',
      ]) && boundary.env.GITHUB_RUN_ATTEMPT_STRING === '${{ github.run_attempt }}',
      `${candidate.path} job ${job} must validate the request boundary and refuse any run attempt other than 1`,
    );
  }
  check.includes(candidate.path, shellCommands(candidate.jobRunText('validate-inputs')), [
    'git show "${BRIDGE_SOURCE_SHA}:CHANGELOG.md" > "${RUNNER_TEMP}/CHANGELOG.md"',
    `${RELEASE_CONTRACT_COMMAND} validate-changelog --changelog "\${RUNNER_TEMP}/CHANGELOG.md" --release-tag "\${RELEASE_TAG}"`,
  ], 'require a changelog section for the release tag at the candidate source');
  check.require(
    (candidate.jobRunText('build-core').match(/\.\/scripts\/build\/build_bridge\.sh\b/g) ?? []).length === 1
      && (candidate.jobRunText('build-sd-core').match(/\.\/scripts\/build\/build_bridge\.sh\b/g) ?? []).length === 1
      && (candidate.runText.match(/\.\/scripts\/build\/build_bridge\.sh\b/g) ?? []).length === 2
      && occurrences(candidate.runText, 'npm run check:js') === 1,
    `${candidate.path} must build the candidate exactly once per variant and the SD core once, and run check:js once`,
  );
  check.require(
    !candidate.text.includes(PUBLICATION_PAT_NAME)
      && Object.keys(candidate.jobs).every((name) => candidate.job(name).environment === undefined),
    `${candidate.path} must stay unprivileged: no publication PAT and no environment`,
  );
  const strategy = mapping(candidate.job('build-core').strategy);
  const variants = mapping(strategy.matrix).variant;
  const coreVariants = ['wasm32', 'wasm64', 'wasm32_st', 'wasm64_st'];
  const build = candidate.jobSteps('build-core').find((step) => /\.\/scripts\/build\/build_bridge\.sh\b/.test(step.run));
  check.require(
    strategy['fail-fast'] === true
      && deepEqual(variants, coreVariants)
      && Object.keys(mapping(strategy.matrix)).length === 1
      && build?.env.WEBGPU_BRIDGE_VARIANT === '${{ matrix.variant }}'
      && String(build.env.WEBGPU_BRIDGE_SKIP_JS_CHECK) === '1'
      && !candidate.jobSteps('build-core').some((step) => /^actions\/cache(?:[\/@])/.test(step.uses)),
    `${candidate.path} must build the memory64 and single-thread cores in the fail-fast four-variant matrix, skipping JS checks and Actions caches`,
  );
  check.excludes(candidate.path, candidate.text, [
    'webgpu-core-', 'webgpu-ccache-', 'emcache-', 'EM_CACHE', 'EM_COMPILER_WRAPPER', 'ccache',
  ], 'never reference CI core or compiler caches');
  const modelCachePaths = [
    '~/.cache/llama-web-bridge/state-smoke-models',
    '~/.cache/llama-web-bridge/multimodal-smoke-models',
  ];
  check.require(
    candidate.steps.filter((step) => /^actions\/cache(?:[\/@])/.test(step.uses)).every((step) =>
      step.job === 'gate-and-package' && step.uses === 'actions/cache@v4'
      && sameList(String(step.with.path).trim().split(/\s+/u), modelCachePaths)
      && String(step.with.key).startsWith('release-smoke-')),
    `${candidate.path} Actions cache paths must be limited to the release smoke models`,
  );
  const coreDownloads = candidate.steps.filter((step) => /^actions\/download-artifact@/.test(step.uses));
  const [coreDownload] = coreDownloads;
  const packagingSteps = candidate.jobSteps('gate-and-package');
  const coreGuard = packagingSteps.find((step) => step.id === 'core_artifacts');
  const coreVerification = packagingSteps.find((step) => step.id === 'verify_core_bytes');
  check.require(
    coreDownloads.length === 1 && isRequiredStep(coreDownload) && coreDownload.job === 'gate-and-package'
      && coreDownload.uses === 'actions/download-artifact@v4'
      && coreDownload.with['artifact-ids'] === '${{ steps.core_artifacts.outputs.ids }}'
      && coreDownload.with['merge-multiple'] === true
      && coreDownload.with.path === '${{ runner.temp }}/webgpu_bridge_dist'
      && ['run-id', 'github-token', 'name', 'pattern'].every((key) => !has(coreDownload.with, key)),
    `${candidate.path} must download only the current run's compiled core artifacts`,
  );
  check.require(
    isRequiredStep(coreGuard) && coreDownload !== undefined && coreGuard.index < coreDownload.index
      && coreGuard.run.includes('! "${core}" =~ ^[1-9][0-9]*:[0-9a-f]{64}$')
      && coreGuard.run.includes('",${ids}," == *",${id},"*')
      && coreGuard.run.includes("printf 'ids=%s\\n' \"${ids}\" >> \"${GITHUB_OUTPUT}\""),
    `${candidate.path} must guard positive, distinct core artifact IDs before download`,
  );
  const coreDigest = 'sha256sum "llama_webgpu_core${suffix}.js" "llama_webgpu_core${suffix}.wasm" | sha256sum';
  const coreBuildSteps = candidate.jobSteps('build-core');
  const releasePatchLinks = candidate.step('build-core', 'Verify release patch issue links');
  check.require(
    isRequiredStep(releasePatchLinks) && build !== undefined && releasePatchLinks.index < build.index
      && releasePatchLinks.run.trim().split('\n').map((line) => line.trim()).join('\n')
        === 'if [[ -d patches/llama.cpp ]]; then\nnode scripts/build/llama_cpp_patches.mjs verify-release\nfi',
    candidate.path + " must verify release patch issue links before building a core",
  );
  const stageCore = coreBuildSteps.find((step) => step.id === 'stage_core');
  const identityGate = 'node scripts/build/build_identity.mjs verify'
    + ' --wasm "${OUT_DIR}/llama_webgpu_core${suffix}.wasm"'
    + ' --owner "${BRIDGE_SOURCE_SHA}" --commit "${UPSTREAM_COMMIT}"'
    + ' --compiler "${EMSCRIPTEN_VERSION}" --variant "${VARIANT}"';
  const stageCommands = shellCommands(stageCore?.run ?? '');
  const identityIndex = stageCommands.indexOf(identityGate);
  check.require(
    isRequiredStep(stageCore) && stageCore.env.VARIANT === '${{ matrix.variant }}'
      && stageCore.env.OUT_DIR === '${{ runner.temp }}/webgpu_bridge_dist'
      && stageCommands.includes('set -euo pipefail')
      && identityIndex >= 0 && identityIndex < stageCommands.indexOf('mkdir "${RUNNER_TEMP}/candidate-core"'),
    `${candidate.path} must verify each clean Wasm core identity before staging the pair`,
  );
  const uploadCore = coreBuildSteps.find((step) => step.id === 'upload_core');
  const buildOutputs = mapping(candidate.job('build-core').outputs);
  check.require(
    isRequiredStep(stageCore) && stageCore.run.includes(coreDigest)
      && stageCore.run.includes("printf 'sha256=%s\\n' \"${digest%% *}\" >> \"${GITHUB_OUTPUT}\"")
      && isRequiredStep(uploadCore) && stageCore.index < uploadCore.index
      && uploadCore.uses === 'actions/upload-artifact@v4'
      && uploadCore.with.name === 'candidate-core-${{ matrix.variant }}'
      && uploadCore.with.path === '${{ runner.temp }}/candidate-core/'
      && isRequiredStep(coreVerification) && coreDownload !== undefined && coreDownload.index < coreVerification.index
      && packagingSteps.some((step) => step.name === 'Assemble the candidate distribution' && coreVerification.index < step.index)
      && coreVerification.run.includes(coreDigest)
      && coreVerification.run.includes('"${digest%% *}" != "${expected[index]}"')
      && coreVariants.every((variant) =>
        buildOutputs[variant] === `\${{ matrix.variant == '${variant}' && format('{0}:{1}', steps.upload_core.outputs.artifact-id, steps.stage_core.outputs.sha256) || '' }}`
        && coreGuard?.env[`CORE_${variant.toUpperCase()}`] === `\${{ needs.build-core.outputs.${variant} }}`
        && coreGuard.run.includes(`"\${CORE_${variant.toUpperCase()}}"`)
        && coreVerification.run.includes(`"\${CORE_${variant.toUpperCase()}#*:}"`)),
    `${candidate.path} must verify downloaded core bytes against the producing jobs before assembly`,
  );
  const sdSteps = candidate.jobSteps('build-sd-core');
  const sdBuild = sdSteps.find((step) => /\.\/scripts\/build\/build_bridge\.sh\b/.test(step.run));
  const sdClone = sdSteps.find((step) => step.run.trim() === 'node scripts/build/stable_diffusion_cpp_pin.mjs clone third_party/stable_diffusion_cpp');
  const sdLinks = sdSteps.find((step) => step.run.trim() === 'node scripts/build/stable_diffusion_cpp_patches.mjs verify-release');
  const sdMarkers = sdSteps.find((step) => step.run.includes('node scripts/build/stable_diffusion_cpp_patches.mjs verify third_party/stable_diffusion_cpp'));
  const stageSd = sdSteps.find((step) => step.id === 'stage_sd_core');
  const uploadSd = sdSteps.find((step) => step.id === 'upload_sd_core');
  const sdDigest = 'sha256sum sd_webgpu_core.js sd_webgpu_core.wasm | sha256sum';
  check.require(
    [sdLinks, sdClone, sdBuild, sdMarkers, stageSd, uploadSd].every(isRequiredStep)
      && sdLinks.index < sdBuild.index && sdClone.index < sdBuild.index
      && sdBuild.index < sdMarkers.index && sdMarkers.index < stageSd.index && stageSd.index < uploadSd.index
      && sdBuild.env.WEBGPU_BRIDGE_VARIANT === 'sd'
      && sdBuild.env.SD_CPP_DIR === 'third_party/stable_diffusion_cpp'
      && !sdSteps.some((step) => /^actions\/cache(?:[\/@])/.test(step.uses))
      && stageSd.run.includes(sdDigest)
      && stageSd.run.includes("printf 'sha256=%s\\n' \"${digest%% *}\" >> \"${GITHUB_OUTPUT}\"")
      && uploadSd.uses === 'actions/upload-artifact@v4'
      && uploadSd.with.name === 'candidate-core-sd'
      && mapping(candidate.job('build-sd-core').outputs).sd
        === "${{ format('{0}:{1}', steps.upload_sd_core.outputs.artifact-id, steps.stage_sd_core.outputs.sha256) }}"
      && coreGuard?.env.CORE_SD === '${{ needs.build-sd-core.outputs.sd }}'
      && coreGuard.run.includes('"${CORE_SD}"')
      && coreVerification?.run.includes(sdDigest)
      && coreVerification.run.includes('"${digest%% *}" != "${CORE_SD#*:}"'),
    `${candidate.path} must build the SD core once from the pinned checkout without caches, verify its patch links and markers, and verify its downloaded bytes against build-sd-core before assembly`,
  );
  check.require(
    ['validate-js', 'build-core', 'build-sd-core'].every((job) => sameList(candidate.needs(job), ['validate-inputs']))
      && sameList(sorted(candidate.needs('gate-and-package')), sorted(candidateJobs.slice(0, 4))),
    `${candidate.path} gate-and-package must depend on validate-inputs, validate-js, build-core and build-sd-core`,
  );
  const assemble = candidate.step('gate-and-package', 'Assemble the candidate distribution');
  const install = candidate.step('gate-and-package', 'Install release smoke dependencies');
  const stateGate = packagingSteps.find((step) => step.id === 'state_gate');
  check.require(
    isRequiredStep(assemble) && isRequiredStep(install) && install.index < assemble.index
      && install.run.trim() === 'npm ci --ignore-scripts'
      && assemble.env.OUT_DIR === '${{ runner.temp }}/webgpu_bridge_dist'
      && shellCommands(assemble.run).includes('npm run build:js -- --release-tag "${RELEASE_TAG}" --out-dir "${OUT_DIR}"')
      && stateGate?.env.BRIDGE_EXPECTED_VERSION === '${{ env.RELEASE_TAG }}'
      && assemble.index < stateGate.index,
    `${candidate.path} must build the candidate JavaScript with the release tag and verify it in Chromium`,
  );
  const stateSmoke = 'node scripts/smoke/state_persistence.mjs';
  const gates = {
    state_gate: stateSmoke,
    state_mem64_gate: `${stateSmoke} --memory-mode wasm64`,
    state_st_gate: `${stateSmoke} --threading single`,
    state_mem64_st_gate: `${stateSmoke} --threading single --memory-mode wasm64`,
    multimodal_gate: 'node scripts/smoke/multimodal.mjs',
  };
  check.require(
    Object.entries(gates).every(([id, command]) => packagingSteps.some((step) =>
      step.id === id && step.run.trim() === command && isRequiredStep(step)))
      && packagingSteps.some((step) => step.env.STATE_CONCLUSION === '${{ steps.state_gate.outcome }}'
        && step.env.MULTIMODAL_CONCLUSION === '${{ steps.multimodal_gate.outcome }}'),
    `${candidate.path} must build the memory64 and single-thread cores, run all five gates unconditionally without continue-on-error, and record the state and multimodal outcomes`,
  );
  const uploads = packagingSteps.filter((step) => /^actions\/upload-artifact@/.test(step.uses)).map((step) => step.with.name);
  check.require(
    uploads.includes('exact-webgpu-bridge-dist') && uploads.includes('bridge-candidate-prequalification')
      && candidate.text.includes('pending-automated-qualification'),
    `${candidate.path} must upload exact-webgpu-bridge-dist and the bridge-candidate-prequalification record, with the heavy gates pending automated qualification`,
  );
  // Row 85: every stage is dispatched by the repository owner.
  for (const workflow of [candidate, qualification, publish]) {
    const actor = workflow.steps.find((step) => step.run.includes('"${DISPATCHING_ACTOR}" != "${REPOSITORY_OWNER}"'));
    check.require(
      actor !== undefined
        && actor.env.DISPATCHING_ACTOR === '${{ github.triggering_actor }}'
        && actor.env.REPOSITORY_OWNER === '${{ github.repository_owner }}',
      `${workflow.path} must refuse any dispatching actor other than the repository owner`,
    );
  }
  // Row 86: qualification and publication pin the run actor and first attempt.
  for (const workflow of [qualification, publish]) {
    check.includes(workflow.path, workflow.runText, [
      '"${GITHUB_ACTOR}" != "${REPOSITORY_OWNER}"',
      '"${GITHUB_RUN_ATTEMPT}" != "1"',
    ], 'refuse a non-owner run actor and any run attempt other than 1');
  }
  // Rows 87, 88, 90: publication verifies the attestation against the exact
  // candidate artifact id and first attempts in both of its jobs, with the
  // trusted validators, and never rebuilds.
  const bindingArgs = [
    '--candidate-artifact-id "${CANDIDATE_ARTIFACT_ID}"',
    '--candidate-run-attempt 1',
    '--qualification-run-id "${QUALIFICATION_RUN_ID}"',
    '--qualification-run-attempt 1',
    '--qualification-source-sha "${QUALIFICATION_SOURCE_SHA}"',
  ];
  for (const [job, validator] of [
    ['verify-candidate-and-qualification', RELEASE_QUALIFICATION_COMMAND],
    ['publish-assets', POLICY_QUALIFICATION_COMMAND],
  ]) {
    const verification = publish.jobSteps(job).find((step) => step.run.includes(`${validator} verify-attestation`));
    check.require(
      verification !== undefined && bindingArgs.every((arg) => verification.run.includes(arg)),
      `${publish.path} job ${job} must verify the attestation with ${validator} verify-attestation against the exact candidate artifact id, both first attempts, and the qualification run and source`,
    );
  }
  check.require(
    mapping(publish.job('verify-candidate-and-qualification').outputs).candidate_artifact_id === '${{ steps.runs.outputs.candidate_artifact_id }}'
      && publish.jobSteps('publish-assets').some((step) => step.run.includes('verify-attestation')
        && step.env.CANDIDATE_ARTIFACT_ID === '${{ needs.verify-candidate-and-qualification.outputs.candidate_artifact_id }}')
      && Object.keys(publish.jobs).every((name) => !has(mapping(publish.job(name).outputs), 'qualification_artifact_id')),
    `${publish.path} must carry the proven candidate artifact id into the privileged job and never export a qualification artifact id`,
  );
  check.includes(qualification.path, shellCommands(qualification.runText), [
    '--candidate-artifact-id "${CANDIDATE_ARTIFACT_ID}"',
    '--candidate-run-attempt 1',
    '--qualification-run-id "${GITHUB_RUN_ID}"',
    '--qualification-run-attempt 1',
    '--qualification-source-sha "${GITHUB_SHA}"',
    `${EXTRACT_ARTIFACT_COMMAND} --type candidate --archive "\${RUNNER_TEMP}/candidate.zip" --destination "\${RUNNER_TEMP}/candidate"`,
  ], 'bind the attestation to the exact candidate artifact id, both first attempts, and its own run and source');
  check.includes(publish.path, shellCommands(publish.runText), [
    `${EXTRACT_ARTIFACT_COMMAND} --type candidate --archive "\${RUNNER_TEMP}/candidate.zip" --destination "\${RUNNER_TEMP}/candidate"`,
    `${EXTRACT_ARTIFACT_COMMAND} --type attestation --archive "\${RUNNER_TEMP}/attestation.zip" --destination "\${RUNNER_TEMP}/attestation"`,
    `${EXTRACT_ARTIFACT_COMMAND} --type prequalification --archive "\${RUNNER_TEMP}/candidate-prequalification.zip" `
      + '--destination "${RUNNER_TEMP}/candidate-prequalification"',
    `${RELEASE_QUALIFICATION_COMMAND} verify-run`,
    '--workflow-path "${workflow_path}"',
    '--head-branch "${bridge_default}"',
    'repos/${BRIDGE_REPO}/compare/${head_sha}...${bridge_default}',
    'actions/artifacts/${CANDIDATE_ARTIFACT_ID}/zip',
    'actions/artifacts/${QUALIFICATION_ARTIFACT_ID}/zip',
    '?per_page=100',
    'run_attempt_args=(--run-attempt 1)',
    `${POLICY_QUALIFICATION_COMMAND} verify-attestation`,
    `${POLICY_PUBLICATION_STATE_COMMAND} classify`,
    '--harness-dir bridge-source/scripts',
    `${RELEASE_QUALIFICATION_COMMAND} harness-digest --harness-dir bridge-source/scripts`,
    `${RELEASE_CONTRACT_COMMAND} validate-candidate-prequalification`,
  ], 'prove both run identities on the default-branch line, download all three artifacts by immutable id, and extract and verify them with the trusted validators');
  const publishEnv = mapping(publish.data.env);
  check.require(
    publishEnv.CANDIDATE_WORKFLOW_PATH === '.github/workflows/bridge_candidate.yml'
      && publishEnv.QUALIFICATION_WORKFLOW_PATH === '.github/workflows/bridge_qualification.yml'
      && ['exact-webgpu-bridge-dist', 'verified-qualification-attestation', 'bridge-qualification-outcome']
        .every((name) => publish.text.includes(name)),
    `${publish.path} must pin the candidate and qualification workflow paths and the exact artifact names`,
  );
  check.excludes(publish.path, publish.text, [
    'scripts/build/build_bridge.sh', 'WEBGPU_BRIDGE_BUILD_MEM64', 'WEBGPU_BRIDGE_BUILD_SINGLE_THREAD',
    'setup-emsdk', 'emsdk install', 'emsdk_env.sh', RELEASE_MANIFEST_MODULE,
    'bridge-source/scripts/release/',
  ], 'never rebuild the candidate or run a validator from the historical build source');
  // The one command publish runs from the historical build source reads its
  // Emscripten pin, the version the candidate was built against.
  const historical = [...publish.runText.matchAll(/bridge-source\/scripts\/\S*/g)].map((match) => match[0]);
  check.require(
    sameList(historical, [`bridge-source/${EMSCRIPTEN_VERIFIER}`])
      && publish.runText.includes(`EMSCRIPTEN_VERSION="$(node bridge-source/${EMSCRIPTEN_VERIFIER} --print-pin)"`),
    `${publish.path} may run only node bridge-source/${EMSCRIPTEN_VERIFIER} --print-pin from the historical build source; found ${quoteAll(historical)}`,
  );
  // Row 91: qualification accepts no hand-produced attestation, proves the
  // exact candidate before running the gates on its harness, and holds no PAT.
  check.excludes(qualification.path, qualification.text, [
    'attestation_base64:', 'attestation_json:', 'decode-attestation', PUBLICATION_PAT_NAME,
  ], 'never accept a transported attestation or hold the publication PAT');
  check.includes(qualification.path, shellCommands(qualification.runText), [
    `${RELEASE_QUALIFICATION_COMMAND} verify-run`,
    `${RELEASE_QUALIFICATION_COMMAND} verify-attestation`,
    `${RELEASE_QUALIFICATION_COMMAND} candidate-fingerprint`,
    '--harness-dir candidate-source/scripts',
    'candidate_correlation_id="$(jq -er',
    '"${candidate_correlation_id}" != "${ORCHESTRATOR_CORRELATION_ID}"',
    '?per_page=100',
    '--run-attempt 1',
    'actions/artifacts/${CANDIDATE_ARTIFACT_ID}/zip',
    'repos/${BRIDGE_REPO}/compare/${head_sha}...${bridge_default}',
  ], 'prove the candidate run, first attempt, artifact id and correlation before running the gates on its exact harness');
  requireQualificationNodeHarness(qualification.text, errors);
}

// llamadart#969: the stable-diffusion-native inputs are validated before the
// first request for that release, its manifest.json is fetched by asset id and
// verified against the dispatcher's digest and the source pin, the candidate
// manifest records it, and publication re-verifies the candidate's block.
function checkStableDiffusionProvenance({ candidate, publish }, errors) {
  const check = checker(errors);
  for (const [workflow, sourceDir] of [[candidate, '.'], [publish, 'bridge-source']]) {
    const dispatch = mapping(mapping(mapping(workflow.data.on).workflow_dispatch).inputs);
    const commands = shellCommands(workflow.runText);
    const request = workflow.runText.indexOf(`${SD_RELEASE_COMMAND} validate-native-request`);
    const lookup = workflow.runText.indexOf('git ls-remote "https://github.com/${SD_NATIVE_REPO}.git"');
    check.require(
      ['stable_diffusion_native_tag', 'stable_diffusion_native_manifest_sha256'].every((name) =>
        mapping(dispatch[name]).required === true && mapping(dispatch[name]).type === 'string')
        && workflow.data.env?.SD_NATIVE_REPO === 'leehack/stable-diffusion-native'
        && workflow.data.env?.SD_NATIVE_RELEASE_TAG === '${{ inputs.stable_diffusion_native_tag }}'
        && workflow.data.env?.SD_NATIVE_MANIFEST_SHA256 === '${{ inputs.stable_diffusion_native_manifest_sha256 }}'
        && request >= 0 && request < lookup,
      `${workflow.path} must take the stable-diffusion-native tag and manifest SHA-256 as required inputs and validate them before the first request for that release`,
    );
    check.includes(workflow.path, commands, [
      `${SD_RELEASE_COMMAND} validate-native-request --native-release-tag "\${SD_NATIVE_RELEASE_TAG}" --manifest-sha256 "\${SD_NATIVE_MANIFEST_SHA256}" --source-dir ${sourceDir}`,
      '"refs/tags/${SD_NATIVE_RELEASE_TAG}" "refs/tags/${SD_NATIVE_RELEASE_TAG}^{}"',
      '"repos/${SD_NATIVE_REPO}/releases/assets/${asset_id}"',
      `${SD_RELEASE_COMMAND} validate-native-release --manifest "\${RUNNER_TEMP}/sd-native-release/manifest.json" `
        + '--release-json "${RUNNER_TEMP}/sd-native-release/release.json" --manifest-sha256 "${SD_NATIVE_MANIFEST_SHA256}" '
        + `--native-release-tag "\${SD_NATIVE_RELEASE_TAG}" --native-tag-commit "\${SD_NATIVE_TAG_COMMIT}" --source-dir ${sourceDir})`,
    ], 'verify the stable-diffusion-native release manifest, its tag commit and its upstream commit against the source pin');
  }
  const manifest = candidate.step('gate-and-package', 'Generate schema-v2 manifest and checksums');
  check.require(
    manifest !== undefined
      && manifest.env.SD_NATIVE_COMMIT === '${{ needs.validate-inputs.outputs.sd_native_commit }}'
      && mapping(candidate.job('validate-inputs').outputs).sd_native_commit === '${{ steps.sd_native.outputs.sd_native_commit }}'
      && ['--sd-native-release-tag "${SD_NATIVE_RELEASE_TAG}"', '--sd-native-manifest-sha256 "${SD_NATIVE_MANIFEST_SHA256}"',
        '--sd-native-commit "${SD_NATIVE_COMMIT}"', '--source-dir .'].every((flag) => manifest.run.includes(flag)),
    `${candidate.path} must record the verified stable-diffusion-native release in the manifest`,
  );
  const verifyBlock = publish.step('verify-candidate-and-qualification', "Verify the candidate's stable-diffusion.cpp provenance");
  const upload = publish.step('verify-candidate-and-qualification', 'Upload the verified candidate assets');
  check.require(
    isRequiredStep(verifyBlock) && upload !== undefined && verifyBlock.index < upload.index
      && verifyBlock.env.SD_NATIVE_COMMIT === '${{ steps.sd_native.outputs.sd_native_commit }}'
      && shellCommands(verifyBlock.run).includes(`${SD_RELEASE_COMMAND} verify-candidate --candidate-manifest "\${RUNNER_TEMP}/candidate/manifest.json" --native-release-tag "\${SD_NATIVE_RELEASE_TAG}" --native-manifest-sha256 "\${SD_NATIVE_MANIFEST_SHA256}" --native-commit "\${SD_NATIVE_COMMIT}" --source-dir bridge-source`),
    `${publish.path} must verify the candidate's stable_diffusion block against the source and verified native release before uploading it`,
  );
}

function isRequiredStep(step) {
  return step !== undefined && step.raw.if === undefined && step.raw['continue-on-error'] === undefined;
}

function hasReleaseBoundary(step, conditions) {
  return isRequiredStep(step)
    && step.env.DISPATCHING_ACTOR === '${{ github.triggering_actor }}'
    && step.env.REPOSITORY_OWNER === '${{ github.repository_owner }}'
    && [
      '"${GITHUB_REPOSITORY}" != "${BRIDGE_REPO}"',
      '"${DISPATCHING_ACTOR}" != "${REPOSITORY_OWNER}"',
      '"${GITHUB_REF}" != "refs/heads/${bridge_default}"',
      ...conditions,
    ].every((test) => step.run.includes(test));
}

export function requireQualificationNodeHarness(text, errors, relativePath = WORKFLOWS.qualification) {
  const check = checker(errors);
  const qualification = new Workflow(relativePath, text, errors);
  const jobs = ['qualify-asr', 'qualify-tts', 'attest'];
  check.require(
    sameList(sorted(Object.keys(qualification.jobs)), sorted(jobs))
      && jobs.slice(0, 2).every((job) => qualification.needs(job).length === 0)
      && sameList(sorted(qualification.needs('attest')), jobs.slice(0, 2)),
    `${relativePath} must qualify ASR and TTS in parallel and attest must depend on both`,
  );
  for (const job of jobs) {
    check.require(
      hasReleaseBoundary(qualification.jobSteps(job)[0], [
        '"${GITHUB_ACTOR}" != "${REPOSITORY_OWNER}"',
        '"${GITHUB_RUN_ATTEMPT}" != "1"',
        '"${CANDIDATE_RUN_ID}"',
        '"${ORCHESTRATOR_CORRELATION_ID}"',
      ]),
      `${relativePath} job ${job} must validate the dispatcher and repository boundary and refuse any run attempt other than 1`,
    );
    check.includes(`${relativePath} job ${job}`, shellCommands(qualification.jobRunText(job)), [
      `${RELEASE_QUALIFICATION_COMMAND} verify-run`,
      `${RELEASE_QUALIFICATION_COMMAND} candidate-fingerprint`,
      `${EXTRACT_ARTIFACT_COMMAND} --type candidate --archive "\${RUNNER_TEMP}/candidate.zip" --destination "\${RUNNER_TEMP}/candidate"`,
      '--run-attempt 1',
      'actions/artifacts/${CANDIDATE_ARTIFACT_ID}/zip',
      'repos/${BRIDGE_REPO}/compare/${head_sha}...${bridge_default}',
      '"${candidate_correlation_id}" != "${ORCHESTRATOR_CORRELATION_ID}"',
    ], 'prove the candidate run, first attempt, artifact id and correlation');
    const candidateDownload = qualification.jobSteps(job).find((step) =>
      step.run.includes('actions/artifacts/${CANDIDATE_ARTIFACT_ID}/zip'));
    const candidateIdGuard = 'if [[ ! "${CANDIDATE_ARTIFACT_ID}" =~ ^[1-9][0-9]*$ ]]; then';
    check.require(
      isRequiredStep(candidateDownload) && candidateDownload.run.includes(candidateIdGuard)
        && candidateDownload.run.indexOf(candidateIdGuard) < candidateDownload.run.indexOf('gh api'),
      `${relativePath} job ${job} must guard a positive candidate artifact ID before download`,
    );
  }

  const attestationSteps = qualification.jobSteps('attest');
  const assembly = attestationSteps.find((step) => step.run.includes(ASSEMBLE_ATTESTATION_COMMAND));
  const verification = attestationSteps.find((step) => step.run.includes(`${RELEASE_QUALIFICATION_COMMAND} verify-attestation`));
  const phaseGuard = attestationSteps.find((step) => step.id === 'phase_artifacts');
  const phaseVerification = attestationSteps.find((step) => step.id === 'verify_phase_bytes');
  check.require(
    isRequiredStep(phaseGuard)
      && phaseGuard.run.includes('! "${SPEECH_ARTIFACT_ID}" =~ ^[1-9][0-9]*$')
      && phaseGuard.run.includes('! "${TTS_ARTIFACT_ID}" =~ ^[1-9][0-9]*$')
      && phaseGuard.run.includes('"${SPEECH_ARTIFACT_ID}" = "${TTS_ARTIFACT_ID}"')
      && phaseGuard.run.includes("printf 'speech_id=%s\\ntts_id=%s\\n' \"${SPEECH_ARTIFACT_ID}\" \"${TTS_ARTIFACT_ID}\" >> \"${GITHUB_OUTPUT}\""),
    `${relativePath} attest must guard positive, distinct phase artifact IDs before download`,
  );
  check.require(
    isRequiredStep(phaseVerification) && assembly !== undefined && phaseVerification.index < assembly.index
      && phaseVerification.run.includes('set -euo pipefail')
      && phaseVerification.run.includes('"${SPEECH_SHA256}" "${TTS_SHA256}" | sha256sum -c -')
      && phaseVerification.run.includes("printf '%s  speech/speech-to-text-phase.json\\n%s  tts/text-to-speech-phase.json\\n'"),
    `${relativePath} attest must verify downloaded phase bytes against the producing shards before assembly`,
  );
  check.require(
    isRequiredStep(assembly) && isRequiredStep(verification) && assembly.index < verification.index
      && verification.run.includes('--harness-dir candidate-source/scripts'),
    `${relativePath} attest must run ${ASSEMBLE_ATTESTATION_COMMAND} before trusted ${RELEASE_QUALIFICATION_COMMAND} verify-attestation`,
  );
  check.require(
    !attestationSteps.some((step) => PACKAGE_COMMAND.test(step.run)),
    `${relativePath} attest must never install or run packages`,
  );
  for (const [job, phase, directory] of [
    ['qualify-asr', 'speech_to_text', 'speech'],
    ['qualify-tts', 'text_to_speech', 'tts'],
  ]) {
    const steps = qualification.jobSteps(job);
    const command = `${QUALIFY_PHASE_COMMAND} --phase ${phase} --candidate-run-id "\${CANDIDATE_RUN_ID}"`;
    const qualify = steps.find((step) => shellCommands(step.run).includes(command));
    const before = (predicate) => steps.some((step) =>
      qualify !== undefined && step.index < qualify.index && isRequiredStep(step) && predicate(step));
    const inSource = (step, run) => step.run.trim() === run && step.raw['working-directory'] === 'candidate-source';
    check.require(
      isRequiredStep(qualify)
        && before((step) => step.uses === 'actions/setup-node@v4' && String(step.with['node-version']) === '24')
        && before((step) => inSource(step, 'npm ci --ignore-scripts'))
        && before((step) => inSource(step, 'npx --no-install playwright install --only-shell chromium')),
      `${relativePath} job ${job} must set up Node.js 24, run npm ci --ignore-scripts and install the Playwright Chromium `
        + `in candidate-source before ${command}`,
    );
    const upload = steps.find((step) => step.id === 'upload_phase');
    const digestPath = phase.replaceAll('_', '-') + '-phase.json';
    const prefix = directory.toUpperCase();
    const download = attestationSteps.find((step) =>
      step.with['artifact-ids'] === `\${{ steps.phase_artifacts.outputs.${directory}_id }}`);
    check.require(
      isRequiredStep(upload) && qualify !== undefined && upload.index > qualify.index
        && upload.uses === 'actions/upload-artifact@v4'
        && upload.with.name === `qualification-phase-${phase.replaceAll('_', '-')}`
        && upload.with['if-no-files-found'] === 'error'
        && Number(upload.with['retention-days']) === 1
        && mapping(qualification.job(job).outputs).phase_artifact_id === '${{ steps.upload_phase.outputs.artifact-id }}'
        && phaseGuard?.env[`${prefix}_ARTIFACT_ID`] === `\${{ needs.${job}.outputs.phase_artifact_id }}`
        && isRequiredStep(download) && phaseGuard.index < download.index
        && download.uses === 'actions/download-artifact@v4'
        && download.with['merge-multiple'] === true
        && download.with.path === `\${{ runner.temp }}/phases/${directory}`
        && ['name', 'pattern', 'run-id', 'github-token'].every((key) => !has(download.with, key)),
      `${relativePath} attest must download the ${phase} record by immutable artifact id from ${job}`,
    );
    check.require(
      qualify?.id === 'qualify_phase'
        && qualify.run.includes(`digest="$(sha256sum "\${RUNNER_TEMP}/phase/${digestPath}")"`)
        && qualify.run.includes("printf 'sha256=%s\\n' \"${digest%% *}\" >> \"${GITHUB_OUTPUT}\"")
        && upload?.with.path === `\${{ runner.temp }}/phase/${digestPath}`
        && mapping(qualification.job(job).outputs).phase_sha256 === '${{ steps.qualify_phase.outputs.sha256 }}'
        && phaseVerification?.env[`${prefix}_SHA256`] === `\${{ needs.${job}.outputs.phase_sha256 }}`
        && download !== undefined && download.index < phaseVerification.index,
      `${relativePath} attest must verify the ${phase} digest emitted by ${job}`,
    );
  }
  check.excludes(relativePath, qualification.runText, ['pip install', '-m playwright'], 'never install Python Playwright');
  // Only the lockfile decides the gate dependencies: no other npm install.
  check.require(
    !/\bnpm\s+(?:install|i|add|update|up)\b|\bnpx\s+(?!--no-install\b)/.test(qualification.runText),
    `${relativePath} must install gate dependencies only with npm ci --ignore-scripts and run npx only with --no-install`,
  );
}

function checkModelPins(files, workflows, errors) {
  // Row 119: pins live only where the pin checks compare them.
  for (const relativePath of ['README.md', 'AGENTS.md']) {
    if (files[relativePath].search(SHA256_HEX) >= 0) {
      errors.push(`${relativePath} must hold no SHA-256 pins; CONTRIBUTING.md owns the smoke invocations and their pins`);
    }
  }
  // Rows 120-129.
  const contents = {
    'CONTRIBUTING.md': files['CONTRIBUTING.md'],
    [WORKFLOWS.ci]: workflows.ci.text,
    [WORKFLOWS.candidate]: workflows.candidate.text,
    [WORKFLOWS.qualification]: workflows.qualification.text,
  };
  const pinsByFile = Object.fromEntries(
    MODEL_SHA_PIN_FILES.map((relativePath) => [relativePath, extractModelShaPins(relativePath, contents[relativePath], errors)]),
  );
  requireIdenticalModelShaPins(pinsByFile, errors);
  const roles = Object.fromEntries(
    MODEL_PIN_ROLE_FILES.map((relativePath) => [relativePath, extractModelShaPinRoles(relativePath, contents[relativePath], errors)]),
  );
  const urls = Object.fromEntries(
    MODEL_PIN_ROLE_FILES.map((relativePath) => [relativePath, extractModelUrls(relativePath, contents[relativePath], errors)]),
  );
  for (const relativePath of WORKFLOW_MODEL_SHA_PIN_FILES) {
    requireCompleteWorkflowModelShaPinRoles(relativePath, roles[relativePath], errors);
  }
  requireQualificationModelShaPinRoles(roles[QUALIFICATION_MODEL_PIN_FILE], errors);
  requireIdenticalWorkflowModelShaPinRoles(
    Object.fromEntries(WORKFLOW_MODEL_SHA_PIN_FILES.map((relativePath) => [relativePath, roles[relativePath]])),
    errors,
  );
  requireCanonicalModelShaPins(roles, errors);
  requirePairedModelUrlsAndPins(urls, roles, errors);
  requireIdenticalModelUrls(urls, errors);
  requirePinnedModelUrlRevisions(urls, errors);
  requireMarkdownModelPinRoles('CONTRIBUTING.md', contents['CONTRIBUTING.md'], modelFileNameRoles(urls, errors), errors);
}

function readRequired(relativePath, errors) {
  try {
    return fs.readFileSync(path.join(ROOT, relativePath), 'utf8');
  } catch (error) {
    errors.push(`required file is not readable: ${relativePath}: ${error.message}`);
    return '';
  }
}

function listRequired(relativeDirectory, pattern, errors) {
  try {
    return fs.readdirSync(path.join(ROOT, relativeDirectory)).filter((name) => pattern.test(name)).sort();
  } catch (error) {
    errors.push(`required directory is not readable: ${relativeDirectory}: ${error.message}`);
    return [];
  }
}

function readTestFiles(errors) {
  try {
    const paths = fs.readdirSync(path.join(ROOT, 'tests'), { recursive: true })
      .filter((name) => !String(name).split(path.sep).some((part) => part.startsWith('.')))
      .map((name) => `tests/${String(name).split(path.sep).join('/')}`)
      .filter((relativePath) => fs.statSync(path.join(ROOT, relativePath)).isFile());
    return Object.fromEntries(paths.map((relativePath) => [relativePath, readRequired(relativePath, errors)]));
  } catch (error) {
    errors.push(`required directory is not readable: tests: ${error.message}`);
    return {};
  }
}

/**
 * Runs every check over the repository tree. `overrides` maps a repository
 * path to the text to check in its place (null reads as a missing file, or
 * drops a tests/ file), so the tests can prove each check against a mutated
 * copy of the real files.
 */
export function collectErrors(overrides = {}) {
  const errors = [];
  const read = (relativePath) => {
    if (!has(overrides, relativePath)) return readRequired(relativePath, errors);
    if (overrides[relativePath] === null) {
      errors.push(`required file is not readable: ${relativePath}: overridden as missing`);
      return '';
    }
    return overrides[relativePath];
  };
  // EXPECTED_MODEL_PINS is read once, from the tree; parseExpectedModelPins
  // is tested on its own.
  if (expectedModelPinsError) errors.push(expectedModelPinsError);
  const workflows = Object.fromEntries(Object.entries(WORKFLOWS).map(
    ([key, relativePath]) => [key, new Workflow(relativePath, read(relativePath), errors)],
  ));
  const files = Object.fromEntries([
    'package.json', 'llama_cpp.version', 'emsdk.version', 'README.md', 'AGENTS.md', 'CONTRIBUTING.md',
    EMSCRIPTEN_VERIFIER, 'scripts/build/build_bridge.sh', RELEASE_MANIFEST_MODULE,
  ].map((relativePath) => [relativePath, read(relativePath)]));

  const known = new Set(Object.values(WORKFLOWS));
  const allWorkflows = [
    ...Object.values(workflows),
    ...listRequired('.github/workflows', /\.ya?ml$/, errors)
      .map((name) => `.github/workflows/${name}`)
      .filter((relativePath) => !known.has(relativePath))
      .map((relativePath) => new Workflow(relativePath, read(relativePath), errors)),
  ];
  const testFiles = readTestFiles(errors);
  for (const [relativePath, text] of Object.entries(overrides)) {
    if (!relativePath.startsWith('tests/')) continue;
    if (text === null) delete testFiles[relativePath];
    else testFiles[relativePath] = text;
  }

  checkJsContractTestsRegistered(files['package.json'], testFiles, errors);
  checkSecretReferences(allWorkflows, errors);
  checkPermissions(allWorkflows, errors);
  checkNoContinueOnError(allWorkflows, errors);
  checkNoPython(allWorkflows, errors);
  checkCiRunsContracts(workflows, testFiles, errors);
  checkNodeSetup(workflows, errors);
  checkToolchainPins(workflows, files, errors);
  checkPublication(workflows, errors);
  checkNpmPublication(workflows.publishNpm, errors);
  checkCandidateAndQualification(workflows, errors);
  checkStableDiffusionProvenance(workflows, errors);
  checkModelPins(files, workflows, errors);
  return errors;
}

function main() {
  const errors = collectErrors();
  if (errors.length > 0) {
    console.error('CI reliability contract failed:');
    for (const error of errors) console.error(`- ${error}`);
    return 1;
  }
  console.log('CI reliability contract passed');
  return 0;
}

if (import.meta.main) {
  process.exitCode = main();
}
