import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { chmodSync, copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { parse as parseYaml, stringify as stringifyYaml } from 'yaml';

import { EXPECTED_MODEL_PINS as QUALIFICATION_MODEL_PINS } from '../../scripts/release/qualification.mjs';
import {
  CANONICAL_MODEL_PIN_NAMES,
  EMSCRIPTEN_VERIFIER,
  EXPECTED_MODEL_PINS,
  QUALIFICATION_MODULE,
  ASSEMBLE_ATTESTATION_COMMAND,
  QUALIFY_PHASE_COMMAND,
  RELEASE_CONTRACT_SUITES,
  RELEASE_MANIFEST_MODULE,
  collectErrors as collectRepositoryErrors,
  PUBLICATION_PAT_GUARD_ERROR,
  PUBLICATION_PAT_NAME,
  RELEASE_CONTRACT_COMMAND,
  RELEASE_QUALIFICATION_COMMAND,
  ROOT,
  TEST_COMMAND,
  checkJsContractTestsRegistered,
  extractModelShaPinRoles,
  extractModelUrls,
  modelFileNameRoles,
  parseExpectedModelPins,
  requireCanonicalModelShaPins,
  requireIdenticalModelUrls,
  requireMarkdownModelPinRoles,
  requirePairedModelUrlsAndPins,
  requirePinnedModelUrlRevisions,
  requireQualificationModelShaPinRoles,
  requireQualificationNodeHarness,
  validatePublicationPatContract,
} from '../../scripts/ci/verify_ci_reliability.mjs';

// Contract tests for the CI reliability verifier: the role-aware model pin,
// URL and revision parity checks, and the publication PAT validator's
// adversarial fixtures.

const read = (relativePath) => readFileSync(path.join(ROOT, relativePath), 'utf8');

// EXPECTED_MODEL_PINS is parsed from the JavaScript source of
// scripts/release/qualification.mjs, equals what that module exports, and
// fails closed.
{
  assert.equal(Object.keys(EXPECTED_MODEL_PINS).length, 8);
  for (const pin of Object.values(EXPECTED_MODEL_PINS)) assert.match(pin, /^[0-9a-f]{64}$/);
  const source = read(QUALIFICATION_MODULE);
  assert.deepEqual(parseExpectedModelPins(source), EXPECTED_MODEL_PINS);
  assert.deepEqual(EXPECTED_MODEL_PINS, { ...QUALIFICATION_MODEL_PINS });
  const entry = '  tts_model_sha256: TTS_MODEL_SHA256,\n';
  assert.ok(source.includes(entry));
  assert.throws(() => parseExpectedModelPins(source.replace(entry, '')), /declares 7 pins, expected 8/);
  assert.throws(
    () => parseExpectedModelPins(source.replace(entry, '  tts_model_sha256: UNKNOWN_SHA256,\n')),
    /maps tts_model_sha256 to UNKNOWN_SHA256, which is not a 64-hex constant/,
  );
  assert.throws(
    () => parseExpectedModelPins(source.replace(entry, "  tts_model_sha256: TTS_MODEL_SHA256 + '',\n")),
    /cannot resolve/,
  );
  assert.throws(
    () => parseExpectedModelPins(source.replace(entry, `${entry}  tts_model_sha256: TTS_MODEL_SHA256,\n`)),
    /names tts_model_sha256 twice/,
  );
  // A quoted key and a trailing comment are JavaScript the reader follows.
  assert.deepEqual(
    parseExpectedModelPins(source.replace(entry, "  'tts_model_sha256': TTS_MODEL_SHA256, // the TTS model\n")),
    EXPECTED_MODEL_PINS,
  );
  // A role mapped to another role's constant is the canonical value the
  // workflows are checked against, so the pin parity checks see the swap.
  const swapped = parseExpectedModelPins(source.replace(entry, '  tts_model_sha256: SPEECH_MODEL_SHA256,\n'));
  assert.equal(swapped.tts_model_sha256, EXPECTED_MODEL_PINS.speech_model_sha256);
  const constant = `export const TTS_MODEL_SHA256 = '${EXPECTED_MODEL_PINS.tts_model_sha256}';\n`;
  assert.ok(source.includes(constant));
  assert.throws(() => parseExpectedModelPins(source.replace(constant, `${constant}${constant}`)), /defines TTS_MODEL_SHA256 twice/);
  assert.throws(() => parseExpectedModelPins(source.replace(constant, constant.replace(/'[0-9a-f]{64}'/, "'abc'"))),
    /TTS_MODEL_SHA256, which is not a 64-hex constant/);
  assert.throws(() => parseExpectedModelPins(source.replace(constant, constant.replace('export const', 'const'))),
    /TTS_MODEL_SHA256, which is not a 64-hex constant/);
  assert.throws(() => parseExpectedModelPins(source.replace('export const EXPECTED_MODEL_PINS = Object.freeze({', 'export const EXPECTED_MODEL_PINS = ({')),
    /no export const EXPECTED_MODEL_PINS = Object.freeze/);
  assert.throws(() => parseExpectedModelPins(''), /no export const EXPECTED_MODEL_PINS/);
  // The retired Python syntax is not read.
  assert.throws(() => parseExpectedModelPins('TTS_MODEL_SHA256 = (\n    "' + 'a'.repeat(64) + '"\n)\nEXPECTED_MODEL_PINS = {\n    "tts_model_sha256": TTS_MODEL_SHA256,\n}\n'),
    /no export const EXPECTED_MODEL_PINS/);
}

// --- Model pin parity ------------------------------------------------------

const SPEECH_REVISION = '928ab958557df9aa2ef1c93e0e83c7ad0933fae2';
const TTS_REVISION = 'ca27d74bc954b73dadab5b71ca265d87fc861a7c';
const ASR_REPO = `https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF/resolve/${SPEECH_REVISION}`;
const TTS_REPO = `https://huggingface.co/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF/resolve/${TTS_REVISION}`;
const MODEL_URLS = {
  LLAMA_WEBGPU_SMOKE_MODEL: 'https://huggingface.co/aladar/llama-2-tiny-random-GGUF/resolve/main/llama-2-tiny-random.gguf',
  LLAMA_WEBGPU_MULTIMODAL_MODEL: 'https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf',
  LLAMA_WEBGPU_MULTIMODAL_MMPROJ: 'https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/mmproj-F16.gguf',
  LLAMA_WEBGPU_SPEECH_MODEL: `${ASR_REPO}/Qwen3-ASR-0.6B-Q8_0.gguf?download=true`,
  LLAMA_WEBGPU_SPEECH_MMPROJ: `${ASR_REPO}/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf?download=true`,
  LLAMA_WEBGPU_SPEECH_AUDIO: 'https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_en.wav',
  LLAMA_WEBGPU_TTS_MODEL: `${TTS_REPO}/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf?download=true`,
  LLAMA_WEBGPU_TTS_MMPROJ: `${TTS_REPO}/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf?download=true`,
};
const BUILD_ROLES = [
  'LLAMA_WEBGPU_SMOKE_MODEL',
  'LLAMA_WEBGPU_MULTIMODAL_MODEL',
  'LLAMA_WEBGPU_MULTIMODAL_MMPROJ',
  'LLAMA_WEBGPU_SPEECH_MODEL',
  'LLAMA_WEBGPU_SPEECH_MMPROJ',
  'LLAMA_WEBGPU_TTS_MODEL',
  'LLAMA_WEBGPU_TTS_MMPROJ',
];
const QUALIFICATION_ROLES = [
  'LLAMA_WEBGPU_SPEECH_MODEL',
  'LLAMA_WEBGPU_SPEECH_MMPROJ',
  'LLAMA_WEBGPU_SPEECH_AUDIO',
  'LLAMA_WEBGPU_TTS_MODEL',
  'LLAMA_WEBGPU_TTS_MMPROJ',
];
const DOCUMENTED_ROLES = [
  ['--model-url', MODEL_URLS.LLAMA_WEBGPU_SMOKE_MODEL, '--model-sha256', 'state_smoke_model_sha256'],
  ['--model-path', '/path/to/Qwen3.5-0.8B-Q4_K_M.gguf', '--model-sha256', 'multimodal_model_sha256'],
  ['--mmproj-path', '/path/to/mmproj-F16.gguf', '--mmproj-sha256', 'multimodal_mmproj_sha256'],
  ['--model-path', '/path/to/Qwen3-ASR-0.6B-Q8_0.gguf', '--model-sha256', 'speech_model_sha256'],
  ['--mmproj-path', '/path/to/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf', '--mmproj-sha256', 'speech_mmproj_sha256'],
  ['--model-path', '/path/to/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf', '--model-sha256', 'tts_model_sha256'],
  ['--mmproj-path', '/path/to/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf', '--mmproj-sha256', 'tts_mmproj_sha256'],
];
const CI_PATH = '.github/workflows/ci.yml';
const CANDIDATE_PATH = '.github/workflows/bridge_candidate.yml';

for (const [name, mutate, message] of [
  ['core cache restore keys', (jobs) => { jobs['build-core'].steps.find((step) => step.id === 'core-cache').with['restore-keys'] = 'webgpu-core-v1-'; }, 'exact-key core cache'],
  ['missing core cache fingerprint step', (jobs) => {
    const build = jobs['build-core'];
    build.steps = build.steps.filter((step) => step.id !== 'native-inputs');
  }, 'must fingerprint the checked-out native input tree'],
  ...['src', 'patches/llama.cpp', 'scripts/build', 'scripts/release/unicode15.mjs', '.github/workflows/ci.yml'].map((input) => [`missing ${input} in the native input tree scope`, (jobs) => {
    const step = jobs['build-core'].steps.find((step) => step.id === 'native-inputs');
    step.run = step.run.replace(`${input} `, '');
  }, 'must fingerprint the checked-out native input tree']),
  ['core cache key without its tree fingerprint', (jobs) => {
    const cache = jobs['build-core'].steps.find((step) => step.id === 'core-cache').with;
    cache.key = cache.key.replace('steps.native-inputs.outputs.sha256', "hashFiles('src/**')");
  }, 'exact-key core cache'],
  ['combined core cache action', (jobs) => {
    jobs['build-core'].steps.find((step) => step.id === 'core-cache').uses = 'actions/cache@v4';
  }, 'exact-key core cache'],
  ['ungated core cache save', (jobs) => {
    delete jobs['build-core'].steps.find((step) => step.name === 'Save built core').if;
  }, 'save the core cache only on a main push after copying the core files'],
  ['missing carried-patch marker check', (jobs) => {
    const build = jobs['build-core'];
    build.steps = build.steps.filter((step) => step.name !== 'Verify carried patches in built core');
  }, 'verify carried-patch markers in restored and newly built cores'],
  ['cache-hit bypass of carried-patch marker check', (jobs) => {
    jobs['build-core'].steps.find((step) => step.name === 'Verify carried patches in built core').if = "steps.core-cache.outputs.cache-hit != 'true'";
  }, 'verify carried-patch markers in restored and newly built cores'],
  ['missing wasm64_st build', (jobs) => { jobs['build-core'].strategy.matrix.variant.pop(); }, 'four core build variants'],
  ['missing image bridge staleness check', (jobs) => {
    const step = jobs.checks.steps.find((step) => step.name === 'Validate JS bridge build');
    step.run = step.run.replace(/^git diff --exit-code -- js\/llama_webgpu_image_bridge.*$/m, '');
  }, 'tracked generated image bridge outputs are current'],
  ['missing Qwen runtime cell', (jobs) => {
    jobs['smoke-grammar-qwen'].strategy.matrix.exclude = [{ memory: 'wasm64', runtime: 'direct' }];
  }, 'four Qwen grammar cells'],
]) {
  test(`CI reliability rejects ${name}`, () => {
    const workflow = parseYaml(read(CI_PATH));
    mutate(workflow.jobs);
    assertRejected(collectRepositoryErrors({ [CI_PATH]: stringifyYaml(workflow) }), message);
  });
}

for (const guarded of [{ if: false }, { 'continue-on-error': true }]) {
  test(`CI reliability rejects ${Object.keys(guarded)[0]} on any smoke step`, () => {
    const workflow = parseYaml(read(CI_PATH));
    for (const name of ['smoke-core', 'smoke-resume', 'smoke-multimodal', 'smoke-grammar-qwen']) {
      const smokes = workflow.jobs[name].steps.filter((step) => /node (?:scripts\/smoke\/|--test tests\/bridge\/)/.test(step.run ?? ''));
      assert.ok(smokes.length, name);
      for (const step of smokes) {
        Object.assign(step, guarded);
        assertRejected(collectRepositoryErrors({ [CI_PATH]: stringifyYaml(workflow) }), 'unconditionally without continue-on-error');
        delete step[Object.keys(guarded)[0]];
      }
    }
  });
}

for (const [job, env] of [
  ['smoke-core', { LLAMA_WEBGPU_SMOKE_MODEL_URL: '' }],
  ['smoke-resume', { LLAMA_WEBGPU_SMOKE_MODEL_PATH: '/cached-only.gguf' }],
  ['smoke-multimodal', { LLAMA_WEBGPU_MULTIMODAL_MMPROJ_URL: '' }],
  ['smoke-grammar-qwen', { LLAMA_WEBGPU_SMOKE_MODEL_PATH: '/cached-only.gguf' }],
]) {
  test(`CI reliability rejects a cache-only model input in ${job}`, () => {
    const workflow = parseYaml(read(CI_PATH));
    workflow.jobs[job].env = env;
    const errors = collectRepositoryErrors({ [CI_PATH]: stringifyYaml(workflow) });
    assertRejected(errors.filter((error) => error.includes(`job ${job} step `)), 'must use a downloadable checksum-pinned');
  });
}

for (const prefix of ['webgpu-ccache-v3-', 'webgpu-core-v1-']) {
  test(`CI reliability rejects ${prefix} in the candidate`, () => {
    const candidate = parseYaml(read(CANDIDATE_PATH));
    candidate.env = { ...candidate.env, CI_CACHE_KEY: `${prefix}test` };
    assertRejected(collectRepositoryErrors({ [CANDIDATE_PATH]: stringifyYaml(candidate) }), 'must never reference CI core or compiler caches');
  });
}
const QUALIFICATION_PATH = '.github/workflows/bridge_qualification.yml';

function workflow(roles, { urls = {}, pins = {} } = {}) {
  const resolvedUrls = { ...MODEL_URLS, ...urls };
  const resolvedPins = { ...EXPECTED_MODEL_PINS, ...pins };
  const lines = ['name: fixture', 'on: push', 'env:'];
  for (const role of roles) {
    const name = CANONICAL_MODEL_PIN_NAMES[`${role}_SHA256`];
    lines.push(`      ${role}_URL: ${resolvedUrls[role]}`);
    lines.push(`      ${role}_SHA256: ${resolvedPins[name]}`);
  }
  return `${lines.join('\n')}\n`;
}

function markdown({ pins = {}, roles = DOCUMENTED_ROLES } = {}) {
  const resolved = { ...EXPECTED_MODEL_PINS, ...pins };
  const lines = ['```bash', 'node scripts/smoke/example.mjs \\'];
  for (const [roleFlag, value, pinFlag, name] of roles) {
    lines.push(`  ${roleFlag} ${value} \\`);
    lines.push(`  ${pinFlag} ${resolved[name]} \\`);
  }
  lines.push('  --artifacts-dir /tmp/example');
  lines.push('```');
  return `${lines.join('\n')}\n`;
}

function collectErrors({ ci, candidate, qualification, contributing } = {}) {
  const contents = {
    [CI_PATH]: ci ?? workflow(BUILD_ROLES),
    [CANDIDATE_PATH]: candidate ?? workflow(BUILD_ROLES),
    [QUALIFICATION_PATH]: qualification ?? workflow(QUALIFICATION_ROLES),
  };
  const errors = [];
  const roles = {};
  const urls = {};
  for (const [file, content] of Object.entries(contents)) roles[file] = extractModelShaPinRoles(file, content, errors);
  for (const [file, content] of Object.entries(contents)) urls[file] = extractModelUrls(file, content, errors);
  requireQualificationModelShaPinRoles(roles[QUALIFICATION_PATH], errors);
  requireCanonicalModelShaPins(roles, errors);
  requirePairedModelUrlsAndPins(urls, roles, errors);
  requireIdenticalModelUrls(urls, errors);
  requirePinnedModelUrlRevisions(urls, errors);
  requireMarkdownModelPinRoles('CONTRIBUTING.md', contributing ?? markdown(), modelFileNameRoles(urls, errors), errors);
  return errors;
}

function assertRejected(errors, fragment) {
  assert.ok(errors.length > 0, 'expected at least one error');
  assert.ok(errors.some((error) => error.includes(fragment)), `no error contained ${JSON.stringify(fragment)}: ${errors.join('\n')}`);
}

const without = (roles, dropped) => roles.filter((role) => role !== dropped);

// fixture baseline accepted
assert.deepEqual(collectErrors(), []);

// repository tree accepted
assert.deepEqual(collectErrors({
  ci: read(CI_PATH),
  candidate: read(CANDIDATE_PATH),
  qualification: read(QUALIFICATION_PATH),
  contributing: read('CONTRIBUTING.md'),
}), []);

// markdown-only role swap rejected
{
  const errors = collectErrors({ contributing: markdown({ pins: {
    speech_model_sha256: EXPECTED_MODEL_PINS.speech_mmproj_sha256,
    speech_mmproj_sha256: EXPECTED_MODEL_PINS.speech_model_sha256,
  } }) });
  assertRejected(errors, 'canonical speech_model_sha256 is');
  assertRejected(errors, 'canonical speech_mmproj_sha256 is');
}

// identical cross-workflow swap rejected
{
  const pins = {
    speech_model_sha256: EXPECTED_MODEL_PINS.tts_model_sha256,
    tts_model_sha256: EXPECTED_MODEL_PINS.speech_model_sha256,
  };
  const errors = collectErrors({ ci: workflow(BUILD_ROLES, { pins }), candidate: workflow(BUILD_ROLES, { pins }) });
  assertRejected(errors, 'binds LLAMA_WEBGPU_SPEECH_MODEL_SHA256');
  assertRejected(errors, 'binds LLAMA_WEBGPU_TTS_MODEL_SHA256');
}

// bridge_qualification pin drift rejected
assertRejected(
  collectErrors({ qualification: workflow(QUALIFICATION_ROLES, { pins: { speech_audio_sha256: '0'.repeat(64) } }) }),
  'canonical speech_audio_sha256 is',
);

// URL drift rejected
assertRejected(
  collectErrors({ candidate: workflow(BUILD_ROLES, { urls: {
    LLAMA_WEBGPU_MULTIMODAL_MMPROJ: 'https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/mmproj-F32.gguf',
  } }) }),
  'LLAMA_WEBGPU_MULTIMODAL_MMPROJ_URL requests different bytes',
);

// revision drift rejected
assertRejected(
  collectErrors({ qualification: workflow(QUALIFICATION_ROLES, { urls: {
    LLAMA_WEBGPU_TTS_MODEL: MODEL_URLS.LLAMA_WEBGPU_TTS_MODEL.replace(TTS_REVISION, 'f'.repeat(40)),
  } }) }),
  'LLAMA_WEBGPU_TTS_MODEL_URL requests different bytes',
);

// dropped qualification role rejected
assertRejected(
  collectErrors({ qualification: workflow(without(QUALIFICATION_ROLES, 'LLAMA_WEBGPU_TTS_MMPROJ')) }),
  'declares model SHA-256 env keys',
);

// extra qualification role rejected
assertRejected(
  collectErrors({ qualification: workflow([...QUALIFICATION_ROLES, 'LLAMA_WEBGPU_SMOKE_MODEL']) }),
  'declares model SHA-256 env keys',
);

// newly unversioned URL rejected
{
  const urls = { LLAMA_WEBGPU_TTS_MODEL: 'https://mirror.example/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf' };
  assertRejected(collectErrors({
    ci: workflow(BUILD_ROLES, { urls }),
    candidate: workflow(BUILD_ROLES, { urls }),
    qualification: workflow(QUALIFICATION_ROLES, { urls }),
  }), 'carrying no revision segment');
}

// duplicate model URL rejected
assertRejected(
  collectErrors({ qualification: `${workflow(QUALIFICATION_ROLES)}      LLAMA_WEBGPU_SPEECH_AUDIO_URL: https://mirror.example/asr_en.wav\n` }),
  'redefines model URL env key',
);

// shared model file name rejected
{
  const urls = { LLAMA_WEBGPU_MULTIMODAL_MMPROJ: `${ASR_REPO}/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf?download=true` };
  assertRejected(
    collectErrors({ ci: workflow(BUILD_ROLES, { urls }), candidate: workflow(BUILD_ROLES, { urls }) }),
    'also downloads',
  );
}

// markdown missing documented pin rejected
assertRejected(
  collectErrors({ contributing: markdown({ roles: DOCUMENTED_ROLES.slice(0, -1) }) }),
  'documented model SHA-256 pins with a role',
);

// markdown duplicate role rejected
assertRejected(
  collectErrors({ contributing: markdown({ roles: [...DOCUMENTED_ROLES, DOCUMENTED_ROLES[0]] }) }),
  'pins canonical state_smoke_model_sha256 again',
);

// uncanonical pin name rejected
{
  CANONICAL_MODEL_PIN_NAMES.LLAMA_WEBGPU_ABSENT_MODEL_SHA256 = 'absent_model_sha256';
  let errors;
  try {
    errors = collectErrors();
  } finally {
    delete CANONICAL_MODEL_PIN_NAMES.LLAMA_WEBGPU_ABSENT_MODEL_SHA256;
  }
  assertRejected(errors, 'that EXPECTED_MODEL_PINS in scripts/release/qualification.mjs does not declare');
}

// URL trailing comment accepted
{
  const audio = `      LLAMA_WEBGPU_SPEECH_AUDIO_URL: ${MODEL_URLS.LLAMA_WEBGPU_SPEECH_AUDIO}`;
  const content = workflow(QUALIFICATION_ROLES).replace(`${audio}\n`, `${audio}  # not a Hugging Face object\n`);
  assert.notEqual(content, workflow(QUALIFICATION_ROLES));
  assert.deepEqual(collectErrors({ qualification: content }), []);
}

// newly mutable revision rejected
{
  const urls = Object.fromEntries(['LLAMA_WEBGPU_SPEECH_MODEL', 'LLAMA_WEBGPU_SPEECH_MMPROJ']
    .map((role) => [role, MODEL_URLS[role].replace(SPEECH_REVISION, 'main')]));
  assertRejected(collectErrors({
    ci: workflow(BUILD_ROLES, { urls }),
    candidate: workflow(BUILD_ROLES, { urls }),
    qualification: workflow(QUALIFICATION_ROLES, { urls }),
  }), 'resolving through a mutable revision');
}

// missing canonical role rejected
assertRejected(
  collectErrors({ qualification: workflow(without(QUALIFICATION_ROLES, 'LLAMA_WEBGPU_SPEECH_AUDIO')) }),
  'speech_audio_sha256',
);

// unnamed role key rejected
assertRejected(
  collectErrors({ qualification: workflow(QUALIFICATION_ROLES).replace('LLAMA_WEBGPU_SPEECH_AUDIO_SHA256', 'LLAMA_WEBGPU_SPEECH_SAMPLE_SHA256') }),
  'CANONICAL_MODEL_PIN_NAMES does not name',
);

// URL without pin rejected
{
  const pin = `      LLAMA_WEBGPU_SPEECH_AUDIO_SHA256: ${EXPECTED_MODEL_PINS.speech_audio_sha256}\n`;
  assertRejected(
    collectErrors({ qualification: workflow(QUALIFICATION_ROLES).replace(pin, '') }),
    'with no matching <ROLE>_SHA256 pin',
  );
}

// pin without URL rejected
{
  const url = `      LLAMA_WEBGPU_SPEECH_AUDIO_URL: ${MODEL_URLS.LLAMA_WEBGPU_SPEECH_AUDIO}\n`;
  assertRejected(
    collectErrors({ qualification: workflow(QUALIFICATION_ROLES).replace(url, '') }),
    'with no matching <ROLE>_URL',
  );
}

// markdown pin without named file rejected
assertRejected(
  collectErrors({ contributing: markdown().replace('  --model-path /path/to/Qwen3-ASR-0.6B-Q8_0.gguf \\\n', '') }),
  'no preceding --model-url',
);

// markdown unknown file rejected
assertRejected(
  collectErrors({ contributing: markdown().replace('/path/to/Qwen3-ASR-0.6B-Q8_0.gguf', '/path/to/Qwen3-ASR-0.6B-Q4_K_M.gguf') }),
  'Qwen3-ASR-0.6B-Q4_K_M.gguf, which',
);

// --- Qualification harness setup --------------------------------------------

// qualify runs the candidate's Node smokes: Node.js 24, npm ci and the
// Playwright Chromium in candidate-source comes before either gate.
test('qualification installs the locked candidate dependencies before each gate', () => {
  const errors = (workflow) => {
    const messages = [];
    requireQualificationNodeHarness(stringifyYaml(workflow), messages);
    return messages;
  };
  const original = () => parseYaml(read(QUALIFICATION_PATH));
  assert.deepEqual(errors(original()), []);
  for (const job of ['qualify-asr', 'qualify-tts']) {
    for (const command of ['npm ci --ignore-scripts', 'npx --no-install playwright install --only-shell chromium']) {
      for (const mutation of [
        (steps, index) => { delete steps[index]['working-directory']; },
        (steps, index) => { steps.push(...steps.splice(index, 1)); },
      ]) {
        const workflow = original();
        const steps = workflow.jobs[job].steps;
        mutation(steps, steps.findIndex((step) => step.run === command));
        assertRejected(errors(workflow), `job ${job} must set up Node.js 24, run npm ci --ignore-scripts`);
      }
    }
    for (const mutation of [
      (step) => { step.run = step.run.replace(QUALIFY_PHASE_COMMAND, 'node candidate-source/scripts/release/qualification.mjs run-gates'); },
      (step) => { step.run = step.run.replace(QUALIFY_PHASE_COMMAND, 'node scripts/release/qualification.mjs qualify-phase'); },
    ]) {
      const workflow = original();
      mutation(workflow.jobs[job].steps.find((step) => step.run?.includes(QUALIFY_PHASE_COMMAND)));
      assertRejected(errors(workflow), `job ${job} must set up Node.js 24, run npm ci --ignore-scripts`);
    }
  }
  const workflow = original();
  workflow.jobs['qualify-tts'].steps.push({ run: 'python3 -m pip install --user playwright==1.63.0' });
  assertRejected(errors(workflow), 'must never install Python Playwright; found: "pip install"');
});

// --- Publication PAT contract ------------------------------------------------

const EXPECTED_STEPS = [['publish-assets', 'Safe publication']];

// The safe fixture binds the PAT through a YAML merge key to another variable.
assert.deepEqual(validatePublicationPatContract(`
env: &publication-env
  RELEASE_CREDENTIAL: '\${{ secrets.WEBGPU_BRIDGE_ASSETS_PAT }}'
jobs:
  publish-assets:
    steps:
      - name: Safe publication
        env:
          <<: *publication-env
        run: |
          set -euo pipefail
          # The credential guard must be the first executable block after setup.
          if [ -z "\${RELEASE_CREDENTIAL}" ]; then
            echo "error: WEBGPU_BRIDGE_ASSETS_PAT is required for asset publication"
            exit 1
          fi
          git -C assets push origin main
`, EXPECTED_STEPS), []);

{
  const canonicalGuard = `if [ -z "\${TOKEN_ALIAS}" ]; then\n  echo "${PUBLICATION_PAT_GUARD_ERROR}"\n  exit 1\nfi`;
  const canonicalScript = `set -euo pipefail\n${canonicalGuard}`;
  const guardError = 'canonical executable empty-token guard for TOKEN_ALIAS';
  const unsafeScripts = {
    'missing guard': ['set -euo pipefail\ntrue', guardError],
    'non-executing false-and-exit empty-token block': [`set -euo pipefail\nfalse && ${canonicalGuard}`, guardError],
    'single-quoted non-expanding parameter guard': [
      "set -euo pipefail\n: '${TOKEN_ALIAS:?WEBGPU_BRIDGE_ASSETS_PAT is required}'\ngit -C assets push origin main",
      guardError,
    ],
    'indirect gh invocation before guard': [
      `set -euo pipefail\nclient=gh\n"\${client}" api repos/example/assets\n${canonicalGuard}`,
      guardError,
    ],
    'set -x': [`${canonicalScript}\nset -x`, 'set -x/xtrace'],
    printenv: [`${canonicalScript}\nprintenv`, 'through printenv'],
    'bare env': [`${canonicalScript}\nenv`, 'through bare env'],
    'absolute-path env': [`${canonicalScript}\n/usr/bin/env`, 'through bare env'],
    'echo leakage': [`${canonicalScript}\necho "\${TOKEN_ALIAS}"`, 'echo/printf of TOKEN_ALIAS'],
    'printf leakage': [`${canonicalScript}\nprintf '%s' "$TOKEN_ALIAS"`, 'echo/printf of TOKEN_ALIAS'],
    'secret expansion in guard error': [
      'set -euo pipefail\nif [ -z "${TOKEN_ALIAS}" ]; then\n  echo "error: ${TOKEN_ALIAS} is required"\n  exit 1\nfi',
      guardError,
    ],
  };
  for (const [fixtureName, [script, expectedError]] of Object.entries(unsafeScripts)) {
    const indented = script.split('\n').map((line) => `          ${line}\n`).join('');
    const fixture = `
jobs:
  publish-assets:
    steps:
      - name: Safe publication
        env:
          TOKEN_ALIAS: "\${{secrets.WEBGPU_BRIDGE_ASSETS_PAT}}"
        run: |-
${indented}`;
    const errors = validatePublicationPatContract(fixture, EXPECTED_STEPS);
    assert.ok(
      errors.some((error) => error.includes(expectedError)),
      `the PAT contract did not reject ${fixtureName} for the expected reason (${expectedError}): ${errors.join('\n')}`,
    );
  }
}

// A job-level container credential is a PAT reference outside any step env.
{
  const errors = validatePublicationPatContract(`
jobs:
  publish-assets:
    container:
      image: example.invalid/publisher:latest
      credentials:
        username: publisher
        password: \${{ secrets.WEBGPU_BRIDGE_ASSETS_PAT }}
    steps:
      - name: Safe publication
        run: echo safe
`, EXPECTED_STEPS);
  assertRejected(errors, `job publish-assets properties references ${PUBLICATION_PAT_NAME} outside resolved env`);
}

// A PAT-bearing step outside the expected set is rejected, and so is a
// workflow the resolver cannot parse.
assertRejected(validatePublicationPatContract(`
jobs:
  publish-assets:
    steps:
      - name: Unexpected publication
        env:
          TOKEN: \${{ secrets.WEBGPU_BRIDGE_ASSETS_PAT }}
        run: |
          set -euo pipefail
          if [ -z "\${TOKEN}" ]; then
            echo "${PUBLICATION_PAT_GUARD_ERROR}"
            exit 1
          fi
`, EXPECTED_STEPS), 'PAT-bearing steps are');
assertRejected(validatePublicationPatContract('jobs: [unterminated', EXPECTED_STEPS), 'workflow YAML cannot be resolved');

// R1: npm test runs one glob over tests/, check:js runs npm test, and every
// other file under tests/ is a helper that a test imports.
{
  const packageJson = (scripts) => JSON.stringify({ scripts });
  const good = { 'check:js': 'npm run typecheck:js && npm test', test: TEST_COMMAND };
  const files = {
    'tests/bridge/a_test.mjs': "import { x } from './helper.mjs';\nconst late = await import(`./late.mjs`);",
    'tests/bridge/helper.mjs': "export { y as x } from './nested/deep_helper.mjs';",
    'tests/bridge/late.mjs': 'export {};',
    'tests/bridge/nested/deep_helper.mjs': "import '../../shared/bare.mjs';\nexport const y = 1;",
    'tests/bridge/nested/b_test.mjs': '',
    'tests/shared/bare.mjs': '',
  };
  const errorsFor = (json, testFiles) => {
    const errors = [];
    checkJsContractTestsRegistered(json, testFiles, errors);
    return errors;
  };
  assert.deepEqual(errorsFor(packageJson(good), files), []);
  assert.deepEqual(errorsFor(packageJson({ ...good, 'check:js': 'npm run test' }), files), []);
  assert.match(errorsFor(packageJson({ ...good, test: "node --test 'tests/bridge/*_test.mjs'" }), files).join('\n'), /npm test must be exactly/);
  assert.match(errorsFor(packageJson({ ...good, test: `${TEST_COMMAND} || true` }), files).join('\n'), /npm test must be exactly/);
  assert.match(errorsFor(packageJson({ ...good, 'check:js': 'npm run typecheck:js' }), files).join('\n'), /check:js must run npm test/);
  assert.match(errorsFor(packageJson({ ...good, 'check:js': 'npm test || true' }), files).join('\n'), /check:js must run npm test/);
  assert.match(errorsFor('{', files).join('\n'), /package.json is not valid JSON/);
  assert.match(errorsFor(packageJson(good), {}).join('\n'), /no \*_test\.mjs contract tests/);
  const unreached = (extra) => errorsFor(packageJson(good), { ...files, ...extra })
    .map((error) => /^(\S+) is neither/.exec(error)?.[1]);
  // A misnamed test, and a helper imported only by an unrun file, never run.
  assert.deepEqual(unreached({
    'tests/bridge/c.test.mjs': "import './orphan_helper.mjs';",
    'tests/bridge/orphan_helper.mjs': '',
  }), ['tests/bridge/c.test.mjs', 'tests/bridge/orphan_helper.mjs']);
  // Naming a file in a string or path list, or importing a same-named file in
  // another directory, does not reach it.
  assert.deepEqual(unreached({
    'tests/bridge/d_test.mjs': "const listed = ['tests/bridge/e.test.mjs', './e.test.mjs'];",
    'tests/bridge/e.test.mjs': '',
    'tests/other/helper.mjs': '',
  }), ['tests/bridge/e.test.mjs', 'tests/other/helper.mjs']);
  // An interpolated dynamic import cannot be resolved statically.
  assert.deepEqual(unreached({
    'tests/bridge/f_test.mjs': 'await import(`./${name}.mjs`);',
    'tests/bridge/g.mjs': '',
  }), ['tests/bridge/g.mjs']);
}

// --- Release workflow commands ---------------------------------------------

// Every command needle of the candidate, qualification, publish and CI
// checks, proven against a mutated copy of the real file: the tree passes,
// and each mutation (most of them the Python command the Node one replaced)
// is rejected for its own reason.
{
  const PUBLISH_PATH = '.github/workflows/publish_assets.yml';
  const BUILD_SCRIPT = 'scripts/build/build_bridge.sh';
  assert.deepEqual(collectRepositoryErrors(), []);
  // Replace every occurrence of `old` (or only the first, with once) in the
  // real file and return the verifier's errors.
  const mutated = (relativePath, old, replacement, { once = false } = {}) => {
    const text = read(relativePath);
    assert.ok(text.includes(old), `${relativePath} no longer contains ${JSON.stringify(old)}`);
    const changed = once ? text.replace(old, () => replacement) : text.split(old).join(replacement);
    return collectRepositoryErrors({ [relativePath]: changed });
  };
  const cases = [
    // No workflow runs Python (the R2 rule that replaced "CI runs the Python
    // unittest suite").
    [CANDIDATE_PATH, 'node scripts/release/contract.mjs validate-release', 'python3 scripts/release_contract.py validate-release',
      'runs Python ("python3")'],
    [CI_PATH, 'run: node scripts/ci/verify_ci_reliability.mjs', "run: python3 -m unittest discover -s scripts -p '*_test.py'",
      'runs Python ("python3")'],
    [CI_PATH, 'run: node scripts/ci/verify_ci_reliability.mjs', 'run: python -m py_compile x',
      'runs Python ("python")'],
    [PUBLISH_PATH, '          npm ci --ignore-scripts\n', '          npm ci --ignore-scripts\n          pip install -r requirements.txt\n',
      'runs Python ("pip")'],
    [CANDIDATE_PATH, './scripts/build/build_bridge.sh', './scripts/build/build_bridge.py', 'runs Python ("./scripts/build/build_bridge.py")'],
    [CI_PATH, '      - uses: actions/setup-node@v4\n        with:\n          node-version: 24\n      - id: scope',
      '      - uses: actions/setup-python@v5\n        with:\n          node-version: 24\n      - id: scope', 'runs Python (actions/setup-python@v5)'],
    [CI_PATH, 'run: node scripts/ci/verify_ci_reliability.mjs', 'run: pipx run check-jsonschema x', 'runs Python ("pipx")'],
    [CI_PATH, 'run: node scripts/ci/verify_ci_reliability.mjs', 'run: uvx ruff check', 'runs Python ("uvx")'],
    [CI_PATH, 'run: node scripts/ci/verify_ci_reliability.mjs', 'run: uv run x', 'runs Python ("uv")'],
    [CI_PATH, 'run: node scripts/ci/verify_ci_reliability.mjs', 'shell: python\n        run: print(1)', 'runs Python (shell: python)'],
    [CI_PATH, 'run: node scripts/ci/verify_ci_reliability.mjs', 'uses: docker://python:3.12-slim', 'runs Python (docker://python:3.12-slim)'],
    [CI_PATH, 'run: node scripts/ci/verify_ci_reliability.mjs', 'run: pytest -q', 'runs Python ("pytest")'],
    [CI_PATH, 'run: node scripts/ci/verify_ci_reliability.mjs', 'run: poetry install', 'runs Python ("poetry")'],
    [CI_PATH, 'run: node scripts/ci/verify_ci_reliability.mjs', 'run: py -3 -m x', 'runs Python ("py")'],
    [CI_PATH, 'run: node scripts/ci/verify_ci_reliability.mjs', 'run: ./tool.pyz', 'runs Python ("./tool.pyz")'],
    [CI_PATH, 'run: node scripts/ci/verify_ci_reliability.mjs', 'uses: astral-sh/setup-uv@v6', 'runs Python (astral-sh/setup-uv@v6)'],
    [CI_PATH, 'run: node scripts/ci/verify_ci_reliability.mjs', 'uses: docker://ghcr.io/astral-sh/uv:latest', 'runs Python (docker://ghcr.io/astral-sh/uv:latest)'],
    [CI_PATH, '    runs-on: ubuntu-latest\n', '    runs-on: ubuntu-latest\n    defaults:\n      run:\n        shell: python3 {0}\n', 'runs Python (shell: python3 {0})', { once: true }],
    [CI_PATH, '    runs-on: ubuntu-latest\n', '    runs-on: ubuntu-latest\n    container: python:3.12\n', 'runs Python (container: python:3.12)', { once: true }],
    // R4: only the publication workflow may reference the PAT.
    [QUALIFICATION_PATH, 'GH_TOKEN: ${{ github.token }}', 'GH_TOKEN: ${{ secrets.WEBGPU_BRIDGE_ASSETS_PAT }}',
      'references the secrets context; only .github/workflows/publish_assets.yml may', { once: true }],
    // R2: CI runs this contract.
    [CI_PATH, 'run: node scripts/ci/verify_ci_reliability.mjs', 'run: true', 'must run the CI reliability contract'],
    // R3: candidate and publish run the release suites through check:js.
    [CANDIDATE_PATH, '          npm run check:js\n', '', 'run the release contract suites (through npm run check:js)'],
    [PUBLISH_PATH, '          node scripts/ci/verify_ci_reliability.mjs\n', '', 'run the release contract suites (through npm run check:js)'],
    // Single-thread build/smoke gates in CI, candidate and publish excludes.
    [CI_PATH, '      - name: Run single-thread state persistence browser smoke\n        env:\n          BRIDGE_DIST_DIR: ${{ runner.temp }}/webgpu_bridge_dist\n        run: node scripts/smoke/state_persistence.mjs --threading single\n',
      '',
      'job smoke-core must run "node scripts/smoke/state_persistence.mjs --threading single" unconditionally without continue-on-error'],
    [CI_PATH, '      - name: Run single-thread memory64 state persistence browser smoke\n        env:\n          BRIDGE_DIST_DIR: ${{ runner.temp }}/webgpu_bridge_dist\n        run: node scripts/smoke/state_persistence.mjs --threading single --memory-mode wasm64\n',
      '',
      'job smoke-core must run "node scripts/smoke/state_persistence.mjs --threading single --memory-mode wasm64" unconditionally without continue-on-error'],
    [CI_PATH, '        run: node scripts/smoke/state_persistence.mjs --threading single\n',
      '        if: false\n        run: node scripts/smoke/state_persistence.mjs --threading single\n',
      'job smoke-core must run "node scripts/smoke/state_persistence.mjs --threading single" unconditionally without continue-on-error'],
    [CI_PATH, '        run: node scripts/smoke/state_persistence.mjs --threading single --memory-mode wasm64\n',
      '        if: false\n        run: node scripts/smoke/state_persistence.mjs --threading single --memory-mode wasm64\n',
      'job smoke-core must run "node scripts/smoke/state_persistence.mjs --threading single --memory-mode wasm64" unconditionally without continue-on-error'],
    [CI_PATH, '        run: node scripts/smoke/state_persistence.mjs --threading single\n',
      '        continue-on-error: true\n        run: node scripts/smoke/state_persistence.mjs --threading single\n',
      'job smoke-core must run "node scripts/smoke/state_persistence.mjs --threading single" unconditionally without continue-on-error'],
    [CI_PATH, '        run: node scripts/smoke/state_persistence.mjs --threading single --memory-mode wasm64\n',
      '        continue-on-error: true\n        run: node scripts/smoke/state_persistence.mjs --threading single --memory-mode wasm64\n',
      'job smoke-core must run "node scripts/smoke/state_persistence.mjs --threading single --memory-mode wasm64" unconditionally without continue-on-error'],
    [CANDIDATE_PATH, '          WEBGPU_BRIDGE_SKIP_JS_CHECK: 1\n', '',
      'must build the memory64 and single-thread cores'],
    [CANDIDATE_PATH, '        id: state_st_gate\n', '        id: state_st_gate_renamed\n',
      'must build the memory64 and single-thread cores'],
    [CANDIDATE_PATH, '        run: node scripts/smoke/state_persistence.mjs --threading single\n',
      '        if: false\n        run: node scripts/smoke/state_persistence.mjs --threading single\n',
      'must build the memory64 and single-thread cores'],
    [CANDIDATE_PATH, '        run: node scripts/smoke/state_persistence.mjs --threading single --memory-mode wasm64\n',
      '        continue-on-error: true\n        run: node scripts/smoke/state_persistence.mjs --threading single --memory-mode wasm64\n',
      'must build the memory64 and single-thread cores'],
    ...['', ' --threading single', ' --js-backed-model-staging', ' --threading single --js-backed-model-staging']
      .map((flags) => {
        const command = `node scripts/smoke/resume_integrity.mjs --baseline-dist-dir "$BRIDGE_DIST_DIR"${flags}`;
        return [CI_PATH, `        run: ${command}\n`, `        if: false\n        run: ${command}\n`,
          `job smoke-resume must run "${command}" unconditionally without continue-on-error`];
      }),
    [CI_PATH, '        run: node scripts/smoke/cross_origin_assets.mjs\n',
      '        if: false\n        run: node scripts/smoke/cross_origin_assets.mjs\n',
      'job smoke-core must run "node scripts/smoke/cross_origin_assets.mjs" unconditionally without continue-on-error'],
    [CI_PATH, '        run: node scripts/smoke/bundler_packaging.mjs\n',
      '        if: false\n        run: node scripts/smoke/bundler_packaging.mjs\n',
      'job smoke-core must run "node scripts/smoke/bundler_packaging.mjs" unconditionally without continue-on-error'],
    [CI_PATH, '        run: npm ci --ignore-scripts --prefix scripts/smoke/bundler_deps\n',
      '        run: npm install --prefix scripts/smoke/bundler_deps\n',
      'job smoke-core must run "npm ci --ignore-scripts --prefix scripts/smoke/bundler_deps" unconditionally without continue-on-error'],
    [CI_PATH, '      - run: npm ci --ignore-scripts\n',
      '      - run: npm ci --ignore-scripts --prefix scripts/smoke/bundler_deps\n',
      'bundler smoke dependencies and execution must stay in smoke-core'],
    ...['', ' --threading single'].map((flags) => {
      const command = `node scripts/smoke/core_abort_recovery.mjs${flags}`;
      return [CI_PATH, `        run: ${command}\n`, `        if: false\n        run: ${command}\n`,
        `job smoke-core must run "${command}" unconditionally without continue-on-error`];
    }),
    ...['', ' --memory-mode wasm64', ' --threading single'].map((flags) => {
      const command = `node scripts/smoke/core_release.mjs${flags}`;
      return [CI_PATH, `        run: ${command}\n`, `        if: false\n        run: ${command}\n`,
        `job smoke-core must run "${command}" unconditionally without continue-on-error`];
    }),
    ...['', ' --memory-mode wasm64'].map((flags) => {
      const command = `node scripts/smoke/remote_fetch_backend.mjs${flags}`;
      return [CI_PATH, `        run: ${command}\n`, `        if: false\n        run: ${command}\n`,
        `job smoke-core must run "${command}" unconditionally without continue-on-error`];
    }),
    [PUBLISH_PATH, '          set -euo pipefail\n          node publication-policy/scripts/release/qualification.mjs verify-attestation',
      '          set -euo pipefail\n          # WEBGPU_BRIDGE_BUILD_SINGLE_THREAD\n          node publication-policy/scripts/release/qualification.mjs verify-attestation',
      'never rebuild the candidate or run a validator from the historical build source'],
    // Rows 44-46: the Emscripten pin, its verifier and the manifest record.
    [CI_PATH, 'node scripts/build/verify_emscripten_version.mjs --print-pin', 'python3 scripts/verify_emscripten_version.py --print-pin',
      'resolve emsdk.version and verify the resolved emcc version before building'],
    [CANDIDATE_PATH, 'node scripts/build/verify_emscripten_version.mjs --emit-github-env', 'python3 scripts/verify_emscripten_version.py --emit-github-env',
      'resolve emsdk.version and verify the resolved emcc version before building'],
    [EMSCRIPTEN_VERIFIER, "spawnSync(emcc, ['--version']", "spawnSync(emcc, ['-v']", 'the Emscripten verifier must compare emcc'],
    [EMSCRIPTEN_VERIFIER, 'if (resolved !== expected)', 'if (false)', 'the Emscripten verifier must compare emcc'],
    [EMSCRIPTEN_VERIFIER, '`EMSCRIPTEN_VERSION=${resolved}\\n`', '`EMSCRIPTEN_VERSION=${expected}\\n`', 'the Emscripten verifier must compare emcc'],
    [EMSCRIPTEN_VERIFIER, "const PIN_NAME = 'emsdk.version';", "const PIN_NAME = 'emsdk.txt';", 'the Emscripten verifier must compare emcc'],
    [BUILD_SCRIPT, 'node "$BRIDGE_DIR/scripts/build/verify_emscripten_version.mjs"', 'python3 "$BRIDGE_DIR/scripts/verify_emscripten_version.py"',
      'and gate direct builds'],
    [BUILD_SCRIPT, 'node "$BRIDGE_DIR/scripts/build/verify_emscripten_version.mjs"\n', '', 'and gate direct builds'],
    // configure echoed before the gate: the gate no longer runs first
    [BUILD_SCRIPT, 'node "$BRIDGE_DIR/scripts/build/verify_emscripten_version.mjs"\n',
      'echo "[bridge] configuring with emcmake"\nnode "$BRIDGE_DIR/scripts/build/verify_emscripten_version.mjs"\n', 'and gate direct builds'],
    [RELEASE_MANIFEST_MODULE, 'emscripten_version: args.emscriptenVersion,', "emscripten_version: '6.0.8',",
      'must record the runtime-verified Emscripten compiler version'],
    [CANDIDATE_PATH, 'node scripts/release/manifest.mjs \\', 'python3 scripts/generate_release_manifest.py \\',
      'must record the runtime-verified Emscripten compiler version'],
    // The environment validators: the trusted checkout before approval, the
    // publication-policy checkout after it.
    [PUBLISH_PATH, 'node scripts/release/contract.mjs validate-environment', 'python3 scripts/release_contract.py validate-environment',
      'job verify-publication-environment must run after the approval check'],
    [PUBLISH_PATH, 'node publication-policy/scripts/release/contract.mjs validate-environment', 'python3 publication-policy/scripts/release_contract.py validate-environment',
      'revalidate the environment policy with github.token and the trusted publication-policy validator'],
    [PUBLISH_PATH, 'node publication-policy/scripts/release/contract.mjs validate-environment', 'node scripts/release/contract.mjs validate-environment',
      'revalidate the environment policy with github.token and the trusted publication-policy validator'],
    // Rows 73-76: exact provenance.
    [PUBLISH_PATH, 'node scripts/release/contract.mjs resolve-tag-commit', 'python3 scripts/release_contract.py resolve-tag-commit',
      'must resolve the upstream and native tag commits itself', { once: true }],
    [CANDIDATE_PATH, 'node scripts/release/contract.mjs validate-native-request', 'true',
      `${CANDIDATE_PATH} must validate native tag, upstream commit, and manifest SHA-256 inputs before the first native network request`],
    [PUBLISH_PATH, 'node scripts/release/contract.mjs validate-native-request', 'python3 scripts/release_contract.py validate-native-request',
      'must validate native tag, upstream commit, and manifest SHA-256 inputs before the first native network request'],
    [PUBLISH_PATH, 'node scripts/release/contract.mjs validate-native-release', 'python3 scripts/release_contract.py validate-native-release',
      `missing: "${RELEASE_CONTRACT_COMMAND} validate-native-release"`],
    [PUBLISH_PATH, 'node scripts/release/contract.mjs require-correlation-id', 'true',
      'the correlation id and both repositories'],
    [PUBLISH_PATH, '--repository "${NATIVE_REPO}" --field native_repo', '--repository "${NATIVE_REPO}" --field assets_repo',
      'the correlation id and both repositories'],
    [PUBLISH_PATH, 'node publication-policy/scripts/release/contract.mjs resolve-tag-commit', 'python3 publication-policy/scripts/release_contract.py resolve-tag-commit',
      'must resolve the existing asset tag with the strict trusted parser', { once: true }],
    // Rows 78-80: classification, governance and readback, all with the
    // trusted publication-policy CLIs.
    [PUBLISH_PATH, 'node publication-policy/scripts/release/publication_state.mjs classify', 'python3 publication-policy/scripts/release_publication_state.py classify',
      'must re-query the remote state after a failed ref mutation'],
    [PUBLISH_PATH, 'node publication-policy/scripts/release/publication_state.mjs classify', 'node bridge-source/scripts/release/publication_state.mjs classify',
      'never rebuild the candidate or run a validator from the historical build source'],
    [PUBLISH_PATH, 'node publication-policy/scripts/release/publication_state.mjs state-changed', 'python3 publication-policy/scripts/release_publication_state.py state-changed',
      'publication_state.mjs state-changed"'],
    [PUBLISH_PATH, 'node publication-policy/scripts/release/publication_state.mjs mutation-unknown', 'python3 publication-policy/scripts/release_publication_state.py mutation-unknown',
      'publication_state.mjs mutation-unknown"'],
    [PUBLISH_PATH, 'node publication-policy/scripts/release/publication_state.mjs validate-target', 'python3 publication-policy/scripts/release_publication_state.py validate-target',
      'publication_state.mjs validate-target"'],
    [PUBLISH_PATH, '&& node publication-policy/scripts/release/publication_state.mjs \\\n              verify-immutable-publication',
      '&& python3 publication-policy/scripts/release_publication_state.py \\\n              verify-immutable-publication',
      'publication_state.mjs verify-immutable-publication"'],
    [PUBLISH_PATH, 'node publication-policy/scripts/release/contract.mjs \\\n            validate-immutable-release-governance',
      'python3 publication-policy/scripts/release_contract.py \\\n            validate-immutable-release-governance',
      'must prove immutable-release governance through the repository API before the first ref mutation'],
    [PUBLISH_PATH, 'node publication-policy/scripts/release/contract.mjs \\\n                 validate-immutable-release-governance',
      'python3 publication-policy/scripts/release_contract.py \\\n                 validate-immutable-release-governance',
      'must prove immutable-release governance through the repository API before the first ref mutation'],
    // Rows 87-91: verify-run, verify-attestation, extraction and qualify.
    [PUBLISH_PATH, 'node scripts/release/qualification.mjs verify-attestation', 'python3 scripts/release_qualification.py verify-attestation',
      'job verify-candidate-and-qualification must verify the attestation with node scripts/release/qualification.mjs verify-attestation'],
    [PUBLISH_PATH, 'node publication-policy/scripts/release/qualification.mjs verify-attestation', 'node bridge-source/scripts/release/qualification.mjs verify-attestation',
      'job publish-assets must verify the attestation with node publication-policy/scripts/release/qualification.mjs verify-attestation'],
    [PUBLISH_PATH, 'node scripts/release/qualification.mjs verify-run', 'python3 scripts/release_qualification.py verify-run',
      `missing: "${RELEASE_QUALIFICATION_COMMAND} verify-run"`],
    [PUBLISH_PATH, 'node scripts/release/qualification.mjs extract-artifact --type candidate', 'node scripts/release/archive.mjs --type candidate',
      'download all three artifacts by immutable id'],
    [PUBLISH_PATH, 'extract-artifact --type attestation', 'extract-artifact --type candidate', 'download all three artifacts by immutable id'],
    [PUBLISH_PATH, 'extract-artifact --type prequalification', 'extract-artifact --type attestation', 'download all three artifacts by immutable id'],
    [PUBLISH_PATH, '--harness-dir bridge-source/scripts)"', '--harness-dir scripts)"', 'download all three artifacts by immutable id'],
    [PUBLISH_PATH, 'node scripts/release/contract.mjs validate-candidate-prequalification', 'true', 'download all three artifacts by immutable id'],
    [PUBLISH_PATH, 'node bridge-source/scripts/build/verify_emscripten_version.mjs --print-pin', 'node scripts/build/verify_emscripten_version.mjs --print-pin',
      'may run only node bridge-source/scripts/build/verify_emscripten_version.mjs --print-pin'],
    [PUBLISH_PATH, 'node scripts/release/contract.mjs validate-release', 'node bridge-source/scripts/release/contract.mjs validate-release',
      'never rebuild the candidate or run a validator from the historical build source'],
    [PUBLISH_PATH, 'node bridge-source/scripts/build/verify_emscripten_version.mjs --print-pin', 'node bridge-source/scripts/release/manifest.mjs --print-pin',
      'never rebuild the candidate or run a validator from the historical build source'],
    [QUALIFICATION_PATH, 'node scripts/release/qualification.mjs verify-run', 'python3 scripts/release_qualification.py verify-run',
      `missing: "${RELEASE_QUALIFICATION_COMMAND} verify-run"`],
    [QUALIFICATION_PATH, 'node scripts/release/qualification.mjs extract-artifact --type candidate', 'node scripts/release/qualification.mjs extract-artifact --type attestation',
      'bind the attestation to the exact candidate artifact id'],
    [QUALIFICATION_PATH, 'node scripts/release/qualification.mjs verify-attestation', 'node candidate-source/scripts/release/qualification.mjs verify-attestation',
      'before trusted node scripts/release/qualification.mjs verify-attestation'],
    [QUALIFICATION_PATH, 'node scripts/release/qualification.mjs candidate-fingerprint', 'python3 scripts/release_qualification.py candidate-fingerprint',
      `missing: "${RELEASE_QUALIFICATION_COMMAND} candidate-fingerprint"`],
    [QUALIFICATION_PATH, QUALIFY_PHASE_COMMAND, 'python3 candidate-source/scripts/release_qualification.py qualify', 'before node candidate-source/scripts/release/qualification.mjs qualify-phase'],
    [QUALIFICATION_PATH, '--harness-dir candidate-source/scripts', '--harness-dir scripts', 'missing: "--harness-dir candidate-source/scripts"'],
    // Node.js 24 before each job's first node command; the privileged publish
    // jobs without a package cache and without packages.
    [QUALIFICATION_PATH, '      - name: Setup Node.js for the trusted contract\n        uses: actions/setup-node@v4\n        with:\n          node-version: 24\n\n', '',
      `${QUALIFICATION_PATH} job qualify-asr must set up Node.js 24 with actions/setup-node@v4 before its first node command`],
    [CANDIDATE_PATH, 'uses: actions/setup-node@v4', 'uses: actions/setup-node@v5',
      `${CANDIDATE_PATH} job validate-inputs must set up Node.js 24`],
    [CI_PATH, '      - uses: actions/setup-node@v4\n        with:\n          node-version: 24\n      - id: scope', '      - id: scope',
      `${CI_PATH} job changes must set up Node.js 24`],
    [PUBLISH_PATH, '      - name: Setup Node.js\n        uses: actions/setup-node@v4\n        with:\n          node-version: 24\n      - name: Fail closed', '      - name: Fail closed',
      `${PUBLISH_PATH} job verify-publication-environment must set up Node.js 24`],
    [PUBLISH_PATH, '      - name: Setup Node.js\n        uses: actions/setup-node@v4\n        with:\n          node-version: 24\n\n      - name: Download gated', '      - name: Download gated',
      `${PUBLISH_PATH} job publish-assets must set up Node.js 24 with actions/setup-node@v4 before its first node command, without a package cache`],
    [PUBLISH_PATH, '        with:\n          node-version: 24\n\n      - name: Download gated', '        with:\n          node-version: 24\n          cache: npm\n\n      - name: Download gated',
      `${PUBLISH_PATH} job publish-assets must set up Node.js 24 with actions/setup-node@v4 before its first node command, without a package cache`],
    [PUBLISH_PATH, '          node-version: 24\n      - name: Fail closed', '          node-version: 22\n      - name: Fail closed',
      `${PUBLISH_PATH} job verify-publication-environment must set up Node.js 24`],
    [PUBLISH_PATH, '          set -euo pipefail\n          node publication-policy/scripts/release/qualification.mjs verify-attestation',
      '          set -euo pipefail\n          npm ci --ignore-scripts\n          node publication-policy/scripts/release/qualification.mjs verify-attestation',
      `${PUBLISH_PATH} job publish-assets must never install or run packages`],
    [PUBLISH_PATH, '          set -euo pipefail\n          gh api "repos/${BRIDGE_REPO}/environments/bridge-assets-publication" \\\n            > "${RUNNER_TEMP}/publication-environment.json"',
      '          set -euo pipefail\n          npx --yes some-package\n          gh api "repos/${BRIDGE_REPO}/environments/bridge-assets-publication" \\\n            > "${RUNNER_TEMP}/publication-environment.json"',
      `${PUBLISH_PATH} job verify-publication-environment must never install or run packages`],
    // Upstream pin match gate and override input on publish_assets.yml.
    [PUBLISH_PATH, '      allow_upstream_tag_override:\n        description: Allow upstream_tag to differ from llama_cpp.version for an intentional out-of-pin release\n        required: false\n        default: false',
      '      allow_upstream_tag_override:\n        description: Allow upstream_tag to differ from llama_cpp.version for an intentional out-of-pin release\n        required: false\n        default: true',
      `${PUBLISH_PATH} must define allow_upstream_tag_override as an optional boolean input defaulting to false`],
    [PUBLISH_PATH, '            --pin-file bridge-source/llama_cpp.version \\',
      '            --pin-file llama_cpp.version \\',
      `${PUBLISH_PATH} must fail early via`],
    [PUBLISH_PATH, '            --allow-override "${ALLOW_UPSTREAM_TAG_OVERRIDE}"',
      '            --allow-override true',
      `${PUBLISH_PATH} must fail early via`],
    [PUBLISH_PATH, '          node scripts/release/contract.mjs validate-upstream-pin \\\n            --pin-file bridge-source/llama_cpp.version \\\n            --upstream-tag "${UPSTREAM_TAG}" \\\n            --allow-override "${ALLOW_UPSTREAM_TAG_OVERRIDE}"\n',
      '',
      `${PUBLISH_PATH} must fail early via`],
    [PUBLISH_PATH, '          node scripts/release/contract.mjs validate-upstream-pin \\\n',
      '          UPSTREAM_TAG="$(tr -d \'[:space:]\' < bridge-source/llama_cpp.version)"\n          node scripts/release/contract.mjs validate-upstream-pin \\\n',
      'without deriving UPSTREAM_TAG or ALLOW_UPSTREAM_TAG_OVERRIDE in shell'],
  ];
  for (const [relativePath, old, replacement, fragment, options] of cases) {
    const errors = mutated(relativePath, old, replacement, options);
    const label = `${relativePath}: ${JSON.stringify(old)} -> ${JSON.stringify(replacement)}`;
    assert.ok(
      errors.some((error) => error.includes(fragment)),
      `${label}: no error contained ${JSON.stringify(fragment)}: ${errors.join('\n') || '(no errors)'}`,
    );
  }
  // R3: each release contract suite must exist under tests/, where npm test
  // runs it.
  assert.ok(RELEASE_CONTRACT_SUITES.length >= 9);
  for (const suite of RELEASE_CONTRACT_SUITES) {
    assertRejected(collectRepositoryErrors({ [suite]: null }), `the release contract suites npm run check:js must run are missing: ${suite}`);
  }
}

console.log('CI reliability verifier tests passed');

{
  const npmPath = '.github/workflows/publish_npm.yml';
  const workflow = read(npmPath);
  const mutations = [
    ['      actions: read\n      contents: read', '      id-token: write\n      actions: read\n      contents: read',
      'job verify-npm-environment must not grant write permissions'],
    ['  GH_HOST: github.com', '  GH_HOST: github.com\n  NPM_TOKEN: example',
      'must not configure an npm token'],
    ['      actions: read\n      contents: read\n      id-token: write', '      actions: read\n      contents: read',
      'must grant exactly actions: read, contents: read and id-token: write'],
    ['name: ${{ needs.verify-npm-environment.outputs.environment_name }}', 'name: another-environment',
      'must depend on the verified environment and staged artifact'],
    ['merge-multiple: true', 'merge-multiple: false', 'must transfer the verified package by immutable artifact ID'],
    ['artifact-ids: ${{ needs.stage-and-verify-package.outputs.artifact_id }}', 'name: verified-npm-package',
      'must transfer the verified package by immutable artifact ID'],
    ['jq -e --arg sha "${EXPECTED_TARBALL_SHA256}"', 'jq -e --arg sha ""',
      'must re-verify the tarball and minimum npm CLI before publishing'],
    ['.tarball_integrity == $checked[0].tarball_integrity', 'true',
      'must re-verify the tarball and minimum npm CLI before publishing'],
    ['/attempts/${GITHUB_RUN_ATTEMPT}', '/attempts/1', 'must read back exact registry bytes and provenance'],
    ['NPM_CONFIG_USERCONFIG: ${{ runner.temp }}/npm-oidc-user.npmrc', 'NPM_CONFIG_USERCONFIG: /dev/null',
      'must isolate npm user and global configuration with distinct paths'],
    ['--provenance --access public', '--access public', 'must publish the exact tarball with OIDC'],
    ['--tag latest --registry', '--tag next --registry', 'must publish the exact tarball with OIDC'],
    ['--registry https://registry.npmjs.org --ignore-scripts', '--registry https://registry.npmjs.org',
      'must publish the exact tarball with OIDC'],
    [' --fetch-retries=0', '', 'must disable npm CLI retries on the publish command'],
    ['npm_package.mjs stage --dist-dir', 'npm_package.mjs stage --allow-test-fixture --dist-dir',
      'must never allow test fixtures'],
    ['"${RELEASE_TAG}" == "v0.0.0"', '"${RELEASE_TAG}" == "v0.0.1"', 'must reject fixture version v0.0.0'],
    ['"${VERSION}" == "0.0.0"', '"${VERSION}" == "0.0.1"', 'must reject fixture version 0.0.0'],
    ['"${PUBLISH_APPROVED}" != "true"', '"${PUBLISH_APPROVED}" == "true"', 'must require explicit publication approval'],
    ['gh release verify "${RELEASE_TAG}"', 'gh release view "${RELEASE_TAG}"', 'must authenticate the immutable release'],
    ['npm publish "./llama-web-bridge-${VERSION}.tgz"',
      'npm ci --ignore-scripts\n          npm publish "./llama-web-bridge-${VERSION}.tgz"',
      'must never install or run other npm packages'],
    ['SHA512="$(node scripts/release/npm_registry_readback.mjs)"', 'SHA512=""',
      'must read back exact registry bytes and provenance'],
    ['EXPECTED_INTEGRITY: ${{ steps.tarball.outputs.integrity }}', 'EXPECTED_INTEGRITY: other',
      'must pass both verified digests to the npm registry readback'],
    ['gh attestation verify "${RUNNER_TEMP}/registry.tgz"', 'echo "${RUNNER_TEMP}/registry.tgz"',
      'must read back exact registry bytes and provenance'],
    ['--source-ref refs/heads/main', '', 'missing: " --source-ref refs/heads/main "'],
    ['--source-digest "${GITHUB_SHA}"', '', 'must bind npm provenance to main, the workflow commit and a GitHub-hosted runner'],
    ['--deny-self-hosted-runners', '', 'missing: " --deny-self-hosted-runners "'],
    ['--deny-self-hosted-runners', '--deny-self-hosted-runners=false', 'missing: " --deny-self-hosted-runners "'],
    ['"${STATUS}" != "404"', '"${STATUS}" != "200"', 'must refuse to publish an existing or unconfirmed version'],
    ['--environment-name bridge-npm-publication', '--environment-name bridge-assets-publication',
      'must validate bridge-npm-publication with the trusted contract'],
  ];
  for (const [original, mutation, expected] of mutations) {
    assert.ok(workflow.includes(original), `missing npm publication mutation anchor: ${original}`);
    assertRejected(collectRepositoryErrors({ [npmPath]: workflow.replace(original, () => mutation) }), expected);
  }

  const actions = [...workflow.matchAll(/^[ \t]*(?:- )?uses: ([^@\s]+)@\S+[^\n]*$/gm)];
  assert.ok(actions.length > 0, 'expected npm publication actions');
  for (const match of actions) {
    const [line, action] = match;
    assert.match(line, /@[0-9a-f]{40} # v\d+\.\d+\.\d+$/);
    const tagged = line.replace(/@[0-9a-f]{40}/, '@v4');
    const changed = workflow.slice(0, match.index) + tagged + workflow.slice(match.index + line.length);
    assertRejected(collectRepositoryErrors({ [npmPath]: changed }), `must pin ${action} to a full commit SHA`);
  }

  const assetWorkflow = read('.github/workflows/publish_assets.yml');
  assertRejected(collectRepositoryErrors({
    '.github/workflows/publish_assets.yml': assetWorkflow.replace('  actions: read', '  id-token: write\n  actions: read'),
  }), 'publish_assets.yml must declare read-only top-level permissions');
}

test('npm publication retries only publish the first attempt package', (t) => {
  const workflow = parseYaml(read('.github/workflows/publish_npm.yml'));
  const runId = '44973583662';
  const artifactId = '14734128295';
  const headSha = 'f266d06c3d997831ae10c578c562244ed6e4e63f';
  const job = {
    id: 137058465254,
    name: 'stage-and-verify-package',
    run_id: Number(runId),
    run_attempt: 1,
    head_sha: headSha,
    status: 'completed',
    conclusion: 'success',
    started_at: '2026-11-22T01:54:18Z',
    completed_at: '2026-11-22T01:55:39Z',
  };
  const artifact = {
    id: Number(artifactId),
    name: 'verified-npm-package',
    expired: false,
    created_at: '2026-11-22T01:55:35Z',
    workflow_run: { id: Number(runId), head_sha: headSha },
  };
  const dir = mkdtempSync(path.join(tmpdir(), 'laneD-group2-npm-rerun-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  mkdirSync(path.join(dir, 'bin'));
  writeFileSync(path.join(dir, 'bin/gh'), `#!/usr/bin/env bash
case "$*" in
  "api repos/leehack/llama-web-bridge/actions/runs/${runId}/attempts/1/jobs?per_page=100") cat "$FAKE_JOBS" ;;
  "api repos/leehack/llama-web-bridge/actions/artifacts/${artifactId}") cat "$FAKE_ARTIFACT" ;;
  *) echo "unexpected gh call: $*" >&2; exit 64 ;;
esac
`);
  chmodSync(path.join(dir, 'bin/gh'), 0o755);
  const base = {
    ...process.env,
    PATH: `${path.join(dir, 'bin')}:${process.env.PATH}`, RUNNER_TEMP: dir,
    BRIDGE_REPO: workflow.env.BRIDGE_REPO, GITHUB_REPOSITORY: 'leehack/llama-web-bridge', GITHUB_REF: 'refs/heads/main',
    GITHUB_ACTOR: 'leehack', DISPATCHING_ACTOR: 'leehack', GITHUB_RUN_ID: runId, GITHUB_SHA: headSha, ARTIFACT_ID: artifactId,
  };
  const run = (step, env) => spawnSync('bash', ['-c', step.run], { cwd: ROOT, encoding: 'utf8', env: { ...base, ...env } });
  const payload = (name, value) => {
    const file = path.join(dir, name);
    writeFileSync(file, JSON.stringify(value));
    return file;
  };
  const jobs = (...list) => ({ total_count: list.length, jobs: list });

  for (const name of ['verify-npm-environment', 'stage-and-verify-package']) {
    const [guard] = workflow.jobs[name].steps;
    assert.equal(typeof guard?.run, 'string', `${name} must start with a first-attempt guard`);
    assert.equal(run(guard, { GITHUB_RUN_ATTEMPT: '1' }).status, 0, name);
    const rerun = run(guard, { GITHUB_RUN_ATTEMPT: '2' });
    assert.equal(rerun.status, 1, name);
    assert.match(rerun.stderr, /first-attempt-only/);
  }
  const steps = workflow.jobs['publish-npm'].steps;
  const [boundary] = steps;
  assert.equal(typeof boundary?.run, 'string', 'publish-npm must start with the retry boundary');
  for (const attempt of ['1', '2', '3']) assert.equal(run(boundary, { GITHUB_RUN_ATTEMPT: attempt }).status, 0, attempt);
  for (const env of [{ DISPATCHING_ACTOR: 'other' }, { GITHUB_ACTOR: 'other' }, { GITHUB_REF: 'refs/heads/topic' },
    { GITHUB_REPOSITORY: 'fork/llama-web-bridge' }]) {
    assert.equal(run(boundary, { GITHUB_RUN_ATTEMPT: '2', ...env }).status, 1, JSON.stringify(env));
  }
  const proof = steps.find((step) => step.run?.includes('verify-staging-attempt'));
  assert.ok(proof, 'publish-npm must prove first-attempt staging');
  const good = { FAKE_JOBS: payload('jobs.json', jobs(job)), FAKE_ARTIFACT: payload('artifact.json', artifact) };
  for (const attempt of ['1', '3']) {
    const ok = run(proof, { GITHUB_RUN_ATTEMPT: attempt, ...good });
    assert.equal(ok.status, 0, ok.stderr);
  }
  const restaged = { ...artifact, created_at: '2026-11-22T02:01:40Z' };
  const deniedCases = [
    ['staging failed on attempt 1 and passed on a rerun', {
      FAKE_JOBS: payload('failed.json', jobs({ ...job, conclusion: 'failure' })),
      FAKE_ARTIFACT: payload('late.json', restaged),
    }, /did not succeed on the first attempt/],
    ['a rerun uploaded the artifact', {
      ...good, FAKE_ARTIFACT: payload('late2.json', restaged),
    }, /was not uploaded by the first-attempt staging job/],
    ['no staged artifact ID', { ...good, ARTIFACT_ID: '' }, /staged artifact ID is missing or invalid/],
  ];
  for (const [label, env, expected] of deniedCases) {
    const denied = run(proof, { GITHUB_RUN_ATTEMPT: '2', ...env });
    assert.equal(denied.status, 1, label + ': ' + denied.stderr);
    assert.match(denied.stderr, expected, label);
  }
});

test('release workflow jobs build and qualify in parallel with first-attempt guards', () => {
  const candidate = parseYaml(read(CANDIDATE_PATH)).jobs;
  assert.deepEqual(candidate['build-core']?.strategy.matrix.variant, ['wasm32', 'wasm64', 'wasm32_st', 'wasm64_st']);
  assert.deepEqual(candidate['gate-and-package'].needs, ['validate-inputs', 'validate-js', 'build-core', 'build-sd-core']);
  assert.deepEqual(candidate['build-sd-core'].needs, ['validate-inputs']);
  for (const job of Object.values(candidate)) {
    assert.ok(job.steps.some((step) => step.run?.includes('"${GITHUB_RUN_ATTEMPT_STRING}" != "1"')));
  }

  const qualification = parseYaml(read(QUALIFICATION_PATH)).jobs;
  assert.deepEqual(qualification.attest.needs, ['qualify-asr', 'qualify-tts']);
  for (const job of Object.values(qualification)) {
    assert.ok(job.steps.some((step) => step.run?.includes('"${GITHUB_RUN_ATTEMPT}" != "1"')));
  }
});

function checkReleaseWorkflowMutation(workflowPath, mutate, expected) {
  const workflow = parseYaml(read(workflowPath));
  mutate(workflow.jobs);
  assertRejected(collectRepositoryErrors({ [workflowPath]: stringifyYaml(workflow) }), expected);
}

test('npm workflow verification requires and orders the retry gates', () => {
  const npmPath = '.github/workflows/publish_npm.yml';
  const changePublish = (mutate, expected) => checkReleaseWorkflowMutation(npmPath,
    (jobs) => mutate(jobs['publish-npm'].steps), expected);
  for (const job of ['verify-npm-environment', 'stage-and-verify-package']) {
    checkReleaseWorkflowMutation(npmPath, (jobs) => {
      const [guard] = jobs[job].steps;
      assert.ok(guard.run?.includes('"${GITHUB_RUN_ATTEMPT}" != "1"'));
      guard.run = guard.run.replace('"${GITHUB_RUN_ATTEMPT}" != "1"', '"${GITHUB_RUN_ATTEMPT}" == "0"');
    }, `job ${job} must refuse any run attempt other than 1 in its first step`);
  }
  changePublish(([boundary]) => {
    boundary.run = boundary.run.replace(' || "${DISPATCHING_ACTOR}" != "leehack"', '');
  }, 'must restrict publication and its retries to the owner on main');
  for (const [original, replacement] of [[' ||', ' &&'], ['exit 1', 'exit 0']]) {
    changePublish(([boundary]) => {
      assert.ok(boundary.run.includes(original));
      boundary.run = boundary.run.replaceAll(original, replacement);
    }, 'must restrict publication and its retries to the owner on main');
  }
  changePublish((steps) => {
    const proof = steps.find((step) => step.run?.includes('verify-staging-attempt'));
    proof.run = proof.run.replace('attempts/1/jobs', 'attempts/${GITHUB_RUN_ATTEMPT}/jobs');
  }, 'must bind the staged artifact to the first attempt of this run');
  changePublish((steps) => {
    const proof = steps.find((step) => step.run?.includes('verify-staging-attempt'));
    proof.env.ARTIFACT_ID = '1';
  }, 'must prove first-attempt staging with the default job token before downloading the package');
  changePublish((steps) => {
    const index = steps.findIndex((step) => step.run?.includes('verify-staging-attempt'));
    const [proof] = steps.splice(index, 1);
    const download = steps.findIndex((step) => step.uses?.startsWith('actions/download-artifact@'));
    steps.splice(download + 1, 0, proof);
  }, 'must prove first-attempt staging with the default job token before downloading the package');
});

test('candidate rejects a missing or optional patch issue link check', () => {
  const stepName = 'Verify release patch issue links';
  for (const mutate of [
    (job) => { job.steps = job.steps.filter((step) => step.name !== stepName); },
    (job) => { job.steps.find((step) => step.name === stepName)['continue-on-error'] = true; },
  ]) {
    checkReleaseWorkflowMutation(CANDIDATE_PATH, (jobs) => mutate(jobs['build-core']),
      'must verify release patch issue links before building a core');
  }
});

test('candidate contract guards the Wasm build identity before staging', () => {
  for (const mutate of [
    (run) => run.replace(/node scripts\/build\/build_identity\.mjs verify[^]*?--variant "\$\{VARIANT\}"\n/, ''),
    (run) => run.replace('--owner "${BRIDGE_SOURCE_SHA}"', '--owner "wrong"'),
    (run) => run.replace('--variant "${VARIANT}"', '--variant "wasm32"'),
  ]) {
    checkReleaseWorkflowMutation(CANDIDATE_PATH, (jobs) => {
      const stage = jobs['build-core'].steps.find((step) => step.id === 'stage_core');
      stage.run = mutate(stage.run);
    }, 'must verify each clean Wasm core identity before staging the pair');
  }
});

test('candidate contract guards all four core variants and the packaging dependencies', () => {
  const core = 'must build the memory64 and single-thread cores in the fail-fast four-variant matrix';
  for (const mutate of [
    (jobs) => { jobs['build-core'].strategy.matrix.variant.pop(); },
    (jobs) => { jobs['build-core'].strategy['fail-fast'] = false; },
    (jobs) => { delete jobs['build-core'].steps.find((step) => step.env?.WEBGPU_BRIDGE_VARIANT).env.WEBGPU_BRIDGE_SKIP_JS_CHECK; },
    (jobs) => { jobs['build-core'].steps.push({ uses: 'actions/cache@v4', with: { path: '.build', key: 'build' } }); },
  ]) {
    checkReleaseWorkflowMutation(CANDIDATE_PATH, mutate, core);
  }
  checkReleaseWorkflowMutation(CANDIDATE_PATH,
    (jobs) => { jobs['gate-and-package'].needs = ['validate-inputs', 'build-core', 'build-sd-core']; },
    'gate-and-package must depend on validate-inputs, validate-js, build-core and build-sd-core');
  checkReleaseWorkflowMutation(CANDIDATE_PATH,
    (jobs) => { jobs['gate-and-package'].needs = ['validate-inputs', 'validate-js', 'build-core']; },
    'gate-and-package must depend on validate-inputs, validate-js, build-core and build-sd-core');
  for (const reference of ['ccache', 'EM_CACHE', 'EM_COMPILER_WRAPPER', 'emcache-', 'webgpu-core-', 'webgpu-ccache-']) {
    checkReleaseWorkflowMutation(CANDIDATE_PATH,
      (jobs) => { jobs['validate-js'].steps.push({ run: `test -n '${reference}'` }); },
      'never reference CI core or compiler caches');
  }
  checkReleaseWorkflowMutation(CANDIDATE_PATH,
    (jobs) => { jobs['gate-and-package'].steps.find((step) => step.uses === 'actions/cache@v4').with.path += '\n${{ runner.temp }}/webgpu_bridge_dist'; },
    'Actions cache paths must be limited to the release smoke models');
  checkReleaseWorkflowMutation(CANDIDATE_PATH,
    (jobs) => { jobs['gate-and-package'].steps.find((step) => step.uses === 'actions/download-artifact@v4').with['run-id'] = 42; },
    "must download only the current run's compiled core artifacts");
});

for (const [workflow, jobs, attempt] of [
  [CANDIDATE_PATH, ['validate-inputs', 'validate-js', 'build-core', 'build-sd-core', 'gate-and-package'], 'GITHUB_RUN_ATTEMPT_STRING'],
  [QUALIFICATION_PATH, ['qualify-asr', 'qualify-tts', 'attest'], 'GITHUB_RUN_ATTEMPT'],
]) {
  for (const job of jobs) {
    test(`release workflow rejects missing attempt guard in ${job}`, () => {
      checkReleaseWorkflowMutation(workflow,
        (jobs) => { jobs[job].steps[0].run = jobs[job].steps[0].run.replace(`"\${${attempt}}" != "1"`, '"1" != "1"'); },
        `job ${job} must validate`);
    });
  }
}

test('candidate contract requires stamped wrappers and checks their tag in Chromium', () => {
  checkReleaseWorkflowMutation(CANDIDATE_PATH, (jobs) => {
    const assemble = jobs['gate-and-package'].steps.find((step) => step.name === 'Assemble the candidate distribution');
    assemble.run = assemble.run.replace(' --release-tag "${RELEASE_TAG}"', '');
  }, 'build the candidate JavaScript with the release tag');
  checkReleaseWorkflowMutation(CANDIDATE_PATH, (jobs) => {
    const state = jobs['gate-and-package'].steps.find((step) => step.id === 'state_gate');
    delete state.env.BRIDGE_EXPECTED_VERSION;
  }, 'build the candidate JavaScript with the release tag and verify it in Chromium');
});

test('candidate contract rejects an optional release gate', () => {
  for (const id of ['state_gate', 'state_mem64_gate', 'state_st_gate', 'state_mem64_st_gate', 'multimodal_gate']) {
    for (const gate of [{ if: false }, { 'continue-on-error': true }]) {
      checkReleaseWorkflowMutation(CANDIDATE_PATH,
        (jobs) => { Object.assign(jobs['gate-and-package'].steps.find((step) => step.id === id), gate); },
        'run all five gates unconditionally without continue-on-error');
    }
  }
});

test('qualification contract rejects missing shards and name-only phase downloads', () => {
  for (const [job, output] of [['qualify-asr', 'speech_id'], ['qualify-tts', 'tts_id']]) {
    checkReleaseWorkflowMutation(QUALIFICATION_PATH,
      (jobs) => { jobs.attest.needs = jobs.attest.needs.filter((need) => need !== job); },
      'attest must depend on both');
    checkReleaseWorkflowMutation(QUALIFICATION_PATH, (jobs) => {
      const step = jobs.attest.steps.find((step) => step.with?.['artifact-ids']?.includes(output));
      delete step.with['artifact-ids'];
      step.with.name = 'phase';
    }, 'by immutable artifact id');
    checkReleaseWorkflowMutation(QUALIFICATION_PATH, (jobs) => {
      const step = jobs.attest.steps.find((step) => step.with?.['artifact-ids']?.includes(output));
      delete step.with['merge-multiple'];
    }, 'by immutable artifact id');
  }
  checkReleaseWorkflowMutation(QUALIFICATION_PATH, (jobs) => {
    const step = jobs.attest.steps.find((step) => step.run?.includes(ASSEMBLE_ATTESTATION_COMMAND));
    step.run = step.run.replace(ASSEMBLE_ATTESTATION_COMMAND, 'node scripts/release/qualification.mjs assemble-attestation');
  }, 'attest must run node candidate-source/scripts/release/qualification.mjs assemble-attestation before trusted');
  checkReleaseWorkflowMutation(QUALIFICATION_PATH,
    (jobs) => { jobs.attest.steps.push({ run: 'npm ci --ignore-scripts' }); },
    'attest must never install or run packages');
});

test('qualification contract requires all model URLs and digests in its shards', () => {
  for (const [job, models] of [
    ['qualify-asr', ['SPEECH_MODEL', 'SPEECH_MMPROJ', 'SPEECH_AUDIO']],
    ['qualify-tts', ['TTS_MODEL', 'TTS_MMPROJ']],
  ]) {
    for (const model of models) {
      for (const suffix of ['URL', 'SHA256']) {
        checkReleaseWorkflowMutation(QUALIFICATION_PATH,
          (jobs) => { delete jobs[job].env[`LLAMA_WEBGPU_${model}_${suffix}`]; },
          model);
      }
    }
  }
});

test('release artifact contracts reject removing digests or bypassing ID guards', () => {
  for (const [workflow, job, verifyId, message] of [
    [CANDIDATE_PATH, 'gate-and-package', 'verify_core_bytes', 'verify downloaded core bytes'],
    [QUALIFICATION_PATH, 'attest', 'verify_phase_bytes', 'verify downloaded phase bytes'],
  ]) {
    checkReleaseWorkflowMutation(workflow, (jobs) => {
      jobs[job].steps = jobs[job].steps.filter((step) => step.id !== verifyId);
    }, message);
  }
  checkReleaseWorkflowMutation(CANDIDATE_PATH, (jobs) => {
    const guard = jobs['gate-and-package'].steps.find((step) => step.id === 'core_artifacts');
    guard.run = guard.run.replace('^[1-9][0-9]*:', '^[0-9]*:');
  }, 'guard positive, distinct core artifact IDs');
  checkReleaseWorkflowMutation(CANDIDATE_PATH, (jobs) => {
    const guard = jobs['gate-and-package'].steps.find((step) => step.id === 'core_artifacts');
    guard.run = guard.run.replace('",${ids}," == *",${id},"*', '1 == 0');
  }, 'guard positive, distinct core artifact IDs');
  for (const replacement of ['""', "'invalid'", '${{ needs.qualify-asr.outputs.phase_artifact_id }}']) {
    checkReleaseWorkflowMutation(QUALIFICATION_PATH, (jobs) => {
      jobs.attest.steps.find((step) => step.id === 'phase_artifacts').env.TTS_ARTIFACT_ID = replacement;
    }, 'download the text_to_speech record by immutable artifact id');
  }
  checkReleaseWorkflowMutation(QUALIFICATION_PATH, (jobs) => {
    const guard = jobs.attest.steps.find((step) => step.id === 'phase_artifacts');
    guard.run = guard.run.replace('"${SPEECH_ARTIFACT_ID}" = "${TTS_ARTIFACT_ID}"', '1 = 0');
  }, 'guard positive, distinct phase artifact IDs');
  for (const job of ['qualify-asr', 'qualify-tts', 'attest']) {
    checkReleaseWorkflowMutation(QUALIFICATION_PATH, (jobs) => {
      const step = jobs[job].steps.find((entry) => entry.name === 'Download the exact candidate artifact');
      step.run = step.run.replace('^[1-9][0-9]*$', '^[0-9]*$');
    }, `job ${job} must guard a positive candidate artifact ID`);
  }
});

function replayTransfer(t) {
  const directory = mkdtempSync(path.join(tmpdir(), 'rcs-artifact-test-'));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const output = path.join(directory, 'step-output');
  const run = (step, env) => {
    assert.ok(step?.run, 'workflow transfer script is required');
    writeFileSync(output, '');
    const result = spawnSync('bash', ['-c', step.run], {
      encoding: 'utf8',
      env: { ...process.env, RUNNER_TEMP: directory, GITHUB_OUTPUT: output, ...env },
    });
    assert.ifError(result.error);
    return { status: result.status, output: readFileSync(output, 'utf8'), logs: result.stdout + result.stderr };
  };
  return { directory, run };
}

test('candidate transfer verifies staged pairs and requires five positive, distinct IDs', (t) => {
  const jobs = parseYaml(read(CANDIDATE_PATH)).jobs;
  const stage = jobs['build-core'].steps.find((step) => step.id === 'stage_core');
  const stageSd = jobs['build-sd-core'].steps.find((step) => step.id === 'stage_sd_core');
  const guard = jobs['gate-and-package'].steps.find((step) => step.id === 'core_artifacts');
  const verify = jobs['gate-and-package'].steps.find((step) => step.id === 'verify_core_bytes');
  const { directory, run } = replayTransfer(t);
  const dist = path.join(directory, 'dist');
  const staging = path.join(directory, 'candidate-core');
  mkdirSync(dist);
  const env = {
    OUT_DIR: dist, BRIDGE_SOURCE_SHA: '1'.repeat(40), UPSTREAM_COMMIT: '2'.repeat(40), EMSCRIPTEN_VERSION: '6.0.8',
  };
  const files = [];
  const cells = [
    ['wasm32', '', 'wasm32,threaded'], ['wasm64', '_mem64', 'wasm64,threaded'],
    ['wasm32_st', '_st', 'wasm32,single'], ['wasm64_st', '_mem64_st', 'wasm64,single'],
  ];
  for (const [index, [variant, suffix, target]] of cells.entries()) {
    const pair = [`llama_webgpu_core${suffix}.js`, `llama_webgpu_core${suffix}.wasm`];
    const embedded = 'llama-web-bridge-build/1'
      + `;owner=${env.BRIDGE_SOURCE_SHA};llama.cpp=${env.UPSTREAM_COMMIT};ggml=${'3'.repeat(40)}`
      + `;patches=none;config=Release;compiler=emcc-${env.EMSCRIPTEN_VERSION};target=${target}`
      + `;backends=cpu,webgpu;options=${'4'.repeat(16)}`;
    writeFileSync(path.join(dist, pair[0]), pair[0]);
    writeFileSync(path.join(dist, pair[1]), Buffer.from(`\0asm\x01\0\0\0${embedded}\0`));
    const denied = run(stage, { ...env, VARIANT: variant, UPSTREAM_COMMIT: '0'.repeat(40) });
    assert.equal(denied.status, 1, denied.logs);
    assert.match(denied.logs, /Wasm build identity does not match/);
    assert.equal(denied.output, '');
    const staged = run(stage, { ...env, VARIANT: variant });
    assert.equal(staged.status, 0, staged.logs);
    assert.match(staged.output, /^sha256=[0-9a-f]{64}\n$/u);
    env[`CORE_${variant.toUpperCase()}`] = `${301 + index}:${staged.output.slice(7).trim()}`;
    for (const name of pair) copyFileSync(path.join(staging, name), path.join(dist, name));
    files.push(...pair);
    rmSync(staging, { recursive: true });
  }
  const sdPair = ['sd_webgpu_core.js', 'sd_webgpu_core.wasm'];
  mkdirSync(path.join(directory, 'sd_webgpu_dist'));
  for (const name of sdPair) writeFileSync(path.join(directory, 'sd_webgpu_dist', name), name);
  const stagedSd = run(stageSd, {});
  assert.equal(stagedSd.status, 0, stagedSd.logs);
  assert.match(stagedSd.output, /^sha256=[0-9a-f]{64}\n$/u);
  env.CORE_SD = `305:${stagedSd.output.slice(7).trim()}`;
  for (const name of sdPair) copyFileSync(path.join(directory, 'candidate-sd-core', name), path.join(dist, name));
  files.push(...sdPair);
  const allowed = run(guard, env);
  assert.equal(allowed.status, 0, allowed.logs);
  assert.equal(allowed.output, 'ids=301,302,303,304,305\n');
  for (const report of ['', `301:${env.CORE_SD.split(':')[1]}`]) {
    assert.equal(run(guard, { ...env, CORE_SD: report }).status, 1, report);
  }
  const digest = env.CORE_WASM64_ST.split(':')[1];
  for (const report of ['', `:${digest}`, `0:${digest}`, `abc:${digest}`, `301:${digest}`]) {
    const denied = run(guard, { ...env, CORE_WASM64_ST: report });
    assert.equal(denied.status, 1, report);
    assert.equal(denied.output, '');
  }
  assert.equal(run(verify, env).status, 0);
  for (const name of files) {
    const file = path.join(dist, name);
    writeFileSync(file, 'modified download');
    assert.equal(run(verify, env).status, 1, name);
    writeFileSync(file, name);
  }
});

test('qualification transfer verifies both phase files and requires two positive, distinct IDs', (t) => {
  const steps = parseYaml(read(QUALIFICATION_PATH)).jobs.attest.steps;
  const guard = steps.find((step) => step.id === 'phase_artifacts');
  const verify = steps.find((step) => step.id === 'verify_phase_bytes');
  const { directory, run } = replayTransfer(t);
  const allowed = run(guard, { SPEECH_ARTIFACT_ID: '701', TTS_ARTIFACT_ID: '702' });
  assert.equal(allowed.status, 0, allowed.logs);
  assert.equal(allowed.output, 'speech_id=701\ntts_id=702\n');
  for (const [speech, tts] of [['', '702'], ['701', ''], ['invalid', '702'], ['701', '7e2'], ['701', '0'], ['701', '701']]) {
    const denied = run(guard, { SPEECH_ARTIFACT_ID: speech, TTS_ARTIFACT_ID: tts });
    assert.equal(denied.status, 1, JSON.stringify([speech, tts]));
    assert.equal(denied.output, '');
  }

  const files = { SPEECH_SHA256: 'speech/speech-to-text-phase.json', TTS_SHA256: 'tts/text-to-speech-phase.json' };
  const phaseRoot = path.join(directory, 'phases');
  const env = {};
  for (const [role, name] of Object.entries(files)) {
    const file = path.join(phaseRoot, name);
    mkdirSync(path.dirname(file), { recursive: true });
    writeFileSync(file, name);
    env[role] = createHash('sha256').update(name).digest('hex');
  }
  const matched = run(verify, env);
  assert.equal(matched.status, 0, matched.logs);
  for (const name of Object.values(files)) {
    const file = path.join(phaseRoot, name);
    writeFileSync(file, 'modified download');
    assert.equal(run(verify, env).status, 1, name);
    writeFileSync(file, name);
  }
  assert.equal(run(verify, { ...env, TTS_SHA256: '' }).status, 1);
});

test('release workflows verify the stable-diffusion-native release and record it in the manifest', () => {
  const publishPath = '.github/workflows/publish_assets.yml';
  const candidate = read(CANDIDATE_PATH);
  const publish = read(publishPath);
  const sdCheck = 'must take the stable-diffusion-native tag and manifest SHA-256 as required inputs';
  const sdRelease = 'verify the stable-diffusion-native release manifest';
  for (const [workflowPath, text, sourceDir] of [[CANDIDATE_PATH, candidate, '.'], [publishPath, publish, 'bridge-source']]) {
    for (const [original, mutation, expected] of [
      ['        description: Expected SHA-256 of that stable-diffusion-native release\'s manifest.json\n        required: true',
        '        description: Expected SHA-256 of that stable-diffusion-native release\'s manifest.json\n        required: false', sdCheck],
      ['  SD_NATIVE_RELEASE_TAG: ${{ inputs.stable_diffusion_native_tag }}', '  SD_NATIVE_RELEASE_TAG: v0.4.0-2', sdCheck],
      ['          node scripts/release/stable_diffusion.mjs validate-native-request \\\n', '          true \\\n', sdCheck],
      ['--manifest-sha256 "${SD_NATIVE_MANIFEST_SHA256}" \\\n            --native-release-tag', '--manifest-sha256 "${SD_NATIVE_MANIFEST_SHA256:-}" \\\n            --native-release-tag', sdRelease],
      [`--native-tag-commit "\${SD_NATIVE_TAG_COMMIT}" --source-dir ${sourceDir})`, '--native-tag-commit "${SD_NATIVE_TAG_COMMIT}" --source-dir /tmp)', sdRelease],
      ['"repos/${SD_NATIVE_REPO}/releases/assets/${asset_id}"', '"repos/${SD_NATIVE_REPO}/releases/latest"', sdRelease],
    ]) {
      assert.ok(text.includes(original), `${workflowPath}: missing mutation anchor ${original}`);
      assertRejected(collectRepositoryErrors({ [workflowPath]: text.replace(original, () => mutation) }), expected);
    }
  }
  for (const [original, mutation] of [
    ['--sd-native-commit "${SD_NATIVE_COMMIT}"', '--sd-native-commit "${NATIVE_COMMIT}"'],
    ['          SD_NATIVE_COMMIT: ${{ needs.validate-inputs.outputs.sd_native_commit }}', '          SD_NATIVE_COMMIT: unverified'],
  ]) {
    assertRejected(collectRepositoryErrors({ [CANDIDATE_PATH]: candidate.replace(original, () => mutation) }),
      'must record the verified stable-diffusion-native release in the manifest');
  }
  assertRejected(collectRepositoryErrors({
    [publishPath]: publish.replace('node scripts/release/stable_diffusion.mjs verify-candidate', 'true'),
  }), "must verify the candidate's stable_diffusion block");
});

test('candidate builds the SD core once from the pinned checkout and verifies its patches', () => {
  const expected = 'must build the SD core once from the pinned checkout without caches';
  const step = (jobs, predicate) => jobs['build-sd-core'].steps.find(predicate);
  for (const mutate of [
    (jobs) => { jobs['build-sd-core'].steps = jobs['build-sd-core'].steps.filter((s) => !s.run?.includes('verify-release')); },
    (jobs) => { jobs['build-sd-core'].steps = jobs['build-sd-core'].steps.filter((s) => !s.run?.includes('stable_diffusion_cpp_pin.mjs clone')); },
    (jobs) => { step(jobs, (s) => s.run?.includes('stable_diffusion_cpp_patches.mjs verify third_party')).run = 'true'; },
    (jobs) => { step(jobs, (s) => s.env?.WEBGPU_BRIDGE_VARIANT).env.WEBGPU_BRIDGE_VARIANT = 'wasm32'; },
    (jobs) => { step(jobs, (s) => s.id === 'upload_sd_core').with.name = 'sd-webgpu-core'; },
    (jobs) => { jobs['build-sd-core'].steps.push({ uses: 'actions/cache@v4', with: { path: '.build', key: 'build' } }); },
    (jobs) => { step(jobs, (s) => s.env?.WEBGPU_BRIDGE_VARIANT)['continue-on-error'] = true; },
    (jobs) => {
      const verify = jobs['gate-and-package'].steps.find((s) => s.id === 'verify_core_bytes');
      verify.run = verify.run.replace('"${digest%% *}" != "${CORE_SD#*:}"', 'false');
    },
  ]) {
    checkReleaseWorkflowMutation(CANDIDATE_PATH, mutate, expected);
  }
  checkReleaseWorkflowMutation(CANDIDATE_PATH, (jobs) => { jobs['build-sd-core'].needs = []; },
    'gate-and-package must depend on validate-inputs, validate-js, build-core and build-sd-core');
});

test('release workflows require the changelog at the committed source', () => {
  const npmPath = '.github/workflows/publish_npm.yml';
  for (const [workflowPath, job, diagnostic] of [
    [CANDIDATE_PATH, 'validate-inputs', 'must require a changelog section for the release tag at the candidate source'],
    [npmPath, 'stage-and-verify-package', 'must require the release changelog section at the signed source commit'],
  ]) {
    checkReleaseWorkflowMutation(workflowPath, (jobs) => {
      const step = jobs[job].steps.find((entry) => entry.run?.includes('validate-changelog'));
      assert.ok(step, job + ' must run the changelog gate');
      step.run = step.run.split('\n').filter((line) => !line.includes('validate-changelog')
        && !line.includes('--changelog')).join('\n');
    }, diagnostic);
  }
  checkReleaseWorkflowMutation(npmPath, (jobs) => {
    const step = jobs['stage-and-verify-package'].steps.find((entry) => entry.run?.includes('validate-changelog'));
    step.run = step.run.replace('git show "${SOURCE}:CHANGELOG.md"', 'git show "${GITHUB_SHA}:CHANGELOG.md"');
  }, 'must require the release changelog section at the signed source commit');
});
