import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';

import { FORBIDDEN_REMOVALS, INDIRECT_AUDITS, NEVER_CALLED, RETAINED } from '../../scripts/build/asyncify_audit_config.mjs';
import {
  analyze, parseLinkLog, parseRemovePatterns, parseWat, wildcardMatch,
} from '../../scripts/build/verify_asyncify_remove.mjs';

const root = new URL('../../', import.meta.url);
const read = (file) => readFileSync(new URL(file, root), 'utf8');
const cmake = read('CMakeLists.txt');
const denylistSource = read('cmake/asyncify_remove.cmake');
const entries = parseRemovePatterns(denylistSource);

test('every Wasm core links the reviewed ASYNCIFY_REMOVE file', () => {
  assert.match(cmake, /^include\(cmake\/asyncify_remove\.cmake\)$/m);
  const options = /set\(LLAMADART_WEBGPU_LINK_OPTIONS\n([\s\S]*?)\n\)/.exec(cmake)?.[1] ?? '';
  assert.ok(options.includes('"${LLAMADART_ASYNCIFY_REMOVE_LINK_OPTION}"'), 'link options must carry the denylist');
  assert.match(cmake, /LINK_DEPENDS "\$\{LLAMADART_ASYNCIFY_REMOVE_FILE\}"/);
  assert.doesNotMatch(cmake, /-sASYNCIFY_REMOVE=(?!@)/, 'inline ASYNCIFY_REMOVE lists bypass the reviewed file');
});

test('denylist entries are unique, safe on the emcc command line and explained', () => {
  assert.ok(entries.length > 0);
  assert.equal(new Set(entries.map(({ pattern }) => pattern)).size, entries.length);
  for (const { pattern, rationale } of entries) {
    assert.ok(pattern.trim() === pattern && pattern.length > 0, `${pattern}: blank or padded`);
    // emcc rewrites `.`, `#`, `?` and `,` in -s values; Binaryen reads `[` as a group.
    assert.doesNotMatch(pattern, /[.#?,]/, `${pattern}: character emcc rewrites`);
    assert.ok(!pattern.startsWith('['), `${pattern}: leading [`);
    assert.ok(rationale.length >= 40, `${pattern}: needs a written call-graph reason`);
  }
  const registrations = denylistSource.match(/^llamadart_asyncify_remove\(/gm) ?? [];
  assert.equal(registrations.length, entries.length, 'every registration must use the quoted one-argument form');
});

// Two wildcard patterns overlap when either matches a sample built from the other.
const FILLS = ['', 'x', '_x::y(int) const'];
const overlaps = (left, right) => FILLS.some((fill) => (
  wildcardMatch(left, right.replaceAll('*', fill)) || wildcardMatch(right, left.replaceAll('*', fill))));
const forbiddenOverlap = (pattern) => FORBIDDEN_REMOVALS.find((forbidden) => overlaps(pattern, forbidden));


const restoredFamilies = [
  'llama_model_*::build_arch_graph*', 'llama_model_*::graph::*', 'llm_graph_context::*',
  'llm_build_*', 'llama_vocab*', 'llm_tokenizer_*', 'llama_grammar*',
];

test('no pattern overlaps a dispatcher, a retained family or a forbidden prefix', () => {
  for (const family of restoredFamilies) assert.ok(RETAINED.includes(family), `${family} must stay instrumented`);
  for (const family of RETAINED) assert.ok(FORBIDDEN_REMOVALS.includes(family), `${family} is not forbidden`);
  for (const { pattern } of entries) {
    assert.equal(forbiddenOverlap(pattern), undefined, `${pattern} overlaps ${forbiddenOverlap(pattern)}`);
  }
});

test('the forbidden list rejects exact names and prefixes of async-reaching code', () => {
  for (const pattern of [
    'llama_sampler_sample', 'llama_sampler_*', 'llama_decode', 'llama_encode', 'llama_process', 'gguf_init_from_file',
    'ggml_backend_tensor_get', 'ggml_backend_sched_*', 'llama_kv_cache*', 'llama_kv_cache_context::apply',
    'llama_memory_hybrid::init_batch', 'common_speculative_init', 'mtmd_graph_qwen2vl::build()', 'llama_model_qwen3::load_arch_tensors*',
    ...restoredFamilies, 'llama_context::decode*', 'emscripten_futex_wait', 'ggml_webgpu_*', 'wuffs_base__io_buffer__compact', 'fread', 'read',
  ]) {
    assert.ok(forbiddenOverlap(pattern), `${pattern} must be rejected`);
  }
  for (const { pattern } of entries) assert.equal(forbiddenOverlap(pattern), undefined, `${pattern}`);
});

test('every pattern carries its own comment block', () => {
  const lines = denylistSource.split('\n');
  lines.forEach((line, index) => {
    if (line.startsWith('llamadart_asyncify_remove(')) {
      assert.ok(lines[index - 1]?.startsWith('#'), `${line}: the line above must be its reason`);
    }
  });
});

test('CI verifies the denylist on every built core and candidate build', () => {
  for (const workflow of ['.github/workflows/ci.yml', '.github/workflows/bridge_candidate.yml']) {
    assert.match(read(workflow), /scripts\/build\/verify_asyncify_denylist\.sh/, workflow);
  }
  assert.match(read('.github/workflows/ci.yml'), /name: Verify Asyncify denylist\n\s+if: steps\.core-cache\.outputs\.cache-hit != 'true'/);
  assert.match(read('AGENTS.md'), /verify_asyncify_denylist\.sh[\s\S]*every core/);
  assert.match(read('CONTRIBUTING.md'), /re-audit the Asyncify\s+denylist on all four cores/);
});

test('the generated file holds one pattern per line without blank lines', (t) => {
  const probe = spawnSync('cmake', ['--version'], { encoding: 'utf8' });
  if (probe.error || probe.status !== 0) {
    t.skip('cmake is not installed');
    return;
  }
  const binaryDir = mkdtempSync(path.join(tmpdir(), 'asyncify-remove-'));
  try {
    const run = spawnSync('cmake', ['-P', path.join(root.pathname, 'cmake/asyncify_remove.cmake')], {
      cwd: binaryDir, encoding: 'utf8',
    });
    assert.equal(run.status, 0, run.stderr);
    const text = readFileSync(path.join(binaryDir, 'generated/asyncify_remove.txt'), 'utf8');
    assert.ok(text.endsWith('\n') && !text.endsWith('\n\n'));
    assert.deepEqual(text.slice(0, -1).split('\n'), entries.map(({ pattern }) => pattern));
  } finally {
    rmSync(binaryDir, { recursive: true, force: true });
  }
});

const SYNTHETIC_CONFIG = {
  asyncImports: ['env.slow'],
  boundaries: [],
  audits: [],
  edges: [],
  closedWorld: [],
  neverCalled: [],
  retained: [],
  knownAsyncImportPatterns: [],
  linkLog: { imports: ['env.invoke_*', '*.slow'], removelist: null },
};

const wat = (functions, table = [], imports = []) => [
  '(module',
  ' (type $0 (func))',
  ' (type $1 (func (param i32)))',
  ' (import "env" "slow" (func $slow (type $0)))',
  ...imports,
  ...(table.length ? [` (elem $0 (i32.const 1) ${table.join(' ')})`] : []),
  ...functions.flatMap(([name, ...body]) => {
    const [bare, param] = name.split('@');
    const header = param ? '(type $1) (param $0 i32)' : '(type $0)';
    return [` (func $${bare} ${header}`, ...body.map((line) => `  ${line}`), ' )'];
  }),
  ')',
].join('\n').split('\n');

const verify = async (functions, patterns, config = {}, table = [], imports = []) => analyze(
  await parseWat(wat(functions, table, imports)),
  patterns.map((pattern) => ({ pattern, rationale: 'test' })),
  { ...SYNTHETIC_CONFIG, ...config },
).errors;

test('verifier accepts a pattern whose functions cannot reach an async import', async () => {
  assert.deepEqual(await verify([['leaf', '(nop)'], ['keep', '(call $slow)']], ['leaf']), []);
});

test('verifier reports the path from a removed function to an async import', async () => {
  const errors = await verify([
    ['middle', '(call $slow)'], ['entry', '(call $middle)'], ['other', '(nop)'],
  ], ['entry', 'other']);
  assert.match(errors[0], /pattern entry removes entry, which reaches an async root: entry -> middle -> slow/);
});

test('verifier rejects a pattern that matches nothing', async () => {
  assert.deepEqual(await verify([['leaf', '(nop)']], ['leaf', 'gone*']), ['pattern gone* matches no function']);
});

test('verifier treats a configured boundary as an async root', async () => {
  const errors = await verify(
    [['boundary', '(nop)'], ['entry', '(call $boundary)']], ['entry'], { boundaries: ['boundary'] },
  );
  assert.match(errors.join('\n'), /pattern entry removes entry, which reaches an async root: entry -> boundary/);
});

test('verifier follows a constant table index through call_indirect', async () => {
  const errors = await verify([
    ['target@1', '(call $slow)'],
    ['entry', '(call_indirect $0 (type $1)', ' (i32.const 0)', ' (i32.const 1)', ')'],
  ], ['entry'], {}, ['$target']);
  assert.match(errors.join('\n'), /entry removes entry, which reaches an async root: entry -> target -> slow/);
});

test('verifier demands a reviewed audit for a computed indirect call', async () => {
  const body = ['(call_indirect $0 (type $1)', ' (i32.const 0)', ' (i32.load', '  (i32.const 8)', ' )', ')'];
  const functions = [['target@1', '(nop)'], ['entry', ...body]];
  const unreviewed = await verify(functions, ['entry'], {}, ['$target']);
  assert.match(unreviewed.join('\n'), /unreviewed call_indirect \(\(param i32\)\) index load@0\(#8\) in entry/);

  const audit = {
    id: 'entry-target', kind: 'call_indirect', sig: '(param i32)', index: 'load@0(#8)', in: ['entry'], targets: ['target'],
  };
  assert.deepEqual(await verify(functions, ['entry'], { audits: [audit] }, ['$target']), []);
});

test('verifier follows an audited indirect call into an async import', async () => {
  const body = ['(call_indirect $0 (type $1)', ' (i32.const 0)', ' (i32.load', '  (i32.const 8)', ' )', ')'];
  const audit = {
    id: 'entry-target', kind: 'call_indirect', sig: '(param i32)', index: 'load@0(#8)', in: ['entry'], targets: ['target'],
  };
  const errors = await verify([['target@1', '(call $slow)'], ['entry', ...body]], ['entry'], { audits: [audit] }, ['$target']);
  assert.match(errors.join('\n'), /entry calls target, which reaches an async root: target -> slow/);
});

test('verifier flags an audit that matches no call and a target that matches nothing', async () => {
  const unused = { id: 'stale', kind: 'call_indirect', sig: '(param i32)', index: 'L', in: ['entry'], targets: ['target'] };
  assert.match((await verify([['entry', '(nop)']], ['entry'], { audits: [unused] })).join('\n'), /audit stale matches no indirect call/);

  const body = ['(call_indirect $0 (type $1)', ' (i32.const 0)', ' (i32.load', '  (i32.const 8)', ' )', ')'];
  const empty = { id: 'empty', kind: 'call_indirect', sig: '(param i32)', index: 'load@0(#8)', in: ['entry'], targets: ['missing'] };
  const errors = await verify([['target@1', '(nop)'], ['entry', ...body]], ['entry'], { audits: [empty] }, ['$target']);
  assert.match(errors.join('\n'), /audit empty target missing matches no table function/);
});

test('verifier rejects a pattern that removes a retained family', async () => {
  const errors = await verify([['keep_me', '(nop)']], ['keep_*'], { retained: ['keep_*'] });
  assert.match(errors.join('\n'), /keep_me belongs to retained family keep_\* but a denylist pattern removes it/);
});

test('verifier rejects an audit that relies on a callback installer that is called', async () => {
  const guard = { id: 'no-install', callees: ['install'], allowedCallers: [] };
  const errors = await verify([['install', '(nop)'], ['entry', '(call $install)']], ['entry'], { neverCalled: [guard] });
  assert.match(errors.join('\n'), /no-install: entry calls install; review the audit that relies on it/);
});

test('verifier accepts a guarded callee only from its allowed callers', async () => {
  const guard = { id: 'internal-only', callees: ['install'], allowedCallers: ['builder*'] };
  const functions = [['install', '(nop)'], ['builder_a', '(call $install)'], ['entry', '(call $builder_a)']];
  assert.deepEqual(await verify(functions, ['entry'], { neverCalled: [guard] }), []);
  const errors = await verify([...functions, ['other', '(call $install)']], ['entry'], { neverCalled: [guard] });
  assert.match(errors.join('\n'), /internal-only: other calls install; review the audit that relies on it/);
});

test('verifier checks the call chain an edge summary relies on', async () => {
  const required = { id: 'load-first', chain: ['load*', 'count', 'build'] };
  const edge = { id: 'built', caller: ['entry'], callee: 'query', targets: ['read'], requires: ['load-first'] };
  const functions = [
    ['build', '(call $slow)'], ['count', '(call $build)'], ['load_model', '(call $count)'],
    ['read', '(nop)'], ['query', '(call $build)', '(call $read)'], ['entry', '(call $query)'],
  ];
  assert.deepEqual(await verify(functions, ['entry'], { edges: [edge], requiredCalls: [required] }), []);
  assert.match((await verify(functions, ['entry'], { requiredCalls: [required] })).join('\n'),
    /entry removes entry, which reaches an async root: entry -> query -> build -> slow/);

  const broken = functions.map(([name, ...body]) => (name === 'load_model' ? [name, '(nop)'] : [name, ...body]));
  assert.match((await verify(broken, ['entry'], { edges: [edge], requiredCalls: [required] })).join('\n'),
    /load-first: load\* does not call count; review what relies on it/);
  assert.match((await verify(functions, ['entry'], { edges: [edge] })).join('\n'),
    /edge summary built requires unknown guard load-first/);
});

test('std::function copy sites never take a call target', () => {
  const calls = INDIRECT_AUDITS.find(({ id }) => id === 'std-function-calls');
  const copies = INDIRECT_AUDITS.find(({ id }) => id === 'std-function-copies');
  assert.ok(calls.targets.every((target) => target.includes('::operator()(')));
  assert.ok(copies.targets.every((target) => !target.includes('operator()')));
  assert.ok(!copies.index.includes(calls.index));
  assert.ok(!copies.index64.includes(calls.index64));
});

test('memory64 std::function copy audit does not claim the invocation slot', async () => {
  const copies = INDIRECT_AUDITS.find(({ id }) => id === 'std-function-copies');
  const caller = 'std::__2::__function::__value_func<void* ()>::__value_func()';
  const types = 'std::__2::__function::__func<Callback, void* ()>';
  const clone = '$"' + types + '::__clone() const"';
  const cloneInto = '$"' + types + '::__clone(std::__2::__function::__base<void* ()>*) const"';
  const destroy = '$"' + types + '::destroy()"';
  const invoke = '$"' + types + '::operator()()"';
  const verifySlot = async (offset) => {
    const module = await parseWat([
      '(module',
      ' (type $0 (func))',
      ' (type $1 (func (param i64) (result i64)))',
      ' (type $2 (func (param i64 i64)))',
      ' (type $3 (func (param i64)))',
      ' (import "env" "slow" (func $slow (type $0)))',
      ' (table $0 i64 5 5 funcref)',
      ` (elem $0 (i64.const 1) ${clone} ${cloneInto} ${destroy} ${invoke})`,
      ` (func ${clone} (type $1) (param $0 i64) (result i64)`,
      '  (i64.const 0)',
      ' )',
      ` (func ${cloneInto} (type $2) (param $0 i64) (param $1 i64)`,
      '  (nop)',
      ' )',
      ` (func ${destroy} (type $3) (param $0 i64)`,
      '  (nop)',
      ' )',
      ` (func ${invoke} (type $1) (param $0 i64) (result i64)`,
      '  (call $slow)',
      '  (i64.const 0)',
      ' )',
      ` (func $"${caller}" (type $1) (param $0 i64) (result i64)`,
      '  (call_indirect $0 (type $1)',
      '   (local.get $0)',
      `   (i64.load offset=${offset}`,
      '    (i64.load',
      '     (local.get $0)',
      '    )',
      '   )',
      '  )',
      ' )',
      ')',
    ]);
    assert.equal(module.wide, true);
    return analyze(module, [{ pattern: caller }], { ...SYNTHETIC_CONFIG, audits: [copies] }).errors;
  };
  assert.deepEqual(await verifySlot(16), []);
  assert.match((await verifySlot(48)).join('\n'), /unreviewed call_indirect .* index load@48\(load@0\(L\)\)/);
});

async function verifyMemory64VoidFunctionSlot(caller, index) {
  const wrapper = (method) => `"std::__2::__function::__func<Callback, void ()>::${method}()"`;
  const destroy = wrapper('destroy');
  const destroyDeallocate = wrapper('destroy_deallocate');
  const invoke = wrapper('operator()');
  const lines = wat([
    [`"${caller}"@1`, '(call_indirect $0 (type $1)', ' (local.get $0)', ` ${index}`, ')'],
    [`${destroy}@1`, '(nop)'],
    [`${destroyDeallocate}@1`, '(nop)'],
    [`${invoke}@1`, '(call $slow)'],
  ], [destroy, destroyDeallocate, invoke].map((name) => '$' + name)).map((line) => line.replaceAll('i32', 'i64'));
  lines.splice(1, 0, ' (table $0 i64 4 4 funcref)');
  const module = await parseWat(lines);
  assert.equal(module.wide, true);
  const ids = ['std-function-copies', 'std-function-calls', 'std-function-destroy'];
  const audits = INDIRECT_AUDITS.filter(({ id }) => ids.includes(id)).map((audit) => ({ ...audit, absentOk: true }));
  return analyze(module, [{ pattern: caller }], { ...SYNTHETIC_CONFIG, audits }).errors;
}

const MEMORY64_VOID_INVOKE_SLOT = '(i64.load offset=48 (i64.load (local.get $0)))';
const MEMORY64_VOID_DESTROY_SLOT = '(i64.load (i64.add (i64.load (local.get $0)) (local.get $0)))';
const VOID_FUNCTION_OPERATOR = 'std::__2::__function::__value_func<void ()>::operator()() const';

test('memory64 verifier follows an out-of-line std::function invocation even when its signature matches destroy', async () => {
  const errors = await verifyMemory64VoidFunctionSlot(VOID_FUNCTION_OPERATOR, MEMORY64_VOID_INVOKE_SLOT);
  assert.match(errors.join('\n'), /calls .*::operator\(\)\(\), which reaches an async root: .* -> slow/);
});

test('memory64 std::function destroy audit leaves an inlined invocation outside the caller list unreviewed', async () => {
  const caller = 'run_callback';
  assert.deepEqual(await verifyMemory64VoidFunctionSlot(caller, MEMORY64_VOID_DESTROY_SLOT), []);
  const errors = await verifyMemory64VoidFunctionSlot(caller, MEMORY64_VOID_INVOKE_SLOT);
  assert.match(errors.join('\n'), /unreviewed call_indirect .* index load@48\(load@0\(L\)\) in run_callback/);
});

test('memory64 std::function invocation audit does not claim the destroy slot in an invocation caller', async () => {
  assert.deepEqual(await verifyMemory64VoidFunctionSlot(VOID_FUNCTION_OPERATOR, MEMORY64_VOID_DESTROY_SLOT), []);
});

const callIndirectBody = (index) => ['(call_indirect $0 (type $1)', ' (i32.const 0)', ` ${index}`, ')'];
const loadAt = (offset) => `(i32.load offset=${offset} (i32.load (local.get $0)))`;

test('verifier gives a site the union of every audit that matches it', async () => {
  const functions = [['one@1', '(nop)'], ['two@1', '(call $slow)'], ['entry@1', ...callIndirectBody(loadAt(8))]];
  const claim = (id, target) => ({
    id, kind: 'call_indirect', sig: '(param i32)', index: 'load@8(load@0(L))', in: ['entry'], targets: [target],
  });
  const errors = await verify(functions, ['entry'], { audits: [claim('first', 'one'), claim('second', 'two')] }, ['$one', '$two']);
  assert.match(errors.join('\n'), /entry calls two, which reaches an async root: two -> slow/);
});

test('verifier leaves a differently shaped call in the same function unreviewed', async () => {
  const functions = [
    ['target@1', '(nop)'],
    ['entry@1', ...callIndirectBody(loadAt(8)), ...callIndirectBody(loadAt(16))],
  ];
  const audit = {
    id: 'slot-8', kind: 'call_indirect', sig: '(param i32)', index: 'load@8(load@0(L))', in: ['entry'], targets: ['target'],
  };
  const errors = await verify(functions, ['entry'], { audits: [audit] }, ['$target']);
  assert.equal(errors.length, 1);
  assert.match(errors[0], /unreviewed call_indirect \(\(param i32\)\) index load@16\(load@0\(L\)\) in entry/);
});

test('verifier rejects an indirect-call audit that leaves the table index open', async () => {
  const open = { id: 'open', kind: 'call_indirect', sig: '(param i32)', in: ['entry'], targets: [] };
  const errors = await verify([['entry@1', '(nop)']], ['entry'], { audits: [open] });
  assert.match(errors.join('\n'), /audit open must constrain the table index or declare anyIndex: true/);
});

const LINK_LINE = (imports, removelist = 'a*,operator new(unsigned long)') => (
  `utils:DEBUG: successfully executed wasm-opt --asyncify '--pass-arg=asyncify-imports@${imports}' `
  + `'--pass-arg=asyncify-removelist@${removelist}' --zero-filled-memory`);

test('link log parser reads the shell-quoted import and removal lists', () => {
  const parsed = parseLinkLog(`noise\n${LINK_LINE('env.invoke_*,*.emwgpuWaitAny')}\n`);
  assert.deepEqual(parsed.imports, ['env.invoke_*', '*.emwgpuWaitAny']);
  assert.deepEqual(parsed.removelist, ['a*', 'operator new(unsigned long)']);
  assert.throws(() => parseLinkLog('no asyncify here'), /0 distinct asyncify-imports lists/);
  assert.throws(() => parseLinkLog(`${LINK_LINE('*.a')}\n${LINK_LINE('*.b')}`), /2 distinct asyncify-imports lists/);
});

test('verifier fails on an import emcc marks async that ASYNC_IMPORTS lacks', async () => {
  const extra = ' (import "env" "free_file" (func $free_file (type $0)))';
  const config = { linkLog: { imports: ['env.invoke_*', '*.slow', '*.free_file'], removelist: null } };
  const errors = await verify([['leaf', '(nop)']], ['leaf'], config, [], [extra]);
  assert.match(errors.join('\n'), /import env\.free_file is on emcc's asyncify-imports list but not in ASYNC_IMPORTS/);
  assert.deepEqual(await verify([['leaf', '(nop)']], ['leaf'], { linkLog: { imports: ['env.invoke_*', '*.slow'], removelist: null } }, [], [extra]), []);
});

test('verifier fails on an ASYNC_IMPORTS entry emcc does not pass to asyncify', async () => {
  const errors = await verify([['leaf', '(nop)']], ['leaf'], { linkLog: { imports: ['env.invoke_*'], removelist: null } });
  assert.match(errors.join('\n'), /ASYNC_IMPORTS lists env\.slow, which emcc does not pass to --asyncify/);
});

test('verifier refuses to run without the link log', async () => {
  const errors = await verify([['leaf', '(nop)']], ['leaf'], { linkLog: null });
  assert.match(errors.join('\n'), /no link log: pass --link-log/);
});

test('verifier fails when the removelist emcc passed differs from the cmake file', async () => {
  const errors = await verify([['leaf', '(nop)']], ['leaf'], { linkLog: { imports: ['env.invoke_*', '*.slow'], removelist: ['leaf', 'extra*'] } });
  assert.match(errors.join('\n'), /asyncify-removelist emcc passed differs from cmake\/asyncify_remove\.cmake/);
});

test('the denylist script hands the link log to the verifier', () => {
  const script = read('scripts/build/verify_asyncify_denylist.sh');
  assert.match(script, /verify "\$SCRATCH\/pre-asyncify\.wasm" --link-log "\$SCRATCH\/link\.log"/);
  assert.match(script, />\s*"\$SCRATCH\/link\.log" 2>&1/);
});

const INVOKE_IMPORT = ' (import "env" "invoke_v" (func $invoke_v (type $1)))';

test('verifier follows a constant-index invoke_* into an async import', async () => {
  const errors = await verify([
    ['target', '(call $slow)'], ['entry', '(call $invoke_v', ' (i32.const 1)', ')'],
  ], ['entry'], {}, ['$target'], [INVOKE_IMPORT]);
  assert.match(errors.join('\n'), /pattern entry removes entry, which reaches an async root: entry -> target -> slow/);
});

test('verifier demands an audit for a computed invoke_* and follows its targets', async () => {
  const functions = [['target', '(call $slow)'], ['entry@1', '(call $invoke_v', ' (local.get $0)', ')']];
  const unreviewed = await verify(functions, ['entry'], {}, ['$target'], [INVOKE_IMPORT]);
  assert.match(unreviewed.join('\n'), /unreviewed invoke \(\) index  in entry/);

  const audit = { id: 'invoke-target', kind: 'invoke', sig: '', in: ['entry'], targets: ['target'] };
  const errors = await verify(functions, ['entry'], { audits: [audit] }, ['$target'], [INVOKE_IMPORT]);
  assert.match(errors.join('\n'), /entry calls target, which reaches an async root: target -> slow/);
});

test('the internal custom-op audit permits only the reviewed host builders', async () => {
  const internal = NEVER_CALLED.find(({ id }) => id === 'internal-custom-ops-only');
  const qualified = (name) => `"llama_moe_cache::impl::${name}() const"`;
  const functions = [
    ['entry', '(nop)'],
    ['ggml_custom_4d', '(nop)'],
    ['ggml_custom_inplace', '(nop)'],
    [qualified('build_host_call'), '(call $ggml_custom_4d)'],
    [qualified('build_host_add'), '(call $ggml_custom_inplace)'],
  ];
  const config = { neverCalled: [internal] };
  assert.deepEqual(await verify(functions, ['entry'], config), []);
  for (const name of ['build_host_other', 'build_host_call_extra']) {
    const extra = [...functions, [qualified(name), '(call $ggml_custom_4d)']];
    assert.match((await verify(extra, ['entry'], config)).join('\n'),
      new RegExp(`internal-custom-ops-only: .*::${name}.* calls ggml_custom_4d`));
  }
  assert.match((await verify(functions, ['entry'], config, ['$ggml_custom_4d'])).join('\n'),
    /internal-custom-ops-only.*ggml_custom_4d/);
});

test('the memory64 CPU custom audits require the reviewed call slots', async () => {
  const caller = 'ggml_graph_compute_thread';
  const target = 'ggml_compute_forward_internal_saxpy';
  const other = 'ggml_compute_forward_top_k_rows';
  const param = '(param i64 i64)';
  const table = ` (elem $0 (i64.const 1) $${target} $${other})`;
  const verifyCpuSlot = async (id, args, index) => {
    const audit = INDIRECT_AUDITS.find((entry) => entry.id === id);
    const sig = `(param ${args.map(() => 'i64').join(' ')})`;
    const module = await parseWat([
      '(module',
      ' (table $0 i64 3 3 funcref)',
      ` (type $0 (func ${sig}))`,
      ` (type $1 (func ${param}))`,
      ' (type $2 (func))',
      ' (import "env" "slow" (func $slow (type $2)))',
      table,
      ` (func $${target} (type $1) (param $0 i64) (param $1 i64) (nop))`,
      ` (func $${other} (type $1) (param $0 i64) (param $1 i64) (nop))`,
      ` (func $${caller} (type $0) ${args.map((_, i) => `(param $${i} i64)`).join(' ')}`,
      '  (call_indirect $0 (type $0)',
      ...args.map((arg) => `   (local.get $${arg})`),
      `   ${index}`,
      '  )',
      ' )',
      ')',
    ]);
    assert.equal(module.wide, true);
    return analyze(module, [{ pattern: caller }], { ...SYNTHETIC_CONFIG, audits: [audit], neverCalled: NEVER_CALLED }).errors;
  };
  assert.deepEqual(await verifyCpuSlot('cpu-custom-op', [0, 1, 2, 3], '(local.get $0)'), []);
  assert.deepEqual(await verifyCpuSlot('cpu-internal-op', [0, 1], '(local.get $0)'), []);
  assert.deepEqual(await verifyCpuSlot('cpu-map-custom-op', [0, 1], '(i64.load offset=84 align=4 (local.get $0))'), []);
  assert.match((await verifyCpuSlot('cpu-custom-op', [0, 1, 2, 3], '(i64.load offset=16 (local.get $0))')).join('\n'),
    /unreviewed call_indirect .* index load@16\(L\)/);
});

test('CMake verifies the callback on every MoE and QSA internal custom op', (t) => {
  const probe = spawnSync('cmake', ['--version']);
  if (probe.error || probe.status !== 0) {
    t.skip('cmake is not installed');
    return;
  }
  assert.match(cmake, /^include\(cmake\/asyncify_remove\.cmake\)\ninclude\(cmake\/verify_internal_custom_ops\.cmake\)$/m);
  const dir = mkdtempSync(path.join(tmpdir(), 'moe-custom-ops-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  mkdirSync(path.join(dir, 'src/models'), { recursive: true });
  const file = path.join(dir, 'src/llama-moe-cache.cpp');
  const ids = ['cache_assign', 'host_call', 'host_add', 'cache_book', 'cache_fill'];
  const run = (nonNull) => {
    const source = ids.map((id) => {
      const call = id === 'host_call' ? 'ggml_custom_4d' : 'ggml_custom_inplace';
      const callback = id === nonNull ? 'serve_fn' : 'nullptr';
      return `${call}(ctx, args, ${callback}, 1, const_cast<char *>("ggml_internal_${id}"));`;
    }).join('\n');
    writeFileSync(file, source);
    const qsaCallback = nonNull === 'top_k_rows' ? 'serve_rows' : 'nullptr';
    writeFileSync(path.join(dir, 'src/models/qwen4exp.cpp'),
      `ggml_custom_4d(ctx, args, ${qsaCallback}, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));`);
    return spawnSync('cmake', [`-DLLAMA_CPP_DIR=${dir}`, '-P', path.join(root.pathname, 'cmake/verify_internal_custom_ops.cmake')], {
      encoding: 'utf8',
    });
  };
  const clean = run();
  assert.equal(clean.status, 0, clean.stderr);
  for (const id of ['host_call', 'host_add']) {
    const mutated = run(id);
    assert.equal(mutated.status, 1, mutated.stderr);
    assert.match(mutated.stderr, /Re-audit the MoE custom-op callback/);
  }
  const qsa = run('top_k_rows');
  assert.equal(qsa.status, 1, qsa.stderr);
  assert.match(qsa.stderr, /Re-audit the QSA custom-op callback/);
});
