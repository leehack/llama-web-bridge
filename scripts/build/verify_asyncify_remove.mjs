#!/usr/bin/env node
// Proves the ASYNCIFY_REMOVE denylist (cmake/asyncify_remove.cmake) against the
// module Binaryen analyses: every pattern must match a function, and nothing a
// pattern matches may reach an async import, a polymorphic dispatch boundary
// or an indirect call that scripts/build/asyncify_audit_config.mjs has not
// reviewed.
//
//   node scripts/build/verify_asyncify_remove.mjs capture <emscripten_temp> <out.wasm>
//   node scripts/build/verify_asyncify_remove.mjs verify <pre-asyncify.wasm|.wat> [patterns.cmake] --link-log <link.log>
//
// `capture` rebuilds the module that `wasm-opt --asyncify` receives from the
// `emcc-*-wasm-emscripten-finalize.wasm` that EMCC_DEBUG=1 EMCC_DEBUG_SAVE=1
// leaves behind (CONTRIBUTING.md, "Asyncify denylist").
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';

import {
  ASYNC_IMPORTS, BOUNDARIES, CLOSED_WORLD, ABSENT_OK, EDGE_SUMMARIES, INDIRECT_AUDITS, KNOWN_ASYNC_IMPORT_PATTERNS, NEVER_CALLED, REQUIRED_CALLS,
  RETAINED,
} from './asyncify_audit_config.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
export const DEFAULT_PATTERNS_FILE = path.join(ROOT, 'cmake/asyncify_remove.cmake');

// Binaryen matches `*` against the whole function name and treats every other
// character literally.
export function wildcardMatch(pattern, text) {
  const parts = pattern.split('*');
  if (parts.length === 1) return pattern === text;
  if (!text.startsWith(parts[0])) return false;
  let at = parts[0].length;
  for (let i = 1; i < parts.length - 1; i += 1) {
    const found = text.indexOf(parts[i], at);
    if (found < 0) return false;
    at = found + parts[i].length;
  }
  const last = parts[parts.length - 1];
  return text.length - at >= last.length && text.endsWith(last);
}

// emcc builds the real `asyncify-imports` list from every JS library function
// marked `__async: true`, and passes the denylist as `asyncify-removelist`;
// both appear on the wasm-opt command line that EMCC_DEBUG=1 logs, shell-quoted.
export function parseLinkLog(text) {
  const imports = new Set();
  const removelists = new Set();
  for (const match of text.matchAll(/asyncify-imports@([^'"\n]+)/g)) imports.add(match[1]);
  for (const match of text.matchAll(/asyncify-removelist@([^'"\n]+)/g)) removelists.add(match[1]);
  if (imports.size !== 1) {
    throw new Error(`the link log holds ${imports.size} distinct asyncify-imports lists; link with EMCC_DEBUG=1 and keep the whole log`);
  }
  if (removelists.size > 1) throw new Error('the link log holds several asyncify-removelist lists');
  return {
    imports: [...imports][0].split(','),
    removelist: removelists.size ? [...removelists][0].split(',') : null,
  };
}

// Entries in cmake/asyncify_remove.cmake: llamadart_asyncify_remove("pattern")
// preceded by the comment block that gives its reason.
export function parseRemovePatterns(cmakeText) {
  const entries = [];
  let comment = [];
  for (const line of cmakeText.split('\n')) {
    const call = /^llamadart_asyncify_remove\("([^"]*)"\)\s*$/.exec(line);
    if (call) {
      entries.push({ pattern: call[1], rationale: comment.join(' ') });
      comment = [];
    } else if (line.startsWith('#')) {
      comment.push(line.replace(/^#\s?/, '').trim());
    } else {
      comment = [];
    }
  }
  return entries;
}

function unescapeWatName(token) {
  const quoted = token.startsWith('$"') ? token.slice(2, -1) : token.slice(1);
  return quoted.replace(/\\([0-9a-fA-F]{2}|.)/g, (_, escape) => {
    if (escape.length === 2) return String.fromCharCode(Number.parseInt(escape, 16));
    return { n: '\n', t: '\t', r: '\r' }[escape] ?? escape;
  });
}

const NAME = String.raw`\$(?:"(?:[^"\\]|\\.)*"|[^\s()]+)`;
const FUNC_HEADER = new RegExp(String.raw`^ \(func (${NAME})(?: \(type (\$[^\s()]+)\))?`);
const IMPORT = new RegExp(String.raw`^ \(import "([^"]*)" "([^"]*)" \(func (${NAME}) \(type (\$[^\s()]+)\)`);
const TYPE = /^ \(type (\$[^\s()]+) \(func(.*)\)\)$/;
const CALL = new RegExp(String.raw`\((?:return_)?call (${NAME})`, 'g');
const CALL_INDIRECT = new RegExp(String.raw`\((?:return_)?call_indirect (\$[^\s()]+) \(type (\$[^\s()]+)\)`, 'g');
const INDEX_CONST = /^\s*\(i(?:32|64)\.const (-?\d+)\)$/;
const INVOKE_PREFIX = 'invoke_';
const UNSUPPORTED_CALL = /\((?:return_call_ref|call_ref|ref\.func|table\.(?:get|set))\b/;

// One function per record. `calls` are direct callees; `invokes` pair the
// invoke_* import with the constant table index, or null when the index is
// computed; `indirect` lists the call_indirect signatures.
const stripNames = (line) => line.replace(/\$"(?:[^"\\]|\\.)*"/g, '$_').replace(/"(?:[^"\\]|\\.)*"/g, '""');
const parenDelta = (line) => {
  const text = stripNames(line);
  return (text.match(/\(/g)?.length ?? 0) - (text.match(/\)/g)?.length ?? 0);
};

// Condenses the table-index operand of a call_indirect: `#12` for a constant
// index, `load@8(load@0(L))` for a vtable or function-pointer field load.
export function summarizeIndex(lines) {
  return lines.join(' ')
    .replace(/\s+/g, ' ')
    .replace(/\(i(?:32|64)\.load(?: offset=(\d+))?/g, (_, offset) => `load@${offset ?? 0}(`)
    .replace(/\(local\.get \$[^\s()]+\)/g, 'L')
    .replace(/\(i(?:32|64)\.const (-?\d+)\)/g, '#$1')
    .replace(/\(i(?:32|64)\.add/g, 'add(')
    .replace(/\(i(?:32|64)\.[a-z_.0-9]+/g, 'op(')
    .replace(/ /g, '');
}

export async function parseWat(lines) {
  const types = new Map();
  const functions = [];
  const byName = new Map();
  const elem = new Map();
  const exports = [];
  let wide = false;
  let current = null;
  let invokeOpen = null;
  let depth = 0;
  const openIndirect = [];
  const add = (record) => {
    record.id = functions.length;
    functions.push(record);
    byName.set(record.name, record);
  };
  for await (const line of lines) {
    if (invokeOpen) {
      const match = INDEX_CONST.exec(line);
      invokeOpen.index = match ? Number(match[1]) : null;
      current.invokes.push(invokeOpen);
      invokeOpen = null;
    }
    const before = depth;
    depth += parenDelta(line);
    for (const open of openIndirect) open.lines.push(line);
    while (openIndirect.length && depth <= openIndirect[openIndirect.length - 1].depth) {
      const { site, lines: body, depth: base } = openIndirect.pop();
      let start = body.length - 1;
      while (start > 0 && !(body[start].startsWith(' '.repeat(base + 1)) && body[start][base + 1] === '(')) start -= 1;
      site.index = summarizeIndex(body.slice(start, -1));
    }
    if (line.startsWith(' (func ')) {
      const header = FUNC_HEADER.exec(line);
      if (!header) throw new Error(`unparsable function header: ${line.slice(0, 200)}`);
      current = {
        name: unescapeWatName(header[1]), type: header[2] ?? '', imported: false,
        calls: [], invokes: [], indirect: [],
      };
      add(current);
      continue;
    }
    if (line.startsWith(' (import ')) {
      const header = IMPORT.exec(line);
      if (header) {
        add({
          name: unescapeWatName(header[3]), type: header[4], imported: true,
          module: header[1], field: header[2], calls: [], invokes: [], indirect: [],
        });
      }
      continue;
    }
    if (line.startsWith(' (export ')) {
      const exported = /^ \(export "[^"]*" \(func (\$(?:"(?:[^"\\]|\\.)*"|[^\s()]+))\)\)$/.exec(line);
      if (exported) exports.push(unescapeWatName(exported[1]));
      continue;
    }
    if (line.startsWith(' (type ')) {
      const header = TYPE.exec(line);
      if (header) types.set(header[1], header[2].trim());
      continue;
    }
    if (line.startsWith(' (table ')) {
      if (/^ \(table \S+ i64 /.test(line)) wide = true;
      continue;
    }
    if (line.startsWith(' (elem ')) {
      const [, base, rest] = /^ \(elem \S+ \(i(?:32|64)\.const (\d+)\)(.*)\)$/.exec(line) ?? [];
      if (base === undefined) throw new Error(`unsupported elem segment: ${line.slice(0, 200)}`);
      const names = [...rest.matchAll(new RegExp(NAME, 'g'))].map((m) => unescapeWatName(m[0]));
      names.forEach((name, i) => elem.set(Number(base) + i, name));
      continue;
    }
    if (!current || line === ' )' || !line.startsWith('  ')) {
      if (line === ' )') current = null;
      continue;
    }
    if (UNSUPPORTED_CALL.test(line)) throw new Error(`unmodelled call form in ${current.name}: ${line.trim()}`);
    if (line.includes('(call')) {
      for (const match of line.matchAll(CALL)) {
        const callee = unescapeWatName(match[1]);
        if (callee.startsWith(INVOKE_PREFIX)) invokeOpen = { callee, index: null };
        else current.calls.push(callee);
      }
    }
    if (line.includes('call_indirect')) {
      for (const match of line.matchAll(CALL_INDIRECT)) {
        const site = { type: match[2], index: '' };
        current.indirect.push(site);
        openIndirect.push({ site, lines: [line], depth: before });
      }
    }
  }
  return { types, functions, byName, elem, exports, wide };
}

export async function* watLines(file) {
  yield* readline.createInterface({ input: fs.createReadStream(file), crlfDelay: Infinity });
}

function wasmDisLines(wasmFile, wasmDis) {
  const child = spawn(wasmDis, [wasmFile, '--all-features'], { stdio: ['ignore', 'pipe', 'inherit'] });
  const closed = new Promise((resolve, reject) => {
    child.on('error', reject);
    child.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`wasm-dis exited ${code}`))));
  });
  const lines = readline.createInterface({ input: child.stdout, crlfDelay: Infinity });
  return (async function* generate() {
    yield* lines;
    await closed;
  }());
}

export function findBinaryenTool(name) {
  const candidates = [
    process.env.EM_BINARYEN_ROOT && path.join(process.env.EM_BINARYEN_ROOT, 'bin', name),
    process.env.EMSDK && path.join(process.env.EMSDK, 'upstream', 'bin', name),
    path.join(process.env.HOME ?? '', '.cache', 'emsdk', 'upstream', 'bin', name),
  ].filter(Boolean);
  const configured = spawnSync('em-config', ['BINARYEN_ROOT'], { encoding: 'utf8' });
  if (configured.status === 0 && configured.stdout.trim()) candidates.push(path.join(configured.stdout.trim(), 'bin', name));
  return candidates.find((candidate) => fs.existsSync(candidate)) ?? name;
}

export async function loadModule(file, wasmDis = findBinaryenTool('wasm-dis')) {
  return parseWat(file.endsWith('.wat') ? watLines(file) : wasmDisLines(file, wasmDis));
}

export const DEFAULT_CONFIG = Object.freeze({
  asyncImports: ASYNC_IMPORTS,
  boundaries: BOUNDARIES,
  audits: INDIRECT_AUDITS,
  edges: EDGE_SUMMARIES,
  closedWorld: CLOSED_WORLD,
  neverCalled: NEVER_CALLED,
  requiredCalls: REQUIRED_CALLS,
  retained: RETAINED,
  absentOk: ABSENT_OK,
  knownAsyncImportPatterns: KNOWN_ASYNC_IMPORT_PATTERNS,
});

// An invoke_* import takes the table index first; the function it calls does not.
export function invokeTargetSignature(signature) {
  const match = /^\(param ([^)]*)\)(.*)$/.exec(signature);
  if (!match) return signature;
  const rest = match[1].split(' ').slice(1);
  return `${rest.length ? `(param ${rest.join(' ')})` : ''}${match[2]}`.trim();
}

// Returns every violation of the denylist contract plus a summary for review.
export function analyze(module, entries, config = DEFAULT_CONFIG) {
  const errors = [];
  const { functions, byName, elem, types, wide } = module;
  const sig = (type) => types.get(type) ?? type;
  // A memory64 module widens every pointer to i64 and its vtable and struct
  // offsets, so audits written against the wasm32 text compare by parameter
  // and result count there. Only an explicit index64 constrains the index there.
  const shape = (signature) => {
    const count = (group) => ((new RegExp(`\\(${group} ([^)]*)\\)`).exec(signature)?.[1] ?? '').split(' ').filter(Boolean).length);
    return `${count('param')}:${count('result')}`;
  };
  const sameSignature = (left, right) => (wide ? shape(left) === shape(right) : left === right);
  const matches = (patterns, fn) => patterns.some((pattern) => wildcardMatch(pattern, fn.name));
  const defined = functions.filter((fn) => !fn.imported);
  const tableFunctions = [...new Set(elem.values())].map((name) => byName.get(name)).filter(Boolean);

  const linkLog = config.linkLog;
  if (!linkLog) errors.push('no link log: pass --link-log with the EMCC_DEBUG=1 output of the link, which holds the asyncify-imports list emcc really used');
  else {
    const listed = (qualified) => linkLog.imports.some((pattern) => wildcardMatch(pattern, qualified));
    for (const fn of functions) {
      const qualified = `${fn.module}.${fn.field}`;
      if (fn.imported && !fn.name.startsWith(INVOKE_PREFIX) && listed(qualified) && !config.asyncImports.includes(qualified)) {
        errors.push(`import ${qualified} is on emcc's asyncify-imports list but not in ASYNC_IMPORTS; a function marked __async: true suspends`);
      }
    }
    for (const qualified of config.asyncImports) {
      if (!listed(qualified) && !(config.unlistedAsyncImports ?? []).includes(qualified)) {
        errors.push(`ASYNC_IMPORTS lists ${qualified}, which emcc does not pass to --asyncify; check the __async marker`);
      }
    }
    if (linkLog.removelist) {
      const logged = [...linkLog.removelist].sort().join('\n');
      const reviewed = entries.map(({ pattern }) => pattern).sort().join('\n');
      if (logged !== reviewed) errors.push('the asyncify-removelist emcc passed differs from cmake/asyncify_remove.cmake');
    }
  }
  const asyncRoots = new Set();
  for (const qualified of config.asyncImports) {
    const fn = functions.find((candidate) => candidate.imported && `${candidate.module}.${candidate.field}` === qualified);
    if (!fn) errors.push(`async import ${qualified} is not imported by the module; update scripts/build/asyncify_audit_config.mjs`);
    else asyncRoots.add(fn.id);
  }
  for (const fn of functions) {
    if (fn.imported && !asyncRoots.has(fn.id) && !fn.name.startsWith(INVOKE_PREFIX)
      && config.knownAsyncImportPatterns.some((pattern) => wildcardMatch(pattern, `${fn.module}.${fn.field}`))) {
      errors.push(`import ${fn.module}.${fn.field} can suspend but is not in ASYNC_IMPORTS`);
    }
  }

  const roots = new Set(asyncRoots);
  for (const boundary of config.boundaries) {
    const found = defined.filter((fn) => wildcardMatch(boundary, fn.name));
    if (!found.length) errors.push(`boundary ${boundary} matches no function; update scripts/build/asyncify_audit_config.mjs`);
    for (const fn of found) roots.add(fn.id);
  }

  const unusedEdges = new Set(config.edges.map((edge) => edge.id));
  const edgeTargets = new Map();
  const tableTarget = (index) => byName.get(elem.get(index));
  const directSuccessors = (fn) => {
    const out = [];
    for (const name of fn.calls) {
      const callee = byName.get(name);
      const edge = callee && config.edges.find((candidate) => matches(candidate.caller, fn)
        && wildcardMatch(candidate.callee, callee.name));
      if (edge) {
        unusedEdges.delete(edge.id);
        if (!edgeTargets.has(edge.id)) {
          const found = defined.filter((target) => matches(edge.targets, target));
          if (!found.length) errors.push(`edge ${edge.id} targets match no function`);
          edgeTargets.set(edge.id, found);
        }
        out.push(...edgeTargets.get(edge.id));
      } else if (callee) {
        out.push(callee);
      }
    }
    for (const invoke of fn.invokes) {
      const callee = invoke.index === null ? null : tableTarget(invoke.index);
      if (callee) out.push(callee);
    }
    for (const site of fn.indirect) {
      const fixed = /^#(\d+)$/.exec(site.index);
      const callee = fixed && tableTarget(Number(fixed[1]));
      if (callee) out.push(callee);
    }
    return out;
  };

  const patternMatches = entries.map(({ pattern }) => ({
    pattern,
    functions: defined.filter((fn) => wildcardMatch(pattern, fn.name)),
  }));
  for (const { pattern, functions: found } of patternMatches) {
    if (!found.length) errors.push(`pattern ${pattern} matches no function`);
  }
  const removed = new Set(patternMatches.flatMap(({ functions: found }) => found.map((fn) => fn.id)));
  for (const pattern of config.retained) {
    const found = defined.filter((fn) => wildcardMatch(pattern, fn.name));
    if (!found.length && !(config.absentOk ?? []).includes(pattern)) errors.push(`retained family ${pattern} matches no function; update scripts/build/asyncify_audit_config.mjs`);
    for (const fn of found) {
      if (removed.has(fn.id)) errors.push(`${fn.name} belongs to retained family ${pattern} but a denylist pattern removes it`);
    }
  }

  // Functions that reach an async root through direct and constant-index
  // calls alone; indirect calls are the audits' job.
  const reverse = functions.map(() => []);
  for (const fn of functions) for (const callee of directSuccessors(fn)) reverse[callee.id].push(fn.id);
  const towardRoot = new Map([...roots].map((id) => [id, null]));
  const queue = [...roots];
  for (let head = 0; head < queue.length; head += 1) {
    for (const caller of reverse[queue[head]]) {
      if (!towardRoot.has(caller)) {
        towardRoot.set(caller, queue[head]);
        queue.push(caller);
      }
    }
  }
  const witness = (id) => {
    const names = [];
    for (let at = id; at !== null; at = towardRoot.get(at)) names.push(functions[at].name.slice(0, 90));
    return names.join(' -> ');
  };
  for (const { pattern, functions: found } of patternMatches) {
    for (const fn of found) {
      if (towardRoot.has(fn.id)) errors.push(`pattern ${pattern} removes ${fn.name}, which reaches an async root: ${witness(fn.id)}`);
    }
  }

  for (const audit of config.audits) {
    if (audit.kind === 'call_indirect' && !audit.index && !audit.anyIndex) {
      errors.push(`audit ${audit.id} must constrain the table index or declare anyIndex: true`);
    }
  }
  const requiredCalls = config.requiredCalls ?? [];
  const guardIds = new Set([...config.neverCalled, ...requiredCalls].map((guard) => guard.id));
  for (const audit of config.audits) {
    for (const id of audit.requires ?? []) if (!guardIds.has(id)) errors.push(`audit ${audit.id} requires unknown guard ${id}`);
  }
  for (const edge of config.edges) {
    for (const id of edge.requires ?? []) if (!guardIds.has(id)) errors.push(`edge summary ${edge.id} requires unknown guard ${id}`);
  }
  // A reason may rest on "this function always calls that one first": each
  // link of the chain must still be a direct call.
  for (const required of requiredCalls) {
    for (let link = 0; link + 1 < required.chain.length; link += 1) {
      const [from, to] = [required.chain[link], required.chain[link + 1]];
      const callers = defined.filter((fn) => wildcardMatch(from, fn.name));
      if (!callers.some((fn) => fn.calls.some((callee) => wildcardMatch(to, callee)))) {
        errors.push(`${required.id}: ${from} does not call ${to}; review what relies on it`);
      }
    }
  }
  const unusedAudits = new Set(config.audits.map((audit) => audit.id));
  const closure = new Set(removed);
  const via = new Map([...removed].map((id) => [id, null]));
  const work = [...removed];
  const siteCounts = new Map();
  const auditShapes = new Map();
  const overlaps = new Map();
  const chain = (id) => {
    const names = [];
    for (let at = id; at !== null; at = via.get(at)) names.push(functions[at].name.slice(0, 90));
    return names.reverse().join(' -> ');
  };
  const checkedPatterns = new Set();
  const auditTargets = (audit, signature, fn) => {
    const found = tableFunctions.filter((target) => sameSignature(sig(target.type), signature) && matches(audit.targets, target));
    for (const pattern of audit.targets) {
      const key = wide ? `${audit.id}\0${pattern}` : `${audit.id}\0${pattern}\0${signature}`;
      if (checkedPatterns.has(key)) continue;
      checkedPatterns.add(key);
      const pool = audit.family || wide ? tableFunctions : found;
      if (!pool.some((target) => wildcardMatch(pattern, target.name)) && !(audit.optionalTargets ?? []).includes(pattern)) {
        errors.push(`audit ${audit.id} target ${pattern} matches no table function of signature ${signature}`);
      }
    }
    return found;
  };
  const reportSite = (fn, kind, signature, index) => {
    const applies = (candidate) => {
      const indexPatterns = wide ? candidate.index64 : candidate.index;
      return candidate.kind === kind
        && (!candidate.sig || sameSignature(candidate.sig, signature))
        && (!indexPatterns || [indexPatterns].flat().some((pattern) => wildcardMatch(pattern, index)))
        && matches(candidate.in, fn);
    };
    const chosen = config.audits.filter(applies);
    if (!chosen.length) {
      errors.push(`unreviewed ${kind} (${signature}) index ${index} in ${fn.name}, reached ${chain(fn.id)}`);
      return [];
    }
    if (chosen.length > 1) {
      const key = chosen.map((audit) => audit.id).join(' + ');
      overlaps.set(key, (overlaps.get(key) ?? 0) + 1);
    }
    const targets = chosen.flatMap((audit) => {
      unusedAudits.delete(audit.id);
      siteCounts.set(audit.id, (siteCounts.get(audit.id) ?? 0) + 1);
      const shapeKey = `${signature} @ ${wide && !audit.index64 ? '*' : index}`;
      const shapes = auditShapes.get(audit.id) ?? new Map();
      shapes.set(shapeKey, (shapes.get(shapeKey) ?? 0) + 1);
      auditShapes.set(audit.id, shapes);
      return auditTargets(audit, signature, fn);
    });
    if (!targets.length && chosen.every((audit) => audit.targets.length)) {
      errors.push(`no audit for ${kind} (${signature}) in ${fn.name.slice(0, 160)} has a table target of that signature`);
    }
    return targets;
  };
  for (let head = 0; head < work.length; head += 1) {
    const fn = functions[work[head]];
    const next = directSuccessors(fn);
    for (const site of fn.indirect) {
      if (!/^#\d+$/.test(site.index)) next.push(...reportSite(fn, 'call_indirect', sig(site.type), site.index));
    }
    for (const invoke of fn.invokes) {
      if (invoke.index === null) {
        next.push(...reportSite(fn, 'invoke', invokeTargetSignature(sig(byName.get(invoke.callee)?.type)), ''));
      }
    }
    for (const callee of next) {
      if (closure.has(callee.id)) continue;
      closure.add(callee.id);
      via.set(callee.id, fn.id);
      work.push(callee.id);
      if (towardRoot.has(callee.id)) {
        errors.push(`${fn.name} calls ${callee.name}, which reaches an async root: ${witness(callee.id)}`);
      }
    }
  }
  for (const id of unusedAudits) if (!config.audits.find((audit) => audit.id === id).absentOk) errors.push(`audit ${id} matches no indirect call in the removed closure; delete it or fix its pattern`);
  for (const id of unusedEdges) errors.push(`edge summary ${id} matches no call in the removed closure; delete it or fix its patterns`);

  // An audit may rest on "nothing installs this callback": the installers must
  // stay uncalled, unexported and out of the function table.
  const exported = new Set(module.exports);
  for (const guard of config.neverCalled) {
    for (const fn of functions) {
      if (!guard.callees.some((pattern) => wildcardMatch(pattern, fn.name))) continue;
      const callers = defined.filter((caller) => caller.calls.includes(fn.name) && !matches(guard.allowedCallers, caller));
      for (const caller of callers) errors.push(`${guard.id}: ${caller.name} calls ${fn.name}; review the audit that relies on it`);
      if (exported.has(fn.name) || [...elem.values()].includes(fn.name)) errors.push(`${guard.id}: ${fn.name} is exported or stored in the function table`);
    }
  }

  for (const world of config.closedWorld) {
    const inside = [...closure].map((id) => functions[id]).filter((fn) => wildcardMatch(world.over, fn.name));
    if (!inside.length) errors.push(`closed-world check ${world.id} matches no function in the removed closure; delete it or fix its pattern`);
    for (const fn of inside) {
      if (!matches(world.allow, fn)) errors.push(`closed-world check ${world.id}: ${fn.name} is outside the reviewed set, reached ${chain(fn.id)}`);
    }
  }

  return {
    errors: [...new Set(errors)],
    summary: {
      functions: functions.length,
      patterns: patternMatches.map(({ pattern, functions: found }) => ({ pattern, matched: found.length })),
      removed: removed.size,
      closure: closure.size,
      auditedSites: Object.fromEntries(siteCounts),
      overlappingSites: Object.fromEntries(overlaps),
      auditShapes: Object.fromEntries([...auditShapes].map(([id, shapes]) => [id, Object.fromEntries(shapes)])),
    },
  };
}

export function capture(emscriptenTemp, output, runTool = spawnSync) {
  const finalize = fs.readdirSync(emscriptenTemp).find((file) => /^emcc-\d+-wasm-emscripten-finalize\.wasm$/.test(file));
  if (!finalize) throw new Error(`${emscriptenTemp} holds no emcc-*-wasm-emscripten-finalize.wasm; link with EMCC_DEBUG=1 EMCC_DEBUG_SAVE=1`);
  const wasmOpt = findBinaryenTool('wasm-opt');
  const result = runTool(wasmOpt, [
    path.join(emscriptenTemp, finalize),
    '--strip-target-features', '--post-emscripten', '-Os', '--low-memory-unused', '--zero-filled-memory',
    '--pass-arg=directize-initial-contents-immutable', '--no-stack-ir', '-g', '-o', output,
    '--mvp-features', '--enable-threads', '--enable-bulk-memory', '--enable-bulk-memory-opt',
    '--enable-call-indirect-overlong', '--enable-multivalue', '--enable-mutable-globals',
    '--enable-nontrapping-float-to-int', '--enable-reference-types', '--enable-sign-ext', '--enable-simd',
  ], { stdio: 'inherit' });
  if (result.status !== 0) throw new Error(`wasm-opt exited ${result.status}`);
}

async function main(argv) {
  const logAt = argv.indexOf('--link-log');
  const linkLogFile = logAt >= 0 ? argv[logAt + 1] : null;
  const rest = logAt >= 0 ? argv.filter((_, index) => index !== logAt && index !== logAt + 1) : argv;
  const flags = rest.filter((arg) => arg.startsWith('--'));
  const positional = rest.filter((arg) => !arg.startsWith('--'));
  const [command, input, patternsFile = DEFAULT_PATTERNS_FILE] = positional;
  if (command === 'capture' && input && positional[2]) {
    capture(input, positional[2]);
    return 0;
  }
  if (command !== 'verify' || !input) {
    console.error('usage: verify_asyncify_remove.mjs capture <emscripten_temp> <out.wasm>\n       verify_asyncify_remove.mjs verify <pre-asyncify.wasm|.wat> [patterns.cmake] --link-log <emcc-debug-link.log> [--shapes]');
    return 2;
  }
  const entries = parseRemovePatterns(fs.readFileSync(patternsFile, 'utf8'));
  let linkLog = null;
  if (linkLogFile) linkLog = parseLinkLog(fs.readFileSync(linkLogFile, 'utf8'));
  const { errors, summary } = analyze(await loadModule(input), entries, { ...DEFAULT_CONFIG, linkLog });
  if (!flags.includes('--shapes')) {
    delete summary.auditShapes;
    delete summary.overlappingSites;
  }
  console.log(JSON.stringify(summary, null, 2));
  for (const error of errors) console.error(`error: ${error}`);
  return errors.length ? 1 : 0;
}

if (import.meta.main) process.exitCode = await main(process.argv.slice(2));
