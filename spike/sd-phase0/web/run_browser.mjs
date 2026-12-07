#!/usr/bin/env node
// Serves a harness build with the bridge smoke server (COOP/COEP), runs it in
// headless Chromium with the bridge's WebGPU flags in a private profile, and
// saves the result, image and console.
//
//   node run_browser.mjs --build <dir> --model <file> --out <dir> --name <label>
//        [--taesd <file>] [--profile <user-data-dir>] [--timeout <s>] [key=value ...]
// key=value pairs become the page query (storage, backend, threads, runs, steps, ...).
import { execFileSync } from 'node:child_process';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

import { serveIsolated, stageFile, webGpuLaunchArgs } from '../../../scripts/smoke/support.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(path.join(here, '../../../package.json'));
const { chromium } = require('playwright');

const args = process.argv.slice(2);
const options = { timeout: 900 };
const query = {};
for (let i = 0; i < args.length; i += 1) {
  if (args[i].startsWith('--')) { options[args[i].slice(2)] = args[i + 1]; i += 1; } else {
    const [key, ...rest] = args[i].split('=');
    query[key] = rest.join('=');
  }
}
for (const key of ['build', 'model', 'out', 'name']) {
  if (!options[key]) { console.error(`missing --${key}`); process.exit(64); }
}
query.modelName ??= path.basename(options.model);

// pid -> { ppid, rssKb, command } for every process.
function processes() {
  const found = new Map();
  const lines = execFileSync('ps', ['-axo', 'pid=,ppid=,rss=,command='], { encoding: 'utf8', maxBuffer: 1 << 26 }).split('\n');
  for (const line of lines) {
    const match = /^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.*)$/.exec(line);
    if (match) found.set(Number(match[1]), { ppid: Number(match[2]), rssKb: Number(match[3]), command: match[4] });
  }
  return found;
}

// Only this run's browser: the process started with our profile and its descendants.
function profileProcessTree(profile) {
  const all = processes();
  const tree = new Map();
  for (const [pid, info] of all) {
    if (info.command.includes(`--user-data-dir=${profile}`) && !info.command.includes('--type=')) tree.set(pid, info);
  }
  let grew = true;
  while (grew) {
    grew = false;
    for (const [pid, info] of all) {
      if (!tree.has(pid) && tree.has(info.ppid)) { tree.set(pid, info); grew = true; }
    }
  }
  return tree;
}

const webRoot = await fsp.mkdtemp(path.join(os.tmpdir(), 'w969-web-'));
const profile = options.profile ?? await fsp.mkdtemp(path.join(os.tmpdir(), 'w969-profile-'));
let server;
let context;
try {
  for (const file of await fsp.readdir(options.build)) {
    if (/^sd_phase0\.(js|wasm)$/.test(file)) await fsp.copyFile(path.join(options.build, file), path.join(webRoot, file));
  }
  for (const file of ['index.html', 'worker.js', 'runner.js']) await fsp.copyFile(path.join(here, file), path.join(webRoot, file));
  await stageFile(path.resolve(options.model), path.join(webRoot, 'model.gguf'));
  if (options.taesd) await stageFile(path.resolve(options.taesd), path.join(webRoot, 'taesd.safetensors'));
  const wasmBytes = (await fsp.stat(path.join(webRoot, 'sd_phase0.wasm'))).size;

  server = await serveIsolated(webRoot);
  const launchArgs = webGpuLaunchArgs();
  context = await chromium.launchPersistentContext(profile, { args: launchArgs, headless: options.headed !== '1' });
  const page = context.pages()[0] ?? await context.newPage();
  const consoleLines = [];
  page.on('console', (message) => {
    const line = `${message.type()}: ${message.text()}`;
    consoleLines.push(line);
    if (options.echo === '1' || /stage:|run \d|failed|error|abort/i.test(line)) process.stderr.write(`${line}\n`);
  });
  page.on('pageerror', (error) => { consoleLines.push(`pageerror: ${error.message}`); process.stderr.write(`pageerror: ${error.message}\n`); });
  page.on('crash', () => { consoleLines.push('page crashed'); process.stderr.write('page crashed\n'); });

  const started = performance.now();
  await page.goto(`${server.url}?${new URLSearchParams(query)}`, { waitUntil: 'load' });
  const peak = { gpuKb: 0, rendererKb: 0, totalKb: 0 };
  let payload = null;
  const deadline = performance.now() + Number(options.timeout) * 1000;
  while (performance.now() < deadline) {
    payload = await page.evaluate(() => window.__result || null).catch(() => null);
    let total = 0;
    for (const info of profileProcessTree(profile).values()) {
      total += info.rssKb;
      if (info.command.includes('--type=gpu-process')) peak.gpuKb = Math.max(peak.gpuKb, info.rssKb);
      if (info.command.includes('--type=renderer')) peak.rendererKb = Math.max(peak.rendererKb, info.rssKb);
    }
    peak.totalKb = Math.max(peak.totalKb, total);
    if (payload && Object.hasOwn(payload, 'ok')) break;
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  if (!payload) payload = { ok: false, error: 'timeout', stage: await page.evaluate(() => window.__stage).catch(() => null) };
  Object.assign(payload, {
    wall_ms: performance.now() - started, wasm_bytes: wasmBytes,
    peak_gpu_process_rss_mb: Math.round(peak.gpuKb / 1024), peak_renderer_rss_mb: Math.round(peak.rendererKb / 1024),
    peak_browser_rss_mb: Math.round(peak.totalKb / 1024),
    browserVersion: context.browser()?.version() ?? null, launchArgs, query,
  });

  await fsp.mkdir(options.out, { recursive: true });
  if (payload.ok && payload.width) {
    const rgb = Buffer.from(await page.evaluate(() => Array.from(window.__rgb ?? [])));
    const pixels = Buffer.alloc(payload.width * payload.height * 3);
    for (let i = 0; i < payload.width * payload.height; i += 1) rgb.copy(pixels, i * 3, i * payload.channels, i * payload.channels + 3);
    await fsp.writeFile(path.join(options.out, `${options.name}.ppm`),
      Buffer.concat([Buffer.from(`P6\n${payload.width} ${payload.height}\n255\n`), pixels]));
  }
  await fsp.writeFile(path.join(options.out, `${options.name}.json`), `${JSON.stringify(payload, null, 1)}\n`);
  await fsp.writeFile(path.join(options.out, `${options.name}.console.log`), `${consoleLines.join('\n')}\n`);
  if (!payload.ok) {
    console.error(`FAILED ${options.name}: ${String(payload.error).split('\n').slice(0, 6).join(' | ')}`);
    process.exitCode = 1;
  } else {
    console.log(JSON.stringify({
      name: options.name, stage_ms: Math.round(payload.timings?.stage_ms ?? 0), load_ms: Math.round(payload.timings?.load_ms ?? 0),
      runs: payload.runs?.map((r) => Math.round(r.total_ms)), heap_mb: Math.round((payload.heap_final_bytes ?? 0) / 1048576),
      gpu_rss_mb: payload.peak_gpu_process_rss_mb, browser_rss_mb: payload.peak_browser_rss_mb, probe: payload.probe,
    }));
  }
} finally {
  await context?.close().catch(() => {});
  await server?.close?.();
  await fsp.rm(webRoot, { recursive: true, force: true });
  if (!options.profile) await fsp.rm(profile, { recursive: true, force: true });
}
