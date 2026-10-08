#!/usr/bin/env node
// Serves a spike build with the bridge smoke server (COOP/COEP), runs it in
// headless Chromium with the bridge's WebGPU launch flags and saves the result.
//
//   node run_browser.mjs --build <dir with sd_spike.js> --model <gguf> --out <dir> --name <label> [key=value ...]
// key=value pairs become the page's query string (backend, threads, runs, ...).
import { execFileSync } from 'node:child_process';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { serveIsolated, stageFile, webGpuLaunchArgs } from '../../../scripts/smoke/support.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const options = { timeout: 900 };
const query = {};
for (let i = 0; i < args.length; i += 1) {
  if (args[i].startsWith('--')) { options[args[i].slice(2)] = args[i + 1]; i += 1; }
  else { const [key, ...rest] = args[i].split('='); query[key] = rest.join('='); }
}
for (const key of ['build', 'model', 'out', 'name']) {
  if (!options[key]) { console.error(`missing --${key}`); process.exit(64); }
}

function chromiumProcesses() {
  // pid -> { rssKb, command } for every Chromium process on the machine.
  const found = new Map();
  try {
    const lines = execFileSync('ps', ['-axo', 'pid=,rss=,command='], { encoding: 'utf8', maxBuffer: 1 << 26 }).split('\n');
    for (const line of lines) {
      const match = /^\s*(\d+)\s+(\d+)\s+(.*)$/.exec(line);
      if (match && /headless_shell|Chromium|Chrome for Testing/.test(match[3])) found.set(Number(match[1]), { rssKb: Number(match[2]), command: match[3] });
    }
  } catch { /* best effort */ }
  return found;
}

const webRoot = await fsp.mkdtemp(path.join(os.tmpdir(), 'sdspike-web-'));
let server;
let browser;
try {
  for (const file of await fsp.readdir(options.build)) {
    if (/^sd_spike\.(js|wasm)$/.test(file) || file.endsWith('.worker.js') || file.endsWith('.worker.mjs')) {
      await fsp.copyFile(path.join(options.build, file), path.join(webRoot, file));
    }
  }
  for (const file of ['index.html', 'worker.js', 'spike_runner.js']) {
    await fsp.copyFile(path.join(here, file), path.join(webRoot, file));
  }
  await stageFile(path.resolve(options.model), path.join(webRoot, 'model.gguf'));
  if (options.taesd) await stageFile(path.resolve(options.taesd), path.join(webRoot, 'taesd.safetensors'));
  const wasmBytes = (await fsp.stat(path.join(webRoot, 'sd_spike.wasm'))).size;

  server = await serveIsolated(webRoot);
  const { chromium } = await import('playwright');
  const launchArgs = webGpuLaunchArgs();
  if (options.features) launchArgs.push(`--enable-features=${options.features}`);
  if (options.flags) launchArgs.push(...options.flags.split(' '));
  const preexisting = new Set(chromiumProcesses().keys());
  browser = await chromium.launch({ args: launchArgs, headless: options.headed !== '1' });
  const page = await browser.newPage();
  const consoleLines = [];
  page.on('console', (message) => {
    const line = `${message.type()}: ${message.text()}`;
    consoleLines.push(line);
    if (options.echo === '1' || /stage:|run \d|failed|error|abort/i.test(line)) process.stderr.write(`${line}\n`);
  });
  page.on('pageerror', (error) => { consoleLines.push(`pageerror: ${error.message}`); process.stderr.write(`pageerror: ${error.message}\n`); });
  page.on('crash', () => { consoleLines.push('page crashed'); process.stderr.write('page crashed\n'); });

  const search = new URLSearchParams(query).toString();
  const started = performance.now();
  await page.goto(`${server.url}?${search}`, { waitUntil: 'load' });
  let peakGpuRssKb = 0;
  let peakRendererRssKb = 0;
  let payload = null;
  const deadline = performance.now() + Number(options.timeout) * 1000;
  while (performance.now() < deadline) {
    payload = await page.evaluate(() => window.__smokeResult || null).catch(() => null);
    for (const [pid, info] of options['sample-rss'] === '1' ? chromiumProcesses() : []) {
      if (preexisting.has(pid)) continue;
      if (info.command.includes('--type=gpu-process')) peakGpuRssKb = Math.max(peakGpuRssKb, info.rssKb);
      if (info.command.includes('--type=renderer')) peakRendererRssKb = Math.max(peakRendererRssKb, info.rssKb);
    }
    if (payload && Object.hasOwn(payload, 'ok')) break;
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  if (!payload) payload = { ok: false, error: 'timeout', stage: await page.evaluate(() => window.__smokeStage).catch(() => null) };
  payload.wall_ms = performance.now() - started;
  payload.wasm_bytes = wasmBytes;
  payload.peak_gpu_process_rss_kb = peakGpuRssKb;
  payload.peak_renderer_rss_kb = peakRendererRssKb;
  payload.browserVersion = browser.version();
  payload.launchArgs = launchArgs;
  payload.query = query;

  await fsp.mkdir(options.out, { recursive: true });
  if (payload.ok) {
    const rgb = Buffer.from(await page.evaluate(() => Array.from(window.__rgb ?? [])));
    const header = Buffer.from(`P6\n${payload.width} ${payload.height}\n255\n`);
    const pixels = Buffer.alloc(payload.width * payload.height * 3);
    for (let i = 0; i < payload.width * payload.height; i += 1) rgb.copy(pixels, i * 3, i * payload.channels, i * payload.channels + 3);
    await fsp.writeFile(path.join(options.out, `${options.name}.ppm`), Buffer.concat([header, pixels]));
  }
  await fsp.writeFile(path.join(options.out, `${options.name}.json`), `${JSON.stringify(payload, null, 1)}\n`);
  await fsp.writeFile(path.join(options.out, `${options.name}.console.log`), `${consoleLines.join('\n')}\n`);
  if (!payload.ok) {
    console.error(`FAILED: ${payload.error}`);
    process.exitCode = 1;
  } else {
    console.log(JSON.stringify({
      name: options.name, load_ms: payload.timings.load_ms, runs: payload.runs.map((run) => Math.round(run.total_ms)),
      heap_mb: Math.round(payload.heap_final_bytes / 1048576), gpu_rss_mb: Math.round(peakGpuRssKb / 1024), renderer_rss_mb: Math.round(peakRendererRssKb / 1024),
    }));
  }
} finally {
  await browser?.close().catch(() => {});
  await server?.close?.();
  await fsp.rm(webRoot, { recursive: true, force: true });
}
