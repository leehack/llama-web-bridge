// Loads the harness core, stages the model and times load and generation.
// Runs in a dedicated worker (the only place OPFS sync access handles exist).
const MiB = 1024 * 1024;

async function opfsFile(name, url) {
  const root = await navigator.storage.getDirectory();
  const handle = await root.getFileHandle(name, { create: true });
  if ((await handle.getFile()).size === 0) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`fetch ${url} failed: ${response.status}`);
    await response.body.pipeTo(await handle.createWritable());
  }
  return handle;
}

// The bridge's opfsModelReader (js/src/internal/external_model_reader.ts),
// with an optional read-ahead window for reads smaller than the window.
function opfsReader(sync, size, readAhead, counters) {
  let bounce = null;
  let window = null;
  let windowStart = 0;
  let windowLength = 0;
  return {
    mode: 0,
    size,
    signal: null,
    read(offset, length, copy) {
      counters.calls += 1;
      if (readAhead > 0 && length < readAhead) {
        const from = offset - windowStart;
        if (from >= 0 && from + length <= windowLength) {
          copy(window.subarray(from, from + length));
          return;
        }
        window ??= new Uint8Array(readAhead);
        windowLength = Math.min(readAhead, size - offset);
        windowStart = offset;
        if (sync.read(window.subarray(0, windowLength), { at: offset }) !== windowLength) throw new Error('OPFS short read');
        counters.fills += 1;
        copy(window.subarray(0, length));
        return;
      }
      bounce ??= new Uint8Array(Math.min(size, 16 * MiB));
      const chunk = bounce.subarray(0, length);
      if (sync.read(chunk, { at: offset }) !== length) throw new Error('OPFS short read');
      counters.fills += 1;
      copy(chunk);
    },
    close() { sync.close(); },
  };
}

export async function run(params, post) {
  const log = (line) => post({ type: 'log', line });
  const stage = (name) => post({ type: 'stage', stage: name });
  const t = () => performance.now();
  const timings = {};
  const storage = params.storage ?? 'memfs';

  stage('module');
  let t0 = t();
  const { default: createModule } = await import(`./${params.core ?? 'sd_phase0.js'}`);
  const logs = [];
  const core = await createModule({
    print: (line) => { logs.push(line); if (params.verbose === '1') log(line); },
    printErr: (line) => { logs.push(line); if (params.verbose === '1' || /error|abort|fail|warn/i.test(line)) log(line); },
  });
  timings.module_ms = t() - t0;
  const call = (name, ret, types, args) => core.ccall(name, ret, types, args, { async: true });
  const systemInfo = await call('w969_system_info', 'string', [], []);

  if (params.mode === 'probe') {
    core.FS.writeFile('/probe.gguf', new Uint8Array(await (await fetch('./model.gguf')).arrayBuffer()));
    const result = JSON.parse(await call('w969_gguf_probe', 'string', ['string'], ['/probe.gguf']));
    return { systemInfo, probe: result, logTail: logs.slice(-30) };
  }

  stage('stage-model');
  t0 = t();
  const counters = { calls: 0, fills: 0 };
  const staged = {};
  const stageFile = async (name, url) => {
    if (storage === 'memfs') {
      const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
      core.FS.writeFile(`/${name}`, bytes);
      return `/${name}`;
    }
    const handle = await opfsFile(name, url);
    if (storage === 'wasmfs-opfs') {
      if (!staged.wasmfsMounted) {
        const rc = await call('w969_mount_wasmfs_opfs', 'number', ['string'], ['/opfs']);
        if (rc !== 0) throw new Error(`OPFS mount failed: ${rc}`);
        staged.wasmfsMounted = true;
      }
      return `/opfs/${name}`;
    }
    if (storage === 'bridge-opfs') {
      if (!staged.mountId) {
        const rc = core.ccall('llamadart_webgpu_mount_js_model_fs', 'number', ['string'], ['/models']);
        if (rc !== 0) throw new Error(`JS model FS mount failed: ${rc}`);
        staged.mountId = core.ccall('llamadart_webgpu_js_model_fs_mount_id', 'number', ['string'], ['/models']);
      }
      const sync = await handle.createSyncAccessHandle({ mode: 'read-only' });
      const size = sync.getSize();
      const reader = opfsReader(sync, size, Number(params.readAhead ?? 0), counters);
      const path = `/models/${name}`;
      const fd = core.ccall('llamadart_webgpu_js_model_fs_open_external', 'number', ['string', 'number', 'number'], [path, size, 0]);
      if (fd <= 0) throw new Error(`open_external failed: ${fd}`);
      try {
        if (core.llamadartJsModelFsBindExternal(fd, staged.mountId, reader) !== 0) throw new Error('bind failed');
      } finally {
        core.ccall('llamadart_webgpu_js_model_fs_close_direct', null, ['number'], [fd]);
      }
      return path;
    }
    throw new Error(`unknown storage ${storage}`);
  };
  const modelPath = await stageFile(params.modelName ?? 'model.gguf', './model.gguf');
  if (params.taesd === '1') {
    core.ccall('w969_set_taesd_path', null, ['string'], [await stageFile('taesd.safetensors', './taesd.safetensors')]);
  }
  timings.stage_ms = t() - t0;

  core.ccall('w969_set_verbose', null, ['number'], [params.verbose === '1' ? 1 : 0]);
  core.ccall('w969_set_conditioning_cache', null, ['number'], [Number(params.condCache ?? 0)]);
  core.ccall('w969_set_auto_fit', null, ['number'], [params.autoFit === '0' ? 0 : 1]);

  stage('load');
  t0 = t();
  const loadRc = await call('w969_load', 'number', ['string', 'string', 'number'],
    [modelPath, params.backend ?? '', Number(params.threads ?? 1)]);
  timings.load_ms = t() - t0;
  timings.reader = { ...counters };
  if (loadRc !== 0) {
    throw new Error(`load failed rc=${loadRc}: ${core.ccall('w969_last_error', 'string', [], [])}\n${logs.slice(-40).join('\n')}`);
  }
  const loadStats = JSON.parse(core.ccall('w969_stats_json', 'string', [], []));
  const heapAfterLoad = core.HEAPU8.buffer.byteLength;

  const runs = [];
  for (let i = 0; i < Number(params.runs ?? 3); i += 1) {
    stage(`generate ${i}`);
    t0 = t();
    const rc = await call('w969_generate', 'number', ['string', 'number', 'number', 'number', 'number'],
      [params.prompt ?? 'a red fox in autumn leaves', Number(params.seed ?? 42), Number(params.steps ?? 1),
        Number(params.size ?? 512), Number(params.size ?? 512)]);
    const total = t() - t0;
    if (rc !== 0) {
      throw new Error(`generate failed rc=${rc}: ${core.ccall('w969_last_error', 'string', [], [])}\n${logs.slice(-40).join('\n')}`);
    }
    runs.push({ total_ms: total, stats: JSON.parse(core.ccall('w969_stats_json', 'string', [], [])) });
    log(`run ${i}: ${total.toFixed(1)} ms`);
  }

  const width = core.ccall('w969_image_width', 'number', [], []);
  const height = core.ccall('w969_image_height', 'number', [], []);
  const channels = core.ccall('w969_image_channels', 'number', [], []);
  const pointer = Number(core.ccall('w969_image_data', 'number', [], []));
  const rgb = new Uint8Array(core.HEAPU8.subarray(pointer, pointer + width * height * channels));
  const gpuLines = logs.filter((line) => /buffer size|params backend|total params|Version|using device|backend|webgpu|fit/i.test(line));
  return {
    timings, loadStats, runs, width, height, channels, rgb,
    heap_after_load_bytes: heapAfterLoad, heap_final_bytes: core.HEAPU8.buffer.byteLength,
    systemInfo, gpuLines: gpuLines.slice(0, 80), logTail: logs.slice(-40),
  };
}
