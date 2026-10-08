// Loads the spike core, puts the model in the wasm filesystem and times
// load and generation. Runs on the page (direct) or in a worker.
export async function runSpike(params, post) {
  const log = (line) => post({ type: 'log', line });
  const stage = (name) => post({ type: 'stage', stage: name });
  const backend = params.backend ?? '';
  const threads = Number(params.threads ?? 4);
  const runs = Number(params.runs ?? 3);
  const storage = params.storage ?? 'memfs';
  const modelUrl = params.model ?? './model.gguf';
  const prompt = params.prompt ?? 'a red fox in autumn leaves';
  const timings = {};
  const t = () => performance.now();

  stage('module');
  let t0 = t();
  const { default: createModule } = await import(`./${params.core ?? 'sd_spike.js'}`);
  const logs = [];
  const core = await createModule({
    print: (line) => { logs.push(line); if (params.verbose === '1') log(line); },
    printErr: (line) => { logs.push(line); if (params.verbose === '1' || /error|abort|fail|warn/i.test(line)) log(line); },
  });
  timings.module_ms = t() - t0;
  const call = (name, ret, types, args) => core.ccall(name, ret, types, args, { async: true });

  stage('model');
  t0 = t();
  let modelPath = '/model.gguf';
  let modelBytes = 0;
  if (storage === 'memfs') {
    const response = await fetch(modelUrl);
    if (!response.ok) throw new Error(`model fetch failed: ${response.status}`);
    const bytes = new Uint8Array(await response.arrayBuffer());
    modelBytes = bytes.byteLength;
    timings.model_fetch_ms = t() - t0;
    const t1 = t();
    core.FS.writeFile(modelPath, bytes);
    timings.model_write_ms = t() - t1;
  } else if (storage === 'opfs') {
    // Download once into OPFS, then open it through the WASMFS OPFS backend.
    const root = await navigator.storage.getDirectory();
    const estimateBefore = await navigator.storage.estimate();
    const handle = await root.getFileHandle('model.gguf', { create: true });
    const existing = await handle.getFile();
    if (existing.size === 0) {
      const response = await fetch(modelUrl);
      if (!response.ok) throw new Error(`model fetch failed: ${response.status}`);
      const writable = await handle.createWritable();
      await response.body.pipeTo(writable);
    }
    modelBytes = (await handle.getFile()).size;
    timings.model_fetch_ms = t() - t0;
    const estimate = await navigator.storage.estimate();
    timings.opfs_quota = estimate.quota;
    timings.opfs_usage = estimate.usage;
    timings.opfs_usage_before = estimateBefore.usage;
    const t1 = t();
    const rc = await call('sdspike_mount_opfs', 'number', ['string'], ['/opfs']);
    if (rc !== 0) throw new Error(`OPFS mount failed: ${rc}`);
    timings.model_write_ms = t() - t1;
    modelPath = '/opfs/model.gguf';
  } else {
    throw new Error(`unknown storage ${storage}`);
  }
  timings.model_bytes = modelBytes;
  if (params.taesd === '1') {
    const bytes = new Uint8Array(await (await fetch('./taesd.safetensors')).arrayBuffer());
    if (storage === 'opfs') {
      const root = await navigator.storage.getDirectory();
      const handle = await root.getFileHandle('taesd.safetensors', { create: true });
      const writable = await handle.createWritable();
      await writable.write(bytes);
      await writable.close();
      core.ccall('sdspike_set_taesd_path', null, ['string'], ['/opfs/taesd.safetensors']);
    } else {
      core.FS.writeFile('/taesd.safetensors', bytes);
      core.ccall('sdspike_set_taesd_path', null, ['string'], ['/taesd.safetensors']);
    }
  }

  core.ccall('sdspike_set_verbose', null, ['number'], [params.verbose === '1' ? 1 : 0]);
  core.ccall('sdspike_set_conditioning_cache', null, ['number'], [Number(params.condCache ?? 0)]);
  core.ccall('sdspike_set_auto_fit', null, ['number'], [params.autoFit === '0' ? 0 : 1]);
  core.ccall('sdspike_set_group_norm_mode', null, ['number'], [Number(params.gnMode ?? 0)]);
  core.ccall('sdspike_sched_stats_enable', null, ['number'], [params.schedStats === '1' ? 1 : 0]);

  stage('load');
  t0 = t();
  const loadRc = await call('sdspike_load', 'number', ['string', 'string', 'number', 'number'],
    [modelPath, backend, threads, params.instrument === '1' ? 1 : 0]);
  timings.load_ms = t() - t0;
  if (loadRc !== 0) {
    throw new Error(`load failed rc=${loadRc}: ${core.ccall('sdspike_last_error', 'string', [], [])}\n${logs.slice(-40).join('\n')}`);
  }
  if (storage === 'memfs' && params.unlinkModel === '1') core.FS.unlink(modelPath);
  const heapAfterLoad = core.HEAPU8.buffer.byteLength;

  const results = [];
  for (let i = 0; i < runs; i += 1) {
    stage(`generate ${i}`);
    t0 = t();
    const rc = await call('sdspike_generate', 'number', ['string', 'number', 'number', 'number', 'number'],
      [prompt, 42, Number(params.steps ?? 1), Number(params.width ?? 512), Number(params.height ?? 512)]);
    const total = t() - t0;
    if (rc !== 0) {
      throw new Error(`generate failed rc=${rc}: ${core.ccall('sdspike_last_error', 'string', [], [])}\n${logs.slice(-40).join('\n')}`);
    }
    results.push({ total_ms: total, stats: JSON.parse(core.ccall('sdspike_stats_json', 'string', [], [])) });
    log(`run ${i}: ${total.toFixed(1)} ms`);
  }

  const width = core.ccall('sdspike_image_width', 'number', [], []);
  const height = core.ccall('sdspike_image_height', 'number', [], []);
  const channels = core.ccall('sdspike_image_channels', 'number', [], []);
  const pointer = Number(core.ccall('sdspike_image_data', 'number', [], []));
  const rgb = new Uint8Array(core.HEAPU8.subarray(pointer, pointer + width * height * channels));
  const memoryLines = logs.filter((line) => /buffer size|params backend buffers|total params memory|Version:|using device|Adapter|webgpu/i.test(line));
  return {
    timings, runs: results, width, height, channels, rgb,
    heap_after_load_bytes: heapAfterLoad, heap_final_bytes: core.HEAPU8.buffer.byteLength,
    systemInfo: core.ccall('sdspike_system_info', 'string', [], []),
    memoryLines: memoryLines.slice(0, 80), logTail: logs.slice(-30),
  };
}
