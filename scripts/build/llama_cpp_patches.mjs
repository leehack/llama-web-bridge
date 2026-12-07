import { fileURLToPath } from 'node:url';

import { patchSeries, runCli } from './source_patches.mjs';

const series = patchSeries({
  patchDir: fileURLToPath(new URL('../../patches/llama.cpp/', import.meta.url)),
  repository: 'ggml-org/llama.cpp',
});

export const { applySeries, loadSeries, verifyMarkers, verifyReleaseLinks } = series;

if (import.meta.main) runCli(series, process.argv.slice(2));
