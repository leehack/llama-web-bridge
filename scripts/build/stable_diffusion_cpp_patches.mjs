import { fileURLToPath } from 'node:url';

import { patchSeries, runCli } from './source_patches.mjs';

const series = patchSeries({
  patchDir: fileURLToPath(new URL('../../patches/stable-diffusion.cpp/', import.meta.url)),
  repository: 'leejet/stable-diffusion.cpp',
  headers: true,
  webgpuShaderRepository: 'leejet/ggml',
});

export const { applySeries, loadSeries, verifyMarkers, verifyReleaseLinks } = series;

if (import.meta.main) runCli(series, process.argv.slice(2));
