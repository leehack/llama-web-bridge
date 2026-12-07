// Reads stable_diffusion_cpp.version: the stable-diffusion.cpp commit the
// stable-diffusion-native release names, so web and native build one upstream.
//
//   node scripts/build/stable_diffusion_cpp_pin.mjs print KEY
//   node scripts/build/stable_diffusion_cpp_pin.mjs clone DIR
//   node scripts/build/stable_diffusion_cpp_pin.mjs verify DIR
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

export const PIN_FILE = fileURLToPath(new URL('../../stable_diffusion_cpp.version', import.meta.url));
export const UPSTREAM_URL = 'https://github.com/leejet/stable-diffusion.cpp.git';

const formats = {
  stable_diffusion_native_tag: /^v\d+\.\d+\.\d+(?:-\d+)?$/,
  upstream_tag: /^master-\d+-[0-9a-f]{7}$/,
  upstream_commit: /^[0-9a-f]{40}$/,
  ggml_commit: /^[0-9a-f]{40}$/,
};

export function parsePin(text) {
  const lines = text.replace(/\n$/, '').split('\n');
  const pin = {};
  for (const line of lines) {
    const match = /^([a-z_]+)=(\S+)$/.exec(line);
    if (!match || !Object.hasOwn(formats, match[1]) || Object.hasOwn(pin, match[1])
        || !formats[match[1]].test(match[2])) {
      throw new Error(`stable_diffusion_cpp.version: invalid line ${JSON.stringify(line)}`);
    }
    pin[match[1]] = match[2];
  }
  const missing = Object.keys(formats).filter((key) => !Object.hasOwn(pin, key));
  if (missing.length > 0) throw new Error(`stable_diffusion_cpp.version: missing ${missing.join(', ')}`);
  if (!pin.upstream_commit.startsWith(pin.upstream_tag.slice(-7))) {
    throw new Error('stable_diffusion_cpp.version: upstream_tag does not name upstream_commit');
  }
  return pin;
}

export const readPin = (file = PIN_FILE) => parsePin(readFileSync(file, 'utf8'));

const git = (args) => execFileSync('git', args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] }).trim();

export function verifyCheckout(dir, pin = readPin()) {
  const head = git(['-C', dir, 'rev-parse', 'HEAD']);
  if (head !== pin.upstream_commit) {
    throw new Error(`${dir}: stable-diffusion.cpp is at ${head}, expected ${pin.upstream_commit} (${pin.upstream_tag})`);
  }
  const ggml = git(['-C', `${dir}/ggml`, 'rev-parse', 'HEAD']);
  if (ggml !== pin.ggml_commit) {
    throw new Error(`${dir}/ggml: bundled ggml is at ${ggml}, expected ${pin.ggml_commit}`);
  }
}

export function cloneCheckout(dir, pin = readPin()) {
  git(['clone', '--depth', '1', '--branch', pin.upstream_tag, UPSTREAM_URL, dir]);
  git(['-C', dir, 'submodule', 'update', '--init', '--depth', '1', 'ggml']);
  verifyCheckout(dir, pin);
}

function main([action, value, ...rest]) {
  if (rest.length > 0 || !value) throw new Error('expected print KEY, clone DIR or verify DIR');
  const pin = readPin();
  if (action === 'print' && Object.hasOwn(pin, value)) {
    console.log(pin[value]);
  } else if (action === 'clone') {
    cloneCheckout(value, pin);
  } else if (action === 'verify') {
    verifyCheckout(value, pin);
  } else {
    throw new Error('expected print KEY, clone DIR or verify DIR');
  }
}

if (import.meta.main) {
  try {
    main(process.argv.slice(2));
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
