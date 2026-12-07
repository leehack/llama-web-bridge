#!/usr/bin/env node
// PSNR / mean absolute error of PPM images against a reference; writes a PNG
// next to each input.   compare.mjs <reference.ppm> <image.ppm>...
import fs from 'node:fs';
import zlib from 'node:zlib';

function readPpm(file) {
  const data = fs.readFileSync(file);
  const header = [];
  let pos = 0;
  while (header.length < 4) {
    while (/\s/.test(String.fromCharCode(data[pos]))) pos += 1;
    let token = '';
    while (!/\s/.test(String.fromCharCode(data[pos]))) token += String.fromCharCode(data[pos++]);
    header.push(token);
  }
  if (header[0] !== 'P6') throw new Error(`${file}: not P6`);
  const [width, height] = [Number(header[1]), Number(header[2])];
  return { width, height, pixels: data.subarray(pos + 1, pos + 1 + width * height * 3) };
}

const crcTable = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
function crc32(buffer) {
  let c = 0xffffffff;
  for (const byte of buffer) c = crcTable[(c ^ byte) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function chunk(kind, payload) {
  const length = Buffer.alloc(4);
  length.writeUInt32BE(payload.length);
  const body = Buffer.concat([Buffer.from(kind), payload]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body));
  return Buffer.concat([length, body, crc]);
}
function writePng(file, { width, height, pixels }) {
  const raw = Buffer.alloc(height * (width * 3 + 1));
  for (let y = 0; y < height; y += 1) pixels.copy(raw, y * (width * 3 + 1) + 1, y * width * 3, (y + 1) * width * 3);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr.set([8, 2, 0, 0, 0], 8);
  fs.writeFileSync(file, Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0)),
  ]));
}

export function compare(referenceFile, imageFile) {
  const reference = readPpm(referenceFile);
  const image = readPpm(imageFile);
  if (image.width !== reference.width || image.height !== reference.height) throw new Error('size mismatch');
  let squared = 0;
  let absolute = 0;
  let max = 0;
  for (let i = 0; i < reference.pixels.length; i += 1) {
    const d = image.pixels[i] - reference.pixels[i];
    squared += d * d;
    absolute += Math.abs(d);
    max = Math.max(max, Math.abs(d));
  }
  const n = reference.pixels.length;
  const mse = squared / n;
  let sum = 0;
  for (const value of image.pixels) sum += value;
  return {
    image: imageFile.split('/').pop(),
    psnr_db: mse === 0 ? Infinity : Number((10 * Math.log10((255 * 255) / mse)).toFixed(2)),
    mae: Number((absolute / n).toFixed(3)),
    max_abs: max,
    mean_value: Number((sum / n).toFixed(2)),
    identical: mse === 0,
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const [referenceFile, ...images] = process.argv.slice(2);
  writePng(referenceFile.replace(/\.ppm$/, '.png'), readPpm(referenceFile));
  for (const file of images) {
    writePng(file.replace(/\.ppm$/, '.png'), readPpm(file));
    console.log(JSON.stringify(compare(referenceFile, file)));
  }
}
