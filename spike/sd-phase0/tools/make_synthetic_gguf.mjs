#!/usr/bin/env node
// Writes a GGUF v3 file with three small F32 tensors and no metadata, enough
// to show a reader that takes the 64-bit tensor offset as 32 bits.
//   make_synthetic_gguf.mjs <out.gguf>
import fs from 'node:fs';

const tensors = [
  { name: 'first.weight', dims: [4] },
  { name: 'second.weight', dims: [8, 2] },
  { name: 'third.weight', dims: [3] },
];
const parts = [];
const u32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32LE(v); parts.push(b); };
const u64 = (v) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v)); parts.push(b); };
const str = (s) => { u64(Buffer.byteLength(s)); parts.push(Buffer.from(s)); };

parts.push(Buffer.from('GGUF'));
u32(3);
u64(tensors.length);
u64(0);
let offset = 0;
for (const t of tensors) {
  str(t.name);
  u32(t.dims.length);
  for (const d of t.dims) u64(d);
  u32(0); // GGML_TYPE_F32
  u64(offset);
  t.offset = offset;
  offset += Math.ceil((t.dims.reduce((a, b) => a * b, 1) * 4) / 32) * 32;
}
let header = Buffer.concat(parts);
header = Buffer.concat([header, Buffer.alloc((32 - (header.length % 32)) % 32)]);
const data = Buffer.alloc(offset);
for (const t of tensors) {
  const n = t.dims.reduce((a, b) => a * b, 1);
  for (let i = 0; i < n; i += 1) data.writeFloatLE(i + 1, t.offset + i * 4);
}
fs.writeFileSync(process.argv[2], Buffer.concat([header, data]));
console.log(JSON.stringify(tensors.map(({ name, offset: o }) => ({ name, offset: o }))));
