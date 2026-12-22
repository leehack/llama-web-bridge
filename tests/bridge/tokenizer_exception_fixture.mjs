import { tokenizerMetadataFixture } from '../../scripts/smoke/state_persistence.mjs';

function integer(value, size) {
  const bytes = Buffer.alloc(size);
  if (size === 8) bytes.writeBigUInt64LE(BigInt(value));
  else bytes.writeUInt32LE(value);
  return bytes;
}

function string(value) {
  const bytes = Buffer.from(value, 'utf8');
  return Buffer.concat([integer(bytes.length, 8), bytes]);
}

function array(type, values) {
  return Buffer.concat([integer(type, 4), integer(values.length, 8), ...values]);
}

function padded(bytes) {
  return Buffer.concat([bytes, Buffer.alloc((32 - bytes.length % 32) % 32)]);
}

function fixture(tokens, types, tokenizerMetadata, arch = 'llama', architecture = {}, layers = {}) {
  const embd = architecture.embedding_length ?? 8;
  const feedForward = architecture.feed_forward_length ?? 16;
  const epsilon = Buffer.alloc(4);
  epsilon.writeFloatLE(1e-5);
  const metadata = [
    ['general.architecture', 8, string(arch)],
    [`${arch}.attention.layer_norm_rms_epsilon`, 6, epsilon],
    ['tokenizer.ggml.tokens', 9, array(8, tokens.map(string))],
    ['tokenizer.ggml.token_type', 9, array(5, types.map(type => integer(type, 4)))],
    ...tokenizerMetadata,
  ];
  for (const [key, value] of Object.entries({
    context_length: 64, embedding_length: embd, block_count: 1, feed_forward_length: feedForward,
    'attention.head_count': 1, 'attention.head_count_kv': 1, 'rope.dimension_count': 8,
    ...architecture,
  })) {
    metadata.push([`${arch}.${key}`, 4, integer(value, 4)]);
  }
  for (const [key, value] of Object.entries({
    'tokenizer.ggml.bos_token_id': 1,
    'tokenizer.ggml.eos_token_id': 2,
    'tokenizer.ggml.eot_token_id': 5,
    'tokenizer.ggml.padding_token_id': 0,
  })) {
    metadata.push([key, 4, integer(value, 4)]);
  }
  const attention = {
    'blk.0.attn_q.weight': [embd, embd], 'blk.0.attn_k.weight': [embd, embd],
    'blk.0.attn_v.weight': [embd, embd], 'blk.0.attn_output.weight': [embd, embd],
  };
  const tensors = {
    'token_embd.weight': [embd, tokens.length], 'output_norm.weight': [embd],
    'output.weight': [embd, tokens.length],
    'blk.0.attn_norm.weight': [embd], 'blk.0.ffn_norm.weight': [embd],
    'blk.0.ffn_gate.weight': [embd, feedForward], 'blk.0.ffn_down.weight': [feedForward, embd],
    'blk.0.ffn_up.weight': [embd, feedForward],
    ...(arch === 'llama' ? attention : layers),
  };
  const header = [Buffer.from('GGUF'), integer(3, 4), integer(Object.keys(tensors).length, 8),
    integer(metadata.length, 8)];
  for (const [key, type, value] of metadata) header.push(string(key), integer(type, 4), value);
  const weights = [];
  let offset = 0;
  for (const [name, dimensions] of Object.entries(tensors)) {
    header.push(string(name), integer(dimensions.length, 4),
      ...dimensions.map(size => integer(size, 8)), integer(0, 4), integer(offset, 8));
    const bytes = padded(Buffer.alloc(4 * dimensions.reduce((size, dim) => size * dim)));
    weights.push(bytes);
    offset += bytes.length;
  }
  return Buffer.concat([padded(Buffer.concat(header)), ...weights]);
}

export function byteBpeFixture() {
  return fixture(['<unk>', '<bos>', '<eos>', 'Ċ', 'a', '<eot>', 'c', '🙂'], [2, 3, 3, 1, 1, 3, 1, 1], [
    ['tokenizer.ggml.model', 8, string('gpt2')],
    ['tokenizer.ggml.pre', 8, string('gpt-2')],
    ['tokenizer.ggml.merges', 9, array(8, [])],
  ]);
}

export function ugmDryFixture() {
  // The standalone byte token overlaps the first byte of the breaker "é".
  return fixture(['<unk>', '<bos>', '<eos>', '▁', 'a', '<eot>', '�', '<0xC3>'], [2, 3, 3, 1, 1, 3, 1, 6], [
    ['tokenizer.ggml.model', 8, string('t5')],
    ['tokenizer.ggml.scores', 9, array(6, Array.from({ length: 8 }, () => Buffer.alloc(4)))],
  ]);
}

export function ungatedArwkvFixture() {
  const embd = 32;
  const rank = 2;
  const layers = { 'blk.0.time_mix_lerp_fused.weight': [embd, 1, 1, 5] };
  for (const tensor of ['w0', 'a0', 'v0', 'k_k', 'k_a', 'r_k']) {
    layers[`blk.0.time_mix_${tensor}.weight`] = [embd];
  }
  for (const tensor of ['w', 'a', 'v']) {
    layers[`blk.0.time_mix_${tensor}1.weight`] = [embd, rank];
    layers[`blk.0.time_mix_${tensor}2.weight`] = [rank, embd];
  }
  for (const tensor of ['key', 'value', 'receptance', 'output']) {
    layers[`blk.0.time_mix_${tensor}.weight`] = [embd, embd];
  }
  return fixture(['<unk>', '<bos>', '<eos>', '▁', 'a', '<eot>', 'c', '<0x0A>'], [2, 3, 3, 1, 1, 3, 1, 6], [
    ['tokenizer.ggml.model', 8, string('llama')],
  ], 'arwkv7', {
    embedding_length: embd, 'attention.head_count': 4, 'wkv.head_size': 8,
    'attention.decay_lora_rank': rank, 'attention.iclr_lora_rank': rank,
    'attention.value_residual_mix_lora_rank': rank, token_shift_count: 1,
  }, layers);
}

export function spmWithoutLinefeedFixture() {
  const fixture = tokenizerMetadataFixture();
  // The model has no literal newline token. Rename its only newline byte token.
  fixture.write('<0x1A>', fixture.indexOf('<0x0A>'), 'ascii');
  return fixture;
}
