import assert from 'node:assert/strict';
import test from 'node:test';

import { readRepoText } from './bridge_js_source.mjs';

test('the API reference distinguishes projector load and external-reader errors', () => {
  const section = readRepoText('docs/api.md').split('### Native core aborts\n')[1].split('\n### ')[0];
  const paragraphs = section.split('\n\n').map((paragraph) => paragraph.replace(/\s+/g, ' '));
  const rejected = paragraphs.find((paragraph) => paragraph.includes('`Failed to load multimodal projector`'));
  const unreadable = paragraphs.find((paragraph) => paragraph.includes('`MODEL_READ_FAILED`'));

  assert.match(rejected, /llama\.cpp rejects a multimodal projector it has read/);
  assert.ok(unreadable, 'the projector external-reader error code must be documented');
  assert.match(unreadable, /external reader.*retry.*`ModelStagingError`.*`Failed to read the multimodal projector:`/);
  assert.doesNotMatch(unreadable, /Failed to load multimodal projector/);
});

test('the v0.1.97 changelog distinguishes projector load and external-reader errors', () => {
  const section = readRepoText('CHANGELOG.md').split('## v0.1.97 - 2026-12-04\n')[1].split('\n## ')[0];
  const entry = section.split('\n').find((line) => line.startsWith('- ') && line.includes('multimodal projector'));

  assert.match(entry, /llama\.cpp rejects.*`Failed to load multimodal projector`/);
  assert.match(entry, /external reader.*`MODEL_READ_FAILED`.*`Failed to read the multimodal projector:`/);
});
