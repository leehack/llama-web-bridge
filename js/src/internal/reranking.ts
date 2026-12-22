import type { RerankingCapabilities, RerankingErrorCode, RerankingInputSize } from '../llama_webgpu_bridge.d.ts';
import { createAbortError } from './abort.ts';
import { keepPublicName } from './public_name.ts';

export class RerankingError extends Error {
  declare code: RerankingErrorCode;
  declare index?: number;
  declare tokenCount?: number;
  declare maxInputTokens?: number;
  constructor(code: RerankingErrorCode, message: string, input?: RerankingInputSize) {
    super(message);
    this.name = 'RerankingError';
    this.code = code;
    if (input) Object.assign(this, input);
  }
}
keepPublicName(RerankingError, 'RerankingError');

export const noRerankingModel: RerankingCapabilities = {
  apiVersion: 1, supported: false, reason: 'NO_MODEL',
  classifierLabels: [], maxInputTokens: 0, maxParallelSequences: 0,
};

export type RerankingProgress = (progress: { completed: number; total: number }) => void;

export function missingRerankingModel() {
  return new RerankingError('RERANKING_CONTEXT_UNAVAILABLE', 'No model loaded. Load a reranker model first.');
}

export function missingRerankingCapability(version: string) {
  return new RerankingError('RERANKING_CAPABILITY_UNAVAILABLE',
    `Loaded bridge/assets version ${version} lacks reranking API version 1. Upgrade the loaded bridge assets.`);
}

export function rerankingCapabilitiesFrom(value: unknown, version: string): RerankingCapabilities {
  const caps = value as RerankingCapabilities | null;
  if (caps?.apiVersion !== 1 || typeof caps.supported !== 'boolean'
      || !Array.isArray(caps.classifierLabels) || !caps.classifierLabels.every(label => label === null || typeof label === 'string')
      || ![caps.maxInputTokens, caps.maxParallelSequences].every(n => Number.isSafeInteger(n) && n >= 0)
      || (caps.supported && (!caps.classifierLabels.length || !caps.maxInputTokens || !caps.maxParallelSequences))) {
    throw missingRerankingCapability(version);
  }
  return caps;
}

export function snapshotRerank(query: string, documents: string[]) {
  const copy = Array.isArray(documents) ? Array.from(documents) : null;
  if (typeof query !== 'string' || !copy || !copy.every(doc => typeof doc === 'string')) {
    throw new RerankingError('INVALID_RERANKING_INPUT', 'Reranking requires a query string and an array of document strings.');
  }
  return copy;
}

export function rerankingCoreError(rc: number, size?: RerankingInputSize) {
  if (rc === -37) return createAbortError('Reranking was cancelled.');
  const errors: Record<number, [RerankingErrorCode, string]> = {
    [-31]: ['INVALID_RERANKING_INPUT', 'Invalid reranking request.'],
    [-32]: ['RERANKING_UNSUPPORTED', 'Reranking requires a rank-pooled classifier model.'],
    [-33]: ['RERANKING_CONTEXT_UNAVAILABLE', 'The current model or context has an incompatible active operation or attachment.'],
    [-34]: ['RERANKING_CONTEXT_FAILED', 'Reranking context creation failed.'],
    [-35]: ['RERANKING_INPUT_TOO_LARGE', 'A complete reranking pair must fit the runtime token limit.'],
    [-38]: ['RERANKING_UNSUPPORTED', 'WebGPU reranking is disabled. Load the model on CPU.'],
    [-39]: ['RERANKING_CONTEXT_FAILED', 'Reranking context creation failed and the model was unloaded.'],
  };
  const [code, message] = errors[rc] || ['RERANKING_FAILED', 'Reranking execution failed.'];
  return new RerankingError(code, message, size);
}
