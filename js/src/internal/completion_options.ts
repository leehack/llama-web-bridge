// Completion sampling options that are rejected rather than clamped.

import type {
  CompletionCapabilities,
  GrammarTrigger,
  NgramCacheSource,
  SpeculativeDecodingStrategy,
  ThinkingBudgetOptions,
} from '../llama_webgpu_bridge.d.ts';
import { coreInputTooLargeError } from './core_guard.ts';
import { withoutNul } from './text.ts';

interface SamplingShape {
  typicalP: number;
  topNSigma: number;
  xtcProbability: number;
  xtcThreshold: number;
  dynatempRange: number;
  dynatempExponent: number;
}
type SamplingShapeInput = { [K in keyof SamplingShape]?: unknown } & { temp?: unknown };

interface SamplerControlsInput {
  mirostat?: unknown;
  mirostatTau?: unknown;
  mirostatEta?: unknown;
  dryMultiplier?: unknown;
  dryBase?: unknown;
  dryAllowedLength?: unknown;
  dryPenaltyLastN?: unknown;
  drySequenceBreakers?: unknown;
  logitBias?: unknown;
  penalty?: unknown;
}

interface SamplerControls {
  mirostat: number;
  mirostatTau: number;
  mirostatEta: number;
  dryMultiplier: number;
  dryBase: number;
  dryAllowedLength: number;
  dryPenaltyLastN: number;
  drySequenceBreakers: string[];
}

export interface CompletionSamplingOptions {
  shape: SamplingShape | null;
  controls: SamplerControls | null;
  logitBias: [number, number][];
  minP: number;
  presencePenalty: number;
  ignoreEos: boolean;
  topLogprobs: number | null;
  thinkingBudget: ResolvedThinkingBudget | null;
  penaltyPromptTokens: boolean;
  penaltyPromptTokensWithGrammar: boolean;
  speculative: ResolvedSpeculativeOptions | null;
  grammarOptions: ResolvedGrammarOptions | null;
}

export interface ResolvedThinkingBudget {
  maxTokens: number;
  startTag: string;
  endTag: string;
  forcedMessage: string;
  pauseGrammar: boolean;
  naturalEndTags?: string[];
  grammarReplayEndIndex?: number;
}

/**
 * A lazy grammar or a non-default grammar root, for the core's
 * set_next_grammar. Null when the grammar is strict and starts at `root`.
 */
export interface ResolvedGrammarOptions {
  root: string;
  lazy: boolean;
  triggers: { type: number; value: string; token: number }[];
}

// common_grammar_trigger_type in llama.cpp's common/common.h.
export const GRAMMAR_TRIGGER_TYPES: Readonly<Record<GrammarTrigger['type'], number>> = Object.freeze({
  token: 0,
  word: 1,
  pattern: 2,
  'pattern-full': 3,
});

/**
 * Speculative settings as the core takes them, resolved as native llamadart
 * resolves SpeculativeDecodingConfig. -1 or 0 leaves llama.cpp's default.
 */
export interface ResolvedSpeculativeOptions {
  strategies: SpeculativeDecodingStrategy[];
  draftTokenMax: number;
  draftTokenMin: number;
  minProbability: number;
  draftSplitProbability: number;
  ngramSizeN: number;
  ngramSizeM: number;
  ngramMinHits: number;
  ngramMatch: number;
  ngramTokenMin: number;
  ngramTokenMax: number;
  ngramCacheStatic: NgramCacheSource | null;
  ngramCacheDynamic: NgramCacheSource | null;
}

export const SPECULATIVE_DECODING_STRATEGIES: readonly SpeculativeDecodingStrategy[] = Object.freeze([
  'draft-simple',
  'draft-eagle3',
  'draft-mtp',
  'draft-dflash',
  'draft-dspark',
  'draft-dflash2',
  'ngram-simple',
  'ngram-map-k',
  'ngram-map-k4v',
  'ngram-mod',
  'ngram-cache',
]);

function speculativeFlags(isSupported: (strategy: SpeculativeDecodingStrategy) => boolean) {
  return Object.fromEntries(
    SPECULATIVE_DECODING_STRATEGIES.map((strategy) => [strategy, isSupported(strategy)]),
  ) as Record<SpeculativeDecodingStrategy, boolean>;
}

export const NO_COMPLETION_CAPABILITIES: Readonly<CompletionCapabilities> = Object.freeze({
  topLogprobs: false,
  presencePenalty: false,
  ignoreEos: false,
  minP: false,
  typicalP: false,
  topNSigma: false,
  xtc: false,
  dynatemp: false,
  mirostat: false,
  dry: false,
  logitBias: false,
  thinkingBudget: false,
  thinkingBudgetPauseGrammar: false,
  thinkingBudgetMultiEnd: false,
  penaltyPromptTokens: false,
  penaltyPromptTokensWithGrammar: false,
  lazyGrammar: false,
  speculativeDecoding: Object.freeze(speculativeFlags(() => false)),
  diffusionModel: null,
});

const MAX_NGRAM_SIZE = 0xffff;
const MAX_INT32 = 0x7fffffff;

const MAX_THINKING_BUDGET_TOKENS = 0x7fffffff;

function optionalNumber(value: unknown, name: string, isValid: (value: number) => boolean, range: string): number | null {
  if (value == null) {
    return null;
  }
  if (typeof value !== 'number' || !Number.isFinite(Math.fround(value)) || !isValid(value)) {
    throw new RangeError(`CompletionOptions.${name} must be a finite number${range}; got ${String(value)}.`);
  }
  return value;
}

function resolveSamplingShape(
  options: SamplingShapeInput | null | undefined,
  hasMask: boolean,
): SamplingShape | null {
  const shape = {
    typicalP: optionalNumber(options?.typicalP, 'typicalP',
      (v) => Math.fround(v) > 0 && Math.fround(v) <= 1, ' in (0, 1]') ?? 1,
    topNSigma: optionalNumber(options?.topNSigma, 'topNSigma',
      (v) => v === -1 || Math.fround(v) > 0, ' equal to -1 or greater than 0') ?? -1,
    xtcProbability: optionalNumber(options?.xtcProbability, 'xtcProbability',
      (v) => v === 0 || (Math.fround(v) > 0 && Math.fround(v) <= 1), ' from 0 to 1') ?? 0,
    xtcThreshold: optionalNumber(options?.xtcThreshold, 'xtcThreshold',
      (v) => Math.fround(v) > 0 && Math.fround(v) <= 0.5, ' in (0, 0.5]') ?? 0.1,
    dynatempRange: optionalNumber(options?.dynatempRange, 'dynatempRange',
      (v) => v === 0 || Math.fround(v) > 0, ' greater than or equal to 0') ?? 0,
    dynatempExponent: optionalNumber(options?.dynatempExponent, 'dynatempExponent',
      (v) => Math.fround(v) > 0, ' greater than 0') ?? 1,
  };
  if (shape.xtcProbability === 0 && shape.xtcThreshold !== 0.1) {
    throw new RangeError('CompletionOptions.xtcThreshold requires a positive xtcProbability.');
  }
  if (shape.dynatempRange === 0 && shape.dynatempExponent !== 1) {
    throw new RangeError('CompletionOptions.dynatempExponent requires a positive dynatempRange.');
  }
  if (shape.dynatempRange > 0) {
    const temp = Number.isFinite(options?.temp) ? Number(options?.temp) : 0.8;
    const minTemp = Math.fround(Math.fround(temp) - Math.fround(shape.dynatempRange));
    if (temp > 1e6 || minTemp < Math.fround(0.01)) {
      throw new RangeError('CompletionOptions.dynatempRange requires temp at most 1000000 and temp minus dynatempRange at least 0.01.');
    }
    if (hasMask) {
      throw new Error('CompletionOptions.dynatempRange cannot be combined with a nonempty grammar, thinkingBudget, ignoreEos, or a logitBias token ban.');
    }
  }
  return shape.typicalP !== 1 || shape.topNSigma !== -1 || shape.xtcProbability > 0 || shape.dynatempRange > 0
    ? shape : null;
}

function optionalInteger(value: unknown, name: string, min: number, max: number, fallback: number): number {
  return optionalNumber(value, name, (v) => Number.isInteger(v) && v >= min && v <= max,
    ` and an integer from ${min} to ${max}`) ?? fallback;
}

function resolveLogitBias(input: unknown): [number, number][] {
  if (input == null) return [];
  if (typeof input !== 'object' || (Object.getPrototypeOf(input) !== Object.prototype && Object.getPrototypeOf(input) !== null)) {
    throw new TypeError('CompletionOptions.logitBias must be a record of token IDs to biases.');
  }
  return Object.entries(input).map(([key, bias]) => {
    const token = Number(key);
    if (!Number.isInteger(token) || token < 0 || token > MAX_INT32 || String(token) !== key
        || typeof bias !== 'number' || (bias !== -Infinity && !(bias >= -10000 && bias <= 10000))) {
      throw new RangeError('CompletionOptions.logitBias needs nonnegative integer token IDs and values from -10000 to 10000 or negative infinity.');
    }
    return [token, bias];
  });
}

function dryBreakers(input: unknown): string[] {
  if (input == null) return ['\n', ':', '"', '*'];
  if (!Array.isArray(input)) {
    throw new TypeError('CompletionOptions.drySequenceBreakers must be an array of strings.');
  }
  const breakers = [...new Set(input)];
  const encoder = new TextEncoder();
  const decoder = new TextDecoder('utf-8', { ignoreBOM: true });
  if (breakers.length > 64 || breakers.some((breaker) => {
    if (typeof breaker !== 'string' || breaker.length === 0 || breaker.includes('\0')) return true;
    const bytes = encoder.encode(breaker);
    return bytes.length > 40 || decoder.decode(bytes) !== breaker;
  })) {
    throw new RangeError('CompletionOptions.drySequenceBreakers needs at most 64 distinct nonempty strings of at most 40 UTF-8 bytes without NUL.');
  }
  return breakers;
}

function resolveSamplerControls(
  options: (SamplerControlsInput & SamplingShapeInput) | null | undefined,
  shape: SamplingShape | null,
  logitBias: [number, number][],
): SamplerControls | null {
  const mirostat = optionalInteger(options?.mirostat, 'mirostat', 0, 2, 0);
  const mirostatTau = optionalNumber(options?.mirostatTau, 'mirostatTau',
    (v) => Math.fround(v) > 0, ' greater than 0') ?? 5;
  const mirostatEta = optionalNumber(options?.mirostatEta, 'mirostatEta',
    (v) => Math.fround(v) > 0, ' greater than 0') ?? 0.1;
  if (mirostat === 0 && (mirostatTau !== 5 || mirostatEta !== 0.1)) {
    throw new RangeError('CompletionOptions.mirostatTau and mirostatEta require mirostat 1 or 2.');
  }
  if (mirostat !== 0 && shape) {
    throw new RangeError('CompletionOptions.mirostat replaces typicalP, topNSigma, XTC, and dynatemp.');
  }
  const dryMultiplier = optionalNumber(options?.dryMultiplier, 'dryMultiplier',
    (v) => v === 0 || (Math.fround(v) > 0 && Math.fround(v) <= 100), ' from 0 to 100') ?? 0;
  if (mirostat !== 0 || dryMultiplier !== 0 || logitBias.length > 0) {
    const temp = optionalNumber(options?.temp, 'temp', (v) => v <= 0 || (v >= 1e-6 && v <= 1e6),
      ' either at most 0 or from 0.000001 to 1000000') ?? 0.8;
    if (mirostat !== 0 && temp <= 0) {
      throw new RangeError('CompletionOptions.mirostat requires positive temp.');
    }
  }
  if (mirostat === 0 && dryMultiplier === 0) return null;
  const dryBase = dryMultiplier === 0 ? 1.75 : optionalNumber(options?.dryBase, 'dryBase',
    (v) => Math.fround(v) >= 1 && Math.fround(v) <= 100, ' from 1 to 100') ?? 1.75;
  const dryPenaltyLastN = dryMultiplier === 0 ? 64 : optionalInteger(options?.dryPenaltyLastN, 'dryPenaltyLastN', 1, MAX_INT32, 64);
  const dryAllowedLength = dryMultiplier === 0 ? 2 : optionalInteger(options?.dryAllowedLength, 'dryAllowedLength', 0, dryPenaltyLastN - 1, 2);
  if (dryMultiplier !== 0 && dryAllowedLength >= dryPenaltyLastN) {
    throw new RangeError('CompletionOptions.dryAllowedLength must be smaller than dryPenaltyLastN.');
  }
  return {
    mirostat, mirostatTau, mirostatEta, dryMultiplier, dryBase, dryAllowedLength, dryPenaltyLastN,
    drySequenceBreakers: dryMultiplier === 0 ? [] : dryBreakers(options?.drySequenceBreakers),
  };
}

function tag(value: unknown, name: string): string {
  if (typeof value !== 'string' || value.trim().length === 0) {
    throw new TypeError(`CompletionOptions.thinkingBudget.${name} must be a non-empty string.`);
  }
  return withoutNul(value, `CompletionOptions.thinkingBudget.${name}`);
}

function thinkingBudget(value: unknown, hasMediaParts: boolean): ResolvedThinkingBudget | null {
  if (value == null) {
    return null;
  }
  if (typeof value !== 'object') {
    throw new TypeError('CompletionOptions.thinkingBudget must be an object.');
  }
  const budget = value as Record<string, unknown>;
  const maxTokens = budget.maxTokens;
  if (!Number.isInteger(maxTokens) || (maxTokens as number) < 0 || (maxTokens as number) > MAX_THINKING_BUDGET_TOKENS) {
    throw new RangeError(
      `CompletionOptions.thinkingBudget.maxTokens must be an integer from 0 to ${MAX_THINKING_BUDGET_TOKENS}; `
      + `got ${String(maxTokens)}.`,
    );
  }
  const startTag = tag(budget.startTag, 'startTag');
  const endTag = tag(budget.endTag, 'endTag');
  const forcedMessage = budget.forcedMessage ?? '';
  if (typeof forcedMessage !== 'string') {
    throw new TypeError('CompletionOptions.thinkingBudget.forcedMessage must be a string.');
  }
  withoutNul(forcedMessage, 'CompletionOptions.thinkingBudget.forcedMessage');
  const pauseGrammar = budget.pauseGrammar ?? true;
  if (typeof pauseGrammar !== 'boolean') {
    throw new TypeError(
      `CompletionOptions.thinkingBudget.pauseGrammar must be a boolean; got ${String(pauseGrammar)}.`,
    );
  }
  if (hasMediaParts) {
    throw new Error('CompletionOptions.thinkingBudget supports text-only prompts; remove the media parts.');
  }
  const resolved = { maxTokens: maxTokens as number, startTag, endTag, forcedMessage, pauseGrammar };
  const ends = budget.naturalEndTags;
  const replayIndex = budget.grammarReplayEndIndex;
  if (ends === undefined && replayIndex === undefined) {
    return resolved;
  }
  if (!Array.isArray(ends) || ends.length === 0) {
    throw new TypeError('CompletionOptions.thinkingBudget.naturalEndTags must be a non-empty array of strings.');
  }
  const naturalEndTags = Array.from(ends, (value, index) => tag(value, `naturalEndTags[${index}]`));
  const grammarReplayEndIndex = replayIndex === undefined ? -1 : replayIndex;
  if (typeof grammarReplayEndIndex !== 'number' || !Number.isInteger(grammarReplayEndIndex)
      || grammarReplayEndIndex < -1 || grammarReplayEndIndex >= naturalEndTags.length) {
    throw new RangeError('CompletionOptions.thinkingBudget.grammarReplayEndIndex must be -1 or an index into naturalEndTags.');
  }
  return { ...resolved, naturalEndTags, grammarReplayEndIndex };
}

function speculativeInteger(
  config: Record<string, unknown>,
  name: string,
  min: number,
  max: number,
): number | null {
  const value = config[name];
  if (value == null) {
    return null;
  }
  if (!Number.isInteger(value) || (value as number) < min || (value as number) > max) {
    throw new RangeError(
      `CompletionOptions.speculativeDecoding.${name} must be an integer from ${min} to ${max}; got ${String(value)}.`,
    );
  }
  return value as number;
}

function speculativeProbability(config: Record<string, unknown>, name: string): number | null {
  const value = config[name];
  if (value == null) {
    return null;
  }
  if (typeof value !== 'number' || !(value >= 0 && value <= 1)) {
    throw new RangeError(
      `CompletionOptions.speculativeDecoding.${name} must be a number from 0 to 1; got ${String(value)}.`,
    );
  }
  return value;
}

function ngramCacheSource(config: Record<string, unknown>, name: string): NgramCacheSource | null {
  const value = config[name];
  if (value == null) {
    return null;
  }
  const isBytes = value instanceof ArrayBuffer || ArrayBuffer.isView(value);
  if (!(typeof value === 'string' || isBytes)) {
    throw new TypeError(
      `CompletionOptions.speculativeDecoding.${name} must be a URL string, an ArrayBuffer or a typed array.`,
    );
  }
  if ((typeof value === 'string' ? value.length : (value as ArrayBuffer | ArrayBufferView).byteLength) === 0) {
    throw new TypeError(`CompletionOptions.speculativeDecoding.${name} is empty.`);
  }
  return value as NgramCacheSource;
}

function isDraftStrategy(strategy: SpeculativeDecodingStrategy): boolean {
  return strategy.startsWith('draft-');
}

function speculativeDecoding(
  value: unknown,
  conflicts: { hasMediaParts: boolean; hasGrammar: boolean; hasThinkingBudget: boolean },
): ResolvedSpeculativeOptions | null {
  if (value == null) {
    return null;
  }
  if (typeof value !== 'object') {
    throw new TypeError('CompletionOptions.speculativeDecoding must be an object.');
  }
  const config = value as Record<string, unknown>;
  const requested = config.strategies;
  if (!Array.isArray(requested) || requested.length === 0) {
    throw new TypeError('CompletionOptions.speculativeDecoding.strategies must be a non-empty array.');
  }
  const strategies: SpeculativeDecodingStrategy[] = [];
  for (const strategy of requested) {
    if (!SPECULATIVE_DECODING_STRATEGIES.includes(strategy)) {
      throw new TypeError(
        `CompletionOptions.speculativeDecoding.strategies has an unknown strategy ${JSON.stringify(strategy)}; `
        + `expected one of ${SPECULATIVE_DECODING_STRATEGIES.join(', ')}.`,
      );
    }
    if (!strategies.includes(strategy)) {
      strategies.push(strategy);
    }
  }

  const draftTokenMax = speculativeInteger(config, 'draftTokenMax', 0, MAX_INT32);
  const draftTokenMin = speculativeInteger(config, 'draftTokenMin', 0, MAX_INT32);
  const minProbability = speculativeProbability(config, 'minProbability');
  const draftSplitProbability = speculativeProbability(config, 'draftSplitProbability');
  const ngramSizeN = speculativeInteger(config, 'ngramSizeN', 1, MAX_NGRAM_SIZE);
  const ngramSizeM = speculativeInteger(config, 'ngramSizeM', 1, MAX_NGRAM_SIZE);
  const ngramMinHits = speculativeInteger(config, 'ngramMinHits', 1, MAX_NGRAM_SIZE);
  const ngramMatch = speculativeInteger(config, 'ngramMatch', 1, MAX_NGRAM_SIZE);
  const ngramTokenMin = speculativeInteger(config, 'ngramTokenMin', 0, MAX_INT32);
  const ngramTokenMax = speculativeInteger(config, 'ngramTokenMax', 0, MAX_INT32);
  const ngramCacheStatic = ngramCacheSource(config, 'ngramCacheStatic');
  const ngramCacheDynamic = ngramCacheSource(config, 'ngramCacheDynamic');

  if (strategies.filter(isDraftStrategy).length > 1) {
    throw new Error(
      'CompletionOptions.speculativeDecoding can mix n-gram strategies with at most one draft-* strategy.',
    );
  }
  if (
    !strategies.some(isDraftStrategy)
    && (draftTokenMin != null || minProbability != null || draftSplitProbability != null)
  ) {
    throw new Error(
      'CompletionOptions.speculativeDecoding: n-gram strategies use token history and do not support '
      + 'draftTokenMin, minProbability or draftSplitProbability unless a draft-* strategy is also enabled.',
    );
  }
  if ((ngramCacheStatic != null || ngramCacheDynamic != null) && !strategies.includes('ngram-cache')) {
    throw new Error(
      'CompletionOptions.speculativeDecoding: ngramCacheStatic and ngramCacheDynamic need the ngram-cache strategy.',
    );
  }
  if (ngramTokenMin != null && ngramTokenMax != null && ngramTokenMin > ngramTokenMax) {
    throw new RangeError(
      `CompletionOptions.speculativeDecoding.ngramTokenMin (${ngramTokenMin}) must not exceed ngramTokenMax (${ngramTokenMax}).`,
    );
  }

  let resolvedDraftTokenMax = 0;
  for (const strategy of strategies) {
    let strategyMax: number;
    if (isDraftStrategy(strategy)) {
      strategyMax = draftTokenMax ?? 3;
    } else if (strategy === 'ngram-mod') {
      strategyMax = ngramTokenMax ?? draftTokenMax ?? 64;
    } else if (strategy === 'ngram-cache') {
      strategyMax = draftTokenMax ?? 8;
    } else {
      strategyMax = ngramSizeM ?? 48;
    }
    resolvedDraftTokenMax = Math.max(resolvedDraftTokenMax, strategyMax);
  }
  if (resolvedDraftTokenMax === 0) {
    resolvedDraftTokenMax = 64;
  }
  if ((draftTokenMin ?? 0) > resolvedDraftTokenMax) {
    throw new RangeError(
      `CompletionOptions.speculativeDecoding.draftTokenMin (${draftTokenMin}) must not exceed the draft token maximum `
      + `(${resolvedDraftTokenMax}).`,
    );
  }

  if (conflicts.hasMediaParts) {
    throw new Error('CompletionOptions.speculativeDecoding supports text-only prompts; remove the media parts.');
  }
  if (conflicts.hasThinkingBudget) {
    throw new Error('CompletionOptions.speculativeDecoding cannot be combined with CompletionOptions.thinkingBudget.');
  }
  if (conflicts.hasGrammar) {
    throw new Error('CompletionOptions.speculativeDecoding does not support CompletionOptions.grammar.');
  }

  return {
    strategies,
    draftTokenMax: resolvedDraftTokenMax,
    draftTokenMin: draftTokenMin ?? 0,
    minProbability: minProbability ?? -1,
    draftSplitProbability: draftSplitProbability ?? -1,
    ngramSizeN: ngramSizeN ?? 0,
    ngramSizeM: ngramSizeM ?? 0,
    ngramMinHits: ngramMinHits ?? 0,
    ngramMatch: ngramMatch ?? 0,
    ngramTokenMin: ngramTokenMin ?? -1,
    ngramTokenMax: ngramTokenMax ?? (strategies.includes('ngram-mod') ? draftTokenMax ?? 0 : 0),
    ngramCacheStatic,
    ngramCacheDynamic,
  };
}

function penaltyPromptTokens(value: unknown): boolean {
  if (value == null) {
    return true;
  }
  if (typeof value !== 'boolean') {
    throw new TypeError(`CompletionOptions.penaltyPromptTokens must be a boolean; got ${String(value)}.`);
  }
  return value;
}

// libc++ tears down long std::regex state chains recursively, which can
// exhaust the browser's Wasm call stack, especially in a worker.
const MAX_GRAMMAR_TRIGGER_BYTES = 4096;

function grammarTrigger(value: unknown, index: number, lazy: boolean): ResolvedGrammarOptions['triggers'][number] {
  const name = `CompletionOptions.grammarTriggers[${index}]`;
  if (value === null || typeof value !== 'object') {
    throw new TypeError(`${name} must be an object.`);
  }
  const trigger = value as Record<string, unknown>;
  const type = trigger.type;
  if (typeof type !== 'string' || !Object.hasOwn(GRAMMAR_TRIGGER_TYPES, type)) {
    throw new TypeError(
      `${name}.type must be one of ${Object.keys(GRAMMAR_TRIGGER_TYPES).join(', ')}; got ${JSON.stringify(type)}.`,
    );
  }
  const wireType = GRAMMAR_TRIGGER_TYPES[type as GrammarTrigger['type']];
  if (type === 'token') {
    const token = trigger.token;
    if (!Number.isInteger(token) || (token as number) < 0 || (token as number) > MAX_INT32) {
      throw new RangeError(`${name}.token must be an integer from 0 to ${MAX_INT32}; got ${String(token)}.`);
    }
    return { type: wireType, value: '', token: token as number };
  }
  if (typeof trigger.value !== 'string' || trigger.value.length === 0) {
    throw new TypeError(`${name}.value must be a non-empty string.`);
  }
  const text = withoutNul(trigger.value, `${name}.value`);
  if (lazy && (text.length > MAX_GRAMMAR_TRIGGER_BYTES
      || new TextEncoder().encode(text).length > MAX_GRAMMAR_TRIGGER_BYTES)) {
    throw coreInputTooLargeError(`${name}.value exceeds the limit of ${MAX_GRAMMAR_TRIGGER_BYTES} UTF-8 bytes.`);
  }
  return { type: wireType, value: text, token: -1 };
}

function grammarOptions(options: {
  grammar?: unknown;
  grammarLazy?: unknown;
  grammarTriggers?: unknown;
  grammarRoot?: unknown;
} | null | undefined): ResolvedGrammarOptions | null {
  const lazy = options?.grammarLazy ?? false;
  if (typeof lazy !== 'boolean') {
    throw new TypeError(`CompletionOptions.grammarLazy must be a boolean; got ${String(lazy)}.`);
  }
  const rawTriggers = options?.grammarTriggers ?? [];
  if (!Array.isArray(rawTriggers)) {
    throw new TypeError('CompletionOptions.grammarTriggers must be an array.');
  }
  const triggers = rawTriggers.map((trigger, index) => grammarTrigger(trigger, index, lazy));
  const root = options?.grammarRoot ?? 'root';
  if (typeof root !== 'string' || root.length === 0) {
    throw new TypeError('CompletionOptions.grammarRoot must be a non-empty string.');
  }
  withoutNul(root, 'CompletionOptions.grammarRoot');
  if (!lazy && root === 'root') {
    return null;
  }
  const hasGrammar = typeof options?.grammar === 'string' && options.grammar.length > 0;
  if (!hasGrammar) {
    throw new Error(
      `CompletionOptions.${lazy ? 'grammarLazy' : 'grammarRoot'} needs a non-empty CompletionOptions.grammar.`,
    );
  }
  if (lazy && triggers.length === 0) {
    throw new Error('CompletionOptions.grammarLazy needs at least one CompletionOptions.grammarTriggers entry.');
  }
  return { root, lazy, triggers: lazy ? triggers : [] };
}

/**
 * Resolves `minP`, `presencePenalty`, `ignoreEos`, `thinkingBudget`, `penaltyPromptTokens`, `speculativeDecoding` and the lazy grammar
 * options. Throws a RangeError or TypeError for an invalid value, including a number that is not finite as
 * the core's 32-bit float and a grammar, grammar trigger, grammar root or thinking tag holding U+0000, and an
 * Error for a thinking budget with media parts, a speculative configuration
 * native llamadart rejects, or a lazy grammar without a grammar or triggers.
 */
export function resolveCompletionSamplingOptions(
  options: SamplingShapeInput & SamplerControlsInput & {
    minP?: unknown;
    presencePenalty?: unknown;
    ignoreEos?: unknown;
    topLogprobs?: unknown;
    thinkingBudget?: unknown;
    penaltyPromptTokens?: unknown;
    penaltyPromptTokensWithGrammar?: unknown;
    speculativeDecoding?: unknown;
    grammar?: unknown;
    grammarLazy?: unknown;
    grammarTriggers?: unknown;
    grammarRoot?: unknown;
    parts?: unknown;
  } | null | undefined,
): CompletionSamplingOptions {
  const hasMediaParts = Array.isArray(options?.parts) && options.parts.length > 0;
  const grammar = options?.grammar;
  const hasGrammar = typeof grammar === 'string' && grammar.length > 0;
  if (typeof grammar === 'string') {
    withoutNul(grammar, 'CompletionOptions.grammar');
  }
  const ignoreEos = options?.ignoreEos ?? false;
  if (typeof ignoreEos !== 'boolean') {
    throw new TypeError('CompletionOptions.ignoreEos must be a boolean.');
  }
  if (ignoreEos && hasGrammar) {
    throw new Error('CompletionOptions.ignoreEos cannot be combined with a nonempty grammar.');
  }
  let topLogprobs: number | null = null;
  const requestedTopLogprobs = options?.topLogprobs;
  if (requestedTopLogprobs != null) {
    if (typeof requestedTopLogprobs !== 'number' || !Number.isInteger(requestedTopLogprobs)
        || requestedTopLogprobs < 0 || requestedTopLogprobs > 20) {
      throw new RangeError(`CompletionOptions.topLogprobs must be an integer from 0 to 20; got ${String(requestedTopLogprobs)}.`);
    }
    topLogprobs = requestedTopLogprobs;
  }
  if (topLogprobs !== null && options?.speculativeDecoding != null) {
    throw new Error('CompletionOptions.topLogprobs cannot be combined with speculativeDecoding.');
  }
  const budget = thinkingBudget(options?.thinkingBudget, hasMediaParts);
  const promptTokens = penaltyPromptTokens(options?.penaltyPromptTokens);
  const withGrammar = options?.penaltyPromptTokensWithGrammar ?? false;
  if (typeof withGrammar !== 'boolean') {
    throw new TypeError('CompletionOptions.penaltyPromptTokensWithGrammar must be a boolean.');
  }
  if (withGrammar) {
    if (typeof options?.grammar !== 'string') {
      throw new Error('CompletionOptions.penaltyPromptTokensWithGrammar needs a CompletionOptions.grammar string.');
    }
    if (!promptTokens) {
      throw new Error('CompletionOptions.penaltyPromptTokensWithGrammar requires penaltyPromptTokens not false.');
    }
    if (hasMediaParts) {
      throw new Error('CompletionOptions.penaltyPromptTokensWithGrammar supports text-only prompts.');
    }
  }
  const logitBias = resolveLogitBias(options?.logitBias);
  const bansTokens = logitBias.some(([, bias]) => bias === -Infinity);
  if (bansTokens && (hasGrammar || budget != null)) {
    throw new Error('CompletionOptions.logitBias cannot ban tokens with a nonempty grammar or thinkingBudget.');
  }
  const shape = resolveSamplingShape(options, hasGrammar || budget != null || ignoreEos || bansTokens);
  const controls = resolveSamplerControls(options, shape, logitBias);
  const presencePenalty = optionalNumber(options?.presencePenalty, 'presencePenalty', () => true, '') ?? 0;
  if (controls != null || logitBias.length > 0) {
    optionalNumber(options?.penalty, 'penalty', (v) => v >= 0.001 && v <= 100, ' from 0.001 to 100');
    if (presencePenalty < -100 || presencePenalty > 100) {
      throw new RangeError('CompletionOptions.presencePenalty must be from -100 to 100 with sampler controls.');
    }
  }
  return {
    shape,
    controls,
    logitBias,
    minP: optionalNumber(options?.minP, 'minP', (value) => value >= 0 && value <= 1, ' from 0 to 1') ?? 0,
    presencePenalty,
    ignoreEos,
    topLogprobs,
    thinkingBudget: budget,
    penaltyPromptTokens: promptTokens,
    penaltyPromptTokensWithGrammar: withGrammar,
    speculative: speculativeDecoding(options?.speculativeDecoding, {
      hasMediaParts,
      hasGrammar,
      hasThinkingBudget: budget != null,
    }),
    grammarOptions: grammarOptions(options),
  };
}

/** Parses the core's capability JSON; a field that is not `true` is unsupported. */
export function completionCapabilitiesFrom(raw: string | null): CompletionCapabilities {
  let parsed: Record<string, unknown> | null = null;
  try {
    parsed = JSON.parse(raw || '{}');
  } catch (_) {
    return { ...NO_COMPLETION_CAPABILITIES };
  }
  const speculative = parsed?.speculativeDecoding as Record<string, unknown> | null | undefined;
  return {
    topLogprobs: parsed?.topLogprobs === true,
    presencePenalty: parsed?.presencePenalty === true,
    ignoreEos: parsed?.ignoreEos === true,
    minP: parsed?.minP === true,
    typicalP: parsed?.typicalP === true,
    topNSigma: parsed?.topNSigma === true,
    xtc: parsed?.xtc === true,
    dynatemp: parsed?.dynatemp === true,
    mirostat: parsed?.mirostat === true,
    dry: parsed?.dry === true,
    logitBias: parsed?.logitBias === true,
    thinkingBudget: parsed?.thinkingBudget === true,
    thinkingBudgetPauseGrammar: parsed?.thinkingBudgetPauseGrammar === true,
    thinkingBudgetMultiEnd: parsed?.thinkingBudgetMultiEnd === true,
    penaltyPromptTokens: parsed?.penaltyPromptTokens === true,
    penaltyPromptTokensWithGrammar: parsed?.penaltyPromptTokensWithGrammar === true,
    lazyGrammar: parsed?.lazyGrammar === true,
    speculativeDecoding: speculativeFlags((strategy) => speculative?.[strategy] === true),
    diffusionModel: typeof parsed?.diffusionModel === 'boolean' ? parsed.diffusionModel : null,
  };
}

/**
 * Throws for a strategy that the core's capability JSON does not list. A core
 * that predates a strategy can still accept its name and run only the others.
 */
export function requireListedStrategies(speculative: ResolvedSpeculativeOptions, raw: string): void {
  const listed = JSON.parse(raw).speculativeDecoding;
  const unlisted = speculative.strategies.filter((strategy) => !Object.hasOwn(listed, strategy));
  if (unlisted.length > 0) {
    throw new Error(
      `The loaded WebGPU core does not support the ${unlisted.join(' or ')} speculative decoding strategy: `
      + 'it was built before the bridge added it. Update the core assets.',
    );
  }
}

/** Throws when a non-default option needs a capability the core lacks. */
export function requireCompletionCapabilities(
  sampling: CompletionSamplingOptions,
  capabilities: CompletionCapabilities,
): void {
  const { shape, controls, logitBias } = sampling;
  const missing = [
    shape && shape.typicalP !== 1 && !capabilities.typicalP ? 'typicalP' : null,
    shape && shape.topNSigma !== -1 && !capabilities.topNSigma ? 'topNSigma' : null,
    shape && shape.xtcProbability > 0 && !capabilities.xtc ? 'xtcProbability' : null,
    shape && shape.dynatempRange > 0 && !capabilities.dynatemp ? 'dynatempRange' : null,
    controls && controls.mirostat !== 0 && capabilities.mirostat !== true ? 'mirostat' : null,
    controls && controls.dryMultiplier !== 0 && capabilities.dry !== true ? 'dryMultiplier' : null,
    logitBias.length > 0 && capabilities.logitBias !== true ? 'logitBias' : null,
    sampling.ignoreEos && !capabilities.ignoreEos ? 'ignoreEos' : null,
    sampling.topLogprobs != null && !capabilities.topLogprobs ? 'topLogprobs' : null,
    sampling.penaltyPromptTokensWithGrammar && capabilities.penaltyPromptTokensWithGrammar !== true
      ? 'penaltyPromptTokensWithGrammar' : null,
    sampling.minP !== 0 && !capabilities.minP ? 'minP' : null,
    sampling.presencePenalty !== 0 && !capabilities.presencePenalty ? 'presencePenalty' : null,
    sampling.thinkingBudget != null && !capabilities.thinkingBudget ? 'thinkingBudget' : null,
    sampling.thinkingBudget?.naturalEndTags != null && capabilities.thinkingBudgetMultiEnd !== true
      ? 'thinkingBudget.naturalEndTags' : null,
    sampling.thinkingBudget?.pauseGrammar === false && !capabilities.thinkingBudgetPauseGrammar
      ? 'thinkingBudget.pauseGrammar'
      : null,
    sampling.grammarOptions?.lazy === true && !capabilities.lazyGrammar ? 'grammarLazy' : null,
    sampling.grammarOptions != null && sampling.grammarOptions.root !== 'root' && !capabilities.lazyGrammar
      ? 'grammarRoot'
      : null,
    sampling.speculative != null && !Object.values(capabilities.speculativeDecoding).includes(true)
      ? 'speculativeDecoding'
      : null,
  ].filter((name) => name != null);
  if (missing.length > 0) {
    throw new Error(
      `The loaded WebGPU core does not support CompletionOptions.${missing.join(' or CompletionOptions.')}.`,
    );
  }
}
