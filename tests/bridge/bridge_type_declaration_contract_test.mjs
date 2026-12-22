import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { copyFileSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { BlobWorkerBlockedError } from '../../js/llama_webgpu_bridge.js';

const blocked = new BlobWorkerBlockedError('csp');
assert.equal(blocked.code, 'BLOB_WORKER_BLOCKED');
assert.equal(blocked.reason, 'csp');
assert.equal(blocked.target, 'pthread');
assert.equal(blocked.name, 'BlobWorkerBlockedError');

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const temporaryDir = mkdtempSync(path.join(tmpdir(), 'llama-web-bridge-types-'));

try {
  copyFileSync(
    path.join(rootDir, 'js/src/llama_webgpu_bridge.d.ts'),
    path.join(temporaryDir, 'bridge.d.ts'),
  );
  writeFileSync(
    path.join(temporaryDir, 'tsconfig.json'),
    JSON.stringify({
      compilerOptions: {
        target: 'ES2022',
        module: 'ESNext',
        moduleResolution: 'Bundler',
        strict: true,
        noEmit: true,
        lib: ['ES2022', 'DOM'],
        types: [],
      },
      include: ['consumer.ts'],
    }),
  );
  writeFileSync(
    path.join(temporaryDir, 'consumer.ts'),
    [
      "import type { CompletionOptions, DecisionHeadOptions, DecisionSequence, EmbedOptions, LlamaWebGpuBridgeConfig, LoraAdapterLoadOptions, ModelStagingError, ModelStagingErrorCode } from './bridge.js';",
      "import type { CoreAssetErrorCode, CoreAssetErrorDetails, CoreAssetKind, CoreExecutionMode, CoreFallbackReason, CoreMemoryVariant, CorePreflightResult, CoreThreadingMode, LoadModelOptions, ModelTransferLengthError, RemoteFetchCancelHandle, RerankOutput, RerankingCapabilities } from './bridge.js';",
      "import { BlobWorkerBlockedError, CoreAssetError, LlamaWebGpuBridge, RerankingError, SingleThreadCoreError } from './bridge.js';",
      '',
      'export const preflightFlag: boolean = LlamaWebGpuBridge.supportsCorePreflight;',
      'export const streamingLogprobFlag: boolean = LlamaWebGpuBridge.supportsTokenLogprobs;',
      'export const logprobCapability: Promise<boolean> = new LlamaWebGpuBridge().getCompletionCapabilities().then((result) => result.topLogprobs);',
      "export const readSampledBytes = (entry: import('./bridge.js').TokenLogprobs): Uint8Array => entry.sampled.bytes;",
      'export const remoteFetchAbortFlag: boolean = LlamaWebGpuBridge.supportsRemoteFetchAbort;',
      'export const remoteFetchAbortProbe: boolean = new LlamaWebGpuBridge().supportsRemoteFetchAbort();',
      'export const remoteFetchCancelled: boolean = LlamaWebGpuBridge.cancelRemoteFetch({ view: new Int32Array(1), token: 1 });',
      'export const handleCallback: LoadModelOptions = { onRemoteFetchCancelHandle: (handle: RemoteFetchCancelHandle) => { postMessage(handle); } };',
      'export const asyncHandleCallback: LoadModelOptions = { onRemoteFetchCancelHandle: async (handle) => { handle.view[0]; } };',
      '// @ts-expect-error a handle needs a view and a token.',
      'LlamaWebGpuBridge.cancelRemoteFetch({ token: 1 });',
      'export const preflight: Promise<CorePreflightResult> = new LlamaWebGpuBridge().preflightCore();',
      'export const callerModelSourceProbe: Promise<boolean> = preflight.then((result) => result.callerModelSource === true);',
      'export const callerListsAndCompanionsProbe: Promise<boolean> = preflight.then((result) => result.callerModelSourceListsAndCompanions === true);',
      'export const preflightRemoteFetchAbort: Promise<boolean | undefined> = preflight.then((result) => result.remoteFetchAbort);',
      'export const unpackPreflight = ({ variant, threading, execution, fallbackReason }: CorePreflightResult): [CoreMemoryVariant, CoreThreadingMode, CoreExecutionMode, CoreFallbackReason | null] => [variant, threading, execution, fallbackReason];',
      'export const assetKind: CoreAssetKind = "loader";',
      'export const assetCode: CoreAssetErrorCode = "CORE_ASSET_UNAVAILABLE";',
      'export const assetDetails: CoreAssetErrorDetails = { asset: assetKind, httpStatus: 404, variant: "memory64" };',
      'export const assetError: Error = new CoreAssetError(assetCode, "missing loader", assetDetails);',
      '// @ts-expect-error unknown core error code.',
      'new CoreAssetError("UNKNOWN", "missing loader", assetDetails);',
      '// @ts-expect-error unknown asset kind.',
      'new CoreAssetError(assetCode, "missing loader", { asset: "model" });',
      '',
      'export const acceptedConfig: LlamaWebGpuBridgeConfig = { jsBackedModelStaging: true, assetBaseUrl: "./runtime/" };',
      '// @ts-expect-error the asset base must be a URL string.',
      'export const rejectedAssetBase: LlamaWebGpuBridgeConfig = { assetBaseUrl: 42 };',
      'export const acceptedStagingCode: ModelStagingErrorCode = "MODEL_STAGING_ALLOCATION_FAILED";',
      'export const acceptedTensorCode: ModelStagingErrorCode = "MODEL_TENSOR_SIZE_LIMIT_EXCEEDED";',
      'export const acceptedMountCode: ModelStagingErrorCode = "MODEL_STAGING_MOUNT_FAILED";',
      'export const acceptedUnsupportedCode: ModelStagingErrorCode = "MODEL_STAGING_UNSUPPORTED";',
      'export declare const stagingErrorCheck: ModelStagingError;',
      'declare const transferLengthError: ModelTransferLengthError;',
      'export const transferError: Error = transferLengthError;',
      'export const transferErrorName: "ModelTransferLengthError" = transferLengthError.name;',
      'export const transferErrorCode: "MODEL_TRANSFER_LENGTH_ERROR" = transferLengthError.code;',
      '// @ts-expect-error the transfer error code is read-only.',
      'transferLengthError.code = transferErrorCode;',
      "const blockedWorker = new BlobWorkerBlockedError('script');",
      'export const blobWorkerCode: "BLOB_WORKER_BLOCKED" = blockedWorker.code;',
      'export const blobWorkerReason: "csp" | "unavailable" | "script" = blockedWorker.reason;',
      'export const blobWorkerTarget: "pthread" = blockedWorker.target;',
      '// @ts-expect-error unknown refusal reason.',
      "new BlobWorkerBlockedError('timeout');",
      'const fetchError = new SingleThreadCoreError();',
      'export const singleThreadCode: "SINGLE_THREAD_CORE_UNSUPPORTED" = fetchError.code;',
      'export const unsupportedFeature: "remote_fetch_backend" = fetchError.feature;',
      '',
      'export const accepted: CompletionOptions = {',
      '  nPredict: 64,',
      '  mediaMaxPredict: 128,',
      "  parts: [{ type: 'image', url: 'a.png' }, { type: 'image', bytes: new DataView(new ArrayBuffer(3)) }, { type: 'audio', samples: new Float32Array(1) }],",
      '  temp: 0.7,',
      '  topK: 40,',
      '  topLogprobs: 0,',
      '  onTokenLogprobs: (entries) => { entries.forEach(readSampledBytes); },',
      '  topP: 0.95,',
      '  penalty: 1.1,',
      '  penaltyPromptTokensWithGrammar: true,',
      "  grammar: 'root ::= \"a\"',",
      '  grammarLazy: true,',
      "  grammarTriggers: [{ type: 'word', value: '<tool_call>' }, { type: 'pattern-full', value: '.*' }, { type: 'token', token: 7 }],",
      "  grammarRoot: 'root',",
      '  seed: 7,',
      '};',
      '// @ts-expect-error a token trigger takes a token id.',
      "export const rejectedTokenTrigger: CompletionOptions = { grammarTriggers: [{ type: 'token', value: '<tool_call>' }] };",
      '// @ts-expect-error trigger types are word, pattern, pattern-full and token.',
      "export const rejectedTriggerType: CompletionOptions = { grammarTriggers: [{ type: 'regex', value: 'a' }] };",
      '',
      'export const acceptedEmbed: EmbedOptions = { normalize: false };',
      '',
      '// @ts-expect-error temperature is not a supported completion option.',
      'export const rejectedTemperature: CompletionOptions = { temperature: 0.7 };',
      '// @ts-expect-error normalise is not a supported embedding option.',
      'export const rejectedNormalise: EmbedOptions = { normalise: false };',
      'export const rerankerOptions: LoadModelOptions = { rerankingContext: true };',
      'export const rerankingError = new RerankingError("RERANKING_INPUT_TOO_LARGE", "too long", { index: 0, tokenCount: 12, maxInputTokens: 8 });',
      'export const queryReranker = async (bridge: LlamaWebGpuBridge): Promise<RerankOutput> => {',
      '  const caps: RerankingCapabilities = await bridge.getRerankingCapabilities();',
      '  if (!caps.supported) await bridge.createRerankingContext();',
      '  return bridge.rerank("query", ["document"]);',
      '};',
      '// @ts-expect-error documents must be strings.',
      'export const rejectNonStringDocument = (bridge: LlamaWebGpuBridge) => bridge.rerank("query", [42]);',
      '// @ts-expect-error video parts are not supported.',
      "export const rejectedPart: CompletionOptions = { parts: [{ type: 'video' }] };",
      '// @ts-expect-error generic array-like objects are not supported media data.',
      "export const rejectedArrayLike: CompletionOptions = { parts: [{ type: 'image', bytes: { 0: 255, length: 1 } }] };",
      '// @ts-expect-error image parts require bytes or a URL.',
      "export const rejectedImageSource: CompletionOptions = { parts: [{ type: 'image' }] };",
      '// @ts-expect-error audio parts require samples, bytes, or a URL.',
      "export const rejectedAudioSource: CompletionOptions = { parts: [{ type: 'audio' }] };",
      '',
      'export const acceptedDecision: DecisionSequence[] = [',
      '  { tokens: new Int32Array([50281, 5, 50282]), markers: [1], questionType: 0 },',
      '  { tokens: [50281, 7, 50282], markers: new Int32Array([1]), questionType: 2 },',
      '];',
      "export const acceptedHeadOptions: DecisionHeadOptions = { configJson: '{}' };",
      '// @ts-expect-error question types are 0 (choice), 1 (score) or 2 (noul).',
      'export const rejectedQuestionType: DecisionSequence = { tokens: [1], markers: [0], questionType: 3 };',
      '// @ts-expect-error float arrays are not token ids.',
      'export const rejectedTokens: DecisionSequence = { tokens: new Float32Array(1), markers: [0], questionType: 0 };',
      '// @ts-expect-error configJson is the config text, not a parsed object.',
      'export const rejectedHeadConfig: DecisionHeadOptions = { configJson: { max_len: 512 } };',
      '',
      'export const acceptedLoraOptions: LoraAdapterLoadOptions = {',
      '  progressCallback: (progress) => progress.loaded,',
      '  signal: new AbortController().signal,',
      '  useCache: false,',
      "  cacheName: 'adapters',",
      '};',
      '// @ts-expect-error the adapter scale is passed to setLoraAdapter, not the load.',
      'export const rejectedLoraScale: LoraAdapterLoadOptions = { scale: 1 };',
      '',
    ].join('\n'),
  );

  const compilation = spawnSync(
    process.execPath,
    [path.join(rootDir, 'node_modules/typescript/bin/tsc'), '-p', '.'],
    { cwd: temporaryDir, encoding: 'utf8' },
  );
  assert.equal(compilation.error, undefined, `failed to run tsc: ${compilation.error}`);
  assert.equal(
    compilation.status,
    0,
    `bridge declarations failed consumer compilation:\n${compilation.stdout}${compilation.stderr}`,
  );
} finally {
  rmSync(temporaryDir, { recursive: true, force: true });
}

console.log('Bridge type declaration contract tests passed');
