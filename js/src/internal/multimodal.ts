import { keepPublicName } from './public_name.ts';

export class MultimodalWorkerUnsupportedError extends Error {
  readonly code = 'MULTIMODAL_WORKER_UNSUPPORTED';

  constructor() {
    super(
      'Multimodal projector loading is unsupported in this bridge worker: it overflowed the worker call stack '
      + '(seen on iOS 18.3 WebKit). To load on the main thread instead, create a bridge with disableWorker: true '
      + 'and load the model and projector again.',
    );
    this.name = 'MultimodalWorkerUnsupportedError';
  }
}

keepPublicName(MultimodalWorkerUnsupportedError, 'MultimodalWorkerUnsupportedError');
