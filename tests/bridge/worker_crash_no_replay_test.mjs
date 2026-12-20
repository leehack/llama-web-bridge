import assert from 'node:assert/strict';

import { createWorkerBridge } from './bridge_operation_queue_fixtures.mjs';

function workerCrash() {
  return Object.assign(new Error('worker died'), { llamadartWorkerCrash: true });
}

const CASES = [
  ['a worker crash after a delivered token rethrows instead of replaying on the main thread', async () => {
    const tokens = [];
    let mainThreadRuns = 0;
    let rebuilds = 0;
    const runtime = {
      async createCompletion() {
        mainThreadRuns += 1;
        return 'REPLAYED';
      },
    };
    const bridge = createWorkerBridge({
      _callWorker: async (_method, _args, onEvent) => {
        onEvent({ type: 'event', event: 'token', payload: { pieceText: 'a' } });
        throw workerCrash();
      },
      _ensureRuntimeReadyAfterWorkerFallback: async () => {
        rebuilds += 1;
        bridge._runtime = runtime;
      },
    });

    await assert.rejects(
      bridge.createCompletion('hello', { onToken: (piece) => tokens.push(piece) }),
      (error) => error?.message === 'worker died',
    );
    assert.deepEqual(tokens, ['a'], 'the delivered token must not be sent again');
    assert.equal(mainThreadRuns, 0, 'no main-thread replay may run after delivery');
    assert.equal(rebuilds, 1, 'the main-thread runtime is rebuilt for later calls');
    assert.equal(bridge._runtime, runtime);
  }],

  ['a worker crash before any token still falls back to the main thread', async () => {
    const bridge = createWorkerBridge({
      _callWorker: async () => {
        throw workerCrash();
      },
      _ensureRuntimeReadyAfterWorkerFallback: async () => {},
      _runtime: { async createCompletion() { return 'MAIN'; } },
    });
    assert.equal(await bridge.createCompletion('hello'), 'MAIN');
  }],
];

for (const [name, run] of CASES) {
  try {
    await run();
  } catch (error) {
    console.error(`FAIL: ${name}`);
    throw error;
  }
  console.log(`ok - ${name}`);
}
