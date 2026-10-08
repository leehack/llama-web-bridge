import { runSpike } from './spike_runner.js';

self.onmessage = async (event) => {
  if (event.data?.type !== 'run') return;
  try {
    const result = await runSpike(event.data.params, (message) => self.postMessage(message));
    self.postMessage({ type: 'done', result }, result.rgb ? [result.rgb.buffer] : []);
  } catch (error) {
    self.postMessage({ type: 'error', error: String(error?.stack ?? error) });
  }
};
