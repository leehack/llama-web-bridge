// Global esbuild keepNames wraps every internal helper and costs about 9 KiB per
// text bundle, so only the public surface keeps its names through minification.
export function keepPublicName<T extends Function>(target: T, name: string): T {
  return Object.defineProperty(target, 'name', { value: name, configurable: true });
}
