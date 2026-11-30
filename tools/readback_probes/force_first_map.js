'use strict';
// Test-only forced ordering: complete a later real GPU map while holding the first promise.
{
  const original = GPUBuffer.prototype.mapAsync;
  let release;
  const held = new Promise(resolve => { release = resolve; });
  let calls = 0;
  const control = new BroadcastChannel('pg6-order-probe-release');
  control.onmessage = event => { if (event.data === 'release') release(); };
  GPUBuffer.prototype.mapAsync = function (...args) {
    const result = original.apply(this, args);
    return ++calls === 1 ? Promise.all([result, held]).then(() => undefined) : result;
  };
}
