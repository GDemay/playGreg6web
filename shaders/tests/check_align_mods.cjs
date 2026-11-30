'use strict';
// Synthetic RDNA2 -> production translator -> Chrome WebGPU -> GPU readback.
// Usage: node shaders/tests/check_align_mods.cjs /path/to/chrome [bit|byte] [none|abs1|neg1|absneg1|absall|negall|absnegall] [0|1|2|4]
// Requires Node 24+, Cargo and a working WebGPU adapter. No game data is used.
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const { spawn, execFileSync } = require('node:child_process');
const chrome = process.argv[2];
if (!chrome) throw new Error('Provide Chrome executable path');
const root = path.resolve(__dirname, '../..');
const mode = process.argv[3] || 'bit';
const modifier = process.argv[4] || 'none';
const dst = Number(process.argv[5] || 4);
if (!['bit', 'byte'].includes(mode) || !['none','abs1','neg1','absneg1','absall','negall','absnegall'].includes(modifier) || ![0,1,2,4].includes(dst)) throw Error('invalid test mode');
const source = execFileSync('cargo', ['run', '-q', '-p', 'playgta6-shaders', '--example', 'align_mods_probe', '--', mode, modifier, String(dst)], {cwd: root, encoding: 'utf8'});
const sources = {alignbyte: source};
const words = [], expected = [];
let seed = 0x71ab729d;
const next = () => seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
for (let i = 0; i < 2048; i++) {
  const hi = next(), lo = next(), shift = i < 64 ? i : next();
  words.push(hi, lo, shift, 0xdeadbeef);
  let modified = lo;
  if (modifier.startsWith('abs')) modified = (modified & 0x7fffffff) >>> 0;
  if (modifier.includes('neg')) modified = (modified ^ 0x80000000) >>> 0;
  const amount = mode === 'bit' ? shift & 31 : (shift & 3) * 8;
  expected.push(Number((((BigInt(hi) << 32n) | BigInt(modified)) >> BigInt(amount)) & 0xffffffffn));
}
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function main() {
  const server = http.createServer((req, res) => { res.writeHead(200, {'Content-Type': 'text/html'}); res.end('<html></html>'); });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-alignbyte-'));
  const browser = spawn(chrome, ['--headless=new', '--no-first-run', '--disable-background-networking',
    '--enable-unsafe-webgpu', '--remote-debugging-port=0', '--user-data-dir=' + profile, 'about:blank'], {stdio: 'ignore'});
  let ws;
  try {
    let port;
    for (let i = 0; i < 150 && !port; i++) {
      if (browser.exitCode !== null) throw new Error('Chrome exited before DevTools opened');
      try { port = fs.readFileSync(path.join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch {}
      await sleep(100);
    }
    if (!port) throw new Error('Chrome startup timed out');
    const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    ws = new WebSocket(version.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
    let nextId = 0;
    const pending = new Map();
    ws.onmessage = event => {
      const message = JSON.parse(event.data), pair = pending.get(message.id);
      if (!pair) return;
      pending.delete(message.id);
      message.error ? pair[1](new Error(JSON.stringify(message.error))) : pair[0](message.result);
    };
    const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
      const id = ++nextId; pending.set(id, [resolve, reject]);
      ws.send(JSON.stringify({id, method, params, ...(sessionId ? {sessionId} : {})}));
    });
    const {targetId} = await send('Target.createTarget', {url: `http://127.0.0.1:${server.address().port}`});
    const {sessionId} = await send('Target.attachToTarget', {targetId, flatten: true});
    await send('Runtime.enable', {}, sessionId);
    await sleep(500);
    const expression = `(async () => {
      const adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) throw Error('No WebGPU adapter');
      const device = await adapter.requestDevice();
      let lost = null; device.lost.then(info => { lost = info.message || info.reason; });
      const uncaptured = [];
      device.addEventListener('uncapturederror', event => {
        uncaptured.push(event.error?.message || String(event.error));
      });
      const outputs = {};
      for (const [mode, source] of Object.entries(${JSON.stringify(sources)})) {
        device.pushErrorScope('validation');
        const module = device.createShaderModule({code: source});
        const info = await module.getCompilationInfo();
        const errors = info.messages.filter(m => m.type === 'error');
        if (errors.length) throw Error(errors.map(m => m.message).join('; '));
        const pipeline = await device.createComputePipelineAsync({layout: 'auto', compute: {module, entryPoint: 'cs_main'}});
        const buffer = device.createBuffer({size: ${words.length * 4}, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
        const readback = device.createBuffer({size: ${words.length * 4}, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
        device.queue.writeBuffer(buffer, 0, new Uint32Array(${JSON.stringify(words)}));
        const group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0), entries: [{binding: 3, resource: {buffer}}]});
        const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
        pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(${expected.length}); pass.end();
        encoder.copyBufferToBuffer(buffer, 0, readback, 0, ${words.length * 4}); device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        outputs[mode] = Array.from(new Uint32Array(readback.getMappedRange()));
        readback.unmap(); readback.destroy(); buffer.destroy();
        const error = await device.popErrorScope(); if (error) throw Error(error.message);
      }
      if (lost || uncaptured.length) throw Error('WebGPU device loss or uncaptured error: ' + JSON.stringify({lost, uncaptured}));
      return {adapter: {vendor: adapter.info.vendor, architecture: adapter.info.architecture,
        device: adapter.info.device, description: adapter.info.description}, outputs, lost, uncaptured};
    })()`;
    const result = await Promise.race([
      send('Runtime.evaluate', {expression, awaitPromise: true, returnByValue: true}, sessionId),
      new Promise((_, reject) => { const timer = setTimeout(() => reject(new Error('GPU execution timed out')), 30000); timer.unref(); })
    ]);
    if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
    const value = result.result.value;
    const data = value.outputs.alignbyte;
    const actual = expected.map((_, i) => data[4 * i + 3]);
    const mismatches = actual.flatMap((v, i) => v === expected[i] ? [] : [{i, hi: words[4*i], lo: words[4*i+1], shift: words[4*i+2], actual: v, expected: expected[i]}]);
    console.log(JSON.stringify({adapter: value.adapter, mode, modifier, dst, count: actual.length, mismatches: mismatches.length, examples: mismatches.slice(0, 12), lost: value.lost, uncaptured: value.uncaptured}));
    if (data.length !== words.length || mismatches.length) throw new Error('GPU readback differs from the independent 64-bit funnel-shift oracle');

  } finally {
    ws?.close(); browser.kill(); await sleep(500); server.close();
    fs.rmSync(profile, {recursive: true, force: true, maxRetries: 5, retryDelay: 100});
  }
}
main().catch(err => { console.error(err); process.exitCode = 1; });
