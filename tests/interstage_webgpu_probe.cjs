// Opt-in WebGPU output probe using original synthetic RDNA2 instructions.
// Usage: node tests/interstage_webgpu_probe.cjs <freshly-built-translator>
// Set CHROME to a Chromium executable if it is not at the macOS default location.
const fs = require('fs');
const http = require('http');
const os = require('os');
const path = require('path');
const { spawn, spawnSync } = require('child_process');

if (!process.argv[2]) throw Error('expected a translator executable');
const fixtureDir = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-interstage-fixture-'));
const mov = (d, x) => [(0x3f << 25) | (d << 17) | (1 << 9) | 255, x];
const exp = (target, v, done = false) => [
  ((0x3e << 26) | (Number(done) << 11) | (target << 4) | 15) >>> 0,
  (v[0] | v[1] << 8 | v[2] << 16 | v[3] << 24) >>> 0,
];
const interp = (d, a, op = 0, src = 0) =>
  ((0x32 << 26) | (d << 18) | (op << 16) | (a << 10) | src) >>> 0;

// Vertex: a single point at (0,0,0,1); constant attr0=.25, attr15=.75.
const vertexWords = [];
[0, 0, 0, 0x3f800000, 0x3e800000, 0x3f400000].forEach((x, i) => vertexWords.push(...mov(i, x)));
vertexWords.push(...exp(12, [0, 1, 2, 3]), ...exp(32, [4, 4, 4, 4]),
  ...exp(47, [5, 5, 5, 5], true), 0xbf810000);
// Fragment: complete P1/P2 interpolation for both attributes, then export (attr0, attr15, 0, 1).
const fragmentWords = [interp(4, 0), interp(4, 0, 1, 1), interp(5, 15), interp(5, 15, 1, 1),
  ...mov(6, 0), ...mov(7, 0x3f800000), ...exp(0, [4, 5, 6, 7], true), 0xbf810000];
function translate(name, words, stage) {
  const binary = path.join(fixtureDir, name + '.bin');
  const output = path.join(fixtureDir, name + '.wgsl');
  const bytes = Buffer.alloc(words.length * 4);
  words.forEach((word, i) => bytes.writeUInt32LE(word >>> 0, 4 * i));
  fs.writeFileSync(binary, bytes);
  const r = spawnSync(process.argv[2], ['translate-rdna2', binary, '--stage', stage, '--out', output], { encoding: 'utf8' });
  if (r.status !== 0 || !r.stdout.includes('unsupported_ops=0') || !r.stdout.includes('naga_validated=true')) {
    throw Error(`translation failed: ${r.stdout} ${r.stderr}`);
  }
  return fs.readFileSync(output, 'utf8');
}
let vertex, fragment;
try {
  vertex = translate('vertex', vertexWords, 'vertex');
  fragment = translate('fragment', fragmentWords, 'pixel');
} finally {
  fs.rmSync(fixtureDir, { recursive: true, force: true });
}
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

(async () => {
  const server = http.createServer((req, res) => {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    res.end('<html></html>');
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-interstage-chrome-'));
  const proc = spawn(chrome, ['--headless=new', '--no-first-run', '--disable-background-networking',
    '--enable-unsafe-webgpu', '--remote-debugging-port=0', '--user-data-dir=' + dir, 'about:blank'], { stdio: 'ignore' });
  let ws;
  try {
    let port;
    for (let i = 0; i < 100 && !port; i++) {
      try { port = fs.readFileSync(path.join(dir, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch {}
      await sleep(100);
    }
    if (!port) throw Error('Chrome DevTools did not start');
    const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    ws = new WebSocket(version.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
    let next = 0;
    const pending = new Map();
    ws.onmessage = event => {
      const x = JSON.parse(event.data), callbacks = pending.get(x.id);
      if (callbacks) { pending.delete(x.id); x.error ? callbacks[1](x.error) : callbacks[0](x.result); }
    };
    const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
      const id = ++next;
      pending.set(id, [resolve, reject]);
      ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
    });
    const target = await send('Target.createTarget', { url: `http://127.0.0.1:${server.address().port}` });
    const { sessionId } = await send('Target.attachToTarget', { targetId: target.targetId, flatten: true });
    await send('Runtime.enable', {}, sessionId);
    await sleep(1000);
    const expression = `(async () => {
      const adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) throw Error('No WebGPU adapter');
      const device = await adapter.requestDevice();
      let lost;
      device.lost.then(info => { lost = info.message; });
      device.pushErrorScope('validation');
      const vs = device.createShaderModule({ code: ${JSON.stringify(vertex)} });
      const fs = device.createShaderModule({ code: ${JSON.stringify(fragment)} });
      const errors = [...(await vs.getCompilationInfo()).messages, ...(await fs.getCompilationInfo()).messages]
        .filter(m => m.type === 'error').map(m => m.message);
      if (errors.length) throw Error(errors.join('; '));
      const pipeline = await device.createRenderPipelineAsync({ layout: 'auto',
        vertex: { module: vs, entryPoint: 'vs_main' },
        fragment: { module: fs, entryPoint: 'fs_main', targets: [{ format: 'rgba8unorm' }] },
        primitive: { topology: 'point-list' } });
      const texture = device.createTexture({ size: [1, 1], format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      const out = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: texture.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }] });
      pass.setPipeline(pipeline); pass.draw(1); pass.end();
      encoder.copyTextureToBuffer({ texture }, { buffer: out, bytesPerRow: 256 }, { width: 1, height: 1 });
      device.queue.submit([encoder.finish()]);
      await out.mapAsync(GPUMapMode.READ);
      const result = Array.from(new Uint8Array(out.getMappedRange(), 0, 4));
      const error = await device.popErrorScope();
      return { limit: device.limits.maxInterStageShaderVariables, result, error: error?.message, lost };
    })()`;
    const response = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, sessionId);
    console.log(JSON.stringify(response));
    const value = response.result?.value;
    if (response.exceptionDetails || JSON.stringify(value?.result) !== '[64,191,0,255]' || value?.error || value?.lost) {
      process.exitCode = 1;
    }
  } finally {
    ws?.close(); proc.kill(); server.close();
    await sleep(500);
    fs.rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
