'use strict';
// Run the synthetic Wasm64 queue fixture through the real loader and WebGPU worker.
// Usage: node check_sparse_queue.cjs REPO_ROOT RUNTIME_DIR CHROME [default|low] [--expect-missing-write]
// RUNTIME_DIR contains runtime.js/runtime.wasm linked from wasm_sparse_queue_transport.cpp.
// From the repo root with an activated Emscripten 4.0.10 SDK and Node 24+:
//   emcmake cmake -S runtime -B "$PG6_BUILD_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Release -DPLAYGTA6_WASM_TESTS=ON -DPLAYGTA6_OPUS=OFF
//   cmake --build "$PG6_BUILD_DIR" --target playgta6_core --parallel 4
//   mkdir -p "$PG6_OUT_DIR"
//   em++ -DPLAYGTA6_PROCESS_GUEST_SPACE_SIZE=4294967296ULL -I runtime -O3 -DNDEBUG -std=c++20 -pthread -sMEMORY64=1 -fexceptions -sPTHREAD_POOL_SIZE=4 -sMODULARIZE=1 -sEXPORT_NAME=createRuntimeModule -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=16GB -Wl,--wrap=sbrk -sENVIRONMENT=worker -sERROR_ON_UNDEFINED_SYMBOLS=0 -lexports.js tests/wasm_sparse_queue_transport.cpp "$PG6_BUILD_DIR/libplaygta6_core.a" -o "$PG6_OUT_DIR/runtime.js"
// Then run with default and low. For the negative control, build to a separate
// output directory with -DPG6_SYNTHETIC_DROP_WRITE and pass --expect-missing-write.
// The low request exercises the loader profile path; it does not measure its limits.
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const {spawn} = require('node:child_process');
const [repoArg, distArg, chrome, profile = 'default', negativeArg] = process.argv.slice(2);
if (!repoArg || !distArg || !chrome || !['default', 'low'].includes(profile) ||
    (negativeArg && negativeArg !== '--expect-missing-write')) throw Error('invalid arguments');
const repo = path.resolve(repoArg), dist = path.resolve(distArg);
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function main() {
  const server = http.createServer((req, res) => {
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    res.setHeader('Cache-Control', 'no-store');
    const pathname = new URL(req.url, 'http://localhost').pathname;
    let file;
    if (pathname === '/') file = path.join(__dirname, 'wasm_sparse_queue.html');
    else if (pathname === '/base/loader.js') file = path.join(repo, 'web/loader.js');
    else if (/^\/base\/workers\/[\w.-]+\.js$/.test(pathname)) file = path.join(repo, 'web/workers', path.basename(pathname));
    else if (/^\/base\/dist\/runtime\.(js|wasm)$/.test(pathname)) file = path.join(dist, path.basename(pathname));
    if (!file || !fs.existsSync(file)) { res.writeHead(404).end(); return; }
    res.setHeader('Content-Type', file.endsWith('.wasm') ? 'application/wasm' : file.endsWith('.js') ? 'application/javascript' : 'text/html');
    fs.createReadStream(file).pipe(res);
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const chromeProfile = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-sparse-queue-'));
  const browser = spawn(chrome, ['--headless=new', '--no-first-run', '--disable-background-networking',
    '--remote-debugging-port=0', '--user-data-dir=' + chromeProfile, 'about:blank'], {stdio: 'ignore'});
  let ws;
  try {
    let port;
    for (let i = 0; i < 150 && !port; ++i) {
      if (browser.exitCode !== null) throw Error('Chrome exited');
      try { port = fs.readFileSync(path.join(chromeProfile, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch {}
      await sleep(100);
    }
    if (!port) throw Error('DevTools timeout');
    const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    ws = new WebSocket(version.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
    let id = 0;
    const pending = new Map();
    ws.onmessage = event => {
      const message = JSON.parse(event.data), pair = pending.get(message.id);
      if (!pair) return;
      pending.delete(message.id);
      message.error ? pair[1](Error(JSON.stringify(message.error))) : pair[0](message.result);
    };
    const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
      const request = ++id; pending.set(request, [resolve, reject]);
      ws.send(JSON.stringify({id: request, method, params, ...(sessionId ? {sessionId} : {})}));
    });
    const url = `http://127.0.0.1:${server.address().port}/?variant=base&profile=${profile}&negative=${negativeArg ? 1 : 0}`;
    const {targetId} = await send('Target.createTarget', {url});
    const {sessionId} = await send('Target.attachToTarget', {targetId, flatten: true});
    await send('Runtime.enable', {}, sessionId);
    let result;
    for (let i = 0; i < 600; ++i) {
      const response = await send('Runtime.evaluate', {expression: 'window.result || null', returnByValue: true}, sessionId);
      if (response.result.value) { result = response.result.value; break; }
      await sleep(100);
    }
    console.log(JSON.stringify({browser: version.Browser, result: result || {error: 'timeout'}}));
    if (!result || result.correct !== true || Boolean(result.negativeControl) !== Boolean(negativeArg)) {
      throw Error('synthetic queue run failed');
    }
  } finally {
    ws?.close(); browser.kill(); await sleep(500); server.close();
    fs.rmSync(chromeProfile, {recursive: true, force: true, maxRetries: 5, retryDelay: 100});
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
