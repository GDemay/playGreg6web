'use strict';
// Baseline repro only: serves original synthetic Wasm runtimes and production loader/worker files.
const fs = require('fs'), http = require('http'), os = require('os'), path = require('path');
const {spawn} = require('child_process');
const [mode, controlDir, forcedDir, chrome, root] = process.argv.slice(2);
if (!['order', 'sentinel'].includes(mode) || !controlDir || !forcedDir || !chrome || !root) {
  throw Error('Usage: browser.cjs order|sentinel CONTROL_DIR FORCED_DIR CHROME REPO_ROOT');
}
const dirs = {base: path.resolve(controlDir), candidate: path.resolve(forcedDir)};
const web = path.join(path.resolve(root), 'web');
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
async function main() {
  const server = http.createServer((request, response) => {
    response.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    response.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    response.setHeader('Cache-Control', 'no-store');
    const url = new URL(request.url, 'http://localhost');
    if (url.pathname === '/') {
      response.setHeader('Content-Type', 'text/html');
      response.end(fs.readFileSync(path.join(__dirname, `${mode}.html`)));
      return;
    }
    const match = url.pathname.match(/^\/(base|candidate)\/(.*)$/);
    if (!match || match[2].includes('..')) { response.writeHead(404).end(); return; }
    const file = match[2].startsWith('dist/')
      ? path.join(dirs[match[1]], match[2].slice(5)) : path.join(web, match[2]);
    if (!fs.existsSync(file) || !fs.statSync(file).isFile()) { response.writeHead(404).end(); return; }
    response.setHeader('Content-Type', file.endsWith('.wasm') ? 'application/wasm' :
      file.endsWith('.js') ? 'application/javascript' : 'application/json');
    if (mode === 'order' && match[1] === 'candidate' && match[2] === 'workers/wgpu_worker.js') {
      // Inject only a promise scheduling gate. GPU map and copy still run on the real device.
      response.end(fs.readFileSync(path.join(__dirname, 'force_first_map.js')) + '\n' + fs.readFileSync(file));
      return;
    }
    fs.createReadStream(file).pipe(response);
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-readback-probe-'));
  const browser = spawn(chrome, ['--headless=new', '--no-first-run', '--disable-background-networking',
    '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank'], {stdio: 'ignore'});
  let socket;
  try {
    let port;
    for (let i = 0; i < 150 && !port; ++i) {
      if (browser.exitCode !== null) throw Error('Chrome exited');
      try { port = fs.readFileSync(path.join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch {}
      await delay(100);
    }
    if (!port) throw Error('DevTools timeout');
    const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    socket = new WebSocket(version.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
    let id = 0; const pending = new Map();
    socket.onmessage = event => {
      const message = JSON.parse(event.data), item = pending.get(message.id);
      if (item) { pending.delete(message.id); message.error ? item[1](Error(JSON.stringify(message.error))) : item[0](message.result); }
    };
    const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
      const next = ++id; pending.set(next, [resolve, reject]); socket.send(JSON.stringify({id: next, method, params, sessionId}));
    });
    for (const variant of (mode === 'sentinel' ? ['base'] : ['base', 'candidate'])) {
      const {targetId} = await send('Target.createTarget', {url: `http://127.0.0.1:${server.address().port}/?variant=${variant}`});
      const {sessionId} = await send('Target.attachToTarget', {targetId, flatten: true});
      await send('Runtime.enable', {}, sessionId);
      let result;
      for (let i = 0; i < 600; ++i) {
        const value = await send('Runtime.evaluate', {expression: 'window.result || null', returnByValue: true}, sessionId);
        if (value.result.value) { result = value.result.value; break; }
        await delay(100);
      }
      console.log(JSON.stringify({variant, browser: version.Browser, result: result || {error: 'timeout'}}));
      await send('Target.closeTarget', {targetId});
      if (!result || result.correct !== true) throw Error(`${variant}: baseline reproduction failed`);
    }
  } finally {
    socket?.close(); browser.kill(); await delay(500); server.close();
    fs.rmSync(profile, {recursive: true, force: true, maxRetries: 5, retryDelay: 100});
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
