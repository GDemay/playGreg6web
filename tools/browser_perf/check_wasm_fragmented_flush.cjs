'use strict';
const fs=require('fs'),http=require('http'),os=require('os'),path=require('path'),{spawn}=require('child_process');
// Run original synthetic Wasm64 test binaries in headless Chrome; no game data.
// With --gpu or --transport, both roots are required to serve the real loader/worker modules.
const [baseDir, candidateDir, chrome, gpuFlag, baseRoot, candidateRoot, profileArg] = process.argv.slice(2);
if (!baseDir || !candidateDir || !chrome) throw Error('Provide BASE_DIR CANDIDATE_DIR CHROME');
const gpu = gpuFlag === '--gpu';
const transport = gpuFlag === '--transport';
if (gpuFlag && ((!gpu && !transport) || !baseRoot || !candidateRoot)) throw Error('Use --gpu or --transport BASE_ROOT CANDIDATE_ROOT');
if (profileArg && (!transport || !['default', 'low'].includes(profileArg))) throw Error('Transport profile must be default or low');
const dirs={base:path.resolve(baseDir),candidate:path.resolve(candidateDir)};
const roots=(gpu || transport) ? {base:path.resolve(baseRoot),candidate:path.resolve(candidateRoot)} : null;
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function main(){
 const server=http.createServer((req,res)=>{
  res.setHeader('Cross-Origin-Opener-Policy','same-origin');res.setHeader('Cross-Origin-Embedder-Policy','require-corp');res.setHeader('Cache-Control','no-store');
  const u=new URL(req.url,'http://localhost');
  if(u.pathname==='/'){const variant=u.searchParams.get('variant');if(!dirs[variant]){res.writeHead(400).end();return;}
   res.setHeader('Content-Type','text/html');
   if(gpu || transport)res.end(fs.readFileSync(path.join(__dirname,transport ? 'wasm_fragmented_queue.html' : 'wasm_fragmented_gpu.html')));
   else res.end(`<!doctype html><script>var Module={arguments:['64','8','fragmented'],print:(v)=>{try{window.result=JSON.parse(v)}catch{}},printErr:(v)=>console.error(v),onAbort:(x)=>window.result={error:String(x)}};<\/script><script src="/${variant}/test_fragmented_buffer_flush.js"><\/script>`);return;}
  const worker=u.pathname.match(/^\/(base|candidate)\/workers\/([\w.-]+\.js)$/);
  if(worker && (gpu || transport)){const file=path.join(roots[worker[1]],'web/workers',worker[2]);if(!fs.existsSync(file)){res.writeHead(404).end();return;}
   res.setHeader('Content-Type','application/javascript');fs.createReadStream(file).pipe(res);return;}
  const loader=u.pathname.match(/^\/(base|candidate)\/loader\.js$/);
  if(loader && transport){const file=path.join(roots[loader[1]],'web/loader.js');if(!fs.existsSync(file)){res.writeHead(404).end();return;}
   res.setHeader('Content-Type','application/javascript');fs.createReadStream(file).pipe(res);return;}
  const runtime=u.pathname.match(/^\/(base|candidate)\/dist\/(runtime\.(?:js|wasm))$/);
  if(runtime && transport){const file=path.join(dirs[runtime[1]],runtime[2]);if(!fs.existsSync(file)){res.writeHead(404).end();return;}
   res.setHeader('Content-Type',file.endsWith('.wasm')?'application/wasm':'application/javascript');fs.createReadStream(file).pipe(res);return;}
  const match=u.pathname.match(/^\/(base|candidate)\/(test_fragmented_buffer_flush\.(?:js|wasm))$/);if(!match){res.writeHead(404).end();return;}
  const file=path.join(dirs[match[1]],match[2]);if(!fs.existsSync(file)){res.writeHead(404).end();return;}
  res.setHeader('Content-Type',match[2].endsWith('.wasm')?'application/wasm':'application/javascript');fs.createReadStream(file).pipe(res);
 });
 await new Promise(r=>server.listen(0,'127.0.0.1',r));
 const profile=fs.mkdtempSync(path.join(os.tmpdir(),'pg6-wasm-browser-'));
 const browser=spawn(chrome,['--headless=new','--no-first-run','--disable-background-networking','--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'],{stdio:'ignore'});let ws;
 try {
  let port;for(let i=0;i<150&&!port;i++){if(browser.exitCode!==null)throw Error('Chrome exited');try{port=fs.readFileSync(path.join(profile,'DevToolsActivePort'),'utf8').split('\n')[0]}catch{}await sleep(100)}if(!port)throw Error('DevTools timeout');
  const version=await(await fetch(`http://127.0.0.1:${port}/json/version`)).json();ws=new WebSocket(version.webSocketDebuggerUrl);await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});
  let id=0;const pending=new Map();ws.onmessage=e=>{const m=JSON.parse(e.data),p=pending.get(m.id);if(p){pending.delete(m.id);m.error?p[1](Error(JSON.stringify(m.error))):p[0](m.result)}};
  const send=(method,params={},sessionId)=>new Promise((r,j)=>{const i=++id;pending.set(i,[r,j]);ws.send(JSON.stringify({id:i,method,params,...(sessionId?{sessionId}:{})}))});
  const outputs=[];
  for(const variant of ['base','candidate']){
   const {targetId}=await send('Target.createTarget',{url:`http://127.0.0.1:${server.address().port}/?variant=${variant}&profile=${profileArg || 'default'}`});const {sessionId}=await send('Target.attachToTarget',{targetId,flatten:true});await send('Runtime.enable',{},sessionId);
   let result;for(let i=0;i<600;i++){const r=await send('Runtime.evaluate',{expression:'window.result || null',returnByValue:true},sessionId);if(r.result.value){result=r.result.value;break}await sleep(100)}
   console.log(JSON.stringify({variant,browser:version.Browser,result:result||{error:'timeout'}}));await send('Target.closeTarget',{targetId});
   if(!result || result.correct!==true)throw Error(`${variant}: Wasm fixture failed or timed out`);
   outputs.push(result);
  }
  for(const key of (transport ? ['marker','profile','bytes','flushes','uploadedBytes','compared_bytes'] : gpu ? ['bytes','flushes','uploadedBytes','compared_bytes','digest'] : ['bytes','flushes','written_bytes_per_flush','compared_bytes','digest']))
   if(outputs[0][key]!==outputs[1][key])throw Error(`Wasm fixture ${key} differs`);
 }finally{ws?.close();browser.kill();await sleep(500);server.close();fs.rmSync(profile,{recursive:true,force:true,maxRetries:5,retryDelay:100})}
}
main().catch(e=>{console.error(e);process.exitCode=1});
