// Optional real-pointer test: node tests/browser_term_map.mjs /path/to/chrome
import {spawn} from 'node:child_process';
import {mkdtempSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import assert from 'node:assert/strict';

const profile = mkdtempSync(join(tmpdir(), 'chronotome-vos-browser-'));
const browser = spawn(process.argv[2] || 'google-chrome', ['--headless', '--disable-background-networking',
  '--no-first-run', '--disable-extensions', '--remote-debugging-pipe', '--user-data-dir=' + profile],
  {stdio:['ignore','ignore','inherit','pipe','pipe']});
const waiting = new Map(); let seq = 0, pending = '', sessionId;
const closed = new Promise(resolve => browser.once('close', () => {
  for (const task of waiting.values()) task.reject(Error('Chrome closed before the browser check completed'));
  resolve();
}));
browser.stdio[4].setEncoding('utf8').on('data', data => {
  const packets = (pending + data).split('\0'); pending = packets.pop();
  for (const packet of packets) {
    const msg = JSON.parse(packet), call = waiting.get(msg.id);
    if (call) { waiting.delete(msg.id); msg.error ? call.reject(Error(msg.error.message)) : call.resolve(msg.result); }
  }
});
function call(method, params={}, page=true) {
  return new Promise((resolve,reject) => {
    const id = ++seq; waiting.set(id, {resolve,reject});
    browser.stdio[3].write(JSON.stringify({id,method,params,sessionId:page ? sessionId : undefined}) + '\0');
  });
}
const evaluate = async expression => {
  const result = await call('Runtime.evaluate', {expression, awaitPromise:true, returnByValue:true});
  if (result.exceptionDetails) throw Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
  return result.result.value;
};
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const target = async selector => evaluate(`(() => {const r=document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect();
  return {x:r.x+r.width/2,y:r.y+r.height/2};})()`);
const down = p => call('Input.dispatchMouseEvent', {type:'mousePressed', ...p, button:'left', clickCount:1});
const up = p => call('Input.dispatchMouseEvent', {type:'mouseReleased', ...p, button:'left', clickCount:1});
const watchdog = setTimeout(() => browser.kill(), 20000);
try {
  const {targetId} = await call('Target.createTarget',{url:'about:blank'},false);
  ({sessionId} = await call('Target.attachToTarget',{targetId,flatten:true},false));
  const url = new URL('../chronotome_ui/term_map_component/index.html', import.meta.url).href;
  await call('Page.navigate',{url});
  for (let i=0; i<50 && !(await evaluate("!!document.querySelector('#map-viewport') && document.readyState==='complete'")); i++) await pause(40);
  await evaluate(`window.values=[]; window.addEventListener('message',e=>{
    if(e.data?.type==='streamlit:setComponentValue')values.push(e.data.value)});
    window.args={terms:['exoplanets','transit spectroscopy'],svg:'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 80"><circle id="vos-flat-node-0" cx="50" cy="40" r="6"/><g id="vos-term-label-1"><text x="64" y="46">transit…</text></g></svg>'};
    window.render=()=>postMessage({type:'streamlit:render',args},'*'); render();`);
  await pause(80);
  await evaluate("document.querySelector('#zoom-in').click()");
  const view = await evaluate("document.querySelector('svg').getAttribute('viewBox')");
  for (const [selector, term] of [['#vos-term-label-1','transit spectroscopy'],['#vos-flat-node-0','exoplanets']]) {
    const p = await target(selector); await down(p); await up(p); await pause(50);
    assert.equal(await evaluate('values.at(-1)'), term, 'real click on label or node returns the full term');
  }
  await evaluate('render()'); await pause(50);
  assert.equal(await evaluate("document.querySelector('svg').getAttribute('viewBox')"), view, 'rerun preserves zoom');
  const p = await target('#vos-flat-node-0'), q = {x:p.x + 20, y:p.y};
  await down(p); await call('Input.dispatchMouseEvent',{type:'mouseMoved',...q,button:'left',buttons:1}); await up(q);
  await pause(50); assert.equal(await evaluate('values.length'),2,'panning must not select a term');
  assert.notEqual(await evaluate("document.querySelector('svg').getAttribute('viewBox')"),view,'drag pans zoomed map');
  await evaluate("document.querySelector('#fit-map').click()");
  assert.equal(await evaluate("document.querySelector('#zoom-level').value"),'100%');
  console.log('VOS node/label selection, drag, fit and rerun checks passed.');
} finally {
  clearTimeout(watchdog);
  browser.kill(); await closed;
  rmSync(profile,{recursive:true,force:true});
}
