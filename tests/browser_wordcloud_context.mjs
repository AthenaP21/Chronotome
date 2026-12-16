// Optional real-browser check: node tests/browser_wordcloud_context.mjs /path/to/chrome
import {execFile} from 'node:child_process';
import {mkdtempSync,readFileSync,rmSync} from 'node:fs';
import {createServer} from 'node:http';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {promisify} from 'node:util';

async function check() {
  const assert = (ok, message) => { if (!ok) throw Error(message); };
  const received = (iframe, type) => new Promise(resolve => {
    function listener(event) {
      if (event.source !== iframe.contentWindow || event.data?.type !== type) return;
      removeEventListener('message', listener);
      resolve(event.data);
    }
    addEventListener('message', listener);
  });
  const mount = async (slot, word, color, selected = null) => {
    const frame = document.createElement('iframe');
    frame.style.cssText = 'display:block;width:120px;height:120px;border:0';
    const ready = received(frame, 'streamlit:componentReady');
    frame.src = '/component';
    slot.replaceChildren(frame);
    await ready;
    const bitmap = document.createElement('canvas');
    bitmap.width = bitmap.height = 8;
    const ctx = bitmap.getContext('2d');
    ctx.fillStyle = color;
    ctx.fillRect(0, 0, 8, 8);
    const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="100pt" height="100pt" viewBox="0 0 100 100"><image id="chronotome-wordcloud-image" x="10" y="-20" width="80" height="60" transform="scale(1 -1) translate(0 -60)" href="' + bitmap.toDataURL() + '"/></svg>';
    const render = choice => new Promise(resolve => {
      // The component's listener is registered first. Wait until it has applied this render.
      frame.contentWindow.addEventListener('message', resolve, {once:true});
      frame.contentWindow.postMessage({type:'streamlit:render',
        args:{svg,regions:[[word,.25,.25,.5,.5]],selected:choice}}, location.origin);
    });
    await render(selected);
    return {frame, render, word};
  };
  async function inspect({frame, word}, pressed) {
    const doc = frame.contentDocument, img = doc.querySelector('#image');
    // The broken-image icon can leave the overlay buttons in the DOM.
    await img.decode();
    const box = img.getBoundingClientRect();
    assert(img.naturalWidth > 0 && img.naturalHeight > 0 && box.width && box.height, 'Missing cloud image: ' + word);
    const b = doc.querySelector('button');
    assert(b.getAttribute('aria-label') === word && b.getAttribute('aria-pressed') === String(pressed), 'Wrong selected word: ' + word);
    assert(b.style.left === '30%' && b.style.top === '35%' && b.style.width === '40%' && b.style.height === '30%', 'Misaligned term overlay');
    assert(doc.elementFromPoint(box.x + .5 * box.width, box.y + .5 * box.height) === b, 'Term not clickable');
    return b;
  }
  async function click(cloud, pressed, expected) {
    const b = await inspect(cloud, pressed);
    const value = received(cloud.frame, 'streamlit:setComponentValue');
    b.click();
    assert((await value).value === expected, 'Unexpected click value for ' + cloud.word);
  }
  try {
    const first = document.getElementById('first'), second = document.getElementById('second');
    let upper = await mount(first, 'transit', 'navy'), lower = await mount(second, 'transit depth', 'teal');
    await click(upper, false, 'transit');
    await upper.render('transit');
    await lower.render(null);
    await inspect(upper, true);
    await inspect(lower, false);
    lower = await mount(second, 'transit depth', 'teal');
    await click(lower, false, 'transit depth');
    await lower.render('transit depth');
    upper = await mount(first, 'transit', 'navy', 'transit');
    await click(upper, true, '');
    await upper.render(null);
    await lower.render('transit depth');
    await inspect(upper, false);
    await inspect(lower, true);
    await click(upper, false, 'transit');
    document.body.dataset.result = 'passed';
  } catch (error) {
    document.body.dataset.error = error.message;
  }
}

const root = new URL('../chronotome_ui/wordcloud_component/',import.meta.url);
const files = new Map([
  ['/', ['text/html','<!doctype html><body><div id="first"></div><div id="second"></div><script src="/check.js"></script>']],
  ['/component', ['text/html',readFileSync(new URL('index.html',root))]],
  ['/cloud.js', ['text/javascript',readFileSync(new URL('cloud.js',root))]],
  ['/check.js', ['text/javascript',`(${check.toString()})();`]],
]);
const server = createServer((req,res) => {
  const file = files.get(req.url);
  if (!file) { res.writeHead(404).end(); return; }
  res.writeHead(200, {'Content-Type':file[0]}).end(file[1]);
});
const profile = mkdtempSync(join(tmpdir(),'chronotome-cloud-dom-'));
try {
  await new Promise((ok,fail) => server.once('error', fail).listen(0,'127.0.0.1',ok));
  const {stdout} = await promisify(execFile)(process.argv[2] || 'google-chrome', ['--headless','--disable-background-networking',
    '--disable-extensions','--no-first-run','--window-size=420,650',`--user-data-dir=${profile}`,
    '--virtual-time-budget=7000','--dump-dom',`http://127.0.0.1:${server.address().port}/`],{encoding:'utf8',timeout:25000});
  if (!stdout.includes('data-result="passed"')) throw Error(stdout.match(/data-error="([^"]*)"/)?.[1] || 'Two-cloud check did not finish');
  console.log('Both images decoded; word selection, deselection and iframe remount passed.');
} finally {
  server.close();
  rmSync(profile,{recursive:true,force:true});
}
