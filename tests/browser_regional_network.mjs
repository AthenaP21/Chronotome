// Optional local DOM regression: node tests/browser_regional_network.mjs /path/to/chrome
import {execFileSync} from 'node:child_process';
import {mkdtempSync, readFileSync, writeFileSync, copyFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';

function browserChecks() {
  const messages = [], pause = () => new Promise(resolve => setTimeout(resolve, 20));
  window.addEventListener('message', event => { if (event.data?.isStreamlitMessage) messages.push(event.data); });
  const edges = ['weak','strong'].map((type, i) => ({id:`${type}-0`, group:`ct-edges-${type}`, index:0,
    u:'<Institution A>', v:`B & ${i}`, ui:0, vi:1+i, count:4+i, a:i, b:2, rank:i}));
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 80"><g id="ct-edges-weak"><path d="M10 10 L90 50" style="stroke:#aaa"/></g><g id="ct-edges-strong"><path d="M10 65 L90 20" style="stroke:#666"/></g><g id="ct-network-legend"><g id="ct-legend-edge-strong-handle"/></g><g id="ct-network-nodes"><circle cx="10" cy="65" r="3"/><circle cx="90" cy="50" r="3"/><circle id="node" cx="90" cy="20" r="3"/></g><g id="ct-label-1"/><g id="ct-label-2"/></svg>`;
  const render = async (view, selected=null) => {
    window.postMessage({type:'streamlit:render',args:{edges,svg,view,totals:[10,10],periodLabels:['2011–2015','2016–2020'],selected}}, '*'); await pause();
  };
  const check = (test, label) => { if (!test) throw Error(label); };
  const ink = line => {
    const style = getComputedStyle(line);
    return Number(style.strokeOpacity) * Number(style.opacity);
  };
  const faintContext = line => {
    const style = getComputedStyle(line);
    const rgb = style.stroke.match(/[\d.]+/g)?.slice(0, 3).map(Number);
    return style.display !== 'none' && style.visibility === 'visible' && parseFloat(style.strokeWidth) > 0 &&
      ink(line) > 0 && ink(line) < .4 && rgb?.length === 3 && Math.max(...rgb) - Math.min(...rgb) <= 32;
  };
  (async () => {
    await render('all');
    const pick = document.querySelector('#links'), weak = document.querySelector('#ct-edges-weak'),
      strong = document.querySelector('#ct-edges-strong'), node = document.querySelector('#node');
    check(pick.options.length===3 && pick.labels[0].textContent==='Inspect a link','accessible alternative');
    const path = strong.firstElementChild, d = path.getAttribute('d'), weakPath = weak.firstElementChild,
      weakD = weakPath.getAttribute('d');
    const hit = strong.lastElementChild, p = hit.getPointAtLength(hit.getTotalLength()/3).matrixTransform(hit.getScreenCTM());
    const hover = () => {
      const h = strong.lastElementChild, at = h.getPointAtLength(h.getTotalLength()/3).matrixTransform(h.getScreenCTM());
      document.elementFromPoint(at.x,at.y).dispatchEvent(
        new PointerEvent('pointermove',{bubbles:true,pointerType:'mouse',clientX:at.x,clientY:at.y}));
    };
    const tip = document.querySelector('#link-tip');
    hover(); await pause();
    check(!tip.hidden && tip.textContent.includes('<Institution A>') && tip.textContent.includes('5 shared papers'),'local hover details and literal labels');
    check(getComputedStyle(tip).pointerEvents==='none' && document.elementFromPoint(p.x,p.y)===hit,'tooltip leaves link clickable');
    check(!messages.some(m=>m.type==='streamlit:setComponentValue') && !pick.value,'hover does not request papers');
    document.elementFromPoint(p.x,p.y).dispatchEvent(new MouseEvent('click',{bubbles:true,detail:1,clientX:p.x,clientY:p.y}));
    await pause();
    check(messages.at(-1)?.value==='strong-0' || messages.some(m=>m.value==='strong-0'),'click posts edge');
    check(pick.value==='strong-0','click syncs selector');
    pick.value='weak-0'; pick.dispatchEvent(new Event('change')); await pause();
    await render('all','strong-0');
    check(pick.value==='weak-0' && document.querySelector('#detail').textContent.includes('<Institution A>'),'rerun preserves newer selection and literal label');
    const beforeHover=messages.filter(m=>m.type==='streamlit:setComponentValue').length;
    hover(); await pause();
    check(pick.value==='weak-0' && messages.filter(m=>m.type==='streamlit:setComponentValue').length===beforeHover,'hover does not replace pinned selection');
    document.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape'}));
    check(tip.hidden,'Escape dismisses preview');
    await render('a','weak-0');
    check(weak.firstElementChild.style.display==='none' && pick.options.length===2 && pick.value==='','period A hides unobserved tie');
    hover();
    check(tip.textContent.includes('2011–2015') && tip.textContent.includes('1 shared paper (10 per 100 papers)'),'hover uses active period and scoped rate');
    await render('change');
    check(document.querySelector('#legend').textContent.includes('Only in B') && document.querySelector('#legend').textContent.includes('Higher share in B'),'change legend');
    check(document.querySelector('#ct-legend-edge-strong-handle').style.display==='none','all-year edge legend suppressed');
    check(path.getAttribute('d')===d && node===document.querySelector('#node') && node.getAttribute('cx')==='90','same geometry across periods');
    await render('highlights');
    const label1 = document.querySelector('#ct-label-1'), label2 = document.querySelector('#ct-label-2'),
      mutedNode = document.querySelector('#ct-network-nodes').children[1], drawnLegend = document.querySelector('#ct-network-legend');
    check(pick.options.length===2 && pick.options[1].value==='strong-0' &&
          !weak.querySelector('[data-link]') && faintContext(weakPath) &&
          ink(path) > ink(weakPath) && weakPath.getAttribute('d') === weakD,
          'unranked tie remains faint in its original place; only ranked tie is interactive');
    check(document.querySelector('#legend').nextElementSibling.id==='chart' &&
          document.querySelector('#legend').textContent.includes('Larger share in the later period') &&
          getComputedStyle(drawnLegend).display==='none','focus legend above map replaces original legend');
    check(getComputedStyle(label2).display!=='none' &&
          Number(getComputedStyle(mutedNode).opacity) < Number(getComputedStyle(node).opacity),
          'highlighted institution label remains visible and context node is subdued');
    hover(); check(!tip.hidden && tip.textContent.includes('2011–2015') && tip.textContent.includes('2016–2020'),'focused hover shows concrete paper counts across periods');
    edges[0].a=3; edges[0].b=0; edges[0].rank=2;
    await render('highlights');
    check(pick.options[1].value==='strong-0' && pick.options[2].value==='weak-0','picker follows change rank, not alphabetical order');
    check(weak.firstElementChild.style.stroke!==path.style.stroke &&
          weak.firstElementChild.style.strokeDasharray!==path.style.strokeDasharray,'increases and decreases distinguished by color and line style');
    edges[0].rank=0; edges[0].a=0; edges[0].b=0; edges[1].rank=0;
    await render('highlights');
    check(faintContext(weakPath) && faintContext(path) && weakPath.getAttribute('d')===weakD &&
          path.getAttribute('d')===d && !document.querySelector('[data-link]') && pick.disabled,
          'without a standout, both original ties remain faint, including a tie outside these periods');
    await render('all');
    check(path.getAttribute('style')==='stroke:#666' && weak.firstElementChild.getAttribute('style')==='stroke:#aaa','all-year appearance restored');
    check(getComputedStyle(label1).display!=='none' && Number(getComputedStyle(mutedNode).opacity)===1 &&
          getComputedStyle(drawnLegend).display!=='none' && pick.options.length===3,'restore all labels, dots, legend and inspectable edges');
    document.body.dataset.check='passed';
  })().catch(error=>{document.body.dataset.check=String(error);});
}

const dir = mkdtempSync(join(tmpdir(), 'chronotome-network-dom-'));
try {
  const assets = new URL('../chronotome_ui/network_explorer_component/', import.meta.url);
  copyFileSync(new URL('explorer.js', assets), join(dir,'explorer.js'));
  writeFileSync(join(dir,'check.js'), `(${browserChecks.toString()})();`);
  const html = readFileSync(new URL('index.html',assets),'utf8');
  writeFileSync(join(dir,'check.html'), html.replace('</body>','<script src="check.js"></script></body>'));
  const output = execFileSync(process.argv[2] || 'google-chrome', ['--headless','--disable-background-networking',
    '--no-first-run','--disable-extensions',`--user-data-dir=${join(dir,'profile')}`,'--virtual-time-budget=4000',
    '--dump-dom',pathToFileURL(join(dir,'check.html')).href], {encoding:'utf8',timeout:25000});
  const status = output.match(/data-check="([^"]+)"/)?.[1];
  if (status !== 'passed') throw Error(status || 'Browser did not finish the regional network checks');
  console.log('Regional network browser checks passed.');
} finally { rmSync(dir,{recursive:true,force:true}); }
