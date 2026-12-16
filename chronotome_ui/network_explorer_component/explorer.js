/* Local Streamlit v1 component. Use the exported Matplotlib paths, not a second layout. */
(() => {
  'use strict';
  const chart = document.getElementById('chart'), picker = document.getElementById('links');
  const legend = document.getElementById('legend'), detail = document.getElementById('detail');
  const tip = document.getElementById('link-tip'), tipPair = document.getElementById('tip-pair'),
    tipMetric = document.getElementById('tip-metric');
  const ns = 'http://www.w3.org/2000/svg';
  const origin = document.referrer ? new URL(document.referrer).origin : '*';
  const send = (type, data = {}) => parent.postMessage({isStreamlitMessage: true, type, ...data}, origin === 'null' ? '*' : origin);
  let frameHeight = 0;
  const resize = () => {
    const height = Math.ceil(document.querySelector('main').getBoundingClientRect().height + 2);
    if (height !== frameHeight) { frameHeight = height; send('streamlit:setFrameHeight', {height}); }
  };
  new ResizeObserver(resize).observe(document.querySelector('main'));

  const changes = {
    gained: ['Only in B', '#00745b', 'solid'], lost: ['Only in A', '#ab4815', 'dashed'],
    stronger: ['Higher share in B', '#0069a6', 'solid'], weaker: ['Lower share in B', '#934581', 'dashed'],
    stable: ['Same share', '#727779', 'solid'], unknown: ['Share not comparable', '#727779', 'dotted'],
  };
  const highlights = {
    up: ['Larger share in the later period', '#0072b2', 'solid'],
    down: ['Smaller share in the later period', '#b54b00', 'dashed'],
  };
  const direction = e => e.b * totals[0] > e.a * totals[1] ? 'up' : 'down';
  let previousSvg, paths, visible = new Map(), selectedId = '', hoverId = '', view = 'all', totals = [0, 0], periodLabels = [];
  const rate = (count, total) => total > 0 ? (100 * count / total).toLocaleString(undefined, {maximumFractionDigits:2}) : '—';
  const classify = e => {
    if (!totals[0] || !totals[1]) return 'unknown';
    if (!e.a) return 'gained';
    if (!e.b) return 'lost';
    const delta = e.b * totals[0] - e.a * totals[1];
    return delta === 0 ? 'stable' : delta > 0 ? 'stronger' : 'weaker';
  };
  const shared = count => `${count} shared paper${count === 1 ? '' : 's'}`;
  const period = (e, k) => {
    const i = k === 'a' ? 0 : 1, label = periodLabels[i];
    return `Period ${k.toUpperCase()}${label ? ' (' + label + ')' : ''}: ${shared(e[k])} (${rate(e[k], totals[i])} per 100 papers)`;
  };
  const describe = e => view === 'all' || view.startsWith('backbone') ? `All years: ${shared(e.count)}`
    : view === 'highlights' ? `${highlights[direction(e)][0]} · ${period(e, 'a')} · ${period(e, 'b')}`
    : view === 'change' ? `${changes[classify(e)][0]} · ${period(e, 'a')} · ${period(e, 'b')}`
    : period(e, view);
  const pair = e => `${e.u} ↔ ${e.v}`;
  const postValue = id => send('streamlit:setComponentValue', {value:id, dataType:'json'});

  function paint(id) {
    const item = visible.get(id);
    if (item) item.halo.style.opacity = id === selectedId ? '.72' : id === hoverId ? '.45' : '0';
  }
  function hideTip() {
    const old = hoverId;
    hoverId = ''; tip.hidden = true; paint(old);
  }
  function preview(event) {
    if (event.pointerType === 'touch') return;
    const fallback = event.target.dataset?.link;
    if (!visible.has(fallback)) { hideTip(); return; }
    const id = nearestLink(event, fallback), e = visible.get(id).e;
    if (id !== hoverId || tip.hidden) {
      const old = hoverId; hoverId = id; paint(old); paint(id);
      tipPair.textContent = pair(e);
      tipMetric.textContent = describe(e).replaceAll(' · ', '\n');
      tip.hidden = false;
    }
    const gap = 14, margin = 6, w = tip.offsetWidth, h = tip.offsetHeight;
    const x = event.clientX + gap + w <= window.innerWidth ? event.clientX + gap : event.clientX - gap - w;
    const y = event.clientY + gap + h <= window.innerHeight ? event.clientY + gap : event.clientY - gap - h;
    tip.style.left = Math.max(margin, Math.min(window.innerWidth - w - margin, x)) + 'px';
    tip.style.top = Math.max(margin, Math.min(window.innerHeight - h - margin, y)) + 'px';
  }
  chart.addEventListener('pointermove', preview);
  chart.addEventListener('pointerleave', hideTip);
  chart.addEventListener('pointercancel', hideTip);
  document.addEventListener('keydown', event => { if (event.key === 'Escape') hideTip(); });

  // Only graphics emitted by Matplotlib are needed. Keep text as text, local glyph references
  // and the embedded PNG watermark; never adopt executable markup or external resources.
  function safeSvg(xml) {
    const svg = new DOMParser().parseFromString(xml, 'image/svg+xml').documentElement;
    if (svg.localName !== 'svg' || svg.namespaceURI !== ns) throw new Error('Invalid network SVG');
    const tags = new Set('svg g defs clipPath path circle ellipse rect line polygon polyline text tspan use image title desc pattern linearGradient radialGradient stop'.split(' '));
    const localRef = /^#[\w:.-]+$/;
    for (const el of [svg, ...svg.querySelectorAll('*')]) {
      if (!tags.has(el.localName) || el.namespaceURI !== ns) { el.remove(); continue; }
      for (const attr of [...el.attributes]) {
        const name = attr.localName.toLowerCase(), val = attr.value.trim();
        if (/^on/.test(name) || name === 'base' || (name === 'href' && !localRef.test(val) &&
            !(el.localName === 'image' && /^data:image\/png;base64,[\sA-Za-z0-9+/=]+$/.test(val))) ||
            (/url\s*\(/i.test(val) && /url\s*\(/i.test(val.replace(/url\(\s*#[\w:.-]+\s*\)/gi,''))) ||
            (name === 'style' && /[\\@]|image-set\s*\(|var\s*\(/i.test(val))) el.removeAttributeNode(attr);
      }
    }
    return document.importNode(svg, true);
  }
  function choose(id, notify) {
    const old = selectedId;
    selectedId = visible.has(id) ? id : '';
    const item = visible.get(selectedId);
    picker.value = selectedId;
    paint(old); paint(selectedId);
    detail.textContent = item ? `${pair(item.e)} · ${describe(item.e)}` : '';
    if (notify) postValue(selectedId);
  }
  picker.addEventListener('change', () => choose(picker.value, true));
  function key(label, color, dash) {
    const item = document.createElement('span'), swatch = document.createElement('span');
    item.className = 'key'; swatch.className = 'swatch';
    swatch.style.borderColor = color; swatch.style.borderTopStyle = dash;
    item.append(swatch, document.createTextNode(label)); legend.append(item);
  }
  function focusInstitutions(edges) {
    const focused = view === 'highlights';
    for (const el of chart.querySelectorAll('#ct-network-title,#ct-network-legend,#ct-network-colorbar'))
      el.classList.toggle('ct-hidden', focused);
    const ids = new Set(), active = new Set();
    const mapped = focused && edges.every(e => [e.ui,e.vi].every(n => Number.isInteger(n) && n >= 0));
    if (mapped) for (const e of edges) for (const n of [e.ui,e.vi]) {
      ids.add(n);
      if (e.rank) active.add(n);
    }
    for (const label of chart.querySelectorAll('[id^="ct-label-"],[id^="ct-leader-"]')) {
      const index = Number(label.id.split('-').pop());
      label.classList.toggle('ct-muted-label', mapped && ids.has(index) && !active.has(index));
    }
    // A scatter collection may contain paths directly or <use> instances of a shape in <defs>.
    const markers = [...chart.querySelectorAll('#ct-network-nodes :is(path,use,circle)')]
      .filter(el => !el.closest('defs,clipPath'));
    markers.forEach((el, i) => el.classList.toggle('ct-muted-node',
      mapped && markers.length === ids.size && ids.has(i) && !active.has(i)));
  }
  function render({svg, edges, selected, view: nextView, totals: nextTotals, periodLabels: labels}, theme) {
    hideTip();
    view = nextView; totals = nextTotals; periodLabels = labels || [];
    if (theme) for (const [key, value] of Object.entries({text: theme.textColor, bg: theme.backgroundColor, surface: theme.secondaryBackgroundColor}))
      document.documentElement.style.setProperty(`--${key}`, value);
    for (const {hit, halo} of visible.values()) { hit.remove(); halo.remove(); }
    visible = new Map();
    const firstRender = previousSvg === undefined;
    if (svg !== previousSvg) {
      const root = safeSvg(svg);
      chart.replaceChildren(root); previousSvg = svg; paths = new Map();
      for (const name of ['ct-edges-weak', 'ct-edges-strong']) {
        const group = root.querySelector(`#${name}`);
        paths.set(name, group ? [...group.children].filter(el => el.localName === 'path').map(el => [el, el.getAttribute('style')]) : []);
      }
    }
    for (const el of chart.querySelectorAll('[id^="ct-legend-edge-"]')) el.style.display = view === 'all' ? '' : 'none';
    focusInstitutions(edges);
    // The short reading key belongs above the highlighted links, not a screen below them.
    const overlay = view === 'highlights' || view.startsWith('backbone');
    if (overlay) chart.before(legend); else chart.after(legend);
    legend.replaceChildren(); picker.replaceChildren(new Option('Choose a collaboration link…',''));
    const categories = new Set();
    const max = (view === 'a' || view === 'b') ? edges.reduce((m, e) => Math.max(m, e.a, e.b), 0) : 0;
    for (const e of edges) {
      const entry = paths.get(e.group)?.[e.index];
      if (!entry) continue;
      const [line, original] = entry;
      if (original === null) line.removeAttribute('style'); else line.setAttribute('style', original);
      if (overlay && !e.rank) {
        if (view === 'backbone') { line.style.display = 'none'; continue; }
        // Keep the original all-years geometry behind the change overlay,
        // including links outside both periods. Only highlights get hit targets.
        line.style.stroke = '#858585'; line.style.strokeWidth = '.65'; line.style.strokeOpacity = '.22';
        line.style.strokeDasharray = 'none'; line.style.pointerEvents = 'none';
        continue;
      }
      if ((view === 'change' && !e.a && !e.b) ||
          ((view === 'a' || view === 'b') && !e[view])) {
        line.style.display = 'none'; continue;
      }
      if (view.startsWith('backbone')) {
        line.style.stroke = '#0069a6'; line.style.strokeWidth = '2'; line.style.strokeOpacity = '.9';
      } else if (view === 'change' || view === 'highlights') {
        const focused = view === 'highlights', category = focused ? direction(e) : classify(e);
        const [,color,dash] = (focused ? highlights : changes)[category]; categories.add(category);
        line.style.stroke = color; line.style.strokeWidth = focused ? '2.3' : '1.6';
        line.style.strokeOpacity = focused ? '.95' : '.82';
        line.style.strokeDasharray = dash === 'solid' ? 'none' : dash === 'dashed' ? '5 2.5' : '1.5 2';
      } else if (view !== 'all') {
        line.style.stroke = '#355d89'; line.style.strokeWidth = String(.65 + 2.6 * Math.sqrt(e[view] / max)); line.style.strokeOpacity = '.72';
      }
      const clone = () => {const p = line.cloneNode(false); p.removeAttribute('id'); p.removeAttribute('style'); return p;};
      const hit = clone(), halo = clone();
      halo.setAttribute('style','pointer-events:none;fill:none;stroke:#174a68;stroke-width:3;opacity:0;vector-effect:non-scaling-stroke');
      hit.setAttribute('style','cursor:pointer;fill:none;stroke:transparent;stroke-width:10;pointer-events:stroke;vector-effect:non-scaling-stroke');
      hit.dataset.link = e.id;
      // Appending within the original edge layer preserves its transforms, clipping and z-order below the nodes.
      line.parentNode.append(halo, hit);
      hit.addEventListener('click', event => choose(nearestLink(event, e.id), true));
      visible.set(e.id, {e, hit, halo});
    }
    const options = [...visible.values()].map(x=>x.e).sort((a,b) =>
      (overlay ? a.rank - b.rank : 0) || pair(a).localeCompare(pair(b)) || a.id.localeCompare(b.id));
    const labelCounts = new Map();
    for (const e of options) labelCounts.set(pair(e), (labelCounts.get(pair(e)) || 0) + 1);
    for (const e of options) {
      const name = pair(e) + (labelCounts.get(pair(e)) > 1 ? ` [${e.id}]` : '');
      picker.add(new Option(view === 'highlights' ? `${e.rank}. ${name}` : `${name} · ${describe(e)}`, e.id));
    }
    picker.disabled = !visible.size;
    const contextOnly = overlay && !visible.size;
    picker.closest('.controls').hidden = contextOnly;
    const help = document.getElementById('map-help');
    help.hidden = contextOnly;
    help.textContent = overlay ? 'Hover over a highlighted link for counts. Click it to see its papers.'
      : 'Hover over a link for counts. Click or select a link to see its papers.';
    if (overlay) {
      if (view.startsWith('backbone') && visible.size) key('Highlighted links', '#0069a6', 'solid');
      if (view === 'highlights') for (const category of Object.keys(highlights)) { if (categories.has(category)) key(...highlights[category]); }
      if (view !== 'backbone' && edges.some(e => !e.rank)) key('Other links on the all-years map', '#c8c8c8', 'solid');
    } else if (view !== 'all') {
      if (view === 'change') for (const category of Object.keys(changes)) { if (categories.has(category)) key(...changes[category]); }
      else if (visible.size) key(`Width: shared papers in ${view.toUpperCase()} (common scale)`, '#355d89', 'solid');
      const note = document.createElement('span');
      note.textContent = `${!visible.size ? 'No observed links. ' : ''}Eligible papers: A ${totals[0]}, B ${totals[1]}. Title, nodes and centrality: all years.`;
      legend.append(note);
    }
    // A Streamlit rerun may still carry the preceding choice in its render args.
    // After mounting, the browser's last click (including clearing it) wins.
    const desired = firstRender ? selected : selectedId;
    choose(desired, Boolean(desired && !visible.has(desired)));
    resize();
  }

  // Adjacent narrow lines can share a hit corridor. Use the nearest centreline to
  // the pointer; the keyboard selector remains available for exact intersections.
  function nearestLink(event, fallback) {
    if (event.type === 'click' && event.detail === 0) return fallback;
    const {clientX:x, clientY:y} = event;
    let best = fallback, distance = 25;
    // Inspect only hits under the pointer, not every edge for each mouse move.
    for (const hit of document.elementsFromPoint(x, y)) {
      const id = hit.dataset?.link;
      if (!visible.has(id)) continue;
      const matrix = hit.getScreenCTM(); if (!matrix) continue;
      const p = hit.getPointAtLength(0).matrixTransform(matrix), q = hit.getPointAtLength(hit.getTotalLength()).matrixTransform(matrix);
      const dx=q.x-p.x, dy=q.y-p.y, t=Math.max(0,Math.min(1, ((x-p.x)*dx+(y-p.y)*dy)/(dx*dx+dy*dy || 1)));
      const d=(x-p.x-t*dx)**2+(y-p.y-t*dy)**2;
      if (d < distance || (d === distance && id === fallback)) { best = id; distance = d; }
    }
    return best;
  }
  window.addEventListener('message', event => {
    if (event.source !== parent || (origin !== '*' && event.origin !== origin) || event.data?.type !== 'streamlit:render') return;
    render(event.data.args, event.data.theme);
  });
  send('streamlit:componentReady', {apiVersion:1});
})();
