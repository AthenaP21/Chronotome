// The component displays the figure that is downloaded, not a second map layout.
(() => {
  'use strict';
  const viewport = document.getElementById('map-viewport'), picker = document.getElementById('term');
  const zoomIn = document.getElementById('zoom-in'), zoomOut = document.getElementById('zoom-out');
  const origin = document.referrer ? new URL(document.referrer).origin : '*';
  const send = (type, data) => parent.postMessage({isStreamlitMessage:true, type, ...data}, origin === 'null' ? '*' : origin);
  let svg, previousSvg, bounds, zoom = 1, drag, terms = [];

  function setView(nextZoom, x, y) {
    if (!svg) return;
    zoom = Math.max(1, Math.min(24, nextZoom));
    const width = bounds.width / zoom, height = bounds.height / zoom;
    x = Math.max(bounds.x, Math.min(bounds.x + bounds.width - width, x));
    y = Math.max(bounds.y, Math.min(bounds.y + bounds.height - height, y));
    svg.setAttribute('viewBox', [x, y, width, height].join(' '));
    document.getElementById('zoom-level').value = Math.round(100 * zoom) + '%';
    zoomIn.disabled = zoom >= 24; zoomOut.disabled = zoom <= 1;
  }
  function zoomAt(factor, point) {
    if (!svg) return;
    const view = svg.viewBox.baseVal, next = Math.max(1, Math.min(24, zoom * factor));
    const anchor = point ?? {x:view.x + view.width / 2, y:view.y + view.height / 2};
    setView(next, anchor.x - (anchor.x - view.x) * zoom / next, anchor.y - (anchor.y - view.y) * zoom / next);
  }
  zoomIn.onclick = () => zoomAt(1.25);
  zoomOut.onclick = () => zoomAt(1/1.25);
  document.getElementById('fit-map').onclick = () => { if (bounds) setView(1, bounds.x, bounds.y); };
  function select(term) {
    picker.value = terms.includes(term) ? term : '';
    send('streamlit:setComponentValue', {value:picker.value, dataType:'json'});
  }
  picker.onchange = () => select(picker.value);
  viewport.addEventListener('wheel', event => {
    if (!svg || document.activeElement !== viewport) return;
    const matrix = svg.getScreenCTM(); if (!matrix) return;
    event.preventDefault();
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 120 : 1);
    zoomAt(Math.exp(-Math.max(-250, Math.min(250, delta)) * 0.002), point);
  }, {passive:false});
  viewport.addEventListener('pointerdown', event => {
    if (!svg || drag || event.button !== 0) return;
    viewport.focus({preventScroll:true});
    drag = {id:event.pointerId, x:event.clientX, y:event.clientY, startX:event.clientX, startY:event.clientY,
            moved:false, term:event.target.closest('[data-term]')?.dataset.term};
    viewport.setPointerCapture(event.pointerId);
  });
  viewport.addEventListener('pointermove', event => {
    if (!drag || event.pointerId !== drag.id) return;
    if (Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY) > 4) drag.moved = true;
    if (!drag.moved) return;
    viewport.classList.add('dragging');
    const matrix = svg.getScreenCTM(); if (!matrix?.a || !matrix.d) return;
    const view = svg.viewBox.baseVal;
    setView(zoom, view.x - (event.clientX - drag.x) / matrix.a, view.y - (event.clientY - drag.y) / matrix.d);
    drag.x = event.clientX; drag.y = event.clientY;
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    viewport.addEventListener(type, event => {
      if (!drag || event.pointerId !== drag.id) return;
      if (type === 'pointerup' && !drag.moved && drag.term !== undefined) select(terms[Number(drag.term)]);
      drag = null; viewport.classList.remove('dragging');
    });
  }
  viewport.addEventListener('keydown', event => {
    if (!svg || event.ctrlKey || event.metaKey || event.altKey) return;
    const view = svg.viewBox.baseVal;
    switch (event.key) {
      case '+': case '=': zoomAt(1.25); break;
      case '-': zoomAt(1/1.25); break;
      case '0': case 'Home': setView(1, bounds.x, bounds.y); break;
      case 'ArrowLeft': setView(zoom, view.x - view.width/8, view.y); break;
      case 'ArrowRight': setView(zoom, view.x + view.width/8, view.y); break;
      case 'ArrowUp': setView(zoom, view.x, view.y - view.height/8); break;
      case 'ArrowDown': setView(zoom, view.x, view.y + view.height/8); break;
      default: return;
    }
    event.preventDefault();
  });

  function render(args) {
    // Term selection reruns Python; do not reparse or reset a zoomed map on that rerun.
    if (previousSvg === args.svg) return;
    const root = new DOMParser().parseFromString(args.svg, 'image/svg+xml').documentElement;
    if (root.namespaceURI !== 'http://www.w3.org/2000/svg' || root.localName !== 'svg') return;
    // Only locally generated Matplotlib figures are passed in. Do not mount active elements.
    root.querySelectorAll('script,foreignObject,style,a,animate,set,animateTransform').forEach(el => el.remove());
    for (const el of [root, ...root.querySelectorAll('*')]) {
      for (const attr of Array.from(el.attributes)) {
        if (/^on/i.test(attr.localName) || (attr.localName === 'href'
            && !attr.value.startsWith('#') && !(el.localName === 'image' && attr.value.startsWith('data:image/png;base64,')))) {
          el.removeAttributeNode(attr);
        }
      }
    }
    previousSvg = args.svg; terms = args.terms;
    const saved = picker.value;
    picker.replaceChildren(new Option('Read a term in context…', ''));
    for (const term of [...terms].sort((a,b) => a.localeCompare(b))) picker.add(new Option(term, term));
    if (terms.includes(saved)) picker.value = saved;
    svg = document.importNode(root, true);
    for (const el of svg.querySelectorAll('[id^="vos-"]')) {
      const m = /^vos-(?:shaded-node|flat-node|term-label)-(\d+)$/.exec(el.id);
      if (m && Number(m[1]) < terms.length) el.dataset.term = m[1];
    }
    svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
    viewport.replaceChildren(svg);
    const view = svg.viewBox.baseVal;
    bounds = {x:view.x, y:view.y, width:view.width, height:view.height};
    setView(1, bounds.x, bounds.y);
  }
  window.addEventListener('message', event => {
    if (event.source !== parent || (origin !== '*' && event.origin !== origin) || event.data?.type !== 'streamlit:render') return;
    render(event.data.args);
    send('streamlit:setFrameHeight', {height:680});
  });
  send('streamlit:componentReady', {apiVersion:1});
})();
