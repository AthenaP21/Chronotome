// Display the trusted chart as an image. Only term hit boxes enter the live DOM.
(() => {
  const image = document.getElementById('image'), targets = document.getElementById('targets');
  const origin = document.referrer ? new URL(document.referrer).origin : '*';
  const send = (type, data) => parent.postMessage({isStreamlitMessage:true, type, ...data}, origin === 'null' ? '*' : origin);
  let previous, pressed = '', pending, height;
  const buttons = new Map();
  function showSelection(term) {
    buttons.get(pressed)?.setAttribute('aria-pressed','false');
    pressed = buttons.has(term) ? term : '';
    buttons.get(pressed)?.setAttribute('aria-pressed','true');
  }
  const resize = () => {
    const h = Math.ceil(image.getBoundingClientRect().height);
    if (h && h !== height) { height = h; send('streamlit:setFrameHeight', {height:h}); }
  };
  new ResizeObserver(resize).observe(image);
  image.addEventListener('load', resize);
  addEventListener('message', e => {
    if (e.source !== parent || e.data?.type !== 'streamlit:render') return;
    const {svg, regions, selected} = e.data.args;
    const saved = selected ?? '';
    if (previous === svg && (!image.complete || image.naturalWidth > 0)) {
      // An older render can arrive between two quick clicks. Keep the local
      // choice until Streamlit echoes the last value that this cloud sent.
      if (pending === undefined || pending === saved) {
        pending = undefined;
        showSelection(saved);
      }
      return;
    }
    const doc = new DOMParser().parseFromString(svg, 'image/svg+xml');
    const plot = doc.getElementById('chronotome-wordcloud-image');
    // Keep the publication SVG inert and self-contained. Unlike a blob URL,
    // this source remains valid if Streamlit remounts or moves an iframe.
    image.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg);
    previous = svg;
    pending = undefined;
    targets.replaceChildren();
    buttons.clear();
    if (!plot) return;
    const frame = doc.documentElement.viewBox.baseVal;
    const bounds = Object.fromEntries(['x','y','width','height'].map(k => [k, Number(plot.getAttribute(k))]));
    // Matplotlib inverts the embedded bitmap's y axis. Convert its bounding box
    // to the displayed viewBox, keeping the term coordinates upright.
    const m = plot.transform.baseVal.consolidate()?.matrix ?? new DOMMatrix();
    const a = new DOMPoint(bounds.x,bounds.y).matrixTransform(m);
    const b = new DOMPoint(bounds.x+bounds.width,bounds.y+bounds.height).matrixTransform(m);
    const x0 = Math.min(a.x,b.x)-frame.x, y0 = Math.min(a.y,b.y)-frame.y;
    const w = Math.abs(b.x-a.x), h = Math.abs(b.y-a.y);
    for (const [term,x,y,dx,dy] of regions) {
      const hit = document.createElement('button');
      hit.type = 'button'; hit.className = 'term'; hit.title = term;
      hit.setAttribute('aria-label',term); hit.setAttribute('aria-pressed','false');
      Object.assign(hit.style,{left:100*(x0+x*w)/frame.width+'%',top:100*(y0+y*h)/frame.height+'%',
        width:100*dx*w/frame.width+'%',height:100*dy*h/frame.height+'%'});
      hit.onclick = () => {
        pending = pressed === term ? '' : term;
        showSelection(pending);
        send('streamlit:setComponentValue',{dataType:'json',value:pending});
      };
      buttons.set(term, hit);
      targets.append(hit);
    }
    showSelection(saved);
  });
  send('streamlit:componentReady',{apiVersion:1});
})();
