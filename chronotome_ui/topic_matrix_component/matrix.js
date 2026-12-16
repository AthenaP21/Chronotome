// Only labels, small integer counts and selections cross the iframe boundary.
(() => {
  const table = document.querySelector("table"), main = document.querySelector("main");
  const origin = document.referrer ? new URL(document.referrer).origin : "*";
  const send = (type, details = {}) => parent.postMessage({isStreamlitMessage:true, type, ...details},
    origin === "null" ? "*" : origin);
  const resize = () => send("streamlit:setFrameHeight", {height:Math.ceil(main.getBoundingClientRect().height) + 1});
  new ResizeObserver(resize).observe(main);
  let contents, active;
  const shades = ["#123570","#46536b","#626970","#807c70","#a2966a","#c5b45f","#e8d34e"];
  function header(tr, text, scope) {
    const th = document.createElement("th");
    th.textContent = text; th.scope = scope; tr.appendChild(th);
  }
  function select(button) {
    if (active) active.setAttribute("aria-pressed", "false");
    active = button;
    if (active) active.setAttribute("aria-pressed", "true");
  }
  window.addEventListener("message", event => {
    if (event.source !== parent || event.data?.type !== "streamlit:render") return;
    const {args:a, theme} = event.data;
    if (theme) {
      document.body.style.setProperty("--ink", theme.textColor);
      document.body.style.setProperty("--surface", theme.secondaryBackgroundColor);
    }
    const signature = JSON.stringify([a.rows, a.cols, a.counts, a.corner, a.pairs]);
    if (contents === signature) return;
    contents = signature; active = null;
    table.replaceChildren(); table.setAttribute("aria-label", a.title);
    table.style.setProperty("--minimum", (8 + 5.2 * a.cols.length) + "rem");
    const heading = table.createTHead().insertRow();
    header(heading, a.corner, "col");
    for (const col of a.cols) header(heading, col.label, "col");
    const body = table.createTBody(), maximum = Math.max(1, ...a.counts.flat());
    a.rows.forEach((row,i) => {
      const tr = body.insertRow(); header(tr,row.label,"row");
      a.cols.forEach((col,j) => {
        const td = tr.insertCell(), count = a.counts[i][j];
        if (a.pairs && row.id === col.id) { td.textContent = "—"; td.title = "Same topic"; return; }
        const b = document.createElement("button");
        b.type = "button"; b.textContent = count.toLocaleString();
        const label = row.label + " × " + col.label + ": " + count + (count === 1 ? " paper" : " papers");
        b.title = label; b.setAttribute("aria-label",label); b.setAttribute("aria-pressed","false");
        if (count) {
          const shade = Math.round(count / maximum * (shades.length - 1));
          b.style.background = shades[shade]; b.style.color = shade < 3 ? "white" : "#101513";
        } else b.className = "empty";
        b.onclick = () => {
          select(b);
          send("streamlit:setComponentValue", {dataType:"json",value:[row.id,col.id]});
        };
        td.appendChild(b);
        if (a.selected?.[0] === row.id && a.selected?.[1] === col.id) select(b);
      });
    });
    resize();
  });
  send("streamlit:componentReady", {apiVersion:1});
})();
