// Only the generated chart travels to the browser. Evidence stays on the server until selected.
(() => {
  const map = document.querySelector("#map"), status = document.querySelector("output");
  const origin = document.referrer ? new URL(document.referrer).origin : "*";
  const send = (type, payload = {}) => parent.postMessage(
    {isStreamlitMessage: true, type, ...payload}, origin === "null" ? "*" : origin);
  const resize = () => send("streamlit:setFrameHeight", {height: Math.ceil(document.body.offsetHeight) + 1});
  new ResizeObserver(resize).observe(document.querySelector("main"));
  let chart, selected;
  const show = item => {
    status.textContent = item?.getAttribute("aria-label") || "Select a ribbon to inspect the shared terms.";
  };
  window.addEventListener("message", event => {
    if (event.source !== parent || event.data?.type !== "streamlit:render") return;
    const svg = event.data.args.svg;
    if (svg === chart) return;
    chart = svg;
    selected = null;
    const picture = new DOMParser().parseFromString(svg, "image/svg+xml").documentElement;
    if (picture.nodeName !== "svg") return;
    map.replaceChildren(document.importNode(picture, true));
    for (const ribbon of map.querySelectorAll("path[data-transition]")) {
      ribbon.setAttribute("aria-pressed", "false");
      ribbon.onmouseenter = ribbon.onfocus = () => show(ribbon);
      ribbon.onmouseleave = ribbon.onblur = () => show(selected);
      ribbon.onclick = () => {
        selected?.setAttribute("aria-pressed", "false");
        selected = selected === ribbon ? null : ribbon;
        selected?.setAttribute("aria-pressed", "true");
        show(selected);
        send("streamlit:setComponentValue", {dataType:"json", value:selected?.dataset.transition || ""});
      };
      ribbon.onkeydown = event => {
        if (event.key === " " || event.key === "Enter") {
          event.preventDefault();
          ribbon.onclick();
        }
      };
    }
    if (map.querySelector("path[data-transition]")) show(null);
    else status.textContent = "";
    resize();
  });
  send("streamlit:componentReady", {apiVersion:1});
})();
