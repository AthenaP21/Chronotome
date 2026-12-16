// Optional real-browser regression: node tests/browser_topic_matrix.mjs /path/to/chrome
import {execFileSync} from "node:child_process";
import {mkdtempSync, readFileSync, writeFileSync, copyFileSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {pathToFileURL} from "node:url";

function browserChecks() {
  const selections = [];
  window.addEventListener("message", e => {
    if (e.data?.type === "streamlit:setComponentValue") selections.push(e.data);
  });
  const pause = () => new Promise(resolve => setTimeout(resolve, 30));
  const check = (condition, label) => { if (!condition) throw Error(label); };
  const render = async args => {
    window.postMessage({type:"streamlit:render",args}, "*");
    await pause();
    return document.querySelector("table");
  };
  (async () => {
    const literal = "LDA 1 · <b>star</b>, orbit & transit";
    const rows = [{id:1,label:literal},{id:0,label:"LDA · Unassigned"}];
    const cols = [{id:2,label:"NMF 2 · transmission"},{id:0,label:"NMF · Unassigned"}];
    const args = {rows,cols,counts:[[42,0],[1,3]],title:"Model agreement",corner:"LDA × NMF",pairs:false};
    let table = await render(args);
    check(table.getAttribute("aria-label") === "Model agreement", "table has a name");
    check(table.rows[1].cells[0].scope === "row" && table.rows[0].cells[1].scope === "col", "associated headers");
    check(table.rows[1].cells[0].textContent === literal && !table.querySelector("b"), "term names are literal text");
    const numbers = [...table.querySelectorAll("button")].map(b => b.textContent).join(",");
    check(numbers === "42,0,1,3", "no dropped or invented counts");
    const paper = table.rows[2].cells[1].querySelector("button");
    check(paper.type === "button" && !paper.disabled && paper.getAttribute("aria-label").endsWith(": 1 paper"), "accessible singular count");
    paper.focus();
    check(document.activeElement === paper && selections.length === 0, "native focus without selection");
    paper.click(); await pause();
    check(selections.at(-1)?.dataType === "json" && JSON.stringify(selections.at(-1)?.value) === "[0,2]", "unassigned row posts numeric IDs");
    check(paper.getAttribute("aria-pressed") === "true", "selected state exposed");
    const zero = table.rows[1].cells[2].querySelector("button");
    check(zero.getAttribute("aria-label").endsWith(": 0 papers"), "empty intersection is readable");
    zero.click(); await pause();
    check(JSON.stringify(selections.at(-1)?.value) === "[1,0]" && paper.getAttribute("aria-pressed") === "false", "unassigned column remains selectable");
    await render({...args,selected:[1,0]});
    check(document.querySelector('[aria-pressed="true"]')?.textContent === "0" && selections.length === 2, "rerender does not post another selection");

    const topics = [{id:1,label:"NMF 1 · star"},{id:2,label:"NMF 2 · telescope"}];
    table = await render({rows:topics,cols:topics,counts:[[0,7],[7,0]],title:"Topic pairs",corner:"NMF",pairs:true});
    check(table.querySelectorAll("button").length === 2, "only off-diagonal cells are interactive");
    check([1,2].every(i => table.rows[i].cells[i].textContent === "—" && !table.rows[i].cells[i].querySelector("button")), "same-topic cells disabled");
    check(!table.querySelector('[aria-pressed="true"]'), "selection does not carry to a different matrix");
    table.rows[2].cells[1].querySelector("button").click(); await pause();
    check(JSON.stringify(selections.at(-1)?.value) === "[2,1]", "pair cell posts row and column, not offsets");
    document.body.dataset.check = "passed";
  })().catch(error => {document.body.dataset.check = String(error);});
}

const dir = mkdtempSync(join(tmpdir(), "chronotome-topic-matrix-"));
try {
  const assets = new URL("../chronotome_ui/topic_matrix_component/", import.meta.url);
  copyFileSync(new URL("matrix.js", assets), join(dir, "matrix.js"));
  writeFileSync(join(dir, "check.js"), `(${browserChecks.toString()})();`);
  const html = readFileSync(new URL("index.html", assets), "utf8");
  writeFileSync(join(dir, "check.html"), html.replace("</body>", '<script src="check.js"></script></body>'));
  const output = execFileSync(process.argv[2] || "google-chrome", ["--headless","--disable-background-networking",
    "--no-first-run","--disable-extensions",`--user-data-dir=${join(dir, "profile")}`, "--virtual-time-budget=4000",
    "--dump-dom",pathToFileURL(join(dir,"check.html")).href], {encoding:"utf8",timeout:25000});
  const status = output.match(/data-check="([^"]+)"/)?.[1];
  if (status !== "passed") throw Error(status || "Browser did not finish the topic matrix checks");
  console.log("Topic matrix browser checks passed.");
} finally {
  rmSync(dir, {recursive:true,force:true});
}
