"use strict";
const $ = (s) => document.querySelector(s);
const state = { a: "", b: "", scenario: null, status: "", showAll: false };
let opener = null;

function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === false || v == null) continue;
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) n.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  return n;
}
async function api(path) {
  const r = await fetch(path);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `Request failed (${r.status})`);
  return data;
}
const pct = (x) => (x == null ? "-" : Math.round(x * 100) + "%");
const interval = (r) => `${pct(r.lo)} to ${pct(r.hi)}`;
function announce(msg) { $("#live").textContent = msg; }
function fail(msg) { const b = $("#banner"); b.textContent = msg; b.hidden = !msg; }

function chip(kind, text) {
  const icon = { pass: "✓ ", fail: "✗ ", error: "! ", unclear: "~ ", neutral: "" }[kind] || "";
  return el("span", { class: `chip ${kind}` }, icon + text);
}
function rateBar(r) {
  const track = el("div", { class: "track", "aria-hidden": "true" },
    el("div", { class: "fill", style: `width:${(r.rate || 0) * 100}%` }),
    el("div", { class: "ci", style: `left:${r.lo * 100}%;width:${Math.max(0, r.hi - r.lo) * 100}%` }));
  return track;
}
function scnChip(s) {
  if (s.pass === s.n) return chip("pass", "All passed");
  if (s.pass === 0) return chip("fail", "All failed");
  return chip("unclear", "Some failed");
}

/* ---------- sections ---------- */
function overview(sum) {
  const o = sum.overall;
  return el("section", { "aria-labelledby": "h-over" },
    el("h2", { id: "h-over" }, "Overview"),
    el("div", { class: "cards" },
      el("div", { class: "card" }, el("div", { class: "label" }, "Pass rate"),
        el("div", { class: "value" }, pct(o.rate)),
        el("div", { class: "note" }, `${o.k} of ${o.n} trials. 95% interval: ${interval(o)}`)),
      el("div", { class: "card" }, el("div", { class: "label" }, "Failed trials"),
        el("div", { class: "value" }, sum.fail),
        el("div", { class: "note" }, "At least one check failed")),
      el("div", { class: "card" }, el("div", { class: "label" }, "Run errors"),
        el("div", { class: "value" }, sum.error),
        el("div", { class: "note" }, sum.skipped_lines
          ? `The run itself broke. ${sum.skipped_lines} unreadable lines skipped.`
          : "The run itself broke (timeouts, crashes)"))));
}
function failures(sum) {
  const sec = el("section", { "aria-labelledby": "h-fail" }, el("h2", { id: "h-fail" }, "Which checks fail most"));
  if (!sum.check_failures.length) {
    sec.append(el("p", { class: "muted" }, "No check failed in this run."));
    return sec;
  }
  const max = Math.max(...sum.check_failures.map((c) => c.count));
  for (const c of sum.check_failures) {
    sec.append(el("div", { class: "barrow" }, el("code", {}, c.check),
      el("div", { class: "track", "aria-hidden": "true" }, el("div", { class: "fill", style: `width:${(c.count / max) * 100}%` })),
      el("strong", { "aria-label": `${c.count} trials` }, c.count)));
  }
  return sec;
}
function scenarioTable(sum) {
  const rows = sum.scenarios.map((s) => el("tr", {},
    el("th", { scope: "row" }, s.scenario_id),
    el("td", { "data-label": "Result" }, scnChip(s)),
    el("td", { "data-label": "Pass rate" }, el("div", { style: "display:flex;gap:10px;align-items:center" }, rateBar(s),
      el("span", {}, `${s.pass}/${s.n} (${pct(s.rate)})`))),
    el("td", { class: "num", "data-label": "95% interval" }, interval(s)),
    el("td", {}, el("button", { class: "rowbtn", type: "button",
      "aria-label": `View trials for ${s.scenario_id}`, onclick: () => pickScenario(s.scenario_id) }, "View trials"))));
  return el("section", { "aria-labelledby": "h-scn" }, el("h2", { id: "h-scn" }, "Scenarios, worst first"),
    el("div", { class: "tablewrap" }, el("table", { class: "stack" },
      el("thead", {}, el("tr", {}, el("th", { scope: "col" }, "Scenario"), el("th", { scope: "col" }, "Result"),
        el("th", { scope: "col" }, "Pass rate (line = 95% interval)"), el("th", { scope: "col", class: "num" }, "Interval"),
        el("th", { scope: "col" }, ""))),
      el("tbody", {}, rows))));
}
function compareTable(cmp, nameA, nameB) {
  const label = { lower: ["fail", "Lower in B"], higher: ["pass", "Higher in B"],
    unclear: ["neutral", "Not enough evidence"], only_one: ["neutral", "Only in one run"] };
  const cell = (s) => (s ? `${s.pass}/${s.n} (${pct(s.rate)})` : "-");
  const rows = cmp.scenarios.map((r) => {
    const [kind, text] = label[r.verdict];
    const diff = r.a && r.b ? Math.round((r.b.rate - r.a.rate) * 100) : null;
    return el("tr", {}, el("th", { scope: "row" }, r.scenario_id), el("td", { "data-label": nameA }, cell(r.a)), el("td", { "data-label": nameB }, cell(r.b)),
      el("td", { class: "num", "data-label": "Change" }, diff == null ? "-" : `${diff > 0 ? "+" : ""}${diff} pts`), el("td", { "data-label": "Verdict" }, chip(kind, text)));
  });
  return el("section", { "aria-labelledby": "h-cmp" }, el("h2", { id: "h-cmp" }, `${nameB} compared with ${nameA}`),
    el("p", { class: "muted" }, `Overall pass rate: ${pct(cmp.overall_a.rate)} in ${nameA}, ${pct(cmp.overall_b.rate)} in ${nameB}. ` +
      "A difference is flagged only when the 95% intervals do not overlap. This is a quick guide, not a significance test."),
    el("div", { class: "tablewrap" }, el("table", { class: "stack" },
      el("thead", {}, el("tr", {}, el("th", { scope: "col" }, "Scenario"), el("th", { scope: "col" }, nameA),
        el("th", { scope: "col" }, nameB), el("th", { scope: "col", class: "num" }, "Change"), el("th", { scope: "col" }, "Verdict"))),
      el("tbody", {}, rows))));
}
async function trialsSection() {
  if (!state.scenario && !state.showAll) {
    return el("section", { "aria-labelledby": "h-tr" }, el("h2", { id: "h-tr" }, "Trials"),
      el("p", { class: "muted" }, "Pick a scenario above to see its trials, or "),
      el("button", { class: "btn", type: "button", onclick: () => { state.showAll = true; render(); } }, "Show all trials"));
  }
  const q = new URLSearchParams();
  if (state.scenario) q.set("scenario", state.scenario);
  if (state.status) q.set("status", state.status);
  const list = await api(`/api/run/${encodeURIComponent(state.a)}/trials?${q}`);
  const filters = [["", "All"], ["fail", "Failed"], ["error", "Errors"], ["pass", "Passed"]].map(([v, t]) =>
    el("button", { class: "btn", type: "button", "aria-pressed": String(state.status === v), onclick: () => { state.status = v; render(); } }, t));
  const head = el("div", { class: "chips" }, filters);
  if (state.scenario) head.append(el("button", { class: "btn", type: "button", onclick: () => { state.scenario = null; state.showAll = false; render(); } },
    `Showing ${state.scenario}. Clear`));
  else head.append(el("button", { class: "btn", type: "button", onclick: () => { state.showAll = false; render(); } }, "Hide trials"));
  const body = list.length ? el("div", { class: "tablewrap" }, el("table", { class: "stack" },
    el("thead", {}, el("tr", {}, ["Trial", "Scenario", "Result", "Failed checks", "Tool calls", ""].map((h, i) =>
      el("th", { scope: "col", class: i === 3 || i === 4 ? "num" : "" }, h)))),
    el("tbody", {}, list.slice(0, 200).map((t) => el("tr", {}, el("th", { scope: "row" }, `#${t.index + 1}`), el("td", { "data-label": "Scenario" }, t.scenario_id),
      el("td", { "data-label": "Result" }, chip(t.status, { pass: "Passed", fail: "Failed", error: "Run error" }[t.status])),
      el("td", { class: "num", "data-label": "Failed checks" }, t.failed_checks), el("td", { class: "num", "data-label": "Tool calls" }, t.calls),
      el("td", {}, el("button", { class: "rowbtn", type: "button", "aria-label": `Open trial ${t.index + 1}`,
        onclick: (e) => openTrial(t.index, e.currentTarget) }, "Open"))))))) :
    el("div", { class: "empty" }, "No trials match this filter.");
  return el("section", { "aria-labelledby": "h-tr" }, el("h2", { id: "h-tr" }, `Trials (${list.length})`), head, body,
    list.length > 200 ? el("p", { class: "muted" }, "Showing the first 200.") : "");
}

/* ---------- trial dialog ---------- */
async function openTrial(index, from) {
  opener = from;
  const t = await api(`/api/run/${encodeURIComponent(state.a)}/trial/${index}`);
  $("#dlgTitle").textContent = `Trial #${index + 1}: ${t.scenario_id}`;
  const body = $("#dlgBody");
  body.replaceChildren();
  const label = { pass: "Passed", fail: "Failed", error: "Run error" }[t.status];
  body.append(el("p", {}, chip(t.status, label)));
  const trace = t.trace || {};
  if (trace.error) body.append(el("p", { class: "err" }, `The run broke: ${trace.error}`));
  body.append(el("h3", {}, "Failed checks"));
  const d = Object.entries(t.details || {});
  body.append(d.length ? el("ul", { class: "checks" }, d.map(([k, v]) => el("li", {}, el("code", {}, k), ": ", v)))
    : el("p", { class: "muted" }, "No check failed. Only failed checks are stored in the run file."));
  const calls = trace.calls || [];
  body.append(el("h3", {}, `Tool calls in order (${calls.length})`));
  body.append(el("ol", { class: "calls" }, calls.map((c, i) => el("li", { class: c.error ? "bad" : "" },
    el("div", {}, `${i + 1}. `, el("strong", {}, c.name), " ", el("code", {}, JSON.stringify(c.args))),
    c.error ? el("div", { class: "err" }, `✗ Error: ${c.error}`) : el("code", {}, "→ " + JSON.stringify(c.result))))));
  body.append(el("h3", {}, "Model's final answer"), el("pre", {}, trace.raw_final || "(empty)"));
  $("#dlg").showModal();
}
$("#dlgClose").addEventListener("click", () => $("#dlg").close());
$("#dlg").addEventListener("click", (e) => { if (e.target === $("#dlg")) $("#dlg").close(); });
$("#dlg").addEventListener("close", () => { if (opener && document.contains(opener)) opener.focus(); });

/* ---------- page ---------- */
function pickScenario(id) { state.scenario = id; state.status = ""; render().then(() => $("#h-tr")?.scrollIntoView({ block: "start" })); }

async function render() {
  fail("");
  const content = $("#content");
  try {
    const sum = await api(`/api/run/${encodeURIComponent(state.a)}`);
    const parts = [overview(sum), failures(sum)];
    if (state.b) parts.push(compareTable(await api(`/api/compare?a=${encodeURIComponent(state.a)}&b=${encodeURIComponent(state.b)}`), state.a, state.b));
    else parts.push(scenarioTable(sum));
    parts.push(await trialsSection());
    content.replaceChildren(...parts);
    announce(`Showing ${state.a}: ${sum.trials} trials, pass rate ${pct(sum.overall.rate)}.`);
  } catch (e) { fail(`Could not load results. ${e.message}`); }
}

async function init() {
  let data;
  try { data = await api("/api/runs"); } catch (e) { fail(`Could not reach the server. ${e.message}`); return; }
  $("#folder").textContent = `Folder: ${data.folder}`;
  const names = data.runs.map((r) => r.name);
  if (!names.length) {
    $("#pickers").hidden = true;
    $("#content").replaceChildren(el("div", { class: "empty" }, el("h2", {}, "No run files found"),
      el("p", {}, "Put one or more .jsonl run files in the folder above, or start the app with ",
        el("code", {}, "--runs path\\to\\runs"), ". Each line is one trial.")));
    return;
  }
  const a = $("#runA"), b = $("#runB");
  for (const r of data.runs) {
    a.append(el("option", { value: r.name }, `${r.name} (${r.trials} trials)`));
    b.append(el("option", { value: r.name }, `${r.name} (${r.trials} trials)`));
  }
  state.a = names[0];
  a.addEventListener("change", () => { state.a = a.value; state.scenario = null; state.status = ""; state.showAll = false; render(); });
  b.addEventListener("change", () => { state.b = b.value; render(); });
  $("#pickers").addEventListener("submit", (e) => e.preventDefault());
  await render();
}
init();
