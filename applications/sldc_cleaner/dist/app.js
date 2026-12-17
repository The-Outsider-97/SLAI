// Review page. Text from documents is only ever put into the page as text, never as markup.
const $ = (id) => document.getElementById(id);
const main = $("main");
let view = "review";
let offset = 0;

async function api(path, body) {
  const options = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json", "X-SLAI-sldccleaner": "1" }, body: JSON.stringify(body) };
  const reply = await (await fetch(path, options)).json();
  if (!reply.ok) throw new Error(reply.error.message);
  return reply.data;
}

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

const say = (message) => { $("status").textContent = message; };
const guard = (fn) => async (...args) => { try { await fn(...args); } catch (error) { say(error.message); } };
const button = (label, onclick, className = "") => el("button", { type: "button", textContent: label, className, onclick: guard(onclick) });
const shown = (text) => (text === "" ? "(removed)" : text);
const KINDS = { word: "word", join: "broken word", symbol: "stray symbol", rule: "markup" };

function sentence(before, old, after, replacement) {
  return el("p", { className: "sentence" }, before, el("del", { textContent: old }),
    replacement === null ? null : el("ins", { textContent: shown(replacement) }), after);
}

async function decide(item, action, replacement, doc = 0, ctx = "") {
  await api(`/api/items/${item}/decide`, { action, replacement, doc, ctx });
}

function card(item) {
  const current = item.replacement ?? item.suggestion;
  const field = el("input", { type: "text", value: current ?? "", placeholder: item.kind === "symbol" ? "empty = remove" : "Type the correct text", ariaLabel: "Replacement" });
  const value = () => (item.kind === "symbol" || item.kind === "rule" ? field.value : field.value.trim() || null);
  const done = async (action) => { await decide(item.id, action, action === "approve" ? value() : null); await load(); };
  const examples = el("div");
  const title = item.kind === "rule" ? item.key.slice(5) : item.kind === "symbol" ? `${item.old}  (${item.key.split(":")[2]}, ${item.key.split(":")[1]})` : item.old;

  const showExamples = async () => {
    const data = await api(`/api/items/${item.id}`);
    examples.replaceChildren(...data.examples.map((ex) => {
      const chosen = ex.action === "reject" ? null : ex.replacement ?? (item.kind === "rule" ? "" : value() ?? current);
      const one = (action) => async () => { await decide(item.id, action, action === "approve" ? value() : null, ex.doc, ex.ctx); await showExamples(); };
      return el("div", {}, sentence(ex.before, ex.old, ex.after, chosen),
        el("div", { className: "row meta" }, el("span", { className: "grow", textContent: `${ex.title} · ${ex.source}${ex.action ? ` · this one: ${ex.action}d` : ""}` }),
          button("Fix this one", one("approve")), button("Keep this one", one("reject")),
          button("Whole document: fix", async () => { await decide(item.id, "approve", value(), ex.doc); say(`Approved for “${ex.title}”`); }),
          button("Whole document: keep", async () => { await decide(item.id, "reject", null, ex.doc); say(`Kept in “${ex.title}”`); })));
    }));
  };

  const node = el("section", { className: "card" },
    el("div", { className: "row" },
      el("strong", { className: "grow", textContent: title }),
      el("span", { className: "meta", textContent: `${KINDS[item.kind]} · ${item.total}× in ${item.docs} document(s)` })),
    el("div", { className: "row" },
      item.kind === "rule" ? null : field,
      button("Fix everywhere", () => done("approve"), "primary"),
      button(item.kind === "word" ? "Keep: it is correct" : "Keep everywhere", () => done("reject")),
      item.status === "approved" || item.status === "rejected" ? button("Undo decision", () => done("reset")) : null,
      button("More examples", showExamples)),
    examples);
  node.firstExample = showExamples;
  return node;
}

async function review() {
  const query = new URLSearchParams({ status: $("f-status").value, kind: $("f-kind").value, find: $("f-find").value,
    suggested: $("f-suggested").checked && $("f-status").value === "pending" ? "1" : "", offset });
  const data = await api(`/api/items?${query}`);
  const cards = data.items.map(card);
  const pager = el("div", { className: "row" },
    el("span", { className: "grow meta", textContent: `${data.count} item(s), most frequent first` }),
    offset > 0 ? button("Previous", async () => { offset = Math.max(0, offset - 50); await load(); }) : null,
    offset + 50 < data.count ? button("Next", async () => { offset += 50; await load(); }) : null);
  main.replaceChildren(pager, ...cards);
  await Promise.all(cards.slice(0, 10).map((c) => guard(c.firstExample)()));
}

async function changes(doc) {
  const data = await api(`/api/documents/${doc.id}/changes`);
  main.replaceChildren(el("div", { className: "row" }, el("strong", { className: "grow", textContent: doc.title }), button("Back", load)),
    el("p", { className: "meta", textContent: data.changes.length ? "First 100 changes in this copy. “Keep this one” takes effect the next time copies are written." : "No changes recorded. Write the cleaned copies first." }),
    ...data.changes.map((c) => {
      const row = el("section", { className: "card" }, sentence(c.before, c.old, c.after, c.new));
      row.append(el("div", { className: "row meta" }, el("span", { className: "grow", textContent: KINDS[c.kind] }),
        button("Keep this one", async () => { await decide(c.item, "reject", null, c.doc, c.ctx); row.style.setProperty("opacity", "0.5"); })));
      return row;
    }));
}

async function documents() {
  const data = await api("/api/documents");
  const percent = (v) => (v === null ? "" : `${(100 * v).toFixed(1)}%`);
  const rows = data.documents.map((d) => el("tr", {},
    el("td", {}, button(d.title, () => changes(d))), el("td", { textContent: d.source }),
    el("td", { textContent: percent(d.unknown_before) }), el("td", { textContent: percent(d.unknown_after) }), el("td", { textContent: d.state })));
  main.replaceChildren(el("table", {}, el("thead", {}, el("tr", {}, ...["Document", "Source", "Unknown before", "Unknown after", "State"].map((t) => el("th", { textContent: t })))),
    el("tbody", {}, ...rows)));
}

async function load() {
  $("filters").hidden = view !== "review";
  for (const name of ["review", "docs"]) $(`tab-${name}`).ariaCurrent = view === name ? "page" : "false";
  await (view === "review" ? review() : documents());
}

async function poll() {
  const s = await api("/api/summary");
  if (s.job.running) { say(`Writing cleaned copies: ${s.job.message}`); setTimeout(guard(poll), 1500); return; }
  const r = s.job.result;
  const counts = `${s.docs} documents scanned · ${s.status.pending || 0} items waiting · ${s.status.approved || 0} approved`;
  say(!r ? counts : r.error ? r.error : `${r.cleaned} cleaned copies written, ${r.quarantined} documents quarantined, ${r.failed} failed. Folder: ${r.folder}`);
}

$("tab-review").onclick = guard(async () => { view = "review"; await load(); });
$("tab-docs").onclick = guard(async () => { view = "docs"; await load(); });
$("apply").onclick = guard(async () => { await api("/api/apply", {}); await poll(); });
for (const id of ["f-status", "f-kind", "f-suggested", "f-find"]) $(id).onchange = guard(async () => { offset = 0; await load(); });
guard(async () => { await load(); await poll(); })();
