/** Find and Replace for the open slide or the whole deck. The list shows every place first; Replace all is one revision, so one Undo
 *  takes it all back. Matches in locked objects are listed but left alone. Search is for the words typed, not a pattern. */
import { confirmDialog, h, labelled, openDialog } from "./kit.js";
import type { Editor } from "./types.js";

interface Match { slide_id: string; slide: string; element_id: string; element: string; paragraph: number; locked: boolean; before: string; match: string; after: string }
interface Found { matches: Match[]; total: number; truncated: boolean }

export function findReplace(editor: Editor) {
  let open: ReturnType<typeof openDialog> | null = null;

  async function show(withReplace = false): Promise<void> {
    if (open) return;
    await editor.edit();                                   // finish a half-typed field so its words are searched too
    const find = h("input", { type: "text", class: "fr-input", attrs: { "aria-label": "Find", autocomplete: "off", maxlength: "500" } }) as HTMLInputElement;
    const replace = h("input", { type: "text", class: "fr-input", attrs: { "aria-label": "Replace with", autocomplete: "off", maxlength: "2000" } }) as HTMLInputElement;
    const casing = h("input", { type: "checkbox" }) as HTMLInputElement;
    const whole = h("input", { type: "checkbox" }) as HTMLInputElement;
    const scope = h("select", { attrs: { "aria-label": "Where" } }, new Option("This slide", "slide"), new Option("Whole presentation", "deck")) as HTMLSelectElement;
    const list = h("ol", { class: "fr-list", attrs: { "aria-label": "Matches" } });
    const count = h("p", { class: "muted", attrs: { role: "status" } });
    let found: Found = { matches: [], total: 0, truncated: false }, token = 0, timer = 0;

    const search = async (): Promise<void> => {
      const mine = ++token;
      if (!find.value) { found = { matches: [], total: 0, truncated: false }; paint(); return; }
      try {
        const reply = await editor.api.get<Found>("/find", { find: find.value, scope: scope.value, slide: editor.model.slide.id, case: casing.checked ? "1" : "0", whole: whole.checked ? "1" : "0" });
        if (mine === token) { found = reply; paint(); }
      } catch (e) { if (mine === token) { count.textContent = e instanceof Error ? e.message : String(e); list.replaceChildren(); } }
    };
    const later = () => { window.clearTimeout(timer); timer = window.setTimeout(() => void search(), 200); };

    function paint(): void {
      const open = found.matches.filter((m) => !m.locked).length;
      count.textContent = !find.value ? "" : !found.total ? "Nothing found." :
        `${found.total} match${found.total === 1 ? "" : "es"}${scope.value === "deck" ? " in " + new Set(found.matches.map((m) => m.slide_id)).size + " slide(s)" : ""}` +
        (found.matches.some((m) => m.locked) ? `; ${found.matches.length - open} in locked objects will be left alone` : "") + (found.truncated ? "; showing the first " + found.matches.length : "") + ".";
      list.replaceChildren(...found.matches.map((m) => {
        const row = h("li", { class: "fr-item" });
        const go = h("button", { type: "button", class: "btn small", text: "Go to", on: { click: async () => {
          if (m.slide_id !== editor.model.slide.id) await editor.switchTo(m.slide_id);
          editor.select([m.element_id]); editor.paintSelection();
        } } });
        row.append(h("span", { class: "fr-where", text: `${m.slide} · ${m.element}${m.locked ? " (locked)" : ""}` }),
          h("span", { class: "fr-context" }, document.createTextNode("…" + m.before), h("mark", { text: m.match }), document.createTextNode(m.after + "…")), go);
        return row;
      }));
    }
    const replaceAll = async (): Promise<undefined> => {
      const n = found.matches.filter((m) => !m.locked).length;
      if (!n) { count.textContent = "Nothing to replace."; return undefined; }
      if (!await confirmDialog({ title: "Replace all?", message: `Replace ${n} match${n === 1 ? "" : "es"} of “${find.value}” with “${replace.value}”? One Undo takes it back.`, confirmLabel: "Replace all" })) return undefined;
      try {
        await editor.edit([{ op: "find_replace", scope: scope.value, slide_id: editor.model.slide.id, find: find.value, replace: replace.value, case_sensitive: casing.checked, whole_word: whole.checked }]);
        editor.message(`Replaced ${n} match${n === 1 ? "" : "es"}`);
        await search();
      } catch (e) { count.textContent = e instanceof Error ? e.message : String(e); }
      return undefined;
    };
    for (const el of [find, casing, whole, scope]) el.addEventListener("input", later);
    scope.addEventListener("change", later);
    find.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); void search(); } });
    const sel = window.getSelection()?.toString();
    if (sel && sel.length < 200 && !sel.includes("\n")) find.value = sel;
    const dialog = openDialog({
      title: withReplace ? "Find and replace" : "Find", noCancel: true, size: "wide",
      body: [labelled("Find", find), labelled("Replace with", replace), labelled("Where", scope), labelled("Match case", casing), labelled("Whole words only", whole), count, list],
      actions: [{ label: "Replace all", kind: "primary", run: replaceAll }, { label: "Close", run: () => true }],
    });
    void dialog.result.then(() => { open = null; window.clearTimeout(timer); });
    open = dialog;
    find.focus(); find.select();
    void search();
  }
  return { show };
}
