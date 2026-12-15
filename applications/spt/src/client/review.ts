/** Scope, review navigation and user-approved suggestions. Agent requests never occupy the edit queue. */
import { ApiError, h, replace } from "./kit.js";
import type { Editor } from "./types.js";

export const note = (text: string, error = false) => h("p", { class: error ? "assist-error" : "muted", text });
export const action = (text: string, run: () => unknown, kind = "") =>
  h("button", { class: "btn small " + kind, type: "button", text, on: { click: () => void run() } });

export function reasonOf(e: unknown): string {
  if (!(e instanceof ApiError)) return e instanceof Error ? e.message : String(e);
  const reason = (e.details as { reason?: string } | undefined)?.reason;
  return reason ? e.friendly + " (" + reason + ")" : e.friendly;
}

interface Place {
  slide_id: string; slide_number: number; where: string; field: string;
  element_id: string | null; locked: boolean; hidden: boolean; offset?: number; word?: string;
}
interface Issue extends Place {
  id: string; word: string; message: string; suggestions: string[]; context: [string, string]; category: string;
}
interface Report {
  report_id: string; issues: Issue[]; direct: boolean; providers: string[]; reason: string | null; truncated: boolean;
  skipped: (Place & { message: string })[]; skipped_count: number; total: number;
}
interface Checks {
  findings: (Place & { kind?: string; severity?: string; message?: string })[];
  scanned: number; total: number; truncated: boolean;
}
interface Fix { id: string; replacement: string }
interface Target { slide: string; scope: string; element_ids: string[]; language: string }
const names = { slides: "Slide checks", privacy: "Privacy", proofread: "Spelling and grammar" };
type Check = keyof typeof names;
type Mode = Check | "all";

async function go(editor: Editor, place: Place): Promise<void> {
  const { generation, revision } = editor.version();
  if (editor.model.slide.id !== place.slide_id) await editor.switchTo(place.slide_id);
  if (editor.model.generation !== generation || editor.model.revision !== revision) return;
  if (place.element_id && editor.model.slide.object_ids.includes(place.element_id)) {
    editor.select([place.element_id]);
    editor.paintSelection();
  }
  const fields: Record<string, string> = {
    title: "slideTitle", notes: "notes", text: "objectText", alt: "altText", name: "objectName", deck: "deckTitle",
  };
  if (place.field === "deck") document.querySelector<HTMLButtonElement>('[aria-controls="tabDesign"]')?.click();
  const id = place.locked ? "objectLock" : fields[place.field] || (place.element_id ? "objects" : "slideTitle");
  const input = document.getElementById(id);
  if (!input) return;
  const section = input.closest("details");
  if (section) section.open = true;
  input.focus();
  if (place.offset !== undefined && place.word && fields[place.field] && !place.locked &&
      (input instanceof HTMLTextAreaElement || input instanceof HTMLInputElement)) {
    const end = place.offset + place.word.length;
    if (input.value.slice(place.offset, end) === place.word) input.setSelectionRange(place.offset, end);
  }
}

const link = (editor: Editor, item: Place) =>
  h("button", { class: "assist-link", type: "button",
    text: (item.field === "deck" ? "" : "Slide " + item.slide_number + " · ") + item.where + (item.hidden ? " · hidden" : ""),
    on: { click: () => void go(editor, item) } });

function findings(editor: Editor, target: HTMLElement, result: Checks, privacy: boolean): void {
  const { findings, scanned, total, truncated } = result;
  const list = h("ul", { class: "assist-list" });
  const severity = h("select", { attrs: { "aria-label": "Filter privacy findings by severity" } },
    new Option("All severities", ""),
    ...[...new Set(findings.map(f => f.severity || "Unrated"))].map(label => new Option(label, label)));
  const paint = () => replace(list, ...findings.filter(f => !severity.value || severity.value === (f.severity || "Unrated")).map(f =>
    h("li", {}, link(editor, f), h("p", { text: f.message || f.kind }),
      f.severity ? note("Severity · " + f.severity) : null)));
  severity.onchange = paint;
  paint();
  replace(target,
    note(privacy ? "Scanned " + scanned + " of " + total + " text blocks." : "SPT checked " + scanned + (scanned === 1 ? " slide." : " slides.")),
    truncated ? note("Results are incomplete. Review a smaller scope to check the rest.", true) : null,
    severity.options.length > 2 ? severity : null, list,
    privacy ? note("Includes hidden content within scope. Pictures and embedded files are not read. Some personal data can be missed.") : null);
}

function suggestions(editor: Editor, target: HTMLElement, report: Report, ignored: Set<string>, rerun: () => void, correct: (fixes: Fix[]) => void): void {
  const chosen = new Map<string, string>();
  const draw = (): void => {
    const { issues, providers, skipped, skipped_count } = report;
    const singles = issues.filter(i => !i.locked && i.suggestions.length === 1);
    const apply = action("", () => correct([...chosen].map(([id, replacement]) => ({ id, replacement }))), "primary");
    const clear = action("Clear selection", () => { chosen.clear(); draw(); }, "ghost");
    const count = () => {
      clear.hidden = !chosen.size;
      apply.disabled = !chosen.size;
      apply.textContent = "Apply selected (" + chosen.size + ")";
    };
    const replacementLabel = (word: string) => !word ? "(remove)" : !word.trim() ? "(" + word.length + (word.length === 1 ? " space)" : " spaces)") : word;
    const choices = h("ul", { class: "assist-list" }, ...issues.map(issue => {
      const label = "Correction for " + issue.word + " on slide " + issue.slide_number;
      const single = h("input", { type: "checkbox", checked: chosen.has(issue.id), attrs: { "aria-label": label } });
      single.onchange = () => {
        if (single.checked) chosen.set(issue.id, issue.suggestions[0]!);
        else chosen.delete(issue.id);
        count();
      };
      const picker = h("select", { attrs: { "aria-label": label } },
        new Option("No change", ""), ...issue.suggestions.map((word, i) => new Option(replacementLabel(word), String(i))));
      picker.selectedIndex = chosen.has(issue.id) ? issue.suggestions.indexOf(chosen.get(issue.id)!) + 1 : 0;
      picker.onchange = () => {
        if (picker.value) chosen.set(issue.id, issue.suggestions[Number(picker.value)]!);
        else chosen.delete(issue.id);
        count();
      };
      return h("li", {}, link(editor, issue),
        h("p", {}, issue.context[0], h("mark", { text: issue.word }), issue.context[1]),
        note(issue.message + (issue.locked ? " This object is locked." : "")),
        h("div", { class: "row" },
          issue.locked || !issue.suggestions.length ? null : issue.suggestions.length === 1 ? single : picker,
          !issue.locked && issue.suggestions.length === 1
            ? action("Apply “" + replacementLabel(issue.suggestions[0]!) + "”", () => correct([{ id: issue.id, replacement: issue.suggestions[0]! }]))
            : null,
          action("Ignore", () => {
            const word = issue.word.toLowerCase();
            ignored.add(word);
            report.issues = issues.filter(i => {
              if (i.word.toLowerCase() !== word) return true;
              chosen.delete(i.id);
              return false;
            });
            draw();
          }, "ghost")));
    }));
    count();
    replace(target, note(providers.join(" · ") || "No provider reported."),
      ignored.size ? action("Reset ignored words", () => { ignored.clear(); rerun(); }, "ghost") : null,
      report.direct ? note("Writer is absent. English uses the listed SLAI tools directly.") : null,
      report.reason ? note(report.reason, true) : null,
      report.truncated ? note("Only the first issues are listed. Try a smaller scope.", true) : null,
      skipped_count ? note(skipped_count + " of " + report.total + " text blocks skipped. Check the language.", true) : null,
      issues.length ? h("div", { class: "assist-actions" },
        singles.length > 1 ? action("Select single suggestions (" + singles.length + ")", () => {
          for (const i of singles) chosen.set(i.id, i.suggestions[0]!);
          draw();
        }) : null,
        apply, clear) : null,
      choices,
      skipped.length ? h("details", {}, h("summary", { text: "Skipped passages" }),
        h("ul", { class: "assist-list" }, ...skipped.map(i => h("li", {}, link(editor, i), note(i.message))))) : null);
    const summary = target.previousElementSibling;
    if (summary) summary.textContent = names.proofread + " · " + issues.length;
  };
  draw();
}

interface Panel {
  output: HTMLElement; language: HTMLSelectElement; scope: HTMLSelectElement;
  start: () => void; correct: (report_id: string, fixes: Fix[]) => Promise<boolean>;
}

export function reviews(editor: Editor, panel: Panel) {
  const ignored = new Map<string, Set<string>>();
  const { output, language, scope } = panel;
  let active: { generation: string; revision: number; rerun: () => void } | null = null;
  let turn = 0;
  let applying = false;
  function cancel(): void { turn++; active = null; }
  function changed(): void {
    if (!active || active.generation === editor.model.generation && active.revision === editor.model.revision) return;
    if (applying && active.generation === editor.model.generation) return;
    const rerun = active.rerun;
    const sameDeck = active.generation === editor.model.generation;
    cancel();
    if (!sameDeck) ignored.clear();
    replace(output, note("The presentation changed. Previous results have expired."), sameDeck ? action("Check again", rerun) : null);
  }

  async function run(mode: Mode, previous?: Target): Promise<void> {
    if (applying) return;
    const origin=editor.model.generation, api=editor.api;
    cancel();
    panel.start();
    const mine = turn;
    await editor.edit();
    if (mine !== turn || origin!==editor.model.generation) return;
    const target = previous || {
      scope: scope.value, slide: editor.model.slide.id, element_ids: [...editor.selection], language: language.value,
    };
    if (target.scope === "selection" && !target.element_ids.length) {
      replace(output, note("Select one or more objects to review, then try again.", true));
      return;
    }
    const version = editor.version();
    const rerun = () => void run(mode, { ...target, language: language.value });
    active = { ...version, rerun };
    const words = ignored.get(target.language) || new Set<string>();
    ignored.set(target.language, words);
    const checks: Check[] = mode === "all" ? ["slides", "privacy", "proofread"] : [mode];
    const slide = editor.model.slides.findIndex(s => s.id === target.slide) + 1;
    const title = target.scope === "deck" ? "Whole deck" : target.scope === "selection"
      ? "Slide " + slide + " · " + target.element_ids.length + " selected" : "Slide " + slide;
    const again = action("Check again", () => scope.value === target.scope ? rerun() : run(mode));
    const header = h("p", { class: "assist-head", text: title + " · checking…" });
    replace(output, header);
    let failures = 0;
    await Promise.all(checks.map(async key => {
      const summary = h("summary", { text: names[key] + " · working…" });
      const result = h("div", {}, note(key === "slides" ? "Reading slides…" : "The first use of an agent can take a minute."));
      const section = h("details", { class: "assist-check", open: true, data: { check: key } }, summary, result);
      output.append(section);
      const body = { ...version, scope: target.scope, slide: target.slide, element_ids: target.element_ids };
      try {
        if (key === "proofread") {
          const report = await api.post<Report>("/assistant/proofread", { ...body, language: target.language, ignore: [...words] });
          if (mine !== turn) return;
          section.open = checks.length === 1 || !!(report.issues.length || report.skipped_count || report.reason || report.truncated);
          if (report.truncated || report.skipped_count || report.reason) failures++;
          suggestions(editor, result, report, words, rerun, async fixes => {
            if (mine !== turn || applying || editor.model.generation!==origin) return;
            applying = true;
            section.inert = true;
            again.hidden = true;
            header.textContent = "Applying selected corrections…";
            let ok: boolean;
            try {
              ok = await panel.correct(report.report_id, fixes);
            } finally { applying = false; section.inert = false; }
            if (mine !== turn) return;
            if (ok) { rerun(); return; }
            again.hidden = false;
            header.textContent = title;
            result.prepend(note("The changes could not be applied. Check the status bar and review the selection.", true));
            changed();
          });
        } else {
          const report = await api.post<Checks>("/assistant/" + key, body);
          if (mine !== turn) return;
          if (report.truncated) failures++;
          summary.textContent = names[key] + " · " + report.findings.length + (report.truncated ? "+" : "");
          section.open = checks.length === 1 || report.findings.length > 0 || report.truncated;
          findings(editor, result, report, key === "privacy");
        }
      } catch (e) {
        if (mine !== turn) return;
        failures++;
        summary.textContent = names[key] + " · unavailable";
        replace(result, note(reasonOf(e), true));
      }
    }));
    if (mine !== turn) return;
    header.textContent = title + " · revision " + version.revision + (failures ? " · incomplete" : "");
    output.append(again);
  }

  return { run, changed, cancel, reset() { cancel(); ignored.clear(); } };
}
