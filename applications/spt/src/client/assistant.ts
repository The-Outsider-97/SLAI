/** The Assistant section: SLAI's agents read the deck (or a document) and propose; nothing changes until a proposal is applied.
 *  Agent calls run beside the edit queue, so the editor stays usable while an agent loads. Only applying goes through the queue. */
import { h, labelled, openDialog, queryString, replace } from "./kit.js";
import { action, note, reasonOf, reviews } from "./review.js";
import type { Editor, State } from "./types.js";

interface Planned { title: string; lines: string[]; notes: string[] }
interface Outline { id: string; name: string; slides: Planned[]; truncated: boolean; partial: boolean }
interface Status {
  agents: { label: string; purpose: string; present: boolean }[];
  writer: boolean;
  health: { calls: number; basis: string; operations: { agent: string; operation: string; calls: number; failures: number; mean_ms?: number }[] };
}
interface Entry { revision?: { before: number; after: number }; at: number; kind: string; agent: string; detail: { source?: string; slides?: number; corrections?: number; language?: string; scope?: string; providers?: string[] } }
interface Audit { recorded: boolean; mirrored?: boolean; reason?: string }
type Applied = State & { audit: Audit; corrected?: number };

const AGENTS: Record<string, string> = { "slai.reader_agent": "Reader Agent", "slai.language_agent": "Language Agent", "slai.writer": "SLAI Writer" };

interface Parts {
  output: HTMLElement; language: HTMLSelectElement; scope: HTMLSelectElement;
  finishTools: () => void; show: () => void;
}

export function assistant(editor: Editor, parts: Parts) {
  let turn = 0;
  const show = (...content: (Node | null)[]) => replace(parts.output, ...content);
  const review = reviews(editor, {
    ...parts,
    start() { turn++; parts.finishTools(); parts.show(); },
    correct: (report_id, fixes) => apply("/assistant/proofread/apply", { report_id, fixes }, next => "Corrected " + next.corrected),
  });
  let generation = "";

  /** Run one agent task, showing that it is working and then what it found or why it could not. */
  async function ask<T>(working: string, task: () => Promise<T>, done: (result: T) => void): Promise<void> {
    const mine = ++turn, origin=editor.model.generation;
    review.cancel();
    parts.show();
    show(note(`${working} The first use of an agent can take a minute.`));
    try {
      await editor.edit();
      if (mine !== turn || origin!==editor.model.generation) return;
      const result = await task();
      if (mine !== turn) return;
      done(result);
      parts.show(); // now that it has its length, bring it into view
    } catch (e) {
      if (mine !== turn) return;
      show(note(reasonOf(e), true));
      if(origin===editor.model.generation)editor.message("The agent could not finish", true);
    }
  }

  /* ------------------------------------------------------------------------------------------------- Reader Agent */
  function fromDocument(): void {
    parts.finishTools();
    const origin=editor.model.generation, api=editor.api;
    const file = h("input", { type: "file", id: "documentFile", accept: ".docx,.pdf,.md,.txt,.html" });
    const status = h("p", { class: "muted", attrs: { role: "status" } });
    const dialog = openDialog<Outline>({
      title: "Slides from a document", size: "narrow",
      body: [labelled("Document", file, { hint: "Word, PDF, Markdown, text or HTML. The Reader Agent reads it on this computer." }), status],
      actions: [{ label: "Read document", kind: "primary", run: async (): Promise<Outline> => {
        const picked = file.files?.[0];
        if (!picked) throw Error("Choose a document first.");
        status.textContent = "Reading the document. The first use can take a minute.";
        try {
          await editor.edit();
          if(editor.model.generation!==origin)throw Error("Return to the original presentation.");
          return await api.upload<Outline>("/assistant/outline" + queryString({ name: picked.name, ...editor.version() }), picked);
        } catch (e) {
          status.textContent = "";
          throw Error(reasonOf(e));
        }
      } }],
    });
    void dialog.result.then((outline) => { if (outline && editor.model.generation===origin) choose(outline); });
  }

  function choose(outline: Outline): void {
    const boxes = outline.slides.map((_, i) => h("input", { id: "plan-" + i, type: "checkbox", checked: true }));
    const count = note("");
    const refresh = () => { count.textContent = boxes.filter(box => box.checked).length + " of " + boxes.length + " selected"; };
    const toggle = (checked: boolean) => { boxes.forEach(box => { box.checked = checked; }); refresh(); };
    boxes.forEach(box => { box.onchange = refresh; });
    refresh();
    const rows = outline.slides.map((slide, i) =>
      h("div", { class: "assist-planned" }, boxes[i]!,
        h("span", {},
          h("label", { htmlFor: boxes[i]!.id }, h("strong", { text: slide.title })),
          h("span", { class: "muted", text: slide.lines.join("\n") }),
          slide.notes.length ? h("details", {}, h("summary", { text: "Preview speaker notes" }), slide.notes.join("\n")) : null)));
    openDialog<true>({
      title: "Slides from " + outline.name,
      body: [
        h("p", { text: "Choose the slides to insert after the current slide. One Undo removes them together." }),
        outline.partial ? note("The Reader Agent recovered only part of the document. Compare the preview with the original.", true) : null,
        outline.truncated ? note("Only the first 60 slides are listed. Import the remaining sections separately.", true) : null,
        h("div", { class: "row" }, action("Select all", () => toggle(true)), action("Clear", () => toggle(false)), count),
        h("div", { class: "assist-outline" }, ...rows),
      ],
      actions: [{ label: "Add slides", kind: "primary", run: async (): Promise<true> => {
        const picks = boxes.flatMap((box, i) => (box.checked ? [i] : []));
        if (!picks.length) throw Error("Tick at least one slide.");
        const added = await apply("/assistant/outline/apply", { outline_id: outline.id, picks }, () => `Added ${picks.length} slide${picks.length === 1 ? "" : "s"} from ${outline.name}`);
        if (!added) throw Error("The slides were not added. The reason is shown in the status bar.");
        return true;
      } }],
    });
  }

  /** Send an accepted proposal through the edit queue; say so if it could not be written to the record. */
  async function apply(path: string, body: Record<string, unknown>, done: (next: Applied) => string): Promise<boolean> {
    const origin=editor.model.generation;
    await editor.edit();
    if(editor.model.generation!==origin)return false;
    let ok = false;
    await editor.enqueue(async () => {
      const next = await editor.api.post<Applied>(path, { ...editor.version(), slide: editor.model.slide.id, ...body });
      if (path === "/assistant/outline/apply") editor.select([]);
      editor.render(next);
      const warning = !next.audit.recorded ? "Change record unavailable. " + next.audit.reason
        : next.audit.mirrored === false ? "Recorded locally. " + next.audit.reason : "";
      editor.message(done(next) + (warning ? " · " + warning : ""), !!warning);
      ok = true;
    });
    return ok;
  }

  function status(): Promise<void> {
    return ask("Reading agent activity.", () => editor.api.get<Status>("/assistant"), ({ agents, health, writer }) => show(
      h("p", { class: "assist-head", text: "Agent activity" }),
      note(health.calls + " calls recorded. Counts cover " + health.basis + "."),
      ...health.operations.map(op => h("div", {}, h("strong", { text: op.agent + " · " + op.operation }),
        note(op.calls + " calls · " + op.failures + " failed" + (op.mean_ms === undefined ? "" : " · average " + Math.round(op.mean_ms) + " ms")))),
      h("p", { class: "assist-head", text: "Available modules" }),
      note("A detected module may still need a model or another package to run."),
      h("ul", { class: "assist-list" }, ...agents.map(agent => h("li", {},
        h("strong", { text: agent.label }), note(agent.purpose + (agent.present ? " · detected" : " · missing"), !agent.present)))),
      note(writer ? "Writer detected. Dutch spelling also needs a Dutch dictionary." : "Writer absent. English can use the SLAI providers directly. Dutch requires Writer."),
      action("Refresh", status),
    ));
  }

  /* --------------------------------------------------------------------------------------------- Provenance Agent */
  function history(): Promise<void> {
    return ask("Reading the record.",
      () => editor.api.get<{ intact: boolean; records: Entry[] }>("/assistant/history"),
      ({ intact, records }) => show(
        h("p", { class: "assist-head", text: "Changes made from agent proposals" }),
        note(intact ? "The record is intact." : "The record has been altered or damaged since it was written.", !intact),
        !intact ? note("Unverified entries are hidden.") : records.length
          ? h("ul", { class: "assist-list" }, ...records.map((r) =>
            h("li", {},
              h("strong", { text: AGENTS[r.agent] || r.agent }),
              r.revision ? note("Revision " + r.revision.before + " → " + r.revision.after) : null,
              h("p", { text: r.kind === "slides.imported" ? `Added ${r.detail.slides} slides from ${r.detail.source}` : `Corrected ${r.detail.corrections} in the text` }),
              r.detail.providers ? note([r.detail.scope, r.detail.language, ...r.detail.providers].join(" · ")) : null,
              h("p", { class: "muted", text: new Date(r.at * 1000).toLocaleString() }))))
          : note("No agent has changed this deck yet."),
      ));
  }

  function reset(): void {
    turn++;
    review.reset();
    show(note("Choose a review scope on the Assistant tab. Checks run locally. Only the changes you accept are applied."));
  }
  reset();
  return {
    fromDocument, status, history, reset,
    slides: () => review.run("slides"), proofread: () => review.run("proofread"),
    privacy: () => review.run("privacy"), all: () => review.run("all"),
    beforeSharing() {
      document.querySelector<HTMLButtonElement>('[aria-controls="tabAssistant"]')?.click();
      parts.scope.value = "deck";
      void review.run("all");
    },
    changed() {
      if (generation && generation !== editor.model.generation) reset();
      generation = editor.model.generation;
      review.changed();
    },
  };
}
