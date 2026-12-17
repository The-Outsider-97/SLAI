/** The draft journal: work that is not in the document yet (words being typed, a field being changed, a drag in progress, a key
 *  value being entered) is kept on disk by the server, so a crash, a closed tab or a killed process does not lose it.
 *
 *  A draft is the list of operations that would finish the work, plus what the document held when it began. It is bound to its
 *  presentation (session), the revision it began on and its target. The editor sends the newest one about every 400 ms while
 *  work continues and waits for the server's acknowledgement, which comes after the write is on disk. Nothing in a draft changes
 *  the document: restoring one is a single ordinary edit, so one Undo takes it back.
 *
 *  Longest loss: 400 ms of the newest typing or dragging plus one round trip, and only for work that never reached a flush
 *  (blur, tab or window switch, page hide). After an acknowledgement nothing is lost. */
import { ApiError, confirmDialog, h, openDialog } from "./kit.js";
import { clientFor } from "./tabs.js";
import type { Editor, Op, State } from "./types.js";

export type DraftKind = "text" | "fields" | "gesture" | "keyframe";
export interface Draft { kind: DraftKind; slide: string; ops: Op[]; summary: string; expect?: Record<string, unknown>; preview?: { text?: string } }
export interface DraftRow {
  session: string; key: string; seq: number; document: string; base: number; kind: DraftKind; state: string; saved: number;
  summary?: string; preview?: { text?: string }; slide?: string; ops?: number; open?: boolean; changed?: boolean; damaged?: boolean; title?: string;
}
interface Entry { gen: string; key: string; began: number; seq: number; timer: number; provide: () => Draft | null; work: Promise<void>; kept: boolean; sent?: string }

const WAIT = 400;
export const DRAFT_WAIT_MS = WAIT;

export function draftLog(editor: Editor, hooks: { recovered(note: string): void; changed(): void; homeOpen(): boolean }) {
  const entries = new Map<string, Entry>();
  let composing = false, failure = "", offering = false;
  const id = (gen: string, key: string) => gen + "|" + key;
  const generation = () => editor.model?.generation ?? "";
  const busy = () => [...entries.values()].filter((e) => e.timer || e.sent !== undefined && !e.kept).length;

  /** Keep this work. `provide` is asked for the newest version when the write goes out, so a burst sends one draft. */
  function put(key: string, provide: () => Draft | null): void {
    const gen = generation();
    if (!gen) return;
    let entry = entries.get(id(gen, key));
    if (!entry) {
      entry = { gen, key, began: editor.model.revision, seq: 0, timer: 0, provide, work: Promise.resolve(), kept: false };
      entries.set(id(gen, key), entry);
    }
    entry.provide = provide;
    if (!entry.timer) entry.timer = window.setTimeout(() => void send(entry!), WAIT);
    hooks.changed();
  }

  function send(entry: Entry): Promise<void> {
    window.clearTimeout(entry.timer);
    entry.timer = 0;
    if (composing) {   // an IME is mid-word: what is in the field is not the person's text yet
      entry.timer = window.setTimeout(() => void send(entry), 150);
      return entry.work;
    }
    const draft = entry.provide();
    if (!draft) { hooks.changed(); return entry.work; }
    const seq = ++entry.seq;
    entry.sent = String(seq);
    entry.work = entry.work.then(async () => {
      try {
        const result = await clientFor(entry.gen).post<{ accepted: boolean; reason?: string }>("/drafts", {
          base: entry.began, kind: draft.kind, key: entry.key, seq,
          body: { slide: draft.slide, ops: draft.ops, summary: draft.summary, ...(draft.expect ? { expect: draft.expect } : {}), ...(draft.preview ? { preview: draft.preview } : {}) },
        });
        entry.kept = result.accepted || result.reason === "disabled";
        failure = "";
      } catch (e) {
        failure = e instanceof Error ? e.message : String(e);
      }
      hooks.changed();
    });
    return entry.work;
  }

  /** Send everything waiting now and wait until the server has it on disk. False if a write failed. */
  async function flush(): Promise<boolean> {
    const waiting = [...entries.values()];
    await Promise.all(waiting.map((e) => (e.timer ? send(e) : e.work)));
    return !failure;
  }

  async function close(key: string, state: "committed" | "canceled", gen = generation()): Promise<void> {
    const entry = entries.get(id(gen, key));
    if (!entry) return;
    window.clearTimeout(entry.timer);
    entry.timer = 0;
    entries.delete(id(gen, key));
    await entry.work;
    if (!entry.seq) { hooks.changed(); return; }
    for (let attempt = 0; attempt < 2; attempt++) {
      try { await clientFor(gen).post("/drafts/close", { key, state, seq: entry.seq }); break; } catch { /* once more, then it simply stays on file */ }
    }
    hooks.changed();
  }

  /** The work went into the document: close its draft. If the edit did not land (the revision did not move) the draft stays. */
  async function applied(key: string, before: number, work: Promise<unknown>, gen = generation()): Promise<void> {
    await work;
    if (editor.model?.generation === gen && editor.model.revision > before) await close(key, "committed", gen);
    else { const e = entries.get(id(gen, key)); if (e) { window.clearTimeout(e.timer); e.timer = 0; entries.delete(id(gen, key)); } hooks.changed(); }
  }

  /** Last chance as the page goes away: nothing can be awaited, so the browser is asked to finish the request. */
  function lastChance(): void {
    for (const entry of entries.values()) {
      if (!entry.timer) continue;
      const draft = entry.provide();
      if (!draft) continue;
      void fetch("/api/docs/" + encodeURIComponent(entry.gen) + "/drafts", {
        method: "POST", keepalive: true, headers: { "X-SLAI-Spt": "1", "Content-Type": "application/json" },
        body: JSON.stringify({ base: entry.began, kind: draft.kind, key: entry.key, seq: ++entry.seq,
          body: { slide: draft.slide, ops: draft.ops, summary: draft.summary, ...(draft.expect ? { expect: draft.expect } : {}), ...(draft.preview ? { preview: draft.preview } : {}) } }),
      }).catch(() => undefined);
    }
  }
  document.addEventListener("visibilitychange", () => { if (document.hidden) void flush(); });
  window.addEventListener("blur", () => void flush());
  window.addEventListener("pagehide", lastChance);

  /* ---------------------------------------------------------------- offering what survived */
  const when = (t: number) => new Date(t * 1000).toLocaleString();
  async function restore(row: DraftRow, gen: string, force = false): Promise<State | null> {
    try {
      const result = await clientFor(gen).post<{ applied: boolean; state?: State }>("/drafts/restore", {
        generation: editor.model.generation, revision: editor.model.revision, key: row.key, ...(force ? { force: true } : {}) });
      return result.applied ? result.state ?? null : null;
    } catch (e) {
      if (e instanceof ApiError && e.status === 409 && !force) {
        const go = await confirmDialog({ title: "The presentation changed", confirmLabel: "Restore anyway", danger: true,
          message: "The presentation changed after this edit began, so restoring it may overwrite newer work. Restore it anyway? Undo will take it back." });
        return go ? restore(row, gen, true) : null;
      }
      throw e;
    }
  }

  /** Offer the unfinished edits of the open presentation. Never while Home is showing (it lists them) or an IME is composing. */
  async function offer(): Promise<void> {
    if (offering || !editor.model) return;
    if (hooks.homeOpen()) return;
    offering = true;
    try {
      while (composing) await new Promise((r) => setTimeout(r, 300));
      const gen = generation();
      const rows = (await clientFor(gen).get<DraftRow[]>("/drafts")).filter((r) => !entries.has(id(gen, r.key)));
      if (!rows.length || generation() !== gen) return;
      const list = h("div", { class: "draft-list" });
      let dialog: ReturnType<typeof openDialog>;
      const items = new Map<string, HTMLElement>();
      const done = (row: DraftRow) => { items.get(row.key)?.remove(); if (!items.size || ![...items.values()].some((n) => n.isConnected)) dialog.close(); };
      for (const row of rows) {
        const note = row.damaged ? "This draft was damaged and cannot be restored." : row.changed ? "The presentation changed after this edit began." : "";
        const box = h("section", { class: "rbody draft-item" },
          h("strong", { text: row.damaged ? "Unreadable draft" : row.summary || "Unfinished edit" }),
          h("small", { text: when(row.saved) }),
          ...(row.preview?.text ? [h("blockquote", { class: "draft-preview", text: row.preview.text.slice(0, 280) })] : []),
          ...(note ? [h("p", { class: "muted", text: note })] : []));
        const status = h("p", { attrs: { role: "status" } });
        const restoreButton = h("button", { type: "button", class: "btn small", text: row.changed ? "Review and restore…" : "Restore",
          on: { click: async () => {
            try {
              const next = await restore(row, gen);
              if (!next) return;
              editor.render(next);
              hooks.recovered("Draft recovered · Undo takes it back");
              done(row);
            } catch (e) { status.textContent = e instanceof Error ? e.message : String(e); }
          } } });
        const discard = h("button", { type: "button", class: "btn small", text: "Discard",
          on: { click: async () => {
            if (!await confirmDialog({ title: "Discard this unfinished edit?", message: "It will be removed from the recovery journal.", confirmLabel: "Discard", danger: true })) return;
            await clientFor(gen).post("/drafts/discard", { session: row.session, key: row.key });
            done(row);
          } } });
        box.append(...(row.damaged ? [] : [restoreButton]), discard, status);
        items.set(row.key, box);
        list.append(box);
      }
      dialog = openDialog({ title: "Unfinished edits found", noCancel: true,
        body: [h("p", { text: "These were being typed or dragged when the editor last stopped. They are not in your presentation yet." }), list],
        actions: [{ label: "Decide later", run: () => true }] });
    } finally { offering = false; }
  }

  return { put, close, applied, flush, offer, restore, count: busy, failure: () => failure,
    compose(on: boolean) { composing = on; },
    waiting: () => [...entries.values()].some((e) => e.timer !== 0) };
}
export type DraftLog = ReturnType<typeof draftLog>;
