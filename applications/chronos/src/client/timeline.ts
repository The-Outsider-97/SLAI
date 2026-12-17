/** The temporal timeline: one execution slot per active rule budget (five by default). While planning it shows the person's own moves (reorder, remove) and a "?" for the other side; after a turn it shows both
 *  sides' revealed moves and what became of each, and follows the playback. Past turns can be browsed. */
import { h } from "../../../tools/web/src/dom.js";
import { glyph } from "../../../tools/web/src/icons.js";
import type { App } from "./app.js";
import { OUTCOME_TEXT, SIDE_NAME, indexOf, slotCount, tileName } from "./logic.js";
import type { MoveRecord, Side, SlotRecord } from "./types.js";

export class Timeline {
  readonly el: HTMLElement;
  constructor(private readonly app: App) { this.el = h("footer", { class: "timeline", attrs: { "aria-label": "Temporal timeline" } }); }

  private token(side: Side, text: string, title: string, extra = ""): HTMLElement {
    return h("span", { class: `token p${side}${extra}`, text, attrs: { title } });
  }

  update(): void {
    const app = this.app;
    const m = app.match;
    this.el.replaceChildren();
    if (!m) return;
    const size = m.rules.size;
    const slots = h("div", { class: "slots", attrs: { role: "list" } });
    const planning = app.canPlan;
    const record = app.playback?.record ?? (app.reviewing !== null ? app.history[app.reviewing] : app.lastRecord);
    const upto = app.playback ? app.playback.frame : Infinity;
    const total = slotCount(m.rules);
    for (let i = 0; i < total; i++) {
      const slot = h("div", { class: "slot", attrs: { role: "listitem" } });
      slot.appendChild(h("span", { class: "n", text: String(i + 1) }));
      if (planning && app.viewer !== null) {
        const mv = app.draft.moves[i];
        slot.classList.toggle("empty", !mv);
        if (mv) {
          const delay = mv.action === "delay";
          slot.classList.toggle("tactical-delay", delay);
          const piece = m.board.pieces.find((p) => p.id === mv.piece);
          const to = indexOf(size, mv.to[0], mv.to[1]);
          slot.appendChild(h("div", { class: "line" }, this.token(app.viewer, delay ? "⏳" : mv.piece, delay ? "Tactical delay: intentionally empty execution slot" : `${piece?.kind ?? ""}`), h("b", { text: delay ? "Delay" : tileName(size, to) })));
          slot.appendChild(h("div", { class: "mini" },
            h("button", { class: "iconbtn tiny", type: "button", attrs: { "aria-label": `Move ${mv.piece} earlier` }, disabled: i === 0, on: { click: () => { app.draft.shift(mv.piece, -1); app.changed(); } } }, glyph("chevron-left")),
            h("button", { class: "iconbtn tiny", type: "button", attrs: { "aria-label": `Move ${mv.piece} later` }, disabled: i >= app.draft.length - 1, on: { click: () => { app.draft.shift(mv.piece, 1); app.changed(); } } }, glyph("chevron-right")),
            h("button", { class: "iconbtn tiny", type: "button", attrs: { "aria-label": `Remove ${mv.piece}'s move` }, on: { click: () => { app.draft.remove(mv.piece); app.changed(); } } }, glyph("close"))));
        } else slot.appendChild(h("span", { class: "hint-text", text: i === app.draft.length ? "Next order" : "Unused" }));
        slot.appendChild(h("div", { class: "line foe" }, this.token(app.viewer === 0 ? 1 : 0, "?", "Hidden until the turn is played", " hidden")));
      } else if (record) {
        const whole = app.history.find((turn) => turn.turn === record.turn) ?? record;
        const data: SlotRecord | undefined = whole.slots.find((resolved) => resolved.slot === i);
        const start = record.slots[0]?.slot ?? 0;
        const shown = !!data && i < start + upto;
        slot.classList.toggle("now", !!app.playback && i + 1 === start + upto);
        slot.classList.toggle("future", !shown && !!app.playback);
        for (const side of [0, 1] as Side[]) {
          const mv: MoveRecord | undefined = shown ? data?.moves.find((q) => q.side === side) : undefined;
          const planned = record.plans[side]?.[i];
          if (mv) slot.appendChild(h("div", { class: `line outcome-${mv.outcome}` }, this.token(side, mv.outcome === "delay" ? "⏳" : mv.piece, SIDE_NAME[side]), h("span", { class: "outcome-text", text: mv.outcome === "delay" ? "Delay" : `${OUTCOME_TEXT[mv.outcome] ?? mv.outcome} ${tileName(size, mv.to)}` })));
          else if (planned && !app.playback) slot.appendChild(h("div", { class: "line" }, this.token(side, planned.action === "delay" ? "⏳" : planned.piece, SIDE_NAME[side]), h("span", { class: "outcome-text", text: planned.action === "delay" ? "Delay" : tileName(size, indexOf(size, planned.to[0], planned.to[1])) })));
          else if (!shown && app.playback) slot.appendChild(h("div", { class: "line foe" }, this.token(side, "?", "Not yet played", " hidden")));
        }
        if (shown && data && data.eliminated.length) slot.appendChild(h("div", { class: "fallen", text: `✕ ${data.eliminated.join(", ")}` }));
      } else slot.classList.add("empty");
      slots.appendChild(slot);
    }

    const turns = app.history.length;
    const at = app.reviewing ?? turns - 1;
    const nav = h("div", { class: "turnnav" },
      h("button", { class: "iconbtn tiny", type: "button", attrs: { "aria-label": "Previous turn" }, disabled: turns === 0 || at <= 0 || app.playing, on: { click: () => app.setReview(Math.max(0, at - 1)) } }, glyph("chevron-left")),
      h("span", { class: "muted", text: turns === 0 ? "No turns played yet" : app.reviewing !== null ? `Reviewing turn ${app.history[at]?.turn ?? at + 1} of ${turns}` : `Last turn played: ${app.lastRecord?.turn ?? turns}` }),
      h("button", { class: "iconbtn tiny", type: "button", attrs: { "aria-label": "Next turn" }, disabled: app.reviewing === null || app.playing, on: { click: () => app.setReview(at + 1 >= turns ? null : at + 1) } }, glyph("chevron-right")),
      app.reviewing !== null ? h("button", { class: "textbtn", type: "button", text: "Back to the game", on: { click: () => app.setReview(null) } }) : null,
      app.playing ? h("button", { class: "textbtn", type: "button", text: "Skip playback", on: { click: () => app.skipPlayback() } }) : null);
    this.el.append(h("div", { class: "timeline-head" }, h("h3", { text: "Temporal timeline" }), nav), slots);
  }
}
