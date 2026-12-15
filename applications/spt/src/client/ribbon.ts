/** Keeps every ribbon tab one row tall at any width. Each group is already a single row; when the window is too narrow
 *  the active tab first shows its buttons as icons only, and then moves its last groups, whole, into a "More" tray. The
 *  groups are the page's own elements (moved, not copied), so every command, shortcut and listener keeps working. */
import { h } from "./kit.js";

const gap = 1;   // pixels of slack before a row counts as overflowing
const over = (panel: HTMLElement): boolean => panel.scrollWidth > panel.clientWidth + gap;

export function ribbon(root: HTMLElement) {
  const panels = [...root.querySelectorAll<HTMLElement>(".ribbon-panel")];
  const trays = new Map<HTMLElement, { tray: HTMLElement; button: HTMLButtonElement; moved: HTMLElement[]; mark: Map<HTMLElement, HTMLElement | null> }>();

  // Icon-only buttons need a name on hover: use their words.
  for (const b of root.querySelectorAll<HTMLElement>(".rbtn[data-glyph]")) if (!b.title) b.title = (b.textContent || "").trim();

  function tray(panel: HTMLElement) {
    let made = trays.get(panel);
    if (made) return made;
    const button = h("button", {
      class: "rbtn more-btn", type: "button", text: "More ▾",
      attrs: { "aria-haspopup": "true", "aria-expanded": "false", "aria-label": "More commands", title: "More commands" },
    });
    const box = h("div", { class: "ribbon-more", attrs: { role: "group", "aria-label": "More commands" } });
    box.hidden = true;
    const slot = h("div", { class: "ribbon-group more-group" }, h("div", { class: "ribbon-controls" }, button), h("span", { class: "ribbon-label", text: "" }));
    const open = (value: boolean): void => {
      box.hidden = !value;
      button.setAttribute("aria-expanded", String(value));
      if (value) {
        const edge = panel.getBoundingClientRect();
        box.style.top = edge.bottom + "px";
        box.style.right = Math.max(0, window.innerWidth - edge.right) + "px";
        box.querySelector<HTMLElement>("button, input, select")?.focus();
      }
    };
    button.onclick = () => open(box.hasAttribute("hidden"));
    box.addEventListener("keydown", (event) => { if (event.key === "Escape") { open(false); button.focus(); } });
    document.addEventListener("pointerdown", (event) => {
      if (!box.hasAttribute("hidden") && !box.contains(event.target as Node) && !button.contains(event.target as Node)) open(false);
    });
    made = { tray: box, button, moved: [], mark: new Map() };
    (made as { slot?: HTMLElement }).slot = slot;
    document.body.append(box);
    trays.set(panel, made);
    return made;
  }

  function restore(panel: HTMLElement): void {
    const made = trays.get(panel);
    if (!made) return;
    for (const group of made.moved) {
      const before = made.mark.get(group) ?? null;
      panel.insertBefore(group, before && before.parentElement === panel ? before : null);
    }
    made.moved = [];
    made.mark.clear();
    made.tray.hidden = true;
    (made as { slot?: HTMLElement }).slot?.remove();
  }

  /** Lay out `panel` (the one on screen) for the room it has. */
  function fit(panel: HTMLElement): void {
    if (panel.hidden || !panel.clientWidth) return;
    restore(panel);
    panel.classList.remove("compact");
    if (!over(panel)) return;
    panel.classList.add("compact");
    if (!over(panel)) return;
    const made = tray(panel);
    const slot = (made as unknown as { slot: HTMLElement }).slot;
    panel.append(slot);
    const groups = [...panel.querySelectorAll<HTMLElement>(":scope > .ribbon-group:not(.more-group)")];
    for (let i = groups.length - 1; i >= 0 && over(panel); i--) {
      const group = groups[i]!;
      made.mark.set(group, group.nextElementSibling === slot ? null : (group.nextElementSibling as HTMLElement));
      made.moved.unshift(group);
      made.tray.prepend(group);
    }
    // The tray is a ribbon of its own: its groups keep their rows and wrap onto more lines only there.
    made.tray.className = "ribbon-more ribbon-panel";
    for (const group of made.moved) group.classList.add("in-tray");
  }

  function all(): void {
    for (const panel of panels) {
      if (!panel.hidden) fit(panel);
    }
  }
  const watch = new ResizeObserver(() => all());
  watch.observe(root);
  window.addEventListener("resize", all);
  for (const panel of panels) new MutationObserver(all).observe(panel, { attributes: true, attributeFilter: ["hidden"] });
  // Groups moved back to the ribbon lose their tray style.
  const clean = new MutationObserver(() => { for (const g of root.querySelectorAll(".ribbon-group.in-tray")) if (!g.closest(".ribbon-more")) g.classList.remove("in-tray"); });
  clean.observe(root, { childList: true, subtree: true });
  requestAnimationFrame(all);
  return { fit: all };
}
