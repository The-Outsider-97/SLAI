/** The editor chrome of SLAI Writer, for any SLAI application: pictures from the design, the light/dark switch, ribbon tabs and
 *  collapsible side panels. Markup lives in the application's page and is styled by ../shell.css; this file adds the behaviour.
 *  Menus, dialogs, toasts and appearance settings are not here: they come from ../src/ui.js and ../src/theme.js.
 *
 *  It sits beside web/src rather than inside it on purpose: every application's `--check` expects a compiled file for each module in
 *  web/src, so a module added there would mark every already-built application as incomplete. Only applications that import this
 *  one need it (add "../tools/web/shell/**\/*.ts" to their tsconfig.build.json). */
import { h, s } from "../src/dom.js";
import { glyph, registerGlyph } from "../src/icons.js";

registerGlyph("file", ["M6.5 3.5h8l4 4v12a1 1 0 0 1-1 1h-11a1 1 0 0 1-1-1v-15a1 1 0 0 1 1-1z", "M14 3.5V8h4.5"]);
registerGlyph("redo", ["M15 7l4.5 4.5L15 16", "M19 11.5h-8a6 6 0 0 0-6 6"]);
registerGlyph("play", ["M8 5.5l11 6.5-11 6.5z"]);
registerGlyph("folder-open", ["M3.5 7a1 1 0 0 1 1-1h5l2 2.5h7a1 1 0 0 1 1 1V11", "M3 19l2.5-8h16L19 19a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1z"]);
registerGlyph("eye", ["M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z", "M12 9.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5z"]);

registerGlyph("cut", ["M6 4.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5z", "M6 14.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5z", "M8.2 8.2L20 18", "M8.2 15.8L20 6"]);
registerGlyph("paste", ["M8.5 5H6a1 1 0 0 0-1 1v13a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V6a1 1 0 0 0-1-1h-2.5", "M9 3.5h6v3H9z"]);
registerGlyph("duplicate", ["M8 8h11.5v11.5H8z", "M4.5 15.5v-11h11", "M13.75 11v5.5", "M11 13.75h5.5"]);
registerGlyph("shield", ["M12 3.5l7.5 3v5c0 4.7-3.2 7.7-7.5 9-4.3-1.3-7.5-4.3-7.500-9v-5z"]);
registerGlyph("history", ["M4.5 12a7.5 7.5 0 1 0 2.2-5.3", "M4.5 4.5v3h3", "M12 8v4.5l3 1.8"]);

/** Fill every `[data-ico]` / `[data-glyph]` element under `root` with its icon. With `pictures`, `data-ico` names one of Writer's
 *  design pictures (served at /assets/ico-<name>.png and tinted with the text colour); otherwise, and where an element has no
 *  picture, the shared outline glyph named by `data-glyph` is drawn. */
export function mountIcons(root: ParentNode, pictures: boolean): void {
  for (const el of Array.from(root.querySelectorAll<HTMLElement>("[data-glyph]"))) {
    const picture = pictures ? el.dataset["ico"] : undefined;
    let icon: Element;
    if (picture && /^[a-z0-9-]+$/.test(picture)) {
      const span = h("span", { class: "dico", attrs: { "aria-hidden": "true" } });
      span.style.setProperty("--ico", `url("/assets/ico-${picture}.png")`);
      icon = span;
    } else icon = glyph(el.dataset["glyph"] ?? "info");
    el.querySelector(":scope > .dico, :scope > .glyph")?.remove();
    el.prepend(icon);
  }
}

function knob(face: "light" | "dark"): SVGSVGElement {
  const svg = s("svg", { class: `knob ${face}`, attrs: { viewBox: "0 0 24 24", "aria-hidden": "true", focusable: "false" } });
  if (face === "dark") svg.appendChild(s("path", { attrs: { d: "M15.5 4.2a8 8 0 1 0 4.3 11.4A6.6 6.6 0 0 1 15.5 4.2z", fill: "currentColor" } }));
  else {
    const star = Array.from({ length: 16 }, (_, i) => {
      const r = i % 2 === 0 ? 10 : 2.6, a = (Math.PI * i) / 8 - Math.PI / 2;
      return `${(12 + r * Math.cos(a)).toFixed(2)},${(12 + r * Math.sin(a)).toFixed(2)}`;
    }).join(" ");
    svg.appendChild(s("polygon", { attrs: { points: star, fill: "currentColor" } }));
  }
  return svg;
}

const systemDark = (): MediaQueryList => window.matchMedia("(prefers-color-scheme: dark)");
export function isDark(root: HTMLElement = document.documentElement): boolean {
  const theme = root.dataset["theme"];
  return theme === "dark" || theme === "contrast" || (theme !== "light" && systemDark().matches);
}

/** The pill switch of the design: an 8-point star for light, a crescent for dark. `onChange` applies and stores the choice;
 *  call `paint()` after the theme is changed some other way (a settings dialog). */
export function themeToggle(onChange: (dark: boolean) => void): { el: HTMLButtonElement; paint(): void } {
  const button = h("button", { class: "theme-toggle", type: "button", attrs: { role: "switch", "aria-label": "Dark appearance", title: "Light / dark" } },
    h("span", { class: "knob-disc" }, knob("light"), knob("dark")));
  const show = (dark: boolean): void => { button.setAttribute("aria-checked", String(dark)); button.dataset["dark"] = String(dark); };
  const paint = (): void => show(isDark());
  paint();
  button.addEventListener("click", () => {
    const dark = !isDark();
    show(dark);
    const root = document.documentElement;
    root.classList.add("theme-fade");
    window.setTimeout(() => root.classList.remove("theme-fade"), 600);
    onChange(dark);
  });
  systemDark().addEventListener("change", paint);
  return { el: button, paint };
}

/** Wire a `role="tablist"` whose tabs name their panel in `aria-controls`. Arrow keys move between tabs. */
export function ribbonTabs(list: HTMLElement): { select(id: string): void } {
  const tabs = Array.from(list.querySelectorAll<HTMLButtonElement>('[role="tab"]'));
  const select = (id: string): void => {
    for (const tab of tabs) {
      const on = tab.getAttribute("aria-controls") === id;
      tab.setAttribute("aria-selected", String(on));
      tab.tabIndex = on ? 0 : -1;
      const panel = document.getElementById(tab.getAttribute("aria-controls") ?? "");
      if (panel) panel.hidden = !on;
    }
  };
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => select(tab.getAttribute("aria-controls") ?? ""));
    tab.addEventListener("keydown", (event) => {
      const move = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
      if (!move) return;
      event.preventDefault();
      const next = tabs[(i + move + tabs.length) % tabs.length];
      next?.focus();
      next?.click();
    });
  });
  select(tabs.find((t) => t.getAttribute("aria-selected") === "true")?.getAttribute("aria-controls") ?? tabs[0]?.getAttribute("aria-controls") ?? "");
  return { select };
}

/** Wire a side panel (`.eside`) that shows either its narrow icon rail (`.rail`) or its full content (`.full`). Any
 *  `[data-panel-open]` / `[data-panel-close]` button inside it opens or closes it; a rail button may name a `<details>` to reveal. */
export function sidePanel(panel: HTMLElement): { setOpen(open: boolean): void } {
  const setOpen = (open: boolean): void => {
    panel.dataset["open"] = String(open);
    const rail = panel.querySelector<HTMLElement>(":scope > .rail"), full = panel.querySelector<HTMLElement>(":scope > .full");
    if (rail) rail.hidden = open;
    if (full) full.hidden = !open;
  };
  panel.addEventListener("click", (event) => {
    const button = (event.target as Element).closest<HTMLElement>("[data-panel-open], [data-panel-close]");
    if (!button) return;
    const open = button.hasAttribute("data-panel-open");
    setOpen(open);
    const section = button.dataset["panelOpen"] ? document.getElementById(button.dataset["panelOpen"]) : null;
    if (section instanceof HTMLDetailsElement) section.open = true;
    panel.querySelector<HTMLElement>(open ? "[data-panel-close]" : "[data-panel-open]")?.focus();
  });
  setOpen(panel.dataset["open"] !== "false");
  return { setOpen };
}
