/** Start-up: ask the server for its state, show the current match (or begin one), and wire the page. The shared start-up screen leaves on ``slai:ready``. */
import { $, $$ } from "../../../tools/web/src/dom.js";
import { applyAppearance } from "../../../tools/web/src/theme.js";
import { api, ApiError } from "./api.js";
import { App, type Tab } from "./app.js";
import { optionsDialog, shiftMenu } from "./dialogs.js";
import { ACTIONS } from "./logic.js";
import { failed, finished, report, STAGE } from "./startup.js";
import type { Mode } from "./types.js";
import { View } from "./view.js";

function wire(app: App): void {
  const guide = $("#quick-guide");
  const guideButton = $("#guide-toggle");
  const setGuide = (open: boolean): void => { guide.classList.toggle("hidden", !open); guideButton.setAttribute("aria-expanded", String(open)); };
  guideButton.addEventListener("click", () => setGuide(guide.classList.contains("hidden")));
  document.addEventListener("click", (event) => { if (!guide.contains(event.target as Node) && event.target !== guideButton) setGuide(false); });

  const sidebar = $("#right-sidebar");
  const toggle = $("#sidebar-toggle");
  toggle.addEventListener("click", () => {
    const collapsed = sidebar.classList.toggle("collapsed");
    toggle.textContent = collapsed ? "❯" : "❮";
  });
  for (const tab of $$(".tab")) tab.addEventListener("click", () => app.showTab(tab.dataset["tab"] as Tab));

  const mode = $<HTMLSelectElement>("#mode-select");
  mode.addEventListener("change", () => {
    const wanted = mode.value as Mode;
    mode.blur();
    void app.restart({ mode: wanted }).then((started) => { if (!started && app.match) mode.value = app.match.mode; });
  });
  $("#new-btn").addEventListener("click", () => void app.restart());
  $("#options-btn").addEventListener("click", () => optionsDialog(app));
  // This application is its own home: the button opens the match setup instead of leaving the game.
  $("#home-btn").addEventListener("click", (event) => { event.preventDefault(); optionsDialog(app); });
  $("#restart-btn").addEventListener("click", () => void app.newMatch());
  $("#review-btn").addEventListener("click", () => { app.overlayHidden = true; app.changed(); });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") { setGuide(false); if (app.match?.over && !app.overlayHidden) { app.overlayHidden = true; app.changed(); } return; }
    if (event.ctrlKey || event.metaKey || event.altKey || document.querySelector("dialog[open]")) return;
    if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return;
    const action = ACTIONS[Number(event.key) - 1];
    if (action) app.select(action);
  });
}

async function start(): Promise<void> {
  try {
    report("Connecting to the Aether server ...", STAGE.server);
    applyAppearance({ theme: "dark", scale: 1, motion: "system" }, "soft");
    const boot = await api.bootstrap();
    report("Laying out the board ...", STAGE.board);
    const app = new App();
    const view = new View(app);
    app.onChooseShift = (cell, options) => {
      const anchor = $$<HTMLElement>("#board .tile")[cell];
      if (anchor) shiftMenu(app, anchor, cell, options);
    };
    app.subscribe(() => view.render());
    wire(app);
    await app.load(boot);
    view.render();
    finished();
  } catch (error) {
    failed(error instanceof ApiError ? error.friendly : error instanceof Error ? error.message : String(error));
  }
}

void start();
