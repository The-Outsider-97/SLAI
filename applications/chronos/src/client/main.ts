import { h } from "../../../tools/web/src/dom.js";
import { applyAppearance, normaliseAppearance } from "../../../tools/web/src/theme.js";
import { api, ApiError } from "./api.js";
import { App } from "./app.js";
import { Board } from "./board.js";
import { Board3D } from "./board3d.js";
import { BoardModel } from "./board-model.js";
import { choiceDialog, gameOverDialog, newGameDialog } from "./dialogs.js";
import { boardSwitches, renderControls, renderHeader, renderSide } from "./panels.js";
import { toast } from "../../../tools/web/src/ui.js";
import { failed, finished, report, STAGE } from "./startup.js";
import { Timeline } from "./timeline.js";

/** Start-up: ask the server for its state, load the current game, show the page. The shared start-up screen shows each real stage and leaves on ``slai:ready``. */
async function start(): Promise<void> {
  try {
    report("Connecting to the Chronos server ...", STAGE.server);
    const boot = await api.bootstrap();
    report(boot.slai.available ? "Waking the SLAI player ..." : "SLAI is not available here; scripted opponents only ...", STAGE.slai);
    const app = new App();
    await app.load(boot);
    report("Setting up the board ...", STAGE.game);
    mount(app);
    finished();
    if (!app.match) newGameDialog(app);
  } catch (error) {
    failed(error instanceof ApiError ? error.friendly : error instanceof Error ? error.message : String(error));
  }
}

function mount(app: App): void {
  const root = document.getElementById("root");
  if (!root) throw new Error("Missing #root");
  const header = h("header", { class: "top glass" });
  const left = h("aside", { class: "col left glass", attrs: { "aria-label": "Controls and log" } });
  const right = h("aside", { class: "col right glass", attrs: { "aria-label": "SLAI, scoreboard, games and settings" } });
  const model = new BoardModel(app);
  const board = new Board(app, model);
  const board3d = new Board3D(app, model, { failed: (reason) => { app.view3dFailed = reason; toast(`The 3D board is not available (${reason}). Showing the flat board.`, { kind: "error" }); app.changed(); } });
  const timeline = new Timeline(app);
  const viewbar = h("div", { class: "viewbar-host" });
  const stage = h("section", { class: "stage", attrs: { "aria-label": "Board" } }, viewbar, board.el, board3d.el);
  root.replaceChildren(h("div", { class: "app" }, header, h("main", { class: "main" }, left, stage, right), timeline.el));

  app.onChoiceNeeded = () => choiceDialog(app);
  app.onGameOver = () => gameOverDialog(app);
  let appearance = "";
  let barShown = "";
  const render = (): void => {
    const p = app.prefs;
    const next = normaliseAppearance({ theme: p.theme as never, scale: typeof p.scale === "number" ? p.scale : 1, motion: p.motion as never });
    const key = JSON.stringify(next);
    if (key !== appearance) { appearance = key; applyAppearance(next, "soft"); }
    renderHeader(app, header);
    renderControls(app, left);
    renderSide(app, right);
    const three = app.view === "3d";
    document.body.dataset["board"] = app.boardStyle;
    document.body.dataset["view"] = app.view;
    board.el.hidden = three;
    const barKey = `${app.view}/${app.boardStyle}/${app.webgl}`;
    if (barKey !== barShown) { barShown = barKey; viewbar.replaceChildren(boardSwitches(app, () => board3d.resetView())); }
    board3d.update();
    if (!three) board.update();
    timeline.update();
    document.body.classList.toggle("side-hidden", app.sidebarHidden);
  };
  app.subscribe(render);
  render();
}

void start();
