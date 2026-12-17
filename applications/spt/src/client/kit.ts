/** The one place the shared SLAI UI kit (applications/tools/web) is imported from, so the relative path appears once. */
export { h, s, replace } from "../../../tools/web/src/dom.js";
export { createClient, queryString, ApiError } from "../../../tools/web/src/api.js";
export { glyph } from "../../../tools/web/src/icons.js";
export { appearanceControls, applyAppearance, normaliseAppearance, DEFAULT_APPEARANCE } from "../../../tools/web/src/theme.js";
export type { Appearance } from "../../../tools/web/src/theme.js";
export { toast, openDialog, confirmDialog, promptDialog, openMenu, saveBlob } from "../../../tools/web/src/ui.js";
export { labelled } from "../../../tools/web/src/dom.js";
export { mountIcons, themeToggle, ribbonTabs, sidePanel } from "../../../tools/web/shell/shell.js";
