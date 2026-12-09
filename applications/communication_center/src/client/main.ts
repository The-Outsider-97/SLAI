/** SLAI Communication Center: sign-in, passphrase change and the tabs an account is permitted to use. */
import { h, labelled, replace, announce, $ } from "../../../tools/web/src/dom.js";
import { toast } from "../../../tools/web/src/ui.js";
import { ApiError, get, post, setProof, whenSessionEnds } from "./api.js";
import { Administration, auditView } from "./admin.js";
import { Records, type RecordsView } from "./records.js";
import type { Session } from "./model.js";

type Tab = RecordsView | "audit" | "admin";

const root = $("#root");
const ADMIN = ["accounts.manage", "keys.manage", "retention.manage", "integrity.verify"];
let session: Session | null = null;

function passwordInput(autocomplete: string): HTMLInputElement {
  return h("input", { type: "password", required: true, attrs: { autocomplete } });
}

function framed(title: string, intro: string, fields: HTMLElement[], submit: string, run: () => Promise<void>, extra: HTMLElement | null = null): void {
  const error = h("div", { class: "notice err", hidden: true, attrs: { role: "alert" } });
  const action = h("button", { class: "btn primary", type: "submit", text: submit });
  replace(root, h("main", { class: "gate" }, h("form", { class: "card", on: { submit: (event) => {
    event.preventDefault();
    action.disabled = true;
    error.hidden = true;
    run().catch((cause: unknown) => {
      const message = cause instanceof ApiError || cause instanceof Error ? cause.message : "Something went wrong.";
      error.textContent = message;
      error.hidden = false;
      announce(message, "assertive");
    }).finally(() => { action.disabled = false; });
  } } },
    h("h1", { text: title }), h("p", { class: "muted", text: intro }), fields, error,
    h("div", { class: "row end" }, extra, action))));
  root.querySelector("input")?.focus();
}

function showLogin(message = ""): void {
  session = null;
  document.querySelectorAll("dialog").forEach((dialog) => dialog.remove());
  const user = h("input", { type: "text", required: true, attrs: { autocomplete: "username", spellcheck: "false", maxlength: "48" } });
  const password = passwordInput("current-password");
  const identity = h("input", { type: "password", attrs: { autocomplete: "off" } });
  framed("SLAI Communication Center", message || "Sign in with your communication account.", [
    labelled("User name", user), labelled("Passphrase", password),
    h("details", {}, h("summary", { text: "This account is bound to a SLAI identity" }), labelled("Identity token", identity)),
  ], "Sign in", async () => {
    const body: Record<string, string> = { user: user.value.trim(), password: password.value };
    if (identity.value) body["identity_token"] = identity.value;
    const result = await post<Session & { proof: string }>("/login", body);
    password.value = "";
    setProof(result.proof);
    start(result);
  });
}

function showPasswordChange(current: Session, forced: boolean): void {
  const old = passwordInput("current-password");
  const next = passwordInput("new-password");
  const again = passwordInput("new-password");
  const identity = h("input", { type: "password", attrs: { autocomplete: "off" } });
  framed("Change your passphrase",
    forced ? "Your passphrase was set by an administrator. Choose your own before continuing." : "All your sessions end when it changes.",
    [labelled("Current passphrase", old), labelled("New passphrase", next, { hint: "At least 15 characters." }), labelled("Repeat new passphrase", again),
      h("details", {}, h("summary", { text: "This account is bound to a SLAI identity" }), labelled("Identity token", identity))],
    "Change passphrase", async () => {
      if (next.value !== again.value) throw new Error("The new passphrases differ.");
      const body: Record<string, string> = { user: current.user, password: old.value, new_password: next.value };
      if (identity.value) body["identity_token"] = identity.value;
      await post("/password", body);
      setProof("");
      showLogin("Passphrase changed. Sign in with the new one.");
    }, forced ? null : h("button", { class: "btn", type: "button", text: "Back", on: { click: () => start(current) } }));
}

function start(current: Session): void {
  session = current;
  if (current.must_change) { showPasswordChange(current, true); return; }
  const may = (permission: string): boolean => current.permissions.includes(permission);
  const records = may("read") ? new Records(current) : null;
  const administration = ADMIN.some(may) ? new Administration(current) : null;
  const tabs: [Tab, string][] = [];
  if (records) tabs.push(["timeline", "Timeline"], ["graph", "Agent graph"], ["sessions", "Sessions"]);
  if (may("audit.read")) tabs.push(["audit", "Audit"]);
  if (administration) tabs.push(["admin", "Administration"]);
  const panel = h("div", { class: "panel", attrs: { role: "tabpanel", tabindex: "-1" } });
  const buttons = new Map<Tab, HTMLButtonElement>();
  const open = (tab: Tab): void => {
    for (const [name, button] of buttons) {
      button.setAttribute("aria-selected", name === tab ? "true" : "false");
      button.classList.toggle("active", name === tab);
    }
    if (tab === "audit") replace(panel, auditView());
    else if (tab === "admin" && administration) replace(panel, administration.mount());
    else if (records && tab !== "admin") replace(panel, records.mount(tab));
  };
  const bar = h("div", { class: "seg tabs", attrs: { role: "tablist", "aria-label": "Views" } }, tabs.map(([name, label]) => {
    const button = h("button", { type: "button", text: label, attrs: { role: "tab" }, on: { click: () => open(name) } });
    buttons.set(name, button);
    return button;
  }));
  replace(root,
    h("header", { class: "top" },
      h("h1", { text: "Communication Center" }),
      h("span", { class: "grow" }),
      h("span", { class: "muted", attrs: { "data-testid": "who" }, text: `${current.user} · ${current.permissions.join(", ") || "no permissions"}` }),
      h("button", { class: "btn small", type: "button", text: "Change passphrase", on: { click: () => showPasswordChange(current, false) } }),
      h("button", { class: "btn small", type: "button", text: "Sign out", on: { click: () => {
        post("/logout").then(() => { setProof(""); showLogin("You are signed out."); })
          .catch((error: unknown) => toast(error instanceof Error ? error.message : "Sign-out failed.", { kind: "error" }));
      } } })),
    h("nav", {}, bar),
    h("main", {}, panel));
  const first = tabs[0];
  if (first) open(first[0]);
  else replace(panel, h("div", { class: "empty", text: "This account has no permissions. Ask an administrator." }));
}

whenSessionEnds(() => { if (session) showLogin("Your session has ended. Sign in again."); });

get<Session & { signed_in: boolean }>("/state")
  .then((state) => { if (state.signed_in) start(state); else showLogin(); })
  .catch((error: unknown) => replace(root, h("main", { class: "gate" }, h("div", { class: "notice err", attrs: { role: "alert" }, text: error instanceof Error ? error.message : "The application is not available." }))));
