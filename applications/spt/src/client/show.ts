/** The presenter console and the audience window. Both poll the show that the local process is running. */
import { ApiError, applyAppearance, createClient, normaliseAppearance, s, type Appearance } from "./kit.js";
import { draw, notesOf, setAssetSource, type Scene } from "./scene.js";
import { transitionFrame } from "./transitions.js";

interface Cue { key: string; asset_id: string; volume: number; age: number }
interface Frame {
  music?: { asset_id: string; volume: number; loop: boolean } | null; sounds?: Cue[];
  idle?: boolean; show_id?: string; sequence: number; moving?: boolean; ended?: boolean; blank?: boolean; paused?: boolean;
  slide_id: string; title: string; number: number; total: number; cue: number; cue_count: number; notes: any[];
  slides?: { id: string; title: string; hidden: boolean }[];
  scene?: Scene | null; outgoing: Scene; transition?: { kind: string; direction: string; progress: number } | null;
}

const $ = <T extends HTMLElement = HTMLElement>(id: string): T => document.getElementById(id) as unknown as T;
const queryParams=new URLSearchParams(location.search);
const sid=queryParams.get("sid")||sessionStorage.getItem("spt-show");
const base=sid&&/^[a-f0-9]{24}$/.test(sid)?"/api/docs/"+sid:"/api";
const api=createClient({slug:"spt",base});
setAssetSource(id=>base+"/images/"+id);
const link=document.querySelector<HTMLAnchorElement>('a[target="spt-audience"]')!;
if(sid){link.href="/present.html?audience=1&sid="+encodeURIComponent(sid);link.target="spt-audience-"+sid;}
const exit=()=>{if(queryParams.has("window"))window.close();else location.replace("/?resume=1");};   // back to the project that was open, not to Home

const audience = new URLSearchParams(location.search).has("audience");
document.body.classList.toggle("audience", audience);
$("console").hidden = audience;
const screen = document.getElementById("screen") as unknown as SVGSVGElement;
const showSlides = $<HTMLSelectElement>("showSlides");
const view = audience ? "audience" : "presenter";
let state: Frame | null = null;
let timer: number | undefined;
let epoch = 0;
let acting = false;

/* Sound plays in the audience window when one is open, so it is not heard twice. */
const channel = new BroadcastChannel("spt-show-"+sid);
const heard = new Set<string>();
let audienceSeen = 0;
let muted = false;
let refused = false;   // the browser has not yet let this window make sound
let music: HTMLAudioElement | null = null;
let musicId = "";
let effects: HTMLAudioElement[] = [];
if (audience) {
  // Only a window that can be heard takes the sound over from the presenter.
  const beat = () => channel.postMessage(refused || muted ? "gone" : "audience");
  beat();
  window.setInterval(beat, 1000);
  window.addEventListener("pagehide", () => channel.postMessage("gone"));
} else channel.onmessage = (e) => { audienceSeen = e.data === "audience" ? Date.now() : 0; };

function startPlaying(player: HTMLAudioElement): void {
  player.play().then(() => { refused = false; $("soundOn").hidden = true; }, (e: Error) => {
    if (e.name === "NotAllowedError") { refused = true; $("soundOn").hidden = false; }   // the browser wants a click first
  });
}
function hear(frame: Frame): void {
  const silent = muted || (!audience && Date.now() - audienceSeen < 2500);
  if (silent || frame.paused || frame.blank || frame.ended || frame.idle) {
    effects.forEach((a) => a.pause());
    effects = [];
  }
  for (const cue of frame.sounds ?? []) {
    if (heard.has(cue.key)) continue;
    heard.add(cue.key);
    if (silent || frame.paused || cue.age > 1.5) continue;
    const player = new Audio(base+"/media/" + cue.asset_id);
    player.volume = cue.volume;
    effects.push(player);
    startPlaying(player);
  }
  const wanted = frame.idle ? null : frame.music;
  if (!wanted || wanted.asset_id !== musicId) {
    music?.pause();
    music = null;
    musicId = "";
  }
  if (!wanted) return;
  if (!music) {
    music = new Audio(base+"/media/" + wanted.asset_id);
    musicId = wanted.asset_id;
  }
  music.loop = wanted.loop;
  music.volume = wanted.volume;
  if (silent || frame.paused) music.pause();
  else if (music.paused && !music.ended) startPlaying(music);
}

const friendly = (e: unknown) => (e instanceof ApiError ? e.friendly : e instanceof Error ? e.message : String(e));
const report = (e: unknown) => { $(audience ? "endMessage" : "showStatus").textContent = friendly(e); };

function paint(frame: Frame): void {
  state = frame;
  if (frame.idle) {
    hear(frame);
    screen.replaceChildren();
    $("endMessage").textContent = "Waiting for a presentation";
    if (!audience) exit();
    return;
  }
  hear(frame);
  if (!audience) {
    if (frame.slides) {
      showSlides.replaceChildren(...frame.slides.map((item, i) => new Option(`${i + 1} · ${item.title}${item.hidden ? " (hidden)" : ""}`, item.id)));
      showSlides.value = frame.slide_id;
    }
    $("showTitle").textContent = frame.title;
    $("progress").textContent = `Slide ${frame.number} of ${frame.total} · Cue ${frame.cue} of ${frame.cue_count}`;
    $("showNotes").textContent = notesOf(frame.notes);
    for (const [action, pressed] of [["blank", frame.blank], ["pause", frame.paused]] as const)
      document.querySelector(`[data-control=${action}]`)!.setAttribute("aria-pressed", String(Boolean(pressed)));
    $("showStatus").textContent = "";
  }
  $("endMessage").textContent = frame.ended && !frame.blank ? "End of presentation" : "";
  if (!("scene" in frame)) return;
  const focused = (document.activeElement as SVGElement | null)?.dataset?.["object"];
  screen.replaceChildren();
  if (!frame.scene) return;
  const { width: w, height: ht } = frame.scene.canvas;
  const box = `0 0 ${w} ${ht}`;
  screen.setAttribute("viewBox", box);
  const contents = s("svg", { attrs: { x: 0, y: 0, width: w, height: ht, viewBox: box, overflow: "hidden" } });
  const incoming = draw(frame.scene, { activate: (id) => void control("activate", id) });
  if (frame.transition) {
    const { kind, direction, progress } = frame.transition;
    contents.append(...transitionFrame(incoming, draw(frame.outgoing), kind, direction, progress, w, ht));
  } else contents.append(incoming);
  screen.append(contents);
  if (focused) screen.querySelector<SVGElement>(`[data-object="${CSS.escape(focused)}"][role=link]`)?.focus({ preventScroll: true });
}
function schedule(): void {
  window.clearTimeout(timer);
  timer = window.setTimeout(poll, state?.moving ? 16 : 350);
}
async function poll(): Promise<void> {
  const current = epoch;
  if (acting) return;
  try {
    const query: Record<string, string | number | undefined> = { view, show_id: state?.show_id };
    if (state?.show_id && !state.moving) query["since"] = state.sequence;
    const frame = await api.get<Frame>("/show/frame", query);
    if (epoch === current) paint(frame);
  } catch (e) {
    if (epoch === current) report(e);
  } finally {
    if (epoch === current) schedule();
  }
}
async function control(action: string, target?: string): Promise<void> {
  if (acting || !state?.show_id) return;
  acting = true;
  ++epoch;
  window.clearTimeout(timer);
  try {
    const result = await api.post<Frame>("/show/control", { show_id: state.show_id, sequence: state.sequence, action, target, view });
    if (!audience && action === "stop") {
      exit();
      return;
    }
    paint(result);
  } catch (e) {
    report(e);
  } finally {
    acting = false;
    schedule();
  }
}
for (const b of document.querySelectorAll<HTMLButtonElement>("[data-control]")) b.onclick = () => void control(b.dataset["control"]!);
$("exit").onclick = () => void control("stop");
$("jump").onclick = () => void control("jump", showSlides.value);
$("full").onclick = () => void $("stage").requestFullscreen().catch(report);
$("stage").onclick = () => void control("next");
$("soundOn").onclick = (e) => { e.stopPropagation(); if (state) hear(state); $("soundOn").hidden = true; };
$("mute").onclick = () => {
  muted = !muted;
  $("mute").setAttribute("aria-pressed", String(muted));
  if (state) hear(state);
};
const KEYS: Record<string, string> = {
  arrowright: "next", arrowdown: "next", pagedown: "next", " ": "next", n: "next", enter: "next",
  arrowleft: "back", arrowup: "back", pageup: "back", backspace: "back", p: "back", b: "blank", ".": "blank", escape: "stop",
};
document.addEventListener("keydown", (e) => {
  const target = e.target as Element;
  if (e.altKey || e.ctrlKey || e.metaKey || e.repeat || target.closest("select") || (target.closest("button,a,[role=link]") && [" ", "Enter"].includes(e.key))) return;
  const action = KEYS[e.key.toLowerCase()];
  if (action) {
    e.preventDefault();
    void control(action);
  }
});
void api.get<{ appearance: Partial<Appearance> }>("/config").then((c) => applyAppearance(normaliseAppearance(c.appearance), "soft")).catch(report);
void poll();
