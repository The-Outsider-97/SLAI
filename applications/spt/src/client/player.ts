/** The show inside an exported web page. It draws with the editor's own scene and transition code; the movement was
 *  sampled when the page was made, so nothing here needs the deck format or a server. */
import { s } from "./kit.js";
import { frameReader, type FrameParts, draw, setAssetSource, SLIDE_CSS, type Command, type Scene } from "./scene.js";
import { transitionFrame } from "./transitions.js";

interface Cue { asset: string; volume: number; at: number }
interface Segment { routes?: Record<string,FrameParts[]>; step?: number; frames: (Partial<Command>[] | null)[]; sounds: Cue[] }
interface Page {
  id: string; hidden: boolean; scene: Scene; segments: Segment[];
  transition: { kind: string; duration: number; direction?: string; sound?: { asset_id: string; volume: number } };
}
interface Deck { title: string; step: number; slides: Page[]; assets: Record<string, string>; music: { asset_id: string; volume: number; loop: boolean } | null }

const $ = <T extends Element = HTMLElement>(id: string): T => document.getElementById(id) as unknown as T;
const deck = JSON.parse($("show").textContent!) as Deck;
const screen = $<SVGSVGElement>("screen");
setAssetSource((id) => deck.assets[id] ?? "");
document.head.append(Object.assign(document.createElement("style"), { textContent: SLIDE_CSS }));

let page = deck.slides.findIndex((p) => !p.hidden);
if (page < 0) page = 0;
let part = 0;
let ended = false;
let muted = false;
let started = false;
let animation = 0;
let routeStart=0;
let timers: number[] = [];
let playing: HTMLAudioElement[] = [];
let music: HTMLAudioElement | null = null;
const history: [number, number][] = [];

/** The scene as it is after `index` samples of a segment. */
function sceneAt(of: Page, segment: number, index: number): Scene {
  const frames = of.segments[segment]!.frames;
  let at = Math.min(index, frames.length - 1);
  while (at > 0 && !frames[at]) at--;
  const known = new Map(of.scene.commands.map((c) => [c.id, c]));
  const commands = (frames[at] ?? []).map((p) => ({ ...known.get(p.id!)!, reveal: undefined, ...p }) as Command);
  return { ...of.scene, commands };
}
const settled = (of: Page, segment: number): Scene => sceneAt(of, segment, Number.MAX_SAFE_INTEGER);

function hush(): void {
  cancelAnimationFrame(animation);
  timers.forEach((t) => window.clearTimeout(t));
  timers = [];
  playing.forEach((a) => a.pause());
  playing = [];
}
function sound(asset: string, volume: number, after: number): void {
  timers.push(window.setTimeout(() => {
    if (muted || !deck.assets[asset]) return;
    const audio = new Audio(deck.assets[asset]);
    audio.volume = volume;
    playing.push(audio);
    void audio.play().catch(() => {});
  }, after * 1000));
}
function paint(scene: Scene, outgoing?: Scene, progress = 1): void {
  const { width: w, height: h } = scene.canvas;
  const box = `0 0 ${w} ${h}`;
  screen.setAttribute("viewBox", box);
  const incoming = draw(scene, { activate: (id) => follow(id) });
  const contents = s("svg", { attrs: { x: 0, y: 0, width: w, height: h, viewBox: box, overflow: "hidden" } });
  const { kind, direction } = deck.slides[page]!.transition;
  contents.append(...(outgoing && progress < 1 ? transitionFrame(incoming, draw(outgoing), kind, direction || "left", progress, w, h) : [incoming]));
  screen.replaceChildren(contents);
}
/** Run the current segment from its start; `outgoing` is the slide being left, while its transition lasts. */
function run(outgoing?: Scene, route?: FrameParts[]): void {
  hush();
  ended = false;
  const of = deck.slides[page]!, segment = of.segments[part]!, entry = of.transition;
  if (part === 0 && entry.sound) sound(entry.sound.asset_id, entry.sound.volume, 0);
  for (const cue of segment.sounds) sound(cue.asset, cue.volume, cue.at);
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const step = segment.step || deck.step;
  const moving = !reduce && outgoing && entry.kind !== "cut" ? entry.duration : 0;
  const read = outgoing && route ? frameReader(outgoing, of.scene) : undefined;
  const length = Math.max(moving, reduce ? 0 : (segment.frames.length - 1) * step);
  const began = performance.now();
  routeStart=route && moving ? began : 0;
  let last = -1, painted=0;
  const tick = (now: number): void => {
    const seconds = Math.max(0, (now - began) / 1000), index = reduce ? segment.frames.length-1 : Math.floor(seconds / step);
    if (index !== last || seconds < moving) {
      if (seconds < moving && read && route) {
        const sample=Math.max(0, Math.round(seconds/moving*(route.length-1)));
        if (sample!==painted) paint(read(route[sample]));
        painted=sample;
      } else {
        paint(sceneAt(of, part, index), seconds < moving ? outgoing : undefined, moving ? seconds / moving : 1);
        last=index;
      }
    }
    if (seconds <= length) animation = requestAnimationFrame(tick);
    else paint(settled(of, part));
  };
  if (moving && read && route) paint(read(route[0]));
  else paint(sceneAt(of, part, reduce ? segment.frames.length-1 : 0), outgoing, moving ? 0 : 1);
  animation = requestAnimationFrame(tick);
  $("where").textContent = `${page + 1} / ${deck.slides.length}`;
}
function visit(target: number): void {
  const outgoing = settled(deck.slides[page]!, part);
  const route=deck.slides[page].segments[part].routes?.[deck.slides[target].id];
  history.push([page, part]);
  page = target;
  part = 0;
  run(outgoing, route);
}
function next(): void {
  if (!started) return start();
  if (ended) return;
  if (part + 1 < deck.slides[page]!.segments.length) { part++; return run(); }
  const target = deck.slides.findIndex((p, i) => i > page && !p.hidden);
  if (target >= 0) return visit(target);
  ended = true;
  hush();
  music?.pause();
  screen.replaceChildren();
  $("where").textContent = "End of presentation";
}
function back(): void {
  if (!started) return;
  const departing=deck.slides[page];
  let reverse=false;
  if (ended) ended = false;
  else if (part > 0) part--;
  else if (history.length) { [page, part] = history.pop()!; reverse=true; }
  else return;
  hush();
  if (!muted) void music?.play().catch(() => {});
  const previous=deck.slides[page];
  const frames=previous.segments[part].routes?.[departing.id];
  if (reverse && frames && departing.transition.duration && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const read=frameReader(previous.scene, departing.scene), now=performance.now();
    const start=routeStart ? now-Math.max(0,departing.transition.duration*1000-(now-routeStart)) : now;
    let last=-1;
    routeStart=0;
    const tick=(now:number)=>{
      const p=Math.max(0, (now-start)/(1000*departing.transition.duration));
      if (p>=1) { paint(settled(previous,part)); return; }
      const sample=Math.round((1-p)*(frames.length-1));
      if(sample!==last) paint(read(frames[sample]));
      last=sample;
      animation=requestAnimationFrame(tick);
    };
    tick(now);
  } else paint(settled(previous, part));
  $("where").textContent = `${page + 1} / ${deck.slides.length}`;
}
function follow(id: string): void {
  const command = deck.slides[page]!.scene.commands.find((c) => c.id === id);
  const target = deck.slides.findIndex((p) => p.id === command?.action?.slide_id);
  if (target >= 0) visit(target);
}
function start(): void {
  if (started) return;
  started = true;
  $("start").hidden = true;
  if (deck.music && deck.assets[deck.music.asset_id]) {
    music = new Audio(deck.assets[deck.music.asset_id]);
    music.loop = deck.music.loop;
    music.volume = deck.music.volume;
    if (!muted) void music.play().catch(() => {});
  }
  run();
  screen.focus();
}

paint(sceneAt(deck.slides[page]!, 0, 0));
$("start").onclick = (e) => { e.stopPropagation(); start(); };
screen.addEventListener("click", () => next());
$("next").onclick = () => next();
$("back").onclick = () => back();
$("full").onclick = () => void (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()).catch(() => {});
$("sound").onclick = () => {
  muted = !muted;
  $("sound").setAttribute("aria-pressed", String(!muted));
  $("sound").textContent = muted ? "Sound off" : "Sound";
  if (muted) { playing.forEach((a) => a.pause()); music?.pause(); }
  else if (!ended) void music?.play().catch(() => {});
};
const KEYS: Record<string, () => void> = {
  arrowright: next, arrowdown: next, pagedown: next, " ": next, n: next, enter: next,
  arrowleft: back, arrowup: back, pageup: back, backspace: back, p: back,
};
document.addEventListener("keydown", (e) => {
  if (e.altKey || e.ctrlKey || e.metaKey || e.repeat) return;
  if ((e.target as Element).closest("button,[role=link]") && [" ", "Enter"].includes(e.key)) return;
  const action = KEYS[e.key.toLowerCase()];
  if (action) { e.preventDefault(); action(); }
});
