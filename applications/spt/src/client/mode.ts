/** What the two on-slide tools (cropping and motion paths) share: the instruction bar above the slide, an overlay drawn in
 *  an object's own coordinates, and taking over the mouse and keys while they are open. */
import { h, replace } from "./kit.js";

const bar = (): HTMLElement => document.getElementById("modeBar")!;
export function modeBar(text: string, ...actions: HTMLElement[]): void {
  replace(bar(), h("span", { class: "grow", text }), ...actions);
  bar().hidden = false;
}
export function closeModeBar(): void {
  bar().hidden = true;
  replace(bar());
}
export const modeButton = (text: string, run: () => void, primary = false): HTMLButtonElement =>
  h("button", { class: primary ? "btn small primary" : "btn small", type: "button", text, on: { click: run } });

/** The pointer in the overlay's own coordinates, and the size there of one screen pixel. */
export function localPoint(layer: SVGGraphicsElement, e: MouseEvent): { x: number; y: number } {
  const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(layer.getScreenCTM()!.inverse());
  return { x: p.x, y: p.y };
}
export function pixel(node: SVGGraphicsElement): number {
  const m = node.getScreenCTM();
  return m && m.a ? 1 / Math.hypot(m.a, m.b) : 1;
}

export interface ModeEvents {
  down(e: PointerEvent): void;
  move(e: PointerEvent): void;
  up(e: PointerEvent): void;
  key(e: KeyboardEvent): void;
}
/** While `open()` is true the slide's usual handlers do not see the pointer or the keys. */
export function takeOver(surface: SVGSVGElement, open: () => boolean, events: ModeEvents): void {
  const only = <E extends Event>(run: (e: E) => void) => (e: Event) => {
    if (!open()) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    run(e as E);
  };
  surface.addEventListener("pointerdown", only<PointerEvent>((e) => { if (e.button === 0) events.down(e); }), true);
  surface.addEventListener("pointermove", only<PointerEvent>(events.move), true);
  surface.addEventListener("pointerup", only<PointerEvent>(events.up), true);
  surface.addEventListener("pointercancel", only<PointerEvent>(events.up), true);
  surface.addEventListener("dblclick", only(() => {}), true);
  surface.addEventListener("contextmenu", only(() => {}), true);
  window.addEventListener("keydown", (e) => {
    if (!open() || (e.target as Element).closest("input, textarea, select, dialog, .menu")) return;
    events.key(e);
  }, true);
}
