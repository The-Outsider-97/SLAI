/** What the globe and the flat map have in common, so the rest of the application never asks which one is showing. */
import type { LonLat } from "./types.js";

export interface Label { name: string; lonLat: LonLat; rank: number }

/** Pointer events as the views report them: already turned into a longitude/latitude, or ``null`` when the pointer is off the planet. */
export interface PointerHooks {
  /** A button went down. Return true to take over the gesture (the view then does not move the camera, and reports ``move`` and ``up`` until release). */
  down?(at: LonLat | null, event: PointerEvent): boolean;
  move?(at: LonLat | null, event: PointerEvent): void;
  up?(at: LonLat | null, event: PointerEvent): void;
  /** A press and release with no drag in between (a click that the hooks did not take over). */
  click?(at: LonLat | null, event: PointerEvent): void;
  hover?(at: LonLat | null, event: PointerEvent | null): void;
  doubleClick?(at: LonLat | null, event: MouseEvent): void;
}

export type Surface = "albedo" | "physical" | "height" | "normal";

export interface SceneSettings {
  surface: Surface;
  quality: "auto" | "1024" | "2048" | "4096";
  /** Draw the original borders that are part of the surface picture (off when the political overlay replaces them). */
  originalBorders: boolean;
  labels: boolean;
}

export interface MapView {
  readonly kind: "globe" | "flat";
  readonly element: HTMLElement;
  /** The canvas that takes pointer events. */
  readonly surface: HTMLCanvasElement;
  hooks: PointerHooks;
  /** Show (or stop showing) the painted political canvas over the surface. */
  setOverlay(canvas: HTMLCanvasElement | null): void;
  /** The painted canvas changed; upload it again. */
  overlayChanged(): void;
  setLabels(labels: readonly Label[]): void;
  configure(settings: SceneSettings): Promise<void>;
  /** How many degrees of longitude one screen pixel covers at the middle of the view (to size click targets). */
  degreesPerPixel(): number;
  focus(at: LonLat, closeness?: number): void;
  home(): void;
  zoomBy(factor: number): void;
  /** Camera movement is disabled while a gesture of the editor (drawing, lasso) is in progress. */
  lock(locked: boolean): void;
  show(visible: boolean): void;
  dispose(): void;
}

export function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error(`Could not load ${src}. Check that the map images are in the application's assets folder.`));
    image.src = src;
  });
}

export const MAP_ASSETS = "/assets/maps";

/** The picture sizes available on disk; ``auto`` takes the middle one, and never more than the graphics card can hold. */
export function textureSize(quality: SceneSettings["quality"], maxTexture: number): 1024 | 2048 | 4096 {
  const wanted = quality === "auto" ? 2048 : Number(quality);
  const fit = Math.min(wanted, maxTexture);
  if (fit < 1024) throw new Error("This device cannot load even the smallest (1K) map textures.");
  return fit >= 4096 ? 4096 : fit >= 2048 ? 2048 : 1024;
}

/** Names that fit: biggest first, skipping any whose box overlaps one already placed. ``place`` maps a label to pixels or ``null`` when it is hidden. */
export function layoutLabels(labels: readonly Label[], place: (l: Label) => [number, number] | null, boxW: number, boxH: number, limit = 40): Array<{ name: string; x: number; y: number }> {
  const out: Array<{ name: string; x: number; y: number }> = [];
  for (const label of [...labels].sort((a, b) => b.rank - a.rank)) {
    const at = place(label);
    if (!at) continue;
    if (out.some((o) => Math.abs(o.x - at[0]) < boxW && Math.abs(o.y - at[1]) < boxH)) continue;
    out.push({ name: label.name, x: at[0], y: at[1] });
    if (out.length >= limit) break;
  }
  return out;
}
