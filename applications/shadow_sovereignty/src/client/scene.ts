/** The map on screen: the globe (or, without WebGL2, the flat atlas) and the painted political overlay. It decides what to draw from the model, the
 *  editor and the preferences, repaints at most once per frame, and gives the rest of the application one place to ask for a camera move. */
import { FlatView } from "./flat.js";
import { GlobeView } from "./globe.js";
import { isChanged, OverlayPainter } from "./paint.js";
import { isTerritory, type WorldModel } from "./model.js";
import type { Editor } from "./editor.js";
import { loadImage, MAP_ASSETS, type Label, type MapView, type PointerHooks, type SceneSettings } from "./view.js";
import type { LonLat, Prefs } from "./types.js";

export type Mode = "globe" | "flat";
export type MapStyle = "original" | "borders" | "colours";

export class Scene {
  readonly host: HTMLElement;
  readonly painter: OverlayPainter;
  readonly globe: GlobeView | null;
  readonly flat: FlatView;
  /** Why the globe is not available (shown once), or ``null`` when it is. */
  readonly globeProblem: string | null;
  mode: Mode;
  /** Told when the map pictures cannot be loaded (the application shows it). */
  onProblem: (message: string) => void = () => undefined;
  /** The ids marked while browsing (outside Edit). */
  browse = new Set<number>();
  private frame = 0;

  constructor(private readonly model: WorldModel, private readonly editor: Editor, private prefs: Prefs) {
    this.painter = new OverlayPainter(model.w, model.h);
    let globe: GlobeView | null = null, problem: string | null = null;
    try { globe = new GlobeView(); } catch (error) { problem = error instanceof Error ? error.message : "The globe could not start."; }
    this.globe = globe;
    this.globeProblem = problem;
    this.flat = new FlatView();
    this.flat.setMapSize(model.w, model.h);
    this.mode = globe ? "globe" : "flat";
    this.host = document.createElement("div");
    this.host.className = "scene";
    if (globe) this.host.appendChild(globe.element);
    this.host.appendChild(this.flat.element);
    this.show(this.mode);
    loadImage(`${MAP_ASSETS}/hydrology-cleanup.png`).then((image) => { this.painter.setCleanup(image); this.requestPaint(); }, () => undefined);   // optional picture
  }

  get view(): MapView { return this.mode === "globe" && this.globe ? this.globe : this.flat; }
  private views(): MapView[] { return this.globe ? [this.globe, this.flat] : [this.flat]; }

  setHooks(hooks: PointerHooks): void { for (const v of this.views()) v.hooks = hooks; }

  show(mode: Mode): void {
    this.mode = mode === "globe" && !this.globe ? "flat" : mode;
    this.globe?.show(this.mode === "globe");
    this.flat.show(this.mode === "flat");
    this.requestPaint();
  }

  setPrefs(prefs: Prefs): void { this.prefs = prefs; this.globe?.setSpin(prefs.rotate && !this.editor.active); void this.configure(); this.requestPaint(); }

  /** How ownership is shown. ``auto`` keeps the original picture until the first territorial change has been made. */
  style(): MapStyle {
    const m = this.prefs.map;
    if (m === "original" || m === "borders" || m === "colours") return m;
    return this.model.summary.cursor > 0 || this.editor.active ? "colours" : "original";
  }

  /** Settles when the map pictures of the first configuration have loaded (or failed, which has been reported): what the start-up screen waits for. */
  readonly pictures: Promise<void> = new Promise((resolve) => { this.picturesLoaded = resolve; });
  private picturesLoaded: () => void = () => undefined;

  async configure(): Promise<void> {
    const settings: SceneSettings = { surface: this.prefs.texture, quality: this.prefs.quality, originalBorders: this.style() === "original" && this.prefs.borders, labels: this.prefs.labels };
    try { await Promise.all(this.views().map((v) => v.configure(settings))); } catch (error) { this.onProblem(error instanceof Error ? error.message : "The map pictures could not be loaded."); }
    this.picturesLoaded();
  }

  // ------------------------------------------------------------------------------------------------------------------------------- painting
  /** Ask for a repaint on the next frame (several requests in one frame cost one repaint). */
  requestPaint(): void {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => { this.frame = 0; this.paintNow(); });
  }

  private paintNow(): void {
    const { model, editor, prefs } = this, style = this.style();
    const preview = editor.active ? editor.previewOwners() : null;
    const features = editor.active ? editor.previewFeatures() : undefined;
    const selected = editor.active ? editor.selected : this.browse;
    const landmasses = editor.active ? editor.landmasses : new Set<number>();
    const gesture = editor.active && editor.gesture.length > 1 ? editor.gesture : null;
    const draft = gesture ? { points: gesture, closed: true } : editor.active && editor.draft.length ? { points: editor.draft, closed: editor.draftClosed() } : null;
    const marks = editor.active ? editor.parts : [];
    const authored = model.vectors().some(isChanged) || (features !== undefined && [...features.values()].some((f) => !!f.geometry));
    const something = selected.size > 0 || landmasses.size > 0 || draft !== null || marks.length > 0 || preview !== null;
    const wanted = style !== "original" || something || authored;
    if (!wanted) { for (const v of this.views()) v.setOverlay(null); this.setLabels(); return; }
    this.painter.paint(model, {
      ...(preview ? { owners: preview } : {}), ...(features ? { features } : {}),
      selected, landmasses, cells: marks, highlight: editor.active ? editor.highlighted() : new Set<number>(),
      political: style === "colours", opacity: prefs.opacity, borders: style !== "original" ? prefs.borders : false,
      vectors: prefs.rivers || authored || editor.layer !== "country", draft, active: editor.dragIndex,
    });
    for (const v of this.views()) { v.setOverlay(this.painter.canvas); v.overlayChanged(); }
    this.setLabels();
  }

  /** The names drawn on the map: named territories by size, optionally islands and named vector features. */
  labels(): Label[] {
    const { model, prefs } = this, out: Label[] = [];
    if (!prefs.labels) return out;
    for (const f of model.features.values()) {
      if (f.deleted || !f.labels || !f.name || !f.visible) continue;
      const at = isTerritory(f) ? model.stats.get(f.id)?.centroid : model.centroid(f.id);
      if (!at) continue;
      out.push({ name: f.name, lonLat: at, rank: isTerritory(f) ? Math.sqrt(model.stats.get(f.id)?.cells ?? 1) : 2 });
    }
    if (prefs.islands) for (const l of model.landmasses) if (l.anchor && l.name) out.push({ name: l.name, lonLat: l.anchor, rank: Math.sqrt(l.cells) * 0.6 });
    return out;
  }

  private setLabels(): void { const labels = this.labels(); for (const v of this.views()) v.setLabels(labels); }

  // ------------------------------------------------------------------------------------------------------------------------------- camera
  focus(at: LonLat | null, closeness?: number): void { if (at) this.view.focus(at, closeness); }
  home(): void { this.view.home(); }
  zoom(factor: number): void { this.view.zoomBy(factor); }

  dispose(): void { cancelAnimationFrame(this.frame); for (const v of this.views()) v.dispose(); }
}
