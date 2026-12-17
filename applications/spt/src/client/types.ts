/** What the editor's modules share: the shape of the server's state and the handful of actions they all use. */
import type { createClient } from "./kit.js";
import type { Scene } from "./scene.js";
import type { Margins, Guide, Snapping } from "./snap.js";

export interface Sound { asset_id: string; volume: number }
export interface Music extends Sound { loop: boolean }
/** The recipe a motion path is sampled from, when it is more than straight legs at one easing (see spt_motion.py). */
export interface Motion {
  points: { x: number; y: number; duration: number; easing: string; wait: number; turn?: number; handles?:number[]; curve?:number[]; sharp?:boolean }[];
  constant?:boolean; reverse?:boolean; shape: string; orient: string; face: number; back: boolean; repeat: number;
}
export interface Key { id?: string; offset: number; value: any; easing?: string; curve?: number[] }
export interface MorphOptions {
  mode?: string; geometry?: string; text?: string; direction?: string; space?: string;
  signature?:string[]; fidelity?: number; path?: number[]; pivot?: number[]; anchors?: number[][]; poses?: number[][];
}
export interface MorphLink { from:string; to:string; options?:MorphOptions }
export interface MorphRoute extends MorphOptions {
  links?:MorphLink[]; automatic?:boolean; exclude?:string[]; enter?:string; exit?:string; unmatched?:string; easing?:string;
}
export interface Track {
  muted?: boolean; sync?: string;
  morph?: MorphOptions & {to:string; show_before?:boolean; keep_after?:boolean};
  pivot?: number[]; relative?: boolean; crossfade?: boolean; space?: string; direction?: string; curve?: number[]; sound?: Sound; motion?: Motion; repeat?: number; easing?: string; id: string; target_id: string; property: string; effect?: string; order?: number; trigger?: string; duration?: number; delay?: number; keyframes?: Key[] }
export interface Item {
  id: string; kind: string; name: string; locked: boolean; parent_id?: string | null; payload: any; style: any;
  /** The editor's own note of the group an object belongs to, for groups whose members keep slide coordinates. */
  group?: string; groupName?: string; visible?: boolean; z_index?: number;
  /** Hidden only while editing (the Layers panel's pencil); shows and exports still draw it. */
  edit_hidden?: boolean; transform?: { rotation: number; skew_x: number; skew_y: number; scale_x: number; scale_y: number };
  bounds: { x: number; y: number; width: number; height: number };
  accessibility: { alt_text?: string | null }; action?: { slide_id?: string } | null;
  /** Set on an object that fills one of its layout's placeholders. */
  placeholder?: { id: string; role: string };
}
export interface SlideRef { id: string; title: string; hidden: boolean; layout_id?: string; role?: string | null }
/** One layout of the deck and the template it came from. */
export interface LayoutRef { id: string; name: string; key?: string; role?: string | null; template?: string | null; template_name?: string | null; placeholders: { id: string; role: string }[] }
export interface TemplateUse { id: string; name: string; version: number; builtin: boolean; slides: number }
export interface TemplateEdit { id: string; name: string; description: string; category: string; version: number; builtin: boolean }
export interface Slide extends SlideRef {
  transition: { morph?: MorphRoute; kind: string; duration: number; direction?: string; sound?: Sound }; background: any; notes: any[];
  layout_id?: string; elements: Item[]; object_ids: string[]; timeline: { tracks: Track[] };
}
export interface State {
  guides: Guide[]; tab: import("./tabs.js").Tab;
  generation: string; revision: number; title: string; slides: SlideRef[]; history: { undo: boolean; redo: boolean };
  music: Music | null; sounds: Record<string, string>; margins: Margins | null;
  /** What an edit or a template change could not do as asked, in words. */
  warnings?: string[];
  layouts: LayoutRef[]; templates: TemplateUse[]; templateEdit: TemplateEdit | null;
  slide: Slide; scene: Scene; clipboard?: { kind: "slide" | "slides" | "elements"; label: string } | null;
  selected_object?: string; selected_objects?: string[];
  /** Handles of the parametric shapes on this slide: where to grab and what a drag sets. */
  shapeHandles?: Record<string, import("./shapes.js").Handle[]>;
}
export type Op = Record<string, unknown>;

export interface Editor {
  /** The draft journal: work in progress is kept on disk until it is committed. */
  draft: import("./draftlog.js").DraftLog;
  readonly model: State;
  readonly snapping: Snapping;
  asset(path:string):string;
  api: ReturnType<typeof createClient>;
  surface: SVGSVGElement;
  selection: Set<string>;
  chosen(): Item[];
  version(): { generation: string; revision: number };
  /** Send the fields being typed plus `operations` as one revision. */
  edit(operations?: Op[] | (() => Op[]), options?: { select_added_slide?: boolean }, ids?: string[]): Promise<void>;
  /** Run after every edit already on its way; errors are shown and the screen refreshed. */
  enqueue(task: () => Promise<void>): Promise<void>;
  render(state: State): void;
  select(ids: Iterable<string>): void;
  paintSelection(): void;
  redraw(): void;
  message(text: string, error?: boolean): void;
  switchTo(id: string): Promise<void>;
  /** The slides picked in the slide list (the open slide is always one of them). */
  slidePicks(): string[];
  /** The slide selection changed: refresh what depends on it (the Templates tab). */
  templatesChanged?(): void;
  /** A new text box that grows with its words, typed into straight away. `at` is a point on the slide, `slide` another slide. */
  addTextBox(at?: { x: number; y: number }, slide?: string): Promise<void>;
}
