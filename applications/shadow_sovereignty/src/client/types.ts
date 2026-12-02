/** What the server sends. Names follow the JSON of ``routes.py``. */

export type TerritoryType = "country" | "ocean";
export type VectorType = "river" | "lake" | "city" | "town" | "tribal";
export type FeatureType = TerritoryType | VectorType;
export type Status = "candidate" | "verified" | "authored";
export type LonLat = [number, number];

export interface Geometry { type: "Polygon" | "LineString"; coordinates: LonLat[] }

export interface Feature {
  id: number;
  key: string;
  type: FeatureType;
  name: string;
  description: string;
  visible: boolean;
  labels: boolean;
  deleted: boolean;
  status: Status;
  parents: number[];
  color?: string;
  coastal?: boolean;
  retired?: boolean;
  source?: string;
  geometry?: Geometry;
  relatedRegions?: number[];
  parent?: number | null;
  /** Hydrology traced from the albedo: runs ``[start, count]`` of the source cells (present on the original traced features only). */
  sourceRaster?: Array<[number, number]>;
}

export interface Stats { cells: number; area: number; centroid: LonLat }

/** ``[start, count, old, new]``: ``count`` cells from flat index ``start`` change from ``old`` to ``new`` owner. */
export type PatchRun = [number, number, number, number];

export interface WorldSummary {
  dataset: string; width: number; height: number; revision: number; next: number; cursor: number; historyLength: number;
  canUndo: boolean; canRedo: boolean; undoLabel: string | null; redoLabel: string | null;
}

export interface WorldData extends WorldSummary { features: Feature[]; stats: Record<string, Stats> }

export interface AgentStatus { available: boolean; label: string; purpose: string; operations?: string[]; reason?: string }

export interface Prefs {
  theme: "system" | "light" | "dark" | "contrast"; scale: number; motion: "system" | "reduce";
  texture: "albedo" | "physical" | "height" | "normal"; quality: "auto" | "1024" | "2048" | "4096";
  borders: boolean; labels: boolean; islands: boolean; rivers: boolean; map: "auto" | "original" | "borders" | "colours"; opacity: number; rotate: boolean;
  confirm_reset: boolean; nearby_degrees: number;
}

export interface Bootstrap {
  app: { name: string; version: string; slai: unknown };
  world: WorldSummary; agent: AgentStatus; prefs: Prefs; restored: string | null; recovered: string | null;
  limits: { maxPolygonVertices: number; undoDepth: number }; storage: { dataDir: string }; operations: string[];
}

export interface Landmass { id: number; type: "continent" | "island"; name: string; anchor: [number, number] | null; cells: number; parent: number | null }

export interface PartInfo { index: number; cells: number; centroid: LonLat; cell: number }
export interface PartsReply { id: number; name: string; parts: PartInfo[]; landmasses: Array<{ id: number; cells: number }> }

export interface SelectReply {
  cells: number;
  territories: Array<{ id: number; cells: number }>;
  landmasses: Array<{ id: number; cells: number }>;
}

/** A computed, not yet applied change (or, with ``committed``, one that was applied). */
export interface ProposalView {
  token: string; label: string; baseRevision: number; created: number[]; warnings: string[]; patch: PatchRun[]; cellsChanged: number;
  features: Feature[]; info: Record<string, unknown>; reload: boolean; names: Record<string, string>;
  committed?: boolean; world?: WorldSummary; stats?: Record<string, Stats>; gone?: number[];
}

export interface HistoryStep {
  direction: -1 | 1; label: string; patch: PatchRun[]; records: Record<string, Feature | null>; world: WorldSummary; stats: Record<string, Stats>; gone: number[];
}

export interface AnalysisPair {
  a: number; b: number; centreAngle: number; boxGapAngle: number; boxesCollide: boolean; borderShared: boolean; relations: string[];
}
export interface Analysis {
  agent: string; revision: number; basis: string; note: string; connected: boolean; pairs: AnalysisPair[];
  territories: Array<{ id: number; name: string; cells: number; area: number; centroid: LonLat; parts: number; landmasses: number }>;
}
export interface NearbyReply {
  agent: string; id: number; name: string; radius: number; basis: string; note: string;
  territories: Array<{ id: number; name: string; type: string; angle: number }>;
}
export interface ConnectedReply {
  agent: string; id: number; name: string; basis: string; note: string;
  boxes: Array<{ id: number; name: string; relations: string[] }>; borders: Array<{ id: number; name: string }>;
}
export interface AgentReply extends AgentStatus {
  health: { operations: Array<{ agent: string; operation: string; calls: number; failures: number; mean_ms?: number; p95_ms?: number; max_ms?: number }>; calls: number; basis: string };
  agents: Array<{ key: string; label: string; available: boolean; present: boolean; reason?: string }>;
  recent: Array<{ agent: string; operation: string; ok: boolean; ms?: number }>;
}
export interface HistoryReply extends WorldSummary { steps: Array<{ label: string; at: string; cells: number }> }
