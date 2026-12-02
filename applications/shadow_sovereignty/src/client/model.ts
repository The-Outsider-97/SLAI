/** The client's copy of the world: ownership of every cell, the feature records and the size of each territory. The server is authoritative; this copy
 *  follows it by applying the patches and records that every committed change and every undo or redo returns, and reloads only for a restore or import. */
import { api } from "./api.js";
import { applyPatch, cellOf, decodeRle } from "./codec.js";
import type { Feature, FeatureType, HistoryStep, Landmass, LonLat, ProposalView, Stats, TerritoryType, VectorType, WorldSummary } from "./types.js";

export const TERRITORY: readonly FeatureType[] = ["country", "ocean"];
export const VECTORS: readonly VectorType[] = ["river", "lake", "city", "town", "tribal"];
export const isTerritory = (f: Feature): boolean => f.type === "country" || f.type === "ocean";

export class WorldModel {
  w = 0;
  h = 0;
  owners: Uint32Array = new Uint32Array(0);
  landmass: Uint32Array = new Uint32Array(0);
  features = new Map<number, Feature>();
  stats = new Map<number, Stats>();
  landmasses: Landmass[] = [];
  summary!: WorldSummary;
  /** Bumped on every change, so views know when to repaint. */
  version = 0;

  /** ``onStep(done, total)`` is called as each of the pieces of the world arrives, so the start-up screen can show real progress. */
  static async load(onStep?: (done: number, total: number) => void): Promise<WorldModel> {
    const model = new WorldModel();
    await model.reload(onStep);
    return model;
  }

  async reload(onStep?: (done: number, total: number) => void): Promise<void> {
    let done = 0;
    const part = <T>(request: Promise<T>): Promise<T> => request.then((value) => { onStep?.(++done, 4); return value; });
    const [world, owners, landmass, landmasses] = await Promise.all([part(api.world()), part(api.owners()), part(api.landmassRaster()), part(api.landmasses())]);
    this.w = world.width;
    this.h = world.height;
    this.owners = decodeRle(owners, this.w * this.h);
    this.landmass = decodeRle(landmass, this.w * this.h);
    this.landmasses = landmasses;
    this.features = new Map(world.features.map((f) => [f.id, f]));
    this.stats = new Map(Object.entries(world.stats).map(([k, v]) => [Number(k), v]));
    this.summary = world;
    this.version++;
  }

  // ------------------------------------------------------------------------------------------------------------------------------- changes
  /** Follow a change the server has committed. A change that replaces the whole world (restore, import) is simply re-read. */
  async applyCommitted(p: ProposalView): Promise<void> {
    if (p.reload) return this.reload();
    applyPatch(this.owners, p.patch, true);
    for (const f of p.features) this.features.set(f.id, f);
    this.mergeStats(p.stats ?? {}, p.gone ?? []);
    if (p.world) this.summary = p.world;
    this.version++;
  }

  applyHistory(step: HistoryStep): void {
    applyPatch(this.owners, step.patch, step.direction > 0);
    for (const [key, record] of Object.entries(step.records)) {
      if (record === null) this.features.delete(Number(key)); else this.features.set(Number(key), record);
    }
    this.mergeStats(step.stats, step.gone);
    this.summary = step.world;
    this.version++;
  }

  private mergeStats(stats: Record<string, Stats>, gone: readonly number[]): void {
    for (const id of gone) this.stats.delete(id);
    for (const [k, v] of Object.entries(stats)) this.stats.set(Number(k), v);
  }

  // ------------------------------------------------------------------------------------------------------------------------------- reading
  feature(id: number): Feature | undefined { return this.features.get(id); }

  name(id: number): string {
    const f = this.features.get(id);
    return f ? f.name || `${f.type === "country" ? "Territory" : f.type[0]?.toUpperCase() + f.type.slice(1)} ${id}` : `#${id}`;
  }

  /** Territories that still own cells, in display order (named first, then by size). */
  territories(type: TerritoryType): Feature[] {
    const out = [...this.features.values()].filter((f) => f.type === type && !f.deleted && this.stats.has(f.id));
    return out.sort((a, b) => Number(!a.name) - Number(!b.name) || (this.stats.get(b.id)?.cells ?? 0) - (this.stats.get(a.id)?.cells ?? 0) || a.id - b.id);
  }

  vectors(type?: VectorType): Feature[] {
    return [...this.features.values()].filter((f) => f.geometry && !f.deleted && (type === undefined || f.type === type));
  }

  isActive(id: number): boolean {
    const f = this.features.get(id);
    return !!f && !f.deleted && (f.geometry ? true : this.stats.has(id));
  }

  ownerAt(lon: number, lat: number): number { return this.owners[cellOf(lon, lat, this.w, this.h)] ?? 0; }
  landmassAt(lon: number, lat: number): number { return this.landmass[cellOf(lon, lat, this.w, this.h)] ?? 0; }

  landmassName(id: number): string { return this.landmasses.find((l) => l.id === id)?.name || `Landmass ${id}`; }

  /** Owners of a landmass (an island or continent), with the cells each holds. */
  ownersOfLandmass(id: number): Array<{ id: number; cells: number }> {
    const counts = new Map<number, number>();
    for (let i = 0; i < this.landmass.length; i++) if (this.landmass[i] === id) { const o = this.owners[i] as number; counts.set(o, (counts.get(o) ?? 0) + 1); }
    return [...counts].map(([owner, cells]) => ({ id: owner, cells })).sort((a, b) => b.cells - a.cells);
  }

  centroid(id: number): LonLat | null {
    const s = this.stats.get(id);
    if (s) return s.centroid;
    const g = this.features.get(id)?.geometry;
    if (!g) return null;
    const lon = g.coordinates.reduce((a, p) => a + p[0], 0) / g.coordinates.length, lat = g.coordinates.reduce((a, p) => a + p[1], 0) / g.coordinates.length;
    return [lon, lat];
  }
}
