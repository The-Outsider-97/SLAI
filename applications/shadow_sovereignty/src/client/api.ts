/** Typed calls to the atlas server. One function per endpoint; nothing here knows about the screen. */
import { createClient } from "../../../tools/web/src/api.js";
import type {
  AgentReply, Analysis, Bootstrap, ConnectedReply, HistoryReply, HistoryStep, Landmass, NearbyReply, PartsReply, Prefs, ProposalView, SelectReply, WorldData,
} from "./types.js";

export const SLUG = "shadow_sovereignty";
const client = createClient({ slug: SLUG });

/** The operations the server can preview and apply (``AtlasApp.preview``). */
export type Operation = "merge" | "assign" | "detach" | "split" | "transfer" | "ocean" | "vector" | "properties" | "remove" | "reset" | "import";

async function binary(path: string): Promise<ArrayBuffer> {
  const response = await fetch(path, { credentials: "same-origin", cache: "no-store" });
  if (!response.ok) throw new Error(`The server could not send ${path} (${response.status}).`);
  return response.arrayBuffer();
}

export const api = {
  bootstrap: () => client.get<Bootstrap>("/bootstrap"),
  world: () => client.get<WorldData>("/world"),
  owners: () => binary("/api/world/owners"),
  landmassRaster: () => binary("/api/world/landmass"),
  landmasses: () => client.get<Landmass[]>("/atlas/landmasses"),
  parts: (id: number) => client.get<PartsReply>(`/feature/${id}/parts`),
  select: (points: number[][]) => client.post<SelectReply>("/select", { points }),
  /** Compute the effect of an operation without applying it. */
  preview: (op: Operation, body: Record<string, unknown>) => client.post<ProposalView>(`/ops/${op}`, body),
  /** Preview and apply in one step. */
  apply: (op: Operation, body: Record<string, unknown>) => client.post<ProposalView>(`/ops/${op}`, { ...body, commit: true }),
  commit: (token: string) => client.post<ProposalView>("/commit", { token }),
  undo: () => client.post<HistoryStep>("/history/undo", {}),
  redo: () => client.post<HistoryStep>("/history/redo", {}),
  history: () => client.get<HistoryReply>("/history"),
  analyse: (ids: number[]) => client.get<Analysis>("/analyse", { ids: ids.join(",") }),
  nearby: (id: number, degrees: number) => client.get<NearbyReply>("/nearby", { id, degrees }),
  connected: (id: number) => client.get<ConnectedReply>("/connected", { id }),
  agent: () => client.get<AgentReply>("/agent"),
  prefs: () => client.get<Prefs>("/prefs"),
  savePrefs: (patch: Partial<Prefs>) => client.put<Prefs>("/prefs", patch),
  backups: () => client.get<Array<{ name: string; bytes: number }>>("/backups"),
  backup: () => client.post<{ name: string; backups: Array<{ name: string; bytes: number }> }>("/backups", {}),
  exportProject: () => client.download("/export"),
};
