import { ApiError, createClient } from "../../../tools/web/src/api.js";
import type { BoardPack, ModelsInfo, PiecesPack } from "./model3d.js";
import type { Advice, Bootstrap, FormationCatalog, Learning, MatchSummary, MatchView, NpcLevel, OpponentView, Played, PlanMove, Prefs, Scoreboard, Side, SlaiStatus } from "./types.js";

const client = createClient({ slug: "chronos" });
export { ApiError };

export interface NewGame { mode: string; side: Side; npcLevel: string; size: number; movesPerTurn?: number; tacticalDelays?: boolean; cavalry?: boolean }

/** Every server operation Chronos uses, typed. */
export const api = {
  bootstrap: () => client.get<Bootstrap>("/bootstrap"),
  current: () => client.get<{ match: MatchView | null }>("/matches/current"),
  matches: () => client.get<{ matches: MatchSummary[]; scoreboard: Scoreboard }>("/matches", { limit: 40 }),
  match: (id: string) => client.get<{ match: MatchView }>(`/matches/${id}`),
  newGame: (game: NewGame) => client.post<{ match: MatchView }>("/matches", game),
  formations: (id: string) => client.get<FormationCatalog>(`/matches/${id}/formations`),
  saveFormation: (id: string, side: Side, pieces: PlanMove[], name: string, army: [number, number], previous?: string) => client.put<{ saved: FormationCatalog["saved"] }>(`/matches/${id}/formations`, { side, pieces, name, scouts: army[0], cavalry: army[1], previous }),
  deploy: (id: string, side: Side, pieces: PlanMove[], army: [number, number]) => client.post<{ match: MatchView }>(`/matches/${id}/deployment`, { side, formation: "custom", pieces, scouts: army[0], cavalry: army[1], confirmed: true }),
  select: (id: string) => client.post<{ match: MatchView }>(`/matches/${id}/select`),
  remove: (id: string) => client.del<{ removed: string }>(`/matches/${id}`),
  plan: (id: string, side: Side, plan: PlanMove[]) => client.post<Played>(`/matches/${id}/plan`, { side, plan }),
  choice: (id: string, side: Side, choice: "continue" | "stop") => client.post<Played>(`/matches/${id}/choice`, { side, choice }),
  step: (id: string) => client.post<Played>(`/matches/${id}/step`),
  auto: (id: string, turns: number) => client.post<Played>(`/matches/${id}/auto`, { turns }),
  resign: (id: string, side: Side) => client.post<{ match: MatchView }>(`/matches/${id}/resign`, { side }),
  advice: (id: string, side: Side) => client.post<Advice>(`/matches/${id}/advice`, { side }),
  exportGame: (id: string) => client.download(`/matches/${id}/export`),
  slai: () => client.get<SlaiStatus>("/slai"),
  setLearning: (mode: Learning) => client.put<unknown>("/learning", { mode }),
  flushLearning: () => client.post<unknown>("/learning/flush"),
  opponents: () => client.get<{ models: Record<string, OpponentView | { key: string; stored: boolean }> }>("/opponents"),
  forgetOpponents: () => client.del<{ reset: boolean }>("/opponents"),
  prefs: () => client.get<Prefs>("/prefs"),
  savePrefs: (patch: Partial<Prefs>) => client.put<Prefs>("/prefs", patch),
  backup: () => client.post<{ name?: string }>("/backups"),
  models: () => client.get<ModelsInfo>("/models"),
  board: (style: string, size: number) => client.get<BoardPack>(`/models/${style}/board/${size}`),
  pieces: (style: string) => client.get<PiecesPack>(`/models/${style}/pieces`),
};
export type { NpcLevel };
