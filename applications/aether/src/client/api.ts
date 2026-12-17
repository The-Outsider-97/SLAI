import { ApiError, createClient } from "../../../tools/web/src/api.js";
import type { Advice, Bootstrap, Learning, MatchView, Mode, Played, Prefs, Scoreboard, Side, SlaiStatus } from "./types.js";

const client = createClient({ slug: "aether" });
export { ApiError };

export interface NewMatch { mode: Mode; side: Side; first: Side; npcLevel: string }

/** Every server operation the Aether page uses, typed. */
export const api = {
  bootstrap: () => client.get<Bootstrap>("/bootstrap"),
  scoreboard: () => client.get<Scoreboard>("/matches", { limit: 12 }),
  newMatch: (match: NewMatch) => client.post<{ match: MatchView }>("/matches", match),
  match: (id: string, since: number) => client.get<{ match: MatchView }>(`/matches/${id}`, { since }),
  action: (id: string, kind: string, arg: number, since: number) => client.post<{ match: MatchView }>(`/matches/${id}/action`, { kind, arg, since }),
  step: (id: string, since: number) => client.post<Played>(`/matches/${id}/step`, { since }),
  auto: (id: string, turns: number, since: number) => client.post<{ match: MatchView; turnsPlayed: number }>(`/matches/${id}/auto`, { turns, since }),
  resign: (id: string, side: Side, since: number) => client.post<{ match: MatchView }>(`/matches/${id}/resign`, { side, since }),
  advice: (id: string) => client.post<Advice>(`/matches/${id}/advice`),
  exportMatch: (id: string) => client.download(`/matches/${id}/export`),
  slai: () => client.get<SlaiStatus>("/slai"),
  setLearning: (mode: Learning) => client.put<unknown>("/learning", { mode }),
  flushLearning: () => client.post<{ flushed: unknown }>("/learning/flush"),
  audit: () => client.get<{ present: boolean; ok?: boolean; records?: number; authenticity?: string; problems?: unknown[] }>("/learning/audit"),
  forgetOpponents: () => client.del<{ reset: boolean }>("/opponents"),
  savePrefs: (patch: Partial<Prefs>) => client.put<Prefs>("/prefs", patch),
};
