/** What the Aether server sends (see ``match.py``, ``app.py`` and ``brain.py``). */
export type Side = 1 | 2;
export type ActionKind = "PLACE" | "SHIFT" | "ROTATE" | "ADVANCE" | "ATTUNE";
export type Mode = "player-slai" | "npc-slai" | "player-npc";
export type Learning = "off" | "evaluate" | "train";
export type TileType = "STRAIGHT" | "CURVE" | "T_JUNCTION" | "CROSS";

export interface Cell { type: TileType; rotation: number; color: "neutral" | "red" | "blue"; lock: 0 | 1 | 2; open: [boolean, boolean, boolean, boolean] }
export interface Seat { side: Side; kind: "player" | "npc" | "slai"; level?: string; label: string }
export interface ShiftOption { direction: "up" | "down" | "left" | "right"; arg: number }
export interface Targets { PLACE: number[]; ROTATE: number[]; ADVANCE: number[]; ATTUNE: number[]; SHIFT: Array<{ cell: number; options: ShiftOption[] }> }
export interface LogEntry { n: number; turn: number; side: 0 | Side; text: string; kind: string; arg: number | null }
export interface MatchRecord { turns: number; rounds: number; wells: { red: number; blue: number }; winner: string; score: number; points: number }

export interface OpponentView {
  key: string; games?: number; turnsSeen?: number; confidence?: number; likelyStyle?: string; distribution?: Record<string, number>;
  disruptRate?: number; pushRate?: number; lockRate?: number; wellsRate?: number; forecastHits?: number; forecastTotal?: number;
}

export interface Thought {
  side: Side; turn: number; style: string; styleLabel: string; styleNote: string; learnerChose: string;
  learner: { mode: Learning; used: boolean; probability?: number; greedy?: boolean; overridden?: boolean };
  ms: number; stages: Record<string, string>; tags: string[]; tactics: Array<{ id: string; note: string; favors: string[] | string }>;
  conclusions: string[]; masked: string[]; priors: Record<string, number>; styleValues: Record<string, number>; opponent: OpponentView;
  search: { turns: number; answered: number; candidates: number; safe: number; overridden: boolean; vetoed: boolean };
  turnPlayed: { winning: boolean; handsOverTheMatch: boolean; value: number | null; playout: Record<string, number> | null; expectedReplyText: string[] };
  risk: string;
}

export interface LearnedEntry { learner: { status?: string; terminal_reward?: number; decisions?: number; head?: { updated?: boolean } }; opponent: string; signal?: string; audit?: string }

export interface MatchView {
  id: string; mode: Mode; modeLabel: string; seats: Seat[]; board: Array<Cell | null>; positions: [number, number]; wellSquares: number[];
  active: Side; first: Side; actionsLeft: number; turn: number; maxTurns: number; resonators: [number, number]; wells: [number, number];
  upcoming: TileType[]; tilesLeft: number; over: boolean; winner: 1 | 2 | 3 | null; reason: string | null; resultText: string; winPath: number[];
  toMove: "player" | "npc" | "slai" | null; targets: Targets | null; record: MatchRecord; viewer: Side; hasPerson: boolean;
  log: LogEntry[]; count: number; created: number; learning: Record<string, LearnedEntry> | null; thought: Thought | null; current: boolean;
}

export interface Prefs {
  mode: Mode; side: Side; first: Side; npc_level: string; think: string; learning: Learning;
  show_reasoning: boolean; show_targets: boolean; step_ms: number;
}

export interface HistoryEntry {
  number: number; id: string; mode: string; red: string; blue: string; at: number; winner: string; reason: string; turns: number; rounds: number;
  wells: { red: number; blue: number }; score: number; points: number; aiActions: number;
}
export interface Tally { matchup: string; a: string; b: string; games: number; winsA: number; winsB: number; draws: number }
export interface Scoreboard { history: HistoryEntry[]; tally: Tally[] }

export interface LearnerStatus {
  mode: Learning; available: boolean; error?: string | null; lastError?: string | null;
  pipeline?: { decisionsRecorded: number; rewardEventsRecorded: number; episodesFinished: number; optimizerSteps: number; parametersChanged: boolean; checkpointsSaved: number; checkpointsRestored: number };
}

export interface SlaiStatus {
  available: boolean; weights?: string; learning?: LearnerStatus; models?: Record<string, OpponentView>; tunedWeights?: boolean;
  agents?: { ready: number; total: number; agents: Record<string, { state: string; label: string; purpose: string; error?: string | null }> };
  tactics?: Record<string, unknown>;
}

export interface Bootstrap {
  app: { name: string; version: string };
  prefs: Prefs; recovered: string | null; restored: string | null;
  modes: Array<{ key: Mode; label: string }>; npcLevels: Array<{ key: string; label: string }>; thinkLevels: string[];
  rules: { resonators: number; wellsToWin: number; actionsPerTurn: number; maxTurns: number; actions: ActionKind[]; size: number };
  slai: { available: boolean; ready?: number; total?: number; unavailable?: Record<string, string>; weights?: string; learning?: LearnerStatus };
  current: MatchView | null; scoreboard: Scoreboard; limits: { maxAutoTurns: number };
}

export interface Played { match: MatchView; played: { kind: ActionKind; arg: number; side: Side; decided: boolean } }
export interface Advice { actions: Array<{ kind: ActionKind; arg: number }>; text: string[]; explanation: Thought }
