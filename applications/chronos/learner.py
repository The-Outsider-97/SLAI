"""ChronosLearner: Chronos's adapter to SLAI's generic external-learning service (``src/agents/learning/external_dispatch``).

SLAI owns the learner (a residual-softmax policy trained by REINFORCE, a transition store, hashed atomic checkpoints). Chronos owns only what is specific to the
game, and nothing else lives here:

* **what the policy sees**    the feature vector of ``FEATURES`` (the board is public; the opponent's *plan* is not, and is never a feature),
* **what it may choose**      one of the plan styles of ``heur.STYLES``, restricted by an action mask (the HTN-feasible styles),
* **its prior**               the search's own value of each style plus the tactics library's bias; the learned part is a bounded *residual* on top, so learning
                              refines the search and can never silently replace it,
* **what counts as reward**   the game's result (win +1, loss -1, draw 0) plus a small *potential-based* shaping term from the side's own position,
* **identity**                a fingerprint of the feature and style definitions: weights are never loaded under a schema that means something else.

Modes: ``off`` (nothing recorded, the prior's argmax decides), ``evaluate`` (greedy answers from the restored checkpoint, frozen policy), ``train`` (sampled
answers; finished games update the policy and checkpoint it). Every finished game is one durable, idempotent line in ``episodes.jsonl``.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from typing import Any, Callable
from pathlib import Path

from ..tools.database import Database, Migration
from .heur import STYLES
from .rules import RULES_VERSION, ACTION_SCHEMA, ARMY_SCOUTS, CAVALRY_MAX, CLASSIC_PIECES, CLASSIC_SCOUTS, FORMATION_NAMES, FORMATION_PATTERNS, MATCH_MOVE_LIMITS, MAX_PIECES, SIZES

LEARNING_SCHEMA = "chronos.learning.v5"
MODES = ("off", "evaluate", "train")
HEAD = "style"
FEATURES = ("turn", "own_pieces", "foe_pieces", "own_material", "foe_material", "own_points", "foe_points", "own_core_pieces", "foe_core_pieces", "centre", "own_exposure",
            "foe_exposure", "own_progress", "foe_progress", "opp_aggression", "opp_core_pref", "opp_defence", "opp_strategos", "opp_confidence", "opp_predictability",
            "few_pieces", "no_strategoi", "sudden_death", "own_scoring_potential", "foe_scoring_potential", "first_lead_wins", "bias",
            "movement_slots", "delays_enabled", "max_delays", "opponent_delay_rate", "own_warden_share", "foe_warden_share", "opp_change_pressure", "opp_calibration",
            "own_cavalry_share", "foe_cavalry_share", "army_capacity", "cavalry_enabled",
            *(f"{side}_formation_{formation}" for side in ("own", "foe") for formation in FORMATION_NAMES))
LEDGER_KEEP = 4096
LEDGER_COMPACT_BYTES = 4 * 1024 * 1024        # above this the active ledger is rotated at start-up: the whole old file is kept as an archive segment
IDLE_ABORT_S = 900.0
DEFAULT_HYPER = {"learning_rate": 0.05, "gamma": 0.999, "baseline_momentum": 0.9, "entropy_coef": 0.0, "weight_decay": 0.0, "max_grad_norm": 5.0,
                 "max_param_norm": 4.0, "advantage_clip": 5.0, "temperature": 2.0}


def schema_fingerprint() -> str:
    blob = json.dumps({"schema": LEARNING_SCHEMA, "rules": RULES_VERSION, "actionSchema": ACTION_SCHEMA, "head": HEAD,
                       "features": list(FEATURES), "actions": list(STYLES), "formations": list(zip(FORMATION_NAMES, (*FORMATION_PATTERNS, None))), "armies": list(ARMY_SCOUTS), "cavalryMax": CAVALRY_MAX,
                       "movementLimits": MATCH_MOVE_LIMITS, "sizes": list(SIZES), "maxPieces": MAX_PIECES, "deploymentZone": "full_width_home_ranks.v2", "scoring": "cavalry-zero"}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def clip01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def feature_vector(sit: dict[str, Any], model: dict[str, float]) -> list[float]:
    """The learner's view of the position, every value in [-1, 1]."""
    side = sit["side"]
    holder = sit["holder"]
    cap = sit.get("capacity", CLASSIC_PIECES)
    scale = 13.0 * cap / 9.0                                       # the material of a full nine-piece army, scaled to the army size
    v = [clip01(sit["turn"] / max(1, sit["max_turns"])), sit["own_n"] / float(cap), sit["foe_n"] / float(cap), clip01(sit["own_material"] / scale), clip01(sit["foe_material"] / scale),
         clip01(sit["own_points"] / (2.0 * sit["win"])), clip01(sit["foe_points"] / (2.0 * sit["win"])), min(1.0, sit["own_core"] / 5.0), min(1.0, sit["foe_core"] / 5.0),
         0.0 if holder is None else (1.0 if holder == side else -1.0), min(1.0, sit["own_exposure"] / 3.0), min(1.0, sit["foe_exposure"] / 3.0),
         clip01(1.0 - sit["own_progress"] / max(1.0, float(sit["size"]))), clip01(1.0 - sit["foe_progress"] / max(1.0, float(sit["size"]))),
         model["aggression"], model["core_pref"], model["defence"], model["strategos_activity"], model["confidence"], model["predictability"],
         1.0 if sit["own_n"] < sit.get("movement_slots", 5) else 0.0, 1.0 if sit["gone"] else 0.0, 1.0 if sit["sudden_death"] else 0.0,
         clip01(sit["own_potential"] / (2.0 * sit["win"])), clip01(sit["foe_potential"] / (2.0 * sit["win"])),
         1.0 if sit["alternative_victory"] else 0.0, 1.0]
    v += [sit.get("movement_slots", 5) / 9.0, float(sit.get("tactical_delays", False)), float(sit.get("max_delays", 1)), model.get("delay_rate", 0.0),
          # Armies: the share of Wardens among the non-Strategos pieces (Classic 2/8 on 9x9); and how the opponent model is doing (change pressure, calibration).
          (cap - 1 - sit.get("own_scouts", CLASSIC_SCOUTS) - sit.get("own_cavalry", 0)) / (cap - 1.0), (cap - 1 - sit.get("foe_scouts", CLASSIC_SCOUTS) - sit.get("foe_cavalry", 0)) / (cap - 1.0),
          model.get("change_pressure", 0.0), model.get("calibration", 0.0),
          sit.get("own_cavalry", 0) / float(CAVALRY_MAX), sit.get("foe_cavalry", 0) / float(CAVALRY_MAX), cap / float(MAX_PIECES), float(sit.get("cavalry_enabled", False))]
    v += [float(sit.get(f"{side}_formation", "classic") == formation) for side in ("own", "foe") for formation in FORMATION_NAMES]
    assert len(v) == len(FEATURES)
    return [float(x) for x in v]


def potential(sit: dict[str, Any]) -> float:
    """Φ(s) in [0, 1] from the side's own legitimate view. Potential-based shaping (r = γΦ(s') − Φ(s)) leaves the optimal policy of the result reward unchanged."""
    scale = 13.0 * sit.get("capacity", CLASSIC_PIECES) / 9.0
    p = 0.35 * clip01(sit["own_points"] / sit["win"]) + 0.25 * clip01(sit["own_material"] / scale) + 0.25 * clip01(1.0 - sit["foe_material"] / scale)
    p += 0.15 * (1.0 - min(1.0, sit["own_exposure"] / 2.0)) * (1.0 if sit["own_strategos"] or sit["gone"] else 0.0)
    return clip01(p)


class _Live:
    __slots__ = ("episode_id", "phi", "ids", "decisions", "tick", "seen", "started", "last_pick")

    def __init__(self, episode_id: str, now: float) -> None:
        self.episode_id, self.phi, self.ids, self.decisions, self.tick, self.seen, self.started = episode_id, None, [], 0, -1, now, False
        self.last_pick: tuple[str, dict[str, Any]] | None = None


class ChronosLearner:
    def __init__(self, mode: str = "off", state_dir: str | os.PathLike[str] | None = None, hyper: dict[str, float] | None = None, seed: int = 0,
                 min_episodes: int = 4, max_episodes: int = 8, shaping: float = 0.3, autosave_every: int = 1, log: Callable[[str], None] | None = None) -> None:
        if mode not in MODES:
            raise ValueError(f"learning mode must be one of {MODES}")
        self.mode, self.shaping = mode, float(shaping)
        self.log = log or (lambda msg: None)
        self.lock = threading.RLock()
        self.available, self.error = False, None
        self.services: dict[str, Any] = {}
        self.live: dict[tuple[str, int], _Live] = {}
        self.ledger: dict[str, dict[str, Any]] = {}
        self.state_dir = os.path.abspath(state_dir) if state_dir else None
        self.c = {"decisions": 0, "answered": 0, "fallbacks": 0, "rejected": 0, "feedback": 0, "episodes_started": 0, "episodes_finished": 0, "episodes_duplicate": 0,
                  "episodes_unknown": 0, "episodes_aborted": 0, "updates_applied": 0, "updates_skipped": 0, "executed_overrides": 0}
        self.last_error: str | None = None
        self.initial_hash = ""
        self._receipts: Database | None = None
        self.hyper = {**DEFAULT_HYPER, **(hyper or {})}
        self._dispatch: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None
        self.seed, self.min_episodes, self.max_episodes, self.autosave_every = seed, min_episodes, max_episodes, autosave_every
        self._load_ledger()
        if mode != "off":
            self._start(mode)

    # ------------------------------------------------------------------------------------------------------------------ start / mode
    def _start(self, mode: str) -> None:
        self.available, self.error = False, None
        try:
            from src.agents.learning.external_dispatch import dispatch                                   # type: ignore
        except Exception as exc:                                                                         # noqa: BLE001
            self.error = f"SLAI external learning unavailable: {type(exc).__name__}: {exc}"
            return
        self._dispatch = dispatch
        fp = schema_fingerprint()
        ckpt = os.path.join(self.state_dir, f"{HEAD}-{fp[:12]}") if self.state_dir else None
        res = dispatch(self.services, {"op": "configure", "name": f"chronos.{HEAD}", "feature_dim": len(FEATURES), "action_dim": len(STYLES), "hyper": self.hyper,
                                       "seed": self.seed, "learner_mode": mode, "learning_enabled": mode == "train", "min_episodes_per_update": self.min_episodes,
                                       "max_episodes_per_update": self.max_episodes, "checkpoint_dir": ckpt, "autosave_every_updates": self.autosave_every if ckpt else 0,
                                       "restore_on_start": True, "max_live_episodes": 64, "schema_fingerprint": fp})
        if res.get("status") != "ok":
            self.error = f"{res.get('code')}: {res.get('message')}"
            self.services.clear()
            return
        service = self.services.get(f"chronos.{HEAD}")
        if getattr(getattr(service, "config", None), "schema_fingerprint", None) != fp:
            self.error = "SLAI's external-learning dispatcher did not bind the rules/features fingerprint; update SLAI before enabling learning."
            self.services.clear()
            return
        self.initial_hash = res["policy"]["parameter_hash"]
        self.log(f"learning[{HEAD}] {mode}: {res.get('restore', {}).get('status')}, policy {res['policy']['policy_id']}, step {res['policy']['training_step']}")
        self.available = True

    def set_mode(self, mode: str) -> None:
        """Change the mode. Games in progress are dropped from learning (aborted); the checkpoint on disk is kept and restored."""
        if mode not in MODES:
            raise ValueError(f"learning mode must be one of {MODES}")
        with self.lock:
            if mode == self.mode:
                return
            for key in list(self.live):
                self._abort(key, "mode_change")
            if self.available and self.mode == "train":
                self.flush()
            self.services.clear()
            self.mode = mode
            self.available = False
            if mode != "off":
                self._start(mode)
            else:
                self.error = None

    # ------------------------------------------------------------------------------------------------------------------ ledger
    def _ledger_path(self) -> str | None:
        return os.path.join(self.state_dir, "episodes.jsonl") if self.state_dir else None

    @staticmethod
    def _tail_lines(path: str, n: int) -> list[str]:
        """The last ``n`` complete-or-torn lines of a file, reading backwards in blocks: memory and I/O follow ``n``, not the size of the history."""
        block = 1 << 16
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            pos = f.tell()
            chunks: list[bytes] = []
            newlines = 0
            while pos > 0 and newlines <= n:
                step = min(block, pos)
                pos -= step
                f.seek(pos)
                data = f.read(step)
                chunks.append(data)
                newlines += data.count(b"\n")
        raw = b"".join(reversed(chunks)).split(b"\n")
        if pos > 0:
            raw = raw[1:]                                                # the first line of a block read from the middle may be cut: never parse it
        lines = [b.decode("utf-8", "replace") for b in raw if b.strip()]
        return lines[-n:]

    def _rotate_ledger(self, path: str, tail: list[str]) -> None:
        """Keep the full old ledger as an archive segment and start a new active file holding only ``tail``. Crash-safe: the new file is written and synced
        under a temporary name, then the two renames happen; ``_recover_ledger`` completes an interrupted rotation. The durable receipts (SQLite) are untouched."""
        tmp, archive = path + ".rotating", f"{path}.{int(time.time())}.archive"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(line.rstrip("\r\n") + "\n" for line in tail))
            f.flush()
            os.fsync(f.fileno())
        os.replace(path, archive)
        os.replace(tmp, path)

    @staticmethod
    def _recover_ledger(path: str) -> None:
        """A rotation interrupted between its two renames leaves the new file under its temporary name and no active file: finish it."""
        tmp = path + ".rotating"
        if os.path.isfile(tmp) and not os.path.isfile(path):
            os.replace(tmp, path)

    def _load_ledger(self) -> None:
        path = self._ledger_path()
        if not path:
            return
        try:
            self._recover_ledger(path)
            if not os.path.isfile(path):
                return
            lines = self._tail_lines(path, LEDGER_KEEP)
            if os.path.getsize(path) > LEDGER_COMPACT_BYTES:
                try:
                    self._rotate_ledger(path, lines)
                except OSError as exc:                                  # a failed rotation never blocks start-up: the oversized file is simply read again next time
                    self.last_error = f"ledger rotation failed: {exc}"
            fp = schema_fingerprint()
            for line in lines:
                try:
                    rec = json.loads(line)
                    if rec.get("schema") == fp:
                        self.ledger[rec["token"]] = rec
                except (ValueError, KeyError, AttributeError):
                    continue                                           # a torn last line from an interrupted write must not block start-up
        except OSError as exc:
            self.last_error = f"ledger unreadable: {exc}"

    def _write_ledger(self, rec: dict[str, Any]) -> None:
        self.ledger[rec["token"]] = rec
        if len(self.ledger) > LEDGER_KEEP:
            self.ledger.pop(next(iter(self.ledger)))
        path = self._ledger_path()
        if not path:
            return
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError as exc:
            self.last_error = f"ledger write failed: {exc}"

    def _receipt_db(self) -> Database | None:
        if self.state_dir is None:
            return None
        if self._receipts is None:
            self._receipts = Database(Path(self.state_dir) / "receipts.sqlite3", (
                Migration(1, "at-most-once episode claims", (
                    "CREATE TABLE receipts (schema TEXT NOT NULL, token TEXT NOT NULL, doc TEXT NOT NULL, PRIMARY KEY (schema, token))",)),))
            self._receipts.execute("PRAGMA synchronous=FULL")
        return self._receipts

    def _receipt(self, token: str) -> dict[str, Any] | None:
        if token in self.ledger:
            return self.ledger[token]
        db = self._receipt_db()
        try:
            row = db.row("SELECT doc FROM receipts WHERE schema = ? AND token = ?", (schema_fingerprint(), token)) if db else None
            return json.loads(row["doc"]) if row else None
        finally:
            self.close()

    def _claim(self, token: str) -> bool:
        db = self._receipt_db()
        if db is None:
            return True
        rec = {"status": "interrupted", "token": token, "schema": schema_fingerprint()}
        # Commit before updating the policy. A crash in between is explicitly indeterminate;
        # it may lose that episode's update but can never pay it a second time after restart.
        try:
            return db.execute("INSERT OR IGNORE INTO receipts VALUES (?, ?, ?)",
                              (schema_fingerprint(), token, json.dumps(rec))).rowcount == 1
        finally:
            self.close()

    def close(self) -> None:
        if self._receipts is not None:
            self._receipts.close()
            self._receipts = None

    # ------------------------------------------------------------------------------------------------------------------ helpers
    def active(self) -> bool:
        return self.available and self.mode != "off"

    @staticmethod
    def _token(key: tuple[str, int]) -> str:
        return f"{key[0]}:{key[1]}"

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._dispatch is not None
        return self._dispatch(self.services, payload)

    def _sweep(self, now: float) -> None:
        for key in [k for k, v in self.live.items() if now - v.seen > IDLE_ABORT_S]:
            self._abort(key, "idle")

    def _abort(self, key: tuple[str, int], reason: str) -> None:
        lv = self.live.pop(key, None)
        if lv is None:
            return
        if lv.started and self.active():
            self._call({"op": "abort_episode", "name": f"chronos.{HEAD}", "episode_id": lv.episode_id, "reason": reason})
        self.c["episodes_aborted"] += 1

    def abort(self, key: tuple[str, int], reason: str = "abandoned") -> None:
        with self.lock:
            self._abort(key, reason)

    # ------------------------------------------------------------------------------------------------------------------ per-decision protocol
    def begin_turn(self, key: tuple[str, int], turn: int, sit: dict[str, Any]) -> _Live | None:
        """Once per decision before the head is asked: opens the episode if needed and pays the previous turn's shaped reward to the decision before it."""
        if not self.active():
            return None
        now = time.monotonic()
        with self.lock:
            if key not in self.live:
                try:
                    if self._receipt(self._token(key)) is not None:
                        return None                                        # no late request may restart a completed episode
                except Exception as exc:
                    self.last_error = f"episode receipt unavailable: {exc}"
                    self.c["fallbacks"] += 1
                    return None
            lv = self.live.get(key)
            if lv is None:
                if len(self.live) >= 32:
                    self._sweep(now)
                    if len(self.live) >= 32:
                        self._abort(next(iter(self.live)), "evicted")
                lv = self.live[key] = _Live(self._token(key), now)
                res = self._call({"op": "start_episode", "name": f"chronos.{HEAD}", "episode_id": lv.episode_id})
                if res.get("status") != "ok":
                    self.c["rejected"] += 1
                    self.last_error = f"start_episode: {res.get('code')}: {res.get('message')}"
                    self.live.pop(key, None)
                    return None
                lv.started = True
                self.c["episodes_started"] += 1
            if turn < lv.tick:
                return None                                                # time went backwards inside one game: not a coherent trajectory
            if turn == lv.tick:
                return lv                                                  # retried decision: no second shaping reward or cleared ids
            lv.seen, lv.tick = now, turn
            phi = potential(sit)
            if lv.phi is not None and self.shaping:
                r = self.shaping * (self.hyper["gamma"] * phi - lv.phi)
                for did in lv.ids:
                    res = self._call({"op": "feedback", "name": f"chronos.{HEAD}", "episode_id": lv.episode_id, "decision_id": did, "reward": r})
                    if res.get("status") == "ok":
                        self.c["feedback"] += 1
                    else:
                        self.last_error = f"feedback failed: {res.get('code')}: {res.get('message')}"
                        self._abort(key, "feedback_failure")
                        return None
            lv.phi = phi
            lv.ids = []
            lv.last_pick = None
            return lv

    def choose(self, lv: _Live, turn: int, x: list[float], legal: set[str], prior: dict[str, float]) -> tuple[str, dict[str, Any]] | None:
        """One style from the learner. ``prior`` is every style's logit (finite), ``legal`` the styles the HTN allows. ``None`` means: use the prior."""
        did = f"{lv.episode_id}:{turn}:{HEAD}"
        self.c["decisions"] += 1
        with self.lock:
            if lv.last_pick is not None:
                return lv.last_pick
            res = self._call({"op": "decide", "name": f"chronos.{HEAD}", "episode_id": lv.episode_id, "decision_id": did, "sequence": lv.decisions, "features": x,
                              "action_mask": [s in legal for s in STYLES], "prior_logits": [float(prior[s]) for s in STYLES]})
            if res.get("status") != "ok":
                self.c["rejected"] += 1
                self.c["fallbacks"] += 1
                self.last_error = f"decide: {res.get('code')}: {res.get('message')}"
                return None
            lv.decisions += 1
            lv.ids.append(did)
            self.c["answered"] += 1
            lv.last_pick = STYLES[res["action"]], {"id": did, "p": res["probability"], "greedy": res["greedy"], "policy": res["policy"]["policy_id"], "mode": res["episode_mode"]}
            return lv.last_pick

    def executed(self, lv: _Live, info: dict[str, Any], style: str) -> None:
        """The game played ``style`` instead of what the learner chose (a guardrail overrode it): that decision is not credited with what followed."""
        with self.lock:
            res = self._call({"op": "executed", "name": f"chronos.{HEAD}", "episode_id": lv.episode_id, "decision_id": info["id"], "action": STYLES.index(style)})
            if res.get("status") == "ok":
                self.c["executed_overrides"] += 1

    # ------------------------------------------------------------------------------------------------------------------ the end of a game
    def finish(self, key: tuple[str, int], winner: int | None, truncated: bool = False) -> dict[str, Any]:
        """Close a game for one side. Idempotent per ``match:side`` (durably). Returns what happened; never raises."""
        token = self._token(key)
        if not self.active():
            return {"status": "inactive", "reason": self.error or "learning off"}
        with self.lock:
            try:
                prior = self._receipt(token)
            except Exception as exc:
                self.last_error = f"episode receipt unavailable: {exc}"
                return {"status": "error", "reason": self.last_error, "token": token}
            if prior is not None:
                self.c["episodes_duplicate"] += 1
                return {"status": "duplicate", "token": token, "receipt": prior.get("status", "finished"), "update": prior.get("update")}
            lv = self.live.get(key)
            if lv is None or not lv.started:
                self.c["episodes_unknown"] += 1
                return {"status": "ignored", "reason": "no live episode (never seen by this service run)", "token": token}
            try:
                if not self._claim(token):
                    return {"status": "duplicate", "token": token}
            except Exception as exc:
                self.last_error = f"could not durably claim episode: {exc}"
                return {"status": "error", "reason": self.last_error, "token": token}
            self.live.pop(key, None)
            side = key[1]
            terminal = 0.0 if (winner is None or truncated) else (1.0 if winner == side else -1.0)
            if lv.phi is not None and self.shaping:
                # Episodic potential must end at zero, including losses and draws. Without this
                # correction a favourable final position adds an outcome-dependent extra reward.
                for did in lv.ids:
                    correction = self._call({"op": "feedback", "name": f"chronos.{HEAD}", "episode_id": lv.episode_id,
                                             "decision_id": did, "reward": -self.shaping * lv.phi})
                    if correction.get("status") == "ok":
                        self.c["feedback"] += 1
                    else:
                        self.last_error = f"terminal shaping failed: {correction.get('code')}: {correction.get('message')}"
                        self._call({"op": "abort_episode", "name": f"chronos.{HEAD}", "episode_id": lv.episode_id, "reason": "terminal_feedback_failure"})
                        return {"status": "error", "reason": self.last_error, "token": token}
            before = self.services[f"chronos.{HEAD}"].policy.parameter_hash
            res = self._call({"op": "end_episode", "name": f"chronos.{HEAD}", "episode_id": lv.episode_id, "terminal_reward": terminal, "terminated": not truncated, "truncated": truncated})
            if res.get("status") != "ok":
                self.last_error = f"end_episode failed after claim: {res.get('code')}: {res.get('message')}"
                return {"status": "error", "reason": self.last_error, "token": token}
            upd = res.get("update") or {}
            out = {"status": "finished", "token": token, "terminal_reward": terminal, "decisions": lv.decisions, "truncated": truncated,
                   "head": {"status": res.get("status"), "code": res.get("code"), "updated": upd.get("updated"), "skip": upd.get("skip_reason"), "transitions": upd.get("transitions"),
                            "credited": upd.get("credited_transitions"), "grad_norm": upd.get("grad_norm"), "param_delta": upd.get("param_delta_norm"), "step": upd.get("step_after"),
                            "mean_return": upd.get("mean_return"), "param_hash_before": upd.get("parameter_hash_before") or before,
                            "param_hash_after": upd.get("parameter_hash_after") or self.services[f"chronos.{HEAD}"].policy.parameter_hash}}
            self.c["updates_applied" if upd.get("updated") else "updates_skipped"] += 1
            self.c["episodes_finished"] += 1
            self._write_ledger({"token": token, "schema": schema_fingerprint(), "rules": RULES_VERSION, "at": time.time(), "mode": self.mode, "winner": winner, "terminal": terminal, "truncated": truncated, "decisions": lv.decisions,
                                "head": out["head"]})
            db = self._receipt_db()
            if db is not None:
                try:
                    db.execute("UPDATE receipts SET doc = ? WHERE schema = ? AND token = ?", (json.dumps(out), schema_fingerprint(), token))
                except Exception as exc:
                    self.last_error = f"reward applied but final receipt update failed: {exc}"
                    out["persistenceWarning"] = self.last_error
                finally:
                    self.close()
            return out

    def flush(self) -> dict[str, Any]:
        """Update on whatever is pending (train mode), e.g. at shutdown, then checkpoint."""
        if not self.active() or self.mode != "train":
            return {}
        with self.lock:
            res = self._call({"op": "flush", "name": f"chronos.{HEAD}"})
            if (res.get("update") or {}).get("updated"):
                self.c["updates_applied"] += 1                                        # an optimizer step taken at flush is a step like any other
            checkpoint = self._call({"op": "checkpoint", "name": f"chronos.{HEAD}", "reason": "flush"}) if self.state_dir else {"status": "disabled"}
            if checkpoint.get("status") not in ("ok", "disabled"):
                self.last_error = f"checkpoint failed: {checkpoint.get('code')}: {checkpoint.get('message')}"
            return {"updated": (res.get("update") or {}).get("updated"), "checkpoint": checkpoint.get("status")}

    def restore(self, version: str, *, checkpoint: bool = False) -> dict[str, Any]:
        """Explicit, integrity-checked selection/rollback using SLAI's checkpoint manager."""
        if not self.active() or self.state_dir is None:
            return {"status": "error", "message": "a durable active learner is required"}
        with self.lock:
            if self.live:
                return {"status": "rejected", "message": "cannot restore during a live episode"}
            if self.services[f"chronos.{HEAD}"].store.pending_count():
                return {"status": "rejected", "message": "flush pending episodes before restoring a different policy"}
            if checkpoint and self.mode != "train":
                return {"status": "rejected", "message": "saving a rollback requires train mode"}
            restored = self._call({"op": "restore", "name": f"chronos.{HEAD}", "version": version})
            if restored.get("status") == "ok" and checkpoint:
                return self._call({"op": "checkpoint", "name": f"chronos.{HEAD}", "reason": f"rollback to {version}", "force": True})
            return restored

    # ------------------------------------------------------------------------------------------------------------------ reporting
    def status(self) -> dict[str, Any]:
        if not self.active():
            return {"mode": self.mode, "available": False, "error": self.error}
        with self.lock:
            s = self.services[f"chronos.{HEAD}"].status()
            p = s["policy"]
            lu = s.get("last_update") or {}
            head = {"policyId": p["policy_id"], "trainingStep": p["training_step"], "consumedEpisodes": p["consumed_episodes"], "consumedTransitions": p["consumed_transitions"],
                    "parameterHash": p["parameter_hash"][:16], "parametersChangedThisRun": p["parameter_hash"] != self.initial_hash, "checkpointId": p["checkpoint_id"],
                    "restoredFrom": p["restored_from"], "restore": s["restore"].get("status"), "store": s["store"], "updates": s["updates"],
                    "lastUpdate": {k: lu.get(k) for k in ("updated", "skip_reason", "grad_norm", "param_delta_norm", "credited_transitions", "mean_return")},
                    "counters": s["counters"], "lastError": s["last_error"]}
            c = self.c
            return {"mode": self.mode, "available": True, "schema": LEARNING_SCHEMA, "fingerprint": schema_fingerprint(), "stateDir": self.state_dir, "live": len(self.live), "ledger": len(self.ledger), "head": head,
                    "counters": dict(c), "lastError": self.last_error,
                    # what each stage of the pipeline actually did, as separate facts (an acknowledgment is not an optimiser step)
                    "pipeline": {"decisionsRecorded": c["answered"], "rewardEventsRecorded": c["feedback"], "episodesFinished": c["episodes_finished"],
                                 # the shared service's own count of applied updates (finished games *and* flushes): there is one source of truth for optimizer steps
                                 "optimizerSteps": s["updates"]["applied"],
                                 "parametersChanged": head["parametersChangedThisRun"], "checkpointsSaved": head["counters"].get("checkpoints_saved", 0),
                                 "checkpointsRestored": head["counters"].get("checkpoints_restored", 0)}}
