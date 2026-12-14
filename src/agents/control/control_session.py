"""Session lifecycle, pinned revisions and per-session mutable state.

A session belongs to one tenant and pins one plant version, one configuration revision and one constraint
revision.  All mutation happens under the session lock.  ``loop`` holds the last *observed* facts and the
controller/estimator state; the input actually applied is recorded only when the caller, the effect
boundary or a declared simulation assumption provides it.

Snapshots are JSON-safe.  A restored session is paused and carries no loop state: it must be reset, and
nothing is ever replayed.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections import OrderedDict, deque
from collections.abc import Mapping
from threading import Event, RLock
from typing import Any

from .control_types import Mode, SessionStatus, SystemDefinition
from .utils.control_errors import ControlReplayError, ControlRevisionError, ControlSessionError

_TRANSITIONS = {
    SessionStatus.INITIALIZED: {SessionStatus.ACTIVE, SessionStatus.PAUSED, SessionStatus.CLOSED},
    SessionStatus.ACTIVE: {SessionStatus.PAUSED, SessionStatus.INITIALIZED, SessionStatus.CLOSED},
    SessionStatus.PAUSED: {SessionStatus.INITIALIZED, SessionStatus.CLOSED},
    SessionStatus.CLOSED: set(),
}


class ControlSession:
    def __init__(self, *, session_id: str, tenant_id: str, system: SystemDefinition, profile: Mapping[str, Any],
                 mode: Mode, config_revision: str, constraint_revision: str, created_at: float, assume_applied: bool,
                 initial_input: list[float] | None, max_history: int, max_request_cache: int) -> None:
        self.session_id, self.tenant_id = session_id, tenant_id
        self.system, self.profile = system, dict(profile)
        self.mode, self.assume_applied = mode, assume_applied
        self.config_revision, self.constraint_revision = config_revision, constraint_revision
        self.created_at = created_at
        self.initial_input = None if initial_input is None else list(initial_input)
        self.status = SessionStatus.INITIALIZED
        self.revision = 1
        self.runtime: Any = None                      # controller, estimator, filter: rebuilt, never persisted
        self.loop: dict[str, Any] = {}
        self.outstanding: dict[str, Any] | None = None
        self.consumed: deque[str] = deque(maxlen=max_request_cache)
        self.approval: dict[str, Any] | None = None
        self.pending_dispatch: dict[str, Any] | None = None
        self.history: deque[dict[str, Any]] = deque(maxlen=max_history)
        self._requests: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()
        self._max_requests = max_request_cache
        self.lock = RLock()
        self.cancelled = Event()

    # ------------------------------------------------------------------ lifecycle
    def transition(self, target: SessionStatus) -> None:
        if target not in _TRANSITIONS[self.status]:
            raise ControlSessionError("Session cannot make that transition",
                                      context={"session_id": self.session_id, "from": self.status.value, "to": target.value})
        self.status = target
        self.revision += 1

    def require_computable(self) -> None:
        if self.status not in (SessionStatus.INITIALIZED, SessionStatus.ACTIVE):
            raise ControlSessionError("Session does not accept computation",
                                      context={"session_id": self.session_id, "status": self.status.value})

    def check_revision(self, expected: int | None) -> None:
        if expected is not None and expected != self.revision:
            raise ControlRevisionError("Session revision has moved", context={"expected": expected, "actual": self.revision})

    # ------------------------------------------------------------------ idempotency
    def cached(self, request_id: str, payload_digest: str) -> dict[str, Any] | None:
        entry = self._requests.get(request_id)
        if entry is None:
            return None
        if entry[0] != payload_digest:
            raise ControlReplayError("request_id was already used with a different payload", context={"request_id": request_id})
        return entry[1]

    def remember(self, request_id: str, payload_digest: str, response: dict[str, Any]) -> None:
        self._requests[request_id] = (payload_digest, response)
        while len(self._requests) > self._max_requests:
            self._requests.popitem(last=False)

    def forget_requests(self) -> None:
        self._requests.clear()

    # ------------------------------------------------------------------ views
    def public_status(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id, "status": self.status.value, "revision": self.revision, "mode": self.mode.value,
            "system_id": self.system.system_id, "system_version": self.system.version,
            "config_revision": self.config_revision, "constraint_revision": self.constraint_revision,
            "controller": self.profile.get("controller", {}).get("type"),
            "last_sequence": self.loop.get("sequence"),
            "applied_input_known": self.loop.get("applied") is not None,
            "outstanding_proposal": None if self.outstanding is None else self.outstanding["proposal_id"],
            "pending_dispatch": None if self.pending_dispatch is None else self.pending_dispatch["state"],
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id, "tenant_id": self.tenant_id, "system": self.system.to_spec(),
            "system_version": self.system.version, "profile": self.profile, "mode": self.mode.value,
            "status": self.status.value, "revision": self.revision, "config_revision": self.config_revision,
            "constraint_revision": self.constraint_revision, "created_at": self.created_at,
            "assume_applied": self.assume_applied, "initial_input": self.initial_input,
            "consumed": list(self.consumed), "pending_dispatch": self.pending_dispatch,
        }


__all__ = ["ControlSession"]
