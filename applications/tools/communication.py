"""Turning protected communication on for an application process, once, from its launcher.

An application never composes Governance, Privacy or the journal itself. It asks the host composition in ``src.communication``
(the same one every other SLAI launcher uses) to start, before the application serves a request or loads an agent.

* mode ``off`` (the default): nothing changes.
* mode ``diagnostic``: a missing prerequisite is reported as a notice and the application starts without protected communication.
* mode ``required``: a missing prerequisite stops the application with the reason (``CommunicationStartupError``).
"""
from __future__ import annotations

from typing import Any, Callable, Iterable

from .agents import AgentHub


def agent_names(hub: AgentHub | None, extra: Iterable[str] = ()) -> Callable[[], set[str]]:
    """Endpoint names this application may use: its principal, the runtime, the agents it declares and any it has loaded."""
    from src.communication.communication_integration import APPLICATION_PRINCIPAL, safe_identifier

    def names() -> set[str]:
        found = {APPLICATION_PRINCIPAL, "runtime", *extra}
        if hub is not None:
            for spec in hub.specs.values():
                found.update((spec.key, spec.cls))
            found.update(getattr(agent, "name", None) or "" for agent in list(getattr(hub, "_agents", {}).values()))
        return {safe_identifier(name) for name in found if name}
    return names


def start_for_application(hub: AgentHub | None = None, *, extra_agents: Iterable[str] = ()) -> tuple[Any | None, str | None]:
    """``(host, notice)``. ``host`` is None when communication is off or (diagnostic) could not start; ``notice`` says why.

    Raises ``CommunicationStartupError`` in required mode. Call ``host.stop()`` when the application closes.
    """
    from src.communication.communication_host import CommunicationHost, settings_from_config
    settings = settings_from_config()
    if settings.mode == "off":
        return None, None
    host = CommunicationHost(settings, agent_names=agent_names(hub, extra_agents))
    host.start()                                   # raises in required mode
    if host.runtime is None:
        return None, f"Protected communication is off: {host.problem}"
    return host, None
