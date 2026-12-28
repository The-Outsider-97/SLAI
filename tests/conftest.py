"""Process-wide hooks installed by one test must not decide what the next one sees.

Starting the Governance Agent (which ``AgentFactory`` does on its own) installs the agent gate, the effect boundary and the
delegation authoriser for the whole process, and a communication host installs its runtime the same way. That is correct in
production. In one pytest process it made results depend on which tests ran earlier, so every test class (and every test
function outside a class) starts and ends with the hooks that were installed before it.
"""
from __future__ import annotations

import contextlib
import os

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("SLAI_TASK_REGISTER", "off")  # keys used by one test run mean nothing to the next
os.environ.setdefault("SLAI_PREDICTION_JOURNAL", "off")  # forecasts of one test run are not history for the next


@contextlib.contextmanager
def _hooks_restored():
    from src.agents.governance import agent_gate, delegation_guard, effect_boundary, enforcement_profile
    from src.communication import communication_manager

    hooks = ((agent_gate, "_gate"), (delegation_guard, "_authorizer"), (effect_boundary, "_boundary"),
             (enforcement_profile, "_active"),
             (communication_manager, "_installed"))
    before = [getattr(module, name) for module, name in hooks]
    yield
    for (module, name), value in zip(hooks, before):
        setattr(module, name, value)


@pytest.fixture(scope="module", autouse=True)
def _hooks_do_not_leave_the_module():
    """Covers what the module's own module-wide fixtures install; those run before the class-level fixture below."""
    with _hooks_restored():
        yield


@pytest.fixture(scope="class", autouse=True)
def _hooks_do_not_leave_the_class(_hooks_do_not_leave_the_module):
    with _hooks_restored():
        yield


@pytest.fixture(scope="module", autouse=True)
def _shared_memory_starts_empty():
    """``SharedMemory`` is one store per process, so agents of an earlier module would hand their entities to this one."""
    from src.agents.collaborative.shared_memory import SharedMemory

    memory = SharedMemory._instance
    if memory is not None and not memory._closed:
        memory.clear_all()
    yield


@pytest.fixture(scope="session", autouse=True)
def _provenance_of_tests_stays_out_of_the_repository(tmp_path_factory):
    """The Provenance Agent keeps its lineage in ``data/provenance``; what tests record there would become part of the user's."""
    from src.agents.provenance.provenance_memory import ProvenanceMemory
    from src.agents.provenance.provenance_store import ProvenanceStore

    root = tmp_path_factory.mktemp("provenance")
    patch = pytest.MonkeyPatch()
    for owner in (ProvenanceStore, ProvenanceMemory):
        if "_repository_root" in vars(owner):
            patch.setattr(owner, "_repository_root", staticmethod(lambda: root))
    yield
    patch.undo()
