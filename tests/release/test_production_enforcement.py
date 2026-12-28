"""GOV-030/031 end to end: the real factory, real agents, real worker processes and a real HTTP server, under the production profile.

Every scenario runs in a process of its own, because the production profile cannot be left once a process is in it. What counts is
what happened outside the program: requests that reached the server, files that exist, constructors that ran."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import textwrap

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _package in ("cryptography", "scipy", "torch"):  # what Governance, STEM and Reasoning need; the scenarios run in new processes
    if importlib.util.find_spec(_package) is None:
        pytest.skip(f"{_package} is not installed", allow_module_level=True)

PRELUDE = '''
import functools, json, sys, threading, time
from pathlib import Path
sys.path.insert(0, {root!r})
from src.agents.agent_factory import AgentFactory
from src.agents.base_agent import BaseAgent
from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.governance.processing_context import DataClass, GovernanceDenied, Operation, ProcessingContext
from src.agents.governance.agent_gate import installed_gate
seen = {{}}
def attempt(name, call):
    try:
        seen[name] = call()
    except Exception as exc:
        seen[name] = "refused:" + type(exc).__name__
        seen[name + ".why"] = str(exc)[:400]
memory = SharedMemory()
ROOTS = {{"domain": "algebra", "operation": "quadratic_roots", "args": [1, 0, -4]}}
def governed(core, agent, data, operation=Operation.EXECUTE, **over):
    """What a deployment supplies with a call: a signed identity, and the DPO's signed statement about exactly this data."""
    who = core.identity.verify(core.identity.issue("svc-app", "tenant-a", actor_type="service", ttl_seconds=600))
    dpo = core.identity.verify(core.identity.issue("dpo.jansen", None, actor_type="human", roles=("dpo",), ttl_seconds=600))
    digest = core.classification.digest(data)
    evidence = core.classification.attest(dpo, data_class=DataClass.NON_PERSONAL, data_digest=digest, purpose="maintenance",
                                          tenant_id="tenant-a", rationale="Operational request without any data about persons")
    context = dict(operation=operation.value, purpose="maintenance", data_class="non_personal", tenant_id="tenant-a", agent_id=agent,
                   classification_evidence=evidence, data_digest=digest, identity_token=who.token, **over)
    return {{**data, "governance_context": context}}
'''


def run(body: str, tmp_path: Path, *, key: bool = True, profile: str | None = "production", timeout: int = 240) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLAI_GOVERNANCE")}
    env.update(PYTHONPATH=str(ROOT), SLAI_MODEL_SOURCE="local", SLAI_MODEL_OFFLINE="1", SLAI_TASK_REGISTER="off", SLAI_PREDICTION_JOURNAL="off")
    if key:
        env["SLAI_GOVERNANCE_MASTER_KEY"] = "k" * 48
    if profile:
        env["SLAI_GOVERNANCE_PROFILE"] = profile
    script = PRELUDE.format(root=str(ROOT)) + textwrap.dedent(body) + "\nprint('@@' + json.dumps(seen, default=str))\n"
    done = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=timeout)
    lines = [line for line in done.stdout.splitlines() if line.startswith("@@")]
    assert lines, f"no result\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}"
    return json.loads(lines[-1][2:])


def _roots(value):
    """The answer as a list, also after the text form a worker process returns complex numbers in."""
    return [complex(r["real"], r["imag"]) if isinstance(r, dict) else r for r in value]


def solved(result) -> bool:
    """x^2 - 4 = 0 was really solved: the agent did its work, it did not merely return something."""
    return isinstance(result, dict) and result.get("status") == "success" and [complex(str(root).replace(" ", "")) for root in _roots(result["result"])] == [-2, 2]


def test_a_governed_call_runs_and_an_ungoverned_one_does_not(tmp_path):
    seen = run('''
        factory = AgentFactory()
        agent = factory.create("stem", memory)
        core = installed_gate().core
        attempt("governed", lambda: agent.execute(governed(core, "stem", ROOTS)))
        attempt("ungoverned", lambda: agent.execute(ROOTS))
        attempt("other data", lambda: agent.execute({**governed(core, "stem", ROOTS), "patient": "Jan Jansen"}))
        attempt("other agent", lambda: agent.execute(governed(core, "reader", ROOTS)))
        profile = factory.create("governance", memory).health()["enforcement_profile"]
        seen["profile"] = [profile["profile"], profile["source"]]
        factory.shutdown()
    ''', tmp_path)
    assert solved(seen["governed"]), seen
    assert seen["ungoverned"] == seen["other data"] == seen["other agent"] == "refused:GovernanceDenied"
    assert seen["profile"] == ["production", "environment"]


def test_without_a_signing_key_nothing_is_created_in_production_but_recording_still_works(tmp_path):
    body = '''
        factory = AgentFactory()
        attempt("stem", lambda: type(factory.create("stem", memory)).__name__)
        attempt("reasoning", lambda: type(factory.create("reasoning", memory)).__name__)
        seen["existing"] = sorted(factory.active_agents)
        factory.shutdown()
    '''
    seen = run(body, tmp_path, key=False)
    assert seen["stem"] == seen["reasoning"] == "refused:GovernanceUnavailableError"
    assert "identity_authority" in seen["stem.why"]
    assert seen["existing"] == ["governance"]
    recording = run(body, tmp_path, key=False, profile=None)
    assert recording["stem"] == "STEMAgent"


BROKEN = '''
        import src.agents.governance_agent as module
        starts, built = [], []
        def broken(self, *args, **kwargs):
            starts.append(time.monotonic()); time.sleep(0.3); raise OSError("policy store unavailable")
        module.GovernanceAgent.__init__ = broken
        import src.agents.stem_agent as stem
        original = stem.STEMAgent.__init__
        @functools.wraps(original)
        def counted(self, *args, **kwargs):
            built.append(1); return original(self, *args, **kwargs)
        stem.STEMAgent.__init__ = counted
        factory = AgentFactory()
'''


def test_a_failed_governance_start_stops_the_second_agent_too_and_concurrent_ones(tmp_path):
    seen = run(BROKEN + '''
        attempt("first", lambda: factory.create("stem", memory))
        attempt("second", lambda: factory.create("stem", memory))
        seen["starts"] = len(starts)
        other = AgentFactory()
        def ask(n): attempt(f"thread{n}", lambda: other.create("stem", memory))
        threads = [threading.Thread(target=ask, args=(n,)) for n in range(6)]
        [t.start() for t in threads]; [t.join() for t in threads]
        seen["built"] = len(built)
    ''', tmp_path)
    refused = [seen[name] for name in ("first", "second", *(f"thread{n}" for n in range(6)))]
    assert all(str(outcome).startswith("refused:") for outcome in refused), seen
    assert seen["built"] == 0
    assert seen["starts"] == 1  # the second request did not start it again at once


def test_the_recording_profile_keeps_working_when_governance_cannot_start(tmp_path):
    seen = run(BROKEN + '''
        attempt("first", lambda: type(factory.create("stem", memory)).__name__)
        from src.agents.governance.agent_gate import ungoverned_executions
        factory.create("stem", memory).execute(ROOTS)
        seen["ungoverned"] = sum(ungoverned_executions().values())
    ''', tmp_path, profile=None)
    assert seen["first"] == "STEMAgent"
    assert seen["ungoverned"] >= 1  # it runs, and is known to have run ungoverned


def test_agents_never_receive_the_governance_context_unless_they_pass_it_on(tmp_path):
    seen = run('''
        factory = AgentFactory()
        got = {}
        for name in ("stem", "animation", "optimization", "control"):
            agent = factory.create(name, memory)
            type(agent).perform_task = lambda self, task, name=name: got.__setitem__(name, sorted(task)) or {"status": "success"}
            agent.execute(governed(installed_gate().core, name, {"operation": "x"}))
        seen.update(got)
    ''', tmp_path)
    assert seen["stem"] == seen["animation"] == seen["optimization"] == ["operation"]
    assert seen["control"] == ["governance_context", "operation"]


def test_losing_governance_stops_creation_and_execution(tmp_path):
    seen = run('''
        factory = AgentFactory()
        agent = factory.create("stem", memory)
        call = governed(installed_gate().core, "stem", ROOTS)
        factory.create("governance", memory).shutdown()
        attempt("execute", lambda: agent.execute(call))
        attempt("create", lambda: factory.create("reasoning", memory))
        attempt("delegate", lambda: agent.call_external("stem", "perform_task", {"task_data": ROOTS}))
    ''', tmp_path)
    assert seen["execute"] == "refused:GovernanceDenied"
    assert seen["create"] == "refused:GovernanceUnavailableError"
    assert seen["delegate"].startswith("refused:")


def test_an_unregistered_agent_class_is_never_imported(tmp_path):
    seen = run('''
        from src.agents.factory.agent_meta_data import AgentMetaData
        factory = AgentFactory()
        factory.create("stem", memory)
        factory.register_agent(AgentMetaData(name="stowaway", class_name="STEMAgent", module_path="src.agents.stem_agent"))
        attempt("create", lambda: factory.create("stowaway", memory))
        seen["log"] = installed_gate().core.decision_log(1)[0]["reasons"]
    ''', tmp_path)
    assert seen["create"] == "refused:GovernanceDenied", seen
    assert seen["log"] == ["GOV-CAP-13:agent_has_no_registered_capability"]


def test_delegation_is_gated_whatever_the_action(tmp_path):
    """``call_external`` used to run every action except ``execute`` without asking the gate."""
    seen = run('''
        factory = AgentFactory()
        caller, core = factory.create("reasoning", memory), None
        core = installed_gate().core
        target = factory.create("stem", memory)
        ran = []
        original = type(target).perform_task
        type(target).perform_task = lambda self, task_data: ran.append(1) or original(self, task_data)
        attempt("ungoverned", lambda: caller.call_external("stem", "perform_task", {"task_data": ROOTS}))
        seen["ran ungoverned"] = len(ran)
        attempt("governed", lambda: caller.call_external("stem", "perform_task", {"task_data": governed(core, "stem", ROOTS)}))
        seen["ran"] = len(ran)
        attempt("private", lambda: caller.call_external("stem", "_record_execution", {}))
        attempt("unregistered", lambda: caller.call_external("stem", "runtime_status", {}))
        factory.shutdown()
    ''', tmp_path)
    assert seen["ungoverned"] == "refused:GovernanceDenied" and seen["ran ungoverned"] == 0
    assert solved(seen["governed"]) and seen["ran"] == 1, seen
    assert seen["private"] == seen["unregistered"] == "refused:DelegationDenied"


def test_a_request_leaves_the_machine_only_while_it_is_authorised(tmp_path):
    """A real server counts what arrives. The emergency stop comes while the agent is running, between two requests."""
    seen = run('''
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import urllib.request
        from src.agents.governance.effect_boundary import guard_effect, governed_scope
        arrived = []
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                arrived.append(self.path); self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
            def log_message(self, *args): pass
        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        class Caller(BaseAgent):
            def perform_task(self, task):
                guard_effect("network_outbound", url)
                urllib.request.urlopen(url + task["path"], timeout=10).read()
                if task.get("revoke"):
                    officer = core.identity.verify(core.identity.issue("officer", None, actor_type="human", roles=("safety_officer",), ttl_seconds=600))
                    core.oversight.activate_emergency("global", officer, "test of the emergency stop")
                    guard_effect("network_outbound", url)
                    urllib.request.urlopen(url + "/after-stop", timeout=10).read()
                return {"status": "success"}
        factory = AgentFactory()
        factory.create("stem", memory)
        gate = installed_gate(); core = gate.core
        from src.agents.governance.policy_registry import Capability
        core.capabilities.register(Capability("caller.execute", "caller", "execute", frozenset({DataClass.NON_PERSONAL})))
        gate.aliases["Caller"] = "caller"
        agent = Caller(shared_memory=memory, agent_factory=factory)
        attempt("ungoverned", lambda: agent.execute({"path": "/ungoverned"}))
        attempt("bypass", lambda: agent.perform_task({"path": "/bypass"}))
        attempt("governed", lambda: agent.execute(governed(core, "caller", {"path": "/governed"}))["status"])
        attempt("stopped", lambda: agent.execute(governed(core, "caller", {"path": "/before-stop", "revoke": True})))
        attempt("later", lambda: agent.execute(governed(core, "caller", {"path": "/later"})))
        seen["arrived"] = arrived
    ''', tmp_path)
    assert seen["arrived"] == ["/governed", "/before-stop"], seen
    assert seen["governed"] == "success"
    assert seen["ungoverned"] == seen["bypass"] == seen["later"] == "refused:GovernanceDenied"
    assert seen["stopped"] == "refused:GovernanceDenied" or seen["stopped"]["status"] == "failed", seen["stopped"]


def test_a_worker_process_runs_under_the_authorisation_it_was_given(tmp_path):
    seen = run('''
        from src.agents.factory.out_of_process_agent import OutOfProcessAgentProxy
        factory = AgentFactory()
        factory.create("stem", memory)
        core = installed_gate().core
        proxy = OutOfProcessAgentProxy("stem", "src.agents.stem_agent", "STEMAgent", "test")
        attempt("governed", lambda: proxy.execute(governed(core, "stem", ROOTS)))
        attempt("ungoverned", lambda: proxy.execute(ROOTS))
        attempt("outside any scope", lambda: proxy.perform_task(ROOTS))
        wrong = OutOfProcessAgentProxy("stem", "src.agents.reader_agent", "ReaderAgent", "test")
        attempt("other class", lambda: wrong.execute(governed(core, "stem", ROOTS)))
        import subprocess
        payload = json.dumps({"module_path": "src.agents.stem_agent", "class_name": "STEMAgent", "method": "execute", "args": [ROOTS]})
        direct = subprocess.run([sys.executable, "-m", "src.agents.factory.remote_worker"], input=payload, capture_output=True, text=True, timeout=120)
        seen["direct"] = [direct.returncode, "GovernanceDenied" in direct.stdout]
        factory.shutdown()
    ''', tmp_path, timeout=400)
    assert solved(seen["governed"]), seen["governed"]
    assert seen["ungoverned"] == seen["outside any scope"] == "refused:GovernanceDenied"
    assert "GovernanceDenied" in json.dumps(seen["other class"]), seen["other class"]
    assert seen["direct"] == [1, True]
