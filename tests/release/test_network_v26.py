"""Behaviour checks for the Network agent (v2.6 checklist: transport integrity, availability,
replay protection, backpressure, reconnect, secure shutdown).

A local HTTP server stands in for the remote side, so delivery, replay and refusal are observed
on the wire: the test counts what the server actually received.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

LOOPBACK_ALLOWED = {"tls_required": False, "allow_loopback_hosts": True}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    received: list = []

    def _respond(self, status: int, body: str) -> None:
        encoded = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:  # noqa: N802
        self._respond(200, json.dumps({"ok": True}))

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or 0)
        type(self).received.append(self.rfile.read(length) if length else b"")
        self._respond(200, json.dumps({"ok": True}))

    def log_message(self, *args) -> None:  # noqa: D102
        return


@pytest.fixture()
def server():
    _Handler.received = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.15)
    host, port = httpd.server_address
    try:
        yield f"http://{host}:{port}/relay", _Handler
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2.0)


@pytest.fixture()
def agent(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.chdir(tmp_path)
    from src.agents.collaborative.shared_memory import SharedMemory
    from src.agents.network_agent import NetworkAgent

    created = NetworkAgent(shared_memory=SharedMemory(), agent_factory=None)
    try:
        yield created
    finally:
        try:
            created.shutdown()
        except Exception:  # noqa: BLE001 - already shut down in some tests
            pass


def envelope(endpoint: str, **overrides) -> dict:
    payload = {
        "payload": {"hello": "network"},
        "channel": "http",
        "protocol": "http",
        "endpoint": endpoint,
        "route": "primary",
        "operation": "send",
        "timeout_ms": 1500,
        "message_id": "message-1",
    }
    payload.update(overrides)
    return payload


def test_plain_http_to_a_loopback_host_needs_an_explicit_decision(agent, server) -> None:
    from src.agents.network.utils.network_errors import NetworkError

    endpoint, handler = server
    with pytest.raises(NetworkError):
        agent.relay(envelope(endpoint))
    assert handler.received == []


def test_a_message_refused_by_policy_can_be_sent_after_the_cause_is_fixed(agent, server) -> None:
    from src.agents.network.utils.network_errors import NetworkError

    endpoint, handler = server
    with pytest.raises(NetworkError):
        agent.relay(envelope(endpoint))
    assert handler.received == []

    result = agent.relay(envelope(endpoint), dict(LOOPBACK_ALLOWED))
    assert result["status"] == "delivered"
    assert len(handler.received) == 1


def test_the_same_message_is_never_delivered_twice(agent, server) -> None:
    endpoint, handler = server
    first = agent.relay(envelope(endpoint), dict(LOOPBACK_ALLOWED))
    assert first["status"] == "delivered"

    second = agent.relay(envelope(endpoint), dict(LOOPBACK_ALLOWED))
    assert second["status"] == "replayed"
    assert second["replayed"] is True
    assert len(handler.received) == 1


def test_a_different_message_to_the_same_endpoint_is_delivered(agent, server) -> None:
    endpoint, handler = server
    agent.relay(envelope(endpoint), dict(LOOPBACK_ALLOWED))
    second = agent.relay(
        envelope(endpoint, message_id="message-2", payload={"hello": "again"}),
        dict(LOOPBACK_ALLOWED),
    )
    assert second["status"] == "delivered"
    assert len(handler.received) == 2


def test_an_unknown_channel_has_no_route_and_sends_nothing(agent, server) -> None:
    from src.agents.network.utils.network_errors import NetworkError

    endpoint, handler = server
    with pytest.raises(NetworkError):
        agent.relay(envelope(endpoint, channel="carrier-pigeon", message_id="message-3"), dict(LOOPBACK_ALLOWED))
    assert handler.received == []


def test_an_unreachable_endpoint_fails_without_claiming_delivery(agent) -> None:
    from src.agents.network.utils.network_errors import NetworkError

    with pytest.raises(NetworkError):
        agent.relay(
            envelope("http://127.0.0.1:1/relay", message_id="message-4", timeout_ms=400),
            dict(LOOPBACK_ALLOWED),
        )
    record = agent.lifecycle.deliveries.get_delivery("message-4")
    assert record is None or record["state"] != "acked"


def test_a_delivered_message_is_not_reopened_for_another_attempt(agent, server) -> None:
    from src.agents.network.utils.network_errors import DuplicateMessageError

    endpoint, _ = server
    agent.relay(envelope(endpoint), dict(LOOPBACK_ALLOWED))
    with pytest.raises(DuplicateMessageError):
        agent.lifecycle.deliveries.reopen_delivery("message-1")


def test_a_message_that_never_arrived_can_start_a_new_attempt(agent, server) -> None:
    endpoint, _ = server
    agent.lifecycle.begin_delivery(envelope(endpoint, message_id="message-5"))
    agent.lifecycle.dead_letter("message-5", RuntimeError("probe: never arrived"))
    record = agent.lifecycle.deliveries.get_delivery("message-5")
    assert record["state"] == "dead_lettered"

    reopened = agent.lifecycle.deliveries.reopen_delivery("message-5")
    assert reopened["state"] != "dead_lettered"
    assert reopened["metadata"]["reopened_from"] == "dead_lettered"


def test_shutdown_refuses_further_traffic(agent, server) -> None:
    from src.agents.network.utils.network_errors import SessionClosedError

    endpoint, handler = server
    agent.relay(envelope(endpoint), dict(LOOPBACK_ALLOWED))
    agent.shutdown()
    with pytest.raises(SessionClosedError):
        agent.relay(envelope(endpoint, message_id="message-6"), dict(LOOPBACK_ALLOWED))
    assert len(handler.received) == 1


def test_health_reports_every_subsystem(agent) -> None:
    health = agent.get_network_health()
    for subsystem in ("network_memory", "stream", "reliability", "policy", "lifecycle", "metrics"):
        assert subsystem in health


def test_an_unsupported_operation_is_rejected(agent) -> None:
    from src.agents.network.utils.network_errors import PayloadValidationError

    with pytest.raises(PayloadValidationError):
        agent.perform_task({"operation": "fly"})
    with pytest.raises(PayloadValidationError):
        agent.perform_task("not a mapping")
