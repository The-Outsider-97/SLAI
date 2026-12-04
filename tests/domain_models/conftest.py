"""Shared fixtures for the domain-model tests.

Everything here is test-only: the "numerical" toy reference, its tolerances and
its gates exist to exercise code paths and are not release evidence.
"""
from __future__ import annotations

import socket
import sys

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for entry in (str(ROOT), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import domain_helpers as helpers  # noqa: E402


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any attempt to open a connection fails the test."""
    def refuse(*_args, **_kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="session")
def toy_adapter():
    return helpers.register_toy()


@pytest.fixture(scope="session")
def workspace(tmp_path_factory, toy_adapter):
    """One prepared dataset and trained pair shared by read-only tests."""
    return helpers.build_workspace(tmp_path_factory.mktemp("domain"))
