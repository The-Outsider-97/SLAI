"""Explicit non-mutating SPT migration dispatch."""
from __future__ import annotations

from copy import deepcopy

from .utils.spt_errors import UnsupportedFeatureError

CURRENT_VERSION = "1.0.0"


def migrate(document, *, target=CURRENT_VERSION):
    if target != CURRENT_VERSION or document.get("version") != CURRENT_VERSION:
        raise UnsupportedFeatureError("no migration path is available for this SPT version")
    return deepcopy(document), {"source": CURRENT_VERSION, "target": target, "changed": False, "losses": []}
