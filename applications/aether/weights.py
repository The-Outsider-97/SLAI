"""The style weights the SLAI player uses: the built-in ones, or a set tuned by ``training.py`` that passed its check and was saved in the data folder."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from . import heur as H
from . import rules as R

SCHEMA = "aether.weights.v1"
FILE = "weights.json"
BOUND = 12.0


def path_of(data_dir: Path) -> Path:
    return data_dir / "learning" / FILE


def parse(doc: Any) -> dict[str, tuple[float, ...]]:
    """Checked weights, or ``ValueError`` naming what is wrong."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or doc.get("rules") != R.RULES_VERSION or doc.get("features") != list(H.FEATURES):
        raise ValueError("the file is for other rules or features")
    table = doc.get("weights")
    if not isinstance(table, dict) or set(table) != set(H.STYLES):
        raise ValueError("it does not hold every style")
    out: dict[str, tuple[float, ...]] = {}
    for style, row in table.items():
        if not isinstance(row, list) or len(row) != len(H.FEATURES):
            raise ValueError(f"{style} has the wrong number of weights")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0.0 <= x <= BOUND for x in row):
            raise ValueError(f"{style} has a weight outside [0, {BOUND}]")
        out[style] = tuple(float(x) for x in row)
    return {s: out[s] for s in H.STYLES}


def load(data_dir: Path | None) -> tuple[dict[str, tuple[float, ...]], str]:
    """(weights, where they came from). An unusable file is reported and ignored, never repaired."""
    built_in = dict(H.STYLE_WEIGHTS)
    if data_dir is None or not path_of(data_dir).is_file():
        return built_in, "built in"
    try:
        return parse(json.loads(path_of(data_dir).read_text(encoding="utf-8"))), "tuned"
    except (OSError, ValueError) as exc:
        return built_in, f"built in (the tuned file was ignored: {exc})"


def document(table: dict[str, tuple[float, ...]], evidence: dict[str, Any]) -> dict[str, Any]:
    return {"schema": SCHEMA, "rules": R.RULES_VERSION, "features": list(H.FEATURES), "weights": {s: [round(x, 4) for x in table[s]] for s in H.STYLES}, "evidence": evidence}
