"""The inferences about a position, written once as data and run by SLAI's Reasoning Agent (or, when it cannot be used, by the same rules in plain Python).

A fact is ``(subject, predicate, object)``. An inference fires when all its premises are known; the conclusion carries the lowest premise confidence
times the inference's weight, so conclusions chain.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

from . import rules as R

Fact = tuple[str, str, str]

# name, premises, conclusion, weight
INFERENCES: tuple[tuple[str, tuple[Fact, ...], Fact, float], ...] = (
    ("their_link_is_close", (("foe", "path", "close"),), ("self", "must", "disrupt"), 0.95),
    ("our_link_is_close", (("self", "path", "close"),), ("self", "should", "finish"), 0.90),
    ("both_close_is_a_race", (("self", "should", "finish"), ("self", "must", "disrupt")), ("match", "is", "race"), 0.90),
    ("their_third_well", (("foe", "wells", "two"), ("foe", "well", "near")), ("self", "must", "deny_wells"), 0.95),
    ("our_third_well", (("self", "wells", "two"), ("self", "well", "near")), ("self", "should", "claim_well"), 0.95),
    ("two_wells_shut_the_door", (("self", "wells", "two"),), ("foe", "well_victory", "closed"), 1.00),
    ("then_only_their_path_matters", (("foe", "well_victory", "closed"), ("foe", "path", "growing")), ("self", "must", "disrupt"), 0.70),
    ("behind_on_wells_late", (("clock", "is", "late"), ("self", "wells", "behind")), ("self", "must", "claim_well"), 0.90),
    ("ahead_on_wells_late", (("clock", "is", "late"), ("self", "wells", "ahead")), ("self", "should", "hold"), 0.85),
    ("few_resonators", (("self", "resonators", "scarce"),), ("self", "should", "conserve"), 0.80),
    ("lead_is_worth_securing", (("self", "path", "ahead"), ("self", "resonators", "plenty")), ("self", "should", "hold"), 0.60),
)

# conclusion -> how much it favours each style of play
CONCLUSION_BIAS: dict[Fact, dict[str, float]] = {
    ("self", "must", "disrupt"): {"sever": 1.0, "anchor": 0.3},
    ("self", "should", "finish"): {"weave": 1.0},
    ("match", "is", "race"): {"balance": 0.3, "weave": 0.2},
    ("self", "must", "deny_wells"): {"anchor": 1.0, "harvest": 0.5},
    ("self", "should", "claim_well"): {"harvest": 1.0},
    ("self", "must", "claim_well"): {"harvest": 0.9},
    ("self", "should", "hold"): {"anchor": 0.6},
    ("self", "should", "conserve"): {"anchor": -0.6, "weave": 0.2},
}

CONCLUSION_WORDS: dict[Fact, str] = {
    ("self", "must", "disrupt"): "their edge link must be disrupted",
    ("self", "should", "finish"): "the edge link is within reach",
    ("match", "is", "race"): "both links are close: it is a race",
    ("self", "must", "deny_wells"): "their third well must be denied",
    ("self", "should", "claim_well"): "the third well can be claimed",
    ("self", "must", "claim_well"): "wells are needed before the turn limit",
    ("self", "should", "hold"): "the lead is worth anchoring",
    ("self", "should", "conserve"): "resonators are scarce",
    ("foe", "well_victory", "closed"): "they can no longer win on wells",
}


def observations(sit: Mapping[str, Any]) -> dict[Fact, float]:
    """The facts read off the position, with how strongly each holds."""
    out: dict[Fact, float] = {}
    if sit["foe_path"] <= 4:
        out[("foe", "path", "close")] = 1.0 if sit["foe_path"] <= 2 else 0.7
    elif sit["foe_path"] <= 6:
        out[("foe", "path", "growing")] = 0.8
    if sit["own_path"] <= 4:
        out[("self", "path", "close")] = 1.0 if sit["own_path"] <= 2 else 0.7
    if sit["own_path"] + 2 <= sit["foe_path"]:
        out[("self", "path", "ahead")] = 0.9
    for who, key in (("self", "own"), ("foe", "foe")):
        if sit[f"{key}_wells"] >= 2:
            out[(who, "wells", "two")] = 1.0
        if sit[f"{key}_well_dist"] <= 4:
            out[(who, "well", "near")] = 1.0 if sit[f"{key}_well_dist"] <= 2.5 else 0.7
    if sit["own_wells"] > sit["foe_wells"]:
        out[("self", "wells", "ahead")] = 1.0
    elif sit["own_wells"] < sit["foe_wells"]:
        out[("self", "wells", "behind")] = 1.0
    if sit["turns_left"] <= R.MAX_TURNS // 5:
        out[("clock", "is", "late")] = 1.0
    if sit["own_resonators"] <= 1:
        out[("self", "resonators", "scarce")] = 1.0
    elif sit["own_resonators"] >= 3:
        out[("self", "resonators", "plenty")] = 1.0
    return out


def inference_rule(premises: tuple[Fact, ...], conclusion: Fact, weight: float) -> Callable[[Mapping[Fact, float]], dict[Fact, float]]:
    """One inference as the callable the Reasoning Agent's rule engine takes."""
    def fire(known: Mapping[Fact, float]) -> dict[Fact, float]:
        if all(p in known for p in premises):
            return {conclusion: min(float(known[p]) for p in premises) * weight}
        return {}
    return fire


def derive(facts: Mapping[Fact, float], rounds: int = 3) -> dict[Fact, float]:
    """Forward chaining in plain Python: the fallback, and the reference the tests compare the agent with."""
    known = dict(facts)
    for _ in range(rounds):
        changed = False
        for _, premises, conclusion, weight in INFERENCES:
            for fact, conf in inference_rule(premises, conclusion, weight)(known).items():
                if conf > known.get(fact, 0.0):
                    known[fact], changed = conf, True
        if not changed:
            break
    return {k: v for k, v in known.items() if k not in facts}


def bias_of(conclusions: Mapping[Fact, float], styles: tuple[str, ...]) -> dict[str, float]:
    bias = {s: 0.0 for s in styles}
    for fact, conf in conclusions.items():
        for style, weight in CONCLUSION_BIAS.get(fact, {}).items():
            bias[style] += weight * conf
    return bias


def words(conclusions: Mapping[Fact, float]) -> list[str]:
    return [CONCLUSION_WORDS[f] for f, _ in sorted(conclusions.items(), key=lambda kv: -kv[1]) if f in CONCLUSION_WORDS]
