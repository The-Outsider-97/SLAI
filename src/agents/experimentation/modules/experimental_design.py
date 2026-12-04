"""Experimental designs: two-arm, paired, blocked, cluster-randomized and bounded two-level factorial designs.

Supported (and validated by tests) designs
------------------------------------------
``two_arm``   completely or stratified randomized comparison of a comparator and a treatment (fixed allocation ratio);
``paired``    each experimental unit receives both conditions, with the order randomized (within-unit contrast);
``blocked``   randomized complete blocks: units are grouped on a pre-treatment blocking variable and randomized inside
              each block;
``cluster``   whole clusters are randomized; the cluster is the independent unit of analysis (individual rows inside a
              cluster are *not* independent replicates);
``factorial`` two-level full factorial 2^k and regular fractional 2^(k-p) designs (Box & Wilson 1951 context), with the
              defining-relation/alias structure computed exactly (aliasing is mod-2 word multiplication).

Anything else (response-surface/central-composite, Latin squares, crossover with carry-over, adaptive allocation) is
reported as unsupported rather than approximated.  Effects follow the usual ``+1/-1`` coding, the effect of a factor
being the mean response at the high level minus the mean at the low level.
"""
from __future__ import annotations

__version__ = "2.5.0"

import itertools

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..experimentation_types import ExperimentationSettings
from ..utils.experimentation_errors import InvalidProtocolError, UnsupportedDesignError
from ..utils.experimentation_helpers import fields, integer, one_of, sequence, text

_BASIC = ("two_arm", "paired", "blocked", "cluster")
_UNSUPPORTED_NAMES = ("response_surface", "central_composite", "box_behnken", "latin_square", "crossover", "adaptive_allocation")


@dataclass(frozen=True)
class FactorialSpec:
    factors: tuple[tuple[str, tuple[str, str]], ...]    # (name, (low_label, high_label))
    generators: tuple[tuple[int, int], ...]             # (generated factor index, bitmask over base factors)
    replicates: int

    @property
    def k(self) -> int:
        return len(self.factors)

    @property
    def p(self) -> int:
        return len(self.generators)

    @property
    def cells(self) -> int:
        return 2 ** (self.k - self.p)


@dataclass(frozen=True)
class DesignSpec:
    kind: str
    arms: tuple[str, ...]                               # comparator first; for factorial: the cell labels
    ratio: tuple[int, ...]
    cluster_unit: str | None = None
    blocking_variable: str | None = None
    factorial: FactorialSpec | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.kind, "arms": list(self.arms), "allocation_ratio": list(self.ratio),
                               "cluster_unit": self.cluster_unit, "blocking_variable": self.blocking_variable, "notes": list(self.notes)}
        if self.factorial:
            out["factorial"] = {"factors": [[n, list(lv)] for n, lv in self.factorial.factors], "replicates": self.factorial.replicates,
                                "generators": [_generator_text(self.factorial, g) for g in self.factorial.generators]}
        return out


def _letter(index: int) -> str:
    return chr(ord("A") + index)


def _word(mask: int, k: int) -> str:
    return "".join(_letter(i) for i in range(k) if mask >> i & 1) or "I"


def _generator_text(spec: FactorialSpec, generator: tuple[int, int]) -> str:
    return f"{_letter(generator[0])}={_word(generator[1], spec.k)}"


class DesignEngine:
    def __init__(self, settings: ExperimentationSettings) -> None:
        self._s = settings

    # ------------------------------------------------------------------ parsing
    def parse(self, raw: Any) -> DesignSpec:
        if isinstance(raw, Mapping) and raw.get("type") in _UNSUPPORTED_NAMES:
            raise UnsupportedDesignError("Design is not implemented and validated; it is not approximated", context={"design": str(raw.get("type"))})
        data = fields(raw, ["type"], ["arms", "allocation_ratio", "cluster_unit", "blocking_variable", "factors", "generators", "replicates"], "design")
        kind = one_of(data["type"], self._s.designs.supported, "design.type")
        if kind == "factorial":
            return self._factorial(data)
        arms = tuple(text(a, "design.arms", 96) for a in sequence(data.get("arms", ["control", "treatment"]), 2, 2, "design.arms"))
        if len(set(arms)) != 2:
            raise InvalidProtocolError("Arm names must be distinct (comparator first, treatment second)")
        ratio = tuple(integer(r, 1, 100, "design.allocation_ratio") for r in sequence(data.get("allocation_ratio", [1, 1]), 2, 2, "design.allocation_ratio"))
        if kind in ("paired", "blocked") and ratio != (1, 1):
            raise InvalidProtocolError("Paired and blocked designs use equal allocation", context={"design": kind})
        if kind == "cluster" and not data.get("cluster_unit"):
            raise InvalidProtocolError("A cluster design must name its cluster unit")
        if kind == "blocked" and not data.get("blocking_variable"):
            raise InvalidProtocolError("A blocked design must name its pre-treatment blocking variable")
        return DesignSpec(
            kind=kind, arms=arms, ratio=ratio, cluster_unit=text(data["cluster_unit"], "design.cluster_unit", 96) if data.get("cluster_unit") else None,
            blocking_variable=text(data["blocking_variable"], "design.blocking_variable", 96) if data.get("blocking_variable") else None,
        )

    def _factorial(self, data: Mapping[str, Any]) -> DesignSpec:
        d = self._s.designs
        factor_items = sequence(data.get("factors"), 2, d.max_factors, "design.factors")
        factors: list[tuple[str, tuple[str, str]]] = []
        for item in factor_items:
            f = fields(item, ["name", "levels"], [], "design.factors[]")
            levels = tuple(text(v, "design.factors.levels", 64) for v in sequence(f["levels"], 2, 2, "design.factors.levels"))
            if len(set(levels)) != 2:
                raise InvalidProtocolError("Each factor needs exactly two distinct levels (low, high)")
            factors.append((text(f["name"], "design.factors.name", 64), levels))  # type: ignore[arg-type]
        if len({n for n, _ in factors}) != len(factors):
            raise InvalidProtocolError("Factor names must be unique")
        k = len(factors)
        generators = []
        for g in sequence(data.get("generators", []), 0, k - 1, "design.generators"):
            generators.append(self._generator(text(g, "design.generators", 32), k, len(generators)))
        p = len(generators)
        if len({gen[0] for gen in generators}) != p:
            raise InvalidProtocolError("Each generator must define a different factor")
        base_mask = (1 << (k - p)) - 1
        if any(index < k - p for index, _ in generators) or any(mask & ~base_mask for _, mask in generators):
            raise InvalidProtocolError("Generators must define the last factors from combinations of the first (base) factors")
        replicates = integer(data.get("replicates", d.min_replicates_per_cell), d.min_replicates_per_cell, 1000, "design.replicates")
        spec = FactorialSpec(tuple(factors), tuple(generators), replicates)
        if spec.cells > d.max_factorial_cells:
            raise InvalidProtocolError("Factorial design exceeds the configured cell limit", context={"cells": spec.cells})
        cell_labels = tuple("|".join(f"{factors[i][0]}={factors[i][1][1 if v > 0 else 0]}" for i, v in enumerate(row)) for row in self.coded_matrix(spec))
        notes = [f"resolution {self.resolution(spec)}"] if p else ["full factorial"]
        return DesignSpec("factorial", cell_labels, tuple(1 for _ in cell_labels), factorial=spec, notes=tuple(notes))

    @staticmethod
    def _generator(raw: str, k: int, ordinal: int) -> tuple[int, int]:
        left, sep, right = raw.replace(" ", "").partition("=")
        if sep != "=" or len(left) != 1 or not right or not (left + right).isalpha() or not (left + right).isupper():
            raise InvalidProtocolError("A generator has the form 'D=ABC'", context={"ordinal": ordinal})
        index = ord(left) - ord("A")
        if index >= k or any(ord(ch) - ord("A") >= k for ch in right) or len(set(right)) != len(right):
            raise InvalidProtocolError("Generator refers to an unknown factor letter", context={"ordinal": ordinal})
        mask = 0
        for ch in right:
            mask |= 1 << (ord(ch) - ord("A"))
        return index, mask

    # ------------------------------------------------------------------ factorial algebra
    @staticmethod
    def coded_matrix(spec: FactorialSpec) -> np.ndarray:
        """Coded (+1/-1) design matrix, one row per cell, columns in factor order."""
        base = spec.k - spec.p
        rows = []
        for combo in itertools.product((-1, 1), repeat=base):
            # standard order: the first factor varies fastest
            rows.append(combo[::-1])
        matrix = np.zeros((len(rows), spec.k), dtype=int)
        for r, combo in enumerate(rows):
            for i in range(base):
                matrix[r, i] = combo[i]
            for index, mask in spec.generators:
                value = 1
                for i in range(base):
                    if mask >> i & 1:
                        value *= combo[i]
                matrix[r, index] = value
        return matrix

    @staticmethod
    def defining_relation(spec: FactorialSpec) -> list[int]:
        """All non-identity words of the defining contrast subgroup (bitmasks)."""
        words = [(1 << index) | mask for index, mask in spec.generators]
        group = {0}
        for w in words:
            group |= {g ^ w for g in group}
        return sorted(group - {0})

    def resolution(self, spec: FactorialSpec) -> int | None:
        words = self.defining_relation(spec)
        return min(bin(w).count("1") for w in words) if words else None

    def aliasing(self, spec: FactorialSpec) -> dict[str, Any]:
        """Alias sets for main effects and two-factor interactions, and which effects are clearly estimable."""
        words = self.defining_relation(spec)
        names = {i: spec.factors[i][0] for i in range(spec.k)}

        def label(mask: int) -> str:
            return ":".join(names[i] for i in range(spec.k) if mask >> i & 1)

        effects = [1 << i for i in range(spec.k)] + [(1 << i) | (1 << j) for i, j in itertools.combinations(range(spec.k), 2)]
        report: list[dict[str, Any]] = []
        clear_main, clear_two = True, True
        for e in effects:
            aliases = sorted({e ^ w for w in words if bin(e ^ w).count("1") <= 2 and (e ^ w) not in (0, e)})
            report.append({"effect": label(e), "aliased_with": [label(a) for a in aliases]})
            order = bin(e).count("1")
            if aliases:
                if order == 1:
                    clear_main = False
                else:
                    clear_two = False
        res = self.resolution(spec)
        return {
            "resolution": res, "defining_relation": [_word(w, spec.k) for w in words], "alias_sets": report,
            "main_effects_clear_of_main_and_two_factor": all(not [a for a in r["aliased_with"]] for r in report[: spec.k]) if words else True,
            "two_factor_interactions_estimable": clear_two and clear_main,
        }

    # ------------------------------------------------------------------ allocation
    @staticmethod
    def target_counts(ratio: Sequence[int], total: int) -> list[int]:
        """Largest-remainder apportionment of ``total`` units to the allocation ratio (sums exactly to ``total``)."""
        weight = sum(ratio)
        exact = [total * r / weight for r in ratio]
        counts = [int(x) for x in exact]
        order = sorted(range(len(ratio)), key=lambda i: (-(exact[i] - counts[i]), i))
        for i in order[: total - sum(counts)]:
            counts[i] += 1
        return counts

    def diagnostics(self, spec: DesignSpec, n_units: int) -> dict[str, Any]:
        """Design diagnostics for ``n_units`` experimental units (clusters for a cluster design)."""
        n = integer(n_units, 2, self._s.protocol.max_units, "n_units")
        notes = list(spec.notes)
        out: dict[str, Any] = {"design": spec.kind, "n_units": n, "arms": list(spec.arms)}
        if spec.kind == "factorial" and spec.factorial:
            f = spec.factorial
            runs = f.cells * f.replicates
            out.update(cells=f.cells, replicates=f.replicates, total_runs=runs, error_degrees_of_freedom=f.cells * (f.replicates - 1),
                       aliasing=self.aliasing(f), balanced=True, orthogonal=True)
            if n != runs:
                notes.append("n_units differs from cells x replicates; factorial assignment requires equal replication")
        else:
            counts = self.target_counts(spec.ratio, n)
            out.update(planned_counts=dict(zip(spec.arms, counts)), balanced=len(set(spec.ratio)) == 1 and max(counts) - min(counts) <= 1)
            if min(counts) < self._s.methods.min_units_per_arm:
                notes.append("fewer than the minimum number of units per arm: no variance estimate is possible")
            if spec.kind == "paired":
                notes.append("paired: both conditions per unit; analysis is on within-unit differences; carry-over must be excluded by design")
            if spec.kind == "cluster":
                notes.append("cluster: clusters are the independent replicates; the effective sample size is the number of clusters")
        out["notes"] = notes
        return out


__all__ = ["DesignEngine", "DesignSpec", "FactorialSpec"]
