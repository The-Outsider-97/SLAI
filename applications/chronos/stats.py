"""Statistics for matched Chronos experiments.

Games in a Chronos batch are *clustered*: the two games of a pair share board, seed and opponent and differ only in which side the SLAI player takes, and a
comparison of two policies reuses the same pairs. Games are therefore not independent Bernoulli trials and a Wilson-style interval over them does not have its
advertised coverage. Everything here works on **cluster scores** (the mean score of the games of one cluster, win = 1, draw = 1/2, loss = 0) and, for a
comparison, on the **paired difference per cluster**. The interval is a Student-t interval over clusters (n - 1 degrees of freedom); with fewer than
``MIN_CLUSTERS`` clusters nothing is classified. Empirical coverage of this interval on Chronos data has not been measured: it is a standard small-sample
interval, not a guarantee.
"""
from __future__ import annotations

import math
import random
import statistics
from typing import Any, Iterable, Mapping, Sequence

MIN_CLUSTERS = 8                            # fewer matched clusters than this are never classified as gain or degradation
SCORE = {"win": 1.0, "draw": 0.5, "loss": 0.0}
# two-sided 95% Student-t critical values, df = 1..30; larger df use the normal value (error below 2%)
_T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def t_critical(df: int) -> float:
    if df < 1:
        raise ValueError("a t interval needs at least two clusters")
    return _T95[df - 1] if df <= len(_T95) else 1.96


def game_score(record: Mapping[str, Any]) -> float:
    try:
        return SCORE[record["result"]]
    except KeyError as exc:
        raise ValueError(f"a game record has no usable result: {record.get('result')!r}") from exc


def cluster_key(record: Mapping[str, Any]) -> Any:
    """The cluster of a game. A batch game belongs to its pair (games 2k and 2k+1 share board, seed and opponent); a benchmark game, which has no game number,
    to its (board size, opponent, seed): all sides and variants of one seed stay together."""
    if "game" in record:
        return int(record["game"]) // 2
    return f"{record.get('size')}/{record.get('opponent')}/{record.get('seed')}"


def cluster_scores(records: Iterable[Mapping[str, Any]]) -> dict[Any, float]:
    groups: dict[Any, list[float]] = {}
    for r in records:
        groups.setdefault(cluster_key(r), []).append(game_score(r))
    return {k: statistics.fmean(v) for k, v in sorted(groups.items(), key=lambda kv: (isinstance(kv[0], str), kv[0]))}


def t_interval(values: Sequence[float]) -> dict[str, Any]:
    """Mean and 95% t interval of ``values`` (one per cluster). With one cluster the interval is undefined (None)."""
    n = len(values)
    if n == 0:
        return {"clusters": 0, "mean": None, "sd": None, "se": None, "interval": None}
    mean = statistics.fmean(values)
    if n == 1:
        return {"clusters": 1, "mean": mean, "sd": None, "se": None, "interval": None}
    sd = statistics.stdev(values)
    se = sd / math.sqrt(n)
    half = t_critical(n - 1) * se
    return {"clusters": n, "mean": mean, "sd": sd, "se": se, "interval": [mean - half, mean + half]}


def score_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score of one batch with an interval over clusters (not over games)."""
    scores = cluster_scores(records)
    out = t_interval(list(scores.values()))
    out["unit"] = "pair (the two games that share board, seed and opponent)"
    out["method"] = "Student t over cluster scores"
    out["games"] = len(records)
    return out


def paired_difference(baseline: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Candidate minus baseline score per matched cluster. Raises when the two batches do not cover the same clusters (missing/unequal groups are refused,
    not silently dropped)."""
    a, b = cluster_scores(baseline), cluster_scores(candidate)
    if set(a) != set(b):
        raise ValueError(f"matched clusters differ: only in baseline {sorted(set(a) - set(b), key=str)[:6]}, only in candidate {sorted(set(b) - set(a), key=str)[:6]}")
    diffs = [b[k] - a[k] for k in a]
    out = t_interval(diffs)
    out.update({"method": "paired Student t over matched clusters", "perCluster": diffs, "minClusters": MIN_CLUSTERS})
    iv = out["interval"]
    if out["clusters"] < MIN_CLUSTERS or iv is None:
        out["status"] = "inconclusive"
        out["reason"] = f"{out['clusters']} matched clusters; at least {MIN_CLUSTERS} are needed before any gain or degradation is reported"
    elif iv[0] > 0:
        out["status"], out["reason"] = "gain", "the paired interval lies above zero"
    elif iv[1] < 0:
        out["status"], out["reason"] = "degradation", "the paired interval lies below zero"
    else:
        out["status"], out["reason"] = "inconclusive", "the paired interval contains zero"
    return out


def bootstrap_interval(values: Sequence[float], seed: int, *, resamples: int = 5000) -> list[float]:
    """Percentile bootstrap of the mean over clusters (used by the archived search benchmark; kept identical so its archived numbers stay reproducible)."""
    rng = random.Random(seed)
    samples = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(resamples))
    return [samples[int(resamples * 0.025)], samples[int(resamples * 0.975) - 1]]


def required_clusters(sd: float, margin: float, *, power: float = 0.80, limit: int = 100_000) -> int:
    """Matched clusters (pairs) a paired comparison needs so that a true score difference of ``margin`` would be reported with probability about ``power`` by
    :func:`paired_difference` (two-sided 95% t interval; ``sd`` is the standard deviation of the per-cluster differences). It is a planning approximation
    (n - 1 degrees of freedom, a normal power term) for choosing a sample size *before* running the evaluation; it does not replace the interval afterwards.
    ``sd`` should come from a pilot of paired batches (``paired_difference(...)['sd']``), never from a guess about the policy under test. Never fewer than
    ``MIN_CLUSTERS``; raises when no n up to ``limit`` is enough."""
    if not (isinstance(sd, (int, float)) and math.isfinite(sd) and sd > 0) or not (isinstance(margin, (int, float)) and math.isfinite(margin) and margin > 0):
        raise ValueError("sd and margin must be positive, finite numbers")
    if not 0.5 <= power < 1.0:
        raise ValueError("power must be in [0.5, 1)")
    z = statistics.NormalDist().inv_cdf(power)
    for n in range(MIN_CLUSTERS, limit + 1):
        if (t_critical(n - 1) + z) * sd / math.sqrt(n) <= margin:
            return n
    raise ValueError(f"more than {limit} clusters would be needed for a margin of {margin} with sd {sd}")


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Plan the number of matched pairs for a paired Chronos evaluation (games = 2 x pairs).")
    parser.add_argument("--sd", type=float, required=True, help="standard deviation of the per-pair score differences, measured on a pilot of paired batches")
    parser.add_argument("--margin", type=float, required=True, help="the smallest true score difference worth detecting (score is win 1, draw 0.5, loss 0)")
    parser.add_argument("--power", type=float, default=0.80)
    args = parser.parse_args(argv)
    try:
        n = required_clusters(args.sd, args.margin, power=args.power)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    print(f"pairs: {n}  games: {2 * n}  (sd {args.sd}, margin {args.margin}, power {args.power})")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

