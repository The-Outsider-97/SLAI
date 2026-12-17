"""As-of data handling: what was actually known at a cutoff, on a regular grid, with its quality.

Every record carries the time it was observed and the time it became available.  A forecast (and each
backtest origin) sees only the latest revision of each observation that was available by its decision
time.  Gaps are filled, when configured, by carrying the previous value forward, which uses only the
past; filled points are flagged and are never scored as outcomes.  Nothing here acquires external data.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .prediction_types import (SERIES_SCHEMA, Abstention, AbstentionReason, PredictionSettings, Target,
                               TargetType)
from .utils.prediction_errors import PredictionValidationError
from .utils.prediction_helpers import boolean, digest, fields, identifier, iso, number, one_of, sequence, timestamp


@dataclass(frozen=True)
class Record:
    observed_at: float
    available_at: float
    value: Any  # float, category string, tuple of floats, or None when missing


@dataclass(frozen=True)
class Series:
    """A regular, as-of view of one series.  ``values`` is float (n,) or (n, d), or codes for categories."""

    times: np.ndarray
    values: np.ndarray
    imputed: np.ndarray
    first_available: np.ndarray
    step: float
    warnings: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.times)

    @property
    def origin(self) -> float:
        return float(self.times[-1])


def parse_records(raw: Any, target: Target, settings: PredictionSettings, *, width: int = 1) -> tuple[tuple[Record, ...], bool]:
    """``[{observed_at, value, available_at?}]`` or ``[[observed_at, value, available_at?]]`` records.

    Returns the records and whether any availability time had to be assumed equal to the observation time.
    """
    items = sequence(raw, "data.observations", settings.limits["max_history"], 1)
    skew = settings.time["max_clock_skew_seconds"]
    records, assumed = [], False
    for item in items:
        if isinstance(item, Mapping):
            entry = fields(item, ("observed_at", "value"), ("available_at",), name="observation")
            observed_raw, value, available_raw = entry["observed_at"], entry["value"], entry.get("available_at")
        else:
            row = sequence(item, "observation", 3, 2)
            observed_raw, value, available_raw = row[0], row[1], row[2] if len(row) == 3 else None
        observed = timestamp(observed_raw, "observed_at")
        if available_raw is None:
            available, assumed = observed, True
        else:
            available = timestamp(available_raw, "available_at")
            if available < observed - skew:
                raise PredictionValidationError("An observation cannot be available before it happens", context={"field": "available_at"})
        if value is not None:
            if target.type is TargetType.CATEGORICAL:
                value = one_of(value, target.categories, "observation.value")
            elif width > 1 or target.type is TargetType.STATE:
                value = tuple(float(x) if x is not None else math.nan
                              for x in [None if v is None else number(v, "observation.value")
                                        for v in sequence(value, "observation.value", width, width)])
            else:
                value = number(value, "observation.value")
        records.append(Record(observed, available, value))
    return tuple(records), assumed


def records_digest(records: Sequence[Record]) -> str:
    rows = sorted(([r.observed_at, r.available_at, _plain(r.value)] for r in records), key=lambda r: (r[0], r[1]))
    return digest({"schema": SERIES_SCHEMA, "rows": rows})


def _plain(value: Any) -> Any:
    if isinstance(value, tuple):
        return [None if math.isnan(v) else v for v in value]
    return value


def vintage(records: Sequence[Record], cutoff: float, skew: float) -> list[tuple[float, float, Any]]:
    """Latest revision of every observation available at ``cutoff``: ``(observed_at, first_available, value)``."""
    latest: dict[float, Record] = {}
    first: dict[float, float] = {}
    for record in records:
        if record.available_at > cutoff or record.observed_at > cutoff + skew:
            continue
        key = record.observed_at
        current = latest.get(key)
        if current is not None and record.available_at == current.available_at and record.value != current.value:
            raise PredictionValidationError("Two different values share an observation and availability time", context={"field": "data.observations"})
        if current is None or record.available_at > current.available_at:
            latest[key] = record
        first[key] = min(first.get(key, record.available_at), record.available_at)
    return [(key, first[key], latest[key].value) for key in sorted(latest)]


def regularise(rows: list[tuple[float, float, Any]], step: float, settings: PredictionSettings,
               target: Target, *, width: int = 1) -> tuple[Series | None, Abstention | None]:
    """Place a vintage on the declared step grid and apply the missing-data policy."""
    rows = list(rows)
    while rows and rows[0][2] is None:
        rows.pop(0)
    while rows and rows[-1][2] is None:
        rows.pop()
    if not rows:
        return None, Abstention(AbstentionReason.INSUFFICIENT_HISTORY, "no observations were available at the cutoff")
    start = rows[0][0]
    tolerance = settings.time["regular_tolerance"] * step
    slots: dict[int, tuple[float, float, Any]] = {}
    for row in rows:
        position = (row[0] - start) / step
        index = int(round(position))
        if abs(position - index) * step > tolerance or index in slots:
            raise PredictionValidationError("Observation timestamps do not fall on the declared step", context={"field": "data.observations"})
        slots[index] = row
    size = max(slots) + 1
    if size > settings.limits["max_history"]:
        raise PredictionValidationError("The series spans more steps than the history limit", context={"field": "data.observations"})

    categorical = target.type is TargetType.CATEGORICAL
    codes = {name: i for i, name in enumerate(target.categories)}
    matrixed = width > 1 or target.type is TargetType.STATE
    values = np.full((size, width), np.nan) if matrixed else np.full(size, np.nan)
    times = start + step * np.arange(size)
    available = np.zeros(size)
    present = np.zeros(size, dtype=bool)
    for index, (observed, first_available, value) in slots.items():
        available[index], times[index] = first_available, observed
        if value is not None:
            values[index] = codes[value] if categorical else value
            present[index] = True

    complete = present & (np.isfinite(values).all(axis=1) if matrixed else True)
    missing = int(size - complete.sum())
    warnings: list[str] = []
    if missing and not categorical and target.type is not TargetType.STATE:
        gaps = np.diff(np.flatnonzero(np.r_[True, complete, True])) - 1
        if settings.data["missing_policy"] == "reject":
            return None, Abstention(AbstentionReason.MISSING_DATA, f"{missing} missing steps and the policy is reject")
        if missing / size > settings.data["max_missing_fraction"] or int(gaps.max()) > settings.data["max_missing_gap"]:
            return None, Abstention(AbstentionReason.MISSING_DATA, f"{missing} of {size} steps are missing, beyond the configured limits")
        for index in np.flatnonzero(~complete):
            values[index], available[index] = values[index - 1], available[index - 1]
        warnings.append(f"{missing} missing steps were filled from the previous value")
    elif missing:
        warnings.append(f"{missing} steps have missing values")
    return Series(times, values, ~complete, np.maximum.accumulate(available), step, tuple(warnings)), None


def staleness(series: Series, as_of: float, settings: PredictionSettings) -> Abstention | None:
    age = as_of - series.origin
    limit = settings.time["max_staleness_steps"] * series.step
    if age > limit + settings.time["max_clock_skew_seconds"]:
        return Abstention(AbstentionReason.STALE_DATA, f"the latest observation is {age / series.step:.1f} steps old")
    return None


def is_prefix_stable(records: Sequence[Record], series: Series, skew: float) -> bool:
    """True when what was known at every origin is exactly the prefix of the final series.

    That holds when nothing was revised and each value became available before the next was observed;
    only then may a backtest use an incremental one-pass computation.
    """
    if len({r.observed_at for r in records}) != len(records):
        return False
    return bool(np.all(series.first_available[:-1] < series.times[1:] - skew))


def state_observations(raw: Any, settings: PredictionSettings, width: int, step: float, as_of: float) -> tuple[np.ndarray, np.ndarray, list[str], Abstention | None]:
    """Vector observations for state-space models: (values with NaN for missing channels, times)."""
    target = Target("state", TargetType.STATE, "state")
    records, assumed = parse_records(raw, target, settings, width=width)
    rows = vintage(records, as_of, settings.time["max_clock_skew_seconds"])
    series, abstention = regularise(rows, step, settings, target, width=width)
    warnings = ["availability times were assumed equal to observation times"] if assumed else []
    if series is None:
        return np.empty((0, width)), np.empty(0), warnings, abstention
    return series.values, series.times, warnings + list(series.warnings), staleness(series, as_of, settings)


@dataclass(frozen=True)
class EventData:
    durations: np.ndarray
    observed: np.ndarray  # True: the event happened; False: right-censored
    digest: str
    names: tuple[str, ...] = ()
    covariates: np.ndarray | None = None  # (records, names) when every record carries them


def parse_events(raw: Any, settings: PredictionSettings, as_of: float) -> EventData:
    """``[{duration, event_observed, available_at?, covariates?}]`` records known by ``as_of``."""
    items = sequence(raw, "data.events", settings.limits["max_history"], 1)
    durations, observed, rows, values = [], [], [], []
    names: tuple[str, ...] | None = None
    for item in items:
        entry = fields(item, ("duration", "event_observed"), ("available_at", "covariates"), name="event")
        duration = number(entry["duration"], "duration", 0.0)
        happened = boolean(entry["event_observed"], "event_observed")
        available = None if entry.get("available_at") is None else timestamp(entry["available_at"], "available_at")
        found, row = parse_covariates(entry.get("covariates"), settings)
        if names is None:
            names = found
        elif found != names:
            raise PredictionValidationError("Every record needs the same covariates", context={"field": "data.events.covariates"})
        if available is not None and available > as_of:
            continue
        durations.append(duration)
        observed.append(happened)
        values.append(row)
        rows.append([duration, happened, available, row] if row else [duration, happened, available])
    rows.sort(key=lambda r: (r[0], r[1], r[3:]))
    covariates = np.asarray(values, dtype=float).reshape(len(values), len(names)) if names else None
    return EventData(np.asarray(durations, dtype=float), np.asarray(observed, dtype=bool),
                     digest({"schema": "slai.prediction.events.v1", "rows": rows}), names or (), covariates)


def parse_covariates(raw: Any, settings: PredictionSettings) -> tuple[tuple[str, ...], list[float]]:
    """A mapping of named numbers, returned in name order."""
    if raw is None:
        return (), []
    if not isinstance(raw, Mapping) or not 1 <= len(raw) <= settings.models["max_covariates"]:
        raise PredictionValidationError("Covariates must be a small mapping of named numbers", context={"field": "covariates"})
    names = tuple(sorted(identifier(name, "covariates.name") for name in raw))
    return names, [number(raw[name], "covariates.value", -1e12, 1e12) for name in names]


def quality_summary(series: Series, as_of: float) -> dict[str, Any]:
    return {"points": len(series), "imputed": int(series.imputed.sum()), "first": iso(float(series.times[0])),
            "last": iso(series.origin), "age_steps": round(max(0.0, as_of - series.origin) / series.step, 3)}


__all__ = [
    "EventData", "Record", "Series", "is_prefix_stable", "parse_covariates", "parse_events", "parse_records",
    "quality_summary", "records_digest", "regularise", "staleness", "state_observations", "vintage",
]
