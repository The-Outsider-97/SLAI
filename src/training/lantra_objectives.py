"""Torch-free training objectives, batching and data hygiene for LANTRA.

``train_lantra.py`` owns the optimisation loop and every tensor. Everything that can be
decided from plain Python lists lives here so it can be unit-tested without PyTorch and so
the trainer stays a thin layer:

* raw-text objectives that actually teach language modelling (continuation, span infill),
  instead of "copy the input" denoising;
* padding and micro-batching;
* an audit that removes templated filler / over-represented replies from dialogue data;
* the checkpoint-selection objective that refuses collapsed models.

Why not plain denoising
-----------------------
With 15% of the *source* tokens corrupted and the *whole* original as target, a decoder can
reach a low loss by attending to the 85% intact source tokens and copying them. That never
requires predicting a token from its left context, so the decoder does not become a language
model and a later dialogue fine-tune starts from a copier. Continuation and span infilling
force the decoder to generate content that is not present in its input.
"""
from __future__ import annotations

import collections
import dataclasses
import math
import random

from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.utils.helpers.response_quality import (
    find_templated_sentences,
    normalize,
    split_sentences,
    strip_templated_sentences,
    words,
)

RAW_OBJECTIVES: Tuple[str, ...] = ("continuation", "span_infill", "denoise")
DEFAULT_OBJECTIVE_MIX = "continuation=0.45,span_infill=0.40,denoise=0.15"


# ---------------------------------------------------------------------------
# Raw-text objectives. All take full id sequences ``[bos, t1..tn, eos]`` and return
# ``(source_ids, target_ids)``, both in the same ``[bos, ..., eos]`` layout.
# ---------------------------------------------------------------------------
def parse_objective_mix(spec: str | Mapping[str, float] = DEFAULT_OBJECTIVE_MIX) -> Dict[str, float]:
    """``"continuation=0.5,span_infill=0.5"`` -> normalised weights. Unknown names are an error."""
    if isinstance(spec, Mapping):
        pairs = {str(k): float(v) for k, v in spec.items()}
    else:
        pairs = {}
        for part in str(spec).split(","):
            if not part.strip():
                continue
            name, _, value = part.partition("=")
            pairs[name.strip()] = float(value) if value.strip() else 1.0
    unknown = sorted(set(pairs) - set(RAW_OBJECTIVES))
    if unknown:
        raise ValueError(f"Unknown raw objective(s) {unknown}; expected {list(RAW_OBJECTIVES)}.")
    if any(v < 0 for v in pairs.values()) or sum(pairs.values()) <= 0:
        raise ValueError("Raw objective weights must be non-negative with a positive sum.")
    total = sum(pairs.values())
    return {name: pairs.get(name, 0.0) / total for name in RAW_OBJECTIVES if pairs.get(name, 0.0) > 0}


def choose_objective(rng: random.Random, mix: Mapping[str, float]) -> str:
    draw, cumulative = rng.random(), 0.0
    for name, weight in mix.items():
        cumulative += weight
        if draw < cumulative:
            return name
    return next(reversed(mix))


def _body(ids: Sequence[int], bos: int, eos: int) -> List[int]:
    values = [int(v) for v in ids]
    if values and values[0] == bos:
        values = values[1:]
    if values and values[-1] == eos:
        values = values[:-1]
    return values


def continuation_pair(
    ids: Sequence[int], *, bos: int, eos: int, rng: random.Random,
    min_context: int = 6, min_target: int = 6,
) -> Optional[Tuple[List[int], List[int]]]:
    """Prefix -> continuation. The decoder must write text that is not in the encoder input."""
    body = _body(ids, bos, eos)
    if len(body) < min_context + min_target:
        return None
    # Bias towards roughly balanced splits so both halves carry information.
    low, high = min_context, len(body) - min_target
    split = max(low, min(high, int(rng.triangular(low, high, (low + high) / 2))))
    return [bos, *body[:split], eos], [bos, *body[split:], eos]


def span_infill_pair(
    ids: Sequence[int], *, bos: int, eos: int, mask_id: int, protected: Iterable[int], rng: random.Random,
    mask_ratio: float = 0.30, mean_span: float = 3.0, min_body: int = 8,
) -> Optional[Tuple[List[int], List[int]]]:
    """Replace spans by one mask id; the target is the removed spans joined by the mask id.

    Without sentinel tokens the mask id doubles as separator, which is unambiguous because
    the masked source never contains two adjacent mask ids.
    """
    body = _body(ids, bos, eos)
    if len(body) < min_body:
        return None
    blocked = set(int(v) for v in protected)
    budget = max(1, int(round(len(body) * mask_ratio)))
    spans: List[Tuple[int, int]] = []
    taken = [False] * len(body)
    attempts = 0
    while budget > 0 and attempts < 40:
        attempts += 1
        length = max(1, min(budget, int(round(rng.expovariate(1.0 / mean_span))) or 1))
        start = rng.randrange(0, len(body) - length + 1)
        window = range(max(0, start - 1), min(len(body), start + length + 1))  # keep spans non-adjacent
        if any(taken[i] for i in window) or any(body[i] in blocked or body[i] == mask_id for i in range(start, start + length)):
            continue
        for i in range(start, start + length):
            taken[i] = True
        spans.append((start, start + length))
        budget -= length
    if not spans:
        return None
    spans.sort()
    source: List[int] = [bos]
    target: List[int] = [bos]
    cursor = 0
    for index, (start, end) in enumerate(spans):
        source.extend(body[cursor:start])
        source.append(mask_id)
        if index:
            target.append(mask_id)
        target.extend(body[start:end])
        cursor = end
    source.extend(body[cursor:])
    source.append(eos)
    target.append(eos)
    return source, target


def denoise_pair(
    ids: Sequence[int], *, corrupt: Callable[[Sequence[int]], List[int]],
) -> Optional[Tuple[List[int], List[int]]]:
    values = [int(v) for v in ids]
    if len(values) < 3:
        return None
    return list(corrupt(values)), values


def build_raw_pair(
    ids: Sequence[int], *, objective: str, bos: int, eos: int, mask_id: int, protected: Iterable[int],
    rng: random.Random, corrupt: Callable[[Sequence[int]], List[int]],
) -> Optional[Tuple[List[int], List[int]]]:
    """Build the pair for ``objective``; fall back to denoising for sequences too short for it."""
    pair: Optional[Tuple[List[int], List[int]]] = None
    if objective == "continuation":
        pair = continuation_pair(ids, bos=bos, eos=eos, rng=rng)
    elif objective == "span_infill":
        pair = span_infill_pair(ids, bos=bos, eos=eos, mask_id=mask_id, protected=protected, rng=rng)
    elif objective != "denoise":
        raise ValueError(f"Unknown raw objective {objective!r}.")
    return pair if pair is not None else denoise_pair(ids, corrupt=corrupt)


# ---------------------------------------------------------------------------
# Padding and micro-batching
# ---------------------------------------------------------------------------
def pad_sequences(sequences: Sequence[Sequence[int]], pad_id: int) -> Tuple[List[List[int]], List[List[bool]]]:
    """Right-pad to the longest sequence. Returns ``(ids, valid)`` where ``valid`` marks real tokens."""
    if not sequences:
        return [], []
    longest = max(len(s) for s in sequences)
    ids = [list(s) + [pad_id] * (longest - len(s)) for s in sequences]
    valid = [[True] * len(s) + [False] * (longest - len(s)) for s in sequences]
    return ids, valid


def teacher_forcing_split(target: Sequence[int]) -> Tuple[List[int], List[int]]:
    """``[bos, a, b, eos]`` -> decoder input ``[bos, a, b]`` and labels ``[a, b, eos]``."""
    if len(target) < 2:
        raise ValueError("A target needs at least BOS and one more token.")
    return list(target[:-1]), list(target[1:])


def micro_batches(
    items: Sequence[Any], *, max_items: int, max_tokens: int = 0, length: Callable[[Any], int] = lambda _: 1,
) -> List[List[Any]]:
    """Consecutive micro-batches capped by item count and (optionally) padded token budget."""
    if max_items < 1:
        raise ValueError("max_items must be >= 1")
    batches: List[List[Any]] = []
    current: List[Any] = []
    longest = 0
    for item in items:
        size = max(1, int(length(item)))
        padded = max(longest, size) * (len(current) + 1)
        if current and (len(current) >= max_items or (max_tokens and padded > max_tokens)):
            batches.append(current)
            current, longest = [], 0
        current.append(item)
        longest = max(longest, size)
    if current:
        batches.append(current)
    return batches


def length_sorted(items: Sequence[Any], key: Callable[[Any], int]) -> List[Any]:
    """Stable sort by length so evaluation batches waste little padding."""
    return sorted(items, key=key)


# ---------------------------------------------------------------------------
# Dialogue data hygiene
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class DialogueAudit:
    examined: int
    templated_sentences: Tuple[Dict[str, Any], ...]
    stripped_examples: int
    dropped_examples: int
    capped_duplicates: int
    top_replies: Tuple[Tuple[str, int], ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "examined": self.examined,
            "templated_sentences": list(self.templated_sentences),
            "stripped_examples": self.stripped_examples,
            "dropped_examples": self.dropped_examples,
            "capped_duplicates": self.capped_duplicates,
            "top_replies": [{"reply": r, "count": c} for r, c in self.top_replies],
        }


def audit_dialogue_examples(
    examples: Sequence[Any], *, duplicate_cap: int = 12, min_target_words: int = 1,
    templated: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[Any], DialogueAudit, Mapping[str, Any]]:
    """Remove statistically detected filler and cap identical replies in dialogue examples.

    ``examples`` need ``.task``, ``.target`` and be ``dataclasses.replace``-able. Non-dialogue
    examples pass through untouched. Returns ``(kept, audit, templated_findings)`` where the
    findings can be reused to penalise the same filler at generation time.
    """
    dialogue = [e for e in examples if getattr(e, "task", None) == "dialogue" and getattr(e, "target", None)]
    findings = dict(templated) if templated is not None else find_templated_sentences(e.target for e in dialogue)
    banned = set(findings)
    seen: collections.Counter[str] = collections.Counter()
    kept: List[Any] = []
    stripped = dropped = capped = 0
    for example in examples:
        if getattr(example, "task", None) != "dialogue" or not getattr(example, "target", None):
            kept.append(example)
            continue
        target = example.target
        cleaned = strip_templated_sentences(target, banned) if banned else target
        if cleaned != target:
            stripped += 1
            target = cleaned
        if len(words(target)) < min_target_words:
            dropped += 1
            continue
        key = normalize(target)
        seen[key] += 1
        if duplicate_cap > 0 and seen[key] > duplicate_cap:
            capped += 1
            continue
        kept.append(dataclasses.replace(example, target=target) if target != example.target else example)
    top = tuple((k, c) for k, c in seen.most_common(5))
    audit = DialogueAudit(
        examined=len(dialogue),
        templated_sentences=tuple(f.to_dict() for f in findings.values()) if findings else (),
        stripped_examples=stripped,
        dropped_examples=dropped,
        capped_duplicates=capped,
        top_replies=top,
    )
    return kept, audit, findings


# ---------------------------------------------------------------------------
# Checkpoint selection
# ---------------------------------------------------------------------------
def selection_objective(
    validation_loss: float, health_penalty: Optional[float], *, weight: float = 0.5,
) -> float:
    """Lower is better. A model that scores well on teacher-forced loss but emits one canned
    answer, loops or stays silent must not win checkpoint selection."""
    if not math.isfinite(validation_loss):
        raise ValueError("validation_loss must be finite")
    if health_penalty is None:
        return float(validation_loss)
    return float(validation_loss) + float(weight) * max(0.0, min(1.0, float(health_penalty)))


def is_healthy(health: Optional[Mapping[str, Any]], *, max_penalty: float = 0.25) -> bool:
    return health is None or float(health.get("penalty", 0.0)) <= max_penalty


__all__ = [
    "DEFAULT_OBJECTIVE_MIX", "DialogueAudit", "RAW_OBJECTIVES", "audit_dialogue_examples", "build_raw_pair",
    "choose_objective", "continuation_pair", "denoise_pair", "is_healthy", "length_sorted", "micro_batches",
    "pad_sequences", "parse_objective_mix", "selection_objective", "span_infill_pair", "teacher_forcing_split",
]
