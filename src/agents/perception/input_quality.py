"""What is noticeably wrong with an input that can still be encoded: a black picture, silence, an empty text, clocks apart.

An encoder returns a vector for any numbers.  These notes let the caller see that there was little or nothing to perceive.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import torch

from .perception_contracts import Modality
from .utils.perception_errors import ModalityInputError
from .utils.perception_helpers import canonicalize_payload_aliases

_TENSOR_KEYS = {Modality.VISION: "pixel_values", Modality.AUDIO: "audio_values"}
SMALLEST_IMAGE_SIDE = 32
CLIPPED_LEVEL, CLIPPED_SHARE = 0.999, 0.01


def input_quality(modality: Modality | str, payload: Any) -> list[str]:
    """Notes about ``payload``, one per problem and batch item; an empty list means nothing stood out."""
    active = Modality.parse(modality)
    if active is Modality.TEXT:
        texts = [payload] if isinstance(payload, str) else payload if isinstance(payload, Sequence) else []
        return [f"text {index}: empty" for index, text in enumerate(texts) if isinstance(text, str) and not text.strip()]
    if isinstance(payload, Mapping):
        payload = canonicalize_payload_aliases(active, payload).get(_TENSOR_KEYS[active])
    if not isinstance(payload, torch.Tensor) or payload.numel() == 0:
        return []
    batched = payload.dim() >= (4 if active is Modality.VISION else 2)
    notes = []
    for index, item in enumerate(payload if batched else payload.unsqueeze(0)):
        values = item.detach().float()
        spread = float(values.max() - values.min())
        if active is Modality.VISION:
            if spread == 0.0:
                notes.append(f"vision {index}: one single colour, nothing to see")
            if min(item.shape[-2:]) < SMALLEST_IMAGE_SIDE:
                notes.append(f"vision {index}: only {item.shape[-1]} by {item.shape[-2]} pixels")
        elif spread == 0.0:
            notes.append(f"audio {index}: silent")
        elif float((values.abs() >= CLIPPED_LEVEL).float().mean()) > CLIPPED_SHARE:
            notes.append(f"audio {index}: clipped, recorded too loud")
    return notes


def check_timing(timestamps: Any, present: Sequence[str], maximum: Optional[Any]) -> dict[str, Any]:
    """How far apart (in seconds) the inputs were captured; refused beyond ``maximum``, when that is given."""
    if not isinstance(timestamps, Mapping):
        raise ModalityInputError("timestamps must map each modality to a capture time in seconds.", component="input_quality")
    times = {}
    for name in present:
        value = timestamps.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ModalityInputError(f"timestamps needs a finite time for '{name}'.", component="input_quality")
        times[name] = float(value)
    skew = max(times.values()) - min(times.values())
    if maximum is not None:
        if isinstance(maximum, bool) or not isinstance(maximum, (int, float)) or not maximum >= 0:
            raise ModalityInputError("max_skew_seconds must be a number of at least 0.", component="input_quality")
        if skew > maximum:
            raise ModalityInputError("The inputs were captured too far apart to be combined.", component="input_quality",
                                     details={"skew_seconds": skew, "max_skew_seconds": float(maximum)})
    return {"skew_seconds": skew, "checked_against": None if maximum is None else float(maximum)}


__all__ = ["check_timing", "input_quality"]
