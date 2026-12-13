"""Margin lines: deck-wide editing aids, in points from each edge of the slide. They are never shown in a show or export."""
from __future__ import annotations

from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite

SIDES = ("top", "right", "bottom", "left")
ACROSS = (("left", "right", "width"), ("top", "bottom", "height"))


def validate_margins(value, canvas):
    if not isinstance(value, dict) or set(value) != {*SIDES, "visible"} or type(value["visible"]) is not bool:
        raise ValidationError("margins have top, right, bottom, left and visible")
    clean = {side: finite(value[side], f"{side} margin", minimum=0) for side in SIDES}
    for start, end, size in ACROSS:
        if clean[start] + clean[end] >= canvas[size]:
            raise ValidationError(f"the {start} and {end} margins leave no room on the slide")
    return {**clean, "visible": value["visible"]}


def fit_margins(value, canvas):
    """After the slide is made smaller, margins that no longer fit shrink in proportion."""
    fitted = dict(value)
    for start, end, size in ACROSS:
        total = fitted[start] + fitted[end]
        if total >= canvas[size]:
            share = canvas[size] * 0.8 / total
            fitted[start] = round(fitted[start] * share, 3)
            fitted[end] = round(fitted[end] * share, 3)
    return fitted
