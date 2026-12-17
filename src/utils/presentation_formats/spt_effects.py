"""Named object effects. Each is a few ordinary animation tracks, so playback needs nothing special to run them."""
from __future__ import annotations

from math import cos, pi, sin

from .spt_animations import EASINGS
from .utils.spt_errors import ValidationError
from .utils.spt_helpers import new_id

ENTRANCE, EMPHASIS, EXIT = "entrance", "emphasis", "exit"


def _line(prop, start, end, easing="ease-out"):
    return prop, [(0, start), (1, end)], easing


def _steps(prop, values, easing="linear"):
    last = len(values) - 1
    return prop, [(i / last, v) for i, v in enumerate(values)], easing


def _flash(count):
    return _steps("opacity", [1, 0] * count + [1])


_APPEAR = ("visible", [(0, False), (1, True)], "step")
_DISAPPEAR = ("visible", [(0, True), (1, False)], "step")
_SWING = [sin(i / 4 * pi) for i in range(9)]          # two swings, back to rest
_PULSE = [1 + 0.12 * sin(i / 8 * pi) for i in range(9)]
_BEATS = [1, 1.25, 1, 1.2, 1, 1]
_TADA_ZOOM = [1, 0.9, 0.9, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1]
_TADA_SPIN = [0, -3, -3, 3, -3, 3, -3, 3, -3, 0, 0]
_JELLY = [0, 1, -0.8, 0.6, -0.4, 0.2, 0]

# name: (label, category, tracks). A negative shift is left/up; shifts are fractions of the slide, so 1 is always off it.
EFFECTS = {
    "appear": ("Appear", ENTRANCE, [_APPEAR]),
    "fade-in": ("Fade in", ENTRANCE, [_line("opacity", 0, 1, "linear")]),
    "fly-in-left": ("Fly in from left", ENTRANCE, [_line("shift_x", -1, 0)]),
    "fly-in-right": ("Fly in from right", ENTRANCE, [_line("shift_x", 1, 0)]),
    "fly-in-top": ("Fly in from top", ENTRANCE, [_line("shift_y", -1, 0)]),
    "fly-in-bottom": ("Fly in from bottom", ENTRANCE, [_line("shift_y", 1, 0)]),
    "float-in": ("Float up", ENTRANCE, [_line("opacity", 0, 1), _line("shift_y", 0.08, 0)]),
    "zoom-in": ("Zoom in", ENTRANCE, [_line("zoom", 0, 1), _line("opacity", 0, 1)]),
    "grow-turn": ("Grow and turn", ENTRANCE, [_line("zoom", 0, 1), _line("spin", -180, 0), _line("opacity", 0, 1)]),
    "bounce-in": ("Bounce in", ENTRANCE, [_steps("shift_y", [-0.5, 0, -0.12, 0, -0.03, 0], "ease-in-out"),
                                          _steps("opacity", [0, 1, 1, 1, 1, 1])]),
    "wipe-in-left": ("Wipe in from left", ENTRANCE, [_line("reveal_x", 0, 1, "ease-in-out")]),
    "wipe-in-top": ("Wipe in from top", ENTRANCE, [_line("reveal_y", 0, 1, "ease-in-out")]),
    "type-letters": ("Type letter by letter", ENTRANCE, [_line("typing", 0, 1, "linear")]),
    "type-words": ("Type word by word", ENTRANCE, [_line("typing", 0, 1, "linear")]),
    "type-lines": ("Type line by line", ENTRANCE, [_line("typing", 0, 1, "linear")]),
    "rotate-in": ("Rotate in", ENTRANCE, [_line("spin", -90, 0), _line("opacity", 0, 1, "linear")]),
    "spiral-in": ("Spiral in", ENTRANCE, [_line("zoom", 0, 1), _line("spin", -540, 0), _line("opacity", 0, 1, "linear")]),
    "drop-in": ("Drop in", ENTRANCE, [_line("shift_y", -0.7, 0, "bounce-out"), _line("opacity", 0, 1, "linear")]),
    "spring-in": ("Spring in", ENTRANCE, [_line("zoom", 0, 1, "elastic-out"), _line("opacity", 0, 1, "linear")]),
    "overshoot-in": ("Slide in and settle", ENTRANCE, [_line("shift_x", -1, 0, "back-out")]),
    "pulse": ("Pulse", EMPHASIS, [_steps("zoom", _PULSE)]),
    "grow": ("Grow", EMPHASIS, [_line("zoom", 1, 1.3, "ease-in-out")]),
    "shrink": ("Shrink", EMPHASIS, [_line("zoom", 1, 0.7, "ease-in-out")]),
    "spin": ("Spin", EMPHASIS, [_line("spin", 0, 360, "ease-in-out")]),
    "teeter": ("Teeter", EMPHASIS, [_steps("spin", [8 * v for v in _SWING])]),
    "heartbeat": ("Heartbeat", EMPHASIS, [_steps("zoom", _BEATS, "ease-in-out")]),
    "swing": ("Swing", EMPHASIS, [_steps("spin", [18 * v for v in _SWING], "ease-in-out")]),
    "jelly": ("Jelly", EMPHASIS, [_steps("spin", [14 * v for v in _JELLY], "ease-in-out"),
                                  _steps("zoom", [1 + 0.1 * abs(v) for v in _JELLY], "ease-in-out")]),
    "tada": ("Tada", EMPHASIS, [_steps("zoom", _TADA_ZOOM), _steps("spin", _TADA_SPIN)]),
    "jump": ("Jump", EMPHASIS, [_steps("shift_y", [0, -0.12, 0, -0.05, 0, -0.015, 0], "ease-in-out")]),
    "turn-quarter": ("Turn a quarter", EMPHASIS, [_line("spin", 0, 90, "ease-in-out")]),
    "turn-half": ("Turn half way round", EMPHASIS, [_line("spin", 0, 180, "ease-in-out")]),
    "shake": ("Shake", EMPHASIS, [_steps("shift_x", [0.012 * v for v in _SWING])]),
    "flash": ("Flash", EMPHASIS, [_flash(2)]),
    "dim": ("Dim", EMPHASIS, [_line("opacity", 1, 0.35, "linear")]),
    "color": ("Change fill color", EMPHASIS, [("fill_color", None, "step")]),
    "disappear": ("Disappear", EXIT, [_DISAPPEAR]),
    "fade-out": ("Fade out", EXIT, [_line("opacity", 1, 0, "linear")]),
    "fly-out-left": ("Fly out to left", EXIT, [_line("shift_x", 0, -1, "ease-in")]),
    "fly-out-right": ("Fly out to right", EXIT, [_line("shift_x", 0, 1, "ease-in")]),
    "fly-out-top": ("Fly out to top", EXIT, [_line("shift_y", 0, -1, "ease-in")]),
    "fly-out-bottom": ("Fly out to bottom", EXIT, [_line("shift_y", 0, 1, "ease-in")]),
    "float-out": ("Float down", EXIT, [_line("opacity", 1, 0, "ease-in"), _line("shift_y", 0, 0.08, "ease-in")]),
    "zoom-out": ("Zoom out", EXIT, [_line("zoom", 1, 0, "ease-in"), _line("opacity", 1, 0, "ease-in")]),
    "spin-out": ("Spin out", EXIT, [_line("zoom", 1, 0, "ease-in"), _line("spin", 0, 180, "ease-in"),
                                    _line("opacity", 1, 0, "ease-in")]),
    "spiral-out": ("Spiral out", EXIT, [_line("zoom", 1, 0, "ease-in"), _line("spin", 0, 540, "ease-in"),
                                        _line("opacity", 1, 0, "linear")]),
    "drop-out": ("Drop out", EXIT, [_line("shift_y", 0, 1, "back-in")]),
    "rotate-out": ("Rotate out", EXIT, [_line("spin", 0, 90, "ease-in"), _line("opacity", 1, 0, "linear")]),
    "wipe-out-right": ("Wipe out to right", EXIT, [_line("reveal_x", -1, 0, "ease-in-out")]),
    "erase-letters": ("Erase letter by letter", EXIT, [_line("typing", 1, 0, "linear")]),
    "erase-words": ("Erase word by word", EXIT, [_line("typing", 1, 0, "linear")]),
}
FILL_KINDS = frozenset({"shape"})
# Effects that type or erase the words of a text box, and what they count: letters, words or lines (paragraphs).
TYPING = {"type-letters": "letter", "type-words": "word", "type-lines": "line",
          "erase-letters": "letter", "erase-words": "word"}


def catalog():
    return [{"name": name, "label": label, "category": category, **({"text": True} if name in TYPING else {})}
            for name, (label, category, _) in EFFECTS.items()]


def effect_tracks(name, element, *, trigger="on-click", duration=0.5, delay=0.0, order=0, color=None, easing=None, repeat=1):
    """The tracks that give `element` the effect `name`. The first carries the trigger; the rest start with it.

    `easing` replaces how each smooth movement of the effect eases; steps such as a color change are left as they are."""
    if name not in EFFECTS:
        raise ValidationError("unknown effect")
    if name == "color":
        if element["kind"] not in FILL_KINDS:
            raise ValidationError("only a shape has a fill color to change")
        if not color:
            raise ValidationError("choose the color to change to")
    if name in TYPING and not (element["payload"].get("paragraphs") and element["kind"] in {"text", "shape"}):
        raise ValidationError("typing needs a text box or a shape with text")
    override = easing
    if override is not None and override not in EASINGS:
        raise ValidationError("unsupported easing")
    tracks = []
    for i, (prop, frames, easing) in enumerate(EFFECTS[name][2]):
        if frames is None:  # a fill color: from the object's own color to the chosen one
            frames = [(0, color), (1, color)]
        tracks.append({"id": new_id(), "target_id": element["id"], "property": prop, "effect": name,
                       "easing": easing, "duration": duration, "delay": delay if i == 0 else 0.0,
                       "trigger": trigger if i == 0 else "with-previous", "order": order + i,
                       "fill": "forwards" if prop == "fill_color" else "both",
                       "keyframes": [{"offset": offset, "value": value} for offset, value in frames]})
        if name in TYPING:
            tracks[-1].update(unit=TYPING[name], cursor=TYPING[name] != "line")
        if override and easing != "step":
            tracks[-1]["easing"] = override
        if repeat != 1:
            tracks[-1]["repeat"] = repeat
    return tracks
