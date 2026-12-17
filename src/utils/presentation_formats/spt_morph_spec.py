"""Native morph fields and reference maintenance. No generated outlines are saved."""

from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite, require_id

MODES = {
    "mode": ("auto", "guided", "manual"),
    "geometry": ("linear", "smooth", "preserve"),
    "text": ("whole", "word", "character", "custom"),
    "direction": ("shortest", "cw", "ccw", "direct"),
    "space": ("rgb", "oklab"),
    "fidelity": (24, 48, 96),
}
ROUTE = {"links", "exclude", "automatic", "easing", "unmatched", "enter", "exit"}
COMMON = set(MODES) | {"pivot", "path", "anchors", "poses", "signature"}
LIMIT = 64


def _check(test, message):
    if not test:
        raise ValidationError(message)


def _values(row, bounds):
    _check(isinstance(row, list) and len(row) == len(bounds), "Invalid morph coordinate count.")
    for value, (low, high) in zip(row, bounds):
        finite(value, "morph coordinate", minimum=low, maximum=high)


def validate_options(spec, *, route=False, pair=False):
    keys = ROUTE if route else set() if pair else {"to", "show_before", "keep_after"}
    _check(isinstance(spec, dict) and not set(spec) - COMMON - keys, "Invalid morph fields.")
    for key, choices in MODES.items():
        if key in spec:
            _check(spec[key] in choices and type(spec[key]) is type(choices[0]), f"Invalid morph {key}.")
    for flag in ("show_before", "keep_after", "automatic"):
        _check(type(spec.get(flag, False)) is bool, "Invalid morph switch.")
    if "signature" in spec:
        sig = spec["signature"]
        _check(
            isinstance(sig, list)
            and len(sig) == 2
            and all(isinstance(s, str) and len(s) == 32 and set(s) <= set("0123456789abcdef") for s in sig),
            "Expected two outline signatures.",
        )
    if "pivot" in spec:
        _values(spec["pivot"], [(-2, 2)] * 2)
    if "path" in spec:
        _check(
            isinstance(spec["path"], list) and len(spec["path"]) in (2, 4), "Use one or two offset handles."
        )
        _values(spec["path"], [(-100000, 100000)] * len(spec["path"]))
    left, right, seen = {}, {}, set()
    for key in ("anchors", "poses"):
        rows = spec.get(key, [])
        _check(isinstance(rows, list) and len(rows) <= LIMIT, "At most 64 morph controls per list.")
        for row in rows:
            # contour indices and arc fractions, or contour, arc, time, local offsets
            if key == "anchors":
                _values(row, [(0, 95)] * 2 + [(0, 1)] * 2)
                a, b, x, y = row
                _check(
                    type(a) is type(b) is int and left.setdefault(a, b) == b and right.setdefault(b, a) == a,
                    "Each contour must have a unique partner.",
                )
                _check((a, x) not in seen and (b, y, 1) not in seen, "Duplicate correspondence point.")
                seen.update(((a, x), (b, y, 1)))
            else:
                _values(row, [(0, 95), (0, 1), (0.001, 0.999), (-2, 2), (-2, 2)])
                _check(type(row[0]) is int and tuple(row[:3]) not in seen, "Duplicate or invalid pose.")
                seen.add(tuple(row[:3]))
    if pair:
        return
    if not route:
        require_id(spec.get("to"), "morph destination")
        return
    _check(
        spec.get("easing", "linear") in ("linear", "ease-in", "ease-out", "ease", "ease-in-out"),
        "Invalid transition easing.",
    )
    for key in ("enter", "exit", "unmatched"):
        _check(spec.get(key, "fade") in ("fade", "cut", "hold", "slide", "zoom"), "Invalid unmatched effect.")
    links, excluded = spec.get("links", []), spec.get("exclude", [])
    _check(
        isinstance(links, list) and len(links) <= 256 and isinstance(excluded, list) and len(excluded) <= 512,
        "Too many morph links or exclusions.",
    )
    for eid in excluded:
        require_id(eid, "excluded object")
    sources = set()
    for link in links:
        _check(isinstance(link, dict) and not set(link) - {"from", "to", "options"}, "Invalid object link.")
        a, b = [require_id(link.get(k), "linked object") for k in ("from", "to")]
        _check(a != b and a not in sources and not {a, b}.intersection(excluded), "Conflicting morph links.")
        sources.add(a)
        validate_options(link.get("options", {}), pair=True)


def validate_chains(tracks):
    edges = [t for t in tracks if t["property"] == "morph"]
    _check(len(edges) <= LIMIT, "A slide supports at most 64 morph tracks.")
    starts, ends = set(), set()
    for t in edges:
        a, b = t["target_id"], t["morph"]["to"]
        _check(
            a != b and a not in starts and b not in ends and b not in starts,
            "Order morphs from source to destination. Each object can have one incoming and one outgoing morph.",
        )
        starts.add(a)
        ends.add(b)


def validate_owners(slides, owners, elements):
    def drawable(eid):
        return eid in owners and elements[eid]["kind"] != "group"

    for slide in slides:
        for track in slide["timeline"]["tracks"]:
            if "morph" in track:
                _check(
                    drawable(track["target_id"]) and drawable(track["morph"]["to"]),
                    "Morph group members individually.",
                )
        spec = slide["transition"].get("morph", {})
        targets = set()
        for link in spec.get("links", []):
            a, b = link["from"], link["to"]
            key = owners.get(a), b
            _check(
                drawable(a) and drawable(b) and owners[a] != slide["id"] == owners[b] and key not in targets,
                "Each route requires unique objects on the actual source and destination slides.",
            )
            targets.add(key)
        _check(all(drawable(i) for i in spec.get("exclude", [])), "Missing excluded object.")


def remap_transition(slide, elements, mapping=None, removed=()):
    spec = slide["transition"].get("morph")
    if not spec:
        return
    mapping = mapping or {}
    if "links" in spec:
        spec["links"] = [
            {**link, "to": mapping.get(link["to"], link["to"])}
            for link in spec["links"]
            if link["from"] in elements and link["from"] not in removed and link["to"] not in removed
        ]
    if "exclude" in spec:
        spec["exclude"] = [
            mapping.get(i, i) for i in spec["exclude"] if (i in mapping or i in elements) and i not in removed
        ]
