"""Resolve actual navigation routes. Uncertain suggestions never move objects until confirmed."""

from collections import Counter
from math import hypot

from .spt_animations import _ease
from .spt_interpolation import mix_color
from .spt_morph import _color, evaluate_pair, faded
from .spt_morph_spec import COMMON, LIMIT
from hashlib import sha256
from .utils.spt_helpers import canonical_json


def _identity(c):
    p = c["payload"]
    if p.get("asset_id"):
        return p["asset_id"]
    if c["kind"] in ("shape", "sdrw") and p.get("geometry"):
        return sha256(
            canonical_json([p["geometry"], p.get("contours", []) if c["kind"] == "shape" else []])
        ).digest()
    return None


def _features(c):
    p, box = c["payload"], c["bounds"]
    text = (
        "".join(r["text"] for para in p.get("paragraphs", []) for r in para["runs"])
        if c["kind"] in ("text", "shape")
        else ""
    )
    return (
        c["kind"],
        c.get("name", "").casefold(),
        p.get("shape"),
        text.strip()[:1024],
        box["x"] + box["width"] / 2,
        box["y"] + box["height"] / 2,
        box["width"],
        box["height"],
    )


def _score(a, b, d):
    distance = hypot(a[4] - b[4], a[5] - b[5]) / d
    size = hypot(a[6] - b[6], a[7] - b[7]) / d
    return round(
        0.24 * (a[0] == b[0])
        + 0.14 * bool(a[1] and a[1] == b[1])
        + 0.18 * bool(a[2] and a[2] == b[2])
        + 0.42 * bool(a[3] and a[3] == b[3])
        + 0.25 * max(0, 1 - 2 * distance)
        + 0.12 * max(0, 1 - 5 * size),
        6,
    )


def correspond(source, dest, spec):
    excluded = set(spec.get("exclude", []))
    a, b = [{c["id"]: c for c in scene["commands"] if c["id"] not in excluded and not c.get("superimposed")} for scene in (source, dest)]
    pairs, uncertain = [], []

    def accept(x, y, why, options=None):
        if len(pairs) < LIMIT and x in a and y in b:
            pairs.append({"from": x, "to": y, "by": why, "options": options or {}})
            del a[x], b[y]

    for link in spec.get("links", []):
        accept(link["from"], link["to"], "link", link.get("options"))
    if spec.get("automatic", True):
        for key, label in ((lambda c: c.get("lineage", c["id"]), "lineage"), (_identity, "identity")):
            left, right = [{i: key(c) for i, c in group.items()} for group in (a, b)]
            counts = Counter(left.values()), Counter(right.values())
            targets = {v: i for i, v in right.items()}
            for i, v in sorted(left.items()):
                if v and counts[0][v] == counts[1][v] == 1:
                    accept(i, targets[v], label)
        if len(a) * len(b) <= 16384 and a and b and len(pairs) < LIMIT:
            d = max(1, hypot(source["canvas"]["width"], source["canvas"]["height"]))
            f, g = [{i: _features(c) for i, c in group.items()} for group in (a, b)]
            ranked = sorted((-_score(p, q, d), x, y) for x, p in f.items() for y, q in g.items())
            best = {}
            for score, x, y in ranked:
                for key in (("source", x), ("destination", y)):
                    values = best.setdefault(key, [])
                    if len(values) < 2:
                        values.append(score)

            def unique(key, score):
                scores = best[key]
                return scores[0] == score and (len(scores) == 1 or scores[1] - score >= 0.08)

            for score, x, y in ranked:
                if x not in a or y not in b or score > -0.45:
                    continue
                if score <= -0.76 and unique(("source", x), score) and unique(("destination", y), score):
                    accept(x, y, "similarity")
                elif len(uncertain) < LIMIT:
                    uncertain.append({"from": x, "to": y, "score": -score})
    return {
        "pairs": pairs,
        "uncertain": [p for p in uncertain if p["from"] in a and p["to"] in b],
        "reason": "" if pairs else "No confirmed match on this route. Using unmatched effects.",
    }


def _unmatched(c, u, enter, spec, width):
    kind = spec.get("enter" if enter else "exit", spec.get("unmatched", "fade"))
    t = u if enter else 1 - u
    if kind == "cut":
        return [c] if (u >= 0.5) == enter else []
    if kind == "hold":
        return [] if enter else [c]
    obj = faded(c, t)
    if kind == "slide":
        obj["bounds"] = {**c["bounds"], "x": c["bounds"]["x"] + (1 - t) * width * (1 if enter else -1)}
    if kind == "zoom":
        obj["transform"] = {
            **c["transform"],
            **{k: c["transform"][k] * (0.7 + 0.3 * t) for k in ("scale_x", "scale_y")},
        }
    return [obj]


def morph_scene(source, dest, spec, progress, matches=None):
    layers = [c for c in dest["commands"] if c.get("superimposed")]
    if progress <= 0:
        return {**source, "commands": [c for c in source["commands"] if not c.get("superimposed")] + layers}
    if progress >= 1:
        return dest
    u = _ease(progress, spec.get("easing", "linear"))
    matches = matches or correspond(source, dest, spec)
    a, b = [{c["id"]: c for c in scene["commands"] if not c.get("superimposed")} for scene in (source, dest)]
    common = {k: v for k, v in spec.items() if k in COMMON}
    commands = []
    for pair in matches["pairs"]:
        x, y = pair["from"], pair["to"]
        if x in a and y in b:
            commands.extend(evaluate_pair(a.pop(x), b.pop(y), u, {**common, **pair["options"]}))
    for enter, rest in enumerate((a, b)):
        for c in rest.values():
            commands.extend(_unmatched(c, u, enter, spec, dest["canvas"]["width"]))
    commands.sort(key=lambda c: c["z_index"])
    colors = [_color(scene["background"].get("fill"), "#ffffff") for scene in (source, dest)]
    return {
        **dest,
        "commands": commands + layers,
        "background": {"fill": mix_color(*colors, u, spec.get("space", "oklab"))},
        "morph_route": matches,
    }
