"""Bounded local geometry for object morphs. Complex values are (x, y) in the unit box."""

from bisect import bisect_right
from cmath import phase, rect
from itertools import accumulate, pairwise
from math import pi


class Incompatible(ValueError):
    """Use a labelled fallback instead of inventing an outline."""


def flatten(points, controls, tolerance, depth=0):
    """Adaptive de Casteljau subdivision, preserving the original segment endpoints."""
    if len(points) >= 512:
        raise Incompatible("Curve exceeds the 512 point contour budget.")
    a, b = points[-1], controls[-1]
    if (
        depth >= 7
        or max(abs(c - (a + (b - a) * i / len(controls))) for i, c in enumerate(controls, 1)) <= tolerance
    ):
        points.append(b)
        return
    row, left, right = [a, *controls], [], []
    while len(row) > 1:
        row = [(p + q) / 2 for p, q in pairwise(row)]
        left.append(row[0])
        right.append(row[-1])
    flatten(points, left, tolerance, depth + 1)
    flatten(points, [*right[-2::-1], b], tolerance, depth + 1)


def area(ps):
    return sum((p.conjugate() * q).imag for p, q in zip(ps, ps[1:] + ps[:1])) / 2


def contains(ps, p):
    x, y = p.real, p.imag
    return (
        sum(
            (a.imag > y) != (b.imag > y) and x < a.real + (b.real - a.real) * (y - a.imag) / (b.imag - a.imag)
            for a, b in zip(ps, ps[1:] + ps[:1])
        )
        % 2
    )


class Outline:
    def __init__(self, points, closed=True, *, ids=None, word=0, glyph=0, seam=False):
        points = list(points)
        if closed and len(points) > 2 and abs(points[0] - points[-1]) < 1e-8:
            points.pop()
        if len(points) > 512 or any(not abs(p) <= 32 for p in points):
            raise Incompatible("Contour outside point or coordinate budget.")
        self.closed, self.word, self.glyph = closed, word, glyph
        self.size = abs(area(points)) if closed else 0
        if len(points) < 2 or (closed and not seam and self.size < 1e-12):
            raise Incompatible("Degenerate contour.")
        self.center = sum(points) / len(points)
        self.points = points + [points[0]] if closed else points
        lengths = list(accumulate((abs(q - p) for p, q in pairwise(self.points)), initial=0))
        if lengths[-1] < 1e-8:
            raise Incompatible("Zero-length contour.")
        self.stops = [x / lengths[-1] for x in lengths]
        self.ids = {k: self.stops[i] for k, i in (ids or {}).items() if i < len(self.stops)}
        self.hole = False

    def at(self, t):
        if self.closed:
            t %= 1
        else:
            t = min(1, max(t, 0))
        i = min(len(self.points) - 2, bisect_right(self.stops, t) - 1)
        p, q = self.points[i : i + 2]
        return p + (q - p) * (t - self.stops[i]) / max(1e-12, self.stops[i + 1] - self.stops[i])


def vector(g, n):
    points, ids = [], {}
    for vertex in g["vertices"]:
        p = complex(vertex["x"], vertex["y"])
        if "cx" in vertex:
            controls = [complex(vertex["cx"], vertex["cy"])]
            if "dx" in vertex:
                controls.append(complex(vertex["dx"], vertex["dy"]))
            flatten(points, [*controls, p], 1 / n**1.65)
        else:
            points.append(p)
        ids[vertex["id"]] = len(points) - 1
    return Outline(points, g["closed"], ids=ids)


def outlines(c, n):
    payload = c["payload"]
    kind = c["kind"]
    if kind == "text":
        from .spt_glyphs import glyphs

        result = glyphs(c, n)
    elif kind in ("shape", "sdrw"):
        g = c.get("geometry") or payload.get("geometry")
        if kind == "sdrw" and not g:
            g = payload.get("view", {}).get("outline")
        if g:
            extra = payload.get("contours", []) if kind == "shape" else []
            result = [vector(g, n), *(vector(item, n) for item in extra)]
        elif kind == "sdrw":
            raise Incompatible("Drawing has no single supported vector outline.")
        elif payload.get("shape") == "ellipse":
            result = [Outline([0.5 + 0.5j + rect(0.5, 2 * pi * i / n - pi / 2) for i in range(n)])]
        elif payload.get("shape") == "triangle":
            result = [Outline([0.5, 1 + 1j, 1j])]
        else:
            radius = float(c["style"].get("corner_radius", 0))
            if radius > 0:
                x, y = [min(0.5, radius / c["bounds"][k]) for k in ("width", "height")]
                pts = []
                for i, center in enumerate(
                    (complex(1 - x, y), complex(1 - x, 1 - y), complex(x, 1 - y), complex(x, y))
                ):
                    for j in range(n // 4 + 1):
                        z = rect(1, (i - 1) * pi / 2 + 2 * pi * j / n)
                        pts.append(center + complex(x * z.real, y * z.imag))
                result = [Outline(pts)]
            else:
                result = [Outline([0j, 1, 1 + 1j, 1j])]
    else:
        raise Incompatible("This media type has no editable outline.")
    if not result or len(result) > 96 or sum(len(o.points) for o in result) > 4096:
        raise Incompatible("Use 1–96 contours with up to 4096 sampled points.")
    for o in result:
        if o.closed:
            o.hole = bool(
                sum(
                    contains(p.points, o.points[0])
                    for p in result
                    if p.closed and p.size > o.size and p.glyph == o.glyph
                )
                % 2
            )
    return result


def _alignment(a, b, sign, preserve):
    # Compare sampled positions and tangent directions in normalized local space.
    if not (a.closed and b.closed):
        rev = abs(a.at(0) - b.at(1)) + abs(a.at(1) - b.at(0)) < abs(a.at(0) - b.at(0)) + abs(
            a.at(1) - b.at(1)
        )
        return (1, -1) if rev else (0, 1)
    n = 24
    x = [a.at(i / n) - a.center for i in range(n)]
    y = [b.at(sign * i / n) - b.center for i in range(n)]

    def score(k):
        cost = sum(abs(p - y[(i + k) % n]) ** 2 for i, p in enumerate(x))
        if preserve:
            cost += sum(abs(p - x[i - 1] - y[(i + k) % n] + y[(i + k - 1) % n]) ** 2 for i, p in enumerate(x))
        return cost

    return sign * min(range(n), key=score) / n, sign


def _cuts(a, b, guides, preserve):
    closed = a.closed and b.closed
    sign = -1 if closed and area(a.points) * area(b.points) < 0 else 1
    if not guides and a.ids and a.ids.keys() == b.ids.keys() and a.closed == b.closed:
        guides = [(u, b.ids[k]) for k, u in a.ids.items()]
    if not guides:
        start, sign = _alignment(a, b, sign, preserve)
        return [(0, start), (1, start + sign)]
    guides = sorted(guides)
    if not closed:
        guides = sorted(set([(0, 0), *guides, (1, 1)]))
    else:
        u, v = guides[0]
        guides = [(x, v + sign * ((sign * (y - v)) % 1)) for x, y in guides] + [(u + 1, v + sign)]
    if any(x2 <= x or (y2 - y) * sign <= 1e-9 for (x, y), (x2, y2) in pairwise(guides)):
        raise Incompatible("Correspondences conflict with contour order. Reassign anchors.")
    return guides


def align(a, b, guides, preserve, poses):
    """Union of arc breakpoints per anchor interval retains every original corner on both sides."""
    grid = _cuts(a, b, guides, preserve)
    result = []
    for (x, y), (u, v) in pairwise(grid):
        steps = {0.0, 1.0}
        for start, end, stops in ((x, u, a.stops + [p[1] for p in poses]), (y, v, b.stops)):
            for offset in range(-2, 3):
                for f in stops:
                    t = (f + offset - start) / (end - start)
                    if 1e-8 < t < 1 - 1e-8:
                        steps.add(round(t, 10))
        for t in sorted(steps)[:-1]:
            s = x + t * (u - x)
            result.append((s % 1 if a.closed else s, a.at(s), b.at(y + t * (v - y))))
    if not (a.closed and b.closed):
        x, y = grid[-1]
        result.append((1.0, a.at(x), b.at(y)))
    return result


def _safe(points, closed):
    """Sweep by x for proper non-adjacent segment crossings. Limit adversarial comparisons."""
    if closed and abs(area(points)) < 1e-14:
        return False
    edges = list(pairwise(points + points[:1] if closed else points))
    active, remaining = [], 32768
    for i, (a, b) in sorted(enumerate(edges), key=lambda e: min(e[1][0].real, e[1][1].real)):
        left = min(a.real, b.real)
        active = [item for item in active if item[0] >= left]
        remaining -= len(active)
        if remaining < 0:
            return False
        for _, j, c, d in active:
            if abs(i - j) == 1 or (closed and abs(i - j) == len(edges) - 1):
                continue
            if ((b - a).conjugate() * (c - a)).imag * ((b - a).conjugate() * (d - a)).imag < -1e-19 and (
                ((d - c).conjugate() * (a - c)).imag * ((d - c).conjugate() * (b - c)).imag < -1e-19
            ):
                return False
        active.append((max(a.real, b.real), i, a, b))
    return True


def _preserve(points, t, closed):
    # Interpolate edge length and angle, distribute closure error, restore the moving centroid.
    path = points + points[:1] if closed else points
    out = [0j]
    for (_, a, b), (_, x, y) in pairwise(path):
        start, end = x - a, y - b
        if min(abs(start), abs(end)) < 1e-9:
            return [a + (b - a) * t for _, a, b in points]
        out.append(out[-1] + rect(abs(start) * (1 - t) + abs(end) * t, phase(start) + phase(end / start) * t))
    if closed:
        out = [p - out[-1] * i / len(points) for i, p in enumerate(out[:-1])]
    delta = (sum(a + (b - a) * t for _, a, b in points) - sum(out)) / len(points)
    return [p + delta for p in out]


def intermediate(pair, u, mode):
    points, closed, poses, group, appearing = pair
    t = min(1.0, max(0.0, u * 1.35 - group * 0.35)) if group is not None else u
    if mode == "smooth":
        t = t * t * (3 - 2 * t)
    if appearing and (t == 0 and appearing > 0 or t == 1 and appearing < 0):
        return []
    out = (
        _preserve(points, t, closed)
        if mode == "preserve" and not appearing and not poses
        else [a + (b - a) * t for _, a, b in points]
    )
    for arc, keys in poses:
        i = max(0, bisect_right(keys, t, key=lambda k: k[0]) - 1)
        if i + 1 == len(keys):
            continue
        (x, p), (y, q) = keys[i : i + 2]
        v = (t - x) / (y - x)
        if mode == "smooth":
            v = v * v * (3 - 2 * v)
        delta = p + (q - p) * v
        for j, (s, _, _) in enumerate(points):
            d = abs(s - arc)
            if closed:
                d = min(d, 1 - d)
            out[j] += delta * max(0.0, 1 - 6 * d) ** 2
    if 0 < t < 1 and (not appearing or poses) and not _safe(out, closed):
        raise Incompatible("Intermediate outline intersects itself or collapses.")
    return out


def plan(left, right, options):
    mode, text = options.get("mode", "auto"), options.get("text", "whole")
    anchors, poses = {}, {}
    if mode != "auto" or text == "custom":
        for i, j, x, y in options.get("anchors", []):
            if i >= len(left) or j >= len(right) or left[i].hole != right[j].hole:
                raise Incompatible("Contour mapping is stale or pairs a hole with an exterior.")
            anchors.setdefault((i, j), []).append((x, y))
    if mode == "manual":
        for i, arc, time, x, y in options.get("poses", []):
            if i >= len(left):
                raise Incompatible("Pose refers to a removed source contour.")
            keys = poses.setdefault(i, {}).setdefault(arc, [(0, 0j), (1, 0j)])
            keys.append((time, complex(x, y)))
    matches = list(anchors)
    used = {j for _, j in matches}
    taken = {i for i, _ in matches}

    def group(o):
        return o.glyph if text == "character" else o.word if text == "word" else 0

    count = max(map(group, left + right))

    def distance(item):
        i, j = item
        a, b = left[i], right[j]
        return (
            abs(group(a) - group(b)),
            a.closed != b.closed,
            abs(a.center - b.center) + abs(a.size**0.5 - b.size**0.5),
            i,
            j,
        )

    choices = ((i, j) for i, a in enumerate(left) for j, b in enumerate(right) if a.hole == b.hole)
    for i, j in sorted(choices, key=distance):
        if i not in taken and j not in used:
            matches.append((i, j))
            used.add(j)
            taken.add(i)
    matches.extend((i, None) for i in range(len(left)) if i not in taken)
    matches.extend((None, j) for j in range(len(right)) if j not in used)
    output, total = [], 0
    attempts = 12  # shared across all contours of a pair
    method = options.get("geometry", "linear")
    for i, j in matches:
        keys = [(arc, sorted(values)) for arc, values in poses.get(i, {}).items()]
        if i is None or j is None:
            o = right[j] if i is None else left[i]
            pts = [(s, o.center, p) if i is None else (s, p, o.center) for s, p in zip(o.stops, o.points)]
            closed, delta, k = o.closed, 1 if i is None else -1, group(o)
            if closed:
                pts.pop()
        else:
            a, b = left[i], right[j]
            guides = anchors.get((i, j))
            if a.closed != b.closed:
                # A cut along the open path has two banks. Retrace the line instead of
                # dragging its endpoints across a loop to meet at an arbitrary vertex.
                def bank(o):
                    if o.closed:
                        return o
                    return Outline(o.points + o.points[-2:0:-1], word=o.word, glyph=o.glyph, seam=True)

                if guides:
                    guides = [(x if a.closed else x / 2, y if b.closed else y / 2) for x, y in guides]
                a, b = bank(a), bank(b)
            closed, delta, k = a.closed and b.closed, 0, max(group(a), group(b))
            controls = [p for p in options.get("poses", []) if mode == "manual" and p[0] == i]
            pts = align(a, b, guides, method == "preserve", controls)
            # If the closest phase folds, search nearby phases before giving up. Respect
            # authored anchors and shared IDs. Check in local time even for staggered glyphs.
            shifts = iter((1, -1, 2, -2, 3, -3))
            samples = [v / 24 for v in range(1, 24)] + [p[2] for p in controls]
            while True:
                try:
                    for time in samples:
                        intermediate((pts, closed, keys, None, 0), time, method)
                    break
                except Incompatible:
                    shift = next(shifts, None)
                    if (
                        not closed
                        or guides
                        or keys
                        or not attempts
                        or shift is None
                        or a.ids
                        and a.ids.keys() == b.ids.keys()
                    ):
                        raise
                    attempts -= 1
                    start, _ = _alignment(
                        a, b, -1 if area(a.points) * area(b.points) < 0 else 1, method == "preserve"
                    )
                    pts = align(a, b, [(0.0, (start + shift / 24) % 1)], method == "preserve", [])
        total += len(pts)
        if total > 8192:
            raise Incompatible("Matched geometry exceeds 8192 points.")
        output.append((pts, closed, keys, k / count if count else None, delta))
    return output
