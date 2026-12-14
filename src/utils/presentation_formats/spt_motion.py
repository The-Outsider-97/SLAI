"""The recipe behind a motion path: its points, the way it runs between them, and how the object turns.

A path is stored as ordinary animation tracks (see `spt_paths`). When it uses more than a straight line at one even
easing, those tracks are *sampled* from this recipe, which is kept next to them so the path can be edited again. Sampling
means every player, preview and export runs it with the evaluator it already has.
"""
from __future__ import annotations

from bisect import bisect_left
from math import atan2, cos, degrees, hypot, pi, sin, sqrt
from .spt_interpolation import checked_curve, cubic_time

from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite

MAX_POINTS = 50
SHORTEST, LONGEST = 0.05, 600.0
SHAPES = ("straight", "curve", "smooth", "quadratic", "cubic", "circle", "ellipse", "freehand")
ORIENTS = ("keep", "follow", "set")
# What the track itself can ease with; the others are sampled into the keyframes.
PLAIN_EASINGS = ("linear", "ease-in", "ease-out", "ease-in-out", "back-out", "back-in", "bounce-out", "elastic-out")
LEG_EASINGS = PLAIN_EASINGS + ("sine","quadratic","cubic","quartic","quintic","exponential","circular","step","custom")
_BACK = 1.70158


def ease(name: str, u: float, curve=None) -> float:
    if name == "custom": return cubic_time(u, curve)
    if name == "step": return float(u >= 1)
    if name == "sine": return (1-cos(pi*u))/2
    if name in ("quadratic","cubic","quartic","quintic"):
        return u**(2+("quadratic","cubic","quartic","quintic").index(name))
    if name == "exponential": return 2**(10*(u-1)) if u else 0
    if name == "circular": return 1-sqrt(max(0,1-u*u))
    if name == "linear": return u
    if name == "ease-in": return u * u
    if name == "ease-out": return 1 - (1 - u) ** 2
    if name == "ease-in-out": return 2 * u * u if u < .5 else 1 - ((-2 * u + 2) ** 2) / 2
    if name == "back-out": return 1 + (_BACK + 1) * (u - 1) ** 3 + _BACK * (u - 1) ** 2
    if name == "back-in": return (_BACK + 1) * u ** 3 - _BACK * u ** 2
    if name == "elastic-out":
        return u if u in (0, 1) else 2 ** (-10 * u) * sin((10 * u - 0.75) * (2 * pi / 3)) + 1
    if name == "bounce-out":
        n, d = 7.5625, 2.75
        if u < 1 / d: return n * u * u
        if u < 2 / d: u -= 1.5 / d; return n * u * u + .75
        if u < 2.5 / d: u -= 2.25 / d; return n * u * u + .9375
        u -= 2.625 / d
        return n * u * u + .984375
    raise ValidationError("unsupported easing for a path")


def validate_motion(spec) -> dict:
    """The recipe in its full, checked form."""
    if not isinstance(spec, dict) or set(spec) - {"points", "shape", "orient", "face", "back", "repeat", "constant", "reverse"}:
        raise ValidationError("invalid motion path options")
    points = spec.get("points")
    if not isinstance(points, list) or not 0 < len(points) <= MAX_POINTS:
        raise ValidationError(f"a motion path has 1 to {MAX_POINTS} points after its start")
    clean = []
    for point in points:
        if not isinstance(point, dict) or not {"x", "y", "duration"} <= set(point) or set(point) - {"x", "y", "duration", "easing", "wait", "turn", "handles", "curve", "sharp"}:
            raise ValidationError("a path point has x, y and duration, and may have easing, wait, turn, handles, curve and sharp")
        easing = point.get("easing", "ease-in-out")
        if easing not in LEG_EASINGS: raise ValidationError("unsupported easing for a path")
        item = {"x": finite(point["x"], "path x", minimum=-1e6, maximum=1e6),
                "y": finite(point["y"], "path y", minimum=-1e6, maximum=1e6),
                "duration": finite(point["duration"], "seconds to a point", minimum=SHORTEST, maximum=LONGEST),
                "easing": easing, "wait": finite(point.get("wait", 0), "seconds to wait", minimum=0, maximum=LONGEST)}
        if point.get("turn") is not None:
            item["turn"] = finite(point["turn"], "turn at a point", minimum=-36000, maximum=36000)
        if "handles" in point:
            handles = point["handles"]
            if not isinstance(handles, list) or len(handles) != 4:
                raise ValidationError("A path segment needs two handle pairs.")
            item["handles"] = [finite(p, "control point",minimum=-1e6,maximum=1e6) for p in handles]
        if "sharp" in point:
            if type(point["sharp"]) is not bool: raise ValidationError("Sharp corner must be a boolean.")
            item["sharp"] = point["sharp"]
        if easing == "custom": item["curve"] = checked_curve(point.get("curve"))
        clean.append(item)
    shape, orient = spec.get("shape", "straight"), spec.get("orient", "keep")
    if shape not in SHAPES or orient not in ORIENTS: raise ValidationError("unsupported path shape or turning")
    repeat = spec.get("repeat", 1)
    if type(repeat) is not int or not 1 <= repeat <= 1000: raise ValidationError("a path repeats 1 to 1000 times")
    back = spec.get("back", False)
    if type(back) is not bool: raise ValidationError("back and forth is on or off")
    for key in ("constant","reverse"):
        if type(spec.get(key,False)) is not bool: raise ValidationError("Path switches must be boolean.")
    return {**{k:True for k in ("constant","reverse") if spec.get(k)}, "points": clean, "shape": shape, "orient": orient,
            "face": finite(spec.get("face", 0), "which way the object faces", minimum=-360, maximum=360),
            "back": back, "repeat": repeat}


def is_plain(spec) -> bool:
    """Straight legs at one easing the track itself can do, nothing else: stored as one keyframe per point, as always."""
    easings = {p["easing"] for p in spec["points"]}
    return (not spec.get("reverse") and not spec.get("constant") and spec["shape"] == "straight" and spec["orient"] == "keep" and not spec["back"]
            and not any(p["wait"] for p in spec["points"]) and len(easings) == 1 and easings <= set(PLAIN_EASINGS))


def _route(shape, nodes, i, t, points=None):
    """Where the route is, and which way it points, at `t` along its leg `i` (t may lie outside 0..1 for overshoots)."""
    last = len(nodes) - 1
    p1, p2 = nodes[i], nodes[i + 1]
    if shape == "straight":
        return (p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t), (p2[0] - p1[0], p2[1] - p1[1])
    p0, p3 = nodes[max(i - 1, 0)], nodes[min(i + 2, last)]
    if shape not in ("curve", "straight"):
        delta = (p2[0]-p1[0], p2[1]-p1[1])
        if shape in ("circle", "ellipse"):
            # Each waypoint is the opposite end of the diameter. Two legs close the orbit.
            aspect = .55 if shape=="ellipse" else 1
            u, v = (1-cos(pi*t))/2, sin(pi*t)*aspect/2
            du, dv = pi*sin(pi*t)/2, pi*cos(pi*t)*aspect/2
            x, y = delta
            return (p1[0]+x*u-y*v,p1[1]+y*u+x*v),(x*du-y*dv,y*du+x*dv)
        if shape in ("smooth","freehand"):
            # Centripetal knot spacing, converted to two cubic handles.
            def distance(a,b): return max(1e-6, sqrt(hypot(a[0]-b[0],a[1]-b[1])))
            a,b,c = distance(p0,p1),distance(p1,p2),distance(p2,p3)
            def tangent(x,y,z,l,r): return b*((y-x)/l-(z-x)/(l+r)+(z-y)/r)/3
            q = [p1[k]+tangent(p0[k],p1[k],p2[k],a,b) for k in (0,1)]
            r = [p2[k]-tangent(p1[k],p2[k],p3[k],b,c) for k in (0,1)]
            if i and points[i-1].get("sharp"): q=p1
            if points[i].get("sharp"): r=p2
        else:
            x,y = delta
            q,r = (p1[0]+x/3-y/4,p1[1]+y/3+x/4),(p1[0]+2*x/3-y/4,p1[1]+2*y/3+x/4)
            if "handles" in points[i]:
                q,r = points[i]["handles"][:2], points[i]["handles"][2:]
            if shape == "quadratic":
                q,r = [p1[k]+2*(q[k]-p1[k])/3 for k in (0,1)], [p2[k]+2*(q[k]-p2[k])/3 for k in (0,1)]
        m=1-t
        return ([m**3*p1[k]+3*m*m*t*q[k]+3*m*t*t*r[k]+t**3*p2[k] for k in (0,1)],
                [3*m*m*(q[k]-p1[k])+6*m*t*(r[k]-q[k])+3*t*t*(p2[k]-r[k]) for k in (0,1)])
    at, slope = [], []
    for axis in (0, 1):
        a, b, c, d = p0[axis], p1[axis], p2[axis], p3[axis]
        at.append(0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t ** 3))
        slope.append(0.5 * ((-a + c) + 2 * t * (2 * a - 5 * b + 4 * c - d) + 3 * t * t * (-a + 3 * b - 3 * c + d)))
    return (at[0], at[1]), (slope[0], slope[1])


def route_point(spec, leg, t):
    """The point `t` along leg `leg` of the path, for drawing it; the same maths the keyframes are sampled with."""
    nodes = [(0.0, 0.0)] + [(p["x"], p["y"]) for p in spec["points"]]
    return _route(spec["shape"], nodes, leg, t, spec["points"])[0]


def _wrap(angle: float) -> float:
    return (angle + 180) % 360 - 180


def _legs(spec):
    """Every leg in the order it is travelled: (leg, travelled backwards, seconds, easing, seconds to wait on arrival)."""
    points = spec["points"]
    legs = [(i, False, p["duration"], p["easing"], p["wait"]) for i, p in enumerate(points)]
    if spec["back"]:
        legs += [(i, True, points[i]["duration"], points[i]["easing"], 0.0) for i in range(len(points) - 1, -1, -1)]
    if spec.get("reverse"):
        legs = [(i,not back,seconds,easing,wait) for i,back,seconds,easing,wait in reversed(legs)]
    return legs


def sample(spec, canvas):
    """`x`, `y` and `turn` as lists of `(offset, value)`, and `total`, the seconds one run takes.

    x and y are fractions of the slide; `turn` is degrees and empty when the object keeps its angle."""
    spec = validate_motion(spec)
    shape, orient, face = spec["shape"], spec["orient"], spec["face"]
    nodes = [(0.0, 0.0)] + [(p["x"], p["y"]) for p in spec["points"]]
    angles = [0.0]
    for p in spec["points"]: angles.append(p.get("turn", angles[-1]))   # the angle wanted on arrival at each node
    where = [(0.0, 0.0, 0.0)]    # time, x, y
    if spec.get("reverse") and not spec["back"]:
        where[0] = (0., *nodes[-1])
    moves, holds = [], []         # (start, end, samples, back, leg) and (start, end)
    now = 0.0
    for leg, back, seconds, easing, wait in _legs(spec):
        steps = 1 if shape == "straight" and easing == "linear" else (24 if easing in ("bounce-out", "elastic-out") else 16)
        samples = []
        if shape not in ("straight","curve") or spec.get("constant"): steps = 64
        if easing=="step": steps=1
        lengths = [0.]
        if spec.get("constant"):
            prev = nodes[leg]
            for j in range(1,129):
                pos = _route(shape,nodes,leg,j/128,spec["points"])[0]
                lengths.append(lengths[-1]+hypot(pos[0]-prev[0],pos[1]-prev[1]))
                prev=pos
        if easing=="step":
            where.append((now+seconds-max(.0001,seconds*.0001),*where[-1][1:]))
        for k in range(1, steps + 1):
            u = k / steps
            along = ease(easing, u, spec["points"][leg].get("curve"))
            t = 1-along if back else along
            if len(lengths)>1 and lengths[-1] and 0<t<1:
                wanted=t*lengths[-1]
                j=bisect_left(lengths,wanted,1)
                t=(j-1+(wanted-lengths[j-1])/(lengths[j]-lengths[j-1] or 1))/128
            (x, y), (tx, ty) = _route(shape, nodes, leg, t, spec["points"])
            if back: tx, ty = -tx, -ty
            samples.append((now + seconds * u, x, y, tx, ty, along))
            where.append((now + seconds * u, x, y))
        moves.append((now, now + seconds, samples, back, leg))
        now += seconds
        if wait:
            where.append((now + wait, where[-1][1], where[-1][2]))
            holds.append((now, now + wait))
            now += wait
    total = now

    turn = []
    if orient != "keep":
        turn = [(0.0, 0.0)]
        cur = 0.0
        events = sorted([(m[0], "move", m) for m in moves] + [(h[0], "hold", h) for h in holds], key=lambda e: e[0])
        for _, kind, item in events:
            if kind == "hold":
                turn.append((item[1], turn[-1][1]))
            elif orient == "set":
                _, _, samples, back, leg = item
                first, second = (angles[leg + 1], angles[leg]) if back else (angles[leg], angles[leg + 1])
                turn += [(t, first + (second - first) * along) for t, *_, along in samples]
            elif shape == "straight":
                start, end, samples, back, leg = item
                dx, dy = nodes[leg + 1][0] - nodes[leg][0], nodes[leg + 1][1] - nodes[leg][1]
                if back: dx, dy = -dx, -dy
                goal = cur + _wrap(degrees(atan2(dy, dx)) + face - cur) if dx or dy else cur
                if goal != cur:
                    turn.append((start + min(0.3, 0.4 * (end - start)), goal))   # swings round, then holds the heading
                turn.append((end, goal))
                cur = goal
            else:
                for t, _x, _y, tx, ty, _along in item[2]:
                    if tx or ty: cur += _wrap(degrees(atan2(ty, tx)) + face - cur)
                    turn.append((t, cur * min(1.0, t / 0.3)))

    def offsets(keys, size):
        out, previous = [], -1.0
        for time, *values in keys:
            offset = round(time / total, 9)
            if offset <= previous: continue
            previous = offset
            out.append((offset, *([v / size for v in values] if size else values)))
        out[-1] = (1.0, *out[-1][1:])
        return out

    return {"x": [(o, x) for o, x in offsets([(t, x) for t, x, _ in where], canvas["width"])],
            "y": [(o, y) for o, y in offsets([(t, y) for t, _, y in where], canvas["height"])],
            "turn": offsets(turn, 0) if turn else [], "total": total}
