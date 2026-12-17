"""Interpolation primitives shared by the native timeline and motion recipes."""
from functools import lru_cache
from math import copysign
from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite

def cbrt(x):
    """Real cube root; math.cbrt needs Python 3.11 and the project supports 3.10."""
    return copysign(abs(x) ** (1 / 3), x)


COLORS = {"fill_color", "stroke_color", "text_color"}
DISCRETE = {"font_family", "italic", "underline", "strike", "visible"}
RANGES = {"morph": (0, 1), "opacity": (0, 1), "stroke_width": (0, 1000), "font_size": (1, 1000),
          "font_weight": (1, 1000), "line_spacing": (.1, 10), "letter_spacing": (-100, 500),
          "paragraph_spacing": (0, 1000), "scale_x": (.0001, 1000), "scale_y": (.0001, 1000),
          "width": (.0001, 1e7), "height": (.0001, 1e7), "corner_radius": (0, 10000),
          "pivot_x": (-10, 10), "pivot_y": (-10, 10)}
from .spt_paint import RANGES as _PAINT_RANGES      # noqa: E402  fill and stroke opacity, gradient and effect numbers
RANGES.update(_PAINT_RANGES)


def checked_curve(values):
    if not isinstance(values, list) or len(values) != 4:
        raise ValidationError("Cubic easing needs four control coordinates.")
    return [finite(v, "easing coordinate", minimum=-3 if i%2 else 0, maximum=3 if i%2 else 1)
            for i, v in enumerate(values)]


def cubic_time(x, curve):
    def bez(t, a, b):
        return 3*(1-t)**2*t*a + 3*(1-t)*t*t*b + t**3
    if x <= 0 or x >= 1:
        return x
    lo, hi = 0., 1.
    for _ in range(20):
        mid = (lo+hi)/2
        if bez(mid, curve[0], curve[2]) < x:
            lo = mid
        else:
            hi = mid
    return bez((lo+hi)/2, curve[1], curve[3])


def _linear(x):
    return x/12.92 if x <= .04045 else ((x+.055)/1.055)**2.4


def _srgb(x):
    return 12.92*x if x <= .0031308 else 1.055*x**(1/2.4)-.055


@lru_cache(maxsize=512)
def _channels(color, space):
    r, g, b, a = (x/255 for x in bytes.fromhex(color[1:]+("ff" if len(color)==7 else "")))
    if space == "rgb":
        return (r, g, b), a
    # CSS Color 4, D65 sRGB -> linear LMS -> Oklab.
    r, g, b = map(_linear, (r,g,b))
    l = cbrt(.4122214708*r+.5363325363*g+.0514459929*b)
    m = cbrt(.2119034982*r+.6806995451*g+.1073969566*b)
    s = cbrt(.0883024619*r+.2817188376*g+.6299787005*b)
    return (.2104542553*l+.793617785*m-.0040720468*s,
            1.9779984951*l-2.428592205*m+.4505937099*s,
            .0259040371*l+.7827717662*m-.808675766*s), a


def mix_color(left, right, u, space):
    if u <= 0: return left
    if u >= 1: return right
    c, a = _channels(left, space)
    d, b = _channels(right, space)
    alpha = a*(1-u)+b*u
    out = [(x*a*(1-u)+y*b*u)/(alpha or 1) for x,y in zip(c,d)]
    if space == "oklab":
        light, x, y = out
        l = (light+.3963377774*x+.2158037573*y)**3
        m = (light-.1055613458*x-.0638541728*y)**3
        s = (light-.0894841775*x-1.291485548*y)**3
        out = list(map(_srgb, (4.0767416621*l-3.3077115913*m+.2309699292*s,
                               -1.2684380046*l+2.6097574011*m-.3413193965*s,
                               -.0041960863*l-.7034186147*m+1.707614701*s)))
    if len(left)==9 or len(right)==9:
        out.append(alpha)
    return "#"+bytes(round(255*min(1,max(0,c))) for c in out).hex()


def outline_path(g, w, h):
    """Expand normalized native handles to SVG geometry without flattening compatible curves."""
    route = []
    for i, v in enumerate(g["vertices"]):
        op = "M" if not i else "C" if "dx" in v else "Q" if "cx" in v else "L"
        route.append(op + " ".join(str(v[key]*scale) for key, scale in
                     (("cx",w),("cy",h),("dx",w),("dy",h),("x",w),("y",h)) if key in v))
    if g["closed"]:
        route.append("Z")
    return " ".join(route)


def topology(g):
    return (g.get("component"), g["closed"], [(v["id"],sorted(v)) for v in g["vertices"]])


def checked_geometry(g):
    if not isinstance(g, dict) or set(g)-{"closed","component","vertices"} or type(g.get("closed")) is not bool:
        raise ValidationError("Expected a closed flag and ordered vertices.")
    if "component" in g and not isinstance(g["component"], str):
        raise ValidationError("Invalid component reference.")
    vertices = g.get("vertices")
    if not isinstance(vertices, list) or not (3 if g["closed"] else 2) <= len(vertices) <= 64:
        raise ValidationError("Use 2–64 points, at least three for a polygon.")
    seen = set()
    for i, v in enumerate(vertices):
        if not isinstance(v, dict) or set(v) not in ({"id","x","y"}, {"id","x","y","cx","cy"},
                                                     {"id","x","y","cx","cy","dx","dy"}) or (not i and "cx" in v):
            raise ValidationError("Use pairs of control coordinates on a segment ending at a vertex.")
        if not isinstance(v["id"], str) or not 1 <= len(v["id"]) <= 64 or v["id"] in seen:
            raise ValidationError("Each vertex must have a unique stable ID.")
        seen.add(v["id"])
        for k in set(v)-{"id"}:
            finite(v[k], "relative vertex coordinate", minimum=-10, maximum=10)
    if not simple(g):
        raise ValidationError("The outline collapses or intersects itself.")
    return g


def simple(g):
    """Bounded chord test, including subdivisions of quadratic and cubic segments."""
    points = []
    for v in g["vertices"]:
        p = v["x"], v["y"]
        if "cx" in v:
            a = points[-1]
            controls = [a, (v["cx"],v["cy"])]
            if "dx" in v:
                controls.append((v["dx"],v["dy"]))
            controls.append(p)
            for k in range(1,9):
                t = k/9
                row = controls
                while len(row)>1:
                    row = [(x+(r-x)*t, y+(s-y)*t) for (x,y),(r,s) in zip(row,row[1:])]
                points.append(row[0])
        points.append(p)
    if len(points)>160: return False
    if g["closed"]:
        points.append(points[0])
        if abs(sum(x*v-u*y for (x,y),(u,v) in zip(points,points[1:])))<1e-9: return False
    def side(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    edges = list(zip(points,points[1:]))
    for i,(a,b) in enumerate(edges):
        if abs(a[0]-b[0])+abs(a[1]-b[1])<1e-8: return False
        for j in range(i+2,len(edges)):
            if not i and g["closed"] and j==len(edges)-1: continue
            c,d=edges[j]
            if any(max(a[k],b[k])<min(c[k],d[k]) or max(c[k],d[k])<min(a[k],b[k]) for k in (0,1)):
                continue
            if side(a,b,c)*side(a,b,d)<=0 and side(c,d,a)*side(c,d,b)<=0: return False
    return True


def morph(a, b, u):
    return {**a,"vertices":[{"id":p["id"], **{k:p[k]+(q[k]-p[k])*u for k in p if k!="id"}}
                            for p,q in zip(a["vertices"],b["vertices"])]}


def interpolate(track, left, right, u):
    prop = track["property"]
    a,b = left["value"],right["value"]
    bounded = min(1., max(0., u))
    if prop in COLORS: return mix_color(a,b,bounded,track.get("space","rgb"))
    if prop == "paint":
        from .spt_paint import mix
        return mix(a, b, bounded)
    if prop == "geometry":
        result = morph(a,b,bounded)
        return result if simple(result) else a
    if prop in DISCRETE:
        if prop == "font_family" and track.get("crossfade") and a!=b:
            return {"from":a, "to":b, "mix":bounded}
        return a
    change = b-a
    if prop == "rotation":
        mode = track.get("direction","direct")
        if mode == "shortest": change = (change+180)%360-180
        if mode == "cw" and change < 0: change %= 360
        if mode == "ccw" and change > 0: change = -(-change%360)
    value = a+change*u
    if prop in RANGES:
        low, high = RANGES[prop]
        value = min(high,max(low,value))
    return value
