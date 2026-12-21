"""Move content between the 2D SDRW and 3D SGEO native formats, saying exactly what was kept.

There is no universal schema behind these two formats and this module does not pretend otherwise. A 2D drawing and a 3D scene
describe different things, so each direction is a *declared mapping* with a :class:`ConversionReport` computed from the actual
document: every entity or object is either carried over, approximated (and how), or dropped (and why). A caller that cannot
accept loss passes ``policy="strict"`` and gets a refusal *before* anything is built.

* :func:`drawing_to_scene` lifts a drawing onto a horizontal plane (optionally extruding closed profiles). Points, lines,
  polylines, circles and arcs are supported; round arcs become chords (reported). A spline becomes the *same* NURBS curve
  (control points, degree and knots are kept) and an ellipse becomes its exact rational quadratic NURBS form. Text and
  dimensions have no geometry in 3D: each becomes an empty annotation node at its anchor whose metadata holds the complete
  entity (``slai.annotation``), so nothing is lost, but a 3D viewer does not draw it, and the report says so. Hatches and
  block inserts remain dropped.
* :func:`scene_to_drawing` projects a scene orthographically (``plan``, ``front`` or ``side``). Depth is discarded by definition,
  so the report is of class ``projection``. Convex solids project exactly; a mesh outline is the convex hull of its projected
  vertices, which is an approximation whenever the mesh is not convex. An orthographic projection is affine, so a non-rational
  NURBS curve projects *exactly* to the 2D spline with the projected control points. A rational curve has no 2D spline form and is
  sampled adaptively to a stated tolerance; a NURBS surface or B-rep is outlined by the convex hull of its tessellation. In the
  ``plan`` view, annotation nodes written by :func:`drawing_to_scene` come back as the original text and dimension entities
  (shifted by any translation the node has received in 3D).

Source ids are written to the target's metadata (``slai.source_*``), so provenance survives and the mapping can be audited.
"""
from __future__ import annotations

from math import atan2, cos, hypot, isfinite, pi, sin
from typing import Any

from ..common.errors import GeometryValidationError, SpatialFormatError, ValidationError
from ..common.helpers import MAX_DOCUMENT_NODES, canonical_json, digest
from ..common.transforms import transform_point, transform_vector
from ..common.units import convert_length, require_unit
from ..verification.loss_report import ConversionReport
from .contracts import enforce_policy

__all__ = ["drawing_to_scene", "scene_to_drawing", "VIEWS"]

ADAPTER = "slai-dimension"
ADAPTER_VERSION = "1"

#: view name -> (axis kept as x, axis kept as y, axis dropped)
VIEWS = {"plan": (0, 1, 2), "front": (0, 2, 1), "side": (1, 2, 0)}
_MAX_SEGMENTS = 720


def _digest(document) -> str:
    return digest(canonical_json(document.as_dict(), max_nodes=MAX_DOCUMENT_NODES))


def _segments(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 3 <= value <= _MAX_SEGMENTS:
        raise ValidationError(f"{name} must be an integer between 3 and {_MAX_SEGMENTS}", context={name: value})
    return value


def _scale(source_unit: str, target_unit: str):
    return lambda value: convert_length(float(value), source_unit, target_unit)


def _is_convex(points) -> bool:
    n, sign = len(points), 0
    if n < 3:
        return False
    for i in range(n):
        ax, ay = points[i]
        bx, by = points[(i + 1) % n]
        cx, cy = points[(i + 2) % n]
        cross = (bx - ax) * (cy - by) - (by - ay) * (cx - bx)
        if abs(cross) < 1e-12:
            continue
        if sign and (cross > 0) != (sign > 0):
            return False
        sign = 1 if cross > 0 else -1
    return sign != 0


def _hull(points):
    """Andrew's monotone chain; collinear points are removed, result is counter-clockwise."""
    pts = sorted(set((round(x, 12), round(y, 12)) for x, y in points))
    if len(pts) < 3:
        return pts

    def build(sequence):
        out = []
        for p in sequence:
            while len(out) >= 2 and (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0]) <= 1e-12:
                out.pop()
            out.append(p)
        return out

    lower, upper = build(pts), build(reversed(pts))
    return lower[:-1] + upper[:-1]


def _arc_points(cx, cy, radius, start, end, count):
    sweep = end - start
    if sweep <= 0:
        sweep += 2 * pi
    steps = max(2, int(round(count * min(sweep, 2 * pi) / (2 * pi))))
    return [(cx + radius * cos(start + sweep * i / steps), cy + radius * sin(start + sweep * i / steps)) for i in range(steps + 1)]


# ---- annotations (text and dimensions) carried through 3D as annotation nodes ----------------------------------------------
_ANNOTATION_POINTS = {"text": ("position",),
                      "dimension": ("p1", "p2", "dimline_point", "center", "point", "arc_point", "text_position")}
_ANNOTATION_LENGTHS = {"text": ("height", "width"), "dimension": ("text_height", "arrow_size")}
_DIMENSION_OPTIONS = ("text", "text_height", "text_position", "precision", "suffix", "arrow_size")
_ANNOTATION_KEY = "slai.annotation"


def _xform_annotation(kind: str, geometry: dict, factor: float, shift=(0.0, 0.0)) -> dict:
    """Copy of an annotation geometry with points shifted (in their own unit) and then every length scaled by ``factor``.

    Angles, ratios (``line_spacing``), counts and strings are unit-free and stay as they are.
    """
    out = dict(geometry)
    for key in _ANNOTATION_POINTS[kind]:
        if key in out:
            out[key] = [(out[key][0] + shift[0]) * factor, (out[key][1] + shift[1]) * factor]
    for key in _ANNOTATION_LENGTHS[kind]:
        if key in out:
            out[key] = out[key] * factor
    return out


def _annotation_anchor(kind: str, geometry: dict):
    if kind == "text":
        return geometry["position"]
    return geometry["p1"] if geometry["dim_type"] in ("linear", "aligned") else geometry["center"]


def _validate_annotation(kind: str, geometry: dict) -> None:
    from ..sdrw.annotations import validate_dimension, validate_text

    (validate_text if kind == "text" else validate_dimension)(geometry)


def _annotation_name(kind: str, geometry: dict) -> str:
    label = geometry["text"] if kind == "text" else geometry["dim_type"] + " dimension"
    return " ".join(label.split())[:60] or kind


def _add_annotation_node(scene, entity: dict, factor: float, z: float, unit: str, metadata: dict) -> str:
    kind = entity["kind"]
    geometry = _xform_annotation(kind, entity["geometry"], factor)
    ax, ay = _annotation_anchor(kind, geometry)
    record = {"kind": kind, "geometry": geometry, "anchor": [ax, ay], "plane_z": z, "layer": entity.get("layer", "0"), "unit": unit}
    return scene.add_group(_annotation_name(kind, geometry), position=(ax, ay, z), metadata={**metadata, _ANNOTATION_KEY: record})


def _add_annotation_entity(drawing, kind: str, g: dict, metadata: dict) -> str:
    if kind == "text":
        extra = {key: g[key] for key in ("width", "line_spacing", "font") if key in g}
        return drawing.add_text(g["position"], g["text"], g["height"], rotation=g.get("rotation", 0.0), halign=g.get("halign", "left"),
                                valign=g.get("valign", "baseline"), metadata=metadata, **extra)
    options = {key: g[key] for key in _DIMENSION_OPTIONS if key in g}
    options["metadata"] = metadata
    dim = g["dim_type"]
    if dim == "linear":
        return drawing.add_dimension_linear(g["p1"], g["p2"], g["dimline_point"], angle=g.get("angle", 0.0), **options)
    if dim == "aligned":
        return drawing.add_dimension_aligned(g["p1"], g["p2"], g["dimline_point"], **options)
    if dim == "angular":
        return drawing.add_dimension_angular(g["center"], g["p1"], g["p2"], g["arc_point"], **options)
    if dim == "radial":
        return drawing.add_dimension_radial(g["center"], g["point"], **options)
    return drawing.add_dimension_diameter(g["center"], g["point"], **options)


def _ellipse_nurbs(cx: float, cy: float, rx: float, ry: float, rotation: float, z: float):
    """Exact rational quadratic NURBS of a full ellipse: nine control points, weights 1 and sqrt(2)/2, four quarter spans."""
    ux, uy = cos(rotation), sin(rotation)
    corner = 2 ** 0.5 / 2.0
    ring = [(1, 0, 1.0), (1, 1, corner), (0, 1, 1.0), (-1, 1, corner), (-1, 0, 1.0), (-1, -1, corner), (0, -1, 1.0), (1, -1, corner), (1, 0, 1.0)]
    points = [(cx + sa * rx * ux - sb * ry * uy, cy + sa * rx * uy + sb * ry * ux, z) for sa, sb, _ in ring]
    return points, [w for _, _, w in ring], [0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0]


def _as_ellipse(points, weights, knots, degree):
    """Recognise the nine-point rational quadratic form of an ellipse; return ``(center, rx, ry, rotation)`` or ``None``.

    An orthographic projection is affine, so the projection of the form built by :func:`_ellipse_nurbs` is again that form with
    conjugate (not necessarily perpendicular) half-diameters ``A`` and ``B``; the principal axes follow from them.
    """
    if degree != 2 or weights is None or len(points) != 9 or len(knots) != 12:
        return None
    corner = 2 ** 0.5 / 2.0
    if any(abs(w - e) > 1e-9 for w, e in zip(weights, (1.0, corner, 1.0, corner, 1.0, corner, 1.0, corner, 1.0))):
        return None
    if any(abs(a - b) > 1e-9 for a, b in zip(knots, (0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0))):
        return None
    scale = max(1e-300, max(abs(c) for p in points for c in p))
    tol = 1e-9 * scale
    cx, cy = (points[0][0] + points[4][0]) / 2.0, (points[0][1] + points[4][1]) / 2.0
    ax_, ay_ = points[0][0] - cx, points[0][1] - cy
    bx_, by_ = points[2][0] - cx, points[2][1] - cy
    expected = [(ax_, ay_), (ax_ + bx_, ay_ + by_), (bx_, by_), (-ax_ + bx_, -ay_ + by_), (-ax_, -ay_), (-ax_ - bx_, -ay_ - by_),
                (-bx_, -by_), (ax_ - bx_, ay_ - by_), (ax_, ay_)]
    if any(abs(points[i][0] - cx - ex) > tol or abs(points[i][1] - cy - ey) > tol for i, (ex, ey) in enumerate(expected)):
        return None
    t0 = 0.5 * atan2(2.0 * (ax_ * bx_ + ay_ * by_), (ax_ ** 2 + ay_ ** 2) - (bx_ ** 2 + by_ ** 2))
    major = (ax_ * cos(t0) + bx_ * sin(t0), ay_ * cos(t0) + by_ * sin(t0))
    minor = (-ax_ * sin(t0) + bx_ * cos(t0), -ay_ * sin(t0) + by_ * cos(t0))
    rx, ry = hypot(*major), hypot(*minor)
    if min(rx, ry) <= 1e-9 * max(rx, ry):
        return None                                                  # seen edge-on: a line segment, not an ellipse
    return (cx, cy), rx, ry, atan2(major[1], major[0])


def _is_translation(matrix, tolerance: float = 1e-9) -> bool:
    """True when the matrix moves points without rotating, scaling, shearing or mirroring them."""
    return all(abs(c - e) <= tolerance for v, expected in (((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)), ((0.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
                                                          ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)))
               for c, e in zip(transform_vector(matrix, v), expected))


def _distance_to_segment(p, a, b) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0.0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2))
    return hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _flatten_curve(sample, t0: float, params: list, tolerance: float, max_depth: int = 18):
    """Adaptive polyline of a parametric curve: ``(points, worst sampled deviation)``.

    Each chord is accepted when the curve, sampled at a quarter, a half and three quarters of its parameter range, lies within
    ``tolerance`` of it. The worst deviation seen at an accepted chord is returned, so the caller can state what was achieved
    (it exceeds ``tolerance`` only if ``max_depth`` halvings were not enough, e.g. at a cusp). Samples are a test, not a proof.
    """
    out = [sample(params[0])]
    worst = 0.0

    def refine(ta, pa, tb, pb, depth):
        nonlocal worst
        dev = 0.0
        mid = None
        for fraction in (0.25, 0.5, 0.75):
            t = ta + (tb - ta) * fraction
            p = sample(t)
            if fraction == 0.5:
                mid = (t, p)
            dev = max(dev, _distance_to_segment(p, pa, pb))
        if dev <= tolerance or depth >= max_depth:
            worst = max(worst, dev)
            out.append(pb)
            return
        refine(ta, pa, mid[0], mid[1], depth + 1)
        refine(mid[0], mid[1], tb, pb, depth + 1)

    previous_t, previous_p = params[0], out[0]
    for t in params[1:]:
        p = sample(t)
        refine(previous_t, previous_p, t, p, 0)
        previous_t, previous_p = t, p
    return out, worst


def _dedupe(points, tolerance: float = 1e-12):
    out = []
    for p in points:
        if not out or hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > tolerance:
            out.append(p)
    return out


# =============================================================================================
# 2D -> 3D
# =============================================================================================
def drawing_to_scene(drawing, *, elevation: float = 0.0, extrude: float | None = None, unit: str | None = None,
                     arc_segments: int = 48, policy="best_effort"):
    """Lift an SDRW drawing onto the plane ``z = elevation``; return ``(SGEODocument, ConversionReport)``.

    ``extrude`` (positive, in the target unit) turns every *convex* closed polyline and every circle into a solid of that height;
    open or non-convex outlines stay as edges and are listed as approximations of the intent, not silently extruded.
    """
    from ..sgeo.document import SceneDocument

    arc_segments = _segments(arc_segments, "arc_segments")
    if not isfinite(elevation):
        raise ValidationError("elevation must be finite")
    if extrude is not None and (not isfinite(extrude) or extrude <= 0):
        raise ValidationError("extrude must be a positive finite height")
    drawing.validate()
    source = drawing.as_dict()
    target = require_unit(unit) if unit is not None else drawing.unit
    k = _scale(drawing.unit, target)
    z = float(elevation)

    plan: list[tuple[dict, str]] = []             # (entity, how it will be built)
    dropped: dict[str, int] = {}
    approximations: list[str] = []
    counts = {"arcs": 0, "circles_as_chords": 0, "open_not_extruded": 0, "curves_not_extruded": 0}
    annotations: dict[str, int] = {}
    rescaled_text = 0
    factor = k(1.0)
    for entity in source["entities"]:
        kind = entity["kind"]
        geometry = entity["geometry"]
        if kind in ("point", "line"):
            plan.append((entity, kind))
        elif kind == "polyline":
            pts = [(k(x), k(y)) for x, y in geometry["points"]]
            if extrude is not None and geometry.get("closed") and _is_convex(pts):
                plan.append((entity, "prism"))
            else:
                if extrude is not None:
                    counts["open_not_extruded"] += 1
                plan.append((entity, "polyline"))
        elif kind == "circle":
            plan.append((entity, "cylinder" if extrude is not None else "circle_chords"))
            if extrude is None:
                counts["circles_as_chords"] += 1
        elif kind == "arc":
            counts["arcs"] += 1
            plan.append((entity, "arc_chords"))
        elif kind in ("spline", "ellipse"):
            if kind == "spline":
                from ..sgeo.nurbs import validate_curve

                try:
                    validate_curve({"degree": geometry["degree"], "knots": geometry["knots"],
                                    "control_points": [(k(x), k(y), z) for x, y in geometry["control_points"]]})
                except SpatialFormatError:
                    dropped[kind] = dropped.get(kind, 0) + 1                     # parameter range or size outside what SGEO accepts
                    continue
            plan.append((entity, kind))
            if extrude is not None:
                counts["curves_not_extruded"] += 1
        elif kind in ("text", "dimension"):
            scaled = _xform_annotation(kind, geometry, factor)
            try:
                _validate_annotation(kind, scaled)
            except SpatialFormatError:
                dropped[kind] = dropped.get(kind, 0) + 1                         # e.g. a length that no longer validates after conversion
                continue
            plan.append((entity, "annotation"))
            annotations[kind] = annotations.get(kind, 0) + 1
            if kind == "dimension" and factor != 1.0 and ("suffix" in geometry or "text" in geometry):
                rescaled_text += 1
        else:
            dropped[kind] = dropped.get(kind, 0) + 1

    drops = [f"{n} {kind} entit{'y' if n == 1 else 'ies'} (no 3D counterpart in this adapter)" for kind, n in sorted(dropped.items())]
    block_count = len(source["blocks"])
    if block_count and "insert" not in dropped:
        drops.append(f"{block_count} block definition(s) (only model-space entities are lifted)")
    hidden = [layer["name"] for layer in source["layers"] if not layer.get("visible", True)]
    if hidden:
        drops.append("layer visibility for layers: " + ", ".join(hidden[:10]))
    if source["metadata"]:
        drops.append("document metadata")
    if counts["circles_as_chords"]:
        approximations.append(f"{counts['circles_as_chords']} circle(s) approximated by {arc_segments}-segment inscribed polygons")
    if counts["arcs"]:
        approximations.append(f"{counts['arcs']} arc(s) approximated by chords ({arc_segments} per full circle)")
    if counts["open_not_extruded"]:
        approximations.append(f"{counts['open_not_extruded']} open or non-convex polyline(s) kept as edges; they were not extruded")
    if counts["curves_not_extruded"]:
        approximations.append(f"{counts['curves_not_extruded']} spline/ellipse curve(s) kept as NURBS curves; they were not extruded")
    if annotations:
        what = " and ".join(f"{n} {kind}{'s' if n != 1 else ''}" for kind, n in sorted(annotations.items()))
        approximations.append(f"{what} carried as annotation nodes: the full entity is in metadata and comes back with "
                              "scene_to_drawing(view='plan'), but it has no 3D geometry and a 3D viewer does not draw it")
    if rescaled_text:
        approximations.append(f"{rescaled_text} dimension(s) with a suffix or text override keep that text although their lengths were "
                              f"converted from {drawing.unit} to {target}")
    enforce_policy(policy, losses=drops, approximations=approximations)

    scene = SceneDocument.new(drawing.name or "Lifted drawing", unit=target)
    mapping: dict[str, str] = {}

    def meta(entity):
        return {"slai.source_format": "slai.sdrw", "slai.source_document": drawing.document_id, "slai.source_revision": drawing.revision,
                "slai.source_entity": entity["id"], "slai.source_layer": entity.get("layer", "0"), "slai.source_unit": drawing.unit}

    for entity, how in plan:
        g = entity["geometry"]
        built: list[str] = []
        if how == "point":
            built.append(scene.add_point((k(g["position"][0]), k(g["position"][1]), z), metadata=meta(entity)))
        elif how == "line":
            built.append(scene.add_segment((k(g["start"][0]), k(g["start"][1]), z), (k(g["end"][0]), k(g["end"][1]), z), metadata=meta(entity)))
        elif how in ("polyline", "circle_chords", "arc_chords"):
            if how == "polyline":
                pts = [(k(x), k(y)) for x, y in g["points"]]
                closed = bool(g.get("closed"))
            elif how == "circle_chords":
                pts = _arc_points(k(g["center"][0]), k(g["center"][1]), k(g["radius"]), 0.0, 2 * pi, arc_segments)[:-1]
                closed = True
            else:
                pts = _arc_points(k(g["center"][0]), k(g["center"][1]), k(g["radius"]), g["start_angle"], g["end_angle"], arc_segments)
                closed = False
            edges = list(zip(pts, pts[1:] + ([pts[0]] if closed else [])))
            for a, b in edges:
                if a != b:
                    built.append(scene.add_segment((a[0], a[1], z), (b[0], b[1], z), metadata=meta(entity)))
        elif how == "prism":
            pts = [(k(x), k(y)) for x, y in g["points"]]
            built.append(scene.add_extrusion([(x, y) for x, y in pts], extrude, position=(0.0, 0.0, z), metadata=meta(entity)))
        elif how == "cylinder":
            built.append(scene.add_cylinder(k(g["radius"]), extrude, center=(k(g["center"][0]), k(g["center"][1]), z + extrude / 2.0), metadata=meta(entity)))
        elif how == "spline":
            built.append(scene.add_nurbs_curve([(k(x), k(y), z) for x, y in g["control_points"]], degree=g["degree"], knots=g["knots"],
                                               metadata=meta(entity)))
        elif how == "ellipse":
            points, weights, knots = _ellipse_nurbs(k(g["center"][0]), k(g["center"][1]), k(g["rx"]), k(g["ry"]), g.get("rotation", 0.0), z)
            built.append(scene.add_nurbs_curve(points, degree=2, knots=knots, weights=weights, metadata=meta(entity)))
        elif how == "annotation":
            built.append(_add_annotation_node(scene, entity, factor, z, target, meta(entity)))
        if built:
            mapping[entity["id"]] = ",".join(built)

    assumptions = [f"the drawing plane is placed at z = {z:g} {target}, with +Z up (SGEO is right-handed, +Z up)"]
    if extrude is not None:
        assumptions.append(f"extrusion height {extrude:g} {target} was supplied by the caller; the drawing itself has no height")
    report = ConversionReport(source_digest=_digest(drawing), target_digest=_digest(scene), adapter=ADAPTER, adapter_version=ADAPTER_VERSION,
                              accuracy_class="approximate" if (drops or approximations) else "exact", object_mapping=mapping,
                              dropped=drops, approximations=approximations, assumptions=assumptions,
                              warnings=["the result is a lifted drawing, not a reconstruction of the object the drawing depicts"])
    return scene, report


# =============================================================================================
# 3D -> 2D
# =============================================================================================
def scene_to_drawing(scene, *, view: str = "plan", unit: str | None = None, circle_segments: int = 48, curve_tolerance: float | None = None,
                     policy="best_effort"):
    """Project an SGEO scene orthographically; return ``(SDRWDocument, ConversionReport)``.

    ``view`` is ``plan`` (looking down -Z, x/y kept), ``front`` (x/z kept) or ``side`` (y/z kept). Depth ordering and hidden-line
    removal are not performed: every supported object is drawn.

    A non-rational NURBS curve becomes the 2D spline of its projected control points (exact). A rational curve is sampled to
    ``curve_tolerance`` (in the target unit; default one thousandth of its projected control polygon's diagonal); the report states
    the worst deviation measured. NURBS surfaces and B-reps are outlined by the convex hull of their tessellation.
    """
    from ..sdrw.document import DrawingDocument

    if view not in VIEWS:
        raise ValidationError("unknown view", context={"view": view, "views": sorted(VIEWS)})
    circle_segments = _segments(circle_segments, "circle_segments")
    if curve_tolerance is not None and (isinstance(curve_tolerance, bool) or not isinstance(curve_tolerance, (int, float))
                                        or not isfinite(curve_tolerance) or curve_tolerance <= 0):
        raise ValidationError("curve_tolerance must be a positive finite length", context={"curve_tolerance": curve_tolerance})
    scene.validate()
    source = scene.as_dict()
    ax, ay, drop_axis = VIEWS[view]
    target = require_unit(unit) if unit is not None else scene.unit
    k = _scale(scene.unit, target)

    items: list[dict] = []
    dropped_kinds: dict[str, int] = {}
    approximations: list[str] = []
    collapsed = 0
    nonuniform = 0
    hull_meshes = 0
    sampled_solids = 0
    hull_surfaces = 0
    flattened = 0
    worst_deviation = 0.0
    restored_annotations = 0
    for obj in source["objects"]:
        geometry = obj.get("geometry")
        if geometry is None:
            record = (obj.get("metadata") or {}).get(_ANNOTATION_KEY)
            if record is None:
                continue                                          # an organising group has nothing to draw
            label = "annotation"
            if view != "plan":
                dropped_kinds[f"{label} (only the plan view has the drawing plane it was written on)"] = \
                    dropped_kinds.get(f"{label} (only the plan view has the drawing plane it was written on)", 0) + 1
                continue
            try:
                a_kind, a_geometry = record["kind"], record["geometry"]
                ax0, ay0 = record["anchor"]
                recorded_unit = require_unit(record["unit"])
                world = scene.world_transform(obj["id"])
                if not _is_translation(world):
                    reason = f"{label} (its parent rotates, scales or mirrors it off the drawing plane)"
                    dropped_kinds[reason] = dropped_kinds.get(reason, 0) + 1
                    continue
                to_recorded = convert_length(1.0, scene.unit, recorded_unit)
                tx, ty, _ = transform_point(world, (0.0, 0.0, 0.0))
                restored = _xform_annotation(a_kind, a_geometry, convert_length(1.0, recorded_unit, target),
                                             (tx * to_recorded - ax0, ty * to_recorded - ay0))
                _validate_annotation(a_kind, restored)
            except (SpatialFormatError, KeyError, TypeError, ValueError):
                reason = f"{label} (malformed record)"
                dropped_kinds[reason] = dropped_kinds.get(reason, 0) + 1
                continue
            items.append({"id": obj["id"], "what": "annotation", "kind": a_kind, "geometry": restored})
            restored_annotations += 1
            continue
        kind = geometry["kind"]
        m = scene.world_transform(obj["id"])
        project = lambda p: (k(p[ax]), k(p[ay]))                  # noqa: E731

        if kind == "point":
            items.append({"id": obj["id"], "what": "point", "p": project(transform_point(m, geometry["position"]))})
        elif kind == "segment":
            a, b = project(transform_point(m, geometry["start"])), project(transform_point(m, geometry["end"]))
            if hypot(a[0] - b[0], a[1] - b[1]) < 1e-12:
                collapsed += 1
                items.append({"id": obj["id"], "what": "point", "p": a})
            else:
                items.append({"id": obj["id"], "what": "line", "a": a, "b": b})
        elif kind == "box":
            cx, cy, cz = geometry["center"]
            hx, hy, hz = (s / 2.0 for s in geometry["size"])
            corners = [transform_point(m, (cx + sx * hx, cy + sy * hy, cz + sz * hz)) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
            outline = _hull([project(c) for c in corners])
            if len(outline) >= 3:
                items.append({"id": obj["id"], "what": "polygon", "pts": outline})
            else:
                collapsed += 1
        elif kind == "sphere":
            sx, sy, sz = (hypot(*transform_vector(m, v)) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
            if max(sx, sy, sz) - min(sx, sy, sz) > 1e-9 * max(sx, sy, sz, 1.0):
                nonuniform += 1
                dropped_kinds["sphere (non-uniform scale)"] = dropped_kinds.get("sphere (non-uniform scale)", 0) + 1
                continue
            c = project(transform_point(m, geometry["center"]))
            items.append({"id": obj["id"], "what": "circle", "c": c, "r": k(geometry["radius"] * sx)})
        elif kind == "cylinder":
            cx, cy, cz = geometry["center"]
            r, h = geometry["radius"], geometry["height"]
            axis = transform_vector(m, (0.0, 0.0, 1.0))
            length = hypot(*axis) or 1.0
            lx, ly = (hypot(*transform_vector(m, v)) for v in ((1, 0, 0), (0, 1, 0)))
            along_view = abs(axis[drop_axis]) / length > 1.0 - 1e-9
            if along_view and abs(lx - ly) <= 1e-9 * max(lx, ly, 1.0):
                items.append({"id": obj["id"], "what": "circle", "c": project(transform_point(m, (cx, cy, cz))), "r": k(r * lx)})
            else:
                rim = [(cx + r * cos(2 * pi * i / circle_segments), cy + r * sin(2 * pi * i / circle_segments), cz + s * h / 2.0)
                       for i in range(circle_segments) for s in (-1, 1)]
                outline = _hull([project(transform_point(m, p)) for p in rim])
                if len(outline) >= 3:
                    sampled_solids += 1
                    items.append({"id": obj["id"], "what": "polygon", "pts": outline})
                else:
                    collapsed += 1
        elif kind == "mesh":
            outline = _hull([project(transform_point(m, v)) for v in geometry["vertices"]])
            if len(outline) >= 3:
                hull_meshes += 1
                items.append({"id": obj["id"], "what": "polygon", "pts": outline})
            else:
                collapsed += 1
        elif kind == "nurbs_curve":
            from ..sdrw.curves import validate_spline
            from ..sgeo.nurbs import curve_domain, curve_params, curve_point

            curve = {x: y for x, y in geometry.items() if x != "kind"}
            points2 = [project(transform_point(m, p)) for p in geometry["control_points"]]
            weights = geometry.get("weights")
            rational = weights is not None and max(weights) - min(weights) > 1e-12 * max(weights)
            if all(hypot(p[0] - points2[0][0], p[1] - points2[0][1]) <= 1e-12 for p in points2):
                collapsed += 1
                items.append({"id": obj["id"], "what": "point", "p": points2[0]})
                continue
            spline = {"degree": geometry["degree"], "control_points": [list(p) for p in points2], "knots": list(geometry["knots"])}
            if not rational:
                try:
                    validate_spline(spline)
                except SpatialFormatError:
                    rational = True                                  # not expressible as a 2D spline: sample it instead
                else:
                    items.append({"id": obj["id"], "what": "spline", "spline": spline})
                    continue
            ellipse = _as_ellipse(points2, weights, geometry["knots"], geometry["degree"]) if rational else None
            if ellipse is not None:
                items.append({"id": obj["id"], "what": "ellipse", "ellipse": ellipse})
                continue
            xs, ys = [p[0] for p in points2], [p[1] for p in points2]
            tolerance = curve_tolerance if curve_tolerance is not None else max(1e-9, 1e-3 * hypot(max(xs) - min(xs), max(ys) - min(ys)))
            t0, t1 = curve_domain(curve)
            sample = lambda t, _c=curve, _m=m: project(transform_point(_m, curve_point(_c, t)))   # noqa: E731
            pts, deviation = _flatten_curve(sample, t0, curve_params(curve, t0, t1, 4), tolerance)
            pts = _dedupe(pts)
            flattened += 1
            worst_deviation = max(worst_deviation, deviation)
            if len(pts) >= 2:
                items.append({"id": obj["id"], "what": "open_polyline", "pts": pts})
            else:
                collapsed += 1
        elif kind in ("nurbs_surface", "brep"):
            try:
                vertices = scene.to_mesh(obj["id"])["vertices"]            # world space, tessellated at the scene's default density
            except (SpatialFormatError, KeyError):
                dropped_kinds[kind + " (could not be tessellated)"] = dropped_kinds.get(kind + " (could not be tessellated)", 0) + 1
                continue
            outline = _hull([project(v) for v in vertices])
            if len(outline) >= 3:
                hull_surfaces += 1
                items.append({"id": obj["id"], "what": "polygon", "pts": outline})
            else:
                collapsed += 1
        else:
            dropped_kinds[kind] = dropped_kinds.get(kind, 0) + 1

    drops = [f"{n} {kind} object(s) (not projected by this adapter)" for kind, n in sorted(dropped_kinds.items())]
    for label, present in (("materials", source.get("materials")), ("animation", source.get("animation")),
                           ("modifiers", source.get("modifiers")), ("parametric families", source.get("families"))):
        if present:
            drops.append(label)
    if collapsed:
        approximations.append(f"{collapsed} object(s) project to a point or degenerate outline in the {view} view")
    if hull_meshes:
        approximations.append(f"{hull_meshes} mesh outline(s) are the convex hull of the projected vertices; exact only for convex meshes")
    if hull_surfaces:
        approximations.append(f"{hull_surfaces} NURBS surface/B-rep outline(s) are the convex hull of the tessellated vertices (itself a "
                              "tessellation of the true surface); exact only for convex shapes, and holes and concavities are lost")
    if flattened:
        approximations.append(f"{flattened} rational NURBS curve(s) have no 2D spline form and were sampled to polylines; deviation measured "
                              f"at three points per chord was at most {worst_deviation:.3g} {target}")
    if sampled_solids:
        approximations.append(f"{sampled_solids} cylinder(s) seen from the side outlined by a {circle_segments}-gon hull of rim samples (inscribed, so slightly small)")
    # The requested projection itself discards depth. That is inherent, so it is reported but does not by itself trip a strict policy;
    # anything else lost or approximated does.
    enforce_policy(policy, losses=drops, approximations=approximations)
    drops.append(f"the {'xyz'[drop_axis]} coordinate (depth) of every object, by definition of a {view} projection")

    drawing = DrawingDocument.new(scene.name or "Projected scene", unit=target)
    mapping: dict[str, str] = {}

    def meta(item):
        return {"slai.source_format": "slai.sgeo", "slai.source_document": scene.document_id, "slai.source_revision": scene.revision,
                "slai.source_object": item["id"], "slai.projection": view, "slai.source_unit": scene.unit}

    for item in items:
        what = item["what"]
        if what == "point":
            new_id = drawing.add_point(item["p"], metadata=meta(item))
        elif what == "line":
            new_id = drawing.add_line(item["a"], item["b"], metadata=meta(item))
        elif what == "polygon":
            new_id = drawing.add_polyline(item["pts"], closed=True, metadata=meta(item))
        elif what == "ellipse":
            center, rx, ry, rotation = item["ellipse"]
            new_id = drawing.add_ellipse(center, rx, ry, rotation=rotation, metadata=meta(item))
        elif what == "open_polyline":
            new_id = drawing.add_polyline(item["pts"], closed=False, metadata=meta(item))
        elif what == "spline":
            new_id = drawing.add_spline(item["spline"]["control_points"], degree=item["spline"]["degree"], knots=item["spline"]["knots"], metadata=meta(item))
        elif what == "annotation":
            new_id = _add_annotation_entity(drawing, item["kind"], item["geometry"], meta(item))
        else:
            new_id = drawing.add_circle(item["c"], item["r"], metadata=meta(item))
        mapping[item["id"]] = new_id

    assumptions = [f"orthographic {view} view: x -> {'xyz'[ax]}, y -> {'xyz'[ay]}; hidden-line removal is not performed",
                   "object world transforms (including parents) were applied before projecting"]
    if restored_annotations:
        assumptions.append(f"{restored_annotations} annotation node(s) written by drawing_to_scene were restored as text/dimension entities, "
                           "shifted by the translation each node has received since")
    report = ConversionReport(source_digest=_digest(scene), target_digest=_digest(drawing), adapter=ADAPTER, adapter_version=ADAPTER_VERSION,
                              accuracy_class="projection", object_mapping=mapping, dropped=drops, approximations=approximations,
                              assumptions=assumptions, warnings=["a projection cannot be inverted: the depth of the original objects is gone"])
    return drawing, report
