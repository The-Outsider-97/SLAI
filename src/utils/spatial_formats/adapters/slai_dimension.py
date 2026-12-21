"""Move content between the 2D SDRW and 3D SGEO native formats, saying exactly what was kept.

There is no universal schema behind these two formats and this module does not pretend otherwise. A 2D drawing and a 3D scene
describe different things, so each direction is a *declared mapping* with a :class:`ConversionReport` computed from the actual
document: every entity or object is either carried over, approximated (and how), or dropped (and why). A caller that cannot
accept loss passes ``policy="strict"`` and gets a refusal *before* anything is built.

* :func:`drawing_to_scene` lifts a drawing onto a horizontal plane (optionally extruding closed profiles). Points, lines,
  polylines, circles and arcs are supported; text, dimensions, hatches, splines, ellipses and block inserts have no 3D
  counterpart here and are reported as dropped. Round arcs become chords (reported).
* :func:`scene_to_drawing` projects a scene orthographically (``plan``, ``front`` or ``side``). Depth is discarded by definition,
  so the report is of class ``projection``. Convex solids project exactly; a mesh outline is the convex hull of its projected
  vertices, which is an approximation whenever the mesh is not convex.

Source ids are written to the target's metadata (``slai.source_*``), so provenance survives and the mapping can be audited.
"""
from __future__ import annotations

from math import cos, hypot, isfinite, pi, sin
from typing import Any

from ..common.errors import ValidationError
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
    counts = {"arcs": 0, "circles_as_chords": 0, "open_not_extruded": 0}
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
def scene_to_drawing(scene, *, view: str = "plan", unit: str | None = None, circle_segments: int = 48, policy="best_effort"):
    """Project an SGEO scene orthographically; return ``(SDRWDocument, ConversionReport)``.

    ``view`` is ``plan`` (looking down -Z, x/y kept), ``front`` (x/z kept) or ``side`` (y/z kept). Depth ordering and hidden-line
    removal are not performed: every supported object is drawn.
    """
    from ..sdrw.document import DrawingDocument

    if view not in VIEWS:
        raise ValidationError("unknown view", context={"view": view, "views": sorted(VIEWS)})
    circle_segments = _segments(circle_segments, "circle_segments")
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
    for obj in source["objects"]:
        geometry = obj.get("geometry")
        if geometry is None:
            continue                                              # an organising group has nothing to draw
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
        else:
            new_id = drawing.add_circle(item["c"], item["r"], metadata=meta(item))
        mapping[item["id"]] = new_id

    assumptions = [f"orthographic {view} view: x -> {'xyz'[ax]}, y -> {'xyz'[ay]}; hidden-line removal is not performed",
                   "object world transforms (including parents) were applied before projecting"]
    report = ConversionReport(source_digest=_digest(scene), target_digest=_digest(drawing), adapter=ADAPTER, adapter_version=ADAPTER_VERSION,
                              accuracy_class="projection", object_mapping=mapping, dropped=drops, approximations=approximations,
                              assumptions=assumptions, warnings=["a projection cannot be inverted: the depth of the original objects is gone"])
    return drawing, report
