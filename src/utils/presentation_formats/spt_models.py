"""Bounded renderer-neutral views of immutable native SGEO models.

SGEO owns geometry, tessellation, material records, component IDs and archive
validation. SPT owns only the authored viewing policy and presentation-session
camera offsets. No CAD or geometry parser is reimplemented here.
"""
from functools import lru_cache
from math import hypot

from .utils.spt_errors import ResourceLimitError, ValidationError
from .utils.spt_helpers import finite

MODEL_BYTES = 16 * 1024 * 1024
MAX_PARTS = 512
MAX_VERTICES = 100_000
MAX_TRIANGLES = 120_000
MIME = "application/vnd.slai.sgeo+zip"
DEFAULT_VIEW = {"enabled": True, "axis": [0, 0, 1], "speed": 15, "range": 360,
                "mode": "turntable", "loop": "continuous", "cycles": 1,
                "projection": "perspective", "yaw": 45, "pitch": 30, "zoom": 1}


def validate_view(view):
    if not isinstance(view, dict) or set(view) != set(DEFAULT_VIEW):
        raise ValidationError("Invalid 3D viewing policy fields.")
    if type(view["enabled"]) is not bool:
        raise ValidationError("Automatic rotation must be true or false.")
    axis = view["axis"]
    if not isinstance(axis, list) or len(axis) != 3:
        raise ValidationError("Rotation axis requires three components.")
    axis = [finite(v, "axis", minimum=-1e6, maximum=1e6) for v in axis]
    if hypot(*axis) < 1e-9:
        raise ValidationError("Rotation axis must be nonzero.")
    finite(view["speed"], "rotation speed", minimum=-360, maximum=360)
    finite(view["range"], "rotation range", minimum=.01, maximum=360)
    finite(view["yaw"], "camera yaw", minimum=-360, maximum=360)
    finite(view["pitch"], "camera pitch", minimum=-85, maximum=85)
    finite(view["zoom"], "camera zoom", minimum=.25, maximum=4)
    if view["mode"] not in ("turntable", "orbit") or view["loop"] not in ("continuous", "once", "finite", "ping_pong"):
        raise ValidationError("Unsupported rotation mode or loop.")
    if view["projection"] not in ("perspective", "orthographic"):
        raise ValidationError("Unsupported camera projection.")
    if type(view["cycles"]) is not int or not 1 <= view["cycles"] <= 1000:
        raise ValidationError("Rotation cycles must be between 1 and 1000.")
    if view["mode"] == "orbit" and axis != [0, 0, 1]:
        raise ValidationError("Camera orbit uses SGEO's world Z axis.")


def model_view(element):
    payload = element.get("payload", {})
    view = payload.get("view", {})
    return view.get("dynamic3d") if element.get("kind") == "sgeo" and isinstance(view, dict) else None


@lru_cache(maxsize=2)
def render_data(raw):
    """JSON-safe, bounded, world-space triangle data from the native SGEO engine.

    Normalize around a bounding sphere to keep the viewing camera independent
    of model units and absolute coordinates. The original SGEO remains intact.
    """
    if not isinstance(raw, bytes) or len(raw) > MODEL_BYTES:
        raise ResourceLimitError("3D presentation asset exceeds the 16 MiB viewing budget.")
    from src.utils.sgeo import SGEODocument, SpatialFormatError
    from src.utils.spatial_formats.sgeo.meshing import extract_meshes
    from src.utils.spatial_formats.sgeo.materials import resolve_material, DEFAULT_MATERIAL
    try:
        with SGEODocument.from_bytes(raw, mode="read") as doc:
            doc.validate().raise_for_errors()
            scene = doc.snapshot()
            if len(scene.objects) > MAX_PARTS:
                raise ResourceLimitError("3D presentation asset exceeds the 512 object budget.")
            result = extract_meshes(scene)
            materials = {m["id"]: resolve_material(m) for m in scene.materials}
            items = {o["id"]: o for o in scene.objects}
            vertices = sum(len(mesh["vertices"]) for mesh in result.meshes.values())
            faces = sum(len(mesh["faces"]) for mesh in result.meshes.values())
            if not faces or vertices > MAX_VERTICES or faces > MAX_TRIANGLES:
                raise ResourceLimitError("3D view requires triangle surfaces within the 100,000 vertex / 120,000 triangle budget.")
            points = [p for mesh in result.meshes.values() for p in mesh["vertices"]]
            low = [min(p[i] for p in points) for i in range(3)]
            high = [max(p[i] for p in points) for i in range(3)]
            centre = [(a+b)/2 for a,b in zip(low,high)]
            radius = max(hypot(*(p[i]-centre[i] for i in range(3))) for p in points)
            if radius <= 0:
                raise ValidationError("3D asset has degenerate bounds.")
            parts = []
            warnings = set()
            if result.skipped:
                warnings.add("Non-surface geometry is not drawn in the 3D view.")
            if doc.animation():
                warnings.add("Internal SGEO animation is retained but not evaluated by this 3D view.")
            for eid, mesh in result.meshes.items():
                item = items[eid]
                material = materials.get(item.get("material"), DEFAULT_MATERIAL)
                if material["textures"] or material["alpha_mode"] != "opaque" or material["base_color"][3] != 1:
                    warnings.add("Textures and material transparency are retained in SGEO but this view uses opaque base colors.")
                parts.append({"id": eid, "name": item.get("name", "") or eid,
                              "positions": [(p[i]-centre[i])/radius for p in mesh["vertices"] for i in range(3)],
                              "indices": [i for face in mesh["faces"] for i in face],
                              "color": list(material["base_color"][:3])})
            return {"parts": parts, "warnings": sorted(warnings), "vertices": vertices, "triangles": faces}
    except SpatialFormatError as exc:
        raise ValidationError("Invalid or unsupported embedded SGEO model: " + str(exc)) from exc


def camera_change(config, old, target):
    """Validate a small camera gesture and return detached session state."""
    if not isinstance(target, dict) or set(target) - {"id", "yaw", "pitch", "zoom", "reset"}:
        raise ValidationError("Invalid 3D camera gesture.")
    if "reset" in target and type(target["reset"]) is not bool:
        raise ValidationError("Camera reset must be true or false.")
    if target.get("reset"):
        return {k: config[k] for k in ("yaw", "pitch", "zoom")}
    yaw = finite(target.get("yaw", 0), "camera yaw delta", minimum=-360, maximum=360)
    pitch = finite(target.get("pitch", 0), "camera pitch delta", minimum=-180, maximum=180)
    zoom = finite(target.get("zoom", 1), "camera zoom factor", minimum=.25, maximum=4)
    return {"yaw": ((old["yaw"]+yaw+180) % 360)-180,
            "pitch": max(-85, min(85, old["pitch"]+pitch)),
            "zoom": max(.25, min(4, old["zoom"]*zoom))}


def validate_new_assets(before, after, assets):
    """New immutable view assets are checked before a native transaction publishes."""
    old = {e["payload"]["asset_id"] for e in before["elements"].values() if model_view(e) is not None}
    new = {e["payload"]["asset_id"] for e in after["elements"].values() if model_view(e) is not None}
    for key in new - old:
        render_data(assets[key])
