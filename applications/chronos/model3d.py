"""Turn the Chronos ``.sgeo`` models into what the browser draws: one list of triangles per material, with smooth normals, in units of one tile.

The server reads the board and piece files (``assets/models/``, written by ``models3d.py``) through SLAI's own SGEO reader, flattens every object into world
space, merges the objects that share a material and sends the result as JSON. Where a file is missing or cannot be read, the same model is built in memory, so
the 3D view works from a bare checkout; ``source`` in each pack says which happened ("file" or "built").

A pack is ``{"format", "style", "unit": "tile", "pitch", "surfaceZ", "materials": {name: {...}}, "parts": [{"material", "positions", "normals", "indices"}], ...}``
with positions in tiles (a tile is 1.0 wide), +Z up, and the board centred on the origin with row 0 at +Y and column 0 at -X.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from . import models3d as M

CREASE_DEG = 38.0               # edges sharper than this stay sharp (box edges); gentler ones are smoothed (the turned pieces)
PACK_FORMAT = "chronos.model-pack/1"


class ModelError(RuntimeError):
    """The 3D models cannot be loaded; the message says why in words the person can act on."""


def _mat_mul(a: list[float], b: list[float]) -> list[float]:
    return [sum(a[4 * r + k] * b[4 * k + c] for k in range(4)) for r in range(4) for c in range(4)]


def _apply(m: list[float], p: tuple[float, float, float]) -> tuple[float, float, float]:
    return (m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3], m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7], m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11])


def _relative(doc, oid: str, root: str) -> list[float]:
    """The transform of ``oid`` relative to the group ``root`` (identity for the root itself)."""
    chain = [oid]
    while chain[-1] != root:
        parent = doc.get(chain[-1]).get("parent")
        if parent is None:
            raise ModelError("an object is not inside the group it was asked for")
        chain.append(parent)
    chain.pop()                                    # the root's own transform is not part of the result
    m = [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0]
    for node in reversed(chain):
        m = _mat_mul(m, [float(v) for v in doc.get(node)["transform"]])
    return m


def smooth(vertices: list[tuple[float, float, float]], faces: list[tuple[int, int, int]], crease_deg: float = CREASE_DEG) -> tuple[list[float], list[float], list[int]]:
    """Unwelded positions, per-corner normals and indices: corners that meet at a point share a normal only when their faces are within ``crease_deg``."""
    cos_limit = math.cos(math.radians(crease_deg))
    face_n: list[tuple[float, float, float]] = []
    for a, b, c in faces:
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        ux, uy, uz, vx, vy, vz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2], pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        face_n.append((nx / ln, ny / ln, nz / ln))
    at: dict[tuple[int, int, int], list[int]] = {}
    key = lambda p: (round(p[0] * 1e3), round(p[1] * 1e3), round(p[2] * 1e3))      # noqa: E731
    for fi, f in enumerate(faces):
        for v in f:
            at.setdefault(key(vertices[v]), []).append(fi)
    positions: list[float] = []
    normals: list[float] = []
    indices: list[int] = []
    seen: dict[tuple[int, ...], int] = {}                       # corners with the same place and the same normal are one vertex
    for fi, f in enumerate(faces):
        n0 = face_n[fi]
        for v in f:
            sx = sy = sz = 0.0
            for other in at[key(vertices[v])]:
                n1 = face_n[other]
                if n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2] >= cos_limit:
                    sx, sy, sz = sx + n1[0], sy + n1[1], sz + n1[2]
            ln = math.sqrt(sx * sx + sy * sy + sz * sz) or 1.0
            nx, ny, nz = round(sx / ln, 3), round(sy / ln, 3), round(sz / ln, 3)
            p = vertices[v]
            k = (round(p[0] * 1e4), round(p[1] * 1e4), round(p[2] * 1e4), round(nx * 1e3), round(ny * 1e3), round(nz * 1e3))
            at_index = seen.get(k)
            if at_index is None:
                at_index = seen[k] = len(positions) // 3
                positions.extend((p[0], p[1], p[2]))
                normals.extend((nx, ny, nz))
            indices.append(at_index)
    return positions, normals, indices


class _Bucket:
    def __init__(self) -> None:
        self.v: list[tuple[float, float, float]] = []
        self.f: list[tuple[int, int, int]] = []

    def add(self, vertices, faces, transform) -> None:
        base = len(self.v)
        self.v.extend(_apply(transform, (float(p[0]), float(p[1]), float(p[2]))) for p in vertices)
        self.f.extend((base + int(f[0]), base + int(f[1]), base + int(f[2])) for f in faces)


def _flatten(doc, root: str) -> dict[str, _Bucket]:
    """Every surface below ``root`` (boxes and meshes), triangulated, in the root's frame, grouped by material name."""
    names = {m["id"]: m["name"] for m in doc.materials()}
    buckets: dict[str, _Bucket] = {}
    for oid in doc.descendants(root):
        obj = doc.get(oid)
        if obj.get("geometry") is None:
            continue
        mat = names.get(obj.get("material"), "default")
        mesh = doc.tessellate(oid)
        buckets.setdefault(mat, _Bucket()).add(mesh["vertices"], mesh["faces"], _relative(doc, oid, root))
    return buckets


def _materials_of(doc) -> dict[str, dict[str, Any]]:
    out = {}
    for m in doc.materials():
        out[m["name"]] = {"color": [round(float(c), 5) for c in m["base_color"]], "emissive": [round(float(c), 5) for c in m["emissive"]],
                          "roughness": round(float(m["roughness"]), 4), "metallic": round(float(m["metallic"]), 4)}
    return out


def _short_name(style: str, full: str) -> str:
    prefix = M.STYLE_LABEL[style] + " "
    return full[len(prefix):].replace(" ", "_") if full.startswith(prefix) else full.replace(" ", "_")


def _pack_parts(buckets: dict[str, _Bucket], style: str, scale: float) -> list[dict[str, Any]]:
    parts = []
    for mat, b in sorted(buckets.items()):
        if not b.f:
            continue
        positions, normals, indices = smooth([(p[0] * scale, p[1] * scale, p[2] * scale) for p in b.v], b.f)
        parts.append({"material": _short_name(style, mat), "positions": [round(x, 4) for x in positions], "normals": [round(x, 3) for x in normals], "indices": indices})
    return parts


def _open_or_build(directory: Path, name: str, make):
    """``(document, source)``: the file when it opens cleanly, otherwise the same model built in memory."""
    from src.utils.sgeo import SGEODocument
    path = directory / name
    if path.is_file():
        try:
            return SGEODocument.open(str(path)), "file"
        except Exception:                                 # noqa: BLE001 - a damaged file is replaced by the in-memory model, and the pack says so
            pass
    return make(), "built"


def _group(doc, role: str, **match: Any) -> str:
    for oid in _all_ids(doc):
        md = doc.get(oid).get("metadata", {})
        if md.get("chronos:role") == role and all(md.get(f"chronos:{k}") == v for k, v in match.items()):
            return oid
    raise ModelError(f"the model has no {role} {match or ''}".strip())


def _all_ids(doc) -> list[str]:
    out: list[str] = []
    stack = list(doc.roots())
    while stack:
        oid = stack.pop()
        out.append(oid)
        stack.extend(doc.children(oid))
    return out


def board_pack(style: str, size: int, directory: Path | None = None) -> dict[str, Any]:
    """The board of ``size`` tiles in ``style``, ready for the browser."""
    if style not in M.STYLES or size not in M.SIZES:
        raise ModelError("unknown board style or size")
    directory = directory or M.default_dir()
    doc, source = _open_or_build(directory, f"chronos_board_{style}_{size}.sgeo", lambda: M.build_board_doc(size, style))
    try:
        root = _group(doc, "board", size=size, style=style)
        meta = doc.get(root).get("metadata", {})
        pitch = float(meta.get("chronos:pitch", M.PITCH))
        tiles = []
        for oid in doc.children(root):
            md = doc.get(oid).get("metadata", {})
            if md.get("chronos:role") == "tile":
                tiles.append({"name": md["chronos:tile"], "row": md["chronos:row"], "col": md["chronos:col"], "class": md["chronos:class"]})
        return {"format": PACK_FORMAT, "kind": "board", "style": style, "size": size, "source": source, "unit": "tile", "pitch": pitch,
                "surfaceZ": round(float(meta.get("chronos:surface_z", M.TILE_TOP)) / pitch, 5), "frame": round(float(meta.get("chronos:frame", M.FRAME_W)) / pitch, 5),
                "materials": {_short_name(style, k): v for k, v in _materials_of(doc).items()}, "parts": _pack_parts(_flatten(doc, root), style, 1.0 / pitch), "tiles": tiles}
    finally:
        if source == "file":
            doc.close()


def pieces_pack(style: str, directory: Path | None = None) -> dict[str, Any]:
    """All eight pieces of ``style``: ``pieces["strategos:1"]`` is Player 2's Strategos, standing on its origin and facing +Y."""
    if style not in M.STYLES:
        raise ModelError("unknown board style")
    directory = directory or M.default_dir()
    doc, source = _open_or_build(directory, f"chronos_pieces_{style}.sgeo", lambda: M.build_pieces_doc(style))
    try:
        pieces: dict[str, Any] = {}
        radius = height = 0.0
        for kind in M.KINDS:
            for side in M.SIDES:
                g = _group(doc, "piece", kind=kind, side=side)
                md = doc.get(g).get("metadata", {})
                pitch = M.PITCH
                radius = float(md.get("chronos:radius", M.PIECE_R)) / pitch
                height = float(md.get("chronos:height", M.BODY_H)) / pitch
                parts = _pack_parts(_flatten(doc, g), style, 1.0 / pitch)
                top = max((p["positions"][i] for p in parts for i in range(2, len(p["positions"]), 3)), default=height)
                pieces[f"{kind}:{side}"] = {"parts": parts, "top": round(top, 4)}
        return {"format": PACK_FORMAT, "kind": "pieces", "style": style, "source": source, "unit": "tile", "pitch": M.PITCH, "radius": round(radius, 4), "height": round(height, 4),
                "materials": {_short_name(style, k): v for k, v in _materials_of(doc).items()}, "pieces": pieces}
    finally:
        if source == "file":
            doc.close()


def styles() -> list[dict[str, Any]]:
    return [{"key": k, "label": M.STYLE_LABEL[k]} for k in M.STYLES]


def available() -> bool:
    """Whether the ``.sgeo`` reader is importable here (the 3D models are read, or built when a file is missing, through it)."""
    try:
        from src.utils.sgeo import SGEODocument   # noqa: F401
    except Exception:                              # noqa: BLE001 - whatever stops the import means the 3D view is off
        return False
    return True
