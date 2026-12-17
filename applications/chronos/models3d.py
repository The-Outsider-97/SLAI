"""Chronos in 3D: the board and the pieces as SLAI geometry documents (``.sgeo``), in two looks.

* ``rulebook`` is the board and the pieces as the rulebook (R3D Chronos) draws them: white tiles in a pale frame, black home rows, a red core with a dark-red
  centre; black pieces on a thin red base with a blue (Player 1) or white (Player 2) dish and a black hole.
* ``dark`` is the neon-on-black look of the game's 2D board: charcoal tiles, a blue-tinted core with a glowing centre, glowing edges on the home rows, and the
  same pieces with glowing dishes and a gold ring on every Strategos.

Every piece is a lathe-turned black disc with a dish and a hole, and a rim of curved fins that says what it is: one fin for a Scout, two for a Warden and a
three-point crown for a Strategos; a Cavalry carries a pair of tall fins side by side on its front. All fins lean the same way, so a piece reads at any angle. Pieces stand at their own origin (the middle of their base) and face +Y.

Boards come in the four sizes the game plays (9, 11, 13 and 15 tiles; the 15x15 board has two home rows on each side). Row 0 (Player 1's home row) is the far edge (+Y), column 0 the left edge; +Z is up and lengths
are millimetres: a tile is 40 mm, a piece 32 mm across. Each tile is a named box (``A1`` ... ``I9``) that carries its row, column and class (field, home, core,
centre) as ``chronos:*`` metadata, so any SGEO viewer, SPADRA included, can open the files and ask what a tile is.

    python -m applications.chronos.models3d --build            # write every .sgeo file into applications/chronos/assets/models/
    python -m applications.chronos.models3d --check            # rebuild in memory and compare with the files on disk

The game's server reads these files (see ``model3d.py``); where one is missing it builds the same document in memory, so the 3D view never depends on the files.
"""
from __future__ import annotations

import argparse
import math
import sys
import uuid
from pathlib import Path
from typing import Any, Iterable, Sequence

PITCH = 40.0                # one tile, in millimetres
TILE_GAP = 1.6              # the grout between two tiles
FRAME_W = 14.0              # width of the frame around the tiles
PLATE_H = 6.0               # the plate the tiles stand on
TILE_H = 3.0
TILE_TOP = PLATE_H + TILE_H # height of the playing surface
FRAME_H = TILE_TOP + 1.5    # the frame is a little proud of the tiles
PIECE_R = 16.0              # a piece is 32 mm across: four fifths of a tile
RING_R = 16.4
RING_H = 1.5
BODY_H = 13.0
RIM_IN = 12.4               # where the dish starts, measured from the axis
HOLE_R = 4.6
DISH_DEPTH = 3.4
PIT_FLOOR = 3.0

STYLES = ("rulebook", "dark")
SIZES = (9, 11, 13, 15)
HOME_ROWS = {9: 1, 11: 1, 13: 1, 15: 2}      # home ranks per side (see rules.deployment_rows)
KINDS = ("scout", "warden", "strategos", "cavalry")
SIDES = (0, 1)
STYLE_LABEL = {"rulebook": "Rulebook", "dark": "Dark"}
COLS = "ABCDEFGHIJKLMNO"
FORMAT = "chronos.models/1"

# ---------------------------------------------------------------------------------------------------------------------------------------- materials
def _linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgb(hex_colour: str, alpha: float = 1.0, glow: float = 0.0) -> list[float]:
    """A colour from sRGB hex to the linear RGB(A) a material stores; ``glow`` scales it for an emissive colour (alpha is dropped there)."""
    h = hex_colour.lstrip("#")
    lin = [_linear(int(h[i:i + 2], 16) / 255.0) for i in (0, 2, 4)]
    return [round(v * (glow if glow else 1.0), 5) for v in lin] if glow else [round(v, 5) for v in lin] + [alpha]


def _mat(colour: str, rough: float = 0.5, metal: float = 0.0, glow_colour: str | None = None, glow: float = 0.0) -> dict[str, Any]:
    return {"base_color": rgb(colour), "roughness": rough, "metallic": metal, "emissive": rgb(glow_colour or colour, glow=glow) if glow else [0.0, 0.0, 0.0]}


MATERIALS: dict[str, dict[str, dict[str, Any]]] = {
    "rulebook": {
        "tile": _mat("#eeeeee", .55), "tile_alt": _mat("#eeeeee", .55), "home": _mat("#101010", .5), "core": _mat("#d10a08", .5), "core_alt": _mat("#d10a08", .5),
        "centre": _mat("#7a1b1b", .5), "grout": _mat("#9a9a9a", .8), "frame": _mat("#e9e5e1", .6),
        "strip_0": _mat("#101010", .5), "strip_1": _mat("#101010", .5),
        "piece_body": _mat("#1c1c1c", .35), "ring_0": _mat("#d10b0b", .5), "ring_1": _mat("#d10b0b", .5), "ring_strategos": _mat("#d10b0b", .5),
        "dish_0": _mat("#0a74a8", .3), "dish_1": _mat("#ececec", .3), "hole": _mat("#040404", .9),
    },
    "dark": {
        "tile": _mat("#121417", .6), "tile_alt": _mat("#171a1e", .6), "home": _mat("#10141a", .6), "core": _mat("#102029", .5), "core_alt": _mat("#13262f", .5),
        "centre": _mat("#123a52", .4, 0.0, "#2aa8e0", .22), "grout": _mat("#07080a", .9), "frame": _mat("#1d2026", .45, .3),
        "strip_0": _mat("#0a8fd0", .4, 0.0, "#2aa8e0", .9), "strip_1": _mat("#d8201f", .4, 0.0, "#ff4b49", .9),
        "piece_body": _mat("#15181b", .3, .2), "ring_0": _mat("#2a9fd6", .4, 0.0, "#2a9fd6", .8), "ring_1": _mat("#f0f0f0", .4, 0.0, "#ffffff", .5),
        "ring_strategos": _mat("#e0b020", .35, .3, "#e0b020", .8),
        "dish_0": _mat("#0a79b0", .3, 0.0, "#0a79b0", .35), "dish_1": _mat("#d4d4d4", .3, 0.0, "#d4d4d4", .25), "hole": _mat("#000000", .9),
    },
}


def uid(*parts: object) -> str:
    """A stable id: the same name always gives the same document, so a rebuilt file differs from the old one only where the model changed."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "slai.chronos/" + "/".join(str(p) for p in parts)))


# ---------------------------------------------------------------------------------------------------------------------------------------- meshing
Tri = tuple[int, int, int]


class Mesh:
    """Triangles under construction. Faces are counter-clockwise seen from outside."""

    def __init__(self) -> None:
        self.v: list[tuple[float, float, float]] = []
        self.f: list[Tri] = []

    def add(self, p: Sequence[float]) -> int:
        self.v.append((float(p[0]), float(p[1]), float(p[2])))
        return len(self.v) - 1

    def tri(self, a: int, b: int, c: int) -> None:
        pa, pb, pc = self.v[a], self.v[b], self.v[c]
        ux, uy, uz, vx, vy, vz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2], pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
        if (uy * vz - uz * vy) ** 2 + (uz * vx - ux * vz) ** 2 + (ux * vy - uy * vx) ** 2 > 1e-12:      # a sliver on the axis of a lathe is no face
            self.f.append((a, b, c))

    def quad(self, a: int, b: int, c: int, d: int) -> None:
        self.tri(a, b, c)
        self.tri(a, c, d)

    @property
    def empty(self) -> bool:
        return not self.f


def lathe(profile: Sequence[tuple[float, float]], segments: int = 48) -> Mesh:
    """Turn a profile of ``(radius, height)`` points about the Z axis. The visible side is on the right-hand side of the direction the profile is walked in
    (a wall walked upwards faces outwards; a rim walked towards the axis faces up)."""
    m = Mesh()
    rings: list[list[int]] = []
    for r, z in profile:
        rings.append([m.add((r * math.cos(2 * math.pi * k / segments), r * math.sin(2 * math.pi * k / segments), z)) for k in range(segments)])
    for i in range(len(profile) - 1):
        for k in range(segments):
            k2 = (k + 1) % segments
            m.tri(rings[i][k], rings[i][k2], rings[i + 1][k])
            m.tri(rings[i][k2], rings[i + 1][k2], rings[i + 1][k])
    return m


def dish_profile(steps: int = 10) -> list[tuple[float, float]]:
    """The dish, from its rim to the hole: shallow near the rim, flat round the hole."""
    top = BODY_H
    out = []
    for i in range(steps + 1):
        t = i / steps                                  # 0 at the rim, 1 at the hole
        r = RIM_IN + (HOLE_R - RIM_IN) * t
        out.append((r, top - DISH_DEPTH * (1 - (1 - t) ** 2)))
    return out


def fin(outer: Mesh, inner: Mesh, centre_deg: float, span_deg: float, height: float, *, steps: int = 18, r_out: float = PIECE_R - 0.8, r_in: float = RIM_IN + 0.6) -> None:
    """A curved blade standing on the rim, from the angle ``centre - span/2`` to ``centre + span/2``. It is tallest and square at its clockwise end and tapers to
    nothing at the other: every fin of every piece leans the same way. ``outer`` takes the black faces, ``inner`` the coloured lining that carries the dish
    up the inside of the blade."""
    a0 = math.radians(centre_deg - span_deg / 2)
    a1 = math.radians(centre_deg + span_deg / 2)
    z0 = BODY_H
    cols = []
    for i in range(steps + 1):
        u = i / steps
        a = a0 + (a1 - a0) * u
        h = height * (1 - u) ** 1.7
        c, s = math.cos(a), math.sin(a)
        cols.append((outer.add((r_out * c, r_out * s, z0)), outer.add((r_out * c, r_out * s, z0 + h)), outer.add((r_in * c, r_in * s, z0 + h)),
                     inner.add((r_in * c, r_in * s, z0)), inner.add((r_in * c, r_in * s, z0 + h)), h))
    for i in range(steps):
        (ob0, ot0, it0, ib0, in0, _), (ob1, ot1, it1, ib1, in1, _) = cols[i], cols[i + 1]
        outer.quad(ob0, ob1, ot1, ot0)                 # the outer wall faces outwards
        outer.quad(ot0, ot1, it1, it0)                 # the top edge faces up
        inner.quad(ib0, in0, in1, ib1)                 # the lining faces the axis
    # the square end at the tall side: a flat wall facing the clockwise direction
    c0, s0 = math.cos(a0), math.sin(a0)
    outer.quad(outer.add((r_out * c0, r_out * s0, z0)), outer.add((r_out * c0, r_out * s0, z0 + height)),
               outer.add((r_in * c0, r_in * s0, z0 + height)), outer.add((r_in * c0, r_in * s0, z0)))


# Where each kind puts its fins: (centre angle in degrees, span, height). +Y is the front of the piece.
FINS: dict[str, list[tuple[float, float, float]]] = {
    "scout": [(90.0, 80.0, 9.5)],
    "warden": [(0.0, 76.0, 9.5), (180.0, 76.0, 9.5)],
    "strategos": [(90.0, 72.0, 16.0), (210.0, 72.0, 10.5), (330.0, 72.0, 10.5)],
    "cavalry": [(55.0, 44.0, 13.0), (125.0, 44.0, 13.0)],
}


def piece_parts(kind: str) -> dict[str, Mesh]:
    """The meshes of one piece, by the role of their material: ``ring``, ``body``, ``dish``, ``hole``."""
    if kind not in FINS:
        raise ValueError(f"unknown piece kind {kind!r}")
    ring = lathe([(0.0, 0.0), (RING_R, 0.0), (RING_R, RING_H), (PIECE_R, RING_H)])
    body = lathe([(PIECE_R, RING_H), (PIECE_R, BODY_H - 0.9), (PIECE_R - 0.8, BODY_H), (RIM_IN, BODY_H)])
    dish = lathe(dish_profile())
    hole = lathe([(HOLE_R, BODY_H - DISH_DEPTH), (HOLE_R, PIT_FLOOR), (0.0, PIT_FLOOR)])
    inner = Mesh()
    for centre, span, height in FINS[kind]:
        fin(body, inner, centre, span, height)
    for tri in inner.f:                                 # the lining belongs to the dish
        dish.f.append((tri[0] + len(dish.v), tri[1] + len(dish.v), tri[2] + len(dish.v)))
    dish.v.extend(inner.v)
    return {"ring": ring, "body": body, "dish": dish, "hole": hole}


# ---------------------------------------------------------------------------------------------------------------------------------------- documents
def _doc(name: str, key: str):
    from src.utils.sgeo import SGEODocument                     # imported late: the rest of this module needs no SLAI to be read
    return SGEODocument.new(name, unit="mm", document_id=uid(key))


def _materials(doc, style: str, names: Iterable[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for n in names:
        spec = MATERIALS[style][n]
        out[n] = doc.add_material(f"{STYLE_LABEL[style]} {n.replace('_', ' ')}", material_id=uid("material", style, n), **spec)
    return out


def tile_name(col: int, row: int) -> str:
    return f"{COLS[col]}{row + 1}"


def tile_class(size: int, row: int, col: int) -> str:
    mid = size // 2
    if row == mid and col == mid:
        return "centre"
    if abs(row - mid) <= 1 and abs(col - mid) <= 1:
        return "core"
    if row < HOME_ROWS[size] or row >= size - HOME_ROWS[size]:
        return "home"
    return "field"


def tile_centre(size: int, row: int, col: int) -> tuple[float, float]:
    """Millimetres from the middle of the board: column 0 is on the left (-X) and row 0 at the far edge (+Y)."""
    return (col - (size - 1) / 2) * PITCH, ((size - 1) / 2 - row) * PITCH


def add_board(doc, size: int, style: str, *, parent: str | None = None, key: str = "board") -> str:
    """The board of the given size as a group of named boxes; returns the group's id."""
    if size not in SIZES or style not in STYLES:
        raise ValueError("unknown board size or style")
    mats = _materials(doc, style, ("tile", "tile_alt", "home", "core", "core_alt", "centre", "grout", "frame", "strip_0", "strip_1"))
    span = size * PITCH
    root = doc.add_group(f"Chronos board {size}x{size} ({STYLE_LABEL[style]})", parent=parent, object_id=uid(key, "root"),
                         metadata={"chronos:role": "board", "chronos:size": size, "chronos:style": style, "chronos:pitch": PITCH, "chronos:surface_z": TILE_TOP,
                                   "chronos:frame": FRAME_W, "chronos:format": FORMAT, "chronos:row0": "+Y", "chronos:col0": "-X"})
    half = span / 2
    doc.add_box(width=span, depth=span, height=PLATE_H, center=(0, 0, PLATE_H / 2), parent=root, name="Plate", material=mats["grout"], object_id=uid(key, "plate"))
    outer = half + FRAME_W
    for nm, (cx, cy, w, d) in {"Frame far": (0, half + FRAME_W / 2, 2 * outer, FRAME_W), "Frame near": (0, -half - FRAME_W / 2, 2 * outer, FRAME_W),
                               "Frame left": (-half - FRAME_W / 2, 0, FRAME_W, span), "Frame right": (half + FRAME_W / 2, 0, FRAME_W, span)}.items():
        doc.add_box(width=w, depth=d, height=FRAME_H, center=(cx, cy, FRAME_H / 2), parent=root, name=nm, material=mats["frame"], object_id=uid(key, nm))
    side = PITCH - TILE_GAP
    for row in range(size):
        for col in range(size):
            cls = tile_class(size, row, col)
            alt = (row + col) % 2 == 1
            material = {"field": "tile_alt" if alt else "tile", "home": "home", "core": "core_alt" if alt else "core", "centre": "centre"}[cls]
            x, y = tile_centre(size, row, col)
            name = tile_name(col, row)
            tid = doc.add_box(width=side, depth=side, height=TILE_H, center=(x, y, PLATE_H + TILE_H / 2), parent=root, name=name, material=mats[material], object_id=uid(key, "tile", name))
            doc.attach_semantics(tid, {"role": "tile", "tile": name, "row": row, "col": col, "class": cls, "index": row * size + col}, namespace="chronos")
    if style == "dark":                                   # glowing lines along the outer edge of each home row: blue for Player 1 (far), red for Player 2 (near)
        for n, sign, mat in ((0, 1, "strip_0"), (1, -1, "strip_1")):
            doc.add_box(width=span - TILE_GAP, depth=1.4, height=0.6, center=(0, sign * (half - 1.5), TILE_TOP + 0.3), parent=root, name=f"Home edge {n + 1}",
                        material=mats[mat], object_id=uid(key, "edge", n))
    return root


def add_piece(doc, kind: str, side: int, style: str, *, parent: str | None = None, key: str = "piece", position=(0.0, 0.0, 0.0), turn_deg: float = 0.0,
              mats: dict[str, str] | None = None) -> str:
    """One piece as a group of meshes standing on its own origin and facing +Y (``turn_deg`` turns it about the vertical)."""
    mats = mats or _materials(doc, style, ("piece_body", "ring_0", "ring_1", "ring_strategos", "dish_0", "dish_1", "hole"))
    name = f"{kind.capitalize()} ({'Player 1' if side == 0 else 'Player 2'})"
    a = math.radians(turn_deg)
    c, s = math.cos(a), math.sin(a)
    transform = [c, -s, 0.0, position[0], s, c, 0.0, position[1], 0.0, 0.0, 1.0, position[2], 0.0, 0.0, 0.0, 1.0]
    g = doc.add_group(name, parent=parent, transform=transform, object_id=uid(key, "group"),
                      metadata={"chronos:role": "piece", "chronos:kind": kind, "chronos:side": side, "chronos:style": style, "chronos:forward": "+Y",
                                "chronos:radius": PIECE_R, "chronos:height": BODY_H, "chronos:format": FORMAT})
    ring_key = "ring_strategos" if kind == "strategos" and style == "dark" else f"ring_{side}"
    roles = {"ring": ring_key, "body": "piece_body", "dish": f"dish_{side}", "hole": "hole"}
    for role, mesh in piece_parts(kind).items():
        if mesh.empty:
            continue
        doc.add_mesh([list(p) for p in mesh.v], [list(f) for f in mesh.f], parent=g, name=f"{name} {role}", material=mats[roles[role]], object_id=uid(key, role))
    return g


def build_board_doc(size: int, style: str):
    doc = _doc(f"Chronos board {size}x{size} ({STYLE_LABEL[style]})", f"board/{style}/{size}")
    add_board(doc, size, style, key=f"board/{style}/{size}")
    return doc


def build_pieces_doc(style: str):
    """All eight pieces on one tray: Player 1 in the back row, Player 2 in the front, Scout / Warden / Strategos / Cavalry from left to right."""
    doc = _doc(f"Chronos pieces ({STYLE_LABEL[style]})", f"pieces/{style}")
    root = doc.add_group(f"Chronos pieces ({STYLE_LABEL[style]})", object_id=uid("pieces", style, "root"),
                         metadata={"chronos:role": "pieces", "chronos:style": style, "chronos:format": FORMAT})
    mats = _materials(doc, style, ("piece_body", "ring_0", "ring_1", "ring_strategos", "dish_0", "dish_1", "hole"))
    for side in SIDES:
        for i, kind in enumerate(KINDS):
            add_piece(doc, kind, side, style, parent=root, key=f"pieces/{style}/{kind}/{side}", position=((i - (len(KINDS) - 1) / 2) * 50.0, (0.5 - side) * 60.0, 0.0), mats=mats)
    return doc


def build_setup_doc(style: str, size: int = 9):
    """The board with every piece on its starting tile, as in the rulebook's set-up picture (Player 1 on the far edge facing the near edge)."""
    doc = _doc(f"Chronos set-up ({STYLE_LABEL[style]})", f"setup/{style}/{size}")
    root = doc.add_group(f"Chronos set-up ({STYLE_LABEL[style]})", object_id=uid("setup", style, "root"),
                         metadata={"chronos:role": "setup", "chronos:style": style, "chronos:size": size, "chronos:format": FORMAT})
    add_board(doc, size, style, parent=root, key=f"setup/{style}/board")
    mats = _materials(doc, style, ("piece_body", "ring_0", "ring_1", "ring_strategos", "dish_0", "dish_1", "hole"))
    from applications.chronos import rules as R
    rules = R.Rules(size=size)                                       # the Classic army (six Scouts, no Cavalry) in the full army of the board
    kinds = [KINDS[k] for k in R.army_kinds(rules.capacity, *R.CLASSIC_ARMY)]
    for side in SIDES:
        for k, (kind, tile) in enumerate(zip(kinds, R.formation_tiles(rules, side, "classic", R.CLASSIC_ARMY))):
            row, col = divmod(tile, size)
            x, y = tile_centre(size, row, col)
            piece = add_piece(doc, kind, side, style, parent=root, key=f"setup/{style}/{side}/{k}", position=(x, y, TILE_TOP), turn_deg=180.0 if side == 0 else 0.0, mats=mats)
            doc.attach_semantics(piece, {"id": R.piece_id(side * rules.capacity + k, rules.capacity), "tile": tile_name(col, row)}, namespace="chronos")
    return doc


def files() -> dict[str, Any]:
    """Every file this module writes, by name, as a function that builds its document."""
    out: dict[str, Any] = {}
    for style in STYLES:
        out[f"chronos_pieces_{style}.sgeo"] = lambda style=style: build_pieces_doc(style)
        out[f"chronos_setup_{style}.sgeo"] = lambda style=style: build_setup_doc(style)
        for size in SIZES:
            out[f"chronos_board_{style}_{size}.sgeo"] = lambda style=style, size=size: build_board_doc(size, style)
    return out


def default_dir() -> Path:
    return Path(__file__).resolve().parent / "assets" / "models"


def build(directory: Path | None = None, *, only: Iterable[str] | None = None) -> list[Path]:
    directory = directory or default_dir()
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    wanted = set(only) if only else None
    for name, make in files().items():
        if wanted and name not in wanted:
            continue
        doc = make()
        doc.validate().raise_for_errors()
        path = directory / name
        doc.save(str(path), overwrite=True)
        written.append(path)
    return written


def check(directory: Path | None = None) -> list[str]:
    """Problems found in the files on disk: missing, unreadable, or not the model this code would build now."""
    from src.utils.sgeo import SGEODocument
    directory = directory or default_dir()
    problems: list[str] = []
    for name, make in files().items():
        path = directory / name
        if not path.is_file():
            problems.append(f"{name}: missing")
            continue
        try:
            with SGEODocument.open(str(path)) as on_disk:
                on_disk.validate().raise_for_errors()
                fresh = make()
                if on_disk.count() != fresh.count():
                    problems.append(f"{name}: {on_disk.count()} objects on disk, {fresh.count()} in the current model")
        except Exception as error:                         # noqa: BLE001 - the message names the file and the damage
            problems.append(f"{name}: {type(error).__name__}: {error}")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m applications.chronos.models3d", description="Write or check the Chronos board and piece models (.sgeo).")
    parser.add_argument("--build", action="store_true", help="write every model file")
    parser.add_argument("--check", action="store_true", help="check the files on disk against the current model")
    parser.add_argument("--out", type=Path, default=None, help=f"folder to write to or check (default {default_dir()})")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if args.build:
        for path in build(args.out):
            print("wrote", path)
    if args.check or not args.build:
        issues = check(args.out)
        for line in issues:
            print("PROBLEM", line)
        print("models ok" if not issues else f"{len(issues)} problem(s)")
        return 1 if issues else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
