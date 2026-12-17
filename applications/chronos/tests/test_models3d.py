"""The 3D models: the ``.sgeo`` files are built from code, reloaded, flattened into the packs the browser draws, and checked against the board they stand for."""
from __future__ import annotations

import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any

from applications.chronos import model3d as M3
from applications.chronos import models3d as M
from applications.chronos import rules as R
from applications.chronos.preferences import DEFAULTS, PREF_SCHEMA
from applications.chronos.tests.support import ROOT  # noqa: F401  (activates the SLAI checkout: ``src.utils.sgeo``)


def parts_of(pack: dict[str, Any]) -> list[dict[str, Any]]:
    return pack["parts"] if pack["kind"] == "board" else [p for e in pack["pieces"].values() for p in e["parts"]]


_BUILD: dict[str, Any] = {}


def build_once() -> Path:
    """Build every file once for the whole module (about 25 seconds), in a folder that lives until the process ends."""
    if "dir" not in _BUILD:
        tmp = tempfile.TemporaryDirectory()
        _BUILD["tmp"] = tmp
        _BUILD["dir"] = Path(tmp.name)
        M.build(_BUILD["dir"])
    return _BUILD["dir"]


class Built(unittest.TestCase):
    """The shared build, as ``self.dir``."""
    dir: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = build_once()


class TestFiles(Built):
    def test_every_style_has_a_board_per_size_the_pieces_and_a_set_up(self) -> None:
        names = {p.name for p in self.dir.glob("*.sgeo")}
        want = {f"chronos_board_{s}_{n}.sgeo" for s in M.STYLES for n in R.SIZES} | {f"chronos_pieces_{s}.sgeo" for s in M.STYLES} | {f"chronos_setup_{s}.sgeo" for s in M.STYLES}
        self.assertEqual(names, want)
        self.assertEqual(M.STYLES, ("rulebook", "dark"))

    def test_the_files_on_disk_are_what_the_code_builds_now(self) -> None:
        self.assertEqual(M.check(self.dir), [])

    def test_a_missing_file_is_reported(self) -> None:
        (self.dir / "chronos_pieces_dark.sgeo").rename(self.dir / "x.tmp")
        try:
            self.assertTrue(any("chronos_pieces_dark.sgeo" in problem for problem in M.check(self.dir)))
        finally:
            (self.dir / "x.tmp").rename(self.dir / "chronos_pieces_dark.sgeo")

    def test_the_files_shipped_with_the_game_are_current(self) -> None:
        self.assertEqual(M.check(), [])


class TestBoardPack(Built):
    def test_tiles_match_the_rules_on_every_size_and_style(self) -> None:
        for style in M.STYLES:
            for size in R.SIZES:
                pack = M3.board_pack(style, size, self.dir)
                with self.subTest(style=style, size=size):
                    self.assertEqual(pack["source"], "file")
                    self.assertEqual(len(pack["tiles"]), size * size)
                    counts = Counter(t["class"] for t in pack["tiles"])
                    self.assertEqual(counts, Counter({"centre": 1, "core": 8, "home": 2 * size * M.HOME_ROWS[size], "field": size * size - 9 - 2 * size * M.HOME_ROWS[size]}))
                    by = {(t["row"], t["col"]): t for t in pack["tiles"]}
                    mid = size // 2
                    self.assertEqual(by[(mid, mid)]["class"], "centre")
                    self.assertTrue(all(by[(h, c)]["class"] == by[(size - 1 - h, c)]["class"] == "home" for c in range(size) for h in range(M.HOME_ROWS[size])))
                    self.assertEqual(by[(0, 0)]["name"], "A1")
                    self.assertEqual(by[(size - 1, size - 1)]["name"], f"{'ABCDEFGHIJKLMNO'[size - 1]}{size}")

    def test_the_board_is_in_tile_units_centred_and_the_surface_is_above_the_plate(self) -> None:
        pack = M3.board_pack("rulebook", 9, self.dir)
        self.assertEqual(pack["unit"], "tile")
        xs = [v for p in pack["parts"] for v in p["positions"][0::3]]
        ys = [v for p in pack["parts"] for v in p["positions"][1::3]]
        half = 4.5 + pack["frame"]
        for lo, hi in ((min(xs), max(xs)), (min(ys), max(ys))):
            self.assertAlmostEqual(lo, -half, places=2)
            self.assertAlmostEqual(hi, half, places=2)
        self.assertGreater(pack["surfaceZ"], 0.1)

    def test_the_two_styles_differ_in_colour_only_where_the_pdf_and_the_dark_board_do(self) -> None:
        rule, dark = M3.board_pack("rulebook", 9, self.dir), M3.board_pack("dark", 9, self.dir)
        self.assertEqual(len(rule["tiles"]), len(dark["tiles"]))
        self.assertNotEqual(rule["materials"], dark["materials"])
        def tile_colours(pack: dict[str, Any]) -> list[float]:
            return [sum(m["color"][:3]) / 3 for m in pack["materials"].values()]
        self.assertGreater(max(tile_colours(rule)), max(tile_colours(dark)), "the rulebook board has white tiles")

    def test_a_pack_is_built_in_memory_when_the_file_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as empty:
            built = M3.board_pack("dark", 9, Path(empty))
        self.assertEqual(built["source"], "built")
        from_file = M3.board_pack("dark", 9, self.dir)
        self.assertEqual({k: v for k, v in built.items() if k != "source"}, {k: v for k, v in from_file.items() if k != "source"})

    def test_an_unknown_style_or_size_is_refused(self) -> None:
        with self.assertRaises(M3.ModelError):
            M3.board_pack("neon", 9, self.dir)
        with self.assertRaises(M3.ModelError):
            M3.board_pack("dark", 10, self.dir)


class TestPiecesPack(Built):
    def test_six_pieces_each_with_geometry_and_a_height(self) -> None:
        for style in M.STYLES:
            pack = M3.pieces_pack(style, self.dir)
            with self.subTest(style=style):
                self.assertEqual(set(pack["pieces"]), {f"{k}:{s}" for k in M.KINDS for s in M.SIDES})
                self.assertAlmostEqual(pack["radius"], 0.4, places=3)
                for key, entry in pack["pieces"].items():
                    self.assertTrue(entry["parts"], key)
                    self.assertGreater(entry["top"], pack["height"], f"{key}: fins stand above the disc")

    def test_the_strategos_stands_taller_than_a_scout_and_a_warden(self) -> None:
        pack = M3.pieces_pack("rulebook", self.dir)
        for side in M.SIDES:
            self.assertGreater(pack["pieces"][f"strategos:{side}"]["top"], pack["pieces"][f"warden:{side}"]["top"])
            self.assertGreaterEqual(pack["pieces"][f"warden:{side}"]["top"], pack["pieces"][f"scout:{side}"]["top"] - 1e-9)

    def test_the_sides_are_blue_and_white(self) -> None:
        pack = M3.pieces_pack("rulebook", self.dir)
        blue, white = pack["materials"]["dish_0"]["color"], pack["materials"]["dish_1"]["color"]
        self.assertGreater(blue[2], blue[0] * 2)
        self.assertGreater(min(white[:3]), 0.5)

    def test_pieces_stand_on_their_own_origin(self) -> None:
        pack = M3.pieces_pack("dark", self.dir)
        for key, entry in pack["pieces"].items():
            zs = [v for p in entry["parts"] for v in p["positions"][2::3]]
            xs = [v for p in entry["parts"] for v in p["positions"][0::3]]
            ys = [v for p in entry["parts"] for v in p["positions"][1::3]]
            with self.subTest(piece=key):
                self.assertGreaterEqual(min(zs), -1e-6)
                self.assertLess(max(math.hypot(x, y) for x, y in zip(xs, ys)), pack["radius"] * 1.1)


class TestMeshes(Built):
    def test_normals_are_unit_and_triangles_wind_the_way_their_normals_face(self) -> None:
        for pack in (M3.board_pack("dark", 9, self.dir), M3.board_pack("rulebook", 9, self.dir), M3.pieces_pack("dark", self.dir), M3.pieces_pack("rulebook", self.dir)):
            wrong = total = 0
            for part in parts_of(pack):
                pos, nor, idx = part["positions"], part["normals"], part["indices"]
                self.assertEqual(len(pos), len(nor))
                self.assertEqual(len(idx) % 3, 0)
                self.assertLess(max(idx), len(pos) // 3)
                for i in range(0, len(nor), 3):
                    self.assertAlmostEqual(math.sqrt(sum(c * c for c in nor[i:i + 3])), 1.0, places=2)
                for t in range(0, len(idx), 3):
                    a, b, c = idx[t:t + 3]
                    p, q, r = (pos[k * 3:k * 3 + 3] for k in (a, b, c))
                    u, v = [q[i] - p[i] for i in range(3)], [r[i] - p[i] for i in range(3)]
                    g = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
                    n = [sum(nor[k * 3 + i] for k in (a, b, c)) for i in range(3)]
                    total += 1
                    wrong += sum(g[i] * n[i] for i in range(3)) < -1e-12
            self.assertGreater(total, 100)
            self.assertEqual(wrong, 0, f"{pack['kind']} {pack['style']}: triangles wound against their normals")

    def test_every_part_names_a_material_the_pack_carries(self) -> None:
        for pack in (M3.board_pack("dark", 9, self.dir), M3.pieces_pack("rulebook", self.dir)):
            for part in parts_of(pack):
                self.assertIn(part["material"], pack["materials"])

    def test_the_packs_stay_small_enough_to_send(self) -> None:
        import json
        self.assertLess(len(json.dumps(M3.pieces_pack("dark", self.dir))), 1_600_000)
        self.assertLess(len(json.dumps(M3.board_pack("dark", 13, self.dir))), 400_000)

    def test_smoothing_keeps_hard_edges_and_rounds_soft_ones(self) -> None:
        # two triangles meeting at 90 degrees keep two normals; at 10 degrees they share one
        flat = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
        pos, nor, idx = M3.smooth(flat, [(0, 1, 2), (3, 5, 4)])
        self.assertGreater(len(pos) // 3, 4)
        t = math.radians(10)
        soft = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, -math.cos(t), math.sin(t))]
        pos2, _, _ = M3.smooth(soft, [(0, 1, 2), (3, 5, 4)])
        self.assertEqual(len(pos2) // 3, 4)


class TestPreferences(unittest.TestCase):
    def test_defaults_keep_the_flat_dark_board_with_letters(self) -> None:
        self.assertEqual((DEFAULTS["view"], DEFAULTS["board_style"], DEFAULTS["piece_labels"]), ("2d", "dark", True))

    def test_only_known_values_are_accepted(self) -> None:
        for key, good, bad in (("view", "3d", "4d"), ("board_style", "rulebook", "neon"), ("piece_labels", False, "yes")):
            pref = PREF_SCHEMA[key]
            self.assertEqual(pref.check(good), good)
            with self.assertRaises(ValueError):
                pref.check(bad)


if __name__ == "__main__":
    unittest.main()
