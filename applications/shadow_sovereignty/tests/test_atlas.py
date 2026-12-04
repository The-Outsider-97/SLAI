"""The real source atlas: skipped when the map data is not installed."""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from applications.shadow_sovereignty.atlas import build_world, load_atlas

CANDIDATES = [Path(__file__).resolve().parents[1] / "data", Path(__file__).resolve().parents[1] / "dist" / "assets"]
DATA = next((p for p in CANDIDATES if (p / "geography.json").exists()), None)


@unittest.skipIf(DATA is None, "map data not installed")
class RealAtlas(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.atlas = load_atlas(DATA)
        cls.world = build_world(cls.atlas)

    def test_every_cell_has_an_owner_of_the_right_kind(self) -> None:
        w = self.world
        self.assertTrue((w.owners > 0).all())
        types = {f["id"]: f["type"] for f in w.features.values()}
        self.assertTrue(all(types[int(i)] == "ocean" for i in np.unique(w.owners[~w.land])))
        self.assertTrue(all(types[int(i)] == "country" for i in np.unique(w.owners[w.land])))

    def test_landmasses_cover_land_only(self) -> None:
        w = self.world
        self.assertTrue((w.landmass[~w.land] == 0).all())
        self.assertGreater(len(self.atlas.landmasses()), 300)

    def test_hydrology_is_in_the_baseline_and_related(self) -> None:
        vectors = [f for f in self.world.features.values() if f.get("geometry")]
        self.assertEqual(len(vectors), len(self.atlas.hydrology))
        self.assertTrue(all("relatedRegions" in f for f in vectors))
        self.assertGreater(self.world.next_id, 50000)

    def test_unrestricted_merge_on_real_islands(self) -> None:
        w = self.world
        by = {}
        for fid, n in sorted(((f["id"], int((w.owners == f["id"]).sum())) for f in w.active() if f["type"] == "country"), key=lambda t: t[1]):
            by[fid] = n
        a, b = list(by)[0], list(by)[-1]
        p = w.merge([a, b], "Test union")
        w.commit(p)
        self.assertEqual(int((w.owners == p.info["target"]).sum()), by[a] + by[b])


if __name__ == "__main__":
    unittest.main()
