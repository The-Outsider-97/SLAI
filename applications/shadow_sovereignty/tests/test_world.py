"""The world model on a small synthetic map: unrestricted political merges, island assignment, detaching, history and the ownership invariants."""
from __future__ import annotations

import unittest

import numpy as np

from applications.tools.errors import BadRequest, Conflict, DependencyMissing, NotFound
from applications.shadow_sovereignty.world import World

W, H = 12, 6
GRID = [[1] * 12,
        [1, 2, 2, 1, 3, 3, 1, 4, 4, 5, 5, 1],
        [1, 2, 2, 1, 3, 3, 1, 4, 4, 5, 5, 1],
        [1] * 12, [1] * 12, [1] * 12]
LANDMASS = [[0] * 12,
            [0, 1, 1, 0, 2, 2, 0, 3, 3, 3, 3, 0],
            [0, 1, 1, 0, 2, 2, 0, 3, 3, 3, 3, 0],
            [0] * 12, [0] * 12, [0] * 12]


def feature(i: int, type_: str, name: str) -> dict:
    return {"id": i, "key": f"k{i}", "type": type_, "name": name, "description": "", "visible": True, "labels": True, "deleted": False,
            "status": "verified", "parents": []}


def make(**kwargs) -> World:
    owners = np.array(GRID, dtype=np.uint32).ravel()
    feats = [feature(1, "ocean", "Sea"), feature(2, "country", "Alpha"), feature(3, "country", "Beta"), feature(4, "country", "Gamma"),
             feature(5, "country", "Delta")]
    return World("test", W, H, owners != 1, np.array(LANDMASS, dtype=np.uint32).ravel(), owners, feats, **kwargs)


def cell(x: int, y: int) -> int:
    return y * W + x


class Merge(unittest.TestCase):
    def test_islands_that_do_not_touch_can_be_united(self) -> None:
        w = make()
        p = w.merge([2, 3], "Archipelago")
        self.assertFalse(p.info["contiguous"])
        self.assertEqual(p.info["parts"], 2)
        self.assertTrue(any("separate parts" in m for m in p.warnings))
        w.commit(p)
        target = p.info["target"]
        self.assertEqual(w.feature(target)["name"], "Archipelago")
        self.assertEqual(w.feature(target)["parents"], [2, 3])
        self.assertEqual(int((w.owners == target).sum()), 8)
        self.assertEqual({int(v) for v in w.owners[[cell(1, 1), cell(4, 1)]]}, {target})
        self.assertEqual(len(w.parts(target)), 2)

    def test_adjacent_territories_unite_into_one_part(self) -> None:
        w = make()
        p = w.merge([4, 5], "Gammadelta")
        self.assertTrue(p.info["contiguous"])
        self.assertEqual(p.info["parts"], 1)
        self.assertFalse(any("separate parts" in m for m in p.warnings))

    def test_keep_absorbs_into_existing_identity(self) -> None:
        w = make()
        w.commit(w.merge([2, 3, 4], keep=2))
        self.assertEqual(w.feature(2)["name"], "Alpha")
        self.assertEqual(w.feature(2)["parents"], [3, 4])
        self.assertEqual(int((w.owners == 2).sum()), 12)
        self.assertNotIn(3, [f["id"] for f in w.active()])
        self.assertNotIn(4, [f["id"] for f in w.active()])

    def test_default_name_comes_from_largest_named_territory(self) -> None:
        w = make()
        p = w.merge([2, 3, 4])
        self.assertIn("after the largest", " ".join(p.warnings))
        self.assertTrue(p.changed[p.info["target"]]["name"] in {"Alpha", "Beta", "Gamma"})

    def test_rejections(self) -> None:
        w = make()
        with self.assertRaises(BadRequest):
            w.merge([2])
        with self.assertRaises(BadRequest):
            w.merge([2, 1])                                                   # a country with an ocean
        with self.assertRaises(BadRequest):
            w.merge([2, 3], keep=4)
        with self.assertRaises((BadRequest, NotFound)):
            w.merge([2, 99])
        with self.assertRaises(BadRequest):
            w.merge([2, True])  # type: ignore[list-item]

    def test_ownership_stays_a_partition_of_land_and_water(self) -> None:
        w = make()
        w.commit(w.merge([2, 3, 4, 5], "All"))
        self.assertTrue((w.owners[~w.land] == 1).all())
        self.assertTrue((w.owners[w.land] != 1).all())


class Assign(unittest.TestCase):
    def test_islands_go_to_one_country(self) -> None:
        w = make()
        p = w.assign([1, 2], target=4)
        w.commit(p)
        self.assertEqual(int((w.owners == 4).sum()), 12)
        self.assertEqual(int((w.owners == 2).sum()), 0)
        self.assertEqual(int((w.owners == 3).sum()), 0)
        self.assertTrue(w.feature(2).get("retired"))
        self.assertEqual(w.feature(4)["parents"], [2, 3])

    def test_new_country_from_a_shared_landmass_leaves_the_other_owner(self) -> None:
        w = make()
        p = w.assign([3], name="Mainland")                                  # landmass 3 holds Gamma and Delta together
        w.commit(p)
        target = p.info["target"]
        self.assertEqual(int((w.owners == target).sum()), 8)
        self.assertEqual({r["id"] for r in p.info["sources"]}, {4, 5})

    def test_partial_move_keeps_the_source(self) -> None:
        w = make()
        w.commit(w.merge([2, 3], keep=2))                                   # Alpha is now two islands
        p = w.assign([2], target=4)                                         # move only island 2's cells
        w.commit(p)
        self.assertEqual(int((w.owners == 2).sum()), 4)
        self.assertEqual(int((w.owners == 4).sum()), 8)

    def test_noop_and_ocean_target_are_refused(self) -> None:
        w = make()
        with self.assertRaises(BadRequest):
            w.assign([1], target=2)                                         # already Alpha's
        with self.assertRaises(BadRequest):
            w.assign([1], target=1)                                         # an ocean cannot own land
        with self.assertRaises(BadRequest):
            w.assign([])


class Detach(unittest.TestCase):
    def test_a_part_becomes_its_own_country(self) -> None:
        w = make()
        w.commit(w.merge([2, 3], keep=2))
        p = w.detach(2, [cell(4, 1)], name="Beta again")
        w.commit(p)
        self.assertEqual(int((w.owners == 2).sum()), 4)
        self.assertEqual(int((w.owners == p.info["target"]).sum()), 4)

    def test_detaching_everything_or_water_is_refused(self) -> None:
        w = make()
        w.commit(w.merge([2, 3], keep=2))
        with self.assertRaises(BadRequest):
            w.detach(2, [cell(1, 1), cell(4, 1)])
        with self.assertRaises(BadRequest):
            w.detach(2, [cell(0, 0)])


class History(unittest.TestCase):
    def test_undo_and_redo_restore_cells_and_records(self) -> None:
        w = make()
        before = w.owners.copy()
        p = w.merge([2, 3, 4], "Union")
        w.commit(p)
        after = w.owners.copy()
        w.travel(-1)
        self.assertTrue((w.owners == before).all())
        self.assertNotIn(p.info["target"], w.features)
        self.assertEqual(w.next_id, 6)
        w.travel(1)
        self.assertTrue((w.owners == after).all())
        self.assertEqual(w.feature(p.info["target"])["name"], "Union")
        with self.assertRaises(BadRequest):
            w.travel(1)

    def test_stale_proposals_are_refused(self) -> None:
        w = make()
        p, q = w.merge([2, 3]), w.merge([4, 5])
        w.commit(p)
        with self.assertRaises(Conflict):
            w.commit(q)

    def test_a_new_change_clears_redo(self) -> None:
        w = make()
        w.commit(w.merge([2, 3]))
        w.travel(-1)
        w.commit(w.merge([4, 5]))
        with self.assertRaises(BadRequest):
            w.travel(1)

    def test_reset_restores_the_original_world_and_can_be_undone(self) -> None:
        w = make()
        base = w.owners.copy()
        w.commit(w.merge([2, 3, 4], "Union"))
        after = w.owners.copy()
        p = w.reset()
        self.assertTrue(p.reload)
        w.commit(p)
        self.assertTrue((w.owners == base).all())
        self.assertEqual({f["id"] for f in w.active()}, {1, 2, 3, 4, 5})
        w.travel(-1)
        self.assertTrue((w.owners == after).all())

    def test_lineage_reset(self) -> None:
        w = make()
        p = w.merge([2, 3], "Union")
        w.commit(p)
        w.commit(w.reset(p.info["target"]))
        self.assertEqual({f["id"] for f in w.active()}, {1, 2, 3, 4, 5})

    def test_history_is_bounded(self) -> None:
        w = make(history_limit=2)
        for n in ("a", "b", "c"):
            w.commit(w.properties(2, {"name": n}))
        self.assertEqual(len(w.history), 2)


class Properties(unittest.TestCase):
    def test_rename_and_validation(self) -> None:
        w = make()
        w.commit(w.properties(2, {"name": "  Alphaland ", "color": "#aabbcc", "description": "x"}))
        self.assertEqual(w.feature(2)["name"], "Alphaland")
        for bad in ({"name": "x" * 101}, {"color": "red"}, {"visible": "yes"}, {"status": "authored"}, {"name": "a\nb"}):
            with self.assertRaises(BadRequest):
                w.properties(2, bad)

    def test_territorial_ownership_cannot_be_deleted(self) -> None:
        with self.assertRaises(BadRequest):
            make().remove(2)


class Stats(unittest.TestCase):
    def test_area_centroid_and_parts(self) -> None:
        w = make()
        s = w.stats([2, 3])
        self.assertEqual(s[2]["cells"], 4)
        self.assertGreater(s[2]["area"], 0)
        self.assertEqual(len(s[2]["centroid"]), 2)
        self.assertLess(s[2]["centroid"][0], s[3]["centroid"][0])
        self.assertEqual(len(w.parts(2)), 1)
        self.assertEqual(w.continents_of(4), {3: 4})

    def test_total_area_is_the_whole_planet(self) -> None:
        w = make()
        self.assertAlmostEqual(sum(v["area"] for v in w.stats().values()), 1.0, places=9)


class Vectors(unittest.TestCase):
    ring = [[-150, 40], [-120, 40], [-120, 10], [-150, 10]]

    def test_the_agent_is_required(self) -> None:
        with self.assertRaises(DependencyMissing):
            make().vector("city", self.ring, {"name": "Port"})

    def test_agent_verdict_is_honoured(self) -> None:
        def refuse(kind: str, pts: list) -> None:
            raise BadRequest("The spatial agent rejected the geometry.")
        with self.assertRaises(BadRequest):
            make(geometry_check=refuse).vector("city", self.ring, {"name": "Port"})

    def test_creates_and_relates_to_countries(self) -> None:
        seen = []
        w = make(geometry_check=lambda kind, pts: seen.append(kind))        # test double standing in for the agent
        p = w.vector("tribal", [[-160, 60], [-80, 60], [-80, -60], [-160, -60]], {"name": "Lands"})
        w.commit(p)
        self.assertEqual(seen, ["tribal"])
        rec = w.feature(p.created[0])
        self.assertEqual(rec["type"], "tribal")
        self.assertEqual(rec["status"], "authored")
        self.assertTrue(rec["relatedRegions"])


class Project(unittest.TestCase):
    def test_export_import_round_trip(self) -> None:
        a = make()
        a.commit(a.merge([2, 3], "Union"))
        data = a.export()
        b = make()
        p = b.import_project(data)
        b.commit(p)
        self.assertTrue((b.owners == a.owners).all())
        self.assertEqual({f["id"]: f["name"] for f in b.active()}, {f["id"]: f["name"] for f in a.active()})
        self.assertGreaterEqual(b.next_id, a.next_id)

    def test_foreign_projects_are_refused(self) -> None:
        w = make()
        data = w.export()
        for change in ({"dataset": "other"}, {"width": 5}, {"schemaVersion": 9}):
            with self.assertRaises(BadRequest):
                w.import_project(data | change)

    def test_name_backup_from_the_original_editor(self) -> None:
        w = make()
        w.commit(w.rename_all({"k2": "Alpha Prime", "unknown": "x"}))
        self.assertEqual(w.feature(2)["name"], "Alpha Prime")
        with self.assertRaises(BadRequest):
            w.rename_all({"unknown": "x"})


if __name__ == "__main__":
    unittest.main()
