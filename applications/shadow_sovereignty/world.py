"""The world: one ownership partition of the 2028 × 1014 source grid, the features that own it, and the history of changes to both.

Every cell belongs to exactly one *territory* (a ``country`` on land, an ``ocean`` region on water); vector features (rivers, lakes, cities,
towns, tribal territories) sit on top as longitude/latitude geometry. Because ownership is a partition of cells, a country is simply the set of
cells it owns: it can be one landmass, an archipelago or a country with exclaves, and uniting territories never needs them to touch.

Nothing here changes the world by itself. Each operation returns a :class:`Proposal` (the new ownership as a patch, the records that change,
warnings, and operation-specific analysis); :meth:`World.commit` applies a proposal that is still current. Undo and redo replay the stored patches.
The immutable land mask is what keeps countries on land and oceans on water.
"""
from __future__ import annotations

import copy
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..tools.errors import BadRequest, Conflict, DependencyMissing, NotFound
from . import geometry as G

TERRITORY = ("country", "ocean")
VECTOR = ("river", "lake", "city", "town", "tribal")
TYPES = TERRITORY + VECTOR
STATUSES = ("candidate", "verified", "authored")
COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")
OCEAN_COLOR = "#568aaa"
GeometryCheck = Callable[[str, list[list[float]]], None]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Proposal:
    """A computed, not yet applied change. ``changed`` holds the full new record of every feature the change touches."""

    token: str
    label: str
    base_revision: int
    owners: np.ndarray
    next_id: int
    changed: dict[int, dict[str, Any]]
    before: dict[int, dict[str, Any] | None]
    cells: list[list[int]]
    created: list[int]
    warnings: list[str]
    info: dict[str, Any] = field(default_factory=dict)
    reload: bool = False                          # the client should reload the whole world (restore, import) instead of patching

    def summary(self) -> dict[str, Any]:
        return {"token": self.token, "label": self.label, "baseRevision": self.base_revision, "created": self.created, "warnings": self.warnings,
                "patch": self.cells, "features": list(self.changed.values()), "info": self.info, "reload": self.reload,
                "cellsChanged": sum(r[1] for r in self.cells)}


class _Draft:
    """Scratch space for one operation: a private copy of ownership and copy-on-write feature records."""

    def __init__(self, world: "World") -> None:
        self.world, self.owners, self.next = world, world.owners.copy(), world.next_id
        self.changed: dict[int, dict[str, Any]] = {}
        self.created: list[int] = []
        self.warnings: list[str] = []
        self.info: dict[str, Any] = {}

    def get(self, fid: int) -> dict[str, Any]:
        return self.changed.get(fid) or self.world.feature(fid)

    def edit(self, fid: int) -> dict[str, Any]:
        if fid not in self.changed:
            self.changed[fid] = copy.deepcopy(self.world.feature(fid))
        return self.changed[fid]

    def new(self, type_: str, name: str, **extra: Any) -> dict[str, Any]:
        if self.next > G.MAX_ID:
            raise BadRequest("Feature id capacity reached.")
        rec = {"id": self.next, "key": uuid.uuid4().hex, "type": type_, "name": name.strip(), "description": "", "visible": True, "labels": True,
               "deleted": False, "status": "authored", "parents": [], **extra}
        self.next += 1
        self.changed[rec["id"]] = rec
        self.created.append(rec["id"])
        return rec


class World:
    def __init__(self, dataset: str, w: int, h: int, land: np.ndarray, landmass: np.ndarray, owners: np.ndarray, features: Sequence[Mapping[str, Any]], *,
                 geometry_check: GeometryCheck | None = None, max_vertices: int = 1000, history_limit: int = 500) -> None:
        self.dataset, self.w, self.h = dataset, w, h
        self.land = np.asarray(land, dtype=bool).ravel()
        self.landmass = np.asarray(landmass, dtype=np.uint32).ravel()
        self.base_owners = np.asarray(owners, dtype=np.uint32).ravel().copy()
        self.owners = self.base_owners.copy()
        self.features: dict[int, dict[str, Any]] = {int(f["id"]): copy.deepcopy(dict(f)) for f in features}
        self.next_id = max(self.features) + 1
        self.revision, self.history, self.cursor = 0, [], 0
        self.geometry_check, self.max_vertices, self.history_limit = geometry_check, max_vertices, history_limit
        self._vector_cells: dict[int, tuple[str, np.ndarray]] = {}
        self.touched: set[int] = set(self.features)                          # territories whose cells or record changed since the agent index was last synchronised
        for f in self.features.values():                                      # vector features start related to the countries beneath them
            if f.get("geometry"):
                self._set_related(f, self._cells_of_vector(f), self.owners)
        self.base_features = copy.deepcopy(self.features)

    # ------------------------------------------------------------------------------------------------------------------ reading
    def feature(self, fid: int) -> dict[str, Any]:
        try:
            return self.features[int(fid)]
        except (KeyError, TypeError, ValueError):
            raise NotFound("That feature does not exist.") from None

    def counts(self, owners: np.ndarray | None = None) -> np.ndarray:
        return np.bincount(self.owners if owners is None else owners, minlength=self.next_id + 1)

    def name(self, fid: int) -> str:
        f = self.feature(fid)
        return f["name"] or f"{f['type']} {fid}"

    def is_active(self, f: Mapping[str, Any], counts: np.ndarray) -> bool:
        return not f["deleted"] and (bool(f.get("geometry")) or (f["id"] < len(counts) and counts[f["id"]] > 0))

    def active(self) -> list[dict[str, Any]]:
        counts = self.counts()
        return [f for f in self.features.values() if self.is_active(f, counts)]

    def territories(self, ids: Sequence[Any], *, kind: str | None = None, draft: _Draft | None = None, minimum: int = 1) -> list[dict[str, Any]]:
        """The active territories named by ``ids`` (distinct, in order); all of one type, which must be ``kind`` when given."""
        out, seen = [], set()
        counts = self.counts(draft.owners if draft else None)
        for raw in ids:
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise BadRequest("Feature ids must be whole numbers.")
            if raw in seen:
                continue
            seen.add(raw)
            f = draft.get(raw) if draft else self.feature(raw)
            if f["type"] not in TERRITORY:
                raise BadRequest("Select political territories or ocean regions for this operation.")
            if not self.is_active(f, counts):
                raise BadRequest(f"{self.name(raw)} no longer exists as a territory. Select an active one.")
            out.append(f)
        if len(out) < minimum:
            raise BadRequest(f"Select at least {minimum} territor{'y' if minimum == 1 else 'ies'}.")
        if len({f["type"] for f in out}) > 1 or (kind and out and out[0]["type"] != kind):
            raise BadRequest("Use countries together or ocean regions together, not a mixture." if not kind else f"Select {kind} territories.")
        return out

    def stats(self, ids: Sequence[int] | None = None) -> dict[int, dict[str, Any]]:
        """Per territory: cells, spherical area (as a share of the planet), centroid (longitude/latitude and unit-sphere vector) and the 3D box around it."""
        owners = self.owners
        sel = np.ones(owners.size, dtype=bool) if ids is None else np.isin(owners, np.fromiter(ids, dtype=np.int64, count=len(ids)))
        idx = np.flatnonzero(sel)
        if idx.size == 0:
            return {}
        order = idx[np.argsort(owners[idx], kind="stable")]
        o = owners[order]
        first = np.concatenate([[0], np.flatnonzero(o[1:] != o[:-1]) + 1])
        lon, lat = G.cell_lonlat(order, self.w, self.h)
        vec = G.unit_vectors(lon, lat)
        weight = np.cos(np.radians(lat))
        counts = np.diff(np.concatenate([first, [o.size]]))
        wsum = np.add.reduceat(weight, first)
        csum = np.add.reduceat(vec * weight[:, None], first, axis=0)
        lo, hi = np.minimum.reduceat(vec, first, axis=0), np.maximum.reduceat(vec, first, axis=0)
        total = float((np.cos(np.radians(G.cell_lonlat(np.arange(self.w * self.h), self.w, self.h)[1]))).sum())
        out: dict[int, dict[str, Any]] = {}
        for k, start in enumerate(first):
            c = csum[k] / max(np.linalg.norm(csum[k]), 1e-12)
            out[int(o[start])] = {"cells": int(counts[k]), "area": float(wsum[k] / total),
                                  "centroid": [float(np.degrees(np.arctan2(c[1], c[0]))), float(np.degrees(np.arcsin(np.clip(c[2], -1, 1))))],
                                  "vector": [float(v) for v in c], "box": [[float(v) for v in lo[k]], [float(v) for v in hi[k]]]}
        return out

    def parts(self, fid: int, limit: int = 200) -> list[dict[str, Any]]:
        """The separate pieces (islands, exclaves) of one territory: size, centre and one cell inside each, largest first."""
        mask = (self.owners == fid).reshape(self.h, self.w)
        labels, n = G.label_components(mask)
        if n == 0:
            return []
        flat = labels.ravel()
        idx = np.flatnonzero(flat)
        order = idx[np.argsort(flat[idx], kind="stable")]
        lab = flat[order]
        first = np.concatenate([[0], np.flatnonzero(lab[1:] != lab[:-1]) + 1])
        rows = []
        for k, start in enumerate(first):
            end = first[k + 1] if k + 1 < len(first) else lab.size
            cells = order[start:end]
            lon, lat = G.cell_lonlat(cells, self.w, self.h)
            rows.append({"index": int(lab[start]), "cells": int(cells.size), "centroid": [float(lon.mean()), float(lat.mean())], "cell": int(cells[cells.size // 2])})
        rows.sort(key=lambda r: -r["cells"])
        return rows[:limit]

    def continents_of(self, fid: int) -> dict[int, int]:
        """Landmass ids (continents and islands) a territory covers, with the number of cells in each."""
        at = self.landmass[self.owners == fid]
        ids, n = np.unique(at[at > 0], return_counts=True)
        return {int(i): int(c) for i, c in zip(ids, n)}

    # ------------------------------------------------------------------------------------------------------------------ proposing
    def _finish(self, d: _Draft, label: str, *, reload: bool = False) -> Proposal:
        before_counts, after_counts = self.counts(), np.bincount(d.owners, minlength=d.next + 1)
        at = np.flatnonzero(d.owners != self.owners)
        if at.size:
            new_vals = d.owners[at]
            land = self.land[at]
            for ids, kind, where in ((np.unique(new_vals[land]), "country", "land"), (np.unique(new_vals[~land]), "ocean", "water")):
                for fid in ids.tolist():
                    f = d.get(fid)
                    if f["deleted"] or f["type"] != kind:
                        raise BadRequest(f"Only {kind} territories can own {where} cells.", details={"feature": fid})
        pad = len(after_counts) - len(before_counts)
        old = np.pad(before_counts, (0, max(0, pad)))
        for fid, f in list(d.world.features.items()) + list(d.changed.items()):            # retirement follows ownership
            if f["type"] not in TERRITORY:
                continue
            was, now = (old[fid] if fid < len(old) else 0) > 0, (after_counts[fid] if fid < len(after_counts) else 0) > 0
            if was and not now and not d.get(fid).get("retired"):
                d.edit(fid)["retired"] = True
            elif now and not was and d.get(fid).get("retired"):
                d.edit(fid).pop("retired", None)
        self._relate_vectors(d, at)
        for f in d.changed.values():
            self._check_record(f, d)
        return Proposal(uuid.uuid4().hex, label, self.revision, d.owners, d.next, d.changed, {fid: copy.deepcopy(self.features.get(fid)) for fid in d.changed},
                        G.patches(self.owners, d.owners), d.created, d.warnings, d.info, reload)

    def _check_record(self, f: Mapping[str, Any], d: _Draft) -> None:
        if (f["type"] not in TYPES or not isinstance(f["name"], str) or len(f["name"]) > 100 or not isinstance(f.get("description", ""), str)
                or len(f.get("description", "")) > 4000 or (f.get("color") and not COLOR.match(f["color"]))):
            raise BadRequest("Invalid feature record.", details={"feature": f.get("id")})
        if f["status"] not in STATUSES:
            raise BadRequest("Invalid status.")
        for p in f.get("parents", []):
            if p == f["id"] or (p not in self.features and p not in d.changed):
                raise BadRequest("Invalid lineage.")
        seen: set[int] = set()
        stack = list(f.get("parents", []))
        while stack:                                                          # lineage must not lead back to the feature itself
            p = stack.pop()
            if p == f["id"]:
                raise BadRequest("Lineage contains a cycle.")
            if p not in seen:
                seen.add(p)
                stack += d.get(p).get("parents", [])

    def _cells_of_vector(self, f: Mapping[str, Any]) -> np.ndarray:
        cached = self._vector_cells.get(f["id"])
        coords = f["geometry"]["coordinates"]
        sig = f"{f['geometry']['type']}{coords!r}"
        if cached and cached[0] == sig:
            return cached[1]
        cells = (G.polygon_cells if f["geometry"]["type"] == "Polygon" else G.line_cells)(coords, self.w, self.h, max_vertices=4096)
        self._vector_cells[f["id"]] = (sig, cells)
        return cells

    def _relate_vectors(self, d: _Draft, changed_cells: np.ndarray) -> None:
        """Keep each vector feature's related countries current when ownership under it changed."""
        if changed_cells.size == 0:
            return
        touched = np.zeros(self.land.size, dtype=bool)
        touched[changed_cells] = True
        for fid, f in list(self.features.items()):
            if not f.get("geometry") or f["deleted"] or fid in d.changed:
                continue
            cells = self._cells_of_vector(f)
            if touched[cells].any():
                self._set_related(d.edit(fid), cells, d.owners)

    def _set_related(self, rec: dict[str, Any], cells: np.ndarray, owners: np.ndarray) -> None:
        ids = np.unique(owners[cells[self.land[cells]]]).tolist()
        rec["relatedRegions"], rec["parent"] = ids, (ids[0] if len(ids) == 1 else None)

    # ------------------------------------------------------------------------------------------------------------------ territory operations
    def merge(self, ids: Sequence[int], name: str = "", keep: int | None = None) -> Proposal:
        """Unite territories under one name. They do **not** have to share a border: islands and exclaves become parts of one country.
        With ``keep`` the others are absorbed into that territory, which keeps its identity, name and notes."""
        d = _Draft(self)
        fs = self.territories(ids, draft=d, minimum=2)
        ids = [f["id"] for f in fs]
        if keep is not None and keep not in ids:
            raise BadRequest("The territory to keep must be one of the selected territories.")
        edges = G.adjacency(d.owners, ids, self.w, self.h)
        touching = G.connected(edges)
        sizes = {f["id"]: int((d.owners == f["id"]).sum()) for f in fs}
        if keep is None:
            largest = max((f for f in fs if f["name"]), key=lambda f: sizes[f["id"]], default=None)
            title = name.strip() or (largest["name"] if largest else "")
            if not name.strip() and title:
                d.warnings.append(f"The result is named “{title}” after the largest named territory selected; rename it if that is not what you want.")
            target = d.new(fs[0]["type"], title, parents=list(ids))
            if fs[0]["type"] == "ocean":
                target["color"] = OCEAN_COLOR
            tid = target["id"]
        else:
            tid = keep
            survivor = d.edit(keep)
            survivor["parents"] = sorted(set(survivor["parents"]) | (set(ids) - {keep}))
            if name.strip():
                survivor["name"] = name.strip()
            survivor["status"] = "authored" if survivor["status"] == "candidate" else survivor["status"]
        d.owners[np.isin(d.owners, ids)] = tid
        parts = G.label_components((d.owners == tid).reshape(self.h, self.w))[1]
        if not touching or parts > 1:
            d.warnings.append(f"These {len(ids)} territories do not form one connected area: the result is one {fs[0]['type']} made of {parts} separate parts "
                              "(islands or exclaves). Check the parts list of the result.")
        d.info.update(target=tid, contiguous=touching, parts=parts, sources=ids)
        kind = "countries" if fs[0]["type"] == "country" else "ocean regions"
        return self._finish(d, f"Unite {len(ids)} {kind}" if keep is None else f"Add {len(ids) - 1} to {self.name(keep)}")

    def assign(self, landmass_ids: Sequence[int], *, target: int | None = None, name: str = "") -> Proposal:
        """Give whole islands (or continents) to one country, whoever owns them now. The target may be an existing country or a new one."""
        d = _Draft(self)
        wanted = sorted({int(i) for i in landmass_ids if isinstance(i, int) and not isinstance(i, bool)})
        if not wanted:
            raise BadRequest("Select at least one island.")
        cells = np.flatnonzero(np.isin(self.landmass, wanted))
        if cells.size == 0:
            raise BadRequest("None of the selected landmasses exist on this map.")
        if target is None:
            tgt = d.new("country", name)
            tid = tgt["id"]
        else:
            self.territories([target], kind="country", draft=d)
            tid = int(target)
            if name.strip():
                d.edit(tid)["name"] = name.strip()
        moved = cells[d.owners[cells] != tid]
        if moved.size == 0:
            raise BadRequest(f"{self.name(tid)} already owns all of the selected islands.")
        sources = np.unique(d.owners[moved]).tolist()
        d.owners[moved] = tid
        remaining = np.bincount(d.owners, minlength=d.next + 1)
        rows = []
        for s in sources:
            rec = d.edit(s) if remaining[s] == 0 else d.get(s)
            if remaining[s] == 0:
                d.edit(tid)["parents"] = sorted(set(d.get(tid)["parents"]) | {s})
            else:
                d.warnings.append(f"{self.name(s)} keeps its other territory; only the selected islands moved.")
            rows.append({"id": s, "name": rec["name"], "moved": int((self.owners[moved] == s).sum()), "remaining": int(remaining[s])})
        parts = G.label_components((d.owners == tid).reshape(self.h, self.w))[1]
        d.info.update(target=tid, parts=parts, sources=rows, islands=wanted)
        return self._finish(d, f"Assign {len(wanted)} island{'s' if len(wanted) != 1 else ''} to {d.get(tid)['name'] or 'a new country'}")

    def detach(self, fid: int, cells: Sequence[int], *, name: str = "", target: int | None = None) -> Proposal:
        """Take chosen parts (islands, exclaves) out of one territory and make them a new country, or give them to another. ``cells`` holds one cell in each part."""
        d = _Draft(self)
        (src,) = self.territories([fid], draft=d)
        labels, n = G.label_components((d.owners == fid).reshape(self.h, self.w))
        flat = labels.ravel()
        picked = set()
        for c in cells:
            if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c < flat.size or flat[c] == 0:
                raise BadRequest(f"One of the chosen cells is not part of {self.name(fid)}.")
            picked.add(int(flat[c]))
        if not picked:
            raise BadRequest("Choose at least one part to detach.")
        if len(picked) == n:
            raise BadRequest(f"That is all of {self.name(fid)}. Rename it, or use Unite to combine it with something else.")
        if target is None:
            new = d.new(src["type"], name, parents=[fid])
            tid = new["id"]
            if src["type"] == "ocean":
                new["color"] = OCEAN_COLOR
        else:
            self.territories([target], kind=src["type"], draft=d)
            tid = int(target)
        d.owners[np.isin(flat, list(picked))] = tid
        d.info.update(target=tid, parts=len(picked), source=fid)
        return self._finish(d, f"Detach {len(picked)} part{'s' if len(picked) != 1 else ''} of {self.name(fid)}")

    def split(self, fid: int, points: Sequence[Sequence[float]], name: str = "") -> Proposal:
        d = _Draft(self)
        (f,) = self.territories([fid], draft=d)
        cut = np.zeros(self.land.size, dtype=bool)
        line = G.line_cells(points, self.w, self.h, max_vertices=self.max_vertices)
        cut[line] = True
        mask = d.owners == fid
        cut &= mask
        if not cut.any():
            raise BadRequest("The border does not cross the selected territory.")
        shape = (self.h, self.w)
        before, nb = G.label_components(mask.reshape(shape))
        after, na = G.label_components((mask & ~cut).reshape(shape))
        if na <= nb:
            raise BadRequest("The line does not divide this territory.", hint="Extend it through the outer boundary on both sides.")
        bsize, asize = np.bincount(before.ravel(), minlength=nb + 1), np.bincount(after.ravel(), minlength=na + 1)
        owner_before = np.zeros(na + 1, dtype=np.int64)
        flat_a, flat_b = after.ravel(), before.ravel()
        owner_before[flat_a[flat_a > 0]] = flat_b[flat_a > 0]
        divided = [g for g in range(1, na + 1) if asize[g] != bsize[owner_before[g]]]
        untouched = [g for g in range(1, na + 1) if g not in divided]
        if any(asize[g] < 2 for g in divided):
            raise BadRequest("The split creates a sliver smaller than a cell.", hint="Move the line.")
        biggest = max(divided, key=lambda g: asize[g])
        new_ids = []
        for k, g in enumerate(divided, 1):
            rec = d.new(f["type"], f"{name.strip() or f['name'] or f['type']} {k}", parents=[fid])
            if f["type"] == "ocean":
                rec["color"] = OCEAN_COLOR
            new_ids.append(rec["id"])
            d.owners[flat_a == g] = rec["id"]
            if g == biggest:
                for u in untouched:
                    d.owners[flat_a == u] = rec["id"]
        grid = d.owners.reshape(shape)
        pending = cut.copy()
        while pending.any():                                                  # the dividing line goes to the neighbouring new territory
            progressed = False
            for shift, axis in ((1, 1), (-1, 1), (1, 0), (-1, 0)):
                near = np.roll(grid, shift, axis=axis)
                if axis == 0:
                    near = near.copy()
                    near[0 if shift == 1 else -1, :] = 0
                take = pending.reshape(shape) & np.isin(near, new_ids)
                if take.any():
                    grid[take] = near[take]
                    pending &= ~take.ravel()
                    progressed = True
            if not progressed:
                raise BadRequest("Unable to allocate the dividing line without a gap.")
        d.owners = grid.ravel()
        if untouched:
            d.warnings.append("Detached islands that the line did not cut stay with the largest resulting territory. Use Assign or Detach to place them.")
        d.info.update(created=new_ids)
        return self._finish(d, f"Split {f['name'] or f['type']}")

    def transfer(self, ids: Sequence[int], points: Sequence[Sequence[float]]) -> Proposal:
        """Move the area drawn inside the first territory over to the second (which must be its neighbour)."""
        d = _Draft(self)
        if len(set(ids)) != 2:
            raise BadRequest("Select exactly two adjacent territories.", hint="Draw the area to move from the first to the second.")
        a, b = self.territories(ids, draft=d, minimum=2)
        if not G.connected(G.adjacency(d.owners, [a["id"], b["id"]], self.w, self.h)):
            raise BadRequest("Select two territories that share a border.")
        cells = G.polygon_cells(points, self.w, self.h, max_vertices=self.max_vertices)
        moved = cells[d.owners[cells] == a["id"]]
        shape = (self.h, self.w)
        count = lambda owners, i: G.label_components((owners == i).reshape(shape))[1]
        n_a, n_b = count(d.owners, a["id"]), count(d.owners, b["id"])
        d.owners[moved] = b["id"]
        if moved.size == 0 or not (d.owners == a["id"]).any():
            raise BadRequest("The transfer must move some cells and leave both territories.", hint="Use Unite to remove a territory.")
        if count(d.owners, a["id"]) > n_a or count(d.owners, b["id"]) > n_b:
            raise BadRequest("The transfer would cut off a fragment.", hint="Adjust the boundary.")
        d.info.update(moved=int(moved.size))
        return self._finish(d, "Move shared border")

    def ocean_polygon(self, fid: int, points: Sequence[Sequence[float]], name: str) -> Proposal:
        d = _Draft(self)
        (f,) = self.territories([fid], kind="ocean", draft=d)
        cells = G.polygon_cells(points, self.w, self.h, max_vertices=self.max_vertices)
        inside = cells[(~self.land[cells]) & (d.owners[cells] == fid)]
        if inside.size == 0:
            raise BadRequest("The polygon contains no cells of the selected ocean.")
        rec = d.new("ocean", name, parents=[fid], color=OCEAN_COLOR)
        d.owners[inside] = rec["id"]
        if not (d.owners == fid).any():
            raise BadRequest("No original ocean would remain.", hint="Rename it instead.")
        if inside.size != cells.size:
            d.warnings.append("The area was clipped to the selected ocean and the immutable water mask.")
        return self._finish(d, "Create ocean region")

    # ------------------------------------------------------------------------------------------------------------------ vector features
    def vector(self, type_: str, points: Sequence[Sequence[float]], meta: Mapping[str, Any] | None = None, fid: int | None = None) -> Proposal:
        if type_ not in VECTOR:
            raise BadRequest("Choose a river, lake, city, town or tribal territory.")
        if self.geometry_check is None:
            raise DependencyMissing("Drawn geometry is validated by the SLAI Spatial Agent, which is not connected.", hint="Check the agent with --check.")
        meta = dict(meta or {})
        closed = type_ != "river"
        coords = G.check_path(points, closed=closed, max_vertices=self.max_vertices)
        self.geometry_check(type_, coords)                                    # the agent's verdict; raises BadRequest with its findings
        d = _Draft(self)
        cells = (G.polygon_cells if closed else G.line_cells)(points, self.w, self.h, max_vertices=self.max_vertices)   # these unwrap on their own
        if type_ == "lake" and not meta.get("coastal") and (~self.land[cells]).any():
            raise BadRequest("The lake crosses the coastline.", hint="Mark coastal intent or change the outline.")
        if type_ in ("city", "town", "tribal") and (~self.land[cells]).any():
            d.warnings.append("This territory includes water. Review intentional coastal coverage.")
        rec = d.edit(fid) if fid is not None else d.new(type_, str(meta.get("name", "")))
        if fid is not None and rec["type"] not in VECTOR:
            raise BadRequest("Only vector features have drawn geometry.")
        self._apply_meta(rec, meta)
        rec.update(type=type_, status="authored", geometry={"type": "Polygon" if closed else "LineString", "coordinates": [[float(p[0]), float(p[1])] for p in points]}, deleted=False)
        self._set_related(rec, cells, d.owners)
        if len(rec["relatedRegions"]) > 1:
            d.warnings.append("This feature crosses country boundaries. Confirm intentional cross-border coverage.")
        self._vector_cells.pop(rec["id"], None)
        return self._finish(d, f"{'Edit' if fid else 'Create'} {type_}")

    def _apply_meta(self, rec: dict[str, Any], meta: Mapping[str, Any]) -> None:
        if "name" in meta:
            if not isinstance(meta["name"], str) or len(meta["name"].strip()) > 100 or any(ord(c) < 32 for c in meta["name"]):
                raise BadRequest("Names are plain text, at most 100 characters.")
            rec["name"] = meta["name"].strip()
        if "description" in meta:
            if not isinstance(meta["description"], str) or len(meta["description"]) > 4000:
                raise BadRequest("Descriptions are at most 4000 characters.")
            rec["description"] = meta["description"]
        if meta.get("color"):
            if not isinstance(meta["color"], str) or not COLOR.match(meta["color"]):
                raise BadRequest("Colours use the form #rrggbb.")
            rec["color"] = meta["color"]
        for key in ("visible", "labels", "coastal"):
            if key in meta:
                if not isinstance(meta[key], bool):
                    raise BadRequest(f"'{key}' must be true or false.")
                rec[key] = meta[key]
        if "status" in meta:
            if meta["status"] not in ("candidate", "verified"):
                raise BadRequest("Status is 'candidate' or 'verified'.")
            rec["status"] = meta["status"]

    def properties(self, fid: int, meta: Mapping[str, Any]) -> Proposal:
        d = _Draft(self)
        self.feature(fid)
        self._apply_meta(d.edit(fid), meta)
        return self._finish(d, "Edit properties")

    def remove(self, fid: int, restore: bool = False) -> Proposal:
        f = self.feature(fid)
        if not f.get("geometry"):
            raise BadRequest("Territorial ownership cannot be deleted.", hint="Unite it with a neighbour, or restore the baseline.")
        d = _Draft(self)
        d.edit(fid)["deleted"] = not restore
        return self._finish(d, f"{'Restore' if restore else 'Delete'} {f['type']}")

    # ------------------------------------------------------------------------------------------------------------------ restoring
    def reset(self, fid: int | None = None) -> Proposal:
        """Restore one feature's lineage (everything it was made from and everything made from it), or the whole original world."""
        d = _Draft(self)
        if fid is None:
            d.owners = self.base_owners.copy()
            for k in list(self.features):
                if k not in self.base_features:
                    d.changed[k] = copy.deepcopy(self.features[k]) | {"deleted": True, "retired": True}
            for k, rec in self.base_features.items():
                if self.features.get(k) != rec:
                    d.changed[k] = copy.deepcopy(rec)
            d.next = self.next_id
            d.warnings.append("This restores the original extracted world. Everything you changed can still be brought back with Undo.")
            return self._finish(d, "Restore original world", reload=True)
        f = self.feature(fid)
        if f.get("geometry"):
            if fid in self.base_features:
                d.changed[fid] = copy.deepcopy(self.base_features[fid])
            else:
                d.edit(fid)["deleted"] = True
            return self._finish(d, "Restore selected feature")
        def ancestors(k: int, seen: set[int]) -> set[int]:
            if k in seen:
                return set()
            seen.add(k)
            out = {k} if k in self.base_features else set()
            for p in self.features[k].get("parents", []):
                out |= ancestors(p, seen)
            return out
        roots = ancestors(fid, set())
        if not roots:
            raise BadRequest("This feature has no baseline to restore.")
        affected = {k for k in self.features if k in roots or ancestors(k, set()) & roots}
        mask = np.isin(d.owners, list(affected)) | np.isin(self.base_owners, list(roots))
        d.owners[mask] = self.base_owners[mask]
        for r in roots:
            d.changed[r] = copy.deepcopy(self.base_features[r])
        for k in affected - roots:
            if k not in d.changed:
                d.edit(k)
        d.warnings.append("This replaces the selected lineage with the recoverable baseline. Undo is available.")
        return self._finish(d, "Restore selected lineage")

    # ------------------------------------------------------------------------------------------------------------------ committing
    def commit(self, p: Proposal) -> dict[str, Any]:
        if p.base_revision != self.revision:
            raise Conflict("The world changed after this was previewed.", hint="Preview the operation again.")
        entry = {"label": p.label, "at": _now(), "cells": p.cells, "before": {str(k): v for k, v in p.before.items()},
                 "after": {str(k): copy.deepcopy(v) for k, v in p.changed.items()}, "nextBefore": self.next_id, "nextAfter": p.next_id}
        self._apply(p.cells, p.changed, p.next_id, forward=True)
        self.history = self.history[:self.cursor] + [entry]
        self.history = self.history[-self.history_limit:]
        self.cursor = len(self.history)
        self.revision += 1
        return entry

    def take_touched(self) -> set[int]:
        out, self.touched = self.touched, set()
        return out

    def _apply(self, cells: Sequence[Sequence[int]], records: Mapping[Any, Any], next_id: int, *, forward: bool) -> None:
        G.apply_patches(self.owners, cells, forward=forward)
        for run in cells:
            self.touched.update((int(run[2]), int(run[3])))
        self.touched.update(int(k) for k in records)
        for k, rec in records.items():
            if rec is None:
                self.features.pop(int(k), None)
            else:
                self.features[int(k)] = copy.deepcopy(rec)
            self._vector_cells.pop(int(k), None)
        self.next_id = next_id

    def travel(self, direction: int) -> dict[str, Any]:
        index = self.cursor - 1 if direction < 0 else self.cursor
        if not 0 <= index < len(self.history):
            raise BadRequest("There is nothing to undo." if direction < 0 else "There is nothing to redo.")
        e = self.history[index]
        self._apply(e["cells"], e["before"] if direction < 0 else e["after"], e["nextBefore"] if direction < 0 else e["nextAfter"], forward=direction > 0)
        self.cursor += direction
        self.revision += 1
        return e

    # ------------------------------------------------------------------------------------------------------------------ import / export
    def export(self) -> dict[str, Any]:
        return {"schemaVersion": 4, "dataset": self.dataset, "width": self.w, "height": self.h, "coordinateSystem": "equirectangular cell ownership",
                "owners": G.rle_encode(self.owners).tolist(), "features": list(copy.deepcopy(self.features).values()), "next": self.next_id}

    def import_project(self, data: Mapping[str, Any]) -> Proposal:
        """A project file (this application's schema 4, or the original editor's schema 3) as one undoable replacement of the world."""
        if (not isinstance(data, Mapping) or data.get("schemaVersion") not in (3, 4) or data.get("dataset") != self.dataset
                or data.get("width") != self.w or data.get("height") != self.h):
            raise BadRequest("This file is not a project for this map.", hint="Projects are tied to the dataset they were made from.")
        owners = G.rle_decode(data.get("owners", []), self.w * self.h)
        feats = data.get("features")
        if not isinstance(feats, list) or len(feats) > 20000 or not all(isinstance(f, dict) and isinstance(f.get("id"), int) for f in feats):
            raise BadRequest("The project's features are invalid.")
        incoming = {f["id"]: copy.deepcopy(f) for f in feats}
        if len(incoming) != len(feats):
            raise BadRequest("The project repeats a feature id.")
        d = _Draft(self)
        d.owners = owners
        for k in list(self.features):
            if k not in incoming:
                d.changed[k] = copy.deepcopy(self.features[k]) | {"deleted": True, "retired": True}
        for k, rec in incoming.items():
            rec.setdefault("parents", []), rec.setdefault("description", ""), rec.setdefault("deleted", False)
            rec.setdefault("visible", True), rec.setdefault("labels", True), rec.setdefault("status", "candidate"), rec.setdefault("key", uuid.uuid4().hex)
            rec.pop("retired", None)
            if self.features.get(k) != rec:
                d.changed[k] = rec
        nxt = data.get("next")
        d.next = max([self.next_id, *incoming.keys(), *(nxt if isinstance(nxt, int) else 0,)]) + 1 if not isinstance(nxt, int) else max(nxt, max(incoming, default=0) + 1)
        d.warnings.append("Importing replaces the current geography. The current state stays available through Undo.")
        return self._finish(d, "Import world project", reload=True)

    def rename_all(self, names: Mapping[str, str]) -> Proposal:
        """Apply a name-only backup from the original editor (``{feature key: name}``) in one step."""
        d, by_key = _Draft(self), {f["key"]: f["id"] for f in self.features.values()} | {f.get("source"): f["id"] for f in self.features.values() if f.get("source")}
        applied = 0
        for key, value in names.items():
            if key in by_key and isinstance(value, str) and value.strip() and self.features[by_key[key]]["name"] != value.strip():
                self._apply_meta(d.edit(by_key[key]), {"name": value})
                applied += 1
        if not applied:
            raise BadRequest("None of the names in that backup apply to this map.")
        d.info["applied"] = applied
        return self._finish(d, f"Import {applied} names")
