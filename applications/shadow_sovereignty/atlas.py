"""The source atlas: the extracted geography registry, the three id rasters and the hydrology traced from the albedo, turned into the baseline :class:`World`.

The rasters give every cell of the 2028 × 1014 grid its region, island and continent id (``R + 256·G + 65536·B``). A cell is land when its region id is not the
ocean's. Land cells the extraction left without a region are filled from their nearest seeded neighbour *within the same land component* (never across water);
a component with no seed at all becomes its own unclassified country, so every land cell has an owner from the start.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..tools.errors import DependencyMissing
from . import geometry as G
from .world import World, GeometryCheck

RASTERS = ("regions", "islands", "continents")


@dataclass
class Atlas:
    dataset: str
    w: int
    h: int
    registry: dict[str, Any]
    hydrology: list[dict[str, Any]]
    regions: np.ndarray
    islands: np.ndarray
    continents: np.ndarray
    ocean_id: int

    @property
    def land(self) -> np.ndarray:
        return self.regions != self.ocean_id

    def landmass(self) -> np.ndarray:
        """Per cell: the continent id, else the island id, else 0 (water)."""
        out = np.where(self.continents > 0, self.continents, self.islands)
        known = {f["id"] for f in self.registry["features"] if f["type"] in ("continent", "island")}
        out = np.where(np.isin(out, list(known)), out, 0)
        return np.where(self.land, out, 0).astype(np.uint32)

    def landmasses(self) -> list[dict[str, Any]]:
        """The continents and islands, with the number of cells each covers (what Assign and the island layer list)."""
        counts = np.bincount(self.landmass(), minlength=max(f["id"] for f in self.registry["features"]) + 1)
        return [{"id": f["id"], "type": f["type"], "name": f.get("originalName", ""), "anchor": f.get("anchor"), "cells": int(counts[f["id"]]),
                 "parent": f.get("parent")} for f in self.registry["features"] if f["type"] in ("continent", "island")]


def _decode(path: Path, w: int, h: int) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint32)
    if rgb.shape[:2] != (h, w):
        raise DependencyMissing(f"{path.name} is {rgb.shape[1]}×{rgb.shape[0]}, expected {w}×{h}.", hint="Rebuild the atlas with tools/prepare_assets.py.")
    return (rgb[..., 0] + rgb[..., 1] * 256 + rgb[..., 2] * 65536).ravel()


def load_atlas(data_dir: Path) -> Atlas:
    """Read the registry, rasters and hydrology from ``data_dir`` and check they belong together."""
    try:
        registry = json.loads((data_dir / "geography.json").read_text(encoding="utf-8"))
        hydrology = json.loads((data_dir / "hydrology.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise DependencyMissing(f"The map data could not be read from {data_dir}: {e}", hint="Run tools/prepare_assets.py, or restore the data folder.") from e
    if hydrology.get("dataset") != registry.get("dataset"):
        raise DependencyMissing("The hydrology file belongs to a different dataset than the geography registry.")
    w, h = int(registry["width"]), int(registry["height"])
    ocean = next((f["id"] for f in registry["features"] if f["type"] == "ocean"), None)
    if ocean is None:
        raise DependencyMissing("The geography registry has no ocean feature.")
    rasters = {k: _decode(data_dir / f"ids-{k}.png", w, h) for k in RASTERS}
    return Atlas(registry["dataset"], w, h, registry, hydrology["features"], rasters["regions"], rasters["islands"], rasters["continents"], ocean)


def baseline(atlas: Atlas) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Initial ownership and feature records: seeded cells, flood-filled gaps, unclassified components, then the hydrology."""
    w, h, land = atlas.w, atlas.h, atlas.land
    feats: list[dict[str, Any]] = []
    for f in atlas.registry["features"]:
        if f["type"] in ("region", "ocean"):
            feats.append({"id": f["id"], "key": f["key"], "source": f["key"], "type": "country" if f["type"] == "region" else "ocean", "name": f.get("originalName", ""),
                          "description": "", "visible": True, "labels": True, "deleted": False, "status": "candidate", "parents": []})
    known = {f["id"] for f in feats}
    owners = np.where(land, 0, atlas.ocean_id).astype(np.uint32)
    seeded = land & np.isin(atlas.regions, list(known - {atlas.ocean_id}))
    owners[seeded] = atlas.regions[seeded]
    next_id = max(f["id"] for f in atlas.registry["features"]) + 1

    def neighbours(i: int) -> list[int]:
        x, y = i % w, i // w
        out = [y * w + (x + 1) % w, y * w + (x - 1) % w]
        if y > 0:
            out.append(i - w)
        if y < h - 1:
            out.append(i + w)
        return out

    queue = deque(np.flatnonzero(seeded).tolist())
    while queue:                                                              # ambiguous border cells join their neighbour, inside the same land only
        i = queue.popleft()
        for n in neighbours(i):
            if land[n] and not owners[n]:
                owners[n] = owners[i]
                queue.append(n)
    leftover = land & (owners == 0)
    if leftover.any():
        labels, count = G.label_components(leftover.reshape(h, w))
        for k in range(1, count + 1):
            feats.append({"id": next_id, "key": f"source-component-{next_id}", "type": "country", "name": "",
                          "description": "Unclassified land component without a source region seed.", "visible": True, "labels": True, "deleted": False,
                          "status": "candidate", "parents": []})
            owners[labels.ravel() == k] = next_id
            next_id += 1
    for f in atlas.hydrology:
        feats.append({**f, "parents": list(f.get("parents", []))})
    return owners, feats


def build_world(atlas: Atlas, *, geometry_check: GeometryCheck | None = None, max_vertices: int = 1000, history_limit: int = 500) -> World:
    owners, feats = baseline(atlas)
    return World(atlas.dataset, atlas.w, atlas.h, atlas.land, atlas.landmass(), owners, feats, geometry_check=geometry_check, max_vertices=max_vertices,
                 history_limit=history_limit)
