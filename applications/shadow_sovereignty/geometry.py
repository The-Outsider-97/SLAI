"""Equirectangular geometry on the cell grid (NumPy only). Cell ownership is exact at source resolution.

Cells are numbered ``index = y * width + x``. Longitude wraps (``x`` is modular); latitude does not. Polygon and line rasterisation reproduce the
rules of the original browser editor, so projects made with it mean the same thing: a cell belongs to a polygon when its centre lies inside it.

What is *not* here: deciding whether a drawn polygon is valid (self-intersection, degenerate edges, zero area). That is the SLAI Spatial
Agent's job (see ``slai_bridge.py``); this module only checks what the agent cannot know about this grid: finite numbers, ranges, counts.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..tools.errors import BadRequest

MAX_ID = 16_777_215                      # feature ids are encoded in 24 bits (R + 256 G + 65536 B)
EPS = 1e-8


def wrap_x(x: int | np.ndarray, w: int) -> int | np.ndarray:
    return x % w


def unwrap(points: Sequence[Sequence[float]]) -> list[list[float]]:
    """Longitude/latitude pairs with each longitude shifted by whole turns so consecutive points are never more than 180° apart."""
    out: list[list[float]] = []
    for p in points:
        if (not isinstance(p, (list, tuple)) or len(p) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in p)
                or not -180 <= p[0] <= 180 or not -90 <= p[1] <= 90):
            raise BadRequest("Coordinates must be finite longitude/latitude pairs.", hint="Longitude is -180 to 180, latitude -90 to 90.")
        x = float(p[0])
        if out:
            last = out[-1][0]
            while x - last > 180:
                x -= 360
            while x - last < -180:
                x += 360
        out.append([x, float(p[1])])
    return out


def check_path(points: Sequence[Sequence[float]], *, closed: bool, max_vertices: int) -> list[list[float]]:
    """The structural checks of a drawn path; returns the unwrapped points. Crossing and area checks belong to the Spatial Agent."""
    least = 3 if closed else 2
    if not isinstance(points, (list, tuple)) or not least <= len(points) <= max_vertices:
        raise BadRequest(f"Use {least}–{max_vertices} vertices for this geometry.")
    p = unwrap(points)
    for i in range(1, len(p)):
        if math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]) < EPS:
            raise BadRequest("Consecutive vertices must differ.")
    if closed and max(v[0] for v in p) - min(v[0] for v in p) > 360:
        raise BadRequest("Polygon wraps the planet more than once.")
    return p


def to_grid(p: Sequence[float], w: int, h: int) -> tuple[float, float]:
    return (p[0] + 180) / 360 * w, (90 - p[1]) / 180 * h


def from_grid(x: float, y: float, w: int, h: int) -> list[float]:
    return [((x + .5) % w) / w * 360 - 180, 90 - (y + .5) / h * 180]


def cell_lonlat(index: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    x, y = index % w, index // w
    return (x + .5) / w * 360 - 180, 90 - (y + .5) / h * 180


def unit_vectors(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Points on the unit sphere (x towards lon 0 on the equator, z towards the north pole), shape (n, 3)."""
    lon, lat = np.radians(lon_deg), np.radians(lat_deg)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


# ------------------------------------------------------------------------------------------------------------- rasterisation
def polygon_cells(points: Sequence[Sequence[float]], w: int, h: int, *, max_vertices: int = 4096) -> np.ndarray:
    """Sorted unique cell indices whose centres lie inside the (implicitly closed) polygon, wrapping across the date line."""
    p = np.array([to_grid(v, w, h) for v in check_path(points, closed=True, max_vertices=max_vertices)])
    a, b = p, np.roll(p, 1, axis=0)
    lo, hi = max(0, int(math.floor(p[:, 1].min()))), min(h - 1, int(math.ceil(p[:, 1].max())))
    chunks: list[np.ndarray] = []
    for y in range(lo, hi + 1):
        yc = y + .5
        crossing = (a[:, 1] > yc) != (b[:, 1] > yc)
        if not crossing.any():
            continue
        ea, eb = a[crossing], b[crossing]
        cuts = np.sort(ea[:, 0] + (yc - ea[:, 1]) * (eb[:, 0] - ea[:, 0]) / (eb[:, 1] - ea[:, 1]))
        for i in range(0, len(cuts) - 1, 2):
            x0, x1 = math.ceil(cuts[i] - .5), cuts[i + 1] - .5
            if x1 > x0:
                xs = np.arange(x0, math.ceil(x1))
                chunks.append(y * w + (xs % w))
    if not chunks:
        raise BadRequest("Polygon is smaller than one source-map cell.", hint="Zoom in or enlarge it.")
    return np.unique(np.concatenate(chunks))


def line_cells(points: Sequence[Sequence[float]], w: int, h: int, *, max_vertices: int = 4096) -> np.ndarray:
    """Sorted unique cell indices along an open path (sampled three times per cell, so no cell on the line is skipped)."""
    p = [to_grid(v, w, h) for v in check_path(points, closed=False, max_vertices=max_vertices)]
    chunks = []
    for (ax, ay), (bx, by) in zip(p, p[1:]):
        steps = max(1, math.ceil(max(abs(bx - ax), abs(by - ay)) * 3))
        t = np.arange(steps + 1) / steps
        x = np.floor(ax + (bx - ax) * t).astype(np.int64)
        y = np.clip(np.floor(ay + (by - ay) * t), 0, h - 1).astype(np.int64)
        chunks.append(y * w + (x % w))
    return np.unique(np.concatenate(chunks))


# ------------------------------------------------------------------------------------------------------------- connectivity
def label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected components of a (h, w) boolean mask, joined across the longitude seam. Returns ``(labels, count)``; labels are 1..count, 0 elsewhere.

    Works on horizontal runs, so the cost follows the number of runs, not the number of cells."""
    h, w = mask.shape
    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    d = np.diff(padded, axis=1)
    starts, ends = np.argwhere(d == 1), np.argwhere(d == -1)         # row-major, so the k-th start pairs with the k-th end
    n = len(starts)
    if n == 0:
        return np.zeros((h, w), dtype=np.int32), 0
    row, s, e = starts[:, 0], starts[:, 1], ends[:, 1]               # run covers columns s .. e-1
    first = np.searchsorted(row, np.arange(h + 1), side="left")      # runs of row r are first[r] .. first[r+1]-1
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    for r in range(h - 1):
        a0, a1, b0, b1 = first[r], first[r + 1], first[r + 1], first[r + 2]
        if a0 == a1 or b0 == b1:
            continue
        sa, ea, sb, eb = s[a0:a1], e[a0:a1], s[b0:b1], e[b0:b1]
        lo = np.searchsorted(eb, sa, side="right")                    # first run below whose end is past this run's start
        hi = np.searchsorted(sb, ea, side="left")                     # runs below that start before this run's end
        for k in np.flatnonzero(hi > lo):
            for j in range(lo[k], hi[k]):
                union(a0 + int(k), b0 + int(j))
    for r in range(h):                                                # the seam: a run touching column 0 meets one touching column w-1
        a0, a1 = first[r], first[r + 1]
        if a1 - a0 >= 2 and s[a0] == 0 and e[a1 - 1] == w:
            union(a0, a1 - 1)
    roots = np.fromiter((find(i) for i in range(n)), dtype=np.int64, count=n)
    _, compact = np.unique(roots, return_inverse=True)
    lab = (compact + 1).astype(np.int32)
    diff = np.zeros((h, w + 1), dtype=np.int64)
    np.add.at(diff, (row, s), lab)
    np.add.at(diff, (row, e), -lab)
    return np.cumsum(diff, axis=1)[:, :w].astype(np.int32), int(lab.max())


def adjacency(owners: np.ndarray, ids: Sequence[int], w: int, h: int) -> dict[int, set[int]]:
    """Which of ``ids`` share a cell edge (wrapping across the seam). ``owners`` is flat."""
    grid = owners.reshape(h, w)
    top = int(max(ids)) + 1
    member = np.zeros(max(top, int(grid.max()) + 1), dtype=bool)
    member[list(ids)] = True
    edges: dict[int, set[int]] = {i: set() for i in ids}
    for a, b in ((grid, np.roll(grid, -1, axis=1)), (grid[:-1], grid[1:])):
        keep = (a != b) & member[a] & member[b]
        if keep.any():
            for x, y in np.unique(np.stack([a[keep], b[keep]], axis=1), axis=0):
                edges[int(x)].add(int(y))
                edges[int(y)].add(int(x))
    return edges


def connected(edges: dict[int, set[int]]) -> bool:
    nodes = list(edges)
    seen, queue = {nodes[0]}, [nodes[0]]
    for node in queue:
        for other in edges[node]:
            if other not in seen:
                seen.add(other)
                queue.append(other)
    return len(seen) == len(nodes)


# ------------------------------------------------------------------------------------------------------------- run-length coding
def rle_encode(flat: np.ndarray) -> np.ndarray:
    """``[count, value, count, value, ...]`` as uint32."""
    if flat.size == 0:
        return np.zeros(0, dtype=np.uint32)
    cut = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate([[0], cut])
    counts = np.diff(np.concatenate([starts, [flat.size]]))
    out = np.empty(starts.size * 2, dtype=np.uint32)
    out[0::2], out[1::2] = counts, flat[starts]
    return out


def rle_decode(pairs: Sequence[int] | np.ndarray, length: int) -> np.ndarray:
    data = np.asarray(pairs, dtype=np.int64)
    if data.ndim != 1 or data.size % 2 or data.size > length * 2:
        raise BadRequest("Invalid ownership encoding.")
    counts, values = data[0::2], data[1::2]
    if (counts < 1).any() or (values < 0).any() or (values > MAX_ID).any() or int(counts.sum()) != length:
        raise BadRequest("Invalid ownership run, or the ownership dimensions do not match.")
    return np.repeat(values.astype(np.uint32), counts)


def patches(old: np.ndarray, new: np.ndarray) -> list[list[int]]:
    """``[start, count, old_value, new_value]`` runs where two flat arrays differ (cells in a run share both values)."""
    at = np.flatnonzero(old != new)
    if at.size == 0:
        return []
    o, n = old[at].astype(np.int64), new[at].astype(np.int64)
    new_run = np.ones(at.size, dtype=bool)
    new_run[1:] = (np.diff(at) != 1) | (o[1:] != o[:-1]) | (n[1:] != n[:-1])
    first = np.flatnonzero(new_run)
    counts = np.diff(np.concatenate([first, [at.size]]))
    return [[int(at[i]), int(c), int(o[i]), int(n[i])] for i, c in zip(first, counts)]


def apply_patches(flat: np.ndarray, runs: Sequence[Sequence[int]], *, forward: bool) -> None:
    """Apply runs in place: forward writes the new value, backward restores the old one."""
    for start, count, old, new in runs:
        flat[start:start + count] = new if forward else old
