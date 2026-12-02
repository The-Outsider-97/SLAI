"""The atlas's HTTP API. Handlers are thin: they check arguments, take the application lock and call the world, the store or the Spatial Agent bridge."""
from __future__ import annotations

import json
from typing import Any

import numpy as np

from ..tools.errors import BadRequest
from ..tools.server import Request, Response, Router, file_response, ok
from . import geometry as G
from .app import AtlasApp
from .world import TERRITORY, Proposal

router = Router()


def public(f: dict[str, Any] | None) -> dict[str, Any] | None:
    """A feature record as the client needs it: all of it (the traced raster runs of hydrology let it hide the original water an edit replaces)."""
    return f


def binary(data: bytes, name: str) -> Response:
    return Response(200, data, "application/octet-stream", {"Cache-Control": "no-store", "X-Content-Name": name})


def proposal_view(p: Proposal, app: AtlasApp) -> dict[str, Any]:
    s = p.summary()
    s["features"] = [public(f) for f in p.changed.values()]
    s["names"] = {str(i): app.world.name(i) for i in s["info"].get("sources", []) if isinstance(i, int) and i in app.world.features}
    return s


def touched(records: Any, patch: Any) -> set[int]:
    """The ids of the records a change replaced and of every owner whose cell count it altered."""
    return {int(k) for k in records} | {int(v) for run in patch for v in (run[2], run[3])}


def stats_delta(app: AtlasApp, ids: Any) -> dict[str, Any]:
    """After a change: cells, area and centroid of the territories among ``ids`` that still own cells, and the ids of those that no longer do. This is
    what keeps the client's list and labels current without it re-reading the whole world."""
    w = app.world
    wanted = sorted({int(i) for i in ids if int(i) in w.features and w.features[int(i)]["type"] in TERRITORY})
    found = w.stats(wanted) if wanted else {}
    return {"stats": {str(i): {"cells": s["cells"], "area": s["area"], "centroid": s["centroid"]} for i, s in found.items()}, "gone": [i for i in wanted if i not in found]}


def ids_query(req: Request, name: str = "ids", limit: int = 200) -> list[int]:
    out = []
    for part in req.str_query(name, "", 4000).split(","):
        if part.strip():
            try:
                out.append(int(part))
            except ValueError:
                raise BadRequest(f"'{name}' must be whole numbers separated by commas.") from None
    if not out or len(out) > limit:
        raise BadRequest(f"Give between 1 and {limit} ids.")
    return out


# ---------------------------------------------------------------------------------------------------------------------- state
@router.route("GET", "/api/bootstrap")
def bootstrap(app: AtlasApp, req: Request) -> Any:
    with app.lock:
        return app.bootstrap()


@router.route("GET", "/api/world")
def world(app: AtlasApp, req: Request) -> Any:
    with app.lock:
        stats = app.stats()
        return {**app.summary(), "features": [public(f) for f in app.world.features.values()],
                "stats": {str(i): {"cells": s["cells"], "area": s["area"], "centroid": s["centroid"]} for i, s in stats.items()}}


@router.route("GET", "/api/world/owners")
def owners(app: AtlasApp, req: Request) -> Response:
    """Ownership of every cell as run-length pairs ``[count, owner, ...]`` of little-endian uint32."""
    with app.lock:
        return binary(G.rle_encode(app.world.owners).astype("<u4").tobytes(), "owners")


@router.route("GET", "/api/world/landmass")
def landmass(app: AtlasApp, req: Request) -> Response:
    with app.lock:
        return binary(app.landmass_rle(), "landmass")


@router.route("GET", "/api/atlas/landmasses")
def landmasses(app: AtlasApp, req: Request) -> Any:
    return app.atlas.landmasses()


@router.route("GET", "/api/feature/{id}/parts")
def parts(app: AtlasApp, req: Request) -> Any:
    with app.lock:
        fid = int(req.params["id"])
        (f,) = app.world.territories([fid])
        return {"id": fid, "name": app.world.name(fid), "parts": app.world.parts(fid, req.int_query("limit", 100, 1, 500)),
                "landmasses": [{"id": k, "cells": v} for k, v in app.world.continents_of(fid).items()]}


@router.route("POST", "/api/select")
def select(app: AtlasApp, req: Request) -> Any:
    """The territories and landmasses (islands, continents) whose cells lie inside a drawn outline, with the number of cells in each."""
    body = req.json()
    with app.lock:
        w = app.world
        cells = G.polygon_cells(AtlasApp._points(body), w.w, w.h, max_vertices=app.settings.max_polygon_vertices)
        ids, n = np.unique(w.owners[cells], return_counts=True)
        counts = w.counts()
        territories = [{"id": int(i), "cells": int(c)} for i, c in zip(ids, n) if w.is_active(w.features[int(i)], counts) and w.features[int(i)]["type"] in TERRITORY]
        lm = w.landmass[cells]
        mids, mn = np.unique(lm[lm > 0], return_counts=True)
        return {"cells": int(cells.size), "territories": sorted(territories, key=lambda r: -r["cells"]), "landmasses": [{"id": int(i), "cells": int(c)} for i, c in zip(mids, mn)]}


# ---------------------------------------------------------------------------------------------------------------------- changing the world
@router.route("POST", "/api/ops/{op}")
def operation(app: AtlasApp, req: Request) -> Any:
    """Preview an operation (``commit`` false) or preview and apply it in one step (``commit`` true)."""
    body = req.json()
    commit = body.pop("commit", False)
    if not isinstance(commit, bool):
        raise BadRequest("'commit' must be true or false.")
    with app.lock:
        p = app.preview(req.params["op"], body)
        view = proposal_view(p, app)
        if not commit:
            return view
        return committed(app, *app.commit(p.token))


def committed(app: AtlasApp, p: Proposal, entry: dict[str, Any]) -> dict[str, Any]:
    return {**proposal_view(p, app), "committed": True, "world": app.summary(), **stats_delta(app, touched(p.changed, p.cells))}


@router.route("POST", "/api/commit")
def commit(app: AtlasApp, req: Request) -> Any:
    token = req.json().get("token")
    if not isinstance(token, str):
        raise BadRequest("Give the token of the preview to apply.")
    with app.lock:
        return committed(app, *app.commit(token))


@router.route("POST", "/api/history/{direction}")
def history_step(app: AtlasApp, req: Request) -> Any:
    direction = {"undo": -1, "redo": 1}.get(req.params["direction"])
    if direction is None:
        raise BadRequest("Use undo or redo.")
    with app.lock:
        entry = app.travel(direction)
        records = entry["before"] if direction < 0 else entry["after"]
        return {"direction": direction, "label": entry["label"], "patch": entry["cells"], "records": {k: public(v) for k, v in records.items()}, "world": app.summary(),
                **stats_delta(app, touched(records, entry["cells"]))}


@router.route("GET", "/api/history")
def history(app: AtlasApp, req: Request) -> Any:
    with app.lock:
        return {**app.summary(), "steps": [{"label": e["label"], "at": e["at"], "cells": sum(r[1] for r in e["cells"])} for e in app.world.history]}


# ---------------------------------------------------------------------------------------------------------------------- the Spatial Agent
@router.route("GET", "/api/analyse")
def analyse(app: AtlasApp, req: Request) -> Any:
    with app.lock:
        return app.bridge.analyse(app.world, ids_query(req, limit=40))


@router.route("GET", "/api/nearby")
def nearby(app: AtlasApp, req: Request) -> Any:
    try:
        degrees = float(req.str_query("degrees", "20", 20))
    except ValueError:
        raise BadRequest("'degrees' must be a number.") from None
    with app.lock:
        return app.bridge.nearby(app.world, ids_query(req, "id", 1)[0], degrees)


@router.route("GET", "/api/connected")
def connected(app: AtlasApp, req: Request) -> Any:
    with app.lock:
        return app.bridge.connected(app.world, ids_query(req, "id", 1)[0])


@router.route("GET", "/api/agent")
def agent(app: AtlasApp, req: Request) -> Any:
    with app.lock:
        hub = app.bridge.hub
        return {**app.bridge.status(), "health": hub.health(), "agents": hub.status(), "recent": hub.calls[-20:]}


# ---------------------------------------------------------------------------------------------------------------------- settings, files
@router.route("GET", "/api/prefs")
def prefs_get(app: AtlasApp, req: Request) -> Any:
    from .preferences import DEFAULTS
    return {**DEFAULTS, **app.prefs.snapshot()}


@router.route("PUT", "/api/prefs")
def prefs_put(app: AtlasApp, req: Request) -> Any:
    from .preferences import DEFAULTS
    return {**DEFAULTS, **app.prefs.update(req.json())}


@router.route("GET", "/api/backups")
def backups(app: AtlasApp, req: Request) -> Any:
    return app.store.backups()


@router.route("POST", "/api/backups")
def backup_now(app: AtlasApp, req: Request) -> Any:
    with app.lock:
        app.store.save(app.world)
        return {"name": app.store.backup("manual").name, "backups": app.store.backups()}


@router.route("GET", "/api/export")
def export(app: AtlasApp, req: Request) -> Response:
    with app.lock:
        data = app.world.export()
    return file_response(json.dumps(data, separators=(",", ":")).encode("utf-8"), f"{app.world.dataset}.atlas.json", "application/json")
