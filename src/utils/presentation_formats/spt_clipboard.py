"""Slides and objects lifted out of a presentation, to be pasted into this one or another.

A clip is plain data that owns everything it needs: copies of the elements, their animation tracks and the images
they show. Pasting always makes new identities, so the same clip can be pasted any number of times.
"""
from __future__ import annotations

from copy import deepcopy

from . import spt_interactions
from .spt_margins import fit_guides
from .spt_morph_spec import remap_transition

from .utils.spt_errors import ReferenceError, ValidationError
from .spt_groups import is_plain
from .utils.spt_helpers import new_id


def _slide(data, slide_id):
    for slide in data["slides"]:
        if slide["id"] == slide_id:
            return slide
    raise ReferenceError("slide does not exist")


def make_clip(data, assets, slide_id, element_ids=None):
    """The whole slide, or only selected objects. `assets=None` is for same-document duplication only."""
    if isinstance(slide_id, list) and element_ids is None:
        chosen = set(slide_id)
        if not chosen or len(chosen) != len(slide_id) or not chosen <= set(data["slide_order"]):
            raise ValidationError("Select distinct slides in the presentation.")
        items = [make_clip(data, assets, sid) for sid in data["slide_order"] if sid in chosen]
        combined = {k: v for item in items for k, v in item.pop("assets").items()}
        return {"kind": "slides", "items": items, "assets": combined}
    slide = _slide(data, slide_id)
    if element_ids is None:
        wanted = list(slide["object_ids"])
    else:
        chosen = set(element_ids)
        if not chosen or chosen - set(slide["object_ids"]):
            raise ValidationError("select objects on this slide")
        while True:
            children = {i for i in slide["object_ids"] if data["elements"][i]["parent_id"] in chosen}
            if children <= chosen:
                break
            chosen |= children
        # A group whose members are all chosen is copied as a group.
        for parent in {data["elements"][i]["parent_id"] for i in chosen} - {None}:
            if is_plain(data["elements"][parent]) and {
                    i for i in slide["object_ids"] if data["elements"][i]["parent_id"] == parent} <= chosen:
                chosen.add(parent)
        wanted = [i for i in slide["object_ids"] if i in chosen]
    from .spt_layers import superimposed
    if set(wanted) & {r["element_id"] for r in superimposed(data)}:
        raise ValidationError("Demote superimposed objects before copying them or their source slide.")
    elements = [deepcopy(data["elements"][i]) for i in wanted]
    used = {e["payload"]["asset_id"] for e in elements if e["payload"].get("asset_id")}
    selected = set(wanted)
    tracks = [deepcopy(t) for t in slide["timeline"]["tracks"] if t["target_id"] in selected
              and ("morph" not in t or t["morph"]["to"] in selected)]
    used.update(t["sound"]["asset_id"] for t in tracks if t.get("sound"))
    if element_ids is None and slide["transition"].get("sound"):
        used.add(slide["transition"]["sound"]["asset_id"])
    clip = {
        "kind": "slide" if element_ids is None else "elements",
        "source_slide_id": slide_id,
        "source_document": data["document_id"],
        "elements": elements,
        "tracks": tracks,
        "assets": {i: (deepcopy(data["assets"][i]), assets[i]) for i in used} if assets is not None else {},
    }
    if element_ids is None:
        layout = next((l for l in data["layouts"] if l["id"] == slide["layout_id"]), None)
        if layout and (layout.get("role") or layout.get("placeholders")):
            # A slide from a template brings its layout, so it still looks right in a deck that lacks it.
            clip["layout"] = deepcopy(layout)
            clip["master"] = deepcopy(next(m for m in data["masters"] if m["id"] == layout["master_id"]))
            clip["theme"] = deepcopy(data["theme"])
        clip["slide"] = deepcopy(slide)
        clip["guides"] = [dict(g) for g in data["extensions"].get("guides", []) if g["scope"] == slide_id]
    return clip


def _fresh(elements, slide_ids, source_slide_id, new_slide_id, slides=None, objects=None):
    """Copies with new ids, parents following along and links kept only where their slide still exists."""
    mapping = {e["id"]: objects[e["id"]] if objects else new_id() for e in elements}
    copies = []
    for element in elements:
        copy = deepcopy(element)
        copy.setdefault("lineage", element["id"])
        copy["id"] = mapping[element["id"]]
        copy["parent_id"] = mapping.get(copy["parent_id"])
        if copy["kind"] == "connector":
            from .spt_connectors import rebind
            copy["payload"] = rebind(copy["payload"], mapping, copy["bounds"])
        target = copy.get("action", {}).get("slide_id")
        if target is not None:
            if slides and target in slides:
                copy["action"]["slide_id"] = slides[target]
            elif target == source_slide_id and new_slide_id:
                copy["action"]["slide_id"] = new_slide_id
            elif target not in slide_ids:
                del copy["action"]
        redirects = dict(slides or {})
        if source_slide_id and new_slide_id:
            redirects[source_slide_id] = new_slide_id
        spt_interactions.remap(copy, redirects, set(slide_ids) | set(redirects.values()))
        copies.append(copy)
    return copies, mapping


def _moved_tracks(tracks, mapping, order):
    copies = []
    for track in sorted(tracks, key=lambda t: t.get("order", 0)):
        copy = deepcopy(track)
        if "morph" in copy:
            if copy["morph"]["to"] not in mapping:
                continue
            copy["morph"]["to"] = mapping[copy["morph"]["to"]]
        copy.update(id=new_id(), target_id=mapping[track["target_id"]], order=order + len(copies))
        copies.append(copy)
    return copies


def _adopt_layout(work, operation):
    """The layout a pasted slide needs in this deck: the same template's layout if the deck has it, else a copy of the one carried."""
    layout, master = operation.get("layout"), operation.get("master")
    if not layout or not master:
        return None
    ident = master.get("template")
    for held in work["masters"]:
        if ident and held.get("template") == ident:
            found = next((l for l in work["layouts"] if l["master_id"] == held["id"] and l.get("key") == layout.get("key")), None)
            if found:
                return found["id"]
            break
    else:
        held = None
    if held is None:
        held = {**deepcopy(master), "id": new_id()}
        work["masters"].append(held)
    copy = {**deepcopy(layout), "id": new_id(), "master_id": held["id"]}
    work["layouts"].append(copy)
    carried = (operation.get("theme") or {}).get("colors", {})
    work["theme"] = {**work["theme"], "colors": {**carried, **work["theme"].get("colors", {})}}   # only colours the deck lacks
    return copy["id"]


def paste_slides(work, operation):
    items = operation["items"]
    slides = {item["slide"]["id"]: new_id() for item in items}
    objects = {e["id"]: new_id() for item in items for e in item["elements"]}
    index = operation.get("index", len(work["slides"]))
    added = []
    for offset, item in enumerate(items):
        added.extend(paste_slide(work, {**item, "index": index + offset,
                                       "slide_id": slides[item["slide"]["id"]]}, slides, objects))
    return added


def paste_slide(work, operation, slides=None, objects=None):
    """Insert a copy of the clipped slide at `index`. Returns the ids it created."""
    source = operation["slide"]
    slide = deepcopy(source)
    slide["id"] = operation.get("slide_id") or new_id()
    slide["title"] = operation.get("title", source["title"])
    if any(s["id"] == slide["id"] for s in work["slides"]):
        raise ValidationError("slide id already exists")
    if slide["layout_id"] not in {x["id"] for x in work["layouts"]}:
        slide["layout_id"] = _adopt_layout(work, operation) or work["layouts"][0]["id"]
    slide_ids = {s["id"] for s in work["slides"]}
    foreign = operation.get("source_document", work["document_id"]) != work["document_id"]
    if foreign and any(spt_interactions.interactive(e) for e in operation["elements"]):
        raise ValidationError("Cross-deck paste of declarative actions or bindings requires their variable definitions; copy the whole deck instead.")
    elements, mapping = _fresh(operation["elements"], set() if foreign else slide_ids, source["id"],
                               slide["id"], slides, objects)
    known = set() if foreign else set(work["elements"])
    if objects:
        spec = slide["transition"].get("morph", {})
        for link in spec.get("links", []):
            link["from"] = objects.get(link["from"], link["from"])
        known.update(objects.values())
    remap_transition(slide, known, objects or mapping)
    slide["object_ids"] = [mapping[i] for i in source["object_ids"]]
    slide["reading_order"] = [mapping[i] for i in source["reading_order"]]
    slide["timeline"] = {"tracks": _moved_tracks(operation["tracks"], mapping, 0),
                         "events": deepcopy(source["timeline"]["events"])}
    index = operation.get("index", len(work["slides"]))
    if type(index) is not int or not 0 <= index <= len(work["slides"]):
        raise ValidationError("invalid slide index")
    for element in elements:
        work["elements"][element["id"]] = element
    work["slides"].insert(index, slide)
    work["slide_order"].insert(index, slide["id"])
    fit_guides(work, operation.get("guides", []), slide["id"])
    return [slide["id"], *mapping.values()]


def paste_elements(work, operation):
    """Add copies of the clipped objects on top of a slide, shifted aside if they would hide the originals exactly."""
    slide = _slide(work, operation["slide_id"])
    local = operation.get("source_document", work["document_id"]) == work["document_id"]
    if not local and any(spt_interactions.interactive(e) for e in operation["elements"]):
        raise ValidationError("Cross-deck paste of declarative actions or bindings requires their variable definitions; copy the whole deck instead.")
    elements, mapping = _fresh(operation["elements"], set(work["slide_order"]) if local else set(),
                               operation.get("source_slide_id"), None)
    if not elements:
        raise ValidationError("there is nothing to paste")
    present = [work["elements"][i] for i in slide["object_ids"]]
    taken = {(e["bounds"]["x"], e["bounds"]["y"], e["bounds"]["width"], e["bounds"]["height"]) for e in present}
    # What sits in slide coordinates and so can be nudged aside; a plain group itself must stay at the origin.
    plain = {e["id"] for e in elements if is_plain(e)}
    roots = [e for e in elements if (e["parent_id"] is None and e["id"] not in plain) or e["parent_id"] in plain]
    step = 0
    while any((e["bounds"]["x"] + step, e["bounds"]["y"] + step, e["bounds"]["width"], e["bounds"]["height"]) in taken
              for e in roots):
        step += 16
    for element in roots:
        element["bounds"]["x"] += step
        element["bounds"]["y"] += step
    lift = max((e["z_index"] for e in present), default=-1) + 1 - min(e["z_index"] for e in elements)
    for element in elements:
        element["z_index"] += lift
        work["elements"][element["id"]] = element
        slide["object_ids"].append(element["id"])
        slide["reading_order"].append(element["id"])
    order = max((t.get("order", 0) for t in slide["timeline"]["tracks"]), default=-1) + 1
    slide["timeline"]["tracks"].extend(_moved_tracks(operation["tracks"], mapping, order))
    return list(mapping.values())
