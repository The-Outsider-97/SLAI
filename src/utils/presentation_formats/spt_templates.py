"""Native presentation templates: a theme, master art, role-aware layouts and semantic placeholders.

Nothing here is a second file format. A template is applied by writing ordinary theme, master and layout records into the
presentation, so a saved `.spt` renders on its own when the template that made it is gone. The cascade is

    theme -> master -> layout -> placeholder -> slide object

where master art is stored once on the master and drawn beneath every slide that uses one of its layouts.
"""
from __future__ import annotations

import re
from copy import deepcopy

from .spt_elements import bounds as check_bounds, new_element, shape_payload, text_payload
from .utils.spt_errors import ReferenceError, ValidationError
from .utils.spt_helpers import json_safe, new_id

LAYOUT_ROLES = ("title", "section", "content", "two-column", "text-image", "full-image", "data", "summary", "closing", "blank")
PLACEHOLDER_ROLES = ("title", "subtitle", "body", "body2", "image", "author", "date")
OBJECT_KINDS = ("shape", "text", "image", "sdrw")
CANVAS = (960.0, 540.0)  # the size built-in templates are drawn at; other canvases are scaled from it
MAX_LAYOUTS, MAX_OBJECTS, MAX_PLACEHOLDERS = 64, 200, 24
KEY = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}\Z")
PROMPTS = {"title": "Click to add title", "subtitle": "Click to add subtitle", "body": "Click to add text",
           "body2": "Click to add text", "image": "Click to add an image", "author": "Click to add author",
           "date": "Click to add date"}
NAMES = {"title": "Title slide", "section": "Section divider", "content": "Title and content", "two-column": "Two columns",
         "text-image": "Text and image", "full-image": "Full image", "data": "Data and diagram", "summary": "Summary",
         "closing": "Closing", "blank": "Blank"}
FIELDS = ("{slide_number}", "{slides}")  # replaced while a slide is drawn


# ------------------------------------------------------------------ the definition

def _style(value):
    from .spt_paint import check_style
    return check_style(json_safe(value or {}))


def _object(value, canvas=None):
    if not isinstance(value, dict) or value.get("kind") not in OBJECT_KINDS or not isinstance(value.get("id"), str):
        raise ValidationError("a template object needs an id and a kind of shape, text, image or sdrw")
    out = {"id": value["id"][:48], "kind": value["kind"], "name": str(value.get("name") or value["kind"].title())[:120],
           "bounds": check_bounds(value["bounds"]), "style": _style(value.get("style")),
           "payload": json_safe(value.get("payload") or {})}
    if value["kind"] == "text" and not isinstance(out["payload"].get("paragraphs"), list):
        raise ValidationError("template text needs paragraphs")
    if value["kind"] in {"image", "sdrw"} and not out["payload"].get("asset_id"):
        raise ValidationError("template pictures need an asset")
    if "geometry" in out["payload"]:
        from .spt_interpolation import checked_geometry
        checked_geometry(out["payload"]["geometry"])
    rotation = (value.get("transform") or {}).get("rotation")
    if rotation:
        out["transform"] = {"rotation": float(rotation)}
    return out


def _placeholder(value):
    if not isinstance(value, dict) or value.get("role") not in PLACEHOLDER_ROLES or not isinstance(value.get("id"), str):
        raise ValidationError("a placeholder needs an id and a role of " + ", ".join(PLACEHOLDER_ROLES))
    out = {"id": value["id"][:48], "role": value["role"], "name": str(value.get("name") or value["role"].title())[:120],
           "bounds": check_bounds(value["bounds"]), "style": _style(value.get("style")),
           "prompt": str(value.get("prompt") or PROMPTS[value["role"]])[:200]}
    if value.get("kind") == "shape" and value["role"] != "image":
        out["kind"] = "shape"   # words on a filled box, such as a caption bar
    return out


def validate_template(value):
    """A clean copy of a template definition, or a ValidationError saying what is wrong."""
    if not isinstance(value, dict) or not isinstance(value.get("id"), str) or not KEY.match(value["id"]):
        raise ValidationError("a template needs a short lower-case id")
    name = str(value.get("name") or "").strip()
    if not 1 <= len(name) <= 120:
        raise ValidationError("a template needs a name of up to 120 characters")
    layouts, keys = [], set()
    for layout in value.get("layouts") or []:
        if not isinstance(layout, dict) or not KEY.match(str(layout.get("key"))) or layout["key"] in keys:
            raise ValidationError("every layout needs its own short key")
        if layout.get("role") not in LAYOUT_ROLES:
            raise ValidationError("a layout role is one of " + ", ".join(LAYOUT_ROLES))
        keys.add(layout["key"])
        layouts.append({"key": layout["key"], "role": layout["role"], "name": str(layout.get("name") or NAMES[layout["role"]])[:120],
                        "style": _style(layout.get("style")), "background": json_safe(layout.get("background") or {}),
                        "objects": [_object(o) for o in layout.get("objects") or []][:MAX_OBJECTS],
                        "placeholders": [_placeholder(p) for p in layout.get("placeholders") or []][:MAX_PLACEHOLDERS],
                        **({"transition": json_safe(layout["transition"])} if layout.get("transition") else {})})
        ids = [p["id"] for p in layouts[-1]["placeholders"]]
        if len(set(ids)) != len(ids):
            raise ValidationError("placeholders in one layout need different ids")
    if not layouts or len(layouts) > MAX_LAYOUTS:
        raise ValidationError(f"a template has 1 to {MAX_LAYOUTS} layouts")
    master = value.get("master") or {}
    size = value.get("canvas") or {"width": CANVAS[0], "height": CANVAS[1]}
    out = {"id": value["id"], "name": name, "description": str(value.get("description") or "")[:500],
           "category": str(value.get("category") or "General")[:60], "version": int(value.get("version") or 1),
           "builtin": bool(value.get("builtin")),
           "canvas": {"width": float(size["width"]), "height": float(size["height"])},
           "theme": json_safe(value.get("theme") or {}),
           "master": {"style": _style(master.get("style")), "objects": [_object(o) for o in master.get("objects") or []][:MAX_OBJECTS]},
           "layouts": layouts}
    if not isinstance(out["theme"].get("colors"), dict):
        raise ValidationError("a template theme needs colors")
    if value.get("margins"):
        out["margins"] = json_safe(value["margins"])
    if value.get("guides"):
        out["guides"] = json_safe(value["guides"])
    if value.get("assets"):
        out["assets"] = json_safe(value["assets"])
    out["theme"].setdefault("name", name)
    return out


def summary(template):
    """What the browser lists: no geometry, only what is needed to choose."""
    return {"id": template["id"], "name": template["name"], "description": template.get("description", ""),
            "category": template.get("category", "General"), "version": template.get("version", 1),
            "builtin": bool(template.get("builtin")), "colors": template["theme"].get("colors", {}),
            "fonts": template["theme"].get("fonts", {}),
            "layouts": [{"key": l["key"], "role": l["role"], "name": l["name"]} for l in template["layouts"]]}


# ------------------------------------------------------------------ fitting a template to a canvas

def _scale_style(style, k):
    out = dict(style)
    for key in ("font_size", "padding", "stroke_width", "corner_radius", "letter_spacing", "paragraph_spacing"):
        if isinstance(out.get(key), (int, float)):
            out[key] = round(out[key] * k, 3)
    from .spt_paint import scale as scale_paint
    return scale_paint(out, k)


def _scale_payload(payload, k):
    if k == 1 or "paragraphs" not in payload:
        return payload
    out = deepcopy(payload)
    for paragraph in out["paragraphs"]:
        paragraph["style"] = _scale_style(paragraph.get("style", {}), k)
        for run in paragraph.get("runs", []):
            run["style"] = _scale_style(run.get("style", {}), k)
    return out


def _fit(item, sx, sy, k):
    box = item["bounds"]
    out = {**item, "bounds": {"x": round(box["x"]*sx, 3), "y": round(box["y"]*sy, 3),
                              "width": round(box["width"]*sx, 3), "height": round(box["height"]*sy, 3)},
           "style": _scale_style(item.get("style", {}), k)}
    if "payload" in item:
        out["payload"] = _scale_payload(item["payload"], k)
    return out


def fitted(template, canvas):
    """The template drawn for `canvas`: positions follow each axis, type follows the smaller of the two."""
    sx, sy = canvas["width"] / template["canvas"]["width"], canvas["height"] / template["canvas"]["height"]
    if abs(sx - 1) < 1e-9 and abs(sy - 1) < 1e-9:
        return template
    k = min(sx, sy)
    out = deepcopy(template)
    out["canvas"] = {"width": canvas["width"], "height": canvas["height"]}
    out["master"]["objects"] = [_fit(o, sx, sy, k) for o in template["master"]["objects"]]
    for layout in out["layouts"]:
        layout["objects"] = [_fit(o, sx, sy, k) for o in layout["objects"]]
        layout["placeholders"] = [_fit(p, sx, sy, k) for p in layout["placeholders"]]
    return out


def validate_records(masters, layouts, asset_ids):
    """The optional template fields a deck may carry on its masters and layouts."""
    for master in masters:
        for item in master.get("objects", []):
            _object(item)
            if item["payload"].get("asset_id") and item["payload"]["asset_id"] not in asset_ids:
                raise ValidationError("master art refers to a missing asset")
        found = master.get("template")
        if found is not None and (not isinstance(found, dict) or set(found) != {"id", "name", "version", "builtin"}):
            raise ValidationError("a master's template record has an id, name, version and builtin flag")
    for layout in layouts:
        if "role" in layout and layout["role"] not in LAYOUT_ROLES:
            raise ValidationError("a layout role is one of " + ", ".join(LAYOUT_ROLES))
        ids = [p["id"] for p in map(_placeholder, layout.get("placeholders", []))]
        if len(set(ids)) != len(ids):
            raise ValidationError("placeholders in one layout need different ids")
        for item in layout.get("objects", []):
            _object(item)
            if item["payload"].get("asset_id") and item["payload"]["asset_id"] not in asset_ids:
                raise ValidationError("layout art refers to a missing asset")


# ------------------------------------------------------------------ writing a template into a document

def _ident(template):
    return {"id": template["id"], "name": template["name"], "version": template["version"], "builtin": template["builtin"]}


def install(work, template, *, assets=()):
    """Add the template's master and layouts (or find the ones already there). Returns (master, {layout key: layout})."""
    template = fitted(template, work["canvas"])
    for master in work["masters"]:
        found = master.get("template")
        if found and found["id"] == template["id"] and found["version"] == template["version"]:
            layouts = {l["key"]: l for l in work["layouts"] if l["master_id"] == master["id"] and "key" in l}
            if set(layouts) == {l["key"] for l in template["layouts"]}:
                return master, layouts
    master = {"id": new_id(), "name": template["name"], "style": deepcopy(template["master"]["style"]),
              "objects": deepcopy(template["master"]["objects"]), "template": _ident(template)}
    work["masters"].append(master)
    layouts = {}
    for item in template["layouts"]:
        layout = {"id": new_id(), "master_id": master["id"], "name": item["name"], "key": item["key"], "role": item["role"],
                  "style": deepcopy(item["style"]), "background": deepcopy(item["background"]),
                  "placeholders": deepcopy(item["placeholders"]), "objects": deepcopy(item["objects"])}
        if item.get("transition"):
            layout["transition"] = deepcopy(item["transition"])
        work["layouts"].append(layout)
        layouts[item["key"]] = layout
    return master, layouts


def _template_of(work, layout):
    master = next((m for m in work["masters"] if m["id"] == layout["master_id"]), {})
    return (master.get("template") or {}).get("id")


def role_of(work, slide):
    layout = next((l for l in work["layouts"] if l["id"] == slide["layout_id"]), None)
    return (layout or {}).get("role")


def pick_layout(layouts, role):
    """The layout of a template that plays `role`; a role it lacks falls back to the plain content layout."""
    for wanted in (role, "content", "blank"):
        for layout in layouts.values():
            if layout["role"] == wanted:
                return layout
    return next(iter(layouts.values()))


def _text(element):
    return "".join(r["text"] for p in element["payload"].get("paragraphs", []) for r in p["runs"]).strip()


def is_empty_placeholder(element):
    link = element.get("placeholder")
    if not link:
        return False
    if link["role"] == "image":
        return element["kind"] == "shape" and "paragraphs" not in element["payload"]
    return not _text(element)


def _blank_element(placeholder, z):
    """The editable object a placeholder becomes on a slide: a text box for words, an empty frame for a picture.
    It carries no style of its own, so the layout's styling reaches it through the cascade and a layout change restyles it."""
    image = placeholder["role"] == "image"
    boxed = placeholder.get("kind") == "shape"
    kind = "shape" if image or boxed else "text"
    payload = {"shape": "rect"} if image else (shape_payload("rect", "") if boxed else text_payload(""))
    element = new_element(kind, placeholder["bounds"], name=placeholder["name"], payload=payload, z_index=z,
                          role="decorative" if image else {"title": "title", "subtitle": "heading"}.get(placeholder["role"], "paragraph"))
    if image:
        element["style"] = {"fill": "none", "stroke": "none"}
    element["placeholder"] = {"id": placeholder["id"], "role": placeholder["role"]}
    return element


def _words(element):
    return len(_text(element).split())


def _near(a, b):
    return all(abs(a[k] - b[k]) < .5 for k in ("x", "y", "width", "height"))


def _bind(work, slide, layout, customised=None):
    """Give the slide's objects the layout's placeholders. Nothing is deleted unless it is an empty frame, and nothing the
    layout cannot hold is moved or dropped. `customised` lists placeholders the person already moved or resized, which keep
    their place when a newer version of the same layout is brought in. Returns warnings."""
    warnings = []
    customised = customised or {}
    elements = work["elements"]
    slots = list(layout["placeholders"])
    owned = [elements[i] for i in slide["object_ids"] if elements[i]["parent_id"] is None]
    free = lambda element: not element["locked"] and "action" not in element and "session_binding" not in element
    used = set()

    def put(element, slot):
        if element["id"] in customised:
            warnings.append(f"“{element['name']}” keeps the size and place you gave it.")
            element["placeholder"] = {"id": slot["id"], "role": slot["role"]}
            used.add(slot["id"])
            return
        element["bounds"] = {**element["bounds"], **{k: slot["bounds"][k] for k in ("x", "y", "width")}}
        if element["kind"] == "text" and element["style"].get("text_fit") != "grow":
            element["bounds"]["height"] = slot["bounds"]["height"]
        elif element["kind"] != "text":
            element["bounds"]["height"] = slot["bounds"]["height"]
        element["placeholder"] = {"id": slot["id"], "role": slot["role"]}
        used.add(slot["id"])

    # 1. Objects that already hold words or a picture in a placeholder keep their role.
    for element in [e for e in owned if e.get("placeholder") and not is_empty_placeholder(e)]:
        slot = next((s for s in slots if s["role"] == element["placeholder"]["role"] and s["id"] not in used), None)
        if slot:
            put(element, slot)
        else:
            del element["placeholder"]
            warnings.append(f"“{element['name']}” has no place in this layout and was kept where it was.")
    # 2. Loose words and pictures take what is left, the biggest and highest text first.
    loose = [e for e in owned if e["id"] in elements and not e.get("placeholder") and free(e)]
    words = sorted([e for e in loose if e["kind"] in {"text"} and _text(e)],
                   key=lambda e: (-(e["style"].get("font_size") or 0), e["bounds"]["y"], e["bounds"]["x"]))
    for number, element in enumerate(words):
        # The first and biggest words become the title; a lone small paragraph is body text, not a heading.
        heading = number == 0 and (len(words) > 1 or (element["style"].get("font_size") or 0) >= 24 or not element["style"].get("font_size"))
        order = ("title", "subtitle", "body", "body2", "author", "date") if heading else ("body", "subtitle", "body2", "author", "date")
        slot = next((s for role in order for s in slots if s["role"] == role and s["id"] not in used), None)
        if slot:
            put(element, slot)
    pictures = [e for e in loose if e["kind"] in {"image", "sdrw"}]
    for element in pictures:
        slot = next((s for s in slots if s["id"] not in used and s["role"] == "image"), None)
        if slot:
            put(element, slot)
            element["payload"] = {**element["payload"], "fit": element["payload"].get("fit", "cover") if element["kind"] == "image" else element["payload"].get("fit", "contain")}
    kept = [e for e in loose if e["id"] in elements and not e.get("placeholder")]
    if kept:
        warnings.append(f"{len(kept)} object{'s were' if len(kept) != 1 else ' was'} kept where {'they were' if len(kept) != 1 else 'it was'}"
                        " because this layout has no place for " + ("them." if len(kept) != 1 else "it."))
    # 3. Empty placeholders move to a free slot of their role, or go; nothing was typed in them.
    for element in [e for e in owned if e["id"] in elements and e.get("placeholder") and is_empty_placeholder(e)]:
        slot = next((s for s in slots if s["role"] == element["placeholder"]["role"] and s["id"] not in used), None)
        if slot:
            put(element, slot)
        else:
            slide["object_ids"].remove(element["id"])
            if element["id"] in slide["reading_order"]:
                slide["reading_order"].remove(element["id"])
            del elements[element["id"]]
    # 3. The layout's own slots start out empty so the slide reads like its layout.
    top = max((e["z_index"] for e in elements.values()), default=0) + 1
    for slot in slots:
        if slot["id"] in used:
            continue
        element = _blank_element(slot, top)
        top += 1
        elements[element["id"]] = element
        slide["object_ids"].append(element["id"])
        slide["reading_order"].append(element["id"])
    return warnings


def set_slide_layout(work, slide, layout, *, bind=True):
    old = next((l for l in work["layouts"] if l["id"] == slide["layout_id"]), None)
    customised = {}
    if old and old["id"] != layout["id"] and old.get("key") and old.get("key") == layout.get("key"):
        # A newer version of the same layout: objects the person has moved or resized are theirs now.
        slots = {p["id"]: p["bounds"] for p in old.get("placeholders", [])}
        for eid in slide["object_ids"]:
            element = work["elements"][eid]
            link = element.get("placeholder")
            if link and link["id"] in slots and not _near(element["bounds"], slots[link["id"]]) and not is_empty_placeholder(element):
                customised[eid] = True
    slide["layout_id"] = layout["id"]
    return _bind(work, slide, layout, customised) if bind else []


def _drop_unused(work):
    """A presentation keeps only the masters and layouts its slides use, so it stays self-contained and small."""
    used = {s["layout_id"] for s in work["slides"]}
    work["layouts"] = [l for l in work["layouts"] if l["id"] in used]
    masters = {l["master_id"] for l in work["layouts"]}
    work["masters"] = [m for m in work["masters"] if m["id"] in masters]


def infer_role(work, slide, index):
    """A slide without a layout role: the first one with words reads as the title slide, an empty one as blank."""
    text = [work["elements"][i] for i in slide["object_ids"] if work["elements"][i]["kind"] in {"text", "shape"} and _text(work["elements"][i])]
    if index == 0 and (text or not slide["object_ids"]):
        return "title"      # a first slide that was never given a role is the title slide, written or still empty
    if not slide["object_ids"]:
        return "blank"
    return "content"


def apply_template(work, template, *, scope="all", slide_ids=None, layout_key=None):
    """Write `template` into `work`. `scope` is "theme" (colours and type only), "layout" (the chosen slides take one layout)
    or "all" (every slide takes the layout that plays its role). Returns (changed ids, warnings)."""
    if scope not in {"theme", "layout", "all", "insert"}:
        raise ValidationError("choose theme, layout, all or insert")
    template = validate_template(template)
    changed, warnings = {work["document_id"]}, []
    if scope in {"theme", "all"} or not templates_in(work):
        work["theme"] = {**deepcopy(template["theme"])}
    else:   # one layout or slide from another design takes the deck's look, and only fills in the colours the deck lacks
        work["theme"] = {**work["theme"], "colors": {**template["theme"]["colors"], **work["theme"].get("colors", {})}}
    if scope == "theme":
        return changed, warnings
    master, layouts = install(work, template)
    slides = {s["id"]: s for s in work["slides"]}
    if scope == "insert":
        layout = layouts.get(layout_key)
        if layout is None:
            raise ReferenceError("the template has no such layout")
        at = slide_ids[0] if slide_ids else None
        index = next((i + 1 for i, s in enumerate(work["slides"]) if s["id"] == at), len(work["slides"]))
        slide = new_slide_with(work, layout["id"], index=index)
        changed.update({slide["id"], *slide["object_ids"]})
        return changed, warnings
    if scope == "layout":
        chosen = list(slide_ids or [])
        if not chosen or any(i not in slides for i in chosen):
            raise ReferenceError("choose slides to take the layout")
        layout = layouts.get(layout_key)
        if layout is None:
            raise ReferenceError("the template has no such layout")
        for slide_id in chosen:
            warnings += set_slide_layout(work, slides[slide_id], layout)
            changed.add(slide_id)
    else:
        for index, slide in enumerate(work["slides"]):
            role = role_of(work, slide) or infer_role(work, slide, index)
            current = next((l for l in work["layouts"] if l["id"] == slide["layout_id"]), {})
            same = layouts.get(current.get("key")) if current.get("key") and _template_of(work, current) == template["id"] else None
            warnings += set_slide_layout(work, slide, same or pick_layout(layouts, role))
            changed.add(slide["id"])
        if template.get("margins"):
            work["extensions"]["margins"] = deepcopy(template["margins"])
        if template.get("guides"):
            work["extensions"]["guides"] = [{**g, "id": g["id"]} for g in template["guides"]]
    _drop_unused(work)
    return changed, warnings


def new_slide_with(work, template_layout_id, *, slide_id=None, title=None, index=None):
    from .spt_slides import new_slide
    layout = next((l for l in work["layouts"] if l["id"] == template_layout_id), None)
    if layout is None:
        raise ReferenceError("layout does not exist")
    slide = new_slide(layout["id"], slide_id=slide_id, title=title or layout["name"])
    index = len(work["slides"]) if index is None else index
    work["slides"].insert(index, slide)
    work["slide_order"].insert(index, slide["id"])
    _bind(work, slide, layout)
    if layout.get("transition"):
        slide["transition"] = deepcopy(layout["transition"])
    return slide


def restore_placeholder(work, element_id):
    """Put a placeholder object back where its layout puts it, with the layout's type."""
    element = work["elements"].get(element_id)
    if element is None or "placeholder" not in element:
        raise ReferenceError("this object is not a placeholder")
    slide = next(s for s in work["slides"] if element_id in s["object_ids"])
    layout = next(l for l in work["layouts"] if l["id"] == slide["layout_id"])
    slot = next((p for p in layout["placeholders"] if p["id"] == element["placeholder"]["id"]), None)
    if slot is None:
        raise ReferenceError("the layout no longer has this placeholder")
    element["bounds"] = {**element["bounds"], **slot["bounds"]}
    element["style"] = {k: v for k, v in element["style"].items() if k not in slot["style"] and k not in
                        {"font_size", "font_weight", "color", "font_family", "align", "vertical_align", "line_spacing"}}
    for paragraph in element["payload"].get("paragraphs", []):
        paragraph["style"] = {}
        for run in paragraph["runs"]:
            run["style"] = {}


def use_placeholder(work, empty_id, content_id):
    """A picture dropped on an empty image frame takes the frame's place and role; the frame goes."""
    empty, content = work["elements"].get(empty_id), work["elements"].get(content_id)
    if empty is None or content is None or not is_empty_placeholder(empty):
        raise ReferenceError("choose an empty placeholder and the object to put in it")
    slide = next(s for s in work["slides"] if empty_id in s["object_ids"])
    if content_id not in slide["object_ids"]:
        raise ValidationError("both objects must be on the same slide")
    content["bounds"] = {**content["bounds"], **{k: empty["bounds"][k] for k in ("x", "y", "width", "height")}}
    content["placeholder"] = empty["placeholder"]
    content["z_index"] = empty["z_index"]
    if content["kind"] == "image":
        content["payload"] = {**content["payload"], "fit": "cover"}
    slide["object_ids"].remove(empty_id)
    if empty_id in slide["reading_order"]:
        slide["reading_order"].remove(empty_id)
    del work["elements"][empty_id]


# ------------------------------------------------------------------ what a deck says about its templates

def templates_in(work):
    """Each template a deck draws on, with the version it holds and how many slides use it."""
    by_master = {m["id"]: m.get("template") for m in work["masters"]}
    layout_master = {l["id"]: l["master_id"] for l in work["layouts"]}
    found = {}
    for slide in work["slides"]:
        ident = by_master.get(layout_master.get(slide["layout_id"]))
        if ident:
            entry = found.setdefault(ident["id"], {**ident, "slides": 0})
            entry["slides"] += 1
    return list(found.values())


def slide_info(work, slide):
    layout = next((l for l in work["layouts"] if l["id"] == slide["layout_id"]), None)
    return {"layout_id": slide["layout_id"], "role": (layout or {}).get("role"), "layout": (layout or {}).get("name"),
            "layout_key": (layout or {}).get("key")}


# ------------------------------------------------------------------ rendering support

def master_commands(work, slide, number, total):
    """Master art and layout art as draw commands, in drawing order. They belong to no slide object, so nothing selects them."""
    from .spt_styles import resolve_tokens
    layout = next((l for l in work["layouts"] if l["id"] == slide["layout_id"]), None)
    if layout is None:
        return []
    master = next((m for m in work["masters"] if m["id"] == layout["master_id"]), {"objects": [], "id": ""})
    colors = work["theme"].get("colors", {})
    out = []
    for source, owner in ((master.get("objects", []), master["id"]), (layout.get("objects", []), layout["id"])):
        for item in source:
            payload = deepcopy(item.get("payload", {}))
            for paragraph in payload.get("paragraphs", []):
                for run in paragraph.get("runs", []):
                    run["text"] = run["text"].replace("{slide_number}", str(number)).replace("{slides}", str(total))
            style = resolve_tokens({**(work["theme"].get("object", {})), **item.get("style", {})}, colors)
            out.append({"op": "draw", "id": f"master:{owner}:{item['id']}", "kind": item["kind"], "name": item["name"],
                        "bounds": deepcopy(item["bounds"]), "style": style, "payload": payload, "master": True,
                        "transform": {"rotation": 0.0, "skew_x": 0.0, "skew_y": 0.0, "scale_x": 1.0, "scale_y": 1.0,
                                      **item.get("transform", {})},
                        "accessibility": {"role": "decorative", "alt_text": None}, "z_index": -100000 + len(out)})
    return out


# ------------------------------------------------------------------ reading a template back out of a deck

def _object_of(element, *, local):
    out = {"id": local, "kind": element["kind"], "name": element["name"], "bounds": deepcopy(element["bounds"]),
           "style": deepcopy(element["style"]), "payload": deepcopy(element["payload"])}
    if element["transform"].get("rotation"):
        out["transform"] = {"rotation": element["transform"]["rotation"]}
    return out


def _placeholder_of(element, local):
    link = element["placeholder"]
    prompt = _text(element) or PROMPTS[link["role"]]
    return {"id": link.get("id") or local, "role": link["role"], "name": element["name"], "bounds": deepcopy(element["bounds"]),
            "style": {k: v for k, v in element["style"].items()}, "prompt": prompt[:200]}


def _roleless_placeholder(element, order, taken):
    """Words and pictures in an ordinary slide become the placeholders of a layout; the words themselves stay behind."""
    if element["kind"] in {"image", "sdrw"} and element["accessibility"]["role"] != "decorative":
        return "image"
    if element["kind"] in {"text", "shape"} and _text(element):
        if "title" not in taken:
            return "title"
        return "subtitle" if "subtitle" not in taken and order < 2 else ("body" if "body" not in taken else "body2")
    return None


def extract_template(work, assets, *, template_id, name, description="", category="Custom", slide_ids=None, version=1):
    """A reusable template from a deck: its theme and master art, and one layout for each chosen slide.
    Presentation-specific content (words, pictures that are not decoration, notes, animations, agent history) stays behind."""
    slide_ids = list(slide_ids) if slide_ids else [s["id"] for s in work["slides"]]
    slides = {s["id"]: s for s in work["slides"]}
    chosen = [slides[i] for i in slide_ids if i in slides]
    if not chosen:
        raise ValidationError("choose at least one slide")
    layouts = {l["id"]: l for l in work["layouts"]}
    first = layouts[chosen[0]["layout_id"]]
    master = next(m for m in work["masters"] if m["id"] == first["master_id"])
    used_assets = {}
    def asset(payload):
        key = payload.get("asset_id")
        if key and key in work["assets"] and key in assets:
            import base64
            used_assets[key] = {"media_type": work["assets"][key]["media_type"], "filename": work["assets"][key].get("filename"),
                                "data": base64.b64encode(assets[key]).decode("ascii")}
    for item in master.get("objects", []):
        asset(item.get("payload", {}))
    out_layouts, keys = [], set()
    for number, slide in enumerate(chosen):
        base = layouts[slide["layout_id"]]
        key = re.sub(r"[^a-z0-9_-]+", "-", (base.get("key") or slide["title"]).lower()).strip("-")[:30] or "layout"
        while key in keys:
            key = f"{key[:40]}-{len(keys)}"
        keys.add(key)
        role = base.get("role") or infer_role(work, slide, number)
        objects, placeholders, taken = [deepcopy(o) for o in base.get("objects", [])], [deepcopy(p) for p in base.get("placeholders", [])], {p["role"] for p in base.get("placeholders", [])}
        for i, eid in enumerate(slide["object_ids"]):
            element = work["elements"][eid]
            if element["kind"] == "group" or element["parent_id"]:
                continue
            if element.get("placeholder"):
                if element["placeholder"]["id"] not in {p["id"] for p in placeholders}:
                    placeholders.append(_placeholder_of(element, f"p{i}"))
                continue
            if element["kind"] == "shape" and "paragraphs" not in element["payload"] or (
                    element["kind"] in {"image", "sdrw"} and element["accessibility"]["role"] == "decorative"):
                objects.append(_object_of(element, local=f"s{i}"))
                asset(element["payload"])
                continue
            kind = _roleless_placeholder(element, i, taken)
            if kind:
                taken.add(kind)
                sample = {**element, "placeholder": {"id": f"p{i}", "role": kind}, "payload": {**element["payload"]}}
                if kind != "image":
                    sample["payload"] = text_payload("")
                holder = _placeholder_of(sample, f"p{i}")
                holder["prompt"] = PROMPTS[kind]
                if kind != "image":
                    holder["style"] = {**element["style"]}
                placeholders.append(holder)
        out_layouts.append({"key": key, "role": role, "name": slide["title"][:120] or NAMES.get(role, "Layout"),
                            "style": deepcopy(base.get("style", {})),
                            "background": {**deepcopy(base.get("background", {})), **deepcopy(slide["background"])},
                            "objects": objects, "placeholders": placeholders})
        for o in objects:
            asset(o.get("payload", {}))
    template = {"id": template_id, "name": name, "description": description, "category": category, "version": version,
                "canvas": deepcopy(work["canvas"]), "theme": deepcopy(work["theme"]),
                "master": {"style": deepcopy(master.get("style", {})), "objects": deepcopy(master.get("objects", []))},
                "layouts": out_layouts}
    if work["extensions"].get("margins"):
        template["margins"] = deepcopy(work["extensions"]["margins"])
    if used_assets:
        template["assets"] = used_assets
    return template


# ------------------------------------------------------------------ whole decks made from a template

SAMPLES = {"title": "Presentation title", "subtitle": "A short line that says what this is about", "body": "First point\nSecond point\nThird point",
           "body2": "More to say\nAnother point\nA last detail", "author": "Author name", "date": "14 December 2026"}


def _new_work(template, title):
    from .spt_document import _new_data
    size = template["canvas"]
    return _new_data(title, width=size["width"], height=size["height"])


def adopt_assets(work, template):
    """Put the pictures a template carries into a new deck's asset table. Returns {asset id: bytes}."""
    import base64
    from .spt_embeds import asset_record
    raws = {}
    for item in (template.get("assets") or {}).values():
        raw = base64.b64decode(item["data"])
        record = asset_record(raw, media_type=item["media_type"], filename=item.get("filename"))
        work["assets"].setdefault(record["id"], record)
        raws[record["id"]] = raw
    return raws


def start_deck(template, title="Untitled", *, role="title"):
    """The data of a new presentation: the template's theme and master, and one slide in the layout that plays `role`."""
    template = validate_template(template)
    work = _new_work(template, title)
    work["masters"], work["layouts"] = [], []
    work["theme"] = deepcopy(template["theme"])
    raws = adopt_assets(work, template)
    _, layouts = install(work, template)
    layout = pick_layout(layouts, role)
    slide = work["slides"][0]
    slide["layout_id"], slide["title"] = layout["id"], layout["name"]
    _bind(work, slide, layout)
    if template.get("margins"):
        work["extensions"]["margins"] = deepcopy(template["margins"])
    if template.get("guides"):
        work["extensions"]["guides"] = deepcopy(template["guides"])
    return work, raws


def sample_deck(template):
    """A deck with one slide per layout and sample words in the placeholders, for previews and for exporting a template."""
    template = validate_template(template)
    work = _new_work(template, template["name"])
    work["masters"], work["layouts"], work["slides"], work["slide_order"] = [], [], [], []
    work["theme"] = deepcopy(template["theme"])
    raws = adopt_assets(work, template)
    _, layouts = install(work, template)
    for layout in layouts.values():
        slide = new_slide_with(work, layout["id"], title=layout["name"])
        for element_id in slide["object_ids"]:
            element = work["elements"][element_id]
            link = element.get("placeholder")
            if link and link["role"] != "image":
                element["payload"] = text_payload(layout["name"] if link["role"] == "title" and layout["role"] not in {"title", "closing"} else SAMPLES.get(link["role"], ""))
                if element["kind"] == "shape":
                    from .spt_elements import shape_payload as sp
                    element["payload"] = sp("rect", element["payload"]["paragraphs"][0]["runs"][0]["text"])
    return work, raws


def _element_of(item, z):
    kind = item["kind"]
    element = new_element(kind, item["bounds"], name=item["name"], payload=deepcopy(item["payload"]), style=deepcopy(item["style"]), z_index=z,
                          role="decorative" if kind != "text" else "paragraph", element_transform=item.get("transform"))
    return element


def editing_deck(template):
    """A template laid out as an ordinary deck, so the editor's own tools edit it: a Master slide holding the art every layout
    shares, then one slide per layout with its art and placeholders as real objects."""
    template = validate_template(template)
    work = _new_work(template, template["name"])
    work["theme"] = deepcopy(template["theme"])
    work["metadata"]["template_edit"] = {"id": template["id"], "name": template["name"], "description": template["description"],
                                         "category": template["category"], "version": template["version"], "builtin": template["builtin"]}
    raws = adopt_assets(work, template)
    layout = work["layouts"][0]
    slides = []
    def add(title, objects, holders, background, refs):
        from .spt_slides import new_slide
        slide = new_slide(layout["id"], title=title, background=background)
        slide["source_refs"] = refs
        for z, item in enumerate(objects):
            element = _element_of(item, z)
            work["elements"][element["id"]] = element
            slide["object_ids"].append(element["id"]); slide["reading_order"].append(element["id"])
        for z, holder in enumerate(holders, len(objects)):
            element = _blank_element(holder, z)
            if holder["role"] != "image":
                prompt = holder.get("prompt") or PROMPTS[holder["role"]]
                element["payload"] = shape_payload("rect", prompt) if element["kind"] == "shape" else text_payload(prompt)
            element["style"] = {**deepcopy(holder.get("style", {})), **element["style"]}
            work["elements"][element["id"]] = element
            slide["object_ids"].append(element["id"]); slide["reading_order"].append(element["id"])
        slides.append(slide)
    add("Master", template["master"]["objects"], [], {}, [{"template_master": True}])
    for item in template["layouts"]:
        add(item["name"], item["objects"], item["placeholders"], item["background"], [{"template_layout": {"key": item["key"], "role": item["role"]}}])
    work["slides"], work["slide_order"] = slides, [s["id"] for s in slides]
    if template.get("margins"):
        work["extensions"]["margins"] = deepcopy(template["margins"])
    return work, raws


def template_of_editing(work, assets, *, name=None, description=None, category=None, template_id=None):
    """Read an editing deck back into a template. Returns (template, warnings)."""
    meta = work["metadata"].get("template_edit")
    if not meta:
        raise ValidationError("this presentation is not a template being edited")
    warnings, used = [], {}
    def asset(payload):
        key = payload.get("asset_id")
        if key and key in work["assets"] and key in assets:
            import base64
            used[key] = {"media_type": work["assets"][key]["media_type"], "filename": work["assets"][key].get("filename"),
                         "data": base64.b64encode(assets[key]).decode("ascii")}
    master, layouts, keys = [], [], set()
    for slide in work["slides"]:
        refs = slide["source_refs"][0] if slide["source_refs"] else {}
        objects, holders, number = [], [], 0
        for eid in slide["object_ids"]:
            element = work["elements"][eid]
            if element["kind"] == "group" or element["parent_id"]:
                if element["kind"] == "group":
                    warnings.append(f"“{slide['title']}”: groups are not kept in a template; ungroup them first.")
                continue
            number += 1
            link = element.get("placeholder")
            if link and "template_master" not in refs:
                prompt = _text(element) or PROMPTS[link["role"]]
                holder = {"id": link["id"], "role": link["role"], "name": element["name"], "bounds": deepcopy(element["bounds"]),
                          "style": deepcopy(element["style"]), "prompt": prompt}
                if element["kind"] == "shape" and link["role"] != "image":
                    holder["kind"] = "shape"
                    holder["style"] = {**{k: v for k, v in element["style"].items()}}
                holders.append(holder)
                continue
            objects.append(_object_of(element, local=f"o{number}"))
            asset(element["payload"])
        if "template_master" in refs:
            master = objects
            continue
        layout = refs.get("template_layout") or {"key": f"layout-{len(layouts) + 1}", "role": "content"}
        key = layout["key"]
        while key in keys:
            key = f"{key[:40]}-{len(keys)}"
        keys.add(key)
        item = {"key": key, "role": layout["role"], "name": slide["title"][:120] or NAMES[layout["role"]], "style": {},
                "background": deepcopy(slide["background"]), "objects": objects, "placeholders": holders}
        if slide["transition"].get("kind", "cut") != "cut":
            item["transition"] = deepcopy(slide["transition"])
        layouts.append(item)
    template = {"id": template_id or meta["id"], "name": name or meta["name"], "description": description if description is not None else meta["description"],
                "category": category or meta["category"], "version": int(meta["version"]), "canvas": deepcopy(work["canvas"]),
                "theme": deepcopy(work["theme"]), "master": {"style": {}, "objects": master}, "layouts": layouts}
    if work["extensions"].get("margins"):
        template["margins"] = deepcopy(work["extensions"]["margins"])
    if used:
        template["assets"] = used
    return validate_template(template), warnings


def add_placeholder(work, slide_id, role, *, bounds=None):
    """A new placeholder object for template editing, named after its role."""
    slide = next((s for s in work["slides"] if s["id"] == slide_id), None)
    if slide is None or role not in PLACEHOLDER_ROLES:
        raise ReferenceError("choose a slide and a placeholder role")
    taken = {work["elements"][i]["placeholder"]["id"] for i in slide["object_ids"] if work["elements"][i].get("placeholder")}
    ident, n = role, 1
    while ident in taken:
        n += 1
        ident = f"{role}{n}"
    w, h = work["canvas"]["width"], work["canvas"]["height"]
    box = bounds or {"x": w * .1, "y": h * .3, "width": w * .8, "height": h * .15 if role != "image" else h * .4}
    holder = {"id": ident, "role": role, "name": role.title() if ident == role else f"{role.title()} {n}", "bounds": box, "style": {}}
    element = _blank_element(holder, max((work["elements"][i]["z_index"] for i in slide["object_ids"]), default=0) + 1)
    if role != "image":
        element["payload"] = text_payload(PROMPTS[role])
        element["style"] = {"font_size": {"title": 40, "subtitle": 22}.get(role, 20)}
    work["elements"][element["id"]] = element
    slide["object_ids"].append(element["id"]); slide["reading_order"].append(element["id"])
    return element
