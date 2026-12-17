"""Atomic presentation commands shared by human, agent and import workflows."""
from __future__ import annotations

from copy import deepcopy

from . import spt_data_ops
from .spt_morph_spec import remap_transition

from .spt_animations import validate_track
from .spt_clipboard import make_clip, paste_elements, paste_slide, paste_slides
from .spt_effects import effect_tracks
from .spt_elements import edit_text, new_element, shape_payload, text_payload, validate_action, validate_element
from . import spt_shapes
from .spt_keys import apply_preset, edit_keys, paint_animation, paste_keys, update_tracks
from .spt_groups import dissolve_leftover, group, is_plain, ungroup
from .spt_layers import place, reparent, set_superimposed, prune_superimposed, superimposed
from .spt_margins import fit_guides, fit_margins, set_guides, validate_margins
from .spt_paths import OPTIONS as PATH_OPTIONS, convert_keys_to_path, convert_path_to_keys, set_path, set_paths
from .spt_richtext import format_paragraphs, format_range, normalise, replace as replace_text
from .spt_slides import new_slide
from .spt_templates import _drop_unused, add_placeholder, apply_template, new_slide_with, restore_placeholder, set_slide_layout, use_placeholder
from .spt_sound import sound_refs, validate_sound
from .spt_transitions import validate_transition
from .spt_turn import extent, turn
from .spt_types import ApplyResult
from . import spt_datasets, spt_interactions
from .utils.spt_errors import ConflictError, ReferenceError, ValidationError
from .utils.spt_helpers import finite, json_safe, new_id


def _slide(document, slide_id):
    for slide in document["slides"]:
        if slide["id"] == slide_id: return slide
    raise ReferenceError("slide does not exist")


def _arrange(work, operation):
    """Arrange selected top-level objects in slide coordinates, as one undo step."""
    slide = _slide(work, operation["slide_id"])
    ids = operation["element_ids"]
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) or set(ids) - set(slide["object_ids"]):
        raise ValidationError("select objects on this slide")
    items = [work["elements"][i] for i in ids]
    if any(item["locked"] or item["kind"] == "group" or
           (item["parent_id"] is not None and not is_plain(work["elements"][item["parent_id"]])) for item in items):
        raise ConflictError("arrangement requires unlocked objects that are not inside an imported group")
    mode = operation["mode"]
    if mode in {"front", "back"}:
        selected = set(ids)
        stack = sorted(slide["object_ids"], key=lambda eid: work["elements"][eid]["z_index"])
        keep = [eid for eid in stack if eid not in selected]
        if not keep:
            return ids
        moving = [eid for eid in stack if eid in selected]
        base = (work["elements"][keep[-1]]["z_index"] + 1 if mode == "front"
                else work["elements"][keep[0]]["z_index"] - len(moving))
        for offset, eid in enumerate(moving):
            work["elements"][eid]["z_index"] = base + offset
        return ids
    if mode == "move":
        dx = finite(operation["dx"], "horizontal movement")
        dy = finite(operation["dy"], "vertical movement")
        for item in items:
            item["bounds"]["x"] += dx
            item["bounds"]["y"] += dy
        return ids
    axis = operation["axis"]
    if axis not in ("x", "y") or mode not in ("start", "center", "end", "distribute"):
        raise ValidationError("unknown alignment or distribution")
    size = "width" if axis == "x" else "height"
    # A group lines up as one thing: its members travel together by the same amount. Turned or scaled objects are lined
    # up by the space they take on the slide.
    units = {}
    for item in items:
        units.setdefault(item["parent_id"] or item["id"], []).append(item)
    boxes = []
    for inside in units.values():
        spans = [extent(item, axis) for item in inside]
        low, high = min(span[0] for span in spans), max(span[1] for span in spans)
        boxes.append({axis: low, size: high - low, "was": low, "inside": inside})
    boxes.sort(key=lambda box: box[axis])
    low = min(box[axis] for box in boxes)
    high = max(box[axis] + box[size] for box in boxes)
    if mode == "distribute":
        if len(boxes) < 3: raise ValidationError("distribution requires three or more objects")
        # Keep the first and last objects anchored, including when their extents overlap.
        gap = (boxes[-1][axis] - low - sum(box[size] for box in boxes[:-1])) / (len(boxes) - 1)
        cursor = low
        for box in boxes:
            box[axis] = cursor
            cursor += box[size] + gap
    else:
        if len(boxes) == 1:
            low, high = 0, work["canvas"][size]
        factor = {"start": 0, "center": 0.5, "end": 1}[mode]
        for box in boxes:
            box[axis] = low + factor * (high - low - box[size])
    for unit in boxes:
        for item in unit["inside"]:
            item["bounds"][axis] += unit[axis] - unit["was"]
    return ids


def _text_target(work, operation):
    element = work["elements"].get(operation.get("element_id"))
    if element is None or element["kind"] not in {"shape", "text"}: raise ValidationError("select text or a shape")
    if element["locked"]: raise ConflictError("element is locked")
    if "paragraphs" not in element["payload"]:
        element["payload"].update(text_payload())
    return element


def apply_operations(document, operations, *, expected_revision=None, operation_id=None):
    """Apply a batch to a copy of the document. A request that is missing a field or has one of the wrong type is a refused edit
    (``ValidationError``), whatever the operation; nothing outside the SPT errors comes out, and the document is never half changed."""
    try:
        return _apply_operations(document, operations, expected_revision=expected_revision, operation_id=operation_id)
    except (KeyError, TypeError, AttributeError, ValueError, IndexError, ArithmeticError, RecursionError) as exc:
        names = [o.get("op") for o in operations if isinstance(o, dict)] if isinstance(operations, list) else []
        raise ValidationError(f"malformed operation ({type(exc).__name__}: {exc})", context={"operations": names[:20]}) from exc


def _apply_operations(document, operations, *, expected_revision=None, operation_id=None):
    if expected_revision is not None and document["revision"] != expected_revision:
        raise ConflictError("stale presentation revision", context={"expected": expected_revision,
                                                                    "actual": document["revision"]})
    if not isinstance(operations, list) or not operations: raise ValidationError("operations must be a non-empty list")
    work = deepcopy(document); changed = set(); warnings = []
    for operation in operations:
        if not isinstance(operation, dict) or not isinstance(operation.get("op"), str):
            raise ValidationError("invalid presentation operation")
        op = operation["op"]
        if op == "add_slide":
            layout_id = operation.get("layout_id") or work["layouts"][0]["id"]
            index = operation.get("index", len(work["slides"]))
            if type(index) is not int or not 0 <= index <= len(work["slides"]): raise ValidationError("invalid slide index")
            layout = next((l for l in work["layouts"] if l["id"] == layout_id), None)
            if layout is None: raise ReferenceError("layout does not exist")
            if layout.get("placeholders") or layout.get("transition"):
                slide = new_slide_with(work, layout_id, slide_id=operation.get("slide_id"), title=operation.get("title"), index=index)
                changed.update(slide["object_ids"])
            else:
                slide = new_slide(layout_id, slide_id=operation.get("slide_id"), title=operation.get("title"))
                work["slides"].insert(index, slide); work["slide_order"].insert(index, slide["id"])
            changed.add(slide["id"])
        elif op == "duplicate_slide":
            source = _slide(work, operation["slide_id"]); clone = deepcopy(source); clone["id"] = new_id()
            if set(source["object_ids"]) & {r["element_id"] for r in superimposed(work)}:
                raise ValidationError("Demote superimposed objects before duplicating their source slide.")
            clone["title"] = operation.get("title", source["title"] + " copy")
            mapping = {}
            for eid in source["object_ids"]:
                copied = deepcopy(work["elements"][eid]); copied["id"] = new_id(); mapping[eid] = copied["id"]
                copied.setdefault("lineage", eid)
                work["elements"][copied["id"]] = copied; changed.add(copied["id"])
            for copied_id in mapping.values():
                copied = work["elements"][copied_id]
                if copied["kind"] == "connector":
                    from .spt_connectors import rebind
                    copied["payload"] = rebind(copied["payload"], mapping, copied["bounds"])
            for copied_id in mapping.values():
                parent = work["elements"][copied_id]["parent_id"]
                if parent in mapping: work["elements"][copied_id]["parent_id"] = mapping[parent]
                copied = work["elements"][copied_id]
                if copied.get("action", {}).get("slide_id") == source["id"]:
                    copied["action"]["slide_id"] = clone["id"]
                if spt_interactions.is_sequence(copied.get("action")):
                    spt_interactions.remap(copied, {source["id"]: clone["id"]}, set(work["slide_order"]) | {clone["id"]})
            clone["object_ids"] = [mapping[i] for i in source["object_ids"]]
            clone["reading_order"] = [mapping[i] for i in source["reading_order"]]
            for track in clone["timeline"]["tracks"]:
                track["id"] = new_id(); track["target_id"] = mapping[track["target_id"]]
                if "morph" in track:
                    track["morph"]["to"] = mapping[track["morph"]["to"]]
            remap_transition(clone, work["elements"], mapping)
            index = operation.get("index", work["slide_order"].index(source["id"]) + 1)
            if type(index) is not int or not 0 <= index <= len(work["slides"]):
                raise ValidationError("invalid slide index")
            work["slides"].insert(index, clone); work["slide_order"].insert(index, clone["id"]); changed.add(clone["id"])
            fit_guides(work, [g for g in work["extensions"].get("guides", []) if g["scope"] == source["id"]], clone["id"])
            for section in work["sections"]:
                if source["id"] in section["slide_ids"]:
                    members = set(section["slide_ids"]) | {clone["id"]}
                    section["slide_ids"] = [i for i in work["slide_order"] if i in members]
                    changed.add(section["id"])
                    break
        elif op == "remove_slide":
            slide = _slide(work, operation["slide_id"])
            if len(work["slides"]) == 1: raise ValidationError("a presentation must contain at least one slide")
            if operation.get("unlink"):  # drop links that would otherwise point at nothing
                for item in work["elements"].values():
                    if slide["id"] in spt_interactions.targets(item.get("action")):
                        del item["action"]; changed.add(item["id"])
            for section in work["sections"]:
                if slide["id"] in section["slide_ids"]:
                    section["slide_ids"].remove(slide["id"])
                    changed.add(section["id"])
            # Links from surviving slides are checked on the final transaction.
            # A caller can explicitly unlink or retarget them in this same batch.
            for other in work["slides"]:
                remap_transition(other, work["elements"], removed=set(slide["object_ids"]))
            for eid in slide["object_ids"]: work["elements"].pop(eid, None); changed.add(eid)
            work["slides"].remove(slide); work["slide_order"].remove(slide["id"]); changed.add(slide["id"])
            set_guides(work, [g for g in work["extensions"].get("guides", []) if g["scope"] != slide["id"]])
        elif op == "reorder_slides":
            order = operation["slide_order"]
            if len(order) != len(set(order)) or set(order) != set(work["slide_order"]): raise ValidationError("invalid slide order")
            indexed = {s["id"]: s for s in work["slides"]}; work["slide_order"] = list(order); work["slides"] = [indexed[i] for i in order]; changed.update(order)
        elif op in {"add_element", "insert_object"}:
            slide = _slide(work, operation["slide_id"])
            if op == "add_element":
                element = validate_element(operation["element"], asset_ids=set(work["assets"]))
            else:
                kind = operation["kind"]
                if kind not in {"text", "shape"}: raise ValidationError("insert_object supports text and shape")
                element = new_element(kind, operation["bounds"], element_id=operation.get("element_id"),
                                  name=operation.get("name"), role="paragraph" if kind == "text" or operation.get("text") else "decorative",
                                  payload=text_payload(operation.get("text", "")) if kind == "text" else
                                      shape_payload(operation.get("shape","rectangle"), operation.get("text") or None),
                                  style=operation.get("style"))
            if element["id"] in work["elements"]: raise ConflictError("element id already exists")
            work["elements"][element["id"]] = element
            slide["object_ids"].append(element["id"])
            slide["reading_order"].append(element["id"])
            changed.add(element["id"])
        elif op == "insert_shape":
            slide = _slide(work, operation["slide_id"])
            kind = operation.get("kind", "rectangle")
            frame = operation["bounds"]
            if "outline" in operation:       # a shape the person saved for reuse: its outline, not a preset
                outline = operation["outline"]
                payload = {"shape": "custom", "geometry": outline["geometry"], **({"contours": outline["contours"]} if outline.get("contours") else {})}
                label, note, style = operation.get("name") or "Shape", "Custom shape", operation.get("style")
            else:
                if kind not in spt_shapes.CATALOG: raise ValidationError(f"Unknown shape “{kind}”.")
                payload = spt_shapes.shape_payload(kind, operation.get("params"), frame["width"], frame["height"])
                label, note = operation.get("name") or spt_shapes.CATALOG[kind]["label"], spt_shapes.CATALOG[kind]["description"]
                style = spt_shapes.style_for(kind, operation.get("style"))
            text = operation.get("text") or None
            if text:
                payload.update(edit_text(text_payload(), text.replace("\r\n", "\n").replace("\r", "\n")))
            element = new_element("shape", frame, element_id=operation.get("element_id"), name=label, payload=payload, style=style,
                                  role="paragraph" if text else "image", alt_text=None if text else note)
            element = validate_element(element, asset_ids=set(work["assets"]))
            if element["id"] in work["elements"]: raise ConflictError("element id already exists")
            work["elements"][element["id"]] = element
            slide["object_ids"].append(element["id"]); slide["reading_order"].append(element["id"])
            changed.add(element["id"])
        elif op in {"set_shape_params", "convert_shape_to_outline"}:
            ids = operation.get("element_ids") or [operation["element_id"]]
            if not ids or len(set(ids)) != len(ids) or len(ids) > 500: raise ValidationError("Choose the shapes to change.")
            for eid in ids:
                item = work["elements"].get(eid)
                if item is None: raise ReferenceError("element does not exist")
                if item["locked"]: raise ConflictError("element is locked")
                if item["kind"] != "shape": raise ValidationError("Only shapes have an outline.")
                if op == "convert_shape_to_outline":
                    spt_shapes.convert_to_outline(item)
                else:
                    kind = operation.get("shape") or item["payload"].get("shape")
                    if kind not in spt_shapes.CATALOG or item["payload"].get("shape") == "custom" and not operation.get("shape"):
                        raise ValidationError("This outline has no parameters. Choose a shape from the gallery to replace it.")
                    specs = spt_shapes.CATALOG[kind]["params"]
                    # a new shape keeps the settings it shares with the old one (a shaft, a slant) while they fit its range
                    kept = {k: v for k, v in item["payload"].get("params", {}).items() if k in specs and specs[k]["min"] <= v <= specs[k]["max"]}
                    wanted = {**kept, **(operation.get("params") or {})}
                    item["payload"] = spt_shapes.shape_payload(kind, wanted, item["bounds"]["width"], item["bounds"]["height"], item["payload"])
                    if operation.get("shape"):
                        item["name"] = spt_shapes.CATALOG[kind]["label"] if item["name"] in {c["label"] for c in spt_shapes.CATALOG.values()} else item["name"]
                    validate_element(item, asset_ids=set(work["assets"]))
                changed.add(eid)
        elif op == "update_element":
            eid = operation["element_id"]
            if eid not in work["elements"]: raise ReferenceError("element does not exist")
            if work["elements"][eid]["locked"] and not operation.get("unlock"): raise ConflictError("element is locked")
            updates = json_safe(operation["updates"])
            if "id" in updates or "kind" in updates: raise ValidationError("element identity/kind cannot be updated")
            item = work["elements"][eid]
            if "bounds" in updates and item["style"].get("text_fit") == "scale" and "paragraphs" in item["payload"]:
                ratios = [updates["bounds"][k] / item["bounds"][k] for k in ("width", "height") if item["bounds"][k]]
                factor = min(ratios or [1])
                style = updates.setdefault("style", deepcopy(item["style"]))
                style["font_size"] = max(1, min(1000, style.get("font_size", 24)*factor))
                for paragraph in updates.get("payload", item["payload"])["paragraphs"]:
                    for part in [paragraph, *paragraph["runs"]]:
                        if "font_size" in part.get("style", {}):
                            part["style"]["font_size"] = max(1, min(1000, part["style"]["font_size"]*factor))
            before = deepcopy(item)
            work["elements"][eid].update(updates)
            spt_shapes.reconcile(before, work["elements"][eid])
            checked = validate_element(work["elements"][eid], asset_ids=set(work["assets"]))
            work["elements"][eid]["style"] = checked["style"]          # gradient stops get their stable ids here
            changed.add(eid)
        elif op == "remove_element":
            eid = operation["element_id"]
            if eid not in work["elements"]: raise ReferenceError("element does not exist")
            if work["elements"][eid]["locked"]: raise ConflictError("element is locked")
            dependents = [i for i, e in work["elements"].items() if e["parent_id"] == eid]
            if dependents and not operation.get("cascade"): raise ConflictError("element has dependent children", context={"dependents": dependents})
            removing = {eid}
            children = {}
            for item in work["elements"].values():
                children.setdefault(item["parent_id"], []).append(item["id"])
            pending = [eid]
            while pending:
                for child in children.get(pending.pop(), ()):
                    if child not in removing:
                        if work["elements"][child]["locked"]: raise ConflictError("a descendant is locked")
                        removing.add(child)
                        pending.append(child)
            parent = work["elements"][eid]["parent_id"]
            from .spt_connectors import detach
            detach(work, removing)
            for slide in work["slides"]:
                slide["object_ids"] = [i for i in slide["object_ids"] if i not in removing]
                slide["reading_order"] = [i for i in slide["reading_order"] if i not in removing]
                slide["timeline"]["tracks"] = [t for t in slide["timeline"]["tracks"] if t["target_id"] not in removing
                                               and t.get("morph", {}).get("to") not in removing]
                remap_transition(slide, work["elements"], removed=removing)
            for item in removing: work["elements"].pop(item, None); changed.add(item)
            if parent is not None and parent not in removing:
                owner = next(s for s in work["slides"] if parent in s["object_ids"])
                changed.update(dissolve_leftover(work, owner, parent))
        elif op == "arrange_elements":
            changed.update(_arrange(work, operation))
        elif op == "set_text":
            element = work["elements"].get(operation["element_id"])
            if element is None or element["kind"] not in {"shape", "text"}: raise ValidationError("select text or a shape")
            if element["locked"]: raise ConflictError("element is locked")
            if "paragraphs" not in element["payload"]:
                element["payload"].update(text_payload())
            element["payload"] = edit_text(element["payload"], operation["text"])
            if element["kind"] == "shape" and element["accessibility"]["role"] in {"paragraph", "decorative"}:
                element["accessibility"]["role"] = "paragraph" if operation["text"] else "decorative"
            changed.add(element["id"])
        elif op == "set_rich_text":
            element = _text_target(work, operation)
            paragraphs = operation.get("paragraphs")
            if not isinstance(paragraphs, list) or not paragraphs or len(paragraphs) > 10000:
                raise ValidationError("give the paragraphs of the text")
            for paragraph in paragraphs:
                if not isinstance(paragraph, dict) or not isinstance(paragraph.get("runs"), list) or set(paragraph) - {"runs", "style"}:
                    raise ValidationError("a paragraph has runs and a style")
                if any(not isinstance(run, dict) or not isinstance(run.get("text"), str) or set(run) - {"text", "style"} for run in paragraph["runs"]):
                    raise ValidationError("a run has text and a style")
            element["payload"] = {**element["payload"], "paragraphs": normalise(json_safe(paragraphs))}
            if element["kind"] == "shape" and element["accessibility"]["role"] in {"paragraph", "decorative"}:
                element["accessibility"]["role"] = "paragraph" if any(r["text"] for p in paragraphs for r in p["runs"]) else "decorative"
            changed.add(element["id"])
        elif op in {"format_text", "format_paragraphs"}:
            element = _text_target(work, operation)
            style = operation.get("style")
            if not isinstance(style, dict) or not style: raise ValidationError("give the style to apply")
            paragraphs = element["payload"]["paragraphs"]
            element["payload"] = {**element["payload"], "paragraphs": (format_range(paragraphs, operation.get("start"), operation.get("end"), style)
                                  if op == "format_text" else format_paragraphs(paragraphs, operation.get("paragraphs"), style))}
            changed.add(element["id"])
        elif op == "find_replace":
            scope = operation.get("scope", "slide")
            if scope not in {"slide", "deck"}: raise ValidationError("scope is slide or deck")
            slides = [_slide(work, operation["slide_id"])] if scope == "slide" else work["slides"]
            total, skipped = 0, 0
            for slide in slides:
                for eid in slide["object_ids"]:
                    element = work["elements"][eid]
                    if element["kind"] not in {"text", "shape"} or "paragraphs" not in element["payload"]: continue
                    done, count = replace_text(element["payload"]["paragraphs"], operation.get("find"), operation.get("replace", ""),
                                               case_sensitive=bool(operation.get("case_sensitive")), whole_word=bool(operation.get("whole_word")))
                    if not count: continue
                    if element["locked"]:
                        skipped += count; continue
                    element["payload"] = {**element["payload"], "paragraphs": done}; changed.add(eid); total += count
            if not total: raise ValidationError("Nothing matched" + (f"; {skipped} in locked objects were left alone" if skipped else ""))
            if skipped: warnings.append(f"{skipped} match(es) in locked objects were left alone.")
        elif op in {"set_slide_link", "set_object_action"}:
            element = work["elements"].get(operation["element_id"])
            if element is None: raise ReferenceError("element does not exist")
            if element["locked"]: raise ConflictError("element is locked")
            if op == "set_slide_link":
                target = operation["target_slide_id"]
                action = None if target is None else {"slide_id": target}
            else:
                if "action" not in operation: raise ValidationError("object action is required")
                action = operation["action"]
            if action is None:
                element.pop("action", None)
            else:
                validate_action(action)
                if "slide_id" in action: _slide(work, action["slide_id"])
                element["action"] = deepcopy(action)
            changed.add(element["id"])
        elif op == "set_session_variables":
            records = operation.get("variables")
            if not isinstance(records, list): raise ValidationError("session variables must be a list")
            spt_interactions.validate_variables(spt_interactions.resolve_records(work, records))
            if records:
                work["extensions"]["session_variables"] = deepcopy(records)
            else:
                work["extensions"].pop("session_variables", None)
            changed.add(work["document_id"])
        elif op == "set_session_binding":
            element = work["elements"].get(operation["element_id"])
            if element is None: raise ReferenceError("element does not exist")
            if element["locked"]: raise ConflictError("element is locked")
            if "binding" not in operation: raise ValidationError("session binding is required")
            binding = operation["binding"]
            if binding is None:
                element.pop("session_binding", None)
            else:
                spt_interactions.validate_binding(binding, element)
                element["session_binding"] = deepcopy(binding)
            changed.add(element["id"])
        elif op == "resize_canvas":
            for key in ("width", "height"):
                work["canvas"][key] = finite(operation[key], key, minimum=0.01)
            fit_guides(work)
            if "margins" in work["extensions"]:
                work["extensions"]["margins"] = fit_margins(work["extensions"]["margins"], work["canvas"])
            changed.add(work["document_id"])
        elif op == "rename_presentation":
            title = operation["title"]
            if not isinstance(title, str) or not title.strip() or len(title) > 512:
                raise ValidationError("presentation title must be 1 to 512 characters")
            work["title"] = title.strip()
            changed.add(work["document_id"])
        elif op == "update_slide":
            slide = _slide(work, operation["slide_id"]); updates = json_safe(operation["updates"])
            if set(updates) - {"title", "background", "notes", "comments", "hidden", "reading_order", "source_refs"}: raise ValidationError("unsupported slide update")
            slide.update(updates); changed.add(slide["id"])
        elif op == "set_layout":
            slide = _slide(work, operation["slide_id"])
            if operation["layout_id"] not in {x["id"] for x in work["layouts"]}: raise ReferenceError("layout does not exist")
            layout = next(x for x in work["layouts"] if x["id"] == operation["layout_id"])
            if operation.get("bind", True) and (layout.get("placeholders") or any(e.get("placeholder") for e in (work["elements"][i] for i in slide["object_ids"]))):
                warnings.extend(set_slide_layout(work, slide, layout)); changed.update(slide["object_ids"])
            else:
                slide["layout_id"] = layout["id"]
            _drop_unused(work); changed.add(slide["id"])
        elif op == "apply_template":
            ids, notes = apply_template(work, operation["template"], scope=operation.get("scope", "all"),
                                        slide_ids=operation.get("slide_ids"), layout_key=operation.get("layout"))
            changed.update(ids); changed.update(i for s in work["slides"] for i in s["object_ids"]); warnings.extend(notes)
        elif op == "add_placeholder":
            element = add_placeholder(work, operation["slide_id"], operation["role"], bounds=operation.get("bounds"))
            changed.update({element["id"], operation["slide_id"]})
        elif op == "fill_placeholders":
            # Words for a slide's placeholders by role, as an agent or an outline supplies them. Nothing else on the slide moves.
            slide = _slide(work, operation["slide_id"]); fills = operation["fills"]
            if not isinstance(fills, dict) or not all(isinstance(v, str) for v in fills.values()): raise ValidationError("fills must map roles to text")
            for role, value in fills.items():
                target = next((work["elements"][i] for i in slide["object_ids"]
                               if work["elements"][i].get("placeholder", {}).get("role") == role and work["elements"][i]["kind"] in {"text", "shape"}), None)
                if target is None: continue
                if target["locked"]: raise ConflictError("element is locked")
                if "paragraphs" not in target["payload"]: target["payload"].update(text_payload())
                target["payload"] = edit_text(target["payload"], value)
                if target["kind"] == "shape": target["accessibility"]["role"] = "paragraph" if value else "decorative"
                changed.add(target["id"])
        elif op == "restore_placeholder":
            restore_placeholder(work, operation["element_id"]); changed.add(operation["element_id"])
        elif op == "use_placeholder":
            use_placeholder(work, operation["placeholder_id"], operation["element_id"]); changed.add(operation["element_id"])
        elif op == "add_section":
            section = {"id": operation.get("section_id", new_id()), "name": str(operation["name"]),
                       "slide_ids": list(operation.get("slide_ids", []))}
            if any(i not in work["slide_order"] for i in section["slide_ids"]): raise ReferenceError("section refers to missing slide")
            if any(s["id"] == section["id"] for s in work["sections"]): raise ConflictError("section id already exists")
            work["sections"].append(section); changed.add(section["id"])
        elif op == "update_section":
            section = next((s for s in work["sections"] if s["id"] == operation["section_id"]), None)
            if section is None: raise ReferenceError("section does not exist")
            updates = operation.get("updates")
            if not isinstance(updates, dict) or not updates or set(updates) - {"name", "slide_ids"}:
                raise ValidationError("section updates are name and/or slide_ids")
            if "name" in updates:
                if not isinstance(updates["name"], str) or not updates["name"].strip() or len(updates["name"]) > 250:
                    raise ValidationError("section name must be 1–250 characters")
                section["name"] = updates["name"].strip()
            if "slide_ids" in updates:
                ids = updates["slide_ids"]
                if not isinstance(ids, list) or any(not isinstance(i, str) or i not in work["slide_order"] for i in ids) or len(set(ids)) != len(ids):
                    raise ValidationError("section requires distinct existing slide ids")
                selected = set(ids)
                section["slide_ids"] = [i for i in work["slide_order"] if i in selected]
            changed.add(section["id"])
        elif op == "duplicate_section":
            source = next((s for s in work["sections"] if s["id"] == operation["section_id"]), None)
            if source is None: raise ReferenceError("section does not exist")
            section_id = operation.get("new_section_id") or new_id()
            if any(s["id"] == section_id for s in work["sections"]): raise ConflictError("section id already exists")
            name = operation.get("name", source["name"][:245] + " copy")
            if not isinstance(name, str) or not name.strip() or len(name) > 250:
                raise ValidationError("section name must be 1–250 characters")
            selected = set(source["slide_ids"])
            ids = [i for i in work["slide_order"] if i in selected]
            clones = []
            if ids:
                index = max(work["slide_order"].index(i) for i in ids) + 1
                clip = make_clip(work, None, ids)
                changed.update(paste_slides(work, {**clip, "index": index}))
                clones = work["slide_order"][index:index + len(ids)]
            work["sections"].insert(work["sections"].index(source) + 1,
                                    {"id": section_id, "name": name.strip(), "slide_ids": clones})
            changed.add(section_id)
        elif op == "remove_section":
            before = len(work["sections"]); work["sections"] = [s for s in work["sections"] if s["id"] != operation["section_id"]]
            if len(work["sections"]) == before: raise ReferenceError("section does not exist")
            changed.add(operation["section_id"])
        elif op == "set_transition":
            slide = _slide(work, operation["slide_id"]); slide["transition"] = validate_transition(operation["transition"]); changed.add(slide["id"])
        elif op == "add_animation":
            slide = _slide(work, operation["slide_id"]); track = deepcopy(operation["track"])
            track.setdefault("id", new_id())
            track = validate_track(track, object_ids=set(slide["object_ids"]))
            if any(t["id"] == track["id"] for t in slide["timeline"]["tracks"]): raise ConflictError("animation id already exists")
            slide["timeline"]["tracks"].append(track); changed.update({slide["id"], track["id"]})
        elif op == "add_effect":
            slide = _slide(work, operation["slide_id"]); target = operation["element_id"]
            if target not in slide["object_ids"]: raise ReferenceError("element is not on this slide")
            if work["elements"][target]["locked"]: raise ConflictError("element is locked")
            timeline = slide["timeline"]["tracks"]
            for track in effect_tracks(
                    operation["effect"], work["elements"][target], trigger=operation.get("trigger", "on-click"),
                    duration=operation.get("duration", 0.5), delay=operation.get("delay", 0),
                    order=max((t.get("order", 0) for t in timeline), default=-1) + 1, color=operation.get("color"),
                    easing=operation.get("easing") or None, repeat=operation.get("repeat", 1)):
                timeline.append(validate_track(track, object_ids=set(slide["object_ids"]))); changed.add(track["id"])
            changed.add(slide["id"])
        elif op == "paste_slides":
            changed.update(paste_slides(work, operation))
        elif op == "paste_slide":
            changed.update(paste_slide(work, operation))
        elif op == "paste_elements":
            changed.update(paste_elements(work, operation))
        elif op == "set_animation_sequence":
            slide = _slide(work, operation["slide_id"])
            # Full timeline validation after the batch checks ids, composition and budgets.
            slide["timeline"]["tracks"] = json_safe(operation["tracks"])
            changed.add(slide["id"])
        elif op == "set_motion_path":
            # One object (`element_id`), or several that travel the same way at the same time (`element_ids`).
            slide = _slide(work, operation["slide_id"])
            targets = operation["element_ids"] if "element_ids" in operation else [operation["element_id"]]
            if not isinstance(targets, list) or not targets or len(set(targets)) != len(targets):
                raise ValidationError("select objects on this slide")
            for target in targets:
                if target not in slide["object_ids"]: raise ReferenceError("element is not on this slide")
                if work["elements"][target]["locked"]: raise ConflictError("element is locked")
            options = {key: operation[key] for key in PATH_OPTIONS if key in operation}
            if len(targets) == 1:
                set_path(slide, targets[0], operation["points"], work["canvas"], **options)
            else:
                set_paths(slide, targets, operation["points"], work["canvas"], **options)
            changed.add(slide["id"])
        elif op in {"convert_path_to_keyframes", "convert_keyframes_to_path"}:
            slide = _slide(work, operation["slide_id"])
            target = operation["element_id"]
            if target not in slide["object_ids"]: raise ReferenceError("element is not on this slide")
            if work["elements"][target]["locked"]: raise ConflictError("element is locked")
            (convert_path_to_keys if op == "convert_path_to_keyframes" else convert_keys_to_path)(slide, target, work["canvas"])
            changed.add(slide["id"])
        elif op in {"edit_keys", "paste_keys", "paint_animation", "apply_motion_preset", "update_tracks"}:
            slide = _slide(work, operation["slide_id"])
            handler = {"edit_keys": edit_keys, "paste_keys": paste_keys, "paint_animation": paint_animation,
                       "apply_motion_preset": apply_preset, "update_tracks": update_tracks}[op]
            changed.update(handler(slide, work, operation))
        elif op == "set_effect_sound":
            slide = _slide(work, operation["slide_id"])
            track = next((t for t in slide["timeline"]["tracks"] if t["id"] == operation["track_id"]), None)
            if track is None: raise ReferenceError("animation does not exist")
            if operation.get("sound"):
                track["sound"] = validate_sound(operation["sound"])
            else:
                track.pop("sound", None)
            changed.update({slide["id"], track["id"]})
        elif op == "set_music":
            if operation.get("music"):
                work["playback"]["music"] = validate_sound(operation["music"], loop=True)
            else:
                work["playback"].pop("music", None)
            changed.add(work["document_id"])
        elif op in {"group_elements", "ungroup_elements"}:
            slide = _slide(work, operation["slide_id"])
            if op == "group_elements":
                changed.update(group(work, slide, operation["element_ids"], group_id=operation.get("group_id")))
            else:
                changed.update(ungroup(work, slide, operation["element_ids"]))
            changed.add(slide["id"])
        elif op in {"place_elements", "set_parent"}:
            slide = _slide(work, operation["slide_id"])
            if op == "place_elements":
                changed.update(place(work, slide, operation["element_ids"], operation.get("target_id"), operation.get("position")))
            else:
                changed.update(reparent(work, slide, operation["element_ids"], operation.get("parent_id")))
            changed.add(slide["id"])
        elif op == "rotate_elements":
            slide = _slide(work, operation["slide_id"])
            changed.update(turn(work, slide, operation["element_ids"], operation["delta"], operation.get("pivot")))
            changed.add(slide["id"])
        elif op == "set_superimposed_layer":
            set_superimposed(work, operation)
            changed.update((operation["element_id"], work["document_id"]))
        elif op == "set_guides":
            set_guides(work, operation["guides"], enforce_locks=True)
            changed.add(work["document_id"])
        elif op == "set_margins":
            if operation.get("margins"):
                work["extensions"]["margins"] = validate_margins(operation["margins"], work["canvas"])
            else:
                work["extensions"].pop("margins", None)
            changed.add(work["document_id"])
        elif op in spt_data_ops.OPS:
            spt_data_ops.apply(work, operation, changed)
        elif op == "set_theme":
            work["theme"] = json_safe(operation["theme"]); changed.add(work["document_id"])
        elif op in spt_datasets.OPERATIONS:
            spt_datasets.apply(work, operation, changed, warnings)
        else: raise ValidationError(f"unsupported presentation operation: {op}")
    prune_superimposed(work, document)
    spt_datasets.prune(work)
    from .spt_connectors import refresh as refresh_connectors
    refresh_connectors(work)
    def visuals(data):
        art = [o for owner in (*data["masters"], *data["layouts"]) for o in owner.get("objects", [])]
        return {e["payload"].get("asset_id") for e in (*data["elements"].values(), *art) if e["kind"] in {"image", "sdrw"}}
    for asset_id in visuals(document) - visuals(work):
        if asset_id and asset_id not in visuals(work):
            work["assets"].pop(asset_id, None)
    # A sound nothing plays any more leaves the package with the edit that dropped it; undo brings both back.
    for asset_id in sound_refs(document) - sound_refs(work):
        if str(work["assets"].get(asset_id, {}).get("media_type", "")).startswith("audio/"):
            del work["assets"][asset_id]
    work["revision"] += 1
    return work, ApplyResult(work["revision"], tuple(sorted(changed)), operation_id, tuple(warnings))
