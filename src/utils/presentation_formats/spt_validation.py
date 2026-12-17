"""Structural and semantic validation for complete SPT documents."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .spt_elements import validate_element
from .spt_slides import validate_slide
from .spt_sound import sound_refs, validate_sound
from .spt_styles import validate_theme
from .spt_templates import validate_records
from .spt_timeline import validate_timeline
from .spt_transitions import validate_transition
from .spt_margins import validate_guides, validate_margins
from .spt_types import DEFAULT_LIMITS, Issue, ValidationReport
from .utils.spt_errors import SchemaError, SPTError, ValidationError
from .utils.spt_helpers import require_id


@lru_cache(maxsize=1)
def _schema_validator():
    from jsonschema import Draft202012Validator, FormatChecker
    schema_path = Path(__file__).with_name("schemas") / "spt_1_0.json"
    return Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8")), format_checker=FormatChecker())


def validate_document(document, *, mode="strict", limits=DEFAULT_LIMITS, max_issues=200):
    """Report what is wrong with a presentation. Malformed input yields an issue, never a stray exception."""
    try:
        return _validate(document, mode=mode, limits=limits, max_issues=max_issues)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        issue = Issue("error", ValidationError.code, f"malformed presentation structure: {exc}", "/", {})
        return ValidationReport(None, None, mode, (issue,), ())


def _validate(document, *, mode, limits, max_issues):
    issues = []; checks = []
    def run(name, fn, path):
        checks.append(name)
        try: fn()
        except SPTError as exc:
            issues.append(Issue("error", exc.code, str(exc), exc.path or path, exc.context))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            issues.append(Issue("error", ValidationError.code, str(exc), path, {}))
    required = {"format_id", "version", "profile", "document_id", "revision", "title", "locale",
                "canvas", "theme", "masters", "layouts", "sections", "slide_order", "slides", "elements",
                "assets", "playback", "metadata", "extensions"}
    run("root", lambda: (_ for _ in ()).throw(ValidationError("invalid presentation fields"))
        if not isinstance(document, dict) or set(document) != required else None, "/")
    if issues: return ValidationReport(None, None, mode, tuple(issues), tuple(checks))
    run("identity", lambda: require_id(document["document_id"], "document id"), "/document_id")
    run("format", lambda: (_ for _ in ()).throw(ValidationError("unsupported SPT identity/version"))
        if document["format_id"] != "slai.spt" or document["version"] != "1.0.0" or document["profile"] != "slai.spt/1.0" else None, "/version")
    if type(document["revision"]) is not int or document["revision"] < 1:
        issues.append(Issue("error", ValidationError.code, "revision must be a positive integer", "/revision"))
    run("theme", lambda: validate_theme(document["theme"]), "/theme")
    masters = {m.get("id"): m for m in document["masters"] if isinstance(m, dict)}
    layouts = {l.get("id"): l for l in document["layouts"] if isinstance(l, dict)}
    slide_map = {s.get("id"): s for s in document["slides"] if isinstance(s, dict)}
    if len(masters) != len(document["masters"]) or len(layouts) != len(document["layouts"]) or len(slide_map) != len(document["slides"]):
        issues.append(Issue("error", ValidationError.code, "duplicate or invalid master/layout/slide id", "/"))
    for m in document["masters"]:
        run("master", lambda m=m: require_id(m["id"]), "/masters")
    for layout in document["layouts"]:
        run("layout", lambda l=layout: require_id(l["id"]) if l.get("master_id") in masters else (_ for _ in ()).throw(ValidationError("layout master is missing")), "/layouts")
    run("templates", lambda: validate_records(document["masters"], document["layouts"], set(document["assets"])), "/layouts")
    if document["slide_order"] != [s.get("id") for s in document["slides"]] or len(set(document["slide_order"])) != len(document["slide_order"]):
        issues.append(Issue("error", ValidationError.code, "slide order must exactly match stored slides", "/slide_order"))
    section_slides = set(); section_ids = set()
    for section in document["sections"]:
        if (not isinstance(section, dict) or set(section) != {"id", "name", "slide_ids"}
                or not isinstance(section.get("name"), str)
                or not isinstance(section.get("slide_ids"), list)
                or any(not isinstance(i, str) or i not in slide_map for i in section["slide_ids"])
                or len(set(section["slide_ids"])) != len(section["slide_ids"])):
            issues.append(Issue("error", ValidationError.code, "invalid presentation section", "/sections")); continue
        run("section", lambda s=section: require_id(s["id"], "section id"), "/sections")
        if section.get("id") in section_ids:
            issues.append(Issue("error", ValidationError.code, "duplicate section id", "/sections"))
        section_ids.add(section.get("id"))
        if section_slides & set(section["slide_ids"]):
            issues.append(Issue("error", ValidationError.code, "a slide cannot belong to multiple sections", "/sections"))
        section_slides.update(section["slide_ids"])
    if len(document["slides"]) > limits.max_slides or len(document["elements"]) > limits.max_objects:
        issues.append(Issue("error", "spt.resource_limit", "presentation exceeds slide/object budget", "/"))
    asset_ids = set(document["assets"])
    for asset_id, record in document["assets"].items():
        if (not isinstance(record, dict) or record.get("id") != asset_id or record.get("path") != f"assets/{asset_id}"
                or not isinstance(record.get("sha256"), str) or asset_id != "sha256-" + record.get("sha256", "")
                or type(record.get("length")) is not int or record["length"] < 0):
            issues.append(Issue("error", ValidationError.code, "invalid content-addressed asset record", f"/assets/{asset_id}"))
    from .spt_models import model_view, MIME
    models = [e for e in document["elements"].values() if model_view(e) is not None]
    if len(models) > 16 or len({e["payload"].get("asset_id") for e in models}) > 8:
        issues.append(Issue("error", "spt.resource_limit", "At most 16 dynamic model objects and 8 distinct 3D assets are supported.", "/elements"))
    for eid, element in document["elements"].items():
        run("element", lambda e=element, i=eid: validate_element(e, asset_ids=asset_ids) if e.get("id") == i else (_ for _ in ()).throw(ValidationError("element key/id mismatch")), f"/elements/{eid}")
        if element.get("kind") in {"image", "sdrw"} and element.get("payload",{}).get("visual"):
            from .spt_visual import MIMES, SDRW
            key = element["payload"].get("asset_id")
            mime = document["assets"].get(key,{}).get("media_type")
            if mime not in MIMES.values() or (mime == SDRW) != (element["kind"] == "sdrw"):
                issues.append(Issue("error",ValidationError.code,"Visual asset and object type disagree.",f"/elements/{eid}"))
        if model_view(element) is not None and document["assets"].get(element["payload"].get("asset_id"), {}).get("media_type") != MIME:
            issues.append(Issue("error", ValidationError.code, "3D model requires a native SGEO asset.", f"/elements/{eid}"))
        action = element.get("action")
        target = action.get("slide_id") if isinstance(action, dict) else None
        if isinstance(target, str) and target not in slide_map:
            issues.append(Issue("error", "spt.reference", "An object links to a missing slide. Remove or change its slide link first.", f"/elements/{eid}/action"))
    if isinstance(document["extensions"], dict) and "margins" in document["extensions"]:
        run("margins", lambda: validate_margins(document["extensions"]["margins"], document["canvas"]), "/extensions/margins")
    if isinstance(document["extensions"], dict) and "guides" in document["extensions"]:
        run("guides", lambda: validate_guides(document["extensions"]["guides"], document["canvas"], slide_map),
            "/extensions/guides")
    if isinstance(document["extensions"], dict) and "datasets" in document["extensions"]:
        from .spt_datasets import validate_store
        run("datasets", lambda: validate_store(document["extensions"]["datasets"]), "/extensions/datasets")
    from .spt_layers import validate_superimposed
    run("superimposed layers", lambda: validate_superimposed(document), "/extensions/superimposed_layers")
    from .spt_interactions import validate_document as validate_interactions
    before_interactions = len(issues)
    run("interactions", lambda: validate_interactions(document), "/extensions/session_variables")
    interaction_valid = len(issues) == before_interactions
    music = document["playback"].get("music")
    if music is not None:
        run("music", lambda: validate_sound(music, loop=True), "/playback/music")
    all_ids = set(document["elements"])
    owners = {}
    for slide in document["slides"]:
        run("slide", lambda s=slide: validate_slide(s, layout_ids=set(layouts), element_ids=all_ids), "/slides")
        run("transition", lambda s=slide: validate_transition(s["transition"]), "/slides/transition")
        run("timeline", lambda s=slide: validate_timeline(s["timeline"], object_ids=set(s["object_ids"]),
            max_tracks=limits.max_tracks, max_keyframes=limits.max_keyframes), "/slides/timeline")
        for track in slide["timeline"]["tracks"]:
            if any(issue.severity == "error" for issue in issues):
                break
            if track.get("property") == "geometry" and track.get("target_id") in document["elements"]:
                from .spt_interpolation import topology
                item = document["elements"][track["target_id"]]
                origin = item["payload"].get("geometry") or item["payload"].get("view",{}).get("outline")
                if item["kind"] not in ("shape","sdrw") or not origin or topology(origin)!=topology(track["keyframes"][0]["value"]):
                    issues.append(Issue("error",ValidationError.code,"Geometry must match the editable object outline.","/slides/timeline"))
        for eid in slide["object_ids"]:
            if eid in owners:
                issues.append(Issue("error", "spt.reference", "an object belongs to multiple slides", "/slides"))
            owners[eid] = slide["id"]
    if not any(issue.severity == "error" for issue in issues):
        from .spt_morph_spec import validate_owners
        run("morph references", lambda: validate_owners(document["slides"], owners, document["elements"]), "/slides")
        for asset_id in sorted(sound_refs(document)):
            if not str(document["assets"].get(asset_id, {}).get("media_type", "")).startswith("audio/"):
                issues.append(Issue("error", "spt.reference", "a sound refers to a missing audio asset", f"/assets/{asset_id}"))
    if owners.keys() != all_ids:
        issues.append(Issue("error", "spt.reference", "every object must belong to a slide", "/elements"))
    for eid, element in document["elements"].items():
        if element["kind"] == "connector":
            from .spt_connectors import references
            for target in references(element["payload"]):
                if owners.get(target) != owners.get(eid) or target == eid:
                    issues.append(Issue("error", "spt.reference", "a connector joins objects on its own slide", f"/elements/{eid}/payload"))
    parents = {eid: e["parent_id"] for eid, e in document["elements"].items() if e["parent_id"] is not None}
    for eid, parent in parents.items():
        if owners.get(parent) != owners.get(eid):
            issues.append(Issue("error", "spt.reference", "parent and child must belong to one slide", f"/elements/{eid}/parent_id"))
        seen = {eid}; current = parent
        while current is not None:
            if current not in document["elements"]: issues.append(Issue("error", "spt.reference", "group parent is missing", f"/elements/{eid}/parent_id")); break
            if current in seen: issues.append(Issue("error", ValidationError.code, "cyclic element group", f"/elements/{eid}/parent_id")); break
            seen.add(current); current = parents.get(current)
    if mode == "strict" and interaction_valid:
        checks.append("json-schema-2020-12")
        try:
            validator = _schema_validator()
            for error in sorted(validator.iter_errors(document), key=lambda e: tuple(str(p) for p in e.path))[:max_issues]:
                path = "/" + "/".join(str(p) for p in error.path)
                issues.append(Issue("error", SchemaError.code, error.message, path, {}))
        except ImportError:
            issues.append(Issue("error", SchemaError.code, "jsonschema dependency is unavailable", "/", {}))
    return ValidationReport(document["document_id"], document["revision"], mode,
                            tuple(issues[:max_issues]), tuple(dict.fromkeys(checks)))
