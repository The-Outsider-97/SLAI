"""Bounded declarative object activation and show-local state.

Authored variables are ordered: derived expressions can only refer to earlier
definitions. Actions are evaluated against a staged state in order, and navigation
or cue advancement is a single terminal operation. Automatic events reuse the
same planner; each batch is bounded, staged and independent of rendering.
"""
from __future__ import annotations

from copy import deepcopy

from . import spt_expressions as ex
from .utils.spt_errors import ReferenceError, ValidationError
from .utils.spt_helpers import require_id

FEATURE = "declarative-interactions-v1"
MAX_VARIABLES = 64
MAX_STEPS = 16
MAX_OBJECTS = 256
TERMINAL = ("navigate", "return", "cue")
AUTOMATIC_FEATURE = "automatic-interactions-v1"
AUTOMATIC = ("slide_enter", "slide_leave", "cue_complete", "variable_change")
MAX_EVENT_RULES = 32


def variables(document):
    return document["extensions"].get("session_variables", [])


def resolve_records(document, records=None):
    """Snapshot scalar cells through the existing dataset engine. Read-only inputs
    become literal derived values for both native and HTML execution.
    """
    from . import spt_datasets
    records = variables(document) if records is None else records
    if not isinstance(records, list) or len(records) > MAX_VARIABLES:
        raise ValidationError("A deck may contain at most 64 session variables.")
    store, cache, out = spt_datasets.state(document)["items"], {}, []
    for record in records:
        if not isinstance(record, dict):
            raise ValidationError("Invalid session variable record.")
        if "source" not in record:
            out.append(record)
            continue
        if "default" in record or "derived" in record:
            raise ValidationError("A dataset variable cannot also have a default or formula.")
        source = record["source"]
        if (not isinstance(source, dict) or set(source) != {"dataset", "column", "row"}
                or not isinstance(source["column"], str) or type(source["row"]) is not int
                or source["row"] < 0):
            raise ValidationError("A dataset variable identifies one dataset, column and zero-based row.")
        key = require_id(source["dataset"], "dataset id")
        if key not in store:
            raise ReferenceError("Session variable refers to a missing dataset.")
        if key not in cache:
            cache[key] = spt_datasets.resolved(store[key])
        columns, rows = cache[key]
        index = next((i for i, col in enumerate(columns) if col["key"] == source["column"]), None)
        if index is None or source["row"] >= len(rows):
            raise ReferenceError("Session variable refers to a missing dataset cell.")
        value = rows[source["row"]][index]
        if value is None:
            raise ValidationError("A session dataset variable cannot contain a missing value.")
        out.append({**{k: v for k, v in record.items() if k != "source"},
                    "derived": {"literal": value}})
    return out


def _require_type(expr, types, wanted):
    kind = ex.infer(expr, types)
    if kind is not None and kind != wanted:
        raise ValidationError("Interaction expression has the wrong result type.")


def _checked_value(record, value):
    if ex.scalar_type(value) != record["type"]:
        raise ValidationError("Session variable value has the wrong type.")
    if record["type"] == "number":
        value = float(value)
        if not record.get("min", -ex.MAX_NUMBER) <= value <= record.get("max", ex.MAX_NUMBER):
            raise ValidationError("Session variable is outside its bounds.")
    return value


def validate_variables(records):
    if not isinstance(records, list) or len(records) > MAX_VARIABLES:
        raise ValidationError("A deck may contain at most 64 session variables.")
    types, names = {}, set()
    for v in records:
        if not isinstance(v, dict) or set(v) - {"id", "name", "type", "default", "derived", "min", "max"}:
            raise ValidationError("Invalid session variable record.")
        key = require_id(v.get("id"), "variable id")
        name, kind = v.get("name"), v.get("type")
        if (key in types or not isinstance(name, str) or not name.strip() or len(name) > 80
                or name.strip().casefold() in names or kind not in ex.KINDS
                or any(0xD800 <= ord(c) <= 0xDFFF for c in name)):
            raise ValidationError("Session variables require unique IDs, names and valid types.")
        if ("default" in v) == ("derived" in v):
            raise ValidationError("A variable requires exactly one default or derived expression.")
        if "min" in v or "max" in v:
            if kind != "number":
                raise ValidationError("Only numeric variables have numeric bounds.")
            for bound in ("min", "max"):
                if bound in v and ex.scalar_type(v[bound]) != "number":
                    raise ValidationError("Variable bounds must be finite numbers.")
            if v.get("min", -ex.MAX_NUMBER) > v.get("max", ex.MAX_NUMBER):
                raise ValidationError("Variable bounds are reversed.")
        if "derived" in v:
            _require_type(v["derived"], types, kind)
        else:
            _checked_value(v, v["default"])
        types[key] = kind
        names.add(name.strip().casefold())
    initial(records)
    return types


def initial(records):
    values = {}
    for v in records:
        value = ex.evaluate(v["derived"], values) if "derived" in v else v["default"]
        values[v["id"]] = _checked_value(v, value)
    return values


def recompute(records, values):
    for v in records:
        if "derived" in v:
            values[v["id"]] = _checked_value(v, ex.evaluate(v["derived"], values))


def validate_sequence(action, types=None, records=None, slide_ids=None):
    if (not isinstance(action, dict) or set(action) - {"kind", "trigger", "condition", "steps", "else_steps", "watch"}
            or action.get("kind") != "sequence" or action.get("trigger") not in ("activate", *AUTOMATIC)):
        raise ValidationError("A declarative action requires a supported trigger and an ordered sequence.")
    trigger = action["trigger"]
    if trigger == "variable_change":
        key = require_id(action.get("watch"), "watched variable id")
        if types is not None and key not in types:
            raise ReferenceError("Automatic event watches a missing variable.")
    elif "watch" in action:
        raise ValidationError("Only variable-change triggers may watch a variable.")
    if "condition" in action:
        _require_type(action["condition"], types, "boolean")
    if "else_steps" in action and "condition" not in action:
        raise ValidationError("An alternate action list requires a condition.")
    definitions = {v["id"]: v for v in records} if records is not None else None
    for steps in [action.get("steps")] + ([action["else_steps"]] if "else_steps" in action else []):
        if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
            raise ValidationError("An action list contains 1 to 16 ordered steps.")
        for index, step in enumerate(steps):
            if not isinstance(step, dict) or not isinstance(step.get("op"), str):
                raise ValidationError("Invalid declarative action step.")
            op = step["op"]
            if op in TERMINAL and trigger != "activate":
                raise ValidationError("Automatic events cannot navigate, return or advance cues.")
            if op in TERMINAL and index != len(steps) - 1:
                raise ValidationError("Navigation or cue advancement must be the final step.")
            if op == "set" and set(step) == {"op", "variable", "value"}:
                key = require_id(step["variable"], "variable id")
                if definitions is not None:
                    if key not in definitions or "derived" in definitions[key]:
                        raise ValidationError("Only existing mutable variables can be assigned.")
                    _require_type(step["value"], types, definitions[key]["type"])
                else:
                    ex.infer(step["value"])
            elif op == "navigate" and set(step) == {"op", "slide_id"}:
                require_id(step["slide_id"], "action slide id")
                if slide_ids is not None and step["slide_id"] not in slide_ids:
                    raise ReferenceError("Interaction refers to a missing slide.")
            elif op == "feedback" and set(step) == {"op", "value"}:
                _require_type(step["value"], types, "string")
            elif op in ("return", "cue", "dismiss_feedback") and set(step) == {"op"}:
                pass
            else:
                raise ValidationError("Unknown or malformed declarative action step.")


def validate_binding(binding, element, types=None):
    if not isinstance(binding, dict) or not binding or set(binding) - {"text", "visible"}:
        raise ValidationError("Session binding supports text and/or visibility.")
    if element["kind"] == "group" or "placeholder" in element:
        raise ValidationError("Session bindings require ordinary, non-placeholder objects.")
    if "text" in binding:
        paragraphs = element["payload"].get("paragraphs", [])
        if (element["kind"] not in ("text", "shape") or len(paragraphs) != 1
                or len(paragraphs[0].get("runs", [])) != 1):
            raise ValidationError("Session text binding requires a single-run text or shape.")
        ex.infer(binding["text"], types)
    if "visible" in binding:
        _require_type(binding["visible"], types, "boolean")


def is_sequence(action):
    return isinstance(action, dict) and action.get("kind") == "sequence"


def interactive(element):
    return is_sequence(element.get("action")) or "session_binding" in element


def targets(action):
    """All possible fixed destinations, independent of session condition."""
    if not isinstance(action, dict):
        return set()
    if "slide_id" in action:
        return {action["slide_id"]}
    if is_sequence(action):
        return {s["slide_id"] for steps in (action["steps"], action.get("else_steps", []))
                for s in steps if s["op"] == "navigate"}
    return set()


def remap(element, slides, available):
    action = element.get("action")
    if not is_sequence(action):
        return
    for steps in (action["steps"], action.get("else_steps", [])):
        for step in steps:
            if step["op"] == "navigate":
                target = slides.get(step["slide_id"], step["slide_id"])
                if target not in available:
                    raise ReferenceError("Copy the sequence's destination slides or retarget it before copying.")
                step["slide_id"] = target


def validate_document(document):
    records = resolve_records(document)
    types = validate_variables(records)
    bound = {}
    slide_ids = set(document["slide_order"])
    affected = 0
    for eid, element in document["elements"].items():
        if not interactive(element):
            continue
        affected += 1
        if affected > MAX_OBJECTS:
            raise ValidationError("A deck may contain at most 256 declarative action or binding objects.")
        if is_sequence(element.get("action")):
            validate_sequence(element["action"], types, records, slide_ids)
            if element["kind"] == "group" or "placeholder" in element:
                raise ValidationError("Declarative activation requires an ordinary, non-placeholder object.")
        if "session_binding" in element:
            validate_binding(element["session_binding"], element, types)
            bound[eid] = element["session_binding"]
    for slide in document["slides"]:
        if len(automatic_actions(document["elements"][eid] for eid in slide["object_ids"])) > MAX_EVENT_RULES:
            raise ValidationError("A slide may contain at most 32 automatic event rules.")
    # Morphing and typing can synthesize their own temporary text or object IDs.
    # Refuse the combination instead of silently showing an incorrect bound value.
    if bound:
        for slide in document["slides"]:
            for track in slide["timeline"]["tracks"]:
                if track["property"] in ("typing", "morph") and (
                        track["target_id"] in bound or (track.get("morph") or {}).get("to") in bound):
                    raise ValidationError("Session-bound objects cannot use typing or object morph tracks.")
            if slide["transition"]["kind"] == "morph":
                raise ValidationError("Slide morph transitions cannot yet be combined with session bindings.")
    check_bindings(bound.values(), initial(records))


def check_bindings(bindings, values):
    # Preflight every bound expression before publishing an action, even off-slide.
    for binding in bindings:
        for expr in binding.values():
            ex.evaluate(expr, values)


def bindings(document):
    return [e["session_binding"] for e in document["elements"].values() if "session_binding" in e]


def plan(action, records, values, feedback, all_bindings, *, can_return, can_cue):
    """Stage a complete action, with no side effects on the supplied session state."""
    staged = dict(values)
    definitions = {v["id"]: v for v in records}
    enabled = "condition" not in action or ex.evaluate(action["condition"], staged)
    steps = action["steps"] if enabled else action.get("else_steps", [])
    terminal = None
    for step in steps:
        op = step["op"]
        if op == "set":
            key = step["variable"]
            staged[key] = _checked_value(definitions[key], ex.evaluate(step["value"], staged))
            recompute(records, staged)
        elif op == "feedback":
            feedback = ex.evaluate(step["value"], staged)
        elif op == "dismiss_feedback":
            feedback = ""
        elif op in TERMINAL:
            if op == "return" and not can_return:
                raise ValidationError("There is no previous slide visit to return to.")
            if op == "cue" and not can_cue:
                raise ValidationError("There is no remaining cue on this slide.")
            terminal = step
    check_bindings(all_bindings, staged)
    return staged, feedback, terminal


def automatic_actions(elements):
    """Object ownership order, not paint visibility, determines event rule order."""
    return [e["action"] for e in elements if is_sequence(e.get("action"))
            and e["action"]["trigger"] in AUTOMATIC]


def dispatch(actions, records, values, feedback, all_bindings, event, *, before=None):
    """One atomic event batch; each rule fires at most once, including watch chains.

    A watch sees a net change made by a preceding successful action, even if a
    later action restores the value. No recursive callbacks or navigation.
    """
    if event not in AUTOMATIC or len(actions) > MAX_EVENT_RULES:
        raise ValidationError("Invalid automatic event batch.")
    staged = dict(values)
    changed = {key for key, value in staged.items()
               if before is not None and before.get(key) != value}
    fired = set()

    def apply(index, action):
        nonlocal staged, feedback
        previous = staged
        staged, feedback, terminal = plan(action, records, staged, feedback, all_bindings,
                                          can_return=False, can_cue=False)
        if terminal is not None:
            raise ValidationError("Automatic events cannot navigate, return or advance cues.")
        changed.update(key for key, value in staged.items() if previous[key] != value)
        fired.add(index)

    if event != "variable_change":
        for index, action in enumerate(actions):
            if action["trigger"] == event:
                apply(index, action)
    while True:
        match = next(((i, a) for i, a in enumerate(actions) if i not in fired
                      and a["trigger"] == "variable_change" and a["watch"] in changed), None)
        if match is None:
            break
        apply(*match)
    return staged, feedback


def bind_scene(scene, values):
    """Apply display-only overrides to a freshly compiled scene, never the document.

    Visibility is a gate on the animation's current visibility; it cannot reveal
    objects excluded by authored visibility, ancestor visibility or animation.
    """
    result = []
    for command in scene["commands"]:
        binding = command.get("session_binding")
        if binding:
            if "visible" in binding and not ex.evaluate(binding["visible"], values):
                continue
            if "text" in binding:
                command = deepcopy(command)
                command["payload"]["paragraphs"][0]["runs"][0]["text"] = ex.display(ex.evaluate(binding["text"], values))
        result.append(command)
    return {**scene, "commands": result}


def describe(document):
    """Read-only graph and variable usage, built from the same native records."""
    edges, rules, usages = [], [], {v["id"]: {"count": 0, "items": []} for v in variables(document)}
    def use(key, item):
        usage = usages[key]
        usage["count"] += 1
        if len(usage["items"]) < 100:
            usage["items"].append(item)
    slides = document["slides"]
    following = None
    for slide in reversed(slides):
        sid = slide["id"]
        if following is not None:
            edges.append({"from": sid, "to": following, "kind": "linear"})
        if not slide["hidden"]:
            following = sid
        for eid in slide["object_ids"]:
            e = document["elements"][eid]
            action = e.get("action") or {}
            if "slide_id" in action:
                edges.append({"from": sid, "to": action["slide_id"], "kind": "link", "object": eid})
            elif action.get("kind") == "return":
                edges.append({"from": sid, "to": None, "kind": "return", "object": eid})
            elif is_sequence(action):
                if action["trigger"] in AUTOMATIC:
                    rules.append({"slide": sid, "object": eid, "trigger": action["trigger"],
                                  **({"watch": action["watch"]} if "watch" in action else {})})
                    if "watch" in action:
                        use(action["watch"], {"slide": sid, "object": eid, "kind": "watch"})
                for field in ("steps", "else_steps"):
                    for step in action.get(field, []):
                        op = step["op"]
                        if op in ("navigate", "return"):
                            edges.append({"from": sid, "to": step.get("slide_id"),
                                          "kind": ("true" if field == "steps" else "false")
                                          if "condition" in action else "ordered",
                                          "action": op, "object": eid})
            def scan(value, label):
                if isinstance(value, dict):
                    if "var" in value and value["var"] in usages:
                        use(value["var"], {"slide": sid, "object": eid, "kind": label})
                    if value.get("op") == "set" and value.get("variable") in usages:
                        use(value["variable"], {"slide": sid, "object": eid, "kind": "assignment"})
                    for child in value.values():
                        scan(child, label)
                elif isinstance(value, list):
                    for child in value:
                        scan(child, label)
            scan(action, "expression")
            scan(e.get("session_binding", {}), "binding")
    for v in variables(document):
        if "derived" not in v:
            continue
        def refs(node):
            if "var" in node:
                yield node["var"]
            for arg in node.get("args", []):
                yield from refs(arg)
        for key in refs(v["derived"]):
            use(key, {"variable": v["id"], "kind": "derived"})
    order = {sid: index for index, sid in enumerate(document["slide_order"])}
    edges.sort(key=lambda edge: (order[edge["from"]], edge["kind"], edge.get("object", "")))
    # Bound the response even when many ASTs refer to the same variable.
    return {"start": following, "edges": edges,
            "usage": usages, "automatic_rules": rules}
