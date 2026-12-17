"""Cross-runtime vectors plus native document/session integration."""
import json
from pathlib import Path
from uuid import uuid4

import pytest

from src.utils.presentation_formats import spt_expressions as ex, spt_interactions as runtime
from src.utils.spt import ConflictError, SPTDocument, SPTError, ValidationError

BOX = dict(x=20, y=20, width=180, height=60)
VECTORS = json.loads((Path(__file__).parent / "fixtures" / "spt_session_vectors.json").read_text(encoding="utf-8"))


def lit(value):
    return {"literal": value}


def var(key):
    return {"var": key}


def op(name, *args):
    return {"op": name, "args": list(args)}


def sequence(steps, **extra):
    return {"kind": "sequence", "trigger": "activate", "steps": steps, **extra}


@pytest.mark.parametrize("case", VECTORS["cases"], ids=lambda case: case["name"])
def test_shared_runtime_vectors(case):
    records = VECTORS["variables"]
    types = runtime.validate_variables(records)
    runtime.validate_sequence(case["action"], types, records)
    values = runtime.initial(records)
    assert values == VECTORS["initial"]
    kwargs = dict(can_return=case.get("can_return", False), can_cue=case.get("can_cue", False))
    if "error" in case:
        with pytest.raises(ValidationError, match=case["error"]):
            runtime.plan(case["action"], records, values, VECTORS["feedback"], case.get("bindings", []), **kwargs)
    else:
        new, feedback, terminal = runtime.plan(case["action"], records, values, VECTORS["feedback"], case.get("bindings", []), **kwargs)
        assert {"values": new, "feedback": feedback, "terminal": terminal} == case["expected"]
    assert values == VECTORS["initial"]


@pytest.mark.parametrize("case", VECTORS["display"])
def test_shared_display_vectors(case):
    assert ex.display(case["value"]) == case["text"]


def quiz():
    doc = SPTDocument.new("Quiz")
    slide = doc.query_slides()[0]["id"]
    details = doc.add_slide("Explanation")
    score, answered, weighted = [str(uuid4()) for _ in range(3)]
    button = doc.add_shape(slide, BOX, text="Correct", alt_text="Correct answer")
    label = doc.add_text(slide, "0", dict(BOX, y=100))
    success = doc.add_text(slide, "Answered", dict(BOX, y=180))
    branch = doc.add_shape(slide, dict(BOX, y=260), text="Explanation")
    back = doc.add_shape(details, BOX, text="Return")
    records = [
        dict(id=score, name="Score", type="number", default=0, min=0, max=1),
        dict(id=answered, name="Answered", type="boolean", default=False),
        dict(id=weighted, name="Weighted", type="number", derived=op("multiply", var(score), lit(2))),
    ]
    doc.apply([
        dict(op="set_session_variables", variables=records),
        dict(op="update_slide", slide_id=details, updates={"hidden": True}),
        dict(op="set_object_action", element_id=button, action=sequence([
            dict(op="set", variable=score, value=lit(1)),
            dict(op="set", variable=answered, value=lit(True)),
            dict(op="feedback", value=lit("Correct"))],
            condition=op("not", var(answered)), else_steps=[dict(op="feedback", value=lit("Already answered"))])),
        dict(op="set_session_binding", element_id=label, binding={"text": var(weighted)}),
        dict(op="set_session_binding", element_id=success, binding={"visible": var(answered)}),
        dict(op="set_object_action", element_id=branch, action=sequence([dict(op="navigate", slide_id=details)],
             condition=var(answered), else_steps=[dict(op="feedback", value=lit("Answer first"))])),
        dict(op="set_object_action", element_id=back, action={"kind": "return"}),
    ])
    return doc, (slide, details), (score, answered, weighted), (button, label, success, branch, back)


def test_native_session_state_branch_and_private_values():
    doc, (slide, details), (score, answered, weighted), (button, label, success, branch, back) = quiz()
    raw = doc.dumps()
    show = doc.start_show(clock=lambda: 0.0, reduced_motion=True)
    other = doc.start_show(clock=lambda: 0.0, reduced_motion=True)
    assert success not in {c["id"] for c in show.frame()["scene"]["commands"]}
    assert "session_values" not in show.frame()
    show.control("activate", target=branch)
    assert show.slide_id == slide and show.frame()["feedback"] == "Answer first"
    seq = show.sequence
    show.control("activate", target=button, expected_sequence=seq)
    with pytest.raises(ConflictError):
        show.control("activate", target=button, expected_sequence=seq)
    frame = show.frame(presenter=True)
    assert frame["session_values"] == {score: 1, answered: True, weighted: 2}
    assert other.frame(presenter=True)["session_values"][score] == 0
    commands = {c["id"]: c for c in frame["scene"]["commands"]}
    assert commands[label]["payload"]["paragraphs"][0]["runs"][0]["text"] == "2"
    assert success in commands
    show.control("activate", target=button)
    assert show.frame()["feedback"] == "Already answered"
    show.control("activate", target=branch)
    assert show.slide_id == details
    show.control("activate", target=back)
    assert show.slide_id == slide
    assert show.frame(presenter=True)["session_values"][score] == 1
    assert doc.dumps() == raw
    reopened = SPTDocument.from_bytes(raw)
    assert reopened.dumps() == raw
    assert reopened.start_show().frame(presenter=True)["session_values"][score] == 0


def test_dataset_snapshot_uses_native_calculated_column_and_cannot_be_written():
    doc = SPTDocument.new("Scenario")
    slide = doc.query_slides()[0]["id"]
    ds, cost, weight, result = [str(uuid4()) for _ in range(4)]
    item = doc.add_text(slide, "Fallback", BOX)
    dataset = {"id": ds, "name": "Inputs", "columns": [{"key":"cost","name":"Cost","type":"number"}],
               "rows": [[10]], "calculated": [{"key":"twice","name":"Twice","op":"multiply","args":["cost",2]}]}
    records = [
        dict(id=cost, name="Source cost", type="number", source={"dataset":ds,"column":"twice","row":0}),
        dict(id=weight, name="Weight", type="number", default=0.5, min=0, max=1),
        dict(id=result, name="Result", type="number", derived=op("multiply",var(cost),var(weight))),
    ]
    doc.apply([dict(op="put_dataset",dataset=dataset),dict(op="set_session_variables",variables=records),
               dict(op="set_session_binding",element_id=item,binding={"text":var(result)})])
    before = doc.dumps()
    assert doc.start_show().frame(presenter=True)["session_values"][result] == 10
    assert doc.session_variables[0]["source"]["dataset"] == ds
    assert doc.session_runtime_variables[0]["derived"] == lit(20)
    with pytest.raises(SPTError):
        doc.apply([dict(op="set_object_action",element_id=item,action=sequence([dict(op="set",variable=cost,value=lit(3))]))])
    with pytest.raises(SPTError):
        doc.apply([dict(op="remove_dataset",dataset_id=ds)])
    assert doc.dumps() == before
    stale = doc.start_show()
    doc.apply([dict(op="put_dataset",dataset={**dataset,"rows":[[20]]})])
    with pytest.raises(ConflictError):
        stale.frame()
    assert doc.start_show().frame(presenter=True)["session_values"][result] == 20


@pytest.mark.parametrize("bad", [
    {"literal":float("inf")}, {"literal":float("nan")}, {"literal":None},
    {"op":"exec","args":[{"literal":"script"}]}, {"var":"not-a-uuid"},
    {"op":"add","args":[{"literal":True},{"literal":2}]},
    {"op":"not","args":[{"literal":1}]},
])
def test_bad_expressions_rejected(bad):
    with pytest.raises(ValidationError):
        ex.infer(bad, {})


def test_expression_depth_cycle_and_dangling_reference_are_rejected():
    tree = lit(True)
    for _ in range(13):
        tree = op("not",tree)
    with pytest.raises(ValidationError, match="complexity"):
        ex.infer(tree,{})
    a,b = str(uuid4()),str(uuid4())
    with pytest.raises(ValidationError,match="unknown or later"):
        runtime.validate_variables([dict(id=a,name="A",type="number",derived=var(b)),dict(id=b,name="B",type="number",derived=var(a))])
    doc, _, _, _ = quiz()
    before = doc.dumps()
    with pytest.raises(SPTError):
        doc.apply([dict(op="set_session_variables",variables=[])])
    assert doc.dumps() == before


def test_copy_reference_remapping_and_cross_deck_refusal():
    doc, (slide, details), _, (button, label, success, branch, back) = quiz()
    doc.apply([dict(op="set_object_action",element_id=branch,action=sequence([dict(op="navigate",slide_id=slide)]))])
    doc.apply([dict(op="duplicate_slide",slide_id=slide)])
    clone = doc.query_slides()[1]["id"]
    copied = [e for e in doc.slide_details(clone)["elements"] if (e.get("action") or {}).get("kind")=="sequence"]
    assert any(runtime.targets(e["action"]) == {clone} for e in copied)
    other = SPTDocument.new()
    before = other.dumps()
    with pytest.raises(SPTError,match="Cross-deck paste"):
        other.paste(doc.copy(slide,[button]),slide_id=other.query_slides()[0]["id"])
    assert other.dumps() == before
    doc.undo()
    doc.redo()
    doc.validate().raise_for_errors()


def test_static_exports_report_interaction_and_binding_loss():
    doc, (slide, _), _, _ = quiz()
    _, report = doc.to_svg(slide)
    assert {"declarative-interaction","session-binding"} <= {f.feature for f in report.findings}
    _, report = doc.to_pptx()
    assert {"declarative-interaction","session-binding"} <= {f.feature for f in report.findings}
