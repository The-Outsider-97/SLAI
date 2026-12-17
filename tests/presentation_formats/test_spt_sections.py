"""Native sections remain portable and use the existing revision/undo and clipboard contracts."""
from uuid import uuid4

import pytest

from src.utils.spt import SPTDocument
from src.utils.presentation_formats.utils.spt_errors import ValidationError, ConflictError


def section_deck():
    doc = SPTDocument.new("Sections")
    first = doc.query_slides()[0]["id"]
    second = doc.add_slide("Second")
    third = doc.add_slide("Third")
    section = str(uuid4())
    item = doc.add_shape(first, dict(x=10, y=20, width=80, height=40), text="Next")
    doc.apply([{"op": "set_object_action", "element_id": item, "action": {"slide_id": second}},
               {"op": "add_section", "section_id": section, "name": "Part one", "slide_ids": [first, second]}])
    return doc, first, second, third, section, item


def test_section_accessor_and_atomic_membership():
    doc, first, second, third, section, _ = section_deck()
    detached = doc.sections
    detached[0]["slide_ids"].clear()
    assert doc.sections[0]["slide_ids"] == [first, second]
    before = doc.revision
    doc.apply([{"op": "update_section", "section_id": section,
                "updates": {"name": "Renamed", "slide_ids": [third, first]}}],
              expected_revision=before)
    assert doc.revision == before + 1
    assert doc.sections == [{"id": section, "name": "Renamed", "slide_ids": [first, third]}]
    loaded = SPTDocument.from_bytes(doc.dumps())
    assert loaded.sections == doc.sections
    doc.undo()
    assert doc.sections[0]["slide_ids"] == [first, second]
    doc.redo()
    assert doc.sections[0]["name"] == "Renamed"


def test_duplicate_section_remaps_internal_links_and_is_one_undo():
    doc, first, second, third, section, item = section_deck()
    clone = str(uuid4())
    before = doc.revision
    doc.apply([{"op": "duplicate_section", "section_id": section, "new_section_id": clone}],
              expected_revision=before)
    assert doc.revision == before + 1
    first_copy, second_copy = doc.sections[1]["slide_ids"]
    assert doc.sections[1]["id"] == clone
    assert [s["id"] for s in doc.query_slides()] == [first, second, first_copy, second_copy, third]
    copied = doc.slide_details(first_copy)["elements"][0]
    assert copied["id"] != item
    assert copied["action"]["slide_id"] == second_copy
    assert doc.slide_details(first)["elements"][0]["action"]["slide_id"] == second
    assert SPTDocument.from_bytes(doc.dumps()).sections == doc.sections
    doc.undo()
    assert len(doc.query_slides()) == 3
    assert len(doc.sections) == 1
    doc.redo()
    assert doc.sections[1]["slide_ids"] == [first_copy, second_copy]


def test_section_membership_conflicts_and_deletion_are_atomic():
    doc, first, second, third, section, _ = section_deck()
    other = str(uuid4())
    doc.apply([{"op": "add_section", "section_id": other, "name": "Other", "slide_ids": [third]}])
    before = doc.dumps()
    with pytest.raises(ValidationError):
        doc.apply([{"op": "update_section", "section_id": section, "updates": {"slide_ids": [third]}}])
    assert doc.dumps() == before
    with pytest.raises(ValidationError):
        doc.apply([{"op": "update_section", "section_id": section, "updates": {"slide_ids": [first, first]}}])
    assert doc.dumps() == before
    with pytest.raises(ConflictError):
        doc.apply([{"op": "update_section", "section_id": section, "updates": {"name": "Stale"}}],
                  expected_revision=doc.revision - 1)
    assert doc.dumps() == before
    doc.apply([{"op": "remove_slide", "slide_id": second, "unlink": True}])
    assert doc.sections[0]["slide_ids"] == [first]
    doc.undo()
    assert doc.sections[0]["slide_ids"] == [first, second]
    doc.apply([{"op": "remove_section", "section_id": section}])
    assert len(doc.query_slides()) == 3
    assert [s["id"] for s in doc.sections] == [other]


def test_duplicate_single_slide_inherits_membership():
    doc, first, second, third, section, _ = section_deck()
    doc.apply([{"op": "duplicate_slide", "slide_id": first}])
    copy = doc.query_slides()[1]["id"]
    assert doc.sections[0]["slide_ids"] == [first, copy, second]
    doc.undo()
    assert doc.sections[0]["slide_ids"] == [first, second]
