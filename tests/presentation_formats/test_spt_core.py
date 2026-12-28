from __future__ import annotations

import io
import zipfile

import pytest

from src.communication.communication_artifacts import (
    artifact_reference,
    validate_artifact_reference,
)
from src.utils.presentation_formats.spt_document import SPTService
from src.utils.presentation_formats.spt_elements import new_element
from src.utils.presentation_formats.utils.spt_errors import (
    ConflictError,
    ReadOnlyDocumentError,
    SecurityError,
    ValidationError,
)
from src.utils.spt import SPTDocument, inspect, validate


def _deck():
    deck = SPTDocument.new("SPT test")
    slide = deck.query_slides()[0]["id"]
    text = deck.add_text(slide, "Deterministic evidence", {"x": 40, "y": 50, "width": 600, "height": 80})
    return deck, slide, text


def test_deterministic_round_trip_and_manifest_inventory():
    deck, _, _ = _deck()
    first = deck.dumps()
    second = deck.dumps()
    assert first == second
    with zipfile.ZipFile(io.BytesIO(first)) as package:
        assert package.infolist()[0].filename == "mimetype"
        assert package.infolist()[0].compress_type == zipfile.ZIP_STORED
        assert "presentation.json" in package.namelist()
        assert any(p.startswith("slides/") for p in package.namelist())
    opened = SPTDocument.from_bytes(first, mode="read")
    assert opened.dumps() == first
    assert opened.dirty is False
    assert inspect(first)["objects"] == 1
    assert validate(first).ok


def test_transaction_is_atomic_revision_safe_and_idempotent():
    deck, slide, text = _deck()
    revision = deck.revision
    with pytest.raises(ValidationError):
        deck.apply([{"op": "update_element", "element_id": text, "updates": {"name": "changed"}},
                    {"op": "not-real"}], expected_revision=revision)
    assert deck.revision == revision
    assert deck.compile_slide(slide)["commands"][0]["payload"]["paragraphs"][0]["runs"][0]["text"] == "Deterministic evidence"
    result = deck.apply([{"op": "update_element", "element_id": text, "updates": {"name": "changed"}}],
                        expected_revision=revision, operation_id="same-request")
    assert deck.revision == revision + 1
    assert deck.apply([{"op": "not-real"}], operation_id="same-request") == result
    with pytest.raises(ConflictError):
        deck.apply([{"op": "update_slide", "slide_id": slide, "updates": {"title": "stale"}}],
                   expected_revision=revision)


def test_apply(subtests):
    with subtests.test("animation is evaluated and reduced motion is static"):
        deck, slide, text = _deck()
        deck.apply([{"op": "add_animation", "slide_id": slide, "track": {
            "target_id": text, "property": "opacity", "duration": 2.0, "easing": "linear",
            "keyframes": [{"offset": 0.0, "value": 0.0}, {"offset": 1.0, "value": 1.0}]}}])
        assert deck.compile_slide(slide, time_seconds=1.0)["commands"][0]["style"]["opacity"] == pytest.approx(.5)
        assert deck.compile_slide(slide, time_seconds=1.0, reduced_motion=True)["commands"][0]["style"]["opacity"] == 1.0
    with subtests.test("image asset and object commit as one revision"):
        deck, slide, _ = _deck()
        revision = deck.revision
        image = deck.add_image(slide, b"\x89PNG\r\n\x1a\nimage", {"x": 1, "y": 1, "width": 50, "height": 50},
                               media_type="image/png", alt_text="Test image")
        assert deck.revision == revision + 1
        assert any(command["id"] == image for command in deck.compile_slide(slide)["commands"])
    with subtests.test("duplicate slide remaps objects and animation targets"):
        deck, slide, text = _deck()
        deck.apply([{"op": "add_animation", "slide_id": slide, "track": {"target_id": text,
            "property": "x", "duration": 1.0, "keyframes": [{"offset": 0.0, "value": 0.0},
            {"offset": 1.0, "value": 10.0}]}}])
        deck.apply([{"op": "duplicate_slide", "slide_id": slide}])
        copied_slide = next(s for s in deck.query_slides() if s["id"] != slide)
        commands = deck.compile_slide(copied_slide["id"], time_seconds=.5)["commands"]
        assert len(commands) == 1 and commands[0]["id"] != text
    with subtests.test("svg export reports static fallbacks"):
        deck, slide, _ = _deck()
        shape = new_element("shape", {"x": 10, "y": 10, "width": 20, "height": 20},
                            payload={"shape": "rectangle"}, role="decorative")
        deck.apply([{"op": "add_element", "slide_id": slide, "element": shape}])
        raw, report = deck.to_svg(slide)
        assert raw.startswith(b"<svg")
        assert report.exact


def test_asset_deduplication_and_content_integrity():
    deck, _, _ = _deck()
    raw = b"\x89PNG\r\n\x1a\nminimal-test-payload"
    asset = deck.add_asset(raw, media_type="image/png", filename="image.png")
    assert deck.add_asset(raw, media_type="image/png") == asset
    reopened = SPTDocument.from_bytes(deck.dumps())
    assert reopened.inspect()["assets"] == 1


def test_read_only_and_atomic_no_overwrite(tmp_path):
    deck, _, _ = _deck()
    target = tmp_path / "deck.spt"
    deck.save(target)
    with pytest.raises(ConflictError):
        SPTDocument.new("other").save(target)
    opened = SPTDocument.open(target)
    with pytest.raises(ReadOnlyDocumentError):
        opened.add_slide()


def test_service_enforces_scope_at_host_boundary():
    deck, slide, _ = _deck()
    service = SPTService(lambda scope, context, doc_id, revision: scope in context["scopes"])
    assert service.query(deck, {"scopes": {"read"}})[0]["id"] == slide
    with pytest.raises(SecurityError):
        service.present(deck, slide, {"scopes": {"read"}})


def test_communication_artifact_reference_is_scoped_metadata_not_access_grant():
    deck, _, _ = _deck()
    value = artifact_reference(artifact_id="deck-1", format_name="spt", format_version="1.0.0",
        revision=deck.revision, digest=deck.content_digest(), retrieval_ref="attachment-1",
        classification="confidential", audience=["reviewer"], purpose="design-review",
        scopes=["read", "present"])
    assert validate_artifact_reference(value) == value
    with pytest.raises(ValueError):
        validate_artifact_reference({**value, "scopes": ["admin"]})
