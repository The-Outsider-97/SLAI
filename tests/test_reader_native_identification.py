"""Reader: identifying SLAI native packages and negotiating versions without trusting the file name.

Packages come from each format's own writer; only the manifest is rewritten (the one place a version or required feature is
declared) to simulate an older file, a newer one or one that needs a feature this build lacks.
"""
from __future__ import annotations

import io
import json
import zipfile

import pytest

from src.agents.reader.detection_engine import DetectionEngine
from src.agents.reader.native_formats import NativeFormatReader
from src.utils import sldc
from src.utils.sdrw import SDRWDocument
from src.utils.sgeo import SGEODocument
from src.utils.spt import SPTDocument


def _saved(doc, name: str) -> bytes:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / name
        doc.save(path)
        return path.read_bytes()


def _sgeo() -> bytes:
    doc = SGEODocument.new("Room", unit="m")
    doc.add_box(width=1.0, depth=1.0, height=1.0, name="Box")
    return _saved(doc, "a.sgeo")


def _sdrw() -> bytes:
    doc = SDRWDocument.new("Plan", unit="mm")
    doc.add_line((0, 0), (10, 0))
    return _saved(doc, "a.sdrw")


def _sldc() -> bytes:
    document = sldc.new_document("Spec", [{"type": "paragraph", "text": "The system must run at 50 Hz."}])
    document["schema"] = sldc.SCHEMA
    return sldc.dumps_package(sldc.SLDCPackage(document=document))


def _spt() -> bytes:
    return SPTDocument.new("Deck").dumps()


def _rewrite_manifest(raw: bytes, **changes) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == "manifest.json":
                manifest = json.loads(data)
                manifest.update(changes)
                data = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
            dst.writestr(zipfile.ZipInfo(info.filename, date_time=info.date_time), data, compress_type=info.compress_type)
    return out.getvalue()


CASES = {"sgeo": (_sgeo, "slai.sgeo"), "sdrw": (_sdrw, "slai.sdrw"), "sldc": (_sldc, "slai.sldc"), "spt": (_spt, "slai.spt")}


@pytest.fixture(scope="module")
def engine():
    return DetectionEngine()


@pytest.mark.parametrize("ext", sorted(CASES))
def test_each_native_format_is_identified_by_content_with_its_version(engine, ext):
    build, format_id = CASES[ext]
    payload = engine.detect(build(), name=f"x.{ext}")["payload"]
    assert payload["format_id"] == ext and payload["family"] == "slai"
    assert payload["extension_mismatch"] is False
    native = payload["native"]
    assert native["format"] == format_id and native["supported"] is True
    assert native["read_mode"] == "native" and native["version"] == native["current_version"]
    assert native["document_id"]
    assert native["extension_matches"] is True


@pytest.mark.parametrize("ext,other", [("sgeo", "sdrw"), ("sdrw", "sgeo"), ("sldc", "spt"), ("spt", "sgeo")])
def test_the_package_decides_the_format_not_the_extension(engine, ext, other):
    build, _ = CASES[other]
    payload = engine.detect(build(), name=f"misnamed.{ext}")["payload"]
    assert payload["format_id"] == other
    assert payload["extension_mismatch"] is True
    assert payload["native"]["extension_matches"] is False
    assert any(w.startswith("extension_content_mismatch") for w in payload["warnings"])


def test_a_plain_zip_with_a_native_name_is_not_called_native(engine):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("hello.txt", "hi")
    payload = engine.detect(out.getvalue(), name="fake.sgeo")["payload"]
    assert payload["format_id"] == "zip"             # nothing in the package confirms the .sgeo name
    assert payload["extension_mismatch"] is True
    assert "native" not in payload


def test_native_format_reader(subtests):
    with subtests.test("older spatial versions are read by upgrading in memory"):
        info = NativeFormatReader().identify(_rewrite_manifest(_sgeo(), format_version="0.2.0", schema="slai.sgeo/0.2"))
        assert info["supported"] is True and info["read_mode"] == "upgrade_in_memory"
        assert info["version"] == "0.2.0" and info["current_version"] == "0.3.0"
    with subtests.test("a newer unknown version is refused with the reason"):
        info = NativeFormatReader().identify(_rewrite_manifest(_sgeo(), format_version="9.0.0", schema="slai.sgeo/9.0"))
        assert info["supported"] is False and info["read_mode"] == "refused"
        assert info["reason"]
    with subtests.test("an unimplemented required feature is refused not silently dropped"):
        info = NativeFormatReader().identify(_rewrite_manifest(_sdrw(), requires=["drawing-primitives", "hologram-layer-v9"]))
        assert info["supported"] is False and info["read_mode"] == "refused"
        assert info["unsupported_requires"] == ["hologram-layer-v9"]
        assert "hologram-layer-v9" in info["reason"]
    with subtests.test("non package input is refused cleanly"):
        assert NativeFormatReader().identify(b"not a zip")["read_mode"] == "refused"


def test_a_damaged_native_package_is_reported_not_raised(engine):
    raw = _sgeo()
    payload = engine.detect(raw[: len(raw) // 2], name="cut.sgeo")["payload"]
    assert payload["damaged"] is True or payload["native"] is None or payload["native"]["supported"] is False


def test_identification_does_not_parse_the_document(monkeypatch):
    import src.utils.spatial_formats.container.reader as reader

    def boom(*a, **k):
        raise AssertionError("identify must stay at index level")

    monkeypatch.setattr(reader, "read_package", boom, raising=False)
    assert NativeFormatReader().identify(_sgeo())["supported"] is True
