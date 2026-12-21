"""Reader: native SLAI formats, structure/requirement extraction, analyze mode, time budget and content-keyed parse cache.

Native files are produced by each format's own writer, never hand-assembled, so these tests also fail if a loader and the Reader
drift apart. Nothing is mocked except time, which is replaced by a deadline of zero where a deadline is the thing under test.
"""
from __future__ import annotations

import os
import zipfile
from pathlib import Path

import pytest

from src.agents.reader.native_formats import NATIVE_EXTENSIONS, NativeFormatReader
from src.agents.reader.parser_engine import ParserEngine
from src.agents.reader.structure_engine import StructureEngine
from src.agents.reader.utils.reader_error import ParseFailureError, ReaderCancelledError, ReaderTimeoutError
from src.agents.reader.utils.reader_helpers import parse_cache_key
from src.utils import sldc
from src.utils.sdrw import SDRWDocument
from src.utils.sgeo import SGEODocument
from src.utils.spt import SPTDocument

SPEC = """# Pump Subsystem Specification

## 1 Scope

This document defines the pump subsystem. See Section 2.1 for flow and Table 3 for limits. Section 9 is reserved.

## 2 Requirements

### 2.1 Flow

The pump shall deliver at least 5 L/min at 20 \u00b0C. The pump shall deliver exactly 4 L/min under nominal load.
The maximum operating pressure should be approximately 6 bar. The inlet shall not exceed 8 bar.

### 2.2 Safety

The controller shall log every fault. The controller shall not log every fault to the display.
The supply voltage must be 24 V; the unit is typically 12 V in field kits. The housing mass is TBD.

### 2.3 Environment

## 3 Limits

Table 3: Operating limits

| Parameter | Min | Max |
|-----------|-----|-----|
| Pressure  | 1 bar | |
| Flow      | 1 L/min | 10 L/min |

The maximum flow is 10 L/min. The minimum flow shall be 12 L/min. See Figure 4.
"""


@pytest.fixture(scope="module")
def spec_report(tmp_path_factory):
    path = tmp_path_factory.mktemp("spec") / "spec.md"
    path.write_text(SPEC, encoding="utf-8")
    return StructureEngine().analyze(ParserEngine().parse(str(path)))


# ----------------------------------------------------------------------------- native files
@pytest.fixture()
def native_files(tmp_path):
    files = {}
    document = sldc.new_document("Spec", [
        {"type": "heading", "text": "Scope", "attributes": {"level": 1}},
        {"type": "paragraph", "text": "The system must run at 50 Hz."},
        {"type": "table", "text": "", "table": {"columns": 2, "header_rows": 1,
                                                 "rows": [[{"text": "Part"}, {"text": "Qty"}], [{"text": "Pump"}, {"text": "2"}]]}},
    ])
    document["schema"] = sldc.SCHEMA                      # tables are a 1.x block type
    files["sldc"] = tmp_path / "a.sldc"
    files["sldc"].write_bytes(sldc.dumps_package(sldc.SLDCPackage(document=document)))

    room = SGEODocument.new("Room", unit="m")
    wall = room.add_box(width=3.0, depth=0.2, height=2.7, name="Wall A", position=(0, 0, 1.35))
    room.add_claim(wall, "is_load_bearing", evidence="survey-12", confidence=0.7, agent="surveyor")
    files["sgeo"] = tmp_path / "a.sgeo"
    room.save(files["sgeo"])
    files["sgeo_ids"] = {"wall": wall}

    plan = SDRWDocument.new("Plan A", unit="mm")
    line = plan.add_line((0, 0), (1500, 0), layer="walls", create_layer=True)
    plan.attach_semantics(line, {"category": "wall"}, namespace="aec")
    files["sdrw"] = tmp_path / "a.sdrw"
    plan.save(files["sdrw"])
    files["sdrw_ids"] = {"line": line}

    deck = SPTDocument.new("Deck")
    first = deck.query_slides()[0]["id"]
    text_id = deck.add_text(first, "The valve shall close within 2 s.", dict(x=20, y=20, width=300, height=60))
    files["spt"] = tmp_path / "a.spt"
    files["spt"].write_bytes(deck.dumps())
    files["spt_ids"] = {"text": text_id}
    return files


def test_every_native_extension_is_accepted_by_the_parser(native_files):
    assert NATIVE_EXTENSIONS == {".sldc", ".sgeo", ".sdrw", ".spt"}
    for ext in ("sldc", "sgeo", "sdrw", "spt"):
        result = ParserEngine().parse(str(native_files[ext]))
        assert result["status"] == "ok" and result["content"].strip(), ext
        assert result["metadata"]["parser_metadata"]["native"], ext
        assert result["metadata"]["parser_metadata"]["blocks"], ext


def test_blocks_map_content_ranges_to_the_files_own_stable_ids(native_files):
    for ext, ids_key in (("sgeo", "wall"), ("sdrw", "line"), ("spt", "text")):
        result = ParserEngine().parse(str(native_files[ext]))
        blocks = result["metadata"]["parser_metadata"]["blocks"]
        wanted = native_files[f"{ext}_ids"][ids_key]
        assert wanted in {b["id"] for b in blocks}, (ext, [b["id"] for b in blocks])
        for block in blocks:                              # every range is real and inside the content the Reader returned
            assert 0 <= block["start"] <= block["end"] <= len(result["content"])
    sldc_blocks = ParserEngine().parse(str(native_files["sldc"]))["metadata"]["parser_metadata"]["blocks"]
    assert [b["id"] for b in sldc_blocks][:3] == ["b00001", "b00002", "b00003"]


def test_sldc_content_is_the_formats_own_text_extraction(native_files):
    result = ParserEngine().parse(str(native_files["sldc"]))
    assert "The system must run at 50 Hz." in result["content"]
    assert "Pump" in result["content"]


def test_claims_keep_their_attribution(native_files):
    result = ParserEngine().parse(str(native_files["sgeo"]))
    assert "is_load_bearing" in result["content"] and "survey-12" in result["content"] and "surveyor" in result["content"]


@pytest.mark.parametrize("ext", ["sldc", "sgeo", "sdrw", "spt"])
def test_corrupt_native_files_fail_with_a_typed_error(native_files, ext, tmp_path):
    raw = native_files[ext].read_bytes()
    broken = tmp_path / f"broken.{ext}"
    broken.write_bytes(raw[: len(raw) // 2])
    with pytest.raises(ParseFailureError):
        ParserEngine().parse(str(broken))
    wrong = tmp_path / f"wrong.{ext}"
    wrong.write_bytes(b"PK\x03\x04 not a package")
    with pytest.raises(ParseFailureError):
        ParserEngine().parse(str(wrong))


def test_a_package_with_the_wrong_extension_is_read_as_what_it_is_and_flagged(native_files, tmp_path):
    swapped = tmp_path / "swapped.sgeo"
    swapped.write_bytes(native_files["sdrw"].read_bytes())          # the loader validated it fully; the manifest decides the format
    result = ParserEngine().parse(str(swapped))
    assert result["content"].startswith("SDRW document")
    assert any(w.startswith("extension_mismatch:.sgeo_holds_slai.sdrw") for w in result["warnings"])


def test_reader_reports_unsupported_extension_for_the_native_reader():
    from src.agents.reader.utils.reader_error import UnsupportedFormatError
    with pytest.raises(UnsupportedFormatError):
        NativeFormatReader().read(".txt", b"x", source="x.txt")


# ----------------------------------------------------------------------------- structure
def test_sections_are_numbered_and_nested(spec_report):
    titles = {s["title"]: s for s in spec_report["sections"]}
    assert titles["2.1 Flow"]["number"] == "2.1" and titles["2.1 Flow"]["level"] == 3
    assert titles["2 Requirements"]["number"] == "2"


def test_headings_that_only_introduce_subsections_are_not_gaps(spec_report):
    empty = [g["text"] for g in spec_report["gaps"] if g["kind"] == "empty_section"]
    assert any("2.3 Environment" in t for t in empty)
    assert not any("'2 Requirements'" in t for t in empty)


def test_requirement_modalities_and_states(spec_report):
    by_text = {r["text"]: r for r in spec_report["requirements"]}
    assert by_text["The inlet shall not exceed 8 bar."]["modality"] == "prohibited"
    assert by_text["The pump shall deliver at least 5 L/min at 20 \u00b0C."]["modality"] == "mandatory"
    hedged = by_text["The maximum operating pressure should be approximately 6 bar."]
    assert hedged["modality"] == "recommended" and hedged["state"] == "uncertain"


def test_quantities_carry_comparators_and_table_columns_qualify_their_cells(spec_report):
    found = {(q["raw"], q["comparator"]) for q in spec_report["quantities"]}
    assert ("5 L/min", "lower_bound") in found and ("8 bar", "upper_bound") in found and ("4 L/min", "exact") in found
    assert ("1 L/min", "lower_bound") in found and ("10 L/min", "upper_bound") in found     # from the Min / Max columns


def test_references_resolve_or_are_reported_missing(spec_report):
    status = {r["text"]: r["status"] for r in spec_report["references"]}
    assert status["Section 2.1"] == "resolved" and status["Table 3"] == "resolved"
    assert status["Section 9"] == "unresolved" and status["Figure 4"] == "unresolved"
    assert {g["text"] for g in spec_report["gaps"] if g["kind"] == "unresolved_reference"} == {"Section 9", "Figure 4"}


def test_placeholders_and_empty_cells_are_missing_information(spec_report):
    kinds = {g["kind"] for g in spec_report["gaps"]}
    assert {"placeholder", "empty_table_cells", "empty_section"} <= kinds
    assert all(g["state"] == "missing" for g in spec_report["gaps"])


def test_contradiction_candidates_are_leads_with_provenance(spec_report):
    reasons = [c["reason"] for c in spec_report["contradiction_candidates"]]
    assert any("4 L/min violates the lower bound 5 L/min" in r for r in reasons)
    assert any("12 L/min is above upper bound 10 L/min" in r for r in reasons)
    for candidate in spec_report["contradiction_candidates"]:
        assert candidate["state"] == "inferred"
        for side in ("a", "b"):
            source = candidate[side]["source"]
            assert source["line_start"] >= 1 and source["end"] > source["start"]


def test_no_false_contradiction_between_unrelated_quantities(spec_report):
    text = " ".join(c["reason"] for c in spec_report["contradiction_candidates"])
    assert "24 V" not in text and "8 bar" not in text


def test_information_states_are_counted_and_ids_are_stable():
    engine = StructureEngine()
    doc = {"source": "d.txt", "content": SPEC, "metadata": {}}
    one, two = engine.analyze(doc), engine.analyze(doc)
    assert [r["id"] for r in one["requirements"]] == [r["id"] for r in two["requirements"]]
    assert set(one["information_states"]) >= {"raw", "stated", "inferred", "uncertain", "missing"}
    assert one["information_states"]["raw"] == len(SPEC)


def test_structure_follows_native_block_ids(native_files):
    document = ParserEngine().parse(str(native_files["spt"]))
    report = StructureEngine().analyze(document)
    requirement = next(r for r in report["requirements"] if "valve" in r["text"])
    assert requirement["source"]["block_id"] == native_files["spt_ids"]["text"]


def test_unit_conversion_catches_a_mismatch_across_units():
    doc = {"source": "u.txt", "metadata": {}, "content": "The tank shall hold exactly 2 L of fluid.\nThe tank shall hold exactly 2500 mL of fluid.\n"}
    report = StructureEngine().analyze(doc)
    assert any(c["kind"] == "numeric_mismatch" for c in report["contradiction_candidates"])
    same = {"source": "u.txt", "metadata": {}, "content": "The tank shall hold exactly 2 L of fluid.\nThe tank shall hold exactly 2000 mL of fluid.\n"}
    assert not StructureEngine().analyze(same)["contradiction_candidates"]


def test_modal_conflict_is_found_between_documents():
    a = {"source": "a.txt", "metadata": {}, "content": "The controller shall log every fault.\n"}
    b = {"source": "b.txt", "metadata": {}, "content": "The controller shall not log every fault.\n"}
    result = StructureEngine().analyze_many([a, b])
    assert any(c["kind"] == "modal_conflict" for c in result["cross_document_candidates"])


def test_cancellation_and_deadline_are_honoured():
    big = {"source": "big.txt", "metadata": {}, "content": "\n".join(f"The unit {i} shall weigh at most {i} kg." for i in range(3000))}
    with pytest.raises(ReaderCancelledError):
        StructureEngine().analyze(big, should_cancel=lambda: True)
    with pytest.raises(ReaderTimeoutError):
        StructureEngine().analyze(big, deadline_seconds=0.0)


def test_limits_are_reported_when_truncating(monkeypatch):
    engine = StructureEngine()
    engine.max_content_chars = 2000
    report = engine.analyze({"source": "t.txt", "metadata": {}, "content": "The unit shall weigh at most 5 kg.\n" * 500})
    assert any("content_truncated" in item for item in report["limits"])


# ----------------------------------------------------------------------------- agent
@pytest.fixture(scope="module")
def agent():
    from src.agents.agent_factory import AgentFactory
    from src.agents.collaborative.shared_memory import SharedMemory
    from src.agents.reader_agent import ReaderAgent
    return ReaderAgent(SharedMemory(), AgentFactory())


def test_analyze_mode_reads_native_and_text_files(agent, native_files, tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_text(SPEC, encoding="utf-8")
    result = agent.perform_task({"mode": "analyze", "files": [str(spec), str(native_files["spt"])], "write_checkpoints": False})
    assert result["status"] == "ok"
    analysis = {Path(a["source"]["path"]).name: a for a in result["payload"]["analysis"]}
    assert len(analysis["spec.md"]["contradiction_candidates"]) >= 2
    assert any("valve" in r["text"] for r in analysis["a.spt"]["requirements"])
    assert "analyze" in agent.capabilities()["modes"] and agent.capabilities()["structure"]["information_states"]


def test_analyze_reports_partial_when_one_file_fails(agent, tmp_path, native_files):
    bad = tmp_path / "bad.sgeo"
    bad.write_bytes(b"PK\x03\x04junk")
    result = agent.perform_task({"mode": "analyze", "files": [str(native_files["sgeo"]), str(bad)], "write_checkpoints": False})
    assert result["status"] == "partial" and result["errors"]


def test_analyze_requires_files(agent):
    assert agent.perform_task({"mode": "analyze", "files": []})["status"] == "error"


def test_task_time_budget_returns_a_typed_timeout(agent, tmp_path):
    spec = tmp_path / "s.md"
    spec.write_text(SPEC, encoding="utf-8")
    result = agent.perform_task({"mode": "analyze", "files": [str(spec)], "timeout_seconds": 0.0001, "use_cache": False, "write_checkpoints": False})
    assert result["status"] == "error" and result["error"]["code"] == "READER_TIMEOUT"
    assert agent.cancel("not-a-run") is False


def test_cancel_stops_a_running_analysis(agent, tmp_path):
    import threading
    import time
    big = tmp_path / "big.txt"
    big.write_text("\n".join(f"The unit {i} shall weigh at most {i} kg and at least {i + 1} kg." for i in range(60000)), encoding="utf-8")
    outcome = {}
    run_id = "cancel-test-run"

    def run():
        outcome["result"] = agent.perform_task({"mode": "analyze", "files": [str(big)], "run_id": run_id, "use_cache": False, "write_checkpoints": False})

    worker = threading.Thread(target=run)
    worker.start()
    deadline = time.monotonic() + 30
    while not agent.cancel(run_id) and time.monotonic() < deadline:
        time.sleep(0.01)
    worker.join(60)
    assert not worker.is_alive()
    result = outcome["result"]
    assert result["status"] == "error" and result["error"]["code"] in {"READER_CANCELLED", "READER_TIMEOUT"}


# ----------------------------------------------------------------------------- content-keyed parse cache
def test_cache_key_follows_content_not_timestamps(tmp_path):
    path = tmp_path / "f.txt"
    path.write_text("alpha beta", encoding="utf-8")
    stamp = path.stat()
    first = parse_cache_key(path)
    path.write_text("omega psi", encoding="utf-8")                      # same size, different content
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))            # ... and the old timestamp restored
    assert parse_cache_key(path) != first
    path.write_text("alpha beta", encoding="utf-8")
    os.utime(path, (stamp.st_atime + 500, stamp.st_mtime + 500))         # touched, content unchanged
    assert parse_cache_key(path) == first


def test_agent_parse_cache_does_not_serve_stale_text(agent, tmp_path):
    path = tmp_path / "doc.txt"
    path.write_text("first version text", encoding="utf-8")
    stamp = path.stat()
    one = agent.perform_task({"mode": "parse", "files": [str(path)], "include_content": True, "include_documents": True, "write_checkpoints": False})
    path.write_text("other version text", encoding="utf-8")
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    two = agent.perform_task({"mode": "parse", "files": [str(path)], "include_content": True, "include_documents": True, "write_checkpoints": False})
    assert "first version" in str(one["payload"]) and "other version" in str(two["payload"]) and "first version" not in str(two["payload"])


def test_candidate_budget_stops_collection_and_says_so(tmp_path):
    lines = ["# Spec", ""]
    for i in range(60):
        lines.append(f"The unit {i} shall deliver exactly {5 + i % 7} L/min at nominal load.")
    path = tmp_path / "many.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    engine = StructureEngine()
    engine.max_candidates = 25
    result = engine.analyze_many([ParserEngine().parse(str(path))])
    assert "contradiction_candidates_capped_at_25" in result["limits"]
    assert len(result["documents"][0]["contradiction_candidates"]) <= 25
    full = StructureEngine().analyze_many([ParserEngine().parse(str(path))])
    assert not any(item.startswith("contradiction_candidates_capped") for item in full["limits"]) or len(full["documents"][0]["contradiction_candidates"]) >= 25


def test_pair_check_budget_is_reported():
    engine = StructureEngine()
    engine.max_pair_checks = 5
    docs = [{"content": "\n".join(f"The valve {i} shall close within {i + 1} s on every cycle." for i in range(20)),
             "metadata": {"path": "mem.txt"}}]
    result = engine.analyze_many(docs)
    assert any(item.startswith("pair_check_budget_exhausted_at_5") for item in result["limits"])
