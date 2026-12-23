"""Agent-level reader behaviour (v2.6 checklist: parse and convert integrity, recovery
disclosure, durable job resume, malicious file handling, format fidelity).

The engines have their own hardening suites; these tests check what a caller gets back from
``perform_task``: that a format is identified, that a mislabelled or damaged file is reported
rather than accepted, that a hostile archive cannot write outside its target, and that a
durable job is resumable.
"""

from __future__ import annotations

import json
import uuid
import zipfile

import pytest


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    directory = tmp_path_factory.mktemp("reader_inputs")
    (directory / "t.csv").write_text("name,qty,price\napple,3,1.50\nbanana,12,0.25\n", encoding="utf-8")
    (directory / "t.json").write_text(
        json.dumps({"items": [{"id": 1, "label": "alpha"}, {"id": 2, "label": "beta"}], "total": 2}),
        encoding="utf-8",
    )
    (directory / "t.md").write_text("# Title\n\nSome **markdown** text.\n", encoding="utf-8")
    (directory / "t.txt").write_text("line one\nline two\n", encoding="utf-8")
    (directory / "broken.json").write_text('{"items":[{"id":1,', encoding="utf-8")
    # A JSON document named .csv: the extension says one thing, the structure another.
    (directory / "lying.csv").write_text(
        json.dumps({"items": [{"id": 1, "label": "alpha"}, {"id": 2, "label": "beta"}], "total": 2}, indent=2),
        encoding="utf-8",
    )
    with zipfile.ZipFile(directory / "t.zip", "w") as archive:
        archive.writestr("inner.txt", "packed content here")
    with zipfile.ZipFile(directory / "traversal.zip", "w") as archive:
        archive.writestr("../../../etc/evil.txt", "pwned")
        archive.writestr("ok.txt", "fine")
    with zipfile.ZipFile(directory / "bomb.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("big.txt", "A" * 20_000_000)
    return directory


@pytest.fixture(scope="module")
def agent():
    from src.agents.agent_factory import AgentFactory

    # Reader's journal, caches and checkpoints are configured under tmp/reader; that path is
    # runtime state and is ignored by Git, so a test run leaves the working tree clean.
    created = AgentFactory().create("reader")
    try:
        yield created
    finally:
        created.shutdown()


def run(agent, operation, **payload):
    return agent.perform_task({"operation": operation, **payload})


def first_result(response):
    return response["payload"]["results"][0]["payload"]


@pytest.mark.parametrize(
    "filename, format_id, mime",
    [
        ("t.csv", "csv", "text/csv"),
        ("t.json", "json", "application/json"),
        ("t.md", "md", "text/markdown"),
        ("t.txt", "txt", "text/plain"),
        ("t.zip", "zip", "application/zip"),
    ],
)
def test_each_format_is_identified(agent, files, filename, format_id, mime) -> None:
    detected = first_result(run(agent, "detect", path=str(files / filename)))

    assert detected["format_id"] == format_id
    assert detected["mime"] == mime
    assert detected["confidence"] > 0.5


def test_an_archive_is_identified_by_its_content_not_its_name(agent, files) -> None:
    detected = first_result(run(agent, "detect", path=str(files / "t.zip")))

    assert detected["detected_by"] != "extension"
    assert detected["confidence"] >= 0.9
    assert detected["members"] == ["inner.txt"]


def test_a_file_whose_content_contradicts_its_extension_is_caught_by_deep_validation(agent, files) -> None:
    """Cheap detection trusts the extension for text formats and says so; the structural check
    is what notices that the bytes are not a CSV."""
    shallow = first_result(run(agent, "detect", path=str(files / "lying.csv")))
    deep = first_result(run(agent, "validate", path=str(files / "lying.csv"), deep=True))
    genuine = first_result(run(agent, "validate", path=str(files / "t.csv"), deep=True))

    assert shallow["detected_by"] == "text+extension"
    assert deep["integrity_status"] == "degraded"
    assert ("csv_consistent_columns", False) in [(check["name"], check["ok"]) for check in deep["checks"]]
    assert genuine["integrity_status"] == "ok"


def test_a_damaged_document_fails_validation_rather_than_parsing_silently(agent, files) -> None:
    result = first_result(run(agent, "validate", path=str(files / "broken.json"), deep=True))

    assert result["valid"] is False
    assert result["integrity_status"] == "failed"
    assert ("json_well_formed", False) in [(check["name"], check["ok"]) for check in result["checks"]]


def test_an_expansion_bomb_is_refused_before_it_is_written(agent, files, tmp_path) -> None:
    validated = first_result(run(agent, "validate", path=str(files / "bomb.zip"), deep=True))
    limits = next(check for check in validated["checks"] if check["name"] == "expansion_limits")

    assert validated["valid"] is False
    assert limits["ok"] is False
    assert limits["detail"]["ratio"] > limits["detail"]["max_ratio"]

    target = tmp_path / "bomb_out"
    response = run(agent, "decompress", path=str(files / "bomb.zip"), output_dir=str(target))
    assert response["status"] == "error"
    assert not any(target.rglob("big.txt")) if target.exists() else True


def test_an_archive_member_cannot_escape_the_output_directory(agent, files, tmp_path) -> None:
    target = tmp_path / "traversal_out"
    response = run(agent, "decompress", path=str(files / "traversal.zip"), output_dir=str(target))

    payload = first_result(response)
    assert [item["path"] for item in payload["files"]] == ["ok.txt"]
    assert payload["skipped"][0]["member"].endswith("evil.txt")
    assert payload["skipped"][0]["reason"] == "unsafe_path"
    written = {path.name for path in target.rglob("*") if path.is_file()}
    assert written == {"ok.txt"}
    assert not (tmp_path / "etc").exists()


def test_parsing_reports_how_many_documents_succeeded(agent, files) -> None:
    response = run(agent, "parse", paths=[str(files / "t.csv"), str(files / "t.json")])

    assert response["status"] == "ok"
    assert response["payload"]["parsed"]["success_count"] == 2
    assert response["payload"]["parsed"]["failed_count"] == 0
    assert response["metadata"]["documents_processed"] == 2


def test_analysis_records_the_digest_of_what_it_read(agent, files) -> None:
    response = run(agent, "analyze", path=str(files / "t.csv"))

    source = response["payload"]["analysis"][0]["source"]
    assert source["path"] == str(files / "t.csv")
    assert len(source["raw_sha256"]) == 64


def test_durable_is_refused_for_a_mode_that_produces_no_artifacts(agent, files) -> None:
    response = run(agent, "parse", path=str(files / "t.csv"), durable=True, job_id="parse-job")

    assert "durable_ignored_for_mode" in response["warnings"]


def test_a_durable_conversion_can_be_resumed_and_is_not_repeated(agent, files, tmp_path) -> None:
    target = tmp_path / "converted"
    paths = [str(files / "t.csv"), str(files / "t.json")]
    # The journal outlives the process, so a fixed id would find the previous run's finished job.
    job_id = f"release-convert-{uuid.uuid4().hex}"

    first = run(agent, "convert", paths=paths, output_dir=str(target), output_format="txt",
                durable=True, job_id=job_id)
    listed = first_result(run(agent, "jobs"))
    again = run(agent, "convert", paths=paths, output_dir=str(target), output_format="txt",
                durable=True, job_id=job_id)
    resumed = run(agent, "resume", job_id=job_id)

    assert first["status"] == "ok"
    assert len(first["payload"]["artifacts"]) == 2
    job = next(item for item in listed["jobs"] if item["job_id"] == job_id)
    assert job["status"] == "completed"
    assert job["counts"]["done"] == 2
    assert job["counts"]["failed"] == 0
    assert "job_already_completed" in again["warnings"]
    assert resumed["metadata"]["reused_job"] is True
    assert len([path for path in target.iterdir() if path.is_file()]) == 2


def test_the_agent_releases_what_it_holds_when_it_is_shut_down(files) -> None:
    """ReaderAgent had no shutdown at all, so cancellation flags, deadlines and the durable job
    journal were released only by dropping the reference."""
    from src.agents.agent_factory import AgentFactory
    from src.agents.runtime_contracts import RuntimeLifecycle

    created = AgentFactory().create("reader")
    run(created, "parse", path=str(files / "t.csv"))

    created.shutdown()

    assert created._runtime_status.lifecycle is RuntimeLifecycle.STOPPED
    assert created._cancel_events == {}
    created.shutdown()
    assert created._runtime_status.lifecycle is RuntimeLifecycle.STOPPED


def test_capabilities_describe_the_modes_that_exist(agent) -> None:
    response = run(agent, "capabilities")

    modes = set(response["payload"]["modes"])
    assert {"parse", "convert", "merge", "detect", "validate", "resume", "jobs"} <= modes
    assert response["payload"]["jobs"]["task_flags"] == ["durable", "job_id"]


def test_a_missing_file_is_reported_not_invented(agent, tmp_path) -> None:
    response = run(agent, "parse", path=str(tmp_path / "no_such_file.csv"))

    assert response["status"] in {"error", "partial"}
    if response["status"] == "partial":
        assert response["payload"]["parsed"]["failed_count"] >= 1
