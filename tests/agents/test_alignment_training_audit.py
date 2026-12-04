"""Training reproducibility tests use synthetic fixtures, never quality evidence."""
from __future__ import annotations

import hashlib
import json

import pytest

torch = pytest.importorskip("torch")

from src.agents.alignment.learned_models import AlignmentModelBundle, RepresentationEncoder, ValueAlignmentScorer
from src.agents.alignment.train_models import grouped_splits, read_reviewed_pairs, train
from src.tuning.tuning_artifacts import staged_artifact_directory
from src.tuning.utils.tuning_helpers import reproducible_torch_cpu


def fixture_data(tmp_path):
    rows = [{"group_id": f"g-{i}", "source_id": f"fixture-{i}-{label}",
        "value_text": f"value {i}: consent privacy", "action_text": f"action {i}: {label} consent",
        "label": label} for i in range(12) for label in (0, 1)]
    data = tmp_path / "data.jsonl"
    data.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"license": "test only", "annotation_guidelines": "synthetic control-flow fixtures",
                                   "source_description": "not representative or independently reviewed"}), encoding="utf-8")
    return data, metadata, rows


@pytest.mark.parametrize("kind", ["duplicate", "conflict", "cross_source"])
def test_training_rejects_duplicate_or_leaking_provenance(tmp_path, kind):
    data, _, rows = fixture_data(tmp_path)
    if kind == "duplicate":
        rows.append(dict(rows[0]))
    elif kind == "conflict":
        rows.append({**rows[0], "label": 1})
    else:
        rows[2]["source_id"] = rows[0]["source_id"]
    data.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    with pytest.raises(ValueError):
        read_reviewed_pairs(data)


def test_group_splits_are_disjoint_and_independent_of_row_order(tmp_path):
    _, _, rows = fixture_data(tmp_path)
    first = grouped_splits(rows, 42)
    second = grouped_splits(list(reversed(rows)), 42)
    assert first == second
    groups = [{row["group_id"] for row in part} for part in first]
    assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]


def test_reproducibility_context_restores_settings_on_failure():
    previous_rng = torch.random.get_rng_state().clone()
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    with pytest.raises(RuntimeError, match="intentional"):
        with reproducible_torch_cpu(9):
            torch.randn(4)
            assert torch.get_num_threads() == 1
            assert torch.are_deterministic_algorithms_enabled()
            raise RuntimeError("intentional failure")
    assert torch.equal(previous_rng, torch.random.get_rng_state())
    assert torch.get_num_threads() == threads
    assert torch.are_deterministic_algorithms_enabled() == deterministic


def test_failed_artifact_run_does_not_publish_partial_output(tmp_path):
    target = tmp_path / "model"
    with pytest.raises(RuntimeError, match="intentional"):
        with staged_artifact_directory(target) as staged:
            (staged / "partial").write_text("unpublished", encoding="utf-8")
            raise RuntimeError("intentional failure")
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []
    target.mkdir()
    with pytest.raises(FileExistsError):
        with staged_artifact_directory(target):
            pytest.fail("Existing bundle must not be overwritten")


def test_repeated_actual_fits_have_identical_weights_and_manifest(tmp_path):
    data, metadata, _ = fixture_data(tmp_path)
    outputs = [tmp_path / "run-a", tmp_path / "run-b"]
    before_rng = torch.random.get_rng_state().clone()
    for output in outputs:
        train(data=data, metadata=metadata, out=output, seed=12,
              encoder_epochs=1, scorer_epochs=2, batch_size=8)
    assert torch.equal(before_rng, torch.random.get_rng_state())
    assert (outputs[0] / "manifest.json").read_bytes() == (outputs[1] / "manifest.json").read_bytes()
    manifest = json.loads((outputs[0] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["approved"] is False
    assert manifest["environment"]["deterministic_algorithms"] is True
    for filename, digest in manifest["artifacts"].items():
        assert hashlib.sha256((outputs[0] / filename).read_bytes()).hexdigest() == digest
        a = torch.load(outputs[0] / filename, weights_only=True)
        b = torch.load(outputs[1] / filename, weights_only=True)
        assert a.keys() == b.keys()
        assert all(torch.equal(a[key], b[key]) for key in a)


def test_optimized_bundle_matches_original_formula_and_reuses_embeddings(tmp_path):
    with reproducible_torch_cpu(13):
        encoder = RepresentationEncoder().eval()
        scorer = ValueAlignmentScorer(encoder).eval()
        bundle = AlignmentModelBundle(encoder, scorer, {"approved": False}, artifact_dir=tmp_path)
        value, action = "respect user consent", "ask before sharing"
        with torch.inference_mode():
            expected = float(scorer([value], [action]).item())
        calls = []
        hook = encoder.register_forward_hook(lambda *_: calls.append(1))
        first = bundle.score(value_text=value, action_text=action)
        hook.remove()
        assert len(calls) == 2
        assert first["score"] == expected
        assert bundle.score(value_text=value, action_text=action) == first
