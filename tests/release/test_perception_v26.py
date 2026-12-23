"""Perception: an answer says which weights made it, whether the input held anything, and never mixes up batch items."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.agents.agent_factory import AgentFactory
from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.perception.perception_contracts import Modality, ModalityRepresentation
from src.agents.perception.perception_fusion import PerceptionFusion


@pytest.fixture(scope="module")
def agent():
    factory = AgentFactory()
    yield factory.create("perception")
    factory.shutdown()


def see(agent, modality, data, **options):
    return agent.perform_task({"task_type": "inference", "modality": modality, "input_data": data, **options})


def picture(count=1, side=64, seed=0):
    return torch.rand(count, 3, side, side, generator=torch.Generator().manual_seed(seed))


def test_random_weights_are_never_presented_as_knowledge(agent):
    for modality, data in (("text", "a cat"), ("vision", picture()), ("audio", torch.rand(1, 8000) - 0.5),
                           ("multimodal", {"text": "a cat", "vision": picture()})):
        answer = see(agent, modality, data)
        assert answer["weights_source"] == "untrained_initialization" and answer["model_validation"] == "not_established_by_inference"
        assert answer["input_quality"] == [] and torch.isfinite(answer["output"]).all()


@pytest.mark.parametrize("modality, data, note", [
    ("text", "   ", "text 0: empty"), ("text", ["fine", ""], "text 1: empty"),
    ("vision", torch.zeros(1, 3, 64, 64), "single colour"), ("vision", torch.rand(1, 3, 8, 64), "only 64 by 8 pixels"),
    ("audio", torch.zeros(1, 8000), "silent"), ("audio", (torch.rand(1, 8000) * 8 - 4).clamp(-1, 1), "clipped"),
])
def test_inputs_with_nothing_in_them_are_noted(agent, modality, data, note):
    assert any(note in item for item in see(agent, modality, data)["input_quality"])


@pytest.mark.parametrize("modality, data", [
    ("vision", picture() * float("nan")), ("vision", picture() + float("inf")), ("vision", torch.rand(1, 4, 64, 64)),
    ("audio", torch.rand(1, 0)), ("audio", torch.full((1, 800), float("nan"))), ("text", [None]), ("text", ["a", 5]), ("smell", "x"),
    ("multimodal", {}), ("multimodal", {"text": ["a", "b"], "vision": picture(1)}),
])
def test_unusable_inputs_are_refused_by_name(agent, modality, data):
    with pytest.raises(Exception) as caught:
        see(agent, modality, data)
    assert "erception" in type(caught.value).__name__ or "Modality" in type(caught.value).__name__


def test_inputs_from_different_moments_are_not_silently_combined(agent):
    def fuse(times, **options):
        return see(agent, "multimodal", {"text": "a cat", "vision": picture(), "timestamps": times}, **options)
    assert fuse({"text": 10.0, "vision": 10.25})["timing"]["skew_seconds"] == 0.25
    assert fuse({"text": 10.0, "vision": 10.25}, max_skew_seconds=0.5)["timing"]["checked_against"] == 0.5
    with pytest.raises(Exception, match="too far apart"):
        fuse({"text": 10.0, "vision": 12.0}, max_skew_seconds=0.5)
    for times in ({"text": 1.0}, {"text": 1.0, "vision": float("nan")}, [1, 2]):
        with pytest.raises(Exception, match="time"):
            fuse(times)
    with pytest.raises(Exception, match="timestamps"):
        see(agent, "multimodal", {"text": "a cat"}, max_skew_seconds=0.5)


def test_each_batch_item_is_seen_on_its_own(agent):
    images, texts = picture(3), ["a cat", "a much longer sentence about something else", "dogs"]
    together, words = see(agent, "vision", images)["output"], see(agent, "text", texts)["output"]
    for index in range(3):
        assert torch.allclose(together[index], see(agent, "vision", images[index:index + 1])["output"][0], atol=1e-4)
        assert torch.allclose(words[index], see(agent, "text", texts[index])["output"][0], atol=1e-4)


def test_fusion_uses_what_is_present_and_nothing_else():
    torch.manual_seed(0)
    fusion = PerceptionFusion(output_dim=8, fusion_method="mean", use_attention=False, dropout=0.0).eval()
    vectors = {modality: torch.randn(2, 8) for modality in (Modality.TEXT, Modality.AUDIO)}
    with torch.inference_mode():
        fused = fusion({modality: ModalityRepresentation(modality=modality, pooled=value) for modality, value in vectors.items()})
        slots = [fusion.project_norms[key.value](fusion.projectors[key.value](value)) for key, value in vectors.items()]
        assert torch.allclose(fused.pooled, fusion.output_norm(sum(slots) / 2), atol=1e-6)
    assert fused.presence_mask.tolist() == [[modality in vectors for modality in fused.modalities]] * 2


def test_two_trainings_never_run_at_once(agent):
    assert agent._acquire_training_lock() is True
    try:
        assert agent._acquire_training_lock() is False
        memory = SharedMemory()
        limit = memory.max_memory
        memory.max_memory = 50_000
        for number in range(50):
            memory.set(f"filler-{number}", "x" * 5000)
        memory.max_memory = limit
        assert agent._acquire_training_lock() is False, "a full memory released the training lock"
    finally:
        agent._release_training_lock()
        for number in range(50):
            memory.delete(f"filler-{number}")
    assert agent._acquire_training_lock() is True
    agent._release_training_lock()
