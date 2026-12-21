"""Run from either checkout with PYTHONPATH=. for comparable local timings."""
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from timeit import repeat

from checkpointing.checkpoint_manager import CheckpointManager
from src.agents.alignment.assessment import AlignmentTrajectoryTracker


def median_ms(operation, iterations):
    samples = repeat(operation, number=iterations, repeat=7)
    return 1000 * median(samples) / iterations


def main():
    scores = {"constraint": 1, "task_objective": 0.8, "user_intent": 0.9}
    for size in (120, 100_000):
        tracker = AlignmentTrajectoryTracker(history_limit=size, window=8, drift_threshold=0.15)
        tracker.import_state({"history": [{"scores": scores}] * size})
        print(f"Drift, {size} rows: {median_ms(tracker.detect, 200):.4f} ms")

    rows = [{"assessment_id": str(index), "scores": scores} for index in range(2000)]
    with TemporaryDirectory() as directory, CheckpointManager(Path(directory)) as manager:
        manager.save_components({"agent_state": {"history": rows}}, version="bench",
                                codec_ids={"agent_state": "agent-state"})

        def verified_load():
            return manager.load_components("bench", verify_integrity=True)

        print(f"Verified load, 2000 rows: {median_ms(verified_load, 4):.4f} ms")


if __name__ == "__main__":
    main()
