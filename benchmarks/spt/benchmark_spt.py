"""Reproducible lightweight SPT load/save/evaluation benchmark.

This measures the headless core, not GUI/GPU playback or production quality.
Run from the repository root with ``python benchmarks/spt/benchmark_spt.py``.
"""
from __future__ import annotations

import json
import platform
import statistics
import sys
import time
import tracemalloc

from src.utils.presentation_formats.spt_elements import new_element, text_payload
from src.utils.presentation_formats.utils.spt_helpers import new_id
from src.utils.spt import SPTDocument


def timed(call, repeats=7):
    values = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter(); result = call(); values.append((time.perf_counter() - started) * 1000)
    ordered = sorted(values)
    return result, {"p50_ms": statistics.median(values), "p95_ms": ordered[max(0, round(.95 * len(ordered)) - 1)]}


def build(count):
    deck = SPTDocument.new(f"SPT benchmark {count}")
    first = deck.query_slides()[0]["id"]
    operations = [{"op": "add_element", "slide_id": first, "element": new_element("text",
        {"x": 40, "y": 40, "width": 600, "height": 80}, payload=text_payload("Slide 1"), role="paragraph")}]
    for index in range(1, count):
        slide = new_id()
        operations.extend([
            {"op": "add_slide", "slide_id": slide, "title": f"Slide {index + 1}"},
            {"op": "add_element", "slide_id": slide, "element": new_element("text",
                {"x": 40, "y": 40, "width": 600, "height": 80},
                payload=text_payload(f"Evidence item {index + 1}"), role="paragraph")},
            {"op": "add_element", "slide_id": slide, "element": new_element("shape",
                {"x": 40, "y": 150, "width": 300, "height": 180}, payload={"shape": "rectangle"},
                style={"fill": "#2563eb"}, role="decorative")},
        ])
    deck.apply(operations)
    return deck


def measure(count):
    tracemalloc.start()
    deck, build_time = timed(lambda: build(count), repeats=1)
    raw, save_time = timed(deck.dumps)
    _, load_time = timed(lambda: SPTDocument.from_bytes(raw, mode="read"))
    slide = deck.query_slides(limit=count)[-1]["id"]
    _, evaluate_time = timed(lambda: deck.compile_slide(slide, time_seconds=.5), repeats=100)
    _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    return {"slides": count, "objects": deck.inspect()["objects"], "size_bytes": len(raw),
            "peak_tracemalloc_bytes": peak, "build": build_time, "save": save_time,
            "load": load_time, "evaluate": evaluate_time}


if __name__ == "__main__":
    result = {"python": sys.version.split()[0], "platform": platform.platform(),
              "workloads": [measure(n) for n in (10, 50, 200)]}
    print(json.dumps(result, indent=2, sort_keys=True))
