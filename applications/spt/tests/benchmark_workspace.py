"""Exercise the actual local server and Chrome client with session and snap timings.

python -X utf8 -m applications.spt.tests.benchmark_workspace
"""
import gc
import statistics
import subprocess
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from applications.spt.server import Studio
from applications.spt.tests.browser import serve
from src.utils.spt import SPTDocument


def fixture():
    doc = SPTDocument.new("Layout lab")
    first = doc.query_slides()[0]["id"]
    for x, y in ((100, 100), (350, 240), (600, 240)):
        doc.add_shape(first, {"x": x, "y": y, "width": 100, "height": 75})
    doc.add_slide("Second")
    return doc


def memory():
    sample = Path(__file__).parents[1] / "examples" / "morph-studio.spt"
    doc = SPTDocument.open(sample).duplicate()
    sequence = doc.copy([slide["id"] for slide in doc.query_slides(limit=None)])
    for _ in range(5):
        doc.paste(sequence)
    # Materialize each archive separately so the measurement includes independent asset loads.
    archives = [doc.duplicate(f"Deck {i}").dumps() for i in range(1, 13)]
    print("Contents of each benchmark presentation", doc.inspect(), flush=True)
    with TemporaryDirectory() as root:
        tracemalloc.start()
        app = Studio(SPTDocument.from_bytes(archives[0]), data_dir=root)
        for raw in archives[1:]:
            app.create(SPTDocument.from_bytes(raw))
        gc.collect()
        used, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        times = []
        order = list(app.sessions)
        for i in range(240):
            start = perf_counter_ns()
            app.update_layout({"generation": app.active, "active": order[i % 12]})
            times.append((perf_counter_ns() - start) / 1e6)
        print("12 morph decks, traced Python allocations (MiB)", round(used / 2**20, 2),
              "peak", round(peak / 2**20, 2), "240 registry switches (ms) median",
              round(statistics.median(times), 4), "p95", round(sorted(times)[227], 4), flush=True)


def run():
    memory()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("Map", "Model"):
            (root / f"{name}.spt").write_bytes(fixture().duplicate(name).dumps())
        script = Path(__file__).with_name("workspace.cjs")
        with serve(root, fixture()) as url:
            subprocess.run(["node", str(script), url, str(root)], check=True, timeout=160)
        with serve(root) as url:
            subprocess.run(["node", str(script), url, str(root), "restart"], check=True, timeout=60)


if __name__ == "__main__":
    run()
