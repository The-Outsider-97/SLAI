"""Run from the SLAI root with python -m applications.spt.tests.benchmark."""
from statistics import median
from time import perf_counter
from pathlib import Path
from tempfile import TemporaryDirectory

from src.utils.spt import SPTDocument


def run():
    doc = SPTDocument.new("Scene benchmark")
    slide = doc.query_slides()[0]["id"]
    for i in range(60):
        target = doc.add_shape(slide, {"x": i * 5, "y": i, "width": 60, "height": 42})
        doc.apply([{"op": "set_motion_path", "element_id": target, "slide_id": slide,
                    "trigger": "absolute", "shape": "curve", "orient": "follow",
                    "points": [{"x": n * 40, "y": (-1)**n * 25, "duration": .5} for n in range(1, 7)]}])
    times = []
    for _ in range(3):
        start = perf_counter()
        for i in range(180):
            doc.compile_slide(slide, time_seconds=i / 60)
        times.append(round(1000 * (perf_counter() - start) / 180, 3))
    print("60 objects / 180 tracks / 180 timestamps, ms per scene", times, "median", median(times))


def authoring():
    from applications.spt.workspace import Workspace
    example = Path(__file__).parents[1]/"examples"/"authoring-motion.spt"
    doc = SPTDocument.open(example)
    slide = doc.query_slides()[1]["id"]
    samples = []
    for _ in range(3):
        start = perf_counter()
        for i in range(181):
            doc.compile_slide(slide, time_seconds=i/60)
        samples.append(round(1000*(perf_counter()-start)/181,3))
    print("Courtyard, 9 property tracks, ms per scene",samples,"median",median(samples))
    with TemporaryDirectory() as tmp:
        store = Workspace(tmp)
        start = perf_counter()
        for i in range(500):
            svg = f'<svg width="200" height="100"><rect width="200" height="100" fill="#{i:06x}"/></svg>'
            store.register(f"sample-{i}.svg",svg.encode())
        print("500 local SVG registrations, seconds",round(perf_counter()-start,3))
        samples = []
        for _ in range(10):
            start = perf_counter()
            assert len(store.entries()) == 500
            samples.append(round(1000*(perf_counter()-start),3))
        print("500 metadata rows, median ms per listing",median(samples))


if __name__ == "__main__":
    run()
    authoring()
