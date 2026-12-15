"""Run with python -m applications.spt.tests.benchmark_morph from the paired checkout."""

from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

from src.utils.spt import SPTDocument


def main():
    path = Path(__file__).parents[1] / "examples" / "morph-studio.spt"
    doc = SPTDocument.open(path)
    first, second, third, fourth = [s["id"] for s in doc.query_slides()]
    click = [{"kind": "click", "time": 0}]

    def animation(slide, u):
        return doc.compile_slide(slide, time_seconds=u * 1.6, event_history=click)

    for label, sample, count in (
        ("Block to circle", lambda u: animation(first, u), 1),
        ("O to circle", lambda u: animation(second, u), 1),
        ("Three pairs across slides", lambda u: doc.compile_transition(third, fourth, u), 3),
    ):

        def measure(u):
            start = perf_counter()
            scene = sample(u)
            ms = (perf_counter() - start) * 1000
            assert sum(bool(c.get("morph", {}).get("d")) for c in scene["commands"]) == count
            return ms

        cold = measure(0.5)
        times = [measure((i % 119 + 1) / 120) for i in range(357)]
        print(
            f"{label} | first {cold:.2f} ms | median {median(times):.2f} ms | p95 {quantiles(times,n=20)[18]:.2f} ms"
        )


if __name__ == "__main__":
    main()
