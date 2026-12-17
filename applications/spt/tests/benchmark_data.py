"""Time and memory of the Data objects at their limits: layout of every chart family, a 200 × 50 table, a 60-node diagram, edits and a full slide compile.

python -X utf8 -m applications.spt.tests.benchmark_data
"""
import statistics
import tracemalloc
import uuid
from time import perf_counter_ns

from src.utils.presentation_formats import spt_charts, spt_diagrams, spt_tables
from src.utils.spt import SPTDocument

FRAME = {"x": 20, "y": 20, "width": 900, "height": 500}


def ms(fn, runs=9):
    out = []
    for _ in range(runs):
        t = perf_counter_ns()
        fn()
        out.append((perf_counter_ns() - t) / 1e6)
    return statistics.median(out), max(out)


def big_chart(kind):
    cats = [f"Category {i}" for i in range(500)]
    if kind == "scatter":
        return {"chart_type": "scatter", "series": [{"name": f"S{s}", "points": [[i, (i * (s + 3)) % 97] for i in range(500)]} for s in range(12)]}
    series = [{"name": f"S{s}", "values": [(i * (s + 3)) % 97 + 1 for i in range(500)]} for s in range(12 if kind not in ("pie", "donut") else 1)]
    return {"chart_type": kind, "categories": cats if kind != "heatmap" else cats[:60], "series": series if kind != "heatmap" else [{"name": f"R{r}", "values": [(r * i) % 50 for i in range(60)]} for r in range(24)]}


def main():
    rows = []
    for kind in spt_charts.TYPES:
        payload = big_chart(kind)
        median, worst = ms(lambda: spt_charts.layout(payload, 900, 500))
        rows.append((f"chart {kind} (largest data it takes)", median, worst, len(spt_charts.layout(payload, 900, 500)["items"])))
    nodes = [{"id": f"n{i}", "text": f"Node {i}", **({"parent": f"n{(i - 1) // 3}"} if i else {})} for i in range(60)]
    for layout in spt_diagrams.LAYOUTS:
        payload = {"layout": layout, "nodes": [{k: v for k, v in n.items() if layout == "hierarchy" or k != "parent"} for n in nodes], "edges": []}
        median, worst = ms(lambda: spt_diagrams.layout(payload, 900, 500))
        rows.append((f"diagram {layout} (60 nodes)", median, worst, len(spt_diagrams.layout(payload, 900, 500)["items"])))
    table = {"rows": [[f"r{r}c{c}" for c in range(50)] for r in range(200)], "header_rows": 1, "style": "banded"}
    median, worst = ms(lambda: spt_tables.resolve(table, 900, 500))
    rows.append(("table resolve (200 x 50 = 10,000 cells)", median, worst, len(spt_tables.resolve(table, 900, 500)["cells"])))
    median, worst = ms(lambda: spt_tables.validate(table))
    rows.append(("table validate", median, worst, 0))

    doc = SPTDocument.new("Data benchmark")
    slide = doc.query_slides()[0]["id"]
    tracemalloc.start()
    ids = {}
    for kind in ("column", "line", "pie", "heatmap"):
        ids[kind] = str(uuid.uuid4())
        doc.apply([{"op": "insert_chart", "slide_id": slide, "element_id": ids[kind], "bounds": FRAME, "chart_type": kind, "grid": [[""] + [f"S{s}" for s in range(1 if kind == "pie" else 6)]] +
                    [[f"c{i}"] + [str((i * (s + 2)) % 40 + 1) for s in range(1 if kind == "pie" else 6)] for i in range(40)]}])
    tid = str(uuid.uuid4())
    doc.apply([{"op": "insert_table", "slide_id": slide, "element_id": tid, "bounds": FRAME, "rows": 100, "columns": 20}])
    median, worst = ms(lambda: doc.apply([{"op": "edit_table", "element_id": tid, "action": "set_cells", "at": [3, 3], "values": [["x"]]}]))
    rows.append(("one table cell edit (100 x 20, revision + validation)", median, worst, 0))
    median, worst = ms(lambda: doc.apply([{"op": "set_chart", "element_id": ids["column"], "title": f"T{uuid.uuid4().hex[:4]}"}]))
    rows.append(("one chart option edit (40 x 6, revision + validation)", median, worst, 0))
    median, worst = ms(lambda: doc.compile_slide(slide))
    rows.append(("compile a slide with 4 charts and a 100 x 20 table", median, worst, 0))
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"{'what':62s} {'median ms':>10s} {'worst ms':>10s} {'items':>7s}")
    for name, m, w, n in rows:
        print(f"{name:62s} {m:10.1f} {w:10.1f} {n or '':>7}")
    print(f"memory kept {current / 1e6:.1f} MB, peak {peak / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
