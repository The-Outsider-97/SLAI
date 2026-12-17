"""Time and memory of keyframe authoring on a busy slide: one group gesture, scene compilation, frame transport, peak memory.

python -X utf8 -m applications.spt.tests.benchmark_keys
"""
import statistics
import tracemalloc
import uuid
from time import perf_counter_ns

from applications.spt import share
from src.utils.spt import SPTDocument

OBJECTS, KEYS = 40, 12


def build():
    doc = SPTDocument.new("Key benchmark")
    slide = doc.query_slides()[0]["id"]
    tracks = []
    for n in range(OBJECTS):
        element = doc.add_shape(slide, {"x": 20 + n * 15, "y": 40 + n * 8, "width": 40, "height": 30})
        tracks.append({"id": str(uuid.uuid4()), "target_id": element, "property": "x", "effect": "keyframe", "order": n, "easing": "linear",
                       "duration": 6.0, "delay": 0.0, "trigger": "absolute",
                       "keyframes": [{"offset": i / (KEYS - 1), "value": 20.0 + n * 15 + 30 * (i % 3)} for i in range(KEYS)]})
    doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": tracks}])
    return doc, slide


def ms(fn, runs=15):
    out = []
    for _ in range(runs):
        t = perf_counter_ns(); fn(); out.append((perf_counter_ns() - t) / 1e6)
    return statistics.median(out), max(out)


def main():
    tracemalloc.start()
    doc, slide = build()
    timeline = doc.slide_details(slide, include_elements=False)["timeline"]
    everything = [{"track_id": t["id"], "key_id": f"#{i}"} for t in timeline["tracks"] for i in range(1, KEYS - 1)]
    print(f"{OBJECTS} tracks x {KEYS} keys, a gesture moves {len(everything)} keys at once")
    # the first gesture gives legacy keys their identities; later ones address them by id, as the editor does
    doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "move", "delta": 0.001, "keys": everything}])
    ids = [{"track_id": t["id"], "key_id": k["id"]} for t in doc.slide_details(slide, include_elements=False)["timeline"]["tracks"] for k in t["keyframes"][1:-1]]
    interaction = ms(lambda: doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "move", "delta": 0.0005, "keys": ids}]))
    compile_ = ms(lambda: doc.compile_slide(slide, time_seconds=2.5))
    transport = ms(lambda: share._segments(doc, slide, doc.slide_details(slide, include_elements=False)["timeline"]), runs=3)
    current, peak = tracemalloc.get_traced_memory()
    print(f"interaction  (one group edit incl. validation and undo record): median {interaction[0]:.1f} ms, worst {interaction[1]:.1f} ms")
    print(f"scene compilation (one frame, {OBJECTS} animated objects):        median {compile_[0]:.1f} ms, worst {compile_[1]:.1f} ms")
    print(f"frame transport  (all offline samples for the slide):            median {transport[0]:.0f} ms, worst {transport[1]:.0f} ms")
    print(f"memory: {current / 1e6:.1f} MB retained, {peak / 1e6:.1f} MB peak (Python allocations)")


if __name__ == "__main__":
    main()
