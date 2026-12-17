"""Draft journal timing: how long an acknowledged write takes (it is on disk when it returns) and what a bounded journal costs.

Run from the repository root:  PYTHONPATH=. python applications/spt/tests/benchmark_drafts.py
"""
import statistics
import tempfile
import time
from pathlib import Path

from applications.spt.workspace import DRAFT_BYTES, DRAFT_PER_SESSION, Workspace
from applications.tools.errors import BadRequest


def main():
    with tempfile.TemporaryDirectory() as data:
        store = Workspace(Path(data))
        body = {"slide": "s", "ops": [{"op": "set_text", "element_id": "e", "text": "x" * 2000}], "summary": "Typing", "preview": {"text": "x" * 200}}
        times = []
        for seq in range(1, 301):
            started = time.perf_counter()
            answer = store.draft_put("session-1", "doc-1", 3, "text", "text:e", seq, body)
            times.append((time.perf_counter() - started) * 1000)
            assert answer["accepted"]
        times.sort()
        print(f"300 acknowledged writes of a 2 KB text draft (ms): median {statistics.median(times):.2f}  p95 {times[int(len(times) * .95)]:.2f}  max {times[-1]:.2f}")
        started = time.perf_counter()
        rows = store.drafts()
        print(f"read and verify {len(rows)} stored draft(s): {(time.perf_counter() - started) * 1000:.2f} ms; newest kept only: {len(rows) == 1}")
        refused = 0
        for n in range(1, 301):
            try:
                store.draft_put("session-2", "doc-2", 1, "fields", f"fields:{n}", 1, body)
            except BadRequest:
                refused += 1
        print(f"300 different targets in one presentation: {len(store.drafts('session-2'))} kept, {refused} refused (per-presentation limit {DRAFT_PER_SESSION}); one draft is capped at {DRAFT_BYTES // 1024} KB")


if __name__ == "__main__":
    main()
