"""Measure native SLDC Communication operations in a fresh temporary service."""
import argparse
import json
import math
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import cryptography

from src.communication.communication_storage import CommunicationJournal
from src.communication.communication_types import new_message


def benchmark(count):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / 'service'
        pin = CommunicationJournal.initialize(root)
        journal = CommunicationJournal(root, pin)
        password = 'temporary-benchmark-passphrase'
        journal.add_user('reader', password, {key: ['*'] for key in
                                              ('agents', 'sessions', 'kinds', 'classifications')})
        samples = {}
        record_ids = []
        cpu_start = time.process_time()
        def measure(name, operation):
            start = time.perf_counter_ns()
            operation()
            samples.setdefault(name, []).append((time.perf_counter_ns() - start) / 1e6)

        for _ in range(count):
            record = new_message('producer', 'consumer', 'event', {'sample': 'x' * 256},
                                 session_id='benchmark')
            measure('append', lambda: journal.append(record))
            record_ids.append(record['id'])
        for _ in range(count):
            measure('view_10', lambda: journal.view('reader', password, limit=10))
        for record_id in record_ids:
            def read_exact():
                result = journal.view('reader', password, record_id=record_id)
                if [row['id'] for row in result['records']] != [record_id]:
                    raise RuntimeError('Exact lookup failed reconciliation')
            measure('view_id', read_exact)
        measure('rotate', journal.rotate_keys)
        measure('reopen_state', lambda: CommunicationJournal(root, pin).status())
        latency = {}
        for name, timings in samples.items():
            ordered = sorted(timings)
            latency[name] = {f'p{q}': ordered[math.ceil(q * len(ordered) / 100) - 1]
                             for q in (50, 95, 99)}
        return {'cpu_seconds': time.process_time() - cpu_start, 'latency_ms': latency, 'python': sys.version.split()[0], 'cryptography': cryptography.__version__,
                'platform': platform.platform(), 'cpu_count': os.cpu_count(),
                'records': count, 'bytes_on_disk_logical': sum(
                    path.stat().st_size for path in root.rglob('*') if path.is_file()),
                'median_ms': {name: statistics.median(times) for name, times in samples.items()},
                'samples_ms': samples}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--records', type=int, default=25)
    args = parser.parse_args()
    if args.records < 1:
        parser.error('--records must be positive')
    print(json.dumps(benchmark(args.records), indent=2))
