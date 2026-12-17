"""Already-open writer processes (any version) plus session search, export, cold start and verification (current).

Usage: PYTHONPATH=<checkout> python <this file>
"""
import json, os, statistics, sys, tempfile, time, multiprocessing
from pathlib import Path
from src.communication.communication_storage import CommunicationJournal
from src.communication.communication_types import new_message
PW = 'benchmark-reader-passphrase-01'
SCOPE = dict(agents=['*'], sessions=['*'], kinds=['*'], classifications=['*'])
def ms(fn):
    t = time.perf_counter(); fn(); return (time.perf_counter() - t) * 1000
def stats(v):
    v = sorted(v); return dict(n=len(v), median_ms=round(statistics.median(v), 3), p95_ms=round(v[int(.95 * (len(v) - 1))], 3), max_ms=round(v[-1], 1))
def rec(i): return new_message('sender', 'recipient', 'event', {'n': i, 'text': 'x' * 256}, session_id=f's{i % 10}', task_id=f't{i % 50}')
def writer(directory, pin, count, barrier, q):
    j = CommunicationJournal(Path(directory), pin)
    j.append(rec(0))               # warm up: open, load index, derive keys
    barrier.wait(600)
    t0 = time.time(); out = [ms(lambda: j.append(rec(i))) for i in range(count)]
    q.put((t0, time.time(), out))
def main():
    result = {}
    with tempfile.TemporaryDirectory(dir=os.path.expanduser('~')) as tmp:
        root = Path(tmp) / 'svc'
        pin = CommunicationJournal.initialize(root)
        j = CommunicationJournal(root, pin)
        j.add_user('reader', PW, SCOPE)
        for i in range(2000): j.append(rec(i))
        for writers in (1, 4):
            ctx = multiprocessing.get_context('spawn'); q = ctx.Queue(); barrier = ctx.Barrier(writers)
            procs = [ctx.Process(target=writer, args=(str(root), pin, 200 // writers, barrier, q)) for _ in range(writers)]
            for p in procs: p.start()
            got = [q.get(timeout=900) for _ in procs]
            for p in procs: p.join()
            wall = max(g[1] for g in got) - min(g[0] for g in got)
            result[f'warm_{writers}_writers_200_appends'] = dict(stats([x for g in got for x in g[2]]), wall_s=round(wall, 2), per_s=round(200 / wall))
        if hasattr(j, 'search'):
            from src.communication.communication_storage import CommunicationJournal as J
            j.add_user('analyst', PW, SCOPE, permissions=['read', 'export'])
            result['login'] = stats([ms(lambda: j.login('analyst', PW)) for _ in range(5)])
            token = j.login('analyst', PW)['token']
            result['search_first_page_25'] = stats([ms(lambda: j.search(token, limit=25)) for _ in range(20)])
            result['search_session_filter_25'] = stats([ms(lambda: j.search(token, session='s3', limit=25)) for _ in range(20)])
            result['export_session_~240_records'] = stats([ms(lambda: j.export(token, 'benchmark-export-passphrase-1', session='s3')) for _ in range(3)])
            result['cold_open_ms'] = stats([ms(lambda: J(root, pin).status()) for _ in range(3)])
            result['verify_deep_ms'] = round(ms(lambda: j.verify()), 1)
            result['records'] = len(j.index.entries); result['ledger_entries'] = j.ledger.seq + 1
    print(json.dumps(result, indent=2))
if __name__ == '__main__':
    main()
