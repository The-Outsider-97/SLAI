"""Service workload, comparable across Communication versions (Linux; set PYTHONPATH to the checkout under test).

Real native SLDC and fsync in a temporary directory under the home directory. Prints JSON.
Usage: PYTHONPATH=<checkout> python <this file> [sizes, default 100,500,2000]
"""
import json, os, statistics, sys, tempfile, time, multiprocessing, platform, resource
from pathlib import Path
from src.communication import AgentCommunication
from src.communication.communication_storage import CommunicationJournal
from src.communication.communication_types import new_message

PW = 'benchmark-reader-passphrase-01'
SCOPE = dict(agents=['*'], sessions=['*'], kinds=['*'], classifications=['*'])

def ms(fn):
    t = time.perf_counter(); fn(); return (time.perf_counter() - t) * 1000

def stats(v):
    v = sorted(v)
    return dict(n=len(v), median_ms=round(statistics.median(v), 3), p95_ms=round(v[int(.95 * (len(v) - 1))], 3), mean_ms=round(statistics.fmean(v), 3))

def rec(i):
    return new_message('sender', 'recipient', 'event', {'n': i, 'text': 'x' * 256}, session_id=f's{i % 10}', task_id=f't{i % 50}')

def writer(directory, pin, count, q):
    j = CommunicationJournal(Path(directory), pin)
    out = [ms(lambda: j.append(rec(i))) for i in range(count)]
    q.put(out)

def main():
    sizes = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else '100,500,2000').split(',')]
    out = dict(python=platform.python_version(), cpus=os.cpu_count(), platform=platform.system())
    with tempfile.TemporaryDirectory(dir=os.path.expanduser('~')) as tmp:
        root = Path(tmp) / 'svc'
        pin = CommunicationJournal.initialize(root)
        j = CommunicationJournal(root, pin)
        j.add_user('reader', PW, SCOPE)
        out['send'] = None
        client = AgentCommunication('sender', j, lambda r: True, lambda r: r, lambda a, b: None)
        out['send'] = stats([ms(lambda: client.send('recipient', 'event', {'n': i}, session_id='send')) for i in range(60)])
        count = 60
        out['by_size'] = {}
        for size in sizes:
            appends = [ms(lambda: j.append(rec(i))) for i in range(count, size)]
            count = size
            row = dict(append=stats(appends) if appends else None)
            row['view_first_page_25'] = stats([ms(lambda: j.view('reader', PW, limit=25)) for _ in range(3)])
            row['view_session_filter'] = stats([ms(lambda: j.view('reader', PW, session='s3', limit=25)) for _ in range(3)])
            files = [p for p in root.rglob('*') if p.is_file()]
            row['disk_files'] = len(files)
            row['disk_bytes'] = sum(p.stat().st_size for p in files)
            out['by_size'][size] = row
            print(size, json.dumps(row), file=sys.stderr)
        # contention: 4 writer processes
        ctx = multiprocessing.get_context('spawn'); q = ctx.Queue()
        procs = [ctx.Process(target=writer, args=(str(root), pin, 50, q)) for _ in range(4)]
        t = time.perf_counter()
        for p in procs: p.start()
        lat = [x for _ in procs for x in q.get(timeout=600)]
        for p in procs: p.join()
        out['concurrent_4x50_append'] = dict(stats(lat), wall_s=round(time.perf_counter() - t, 2))
        # writer latency while a human is signing in / reading
        import threading
        stop = threading.Event()
        def reader():
            while not stop.is_set():
                CommunicationJournal(root, pin).view('reader', PW, session='s3', limit=5)
        th = threading.Thread(target=reader); th.start(); time.sleep(0.2)
        out['append_during_human_reads'] = stats([ms(lambda: j.append(rec(i))) for i in range(15)])
        stop.set(); th.join()
        out['rotate_keys'] = stats([ms(j.rotate_keys) for _ in range(5)])
        out['peak_rss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()
