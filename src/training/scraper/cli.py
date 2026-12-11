"""SLAI v2.4 scraper CLI. Subcommands: run, dry-run, audit, index, verify, status, sources, self-test."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from .library import index_library, iter_files, logical_documents, verify_exports
from .pipeline import Collector, DEFAULT_CONFIG, deep_merge, load_config
from .connectors import REGISTRY

ROOT_DEFAULT = Path(__file__).resolve().parents[3]


def _overrides(a: argparse.Namespace) -> dict:
    o: dict = {}
    lim = {}
    for key, attr in (("max_documents", "max_documents"), ("target_words", "target_words"), ("max_runtime_s", "max_runtime")):
        v = getattr(a, attr, None)
        if v:
            lim[key] = v
    if lim:
        o["limits"] = lim
    if getattr(a, "sources", None):
        names = [s.strip() for s in a.sources.split(",") if s.strip()]
        unknown = [n for n in names if n not in REGISTRY]
        if unknown:
            raise SystemExit(f"unknown source(s): {', '.join(unknown)}; available: {', '.join(REGISTRY)}")
        o["sources"] = {n: {"enabled": n in names} for n in REGISTRY}
    if getattr(a, "retry_rejected", False):
        o["retry_rejected"] = True
    if getattr(a, "no_agents", False):
        o["agents"] = {"enabled": False}
    if getattr(a, "accept_attribution_ledger", False):
        o["licensing"] = {"accept_attribution_ledger": True,
                          "allowed": list(DEFAULT_CONFIG["licensing"]["allowed"]) + ["cc-by", "cc-by-sa"]}
    return o


def _fmt(n: float) -> str:
    return f"{int(n):,}"


def cmd_run(a, dry: bool = False) -> int:
    cfg = load_config(a.config, _overrides(a))
    root = Path(a.root)
    col = Collector(cfg, root, campaign=a.campaign)
    try:
        if dry:
            return _dry(col, a)
        last = [0.0]
        def progress(s):
            if time.time() - last[0] >= a.progress_every:
                last[0] = time.time()
                print(f"[{s['campaign']}] accepted={s['accepted']} files={s['files']} words={_fmt(s['words'])} "
                      f"dup={s['duplicates']} rejected={s['rejected']} errors={s['errors']} deferred={s['deferred']} queue={s['queue']} why_rejected={s['reject_reasons']}", file=sys.stderr, flush=True)
        if a.index_first:
            index_library(col.dedup, [col.library, col._path(cfg["bin_dir"])])
        reason = col.run(progress=progress)
        snap = col.snapshot()
        print(json.dumps({"stopped_because": reason, **{k: snap[k] for k in ("campaign", "accepted", "files", "words", "duplicates", "rejected", "errors", "duplicate_levels", "reject_reasons")},
                          "agents": col.agents.report()}, indent=2))
        return 0
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        col.close()


def _dry(col: Collector, a) -> int:
    """Discovery + licence + identity checks only: nothing is downloaded or written."""
    from .connectors import license_allowed
    report = {}
    lic = col.cfg["licensing"]
    for name, conn in col.connectors.items():
        entry = {"discovered": 0, "licence_allowed": 0, "licence_blocked": {}, "already_known": 0, "error": ""}
        try:
            cands, _ = conn.discover(col.client, "", col.cfg["limits"]["discover_batch"])
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"{type(exc).__name__}: {exc}"[:200]
            report[name] = entry
            continue
        from .pipeline import _empty_fp
        for c in cands:
            entry["discovered"] += 1
            ok, why = license_allowed(c.license, allowed=tuple(lic["allowed"]), accept_attribution_ledger=lic["accept_attribution_ledger"])
            if not ok:
                entry["licence_blocked"][c.license] = entry["licence_blocked"].get(c.license, 0) + 1
            elif col.dedup.check(_empty_fp(), c.source, [c.ident, c.url]).duplicate:
                entry["already_known"] += 1
            else:
                entry["licence_allowed"] += 1
        report[name] = entry
    print(json.dumps({"dry_run": True, "sources": report}, indent=2))
    return 0


def cmd_audit(a) -> int:
    cfg = load_config(a.config, {})
    root = Path(a.root)
    lib = root / cfg["library_dir"]
    bin_dir = root / cfg["bin_dir"]
    files = list(iter_files(lib, bin_dir))
    by_ext: dict[str, int] = {}
    total = 0
    for p in files:
        by_ext[p.suffix.lower()] = by_ext.get(p.suffix.lower(), 0) + 1
        total += p.stat().st_size
    out = {"library_dir": str(lib), "bin_dir": str(bin_dir), "bin_dir_exists": bin_dir.is_dir(), "files": len(files),
           "logical_documents": logical_documents(files), "bytes": total, "by_extension": by_ext}
    if a.index:
        from .dedup import DedupStore
        with DedupStore(root / cfg["state_dir"] / "scraper_dedup.sqlite3") as store:
            out["index"] = index_library(store, [lib, bin_dir])
            out["dedup"] = store.stats()
    print(json.dumps(out, indent=2))
    return 0


def cmd_verify(a) -> int:
    cfg = load_config(a.config, {})
    res = verify_exports(Path(a.root) / cfg["library_dir"])
    print(json.dumps(res, indent=2))
    return 0 if not res["problems"] else 1


def cmd_status(a) -> int:
    cfg = load_config(a.config, {})
    root = Path(a.root)
    from .dedup import DedupStore
    from .state import CollectionDB
    sd = root / cfg["state_dir"]
    if not (sd / "scraper_v24.sqlite3").exists():
        print("no campaign state yet")
        return 0
    db, dd = CollectionDB(sd / "scraper_v24.sqlite3"), DedupStore(sd / "scraper_dedup.sqlite3")
    rows = db.db.execute("SELECT campaign,COUNT(*),COALESCE(SUM(words),0) FROM ledger GROUP BY campaign ORDER BY MAX(created)").fetchall()
    st = dd.stats()
    print(json.dumps({"preexisting_corpus": st.get("preexisting", {}), "collected_by_v24": {"documents": len(rows) and sum(r[1] for r in rows), "words": sum(r[2] for r in rows),
                      "campaigns": [{"campaign": r[0], "documents": r[1], "words": r[2]} for r in rows]},
                      "queue": db.queue_summary(), "sources": db.stats()}, indent=2))
    return 0


def cmd_sources(a) -> int:
    cfg = load_config(a.config, {})
    for name, cls in REGISTRY.items():
        c = cfg["sources"].get(name, {})
        print(f"{name:18s} enabled={c.get('enabled', cls.default_enabled)!s:5s} attribution_required={cls.requires_attribution_optin}")
    return 0


def cmd_selftest(a) -> int:
    import tempfile
    from . import sldc_builder as sb
    from .dedup import DedupStore, fingerprint_text
    with tempfile.TemporaryDirectory() as d:
        files = sb.build_files("Self Test", sb.text_to_blocks("# One\n\nHello there.\n\nMore text."))
        out = sb.write_files(Path(d), files)
        assert verify_exports(Path(d))["problems"] == []
        with DedupStore(Path(d) / "x.db") as s:
            fp = fingerprint_text("alpha beta gamma delta epsilon " * 20)
            assert not s.reserve(fp, source="t", idents=["i"]).duplicate
            assert s.check(fp, "t").duplicate
    print("self-test ok")
    return 0


def cmd_agents_check(a) -> int:
    """Start the real agents through AgentFactory and exercise each wired call once (run on the real runtime)."""
    from .agents import AgentHub, QualityHandoff
    hub = AgentHub(True)
    hub.topic("The Roman Empire", "war king century empire treaty " * 5)
    hub.judge(QualityHandoff("check:1", "Check", "excerpt " * 40, "check", "history", 40, 1.0))
    hub.order_sources(["a", "b", "c"])
    hub.record_accepted(doc_key="check:1", title="Check", topic="history", source="check", license_url="", digest="0" * 64, excerpt="excerpt")
    print(json.dumps(hub.report(), indent=2))
    hub.close()
    return 0


def cmd_readiness(a) -> int:
    from . import readiness
    cfg = load_config(a.config, {})
    root = Path(a.root)
    rep = readiness.main_report(root / cfg["state_dir"] / "scraper_dedup.sqlite3", root / cfg["library_dir"], root / cfg["bin_dir"],
                                Path(a.out) if a.out else None, a.exact)
    if a.split_manifest:
        files = [p for p in iter_files(root / cfg["library_dir"])]
        Path(a.split_manifest).write_text(json.dumps(readiness.split_manifest(files, a.seed), indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


def cmd_rejects(a) -> int:
    """Why documents were rejected/failed, grouped, with example titles (reads the campaign state only)."""
    from .state import CollectionDB
    cfg = load_config(a.config, {})
    path = Path(a.root) / cfg["state_dir"] / "scraper_v24.sqlite3"
    if not path.exists():
        print("no campaign state yet")
        return 0
    db = CollectionDB(path)
    rows = db.db.execute("SELECT source,state,substr(reason,1,110),COUNT(*),MIN(title) FROM queue WHERE state IN ('rejected','failed','duplicate') "
                         "GROUP BY 1,2,3 ORDER BY 4 DESC LIMIT 40").fetchall()
    for src, state, reason, n, example in rows:
        print(f"{n:5d}  {src:16s} {state:9s} {reason}   e.g. {example!r}")
    print("queue:", db.queue_summary())
    return 0


# Rejections caused by the faults fixed here; nothing else is put back.
FIXED_REJECTIONS = (
    ("pmc", "quality: too short (0 words)%"),
    ("pmc", "safety: dense personal data%"),
    (None, "blocked: robots.txt could not be read%"),
    (None, "blocked: scheme 'http' not allowed%"),
)


def cmd_requeue_fixed(a) -> int:
    from .state import CollectionDB, SingleWriterLock
    cfg = load_config(a.config, {})
    sd = Path(a.root) / cfg["state_dir"]
    if not (sd / "scraper_v24.sqlite3").exists():
        print("no campaign state yet")
        return 0
    lock = SingleWriterLock(sd / "scraper_v24.lock")
    if not lock.acquire():
        print("a scraper campaign is running (it holds the lock): stop it first (Ctrl+C), then re-run", file=sys.stderr)
        return 2
    db = CollectionDB(sd / "scraper_v24.sqlite3")
    try:
        for source, like in FIXED_REJECTIONS:
            print(f"{db.requeue_rejected(like, source):6d}  {source or 'all sources':12s} {like}")
        print("queue:", db.queue_summary())
        return 0
    finally:
        db.close()
        lock.release()


def cmd_robots_check(a) -> int:
    """Show exactly what a host's robots.txt says to this scraper (status, body, verdict per URL)."""
    import urllib.parse
    from .net import HttpClient, FetchError, Blocked
    host = urllib.parse.urlsplit(a.url).hostname or ""
    c = HttpClient(allowed_hosts=[host], min_interval=0.0, max_attempts=2)
    origin = f"{urllib.parse.urlsplit(a.url).scheme}://{urllib.parse.urlsplit(a.url).netloc}"
    try:
        r = c._get(origin + "/robots.txt", cap=512_000, attempts=2)
        print(f"robots.txt: HTTP {r.status}, {len(r.body)} bytes\n---\n{r.body.decode('utf-8', 'replace')[:3000]}\n---")
    except (FetchError, Blocked) as exc:
        print(f"robots.txt fetch failed: {exc}")
    print("verdict for", a.url, "->", "ALLOWED" if c.robots_allows(a.url) else "BLOCKED", "(user-agent:", c.ua + ")")
    return 0


def cmd_reclean(a) -> int:
    from .reclean import reclean
    cfg = load_config(a.config, {})
    sources = tuple(x.strip() for x in a.sources.split(",") if x.strip())
    res = reclean(Path(a.root), cfg, apply=a.apply, campaign=a.campaign, sources=sources, limit=a.limit,
                  progress=lambda r: print(json.dumps({k: r[k] for k in r if k != "problems"}), file=sys.stderr))
    print(json.dumps(res, indent=2))
    if not a.apply:
        print("\n(dry-run: nothing was changed. Add --apply to rewrite; originals are moved to backup_dir, never deleted.)")
    return 0 if not res["errors"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="slai_scraper", description="SLAI v2.4 universal corpus scraper")
    p.add_argument("--root", default=str(ROOT_DEFAULT), help="SLAI repository root")
    p.add_argument("--config", help="YAML/JSON config (section scraper_v24 or top level)")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "dry-run"):
        r = sub.add_parser(name)
        r.add_argument("--sources", help="comma list: " + ",".join(REGISTRY))
        r.add_argument("--max-documents", type=int)
        r.add_argument("--target-words", type=int)
        r.add_argument("--max-runtime", type=float, help="seconds")
        r.add_argument("--campaign")
        r.add_argument("--no-agents", action="store_true")
        r.add_argument("--retry-rejected", action="store_true", help="put every previously rejected item back in the queue")
        r.add_argument("--index-first", action="store_true", help="index the existing library before collecting")
        r.add_argument("--accept-attribution-ledger", action="store_true",
                       help="allow CC BY / CC BY-SA sources; attribution is kept in the ledger, NOT in the .sldc files")
        r.add_argument("--progress-every", type=float, default=15.0)
    au = sub.add_parser("audit"); au.add_argument("--index", action="store_true", help="also (incrementally) index into the dedup store")
    rd = sub.add_parser("lantra-readiness"); rd.add_argument("--out"); rd.add_argument("--exact", action="store_true", help="instantiate LanguageTransformer (needs torch) to count parameters"); rd.add_argument("--split-manifest"); rd.add_argument("--seed", type=int, default=1337)
    rc_ = sub.add_parser("robots-check"); rc_.add_argument("url")
    sub.add_parser("rejects")
    sub.add_parser("requeue-fixed", help="put back items rejected by the faults since fixed (stop the scraper first)")
    rcl = sub.add_parser("reclean", help="re-clean files THIS scraper collected (ledger only); dry-run unless --apply")
    rcl.add_argument("--apply", action="store_true"); rcl.add_argument("--campaign"); rcl.add_argument("--limit", type=int, default=0)
    rcl.add_argument("--sources", default="internet_archive", help="comma list, or 'all' (default: internet_archive)")
    sub.add_parser("verify"); sub.add_parser("agents-check"); sub.add_parser("status"); sub.add_parser("sources"); sub.add_parser("self-test")
    return p


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    a = build_parser().parse_args(argv)
    return {"run": lambda: cmd_run(a), "dry-run": lambda: cmd_run(a, dry=True), "audit": lambda: cmd_audit(a),
            "verify": lambda: cmd_verify(a), "status": lambda: cmd_status(a), "sources": lambda: cmd_sources(a),
            "self-test": lambda: cmd_selftest(a), "agents-check": lambda: cmd_agents_check(a), "robots-check": lambda: cmd_robots_check(a), "rejects": lambda: cmd_rejects(a), "requeue-fixed": lambda: cmd_requeue_fixed(a), "reclean": lambda: cmd_reclean(a), "lantra-readiness": lambda: cmd_readiness(a)}[a.cmd]()


if __name__ == "__main__":
    raise SystemExit(main())
