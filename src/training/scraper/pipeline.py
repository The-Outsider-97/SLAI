"""Collection pipeline: discover -> licence -> identity -> retrieve -> extract -> clean ->
language/quality/safety -> exact/near/partial/structural dedup (atomic reserve) -> native SLDC
(+split, reopen-verified) -> atomic commit. Resumable: all progress lives in SQLite."""
from __future__ import annotations

import copy
import hashlib
import logging
import os
import re
import shutil
import signal
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

from . import extract as ex
from . import sldc_builder as sb
from .agents import AgentHub, QualityHandoff
from .connectors import REGISTRY, Candidate, Connector, Deferred, license_allowed, DEFAULT_ALLOWED
from .dedup import DedupStore, Fingerprinter
from .net import Blocked, FetchError, HostUnavailable, HttpClient
from .state import CollectionDB, SingleWriterLock, ucb_pick

LOGGER = logging.getLogger("slai.scraper")
_ISO3 = {"eng": "en", "fre": "fr", "fra": "fr", "ger": "de", "deu": "de", "spa": "es", "ita": "it", "lat": "la", "dut": "nl", "nld": "nl"}
_GB_NON_PD = re.compile(r"(?i)creative commons|this ebook is (?:protected by )?copyright|is copyrighted|used with permission of the copyright")

DEFAULT_CONFIG: dict = {
    "library_dir": "data/library",
    "bin_dir": "bin",
    "state_dir": "data/processed/lantra/state",
    "sources": {
        "gutenberg": {"enabled": True, "languages": ["en"]},
        "arxiv": {"enabled": False},  # export.arxiv.org robots.txt disallows all crawlers; see docs
        "pmc": {"enabled": True, "scanned_ocr": True, "ncbi_off_peak_only": True},
        "internet_archive": {"enabled": True},
        "url_list": {"enabled": False, "lists": []},
        "wikimedia": {"enabled": False},
    },
    "licensing": {"allowed": list(DEFAULT_ALLOWED), "accept_attribution_ledger": False},
    "limits": {"max_documents": 0, "target_words": 0, "max_runtime_s": 0, "min_free_disk_gb": 5.0,
              "max_download_bytes": 50_000_000, "discover_batch": 50},
    "quality": {"min_words": 200, "languages": ["en"], "min_language_confidence": 0.25, "min_alpha_ratio": 0.6,
                "min_pii_hits": 5},
    "dedup": {"near": 0.85, "partial": 0.80, "structural": 0.50},
    "http": {"min_interval": 1.0, "timeout": 30.0, "max_attempts": 4, "respect_robots": True, "allow_http_hosts": []},
    "agents": {"enabled": True, "quality_blocking": False, "sample_every": 10},
    "retry_rejected": False,
}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Optional[str | Path] = None, overrides: Optional[dict] = None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path:
        text = Path(path).read_text(encoding="utf-8")
        if str(path).lower().endswith((".yaml", ".yml")):
            import yaml
            data = yaml.safe_load(text) or {}
        else:
            import json
            data = json.loads(text)
        cfg = deep_merge(cfg, data.get("scraper_v24", data) if isinstance(data, dict) else {})
    return deep_merge(cfg, overrides or {})


@dataclass
class Outcome:
    status: str  # accepted | duplicate | rejected | error | retry | deferred
    reason: str = ""
    level: str = ""
    words: int = 0
    files: list = field(default_factory=list)
    cross_source: bool = False
    delay: float = 0.0  # deferred items: seconds to wait; 0 = back the whole source off


class Collector:
    def __init__(self, cfg: dict, root: Path, *, campaign: Optional[str] = None, agents: Optional[AgentHub] = None,
                 connectors: Optional[dict[str, Connector]] = None, client: Optional[HttpClient] = None,
                 clock: Callable[[], float] = time.monotonic, sleep=time.sleep):
        self.cfg, self.root = cfg, Path(root)
        self.campaign = campaign or time.strftime("c%Y%m%d-%H%M%S")
        self.library = self._path(cfg["library_dir"])
        self.state_dir = self._path(cfg["state_dir"])
        self.dedup = DedupStore(self.state_dir / "scraper_dedup.sqlite3", **{
            "near": cfg["dedup"]["near"], "partial": cfg["dedup"]["partial"], "structural": cfg["dedup"]["structural"]})
        self.db = CollectionDB(self.state_dir / "scraper_v24.sqlite3")
        self.lock = SingleWriterLock(self.state_dir / "scraper_v24.lock")
        self.agents = agents if agents is not None else AgentHub(cfg["agents"]["enabled"], quality_blocking=bool(cfg["agents"].get("quality_blocking", False)))
        self._turn = 0
        self.connectors: dict[str, Connector] = connectors if connectors is not None else {
            name: REGISTRY[name](c) for name, c in cfg["sources"].items()
            if name in REGISTRY and c.get("enabled", REGISTRY[name].default_enabled)}
        hosts: list[str] = []
        for c in self.connectors.values():
            hosts += c.allowed_hosts()
        h = cfg["http"]
        self.client = client or HttpClient(allowed_hosts=hosts, min_interval=h["min_interval"], timeout=h["timeout"],
                                          max_attempts=h["max_attempts"], respect_robots=h["respect_robots"],
                                          max_bytes=cfg["limits"]["max_download_bytes"], allow_http_hosts=h["allow_http_hosts"])
        self.clock, self.sleep = clock, sleep
        self.stop = False
        self.session = {"accepted": 0, "words": 0, "duplicates": 0, "rejected": 0, "errors": 0, "deferred": 0, "files": 0, "bytes": 0}
        self.requeued = 0
        self.discovery_failures: dict[str, str] = {}
        self.dup_levels: dict[str, int] = {}
        self.reject_reasons: dict[str, int] = {}

    def _path(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else self.root / q

    # -- single candidate -----------------------------------------------------------------------
    def process(self, cand: Candidate, connector: Connector) -> Outcome:
        lic = self.cfg["licensing"]
        ok, why = license_allowed(cand.license, allowed=tuple(lic["allowed"]),
                                  accept_attribution_ledger=lic["accept_attribution_ledger"])
        if not ok:
            return Outcome("rejected", "licence: " + why)
        q = self.cfg["quality"]
        if cand.language and _ISO3.get(cand.language.split("-")[0].lower(), cand.language.split("-")[0].lower()) not in q["languages"]:
            return Outcome("rejected", f"language {cand.language} not requested")
        idents = [cand.ident, cand.url]
        pre = self.dedup.check(_empty_fp(), cand.source, idents)
        if pre.duplicate:
            return Outcome("duplicate", pre.detail, pre.level, cross_source=pre.cross_source)
        try:
            data = connector.fetch(self.client, cand)
        except Deferred as exc:
            return Outcome("deferred", str(exc), delay=exc.delay)
        except HostUnavailable as exc:
            return Outcome("deferred", str(exc))
        except Blocked as exc:
            return Outcome("rejected", f"blocked: {exc}")
        except FetchError as exc:
            if exc.status in (404, 410, 403, 401, 451):
                return Outcome("rejected", f"unavailable (HTTP {exc.status})")
            return Outcome("retry", str(exc))
        try:
            got = ex.extract_bytes(data, cand.fmt, cand.url)
        except ex.ExtractionError as exc:
            return Outcome("rejected", f"extraction: {exc}")
        if cand.source == "gutenberg" and _GB_NON_PD.search(got.text[:6000]):
            return Outcome("rejected", "licence: Gutenberg item declares a non-public-domain notice")
        raw = ex.strip_gutenberg(got.text) if cand.source == "gutenberg" else got.text
        if cand.source == "internet_archive":
            raw = ex.strip_archive_boilerplate(raw)
        text = ex.clean_text(raw)
        title = " ".join((cand.title or got.title or "").split())
        if not title:
            return Outcome("rejected", "no title")
        if text.lower().startswith(title.lower()) and len(text) > len(title) + 20:
            text = text[len(title):].lstrip(" \n:-")
        good, qwhy = ex.quality_ok(text, min_words=q["min_words"], min_alpha=q["min_alpha_ratio"])
        if not good:
            return Outcome("rejected", "quality: " + qwhy)
        lang, conf = ex.detect_language(text)
        if lang not in q["languages"] or conf < q["min_language_confidence"]:
            return Outcome("rejected", f"language {lang} ({conf:.2f})")
        sc = ex.scan(text, min_pii_hits=q.get("min_pii_hits", 5))
        if sc.reject:
            return Outcome("rejected", "safety: " + sc.reason)
        blocks = ex.to_blocks(text)
        if not blocks:
            return Outcome("rejected", "no content blocks")
        fp = Fingerprinter(256)
        for b in blocks:
            fp.feed(b.text + "\n")
        print_ = fp.finish([b.text for b in blocks if b.kind == "heading"])
        early = self.dedup.check(print_, cand.source, idents)  # cheap checks first: never spend agent time on duplicates
        if early.duplicate:
            return Outcome("duplicate", early.detail, early.level, cross_source=early.cross_source)
        self._turn += 1
        every = max(1, int(self.cfg["agents"].get("sample_every", 10)))
        consult = every <= 1 or self._turn % every == 1
        topic = self.agents.topic(title, text, use_agent=consult)
        if consult:  # agents are slow (seconds per call): they review a sample, deterministic gates cover the rest
            decision = self.agents.judge(QualityHandoff(cand.ident, title, text[:4000], cand.source, topic,
                                                        print_.tokens, 1.0))
            if not decision.accepted:
                return Outcome("rejected", "quality agent: " + decision.detail)
        verdict = self.dedup.reserve(print_, source=cand.source, idents=idents, title=title, campaign=self.campaign)
        if verdict.duplicate:
            return Outcome("duplicate", verdict.detail, verdict.level, cross_source=verdict.cross_source)
        doc_id = verdict.doc_id
        written: list[Path] = []
        try:
            files = sb.build_files(title, blocks, language=lang)
            for stem, payload in files:  # reopen through the real implementation before publishing
                t, bl, _ = sb.read_blocks(payload)
                if t != " ".join(title.split()) or not bl:
                    raise RuntimeError("export verification failed")
            if len(files) > 1:
                if sb.blocks_digest(sb.reassemble([p for _, p in files])) != sb.blocks_digest(blocks):
                    raise RuntimeError("split verification failed")
            elif sb.blocks_digest(sb.read_blocks(files[0][1])[1]) != sb.blocks_digest(blocks):
                raise RuntimeError("export content mismatch")
            written = sb.write_files(self.library, files)
        except BaseException:
            for p in written:
                p.unlink(missing_ok=True)
            self.dedup.release(doc_id)
            raise
        self.dedup.commit(doc_id, str(written[0]))
        self.db.ledger_add(cand, [p.name for p in written], print_.tokens, self.campaign)
        self.agents.record_accepted(doc_key=cand.ident, title=title, topic=topic, source=cand.source,
                                    license_url=cand.license_url, digest=print_.exact, excerpt=text[:4000], index_knowledge=consult)
        return Outcome("accepted", "", words=print_.tokens, files=[p.name for p in written])

    # -- campaign -------------------------------------------------------------------------------
    def disk_ok(self) -> bool:
        self.library.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(self.library).free / 1e9 >= self.cfg["limits"]["min_free_disk_gb"]

    def _limits_reached(self, started: float) -> str:
        lim = self.cfg["limits"]
        if lim["max_documents"] and self.session["accepted"] >= lim["max_documents"]:
            return "document limit reached"
        if lim["target_words"] and self.session["words"] >= lim["target_words"]:
            return "word target reached"
        if lim["max_runtime_s"] and self.clock() - started >= lim["max_runtime_s"]:
            return "runtime limit reached"
        if not self.disk_ok():
            return "free disk space below threshold"
        return ""

    def run(self, *, progress: Optional[Callable[[dict], None]] = None) -> str:
        if not self.lock.acquire():
            raise RuntimeError("another SLAI scraper campaign holds the lock for this library")
        run_id = uuid.uuid4().hex[:12]
        self.db.run_start(run_id)
        old = {}
        def _stop(*_):
            self.stop = True
        try:
            for s in (signal.SIGINT, signal.SIGTERM):
                try: old[s] = signal.signal(s, _stop)
                except (ValueError, OSError): pass
            self.db.requeue_interrupted()
            self.requeued = self.db.requeue_rejected(None if self.cfg.get("retry_rejected") else "quality agent:%")  # policy for that agent changed in this version
            self.dedup.recover_reserved()
            started = self.clock()
            reason = ""
            while not self.stop:
                reason = self._limits_reached(started)
                if reason:
                    break
                if not self.step():
                    reason = "no work left"
                    if self.discovery_failures and not self.session["accepted"]:
                        reason = "sources unavailable: " + "; ".join(f"{k}: {v}" for k, v in self.discovery_failures.items())
                    break
                if progress:
                    progress(self.snapshot())
            if self.stop:
                reason = "stopped by signal (state saved, resume with the same command)"
            self.db.run_end(run_id, "finished", reason)
            return reason
        finally:
            for s, h in old.items():
                signal.signal(s, h)
            self.lock.release()

    def step(self) -> bool:
        """One unit of work. Returns False when every source is exhausted or backed off with no queue."""
        stats = self.db.stats()
        now = time.time()
        live = [n for n in self.connectors if stats.get(n, {}).get("backoff_until", 0) <= now]
        live = self.agents.order_sources(ucb_pick(stats, live))
        discovered = False
        for name in live:
            conn = self.connectors[name]
            item = self.db.next_pending(name)
            if item is None:
                cursor, exhausted = self.db.cursor(name)
                if exhausted:
                    continue
                if not self._discover(name, conn, cursor):
                    continue
                discovered = True
                item = self.db.next_pending(name)
                if item is None:
                    continue
            qid, cand, _ = item
            self._handle(qid, cand, conn)
            return True
        waiting = [n for n in self.connectors if stats.get(n, {}).get("backoff_until", 0) > now]
        if waiting and not self.stop:  # all remaining sources are backing off: sleep until the earliest
            wake = min(stats[n]["backoff_until"] for n in waiting)
            self.sleep(max(0.0, min(30.0, wake - now)))
            return True
        return discovered  # a page of already-known items is not the end: the next step reads on

    def _discover(self, name: str, conn: Connector, cursor: str) -> bool:
        try:
            cands, nxt = conn.discover(self.client, cursor, self.cfg["limits"]["discover_batch"])
        except (Blocked, FetchError, ValueError, KeyError) as exc:
            delay = self.db.source_error(name)
            self.discovery_failures[name] = str(exc)[:200]
            LOGGER.warning("%s discovery failed (%s); backing off %.0fs", name, exc, delay)
            return False
        self.db.source_ok(name)
        self.db.enqueue(cands, self.campaign)
        self.db.set_cursor(name, nxt, exhausted=not nxt)
        return True

    def _handle(self, qid: int, cand: Candidate, conn: Connector) -> None:
        self.db.mark_working(qid)
        self.db.bump(cand.source, pulls=1)
        try:
            out = self.process(cand, conn)
        except Exception as exc:  # noqa: BLE001 - one bad document never stops the campaign
            LOGGER.exception("processing failed for %s", cand.ident)
            out = Outcome("error", f"{type(exc).__name__}: {exc}")
        if out.status == "accepted":
            self.db.finish(qid, "done", "accepted")
            self.db.bump(cand.source, accepted=1, words=out.words)
            self.db.source_ok(cand.source)
            self.session["accepted"] += 1
            self.session["words"] += out.words
            self.session["files"] += len(out.files)
        elif out.status == "duplicate":
            self.db.finish(qid, "duplicate", f"{out.level}")
            self.db.bump(cand.source, duplicates=1)
            self.session["duplicates"] += 1
            key = out.level + ("+cross_source" if out.cross_source else "")
            self.dup_levels[key] = self.dup_levels.get(key, 0) + 1
        elif out.status == "retry":
            delay = self.db.source_error(cand.source, base=15.0)
            self.db.retry_later(qid, delay, out.reason)
            self.session["errors"] += 1
        elif out.status == "deferred":
            delay = out.delay or self.db.source_error(cand.source, base=15.0)
            self.db.defer(qid, delay, out.reason)
            self.db.bump(cand.source, pulls=-1)  # nothing was learned about this source's yield
            self.session["deferred"] += 1
        elif out.status == "error":
            self.db.finish(qid, "failed", out.reason)
            self.db.bump(cand.source, errors=1)
            self.session["errors"] += 1
        else:
            self.db.finish(qid, "rejected", out.reason)
            self.db.bump(cand.source, rejected=1)
            self.session["rejected"] += 1
            key = f"{cand.source}: {out.reason[:70]}"
            self.reject_reasons[key] = self.reject_reasons.get(key, 0) + 1

    def snapshot(self) -> dict:
        return {"campaign": self.campaign, **self.session, "duplicate_levels": dict(self.dup_levels),
                "reject_reasons": dict(self.reject_reasons), "queue": self.db.queue_summary(),
                "sources": self.db.stats()}

    def close(self) -> None:
        self.agents.close()
        self.dedup.close()
        self.db.close()


def _empty_fp():
    from .dedup import Fingerprint
    return Fingerprint("", [], 0)
