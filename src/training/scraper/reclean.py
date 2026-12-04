"""Re-clean documents that THIS scraper collected (listed in its ledger) after the cleaning rules improved.

Safe by construction:
* only files named in the scraper's own ledger are touched; the pre-existing library is never read or changed;
* dry-run unless ``apply=True``;
* originals are MOVED (not deleted) to ``<state parent>/scraper/reclean_backup/<timestamp>/`` and restored if the
  rewrite fails; the rewritten document is reopened and verified before the swap is considered done;
* a document is only rewritten when the cleaner actually removed something substantial and the result still
  passes the quality gate; otherwise it is left exactly as it is.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable, Optional

from . import extract as ex
from . import sldc_builder as sb
from .dedup import DedupStore, Fingerprinter
from .state import CollectionDB, SingleWriterLock


def _fingerprint(blocks):
    fp = Fingerprinter(256)
    for b in blocks:
        fp.feed(b.text + "\n")
    return fp.finish([b.text for b in blocks if b.kind == "heading"])


def reclean(root: Path, cfg: dict, *, apply: bool = False, campaign: Optional[str] = None,
            sources: tuple = ("internet_archive",), min_removed: int = 200, limit: int = 0,
            progress: Optional[Callable[[dict], None]] = None) -> dict:
    root = Path(root)
    state_dir = root / cfg["state_dir"] if not Path(cfg["state_dir"]).is_absolute() else Path(cfg["state_dir"])
    library = root / cfg["library_dir"] if not Path(cfg["library_dir"]).is_absolute() else Path(cfg["library_dir"])
    db = CollectionDB(state_dir / "scraper_v24.sqlite3")
    dd = DedupStore(state_dir / "scraper_dedup.sqlite3")
    lock = SingleWriterLock(state_dir / "scraper_v24.lock")
    if apply and not lock.acquire():
        raise RuntimeError("a scraper campaign is running (it holds the lock): stop it first (Ctrl+C), then re-run")
    backup = state_dir.parent / "scraper" / "reclean_backup" / time.strftime("%Y%m%d-%H%M%S")
    q = cfg["quality"]
    rep = {"mode": "apply" if apply else "dry-run", "examined": 0, "rewritten" if apply else "would_rewrite": 0,
           "unchanged": 0, "missing_files": 0, "failed_quality_after_clean": 0, "errors": 0,
           "chars_removed": 0, "backup_dir": str(backup) if apply else "", "problems": []}
    key = "rewritten" if apply else "would_rewrite"
    try:
        sql = "SELECT ident,source,title,files,words,campaign FROM ledger"
        cond, args = [], []
        if sources and "all" not in sources:
            cond.append("source IN (%s)" % ",".join("?" * len(sources))); args += list(sources)
        if campaign:
            cond.append("campaign=?"); args.append(campaign)
        rows = db.db.execute(sql + (" WHERE " + " AND ".join(cond) if cond else "") + " ORDER BY created", args).fetchall()
        for ident, source, title, files_json, words, camp in rows:
            if limit and rep["examined"] >= limit:
                break
            rep["examined"] += 1
            try:
                names = json.loads(files_json)
                paths = [library / n for n in names]
                if not names or not all(p.is_file() for p in paths):
                    rep["missing_files"] += 1
                    continue
                datas = [p.read_bytes() for p in paths]
                if len(datas) > 1:
                    blocks, real_title = sb.reassemble(datas), sb.read_blocks(datas[0])[0]
                else:
                    real_title, blocks, _ = sb.read_blocks(datas[0])
                text = "\n\n".join(b.text for b in blocks)
                new = ex.clean_text(ex.strip_archive_boilerplate(text))
                removed = len(text) - len(new)
                if removed < min_removed:
                    rep["unchanged"] += 1
                    continue
                good, _why = ex.quality_ok(new, min_words=q["min_words"], min_alpha=q["min_alpha_ratio"])
                if not good:
                    rep["failed_quality_after_clean"] += 1
                    rep["problems"].append(f"{real_title[:60]}: not rewritten ({_why})")
                    continue
                rep[key] += 1
                rep["chars_removed"] += removed
                if not apply:
                    continue
                new_blocks = ex.to_blocks(new)
                lang = ex.detect_language(new)[0]
                files = sb.build_files(real_title, new_blocks, language=lang)
                for _stem, payload in files:  # reopen through the real implementation before touching anything
                    t, bl, _ = sb.read_blocks(payload)
                    if t != " ".join(real_title.split()) or not bl:
                        raise RuntimeError("export verification failed")
                if len(files) > 1:
                    if sb.blocks_digest(sb.reassemble([p for _, p in files])) != sb.blocks_digest(new_blocks):
                        raise RuntimeError("split verification failed")
                elif sb.blocks_digest(sb.read_blocks(files[0][1])[1]) != sb.blocks_digest(new_blocks):
                    raise RuntimeError("export content mismatch")
                backup.mkdir(parents=True, exist_ok=True)
                moved: list[tuple[Path, Path]] = []
                try:
                    for p in paths:
                        dest = backup / p.name
                        os.replace(p, dest)
                        moved.append((p, dest))
                    written = sb.write_files(library, files)
                except BaseException:
                    for orig, dest in moved:
                        if dest.exists():
                            os.replace(dest, orig)
                    raise
                fp = _fingerprint(new_blocks)
                url = (db.db.execute("SELECT url FROM queue WHERE ident=? LIMIT 1", (ident,)).fetchone() or [""])[0]
                dd.db.execute("BEGIN IMMEDIATE")  # swap the stale fingerprint for the clean one
                for (doc,) in dd.db.execute("SELECT doc FROM identities WHERE source=? AND ident=?", (source, ident)).fetchall():
                    dd.db.execute("DELETE FROM sketch WHERE doc=?", (doc,))
                    dd.db.execute("DELETE FROM identities WHERE doc=?", (doc,))
                    dd.db.execute("DELETE FROM docs WHERE id=?", (doc,))
                dd.db.execute("COMMIT")
                doc = dd.add_existing(fp, source=source, path=str(written[0]), title=real_title,
                                      idents=[ident, url], origin="collected")
                dd.db.execute("UPDATE docs SET campaign=? WHERE id=?", (camp, doc))
                db.db.execute("UPDATE ledger SET files=?, words=? WHERE ident=?",
                              (json.dumps([p.name for p in written]), fp.tokens, ident))
            except Exception as exc:  # noqa: BLE001 - one bad document never stops the pass
                rep["errors"] += 1
                rep["problems"].append(f"{ident}: {type(exc).__name__}: {exc}"[:200])
            if progress and rep["examined"] % 100 == 0:
                progress(dict(rep))
    finally:
        if apply:
            lock.release()
        dd.close()
        db.close()
    rep["problems"] = rep["problems"][:20]
    return rep
