import json, tempfile, unittest
from pathlib import Path
from src.training.scraper import extract as ex, sldc_builder as sb
from src.training.scraper.connectors import Candidate
from src.training.scraper.dedup import DedupStore
from src.training.scraper.pipeline import load_config
from src.training.scraper.reclean import reclean, _fingerprint
from src.training.scraper.state import CollectionDB
from tests.scraper.test_cleaning import GOOGLE

BODY = "\n\n".join(f"Chapter {i}. The river ran past the old mill and the farmers talked about the weather and the harvest of the year." for i in range(1, 80))


def setup(root: Path, text: str, source="internet_archive"):
    cfg = load_config(None, {})
    state = root / cfg["state_dir"]; lib = root / cfg["library_dir"]
    blocks = ex.to_blocks(ex.clean_text(text))
    files = sb.build_files("A Test Book", blocks)
    written = sb.write_files(lib, files)
    db = CollectionDB(state / "scraper_v24.sqlite3")
    cand = Candidate(source, "ia:test1", "A Test Book", "https://archive.org/download/test1/x.txt", "txt", "public-domain", "", "en", "")
    db.ledger_add(cand, [p.name for p in written], 1000, "camp1")
    dd = DedupStore(state / "scraper_dedup.sqlite3")
    dd.add_existing(_fingerprint(blocks), source=source, path=str(written[0]), title="A Test Book", idents=["ia:test1", cand.url], origin="collected")
    dd.close(); db.close()
    return cfg, lib


class Reclean(unittest.TestCase):
    def test_dry_run_changes_nothing_then_apply_cleans_with_backup(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); cfg, lib = setup(root, GOOGLE + "\n\n" + BODY + "\n\n" + GOOGLE)
            f = next(lib.glob("*.sldc")); before = f.read_bytes()
            r = reclean(root, cfg)
            self.assertEqual(r["would_rewrite"], 1); self.assertEqual(f.read_bytes(), before)
            r = reclean(root, cfg, apply=True)
            self.assertEqual(r["rewritten"], 1, r); self.assertEqual(r["errors"], 0, r)
            new = next(lib.glob("*.sldc")); self.assertEqual(new.name, f.name)
            t, bl, _ = sb.read_blocks(new.read_bytes())
            text = " ".join(b.text for b in bl)
            self.assertNotIn("digital copy", text); self.assertIn("river ran", text); self.assertEqual(t, "A Test Book")
            self.assertEqual(len(list(Path(r["backup_dir"]).glob("*.sldc"))), 1)           # original kept
            self.assertEqual(reclean(root, cfg)["would_rewrite"], 0)                         # idempotent
            db = CollectionDB(root / cfg["state_dir"] / "scraper_v24.sqlite3")
            self.assertEqual(json.loads(db.db.execute("SELECT files FROM ledger").fetchone()[0]), [new.name]); db.close()

    def test_other_sources_and_clean_docs_untouched(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); cfg, lib = setup(root, GOOGLE + "\n\n" + BODY, source="gutenberg")
            self.assertEqual(reclean(root, cfg)["examined"], 0)                              # default: internet_archive only
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); cfg, lib = setup(root, BODY)
            r = reclean(root, cfg, apply=True); self.assertEqual((r["unchanged"], r["rewritten"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
