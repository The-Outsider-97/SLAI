"""python -m unittest applications.sldc_cleaner.tests.test_cleaner   (from the SLAI folder)"""
import json
import sqlite3
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from applications.tools.slai import activate, find_slai_root

activate(find_slai_root())

from src.training.scraper import sldc_builder as sb  # noqa: E402

from applications.sldc_cleaner.engine import Cleaner  # noqa: E402
from applications.sldc_cleaner.lexicon import Lexicon  # noqa: E402
from applications.sldc_cleaner.rules import process  # noqa: E402

WORDS = "he and heal the of training model was is very good and we saw a learned reader may not be shew example wells are".split()


def lexicon():
    return Lexicon(set(WORDS), Counter({w: 5000 for w in WORDS}))


def run(text, source="internet_archive", approve=()):
    hits = []

    def decide(hit):
        hits.append(hit)
        return hit.suggestion if hit.safe or hit.kind in approve else None

    return process(text, source, lexicon(), decide), hits


class Rules(unittest.TestCase):
    def test_nothing_changes_without_a_decision(self):
        text = "The traaning model was very good ^ and tbe reader saw it."
        out, hits = run(text)
        self.assertEqual(out, text)
        self.assertIn("word:traaning", [h.key for h in hits])

    def test_approved_words_keep_their_capitals(self):
        out, _ = run("Tbe traaning was good.", approve=("word",))
        self.assertEqual(out, "The training was good.")

    def test_markup_is_safe(self):
        out, _ = run("&lt;i&gt;the model&lt;/i&gt; is <b>good</b>")
        self.assertEqual(out, "the model is good")

    def test_period_spelling_is_left_alone(self):
        _, hits = run("We shew the model.")
        self.assertEqual(hits, [])

    def test_old_forms_and_names_are_left_alone(self):
        self.assertEqual(run("He healeth and Joses saw heav’n.")[1], [])

    def test_broken_word_is_joined(self):
        out, _ = run("A very good exam- ple of the model.", approve=("join",))
        self.assertIn("example", out)

    def test_symbols_are_only_offered_for_scanned_sources(self):
        self.assertTrue([h for h in run("good ^ model")[1] if h.kind == "symbol"])
        self.assertFalse([h for h in run("good ^ model", source="pmc")[1] if h.kind == "symbol"])

    def test_sentence_context(self):
        _, hits = run("The model is good. We saw tbe reader. It was very good.")
        hit = [h for h in hits if h.old == "tbe"][0]
        self.assertEqual((hit.before, hit.after), ("We saw ", " reader."))


class EndToEnd(unittest.TestCase):
    def test_scan_decide_apply_and_undo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = root / "data" / "library"
            library.mkdir(parents=True)
            text = "We saw the traaning model and the model was very good. " * 20
            [(stem, payload)] = sb.build_files("A model", [sb.Block("paragraph", text)])
            (library / f"{stem}.sldc").write_bytes(payload)
            ledger = root / "ledger.sqlite3"
            con = sqlite3.connect(ledger)
            con.execute("CREATE TABLE ledger (ident TEXT, source TEXT, title TEXT, files TEXT, created REAL)")
            con.execute("INSERT INTO ledger VALUES ('x','internet_archive','A model',?,1)", (json.dumps([f"{stem}.sldc"]),))
            con.commit()
            con.close()
            cleaner = Cleaner(root, ledger=ledger)
            cleaner._lexicon = lexicon()
            self.assertEqual(cleaner.scan(progress=lambda _m: None)["scanned"], 1)
            item = cleaner.db.row("SELECT * FROM items WHERE key='word:traaning'")
            self.assertEqual((item["suggestion"], item["total"]), ("training", 20))
            read = lambda: " ".join(b.text for b in sb.read_blocks(next(cleaner.output.glob("*.sldc")).read_bytes())[1])  # noqa: E731
            cleaner.decide(item["id"], "approve")
            cleaner.apply()
            self.assertNotIn("traaning", read())
            cleaner.decide(item["id"], "reset")
            self.assertEqual(cleaner.apply()["quarantined"], 1)    # too many unknown words again: not copied
            self.assertFalse(list(cleaner.output.glob("*.sldc")))
            cleaner.max_unknown = 1.0
            cleaner.apply()
            self.assertIn("traaning", read())
            self.assertEqual((library / f"{stem}.sldc").read_bytes(), payload)   # the original is untouched
            cleaner.db.close()


if __name__ == "__main__":
    unittest.main()
