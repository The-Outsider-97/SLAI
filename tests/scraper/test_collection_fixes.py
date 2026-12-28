"""Regression tests for the collection faults found on 10 December 2026. No network is used."""
import json
import tempfile
import unittest
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

from src.training.scraper import extract as ex
from src.training.scraper.connectors import (PMC, Candidate, Deferred, InternetArchive, ncbi_peak_wait)
from src.training.scraper.net import Blocked, FetchError, HostUnavailable, HttpClient, Response
from src.training.scraper.pipeline import Collector, load_config
from src.training.scraper.state import CollectionDB


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc).timestamp()


def cand(ident="pmc:PMC1", source="pmc", title="A Title"):
    return Candidate(source, ident, title, f"https://example.org/{ident}/fullTextXML", "xml", "cc0")


class Stub:
    """Answers every GET from a list of (substring, body) pairs and records the URLs."""

    def __init__(self, *routes):
        self.routes, self.urls = routes, []

    def get(self, url, **_):
        self.urls.append(url)
        for part, body in self.routes:
            if part in url:
                return Response(url, 200, {}, body)
        raise AssertionError(url)


SCANNED = (b'<article><front><article-meta><title-group><article-title>Teeth</article-title></title-group>'
           b'</article-meta></front><body><sec sec-type="scanned-pages"><graphic/></sec></body></article>')
OAI = (b'<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><GetRecord><record><metadata>'
       b'<article xmlns="https://jats.nlm.nih.gov/ns/archiving/1.4/"><front><article-meta><title-group>'
       b'<article-title>Teeth</article-title></title-group></article-meta></front>'
       b'<body><preformat preformat-type="pmc-ocr-text" xml:space="preserve">The enamel organ\nis formed.</preformat>'
       b'</body></article></metadata></record></GetRecord></OAI-PMH>')


class ScannedArticles(unittest.TestCase):
    def test_scanned_articles(self):
        with self.subTest("ocr text is extracted"):
            got = ex.extract_xml(OAI)
            self.assertEqual((got.title, got.text), ("Teeth", "The enamel organ is formed."))
        with self.subTest("scanned article is read from ncbi"):
            client = Stub(("fullTextXML", SCANNED), ("/api/oai/", OAI))
            conn = PMC({"ncbi_off_peak_only": False})
            self.assertEqual(conn.fetch(client, cand("pmc:PMC6951674")), OAI)
            self.assertIn("pubmedcentral.nih.gov:6951674&metadataPrefix=pmc", client.urls[-1])
        with self.subTest("peak hours defer the item"):
            conn = PMC()
            conn.clock = lambda: utc(2026, 12, 10, 15, 0)  # Thursday 10:00 Eastern
            with self.assertRaises(Deferred) as caught:
                conn.fetch(Stub(("fullTextXML", SCANNED)), cand())
            self.assertEqual(caught.exception.delay, 11 * 3600)
        with self.subTest("normal article needs one request"):
            client = Stub(("fullTextXML", b"<article><body><p>Text</p></body></article>"))
            PMC().fetch(client, cand())
            self.assertEqual(len(client.urls), 1)
        with self.subTest("record without text is unavailable"):
            conn = PMC({"ncbi_off_peak_only": False})
            with self.assertRaises(FetchError) as caught:
                conn.fetch(Stub(("fullTextXML", SCANNED), ("/api/oai/", b"<OAI-PMH><error/></OAI-PMH>")), cand())
            self.assertEqual(caught.exception.status, 404)
        with self.subTest("peak window"):
            self.assertEqual(ncbi_peak_wait(utc(2026, 12, 11, 2, 0)), 0)    # Thursday 21:00 Eastern
            self.assertEqual(ncbi_peak_wait(utc(2026, 12, 12, 15, 0)), 0)   # Saturday
            self.assertEqual(ncbi_peak_wait(utc(2026, 12, 10, 10, 0)), 16 * 3600)  # winter: 05:00 Eastern
            self.assertEqual(ncbi_peak_wait(utc(2026, 7, 9, 9, 0)), 16 * 3600)     # summer: 05:00 Eastern


class PersonalData(unittest.TestCase):
    BODY = "It was the best of times, it was the worst of times. " * 100

    def test_personal_data(self):
        with self.subTest("a few addresses in a short paper pass"):
            self.assertFalse(ex.scan(self.BODY + " a@x.org b@x.org c@x.org").reject)
        with self.subTest("dense contact list is still rejected"):
            r = ex.scan(self.BODY + "".join(f" person{i}@x.org" for i in range(5)))
            self.assertTrue(r.reject)
            self.assertIn("email=5", r.reason)
        with self.subTest("author contact details are left out"):
            xml = (b"<article><front><article-meta><author-notes><corresp><p>a@x.org</p></corresp></author-notes>"
                   b"</article-meta></front><body><p>Result.</p></body></article>")
            self.assertEqual(ex.extract_xml(xml).text, "Result.")


class InternetArchivePaging(unittest.TestCase):
    PAGE = json.dumps({"items": [{"identifier": "x1", "title": "One", "possible-copyright-status": "NOT_IN_COPYRIGHT",
                                  "language": "eng"}], "cursor": "abc=="}).encode()

    def test_internet_archive_paging(self):
        with self.subTest("follows the cursor"):
            client = Stub(("scrape", self.PAGE))
            cands, nxt = InternetArchive().discover(client, "", 50)
            self.assertEqual((cands[0].ident, cands[0].license, nxt), ("ia:x1", "public-domain", "abc=="))
            InternetArchive().discover(client, nxt, 50)
            self.assertIn("&cursor=abc%3D%3D", client.urls[-1])
        with self.subTest("old page number starts again"):
            client = Stub(("scrape", self.PAGE))
            InternetArchive().discover(client, "201", 50)
            self.assertNotIn("cursor=", client.urls[-1])
        with self.subTest("error body is not the end"):
            with self.assertRaises(ValueError):
                InternetArchive().discover(Stub(("scrape", b'{"error": "busy"}')), "", 50)


class Robots(unittest.TestCase):
    def client(self, outcomes):
        now = [0.0]
        c = HttpClient(allowed_hosts=["h.org"], min_interval=0, clock=lambda: now[0], sleep=lambda s: None)

        def fake(url, **_):
            if url.endswith("robots.txt"):
                out = outcomes.pop(0)
                if isinstance(out, Exception):
                    raise out
                return Response(url, 200, {}, out)
            return Response(url, 200, {}, b"ok")

        c._get = fake
        return c, now

    def test_robots(self):
        with self.subTest("failure is temporary"):
            c, now = self.client([FetchError("certificate", retryable=True), b""])
            for _ in range(2):  # second call is inside the pause: closed, without asking again
                with self.assertRaises(HostUnavailable):
                    c.get("https://h.org/a")
            now[0] = 601
            self.assertEqual(c.get("https://h.org/a").body, b"ok")
        with self.subTest("a real disallow is still blocked"):
            c, _ = self.client([b"User-agent: *\nDisallow: /"])
            with self.assertRaises(Blocked):
                c.get("https://h.org/a")
        with self.subTest("http redirect is upgraded"):
            c = HttpClient(allowed_hosts=["h.org"])
            self.assertEqual(c._secure("http://h.org:80/a?b=1"), "https://h.org/a?b=1")


class Queue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = CollectionDB(Path(self.tmp.name) / "s.sqlite3")
        self.db.enqueue([cand()], "c")
        self.qid = self.db.next_pending("pmc")[0]
        self.db.mark_working(self.qid)

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def test_retry_returns_to_pending(self):
        self.db.retry_later(self.qid, 0, "HTTP 503")
        self.assertEqual(self.db.queue_summary(), {"pending": 1})

    def test_requeue_is_limited_to_the_source(self):
        self.db.finish(self.qid, "rejected", "quality: too short (0 words)")
        self.assertEqual(self.db.requeue_rejected("quality: too short (0 words)%", "gutenberg"), 0)
        self.assertEqual(self.db.requeue_rejected("quality: too short (0 words)%", "pmc"), 1)


class Pipeline(unittest.TestCase):
    def collector(self, root, conn):
        cfg = load_config(overrides={"agents": {"enabled": False}, "limits": {"min_free_disk_gb": 0}})
        return Collector(cfg, Path(root), connectors={conn.name: conn}, sleep=lambda s: None)

    def test_deferred_item_keeps_its_attempts(self):
        class Later(PMC):
            def fetch(self, client, c):
                raise Deferred("later", 100)

        with tempfile.TemporaryDirectory() as d:
            col = self.collector(d, Later())
            col.db.enqueue([cand()], "c")
            qid, c, _ = col.db.next_pending("pmc")
            col._handle(qid, c, col.connectors["pmc"])
            row = col.db.db.execute("SELECT state,attempts,not_before>0 FROM queue").fetchone()
            self.assertEqual(row, ("pending", 0, 1))
            self.assertEqual((col.session["deferred"], col.session["rejected"]), (1, 0))
            col.close()

    def test_page_of_known_items_does_not_end_the_run(self):
        class Seen(InternetArchive):
            def discover(self, client, cursor, limit):
                return [cand("ia:x1", "internet_archive")], "next"

        with tempfile.TemporaryDirectory() as d:
            col = self.collector(d, Seen())
            col.db.enqueue([cand("ia:x1", "internet_archive")], "c")
            col.db.finish(col.db.next_pending("internet_archive")[0], "done")
            self.assertTrue(col.step())
            col.close()


if __name__ == "__main__":
    unittest.main()
