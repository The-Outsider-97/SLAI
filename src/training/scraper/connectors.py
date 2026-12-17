"""Source connectors. Each yields ``Candidate`` records (discovery) and fetches the full text
(retrieval); licence is decided from *source metadata*, never guessed from the text.

Licence classes:  ``public-domain``, ``cc0``, ``pdm``, ``us-gov`` (default-allowed) and
``cc-by``, ``cc-by-sa`` (attribution required: implemented but disabled unless the operator
opts in, because exported documents hold only title + content). ``unknown`` is never collected.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Iterator, Optional

from .net import HttpClient, FetchError

DEFAULT_ALLOWED = ("public-domain", "cc0", "pdm", "us-gov")
ATTRIBUTION = ("cc-by", "cc-by-sa")


@dataclass
class Candidate:
    source: str
    ident: str            # stable source-native identifier (e.g. gutenberg:84)
    title: str
    url: str
    fmt: str              # html|txt|xml|epub|pdf|md
    license: str          # licence class above
    license_url: str = ""
    language: str = "en"
    attribution: str = ""  # author/credit string kept in the ledger, never in the .sldc
    meta: dict = field(default_factory=dict)
    alt_urls: tuple = ()


class Deferred(Exception):
    """An item cannot be fetched yet (not a failure); retry after ``delay`` seconds."""

    def __init__(self, message: str, delay: float):
        super().__init__(message)
        self.delay = delay


def ncbi_peak_wait(now: float) -> float:
    """Seconds until NCBI's peak hours end, or 0 outside them. NCBI asks that scripts making more
    than 100 requests avoid Monday-Friday 05:00-21:00 US Eastern. The US daylight-saving rule is
    applied here because Windows Python often has no time-zone database."""
    utc = datetime.fromtimestamp(now, timezone.utc)

    def sunday(month: int, nth: int, hour: int) -> datetime:
        first = datetime(utc.year, month, 1, tzinfo=timezone.utc)
        return first + timedelta(days=(6 - first.weekday()) % 7 + 7 * (nth - 1), hours=hour)

    summer = sunday(3, 2, 7) <= utc < sunday(11, 1, 6)
    eastern = utc - timedelta(hours=4 if summer else 5)
    if eastern.weekday() >= 5 or not 5 <= eastern.hour < 21:
        return 0.0
    return (eastern.replace(hour=21, minute=0, second=0, microsecond=0) - eastern).total_seconds()


def classify_license(value: str) -> str:
    v = (value or "").strip().lower()
    if not v:
        return "unknown"
    if "publicdomain/zero" in v or v in ("cc0", "cc0-1.0", "cc-zero") or "cc0" in v:
        return "cc0"
    if "publicdomain/mark" in v or v in ("pdm", "public domain mark"):
        return "pdm"
    if v in ("public domain", "public-domain", "not_in_copyright", "pd") or "not in copyright" in v:
        return "public-domain"
    if "usgov" in v or "us-gov" in v or v == "us government work":
        return "us-gov"
    m = re.search(r"creativecommons\.org/licenses/(by(?:-sa)?)/", v) or re.fullmatch(r"cc[ -]by(-sa)?(?:[ -]\d\.\d)?", v)
    if m:
        return "cc-by-sa" if "sa" in v.replace("creativecommons", "").split("/licenses/")[-1][:6] or "-sa" in v else "cc-by"
    return "unknown"


class Connector:
    name = "base"
    hosts: tuple = ()
    default_enabled = True
    requires_attribution_optin = False

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self.base = self.config.get("base_url")

    def allowed_hosts(self) -> list[str]:
        extra = []
        if self.base:
            extra.append(urllib.parse.urlsplit(self.base).hostname or "")
        return list(self.hosts) + [h for h in extra if h]

    def discover(self, client: HttpClient, cursor: str, limit: int) -> tuple[list[Candidate], str]:
        raise NotImplementedError

    def fetch(self, client: HttpClient, cand: Candidate) -> bytes:
        last = None
        for url in (cand.url, *cand.alt_urls):
            try:
                return client.get(url).body
            except FetchError as exc:
                last = exc
                if exc.status not in (404, 410):
                    raise
        raise last or FetchError("no URL")


# ------------------------------------------------------------------------------- Gutenberg
class Gutenberg(Connector):
    """Project Gutenberg's own catalogue (``pg_catalog.csv``) and book files on www.gutenberg.org.

    The Gutendex mirror API is deliberately NOT used: its robots.txt disallows ``/books/`` and carries
    an ``ai-train=no`` content signal. Licence: Gutenberg distributes US-public-domain texts; items
    whose own header declares another licence are rejected after download (see pipeline)."""
    name = "gutenberg"
    hosts = ("www.gutenberg.org", "gutenberg.org")
    PAGE = 200

    def parse_catalog(self, csv_text: str, offset: int, limit: int) -> tuple[list[Candidate], str]:
        import csv
        import io
        langs = set(self.config.get("languages", ["en"]))
        base = self.base or "https://www.gutenberg.org"
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        out: list[Candidate] = []
        i = offset
        while i < len(rows) and len(out) < limit:
            r = rows[i]
            i += 1
            ident = (r.get("Text#") or "").strip()
            lang = [x.strip() for x in (r.get("Language") or "").split(";") if x.strip()]
            if not ident.isdigit() or (r.get("Type") or "").strip() != "Text" or len(lang) != 1 or lang[0] not in langs:
                continue
            title = " ".join((r.get("Title") or "").split())
            if not title:
                continue
            out.append(Candidate(self.name, f"gutenberg:{ident}", title, f"{base}/cache/epub/{ident}/pg{ident}.txt", "txt",
                                 "public-domain", "https://www.gutenberg.org/policy/permission.html", lang[0],
                                 " ".join((r.get("Authors") or "").split()), {},
                                 (f"{base}/ebooks/{ident}.txt.utf-8",)))
        return out, str(i) if i < len(rows) else ""

    def discover(self, client, cursor, limit):
        base = self.base or "https://www.gutenberg.org"
        data = client.get(f"{base}/cache/epub/feeds/pg_catalog.csv", cap=60_000_000).body.decode("utf-8", "replace")
        return self.parse_catalog(data, int(cursor or 0), min(limit or self.PAGE, self.PAGE))


# --------------------------------------------------------------------------------- arXiv
class ArXiv(Connector):
    """OAI-PMH ``arXiv`` format (carries the per-paper licence). Only CC0 / PD-compatible licences
    pass the default policy; most arXiv papers have a non-exclusive licence and are skipped."""
    name = "arxiv"
    hosts = ("export.arxiv.org", "arxiv.org")
    NS = {"o": "http://www.openarchives.org/OAI/2.0/", "a": "http://arxiv.org/OAI/arXiv/"}

    def parse(self, xml: bytes) -> tuple[list[Candidate], str]:
        root = ET.fromstring(xml)
        out = []
        for rec in root.iterfind(".//o:record", self.NS):
            meta = rec.find(".//a:arXiv", self.NS)
            if meta is None:
                continue
            g = lambda t: (meta.findtext(f"a:{t}", "", self.NS) or "").strip()
            pid = g("id")
            lic = g("license")
            title = " ".join(g("title").split())
            if not pid or not title:
                continue
            out.append(Candidate(self.name, f"arxiv:{pid}", title, f"https://arxiv.org/pdf/{pid}", "pdf",
                                 classify_license(lic), lic, "en", ""))
        tok = root.find(".//o:resumptionToken", self.NS)
        return out, (tok.text or "").strip() if tok is not None and tok.text else ""

    def discover(self, client, cursor, limit):
        base = self.base or "https://export.arxiv.org"
        if cursor:
            url = f"{base}/oai2?verb=ListRecords&resumptionToken={urllib.parse.quote(cursor)}"
        else:
            url = f"{base}/oai2?verb=ListRecords&metadataPrefix=arXiv&set={self.config.get('set', 'cs')}"
        return self.parse(client.get(url, cap=16_000_000).body)


# ----------------------------------------------------------------------------- Europe PMC
class PMC(Connector):
    """Europe PMC for discovery and full text. Its XML for scanned back issues holds only page
    images, so their OCR text is read from NCBI's PMC OAI-PMH service (``scanned_ocr``)."""
    name = "pmc"
    hosts = ("www.ebi.ac.uk", "pmc.ncbi.nlm.nih.gov")
    requires_attribution_optin = False  # CC0 articles pass by default; CC BY ones are policy-blocked
    clock = staticmethod(time.time)

    def fetch(self, client, cand):
        data = super().fetch(client, cand)
        if not self.config.get("scanned_ocr", True) or b"scanned-page" not in data:
            return data
        if self.config.get("ncbi_off_peak_only", True):
            wait = ncbi_peak_wait(self.clock())
            if wait:
                raise Deferred("scanned article: waiting for NCBI off-peak hours", wait)
        base = self.base or "https://pmc.ncbi.nlm.nih.gov"
        number = cand.ident.rsplit("PMC", 1)[-1]
        record = client.get(f"{base}/api/oai/v1/mh/?verb=GetRecord"
                            f"&identifier=oai:pubmedcentral.nih.gov:{number}&metadataPrefix=pmc").body
        if b"pmc-ocr-text" not in record:
            raise FetchError(f"no OCR text at NCBI for {cand.ident}", status=404)
        return record

    def parse(self, payload: dict) -> tuple[list[Candidate], str]:
        out = []
        for r in payload.get("resultList", {}).get("result", []):
            pmcid = r.get("pmcid")
            if not pmcid or r.get("isOpenAccess") != "Y":
                continue
            lic = classify_license((r.get("license") or "").replace(" ", "-") if (r.get("license") or "").lower().startswith("cc") else r.get("license", ""))
            if (r.get("license") or "").lower().replace(" ", "") == "cc0":
                lic = "cc0"
            elif (r.get("license") or "").lower().startswith("cc by"):
                lic = "cc-by-sa" if "sa" in r["license"].lower() else "cc-by"
            base = self.base or "https://www.ebi.ac.uk"
            out.append(Candidate(self.name, f"pmc:{pmcid}", (r.get("title") or "").strip().rstrip("."),
                                 f"{base}/europepmc/webservices/rest/{pmcid}/fullTextXML", "xml", lic,
                                 r.get("license", ""), "en", r.get("authorString", "")))
        return out, payload.get("nextCursorMark", "")

    def discover(self, client, cursor, limit):
        base = self.base or "https://www.ebi.ac.uk"
        q = urllib.parse.quote(self.config.get("query", "OPEN_ACCESS:y AND LICENSE:cc0"))
        url = (f"{base}/europepmc/webservices/rest/search?query={q}&resultType=core&format=json&pageSize=25"  # "lite" records carry no licence field; "core" does
               f"&cursorMark={urllib.parse.quote(cursor or '*')}")
        cands, nxt = self.parse(json.loads(client.get(url, cap=8_000_000).body))
        return cands, nxt


# ------------------------------------------------------------------------- Internet Archive
class InternetArchive(Connector):
    """Verified reuse only: licence URL must be CC0/PDM or the item must carry
    ``possible-copyright-status: NOT_IN_COPYRIGHT``."""
    name = "internet_archive"
    hosts = ("archive.org",)

    def parse(self, payload: dict) -> list[Candidate]:
        out = []
        for d in payload.get("items", []):
            lic = classify_license(d.get("licenseurl", "")) if d.get("licenseurl") else \
                classify_license(d.get("possible-copyright-status", ""))
            ident = d.get("identifier")
            if not ident:
                continue
            base = self.base or "https://archive.org"
            out.append(Candidate(self.name, f"ia:{ident}", (d.get("title") or ident).strip(),
                                 f"{base}/download/{ident}/{ident}_djvu.txt", "txt", lic,
                                 d.get("licenseurl") or d.get("possible-copyright-status", ""),
                                 (d.get("language") or ["en"])[0] if isinstance(d.get("language"), list) else "en",
                                 "; ".join(d["creator"]) if isinstance(d.get("creator"), list) else d.get("creator", "")))
        return out

    def discover(self, client, cursor, limit):
        """The cursor-based scrape API: ``advancedsearch.php`` stops at 10,000 results."""
        base = self.base or "https://archive.org"
        if cursor.isdigit():  # page number stored by the old paging code: start again (known items are skipped)
            cursor = ""
        q = self.config.get("query", "mediatype:texts AND possible-copyright-status:NOT_IN_COPYRIGHT AND language:eng")
        url = (f"{base}/services/search/v1/scrape?q={urllib.parse.quote(q)}"
               "&fields=identifier,title,creator,language,licenseurl,possible-copyright-status&count=100")  # 100 is the minimum
        if cursor:
            url += f"&cursor={urllib.parse.quote(cursor)}"
        payload = json.loads(client.get(url, cap=8_000_000).body)
        if "items" not in payload:  # an error body must not look like the end of the results
            raise ValueError(f"unexpected scrape response: {str(payload)[:150]}")
        return self.parse(payload), payload.get("cursor", "")


# ------------------------------------------------------------------------------ URL lists
class UrlList(Connector):
    """Operator-curated URLs (government/open-data pages, OER). Licence is declared per list in the
    config and is the operator's assertion; ``unknown`` lists are refused."""
    name = "url_list"

    def allowed_hosts(self):
        hosts = []
        for lst in self.config.get("lists", []):
            for u in lst.get("urls", []):
                h = urllib.parse.urlsplit(u).hostname
                if h:
                    hosts.append(h)
        return hosts

    def discover(self, client, cursor, limit):
        cands = []
        for lst in self.config.get("lists", []):
            lic = classify_license(lst.get("license", ""))
            for u in lst.get("urls", []):
                ext = u.rsplit(".", 1)[-1].lower().split("?")[0]
                fmt = ext if ext in ("pdf", "txt", "md", "xml", "epub") else "html"
                cands.append(Candidate(self.name, "url:" + u, lst.get("title_hint", "") or u, u, fmt, lic,
                                       lst.get("license_url", ""), lst.get("language", "en"), lst.get("attribution", "")))
        return cands, ""


# -------------------------------------------------------------------------------- Wikimedia
class Wikimedia(Connector):
    """Wikipedia / Wikisource / Wikibooks through the MediaWiki API. CC BY-SA, so disabled by
    default (``default_enabled = False``) and policy-blocked until the operator accepts the
    attribution ledger."""
    name = "wikimedia"
    default_enabled = False
    requires_attribution_optin = True

    def allowed_hosts(self):
        return [f"{p}.org" for p in ("wikipedia", "wikisource", "wikibooks")] + super().allowed_hosts()

    def parse(self, payload: dict, host: str) -> tuple[list[Candidate], str]:
        out = []
        for page in (payload.get("query", {}).get("pages", {}) or {}).values():
            text = page.get("extract")
            if text and page.get("title"):
                url = f"https://{host}/wiki/{urllib.parse.quote(page['title'].replace(' ', '_'))}"
                out.append(Candidate(self.name, f"wikimedia:{host}:{page['pageid']}", page["title"], url, "txt",
                                     "cc-by-sa", "https://creativecommons.org/licenses/by-sa/4.0/", "en",
                                     "Wikimedia contributors", {"inline_text": text}))
        nxt = payload.get("continue", {}).get("gcontinue", "")
        return out, nxt

    def discover(self, client, cursor, limit):
        host = self.config.get("host", "en.wikipedia.org")
        base = self.base or f"https://{host}"
        url = (f"{base}/w/api.php?action=query&generator=allpages&gaplimit=20&gapnamespace=0&prop=extracts"
               f"&explaintext=1&exlimit=20&format=json&gapcontinue={urllib.parse.quote(cursor)}")
        return self.parse(json.loads(client.get(url, cap=8_000_000).body), host)

    def fetch(self, client, cand):
        return cand.meta["inline_text"].encode("utf-8")


REGISTRY = {c.name: c for c in (Gutenberg, ArXiv, PMC, InternetArchive, UrlList, Wikimedia)}


def license_allowed(license_class: str, *, allowed: tuple = DEFAULT_ALLOWED, accept_attribution_ledger: bool = False) -> tuple[bool, str]:
    if license_class in ATTRIBUTION:
        if accept_attribution_ledger and license_class in allowed:
            return True, "attribution ledger accepted"
        return False, f"{license_class} requires attribution that title-and-content-only documents cannot carry"
    if license_class in allowed:
        return True, "allowed licence"
    return False, f"licence {license_class!r} is not verified as reusable"
