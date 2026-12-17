"""Polite, bounded HTTP: robots.txt, per-host rate limits, jittered backoff, redirect allow-list,
response-size caps, no content-encoding (so no decompression bombs) and https-only by default."""
from __future__ import annotations

import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

USER_AGENT = "SLAI-Scraper/2.4 (research corpus builder; contact: see config)"


class FetchError(RuntimeError):
    def __init__(self, message: str, *, status: int = 0, retryable: bool = False, retry_after: float = 0.0):
        super().__init__(message)
        self.status, self.retryable, self.retry_after = status, retryable, retry_after


class Blocked(FetchError):
    """Refused for policy reasons (robots.txt, host not allowed, scheme, size)."""


class HostUnavailable(FetchError):
    """The host could not be checked just now (robots.txt unreadable). Nothing is wrong with the
    item itself: try it again later."""


@dataclass
class Response:
    url: str
    status: int
    headers: Mapping[str, str]
    body: bytes
    content_type: str = ""


class _Redirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, check, secure):
        self.check, self.secure = check, secure

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        newurl = self.secure(newurl)
        self.check(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class HttpClient:
    def __init__(self, *, allowed_hosts: Iterable[str], user_agent: str = USER_AGENT, min_interval: float = 1.0,
                 timeout: float = 30.0, max_bytes: int = 50_000_000, max_attempts: int = 4,
                 respect_robots: bool = True, allow_http_hosts: Iterable[str] = (), sleep=time.sleep,
                 clock=time.monotonic, robots_retry_s: float = 600.0):
        self.allowed = {h.lower() for h in allowed_hosts}
        self.ua, self.min_interval, self.timeout = user_agent, float(min_interval), timeout
        self.max_bytes, self.max_attempts = int(max_bytes), int(max_attempts)
        self.respect_robots = respect_robots
        self.http_ok = {h.lower() for h in allow_http_hosts}
        self._sleep, self._clock = sleep, clock
        self._last: dict[str, float] = {}
        self._robots: dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}
        self._crawl_delay: dict[str, float] = {}
        self._lock = threading.Lock()
        self.robots_retry_s = float(robots_retry_s)
        self._robots_failed: dict[str, float] = {}
        self._opener = urllib.request.build_opener(_Redirects(self._check_url, self._secure))
        self.requests = 0
        self.robots_note: dict[str, str] = {}

    # -- policy ---------------------------------------------------------------------------
    def _secure(self, url: str) -> str:
        """Follow a redirect to plain http over https instead (never the other way round)."""
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "http" or (parts.hostname or "").lower() in self.http_ok:
            return url
        netloc = parts.netloc[:-3] if parts.netloc.endswith(":80") else parts.netloc
        return urllib.parse.urlunsplit(("https", netloc, parts.path, parts.query, parts.fragment))

    def _check_url(self, url: str) -> urllib.parse.SplitResult:
        parts = urllib.parse.urlsplit(url)
        host = (parts.hostname or "").lower()
        if parts.scheme != "https" and not (parts.scheme == "http" and host in self.http_ok):
            raise Blocked(f"scheme {parts.scheme!r} not allowed for {host}")
        if not any(host == a or host.endswith("." + a) for a in self.allowed):
            raise Blocked(f"host {host} is not on the allow-list")
        if parts.username or parts.password:
            raise Blocked("credentials in URL")
        return parts

    def robots_allows(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        parts = urllib.parse.urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            if self._clock() < self._robots_failed.get(origin, float("-inf")):
                return False
            rp = urllib.robotparser.RobotFileParser()
            try:
                resp = self._get(origin + "/robots.txt", cap=512_000, attempts=2)
            except FetchError as exc:
                # 404/410 = no robots file = allowed. Any other failure keeps us out (fail closed),
                # but only for a while: one bad moment must not shut a host out for the whole run.
                if exc.status not in (404, 410):
                    self._robots_failed[origin] = self._clock() + self.robots_retry_s
                    self.robots_note[origin] = f"robots.txt could not be read (HTTP {exc.status or 'network error'}: {exc}); failing closed"
                    return False
                self._robots[origin] = None
            else:
                rp.parse(resp.body.decode("utf-8", "replace").splitlines())
                self._robots[origin] = rp
                delay = rp.crawl_delay(self.ua)
                if delay:
                    self._crawl_delay[parts.netloc] = float(delay)
            self._robots_failed.pop(origin, None)
            self.robots_note.pop(origin, None)
        rp = self._robots[origin]
        return True if rp is None else rp.can_fetch(self.ua, url)

    def _wait(self, host: str) -> None:
        with self._lock:
            interval = max(self.min_interval, self._crawl_delay.get(host, 0.0))
            now = self._clock()
            due = self._last.get(host, 0.0) + interval
            wait = max(0.0, due - now)
            self._last[host] = max(now, due) + random.uniform(0, 0.1 * interval)
        if wait:
            self._sleep(wait)

    # -- transport ------------------------------------------------------------------------
    def _get(self, url: str, *, cap: Optional[int] = None, attempts: Optional[int] = None,
             headers: Optional[Mapping[str, str]] = None) -> Response:
        parts = self._check_url(url)
        cap = self.max_bytes if cap is None else cap
        last: Optional[FetchError] = None
        for attempt in range(attempts or self.max_attempts):
            self._wait(parts.netloc)
            self.requests += 1
            req = urllib.request.Request(url, headers={"User-Agent": self.ua, "Accept-Encoding": "identity",
                                                       **(headers or {})})
            try:
                with self._opener.open(req, timeout=self.timeout) as resp:
                    declared = resp.headers.get("Content-Length")
                    if declared and declared.isdigit() and int(declared) > cap:
                        raise Blocked(f"response of {declared} bytes exceeds cap {cap}")
                    if resp.headers.get("Content-Encoding", "identity").lower() not in ("identity", ""):
                        raise Blocked("unexpected content-encoding")
                    chunks, total = [], 0
                    while True:
                        chunk = resp.read(1 << 16)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > cap:
                            raise Blocked(f"response exceeds cap {cap}")
                        chunks.append(chunk)
                    return Response(resp.geturl(), resp.status, dict(resp.headers), b"".join(chunks),
                                    resp.headers.get_content_type())
            except Blocked:
                raise
            except urllib.error.HTTPError as exc:
                retry = exc.code in (408, 425, 429, 500, 502, 503, 504)
                after = 0.0
                ra = exc.headers.get("Retry-After") if exc.headers else None
                if ra and ra.isdigit():
                    after = min(float(ra), 600.0)
                last = FetchError(f"HTTP {exc.code} for {url}", status=exc.code, retryable=retry, retry_after=after)
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last = FetchError(f"network error for {url}: {exc}", retryable=True)
            if not last.retryable or attempt + 1 >= (attempts or self.max_attempts):
                raise last
            self._sleep(max(last.retry_after, min(60.0, (2 ** attempt) * random.uniform(0.5, 1.5))))
        raise last or FetchError("unreachable")

    def get(self, url: str, *, cap: Optional[int] = None, headers: Optional[Mapping[str, str]] = None) -> Response:
        self._check_url(url)
        if not self.robots_allows(url):
            parts = urllib.parse.urlsplit(url)
            note = self.robots_note.get(f"{parts.scheme}://{parts.netloc}")
            if note:  # unreadable, not refused
                raise HostUnavailable(note, retryable=True)
            raise Blocked(f"robots.txt disallows {url}")
        return self._get(url, cap=cap, headers=headers)
