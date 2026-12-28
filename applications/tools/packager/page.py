"""Does the packaged page look the way it should? Loads it and everything it links to, as a browser would.

A missing stylesheet does not break a feature, so using the features cannot find it: the page then simply shows without its colours and fonts. This
follows every link of the page, its stylesheets and its scripts, and checks that each colour or size name (``var(--name)``) is defined somewhere."""
from __future__ import annotations

import http.client
import re
from urllib.parse import urljoin, urlsplit

from .core import PackagingError

HTML_LINK = re.compile(r"""<(?:link|script|img)\b[^>]*?\b(?:href|src|data-logo)=["']([^"']+)["'][^>]*>""", re.I)
DATA_LOGO = re.compile(r"""\bdata-logo=["']([^"']+)["']""")
CSS_LINK = re.compile(r"""@import\s+(?:url\()?["']?([^"')\s;]+)|url\(\s*["']?([^"')]+)["']?\s*\)""")
JS_LINK = re.compile(r"""^\s*(?:import|export)\b[^"'`;]*?["'](\.{0,2}/[\w./-]+)["']|\bimport\(\s*["'](\.{0,2}/[\w./-]+)["']\s*\)""", re.M)
USED = re.compile(r"var\(\s*(--[\w-]+)\s*\)")                              # with a fallback, var(--x, red), a missing name is harmless
SET_LATER = {"--icon"}                                      # tools/web/src/icons.ts sets it on each icon it draws; pages without such icons never use it
DEFINED = re.compile(r"(--[\w-]+)[\"']?\s*[:,]")


def check_page(port: int, token: str) -> str:
    """Raise if anything the page needs is missing; return a line saying what was found."""
    cookie = ""

    def get(path: str) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("GET", path, headers={"Cookie": cookie} if cookie else {})
        response = conn.getresponse()
        out = response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
        conn.close()
        return out

    status, headers, _ = get(f"/?token={token}")
    cookie = headers.get("set-cookie", "").split(";")[0]
    waiting, seen, problems, styles, scripts, sheets = ["/"], set(), [], "", "", 0
    while waiting:
        path = waiting.pop()
        if path in seen:
            continue
        seen.add(path)
        status, headers, body = get(path)
        if status != 200 or not body:
            problems.append(f"{path} is not in the package (answer {status})")
            continue
        kind, text = headers.get("content-type", ""), body.decode("utf-8", "replace")
        if "html" in kind:
            links = [*HTML_LINK.findall(text), *DATA_LOGO.findall(text)]
            styles += text
        elif "css" in kind:
            links = [a or b for a, b in CSS_LINK.findall(text)]
            styles, sheets = styles + text, sheets + 1
        elif "javascript" in kind:
            links = [a or b for a, b in JS_LINK.findall(text)]
            scripts += text
        else:
            continue
        for link in links:
            if not link.startswith(("data:", "#", "blob:", "http:", "https:", "node:")):
                waiting.append(urlsplit(urljoin(path, link)).path)
    names = set(DEFINED.findall(styles)) | set(DEFINED.findall(scripts))
    undefined = sorted(set(USED.findall(styles)) - names - SET_LATER)
    if undefined:
        problems.append(f"the page uses styles that no stylesheet defines: {', '.join(undefined[:8])}" + (f" and {len(undefined) - 8} more" if len(undefined) > 8 else ""))
    if problems:
        raise PackagingError("the page would not look right:\n  " + "\n  ".join(problems))
    return f"the page and all {len(seen) - 1} files it links to are there, and its {sheets} stylesheets define every colour and size they use"
