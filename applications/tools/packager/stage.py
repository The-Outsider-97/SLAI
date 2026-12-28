"""The files the Android app carries, in one archive: the application, its page and the listed SLAI files. Its Python packages come from Chaquopy."""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

from .core import RECORD, App


def stage(app: App, out: Path) -> int:
    """Write ``app.zip`` and its version stamp into ``out``; returns how many files it holds."""
    files = app.files(True)
    files.check()
    content = {path: app.source(path).read_bytes() for path in files.code}
    content.update({rel: source.read_bytes() for rel, source in files.data().items()})
    content[RECORD] = app.record(True)
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with zipfile.ZipFile(out / "app.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for rel in sorted(content):
            digest.update(rel.encode() + b"\0" + str(len(content[rel])).encode() + b"\0" + content[rel])
            archive.writestr(zipfile.ZipInfo(rel, (1980, 1, 1, 0, 0, 0)), content[rel], zipfile.ZIP_DEFLATED)
    (out / "app.version").write_text(digest.hexdigest(), encoding="utf-8")
    return len(content)
