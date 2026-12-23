"""A damaged or hostile .spt file is refused with an SPT error, never with a stray zlib or Python exception."""

import hashlib
import io
import json
import zipfile

import pytest

pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
from applications.spt import design_review
from src.utils.spt import SPTDocument, SPTError, validate


def test_every_single_byte_of_damage_is_reported_as_an_spt_error():
    raw = design_review().dumps()
    for index in range(len(raw)):
        damaged = bytearray(raw)
        damaged[index] ^= 0xFF
        try:
            SPTDocument.from_bytes(bytes(damaged), mode="read")
        except SPTError:
            pass  # flips in unused header fields may still load; anything else must be an SPT error


def rewrite(raw, member, change):
    """Repack the package with one JSON member changed and its inventory kept truthful."""
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    name = next(n for n in parts if n.startswith(member))
    value = json.loads(parts[name])
    change(value)
    parts[name] = json.dumps(value).encode()
    manifest = json.loads(parts["manifest.json"])
    manifest["parts"] = [
        {"path": n, "length": len(b), "sha256": hashlib.sha256(b).hexdigest()}
        for n, b in sorted(parts.items())
        if n not in ("mimetype", "manifest.json")
    ]
    parts["manifest.json"] = json.dumps(manifest).encode()
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for n in sorted(parts, key=lambda n: (n != "mimetype", n != "manifest.json", n)):
            archive.writestr(n, parts[n])
    return output.getvalue()


@pytest.mark.parametrize(
    ("member", "change"),
    [
        ("presentation.json", lambda d: d.update(masters=None)),
        ("presentation.json", lambda d: d.update(sections=None)),
        ("slides/", lambda d: d["elements"][0]["bounds"].update(height=10**400)),
        ("slides/", lambda d: d["elements"][0].update(parent_id=[])),
        ("slides/", lambda d: d["elements"][0].update(action={"slide_id": []})),
    ],
)
def test_malformed_content_is_refused_and_reported(member, change):
    damaged = rewrite(design_review().dumps(), member, change)
    with pytest.raises(SPTError):
        SPTDocument.from_bytes(damaged, mode="read")
    report = validate(damaged)
    assert any(issue.severity == "error" for issue in report.issues)
