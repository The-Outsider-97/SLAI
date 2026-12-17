"""Packages made to hurt the reader. Whatever is wrong with the bytes, the answer is an SPT error, promptly, and never a stray exception,
a hang, a file written outside the package or an unbounded allocation. The fuzz here is seeded and bounded: the same mutations every run."""
from __future__ import annotations

import hashlib
import io
import json
import random
import stat
import time
import zipfile

import pytest

from src.utils.presentation_formats.spt_container import loads_package
from src.utils.presentation_formats.spt_types import Limits
from src.utils.presentation_formats.utils.spt_errors import IntegrityError, ResourceLimitError, SchemaError, SecurityError, SPTError, UnsupportedFeatureError
from src.utils.spt import SPTDocument

TIME_LIMIT = 5.0


def good():
    doc = SPTDocument.new("adversarial")
    doc.add_slide("Second")
    return doc.dumps()


def parts_of(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return {i.filename: z.read(i.filename) for i in z.infolist()}


def inventory(parts):
    manifest = json.loads(parts["manifest.json"])
    manifest["parts"] = [{"path": n, "length": len(b), "sha256": hashlib.sha256(b).hexdigest()} for n, b in sorted(parts.items()) if n not in ("mimetype", "manifest.json")]
    parts["manifest.json"] = json.dumps(manifest).encode()
    return parts


def pack(parts, *, extra=(), compress=zipfile.ZIP_DEFLATED, order=None, fix_inventory=True):
    """Build a package from named byte parts. ``extra`` is (ZipInfo-or-name, bytes) pairs written after, with no inventory entry."""
    parts = dict(parts)
    if fix_inventory:
        parts = inventory(parts)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name in order or sorted(parts, key=lambda n: (n != "mimetype", n != "manifest.json", n)):
            z.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), parts[name], compress_type=zipfile.ZIP_STORED if name == "mimetype" else compress)
        for info, data in extra:
            z.writestr(info, data)
    return out.getvalue()


def refused(raw, *kinds, **kw):
    started = time.perf_counter()
    with pytest.raises(kinds or SPTError):
        loads_package(raw, **kw)
    assert time.perf_counter() - started < TIME_LIMIT


# ------------------------------------------------------------------------------------------------ member names and kinds
@pytest.mark.parametrize("name", [
    "../escape", "/etc/passwd", "a/../../b", "slides/../x.json", "C:/Windows/x", "C:\\x", "..\\x", "a\\b", "a//b", "./x", "x/.", "",
    "name\x00.json", "tab\t.json", "new\nline.json", "x" * 5000, "slides/\u202ejson.exe", " lead.json",
])
def test_unsafe_member_names_are_security_errors(name):
    info = zipfile.ZipInfo("placeholder", (1980, 1, 1, 0, 0, 0))
    info.filename = name
    refused(pack(parts_of(good()), extra=[(info, b"x")], fix_inventory=True), SecurityError, SchemaError, IntegrityError)


def test_a_symbolic_link_member_is_refused():
    info = zipfile.ZipInfo("slides/link.json", (1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    refused(pack(parts_of(good()), extra=[(info, b"../../etc/passwd")]), SecurityError)


def test_a_directory_member_and_an_encrypted_member_are_refused():
    info = zipfile.ZipInfo("slides/", (1980, 1, 1, 0, 0, 0))
    refused(pack(parts_of(good()), extra=[(info, b"")]), SecurityError, SchemaError, IntegrityError)
    raw = bytearray(pack(parts_of(good())))
    # set the encryption bit in the first central directory entry's general purpose flags
    at = raw.index(b"PK\x01\x02") + 8
    raw[at] |= 1
    refused(bytes(raw), SecurityError)


def test_names_that_differ_only_in_case_or_unicode_form_cannot_shadow_a_real_member():
    parts = parts_of(good())
    shadow = {**parts, "Presentation.json": b"{}", "PRESENTATION.JSON": b"{}"}
    started = time.perf_counter()
    try:
        loaded = loads_package(pack(shadow))
    except SPTError:
        return
    assert time.perf_counter() - started < TIME_LIMIT
    assert loaded.document["title"] == "adversarial"                       # if it loads at all, the shadows were not what was read
    assert "Presentation.json" not in loaded.document


@pytest.mark.parametrize("breakage", ["mimetype-last", "mimetype-compressed", "mimetype-wrong", "no-manifest", "no-presentation"])
def test_structural_breakage_is_a_schema_error(breakage):
    parts = parts_of(good())
    if breakage == "mimetype-wrong":
        parts["mimetype"] = b"application/zip"
    if breakage == "no-manifest":
        del parts["manifest.json"]
    if breakage == "no-presentation":
        del parts["presentation.json"]
    order = [n for n in sorted(parts) if n != "mimetype"] + ["mimetype"] if breakage == "mimetype-last" else None
    out = pack(parts, order=order, fix_inventory="no-manifest" not in breakage)
    if breakage == "mimetype-compressed":
        out = out.replace(b"application/vnd.slai.spt+zip", b"application/vnd.slai.spt+zip", 1)
        z = io.BytesIO()
        with zipfile.ZipFile(z, "w") as archive:
            archive.writestr(zipfile.ZipInfo("mimetype", (1980, 1, 1, 0, 0, 0)), parts["mimetype"], compress_type=zipfile.ZIP_DEFLATED)
            for n in sorted(parts):
                if n != "mimetype":
                    archive.writestr(zipfile.ZipInfo(n, (1980, 1, 1, 0, 0, 0)), parts[n], compress_type=zipfile.ZIP_DEFLATED)
        out = z.getvalue()
    refused(out, SchemaError, IntegrityError)


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_compression_methods_other_than_deflate_and_store_are_read_or_refused_cleanly(method):
    parts = parts_of(good())
    try:
        loads_package(pack(parts, compress=method))
    except SPTError:
        pass                                                               # refusing is fine; any other exception is not


# ------------------------------------------------------------------------------------------------ size, ratio, counts, lies
def test_a_zip_bomb_is_stopped_by_the_declared_limits_without_unpacking_it():
    parts = parts_of(good())
    parts["slides/bomb.json"] = b"0" * (40 * 1024 * 1024)                  # a few kilobytes on disk
    raw = pack(parts, fix_inventory=False)
    assert len(raw) < 200_000
    refused(raw, ResourceLimitError, limits=Limits(max_unpacked_bytes=8 * 1024 * 1024))
    refused(raw, ResourceLimitError)                                       # the default ratio rule stops it too


def test_a_member_count_over_the_limit_is_refused_before_any_member_is_read():
    parts = parts_of(good())
    many = {**parts, **{f"slides/n{i}.json": b"{}" for i in range(60)}}
    refused(pack(many, fix_inventory=False), ResourceLimitError, limits=Limits(max_members=20))


def test_an_archive_over_the_size_limit_is_refused_by_length_alone():
    refused(good(), ResourceLimitError, limits=Limits(max_archive_bytes=100))


def test_a_header_that_lies_about_the_size_cannot_make_the_reader_take_more_than_it_declared():
    raw = bytearray(pack(parts_of(good())))
    at = raw.index(b"PK\x01\x02")
    # shrink the declared uncompressed size of the first central entry (offset 24) so it disagrees with the data
    raw[at + 24:at + 28] = (1).to_bytes(4, "little")
    refused(bytes(raw), SPTError)


def test_truncation_at_every_boundary_is_an_spt_error_and_quick():
    raw = pack(parts_of(good()))
    started = time.perf_counter()
    for cut in sorted({0, 1, 3, 4, 21, 22, 30, 100, len(raw) // 2, len(raw) - 23, len(raw) - 22, len(raw) - 1}):
        with pytest.raises(SPTError):
            loads_package(raw[:cut])
    assert time.perf_counter() - started < TIME_LIMIT


def test_a_local_header_that_disagrees_with_the_central_directory_is_an_spt_error():
    raw = bytearray(pack(parts_of(good())))
    raw[raw.index(b"PK\x03\x04", 5) + 26] ^= 0xFF                           # a local file-name length
    refused(bytes(raw), SPTError)


# ------------------------------------------------------------------------------------------------ hostile content
@pytest.mark.parametrize("payload", [
    b"[" * 100_000 + b"]" * 100_000,                  # nesting deep enough to exhaust the parser's recursion
    b'{"a":' * 5000 + b"1" + b"}" * 5000,
    b'{"revision": NaN}', b'{"revision": Infinity}', b'{"revision": -Infinity}',
    b'{"revision": 1e999999}', b'{"a": 1, "a": 2}', b"\xef\xbb\xbf{}", b"\xff\xfe\x00{", b"", b"null", b"[]", b'"text"',
    b'{"revision": ' + b"9" * 400_000 + b"}",
])
def test_hostile_json_in_the_presentation_part_is_an_spt_error(payload):
    parts = parts_of(good())
    parts["presentation.json"] = payload
    refused(pack(parts), SPTError)


def test_a_part_that_does_not_match_its_inventory_is_an_integrity_error():
    parts = inventory(parts_of(good()))
    parts["presentation.json"] = parts["presentation.json"] + b" "
    refused(pack(parts, fix_inventory=False), IntegrityError)
    parts = inventory(parts_of(good()))
    manifest = json.loads(parts["manifest.json"])
    manifest["parts"].append({"path": "slides/ghost.json", "length": 2, "sha256": "0" * 64})
    parts["manifest.json"] = json.dumps(manifest).encode()
    refused(pack(parts, fix_inventory=False), IntegrityError)


def test_a_manifest_that_requires_an_unknown_feature_is_refused_not_guessed_at():
    parts = parts_of(good())
    manifest = json.loads(parts["manifest.json"])
    manifest["requires"] = ["time-travel-v9"]
    parts["manifest.json"] = json.dumps(manifest).encode()
    refused(pack(parts, fix_inventory=False), UnsupportedFeatureError)


# ------------------------------------------------------------------------------------------------ seeded, bounded fuzzing
def mutations(raw, rng):
    data = bytearray(raw)
    kind = rng.choice(["flip", "flips", "truncate", "insert", "delete", "swap", "zero-run", "ff-run", "repeat"])
    n = len(data)
    if kind == "flip":
        data[rng.randrange(n)] ^= 1 << rng.randrange(8)
    elif kind == "flips":
        for _ in range(rng.randint(2, 12)):
            data[rng.randrange(n)] = rng.randrange(256)
    elif kind == "truncate":
        data = data[:rng.randrange(n)]
    elif kind == "insert":
        at = rng.randrange(n); data[at:at] = rng.randbytes(rng.randint(1, 64))
    elif kind == "delete":
        at = rng.randrange(n); del data[at:at + rng.randint(1, 64)]
    elif kind == "swap":
        a, b = sorted((rng.randrange(n), rng.randrange(n)))
        data[a:a + 8], data[b:b + 8] = data[b:b + 8], data[a:a + 8]
    elif kind == "zero-run":
        at = rng.randrange(n); data[at:at + rng.randint(1, 200)] = bytes(min(200, n - at))[:rng.randint(1, 200)]
    elif kind == "ff-run":
        at = rng.randrange(n); span = rng.randint(1, 40); data[at:at + span] = b"\xff" * len(data[at:at + span])
    else:
        at = rng.randrange(n); data += data[at:at + rng.randint(1, 500)]
    return bytes(data)


@pytest.mark.parametrize("seed", range(6))
def test_seeded_mutations_are_opened_or_refused_with_an_spt_error_and_survivors_round_trip(seed):
    rng = random.Random(0x5A7 + seed)
    base = pack(parts_of(good()))
    survivors = 0
    started = time.perf_counter()
    for _ in range(250):
        mutant = mutations(base, rng)
        try:
            document = SPTDocument.from_bytes(mutant, mode="read")
        except SPTError:
            continue
        survivors += 1
        again = SPTDocument.from_bytes(document.dumps(), mode="read")                 # what opened can be saved and opened again
        assert again.query_slides() == document.query_slides()
    assert time.perf_counter() - started < 60
    assert survivors < 250                                                              # the mutations are doing something
