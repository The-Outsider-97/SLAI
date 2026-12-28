"""What the native package promises, and what it does not.

A ``.spt`` file promises canonical *content*: the same member names in the same order, the same uncompressed bytes, the same
member headers (stamp, mode, storage method, CRC, sizes) and the same manifest, whatever zlib built it. It does not promise the
compressed bytes themselves: those depend on the zlib build (the Linux workspace uses zlib-ng, the author's Windows Python uses
classic zlib), and every reader inflates them. The byte-for-byte check against the original release file therefore runs only
where the runtime's zlib reproduces that file's compressed streams; everywhere else the canonical checks below carry the contract.
"""
import struct
import zipfile
import zlib
from io import BytesIO
from pathlib import Path

import pytest

from src.utils.spt import SPTDocument

LEGACY = Path(__file__).with_name("fixtures").joinpath("legacy-1.0.spt")


def members(raw):
    """Everything about a package except how its members were compressed."""
    with zipfile.ZipFile(BytesIO(raw)) as archive:
        return [
            (i.filename, i.compress_type, i.date_time, i.external_attr, i.create_system, i.CRC, i.file_size, archive.read(i))
            for i in archive.infolist()
        ]


def deflate_streams(raw):
    """The compressed bytes of each member, as stored in the file."""
    streams = {}
    with zipfile.ZipFile(BytesIO(raw)) as archive:
        for info in archive.infolist():
            name_length, extra_length = struct.unpack("<HH", raw[info.header_offset + 26 : info.header_offset + 30])
            start = info.header_offset + 30 + name_length + extra_length
            streams[info.filename] = (info.compress_type, raw[start : start + info.compress_size])
    return streams


def runtime_reproduces_legacy_streams():
    raw = LEGACY.read_bytes()
    with zipfile.ZipFile(BytesIO(raw)) as archive:
        for name, (method, stream) in deflate_streams(raw).items():
            if method == zipfile.ZIP_DEFLATED:
                packer = zlib.compressobj(-1, zlib.DEFLATED, -15)
                if packer.compress(archive.read(name)) + packer.flush() != stream:
                    return False
    return True


def test_read_bytes(subtests):
    with subtests.test("a rewritten legacy package keeps every member and header"):
        raw = LEGACY.read_bytes()
        again = SPTDocument.from_bytes(raw).dumps()
        assert members(again) == members(raw)                     # names, order, headers, CRCs and uncompressed bytes
        assert members(again)[0][:2] == ("mimetype", zipfile.ZIP_STORED)
    with subtests.test("writing is deterministic within a runtime and a second rewrite changes nothing"):
        doc = SPTDocument.from_bytes(LEGACY.read_bytes())
        first = doc.dumps()
        assert doc.dumps() == first
        assert SPTDocument.from_bytes(first).dumps() == first


@pytest.mark.parametrize("level", [1, 6, 9])
def test_readers_do_not_depend_on_which_compressor_made_the_bytes(level):
    raw = LEGACY.read_bytes()
    canonical = SPTDocument.from_bytes(raw).dumps()
    out = BytesIO()
    with zipfile.ZipFile(out, "w") as archive:               # the same members, deflated differently
        for name, method, stamp, mode, system, _crc, _size, data in members(raw):
            item = zipfile.ZipInfo(name, stamp)
            item.compress_type, item.external_attr, item.create_system = method, mode, system
            archive.writestr(item, data, compresslevel=level)
    other = out.getvalue()
    assert SPTDocument.from_bytes(other).dumps() == canonical
    assert members(SPTDocument.from_bytes(other).dumps()) == members(raw)


@pytest.mark.skipif(
    not runtime_reproduces_legacy_streams(),
    reason="this zlib build deflates differently from the one that wrote the legacy fixture; "
    "test_a_rewritten_legacy_package_keeps_every_member_and_header carries the contract here",
)
def test_where_zlib_matches_the_legacy_package_is_rewritten_byte_for_byte():
    raw = LEGACY.read_bytes()
    assert SPTDocument.from_bytes(raw).dumps() == raw
