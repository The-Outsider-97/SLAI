from __future__ import annotations

import io
import zipfile

import pytest

from src.utils.presentation_formats.spt_container import loads_package
from src.utils.presentation_formats.utils.spt_errors import SecurityError
from src.utils.spt import SPTDocument


def test_loads_package_rejected(subtests):
    with subtests.test("duplicate zip member is rejected"):
        raw = SPTDocument.new("security").dumps()
        original = zipfile.ZipFile(io.BytesIO(raw))
        output = io.BytesIO()
        with original, zipfile.ZipFile(output, "w") as archive:
            for info in original.infolist(): archive.writestr(info, original.read(info.filename))
            archive.writestr("presentation.json", b"{}")
        with pytest.raises(SecurityError):
            loads_package(output.getvalue())
    with subtests.test("archive traversal is rejected"):
        raw = SPTDocument.new("security").dumps()
        original = zipfile.ZipFile(io.BytesIO(raw))
        output = io.BytesIO()
        with original, zipfile.ZipFile(output, "w") as archive:
            for info in original.infolist(): archive.writestr(info, original.read(info.filename))
            archive.writestr("../escape", b"bad")
        with pytest.raises(SecurityError):
            loads_package(output.getvalue())
