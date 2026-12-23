"""Lossless LearningMemory checkpoint archive compaction and restricted loading."""
from __future__ import annotations

import shutil
from pathlib import Path
from threading import RLock
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import numpy as np
import torch

_LOAD_LOCK = RLock()


def compact_checkpoint(source: Path, target: Path, *, level: int = 6) -> None:
    """Stream a Torch ZIP checkpoint into a smaller, compatible ZIP archive.

    Only the pickle member is compressed: tensor storage members remain stored.
    The caller must pass a distinct, private temporary target and publish it
    atomically only after this function succeeds. No pickle is executed here.
    """
    if type(level) is not int or not 1 <= level <= 9:
        raise ValueError("checkpoint compression level must be between 1 and 9")
    if source.resolve() == target.resolve():
        raise ValueError("source and target must differ")
    with ZipFile(source, "r") as original, ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=level, allowZip64=True) as compact:
        members = original.infolist()
        names = [entry.filename for entry in members]
        if len(set(names)) != len(names) or sum(name.endswith("/data.pkl") for name in names) != 1:
            raise ValueError("invalid Torch checkpoint archive")
        for entry in members:
            method = ZIP_DEFLATED if entry.filename.endswith("/data.pkl") else ZIP_STORED
            info = ZipInfo(entry.filename, date_time=entry.date_time)
            info.compress_type = method
            info.file_size = entry.file_size
            info.external_attr = entry.external_attr
            # Passing a name uses the archive compression level; explicit
            # ZipInfo keeps tensor members uncompressed. Stream both paths.
            output = entry.filename if method == ZIP_DEFLATED else info
            with original.open(entry, "r") as reader, compact.open(output, "w", force_zip64=True) as writer:
                shutil.copyfileobj(reader, writer, length=1024 * 1024)
    with ZipFile(target, "r") as compact:
        if [(i.filename, i.file_size, i.CRC) for i in compact.infolist()] != [(i.filename, i.file_size, i.CRC) for i in members]:
            raise ValueError("checkpoint archive verification failed")
        if compact.testzip() is not None:
            raise ValueError("checkpoint archive CRC verification failed")


def load_checkpoint_restricted(source: Path, *transition_types: type):
    """Load supported legacy NumPy/Transition and tensor states without unsafe fallback.

    This is not a sandbox: accept only trusted, access-controlled local files.
    Unknown object types must be migrated explicitly rather than automatically
    executing arbitrary pickle code. The Torch allowlist is scoped to this call.
    """
    core = getattr(np, "_core", None) or np.core
    reconstruct = core.multiarray._reconstruct
    scalar = core.multiarray.scalar
    dtypes = ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
              "float16", "float32", "float64", "longdouble", "complex64", "complex128", "clongdouble",
              "object", "bytes", "str", "void", "datetime64", "timedelta64")
    allowed = [*transition_types, np.ndarray, np.dtype, set, frozenset]
    allowed.extend({type(np.dtype(name)) for name in dtypes})
    for module in ("numpy.core.multiarray", "numpy._core.multiarray"):
        allowed.extend([(reconstruct, module + "._reconstruct"), (scalar, module + ".scalar")])
    with _LOAD_LOCK:
        # Avoid removing entries already registered by another SLAI component.
        existing = set(torch.serialization.get_safe_globals())
        with torch.serialization.safe_globals([item for item in allowed if item not in existing]):
            return torch.load(source, map_location="cpu", weights_only=True)
