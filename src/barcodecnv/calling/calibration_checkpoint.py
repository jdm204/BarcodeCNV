"""Atomic, input-bound objective caches for restarting expensive calibration."""

import hashlib
import json
import os
import tempfile
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np


def fingerprint(*values):
    digest = hashlib.sha256()
    # v2 fixes reference-scatter estimation to follow genomic markers, not gene
    # identifiers. Do not reuse objective values from the previous calculation.
    digest.update(b"barcodecnv-calibration-objective-v2")

    def add(value):
        digest.update(type(value).__qualname__.encode())
        if isinstance(value, np.ndarray):
            digest.update(str((value.shape, value.dtype.str)).encode())
            if value.size:
                digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
        elif is_dataclass(value):
            for field in fields(value):
                if field.name in {"calibration_checkpoint", "likelihood_threads"}:
                    continue
                add(field.name)
                add(getattr(value, field.name))
        elif isinstance(value, (tuple, list)):
            for item in value:
                add(item)
        else:
            digest.update(repr(value).encode())
        digest.update(b"\0")

    for value in values:
        add(value)
    return digest.hexdigest()


class ObjectiveCheckpoint:
    def __init__(self, path, key):
        self.path = Path(path)
        self.key = key
        self.records = []
        if self.path.exists():
            saved = json.loads(self.path.read_text())
            if saved.get("schema") != 1 or saved.get("fingerprint") != key:
                raise ValueError(
                    "calibration checkpoint does not match inputs, model or fitting options"
                )
            self.records = saved["evaluations"]
            if any(len(r) != 3 or not np.isfinite(r).all() for r in self.records):
                raise ValueError("invalid calibration checkpoint evaluations")

    def save(self, records, *, status="running", fit=None):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            schema=1, fingerprint=self.key, status=status, evaluations=records, fit=fit
        )
        temp = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=self.path.parent,
                prefix=self.path.name + ".",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temp = Path(stream.name)
                json.dump(payload, stream, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self.path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
