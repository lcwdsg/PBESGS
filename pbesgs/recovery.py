"""Attribute identity only; no quantized recovery implementation."""

import hashlib

import numpy as np


def arrays_hash(arrays):
    h = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        arr = np.ascontiguousarray(value)
        h.update(name.encode())
        h.update(str(arr.dtype).encode())
        h.update(str(arr.shape).encode())
        h.update(memoryview(arr).cast("B"))
    return h.hexdigest()
