import hashlib
import json
import os
from pathlib import Path
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def array_digest(array):
    array=np.ascontiguousarray(array)
    h=hashlib.sha256()
    h.update(json.dumps(dict(dtype=array.dtype.str,shape=list(array.shape)),sort_keys=True).encode())
    if array.size:
        h.update(memoryview(array).cast('B'))
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)
    temporary=path.with_name(path.name+'.writing')
    temporary.write_text(json.dumps(value, indent=2, default=convert, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary,path)
