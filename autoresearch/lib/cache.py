"""Save the output of a blend member. The key covers the code, the options, the seed and every value of the data."""
import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

LIB = Path(__file__).resolve().parent
SRC = LIB.parents[1] / "src/g2f"


def text(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def code_files(path: Path, seen=None) -> set[Path]:
    """The module file and every module of lib that it imports."""
    seen = seen or set()
    if path in seen:
        return seen
    seen.add(path)
    for node in ast.walk(ast.parse(text(path))):
        names = []
        if isinstance(node, ast.ImportFrom):
            names = [(node.module or "").split(".")[-1], *(a.name for a in node.names)]
        for n in names:
            if n and (LIB / f"{n}.py").exists():
                seen |= code_files(LIB / f"{n}.py", seen)
    return seen


def fingerprint(df) -> str:
    if df is None:
        return "none"
    h = hashlib.sha256("|".join(map(str, df.columns)).encode())
    text_columns = {c: str for c in df if not pd.api.types.is_numeric_dtype(df[c])}
    h.update(pd.util.hash_pandas_object(df.astype(text_columns), index=False).to_numpy().tobytes())
    return h.hexdigest()


def cached(fn, frames: list, options: dict, seed=None):
    """fn(*frames, options, seed) -> 1-D array or a list of 1-D arrays."""
    h = hashlib.sha256()
    files = sorted(SRC.rglob("*.py")) + sorted(code_files(Path(fn.__code__.co_filename).resolve()))
    for f in files:
        h.update(text(f))
    h.update(json.dumps([fn.__name__, options, seed, [fingerprint(f) for f in frames]], sort_keys=True).encode())
    folder = Path(os.environ.get("AR_CACHE", LIB.parent / "cache"))
    path = folder / f"{fn.__name__}_{h.hexdigest()[:24]}.npz"
    if path.exists():
        with np.load(path) as z:
            out = [z[k] for k in z.files]
    else:
        out = fn(*frames, options, seed)
        out = [np.asarray(a, float) for a in (out if isinstance(out, (list, tuple)) else [out])]
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, *out)
        os.replace(tmp, path)
    return out if len(out) > 1 else out[0]
