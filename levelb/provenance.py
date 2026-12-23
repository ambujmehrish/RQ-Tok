"""Fingerprint and verification stamp of a Level-B data directory.

``levelb.verify_data`` checks a data directory against the real dataset and, when every check
passes, writes ``VERIFIED.json`` into it with a fingerprint of the files it checked.
``require_verified`` is the guard for experiment entry points: it refuses a directory that
has no stamp, whose files no longer match the stamp, or whose backbone is not the one in use.
Only the unit tests may run without a stamp (``ADARQ_ALLOW_STAND_INS=1``, set by conftest).
"""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

from .upstream import stand_ins_allowed

STAMP = "VERIFIED.json"
SAMPLE_ROWS = 64  # rows of the big arrays hashed into the fingerprint, spread over the file


def _sha_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sha_rows(path: pathlib.Path) -> dict:
    arr = np.load(path, mmap_mode="r")
    idx = np.unique(np.linspace(0, len(arr) - 1, min(SAMPLE_ROWS, len(arr))).astype(np.int64))
    h = hashlib.sha256()
    for i in idx:
        h.update(np.ascontiguousarray(arr[int(i)]).tobytes())
    return {"shape": list(arr.shape), "dtype": str(arr.dtype), "rows_sha256": h.hexdigest()}


def backbone_of(meta: dict) -> str | None:
    """The MLLM whose latents the directory holds (full directory: ``vlm``; cross-family
    directory: ``backbone``)."""
    return meta.get("backbone") or meta.get("vlm")


def fingerprint(root: str | pathlib.Path) -> dict:
    """What identifies the data a run reads: small files in full, big arrays by shape and a
    fixed sample of rows."""
    root = pathlib.Path(root)
    meta = json.loads((root / "meta.json").read_text())
    return {
        "rows": int(meta["rows"]),
        "backbone": backbone_of(meta),
        "latent_width": int(meta["latent_width"]),
        "class_names_sha256": _sha_file(root / "class_names.json"),
        "labels_sha256": _sha_file(root / "labels_train.npy"),
        "splits": {p.name: _sha_file(p) for p in sorted(root.glob("split_*.npz"))},
        "crops": _sha_rows(root / "crops_train.npy"),
        "latents": _sha_rows(root / "latents_train.npy"),
        "flux_t5": _sha_rows(root / "flux_t5.npy"),
        "flux_pooled": _sha_rows(root / "flux_pooled.npy"),
    }


def stamp(root: str | pathlib.Path, report: dict) -> pathlib.Path:
    """Record a passed verification next to the data it verified."""
    if not report.get("ok"):
        raise ValueError("only a passed verification is stamped")
    path = pathlib.Path(root) / STAMP
    body = {"ok": True, "fingerprint": fingerprint(root), "checks": report["checks"],
            "args": report.get("args")}  # fmt: skip
    path.write_text(json.dumps(body, indent=1, default=str))
    return path


def require_verified(root: str | pathlib.Path, vlm: str | None = None) -> dict:
    """The fingerprint of a verified data directory, or SystemExit.

    ``vlm``: the MLLM the caller is about to use; it must be the directory's backbone."""
    root = pathlib.Path(root)
    if stand_ins_allowed():  # unit tests only (conftest); refused inside a SLURM job
        return {"unit_test": True}
    path = root / STAMP
    if not path.is_file():
        raise SystemExit(
            f"{root} has not been verified against the real dataset: run "
            "scripts/levelb/verify_data.sbatch (levelb.verify_data) first"
        )
    saved = json.loads(path.read_text())
    now = fingerprint(root)
    if saved.get("ok") is not True or saved.get("fingerprint") != now:
        old = saved.get("fingerprint") or {}
        changed = sorted(k for k in now if old.get(k) != now[k])
        raise SystemExit(
            f"{root} changed since it was verified ({', '.join(changed)}): verify again"
        )
    if vlm is not None and now["backbone"] != vlm:
        raise SystemExit(
            f"{root} holds the latents of {now['backbone']!r}, not of the model in use ({vlm!r})"
        )
    return now
