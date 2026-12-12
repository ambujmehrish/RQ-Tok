"""Which train / held-out rows (and which classes) a run uses.

Every stage reads its split through ``load_split``. The default is the full-ImageNet split
``split_seed0.npz`` (the Bifrost-1 protocol). ``LEVELB_SPLIT=<file name>`` selects another
split file in the same data directory, e.g. ``split_in100.npz`` (written by
``levelb.make_subset_split``) for the reduced cross-family recipe: the same rows restricted
to a fixed class subset, which the file records in ``classes``.
"""

from __future__ import annotations

import os
import pathlib

import numpy as np

DEFAULT = "split_seed0.npz"


def split_name() -> str:
    return os.environ.get("LEVELB_SPLIT", "") or DEFAULT


def active_classes(root: str | pathlib.Path):
    """The class subset of the active split, or None for the default (all 1000 classes;
    the default split file is not read, so stages that use no rows need not have it)."""
    if split_name() == DEFAULT:
        return None
    return load_split(root)[2]


def load_split(root: str | pathlib.Path):
    """(train rows, held-out rows, classes or None) of the active split."""
    path = pathlib.Path(root) / split_name()
    if not path.exists():
        raise SystemExit(f"{path} missing (LEVELB_SPLIT={split_name()!r})")
    s = np.load(path)
    classes = np.asarray(s["classes"], dtype=np.int64) if "classes" in s.files else None
    return s["train"], s["heldout"], classes
