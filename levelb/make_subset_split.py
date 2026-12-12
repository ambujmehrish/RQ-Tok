#!/usr/bin/env python3
"""Write a class-subset split for the reduced cross-family recipe.

    python -m levelb.make_subset_split --data $R/imagenet256 --every 10 --out split_in100.npz

Keeps the rows of ``split_seed0.npz`` (train and held-out alike) whose label is in the
subset; the subset is every ``--every``-th class (0, 10, ..., 990 for 100 classes): fixed,
reproducible, and spread over the whole label hierarchy. Records the classes in the file.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np


def subset_split(root: pathlib.Path, every: int) -> dict:
    base = np.load(root / "split_seed0.npz")
    lab = np.load(root / "labels_train.npy", mmap_mode="r")
    classes = np.arange(0, 1000, every, dtype=np.int64)
    keep = np.zeros(1000, dtype=bool)
    keep[classes] = True
    out = {}
    for name in ("train", "heldout"):
        rows = np.asarray(base[name])
        out[name] = rows[keep[np.asarray(lab[rows], dtype=np.int64)]]
    out["classes"] = classes
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--out", default="split_in100.npz", help="file name inside --data")
    args = ap.parse_args()
    root = pathlib.Path(args.data)
    s = subset_split(root, args.every)
    if (root / args.out).exists():
        old = np.load(root / args.out)
        if not all(np.array_equal(old[k], s[k]) for k in s):
            raise SystemExit(f"{root / args.out} exists with different content")
        print(f"{root / args.out} already up to date")
        return
    np.savez(root / args.out, **s, every=args.every)
    print(json.dumps({"classes": len(s["classes"]), "train": len(s["train"]),
                      "heldout": len(s["heldout"]), "out": str(root / args.out)}))  # fmt: skip


if __name__ == "__main__":
    main()
