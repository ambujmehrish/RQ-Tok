"""The reduced cross-family recipe's class subset: one split file selected by LEVELB_SPLIT,
read by every stage."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from levelb import make_subset_split as mss
from levelb import splits
from levelb.class_accuracy import heldout_rows
from levelb.sample import random_other_classes
from levelb.train_branch import LatentData

from .test_bifrost_build import tiny_vlm  # noqa: F401  (fixture)
from .test_controlnet import tiny_flux, transformer  # noqa: F401  (fixtures)
from .test_train_branch import _data


def _subset_data(tmp_path, n=200):
    root = tmp_path / "data"
    root.mkdir()
    _data(root, n=n)
    lab = (np.arange(n) * 7) % 1000  # labels 0, 7, 14, ...: some in the subset, some not
    np.save(root / "labels_train.npy", lab.astype(np.int16))
    return root, lab


def test_subset_split_keeps_only_the_classes(tmp_path, monkeypatch):
    root, lab = _subset_data(tmp_path)
    s = mss.subset_split(root, every=10)
    assert np.array_equal(s["classes"], np.arange(0, 1000, 10))
    base = np.load(root / "split_seed0.npz")
    for name in ("train", "heldout"):
        assert set(s[name]) <= set(base[name])
        assert np.all(lab[s[name]] % 10 == 0)
        assert len(s[name]) == int(np.sum(lab[base[name]] % 10 == 0))
    subprocess.run([sys.executable, "-m", "levelb.make_subset_split", "--data", str(root)],
                   check=True, capture_output=True, text=True)  # fmt: skip
    again = subprocess.run([sys.executable, "-m", "levelb.make_subset_split", "--data",
                            str(root)], check=True, capture_output=True, text=True)  # fmt: skip
    assert "already up to date" in again.stdout

    full = LatentData(root)
    assert full.classes is None and splits.active_classes(root) is None
    monkeypatch.setenv("LEVELB_SPLIT", "split_in100.npz")
    sub = LatentData(root)
    assert np.array_equal(sub.classes, np.arange(0, 1000, 10))
    assert np.array_equal(sub.train, s["train"]) and np.array_equal(sub.heldout, s["heldout"])
    monkeypatch.setenv("LEVELB_SPLIT", "nope.npz")
    try:
        LatentData(root)
    except SystemExit as e:
        assert "nope.npz" in str(e)
    else:
        raise AssertionError("a missing split file must raise")


def test_heldout_rows_balanced_over_the_subset(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    _data(root, n=24)
    lab = np.zeros(24, dtype=np.int16)
    lab[:4] = [0, 10, 0, 10]  # held-out rows are 0..3
    np.save(root / "labels_train.npy", lab)
    np.savez(root / "split_two.npz", train=np.arange(4, 24), heldout=np.arange(4),
             classes=np.array([0, 10]))  # fmt: skip
    monkeypatch.setenv("LEVELB_SPLIT", "split_two.npz")
    rows = heldout_rows(root, 4)
    assert sorted(lab[rows].tolist()) == [0, 0, 10, 10]


def test_random_other_classes_stays_in_the_pool():
    names = [f"c{i}" for i in range(1000)]
    pool = np.arange(0, 1000, 10)
    rng = np.random.default_rng(0)
    labels = np.repeat(pool[:5], 40)
    for _ in range(5):
        neg = random_other_classes(names, labels, rng, pool)
        idx = [int(n[1:]) for n in neg]
        assert all(i % 10 == 0 for i in idx)
        assert all(i != int(c) for i, c in zip(idx, labels, strict=True))


def test_sampler_draws_only_subset_classes(tiny_vlm, tiny_flux, transformer, tmp_path):  # noqa: F811
    from .test_sample import _setup

    data, branch, cn = _setup(tmp_path, tiny_vlm, tiny_flux, transformer)
    np.savez(data / "split_in100.npz", train=np.array([0]), heldout=np.array([0]),
             classes=np.arange(0, 1000, 10))  # fmt: skip
    env = dict(os.environ, LEVELB_SPLIT="split_in100.npz")
    out = tmp_path / "s"
    args = [sys.executable, "-m", "levelb.sample", "--arm", "bifrost", "--branch", str(branch),
            "--controlnet", str(cn), "--data", str(data), "--vlm", tiny_vlm, "--flux", tiny_flux,
            "--n", "4", "--seed", "0", "--batch", "2", "--steps", "2", "--res", "32",
            "--device", "cpu", "--out", str(out), "--neg-prompt", "random-class",
            "--cfg-weight", "2.0"]  # fmt: skip
    subprocess.run(args, check=True, capture_output=True, text=True, env=env)
    labels = np.load(out / "shard00of01.npz")["labels"]
    assert len(labels) == 4 and np.all(labels % 10 == 0)
    assert json.loads((out / "shard00of01.json").read_text())["split"] == "split_in100.npz"


def test_val_ref_keeps_only_subset_classes(tmp_path):
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    hf = tmp_path / "hf" / "data"
    hf.mkdir(parents=True)
    rows = []
    for c in range(20):
        for k in range(2):
            buf = io.BytesIO()
            Image.new("RGB", (300, 280), (c * 10, k * 100, 7)).save(buf, format="PNG")
            rows.append({"image": {"bytes": buf.getvalue(), "path": None}, "label": c})
    pq.write_table(pa.Table.from_pylist(rows), hf / "validation-00000-of-00001.parquet")
    np.savez(tmp_path / "split.npz", train=np.array([0]), heldout=np.array([0]),
             classes=np.array([0, 10]))  # fmt: skip
    out = tmp_path / "ref.npz"
    subprocess.run([sys.executable, "-m", "levelb.val_ref", "--imagenet", str(tmp_path / "hf"),
                    "--out", str(out), "--expect", "40", "--workers", "1",
                    "--classes-from", str(tmp_path / "split.npz")],
                   check=True, capture_output=True, text=True)  # fmt: skip
    arr = np.load(out)["arr_0"]
    assert arr.shape == (4, 256, 256, 3)
    assert sorted({int(a[128, 128, 0]) for a in arr}) == [0, 100]  # classes 0 and 10 only
