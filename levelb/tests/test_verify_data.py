"""levelb.verify_data: a data directory is accepted only if it matches its sources."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from levelb import imagenet as inet
from levelb import precompute_backbone as pb
from levelb import verify_data as vd
from levelb.flux_text import bf16_bits

from .test_bifrost_build import tiny_vlm  # noqa: F401  (fixture)
from .test_precompute import _run, tiny_imagenet, tiny_vlm_with_processor  # noqa: F401


def test_neighbour_corr_separates_images_from_noise():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (2, 64, 64, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:64, 0:64]
    smooth = np.stack([np.stack([xx * 3, yy * 3, (xx + yy) * 2], -1)] * 2).astype(np.uint8)
    assert vd.neighbour_corr(noise).max() < 0.1
    assert vd.neighbour_corr(smooth).min() > 0.9
    assert vd.neighbour_corr(np.zeros((1, 8, 8, 3), np.uint8))[0] == 0.0  # constant image


@pytest.fixture()
def full_dir(tiny_imagenet, tiny_vlm_with_processor, tmp_path):  # noqa: F811
    root, _ = tiny_imagenet
    synsets = [f"n{i:08d}" for i in range(1000)]
    body = ", ".join(f'"{s}": "name {i}, alias {i}"' for i, s in enumerate(synsets))
    (root / "classes.py").write_text(
        "from collections import OrderedDict\nIMAGENET2012_CLASSES = OrderedDict({" + body + "})\n"
    )
    out = tmp_path / "pre"
    _run(root, out, tiny_vlm_with_processor)
    inet.save_class_names(inet.class_names(root / "classes.py"), out / "class_names.json")
    np.savez(out / "split_seed0.npz", train=np.array([1, 2]), heldout=np.array([0]), seed=0)
    np.savez(out / "split_sub.npz", train=np.array([1]), heldout=np.array([0]),
             classes=np.array([0, 7]))  # fmt: skip
    (out / "imagenet_provenance.json").write_text("{}")
    return root, out


@pytest.fixture()
def full_dir_with_text(full_dir):
    root, out = full_dir
    np.save(out / "flux_t5.npy", np.zeros((1000, 2), np.uint16))
    np.save(out / "flux_pooled.npy", np.zeros((1000, 2), np.uint16))
    return root, out


def test_stamp_and_guard(full_dir_with_text, tmp_path, monkeypatch):
    """A passed verification stamps the directory; the guard accepts only a stamped,
    unchanged directory whose backbone is the model in use."""
    from levelb import provenance as pv

    root, out = full_dir_with_text
    vlm = json.loads((out / "meta.json").read_text())["vlm"]
    assert pv.require_verified(out) == {"unit_test": True}  # the unit-test switch (conftest)
    monkeypatch.delenv("ADARQ_ALLOW_STAND_INS")
    with pytest.raises(SystemExit, match="has not been verified"):
        pv.require_verified(out, vlm)
    monkeypatch.setenv("ADARQ_ALLOW_STAND_INS", "1")  # the tiny test backbone may load
    assert _verify_full(root, out, tmp_path / "r.json") == 0
    monkeypatch.delenv("ADARQ_ALLOW_STAND_INS")
    saved = json.loads((out / pv.STAMP).read_text())
    assert saved["ok"] and saved["fingerprint"] == pv.fingerprint(out)
    fp = pv.require_verified(out, vlm)
    assert fp["rows"] == 3 and fp["backbone"] == vlm and "split_seed0.npz" in fp["splits"]
    with pytest.raises(SystemExit, match="holds the latents of"):
        pv.require_verified(out, "some/other-model")

    # any change to what was verified invalidates the stamp
    lats = np.load(out / "latents_train.npy")
    np.save(out / "latents_train.npy", bf16_bits(torch.randn(lats.shape)))
    with pytest.raises(SystemExit, match="changed since it was verified .latents"):
        pv.require_verified(out, vlm)
    np.save(out / "latents_train.npy", lats)
    assert pv.require_verified(out, vlm) == fp
    np.savez(out / "split_seed0.npz", train=np.array([0, 2]), heldout=np.array([1]), seed=0)
    with pytest.raises(SystemExit, match="changed since it was verified .splits"):
        pv.require_verified(out, vlm)
    # a failed verification removes the stamp
    monkeypatch.setenv("ADARQ_ALLOW_STAND_INS", "1")
    assert _verify_full(root, out, tmp_path / "r1.json") == 0 and (out / pv.STAMP).exists()
    np.save(out / "latents_train.npy", bf16_bits(torch.randn(lats.shape)))
    assert _verify_full(root, out, tmp_path / "r2.json") == 1
    assert not (out / pv.STAMP).exists()
    with pytest.raises(ValueError, match="only a passed verification"):
        pv.stamp(out, {"ok": False, "checks": []})


def _verify_full(root, out, report):
    return vd.main(["--data", str(out), "--imagenet", str(root), "--out", str(report),
                    "--expect-total", "3", "--n", "3", "--shards", "2", "--batch", "2",
                    "--device", "cpu"])  # fmt: skip


def _failed(report):
    return [c["check"] for c in json.loads(report.read_text())["checks"] if not c["ok"]]


def test_full_directory_is_checked_against_the_dataset(full_dir_with_text, tmp_path):
    root, out = full_dir_with_text
    report = tmp_path / "r.json"
    assert _verify_full(root, out, report) == 0
    rep = json.loads(report.read_text())
    assert rep["ok"] and len(rep["checks"]) >= 9 and not _failed(report)

    # a changed label
    lab = np.load(out / "labels_train.npy")
    np.save(out / "labels_train.npy", np.array([0, 7, 21], dtype=lab.dtype))
    assert _verify_full(root, out, report) == 1
    assert any("labels" in c for c in _failed(report))
    np.save(out / "labels_train.npy", lab)

    # one crop replaced by noise: neither the dataset's image nor a natural image
    crops = np.load(out / "crops_train.npy")
    bad = crops.copy()
    bad[1] = np.random.default_rng(0).integers(0, 255, bad[1].shape, dtype=np.uint8)
    np.save(out / "crops_train.npy", bad)
    assert _verify_full(root, out, report) == 1
    failed = _failed(report)
    assert any(c.startswith("crops = the dataset") for c in failed)
    assert "crops are natural images" in failed
    np.save(out / "crops_train.npy", crops)

    # latents that are not the backbone's
    lats = np.load(out / "latents_train.npy")
    np.save(out / "latents_train.npy", bf16_bits(torch.randn(lats.shape)))
    assert _verify_full(root, out, report) == 1
    assert _failed(report) == ["latents = backbone(stored crops)"]
    np.save(out / "latents_train.npy", lats)

    # class names that are not the dataset's
    names = json.loads((out / "class_names.json").read_text())
    (out / "class_names.json").write_text(json.dumps([f"class {i}" for i in range(1000)]))
    assert _verify_full(root, out, report) == 1
    assert _failed(report) == ["class names = the dataset's classes.py"]
    (out / "class_names.json").write_text(json.dumps(names))

    # a split that overlaps
    np.savez(out / "split_seed0.npz", train=np.array([0, 1, 2]), heldout=np.array([0]), seed=0)
    assert _verify_full(root, out, report) == 1
    assert _failed(report) == ["split split_seed0.npz"]


class _MeanExtractor:
    """A deterministic stand-in backbone for the code test: latent = the crop's mean."""

    width = 6

    def __call__(self, crops):
        v = torch.from_numpy(np.asarray(crops).astype(np.float32)).mean((1, 2, 3)) / 255.0 + 1.0
        return v[:, None, None].expand(len(crops), pb.TOKENS, self.width).clone()


def test_cross_family_directory_is_checked_against_its_source(full_dir, tmp_path, monkeypatch):
    _, src = full_dir
    np.save(src / "flux_t5.npy", np.zeros((1000, 2), np.uint16))
    np.save(src / "flux_pooled.npy", np.zeros((1000, 2), np.uint16))
    out = tmp_path / "sub"
    pb.write_data_dir(src, "split_sub.npz", out, _MeanExtractor(), batch=2, backbone="tiny/vlm")
    monkeypatch.setattr(pb, "build_extractor", lambda name, device: _MeanExtractor())
    report = tmp_path / "r.json"
    cmd = ["--data", str(out), "--src", str(src), "--out", str(report), "--n", "2", "--batch",
           "2", "--device", "cpu"]  # fmt: skip
    assert vd.main(cmd) == 0 and not _failed(report)

    lats = np.load(out / "latents_train.npy")
    np.save(out / "latents_train.npy", bf16_bits(torch.randn(lats.shape)))
    assert vd.main(cmd) == 1 and _failed(report) == ["latents = backbone(stored crops)"]
    np.save(out / "latents_train.npy", lats)

    labels = np.load(out / "labels_train.npy")
    np.save(out / "labels_train.npy", labels[::-1].copy())
    assert vd.main(cmd) == 1 and "labels = source labels (all rows)" in _failed(report)


def test_unit_test_switch_is_refused_inside_a_cluster_job(monkeypatch, tmp_path):
    from levelb import provenance as pv
    from levelb import upstream as up

    assert up.stand_ins_allowed()  # here: the unit tests
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    for call in (
        up.stand_ins_allowed,
        lambda: up.require_official_model("tiny/model"),
        lambda: up.require_official_flux("tiny/flux"),
        lambda: pv.require_verified(tmp_path),
    ):
        with pytest.raises(SystemExit, match="refused on the cluster"):
            call()
    up.require_official_model("Qwen/Qwen2.5-VL-3B-Instruct")  # official names need no switch
    monkeypatch.delenv("ADARQ_ALLOW_STAND_INS")
    assert not up.stand_ins_allowed()
    with pytest.raises(SystemExit, match="not an official checkpoint"):
        up.require_official_model("tiny/model")
