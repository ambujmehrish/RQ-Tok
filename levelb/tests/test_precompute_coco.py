"""levelb.precompute_coco on a tiny directory in the official COCO layout (code test only)."""

from __future__ import annotations

import io
import json
import subprocess
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from levelb import imagenet as inet
from levelb import precompute_coco as pc
from levelb.precompute import QwenLatents, read_latents

from .test_bifrost_build import tiny_vlm  # noqa: F401  (fixture)
from .test_precompute import _jpeg, tiny_vlm_with_processor  # noqa: F401


@pytest.fixture()
def tiny_coco(tmp_path):
    root = tmp_path / "coco"
    (root / "train2017").mkdir(parents=True)
    (root / "annotations").mkdir()
    sizes = {30: (320, 240), 7: (240, 320), 19: (500, 375)}  # image id -> size
    for i, (w, h) in sizes.items():
        (root / "train2017" / f"{i:012d}.jpg").write_bytes(_jpeg(w, h, seed=i))
    images = [{"id": i, "file_name": f"{i:012d}.jpg"} for i in sizes] + [
        {"id": 99, "file_name": "000000000099.jpg"}  # no caption: not part of the data
    ]
    annotations = [
        {"image_id": 30, "id": 5, "caption": "a  red   bus \n"},
        {"image_id": 7, "id": 9, "caption": "second caption of seven"},
        {"image_id": 7, "id": 2, "caption": "first caption of seven"},
        {"image_id": 19, "id": 4, "caption": "a cat"},
        {"image_id": 19, "id": 6, "caption": "   "},  # empty after cleaning: dropped
    ]
    (root / "annotations" / "captions_train2017.json").write_text(
        json.dumps({"images": images, "annotations": annotations})
    )
    return root


def _run(coco, out, vlm, *extra):
    return subprocess.run(
        [sys.executable, "-m", "levelb.precompute_coco", "--coco", str(coco), "--split", "train",
         "--out", str(out), "--vlm", vlm, "--batch", "2", "--chunk", "2", "--workers", "1",
         "--device", "cpu", "--heldout", "1", *extra],
        capture_output=True, text=True,
    )  # fmt: skip


def test_reads_captions_in_image_and_annotation_order(tiny_coco):
    images, captions = pc.read_captions(tiny_coco, "train")
    assert [im["id"] for im in images] == [7, 19, 30]
    assert captions == [
        ["first caption of seven", "second caption of seven"],
        ["a cat"],
        ["a red bus"],
    ]


def test_precompute_coco(tiny_coco, tiny_vlm_with_processor, tmp_path):  # noqa: F811
    out = tmp_path / "coco256"
    r = _run(tiny_coco, out, tiny_vlm_with_processor, "--expect-total", "3")
    assert r.returncode == 0, r.stderr
    crops = np.load(out / "crops_train.npy")
    assert crops.shape == (3, 256, 256, 3)
    for row, i in enumerate([7, 19, 30]):
        with Image.open(io.BytesIO((tiny_coco / "train2017" / f"{i:012d}.jpg").read_bytes())) as im:
            assert np.array_equal(crops[row], np.asarray(inet.center_crop(im), dtype=np.uint8))
    assert np.load(out / "image_ids.npy").tolist() == [7, 19, 30]
    assert json.loads((out / "captions.json").read_text())[2] == ["a red bus"]

    # the stored latents are the backbone's, batch for batch (chunks of 2 rows)
    extract = QwenLatents(tiny_vlm_with_processor, torch.device("cpu"))
    lats = read_latents(np.load(out / "latents_train.npy"))
    assert torch.equal(lats[:2], extract(crops[:2])) and torch.equal(lats[2:], extract(crops[2:]))
    meta = json.loads((out / "meta.json").read_text())
    assert meta["rows"] == 3 and meta["prompts"] == "captions" and meta["captions"] == 4
    assert meta["latent_width"] == lats.shape[-1] and meta["split"] == "train"
    s = np.load(out / "split_seed0.npz")
    assert len(s["heldout"]) == 1 and sorted([*s["train"], *s["heldout"]]) == [0, 1, 2]

    before = (out / "latents_train.npy").stat().st_mtime_ns
    assert _run(tiny_coco, out, tiny_vlm_with_processor, "--expect-total", "3").returncode == 0
    assert (out / "latents_train.npy").stat().st_mtime_ns == before  # resume: nothing redone


def test_wrong_count_and_missing_image_are_refused(tiny_coco, tiny_vlm_with_processor, tmp_path):  # noqa: F811
    r = _run(tiny_coco, tmp_path / "a", tiny_vlm_with_processor)  # COCO's real count expected
    assert r.returncode != 0 and "expected 118287" in r.stderr
    (tiny_coco / "train2017" / f"{19:012d}.jpg").unlink()
    r = _run(tiny_coco, tmp_path / "b", tiny_vlm_with_processor, "--expect-total", "3")
    assert r.returncode != 0 and "images missing" in r.stderr
