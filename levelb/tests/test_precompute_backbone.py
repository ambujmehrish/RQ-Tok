from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from levelb import precompute_backbone as pb
from levelb.precompute import read_latents


def test_pool_to_grid_averages_2x2_neighbours():
    g, d = 4, 3
    z = torch.arange(g * g * d, dtype=torch.float32).reshape(1, d, g, g)  # [1, d, 4, 4]
    tokens = z.reshape(1, d, g * g).transpose(1, 2)  # row-major grid order
    out = pb.pool_to_grid(tokens, 2)
    assert out.shape == (1, 4, d)
    # top-left output token = mean of grid cells (0,0),(0,1),(1,0),(1,1)
    want = z[0, :, :2, :2].reshape(d, 4).mean(-1)
    assert torch.allclose(out[0, 0], want)
    with pytest.raises(ValueError, match="square grid"):
        pb.pool_to_grid(torch.zeros(1, 10, 2), 2)


class _Fake:
    width = 6

    def __call__(self, crops):  # depends only on the crop, so rows can be checked
        v = torch.from_numpy(crops.astype(np.float32)).mean((1, 2, 3))
        return v[:, None, None].expand(len(crops), pb.TOKENS, self.width).clone()


def _src(tmp_path, n=30):
    src = tmp_path / "src"
    src.mkdir()
    rng = np.random.default_rng(0)
    np.save(src / "crops_train.npy", rng.integers(0, 255, (n, 8, 8, 3), dtype=np.uint8))
    np.save(src / "labels_train.npy", (np.arange(n) % 5).astype(np.int16))
    (src / "class_names.json").write_text(json.dumps([f"c{i}" for i in range(1000)]))
    np.save(src / "flux_t5.npy", np.zeros((1000, 2), np.uint16))
    np.save(src / "flux_pooled.npy", np.zeros((1000, 2), np.uint16))
    rows = np.arange(n)
    sub = rows[(np.arange(n) % 5) < 2]  # classes 0 and 1
    np.savez(src / "split_sub.npz", train=sub[sub >= 4], heldout=sub[sub < 4],
             classes=np.array([0, 1]))  # fmt: skip
    return src, sub


def test_write_data_dir_renumbers_rows_and_resumes(tmp_path):
    src, sub = _src(tmp_path)
    out = tmp_path / "out"
    meta = pb.write_data_dir(src, "split_sub.npz", out, _Fake(), batch=4, backbone="fake")
    assert meta["rows"] == len(sub) and meta["latent_width"] == _Fake.width
    rows = np.load(out / "rows.npy")
    assert np.array_equal(rows, sub)
    crops = np.load(out / "crops_train.npy")
    assert np.array_equal(crops, np.load(src / "crops_train.npy")[sub])
    lat = read_latents(np.load(out / "latents_train.npy")).float()
    want = torch.from_numpy(crops.astype(np.float32)).mean((1, 2, 3))
    assert torch.allclose(lat[:, 0, 0], want.to(torch.bfloat16).float())
    s = np.load(out / "split_sub.npz")
    base = np.load(src / "split_sub.npz")
    assert np.array_equal(rows[s["train"]], base["train"]) and np.array_equal(
        rows[s["heldout"]], base["heldout"]
    )
    assert np.array_equal(s["classes"], [0, 1])
    assert np.array_equal(np.load(out / "split_seed0.npz")["train"], s["train"])
    assert np.array_equal(np.load(out / "labels_train.npy"), np.load(src / "labels_train.npy")[sub])

    # resume: a finished run is a no-op; a partial one continues where it stopped
    (out / "done.json").write_text(json.dumps({"next": 4}))
    pb.write_data_dir(src, "split_sub.npz", out, _Fake(), batch=4, backbone="fake")
    assert torch.equal(read_latents(np.load(out / "latents_train.npy")).float(), lat)


def test_internvl_extractor_on_real_crops():
    from huggingface_hub import try_to_load_from_cache

    name = "OpenGVLab/InternVL2_5-1B"
    if not isinstance(try_to_load_from_cache(name, "model.safetensors",
                                             revision=pb.REVISIONS[name]), str):  # fmt: skip
        pytest.skip("InternVL2.5-1B weights not in the local cache")
    ext = pb.InternVLLatents(name, torch.device("cpu"), dtype=torch.float32)
    rng = np.random.default_rng(0)
    crops = rng.integers(0, 255, (2, 256, 256, 3), dtype=np.uint8)
    z = ext(crops)
    assert z.shape == (2, pb.TOKENS, 896) and torch.isfinite(z).all()
    # the pooled tokens are the means of the model's own 16 x 16 tokens
    assert ext.res == 448 and ext.width == 896
