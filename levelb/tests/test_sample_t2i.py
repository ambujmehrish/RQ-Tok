"""levelb.sample in text-to-image mode: prompts are the captions of a caption directory
(tiny models, code test only)."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from levelb.sample import caption_prompts, random_other_captions

from .test_bifrost_build import HIDDEN, tiny_vlm  # noqa: F401  (fixture)
from .test_caption_prompts import caption_data
from .test_controlnet import tiny_flux, transformer  # noqa: F401  (fixtures)
from .test_sample import _adarq_setup, _setup


def _sample(arm, data, out, flux, *extra, n=3, seed=0):
    cmd = [sys.executable, "-m", "levelb.sample", "--arm", arm, "--data", str(data), "--flux",
           flux, "--n", str(n), "--seed", str(seed), "--batch", "2", "--steps", "2", "--res",
           "32", "--device", "cpu", "--out", str(out), *extra]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return np.load(out / "shard00of01.npz"), json.loads((out / "shard00of01.json").read_text())


def test_prompt_set_and_negatives(tmp_path):
    caps = caption_data(tmp_path / "d", n=12)
    rows, prompts = caption_prompts(tmp_path / "d", "all", 12)
    assert sorted(rows.tolist()) == list(range(12))  # all rows: every image asked for once
    assert prompts == [caps[int(i)][0] for i in rows]  # by its first caption
    sub_rows, sub = caption_prompts(tmp_path / "d", "all", 5)
    assert sub_rows.tolist() == rows[:5].tolist() and sub == prompts[:5]  # a fixed prefix
    held, held_prompts = caption_prompts(tmp_path / "d", "heldout", 4)
    assert sorted(held.tolist()) == [0, 1, 2, 3]  # the split's held-out rows only
    assert held_prompts == [caps[int(i)][0] for i in held]
    with pytest.raises(SystemExit, match="has 4 heldout rows"):
        caption_prompts(tmp_path / "d", "heldout", 5)

    rng = np.random.default_rng(0)
    for _ in range(200):
        neg = random_other_captions(prompts, range(3, 9), rng)
        assert all(a != b for a, b in zip(neg, prompts[3:9], strict=True))
    seen = {random_other_captions(prompts, [0], rng)[0] for _ in range(300)}
    assert seen == set(prompts[1:])  # any other image's caption
    # without repeated prompts the draw is the plain offset rule (earlier runs unchanged)
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    off = b.integers(1, len(prompts), size=4)
    assert random_other_captions(prompts, [0, 3, 7, 11], a) == [
        prompts[(i + int(o)) % len(prompts)] for i, o in zip([0, 3, 7, 11], off, strict=True)
    ]
    # a prompt asked for several times (GenEval: four each) is never its own negative
    rep = [p for p in ("a cat", "a dog", "a bench") for _ in range(4)]
    for _ in range(300):
        neg = random_other_captions(rep, range(12), rng)
        assert all(x != y for x, y in zip(neg, rep, strict=True))
    with pytest.raises(ValueError, match="one prompt only"):
        random_other_captions(["x", "x"], [0], rng)


def test_bifrost_arm_on_captions(tiny_vlm, tiny_flux, transformer, tmp_path):  # noqa: F811
    _, branch, cn = _setup(tmp_path, tiny_vlm, tiny_flux, transformer)
    coco = tmp_path / "coco"
    caps = caption_data(coco, n=8)
    common = ("--branch", str(branch), "--controlnet", str(cn), "--vlm", tiny_vlm)
    a, meta = _sample("bifrost", coco, tmp_path / "a", tiny_flux, *common)
    rows, prompts = caption_prompts(coco, "all", 3)
    assert a["arr_0"].shape == (3, 32, 32, 3) and a["labels"].tolist() == rows.tolist()
    assert meta["prompts"] == prompts == [caps[int(i)][0] for i in rows]
    b, _ = _sample("bifrost", coco, tmp_path / "b", tiny_flux, *common)
    assert np.array_equal(a["arr_0"], b["arr_0"])  # reproducible
    c, _ = _sample("bifrost", coco, tmp_path / "c", tiny_flux, *common, seed=1)
    assert c["labels"].tolist() == rows.tolist()  # the prompt set does not depend on the seed
    assert not np.array_equal(a["arr_0"], c["arr_0"])
    # tuning set: the training directory's held-out rows; guidance with other captions
    g, gmeta = _sample("bifrost", coco, tmp_path / "g", tiny_flux, *common, "--caption-rows",
                       "heldout", "--neg-prompt", "random-class", "--cfg-weight", "2.0",
                       "--token-noise", "0.5")  # fmt: skip
    assert set(g["labels"].tolist()) <= {0, 1, 2, 3} and len(gmeta["prompts"]) == 3


def test_adarq_arm_on_captions(tiny_vlm, tiny_flux, transformer, tmp_path):  # noqa: F811
    _, _, cn = _setup(tmp_path, tiny_vlm, tiny_flux, transformer)
    tok, run = _adarq_setup(tmp_path, tiny_vlm)
    coco = tmp_path / "coco"
    caption_data(coco, n=8)
    z, meta = _sample("adarq", coco, tmp_path / "s", tiny_flux, "--branch",
                      str(run / "final_trainable.pt"), "--heads", str(run / "final_heads.pt"),
                      "--tok", str(tok), "--controlnet", str(cn), "--vlm", tiny_vlm,
                      "--flow-steps", "2", "--neg-prompt", "random-class", "--cfg-weight", "2.0",
                      "--greedy-codes", "--res-beta", "0.5", "--mar-steps", "8")  # fmt: skip
    assert z["arr_0"].shape == (3, 32, 32, 3) and 1.0 <= meta["mean_depth"] <= 4.0
    assert sum(meta["revealed_per_step"]) == 64 and len(meta["prompts"]) == 3


def test_caption_reaches_flux(tiny_flux, tmp_path):  # noqa: F811
    """--arm flux on a caption directory: FLUX's text conditioning is the caption itself
    (the same seeds with other captions give other images)."""
    one, two, same = tmp_path / "one", tmp_path / "two", tmp_path / "same"
    caption_data(one, n=8)
    caption_data(same, n=8)
    caption_data(two, n=8, word="a very different subject entirely")
    a, meta = _sample("flux", one, tmp_path / "a", tiny_flux)
    b, _ = _sample("flux", same, tmp_path / "b", tiny_flux)
    c, _ = _sample("flux", two, tmp_path / "c", tiny_flux)
    assert a["arr_0"].shape == (3, 32, 32, 3) and len(meta["prompts"]) == 3
    assert np.array_equal(a["arr_0"], b["arr_0"]) and not np.array_equal(a["arr_0"], c["arr_0"])
    bad = subprocess.run([sys.executable, "-m", "levelb.sample", "--arm", "flux", "--data",
                          str(one), "--flux", tiny_flux, "--n", "10", "--class-balanced",
                          "--device", "cpu", "--out", str(tmp_path / "x")],
                         capture_output=True, text=True)  # fmt: skip
    assert bad.returncode != 0 and "class prompts" in bad.stderr


def test_oracle_render_on_captions(tiny_flux, transformer, tmp_path):  # noqa: F811
    """The renderer check of the text-to-image experiment: real latents of a caption
    directory, each with its own caption, through the latent ControlNet + FLUX."""
    import torch

    from levelb import controlnet_build as cb

    coco = tmp_path / "coco"
    caps = caption_data(coco, n=8)
    cdir = tmp_path / "cn"
    cdir.mkdir()
    cn = cb.build_controlnet(transformer, HIDDEN, num_double=1, num_single=1)
    torch.save(cn.state_dict(), cdir / "final_controlnet.pt")
    (cdir / "config.json").write_text(json.dumps({"num_double": 1, "num_single": 1}))
    base = [sys.executable, "-m", "levelb.oracle_render", "--controlnet",
            str(cdir / "final_controlnet.pt"), "--data", str(coco), "--flux", tiny_flux, "--n",
            "3", "--batch", "2", "--steps", "2", "--res", "32", "--device", "cpu"]  # fmt: skip

    def run(*extra):
        return subprocess.run([*base, *extra], capture_output=True, text=True)

    out = tmp_path / "o"
    r = run("--mode", "latent", "--out", str(out))
    assert r.returncode == 0, r.stderr[-2000:]
    z = np.load(out / "shard00of01.npz")
    meta = json.loads((out / "shard00of01.json").read_text())
    rows, prompts = caption_prompts(coco, "all", 3)
    assert z["arr_0"].shape == (3, 32, 32, 3) and z["rows"].tolist() == rows.tolist()
    assert z["labels"].tolist() == rows.tolist()  # what levelb.clip_score reads
    assert meta["prompts"] == prompts == [caps[int(i)][0] for i in rows]
    assert meta["energy_unexplained"] == 0.0  # the true latents themselves
    held = tmp_path / "h"
    assert run("--mode", "latent", "--caption-rows", "heldout", "--out", str(held)).returncode == 0
    assert set(np.load(held / "shard00of01.npz")["rows"].tolist()) <= {0, 1, 2, 3}
    bad = run("--mode", "anchors", "--branch", "x", "--out", str(tmp_path / "b"))
    assert bad.returncode != 0 and "class prompts" in bad.stderr


def test_output_space_is_reserved_and_shards_are_written_whole(tmp_path, monkeypatch):
    from levelb import sample as sm

    part = tmp_path / "shard00of01.npz"
    hold = sm.reserve_space(part, 40_000_000)
    assert hold.name == "shard00of01.reserve" and hold.stat().st_size >= 40_000_000
    imgs = np.zeros((2, 4, 4, 3), np.uint8)
    sm.write_shard(part, hold, arr_0=imgs, labels=np.arange(2))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["shard00of01.npz"]  # nothing left over
    assert np.load(part)["labels"].tolist() == [0, 1]

    # a write that fails half-way leaves no file under the shard's name
    other = tmp_path / "shard00of02.npz"
    hold = sm.reserve_space(other, 10)

    def full_disk(path, **arrays):
        pathlib.Path(path).write_bytes(b"half a file")
        raise OSError(122, "Disk quota exceeded")

    monkeypatch.setattr(sm.np, "savez", full_disk)
    with pytest.raises(OSError, match="quota"):
        sm.write_shard(other, hold, arr_0=imgs)
    assert not other.exists() and not list(tmp_path.glob("shard00of02*"))
