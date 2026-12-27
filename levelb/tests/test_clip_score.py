"""levelb.clip_score and the caption-directory reference sets (tiny CLIP, code test only)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from levelb.clip_score import agreement


def test_agreement_numbers():
    e = torch.eye(6)
    assert agreement(e, e) == {"clip_score": 100.0, "r_at_1": 1.0, "r_at_5": 1.0}
    # every image has exactly one other caption nearer than its own
    shifted = agreement(e, e.roll(1, dims=0))
    assert shifted == {"clip_score": 0.0, "r_at_1": 0.0, "r_at_5": 1.0}
    # image 0 has two captions nearer than its own, image 1 one, image 2 none
    img = torch.eye(3)
    txt = torch.nn.functional.normalize(
        torch.tensor([[0.1, 1.0, 0.0], [0.2, 1.0, 0.0], [1.0, 0.0, 0.1]]), dim=-1
    )
    got = agreement(img, txt)
    assert got["r_at_1"] == pytest.approx(1 / 3) and got["r_at_5"] == 1.0
    assert got["clip_score"] == pytest.approx(100 * float((img * txt).sum(-1).mean()), abs=1e-4)
    # six captions nearer than the image's own: outside the five nearest
    far = torch.nn.functional.normalize(torch.ones(7, 7) - 0.5 * torch.eye(7), dim=-1)
    assert agreement(torch.eye(7), far)["r_at_5"] == 0.0


@pytest.fixture(scope="module")
def tiny_clip(tmp_path_factory):
    import string

    from transformers import (
        CLIPConfig,
        CLIPImageProcessor,
        CLIPModel,
        CLIPProcessor,
        CLIPTokenizer,
    )

    out = tmp_path_factory.mktemp("tiny_clip")
    # a character-level CLIP vocabulary (no merges): every letter and digit, word-final or not
    chars = string.ascii_lowercase + string.digits
    words = ["<|startoftext|>", "<|endoftext|>", *chars, *[c + "</w>" for c in chars]]
    (out / "vocab.json").write_text(json.dumps({w: i for i, w in enumerate(words)}))
    (out / "merges.txt").write_text("#version: 0.2\n")
    fast = CLIPTokenizer(str(out / "vocab.json"), str(out / "merges.txt"))
    torch.manual_seed(0)
    cfg = CLIPConfig(
        text_config={"vocab_size": len(words), "hidden_size": 32, "intermediate_size": 64,
                     "num_hidden_layers": 1, "num_attention_heads": 2,
                     "max_position_embeddings": 77, "eos_token_id": 1, "pad_token_id": 1,
                     "bos_token_id": 0},
        vision_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
                       "num_attention_heads": 2, "image_size": 32, "patch_size": 16},
        projection_dim=16,
    )  # fmt: skip
    CLIPModel(cfg).save_pretrained(out)
    CLIPProcessor(CLIPImageProcessor(size={"shortest_edge": 32}, crop_size=32), fast
                  ).save_pretrained(out)  # fmt: skip
    return str(out)


def _samples(tmp_path, rows, captions, images):
    data, folder = tmp_path / "data", tmp_path / "s"
    data.mkdir()
    folder.mkdir()
    (data / "captions.json").write_text(json.dumps(captions))
    rng = np.random.default_rng(1)
    np.save(data / "crops_train.npy", rng.integers(0, 255, (len(captions), 256, 256, 3), np.uint8))
    np.savez(folder / "samples_4.npz", arr_0=images, labels=np.asarray(rows))
    for k, (a, b) in enumerate([(0, 2), (2, 4)]):
        (folder / f"shard{k:02d}of02.json").write_text(
            json.dumps({"prompts": [captions[int(i)][0] for i in rows[a:b]]})
        )
    return data, folder


def _score(data, folder, clip, *extra):
    return subprocess.run([sys.executable, "-m", "levelb.clip_score", "--samples",
                           str(folder / "samples_4.npz"), "--data", str(data), "--clip", clip,
                           "--batch", "3", "--device", "cpu", *extra],
                          capture_output=True, text=True)  # fmt: skip


def test_cli(tiny_clip, tmp_path):
    captions = [[f"a photo of w{i}", f"w{i} again"] for i in range(6)]
    rows = [4, 0, 5, 2]
    images = np.random.default_rng(0).integers(0, 255, (4, 256, 256, 3), np.uint8)
    data, folder = _samples(tmp_path, rows, captions, images)
    r = _score(data, folder, tiny_clip)
    assert r.returncode == 0, r.stderr[-1500:]
    got = json.loads((folder / "samples_4.clip.metrics.json").read_text())
    assert got["n"] == 4 and set(got["real_images"]) == {"clip_score", "r_at_1", "r_at_5"}

    # the numbers are those of the model on (image i, first caption of its row)
    from transformers import CLIPModel, CLIPProcessor

    from levelb.clip_score import embed_images, embed_texts

    model, proc = (
        CLIPModel.from_pretrained(tiny_clip).eval(),
        CLIPProcessor.from_pretrained(tiny_clip),
    )
    txt = embed_texts(model, proc, [captions[i][0] for i in rows], "cpu", 2)
    want = agreement(embed_images(model, proc, images, "cpu", 2), txt)
    assert got["clip_score"] == pytest.approx(want["clip_score"], abs=1e-3)
    assert got["r_at_1"] == want["r_at_1"]
    crops = np.load(data / "crops_train.npy")
    real = agreement(embed_images(model, proc, crops[rows], "cpu", 4), txt)
    assert got["real_images"]["clip_score"] == pytest.approx(real["clip_score"], abs=1e-3)

    # a sample folder (the sampler's shards, in order) gives the same numbers
    np.savez(folder / "shard00of02.npz", arr_0=images[:2], labels=np.asarray(rows[:2]))
    np.savez(folder / "shard01of02.npz", arr_0=images[2:], labels=np.asarray(rows[2:]))
    (folder / "samples_4.clip.metrics.json").unlink()
    r = subprocess.run([sys.executable, "-m", "levelb.clip_score", "--samples", str(folder),
                        "--data", str(data), "--clip", tiny_clip, "--device", "cpu"],
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, r.stderr[-1500:]
    again = json.loads((folder / "samples_4.clip.metrics.json").read_text())
    assert again["clip_score"] == pytest.approx(got["clip_score"], abs=1e-4) and again["n"] == 4
    (folder / "shard01of02.npz").rename(folder / "shard01of03.npz")
    r = subprocess.run([sys.executable, "-m", "levelb.clip_score", "--samples", str(folder),
                        "--data", str(data), "--clip", tiny_clip, "--device", "cpu"],
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode != 0 and "incomplete or mixed" in r.stderr
    (folder / "shard01of03.npz").rename(folder / "shard01of02.npz")

    # prompts recorded by the sampler must be the directory's captions for those rows
    (folder / "shard01of02.json").write_text(json.dumps({"prompts": ["something else", "x"]}))
    bad = _score(data, folder, tiny_clip)
    assert bad.returncode != 0 and "recorded prompts" in bad.stderr
    (folder / "shard01of02.json").write_text(json.dumps({"prompts": None}))
    assert "records no prompts" in _score(data, folder, tiny_clip).stderr


def test_only_the_official_clip_outside_tests(tiny_clip, monkeypatch):
    from levelb import upstream as up

    up.require_official_clip(tiny_clip)  # the unit-test switch
    monkeypatch.delenv("ADARQ_ALLOW_STAND_INS")
    up.require_official_clip("openai/clip-vit-large-patch14")
    with pytest.raises(SystemExit, match="real runs use the real model only"):
        up.require_official_clip(tiny_clip)


def test_reference_sets_of_a_caption_directory(tmp_path):
    crops = np.random.default_rng(0).integers(0, 255, (6, 256, 256, 3), np.uint8)
    test_dir, train_dir = tmp_path / "val", tmp_path / "train"
    for d in (test_dir, train_dir):
        d.mkdir()
        np.save(d / "crops_train.npy", crops)
    np.savez(train_dir / "split_seed0.npz", train=np.array([0, 2, 3, 5]), heldout=np.array([4, 1]))

    def ref(data, rows):
        out = tmp_path / f"{data.name}_{rows}.npz"
        cmd = [sys.executable, "-m", "levelb.heldout_ref", "--data", str(data)]
        cmd += ["--out", str(out), "--rows", rows]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return r, out

    r, out = ref(test_dir, "all")
    assert r.returncode == 0 and np.array_equal(np.load(out)["arr_0"], crops)
    r, out = ref(train_dir, "heldout")
    assert r.returncode == 0 and np.array_equal(np.load(out)["arr_0"], crops[[1, 4]])
    r, _ = ref(train_dir, "all")  # training images are never a test reference
    assert r.returncode != 0 and "test directories" in r.stderr
