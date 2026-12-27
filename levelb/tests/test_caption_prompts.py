"""Caption data directories (levelb.precompute_coco) in the trainers: prompts are the image's
captions, a random one per step from the checkpointed rng."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from levelb.flux_text import bf16_bits
from levelb.train_branch import LatentData

from .test_adarq_tokenizer import _latents
from .test_bifrost_build import HIDDEN, tiny_vlm  # noqa: F401  (fixture)
from .test_train_branch import _run


def caption_data(root, n=24, width=HIDDEN, word="thing"):
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "latents_train.npy", bf16_bits(_latents(n=n, width=width)))
    caps = [
        [f"a {word} number {i}", f"another view of {word} {i}", f"{word} {i} again"][: 1 + i % 3]
        for i in range(n)
    ]
    (root / "captions.json").write_text(json.dumps(caps))
    np.savez(root / "split_seed0.npz", train=np.arange(4, n), heldout=np.arange(4), seed=0)
    (root / "meta.json").write_text(
        json.dumps({"rows": n, "latent_width": width, "prompts": "captions"})
    )
    return caps


def test_caption_prompts(tmp_path):
    caps = caption_data(tmp_path / "d")
    data = LatentData(tmp_path / "d")
    idx = np.array([5, 2, 11])
    prompts, lat = data.batch(idx)
    assert prompts == [caps[2][0], caps[5][0], caps[11][0]] and lat.shape == (3, 64, HIDDEN)
    draws = [data.batch(idx, np.random.default_rng(s))[0] for s in (0, 0, 1, 2, 3, 4)]
    assert draws[0] == draws[1]  # the caller's rng decides
    assert all(p in caps[i] for d in draws for p, i in zip(d, (2, 5, 11), strict=True))
    assert len({d[2] for d in draws}) > 1  # row 11 has three captions: not always the first
    # the rng is the caller's: its state moves on, so a checkpoint of it resumes the sequence
    rng = np.random.default_rng(7)
    data.batch(idx, rng)
    assert rng.bit_generator.state != np.random.default_rng(7).bit_generator.state

    (tmp_path / "d" / "captions.json").write_text(json.dumps([[] for _ in caps]))
    with pytest.raises(SystemExit, match="at least one caption"):
        LatentData(tmp_path / "d")


def test_branch_trains_on_captions_and_resumes_exactly(tiny_vlm, tmp_path):  # noqa: F811
    data = tmp_path / "data"
    caption_data(data)
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    assert "finished 5 steps" in _run(data, whole, tiny_vlm).stdout
    assert "stopped at step 3/5" in _run(data, parts, tiny_vlm, "--max-steps", "3").stdout
    assert "[resume] step 3" in _run(data, parts, tiny_vlm).stdout
    a = torch.load(whole / "final_trainable.pt")
    b = torch.load(parts / "final_trainable.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)  # the same captions after the resume

    other = tmp_path / "other"
    caption_data(other, word="animal")  # same latents, different captions
    c = torch.load(
        (_run(other, tmp_path / "o", tiny_vlm), tmp_path / "o" / "final_trainable.pt")[1]
    )
    assert any(not torch.equal(a[k], c[k]) for k in a)  # the prompts reach the model


def test_adarq_trains_on_captions(tiny_vlm, tmp_path):  # noqa: F811
    data, tok = tmp_path / "data", tmp_path / "tok"
    caption_data(data)
    subprocess.run([sys.executable, "-m", "levelb.adarq_tokenizer", "--data", str(data), "--out",
                    str(tok), "--codebook-size", "16", "--steps", "20", "--images-per-step", "8",
                    "--val-images", "4", "--target-mean-depth", "2.5", "--device", "cpu"],
                   check=True, capture_output=True, text=True)  # fmt: skip
    base = [sys.executable, "-m", "levelb.train_adarq", "--data", str(data), "--tok", str(tok),
            "--vlm", tiny_vlm, "--batch", "4", "--warmup", "2", "--epochs", "1", "--save-every",
            "2", "--eval-every", "2", "--eval-n", "4", "--micro-batch", "2", "--flow-width", "32",
            "--flow-depth", "2", "--flow-param", "x", "--device", "cpu"]  # fmt: skip
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    r = subprocess.run([*base, "--out", str(whole)], check=True, capture_output=True, text=True)
    assert "finished 5 steps" in r.stdout
    subprocess.run([*base, "--out", str(parts), "--max-steps", "3"], check=True,
                   capture_output=True, text=True)  # fmt: skip
    subprocess.run([*base, "--out", str(parts)], check=True, capture_output=True, text=True)
    # (this trainer's whole-run and resumed-run weights agree only up to CPU rounding, on
    # either kind of data, so the resumed run is checked for completion, not for bit equality)
    a, b = torch.load(whole / "final_heads.pt"), torch.load(parts / "final_heads.pt")
    assert set(a) == set(b) and all(torch.isfinite(b[k].float()).all() for k in b)
    recs = [json.loads(x) for x in (parts / "metrics.jsonl").read_text().splitlines()]
    assert any("heldout_code_ce" in r for r in recs)


def test_continue_imagenet_run_on_captions_with_its_tokenizer(tiny_vlm, tmp_path):  # noqa: F811
    """The text-to-image recipe: a run trained on class prompts continues on a caption
    directory whose latents are coded with the SAME tokenizer (--from-tok)."""
    from levelb.adarq_tokenizer import load_books
    from levelb.precompute import read_latents

    from .test_train_branch import _data

    inet_dir, tok_a = tmp_path / "inet", tmp_path / "tok_a"
    inet_dir.mkdir()
    _data(inet_dir)
    np.save(inet_dir / "latents_train.npy", bf16_bits(_latents(n=24, width=HIDDEN)))
    tok_cmd = [sys.executable, "-m", "levelb.adarq_tokenizer", "--codebook-size", "16",
               "--images-per-step", "8", "--val-images", "4", "--device", "cpu"]  # fmt: skip
    fit = [*tok_cmd, "--data", str(inet_dir), "--out", str(tok_a), "--steps", "20"]
    fit += ["--target-mean-depth", "2.5"]
    subprocess.run(fit, check=True, capture_output=True, text=True)
    train = [sys.executable, "-m", "levelb.train_adarq", "--vlm", tiny_vlm, "--batch", "4",
             "--warmup", "2", "--epochs", "1", "--save-every", "2", "--eval-every", "2",
             "--eval-n", "4", "--micro-batch", "2", "--flow-width", "32", "--flow-depth", "2",
             "--flow-param", "x", "--device", "cpu"]  # fmt: skip
    run_a = tmp_path / "run_a"
    subprocess.run([*train, "--data", str(inet_dir), "--tok", str(tok_a), "--out", str(run_a)],
                   check=True, capture_output=True, text=True)  # fmt: skip

    coco, tok_b = tmp_path / "coco", tmp_path / "tok_b"
    caption_data(coco, n=16)
    r = subprocess.run([*tok_cmd, "--data", str(coco), "--out", str(tok_b), "--from-tok",
                        str(tok_a)], check=True, capture_output=True, text=True)  # fmt: skip
    assert "encoded with" in r.stdout and "mean depth" in r.stdout
    a = torch.load(tok_a / "tokenizer.pt", weights_only=False)
    b = torch.load(tok_b / "tokenizer.pt", weights_only=False)
    assert a["tau"] == b["tau"] and a["res_rms"] == b["res_rms"]
    assert all(torch.equal(a["state_dict"][k], b["state_dict"][k]) for k in a["state_dict"])
    codes = np.load(tok_b / "codes_train.npy")
    assert codes.shape == (16, 64, 4)
    _, _, _, q = load_books(str(tok_a / "tokenizer.pt"))
    lat = read_latents(np.load(coco / "latents_train.npy")).float().reshape(-1, HIDDEN)
    with torch.no_grad():
        want = q(lat, update_codebook=False).codes.reshape(16, 64, 4)
    assert np.array_equal(codes, want.numpy())

    run_b = tmp_path / "run_b"
    cont = [*train, "--data", str(coco), "--tok", str(tok_b), "--out", str(run_b)]
    cont += ["--init-from", str(run_a)]
    r = subprocess.run(cont, check=True, capture_output=True, text=True)
    assert "finished 3 steps" in r.stdout  # 12 train rows / 4
    ha, hb = torch.load(run_a / "final_heads.pt"), torch.load(run_b / "final_heads.pt")
    assert set(ha) == set(hb) and any(not torch.equal(ha[k], hb[k]) for k in ha)  # trained on

    # the head-only stage on the caption run: a fresh, wider clean-target flow head, averaged
    run_c = tmp_path / "run_c"
    head = [*train, "--data", str(coco), "--tok", str(tok_b), "--out", str(run_c)]
    head += ["--init-from", str(run_b), "--train-only", "flow", "--fresh-flow", "--flow-width"]
    head += ["48", "--ema", "0.9", "--total-steps", "6"]
    r = subprocess.run(head, check=True, capture_output=True, text=True)
    assert "finished 6 steps" in r.stdout
    hc = torch.load(run_c / "final_heads.pt")
    kept = [k for k in hb if not k.startswith(("flow.", "res_cond."))]
    assert kept and all(torch.equal(hb[k], hc[k]) for k in kept)  # codes head untouched
    tb, tc = torch.load(run_b / "final_trainable.pt"), torch.load(run_c / "final_trainable.pt")
    assert all(torch.equal(tb[k], tc[k]) for k in tb)  # branch frozen, handed on

    # a tokenizer of another latent width is refused
    wide = tmp_path / "wide"
    caption_data(wide, n=8, width=HIDDEN * 2)
    bad = subprocess.run([*tok_cmd, "--data", str(wide), "--out", str(tmp_path / "t"),
                          "--from-tok", str(tok_a)], capture_output=True, text=True)  # fmt: skip
    assert bad.returncode != 0 and "latent width" in bad.stderr


def test_bifrost_branch_continues_on_captions_then_head_only(tiny_vlm, tmp_path):  # noqa: F811
    """The baseline's text-to-image recipe: the class-prompt run continues on captions (all
    of the branch), then its linear head alone for the equal-budget stage (averaged)."""
    from .test_train_branch import _data

    inet_dir, coco = tmp_path / "inet", tmp_path / "coco"
    inet_dir.mkdir()
    _data(inet_dir)
    caption_data(coco, n=16)
    run_a, run_b, run_c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    _run(inet_dir, run_a, tiny_vlm)
    r = _run(coco, run_b, tiny_vlm, "--init-from", str(run_a))
    assert "finished 3 steps" in r.stdout  # 12 caption rows / 4
    a, b = torch.load(run_a / "final_trainable.pt"), torch.load(run_b / "final_trainable.pt")
    assert set(a) == set(b)
    assert any("vision_branch_" in k and not torch.equal(a[k], b[k]) for k in a)  # branch moved
    r = _run(coco, run_c, tiny_vlm, "--init-from", str(run_b), "--train-only", "head",
             "--total-steps", "6", "--ema", "0.9")  # fmt: skip
    assert "finished 6 steps" in r.stdout
    c = torch.load(run_c / "final_trainable.pt")
    assert all(torch.equal(b[k], c[k]) for k in b if not k.startswith("vision_head."))
    assert not torch.equal(b["vision_head.weight"], c["vision_head.weight"])
