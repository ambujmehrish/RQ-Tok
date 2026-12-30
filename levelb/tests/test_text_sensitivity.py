"""levelb.text_sensitivity: the caption-swap check (tiny models, code test only)."""
# ruff: noqa: E501

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from levelb import bifrost_build as bb
from levelb import text_sensitivity as ts
from levelb.adarq_model import branch_hidden
from levelb.flux_text import bf16_bits

from .test_adarq_tokenizer import _latents
from .test_bifrost_build import HIDDEN, tiny_vlm  # noqa: F401  (fixture)
from .test_sample import _adarq_setup


def test_masks_candidates_and_identification():
    m = ts.fixed_masks(5, 0.5, seed=3)
    assert m.shape == (5, 64) and m.sum(1).tolist() == [32.0] * 5
    assert torch.equal(m, ts.fixed_masks(5, 0.5, seed=3)) and ts.fixed_masks(2, 1.0, 0).all()

    rows = np.arange(100, 120)
    others = ts.wrong_rows(rows, 7, seed=1, labels=None)
    assert others.shape == (20, 7) and all(rows[i] not in others[i] for i in range(20))
    assert all(len(set(o)) == 7 for o in others.tolist())  # seven different other rows
    labels = np.repeat(np.arange(4), 5)
    by_class = ts.wrong_rows(rows, 7, seed=1, labels=labels)
    lab_of = dict(zip(rows.tolist(), labels.tolist(), strict=True))
    assert all(lab_of[int(o)] != labels[i] for i in range(20) for o in by_class[i])
    with pytest.raises(SystemExit, match="another prompt"):
        ts.wrong_rows(rows[:5], 7, seed=1, labels=labels[:5])  # one class only

    scores = np.array([[0.1, 0.5, 0.9], [0.7, 0.2, 0.9], [0.9, 0.2, 0.3], [0.4, 0.4, 0.8]])
    got = ts.identification(scores)  # right prompt best in rows 0 and 3 (a tie is not a loss)
    assert got == {"candidates": 3, "chance": 1 / 3, "accuracy": 0.5, "mean_rank": 1.75}

    pred, z = torch.zeros(2, 64, 4), torch.ones(2, 64, 4)
    z[1] *= 3
    mask = torch.zeros(2, 64)
    mask[:, :10] = 1
    assert ts.mse_per_image(pred, z, mask).tolist() == [1.0, 9.0]


def _codes(tok, lat):
    """The tokenizer's codes of ``lat`` [n, 64, d], written as its codes_train.npy."""
    from levelb.adarq_tokenizer import load_books

    _, _, _, q = load_books(str(tok / "tokenizer.pt"))
    with torch.no_grad():
        codes = q(lat.float().reshape(-1, HIDDEN), update_codebook=False).codes
    codes = codes.reshape(len(lat), 64, -1)
    np.save(tok / "codes_train.npy", codes.numpy().astype(np.int16))
    return codes.long()


def _batch(tiny_vlm, n=4):  # noqa: F811
    lat = _latents(n=n, width=HIDDEN).to(torch.bfloat16).float()
    prompts = [f"a thing number {i}" for i in range(n)]
    mask = ts.fixed_masks(n, 0.75, seed=0)
    mask[0, :] = 1.0  # images with different numbers of masked tokens
    return lat, prompts, mask


def test_regression_score_is_the_training_loss(tiny_vlm):  # noqa: F811
    model = bb.build_model(tiny_vlm, inner_dim=HIDDEN).float().eval()
    conv = bb.make_conversation()
    lat, prompts, mask = _batch(tiny_vlm)
    n = len(prompts)
    # nothing revealed: the mean of the per-image scores is upstream's own loss (which
    # averages over all 64 tokens; with every token masked that is the masked tokens)
    full = torch.ones_like(mask)
    flow = bb.t2i_flow(conv, prompts, lat, full)
    with torch.no_grad():
        want = float(model(t2i_flow=flow, **bb.forward_kwargs(n))["loss"])
        per = ts.mse_per_image(model.vision_head(branch_hidden(model, flow, n)), lat, full)
    assert float(per.mean()) == pytest.approx(want, rel=1e-5)
    # part revealed: the score is over the masked tokens only
    flow = bb.t2i_flow(conv, prompts, lat, mask)
    with torch.no_grad():
        pred = model.vision_head(branch_hidden(model, flow, n))
        per = ts.mse_per_image(pred, lat, mask)
    for i in range(n):
        m = mask[i].bool()
        assert float(per[i]) == pytest.approx(
            float((pred[i][m] - lat[i][m]).pow(2).mean()), rel=1e-5
        )
    # another prompt changes the score of the same image
    other = bb.t2i_flow(conv, prompts[::-1], lat, mask)
    with torch.no_grad():
        per2 = ts.mse_per_image(model.vision_head(branch_hidden(model, other, n)), lat, mask)
    assert not torch.allclose(per, per2)


def test_code_score_is_the_training_loss(tiny_vlm, tmp_path):  # noqa: F811
    from levelb.sample import load_adarq

    tok, run = _adarq_setup(tmp_path, tiny_vlm)
    cfg = json.loads((run / "config.json").read_text())
    model, heads = load_adarq(tiny_vlm, HIDDEN, str(run / "final_trainable.pt"),
                              str(run / "final_heads.pt"), str(tok), torch.device("cpu"),
                              int(cfg["flow_width"]), int(cfg["flow_depth"]))  # fmt: skip
    model = model.float()
    conv = bb.make_conversation()
    lat, prompts, mask = _batch(tiny_vlm)
    codes = _codes(tok, lat)
    codes[:, ::2, 2:] = heads.K  # half of the tokens halt after two codes
    codes[:, ::5, 1:] = heads.K  # some after one
    assert {int(d) for d in (codes != heads.K).sum(-1).flatten()} == {1, 2, 4}
    flow = bb.t2i_flow(conv, prompts, lat, mask)
    with torch.no_grad():
        h = branch_hidden(model, flow, len(prompts))
        want = float(heads.loss(h, lat, codes, mask.bool())["code_ce_hard"])
        per = ts.code_ce_per_image(heads, h, codes, mask)
    masked = mask.bool()
    depth = (codes != heads.K).sum(-1)
    decisions = torch.stack([(depth[i][masked[i]] + 1).clamp_max(heads.D).sum() for i in range(4)])
    assert float((per * decisions / decisions.sum()).sum()) == pytest.approx(want, rel=1e-4)


def _captions(root, n=24):
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "latents_train.npy", bf16_bits(_latents(n=n, width=HIDDEN)))
    caps = [[f"a thing number {i}", f"another view of thing {i}"] for i in range(n)]
    (root / "captions.json").write_text(json.dumps(caps))
    np.savez(root / "split_seed0.npz", train=np.arange(12, n), heldout=np.arange(12), seed=0)
    (root / "meta.json").write_text(
        json.dumps({"rows": n, "latent_width": HIDDEN, "prompts": "captions"})
    )


def _cli(*args):
    r = subprocess.run([sys.executable, "-m", "levelb.text_sensitivity", *args, "--n", "10",
                        "--candidates", "4", "--batch", "4", "--device", "cpu"],
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, r.stderr[-2500:]


def test_cli_both_arms(tiny_vlm, tmp_path):  # noqa: F811
    data = tmp_path / "coco"
    _captions(data)
    model = bb.build_model(tiny_vlm, inner_dim=HIDDEN)
    bb.set_trainable(model)
    branch = tmp_path / "branch.pt"
    torch.save({n: p.detach() for n, p in model.named_parameters() if p.requires_grad}, branch)
    out = tmp_path / "b.json"
    _cli("--arm", "bifrost", "--branch", str(branch), "--data", str(data), "--vlm", tiny_vlm,
         "--out", str(out))  # fmt: skip
    got = json.loads(out.read_text())
    assert (
        got["arm"] == "bifrost"
        and got["rows"] == "heldout"
        and set(got["ratios"]) == {"1.0", "0.5"}
    )
    for entry in got["ratios"].values():
        assert (
            entry["identification"]["candidates"] == 4 and entry["identification"]["chance"] == 0.25
        )
        assert 0 <= entry["identification"]["accuracy"] <= 1 and entry["right"] > 0
        assert entry["wrong_minus_right"] == pytest.approx(entry["wrong"] - entry["right"])
        assert "paraphrase" in entry  # every image has a second caption

    # our arm: the tokenizer directory holds the codes of this data
    from levelb.precompute import read_latents

    tok, run = _adarq_setup(tmp_path, tiny_vlm)
    _codes(tok, read_latents(np.load(data / "latents_train.npy")))
    out2 = tmp_path / "a.json"
    _cli("--arm", "adarq", "--branch", str(run / "final_trainable.pt"), "--heads",
         str(run / "final_heads.pt"), "--tok", str(tok), "--data", str(data), "--vlm", tiny_vlm,
         "--rows", "train", "--ratios", "1.0", "--out", str(out2))  # fmt: skip
    got2 = json.loads(out2.read_text())
    assert got2["score"].startswith("code CE") and got2["rows"] == "train"
    assert set(got2["ratios"]) == {"1.0"}


def test_attribute_swaps():
    rng = np.random.default_rng(0)
    got = ts.attribute_swaps("A red bus parked near a tree.", "colour", 7, rng)
    assert len(got) == len(set(got)) == 7 and all(g != "A red bus parked near a tree." for g in got)
    assert all(g.startswith("A ") and g.endswith(" bus parked near a tree.") for g in got)
    assert all(g.split()[1] in ts.ATTRIBUTES["colour"] and g.split()[1] != "red" for g in got)
    # the word's capital is kept; "grey" counts as gray and is never offered as its own swap
    assert ts.attribute_swaps("Red bus", "colour", 1, rng)[0].split()[0].istitle()
    grey = ts.attribute_swaps("a grey cat", "colour", 10, rng)
    assert len(grey) == 10 and "a gray cat" not in grey and "a grey cat" not in grey
    # whole words only, and exactly one attribute word
    assert ts.attribute_swaps("a redhead in a bored mood", "colour", 3, rng) is None
    assert ts.attribute_swaps("a red and blue kite", "colour", 3, rng) is None
    assert ts.attribute_swaps("a kite", "colour", 3, rng) is None
    assert ts.attribute_swaps("Two dogs play", "number", 2, rng)[0].split()[0] in {
        "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"}  # fmt: skip
    assert ts.attribute_swaps("a dog on the left", "position", 1, rng) == ["a dog on the right"]
    with pytest.raises(SystemExit, match="at most"):
        ts.attribute_swaps("a dog on the left", "position", 2, rng)
    # a colour spelling is no number or position word (the runs of 12-30 swapped "grey")
    assert ts.attribute_swaps("a grey cat on the table", "position", 1, rng) is None
    assert ts.attribute_swaps("a grey cat on the table", "number", 3, rng) is None
    assert ts.attribute_swaps("two grey cats", "number", 3, rng) is not None
    for kind, words in ts.ATTRIBUTES.items():  # every swap is a word of its own kind
        for w in words:
            for out in ts.attribute_swaps(f"a {w} thing", kind, len(words) - 1, rng):
                assert out.split()[1] in words and out.split()[1] != w

    caps = [["a dog"], ["a kite", "a red kite flying"], ["two blue cars"], ["a green field"]]
    rows, table = ts.attribute_table(caps, np.array([0, 1, 2, 3]), "colour", 3, n=10, seed=0)
    assert sorted(rows.tolist()) == [1, 2, 3]  # row 0 has no colour caption
    by_row = dict(zip(rows.tolist(), table, strict=True))
    assert by_row[1][0] == "a red kite flying" and len(by_row[1]) == 4  # its qualifying caption
    assert by_row[2][0] == "two blue cars" and all(t.startswith("two ") for t in by_row[2])
    assert len(ts.attribute_table(caps, np.array([0, 1, 2, 3]), "colour", 3, n=2, seed=0)[0]) == 2
    with pytest.raises(SystemExit, match="no caption"):
        ts.attribute_table(caps, np.array([0]), "colour", 3, n=5, seed=0)


def test_cli_attribute_negatives(tiny_vlm, tmp_path):  # noqa: F811
    data = tmp_path / "coco"
    _captions(data)
    caps = json.loads((data / "captions.json").read_text())
    colours = ts.ATTRIBUTES["colour"]
    for i in range(0, 12, 2):  # six of the twelve held-out images get a colour caption
        caps[i].append(f"a {colours[i % len(colours)]} thing number {i}")
    (data / "captions.json").write_text(json.dumps(caps))
    model = bb.build_model(tiny_vlm, inner_dim=HIDDEN)
    bb.set_trainable(model)
    branch = tmp_path / "branch.pt"
    torch.save({n: p.detach() for n, p in model.named_parameters() if p.requires_grad}, branch)
    out = tmp_path / "c.json"
    _cli("--arm", "bifrost", "--branch", str(branch), "--data", str(data), "--vlm", tiny_vlm,
         "--negatives", "colour", "--ratios", "1.0", "--out", str(out))  # fmt: skip
    got = json.loads(out.read_text())
    assert got["negatives"] == "colour" and got["n"] == 6  # only the images that qualify
    entry = got["ratios"]["1.0"]
    assert entry["identification"]["candidates"] == 4 and "paraphrase" not in entry
    right, wrong = got["example"][0], got["example"][1]
    assert right != wrong and right.split()[2:] == wrong.split()[2:]  # one word differs
