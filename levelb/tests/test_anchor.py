"""Anchored bridge: deviation codes, heads, training loop and the single-pass sampler (code
tests on tiny random models)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import torch

from levelb import bifrost_build as bb
from levelb.anchor_codes import encode
from levelb.anchor_model import AnchoredAdaRQ, DeviationHead
from levelb.sample import mar_decode, mar_decode_anchor

from .test_bifrost_build import HIDDEN, tiny_vlm  # noqa: F401  (fixture)
from .test_controlnet import tiny_flux, transformer  # noqa: F401  (fixtures)
from .test_sample import _setup
from .test_train_branch import _data


def _head(seed=0):
    torch.manual_seed(seed)
    head = DeviationHead(HIDDEN, res_rms=1.5, width=32, depth=2)
    with torch.no_grad():  # a fresh flow head outputs zero (zero-initialised output layer)
        for p in head.flow.parameters():
            p.add_(0.2 * torch.randn_like(p))
    return head


def _books(seed=0, k=16, depth=4):
    g = torch.Generator().manual_seed(seed)
    scales = torch.tensor([1.0, 0.5, 0.25, 0.125])[:depth, None, None]
    books = torch.randn(depth, k, HIDDEN, generator=g) * scales
    books[:, 0] = 0  # the reserved zero codeword
    return books


def test_head_loss_and_gradients():
    head = _head()
    g = torch.Generator().manual_seed(1)
    h, mu = torch.randn(40, HIDDEN, generator=g), torch.randn(40, HIDDEN, generator=g)
    z = mu + 1.5 * torch.randn(40, HIDDEN, generator=g)
    out = head.loss(h, mu, z, reps=4)
    assert torch.isfinite(out["loss"]) and abs(float(out["rho_ms"]) - 1.0) < 0.2
    assert 1.5 < float(out["zero_predictor"]) < 2.5  # E||rho - eps||^2 = 2 for unit rho
    out["loss"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    assert head.mu_cond.weight.grad.abs().sum() > 0


def test_sample_is_anchored_and_linear_in_beta():
    head = _head().eval()
    g = torch.Generator().manual_seed(2)
    h, mu = torch.randn(16, HIDDEN, generator=g), torch.randn(16, HIDDEN, generator=g)

    def run(beta):
        g3 = torch.Generator().manual_seed(3)
        lat, depth = head.sample(h, mu, beta, flow_steps=4, generator=g3)
        assert depth is None  # no codes in the flow-only head
        return lat

    assert torch.equal(run(0.0), mu)  # beta 0: the regression output itself
    full, half = run(1.0), run(0.5)
    assert not torch.allclose(full, mu, atol=1e-3)
    assert torch.allclose(half - mu, 0.5 * (full - mu), atol=1e-5)


def test_encode_depth_rule_and_reconstruction():
    books = _books()
    g = torch.Generator().manual_seed(1)
    delta = torch.randn(300, HIDDEN, generator=g) * torch.rand(300, 1, generator=g) * 2
    scale = float(delta.pow(2).mean().sqrt())
    codes, depth, zhat, ratios = encode(books, delta, tau=0.6, scale=scale, chunk=64)
    assert codes.shape == (300, 4) and ratios.shape == (300, 4)
    assert (ratios[:, 1:] <= ratios[:, :-1] + 1e-6).all()  # a level never increases the error
    assert depth.min() >= 1 and depth.max() <= 4 and len(depth.unique()) > 1
    for i in range(300):
        d = int(depth[i])
        assert (codes[i, :d] < 16).all() and (codes[i, d:] == 16).all()  # <halt> suffix
        assert d == 4 or ratios[i, d - 1] < 0.6  # stopped because the error became small
        assert d == 1 or ratios[i, d - 2] >= 0.6  # ... and not before
        rebuilt = sum(books[lvl][codes[i, lvl]] for lvl in range(d))
        assert torch.allclose(zhat[i], rebuilt, atol=1e-5)
    # an absolute rule: small deviations stop earlier than large ones
    norm = delta.norm(dim=-1)
    small, large = norm < norm.median(), norm >= norm.median()
    assert depth[small].float().mean() < depth[large].float().mean()
    # prefix-nested: a looser threshold only truncates the codes
    codes2, depth2, _, _ = encode(books, delta, tau=1.2, scale=scale)
    assert (depth2 <= depth).all()
    for i in range(0, 300, 7):
        assert torch.equal(codes2[i, : int(depth2[i])], codes[i, : int(depth2[i])])


def test_anchored_adarq_loss_and_sample():
    torch.manual_seed(0)
    head = AnchoredAdaRQ(HIDDEN, _books(), scale=1.0, tau=0.6, res_rms=0.5, width=32, depth=2)
    with torch.no_grad():
        for p in head.heads.flow.parameters():
            p.add_(0.2 * torch.randn_like(p))
    g = torch.Generator().manual_seed(2)
    h, mu = torch.randn(48, HIDDEN, generator=g), torch.randn(48, HIDDEN, generator=g)
    z = mu + torch.randn(48, HIDDEN, generator=g)
    out = head.loss(h, mu, z)
    assert torch.isfinite(out["loss"]) and 1.0 <= float(out["mean_depth"]) <= 4.0
    out["loss"].backward()
    assert head.mu_cond.weight.grad.abs().sum() > 0
    assert head.heads.code_out[0].weight.grad.abs().sum() > 0
    head.eval()

    def run(beta, **kw):
        g5 = torch.Generator().manual_seed(5)
        return head.sample(h, mu, beta, flow_steps=2, generator=g5, **kw)

    lat0, dep = run(0.0)
    assert torch.equal(lat0, mu) and dep.min() >= 1 and dep.max() <= 4
    full, _ = run(1.0)
    half, _ = run(0.5)
    assert torch.allclose(half - mu, 0.5 * (full - mu), atol=1e-5)
    assert not torch.allclose(run(1.0, greedy=True)[0], full)


def test_decode_with_beta_zero_is_bifrost(tiny_vlm):  # noqa: F811
    """One conditional pass per step reproduces upstream's two-half loop at weight 1."""
    model = bb.build_model(tiny_vlm, inner_dim=HIDDEN).float().eval()
    conv = bb.make_conversation()
    prompts = ["tench", "goldfish"]
    ref, revealed_ref = mar_decode(model, conv, prompts, np_seed=0)
    tok, revealed, _ = mar_decode_anchor(model, _head().eval(), conv, prompts, beta=0.0, np_seed=0)
    assert revealed == revealed_ref == [1] * bb.NUM_TOKENS
    assert torch.allclose(tok, ref, atol=1e-4)
    g0 = torch.Generator().manual_seed(0)
    other, _, depth = mar_decode_anchor(
        model, _head().eval(), conv, prompts, beta=1.0, np_seed=0, flow_steps=2, generator=g0
    )
    assert not torch.allclose(other, ref, atol=1e-3) and not depth.any()


def test_train_resume_and_sample_cli(tiny_vlm, tiny_flux, transformer, tmp_path):  # noqa: F811
    data, branch, cn = _setup(tmp_path, tiny_vlm, tiny_flux, transformer)
    _data(data)  # latents, labels, split (20 train / 4 held-out rows)
    out, out_c, tok = tmp_path / "anchor_dev", tmp_path / "anchor_codes", tmp_path / "anchor_tok"

    def train(run_dir, *extra):
        cmd = [sys.executable, "-m", "levelb.train_anchor", "--data", str(data),
               "--branch", str(branch), "--out", str(run_dir), "--vlm", tiny_vlm, "--batch", "4",
               "--micro-batch", "2", "--warmup", "2", "--epochs", "1", "--save-every", "2",
               "--eval-every", "2", "--eval-n", "4", "--flow-width", "32", "--flow-depth", "2",
               "--rms-images", "8", "--device", "cpu", *extra]  # fmt: skip
        return subprocess.run(cmd, check=True, capture_output=True, text=True)

    # flow-only head, with a stop and a resume
    assert "stopped at step 3/5" in train(out, "--max-steps", "3").stdout
    cfg = json.loads((out / "config.json").read_text())
    r = train(out)
    assert "[resume] step 3" in r.stdout and "finished 5 steps" in r.stdout
    cfg2 = json.loads((out / "config.json").read_text())
    assert cfg["res_rms"] == cfg2["res_rms"] > 0  # measured once, kept across the resume
    assert cfg2["head_parameters"] > 0 and cfg2["variant"] == "flow"
    ema, raw = torch.load(out / "final_dev_head.pt"), torch.load(out / "final_dev_head_raw.pt")
    assert raw["flow.out.weight"].abs().sum() > 0  # left its zero init
    assert abs(float(ema["res_rms"]) - cfg2["res_rms"]) < 1e-6  # stored with the head (fp32)
    recs = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert any("heldout_loss" in rec for rec in recs)

    # code-based variant: deviation tokenizer -> anchored AdaRQ-Flow heads
    subprocess.run(
        [sys.executable, "-m", "levelb.anchor_tokenizer", "--data", str(data),
         "--branch", str(branch), "--out", str(tok), "--vlm", tiny_vlm, "--codebook-size", "16",
         "--steps", "20", "--images-per-step", "4", "--val-images", "4", "--rms-images", "8",
         "--target-mean-depth", "2.5", "--device", "cpu"],  # fmt: skip
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    tj = json.loads((tok / "tokenizer.json").read_text())
    assert abs(tj["val_mean_depth"] - 2.5) < 0.4 and 0 < tj["energy_left_by_codes"] < 1
    assert tj["scale"] > 0 and tj["res_rms"] > 0 and sum(tj["val_depth_hist"]) > 0
    left = tj["energy_left_per_depth"]
    assert all(a >= b - 1e-6 for a, b in zip(left, left[1:], strict=False))
    assert "finished 5 steps" in train(out_c, "--tok", str(tok)).stdout
    cfg_c = json.loads((out_c / "config.json").read_text())
    assert cfg_c["variant"] == "codes+flow" and cfg_c["tau"] == tj["tau"]
    recs_c = [json.loads(x) for x in (out_c / "metrics.jsonl").read_text().splitlines()]
    assert any("heldout_code_ce" in rec and "heldout_mean_depth" in rec for rec in recs_c)

    runs = (("0", out, []), ("0.5", out, []), ("1", out_c, []), ("0.75", out_c, ["--greedy-codes"]))
    for beta, head_dir, extra in runs:
        s = tmp_path / f"s{beta}"
        cmd = [sys.executable, "-m", "levelb.sample", "--arm", "anchor", "--branch", str(branch),
               "--dev-head", str(head_dir / "final_dev_head.pt"), "--dev-beta", beta, *extra,
               "--controlnet", str(cn), "--data", str(data), "--vlm", tiny_vlm,
               "--flux", tiny_flux, "--n", "2", "--seed", "0", "--batch", "2", "--steps", "2",
               "--flow-steps", "2", "--res", "32", "--device", "cpu", "--out", str(s)]  # fmt: skip
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        assert np.load(s / "shard00of01.npz")["arr_0"].shape == (2, 32, 32, 3)
        meta = json.loads((s / "shard00of01.json").read_text())
        assert meta["dev_beta"] == float(beta)
        if head_dir == out_c:
            assert 1.0 <= meta["mean_depth"] <= 4.0  # the code depths are logged
        else:
            assert meta["mean_depth"] is None
