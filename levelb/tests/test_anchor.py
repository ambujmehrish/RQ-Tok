"""Anchored bridge: deviation head, its training loop and the single-pass sampler (code
tests on tiny random models)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import torch

from levelb import bifrost_build as bb
from levelb.anchor_model import DeviationHead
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
        return head.sample(h, mu, beta, flow_steps=4, generator=torch.Generator().manual_seed(3))

    assert torch.equal(run(0.0), mu)  # beta 0: the regression output itself
    full, half = run(1.0), run(0.5)
    assert not torch.allclose(full, mu, atol=1e-3)
    assert torch.allclose(half - mu, 0.5 * (full - mu), atol=1e-5)


def test_decode_with_beta_zero_is_bifrost(tiny_vlm):  # noqa: F811
    """One conditional pass per step reproduces upstream's two-half loop at weight 1."""
    model = bb.build_model(tiny_vlm, inner_dim=HIDDEN).float().eval()
    conv = bb.make_conversation()
    prompts = ["tench", "goldfish"]
    ref, revealed_ref = mar_decode(model, conv, prompts, np_seed=0)
    tok, revealed = mar_decode_anchor(model, _head().eval(), conv, prompts, beta=0.0, np_seed=0)
    assert revealed == revealed_ref == [1] * bb.NUM_TOKENS
    assert torch.allclose(tok, ref, atol=1e-4)
    other, _ = mar_decode_anchor(
        model,
        _head().eval(),
        conv,
        prompts,
        beta=1.0,
        np_seed=0,
        flow_steps=2,
        generator=torch.Generator().manual_seed(0),
    )
    assert not torch.allclose(other, ref, atol=1e-3)


def test_train_resume_and_sample_cli(tiny_vlm, tiny_flux, transformer, tmp_path):  # noqa: F811
    data, branch, cn = _setup(tmp_path, tiny_vlm, tiny_flux, transformer)
    _data(data)  # latents, labels, split (20 train / 4 held-out rows)
    out = tmp_path / "anchor_dev"
    base = [
        sys.executable,
        "-m",
        "levelb.train_anchor",
        "--data",
        str(data),
        "--branch",
        str(branch),
        "--out",
        str(out),
        "--vlm",
        tiny_vlm,
        "--batch",
        "4",
        "--micro-batch",
        "2",
        "--warmup",
        "2",
        "--epochs",
        "1",
        "--save-every",
        "2",
        "--eval-every",
        "2",
        "--eval-n",
        "4",
        "--flow-width",
        "32",
        "--flow-depth",
        "2",
        "--rms-images",
        "8",
        "--device",
        "cpu",
    ]
    r = subprocess.run(base + ["--max-steps", "3"], check=True, capture_output=True, text=True)
    assert "stopped at step 3/5" in r.stdout
    cfg = json.loads((out / "config.json").read_text())
    r = subprocess.run(base, check=True, capture_output=True, text=True)
    assert "[resume] step 3" in r.stdout and "finished 5 steps" in r.stdout
    cfg2 = json.loads((out / "config.json").read_text())
    assert cfg["res_rms"] == cfg2["res_rms"] > 0  # measured once, kept across the resume
    assert cfg2["head_parameters"] > 0
    ema, raw = torch.load(out / "final_dev_head.pt"), torch.load(out / "final_dev_head_raw.pt")
    assert raw["flow.out.weight"].abs().sum() > 0  # left its zero init
    assert abs(float(ema["res_rms"]) - cfg2["res_rms"]) < 1e-6  # stored with the head (fp32)
    recs = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert any("heldout_loss" in rec for rec in recs)

    imgs = {}
    for beta in ("0", "0.5"):
        s = tmp_path / f"s{beta}"
        cmd = [
            sys.executable,
            "-m",
            "levelb.sample",
            "--arm",
            "anchor",
            "--branch",
            str(branch),
            "--dev-head",
            str(out / "final_dev_head.pt"),
            "--dev-beta",
            beta,
            "--controlnet",
            str(cn),
            "--data",
            str(data),
            "--vlm",
            tiny_vlm,
            "--flux",
            tiny_flux,
            "--n",
            "2",
            "--seed",
            "0",
            "--batch",
            "2",
            "--steps",
            "2",
            "--flow-steps",
            "2",
            "--res",
            "32",
            "--device",
            "cpu",
            "--out",
            str(s),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        imgs[beta] = np.load(s / "shard00of01.npz")["arr_0"]
        assert imgs[beta].shape == (2, 32, 32, 3)
        assert json.loads((s / "shard00of01.json").read_text())["dev_beta"] == float(beta)
