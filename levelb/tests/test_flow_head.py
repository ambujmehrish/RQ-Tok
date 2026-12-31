"""The clean-target ("x") flow head: no initial noise survives sampling, whatever the width,
and a new flow head can be trained on a finished run (--fresh-flow, --ema)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from levelb import adarq_model as am
from levelb import adarq_tokenizer as at
from levelb.adarq_diag import load_run
from levelb.flux_text import bf16_bits

from .test_adarq_tokenizer import _latents
from .test_bifrost_build import HIDDEN, tiny_vlm  # noqa: F401  (fixture)
from .test_sem_loss import _batch, _run
from .test_train_branch import _data


def _heads(param, width=32, seed=0):
    torch.manual_seed(seed)
    q = at.make_quantizer(HIDDEN, 16, 4, tau=0.5, adaptive=True)
    books = torch.stack([q._book(k).embed.detach().clone() for k in range(4)])
    books.add_(0.5 * torch.randn_like(books))
    heads = am.AdaRQHeads(HIDDEN, books, 0.7, flow_width=width, flow_depth=2, flow_param=param)
    with torch.no_grad():  # a fresh flow head outputs zero (zero-initialised output layer)
        for p in heads.flow.parameters():
            p.add_(0.2 * torch.randn_like(p))
    return heads


def test_x_head_velocity_is_net_minus_state():
    flow = _heads("x").flow
    g = torch.Generator().manual_seed(1)
    x, cond = torch.randn(9, HIDDEN, generator=g), torch.randn(9, HIDDEN, generator=g)
    t = torch.rand(9, generator=g) * 0.95
    assert torch.allclose(flow(x, t, cond), (flow.net(x, t, cond) - x) / (1 - t)[:, None])
    v_head = _heads("v").flow
    assert torch.equal(v_head(x, t, cond), v_head.net(x, t, cond))
    with pytest.raises(ValueError, match="param"):
        am.FlowHead(HIDDEN, 32, 2, "eps")


def test_x_head_loss_is_the_floored_velocity_loss():
    """flow = mean ||rho_hat - rho||^2 / max(1 - t, X_FLOOR)^2, which is the velocity error
    wherever 1 - t >= X_FLOOR; sem = s^2 ||W (rho_hat - rho)||^2 / C per draw."""
    heads = _heads("x")
    h, z, codes, masked = _batch()
    w = torch.randn(7, HIDDEN, generator=torch.Generator().manual_seed(3))
    torch.manual_seed(5)
    out = heads.loss(h, z, codes, masked, flow_reps=2, sem=w)
    torch.manual_seed(5)  # replay the same draws by hand
    hm, zm, cm = h[masked], z[masked].float(), codes[masked]
    depth = (cm != heads.K).sum(-1)
    zhat = heads.prefixes(cm)[torch.arange(len(cm)), depth]
    rho = ((zm - zhat) / heads.res_rms).repeat(2, 1)
    cond = (hm + heads.res_cond(zhat)).repeat(2, 1)
    t = torch.rand(len(rho))
    eps = torch.randn_like(rho)
    x_t = (1 - t[:, None]) * eps + t[:, None] * rho
    rho_hat = heads.flow.net(x_t, t, cond)
    floor = (1 - t).clamp_min(am.X_FLOOR)[:, None]
    assert (1 - t).min() < am.X_FLOOR  # the floor is exercised
    assert torch.allclose(out["flow"], ((rho_hat - rho) / floor).pow(2).mean(), rtol=1e-4)
    keep = (1 - t) >= am.X_FLOOR  # there, it is the velocity error itself
    v_err = heads.flow(x_t, t, cond) - (rho - eps)
    assert torch.allclose(v_err[keep], ((rho_hat - rho) / floor)[keep], atol=2e-3)
    sem = ((heads.res_rms * (rho_hat - rho)) @ w.t()).pow(2).sum() / w.shape[0] / len(rho)
    assert torch.allclose(out["sem"], sem, rtol=1e-4)
    out["loss"].backward()
    assert heads.flow.out.weight.grad.abs().sum() > 0


def test_x_head_leaves_no_initial_noise():
    """A NARROW clean-target head (width 32 < 64): the sample is the network's last output,
    so outside col(W_out) it is the constant bias part; the velocity head keeps its initial
    noise there."""
    g = torch.Generator().manual_seed(4)
    h, zhat = torch.randn(40, HIDDEN, generator=g), torch.randn(40, HIDDEN, generator=g)

    def outside(heads, seed):
        comp = torch.linalg.svd(heads.flow.out.weight.detach().double())[0][:, 32:].float()
        gen = torch.Generator().manual_seed(seed)
        rho = (heads.residual(h, zhat, flow_steps=8, generator=gen) - zhat) / heads.res_rms
        return rho @ comp, heads.flow.out.bias.detach() @ comp

    x = _heads("x").eval()
    a, bias = outside(x, 1)
    b, _ = outside(x, 2)
    assert torch.allclose(a, bias.expand(40, -1), atol=1e-4)  # no noise, any seed
    assert torch.allclose(a, b, atol=1e-4)
    v = _heads("v").eval()
    a, bias = outside(v, 1)
    assert (a - bias).pow(2).mean() > 0.5  # unit-variance noise is still there

    # the sample is exactly the clean prediction at the last step
    gen = torch.Generator().manual_seed(1)
    xs = torch.randn(40, HIDDEN, generator=gen)
    cond = h + x.res_cond(zhat)
    for i in range(8):
        t = torch.full((40,), i / 8)
        last = x.flow.net(xs, t, cond)
        xs = xs + x.flow(xs, t, cond) / 8
    gen = torch.Generator().manual_seed(1)
    got = x.residual(h, zhat, flow_steps=8, generator=gen)
    assert torch.allclose(got, zhat + x.res_rms * last, atol=1e-4)

    with pytest.raises(ValueError, match="null_denoise"):
        x.residual(h, zhat, flow_steps=2, null_denoise=True)


def test_x_head_residual_temperature():
    """beta = 0 is the mean of the clean prediction at t = 0 over the noise draws."""
    heads = _heads("x").eval()
    g = torch.Generator().manual_seed(4)
    h, zhat = torch.randn(12, HIDDEN, generator=g), torch.randn(12, HIDDEN, generator=g)
    gen = torch.Generator().manual_seed(11)
    got = heads.residual(h, zhat, flow_steps=8, generator=gen, mean_beta=0.0, mean_draws=3)
    gen = torch.Generator().manual_seed(11)
    torch.randn(12, HIDDEN, generator=gen)  # the sample's own start, drawn first
    eps = torch.randn(36, HIDDEN, generator=gen)
    cond = (h + heads.res_cond(zhat)).repeat(3, 1)
    mu = heads.flow.net(eps, torch.zeros(36), cond).reshape(3, 12, -1).mean(0)
    assert torch.allclose(got, zhat + heads.res_rms * mu, atol=1e-4)


def test_fresh_full_width_flow_head_with_ema(tiny_vlm, tmp_path):  # noqa: F811
    data, tok = tmp_path / "data", tmp_path / "tok"
    data.mkdir()
    _data(data)
    np.save(data / "latents_train.npy", bf16_bits(_latents(n=24, width=HIDDEN)))
    subprocess.run([sys.executable, "-m", "levelb.adarq_tokenizer", "--data", str(data),
                    "--out", str(tok), "--codebook-size", "16", "--steps", "20",
                    "--images-per-step", "8", "--val-images", "4", "--target-mean-depth", "2.5",
                    "--device", "cpu"], check=True, capture_output=True, text=True)  # fmt: skip
    base = tmp_path / "base"
    _run(data, tok, base, tiny_vlm)

    new = tmp_path / "new"
    wide = ("--init-from", str(base), "--train-only", "flow", "--fresh-flow",
            "--flow-width", str(HIDDEN), "--flow-depth", "1", "--flow-param", "x")  # fmt: skip
    r = _run(data, tok, new, tiny_vlm, *wide, "--ema", "0.5", "--max-steps", "3")
    assert "stopped at step 3/5" in r.stdout
    assert not (new / "final_heads.pt").exists()
    r = _run(data, tok, new, tiny_vlm, *wide, "--ema", "0.5")  # resume, average included
    assert "[resume] step 3" in r.stdout and "finished 5 steps" in r.stdout

    cfg = json.loads((new / "config.json").read_text())
    assert (cfg["flow_param"], cfg["flow_width"], cfg["flow_depth"]) == ("x", HIDDEN, 1)
    b_h = torch.load(base / "final_heads.pt")
    avg, raw = torch.load(new / "final_heads.pt"), torch.load(new / "final_heads_raw.pt")
    assert avg.keys() == raw.keys()
    assert avg["flow.out.weight"].shape == (HIDDEN, HIDDEN)  # the new head's own shape
    assert b_h["flow.out.weight"].shape == (HIDDEN, 32)
    for k in avg:
        if k.startswith(("flow.", "res_cond.")):
            continue
        assert torch.equal(avg[k], b_h[k]) and torch.equal(raw[k], b_h[k]), k  # code head kept
    assert not torch.equal(avg["flow.out.weight"], raw["flow.out.weight"])  # an average
    assert raw["flow.out.weight"].abs().sum() > 0  # trained away from its zero initialisation
    b_tr, n_tr = torch.load(base / "final_trainable.pt"), torch.load(new / "final_trainable.pt")
    assert b_tr.keys() == n_tr.keys() and all(torch.equal(b_tr[k], n_tr[k]) for k in b_tr)

    # the loaders rebuild the head from the run's own record
    books, res_rms, _, _ = at.load_books(str(tok / "tokenizer.pt"))
    _, heads, _, _ = load_run(new, tiny_vlm, HIDDEN, books, res_rms, torch.device("cpu"))
    assert heads.flow.param == "x" and heads.flow.out.weight.shape == (HIDDEN, HIDDEN)
    assert torch.equal(heads.flow.out.weight, avg["flow.out.weight"])

    # a second stage for the same head (the tuning-set extension of 2026-12-31): it starts from
    # the averaged head, and the branch and the code head stay as they were
    more = tmp_path / "more"
    cont = ("--init-from", str(new), "--train-only", "flow", "--flow-width", str(HIDDEN),
            "--flow-depth", "1", "--flow-param", "x", "--ema", "0.5")  # fmt: skip
    assert "finished 5 steps" in _run(data, tok, more, tiny_vlm, *cont).stdout
    m_avg = torch.load(more / "final_heads.pt")
    assert m_avg.keys() == avg.keys()
    for k in m_avg:
        moved = k.startswith(("flow.", "res_cond."))
        assert torch.equal(m_avg[k], avg[k]) != moved or m_avg[k].numel() == 0, k
    m_tr = torch.load(more / "final_trainable.pt")
    assert all(torch.equal(b_tr[k], m_tr[k]) for k in b_tr)

    def fails(*extra, out="x"):
        cmd = [sys.executable, "-m", "levelb.train_adarq", "--data", str(data), "--tok", str(tok),
               "--out", str(tmp_path / out), "--vlm", tiny_vlm, "--batch", "4", "--warmup", "2",
               "--flow-width", "32", "--flow-depth", "2", "--device", "cpu", *extra]  # fmt: skip
        bad = subprocess.run(cmd, capture_output=True, text=True)
        assert bad.returncode != 0
        return bad.stderr + bad.stdout

    assert "--init-from" in fails("--fresh-flow")
    assert "--train-only flow" in fails("--ema", "0.9")
    msg = fails("--init-from", str(base), "--train-only", "flow", "--flow-param", "x")
    assert "--fresh-flow" in msg  # a different head needs the explicit flag


def test_no_codes_head_models_the_whole_latent():
    """codes_off: the loss is the flow loss on rho = z / s with zhat = 0 and no code term;
    sampling skips the codes (depth 0) and returns s x the flow's sample."""
    heads = _heads("x")
    heads.codes_off = True
    h, z, codes, masked = _batch()
    torch.manual_seed(5)
    out = heads.loss(h, z, codes, masked, flow_reps=2)
    assert float(out["code_ce"]) == 0.0
    torch.manual_seed(5)
    hm, zm = h[masked], z[masked].float()
    rho = (zm / heads.res_rms).repeat(2, 1)
    cond = (hm + heads.res_cond(torch.zeros_like(zm))).repeat(2, 1)
    t = torch.rand(len(rho))
    eps = torch.randn_like(rho)
    x_t = (1 - t[:, None]) * eps + t[:, None] * rho
    rho_hat = heads.flow.net(x_t, t, cond)
    want = ((rho_hat - rho) / (1 - t).clamp_min(am.X_FLOOR)[:, None]).pow(2).mean()
    assert torch.allclose(out["flow"], want, rtol=1e-4)
    out["loss"].backward()
    assert heads.code_out[0].weight.grad is None  # the code head takes no part

    heads.eval()
    g = torch.Generator().manual_seed(4)
    hs = torch.randn(10, HIDDEN, generator=g)
    lat, depth = heads.sample(hs, greedy=True, flow_steps=4,
                              generators={k: torch.Generator().manual_seed(1)
                                          for k in ("code", "halt", "res")})  # fmt: skip
    assert lat.shape == (10, HIDDEN) and (depth == 0).all()
    st: dict = {}  # the sampler's code-information log must still get its keys
    heads.sample(hs, torch.randn(10, HIDDEN, generator=g), cfg_weight=2.0, flow_steps=2,
                 generator=torch.Generator().manual_seed(1), stats=st)  # fmt: skip
    assert set(st) == {"kl", "ent_cond", "ent_used", "n"}
    assert all(v.shape == (heads.D,) and not v.any() for v in st.values())
    ref = heads.residual(hs, torch.zeros(10, HIDDEN), flow_steps=4,
                         generator=torch.Generator().manual_seed(1))  # fmt: skip
    assert torch.allclose(lat, ref, atol=1e-5)


def test_no_codes_training_run(tiny_vlm, tmp_path):  # noqa: F811
    data, tok = tmp_path / "data", tmp_path / "tok"
    data.mkdir()
    _data(data)
    np.save(data / "latents_train.npy", bf16_bits(_latents(n=24, width=HIDDEN)))
    subprocess.run([sys.executable, "-m", "levelb.adarq_tokenizer", "--data", str(data),
                    "--out", str(tok), "--codebook-size", "16", "--steps", "20",
                    "--images-per-step", "8", "--val-images", "4", "--target-mean-depth", "2.5",
                    "--device", "cpu"], check=True, capture_output=True, text=True)  # fmt: skip
    base = tmp_path / "base"
    _run(data, tok, base, tiny_vlm)
    new = tmp_path / "nocodes"
    r = _run(data, tok, new, tiny_vlm, "--init-from", str(base), "--train-only", "flow",
             "--fresh-flow", "--flow-param", "x", "--no-codes", "--ema", "0.5")  # fmt: skip
    assert "latent RMS" in r.stdout and "finished 5 steps" in r.stdout
    cfg = json.loads((new / "config.json").read_text())
    _, tok_rms, _, _ = at.load_books(str(tok / "tokenizer.pt"))
    assert cfg["codes_off"] is True and cfg["res_rms"] != tok_rms
    books, _, _, _ = at.load_books(str(tok / "tokenizer.pt"))
    _, heads, _, _ = load_run(new, tiny_vlm, HIDDEN, books, tok_rms, torch.device("cpu"))
    assert heads.codes_off and heads.res_rms == cfg["res_rms"]
    with pytest.raises(subprocess.CalledProcessError):  # needs a fresh, flow-only head
        _run(data, tok, tmp_path / "bad", tiny_vlm, "--no-codes")
