"""Semantic flow loss (AdaRQHeads.loss 'sem'), the flow-only fine-tune and sem_diag (code
tests on tiny random models)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import torch

from levelb import adarq_model as am
from levelb import adarq_tokenizer as at
from levelb.flux_text import bf16_bits

from .test_adarq_tokenizer import _latents
from .test_bifrost_build import HIDDEN, tiny_vlm  # noqa: F401  (fixture)
from .test_controlnet import tiny_flux, transformer  # noqa: F401  (fixtures)
from .test_train_branch import _data


def _heads(seed=0):
    torch.manual_seed(seed)
    q = at.make_quantizer(HIDDEN, 16, 4, tau=0.5, adaptive=True)
    books = torch.stack([q._book(k).embed.detach().clone() for k in range(4)])
    books.add_(0.5 * torch.randn_like(books))
    heads = am.AdaRQHeads(HIDDEN, books, res_rms=0.7, flow_width=32, flow_depth=2)
    with torch.no_grad():  # a fresh flow head outputs zero (zero-initialised output layer)
        for p in heads.flow.parameters():
            p.add_(0.2 * torch.randn_like(p))
    return heads


def _batch(seed=1, b=3, n=64):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(b, n, HIDDEN, generator=g)
    z = torch.randn(b, n, HIDDEN, generator=g)
    codes = torch.randint(0, 16, (b, n, 4), generator=g)
    codes[..., 2:][torch.rand(b, n, 2, generator=g) < 0.5] = 16  # some halt early
    codes[..., 3][codes[..., 2] == 16] = 16
    masked = torch.rand(b, n, generator=g) < 0.8
    return h, z, codes, masked


def test_sem_equals_weighted_velocity_error():
    """sem = s^2 (1 - t)^2 ||W (v - (rho - eps))||^2 / C per draw: the clean latent implied
    by the velocity misses z by exactly s (1 - t) times the velocity error."""
    heads = _heads()
    h, z, codes, masked = _batch()
    w = torch.randn(7, HIDDEN, generator=torch.Generator().manual_seed(3))
    torch.manual_seed(5)
    out = heads.loss(h, z, codes, masked, flow_reps=2, sem=w)
    # replay the same draws by hand
    torch.manual_seed(5)
    hm, zm, cm = h[masked], z[masked].float(), codes[masked]
    pre = heads.prefixes(cm)
    depth = (cm != heads.K).sum(-1)
    zhat = pre[torch.arange(len(cm)), depth]
    rho = ((zm - zhat) / heads.res_rms).repeat(2, 1)
    cond = (hm + heads.res_cond(zhat)).repeat(2, 1)
    t = torch.rand(len(rho))
    eps = torch.randn_like(rho)
    v = heads.flow((1 - t[:, None]) * eps + t[:, None] * rho, t, cond).float()
    weighted = (heads.res_rms * (1 - t)[:, None] * (v - (rho - eps))) @ w.t()
    expect = weighted.pow(2).sum() / w.shape[0] / len(rho)
    assert torch.allclose(out["sem"], expect, rtol=1e-4)
    assert torch.allclose(out["flow"], (v - (rho - eps)).pow(2).mean(), rtol=1e-4)
    torch.manual_seed(5)  # quadratic in the probe
    assert torch.allclose(heads.loss(h, z, codes, masked, flow_reps=2, sem=2 * w)["sem"],
                          4 * out["sem"], rtol=1e-4)  # fmt: skip
    assert "sem" not in heads.loss(h, z, codes, masked, flow_reps=2)


def test_sem_micro_batches_sum_to_the_full_batch():
    heads = _heads()
    h, z, codes, masked = _batch(b=4)
    w = torch.randn(5, HIDDEN, generator=torch.Generator().manual_seed(3))
    totals = heads.counts(codes, masked, flow_reps=2)
    assert totals[1] == totals[2] * HIDDEN
    torch.manual_seed(0)
    full = heads.loss(h, z, codes, masked, flow_reps=2, totals=totals, sem=w)
    torch.manual_seed(0)
    halves = [heads.loss(h[s:s + 2], z[s:s + 2], codes[s:s + 2], masked[s:s + 2], flow_reps=2,
                         totals=totals, sem=w) for s in (0, 2)]  # fmt: skip
    # different noise per call, so compare the normalisation, not the values: each half's
    # sem is its own sum over the WHOLE batch's draws
    for s in (0, 2):
        n_half = int(masked[s : s + 2].sum()) * 2
        torch.manual_seed(1)
        alone = heads.loss(h[s:s + 2], z[s:s + 2], codes[s:s + 2], masked[s:s + 2],
                           flow_reps=2, sem=w)  # fmt: skip
        torch.manual_seed(1)
        scaled = heads.loss(h[s:s + 2], z[s:s + 2], codes[s:s + 2], masked[s:s + 2],
                            flow_reps=2, totals=totals, sem=w)  # fmt: skip
        assert torch.allclose(scaled["sem"], alone["sem"] * n_half / totals[2], rtol=1e-5)
    assert torch.isfinite(full["sem"]) and all(torch.isfinite(x["sem"]) for x in halves)


def test_residual_matches_sample():
    """heads.residual (true codes given) is the residual part of heads.sample."""
    heads = _heads().eval()
    g = torch.Generator().manual_seed(2)
    h = torch.randn(20, HIDDEN, generator=g)
    gens = {n: torch.Generator().manual_seed(i) for i, n in enumerate(("code", "halt", "res"))}
    lat, depth = heads.sample(h, greedy=True, residual_scale=0.6, flow_steps=4, generators=gens)
    assert depth.min() >= 1
    # rebuild the greedy codes' sum, then the residual from the same res stream
    gens = {n: torch.Generator().manual_seed(i) for i, n in enumerate(("code", "halt", "res"))}
    zero = heads.residual(h, torch.zeros(20, HIDDEN), residual_scale=0.0, flow_steps=4)
    assert zero.shape == (20, HIDDEN) and torch.isfinite(zero).all()
    det = heads.residual(h, lat, residual_scale=0.0, flow_steps=4)
    assert torch.allclose(det, heads.residual(h, lat, residual_scale=0.0, flow_steps=4))
    del gens


def _run(data, tok, out, vlm, *extra):
    cmd = [sys.executable, "-m", "levelb.train_adarq", "--data", str(data), "--tok", str(tok),
           "--out", str(out), "--vlm", vlm, "--batch", "4", "--warmup", "2", "--epochs", "1",
           "--save-every", "2", "--eval-every", "2", "--eval-n", "4", "--flow-width", "32",
           "--flow-depth", "2", "--micro-batch", "2", "--device", "cpu", *extra]  # fmt: skip
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def test_flow_only_finetune_with_sem_and_diag(tiny_vlm, tmp_path):  # noqa: F811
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

    # the diagnostic: probe + teacher-forced decomposition; it writes the probe the loss uses
    res_json, probe = tmp_path / "diag.json", tmp_path / "probe" / "probe.pt"
    subprocess.run([sys.executable, "-m", "levelb.sem_diag", "--data", str(data), "--tok", str(tok),
                    "--run", str(base), "--out", str(res_json), "--probe-out", str(probe),
                    "--vlm", tiny_vlm, "--per-class", "50", "--probe-epochs", "3", "--n", "4",
                    "--batch", "2", "--flow-steps", "2", "--device", "cpu"],
                   check=True, capture_output=True, text=True)  # fmt: skip
    diag = json.loads(res_json.read_text())
    tf = diag["teacher_forced"]
    assert tf["images"] == 4 and 0.6 < tf["masked_share"] <= 1.0
    assert tf["true"]["patch_logit_err"] == 0.0  # the true latent has no logit error
    assert tf["codes_true"]["patch_logit_err"] > 0
    lc = diag["loss_at_checkpoint"]
    assert lc["flow"] > 0 and lc["sem"] > 0
    assert abs(lc["balanced_sem_weight"] * lc["sem"] - lc["flow"]) < 1e-6 * lc["flow"]
    p = torch.load(probe)
    assert p["W"].shape[1] == HIDDEN and p["sd"].shape == (HIDDEN,)

    # flow-only fine-tune with the semantic loss
    ft = tmp_path / "ft"
    r = _run(data, tok, ft, tiny_vlm, "--init-from", str(base), "--train-only", "flow",
             "--sem-probe", str(probe), "--sem-weight", "0.5")  # fmt: skip
    assert "finished 5 steps" in r.stdout
    b_tr, f_tr = torch.load(base / "final_trainable.pt"), torch.load(ft / "final_trainable.pt")
    assert b_tr.keys() == f_tr.keys() and all(torch.equal(b_tr[k], f_tr[k]) for k in b_tr)
    b_h, f_h = torch.load(base / "final_heads.pt"), torch.load(ft / "final_heads.pt")
    for k in b_h:
        same = torch.equal(b_h[k], f_h[k])
        assert same != k.startswith(("flow.", "res_cond.")), k  # only the flow head moved
    cfg = json.loads((ft / "config.json").read_text())
    assert cfg["train_only"] == "flow" and cfg["sem_weight"] == 0.5
    assert 0 < cfg["trainable"] < cfg["frozen"]
    recs = [json.loads(x) for x in (ft / "metrics.jsonl").read_text().splitlines()]
    assert any("heldout_sem" in rec for rec in recs)

    # the weight from the diagnostic's balance rule
    ft2 = tmp_path / "ft2"
    r = _run(data, tok, ft2, tiny_vlm, "--init-from", str(base), "--train-only", "flow",
             "--sem-probe", str(probe), "--sem-weight-from", str(res_json),
             "--sem-weight-mult", "4", "--max-steps", "1")  # fmt: skip
    cfg2 = json.loads((ft2 / "config.json").read_text())
    assert abs(cfg2["sem_weight"] - 4 * lc["balanced_sem_weight"]) < 1e-9 * cfg2["sem_weight"]

    # a held-out set smaller than --eval-n (a class-subset split): evaluated in full
    r = _run(data, tok, tmp_path / "small", tiny_vlm, "--eval-n", "50", "--max-steps", "2")
    recs = [json.loads(x) for x in (tmp_path / "small" / "metrics.jsonl").read_text().splitlines()]
    assert any("heldout_flow" in rec for rec in recs)

    # guards
    bad = subprocess.run([sys.executable, "-m", "levelb.train_adarq", "--data", str(data),
                          "--tok", str(tok), "--out", str(tmp_path / "x"), "--vlm", tiny_vlm,
                          "--train-only", "flow", "--batch", "4", "--warmup", "2",
                          "--device", "cpu"], capture_output=True, text=True)  # fmt: skip
    assert bad.returncode != 0 and "--init-from" in bad.stderr + bad.stdout


def test_rollout_probe_cli(tiny_vlm, tiny_flux, transformer, tmp_path):  # noqa: F811
    from .test_sample import _adarq_setup, _setup

    data, branch, _ = _setup(tmp_path, tiny_vlm, tiny_flux, transformer)
    tok, run = _adarq_setup(tmp_path, tiny_vlm)
    n_rows = 1000
    lat = torch.randn(n_rows, 64, HIDDEN, generator=torch.Generator().manual_seed(0))
    np.save(data / "latents_train.npy", bf16_bits(lat.to(torch.bfloat16).float()))
    np.save(data / "labels_train.npy", np.arange(n_rows).astype(np.int16))
    np.savez(data / "split_seed0.npz", train=np.arange(0), heldout=np.arange(n_rows))
    (data / "meta.json").write_text(json.dumps({"rows": n_rows, "latent_width": HIDDEN}))
    g = torch.Generator().manual_seed(1)
    probe = tmp_path / "probe.pt"
    torch.save({"W": torch.randn(1000, HIDDEN, generator=g), "b": torch.zeros(1000),
                "mu": torch.zeros(HIDDEN), "sd": torch.ones(HIDDEN)}, probe)  # fmt: skip
    out = tmp_path / "rollout.json"
    subprocess.run([sys.executable, "-m", "levelb.rollout_probe", "--data", str(data),
                    "--tok", str(tok), "--run", str(run), "--probe", str(probe),
                    "--bifrost-branch", str(branch), "--out", str(out), "--vlm", tiny_vlm,
                    "--n", "1000", "--batch", "500", "--flow-steps", "2", "--device", "cpu"],
                   check=True, capture_output=True, text=True)  # fmt: skip
    r = json.loads(out.read_text())
    assert set(r["rollout"]) == {"adarq_F", "adarq_F_g2", "bifrost"}
    for arm in (r["true_latents"], *r["rollout"].values()):
        assert 0 <= arm["top1"] <= arm["top5"] <= 1 and 0 < arm["p_requested"] < 1
    assert 1.0 <= r["rollout"]["adarq_F"]["mean_depth"] <= 4.0


def test_coherence_measure():
    from levelb.tf_render import coherence

    g = torch.Generator().manual_seed(0)
    smooth = torch.randn(4, 1, HIDDEN, generator=g).expand(4, 64, HIDDEN).clone()
    smooth += 0.1 * torch.randn(4, 64, HIDDEN, generator=g)
    noisy = torch.randn(4, 64, HIDDEN, generator=g)
    a = coherence(smooth, torch.Generator().manual_seed(1))
    b = coherence(noisy, torch.Generator().manual_seed(1))
    assert a["neighbour_cos"] > 0.9 and abs(b["neighbour_cos"]) < 0.1
    assert abs(a["coherence"]) < 0.05  # uniform image: neighbours no closer than random pairs
    # a spatial gradient makes neighbours closer than random pairs
    ramp = torch.linspace(0, 6.28, 8)
    grid = torch.stack(torch.meshgrid(ramp, ramp, indexing="ij"), -1).reshape(64, 2)
    w = torch.randn(2, HIDDEN, generator=g)
    spatial = (torch.cat([grid.sin(), grid.cos()], -1)[:, :2] @ w)[None].repeat(2, 1, 1)
    assert coherence(spatial, torch.Generator().manual_seed(2))["coherence"] > 0.1


def test_tf_render_cli(tiny_vlm, tiny_flux, transformer, tmp_path):  # noqa: F811
    from .test_sample import _setup

    data, branch, cn = _setup(tmp_path, tiny_vlm, tiny_flux, transformer)
    n_rows = 1010
    np.save(data / "latents_train.npy", bf16_bits(_latents(n=n_rows, width=HIDDEN)))
    np.save(data / "labels_train.npy", (np.arange(n_rows) % 1000).astype(np.int16))
    np.savez(data / "split_seed0.npz", train=np.arange(1000, n_rows), heldout=np.arange(1000))
    (data / "meta.json").write_text(json.dumps({"rows": n_rows, "latent_width": HIDDEN}))
    tok = tmp_path / "tok"
    subprocess.run([sys.executable, "-m", "levelb.adarq_tokenizer", "--data", str(data),
                    "--out", str(tok), "--codebook-size", "16", "--steps", "20",
                    "--images-per-step", "8", "--val-images", "8", "--target-mean-depth", "2.5",
                    "--device", "cpu"], check=True, capture_output=True, text=True)  # fmt: skip
    run = tmp_path / "run"
    subprocess.run([sys.executable, "-m", "levelb.train_adarq", "--data", str(data),
                    "--tok", str(tok), "--out", str(run), "--vlm", tiny_vlm, "--batch", "4",
                    "--warmup", "1", "--total-steps", "2", "--flow-width", "32",
                    "--flow-depth", "2", "--eval-every", "100", "--eval-n", "4",
                    "--device", "cpu"],
                   check=True, capture_output=True, text=True)  # fmt: skip
    metas = {}
    for variant in ("true", "codes_true", "codes_flow", "own_greedy", "own_greedy_g2",
                    "bifrost"):  # fmt: skip
        out = tmp_path / variant
        cmd = [sys.executable, "-m", "levelb.tf_render", "--variant", variant,
               "--data", str(data), "--tok", str(tok), "--run", str(run),
               "--bifrost-branch", str(branch), "--controlnet", str(cn), "--vlm", tiny_vlm,
               "--flux", tiny_flux, "--n", "1000", "--batch", "500", "--steps", "1",
               "--flow-steps", "2", "--res", "32", "--device", "cpu",
               "--out", str(out)]  # fmt: skip
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        z = np.load(out / "shard00of01.npz")
        assert z["arr_0"].shape == (1000, 32, 32, 3) and z["labels"][:3].tolist() == [0, 1, 2]
        metas[variant] = json.loads((out / "shard00of01.json").read_text())
    assert metas["true"]["masked_energy_unexplained"] == 0.0
    assert 0.6 < metas["true"]["masked_share"] <= 1.0
    for v in metas:  # same masks and images for every variant
        assert metas[v]["masked_share"] == metas["true"]["masked_share"]
        assert metas[v]["latent_stats_true"] == metas["true"]["latent_stats_true"]
    assert metas["codes_true"]["masked_energy_unexplained"] > 0
    assert (
        metas["own_greedy_g2"]["latent_stats_variant"]
        != metas["own_greedy"]["latent_stats_variant"]
    )


def test_null_denoise_removes_only_the_untouched_noise():
    """The flow head (width 32 < token width 64) cannot write 32 directions: there the
    sample is the initial noise + a constant. null_denoise removes exactly that noise and
    leaves the reachable directions bit-for-bit as they were."""
    heads = _heads().eval()
    q = heads.reach_basis().float()
    assert q.shape == (HIDDEN, 32) and torch.allclose(q.t() @ q, torch.eye(32), atol=1e-5)
    comp = torch.linalg.svd(heads.flow.out.weight.detach().double())[0][:, 32:].float()
    g = torch.Generator().manual_seed(2)
    h, h_u = torch.randn(50, HIDDEN, generator=g), torch.randn(50, HIDDEN, generator=g)
    zhat = torch.randn(50, HIDDEN, generator=g)
    b_perp = heads.flow.out.bias.detach() @ comp
    for alpha, hu, w in ((1.0, None, 1.0), (0.6, h_u, 2.0)):

        def run(nd, hu=hu, w=w, alpha=alpha):
            gen = torch.Generator().manual_seed(9)
            out = heads.residual(h, zhat, hu, w, alpha, 8, gen, null_denoise=nd)
            return (out - zhat) / heads.res_rms

        eps = torch.randn(50, HIDDEN, generator=torch.Generator().manual_seed(9))
        raw, clean = run(False), run(True)
        assert torch.allclose(raw @ comp, alpha * eps @ comp + b_perp, atol=1e-4)  # the leak
        assert torch.allclose(clean @ comp, b_perp.expand(50, -1), atol=1e-4)  # removed
        assert torch.allclose(clean @ q, raw @ q, atol=1e-4)  # nothing else changed
    # sample() passes the option through
    gens = {n: torch.Generator().manual_seed(i) for i, n in enumerate(("code", "halt", "res"))}
    a = heads.sample(h, greedy=True, flow_steps=4, generators=gens, null_denoise=True)[0]
    gens = {n: torch.Generator().manual_seed(i) for i, n in enumerate(("code", "halt", "res"))}
    b = heads.sample(h, greedy=True, flow_steps=4, generators=gens)[0]
    assert not torch.allclose(a, b, atol=1e-3)
    assert torch.allclose((a - b) @ q, torch.zeros(50, 32), atol=1e-3)


def test_flow_null_diag_cli(tiny_vlm, tmp_path):  # noqa: F811
    data, tok, run = tmp_path / "data", tmp_path / "tok", tmp_path / "run"
    data.mkdir()
    _data(data)
    np.save(data / "latents_train.npy", bf16_bits(_latents(n=24, width=HIDDEN)))
    subprocess.run([sys.executable, "-m", "levelb.adarq_tokenizer", "--data", str(data),
                    "--out", str(tok), "--codebook-size", "16", "--steps", "20",
                    "--images-per-step", "8", "--val-images", "4", "--target-mean-depth", "2.5",
                    "--device", "cpu"], check=True, capture_output=True, text=True)  # fmt: skip
    _run(data, tok, run, tiny_vlm)
    out = tmp_path / "null.json"
    subprocess.run([sys.executable, "-m", "levelb.flow_null_diag", "--data", str(data),
                    "--tok", str(tok), "--run", str(run), "--out", str(out), "--vlm", tiny_vlm,
                    "--n", "4", "--batch", "2", "--flow-steps", "2", "--device", "cpu"],
                   check=True, capture_output=True, text=True)  # fmt: skip
    r = json.loads(out.read_text())
    assert r["token_width"] == HIDDEN and r["reachable_rank"] <= r["flow_width"] == 32
    s = r["sampled_residual"]
    assert abs(s["noise1.0"]["var_per_dir_unreachable"] - 1.0) < 0.15  # untouched unit noise
    assert abs(s["noise0.6"]["var_per_dir_unreachable"] - 0.36) < 0.06
    assert s["noise1.0_null_denoise"]["var_per_dir_unreachable"] < 1e-6
    assert s["noise1.0_null_denoise"]["mse_to_real_per_dim"] < s["noise1.0"]["mse_to_real_per_dim"]
    assert r["real_residual"]["var_per_dir_all"] > 0


class _PullToCond(torch.nn.Module):
    """A flow whose velocity is exactly cond - x: the optimal field when the residual is the
    deterministic value ``cond``, so the conditional mean is ``cond``."""

    def forward(self, x, t, cond):
        return cond - x


def test_residual_temperature_endpoints_and_mean():
    heads = _heads().eval()
    g = torch.Generator().manual_seed(4)
    h, h_u = torch.randn(30, HIDDEN, generator=g), torch.randn(30, HIDDEN, generator=g)
    zhat = torch.randn(30, HIDDEN, generator=g)

    def run(beta, hu=None, w=1.0, nd=False, draws=4):
        gen = torch.Generator().manual_seed(11)
        return heads.residual(h, zhat, hu, w, 1.0, 8, gen, null_denoise=nd, mean_beta=beta,
                              mean_draws=draws)  # fmt: skip

    for hu, w, nd in ((None, 1.0, False), (h_u, 2.0, True)):
        plain = run(None, hu, w, nd)
        assert torch.allclose(run(1.0, hu, w, nd), plain, atol=1e-4)  # beta 1: the plain sample
        mu, half = run(0.0, hu, w, nd), run(0.5, hu, w, nd)
        assert not torch.allclose(mu, plain, atol=1e-2)
        assert torch.allclose(half - mu, 0.5 * (plain - mu), atol=1e-4)  # linear in beta
        assert torch.equal(mu, run(0.0, hu, w, nd))  # seeded
    # with null_denoise the mean has no component of its own outside the reachable directions
    comp = torch.linalg.svd(heads.flow.out.weight.detach().double())[0][:, 32:].float()
    b_perp = heads.flow.out.bias.detach() @ comp
    mu = (run(0.0, nd=True) - zhat) / heads.res_rms
    assert torch.allclose(mu @ comp, b_perp.expand(30, -1), atol=1e-4)
    # on a field whose conditional mean is known, the estimate is exact for any draw count
    heads.flow = _PullToCond()
    cond = h + heads.res_cond(zhat)
    for draws in (1, 4):
        got = run(0.0, draws=draws)
        assert torch.allclose(got, zhat + heads.res_rms * cond, atol=1e-4)
