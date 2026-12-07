"""levelb.train_branch: steps, held-out eval, checkpoint/resume (tiny model, code test)."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pytest
import torch

from levelb import bifrost_build as bb

from .test_bifrost_build import HIDDEN, tiny_vlm  # noqa: F401  (fixture)


def _data(root, n=24, width=HIDDEN):
    rng = np.random.default_rng(0)
    lat = torch.from_numpy(rng.standard_normal((n, 64, width)).astype(np.float32))
    lat = lat.to(torch.bfloat16)
    np.save(root / "latents_train.npy", lat.view(torch.int16).numpy().view(np.uint16))
    np.save(root / "labels_train.npy", rng.integers(0, 1000, n).astype(np.int16))
    (root / "class_names.json").write_text(json.dumps([f"class {i}" for i in range(1000)]))
    np.savez(root / "split_seed0.npz", train=np.arange(4, n), heldout=np.arange(4), seed=0)
    (root / "meta.json").write_text(json.dumps({"rows": n, "latent_width": width}))


def _run(data, out, vlm, *extra):
    cmd = [
        sys.executable,
        "-m",
        "levelb.train_branch",
        "--data",
        str(data),
        "--out",
        str(out),
        "--vlm",
        vlm,
        "--batch",
        "4",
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
        "--micro-batch",
        "2",
        "--device",
        "cpu",
        *extra,
    ]
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def test_train_resume_and_freeze(tiny_vlm, tmp_path):  # noqa: F811
    data, out = tmp_path / "data", tmp_path / "run"
    data.mkdir()
    _data(data)
    r = _run(data, out, tiny_vlm, "--max-steps", "3")  # 20 train rows / 4 = 5 steps
    assert "stopped at step 3/5" in r.stdout
    state = torch.load(out / "ckpt.pt", weights_only=False)
    assert state["step"] == 3
    r = _run(data, out, tiny_vlm)
    assert "[resume] step 3" in r.stdout and "finished 5 steps" in r.stdout

    final = torch.load(out / "final_trainable.pt")
    fresh = bb.build_model(tiny_vlm, inner_dim=HIDDEN).float()
    named = dict(fresh.named_parameters())
    moved = [n for n, t in final.items() if not torch.equal(t.float(), named[n].detach().float())]
    assert any("vision_branch_q_proj" in n for n in moved) and "vision_head.weight" in moved
    assert all(
        ("vision_branch_" in n) or n.startswith(("vision_head.", "mask_token", "learnable_pos_emb"))
        for n in final
    )
    recs = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert any("heldout_mse" in r for r in recs)
    assert all(np.isfinite(r.get("heldout_mse", 0.0)) for r in recs)


def test_seeded_and_independent_of_evals(tiny_vlm, tmp_path, monkeypatch):  # noqa: F811
    """--seed fixes the initial weights (upstream's mask token, position embedding and head
    are random), and held-out evals do not change training: three runs, bit-identical."""
    # one CPU thread: multithreaded reductions can differ by an ulp between identical runs
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    data = tmp_path / "data"
    data.mkdir()
    _data(data)
    states = []
    for name, every in (("a", "1000"), ("b", "1000"), ("c", "1")):
        _run(
            data,
            tmp_path / name,
            tiny_vlm,
            "--max-steps",
            "3",
            "--eval-every",
            every,
            "--save-every",
            "1000",
        )
        states.append(torch.load(tmp_path / name / "ckpt.pt", weights_only=False)["trainable"])
    for other in states[1:]:
        assert all(torch.equal(states[0][k], other[k]) for k in states[0])


def test_head_only_continuation_with_average(tiny_vlm, tmp_path):  # noqa: F811
    """The equal-budget control: a finished run's linear head trained on, everything else
    handed on unchanged; the final file holds the averaged head."""
    data = tmp_path / "data"
    data.mkdir()
    _data(data)
    base = tmp_path / "base"
    _run(data, base, tiny_vlm)
    ctl = tmp_path / "ctl"
    opts = ("--init-from", str(base), "--train-only", "head", "--total-steps", "6",
            "--ema", "0.5")  # fmt: skip
    r = _run(data, ctl, tiny_vlm, *opts, "--max-steps", "3")
    assert "stopped at step 3/6" in r.stdout and not (ctl / "final_trainable.pt").exists()
    r = _run(data, ctl, tiny_vlm, *opts)
    assert "[resume] step 3" in r.stdout and "finished 6 steps" in r.stdout

    b = torch.load(base / "final_trainable.pt")
    avg, raw = torch.load(ctl / "final_trainable.pt"), torch.load(ctl / "final_trainable_raw.pt")
    assert b.keys() == avg.keys() == raw.keys()  # loadable as a full Bifrost-1 branch
    for k in b:
        if k.startswith("vision_head."):
            assert not torch.equal(raw[k], b[k]), k  # the head moved
            assert not torch.equal(avg[k], raw[k]), k  # and the final file is an average
        else:
            assert torch.equal(avg[k], b[k]) and torch.equal(raw[k], b[k]), k
    cfg = json.loads((ctl / "config.json").read_text())
    assert cfg["steps_total"] == 6 and cfg["train_only"] == "head"
    assert 0 < cfg["trainable"] < sum(v.numel() for v in b.values())
    recs = [json.loads(x) for x in (ctl / "metrics.jsonl").read_text().splitlines()]
    assert any("heldout_mse" in rec for rec in recs)

    # one run of 6 steps equals 3 + resume (the average is checkpointed too)
    one = tmp_path / "one"
    _run(data, one, tiny_vlm, *opts)
    again = torch.load(one / "final_trainable.pt")
    assert all(torch.allclose(again[k], avg[k], atol=1e-6) for k in avg)

    def fails(*extra):
        cmd = [sys.executable, "-m", "levelb.train_branch", "--data", str(data), "--out",
               str(tmp_path / "x"), "--vlm", tiny_vlm, "--batch", "4", "--warmup", "2",
               "--device", "cpu", *extra]  # fmt: skip
        bad = subprocess.run(cmd, capture_output=True, text=True)
        assert bad.returncode != 0
        return bad.stderr + bad.stdout

    assert "--init-from" in fails("--train-only", "head")
    assert "--train-only head" in fails("--ema", "0.9")


def test_wide_head_capacity_control(tiny_vlm, tmp_path):  # noqa: F811
    """Bifrost-1's branch with the flow-head network as a regression head: starts at the
    linear head's prediction, trains only the head, and loads back through the sampler."""
    from torch import nn

    from levelb.sample import load_bifrost_branch
    from levelb.wide_head import WideRegressionHead

    torch.manual_seed(0)
    lin = nn.Linear(HIDDEN, HIDDEN)
    head = WideRegressionHead(lin, 32, 2)
    x = torch.randn(3, 64, HIDDEN)
    assert torch.allclose(head(x), lin(x), atol=1e-6)  # zero-initialised MLP output
    with torch.no_grad():
        head.mlp.out.weight.add_(0.1 * torch.randn_like(head.mlp.out.weight))
    assert head(x).shape == (3, 64, HIDDEN) and not torch.allclose(head(x), lin(x), atol=1e-3)
    with pytest.raises(ValueError, match="hidden width"):
        WideRegressionHead(nn.Linear(HIDDEN, HIDDEN + 1), 32, 2)

    data = tmp_path / "data"
    data.mkdir()
    _data(data)
    base = tmp_path / "base"
    _run(data, base, tiny_vlm)
    wide = tmp_path / "wide"
    r = _run(data, wide, tiny_vlm, "--init-from", str(base), "--train-only", "head", "--head",
             "wide", "--head-width", "32", "--head-depth", "2", "--total-steps", "5",
             "--ema", "0.5")  # fmt: skip
    assert "finished 5 steps" in r.stdout
    b, w = torch.load(base / "final_trainable.pt"), torch.load(wide / "final_trainable.pt")
    body = {k for k in b if not k.startswith("vision_head.")}
    assert body == {k for k in w if not k.startswith("vision_head.")}
    assert all(torch.equal(b[k], w[k]) for k in body)  # branch handed on unchanged
    assert {"vision_head.linear.weight", "vision_head.mlp.out.weight"} <= set(w)
    raw = torch.load(wide / "final_trainable_raw.pt")
    assert raw["vision_head.mlp.out.weight"].abs().sum() > 0  # the MLP trained
    assert not torch.equal(raw["vision_head.linear.weight"], b["vision_head.weight"])
    cfg = json.loads((wide / "config.json").read_text())
    assert (cfg["head"], cfg["head_width"], cfg["head_depth"]) == ("wide", 32, 2)
    n_head = sum(v.numel() for k, v in w.items() if k.startswith("vision_head."))
    assert cfg["trainable"] == n_head

    model = load_bifrost_branch(tiny_vlm, HIDDEN, str(wide / "final_trainable.pt"), "cpu")
    assert isinstance(model.vision_head, WideRegressionHead)
    assert torch.equal(model.vision_head.mlp.out.weight, w["vision_head.mlp.out.weight"])
    plain = load_bifrost_branch(tiny_vlm, HIDDEN, str(base / "final_trainable.pt"), "cpu")
    assert isinstance(plain.vision_head, nn.Linear)


def test_wide_head_learns_a_small_nonlinear_signal():
    """The capacity control must be able to win when there is something to win: with the
    control's optimiser, the wide head picks up a nonlinear signal worth 2% of the error
    that a linear head cannot represent (also under bf16 autocast, as on the GPU)."""
    from torch import nn

    from levelb.wide_head import WideRegressionHead

    d, n_tok, s = 32, 1024, 0.3
    torch.manual_seed(0)
    a, b = torch.randn(d, d) / d**0.5, torch.randn(d, d) / d**0.5

    def batch(g):
        h = torch.randn(n_tok, d, generator=g)
        z = h @ a.t() + s * ((h @ b.t()).abs() - 0.7979) + 1.3 * torch.randn(n_tok, d, generator=g)
        return h, z

    def heldout(kind, amp):
        torch.manual_seed(1)
        lin = nn.Linear(d, d)
        with torch.no_grad():  # start at the best linear readout, as the control does
            lin.weight.copy_(a)
            lin.bias.zero_()
        head = WideRegressionHead(lin, 128, 2) if kind == "wide" else lin
        opt = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=0.0)
        g = torch.Generator().manual_seed(2)
        for _ in range(800):
            h, z = batch(g)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                loss = torch.nn.functional.mse_loss(head(h).float(), z)
            opt.zero_grad()
            loss.backward()
            opt.step()
        ge, tot = torch.Generator().manual_seed(99), 0.0
        with torch.no_grad():
            for _ in range(10):
                h, z = batch(ge)
                tot += float(torch.nn.functional.mse_loss(head(h).float(), z))
        return tot / 10

    signal = s * s * (1 - 2 / math.pi)  # variance of the part only a nonlinear head can fit
    lin = heldout("linear", False)
    assert lin > 1.69 + 0.8 * signal
    for amp in (False, True):
        assert heldout("wide", amp) < lin - 0.5 * signal, amp
