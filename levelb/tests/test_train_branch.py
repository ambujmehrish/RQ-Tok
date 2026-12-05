"""levelb.train_branch: steps, held-out eval, checkpoint/resume (tiny model, code test)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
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
