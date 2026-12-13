from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import torch

from levelb import theory_stats as ts
from levelb.flux_text import bf16_bits

from .test_adarq_tokenizer import _latents
from .test_bifrost_build import HIDDEN
from .test_train_branch import _data


def test_isotropic_bound_is_zero_and_anisotropic_is_not():
    iso = ts.spectrum(torch.eye(8) * 3.0)
    assert abs(iso["share_no_isotropic_noise_can_remove"]) < 1e-9
    assert abs(iso["best_isotropic_sigma"] - 3.0**0.5) < 1e-9
    lam = torch.tensor([4.0, 1.0, 0.0, 0.0])
    an = ts.spectrum(torch.diag(lam))
    # tr = 5, tr sqrt = 3, d = 4: Frechet minimum 5 - 9/4 = 2.75, share 2.75 / 5
    assert abs(an["frechet_at_best_sigma"] - 2.75) < 1e-9
    assert abs(an["share_no_isotropic_noise_can_remove"] - 0.55) < 1e-9
    # direct check of the Frechet formula at sigma*: tr S + d s^2 - 2 s tr S^(1/2)
    s = an["best_isotropic_sigma"]
    assert abs(5 + 4 * s * s - 2 * s * 3 - 2.75) < 1e-9


def test_code_sums_stop_at_halt():
    books = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2)  # D=2, K=3
    codes = torch.tensor([[1, 2], [0, 3], [3, 3]])  # 3 = halt
    out = ts.code_sums(books, codes)
    assert torch.equal(out[0], books[0, 1] + books[1, 2])
    assert torch.equal(out[1], books[0, 0])
    assert torch.equal(out[2], torch.zeros(2))


def test_theory_stats_cli(tmp_path):
    data, tok = tmp_path / "data", tmp_path / "tok"
    data.mkdir()
    _data(data, n=40)
    np.save(data / "latents_train.npy", bf16_bits(_latents(n=40, width=HIDDEN)))
    np.save(data / "labels_train.npy", (np.arange(40) % 4).astype(np.int16))
    subprocess.run([sys.executable, "-m", "levelb.adarq_tokenizer", "--data", str(data),
                    "--out", str(tok), "--codebook-size", "16", "--steps", "20",
                    "--images-per-step", "8", "--val-images", "4", "--target-mean-depth", "2.5",
                    "--device", "cpu"], check=True, capture_output=True, text=True)  # fmt: skip
    out = tmp_path / "t.json"
    subprocess.run([sys.executable, "-m", "levelb.theory_stats", "--data", str(data), "--tok",
                    str(tok), "--out", str(out), "--per-class", "5", "--device", "cpu"],
                   check=True, capture_output=True, text=True)  # fmt: skip
    r = json.loads(out.read_text())
    assert r["classes"] == 4 and r["width"] == HIDDEN and r["patches"] == r["images"] * 64
    assert r["total"]["trace"] >= r["within_class"]["trace"] > 0
    assert 0 <= r["between_class_share"] < 1
    assert 0 < r["within_class"]["share_no_isotropic_noise_can_remove"] < 1
    assert r["codes_within_class_r2"] < 1
