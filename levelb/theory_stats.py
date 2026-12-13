#!/usr/bin/env python3
"""Numbers behind the regression-bottleneck analysis (docs/paper_outline.md), from real
latents only (no model, no sampling).

    python -m levelb.theory_stats --data $R/imagenet256 --tok $R/adarq_tok \
        --out results/levelb/theory_stats.json

For patch latents z (64 per image, d dims) of ``--per-class`` train images of every class:

1. Covariances: total Sigma_t and the class-conditional (within-class) Sigma_w, a proxy for
   Cov(z | context) of a class-conditional bridge (the true conditional variance given the
   MLLM's full context is smaller). Their spectra (trace, participation ratio, components
   for 50/90/99%).
2. The isotropic-noise bound. A regression bridge outputs E[z | h]; adding sigma * N(0, I)
   gives a Gaussian whose Frechet distance to N(mu, Sigma) is
   tr Sigma + d sigma^2 - 2 sigma tr Sigma^(1/2), smallest at sigma* = tr Sigma^(1/2) / d,
   where it equals tr Sigma - (tr Sigma^(1/2))^2 / d. Reported as the share of the
   no-noise gap (tr Sigma) that NO isotropic noise level can remove:
   1 - (tr Sigma^(1/2))^2 / (d tr Sigma); 0 only for an isotropic Sigma.
3. What the codes capture: with z_hat the image's Stage-0 code sum (adaptive depth),
   within-class R^2 = 1 - E||z - z_hat||^2 / E||z - mu_class||^2, i.e. the share of the
   class-conditional variance that the discrete codes decide (the between-code part of the
   variance decomposition); the rest is left to the flow residual.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

from .adarq_tokenizer import load_books
from .latent_stats import pick_train
from .precompute import read_latents
from .splits import load_split


def spectrum(cov: torch.Tensor) -> dict:
    ev = torch.linalg.eigvalsh(cov.double()).clamp_min(0).flip(0)
    tr = float(ev.sum())
    cum = (ev.cumsum(0) / ev.sum()).cpu().numpy()
    root = float(ev.sqrt().sum())
    d = len(ev)
    return {
        "trace": tr,
        "participation_ratio": tr**2 / float(ev.pow(2).sum()),
        "components_for": {str(f): int(np.searchsorted(cum, f) + 1) for f in (0.5, 0.9, 0.99)},
        "best_isotropic_sigma": root / d,
        "frechet_at_best_sigma": tr - root**2 / d,
        "share_no_isotropic_noise_can_remove": 1.0 - root**2 / (d * tr),
    }


def code_sums(books: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """books [D, K, d], codes [M, D] (K = halt) -> code sums [M, d] at each patch's depth."""
    depth, k, _ = books.shape
    codes = codes.long()  # stored as 16-bit integers
    out = torch.zeros(codes.shape[0], books.shape[-1], dtype=books.dtype)
    alive = torch.ones(codes.shape[0], dtype=torch.bool)
    for lvl in range(depth):
        c = codes[:, lvl]
        alive = alive & (c != k)
        out += books[lvl][c.clamp_max(k - 1)] * alive[:, None]
    return out


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    root = pathlib.Path(args.data)
    lat = np.load(root / "latents_train.npy", mmap_mode="r")
    lab_all = np.load(root / "labels_train.npy", mmap_mode="r")
    codes_all = np.load(pathlib.Path(args.tok) / "codes_train.npy", mmap_mode="r")
    books, _, _, _ = load_books(str(pathlib.Path(args.tok) / "tokenizer.pt"))
    train, _, _ = load_split(root)
    rows = pick_train(np.sort(train), lab_all, args.per_class, args.seed)
    lab = np.asarray(lab_all[rows], dtype=np.int64)
    d = int(lat.shape[-1]) if lat.ndim == 3 else int(books.shape[-1])

    sum_t = torch.zeros(d, device=dev, dtype=torch.float64)
    outer_t = torch.zeros(d, d, device=dev, dtype=torch.float64)
    outer_w = torch.zeros(d, d, device=dev, dtype=torch.float64)
    err_codes = err_class = 0.0
    n = 0
    for c in np.unique(lab):
        r = rows[lab == c]
        z = read_latents(lat[r]).reshape(-1, d).to(dev, torch.float64)
        mu = z.mean(0, keepdim=True)
        zc = z - mu
        outer_w += zc.t() @ zc
        sum_t += z.sum(0)
        outer_t += z.t() @ z
        zhat = code_sums(
            books, torch.from_numpy(np.asarray(codes_all[r])).reshape(-1, books.shape[0])
        )
        err_codes += float((z - zhat.to(dev, torch.float64)).pow(2).sum())
        err_class += float(zc.pow(2).sum())
        n += len(z)
    mean_t = sum_t / n
    cov_t = outer_t / n - torch.outer(mean_t, mean_t)
    cov_w = outer_w / n
    res = {
        "images": int(len(rows)),
        "patches": n,
        "classes": int(len(np.unique(lab))),
        "width": d,
        "total": spectrum(cov_t),
        "within_class": spectrum(cov_w),
        "between_class_share": 1.0 - float(torch.trace(cov_w) / torch.trace(cov_t)),
        "codes_within_class_r2": 1.0 - err_codes / err_class,
        "args": vars(args),
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
