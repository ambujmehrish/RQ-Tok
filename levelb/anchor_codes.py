"""Adaptive residual codes for the DEVIATION of a latent from its regression anchor.

Anchored AdaRQ-Flow quantizes ``delta = z - mu`` (``mu`` = the frozen Bifrost-1 prediction),
not the latent itself: the class-level part is the anchor's, the codes describe how an image
departs from it. Greedy residual quantization with per-depth codebooks ``books [D, K, d]``;
the depth of a patch is the first level (>= 1) after which the remaining deviation is small
in ABSOLUTE terms,

    ||delta - zhat_k|| / (scale * sqrt(d)) < tau,        scale = RMS of delta on train,

so patches the anchor already predicts well stop early and unpredictable ones get more
codes. ``tau`` is set once for a pre-registered mean depth. ``encode`` is the single
definition used for the threshold, the statistics, the training targets and the tests.
"""

from __future__ import annotations

import math

import torch


@torch.no_grad()
def encode(books: torch.Tensor, delta: torch.Tensor, tau: float, scale: float, chunk: int = 8192):
    """delta [M, d] -> (codes [M, D] with K = <halt> after the depth, depth [M] in 1..D,
    zhat [M, d], ratios [M, D] = remaining deviation after each level / (scale * sqrt(d)))."""
    depth_max, k, d = books.shape
    books = books.float()
    c_sq = books.pow(2).sum(-1)  # [D, K]
    codes, ratios, zhats, depths = [], [], [], []
    levels = torch.arange(depth_max, device=delta.device)
    for s in range(0, len(delta), chunk):
        r = delta[s : s + chunk].float()
        part, rat, cum = [], [], []
        acc = torch.zeros_like(r)
        for lvl in range(depth_max):
            d2 = r.pow(2).sum(-1, keepdim=True) - 2 * r @ books[lvl].t() + c_sq[lvl]
            idx = d2.argmin(-1)
            r = r - books[lvl][idx]
            acc = acc + books[lvl][idx]
            part.append(idx)
            rat.append(r.norm(dim=-1) / (scale * math.sqrt(d)))
            cum.append(acc)
        c, rt = torch.stack(part, -1), torch.stack(rat, -1)
        below = rt < tau
        dep = torch.where(
            below.any(-1), below.float().argmax(-1) + 1, torch.full_like(c[:, 0], depth_max)
        )
        codes.append(torch.where(levels[None] < dep[:, None], c, torch.full_like(c, k)))
        zhats.append(torch.stack(cum, 1)[torch.arange(len(c), device=c.device), dep - 1])
        ratios.append(rt)
        depths.append(dep)
    return torch.cat(codes), torch.cat(depths), torch.cat(zhats), torch.cat(ratios)
