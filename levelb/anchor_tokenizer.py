#!/usr/bin/env python3
"""Anchored AdaRQ-Flow, Stage 0: residual codebooks for the deviation from the anchor.

    python -m levelb.anchor_tokenizer --data $R/imagenet256 \
        --branch $R/branch_bifrost/final_trainable.pt --out $R/anchor_tok

The deviation ``z - mu`` depends on the visible context, so it is produced by the frozen
Bifrost-1 branch under its own training masks, never precomputed.

1. ``scale``: RMS of the deviation over masked patches of train images.
2. Fit per-depth EMA codebooks (K codes, reserved zero codeword) at full depth on the
   deviations of train images.
3. Choose the absolute halting threshold tau on held-out images (fixed masks) for the
   pre-registered mean depth, and record the RMS of what the codes leave (the flow target's
   normaliser). Rate choices only; nothing here is tuned for quality.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

from . import bifrost_build as bb
from .adarq_tokenizer import choose_tau, make_quantizer
from .anchor_codes import encode
from .sample import load_bifrost_branch
from .train_anchor import anchors, residual_rms
from .train_branch import LatentData
from .upstream import require_official_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--branch", required=True, help="Bifrost-1 final_trainable.pt (frozen)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vlm", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--processor", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--codebook-size", type=int, default=1024)
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--target-mean-depth", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--images-per-step", type=int, default=64)
    ap.add_argument("--val-images", type=int, default=4000)
    ap.add_argument("--rms-images", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    require_official_model(args.vlm)
    require_official_model(args.processor)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    data = LatentData(args.data)
    model = load_bifrost_branch(args.vlm, data.width, args.branch, dev)
    if dev.type == "cpu":
        model = model.float()
    conv = bb.make_conversation(args.processor)
    bsz = args.images_per_step
    scale = residual_rms(model, conv, data, min(args.rms_images, len(data.train)), bsz, dev)

    q = make_quantizer(data.width, args.codebook_size, args.max_depth).to(dev).train()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    for s in range(args.steps):
        part = np.sort(rng.choice(data.train, size=min(bsz, len(data.train)), replace=False))
        prompts, lat = data.batch(part)
        mask = bb.sample_mar_mask(len(part), bb.NUM_TOKENS, rng)
        _, mu, z = anchors(model, conv, prompts, lat, mask, dev, bsz)
        res = q(z - mu, update_codebook=True)
        if s % 500 == 0 or s == args.steps - 1:
            print(f"  fit {s}/{args.steps} recon {res.losses.item()['recon']:.4f}", flush=True)
    books = torch.stack([q._book(k).embed.detach().clone() for k in range(args.max_depth)])

    vrng = np.random.default_rng(1234)
    held = data.heldout[: args.val_images]
    deltas = []
    for s in range(0, len(held), bsz):
        part = held[s : s + bsz]
        prompts, lat = data.batch(part)
        mask = bb.sample_mar_mask(len(part), bb.NUM_TOKENS, vrng)
        _, mu, z = anchors(model, conv, prompts, lat, mask, dev, bsz)
        deltas.append(z - mu)
    delta = torch.cat(deltas)
    ratios = encode(books, delta, 0.0, scale)[3]
    tau = choose_tau(ratios, args.target_mean_depth)
    _, depth, zhat, _ = encode(books, delta, tau, scale)
    res_rms = float((delta - zhat).double().pow(2).mean().sqrt())
    hist = [int((depth == k).sum()) for k in range(1, args.max_depth + 1)]
    info = {
        "scale": scale,
        "tau": tau,
        "res_rms": res_rms,
        "val_mean_depth": float(depth.float().mean()),
        "val_depth_hist": hist,
        "energy_left_by_codes": float((delta - zhat).pow(2).sum() / delta.pow(2).sum()),
        "energy_left_per_depth": [
            float(x) for x in (ratios.pow(2).mean(0) * scale**2 / delta.pow(2).mean())
        ],
    }
    torch.save(
        {
            "books": books.cpu(),
            "codebook_size": args.codebook_size,
            "max_depth": args.max_depth,
            "width": data.width,
            **info,
        },
        out / "tokenizer.pt",
    )
    (out / "tokenizer.json").write_text(json.dumps({**vars(args), **info}, indent=2))
    print(
        f"[anchor-tok] scale {scale:.4f} tau {tau:.5f} mean depth {info['val_mean_depth']:.3f} "
        f"{hist} | codes leave {info['energy_left_by_codes']:.3f} of the deviation -> {out}"
    )


if __name__ == "__main__":
    main()
