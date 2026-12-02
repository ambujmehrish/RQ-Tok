#!/usr/bin/env python3
"""How much noise does the flow head leave where it cannot write?  (trained weights, no training)

    python -m levelb.flow_null_diag --data $R/imagenet256 --tok $R/adarq_tok \
        --run $R/branch_adarq --out results/levelb/flow_null_diag.json

The flow head's velocity lies in ``b + col(W_out)`` (rank <= flow width < token width), so the
sampled residual keeps its initial noise in the orthogonal directions (EXPERIMENTS.md,
2026-12-02). With the trained head and held-out images (fixed MAR masks, real context,
masked patches only), in units of the normalised residual rho = (z - zhat) / s:

* the output layer's singular values and rank;
* the REAL residual's variance per direction inside and outside ``col(W_out)``, and the
  share of its energy outside;
* the same for the sampled residual (true codes; noise scale 1 and 0.6; with and without
  ``null_denoise``), and its mean squared distance to the real residual.

Validation data only.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

from . import bifrost_build as bb
from .adarq_diag import load_run
from .adarq_model import branch_hidden
from .adarq_tokenizer import load_books
from .train_adarq import CodedData
from .upstream import require_official_model


def split_stats(rho: torch.Tensor, q: torch.Tensor) -> dict:
    """rho [M, d] (float64), q [d, r] orthonormal: per-direction variance (second moment
    about the mean) inside and outside span(q), and the share of energy outside."""
    c = rho - rho.mean(0)
    inside = c @ q
    e_in, e_all = inside.pow(2).sum(), c.pow(2).sum()
    d, r = q.shape
    return {
        "var_per_dir_reachable": float(e_in / len(c) / r),
        "var_per_dir_unreachable": float((e_all - e_in) / len(c) / (d - r)) if d > r else None,
        "energy_share_unreachable": float(1 - e_in / e_all),
        "var_per_dir_all": float(e_all / len(c) / d),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vlm", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--processor", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--n", type=int, default=512, help="held-out images")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--flow-steps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    require_official_model(args.vlm)
    require_official_model(args.processor)
    dev = torch.device(args.device)
    data = CodedData(args.data, args.tok)
    books, res_rms, _, _ = load_books(str(pathlib.Path(args.tok) / "tokenizer.pt"))
    model, heads, step, which = load_run(
        pathlib.Path(args.run), args.vlm, data.width, books, res_rms, dev
    )
    model = model.to(torch.bfloat16) if dev.type == "cuda" else model.float()
    conv = bb.make_conversation(args.processor)
    q = heads.reach_basis()
    sv = torch.linalg.svdvals(heads.flow.out.weight.detach().double())

    kinds = [(a, nd) for a in (1.0, 0.6) for nd in (False, True)]
    real, gen = [], {k: [] for k in kinds}
    rng = np.random.default_rng(1234)
    rows = np.sort(data.heldout)[: args.n]
    for s in range(0, len(rows), args.batch):
        part = rows[s : s + args.batch]
        prompts, lat, codes = data.batch(part)
        mask = bb.sample_mar_mask(len(part), bb.NUM_TOKENS, rng)
        flow = {
            k: v.to(dev) if torch.is_tensor(v) else v
            for k, v in bb.t2i_flow(conv, prompts, lat, mask).items()
        }
        sel = mask.to(dev).bool()
        with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            h = branch_hidden(model, flow, len(part))[sel].float()
        z, cm = lat.to(dev).float()[sel], codes.to(dev)[sel]
        depth = (cm != heads.K).sum(-1)
        zhat = heads.prefixes(cm)[torch.arange(len(cm), device=dev), depth].float()
        real.append(((z - zhat) / heads.res_rms).double().cpu())
        for a, nd in kinds:
            g = torch.Generator(device=dev).manual_seed(args.seed * 101 + s)
            out = heads.residual(h, zhat, residual_scale=a, flow_steps=args.flow_steps,
                                 generator=g, null_denoise=nd)  # fmt: skip
            gen[(a, nd)].append(((out - zhat) / heads.res_rms).double().cpu())
        print(f"  {s + len(part)}/{len(rows)} images", flush=True)
    real_t = torch.cat(real)
    qc = q.cpu()
    res = {
        "run": args.run,
        "checkpoint": f"{which}, step {step}",
        "token_width": int(q.shape[0]),
        "flow_width": int(heads.flow.out.weight.shape[1]),
        "reachable_rank": int(q.shape[1]),
        "singular_values": {
            "max": float(sv[0]),
            "median": float(sv[len(sv) // 2]),
            "min": float(sv[-1]),
        },
        "masked_patches": int(len(real_t)),
        "real_residual": split_stats(real_t, qc),
        "sampled_residual": {},
        "args": vars(args),
    }
    for (a, nd), parts in gen.items():
        g_t = torch.cat(parts)
        res["sampled_residual"][f"noise{a}{'_null_denoise' if nd else ''}"] = {
            **split_stats(g_t, qc),
            "mse_to_real_per_dim": float((g_t - real_t).pow(2).mean()),
        }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("reachable_rank", "real_residual")}, indent=1))
    for k, v in res["sampled_residual"].items():
        print(f"  {k}: {v}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
