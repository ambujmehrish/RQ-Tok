#!/usr/bin/env python3
"""Where does AdaRQ-Flow lose class information: in the codes or in the flow residual?

    python -m levelb.sem_diag --data $R/imagenet256 --tok $R/adarq_tok --run $R/branch_adarq \
        --out results/levelb/sem_diag.json --probe-out $R/sem_probe/probe.pt

1. A linear class probe on the mean-pooled TRUE latent (the recipe of levelb.latent_stats:
   standardised features, train images only), saved for the semantic loss of
   ``train_adarq --sem-probe``.
2. Teacher forcing on held-out images with fixed MAR masks: the trained branch reads the
   true visible latents; every MASKED patch is replaced by one variant, the visible ones stay
   real, and the probe reads the assembled image. Variants: the true latent; the true codes
   alone; the true codes + the flow head's residual (noise scale 1, 0.6, 0); the head's own
   codes + residual (greedy codes at 0.6, as sampler F; sampled codes at 1, the default).
   The gap true-codes-alone -> true-codes + flow measures what the flow head restores; the
   gap to the true latent is what it misses, the part a semantic loss on the flow can target.
3. At the checkpoint, the held-out flow loss and the semantic term of AdaRQHeads.loss on the
   same draws, and their ratio, which sets the semantic loss weight by a fixed rule.

Validation data only; nothing here is trained except the probe.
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
from .latent_stats import linear_probe, pick_train
from .precompute import read_latents
from .train_adarq import CodedData
from .upstream import require_official_model

VARIANTS = (
    "true",
    "codes_true",
    "codes_true+flow_a1",
    "codes_true+flow_a06",
    "codes_true+flow_a0",
    "codes_greedy+flow_a06",
    "codes_sampled+flow_a1",
)


def pooled(lat, rows: np.ndarray, batch: int = 512) -> torch.Tensor:
    """Mean-pooled true latents [n, d] (fp32) of ``rows``, read in sorted chunks."""
    out = []
    for s in range(0, len(rows), batch):
        out.append(read_latents(lat[rows[s : s + batch]]).float().mean(1))
    return torch.cat(out)


@torch.no_grad()
def variants(heads, h, zhat_true, flow_steps: int, seed: int) -> dict:
    """The masked patches' latents [M, d] for every variant but 'true'."""

    def gen(k):
        return torch.Generator(device=h.device).manual_seed(seed * 101 + k)

    out = {"codes_true": zhat_true.float()}
    for name, a, k in (("a1", 1.0, 1), ("a06", 0.6, 2), ("a0", 0.0, 3)):
        out[f"codes_true+flow_{name}"] = heads.residual(
            h, zhat_true, residual_scale=a, flow_steps=flow_steps, generator=gen(k)
        )
    gens = {n: gen(10 + i) for i, n in enumerate(("code", "halt", "res"))}
    out["codes_greedy+flow_a06"] = heads.sample(
        h, greedy=True, residual_scale=0.6, flow_steps=flow_steps, generators=gens
    )[0]
    gens = {n: gen(20 + i) for i, n in enumerate(("code", "halt", "res"))}
    out["codes_sampled+flow_a1"] = heads.sample(h, flow_steps=flow_steps, generators=gens)[0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--run", required=True, help="trained AdaRQ-Flow run dir")
    ap.add_argument("--out", required=True, help="results JSON")
    ap.add_argument("--probe-out", required=True, help="where to save the probe (probe.pt)")
    ap.add_argument("--vlm", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--processor", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--per-class", type=int, default=50, help="probe: train images per class")
    ap.add_argument("--probe-epochs", type=int, default=40)
    ap.add_argument("--n", type=int, default=2000, help="held-out images (teacher forcing)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--flow-steps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    require_official_model(args.vlm)
    require_official_model(args.processor)
    dev = torch.device(args.device)
    data = CodedData(args.data, args.tok)
    held = np.sort(data.heldout)
    # a class-subset split (LEVELB_SPLIT): the probe is over the subset's classes only,
    # labels remapped to 0..C-1 (the probe's rows follow data.classes)
    remap = np.arange(len(data.names))
    classes = len(data.names)
    if data.classes is not None:
        remap = np.full(len(data.names), -1)
        remap[data.classes] = np.arange(len(data.classes))
        classes = len(data.classes)

    # 1. the probe
    train = pick_train(np.sort(data.train), data.lab, args.per_class, args.seed)
    ytr = torch.from_numpy(remap[np.asarray(data.lab[train], dtype=np.int64)]).to(dev)
    yte = torch.from_numpy(remap[np.asarray(data.lab[held], dtype=np.int64)]).to(dev)
    fit = linear_probe(
        pooled(data.lat, train).to(dev),
        ytr,
        pooled(data.lat, held).to(dev),
        yte,
        classes,
        args.probe_epochs,
        args.seed,
        return_params=True,
    )
    probe = fit.pop("params")
    probe_path = pathlib.Path(args.probe_out)
    probe_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**probe, "recipe": "levelb.sem_diag (latent_stats.linear_probe)"}, probe_path)
    W, b = probe["W"].to(dev), probe["b"].to(dev)
    mu, sd = probe["mu"].to(dev), probe["sd"].to(dev)
    w_eff = W / sd[None]  # logits per latent unit

    # 2. teacher forcing
    books, res_rms, _, _ = load_books(str(pathlib.Path(args.tok) / "tokenizer.pt"))
    model, heads, step, which = load_run(
        pathlib.Path(args.run), args.vlm, data.width, books, res_rms, dev
    )
    # as sampling: the backbone in bf16 on GPU (fp32 on CPU, tests only); heads in fp32
    model = model.to(torch.bfloat16) if dev.type == "cuda" else model.float()
    conv = bb.make_conversation(args.processor)
    rng = np.random.default_rng(1234)
    rows = held[: args.n]
    hit1 = {v: 0 for v in VARIANTS}
    hit5 = {v: 0 for v in VARIANTS}
    err = {v: 0.0 for v in VARIANTS}
    n_img = n_patch = 0
    loss_tot = {"flow": 0.0, "sem": 0.0}
    for s in range(0, len(rows), args.batch):
        part = rows[s : s + args.batch]
        prompts, lat, codes = data.batch(part)
        y = torch.from_numpy(remap[np.asarray(data.lab[part], dtype=np.int64)]).to(dev)
        mask = bb.sample_mar_mask(len(part), bb.NUM_TOKENS, rng)
        flow = {
            k: v.to(dev) if torch.is_tensor(v) else v
            for k, v in bb.t2i_flow(conv, prompts, lat, mask).items()
        }
        z, cd, sel = lat.to(dev).float(), codes.to(dev), mask.to(dev).bool()
        with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            h = branch_hidden(model, flow, len(part))
            torch.manual_seed(args.seed * 7 + s)
            lo = heads.loss(h, z, cd, sel, sem=w_eff)
        loss_tot["flow"] += float(lo["flow"]) * len(part)
        loss_tot["sem"] += float(lo["sem"]) * len(part)
        hm, zm, cm = h[sel].float(), z[sel], cd[sel]
        depth = (cm != heads.K).sum(-1)
        zhat_true = heads.prefixes(cm)[torch.arange(len(cm), device=dev), depth]
        found = {"true": zm, **variants(heads, hm, zhat_true, args.flow_steps, args.seed + s)}
        for v in VARIANTS:
            img = z.clone()
            img[sel] = found[v].float()
            logits = ((img.mean(1) - mu) / sd) @ W.t() + b
            top = logits.topk(5, -1).indices
            hit1[v] += int((top[:, 0] == y).sum())
            hit5[v] += int((top == y[:, None]).any(-1).sum())
            err[v] += float(((found[v].float() - zm) @ w_eff.t()).pow(2).sum() / w_eff.shape[0])
        n_img += len(part)
        n_patch += len(zm)
        print(f"  {n_img}/{len(rows)} held-out images", flush=True)

    flow_l, sem_l = loss_tot["flow"] / n_img, loss_tot["sem"] / n_img
    res = {
        "run": args.run,
        "checkpoint": f"{which}, step {step}",
        "probe": {**fit, "train_images": len(train), "classes": classes, "path": str(probe_path)},
        "teacher_forced": {
            "images": n_img,
            "masked_patches": n_patch,
            "masked_share": n_patch / (n_img * bb.NUM_TOKENS),
            **{
                v: {
                    "top1": hit1[v] / n_img,
                    "top5": hit5[v] / n_img,
                    "patch_logit_err": err[v] / n_patch,
                }
                for v in VARIANTS
            },
        },
        "loss_at_checkpoint": {
            "flow": flow_l,
            "sem": sem_l,
            "sem_over_flow": sem_l / flow_l,
            "balanced_sem_weight": flow_l / sem_l,
        },
        "args": vars(args),
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for v in VARIANTS:
        r = res["teacher_forced"][v]
        print(
            f"  {v:24s} top-1 {r['top1']:.4f} top-5 {r['top5']:.4f} "
            f"logit err {r['patch_logit_err']:.4f}"
        )
    print(
        f"  probe on true held-out latents: top-1 {fit['top1']:.4f}; flow {flow_l:.4f} "
        f"sem {sem_l:.4f} -> balanced weight {flow_l / sem_l:.4g}"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
