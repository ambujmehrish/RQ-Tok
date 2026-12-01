#!/usr/bin/env python3
"""Is class information lost in the ROLLOUT?  Probe accuracy of fully generated latents.

    python -m levelb.rollout_probe --data $R/imagenet256 --tok $R/adarq_tok \
        --run $R/branch_adarq --probe $R/sem_probe/probe.pt --out results/levelb/rollout_probe.json

``levelb.sem_diag`` showed that, from REAL context, one AdaRQ-Flow prediction is as
class-informative as the true latent (probe top-1 0.77 vs 0.75). Here the same frozen linear
probe reads latents produced by the full 64-step rollout from the class prompt alone, every
token built on the model's own earlier tokens, with no image and no renderer involved. The
classes are those of ``n`` class-balanced held-out images (``class_accuracy --heldout``
rows), and the probe also reads those images' true latents as the reference. A large drop
from teacher forcing to rollout places the loss in the rollout; no drop places it in the
renderer.

Arms: AdaRQ-Flow with sampler F (greedy codes, residual noise 0.6), unguided and with
random-class guidance 2; and, with ``--bifrost-branch``, Bifrost-1's own decoding (the
regression rollout). Validation data only; nothing is trained.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

from . import bifrost_build as bb
from .class_accuracy import heldout_rows
from .precompute import read_latents
from .sample import (
    load_adarq,
    load_bifrost_branch,
    mar_decode,
    mar_decode_adarq,
    random_other_classes,
)
from .tf_render import coherence
from .upstream import require_official_model

ADARQ_ARMS = {
    "adarq_F": {"cfg_weight": 1.0, "guided": False},
    "adarq_F_g2": {"cfg_weight": 2.0, "guided": True},
}


def probe_scores(feats: torch.Tensor, labels: torch.Tensor, probe: dict) -> dict:
    """Top-1/top-5 of the linear probe on mean-pooled latents [n, d]; also the mean
    probability of the requested class and the mean entropy of the probe's prediction."""
    dev = feats.device
    w, b = probe["W"].to(dev), probe["b"].to(dev)
    mu, sd = probe["mu"].to(dev), probe["sd"].to(dev)
    logits = ((feats.float() - mu) / sd) @ w.t() + b
    lp = logits.log_softmax(-1)
    top = logits.topk(5, -1).indices
    return {
        "top1": float((top[:, 0] == labels).float().mean()),
        "top5": float((top == labels[:, None]).any(-1).float().mean()),
        "p_requested": float(lp.gather(1, labels[:, None]).exp().mean()),
        "entropy": float(-(lp.exp() * lp).sum(-1).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--run", required=True, help="trained AdaRQ-Flow run dir")
    ap.add_argument("--probe", required=True, help="levelb.sem_diag probe.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bifrost-branch", default=None, help="Bifrost-1 final_trainable.pt")
    ap.add_argument("--vlm", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--processor", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--n", type=int, default=2000, help="class-balanced held-out images")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--flow-steps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    require_official_model(args.vlm)
    require_official_model(args.processor)
    dev = torch.device(args.device)
    root = pathlib.Path(args.data)
    meta = json.loads((root / "meta.json").read_text())
    width = int(meta["latent_width"])
    names = json.loads((root / "class_names.json").read_text())
    rows = heldout_rows(root, args.n)
    labels = np.asarray(np.load(root / "labels_train.npy", mmap_mode="r")[rows]).astype(np.int64)
    lat = np.load(root / "latents_train.npy", mmap_mode="r")
    probe = torch.load(args.probe, map_location="cpu")
    y = torch.from_numpy(labels).to(dev)
    cg = torch.Generator(device=dev).manual_seed(args.seed + 3)

    def add_coh(acc: dict, z: torch.Tensor) -> None:
        for k, v in coherence(z.to(dev), cg).items():
            acc[k] = acc.get(k, 0.0) + v * len(z)

    feats, coh_true = [], {}
    for s in range(0, len(rows), 256):
        z = read_latents(lat[rows[s : s + 256]]).float()
        feats.append(z.mean(1))
        add_coh(coh_true, z)
    true_feats = torch.cat(feats).to(dev)
    res: dict = {
        "true_latents": {
            **probe_scores(true_feats, y, probe),
            **{k: v / len(rows) for k, v in coh_true.items()},
        }
    }
    print(f"  true latents: {res['true_latents']}", flush=True)

    conv = bb.make_conversation(args.processor)
    trained = json.loads((pathlib.Path(args.run) / "config.json").read_text())
    run = pathlib.Path(args.run)
    model, heads = load_adarq(
        args.vlm,
        width,
        str(run / "final_trainable.pt"),
        str(run / "final_heads.pt"),
        args.tok,
        dev,
        int(trained["flow_width"]),
        int(trained["flow_depth"]),
    )
    model = model.to(torch.bfloat16) if dev.type == "cuda" else model.float()
    arms: dict = {}
    for arm, opt in ADARQ_ARMS.items():
        feats, depth_sum, depth_n, coh = [], 0, 0, {}
        for s in range(0, len(rows), args.batch):
            lab = labels[s : s + args.batch]
            bseed = args.seed * 1_000_003 + s
            gens = {
                name: torch.Generator(device=dev).manual_seed(4 * bseed + off)
                for name, off in (("code", 1), ("halt", 2), ("res", 3))
            }
            neg_fn = None
            if opt["guided"]:
                neg_rng = np.random.default_rng(4 * bseed + 5)
                neg_fn = lambda lab=lab, r=neg_rng: random_other_classes(names, lab, r)  # noqa: E731
            tokens, revealed, depth = mar_decode_adarq(
                model,
                heads,
                conv,
                [names[int(c)] for c in lab],
                cfg_weight=opt["cfg_weight"],
                np_seed=bseed,
                flow_steps=args.flow_steps,
                generator=gens,
                greedy=True,
                residual_scale=0.6,
                neg_fn=neg_fn,
            )
            if set(revealed) != {1}:
                raise RuntimeError(f"MAR revealed {sorted(set(revealed))} tokens per step")
            feats.append(tokens.float().mean(1))
            add_coh(coh, tokens.float())
            depth_sum += int(depth.sum())
            depth_n += depth.numel()
            print(f"  {arm}: {s + len(lab)}/{len(rows)}", flush=True)
        arms[arm] = {
            **probe_scores(torch.cat(feats), y, probe),
            "mean_depth": depth_sum / depth_n,
            **{k: v / len(rows) for k, v in coh.items()},
        }
        print(f"  {arm}: {arms[arm]}", flush=True)
    del model, heads
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if args.bifrost_branch:
        model_b = load_bifrost_branch(args.vlm, width, args.bifrost_branch, dev)
        model_b = model_b.to(torch.bfloat16) if dev.type == "cuda" else model_b.float()
        feats, coh = [], {}
        for s in range(0, len(rows), args.batch):
            lab = labels[s : s + args.batch]
            tokens, _ = mar_decode(
                model_b, conv, [names[int(c)] for c in lab], np_seed=args.seed * 1_000_003 + s
            )
            feats.append(tokens.float().mean(1))
            add_coh(coh, tokens.float())
            print(f"  bifrost: {s + len(lab)}/{len(rows)}", flush=True)
        arms["bifrost"] = {
            **probe_scores(torch.cat(feats), y, probe),
            **{k: v / len(rows) for k, v in coh.items()},
        }
        print(f"  bifrost: {arms['bifrost']}", flush=True)

    res["rollout"] = arms
    res["args"] = vars(args)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
