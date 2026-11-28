#!/usr/bin/env python3
"""Train the deviation head of the anchored bridge on a frozen Bifrost-1 branch.

    python -m levelb.train_anchor --data $R/imagenet256 \
        --branch $R/branch_bifrost/final_trainable.pt --out $R/anchor_dev

The MLLM and the trained Bifrost-1 branch (incl. its linear head) are frozen and run without
gradients, with the same data, class prompts and MAR masks as the branch's own training. For
every masked patch they give the hidden state ``h`` and the anchor ``mu``; the head
(``levelb.anchor_model.DeviationHead``) learns the distribution of ``(z - mu) / s`` by flow
matching. ``s`` is measured once on train images before the first step and stored with the
head. Resumable; held-out loss on a fixed subset with fixed masks and noise. Writes
``final_dev_head.pt`` (EMA weights, the ones sampled from) and ``final_dev_head_raw.pt``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import signal
import time

import numpy as np
import torch

from . import bifrost_build as bb
from .adarq_model import branch_hidden
from .anchor_model import AnchoredAdaRQ, DeviationHead
from .sample import load_bifrost_branch
from .train_branch import (
    _STOP,
    LatentData,
    _on_signal,
    isolated_rng,
    lr_lambda,
    rng_state,
    set_rng_state,
)
from .upstream import require_official_model


@torch.no_grad()
def anchors(model, conv, prompts, lat, mask, device, micro: int):
    """Frozen Bifrost-1 forward in chunks of ``micro`` images: (h, mu, z) of the MASKED
    patches, fp32, [M, d] each."""
    hs, mus, zs = [], [], []
    for s in range(0, len(prompts), micro):
        sub_p, sub_l, sub_m = prompts[s : s + micro], lat[s : s + micro], mask[s : s + micro]
        flow = {
            k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in bb.t2i_flow(conv, sub_p, sub_l, sub_m).items()
        }
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = branch_hidden(model, flow, len(sub_p))
            mu = model.vision_head(h)
        sel = sub_m.to(device).bool()
        hs.append(h.float()[sel])
        mus.append(mu.float()[sel])
        zs.append(sub_l.to(device).float()[sel])
    return torch.cat(hs), torch.cat(mus), torch.cat(zs)


def residual_rms(model, conv, data, n: int, batch: int, device, seed: int = 11) -> float:
    """RMS of z - mu over masked patches of ``n`` train images with seeded masks: the
    scale that normalises the head's target (a statistic of the train split, not tuned)."""
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(data.train, size=n, replace=False))
    sq, cnt = 0.0, 0
    for s in range(0, n, batch):
        part = idx[s : s + batch]
        prompts, lat = data.batch(part)
        mask = bb.sample_mar_mask(len(part), bb.NUM_TOKENS, rng)
        _, mu, z = anchors(model, conv, prompts, lat, mask, device, batch)
        sq += float((z - mu).double().pow(2).sum())
        cnt += z.numel()
    return math.sqrt(sq / cnt)


@torch.no_grad()
def evaluate(model, head, conv, data, n: int, batch: int, device) -> dict:
    """Held-out flow loss on a FIXED subset with FIXED masks and noise, on its own RNG
    stream (the training stream is untouched)."""
    with isolated_rng(device):
        torch.manual_seed(1234)
        rng = np.random.default_rng(1234)
        tot: dict[str, float] = {}
        cnt = 0
        for s in range(0, n, batch):
            part = data.heldout[s : min(s + batch, n)]
            prompts, lat = data.batch(part)
            mask = bb.sample_mar_mask(len(part), bb.NUM_TOKENS, rng)
            h, mu, z = anchors(model, conv, prompts, lat, mask, device, batch)
            out = head.loss(h, mu, z)
            for k, v in out.items():
                tot[k] = tot.get(k, 0.0) + float(v) * len(part)
            cnt += len(part)
    return {f"heldout_{k}": v / cnt for k, v in tot.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--branch", required=True, help="Bifrost-1 final_trainable.pt (frozen)")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--tok",
        default=None,
        help="levelb.anchor_tokenizer output dir: train anchored AdaRQ-Flow (adaptive codes "
        "for the deviation + flow); without it, the flow-only deviation head",
    )
    ap.add_argument("--vlm", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--processor", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--micro-batch", type=int, default=64, help="images per frozen forward")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--flow-width", type=int, default=2048)
    ap.add_argument("--flow-depth", type=int, default=6)
    ap.add_argument("--flow-reps", type=int, default=4)
    ap.add_argument("--ema", type=float, default=0.9999)
    ap.add_argument("--rms-images", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-n", type=int, default=2048)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()
    require_official_model(args.vlm)
    require_official_model(args.processor)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGUSR1, _on_signal)
    device = torch.device(args.device)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = LatentData(args.data)
    steps_per_epoch = len(data.train) // args.batch
    total = int(math.ceil(args.epochs * steps_per_epoch))
    if total <= args.warmup:
        raise SystemExit(f"budget {total} steps does not exceed the {args.warmup}-step warmup")

    model = load_bifrost_branch(args.vlm, data.width, args.branch, device)
    if device.type == "cpu":
        model = model.float()
    for p in model.parameters():
        p.requires_grad_(False)
    conv = bb.make_conversation(args.processor)

    ckpt = out / "ckpt.pt"
    st = torch.load(ckpt, map_location="cpu", weights_only=False) if ckpt.exists() else None
    tok = None
    if args.tok:
        tok = torch.load(pathlib.Path(args.tok) / "tokenizer.pt", map_location="cpu")
        if tok["width"] != data.width:
            raise SystemExit(f"tokenizer width {tok['width']} != latent width {data.width}")
        res_rms = tok["res_rms"]  # of what the codes leave: the flow target's normaliser
    elif st is not None:
        res_rms = st["res_rms"]
    else:
        n_rms = min(args.rms_images, len(data.train))
        res_rms = residual_rms(model, conv, data, n_rms, args.micro_batch, device)
    torch.manual_seed(args.seed)  # the head's initial weights
    if tok is not None:
        head = AnchoredAdaRQ(
            data.width,
            tok["books"],
            tok["scale"],
            tok["tau"],
            res_rms,
            args.flow_width,
            args.flow_depth,
        ).to(device)
    else:
        head = DeviationHead(data.width, res_rms, args.flow_width, args.flow_depth).to(device)
    ema = copy.deepcopy(head).requires_grad_(False)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, args.warmup, total))
    rng = np.random.default_rng(args.seed)
    step, epoch, pos = 0, 0, 0
    if st is not None:
        head.load_state_dict(st["head"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]
        set_rng_state(st)
        step, epoch, pos = st["step"], st["epoch"], st["pos"]
        print(f"[resume] step {step} (epoch {epoch}, pos {pos})", flush=True)

    def save():
        tmp = out / "ckpt.tmp"
        torch.save(
            {
                "step": step,
                "epoch": epoch,
                "pos": pos,
                "res_rms": res_rms,
                "head": head.state_dict(),
                "ema": ema.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "rng": rng.bit_generator.state,
                **rng_state(),
            },
            tmp,
        )
        tmp.replace(ckpt)

    n_head = sum(p.numel() for p in head.parameters() if p.requires_grad)
    (out / "config.json").write_text(
        json.dumps(
            {
                **vars(args),
                "steps_total": total,
                "steps_per_epoch": steps_per_epoch,
                "res_rms": res_rms,
                "variant": "codes+flow" if tok is not None else "flow",
                "codebook_size": None if tok is None else tok["codebook_size"],
                "max_depth": None if tok is None else tok["max_depth"],
                "tau": None if tok is None else tok["tau"],
                "scale": None if tok is None else tok["scale"],
                "head_parameters": n_head,
                "frozen_parameters": sum(p.numel() for p in model.parameters()),
            },
            indent=2,
        )
    )
    print(f"[anchor] head {n_head:,} trainable | res_rms {res_rms:.4f} | {total} steps", flush=True)

    log = (out / "metrics.jsonl").open("a")
    model.eval()
    head.train()
    perm = np.random.default_rng(args.seed + epoch).permutation(data.train)
    started, t0 = step, time.time()
    while step < total and not _STOP["flag"]:
        if pos + args.batch > len(perm):
            epoch, pos = epoch + 1, 0
            perm = np.random.default_rng(args.seed + epoch).permutation(data.train)
        part = np.sort(perm[pos : pos + args.batch])
        pos += args.batch
        mask = bb.sample_mar_mask(len(part), bb.NUM_TOKENS, rng)
        prompts, lat = data.batch(part)
        h, mu, z = anchors(model, conv, prompts, lat, mask, device, args.micro_batch)
        res = head.loss(h, mu, z, reps=args.flow_reps)
        if not torch.isfinite(res["loss"]):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        res["loss"].backward()
        gnorm = torch.nn.utils.clip_grad_norm_(head.parameters(), args.max_grad_norm)
        opt.step()
        sched.step()
        step += 1
        decay = min(args.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, ph in zip(ema.parameters(), head.parameters(), strict=True):
                pe.mul_(decay).add_(ph.detach(), alpha=1 - decay)
        if step % 50 == 0:
            rate = (step - started) / (time.time() - t0)
            rec = {
                "step": step,
                "epoch": epoch,
                **{k: float(v) for k, v in res.items()},
                "grad_norm": float(gnorm),
                "lr": sched.get_last_lr()[0],
                "steps_per_s": rate,
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"  step {step}/{total} loss {rec['loss']:.4f} {rate:.2f} it/s", flush=True)
        if step % args.eval_every == 0 or step == total:
            val = evaluate(model, ema, conv, data, args.eval_n, args.micro_batch, device)
            log.write(json.dumps({"step": step, **val}) + "\n")
            log.flush()
            print(f"  [heldout] step {step} {val}", flush=True)
        if step % args.save_every == 0 or step == total:
            save()
        if args.max_steps is not None and step - started >= args.max_steps:
            break
    save()
    if step >= total:
        torch.save(ema.state_dict(), out / "final_dev_head.pt")
        torch.save(head.state_dict(), out / "final_dev_head_raw.pt")
        print(f"[anchor] finished {total} steps -> {out}", flush=True)
    else:
        print(f"[anchor] stopped at step {step}/{total}; resubmit to continue", flush=True)


if __name__ == "__main__":
    main()
