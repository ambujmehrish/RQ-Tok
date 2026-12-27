#!/usr/bin/env python3
"""Oracle renders: real held-out images' latents -> the same latent ControlNet + FLUX.

    python -m levelb.oracle_render --mode adaptive --tok $R/adarq_tok \
        --controlnet $R/controlnet/final_controlnet.pt --data $R/imagenet256 \
        --n 2000 --seed 100 --out $R/samples/oracle_adaptive_seed100

No MLLM and no trained head: this locates where class information is lost (EXPERIMENTS.md,
Step 0). The bridge input of each real image is, by ``--mode``:

    latent     its true Qwen latent z                      (ceiling of the renderer)
    adaptive   codes only, Stage 0's halting rule (mean depth 2): zhat, residual dropped
    depthK     codes only, the first K levels at every patch (K = 1 .. D_max)

Images: n/1000 per class from the held-out slice, the same rows as
``class_accuracy --heldout``, so real pixels, true-latent renders and code-only renders
are of the same images. Rendering is ``levelb.sample``'s (same prompts, steps, ControlNet
scale, guidance, per-batch seeds). Validation only; output in ``levelb.sample``'s format.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

from . import bifrost_build as bb
from .adarq_tokenizer import make_quantizer
from .class_accuracy import heldout_rows
from .flux_text import MAX_SEQ, from_bits
from .precompute import read_latents
from .sample import (
    _prompt_inputs,
    caption_prompts,
    load_bifrost_branch,
    load_pipeline,
    mar_decode_anchor,
    reserve_space,
    write_shard,
)
from .upstream import require_official_flux, require_official_model

MODEL_MODES = ("anchors", "dev")  # modes that run the frozen Bifrost-1 branch


def load_quantizers(tok_dir: str | pathlib.Path):
    """Stage 0's quantizer twice: with its halting rule, and at full depth."""
    blob = torch.load(
        pathlib.Path(tok_dir) / "tokenizer.pt", map_location="cpu", weights_only=False
    )
    make = lambda adaptive: make_quantizer(  # noqa: E731
        blob["width"], blob["codebook_size"], blob["max_depth"], tau=blob["tau"], adaptive=adaptive
    )
    qa, qf = make(True), make(False)
    qa.load_state_dict(blob["state_dict"])
    qf.load_state_dict(blob["state_dict"])
    return qa.eval(), qf.eval()


@torch.no_grad()
def bridge_latents(z: torch.Tensor, qa, qf, mode: str):
    """z [B, N, d] fp32 -> (bridge input [B, N, d], depth per patch [B, N] or None, the
    adaptive codes [B, N, D] or None)."""
    if mode == "latent":
        return z, None, None
    b, n, d = z.shape
    flat = z.reshape(-1, d)
    if mode == "adaptive":
        o = qa(flat, update_codebook=False)
        return o.zhat.reshape(b, n, d), o.depths.reshape(b, n), o.codes.reshape(b, n, -1)
    if not (mode.startswith("depth") and mode[5:].isdigit()):
        raise ValueError(f"unknown mode {mode!r}")
    k = int(mode[5:])
    if not 1 <= k <= qf.max_depth:
        raise ValueError(f"{mode}: depth must be 1..{qf.max_depth}")
    codes = qf(flat, update_codebook=False).codes
    zhat = torch.zeros_like(flat)
    for lvl in range(k):
        zhat = zhat + qf._book(lvl).embed[codes[:, lvl]]
    return zhat.reshape(b, n, d), torch.full((b, n), k, device=z.device), None


def halton_order(side: int = 8) -> list[int]:
    """The grid's positions in a low-discrepancy order (Halton, bases 2 and 3): every prefix
    is spread over the image."""

    def radical(i: int, base: int) -> float:
        f, r = 1.0, 0.0
        while i:
            f /= base
            r += f * (i % base)
            i //= base
        return r

    out: list[int] = []
    for i in range(1, 200 * side * side):
        pos = int(radical(i, 2) * side) * side + int(radical(i, 3) * side)
        if pos not in out:
            out.append(pos)
        if len(out) == side * side:
            return out
    raise RuntimeError("Halton sequence did not cover the grid")


class _MeanHead:
    """Stands in for a deviation head: the anchored sampler then returns the regression
    output itself, i.e. Bifrost-1's decoding with one conditional pass per step."""

    def sample(self, h, mu, *args, **kwargs):
        return mu.float(), None


@torch.no_grad()
def regress_from_anchors(model, conv, prompts, z, order, m: int, passes: int = 1):
    """Anchor test: the first ``m`` positions of ``order`` hold the REAL latents; the frozen
    Bifrost-1 branch regresses all other positions in ``passes`` conditional passes (equal
    shares of the remaining positions, taken in ``order``). Returns [B, N, d] fp32."""
    n_tok, dev = z.shape[1], z.device
    text, attn, pos_ids, img_pos = _prompt_inputs(model, conv, [], prompts, dev)
    tokens = model.mask_token.repeat(len(prompts), n_tok, 1).clone()
    known, rest = order[:m], order[m:]
    tokens[:, known] = z[:, known].to(tokens.dtype)
    bounds = np.linspace(0, len(rest), passes + 1).round().astype(int)
    for p in range(passes):
        out = model.vision_language_model(
            inputs_embeds=torch.cat((text, tokens + model.learnable_pos_emb), dim=1),
            use_cache=None,
            attention_mask=attn,
            past_key_values=None,
            return_dict=True,
            position_ids=pos_ids,
            image_position_mask=img_pos,
            t_emb=None,
        )
        pred = model.vision_head(out["hidden_states"][:, -n_tok:])
        idx = rest[bounds[p] : bounds[p + 1]]
        tokens[:, idx] = pred[:, idx].to(tokens.dtype)
    return tokens.float()


@torch.no_grad()
def shape_deviation(r: torch.Tensor, kind: str, rank: int, generator=None) -> torch.Tensor:
    """r [n, N, d]: real deviations of latents from the decoded regression output. Returns a
    deviation of the same shape:
      real  r itself
      pca   r projected on the top ``rank`` principal directions of its patches
      cov   Gaussian noise with the patches' empirical mean and covariance (independent
            across patches; the images' own deviations are not used)
      iso   Gaussian noise with the patches' mean and the same total variance, isotropic."""
    if kind == "real":
        return r
    n, tok, d = r.shape
    flat = r.reshape(-1, d).double()
    mean = flat.mean(0)
    c = flat - mean
    if kind == "iso":
        eps = torch.randn(c.shape, device=r.device, generator=generator, dtype=torch.float64)
        return (mean + eps * c.pow(2).mean().sqrt()).reshape(n, tok, d).float()
    evals, evecs = torch.linalg.eigh(c.T @ c / len(c))  # ascending
    if kind == "pca":
        if not 1 <= rank <= d:
            raise ValueError(f"rank must be 1..{d}")
        v = evecs[:, -rank:]
        return (mean + (c @ v) @ v.T).reshape(n, tok, d).float()
    if kind == "cov":
        eps = torch.randn(c.shape, device=r.device, generator=generator, dtype=torch.float64)
        return (mean + (eps * evals.clamp_min(0).sqrt()) @ evecs.T).reshape(n, tok, d).float()
    raise ValueError(f"unknown deviation kind {kind!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", required=True, help="latent, adaptive, depthK, anchors or dev")
    ap.add_argument("--branch", default=None, help="anchors/dev: Bifrost-1 final_trainable.pt")
    ap.add_argument("--vlm", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--processor", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--anchors", type=int, default=0, help="anchors: real tokens revealed")
    ap.add_argument("--passes", type=int, default=1, help="anchors: passes for the rest")
    ap.add_argument("--dev-kind", default="real", help="dev: real, pca, cov or iso")
    ap.add_argument("--dev-rank", type=int, default=32, help="dev pca: directions kept")
    ap.add_argument("--dev-beta", type=float, default=1.0, help="dev: scale of the deviation")
    ap.add_argument("--tok", default=None, help="Stage-0 dir (all modes but latent)")
    ap.add_argument("--controlnet", required=True, help="final_controlnet.pt of Stage 2")
    ap.add_argument("--data", required=True, help="imagenet256 dir, or a caption directory")
    ap.add_argument(
        "--caption-rows",
        choices=["all", "heldout"],
        default="all",
        help="caption directory: all rows (a test directory) or the split's held-out rows",
    )
    ap.add_argument("--flux", default="black-forest-labs/FLUX.1-dev")
    ap.add_argument("--n", type=int, default=2000, help="images, class-balanced")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--cn-scale", type=float, default=0.7)
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    require_official_flux(args.flux)
    codes_mode = args.mode not in ("latent", *MODEL_MODES)
    if codes_mode and not args.tok:
        raise SystemExit(f"--mode {args.mode} needs --tok")
    if args.mode in MODEL_MODES:
        if not args.branch:
            raise SystemExit(f"--mode {args.mode} needs --branch")
        require_official_model(args.vlm)
        require_official_model(args.processor)

    dev = torch.device(args.device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    root = pathlib.Path(args.data)
    meta = json.loads((root / "meta.json").read_text())
    width = int(meta["latent_width"])
    t2i = meta.get("prompts") == "captions"
    if t2i:
        # a caption directory (text-to-image): real images' latents with their own first
        # caption as FLUX's text; `labels` holds the rows
        if args.mode in MODEL_MODES:
            raise SystemExit(f"--mode {args.mode} is for class prompts")
        rows, captions = caption_prompts(root, args.caption_rows, args.n)
        labels, t5, pooled = rows.astype(np.int64), None, None
    else:
        t5 = from_bits(np.load(root / "flux_t5.npy"))
        pooled = from_bits(np.load(root / "flux_pooled.npy"))
        rows = heldout_rows(root, args.n)
        labels = np.asarray(np.load(root / "labels_train.npy", mmap_mode="r")[rows])
        labels = labels.astype(np.int64)
    lat = np.load(root / "latents_train.npy", mmap_mode="r")
    lo, hi = args.shard * args.n // args.nshards, (args.shard + 1) * args.n // args.nshards
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    part = out / f"shard{args.shard:02d}of{args.nshards:02d}.npz"
    if part.exists():
        print(f"{part} exists; nothing to do")
        return

    qa = qf = stored = model = conv = bridges = None
    names = None
    if args.mode in MODEL_MODES:
        names = json.loads((root / "class_names.json").read_text())
        model = load_bifrost_branch(args.vlm, width, args.branch, dev)
        model = model.to(torch.bfloat16) if dev.type == "cuda" else model.float()
        conv = bb.make_conversation(args.processor)
    if codes_mode:
        qa, qf = (q.to(dev) for q in load_quantizers(args.tok))
        if width != qa.cfg.clip_dim:
            raise SystemExit(f"tokenizer width {qa.cfg.clip_dim} != latent width {width}")
        stored = np.load(pathlib.Path(args.tok) / "codes_train.npy", mmap_mode="r")
    pipe = load_pipeline(args.flux, args.controlnet, width, dev, dtype)

    order = halton_order(int(round(bb.NUM_TOKENS**0.5)))
    if args.mode == "dev":
        # decoded regression output of every image's class, then the shaped deviation
        mus, zs = [], []
        for s in range(lo, hi, args.batch):
            e = min(s + args.batch, hi)
            prompts = [names[int(c)] for c in labels[s:e]]
            mu = mar_decode_anchor(
                model, _MeanHead(), conv, prompts, beta=0.0, np_seed=args.seed * 1_000_003 + s
            )[0]
            mus.append(mu.float())
            zs.append(read_latents(lat[rows[s:e]]).float().to(dev))
        mu_all, z_all = torch.cat(mus), torch.cat(zs)
        g_dev = torch.Generator(device=dev).manual_seed(args.seed + 17)
        shaped = shape_deviation(z_all - mu_all, args.dev_kind, args.dev_rank, g_dev)
        bridges = (mu_all + args.dev_beta * shaped).cpu()
        del mus, zs, mu_all, z_all, shaped

    imgs = np.zeros((hi - lo, args.res, args.res, 3), dtype=np.uint8)
    hold = reserve_space(part, imgs.nbytes)
    err_sq = z_sq = rel_sum = 0.0
    n_patch = agree = n_codes = 0
    depth_hist = np.zeros(5, dtype=np.int64)
    for s in range(lo, hi, args.batch):
        e = min(s + args.batch, hi)
        if t2i:
            with torch.no_grad():  # T5 with a graph kept fills the GPU (job 1512542)
                text, text_pooled, _ = pipe.encode_prompt(
                    prompt=captions[s:e],
                    prompt_2=captions[s:e],
                    device=dev,
                    max_sequence_length=MAX_SEQ,
                )
            if text.requires_grad or text_pooled.requires_grad:
                raise RuntimeError("caption embeddings carry a graph")
        else:
            idx = torch.from_numpy(labels[s:e])
            text, text_pooled = t5[idx], pooled[idx]
        z = read_latents(lat[rows[s:e]]).float().to(dev)
        if args.mode == "anchors":
            prompts = [names[int(c)] for c in labels[s:e]]
            bridge = regress_from_anchors(model, conv, prompts, z, order, args.anchors, args.passes)
            depth = codes = None
        elif args.mode == "dev":
            bridge, depth, codes = bridges[s - lo : e - lo].to(dev), None, None
        else:
            bridge, depth, codes = bridge_latents(z, qa, qf, args.mode)
        diff = (z - bridge).norm(dim=-1)
        err_sq += float(diff.pow(2).sum())
        z_sq += float(z.pow(2).sum())
        rel_sum += float((diff / z.norm(dim=-1).clamp_min(1e-8)).sum())
        n_patch += diff.numel()
        if depth is not None:
            depth_hist += np.bincount(depth.flatten().cpu().numpy(), minlength=5)[:5]
        if codes is not None:  # the encoder here must be the one that wrote Stage 0's codes
            ref = torch.from_numpy(np.asarray(stored[rows[s:e]], dtype=np.int64)).to(dev)
            agree += int((codes == ref).sum())
            n_codes += codes.numel()
        g = torch.Generator(device=dev).manual_seed(args.seed * 1_000_003 + s)
        res = pipe(
            prompt_embeds=text.to(dev, dtype),
            pooled_prompt_embeds=text_pooled.to(dev, dtype),
            control_image=bridge.to(dtype),
            num_inference_steps=args.steps,
            controlnet_conditioning_scale=args.cn_scale,
            guidance_scale=args.guidance,
            generator=g,
            height=args.res,
            width=args.res,
            output_type="np",
        ).images
        imgs[s - lo : e - lo] = (np.clip(res, 0, 1) * 255).round().astype(np.uint8)
        print(f"  {e - lo}/{hi - lo} images", flush=True)
    code_agreement = agree / n_codes if n_codes else None
    if code_agreement is not None and code_agreement < 0.999:
        raise SystemExit(
            f"only {code_agreement:.4f} of the codes match Stage 0's stored codes: "
            "wrong tokenizer or latents"
        )
    write_shard(part, hold, arr_0=imgs, labels=labels[lo:hi], rows=rows[lo:hi])
    (out / f"shard{args.shard:02d}of{args.nshards:02d}.json").write_text(
        json.dumps(
            {
                **vars(args),
                "arm": f"oracle:{args.mode}",
                "range": [lo, hi],
                "source": f"real latents of the caption directory's {args.caption_rows} rows"
                if t2i
                else "real held-out latents, class-balanced (class_accuracy --heldout rows)",
                "prompts": captions[lo:hi] if t2i else None,
                "mean_relative_residual": rel_sum / n_patch,
                "energy_unexplained": err_sq / z_sq,
                "mean_depth": float((depth_hist * np.arange(5)).sum() / depth_hist.sum())
                if depth_hist.sum()
                else None,
                "depth_hist": depth_hist[1:].tolist() if depth_hist.sum() else None,
                "stored_code_agreement": code_agreement,
            },
            indent=2,
        )
    )
    print(f"wrote {part}")


if __name__ == "__main__":
    main()
