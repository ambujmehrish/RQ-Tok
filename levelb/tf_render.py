#!/usr/bin/env python3
"""Why do AdaRQ-Flow's latents lose class information in the renderer?  (no training)

    python -m levelb.tf_render --variant own_greedy --data $R/imagenet256 --tok $R/adarq_tok \
        --run $R/branch_adarq --controlnet $R/controlnet/final_controlnet.pt \
        --out $R/samples/tf_own_greedy_seed100

Teacher forcing through the published, unchanged renderer. For 2,000 class-balanced held-out
images (the rows of ``class_accuracy --heldout``) with fixed MAR masks, the VISIBLE patches
stay real and every MASKED patch is replaced, in one pass from real context, by:

    true           the true latent (reference)
    codes_true     the image's true Stage-0 codes, no residual
    codes_flow     true codes + the flow head's residual (noise 0.6)
    own_greedy     the head's own greedy codes + residual (noise 0.6): sampler F, one step
    own_greedy_g2  as own_greedy with random-class guidance 2 on codes and flow
    bifrost        the Bifrost-1 branch's regression prediction (its own head)

then rendered with the protocol's FLUX settings, in ``levelb.sample``'s output format (scored
by ``adm_score`` and ``class_accuracy``). Predictions come from real context, so patches
cannot drift apart across a rollout; comparing with the full rollout's images isolates the
rollout's spatial coherence. The JSON also records latent statistics, among them the mean
cosine similarity of 4-neighbour patches against random patch pairs (spatial coherence).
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
from .class_accuracy import heldout_rows
from .flux_text import from_bits
from .sample import load_bifrost_branch, load_pipeline, random_other_classes
from .train_adarq import CodedData
from .upstream import require_official_flux, require_official_model

VARIANTS = ("true", "codes_true", "codes_flow", "own_greedy", "own_greedy_g2", "bifrost")
SIDE = 8


@torch.no_grad()
def coherence(z: torch.Tensor, gen: torch.Generator | None = None) -> dict[str, float]:
    """z [B, 64, d] on an 8x8 grid: mean cosine of 4-neighbour patch pairs, of random
    pairs from the same image, their difference, and the mean patch norm."""
    b, n, d = z.shape
    g = torch.nn.functional.normalize(z.float(), dim=-1).reshape(b, SIDE, SIDE, d)
    horiz = (g[:, :, 1:] * g[:, :, :-1]).sum(-1).mean()
    vert = (g[:, 1:] * g[:, :-1]).sum(-1).mean()
    adj = float((horiz + vert) / 2)
    flat = g.reshape(b, n, d)
    i = torch.randint(0, n, (b, 256), generator=gen, device=z.device)
    j = torch.randint(0, n, (b, 256), generator=gen, device=z.device)
    keep = i != j
    pair = (flat.gather(1, i[..., None].expand(-1, -1, d)) *
            flat.gather(1, j[..., None].expand(-1, -1, d))).sum(-1)  # fmt: skip
    rand = float(pair[keep].mean())
    return {
        "neighbour_cos": adj,
        "random_pair_cos": rand,
        "coherence": adj - rand,
        "patch_norm": float(z.float().norm(dim=-1).mean()),
    }


def _hidden(model, conv, prompts, lat, mask, dev):
    flow = {
        k: v.to(dev) if torch.is_tensor(v) else v
        for k, v in bb.t2i_flow(conv, prompts, lat, mask).items()
    }
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        return branch_hidden(model, flow, len(prompts))


@torch.no_grad()
def predict(variant: str, models: dict, conv, names, prompts, labels, lat, codes, mask, dev,
            seed: int, flow_steps: int, null_denoise: bool = False) -> torch.Tensor:  # fmt: skip
    """The masked patches' latents [M, d] for ``variant`` (visible patches stay real)."""
    sel = mask.to(dev).bool()
    z = lat.to(dev).float()
    if variant == "true":
        return z[sel]
    if variant == "bifrost":
        model = models["bifrost"]
        h = _hidden(model, conv, prompts, lat, mask, dev)
        return model.vision_head(h)[sel].float()
    model, heads = models["adarq"]
    cm = codes.to(dev)[sel]
    depth = (cm != heads.K).sum(-1)
    zhat_true = heads.prefixes(cm)[torch.arange(len(cm), device=dev), depth].float()
    if variant == "codes_true":
        return zhat_true

    def gen(k):
        return torch.Generator(device=dev).manual_seed(seed * 101 + k)

    h = _hidden(model, conv, prompts, lat, mask, dev)[sel].float()
    if variant == "codes_flow":
        return heads.residual(h, zhat_true, residual_scale=0.6, flow_steps=flow_steps,
                              generator=gen(1), null_denoise=null_denoise)  # fmt: skip
    gens = {n: gen(10 + i) for i, n in enumerate(("code", "halt", "res"))}
    if variant == "own_greedy":
        return heads.sample(h, greedy=True, residual_scale=0.6, flow_steps=flow_steps,
                            generators=gens, null_denoise=null_denoise)[0]  # fmt: skip
    if variant == "own_greedy_g2":
        rng = np.random.default_rng(seed * 7 + 5)
        neg = random_other_classes(names, labels, rng)
        h_u = _hidden(model, conv, neg, lat, mask, dev)[sel].float()
        return heads.sample(h, h_u, cfg_weight=2.0, greedy=True, residual_scale=0.6,
                            flow_steps=flow_steps, generators=gens,
                            null_denoise=null_denoise)[0]  # fmt: skip
    raise ValueError(f"unknown variant {variant!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--run", default=None, help="AdaRQ-Flow run dir (adarq variants)")
    ap.add_argument("--bifrost-branch", default=None, help="Bifrost-1 final_trainable.pt")
    ap.add_argument("--controlnet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vlm", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--processor", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--flux", default="black-forest-labs/FLUX.1-dev")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--flow-steps", type=int, default=32)
    ap.add_argument(
        "--null-denoise",
        action="store_true",
        help="remove the noise left where the flow head cannot write",
    )
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--cn-scale", type=float, default=0.7)
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    require_official_model(args.vlm)
    require_official_model(args.processor)
    require_official_flux(args.flux)
    dev = torch.device(args.device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    root = pathlib.Path(args.data)
    data = CodedData(args.data, args.tok)
    t5 = from_bits(np.load(root / "flux_t5.npy"))
    pooled = from_bits(np.load(root / "flux_pooled.npy"))
    rows = heldout_rows(root, args.n)
    labels = np.asarray(data.lab[rows]).astype(np.int64)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    part = out / "shard00of01.npz"
    if part.exists():
        print(f"{part} exists; nothing to do")
        return

    models: dict = {}
    if args.variant in ("codes_true", "codes_flow", "own_greedy", "own_greedy_g2"):
        if not args.run:
            raise SystemExit(f"--variant {args.variant} needs --run")
        books, res_rms, _, _ = load_books(str(pathlib.Path(args.tok) / "tokenizer.pt"))
        model, heads, _, _ = load_run(pathlib.Path(args.run), args.vlm, data.width, books,
                                      res_rms, dev)  # fmt: skip
        model = model.to(torch.bfloat16) if dev.type == "cuda" else model.float()
        models["adarq"] = (model, heads)
    if args.variant == "bifrost":
        if not args.bifrost_branch:
            raise SystemExit("--variant bifrost needs --bifrost-branch")
        model = load_bifrost_branch(args.vlm, data.width, args.bifrost_branch, dev)
        models["bifrost"] = model.to(torch.bfloat16) if dev.type == "cuda" else model.float()
    conv = bb.make_conversation(args.processor)
    pipe = load_pipeline(args.flux, args.controlnet, data.width, dev, dtype)

    rng = np.random.default_rng(1234)  # the same masks for every variant
    imgs = np.zeros((len(rows), args.res, args.res, 3), dtype=np.uint8)
    stats_true: dict[str, float] = {}
    stats_var: dict[str, float] = {}
    err_sq = z_sq = 0.0
    n_masked = n_tok = 0
    cg = torch.Generator(device=dev).manual_seed(args.seed + 3)
    for s in range(0, len(rows), args.batch):
        idx = rows[s : s + args.batch]
        lab = labels[s : s + args.batch]
        prompts = [data.names[int(c)] for c in lab]
        _, lat, codes = data.batch(idx)  # rows are sorted, so batch order is kept
        mask = bb.sample_mar_mask(len(idx), bb.NUM_TOKENS, rng)
        sel = mask.to(dev).bool()
        z = lat.to(dev).float()
        bridge = z.clone()
        bridge[sel] = predict(args.variant, models, conv, data.names, prompts, lab, lat, codes,
                              mask, dev, args.seed + s, args.flow_steps,
                              args.null_denoise).float()  # fmt: skip
        err_sq += float((bridge - z)[sel].pow(2).sum())
        z_sq += float(z[sel].pow(2).sum())
        n_masked += int(sel.sum())
        n_tok += sel.numel()
        for acc, src in ((stats_true, z), (stats_var, bridge)):
            for k, v in coherence(src, cg).items():
                acc[k] = acc.get(k, 0.0) + v * len(idx)
        g = torch.Generator(device=dev).manual_seed(args.seed * 1_000_003 + s)
        cls = torch.from_numpy(lab)
        res = pipe(
            prompt_embeds=t5[cls].to(dev, dtype),
            pooled_prompt_embeds=pooled[cls].to(dev, dtype),
            control_image=bridge.to(dtype),
            num_inference_steps=args.steps,
            controlnet_conditioning_scale=args.cn_scale,
            guidance_scale=args.guidance,
            generator=g,
            height=args.res,
            width=args.res,
            output_type="np",
        ).images
        imgs[s : s + len(idx)] = (np.clip(res, 0, 1) * 255).round().astype(np.uint8)
        print(f"  {s + len(idx)}/{len(rows)} images", flush=True)
    np.savez(part, arr_0=imgs, labels=labels, rows=rows)
    n_img = len(rows)
    (out / "shard00of01.json").write_text(
        json.dumps(
            {
                **vars(args),
                "arm": f"teacher_forced:{args.variant}",
                "source": "held-out images, visible patches real, masked patches replaced",
                "masked_share": n_masked / n_tok,
                "masked_energy_unexplained": err_sq / z_sq,
                "latent_stats_true": {k: v / n_img for k, v in stats_true.items()},
                "latent_stats_variant": {k: v / n_img for k, v in stats_var.items()},
            },
            indent=2,
        )
    )
    print(f"wrote {part}")


if __name__ == "__main__":
    main()
