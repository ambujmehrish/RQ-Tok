#!/usr/bin/env python3
"""Data directory for one backbone of the cross-family study.

    python -m levelb.precompute_backbone --src $R/imagenet256 --split split_in100.npz \
        --backbone OpenGVLab/InternVL2_5-1B --out $R/imagenet256_in100_internvl2_5_1b

Takes the rows of a class-subset split of the Qwen data directory (``--src``, written by
``levelb.precompute``; the same 256-px crops and labels) and writes a self-contained data
directory for another MLLM: its crops, labels, class names and FLUX text embeddings
(copied), the backbone's own bridge latents (``latents_train.npy``, bf16 bit patterns
[rows, 64, d], d = the LM's width), ``split_seed0.npz`` and the subset split file with
the indices renumbered to the new rows, and ``rows.npy`` (the source row of every row).
Every training and sampling stage then runs on it unchanged (``--data``).

Bridge latents = what the MLLM's language model receives for an image, as Qwen2.5-VL's
merger output is for the Qwen arm:
- InternVL2.5 (``internvl_chat``): the 448-px view (the model's native tile; bicubic resize
  of the crop, ImageNet normalisation, as InternVL's own preprocessing), InternViT ->
  pixel shuffle (0.5) -> ``mlp1``: 16 x 16 tokens of the LM's width, averaged over 2 x 2
  neighbours to the recipe's 8 x 8 = 64 (each token then covers 1/8 of the image side, as
  Qwen's 64 tokens at 224 px).
- SmolVLM-500M (``idefics3``): the 512-px global view through the model's own image
  processor (no tile splitting), SigLIP -> connector (pixel shuffle 4 + projection): 8 x 8 =
  64 tokens of the LM's width natively, no pooling.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

from .flux_text import bf16_bits
from .generic_bridge import REVISIONS, _config

TOKENS, SIDE = 64, 8
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class InternVLLatents:
    """InternVL2.5 bridge latents [B, 64, d] from uint8 crops [B, H, W, 3]."""

    def __init__(self, name: str, device, dtype=torch.bfloat16) -> None:
        from transformers import AutoModel

        model = AutoModel.from_pretrained(
            name, revision=REVISIONS.get(name), torch_dtype=dtype, trust_remote_code=True,
            use_flash_attn=False,
        )  # fmt: skip
        self.model = model.eval().to(device)
        self.res = int(model.config.force_image_size)
        self.width = int(model.config.llm_config.hidden_size)
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def __call__(self, crops: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(crops)).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(self.res, self.res), mode="bicubic", align_corners=False)
        x = x.clamp(0, 1)
        mean = torch.tensor(IMAGENET_MEAN)[None, :, None, None]
        std = torch.tensor(IMAGENET_STD)[None, :, None, None]
        x = ((x - mean) / std).to(self.device, self.dtype)
        z = self.model.extract_feature(x)  # [B, g*g, d]
        return pool_to_grid(z.float(), SIDE)


def pool_to_grid(z: torch.Tensor, side: int) -> torch.Tensor:
    """[B, g*g, d] tokens in row-major grid order -> [B, side*side, d] by average pooling."""
    b, n, d = z.shape
    g = int(round(n**0.5))
    if g * g != n or g % side:
        raise ValueError(f"{n} tokens are not a square grid divisible to {side} x {side}")
    grid = z.transpose(1, 2).reshape(b, d, g, g)
    pooled = F.avg_pool2d(grid, g // side)
    return pooled.reshape(b, d, side * side).transpose(1, 2)


class Idefics3Latents:
    """SmolVLM (Idefics3) bridge latents [B, 64, d] from uint8 crops [B, H, W, 3].

    The model's own image processor without tile splitting: the crop as one global view of
    ``max_image_size`` (512 px for SmolVLM-500M; Lanczos, mean / std 0.5), then the vision
    tower and the connector (pixel shuffle + projection) — exactly what the LM receives for
    ``<global-img>``. The checkpoint must give the recipe's 8 x 8 tokens natively."""

    def __init__(self, name: str, device, dtype=torch.bfloat16) -> None:
        from transformers import AutoImageProcessor, AutoModelForImageTextToText

        rev = REVISIONS.get(name)
        model = AutoModelForImageTextToText.from_pretrained(name, revision=rev, torch_dtype=dtype)
        self.proc = AutoImageProcessor.from_pretrained(name, revision=rev)
        self.res = int(self.proc.max_image_size["longest_edge"])
        cfg = model.config
        side = cfg.vision_config.image_size // cfg.vision_config.patch_size // cfg.scale_factor
        if cfg.vision_config.image_size != self.res or side != SIDE:
            raise SystemExit(f"{name}: {side} x {side} tokens per {self.res}-px view, need {SIDE}")
        self.vision = model.model.vision_model.eval().to(device)
        self.connector = model.model.connector.eval().to(device)
        self.width = int(cfg.text_config.hidden_size)
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def __call__(self, crops: np.ndarray) -> torch.Tensor:
        out = self.proc(
            images=[[c] for c in np.ascontiguousarray(crops)], do_image_splitting=False,
            size={"longest_edge": self.res}, return_tensors="pt",
        )  # fmt: skip
        x = out["pixel_values"]  # [B, 1, 3, res, res]
        if x.shape[1:] != (1, 3, self.res, self.res) or not bool(out["pixel_attention_mask"].all()):
            raise RuntimeError(f"unexpected processor output {tuple(x.shape)}")
        x = x[:, 0].to(self.device, self.dtype)
        g = self.res // self.vision.config.patch_size
        patches = torch.ones(len(x), g, g, dtype=torch.bool, device=self.device)
        h = self.vision(pixel_values=x, patch_attention_mask=patches).last_hidden_state
        z = self.connector(h)  # [B, 64, d]
        if z.shape[1:] != (TOKENS, self.width):
            raise RuntimeError(f"connector gave {tuple(z.shape)}")
        return z.float()


EXTRACTORS = {"internvl_chat": InternVLLatents, "idefics3": Idefics3Latents}


def build_extractor(name: str, device):
    kind = _config(name).get("model_type")
    if kind not in EXTRACTORS:
        raise SystemExit(f"{name}: no latent extractor for backbone type {kind!r}")
    return EXTRACTORS[kind](name, device)


def write_data_dir(src: pathlib.Path, split: str, out: pathlib.Path, extractor, batch: int,
                   backbone: str) -> dict:  # fmt: skip
    """The subset rows of ``src`` with the extractor's latents; resumable per batch."""
    s = np.load(src / split)
    rows = np.sort(np.concatenate([s["train"], s["heldout"]]))
    if len(np.unique(rows)) != len(rows):
        raise SystemExit(f"{split}: train and held-out rows overlap")
    new = {int(r): i for i, r in enumerate(rows)}
    out.mkdir(parents=True, exist_ok=True)
    crops_src = np.load(src / "crops_train.npy", mmap_mode="r")
    labels_src = np.load(src / "labels_train.npy", mmap_mode="r")
    n = len(rows)
    np.save(out / "rows.npy", rows)
    np.save(out / "labels_train.npy", np.asarray(labels_src[rows]))
    for f in ("class_names.json", "flux_t5.npy", "flux_pooled.npy"):
        if not (out / f).exists():
            shutil.copy(src / f, out / f)
    remap = {k: np.array([new[int(r)] for r in s[k]], dtype=np.int64) for k in ("train", "heldout")}
    extra = {"classes": s["classes"]} if "classes" in s.files else {}
    np.savez(out / split, **remap, **extra)
    np.savez(out / "split_seed0.npz", **remap)

    crops = np.lib.format.open_memmap(
        out / "crops_train.npy", mode="r+" if (out / "crops_train.npy").exists() else "w+",
        dtype=np.uint8, shape=(n,) + crops_src.shape[1:],
    )  # fmt: skip
    lat_path = out / "latents_train.npy"
    lats = None
    done = out / "done.json"
    start = json.loads(done.read_text())["next"] if done.exists() else 0
    t0 = time.time()
    for a in range(start, n, batch):
        b = min(a + batch, n)
        part = np.asarray(crops_src[rows[a:b]])
        crops[a:b] = part
        z = extractor(part)
        if lats is None:
            lats = np.lib.format.open_memmap(
                lat_path, mode="r+" if lat_path.exists() else "w+", dtype=np.uint16,
                shape=(n, TOKENS, z.shape[-1]),
            )  # fmt: skip
        lats[a:b] = bf16_bits(z.to(torch.bfloat16).cpu())
        if (b // batch) % 50 == 0 or b == n:
            crops.flush()
            lats.flush()
            done.write_text(json.dumps({"next": b}))
            print(f"  {b}/{n} rows, {(b - start) / (time.time() - t0):.1f} rows/s", flush=True)
    width = (
        int(lats.shape[-1]) if lats is not None else int(np.load(lat_path, mmap_mode="r").shape[-1])
    )
    meta = {"rows": n, "latent_width": width, "tokens": TOKENS, "backbone": backbone,
            "source": str(src), "split": split}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True, help="the Qwen data directory (levelb.precompute)")
    ap.add_argument("--split", required=True, help="class-subset split file in --src")
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    from .upstream import require_official_model

    require_official_model(args.backbone)
    ext = build_extractor(args.backbone, torch.device(args.device))
    meta = write_data_dir(pathlib.Path(args.src), args.split, pathlib.Path(args.out), ext,
                          args.batch, args.backbone)  # fmt: skip
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
