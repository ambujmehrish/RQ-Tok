#!/usr/bin/env python3
"""COCO 2017 captions for the text-to-image experiment: crops, Qwen latents, captions.

    python -m levelb.precompute_coco --coco $COCO_ROOT --split train --out $LEVELB_ROOT/coco256
    python -m levelb.precompute_coco --coco $COCO_ROOT --split val --out $LEVELB_ROOT/coco256_val

The same recipe as ``levelb.precompute`` for ImageNet, on the official COCO files
(``<coco>/<split>2017/*.jpg`` and ``<coco>/annotations/captions_<split>2017.json``):
    crops_train.npy    uint8  [N, 256, 256, 3]  resize-short-side 256 (bilinear) + centre crop
    latents_train.npy  uint16 [N, 64, d]        bf16 bits of the Qwen2.5-VL latents of the crop
    captions.json      [N] lists of the image's captions, in annotation-id order
    image_ids.npy      int64  [N]               COCO image ids; rows are in image-id order
    split_seed0.npz    train / heldout rows (train split only; the held-out rows are for
                       checkpoint selection, never for the reported numbers)
The arrays keep the ImageNet file names so every later stage reads either dataset. Rows are
done in chunks, each marked when finished: a killed job resumes. A missing or undecodable
image raises; nothing is skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from PIL import Image

from . import imagenet as inet
from .precompute import TOKENS, QwenLatents, _open
from .upstream import require_official_model

EXPECT = {"train": 118_287, "val": 5_000}  # COCO 2017 images that have captions
HELDOUT = 2_000


def read_captions(coco: str | pathlib.Path, split: str) -> tuple[list[dict], list[list[str]]]:
    """(images in image-id order, their captions in annotation-id order)."""
    path = pathlib.Path(coco) / "annotations" / f"captions_{split}2017.json"
    if not path.is_file():
        raise SystemExit(f"{path} missing: run scripts/levelb/coco_setup.sbatch")
    blob = json.loads(path.read_text())
    caps: dict[int, list[tuple[int, str]]] = {}
    for a in blob["annotations"]:
        text = " ".join(str(a["caption"]).split())
        if text:
            caps.setdefault(int(a["image_id"]), []).append((int(a["id"]), text))
    images = sorted((im for im in blob["images"] if int(im["id"]) in caps), key=lambda im: im["id"])
    if len({int(im["id"]) for im in images}) != len(images):
        raise SystemExit(f"{path}: duplicate image ids")
    captions = [[t for _, t in sorted(caps[int(im["id"])])] for im in images]
    return images, captions


def _crop_file(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(inet.center_crop(im), dtype=np.uint8)


def heldout_rows(n: int, k: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[k:]), np.sort(perm[:k])


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--coco", required=True, help="dir with train2017/, val2017/, annotations/")
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vlm", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--batch", type=int, default=32)  # upstream's window tables: see precompute
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--expect-total", type=int, default=None, help="default: COCO 2017's count")
    ap.add_argument("--heldout", type=int, default=HELDOUT)
    args = ap.parse_args()
    require_official_model(args.vlm)

    images, captions = read_captions(args.coco, args.split)
    total = len(images)
    expect = EXPECT[args.split] if args.expect_total is None else args.expect_total
    if total != expect:
        raise SystemExit(f"{args.split}: {total} captioned images, expected {expect}")
    folder = pathlib.Path(args.coco) / f"{args.split}2017"
    files = [str(folder / im["file_name"]) for im in images]
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        raise SystemExit(f"{len(missing)} images missing under {folder}, e.g. {missing[0]}")

    extract = QwenLatents(args.vlm, torch.device(args.device))
    out = pathlib.Path(args.out)
    (out / "done").mkdir(parents=True, exist_ok=True)
    crops = _open(out / "crops_train.npy", np.uint8, (total, inet.VAE_RES, inet.VAE_RES, 3))
    lats = _open(out / "latents_train.npy", np.uint16, (total, TOKENS, extract.width))

    starts = list(range(0, total, args.chunk))
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        for k, a in enumerate(starts):
            marker = out / "done" / f"{k:05d}.json"
            if marker.exists():
                continue
            b = min(a + args.chunk, total)
            crops[a:b] = np.stack(list(pool.map(_crop_file, files[a:b], chunksize=64)))
            for s in range(a, b, args.batch):
                e = min(s + args.batch, b)
                z = extract(crops[s:e])
                lats[s:e] = z.view(torch.int16).numpy().view(np.uint16)  # exact bf16 bits
            crops.flush()
            lats.flush()
            marker.write_text(json.dumps({"start": a, "end": b}))
            rate = (b - starts[0]) / max(1e-9, time.time() - t0)
            print(f"  rows {a}-{b} of {total} | chunk {k + 1}/{len(starts)} | {rate:.1f} rows/s",
                  flush=True)  # fmt: skip

    if len(list((out / "done").glob("*.json"))) != len(starts):
        raise SystemExit("not every chunk is done")
    (out / "captions.json").write_text(json.dumps(captions))
    np.save(out / "image_ids.npy", np.asarray([int(im["id"]) for im in images], dtype=np.int64))
    if args.split == "train":
        if not 0 < args.heldout < total:
            raise SystemExit(f"--heldout {args.heldout} out of range for {total} rows")
        train, held = heldout_rows(total, args.heldout)
        np.savez(out / "split_seed0.npz", train=train, heldout=held, seed=0)
    (out / "meta.json").write_text(
        json.dumps(
            {
                "rows": total,
                "vlm": args.vlm,
                "latent_width": extract.width,
                "latent_tokens": TOKENS,
                "latent_dtype": "bfloat16 stored as uint16 bits",
                "dataset": "coco2017",
                "split": args.split,
                "prompts": "captions",
                "captions": int(sum(len(c) for c in captions)),
                "crop": "resize short side 256 (bilinear) + centre crop 256",
                "qwen_view": "same crop resized to 224 (bicubic) -> Qwen image processor",
            },
            indent=2,
        )
    )
    print(f"done: {total} images, {sum(len(c) for c in captions)} captions -> {out}")


if __name__ == "__main__":
    main()
