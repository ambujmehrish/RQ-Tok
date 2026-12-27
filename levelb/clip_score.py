#!/usr/bin/env python3
"""Caption agreement of generated images (text-to-image mode).

    python -m levelb.clip_score --samples <folder>/samples_5000.npz --data $LEVELB_ROOT/coco256_val
    python -m levelb.clip_score --samples <folder> --data ...     # the sampler's shards, in order

For every generated image and the caption it was asked for (the sampler's rule: the row's
first caption; checked against the prompts the sampler recorded):
    clip_score   100 x cosine similarity of the CLIP image and text embeddings, averaged
    r_at_1 / 5   image -> text retrieval among all prompts of the set: the image's own
                 caption is the nearest / among the five nearest
The same three numbers for the real images of those rows are written next to them (what
real photographs score against their own captions). Output: ``<stem>.clip.metrics.json``.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

from .upstream import require_official_clip

CLIP = "openai/clip-vit-large-patch14"


@torch.no_grad()
def embed_images(model, processor, images: np.ndarray, device, batch: int) -> torch.Tensor:
    out = []
    for s in range(0, len(images), batch):
        px = processor(images=list(images[s : s + batch]), return_tensors="pt")["pixel_values"]
        f = model.get_image_features(pixel_values=px.to(device))
        out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def embed_texts(model, processor, texts: list[str], device, batch: int) -> torch.Tensor:
    out = []
    for s in range(0, len(texts), batch):
        tok = processor(text=texts[s : s + batch], padding=True, truncation=True, max_length=77,
                        return_tensors="pt")  # fmt: skip
        f = model.get_text_features(
            input_ids=tok["input_ids"].to(device), attention_mask=tok["attention_mask"].to(device)
        )
        out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
    return torch.cat(out)


def agreement(img: torch.Tensor, txt: torch.Tensor) -> dict:
    """``img[i]`` and ``txt[i]`` belong together; both unit-norm."""
    sim = img @ txt.T
    own = sim.diagonal()
    rank = (sim > own[:, None]).sum(dim=1)  # captions strictly nearer than the image's own
    return {
        "clip_score": float(100.0 * own.mean()),
        "r_at_1": float((rank == 0).float().mean()),
        "r_at_5": float((rank < 5).float().mean()),
    }


def recorded_prompts(folder: pathlib.Path) -> list[str]:
    """The prompts the sampler wrote, in shard order."""
    files = sorted(folder.glob("shard*of*.json"))
    if not files:
        raise SystemExit(f"{folder}: no shard*.json of the sampler next to the samples")
    prompts: list[str] = []
    for f in files:
        got = json.loads(f.read_text()).get("prompts")
        if not got:
            raise SystemExit(f"{f} records no prompts: not a text-to-image sample set")
        prompts += got
    return prompts


def load_samples(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, pathlib.Path]:
    """(images, rows, where the metrics go) of a merged ``samples_<N>.npz`` or of a sample
    folder (all its shards, in order)."""
    if path.is_file():
        blob = np.load(path)
        return blob["arr_0"], blob["labels"], path.with_name(path.stem + ".clip.metrics.json")
    shards = sorted(path.glob("shard*of*.npz"))
    totals = {int(p.stem.split("of")[1]) for p in shards}
    if len(totals) != 1 or len(shards) != totals.pop():
        raise SystemExit(f"{path}: incomplete or mixed shard sets: {[p.name for p in shards]}")
    parts = [np.load(p) for p in shards]
    images = np.concatenate([p["arr_0"] for p in parts])
    rows = np.concatenate([p["labels"] for p in parts])
    return images, rows, path / f"samples_{len(rows)}.clip.metrics.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--samples", required=True, help="merged samples_<N>.npz of levelb.sample, or its folder"
    )
    ap.add_argument("--data", required=True, help="the caption directory the samples used")
    ap.add_argument("--clip", default=CLIP)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    require_official_clip(args.clip)
    from transformers import CLIPModel, CLIPProcessor

    path, root = pathlib.Path(args.samples), pathlib.Path(args.data)
    images, rows, default_out = load_samples(path)
    rows = rows.astype(np.int64)
    captions = json.loads((root / "captions.json").read_text())
    if rows.min() < 0 or rows.max() >= len(captions) or len(np.unique(rows)) != len(rows):
        raise SystemExit(f"{path}: labels are not distinct rows of {root}")
    prompts = [captions[int(i)][0] for i in rows]
    if prompts != recorded_prompts(path if path.is_dir() else path.parent):
        raise SystemExit(f"{path}: the sampler's recorded prompts are not {root}'s captions")
    crops = np.load(root / "crops_train.npy", mmap_mode="r")
    real = np.stack([crops[int(i)] for i in rows])
    if images.shape[0] != len(rows) or images.dtype != np.uint8:
        raise SystemExit(f"{path}: unexpected images {images.dtype}{images.shape}")

    dev = torch.device(args.device)
    model = CLIPModel.from_pretrained(args.clip).to(dev).eval()
    processor = CLIPProcessor.from_pretrained(args.clip)
    txt = embed_texts(model, processor, prompts, dev, args.batch)
    result = {
        "clip": args.clip,
        "data": str(root),
        "n": len(rows),
        "doc": "clip_score = 100 x mean cosine(image, its caption); r_at_k = the image's own "
        "caption is among its k nearest of the set's prompts",
        **agreement(embed_images(model, processor, images, dev, args.batch), txt),
        "real_images": agreement(embed_images(model, processor, real, dev, args.batch), txt),
    }
    out = pathlib.Path(args.out) if args.out else default_out
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
