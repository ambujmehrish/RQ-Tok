#!/usr/bin/env python3
"""Caption data from WebDataset archives (the BLIP3-o sets): Qwen latents + captions.

    # 1. one part per archive (sharded: run SHARD = 0 .. NSHARDS-1 in parallel)
    python -m levelb.precompute_wds parts --repo BLIP3o/BLIP3o-Pretrain-Long-Caption \
        --tar-list tars.txt --work $W --shard 0 --nshards 3
    # 2. the data directory, parts in list order, at most --rows rows
    python -m levelb.precompute_wds assemble --tar-list tars.txt --work $W --rows 500000 \
        --heldout 2000 --out $LEVELB_ROOT/blip3o_pre500k

An archive holds pairs ``<stem>.jpg`` + ``<stem>.txt`` (image, caption). Each archive is
downloaded (when ``--repo`` is given and it is not in ``$W/tars`` yet), read once, and removed
again; its part (latents, captions, ids) is marked when complete, so a killed job resumes at
the next archive. ``assemble`` moves the parts into one directory in the layout the trainers
read (``latents_train.npy``, ``captions.json``, ``split_seed0.npz``, ``meta.json``), deleting
each part once copied: the latents are never on disk twice. Images are cropped as for
ImageNet and COCO (resize short side 256, centre crop) but **not stored** — training needs
the latents only. A pair whose caption is a prompt of ``--exclude-prompts`` (the GenEval
test file) is dropped and counted. An undecodable image or an empty caption raises.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from .precompute import TOKENS, QwenLatents, _decode_crop
from .upstream import require_official_model

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp")


def norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower().rstrip("."))


def read_tar_list(path: str) -> list[str]:
    lines = [ln.strip() for ln in pathlib.Path(path).read_text().split("\n")]
    names = [ln for ln in lines if ln and not ln.startswith("#")]
    if not names or len(set(names)) != len(names) or any("/" in n for n in names):
        raise SystemExit(f"{path}: need distinct archive file names, one per line")
    return names


def excluded_prompts(path: str | None) -> set[str]:
    if not path:
        return set()
    lines = [ln for ln in pathlib.Path(path).read_text().split("\n") if ln.strip()]
    return {norm_prompt(json.loads(ln)["prompt"]) for ln in lines}


def iter_pairs(tar_path: pathlib.Path):
    """(stem, image bytes, caption) in archive order; every image must have its caption."""
    images: dict[str, bytes] = {}
    texts: dict[str, str] = {}
    with tarfile.open(tar_path, "r|*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            stem, ext = os.path.splitext(member.name)
            ext = ext.lower()
            if ext not in (*IMAGE_EXT, ".txt"):
                continue
            blob = tar.extractfile(member).read()
            if ext == ".txt":
                texts[stem] = " ".join(blob.decode("utf-8").split())
            else:
                if stem in images:
                    raise SystemExit(f"{tar_path.name}: two images named {stem}")
                images[stem] = blob
            if stem in images and stem in texts:
                yield stem, images.pop(stem), texts.pop(stem)
    if images or texts:
        left = sorted([*images, *texts])[:3]
        raise SystemExit(f"{tar_path.name}: unpaired members, e.g. {left}")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fetch(repo: str, name: str, tars: pathlib.Path) -> pathlib.Path:
    from huggingface_hub import hf_hub_download

    return pathlib.Path(hf_hub_download(repo, name, repo_type="dataset", local_dir=str(tars)))


def encode_archive(path: pathlib.Path, extract, pool, args, drop: set[str]):
    """(ids, captions, latents as uint16 bits, pairs dropped) of one archive, in its order."""
    name = path.name
    ids: list[str] = []
    caps: list[str] = []
    lats: list[np.ndarray] = []
    batch: list[tuple[str, bytes, str]] = []
    dropped = 0

    def flush() -> None:
        blobs = [b[1] for b in batch]
        crops = np.stack(list(pool.map(_decode_crop, blobs, chunksize=16)))
        for s in range(0, len(batch), args.batch):
            z = extract(crops[s : s + args.batch])
            lats.append(z.view(torch.int16).numpy().view(np.uint16))  # exact bf16 bits
        ids.extend(b[0] for b in batch)
        caps.extend(b[2] for b in batch)
        batch.clear()

    for stem, blob, caption in iter_pairs(path):
        if not caption:
            raise SystemExit(f"{name}: empty caption for {stem}")
        if norm_prompt(caption) in drop:
            dropped += 1
            continue
        batch.append((stem, blob, caption))
        if len(batch) == args.chunk:
            flush()
    if batch:
        flush()
    if not ids:
        raise SystemExit(f"{name}: no image-caption pair")
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{name}: repeated image names")
    return ids, caps, np.concatenate(lats), dropped


@torch.no_grad()
def make_parts(args) -> None:
    require_official_model(args.vlm)
    names = read_tar_list(args.tar_list)
    work = pathlib.Path(args.work)
    tars, parts = work / "tars", work / "parts"
    tars.mkdir(parents=True, exist_ok=True)
    parts.mkdir(parents=True, exist_ok=True)
    drop = excluded_prompts(args.exclude_prompts)
    mine = [n for i, n in enumerate(names) if i % args.nshards == args.shard]
    todo = [n for n in mine if not (parts / f"{n}.json").exists()]
    print(f"shard {args.shard}/{args.nshards}: {len(mine)} archives, {len(todo)} to do", flush=True)
    if not todo:
        return
    extract = QwenLatents(args.vlm, torch.device(args.device))
    with ProcessPoolExecutor(args.workers) as pool:
        for name in todo:
            t0 = time.time()
            path = tars / name
            fetched = not path.exists()
            if fetched:
                if not args.repo:
                    raise SystemExit(f"{path} missing and no --repo to fetch it from")
                path = fetch(args.repo, name, tars)
            ids, caps, lats, dropped = encode_archive(path, extract, pool, args, drop)
            tmp = parts / f"{name}.lat.tmp.npy"
            np.save(tmp, lats)
            tmp.replace(parts / f"{name}.lat.npy")
            record = {
                "tar": name,
                "rows": len(ids),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "dropped_excluded_prompts": dropped,
                "latent_width": extract.width,
                "ids": ids,
                "captions": caps,
            }
            (parts / f"{name}.json").write_text(json.dumps(record))  # written last: the marker
            if fetched or args.remove_tars:
                path.unlink()
            rate = len(ids) / max(1e-9, time.time() - t0)
            print(f"  {name}: {len(ids)} pairs, {dropped} dropped, {rate:.1f} rows/s", flush=True)


def assemble(args) -> None:
    names = read_tar_list(args.tar_list)
    parts, out = pathlib.Path(args.work) / "parts", pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "assemble_state.json"
    if (out / "meta.json").exists():
        print(f"{out} is complete")
        return
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["tars"] != names or state["rows"] != args.rows:
            raise SystemExit(f"{out}: an assembly with other settings was started here")
    else:
        records = []
        for n in names:
            f = parts / f"{n}.json"
            if not f.exists():
                raise SystemExit(f"{f} missing: that archive's part is not finished")
            r = json.loads(f.read_text())
            records.append({k: r[k] for k in r if k not in ("ids", "captions")})
        widths = {r["latent_width"] for r in records}
        if len(widths) != 1:
            raise SystemExit(f"parts have different latent widths {widths}")
        have = sum(r["rows"] for r in records)
        total = have if args.rows is None else args.rows
        if total > have:
            raise SystemExit(f"--rows {args.rows}: the listed archives hold {have} pairs")
        state = {"tars": names, "rows": args.rows, "total": total, "width": widths.pop(),
                 "records": records, "done": 0, "cursor": 0, "ids": [], "captions": []}  # fmt: skip
    total, width = state["total"], state["width"]
    lat_path = out / "latents_train.npy"
    shape = (total, TOKENS, width)
    if lat_path.exists():
        lat = np.load(lat_path, mmap_mode="r+")
        if lat.shape != shape or lat.dtype != np.uint16:
            raise SystemExit(f"{lat_path} has {lat.dtype}{lat.shape}, expected uint16{shape}")
    else:
        lat = np.lib.format.open_memmap(lat_path, mode="w+", dtype=np.uint16, shape=shape)
    for k in range(state["done"], len(names)):
        name, cur = names[k], state["cursor"]
        take = min(state["records"][k]["rows"], total - cur)
        if take > 0:
            rec = json.loads((parts / f"{name}.json").read_text())
            part = np.load(parts / f"{name}.lat.npy", mmap_mode="r")
            if part.shape != (rec["rows"], TOKENS, width):
                raise SystemExit(f"{name}: part shape {part.shape} does not match its record")
            lat[cur : cur + take] = part[:take]
            lat.flush()
            state["ids"] += [f"{name}/{i}" for i in rec["ids"][:take]]
            state["captions"] += rec["captions"][:take]
            del part
        state["records"][k]["rows_used"] = max(take, 0)
        state["cursor"], state["done"] = cur + max(take, 0), k + 1
        tmp = out / "assemble_state.tmp.json"
        tmp.write_text(json.dumps(state))
        tmp.replace(state_path)  # the copy is recorded before the part is removed
        (parts / f"{name}.lat.npy").unlink(missing_ok=True)
        print(f"  {name}: rows {cur}-{state['cursor']} of {total}", flush=True)
    if state["cursor"] != total or len(state["captions"]) != total:
        raise SystemExit(f"assembled {state['cursor']} rows, expected {total}")
    if not 0 < args.heldout < total:
        raise SystemExit(f"--heldout {args.heldout} out of range for {total} rows")
    perm = np.random.default_rng(0).permutation(total)
    np.savez(out / "split_seed0.npz", train=np.sort(perm[args.heldout :]),
             heldout=np.sort(perm[: args.heldout]), seed=0)  # fmt: skip
    (out / "captions.json").write_text(json.dumps([[c] for c in state["captions"]]))
    (out / "image_ids.json").write_text(json.dumps(state["ids"]))
    (out / "meta.json").write_text(
        json.dumps(
            {
                "rows": total,
                "vlm": args.vlm,
                "latent_width": width,
                "latent_tokens": TOKENS,
                "latent_dtype": "bfloat16 stored as uint16 bits",
                "dataset": args.dataset,
                "prompts": "captions",
                "captions": total,
                "crops": "not stored (training reads the latents only)",
                "crop": "resize short side 256 (bilinear) + centre crop 256",
                "qwen_view": "same crop resized to 224 (bicubic) -> Qwen image processor",
                "archives": state["records"],
                "dropped_excluded_prompts": sum(
                    r["dropped_excluded_prompts"] for r in state["records"]
                ),
            },
            indent=1,
        )
    )
    state_path.unlink()
    for name in names:
        (parts / f"{name}.json").unlink(missing_ok=True)
    print(f"done: {total} rows from {len(names)} archives -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parts")
    p.add_argument("--repo", default=None, help="Hub dataset to fetch missing archives from")
    p.add_argument("--exclude-prompts", default=None, help="GenEval evaluation_metadata.jsonl")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--remove-tars", action="store_true", help="remove local archives too")
    p.add_argument("--device", default="cuda")
    a = sub.add_parser("assemble")
    a.add_argument("--out", required=True)
    a.add_argument("--rows", type=int, default=None, help="default: every pair of the archives")
    a.add_argument("--heldout", type=int, default=2000)
    a.add_argument("--dataset", required=True, help="name recorded in meta.json")
    for q in (p, a):
        q.add_argument("--tar-list", required=True, help="archive names, one per line, in order")
        q.add_argument("--work", required=True, help="holds tars/ and parts/")
        q.add_argument("--vlm", default="Qwen/Qwen2.5-VL-3B-Instruct")
    args = ap.parse_args()
    if args.cmd == "parts":
        if not 0 <= args.shard < args.nshards:
            raise SystemExit("--shard must be in [0, --nshards)")
        make_parts(args)
    else:
        assemble(args)


if __name__ == "__main__":
    main()
