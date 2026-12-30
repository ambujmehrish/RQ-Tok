#!/usr/bin/env python3
"""The standard zero-shot text-to-image test sets, as prompt directories for levelb.sample.

Bifrost-1 (Table 3) reports COCO-30k FID, MJHQ-30K FID, GenEval and DPG-Bench. GenEval is
levelb.geneval_io; this module makes the other three.

    python -m levelb.t2i_evalsets coco30k --zip val2014.zip --captions captions_val2014.json \
        --out $LEVELB_ROOT/coco30k
        30,000 images of COCO val2014 drawn at random (seed 0), one of each image's captions
        (same generator): prompt directory + ref_30000.npz, those images at 256 px
    python -m levelb.t2i_evalsets mjhq --zip mjhq30k_imgs.zip --meta meta_data.json \
        --out $LEVELB_ROOT/mjhq30k
        the benchmark's 30,000 prompts in sorted-id order + ref_30000.npz, its images at 256 px
    python -m levelb.t2i_evalsets dpg-prompts --prompts <ELLA>/dpg_bench/prompts --out <dir>
        1,065 prompts x 4 rows (row r asks for prompt r // 4, prompt files in sorted order)
    python -m levelb.t2i_evalsets dpg-export --samples <sample folder> --prompts <dir> --out <dir>
        one 2x2 grid <prompt file>.png per prompt, the layout ELLA's scorer cuts into tiles
    python -m levelb.t2i_evalsets dpg-summarize --results <results.txt> --out <metrics.json>

Reference images are cropped like every training image (resize short side to 256, centre
crop). The dpg-* commands import numpy and PIL only and use nothing newer than Python 3.9,
so they run in the scorer's own environment (scripts/bench/dpg_setup.sbatch).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import zipfile

import numpy as np
from PIL import Image

N_30K = 30_000
COCO_VAL2014 = 40_504
DPG_PROMPTS = 1_065
PER_PROMPT = 4


def _write_prompt_dir(root: pathlib.Path, captions: list[str], width: int, **meta) -> None:
    if any(not c.strip() for c in captions):
        raise SystemExit("an empty prompt")
    (root / "captions.json").write_text(json.dumps([[c] for c in captions]))
    record = {"rows": len(captions), "latent_width": int(width), "prompts": "captions", **meta}
    (root / "meta.json").write_text(json.dumps(record, indent=2))


_ZIPS: dict[str, zipfile.ZipFile] = {}  # per worker process: an archive is opened once


def _crop_member(job: tuple[str, str]) -> np.ndarray:
    from .precompute import _decode_crop

    if job[0] not in _ZIPS:
        _ZIPS[job[0]] = zipfile.ZipFile(job[0])
    return _decode_crop(_ZIPS[job[0]].read(job[1]))


def _reference(zip_path: str, members: list[str], out: pathlib.Path, workers: int) -> None:
    """The members' crops, in order, as an ADM-format reference (``arr_0`` uint8 NHWC)."""
    from concurrent.futures import ProcessPoolExecutor

    arr = np.empty((len(members), 256, 256, 3), np.uint8)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(zip_path, m) for m in members]
        for i, crop in enumerate(pool.map(_crop_member, jobs, chunksize=32)):
            arr[i] = crop
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, arr_0=arr)
    tmp.replace(out)


def coco30k_rows(annotations: dict, n: int, seed: int = 0) -> list[tuple[int, str, str]]:
    """(image id, file name, caption) of the ``n`` drawn images, in image-id order."""
    images = sorted(annotations["images"], key=lambda im: im["id"])
    caps: dict[int, list[tuple[int, str]]] = {}
    for a in annotations["annotations"]:
        caps.setdefault(a["image_id"], []).append((a["id"], " ".join(a["caption"].split())))
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(images), size=n, replace=False))
    rows = []
    for i in pick:
        im = images[int(i)]
        own = sorted(caps[im["id"]])
        rows.append((im["id"], im["file_name"], own[int(rng.integers(len(own)))][1]))
    return rows


def build_coco30k(args) -> None:
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ann = json.loads(pathlib.Path(args.captions).read_text())
    if len(ann["images"]) != args.expect_images:
        raise SystemExit(f"{args.captions}: {len(ann['images'])} images, expected val2014")
    rows = coco30k_rows(ann, args.n)
    with zipfile.ZipFile(args.zip) as z:
        have = {pathlib.PurePosixPath(m).name: m for m in z.namelist() if m.endswith(".jpg")}
    missing = [r[1] for r in rows if r[1] not in have]
    if missing:
        raise SystemExit(f"{args.zip}: {len(missing)} images missing, e.g. {missing[:3]}")
    _reference(args.zip, [have[r[1]] for r in rows], out / f"ref_{args.n}.npz", args.workers)
    np.save(out / "image_ids.npy", np.array([r[0] for r in rows], np.int64))
    _write_prompt_dir(
        out,
        [r[2] for r in rows],
        args.latent_width,
        dataset="coco-val2014-30k",
        doc=f"{args.n} of the {len(ann['images'])} COCO val2014 images (seed 0), one caption "
        "each; test only, never trained on",
    )
    print(f"{len(rows)} prompts + reference -> {out}")


def build_mjhq(args) -> None:
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(pathlib.Path(args.meta).read_text())
    ids = sorted(meta)
    if len(ids) != args.expect:
        raise SystemExit(f"{args.meta}: {len(ids)} prompts, expected {args.expect}")
    with zipfile.ZipFile(args.zip) as z:
        have = {m for m in z.namelist() if m.endswith(".jpg")}
    members = [f"{meta[i]['category']}/{i}.jpg" for i in ids]
    missing = [m for m in members if m not in have]
    if missing or len(have) != len(ids):
        raise SystemExit(f"{args.zip}: {len(have)} images, {len(missing)} of the prompts' missing")
    _reference(args.zip, members, out / f"ref_{len(ids)}.npz", args.workers)
    (out / "image_ids.json").write_text(json.dumps(ids))
    _write_prompt_dir(
        out,
        [" ".join(meta[i]["prompt"].split()) for i in ids],
        args.latent_width,
        dataset="mjhq-30k",
        categories=[meta[i]["category"] for i in ids],
        doc="MJHQ-30K (playgroundai): every prompt once, sorted by image id; test only",
    )
    print(f"{len(ids)} prompts + reference -> {out}")


def build_dpg_prompts(args) -> None:
    files = sorted(pathlib.Path(args.prompts).glob("*.txt"))
    if len(files) != args.expect:
        raise SystemExit(f"{args.prompts}: {len(files)} prompt files, expected {args.expect}")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    texts = [" ".join(f.read_text(encoding="utf-8").split()) for f in files]
    (out / "dpg_files.json").write_text(json.dumps([f.stem for f in files]))
    _write_prompt_dir(
        out,
        [t for t in texts for _ in range(PER_PROMPT)],
        args.latent_width,
        dataset="dpg-bench",
        per_prompt=PER_PROMPT,
        doc="prompts only: row r asks for DPG-Bench prompt r // 4 (files in sorted order)",
    )
    print(f"{len(files)} prompts x {PER_PROMPT} -> {out}")


def dpg_export(args) -> None:
    from .geneval_io import _load_samples

    root, dst = pathlib.Path(args.prompts), pathlib.Path(args.out)
    stems = json.loads((root / "dpg_files.json").read_text())
    captions = json.loads((root / "captions.json").read_text())
    images, rows, recorded = _load_samples(pathlib.Path(args.samples))
    n = len(stems) * PER_PROMPT
    if images.shape[0] != n or images.dtype != np.uint8 or images.ndim != 4:
        raise SystemExit(f"{args.samples}: images {images.dtype}{images.shape}, expected {n}")
    if sorted(rows.tolist()) != list(range(n)):
        raise SystemExit(f"{args.samples}: the rows are not each of 0..{n - 1} exactly once")
    if recorded != [captions[int(r)][0] for r in rows]:
        raise SystemExit(f"{args.samples}: recorded prompts differ from {root}'s prompts")
    if dst.exists():
        raise SystemExit(f"{dst} exists: remove it first")
    dst.mkdir(parents=True)
    h, w = images.shape[1:3]
    where = {int(r): k for k, r in enumerate(rows.tolist())}
    for idx, stem in enumerate(stems):
        grid = np.empty((2 * h, 2 * w, 3), np.uint8)
        for k in range(PER_PROMPT):  # tiles in ELLA's order: left to right, top to bottom
            y, x = divmod(k, 2)
            grid[y * h : (y + 1) * h, x * w : (x + 1) * w] = images[where[idx * PER_PROMPT + k]]
        Image.fromarray(grid).save(dst / f"{stem}.png")
    print(f"{len(stems)} grids of 2x2 {w}-px tiles -> {dst}")


def dpg_summarize(args) -> None:
    text = pathlib.Path(args.results).read_text()
    scores = re.findall(r"^DPG-Bench score: ([0-9.]+)", text, flags=re.M)
    scored = len(re.findall(r"\.png, ", text))
    if not scores:
        raise SystemExit(f"{args.results}: no DPG-Bench score")
    if scored not in (DPG_PROMPTS, DPG_PROMPTS - 1):  # ELLA's own skipped prompt: see dpg_score
        raise SystemExit(f"{args.results}: {scored} grids scored")
    result = {
        "dpg_bench": float(scores[-1]),
        "grids_scored": scored,
        "tile_px": int(args.tile),
        "doc": "DPG-Bench (ELLA's scorer, mPLUG-large judge), four images per prompt",
    }
    pathlib.Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("coco30k")
    c.add_argument("--zip", required=True, help="val2014.zip (official)")
    c.add_argument("--captions", required=True, help="captions_val2014.json")
    c.add_argument("--n", type=int, default=N_30K)
    c.add_argument("--expect-images", type=int, default=COCO_VAL2014)
    m = sub.add_parser("mjhq")
    m.add_argument("--zip", required=True, help="mjhq30k_imgs.zip")
    m.add_argument("--meta", required=True, help="meta_data.json")
    m.add_argument("--expect", type=int, default=N_30K)
    d = sub.add_parser("dpg-prompts")
    d.add_argument("--prompts", required=True, help="ELLA's dpg_bench/prompts")
    d.add_argument("--expect", type=int, default=DPG_PROMPTS)
    for q in (c, m, d):
        q.add_argument("--out", required=True)
        q.add_argument("--latent-width", type=int, default=2048)
    for q in (c, m):
        q.add_argument("--workers", type=int, default=8)
    e = sub.add_parser("dpg-export")
    e.add_argument("--samples", required=True)
    e.add_argument("--prompts", required=True)
    e.add_argument("--out", required=True)
    s = sub.add_parser("dpg-summarize")
    s.add_argument("--results", required=True)
    s.add_argument("--tile", type=int, required=True)
    s.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    {
        "coco30k": build_coco30k,
        "mjhq": build_mjhq,
        "dpg-prompts": build_dpg_prompts,
        "dpg-export": dpg_export,
        "dpg-summarize": dpg_summarize,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
