#!/usr/bin/env python3
"""Check that a Level-B data directory holds the real dataset, against its sources.

    # the full ImageNet directory, against the downloaded dataset
    python -m levelb.verify_data --data $R/imagenet256 --imagenet $IMAGENET_ROOT/hf \
        --out results/levelb/verify_data_imagenet256.json
    # a cross-family directory, against the directory it was cut from
    python -m levelb.verify_data --data $R/imagenet256_in100_smolvlm_500m --src $R/imagenet256 \
        --out results/levelb/verify_data_in100_smolvlm_500m.json

Nothing is taken on trust from the directory itself: every array is compared with what its
source gives when the stored recipe is run again.

Full directory (``--imagenet``):
- class names   = the names parsed from the dataset's own ``classes.py``;
- labels        = the label column of every parquet shard, all rows;
- crops         = the dataset's images decoded and cropped again, for sampled rows of
                  sampled shards (exact);
- latents       = the frozen backbone run again on those stored crops;
- the crops are natural images (neighbouring pixels correlate; noise does not);
- every split file is a disjoint, in-range split; a class subset holds exactly its classes.

Cross-family directory (``--src``): rows, labels, class names, text embeddings and sampled
crops are those of the source directory; the split is the source's, renumbered; the latents
are the named backbone's, run again on the stored crops.

``--flux``: also recompute the FLUX text embeddings of a few class prompts.

Exit status 1 and ``"ok": false`` in the report if any check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import numpy as np
import torch
import torch.nn.functional as F

from . import imagenet as inet
from .flux_text import from_bits
from .precompute import QwenLatents, _decode_crop, _shards, read_latents
from .provenance import STAMP, fingerprint, stamp
from .upstream import require_official_model

MIN_NEIGHBOUR_CORR = 0.5  # natural images: ~0.9; i.i.d. noise: ~0
MIN_LATENT_COSINE = 0.999  # a frozen tower on the same crop (batch composition: bf16 rounding)
MIN_TEXT_COSINE = 0.999
TRAIN_PER_CLASS = (732, 1300)  # ImageNet-1k train


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def add(self, name: str, ok: bool, **detail) -> None:
        self.checks.append({"check": name, "ok": bool(ok), **detail})
        print(f"  [{'ok' if ok else 'FAIL'}] {name}: {json.dumps(detail, default=str)}", flush=True)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(c["ok"] for c in self.checks)


def neighbour_corr(crops: np.ndarray) -> np.ndarray:
    """Correlation of horizontally adjacent grey values, per image [B]."""
    g = crops.astype(np.float64).mean(-1)
    a, b = g[:, :, :-1].reshape(len(g), -1), g[:, :, 1:].reshape(len(g), -1)
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return np.where(den > 0, (a * b).sum(1) / np.maximum(den, 1e-12), 0.0)


def _sha(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _arrays(root: pathlib.Path, rep: Report) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    meta = json.loads((root / "meta.json").read_text())
    crops = np.load(root / "crops_train.npy", mmap_mode="r")
    lats = np.load(root / "latents_train.npy", mmap_mode="r")
    labels = np.load(root / "labels_train.npy", mmap_mode="r")
    n, width = int(meta["rows"]), int(meta["latent_width"])
    rep.add(
        "arrays",
        crops.shape == (n, inet.VAE_RES, inet.VAE_RES, 3)
        and crops.dtype == np.uint8
        and lats.shape == (n, 64, width)
        and lats.dtype == np.uint16
        and labels.shape == (n,),
        rows=n,
        crops=list(crops.shape),
        latents=list(lats.shape),
        labels=list(labels.shape),
    )
    return meta, crops, lats, labels


def check_images(crops: np.ndarray, rep: Report) -> None:
    corr = neighbour_corr(np.asarray(crops))
    distinct = len({c.tobytes() for c in crops})
    rep.add(
        "crops are natural images",
        float(corr.min()) >= MIN_NEIGHBOUR_CORR and distinct == len(crops),
        neighbour_corr_min=round(float(corr.min()), 4),
        neighbour_corr_mean=round(float(corr.mean()), 4),
        threshold=MIN_NEIGHBOUR_CORR,
        distinct=distinct,
        of=len(crops),
    )


def check_latents(extract, crops: np.ndarray, stored_bits: np.ndarray, batch: int, rep: Report):
    """The backbone run again on the stored crops against the stored latents."""
    stored = read_latents(np.asarray(stored_bits)).float()
    new = torch.cat(
        [
            extract(np.asarray(crops[s : s + batch])).float().cpu()
            for s in range(0, len(crops), batch)
        ]
    )
    cos = F.cosine_similarity(new.flatten(1), stored.flatten(1))
    rel = (new - stored).flatten(1).norm(dim=1) / stored.flatten(1).norm(dim=1)
    exact = int((new.to(torch.bfloat16) == stored.to(torch.bfloat16)).flatten(1).all(1).sum())
    rep.add(
        "latents = backbone(stored crops)",
        bool(torch.isfinite(stored).all()) and float(cos.min()) >= MIN_LATENT_COSINE,
        images=len(crops),
        cosine_min=round(float(cos.min()), 6),
        relative_error_max=round(float(rel.max()), 5),
        bit_identical_images=exact,
        threshold=MIN_LATENT_COSINE,
        stored_rms=round(float(stored.pow(2).mean().sqrt()), 4),
    )


def check_splits(root: pathlib.Path, labels: np.ndarray, rep: Report) -> None:
    n = len(labels)
    for path in sorted(root.glob("split_*.npz")):
        s = np.load(path)
        tr, ho = np.asarray(s["train"]), np.asarray(s["heldout"])
        both = np.concatenate([tr, ho])
        ok = len(np.unique(both)) == len(both) and both.min() >= 0 and both.max() < n
        detail = {"train": len(tr), "heldout": len(ho)}
        if "classes" in s.files:
            cls = np.asarray(s["classes"], dtype=np.int64)
            lab = np.asarray(labels)
            member = np.isin(lab, cls)
            # the subset is exactly the rows of its classes: none missing, none foreign
            ok = ok and bool(member[both].all()) and int(member.sum()) == len(both)
            detail.update(classes=len(cls), rows_of_those_classes=int(member.sum()))
        rep.add(f"split {path.name}", ok, **detail)


def check_text(root: pathlib.Path, names: list[str], flux: str, device: str, rep: Report) -> None:
    from .flux_text import encode

    t5 = from_bits(np.load(root / "flux_t5.npy", mmap_mode="r"))
    pooled = from_bits(np.load(root / "flux_pooled.npy", mmap_mode="r"))
    pick = sorted({0, 1, len(names) // 2, len(names) - 2, len(names) - 1})
    new_t5, new_pooled = encode(flux, [names[i] for i in pick], device=device, batch=len(pick))
    c1 = F.cosine_similarity(new_t5.float().flatten(1), t5[pick].float().flatten(1))
    c2 = F.cosine_similarity(new_pooled.float().flatten(1), pooled[pick].float().flatten(1))
    rep.add(
        "text embeddings = FLUX encoders(class names)",
        len(t5) == len(names)
        and float(c1.min()) >= MIN_TEXT_COSINE
        and float(c2.min()) >= MIN_TEXT_COSINE,
        classes=pick,
        t5_cosine_min=round(float(c1.min()), 6),
        pooled_cosine_min=round(float(c2.min()), 6),
    )


def verify_full(args, rep: Report) -> None:
    import pyarrow.parquet as pq

    root = pathlib.Path(args.data)
    meta, crops, lats, labels = _arrays(root, rep)
    n = int(meta["rows"])
    rep.add("row count", n == args.expect_total, rows=n, expected=args.expect_total)

    names = json.loads((root / "class_names.json").read_text())
    want = inet.class_names(pathlib.Path(args.imagenet) / "classes.py")
    rep.add(
        "class names = the dataset's classes.py",
        names == want,
        count=len(names),
        first=names[:3],
        last=names[-1:],
        sha256=hashlib.sha256(json.dumps(names).encode()).hexdigest(),
    )

    files = _shards(args.imagenet)
    counts = [pq.ParquetFile(f).metadata.num_rows for f in files]
    offsets = np.concatenate([[0], np.cumsum(counts)])
    src_labels = np.concatenate(
        [np.asarray(pq.read_table(f, columns=["label"]).column("label").to_pylist()) for f in files]
    )
    lab = np.asarray(labels).astype(np.int64)
    hist = np.bincount(lab, minlength=inet.NUM_CLASSES)
    full = args.expect_total == inet.NUM_TRAIN
    rep.add(
        "labels = the dataset's label column (all rows)",
        len(src_labels) == n
        and bool(np.array_equal(lab, src_labels))
        and (
            not full
            or (int(hist.min()) >= TRAIN_PER_CLASS[0] and int(hist.max()) <= TRAIN_PER_CLASS[1])
        ),
        shards=len(files),
        rows=int(len(src_labels)),
        mismatches=int((lab != src_labels).sum()) if len(src_labels) == n else None,
        classes_present=int((hist > 0).sum()),
        per_class_min=int(hist.min()),
        per_class_max=int(hist.max()),
    )

    rng = np.random.default_rng(args.seed)
    shards = np.sort(rng.choice(len(files), size=min(args.shards, len(files)), replace=False))
    per = max(1, args.n // len(shards))
    rows, diffs = [], []
    for k in shards:
        a, b = int(offsets[k]), int(offsets[k + 1])
        local = np.sort(rng.choice(b - a, size=min(per, b - a), replace=False))
        blobs = pq.read_table(files[k], columns=["image"]).column("image").to_pylist()
        for j in local:
            again = _decode_crop(blobs[int(j)]["bytes"])
            diffs.append(float(np.abs(again.astype(np.int16) - crops[a + int(j)]).mean()))
            rows.append(a + int(j))
    rows = np.asarray(rows)
    rep.add(
        "crops = the dataset's images, decoded and cropped again",
        max(diffs) == 0.0,
        images=len(rows),
        shards=[int(k) for k in shards],
        bit_identical=int(sum(d == 0.0 for d in diffs)),
        mean_abs_diff_max=round(max(diffs), 4),
    )
    sample = np.asarray(crops[rows])
    check_images(sample, rep)
    rep.add("backbone recorded", bool(meta.get("vlm")), vlm=meta.get("vlm"))
    require_official_model(meta["vlm"])
    extract = QwenLatents(meta["vlm"], torch.device(args.device))
    check_latents(extract, sample, lats[rows], args.batch, rep)
    del extract
    check_splits(root, lab, rep)
    prov = root / "imagenet_provenance.json"
    rep.add("download provenance file present", prov.is_file(), path=str(prov))
    if args.flux:
        check_text(root, names, args.flux, args.device, rep)


def verify_subset(args, rep: Report) -> None:
    from .precompute_backbone import build_extractor

    root, src = pathlib.Path(args.data), pathlib.Path(args.src)
    meta, crops, lats, labels = _arrays(root, rep)
    n = int(meta["rows"])
    rows = np.load(root / "rows.npy")
    src_meta = json.loads((src / "meta.json").read_text())
    rep.add(
        "rows are rows of the source directory",
        len(rows) == n
        and bool(np.all(np.diff(rows) > 0))
        and int(rows.max()) < int(src_meta["rows"])
        and pathlib.Path(meta["source"]).name == src.name,
        rows=n,
        source=meta.get("source"),
        source_rows=int(src_meta["rows"]),
    )
    src_labels = np.load(src / "labels_train.npy", mmap_mode="r")
    lab = np.asarray(labels).astype(np.int64)
    rep.add(
        "labels = source labels (all rows)",
        bool(np.array_equal(lab, np.asarray(src_labels[rows]).astype(np.int64))),
        classes_present=int(len(np.unique(lab))),
    )
    same = {
        f: _sha(root / f) == _sha(src / f)
        for f in ("class_names.json", "flux_t5.npy", "flux_pooled.npy")
    }
    rep.add("class names and text embeddings = the source's files", all(same.values()), **same)

    split = meta["split"]
    mine, theirs = np.load(root / split), np.load(src / split)
    rep.add(
        f"{split} = the source split, renumbered",
        all(np.array_equal(rows[mine[k]], theirs[k]) for k in ("train", "heldout"))
        and np.array_equal(mine["classes"], theirs["classes"]),
        train=int(len(mine["train"])),
        heldout=int(len(mine["heldout"])),
        classes=int(len(mine["classes"])),
    )

    rng = np.random.default_rng(args.seed)
    pick = np.sort(rng.choice(n, size=min(args.n, n), replace=False))
    src_crops = np.load(src / "crops_train.npy", mmap_mode="r")
    sample = np.asarray(crops[pick])
    diffs = [
        float(np.abs(sample[i].astype(np.int16) - src_crops[int(rows[j])]).mean())
        for i, j in enumerate(pick)
    ]
    rep.add(
        "crops = source crops",
        max(diffs) == 0.0,
        images=len(pick),
        bit_identical=int(sum(d == 0.0 for d in diffs)),
    )
    check_images(sample, rep)
    rep.add("backbone recorded", bool(meta.get("backbone")), backbone=meta.get("backbone"))
    require_official_model(meta["backbone"])
    extract = build_extractor(meta["backbone"], torch.device(args.device))
    check_latents(extract, sample, lats[pick], args.batch, rep)
    check_splits(root, lab, rep)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--imagenet", help="the downloaded dataset (data/train-*.parquet, classes.py)")
    src.add_argument("--src", help="the full data directory a cross-family directory was cut from")
    ap.add_argument("--out", required=True, help="JSON report")
    ap.add_argument("--n", type=int, default=256, help="sampled images")
    ap.add_argument("--shards", type=int, default=8, help="full directory: parquet shards read")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expect-total", type=int, default=inet.NUM_TRAIN)
    ap.add_argument("--flux", default=None, help="also recompute a few FLUX text embeddings")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    rep = Report()
    print(f"verifying {args.data}", flush=True)
    (verify_full if args.imagenet else verify_subset)(args, rep)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"ok": rep.ok, "args": vars(args), "checks": rep.checks}
    if rep.ok:  # the stamp the experiment entry points require (levelb.provenance)
        report["stamp"] = str(stamp(args.data, report))
        report["fingerprint"] = fingerprint(args.data)
    else:  # a directory that fails loses any earlier stamp
        (pathlib.Path(args.data) / STAMP).unlink(missing_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print(f"{'ALL CHECKS PASSED' if rep.ok else 'VERIFICATION FAILED'} -> {out}", flush=True)
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
