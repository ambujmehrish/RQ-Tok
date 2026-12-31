#!/usr/bin/env python3
"""GenEval for the text-to-image arms: prompts in, images out in the evaluator's layout.

Bifrost-1 reports prompt following on GenEval (its Table 3); the official evaluator
(github.com/djghosh13/geneval, pinned and calibrated: scripts/bench/geneval_*.sbatch) scores
a folder ``<idx>/metadata.jsonl`` + ``<idx>/samples/<n>.png`` with four images per prompt.

    python -m levelb.geneval_io prompts --metadata <evaluation_metadata.jsonl> --out <dir>
        a prompt directory for levelb.sample (text-to-image mode): row r asks for prompt
        r // 4, so --n 2212 gives every prompt four images
    python -m levelb.geneval_io export --samples <sample folder> --prompts <dir> --out <dir>
        the sampler's images in the evaluator's layout (every prompt exactly four images,
        checked against the prompts the sampler recorded)
    python -m levelb.geneval_io summarize --results <results.jsonl> --summary <summary.txt> \
        --out <metrics.json>
        the evaluator's per-task and overall scores as one metrics file

Only numpy and PIL are imported and nothing newer than Python 3.9 is used, so it runs in
the evaluator's own environment (python 3.9, scripts/bench/geneval_setup.sbatch).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

import numpy as np
from PIL import Image

PER_PROMPT = 4
N_PROMPTS = 553  # GenEval's evaluation_metadata.jsonl


def read_metadata(path: str | pathlib.Path) -> list[dict]:
    lines = [ln for ln in pathlib.Path(path).read_text(encoding="utf-8").split("\n") if ln.strip()]
    meta = [json.loads(ln) for ln in lines]
    if any(not isinstance(m.get("prompt"), str) or not m["prompt"].strip() for m in meta):
        raise SystemExit(f"{path}: every line needs a prompt")
    return meta


def build_prompts(
    metadata: str,
    out: str,
    latent_width: int,
    expect: int = N_PROMPTS,
    disjoint_from: str | None = None,
) -> None:
    """``disjoint_from``: another metadata file (the official test prompts) that a validation
    prompt set must share no prompt with."""
    meta = read_metadata(metadata)
    if len(meta) != expect:
        raise SystemExit(f"{metadata}: {len(meta)} prompts, expected {expect}")
    if disjoint_from is not None:
        other = {m["prompt"].strip().lower() for m in read_metadata(disjoint_from)}
        shared = [m["prompt"] for m in meta if m["prompt"].strip().lower() in other]
        if shared:
            raise SystemExit(
                f"{metadata}: {len(shared)} prompts are also in {disjoint_from}: {shared[:3]}"
            )
    root = pathlib.Path(out)
    root.mkdir(parents=True, exist_ok=True)
    captions = [[m["prompt"]] for m in meta for _ in range(PER_PROMPT)]
    (root / "captions.json").write_text(json.dumps(captions))
    (root / "geneval_metadata.json").write_text(json.dumps(meta))
    (root / "meta.json").write_text(
        json.dumps(
            {
                "rows": len(captions),
                "latent_width": int(latent_width),
                "prompts": "captions",
                "dataset": "geneval",
                "per_prompt": PER_PROMPT,
                "doc": "prompts only (no images): row r asks for GenEval prompt r // 4",
            },
            indent=2,
        )
    )
    print(f"{len(meta)} prompts x {PER_PROMPT} -> {root}")


def _load_samples(folder: pathlib.Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(images, rows, recorded prompts) of a sample folder: its merged file if there is one,
    else all its shards in order; the prompts from the shard metadata, in the same order."""
    metas = sorted(folder.glob("shard*of*.json"))
    if not metas:
        raise SystemExit(f"{folder}: no shard*.json of the sampler")
    prompts: list[str] = []
    for f in metas:
        got = json.loads(f.read_text()).get("prompts")
        if not got:
            raise SystemExit(f"{f} records no prompts: not a text-to-image sample set")
        prompts += got
    merged = [p for p in sorted(folder.glob("samples_*.npz")) if "partial" not in p.name]
    if len(merged) == 1:
        blob = np.load(merged[0])
        return blob["arr_0"], blob["labels"].astype(np.int64), prompts
    shards = sorted(folder.glob("shard*of*.npz"))
    if len(shards) != len(metas):
        raise SystemExit(f"{folder}: {len(shards)} shard files for {len(metas)} shard records")
    parts = [np.load(p) for p in shards]
    images = np.concatenate([p["arr_0"] for p in parts])
    rows = np.concatenate([p["labels"] for p in parts]).astype(np.int64)
    return images, rows, prompts


def export(samples: str, prompts_dir: str, out: str) -> None:
    root, dst = pathlib.Path(prompts_dir), pathlib.Path(out)
    meta = json.loads((root / "geneval_metadata.json").read_text())
    captions = json.loads((root / "captions.json").read_text())
    images, rows, recorded = _load_samples(pathlib.Path(samples))
    n = len(meta) * PER_PROMPT
    if images.shape[0] != n or images.dtype != np.uint8 or images.ndim != 4:
        raise SystemExit(f"{samples}: images {images.dtype}{images.shape}, expected {n} uint8")
    if sorted(rows.tolist()) != list(range(n)):
        raise SystemExit(f"{samples}: the rows are not each of 0..{n - 1} exactly once")
    if recorded != [captions[int(r)][0] for r in rows]:
        raise SystemExit(f"{samples}: recorded prompts differ from {root}'s prompts")
    if dst.exists():
        raise SystemExit(f"{dst} exists: remove it first")
    for img, r in zip(images, rows.tolist()):  # noqa: B905 (Python 3.9; lengths checked above)
        idx, k = divmod(r, PER_PROMPT)
        if captions[r][0] != meta[idx]["prompt"]:
            raise SystemExit(f"row {r}: prompt directory and metadata disagree")
        folder = dst / f"{idx:05d}"
        (folder / "samples").mkdir(parents=True, exist_ok=True)
        if k == 0:
            (folder / "metadata.jsonl").write_text(json.dumps(meta[idx]))
        Image.fromarray(img).save(folder / "samples" / f"{k:05d}.png")
    done = sum(len(list(p.glob("samples/*.png"))) == PER_PROMPT for p in dst.iterdir())
    if done != len(meta):
        raise SystemExit(f"{dst}: {done} of {len(meta)} prompt folders hold four images")
    print(f"{n} images -> {dst} ({len(meta)} prompts x {PER_PROMPT})")


def summarize(results: str, summary: str, out: str) -> dict:
    """Per-task accuracy and their mean (GenEval's overall score) from the evaluator's
    results; must agree with the overall score its own summary script printed."""
    rows = [json.loads(ln) for ln in pathlib.Path(results).read_text().split("\n") if ln.strip()]
    tasks: dict[str, list[bool]] = {}
    for r in rows:  # first-appearance order, as the official summary groups them
        tasks.setdefault(r["tag"], []).append(bool(r["correct"]))
    per_task = {t: float(np.mean(v)) for t, v in tasks.items()}
    overall = float(np.mean(list(per_task.values())))
    m = re.search(
        r"Overall score \(avg\. over tasks\): ([0-9.]+)", pathlib.Path(summary).read_text()
    )
    if m is None or abs(float(m.group(1)) - overall) > 1e-4:
        raise SystemExit(f"overall {overall:.5f} does not match the evaluator's summary {summary}")
    result = {
        "geneval_overall": overall,
        "geneval_tasks": per_task,
        "images": len(rows),
        "prompts": len({r["metadata"] for r in rows}),
        "correct_images": float(np.mean([bool(r["correct"]) for r in rows])),
        "doc": "GenEval (official evaluator): overall = mean of the six task accuracies",
    }
    pathlib.Path(out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--metadata", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--latent-width", type=int, default=2048, help="the bridge's latent width")
    p.add_argument("--expect", type=int, default=N_PROMPTS)
    p.add_argument("--disjoint-from", help="metadata the prompts must not overlap (test set)")
    e = sub.add_parser("export")
    e.add_argument("--samples", required=True, help="a levelb.sample folder")
    e.add_argument("--prompts", required=True, help="the prompt directory the samples used")
    e.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--results", required=True)
    s.add_argument("--summary", required=True)
    s.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "prompts":
        build_prompts(args.metadata, args.out, args.latent_width, args.expect, args.disjoint_from)
    elif args.cmd == "export":
        export(args.samples, args.prompts, args.out)
    else:
        summarize(args.results, args.summary, args.out)


if __name__ == "__main__":
    main()
