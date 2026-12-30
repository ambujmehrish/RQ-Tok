#!/usr/bin/env python3
"""Does a bridge read its prompt? The caption-swap check (diagnostic, no image is generated).

    python -m levelb.text_sensitivity --arm bifrost --branch <final_trainable.pt> \
        --data $LEVELB_ROOT/coco256 --out <json>
    python -m levelb.text_sensitivity --arm adarq --branch <...> --heads <final_heads.pt> \
        --tok <tokenizer dir with this data's codes> --data ... --out <json>

Real images' latents are scored teacher-forced, with fixed masks, under different prompts:
    right        the image's own prompt (a caption directory: its first caption)
    paraphrase   another caption of the same image (caption directories only)
    wrong        the prompt of another image (ImageNet directories: of another class)
The score is what the arm is trained to make small, per image and on the masked tokens: the
regression arm's MSE (upstream's loss averages over all 64 tokens; with every token masked the
two are the same), our arm's cross-entropy of the image's codes (nats per code decision).
Reported per mask ratio (1.0 = nothing revealed, the prompt is all the model has; 0.5 = half
of the image's tokens given):
    mean score under each prompt, and wrong - right (what the prompt is worth to the model)
    identification: among K prompts (the right one and K - 1 wrong ones), how often the
        right prompt gets the best score — the same question for both arms (chance 1 / K)
Rows: the held-out rows (never trained on) or the first training rows (``--rows train``).

``--negatives colour | number | position`` asks the finer question (caption directories):
the wrong prompts are the image's OWN caption with one attribute word swapped ("a red bus" ->
"a blue bus"; "two dogs" -> "three dogs"; "left" <-> "right"), on the images that have a
caption with exactly one such word. Identification then says whether the bridge encodes that
attribute, not just the scene.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from . import bifrost_build as bb
from .adarq_model import branch_hidden
from .sample import load_adarq, load_bifrost_branch
from .train_adarq import CodedData
from .train_branch import LatentData
from .upstream import require_official_model


def fixed_masks(n: int, ratio: float, seed: int) -> torch.Tensor:
    """[n, 64] masks (1 = masked) with ceil(ratio * 64) masked positions each, fixed."""
    rng = np.random.default_rng(seed)
    k = int(np.ceil(bb.NUM_TOKENS * ratio))
    mask = torch.zeros(n, bb.NUM_TOKENS)
    for i in range(n):
        mask[i, rng.permutation(bb.NUM_TOKENS)[:k]] = 1.0
    return mask


def wrong_rows(rows: np.ndarray, k: int, seed: int, labels: np.ndarray | None) -> np.ndarray:
    """[n, k] other rows of the same set for each row: never the row itself, and for class
    prompts never a row of the same class (its prompt would be the same text)."""
    rng = np.random.default_rng(seed)
    n = len(rows)
    out = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        ok = np.arange(n) != i
        if labels is not None:
            ok &= labels != labels[i]
        pool = np.flatnonzero(ok)
        if len(pool) < k:
            raise SystemExit(f"row {i}: only {len(pool)} rows with another prompt, need {k}")
        out[i] = rows[rng.choice(pool, size=k, replace=False)]
    return out


ATTRIBUTES = {
    "colour": ["red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black",
               "white", "gray"],
    "number": ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"],
    "position": ["left", "right"],
}  # fmt: skip
SPELLINGS = {"colour": {"grey": "gray"}}  # other spellings, counted as the listed word


def attribute_swaps(caption: str, kind: str, k: int, rng: np.random.Generator) -> list[str] | None:
    """``k`` copies of ``caption`` with its one ``kind`` word replaced by other words of the
    kind, or None when the caption does not hold exactly one such word."""
    words, alias = ATTRIBUTES[kind], SPELLINGS.get(kind, {})
    pattern = re.compile(r"\b(" + "|".join([*words, *alias]) + r")\b", re.IGNORECASE)
    found = pattern.findall(caption)
    if len(found) != 1:
        return None
    own = alias.get(found[0].lower(), found[0].lower())
    others = [w for w in words if w != own]
    if k > len(others):
        raise SystemExit(f"--negatives {kind}: at most {len(others) + 1} candidates")
    picks = [others[i] for i in rng.permutation(len(others))[:k]]

    def swap(new: str) -> str:
        cased = new.capitalize() if found[0][0].isupper() else new
        return pattern.sub(cased, caption, count=1)

    return [swap(w) for w in picks]


def attribute_table(captions, pool: np.ndarray, kind: str, k: int, n: int, seed: int):
    """(rows, prompts [len(rows)][k + 1]) for up to ``n`` rows of ``pool`` (shuffled) that
    have a caption with exactly one ``kind`` word; column 0 is that caption."""
    rng = np.random.default_rng(seed)
    rows, table = [], []
    for r in pool[rng.permutation(len(pool))]:
        for cap in captions[int(r)]:
            wrong = attribute_swaps(cap, kind, k, rng)
            if wrong is not None:
                rows.append(int(r))
                table.append([cap, *wrong])
                break
        if len(rows) == n:
            break
    if not rows:
        raise SystemExit(f"no caption with exactly one {kind} word")
    return np.asarray(rows, dtype=np.int64), table


def mse_per_image(pred: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over the masked tokens' elements, per image."""
    m = mask.to(pred.device).float()
    per_tok = (pred.float() - z.float()).pow(2).mean(-1)
    return (per_tok * m).sum(1) / m.sum(1)


def code_ce_per_image(heads, h, codes, mask) -> torch.Tensor:
    """Cross-entropy of the image's codes under the code head (the sum of ``AdaRQHeads.loss``,
    kept per image): nats per code decision (codes 1..depth and the first halt)."""
    masked = mask.to(h.device).bool()
    owner = torch.arange(h.shape[0], device=h.device)[:, None].expand_as(masked)[masked]
    hm, cm = h[masked], codes.to(h.device)[masked].long()
    pre = heads.prefixes(cm)
    depth = (cm != heads.K).sum(-1)
    total = torch.zeros(h.shape[0], device=h.device)
    count = torch.zeros(h.shape[0], device=h.device)
    for lvl in range(heads.D):
        valid = lvl <= depth
        if not valid.any():
            continue
        logit = heads.code_logits(hm[valid], pre[valid, lvl], lvl)
        ce = F.cross_entropy(logit, cm[valid, lvl], reduction="none")
        total.index_add_(0, owner[valid], ce)
        count.index_add_(0, owner[valid], torch.ones_like(ce))
    return total / count.clamp_min(1)


def identification(scores: np.ndarray) -> dict:
    """``scores`` [n, K]: column 0 is the right prompt, lower is better."""
    better = (scores[:, 1:] < scores[:, :1]).sum(1)  # wrong prompts that beat the right one
    return {
        "candidates": int(scores.shape[1]),
        "chance": 1.0 / scores.shape[1],
        "accuracy": float((better == 0).mean()),
        "mean_rank": float(better.mean() + 1),
    }


class Scorer:
    def __init__(self, args, data, device):
        self.data, self.dev, self.arm = data, device, args.arm
        if args.arm == "adarq":
            cfg = json.loads((pathlib.Path(args.heads).parent / "config.json").read_text())
            self.model, self.heads = load_adarq(
                args.vlm, data.width, args.branch, args.heads, args.tok, device,
                int(cfg["flow_width"]), int(cfg["flow_depth"]),
            )  # fmt: skip
        else:
            self.model = load_bifrost_branch(args.vlm, data.width, args.branch, device)
            self.heads = None
        on_gpu = device.type == "cuda"
        self.model = self.model.to(torch.bfloat16) if on_gpu else self.model.float()
        bb.require_seq_len(pathlib.Path(args.branch).parent)
        self.conv = bb.make_conversation(args.processor)

    @torch.no_grad()
    def __call__(self, rows: np.ndarray, prompts: list[str], mask: torch.Tensor) -> np.ndarray:
        """Per-image score of the latents of ``rows`` (in this order) under ``prompts``."""
        lat = read_rows(self.data, rows)
        flow = {
            k: v.to(self.dev) if torch.is_tensor(v) else v
            for k, v in bb.t2i_flow(self.conv, prompts, lat, mask).items()
        }
        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
            h = branch_hidden(self.model, flow, len(prompts))
            if self.heads is None:
                out = mse_per_image(self.model.vision_head(h), lat.to(self.dev), mask)
        if self.heads is not None:
            # the heads are kept in fp32 (as in sampling): score them in fp32, outside autocast
            codes = torch.from_numpy(np.asarray(self.data.codes[rows], dtype=np.int64))
            out = code_ce_per_image(self.heads, h.float(), codes, mask)
        return out.float().cpu().numpy()


def read_rows(data, rows: np.ndarray) -> torch.Tensor:
    """Latents of ``rows`` in the given order (memmap reads need sorted indices)."""
    from .precompute import read_latents

    order = np.argsort(rows)
    lat = read_latents(data.lat[rows[order]])
    back = np.empty_like(order)
    back[order] = np.arange(len(rows))
    return lat[back]


def prompt_of(data, row: int, which: int = 0) -> str:
    if data.captions is None:
        return data.names[int(data.lab[row])]
    return data.captions[int(row)][which]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", choices=["bifrost", "adarq"], required=True)
    ap.add_argument("--branch", required=True, help="final_trainable.pt")
    ap.add_argument("--heads", default=None, help="adarq: final_heads.pt")
    ap.add_argument("--tok", default=None, help="adarq: tokenizer dir holding this data's codes")
    ap.add_argument("--data", required=True)
    ap.add_argument("--vlm", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--processor", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--rows", choices=["heldout", "train"], default="heldout")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--candidates", type=int, default=8, help="prompts per image incl. its own")
    ap.add_argument(
        "--negatives",
        choices=["rows", *ATTRIBUTES],
        default="rows",
        help="rows: other images' prompts; colour / number / position: the image's own "
        "caption with that one word swapped (position: 2 candidates)",
    )
    ap.add_argument("--ratios", default="1.0,0.5", help="mask ratios")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    require_official_model(args.vlm)
    require_official_model(args.processor)
    if args.arm == "adarq" and not (args.heads and args.tok):
        raise SystemExit("--arm adarq needs --heads and --tok")
    if args.candidates < 2:
        raise SystemExit("--candidates must be at least 2")

    dev = torch.device(args.device)
    data = CodedData(args.data, args.tok) if args.arm == "adarq" else LatentData(args.data)
    pool = np.sort(data.heldout if args.rows == "heldout" else data.train)
    paraphrase = False
    if args.negatives == "rows":
        if args.n > len(pool):
            raise SystemExit(f"--n {args.n}: only {len(pool)} {args.rows} rows")
        rows = pool[np.random.default_rng(args.seed).permutation(len(pool))[: args.n]]
        labels = None  # class prompts: the wrong prompt must be another class's name
        if data.captions is None:
            labels = np.asarray([int(data.lab[int(r)]) for r in rows])
        others = wrong_rows(rows, args.candidates - 1, args.seed + 1, labels)
        table = [[prompt_of(data, r), *(prompt_of(data, o) for o in others[i])]
                 for i, r in enumerate(rows)]  # fmt: skip
        paraphrase = data.captions is not None and all(len(data.captions[int(r)]) > 1 for r in rows)
    else:
        if data.captions is None:
            raise SystemExit("--negatives colour / number / position needs a caption directory")
        k = 1 if args.negatives == "position" else args.candidates - 1
        rows, table = attribute_table(data.captions, pool, args.negatives, k, args.n, args.seed)
    n, n_wrong = len(rows), len(table[0]) - 1
    score = Scorer(args, data, dev)

    result = {
        "arm": args.arm,
        "branch": args.branch,
        "heads": args.heads,
        "data": args.data,
        "rows": args.rows,
        "negatives": args.negatives,
        "n": int(n),
        "example": table[0][:3],
        "score": "MSE on the masked tokens" if args.arm == "bifrost" else "code CE, nats per code",
        "ratios": {},
    }
    for ratio in (float(r) for r in args.ratios.split(",")):
        masks = fixed_masks(n, ratio, args.seed + 2)
        cols = {"right": [], "paraphrase": [], **{f"wrong{j}": [] for j in range(n_wrong)}}
        for s in range(0, n, args.batch):
            part, mask = rows[s : s + args.batch], masks[s : s + args.batch]
            mine = table[s : s + args.batch]
            cols["right"].append(score(part, [t[0] for t in mine], mask))
            if paraphrase:
                cols["paraphrase"].append(score(part, [prompt_of(data, r, 1) for r in part], mask))
            for j in range(n_wrong):
                cols[f"wrong{j}"].append(score(part, [t[j + 1] for t in mine], mask))
            print(f"  ratio {ratio}: {min(s + args.batch, n)}/{n}", flush=True)
        right = np.concatenate(cols["right"])
        wrongs = np.stack([np.concatenate(cols[f"wrong{j}"]) for j in range(n_wrong)], 1)
        if not (np.isfinite(right).all() and np.isfinite(wrongs).all()):
            raise RuntimeError("non-finite scores")
        entry = {
            "right": float(right.mean()),
            "wrong": float(wrongs.mean()),
            "wrong_minus_right": float(wrongs.mean() - right.mean()),
            "wrong_minus_right_relative": float((wrongs.mean() - right.mean()) / right.mean()),
            "images_where_right_beats_one_wrong": float((right < wrongs[:, 0]).mean()),
            "identification": identification(np.concatenate([right[:, None], wrongs], 1)),
        }
        if paraphrase:
            para = np.concatenate(cols["paraphrase"])
            entry["paraphrase"] = float(para.mean())
            entry["paraphrase_minus_right"] = float(para.mean() - right.mean())
        result["ratios"][str(ratio)] = entry
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
