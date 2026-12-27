#!/bin/bash
# =====================================================================================
# Text-to-image experiment, data: COCO 2017 (official files) -> crops, Qwen latents, captions.
#
#   sbatch --qos=gpulongjobs scripts/levelb/coco_setup.sbatch
#
# 1. Downloads train2017.zip, val2017.zip and annotations_trainval2017.zip from
#    images.cocodataset.org into $COCO_ROOT (resumable), tests the archives, unpacks them and
#    checks the image counts (118,287 train / 5,000 val); records sizes and SHA-256 in
#    $COCO_ROOT/PROVENANCE.json.
# 2. levelb.precompute_coco: $LEVELB_ROOT/coco256 (train) and $LEVELB_ROOT/coco256_val (val).
# Needs internet on the compute node and about 120 GB free. Every step is skipped when its
# output is complete, so a killed job is simply resubmitted.
# =====================================================================================
#SBATCH --job-name=coco-setup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
mkdir -p logs
die() { echo "FAILED: $*" >&2; exit 1; }
step() { printf '\n=== %s ===\n' "$1"; }
LEVELB_ROOT="${LEVELB_ROOT:-$HOME/work/levelb}"
BIFROST_ROOT="${BIFROST_ROOT:-$HOME/work/bifrost1}"
COCO_ROOT="${COCO_ROOT:-$HOME/work/coco}"
BASE="http://images.cocodataset.org"
MIN_FREE_GB="${MIN_FREE_GB:-120}"
# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u; conda activate "$BIFROST_ENV"; set -u
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ "$gpu" == *H200* ]] || die "expected an H200, got '${gpu:-no GPU}'"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$COCO_ROOT"

if [ ! -f "$COCO_ROOT/PROVENANCE.json" ]; then
  free_gb=$(df -BG --output=avail "$COCO_ROOT" | tail -1 | tr -dc '0-9')
  [ "$free_gb" -ge "$MIN_FREE_GB" ] || die "only ${free_gb} GB free under $COCO_ROOT (need $MIN_FREE_GB)"
  step "download"
  for f in zips/train2017.zip zips/val2017.zip annotations/annotations_trainval2017.zip; do
    dst="$COCO_ROOT/$(basename "$f")"
    [ -f "$dst" ] && continue   # complete (renamed only after a finished download)
    curl --fail --location --retry 8 --retry-delay 20 -C - -o "$dst.part" "$BASE/$f" \
      || die "download of $f failed"
    mv "$dst.part" "$dst"
  done
  step "test, unpack, count"
  python - "$COCO_ROOT" <<'PY'
import hashlib, json, pathlib, sys, zipfile
root = pathlib.Path(sys.argv[1])
want = {"train2017.zip": ("train2017", 118_287), "val2017.zip": ("val2017", 5_000),
        "annotations_trainval2017.zip": ("annotations", None)}
record = {"source": "http://images.cocodataset.org (COCO 2017, official archives)", "files": {}}
for name, (folder, count) in want.items():
    path = root / name
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad is not None:
            raise SystemExit(f"{name}: corrupt member {bad}")
        z.extractall(root)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    n = len(list((root / folder).glob("*.jpg"))) if count else None
    if count and n != count:
        raise SystemExit(f"{folder}: {n} images, expected {count}")
    record["files"][name] = {"bytes": path.stat().st_size, "sha256": h.hexdigest(), "images": n}
for split in ("train", "val"):
    if not (root / "annotations" / f"captions_{split}2017.json").is_file():
        raise SystemExit(f"captions_{split}2017.json missing after unpacking")
(root / "PROVENANCE.json").write_text(json.dumps(record, indent=1))
print(json.dumps(record, indent=1))
PY
  rm -f "$COCO_ROOT"/train2017.zip "$COCO_ROOT"/val2017.zip "$COCO_ROOT"/annotations_trainval2017.zip
fi

for split in train val; do
  out="$LEVELB_ROOT/coco256"; [ "$split" = val ] && out="$LEVELB_ROOT/coco256_val"
  if [ -f "$out/meta.json" ]; then echo "$out already complete"; continue; fi
  step "precompute $split -> $out"
  python -m levelb.precompute_coco --coco "$COCO_ROOT" --split "$split" --out "$out"
  cp "$COCO_ROOT/PROVENANCE.json" "$out/coco_provenance.json"
done
# FID references (ADM-evaluator format): the 5,000 val images (test) and the training
# directory's 2,000 held-out images (tuning only)
[ -f "$LEVELB_ROOT/coco256_val/ref_5000.npz" ] || python -m levelb.heldout_ref \
    --data "$LEVELB_ROOT/coco256_val" --rows all --out "$LEVELB_ROOT/coco256_val/ref_5000.npz"
[ -f "$LEVELB_ROOT/coco256/ref_heldout_2000.npz" ] || python -m levelb.heldout_ref \
    --data "$LEVELB_ROOT/coco256" --rows heldout --out "$LEVELB_ROOT/coco256/ref_heldout_2000.npz"
echo "=== COCO data ready: $LEVELB_ROOT/coco256 (train), $LEVELB_ROOT/coco256_val (val) ==="
