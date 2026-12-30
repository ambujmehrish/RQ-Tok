#!/bin/bash
# =====================================================================================
# Standard zero-shot text-to-image test sets (prompt directories + FID references):
#   $LEVELB_ROOT/coco30k      30,000 COCO val2014 images (seed 0), one caption each
#   $LEVELB_ROOT/mjhq30k      MJHQ-30K (playgroundai/MJHQ-30K): its 30,000 prompts and images
#   $LEVELB_ROOT/dpg_prompts  DPG-Bench: 1,065 prompts x 4 (from the pinned ELLA checkout)
#
#   sbatch --qos=gpulongjobs scripts/levelb/t2i_evalsets.sbatch
#
# Downloads val2014.zip + annotations_trainval2014.zip (images.cocodataset.org) and the
# MJHQ files (Hub), tests the archives, records sizes and SHA-256, builds the directories
# (levelb.t2i_evalsets) and removes the two image archives again. Each set is skipped when
# complete. GenEval's prompt directory is scripts/levelb/geneval_prompts.sbatch.
# =====================================================================================
#SBATCH --job-name=t2i-evalsets
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
# project rule: jobs run on H200 nodes only (this one needs no GPU)
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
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
BENCH_ROOT="${BENCH_ROOT:-$HOME/work/bench}"
COCO_ROOT="${COCO_ROOT:-$HOME/work/coco}"
MJHQ_SRC="$LEVELB_ROOT/mjhq_src"
BASE="http://images.cocodataset.org"
# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u; conda activate "$BIFROST_ENV"; set -u
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ "$gpu" == *H200* ]] || die "expected an H200, got '${gpu:-no GPU}'"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0   # MJHQ comes from the Hub
WORKERS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "$COCO_ROOT" "$MJHQ_SRC"

record() {  # record <json file> <source note> <archive>...: test each zip, note size + SHA-256
  python - "$@" <<'PY'
import hashlib, json, pathlib, sys, zipfile
out, source, files = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
rec = {"source": source, "files": {}}
for f in map(pathlib.Path, files):
    if f.suffix == ".zip":
        with zipfile.ZipFile(f) as z:
            bad = z.testzip()
            if bad is not None:
                raise SystemExit(f"{f.name}: corrupt member {bad}")
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    rec["files"][f.name] = {"bytes": f.stat().st_size, "sha256": h.hexdigest()}
out.write_text(json.dumps(rec, indent=1))
print(json.dumps(rec, indent=1))
PY
}

if [ ! -f "$LEVELB_ROOT/coco30k/meta.json" ]; then
  step "COCO val2014: download"
  for f in zips/val2014.zip annotations/annotations_trainval2014.zip; do
    dst="$COCO_ROOT/$(basename "$f")"
    [ -f "$dst" ] && continue   # complete (renamed only after a finished download)
    curl --fail --location --retry 8 --retry-delay 20 -C - -o "$dst.part" "$BASE/$f" \
      || die "download of $f failed"
    mv "$dst.part" "$dst"
  done
  record "$COCO_ROOT/PROVENANCE_val2014.json" "$BASE (COCO 2014, official archives)" \
      "$COCO_ROOT/val2014.zip" "$COCO_ROOT/annotations_trainval2014.zip"
  python - "$COCO_ROOT" <<'PY'
import pathlib, sys, zipfile
root = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(root / "annotations_trainval2014.zip") as z:
    (root / "captions_val2014.json").write_bytes(z.read("annotations/captions_val2014.json"))
PY
  step "COCO-30k"
  python -m levelb.t2i_evalsets coco30k --zip "$COCO_ROOT/val2014.zip" \
      --captions "$COCO_ROOT/captions_val2014.json" --out "$LEVELB_ROOT/coco30k" --workers "$WORKERS"
  cp "$COCO_ROOT/PROVENANCE_val2014.json" "$LEVELB_ROOT/coco30k/PROVENANCE.json"
fi
[ -f "$LEVELB_ROOT/coco30k/ref_30000.npz" ] || die "COCO-30k reference missing"
rm -f "$COCO_ROOT/val2014.zip"

if [ ! -f "$LEVELB_ROOT/mjhq30k/meta.json" ]; then
  step "MJHQ-30K: download"
  python - "$MJHQ_SRC" <<'PY'
import sys
from huggingface_hub import hf_hub_download
for name in ("meta_data.json", "mjhq30k_imgs.zip"):
    print(hf_hub_download("playgroundai/MJHQ-30K", name, repo_type="dataset", local_dir=sys.argv[1]))
PY
  record "$MJHQ_SRC/PROVENANCE.json" "Hub dataset playgroundai/MJHQ-30K" \
      "$MJHQ_SRC/mjhq30k_imgs.zip" "$MJHQ_SRC/meta_data.json"
  step "MJHQ-30K"
  python -m levelb.t2i_evalsets mjhq --zip "$MJHQ_SRC/mjhq30k_imgs.zip" \
      --meta "$MJHQ_SRC/meta_data.json" --out "$LEVELB_ROOT/mjhq30k" --workers "$WORKERS"
  cp "$MJHQ_SRC/PROVENANCE.json" "$LEVELB_ROOT/mjhq30k/PROVENANCE.json"
fi
[ -f "$LEVELB_ROOT/mjhq30k/ref_30000.npz" ] || die "MJHQ-30K reference missing"
rm -rf "$MJHQ_SRC"

if [ ! -f "$LEVELB_ROOT/dpg_prompts/meta.json" ]; then
  step "DPG-Bench prompts"
  [ -f "$BENCH_ROOT/dpg_env.sh" ] || die "run scripts/bench/dpg_setup.sbatch first"
  ella=$(bash -c "source '$BENCH_ROOT/dpg_env.sh' && echo \"\$ELLA_CODE @ \$ELLA_COMMIT\"")
  code="${ella% @ *}"
  [ "$(git -C "$code" rev-parse HEAD)" = "${ella#* @ }" ] || die "ELLA checkout moved"
  python -m levelb.t2i_evalsets dpg-prompts --prompts "$code/dpg_bench/prompts" \
      --out "$LEVELB_ROOT/dpg_prompts"
fi
python - "$LEVELB_ROOT" <<'PY'
import json, pathlib, sys
for name in ("coco30k", "mjhq30k", "dpg_prompts"):
    m = json.loads((pathlib.Path(sys.argv[1]) / name / "meta.json").read_text())
    print(f"{name}: {m['rows']} rows ({m['dataset']})")
PY
echo "=== text-to-image test sets ready ==="
