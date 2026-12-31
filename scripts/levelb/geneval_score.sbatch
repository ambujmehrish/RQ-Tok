#!/bin/bash
# =====================================================================================
# GenEval score of a text-to-image sample set (official evaluator, calibrated), one H200.
#
#   sbatch --qos=gpulongjobs --export=ALL,SAMPLES=<sample folder> scripts/levelb/geneval_score.sbatch
#
# SAMPLES: a levelb.sample folder made with DATA=$LEVELB_ROOT/geneval_prompts N=2212.
# Steps: images -> the evaluator's layout (levelb.geneval_io export, every prompt four images,
# checked against the recorded prompts); evaluate_images.py + summary_scores.py of the pinned
# checkout; scores -> <SAMPLES>/samples_2212.geneval.metrics.json (collected into git) next to
# the evaluator's own summary.txt. The exported PNGs are removed when the score is written.
# =====================================================================================
#SBATCH --job-name=geneval-score
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
mkdir -p logs
die() { echo "FAILED: $*" >&2; exit 1; }
# multiprocessing workers cannot delete their temp dirs on NFS; keep them on the node's disk
export TMPDIR="/tmp/$USER-${SLURM_JOB_ID:-local}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
LEVELB_ROOT="${LEVELB_ROOT:-$HOME/work/levelb}"
BENCH_ROOT="${BENCH_ROOT:-$HOME/work/bench}"
SAMPLES="${SAMPLES:?set SAMPLES=<levelb.sample folder made on the GenEval prompt directory>}"
PROMPTS="${PROMPTS:-$LEVELB_ROOT/geneval_prompts}"
[ -d "$SAMPLES" ] || die "$SAMPLES does not exist"
[ -f "$PROMPTS/geneval_metadata.json" ] || die "run scripts/levelb/geneval_prompts.sbatch first"
[ -f "$BENCH_ROOT/geneval_env.sh" ] || die "run scripts/bench/geneval_setup.sbatch first"
[ -f "$BENCH_ROOT/GENEVAL_CALIBRATED" ] || die "scorer not calibrated (scripts/bench/geneval_score.sbatch CALIBRATE=1)"
# shellcheck disable=SC1091
source "$BENCH_ROOT/geneval_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u; conda activate "$GENEVAL_ENV"; set -u
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ "$gpu" == *H200* ]] || die "expected an H200, got '${gpu:-no GPU}'"
[ "$(git -C "$GENEVAL_CODE" rev-parse HEAD)" = "$GENEVAL_COMMIT" ] || die "geneval checkout moved"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

IMAGES="$SAMPLES/geneval_images"
# 553 prompts for the benchmark; PROMPTS=$LEVELB_ROOT/geneval_val_prompts has 300 (validation)
want_prompts=$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' \
    "$PROMPTS/geneval_metadata.json")
want_imgs=$((want_prompts * 4))
METRICS="$SAMPLES/samples_${want_imgs}.geneval.metrics.json"
rm -rf "$IMAGES"
python -m levelb.geneval_io export --samples "$SAMPLES" --prompts "$PROMPTS" --out "$IMAGES"
# the prompt set must be fully covered: every prompt x 4 images
n_prompts=$(find "$IMAGES" -mindepth 1 -maxdepth 1 -type d | wc -l)
n_imgs=$(find "$IMAGES" -path '*/samples/*.png' | wc -l)
[ "$n_prompts" -eq "$want_prompts" ] || die "$IMAGES has $n_prompts prompt folders, expected $want_prompts"
[ "$n_imgs" -eq "$want_imgs" ] || die "$IMAGES has $n_imgs images, expected $want_imgs"

python "$GENEVAL_CODE/evaluation/evaluate_images.py" "$IMAGES" \
    --outfile "$SAMPLES/geneval_results.jsonl" --model-path "$GENEVAL_MODELS"
python "$GENEVAL_CODE/evaluation/summary_scores.py" "$SAMPLES/geneval_results.jsonl" \
    | tee "$SAMPLES/geneval_summary.txt"
python -m levelb.geneval_io summarize --results "$SAMPLES/geneval_results.jsonl" \
    --summary "$SAMPLES/geneval_summary.txt" --out "$METRICS"
[ -s "$METRICS" ] || die "no metrics written"
rm -rf "$IMAGES"
echo "=== GenEval done: $METRICS ==="
