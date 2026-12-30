#!/bin/bash
# =====================================================================================
# DPG-Bench for a levelb text-to-image sample set (made on $LEVELB_ROOT/dpg_prompts, N=4260).
#
#   SAMPLES=<sample folder> sbatch --qos=gpulongjobs scripts/levelb/dpg_score.sbatch
#
# Puts the four images of each prompt into one 2x2 grid (the layout ELLA's scorer cuts into
# tiles), runs the calibrated scorer unchanged (scripts/bench/dpg_score.sbatch, which fails
# unless every grid is scored) and writes <SAMPLES>/samples_4260.dpg.metrics.json.
# =====================================================================================
#SBATCH --job-name=levelb-dpg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
mkdir -p logs
die() { echo "FAILED: $*" >&2; exit 1; }
LEVELB_ROOT="${LEVELB_ROOT:-$HOME/work/levelb}"
BENCH_ROOT="${BENCH_ROOT:-$HOME/work/bench}"
SAMPLES="${SAMPLES:?set SAMPLES=<levelb.sample folder made on the DPG-Bench prompt directory>}"
PROMPTS="${PROMPTS:-$LEVELB_ROOT/dpg_prompts}"
[ -d "$SAMPLES" ] || die "$SAMPLES does not exist"
[ -f "$PROMPTS/dpg_files.json" ] || die "run scripts/levelb/t2i_evalsets.sbatch first"
[ -f "$BENCH_ROOT/dpg_env.sh" ] || die "run scripts/bench/dpg_setup.sbatch first"
[ -f "$BENCH_ROOT/DPG_CALIBRATED" ] || die "scorer not calibrated (scripts/bench/dpg_score.sbatch CALIBRATE=1)"
GRIDS="$SAMPLES/dpg_grids"
SCORED="$SAMPLES/dpg_scorer"
METRICS="$SAMPLES/samples_4260.dpg.metrics.json"
rm -rf "$GRIDS" "$SCORED"
tile=$(
  # shellcheck disable=SC1091
  source "$BENCH_ROOT/dpg_env.sh"
  # shellcheck disable=SC1090
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
  set +u; conda activate "$DPG_ENV"; set -u
  export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
  python -m levelb.t2i_evalsets dpg-export --samples "$SAMPLES" --prompts "$PROMPTS" --out "$GRIDS" \
    | sed -n 's/.* grids of 2x2 \([0-9]*\)-px tiles .*/\1/p'
)
[ -n "$tile" ] || die "grid export failed"
echo "1065 grids, ${tile}-px tiles"
IMAGES="$GRIDS" RESOLUTION="$tile" OUT="$SCORED" CALIBRATE=0 bash "$REPO/scripts/bench/dpg_score.sbatch"
(
  # shellcheck disable=SC1091
  source "$BENCH_ROOT/dpg_env.sh"
  # shellcheck disable=SC1090
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
  set +u; conda activate "$DPG_ENV"; set -u
  export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
  python -m levelb.t2i_evalsets dpg-summarize --results "$SCORED/results.txt" --tile "$tile" --out "$METRICS"
)
[ -s "$METRICS" ] || die "no metrics written"
rm -rf "$GRIDS"
echo "=== DPG-Bench done: $METRICS ==="
