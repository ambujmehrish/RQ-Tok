#!/usr/bin/env python3
"""Token-noise dose of the training-free fix, as a fraction of the baseline's own error.

    python -m levelb.noise_dose --run $LEVELB_ROOT/<baseline run> --rel 0.48

Prints ``rel`` x the run's held-out regression RMS (the square root of the held-out MSE it
logged at its final step), rounded to two decimals — the rule of the earlier runs (COCO:
RMS 1.296 -> 0.62 at 48%), applied by the sampling job so that a dose can be requested
before the baseline has finished training. Fails unless the run is finished.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib


def dose(run: str | pathlib.Path, rel: float) -> tuple[float, float]:
    """(dose, held-out RMS at the final step)."""
    root = pathlib.Path(run)
    if not 0.0 < rel <= 2.0:
        raise SystemExit(f"--rel {rel}: a fraction of the RMS in (0, 2] is expected")
    total = int(json.loads((root / "config.json").read_text())["steps_total"])
    lines = [ln for ln in (root / "metrics.jsonl").read_text().split("\n") if ln.strip()]
    final = [r for r in map(json.loads, lines) if r.get("step") == total and "heldout_mse" in r]
    if not final or not (root / "final_trainable.pt").exists():
        raise SystemExit(f"{root}: no held-out MSE at its final step {total} (not finished?)")
    rms = math.sqrt(float(final[-1]["heldout_mse"]))
    return round(rel * rms, 2), rms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--rel", type=float, required=True)
    args = ap.parse_args()
    value, _ = dose(args.run, args.rel)
    print(f"{value:.2f}")


if __name__ == "__main__":
    main()
