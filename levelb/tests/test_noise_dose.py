"""levelb.noise_dose: the fix row's token noise from the baseline's final held-out error."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from levelb.noise_dose import dose


def _run(tmp_path, entries, total=10000, final=True):
    (tmp_path / "config.json").write_text(json.dumps({"steps_total": total}))
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    if final:
        (tmp_path / "final_trainable.pt").write_bytes(b"x")
    return tmp_path


def test_dose_is_the_stated_fraction_of_the_final_rms(tmp_path):
    log = [{"step": 100, "loss": 1.7}, {"step": 5000, "heldout_mse": 1.9},
           {"step": 10000, "heldout_mse": 1.680}]  # fmt: skip
    run = _run(tmp_path, log)
    value, rms = dose(run, 0.48)
    assert value == 0.62 and abs(rms - 1.2961) < 1e-3  # the COCO doses of 12-28
    assert dose(run, 0.93)[0] == 1.21
    out = subprocess.run([sys.executable, "-m", "levelb.noise_dose", "--run", str(run), "--rel",
                          "0.48"], capture_output=True, text=True)  # fmt: skip
    assert out.returncode == 0 and out.stdout == "0.62\n"  # what the job script captures
    with pytest.raises(SystemExit, match="fraction"):
        dose(run, 0.0)


def test_unfinished_runs_are_refused(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    with pytest.raises(SystemExit, match="not finished"):  # stopped before the final step
        dose(_run(a, [{"step": 5000, "heldout_mse": 1.9}]), 0.48)
    with pytest.raises(SystemExit, match="not finished"):  # no final weights yet
        dose(_run(b, [{"step": 10000, "heldout_mse": 1.9}], final=False), 0.48)
