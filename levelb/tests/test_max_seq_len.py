"""The prompt length limit (LEVELB_MAX_SEQ_LEN): long captions, recorded per run, guarded."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from levelb import bifrost_build as bb

LONG = (
    "The image depicts a person in military attire, including a helmet and tactical gear, "
    "running through a grassy field dotted with yellow flowers. The individual appears to be "
    "in motion, possibly during a training exercise. The background shows a mix of greenery "
    "and a dirt path, and at the very end there is a small purple windmill"
)
SCRIPT = """
import sys
from levelb import bifrost_build as bb
conv = bb.make_conversation()
ids = conv.t2i_prompt([sys.argv[1], "a cat"], img_h=bb.RESOLUTION, img_w=bb.RESOLUTION,
                      num_visual_gen_tokens=bb.NUM_TOKENS)[0]
tok = conv.processor.tokenizer
print(bb.MAX_SEQ_LEN, ids.shape[1], "|", tok.decode(ids[0][: bb.MAX_SEQ_LEN]).replace(chr(10), " "))
"""


def _run(value):
    env = {**os.environ}
    env.pop("LEVELB_MAX_SEQ_LEN", None)
    if value is not None:
        env["LEVELB_MAX_SEQ_LEN"] = value
    return subprocess.run(
        [sys.executable, "-c", SCRIPT, LONG], capture_output=True, text=True, env=env
    )


def test_default_is_upstreams_60_and_long_prompts_need_more():
    assert bb.MAX_SEQ_LEN == 60  # the test process: no setting
    r = _run(None)
    assert r.returncode == 0, r.stderr[-1500:]
    head, text = r.stdout.strip().split("|", 1)
    assert head.split() == ["60", str(60 + bb.NUM_TOKENS)]
    assert "military attire" in text and "purple windmill" not in text  # cut at 60 tokens
    assert text.rstrip().endswith("<|vision_start|>")  # the template's end is kept

    r = _run("200")
    assert r.returncode == 0, r.stderr[-1500:]
    head, text = r.stdout.strip().split("|", 1)
    assert head.split() == ["200", str(200 + bb.NUM_TOKENS)]
    assert "purple windmill" in text and text.rstrip().endswith("<|vision_start|>")

    for bad in ("59", "513", "many", "-1"):
        r = _run(bad)
        assert r.returncode != 0 and "LEVELB_MAX_SEQ_LEN" in r.stderr


def test_a_run_is_used_with_its_own_prompt_length(tmp_path):
    bb.require_seq_len(tmp_path)  # no config: a run from before the setting, trained at 60
    (tmp_path / "config.json").write_text(json.dumps({"epochs": 1}))
    bb.require_seq_len(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"max_seq_len": 60}))
    bb.require_seq_len(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"max_seq_len": 192}))
    with pytest.raises(SystemExit, match="LEVELB_MAX_SEQ_LEN=192"):
        bb.require_seq_len(tmp_path)
