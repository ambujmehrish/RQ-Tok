"""levelb.precompute_wds on tiny archives in the BLIP3-o layout (code test only)."""
# ruff: noqa: E501

from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile

import numpy as np
import pytest
import torch

from levelb.precompute import QwenLatents, _decode_crop, read_latents
from levelb.train_branch import LatentData

from .test_bifrost_build import tiny_vlm  # noqa: F401  (fixture)
from .test_precompute import _jpeg, tiny_vlm_with_processor  # noqa: F401


def _tar(path, pairs, extra=()):
    blobs = {}
    with tarfile.open(path, "w") as tar:
        for stem, caption, seed in pairs:
            blobs[stem] = _jpeg(300 + 10 * seed, 260, seed=seed)
            for name, data in ((f"{stem}.jpg", blobs[stem]), (f"{stem}.txt", caption.encode())):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        for name, data in extra:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return blobs


@pytest.fixture()
def work(tmp_path):
    w = tmp_path / "w"
    (w / "tars").mkdir(parents=True)
    a = _tar(
        w / "tars" / "a.tar",
        [
            ("sa_1", "a  long caption\nabout a dock", 1),
            ("sa_2", "a photo of a bench", 2),
            ("sa_3", "three boats", 3),
        ],
    )
    b = _tar(
        w / "tars" / "b.tar",
        [("x9", "a purple dog", 4), ("x7", "A Photo of a Cow.", 5), ("x8", "a kite", 6)],
    )
    (tmp_path / "tars.txt").write_text("# a comment line\na.tar\n\nb.tar\n")
    (tmp_path / "geneval.jsonl").write_text(
        json.dumps({"tag": "single_object", "prompt": "a photo of a bench"})
        + "\n"
        + json.dumps({"tag": "single_object", "prompt": "a photo of a cow"})
        + "\n"
    )
    return (
        tmp_path,
        w,
        {**{f"a.tar/{k}": v for k, v in a.items()}, **{f"b.tar/{k}": v for k, v in b.items()}},
    )


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "levelb.precompute_wds", *args], capture_output=True, text=True
    )


def _parts(tmp, w, vlm, *extra):
    return _cli(
        "parts",
        "--tar-list",
        str(tmp / "tars.txt"),
        "--work",
        str(w),
        "--vlm",
        vlm,
        "--batch",
        "2",
        "--chunk",
        "2",
        "--workers",
        "1",
        "--device",
        "cpu",
        "--exclude-prompts",
        str(tmp / "geneval.jsonl"),
        *extra,
    )


def test_parts_then_assemble(work, tiny_vlm_with_processor):  # noqa: F811
    tmp, w, blobs = work
    vlm = tiny_vlm_with_processor
    r = _parts(tmp, w, vlm, "--shard", "1", "--nshards", "2")  # shard 1 of 2: the second archive
    assert r.returncode == 0, r.stderr[-2000:]
    assert sorted(p.name for p in (w / "parts").iterdir()) == ["b.tar.json", "b.tar.lat.npy"]
    r = _parts(tmp, w, vlm)  # the rest; the finished archive is not redone
    assert r.returncode == 0 and "2 archives, 1 to do" in r.stdout
    rec = json.loads((w / "parts" / "b.tar.json").read_text())
    assert rec["ids"] == ["x9", "x8"] and rec["dropped_excluded_prompts"] == 1  # the GenEval prompt
    assert rec["captions"] == ["a purple dog", "a kite"] and len(rec["sha256"]) == 64
    assert (w / "tars" / "a.tar").exists()  # archives it did not download are kept

    out = tmp / "data"
    asm = [
        "assemble",
        "--tar-list",
        str(tmp / "tars.txt"),
        "--work",
        str(w),
        "--vlm",
        vlm,
        "--out",
        str(out),
        "--heldout",
        "1",
        "--dataset",
        "test-set",
    ]
    bad = _cli(*asm, "--rows", "9")
    assert bad.returncode != 0 and "hold 4 pairs" in bad.stderr
    (out / "assemble_state.json").unlink(missing_ok=True)
    r = _cli(*asm, "--rows", "3")
    assert r.returncode == 0, r.stderr[-2000:]
    meta = json.loads((out / "meta.json").read_text())
    assert (
        meta["rows"] == 3
        and meta["prompts"] == "captions"
        and meta["dropped_excluded_prompts"] == 2
    )
    assert [a["rows_used"] for a in meta["archives"]] == [2, 1]
    ids = json.loads((out / "image_ids.json").read_text())
    caps = json.loads((out / "captions.json").read_text())
    assert ids == ["a.tar/sa_1", "a.tar/sa_3", "b.tar/x9"]  # archive order; row cap; drops
    assert caps == [["a long caption about a dock"], ["three boats"], ["a purple dog"]]
    # every stored latent is the backbone's latent of that image's crop
    extract = QwenLatents(vlm, torch.device("cpu"))
    lats = read_latents(np.load(out / "latents_train.npy"))
    for row, key in enumerate(ids):
        want = extract(_decode_crop(blobs[key])[None])
        assert torch.allclose(lats[row].float(), want[0].float(), atol=1e-2), key
    assert not list((w / "parts").iterdir()) and not (out / "assemble_state.json").exists()
    split = np.load(out / "split_seed0.npz")
    assert len(split["heldout"]) == 1 and sorted([*split["train"], *split["heldout"]]) == [0, 1, 2]
    data = LatentData(out)  # what the trainers read
    assert data.width == meta["latent_width"] and data.batch(np.array([2, 0]))[0] == [
        caps[0][0],
        caps[2][0],
    ]
    assert "is complete" in _cli(*asm, "--rows", "3").stdout


def test_bad_archives_are_refused(work, tiny_vlm_with_processor):  # noqa: F811
    tmp, w, _ = work
    _tar(w / "tars" / "a.tar", [("p", "ok", 1)], extra=[("q.txt", b"caption without an image")])
    r = _parts(tmp, w, tiny_vlm_with_processor)
    assert r.returncode != 0 and "unpaired members" in r.stderr
    _tar(w / "tars" / "a.tar", [("p", "   ", 1)])
    r = _parts(tmp, w, tiny_vlm_with_processor)
    assert r.returncode != 0 and "empty caption" in r.stderr
    (w / "tars" / "a.tar").unlink()
    r = _parts(tmp, w, tiny_vlm_with_processor)
    assert r.returncode != 0 and "no --repo" in r.stderr
    asm = _cli(
        "assemble",
        "--tar-list",
        str(tmp / "tars.txt"),
        "--work",
        str(w),
        "--out",
        str(tmp / "d"),
        "--dataset",
        "x",
    )
    assert asm.returncode != 0 and "part is not finished" in asm.stderr
