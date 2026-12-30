"""levelb.t2i_evalsets: COCO-30k, MJHQ-30K and DPG-Bench prompt directories, DPG export."""
# ruff: noqa: E501

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from levelb import t2i_evalsets as te
from levelb.precompute import _decode_crop
from levelb.sample import caption_prompts

from .test_precompute import _jpeg


def _zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, blob in files.items():
            z.writestr(name, blob)


def test_coco30k(tmp_path):
    ids = [9, 42, 139, 285, 632, 724, 776, 785]
    blobs = {i: _jpeg(280 + i % 50, 300, seed=i) for i in ids}
    _zip(
        tmp_path / "val2014.zip",
        {f"val2014/COCO_val2014_{i:012d}.jpg": b for i, b in blobs.items()},
    )
    ann = {
        "images": [{"id": i, "file_name": f"COCO_val2014_{i:012d}.jpg"} for i in reversed(ids)],
        "annotations": [
            {"id": 1000 * i + k, "image_id": i, "caption": f"image {i}  caption {k}\n"}
            for i in ids
            for k in range(5)
        ],
    }
    (tmp_path / "caps.json").write_text(json.dumps(ann))
    base = [
        "coco30k",
        "--zip",
        str(tmp_path / "val2014.zip"),
        "--captions",
        str(tmp_path / "caps.json"),
        "--workers",
        "2",
    ]
    with pytest.raises(SystemExit, match="expected val2014"):
        te.main([*base, "--out", str(tmp_path / "x")])
    out = tmp_path / "coco30k"
    te.main([*base, "--out", str(out), "--n", "5", "--expect-images", "8"])
    picked = np.load(out / "image_ids.npy").tolist()
    assert len(set(picked)) == 5 and picked == sorted(picked) and set(picked) < set(ids)
    caps = json.loads((out / "captions.json").read_text())
    for i, c in zip(
        picked, caps, strict=True
    ):  # one of the image's own captions, whitespace joined
        assert len(c) == 1 and c[0] in {f"image {i} caption {k}" for k in range(5)}
    assert len({c[0].split()[-1] for c in caps}) > 1  # not always the first caption
    ref = np.load(out / "ref_5.npz")["arr_0"]
    assert ref.shape == (5, 256, 256, 3) and ref.dtype == np.uint8
    for row, i in enumerate(picked):  # the reference is these images, in prompt order
        assert np.array_equal(ref[row], _decode_crop(blobs[i]))
    meta = json.loads((out / "meta.json").read_text())
    assert meta["rows"] == 5 and meta["prompts"] == "captions" and meta["latent_width"] == 2048
    rows, prompts = caption_prompts(out, "all", 5)  # what the sampler will ask for
    assert sorted(rows.tolist()) == [0, 1, 2, 3, 4] and prompts == [caps[int(r)][0] for r in rows]
    again = tmp_path / "again"
    te.main([*base, "--out", str(again), "--n", "5", "--expect-images", "8"])
    assert (again / "captions.json").read_text() == (
        out / "captions.json"
    ).read_text()  # fixed draw
    _zip(
        tmp_path / "val2014.zip", {f"val2014/COCO_val2014_{i:012d}.jpg": blobs[i] for i in ids[:3]}
    )
    with pytest.raises(SystemExit, match="images missing"):
        te.main([*base, "--out", str(tmp_path / "y"), "--n", "5", "--expect-images", "8"])


def test_mjhq(tmp_path):
    meta = {
        "ff01": {"category": "food", "prompt": "a  bowl of ramen"},
        "0a3c": {"category": "animals", "prompt": "a jaguar, v 5"},
        "77aa": {"category": "art", "prompt": "an ink painting"},
    }
    blobs = {k: _jpeg(270, 300, seed=n) for n, k in enumerate(meta)}
    (tmp_path / "meta_data.json").write_text(json.dumps(meta))
    _zip(
        tmp_path / "imgs.zip",
        {"animals/": b"", **{f"{v['category']}/{k}.jpg": blobs[k] for k, v in meta.items()}},
    )
    base = [
        "mjhq",
        "--zip",
        str(tmp_path / "imgs.zip"),
        "--meta",
        str(tmp_path / "meta_data.json"),
        "--workers",
        "2",
    ]
    with pytest.raises(SystemExit, match="expected 30000"):
        te.main([*base, "--out", str(tmp_path / "x")])
    out = tmp_path / "mjhq"
    te.main([*base, "--out", str(out), "--expect", "3"])
    assert json.loads((out / "image_ids.json").read_text()) == ["0a3c", "77aa", "ff01"]
    assert json.loads((out / "captions.json").read_text()) == [
        ["a jaguar, v 5"],
        ["an ink painting"],
        ["a bowl of ramen"],
    ]
    ref = np.load(out / "ref_3.npz")["arr_0"]
    for row, k in enumerate(["0a3c", "77aa", "ff01"]):
        assert np.array_equal(ref[row], _decode_crop(blobs[k]))
    assert json.loads((out / "meta.json").read_text())["categories"] == ["animals", "art", "food"]
    _zip(tmp_path / "imgs.zip", {"food/ff01.jpg": blobs["ff01"]})
    with pytest.raises(SystemExit, match="missing"):
        te.main([*base, "--out", str(tmp_path / "y"), "--expect", "3"])


def test_dpg_prompts_export_and_summary(tmp_path):
    src = tmp_path / "prompts"
    src.mkdir()
    texts = {
        "partiprompts97": "a red cube\non a blue sphere",
        "COCOval2014000000001": "two dogs",
        "midjourney3": "a castle",
    }
    for stem, t in texts.items():
        (src / f"{stem}.txt").write_text(t)
    with pytest.raises(SystemExit, match="expected 1065"):
        te.main(["dpg-prompts", "--prompts", str(src), "--out", str(tmp_path / "x")])
    pd = tmp_path / "dpg"
    te.main(["dpg-prompts", "--prompts", str(src), "--out", str(pd), "--expect", "3"])
    stems = json.loads((pd / "dpg_files.json").read_text())
    assert stems == sorted(texts)
    caps = json.loads((pd / "captions.json").read_text())
    assert len(caps) == 12 and caps[8:12] == [["a red cube on a blue sphere"]] * 4

    rows, prompts = caption_prompts(pd, "all", 12)  # the sampler's (shuffled) order
    images = np.random.default_rng(1).integers(0, 255, (12, 16, 16, 3), np.uint8)
    folder = tmp_path / "samples"
    folder.mkdir()
    for k, (a, b) in enumerate(((0, 5), (5, 12))):
        np.savez(folder / f"shard{k:02d}of02.npz", arr_0=images[a:b], labels=rows[a:b])
        (folder / f"shard{k:02d}of02.json").write_text(json.dumps({"prompts": prompts[a:b]}))
    grids = tmp_path / "grids"
    te.main(["dpg-export", "--samples", str(folder), "--prompts", str(pd), "--out", str(grids)])
    assert sorted(p.name for p in grids.iterdir()) == [f"{s}.png" for s in stems]
    at = {int(r): i for i, r in enumerate(rows)}
    for idx, stem in enumerate(stems):
        g = np.asarray(Image.open(grids / f"{stem}.png"))
        assert g.shape == (32, 32, 3)
        tiles = [g[:16, :16], g[:16, 16:], g[16:, :16], g[16:, 16:]]  # as ELLA's scorer cuts them
        for k, tile in enumerate(tiles):
            assert np.array_equal(tile, images[at[idx * 4 + k]])
    with pytest.raises(SystemExit, match="exists"):
        te.main(["dpg-export", "--samples", str(folder), "--prompts", str(pd), "--out", str(grids)])
    (folder / "shard00of02.json").write_text(json.dumps({"prompts": ["x"] * 5}))
    with pytest.raises(SystemExit, match="recorded prompts differ"):
        te.main(
            [
                "dpg-export",
                "--samples",
                str(folder),
                "--prompts",
                str(pd),
                "--out",
                str(tmp_path / "g2"),
            ]
        )

    res = tmp_path / "results.txt"
    res.write_text("".join(f"p{i}.png, 0.5\n" for i in range(1064)) + "DPG-Bench score: 71.25\n")
    te.main(
        ["dpg-summarize", "--results", str(res), "--tile", "256", "--out", str(tmp_path / "m.json")]
    )
    m = json.loads((tmp_path / "m.json").read_text())
    assert m["dpg_bench"] == 71.25 and m["grids_scored"] == 1064 and m["tile_px"] == 256
    res.write_text("".join(f"p{i}.png, 0.5\n" for i in range(900)) + "DPG-Bench score: 71.25\n")
    with pytest.raises(SystemExit, match="900 grids scored"):
        te.main(
            [
                "dpg-summarize",
                "--results",
                str(res),
                "--tile",
                "256",
                "--out",
                str(tmp_path / "m2.json"),
            ]
        )
