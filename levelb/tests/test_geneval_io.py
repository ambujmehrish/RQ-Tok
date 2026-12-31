"""levelb.geneval_io: prompt directory, export in the evaluator's layout, summary."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest
from PIL import Image

from levelb import geneval_io as gi
from levelb.sample import caption_prompts

META = [
    {
        "tag": "single_object",
        "include": [{"class": "bench", "count": 1}],
        "prompt": "a photo of a bench",
    },
    {
        "tag": "two_object",
        "include": [{"class": "cow", "count": 1}],
        "prompt": "a photo of a cow and a cat",
    },
    {
        "tag": "counting",
        "include": [{"class": "dog", "count": 3}],
        "prompt": "a photo of three dogs",
    },
]


@pytest.fixture()
def prompts_dir(tmp_path):
    src = tmp_path / "evaluation_metadata.jsonl"
    src.write_text("\n".join(json.dumps(m) for m in META) + "\n")
    with pytest.raises(SystemExit, match="expected 553"):
        gi.main(["prompts", "--metadata", str(src), "--out", str(tmp_path / "x")])
    out = tmp_path / "prompts"
    gi.main(["prompts", "--metadata", str(src), "--out", str(out), "--expect", "3"])
    return out


def _sample_set(tmp_path, prompts_dir, nshards=2):
    """What levelb.sample writes for --n 12 on the prompt directory (images are noise)."""
    rows, prompts = caption_prompts(prompts_dir, "all", 12)
    images = np.random.default_rng(0).integers(0, 255, (12, 16, 16, 3), np.uint8)
    folder = tmp_path / "samples"
    folder.mkdir()
    for k in range(nshards):
        a, b = k * 12 // nshards, (k + 1) * 12 // nshards
        np.savez(folder / f"shard{k:02d}of{nshards:02d}.npz", arr_0=images[a:b], labels=rows[a:b])
        (folder / f"shard{k:02d}of{nshards:02d}.json").write_text(
            json.dumps({"prompts": prompts[a:b]})
        )
    return folder, rows, images


def test_prompt_directory_feeds_the_sampler(prompts_dir):
    meta = json.loads((prompts_dir / "meta.json").read_text())
    assert meta["rows"] == 12 and meta["prompts"] == "captions" and meta["latent_width"] == 2048
    rows, prompts = caption_prompts(prompts_dir, "all", 12)
    assert sorted(rows.tolist()) == list(range(12))
    assert all(p == META[int(r) // 4]["prompt"] for r, p in zip(rows, prompts, strict=True))


def test_export_layout(prompts_dir, tmp_path):
    folder, rows, images = _sample_set(tmp_path, prompts_dir)
    out = tmp_path / "geneval"
    gi.main(["export", "--samples", str(folder), "--prompts", str(prompts_dir), "--out", str(out)])
    assert sorted(p.name for p in out.iterdir()) == ["00000", "00001", "00002"]
    for idx in range(3):
        assert json.loads((out / f"{idx:05d}" / "metadata.jsonl").read_text()) == META[idx]
        names = sorted(p.name for p in (out / f"{idx:05d}" / "samples").iterdir())
        assert names == ["00000.png", "00001.png", "00002.png", "00003.png"]
        for k in range(4):  # the image generated for row 4 * idx + k, losslessly
            pos = rows.tolist().index(4 * idx + k)
            got = np.asarray(Image.open(out / f"{idx:05d}" / "samples" / f"{k:05d}.png"))
            assert np.array_equal(got, images[pos])
    # the merged file of the scoring job is read when present (shard copies are removed then)
    np.savez(folder / "samples_12.npz", arr_0=images, labels=rows)
    for p in folder.glob("shard*.npz"):
        p.unlink()
    gi.main(
        [
            "export",
            "--samples",
            str(folder),
            "--prompts",
            str(prompts_dir),
            "--out",
            str(tmp_path / "g2"),
        ]
    )
    a = np.asarray(Image.open(out / "00002" / "samples" / "00003.png"))
    assert np.array_equal(
        a, np.asarray(Image.open(tmp_path / "g2" / "00002" / "samples" / "00003.png"))
    )
    with pytest.raises(SystemExit, match="exists"):
        gi.main(
            ["export", "--samples", str(folder), "--prompts", str(prompts_dir), "--out", str(out)]
        )


def test_export_refuses_wrong_sets(prompts_dir, tmp_path):
    folder, rows, images = _sample_set(tmp_path, prompts_dir, nshards=1)
    args = ["export", "--samples", str(folder), "--prompts", str(prompts_dir), "--out"]
    np.savez(folder / "shard00of01.npz", arr_0=images[:8], labels=rows[:8])
    with pytest.raises(SystemExit, match="expected 12"):
        gi.main([*args, str(tmp_path / "a")])
    twice = rows.copy()
    twice[1] = twice[0]
    np.savez(folder / "shard00of01.npz", arr_0=images, labels=twice)
    with pytest.raises(SystemExit, match="exactly once"):
        gi.main([*args, str(tmp_path / "b")])
    np.savez(folder / "shard00of01.npz", arr_0=images, labels=rows)
    (folder / "shard00of01.json").write_text(json.dumps({"prompts": ["something else"] * 12}))
    with pytest.raises(SystemExit, match="recorded prompts differ"):
        gi.main([*args, str(tmp_path / "c")])


def test_summarize_matches_the_official_summary(tmp_path):
    rows = []
    for tag, hits in (
        ("single_object", [1, 1, 1, 0]),
        ("counting", [0, 0, 1, 0]),
        ("colors", [1, 1]),
    ):
        for i, h in enumerate(hits):
            rows.append(
                {"tag": tag, "correct": bool(h), "metadata": json.dumps({"t": tag, "i": i // 2})}
            )
    res, summ, out = tmp_path / "results.jsonl", tmp_path / "summary.txt", tmp_path / "m.json"
    res.write_text("\n".join(json.dumps(r) for r in rows))
    overall = (0.75 + 0.25 + 1.0) / 3
    summ.write_text(f"Summary\n=======\nOverall score (avg. over tasks): {overall:.5f}\n")
    gi.main(["summarize", "--results", str(res), "--summary", str(summ), "--out", str(out)])
    got = json.loads(out.read_text())
    assert got["geneval_overall"] == pytest.approx(overall)
    assert got["geneval_tasks"] == {"single_object": 0.75, "counting": 0.25, "colors": 1.0}
    assert got["images"] == 10 and got["correct_images"] == pytest.approx(0.6)
    summ.write_text("Overall score (avg. over tasks): 0.12345\n")
    with pytest.raises(SystemExit, match="does not match"):
        gi.main(["summarize", "--results", str(res), "--summary", str(summ), "--out", str(out)])


def test_runs_on_the_evaluators_python():
    """The module runs inside the GenEval environment, which is Python 3.9."""
    import ast
    import pathlib

    src = pathlib.Path(gi.__file__).read_text()
    tree = ast.parse(src, feature_version=(3, 9))
    assert src.startswith("#!/usr/bin/env python3") and "from __future__ import annotations" in src
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert not any(k.arg == "strict" for c in calls for k in c.keywords)  # zip(strict=) is 3.10
    imports = {
        a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    }
    imports |= {
        n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module
    }
    assert imports <= {"__future__", "argparse", "json", "pathlib", "re", "numpy", "PIL"}


def test_validation_prompts_are_checked_against_the_test_prompts(tmp_path):
    """The committed validation set: 100 prompts for each of three tasks, no duplicates; the
    builder refuses a set that shares a prompt with the file it must be disjoint from."""
    val = pathlib.Path(gi.__file__).parent / "data_lists" / "geneval_val_metadata.jsonl"
    meta = gi.read_metadata(val)
    tags = [m["tag"] for m in meta]
    assert {t: tags.count(t) for t in set(tags)} == {
        "two_object": 100, "position": 100, "color_attr": 100}  # fmt: skip
    assert len({m["prompt"] for m in meta}) == 300
    other = tmp_path / "test.jsonl"
    other.write_text(json.dumps({"tag": "position", "prompt": "a photo of a dog left of a cup"}))
    gi.build_prompts(str(val), str(tmp_path / "ok"), 2048, expect=300, disjoint_from=str(other))
    assert json.loads((tmp_path / "ok" / "meta.json").read_text())["rows"] == 1200
    other.write_text(json.dumps({"tag": "x", "prompt": meta[7]["prompt"].upper()}))
    with pytest.raises(SystemExit, match="1 prompts are also in"):
        gi.build_prompts(str(val), str(tmp_path / "no"), 2048, expect=300, disjoint_from=str(other))
