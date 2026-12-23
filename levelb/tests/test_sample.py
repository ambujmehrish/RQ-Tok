"""levelb.sample end to end on tiny upstream-class Qwen + tiny FLUX (code test only)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import torch

from levelb import bifrost_build as bb
from levelb import controlnet_build as cb
from levelb.flux_text import bf16_bits, encode
from levelb.sample import mar_decode, merge

from .test_bifrost_build import HIDDEN, tiny_vlm  # noqa: F401  (fixture)
from .test_controlnet import tiny_flux, transformer  # noqa: F401  (fixtures)


def _setup(tmp, vlm, flux, tr):
    data = tmp / "data"
    data.mkdir()
    names = [f"class {i}" for i in range(1000)]
    (data / "class_names.json").write_text(json.dumps(names))
    t5, pooled = encode(flux, names, device="cpu", batch=250)
    np.save(data / "flux_t5.npy", bf16_bits(t5))
    np.save(data / "flux_pooled.npy", bf16_bits(pooled))
    (data / "meta.json").write_text(json.dumps({"rows": 1, "latent_width": HIDDEN}))

    model = bb.build_model(vlm, inner_dim=HIDDEN)
    bb.set_trainable(model)
    branch = tmp / "branch.pt"
    torch.save({n: p.detach() for n, p in model.named_parameters() if p.requires_grad}, branch)

    cdir = tmp / "cn"
    cdir.mkdir()
    cn = cb.build_controlnet(tr, HIDDEN, num_double=1, num_single=1)
    torch.save(cn.state_dict(), cdir / "final_controlnet.pt")
    (cdir / "config.json").write_text(json.dumps({"num_double": 1, "num_single": 1}))
    return data, branch, cdir / "final_controlnet.pt"


def _run(data, branch, cn, vlm, flux, out, seed=0):
    cmd = [
        sys.executable,
        "-m",
        "levelb.sample",
        "--arm",
        "bifrost",
        "--branch",
        str(branch),
        "--controlnet",
        str(cn),
        "--data",
        str(data),
        "--vlm",
        vlm,
        "--flux",
        flux,
        "--n",
        "3",
        "--seed",
        str(seed),
        "--batch",
        "2",
        "--steps",
        "2",
        "--res",
        "32",
        "--device",
        "cpu",
        "--out",
        str(out),
    ]
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def test_mar_reveals_one_token_per_step(tiny_vlm):  # noqa: F811
    model = bb.build_model(tiny_vlm, inner_dim=HIDDEN).float().eval()
    conv = bb.make_conversation()
    tokens, revealed = mar_decode(model, conv, ["tench", "goldfish"], np_seed=0)
    assert revealed == [1] * bb.NUM_TOKENS
    assert tokens.shape == (2, bb.NUM_TOKENS, HIDDEN)
    # every position was written: no mask token left anywhere
    assert not torch.isclose(tokens, model.mask_token.expand_as(tokens)).all(-1).any()


def test_sample_end_to_end_and_reproducible(tiny_vlm, tiny_flux, transformer, tmp_path):  # noqa: F811
    data, branch, cn = _setup(tmp_path, tiny_vlm, tiny_flux, transformer)
    a, b = tmp_path / "a", tmp_path / "b"
    _run(data, branch, cn, tiny_vlm, tiny_flux, a)
    _run(data, branch, cn, tiny_vlm, tiny_flux, b)
    za, zb = np.load(a / "shard00of01.npz"), np.load(b / "shard00of01.npz")
    assert za["arr_0"].shape == (3, 32, 32, 3) and za["arr_0"].dtype == np.uint8
    assert np.array_equal(za["arr_0"], zb["arr_0"])  # same seed
    assert za["labels"].tolist() == np.random.default_rng(0).integers(0, 1000, 3).tolist()
    path = merge(str(a), nshards=1, n=3)
    assert np.load(path)["arr_0"].shape[0] == 3


def _adarq_setup(tmp, vlm):
    from levelb import adarq_model as am
    from levelb import adarq_tokenizer as at

    q = at.make_quantizer(HIDDEN, 16, 4, tau=0.5, adaptive=True)
    tok = tmp / "tok"
    tok.mkdir()
    torch.save(
        {
            "state_dict": q.state_dict(),
            "tau": 0.5,
            "res_rms": 0.1,
            "codebook_size": 16,
            "max_depth": 4,
            "width": HIDDEN,
        },
        tok / "tokenizer.pt",
    )
    books, rms, _, _ = at.load_books(str(tok / "tokenizer.pt"))
    model = bb.build_model(vlm, inner_dim=HIDDEN)
    heads = am.AdaRQHeads(HIDDEN, books, rms, flow_width=32, flow_depth=2)
    am.set_trainable_adarq(model, heads)
    run = tmp / "adarq"
    run.mkdir()
    torch.save(
        {n: p.detach() for n, p in model.named_parameters() if p.requires_grad},
        run / "final_trainable.pt",
    )
    torch.save(heads.state_dict(), run / "final_heads.pt")
    (run / "config.json").write_text(json.dumps({"flow_width": 32, "flow_depth": 2}))
    return tok, run


def test_adarq_sample_end_to_end(tiny_vlm, tiny_flux, transformer, tmp_path):  # noqa: F811
    data, _, cn = _setup(tmp_path, tiny_vlm, tiny_flux, transformer)
    tok, run = _adarq_setup(tmp_path, tiny_vlm)
    out = tmp_path / "s"
    cmd = [
        sys.executable,
        "-m",
        "levelb.sample",
        "--arm",
        "adarq",
        "--branch",
        str(run / "final_trainable.pt"),
        "--heads",
        str(run / "final_heads.pt"),
        "--tok",
        str(tok),
        "--controlnet",
        str(cn),
        "--data",
        str(data),
        "--vlm",
        tiny_vlm,
        "--flux",
        tiny_flux,
        "--n",
        "3",
        "--seed",
        "0",
        "--batch",
        "2",
        "--steps",
        "2",
        "--flow-steps",
        "2",
        "--res",
        "32",
        "--device",
        "cpu",
        "--out",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    z = np.load(out / "shard00of01.npz")
    meta = json.loads((out / "shard00of01.json").read_text())
    assert z["arr_0"].shape == (3, 32, 32, 3)
    assert 1.0 <= meta["mean_depth"] <= 4.0


def test_flux_only_arm(tiny_flux, tmp_path):  # noqa: F811
    """--arm flux: the backbone alone with the same class prompts, seeds and class draw;
    no MLLM or ControlNet is needed or loaded."""
    data = tmp_path / "data"
    data.mkdir()
    names = [f"class {i}" for i in range(1000)]
    (data / "class_names.json").write_text(json.dumps(names))
    t5, pooled = encode(tiny_flux, names, device="cpu", batch=250)
    np.save(data / "flux_t5.npy", bf16_bits(t5))
    np.save(data / "flux_pooled.npy", bf16_bits(pooled))
    (data / "meta.json").write_text(json.dumps({"rows": 1, "latent_width": HIDDEN}))
    outs = []
    for name in ("a", "b"):
        out = tmp_path / name
        subprocess.run(
            [
                sys.executable,
                "-m",
                "levelb.sample",
                "--arm",
                "flux",
                "--data",
                str(data),
                "--flux",
                tiny_flux,
                "--n",
                "3",
                "--seed",
                "0",
                "--batch",
                "2",
                "--steps",
                "2",
                "--res",
                "32",
                "--device",
                "cpu",
                "--out",
                str(out),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        outs.append(np.load(out / "shard00of01.npz"))
    assert outs[0]["arr_0"].shape == (3, 32, 32, 3)
    assert np.array_equal(outs[0]["arr_0"], outs[1]["arr_0"])
    assert outs[0]["labels"].tolist() == np.random.default_rng(0).integers(0, 1000, 3).tolist()


def test_random_other_classes_never_returns_own_class():
    from levelb.sample import random_other_classes

    names = [f"c{i}" for i in range(10)]
    labels = np.arange(10).repeat(50)
    neg = random_other_classes(names, labels, np.random.default_rng(0))
    assert len(neg) == 500 and all(n != names[c] for n, c in zip(neg, labels, strict=True))
    assert len(set(neg)) == 10  # all classes are drawn


def test_adarq_independent_condition_guidance(tiny_vlm, tiny_flux, transformer, tmp_path):  # noqa: F811
    """--neg-prompt random-class with a guidance weight: runs, and logs the code
    distributions' information per decoding step and level."""
    data, _, cn = _setup(tmp_path, tiny_vlm, tiny_flux, transformer)
    tok, run = _adarq_setup(tmp_path, tiny_vlm)
    out = tmp_path / "g"
    cmd = [
        sys.executable,
        "-m",
        "levelb.sample",
        "--arm",
        "adarq",
        "--branch",
        str(run / "final_trainable.pt"),
        "--heads",
        str(run / "final_heads.pt"),
        "--tok",
        str(tok),
        "--controlnet",
        str(cn),
        "--data",
        str(data),
        "--vlm",
        tiny_vlm,
        "--flux",
        tiny_flux,
        "--n",
        "3",
        "--seed",
        "0",
        "--batch",
        "2",
        "--steps",
        "2",
        "--flow-steps",
        "2",
        "--res",
        "32",
        "--device",
        "cpu",
        "--out",
        str(out),
        "--neg-prompt",
        "random-class",
        "--cfg-weight",
        "2.0",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    meta = json.loads((out / "shard00of01.json").read_text())
    info = meta["code_info_nats"]
    kl, n = np.array(info["kl"]), np.array(info["n"])
    assert kl.shape == (bb.NUM_TOKENS, 4) and n.shape == kl.shape
    assert (n[:, 0] == 3).all()  # level 1: every patch, once
    assert (kl >= -1e-4).all() and np.isfinite(np.array(info["ent_used"])).all()
    assert (np.array(info["ent_cond"]) <= np.log(16) + 1e-3).all()  # K = 16 codes


def test_bifrost_token_noise_is_applied_and_seeded(tiny_vlm):  # noqa: F811
    """Checked on the tokens: the tiny ControlNet starts with zero output layers, so
    images cannot show it."""
    model = bb.build_model(tiny_vlm, inner_dim=HIDDEN).float().eval()
    conv = bb.make_conversation()

    def run(noise, seed=0):
        g = torch.Generator().manual_seed(seed)
        return mar_decode(
            model, conv, ["tench", "goldfish"], np_seed=0, token_noise=noise, generator=g
        )[0]

    plain, noisy = run(0.0), run(0.5)
    assert torch.equal(plain, run(0.0))  # the noise option leaves the default path unchanged
    assert not torch.allclose(plain, noisy)
    assert torch.equal(noisy, run(0.5))  # seeded
    assert not torch.equal(noisy, run(0.5, seed=1))


def test_bifrost_random_class_guidance(tiny_vlm):  # noqa: F811
    """mar_decode with a negative-prompt function: weight 1 is unguided whatever the
    negatives are; weight 2 changes the tokens and is reproducible."""
    from levelb.sample import random_other_classes

    model = bb.build_model(tiny_vlm, inner_dim=HIDDEN).float().eval()
    conv = bb.make_conversation()
    names = [f"class {i}" for i in range(20)]
    labels = np.array([3, 7])
    prompts = [names[c] for c in labels]

    def run(weight, seed=0, guided=True):
        rng = np.random.default_rng(seed)
        neg = (lambda: random_other_classes(names, labels, rng)) if guided else None
        return mar_decode(model, conv, prompts, cfg_weight=weight, np_seed=0, neg_fn=neg)[0]

    plain = run(1.0, guided=False)
    assert torch.allclose(run(1.0), plain, atol=1e-4)  # weight 1: the negative branch cancels
    guided = run(2.0)
    assert not torch.allclose(guided, plain, atol=1e-4)
    assert torch.equal(guided, run(2.0))


def test_anchor_mix_endpoints(tiny_vlm, tmp_path):  # noqa: F811
    """anchor=(Bifrost-1 model, beta): beta 0 is Bifrost-1's own decoding, beta 1 is this
    arm's own decoding."""
    from levelb import adarq_model as am
    from levelb import adarq_tokenizer as at
    from levelb.sample import mar_decode_adarq

    torch.manual_seed(0)
    model_a = bb.build_model(tiny_vlm, inner_dim=HIDDEN).float().eval()
    torch.manual_seed(1)
    model_b = bb.build_model(tiny_vlm, inner_dim=HIDDEN).float().eval()
    with torch.no_grad():  # two different trained states: mask token, positions, head
        for p in (model_b.mask_token, model_b.learnable_pos_emb, model_b.vision_head.weight):
            p.add_(0.3 * torch.randn_like(p))
    q = at.make_quantizer(HIDDEN, 16, 4, tau=0.5, adaptive=True)
    books = torch.stack([q._book(k).embed.detach().clone() for k in range(4)])
    heads = am.AdaRQHeads(HIDDEN, books, res_rms=0.1, flow_width=32, flow_depth=2).eval()
    conv = bb.make_conversation()
    prompts = ["tench", "goldfish"]

    def run(anchor):
        gens = {n: torch.Generator().manual_seed(i) for i, n in enumerate(("code", "halt", "res"))}
        return mar_decode_adarq(
            model_a, heads, conv, prompts, np_seed=0, flow_steps=2, generator=gens, anchor=anchor
        )[0]

    own = run(None)
    assert torch.allclose(run((model_b, 1.0)), own, atol=1e-5)
    bifrost = mar_decode(model_b, conv, prompts, np_seed=0)[0]
    assert torch.allclose(run((model_b, 0.0)), bifrost, atol=1e-4)
    mid = run((model_b, 0.5))
    assert not torch.allclose(mid, own, atol=1e-3) and not torch.allclose(mid, bifrost, atol=1e-3)


def test_adarq_residual_temperature_cli(tiny_vlm, tiny_flux, transformer, tmp_path):  # noqa: F811
    data, _, cn = _setup(tmp_path, tiny_vlm, tiny_flux, transformer)
    tok, run = _adarq_setup(tmp_path, tiny_vlm)
    for beta in ("0", "0.5"):
        out = tmp_path / f"t{beta}"
        cmd = [sys.executable, "-m", "levelb.sample", "--arm", "adarq",
               "--branch", str(run / "final_trainable.pt"), "--heads", str(run / "final_heads.pt"),
               "--tok", str(tok), "--controlnet", str(cn), "--data", str(data), "--vlm", tiny_vlm,
               "--flux", tiny_flux, "--n", "2", "--seed", "0", "--batch", "2", "--steps", "2",
               "--flow-steps", "2", "--res", "32", "--device", "cpu", "--out", str(out),
               "--greedy-codes", "--null-denoise", "--res-beta", beta,
               "--neg-prompt", "random-class", "--cfg-weight", "2.0"]  # fmt: skip
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        meta = json.loads((out / "shard00of01.json").read_text())
        assert meta["res_beta"] == float(beta) and meta["null_denoise"] is True
        assert np.load(out / "shard00of01.npz")["arr_0"].shape == (2, 32, 32, 3)


def test_no_codes_head_through_the_sampler_cli(tiny_vlm, tiny_flux, transformer, tmp_path):  # noqa: F811
    """The "why codes?" run's settings end to end: a codes_off run dir (its own flow scale
    in config.json), guidance and residual temperature, x-parameterised head."""
    data, _, cn = _setup(tmp_path, tiny_vlm, tiny_flux, transformer)
    tok, run = _adarq_setup(tmp_path, tiny_vlm)
    from levelb import adarq_model as am
    from levelb import adarq_tokenizer as at

    books, _, _, _ = at.load_books(str(tok / "tokenizer.pt"))
    heads = am.AdaRQHeads(HIDDEN, books, 2.0, flow_width=HIDDEN, flow_depth=1, flow_param="x")
    torch.save(heads.state_dict(), run / "final_heads.pt")
    (run / "config.json").write_text(json.dumps({"flow_width": HIDDEN, "flow_depth": 1,
                                                 "flow_param": "x", "codes_off": True,
                                                 "res_rms": 2.0}))  # fmt: skip
    out = tmp_path / "nc"
    cmd = [sys.executable, "-m", "levelb.sample", "--arm", "adarq",
           "--branch", str(run / "final_trainable.pt"), "--heads", str(run / "final_heads.pt"),
           "--tok", str(tok), "--controlnet", str(cn), "--data", str(data), "--vlm", tiny_vlm,
           "--flux", tiny_flux, "--n", "2", "--seed", "0", "--batch", "2", "--steps", "2",
           "--flow-steps", "2", "--res", "32", "--device", "cpu", "--out", str(out),
           "--greedy-codes", "--res-beta", "0.25", "--residual-scale", "1.0",
           "--neg-prompt", "random-class", "--cfg-weight", "2.0"]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    meta = json.loads((out / "shard00of01.json").read_text())
    assert meta["mean_depth"] == 0.0
    assert np.load(out / "shard00of01.npz")["arr_0"].shape == (2, 32, 32, 3)


def _cosine_schedule(steps: int, n: int) -> list[int]:
    """Tokens revealed per step by MAR's cosine schedule (the rule in ``mar_decode``)."""
    left, out = n, []
    for step in range(steps):
        keep = int(np.floor(n * np.cos(np.pi / 2.0 * (step + 1) / steps)))
        keep = max(1, min(left - 1, keep))
        out.append(left if step == steps - 1 else left - keep)
        left = keep
    return out


def test_fewer_decoding_steps(tiny_vlm):  # noqa: F811
    """--mar-steps: the cosine schedule with several tokens per step; every token written
    exactly once; each image decoded independently of its batch mates; guidance weight 1
    cancels the negative half."""
    import pytest

    torch.manual_seed(0)
    model = bb.build_model(tiny_vlm, inner_dim=HIDDEN).float().eval()
    with torch.no_grad():  # a trained-like state: distinct mask token and positions
        for p in (model.mask_token, model.learnable_pos_emb):
            p.add_(0.3 * torch.randn_like(p))
    conv = bb.make_conversation()
    prompts = ["class 3", "class 7"]
    for steps in (1, 8, 16, bb.NUM_TOKENS):
        tokens, revealed = mar_decode(model, conv, prompts, np_seed=0, mar_steps=steps)
        assert revealed == _cosine_schedule(steps, bb.NUM_TOKENS), steps
        assert len(revealed) == steps and sum(revealed) == bb.NUM_TOKENS
        assert not torch.isclose(tokens, model.mask_token.expand_as(tokens)).all(-1).any()
    assert _cosine_schedule(bb.NUM_TOKENS, bb.NUM_TOKENS) == [1] * bb.NUM_TOKENS
    assert max(_cosine_schedule(8, bb.NUM_TOKENS)) > 1
    # the default is one token per step
    full = mar_decode(model, conv, prompts, np_seed=0)[0]
    assert torch.equal(full, mar_decode(model, conv, prompts, np_seed=0, mar_steps=64)[0])
    assert not torch.allclose(full, mar_decode(model, conv, prompts, np_seed=0, mar_steps=8)[0])

    negs = ["class 9", "class 4"]

    def run(n_img, weight):
        return mar_decode(model, conv, prompts[:n_img], cfg_weight=weight, np_seed=0,
                          neg_fn=lambda: negs[:n_img], mar_steps=8)[0]  # fmt: skip

    pair, alone = run(2, 2.0), run(1, 2.0)
    # image 0 has the same order and prompts in both calls: its tokens must not depend on
    # how many other images share the batch (rows of several tokens per image, per half)
    assert torch.allclose(pair[0], alone[0], atol=1e-5)
    assert not torch.allclose(pair[0], pair[1], atol=1e-3)
    unguided = mar_decode(model, conv, prompts, np_seed=0, mar_steps=8)[0]
    assert torch.allclose(run(2, 1.0), unguided, atol=1e-4)
    assert not torch.allclose(pair, unguided, atol=1e-3)
    for bad in (0, bb.NUM_TOKENS + 1):
        with pytest.raises(ValueError, match="mar_steps"):
            mar_decode(model, conv, prompts, np_seed=0, mar_steps=bad)


def test_fewer_decoding_steps_adarq(tiny_vlm):  # noqa: F811
    """The AdaRQ loop with several tokens per step: the same schedule, a depth for every
    token, and with the anchor at beta 0 exactly the Bifrost-1 loop's tokens."""
    from levelb import adarq_model as am
    from levelb import adarq_tokenizer as at
    from levelb.sample import mar_decode_adarq

    torch.manual_seed(0)
    model_a = bb.build_model(tiny_vlm, inner_dim=HIDDEN).float().eval()
    torch.manual_seed(1)
    model_b = bb.build_model(tiny_vlm, inner_dim=HIDDEN).float().eval()
    with torch.no_grad():
        for p in (model_b.mask_token, model_b.learnable_pos_emb, model_b.vision_head.weight):
            p.add_(0.3 * torch.randn_like(p))
    q = at.make_quantizer(HIDDEN, 16, 4, tau=0.5, adaptive=True)
    books = torch.stack([q._book(k).embed.detach().clone() for k in range(4)])
    heads = am.AdaRQHeads(HIDDEN, books, res_rms=0.1, flow_width=32, flow_depth=2,
                          flow_param="x").eval()  # fmt: skip
    conv = bb.make_conversation()
    prompts = ["tench", "goldfish", "shark"]

    def run(anchor=None, steps=8, **kw):
        gens = {n: torch.Generator().manual_seed(i) for i, n in enumerate(("code", "halt", "res"))}
        return mar_decode_adarq(model_a, heads, conv, prompts, np_seed=0, flow_steps=2,
                                generator=gens, anchor=anchor, mar_steps=steps, **kw)  # fmt: skip

    info: list = []
    tokens, revealed, depth = run(greedy=True, mean_beta=0.25, mean_draws=2, cfg_weight=2.0,
                                  neg_fn=lambda: ["a", "b", "c"], info=info)  # fmt: skip
    assert revealed == _cosine_schedule(8, bb.NUM_TOKENS) and len(info) == 8
    assert tokens.shape == (3, bb.NUM_TOKENS, HIDDEN) and torch.isfinite(tokens).all()
    assert int(depth.min()) >= 1 and int(depth.max()) <= 4  # every token got its codes
    # the patches counted in the code statistics are the revealed ones, step by step
    assert [int(st["n"][0]) for st in info] == [3 * r for r in revealed]
    bifrost = mar_decode(model_b, conv, prompts, np_seed=0, mar_steps=8)[0]
    assert torch.allclose(run((model_b, 0.0))[0], bifrost, atol=1e-4)
    assert torch.allclose(run((model_b, 1.0))[0], run()[0], atol=1e-5)


def test_mar_steps_cli_records_schedule_and_time(tiny_vlm, tiny_flux, transformer, tmp_path):  # noqa: F811
    data, branch, cn = _setup(tmp_path, tiny_vlm, tiny_flux, transformer)
    tok, run = _adarq_setup(tmp_path, tiny_vlm)
    common = ["--controlnet", str(cn), "--data", str(data), "--vlm", tiny_vlm, "--flux",
              tiny_flux, "--n", "5", "--seed", "0", "--batch", "2", "--steps", "2", "--res", "32",
              "--device", "cpu", "--neg-prompt", "random-class", "--cfg-weight", "2.0"]  # fmt: skip
    arms = {
        "bifrost": ["--branch", str(branch), "--token-noise", "0.33"],
        "adarq": ["--branch", str(run / "final_trainable.pt"), "--heads",
                  str(run / "final_heads.pt"), "--tok", str(tok), "--flow-steps", "2",
                  "--greedy-codes", "--res-beta", "0.5"],
    }  # fmt: skip
    for arm, extra in arms.items():
        for steps in ("8", None):
            out = tmp_path / f"{arm}_{steps}"
            cmd = [sys.executable, "-m", "levelb.sample", "--arm", arm, *extra, *common,
                   "--out", str(out)] + (["--mar-steps", steps] if steps else [])  # fmt: skip
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            meta = json.loads((out / "shard00of01.json").read_text())
            want = _cosine_schedule(int(steps or bb.NUM_TOKENS), bb.NUM_TOKENS)
            assert meta["revealed_per_step"] == want and meta["mar_steps"] == (
                int(steps) if steps else None
            )
            sec = meta["seconds_per_image"]
            assert sec["images"] == 3 and sec["bridge"] > 0 and sec["render"] > 0
            assert np.load(out / "shard00of01.npz")["arr_0"].shape == (5, 32, 32, 3)
            if arm == "adarq":
                assert len(meta["code_info_nats"]["n"]) == len(want)
    bad = subprocess.run([sys.executable, "-m", "levelb.sample", "--arm", "bifrost",
                          *arms["bifrost"], *common, "--out", str(tmp_path / "bad"),
                          "--mar-steps", "65"], capture_output=True, text=True)  # fmt: skip
    assert bad.returncode != 0 and "mar_steps" in bad.stderr
