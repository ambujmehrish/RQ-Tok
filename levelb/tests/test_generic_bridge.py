"""The generic re-implementation of Bifrost-1's bridge (cross-family study) must compute
exactly what upstream's modified Qwen2.5-VL computes, and plug into our pipeline."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
from torch import nn

from levelb import bifrost_build as bb
from levelb import generic_bridge as gb

from .test_controlnet import tiny_flux, transformer  # noqa: F401  (fixtures)

D = 64  # hidden width of the tiny LMs


def _tiny_qwen2(seed=0):
    from transformers import AutoModel, Qwen2Config

    cfg = Qwen2Config(vocab_size=151936, hidden_size=D, intermediate_size=96,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=512)  # fmt: skip
    torch.manual_seed(seed)
    return AutoModel.from_config(cfg).float()


def _perturb_branch(lm: gb.BranchLM):
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for n, p in lm.named_parameters():
            if "vision_branch_" in n:
                p.add_(0.05 * torch.randn(p.shape, generator=g))


def _reference(lm: gb.BranchLM, emb, mask, pos, img):
    """Upstream's computation, literally: every op on the WHOLE sequence with both weight
    sets, mixed by the 0/1 image mask (modeling_qwen2_5_vl.py, eager attention)."""
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    m = img[..., None].float()

    def mix(branch, main, x):
        return branch(x) * m + main(x) * (1 - m)

    h = emb
    b, length, _ = h.shape
    cos, sin = lm.model.rotary_emb(h, pos)
    for layer, br in zip(lm.model.layers, lm.vision_branch_layers, strict=True):
        att = layer.self_attn
        res = h
        x = mix(br.vision_branch_input_layernorm, layer.input_layernorm, h)
        q = (
            mix(br.vision_branch_q_proj, att.q_proj, x)
            .view(b, length, lm.n_heads, -1)
            .transpose(1, 2)
        )
        k = mix(br.vision_branch_k_proj, att.k_proj, x).view(b, length, lm.n_kv, -1).transpose(1, 2)
        v = mix(br.vision_branch_v_proj, att.v_proj, x).view(b, length, lm.n_kv, -1).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        rep = lm.n_heads // lm.n_kv
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        w = q @ k.transpose(2, 3) / math.sqrt(lm.head_dim) + mask
        a = (torch.softmax(w, -1) @ v).transpose(1, 2).reshape(b, length, -1)
        h = res + mix(br.vision_branch_o_proj, att.o_proj, a)
        res = h
        x = mix(br.vision_branch_post_attention_layernorm, layer.post_attention_layernorm, h)
        h = res + mix(br.vision_branch_mlp, layer.mlp, x)
    return mix(lm.vision_branch_norm, lm.model.norm, h)


@pytest.fixture(scope="module")
def conv():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")  # cached; tokenizer only
    return gb.GenericConversation(tok, "<|vision_start|>", 48)


def test_branch_starts_as_copies_of_the_frozen_layers():
    lm = gb.BranchLM(_tiny_qwen2())
    for layer, br in zip(lm.model.layers, lm.vision_branch_layers, strict=True):
        assert torch.equal(br.vision_branch_q_proj.weight, layer.self_attn.q_proj.weight)
        assert br.vision_branch_q_proj.weight.data_ptr() != layer.self_attn.q_proj.weight.data_ptr()
        assert torch.equal(br.vision_branch_mlp.down_proj.weight, layer.mlp.down_proj.weight)
        assert torch.equal(br.vision_branch_input_layernorm.weight, layer.input_layernorm.weight)
    assert torch.equal(lm.vision_branch_norm.weight, lm.model.norm.weight)


def test_split_computation_equals_upstream_mixing(conv):
    lm = gb.BranchLM(_tiny_qwen2()).eval()
    _perturb_branch(lm)
    ids, _, mask, img, pos = conv.t2i_prompt(
        ["tench", "great white shark"], num_visual_gen_tokens=8
    )
    torch.manual_seed(1)
    emb = torch.randn(ids.shape[0], ids.shape[1], D)
    with torch.no_grad():
        got = lm(inputs_embeds=emb, attention_mask=mask, position_ids=pos[:, 0],
                 image_position_mask=img)["hidden_states"]  # fmt: skip
        ref = _reference(lm, emb, mask, pos[:, 0], img)
    keep = mask[:, 0].diagonal(dim1=-2, dim2=-1) == 0  # rows that are not padding
    assert torch.allclose(got[keep], ref[keep], atol=1e-5, rtol=1e-4)


def test_conversation_masks_and_positions(conv):
    ids, labels, mask, img, pos = conv.t2i_prompt(["tench", "a much longer class name here"],
                                                   num_visual_gen_tokens=8)  # fmt: skip
    b, total = ids.shape
    assert total == 48 + 8 and mask.shape == (b, 1, total, total)
    assert img[:, -8:].all() and not img[:, :-8].any()
    allow = mask[:, 0] == 0
    for i in range(b):
        n_pad = int((pos[i, 0, :48] == 0).sum()) - 1  # left padding (positions 0) + first token
        first = n_pad
        assert not allow[i, :, :first].any()  # nobody attends padding
        assert (
            allow[i, first + 3, first : first + 4].all()
            and not allow[i, first + 3, first + 4 :].any()
        )
        assert allow[i, -8:, first:].all()  # image rows see all text and each other
        assert torch.equal(pos[i, 0, first:48], torch.arange(48 - first))
        assert torch.equal(pos[i, 0, 48:], torch.arange(48 - first, 48 - first + 8))
    assert (labels == -100).all()
    text = conv.text("tench")
    assert text.endswith("<|vision_start|>") and "Generate an image of tench" in text
    with pytest.raises(ValueError, match="max_seq_length"):
        conv.t2i_prompt(["word " * 80], num_visual_gen_tokens=8)


def test_generic_bridge_in_our_pipeline(conv, monkeypatch):
    """t2i_flow -> forward (upstream's MSE over all image positions), branch_hidden, the
    MAR decoder and set_trainable all work on the generic model."""
    from levelb.adarq_model import branch_hidden
    from levelb.sample import mar_decode

    monkeypatch.setattr(bb, "NUM_TOKENS", 8)
    model = gb.GenericBridge(_tiny_qwen2(), D, 8).float()
    _perturb_branch(model.vision_language_model)
    counts = bb.set_trainable(model)
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert all("vision_branch_" in n or n.startswith(("vision_head.", "mask_token",
               "learnable_pos_emb")) for n in names)  # fmt: skip
    assert counts["trainable"] < counts["frozen"] + counts["trainable"]
    assert not any(p.requires_grad for p in model.vision_language_model.model.parameters())

    torch.manual_seed(2)
    lat = torch.randn(2, 8, D)
    ar = torch.tensor([[1.0] * 6 + [0.0] * 2, [1.0] * 8])
    flow = bb.t2i_flow(conv, ["tench", "goldfish"], lat, ar)
    out = model(t2i_flow=flow, **bb.forward_kwargs(2))
    h = branch_hidden(model, flow, 2)
    want = nn.functional.mse_loss(model.vision_head(h).float(), lat.float())
    assert torch.allclose(out["loss"], want, atol=1e-6)
    out["loss"].backward()
    assert model.vision_head.weight.grad is not None
    assert (
        model.vision_language_model.vision_branch_layers[0].vision_branch_q_proj.weight.grad
        is not None
    )

    with torch.no_grad():
        tokens, revealed = mar_decode(model, conv, ["tench", "goldfish"], np_seed=0)
    assert tokens.shape == (2, 8, D) and set(revealed) == {1} and torch.isfinite(tokens).all()


def _tiny_internvl(root, seed=3):
    """An InternVL-style checkpoint dir: config with llm_config, LM tensors under
    language_model.model.*, a vision tensor, and a (Qwen) tokenizer."""
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    lm = _tiny_qwen2(seed=seed)
    root.mkdir(parents=True, exist_ok=True)
    cfg = lm.config.to_dict()
    cfg["architectures"] = ["Qwen2ForCausalLM"]
    cfg["_attn_implementation"] = "flash_attention_2"  # as in the real InternVL2.5-1B config
    (root / "config.json").write_text(
        json.dumps({"model_type": "internvl_chat", "llm_config": cfg})
    )
    state = {f"language_model.model.{k}": v.contiguous() for k, v in lm.state_dict().items()}
    state["vision_model.embeddings.patch_embedding.weight"] = torch.zeros(2, 3, 14, 14)
    save_file(state, str(root / "model.safetensors"))
    AutoTokenizer.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct").save_pretrained(root)
    return lm


def test_build_model_dispatches_on_the_checkpoint_type(tmp_path):
    """An InternVL-style checkpoint: its LM is read from the language_model.model.* tensors."""
    root = tmp_path / "tiny_internvl"
    lm = _tiny_internvl(root)
    assert gb.is_generic(str(root)) and not gb.is_generic("Qwen/Qwen2.5-VL-3B-Instruct")
    model = bb.build_model(str(root), inner_dim=D)
    assert isinstance(model, gb.GenericBridge)
    got = model.vision_language_model.model.state_dict()
    ref = {k: v for k, v in lm.state_dict().items() if "rotary" not in k}
    # loaded in bf16, as on the GPU
    assert all(torch.equal(got[k], v.to(got[k].dtype)) for k, v in ref.items())
    conv2 = bb.make_conversation(str(root))
    assert isinstance(conv2, gb.GenericConversation) and conv2.max_seq_length == gb.MAX_SEQ_LEN
    with pytest.raises(ValueError, match="latent width"):
        bb.build_model(str(root), inner_dim=D + 1)
    np.testing.assert_equal(conv2.image_start, "<img>")


def test_pipeline_end_to_end_on_a_generic_backbone(tmp_path):
    """Both arms' trainers and the sampler, through their command lines, on a tiny
    InternVL-style checkpoint (the cross-family study's code path)."""
    import subprocess
    import sys

    from levelb import adarq_tokenizer  # noqa: F401  (module must import)
    from levelb.flux_text import bf16_bits

    from .test_adarq_tokenizer import _latents
    from .test_train_branch import _data

    vlm = tmp_path / "tiny_internvl"
    _tiny_internvl(vlm)
    data = tmp_path / "data"
    data.mkdir()
    _data(data, n=24, width=D)
    np.save(data / "latents_train.npy", bf16_bits(_latents(n=24, width=D)))
    common = ["--vlm", str(vlm), "--processor", str(vlm), "--batch", "4", "--warmup", "2",
              "--epochs", "1", "--save-every", "2", "--eval-every", "2", "--eval-n", "4",
              "--micro-batch", "2", "--device", "cpu"]  # fmt: skip
    r = subprocess.run([sys.executable, "-m", "levelb.train_branch", "--data", str(data),
                        "--out", str(tmp_path / "b"), *common],
                       check=True, capture_output=True, text=True)  # fmt: skip
    assert "finished 5 steps" in r.stdout
    state = torch.load(tmp_path / "b" / "final_trainable.pt")
    assert any("vision_branch_" in k for k in state) and "vision_head.weight" in state

    tok = tmp_path / "tok"
    subprocess.run([sys.executable, "-m", "levelb.adarq_tokenizer", "--data", str(data),
                    "--out", str(tok), "--codebook-size", "16", "--steps", "20",
                    "--images-per-step", "8", "--val-images", "4", "--target-mean-depth", "2.5",
                    "--device", "cpu"], check=True, capture_output=True, text=True)  # fmt: skip
    r = subprocess.run([sys.executable, "-m", "levelb.train_adarq", "--data", str(data),
                        "--tok", str(tok), "--out", str(tmp_path / "a"), "--flow-width", "32",
                        "--flow-depth", "2", *common],
                       check=True, capture_output=True, text=True)  # fmt: skip
    assert "finished 5 steps" in r.stdout


def test_sampler_on_a_generic_backbone(tiny_flux, transformer, tmp_path):  # noqa: F811
    import subprocess
    import sys

    from .test_sample import _adarq_setup, _setup

    vlm = tmp_path / "tiny_internvl"
    _tiny_internvl(vlm)
    data, branch, cn = _setup(tmp_path, str(vlm), tiny_flux, transformer)
    tok, run = _adarq_setup(tmp_path, str(vlm))
    common = ["--controlnet", str(cn), "--data", str(data), "--vlm", str(vlm), "--processor",
              str(vlm), "--flux", tiny_flux, "--n", "2", "--seed", "0", "--batch", "2",
              "--steps", "2", "--res", "32", "--device", "cpu"]  # fmt: skip
    for arm, extra in (("bifrost", ["--branch", str(branch), "--neg-prompt", "random-class",
                                     "--cfg-weight", "2.0", "--token-noise", "0.33"]),
                       ("adarq", ["--branch", str(run / "final_trainable.pt"), "--heads",
                                  str(run / "final_heads.pt"), "--tok", str(tok),
                                  "--greedy-codes", "--res-beta", "0.25"])):  # fmt: skip
        out = tmp_path / arm
        subprocess.run([sys.executable, "-m", "levelb.sample", "--arm", arm, *extra, *common,
                        "--out", str(out)], check=True, capture_output=True, text=True)  # fmt: skip
        assert np.load(out / "shard00of01.npz")["arr_0"].shape == (2, 32, 32, 3)
    # the wrong conversation (Qwen2.5-VL's, 3-axis positions) is refused, not run silently
    bad = subprocess.run([sys.executable, "-m", "levelb.sample", "--arm", "bifrost", "--branch",
                          str(branch), *common[:6], "--processor", "Qwen/Qwen2.5-VL-3B-Instruct",
                          *common[8:], "--out", str(tmp_path / "bad")],
                         capture_output=True, text=True)  # fmt: skip
    assert bad.returncode != 0 and "M-RoPE" in bad.stderr


def test_tokenizer_is_loaded_from_its_own_files(tmp_path, monkeypatch):
    """A hub backbone's tokenizer is built from explicitly fetched tokenizer files, never through
    the repo's config (InternVL's needs remote code); without the files it fails by name."""
    import huggingface_hub

    vlm = tmp_path / "tiny_internvl"
    _tiny_internvl(vlm)
    asked = {}

    def fake_snapshot(name, revision=None, allow_patterns=None):
        asked.update(name=name, revision=revision, patterns=allow_patterns)
        return str(vlm)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    monkeypatch.setattr(gb, "_config", lambda name: {"model_type": "internvl_chat"})
    monkeypatch.setitem(gb.REVISIONS, "org/some-internvl", "abc123")
    conv = gb.make_conversation("org/some-internvl", gb.MAX_SEQ_LEN)
    assert conv.image_start == "<img>"
    assert asked == {"name": "org/some-internvl", "revision": "abc123",
                     "patterns": gb.TOKENIZER_FILES}  # fmt: skip

    (vlm / "tokenizer_config.json").unlink()
    with pytest.raises(SystemExit, match="tokenizer_config.json not found"):
        gb.make_conversation("org/some-internvl", gb.MAX_SEQ_LEN)


def _tiny_idefics3(root, seed=5):
    """A SmolVLM-style (Idefics3) checkpoint dir: config with a Llama text_config (grouped
    key/value heads, as SmolLM2), LM tensors under model.text_model.*, a vision tensor, and a
    tokenizer with a chat template."""
    from safetensors.torch import save_file
    from transformers import AutoModel, AutoTokenizer, LlamaConfig

    cfg = LlamaConfig(vocab_size=151936, hidden_size=D, intermediate_size=96,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=512, rope_theta=100000)  # fmt: skip
    torch.manual_seed(seed)
    lm = AutoModel.from_config(cfg).float()
    root.mkdir(parents=True, exist_ok=True)
    text = cfg.to_dict()
    text["architectures"] = ["VLlama3ForCausalLM"]  # as in the real SmolVLM config
    (root / "config.json").write_text(
        json.dumps({"model_type": "idefics3", "scale_factor": 4, "text_config": text})
    )
    state = {f"model.text_model.{k}": v.contiguous() for k, v in lm.state_dict().items()}
    state["model.connector.modality_projection.proj.weight"] = torch.zeros(D, 8)
    state["lm_head.weight"] = torch.zeros(4, D)
    save_file(state, str(root / "model.safetensors"))
    AutoTokenizer.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct").save_pretrained(root)
    return lm


def test_smolvlm_style_checkpoint(tmp_path):
    """An Idefics3 checkpoint: LM from text_config + the model.text_model.* tensors, SmolVLM's
    image-start markup, and the Bifrost-1 trainer through its command line."""
    import subprocess
    import sys

    from levelb.flux_text import bf16_bits

    from .test_adarq_tokenizer import _latents
    from .test_train_branch import _data

    root = tmp_path / "tiny_idefics3"
    lm = _tiny_idefics3(root)
    assert gb.is_generic(str(root))
    model = bb.build_model(str(root), inner_dim=D)
    assert isinstance(model, gb.GenericBridge)
    got = model.vision_language_model.model.state_dict()
    ref = {k: v for k, v in lm.state_dict().items() if "rotary" not in k}
    assert all(torch.equal(got[k], v.to(got[k].dtype)) for k, v in ref.items())
    conv = bb.make_conversation(str(root))
    assert conv.image_start == "<fake_token_around_image><global-img>"
    assert conv.text("goldfish").endswith(conv.image_start)

    data = tmp_path / "data"
    data.mkdir()
    _data(data, n=24, width=D)
    np.save(data / "latents_train.npy", bf16_bits(_latents(n=24, width=D)))
    r = subprocess.run([sys.executable, "-m", "levelb.train_branch", "--data", str(data),
                        "--out", str(tmp_path / "b"), "--vlm", str(root), "--processor", str(root),
                        "--batch", "4", "--warmup", "2", "--epochs", "1", "--save-every", "2",
                        "--eval-every", "2", "--eval-n", "4", "--micro-batch", "2",
                        "--device", "cpu"], check=True, capture_output=True, text=True)  # fmt: skip
    assert "finished 5 steps" in r.stdout


def test_conversation_needs_a_chat_template(tmp_path):
    root = tmp_path / "tiny_idefics3"
    _tiny_idefics3(root)
    cfg = json.loads((root / "tokenizer_config.json").read_text())
    cfg.pop("chat_template", None)
    (root / "tokenizer_config.json").write_text(json.dumps(cfg))
    for extra in ("chat_template.jinja", "chat_template.json"):
        (root / extra).unlink(missing_ok=True)
    with pytest.raises(SystemExit, match="no chat template"):
        gb.make_conversation(str(root), gb.MAX_SEQ_LEN)
