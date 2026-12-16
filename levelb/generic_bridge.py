"""Bifrost-1's bridge for MLLMs other than Qwen2.5-VL (the cross-family study).

Upstream builds its vision branch into a modified Qwen2.5-VL. This module re-implements
the same branch on a standard Hugging Face decoder (Qwen2 / Llama layout: ``self_attn``
with ``q/k/v/o_proj``, ``mlp``, ``input_layernorm``, ``post_attention_layernorm``,
``norm``, ``rotary_emb``), following upstream exactly:

- every decoder layer gets a trainable copy of its q/k/v/o projections, its MLP and both
  RMSNorms, and the model a copy of its final norm (``vision_branch_*``; initialised FROM
  the frozen twins, as the paper says);
- text positions use the frozen weights, image positions (the last ``N`` positions) the
  branch weights; attention is joint over the whole sequence with upstream's mask: causal
  for text, image positions attend all text and each other (``full_vision_mask``);
- image positions hold ``mask_token * ar + z * (1 - ar) + learnable_pos_emb`` (zeros at
  init), the head is ``Linear(d, d)``, the training loss MSE over all ``N`` positions.

Upstream mixes branch and frozen outputs with a 0/1 mask on every position; because image
positions are a contiguous suffix, computing text and image parts separately and
concatenating gives the same numbers (``levelb/tests/test_generic_bridge.py`` checks it
against a literal re-implementation of upstream's mixing).

``GenericBridge`` exposes the attributes and calls our pipeline uses on upstream's
``MultiModalityCausalLM`` (``vision_language_model``, ``mask_token``, ``learnable_pos_emb``,
``vision_head``, ``forward(t2i_flow=...)``) and ``GenericConversation`` the
``t2i_prompt`` of upstream's ``Conversation``, so ``levelb.bifrost_build.t2i_flow``,
``adarq_model.branch_hidden`` and the MAR decoders work unchanged.
"""

from __future__ import annotations

import copy
import json
import pathlib

import torch
import torch.nn.functional as F
from torch import nn

PROMPT = "Generate an image of {}"
MAX_SEQ_LEN = 96  # text tokens (InternVL's chat template carries a long system prompt)
MASK_VALUE = -1e9  # additive mask; finite, so fully masked (padding) rows stay finite


def _apply_rope(q, k, cos, sin):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    return apply_rotary_pos_emb(q, k, cos, sin)


class BranchLayer(nn.Module):
    """The trainable copies of one decoder layer's attention projections, MLP and norms."""

    def __init__(self, layer: nn.Module) -> None:
        super().__init__()
        att = layer.self_attn
        self.vision_branch_q_proj = copy.deepcopy(att.q_proj)
        self.vision_branch_k_proj = copy.deepcopy(att.k_proj)
        self.vision_branch_v_proj = copy.deepcopy(att.v_proj)
        self.vision_branch_o_proj = copy.deepcopy(att.o_proj)
        self.vision_branch_mlp = copy.deepcopy(layer.mlp)
        self.vision_branch_input_layernorm = copy.deepcopy(layer.input_layernorm)
        self.vision_branch_post_attention_layernorm = copy.deepcopy(layer.post_attention_layernorm)


class BranchLM(nn.Module):
    """A frozen HF decoder (``lm``: the *Model, not *ForCausalLM) with Bifrost-1's branch.

    Called like upstream's modified ``Qwen2_5_VLForConditionalGeneration``:
    ``(inputs_embeds, attention_mask [B,1,L,L] additive, position_ids, image_position_mask
    [B, L])`` -> ``{"hidden_states": final-normed states [B, L, d]}``."""

    def __init__(self, lm: nn.Module) -> None:
        super().__init__()
        self.model = lm
        self.vision_branch_layers = nn.ModuleList(BranchLayer(layer) for layer in lm.layers)
        self.vision_branch_norm = copy.deepcopy(lm.norm)
        cfg = lm.config
        self.n_heads = cfg.num_attention_heads
        self.n_kv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.n_heads

    def _attention(self, layer, br, x, n, mask, cos, sin):
        att = layer.self_attn
        b, length, _ = x.shape
        t, v = x[:, :-n], x[:, -n:]

        def proj(main, branch):
            return torch.cat([main(t), branch(v)], dim=1)

        q = proj(att.q_proj, br.vision_branch_q_proj).view(b, length, self.n_heads, -1)
        k = proj(att.k_proj, br.vision_branch_k_proj).view(b, length, self.n_kv, -1)
        val = proj(att.v_proj, br.vision_branch_v_proj).view(b, length, self.n_kv, -1)
        q, k, val = q.transpose(1, 2), k.transpose(1, 2), val.transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)
        rep = self.n_heads // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        val = val.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, val, attn_mask=mask.to(q.dtype))
        out = out.transpose(1, 2).reshape(b, length, -1)
        return torch.cat([att.o_proj(out[:, :-n]), br.vision_branch_o_proj(out[:, -n:])], dim=1)

    def forward(
        self,
        inputs_embeds,
        attention_mask,
        position_ids,
        image_position_mask,
        return_dict=True,
        **_unused,
    ):
        n = int(image_position_mask[0].sum())
        expect = torch.zeros_like(image_position_mask)
        expect[:, -n:] = 1
        if n == 0 or not torch.equal(image_position_mask.to(expect.dtype), expect):
            raise ValueError("image positions must be the same contiguous suffix in every row")
        pos = position_ids
        if pos.dim() == 3:  # [1, B, L] (after upstream's rearrange) or [B, 1, L]
            if 3 in pos.shape[:2] and 1 not in pos.shape[:2]:
                raise ValueError(
                    "3-axis (M-RoPE) positions: this is Qwen2.5-VL's conversation; pass the "
                    "backbone's own name as --processor"
                )
            pos = pos[0] if pos.shape[0] == 1 else pos[:, 0]
        if pos.dim() != 2:
            raise ValueError(f"position_ids of shape {tuple(position_ids.shape)}")
        h = inputs_embeds
        cos, sin = self.model.rotary_emb(h, pos)
        mask = attention_mask
        for layer, br in zip(self.model.layers, self.vision_branch_layers, strict=True):
            x = torch.cat(
                [layer.input_layernorm(h[:, :-n]), br.vision_branch_input_layernorm(h[:, -n:])],
                dim=1,
            )
            h = h + self._attention(layer, br, x, n, mask, cos, sin)
            x = torch.cat(
                [
                    layer.post_attention_layernorm(h[:, :-n]),
                    br.vision_branch_post_attention_layernorm(h[:, -n:]),
                ],
                dim=1,
            )
            h = h + torch.cat([layer.mlp(x[:, :-n]), br.vision_branch_mlp(x[:, -n:])], dim=1)
        out = torch.cat([self.model.norm(h[:, :-n]), self.vision_branch_norm(h[:, -n:])], dim=1)
        return {"hidden_states": out}


class GenericBridge(nn.Module):
    """Upstream ``MultiModalityCausalLM``'s training/inference surface on ``BranchLM``."""

    def __init__(self, lm: nn.Module, inner_dim: int, num_tokens: int) -> None:
        super().__init__()
        if lm.config.hidden_size != inner_dim:
            raise ValueError(f"LM hidden size {lm.config.hidden_size} != latent width {inner_dim}")
        self.vision_language_model = BranchLM(lm)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, inner_dim))
        self.learnable_pos_emb = nn.Parameter(torch.zeros(1, num_tokens, inner_dim))
        self.vision_head = nn.Linear(inner_dim, inner_dim, bias=True)
        self.num_tokens = num_tokens

    @property
    def dtype(self) -> torch.dtype:
        return self.mask_token.dtype

    def forward(self, t2i_flow=None, **kwargs):
        """Upstream's t2i training forward: MSE of the head over all N image positions."""
        n = self.num_tokens
        b = kwargs.get("batch_size_t2i") or t2i_flow["image_clip_embs"].shape[0]
        z = t2i_flow["image_clip_embs"].to(self.dtype)
        ar = t2i_flow["ar_mask"].unsqueeze(-1).to(self.dtype)
        z_emb = self.mask_token * ar + z * (1 - ar) + self.learnable_pos_emb
        text = self.vision_language_model.model.embed_tokens(t2i_flow["input_ids"][:, :-n])
        out = self.vision_language_model(
            inputs_embeds=torch.cat([text, z_emb], dim=1).to(self.dtype),
            attention_mask=t2i_flow["attention_mask"].to(self.dtype),
            position_ids=t2i_flow["position_ids"],
            image_position_mask=t2i_flow["image_position_mask"],
        )
        pred = self.vision_head(out["hidden_states"][:b, -n:])
        return {"loss": F.mse_loss(pred.float(), z[:b].float(), reduction="mean")}


class GenericConversation:
    """Upstream ``Conversation.t2i_prompt`` for a chat-templated LM: the user turn
    ``Generate an image of {class}``, the assistant turn opened, then the model's
    image-start text and ``N`` image positions; left-padded to ``max_seq_length`` text
    tokens. Returns (input_ids, labels, attention_mask [B,1,L,L], image_position_mask [B,L],
    position_ids [B,1,L]) like upstream (the position tensor in upstream's layout)."""

    def __init__(self, tokenizer, image_start: str, max_seq_length: int) -> None:
        self.tok = tokenizer
        self.image_start = image_start
        self.max_seq_length = max_seq_length
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def text(self, prompt: str) -> str:
        msgs = [{"role": "user", "content": PROMPT.format(prompt)}]
        return (
            self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            + self.image_start
        )

    def t2i_prompt(self, prompts, img_h=None, img_w=None, num_visual_gen_tokens=64):
        del img_h, img_w
        if isinstance(prompts, str):
            prompts = [prompts]
        n, length = num_visual_gen_tokens, self.max_seq_length
        b = len(prompts)
        ids = torch.full((b, length), self.pad_id, dtype=torch.long)
        keep = torch.zeros(b, length, dtype=torch.long)
        for i, p in enumerate(prompts):
            t = self.tok(self.text(p), add_special_tokens=False)["input_ids"]
            if len(t) > length:
                raise ValueError(f"prompt of {len(t)} tokens exceeds max_seq_length {length}")
            ids[i, length - len(t) :] = torch.tensor(t)
            keep[i, length - len(t) :] = 1
        ids = torch.cat([ids, torch.full((b, n), self.pad_id, dtype=torch.long)], dim=1)
        keep = torch.cat([keep, torch.ones(b, n, dtype=torch.long)], dim=1)
        total = length + n
        allow = torch.tril(torch.ones(total, total, dtype=torch.bool))
        allow[-n:, -n:] = True  # full_vision_mask: image positions see each other
        allow = allow[None] & keep[:, None, :].bool()  # no attention to padding
        mask = torch.where(allow, 0.0, MASK_VALUE)[:, None]
        pos = (keep.cumsum(-1) - 1).clamp_min(0)
        img_pos = torch.zeros(b, total, dtype=torch.long)
        img_pos[:, -n:] = 1
        labels = torch.full_like(ids, -100)
        return ids, labels, mask, img_pos, pos[:, None, :]


# -- backbones -------------------------------------------------------------------------


def _config(name: str) -> dict:
    path = pathlib.Path(name)
    if path.is_dir():
        return json.loads((path / "config.json").read_text())
    from huggingface_hub import hf_hub_download

    rev = REVISIONS.get(name)
    return json.loads(pathlib.Path(hf_hub_download(name, "config.json", revision=rev)).read_text())


def is_generic(name: str) -> bool:
    """True for backbones that use this module (everything but Qwen2.5-VL)."""
    if name.startswith("Qwen/Qwen2.5-VL-"):  # upstream's own path; no config lookup
        return False
    return _config(name).get("model_type") not in ("qwen2_5_vl",)


def load_lm(name: str, dtype=torch.bfloat16) -> nn.Module:
    """The frozen decoder (*Model) of a backbone, from its own checkpoint.

    A VLM checkpoint (``EMBEDDED_LM``): the LM is built from its sub-config and loaded from
    its tensors alone (no remote code, no vision tower in memory) — ``internvl_chat``
    (InternVL2.5): ``llm_config`` + ``language_model.model.*``; ``idefics3`` (SmolVLM):
    ``text_config`` + ``model.text_model.*``. ``qwen2`` / ``llama``: a plain LM.
    """
    from transformers import AutoConfig, AutoModel

    cfg = _config(name)
    kind = cfg.get("model_type")
    if kind in EMBEDDED_LM:
        from safetensors.torch import load_file
        from transformers import CONFIG_MAPPING

        key, prefix = EMBEDDED_LM[kind]
        llm = dict(cfg[key])
        # a checkpoint may ask for FlashAttention-2; BranchLM computes attention itself, so
        # the LM's own attention implementation is never used: build it as plain eager
        for k in ("_attn_implementation", "attn_implementation", "_attn_implementation_autoset"):
            llm.pop(k, None)
        lm_cfg = CONFIG_MAPPING[llm.pop("model_type")](**llm)
        lm = AutoModel.from_config(lm_cfg, torch_dtype=dtype, attn_implementation="eager")
        state = {}
        for f in _weight_files(name):
            for k, v in load_file(f).items():
                if k.startswith(prefix):
                    state[k[len(prefix) :]] = v
        missing, unexpected = lm.load_state_dict(state, strict=False)
        missing = [m for m in missing if "rotary_emb" not in m]
        if missing or unexpected:
            raise KeyError(f"{name}: LM weights do not match (missing {missing[:3]}, "
                           f"unexpected {unexpected[:3]})")  # fmt: skip
        return lm.to(dtype)
    if kind in ("qwen2", "llama"):
        AutoConfig.from_pretrained(name)  # validates the config
        return AutoModel.from_pretrained(name, torch_dtype=dtype)
    raise SystemExit(f"{name}: backbone type {kind!r} is not supported by the generic bridge")


def _weight_files(name: str) -> list[str]:
    path = pathlib.Path(name)
    if path.is_dir():
        files = sorted(str(p) for p in path.glob("*.safetensors"))
    else:
        from huggingface_hub import snapshot_download

        pats = ["*.safetensors", "*.json"]
        root = pathlib.Path(
            snapshot_download(name, revision=REVISIONS.get(name), allow_patterns=pats)
        )
        files = sorted(str(p) for p in root.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"{name}: no safetensors weights")
    return files


# VLM checkpoint type -> (config key of its LM's config, prefix of its LM's tensors)
EMBEDDED_LM = {
    "internvl_chat": ("llm_config", "language_model.model."),
    "idefics3": ("text_config", "model.text_model."),
}
# the text a backbone puts right before an image's tokens (its own image-start markup):
# InternVL ``<img>``; SmolVLM / Idefics3 ``<fake_token_around_image><global-img>`` (a single,
# unsplit image: ``transformers.models.idefics3.processing_idefics3._prompt_single_image``)
IMAGE_START = {
    "internvl_chat": "<img>",
    "idefics3": "<fake_token_around_image><global-img>",
}
# pinned checkpoint revisions (weights and the remote code the latent extractor runs)
REVISIONS = {
    "OpenGVLab/InternVL2_5-1B": "9d423ea1ae9f893897ee3f7493141073f5afcf22",
    "HuggingFaceTB/SmolVLM-500M-Instruct": "753c1752602b5e739af7a7fa6947a635051897a3",
}


def build(name: str, inner_dim: int, num_tokens: int) -> GenericBridge:
    model = GenericBridge(load_lm(name), inner_dim, num_tokens)
    return model


TOKENIZER_FILES = ["tokenizer*", "vocab*", "merges*", "added_tokens*", "special_tokens*", "*.model"]


def _tokenizer_dir(name: str) -> str:
    """Folder holding the backbone's tokenizer files only.

    Loading the tokenizer by hub id makes transformers read the repo's ``config.json`` when
    ``tokenizer_config.json`` is not in the cache, and a config with remote code then refuses to
    load. The files are fetched explicitly (pinned revision) and the tokenizer is built from
    them; a missing file raises here (offline without a cached copy: ``snapshot_download``).
    """
    if pathlib.Path(name).is_dir():
        root = pathlib.Path(name)
    else:
        from huggingface_hub import snapshot_download

        root = pathlib.Path(
            snapshot_download(name, revision=REVISIONS.get(name), allow_patterns=TOKENIZER_FILES)
        )
    if not (root / "tokenizer_config.json").is_file():
        raise SystemExit(f"{name}: tokenizer_config.json not found in {root} (needs the Hub once)")
    return str(root)


def make_conversation(name: str, max_seq_length: int) -> GenericConversation:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(_tokenizer_dir(name), trust_remote_code=False)
    if not tok.chat_template:
        raise SystemExit(f"{name}: its tokenizer has no chat template")
    return GenericConversation(tok, IMAGE_START.get(_config(name).get("model_type"), ""),
                               max_seq_length)  # fmt: skip
