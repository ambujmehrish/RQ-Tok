"""Capacity control for the Bifrost-1 arm: a regression head as large as AdaRQ-Flow's flow head.

AdaRQ-Flow's full-width head trains 105.4 M parameters (flow head 2048 x 4 + its conditioning
layer) where Bifrost-1 trains a 4.2 M linear head. To separate "codes + flow" from "a bigger
head", this module gives Bifrost-1 the SAME network as a plain regression head:

    z_hat = Linear(h) + FlowHead.net(h, t = 0, cond = h)

``Linear`` is upstream's own head (kept, so training starts exactly at Bifrost-1's
prediction: the MLP's output layer is zero-initialised) and ``FlowHead`` is the module the
AdaRQ arm uses, with the hidden state in place of the noisy residual and no noise anywhere.
With width 2048 and depth 4 the head has 105,435,136 parameters, the number the AdaRQ arm
trains. The loss stays upstream's MSE and decoding stays Bifrost-1's.
"""

from __future__ import annotations

import torch
from torch import nn

from .adarq_model import FlowHead


class WideRegressionHead(nn.Module):
    def __init__(self, linear: nn.Linear, width: int, depth: int) -> None:
        super().__init__()
        if linear.in_features != linear.out_features:
            raise ValueError(
                f"hidden width {linear.in_features} != latent width {linear.out_features}: "
                "the wide head feeds the hidden state where the flow head takes a latent"
            )
        self.linear = linear
        self.mlp = FlowHead(linear.in_features, width, depth, "x")

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        flat = h.reshape(-1, h.shape[-1])
        t = torch.zeros(len(flat), device=h.device)
        out = self.linear(flat) + self.mlp.net(flat, t, flat)
        return out.reshape(*h.shape[:-1], out.shape[-1])


def install_wide_head(model, width: int, depth: int):
    """Replace ``model.vision_head`` (upstream's linear head, weights kept) in place."""
    lin = model.vision_head
    if not isinstance(lin, nn.Linear):
        raise TypeError(f"expected upstream's linear vision_head, found {type(lin).__name__}")
    head = WideRegressionHead(lin, width, depth)
    model.vision_head = head.to(device=lin.weight.device, dtype=lin.weight.dtype)
    return model
