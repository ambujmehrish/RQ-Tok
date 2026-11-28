"""Anchored bridge: Bifrost-1's regression output plus a learned, scaled deviation.

Everything up to the linear head is the trained Bifrost-1 branch, frozen. For a masked
patch with hidden state ``h`` the anchor is upstream's own prediction ``mu = vision_head(h)``.
Only this module is trained: a flow-matching head for the normalised deviation

    rho = (z - mu) / s,          s = RMS of z - mu on the train split (a fixed scalar)
    rho_t = (1 - t) eps + t rho, t ~ U(0, 1)
    L = || u(rho_t, t, h + P(mu)) - (rho - eps) ||^2

At sampling the bridge token is ``mu + beta * s * rho_hat`` with ``rho_hat`` integrated from
noise. ``beta = 0`` returns ``mu`` exactly, i.e. Bifrost-1's own decoding; ``beta = 1`` is a
sample of the modelled conditional distribution. One model and one MLLM pass per decoding
step: the head reads the hidden state that already produced ``mu``.
"""

from __future__ import annotations

import torch
from torch import nn

from .adarq_model import AdaRQHeads, FlowHead
from .anchor_codes import encode


class DeviationHead(nn.Module):
    def __init__(self, dim: int, res_rms: float, width: int = 2048, depth: int = 6) -> None:
        super().__init__()
        if not res_rms > 0:
            raise ValueError(f"res_rms must be positive, got {res_rms}")
        self.register_buffer("res_rms", torch.tensor(float(res_rms)), persistent=True)
        self.mu_cond = nn.Linear(dim, dim)
        self.flow = FlowHead(dim, width, depth)

    def cond(self, h: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        return h + self.mu_cond(mu)

    def loss(self, h: torch.Tensor, mu: torch.Tensor, z: torch.Tensor, reps: int = 4) -> dict:
        """Flow-matching loss on patches [M, d] (already selected: the masked ones).
        ``reps`` independent (t, eps) draws per patch. Returns the loss and, for reading the
        number, the loss of the zero predictor on the same draws (2.0 for unit-variance rho)."""
        h, mu, z = h.float(), mu.float(), z.float()
        rho = ((z - mu) / self.res_rms).repeat(reps, 1)
        cond = self.cond(h, mu).repeat(reps, 1)
        t = torch.rand(rho.shape[0], device=rho.device)
        eps = torch.randn_like(rho)
        rho_t = (1 - t[:, None]) * eps + t[:, None] * rho
        target = rho - eps
        pred = self.flow(rho_t, t, cond)
        return {
            "loss": (pred - target).pow(2).mean(),
            "zero_predictor": target.pow(2).mean().detach(),
            "rho_ms": rho.pow(2).mean().detach(),
        }

    @torch.no_grad()
    def sample(
        self,
        h: torch.Tensor,
        mu: torch.Tensor,
        beta: float = 1.0,
        flow_steps: int = 32,
        generator: torch.Generator | None = None,
        **_unused,
    ):
        """Bridge tokens [M, d]: mu + beta * s * rho_hat (beta = 0 returns mu itself), and
        ``None`` in place of a code depth (this head has no codes)."""
        mu = mu.float()
        if beta == 0:
            return mu, None
        cond = self.cond(h.float(), mu)
        x = torch.randn(mu.shape, device=mu.device, generator=generator)
        for i in range(flow_steps):
            t = torch.full((mu.shape[0],), i / flow_steps, device=mu.device)
            x = x + self.flow(x, t, cond) / flow_steps
        return mu + beta * self.res_rms * x, None


class AnchoredAdaRQ(nn.Module):
    """Anchored AdaRQ-Flow: adaptive residual codes for the deviation ``z - mu`` plus a flow
    head for what the codes leave (``levelb.anchor_codes``; heads = ``AdaRQHeads`` applied to
    the deviation, conditioned on ``h + P(mu)``). Token = mu + beta * (codes + residual)."""

    def __init__(
        self,
        dim: int,
        books: torch.Tensor,
        scale: float,
        tau: float,
        res_rms: float,
        width: int = 2048,
        depth: int = 6,
    ) -> None:
        super().__init__()
        self.register_buffer("scale", torch.tensor(float(scale)), persistent=True)
        self.register_buffer("tau", torch.tensor(float(tau)), persistent=True)
        self.mu_cond = nn.Linear(dim, dim)
        self.heads = AdaRQHeads(dim, books, res_rms, width, depth)

    def cond(self, h: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        return h + self.mu_cond(mu)

    def loss(self, h: torch.Tensor, mu: torch.Tensor, z: torch.Tensor, reps: int = 4) -> dict:
        """Patches [M, d] (the masked ones): code cross-entropy on the deviation's codes
        (computed here, online) + flow matching on what they leave."""
        h, mu, z = h.float(), mu.float(), z.float()
        delta = z - mu
        codes, depth, _, _ = encode(self.heads.books, delta, float(self.tau), float(self.scale))
        every = torch.ones(1, len(delta), dtype=torch.bool, device=delta.device)
        out = self.heads.loss(self.cond(h, mu)[None], delta[None], codes[None], every, reps)
        return {**out, "mean_depth": depth.float().mean()}

    @torch.no_grad()
    def sample(
        self,
        h: torch.Tensor,
        mu: torch.Tensor,
        beta: float = 1.0,
        flow_steps: int = 32,
        generator: torch.Generator | None = None,
        code_temps=None,
        top_p: float | None = None,
        greedy: bool = False,
        residual_scale: float = 1.0,
    ):
        """(bridge tokens [M, d], code depth [M]). beta = 0 returns mu itself."""
        mu = mu.float()
        dev, depth = self.heads.sample(
            self.cond(h.float(), mu),
            code_temps=code_temps,
            top_p=top_p,
            greedy=greedy,
            residual_scale=residual_scale,
            flow_steps=flow_steps,
            generator=generator,
        )
        return (mu if beta == 0 else mu + beta * dev), depth
