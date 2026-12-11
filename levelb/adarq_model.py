"""AdaRQ-Flow arm on upstream's Bifrost-1 MLLM: same backbone + branch, different bridge.

Everything up to the image-token hidden states ``h`` is upstream's own training forward
(``branch_hidden`` reproduces it exactly; a test checks that upstream's MSE loss is
recovered bit for bit). Only what reads ``h`` differs from the Bifrost-1 arm:

code head (discrete, sampled)   level k of patch i:
    logits_k = W_k LN( h_i + P(zhat_i^(k)) + e_k ),   zhat_i^(k) = sum_{j<k} C_j[q_ij]
    over K + 1 symbols (K = <halt>, forbidden at level 1); cross-entropy on masked patches,
    levels 1 .. min(D_i + 1, D_max) (each code, then the first <halt>).
residual head (continuous, sampled by flow matching)   s = residual RMS from Stage 0:
    rho = (z_i - zhat_i) / s,  rho_t = (1 - t) eps + t rho,  t ~ U(0, 1)
    L_flow = || u(rho_t, t, h_i + Q(zhat_i)) - (rho - eps) ||^2
Total L = L_code + lambda_flow L_flow (lambda_flow = 1). The codebooks are Stage 0's,
frozen. Upstream's linear ``vision_head`` is not used by this arm and is frozen.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from . import bifrost_build as bb

X_FLOOR = 0.05  # clean-target loss: floor of 1 - t in the velocity weighting


class TimeEmbed(nn.Module):
    def __init__(self, dim: int, freq: int = 256) -> None:
        super().__init__()
        self.freq = freq
        self.mlp = nn.Sequential(nn.Linear(freq, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq // 2
        f = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * 1000.0 * f[None]
        emb = torch.cat([a.cos(), a.sin()], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))  # no-op for float32 heads


class ResBlock(nn.Module):
    """AdaLN residual MLP block (as MAR's SimpleMLPAdaLN)."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 3 * width))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(c).chunk(3, dim=-1)
        return x + gate * self.mlp(self.norm(x) * (1 + scale) + shift)


class FlowHead(nn.Module):
    """Velocity field of the residual flow. ``param``:

    "v"  the network outputs the velocity (the original head). Its output layer maps
         width -> dim, so with width < dim every velocity lies in a width-dimensional affine
         subspace and the other directions keep their initial noise.
    "x"  the network outputs the CLEAN residual rho_hat (clean-target prediction) and the
         velocity is (rho_hat - x_t) / (1 - t). The noise is then removed exactly in every
         direction by construction; a narrow output only truncates rho_hat to a subspace.
    """

    def __init__(self, dim: int, width: int = 1024, depth: int = 3, param: str = "v") -> None:
        super().__init__()
        if param not in ("v", "x"):
            raise ValueError(f"param must be 'v' or 'x', got {param!r}")
        self.param = param
        self.inp = nn.Linear(dim, width)
        self.cond = nn.Linear(dim, width)
        self.time = TimeEmbed(width)
        self.blocks = nn.ModuleList(ResBlock(width) for _ in range(depth))
        self.out_norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.out = nn.Linear(width, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def net(self, x_t, t, cond):
        c = self.cond(cond) + self.time(t)
        x = self.inp(x_t)
        for b in self.blocks:
            x = b(x, c)
        return self.out(self.out_norm(x))

    def forward(self, x_t, t, cond):
        """The velocity at (x_t, t). For "x" the division by 1 - t is exact (callers
        integrate on t <= 1 - 1/steps); the floor only guards t = 1."""
        out = self.net(x_t, t, cond)
        if self.param == "v":
            return out
        return (out - x_t) / (1 - t).clamp_min(1e-4)[:, None].to(out.dtype)


class AdaRQHeads(nn.Module):
    def __init__(
        self,
        dim: int,
        codebooks: torch.Tensor,
        res_rms: float,
        flow_width: int = 1024,
        flow_depth: int = 3,
        flow_param: str = "v",
    ) -> None:
        super().__init__()
        depth, k, d = codebooks.shape
        if d != dim:
            raise ValueError(f"codebook width {d} != hidden width {dim}")
        self.K, self.D = k, depth
        self.register_buffer("books", codebooks.clone(), persistent=True)  # frozen Stage 0
        self.res_rms = float(res_rms)
        self.prefix = nn.Linear(dim, dim)
        self.level = nn.Parameter(torch.zeros(depth, dim))
        self.norm = nn.LayerNorm(dim)
        self.code_out = nn.ModuleList(nn.Linear(dim, k + 1) for _ in range(depth))
        self.res_cond = nn.Linear(dim, dim)
        self.flow = FlowHead(dim, flow_width, flow_depth, flow_param)
        # per-level temperatures for distance-based soft code targets (None = hard targets);
        # a training choice only: sampling is unchanged
        self.soft_temps: list[float] | None = None
        # the "why codes?" ablation: no discrete codes; the flow models the whole latent
        # (zhat = 0, scale res_rms = the latent's own RMS); the code head is unused
        self.codes_off = False

    # -- codes ------------------------------------------------------------------------
    def prefixes(self, codes: torch.Tensor) -> torch.Tensor:
        """zhat^(k) for k = 0..D: [..., D + 1, d] (halted levels add nothing)."""
        live = codes != self.K
        parts = [
            torch.zeros(
                *codes.shape[:-1], self.books.shape[-1], device=codes.device, dtype=self.books.dtype
            )
        ]
        for lvl in range(self.D):
            c = codes[..., lvl].clamp_max(self.K - 1)
            parts.append(parts[-1] + self.books[lvl][c] * live[..., lvl, None])
        return torch.stack(parts, dim=-2)

    def code_logits(
        self, h: torch.Tensor, prefix: torch.Tensor, lvl: int, forbid_halt: bool = True
    ) -> torch.Tensor:
        x = self.norm(h + self.prefix(prefix.to(h.dtype)) + self.level[lvl])
        logits = self.code_out[lvl](x).float()
        if lvl == 0 and forbid_halt:
            logits[..., self.K] = float("-inf")  # level 1 never halts
        return logits

    @torch.no_grad()
    def sq_distances(self, z: torch.Tensor, prefix: torch.Tensor, lvl: int) -> torch.Tensor:
        """Squared distances [M, K] from the residual before level ``lvl`` to its codewords,
        in fp32 outside autocast (near-ties are a few % apart; bf16 would blur them)."""
        with torch.autocast(z.device.type, enabled=False):
            r = z.float() - prefix.float()
            c = self.books[lvl].float()
            return (r.pow(2).sum(-1, keepdim=True) - 2 * r @ c.t() + c.pow(2).sum(-1)).clamp_min(0)

    @torch.no_grad()
    def soft_targets(self, z: torch.Tensor, prefix: torch.Tensor, lvl: int) -> torch.Tensor:
        """q(j) = softmax_j(-||r - c_j||^2 / T_lvl) over the K codewords (no <halt> mass)."""
        d2 = self.sq_distances(z, prefix, lvl)
        return torch.softmax(-(d2 - d2.min(-1, keepdim=True).values) / self.soft_temps[lvl], -1)

    # -- losses -----------------------------------------------------------------------
    def counts(
        self,
        codes: torch.Tensor,
        masked: torch.Tensor,
        flow_reps: int = 4,
    ) -> tuple[int, int, int]:
        """(code targets, flow elements, flow patch draws) in a batch: the denominators of
        its mean losses, so a batch split into micro-batches optimises exactly the
        full-batch objective."""
        depth = (codes[masked] != self.K).sum(-1)
        n_ce = int(torch.clamp(depth + 1, max=self.D).sum())
        n_draws = int(masked.sum()) * flow_reps
        return n_ce, n_draws * self.books.shape[-1], n_draws

    def loss(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        codes: torch.Tensor,
        masked: torch.Tensor,
        flow_reps: int = 4,
        totals: tuple[int, ...] | None = None,
        sem: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """h, z: [B, N, d]; codes: [B, N, D]; masked: [B, N] bool (positions to learn).
        ``totals`` (from ``counts`` on the whole batch) normalises the sums when this is one
        micro-batch of a larger batch; without it the means are over this call only.

        ``sem`` [C, d]: a frozen linear class probe on latents (already divided by the
        probe's feature scale). Adds ``sem`` = mean over patch draws of
        ||sem (z_pred - z)||^2 / C, with z_pred = zhat + s * (rho_t + (1 - t) v) the clean
        latent implied by the predicted velocity. Since rho_t + (1 - t)(rho - eps) = rho,
        this is s^2 (1 - t)^2 ||sem (v - (rho - eps))||^2 / C: a positive semi-definite
        reweighting of the velocity error, so with ``flow`` kept the unrestricted optimum
        (the conditional mean velocity) is unchanged; only how capacity is spent changes.
        It is applied per patch: the probe reads the mean-pooled latent, so ``sem`` maps a
        patch's error to that patch's exact contribution to the image logits (x 64), with
        no cancellation between patches. Not added to ``loss``: the caller weights it."""
        h, z, codes = h[masked], z[masked].float(), codes[masked].long()
        if self.codes_off:
            return self._flow_loss(h, z, torch.zeros_like(z), flow_reps, totals, sem,
                                   h.new_zeros((), dtype=torch.float32))  # fmt: skip
        pre = self.prefixes(codes)  # [M, D+1, d]
        depth = (codes != self.K).sum(-1)  # [M]
        ce, n_ce = h.new_zeros((), dtype=torch.float32), 0
        ce_hard = h.new_zeros((), dtype=torch.float32)
        for lvl in range(self.D):
            valid = lvl <= depth  # codes 1..D_i, then the first <halt>
            valid = valid & (lvl < self.D)
            if not valid.any():
                continue
            logit = self.code_logits(h[valid], pre[valid, lvl], lvl)
            y = codes[valid, lvl]
            hard = F.cross_entropy(logit, y, reduction="sum")
            ce_hard = ce_hard + hard.detach()
            if self.soft_temps is None:
                ce = ce + hard
            else:
                # code targets -> distance-based soft target over the K codewords;
                # <halt> targets (the depth rule) stay hard
                code = y != self.K
                if (~code).any():
                    ce = ce + F.cross_entropy(logit[~code], y[~code], reduction="sum")
                if code.any():
                    q = self.soft_targets(z[valid][code], pre[valid, lvl][code], lvl)
                    logp = torch.log_softmax(logit[code], dim=-1)[:, : self.K]
                    ce = ce - (q * logp).sum()
            n_ce += int(valid.sum())
        denom = totals[0] if totals else max(n_ce, 1)
        l_code = ce / denom

        zhat = pre[torch.arange(len(codes), device=codes.device), depth]
        out = self._flow_loss(h, z, zhat, flow_reps, totals, sem, l_code)
        out["code_ce_hard"] = (ce_hard / denom).detach()
        return out

    def _flow_loss(self, h, z, zhat, flow_reps, totals, sem, l_code):
        """The residual flow's loss for target latents z [M, d] given their code sums zhat."""
        rho = (z - zhat) / self.res_rms
        cond = h + self.res_cond(zhat.to(h.dtype))
        cond, rho = cond.repeat(flow_reps, 1), rho.repeat(flow_reps, 1)
        t = torch.rand(len(rho), device=rho.device)
        eps = torch.randn_like(rho)
        x_t = (1 - t[:, None]) * eps + t[:, None] * rho
        if self.flow.param == "x":
            # clean-target prediction with the velocity loss: v - (rho - eps) equals
            # (rho_hat - rho) / (1 - t); the weight is capped at 1 / X_FLOOR^2 near t = 1
            rho_hat = self.flow.net(x_t.to(h.dtype), t, cond).float()
            sq = ((rho_hat - rho) / (1 - t).clamp_min(X_FLOOR)[:, None]).pow(2).sum()
        else:
            v = self.flow(x_t.to(h.dtype), t, cond).float()
            sq = (v - (rho - eps)).pow(2).sum()
            rho_hat = x_t + (1 - t)[:, None] * v  # clean residual implied by v
        l_flow = sq / (totals[1] if totals else rho.numel())
        out = {
            "loss": l_code + l_flow,
            "code_ce": l_code.detach(),
            "flow": l_flow.detach(),
            "code_ce_hard": l_code.detach(),  # the caller overwrites it with the hard CE
        }
        if sem is not None:
            logit_err = (self.res_rms * (rho_hat - rho)) @ sem.float().t()  # [draws, C]
            n_draws = totals[2] if totals else len(rho)
            out["sem"] = logit_err.pow(2).sum() / sem.shape[0] / n_draws
        return out

    # -- sampling ---------------------------------------------------------------------
    def sample_level(
        self,
        lg: torch.Tensor,
        lvl: int,
        temp: float,
        top_p: float | None,
        greedy: bool,
        u_halt: torch.Tensor,
        u_code: torch.Tensor,
        halt_lg: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One level of code sampling from guided raw logits ``lg`` [M, K+1] -> symbols [M].

        Gated: halt-vs-continue is decided first from the ORIGINAL (untempered, unfiltered)
        halt probability softmax(lg)[K]; only when continuing are temperature, top-p or greedy
        applied, to the K ordinary code logits alone. At temp 1 without filtering this is the
        plain categorical over all K+1 symbols. Level 1 never halts. ``u_halt``/``u_code`` are
        one uniform draw per row each, so the random streams stay aligned across settings.
        """
        k = self.K
        if lvl == 0:
            halt = torch.zeros(lg.shape[0], dtype=torch.bool, device=lg.device)
        else:
            # ``halt_lg``: logits that decide halting when they differ from ``lg`` (e.g. the
            # unguided conditional logits, so guidance cannot change the depth)
            halt = u_halt < torch.softmax(lg if halt_lg is None else halt_lg, dim=-1)[:, k]
        code = lg[:, :k]
        if greedy or temp == 0:
            q = code.argmax(-1)
        else:
            probs = torch.softmax(code / temp, dim=-1)
            if top_p is not None and top_p < 1.0:
                sp, idx = probs.sort(dim=-1, descending=True)
                keep = (sp.cumsum(-1) - sp) < top_p  # smallest prefix with mass >= top_p
                probs = torch.zeros_like(probs).scatter(-1, idx, sp * keep)
            cdf = probs.cumsum(-1)
            q = torch.searchsorted(cdf, (u_code * cdf[:, -1]).unsqueeze(-1), right=True)
            q = q.squeeze(-1).clamp_max(k - 1)
        return torch.where(halt, torch.full_like(q, k), q)

    @torch.no_grad()
    def sample(
        self,
        h_c,
        h_u=None,
        cfg_weight: float = 1.0,
        code_temps=None,
        top_p: float | None = None,
        greedy: bool = False,
        residual_scale: float = 1.0,
        flow_steps: int = 32,
        generators=None,
        temperature: float | None = None,
        generator: torch.Generator | None = None,
        stats: dict | None = None,
        flow_cfg_weight: float | None = None,
        guide_halt: bool = True,
        null_denoise: bool = False,
        mean_beta: float | None = None,
        mean_draws: int = 4,
    ):
        """One latent per row of h: codes depth by depth (guided logits, gated halting, see
        ``sample_level``), then the residual by Euler integration of the guided velocity from
        ``residual_scale`` x N(0, I). ``generators``: {"code", "halt", "res"} torch generators
        (separate streams), or one generator for all. Returns (latent [M, d], depth [M]).
        ``flow_cfg_weight``: guidance weight of the flow velocity (None = ``cfg_weight``).
        ``guide_halt`` False: halting is decided from the unguided conditional logits.
        ``stats`` (needs ``h_u``): filled with per-level sums over live patches, in nats, over
        the K ordinary codes: ``kl`` = KL(conditional || negative branch), ``ent_cond`` and
        ``ent_used`` = entropy of the conditional and of the guided distribution, ``n``."""
        g = generators if generators is not None else generator
        if self.codes_off:  # no codes: the flow draws the whole latent
            gr = g["res"] if isinstance(g, dict) else g
            hc, hu = h_c.float(), None if h_u is None else h_u.float()
            zero = torch.zeros(len(hc), self.books.shape[-1], device=hc.device)
            w_flow = cfg_weight if flow_cfg_weight is None else flow_cfg_weight
            latent = self.residual(hc, zero, hu, w_flow, residual_scale, flow_steps, gr,
                                   null_denoise=null_denoise, mean_beta=mean_beta,
                                   mean_draws=mean_draws)  # fmt: skip
            if stats is not None:  # no code distributions: zero information per level
                for key in ("kl", "ent_cond", "ent_used", "n"):
                    stats.setdefault(key, torch.zeros(self.D, device=hc.device))
            return latent, torch.zeros(len(hc), dtype=torch.long, device=hc.device)
        temps = list(code_temps) if code_temps is not None else [temperature or 1.0] * self.D
        if len(temps) == 1:
            temps = temps * self.D
        if len(temps) != self.D:
            raise ValueError(f"code_temps needs {self.D} values (one per level), got {temps}")
        gc, gh, gr = (g["code"], g["halt"], g["res"]) if isinstance(g, dict) else (g, g, g)
        h_c = h_c.float()  # heads run in fp32 (backbone may be bf16)
        h_u = None if h_u is None else h_u.float()
        m, dev = h_c.shape[0], h_c.device
        codes = torch.full((m, self.D), self.K, dtype=torch.long, device=dev)
        alive = torch.ones(m, dtype=torch.bool, device=dev)
        zhat = torch.zeros(m, self.books.shape[-1], device=dev, dtype=self.books.dtype)
        for lvl in range(self.D):
            halt_lg = None
            # guide the RAW logits (masking <halt> first would give -inf - (-inf) = NaN)
            lg = self.code_logits(h_c, zhat, lvl, forbid_halt=False)
            if h_u is not None:
                lu = self.code_logits(h_u, zhat, lvl, forbid_halt=False)
                lc, lg = lg, lu + cfg_weight * (lg - lu)
                halt_lg = None if guide_halt else lc
                if stats is not None:
                    pc, pu, pg = (F.log_softmax(x[:, : self.K], -1) for x in (lc, lu, lg))
                    live = alive.float()
                    for key, val in (
                        ("kl", (pc.exp() * (pc - pu)).sum(-1)),
                        ("ent_cond", -(pc.exp() * pc).sum(-1)),
                        ("ent_used", -(pg.exp() * pg).sum(-1)),
                        ("n", torch.ones_like(live)),
                    ):
                        stats.setdefault(key, torch.zeros(self.D, device=dev))[lvl] += (
                            val * live
                        ).sum()
            u_halt = torch.rand(m, device=dev, generator=gh)  # drawn every level: aligned
            u_code = torch.rand(m, device=dev, generator=gc)
            q = self.sample_level(lg, lvl, temps[lvl], top_p, greedy, u_halt, u_code, halt_lg)
            q = torch.where(alive, q, torch.full_like(q, self.K))
            alive = alive & (q != self.K)  # <halt> ends the patch
            codes[:, lvl] = q
            zhat = zhat + self.books[lvl][q.clamp_max(self.K - 1)] * alive[:, None]
        w_flow = cfg_weight if flow_cfg_weight is None else flow_cfg_weight
        latent = self.residual(
            h_c,
            zhat,
            h_u,
            w_flow,
            residual_scale,
            flow_steps,
            gr,
            null_denoise=null_denoise,
            mean_beta=mean_beta,
            mean_draws=mean_draws,
        )
        return latent, (codes != self.K).sum(-1)

    @torch.no_grad()
    def residual(
        self,
        h_c: torch.Tensor,
        zhat: torch.Tensor,
        h_u: torch.Tensor | None = None,
        w_flow: float = 1.0,
        residual_scale: float = 1.0,
        flow_steps: int = 32,
        generator: torch.Generator | None = None,
        null_denoise: bool = False,
        mean_beta: float | None = None,
        mean_draws: int = 4,
    ) -> torch.Tensor:
        """Latents [M, d] = zhat + s * rho_hat, rho_hat by Euler integration of the (guided)
        flow velocity from residual_scale x N(0, I), given the codes' sum ``zhat``.

        ``null_denoise``: every velocity lies in ``b + col(W_out)``, so when the head is
        narrower than the token (width < d) the directions orthogonal to ``col(W_out)`` keep
        the initial noise untouched. With this option that leftover (and nothing else) is
        removed after the integration: the trajectory the head sees is unchanged, and those
        directions end at the head's constant ``b`` instead of ``residual_scale * eps``.

        ``mean_beta`` (a temperature on the residual): the result is
        ``mu + mean_beta * (sample - mu)``, where ``mu`` is the head's own estimate of the
        conditional mean residual, ``E_eps[eps + v(eps, t=0)]`` over ``mean_draws`` draws
        (at t = 0 the input is pure noise, independent of the data, so the optimal velocity
        there is ``E[rho | cond] - eps``). 1 is the plain sample; 0 is the mean given the
        sampled codes, and then the Euler integration is skipped (one flow evaluation)."""
        h_c = h_c.float()
        m, dev = h_c.shape[0], h_c.device
        cond_c = h_c + self.res_cond(zhat.to(h_c.dtype))
        cond_u = None if h_u is None else h_u.float() + self.res_cond(zhat.to(h_c.dtype))
        x = residual_scale * torch.randn(m, zhat.shape[-1], device=dev, generator=generator)
        x0 = x
        if null_denoise and self.flow.param == "x":
            raise ValueError(
                "null_denoise is for the velocity head; a clean-target head leaves no noise"
            )
        q = self.reach_basis().to(x.dtype) if null_denoise else None

        def velocity(xx, tt, reps=1):
            cc = cond_c.repeat(reps, 1)
            v = self.flow(xx.to(h_c.dtype), tt, cc).float()
            if cond_u is not None:
                vu = self.flow(xx.to(h_c.dtype), tt, cond_u.repeat(reps, 1)).float()
                v = vu + w_flow * (v - vu)
            return v

        mu = None
        if mean_beta is not None:
            if mean_draws < 1:
                raise ValueError("mean_draws must be >= 1")
            eps = torch.randn(mean_draws * m, zhat.shape[-1], device=dev, generator=generator)
            one = eps + velocity(eps, torch.zeros(len(eps), device=dev), mean_draws)
            if q is not None:
                one = one - (eps - (eps @ q) @ q.t())
            mu = one.reshape(mean_draws, m, -1).mean(0)
            if mean_beta == 0:
                return zhat.float() + self.res_rms * mu
        for i in range(flow_steps):
            x = x + velocity(x, torch.full((m,), i / flow_steps, device=dev)) / flow_steps
        if q is not None:
            x = x - (x0 - (x0 @ q) @ q.t())  # the initial noise outside col(W_out)
        if mu is not None:
            x = mu + mean_beta * (x - mu)
        return zhat.float() + self.res_rms * x

    @torch.no_grad()
    def reach_basis(self) -> torch.Tensor:
        """Orthonormal basis [d, r] of ``col(W_out)``: the only directions the flow head's
        velocity can move a sample in (r <= flow width). Cached per weight version."""
        w = self.flow.out.weight
        key = (w._version, w.device)
        if getattr(self, "_reach_key", None) != key:
            u, s, _ = torch.linalg.svd(w.detach().double(), full_matrices=False)
            self._reach_q = u[:, s > 1e-10 * s[0]].contiguous() if s[0] > 0 else u[:, :0]
            self._reach_key = key
        return self._reach_q


def branch_hidden(model, flow: dict, batch_size: int) -> torch.Tensor:
    """Upstream ``MultiModalityCausalLM.forward`` up to the image-token hidden states, for
    precomputed latents (``image_clip_embs``) — the same inputs, embeddings, masks and
    backbone call, returning ``hidden_states[:, -N:]`` instead of applying the linear head.
    """
    from einops import rearrange

    n_tok = bb.NUM_TOKENS
    z = flow["image_clip_embs"].to(model.dtype)
    ar = flow["ar_mask"].unsqueeze(-1)
    z_emb = model.mask_token * ar + z * (1 - ar)
    z_emb = z_emb + model.learnable_pos_emb
    text = model.vision_language_model.model.embed_tokens(flow["input_ids"][:, :-n_tok])
    emb = torch.cat((text, z_emb), dim=1)
    pos = rearrange(flow["position_ids"], "bsz k c -> k bsz c")
    out = model.vision_language_model(
        inputs_embeds=emb.to(model.dtype),
        use_cache=None,
        attention_mask=flow["attention_mask"].to(model.dtype),
        past_key_values=None,
        return_dict=True,
        position_ids=pos,
        image_position_mask=flow["image_position_mask"],
        t_emb=None,
    )
    return out["hidden_states"][:batch_size, -n_tok:]


def set_trainable_adarq(model, heads: AdaRQHeads) -> dict[str, int]:
    """As Bifrost-1 (branch + mask token + position embedding) but WITHOUT upstream's
    linear vision_head, which this arm does not use; plus the AdaRQ heads."""
    counts = bb.set_trainable(model)
    for p in model.vision_head.parameters():
        p.requires_grad_(False)
    n_head = sum(p.numel() for p in heads.parameters() if p.requires_grad)
    n_vh = sum(p.numel() for p in model.vision_head.parameters())
    return {
        "trainable": counts["trainable"] - n_vh + n_head,
        "frozen": counts["frozen"] + n_vh,
        "adarq_heads": n_head,
        "bifrost_linear_head": n_vh,
    }
