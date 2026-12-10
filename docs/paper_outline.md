# Paper outline: the regression bottleneck in MLLM-to-diffusion bridges

Status 2026-12-10. Framing agreed with the user. Every number below is in `EXPERIMENTS.md`;
"test" means Bifrost-1's ImageNet protocol (10,000 images, ADM reference), "val" means our
2,000-image held-out slice (used only for tuning and diagnostics).

Working titles:
- Beyond Regression: Generative Heads for MLLM-to-Diffusion Bridges
- Bridges That Average: The Regression Bottleneck in Unified Multimodal Generation

## 1. Problem

Latent bridges (Bifrost-1 and similar) let a frozen MLLM predict continuous image latents that
a diffusion model renders. The prediction is trained with mean-squared error. An MSE head
outputs the conditional mean of the latent given its context, whatever its size. We show this
is a structural bottleneck:

- **Averaging.** Bifrost-1's generated latents are more class-typical than real images (val
  ResNet top-1 0.888 vs 0.762 when real latents are rendered by the same ControlNet) and
  diversity collapses (test recall 0.246).
- **No knob escapes it.** Token noise and classifier-free-style guidance trade fidelity for
  diversity along one IS–FID line (e.g. test, seed 0: noise 0.66 → FID 11.37 / IS 206.9;
  guidance 2 + noise 0.33 → 14.70 / 260.5).
- **Capacity does not help.** A regression head 25× larger (105.4 M, the size of ours) on the
  same branch: held-out MSE identical to five digits (1.717) and test 17.10 / 28.33 / 269.7 vs
  16.99 / 28.27 / 270.2. Extra training does not help either (+30k steps: 16.96 / 28.30 /
  269.5).

## 2. Method: AdaRQ-Flow

Replace the regression head by a generative one, trained with the same branch and data:
1. **Discrete adaptive residual codes** (K = 1024, depth ≤ 4, mean depth ≈ 2): decide *what*
   is drawn; can be guided, decoded greedily, or tempered.
2. **A flow-matched continuous residual**: decides *how* it looks. Full width, clean-target
   prediction, with a semantic term (class-logit error of the implied latent under a frozen
   linear probe) and a residual temperature at sampling.

## 3. Contributions

1. **Diagnosis** of the regression bottleneck, with its signatures (typicality above real
   images, recall collapse, a single IS–FID line) and two controls showing that neither
   capacity nor training budget removes it.
2. **AdaRQ-Flow**, a hybrid discrete–continuous bridge head.
3. **Design lesson for generative heads on high-dimensional latents:** a flow head copied from
   MAR (built for 16-d tokens) cannot write 1,024 of the 2,048 latent directions; 23% of the
   real residual energy is unreachable and 65% of its held-out flow loss is an architectural
   floor. Full width + clean-target prediction: held-out flow loss 1.127 → 0.772, test IS
   209.8 → 263.1 (seed 0).
4. **Results under Bifrost-1's protocol** (3 seeds, test): see section 4.

## 4. Evidence

Main table (test, 3 seeds, mean ± s.d.):

| arm | FID | sFID | IS | P | R |
|---|---|---|---|---|---|
| Bifrost-1 (our reproduction) | 16.98 ± 0.09 | 28.30 | 266.5 | 0.938 | 0.246 |
| Bifrost-1 + guidance 2 + noise 0.33 | 14.66 ± 0.11 | 23.27 ± 0.09 | 259.4 ± 1.7 | 0.927 | 0.332 |
| AdaRQ-Flow, temperature 0.25 | 14.22 ± 0.18 | 20.59 ± 0.11 | 256.9 ± 2.1 | 0.929 | 0.357 |
| AdaRQ-Flow, temperature 0 | 14.23 ± 0.07 | 20.86 ± 0.15 | 258.4 ± 5.2 | 0.927 | 0.353 |

All six AdaRQ-Flow seeds beat all three seeds of both baselines on FID, sFID and recall. IS,
precision and class accuracy are level with the strengthened baseline; IS is 3.6% below plain
Bifrost-1.

Controls (test, seed 0): equal budget 16.96 / 28.30 / 269.5; same capacity 17.10 / 28.33 /
269.7, and with guidance + noise 14.54 / 23.37 / 263.0.

Ablation ladder (val IS; Bifrost-1 280.7): default sampler 53 → greedy codes 89 → guidance
154 → semantic flow loss 178 → leftover-noise removal 185 → residual temperature 221 →
full-width clean-target head 270.

Diagnostics: IS decomposition; teacher-forced renders (per-step parity with Bifrost-1);
rollout probe (class information is kept in the latents, lost at rendering); rank-defect
measurement of the copied flow head.

## 5. Gaps, in order of importance

1. **"Why codes?" ablation (needed by this framing):** the same full-width flow head without
   discrete codes, trained on the same branch; val then test seed 0. Not run. ~11 h + 6 h.
2. **Text-to-image:** design B-lite (3B, 64 tokens, both arms continued from their ImageNet
   branches on ~1M BLIP3o images, ControlNet fine-tuned once on real latents and shared;
   GenEval + DPG-Bench) — awaiting the user's OK on the shared ControlNet fine-tune and disk.
   See `docs/t2i_plan.md` for the alternatives.
3. **Theory note:** the MSE ceiling (any head's optimum is E[z | h]) and why the narrow
   velocity head leaves noise in the complement of col(W_out). Writing only.
4. **Synthetic rank-defect experiment** (CPU): error of a narrow flow head vs latent dimension.

## 6. Limitations to state

- All evidence in one framework: Qwen2.5-VL, FLUX.1-dev, the Bifrost-1 bridge.
- Not a limitation but a point to present carefully: our Bifrost-1 reproduction is *stronger*
  than the published numbers, so we compare against the stronger baseline. Paper: Table 1
  FID 25.77 / sFID 53.67 / IS 98.57, Table 4 (64 steps) 18.64 / 43.64 / 156.01; ours 16.98 /
  28.30 / 266.5. The IS pipelines agree (FLUX.1-dev alone: paper 157.46, ours 156.6), so on IS
  both Bifrost-1 arms and AdaRQ-Flow (256.9) are far above the published 156. FID/sFID use an
  unknown pipeline in the paper and are not comparable across tables; report "Bifrost-1
  (paper)" and "Bifrost-1 (our reproduction)" as separate rows, never mixed.
- IS 3.6% below plain Bifrost-1; guidance needs a second MLLM pass; head 105 M vs 4 M; no
  efficiency claim.
