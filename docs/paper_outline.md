# Paper outline: the regression bottleneck in MLLM-to-diffusion bridges

Status 2026-12-29 (sections 6–8 updated; experiments close with GenEval and the cross-family
seeds). Target: ICML 2027 (abstract 14 January, paper 22 January). Every number
below is in `EXPERIMENTS.md`; "test" means Bifrost-1's ImageNet protocol (10,000 images, ADM
reference; the reduced recipe scores against `val_in100`), "val" means our 2,000-image held-out
slice (used only for tuning and diagnostics). Method decision 2026-12-16: **no semantic loss**.

Working titles:
- Beyond Regression: Generative Heads for MLLM-to-Diffusion Bridges
- Bridges That Average: The Regression Bottleneck in Unified Multimodal Generation

## 1. Problem

Latent bridges (Bifrost-1 and similar) let a frozen MLLM predict continuous image latents that
a diffusion model renders. The prediction is trained with mean-squared error. An MSE head
outputs the conditional mean of the latent given its context, whatever its size:

- **Averaging.** Bifrost-1's generated latents are more class-typical than real images (val
  ResNet top-1 0.888 vs 0.762 when real latents are rendered by the same ControlNet) and
  diversity collapses (test recall 0.246).
- **Capacity does not help.** A regression head 25× larger (105.4 M, the size of ours) on the
  same branch: held-out MSE identical to five digits (1.717), test 17.10 / 28.33 / 269.7 vs
  16.99 / 28.27 / 270.2. Extra training does not help either (+30k steps: 16.96 / 28.30 /
  269.5).

## 2. Analysis: the path from Bifrost-1 to AdaRQ-Flow (structure agreed 2026-12-17)

The paper tells the route we actually took, one ingredient at a time. Bifrost-1 as published
has no token noise and its guidance weight is 1 (off, with an empty-prompt negative); steps 1
and 2 are ours and need no training.

Full scale, Qwen2.5-VL-3B, ImageNet-1k, test (FID / sFID / IS / recall / top-1):

| step | what changes | result |
|---|---|---|
| 0 | Bifrost-1 as published (regression) | 16.98 / 28.30 / 266.5 / 0.246 / 0.895 (3 seeds) |
| 1 | + token noise at decoding (0.66, no guidance) | 11.37 / 20.41 / 206.9 / 0.438 / 0.826 (seed 0): diversity back, fidelity lost |
| 2 | + random-class guidance 2 | noise 0.33: 14.66 / 23.27 / 259.4 / 0.332 / 0.886 (3 seeds); noise 0.66: 13.05 / 20.32 / 242.3 / 0.378 / pending (seed 0): fidelity bought back |
| 3 | AdaRQ-Flow: the noise is replaced by a learned head (codes + flow) | temperature 0.25: 13.69 / 20.40 / 251.4 / 0.362 / 0.880 (3 seeds); 0.75: 10.83 / 18.92 / 213.7 / 0.458 / pending (seed 0) |

**Condition for telling it this way.** Every step moves along a fidelity–diversity trade-off,
so the steps are shown as curves (FID and sFID against IS or top-1), not as a ladder of single
numbers, and step 3's gain over step 2 is stated only at matched operating points. Where that
stands today:
- Full scale: at the guided baseline's IS (242.3) our curve, interpolated, gives FID 13.03 /
  sFID 19.91 / recall 0.386 against 13.05 / 20.32 / 0.378 — level on FID, small edge on sFID
  and recall. One seed; the measured point (ours at temperature 0.5) is queued.
- InternVL2.5-1B: sFID better at every matched point (−1.9 to −6.1), FID better at the
  high-fidelity end (−0.8 to −1.9), pass at the one covered baseline point (FID −0.23, sFID
  −2.26). Baseline slightly ahead on IS, precision and best top-1.
- Qwen-3B reduced recipe: ours ahead on FID (−0.3 to −1.2), behind on sFID (+0.8 to +1.6) at
  the nearest pairs; class accuracy pending.
- SmolVLM-500M: running.

What step 3 may claim beyond the numbers, only where the evidence holds:
- **Codes carry fidelity.** Without codes the same flow head has a ceiling (val IS ≤ 216,
  top-1 ≤ 0.838, at any guidance; ours 268.8 / 0.887); test, 3 seeds: 11.96 / 21.09 / 215.9 /
  top-1 0.835.
- **A learned scale instead of a hand-set one.** The baseline's absolute noise does not
  transfer: 0.33 is 24% of the regression error on Qwen and 93% on InternVL. (Stated relative
  to that error it does transfer, so this is a convenience, not a win.)

## 3. Method: AdaRQ-Flow

Replace the regression head by a generative one, trained with the same branch and data:
1. **Discrete adaptive residual codes** (K = 1024, depth ≤ 4, mean depth ≈ 2): decide *what*
   is drawn; decoded greedily, guided with a random-class negative.
2. **A flow-matched continuous residual**: decides *how* it looks. Full width (the latent's
   width), clean-target prediction, residual temperature at sampling.
Loss: code cross-entropy + flow loss. No probe, no labels beyond the prompt.

## 4. Contributions

1. **Diagnosis** of the regression bottleneck (typicality above real images, recall collapse)
   with two controls: neither capacity nor training budget removes it.
2. **A training-free remedy** for existing regression bridges: token noise + random-class
   guidance (Bifrost-1: FID 16.98 → 13.05–14.66, sFID 28.30 → 20.32–23.27).
3. **AdaRQ-Flow**, a hybrid discrete–continuous bridge head, and what it adds on top of (2).
4. **Design lesson for flow heads on high-dimensional latents:** a head copied from MAR cannot
   write 1,024 of the 2,048 latent directions; full width + clean-target prediction fixes it.
5. **First cross-family study of this bridge** (Bifrost-1 reports Qwen2.5-VL only): the
   branch re-implemented for InternVL2.5 and SmolVLM, with the finding that sampling settings
   must be matched per backbone.

## 5. Evidence still to place

- Controls (test, seed 0): equal budget 16.96 / 28.30 / 269.5; same capacity 17.10 / 28.33 /
  269.7, and with guidance + noise 14.54 / 23.37 / 263.0.
- Ablations (test, seed 0, guidance 2, temperature 0.25): semantic loss 14.29 / 20.50 / 255.3 /
  top-1 0.883 (no effect: dropped); width 1,024: 12.55 / 20.00 / 234.8 / 0.864; no guidance
  (semantic-loss head): 13.98 / 22.97 / 231.7 / 0.847.
- Diagnostics: IS decomposition; teacher-forced renders; rollout probe; rank-defect measurement
  of the copied flow head; latent spectrum (ρ = 0.66).

## 6. Gaps, in order of importance (2026-12-29)

Closed since 12-17: full-scale matched rows on 3 seeds (FID −0.44, sFID −0.80, recall +0.020);
full-scale temperature 1.0 (covers the diverse end); no-semantic-loss heads on every backbone;
SmolVLM; decoding steps and cost; Qwen cross-family margin on 3 seeds (FID −2.55 ± 0.49).
Open:
1. **Writing:** nothing drafted. Theory T1–T4 not written. Figures (trade-off curves per
   backbone, method diagram, sample grids) not made.
2. Running, last experiments (user, 12-29): GenEval for the text-to-image rows; cross-family
   seeds 1–2 for InternVL and SmolVLM.

## 7. Limitations and cautions

- Main evidence is ImageNet class-conditional; text-to-image is one small experiment (section
  9). One prior method (Bifrost-1), FLUX.1-dev.
- **Theory T2 must be worded carefully.** In latent space, isotropic noise can remove at most
  about a third of the Fréchet gap of a Gaussian proxy (ρ = 0.66). In image-space FID, noise +
  guidance closes most of the gap at full scale. Different spaces, so no contradiction, but the
  paper must not say noise "cannot" close the gap.
- Our Bifrost-1 reproduction is stronger than the published numbers (paper Table 1: 25.77 /
  53.67 / 98.57; ours 16.98 / 28.30 / 266.5); report "paper" and "our reproduction" as
  separate rows, never mixed.
- IS 5.7% below plain Bifrost-1 at temperature 0.25; guidance needs a second MLLM pass; head
  105 M vs 4 M; no efficiency claim.

## 8. What is called the baseline (user decision 2026-12-29)

"We report baseline as in published paper not the baselines we created."
- **Baseline = Bifrost-1 as published**: regression head, no token noise, no bridge guidance,
  default sampling settings — run by us on our protocol (ImageNet 16.98 / 28.30 / 266.5, 3
  seeds; COCO 22.96 / 84.62). The paper's own printed numbers (ImageNet 25.77 / 53.67 / 98.57;
  COCO-30k 23.02, zero-shot) appear as a separate, clearly labelled row; never mixed.
- **Guidance + token noise on Bifrost-1 is ours**, not a baseline: it is reported in the
  analysis as our training-free fix (the path table of section 2, steps 1–2), on ImageNet,
  across backbones and on COCO.
- **Consequence for the wording of claims:** the gain over the baseline has two parts, and
  the analysis table must show both — baseline → fix, and fix → AdaRQ-Flow. The learned head
  is credited only with the second part (full scale at matched quality: FID −0.44, sFID
  −0.80, recall +0.020 on 3 seeds; cross-family: larger; COCO: level on FID).

## 9. Text-to-image (COCO): how it is presented (user decisions 2026-12-29)

Experiment: both arms continued from their ImageNet weights on COCO captions (118k images,
256 px), tested on the 5,000 val2017 captions, seed 0, settings carried over from ImageNet and
**not tuned** ("Leave coco untuned").

- **Main comparison, Bifrost-1's own protocol** (default sampling settings, COCO FID as in its
  Table 3; GenEval pending): Bifrost-1 as published 22.96 (sFID 84.62) against ours 21.48 /
  17.77 (sFID 76.2 / 76.3). Stated as: 5,000 val2017 images, not COCO-30k (the 2014 validation
  images overlap our training set); trained on COCO, not zero-shot.
- **The training-free fix is reported as analysis** ("We will report the fix and pose it as
  analysis and future work"): guidance + token noise takes Bifrost-1 from 22.96 to 19.74 /
  17.85 on captions, i.e. the bottleneck and its remedy carry over from class names to
  free-form text. On captions at this data scale the learned head is level with that fix on
  FID (17.77 against 17.85), ahead on sFID and precision, behind on recall.
- **Future work:** whether the learned head's gain over the fix (clear on ImageNet and across
  backbones) appears on text at larger scale — more captioned data, higher resolution,
  sampling settings chosen for text; the code head over-fits a 118k-caption set within a few
  epochs (early stopping needed), which the regression head does not.
- **To be said plainly, not hidden:** our caption-retrieval measure (CLIP R@1) is lower for
  ours (0.36–0.39 against 0.44–0.45); the reference rows show why it is a weak axis here
  (real photos 0.377, real latents 0.416, FLUX alone 0.522).

