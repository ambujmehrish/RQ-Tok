# AdaRQ-Flow — Falsification Plan

Every claim in `NOVELTY.md` is paired here with an experiment that can **kill** it. The
rules below are pre-registered: they are decided now, before any number exists, so that
a disappointing result is a finding rather than a tuning target.

---

## 0. Ground rules

**R1 — Effect-size floor (no marginal gains).** A claim counts as supported only if the
improvement is **≥ 10% relative** on the primary metric **and** the gap exceeds
**2× the pooled seed standard deviation**. Anything smaller is recorded as *no effect*,
regardless of p-value. A 2% FID delta is not a result.

**R2 — Seeds.** n ≥ 3 seeds per arm; report mean ± std. Single-seed numbers are never
reported as outcomes.

**R3 — Matched controls.** Every comparison holds constant: trainable parameter count,
optimizer/schedule, training steps, data, and — critically for C3 — the **mean token
budget**. A win bought with more tokens or more parameters is not a win.

**R4 — Pre-declared direction.** Each claim states what result refutes it. Post-hoc
metric substitution is prohibited: the primary metric is fixed before the run.

**R5 — Ablations must bite.** Any ablation used as evidence must be covered by
`tests/test_ablations_effective.py`, which asserts the mechanism is actually removed.
(This rule exists because three ablations in this repo were previously silent no-ops
that would have manufactured null results.)

**R6 — Capability claims outrank metric claims.** C5/C6 assert things baselines cannot
do at *any* hyperparameter. These are pass/fail, not effect sizes.

---

## Protocol — follow Bifrost-1 exactly (decided 2026-11)

The baseline is **Bifrost-1** (Lin et al., arXiv 2508.05954, NeurIPS 2025), run under its
own experimental protocol. Conclusions are drawn **only** from held-out test-set results;
pilots (E0) decide nothing.

**What upstream released.** Code: `github.com/HL-hanlin/Bifrost-1` @ `3047de2` — inference
only (GenEval / DPG-Bench generation); no training code, data pipeline or ImageNet setup.
Weights: `hanlincs/Bifrost-1` — the Table 3 model (Qwen2.5-VL-7B, 256 visual tokens at
448 px, linear head, MSE, latent ControlNet with 4 double + 1 single FLUX.1-dev blocks).

### Test vs validation — binding rules (decided 2026-11)

Every reported number follows Bifrost-1's protocol and comes from a **test** set; nothing
is reported from validation data.

| | role | Level A | Level B |
|---|---|---|---|
| **test** | the only source of reported results; each final model scored once per seed | GenEval (553 prompts), DPG-Bench (1065 prompts) — the benchmarks' official evaluation sets | Bifrost-1 §5.1: 10K samples, classes uniform over 1000, FID / sFID / IS against the ADM ImageNet-256 reference batch. Secondary (ours, reported separately): FID against the 50,000 ImageNet **validation** images, which no stage ever trains on |
| **validation** | training dynamics and hyper-parameter tuning only; never reported | — (no training) | the fixed 10,000-image slice held out of ImageNet train: held-out losses during training, and any setting the paper and upstream leave open (e.g. the ControlNet micro-batch if 48 does not fit) |
| **train** | fitting only | — | ImageNet train minus the validation slice |

Settings the paper or upstream fixes are used as given; validation may only choose what
they leave open, and any such choice is recorded here before test scoring. The test runs
on the final checkpoint at the fixed training budget, identically for both arms.

**Winning and losing are decided on the test set only.** A validation pilot may choose a
setting to carry forward; it never shows that one method beats another. In particular, the
2,000-image pilot FIDs (held-out reference) are small-sample numbers: AdaRQ-Flow F's 32.04 vs
Bifrost-1's 29.83 there does not mean the two are close. Their IS (89 vs 281), precision
(0.71 vs 0.94) and class top-1 (0.57 vs 0.89) show a large gap, and on the test set the
default AdaRQ-Flow sampler trails by 11 FID (28.38 vs 16.98).

**Level A result — GenEval (job 1506427): Bifrost-1 reproduced, 0.804 vs paper 0.81.**
Released checkpoint, official script, calibrated scorer. By task: single object 0.997,
two object 0.922, counting 0.713, colors 0.838, position 0.718, color attribution 0.638
(the paper reports only the overall score).

**Level A result — DPG-Bench (job 1506473): Bifrost-1 reproduced, 77.88 vs paper 77.67.**
Scorer calibration first (job 1506472): SD v1.5 61.42 vs ELLA's published 63.18 (band
±2.0) — PASSED. Both over ELLA's 1064 scorable prompts (D2). **Level A is complete:** the
released Bifrost-1 checkpoint with its official script reproduces both published
benchmark numbers (GenEval 0.804 / 0.81, DPG-Bench 77.88 / 77.67) on our scorers.

### Level A — reference reproduction (released checkpoint, official script)

`scripts/bifrost1/setup.sbatch` then `scripts/bifrost1/generate.sbatch` (one H200 each).
Generation uses upstream defaults unchanged: seed 42, 4 images per prompt, MAR decoding
with one step per token (256), cosine mask schedule, `cfg_weight` 1.0, FLUX 28 steps,
ControlNet scale 0.7, guidance 3.5, 512 x 512 output. Targets (paper Table 3, 7B):
**GenEval 0.81, DPG-Bench 77.67, COCO-30k FID 34.35, MJHQ-30k FID 16.21.**
This anchors our evaluation stack; it is *not* a head-to-head (62M training images,
16 GB200 — not reproducible on 3 H200).

Deviations from upstream, each forced by a missing file and kept minimal:
- **A1** `bifrost/models/mar/utils.py` is imported but not shipped. `sample_orders` is
  reproduced from MAR (one random permutation per sample, NumPy global RNG, unseeded as
  upstream); `random_masking` is unused at inference and raises if called.
- **A2** DPG-Bench prompts are not shipped; taken from the benchmark's own repo
  (`TencentQQGYLab/ELLA` @ `3c228f1`, 1065 prompts).
- **A3** `av==14.3.0` in upstream `requirements.txt` no longer has files on PyPI, and
  14.4.0 has no Python 3.11 wheel; `av==14.2.0`, the nearest release with one, is
  installed instead. No upstream code imports `av`.
- **A4** `protobuf` is unpinned upstream and today resolves to a release that rejects the
  generated code in the pinned `sentencepiece==0.1.99`, breaking FLUX's T5 tokenizer;
  `protobuf==3.20.3` is pinned, with the also-unpinned `google-api-core==2.24.2` and
  `googleapis-common-protos==1.69.2` (March 2025, the upstream era) that accept it.
Upstream NumPy RNG is unseeded, so decoding orders vary run to run; reported as-is.
A benchmark that cannot finish inside the 24 h job limit is generated in shards: the
unmodified script runs from a work dir holding a contiguous slice of the official
prompt files (`scripts/bifrost1/shard_prompts.py`), and `merge_shards.py` rebuilds
the full layout, checking every GenEval folder against the official metadata line.
FLUX is re-seeded with the same seed for every prompt, so sharding changes no image.

**Scoring stacks are calibrated before use.** GenEval (`djghosh13/geneval` @ `af4902f`,
mmdetection 2.x @ `e9cae2d`, Mask2Former Swin-S + CLIP ViT-L-14) is run with its own
evaluator and thresholds. Deviation **E1**: its environment pins PyTorch 1.12 / CUDA 11.3,
which cannot target the H200 (sm_90), and the evaluator asserts CUDA; the scorer is
rebuilt with torch 2.0.1+cu118 and mmcv-full 1.7.1 compiled for sm_90. Only the
packages the evaluator imports are installed, at GenEval's own pins
(`scripts/bench/geneval_requirements.txt`); `clip-benchmark` 1.4.0 declares torch<2 and
is installed without its dependency check (its zero-shot colour classifier was verified
on torch 2.0); `pytorch-lightning` 1.9.5 replaces 1.4.2 for the calibration generator.
Because the stack changed, it must first reproduce GenEval's published Stable Diffusion
v1.5 score (0.43, regenerated with GenEval's own generator and defaults) within ±0.02;
until that passes, no GenEval number is reported (`scripts/bench/geneval_score.sbatch
CALIBRATE=1`).

**GenEval calibration result (vhpc01 H200, job 1506374): PASSED.** SD v1.5 regenerated with
GenEval's generator and defaults, scored by the rebuilt evaluator:

| task | ours | GenEval paper |
|---|---|---|
| single object | 0.953 | 0.97 |
| two object | 0.384 | 0.38 |
| counting | 0.366 | 0.35 |
| colors | 0.758 | 0.76 |
| position | 0.035 | 0.04 |
| color attribution | 0.045 | 0.06 |
| **overall** | **0.423** | **0.43** |

Every task is within 0.02 of the published value, so deviation E1 does not change the scorer.

**Bifrost-1 reference generation (Level A).** GenEval: 553 prompts x 4 images, job
1506357, 17.6 h on one H200 (~115 s per prompt). DPG-Bench: 1065 prompts in 4 shards,
jobs 1506375-78, 8.6-8.9 h each.

DPG-Bench uses ELLA's own scorer (`TencentQQGYLab/ELLA` @ `3c228f1`, mPLUG-large judge),
imported unmodified. Its requirements are unpinned and today resolve to versions that
cannot load mPLUG, so the environment is a lock file verified to run the judge correctly
(`scripts/bench/dpg_requirements.lock.txt`: modelscope 1.13.3, transformers 4.38.2,
datasets 2.18.0, fairseq 0.12.2 — the benchmark's release era; torch 2.5.1+cu124).
Deviation **D1**: ModelScope 1.13 can no longer download from today's hub, so mPLUG is
downloaded by a current ModelScope CLI and loaded from disk; nothing else changes. The
scorer silently skips images that raise, so every run must score all grids or fail —
with one exception that is ELLA's own: its `prepare_dpg_data` skips CSV row 0
(`if i == 0: continue`), proposition 1 of `partiprompts97`, so that prompt raises
`KeyError(1)` for every model and the official script averages **1064** prompts. That
exclusion is reproduced, not patched (D2); any other failure stops the job.
Calibration: SD v1.5 must reproduce ELLA's published 63.18 (Table 4) within ±2.0 —
wider than GenEval's band because ELLA does not publish its SD v1.5 sampling settings
(diffusers defaults: 512 px, 50 steps, guidance 7.5). Bifrost-1's own DPG grids are scored
exactly as its script saves them (2x2 grid with 2-px padding, scored at 512-px tiles).

**ImageNet-256 scorer (Level B test).** OpenAI's ADM evaluation suite
(`openai/guided-diffusion` @ `22e0df8`, `evaluations/evaluator.py`, unmodified, with its
Inception-v3 graph and the ImageNet-256 reference batch) — the suite that computes sFID,
as reported by Bifrost-1 §5.1. Its requirements say `tensorflow-gpu>=2.0`; the environment
is a lock verified here: tensorflow-cpu 2.15.1, numpy 1.23.5 (numpy >= 1.24 removed `np.bool`,
which the evaluator's precision/recall uses), oneDNN off; two runs on the same inputs are
bit-identical. Calibration (`scripts/bench/adm_score.sbatch CALIBRATE=1`) must reproduce the
README's published ADM-G + ADM-U numbers — IS 215.837 (±1.0), FID 3.9426 (±0.05), sFID
6.1404 (±0.10), Precision 0.8265 (±0.005), Recall 0.5309 (±0.005) — before any model is
scored. Secondary test reference: the 50,000 ImageNet validation images, same 256 crop as
training (`levelb/val_ref.py`).
First calibration attempt (job 1506465, on an H200 node): IS 215.837158 matched, then FID
raised "Imaginary component 0.0646" inside the evaluator. Diagnosis (`scripts/bench/adm_diag.*`):
the same lock, commit and official batches reproduce the published FID/sFID with a real
sqrtm off-cluster (3.94257 / 6.14043; scipy 1.15.3, 1.11.4, 1.10.1 identical; every OpenBLAS
kernel type and thread count tried) and on a vhpc CPU node (job 1506499: IS 215.83711, FID
3.94257, sFID 6.14043). The H200-node failure was not reproduced elsewhere; the most likely
cause is BLAS threading on that node, not proven. Scoring therefore runs CPU-only (the
evaluator is tensorflow-cpu) with BLAS threads pinned to the allocated CPUs, the node and
CPU are recorded with every result, and the full five-number calibration is rerun on that
setup before any model is scored.

**ADM calibration result (vhpc01 CPU partition): PASSED.**

| metric | published (ADM-G + ADM-U) | ours | tolerance |
|---|---|---|---|
| IS | 215.837 | 215.8371 | ±1.0 |
| FID | 3.9426 | 3.9426 | ±0.05 |
| sFID | 6.1404 | 6.1404 | ±0.10 |
| Precision | 0.8265 | 0.8256 | ±0.005 |
| Recall | 0.5309 | 0.5288 | ±0.005 |

FID, sFID and IS — the Bifrost-1 §5.1 metrics — match to the reported precision.
Precision/recall (not part of the protocol) are within tolerance.

### Level B — controlled head-to-head (paper §5.1, ImageNet 256 x 256)

The protocol the paper ran on a single GH200, which a single H200 matches. Both arms use
identical backbones, data, epochs and evaluation; only the bridge differs.

| item | Bifrost-1 (retrained by us) | AdaRQ-Flow |
|---|---|---|
| MLLM | Qwen2.5-VL-3B, frozen, + trainable vision branch (LMFusion copy of QKV/MLP/norms) | same |
| bridge | 64 continuous CLIP latents (224 px -> 8x8 post-merger), linear head, **MSE** | adaptive RVQ codes + flow-matching residual |
| masking | MAR, ratio ~ truncated N(1.0, 0.25) on [0.7, 1.0] | same |
| renderer | latent ControlNet (4 double + 1 single), FLUX.1-dev frozen, flow-matching loss | same |
| epochs | vision branch 16, ControlNet 2 | same |
| decoding | 64 steps (one per token), random order | same step budget |
| FLUX inference | 28 steps, scale 0.7, guidance 3.5 | same |
| test | 10K samples, classes uniform over 1k; FID / sFID / IS | same |

Paper reference for the baseline: **FID 25.77, sFID 53.67, IS 98.57** (Table 1).

Values the paper does not state, fixed **before** training and identical for both arms:
Qwen size (3B: a trainable 7B branch with Adam does not fit 141 GB; upstream's own
checkpoint paths name a `QwenVL3B ... 224res_64tokens` run); vision-branch optimizer
(upstream paths name `lr5e4_warm5k_step50k`); batch size; ImageNet class prompt; FID
reference statistics (ADM ImageNet-256 reference batch, as in MAR/xAR which the paper
follows). Each is recorded here, with its source, before the first training run.

**Level B implementation spec (fixed before any training; source in brackets).** The
baseline trains upstream's own released modules — `MultiModalityCausalLM` (its training
`forward` and MSE loss), `Conversation.t2i_prompt`, `FluxControlNetModel` and
`FluxControlNetPipeline` from `HL-hanlin/Bifrost-1@3047de2` — inside a loop we write,
because upstream released no trainer. AdaRQ-Flow uses the same modules and changes only
the bridge (head + loss + sampler), so the comparison isolates the bridge.

*Data.* ImageNet-1k train `[paper §4]`; a fixed, seeded 10,000-image slice of train is
held out for monitoring only `[ours]`. Prompt = the first English name of the
class from the dataset's `classes.py` `[ours: unstated]`. Image: resize short side to
256 (bilinear) + centre crop 256 → FLUX VAE input `[diffusers train_controlnet_flux.py]`;
the same crop resized to 224 → Qwen2.5-VL visual tower → 8x8 = 64 post-merger latents of
width 2048 `[upstream path name 224res_64tokens; paper §5.1 uses 64 tokens]`; the
224 view is the 256 crop resized bicubically, so the latent grid is aligned with the FLUX
token grid. No flip. The frozen tower's latents are computed once
(`levelb/precompute.py`, fixed batch 32 in dataset order — upstream's visual tower
uses eager attention over one block-diagonal matrix per batch, memory ~ batch^2, and
upstream ships window tables for exactly bsz 32 at 224 px) and fed to upstream's forward
as `image_clip_embs`, which it accepts; both arms and the ControlNet read the same file.

*Stage 1 — vision branch.* Qwen2.5-VL-3B frozen; branch = per-layer copies of
q/k/v/o, MLP, both RMSNorms and the final norm, **initialised from the MLLM's weights**
`[paper §3.2; upstream add_vision_* creates them randomly — the copy is ours, required by
the paper]`; plus mask token, learnable position embedding and linear head. Mask ratio ~
truncated N(1.0, 0.25) on [0.7, 1.0], random order `[paper §3.2]`; MSE over all 64
positions `[upstream forward]`. lr 5e-4, 5k warmup `[upstream path name]`, batch
128 `[upstream path name t2i128]` — on one H200 as 4 accumulated micro-batches of 32
(exact: one sort and one mask draw per batch, each part weighted by its share; for
AdaRQ-Flow the sums are divided by the whole batch's target counts), since 128 in one pass
does not fit 141 GB — 16 epochs `[paper §5.1]`; optimiser and schedule are
the HF `Trainer` defaults implied by upstream's `TrainingArguments`: AdamW (0.9, 0.999),
eps 1e-8, no weight decay, linear decay after warmup, grad-norm clip 1.0, bf16 autocast
`[upstream uses transformers.TrainingArguments]`. The held-out slice is evaluated (fixed
subset, fixed masks) for monitoring only; the test uses the FINAL checkpoint at the fixed
budget, the same rule for both arms, so held-out data cannot favour either.

*Stage 2 — latent ControlNet.* `FluxControlNetModel.from_transformer` with 4 double +
1 single blocks; Qwen latents enter through upstream's `NHWCUpsampleBlock` (2x
transposed conv: the 8x8 bridge grid -> FLUX's 16x16 token grid) and a zero-initialised
linear `[upstream controlnet_flux.py]`, sized for 2048-d instead of upstream's hardcoded
3584 (7B) `[forced by 3B]`. Trained on ground-truth Qwen latents (decoupled training
`[paper §3.3]`), loss = MSE(v, noise − x0), logit-normal timesteps (0, 1), guidance
input 3.5, AdamW lr 5e-6, betas (0.9, 0.999), wd 1e-2, eps 1e-8, grad clip 1.0, constant
lr with 500 warmup steps, T5 at 512 tokens `[diffusers defaults, paper §4]`, batch 48
`[paper §4]`, 2 epochs `[paper §5.1]`. Notes on the diffusers defaults: its
`get_scheduler("constant")` ignores the 500 warmup steps, so the lr is constant from step 0;
its loss is unweighted (logit-normal only samples timesteps); `mixed_precision` is bf16 with
an fp32 ControlNet (accelerate's behaviour); gradient checkpointing is on (memory only).
The 1000 class prompts are encoded once with FLUX's own `encode_prompt` (frozen encoders,
so exact). The builder refuses if FLUX has fewer blocks than requested, since upstream's
`strict=False` copy would otherwise leave them random. **One ControlNet serves both arms**: both bridges
emit latents in the same Qwen space, so the renderer is held fixed and only the bridge
differs.

*Sampling.* MAR decoding with one step per token (64), cosine schedule, random order,
guidance `uncond + 1.0 * (cond - uncond)` `[upstream inference, ported line for line in
levelb/sample.py]`. Upstream's guidance slices the flattened predictions per step, which
is valid only if exactly one token is revealed per step; simulated for 64 and 256 tokens
and asserted on every batch. Upstream leaves NumPy unseeded; each batch is seeded from
(seed, index) so sample sets are reproducible; FLUX 28 steps, ControlNet scale 0.7, guidance 3.5 `[paper §4]`;
10,000 samples with classes uniform over 1,000 `[paper §5.1]`; scored against the ADM
ImageNet-256 reference batch (FID, sFID, IS).

*AdaRQ-Flow arm (same backbone, branch, loop; only the bridge differs).*
`levelb/adarq_tokenizer.py`, `levelb/adarq_model.py`, `levelb/train_adarq.py`.
- **Stage 0:** adaptive RVQ on the precomputed Qwen latents. Per-depth codebooks of K = 1024
  with a reserved zero codeword, D_max = 4, EMA 0.99, dead-code reinit below 0.5, fitted at
  full depth on the train split (20k steps x 64 images). The halting threshold is chosen on
  the validation slice for a **mean depth of 2.0** — a rate choice fixed here, not tuned for
  quality. Codes are prefix-nested, so the threshold only truncates them.
  **Result (vhpc01):** tau 0.76055 gives validation mean depth 2.000 (patches at depth
  1/2/3/4: 132355 / 46359 / 22217 / 55069), mean relative residual 0.699, residual RMS
  1.4013. Files: `codes_train.npy`, `tokenizer.pt`, `tokenizer.json` in
  `$LEVELB_ROOT/adarq_tok`; `train_adarq.sbatch` reuses them.
- **Heads on upstream's hidden states** (`branch_hidden` reproduces upstream's training forward
  exactly; upstream's MSE loss is recovered bit for bit): a depth-autoregressive code head,
  `W_k LN(h + P(zhat^(k)) + e_k)` over K + 1 symbols, no halt at level 1; a flow-matching residual
  head (AdaLN MLP, width 1024, 3 blocks) on the residual normalised by its RMS, conditioned on
  `h + Q(zhat)`, 4 timesteps per token. Loss = CE (masked patches, levels up to the first halt)
  + flow loss. Upstream's linear head is unused and frozen; head sizes are logged against it.
- **Training:** identical to the Bifrost-1 arm (seed, data order, masks, optimiser, schedule,
  budget, held-out monitoring, final checkpoint).
- **Sampling:** the same MAR loop. The revealed patch's codes are sampled depth by depth from
  guided logits (guidance on raw logits, then halt forbidden at level 1), then its residual by
  32 Euler steps of the guided velocity; guidance weight 1.0 as in the Bifrost-1 arm. The same
  ControlNet renders both arms.

**Training observation (held-out slice; monitoring only) and the second AdaRQ-Flow run —
declared before any test-set number exists.** The Bifrost-1 branch finished its 158,880
steps with held-out MSE falling throughout (2.047 at 5k → 1.717 at the end). The
AdaRQ-Flow code head overfits: held-out code cross-entropy reaches its minimum 2.365 at
step 75,000 (~7.5 epochs) and rises to 2.501 by 135,000, while training cross-entropy keeps
falling (1.944 at 137k); from ~70k the held-out value worsens right after each epoch
boundary (steps ≈ 9,930·n) and recovers mid-epoch, the signature of memorising training
images. The flow (continuous residual) loss keeps improving (1.211 → 1.129). Only the
latest checkpoint is kept, so no step-75k weights exist.

Decision (user, 2026-11-10), fixed now:
1. **Primary, as pre-registered:** both arms tested at the final checkpoint of the 16-epoch
   budget. Unchanged.
2. **Second, validation-tuned AdaRQ-Flow run:** identical in everything (seed, data order,
   masks, optimiser, 5k warmup, linear decay, micro-batching, held-out monitoring) except
   the budget, `--total-steps 75000` — the held-out code-CE minimum of run 1 — so the
   schedule decays to zero there and the step-75,000 final checkpoint is tested.
   Selected from the held-out slice only (the user's rule: validation for
   hyperparameter tuning). Output `branch_adarq_tuned`, samples `adarq_tuned_seed{0,1,2}`.
   The Bifrost-1 arm needs no such run: its held-out loss improved to the end of its
   budget. Both AdaRQ-Flow results are reported, each against the same Bifrost-1 result.

**Overfitting diagnostic (job 1507688, `levelb/adarq_diag.py`; final 16-epoch weights;
2,048 held-out + 2,048 train images; reproduces the stored codes 1.0000).**

H1 — memorisation through the visible tokens. Code CE (all targets), train vs held-out:

| masked | train | held-out | gap |
|---|---|---|---|
| 0.70 | 1.4582 | 2.4280 | +0.970 |
| 0.80 | 1.5429 | 2.4808 | +0.938 |
| 0.90 | 1.7193 | 2.5434 | +0.824 |
| 1.00 | 3.1491 | 3.1963 | +0.047 |

The gap vanishes when nothing is visible: the head recognises training images from the
visible latents and recalls their codes. Confirmed.

H2 — the hard code labels are arbitrary near ties (held-out, mask 0.90): the tokenizer's
own choice is a near-tie at 74.1% of positions (2nd-nearest within 5% of the nearest
distance; 87.9% within 10%); 50.5% of the head's wrong top-1 predictions are within 10% of
the true code's distance (median ratio 1.098); the head already puts 51.7% of its
probability on codewords within 10%; top-1 accuracy 0.236. In 2048-d, distances to the 1,024
codewords crowd together, so cross-entropy on the index rewards recalling an arbitrary
per-image tie-break. Confirmed. Median d2²−d1² per level on train: 214.5, 61.4, 27.5, 18.2.

3. **Third AdaRQ-Flow run, soft code targets (declared now, before any test number):**
   identical to run 1 (16 epochs, final checkpoint) except the code loss: each code target
   becomes q(j) = softmax_j(−‖r − c_j‖² / T_k) over the K codewords, r the residual before
   level k; `<halt>` targets stay hard; the flow loss, sampling and everything else are
   unchanged. T_k = median(d2² − d1²) at level k over 1,024 train images (fixed seed),
   measured by the trainer and recorded in its config — a rule fixed here from the train
   split, not tuned on held-out or test. Output `branch_adarq_soft`, samples
   `adarq_soft_seed{0,1,2}`. Both soft and hard held-out code CE are logged; the diagnostic
   is rerun on its final weights. All three AdaRQ-Flow results are reported.

**Test results — seed 0 of 3 (10,000 samples, classes uniform; calibrated ADM evaluator).**

| arm | reference | FID | sFID | IS | Precision | Recall |
|---|---|---|---|---|---|---|
| Bifrost-1 (retrained) | ADM (primary) | 16.9908 | 28.2704 | 270.2169 | 0.9388 | 0.2424 |
| AdaRQ-Flow, 16 epochs | ADM (primary) | 28.0659 | 28.5093 | 56.4303 | 0.6163 | 0.6422 |
| Bifrost-1 (retrained) | ImageNet val (secondary) | 19.2532 | 31.5077 | 270.2169 | 0.9026 | 0.2395 |
| AdaRQ-Flow, 16 epochs | ImageNet val (secondary) | 24.6369 | 31.7164 | 56.4303 | 0.5618 | 0.6469 |

- Faithfulness gate: passed (16.99 ≤ 30.9). Our baseline is better than the paper on every
  metric (paper: FID 25.77, sFID 53.67, IS 98.57), most of all IS; some unstated protocol
  detail differs (prompt template, evaluation details). The head-to-head is unaffected: both
  arms share everything but the bridge.
- AdaRQ-Flow (16 epochs, as pre-registered) is worse on the primary FID by 65% (+28% on
  the secondary reference); sFID is equal within 1%. It has far higher recall (0.64 vs
  0.24) and far lower precision and IS: more diverse, less class-faithful samples. The
  regression bridge outputs the conditional mean latent (prototypical, low-diversity
  images); the sampled bridge draws codes and a flow residual. Consistent with the code
  head's overfitting (diagnostic above).
- Not yet decisive: seeds 1–2 and the two declared variants (75k steps; soft code
  targets) are pending. Both arms sample with guidance 1.0 and temperature 1.0 (upstream's
  inference); for a sampled bridge these set the quality/diversity trade-off. Any tuning
  of them would use a validation FID on the held-out slice, for both arms, never a test
  reference — not done.

**Reproduction concern (open).** The baseline is far *better* than the paper (FID 16.99 vs
25.77, sFID 28.27 vs 53.67, IS 270 vs 98.6). The one-sided gate passes, but a baseline that
beats the published number by this much means our setup is not the paper's, so the
comparison would not be against Bifrost-1 as published. Checked: no real data reaches the
sampler (both arms start from mask tokens; dataset latents are never read); upstream's own
code gives FLUX the text prompt in ControlNet training and in inference, as we do.
Calibration point that needs no training: the paper's Table 1 row "FLUX.1-dev" (the
backbone alone) is FID 51.20, sFID 224.82, IS 157.46, and the paper states that Bifrost-1
lowers IS relative to it. `levelb.sample --arm flux` generates that row under our protocol
(same class draw, class prompt, 256 px, 28 steps, guidance 3.5, same scorer). If it
reproduces 51/157, our protocol matches and the gap is in training; if ours is far better
too, the difference is in the protocol (prompt to FLUX, resolution, evaluation), to be
found by reproducing that row before the baseline is rerun under it.

**Result (FLUX-only, seed 0, ADM reference): FID 24.8120, sFID 52.1073, IS 156.5616,
Precision 0.8710, Recall 0.1838** (paper: FID 51.20, sFID 224.82, IS 157.46).
- Generation matches: IS needs no reference and depends only on the samples; ours is
  within 0.6% of the paper's. Prompt, resolution and FLUX settings reproduce theirs.
- Scoring does not: for the same sample distribution the paper's FID is ~2.1× ours and
  its sFID ~4.3×. The paper's FID/sFID pipeline (reference set or implementation; not
  stated) is on a different scale from the calibrated ADM evaluator, so absolute FID/sFID
  cannot be compared with the paper.
- Normalised by the FLUX anchor, our Bifrost-1 is not "too good": FID ratio
  Bifrost/FLUX is 0.685 ours vs 0.503 paper (sFID 0.543 vs 0.239).
- IS is a real difference, from training: both FLUX anchors ≈ 157; the paper's Bifrost-1
  lowers IS (98.6), ours raises it (270.2, precision 0.94, recall 0.24): our trained
  bridge drives FLUX toward prototypical class images.
- The pre-registered gate (FID ≤ 30.9) assumed the paper's scale and cannot be applied as
  written. An anchor-normalised version (FID ratio within 20% of 0.503, i.e. ≤ 0.604) is
  not met (0.685). Decision on the gate: pending (user). The head-to-head is unaffected
  (same generation, same scorer); AdaRQ-Flow seed 0 (FID 28.07, IS 56.4) is below the
  FLUX-only anchor on both.

**Hypothesis for the paper's FLUX row (stated before testing).** Upstream generates at
`height = t2i_resolution × 16/14` (the bridge's token grid: 224 → 256 px, as ours), but the
backbone-only row has no token grid, and FLUX called without a size generates at its
default 1024×1024. Fed to the evaluator (bilinear to 299 without antialiasing) against a
256-px reference, 1024-px images would keep IS (≈157, as observed) and inflate FID and
especially sFID — the paper's pattern (2.1× FID, 4.3× sFID relative to ours). Test:
`ARM=flux RES=1024` (TAG `flux1024`), scored with the same evaluator (a) directly and (b)
after antialiased downscaling to 256 (`RESIZE=256`). If (a) reproduces 51.20 / 224.82 /
157.46, the evaluator matches the paper, the FLUX row was generated at 1024, and the
Bifrost-1 gap (ours vs Table 1) is a model difference to be found in training/sampling.

**Result: hypothesis rejected.** FLUX at 1024 px, seed 0: scored directly FID 23.170 /
sFID 49.483 / IS 167.45; downscaled to 256 first FID 24.747 / sFID 49.291 / IS 153.32
(256-px FLUX: 24.812 / 52.107 / 156.56). Generation size does not produce the paper's
51.20 / 224.82. Next: the reference-set search (ADM 64/128/512, ImageNet-val squashed,
held-out 10k) and the question to the authors.

**Reference-set search (plain FLUX 256 px, seed 0; IS 156.56 under every reference):**

| reference | FID | sFID | Precision | Recall |
|---|---|---|---|---|
| ADM 256 (ours) | 24.812 | 52.107 | 0.871 | 0.184 |
| ADM 512 | 25.098 | 52.548 | 0.857 | 0.189 |
| ADM 128 | 29.057 | 64.723 | 0.873 | 0.143 |
| ADM 64 | 76.348 | 110.571 | 0.665 | 0.030 |
| ImageNet val, centre crop | 25.406 | 54.498 | 0.815 | 0.190 |
| ImageNet val, squashed | 26.003 | 49.606 | 0.821 | 0.187 |
| held-out train 10k | 27.803 | 66.862 | 0.872 | 0.191 |
| paper (Table 1) | 51.20 | 224.82 | — | — |

No reference set reproduces the paper's FLUX row; with the 1024-px test, generation size and
reference choice are both ruled out. The paper's FID/sFID pipeline remains unknown (question
to the authors pending).

**Tuned AdaRQ-Flow (75k steps), 3 seeds (ADM):** FID 29.829 / 30.174 / 30.317 = 30.11 ± 0.25,
sFID 28.05–28.63, IS 51.3–51.8, precision 0.61–0.62, recall 0.64–0.65 (val reference FID
26.22 / 26.53 / 26.62). Worse than the 16-epoch run (28.38 ± 0.33): stopping at the held-out
code-CE minimum does not help. (Seed 2 may have been sampled after the separate-stream change;
same distribution at default settings.)

**IS of real images (anchor).** The ADM reference batch itself (10,000 real ImageNet images,
activations with the evaluator's own code, off-cluster): **IS 337.85**; its FID against the
batch's stored statistics is 3.90 — the stored statistics are presumably from a larger image
set, so ~3.9 is the finite-sample floor at 10k. Against it: Bifrost-1 (ours) 266.5 = 79% of
real; plain FLUX 157 = 46%; paper Bifrost-1 98.6 (Table 1) / 156.0 (Table 4); AdaRQ-Flow 56.1
= 17%. Our Bifrost-1's IS is below real images, not above: it is high because the bridge
reliably conveys the class, which plain FLUX often misses. Its limitation is diversity
(recall 0.25), not an IS anomaly. The paper's Table 1 value is below plain FLUX, unlike ours.

**ADM recalibration on an H200 node (job 1508105, vhpc13, Intel Xeon 6760P, 8 pinned BLAS
threads): FAILED** — IS 215.837158203125, then FID raised `Imaginary component
0.06457371957532043`, identical to every digit to the first H200-node attempt (job 1506465,
unpinned threads). So it is deterministic and tied to that CPU, not to thread count. Its IS
equals our off-cluster value to every digit, so the activations are identical; replaying the
FID step off-cluster on those activations under OpenBLAS kernels Prescott, Core2, Penryn,
Nehalem, Atom, Barcelona, Haswell (plus SkylakeX, Cooperlake, SapphireRapids, Zen,
Sandybridge earlier) always gives a real sqrtm and FID 3.9426. The calibrated setup remains
the CPU partition (vhpc05, AMD EPYC 7413); the scoring job refuses any other CPU type, so
the soft-target scorings queued behind this calibration cannot run.

**Cause found (H200-node diagnostic, job 1508122, vhpc13, Xeon 6760P).** The node's statistics
equal ours to every digit (IS 215.837158203125, mean sum 484.324591524899, trace
159.40084783863261). The fault is numpy's own matrix product: with the OpenBLAS kernel it
selects by itself (numpy 1.23.5's bundled OpenBLAS reports "Cooperlake"; scipy's reports
"SkylakeX"), the covariance product sums to 137135.17 instead of 142402.55, and the square
root turns complex (imaginary 0.0646 — the observed failure; 1 thread: product 136794.55,
imaginary 0.164). Same without TensorFlow in the process, and with OPENBLAS_CORETYPE=
SapphireRapids. With SkylakeX, Haswell or Prescott kernels the product is bit-identical to
the correct one (142402.55221067026) and FID = 3.9425650421 (published 3.9426). A library
fault on this CPU, not the evaluator: `adm_score.sbatch` now sets OPENBLAS_CORETYPE=SkylakeX
on that CPU model only and records the core in every result; calibration on an H200 node
must pass with it before any scoring there (pending the user's go-ahead). Training and
sampling are unaffected: their heavy linear algebra runs on the GPU through PyTorch.

**ADM recalibration on an H200 node with the fix (job 1508131, vhpc13, Xeon 6760P,
OPENBLAS_CORETYPE=SkylakeX): PASSED** — IS 215.8372 (published 215.837), FID 3.9426
(3.942565042), sFID 6.1404, Precision 0.8256 (0.8265 ± 0.005), Recall 0.5289 (0.5309 ±
0.005). Same five numbers as the CPU-node calibration (vhpc05: FID 3.942567012, Precision
0.8256, Recall 0.5288). `ADM_CALIBRATED` now names the Xeon 6760P, so scoring from here on
runs on H200 nodes; all earlier test scores were computed on the AMD CPU node.

**Soft-target AdaRQ-Flow training finished** (158,880 steps): held-out hard code CE ended at
2.603 (minimum 2.545 at 85k; the hard-target run's minimum was 2.365), flow loss 1.169. Its
overfitting is milder but its code prediction is worse. Sampled (3 × 10,000, default
sampler, jobs 1508106–08), not yet scored (awaiting a valid calibration on the scoring node).
Generated depth histogram (1/2/3/4), identical across seeds: 42.1 / 15.3 / 8.4 / 34.2 %, mean
2.35 — deeper than the tokenizer's 51.7 / 18.1 / 8.7 / 21.5 % (mean 2.00): the soft-target
heads halt later than the data does.

**Soft-target AdaRQ-Flow test results (3 seeds × 10,000; scored on H200 nodes, SkylakeX):**

| reference | FID | sFID | IS | Precision | Recall |
|---|---|---|---|---|---|
| ADM (primary) | 41.537 ± 0.659 | 31.163 ± 0.202 | 39.13 ± 0.54 | 0.542 | 0.623 |
| ImageNet val | 37.265 ± 0.593 | 34.340 ± 0.223 | 39.13 ± 0.54 | 0.485 | 0.633 |

Per-seed FID (ADM): 40.793 / 42.050 / 41.767. Worse than the hard-target run on every
metric (FID 28.38 → 41.54, +46%; sFID 28.61 → 31.16; IS 56.1 → 39.1; precision 0.616 →
0.542; recall 0.649 → 0.623) — the first variant that also loses sFID. Soft targets flatten
the code distribution, and sampling it at temperature 1 is even more random, consistent with
its worse held-out hard code CE (2.60 vs 2.37) and deeper codes (34% at depth 4). This
supports the code-sampling hypothesis behind the planned sweep: randomness in code
selection, not overfitting, is what costs FID.

**H200 scoring cross-check:** Bifrost-1 seed 0 rescored on an H200 node (vhpc14, SkylakeX):
FID 16.991, sFID 28.270, IS 270.217, P 0.939, R 0.242 — identical to its CPU-node score, so
scores from the two node types are interchangeable.

**Test results — 3 seeds (10,000 samples each; calibrated ADM evaluator).** Mean ± std:

| arm | reference | FID | sFID | IS | Precision | Recall |
|---|---|---|---|---|---|---|
| Bifrost-1 (retrained) | ADM (primary) | 16.977 ± 0.093 | 28.301 ± 0.030 | 266.5 ± 3.2 | 0.938 | 0.246 |
| AdaRQ-Flow, 16 epochs | ADM (primary) | 28.380 ± 0.325 | 28.611 ± 0.110 | 56.1 ± 1.0 | 0.616 | 0.649 |
| Bifrost-1 (retrained) | ImageNet val | 19.198 ± 0.142 | 31.507 ± 0.018 | 266.5 ± 3.2 | 0.902 | 0.237 |
| AdaRQ-Flow, 16 epochs | ImageNet val | 24.917 ± 0.299 | 31.839 ± 0.127 | 56.1 ± 1.0 | 0.560 | 0.651 |

Per-seed FID (ADM): Bifrost-1 16.991 / 16.878 / 17.062; AdaRQ-Flow 28.066 / 28.716 / 28.358.
**Decision rule (≥10% FID improvement, >2σ): not met — AdaRQ-Flow (pre-registered,
16 epochs) is 67.2% worse on the primary FID (58σ), 29.8% worse on the secondary.** sFID is
within 1.1%. Caveat: the baseline is not yet confirmed faithful to the paper (see above),
so this is a result of our setup; the direction and size of the gap are not in doubt.

AdaRQ-Flow, validation-tuned budget (75k steps), seed 0: FID 29.829 / sFID 28.052 /
IS 51.79 (ADM); FID 26.223 (val) — slightly worse than the 16-epoch run's seed 0 (28.066),
so stopping at the held-out minimum of the code CE does not close the gap. Seeds 1–2 and
the soft-target run pending.

**Next: code-sampling sweep on the existing 16-epoch AdaRQ-Flow checkpoint (validation only;
declared before any pilot runs; not queued until the running jobs finish).**
- Sampler (`AdaRQHeads.sample_level`): halting is gated — halt vs continue is drawn from the
  ORIGINAL halt probability softmax(ℓ)[K]; only when continuing are temperature / top-p /
  greedy applied, to the K ordinary codes alone. At T = 1 without filtering this equals the
  previous categorical sampler (tested). Level 1 never halts. Separate random streams for
  codes, halting, residuals (torch) and token order (NumPy) and the renderer, so a setting
  changes only what it targets. The generated depth histogram is logged against the
  tokenizer's (1/2/3/4: 51.7 / 18.1 / 8.7 / 21.5 %) as a diagnostic, not a target.
- Fixed: 16-epoch checkpoint, w = 1, 32-step residual solver with unit noise, FLUX settings.
- Configurations (code temperatures T1..T4 / filter on ordinary codes): A 1,1,1,1 / none
  (baseline); B 0.8×4 / none; C 1×4 / top-p 0.95; D 0.8×4 / top-p 0.95; E 0.7,0.85,1,1 /
  top-p 0.95; F greedy ordinary codes (halting and residual still sampled). Starting values,
  not established optima.
- Pilot: 2,000 class-balanced samples (2 per class), validation seed 100, identical prompts,
  token orders and renderer seeds across configurations; Bifrost-1 at the same size and seed
  as reference. Scored ONLY against the held-out 10k (the scoring job refuses any other
  reference for N ≠ 10,000): FID / sFID / precision / recall, plus requested-class top-1/top-5
  with a fixed classifier (torchvision ResNet-50 IMAGENET1K_V2; ceiling = the same classifier
  on 2,000 real held-out crops). Pilot FIDs are compared only with each other.
- Looked for: a large precision and class-accuracy gain that keeps part of the recall
  advantage. If greedy codes (F) barely help, stop on code temperature and examine the
  residual and the rollout. Survivors are confirmed at 10,000 × 3 seeds on the test set as a
  declared variant; the pre-registered 16-epoch result stays as reported.
- Then, in order: residual initial-noise scale α ∈ {1, 0.8, 0.6} on the winning code sampler
  (empirical; the flow was trained with unit noise, so α is not a principled temperature),
  and the rollout-mismatch diagnostic below.

**Sweep result (validation only, 2026-11-23; 2,000 class-balanced samples, seed 100,
held-out 10k reference; not a test result, not comparable with the 10k ADM-reference
numbers).**

| pilot | FID | sFID | IS | P | R | top-1 | top-5 | depth 1/2/3/4 % (mean) |
|---|---|---|---|---|---|---|---|---|
| A (T 1, no filter) | 46.71 | 121.87 | 53.2 | 0.602 | 0.625 | 0.425 | 0.683 | 44.8/15.2/8.4/31.7 (2.27) |
| B (T 0.8) | 40.59 | 119.25 | 62.4 | 0.649 | 0.658 | 0.484 | 0.736 | 44.9/15.6/8.4/31.2 (2.26) |
| C (top-p 0.95) | 43.77 | 120.63 | 55.7 | 0.630 | 0.652 | 0.443 | 0.689 | 44.2/15.4/8.4/32.0 (2.28) |
| D (T 0.8, top-p 0.95) | 40.62 | 118.56 | 61.6 | 0.629 | 0.660 | 0.483 | 0.730 | 44.2/15.7/8.4/31.7 (2.28) |
| E (T 0.7,0.85,1,1, top-p 0.95) | 37.92 | 118.29 | 68.3 | 0.653 | 0.666 | 0.511 | 0.753 | 44.4/15.3/8.4/31.8 (2.28) |
| F (greedy codes) | **32.04** | **115.76** | **89.3** | **0.713** | **0.678** | **0.572** | **0.822** | 45.1/16.6/8.6/29.7 (2.23) |
| Bifrost-1 (reference) | 29.83 | 110.71 | 280.7 | 0.942 | 0.676 | 0.888 | 0.990 | — |

Class-accuracy ceiling (same classifier, 2,000 real held-out crops): top-1 0.9145, top-5
0.9905; inflated because the classifier was trained on ImageNet train (published val
top-1 80.9 %). Reading:
- Monotone in code sharpness; greedy ordinary codes (F) are best on every metric: FID −31 %
  vs A, within 2.2 of Bifrost-1's pilot FID, and recall is not lost (0.678 vs 0.676).
- Gated halting kept depth stable across all settings (mean 2.23–2.28); the generated
  depth over-uses level 4 vs the tokenizer (≈30 % vs 21.5 %) and under-uses level 1.
- Precision and class identity remain far below Bifrost-1 (P 0.71 vs 0.94; top-1 0.57 vs
  0.89; IS 89 vs 281). Code-selection randomness explains much of the FID gap but not the
  class-identity gap, so the next steps target the residual and the rollout.
- Per the declared plan, F (and E as runner-up) are candidates for confirmation at
  10,000 random-class samples × 3 seeds with the ADM reference; not yet run.

**Reveal schedule.** With 64 steps for 64 tokens, upstream's clamps (at least one token per
step, at most masked − 1) make every step reveal exactly one token, so the cosine schedule
has no effect: the rollout is linear. Asserted on every sampled batch.

**Training–sampling mismatch (both arms; diagnostic planned).** Training masks at least 45
of 64 tokens, so the branch sees at most 19 visible tokens, all real; a rollout reaches 63
visible tokens, all generated. To measure on held-out data: prediction quality with real vs
generated visible latents at matched visible counts, and with ground-truth vs sampled code
prefixes, by rollout stage. A sharp drop with generated context points to a training change
(wider mask ratios, exposure to imperfect context) rather than more aggressive filtering.

**Evaluation-protocol conformance (test results).** Paper §5.1/§4 → ours: 10K samples →
10,000 per seed; classes "randomly sampled from 1k categories" → uniform random, seeded;
256×256 → 256; 64 MAR decoding steps, random order → same (one token per step); bridge
guidance not stated → upstream default 1.0; FLUX 28 steps, ControlNet scale 0.7, guidance
3.5 → same; FID / sFID / IS → same (+ precision/recall as extras). Not stated in the paper:
the FID implementation and reference statistics ("following [MAR, xAR]") → OpenAI's ADM
evaluator with its 256-px reference batch, calibrated; the prompt text → the class name
(reproduces the paper's plain-FLUX IS). The code-sampling sweep is a validation procedure,
not this protocol (2,000 class-balanced samples, held-out reference, class accuracy); any
setting it selects is re-run under this exact protocol (10,000 random-class samples × 3
seeds, ADM reference) before a result is reported. The Bifrost-1 arm is never changed.

**Faithfulness gate.** Our retrained Bifrost-1 must reach FID <= 30.9 (within 20% of
25.77). If it does not, the baseline is not faithful and no comparison is reported until
it is fixed.

**Decision rule.** Validation: a fixed 10K-image slice held out from ImageNet train, used
only for checkpoint selection. Test: the 10K-sample FID/sFID/IS evaluation, run once per
final checkpoint, 3 sampling seeds. AdaRQ-Flow is reported better only if FID improves by
>= 10% relative **and** by more than 2 sigma over the seeds (R1); anything else is
reported as no improvement. Marginal gains are not claimed.

---

## E0 — Headroom pilot. **Pre-flight check, NOT a decision gate.**

*Scope decision (2026-11):* E0 runs on CLIP ViT-B/32 at 224 px (49 patches) — a small
proxy, not the Qwen2.5-VL + FLUX bridge. It checks that the tokenizer, allocators and
measurement work end to end on real images. It does **not** decide the thesis; that is
decided only by the trained system on a held-out test set against the baselines (C1–C6).

*Run this before building the learned allocator, and before any A100 hours are spent on
C3.* The central thesis is that non-uniform bit allocation matters. If it doesn't, no
amount of allocator engineering will help.

**Setup.** Fit the tokenizer. Fix a mean depth `d̄`. Compare three allocation policies at
**identical mean rate**:

| Policy | Allocation |
|---|---|
| `uniform` | every patch gets depth `d̄` |
| `random` | per-patch depth drawn i.i.d., mean `d̄` |
| `oracle` | greedy: iteratively give the next code to the patch whose extra code most reduces **downstream** error (renderer output, not latent L2) |

**Measure.** Renderer-output quality (rFID / LPIPS) vs. mean rate.

**Kill criterion.** If `oracle` improves on `uniform` by **< 10% relative**, the
premise — that allocation matters — is false. **Stop. Do not proceed to C3.** Report the
negative result; it is a genuine finding about generative bridges.

**Configuration prerequisites (learned from the first run of E0).** Both are required or
the measurement is confounded:
- `tokenizer.include_zero_code = True` — otherwise extra codes can *increase* error
  (27.5% of patches) and adaptive depth is rewarded for avoiding that, not for allocating.
- `tokenizer.shared_codebook = False` — with a shared codebook, depth 1→4 buys only 1.7%
  (vs 26.1% per-depth), so no allocator can show a gain regardless of the thesis.

**Headroom is measured against the i.i.d. null, not against zero.** Even latents with no
semantic structure show non-zero oracle gain (measured +6.8%) from per-sample
quantization luck. Only gain *in excess of* the i.i.d. baseline is evidence for
content-aware allocation.

**Result on real data (2026-08, `scripts/smoke_test.sh`).** *Correction: these "64" images were 20 distinct photographs repeated (ISSUES.md F15); the effective n is 20 and the numbers below must be re-measured on distinct images before being cited.* 64 real COCO val2017 images
→ real CLIP-B/32 → 3136 patch latents, matched mean depth 2.5:
`oracle vs uniform +34.2%`, `oracle vs random +34.1%` → **PROCEED** (well clear of the
10% floor; the random control confirms the gain is content-aware). Note the shipped
threshold rule already captures ~100% of that headroom on latent-L2, so C3's learned
allocator must be judged on **downstream** distortion, not latent L2.

**Downstream distortion is now wired** (`--downstream`). The decoder is the *real
frozen CLIP tower suffix*: quantize at layer `L`, replay layers `L..end`, compare the
final CLIP embedding. Verified bit-exact against the true embedding (max|diff| = 0.0).
Because self-attention mixes patches, distortion is **non-separable** and the Lagrangian
oracle does not apply — `allocate_greedy_downstream` performs the honest greedy search
over actual decoder output (`O(budget x N)` decoder passes, so it is the expensive path).

**Status: UNDERPOWERED, not an outcome.** Two small runs disagreed sharply — headroom
+15.7% with latent-L2 capturing 66% (8 images), versus +45.4% with latent-L2 capturing
98% (6 images); the `random` control itself moved from -0.3% to +12.9%. At this sample
size the estimate is dominated by which images are drawn. The report now prints the
per-image spread and refuses to issue a verdict below 32 images. Per R2 this needs
>= 32 images and >= 3 seeds before any conclusion — including any claim that latent-L2
is or is not the wrong criterion.

**The powered run is `scripts/e0_downstream_64.sbatch`** — 64 distinct real images x
3 seeds, run sequentially on ONE vhpc01 H200, fully offline from the prefetched cache.
The same job also re-measures the latent-L2 E0 on those 64 distinct images (F15). It
aggregates across seeds and applies R1/R2 automatically: it refuses below 3 seeds,
reports UNDERPOWERED below 32 images, and returns INCONCLUSIVE when the 2-sigma lower
bound on headroom falls under the 10% floor. All six verdict branches are exercised.

**Result — downstream E0 pre-flight (2026-11, vhpc01 H200, job 1506210).** 64 distinct
COCO val2017 images x 3 seeds (seeds vary the tokenizer fit; the images are fixed),
CLIP ViT-B/32 quantized at layer 8, mean depth 2.49 / D_max 4, cosine distortion of the
final CLIP embedding:

| metric | mean | std |
|---|---|---|
| headroom (downstream oracle vs uniform) | **+31.1%** | 3.5% |
| latent-L2 oracle vs uniform | +22.4% | 2.8% |
| random vs uniform (control) | −0.1% | 1.4% |
| criterion gap (share of headroom latent-L2 misses) | 27.9% | 1.2% |

**Pre-flight passes** (the script prints PROCEED; read it as "the instrument works and shows headroom", not as a decision). The 2-sigma lower bound on headroom (24.1%) clears the 10% floor
(R1); n = 64 >= 32 images and 3 seeds (R2); random is indistinguishable from uniform, so
the gain is content-aware, not rate variance. Per-image gain spread is large (±18–25%),
so the image-level variance is tested separately by the 512-image rate sweep
(mean depth 1.5 / 2.5 / 3.0).
What this does **not** show: the oracle sees the true distortion (a learned policy will
recover only part of it); the decoder is the CLIP tower suffix, a semantic proxy, not
FLUX; and nothing here measures image quality. C3 still needs the real renderer.

**Latent-L2 re-measurement on 64 distinct images (F15).** Oracle vs uniform: +9.6%,
+10.1%, +10.5% over 3 seeds (mean 10.1% ± 0.5%; 2-sigma lower bound 9.2%), i.e. at the
10% floor. The earlier "+34%" came from 20 images repeated and is withdrawn. On latent
L2 alone the pre-flight is INCONCLUSIVE; the downstream measure shows the larger effect.
The per-seed lines also printed a threshold-rule gain (+11–12%, "117% of headroom")
that was **not rate-matched** — the threshold ran at its own rate, not the budget. That
report bug is fixed: the number is now shown only when rate-matched.

**512-image rate sweep (jobs 1506211–13, 3 seeds each, same-data fit — see F17).**

| mean depth | downstream headroom | latent-L2 oracle | random | criterion gap |
|---|---|---|---|---|
| 2.49 | +11.3% ± 6.5% | +3.3% ± 3.0% | +0.2% ± 0.6% | 73% ± 11% |
| 3.00 | +10.1% ± 4.0% | +2.4% ± 2.0% | 0.0% ± 0.0% | 78% ± 19% |

With 8x more images the downstream headroom fell from +31% to about +10–11%. It stays
positive at both rates and random stays at zero, so the signal is content-aware, but it is
noisy across tokenizer fits. **Known flaw in all of the above (F17):** the tokenizer was
fitted and scored on the same images, which favours small sets. E0 now holds out images.

**How these numbers are used.** E0 is a pilot on a small proxy and decides nothing — small
sets can swing either way (+31% at 64 images, ~+10% at 512). Conclusions about the thesis
come only from the trained system on the held-out test set, against the Bifrost-1 baseline
under Bifrost-1's own protocol.

**Interpretation guard.** `random` is the load-bearing control. If `random ≈ oracle`,
the gain comes from *rate variance*, not from *content-aware* allocation, and the
"adaptive" claim collapses even if the oracle beats uniform.

---

## Claims

### C1 — A hybrid discrete+continuous interface beats a purely continuous one

- **Arms:** `baseline` (codes+flow) vs `continuous_flow` (no codes, flow).
- **Control:** identical head module and parameter count; identical decode step count.
- **Primary metric:** FID. **Secondary:** GenEval.
- **Refuted if:** `continuous_flow` is within 10% of `baseline` on FID.
- **Confound to rule out:** the discrete arm also gets confidence-ordered decoding.
  Re-run `baseline` with random reveal order to separate "codes" from "code-derived
  decode ordering".

### C2 — The distributional objective, not head capacity, is what matters

- **Arms:** 2×2 factorial — {codes, no codes} × {flow, mse}:
  `baseline`, `continuous_flow`, `hybrid_mse`, `continuous_mse`.
- **Control:** all four use the **same head module** (`FlowResidualHead`), so parameter
  count is identical by construction; only the objective and sampler differ.
- **Primary metric:** sample **diversity** (mean pairwise LPIPS across samples per fixed
  prompt) — a sharper probe of mode-averaging than FID. **Secondary:** FID.
- **Refuted if:** the mse arms match the flow arms on diversity. That would mean the
  mode-averaging argument is wrong for this interface.

### C3 — Content-adaptive rate dominates fixed rate **at equal mean budget**

This is the central claim. It is also the easiest to accidentally fake.

- **Arms:** `fixed_depth` at `D ∈ {2,4,8}` vs adaptive, **tuned so the adaptive arm's
  measured mean depth equals the fixed arm's `D`** (verify the realized mean, do not
  assume it).
- **Negative control:** `random` allocation at the same mean rate (from E0).
- **Primary metric:** the **rate–quality frontier** (FID vs mean tokens/image), not a
  point estimate.
- **Supported only if:** adaptive dominates fixed across the frontier — at least 3
  operating points, each clearing R1 — **and** beats `random` at equal rate.
- **Refuted if:** adaptive matches fixed at equal mean rate, **or** matches `random`.
  Either outcome means the halting criterion carries no content information.
- **Known risk:** the current halting rule thresholds *reconstruction* residual norm,
  which `NOVELTY.md` §6 argues is the wrong signal. A negative result here is
  informative about **the criterion**, not necessarily about the thesis — but it must be
  reported as a refutation of the shipped mechanism.

### C4 — Training the renderer on the code space removes a real train/inference gap

- **Arms:** `baseline` vs `no_exposure_fix` (`train_on_dequantized=False`).
- **Mechanism check (already automated):**
  `tests/test_ablations_effective.py::test_exposure_flag_changes_renderer_conditioning`.
- **Primary metric:** FID gap between renderer-fed-ground-truth-latents and
  renderer-fed-model-latents. The claim is specifically that this *gap* shrinks.
- **Refuted if:** the gap is unchanged, i.e. the mismatch was never the bottleneck.

### C5 — Inference-time rate control *(capability, pass/fail)*

- **Test:** one trained checkpoint, decoded at ≥ 4 distinct token budgets, produces a
  monotone rate–quality curve without retraining.
- **Fails if:** quality is non-monotone in rate, or budgets cannot be varied at decode
  time.
- **Why it matters:** no fixed-rate interface can do this at any setting. Not an effect
  size — a capability that exists or doesn't.

### C6 — Understanding is preserved *exactly* *(capability, pass/fail)*

- **Test:** the frozen backbone's outputs must be **bit-identical** with the generation
  branch attached vs. detached. Assert tensor equality, do not compare benchmark scores.
- **Fails if:** any deviation. This is a structural property of the architecture; an
  approximate result means something is leaking.

---

## Confound register

Checked explicitly, because each could manufacture a false positive:

1. **Token budget** — adaptive arms must not spend more tokens on average (C3).
2. **Parameter count** — flow vs mse share one module (C2); code-head size varies with
   `D_max`, so `depth_*` arms must be parameter-compensated elsewhere or reported with
   the discrepancy stated.
3. **Decode compute** — `steps` controls unmask rounds; ODE integration steps are a
   *separate* axis. Report both; do not let one arm silently get more NFEs.
4. **Loss balance** — `flow_loss_weight` must be tuned per scale. At `base_gpu` the raw
   CE and flow magnitudes differ ~100×; an untuned run trains one head only, and any
   ablation on the starved head is uninterpretable.
5. **Codebook usage** — report a **usage histogram over eval data**, not the EMA
   `cluster_size` statistic, which is inflated toward uniform by construction
   (see `ISSUES.md`). A collapsed codebook can mimic "adaptive depth".
6. **Renderer target realism** — the CPU stand-in regresses toward a *randomly
   initialized* projection. Loss curves from that configuration measure optimizer
   plumbing, not generative quality, and must never be cited as evidence.

---

## What would make us abandon the direction

Stated in advance, so it is a decision rather than a negotiation:

- **E0 headroom < 10%** → allocation doesn't matter for this bridge. Stop.
- **E0 `random` ≈ `oracle`** → content-awareness doesn't matter; at most a rate-variance
  story remains, which is not worth a paper.
- **C3 refuted with a learned allocator** (not merely the shipped threshold) → the
  central claim is false. Publish the negative result: "adaptive rate allocation does not
  help generative bridges" is a useful finding.
- **C1 and C2 both refuted** → the hybrid interface has no advantage; the remaining
  contribution is the capability claims (C5/C6) alone, which is a workshop note, not a
  paper. Say so rather than inflating it.

## Queued 2026-11-23: sampler confirmation on test, residual-noise pilot on validation

- **Test (decides).** Sampler F (greedy ordinary codes), chosen on validation **before** any
  test scoring, is the primary sampler; E (T = 0.7, 0.85, 1, 1, top-p 0.95) is reported
  alongside it, not picked between on test. Exact Bifrost-1 protocol: 10,000 random-class
  samples × seeds 0, 1, 2, FID / sFID / IS (+P/R) vs the ADM reference; ImageNet-val FID
  secondary. Class top-1/top-5 on seed 0 for F, E and Bifrost-1. Requests `2026-11-23-test-*`.
- **Validation (tunes only).** Residual-noise scale α ∈ {0.8, 0.6} on sampler F; α = 1 is
  pilot F. Same pilot protocol (seed 100, 2,000 class-balanced, held-out reference). If an α < 1
  wins on validation, that setting gets its own full test run before any claim. Requests
  `2026-11-23-alpha-*`.


### Test results 2026-11-24: sampler F (primary) and E (ADM reference, 3 × 10,000, seeds 0–2)

| arm | FID | sFID | IS | P | R | top-1 / top-5 (seed 0) |
|---|---|---|---|---|---|---|
| Bifrost-1 | 16.98 ± 0.09 | 28.30 | 266.5 | 0.938 | 0.246 | 0.895 / 0.989 |
| AdaRQ-Flow, default sampler | 28.38 ± 0.33 | 28.61 | 56.1 | 0.616 | 0.649 | — |
| AdaRQ-Flow, F (greedy codes) | **15.50 ± 0.13** | **24.35** | 90.7 | 0.719 | 0.604 | 0.579 / 0.831 |
| AdaRQ-Flow, E | 21.36 ± 0.15 | 26.08 | 70.5 | 0.671 | 0.629 | 0.502 / 0.756 |

Mixed result on test: F beats Bifrost-1 on FID (−1.5, ~10 seed s.d.), sFID and recall, and
loses on IS (91 vs 267), precision and class accuracy (0.58 vs 0.89). Validation pilots ranked
F behind Bifrost-1 on FID (32.04 vs 29.83); the test reversed that, as the rule above warns.
ImageNet-val FID (secondary): Bifrost-1 19.20 ± 0.14, default 24.92 ± 0.30, F 13.65 ± 0.08, E 18.63 ± 0.16. F/E were scored on H200 nodes (OpenBLAS SkylakeX), Bifrost-1 on the CPU partition; the H200 cross-check of Bifrost-1 seed 0 matched (16.991 vs 16.99). Validation α pilots, class top-1: α 1 0.572,
0.8 0.615, 0.6 0.641 (α = 0.6 not yet run on test).

### IS decomposition on the test samples (2026-11-24; `levelb/is_decomp.py`, seeds 0–2)

ln IS = H(p(y)) − E[H(p(y|x))], with the evaluator's own Inception network; every job
reproduced the IS on record. ResNet-50 columns from `class_accuracy --per-class`.

| arm | IS | H(p(y)) | eff. classes | E[H(p(y\|x))] | top prob > 0.5 | same-class argmax agreement | ResNet top-1 | p(requested) |
|---|---|---|---|---|---|---|---|---|
| real (ADM reference batch) | 337.85 | 6.826 | 922 | 1.004 | 0.910 | — | — | — |
| Bifrost-1 | 266.55 | 6.822 | 918 | 1.237 | 0.879 | 0.895 | 0.892 | 0.386 |
| AdaRQ-Flow F | 90.75 | 6.814 | 910 | 2.306 | 0.595 | 0.587 | 0.580 | 0.222 |
| AdaRQ-Flow E | 70.50 | 6.798 | 896 | 2.543 | 0.528 | 0.514 | 0.497 | 0.188 |
| AdaRQ-Flow default | 56.09 | 6.775 | 876 | 2.748 | 0.476 | 0.447 | 0.432 | 0.158 |

- Class spread is equal across arms (and equal to real images); the whole IS gap is
  per-image uncertainty (F vs Bifrost-1: 1.069 of the 1.077 nats).
- The deficit is spread over classes: F is below Bifrost-1 in 95% (ResNet top-1) / 98.6%
  (Inception KL) of the 1,000 classes; the worst 10% of classes carry ~21% of the gap; per-class
  correlation between the arms is 0.55–0.57.

### Diagnosis against the closest literature (2026-11-24)

Closest work: HART (2410.10812; discrete tokens + residual diffusion MLP), MAR (2406.11838),
TokenBridge (2503.16430), BLIP3-o (2505.09568; flow matching vs MSE on CLIP features),
Bifrost-1 (2508.05954). Weaknesses of AdaRQ-Flow as built, each tied to a fact on record:

1. **Unguided sampling against a mean regressor.** Both arms run `cfg_weight = 1.0` and train
   with prompt dropout 0 (upstream's settings). Bifrost-1's MSE head outputs the conditional
   mean, which needs no guidance; AdaRQ-Flow samples. Sampled class-conditional token models
   without guidance score IS 60–200 and 220–290 with it (MAR Table 1: AR+CE 60.8 → 227.3,
   MAR+CE 146 → 278); AdaRQ-Flow's 56–91 is in the unguided range. Guidance cannot be
   switched on for the existing checkpoint: it never saw an empty prompt.
2. **The codes do not carry "the big picture".** Stage 0 leaves a mean relative residual of
   0.699 at mean depth 2: about half the latent's energy is in the residual. HART's premise is
   the opposite (discrete tokens alone decode well; the residual is detail, so a 37M MLP with 8
   steps is enough).
3. **Residual head too small for its job.** A per-token MLP (width 1024, 3 blocks; MAR's head
   for 16-dim VAE tokens) models a 2048-dim residual holding half the signal. BLIP3-o models
   64 CLIP tokens jointly with a 1.4B diffusion transformer and reports capacity matters.
   Consistent with the α pilots: less residual noise is monotonically better (α 1 → 0.6).
4. **Shallow depth-autoregressive code head** (one linear readout per level). TokenBridge: head
   capacity 3M → 94M moves FID 2.88 → 1.94; independent prediction is far worse.
5. **Mask-ratio mismatch (≤ 19 visible in training, up to 63 at sampling) is standard MAR
   practice** and works there; downgraded from prime suspect to a secondary one.

### Step 0 (queued 2026-11-24): where is class information lost? Validation only, H200 only

No training. All on the validation setup of the sweep (2,000 class-balanced images, seed 100,
held-out reference, ResNet-50 class accuracy). Requests `2026-11-24-step0-*`.

- **Oracle renders** (`levelb/oracle_render.py`): the latents of 2,000 real held-out images
  (2 per class; the rows of `class_accuracy --heldout`, real-pixel top-1 0.9145) through the
  same ControlNet + FLUX, with no MLLM and no trained head: `latent` (true z; renderer
  ceiling), `adaptive` (Stage-0 codes at mean depth 2, residual dropped), `depth4`, `depth1`.
  Their FID is against a reference that contains the same images, so it is comparable between
  oracle modes only; class accuracy and IS are the read-outs.
- **Residual-noise sweep, completed**: sampler F with α = 0.4, 0.2, 0 (1, 0.8, 0.6 done).

Reading: if code-only renders lose the class that true-latent renders keep, the tokenizer
is the bottleneck and no sampler or guidance can recover it; if they keep it, the loss is in
generation (weakness 1: no guidance). If α = 0 is best, the residual head adds only noise.

### Step 0 results (2026-11-26; validation, 2,000 class-balanced images, seed 100; all 21 jobs completed)

Oracle renders of real held-out images (no MLLM, no trained head) and generated pilots.
Real pixels of the same 2,000 images: top-1 0.9145 (inflated: the classifier trained on them).
FID of oracle rows is against a reference containing the same images: comparable between
oracle rows only. Class-accuracy standard error ≈ 0.011.

| bridge input | energy missing | top-1 | top-5 | IS | P | R | FID |
|---|---|---|---|---|---|---|---|
| real image, true latent | 0% | 0.762 | 0.950 | 178.9 | 0.915 | 0.816 | (21.73) |
| real image, codes only, depth 4 | 36.6% | 0.658 | 0.891 | 131.7 | 0.834 | 0.772 | (25.26) |
| real image, codes only, adaptive (mean 2.0) | 46.0% | 0.589 | 0.842 | 97.6 | 0.778 | 0.717 | (28.96) |
| real image, codes only, depth 1 | 50.0% | 0.556 | 0.804 | 93.4 | 0.739 | 0.704 | (31.00) |
| generated, AdaRQ-Flow F, α = 1 | — | 0.572 | 0.822 | 89.3 | 0.713 | 0.678 | 32.04 |
| generated, F, α = 0.8 | — | 0.615 | 0.853 | 99.8 | 0.765 | 0.682 | 29.08 |
| generated, F, α = 0.6 | — | 0.641 | 0.883 | 108.9 | 0.787 | 0.685 | 27.73 |
| generated, F, α = 0.4 | — | 0.644 | 0.890 | 111.7 | 0.808 | 0.659 | 28.17 |
| generated, F, α = 0.2 | — | 0.649 | 0.891 | 113.4 | 0.819 | 0.640 | 28.90 |
| generated, F, α = 0 | — | 0.649 | 0.886 | 116.7 | 0.788 | 0.642 | 29.25 |
| generated, Bifrost-1 | — | 0.888 | 0.990 | 280.7 | 0.942 | 0.676 | 29.83 |

Stored-code agreement of the adaptive render: 0.99999. Mean depth of the generated pilots falls
with α (2.23, 2.06, 1.89, 1.76, 1.67, 1.70).

Conclusions (validation; they choose what to build, they do not rank methods):
1. **The tokenizer loses class information, with its control in place.** Same images, same
   renderer: true latent 0.762 → codes only at the operating depth 0.589 (−0.17; IS 179 → 98).
   Four codes still lose 0.10. Weakness 2 is confirmed.
2. **Bifrost-1's generated images are more class-typical than real images' own latents**
   through the same renderer (0.888 vs 0.762; IS 281 vs 179). Its class fidelity is above the
   real-latent level: the mean-regression effect. A faithful sampler of real latents would
   top out near the true-latent row, not at Bifrost-1.
3. **The gap to Bifrost-1 therefore has two parts of similar size:** tokenizer loss
   (0.762 → 0.589) and typicality (0.762 → 0.888). Fixing the tokenizer alone cannot reach
   Bifrost-1's IS; it also needs a typicality mechanism (guidance, or anchoring on the mean).
4. **Residual noise:** class accuracy rises from α = 1 to 0.6 (0.572 → 0.641) and is flat
   below (0.649 at 0); FID is best at 0.6 and recall falls below it. The residual head adds
   diversity and little class information; it is not "only noise".
5. The generator at α ≤ 0.6 (0.64–0.65) is above the code-only renders of real images at the
   same depth (0.589): generated codes are somewhat more typical than real ones, so the
   code-only row is not a hard cap on generation.

### Phase 1 (queued 2026-11-26): no-training tests toward a guided, information-aware bridge

Goal set by the user: beat Bifrost-1 on FID, sFID and IS together on test, with an efficiency
advantage. Plan and literature: `docs/adarq_v2_options.md`. Validation only (2,000
class-balanced images, seed 100, held-out reference, ResNet-50 class accuracy); H200 only.
Requests `2026-11-26-p1-*`.

- **Guidance on the existing AdaRQ-Flow checkpoint** (trained without prompt dropout):
  independent condition guidance (arXiv 2407.02687), negative branch = a random other class
  redrawn every decoding step, applied to code logits and flow velocity, weights 1.5 / 2 / 3.
  Two samplers: `gF` (greedy codes, residual noise 0.6; control `pilot_adarq_F_a06`) and `gS`
  (sampled codes, default sampler; control `pilot_adarq_A`). At weight 1 the negative branch
  cancels, so the controls are exact. Shown for diffusion models only: a positive result is
  informative, a negative one is not conclusive.
- **Information logging in those runs:** per decoding step and code level, KL(conditional ||
  negative branch) and the entropies of the conditional and guided code distributions (nats).
  Guided logits are log p(x|c) + (w − 1)·PMI(x; c); these logs show where class information
  sits, for information-gated guidance and rate.
- **Bifrost-1 + noise baseline:** Gaussian noise of std 0.33 / 0.66 / 1.31 on each revealed
  token (held-out RMSE of the regressor: 1.31). Control `pilot_bifrost`.
- **Latent statistics** (`levelb/latent_stats.py`): energy shares (global mean, between-class),
  spectrum and effective dimension, and one linear probe of class information in true
  latents, code-only reconstructions and the residual.

### Phase 1 results (2026-11-27; validation, 2,000 class-balanced images, seed 100; 28/28 jobs completed)

Requests `2026-11-26-p1b-*` (submitted by the runner's `needs_gres` gate when vhpc13–15
returned from maintenance). Class-accuracy standard error ≈ 0.011. Validation FID and
recall have disagreed with test before (pilot FID ranked sampler F behind Bifrost-1; test
reversed it), so only IS and class accuracy are read across arms here.

| run | top-1 | top-5 | IS | P | R | FID | sFID |
|---|---|---|---|---|---|---|---|
| AdaRQ-Flow F, noise 0.6, no guidance (control) | 0.641 | 0.883 | 108.9 | 0.787 | 0.685 | 27.73 | 108.72 |
| + random-class guidance 1.5 | 0.727 | 0.928 | 143.9 | 0.837 | 0.691 | 25.88 | 108.72 |
| + guidance 2 | **0.774** | 0.942 | **154.2** | 0.836 | 0.702 | **25.47** | 109.38 |
| + guidance 3 | 0.724 | 0.929 | 142.8 | 0.784 | 0.717 | 26.65 | 111.47 |
| AdaRQ-Flow default sampler, no guidance (control) | 0.425 | 0.683 | 53.2 | 0.602 | 0.625 | 46.71 | 121.87 |
| + guidance 1.5 / 2 / 3 | 0.593 / 0.643 / 0.665 | 0.821 / 0.867 / 0.875 | 86.3 / 103.3 / 105.2 | 0.704 / 0.738 / 0.738 | 0.688 / 0.695 / 0.700 | 34.45 / 30.90 / 30.98 | 118.82 / 117.67 / 118.80 |
| Bifrost-1 (control) | 0.888 | 0.990 | 280.7 | 0.942 | 0.676 | 29.83 | 110.71 |
| Bifrost-1 + token noise 0.33 | 0.882 | 0.987 | 254.7 | 0.931 | 0.693 | 27.55 | 108.20 |
| Bifrost-1 + token noise 0.66 | 0.826 | 0.967 | 200.1 | 0.891 | 0.706 | 25.58 | 107.51 |
| Bifrost-1 + token noise 1.31 | 0.667 | 0.884 | 120.9 | 0.773 | 0.687 | 28.23 | 112.03 |

Latent statistics (`results/levelb/latent_stats.json`; 50,000 train + 10,000 held-out images):
global mean 18.5% of the energy; between-class variance 8.6% of the variance; participation
ratio 70, with 49 / 374 / 1,191 components for 50 / 90 / 99% of the variance. Linear probe
(class from the mean-pooled latent), top-1: true latent 0.746; codes depth 1 / adaptive /
depth 4: 0.522 / 0.660 / 0.685; **the residual the adaptive codes leave: 0.732.**

Code-distribution information logged in the guidance runs (weight 2, sampler F): KL between
the conditional and the random-class branch is ~1.0 nat per level in the first 4 decoding
steps and ~0.23–0.33 afterwards, without decaying to zero (first 8 / 16 / 32 steps hold
24% / 35% / 56% of the total). Conditional code entropy ≈ 2.6–2.9 nats (about 15 effective
codes of 1,024).

Conclusions:
1. **Guidance works on the existing checkpoint with no training** (top-1 0.641 → 0.774, IS
   109 → 154 at weight 2, above the true-latent render's 0.762); weight 3 overshoots. The
   gate in `docs/adarq_v2_options.md` (top-1 ≥ 0.75, recall ≥ 0.5) is met.
2. **Bifrost-1 + noise is a strong baseline.** At noise 0.66 it keeps top-1 0.826 / IS 200,
   above guided AdaRQ-Flow (0.774 / 154), with the same validation FID (25.6 vs 25.5). Naive
   noise around the regression mean buys FID cheaply; any new method must beat this curve.
3. **The codes leave the class behind:** the residual probes at 0.732, the codes at 0.660.
4. **Class information does not vanish late in decoding**, so switching guidance off after
   the first steps is not supported by these logs (to be tested directly, not assumed).

### Queued 2026-11-27 (user's OK): guidance on Bifrost-1 (validation), two test-protocol runs (seed 0)

Requests `2026-11-27-p2-*` and `2026-11-27-test-*`, all gated on an H200 node being in service.

- **Validation (2,000 class-balanced, seed 100):** Bifrost-1 with random-class guidance at
  weights 1.5 and 2, each with token noise 0 and 0.66. Guidance on a regression output is an
  extrapolation `μ_neg + w·(μ_c − μ_neg)`; untested anywhere. Question: does it lift IS above
  plain Bifrost-1 (280.7), and does noise then recover FID? Controls: `pilot_bifrost`,
  `pilot_bifrost_n066`.
- **Test protocol, seed 0 (10,000 random-class images; ADM reference primary, ImageNet val
  secondary; class accuracy):** two settings fixed on validation before any test scoring:
  (a) Bifrost-1 + token noise 0.66 (best validation FID of the noise sweep);
  (b) AdaRQ-Flow, greedy codes, residual noise 0.6, random-class guidance 2 (best validation
  top-1, IS and FID of the guidance sweep). Seeds 1–2 follow only if seed 0 warrants it; a
  claim needs all three. Compared with Bifrost-1 16.98 / 28.30 / 266.5 and AdaRQ-Flow F
  15.50 / 24.35 / 90.7 (FID / sFID / IS, 3 seeds).

### Results 2026-11-27: guidance on Bifrost-1 (validation) and the first guided test runs (seed 0)

**Validation** (2,000 class-balanced, seed 100; `2026-11-27-p2-*`, 12/12 completed):

| run | top-1 | top-5 | IS | P | R | FID | sFID |
|---|---|---|---|---|---|---|---|
| Bifrost-1 (control) | 0.888 | 0.990 | 280.7 | 0.942 | 0.676 | 29.83 | 110.71 |
| + guidance 1.5 | 0.901 | 0.989 | 281.0 | 0.951 | 0.691 | 29.68 | 109.63 |
| + guidance 2 | 0.892 | 0.991 | 282.1 | 0.936 | 0.704 | 28.63 | 109.29 |
| + noise 0.66 (control) | 0.826 | 0.967 | 200.1 | 0.891 | 0.706 | 25.58 | 107.51 |
| + noise 0.66 + guidance 1.5 | 0.855 | 0.981 | 242.5 | 0.919 | 0.707 | 26.25 | 106.41 |
| + noise 0.66 + guidance 2 | 0.864 | 0.981 | 243.0 | 0.913 | 0.703 | 26.42 | 106.72 |

Guidance does not move plain Bifrost-1 (IS 281–282: the regression output is at this
renderer's ceiling); it restores most of what noise costs (IS 200 → 243).

**Test protocol, seed 0** (10,000 random-class images, ADM reference; settings fixed on
validation beforehand; ImageNet-val scores of the two new rows still running):

| arm | FID | sFID | IS | P | R | top-1 | top-5 |
|---|---|---|---|---|---|---|---|
| Bifrost-1 | 16.99 | 28.27 | 270.2 | 0.939 | 0.242 | 0.895 | 0.989 |
| Bifrost-1 + token noise 0.66 | 11.37 | 20.41 | 206.9 | 0.885 | 0.438 | 0.826 | 0.967 |
| AdaRQ-Flow F (unguided) | 15.40 | 24.26 | 92.8 | 0.726 | 0.607 | 0.579 | 0.831 |
| AdaRQ-Flow, greedy codes, residual noise 0.6, random-class guidance 2 | **9.92** | 21.19 | 158.1 | 0.833 | 0.526 | 0.763 | 0.946 |

One seed each: no claim yet (seed s.d. of FID has been 0.1–0.3). Reading:
- Guided AdaRQ-Flow, with no retraining, has the lowest FID of any arm: 42% below Bifrost-1.
  Guidance took it from 15.40 to 9.92 and IS from 93 to 158.
- Plain noise on Bifrost-1's output takes its FID from 16.99 to 11.37 and doubles recall, at
  IS 207. It beats unguided AdaRQ-Flow on everything but recall, and guided AdaRQ-Flow on
  IS, class accuracy and (slightly) sFID; guided AdaRQ-Flow beats it on FID and recall.
- Both new rows are below Bifrost-1 on IS (158 and 207 vs 270). No arm beats Bifrost-1 on
  FID, sFID and IS together yet.
- Validation ranked these two the other way round on nothing reliable: validation FID was
  25.5 vs 25.6; the test separates them (9.92 vs 11.37).

### Queued 2026-11-27 (third batch): closing the IS gap with no training (validation only)

Decision by the user: seeds 1–2 of the test runs wait until the IS gap is closed. Requests
`2026-11-27-p3-*` (8 pilots, each with scoring and class accuracy; 2,000 class-balanced
images, seed 100; gated on an H200 node). On validation only IS and class accuracy are read
across arms; FID is settled on test. Target: Bifrost-1's 0.888 top-1 / IS 280.7.

- **Decoupled guidance on AdaRQ-Flow** (greedy codes; control `pilot_adarq_gF_w20`: top-1
  0.774, IS 154). At weight 3 the single weight overshot and the depth rose (1.99 → 2.30):
  guidance was also moving the halting decision and the flow velocity. New: halting decided
  from the unguided conditional logits, and a separate flow weight. Runs: codes/flow 2/2,
  3/2, 4/2 at residual noise 0.6, and 3/2 at noise 0.3.
- **Anchor mix** (a no-training probe of a mean-anchored bridge): every revealed token is
  `μ + β·(sample − μ)`, μ = the Bifrost-1 branch's regression prediction for the same
  context, sample = guided AdaRQ-Flow's (weight 2, noise 0.6); β = 0.25, 0.5, 0.75. β = 0 is
  Bifrost-1's decoding and β = 1 is `pilot_adarq_gF_w20` (checked in tests).
- **Strengthened baseline:** Bifrost-1 + guidance 2 + token noise 0.33.

### Results 2026-11-28: closing the IS gap with no training (validation; 24/24 jobs completed)

2,000 class-balanced images, seed 100. Class-accuracy standard error ≈ 0.011. Read IS and
class accuracy across arms; validation FID is indicative only.

| run | top-1 | top-5 | IS | P | R | FID | sFID |
|---|---|---|---|---|---|---|---|
| Bifrost-1 (= anchor mix β 0) | 0.888 | 0.990 | 280.7 | 0.942 | 0.676 | 29.83 | 110.71 |
| anchor mix β 0.25 | 0.889 | 0.993 | 273.0 | 0.946 | 0.683 | 28.60 | 107.28 |
| anchor mix β 0.5 | 0.856 | 0.985 | 238.9 | 0.919 | 0.686 | 26.40 | 105.52 |
| anchor mix β 0.75 | 0.804 | 0.966 | 190.6 | 0.868 | 0.696 | 25.11 | 106.28 |
| guided AdaRQ-Flow (= β 1; codes/flow 2/2, halting guided) | 0.774 | 0.942 | 154.2 | 0.836 | 0.702 | 25.47 | 109.38 |
| AdaRQ-Flow codes/flow 2/2, halting unguided | 0.755 | 0.940 | 156.6 | 0.838 | 0.696 | 25.65 | 108.72 |
| AdaRQ-Flow codes/flow 3/2, halting unguided | 0.697 | 0.912 | 135.2 | 0.789 | 0.705 | 27.37 | 112.60 |
| AdaRQ-Flow codes/flow 4/2, halting unguided | 0.671 | 0.874 | 108.1 | 0.714 | 0.686 | 31.53 | 115.37 |
| AdaRQ-Flow codes/flow 3/2, residual noise 0.3 | 0.712 | 0.921 | 129.5 | 0.781 | 0.697 | 27.59 | 109.25 |
| Bifrost-1 + noise 0.33 | 0.882 | 0.987 | 254.7 | 0.931 | 0.693 | 27.55 | 108.20 |
| Bifrost-1 + guidance 2 + noise 0.33 | 0.889 | 0.984 | 257.7 | 0.932 | 0.701 | 27.68 | 106.72 |
| Bifrost-1 + noise 0.66 | 0.826 | 0.967 | 200.1 | 0.891 | 0.706 | 25.58 | 107.51 |
| Bifrost-1 + guidance 2 + noise 0.66 | 0.864 | 0.981 | 243.0 | 0.913 | 0.703 | 26.42 | 106.72 |

ImageNet-val (secondary) scores of the seed-0 test runs: Bifrost-1 + noise 0.66 FID 12.32 /
sFID 23.58; guided AdaRQ-Flow FID 9.99 / sFID 24.69 (Bifrost-1 19.25 / 31.51; F 13.61 / 27.60).

Conclusions:
1. **Guidance alone cannot close the gap.** Code guidance above 2 hurts whatever is done
   with halting and the flow weight (top-1 0.755 → 0.697 → 0.671). AdaRQ-Flow's ceiling with
   this tokenizer and no training is about top-1 0.77 / IS 155.
2. **The anchor mix closes it.** At β = 0.25 class accuracy equals Bifrost-1's (0.889 vs
   0.888) and IS is 97% of it (273 vs 281); β moves smoothly from Bifrost-1 to guided
   AdaRQ-Flow.
3. **At equal class accuracy the mix keeps more IS than noise does:** β 0.25 has IS 273 against
   255–258 for Bifrost-1 + noise 0.33 (± guidance), all at top-1 0.88–0.89. At lower fidelity
   the two families are level (β 0.5: 0.856 / 239; guidance + noise 0.66: 0.864 / 243).
4. **Nothing exceeds Bifrost-1's IS** beyond noise level (best: guided Bifrost-1, 282 vs 281).
   Under the fixed renderer settings the regression output sits at the IS ceiling, so the
   realistic target is IS on par with Bifrost-1 together with clearly better FID and sFID.

### Queued 2026-11-28 (user: one seed, to confirm the numbers): three test-protocol runs at seed 0

Requests `2026-11-28-test-*`, gated on an H200 node. 10,000 random-class images, seed 0; ADM
reference (primary), ImageNet val (secondary), class accuracy. Settings fixed on validation
before any test scoring: anchor mix β = 0.25 (validation top-1 0.889, IS 273), anchor mix
β = 0.5 (0.856, 239), and the matched simple baseline Bifrost-1 + guidance 2 + noise 0.33
(0.889, 258). One seed each by the user's decision: they confirm where the settings land and
support no claim. Compared with seed 0 of Bifrost-1 (16.99 / 28.27 / 270.2), Bifrost-1 +
noise 0.66 (11.37 / 20.41 / 206.9) and guided AdaRQ-Flow (9.92 / 21.19 / 158.1).

### Results 2026-11-28: seed-0 test confirmations (ADM reference; secondary scores and class accuracy still running)

| arm (test protocol, seed 0) | FID | sFID | IS | P | R |
|---|---|---|---|---|---|
| Bifrost-1 | 16.99 | 28.27 | 270.2 | 0.939 | 0.242 |
| anchor mix β 0.25 | 16.14 | 23.84 | 261.3 | 0.944 | 0.278 |
| Bifrost-1 + guidance 2 + noise 0.33 | 14.70 | 23.38 | 260.5 | 0.927 | 0.330 |
| anchor mix β 0.5 | 12.90 | 20.39 | 232.6 | 0.919 | 0.370 |
| Bifrost-1 + noise 0.66 | 11.37 | 20.41 | 206.9 | 0.885 | 0.438 |
| guided AdaRQ-Flow (β 1) | 9.92 | 21.19 | 158.1 | 0.833 | 0.526 |
| AdaRQ-Flow F, unguided | 15.40 | 24.26 | 92.8 | 0.726 | 0.607 |

One seed each; no claim. Reading:
- **Validation IS carried over** (β 0.25: 273 → 261; β 0.5: 239 → 233; baseline: 258 → 261).
- **The mix does not beat the simple baseline on test.** At equal IS (≈ 261), Bifrost-1 +
  guidance + noise has the lower FID (14.70 vs 16.14) and the higher recall; the validation
  hint that the mix keeps more IS at equal class accuracy did not become a test advantage.
  β 0.5 (FID 12.90 at IS 233) lies on the line between the two noise baselines (≈ 12.97
  there); only its sFID is better than that line (20.39 vs ≈ 21.8).
- **All arms lie on roughly one IS–FID trade-off:** FID ≈ 17 at IS 270, ≈ 14.7 at 260, ≈ 12.9
  at 233, ≈ 11.4 at 207, ≈ 9.9 at 158. No arm beats Bifrost-1 on FID, sFID and IS together,
  and no arm of ours is clearly beyond the frontier that noise + guidance on Bifrost-1 traces.
- The nearest thing to "better on FID and sFID at about the same IS" is the simple baseline:
  FID −13%, sFID −17%, IS −3.6% against Bifrost-1 seed 0.

## Anchored bridge (decided 2026-11-28): the trained method

User's decisions: the no-training variants are too thin for a method paper and get no more
time; the method must need a single MLLM run per step. Design fixed here before any result.

- **Frozen:** the MLLM and the trained Bifrost-1 branch, including its linear head.
- **Anchor:** `μ = vision_head(h)`, Bifrost-1's own prediction for a masked patch.
- **Trained:** one head (`levelb/anchor_model.py`): flow matching on the normalised deviation
  `ρ = (z − μ) / s`, conditioned on `h + P(μ)`; `s` = RMS of `z − μ` on train images, measured
  once. AdaLN MLP, width 2048, 6 blocks; EMA 0.9999; 4 epochs; lr 5e-4, 2,000 warmup steps.
- **Sampling:** token = `μ + β·s·ρ̂`, one conditional MLLM pass per step, no negative
  branch, no second model (`sample.py --arm anchor`). β = 0 is Bifrost-1's decoding exactly
  (tested); β is chosen on validation.
- **Not in the core any more:** the adaptive RVQ codes. Measured reasons: they keep less class
  information than the residual they leave (linear probe 0.660 vs 0.732), and the deviation
  has ~70 effective dimensions (90% of variance needs 374), beyond what 2–4 codes carry.
  Claims C1–C5 above were written for the code-based design and no longer describe the method.

**Bar, fixed in advance (test set, Bifrost-1 protocol):** at equal IS the anchored bridge
must have a lower FID than the noise line traced by Bifrost-1 + Gaussian noise (± guidance):
seed 0, FID 14.70 at IS 260.5 and 11.37 at IS 206.9 (Bifrost-1 itself: 16.99 at 270.2). If the
learned deviation does not beat plain noise, the method has no contribution over it.

Cost against the released Bifrost-1 decoding: half the MLLM passes per step (upstream runs
an empty-prompt pass whose result its weight-1 guidance discards).

### Anchored AdaRQ-Flow (decided 2026-11-28): the original idea, applied to the deviation

The user's objection: dropping the discrete codes abandons the idea the project started
with. What the results rule out is quantizing the raw latent for reconstruction error; codes
for the deviation from the anchor were never tested. Design fixed here before any result.

- **Token** = `μ + β·(codes + residual)`: the frozen Bifrost-1 anchor, adaptive residual
  codes for the deviation `δ = z − μ`, and a flow head for what the codes leave
  (`levelb/anchor_codes.py`, `levelb/anchor_tokenizer.py`, `AnchoredAdaRQ` in
  `levelb/anchor_model.py`). One model, one conditional MLLM pass per step; β = 0 is
  Bifrost-1's decoding exactly (tested).
- **Stage 0 on deviations:** δ is produced by the frozen branch under its training masks
  (it depends on the visible context). Per-depth EMA codebooks, K = 1024, D = 4, reserved
  zero codeword, 10,000 steps × 64 images: the rate of the original pre-registration.
- **Adaptive depth, absolute rule:** a patch stops at the first level (≥ 1) after which
  `‖δ − ẑ_k‖ / (s·√d) < τ`, s = RMS of δ on train; τ set on held-out images for mean depth
  2.0. Patches the anchor predicts well stop early; unpredictable ones get more codes.
- **Heads:** the code head and flow head of the original design (`AdaRQHeads`) on δ,
  conditioned on `h + P(μ)`; codes are computed online each step. Flow width 2048, 6 blocks,
  EMA 0.9999, 4 epochs: identical to the flow-only head, which is this method's
  continuous-only ablation.

**Three rungs, same test protocol:** (1) Bifrost-1 + noise (no training); (2) anchor + flow
only; (3) anchor + adaptive codes + flow. Bar as above: lower FID than the noise line at
equal IS. Claims C1 (hybrid beats continuous-only: rung 3 vs 2) and C3 (adaptive beats fixed
rate at equal mean budget) are re-tested in this form; if rung 3 does not beat rung 2, the
codes do not earn their place and the paper says so.

## New direction (2026-11-28): a rate-limited bridge with sampled anchors

The user rejected the anchored variants (flow-only and code-based) as incremental; their
training runs were cancelled before producing anything. Three literature searches (bridge
architectures; plan-then-detail models; few-pass decoding and information theory) gave the
reading below. Chosen direction, with the user's OK: treat the bridge as a channel with a
set noise level and train the renderer for it (Unified Latents 2602.17270; noise-augmented
decoders, RAE 2510.11690), and place the transmitted information in a few sampled anchor
tokens, regressing the rest (information-curve schedules, 2511.04647).

What the literature says about the results so far:
- Our flow heads broke rules treated as required for representation-space latents: clean-
  target prediction (2609.28473), a dimension-dependent schedule shift and width ≥ token
  dimension (RAE: FID 23.1 → 4.8 from the shift); they were also per-patch.
- The ControlNet only ever saw clean latents, so added variation is partly read as signal
  (HART 2410.10812: decoder not trained on mixed inputs, FID 21.98 vs 5.30).
- BLIP3-o (2505.09568) already reports that MSE on these features is near-deterministic.
- MLLM passes are a weak efficiency claim: Bifrost-1 holds at 8 steps (0.66 s) and FLUX
  takes ~15 s. A plan of a few modes cannot span a deviation with participation ratio ~70.

### Checks queued 2026-11-28 (no training; validation, 2,000 real held-out images)

Requests `2026-11-28-chk-*`, gated on an H200 node; each render is scored against the
held-out reference and by class accuracy. Read IS and class accuracy; FID is comparable
between oracle rows only. References: true latent 0.762 / IS 179; Bifrost-1 generated
0.888 / 281; Bifrost-1 + isotropic noise 0.33 / 0.66 / 1.31: 0.882 / 255, 0.826 / 200,
0.667 / 121 (1.31 = the deviation's own RMS).

- **Anchors** (`oracle_render --mode anchors`): m real tokens at low-discrepancy (Halton)
  positions, every other token regressed by the frozen Bifrost-1 branch in ONE conditional
  pass; m = 0, 2, 4, 8, 16, and m = 8 with 3 passes. Question: how few sampled tokens make a
  one-pass regression of the rest sharp and image-specific? m = 0 is Bifrost-1 at one step
  (FID 60 in its paper). Dead if m ≤ 8 stays near the m = 0 level.
- **Structure against noise** (`--mode dev`): the decoded Bifrost-1 output of the image's
  class plus (a) 0.5 × the image's real deviation, (b) the real deviation's top 32 principal
  directions, (c) Gaussian noise with the real per-patch mean and covariance at scale 1 and
  0.5. Question: at equal energy, is real or covariance-shaped variation better than the
  isotropic noise line? (The true-latent row already says full real deviation, 0.762 / 179,
  beats isotropic noise of the same RMS, 0.667 / 121.)

## Back to AdaRQ-Flow (2026-11-29): a semantic loss on the flow residual

User's decision: Bifrost-1 stays the baseline to beat, and the fix should improve AdaRQ-Flow
itself, with no substantial architecture change. Proposal (the user's): keep codes, depth,
flow architecture, sampler and renderer; add one auxiliary loss that weights flow errors by
how much they change class evidence. Motivation on record: the residual left by the codes
probes at 0.732 top-1 (true latent 0.746, codes 0.660), and the flow loss weights all 2,048
coordinates equally.

**Loss** (`AdaRQHeads.loss`, key `sem`). With `ρ_t = (1−t)ε + tρ` and velocity `v`, the
implied clean residual is `ρ̂ = ρ_t + (1−t)v` and the clean latent `z_pred = ẑ + s·ρ̂`. With
a frozen linear probe `W` (logits = `W((x − μ_p)/σ_p) + b` on the mean-pooled latent),

    L_sem = (1/C) ‖W_eff (z_pred − z)‖²,   W_eff = W / σ_p,   C = 1000
    L     = L_code + L_flow + λ·L_sem

Since `ρ_t + (1−t)(ρ − ε) = ρ`, `L_sem = s²(1−t)²‖W_eff(v − (ρ−ε))‖²/C`: a positive semi-
definite reweighting of the velocity error. With `L_flow` kept, the unrestricted optimum
(the conditional mean velocity) is unchanged; only how finite capacity is spent changes.
Applied per patch: because the probe reads the mean-pooled latent, `W_eff·e_i` is patch i's
exact contribution (×64) to the image-logit change. Pooling errors before squaring would let
patches cancel and would couple patches, losing the unchanged-optimum property for a
per-patch head. (Verified in `levelb/tests/test_sem_loss.py` by replaying the draws.)

**Step A: diagnostic, no training** (`levelb/sem_diag.py`). Fits and saves the probe (the
`latent_stats` recipe), then teacher-forces 2,000 held-out images (fixed MAR masks; visible
patches real, masked patches replaced) and reads probe top-1 for: true latent; true codes
alone; true codes + flow residual (noise 1 / 0.6 / 0); the head's own codes + residual
(greedy at 0.6; sampled at 1). Also the held-out `L_flow`, `L_sem` and their ratio.
Decision: let G = top1(true) − top1(true codes) and R = top1(true codes + flow, noise 0.6) −
top1(true codes). If R ≥ 0.8·G the flow already restores the class evidence and this loss has
little room (the loss would then sit in the codes or the rollout, which it cannot fix).

**Step B: fine-tunes, only if Step A leaves room.** From `branch_adarq` (16 epochs), flow head
only (`--train-only flow`: flow + res_cond trained; branch, code head, codebooks frozen),
10,000 steps (≈ 1 epoch), batch 128, lr 1e-4, warmup 500, linear decay; identical data
and seed. Three runs: λ = 0 (equal-length control), λ = λ_bal, λ = 4·λ_bal, with
λ_bal = L_flow/L_sem at the starting checkpoint (from Step A; a scale rule, not tuning).
Run dirs `adarq_ft_sem0/1/4`.

**Step C: validation pilots** for each run with the best existing sampler (greedy codes,
residual noise 0.6, random-class guidance 2; 2,000 class-balanced, seed 100), scored on the
held-out reference with ResNet-50 class accuracy (the independent evaluator, never the
training probe), plus Step A's diagnostic per run. Success: higher top-1 and IS than the
λ = 0 control with no loss of recall; then test seed 0 against Bifrost-1 and the noise line.
Limitation (stated by the user): this targets the residual; it cannot repair wrong codes or
rollout errors.

The rate-limited-bridge direction is dropped (user, 2026-11-29): its pending checks were
cancelled (`ops/cancel/2026-11-29-cancel-rate-limited-checks.json`); the 6 completed renders
stay on record but are not pursued.

**Queued 2026-11-29 (user's OK): Step A and Step B.** `2026-11-29-semdiag-branch_adarq`, then
`2026-11-29-train-adarq_ft_sem{0,1,4}-p1/p2` (after the diagnostic; part 2 resumes if part 1
hits the 24 h limit). The weight is read from the diagnostic's JSON by the fixed rule
(`--sem-weight-from`, multiplier 0 / 1 / 4). The fine-tunes run whatever the diagnostic shows
(the user's decision); Step C pilots are queued after they finish, with the user's OK.

### Step A result (2026-11-30): the flow head already restores the class evidence

`results/levelb/sem_diag_branch_adarq.json` (job 1508823; 16-epoch checkpoint; 2,000 held-out
images, fixed MAR masks, 87.4% of patches masked). Probe on true held-out latents: top-1
0.7465 (the `latent_stats` value, reproduced). Teacher-forced probe top-1 (visible patches
real, masked patches replaced):

| masked patches replaced by | top-1 | top-5 | logit error per patch |
|---|---|---|---|
| true latent | 0.7525 | 0.9125 | 0 |
| true codes alone | 0.6285 | 0.8610 | 20.8 |
| true codes + flow, noise 1 | 0.7755 | 0.9245 | 23.5 |
| true codes + flow, noise 0.6 | 0.7605 | 0.9190 | 16.1 |
| true codes + flow, noise 0 | 0.7225 | 0.9040 | 17.9 |
| own greedy codes + flow, noise 0.6 (sampler F) | 0.7740 | 0.9290 | 30.3 |
| own sampled codes + flow, noise 1 | 0.7725 | 0.9255 | 39.4 |

G = 0.7525 − 0.6285 = 0.124; R (noise 0.6) = 0.7605 − 0.6285 = 0.132 ≥ 0.8·G. **By the rule
fixed in advance, the semantic loss has little room:** given true context, the flow head
restores all of the class evidence the codes leave, and the head's own codes + flow are as
class-informative as the true latent. Held-out losses at the checkpoint: L_flow 1.127,
L_sem 4.426 → λ_bal = 0.2545.

Reading: the class loss seen in generated images (ResNet top-1 0.57–0.64 for sampler F) is
not in one-step prediction from real context; it is in the rollout (64 steps on self-
generated context) and/or the renderer. Fine-tunes ran anyway (the user's decision):
λ = 0 control after 10,000 steps: held-out L_flow 1.1258, L_sem 4.420 (start 1.127 / 4.426);
λ = λ_bal at 5,000 steps: L_flow 1.145 (+1.6%), L_sem 4.126 (−6.8%). Speed 0.73–0.75 steps/s
(10,000 steps ≈ 3.8 h).

**Queued 2026-11-30 (user's OK): Step C pilots and the rollout probe.**
- `2026-11-30-pilot-*-ftsem{0,1,4}`: each fine-tune sampled with the best existing sampler
  (greedy codes, residual noise 0.6, random-class guidance 2; 2,000 class-balanced, seed 100),
  scored on the held-out reference with ResNet-50 class accuracy (the independent
  evaluator). The λ = 4 pilot waits for its fine-tune.
- `2026-11-30-rollout-probe-branch_adarq` (`levelb/rollout_probe.py`): the sem_diag probe
  reads latents from the FULL 64-step rollout from the class prompt alone (sampler F,
  unguided and guided 2; Bifrost-1's own decoding), for the classes of 2,000 held-out
  images, against those images' true latents. Teacher-forced AdaRQ-Flow reached 0.774; a
  large drop here places the class loss in the rollout; no drop, in the renderer.

### Results 2026-12-01: semantic-loss pilots and the rollout probe

**Step C pilots** (validation, 2,000 class-balanced, seed 100; greedy codes, residual noise
0.6, random-class guidance 2; ResNet-50 class accuracy, s.e. ≈ 0.009):

| flow head | top-1 | top-5 | IS | P | R | FID | sFID |
|---|---|---|---|---|---|---|---|
| 16-epoch checkpoint (earlier pilot) | 0.774 | 0.942 | 154.2 | 0.836 | 0.702 | 25.47 | 109.38 |
| + 10k steps, λ = 0 (control) | 0.767 | 0.953 | 165.7 | 0.854 | 0.703 | 25.39 | 109.58 |
| + 10k steps, λ = 1 × balanced | 0.768 | 0.958 | 172.7 | 0.846 | 0.714 | 25.07 | 109.03 |
| + 10k steps, λ = 4 × balanced | **0.788** | 0.956 | **178.1** | 0.844 | **0.719** | **24.65** | 109.63 |

Against the equal-length control, the semantic loss gives a monotone gain in IS (165.7 →
172.7 → 178.1, +7.5% at λ = 4), recall (0.703 → 0.719) and FID (25.39 → 24.65); top-1 +0.021
at λ = 4 (≈ 2 s.e.), flat at λ = 1. Real but modest; single seed; far from Bifrost-1 (0.888 /
280.7).

**Rollout probe** (`results/levelb/rollout_probe_branch_adarq.json`; the same linear probe on
mean-pooled latents of the full 64-step rollout from the class prompt, no renderer):

| latents | probe top-1 | top-5 | p(requested) | entropy | image ResNet top-1 (pilot) |
|---|---|---|---|---|---|
| true latents of the 2,000 images | 0.747 | 0.920 | 0.696 | 0.66 | 0.762 (renders) |
| AdaRQ-Flow F rollout, unguided | 0.782 | 0.960 | 0.681 | 1.00 | 0.641 |
| AdaRQ-Flow F rollout, guidance 2 | 0.941 | 0.998 | 0.889 | 0.32 | 0.774 |
| Bifrost-1 rollout | 0.986 | 1.000 | 0.972 | 0.06 | 0.888 |

**The rollout does not lose class information:** AdaRQ-Flow's self-generated latents are at
least as class-identifiable as real latents (0.782 vs 0.747), and guided ones far more
(0.941). The loss is between latent and image: guided AdaRQ-Flow drops from 0.941 (latent) to
0.774 (image), Bifrost-1 from 0.986 to 0.888, real latents gain slightly (0.747 → 0.762).
Hypotheses: (a) the ControlNet, trained only on real latents, misreads AdaRQ-Flow's latents
(a train/inference gap: pre-registered claim C4, "training the renderer on the code space
removes a real train/inference gap"); (b) the per-patch residual is spatially incoherent,
which a probe on the pooled latent cannot see. The semantic loss acts on (b) only weakly.

### Queued 2026-12-01 (user's OK): why the renderer loses AdaRQ-Flow's class information

Recipe constraint (user): Bifrost-1's published recipe is followed exactly; the ControlNet
(trained once on real latents) is never fine-tuned for either arm; only the bridge head and
its sampler are ours. `levelb/tf_render.py`, requests `2026-12-01-tf-*`: 2,000 class-balanced
held-out images, fixed MAR masks (87% masked), visible patches real, masked patches replaced
by a ONE-STEP prediction from real context, rendered by the unchanged ControlNet, scored on
the held-out reference with ResNet-50 class accuracy. Four renders (true latent 0.762 and
true codes 0.589 already exist):

| render | isolates |
|---|---|
| true codes + flow residual (noise 0.6) | the residual's form |
| own greedy codes + residual | the head's code choices |
| own greedy codes + residual, guidance 2 | guidance |
| Bifrost-1's regression prediction | the baseline under the same conditions |

Against the full rollout's images (0.774 guided), these isolate spatial coherence; each JSON
also records 4-neighbour patch coherence of the variant vs the true latents.

### Results 2026-12-02: teacher-forced renders (one step from real context, unchanged renderer)

2,000 held-out images, 87.6% of patches replaced, ResNet-50 class accuracy (s.e. ≈ 0.01).
Coherence = mean cosine of 4-neighbour patches minus that of random patch pairs; true
latents: neighbour 0.529, random 0.403, coherence 0.126, norm 84.1.

| masked patches replaced by | top-1 | IS | FID | P | R | neighbour cos | random-pair cos | norm |
|---|---|---|---|---|---|---|---|---|
| true codes + flow residual | 0.673 | 136.7 | 24.65 | 0.845 | 0.770 | 0.472 | 0.380 | 76.3 |
| own greedy codes + residual | 0.706 | 154.3 | 24.32 | 0.844 | 0.775 | 0.521 | 0.405 | 78.6 |
| own greedy codes + residual, guidance 2 | **0.726** | **162.5** | **23.81** | 0.847 | 0.780 | 0.532 | 0.421 | 87.1 |
| Bifrost-1 prediction | 0.718 | 161.7 | 23.95 | 0.862 | 0.776 | 0.808 | 0.652 | 67.0 |

References (all 64 patches): true latents 0.762 / IS 178.9; true codes only 0.589 / 97.6.

1. **One step from real context, AdaRQ-Flow and Bifrost-1 render equally well** (0.726 / 162.5
   vs 0.718 / 161.7, FID 23.81 vs 23.95). The per-step bridge is not worse.
2. **The gap appears only in the full 64-step rollout:** Bifrost-1 goes 0.718 → 0.888 (IS 281),
   AdaRQ-Flow 0.726 → 0.774 (IS 154–178). Bifrost-1's predictions are conditional means:
   smoother (neighbour cos 0.81 vs 0.53) and more alike across the image (random pair 0.65 vs
   0.40) than real latents, and iterating them over 64 steps compounds this into prototypes
   (rollout probe 0.986).
3. **AdaRQ-Flow's images already reach the real-latent level** through this renderer: best
   pilot (semantic loss λ = 4) top-1 0.788 / IS 178.1 vs real latents 0.762 / 178.9. Bifrost-1
   exceeds what real images' own latents achieve (0.888 / 281) because its latents are means,
   at the cost of diversity (test recall 0.25). A faithful sampler of real latents cannot pass
   that ceiling by being more faithful.
4. The residual's form costs some fidelity on its own (true codes + sampled residual 0.673 vs
   true latent 0.762; patches less coherent, norm lower), and own greedy codes do better than
   true codes with the same residual.

### Finding 2026-12-02: the flow head cannot write half of the residual's dimensions

Re-reading the method (`levelb/adarq_model.py`). `FlowHead` is MAR's head (built for 16-dim
tokens): `inp: Linear(2048 → 1024)`, 3 blocks of width 1024, `out: Linear(1024 → 2048)`. Every
velocity it outputs lies in the affine subspace `b + col(W_out)` of dimension ≤ 1024, with or
without guidance (a guided velocity is an affine combination of two such outputs). The
sampler integrates `x ← x + v/K` from `x₀ = α·ε`, so in the 1,024 directions orthogonal to
`col(W_out)` the sampled residual is exactly `α·ε_⊥ + b_⊥`: the initial Gaussian noise,
untouched. Verified numerically on the real architecture (random weights; rank 1024,
unreachable 1024 of 2048; `|sample − α·noise − bias|` there ≤ 2e-6 for α = 1, 0.6 and with
guidance 2).

Consequence: every generated patch carries i.i.d. noise of variance α² (in ρ units; std α·s =
1.40α per latent element) in 1,024 directions, whatever the real residual's variance there.
The latents' variance is concentrated (90% in 374 directions, 99% in 1,191), and the residual
is normalised by one scalar, so real variance in the least-variable half is small (rough
estimate ≤ 0.1 per direction against the injected 1.0, or 0.36 at α = 0.6; to be measured with
the trained weights). This is off-manifold noise of isotropic-equivalent std ≈ 1.0 (α = 1) or
≈ 0.5 (α = 0.6) per element; for scale, isotropic noise of std 0.66 on Bifrost-1's tokens cost
it 81 IS points on validation and 1.31 cost 160.

It accounts for results that had no single explanation: (i) less residual noise helps down to
α = 0.6 and FID is best there; (ii) the pooled linear probe sees the class in generated
latents (0.94) while the renderer loses it: noise that is i.i.d. across patches averages out
of a mean-pooled probe (÷8 in std over 64 patches) but not out of the renderer's input;
(iii) true codes + sampled residual render at 0.673 against 0.762 for the true latent, with
lower patch-to-patch cosine; (iv) Bifrost-1's linear head writes all 2,048 dimensions and
adds no noise. This is a defect of our head, not a property of sampling.

**Step 1 queued 2026-12-02 (user's OK): exact removal of the leftover noise, no training.**
`AdaRQHeads.residual(null_denoise=True)`: after the integration, subtract the initial noise's
component orthogonal to `col(W_out)`; the head's inputs and outputs are unchanged, and the
unreachable directions end at the head's constant `b_⊥` (tested: only those directions
change). Requests `2026-12-02-nd-*`, validation, 2,000 class-balanced images, seed 100:
- `flow_null_diag`: with the trained head, real vs sampled residual variance inside and
  outside the reachable subspace (replaces the rough estimate above).
- Rollout pilots with the fix, each against an existing control: sampler F at noise 0.6
  (0.641 / IS 108.9) and 1.0 (0.572 / 89.3); guided 2 at noise 0.6 (0.774 / 154.2) and 1.0;
  the semantic-loss head (λ = 4) guided 2 (0.788 / 178.1).
- Teacher-forced renders with the fix: true codes + flow (0.673 / 136.7) and own greedy
  codes + flow, guided 2 (0.726 / 162.5).

**Step 1, first submission failed (2026-12-02, jobs 1509125–1509132), no result.** All 8 GPU
jobs stopped within ~1 minute at the processor load: `401 Unauthorized` from
huggingface.co for `Qwen/Qwen2.5-VL-3B-Instruct` (a public repository, so the token the
cluster sends is invalid or expired; the morning's jobs with the same scripts ran). No code
of ours was reached. Dependents cancelled; to be requeued unchanged once the token works.
Requeued unchanged as `2026-12-02-nd2-*` after both models loaded again from the login node
(Hugging Face answered normally; no token change was needed, so the 401 was transient).

### Measurement 2026-12-02: what the flow head leaves in the directions it cannot write

`results/levelb/flow_null_diag_branch_adarq.json` (job 1509147; trained 16-epoch head; 512
held-out images, 28,691 masked patches, real context, true codes). Output layer rank 1024 of
2048. Variance per direction, in units of the normalised residual:

| residual | reachable 1,024 | unreachable 1,024 | energy share unreachable | MSE to real, per dim |
|---|---|---|---|---|
| real | 1.547 | **0.468** | 23.2% | — |
| sampled, noise 1.0 | 1.369 | 1.000 | 42.2% | 1.588 |
| sampled, noise 1.0, leftover removed | 1.369 | 0 | 0 | 1.088 |
| sampled, noise 0.6 | 0.761 | 0.360 | 32.1% | 1.004 |
| sampled, noise 0.6, leftover removed | 0.761 | 0 | 0 | 0.823 |

Correction to the estimate above: the real residual is NOT small in the unreachable
directions (0.468 per direction, 23% of its energy; the guess was ≤ 0.1). So:
- the head can never model 23% of the residual's energy (≈ 11% of the latent's), whatever its
  training; in its place the sampler puts noise that is unrelated to the image: 2.1× the real
  variance at noise 1.0, 0.77× at noise 0.6 (which is why 0.6 looked best: it roughly matches
  the variance there);
- removing the leftover (Step 1) replaces noise by a constant: closer to the real residual
  (MSE −18% at 0.6, −31% at 1.0) but it does not restore the missing 23%. Only a head that
  can write all directions does (Step 2);
- in the reachable directions the samples are under-dispersed at noise 0.6 (0.761 vs 1.547)
  and close at 1.0 (1.369).
Teacher-forced latents with the leftover removed are smoother than real ones (neighbour
cosine 0.586 / 0.623 vs 0.529 real; before: 0.472 / 0.532) with a lower norm (70.8 / 82.4 vs
84.1): scores pending.

### Code audit of the AdaRQ-Flow path (2026-12-02; own pass + an independent reviewer)

Question: is the IS gap an implementation mistake? **No wiring bug found.** Checked and
consistent between training and sampling: level indexing and halt targets; prefix and flow
conditioning; residual scaling, flow direction, time convention; hidden states (the real
`mar_decode_adarq` reproduces `branch_hidden` bitwise at all 64 steps; no double position
embedding); guidance arithmetic and the conditional/negative halves; gated halting; codes vs
the tokenizer (`prefixes()` = quantizer `zhat` to 1e-8; stored-code agreement 0.99999 on
real data); micro-batch normalisation; class → prompt → FLUX-embedding indexing; data
alignment. A toy with a known law, trained with `loss` and sampled with `sample`, is
recovered (mode shares, depths, residual mean and std). On real weights an independent loader
reproduces the training log's held-out flow loss (1.1266 vs 1.1258) and `res_rms` matches
between tokenizer and run config.

Findings:
- **Flow-head width (known), larger than stated:** in the 1,024 unreachable directions the
  best prediction is a constant, loss 1 + 0.468 = 1.468 per direction, i.e. 0.734 of the
  1.127 held-out flow loss: 65% of the flow loss is an architectural floor.
- **Untested regime (reviewer):** training masks ≥ 70% of tokens (0–19 visible, mean 8); the
  rollout generates tokens 21–64 from 20–63 visible tokens, never trained, and every
  teacher-forced diagnostic so far used the training mask law. Shared with Bifrost-1, but a
  categorical + flow head may degrade differently there. Test (not queued): held-out code
  CE / flow loss / MSE and probe accuracy at mask ratios 0.5, 0.25, 1/64 with real context,
  both arms.
- Design choices that may cost quality: no EMA of head weights; one scalar normalises a
  residual whose variance differs 3.3× between the two halves; no prompt dropout.
- Fixed now: a stale unit test (`counts` returns three values); `load_adarq` now refuses a
  checkpoint that lacks any trained branch tensor and a tokenizer whose `res_rms` differs
  from the run's (both were unchecked; both hold for the runs on record).

### Results 2026-12-02: Step 1, leftover noise removed (validation, 2,000 images; 21/22 jobs done)

| run | fix | top-1 | IS | P | R | FID | sFID | depth |
|---|---|---|---|---|---|---|---|---|
| F, noise 0.6, no guidance | no | 0.641 | 108.9 | 0.787 | 0.685 | 27.73 | 108.72 | 1.89 |
| | yes | 0.672 | 124.2 | 0.831 | 0.658 | 27.85 | 105.50 | 1.63 |
| F, noise 1.0, no guidance | no | 0.572 | 89.3 | 0.713 | 0.678 | 32.04 | 115.76 | 2.23 |
| | yes | 0.635 | 104.5 | 0.772 | 0.674 | 29.22 | 108.86 | 1.82 |
| guidance 2, noise 0.6 | no | 0.774 | 154.2 | 0.836 | 0.702 | 25.47 | 109.38 | 1.99 |
| | yes | 0.773 | 164.4 | 0.859 | 0.698 | 25.31 | 105.77 | 1.79 |
| semantic head (λ = 4), guidance 2 | no | 0.788 | 178.1 | 0.844 | 0.719 | 24.65 | 109.63 | 2.01 |
| | yes | **0.803** | **184.7** | 0.852 | 0.709 | 25.00 | 106.26 | 1.83 |
| teacher-forced: true codes + flow | no | 0.673 | 136.7 | 0.845 | 0.770 | 24.65 | 106.03 | |
| | yes | 0.712 | 152.3 | 0.861 | 0.785 | 23.78 | 104.66 | |
| teacher-forced: own codes + flow, guidance 2 | no | 0.726 | 162.5 | 0.847 | 0.780 | 23.81 | 105.43 | |
| | yes | 0.733 | 166.7 | 0.855 | 0.778 | 23.39 | 104.42 | |

(guidance 2 at noise 1.0 with the fix: scoring still running.) The fix helps everywhere:
IS +14–17% unguided, +4–7% guided; precision +2–6 points; sFID −3 to −7; FID and recall
about unchanged. As the measurement predicted, a partial gain: best 0.803 / IS 184.7 (real
latents 0.762 / 178.9; Bifrost-1 0.888 / 280.7). The head still cannot model 23% of the
residual's energy; guided + fixed AdaRQ-Flow is now at the real-latent level.

### Queued 2026-12-02 (user's OK): a residual temperature from the flow head's own mean

Aim: raise IS with our own head, one model, no training. `AdaRQHeads.residual(mean_beta=β)`:
`ρ̂ = μ + β·(ρ_sample − μ)`, with `μ = E_ε[ε + v(ε, t=0)]` (4 draws): at t = 0 the input is
pure noise, so the optimal velocity is `E[ρ | h, codes] − ε` and `ε + v` estimates the
conditional mean residual. β = 1 is the plain sample (tested: identical), β = 0 is the mean
given the sampled codes, with one flow evaluation instead of 32 (tested exact on a field
with a known mean). It replaces the earlier `residual_scale`, which only shrank the initial
noise and so moved the head off its training inputs. Diversity at β = 0 comes from the codes.
Earlier evidence for the mechanism: the two-model anchor mix (Bifrost-1's mean + 0.25 × our
deviation) reached top-1 0.889 / IS 273 on validation and IS 261 on test.

Requests `2026-12-02-rt-*` (validation, 2,000 class-balanced, seed 100; greedy codes,
leftover noise removed, sampled part at noise 1.0): semantic-loss head with guidance 2 at
β = 0 / 0.25 / 0.5 (β = 1 control: 0.803 / IS 184.7 at noise 0.6); the same head without
guidance at β = 0 / 0.25; the 16-epoch head with guidance 2 at β = 0. Targets: Bifrost-1
0.888 / 280.7; real latents 0.762 / 178.9. Risk stated in advance: our mean is constant in
the 1,024 directions the head cannot write, so it may be less informative than Bifrost-1's.

### Results 2026-12-03: residual temperature from the flow head's own mean (validation; 18/18 jobs)

2,000 class-balanced images, seed 100; greedy codes, leftover noise removed; AdaRQ-Flow only
(no Bifrost-1 component). ResNet-50 class accuracy s.e. ≈ 0.009.

| head | guidance | β | top-1 | top-5 | IS | P | R | FID | sFID |
|---|---|---|---|---|---|---|---|---|---|
| semantic (λ = 4) | 2 | 1 (noise 0.6; control) | 0.803 | 0.959 | 184.7 | 0.852 | 0.709 | 25.00 | 106.26 |
| semantic | 2 | 0.5 | 0.816 | 0.967 | 202.6 | 0.887 | 0.703 | 25.16 | 105.63 |
| semantic | 2 | 0.25 | 0.827 | 0.970 | 207.9 | 0.895 | 0.693 | 25.63 | 105.18 |
| semantic | 2 | **0** | **0.839** | 0.978 | **221.0** | 0.900 | 0.702 | 26.07 | 105.04 |
| semantic | none | 0.25 | 0.778 | 0.960 | 186.5 | 0.912 | 0.669 | 26.73 | 105.45 |
| semantic | none | 0 | 0.810 | 0.971 | 199.5 | 0.906 | 0.663 | 27.46 | 105.48 |
| 16-epoch | 2 | 1 (noise 0.6; control) | 0.773 | 0.953 | 164.4 | 0.859 | 0.698 | 25.31 | 105.77 |
| 16-epoch | 2 | 1 (noise 1.0) | 0.744 | 0.929 | 143.5 | 0.821 | 0.704 | 25.54 | 110.08 |
| 16-epoch | 2 | 0 | 0.814 | 0.967 | 201.0 | 0.888 | 0.704 | 25.49 | 105.08 |
| Bifrost-1 (reproduction) | — | — | 0.888 | 0.990 | 280.7 | 0.942 | 0.676 | 29.83 | 110.71 |

- IS and class accuracy rise monotonically as β → 0: 184.7 → 221.0 (+20%) and 0.803 → 0.839
  with guidance; recall stays at 0.70 (above Bifrost-1's 0.676) and precision reaches 0.90.
  Diversity at β = 0 comes from the rollout order and code choices, not residual noise.
- Without guidance, β = 0 gives 0.810 / IS 199.5: above every guided result before today,
  with one flow evaluation per token instead of 32 and no negative MLLM pass needed.
- The gap to the Bifrost-1 reproduction is now IS 221 vs 281 (was 185), top-1 0.839 vs 0.888.
  Cumulative on this validation set: default sampler 53 → greedy codes 89 → guidance 154 →
  semantic head 178 → leftover-noise fix 185 → residual temperature 221.
- Validation FID moves 25.0 → 26.1 as β → 0 (Bifrost-1 29.8); FID is settled on test.

**Queued 2026-12-03 (user's OK).** (1) Test protocol, seed 0, one setting fixed on validation
before any test scoring: semantic-loss head, greedy codes, random-class guidance 2, residual
temperature 0, leftover noise removed (`2026-12-03-test-*`, tag `adarq_rt_sem4_g2_b000`);
ADM reference, ImageNet val, class accuracy. One seed: a confirmation, not a claim.
References, seed 0: Bifrost-1 reproduction 16.99 / 28.27 / 270.2; guided AdaRQ-Flow before
these fixes 9.92 / 21.19 / 158.1; Bifrost-1 + guidance + noise 0.33: 14.70 / 23.38 / 260.5.
(2) Validation: guidance 2.5 and 3.0 at temperature 0 (`2026-12-03-rt-*`).

### Built 2026-12-03: the full-width, clean-target flow head (code only; no job queued)

The repair of the head's rank defect at its source, replacing the sampling-time patch
(`null_denoise`). Two changes to `FlowHead`, both selectable so every earlier run still loads:

1. **Clean-target prediction** (`--flow-param x`). The network outputs the clean residual
   `ρ̂(ρ_t, t, c)`; the velocity is `v = (ρ̂ − ρ_t) / (1 − t)`. The `−ρ_t` term is exact, so
   the initial noise is removed in every direction by construction: with Euler steps the
   sample is the network's output at the last step. Loss: the same velocity loss,
   `‖v − (ρ − ε)‖² = ‖ρ̂ − ρ‖² / (1 − t)²`, with `1 − t` floored at 0.05; the semantic term
   `s²‖W(ρ̂ − ρ)‖²/C` is unchanged. So the objective is the one the current head was trained
   with; only what the network is asked to output changes. (The velocity target `ρ − ε` is
   full-rank noise that a 1,024-wide output cannot represent; the clean residual is the
   low-dimensional quantity.)
2. **Width ≥ latent width** (`--flow-width 2048`), so the clean prediction itself is not
   truncated: with width 1,024 the old head could not write 23% of the real residual energy.

Sizes (flow head only): 1024 × 3 = 23.4 M (current), 2048 × 3 = 80.3 M, 2048 × 4 = 101.2 M;
the branch has 2.78 B. Also added: `--fresh-flow` (with `--init-from`: keep the trained
branch and code head, initialise a new flow head), `--ema` (average of the head weights;
`final_heads.pt` holds the average, `final_heads_raw.pt` the last iterate; held-out losses
are logged for the average). `null_denoise` raises on a clean-target head (nothing to remove).
The residual temperature needs no change: `μ = E_ε[ε + v(ε, 0)] = E_ε[ρ̂(ε, 0)]`, now with
content in all 2,048 directions (before, half of them held only a constant).

Tests (`levelb/tests/test_flow_head.py`): velocity identity; loss identity against the
velocity loss; a narrow clean-target head leaves no noise outside `col(W_out)` for any seed
while the velocity head keeps unit-variance noise there; the temperature-0 mean; a
fresh-head training run with averaging, resume, and the loaders.

**Proposed training (awaiting the user's OK).** New flow head 2048 × 4, clean-target, on the
frozen 16-epoch branch and code head (`INIT_FROM=branch_adarq TRAIN_ONLY=flow FRESH_FLOW=1`),
semantic weight 1.018 (the λ = 4 objective of the best head), lr 5e-4, 1,000 warmup steps,
30,000 steps (~11 h on one H200), EMA 0.9999. Then validation at guidance 2 with temperature
0 / 0.25 / 1, then test. Stated in advance: (a) held-out flow loss should fall clearly below
the current 1.127, of which 0.734 is the old head's floor (the new loss floors `1 − t`, which
lowers it slightly on its own; the gate is a drop of more than 0.3); (b) validation IS at
temperature 0 above 221.0 and at temperature 1 above 184.7 without any noise patch.

### Results 2026-12-03: guidance weight at residual temperature 0 (validation; 6/6 jobs)

2,000 class-balanced images, seed 100; semantic-loss head, greedy codes, leftover noise
removed, residual temperature 0, random-class guidance on codes and flow.

| guidance | top-1 | top-5 | IS | P | R | FID | sFID | mean depth |
|---|---|---|---|---|---|---|---|---|
| none | 0.810 | 0.971 | 199.5 | 0.906 | 0.663 | 27.46 | 105.48 | — |
| **2.0** | **0.839** | 0.978 | **221.0** | 0.900 | 0.702 | 26.07 | 105.04 | 1.83 |
| 2.5 | 0.832 | 0.972 | 206.7 | 0.881 | 0.712 | 25.26 | 105.24 | 2.01 |
| 3.0 | 0.807 | 0.966 | 192.6 | 0.840 | 0.733 | 25.06 | 106.80 | 2.21 |
| Bifrost-1 (reproduction) | 0.888 | 0.990 | 280.7 | 0.942 | 0.676 | 29.83 | 110.71 | — |

- Stronger guidance does not help: IS and class accuracy peak at weight 2 and fall at 2.5 and
  3 (3.0 is below the unguided run on both), while precision drops 0.90 → 0.84. Guidance
  weight is settled at 2; it is not the lever for the remaining gap (221 vs 281).
- Mean code depth grows with the weight (1.83 → 2.21): guidance pushes the halting decision
  towards more codes, i.e. away from the depth distribution the head was trained on. Not
  tested here: guiding the codes but not the halt at these weights.
- The test-protocol run of the weight-2 setting (`2026-12-03-test-*`) was still sampling when
  this was written (10,000 images at about 30 per minute).

**Queued 2026-12-03 (user's OK): training of the full-width clean-target flow head.**
Requests `2026-12-03-train-adarq_xflow-p1/-p2` (H200 only; part 2 only resumes if part 1 hits
the 24 h limit). Exactly the proposal above: `INIT_FROM=branch_adarq TRAIN_ONLY=flow
FRESH_FLOW=1 FLOW_WIDTH=2048 FLOW_DEPTH=4 FLOW_PARAM=x EMA=0.9999`, semantic weight 4 ×
balanced (1.018, from `sem_diag_branch_adarq.json`, the same rule as the best head), lr 5e-4,
1,000 warmup steps, 30,000 steps, output `adarq_xflow`. Branch, code head and codebooks are
frozen; ControlNet and FLUX untouched. Gates as stated above; no sampling is queued until the
training result is read.

### Results 2026-12-03: TEST, seed 0, residual temperature 0 (ADM reference; val score and class accuracy pending)

Test protocol (Bifrost-1's: 10,000 images, 64 MAR steps, FLUX 28 steps, ControlNet scale 0.7),
one setting fixed on validation beforehand: semantic-loss head, greedy codes, random-class
guidance 2, residual temperature 0, leftover noise removed. Tag `adarq_rt_sem4_g2_b000`,
job 1509272 (sampling 5 h 19 min), ADM score job 1509273. One seed: a confirmation, not a claim.

| arm (seed 0) | FID | sFID | IS | P | R |
|---|---|---|---|---|---|
| Bifrost-1 (reproduction) | 16.99 | 28.27 | 270.2 | 0.939 | 0.242 |
| AdaRQ-Flow, guidance 2, noise 0.6 (before the fixes) | 9.92 | 21.19 | 158.1 | 0.833 | 0.526 |
| **AdaRQ-Flow, guidance 2, residual temperature 0** | 12.17 | **19.64** | 209.8 | 0.899 | 0.414 |
| Bifrost-1 + noise 0.66 (no training) | 11.37 | 20.41 | 206.9 | 0.885 | 0.438 |
| Bifrost-1 + guidance 2 + noise 0.33 (no training) | 14.70 | 23.38 | 260.5 | 0.927 | 0.330 |

- Against the Bifrost-1 reproduction: FID 12.17 vs 16.99, sFID 19.64 vs 28.27, recall 0.414 vs
  0.242 (all better); IS 209.8 vs 270.2 and precision 0.899 vs 0.939 (worse). The IS gap on
  test went from 112 points (158.1) to 60 (209.8); the validation gain (185 → 221) carried over.
- The price, as on validation but larger on test: FID 9.92 → 12.17 and recall 0.526 → 0.414.
  sFID improved (21.19 → 19.64, the best of any arm so far).
- **Honest position:** this point is essentially the same trade-off as the no-training
  baseline "Bifrost-1 + noise 0.66" (FID 11.37 / IS 206.9 / R 0.438 vs our 12.17 / 209.8 /
  0.414; ours is slightly worse on FID and recall, slightly better on IS, sFID and
  precision): we have moved along the IS–FID line all earlier variants lie on, not above it. A
  claim over Bifrost-1 needs a point above that line, e.g. IS ≥ 260 at FID ≤ 14.7 (the
  Bifrost-1 + guidance + noise row). That is what the full-width head has to deliver.
- ImageNet-val score (job 1509274) and ResNet-50 class accuracy (1509277) had not finished.

Training of the full-width head (`adarq_xflow`, job 1509306) at step 7,500 / 30,000, 0.69
steps/s: held-out flow loss 0.939 at step 5,000 (old head 1.127; gate < 0.827 at the end),
held-out semantic term 3.76 (old checkpoint 4.43).

### Results 2026-12-04: test seed 0 completed; full-width head trained (12/12 jobs of 2026-12-03)

**Test, seed 0, residual temperature 0 (`adarq_rt_sem4_g2_b000`), remaining scores.**

| arm (seed 0) | FID | sFID | IS | P | R | top-1 | FID vs ImageNet val |
|---|---|---|---|---|---|---|---|
| Bifrost-1 (reproduction) | 16.99 | 28.27 | 270.2 | 0.939 | 0.242 | 0.895 | 19.20 |
| AdaRQ-Flow, guidance 2, noise 0.6 (before the fixes) | 9.92 | 21.19 | 158.1 | 0.833 | 0.526 | 0.763 | 9.99 |
| **AdaRQ-Flow, guidance 2, residual temperature 0** | 12.17 | 19.64 | 209.8 | 0.899 | 0.414 | **0.833** | 13.46 |
| Bifrost-1 + noise 0.66 (no training) | 11.37 | 20.41 | 206.9 | 0.885 | 0.438 | 0.826 | — |

ResNet-50 top-1 0.833 (top-5 0.977), up from 0.763; Bifrost-1 0.895. Against ImageNet val:
FID 13.46 / sFID 23.14 / P 0.840 / R 0.403. The conclusion of the previous entry stands: same
trade-off as Bifrost-1 + noise 0.66, on the common IS–FID line.

**Training of the full-width clean-target flow head (`adarq_xflow`, job 1509306, 11 h 32 min;
part 2 exited at once).** 105.4 M trainable (flow head + its conditioning layer); branch, code
head, codebooks frozen (held-out code loss identical, 2.5782). Held-out, 2,048 images, the
averaged weights:

| head | objective | steps | held-out flow loss | held-out semantic term |
|---|---|---|---|---|
| 16-epoch (1024 × 3, velocity) | flow | — | 1.127 | 4.43 |
| semantic λ = 4 (1024 × 3, velocity; best so far) | flow + 1.018 × sem | 10,000 fine-tune | 1.178 | 3.97 |
| **full-width (2048 × 4, clean-target)** | flow + 1.018 × sem | 30,000 from scratch | **0.772** | **3.32** |

Trajectory of the new head (step 5k → 30k): flow 0.939, 0.841, 0.810, 0.791, 0.780, 0.772;
semantic 3.76, 3.54, 3.45, 3.39, 3.35, 3.32.

- Gate (a) passed: flow loss 0.772 < 0.827 (a drop of 0.355 from 1.127, 0.406 from the head
  with the same objective). Caveat stated in advance: the new loss floors `1 − t` at 0.05,
  which lowers it by itself on the 5% of draws with t > 0.95; the semantic term has the same
  definition for all three heads and fell 16% (3.97 → 3.32), so the gain is not a loss artefact.
- The old head's architectural floor (0.734 of 1.127) is gone, as designed. Both losses were
  still falling slowly when the learning rate reached zero; a longer schedule would likely
  give a little more.
- This is a held-out loss, not image quality. Gate (b), validation IS at guidance 2 above
  221.0 (temperature 0) and above 184.7 (temperature 1, no noise patch), is not yet tested:
  the sampling runs are not queued (user's OK needed).

**Queued 2026-12-04 (user's OK): validation of the full-width head.** Requests
`2026-12-04-xf-*` (9 jobs, H200 only): `adarq_xflow`, 2,000 class-balanced images, seed 100,
greedy codes, random-class guidance 2, no noise patch (`null_denoise` off: nothing to remove),
at residual temperature 0, 0.25, and 1 (the plain flow sample at noise 1.0). Gate (b), fixed
before the runs: IS above 221.0 at temperature 0 (semantic head: top-1 0.839), and above 184.7
at temperature 1 (semantic head, noise 0.6 with the patch; at noise 1.0 the 16-epoch head had
143.5). Reference: Bifrost-1 0.888 / IS 280.7.

### Results 2026-12-04: full-width clean-target head on validation (9/9 jobs)

2,000 class-balanced images, seed 100; `adarq_xflow`, greedy codes, random-class guidance 2,
no noise patch. AdaRQ-Flow only (no Bifrost-1 component). ResNet-50 top-1 s.e. ≈ 0.007–0.009.

| arm | residual temperature | top-1 | top-5 | IS | P | R | FID | sFID |
|---|---|---|---|---|---|---|---|---|
| semantic head 1024 × 3 (previous best) | 0 | 0.839 | 0.978 | 221.0 | 0.900 | 0.702 | 26.07 | 105.04 |
| **full-width head** | **0** | 0.879 | 0.986 | **270.2** | 0.934 | 0.705 | 27.73 | 104.59 |
| **full-width head** | **0.25** | **0.887** | 0.990 | 268.8 | 0.931 | 0.703 | 27.36 | 104.89 |
| full-width head | 1 (plain sample, noise 1.0) | 0.814 | 0.961 | 190.2 | 0.853 | 0.710 | 25.05 | 109.42 |
| semantic head, noise 0.6 + patch (old β = 1 control) | 1 | 0.803 | 0.959 | 184.7 | 0.852 | 0.709 | 25.00 | 106.26 |
| 16-epoch head, noise 1.0 + patch | 1 | 0.744 | 0.929 | 143.5 | 0.821 | 0.704 | 25.54 | 110.08 |
| Bifrost-1 (reproduction) | — | 0.888 | 0.990 | 280.7 | 0.942 | 0.676 | 29.83 | 110.71 |
| Bifrost-1 + noise 0.33 (no training) | — | 0.882 | 0.987 | 254.7 | 0.931 | 0.693 | 27.55 | 108.20 |
| Bifrost-1 + guidance 2 + noise 0.33 (no training) | — | 0.889 | 0.984 | 257.7 | 0.932 | 0.701 | 27.68 | 106.72 |
| Bifrost-1 + noise 0.66 (no training) | — | 0.826 | 0.967 | 200.1 | 0.891 | 0.706 | 25.58 | 107.51 |

- **Gate (b) passed on both counts.** Temperature 0: IS 270.2 (bar 221.0), +49 points from the
  head alone. Temperature 1, plain sampling at full noise with no patch: 190.2 (bar 184.7; the
  old architecture at the same noise level: 143.5).
- **The validation gap to Bifrost-1 is essentially closed on class fidelity:** top-1 0.887 vs
  0.888 (temperature 0.25), IS 269–270 vs 281, precision 0.93 vs 0.94; with higher recall
  (0.70 vs 0.68) and lower FID (27.4 vs 29.8) and sFID (104.9 vs 110.7).
- **Against the no-training line:** at the same FID and recall as Bifrost-1 + noise 0.33
  (± guidance), IS is 269–270 vs 255–258 and sFID 104.6–104.9 vs 106.7–108.2. That is above
  the line, by a margin (11–15 IS points on 2,000 images, one seed) that is suggestive, not
  yet established. At temperature 1 the point (0.814 / 190 / 25.05) is on the line
  (noise 0.66: 0.826 / 200 / 25.58).
- Temperature 0.25 matches temperature 0 (IS equal within noise, top-1 0.887 vs 0.879), so
  the result does not depend on switching sampling off.
- Confirms the diagnosis of 2026-12-02: the 1,024-wide velocity head was the main cause of
  the IS gap. Validation only; the claim is decided on test.

**Queued 2026-12-04 (user's OK): TEST protocol, seed 0, full-width head.** Requests
`2026-12-04-test-*` (8 jobs, H200 only). Two settings, both fixed from validation before any
test scoring: `adarq_xflow`, greedy codes, random-class guidance 2, no noise patch, residual
temperature 0.25 (tag `adarq_xf_g2_b025`; primary: real sampling, best validation top-1) and
0 (tag `adarq_xf_g2_b000`; one flow evaluation per token). ADM reference (primary), ImageNet
val, class accuracy. One seed each: a confirmation, not yet a claim. Numbers to beat, seed 0:
Bifrost-1 reproduction 16.99 / 28.27 / 270.2 / R 0.242 / top-1 0.895; Bifrost-1 + guidance 2 +
noise 0.33: 14.70 / 23.38 / 260.5 / R 0.330; Bifrost-1 + noise 0.66: 11.37 / 20.41 / 206.9 /
R 0.438 / 0.826; previous AdaRQ-Flow best 12.17 / 19.64 / 209.8 / R 0.414 / 0.833.

### Results 2026-12-05: TEST, seed 0, full-width head (ADM reference; val score and class accuracy pending)

Test protocol (Bifrost-1's: 10,000 images, 64 MAR steps, FLUX 28 steps, ControlNet scale 0.7).
Both settings fixed on validation before any test scoring: `adarq_xflow`, greedy codes,
random-class guidance 2, no noise patch. Sampling jobs 1509821 (temperature 0.25, 6 h 03 min)
and 1509820 (temperature 0, 5 h 19 min); ADM scores 1509824 / 1509822. One seed each.

| arm (seed 0) | FID | sFID | IS | P | R |
|---|---|---|---|---|---|
| Bifrost-1 (reproduction) | 16.99 | 28.27 | 270.2 | 0.939 | 0.242 |
| Bifrost-1 + guidance 2 + noise 0.33 (no training) | 14.70 | 23.38 | 260.5 | 0.927 | 0.330 |
| Bifrost-1 + noise 0.66 (no training) | 11.37 | 20.41 | 206.9 | 0.885 | 0.438 |
| AdaRQ-Flow, 1024-wide head, temperature 0 (2026-12-03) | 12.17 | 19.64 | 209.8 | 0.899 | 0.414 |
| **AdaRQ-Flow, full-width head, temperature 0.25** (declared primary) | **14.29** | **20.50** | 255.3 | 0.930 | **0.357** |
| **AdaRQ-Flow, full-width head, temperature 0** | 14.30 | 20.74 | **263.1** | 0.924 | 0.355 |

- **Against the Bifrost-1 reproduction:** FID 14.3 vs 16.99 (−2.7), sFID 20.5–20.7 vs 28.27
  (−7.5), recall 0.355–0.357 vs 0.242 (+0.11); IS 263.1 / 255.3 vs 270.2 (−2.6% / −5.5%;
  Bifrost-1's 3-seed mean is 266.5), precision 0.924–0.930 vs 0.939. The IS gap on test went
  112 → 60 → 7 points (temperature 0) with the FID, sFID and recall advantages kept.
- **Against the strengthened no-training baseline** (Bifrost-1 + guidance 2 + noise 0.33;
  14.70 / 23.38 / 260.5 / R 0.330): temperature 0 is better on FID (−0.40), sFID (−2.64),
  IS (+2.6) and recall (+0.025) and level on precision; temperature 0.25 is better on FID,
  sFID, recall, precision and 5 points lower on IS. Only the sFID margin is clearly outside
  seed noise (FID seed s.d. so far 0.1–0.3; IS a few points). On one seed this is "level
  with or slightly above the line", not an established win over that baseline.
- The validation picture carried over: the head change alone moved test IS 209.8 → 263.1 at
  temperature 0.
- Temperature 0.25 was declared primary before scoring; temperature 0 scored higher on IS.
  Both are reported; choosing between them on test numbers would be selection on test.
- **Added 2026-12-05 (jobs 1509823/1509825–1509827), completing the entry (8/8 jobs):**

  | arm (seed 0) | top-1 | top-5 | FID vs ImageNet val | sFID vs val | P / R vs val |
  |---|---|---|---|---|---|
  | Bifrost-1 (reproduction) | 0.895 | — | 19.20 | — | — |
  | Bifrost-1 + noise 0.66 | 0.826 | 0.967 | 12.32 | — | — |
  | AdaRQ-Flow, 1024-wide head, temperature 0 | 0.833 | 0.977 | 13.46 | 23.14 | 0.840 / 0.403 |
  | AdaRQ-Flow, full-width head, temperature 0.25 | 0.883 | 0.989 | 16.65 | 23.99 | 0.887 / 0.344 |
  | AdaRQ-Flow, full-width head, temperature 0 | **0.891** | 0.987 | 16.70 | 24.21 | 0.882 / 0.348 |

  Requested-class accuracy is now level with Bifrost-1 on test (0.891 vs 0.895; s.e. ≈ 0.003
  at 10,000 images), up from 0.833 with the narrow head. Against ImageNet val the FID is
  16.65–16.70 vs Bifrost-1's 19.20.

### Queued 2026-12-05 (user's OK): equal-budget control for the full-width head

**Why.** The full-width head was trained for 30,000 head-only steps on top of the 16-epoch
branch; Bifrost-1 stopped at 16 epochs. The control gives Bifrost-1 the same extra budget.

**What.** `levelb.train_branch --init-from branch_bifrost --train-only head`: Bifrost-1's own
linear head (4.2 M) trained 30,000 more steps on its frozen branch, mask token and position
embedding, with the settings of our head run: batch 128, lr 5e-4, 1,000 warmup steps, linear
decay, seed 0 (same data order and masks), weight average 0.9999; MSE as in the paper. The
head starts from its trained weights (the favourable choice for the baseline). Output
`bifrost_headft`; `final_trainable.pt` is a complete Bifrost-1 branch with the averaged head.
Then the test protocol, seed 0, Bifrost-1's own decoding unchanged (tag `bifrost_headft`), ADM
and ImageNet-val scores, class accuracy. Requests `2026-12-05-train-bifrost_headft`,
`2026-12-05-test-*-bifrost_headft-*` (5 jobs, H200 only; about 12 h training + 6 h test).

**Stated in advance.** A linear head on frozen features is a least-squares problem that 16
epochs of joint training should already have nearly solved, so the expected change is small:
held-out MSE 1.717 → about the same, test numbers within seed noise of 16.99 / 28.27 / 270.2.
If instead it moves towards our numbers, part of our gain is extra training, and the claim
shrinks accordingly.

**What this control does not answer** (not queued): (a) capacity, i.e. whether a 105 M
regression head on Bifrost-1's branch would do as well as codes + flow; (b) the method
trained once from scratch for 16 epochs. Both are in `docs/icml_experiment_plan.md`.

Code: `levelb/train_branch.py` (`--init-from`, `--train-only head`, `--total-steps`, `--ema`;
the average is kept in float32 and checkpointed), `scripts/levelb/train_branch.sbatch`
(`INIT_FROM TRAIN_ONLY TOTAL_STEPS LR WARMUP EMA`), test
`test_head_only_continuation_with_average`.

### Built 2026-12-05: same-capacity control for the Bifrost-1 arm (code only; nothing queued)

**The objection.** AdaRQ-Flow's full-width head trains 105.4 M parameters; Bifrost-1's linear
head has 4.2 M. The equal-budget control (queued above) keeps the linear head, so it does not
tell a bigger head apart from codes + flow.

**The control** (`levelb/wide_head.py`, `train_branch --head wide`). Bifrost-1's frozen
16-epoch branch with the SAME network as our flow head used as a plain regression head:
`ẑ = Linear(h) + FlowHead.net(h, t = 0, cond = h)`, MSE loss, Bifrost-1's decoding. `Linear`
is its own trained head and the MLP's output layer starts at zero, so training starts exactly
at Bifrost-1's prediction and can only add to it. At width 2,048 and depth 4 the head has
105,435,136 parameters, exactly the number the AdaRQ arm trains (verified). Training settings
would be those of our head run: 30,000 head-only steps, lr 5e-4, 1,000 warmup, weight average
0.9999, seed 0. `load_bifrost_branch` reads the head type from the run's `config.json`.

**What each outcome would mean.** If the wide regression head leaves Bifrost-1 where it is
(FID about 17, recall about 0.24), capacity is not the explanation. If it reaches our numbers
(FID about 14.3, sFID about 20.6, recall about 0.36 at IS about 260), the discrete codes and
the flow add nothing over a larger regression head and the method claim falls. A regression
head predicts a conditional mean, so the prior expectation is higher IS and precision with
recall no better; it is a real test either way. The matched strengthened baseline (wide head
+ guidance 2 + noise 0.33) should be run alongside it.

Also: the trainable totals are 2.78 B (Bifrost-1) vs 2.89 B (ours), a 3.8% difference; that
is context for the paper, not a substitute for the control.

Tests: `test_wide_head_capacity_control`. Shared code touched: `TimeEmbed` casts its input to
its weights' dtype (no change for float32 heads; needed when the Bifrost model runs in bf16).

### Results 2026-12-06: equal-budget control, training part (1/5 jobs; test run waiting for a node)

`bifrost_headft` (job 1509946, 10 h 45 min): Bifrost-1's linear head trained 30,000 more
steps on its frozen branch, same schedule, data order and weight average as our head run.
Held-out MSE of the averaged head (2,048 images, fixed masks):

| step | 0 (16-epoch run) | 5k | 10k | 15k | 20k | 25k | 30k |
|---|---|---|---|---|---|---|---|
| held-out MSE | 1.717 | 1.71704 | 1.71690 | 1.71686 | 1.71693 | 1.71698 | 1.71705 |

As stated in advance: no change (differences in the fifth digit). The linear head was already
at its optimum for the frozen branch, so 30,000 extra head-only steps give Bifrost-1 nothing.
Over the same steps our head's held-out flow loss went 0.939 → 0.772. The extra training
budget therefore does not explain the difference in loss; the test-protocol run of this
checkpoint (job 1509947 and its scores) had been waiting for a free H200 since 19:41 cluster
time on 2026-12-05 and is the confirmation on images.

### Results 2026-12-07: equal-budget control on the TEST protocol (5/5 jobs)

`bifrost_headft` seed 0 (sampling job 1509947, 5 h 14 min; scores 1509948–1509950): Bifrost-1
with its linear head trained 30,000 more steps, its own decoding unchanged.

| arm (seed 0) | FID | sFID | IS | P | R | top-1 | FID vs ImageNet val |
|---|---|---|---|---|---|---|---|
| Bifrost-1 (reproduction, 16 epochs) | 16.99 | 28.27 | 270.2 | 0.939 | 0.242 | 0.895 | 19.20 |
| **Bifrost-1 + 30,000 head-only steps (equal budget)** | 16.96 | 28.30 | 269.5 | 0.939 | 0.248 | 0.892 | 19.21 |
| AdaRQ-Flow, full-width head, temperature 0.25 | 14.29 | 20.50 | 255.3 | 0.930 | 0.357 | 0.883 | 16.65 |
| AdaRQ-Flow, full-width head, temperature 0 | 14.30 | 20.74 | 263.1 | 0.924 | 0.355 | 0.891 | 16.70 |

- As stated in advance: every metric is within seed noise of the original Bifrost-1 (FID
  16.96 vs 16.99; Bifrost-1's 3-seed s.d. is 0.09). The extra 30,000 head-only steps give
  Bifrost-1 nothing, on the loss (1.717 → 1.717) or on images.
- The differences between the arms (FID −2.7, sFID −7.5, recall +0.11 for ours; IS −7 to
  −15) are therefore not an effect of the extra training budget.
- Still open, and not answered by this control: capacity (a 105.4 M regression head on
  Bifrost-1's branch; code built 2026-12-05, not queued), seeds 1–2, and the from-scratch
  16-epoch run.

### Queued 2026-12-07 (user's OK): same-capacity control

Requests `2026-12-07-train-bifrost_widehead` and `2026-12-07-test-*-bifrost_widehead*` (9
jobs, H200 only). Training: `train_branch --init-from branch_bifrost --train-only head --head
wide --head-width 2048 --head-depth 4`, 30,000 steps, lr 5e-4, 1,000 warmup, weight average
0.9999, seed 0, MSE; 105,435,136 trainable parameters, the number our arm trained; output
`bifrost_widehead`. Then the test protocol, seed 0, twice: Bifrost-1's own decoding (tag
`bifrost_widehead`) and the strengthened setting, random-class guidance 2 + token noise 0.33
(tag `bifrost_widehead_g20_n033`), each with ADM score, ImageNet-val score, class accuracy.

**Reading fixed in advance** (seed 0 references: Bifrost-1 16.99 / 28.27 / 270.2 / R 0.242;
Bifrost-1 + guidance 2 + noise 0.33: 14.70 / 23.38 / 260.5 / R 0.330; ours 14.30 / 20.74 /
263.1 / R 0.355 at temperature 0 and 14.29 / 20.50 / 255.3 / R 0.357 at 0.25):
- the control stays near the linear-head rows → capacity is not the explanation;
- the control reaches ours (FID ≤ 14.5, sFID ≤ 21, recall ≥ 0.35 at IS ≥ 255) in either
  setting → a larger regression head does what codes + flow do, and the method claim falls;
- in between → the claim shrinks to the part the control does not reach.
Held-out MSE is logged every 5,000 steps (linear head: 1.717); a lower MSE alone does not
decide anything, the test rows do.

### Status 2026-12-07, 21:00 cluster time: same-capacity control training (step 11,850 / 30,000)

Job 1510045 on vhpc15, 105,435,136 trainable parameters, 0.73 steps/s; the two test runs and
their scores wait behind it (jobs 1510046–1510053).

| step | linear head, equal-budget control | wide head (105.4 M) |
|---|---|---|
| held-out MSE, 5,000 | 1.71704 | 1.71704 |
| held-out MSE, 10,000 | 1.71690 | 1.71691 |
| mean training loss, steps 8,000–12,000 (same batches) | 1.62100 | 1.62130 |

The wide head has learned nothing so far: held-out MSE equals the linear head's to five
digits and its training loss on the same batches is not lower (+0.0003, the size of the
optimiser's noise in a head whose useful output is zero). Gradients reach it (gradient norm
0.06 vs 0.011), so it is being trained.

**Is the control able to win at all?** Checked locally, because a null from a broken control
would be worthless: with the control's optimiser, on synthetic data with a nonlinear signal
worth 2% of the error, the same head goes from the linear optimum to the noise floor in
1,500 steps (held-out 1.724 → 1.696; floor 1.690), identically in float32 and under bf16
autocast. Now a unit test (`test_wide_head_learns_a_small_nonlinear_signal`).

**Reading so far (the test runs decide).** The residual `z − Linear(h)` of Bifrost-1's branch
is not predictable from `h`: after 16 epochs the linear readout already gives the conditional
mean the branch can express, and under MSE no head, whatever its size, can do better than a
conditional mean. Our head's lower loss comes from an input a regression head does not have,
the discrete codes of the target, which is the method. If the remaining 18,000 steps do not
change this, the test rows will reproduce Bifrost-1's.

### Results 2026-12-08: same-capacity control, training part (1/9 jobs; test runs in progress)

`bifrost_widehead` (job 1510045, 11 h 07 min): Bifrost-1's frozen branch with the 105.4 M
regression head, 30,000 head-only steps. Held-out MSE of the averaged head (2,048 images,
fixed masks), next to the linear-head control on the same schedule:

| step | 5k | 10k | 15k | 20k | 25k | 30k |
|---|---|---|---|---|---|---|
| linear head (4.2 M) | 1.71704 | 1.71690 | 1.71686 | 1.71693 | 1.71698 | 1.71705 |
| wide head (105.4 M) | 1.71704 | 1.71691 | 1.71686 | 1.71693 | 1.71698 | 1.71705 |

Identical to five digits at every evaluation: 25 times the head parameters buy Bifrost-1
nothing in held-out error. With the local check that this head does learn a nonlinear signal
when one exists, this says the residual of Bifrost-1's prediction is not predictable from its
hidden state, as expected for a regression (conditional-mean) model. The averaged wide head
is therefore numerically the linear head plus an MLP whose output is near zero, and the test
rows are expected to reproduce Bifrost-1's (16.99 / 28.27 / 270.2; with guidance 2 + noise
0.33: 14.70 / 23.38 / 260.5). Test run 1 (job 1510046, plain decoding) was at 2,096 / 10,000
images at 05:08 cluster time; run 2 (1510047) was waiting for a free H200.

### Results 2026-12-09: same-capacity control on the TEST protocol (ADM scores; class accuracy pending)

`bifrost_widehead` seed 0: Bifrost-1's frozen branch with the 105.4 M regression head (jobs
1510046/1510047 sampling, 1510048/1510050 ADM scores, 1510049 val score). The scoring jobs
waited about 10 h for a free H200.

| arm (seed 0) | head params | FID | sFID | IS | P | R |
|---|---|---|---|---|---|---|
| Bifrost-1 (reproduction) | 4.2 M | 16.99 | 28.27 | 270.2 | 0.939 | 0.242 |
| Bifrost-1, equal budget (+30k head steps) | 4.2 M | 16.96 | 28.30 | 269.5 | 0.939 | 0.248 |
| **Bifrost-1, same capacity (wide head)** | 105.4 M | 17.10 | 28.33 | 269.7 | 0.942 | 0.243 |
| Bifrost-1 + guidance 2 + noise 0.33 | 4.2 M | 14.70 | 23.38 | 260.5 | 0.927 | 0.330 |
| **Bifrost-1, same capacity + guidance 2 + noise 0.33** | 105.4 M | 14.54 | 23.37 | 263.0 | 0.924 | 0.329 |
| AdaRQ-Flow, full-width head, temperature 0.25 | 105.4 M | 14.29 | 20.50 | 255.3 | 0.930 | 0.357 |
| AdaRQ-Flow, full-width head, temperature 0 | 105.4 M | 14.30 | 20.74 | 263.1 | 0.924 | 0.355 |

Same-capacity control against ImageNet val (plain decoding): FID 19.37 (Bifrost-1 19.20).

Added 2026-12-09 (jobs 1510051–1510053; the entry is now complete, 9/9 jobs). ResNet-50
requested-class accuracy and ImageNet-val FID:

| arm (seed 0) | top-1 | top-5 | FID vs ImageNet val |
|---|---|---|---|
| Bifrost-1 (reproduction) | 0.895 | — | 19.20 |
| Bifrost-1, same capacity | 0.894 | 0.990 | 19.37 |
| Bifrost-1 + guidance 2 + noise 0.33 | 0.890 | 0.986 | 16.96 |
| Bifrost-1, same capacity + guidance 2 + noise 0.33 | 0.892 | 0.986 | 16.80 |
| AdaRQ-Flow, full-width head, temperature 0 | 0.891 | 0.987 | 16.70 |
| AdaRQ-Flow, full-width head, temperature 0.25 | 0.883 | 0.989 | 16.65 |

Class accuracy is the same for every arm within noise (0.883–0.895); the wide head changes
nothing here either.

**Reading, as fixed in advance:** the control stays at the linear-head rows in both settings
(plain: 17.10 / 28.33 / 269.7 vs 16.99 / 28.27 / 270.2; strengthened: 14.54 / 23.37 / 263.0 vs
14.70 / 23.38 / 260.5) and does not reach ours on sFID (23.4 vs 20.5–20.7) or recall (0.329 vs
0.355–0.357). **Capacity is not the explanation**: a regression head with exactly our number
of parameters changes nothing for Bifrost-1, on the loss or on images.

**What the control also shows, against us.** The two strengthened Bifrost-1 rows differ only
by a head whose extra output is near zero, so their spread (FID 14.70 vs 14.54, IS 260.5 vs
263.0) is a direct estimate of run-to-run noise for that baseline: about 0.2 FID and 2.5 IS.
On that scale our advantage over the strengthened baseline is clear on sFID (−2.6 to −2.9)
and recall (+0.026 to +0.028; the three plain Bifrost-1 rows agree within 0.006), marginal on
FID (−0.24 to −0.41) and absent on IS (263.1 vs 263.0 at temperature 0; −8 at 0.25). The
defensible claim on one seed is therefore: clearly better than Bifrost-1 (FID −2.7, sFID
−7.5, recall +0.11, IS −3%), and better than its strengthened version on sFID and recall
only. Seeds 1–2 are needed to say more.

### Queued 2026-12-09 (user's OK): seeds 1 and 2 on the TEST protocol

Requests `2026-12-09-test-*` (24 jobs, H200 only): seeds 1 and 2 of three arms, settings
unchanged from seed 0 — AdaRQ-Flow full-width head at residual temperature 0.25
(`adarq_xf_g2_b025`, declared primary) and 0 (`adarq_xf_g2_b000`), and the strengthened
baseline Bifrost-1 + guidance 2 + noise 0.33 (`bifrost_g20_n033`). Each with ADM score,
ImageNet-val score, class accuracy. About 5.5–6 h of sampling per run, 34 GPU-hours in all.
Bifrost-1 itself already has 3 seeds (16.98 ± 0.09 / 28.30 / 266.5). Question the seeds
answer, fixed in advance: is the FID margin over the strengthened baseline (seed 0: −0.24 to
−0.41) larger than the seed spread; the sFID (−2.6 to −2.9) and recall (+0.027) margins are
expected to hold. Results are reported as mean ± s.d. over 3 seeds for all four arms.

### Results 2026-12-10 (interim): seeds 1–2 on the TEST protocol, ADM scores 8 of 9 runs

ADM reference, 10,000 images per run; mean ± s.d. over the seeds scored so far. Class
accuracy and ImageNet-val scores of seeds 1–2, and the ADM score of the strengthened
baseline's seed 2, were still queued (jobs 1510128–1510142).

| arm | seeds | FID | sFID | IS | P | R |
|---|---|---|---|---|---|---|
| Bifrost-1 (reproduction) | 3 | 16.98 ± 0.09 | 28.30 | 266.5 | 0.938 | 0.246 |
| Bifrost-1 + guidance 2 + noise 0.33 | 2 (s0, s1) | 14.72 ± 0.03 | 23.30 ± 0.12 | 259.0 ± 2.2 | 0.926 | 0.328 |
| **AdaRQ-Flow, temperature 0.25** | 3 | **14.22 ± 0.18** | **20.59 ± 0.11** | 256.9 ± 2.1 | 0.929 | **0.357 ± 0.002** |
| **AdaRQ-Flow, temperature 0** | 3 | 14.23 ± 0.07 | 20.86 ± 0.15 | 258.4 ± 5.2 | 0.927 | 0.353 ± 0.008 |

Per seed (FID / sFID / IS / R): temperature 0.25 — s0 14.29 / 20.50 / 255.3 / 0.357, s1
14.01 / 20.71 / 256.1 / 0.354, s2 14.35 / 20.57 / 259.2 / 0.358; temperature 0 — s0 14.30 /
20.74 / 263.1 / 0.355, s1 14.23 / 21.03 / 252.8 / 0.344, s2 14.17 / 20.82 / 259.3 / 0.358;
strengthened baseline — s0 14.70 / 23.38 / 260.5 / 0.330, s1 14.74 / 23.21 / 257.4 / 0.327.

Reading (interim; the baseline's third seed is pending):
- **Against Bifrost-1** (3 vs 3 seeds): FID −2.76, sFID −7.7, recall +0.11, IS −3.6%
  (256.9 vs 266.5), precision −0.009. Every seed of ours is better than every seed of
  Bifrost-1 on FID, sFID and recall.
- **Against the strengthened baseline**, the question fixed in advance: the FID margin is
  −0.50 (temperature 0.25) / −0.49 (temperature 0), and every one of our six seeds (14.01–
  14.35) is below both baseline seeds (14.70, 14.74); the margin is several times either
  arm's seed spread (0.03–0.18). sFID −2.4 to −2.7 and recall +0.025 to +0.029 hold on every
  seed. IS is level within noise (256.9 / 258.4 vs 259.0, spreads 2–5). So on 3 seeds the
  claim over the strengthened baseline extends to FID, provided its third seed agrees.
- Temperature 0's IS advantage over 0.25 on seed 0 (263 vs 255) did not hold up (258.4 ±
  5.2 vs 256.9 ± 2.1): the two settings are level on every metric, and 0.25, the declared
  primary, has the smaller spread.

### Results 2026-12-10: 3 seeds on the TEST protocol, final ADM scores (9/9 runs)

The strengthened baseline's seed 2 (job 1510131): 14.54 / 23.23 / 260.2 / P 0.928 / R 0.339.
Mean ± s.d. over 3 seeds, ADM reference, 10,000 images per run:

| arm | FID | sFID | IS | P | R | top-1 | FID vs ImageNet val |
|---|---|---|---|---|---|---|---|
| Bifrost-1 (reproduction) | 16.98 ± 0.09 | 28.30 | 266.5 | 0.938 | 0.246 | 0.895 (s0) | 19.20 (s0) |
| Bifrost-1 + guidance 2 + noise 0.33 | 14.66 ± 0.11 | 23.27 ± 0.09 | 259.4 ± 1.7 | 0.927 | 0.332 ± 0.006 | 0.886 ± 0.004 | 16.92 ± 0.07 |
| **AdaRQ-Flow, temperature 0.25** (primary) | **14.22 ± 0.18** | **20.59 ± 0.11** | 256.9 ± 2.1 | 0.929 | **0.357 ± 0.002** | 0.882 ± 0.002 | **16.55 ± 0.23** |
| AdaRQ-Flow, temperature 0 | 14.23 ± 0.07 | 20.86 ± 0.15 | 258.4 ± 5.2 | 0.927 | 0.353 ± 0.008 | 0.883 ± 0.007 | 16.60 ± 0.09 |

**Reading, against the question fixed in advance (is the FID margin over the strengthened
baseline larger than the seed spread?): yes.**
- FID −0.45 (temperature 0.25) / −0.43 (temperature 0). Complete separation: all six of our
  seeds (14.01–14.35) lie below all three baseline seeds (14.54–14.74). Welch t ≈ 3.7 and
  5.9 on 3 + 3 seeds; with n = 3 this is evidence, not a precise p-value.
- sFID −2.7 / −2.4 and recall +0.025 / +0.021, separated on every seed.
- IS −2.5 / −1.0, precision level, class accuracy −0.005 / −0.004: level within noise, not
  better. ImageNet-val FID −0.37 / −0.32 (3 seeds each; seed-2 baseline scores added
  2026-12-10, jobs 1510136/1510142: top-1 0.888, val FID 16.84).
- Against plain Bifrost-1: FID −2.76, sFID −7.7, recall +0.11, IS −3.6%, precision −0.009,
  top-1 −0.013.

**Claim supported on the ImageNet protocol (3 seeds, all controls in place):** AdaRQ-Flow
beats Bifrost-1 on FID, sFID and recall at 3.6% lower IS, and beats Bifrost-1's strongest
no-training variant (guidance + noise) on FID, sFID and recall at level IS, precision and
class accuracy. Neither the extra training budget (equal-budget control) nor head capacity
(same-capacity control) explains the difference. Not yet covered: text-to-image benchmarks,
decoding steps / cost, the single-stage 16-epoch run (see `docs/icml_experiment_plan.md`).

### Queued 2026-12-10 (user's OK): the "why codes?" ablation

**Question.** Do the discrete codes matter, or does the full-width flow head do the work by
itself? Needed by the paper's framing (`docs/paper_outline.md`).

**Arm.** `adarq_nocodes`: the same full-width clean-target flow head (2048 × 4), trained from
scratch on the same frozen 16-epoch AdaRQ branch with exactly the settings of `adarq_xflow`
(30,000 steps, lr 5e-4, 1,000 warmup, EMA 0.9999, semantic weight 4 × balanced = 1.018,
seed 0), but with **no codes**: the flow models the whole latent from the hidden state
(`--no-codes`: code sum fixed at 0, flow scale = latent RMS over 1,024 train images instead of
the residual RMS). Sampling identical to ours (random-class guidance 2 on the flow, residual
temperature as the mean-blend). Code: `AdaRQHeads.codes_off`, tests
`test_no_codes_head_models_the_whole_latent`, `test_no_codes_training_run`.

**Runs** (requests `2026-12-10-train-adarq_nocodes-*`, `2026-12-10-nc-*`, `2026-12-10-test-*`,
15 jobs, H200 only): training (~11 h); validation at guidance 2 with temperature 0 / 0.25 / 1
(same as the `pilot_xf_*` runs: ours 0.879 / IS 270.2, 0.887 / 268.8, 0.814 / 190.2); test
seed 0 at temperature 0.25, our declared primary setting (ours seed 0: 14.29 / 20.50 / 255.3 /
R 0.357; 3 seeds 14.22 / 20.59 / 256.9 / 0.357).

**Reading fixed in advance.** Codes matter if the no-codes arm is clearly worse on test at the
same setting (FID or sFID worse by more than our seed spread, about 0.2, or recall lower by
more than 0.01, or IS lower by more than 5). If it matches ours, the codes are not what makes
the method work and the paper's framing must change to "a full-rank generative head". Note
in advance: at temperature 0 the no-codes head's output is its estimate of E[z | h], i.e. a
regression prediction, so its temperature-0 validation row is a built-in check of the MSE
ceiling.

### 2026-12-11: why-codes ablation — training done, sampling failed on a bug, requeued

Training (`adarq_nocodes`, job 1510269, 11 h 56 min; flow scale = latent RMS 2.068).
Held-out (averaged weights), step 5k → 30k: flow 0.818, 0.685, 0.641, 0.616, 0.601, 0.591;
semantic term 5.38 → 4.92. Not comparable with `adarq_xflow`'s 0.772 / 3.32 on the flow loss
(different target: the whole latent at scale 2.07 vs the residual after codes at scale 1.40);
the semantic term is on the same scale for both (logit error of the implied latent) and is
**48% higher without codes (4.92 vs 3.32)**: the class information the codes carry is not
recovered by the flow alone. Images decide; see the requeued runs.

The four sampling jobs (1510271–1510273, 1510277) failed in their first batch: `KeyError:
'kl'` in `sample.py`'s code-information log, because the no-codes path of
`AdaRQHeads.sample` returned no per-level statistics (my bug; the unit tests did not cover
the sampler CLI with guidance). Fixed (zero statistics per level, there are no codes) and
covered by `test_no_codes_head_through_the_sampler_cli`. The 9 dependent scoring jobs were
cancelled (`ops/cancel/2026-12-11-cancel-nc-dependents.json`) and the same 13 jobs requeued
unchanged under new ids (`2026-12-11-nc2-*`, `2026-12-11-test-*adarq_nc_g2_b025*`).

### Results 2026-12-11: the "why codes?" ablation (12/13 jobs; test val-score running)

Same full-width clean-target flow head, same frozen branch, same training and sampling, **no
discrete codes**. Validation (2,000 images, seed 100, guidance 2):

| head | temperature | top-1 | IS | P | R | FID | sFID |
|---|---|---|---|---|---|---|---|
| with codes (ours) | 0 | 0.879 | 270.2 | 0.934 | 0.705 | 27.73 | 104.59 |
| **no codes** | 0 | 0.821 | 209.3 | 0.894 | 0.692 | 27.02 | 105.49 |
| with codes (ours) | 0.25 | 0.887 | 268.8 | 0.931 | 0.703 | 27.36 | 104.89 |
| **no codes** | 0.25 | 0.823 | 209.3 | 0.893 | 0.696 | 26.20 | 105.55 |
| with codes (ours) | 1 | 0.814 | 190.2 | 0.853 | 0.710 | 25.05 | 109.42 |
| **no codes** | 1 | 0.730 | 143.2 | 0.839 | 0.700 | 25.68 | 111.73 |

Test, seed 0, temperature 0.25 (job 1510334 sampling, 1510335 ADM score, 1510340 class acc):

| arm (test) | FID | sFID | IS | P | R | top-1 |
|---|---|---|---|---|---|---|
| AdaRQ-Flow with codes, 3 seeds | 14.22 ± 0.18 | 20.59 ± 0.11 | 256.9 ± 2.1 | 0.929 | 0.357 | 0.882 |
| AdaRQ-Flow with codes, seed 0 | 14.29 | 20.50 | 255.3 | 0.930 | 0.357 | 0.883 |
| **no codes, seed 0** | 12.06 | 21.10 | 216.5 | 0.901 | 0.400 | 0.836 |
| Bifrost-1 + noise 0.66 (no training), seed 0 | 11.37 | 20.41 | 206.9 | 0.885 | 0.438 | 0.826 |
| Bifrost-1 + guidance 2 + noise 0.33, 3 seeds | 14.66 ± 0.11 | 23.27 ± 0.09 | 259.4 ± 1.7 | 0.927 | 0.332 | 0.886 |

**Reading fixed in advance: codes matter.** At the same setting the no-codes head is worse on
IS (−39), sFID (+0.6) and class accuracy (−0.047), beyond every threshold set before the run.
It is better on FID (−2.2) and recall (+0.043): it sits at a different point of the
fidelity–diversity trade-off, not above ours.

**Where it sits relative to the no-training trade-off line.** Interpolating the line through
the two Bifrost-1 baselines (noise 0.66: 11.37 / 206.9 / 20.41 / R 0.438; guidance 2 + noise
0.33: 14.70 / 260.5 / 23.38 / R 0.330) at each arm's FID:
- no codes (FID 12.06): line predicts IS 218.0, sFID 21.03, R 0.416; observed 216.5, 21.10,
  0.400 — **on the line** (slightly below on recall).
- with codes (FID 14.22): line predicts IS 252.8, sFID 22.95, R 0.346; observed 256.9, 20.59,
  0.357 — **above the line** on all three (sFID by 2.4).

So the full-width flow head alone reproduces exactly what regression + noise can reach; the
discrete codes are what moves the method off that line. Consistent with the training log:
the semantic term (class-logit error of the implied latent) is 48% higher without codes (4.92
vs 3.32). This is the evidence for T3 in `docs/paper_outline.md` ("commitment, not averaging").

Caveats: one seed for the no-codes arm and for the noise-0.66 baseline; guidance weight 2 was
tuned for the head with codes and kept fixed here (the pre-registered comparison); without
codes the residual temperature has almost no effect (val IS 209.3 at 0 and at 0.25), i.e.
the no-codes head is nearly deterministic given its context, as a regression head is.

## Cross-family study (decided 2026-12-10/12)

Purpose: show the regression bottleneck and the gain from AdaRQ-Flow across MLLM families,
not only Qwen2.5-VL-3B. Backbones one at a time, each finished and read before the next:
(1) Qwen2.5-VL-3B at the reduced recipe (calibration), (2) InternVL2.5-1B, (3) SmolVLM,
(4) Qwen2-VL-2B, (5) LLaVA-OneVision-0.5B, (6) InternVL2.5-2B. Backbones 2–6 need a generic
re-implementation of Bifrost-1's branch (upstream's is built into a modified Qwen2.5-VL).

**Reduced recipe** (identical for every backbone; both arms identical except head and loss):
- data: ImageNet-100 = every 10th class (0, 10, …, 990), the rows of `split_seed0.npz` of those
  classes (`split_in100.npz`, `levelb.make_subset_split`); every stage reads it through
  `LEVELB_SPLIT` (`levelb.splits`), which each run records in its config;
- latents 64 tokens at 224 px, rendered at 256 px;
- ControlNet trained once on real latents of the subset (2 epochs), shared by both arms;
- branches 4 epochs of the subset, batch 128, lr 5e-4, warmup 400, seed 0;
- AdaRQ-Flow: tokenizer refit on the subset; semantic probe over the 100 classes; full-width
  clean-target flow head on the frozen branch, 10,000 steps, lr 5e-4, warmup 1,000, EMA
  0.9997, semantic weight 4 × balanced;
- sampling as at full scale: AdaRQ-Flow greedy codes, random-class guidance 2 (negatives drawn
  from the 100 classes), residual temperature 0.25; Bifrost-1 plain and + guidance 2 + noise
  0.33;
- test: 10,000 images, classes uniform over the 100, seed 0; FID / sFID / IS / P / R against
  the 5,000 ImageNet VALIDATION images of those classes (`REF=val_in100`,
  `levelb.val_ref --classes-from`), plus ResNet-50 requested-class accuracy.

### Queued 2026-12-12 (user's OK): calibration run, Qwen2.5-VL-3B on the reduced recipe

Requests `2026-12-12-in100-*` (16 jobs, H200 only): setup (split + reference) → ControlNet
(`controlnet_in100`) ‖ Bifrost-1 branch (`branch_in100_bifrost`) ‖ AdaRQ tokenizer + branch
(`adarq_tok_in100`, `branch_in100_adarq`) → semantic probe (`sem_probe_in100`) → flow head
(`adarq_in100_xflow`) → three test runs (`in100_bifrost`, `in100_bifrost_g20_n033`,
`in100_adarq_xf_g2_b025`, seed 0) with scores and class accuracy. Estimated ~20–25 GPU-hours.

**Pass criterion, fixed in advance:** the reduced recipe reproduces the full-scale ordering —
AdaRQ-Flow better than both Bifrost-1 arms on FID, sFID and recall, IS within ~5% of the
strengthened baseline. If it fails, the recipe (most likely the 4-epoch budget) is revised
before any other backbone is run; the other backbones' numbers are only interpretable once
the calibration passes.

Code: `levelb/splits.py`, `levelb/make_subset_split.py`, `levelb/val_ref.py
--classes-from`, class-subset sampling and guidance negatives in `levelb/sample.py`, probe
over the subset's classes in `levelb/sem_diag.py`, `scripts/levelb/subset_setup.sbatch`,
`EPOCHS`/`TOK`/`PROBE_OUT` overrides in the job scripts, `REF=val_<subset>` in
`scripts/bench/adm_score.sbatch`. Tests: `levelb/tests/test_subset.py`.

### 2026-12-13: calibration run — Bifrost-1 arm done; AdaRQ arm requeued after a bug

Setup (job 1510386): `split_in100.npz` holds 100 classes, 127,101 train rows, 1,034
held-out rows; reference `val_in100` = 5,000 ImageNet validation images.

Finished: ControlNet (`controlnet_in100`, 5,294 steps, 10 h 36 min; held-out flow loss
0.490); Bifrost-1 branch (`branch_in100_bifrost`, 3,968 steps = 4 epochs, 2 h 20 min;
held-out MSE 1.864, full-scale branch 1.717); both Bifrost-1 test runs (seed 0, 10,000 images
over the 100 classes, FID against `val_in100`):

| arm (calibration, seed 0) | FID | sFID | IS | P | R | top-1 |
|---|---|---|---|---|---|---|
| Bifrost-1 | 29.00 | 62.88 | 64.9 | 0.816 | 0.186 | 0.817 |
| Bifrost-1 + guidance 2 + noise 0.33 | 27.76 | 59.98 | 65.7 | 0.820 | 0.209 | 0.827 |

Not comparable with the full-scale numbers: IS is bounded by about the number of classes
generated (≈ 100 here, ≈ 1000 at full scale); FID and sFID are against a 5,000-image
reference of 100 classes (higher by construction). Only the comparison between arms of the
same recipe counts.

**AdaRQ-Flow branch failed at its very last step** (job 1510387, after 3,968/3,968 steps):
the final held-out evaluation asked for `--eval-n` 2,048 rows but the subset has 1,034, so
`train_adarq._evaluate` fed an empty batch to the tokenizer (`IndexError`). The Bifrost-1
trainer slices the held-out set first and was not affected. My bug in the subset path;
fixed (`n = min(n, len(heldout))`) and tested (`test_flow_only_finetune_with_sem_and_diag`,
held-out set smaller than `--eval-n`). The run resumes from its step-2,000 checkpoint (the
tokenizer is kept: τ 0.734, residual RMS 1.317). Its pending dependents were cancelled
(`ops/cancel/2026-12-13-cancel-in100-adarq-dependents.json`) and requeued unchanged as
`2026-12-13-in100r-*` (6 jobs).

### Queued 2026-12-13 (user's OK): the cheap remaining items

Requests `2026-12-13-abl-*`, `2026-12-13-fig-grid-main`, `2026-12-13-theory-stats-full`
(10 jobs, H200 only, ~15 GPU-hours):
- **Ablation rows on test, seed 0** (full-width head `adarq_xflow`, greedy codes):
  no guidance at temperature 0.25 (`adarq_xf_g1_b025`; validation analogue: unguided rows of
  2026-12-03) and guidance 2 with plain sampling, temperature 1 (`adarq_xf_g2_b100`;
  validation: 0.814 / IS 190.2). ADM and ImageNet-val scores, class accuracy. Reference row:
  guidance 2, temperature 0.25, seed 0: 14.29 / 20.50 / 255.3 / R 0.357 / top-1 0.883.
- **Figure:** sample grid, seed 0, the same 16 classes per column for Bifrost-1, Bifrost-1 +
  guidance + noise, AdaRQ-Flow and the no-codes ablation, with a held-out real image on top
  (`results/levelb/figures/grid_main_seed0.png`).
- **Analysis numbers** (`levelb.theory_stats`, real latents only, 50 train images per class):
  spectra of the total and within-class patch-latent covariance; the isotropic-noise bound
  (share of the regression's Fréchet gap that no isotropic noise level can remove:
  1 − (tr Σ^½)² / (d tr Σ)); the share of within-class variance decided by the Stage-0 codes.
  Tests: `levelb/tests/test_theory_stats.py`.
Not included: patch coherence of generated rollouts (needs the sampler to save latents).

### Results 2026-12-13: analysis numbers and main sample grid

`levelb.theory_stats` on the full-ImageNet latents (job 1510518; 50 train images per class,
3.2 M patch latents of width 2,048; `results/levelb/theory_stats_adarq_tok.json`):

| covariance | trace | participation ratio | components for 50 / 90 / 99% | share of the regression gap no isotropic noise can remove |
|---|---|---|---|---|
| total | 7,067 | 70.0 | 49 / 374 / 1,191 | 0.668 |
| within class | 6,457 | 66.4 | 49 / 388 / 1,222 | 0.661 |

- Between-class share of the variance: 8.6% (as measured by `latent_stats`).
- The Stage-0 codes (adaptive, mean depth ≈ 2) decide 38.4% of the within-class variance;
  the other 61.6% is left to the flow residual.
- Reading (T2 in the outline): for a class-conditional Gaussian proxy, adding the best
  isotropic noise to a regression prediction closes at most a third of its Fréchet gap in
  latent space; two thirds remain because the latent covariance is strongly anisotropic. A
  proxy only (the true Cov(z | h) is smaller than the within-class covariance), but it is
  consistent with the single IS–FID line of every noise / guidance variant.

Figure `results/levelb/figures/grid_main_seed0.png` (job 1510517): seed 0, 16 classes,
rows real / Bifrost-1 / Bifrost-1 + guidance + noise / AdaRQ-Flow / no codes.

Calibration run (AdaRQ arm): branch finished (job 1510505; held-out flow 1.193, code CE 2.554);
probe over the 100 classes top-1 0.938 on true held-out latents, balanced semantic weight
0.870 → 3.478 at 4 ×; head (job 1510507, 10,000 steps): held-out flow 1.039 → 0.944, semantic
term 1.035 → 0.983. Test sampling running.

### Queued 2026-12-13 (user's OK): remaining ablations

Requests `2026-12-13-abl2-*` (18 jobs, H200 only, ~46 GPU-hours). All sampled at the main
setting (greedy codes, random-class guidance 2, residual temperature 0.25), test protocol,
with ADM and ImageNet-val scores and class accuracy. Reference: full method, 3 seeds, 14.22 ±
0.18 / 20.59 ± 0.11 / 256.9 ± 2.1 / R 0.357 / top-1 0.882; seed 0 14.29 / 20.50 / 255.3.
1. **No semantic loss** (`adarq_xflow_nosem`): the full-width clean-target head trained
   exactly as `adarq_xflow` but without the semantic term; test seed 0 (`adarq_xfns_g2_b025`).
2. **Clean-target at width 1,024** (`adarq_xflow_w1024`, depth 4, semantic term kept): the
   clean-target parameterisation without full width — separates the two parts of the
   head fix (the narrow velocity head of 2026-12-03 scored 12.17 / 19.64 / 209.8 on seed 0
   at temperature 0); test seed 0 (`adarq_xfw1024_g2_b025`).
3. **No-codes ablation, seeds 1 and 2** (`adarq_nc_g2_b025`; seed 0: 12.06 / 21.10 / 216.5 /
   R 0.400 / top-1 0.836).

### Results 2026-12-13: two ablation rows on test (seed 0)

Full-width head `adarq_xflow`, greedy codes, test protocol, ADM reference (jobs 1510511–1510516,
1510519–1510520):

| setting (seed 0) | FID | sFID | IS | P | R | top-1 | FID vs val |
|---|---|---|---|---|---|---|---|
| guidance 2, temperature 0.25 (main, 3-seed mean in brackets) | 14.29 (14.22) | 20.50 (20.59) | 255.3 (256.9) | 0.930 | 0.357 | 0.883 | 16.65 |
| **no guidance, temperature 0.25** | 13.98 | 22.97 | 231.7 | 0.927 | 0.353 | 0.847 | 15.66 |
| **guidance 2, temperature 1 (plain flow sample)** | **9.90** | 20.35 | 189.4 | 0.863 | **0.520** | 0.805 | 10.63 |
| narrow head, guidance 2, noise 0.6 (2026-11-27, before the head fixes) | 9.92 | 21.19 | 158.1 | 0.833 | 0.526 | 0.763 | 9.99 |
| Bifrost-1 + noise 0.66 (no training) | 11.37 | 20.41 | 206.9 | 0.885 | 0.438 | 0.826 | 12.32 |

- **Guidance** adds +23.6 IS, −2.5 sFID and +0.036 top-1 at the same recall (0.357 vs
  0.353), for +0.3 FID.
- **Plain sampling (temperature 1)** gives the lowest FID of any arm so far (9.90) at recall
  0.52. Against the narrow head at the same FID and recall (9.92 / R 0.526), IS is +31 and
  sFID −0.84: the head fixes improved the sampling regime itself, not only the mean.
- Together with temperature 0.25 the residual temperature is a single dial from FID 9.9 /
  IS 189 / R 0.52 to FID 14.2 / IS 257 / R 0.36, with one trained model.

### Results 2026-12-13: calibration run PASSES; no-codes ablation at 3 seeds

**Calibration (Qwen2.5-VL-3B, reduced recipe, test seed 0, FID vs `val_in100`)** — AdaRQ-Flow
sampling job 1510508, score 1510509; class accuracy still queued:

| arm (calibration, seed 0) | FID | sFID | IS | P | R | top-1 |
|---|---|---|---|---|---|---|
| Bifrost-1 | 29.00 | 62.88 | 64.9 | 0.816 | 0.186 | 0.817 |
| Bifrost-1 + guidance 2 + noise 0.33 | 27.76 | 59.98 | 65.7 | 0.820 | 0.209 | 0.827 |
| **AdaRQ-Flow (guidance 2, temperature 0.25)** | **25.12** | **57.32** | 64.3 | 0.808 | **0.262** | pending |

Pass criterion fixed in advance: better than both Bifrost-1 arms on FID (−2.64 vs the
strengthened arm), sFID (−2.66) and recall (+0.053), IS within 5% of the strengthened
baseline (−2.1%). **All four met: the reduced recipe reproduces the full-scale ordering**
(full scale, 3 seeds, vs the strengthened arm: FID −0.44, sFID −2.7, recall +0.025, IS −1%).
The reduced recipe is accepted for the other backbones. One seed; precision is 0.012 lower
than the strengthened arm (full scale: level).

**No-codes ablation, 3 seeds** (test, guidance 2, temperature 0.25; seeds 1–2 jobs
1510551/1510552, 1510553/1510555): seed 1 11.90 / 21.12 / 214.9 / R 0.401, seed 2 11.94 /
21.04 / 216.3 / R 0.403. Mean ± s.d.: **FID 11.96 ± 0.08, sFID 21.09 ± 0.04, IS 215.9 ± 0.9,
P 0.897, R 0.401 ± 0.002** (with codes: 14.22 ± 0.18 / 20.59 ± 0.11 / 256.9 ± 2.1 / 0.929 /
0.357). The seed-0 reading holds at 3 seeds: without codes −41 IS, +0.50 sFID (several s.d.),
better FID and recall; on the regression + noise line, not above it.

### Built 2026-12-13: InternVL2.5-1B port (cross-family backbone 2; code only, nothing queued)

**Generic bridge** (`levelb/generic_bridge.py`): Bifrost-1's branch re-implemented on a
standard Hugging Face decoder, following upstream exactly (read from upstream's modified
`modeling_qwen2_5_vl.py` / `modeling_bifrost.py` / `conversation.py`): per layer a trainable
copy of q/k/v/o projections, MLP and both RMSNorms, plus a copy of the final norm, all
initialised from the frozen twins; text positions use the frozen weights, the 64 image
positions the branch; joint attention with upstream's mask (causal text, image positions see
all text and each other); image inputs `mask_token·ar + z·(1−ar) + learnable_pos_emb` (zeros
at init); `Linear(d, d)` head; training loss MSE over all 64 positions (upstream computes it
over all positions, visible ones included). Prompt: the backbone's own chat template, user
turn "Generate an image of {class}", assistant turn opened, then its image-start token
(`<img>` for InternVL). `bifrost_build.build_model` / `make_conversation` dispatch on the
checkpoint type; Qwen2.5-VL keeps upstream's code. A guard refuses Qwen's 3-axis
positions on a generic backbone (wrong `--processor`).

**Latents** (`levelb/precompute_backbone.py`): InternVL2.5-1B's LM input for an image =
448-px view (bicubic, ImageNet normalisation, as InternVL's preprocessing) → InternViT →
pixel shuffle → `mlp1`: 16 × 16 tokens of width 896, averaged 2 × 2 to the recipe's 64 tokens.
Writes a self-contained data dir for the 100-class subset (`imagenet256_in100_internvl2_5_1b`:
crops, labels, text embeddings, latents, renumbered splits, `rows.npy`). Checkpoint revision
pinned (`9d423ea`), also for its remote code.

**Tests:** `test_generic_bridge.py` — branch starts as exact copies; the split computation
equals a literal re-implementation of upstream's masked mixing (all non-padding positions,
float32); masks and positions; upstream's loss; MAR decoding; `set_trainable`; LM loaded
from an InternVL-style checkpoint; both trainers and the sampler (both arms) end to end
through their command lines; the wrong-conversation guard. `test_precompute_backbone.py` —
2 × 2 pooling, data-dir renumbering and resume, and the real InternVL2.5-1B extractor on CPU
(64 × 896 tokens). Job scripts take `DATA` and `VLM` overrides;
`scripts/levelb/precompute_backbone.sbatch` builds the data dir.

**Run plan for this backbone (awaiting the user's OK), identical to the calibration recipe:**
data dir → ControlNet (2 epochs, shared) ‖ Bifrost-1 branch (4 epochs) ‖ AdaRQ tokenizer +
branch (4 epochs) → probe → head (10k steps) → 3 test runs (Bifrost-1, Bifrost-1 + guidance
2 + noise 0.33, AdaRQ-Flow g2 / temperature 0.25), seed 0, `REF=val_in100`, class accuracy.
Same pass criterion as the calibration. Smaller model than Qwen-3B, so the trainings should be
faster than the calibration's.

### Queued 2026-12-13 (user's OK): InternVL2.5-1B on the reduced recipe

Requests `2026-12-13-ivl1b-*` (16 jobs, H200 only): data dir
(`imagenet256_in100_internvl2_5_1b`) → ControlNet (`controlnet_in100_ivl1b`) ‖ Bifrost-1
branch (`branch_in100_ivl1b_bifrost`) ‖ AdaRQ tokenizer + branch (`adarq_tok_in100_ivl1b`,
`branch_in100_ivl1b_adarq`) → probe (`sem_probe_in100_ivl1b`) → head
(`adarq_in100_ivl1b_xflow`) → three test runs (`in100_ivl1b_bifrost`,
`in100_ivl1b_bifrost_g20_n033`, `in100_ivl1b_adarq_xf_g2_b025`, seed 0, `REF=val_in100`) with
class accuracy. Identical to the calibration recipe except the backbone; the flow head is
full width for this latent (896 × 4: width = latent width, as 2048 for Qwen). Pass criterion
as for the calibration.

### 2026-12-14: InternVL run — data dir done; branch jobs failed on a config flag (fixed, requeued)

Data dir (job 1510664, 45 min, 48.5 rows/s): `imagenet256_in100_internvl2_5_1b`, 128,135 rows,
latent width 896, 64 tokens. ControlNet (job 1510667) running normally (5,294 steps at 0.14
steps/s, ~10.5 h).

Both branch jobs (1510665, 1510666) failed at model construction: InternVL's stored
`llm_config` sets `_attn_implementation = flash_attention_2`, and `AutoModel.from_config`
refuses it without the `flash_attn` package. `BranchLM` computes attention itself and never
uses the LM's attention implementation, so the config key is now dropped and the LM built as
eager (`generic_bridge.load_lm`). My bug: the tiny test checkpoint lacked that key; it now
carries it. Verified on the real InternVL2.5-1B weights (CPU): the bridge builds (358.8 M
trainable branch + head, 493.8 M frozen) and a training forward runs. The pending downstream
jobs were cancelled (`ops/cancel/2026-12-14-ivl1b-cancel-dependents.json`) and the 13 jobs
requeued unchanged as `2026-12-14-ivl1b-*` (the tokenizer fitted by the failed AdaRQ job is
kept; the ControlNet requests are unaffected).

### Results 2026-12-14: no-codes ablation on 3 seeds; calibration class accuracy; ablation trainings

**No-codes ablation, 3 seeds** (`adarq_nc_g2_b025`, seeds 0–2, jobs 1510551–1510556,
1510559–1510560; test protocol, ADM reference):

| arm (mean ± sd over 3 seeds) | FID | sFID | IS | P | R | top-1 | FID vs val |
|---|---|---|---|---|---|---|---|
| AdaRQ-Flow (main) | 14.22 ± 0.18 | 20.59 ± 0.11 | 256.9 ± 2.1 | 0.929 | 0.357 | 0.882 | 16.55 |
| **no codes** | 11.96 ± 0.08 | 21.09 ± 0.04 | 215.9 ± 0.9 | 0.897 ± 0.003 | 0.401 ± 0.002 | 0.835 ± 0.001 | 13.33 ± 0.13 |

Per seed (FID / sFID / IS / R / top-1): 12.06 / 21.10 / 216.5 / 0.400 / 0.836; 11.90 / 21.12 /
214.9 / 0.401 / 0.835; 11.94 / 21.04 / 216.3 / 0.403 / 0.834. Seeds 1–2 confirm seed 0: without
codes the flow head lands at the low-IS, high-recall end (IS −41, top-1 −4.7 points, sFID
+0.5, FID −2.3, recall +0.044), the same trade the guidance/noise line makes; codes buy IS and
class accuracy and better sFID.

**Calibration (Qwen-3B, reduced recipe) class accuracy, AdaRQ arm** (job 1510510): top-1 0.803,
top-5 0.940. Bifrost-1 0.817, Bifrost-1 + guidance + noise 0.827. Class accuracy was not part
of the stated pass criterion (FID, sFID, recall better than both; IS within ~5%), which the
calibration still passes, but on this reduced recipe our arm is 1.4–2.4 points *below* both
Bifrost-1 arms on top-1 — unlike the full ImageNet-1k run (0.882 vs 0.886–0.895, within 1.3
points). Must be reported alongside the FID gain.

**Ablation trainings finished** (final held-out, 2,048 images, averaged weights, step 30,000):
- No semantic loss (`adarq_xflow_nosem`, job 1510557): flow 0.709 (full method 0.772 — the
  semantic term costs some flow loss, as expected), code CE 2.578 (unchanged).
- Clean-target at width 1,024 (`adarq_xflow_w1024`, job 1510558): flow 1.658, semantic term
  3.57 (full-width 0.772 / 3.32). The narrower clean-target head fits the residual far worse.

Test sampling: `adarq_xfns_g2_b025` (job 1510561) at 7,744 / 10,000 at 07:22; `adarq_xfw1024`
(job 1510562) pending behind it; their scores and class accuracy follow.

### Queued 2026-12-14 (user's OK): no-codes ablation at matched IS

Why: at the shared setting (guidance 2, temperature 0.25) the no-codes head has better FID
(11.96 vs 14.22) and recall but IS 41 lower, so the two arms sit at different points of the
fidelity–diversity trade-off. Its temperature barely moves IS (val 209.3 at 0 and 0.25), so the
only lever to match ours is guidance. Step 1, validation only (requests `2026-12-14-ncis-*`,
9 jobs, H200): no-codes head `adarq_nocodes`, greedy, random-class guidance **3 / 4 / 6**,
temperature 0.25, 2,000 class-balanced images, seed 100, scored against the held-out reference
with class accuracy (same protocol as `pilot_nc_g2_*`; ours at guidance 2 / temperature 0.25:
val IS 268.8, FID 27.36, sFID 104.89, R 0.703, top-1 0.887).

Step 2 (after reading step 1): pick the guidance weight whose validation IS is closest to
268.8 (interpolating is not allowed; if none is within ±10, report and decide before going
further), then one test run, seed 0, ADM and val scores, class accuracy. **Reading fixed in
advance:** at matched IS, the codes are vindicated if the no-codes arm is worse than ours
(14.22 / 20.59 / R 0.357) on FID or sFID by more than 0.2 or on recall by more than 0.01, and
not better on any of the three by more than those margins. If it is as good as ours on all
three, the "codes beat no codes" claim is dropped and the paper leans on class accuracy and the
semantic-term evidence only.

**2026-12-14 08:44 (cluster status):** only two of our jobs are running (ControlNet
`controlnet_in100_ivl1b`, job 1510667, step 1,525 / 5,294 at 0.139 it/s, loss ~0.48, no NaN;
and the width-1,024 ablation sampling, job 1510562). The requeued InternVL branch jobs have
not started: SLURM reports `Resources` / `Priority` although several H200 nodes are listed
idle, and estimates their start at about 01:34 / 05:36 on 2026-12-15. The no-semantic-loss
test sampling (job 1510561) finished; its scores are waiting on `Priority`. Nothing to fix on
our side; the bridge fix cannot be confirmed on the cluster until the branch jobs start.

### Decision 2026-12-14 (user): target ICML 2027, not IJCAI

ICML 2027: abstract 14 January, full paper 22 January (official call). IJCAI (early January)
is given up: the review periods overlap, so one paper cannot go to both. Gates before the
deadline: (1) the no-codes matched-IS run (`2026-12-14-ncis-*`, then one test run); (2)
InternVL2.5-1B on the reduced recipe, then further backbones one by one, each with the user's
OK; (3) the theory write-up (T1–T4).

### Queued 2026-12-14 (user's OK): our head at residual temperature 0.5 and 0.75 (validation)

Why: the main setting (greedy codes, temperature 0.25) is deliberately narrow, which is why
its FID (14.22) is above the no-codes arm's (11.96): precision higher (0.929 vs 0.897), recall
lower (0.357 vs 0.401). The same model at temperature 1 reaches FID 9.90 / recall 0.520 at IS
189.4 (test, seed 0), so the FID is a sampling choice. Two uses: (a) a like-for-like comparison
with the no-codes arm at *its* IS (the mirror of `2026-12-14-ncis-*`); (b) a candidate
"diversity" setting next to the 0.25 "quality" setting, and two more points of the FID–IS
curve.

Requests `2026-12-14-xft-*` (6 jobs, H200): `adarq_xflow`, greedy codes, random-class
guidance 2, temperature **0.5 / 0.75**, 2,000 class-balanced validation images, seed 100,
held-out reference, class accuracy (`pilot_xf_g2_b050`, `pilot_xf_g2_b075`). Existing
validation rows: temperature 0 / 0.25 / 1 → top-1 0.879 / 0.887 / 0.814, IS 270.2 / 268.8 /
190.2, FID 27.73 / 27.36 / 25.05; no codes at 0.25: 0.823 / 209.3 / 26.20.

**Rule fixed in advance** (validation only; the temperature-1 test row has been seen, so the
choice may not use test numbers): the diversity setting is the temperature in {0.5, 0.75, 1}
with the lowest validation FID among those whose validation IS is at least the no-codes arm's
(209.3). A test run at the chosen temperature needs the user's OK. Reading at matched IS:
codes give the better trade-off if our row is no worse than the no-codes row on FID, sFID
(margin 0.2) and recall (0.01) and better on at least one.

### 2026-12-14 (afternoon): InternVL branch jobs failed a second time (tokenizer, fixed, requeued); no-semantic-loss ablation row

**InternVL branch jobs 1510680 / 1510681 failed at 13:53 after 20 h in the queue.** The model
now builds (the FlashAttention fix holds), but `make_conversation` then failed:
`AutoTokenizer.from_pretrained("OpenGVLab/InternVL2_5-1B", trust_remote_code=False)` →
"requires you to execute the configuration file ... set trust_remote_code=True". Cause: the two
trainer job scripts run with `HF_HUB_OFFLINE=1`, and the cluster's cache holds only what the
data-dir job fetched (config, remote code, weights) — no tokenizer files. Without a cached
`tokenizer_config.json`, transformers falls back to the repo's `config.json`, which needs
remote code. My bug, the second on this run: my check on the real weights ran online with a
complete cache, so it never met the offline path. Reproduced locally with a cache stripped of
the tokenizer files (same error).

Fix: `generic_bridge._tokenizer_dir` fetches the tokenizer files explicitly (pinned revision)
and builds the tokenizer from that folder, never through the repo config; if the files are
missing it stops with "tokenizer_config.json not found" (no fallback). `train_branch.sbatch`
and `train_adarq.sbatch` go online when `VLM` is set (as the probe and sampler scripts already
do). Test: `test_tokenizer_is_loaded_from_its_own_files`. **This time both trainers were run
through their command lines on the real InternVL2.5-1B weights (CPU, tiny fixture data of
width 896, cache as on the cluster plus the fetched tokenizer, offline):** `train_branch` 4
steps (358.8 M trainable / 493.8 M frozen, held-out MSE 26.3 → 11.8) and `train_adarq` 4 steps
(359.9 M trainable; code CE 1.99 → 1.79) both finished. Not exercised on the real weights: the
probe and the sampler (they share the same loading functions; the sampler is covered on the
tiny checkpoint).

Dependents cancelled (`ops/cancel/2026-12-14b-ivl1b-cancel-dependents.json`); the same 13 jobs
requeued unchanged as `2026-12-14b-ivl1b-*`. ControlNet (job 1510667) unaffected, 9 h in.

**No-semantic-loss ablation, test seed 0** (`adarq_xfns_g2_b025`, sampling job 1510561, ADM
score 1510563; class accuracy and val score pending):

| head (seed 0, guidance 2, temperature 0.25) | FID | sFID | IS | P | R | top-1 |
|---|---|---|---|---|---|---|
| full method (with semantic loss) | 14.29 | 20.50 | 255.3 | 0.930 | 0.357 | 0.883 |
| **no semantic loss** | 13.92 | 20.30 | 253.8 | 0.930 | 0.357 | pending |

On these five metrics the semantic loss buys nothing: without it FID is 0.37 lower (about two
seed s.d.), sFID 0.20 lower, IS 1.5 lower (inside the seed s.d. of 2.1), precision and recall
identical. One seed; class accuracy, the metric the term was built for, is still pending. If
top-1 is also level, the semantic term should be dropped from the method (simpler, and no
probe to train) or reported as having no measurable effect.

Running at 14:39: no-codes validation pilots at guidance 3 (job 1510701) and 4 (1510702);
guidance 6 and our temperature 0.5 / 0.75 pilots pending. Width-1,024 test sampling finished
(job 1510562), scores pending.

### Results 2026-12-14 (evening): width-1,024 ablation row; no-semantic-loss val score

Test, seed 0, greedy codes, guidance 2, temperature 0.25, ADM reference (width-1,024 sampling
job 1510562, score 1510565; no-semantic-loss val score 1510564). Class accuracy of both rows
and the width-1,024 val score are still waiting on SLURM priority.

| head (seed 0) | FID | sFID | IS | P | R | top-1 | FID vs val |
|---|---|---|---|---|---|---|---|
| full method (2048 × 4, clean-target, semantic loss) | 14.29 | 20.50 | 255.3 | 0.930 | 0.357 | 0.883 | 16.65 |
| no semantic loss (2048 × 4, clean-target) | 13.92 | 20.30 | 253.8 | 0.930 | 0.357 | pending | 16.11 |
| **width 1,024** (1024 × 4, clean-target, semantic loss) | 12.55 | 20.00 | 234.8 | 0.910 | 0.389 | pending | pending |
| narrow velocity head (1024 × 3, 2026-12-03, temperature 0) | 12.17 | 19.64 | 209.8 | — | — | — | — |

- Width 1,024 vs full width: IS −20.5, precision −0.020; FID −1.74, sFID −0.50, recall +0.032.
  A move toward the diverse end, not a uniform loss. Against the no-training line through the
  two Bifrost-1 baselines, at FID 12.55 the line gives IS 225.9 / sFID 21.46 / R 0.400; the
  narrow clean-target head is above it on IS (+8.9) and sFID (−1.46) and 0.011 below on
  recall. So the full width mainly buys IS / precision (fidelity); it is not what puts the
  method above the line.
- Clean-target vs velocity at width 1,024 (different depth and temperature, so indicative
  only): similar FID (12.55 vs 12.17) with IS +25.
- Its held-out flow loss was much worse (1.658 vs 0.772) while its images are not uniformly
  worse: held-out flow loss does not rank heads by image quality.
- One seed for both ablation rows.

Cluster 18:24: ControlNet part 1 for InternVL finished (job 1510667, 16:11); part 2 and the
requeued branch jobs (1510759, 1510760) pending on priority. No-codes validation sampling at
guidance 3 / 4 / 6 finished (15:36–16:52), scores pending; our temperature-0.5 pilot running.

### Results 2026-12-15 (night): validation pilots, ablation class accuracy, InternVL trainings

**1. No-codes head cannot be pushed to our IS by guidance** (validation, 2,000 class-balanced,
seed 100, temperature 0.25; requests `2026-12-14-ncis-*`, jobs 1510701–1510709):

| no-codes head, guidance | top-1 | IS | P | R | FID | sFID |
|---|---|---|---|---|---|---|
| 2 (earlier) | 0.823 | 209.3 | 0.893 | 0.696 | 26.20 | 105.55 |
| 3 | 0.838 | 216.1 | 0.889 | 0.707 | 25.40 | 104.64 |
| 4 | 0.815 | 200.1 | 0.875 | 0.709 | 25.15 | 104.43 |
| 6 | 0.772 | 184.4 | 0.845 | 0.721 | 25.18 | 106.59 |
| ours, guidance 2, temperature 0.25 | 0.887 | 268.8 | 0.931 | 0.703 | 27.36 | 104.89 |

IS peaks at guidance 3 (216.1) and then *falls*; top-1 and precision fall with it. No weight is
within ±10 of our 268.8 (the closest is 52.7 away), so by the rule fixed in advance there is no
matched-IS test run to make. The finding itself: without codes the head has a fidelity ceiling
(val IS ≤ 216, top-1 ≤ 0.838) that guidance does not lift; with codes we sit at 268.8 / 0.887.
The comparison at matched IS can only be made from our side (lower our IS by temperature).

**2. Our head at residual temperature 0.5 / 0.75** (validation, same protocol; `adarq_xflow`,
greedy codes, guidance 2; requests `2026-12-14-xft-*`, jobs 1510751–1510756):

| ours, temperature | top-1 | IS | P | R | FID | sFID |
|---|---|---|---|---|---|---|
| 0 | 0.879 | 270.2 | 0.934 | 0.705 | 27.73 | 104.59 |
| 0.25 (main) | 0.887 | 268.8 | 0.931 | 0.703 | 27.36 | 104.89 |
| **0.5** | 0.871 | 243.6 | 0.922 | 0.701 | 26.80 | 105.65 |
| **0.75** | 0.842 | 228.9 | 0.900 | 0.713 | 25.30 | 106.63 |
| 1 | 0.814 | 190.2 | 0.853 | 0.710 | 25.05 | 109.42 |

Rule fixed in advance (lowest val FID among {0.5, 0.75, 1} with val IS ≥ 209.3): **temperature
0.75** is the diversity setting (1 is excluded, IS 190.2). At validation, ours at 0.75 against
the no-codes head at its best guidance (3): IS +12.8, top-1 +0.004, precision +0.011, FID
−0.10, recall +0.006, sFID +1.99 (worse). Against no-codes at guidance 2: IS +19.6, top-1
+0.019, FID −0.90, recall +0.017, sFID +1.08 (worse). So on validation our row is at least as
good on FID and recall at higher IS, but worse on sFID: not a clean sweep, and 2,000-image
validation scores are noisy. The test run at 0.75 decides (needs the user's OK).

**3. Ablation class accuracy (test, seed 0)** (jobs 1510567, 1510568, val score 1510566):

| head (seed 0, guidance 2, temperature 0.25) | FID | sFID | IS | P | R | top-1 | FID vs val |
|---|---|---|---|---|---|---|---|
| full method (with semantic loss) | 14.29 | 20.50 | 255.3 | 0.930 | 0.357 | 0.883 | 16.65 |
| no semantic loss | 13.92 | 20.30 | 253.8 | 0.930 | 0.357 | 0.880 | 16.11 |
| width 1,024 | 12.55 | 20.00 | 234.8 | 0.910 | 0.389 | 0.864 | 14.27 |

No semantic loss: top-1 0.880 vs 0.883 (−0.003, inside the 0.005 margin set on 2026-12-14);
every other metric level or slightly better. **With the full-width clean-target head the
semantic loss has no measurable effect** (one seed). Width 1,024: top-1 −0.019, consistent
with its lower IS.

**4. InternVL2.5-1B (reduced recipe): the tokenizer fix holds; trainings finished.**
- ControlNet part 2 done (job 1510668; `controlnet_in100_ivl1b`, 5,294 steps).
- Bifrost-1 branch (job 1510760): 358.8 M trainable / 493.8 M frozen, 3,968 steps at 2.1
  steps/s, final held-out MSE 0.1257, no NaN.
- AdaRQ branch (job 1510759): 383.1 M trainable (heads 25.1 M), 3,968 steps at 0.85 steps/s,
  final held-out flow 0.976, code CE 2.535.
- Probe (job 1510761): top-1 0.905 on true held-out latents; codes alone 0.859, codes + flow
  0.926–0.931; balanced semantic weight 0.866 (× 4 = 3.463).
- Head (job 1510766, with the semantic loss as queued) running since 02:52; test sampling:
  Bifrost-1 done (job 1510762), Bifrost-1 + guidance + noise at 8,256 / 10,000 (job 1510763).

### Results 2026-12-15: InternVL2.5-1B on the reduced recipe — FAILS the pass criterion

Test, seed 0, 10,000 images over the 100 classes, FID against `val_in100` (requests
`2026-12-14b-ivl1b-*`; head job 1510766: 10,000 steps, held-out flow 1.045 → 1.005, semantic
term 1.029 → 0.989; sampling jobs 1510762 / 1510763 / 1510769):

| arm (InternVL2.5-1B, seed 0) | FID | sFID | IS | P | R | top-1 |
|---|---|---|---|---|---|---|
| Bifrost-1 | 29.72 | 67.61 | 65.2 | 0.856 | 0.166 | 0.816 |
| Bifrost-1 + guidance 2 + noise 0.33 | **23.20** | **56.37** | 65.6 | 0.833 | **0.279** | 0.806 |
| AdaRQ-Flow (guidance 2, temperature 0.25) | 25.74 | 56.45 | 64.6 | 0.838 | 0.225 | **0.829** |
| *Qwen-3B calibration, same three arms* | *29.00 / 27.76 / 25.12* | *62.88 / 59.98 / 57.32* | *64.9 / 65.7 / 64.3* | | *0.186 / 0.209 / 0.262* | *0.817 / 0.827 / 0.803* |

Against plain Bifrost-1 ours is better on FID (−3.98), sFID (−11.2), recall (+0.059) and
top-1 (+0.013). **Against the strengthened arm the criterion fixed in advance is not met:**
FID +2.53 (worse), recall −0.054 (worse), sFID level (+0.08), IS −1.5%, top-1 +0.022 (better).
The cross-family claim "ours beats both Bifrost-1 arms" does not hold on this backbone as run.

**What differs from Qwen (measured, not yet tested as an explanation).** The baseline's token
noise is an absolute standard deviation (0.33, tuned on Qwen latents). InternVL's latents are
about four times smaller: Bifrost-1 held-out MSE 0.126 (error RMS 0.355; tokenizer residual
RMS 0.350) against 1.864 (RMS 1.365) for the Qwen calibration. So noise 0.33 is 24% of the
regression error on Qwen but 93% on InternVL — in relative terms about four times the Qwen
dose, comparable to noise ~1.3 on Qwen, far out on the diverse end (noise 0.66 on Qwen full
scale already gave FID 11.37 / recall 0.438). That fits the size of its effect here (FID −6.5,
recall +0.113 from the plain arm; on the Qwen calibration −1.2 and +0.023) and its lower top-1.
Our temperature (0.25) is relative to the flow's own noise, so it kept its conservative
operating point. The two arms are therefore at very different operating points on this
backbone — but that is a post-hoc reading. It does not change the result above; it says what
to measure next (needs the user's OK): the baseline at the scale-matched dose (0.33 × 0.355 /
1.365 ≈ 0.086), and ours at the diversity setting (temperature 0.75, chosen on Qwen
validation), so both arms are compared at both ends.

### Queued 2026-12-15 (user's OK): InternVL2.5-1B at matched settings

Decision (user): for the cross-family study the two arms are compared at **matched settings**,
not at the settings fixed on Qwen — a fixed absolute noise does not transfer between latent
spaces of different scale.

Protocol, fixed before these runs and to be applied to every backbone:
1. The baseline's token noise is stated relative to the Bifrost-1 branch's held-out regression
   error RMS. The Qwen dose (0.33 on RMS 1.365) is 24%; on InternVL (RMS 0.355) that is ≈ 0.09.
2. Each arm is run at a short series of settings on test (seed 0, 10,000 images, `val_in100`
   reference, class accuracy) and every row is reported. Fidelity axis: top-1 (IS barely moves
   on 100 classes).
3. **Reading:** ours passes on a backbone if, at each baseline point, our curve (linear
   interpolation in top-1 between our neighbouring measured points; no extrapolation) has
   lower FID and lower sFID at the same top-1. A baseline point outside the top-1 range of our
   measured points is reported as "not covered", not as a win.

Requests `2026-12-15-ivlm-*` (12 jobs, H200, ~17 GPU-hours): Bifrost-1 + guidance 2 + noise
**0.09** and **0.17** (`in100_ivl1b_bifrost_g20_n009`, `_n017`); AdaRQ-Flow, guidance 2,
temperature **0.5** and **0.75** (`in100_ivl1b_adarq_xf_g2_b050`, `_b075`; existing head
`adarq_in100_ivl1b_xflow`, trained with the semantic loss). Existing points: baseline noise 0
without guidance (29.72 / 67.61 / top-1 0.816) and noise 0.33 (23.20 / 56.37 / 0.806); ours at
0.25 (25.74 / 56.45 / 0.829). Note the plain baseline row has no guidance, so the baseline
curve proper is the three guided points (0.09, 0.17, 0.33).

### Results 2026-12-15 (evening): InternVL2.5-1B at matched settings

Test, seed 0, 10,000 images, `val_in100` (requests `2026-12-15-ivlm-*`, jobs 1510854–1510865).
All guided rows use random-class guidance 2.

| arm (InternVL2.5-1B, seed 0) | setting | top-1 | FID | sFID | IS | P | R |
|---|---|---|---|---|---|---|---|
| Bifrost-1 (no guidance) | — | 0.816 | 29.72 | 67.61 | 65.2 | 0.856 | 0.166 |
| Bifrost-1 + guidance | noise 0.09 (scale-matched) | 0.834 | 27.66 | 62.56 | 66.4 | 0.856 | 0.210 |
| Bifrost-1 + guidance | noise 0.17 | 0.831 | 26.54 | 60.62 | 66.2 | 0.856 | 0.217 |
| Bifrost-1 + guidance | noise 0.33 | 0.806 | 23.20 | 56.37 | 65.6 | 0.833 | 0.279 |
| AdaRQ-Flow | temperature 0.25 | 0.829 | 25.74 | 56.45 | 64.6 | 0.838 | 0.225 |
| AdaRQ-Flow | temperature 0.5 | 0.822 | 24.79 | 55.49 | 65.2 | 0.843 | 0.243 |
| AdaRQ-Flow | temperature 0.75 | 0.811 | 23.39 | 54.43 | 64.2 | 0.834 | 0.282 |

**By the rule fixed in advance: no verdict.** Our measured top-1 range is 0.811–0.829; all three
guided baseline points (0.834, 0.831, 0.806) fall just outside it (by 0.005, 0.002, 0.004), so
each is "not covered". The rule was badly specified by me (it needed our curve to bracket the
baseline's fidelity range, and I did not queue enough points to guarantee that).

Nearest-point comparison (descriptive, not the pre-registered reading):
- High-fidelity end — baseline noise 0.17 vs ours at 0.25, top-1 level (0.831 vs 0.829): ours
  FID −0.80, sFID −4.17, recall +0.008; precision −0.018, IS −1.6. Against the scale-matched
  noise 0.09 (top-1 +0.005 for the baseline): ours FID −1.92, sFID −6.11, recall +0.015.
- Diverse end — baseline noise 0.33 vs ours at 0.75 (top-1 0.806 vs 0.811): FID +0.19 (ours
  slightly worse), sFID −1.94, recall +0.003, precision level, IS −1.3.
- The baseline's best top-1 (0.834) is 0.005 above ours (0.829); its IS is 1–2 higher and its
  precision 0.018 higher at the high-fidelity end.

Summary: on InternVL ours is clearly better on sFID at every matched point (−1.9 to −6.1), better
on FID at the high-fidelity end (−0.8 to −1.9) and level on FID at the diverse end (+0.19, one
seed); the baseline keeps a small edge in IS and precision. The earlier "fail" came from
comparing ours at its high-fidelity setting with the baseline at its diverse setting. One seed
per row; no error bars on this recipe yet. To get a verdict under the rule, our curve needs a
point below top-1 0.806 (temperature 1.0).

### Queued 2026-12-16 (user's OK): InternVL2.5-1B, ours at temperature 1.0

Requests `2026-12-16-ivlm-*` (3 jobs, H200): AdaRQ-Flow, guidance 2, temperature 1.0, test seed
0 (`in100_ivl1b_adarq_xf_g2_b100`). Purpose: extend our curve below top-1 0.806 so the
baseline's noise-0.33 point (23.20 / 56.37 / R 0.279) is covered by the pre-registered reading
(interpolation between our 0.75 and 1.0 points). The baseline's two high-fidelity points (top-1
0.834, 0.831) stay above our ceiling (0.829) and remain "not covered".

### Decision 2026-12-16 (user): the semantic loss is dropped from the method; runs queued

Evidence (test, seed 0, full scale): without the semantic loss FID 13.92 / sFID 20.30 / IS 253.8
/ P 0.930 / R 0.357 / top-1 0.880, against 14.29 / 20.50 / 255.3 / 0.930 / 0.357 / 0.883 with
it — no measurable effect. **The method is now: adaptive residual codes + full-width
clean-target flow residual, trained with code CE + flow loss only** (no probe, no class labels
beyond the prompt). The semantic-loss head becomes an ablation row. The no-codes ablation was
trained with the semantic term; that is stated where it is reported.

Requests `2026-12-16-ns-*` (32 jobs, H200, ~56 GPU-hours), all on the test protocol:

Full scale (Qwen2.5-VL-3B, ImageNet-1k; head `adarq_xflow_nosem`), ADM + val scores, class
accuracy:
- `adarq_xfns_g2_b025`, **seeds 1 and 2** → the 3-seed main-table row of the final method.
- `adarq_xfns_g2_b075`, seed 0 → the diversity setting (temperature 0.75, chosen on validation
  2026-12-15 with the semantic-loss head; applied unchanged to the final head).
- `bifrost_g20_n066`, seed 0 → the guided baseline's diverse point (the existing noise-0.66 row
  has no guidance), so both arms have guided points at both ends.

Reduced recipe, Qwen2.5-VL-3B (same matched layout as InternVL; `val_in100`, class accuracy):
- head `adarq_in100_xflow_nosem`: as `adarq_in100_xflow` (10,000 steps, EMA 0.9997) without the
  semantic term.
- ours at temperature 0.25 / 0.5 / 0.75 (`in100_adarq_xfns_g2_b025/_b050/_b075`).
- baseline + guidance 2 at noise 0.66 / 1.27 (`in100_bifrost_g20_n066/_n127`): with the existing
  0.33 these are 24% / 48% / 93% of the regression error RMS (1.365), the same relative doses
  as InternVL's 0.09 / 0.17 / 0.33.

Reading: the rule of 2026-12-15 (at each guided baseline point, our curve interpolated in top-1
must have lower FID and sFID; points outside our top-1 range are "not covered").

Still to redo for consistency (not queued): the InternVL rows with a no-semantic-loss head.

### Built 2026-12-16: SmolVLM-500M port (cross-family backbone 3; code only, nothing queued)

Backbone: `HuggingFaceTB/SmolVLM-500M-Instruct` (Idefics3 layout: SigLIP-B/16 at 512 px +
SmolLM2-360M, a Llama-style LM: 32 layers, width 960, 15 heads / 5 key-value heads), pinned at
revision 753c1752. Chosen over the 2.2 B SmolVLM because it gives the recipe's 8 × 8 = 64 image
tokens natively (512 / 16 = 32 patches per side, pixel shuffle 4); the 2.2 B model gives 9 × 9.
A different LM family from Qwen (our main backbone and InternVL2.5-1B's LM) and a different
vision encoder from both.

- `generic_bridge`: a VLM checkpoint's LM is now built from its sub-config and its own tensors
  through one table (`EMBEDDED_LM`: InternVL `llm_config` / `language_model.model.*`; Idefics3
  `text_config` / `model.text_model.*`). SmolVLM's image-start markup is
  `<fake_token_around_image><global-img>` (what its own processor writes before a single
  unsplit image). Prompt: `<|im_start|>User: Generate an image of {class}<end_of_utterance>\n`
  `Assistant:<fake_token_around_image><global-img>` + 64 image positions. A tokenizer without a
  chat template now stops the run.
- `precompute_backbone.Idefics3Latents`: the model's own image processor without tile splitting
  (one 512-px global view, Lanczos, mean / std 0.5) → vision tower → connector: 64 × 960, no
  pooling. Stops if a checkpoint does not give 8 × 8 tokens.
- Tests: `test_smolvlm_style_checkpoint` (tiny Idefics3 checkpoint: LM weights, markup, the
  Bifrost-1 trainer through its command line), `test_conversation_needs_a_chat_template`,
  `test_smolvlm_extractor_on_real_weights`.

Checked on the real weights (CPU):
- bridge: 315.6 M trainable (branch + head), 361.9 M frozen; grouped attention 15 / 5 heads.
- latents against the model's own pipeline: cosine 0.9999 with the features its LM receives
  for the global view of the same image (relative error 1.5%; the model's default path
  upsamples through 2048 px first, ours goes 256 → 512 directly).
- the full chain through the real command lines with a fresh cache, as on the cluster: the
  data-dir command (24 fixture crops, 64 × 960 latents), then `train_branch` (10 steps,
  held-out MSE 15.5 → 12.2) and `train_adarq` (10 steps) both finished. Not run on the real
  weights: the sampler (covered on tiny checkpoints; it uses the same loading functions).
- latent scale on those fixture images: RMS ≈ 4.2 (Qwen ≈ 2.1, InternVL ≈ 0.4–0.5), so the
  baseline's noise must again be set relative to its regression error.

**Run plan (awaiting the user's OK), reduced recipe, final method (no semantic loss), matched
settings from the start:** data dir → ControlNet (2 epochs) ‖ Bifrost-1 branch (4 epochs) ‖
AdaRQ tokenizer + branch (4 epochs) → head (960 × 4, clean-target, 10,000 steps) → test seed
0: Bifrost-1 plain; ours at temperature 0.25 / 0.5 / 0.75 / 1.0. Then, once the Bifrost-1
branch's held-out error is known: baseline + guidance 2 at 24% / 48% / 93% of that error RMS
(the relative doses used on Qwen and InternVL). About 45 GPU-hours.

### Queued 2026-12-16 (user's OK): SmolVLM-500M on the reduced recipe, stage 1

Requests `2026-12-16-smol-*` (21 jobs, H200): data dir (`imagenet256_in100_smolvlm_500m`) →
ControlNet (`controlnet_in100_smol`, 2 epochs, two parts) ‖ Bifrost-1 branch
(`branch_in100_smol_bifrost`, 4 epochs) ‖ AdaRQ tokenizer + branch (`adarq_tok_in100_smol`,
`branch_in100_smol_adarq`, 4 epochs) → head without the semantic loss
(`adarq_in100_smol_xflow_nosem`, 960 × 4, clean-target, 10,000 steps, EMA 0.9997) → test seed
0 (`val_in100`, class accuracy): Bifrost-1 plain (`in100_smol_bifrost`) and ours at guidance 2,
temperature 0.25 / 0.5 / 0.75 / 1.0 (`in100_smol_adarq_xfns_g2_b025/_b050/_b075/_b100`).

Stage 2 (not queued; needs the Bifrost-1 branch's held-out MSE and the user's OK): baseline +
guidance 2 at noise = 24% / 48% / 93% of its regression error RMS. Reading: the matched-setting
rule of 2026-12-15.

**2026-12-16 22:08 (cluster):** no new scores. Sampling done for `in100_ivl1b_adarq_xf_g2_b100`
(15:05), `adarq_xfns_g2_b025` seeds 1–2, `adarq_xfns_g2_b075`, `bifrost_g20_n066`; their five
scoring jobs have been pending on `Priority` for up to 7 h while newer sampling jobs started
first (e.g. sample 1510966 at 21:43 ahead of score 1510959, submitted earlier). Only vhpc13–15
ever run our jobs (three at a time). Unverified guess: the scoring script asks for 8 CPUs and
the sampler for 4, so a slot freed by a sampler may not fit a scoring job on a shared node. To
check on the cluster: `sprio -j 1510959,1510967` and `scontrol show node vhpc13 | grep -E
"CPUAlloc|CPUTot|AllocMem|RealMemory"`. SmolVLM data job (1511102, also 8 CPUs) pending.

### Results 2026-12-17: final method at 3 seeds; guided baseline at more noise; InternVL verdict

**1. Full scale (Qwen2.5-VL-3B, ImageNet-1k, test), final method = no semantic loss**
(`adarq_xfns_g2_b025`, seeds 0–2; jobs 1510962/1510963, scores 1510971–1510974; class accuracy
of seeds 1–2 pending):

| arm | seeds | FID | sFID | IS | P | R | top-1 | FID vs val |
|---|---|---|---|---|---|---|---|---|
| Bifrost-1 | 3 | 16.98 ± 0.09 | 28.30 | 266.5 | 0.938 | 0.246 | 0.895 | — |
| Bifrost-1 + guidance 2 + noise 0.33 | 3 | 14.66 ± 0.11 | 23.27 ± 0.09 | 259.4 ± 1.7 | 0.927 | 0.332 | 0.886 ± 0.004 | 16.92 ± 0.07 |
| **AdaRQ-Flow (final), temperature 0.25** | 3 | **13.69 ± 0.26** | **20.40 ± 0.10** | 251.4 ± 2.4 | 0.926 ± 0.005 | **0.362 ± 0.006** | 0.880 (seed 0) | 15.83 ± 0.34 |
| AdaRQ-Flow with semantic loss (ablation) | 3 | 14.22 ± 0.18 | 20.59 ± 0.11 | 256.9 ± 2.1 | 0.929 | 0.357 | 0.882 | 16.55 |

Per seed (FID / sFID / IS / P / R): 13.92 / 20.30 / 253.8 / 0.930 / 0.357; 13.41 / 20.41 /
249.0 / 0.920 / 0.369; 13.75 / 20.49 / 251.5 / 0.928 / 0.360. Against the noise-0.33 baseline:
FID −0.97, sFID −2.87, recall +0.030, IS −8.0 (−3.1%), precision level.

**2. Full scale, the diverse end (test, seed 0; top-1 of both rows pending):**

| arm (seed 0) | FID | sFID | IS | P | R |
|---|---|---|---|---|---|
| Bifrost-1 + guidance 2 + noise 0.66 (`bifrost_g20_n066`) | 13.05 | 20.32 | 242.3 | 0.913 | 0.378 |
| AdaRQ-Flow, temperature 0.75 (`adarq_xfns_g2_b075`) | 10.83 | 18.92 | 213.7 | 0.899 | 0.458 |
| AdaRQ-Flow, temperature 0.25 (seed 0) | 13.92 | 20.30 | 253.8 | 0.930 | 0.357 |

**This weakens the headline.** With guidance, raising the baseline's noise from 0.33 to 0.66
moves it to FID 13.05 / sFID 20.32 — its sFID is now level with ours at 0.25 (20.30), not 2.9
worse. Interpolating our seed-0 curve linearly in IS between 0.25 and 0.75 to the baseline's IS
(242.3): FID 13.03 / sFID 19.91 / recall 0.386, against 13.05 / 20.32 / 0.378. So at matched IS
the two arms are level on FID, with a small sFID (−0.4) and recall (+0.008) edge for ours; the
interpolation spans a wide gap and is one seed. The 2.9 sFID gap in the main table is a
comparison with a baseline setting (noise 0.33) that was not the baseline's best trade-off.
The direct test is ours at temperature 0.5 on test (its validation IS was 243.6, the baseline's
point). The formal reading (in top-1) waits for the pending class accuracies.

**3. Reduced recipe, Qwen2.5-VL-3B (test, seed 0, `val_in100`); head
`adarq_in100_xflow_nosem` (job 1510961): held-out flow 0.868 → 0.788:**

| arm | setting | top-1 | FID | sFID | IS | P | R |
|---|---|---|---|---|---|---|---|
| Bifrost-1 (no guidance) | — | 0.817 | 29.00 | 62.88 | 64.9 | 0.816 | 0.186 |
| Bifrost-1 + guidance | noise 0.33 (24%) | 0.827 | 27.76 | 59.98 | 65.7 | 0.820 | 0.209 |
| Bifrost-1 + guidance | noise 0.66 (48%) | 0.818 | 26.52 | 57.45 | 64.9 | 0.817 | 0.231 |
| Bifrost-1 + guidance | noise 1.27 (93%) | pending | 24.37 | 54.33 | 64.9 | 0.804 | 0.280 |
| AdaRQ-Flow (final) | temperature 0.25 | pending | 25.37 | 58.24 | 65.4 | 0.815 | 0.252 |
| AdaRQ-Flow (final) | temperature 0.5 | pending | 24.05 | 55.93 | 65.3 | 0.813 | 0.282 |
| AdaRQ-Flow (final) | temperature 0.75 | pending | pending | pending | | | |

Nearest pairs by recall (top-1 pending, so not the formal reading): baseline 0.66 vs ours 0.25:
ours FID −1.15, recall +0.021, sFID +0.79 (worse); baseline 1.27 vs ours 0.5: ours FID −0.32,
recall level, sFID +1.60 (worse). On this recipe ours is ahead on FID and behind on sFID.

**4. InternVL2.5-1B, ours at temperature 1.0** (`in100_ivl1b_adarq_xf_g2_b100`, jobs
1510958–1510960): top-1 0.796 / FID 21.99 / sFID 53.36 / IS 64.1 / P 0.818 / R 0.309.
Pre-registered reading at the baseline's noise-0.33 point (top-1 0.806: 23.20 / 56.37 / R
0.279), our curve interpolated between 0.75 and 1.0: FID 22.97, sFID 54.11, recall 0.290 —
**lower FID (−0.23) and lower sFID (−2.26): pass at the one covered point**; the FID margin is
small and one seed. The baseline's two high-fidelity points stay above our top-1 ceiling.

**5. SmolVLM-500M:** data dir done (job 1511102: 128,135 rows, width 960, 34.9 rows/s); AdaRQ
tokenizer + branch started 08:49 (job 1511103); Bifrost-1 branch and ControlNet pending.

**Where this leaves the claim.** Against a guided, noise-swept Bifrost-1 the gains are smaller
than the main table suggests: FID better or level everywhere measured (−0.2 to −1.9; level at
full scale at matched IS), sFID clearly better on InternVL (−1.9 to −6.1), marginally better
at full scale at matched IS (−0.4, interpolated), and worse on the reduced Qwen recipe (+0.8 to
+1.6). All matched comparisons are one seed.

### Queued 2026-12-17 (user's OK): full scale, ours at temperature 0.5

Requests `2026-12-17-ns-*` (4 jobs, H200): `adarq_xfns_g2_b050`, seed 0, test protocol (ADM and
val scores, class accuracy). Purpose: a measured point of our curve at the guided baseline's
operating point (Bifrost-1 + guidance 2 + noise 0.66: FID 13.05 / sFID 20.32 / IS 242.3 / R
0.378; ours at 0.5 had validation IS 243.6), replacing the wide interpolation between 0.25 and
0.75. **Reading fixed now:** compared with that baseline row at whichever of IS / top-1 turn out
matched (|ΔIS| ≤ 5 and |Δtop-1| ≤ 0.005, else interpolate between our neighbouring measured
points): ours is "better" on a metric only if the difference exceeds the full-scale seed s.d.
(FID 0.26, sFID 0.10, recall 0.006); otherwise the arms are reported as level on that metric.

### Results 2026-12-17 (afternoon): class accuracies; reduced Qwen curve complete; SmolVLM trained

**1. Full scale, final method, class accuracy** (jobs 1510984–1510987): seeds 0 / 1 / 2 top-1
0.880 / 0.871 / 0.874 → **0.875 ± 0.005** (baseline + guidance + noise 0.33: 0.886 ± 0.004;
plain Bifrost-1 0.895). Ours at temperature 0.75 (seed 0): top-1 0.838, FID vs val 12.23.
Baseline + guidance 2 + noise 0.66 (seed 0): top-1 0.869, FID vs val 14.90.

Matched in top-1 at the baseline's noise-0.66 point (0.869; 13.05 / 20.32 / R 0.378), our
seed-0 curve interpolated between 0.25 (0.880) and 0.75 (0.838): FID 13.09 / sFID 19.93 / R
0.384 — FID level (+0.04), sFID −0.39, recall +0.006 (the same picture as matching in IS). The
measured point at temperature 0.5 is sampling (job 1511154).

**2. Reduced recipe, Qwen2.5-VL-3B (test, seed 0, `val_in100`), complete:**

| arm | setting | top-1 | FID | sFID | IS | P | R |
|---|---|---|---|---|---|---|---|
| Bifrost-1 (no guidance) | — | 0.817 | 29.00 | 62.88 | 64.9 | 0.816 | 0.186 |
| Bifrost-1 + guidance | noise 0.33 (24%) | 0.827 | 27.76 | 59.98 | 65.7 | 0.820 | 0.209 |
| Bifrost-1 + guidance | noise 0.66 (48%) | 0.818 | 26.52 | 57.45 | 64.9 | 0.817 | 0.231 |
| Bifrost-1 + guidance | noise 1.27 (93%) | 0.790 | 24.37 | 54.33 | 64.9 | 0.804 | 0.280 |
| AdaRQ-Flow (final) | temperature 0.25 | 0.817 | 25.37 | 58.24 | 65.4 | 0.815 | 0.252 |
| AdaRQ-Flow (final) | temperature 0.5 | 0.809 | 24.05 | 55.93 | 65.3 | 0.813 | 0.282 |
| AdaRQ-Flow (final) | temperature 0.75 | 0.792 | 22.50 | 53.83 | 64.2 | 0.802 | 0.307 |

Rule of 2026-12-15: our top-1 range is 0.792–0.817; the baseline points sit at 0.827 (above),
0.818 (0.001 above) and 0.790 (0.002 below) — formally none is covered. The two near-misses are
level in top-1 with our end points, so the nearest-pair comparison is direct:
- baseline noise 0.66 (0.818) vs ours 0.25 (0.817): FID −1.15, recall +0.021, sFID +0.79 (worse);
- baseline noise 1.27 (0.790) vs ours 0.75 (0.792): FID −1.87, sFID −0.50, recall +0.027.
The baseline's best top-1 (0.827) is 0.010 above ours.

**3. SmolVLM-500M trainings: all finished on the first attempt, no NaN.**
- Bifrost-1 branch (job 1511104): 315.6 M trainable / 361.9 M frozen, 3,968 steps; held-out
  MSE 6.811 → regression error RMS 2.610.
- AdaRQ tokenizer + branch (job 1511103): residual RMS 2.237; 340.5 M trainable (heads 25.8 M);
  held-out flow 1.173, code CE 2.864.
- Head without the semantic loss (job 1511107, 960 × 4, 10,000 steps): held-out flow 1.181 →
  1.125.
- ControlNet part 1 (job 1511105) at step 2,475 / 5,294 (0.141 steps/s).

**Stage 2 for SmolVLM (proposed, needs the user's OK):** baseline + guidance 2 at 24% / 48% /
93% of RMS 2.610 → token noise **0.63 / 1.26 / 2.43**, seed 0, `val_in100`, class accuracy.

### Queued 2026-12-17 (user's OK): SmolVLM-500M, stage 2 (guided baseline)

Requests `2026-12-17-smol-*` (9 jobs, H200, ~12 GPU-hours): Bifrost-1 + guidance 2 at token
noise 0.63 / 1.26 / 2.43 = 24% / 48% / 93% of its held-out regression error RMS (2.610), test
seed 0, `val_in100`, class accuracy (`in100_smol_bifrost_g20_n063/_n126/_n243`). Same relative
doses as Qwen (0.33 / 0.66 / 1.27) and InternVL (0.09 / 0.17 / 0.33). Reading: the
matched-setting rule of 2026-12-15, against ours at temperature 0.25 / 0.5 / 0.75 / 1.0.

### Results 2026-12-18: full scale, ours at temperature 0.5 (measured matched point)

`adarq_xfns_g2_b050`, seed 0, test (sampling job 1511154, scores 1511155 / 1511156; class
accuracy 1511157 pending):

| arm (full scale, seed 0) | FID | sFID | IS | P | R | top-1 | FID vs val |
|---|---|---|---|---|---|---|---|
| Bifrost-1 + guidance 2 + noise 0.66 | 13.05 | 20.32 | 242.3 | 0.913 | 0.378 | 0.869 | 14.90 |
| **AdaRQ-Flow (final), temperature 0.5** | **12.46** | **19.41** | 238.6 | 0.919 | **0.396** | pending | 14.37 |
| AdaRQ-Flow (final), temperature 0.25 | 13.92 | 20.30 | 253.8 | 0.930 | 0.357 | 0.880 | 16.11 |
| AdaRQ-Flow (final), temperature 0.75 | 10.83 | 18.92 | 213.7 | 0.899 | 0.458 | 0.838 | 12.23 |

Reading fixed on 2026-12-17: IS is matched (|ΔIS| = 3.7 ≤ 5); the top-1 half of the matching
condition is pending. At matched IS ours is better beyond the seed s.d. on FID (−0.59; s.d.
0.26), sFID (−0.91; s.d. 0.10) and recall (+0.018; s.d. 0.006); precision +0.006, IS −1.5%.
The linear interpolation of 2026-12-17 (FID 13.03 / sFID 19.91) understated our curve: it is
convex between 0.25 and 0.75. One seed on both rows. If the class accuracy comes out more than
0.005 away from 0.869, the comparison is redone by interpolating between our 0.25 and 0.5
points in top-1.

SmolVLM-500M: ControlNet finished (part 1 20:14, part 2 04:11); ours at temperature 0.25 and
0.5 sampling (jobs 1511108, 1511109); 0.75, 1.0, plain Bifrost-1 and the three guided-baseline
runs pending (SLURM estimates the next starts for 2026-12-19 03:00–06:00).

### Results 2026-12-19: full-scale matched point confirmed; SmolVLM-500M complete

**1. Full scale, ours at temperature 0.5: class accuracy** (job 1511157): top-1 0.866, baseline
+ guidance 2 + noise 0.66: 0.869 (|Δ| = 0.003 ≤ 0.005; |ΔIS| = 3.7 ≤ 5). **Matched on both
axes, so the reading of 2026-12-18 stands:** ours 12.46 / 19.41 / R 0.396 against 13.05 /
20.32 / 0.378 — better beyond the seed s.d. on FID (−0.59), sFID (−0.91) and recall (+0.018).
One seed on both rows.

**2. SmolVLM-500M, reduced recipe (test, seed 0, 10,000 images, `val_in100`)** — requests
`2026-12-16-smol-*` and `2026-12-17-smol-*`; all guided rows use random-class guidance 2; the
baseline's noise is 24% / 48% / 93% of its regression error RMS (2.610):

| arm | setting | top-1 | FID | sFID | IS | P | R |
|---|---|---|---|---|---|---|---|
| Bifrost-1 (no guidance) | — | 0.758 | 29.58 | 66.85 | 61.2 | 0.785 | 0.182 |
| Bifrost-1 + guidance | noise 0.63 | 0.800 | 27.09 | 63.21 | 63.8 | 0.814 | 0.193 |
| Bifrost-1 + guidance | noise 1.26 | 0.784 | 25.56 | 60.31 | 64.7 | 0.815 | 0.237 |
| Bifrost-1 + guidance | noise 2.43 | 0.747 | 22.48 | 55.71 | 62.0 | 0.793 | 0.324 |
| AdaRQ-Flow (final) | temperature 0.25 | 0.808 | 25.16 | 59.05 | 65.2 | 0.830 | 0.230 |
| AdaRQ-Flow (final) | temperature 0.5 | 0.808 | 24.30 | 57.88 | 65.5 | 0.830 | 0.238 |
| AdaRQ-Flow (final) | temperature 0.75 | 0.802 | 23.46 | 56.17 | 65.2 | 0.822 | 0.259 |
| AdaRQ-Flow (final) | temperature 1.0 | 0.785 | 22.13 | 54.82 | 64.5 | 0.819 | 0.300 |

Rule of 2026-12-15 (our top-1 range 0.785–0.808):
- baseline noise 0.63 (top-1 0.800): **covered.** Our curve interpolated between 0.75 and 1.0:
  FID 23.30 / sFID 56.01 / recall 0.264 against 27.09 / 63.21 / 0.193 → **pass** (FID −3.80,
  sFID −7.20, recall +0.071).
- baseline noise 1.26 (0.784): 0.001 below our range, formally not covered; against ours at
  1.0 (0.785): FID −3.43, sFID −5.49, recall +0.063.
- baseline noise 2.43 (0.747): not covered (far below our range). Against ours at 1.0: ours
  top-1 +0.038, FID −0.35, sFID −0.89, recall −0.024.
Our best top-1 (0.808) is above the baseline's best (0.800); our IS and precision are higher
at every point. All rows one seed.

**All queued jobs are finished.** Not queued: InternVL rows with a no-semantic-loss head; extra
seeds on the reduced recipe.

### Queued 2026-12-19 (user's OK): the runs needed for a consistent paper

Requests `2026-12-19-cons-*` (20 jobs, H200, ~32 GPU-hours), all test protocol, seed 0:
1. **InternVL2.5-1B with the final method:** head without the semantic loss
   (`adarq_in100_ivl1b_xflow_nosem`, 896 × 4, 10,000 steps, otherwise as
   `adarq_in100_ivl1b_xflow`), then ours at temperature 0.25 / 0.5 / 0.75 / 1.0
   (`in100_ivl1b_adarq_xfns_g2_b025/_b050/_b075/_b100`). These replace the semantic-loss rows
   of 2026-12-15/17 in the cross-family table; the old rows stay on record.
2. **Reduced-recipe Qwen-3B, ours at temperature 1.0** (`in100_adarq_xfns_g2_b100`): extends
   our curve below the baseline's noise-1.27 point (top-1 0.790), as on the other backbones.
3. **Full scale, Bifrost-1 + guidance 2 + noise 1.27** (`bifrost_g20_n127`; 93% of the
   regression error, the dose used on the reduced recipes): a baseline point near our
   temperature-0.75 row (10.83 / 18.92 / IS 213.7 / top-1 0.838).

After these, every table uses the final method, and both arms have guided points across the
same range on every backbone. Still one seed per row except the full-scale main rows.

### Queued 2026-12-19 (user's OK), held behind the consistency runs: seeds 1–2 of the matched full-scale rows

Requests `2026-12-19-seeds-*` (16 jobs, H200, ~24 GPU-hours of sampling): seeds 1 and 2 of
`adarq_xfns_g2_b050` (ours, temperature 0.5) and `bifrost_g20_n066` (baseline + guidance 2 +
noise 0.66), test protocol, ADM and val scores, class accuracy. **Not released now:** each
sampling job carries `after` = the six final jobs of `2026-12-19-cons-*` with `afterany`, so
SLURM holds it (reason `Dependency`) until every consistency job has ended. With seed 0 these
give mean ± s.d. for the matched comparison (seed 0: ours 12.46 / 19.41 / IS 238.6 / R 0.396 /
top-1 0.866; baseline 13.05 / 20.32 / 242.3 / 0.378 / 0.869).

**2026-12-20 08:00 UTC (status):** the consistency runs are partly done but nothing is scored
yet. InternVL head without the semantic loss (job 1511447): held-out flow 0.962 → 0.922 (with
the semantic loss it ended at 1.005). Sampling finished: full-scale `bifrost_g20_n127`
(01:21), `in100_adarq_xfns_g2_b100` (02:12), `in100_ivl1b_adarq_xfns_g2_b025` (01:21); InternVL
0.5 running, 0.75 / 1.0 and all scoring jobs pending on priority. **The queue runner's last
push was at 02:29 UTC** (hourly heartbeats missing since), so later results may exist on the
cluster without having been pushed; the jobs already submitted to SLURM are unaffected.

**2026-12-21 08:00 UTC (status):** the queue runner has pushed nothing since 2026-12-20 02:29
UTC (29.5 h). No result of the consistency runs or the held seeds has reached the repository;
the last known state is the 02:29 snapshot. The runner on the login node needs to be checked
and restarted (`scripts/ops/runner.sh` in tmux; its state file is outside the repository, so
nothing is resubmitted).

**2026-12-21 10:42 UTC: runner restarted by the user** (the login node had no tmux server left;
first push 10:42). State on return:
- `2026-12-19-cons-sample-in100_ivl1b_adarq_xfns_g2_b050-seed0` (job 1511451): **TIMEOUT**. Its
  log stops at 6,176 / 10,000 images with no error; at the usual rate that is ~03:15 UTC on
  2026-12-20, the hour the runner went silent — a stall during a cluster outage, then the 24 h
  limit. Its score (1511458) is `DependencyNeverSatisfied`; its class accuracy waits on that.
- No job of ours is running. Pending on `Priority`: InternVL 0.75 / 1.0 sampling and the
  scoring jobs of the three finished samples. Nodes: vhpc15 `down*`, vhpc14 `draining`,
  vhpc13 `allocated` (our jobs have only ever run on vhpc13–15).
- To do (needs the user's OK): cancel the two stuck jobs and resubmit the InternVL
  temperature-0.5 run under a new id.

**2026-12-21 (user's OK): InternVL temperature-0.5 run resubmitted.** The two jobs stuck behind
the timed-out sampling job are cancelled (`ops/cancel/2026-12-21-cons-cancel-ivl1b-b050.json`)
and the same run is requeued unchanged as `2026-12-21-cons-*` (sample → score → class
accuracy; the sampler does not resume, so it starts from image 0). Side effect: the seed jobs'
`afterany` hold on the cancelled class-accuracy job is released; they still wait for the other
five consistency rows.

### Results 2026-12-22 (partial; one H200 node in service): first consistency-run scores

Scored so far (test, seed 0; class accuracy of all three pending):

| row | FID | sFID | IS | P | R | top-1 |
|---|---|---|---|---|---|---|
| Full scale: Bifrost-1 + guidance 2 + noise 1.27 (`bifrost_g20_n127`) | 11.14 | 20.00 | 189.3 | 0.864 | 0.461 | pending |
| Full scale: ours, temperature 0.75 (2026-12-17) | 10.83 | 18.92 | 213.7 | 0.899 | 0.458 | 0.838 |
| Reduced Qwen-3B: ours, temperature 1.0 (`in100_adarq_xfns_g2_b100`) | 21.04 | 52.27 | 63.4 | 0.786 | 0.346 | pending |
| Reduced Qwen-3B: baseline + guidance, noise 1.27 (2026-12-17) | 24.37 | 54.33 | 64.9 | 0.804 | 0.280 | 0.790 |
| InternVL: ours (final, no semantic loss), temperature 0.25 | 26.27 | 57.11 | 66.2 | 0.852 | 0.225 | pending |
| InternVL: ours with semantic loss, temperature 0.25 (2026-12-15) | 25.74 | 56.45 | 64.6 | 0.838 | 0.225 | 0.829 |

- Full scale, diverse end: the baseline at noise 1.27 lands at IS 189.3, below our 0.75 row
  (213.7), so the two are not matched; as they stand, ours is ahead on FID (−0.31), sFID
  (−1.08), IS (+24.4) and precision (+0.035) with recall level (−0.003). The matched reading
  needs the baseline's class accuracy.
- The other two rows wait for class accuracy before the matched-setting rule is applied.

Cluster: vhpc14 `drained`, vhpc15 `down*`; one job at a time on vhpc13. Done since the restart:
InternVL sampling at 0.75 (21:31 UTC, 12-21) and 1.0 (02:35 UTC); the resubmitted 0.5 run is
sampling (job 1511594, 3.5 h in). Seeds still held.

**2026-12-22 17:09 UTC:** two more InternVL final-method scores (test, seed 0; class accuracy
pending for every InternVL final-method row):

| InternVL, ours (final) | FID | sFID | IS | P | R | with semantic loss (FID / sFID / R) |
|---|---|---|---|---|---|---|
| temperature 0.25 | 26.27 | 57.11 | 66.2 | 0.852 | 0.225 | 25.74 / 56.45 / 0.225 |
| temperature 0.5 | sampled (08:11 UTC), score pending | | | | | 24.79 / 55.49 / 0.243 |
| temperature 0.75 | 23.55 | 54.52 | 65.0 | 0.836 | 0.266 | 23.39 / 54.43 / 0.282 |
| temperature 1.0 | 21.93 | 53.31 | 64.6 | 0.831 | 0.295 | 21.99 / 53.36 / 0.309 |

No job of ours running at the snapshot (24 pending; vhpc13 shared, vhpc14 drained, vhpc15
down). Outstanding: InternVL 0.5 score, five class accuracies, the full-scale noise-1.27 val
score, then the 16 seed jobs.

### Results 2026-12-23: consistency runs scored (InternVL 0.5 class accuracy still pending)

**1. InternVL2.5-1B with the final method (no semantic loss)** — test, seed 0, `val_in100`;
head `adarq_in100_ivl1b_xflow_nosem`; these replace the semantic-loss rows in the paper's
cross-family table:

| arm | setting | top-1 | FID | sFID | IS | P | R |
|---|---|---|---|---|---|---|---|
| Bifrost-1 (no guidance) | — | 0.816 | 29.72 | 67.61 | 65.2 | 0.856 | 0.166 |
| Bifrost-1 + guidance | noise 0.09 | 0.834 | 27.66 | 62.56 | 66.4 | 0.856 | 0.210 |
| Bifrost-1 + guidance | noise 0.17 | 0.831 | 26.54 | 60.62 | 66.2 | 0.856 | 0.217 |
| Bifrost-1 + guidance | noise 0.33 | 0.806 | 23.20 | 56.37 | 65.6 | 0.833 | 0.279 |
| AdaRQ-Flow (final) | temperature 0.25 | 0.830 | 26.27 | 57.11 | 66.2 | 0.852 | 0.225 |
| AdaRQ-Flow (final) | temperature 0.5 | pending | 25.42 | 55.96 | 65.1 | 0.852 | 0.233 |
| AdaRQ-Flow (final) | temperature 0.75 | 0.819 | 23.55 | 54.52 | 65.0 | 0.836 | 0.266 |
| AdaRQ-Flow (final) | temperature 1.0 | 0.805 | 21.93 | 53.31 | 64.6 | 0.831 | 0.295 |

Rule of 2026-12-15 (our top-1 range 0.805–0.830):
- baseline noise 0.33 (0.806): **covered**; ours interpolated between 0.75 and 1.0: FID 22.07 /
  sFID 53.42 / recall 0.292 against 23.20 / 56.37 / 0.279 → **pass** (FID −1.13, sFID −2.95,
  recall +0.013). With the semantic-loss head this margin was FID −0.23, sFID −2.26.
- baseline noise 0.17 (0.8308): 0.0004 above our range, formally not covered; against ours at
  0.25 (0.8304): FID −0.27, sFID −3.51, recall +0.008.
- baseline noise 0.09 (0.834): not covered; against ours at 0.25 (top-1 −0.004): FID −1.39,
  sFID −5.45, recall +0.015.

**2. Reduced recipe, Qwen2.5-VL-3B, ours at temperature 1.0** (`in100_adarq_xfns_g2_b100`):
top-1 0.773 / FID 21.04 / sFID 52.27 / IS 63.4 / P 0.786 / R 0.346. Our top-1 range is now
0.773–0.817, so the baseline's noise-1.27 point (0.790: 24.37 / 54.33 / 0.280) is **covered**;
ours interpolated between 0.75 and 1.0: FID 22.39 / sFID 53.70 / recall 0.310 → **pass** (FID
−1.98, sFID −0.63, recall +0.030). Unchanged: noise 0.66 (0.818) is 0.001 above our range
(nearest pair: FID −1.15, recall +0.021, sFID +0.79 worse); noise 0.33 (0.827) not covered.

**3. Full scale, Bifrost-1 + guidance 2 + noise 1.27** (`bifrost_g20_n127`, seed 0): top-1
0.795 / FID 11.14 / sFID 20.00 / IS 189.3 / P 0.864 / R 0.461 / FID vs val 12.06. Full-scale
guided curves now (top-1 / FID / sFID / IS / R):

| baseline, noise | | ours (final), temperature | |
|---|---|---|---|
| 0.33 (3 seeds) | 0.886 / 14.66 / 23.27 / 259.4 / 0.332 | 0.25 (3 seeds) | 0.875 / 13.69 / 20.40 / 251.4 / 0.362 |
| 0.66 | 0.869 / 13.05 / 20.32 / 242.3 / 0.378 | 0.5 | 0.866 / 12.46 / 19.41 / 238.6 / 0.396 |
| 1.27 | 0.795 / 11.14 / 20.00 / 189.3 / 0.461 | 0.75 | 0.838 / 10.83 / 18.92 / 213.7 / 0.458 |

The noise-1.27 point (top-1 0.795) is below our measured range (0.838–0.880), so it is not
covered. As they stand, ours at 0.75 has top-1 +0.043, IS +24.4, FID −0.31, sFID −1.08 and
recall −0.003: ahead on fidelity with the distribution metrics level or better. The baseline's
noise-0.33 point (0.886) is above our best top-1.

**4. Seeds:** released by SLURM once the consistency rows ended; `adarq_xfns_g2_b050` seed 1 is
sampling (job 1511470, since 04:53 UTC); three more sampling runs follow, one at a time
(vhpc14 `drained`, vhpc15 `down*`).

**2026-12-23 15:09 UTC:** the login node was rebooted at 09:54 cluster time (`who -b`; the
runner's last tick at 09:50 already saw no SLURM), which is why the runner stopped; restarted
by the user, first push 15:09 UTC. `adarq_xfns_g2_b050` seed 1 finished sampling through the
maintenance (job 1511470). vhpc14 and vhpc15 are back in service. Pending on priority: the
other three seed sampling runs (SLURM estimates 23:43–00:27 UTC tonight), the seed-1 score and
the InternVL temperature-0.5 class accuracy.

### Built 2026-12-23: decoding-steps option (`--mar-steps`), and a small code check queued (user's OK)

Bifrost-1's paper has a decoding-steps study (its Sec. 5.4); our sampler always used one MLLM
step per token (64), as upstream's released script does (`num_iter = num_visual_gen_tokens`).
- `levelb/sample.py`: `--mar-steps K` (job scripts: `MAR_STEPS`) for both arms and the anchor
  loop — MAR's `num_iter`: K steps on the same cosine schedule, several tokens revealed per
  step, each from the same context. The guidance pair is split by halves (for one token per
  step this is upstream's `[:bsz]` / `[bsz:]`). The per-batch check now requires every token
  to be revealed exactly once in K steps on one schedule (and exactly 1 per step when K = 64).
  The metadata records the schedule and wall-clock seconds per image for the bridge and for
  the renderer (batches after the first).
- Default behaviour unchanged: old and new code give bit-identical tokens at 64 steps in the
  same process, for both arms (plain, guided + noise, AdaRQ with guidance and temperature).
- Tests (`test_sample.py`): `test_fewer_decoding_steps` (schedule for 1 / 8 / 16 / 64 steps;
  full coverage; an image's tokens do not depend on its batch mates at 8 steps with guidance;
  weight 1 cancels the negatives), `test_fewer_decoding_steps_adarq` (schedule, a depth for
  every token, code statistics per step; with the anchor at beta 0 the AdaRQ loop equals the
  Bifrost-1 loop at 8 steps), `test_mar_steps_cli_records_schedule_and_time` (both arms through
  the command line; 65 steps is refused). All 15 sampler tests and the generic-backbone sampler
  test pass.

**Code check on the cluster (not results):** requests `2026-12-23-steps-smoke-*` (8 jobs, H200,
about 1 GPU-hour): 256 images, seed 100, at 8 and 32 decoding steps, for ours (final head,
temperature 0.5) and the baseline (guidance 2, noise 0.66), each followed by class accuracy on
those 256 images as a sanity number. Pass = all four finish, the recorded schedules sum to 64
in 8 / 32 steps, timings are recorded, and top-1 is in the normal range (64-step rows: 0.866
and 0.869 on 10,000 images). The full study (8 / 16 / 32 steps, 10,000 images) is queued only
after this passes and with the user's OK.

### 2026-12-23: audit — no experiment runs on random or fixture data; verification tool and guard built

Asked by the user: verify that every experiment runs on real data and add checks that enforce
it. Code audit (all of `levelb/*.py`, the job scripts and the queue runner):

- **Models.** Every experiment entry point calls `require_official_model` /
  `require_official_flux`; only names in `OFFICIAL_VLMS` / `OFFICIAL_FLUX` load. The one
  bypass, `ADARQ_ALLOW_STAND_INS=1`, is set only in the two `conftest.py` files; no job
  script, queue request or runner sets it.
- **Data.** `imagenet256` is built by `levelb.precompute` from the downloaded ImageNet parquet
  shards and refuses any total other than 1,281,167 rows; class names are parsed from the
  dataset's `classes.py`; the cross-family directories are cut from it by row
  (`precompute_backbone`), with the backbone's own latents.
- **Random numbers** in pipeline code are, without exception: flow / diffusion noise, MAR
  masks and orders, epoch permutations and sub-samples of real row indices, guidance
  negatives, and seeds. None generates images, latents, labels or prompts.
- **Job scripts** contain no test paths, tiny models or CPU runs.
- **Gaps found** (now addressed): the trainers checked only "rows match meta" and "1,000 class
  names", so nothing *proved* at run time that a directory is the real dataset, and nothing
  checked that a directory's backbone is the model being trained (a width mismatch would
  stop it, equal widths would not).

Built (code only; nothing run on the cluster yet):
- `levelb/verify_data.py` + `scripts/levelb/verify_data.sbatch`: a data directory is compared
  with its source. Full directory, against the downloaded ImageNet: class names =
  `classes.py`; every label = the parquet label column; sampled crops = the dataset's images
  decoded and cropped again (exact); latents = the frozen backbone run again on those crops
  (cosine ≥ 0.999); crops are natural images (neighbouring-pixel correlation ≥ 0.5; noise is
  ~0); splits disjoint and in range, a class subset holds exactly its classes; optionally a
  few FLUX text embeddings recomputed. Cross-family directory, against the full one: rows,
  labels, split, class names, text embeddings and sampled crops identical; latents = the named
  backbone run again. Exit status 1 on any failure.
- `levelb/provenance.py`: a passed verification writes `VERIFIED.json` with a fingerprint of
  what was checked; `require_verified(data, vlm)` refuses a directory without a stamp, one
  whose files changed since, or one whose backbone is not the model in use.
- `upstream.stand_ins_allowed`: the unit-test switch is now refused inside any SLURM job.
- `precompute.QwenLatents`: the Qwen latent extraction as one helper used by both the
  ImageNet pass and the verifier (the exactness test of `test_precompute` still passes).
- Tests (`test_verify_data.py`, 5): a correct directory passes; a changed label, a crop
  replaced by noise, random latents, wrong class names and an overlapping split each fail the
  matching check; the same for a cross-family directory; stamp / guard behaviour; the switch
  is refused under `SLURM_JOB_ID`.

Not done yet, on purpose: `require_verified` is **not wired into the trainers and samplers**.
Jobs already waiting in the queue run the repository as it is when they start, and no data
directory has a stamp until the verification has run on the cluster; wiring the guard first
would make those jobs fail. Order: run the verification jobs (needs the user's OK), read the
reports, then wire the guard into every entry point.

**2026-12-25 07:13 UTC (status):** `adarq_xfns_g2_b050` seed 2 finished sampling (job 1511471,
13:28 UTC on 12-24); its scores are pending. It is the first cluster run on the sampler with
the decoding-steps option, at the default 64 steps (schedule recorded: 1 token per step), and
the first with timings: **bridge 0.903 s / image, renderer 1.235 s / image** (batch 16, H200,
AdaRQ-Flow with guidance and residual temperature; 9,984 images after the first batch), i.e.
the bridge is 42% of the sampling time at 64 steps. No job of ours running; 23 pending on
priority (baseline seeds 1–2, three scoring chains, InternVL 0.5 class accuracy, the four
decoding-steps code checks).

### Results 2026-12-26: matched full-scale rows on 3 seeds; InternVL curve complete; decoding-steps code check

**1. Matched comparison at full scale, 3 seeds** (Qwen2.5-VL-3B, ImageNet-1k, test, 10,000
images per seed; requests `2026-12-19-seeds-*`). Ours = final method, guidance 2, temperature
0.5; baseline = Bifrost-1 + guidance 2 + noise 0.66. Mean ± s.d. over seeds 0–2:

| arm | FID | sFID | IS | P | R | top-1 | FID vs val |
|---|---|---|---|---|---|---|---|
| Bifrost-1 + guidance 2 + noise 0.66 | 12.89 ± 0.14 | 20.39 ± 0.06 | 239.0 ± 3.4 | 0.915 ± 0.001 | 0.381 ± 0.003 | 0.866 ± 0.003 | 14.68 ± 0.20 |
| **AdaRQ-Flow (final), temperature 0.5** | **12.44 ± 0.17** | **19.58 ± 0.15** | 237.1 ± 1.7 | 0.920 ± 0.003 | **0.401 ± 0.006** | 0.862 ± 0.003 | 14.28 ± 0.28 |
| difference (ours − baseline) | −0.44 | −0.80 | −1.9 | +0.005 | +0.020 | −0.003 | −0.39 |
| difference / pooled s.d. | −2.8 | −6.9 | −0.7 | +2.6 | +4.2 | −1.1 | −1.6 |

Per seed, ours (FID / sFID / IS / R / top-1): 12.46 / 19.41 / 238.6 / 0.396 / 0.866; 12.26 /
19.67 / 235.2 / 0.408 / 0.861; 12.61 / 19.68 / 237.5 / 0.399 / 0.861. Baseline: 13.05 / 20.32 /
242.3 / 0.378 / 0.869; 12.81 / 20.41 / 235.5 / 0.383 / 0.865; 12.80 / 20.43 / 239.3 / 0.381 /
0.864.

The rows are matched (|ΔIS| = 1.9 ≤ 5, |Δtop-1| = 0.003 ≤ 0.005). **At matched quality ours is
better beyond the pooled seed s.d. on FID (−0.44, 2.8 s.d.), sFID (−0.80, 6.9 s.d.) and recall
(+0.020, 4.2 s.d.)**; IS and top-1 are level (within about one s.d.), precision +0.005. Every
one of our three seeds is below every baseline seed on FID and on sFID. The FID margin is
smaller than seed 0 alone suggested (−0.59): the seed-0 baseline was its worst seed.

**2. InternVL2.5-1B, final method, temperature 0.5: class accuracy** (job 1511596): top-1
0.826. The curve is complete (top-1 / FID / sFID / R): 0.25 → 0.830 / 26.27 / 57.11 / 0.225;
0.5 → 0.826 / 25.42 / 55.96 / 0.233; 0.75 → 0.819 / 23.55 / 54.52 / 0.266; 1.0 → 0.805 / 21.93
/ 53.31 / 0.295. The reading of 2026-12-23 is unchanged.

**3. Decoding-steps code check: passed** (`2026-12-23-steps-smoke-*`, 256 images, seed 100;
not results). All four runs finished; the recorded schedules reveal 64 tokens in 8 steps (at
most 12 per step) and in 32 steps (at most 3 per step); timings recorded; class accuracy in
the normal range for 256 images.

| arm | decoding steps | bridge s / image | renderer s / image | top-1 (256 images) |
|---|---|---|---|---|
| ours (temperature 0.5) | 8 | 0.142 | 1.226 | 0.883 |
| ours | 32 | 0.469 | 1.226 | 0.887 |
| ours | 64 (10,000 images, seed 2) | 0.903 | 1.235 | 0.861 |
| baseline (noise 0.66) | 8 | 0.083 | 1.227 | 0.879 |
| baseline | 32 | 0.329 | 1.227 | 0.887 |
| baseline | 64 (10,000 images, seeds 1–2) | 0.665 | 1.242 | 0.864 |

Cost at 64 steps (batch 16, H200): ours 2.14 s per image, baseline 1.91 s — the bridge is
36% slower with our head (0.90 vs 0.67 s), the whole sampler 12% slower. The bridge time is
close to linear in the number of steps for both arms. The seed runs of 12-24/25 ran on the
new sampler at its default 64 steps (schedule recorded as one token per step).

**All queued jobs are finished.** The full decoding-steps study (8 / 16 / 32 steps, 10,000
images, both arms) is not queued; it needs the user's OK.

### Queued 2026-12-26 (user's OK): decoding-steps study at full scale

Requests `2026-12-26-steps-*` (24 jobs, H200, ~28 GPU-hours), the analogue of Bifrost-1's
Sec. 5.4 on our protocol (class-conditional ImageNet, test, seed 0, 10,000 images, ADM and val
scores, class accuracy): **8 / 16 / 32 MLLM decoding steps** for ours (final method, guidance
2, temperature 0.5; `adarq_xfns_g2_b050_k08/_k16/_k32`) and for the baseline (Bifrost-1 +
guidance 2 + noise 0.66; `bifrost_g20_n066_k08/_k16/_k32`). The 64-step rows are the 3-seed
rows of 2026-12-26 (ours 12.44 / 19.58 / IS 237.1 / top-1 0.862, 0.90 s bridge time per image;
baseline 12.89 / 20.39 / 239.0 / 0.866, 0.67 s). Reported per row: the six metrics and the
bridge / renderer seconds per image. No pass criterion: a descriptive table (quality and cost
against steps, both arms). First requests with realistic time limits (sampling 9 h, ADM score
1.5 h, val score 4 h, class accuracy 20 min; measured: 5.3 h, 0.4 h, 1.7 h, under 1 min), so
SLURM can fit the short jobs into gaps.

### Results 2026-12-27: decoding-steps study (full scale, test, seed 0)

Requests `2026-12-26-steps-*` (24 jobs, all finished in under a day; three nodes free).
Qwen2.5-VL-3B, ImageNet-1k, 10,000 images, guidance 2; ours = final method at temperature 0.5,
baseline = Bifrost-1 + noise 0.66. Every run revealed all 64 tokens in the asked number of
steps. Seconds per image on an H200 at batch 16 (renderer: 1.22–1.24 s in every run). The
64-step rows are the 3-seed means of 2026-12-26.

| arm | steps | FID | sFID | IS | P | R | top-1 | FID vs val | bridge s / image |
|---|---|---|---|---|---|---|---|---|---|
| ours | 8 | 13.35 | 19.76 | 241.2 | 0.930 | 0.367 | 0.874 | 15.37 | 0.144 |
| ours | 16 | 12.79 | 19.51 | 244.4 | 0.928 | 0.382 | 0.868 | 14.73 | 0.252 |
| ours | 32 | 12.74 | 19.59 | 240.1 | 0.919 | 0.396 | 0.865 | 14.66 | 0.466 |
| ours | 64 (3 seeds) | 12.44 ± 0.17 | 19.58 ± 0.15 | 237.1 | 0.920 | 0.401 | 0.862 | 14.28 | 0.903 |
| baseline | 8 | 13.34 | 20.97 | 237.0 | 0.918 | 0.379 | 0.864 | 15.09 | 0.085 |
| baseline | 16 | 13.00 | 20.38 | 243.5 | 0.916 | 0.376 | 0.864 | 14.89 | 0.165 |
| baseline | 32 | 12.94 | 20.33 | 242.1 | 0.915 | 0.380 | 0.867 | 14.82 | 0.333 |
| baseline | 64 (3 seeds) | 12.89 ± 0.14 | 20.39 ± 0.06 | 239.0 | 0.915 | 0.381 | 0.866 | 14.68 | 0.665 |

- Both arms are robust down to 16 steps (FID within 0.35 of their 64-step mean, sFID
  unchanged) and lose at 8 steps (FID +0.9 ours, +0.45 baseline; baseline sFID +0.6). This
  matches Bifrost-1's own finding ("robust as long as the number of decoding steps is larger
  than 8").
- Ours changes character with fewer steps — recall falls (0.401 → 0.367) while precision and
  top-1 rise (0.862 → 0.874): tokens revealed in the same step are sampled independently, and
  the head falls back toward its conservative end. The baseline's recall is flat.
- Ours against the baseline at equal steps: sFID lower at every step count (−0.74 to −1.21);
  FID lower at 16 / 32 / 64 (−0.20 to −0.44) and level at 8 (+0.01); recall higher at 16 / 32
  / 64 and lower at 8 (−0.012). The 8 / 16 / 32-step rows are one seed, so FID differences of
  0.2 are within about one seed s.d.
- Cost: our bridge is 1.4–1.7 × the baseline's at equal steps. Ours at 16 steps costs 0.25 s
  per image — less than the baseline at 64 steps (0.67 s) — with FID 12.79 and sFID 19.51
  against the baseline's 12.89 and 20.39.

**All queued jobs are finished; nothing is running.**

### 2026-12-27: text-to-image on COCO — design fixed in advance; code built; nothing queued

Decided by the user ("Lets finish text to image", "Lets start with coco"). The paper's scope
objection: every result so far is class-conditional ImageNet. This experiment asks one thing:
**does the head's advantage carry over from class names to free-form captions, under equal
conditions?** It is not a reproduction of Bifrost-1's Table 3 (9–62 M images, 448–1024 px).

**Design (fixed before any run).**
- Data: COCO 2017 captions, official archives. Train: 118,287 images (5 captions each),
  2,000 held out for training-time checks. Test: the 5,000 val2017 images, never trained on.
  Same recipe as ImageNet: 256-px centre crops, 64 Qwen2.5-VL-3B latents per image.
- Both arms continue from their ImageNet weights, same data, same steps; the only difference
  between arms stays the head and its loss.
  - Stage A (branch, 8 epochs = 7,264 steps, batch 128, lr 5e-4, warmup 400; a random one of
    the image's captions per step): Bifrost-1 from `branch_bifrost`; ours from `branch_adarq`
    with the COCO latents coded by the **ImageNet tokenizer, unchanged** (`--from-tok`).
  - Stage B (head only, branch frozen, 10,000 steps, lr 5e-4, warmup 1,000, EMA 0.9997 — the
    reduced recipe's head stage): ours = a fresh full-width clean-target flow head (2048 × 4);
    Bifrost-1 = its linear head continued for the same 10,000 steps (equal budget).
- Renderer: the existing ImageNet latent ControlNet + FLUX.1-dev, shared by both arms; FLUX's
  text input is the same caption the bridge gets.
- Test protocol: one image per val2017 image, asked for with its first caption; seed 0;
  5,000 images; 64 decoding steps. Scores: FID / sFID / IS / precision / recall against the
  5,000 real val crops (ADM evaluator; "COCO val2017 5k", not COCO-30k), and caption agreement
  with OpenAI CLIP ViT-L/14: CLIP score (100 × cosine) and R@1 / R@5 (the image's own caption
  among all 5,000 prompts).
- Settings, fixed now, no tuning (so no validation runs): Bifrost-1 as published (no guidance,
  no noise); Bifrost-1 + guidance 2 + noise at 48% and at 93% of its own held-out regression
  RMS on COCO; ours with guidance 2, greedy codes, residual temperature 0.5 and 1.0. Guidance
  negative: the caption of another, random image of the prompt set.
- Reading, as in the cross-family study with R@1 in the place of top-1: at each guided
  baseline point inside our R@1 range, our FID and sFID interpolated linearly in R@1 between
  our two points must be lower. A baseline point outside our range is "not covered". One
  seed: a margin is treated as real only if it is large against the full-scale seed s.d.
  (FID 0.17, sFID 0.15) — seeds 1–2 of the matched pair only after reading seed 0.
- Reference rows (no trained part of ours): real val latents through the ControlNet (the
  renderer's ceiling on COCO) and FLUX.1-dev alone from the caption.
- Left out: GenEval / DPG-Bench (a 256-px model trained on short COCO captions fails them
  for reasons unrelated to the head).
- Estimate from measured speeds: data ~2 h; training ~15 GPU-h (branch 0.47 steps/s, heads
  ~0.75); five test runs ~14.5 h; two reference rows ~3.5 h; scoring ~3.5 h. About 40 GPU-h.

**Built (all with unit tests; lint clean; committed).**
- `levelb/precompute_coco.py`, `scripts/levelb/coco_setup.sbatch`: download, archive test,
  image counts, provenance (sizes, SHA-256); crops, latents, `captions.json`, image ids,
  split; FID references (`coco256_val/ref_5000.npz`, `coco256/ref_heldout_2000.npz`).
- `train_branch.LatentData`: a caption directory gives one of the image's captions per step,
  drawn from the trainer's checkpointed generator (a resumed run sees the same captions:
  tested bit-exact for the branch trainer); held-out checks use the first caption.
- `adarq_tokenizer --from-tok`: codes another directory with an existing tokenizer (codebooks,
  tau and residual scale unchanged; reports mean depth and residual RMS on the new data).
  Found on the way: `load_books` was defined below the script entry point (harmless until
  now); the entry point is at the end of the file now.
- `sample.py`: a caption directory as `--data` switches to text-to-image mode (first captions
  as prompts, the same prompt set for every seed, FLUX text encoded per batch, other-caption
  guidance negatives, prompts recorded in the shard metadata); `oracle_render.py` likewise.
- `levelb/clip_score.py`, `scripts/levelb/clip_score.sbatch`; `adm_score.sbatch`:
  `REF=coco_val` (exactly 5,000 samples) and `REF=coco_heldout`.
- Regression: the existing trainer (19) and sampler (14) tests still pass; default ImageNet
  behaviour is unchanged.

**Checked here on real data (sandbox, CPU; not experiments).**
- 96 real val2017 images and the official caption file (5,000 captioned val images, as the
  script expects; 481 captions for the 96; one greyscale image, handled).
- `precompute_coco` end to end with the real Qwen2.5-VL-3B: latents [96, 64, 2048], finite,
  RMS 2.00, variance 3.14 per dimension (ImageNet: 3.45).
- `clip_score` with the real CLIP ViT-L/14: real photos against their own first captions
  24.78 / R@1 0.885 / R@5 0.990 (of 96); each photo against another photo's caption 8.15 /
  0.000 / 0.021; noise images 11.01 / 0.010 / 0.042.
- Not checkable here (too large for this machine): the trainers and the sampler on the real
  Qwen-3B and FLUX. Hence a cluster code check first (below).

**Proposed first requests (need the user's OK; nothing queued).**
1. `coco_setup` (data).
2. Code check, a few minutes each, after 1: Stage A for both arms at 24 steps, Stage B for
   both at 24 steps, 64 test images per arm with guidance, CLIP scoring of both.
3. The two reference rows (real results, no training involved), after 1: oracle and
   FLUX-only, 5,000 images each, FID + caption agreement.
The real trainings and test runs are queued only after reading 2 and 3.

### Queued 2026-12-27 (user's reply "Ik" to the request, read as OK): text-to-image, first stage

Requests `2026-12-27-t2i-*` (14 jobs, H200, ~8 GPU-hours), as proposed above:
1. `data`: COCO 2017 download, crops, Qwen latents, captions, FID references.
2. Code check (not results), after the data: `smoke-branch-{bifrost,adarq}` (24 steps from the
   ImageNet runs; the AdaRQ one also codes all COCO latents with the ImageNet tokenizer into
   `coco_adarq_tok`, which the real run reuses), `smoke-head-{bifrost,adarq}` (24 head-only
   steps), `smoke-sample-{bifrost,adarq}` (64 val captions, seed 100, guidance 2; noise 0.66 /
   temperature 0.5), `smoke-clip`. Pass = every job finishes, losses finite, 64 tokens
   revealed, prompts recorded, CLIP numbers written. The 24-step models are untrained for
   captions: their scores mean nothing.
3. Reference rows (test, 5,000 val captions, seed 0), after the data: `coco_oracle_latent`
   (real val latents → ImageNet ControlNet + FLUX) and `coco_flux` (FLUX.1-dev alone), each
   with FID / sFID / IS / P / R against the 5,000 val images and CLIP score / R@1 / R@5.
The real trainings and the five test runs are not queued: after reading these, with the
user's OK.

### 2026-12-27 17:55 UTC: text-to-image first stage — data done, one failure (mine, fixed), rest in progress

Last runner snapshot 16:40 UTC (see the note at the end).

**Data (job 1512540, 1 h 47 min): done.** Archives tested; 118,287 train and 5,000 val images
counted; provenance with sizes and SHA-256 recorded; `coco256` (train, 2,000 held out),
`coco256_val`, and the two FID references written. Latent extraction ~29 rows/s.

**Code check so far (24-step runs: not results).**
- `smoke-branch-bifrost` (job 1512546) finished: the ImageNet Bifrost-1 branch on COCO
  captions, held-out MSE 1.780 → 1.776 (its ImageNet held-out MSE: 1.717).
- `smoke-branch-adarq` (job 1512545) ran its 24 steps: the ImageNet tokenizer on COCO's
  held-out latents gives **mean depth 2.03 and residual RMS 1.382** (ImageNet: 2.0 and 1.401)
  — the codebooks transfer; held-out code CE 2.58 → 2.55, flow 1.105 → 1.093.
- `smoke-head-bifrost` started; the head, sampling and CLIP checks follow.

**Reference rows.**
- `coco_flux` (job 1512541) sampling, 368 / 5,000 at the snapshot.
- **`coco_oracle_latent` (job 1512542) FAILED at its first batch: CUDA out of memory in T5.**
  My bug: in `oracle_render.py` the caption encoding ran with gradients enabled (the sampler
  wraps it in `no_grad`, the oracle script's main loop is not under one), so T5-XXL kept the
  graph of a 16 × 512-token batch (~137 GB). The tiny text encoder of the unit tests cannot
  show a memory problem. Fixed (commit fc584d5): `no_grad` around the encoding, and both
  scripts now raise if caption embeddings carry a graph — checked that this guard fails on
  the old code and passes on the fixed one; sampler and oracle tests pass (11).
  Its two dependents (score 1512544, CLIP 1512552) can never start; they and a requeue of the
  three need the user's OK.

**Runner:** no commit since 16:40 UTC although `smoke-head-bifrost` should have ended within
minutes; the hourly heartbeat is also overdue. The submitted jobs keep running under SLURM;
only collection may have stopped.

### 2026-12-27 18:45 UTC: disk quota hit; what was lost; fixes; restart

**What happened.** At about 16:40 UTC the account reached its hard quota on `/home`
(2,248 GB of 2,248 GB; soft limit 2,048 GB). The text-to-image first stage I queued caused
it: ~75 GB of COCO data plus the 24-step code-check runs, each of which saved a full model
and checkpoint (~42 GB per branch run). `coco_setup` checks free space on the filesystem,
not the user's quota. From then on nothing could be written: the runner could not update
its state or pull, and jobs failed at their writes.

**Lost.** Only work of this stage, no earlier result:
- `coco_flux` (job 1512541): all 5,000 images sampled, failed writing the file.
- `smoke-head-adarq` (1512547): its 24 steps ran (fresh flow head: held-out flow 22.95 →
  17.58, code CE unchanged at 2.551 as it must be with the code head frozen), failed saving.
- `smoke-sample-bifrost` (1512550): 64 / 64 images sampled from COCO captions with guidance
  and noise, failed writing.
- `smoke-head-bifrost` (1512548) finished (held-out MSE 1.7756 → 1.7754).
The remaining code checks and the oracle's two dependents were cancelled by the user
(`scancel`), and the code-check folders deleted.

**Cleanup by the user (commands I gave; no result file touched).** Deleted: the code-check
run and sample folders; the unpacked COCO images (crops are stored; captions and provenance
kept); `shard*.npz` of every sample set that has its merged `samples_*.npz` (duplicates:
`samples` 437 → 220 GB); `ckpt.pt` of every finished run (model + optimiser state, needed
only to resume). Usage 2,248 → **1,614 GB** (434 GB under the soft limit). All metrics were
already in git (167 sample sets, 165 with metrics files).

**Code-check verdict.** Seen working on the real models: the data job; Stage A of both arms
on captions; Stage B training of both arms; caption sampling with the baseline arm; FLUX
alone from captions (5,000 images). Not yet seen to finish: caption sampling with our arm,
CLIP scoring and `REF=coco_val` scoring on the cluster, the fixed oracle script.

**Fixes (commit with this entry; tests pass).**
- Training job scripts: `ckpt.pt` is removed once the final files exist; a job started on a
  finished folder exits at once instead of training into it.
- Samplers: the output's space is reserved at the start (a full quota stops the job in the
  first seconds, not after hours) and the shard is written under another name and renamed
  when complete (a failed write cannot leave a file that looks finished).
- `scripts/levelb/consolidate_results.py`: every scored sample set, with its settings and
  all its metrics, in `results/levelb/ALL_RESULTS.json` and `.md`, generated from the metrics
  files; the collector regenerates it at every collection (user: keep all results safe in
  git). Checked against the recorded 3-seed rows.

**Queued (user: "restart the work"): `2026-12-27b-t2i-*`**, 9 jobs + a cancel file for the two
jobs stuck behind the failed FLUX run (~7 GPU-hours):
- the two reference rows again, in new folders (`coco_oracle`, `coco_fluxonly`): sampling,
  `coco_val` scores, caption agreement;
- the unfinished part of the code check without any training output: 64 val captions with
  each arm from its **ImageNet** weights (`branch_bifrost`; `adarq_xflow_nosem`), then CLIP
  scoring. These models never saw captions: their scores mean nothing.
Disk: ~3 GB. The real trainings (two branch runs, ~12 GB each once finished, ~42 GB while
running) are not queued; they need the user's OK.

**2026-12-27 19:00 UTC — standing instruction and disk budget.** User: "If space issue is
resolved and it will not happen again queue the real coco training now", then "queue after
code check". So the four training requests (Stage A and B, both arms; drafted and validated,
not in `ops/queue`) go in once `2026-12-27b-t2i-check-*` has passed **and** the quota shows
room. Budget: usage 1,614 GB after the cleanup; the restart adds ~5 GB; the trainings ~85 GB
while running and ~55 GB once finished (checkpoints removed); five test runs ~10 GB. Peak
about 1,720 GB against the soft limit of 2,048 GB. The runner's status now carries the
account's `quota -s` line (`cluster.quota`), so the usage is checked before every queueing.
The five test runs are a separate request (their noise doses need the trained baseline's
held-out error).

### 2026-12-27 19:35 UTC: text-to-image code check passed; real trainings queued

**Code check (`2026-12-27b-t2i-check-*`): passed.** Both arms sampled 64 COCO val captions
from their ImageNet weights with guidance (jobs 1512625, 1512624): 64 tokens revealed in 64
steps, prompts recorded, files written whole; bridge 0.66 s (baseline) and 0.89 s (ours) per
image, renderer 1.23 s. CLIP scoring (job 1512630) wrote its metrics. For the record only —
these models never trained on captions, so the numbers say nothing about the arms (FLUX reads
the caption itself): baseline 25.93 / R@1 0.953, ours 25.12 / 0.875, the real images of those
64 rows 25.45 / 0.906; R@5 1.0 for all.
The cancel request for the two stuck jobs was applied (1512543, 1512551).

**Reference rows** sampling: oracle 1,760 / 5,000 (the memory fix works), FLUX-only 2,112 /
5,000 at 19:23 UTC.

**Disk:** 1,617 GB of 2,048 GB (soft), from the runner's status.

**Queued (standing instruction "queue after code check"): `2026-12-27c-t2i-train-*`,** four
requests, ~15 GPU-hours, as fixed in the design:
- `train-branch-bifrost`: `branch_bifrost` → COCO captions, 8 epochs (7,264 steps), warmup
  400 → `coco_branch_bifrost`;
- `train-branch-adarq`: `branch_adarq` → COCO captions with `coco_adarq_tok` (ImageNet
  tokenizer), 8 epochs, warmup 400 → `coco_branch_adarq`;
- `train-head-bifrost` (after its branch): linear head alone, 10,000 steps, lr 5e-4, warmup
  1,000, EMA 0.9997 → `coco_bifrost_eq`;
- `train-head-adarq` (after its branch): fresh flow head 2048 × 4, clean-target, same budget
  → `coco_adarq_xflow`.
The five test runs are not queued (user: ask for approval later).

### Results 2026-12-28 07:10 UTC: text-to-image reference rows; trainings (3 of 4 done)

Runner alive; disk 1,651 GB of 2,048 GB. Finished runs removed their checkpoints.

**Reference rows** (COCO val2017, 5,000 captions, seed 0; FID etc. against the 5,000 real val
crops; CLIP ViT-L/14). No trained part of either arm is involved.

| row | FID | sFID | IS | P | R | CLIP | R@1 | R@5 |
|---|---|---|---|---|---|---|---|---|
| real val images against their own captions | – | – | – | – | – | 25.09 | 0.377 | 0.617 |
| oracle: real val latents → ImageNet ControlNet + FLUX | 11.29 | 69.84 | 36.9 | 0.945 | 0.891 | 25.29 | 0.416 | 0.665 |
| FLUX.1-dev alone from the caption | 32.37 | 98.71 | 41.3 | 0.748 | 0.357 | 25.52 | 0.522 | 0.770 |

The gate set on 12-27 is passed: with real latents the ImageNet-trained ControlNet renders
COCO scenes (FID 11.3; FLUX alone 32.4), so the shared renderer is usable as it is.

**Trainings (`2026-12-27c-t2i-train-*`).**
- Stage A, Bifrost-1 (job 1512634, 7,264 steps, 0.53 steps/s): held-out MSE 1.780 (start) →
  1.685 (step 5,000) → **1.678**; training loss ~1.6 throughout.
- Stage A, ours (job 1512633, 0.50 steps/s): held-out flow 1.105 → 1.059 → 1.056, but
  **held-out code CE rose: 2.58 (start) → 2.76 (step 5,000) → 2.95 (end), while the training
  CE fell 2.59 → 1.55.** The code head memorised the training images (a caption names its
  image almost uniquely; a class name stands for 1,300 images, which is why ImageNet never
  showed this). The regression arm shows no such gap.
- Stage B, ours (job 1512635, 10,000 steps, 1.18 steps/s): held-out flow 0.745 (step 5,000)
  → 0.680; code CE fixed at 2.954 (code head frozen).
- Stage B, Bifrost-1 (job 1512636): running, step 1,450 / 10,000 at 1.31 steps/s at 06:50 UTC
  (ends about 08:40 UTC). Its final held-out MSE sets the noise doses of the test runs.

**Open decision (user).** The design fixed 8 epochs for both arms and no tuning. Under it our
arm goes to test with an over-fitted code head. Whether that hurts greedy decoding is not
known before sampling. Options are in the report to the user; nothing is queued.

### Queued 2026-12-28 07:15 UTC (user: "yes run both. But we need to address overfiting")

Requests `2026-12-28-t2i-*`, 13 now; two more follow when the baseline's head stage ends.

**A. The test runs as designed** (COCO val, 5,000 captions, seed 0; `coco_val` scores + CLIP):
- ours, 8-epoch branch (`coco_adarq_xflow`), guidance 2, greedy codes, temperature 0.5 and
  1.0: `coco_adarq_g2_b050`, `coco_adarq_g2_b100` — queued;
- Bifrost-1 as published (`coco_bifrost_eq`, no guidance, no noise): `coco_bifrost` — queued
  behind its head training;
- Bifrost-1 + guidance 2 + noise at 48% and 93% of its final held-out RMS: queued at the
  next check-in, when that number exists (approved with the rest).

**B. Over-fitting of our code head: shorter Stage A, chosen on held-out data.** Our Stage A
again from `branch_adarq` for **1 epoch (908 steps, warmup 100) and 2 epochs (1,816 steps,
warmup 200)**, held-out loss every quarter epoch (227 steps) on all 2,000 held-out rows, each
followed by the same head stage (fresh 2048 × 4 flow head, 10,000 steps, EMA 0.9997):
`coco_branch_adarq_e1/_e2` → `coco_adarq_xflow_e1/_e2`.
- **Selection rule, fixed now, validation rows only:** among Stage-A lengths 1, 2 and 8
  epochs, the variant with the lowest final held-out loss of Stage A (code CE + flow) is our
  arm's "selected" variant; it gets the same two test runs (temperature 0.5, 1.0). The
  8-epoch runs stay in the table as the fixed-design result.
- The same rule applied to the baseline leaves it at 8 epochs: its held-out MSE fell all the
  way (1.780 → 1.685 → 1.678).
- This is a declared change to the 12-27 design (which fixed 8 epochs and no tuning), made
  after seeing the held-out curves and before any test result of either arm.
- If the held-out code CE is above its starting value (2.58) even after 1 epoch, early
  stopping is not enough and the code head needs regularisation (label smoothing, a lower
  branch learning rate): a code change, to be proposed then.
Disk: about +50 GB (two branch runs and two head runs, checkpoints removed at the end).

### 2026-12-28 09:00 UTC: baseline head done; guided baseline runs queued; cluster shared again

- `train-head-bifrost` (job 1512636) finished: held-out MSE 1.687 (step 5,000) → **1.680**
  (Stage A ended at 1.678: the equal-budget head stage changes nothing, as on ImageNet).
  Held-out RMS 1.296 → noise doses **0.62 (48%) and 1.21 (93%)**.
- Queued (approved on 12-28 with the other test runs): `coco_bifrost_g20_n062` and
  `coco_bifrost_g20_n121` (guidance 2, COCO val 5,000, seed 0; `coco_val` scores + CLIP).
- State at 08:41 UTC: only `sample-coco_adarq_g2_b050` runs (vhpc13); vhpc14 and vhpc15 are
  taken by another user's jobs and our other 12 jobs wait on priority — the two retrains
  (`train-branch-adarq-e1/-e2`) have not started. Disk 1,672 GB of 2,048 GB.

### Queued 2026-12-28 10:00 UTC (user: "queue temperature 1.0 and the cross-family seeds")

**1. Full scale, final method at temperature 1.0** (`2026-12-28-fs-*`): Qwen2.5-VL-3B,
ImageNet-1k, test, seed 0, 10,000 images, guidance 2, greedy codes — the settings of
`adarq_xfns_g2_b075` with `RES_BETA=1.0` → `adarq_xfns_g2_b100`; ADM and val scores, class
accuracy. Purpose: our curve does not yet reach the baseline's noise-1.27 point (top-1 0.795;
our lowest is 0.838 at temperature 0.75), so that point is "not covered".

**2. Cross-family matched rows, seed 1** (`2026-12-28-xs-*`, 9 runs): for each backbone the
baseline point that our curve covers and the two of our points that bracket it, built from
the exact seed-0 requests with only the seed changed (10,000 images, `val_in100` scores,
class accuracy):
- Qwen-3B reduced: baseline noise 1.27; ours temperature 0.75 and 1.0;
- InternVL2.5-1B: baseline noise 0.33; ours 0.75 and 1.0;
- SmolVLM-500M: baseline noise 0.63; ours 0.75 and 1.0.
Reading: the matched comparison of each backbone repeated on seed 1 (ours interpolated in
top-1 at the baseline's top-1); with seed 0 this gives the margin twice and its difference.
**Cost correction:** I told the user "about 25 GPU-hours per extra seed"; the nine runs are
about 45 GPU-hours of sampling plus ~5 of scoring. Only seed 1 is queued for that reason;
seed 2 (another ~50 GPU-hours) needs the user's word.

These wait behind the text-to-image jobs submitted earlier. Disk: the scoring job now
removes the shard copies after a verified merge (2 GB saved per 10,000-image set; tested on
the merge step), so the ten runs add about 20 GB.

**Queued 2026-12-28 (user: "Queue seed 2"):** cross-family matched rows, seed 2
(`2026-12-28-xs-*-seed2`, the same nine rows as seed 1, ~50 GPU-hours). With seeds 0–2 each
backbone's matched comparison gets a mean ± s.d. as at full scale.

### Results 2026-12-28 13:30 UTC: over-fitting — shorter Stage A of our arm; selection

Runner alive; disk 1,698 GB of 2,048 GB; three nodes ours, 70 jobs pending.

**Held-out loss of our Stage A on COCO (2,000 held-out rows; start = ImageNet weights).**

| run | steps | held-out code CE | held-out flow | held-out loss | training code CE at the end |
|---|---|---|---|---|---|
| start (ImageNet weights) | 0 | 2.58 | 1.105 | 3.68 | – |
| 1 epoch (`coco_branch_adarq_e1`, job 1512658) | 908 | 2.446 | 1.056 | 3.502 | 2.46 |
| **2 epochs (`coco_branch_adarq_e2`, job 1512659)** | 1,816 | **2.442** | 1.053 | **3.495** | 2.42 |
| 8 epochs (`coco_branch_adarq`), step 5,000 | 5,000 | 2.765 | 1.059 | 3.824 | 1.93 |
| 8 epochs, end | 7,264 | 2.954 | 1.056 | 4.009 | 1.55 |

Quarter-epoch curves: 1 epoch 2.495 → 2.476 → 2.458 → 2.446; 2 epochs 2.501 → 2.488 → 2.477 →
2.466 → 2.465 → 2.457 → 2.447 → 2.442 (still falling at its end; training and held-out CE
level, no gap). So early stopping removes the over-fitting: the held-out code CE is below
its starting value at 1 and 2 epochs and far above it at 8.

**Selection (rule fixed on 12-28, validation rows only): the 2-epoch branch** (3.495 < 3.502
< 4.009). Its minimum lies somewhere between 2 epochs and step 5,000; lengths in between
were not run.

**Queued / cancelled:**
- `coco_adarq_e2_g2_b050`, `coco_adarq_e2_g2_b100` (ours on the 2-epoch branch, guidance 2,
  temperature 0.5 / 1.0; COCO val 5,000, seed 0; `coco_val` scores + CLIP), behind
  `train-head-adarq-e2` — covered by the user's approval of the retrain option.
- Cancel request for `train-head-adarq-e1` (the head stage of the unselected 1-epoch
  branch; pending, not started): saves ~2.4 GPU-hours and 14 GB.

**Test runs, state:** ours 8-epoch at temperature 0.5 and 1.0 finished sampling (mean code
depth 1.85 / 1.97; bridge 0.89 s, renderer 1.24 s per image), scores pending; the three
baseline runs are sampling. No test metric yet.

**2026-12-28 14:00 UTC — queue order.** The COCO test runs of the selected 2-epoch branch
were submitted after the 58 cross-family / temperature-1.0 jobs and would have run behind
them (days). The user's `scontrol update ... nice=1000` was refused by the cluster's submit
rule for every job ("You must request a time limit within 4 hours for interactive jobs");
nothing changed. Reordered from here instead: the 51 cross-family seed jobs that had not
started are cancelled (`2026-12-28b-xs-cancel-reorder`) and requeued **unchanged** as
`2026-12-28b-xs-*`, their 17 sampling jobs gated behind the selected head stage
(`after: train-head-adarq-e2`, `afterany`). Kept as they were, to fill free nodes meanwhile:
the temperature-1.0 chain (`2026-12-28-fs-*`) and one cross-family chain
(`in100_bifrost_g20_n127` seed 1). No setting of any run changed.

### Results 2026-12-28 17:45 UTC: text-to-image, first test scores (partial)

Runner alive; disk 1,718 GB of 2,048 GB. The reorder was applied at 13:53 UTC (51 jobs
cancelled and requeued as `2026-12-28b-xs-*`). COCO val2017, 5,000 captions, seed 0, against
the 5,000 real val crops; CLIP scores of all rows and the two guided baseline rows pending.

| row | FID | sFID | IS | P | R |
|---|---|---|---|---|---|
| oracle (real latents) | 11.29 | 69.84 | 36.9 | 0.945 | 0.891 |
| FLUX.1-dev alone | 32.37 | 98.71 | 41.3 | 0.748 | 0.357 |
| Bifrost-1 as published (`coco_bifrost`) | 22.96 | 84.62 | 40.3 | 0.761 | 0.478 |
| Bifrost-1 + guidance 2 + noise 0.62 | pending | | | | |
| Bifrost-1 + guidance 2 + noise 1.21 | pending | | | | |
| ours, 8-epoch branch, temperature 0.5 (`coco_adarq_g2_b050`) | 21.43 | 76.05 | 40.4 | 0.811 | 0.480 |
| ours, 8-epoch branch, temperature 1.0 (`coco_adarq_g2_b100`) | 18.38 | 76.85 | 37.8 | 0.795 | 0.515 |
| ours, 2-epoch branch (selected), temperature 0.5 / 1.0 | queued | | | | |

No reading yet: the matched comparison needs the guided baseline rows and R@1.

**Head stage on the selected 2-epoch branch** (`coco_adarq_xflow_e2`, job 1512661): held-out
flow 0.745 (step 5,000) → 0.677 (8-epoch branch: 0.745 → 0.680); code CE 2.442 (fixed). Its
two test runs are eligible and waiting for a node.

**Other queues:** full-scale temperature 1.0 sampling (job 1512672, 4 h in); cross-family
seeds: one chain kept, 51 requeued jobs pending.

### Results 2026-12-28 21:45 UTC: text-to-image, fixed-design rows (CLIP of the guided baseline rows pending)

Runner alive; disk 1,724 GB of 2,048 GB. COCO val2017, 5,000 captions, seed 0.

| row | FID | sFID | IS | P | R | CLIP | R@1 | R@5 |
|---|---|---|---|---|---|---|---|---|
| real val images | – | – | – | – | – | 25.09 | 0.377 | 0.617 |
| oracle (real latents) | 11.29 | 69.84 | 36.9 | 0.945 | 0.891 | 25.29 | 0.416 | 0.665 |
| FLUX.1-dev alone | 32.37 | 98.71 | 41.3 | 0.748 | 0.357 | 25.52 | 0.522 | 0.770 |
| Bifrost-1 as published | 22.96 | 84.62 | 40.3 | 0.761 | 0.478 | 25.89 | 0.446 | 0.710 |
| Bifrost-1 + guidance 2 + noise 0.62 | 19.74 | 77.98 | 38.5 | 0.775 | 0.519 | pending | | |
| Bifrost-1 + guidance 2 + noise 1.21 | 17.85 | 78.38 | 37.7 | 0.758 | 0.550 | pending | | |
| ours, 8-epoch branch, temperature 0.5 | 21.43 | 76.05 | 40.4 | 0.811 | 0.480 | 25.60 | 0.394 | 0.665 |
| ours, 8-epoch branch, temperature 1.0 | 18.38 | 76.85 | 37.8 | 0.795 | 0.515 | 25.25 | 0.365 | 0.633 |
| ours, 2-epoch branch (selected), 0.5 / 1.0 | sampled / sampling | | | | | | | |

As measured, before the matched reading (which needs the guided rows' R@1): our 8-epoch
(over-fitted) rows have higher FID than the guided baseline rows (21.43 / 18.38 against 19.74 /
17.85), lower sFID (76.1 / 76.8 against 78.0 / 78.4), higher precision, lower recall, and a
lower R@1 than the baseline as published (0.394 / 0.365 against 0.446).

Other queues: full-scale temperature 1.0 sampled (scores pending); cross-family seeds: one
chain done, two sampling, 49 pending.

### 2026-12-29 06:40 UTC: no new scores overnight — my reorder starved the scoring jobs; fixed

Runner alive, no failed job, disk 1,732 GB of 2,048 GB. But between 21:45 and 06:35 UTC no
scoring job ran: the six pending text-to-image jobs (CLIP of the two guided baseline rows;
scores and CLIP of the selected 2-epoch rows, both sampled) and the full-scale temperature-1.0
scores sat behind cross-family **sampling** jobs.
**Cause (mine):** yesterday's reorder gated the cross-family sampling jobs behind the head
stage, so they all became eligible when it ended (17:27 UTC). Scoring jobs become eligible
only when their own sampling ends, i.e. later, and SLURM ranks our jobs by how long they have
been eligible — so every freed node went to the next 5-hour sampling job.
**Fix:** the 11 cross-family chains whose sampling had not started are cancelled
(`2026-12-29-xs-cancel-reorder`) and requeued unchanged as `2026-12-29-xs-*` in **three
lanes**: a lane runs one chain at a time (sample → score → class accuracy → next sample), so
each run is scored before that lane's next sampling starts, and each lane's first sampling
waits for the pending text-to-image and full-scale scoring jobs. The three sampling jobs
that are running and the chains already sampled are untouched. No run setting changed.
Cross-family seeds so far: sampled seed 1 Qwen (all three rows) and seed 2 Qwen temperature
0.75; none scored yet.

**2026-12-29 07:55 UTC.** The reorder was applied at 06:36 UTC and scoring has resumed.
Caption agreement of the guided baseline rows: noise 0.62 → CLIP 25.76, R@1 0.446, R@5
0.724; noise 1.21 → 25.60, 0.437, 0.706.

**Reading of the fixed design (8-epoch branch of ours), by the rule set on 12-27:** our two
points span R@1 0.365–0.394; both guided baseline points (0.446, 0.437) lie above that range,
so neither is "covered" and the rule gives no matched comparison. Stated plainly: with the
8-epoch branch **the baseline is ahead** — its guided rows have lower FID (19.74 / 17.85
against our 21.43 / 18.38), higher recall and clearly higher caption agreement (R@1 0.44–0.45
against 0.37–0.39); ours is ahead only on sFID (76.1 / 76.8 against 78.0 / 78.4) and precision.
One seed. The selected 2-epoch rows are sampled and next to be scored.

### Results 2026-12-29 11:10 UTC: text-to-image complete; full-scale temperature 1.0; first cross-family seeds

Runner alive, no failed job, disk 1,737 GB of 2,048 GB. The three-lane order works: all
earlier runs were scored within hours of the reorder.

**1. Text-to-image, COCO val2017, 5,000 captions, seed 0 (complete).**

| row | FID | sFID | IS | P | R | CLIP | R@1 | R@5 |
|---|---|---|---|---|---|---|---|---|
| real val images | – | – | – | – | – | 25.09 | 0.377 | 0.617 |
| oracle (real latents) | 11.29 | 69.84 | 36.9 | 0.945 | 0.891 | 25.29 | 0.416 | 0.665 |
| FLUX.1-dev alone | 32.37 | 98.71 | 41.3 | 0.748 | 0.357 | 25.52 | 0.522 | 0.770 |
| Bifrost-1 as published | 22.96 | 84.62 | 40.3 | 0.761 | 0.478 | 25.89 | 0.446 | 0.710 |
| Bifrost-1 + guidance 2 + noise 0.62 | 19.74 | 77.98 | 38.5 | 0.775 | 0.519 | 25.76 | 0.446 | 0.724 |
| Bifrost-1 + guidance 2 + noise 1.21 | 17.85 | 78.38 | 37.7 | 0.758 | 0.550 | 25.60 | 0.437 | 0.706 |
| ours, 8-epoch branch (fixed design), temperature 0.5 | 21.43 | 76.05 | 40.4 | 0.811 | 0.480 | 25.60 | 0.394 | 0.665 |
| ours, 8-epoch branch, temperature 1.0 | 18.38 | 76.85 | 37.8 | 0.795 | 0.515 | 25.25 | 0.365 | 0.633 |
| ours, 2-epoch branch (selected), temperature 0.5 | 21.48 | 76.20 | 39.2 | 0.806 | 0.484 | 25.61 | 0.394 | 0.657 |
| ours, 2-epoch branch (selected), temperature 1.0 | 17.77 | 76.31 | 36.7 | 0.777 | 0.519 | 25.20 | 0.363 | 0.630 |

Reading by the fixed rule: our R@1 range is 0.363–0.394 for both variants; both guided
baseline points (0.446, 0.437) lie above it → **not covered, for the 8-epoch and for the
selected 2-epoch variant alike.** As measured:
- Early stopping changed almost nothing at test: R@1 0.394 / 0.363 (2 epochs) against
  0.394 / 0.365 (8 epochs); FID 21.48 / 17.77 against 21.43 / 18.38. **The over-fitted code
  head was not the reason for our lower caption agreement.**
- Against the baseline's guided rows: FID level at the diverse end (17.77 against 17.85)
  and worse at the conservative end (21.48 against 19.74); sFID lower for ours at both
  (76.2–76.3 against 78.0–78.4); precision higher, recall lower; R@1 lower by 0.05–0.07.
- Against Bifrost-1 as published: ours has lower FID (21.5 / 17.8 against 22.96) and sFID
  (76.2 against 84.6), lower R@1 (0.39 / 0.36 against 0.446).
- **No advantage of our head on captions at this scale** (118k images, one seed): parity or
  worse on FID, better on sFID, lower caption agreement.
- A fact about the R@1 axis that the reference rows show: real photographs score 0.377, the
  oracle 0.416, and FLUX alone — which ignores the image latents — 0.522. R@1 here rises as
  the bridge's latents constrain FLUX less, so above the real-image level it is not evidence
  of a better bridge. Our rows sit at the real-image level, the baseline's above the oracle.

**2. Full scale, final method at temperature 1.0** (`adarq_xfns_g2_b100`, seed 0): FID 9.88,
sFID 19.73, IS 187.8, P 0.865, R 0.507, top-1 0.803, FID vs val 10.56. The baseline's
noise-1.27 point: 11.14 / 20.00 / 189.3 / 0.864 / 0.461 / 0.795. By the letter of the
full-scale rule the two are not "matched" (top-1 differs by 0.008 > 0.005, in our favour; IS
by 1.5), and the baseline's top-1 (0.795) is still just below our range (0.803–0.875), so no
interpolation. As measured, ours is better or level on every metric: FID −1.26, sFID −0.27,
recall +0.046, top-1 +0.008, IS −1.5, precision level.

**3. Cross-family seeds: Qwen-3B reduced recipe, matched comparison on three seeds**
(baseline: guidance 2 + noise 1.27; ours interpolated in top-1 between temperature 0.75 and
1.0; the baseline's top-1 is inside our range on every seed).

| seed | baseline top-1 | baseline FID / sFID / R | ours interpolated FID / sFID / R | ΔFID | ΔsFID | ΔR |
|---|---|---|---|---|---|---|
| 0 | 0.790 | 24.37 / 54.33 / 0.280 | 22.39 / 53.70 / 0.310 | −1.99 | −0.62 | +0.030 |
| 1 | 0.779 | 24.18 / 54.10 / 0.278 | 21.32 / 53.07 / 0.327 | −2.86 | −1.03 | +0.049 |
| 2 | 0.788 | 24.26 / 54.12 / 0.291 | 21.46 / 52.89 / 0.341 | −2.80 | −1.23 | +0.050 |
| mean ± s.d. | | 24.27 ± 0.10 / 54.18 ± 0.13 | 21.72 ± 0.58 / 53.22 ± 0.43 | **−2.55 ± 0.49** | **−0.96 ± 0.31** | +0.043 ± 0.011 |

The margin repeats on every seed. Rows (top-1 / FID / sFID / R): seed 1 baseline 0.779 / 24.18
/ 54.10 / 0.278, ours 0.75 → 0.791 / 22.05 / 53.91 / 0.295, 1.0 → 0.769 / 20.66 / 52.31 /
0.357; seed 2 baseline 0.788 / 24.26 / 54.12 / 0.291, ours 0.75 → 0.798 / 22.44 / 53.73 / 0.319,
1.0 → 0.783 / 20.97 / 52.48 / 0.352. InternVL and SmolVLM seeds: in the three lanes (three
sampling now, 30 jobs pending); InternVL seed 1 temperature 0.75: 0.811 / 23.69 / 54.57 / 0.265.

### 2026-12-29 13:30 UTC: Bifrost-1's own text-to-image protocol; GenEval built and queued

**What Bifrost-1 reports (arXiv 2508.05954, Sec. 4 and Table 3).** On COCO one number: FID
on "30k randomly sampled images from MSCOCO validation set", called visual quality; prompt
following is measured on GenEval and DPG-Bench; original prompts, no rewriting; inference
defaults unchanged (28 FLUX steps, ControlNet scale 0.7, guidance 3.5); models trained on
9 M / 62 M BLIP3-o images (COCO is zero-shot): COCO FID 23.02 (3B), 34.35 (7B). No CLIP score.
- Already the same in our runs: the sampling defaults (our "as published" row), original
  captions, COCO FID for every row.
- Cannot be the same: the 30k set — a 30k validation sample is the 2014 split, most of which
  is inside COCO train2017 that we trained on; the only clean test images are val2017's
  5,000. And we train on COCO's 118k images, not on millions.
- Under their metric (COCO FID): Bifrost-1 as published 22.96; + guidance and noise 19.74 /
  17.85; ours (selected) 21.48 / 17.77. Our caption-retrieval column is our own addition; it
  stays in the record.

**GenEval (user: "Add GenEval").** Prompt following as in their paper, for both arms.
- `levelb/geneval_io.py`: prompt directory for the sampler (row r asks for prompt r // 4;
  2,212 rows), export of the sampled images into the evaluator's layout (every prompt four
  images, checked against the recorded prompts and the official metadata), and the
  evaluator's results as `samples_2212.geneval.metrics.json` (overall = mean of the six task
  accuracies; must agree with the official summary). `scripts/levelb/geneval_prompts.sbatch`,
  `scripts/levelb/geneval_score.sbatch` (official `evaluate_images.py` of the pinned,
  calibrated checkout from Level A: 0.804 on the released Bifrost-1 7B, paper 0.81).
- `sample.random_other_captions`: a prompt that occurs several times in the prompt set
  (GenEval: four times) is no longer drawn as its own guidance negative; without repeats the
  draw is unchanged (tested), so the COCO runs are unaffected.
- Checked here: on the official prompt file at the pinned commit (553 prompts; 100 position,
  100 colour attribution, 99 two objects, 94 colours, 80 single object, 80 counting) the
  export gives 553 folders / 2,212 PNGs with the official metadata, and the summary equals
  the official `summary_scores.py` on results in the evaluator's format. **Found before the
  cluster:** the evaluator's environment is Python 3.9 and the module used a 3.10 feature;
  fixed, guarded by a test, and all three steps were run under Python 3.9.25 with numpy
  1.24 / PIL 9.5 (identical output). Not checkable here: the evaluator itself and sampling
  on the real models (same sampler path as the COCO runs).
- Caveat stated in advance: images are 256 px and the models saw only COCO captions, so
  absolute scores will be far below the paper's (their models: millions of images, higher
  resolution); the comparison between arms is what counts. FLUX reads the prompt in both.

**Queued: `2026-12-29-ge-*`, 17 jobs (~10 GPU-hours):** the prompt directory, then for
eight rows sampling (553 × 4 images, seed 0, the row's exact COCO settings) and scoring:
Bifrost-1 as published; + guidance 2 + noise 0.62 / 1.21; ours selected (2-epoch) at 0.5 /
1.0; ours 8-epoch at 0.5 / 1.0; FLUX.1-dev alone.

**Decision 2026-12-29 (user): COCO stays untuned.** "Leave coco untuned we r already better
on their protocol." The text-to-image comparison is reported under Bifrost-1's own protocol
(default settings, COCO FID; GenEval pending), with the rows as they are; no sampling
settings are tuned on COCO for either arm. Under that protocol: Bifrost-1 as published FID
22.96 / sFID 84.62; ours (selected) 21.48 / 76.20 at temperature 0.5 and 17.77 / 76.31 at
1.0. The guidance + noise rows (our training-free fix: 19.74 / 17.85) and the
caption-retrieval column stay in the record.

**Decision 2026-12-29 (user): GenEval is the last experiment.** "Lets keep geneval as last
experiment. We r already better than baseline." Nothing further is queued after what is
running: GenEval (`2026-12-29-ge-*`, eight rows) and the cross-family seeds 1–2 for InternVL
and SmolVLM (`2026-12-29-xs-*`). When both are in, the experiments are closed and the
complete analysis follows (user, 12-17: "Once we have all results we will do complete
analysis").

**2026-12-29 16:45 UTC (status).** Runner alive, no failed job, disk 1,740 GB of 2,048 GB.
GenEval: prompt directory built (job 1513067); the two rows of our selected version are
sampling, six rows pending; no score yet. Cross-family seeds: InternVL seed 1 has the
baseline (top-1 0.808, FID 23.17, sFID 55.99, R 0.277) and ours at 0.75 (0.811 / 23.69 / 54.57 /
0.265), ours at 1.0 sampled and waiting for its score; SmolVLM seed 1 in progress.

### Results 2026-12-29 21:50 UTC: GenEval (all eight rows); InternVL seed 1

Runner alive, no failed job, disk 1,746 GB of 2,048 GB. All 17 GenEval jobs finished.

**GenEval** (official evaluator; 553 prompts × 4 images at 256 px, seed 0; each row with its
COCO sampling settings, untuned). COCO columns from the 5,000 val2017 captions.

| row | overall | single | two obj. | counting | colours | position | colour attr. | COCO FID | COCO sFID |
|---|---|---|---|---|---|---|---|---|---|
| FLUX.1-dev alone (reference) | 0.589 | 0.984 | 0.692 | 0.541 | 0.758 | 0.138 | 0.420 | 32.37 | 98.71 |
| **Bifrost-1 as published (baseline)** | **0.478** | 0.988 | 0.523 | 0.366 | 0.684 | 0.142 | 0.165 | 22.96 | 84.62 |
| Bifrost-1 + our fix (guidance 2, noise 0.62) | 0.470 | 0.975 | 0.465 | 0.353 | 0.702 | 0.155 | 0.168 | 19.74 | 77.98 |
| Bifrost-1 + our fix (guidance 2, noise 1.21) | 0.435 | 0.950 | 0.424 | 0.328 | 0.636 | 0.120 | 0.150 | 17.85 | 78.38 |
| ours, selected (2-epoch), temperature 0.5 | 0.414 | 0.966 | 0.482 | 0.269 | 0.540 | 0.110 | 0.117 | 21.48 | 76.20 |
| ours, selected (2-epoch), temperature 1.0 | 0.376 | 0.944 | 0.460 | 0.219 | 0.484 | 0.065 | 0.087 | 17.77 | 76.31 |
| ours, 8-epoch, temperature 0.5 | 0.408 | 0.956 | 0.439 | 0.300 | 0.572 | 0.083 | 0.098 | 21.43 | 76.05 |
| ours, 8-epoch, temperature 1.0 | 0.388 | 0.959 | 0.394 | 0.272 | 0.508 | 0.098 | 0.100 | 18.38 | 76.85 |

As measured:
- **On GenEval the baseline as published is ahead of our method: 0.478 against 0.414 (temperature
  0.5) and 0.376 (1.0)** — 0.06 to 0.10, well beyond the 0.02 we set as "level". The gap is in
  counting, colours, position and colour attribution; single objects are level, two objects
  slightly lower.
- Our training-free fix keeps the baseline's GenEval at the low noise dose (0.470) and loses
  0.04 at the high one (0.435).
- FLUX alone scores highest (0.589): as with the caption-retrieval measure, every bridge row
  follows the prompt less than FLUX does by itself, and the more the bridge's latents
  determine the image, the lower the score.
- So under Bifrost-1's own protocol the two measures disagree: ours is ahead on COCO FID
  (21.48 / 17.77 against 22.96) and sFID, and **behind on GenEval**. The statement "better than
  the baseline on their protocol" holds for COCO FID only.

**Cross-family, InternVL2.5-1B seed 1** (matched: ours interpolated at the baseline's top-1
0.808, inside our range 0.802–0.811): baseline 23.17 / 55.99 / R 0.277; ours 23.09 / 54.15 /
0.272 → ΔFID −0.08, ΔsFID −1.84, ΔR −0.005. Rows: ours 0.75 → 0.811 / 23.69 / 54.57 / 0.265;
1.0 → 0.802 / 22.06 / 53.44 / 0.285. With seed 0 (−1.13 / −2.95 / +0.013): **ΔFID −0.60 ± 0.74
(not separated from zero on two seeds), ΔsFID −2.39 ± 0.78.** Seed 2 and SmolVLM seeds 1–2
are running (18 jobs pending).

### Results 2026-12-30 07:00 UTC: cross-family seeds (SmolVLM seed 1; nearly complete)

Runner alive, no failed job, disk 1,753 GB of 2,048 GB. Two scoring jobs running, five jobs
pending; everything else of the last batch is finished.

**SmolVLM-500M seed 1** (matched at the baseline's top-1 0.799, inside our range 0.781–0.799):
baseline (guidance 2, noise 0.63) 27.19 / 63.21 / R 0.193; ours interpolated 23.26 / 56.14 /
0.256 → ΔFID −3.92, ΔsFID −7.07, ΔR +0.063. Rows: ours 0.75 → 0.799 / 23.29 / 56.19 / 0.255;
1.0 → 0.781 / 22.37 / 54.59 / 0.292.

| backbone | seeds | ΔFID | ΔsFID | ΔR |
|---|---|---|---|---|
| Qwen-3B (reduced) | 0, 1, 2 | −2.55 ± 0.49 | −0.96 ± 0.31 | +0.043 ± 0.011 |
| InternVL2.5-1B | 0, 1 | −0.60 ± 0.74 (−1.13, −0.08) | −2.39 ± 0.78 | +0.004 ± 0.012 |
| SmolVLM-500M | 0, 1 | −3.86 ± 0.09 (−3.80, −3.92) | −7.13 ± 0.09 | +0.067 ± 0.006 |

Seed 2 so far: InternVL baseline 0.800 / 23.16 / 56.56 / 0.275 and ours 0.75 → 0.814 / 23.62 /
54.95 / 0.274 (ours 1.0 being scored); SmolVLM baseline 0.800 / 26.91 / 63.50 / 0.212 (ours
0.75 being scored, 1.0 pending).

### 2026-12-30: why text-to-image goes wrong — first diagnosis from existing logs

User: "We need to fix text to image" / "Lets try to figure out the issue". No new run; read
from the shard metadata of finished runs. Every run of our method with guidance logs, per
decoding step and code level, KL(code distribution with the prompt ‖ with another prompt):
how many nats the prompt moves the code prediction. Weighted mean over the 64 steps, levels
1–4; H = entropy of the prompt-conditioned distribution.

| run | KL by level (nats) | level 1: first 8 steps / last 8 steps | H by level |
|---|---|---|---|
| ImageNet-1k full scale, class prompts | 0.28 0.25 0.33 0.36 | 0.61 / 0.26 | 2.40 2.36 2.44 2.45 |
| COCO val, ours 8-epoch | 0.11 0.09 0.12 0.14 | 0.46 / 0.08 | 2.33 2.31 2.31 2.28 |
| COCO val, ours 2-epoch (selected) | 0.06 0.04 0.06 0.07 | 0.37 / 0.03 | 2.76 2.95 3.00 3.02 |
| GenEval, ours 2-epoch (selected) | 0.04 0.04 0.05 0.06 | 0.28 / 0.02 | 2.90 3.02 3.09 3.14 |
| GenEval, ours 8-epoch | 0.12 0.11 0.15 0.16 | 0.38 / 0.10 | 2.36 2.31 2.33 2.28 |

**Finding 1 (measured): on captions our code head barely depends on the prompt.** A class
name moves a code prediction by ~0.3 nats; a COCO caption moves the selected model's by
~0.05 nats, a GenEval prompt by ~0.05, and in the last decoding steps by 0.02–0.03 — there
the codes follow the tokens already decoded, not the text. Guidance has nothing to amplify
(guided and unguided entropies are within 0.06 nats).
**Finding 2:** the model chosen on held-out loss (2 epochs) uses the text *less* than the
8-epoch one (0.06 against 0.11 nats). Two epochs from the ImageNet weights mostly taught the
branch what COCO images look like (hence the FID), not what a caption says.
**Not yet measured:** the same quantity for the regression baseline (its decoder does not
log it), i.e. whether it reads the text better or is equally weak and only hides it —
its averaged latents steer FLUX weakly, and FLUX follows the prompt by itself (GenEval 0.589
alone; the baseline loses GenEval as noise makes its latents more specific: 0.478 → 0.470 →
0.435). Supporting numbers on record: COCO training improved both arms little over their
ImageNet starting point on held-out captions (baseline MSE 1.78 → 1.68; our code CE 2.58 →
2.44).

### 2026-12-30: caption-swap check built and queued (user: "run the caption-swap check first")

Question: does each bridge read its prompt, and is the regression baseline better at it than
our head, or equally weak? (User's hypothesis: the weakness comes from the 118k-image
training set; Bifrost-1 trained on 9–62 M.)

`levelb/text_sensitivity.py`, `scripts/levelb/text_sensitivity.sbatch` (no image generated):
real images' latents are scored teacher-forced with fixed masks under (a) the image's own
caption, (b) another caption of the same image, (c) the captions of seven other images. Score
per image, on the masked tokens: the regression arm's MSE; our arm's cross-entropy of the
image's codes. Reported at mask ratio 1.0 (the prompt is all the model has) and 0.5: mean
score per prompt kind, wrong − right, and **identification** — how often the image's own
caption gets the best score among the 8 (chance 12.5%), the same question for both arms.
Tests (4): the per-image scores reproduce each arm's training loss (regression: upstream's
loss exactly at full mask; codes: `AdaRQHeads.loss` with varied depths); candidates never
include the image's own row or class; command line for both arms. The local test environment
was rebuilt after the session moved (torch 2.5.1, transformers 4.49.0, diffusers 0.33.1,
upstream at 3047de2).

Queued `2026-12-30-ts-*`, 10 jobs, ~2 GPU-hours, 2,000 images each:
- COCO held-out captions (never trained on): baseline `coco_bifrost_eq`; ours 2-epoch
  (`coco_adarq_xflow_e2`) and 8-epoch (`coco_adarq_xflow`); both arms with their ImageNet
  weights (what the bridges knew before caption training).
- COCO training captions, the three COCO-trained models (how much is memorised).
- Calibration on ImageNet held-out images with class names (wrong = another class's name),
  both ImageNet models: what a bridge that works scores on this test.
Reading, fixed now: if the baseline identifies held-out captions clearly better than our
head (say ≥ 10 points at mask ratio 1.0), our head/training is the weak part; if both are
near each other and far below the ImageNet calibration, the limit is what 118k captions teach
either arm (data), as the user expects.

### Results 2026-12-30 10:10 UTC: caption-swap check; InternVL seed 2

All ten `2026-12-30-ts-*` jobs finished (no failure). 2,000 images each; identification =
the image's own prompt gets the best score among 8 (chance 12.5%).

**Mask ratio 1.0 (nothing revealed: the prompt is all the model has).**

| model | data (rows) | score: right / wrong | wrong − right | identification |
|---|---|---|---|---|
| Bifrost-1, COCO-trained (`coco_bifrost_eq`) | COCO held-out | MSE 2.588 / 3.141 | +21.4% | **95.5%** |
| ours, 2-epoch (selected) | COCO held-out | CE 3.181 / 4.748 | +49.3% | **97.5%** |
| ours, 8-epoch | COCO held-out | CE 3.189 / 4.830 | +51.4% | **97.5%** |
| Bifrost-1, ImageNet weights only | COCO held-out | MSE 2.670 / 3.104 | +16.3% | 92.0% |
| ours, ImageNet weights only | COCO held-out | CE 3.327 / 4.606 | +38.5% | 96.0% |
| Bifrost-1, COCO-trained | COCO train | MSE 2.577 / 3.144 | +22.0% | 96.7% |
| ours, 2-epoch | COCO train | CE 3.177 / 4.768 | +50.1% | 98.0% |
| ours, 8-epoch | COCO train | CE 3.121 / 4.842 | +55.2% | 98.6% |
| Bifrost-1 (calibration) | ImageNet held-out, class names | MSE 2.834 / 3.647 | +28.7% | 94.6% |
| ours (calibration) | ImageNet held-out, class names | CE 3.142 / 5.133 | +63.4% | 98.0% |

Another caption of the same image scores like the image's own (differences ≤ 0.01).

**Mask ratio 0.5 (half of the image's tokens given).**

| model | data | wrong − right | identification |
|---|---|---|---|
| Bifrost-1, COCO-trained | COCO held-out | +0.1% | 17.4% |
| ours, 2-epoch | COCO held-out | +0.2% | 24.3% |
| ours, 8-epoch | COCO held-out | +0.3% | 19.8% |
| Bifrost-1 (calibration) | ImageNet held-out | +0.4% | 24.4% |
| ours (calibration) | ImageNet held-out | +3.7% | 52.6% |
| ours, 8-epoch | COCO **train** | +4.7% (CE right 1.08 against 2.68 held-out) | 68.4% |

**Outcome against the reading fixed beforehand: neither of the two expected cases.**
- **Both bridges read the gist of a caption, and ours at least as well as the baseline:**
  held-out captions are identified 95.5% (baseline) and 97.5% (ours) of the time, as high as
  the ImageNet calibration (94.6% / 98.0%). So our head is *not* the weaker reader, and the
  bridges are *not* text-blind at 118k images — even the ImageNet-only models, which never
  saw a caption, score 92% / 96%.
- **Once half of the image is given, the prompt hardly matters to either arm,** on COCO and
  on ImageNet alike. The small prompt effect I reported yesterday from the decoding logs
  (0.05 nats averaged over 64 steps, 0.02 in the last steps) is this: normal behaviour of the
  masked decoder, not a defect of our COCO models. **Yesterday's statement "our code head
  barely depends on the prompt" was an over-reading and is withdrawn.**
- **Memorisation is of images, not of captions:** with nothing revealed, training and
  held-out captions score the same for every model (e.g. 8-epoch: CE 3.12 / 3.19); with half
  revealed, the 8-epoch model recalls training images (CE 1.08 against 2.68). So my earlier
  explanation of the over-fitting ("a caption identifies its image") was also wrong: the
  branch memorises how to complete training images from their visible part.
- **What this test cannot see:** it separates captions of different scenes. GenEval's gap is
  in counting, colours, position and colour attribution — fine attributes inside one scene.
  Whether either bridge encodes those is not measured yet; the per-task GenEval pattern
  (single object level, attributes behind) and FLUX-alone scoring best still point to the
  bridge's latents fixing attributes that FLUX would get right from the text.

**Cross-family, InternVL2.5-1B seed 2:** baseline 0.800 / 23.16 / 56.56 / 0.275; ours
interpolated 22.16 / 53.91 / 0.287 → ΔFID −0.99, ΔsFID −2.65, ΔR +0.012 (ours 1.0 → 0.796 /
21.73 / 53.60 / 0.290). **InternVL on three seeds: ΔFID −0.73 ± 0.57 (−1.13, −0.08, −0.99),
ΔsFID −2.48 ± 0.57, ΔR +0.007 ± 0.010.** SmolVLM seed 2: ours at temperature 1.0 is sampling
(the last job); seeds 0–1: −3.86 ± 0.09 / −7.13 ± 0.09 / +0.067.

### 2026-12-30: attribute check queued (user: "run the attribute check")

`text_sensitivity --negatives colour | number | position`: the wrong prompts are the image's
own caption with one attribute word swapped ("a red bus" → "a blue bus"; "two dogs" → "three
dogs"; "left" ↔ "right"), on held-out COCO images that have a caption with exactly one such
word; identification among 8 (position: 2) then says whether the bridge encodes the
attribute, not just the scene. Whole words only; the caption's own word is never a swap
("grey" counts as gray). Tests (6 in the file) pass.
Queued `2026-12-30-attr-*`, 8 short jobs: colour, number, position × {Bifrost-1 baseline,
ours selected 2-epoch} on held-out captions, and colour on training captions for both.
Reading, fixed now: both arms near chance → neither bridge encodes the attribute (the image's
attributes then come from FLUX's text path where the bridge leaves room, and from the
bridge's arbitrary choice where it does not); the baseline clearly above ours → the head.

### Results 2026-12-30 12:40 UTC: attribute check (colour valid; number and position to be rerun); SmolVLM seed 2

All `2026-12-30-attr-*` jobs finished. **A bug of mine invalidates the number and position
runs:** the spelling rule "grey → gray" was applied to every attribute kind, so captions
with "grey" and no number / no left-right word were taken in and had "grey" replaced (the
position file's first example: "a grey cat …" → "a left cat …"). Colour is unaffected.
Fixed (the spelling table is per kind), with a test that every swap stays inside its own
kind; number and position requeued as `2026-12-30-attr2-*` (6 short jobs; position also on
training captions, where 2,000 examples exist against a few dozen held-out).

**Colour (valid), mask ratio 1.0, the image's own caption against 7 copies with another
colour word; chance 12.5%.**

| model | rows (n) | wrong − right | identification |
|---|---|---|---|
| Bifrost-1 baseline | COCO held-out (749) | +0.77% | 41.9% |
| ours, selected 2-epoch | COCO held-out (749) | +1.08% | 47.7% |
| Bifrost-1 baseline | COCO train (2,000) | +0.73% | 44.2% |
| ours, selected 2-epoch | COCO train (2,000) | +1.07% | 48.1% |

At mask ratio 0.5: 12.8–13.6% (chance) for both arms.
- Against the reading fixed beforehand: neither "both near chance" nor "baseline clearly
  above ours". **Both bridges encode colour, weakly and about equally** — the right colour
  wins among 8 for 42% (baseline) and 48% (ours), against 95.5% / 97.5% for the scene as a
  whole; swapping the colour changes the score by about 1%, another scene by 21–49%.
- Training captions are no better than held-out ones (44% / 48%): the weakness is not
  missing coverage of these images, the bridges simply bind colour words loosely.
- Our head is not behind the baseline here either.

**Cross-family, SmolVLM-500M seed 2:** baseline 0.800 / 26.91 / 63.50 / 0.212; ours
interpolated 23.16 / 56.12 / 0.269 → ΔFID −3.75, ΔsFID −7.39, ΔR +0.057. **Final 3-seed table
(matched class accuracy; ours minus Bifrost-1 + guidance + noise):**

| backbone | ΔFID | ΔsFID | ΔR |
|---|---|---|---|
| Qwen2.5-VL-3B (reduced recipe) | −2.55 ± 0.49 | −0.96 ± 0.31 | +0.043 ± 0.011 |
| InternVL2.5-1B | −0.73 ± 0.57 | −2.48 ± 0.57 | +0.007 ± 0.010 |
| SmolVLM-500M | −3.82 ± 0.09 | −7.22 ± 0.16 | +0.064 ± 0.007 |

The baseline's top-1 is inside our range on all nine (backbone, seed) pairs. The cross-family
seed runs are complete.

### Results 2026-12-30 14:00 UTC: attribute check, number and position (rerun after the fix)

All six `2026-12-30-attr2-*` jobs finished; the examples now swap a number or a left/right
word only (22 "grey" captions left the number set: 519 → 497). Mask ratio 1.0.

| attribute | rows (n) | chance | Bifrost-1 baseline | ours, selected 2-epoch |
|---|---|---|---|---|
| scene (other images' captions) | COCO held-out (2,000) | 12.5% | 95.5% | 97.5% |
| colour | COCO held-out (749) | 12.5% | 41.9% | 47.7% |
| colour | COCO train (2,000) | 12.5% | 44.2% | 48.1% |
| number | COCO held-out (497) | 12.5% | 50.5% | 48.1% |
| position (left ↔ right) | COCO train (1,571) | 50% | 53.9% | 54.7% |
| position (left ↔ right) | COCO held-out (21: too few) | 50% | 47.6% | 38.1% |

Swapping the word changes the score by about 1% (colour, number) and 0.1% (position);
another scene changes it by 21–49%.
**Summary of the diagnosis so far:** both bridges read the scene of a caption very well,
colour and number weakly, left/right not at all — and **the two arms are level on every
one of these**. Nothing here says our head reads prompts worse than the regression head.
The GenEval gap (0.478 against 0.414 / 0.376) therefore does not come from what the bridges
know; what differs is how much of the image each arm's output fixes before FLUX's own text
conditioning can act.

**Plan change (user, 12-30): "We need experiments to follow standard protocol, not [an]
invented one to favour us."** The COCO + BLIP3o-60k build was stopped before any file was
written. Proposed instead, awaiting the user's go: Bifrost-1's own text-to-image protocol at
reduced scale — pretraining on 500k images of BLIP3o-Pretrain-Long-Caption, instruction
tuning on BLIP3o-60k, the same fixed schedule for both arms, zero-shot COCO-30k FID, MJHQ-30K
FID, GenEval and DPG-Bench with default settings; ours at one setting fixed beforehand
(guidance 2, temperature 0.5). Checked: both datasets are on the Hub; BLIP3o-60k's
GenEval-style group (7,103 prompts) has no exact overlap with the 553 test prompts.

### 2026-12-30 15:50 UTC: standard text-to-image protocol, design and data stage (queued)

User (12-30): "Go ahead with the standard protocol at 500k". Fixed before any result:

- **Training data, both arms the same.** Pretraining: 500,000 image-caption pairs of
  `BLIP3o/BLIP3o-Pretrain-Long-Caption` (the set Bifrost-1 trains on; they use 9 M) — the
  first 18 / 8 / 26 archives of its three sources (SA-1B, JourneyDB, the third "shard"
  source), i.e. proportional to the sources' archive counts
  (`levelb/data_lists/blip3o_pre500k.txt`). Instruction tuning: `BLIP3o/BLIP3o-60k`
  **without its `mscoco_human` group** (`levelb/data_lists/blip3o_60k.txt`).
- **Why `mscoco_human` is left out (checked today):** all 8,604 of its captions are captions
  of COCO val2014 images (3,593 distinct images) — the set COCO-30k FID is measured on.
  Training on it would break the zero-shot test, for both arms alike.
- **GenEval:** BLIP3o-60k's `geneval_train` group (7,103 prompts) shares GenEval's templates;
  no prompt equals any of the 553 test prompts (checked on the caption list). The data script
  nevertheless drops any pair whose caption is a test prompt and records the count.
- **Prompt length.** The long captions average about 90–120 tokens (0.6% of a sample exceed
  168). The bridge's prompt limit was upstream's 60 ("only enough for imagenet"; their
  text-to-image script uses 300): now `LEVELB_MAX_SEQ_LEN`, **192 for this experiment**, both
  arms, training and sampling; recorded in each run's config and enforced at sampling. All
  earlier runs used 60 — no earlier COCO or GenEval prompt was truncated (longest 31 of the
  36 tokens that fit).
- **Test, zero-shot, as in the Bifrost-1 paper:** COCO-30k FID (val2014), MJHQ-30K FID,
  GenEval, DPG-Bench; default sampling settings (28 steps, ControlNet scale 0.7, FLUX
  guidance 3.5), no prompt rewriting. Baseline = Bifrost-1 as published; ours at one setting
  fixed now: bridge guidance 2, temperature 0.5. Nothing is selected on these benchmarks.
- **Disclosed differences from their paper:** 500k instead of 9 M pretraining images; 256 px;
  both arms start from their ImageNet weights; the 60k tuning stage (BLIP3-o's, not stated
  in the Bifrost-1 paper).
- The training schedule (same steps for both arms, no per-arm selection) is fixed and
  recorded before the first training job is queued.

Disk: the user removed the image files of all but 14 sample sets (273 → 25 GB); quota use
1,755 → 1,508 GB. Every score of the removed sets is in git.

Code: `levelb/precompute_wds.py` (archives → latents + captions, one archive at a time,
resumable, archive checksums recorded; images are not stored), `scripts/levelb/precompute_wds.sbatch`,
tests on small archives in the datasets' layout. Queued `2026-12-30-t2i-data-*` (7 jobs:
3 + 2 encode shards, 2 assemble).

### 2026-12-30 16:40 UTC: standard protocol, test sets built in code and queued

`levelb/t2i_evalsets.py` + `scripts/levelb/t2i_evalsets.sbatch` (queued as
`2026-12-30-t2i-evalsets`; downloads only, no model is run):
- **COCO-30k:** 30,000 of the 40,504 COCO val2014 images drawn with seed 0, one of each
  image's captions drawn with the same generator; FID reference = those 30,000 images
  (resize short side 256, centre crop). Bifrost-1: "30k randomly sampled images from MSCOCO
  validation set".
- **MJHQ-30K:** the benchmark's 30,000 prompts (`meta_data.json`), reference = its 30,000
  images at 256 px (the benchmark is defined at 1024 px; we generate at 256 — disclosed).
- **DPG-Bench:** 1,065 prompts × 4 images from the pinned ELLA checkout;
  `scripts/levelb/dpg_score.sbatch` writes each prompt's four images as one 2×2 grid and
  runs the Level A scorer unchanged with 256-px tiles (calibrated: SD v1.5, and Bifrost-1 7B
  77.88 against the paper's 77.67).
- `scripts/bench/adm_score.sbatch`: `REF=coco30k` / `REF=mjhq30k`, exactly 30,000 samples.
- GenEval: prompt directory and scorer exist from 12-29.

### 2026-12-30 16:55 UTC: standard protocol, training schedule (proposed; waits for the user's OK)

One schedule, fixed before any training, no per-arm choice of length or checkpoint; prompt
limit 192 tokens, batch 128, seed 0, the trainers' defaults otherwise (as the COCO runs).

| stage | data | steps | baseline (Bifrost-1) | ours |
|---|---|---|---|---|
| pretraining | 498,000 pretraining pairs | 2 epochs = 7,781 (warmup 400) | branch + head, from its ImageNet weights | branch + code head, from its ImageNet weights; targets = the ImageNet tokenizer's codes |
| tuning | BLIP3o-60k without `mscoco_human` | 3 epochs (≈ 1,200; warmup 100) | branch + head | branch + code head |
| head only | the pretraining pairs | 10,000 (lr 5e-4, warmup 1,000, EMA 0.9997) | its linear head | a new 2048 × 4 clean-target flow head |

Order: pretraining → head only → tuning for the baseline, so that its last stage is the
standard one (everything it trains, on the tuning set); pretraining → tuning → head only
for ours, because our flow head is always fit on the finished, frozen branch (as in every
experiment so far). Same data and the same number of steps per stage for both.
Expected cost at 192-token prompts (COCO runs: 2.0 s per step at 60 tokens): about 16
GPU-hours per arm. Then per evaluated row 66,472 images (30,000 + 30,000 + 2,212 + 4,260),
about 40 GPU-hours. Baseline as published and ours at guidance 2 / temperature 0.5: about
125 GPU-hours in all with scoring, results around 3 January.

### 2026-12-30 17:00 UTC: standard protocol, training queued (user: "Queue the training")

The schedule of 16:55 UTC, unchanged, as `2026-12-30-t2i-train-*` (6 jobs, each gated on its
data and on the stage before it):

| arm | stage 1 | stage 2 | stage 3 (final model) |
|---|---|---|---|
| baseline | `t2i_bifrost_pre` (pretraining) | `t2i_bifrost_eq` (head only) | `t2i_bifrost` (tuning on 60k) |
| ours | `t2i_adarq_pre` (pretraining) | `t2i_adarq_tuned` (tuning on 60k) | `t2i_adarq_xflow` (new flow head) |

All with `LEVELB_MAX_SEQ_LEN=192` and micro-batches of 16 instead of 32 (prompts are three
times as long; the update is the same full batch of 128, only memory changes). Held-out loss
is logged every 1,000 steps (pretraining) / 200 steps (tuning) for monitoring only; the
final checkpoint is used whatever it shows.

Local checks at the 192-token limit: both trainers run (caption tests). Two notes:
- The exact-resume test (a run stopped at step 3 and resumed must equal an uninterrupted
  one bit for bit) failed in two of three runs at 192 inside the whole test file and passed
  when run alone, at 192 and at 60; unexplained so far. It matters only if a training job is
  interrupted and resumed, and the time limits are set at twice the expected run time.
- The sampler tests could not run at 192 today (the Hub rate-limited this machine, so
  their small test pipeline could not be fetched). A 64-image sampling smoke test on the
  cluster comes before any evaluation job.

### Status 2026-12-30 17:15 UTC: data stage half done

- **BLIP3o-60k encoded** (jobs 1513245/46, 95 min): 50,344 pairs in the 10 archives
  (dalle3 5,334; geneval_train 7,101; human_gestures 9,807; journeyDB 9,357; object 2,892 +
  940; occupation 2,487 + 2,490; text 4,974 + 4,962). **11 pairs were dropped because their
  caption is a GenEval test prompt** — all in `object_2`; my check of the dataset's caption
  lists had covered `geneval_train` only, where there is none. Assembly is queued.
- **Pretraining set:** three encode jobs running at about 30 pairs/s; archives hold 11,183
  (SA), 9,999 (JourneyDB) and about 9,800 (third source) pairs, so the 52 archives hold
  about 536,000 — enough for the 500,000 cap. Expected to finish around 18:15 UTC.
- Training (6 jobs) and the test-set build are submitted and waiting on these.
- `scripts/levelb/consolidate_results.py`: reads `coco30k` / `mjhq30k` FID and DPG-Bench.
- Disk 1,543 GB.

### Status 2026-12-30 18:45 UTC: data and test sets complete, training running

- **Pretraining set** (`blip3o_pre500k`, jobs 1513247–49, 1513251): 500,000 pairs — 229,901
  from the third source (`webdataset_shard`), 190,114 SA-1B, 79,985 JourneyDB (46 / 38 /
  16%); 2,000 held out; none dropped. The 52 archives held more than needed, the last two
  were not used.
- **BLIP3o-60k** (`blip3o_60k`, job 1513250): 50,344 pairs, 1,000 held out, 11 dropped
  (GenEval test prompts, all in `object_2`). Tuning stage: 3 epochs = 1,155 steps.
- **Test sets** (job 1513252): `coco30k` 30,000, `mjhq30k` 30,000, `dpg_prompts` 4,260 rows;
  GenEval's 2,212 exist from 12-29.
- **Training started 18:11 UTC:** both pretraining jobs run at 0.23–0.24 steps/s (4.2 s per
  step, as estimated; no memory error at micro-batch 16), 7,780 steps → about 9 hours.
  First losses: baseline MSE 1.50–1.61, ours code CE 2.75–2.82, flow 1.11–1.14.
- Disk 1,654 GB.

### 2026-12-30 20:40 UTC: standard protocol, evaluation queued (user: "Queue all three rows")

Three rows, each on its own GPU as one sequential chain (`2026-12-30-t2i-eval-<row>-*`, 39
jobs): sampling check (64 images) → GenEval (2,212 images, score) → DPG-Bench (4,260,
score) → COCO-30k (3 × 10,000, score) → MJHQ-30K (3 × 10,000, score). Seed 0, 192-token
prompt limit, the ImageNet ControlNet and FLUX defaults (28 steps, scale 0.7, guidance 3.5).

| row | model | bridge sampling (fixed now) |
|---|---|---|
| `bifrost` | `t2i_bifrost` | as published: no guidance, no noise |
| `bifrost_g20_n48pct` | `t2i_bifrost` | our training-free fix: guidance 2 (random other prompt), token noise = 48% of the model's held-out RMS |
| `adarq_g2_b050` | `t2i_adarq_xflow` | guidance 2 (random other prompt), temperature 0.5, greedy codes |

- **The fix row's noise** is the lower dose of the COCO runs (48% of the held-out regression
  RMS; there 1.296 → 0.62). The baseline is not trained yet, so the sampling job derives it
  (`levelb/noise_dose.py`: 0.48 × the square root of the held-out MSE the final model logged
  at its last step, two decimals) and prints it. The higher dose (93%) is not run.
- Nothing is chosen on these benchmarks: one setting per row, stated here before any
  training has finished.
- Chains continue past a failed link except after the sampling check; a failed link is
  rerun, not replaced.
- Prompts longer than 168 tokens are cut (both arms, training and testing alike); this
  can touch the longest DPG-Bench prompts. Bifrost-1's own script allows 300.
- Cost, corrected: sampling uses the default 64 decoding steps, so with 192-token prompts
  I expect about 1.9 s (baseline), 2.6 s (fix) and 3.1 s (ours) per image, i.e. roughly
  35 + 48 + 57 = 140 GPU-hours of sampling (my estimate to the user was 120 in all). The
  rows run in parallel; ours ends last, around the night of 2 January.

### Status 2026-12-31 04:00 UTC: standard protocol, pretraining finished for both arms

Both pretraining stages finished at 02:59 UTC (7,780 steps, 8.8 h each, no failure).
Held-out loss on the 2,000 held-out pretraining pairs, every 1,000 steps:

| step | baseline MSE | ours code CE | ours flow |
|---|---|---|---|
| 1,000 | 1.524 | 2.652 | 1.097 |
| 2,000 | 1.513 | 2.622 | 1.091 |
| 3,000 | 1.501 | 2.600 | 1.088 |
| 4,000 | 1.492 | 2.586 | 1.085 |
| 5,000 | 1.484 | 2.573 | 1.082 |
| 6,000 | 1.476 | 2.560 | 1.079 |
| 7,000 | 1.468 | 2.548 | 1.077 |
| 7,780 | 1.465 | 2.542 | 1.075 |

Both still falling at the end; no sign of over-fitting (on COCO our code CE turned up after
two epochs). ImageNet tokenizer on the pretraining set: mean depth 2.66, residual RMS 1.343
(as fitted on ImageNet: 1.401).
Running now: baseline head-only stage (0.64 steps/s, about 4.3 h) and our tuning stage on
BLIP3o-60k (0.26 steps/s, about 1.2 h; held-out code CE 2.432 at step 200 on the 60k
held-out pairs). All 39 evaluation jobs are submitted and waiting. Disk 1,675 GB.

### Status 2026-12-31 09:00 UTC: baseline trained, its two rows sampling; our head stage ending

- **Baseline final model `t2i_bifrost`** (finished 08:45 UTC). Head-only stage: held-out MSE
  on the pretraining pairs 1.468 → 1.466 (pretraining ended at 1.465: the extra head-only
  steps changed nothing). Tuning on BLIP3o-60k: held-out MSE on the 60k pairs 1.260 (step
  800) → 1.253 → **1.249** (final), RMS 1.118.
- **Fix row's noise:** the job printed 0.54 (= 0.48 × 1.118), as the rule fixed yesterday.
- **Ours:** tuning stage finished 04:21 UTC, held-out on the 60k pairs: code CE 2.432 (step
  200) → 2.394 → **2.388**, flow 0.999. Head stage (`t2i_adarq_xflow`) at step 9,650 of
  10,000; at step 5,000 held-out flow loss 0.753 on the pretraining pairs (code CE of the
  tuned branch on those pairs 2.708; it was 2.542 before the tuning stage).
- **Sampling checks at 192-token prompts (64 images):** both baseline rows passed. Seconds
  per image: bridge 1.30 (as published) / 1.35 (fix), render 1.23 / 1.26 — the bridge costs
  the same with and without guidance, so the baseline rows take about 2.55 s per image, not
  the 1.9 s I assumed: about 47 GPU-hours each.
- GenEval sampling is running for both baseline rows. Disk 1,718 GB.

### Status 2026-12-31 09:45 UTC: all final models trained, all three rows sampling GenEval

- **Our final model `t2i_adarq_xflow`** finished 09:01 UTC: held-out flow loss on the
  pretraining pairs 0.753 (step 5,000) → **0.693** (final).
- Our sampling check passed (64 images, mean code depth 2.10): bridge 1.53 s, render 1.24 s
  per image, about 2.8 s in all (51 GPU-hours for the row; I had estimated 3.1 s).
- All six training jobs and all three sampling checks completed without a failure.
  Evaluation in all: about 145 GPU-hours. Disk 1,729 GB.

### Results 2026-12-31 10:45 UTC: standard protocol, GenEval, the two baseline rows

Zero-shot, 553 prompts × 4 images, official evaluator. Ours is still sampling.

| row | overall | single | two objects | counting | colours | position | colour attribution |
|---|---|---|---|---|---|---|---|
| Bifrost-1 as published (`t2i_bifrost`) | **0.737** | 0.991 | 0.828 | 0.603 | 0.771 | 0.698 | 0.532 |
| + our fix (guidance 2, noise 0.54) | **0.728** | 0.997 | 0.821 | 0.534 | 0.806 | 0.680 | 0.530 |

For scale: the COCO-trained baseline scored 0.478, FLUX alone 0.589; the Bifrost-1 paper
reports 0.61 for its 3B model (9 M pretraining images, no BLIP3o-60k stage). The tuning set
contains GenEval-style prompts (`geneval_train`), as stated in the design.

### Results 2026-12-31 11:50 UTC: standard protocol, GenEval, all three rows

Zero-shot, 553 prompts × 4 images, official evaluator, seed 0, one fixed setting per row.

| row | overall | single | two objects | counting | colours | position | colour attribution |
|---|---|---|---|---|---|---|---|
| Bifrost-1 as published | **0.737** | 0.991 | 0.828 | 0.603 | 0.771 | 0.698 | 0.532 |
| + our fix (guidance 2, noise 0.54) | **0.728** | 0.997 | 0.821 | 0.534 | 0.806 | 0.680 | 0.530 |
| ours (guidance 2, temperature 0.5) | **0.663** | 0.975 | 0.760 | 0.472 | 0.806 | 0.537 | 0.425 |

Ours is 0.075 below the baseline as published and 0.065 below the fix row; on the
COCO-trained models the gaps were 0.064 and 0.056. Level on colours; behind on position
(−0.16), counting (−0.13), colour attribution (−0.11) and two objects (−0.07).
DPG-Bench sampling is running for all three rows; COCO-30k and MJHQ-30K follow.

### Note 2026-12-31 11:55 UTC: what the GenEval run recorded about our decoding (no new job)

From `t2i_geneval_adarq_g2_b050_seed0/shard00of01.json` (2,212 images, 64 decoding steps):

- Both bridges add composition beyond the renderer: FLUX alone scored 0.589 (position 0.14);
  the baseline 0.737 (position 0.70), ours 0.663 (position 0.54).
- The fix row uses the same guidance as ours plus noise and loses 0.009, so neither guidance
  nor added randomness explains our gap; it lies in the code path or the residual head.
- Prompt influence on our codes, KL(prompt || other prompt) per code, by decoding step:
  4.07 nats at step 0, 1.29, 0.68, 0.41, below 0.10 from step 10, about 0.04 from step 30.
- Entropy of the code distributions we take the arg-max of: 2.3 to 3.2 nats (10 to 25
  equally likely codes of 1,024) at every step and level.
- Emitted depth: mean 2.16 (46% of patches stop at depth 1, 25% reach depth 4); the tokenizer
  gives 2.66 on the pretraining images.
- Not comparable with the baseline: the regression arm logs no such measure.
- Design asymmetry (mine): our residual head was fit on the pretraining pairs only, after the
  tuning stage, so it never saw BLIP3o-60k; the baseline's whole output path was tuned on it
  last. Untested as a cause.

Cause not established. Checks proposed to the user (not queued): the attribute probe on both
tuned models, and a decoding sweep for ours on GenEval-style validation prompts (GenEval's
generator with another seed, the 553 test prompts removed).

### Design 2026-12-31 12:00 UTC: text-to-image extension (prepared, NOT queued)

User: the GenEval gap (0.663 against 0.737) is too large; a fix must not invalidate earlier
results and must be a follow-up, a valid extension of the text-to-image experiment. So the
three pre-stated rows stay as they are, and the extension is one added row, labelled as made
after the first test result.

- **Extension: our residual head also sees the tuning set.** `t2i_adarq_xflow_t60k` = the
  head of `t2i_adarq_xflow` continued on BLIP3o-60k with the branch and the code head frozen,
  on the tuning stage's schedule (3 epochs = 1,155 steps, warmup 100, default learning rate,
  average 0.9997). Reason: in every earlier experiment the head was fit on all the data the
  model was trained on; in this run I fit it on the pretraining pairs only. Method, codes and
  sampling settings unchanged; no earlier result and no baseline row is affected.
- **Validation prompts** (`levelb/data_lists/geneval_val_metadata.jsonl`, committed):
  GenEval's own generator at the pinned commit, seed 44,
  160 per task; the first 100 two-object, 100 position and 100 colour-attribution prompts that
  are neither test prompts nor captions of the tuning set. Counting and colours cannot be
  validated this way: the tuning set contains all but 2 of 119 and 21 of 149 generated prompts
  (it covers nearly every such prompt outside the test set). 300 prompts × 4 images, official
  evaluator, score = mean of the three task accuracies.
- **Variants on the validation prompts** (seed 0, the rows' fixed settings): baseline as
  published; ours as evaluated; ours with the residual switched off (where does the
  composition sit?); ours with the continued head.
- **Rule, fixed now:** the extension row is run on the four test benchmarks only if the
  continued head beats ours-as-evaluated by at least 0.03 on the validation score. Otherwise
  it is recorded as a negative check and the GenEval gap is reported as it is.
- Requests prepared (ten, about 6 GPU-hours), to be pushed on the user's OK.
- Code: validation option of `scripts/levelb/geneval_prompts.sbatch` (refuses prompts shared
  with the test file), prompt count read from the prompt folder in `geneval_score.sbatch`,
  tests for both and for a second head stage (`test_flow_head.py`).

### 2026-12-31 12:05 UTC: text-to-image extension check queued (user: "Queue extension check")

Ten requests `2026-12-31-t2i-ext-*` as designed above: validation prompt folder, the head
continuation on BLIP3o-60k (`t2i_adarq_xflow_t60k`), and four validation variants (sample 1,200
images, score). They share the three GPUs with the running evaluation chains.

### Results 2026-12-31 16:20 UTC: standard protocol, DPG-Bench (baseline rows); extension progress

DPG-Bench, 1,065 prompts × 4 images as 2×2 grids of 256-px tiles, ELLA's scorer (1,064 grids
scored). Ours is being scored.

| row | DPG-Bench |
|---|---|
| Bifrost-1 as published | **80.01** |
| + our fix (guidance 2, noise 0.54) | **80.36** |

(The Bifrost-1 paper reports 77.67 for its 7B model at 512 px; not the same setting.)

Extension check: validation prompt folder built (300 × 4, disjoint from the test prompts). Head
continuation on BLIP3o-60k finished (`t2i_adarq_xflow_t60k`, 1,155 steps, 33 min): held-out
flow loss on the 60k held-out pairs 0.639 (step 200) → 0.630 → 0.622 → 0.615 → 0.610 →
**0.607**; code CE unchanged at 2.388 (frozen). The value before the continuation was not
logged. Validation samples done for baseline, ours and ours without residual; the continued
head is sampling; scores pending. COCO-30k sampling has started for the baseline row.
Disk 1,744 GB.

### Results 2026-12-31 19:30 UTC: DPG-Bench (all rows); extension validation (3 of 4 variants)

**DPG-Bench** (test; 1,064 grids of 256-px tiles):

| row | GenEval | DPG-Bench |
|---|---|---|
| Bifrost-1 as published | 0.737 | 80.01 |
| + our fix (guidance 2, noise 0.54) | 0.728 | 80.36 |
| ours (guidance 2, temperature 0.5) | 0.663 | **80.52** |

**Extension check, validation prompts** (300 unseen prompts × 4 images; not a test result):

| variant | score | two objects | position | colour attribution |
|---|---|---|---|---|
| Bifrost-1 as published | 0.740 | 0.902 | 0.757 | 0.560 |
| ours as evaluated | 0.586 | 0.770 | 0.557 | 0.430 |
| ours, residual switched off | 0.508 | 0.693 | 0.463 | 0.367 |
| ours, head continued on the tuning set | pending | | | |

- The same three tasks on the test set: baseline 0.686, ours 0.574 (gap 0.112; here 0.154).
- Switching the residual off lowers our score by 0.078: the residual head adds to
  composition; the codes alone are 0.23 below the baseline.
- The continued head's images are sampled; its scoring job waits for a GPU (all three are
  on COCO-30k parts until about 23:20 UTC). The rule needs ≥ 0.616 for it to go to the test.
- COCO-30k sampling runs for all three rows. Disk 1,749 GB.

### Results 2027-01-01 00:15 UTC: extension check complete — the continued head passes the rule

Validation prompts (300 unseen prompts × 4 images, official evaluator; not a test result):

| variant | score | two objects | position | colour attribution |
|---|---|---|---|---|
| Bifrost-1 as published | 0.740 | 0.902 | 0.757 | 0.560 |
| ours as evaluated | 0.586 | 0.770 | 0.557 | 0.430 |
| ours, residual switched off | 0.508 | 0.693 | 0.463 | 0.367 |
| ours, head continued on the tuning set | **0.661** | 0.875 | 0.568 | 0.540 |

- The continued head is +0.075 over ours as evaluated; the rule asked for +0.03. Gap to the
  baseline 0.154 → 0.079.
- Two objects (−0.03) and colour attribution (−0.02) are now close to the baseline; position
  did not move (0.557 → 0.568, baseline 0.757) and is the whole remaining gap here.
- Counting and colours are not in the validation set.
- Test runs of the extension row (`t2i_adarq_xflow_t60k`, same sampling settings, 12 requests
  `2027-01-01-t2i-exttest-*`, about 51 GPU-hours) are prepared, not queued: they wait for
  the user's OK.
- Main rows: the baseline's first COCO-30k part finished (7.1 h); all three rows sampling.

### Status 2027-01-01 08:00 UTC: COCO-30k sampling on schedule

No failed job. COCO-30k parts (10,000 images each): baseline 2 of 3 done (7.1 and 7.3 h),
fix row 2 of 3 done (7.2 h each), ours 1 of 3 done (7.8 h), second part ending. Scores expected
between 15:30 and 17:30 UTC; MJHQ-30K follows. Disk 1,758 GB. The extension row's test runs
still wait for the user's OK.

### 2027-01-01 09:50 UTC: extension row queued on the four test benchmarks (user: "Queue extension test")

Row `adarq_t60k_g2_b050` = `t2i_adarq_xflow_t60k` (our model with the residual head continued
on the tuning set), sampling settings identical to our main row (guidance 2, temperature 0.5,
greedy codes, seed 0, 192-token prompts). Twelve requests `2027-01-01-t2i-exttest-*` as one
chain: GenEval → DPG-Bench → COCO-30k (3 parts) → MJHQ-30K (3 parts), each scored. About 51
GPU-hours, sharing the three GPUs with the main rows. Reported as an added row, labelled as
made after the first test result and selected on the validation prompts (0.661 against 0.586).
The validation check showed no gain on position, so the GenEval gap is not expected to close
fully.

### Results 2027-01-01 17:30 UTC: extension row on GenEval (test); first COCO-30k score

**GenEval, test set** (553 prompts × 4 images, official evaluator):

| row | overall | single | two objects | counting | colours | position | colour attribution |
|---|---|---|---|---|---|---|---|
| Bifrost-1 as published | 0.737 | 0.991 | 0.828 | 0.603 | 0.771 | 0.698 | 0.532 |
| + our fix (guidance 2, noise 0.54) | 0.728 | 0.997 | 0.821 | 0.534 | 0.806 | 0.680 | 0.530 |
| ours, as pre-stated | 0.663 | 0.975 | 0.760 | 0.472 | 0.806 | 0.537 | 0.425 |
| ours, extension (head continued on the tuning set) | **0.710** | 0.984 | 0.848 | 0.544 | 0.803 | 0.603 | 0.477 |

The extension row is +0.047 over our pre-stated row; 0.027 below the baseline as published
and 0.018 below the fix row. Against the baseline: ahead on two objects (+0.020) and colours
(+0.032), behind on position (−0.095), counting (−0.059), colour attribution (−0.055).

**COCO-30k, test** (30,000 val2014 captions, zero-shot, 256 px; reference = the same 30,000
images): baseline as published **FID 24.29**, sFID 47.48, IS 40.09, precision 0.713, recall
0.276. The fix row and our row are being scored. MJHQ-30K sampling has started for the
baseline. No failed job. Disk 1,762 GB.

### Results 2027-01-01 21:00 UTC: standard protocol, COCO-30k (test), the three pre-stated rows

Zero-shot, 30,000 val2014 captions, seed 0, 256 px; reference = the same 30,000 images.

| row | FID | sFID | IS | precision | recall |
|---|---|---|---|---|---|
| Bifrost-1 as published | 24.29 | 47.48 | 40.09 | 0.713 | 0.276 |
| + our fix (guidance 2, noise 0.54) | 20.02 | 32.84 | 40.77 | 0.711 | 0.343 |
| ours (guidance 2, temperature 0.5) | **12.26** | **20.50** | 39.63 | 0.678 | **0.447** |

Ours against the baseline as published: FID −12.03, sFID −26.98, recall +0.171, precision
−0.036, IS −0.46. Against the fix row: FID −7.76, sFID −12.34, recall +0.105.
(Bifrost-1's paper: COCO-30k FID 23.02 for its 3B model, at its own resolution and data.)

Running: MJHQ-30K part 1 for the baseline and the fix row; the extension row's DPG-Bench
images; our MJHQ-30K waits for a GPU (four chains on three GPUs). No failed job. Disk 1,765 GB.

### Status 2027-01-02 08:00 UTC: the cluster runner has not reported since 23:09 UTC on 1 January

- Last runner commit: 00:09 cluster time on 2 January. Nothing since (9 hours); normally
  there is a heartbeat every hour. All remaining jobs were already submitted to SLURM, so they
  keep running; only collection and reporting are stalled until the runner is restarted on
  vhpc01 (`ops/README.md`).
- State at the last report: MJHQ-30K part 1 running for the baseline (6.1 h in) and the fix
  row (4.6 h in); our MJHQ-30K part 1 and the extension's DPG-Bench scoring were waiting with
  reason "Priority" (another user's jobs held the third H200; SLURM's start estimates were
  10:02 and 10:32 UTC on 2 January). No failed job. Disk 1,765 GB.
- No new score since the COCO-30k table.
