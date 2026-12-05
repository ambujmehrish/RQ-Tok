# Experiment plan for the paper, mapped onto Bifrost-1's experiments

Status 2026-12-05. Nothing in this document is queued. Source: Bifrost-1 (arXiv 2508.05954),
sections 4–5 and appendix read in full; the method sections were read earlier in the project.
Costs are measured on our H200 runs: 10,000 ImageNet images through the full pipeline take
5.3–6 h; branch training runs at 0.40 steps/s (16 epochs = 4.6 days); head-only training at
0.69 steps/s.

## 1. What Bifrost-1 reports, and what we owe for each

| Bifrost-1 experiment | what it shows | our status | what is needed |
|---|---|---|---|
| **Table 1**, ImageNet 256, 10K images, FID / sFID / IS; branch 16 epochs, ControlNet 2 epochs | their design vs four alternatives (query tokens, SigLIP, VAE, cross-attention) | head-to-head done on one seed: 14.3 / 20.5–20.7 / 255–263 vs reproduction 16.99 / 28.27 / 270.2 | seeds 1–2 (ours and the strengthened baseline); equal-budget control (section 2) |
| **Table 4**, decoding steps 64 → 1: clock time, FID, sFID, IS | MLLM decoding is cheap and robust down to 8 steps | not run; our decoders reveal one token per step only | code for fewer steps, then both arms at 16 / 8 / 4 / 1 with timing |
| **Table 3**, text-to-image: COCO-30k FID, MJHQ-30k FID, GenEval, DPG-Bench; 3B trained on 9M images, 7B on 62M (16 GB200) | competitive open-prompt generation | scorers built and calibrated; released 7B checkpoint reproduced (GenEval 0.804 vs 0.81, DPG 77.88 vs 77.67); no head-to-head | both arms trained on the same text-image data at a scale we can afford (section 4) |
| **Table 2**, understanding benchmarks | the frozen MLLM keeps its scores | identical by construction for both arms (MLLM frozen, same weights) | one sentence; no experiment |
| **Fig. 4–6**, reconstruction vs number of tokens; ControlNet vs other models | a property of the renderer | the renderer is shared and unchanged | nothing; our analogue (real latents vs their codes at depth 1 / 2 / 4) already exists |

Their other Table 1 rows are their own ablations and are quoted from the paper, not rerun.
Table rows for Bifrost-1 are given twice, "paper" and "our reproduction", never mixed.

## 2. Group A — the main ImageNet claim (must have)

A1. **Seeds 1 and 2** on the test protocol: full-width head at residual temperature 0.25 and
0 (4 runs), Bifrost-1 + guidance 2 + noise 0.33 (2 runs). Bifrost-1 itself has 3 seeds.
About 34 GPU-hours. Decides whether the margin over the strengthened baseline is real.

A2. **Equal-budget control.** The full-width head got 30,000 extra head-only steps on top of
the 16-epoch branch; Bifrost-1 got none. Two ways to close this:
- cheap: Bifrost-1's own head trained 30,000 more steps on its frozen branch, then test
  seed 0 (about 11 h + 6 h). Expected to change little; it removes the objection.
- clean: AdaRQ-Flow with the final head and loss trained **once, from scratch, 16 epochs**,
  exactly Bifrost-1's budget (4.6 days on one H200), then 3 test seeds. This is the method
  as the paper would describe it, with no two-stage history. It is the long pole, so it
  should start early if we want it.

A2b. **Same-capacity control** (added 2026-12-05; code built, not queued). Bifrost-1's
frozen branch with our flow-head network as a 105.4 M regression head (`levelb/wide_head.py`),
30,000 head-only steps, then the test protocol plain and with guidance 2 + noise 0.33: about
12 h training + 2 x 6 h. This is the control that separates "codes + flow" from "a bigger
head"; if it matches our numbers, the method claim falls.

A3. **Ablation table on test (seed 0).** Existing rows: default sampler, greedy codes,
+ guidance, narrow head at temperature 0, full-width head at temperature 0 / 0.25. Missing:
- full-width head, no guidance; full-width head, plain sampling (temperature 1): 2 sampling
  runs, about 11 h;
- full-width head trained without the semantic term; clean-target head at width 1,024 (to
  separate "predict the clean residual" from "width"): 2 head trainings of 11 h + 2 test runs.

A4. **Analysis figures from data we already have:** the rank defect of the copied flow head;
IS decomposition; "Bifrost-1 is more class-typical than real images"; the IS–FID line with
every variant. One extra baseline point on test (Bifrost-1 + noise 0.33, no guidance) would
complete the line.

## 3. Group B — decoding steps and cost (Bifrost-1's Table 4; needed for any efficiency claim)

B1. Code: reveal several tokens per step in both decoders (the cosine schedule already
exists upstream); unit tests that 64 steps reproduce today's outputs exactly.
B2. Runs: both arms at 16 / 8 / 4 / 1 steps, 10,000 images each, with wall-clock time per
image for the MLLM part and the whole pipeline: 8 runs, about 44 GPU-hours (fewer if 16 and
8 behave like 64, as in their table).
B3. Cost accounting at 64 steps: MLLM passes, flow evaluations (temperature 0: one batch of
4; temperature 0.25: 32 steps), head parameters (105 M vs 4 M), seconds per image.

Honest expectation: we do not know whether we are cheaper or more robust than Bifrost-1 at
few steps. Guidance costs us a second MLLM pass (their released code also runs two). If the
table shows no advantage, the paper makes no efficiency claim.

## 4. Group C — text-to-image (Bifrost-1's Table 3; the largest missing piece)

Their 3B row (9M images): COCO FID 23.02, MJHQ FID 15.24, GenEval 0.61, DPG-Bench 76.41.
No 3B checkpoint or training code is released, so a head-to-head means training both arms.

- Data: BLIP3o-Pretrain-Long-Caption (their source). Latents cannot be precomputed at this
  scale (9M images would need 2.4 TB), so images are encoded online.
- Scale options, both arms on identical data and steps, 64 tokens, the shared ControlNet:
  - 3M images: about 23,000 steps, 16–20 h per arm;
  - 9M images (their budget): about 70,000 steps, 2–2.5 days per arm.
- Evaluation per arm: GenEval + DPG-Bench (6,500 images, about 3.5 h; scorers ready);
  MJHQ-30k FID (30,000 images, about 16 h); COCO-30k FID optional (another 16 h).
- To be fixed before training: the tokenizer is refit on these latents; guidance uses
  another prompt from the batch as the negative; the semantic term either keeps the ImageNet
  probe as a fixed weighting or is dropped.

Risks: dataset download and disk on the cluster (not checked); our ControlNet saw ImageNet
only, so absolute numbers will sit below their table and only the head-to-head is
meaningful; this needs a new data pipeline, a few days of engineering before any GPU time.

## 5. Suggested order

1. A1 now (34 h).
2. In parallel: B1 code and the Group C data check (no GPU).
3. If A1 holds: start the from-scratch 16-epoch run (A2, clean) on one H200; use the other
   nodes for A3 and B2.
4. Group C at 3M images once the pipeline is tested; 9M only if time remains.

Total if everything is run: roughly 350 GPU-hours, about two weeks on one H200 or one week
on three.

## 6. Decisions needed from the user

1. Queue A1 (six runs)?
2. A2: cheap control only, or also the from-scratch 16-epoch run?
3. Group C: 3M or 9M images, and is there disk and network on the cluster for the dataset?
4. Headline setting: temperature 0.25 was declared primary; temperature 0 is cheaper and
   scored higher on IS. Both stay in the table; one must be named as the method's default.
