# Text-to-image: plan for the Bifrost-1 Table 3 comparison

Status 2026-12-10. Scoping only; nothing is built or queued. Winning and losing are decided on
the benchmarks' official test sets; tuning uses a held-out validation set only.

## 1. What exists

**Bifrost-1's Table 3** (3B trained on 9M images, 7B on 62M, 16 GB200): COCO-30k FID, MJHQ-30k
FID, GenEval, DPG-Bench. 3B row: 23.02 / 15.24 / 0.61 / 76.41; 7B row: 34.35 / 16.21 / 0.81 /
77.67.

**Released:** the 7B model only (`hanlincs/Bifrost-1`): Qwen2.5-VL-7B branch with the linear
head (latent width 3584, 256 tokens at 448 px) and its FLUX ControlNet (4 double + 1 single
blocks), plus inference code. No training code, no 3B checkpoint. Its `trainer_state.json`
shows the last stage was 10,000 steps at constant lr 5e-4 on about 80k images (306 steps per
epoch, 16 per device), i.e. an instruction-tuning stage like BLIP3o's.

**Ours already:** Level A reproduced the released checkpoint on both prompt-following
benchmarks with calibrated scorers: GenEval 0.804 (paper 0.81), DPG-Bench 77.88 (paper 77.67).

**Data:** `BLIP3o/BLIP3o-Pretrain-Long-Caption`, 27.2M images with ~120-token captions,
WebDataset, about 50 KB per image (1M images ≈ 50 GB). Apache-2.0.

**Cost of evaluation** (FLUX + ControlNet ≈ 15 s per 512 px image on one GPU, Bifrost-1 §5.4):
GenEval 553 × 4 = 2,212 images ≈ 9 h; DPG-Bench 1,065 × 4 = 4,260 images ≈ 18 h; COCO-30k or
MJHQ-30k ≈ 125 h each. The two 30k FIDs cost more than all the training below; options: a
fixed 5k-prompt subset of each (≈ 21 h, reported as such), or skip them.

## 2. Two designs

### A. Head swap on the released 7B Bifrost-1 (recommended to pilot first)

Keep Bifrost-1's released branch, ControlNet and FLUX settings exactly; train only the AdaRQ
heads (codes + full-width clean-target flow) on the frozen branch's hidden states. Compare
with the released model and with its equal-budget control (linear head trained the same
number of extra steps).

- For: follows the published recipe literally (their ControlNet, their branch, their decoding);
  baseline numbers already reproduced; cheapest by far: one head training per arm, no branch or
  ControlNet training.
- Against: on ImageNet our branch was trained with our loss for 16 epochs and only the head was
  retrained; whether codes + flow help on a branch trained for a linear MSE head is untested.
  It also invites "the gain comes from Bifrost's branch" (though both arms share it).
- Needs: Stage-0 tokenizer refit on 7B latents (3584-d, 256 tokens; fit on ~100k images);
  head training with online latent extraction (no precompute: 1.8 MB per image); a T2I sampler
  (256 tokens, upstream's cosine schedule; guidance with another prompt as the negative);
  validation on held-out BLIP3o captions (FID + CLIP score on 2k) for tuning.
- Compute (estimates): tokenizer ~4 h; head training ~1–2 days for 30k steps (7B forward
  without gradients each step; speed to be measured); GenEval + DPG ≈ 27 h per arm.

**Cheap gate before building A (ImageNet, existing code, ~1 day):** train our full-width head
on the frozen **Bifrost-1** 3B branch (`branch_bifrost`), 30k steps, then validation sampling.
If it matches our head on our own branch (val IS ≈ 270, top-1 ≈ 0.88), design A is sound and
we learn that the branch training is not needed. If it falls short, A is not worth building.

### B. Train both arms from scratch at 3B on BLIP3o data (Table 3's 3B row)

Both arms trained identically on the same images (64 tokens, 2048-d latents, as on ImageNet),
with one ControlNet trained once on real latents of that data and shared.

- For: the same setting as our ImageNet result (branch trained with our loss); no dependence on
  Bifrost's released weights.
- Against: our Bifrost-1 3B number is our own reproduction (no checkpoint to check against);
  much more compute: ControlNet training on T2I data, two branch trainings, tokenizer.
- Compute (estimates): data 3M images (150 GB); ControlNet ~2 days; each branch ~1.5–2 days
  (3M images at batch 128 ≈ 23k steps, 0.4 steps/s plus online encoding); our head 11 h;
  evaluation as above. About 7–9 GPU-days, plus 3–4 days of engineering.

## 3. Recommendation

Run the ImageNet gate now (no new code). If it passes, build A: it is the cheapest route to a
Table 3 row, uses only published Bifrost-1 artefacts, and the head is the part we changed.
Keep B as the fallback if the gate fails or reviewers' concern about the shared branch matters
more than compute.

## 4. Needed from the user

1. Design A, B, or A gated by the ImageNet pilot?
2. Disk and network on the cluster: room for 50–150 GB of BLIP3o shards, and download speed
   from huggingface.co on a compute node.
3. COCO-30k / MJHQ-30k: 5k-prompt subsets, full 30k, or skip.
