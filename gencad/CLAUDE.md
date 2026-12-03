# GenCAD multimodal: handoff notes for Claude Code

Goal: (1) replicate GenCAD (image → CAD, https://github.com/ferdous-alam/GenCAD), then (2) condition it on text
and images by hooking in pretrained encoders. Read `MULTIMODAL.md` for the design, the full plan and the risks.

## Layout: run `./setup.sh` first
Upstream GenCAD has no license, so it is **not committed** here. `./setup.sh` clones it into `upstream/` at a
pinned commit, applies `patches/train_gencad.patch` (CLI overrides for epochs/bs/lr/steps/img_type), and symlinks
its files (`cadlib/`, `model/`, `config/`, `utils/`, `trainer/`, `data/`, `train_gencad.py`, ...) into this folder.
Those symlinks and `upstream/` are gitignored. Run every command **from this `gencad/` folder**.

Tracked here (ours): `mm/`, `scripts/`, `jobs/`, `tests/`, `train_mm_prior.py`, `eval_mm.py`, `infer_mm.py`,
`patches/`, `setup.sh`. To change upstream code, edit it in `upstream/`, then regenerate the patch:
`git -C upstream diff > patches/<name>.patch`, and make `setup.sh` apply it.

## State (2026-10-12, second session)
- Local: `pip install torch torchvision -r jobs/requirements-job.txt && ./setup.sh`; tests pass (9, CPU). GPU
  `test` stage passes on a T4 with the real SigLIP2/Qwen3 encoders.
- Bucket `mszarski/gencad-work` holds: `data/{cad_vec,images,sketches}.tar`, split JSONs, `text_index.json`
  (Text2CAD v1.1, 98.6% of train uids), all 7 released checkpoints in `ckpt/`,
  `emb/{cad_latents,cond_ccip_image,cond_image,cond_text}.h5` (168,674 uids; text = 6 levels: abstract,
  beginner, intermediate, expert, description, keywords), and `results/<run>/{last.pt,log.jsonl,eval*.json}`.
- All priors: 200k steps, ~1.5 h on one A100. Pull results with
  `hf buckets cp hf://buckets/mszarski/gencad-work/results/<run>/eval.json <local>`.

### Results: 2000 test samples, guidance w=2 unless noted
| row | cos | R@1 | R@10 | acc_cmd | acc_param |
|---|---|---|---|---|---|
| csr_recon (upper bound) | 1.000 | 1.000 | 1.000 | 0.918 | 0.957 |
| gencad_dp (released, sketch) | 0.535 | 0.220 | 0.421 | 0.599 | 0.659 |
| upstream inference code, sketch input (`RUN=upstream jobs/launch.sh upstream`) | 0.534 | 0.227 | 0.424 | 0.597 | 0.660 |
| upstream inference code, RGB render input (what `inference_gencad.py` does) | 0.511 | 0.188 | 0.384 | 0.589 | 0.647 |
| mm_ccip: ccip_image (GenCAD features, new denoiser) | 0.641 | 0.461 | 0.637 | 0.666 | 0.748 |
| mm_img: image (SigLIP2) | 0.635 | 0.448 | 0.603 | 0.671 | 0.743 |
| mm_v1: image | 0.626 | 0.435 | 0.599 | 0.665 | 0.740 |
| mm_v1: text, random level | 0.490 | 0.162 | 0.311 | 0.557 | 0.634 |
| mm_v1: text, abstract / beginner / intermediate / expert | 0.438 / 0.515 / 0.550 / 0.570 | 0.100 / 0.203 / 0.245 / 0.254 | 0.201 / 0.360 / 0.447 / 0.478 | 0.498 / 0.576 / 0.616 / 0.650 | 0.614 / 0.633 / 0.651 / 0.671 |
| mm_v1: image+text, random level | 0.647 | 0.468 | 0.645 | 0.681 | 0.751 |
| mm_v1: image+text, expert | 0.666 | 0.503 | 0.693 | 0.695 | 0.759 |

Takeaways: our harness reproduces the released GenCAD pipeline (upstream's own inference code on the same
sketch inputs gives the same numbers within sampling noise; on RGB renders it is a bit worse). The gain over GenCAD comes from the new denoiser/training (mm_ccip ≈ mm_img), not SigLIP2. Text
helps on top of an image; more detailed prompts help more; expert text alone beats GenCAD's image prior on
acc_cmd. w=3 ≈ w=2 everywhere, w=1 a bit lower. Per-level evals: `eval_mm.py --text_level <level>`.

### Visual check (`OCC=1 RUN=visual_v1 jobs/launch.sh visual`, grids in bucket `results/visual_v1/`)
12 random test uids + 6 free-form prompts, guidance 2. Valid solids: gt 12, gencad 9, image 10, text:beginner 12,
text:expert 11, image+text:expert 10; prompts 18/18. Simple parts (plates, cylinders, pegged plates, frames) come
out right under every condition. Text recovers detailed parts (holed brackets) that image-only and GenCAD miss,
but text gets proportions wrong (boxes come out as cubes or tall blocks); the image fixes proportions.
image+text sometimes fragments a part that text alone gets right. Prompts: washer, hex nut, cylinder with a
concentric hole are clean; "plate with four holes" and "stepped shaft" are partial; "L-bracket" comes out as
disconnected plates.

### Skewed rectangles (`scripts/diagnose_rectangles.py`, report in bucket `results/rect/report.json`)
300 test models whose GT is one axis-aligned rectangle extrude (SOL, 4 lines, Ext), one sample each:
rectangle / skewed quad / other program = csr_recon 100/0/0, gencad 91.3/4.0/4.7, mm_v1 image 98.3/1.7/0,
mm_v1 image+expert 97.3/2.7/0, mm_v1 expert 98.0/2.0/0, mm_ccip 97.7/2.0/0.3, mm_img 96.0/3.0/1.0 (%).
Mechanism (from the visual-check trapezoid, uid 0068/00682829, 8 seeds): the image alone is ambiguous about the
plate's width, so mm_v1:image samples land on two modes (x=211, the GT, or x=169). The CSR decoder picks every
corner coordinate as an independent argmax token, so a latent between the modes gives corner 1 x=211 and corner
2 x=169: a trapezoid (3/8 seeds). Nothing in decoding ties consecutive corners together. Adding expert text
removes the ambiguity (8/8 exact). Fix ideas: snap near-axis-aligned edges after decoding, decode several samples
and keep the one whose render best matches the input, or constrained decoding.

### Best-of-N (`--best_of N`; `mm/rerank.py`)
Samples N latents, decodes each, re-encodes the decoded program with the CSR encoder and keeps the one the
prior's contrastive head (`MultiCondDiffusionPrior.score`) rates closest to the condition. On the 2000 test
samples, mm_v1 at w=2 (text = expert), single sample -> best-of-8: image R@1 0.435 -> 0.433, acc_cmd 0.665 ->
0.668; text R@1 0.254 -> 0.269, acc_cmd 0.650 -> 0.662; image+text R@1 0.503 -> 0.515, acc_cmd 0.695 -> 0.700.
Small gains for 8x the sampling cost, none for image only. It does not fix skewed rectangles (300-plate
diagnostic, `results/rect/report_bo8.json`: skew rate unchanged or slightly up): the contrastive head separates
different parts, not a corner that is off by a few of 256 units. Note the rectangle numbers move 2-3 points
between runs on different hardware (different noise), so treat differences that size as noise. Default stays 1.

### Stochastic sampling (`--eta`, `--samplers eta:steps`)
Root cause of skew: the CSR decoder is non-autoregressive (its inputs are constant positional embeddings, never
earlier tokens), so every coordinate is an independent argmax given z. Test of whether pred_x0 DDIM averaging
(eta=0) produces the in-between latents: all 1685 test rectangle plates (`results/rect/report_eta.json`),
skew rate eta0/s100 -> eta0.5/s100 -> eta1/s100 -> eta1/s1000: image 1.5 / 1.2 / 1.1 / 1.3 %, image+expert
1.8 / 1.1 / 1.2 / 1.5 %, expert 3.3 / 2.9 / 2.7 / 1.8 %; gencad 1.8 % skewed + 3.1 % other program. Standard
error at these rates is ~0.3 points. Full eval at eta1/s100 vs eta0 (`results/mm_v1/eval_eta1.json`): image
R@1 0.430 vs 0.435, text 0.263 vs 0.254, image+text 0.501 vs 0.503; acc_cmd/acc_param 0.5-0.8 points lower.
So averaging is a minor contributor: stochastic sampling trims skew by about a third at best and costs a
little accuracy. Default stays eta=0. The remaining lever is the decoder (autoregressive decoding, below).

### Autoregressive decoder (`mm/ar_decoder.py`, `train_ar_decoder.py`, `RUN=ar_v1 jobs/launch.sh ar`)
17.8M-param transformer that writes the program row by row from the frozen CSR latent (100k steps, ~2 h A100;
checkpoint `results/ar_v1/last.pt`; use with `--ar_decoder`). New whole-program metrics in `mm/metrics.py`:
`prog_match` (same commands, used params within +-3) and `cmd_edit` (command edit distance per GT row), because
acc_cmd compares rows by position and punishes a decoder that can insert/drop a row. 2000 test samples, w=2,
text = expert, CSR decoder vs AR decoder:
| row | prog_match CSR / AR | cmd_edit CSR / AR | acc_cmd CSR / AR | acc_param CSR / AR |
|---|---|---|---|---|
| GT latent (recon) | 0.775 / 0.794 | 0.005 / 0.014 | 0.918 / 0.853 | 0.957 / 0.952 |
| gencad_dp | 0.102 / 0.102 | 0.185 / 0.181 | 0.599 / 0.598 | 0.659 / 0.660 |
| mm_v1 image | 0.178 / 0.178 | 0.133 / 0.134 | 0.665 / 0.650 | 0.740 / 0.733 |
| mm_v1 text | 0.136 / 0.136 | 0.154 / 0.153 | 0.650 / 0.635 | 0.671 / 0.670 |
| mm_v1 image+text | 0.216 / 0.215 | 0.110 / 0.111 | 0.695 / 0.674 | 0.759 / 0.751 |
Rectangle skew with the AR decoder (step 40k, all 1685 plates, `results/rect/report_ar40k.json`): gencad 3.9 %,
image 2.7 %, image+expert 2.9 %, expert 6.4 % (vs 1.8 / 1.5 / 1.8 / 3.3 % with the CSR decoder). Conclusion: the
AR decoder reconstructs GT latents slightly better as whole programs but is no better on prior samples and skews
more. Most skew therefore comes from the prior placing latents that genuinely encode a skewed shape, which the
AR decoder follows more literally; the mode-mixing trapezoid was a special case. Default stays the CSR decoder.
Also from these metrics: whole programs right (prog_match) is 0.102 for GenCAD vs 0.178 image / 0.216
image+text for mm_v1.

### Duplicates and nearest-neighbour baselines (`scripts/baselines.py`, bucket `results/baselines/report.json`)
Of the 2000 eval test programs, 29.4 % occur verbatim in the training set and 38.5 % within +-3 units ("dup",
n=770; the rest "novel", n=1230). Nearest-neighbour baselines answer with the GT program of the closest training
model (image: view 0 vs all training views; text: expert level; oracle: closest GT latent). prog_match /
acc_cmd / acc_param:
| method | all | dup (n=770) | novel (n=1230) |
|---|---|---|---|
| knn oracle (GT latent) | 0.318 / 0.815 / 0.794 | 0.826 / 0.902 / 0.992 | 0.000 / 0.782 / 0.704 |
| knn image (SigLIP2) | 0.257 / 0.631 / 0.768 | 0.666 / 0.894 / 0.962 | 0.000 / 0.534 / 0.624 |
| knn ccip_image | 0.256 / 0.660 / 0.770 | 0.665 / 0.895 / 0.963 | 0.000 / 0.572 / 0.637 |
| knn text (expert) | 0.056 / 0.558 / 0.589 | 0.144 / 0.698 / 0.742 | 0.000 / 0.506 / 0.498 |
| gencad | 0.102 / 0.600 / 0.658 | 0.265 / 0.765 / 0.822 | 0.000 / 0.538 / 0.556 |
| mm_v1 image | 0.179 / 0.667 / 0.740 | 0.464 / 0.887 / 0.923 | 0.001 / 0.585 / 0.620 |
| mm_v1 text | 0.137 / 0.652 / 0.670 | 0.355 / 0.773 / 0.828 | 0.000 / 0.607 / 0.587 |
| mm_v1 image+text | 0.215 / 0.694 / 0.759 | 0.553 / 0.892 / 0.942 | 0.003 / 0.620 / 0.648 |
Readings: (1) whole-program matches come almost only from duplicated test parts, for every method; (2) on
duplicates, plain image retrieval beats every generator (0.666 vs 0.464-0.553 prog_match); (3) on novel parts,
mm_v1 beats GenCAD clearly (image+text acc_cmd 0.620 vs 0.538, acc_param 0.648 vs 0.556) and beats retrieval on
commands, roughly ties on parameters. Report the novel split as the headline from now on; consider a hybrid
(retrieve when the nearest training match is very close, generate otherwise).

### Multi-view prior `mm_mv` (`--modalities image_mv text`; bucket `results/baselines_mm_mv/report.json`)
image_mv = mean SigLIP2 embedding of a random 1-5 views in training (mm.data.PooledViewStore); scored at 1/3/5 views.
prog_match / acc_cmd / acc_param, same 2000 test uids:
| condition | all | dup (n=770) | novel (n=1230) |
|---|---|---|---|
| image, 1 view | 0.166 / 0.671 / 0.731 | 0.430 / 0.891 / 0.915 | 0.001 / 0.590 / 0.610 |
| image, 3 views | 0.214 / 0.673 / 0.752 | 0.555 / 0.893 / 0.942 | 0.001 / 0.592 / 0.629 |
| image, 5 views | 0.227 / 0.672 / 0.755 | 0.587 / 0.892 / 0.947 | 0.001 / 0.591 / 0.629 |
| image 1 view + text | 0.205 / 0.691 / 0.751 | 0.529 / 0.894 / 0.937 | 0.002 / 0.616 / 0.636 |
| image 5 views + text | 0.241 / 0.696 / 0.765 | 0.621 / 0.896 / 0.955 | 0.003 / 0.622 / 0.648 |
| text only | 0.129 / 0.654 / 0.669 | 0.332 / 0.778 / 0.824 | 0.001 / 0.608 / 0.587 |
More views help mostly on duplicated parts (image prog_match 0.430 -> 0.587; R@1 0.426 -> 0.494). On novel parts
they add ~2 points of acc_param for image alone and nothing once text is present (5 views + text 0.622 / 0.648
vs mm_v1 image+text 0.620 / 0.648). At 1 view mm_mv is slightly below mm_v1. Viewpoint ambiguity is therefore
not what limits novel parts.

### Decoder ceiling on the split (`RUN=baselines_ceiling jobs/launch.sh baselines --skip_knn --ar_decoder ...`)
Decoding each test part's own GT latent (the best latent a prior could produce), prog_match / acc_cmd / acc_param:
CSR all 0.775 / 0.918 / 0.957, dup 0.977 / 0.902 / 0.997, **novel 0.649 / 0.923 / 0.942**; AR decoder novel
0.666 / 0.834 / 0.931. So the latent space represents novel parts well (65 % of them exactly), while the best
prior gets 0.3 % of novel programs exactly (acc_param 0.648). The gap is entirely in mapping image/text to
the right latent: the prior (and its conditioning) is where to invest, not the autoencoder or decoder.

### GenCAD paper on frozen / staged training (arXiv 2409.16294, read 2026-10-13)
Staging is motivated by scalability and reuse ("to make our approach scalable for large-scale datasets and
models, we utilize the pre-trained CAD encoder ... instead of training from scratch"), not accuracy. CCIP trains a
ResNet-18 from scratch against the frozen CSR encoder; encoder variants (ResNet-10/34, ViT) are compared on
retrieval only; the diffusion prior is not ablated and no end-to-end or pretrained encoder is tried. Also: the
training set "contains several scaled versions of the same CAD model" (fits our 38 % duplication) and the paper
calls the CSR decoder autoregressive although it is fed constant embeddings.

### End-to-end image encoder (`train_e2e.py`, `RUN=e2e_v1 jobs/launch.sh e2e`; ~2 h A100)
Starts from mm_v1 and trains SigLIP2's vision tower (lr 1e-5) with the prior (lr 1e-4) on raw renders, 20k steps,
bs 256; re-embeds val/test renders to `results/e2e_v1/emb/cond_image.h5`; scored with
`baselines.py --override image=...` (bucket `results/baselines_e2e/report.json`). Val R@1 dipped to 0.388 at 2.5k
then recovered: image 0.463 -> 0.467, image+text 0.550 -> 0.571. Test split, frozen mm_v1 -> e2e, prog_match /
acc_cmd / acc_param:
| condition | dup (n=770) | novel (n=1230) |
|---|---|---|
| image | 0.464 / 0.887 / 0.923 -> 0.419 / 0.883 / 0.909 | 0.001 / 0.585 / 0.620 -> 0.002 / 0.595 / 0.625 |
| image+text | 0.553 / 0.892 / 0.942 -> 0.539 / 0.888 / 0.937 | 0.003 / 0.620 / 0.648 -> 0.007 / 0.629 / 0.648 |
Novel parts move by about +1 point acc_cmd and +0-0.5 acc_param (within noise for n=1230); duplicated parts get
slightly worse. So the frozen encoder is not the bottleneck either: frozen SigLIP2, GenCAD's CAD-trained CCIP and
an end-to-end-tuned SigLIP2 all land within ~1 point on novel parts.

### Text -> program from prompt tokens (`mm/text_cad.py`, `train_text_cad.py`, `RUN=text_cad_v1 jobs/launch.sh textcad`)
The AR program decoder cross-attends to per-token hidden states of a frozen Qwen3-Embedding-0.6B cut to 8 layers;
no pooled embedding, no latent, no prior. 18.2M trainable params; 40k steps, bs 128, random prompt level per
sample (abstract/beginner/intermediate/expert/description); ~3.6 h A100. Test split (`baselines.py --text_cad`,
bucket `results/baselines_text_cad/report.json`), prog_match / acc_cmd / acc_param:
| model, prompt | all | dup (n=770) | novel (n=1230) |
|---|---|---|---|
| text_cad, expert | 0.242 / 0.673 / 0.786 | 0.588 / 0.786 / 0.919 | **0.026 / 0.631 / 0.718** |
| text_cad, intermediate | 0.176 / 0.607 / 0.730 | 0.451 / 0.739 / 0.888 | 0.005 / 0.558 / 0.644 |
| text_cad, beginner | 0.128 / 0.563 / 0.685 | 0.329 / 0.705 / 0.838 | 0.002 / 0.510 / 0.596 |
| text_cad, abstract | 0.054 / 0.487 / 0.637 | 0.142 / 0.659 / 0.767 | 0.000 / 0.423 / 0.548 |
| mm_v1 text (pooled, prior), expert | 0.137 / 0.652 / 0.670 | 0.355 / 0.773 / 0.828 | 0.000 / 0.607 / 0.587 |
| best image+text prior (mm_mv 5 views + expert) | 0.241 / 0.696 / 0.765 | 0.621 / 0.896 / 0.955 | 0.003 / 0.622 / 0.648 |
First change that moves novel parts: from expert prompts, novel acc_param 0.587 -> 0.718 (+13 points), whole
programs right 0 -> 2.6 % (32 of 1230), and expert text alone now beats the best image+text prior on novel
parts on every metric. Duplicated parts also improve (0.355 -> 0.588). Less detailed prompts degrade as expected;
abstract prompts carry no dimensions. Command structure is the weaker half (novel acc_cmd 0.631 vs ceiling
0.923), so mistakes are now mostly wrong sketch structure, not wrong numbers.

### Image (+ text) -> program from patch tokens (`mm/token_cad.py`, `train_token_cad.py`, `RUN=token_cad_v1 jobs/launch.sh tokencad`)
Same AR decoder, cross-attending to the 196 SigLIP2 patch states of a render (frozen) plus, half the time, Qwen
prompt tokens. 18.5M trainable; 40k steps bs 128, ~4.2 h A100. Test split (`baselines.py --token_cad`, bucket
`results/baselines_token_cad/report.json`), prog_match / acc_cmd / acc_param:
| model, input | dup (n=770) | novel (n=1230) |
|---|---|---|
| token_cad, image | 0.373 / 0.789 / 0.870 | 0.002 / 0.581 / 0.627 |
| token_cad, image + expert | 0.603 / 0.812 / 0.927 | 0.018 / 0.647 / 0.712 |
| token_cad, expert only (never trained without an image) | 0.171 / 0.706 / 0.808 | 0.005 / 0.597 / 0.662 |
| text_cad, expert | 0.588 / 0.786 / 0.919 | 0.026 / 0.631 / 0.718 |
| mm_v1 prior, image (pooled) | 0.464 / 0.887 / 0.923 | 0.001 / 0.585 / 0.620 |
| mm_v1 prior, image + expert (pooled) | 0.553 / 0.892 / 0.942 | 0.003 / 0.620 / 0.648 |
Patch tokens do not help images: image-only novel parts are where every image model has landed (0.58-0.60 /
0.62-0.63), and on duplicates image-only is worse than the pooled prior (recognition of known parts suffers).
With a prompt, image + expert ~= text_cad expert on novel parts (+1.6 acc_cmd, -0.6 acc_param, -0.8 prog_match):
the numbers come from the text, the image adds a little structure. Conclusion: the renders do not carry enough
information to pin down novel programs (isometric view, unknown scale, hidden features); detailed text does.

### !! GenCAD's renders mostly do not show the GT program (`scripts/check_views.py`, 2026-10-13)
Every uid has 5 renders `<uid>_{0..4}.png`. They are NOT 5 camera angles: the camera is the same isometric view and
the part has different proportions in each. Silhouette test on 80 uids (GT solid projected along every isometric
diagonal, both crops normalised to remove position/scale, `results/check_views/report.json`): IoU with file `_0`
0.988 on average (best of the 5 for 78/80 uids, >0.95 for 97.5%); files `_1.._4` 0.74-0.87 (>0.95 for only 7-21%).
`image_ids.json` lists the ids **shuffled** (e.g. `[4, 2, 3, 0, 1]`), and every script here (embeddings variant 0,
eval_mm, baselines, token_cad, visual_check, upstream inference) took the first listed id: **the true render for
only 19.4% of test parts**. Training sampled a random one of the 5 (20% correct), as upstream GenCAD does. So every
image result above was scored, ~80% of the time, on an image of a differently proportioned part, and trained with
the same label noise. This is the likely reason image models never got novel parts right ("renders do not carry
enough information" was wrong). Fixes: `baselines.py --true_view` (query with file `_0` / its stored variant);
`scripts/render_views.py` re-renders every GT program from 4 fixed cameras (iso top, iso bottom, front, top) into
`/work/data/renders.tar`, used by default by `train_vlm_cad.py`.

### Geometric metrics (`scripts/geom_eval.py`) and the VLM program writer (`mm/vlm_cad.py`, `train_vlm_cad.py`)
prog_match counts a correct shape built by a different (or slightly off) program as wrong; the field reports IoU,
median Chamfer distance and invalidity ratio (CAD-Recode / cadrille protocol: GT normalised to [-0.5, 0.5]^3, the
prediction gets the same transform; CD on 8192 points x1e3). `baselines.py --save_preds` + `jobs/launch.sh geom`.
Reference (cadrille, arXiv 2505.22914, DeepCAD test): single image IoU 81.7 / CD 0.21 (SFT, trained on CAD-Recode
procedural data); 4-view grid trained on DeepCAD only 78.2 IoU, with CAD-Recode data 86.1, + RL 92.2. Their model is
Qwen2-VL-2B fully fine-tuned to write CadQuery code. `mm/vlm_cad.py` does the same with Qwen3-VL-2B-Instruct writing
our DeepCAD program as text (`S`, `L x y`, `A x y alpha f`, `R x y r`, `E <11 args>`), inputs 1 view or a 2x2 grid of
4 views (448 px, 196 visual tokens) plus an optional prompt. `RUN=vlm_cad_v1 jobs/launch.sh vlmcad` (H200).

### Baseline in geometric terms (`results/baselines_true/{report,geom}.json`, test 2000, true view `_0`)
Re-scoring the existing models with the correct render (`--true_view`) changes nothing (mm_v1 image novel acc_cmd /
acc_param 0.584 / 0.623 vs 0.585 / 0.620): trained on 80% wrong views, they learned to ignore proportions. IoU %
(invalid = 0) / median CD x1e3 / invalid %:
| method | dup (n=770) | novel (n=1229) |
|---|---|---|
| csr_recon (GT latent decoded) | 99.0 / 0.14 / 0.0 | 84.0 / 0.20 / 2.0 |
| knn image (retrieval) | 73.0 / 0.21 / 0.0 | 18.4 / 98.7 / 0.0 |
| gencad (released) | 39.2 / 18.2 / 3.2 | 11.1 / 124 / 10.0 |
| mm_v1 image | 59.6 / 0.49 / 0.8 | 15.0 / 110 / 10.6 |
| mm_v1 image+expert | 70.9 / 0.27 / 0.6 | 16.5 / 91.8 / 9.4 |
| text_cad expert | 69.4 / 0.27 / 0.4 | 23.8 / 77.3 / 4.5 |
| token_cad image | 53.2 / 3.2 / 0.8 | 17.7 / 93.6 / 3.6 |
| token_cad image+expert | 70.8 / 0.24 / 0.9 | 23.7 / 70.8 / 5.0 |
On novel parts every model is at 11-24 % IoU with median CD ~70-130: wrong shapes, not near misses. cadrille reports
78-82 % IoU / CD ~0.2 on the whole DeepCAD test set from images. That is the gap to close.

### token_cad retrained on the true render (`--true_view`, `results/token_cad_true`, test `results/baselines_token_true`)
Same model and recipe as token_cad_v1, but trained and evaluated on render file `_0` only. Test, image only:
prog_match dup 0.356 -> **0.590**, novel 0.002 -> 0.006; IoU dup 53.2 -> **69.5**, novel 17.7 -> **21.1**
(image + expert: IoU dup 75.4, novel 23.8). The data fix makes recognition of known parts much better and novel parts
only slightly better: a small decoder trained from scratch on DeepCAD recalls training parts rather than reading new
geometry. cadrille's two levers against exactly this are a pretrained VLM (vlm_cad_v1, running) and ~1M procedurally
generated programs (CAD-Recode v1.5, `filapro/cad-recode-v1.5`, CadQuery code, CC BY-NC 4.0; cadrille's weights are
`maksimko123/cadrille`).

### vlm_cad_v1: Qwen3-VL-2B writing programs from our renders (`results/vlm_cad_v1`, H200, 15k steps x 32)
Full fine-tune, dedup'd train (152k -> 113k programs), our fixed-camera renders, mixed inputs (1 view / 2x2 grid of
4 views / + random-level prompt / prompt only). ~2.1 s/step on an H200. Test at the **step-5k checkpoint**
(`results/baselines_vlm5k`), novel parts (n=1230): prog_match / acc_cmd / acc_param, IoU / median CD / IR:
| input | novel program | novel IoU / CD / IR | dup IoU |
|---|---|---|---|
| 1 view | 0.011 / 0.557 / 0.636 | 24.5 / 65.9 / 2.9 | 52.0 |
| 4 views | 0.013 / 0.595 / 0.658 | 27.0 / 51.8 / 2.4 | 52.7 |
| 1 view + expert | **0.104 / 0.758 / 0.777** | **36.2 / 33.5 / 0.9** | 68.1 |
Previous best on novel parts: text_cad expert 0.026 / 0.631 / 0.718, IoU 23.8; token_cad true view + expert IoU 23.8.
The pretrained VLM is the first model that generalises: 4x the novel exact-program rate with a prompt and +12 IoU.
Image-only novel IoU 24-27 (vs 17.7-21.1 for token_cad). Lower dup scores than token_cad are expected (no
duplicates in training).

**Final checkpoint (step 15k, `results/baselines_vlm_final/{report,geom}.json`)**, test 2000:
| input | novel program (prog / cmd / param) | novel IoU / CD / IR | dup IoU | all IoU |
|---|---|---|---|---|
| 1 view | 0.052 / 0.622 / 0.701 | 31.9 / 41.2 / 0.4 | 64.4 | 44.4 |
| 4 views | 0.076 / 0.650 / 0.731 | 33.5 / 37.1 / 0.8 | 65.1 | 45.7 |
| 1 view + expert | **0.180 / 0.805 / 0.817** | **42.8 / 16.8 / 0.6** | 74.6 | 55.1 |
| expert only | 0.160 / 0.804 / 0.811 | 40.3 / 23.3 / 0.4 | 71.6 | 52.4 |
5k -> 15k steps: novel IoU 24.5 -> 31.9 (1 view), 27.0 -> 33.5 (4 views), 36.2 -> 42.8 (+ expert); invalid
outputs < 1 %. vs GenCAD (all 21.9, novel 11.1) and the best earlier model (token_cad true view + expert: all
43.7, novel 23.8). Still far from cadrille (~78-82 IoU on DeepCAD, whole test set) and from the decoder ceiling
(novel 84.0). Text still carries most of the signal: expert prompt alone 40.3 novel IoU vs 4 views 33.5.

### vlm_cq_v1: Qwen3-VL-2B writing CadQuery, DeepCAD (converted) + CAD-Recode (`train_vlm_cq.py`, H200, 30k x 32)
Data: DeepCAD programs converted to CAD-Recode-style CadQuery (`scripts/convert_deepcad.py`, `/work/data/deepcad_cq
.parquet`; builds 99 %, test fidelity vs cadlib mean IoU 0.977, 87 % > 0.99) - 98,729 unique train programs with
fidelity >= 0.95; CAD-Recode v1.5 (`/work/data/cad_recode.parquet`, 982,847 programs; rendered with our cameras by
`scripts/render_cad_recode.py`, 99.98 % build, `/work/data/recode_renders_{0..3}.tar`) - 981,667 train programs.
Sampling 30 % DeepCAD / 70 % CAD-Recode; prompts only on DeepCAD samples. ~1.8 s/step. Validation = 256 DeepCAD val
parts (dup and novel mixed), generated code executed, IoU vs GT (`scripts/cq_iou.py` protocol):
| step | 1 view IoU gt/own, IR | 4 views | 1 view + expert |
|---|---|---|---|
| 5k | 65.8 / 66.0, 4.7 % | 72.4 / 72.0, 5.5 % | 72.8 / 73.8, 7.0 % |
| 10k | 74.0 / 73.9, 3.1 % | 79.1 / 79.7, 4.3 % | 80.5 / 81.6, 3.9 % |
| 15k | 79.1 / 79.3, 4.3 % | 84.8 / 84.7, 2.7 % | 85.5 / 86.0, 2.7 % |
For scale, vlm_cad_v1 (DeepCAD tokens, no CAD-Recode) final checkpoint on the test set, all parts: 1 view 44.4,
4 views 45.7, + expert 55.1 (different split, so read as indicative until the test eval). Image-only jumps by
~20-27 points: the procedural CAD-Recode data is what teaches reading geometry from renders. Invalid code 5-7 %.
Final validation (step 30k): 1 view 86.0, 4 views 91.1, 1 view + expert 90.0 IoU, invalid 0.8-2.0 %.

**Test split, final checkpoint** (superseded: see the re-scored table below) (`results/vlm_cq_v1_test/{preds.pkl,cq_iou.json}`; 2000 test uids, 3 whose GT does
not build dropped, so n = 1997 / dup 770 / novel 1227). IoU % with GT normalisation (gt) / each solid fitted to its own
box (own), invalid code IR %; invalid = IoU 0:
| input | all IoU gt / own, IR | dup IoU gt, IR | novel IoU gt / own, IR | vlm_cad_v1 novel / all IoU |
|---|---|---|---|---|
| 1 view | 78.2 / 78.0, 8.0 | 85.1, 6.8 | 73.9 / 73.5, 8.8 | 31.9 / 44.4 |
| 4 views | **86.6** / 86.5, 4.0 | 92.4, 3.0 | **82.9** / 82.6, 4.6 | 33.5 / 45.7 |
| 1 view + expert | 85.2 / 85.6, 4.5 | 92.0, 3.1 | 81.0 / 81.5, 5.4 | 42.8 / 55.1 |
| expert only | 76.0 / 77.9, 5.4 | 86.2, 2.7 | 69.6 / 71.7, 7.0 | 40.3 / 52.4 |
Novel-part IoU goes from 33.5 (vlm_cad_v1, 4 views) to 82.9: +49 points from CAD-Recode data plus CadQuery output.
The test numbers match validation (4 views 91.1 val vs 86.6 test all; val mixes dup and novel). 4 views now beat
1 view + expert prompt: geometry comes from the images, not the text, a reversal of every earlier model. Level with
cadrille's DeepCAD-only + CAD-Recode SFT on 4 views (86.1) and above its single-image SFT (81.7), though cadrille
scores the whole DeepCAD test set and we score our 2000-uid subset; still below cadrille + RL (92.2). Remaining
loss is mostly invalid code (4-9 % at IoU 0): with 4 views, valid outputs average ~90 IoU. Next levers: retry /
best-of-N on code that fails to build, RL on IoU (cadrille's +6), longer training (val still rising at 30k).

### !! vlm_cq_v1 test numbers above are 2-5 points too low (scoring job lost parts)
Re-scoring the same `results/vlm_cq_v1_test/preds.pkl` locally (4 CPUs, `cq_iou_local{,2}.json`) gives, IoU % gt / own,
IR % (all | dup | novel):
| input | all | dup | novel |
|---|---|---|---|
| 1 view | 83.0 / 82.9, 2.3 | 90.2 / 90.4, 1.0 | 78.6 / 78.2, 3.1 |
| 4 views | **89.1 / 89.1, 1.3** | 94.9 / 95.2, 0.5 | **85.5 / 85.2, 1.7** |
| 1 view + expert | 87.9 / 88.4, 1.6 | 94.6 / 94.9, 0.4 | 83.7 / 84.2, 2.3 |
| expert only | 78.1 / 80.1, 2.8 | 88.3 / 89.9, 0.3 | 71.7 / 73.9, 4.4 |
The cloud `cqiou` job had marked an extra 2-6 % of parts invalid; the local invalid rates match training-time
validation (view4 1.2 %), and Claude's predictions score identically in two local runs, so the job most likely
lost parts to worker timeouts/crashes under load. `cq_iou.py` now prints `timeout/crash=<n>` per method; if it is
not ~0, rerun with fewer `--workers`. Use the local numbers from now on.

### Claude zero-shot baseline (`scripts/claude_baseline.py`, bucket `results/claude_baseline{,_v1e}/`)
claude-opus-5-5, effort high, Message Batches API, same inputs as vlm_cq (2x2 grid of our 4 fixed-camera renders, or
1 view + the expert prompt), plus the camera layout and a CadQuery style example in the prompt; no fine-tuning, no
DeepCAD data. view4: 2000/2000 succeeded in ~70 min, ~$18; view1+expert: ~3.5 h, ~$27. Scored locally with
`scripts/cq_iou.py` (n = 1997 / dup 770 / novel 1227), no timeouts. IoU % gt / own, IR %:
| method | all | dup | novel |
|---|---|---|---|
| Claude, 4 views | 83.2 / **83.4**, 3.2 | 87.8 / 87.8, 2.2 | 80.4 / **80.6**, 3.7 |
| vlm_cq_v1, 4 views | 89.1 / **89.1**, 1.3 | 94.9 / 95.2, 0.5 | 85.5 / **85.2**, 1.7 |
| Claude, 1 view + expert | 80.2 / **80.5**, 1.4 | 80.9 / 81.0, 0.9 | 79.8 / **80.2**, 1.6 |
| vlm_cq_v1, 1 view + expert | 87.9 / **88.4**, 1.6 | 94.6 / 94.9, 0.4 | 83.7 / **84.2**, 2.3 |
| cadrille (DeepCAD test, whole set), 4 views | SFT DeepCAD + CAD-Recode 86.1; + RL 92.2 | | |
Readings: (1) vlm_cq leads by 5.7 (4 views) and 7.9 (1 view + expert) points own IoU overall, 4.6 / 4.0 on novel
parts; the dup gap is larger (7-14) since vlm_cq has seen those shapes. (2) gt ~= own for Claude: from the camera
description it puts parts in the right frame. (3) Text barely helps Claude (novel 80.6 with 4 views vs 80.2 with
1 view + expert), while it lifts vlm_cq's 1 view from 78.2 to 84.2. (4) Claude's code is short (view4 median 239
chars; 44 % circles, 11 % arcs, 40 % cuts) and fails to build 1.4-3.7 % of the time.

**Fallback** (`scripts/fallback.py`, per-part rows from `cq_iou.py --rows`; bucket `results/fallback/`): vlm_cq's
part, or Claude's when vlm_cq's code fails to build. Own IoU all / novel, IR:
| input | vlm_cq alone | + Claude fallback | oracle best of the two per part |
|---|---|---|---|
| 4 views | 89.1 / 85.2, 1.3 % | **89.8 / 86.2, 0.1 %** (Claude used on 25 parts) | 92.6 / 90.1 |
| 1 view + expert | 88.4 / 84.2, 1.6 % | **89.3 / 85.7, 0.1 %** (31 parts) | 94.2 / 92.5 |
The fallback is a free +0.7-0.9 (removes almost all invalid outputs). The oracle (+3.5-5.8) says the two models err on
different parts, so a selector that picks between candidates (e.g. render agreement with the input) could gain more.

### RL on IoU (`train_vlm_rl.py`, `RUN=vlm_rl_v2 jobs/launch.sh vlmrl`, H200; done, small gain)
Starts from `results/vlm_cq_v1/model`. On-policy group policy gradient (Dr. GRPO: advantage = reward - group mean,
no std normalisation, constant token normaliser, no KL, one update per batch so no ratio/clipping). Each step: 16
DeepCAD train parts (104,625 distinct programs), mode view1 / view4 / view1+expert = 0.4 / 0.4 / 0.2, 8 samples each
at temperature 1.0, reward = `cq_iou.score` IoU (GT normalisation) or -1 if the code fails. lr 1e-6 AdamW, 300 steps,
save + validate (same 256 val parts and greedy decoding as train_vlm_cq.py) every 100 steps. ~60-115 s/step, mostly
sampling (HF generate). Step-0 validation (SFT model, this harness): view1 85.8, view4 90.5, view1+expert 90.2 IoU gt.
Test after: `train_vlm_cq.py --predict results/vlm_rl_v2/model --uids_from results/baselines_vlm_final/preds.pkl
--out_preds results/vlm_rl_v2_test/preds.pkl`, then `cq_iou.py` locally (see the timeout note above).
Result (300 steps; validation every 100 steps flat: view4 90.3 / 90.7 / 90.8 vs 91.1 SFT). Test, scored locally
(`results/vlm_rl_v2_test/{cq_iou_local.json,rows.pkl}`, no timeouts), IoU gt / own, IR (all | novel), SFT -> RL:
view1 83.0 -> **84.5** / 84.5, IR 1.7 | novel 78.6 -> 79.7; view4 89.1 -> 89.2, IR 1.5 | novel 85.5 -> 85.2;
view1 + expert 87.9 -> 88.0 | novel 83.7 -> 83.9; expert 78.1 -> 78.8 | novel 71.7 -> 72.6. So +1.5 for 1 view and
nothing elsewhere: not worth more H200 time in this form.

### Render-agreement selection (`scripts/select_render.py`, bucket `results/select/{view4,view1+expert}/`)
Pick one program per part among candidates (greedy SFT, greedy RL, Claude, 8 samples of the SFT model at temp 0.8 from
`results/vlm_cq_samples/preds.pkl`) by how well the candidate's render matches the **input** views (4 views for view4,
view 0 only for view1 modes): mean silhouette IoU (`sil`) or mean grey-level difference (`pix`) at 128 px, same
cameras/framing as `scripts/render_views.py`. 2000 test parts x 11 candidates ran locally in ~30 min per mode on 4
CPUs (~0.08 s per candidate including the GT IoU); 2-4 timeouts per mode. Own IoU %, all / novel (IR ~0 when selecting):
| candidates, selector | view4 | view1 + expert |
|---|---|---|
| SFT greedy alone | 89.1 / 85.2 | 88.4 / 84.2 |
| one SFT sample alone (temp 0.8) | 86.4 / 82.0 | 86.8 / 82.0 |
| SFT + Claude fallback (previous best) | 89.8 / 86.2 | 89.3 / 85.7 |
| SFT + RL + Claude, pick by pix | 91.4 / 88.8 | 93.0 / 91.5 |
| **local only**: SFT + 8 samples, pick by pix | **91.7 / 89.3** | 91.2 / 88.3 |
| all 11, pick by sil | 91.0 / 89.1 | 91.6 / 90.0 |
| all 11, pick by pix | **91.9 / 89.8** | **93.2 / 91.8** |
| oracle: SFT + 8 samples | 94.3 / 92.1 | 93.3 / 90.8 |
| oracle: all 11 | 95.0 / 93.1 | 95.7 / 94.3 |
Readings: (1) selection works: +2.8 (view4) / +4.8 (view1+expert) over SFT greedy, +2.1 / +3.9 over the Claude
fallback; `pix` beats `sil` everywhere (shading sees holes and steps a silhouette misses). (2) Fully local best-of-9
(SFT + its own samples) gets view4 to 91.7 / 89.3 with no Claude; with 1 view + text Claude adds more (91.2 -> 93.2):
from one view the model's samples are less diverse in the right direction and Claude reads the prompt differently.
(3) Picks (all 11, pix), view4: sft 440, claude 373, rl 65, samples ~125-166 each; view1+expert: claude 613, sft 510.
(4) Own samples beat greedy by > 0.02 IoU on 29.5 % of parts and by > 0.10 on 13 % (both modes); every part whose
greedy code fails to build has a valid sample (25/25, 30/31). The oracle over own samples (94.3 vs 89.1) is the
headroom for rejection-sampling fine-tuning (sample on train parts, keep the best by GT IoU, fine-tune): the next step.
Caveat: the selector compares against renders from our own renderer, so on real photos `pix` would need a learned or
edge-based comparison. Not run: extra Claude samples as candidates (kept the model local by choice).

### Rejection-sampling fine-tuning (RFT; `scripts/sample_rft.py`, `scripts/build_rft.py`, `train_vlm_cq.py --rft`; round 1 done)
Goal: teach the model to produce its best-of-N answer greedily, so it stays one local model with no selector or Claude.
1. **Sampling** (`RUN=rft_v1 INIT=results/vlm_cq_v1/model jobs/launch.sh rftsample --n_parts 30000`, H200, 1.6 h):
   vLLM 0.31 (needs gcc in the image; FlashInfer's sampler is disabled because its JIT needs nvcc; 4096-token
   context, 10 over-long expert prompts dropped). 30k random distinct DeepCAD *train* programs, one input each
   (view1 with a random camera 0.4 / view4 0.4 / view1+expert 0.2), greedy + 8 samples at T 0.8, each scored vs GT in a
   CPU pool overlapping the next chunk's generation. Check on the 256 val parts (`results/rft_check`): vLLM greedy
   view4 90.7 IoU (HF generate 90.5-91.1), best-of-9 94.9. Train parts: greedy 0.76, best-of-9 0.87 mean IoU (lower
   than test because a third use a single random camera; front/top alone are ambiguous); a sample beats greedy by
   > 0.02 on ~42 % of parts. Timeouts 2-14 per 18k programs.
2. **Targets** (`results/rft_v1/rft.parquet`, stats in `rft_stats.json`): best program per part by GT IoU, kept if >= 0.9
   (ties -> greedy, then shortest): 20,680 targets, mean IoU 0.978; 12,787 are samples, 5,857 improve greedy by > 0.02,
   2,468 by > 0.10, 160 fix invalid greedy code; view4 9,667 / view1 6,535 / view1+expert 4,478.
3. **Fine-tune** (`RUN=vlm_rft_v1 STEPS=3000 jobs/launch.sh vlmcq --model results/vlm_cq_v1/model --rft
   results/rft_v1/rft.parquet --rft_p 0.5 --lr 2e-5 --warmup 100 --eval_every 1000`): half of each batch RFT targets
   with their exact input, half the original DeepCAD/CAD-Recode mix. ~2.1 s/step on an H200. Validation (gt IoU,
   steps 1000 / 2000 / 3000; SFT 86.0 / 91.1 / 90.0): view1 85.4 / 86.0 / 87.0, view4 89.3 / 90.6 / 90.8,
   view1+expert 90.6 / 89.1 / 90.6.
4. **Test** (`results/vlm_rft_v1_test/{preds.pkl,cq_iou_local.json,rows.pkl}`, scored locally, no timeouts). Own IoU,
   all / novel, and the paired difference to SFT on the same parts (+- standard error):
| input | SFT | RFT round 1 | paired diff all | paired diff novel |
|---|---|---|---|---|
| 1 view | 82.9 / 78.2 | **85.1 / 79.3** | **+2.18 +- 0.40** | +1.16 +- 0.53 |
| 4 views | 89.1 / 85.2 | 89.6 / 85.8 | +0.55 +- 0.31 | +0.58 +- 0.46 |
| 1 view + expert | 88.4 / 84.2 | 88.2 / 83.8 | -0.17 +- 0.28 | -0.39 +- 0.43 |
| expert only | 80.1 / 73.9 | 80.4 / 74.5 | +0.33 +- 0.36 | +0.64 +- 0.54 |
   Readings: a real gain only for 1 view (+2.2, like RL's +1.5 there); 4 views +0.5 is marginal; text modes flat.
   Many parts move both ways (view4: 185 better / 134 worse by > 0.05), so the update reshuffles as much as it
   improves. Likely reasons: 7.9k of the 20.7k targets are the greedy program itself (self-distillation, no new
   information) and the 5.9k real improvements are a small share of the batches; much of the test oracle gap
   (94.3 vs 89.1) is sampling luck that one greedy answer cannot capture. Cost: sampling ~1.6 h H200, fine-tune
   ~2.6 h H200, test predictions ~3 h A100 (HF generate; switch `vlmpred` to vLLM next time).

### DPO on rejection-sampling pairs (`train_vlm_dpo.py`, `RUN=... INIT=... CHUNKS=results/rft_v1 jobs/launch.sh vlmdpo`)
Pairs from the RFT samples (no new sampling): chosen = best program by GT IoU (>= 0.9), rejected = up to 2 programs
>= 0.15 IoU worse or failing to build, greedy first: 13,147 pairs from 7,569 parts (rejected is greedy in 2,045;
chosen IoU 0.964, rejected 0.389, 11 % invalid). Sigmoid DPO (beta 0.1) vs a frozen reference (= init) + nll_weight x
token NLL of the chosen program; 32 pairs/step, ~5 s/step on an H200. CPU check: with reference = policy the loss is
exactly log 2.
**v1** (init RFT round 1, lr 1e-6, nll 0.2, 500 steps): pair accuracy 0.68 -> 0.85, margin up to ~15 nats, but
validation got worse and the invalid rate rose (gt IoU view1 / view4 / view1+expert, invalid on view1+expert):
RFT 87.0 / 90.8 / 90.6, 0.8 % -> step 250 86.0 / 89.8 / 87.2, 5.5 % -> step 500 86.0 / 88.8 / 84.5, 7.8 %. Classic DPO
likelihood displacement: it lowers the rejected programs faster than it raises the chosen ones, mass moves to unseen
(broken) code; chosen NLL rose 0.047 -> 0.061. Not test-scored.
**v2** (init RFT, nll 1.0, lr 3e-7, 300 steps, `results/vlm_dpo_v2{,_test}`): pair accuracy ~0.8, margin ~1 nat (the NLL
anchor keeps it close to the reference); validation step 100 / 200 / 300 view1 87.2 / 86.6 / 88.0, view4 90.4 / 91.2 /
91.0, view1+expert 90.4 / 90.8 / 90.5, invalid normal. Test (vLLM predictions, local scoring), own IoU all / novel:
view1 85.3 / 79.7, view4 89.5 / 85.6, view1+expert 88.1 / 83.9, expert 80.5 / 74.6. Paired vs RFT round 1: +0.30 +- 0.17,
-0.09 +- 0.18, +0.02 +- 0.19, +0.03 +- 0.19 (all), i.e. no change; vs SFT +2.4 (view1), +0.5 (view4), flat with text.
Conclusion: post-training on the model's own samples (RL, RFT, DPO) has plateaued at ~89.5 own IoU single-answer for
4 views; the 5-point best-of-N headroom does not transfer into the greedy answer with these methods at this scale.

### vLLM test predictions (`scripts/predict_vllm.py`, `INIT=<model dir> RUN=<name> jobs/launch.sh vllmpred`)
Same inputs/prompts/output format as `train_vlm_cq.py --predict`. 4 modes x 2000 test parts in ~5 min on an A100
(HF generate: ~3 h). Validated on the RFT model: local cq_iou own IoU all view1 / view4 / view1+expert / expert
85.0 / 89.6 / 88.1 / 80.5 vs HF-generate predictions 85.1 / 89.6 / 88.2 / 80.4. Use it for all test predictions.

### Online RL (GRPO; `train_vlm_grpo.py`, `RUN=vlm_grpo_v1 STEPS=1000 jobs/launch.sh vlmgrpo`, H200; best single model)
vLLM (in-process, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, 30 % of the GPU) samples from the current policy; the HF model
(fp32 AdamW) takes one step per batch on exactly the sampled tokens (on-policy, no ratio/clipping, no KL); new weights
are loaded into vLLM after every step (`model_runner.get_model().load_weights`, then `reset_prefix_cache`). Sync check:
log-prob of a fixed program by vLLM vs HF -0.751 / -0.780 before, -0.757 / -0.755 after step 1. Each step 32 DeepCAD
train parts (view1 random camera 0.4 / view4 0.4 / view1+expert 0.2) x 8 samples at T 1.0, reward GT IoU (invalid
-0.5), GRPO advantage (r - mean) / (std + 1e-4) per group, loss -mean(A x mean token log-prob), lr 2e-6 constant, init
RFT round 1. ~25 s/step (sampling 3 s, scoring 4-20 s, update 14 s); validation through vLLM in ~35 s. 1000 steps
(~7 h, ~$35): train reward 0.728 -> 0.76-0.88, invalid samples 3.1 % -> 2.0 %; validation noisy-flat to slightly up
(view1 87.2 -> 87.4-87.7, view4 91.3 -> 91.0-92.3). **Test** (`results/vlm_grpo_v1_test`, vLLM greedy, local scoring),
own IoU all / novel, invalid %, and paired difference to SFT and to RFT round 1 (all parts, +- s.e.):
| input | GRPO | IR | vs SFT | vs RFT |
|---|---|---|---|---|
| 1 view | 85.3 / 80.4 | 1.3 | +2.39 +- 0.41 | +0.30 +- 0.33 |
| 4 views | **90.5 / 87.2** | 1.1 | **+1.45 +- 0.35** (novel +1.97) | +0.89 +- 0.32 |
| 1 view + expert | 89.3 / 85.7 | 1.1 | +0.97 +- 0.30 | +1.21 +- 0.26 |
| expert only | 81.3 / 75.7 | 1.8 | +1.26 +- 0.34 | +0.85 +- 0.31 |
First post-training that helps every mode on test, mostly on novel parts (+1.5-2.2 vs SFT) and through fewer invalid
programs (IR 1.1-1.8 % vs 1.3-2.8 %). Validation (256 parts) hid it: test differences of ~1 point are below its noise.
The RFT start matters less than the RL itself: earlier tiny on-policy RL (300 steps x 16 parts, lr 1e-6, HF
generate) moved nothing; this run saw 32k part-samples with std-normalised advantages.

### Full-resolution 4-view input (`--grid_side 896`; `results/vlm_cq_fullres{,_test}`)
Until now view4 squeezed four 448 px renders into one 448 px grid (224 px per view, 196 visual tokens). The grid side is
now a per-model setting (`gencad_vlm.json` next to the weights; `mm.vlm_cad.configure`, read by every HF and vLLM loader;
the processor's max pixels follow it): 896 keeps each view at 448 px (784 tokens), single views unchanged (196).
Continued from RFT round 1 with the original DeepCAD/CAD-Recode mix, 10k steps, lr 3e-5 cosine, ~3.3 s/step on an H200
(~10 h incl. validation, ~$50). Validation gt IoU view1 / view4 / view1+expert at steps 2.5k / 5k / 7.5k / 10k:
83.6 / 89.8 / 88.4, 84.2 / 90.7 / 89.8, 84.6 / 92.2 / 90.1, 85.9 / 91.6 / 90.0 (start 87.0 / 90.8 / 90.6).
**Test** own IoU all / novel, IR: view1 84.8 / 80.1, 1.5; **view4 90.4 / 86.7, 1.8**; view1+expert 88.8 / 84.5, 1.7;
expert 80.6 / 74.8, 2.2. Paired vs RFT round 1: view4 +0.74 +- 0.34 (novel +0.95), view1+expert +0.71 +- 0.33, view1
-0.19, expert +0.10; vs SFT view4 +1.30. vs GRPO: view4 -0.15 +- 0.36 (tie), others -0.5 to -0.75.
Readings: full resolution gives view4 about the same gain as online RL (+0.7-0.9 over RFT), by a different route (input
detail vs. policy). Retraining on the plain SFT mix lost part of RFT's view1 gain. The two are likely additive: GRPO
starting from this model is the obvious next run.

### Online RL on the full-res model (`RUN=vlm_grpo_fullres INIT=results/vlm_cq_fullres/model jobs/launch.sh vlmgrpo`; BEST)
Same GRPO recipe as vlm_grpo_v1 (1000 steps x 32 parts x 8 samples, lr 2e-6), started from `vlm_cq_fullres` (896 px
grid). ~32 s/step (longer image prompts), ~9.5 h on an H200 (~$48). Sync check -1.671 / -1.687 before, -1.662 / -1.636
after step 1. Validation (vLLM greedy) start -> end: view1 87.0 -> 88.6, view4 92.1 -> 92.3 (peak 92.9), view1+expert
90.1 -> 89.7. **Test** (`results/vlm_grpo_fullres_test`), IoU gt / own, all / novel, IR:
| input | all gt / own | novel gt / own | IR | vs SFT (own, all / novel) | vs GRPO (own) | vs full-res (own) |
|---|---|---|---|---|---|---|
| 1 view | 86.6 / 86.5 | 81.9 / 81.9 | 1.4 | +3.64 / +3.70 | +1.25 +- 0.31 | +1.74 +- 0.37 |
| **4 views** | **91.6 / 91.4** | **88.5 / 88.4** | 1.5 | **+2.37 / +3.16** | +0.91 +- 0.31 | +1.06 +- 0.31 |
| 1 view + expert | 89.1 / 89.0 | 85.5 / 85.3 | 1.5 | +0.67 / +1.03 | -0.29 +- 0.31 | +0.21 +- 0.30 |
| expert only | 79.8 / 81.5 | 73.6 / 76.0 | 2.2 | +1.48 / +2.13 | +0.22 +- 0.34 | +0.97 +- 0.33 |
(Paired s.e. vs SFT 0.33-0.42.) The two gains add up: full resolution + online RL beats either alone on image inputs
(+0.9-1.7). A single greedy answer now matches the earlier local best-of-9 selection (91.7) and is close to cadrille +
RL (92.2, whole DeepCAD test set). Text inputs gain least; the RL mix had only 20 % text prompts.

### Tier 1: rich-feature parts (`datagen/`, `scripts/gen_rich_data.py`; done)
Motivation (Spectral Labs "Quartz" post): learning CAD needs data with real engineering features and an executing
environment. Our training data (DeepCAD + CAD-Recode) has zero fillets, chamfers, revolves, holes, shells or patterns.
- `datagen/README.md` is the spec. 21 generator families (`datagen/families/`): flange, l_bracket, u_bracket,
  gusset_mount, mount_plate, pocket_plate, bar_link, stepped_shaft, pulley, bushing, enclosure, bearing_block,
  motor_mount, hex_hardware, knob_handle, gear_like, extrusion_profile, bent_sheet, rib_panel, random_mix,
  random_mix_hard. Written by parallel Claude sub-agents to the spec, each self-audited (check pass rate >= 0.9, most
  1.0; < 1 s/part; preview sheets reviewed by eye), then reviewed again by the main session.
- Conventions: literal CadQuery; build in XY then one final `.rotate`; edges picked with `near((x,y,z),...)`
  (`mm/cad_helpers.py`, added to every runtime: CadQuery's NearestToPointSelector compares edge *centres*, so circular
  edges could never be picked); canonical-ish frame (centred, longest side 100-200).
- `datagen/check.py`: literal code, builds, exactly one solid, BRepCheck valid, size/centre limits, not a sliver,
  deterministic rebuild. `datagen/preview.py`: contact sheets for review.
- Generation: `RUN=richgen_<i> SPLIT=train jobs/launch.sh richgen --shard <i> --per_shard 40000 ...` on cpu-upgrade
  (8 vCPU, $0.03/h). 28 train shards (20 x 18 named families, 8 x random_mix) ~1.1M parts; test: `test_0` (1489 parts,
  18 named families) and `test_1` (random_mix). ~22 KB per part (4 renders).
- **Job CPU gotcha:** inside HF Jobs `os.cpu_count()` returns the host's CPUs (64 on an 8-vCPU job). Pools sized from it
  oversubscribe and CAD builds time out (first test shard kept 458/1500; fixed: 1489/1500 in half the time). Every
  script now uses `mm/sysutil.usable_cpus()` (cgroup quota). This also explains the cloud cqiou job that lost parts.
- Baseline, current best model (`vlm_grpo_fullres`) on `test_0` (`scripts/predict_vllm.py --rich`,
  `scripts/rich_iou.py`): own IoU 1 view 50.6 / 4 views 55.5, invalid 9-11 %; worst on unseen features (enclosure 21,
  gear 22, bent sheet 26, knob 35 own IoU at 4 views; 26-55 % invalid). The "gt" IoU (23.5) is not meaningful for rich
  parts: renders are framed to the part, so absolute size (100-200) is unobservable; use "own".
- **Combined SFT `vlm_rich_v1`** (job 6ad8f3775275124786e2885b, H200, ~12 h, ~$60): from `vlm_grpo_fullres`,
  `train_vlm_cq.py --rich data/rich/train --rich_p 0.4 --revision data/revision --revision_p 0.15`, lr 2e-5, 10k
  steps. Rich test (`results/vlm_rich_v1_rich`), own IoU: full test (1989) view1 70.4 / view4 77.2, invalid 4.7-5.1 %;
  paired on `test_0` (1489) vs `vlm_grpo_fullres`: view1 50.6 -> 72.4 (+21.8 +- 0.8), view4 55.5 -> 79.5 (+24.0 +-
  0.9). Most of the gain came after step 2500 (60.4 then). Weakest families at view4: bent_sheet 48, l_bracket 62,
  enclosure 62, extrusion 64, random_mix_hard 64 (IR 21 %). **DeepCAD test regressed** (`results/vlm_rich_v1_test`,
  gt IoU): view1 86.6 -> 81.2, view4 91.6 -> 87.9, view1+expert 89.1 -> 88.6, expert 79.8 -> 79.7. Imitation training
  after RL gives back most of the RL gain on image modes; the GRPO top-up on both tasks (`vlm_grpo_rich`) is meant to
  recover it.

### Tier 2: build-inspect-fix revision turn (done)
- Prompt: `mm.vlm_cad.revision_text` (task + previous program + build error, or its render as a 2nd image with the
  input cameras). Multi-image support in `_messages` / `encode_batch`.
- Data: `scripts/build_revision.py` (job `revdata`, `/work/data/revision.tar`) from the RFT samples: 46,057 examples
  (greedy attempt + one flawed sample per part; 36k fix-to-GT, 9.7k keep, 1.6k with real build errors).
  Trained as a share of the SFT mix (`train_vlm_cq.py --revision`, keep:fix sampled 1:1).
- Inference/eval: `scripts/revise_vllm.py` (job `revise`): turn 1, build + render or error, turn 2; a revision that
  fails to build is dropped.
- **Result, DeepCAD test with `vlm_rich_v1`** (`results/revise_rich_v1_dc`, job revise ~20 min on A100), gt IoU /
  invalid: view1 81.0 / 2.0 % -> r1 85.2 / 0.4 % -> r2 85.3; view4 88.3 / 1.5 % -> r1 90.9 / 0.3 % -> r2 91.0 (novel
  84.6 -> 87.6). Round 1 changes 23-31 % of programs; round 2 adds ~0.1. Half the gain is repaired build failures, the
  rest is geometry fixed from the render comparison. (The untrained `vlm_grpo_fullres` got nothing from a revision
  turn, so the gain comes from the revision training data.)
- **Rich test with `vlm_rich_v1`** (`results/revise_rich_v1`): the revision turn *hurts*: own IoU 77.1 -> r1 62.1 ->
  r2 63.0 (it rewrites 87 % of programs; the revision data was DeepCAD only). **Render-agreement guard**
  (`scripts/revise_guard.py`: keep a revision only if its render matches the input views better, pix score at 128 px,
  no GT): rich 77.1 -> 80.3 (r1) / 80.4 (r2); DeepCAD view1 81.0 -> 85.3 / 85.6, view4 88.3 -> 91.1 / 91.3. The guard
  is free at inference (one render per candidate) and makes the revision turn safe everywhere. Rich revision data
  (GT always available) is the obvious fix for the turn itself.

### RL top-up on both tasks (`vlm_grpo_rich`; job 6ad9a27d0a35baab53a26a05)
`RUN=vlm_grpo_rich INIT=results/vlm_rich_v1/model RICH=1 STEPS=600 jobs/launch.sh vlmgrpo --rich data/rich/train
--rich_p 0.5` (H200, ~60 s/step: rich scoring dominates; ~10 h, ~$50). Half the prompts are rich parts (images only,
reward own IoU), half DeepCAD (gt IoU); invalid -0.5. Validation: DeepCAD view1 81.5 -> 85.6 at step 50, then flat
85.4-87.3; view4 90.7 -> 91.5-92.8; view1+expert 90.4 -> 90.8-91.7; rich view4 77.6 -> 76.5-80.0 (flat).
**Step-400 checkpoint, test** (`results/revise_grpo_rich_s400{,_dc}`, revise jobs, 1 round, guard):
| input | turn 1 | + revision | + guarded revision | previous best (vlm_grpo_fullres, single) |
|---|---|---|---|---|
| DeepCAD view1 (gt) | 84.6 | 85.9 | 86.1 | 86.6 |
| DeepCAD view4 (gt) | 90.9 | 90.9 | 91.7 | 91.6 |
| DeepCAD view1+expert (gt) | 89.2 | 89.7 | 90.1 | 89.1 |
| rich view1 (own, 1989) | 73.4 | 60.1 | 74.3 | ~50.6 (test_0) |
| rich view4 (own, 1989) | 80.4 | 65.2 | 81.4 | ~55.5 (test_0) |
Paired single-pass vs previous best: DeepCAD view1 -1.99 +- 0.38, view4 -0.73 +- 0.32, view1+expert +0.02 +- 0.29;
rich test_0 view1 +22.7 +- 0.75, view4 +25.1 +- 0.85. RL added +3.3 rich view4 over vlm_rich_v1 (77.1 -> 80.4).
Paired guarded revision vs previous best (single): view1 -0.47 +- 0.34, view4 +0.14 +- 0.30, view1+expert
+0.96 +- 0.28 (`guard_picks.pkl`). So: tied on DeepCAD images, better with text, +25 on rich parts.
**Step 600 (final, `results/vlm_grpo_rich/model`; `results/revise_grpo_rich{,_dc}`)**: DeepCAD gt IoU turn 1 /
revision / guarded: view1 85.9 / 87.0 / **87.1**, view4 90.9 / 91.3 / **91.8**, view1+expert 89.0 / 89.4 / **89.9**;
rich own view1 72.7 / 60.1 / 73.5, view4 80.2 / 65.2 / **81.4**. Paired vs `vlm_grpo_fullres` (single): one answer
view1 -0.68 +- 0.32, view4 -0.73 +- 0.32, view1+expert -0.13 +- 0.30; **guarded revision view1 +0.55 +- 0.29, view4
+0.23 +- 0.29, view1+expert +0.71 +- 0.28**. Step 600 > step 400 on DeepCAD view1 (+1.0 guarded); chosen as final.
Gallery: `scripts/gallery_rich.py` -> bucket `results/gallery/gallery_rich_view4.png`. A transient pip download
error killed one revise job at install; relaunching unchanged worked.

### Rich-part revision data (`vlm_rev_v2`; Oct 23)
- Data: `scripts/sample_rich_rev.py` (job `richrev`, H200, ~3.5 h, ~$20; scoring/rendering 45k attempts dominates):
  `vlm_grpo_rich` attempts on 15k rich train parts (shards 0-3, 20-21; greedy + 2 samples at T 0.8), scored own IoU
  vs the generator program -> 25,647 rows -> `/work/data/rich_revision.tar`. Greedy own IoU 73.6 on train parts;
  only 2.9 % of attempts reach own 0.98, so `train_vlm_cq.py --rev_keep_rich 0.95` relabels attempts >= 0.95 as keep.
- Training: from `vlm_grpo_rich`, `--revision data/revision data/rich_revision --revision_p 0.5 --rich_p 0.2 --lr 5e-6
  --steps 2000` (each revision dir weighted equally, keep:fix 1:1 within a dir), ~6 s/step, ~3.5 h, ~$18. As before,
  imitation erodes the RL gains on turn 1 (DeepCAD val view1 81.9 vs 88.9), so it is used **only for the revision turn**
  (`revise_vllm.py --revise_model`; turn 1 stays `vlm_grpo_rich`, two vLLM engines at 0.42 GPU memory each).
- Test (`results/revise_v2_{rich,dc}`): the unguarded rich revision is no longer harmful (view4 80.2 -> 80.2, was ->
  65.2; view1 72.4 -> 72.2) but adds nothing on its own; it still loses on the weakest families (bent sheet 52.6 ->
  51.0, enclosure 63.6 -> 60.6, L-bracket 66.3 -> 62.4) and gains on bushing, stepped shaft, rib panel. With the
  guard, paired vs the single-model guarded pipeline: rich view1 +1.01 +- 0.33 (74.5), view4 +0.75 +- 0.32 (82.1);
  DeepCAD view1 -0.39 +- 0.19 (86.8), view4 -0.11 +- 0.16 (91.7), view1+expert +0.21 +- 0.17 (90.1).
- Verdict: a small rich gain at the cost of a second model. The single-model guarded pipeline stays the default;
  the revision turn cannot fix what the model cannot see how to build (weak families need better first attempts:
  more/better data for those families, or RL focused on them).

### Real parts: Fusion 360 Gallery check (Oct 24)
- Test set: `scripts/prep_real.py` on the Fusion 360 Gallery segmentation release (`s2.0.1_extended_step.zip`, 42,912
  STEP files of user designs, per-face labels). 150 parts each of revolve / chamfer / fillet / plain (priority in that
  order), one valid solid, <= 120 faces (median 8-17), rendered with our cameras; layout of a rich shard, GT program
  `r = cq.importers.importStep("data/rich/real/0/step/<name>.stp")`. Bucket `data/rich/test_real.tar` (unpacked by
  `RICH_TEST=1` into `data/rich/real`). Scored with own IoU (rich_iou.py; "gt" is meaningless here).
- Result (`results/real_old`, `results/real_new`), own IoU, paired on 600 parts:
  | | old `vlm_grpo_fullres` | new `vlm_grpo_rich` one answer | new + guarded revision |
  |---|---|---|---|
  | view4 | 59.9 (IR 6.3 %) | 57.5 (IR 10.5 %), -2.33 +- 1.25 | **63.6**, +3.76 +- 1.05 |
  | view1 | 57.0 (IR 6.8 %) | 54.4 (IR 7.5 %), -2.59 +- 1.01 | **59.1**, +2.14 +- 0.86 |
  Per group at view4 (old -> new single): plain 73.4 -> 71.5, chamfer 60.2 -> 56.9, fillet 58.4 -> 50.5 (IR 19 %),
  revolve 47.3 -> 51.2. **The +25 on the rich test does not transfer**: it measured the generators' distribution. On
  real parts the new model writes generator-style fillet/chamfer code that fails on real geometry (invalid solid,
  BRep command not done, no suitable edges) and sometimes mixes CAD-Recode sketch syntax into broken code. The
  revision + guard repairs most of it (IR 10.5 -> 3.7 %).
- Fix direction: rich data that is less templated (varied construction order, sketch-based profiles, fillets
  chosen by geometry rather than fixed recipes), or RL on real-part images (reward = own IoU vs STEP) once a
  train split of real STEP files is held out.

### Orientation search at inference (`scripts/orient_fix.py`; Oct 24)
- Failure analysis on the weak rich families: the part is often built right but turned wrong (wrong final
  `.rotate`, L legs swapped). `orient_fix.py` tries the 24 axis-aligned rotations of each predicted solid (tessellate
  once, rotate the triangles, render the input cameras at 128 px), keeps the best render agreement with the input
  views (pix score) if it beats the program as written by > 0.5 grey levels, and appends `r = r.rotate(...)` lines
  (still a plain program). No GT, no training. Slow in pure Python (96 renders per part at view4): run as job
  `orient` on cpu-upgrade ($0.03/h, ~2-3 h per 2000 parts x method), which also scores the result.
  (`scripts/rot_iou.py`, a GT-side diagnostic, undercounts: trust orient_fix + rich_iou.)
- Results, own IoU (rich, real) / gt IoU (DeepCAD), turn 1 -> + orient:
  rich test (`results/orient_rich_v{4,1}`): view4 80.2 -> **83.9** (264 of 1989 rotated), view1 72.7 -> **75.7**;
  per family view4: bent sheet 52.6 -> 66.0, L-bracket 66.3 -> 80.1, extrusion 66.3 -> 79.1, enclosure 63.6 -> 69.2.
  Real (`results/orient_real_*`): new view4 57.5 -> 59.9, r1 59.8 -> 61.1; new view1 54.4 -> 56.0; old model
  unchanged (59.9 -> 59.9, 57.0 -> 56.7): the wrong-orientation habit comes from the rich training data.
  DeepCAD (`results/orient_dc_v{4,1}`): view4 90.9 -> 91.0 (29 rotated), view1 85.9 -> 85.8 (108): harmless.
- **Full pipeline on real parts** (orient both turns, then the guard; `results/orient_real_new{4,1}/guard.json`):
  view4 **65.0** vs old 59.9 (+5.16 +- 1.05 paired), view1 **60.1** vs 57.0 (+3.13 +- 0.90).
- Recommended inference: `vlm_grpo_rich` turn 1 -> orient -> revision turn -> orient -> guard (render agreement).

### Online RL on real parts (`vlm_grpo_real`; Oct 25, extra $100 budget)
- Train split: `scripts/prep_real.py --shard k --n_shards 4 --per_cat 1000 --exclude_designs datagen/real_test_designs.txt`
  (job `realgen`, cpu-upgrade, ~1 h, cents): 14,165 Fusion 360 parts (revolve ~4k, fillet 4k, plain 4k, chamfer ~2.2k
  = all available), no design shared with the 600-part test set (design id = name up to the first "_"), in
  `/work/data/rich/real_train_{0..3}.tar` (`REAL=1` unpacks them).
- `train_vlm_grpo.py --rich data/rich/train data/rich/real_train --rich_w 0.25 0.75 --rich_p 0.6` (several weighted part
  sources, each with its own 128-part validation: `rich_view4`, `real_train_view4`), from `vlm_grpo_rich`, 600 steps,
  ~50 s/step on an H200. Prompts: 45 % real, 15 % generated, 40 % DeepCAD.
- Validation real_train_view4 (128 parts) 61.1 -> 60.1 / 61.2 / 61.1 -> 62.8 at step 200 (noisy); DeepCAD and
  generated flat. **Real test at step 200** (`results/real_grpo_real_s200`), own IoU, paired vs `vlm_grpo_rich`:
  view4 one answer 57.5 -> **62.4 (+4.89 +- 1.04)** (IR 10.5 -> 6.7 %; fillet 50.5 -> 58.7, revolve 51.2 -> 55.0),
  guarded revision 63.6 -> **65.8 (+2.23 +- 0.79)**; view1 54.4 -> 57.6 (+3.17 +- 0.80), guarded 59.1 -> 61.1.
  The first answer now beats the old `vlm_grpo_fullres` on real parts (62.4 vs 59.9).
- Later validation: real_train_view4 64.7 (s400) -> 66.5 (s600); DeepCAD view4 93.3, view1 87.7 at s600; generated
  dipped to 71.8 (s450) and recovered to 76.4. Step 400 on the full tests: real view4 62.4 / guarded 67.0, generated
  view4 77.7 (-2.5 vs vlm_grpo_rich).
- **Final, step 600 = `results/vlm_grpo_real/model`** (`results/final_{real,rich,dc}`; orientation search on both turns
  `results/or_final_*`, merged + guard in `results/final_*_o/guard.json`). Full pipeline = turn 1 -> orient ->
  revision -> orient -> guard. Paired vs the pre-phase best `vlm_grpo_fullres` (one answer):
  | test | metric | old | step 600 one answer | step 600 full pipeline | paired diff (pipeline) |
  |---|---|---|---|---|---|
  | real view4 (600) | own | 59.9 | 64.5 | **67.3** | +7.41 +- 1.02 |
  | real view1 | own | 57.0 | 59.5 | **62.4** | +5.42 +- 0.87 |
  | DeepCAD view4 (1997) | gt | 91.6 | 91.2 (-0.38 +- 0.30) | **92.0** | +0.42 +- 0.28 |
  | DeepCAD view1 | gt | 86.6 | 86.5 (-0.06 +- 0.30) | **87.0** | +0.43 +- 0.31 |
  | DeepCAD view1+expert | gt | 89.1 | 89.2 (+0.02 +- 0.31) | **89.9** | +0.78 +- 0.30 |
  | generated view4 (test_0, 1489) | own | 55.5 | – | **81.4** | +25.9 +- 0.8 |
  | generated view1 (test_0) | own | 50.6 | – | **73.8** | +23.2 +- 0.7 |
  Full generated test (1989): one answer view4 78.8 (vlm_grpo_rich 80.2), pipeline 82.2. Real per group (one answer
  view4): fillet 64.2 (vlm_grpo_rich 50.5), chamfer 64.9, revolve 55.7, plain 73.0. The one-answer model alone now ties
  the old best on DeepCAD and beats it on real parts (+4.6). Cost: RL ~9 h H200 (~$44) + data/evals ~$8.
- **Second real-part RL run `vlm_grpo_real2`** (from vlm_grpo_real, 400 steps, `--rich_w 0.4 0.6 --seed 1`: 24 %
  generated, 36 % real, 40 % DeepCAD; ~5.5 h, ~$30). Validation real 66.8 -> 67.7, generated 80.0 -> 81.3 (the larger
  generated share stopped the dip). Test (`results/final2_*`, eval chain
  `final_chain.sh`-style: raw score, orient jobs, merge, guard, paired): full pipeline real view4 **68.0** (+0.77 +-
  0.65 vs vlm_grpo_real; +8.18 +- 1.01 vs vlm_grpo_fullres), view1 62.6; DeepCAD view4 91.9 / view1 87.1 /
  view1+expert 90.0 (+-0.1 vs vlm_grpo_real; +0.3 to +0.8 vs vlm_grpo_fullres); generated view4 83.1 (+0.94 +- 0.32),
  view1 74.9. One answer: real view4 65.1, DeepCAD view4 91.4 / view1 86.5. Diminishing returns: a second round
  of the same RL adds < 1 point.

### Qwen3-VL-4B pilot (`vlm4b_sft`; stopped Oct 27)
- `train_vlm_cq.py --model Qwen/Qwen3-VL-4B-Instruct --grid_side 896 --rich_p 0.3 --revision data/revision
  data/rich_revision --revision_p 0.1 --lr 1e-4 --steps 12000 --bs 4 --accum 8` (job 6ae067ce3fb22a235dd27986).
  Gotchas: the job image's old `brotli` breaks Hub downloads of new base models (`process() takes no keyword
  arguments` in httpx2) -> `pip install -U "brotli>=1.2"` in the vlmcq stage; bs 8 OOMed at step 250 on a long
  multi-image batch -> bs 4 x accum 8 + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. ~6.9 s/step on an H200.
- DeepCAD validation (gt IoU) view4 / view1 / view1+expert: step 3000 65.0 / 55.1 / 66.2; step 6000 76.9 / 66.4 /
  76.1. The 2B's first SFT (`vlm_cq_v1`, 448 px views, 30k-step schedule) was at 72.4 (5k) and 79.1 (10k), i.e.
  ~73.7 at 6k: 4B only ~3 points ahead per step, with a more diluted mix. Projected ~90-91 after a 12k SFT + short
  RL, below `vlm_grpo_real2` (~92), so **stopped at step ~6000 (~$58 spent; no checkpoint kept)**. A fair 4B test
  needs the 2B's full step count (~30k SFT + RL, ~$300+).

### Claude Opus 5.5 zero-shot on real parts (`results/claude_real`; Oct 31)
- `scripts/claude_baseline.py submit --rich data/rich/real --modes view4 view1 --effort high` (full-feature prompt:
  fillets, chamfers, revolves, holes, shells allowed; batch API, 1200 requests, ~$11.6). Own IoU, paired on 600 parts:
  | input | Claude | vlm_grpo_fullres | vlm_grpo_real2 one answer | vlm_grpo_real2 pipeline |
  |---|---|---|---|---|
  | view4 | **66.5** (IR 1.2 %) | 59.9 (-6.6 +- 1.3) | 65.1 (-1.3 +- 1.2) | **68.0** (+1.6 +- 1.1) |
  | view1 | 50.3 (IR 1.7 %) | 57.0 (+6.7) | 59.5 (+9.3) | **62.6** (+12.3 +- 1.2) |
  Per group view4: chamfer 67.9, fillet 64.8, plain 72.2, revolve 61.0. Unlike DeepCAD (Claude 83.4 vs our 91+, where
  DeepCAD's own frame/style conventions dominate), on real designs with 4 views a frontier model zero-shot is about
  level with our best trained 2B and almost never writes code that fails to build. With one view ours is far better.
- Implications: Claude is a strong teacher for real parts (its programs on real train parts, verified against the
  STEP, as SFT/RFT targets: ~1 cent per part via batch); and a Claude + ours ensemble picked by render agreement is
  a cheap upper-bound test.

### Claude teacher data on real parts (`vlm_teacher_sft`; Nov 2) — SFT on it failed
- Data: `claude_baseline.py submit --rich data/rich/real_train --sample --n ... --exclude_batch ...` (3 batches, all
  14,165 real train parts, view4, $140.50; own IoU 65.5 / 65.4 / 66.0) + `retry --src ... --below 0.8` (guided second
  attempt with the render of its own program or the build error; 8,299 parts, $143.90; on batch 1's weak parts 47.4 ->
  54.8, better on 66 %). `scripts/build_teacher.py` -> `data/claude_teacher/{teacher,revision}.parquet` (bucket
  `data/claude_teacher.tar`): 7,244 targets with own >= 0.8 (mean 0.905; 5,866 first, 1,378 retry; plain 2,489, fillet
  1,812, revolve 1,810, chamfer 1,133) and 1,242 revision examples. Claude-vs-ours per-part pick on the real test by
  render agreement: 72.8 (ours one answer 65.1, Claude 66.5; `results/ens_real`).
- SFT `RUN=vlm_teacher_sft` (job 6ae7f75ec78863f9c62ffec7) from `vlm_grpo_real2`: `--teacher ... --teacher_p 0.3
  --rich_p 0.1 --revision data/revision data/rich_revision data/claude_teacher --revision_p 0.1 --lr 1e-5 --steps 3000`
  (~4 s/step, ~$22). Loss started at 4.35 (Claude's multi-line style vs our one-line chained programs), 0.42 by 500.
  DeepCAD val gt IoU view4 / view1 / view1+expert: s1500 72.0 / 62.5 / 90.4, s3000 74.7 / 66.8 / 90.6 (start ~92.4 /
  ~88 / ~90.9; own IoU 84.0 at view4: frame/scale drift towards Claude's conventions plus worse shapes). **Real test
  own IoU view4 65.1 -> 33.5 (s1500) -> 37.1 (s3000), invalid ~29-32 %** (`results/real_teacher_s{1500,3000}`). Broken
  outputs: repetition loops (~20 %), Claude-style fillets/chamfers that fail (BRep command not done, no suitable
  edges), syntax errors. Off-policy imitation of a different coding style breaks the model; **not used, no RL top-up**.
- What to do with the teacher data instead (not tried): rewrite Claude's programs into our one-line style and check
  each still builds the same shape; or keep our own style via rejection sampling on real train parts and use Claude
  only as a reference; or a low share (~5 %) followed by RL.

### DeepSeek V4.1 Flash zero-shot on real parts (`results/deepseek_real`; Nov 2)
- Served by HF inference providers (router, billed to the HF account; no GPU of ours): `scripts/router_baseline.py
  --model deepseek-ai/DeepSeek-V4.1-Flash --rich data/rich/real --modes view4` (same image + full-feature prompt as
  Claude; 8 parallel requests, resumable). ~21k output tokens per answer (mostly reasoning; 32k cap), 437 prompt
  tokens per request (the provider seems to shrink the image a lot). view1 not run.
- view4, 600 parts, own IoU: **19.2** (invalid 30.5 %; chamfer 18.8, fillet 19.0, plain 20.4, revolve 18.8) vs Claude
  66.5 (-47.2 +- 1.3 paired) and our one answer 65.1. Not a useful benchmark or teacher for this task.

### Robustness check (`scripts/render_variants.py`, `results/rob_*`; Nov 2)
The 600 real test parts re-rendered six ways (bucket `data/rich/test_robust.tar` -> `data/rich/robust/<variant>`):
cameras rotated up to 15 / 30 deg, other light side + darker shading + grey background, steel-blue tint, no edge lines,
160 px blur. `vlm_grpo_real2`, one answer, own IoU, paired vs our normal renders (view4 65.1 / view1 59.5):
| variant | view4 | view1 |
|---|---|---|
| color | 61.6 (-3.5) | 46.7 (-12.8) |
| noedge | 59.1 (-6.0) | 53.3 (-6.2) |
| lowres | 57.7 (-7.5) | 48.4 (-11.1) |
| light | 52.3 (-12.8) | **18.8 (-40.7)** |
| cam15 | **36.2 (-28.9)** | 44.7 (-14.8) |
| cam30 | **31.3 (-33.9)** | 29.7 (-29.8) |
(s.e. ~1; invalid rates unchanged at 3-7 %.) The model is tied to our exact cameras and render style: "level with
Opus" holds only on our renders. Fix in progress: `rand_*` variants (per part a random mix of camera jitter <= 30 deg,
light, background, tint, edges, blur) of all real train parts (job `variants`, `/work/data/rich/real_rand_{0..3}.tar`,
`RAND=1` unpacks to `data/rich/real_rand/rand_{a,b}/<shard>`) as extra RL / SFT inputs.

### Detail score (`mm/detail.py`; in `rich_iou.py` and `train_vlm_grpo.py --detail_w`; Nov 2)
Volume IoU barely sees fine features (missing 4 fillets: own IoU 0.989; missing chamfer 0.978; missing 2 small holes
0.979). `detail = 0.5 surf + 0.25 topo + 0.25 faces`, after fitting both solids to their own unit box: surf = surface
F-score at tau 0.5 % / 1 % (exact point-to-mesh distance via trimesh, needs `rtree`), topo = 1 / (1 + |genus diff|)
(Euler-Poincare on the B-rep), faces = face-type histogram overlap (plane / cylinder / cone / sphere / torus / other).
Unit checks: identical 1.00; missing fillets 0.88, chamfer 0.85, 2 small holes 0.75; holes moved 0.97. ~0.4 s/call.
Real test, view4, paired ours (`vlm_grpo_real2` one answer) vs Claude: own IoU 65.1 vs 66.5; detail 67.5 vs 69.7
(-2.2 +- 0.9); surf **63.6 vs 59.6 (+4.0)**, topo **81.6 vs 90.4 (-8.8)**, faces **61.0 vs 69.2 (-8.2)**. Ours fits
surfaces better but drops holes and fillet/chamfer faces more often. Of our answers with own IoU >= 0.9, 17 % have
detail < 0.8. Use detail alongside own IoU from now on; RL reward planned as 0.6 own + 0.4 detail.

### Self-improvement + robustness (`vlm_self_sft` -> `vlm_grpo_self`; Nov 3-9) — NEW BEST
- Sampling (`scripts/sample_real.py`, job `selfsample`, A100, ~16 min/shard): `vlm_grpo_real2` greedy + 8 samples (T 0.8)
  on all 14,165 real train parts, view4; scored by 4 `richiou` jobs (cpu-xl, ~5 h each with detail). Score = 0.6 own +
  0.4 detail: greedy 66.5, best-of-9 74.0; best beats greedy by > 0.02 on 45 %, > 0.10 on 20 %.
- Targets (`scripts/build_self_targets.py --aug data/rich/real_rand/rand_{a,b}`, bucket `data/self_real.tar`, `SELF=1`):
  7,110 parts with score >= 0.8 (mean 0.926; 67 % from samples) + 14,220 copies paired with the randomised renders.
- SFT `vlm_self_sft` (job 6ae942750e0338d1bb7ec7b3, from vlm_grpo_real2, `--teacher data/self_real/targets.parquet
  --teacher_p 0.3 --rich_p 0.1 --revision_p 0.05 --lr 1e-5 --steps 2000`, ~3.7 s/step, ~$12): loss ~0.2 throughout
  (own style, no clash); DeepCAD val view4 92.2 / view1 86.0. Real test view4 65.1 -> 63.1 (-2.0), but robustness
  jumps: cam15 36.2 -> 52.4, cam30 31.3 -> 46.9, light 52.3 -> 62.5; view1 light 18.8 -> 39.4.
- GRPO `vlm_grpo_self` (job 6ae965260e0338d1bb7ee08c, from vlm_self_sft, `--rich data/rich/train data/rich/real_train
  data/rich/real_rand/rand_a data/rich/real_rand/rand_b --rich_w 0.3 0.4 0.15 0.15 --rich_p 0.6 --detail_w 0.4`,
  RAND=1): ~2.3 min/step with 4 validation sets + detail scoring, hit the 12 h timeout at ~step 320 of 400 (~$60);
  **checkpoint = step 300**. Validation step 0 -> 300: real own/detail 63.5/67.8 -> 66.2/69.8, rand_a 55.3 -> 57.2,
  rand_b 52.2 -> 55.1, DeepCAD view4 91.5 -> 93.8, view1 85.4 -> 88.4, generated 76.2 -> 75.6.
- **Test, one answer, paired vs vlm_grpo_real2** (`results/gself_*`), own IoU (detail):
  | input | real (normal) | cam15 | cam30 | light |
  |---|---|---|---|---|
  | view4 | 65.1 -> **66.5** (+1.3 +- 0.9; detail 68.8) | 36.2 -> **54.4** (+18.2) | 31.3 -> **47.1** (+15.9) | 52.3 -> **64.5** (+12.2) |
  | view1 | 59.5 -> **59.9** (+0.4) | 44.7 -> **50.4** (+5.7) | 29.7 -> **38.0** (+8.3) | 18.8 -> **42.8** (+24.0) |
  DeepCAD (gt): view4 91.0 (vs 91.4), view1 86.5 (=), view1+expert 89.3, expert 79.8 — level. One answer on real
  parts now equals Claude Opus 5.5 zero-shot (66.5 vs 66.5; detail 68.8 vs 69.7) and is far more robust to lighting
  than before; camera rotations still cost 12-19 points. Full pipeline (orient + guarded revision) not yet run on it.

### Rotation diagnosis, full pipeline and best-of-9 on `vlm_grpo_self`; quiddity feature check (Nov 17)
- **Camera rotation loss is shape, not orientation** (`scripts/aligned_iou.py`: ICP from the 24 axis rotations, own IoU
  after the best rigid alignment; `results/aligned/`). view4 own -> aligned: normal 66.5 -> 68.8, cam15 54.4 -> 57.6,
  cam30 47.1 -> 51.1. Paired drop vs normal: cam15 -12.1 (aligned -11.2), cam30 -19.3 (aligned -17.7). Of parts losing
  > 0.1, rotation recovers more than half the loss for 19/264 (cam15), 32/347 (cam30). Jittered views (each view tilted
  differently) make the model misread geometry; fix by training on more varied cameras, not by inference search.
- **Full pipeline** (revise job `gfull_real`, orient `gor_real_view{4,1}`, merged + guard `results/gfull_real_o`):
  real view4 **69.0** (vs vlm_grpo_real2 pipeline 68.0, +0.93 +- 0.80; vs Claude 66.5, **+2.51 +- 1.09**), view1 62.3
  (-0.25 +- 0.77 vs real2; +12.1 vs Claude).
- **Best-of-9 by render agreement** (`selfsample` job with RICH_TEST=1 -> `results/gbon_real_0`, richiou job,
  `scripts/pick_render.py`): greedy + 8 samples (T 0.8), pick by pix agreement with the 4 input views (no GT). own /
  detail: greedy 66.7 / 69.2; best-of-3 69.9 / 72.0; best-of-5 71.1 / 72.9; **best-of-9 71.9 / 73.6** (valid 99.7 %);
  oracle 75.4. Paired: +5.22 +- 0.64 vs greedy (150 parts better by > 0.05, 27 worse), **+5.44 +- 1.07 vs Claude
  Opus 5.5** (detail 73.6 vs 69.7), +2.93 +- 0.62 vs the full pipeline. Cheapest strong inference: best-of-9.
- **Feature-level check with quiddity** (`scripts/feature_match.py`; rule-based STEP feature recogniser, Apache-2.0,
  `pip install quiddity`; both solids fitted to a 100-unit box, features matched by family, axis line within 5 units,
  size within 25 %; `results/feat/`). view4, 600 real parts, features predicted / recall / precision (GT count):
  all 3677 / 0.25 / 0.45 ours vs 5210 / 0.37 / 0.47 Opus (6540 GT); holes 464 / 0.40 / 0.59 vs 684 / 0.60 / 0.60 (683);
  fillets 107 / 0.02 vs 524 / 0.10 (1058); chamfers 105 / 0.07 vs 482 / 0.09 (512); step levels 0.44 vs 0.68; slots
  0.24 vs 0.65; turned steps 0.37 vs 0.79. We under-produce features (about half the GT count); Opus writes as many
  as the GT but places small fillets/chamfers badly too. ~0.1 s per part: usable as an RL reward term.

### Multi-turn feature edits + quiddity reward (`vlm_feat_sft` -> `vlm_grpo_feat`; Nov 17-18) — no gain
- Idea (user's): make modelling a multi-turn edit loop with a feature check in the loop. quiddity
  (`mm/features.py`: STEP face ids -> OCC faces, `recognise`, `defeature`, `summary`) reads the attempt's features
  ("1 x hole d7.25 through; 2 x turned step"), shown in the revision prompt (`revision_text(..., features=)`,
  `revise_vllm.py --features`).
- Data (`scripts/build_feature_edits.py`, job `featedit`, cpu-xl): delete 1-2 feature ops (fillet/chamfer/hole/
  sub-shape cut/union/sketch cut) from our verified real-part programs and generator programs; B must build, quiddity
  or volume must see a change, volume change <= 40 %; train to restore A (+35 % keep rows) -> `data/feat_edits.tar`.
- SFT `vlm_feat_sft` (from vlm_grpo_self, 2000 steps, `--revision data/revision data/rich_revision data/feat_edits
  --revision_p 0.25 --teacher ... --teacher_p 0.25 --lr 1e-5`, ~$12): DeepCAD val view4 / view1 / view1+expert
  92.5 / 85.3 / 90.1 (vlm_grpo_self 93.8 / 88.4: the usual SFT erosion).
- GRPO `vlm_grpo_feat` (300 steps, `--feat_w 0.15 --detail_w 0.3 --edit_p 0.5`; per step half the rich prompts get a
  second turn: one turn-1 sample rendered + summarised, `group` edits sampled and rewarded, advantages per turn;
  H200, 9 h, ~$45). Infra fixes on the way: thread env forced to 1 in workers (OpenBLAS pthread failures crashed the
  pool on H200; scoring 133 s -> 12-33 s/step; the earlier vlm_grpo_self run was probably slowed the same way),
  token-capped micro-batches, `logits_to_keep`. Validation real own / detail / feat F1 / after edit turn:
  s0 64.0 / 68.3 / 45.3 / 65.0; s100 66.9 / 70.7 / 45.0 / 67.1; s200 **67.4** / 69.7 / 45.8 / 67.0; s250 63.4;
  s300 62.0 / 67.7 / 46.1 / 63.2. Feature F1 never moved; the edit turn adds 0-1 point (in training it mostly repairs
  broken starts: edit_better 10-15 %). `save()` overwrote one `model/` dir, so the s200 checkpoint is lost
  (fixed: `--keep_ckpts`, default on, keeps `model_s<step>`); a stale `.tmp` save from ~s100 was recovered as
  `results/vlm_grpo_feat_s100/model`.
- **Test, 600 real parts, view4, paired vs vlm_grpo_self** (`results/gbon_feat{,_s100}_0`, selfsample + richiou +
  pick_render): greedy own s100 65.9 (-0.75 +- 0.81), s300 66.0 (-0.62 +- 0.79); **best-of-9 own s100 71.9
  (+0.05 +- 0.65), s300 71.7 (-0.14 +- 0.60)**, detail 73.6 / 73.5 (= 73.6). Features of the greedy answer (s300 vs
  self, `results/feat/gbon_*_g.pkl`): predicted 4035 vs 3778, recall 0.263 vs 0.256, holes 0.42 vs 0.40, fillets
  0.05 vs 0.03. Full pipeline with the feature-aware edit turn not run (the model is not better).
- Verdict: no gain at ~$70. Readings: (1) feature F1 at weight 0.15 inside a noisy own-IoU reward is too weak a signal
  to change what the model writes; (2) the edit turn cannot add what the first answer missed when the model does not
  see the detail in the renders (fillets 2-5 % recall: small fillets are barely visible at 448 px per view);
  (3) val on 128 parts swings +-3, so keep every checkpoint and pick by val. Best model stays `vlm_grpo_self`.

### Converting our CadQuery to SolidCraft scripts (`scripts/to_solidcraft.py`; Nov 23)
- SolidCraft (tangency-labs/solidcraft, MIT/Apache, Rust; kernel = Rust port of SMLib from NVIDIA's usd-brep) runs JSON
  command scripts headless (`solidcraft-cli run s.json --out p.step`; built locally from source, ~22 min on 4 CPUs).
- Converter: runs the CadQuery program with hooks on the shape layer and records what each op did in world coordinates
  (profiles on explicit planes, extrude/revolve as new bodies, booleans as `solid.combine`, fillet/chamfer/shell by a
  point on each picked edge/face, moves folded into primitives or `solid.move` matrices); selectors never need
  translating. Checked by sampled-point IoU vs the CadQuery solid (an OCC boolean of two coincident solids from
  different kernels often fails and reports 0).
- 600 programs per source, built / identical (IoU >= 0.99) among those CadQuery builds and the converter supports:
  our model's answers on the real test 562/563, 99.3 %; our verified real-part targets 595/596, 99.7 %; CAD-Recode
  599/599, 99.7 %; generator programs 360/369 converted-and-built, 91.9 % identical (fillets 186/206, chamfers
  125/147 identical; failures are chamfer/fillet edge picks SolidCraft can't find after earlier features), but 225 of
  600 not converted yet (converter gaps: untraced shell/compound ops 122 - all enclosures and U-brackets - cones 54,
  mirror 33, tapered extrude 16; SolidCraft has all of these). Scripts are 4-8x longer than our CadQuery (JSON).
- Reading: the geometry carries over almost exactly, so a SolidCraft dataset can be made from ours mechanically; the
  costs are the converter gaps above and the verbose format (a compact text form of the same commands would be needed
  for a model to write it). Not tested: whether SolidCraft builds fillets that OCC fails on.

### CADGenBench and drawings: phase 0 of `PLAN_drawings.md` (Nov 24)
- CADGenBench (huggingface/cadgenbench): 49 drawing -> STEP and 32 STEP + text edit tasks on Mecado parts, scored
  0.4 shape + 0.4 interface + 0.2 topology (rigid alignment, no rescaling: size in mm counts); ground truth private.
  Leaderboard: HF agent baselines Claude Fable 5 0.45, Opus 4.7 0.37; fine-tuned Qwen3-VL-2B 0.04, 8B 0.09; top
  commercial agents ~0.87-0.90.
- Drawings (`scripts/make_drawing.py`): STEP -> SolidCraft (`file.insert_step`, coordinates kept) -> standard views
  (front/top/right/iso, first or third angle) -> our dimensions from the B-rep via `drawing.dimension.add` by 3D
  points (overall sizes, one diameter per hole centre + its position from a corner, a few radii) -> PNG (~3100 px).
  Views are found by projected side, not label (first-angle names differ). Refused dimensions are dropped and retried.
- Zero-shot dimension reading (`scripts/probe_dims.py`, job `dimprobe`, ~$4; 54 drawings of real parts, 329 known
  values; recall / precision of distinct numbers): 3100 px 2B 67.5 / 91, 4B 66.3 / 92, 8B 69.3 / 90; 1600 px 63.5 /
  87, 66.3 / 93, 68.1 / 90. Reading digits is not a size problem; on a real CADGenBench sheet the 2B read the numbers
  but labelled them all width/height and looped, the 8B described what they measure. Association is the open question.
- CADGenBench's evaluator on our parts (`scripts/cgb_score.py` + `scripts/interface_regions.py`: keep-out cylinders for
  holes, keep-in for bosses, from full cylinders of the GT; job `cgbscore`, 4 shards on cpu-xl, ~$12 incl. false
  starts). 600 real test parts (interface regions on 376), vlm_grpo_self, mean cad_score (valid / shape / interface /
  topology):
  | prediction | rescaled to the GT size ("fit") | as written ("raw") |
  |---|---|---|
  | one answer | 0.644 (0.92 / 0.66 / 0.61 / 0.85) | 0.221 (150 parts; fit on the same 150: 0.571) |
  | best-of-9 | **0.683** (0.97 / 0.68 / 0.61 / 0.84) | 0.238 |
  Paired best-of-9 - one answer (fit): +0.039 +- 0.006 (148 parts better by > 0.05, 46 worse). Reading: absolute size is
  the whole gap (0.22 -> 0.57 on the same parts); geometry and mating features hold up once sized. Not comparable to
  the leaderboard (our Fusion 360 parts from renders, our auto regions, GT size given).
- Gotchas: cadgenbench needs Python >= 3.12 and its own env (`uv venv -p 3.12`); `build123d>=0.13` pulls OCP 8 whose
  `Bnd_Box.Get()` breaks it, so pin `build123d<0.13` (OCP 7.9); never pip-install it into our env (it replaced OCP and
  broke CadQuery); needs `libegl1 libgl1 libusb-1.0-0`; its spawn-pool mesh guard idles to a 180 s timeout per part
  here, so set `CADGENBENCH_MESH_TIMEOUT_S=0` and time out per part ourselves; ~15-20 s per evaluation per CPU, slower
  under 16-way parallelism (~300 s each on cpu-xl): shard big runs.

### Drawing -> CadQuery pilot (`vlm_draw_pilot`; phases 1-2 pilot of `PLAN_drawings.md`, Nov 24)
- Data (job `drawgen`, cpu-xl on `IMAGE=python:3.12-trixie LIGHT=1`: the prebuilt `solidcraft-cli` in the bucket at
  `tools/solidcraft-cli` needs glibc 2.39; ~3 min per 600 drawings): `scripts/make_drawing.py --codes_parquet` on 20k
  CAD-Recode train programs and 10k generator programs (shard train_0, 19 families) -> `/work/data/draw_{recode_a,
  recode_b,gen_train}.tar` (9,760 + 9,757 + 9,047 drawings; median 6 / 6 / 14 dimensions; ~2070 px PNG at 125 dpi);
  held-out `draw_val` = 300 CAD-Recode val + 300 generated test_0 programs -> 548 drawings. Failures are mostly
  SolidCraft export "collapsed curve" on tiny edges (skipped).
- Training: `train_vlm_cq.py --drawings ... --drawing_p 0.7 --drawing_side 2048` (drawings are fed at <= 2048 px,
  ~2,900 image tokens; `set_pixel_range` raises the processor's budget, which would otherwise shrink them to ~1056 px),
  from `vlm_grpo_self`, 1000 steps, bs 4 x accum 8, lr 1e-5, rest of the mix = the usual DeepCAD/CAD-Recode renders.
  ~15 s/step on an H200 (4.2 h, ~$22). Loss 0.48 (s50) -> 0.22 (s1000). DeepCAD val after: view4 91.6, view1 86.6
  (render skills kept).
- Eval (`scripts/eval_drawings.py`, job `draweval`; abs IoU = both solids centred, no rescaling; size err = mean
  relative error of the sorted bbox extents), 548 held-out drawings:
  | | vlm_grpo_self (no drawing training) | vlm_draw_pilot |
  |---|---|---|
  | valid | 80.7 | **95.4** |
  | abs IoU (CAD-Recode / generated) | 0.6 (0.6 / 0.5) | **54.8 (67.0 / 41.4)** |
  | own IoU | 0.7 | 65.7 |
  | median size error | 0.52 | **0.048** |
  | public CADGenBench sheets that build | 0 / 6 | 2 / 6 |
  Size ratio pred / GT (sorted extents): CAD-Recode median 0.99-1.00, 10-90 % 0.98-1.00; generated median 1.00 but
  0.76-1.55 (structure right, some dimensions misread on busy sheets). Gallery: bucket `results/draweval_pilot/gallery.png`.
- Reading: a 2B learns drawing -> CAD in millimetres from 28k synthetic drawings in 1k steps. Weak spots: busy
  generator drawings (more dims, more features), and real CADGenBench sheets (A2, notes, detail views, sheet metal).

### Drawings phase 2A + 2B: more realistic drawings, longer SFT, best-of-N picker (`vlm_draw2`; Nov 24-25)
- Drawing style v2 (`scripts/make_drawing.py`): level dimensions (planar steps between min and max on each axis), an
  "ALL RADII r UNLESS OTHERWISE MARKED" note when >= 3 arcs share a radius, random A4 / A3 / A2 sheet, auto dpi (~2400 px
  wide). Median dimensions per drawing: CAD-Recode 11, generated ~20 (style v1: 6 / 14).
- Real-part programs: the Fusion 360 Gallery STEP files are normalised (longest side 20), so the real size is unknown;
  `scripts/scale_program.py` rescales our verified real self targets by a factor from {0.1, 0.2, 0.25, 0.5, 1}
  (longest side 20-200 mm), rescaling length literals only and checking bbox and volume (7,103 / 7,110 kept).
- Data (job `drawgen`, sources in bucket `data/drawsrc2/`): `draw2_recode_{c,d,e,f}` 40k new CAD-Recode train
  programs (~38.9k drawings), `draw2_gen_a` (train_0, unused 15k, 13,452), `draw2_gen_b` (train_20 random_mix /
  random_mix_hard, 13,989), `draw2_real` (6,948), `draw2_val2` = the 600 `draw_val` programs redrawn in style v2 (548).
  Failures (~2-10 %) are SolidCraft export errors, skipped. ~$10 on cpu-xl.
- SFT `vlm_draw2`: from `vlm_draw_pilot`, 2000 steps on the pilot's 28.6k + the 101k new drawings, drawing_p 0.7,
  bs 4 x 8, lr 1e-5, H200 ~8.5 h (~$43). Loss 0.30 -> 0.23. DeepCAD val view4 / view1: s500 92.3 / 85.8, s1000 91.1 /
  84.0, s1500 93.0 / 84.4, s2000 91.7 / 84.7 (pilot 91.6 / 86.6: view1 ~2 points lower, borderline at n = 256).
- Eval (abs IoU, 548 held-out drawings; paired vs the pilot on the same parts):
  | | pilot | vlm_draw2 | paired |
  |---|---|---|---|
  | style v2 sheets, greedy | 45.1 (CAD-Recode 58.2 / generated 31.0) | **59.9** (79.9 / 38.4) | **+14.8 +- 1.3** (+21.8 / +7.3) |
  | style v2, median size error | 7.9 % | 2.6 % | |
  | style v1 sheets (pilot style), greedy | 54.8 (67.0 / 41.4) | 60.4 (81.7 / 37.1) | +5.1 +- 1.1 at s1000 (generated -3.7) |
  | CADGenBench public sheets that build (greedy) | 2 / 6 | 4 / 6 | |
- Best-of-8 (`scripts/bon_drawings.py`, stage `drawbon`: greedy + 7 samples at T 0.8; pick = the valid candidate
  with the highest mean centred IoU to the others, ties to greedy; no GT):
  | style v2 | greedy | pick | oracle |
  |---|---|---|---|
  | pilot | 45.3 | 48.4 (+3.2 +- 0.7) | 61.9 |
  | vlm_draw2 | 59.6 | **63.5 (+3.8 +- 0.9)**; CAD-Recode 85.7, generated 39.5 | 77.7 |
  Picks build 100 % (CADGenBench sheets 6 / 6 vs 4 / 6 greedy). On the pilot / style v1 the same picker gave 54.5 ->
  56.8, oracle 70.2.
- Dimension-matching picker (offline, `scripts/pick_dims_feats.py` + `pick_dims_score.py`, pilot / style v1 candidates):
  tesseract OCR of the sheet numbers, prefer candidates whose bbox extents and cylinder diameters match. OCR 55.4,
  OCR + consensus 56.2, the exact printed dimensions + consensus 57.8 vs consensus 56.8: even perfect reading adds ~1;
  the gap to the oracle is shape (feature placement, steps, cuts), not overall size. Gotcha: pebble timeouts kill the
  worker but leave its `tesseract` child running (hundreds piled up): run OCR serially with `OMP_THREAD_LIMIT=1`.
- Reading: more and more realistic drawings help a lot (CAD-Recode-style parts ~80-86 abs IoU at true size). Generated
  parts stay weak (~38-40): shape is fine (own IoU ~70) but sizes are off (median 16 %) on busy sheets with ~20
  dimensions; the model loses on old-style sheets it now sees less. Next: RL with abs-IoU reward on generated drawings,
  and a shape-aware picker (redraw candidates, compare views) for the ~14-point oracle gap.

### Drawings: the model does not read absolute size; dimensioning bug (Nov 25 check + independent review)
- Size check (`vlm_draw2` / pilot on `draw2_val2`, bbox extents of prediction vs GT): CAD-Recode GT parts are ALL
  ~200 mm on the longest side (199.5-201; CAD-Recode is normalised, in training too), predictions 200: the "true size"
  gain on CAD-Recode is a learned constant, not reading. Generated parts (GT 100-203 mm): corr(log predicted size, log
  GT size) 0.13 (pilot 0.09), predictions cluster at ~140 mm; 73 % are > 10 % off, 86 % of those by one uniform
  factor on all axes (shape right, scale guessed). So the model does not take overall size from the printed numbers.
- Bug (`make_drawing.py::choose_dims`, reproduced): overall and level dims are measured between B-rep vertices, so
  round parts get wrong overall values (stepped shaft 20 x 20 x 50 -> "overall x 4", y missing; flange 80 wide ->
  "47.5"); only one diameter per centre (OD / step / bore: one shown). The sheets teach that numbers are unreliable.
- Review notes worth keeping: "CADGenBench sheets that build" is not a quality signal (a valid answer on sheet 101 is
  an invented 8-lobed wheel); abs IoU is centred, rotation-free and blind to holes, unlike their shape+interface
  score; report CAD-Recode dup / novel and per-family; check mirror errors (first / third angle).
- Fix before any RL: true bbox overall dims, all concentric diameters, depths, "4X" counts, centre-to-centre; random
  part size (10-500 mm, log-uniform, `scale_program.py`) for every source; a dimension read-out comment before the code
  from the printed dims; crop to the views; rebuild the val set the same way with a size-correlation check.

### Drawings style v3 + read-out targets (`vlm_draw3`); our model line cannot read text (Nov 25-26) — stopped
- Style v3 (`make_drawing.py`): overall sizes between true extremes (B-rep corners; else an edge-on full circle via a
  `length` dim; else the two end cylinders' far outlines via `silhouettes`; else omitted, never wrong), levels from
  flat faces, every concentric diameter, hole positions from a corner or centre-to-centre on round parts, "NX Ød"
  callouts (`override_text`), staggered `offset_mm` / label placement, 0-2 decimals; A4 retry on "collapsed curve".
  SolidCraft linear dims accept only B-rep corners. Checked: 145/145 printed overall sizes equal the bbox.
- Random size: `scale_program.py --size 10 500` (log-uniform longest side, half snapped to round factors); fixes:
  numbers after `/` are ratios, Sketch `parray`/`regularPolygon` angles kept, positional keeps apply only to direct
  numbers (Sketch.polygon points scale). Kept: CAD-Recode 100 %, generator ~98 %, real ~96 %, each verified k x.
- Data (`SCALE=1` drawgen, sources `data/drawsrc{,2}`): `draw3_recode_{c,d,e,f}` 39,020, `draw3_gen_{a,b,t}` 36,969,
  `draw3_real` 6,959 (82,948); held-out `draw3_val` 559 (the old val programs at random sizes). ~$11.
- `train_vlm_cq.py --readout`: targets start with `# read: size ... ; dia ...; levels ...` (`mm.vlm_cad.dims_readout`)
  then the program. `vlm_draw3` from `vlm_draw2`, 2000 planned, **stopped at step 1000** (loss 1.32 s50 -> 0.40
  s1000; ~$23). DeepCAD val view4 / view1: s500 90.8 / 84.4, s1000 92.3 / 86.0 (render skills fine).
- Eval on `draw3_val` (true-size abs IoU / own IoU / valid / corr(log pred size, log GT size)):
  | model | abs | own | valid | size corr |
  |---|---|---|---|---|
  | vlm_draw2 | 11.1 | 75.0 | 95.9 | -0.01 |
  | vlm_draw3 s500 | 7.5 | 48.9 | 86.0 | -0.05 |
  | vlm_draw3 s1000 | 8.2 | 56.0 | 89.4 | -0.01 |
  | **vlm_draw3 s500 given the true read-out** (`eval_drawings.py --prefill oracle`) | **51.2** | 54.6 | 92.3 | **0.976** |
  Read-out lines it writes itself: 3-4 % of their numbers are on the sheet, 0 / 547 overall sizes right (s1000).
- **Root cause: our model line has lost the base model's text reading.** Zero-shot reading probe on the 559 sheets at
  2048 px (`probe_dims.py`, stage `dimprobe DRAW=... DRAWDIR=...`): base Qwen3-VL-2B recall 69.5 % / precision 84.6 %;
  `vlm_grpo_self` 2.2 % / 1.7 %. Input checked: the processor feeds 2048 x 1440 (2,880 tokens), digits legible.
  Months of full fine-tuning on renders -> code (no text in inputs, nothing rewarding reading) erased it.
  Not fixed by: 1000 steps of read-out targets; weight blending with the base (`scripts/blend_weights.py`, stage
  `blendeval`; alpha 0.2 / 0.4: reading 3.9 / 3.0 %, own IoU 34.8 at 0.2); swapping in the base vision encoder
  (`--parts visual`, alpha 1.0: reading 3.3 %, model broken, own 5.4; 0.5: 5.7 %).
- Options (not started): a separate reader (base 2B fine-tuned drawing -> read-out line, ~$15-20) prefilled into the
  writer; or redo the line from the base with a reading task in every mix (~$150+). From now on add a reading probe
  to evaluations so a lost skill shows up early. Checkpoint kept: `results/vlm_draw3/model` (s1000).

### Full codebase & pipeline audit + fixes, Style v4 drawings, standalone `infer.py` (Nov 30)
- **Standalone inference (`infer.py` + `mm/cad_helpers.py:make_standalone`):** single CLI for `--images`, `--step`, or
  `--drawing` (with `--reader_model`), inlining `near()` into emitted `.py` files and writing `.step`, `.stl`, and
  `_preview.png` without ground-truth files; `revise_guard.py` and `pick_render.py` made `--rows`-optional; `revise_vllm.py`
  gained `--preds_in` so pre-oriented turn-1 programs feed turn 2; `orient_fix.py` rotates around the solid's bbox centre.
- **Render-selector edge-thickness fix (`scripts/render_views.py:render_matched`):** input 448 px renders downsampled to
  128 px had attenuated grey edges (~0.28 px), whereas candidate 128 px renders drew full 1 px black lines (3.5x thicker),
  systematically penalizing fillets, chamfers, and holes in `pick_render` / `select_render` / `orient_fix` / `revise_guard`.
  Re-scoring `results/gbon_real_0/preds.pkl` on the 600 real Fusion 360 parts (`results/gbon_real_0/pick_matched.json`,
  job `6b0d22e56c5d61fff190c5da`, ~$0.05):
  | method (600 real parts, view4) | own IoU | detail | paired vs old pick9 |
  |---|---|---|---|
  | `gbon_real_0` old `pick9` (128 px native) | 71.89 | 73.64 | — |
  | **`gbon_real_0` `pick9` (`render_matched`)** | **72.09** | **74.20** | own **+0.20 +- 0.41**, detail **+0.56 +- 0.16** (3.5 sigma) |
- **SolidCraft converter (`scripts/to_solidcraft.py`) & Style v4 drawings (`scripts/make_drawing.py`):**
  - `to_solidcraft.py`: hooked `Mixin3D.hollow` (`Workplane.shell` never called selector `Shape.shell`), `Mixin3D.dprism`
    (`.cutThruAll()`), and `Solid.makeCone` (`.cskHole()`); sampled trimmed face interiors via tessellation +
    `BRepExtrema_DistShapeShape`; gated hooks on `_ACTIVE`; preserved `None` row alignment. `enclosure` conversion:
    0/N -> 5/5 tested (mean IoU 99.2 %).
  - `make_drawing.py` (Style v4): enabled `visual_style: "visible_hidden"` + `tangent_edges: "show"` on orthographic
    views and `shaded_visible` + `tangent_edges: "show"` on iso (previously hidden lines and tangent edges were off,
    making shelled enclosures and blind holes invisible); alternating `+/- offset_mm`; alternate-hole fallback for
    `"NX Ød"` groups; scale-relative tolerances; connected-component border/title-block auto-cropping (`crop_drawing_sheet`).
  - `scale_program.py`: scales top-level scalar variables (`L = 100`), fixes `a * b` ($k^2$) and `2 * var`, preserves
    `makeCylinder`/`makeCone`/`Plane`/`transformed` direction vectors.
- **Two-stage local drawing eval, zero retraining (`draweval_2stage_crop`, job `6b0d202d6c5d61fff190c374`, ~$0.55):**
  `READER=Qwen/Qwen3-VL-2B-Instruct` + `CROP=1` reading sheets into `# read: ...`, prefilled into `vlm_draw3` on
  `draw3_val` (559 random-sized 10-500 mm sheets):
  | model on `draw3_val` (n=559) | abs IoU | own IoU | valid | size corr | within 5 % | paired abs vs `vlm_draw3` |
  |---|---|---|---|---|---|---|
  | `vlm_draw2` (1-stage) | 11.1 | 75.0 | 95.9 | -0.006 | 4.3 % | +2.9 |
  | `vlm_draw3` s1000 (1-stage) | 8.2 | 56.0 | 89.4 | -0.014 | 2.8 % | — |
  | 2-stage (`Qwen3-VL-2B` zero-shot reader + `vlm_draw3`, CROP=1) | 25.4 | 34.8 | 81.8 | 0.917 | 28.2 % | +17.28 +- 1.30 |
  | `vlm_draw3` s500 + GT `# read:` oracle | 51.2 | 54.6 | 92.3 | 0.976 | 62.8 % | +43.0 |
  | **`vlm_reader_v1` (400 steps) + `vlm_draw3`, 1 answer** (`draweval_reader_v1`) | **56.6** | **58.5** | **90.3** | **0.986** | **71.9 %** | **+48.45 +- 1.47** |
  | **`vlm_reader_v1` + `vlm_draw3`, Best-of-8 consensus** (`drawbon_reader_v1`, all 559 / 554 scored) | **62.3 / 62.7** | — | **98.9 / 99.5** | — | — | **+54.04 +- 1.28** |
  | **`vlm_reader_v1` + `vlm_draw3`, Best-of-8 harmonic(consensus, spec)** (`spec_pick_eval`, all 559 / 554 scored) | **63.4 / 63.8** | — | **99.1 / 99.5** | — | — | **+55.20 +- 1.27** |
  | **`vlm_reader_v1` + `vlm_draw3`, Best-of-8 + OCCT HLR (`tri`, new default)** (`hlr_pick_v3`, all 559 / 554 scored) | **64.4 / 64.8** | — | **99.1 / 99.5** | — | — | **+56.16 +- 1.28** |
- **Dedicated 2B `# read:` reader (`results/vlm_reader_v1/model`, job `6b0d350054072e8b71722246`):** fine-tuned
  `Qwen/Qwen3-VL-2B-Instruct` with `train_vlm_cq.py --readout_only` on the 82,948 `draw3` sheets (balanced 35 % recode /
  40 % gen / 25 % real, 80 % cropped, `bs=4, accum=8, lr=2e-5`). Note: full 2048 px step rate on H200 was 12.0 s/step
  (slower than initial ~2.5 s/step estimate); loss converged 0.652 (s50) -> 0.123 (s400), where `draw3_val` validation
  reached **`read_f1: 90.51 %`** (`recall 90.80 %, prec 90.73 %, size_exact 57.81 %`). Stopped cleanly after s400 save
  (86.8 min, $7.23). End-to-end with `vlm_draw3` (`draweval_reader_v1`, `drawbon_reader_v1` + `drawbon_score_v1`,
  gallery `results/draweval_reader_v1/gallery.png`): greedy `abs_iou` **56.6** (median size err **3.3 %**, recode 59.2,
  rich `gt` 53.9), Best-of-8 consensus **62.7** on the 554 scored parts (**62.3** across all 559 with greedy
  fallback; `+51.10 +- 1.35` paired vs `vlm_draw2`; CADGenBench `cgb_sheets` valid **6/6**).
- **Deterministic B-rep spec + OCCT HLR view-matching picker (`mm/spec_check.py`, `mm/hlr_check.py`, `scripts/eval_hlr_pick.py`,
  `bon_drawings.py --picker tri|harmonic|spec|consensus`, jobs `6b0e78d96c5d61fff192e609` & `6b0e8c5e54072e8b71745f6d`):**
  1. `mm/spec_check.py` (inspired by arXiv:2611.02659 Eq. 4): inspects OCCT `BRepAdaptor_Surface` faces (<1 ms/solid) to
     verify spans, coaxial full/majority cylinders (`sum_du >= 2.95` rad, separating holes/shafts with `Nx D` counts from
     90 deg fillet arcs and torus minor radii), planar step `levels`, and hole distances against `# read:`.
  2. `mm/hlr_check.py`: projects each candidate solid with OCCT `HLRBRep_Algo` (~20 ms/view, preserving aspect ratio) and
     scores Gaussian-buffered Chamfer F1 against the un-dimensioned isometric view + thick-stroke orthographic views
     segmented in view-cluster-relative coordinates (`results/drawbon_reader_v1/hlr_pick.json`, gallery
     `results/drawbon_reader_v1/hlr_wins_gallery.png`):
  | picker (8 cands, `vlm_reader_v1` + `vlm_draw3`) | abs IoU (`n=554` / `n=559`) | recode (`n=284`) | rich `gt` (`n=270`) | valid | paired vs consensus (`n=554`) | paired vs `harm(cons,spec)` |
  |---|---|---|---|---|---|---|
  | greedy | 57.32 / 56.61 | 60.05 | 54.45 | 91.7 % | -5.38 +- 0.87 | -6.47 +- 0.89 |
  | 3D consensus (`bon_drawings` old default) | 62.70 / 62.27 | 64.91 | 60.38 | 99.5 % | — | -1.09 +- 0.42 |
  | **`spec_only`** (zero 3D booleans, ~100x faster) | **63.54 / 63.18** | **66.59** | 60.34 | **99.5 %** | **+0.85 +- 0.75** | -0.25 +- 0.66 |
  | **`harmonic(consensus, spec)`** | **63.79 / 63.43** | 66.18 | 61.28 | **99.5 %** | **+1.10 +- 0.42 (2.6 sigma)** | — |
  | **`tri` (`0.7*H(cons,spec) + 0.3*HLR`, new default)** | **64.75 / 64.39** | **67.67** | **61.69** | **99.5 %** | **+2.06 +- 0.48 (4.3 sigma)** | **+0.96 +- 0.33 (2.9 sigma, 42W/19L)** |
  | oracle (best of 8) | 72.56 / — | 73.94 | 71.10 | 99.5 % | +9.86 | +8.77 |
- **Full 49-task public CADGenBench generation audit (`results/cgb49_v1/`, job `6b0e89c254072e8b71745d86`, $0.56;
  gallery `results/cgb49_v1/cgb49_gallery.png`):** evaluated `vlm_reader_v1` + `vlm_draw3` + Best-of-8 across all 49
  external Mecado sheets (`HuggingAI4Engineering/cadgenbench-data`, `101`..`150`, after adding faint-vector stroke
  darkening `_enhance_faint_strokes` and reader repetition dedup in `mm/vlm_cad.py` so faint `~234/255` sheets like `120`
  and `127` no longer wash out). Official closed-manifold B-rep validity (`cadgenbench.common.validity.analyze_step`):
  greedy **20 / 49 (40.8 %)** -> Best-of-8 **43 / 49 (87.8 % closed manifold; 44 / 49 = 89.8 % CadQuery builds)** (showing
  the earlier 6-sheet `cgb_sheets` smoke check overstated greedy validity). Against official reference part diagonals
  (`n=42` valid non-unit-corrupted tasks): `diag_log_corr` **0.60-0.65**, median diagonal error **37.4 %** (21.4 % within
  20 %). Three clear domain gaps identified before `vlm_draw4` retraining: (1) 2D flat-pattern sheet-metal bend drawings
  with `"BEND ANGLE"` / `"SHEET THICKNESS"` notes, (2) ordinate & chain dimension stacks without explicit overall bbox
  callouts, and (3) hatched `SECTION A-A` and `DETAIL` views. Cumulative session spend: **$11.83**.
- **Style v5 drawings & pilot (`data/draw5_*.tar`, `results/vlm_reader_v2/model`, `results/vlm_draw4/model`,
  `results/drawbon_v4_draw{3,5}val/`, `results/cgb49_v2/`, jobs `6b0ea5a5..bd`, `6b0eafa254072e8b71748379`,
  `6b0eafa654072e8b71748387`, $23.63 total):**
  1. Generated **26,849** Style-v5 training drawings (`draw5_recode` 5,864, `draw5_gen_a` 5,109, `draw5_gen_b` 4,726,
     `draw5_gen_t` 4,648, `draw5_real` 3,721, `draw5_sheet` 2,781) + **559** held-out `draw5_val` drawings (283 with
     collinear `chain` stacks, 4 unfolded sheet-metal flat patterns, hatched `VIEW A` sections and `DETAIL` callouts) on 7
     parallel `cpu-xl` jobs (after making `torch` lazy in `mm/vlm_cad.py` for `LIGHT=1` CPU containers).
  2. Added `--mask_readout` (`mm/vlm_cad.py:encode_batch`, `train_vlm_cq.py`) so writer SFT keeps `# read: ...\n` in
     assistant context while masking its tokens to `-100` in `labels` (eliminating `vlm_draw3`'s 1.32 OCR loss spike: s50
     loss started at **0.598** -> s500 **0.375**, keeping DeepCAD `view4` IoU at **93.12 %**), and fixed `fork`-after-CUDA
     in `scripts/bon_drawings.py` (`mp.get_context("spawn")` + `--skip_pick` / `--score_cands` + `SCORE_ONLY=1`).
  3. Trained `vlm_reader_v2` (250 steps from `vlm_reader_v1`, `lr=1e-5`, $4.92; s250 val `read_f1: 93.33 %`, `size_exact:
     62.5 %`) and `vlm_draw4` (500 steps from `vlm_draw2`, `--drawing_p 0.85 --readout --mask_readout`, $10.50). Paired results
     (galleries: `results/drawbon_v4_draw5val/style_v5_eval_gallery.png`, `results/cgb49_v2/cgb49_v2_gallery.png`):
  | benchmark & metric | pre-v5 (`vlm_reader_v1` + `vlm_draw3`) | Style-v5 pilot (`vlm_reader_v2` + `vlm_draw4`) | paired delta |
  |---|---|---|---|
  | `draw5_val` reader `read_f1` / `size_exact` (`n=559`) | 85.32 % / 30.77 % | **91.28 % / 51.52 %** | **+5.96 / +20.75 pts** |
  | `draw3_val` reader `read_f1` / `size_exact` (`n=559`) | 89.47 % / 61.36 % | **92.46 % / 75.85 %** | **+2.99 / +14.49 pts** |
  | **`draw5_val` greedy `abs_iou` / valid (`n=535`)** | 32.22 % / 82.8 % | **45.12 % / 90.7 %** | **+12.90 +- 1.38 % (9.3 sigma)** |
  | **`draw5_val` Best-of-8 `tri` `abs_iou` / valid (`n=535`)** | 40.64 % / 99.3 % | **50.63 % / 99.6 %** | **+9.99 +- 1.15 % (8.7 sigma)** |
  | — `draw5_val` chain-stack subset (`n=273`, greedy / `tri`) | 25.44 % / 31.88 % | **40.99 % / 45.00 %** | **+15.55 / +13.12 pts** |
  | **`cgb_gen49` greedy closed-manifold (`analyze_step`)** | 20 / 49 (40.8 %) | **32 / 49 (65.3 %)** | **+12 / 49 (+24.5 pts)** |
  | **`cgb_gen49` Best-of-8 `tri` closed-manifold (`cq` builds)** | 43 / 49 (87.8 %) (`44/49`) | **45 / 49 (91.8 %) (`46-48/49`)** | **+2 / 49 (+4.1 pts)** |
  | **`cgb_gen49` ref diagonal within 10 % / 20 % (`tri`)** | 7.1 % / 21.4 % | **13.6 % / 25.0 %** | **+6.5 / +3.6 pts** |
  | `draw3_val` legacy greedy / `tri` (`n=548`, `CROP=1`) | **57.21 % / 64.64 %** | 49.59 % / 57.59 % | -7.62 +- 1.43 / -7.05 +- 1.11 % |
  Reading: `vlm_reader_v2` is strictly better on both `draw3_val` (+14.5 pts `size_exact`) and `draw5_val` (+20.8 pts), and
  `vlm_draw4` transforms chain-stack reading and wild sheet-metal synthesis (`#103`, `#108`, `#132`), while 500 steps from
  `vlm_draw2` (0 prior `# read:` steps, 1.5 `recode` shards vs 2,000 steps & 4 `recode` shards in `vlm_draw3`) under-trained
  `recode` 2D sketch coordinate substitution on `draw3_val` (`67.7 -> 55.5 %`, whereas `rich_gt` held at `61.4 -> 59.9 %` and
  median size error improved `0.52 -> 0.38 %`).
- **Zero-Qwen `caveman-so/caveling-2-mini` (`Inkling-2-Mini` looped MoE) evaluation & FT probe (`scripts/caveling_eval.py`,
  `results/caveling_test/`, job `6b0fff452568543f63dcaa0c` on 1x `rtx-pro-6000` Blackwell SM120, $5.84 incl. FT probes;
  galleries `results/caveling_test/caveling_{real,draw,cgb49}_gallery.png`):**
  - Evaluated `caveling-2-mini` (`18.2 GiB` native `NVFP4`/`MXFP8` + `168` `BF16` attention projections, `~1,050-1,240 tok/s`
    batched in `vllm 0.35.0rc1`) writing CadQuery end-to-end with **zero Qwen** and **zero CAD fine-tuning**:
    1. **Real Fusion 360 3D renders (`n=100` stratified, 25/family):** greedy `24.10 %` own IoU (`IR=46 %`) -> `Bo4+orient`
       `46.25 %` (`IR=12 %`) -> `full` (`+1` guarded repair) **`46.84 %`** (`plain` **`66.23 %`**, `chamfer` `43.91 %`,
       `revolve` `40.58 %`, `fillet` `36.63 %`), trailing `vlm_grpo_self` greedy (`64.91 %`, `-18.08 +- 3.37`) / `Bo9`
       (`72.72 %`, `-25.89 +- 2.98`) and `Claude Opus 5.5` (`64.74 %`).
    2. **Style-v5 `draw5_val` (`n=100` stratified / `n=97` paired):** greedy `7.97 %` (`18 %` valid) -> `Bo4` `18.06 %`
       (`68 %` valid) -> `full` **`19.46 %`** (`73 %` valid; `18.84 %` vs `Qwen v4 Bo8` `47.10 %`, `-28.26 +- 3.31`), **but**
       on valid builds **`gt_iou` (`26.66 %`) == `own_iou` (`26.79 %`)** (zero millimetre scale loss; e.g. `92.9 %` abs IoU
       zero-shot on folded sheet-metal `gt_bent_sheet_test_0_1098`).
    3. **Wild external `CADGenBench-49` (`n=49`):** `caveling:full` built `32/49 (65.3 %)` CadQuery / `29/49 (59.2 %)`
       closed-manifold STEPs (`analyze_step`) and **crushed Qwen on true millimetre scale**: median diagonal error **`9.0 %`
       vs `41.7 %`** (4.6x lower), **`within 10 %` of reference STEP `17/49 (34.7 %)` (`53.1 %` of valid) vs Qwen `6/49
       (12.2 %)` (`13.6 %` of valid)**, `within 20 %` **`22/49 (44.9 %)` (`68.8 %` of valid) vs `11/49 (22.4 %)`**.
  - **Root cause & FT gotchas:** `85 %` of Caveling's zero-shot drawing failures were (a) thinking past `max_tokens=8192`
    (`64/152`, mean `6,540 tok/out` at `effort=0.75`) and (b) hallucinated CadQuery signatures (`66/152`: `box(w,d)` missing
    `height`, `translate(x,y,z)`, `Sketch.moveTo`, `roundedRectangle`). For SFT/RL: PyPI `unsloth` pins `transformers==5.17.0`
    (no `inkling2_loop`), while `unsloth` git main requires `torch>=2.14` (`vllm` nightly image) + `--no-deps
    transformers>=5.24.0`; alternatively the `168` `BF16` attention projections in the `19.5 GB` checkpoint can be updated
    directly without re-quantizing the `NVFP4` experts.
- **`caveling-2-mini` SFT pilot (`train_caveling_sft.py`, stage `cavelingsft`, jobs `6b10850e219d723235d4e657` $17.49 on
  `rtx-pro-6000x4` + `6b109d212568543f63de0046` $2.71 on `rtx-pro-6000` = $20.20; `results/caveling_sft_v1/model`,
  `results/caveling_sft_v1_eval/`):**
  - **Pure-PyTorch lossless `19.53 GB` `NVFP4`/`MXFP8` recipe:** `delattr(cfg, "quantization_config")` triggers native
    `Inkling2LoopDequantizeExperts` in `transformers>=5.24.0` while keeping `Inkling2LoopTopKRouter` in `fp32` and freezing
    vision + MoE experts (`0` OCR drift). Promoting the `168` LLM `self_attn` linear weights (`645,414,912` params) to `fp32`
    master weights under `bf16` autocast + target-masked `lm_head` (`5.5 GB` VRAM saved, `75.2 GiB` peak on `97.9 GiB`) +
    coalesced flat `dist.all_reduce` (avoiding DDP reentrant-loop crashes on layers `6..17` `num_passes=3`) trained `472` steps
    (`eff_bs=16`, `7,552` examples: `42 %` Style-v5/v3 drawings, `26 %` real `claude_teacher`+`self_real`, `20 %` rich, `12 %`
    recode). Held-out `val_loss` (`n=48`) dropped **`1.5045 -> 0.2487 (s250) -> 0.2189`** (`val_code_loss` **`0.9056 -> 0.2708`**).
    `patch_caveling_safetensors` updated only the `168` `model.llm.layers.{L}.attn.*` tensors (`mean_rel_delta=2.08 %`) into
    `19,526,019,168`-byte `model-00001-of-00001.safetensors`, loading directly into `vLLM` (`18.2 GiB`).
  - **Paired results (`Real-100`, `draw5_val-100`, `CADGenBench-49`):**
    | benchmark / metric | `caveling` zero-shot | **`caveling_sft_v1` (472 steps)** | paired vs zero-shot | best `Qwen3-VL-2B` |
    |---|---:|---:|---:|---:|
    | Real-100 greedy own IoU (`IR %`) | `24.10` (`46 %`) | **`37.28`** (`21 %`) | **`+13.17 +- 3.45`** | `64.91` (`~2 %`) |
    | Real-100 greedy+orient | `24.61` | **`41.83`** | **`+17.22 +- 3.49`** | — |
    | Real-100 `Bo4+orient` / `full` (`IR %`) | `46.25` / `46.84` (`12 %`) | **`51.59` / `51.81`** (`6 %`) | **`+4.97 +- 3.14`** | `72.72` (`Bo9`) |
    | `draw5_val-100` greedy abs IoU (`valid %`) | `7.97` (`18 %`) | **`16.10`** (`59 %`) | **`+8.13 +- 2.49`** | `39.80` (`n=97`) |
    | `draw5_val-100` `Bo4` / `full` (`valid %`) | `18.06` / `19.46` (`73 %`) | **`25.44` / `25.69`** (`93 %`) | **`+6.23 +- 3.21`** | `47.10` (`Bo8`, `n=97`) |
    | `CADGenBench-49` greedy manifold (`corr`) | `3/49` (`0.756`) | **`8/49`** (`0.852`) | `+5` tasks (`2.7x`) | `32/49` (`0.537`) |
    | `CADGenBench-49` `full` manifold (`<=10 %` diag) | `29/49` (**`17/49 = 34.7 %`**) | `22/49` (`7/49 = 14.3 %`) | `-7` tasks | `45/49` (`6/49 = 12.2 %`) |
  - **Diagnosis:** On in-distribution 3D renders and Style-v5 drawings, concise-thinking SFT cut greedy tokens `8x` (`4,977 -> 622`
    on Real; `6,467 -> 978` on `draw5_val`), lifted `draw5_val` build validity `18 -> 59 %` greedy / `73 -> 93 %` `Bo4`, and gave
    big feature gains on Real (`chamfer` `43.9 -> 58.2 %`, `revolve` `40.6 -> 48.7 %`). On out-of-distribution `CADGenBench-49`,
    greedy doubled (`3 -> 8`), but `16` sheets still hit `max_tokens=8192` when queried at `effort=0.75`, and `44 %` `recode`
    drawing weight pushed freeform `.sketch().arc()` coordinate lists over clean parametric solids (`#119`, `#140`). Next if
    continuing Caveling: cap inference `effort<=0.5` on wild sheets, drop `recode` drawing share in favour of parametric
    `claude_teacher`/procedural targets, and run iterative batch-vLLM RFT/GRPO (`IoU` + `spec`/`hlr` reward).
- **`caveling-2-mini` Option 4+ engineering gate (`scripts/gate_caveling_opt4plus.py`, stage `cavelinggate`, jobs
  `6b11386b219d723235d65930` $0.85, `6b113f29219d723235d671c2` $0.96, `6b114517cffacbec9ab41557` $0.87,
  `6b1149d8cffacbec9ab42235` $0.95 = $3.63 within $4-$6 budget; `results/caveling_gate_opt4p2/gate_report.json`):**
  - **Gate 1 (`grouped_mm` + 3D `ExpertLoRA` speed & VRAM on `1x rtx-pro-6000`, `accum=4` 50/50 2560 px draw + 896 px render):**
    | config (`1x RTX PRO 6000`, 97.9 GiB) | trainable params | median `s/step` | speedup vs `v1` | peak VRAM |
    |---|---:|---:|---:|---:|
    | `v1_eager_attn` (`eager` MoE, 168 `self_attn`) | `645,414,912` | `36.824 s` | `1.00x` | `73.4 GiB` |
    | `grouped_mm_attn` (`_experts_implementation="grouped_mm"` + `kernels` `causal_conv1d`) | `645,414,912` | **`6.752 s`** | **`5.45x`** | `73.5 GiB` |
    | **`opt4plus_lora_r32`** (`grouped_mm` + `r=32 ExpertLoRA` on all 3,072 experts + 24 routers + 2 `vision_merger` + 168 `attn`) | **`1,471,430,656`** | **`10.680 s`** | **`3.45x`** | **`76.81 GiB`** |
  - **Gate 2 (40-step clean parametric mini-SFT + data-free closed-form `NVFP4`/`MXFP8` re-pack):** `caveling-2-mini` uses dynamic
    per-token activation quantization (`amax_type: per_token`), so closed-form `[1, 16]` `fouroversix_mae` `NVFP4` (layers `0..19`,
    `deinterleave_gate_up` inverse of `Interleave(dim=1)`) and `[1, 32]` `ue8m0` `MXFP8` (layers `20..23`) require zero calibration
    data (`test_caveling_opt4plus_nvfp4_mxfp8_roundtrip` in `tests/test_pipeline_fixes.py`). Over `40` clean parametric steps (`0 %`
    `CAD-Recode`), held-out `val_loss` (`n=24`) dropped **`1.3821 -> 0.3749`** and `val_code_loss` dropped **`0.9381 -> 0.4369`**.
    16-expert chunked merge + re-quantization (`gpu_alloc=53.48 GiB` after clearing `.grad` & `opt`) updated `176` expert + `194`
    `BF16` tensors into exact `19,526,019,168`-byte (`19.53 GB`) safetensors in **`24.99s` total** (`16.59s` GPU quantize + `6.69s`
    `/dev/shm` write), yielding **`post_quant val_code_loss = 0.4487` (`+0.0118` drift**, `97.6 %` gain retained; `+0.0173` on run 2).
  - **Gate 3 (`vLLM` serving & two critical RL gotchas caught):** `vLLM 0.35.0rc1` loads the re-packed `19.53 GB` shard in
    **`18.19-18.24 GiB` VRAM** (`3.05-3.87s` shard load from `/dev/shm`, `173-201s` CUDA-graph engine init, `1,078 tok/s`) and
    generates clean Option 4+ `<|content_thinking|>` + CadQuery **before** `reload_weights`. However: (1) `llm.collective_rpc("reload_weights")`
    logs `WARNING [layerwise.py:284] Inkling2MoE: Failed to load weights` across all 24 layers and corrupts MoE outputs in place ->
    never use `reload_weights` on `Inkling2MoE`; respawn a clean `vLLM` worker subprocess per outer RFT/GRPO round (`~50-100` steps),
    and (2) `enforce_eager=True` hangs `breakable_cudagraph` on `Inkling2Loop` -> always keep default CUDA graphs (`enforce_eager=False`)
    and `os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)` inside `vLLM` subprocesses.
- **Training, baseline & launcher fixes:** `mm/vlm_cad.py` removed `0.72` pixel-cap truncation, added `vllm_mm_kwargs`,
  fixed BPE boundary label masking + `--mask_readout` in `encode_batch`; `train_vlm_grpo.py` fixed dynamic `1/len(keep)` grad scaling,
  filtered non-EOS truncated positive rollouts, cleaned `/tmp/edit_*`, split `dc`/`rich` val valid rates, and promoted
  best-val checkpoint to `out/model`; `claude_baseline.py` restored 896 px grids (was 224 px!) and 4,500-item batch
  chunking; `jobs/launch.sh` auto-excludes `data/` in a temp snapshot (`tests/test_pipeline_fixes.py`: 13/13 pass).

### Visual check and an "own" IoU quirk (`scripts/gallery.py`, bucket `results/gallery/gallery_view4.png`)
14 test parts (8 random novel, 4 where GRPO beats SFT most, 2 where it is worst): input, GT, SFT, Claude, full-res, GRPO,
same iso camera. Simple novel parts (plates, bars, blocks with a hole) are right for every method; complex stepped
parts still fail for our models (one random part: Claude 96 vs SFT 16 / GRPO 65). GRPO's wins are mostly code that
failed to build or broken partial solids becoming correct; its losses are occasional invalid code on parts every other
method gets. **Quirk:** the "own" normalisation can collapse to ~0 for a correct solid (gt IoU 0.81-0.99), most likely a
bounding box inflated by stray geometry: 8-13 of ~1970 valid parts for our models, 1 for Claude, worth 0.2-0.4 points
of own IoU (rankings unchanged). Prefer gt IoU when the two disagree; the gallery labels tiles with gt IoU.

## Handoff (2026-10-25)
- **Best model: `results/vlm_grpo_self/model` (step 300; see the self-improvement section)**; previous: `results/vlm_grpo_real2/model` (one more real-part RL round on `vlm_grpo_real`, +0.8 real, +0.9
  generated, DeepCAD level) (vlm_grpo_fullres -> imitation on DeepCAD + CAD-Recode + generated rich
  parts + revision -> online RL on DeepCAD + generated -> online RL with real Fusion 360 parts). Inference pipeline:
  turn 1 -> `scripts/orient_fix.py` -> revision turn (`scripts/revise_vllm.py --rounds 1`) -> orient -> guard
  (`scripts/revise_guard.py`). Real parts (Fusion 360 Gallery, 600) own IoU view4 67.3 vs 59.9 for vlm_grpo_fullres
  (vlm_grpo_real: +7.4 +- 1.0; vlm_grpo_real2: 68.0, +8.2); DeepCAD gt view4 ~92.0 / view1 ~87.0 / view1+expert ~90.0
  (+0.3-0.8 over vlm_grpo_fullres); generated parts 82.2 / 83.1. One answer alone: DeepCAD tied with the old best, real +4.6.
- Spend: Tier 1/2 phase ~$176 of $200; real-part extension ~$52 of an extra $100; then ~$30 for vlm_grpo_real2 and
  ~$61 on a Qwen3-VL-4B pilot, stopped at step 6000 (not clearly ahead of the 2B; see that section).
- **Next ideas:** more real-part RL (14k train parts used for 600 steps; real val still rising slowly) with a larger
  generated share to stop the generated-part dip; a faster renderer so the orientation search is cheap at inference;
  Qwen3-VL-4B/8B with this recipe; DeepSeek V4.1 Flash (multimodal, MIT, API) zero-shot on the real test as a
  reference/teacher.
- Real test data: bucket `data/rich/test_real.tar` (-> `data/rich/real`), train `data/rich/real_train_{0..3}.tar`.

## Handoff (2026-10-22, superseded)
- Best model then: `results/vlm_grpo_rich/model`; see the sections above.

## Handoff (2026-10-19, superseded)
- **Best single model: `results/vlm_grpo_fullres/model`** (RFT -> full-res 896 px grid -> online RL): test own IoU
  view4 91.4 (novel 88.4), view1 86.5, view1+expert 89.0, expert 81.5, invalid 1.4-2.2 %. Previous: vlm_grpo_v1 view4
  90.5, original SFT 89.1, Claude zero-shot 83.4, GenCAD ~22.
- **Next ideas (not started):** best-of-N with render selection on top of this model (best-of-9 gave +2.6 on SFT);
  more RL steps or a higher text share for the text modes; a bigger base model (Qwen3-VL-4B) with this recipe.
- Tooling: test predictions with `jobs/launch.sh vllmpred` (~5 min) then `scripts/cq_iou.py --rows` locally (~40 min,
  4 CPUs); paired comparisons from the rows files. Sampling + GT scoring at scale: `rftsample` (vLLM).
- Data for local runs: `data/renders.tar` and `data/cad_vec.tar` from the bucket, extract only the test uids
  (2000 from `results/baselines_vlm_final/preds.pkl`, 4 renders each); `pip install cadquery pebble h5py trimesh
  pyarrow` plus `jobs/requirements-job.txt` and `./setup.sh` (cadlib).
- Launch gotcha: `jobs/launch.sh` uploads everything under `data/` except the big extracted folders, so local
  `data/renders.tar`, `cad_vec.tar`, `text_index.json` would be uploaded too: move `data/` aside and leave a
  placeholder file (an empty `data/` is dropped, which breaks `entry.sh`).
- vLLM in jobs: `need_vllm` installs gcc (triton JIT) and vllm; FlashInfer's sampler is disabled (its JIT needs nvcc).
- Claude API key: stored as `GENCAD_API_KEY` (`ANTHROPIC_*` names are reserved); `scripts/claude_baseline.py`
  reads `ANTHROPIC_API_KEY`, so run it as `ANTHROPIC_API_KEY=$GENCAD_API_KEY python scripts/claude_baseline.py ...`.
- Bucket housekeeping: `results/vlm_cq_v1/model/` holds six stale `.tmp*` files of 4.9 GB each (interrupted saves).

## Next steps (ideas, none started)
- Product path: text_cad (or token_cad image+text) for prompts with dimensions, retrieval for near-duplicates,
  mm_v1 for image-only; a small demo / API around that.
- text_cad tuning: more Qwen layers (8 now), longer training (val still rising slowly at 40k), beam search.
- The novel-part gap (prior 0.3-0.7 % exact vs decoder ceiling 65 %) survives encoder, view-count, decoder and
  sampler changes. Untested levers: prior capacity/objective (a bigger denoiser, pred_v, longer training) and
  exact numbers from text. Or accept that image -> exact program is underdetermined on this data and target
  "close enough" (cmd_edit / acc_param) rather than prog_match.
- Hybrid retrieval + generation: return the nearest training program when the match is very close.
- mm with `image text ccip_image`; `--cond_mode concat`; `--contrastive_weight 0`; longer training (val
  metrics flatten after ~120k steps, so probably little to gain).
- Qualitative check: `infer_mm.py` on a few test uids / free-form prompts, export STEP with `OCC=1`.
- Jobs: `jobs/launch.sh <stage>` (`DRY=1` prints the command); monitor with `hf jobs logs <id>` /
  `hf jobs inspect <id> --format json`.

## Gotchas
- Upstream `trainer/autoencoder_test.py::encode` writes CSR latents from a *shuffled* loader with no uids, so
  they don't line up with image latents. Use `scripts/export_gencad_embeddings.py` (uid-keyed) and
  `scripts/make_dp_arrays.py` instead.
- The released CCIP/prior checkpoints are sketch-conditioned (Canny edges of renders); `jobs/entry.sh` picks
  `IMG_TYPE=cad_sketch` automatically when the CCIP checkpoint name contains "sketch".
- `utils/image_processor.process_image` naming is inverted: `img_type="image"` applies Canny, `"sketch"` doesn't.
- Upstream `config/configAE.py` defaults are debug-sized (batch_size=2); pass `-bs/-epochs/-lr` overrides.
- Upstream training code hard-codes CUDA.
- Job image must have torch>=2.6 (transformers 5.x uses `torch.accelerator`).
- Text2CAD is gated (CC BY-NC-SA 4.0, auto-approved); the HF account behind `HF_TOKEN` has accepted it.
  Use only `text2cad_v1.1/*.csv` (v1.0 is noisier). Never commit its data here.
- `jobs/launch.sh` uploads a dereferenced snapshot of this folder (symlinks followed, data/results excluded).
