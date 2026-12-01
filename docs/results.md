# Results

All numbers are volume IoU in % (invalid code scores 0). Comparisons between models are **paired** (same parts) with
standard errors of roughly 0.3-1 point; the full record, with commands, is in `gencad/CLAUDE.md`.

Two normalisations:
- **gt**: both solids in the ground truth's frame, so position and size errors count (DeepCAD).
- **own**: each solid fitted to its own bounding box, so only shape counts. Used where absolute size is not visible
  from the input (renders are framed to the part).

## 1. DeepCAD (renders → program)

2000 test parts (1997 whose ground truth builds); 38.5 % are near-copies of training parts ("dup"), the rest are
"novel". One greedy answer, own IoU, all / novel:

| model | 1 view | 4 views | 1 view + expert text |
|---|---|---|---|
| GenCAD (released) | – | ~22 / 11 | – |
| Claude Opus 5.5, zero-shot | – | 83.4 / 80.6 | 80.5 / 80.2 |
| `vlm_cq_v1` (SFT, CadQuery + CAD-Recode) | 82.9 / 78.2 | 89.1 / 85.2 | 88.4 / 84.2 |
| `vlm_grpo_fullres` (+ 896 px grid + online RL) | **86.5 / 81.9** | **91.4 / 88.4** | 89.0 / 85.3 |
| `vlm_grpo_self` (current best overall; gt IoU) | 86.5 | 91.0 | 89.3 |
| cadrille, published (whole DeepCAD test) | 81.7 (SFT) | 86.1 (SFT), 92.2 (+RL) | – |

Later models trade a few tenths on DeepCAD for large gains on realistic and real parts (below).

## 2. Procedural parts with real features

21 generator families (flanges, brackets, enclosures, shafts, sheet metal, …), 1989 test parts, own IoU, 4 views:
55.5 before training on them → 80.2 (one answer) → **83.9** with orientation search; weakest families are bent sheet
metal, L-brackets and enclosures.

## 3. Real designs (Fusion 360 Gallery)

600 test parts (revolve / chamfer / fillet / plain, 150 each), no design shared with the 14k training parts. Own IoU,
4 views:

| method | own IoU | detail score |
|---|---|---|
| `vlm_grpo_fullres` (before real-part training) | 59.9 | – |
| Claude Opus 5.5, zero-shot | 66.5 | 69.7 |
| `vlm_grpo_self`, one answer | 66.5 | 68.8 |
| `vlm_grpo_self`, full pipeline (orient + guarded revision) | 69.0 | – |
| **`vlm_grpo_self`, best-of-9 picked by matched render agreement** | **72.1** | **74.2** |

Best-of-9 vs Claude: +5.6 ± 1.1 paired; matching candidate 448→128 px edge downsampling (`render_matched`) added +0.56 ± 0.16 detail over raw 128 px rendering. Robustness: rotating the cameras by 15-30° still costs 12-19 points; the model
is tied to its training cameras.

## 4. Engineering drawings → part in millimetres

Target: [CADGenBench](https://github.com/huggingface/cadgenbench) (drawing sheet → STEP, scored at true size). Our
synthetic drawings are made with SolidCraft from our programs. See [drawings.md](drawings.md).

| model | held-out set | builds | true-size IoU | shape-only IoU | reads size? |
|---|---|---|---|---|---|
| `vlm_draw2` | style v2 (parts at their dataset size) | 95 % | 59.9 | 74.8 | looked like it (2.6 % median size error) |
| `vlm_draw2` | **style v3, random sizes 10-500 mm** | 96 % | **11.1** | 75.0 | **no** (size correlation -0.01) |
| `vlm_draw3` (step 1000, stopped) | style v3 | 89 % | 8.2 | 56.0 | no (-0.01) |
| `vlm_draw3` (s500) given the true read-out line | style v3 | 92 % | 51.2 | 54.6 | oracle (0.98) |
| **`vlm_reader_v1` + `vlm_draw3`, one answer** | style v3 (559 sheets) | **90 %** | **56.6** | **58.5** | **yes** (0.986 corr, 3.3 % median err) |
| `vlm_reader_v1` + `vlm_draw3`, Best-of-8 consensus | style v3 (559 / 554 sheets) | 99.5 % | 62.3 / 62.7 | – | yes (+54.0 ± 1.3 vs `vlm_draw3`) |
| `vlm_reader_v1` + `vlm_draw3`, Best-of-8 harmonic(consensus, spec) | style v3 (559 / 554 sheets) | 99.5 % | 63.4 / 63.8 | – | yes (+1.10 ± 0.42 vs consensus) |
| **`vlm_reader_v1` + `vlm_draw3`, Best-of-8 + OCCT HLR (`tri`)** | style v3 (559 / 554 sheets) | **99.5 %** | **64.4 / 64.8** | – | **yes** (**+2.06 ± 0.48** vs consensus, **+0.96 ± 0.33** vs `harmonic`) |
| `vlm_reader_v1` + `vlm_draw3`, one answer / Best-of-8 `tri` | **style v5** (559 sheets: chains, sections, flat sheet) | 82.8 / 99.3 % | 32.2 / 40.6 | – | partial (`size_exact` 30.8 %) |
| **`vlm_reader_v2` + `vlm_draw4` (500-step pilot), one answer / Best-of-8 `tri`** | **style v5** (559 sheets) | **90.7 / 99.6 %** | **45.1 / 50.6** | – | **yes** (`size_exact` **51.5 %**; **+12.9 / +10.0** paired vs v3) |

Reading: our render-trained line had lost the base VLM's text reading (70 % -> 2 % recall on printed dimensions). Fine-tuning
a dedicated local 2B reader (`vlm_reader_v1` -> `vlm_reader_v2`) reached **92.5 % dimension F1 / 75.9 % exact `size`** on
`draw3_val` and **91.3 % F1 / 51.5 % exact `size`** on Style-v5 `draw5_val` (collinear chain stacks, hatched sections, and
flat-pattern sheet metal). Combining 3D consensus, deterministic B-rep spec checking (`mm/spec_check.py`), and OCCT
hidden-line view matching (`mm/hlr_check.py`) reaches **64.4 / 64.8** on `draw3_val` (`vlm_draw3`) and **50.6** (+10.0
paired) on `draw5_val` (`vlm_draw4` 500-step `--mask_readout` pilot; 500 steps under-trained `recode` 2D sketches on legacy
`draw3_val` at 57.6 vs 2,000-step `vlm_draw3`). On the **49 external public CADGenBench generation sheets**, `vlm_reader_v2 +
vlm_draw4` lifts official closed-manifold validity (`analyze_step`) from **20/49 (40.8 %) -> 32/49 (65.3 %) greedy** and
**43/49 (87.8 %) -> 45/49 (91.8 %) Best-of-8** (`within 10 %` reference diagonal accuracy **7.1 % -> 13.6 %**).

## Things that did not help

DPO on sampled pairs, small on-policy RL with HF generation, imitation of Claude's programs (different coding style
broke the model), a 4B model on a shortened recipe, multi-turn feature-edit RL, and picking drawing answers by raw
tesseract-OCR'd numbers (whereas structured `# read:` + coaxial B-rep surface inspection did help). Details and reasons
in `gencad/CLAUDE.md` and `HANDOFF.md`.
