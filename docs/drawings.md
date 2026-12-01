# Drawings → CAD, and CADGenBench

Goal: from an engineering drawing sheet (orthographic views, dimensions, notes), write a CadQuery program for the part
**at its real size in millimetres**, as scored by [CADGenBench](https://github.com/huggingface/cadgenbench) (49
drawing → STEP tasks; 0.4 shape + 0.4 interface + 0.2 topology, rigid alignment without rescaling). Plan:
`gencad/PLAN_drawings.md`.

## Synthetic drawings (`scripts/make_drawing.py`)

Each training program is built, exported to STEP, inserted into [SolidCraft](https://github.com/tangency-labs/solidcraft)
(headless CLI), drawn with standard views (front / top / right / iso, first or third angle) on a random A4 / A3 / A2
sheet, dimensioned from the B-rep, and exported as a ~2800 px PNG cropped tightly to the views and notes. Style v4 (current):
- `visible_hidden` dashed hidden lines + `tangent_edges: show` on orthographic views (revealing internal shells, pockets,
  blind holes, counterbores, and fillet boundaries), and `shaded_visible` + `tangent_edges: show` on isometric views;
- overall sizes measured between the part's true extremes (corners, or for round parts an edge-on circle or the
  outlines of the end cylinders), with scale-relative tolerances for rescaled 10-500 mm parts;
- levels of flat faces, every concentric diameter at a centre, hole positions from an edge (or centre-to-centre on
  round parts), "4X Ø6.0" callouts with alternate-hole fallback if a radial leader is refused, a few radii or an
  "ALL RADII r" note;
- alternating-side staggered dimension offsets so parallel linear dimensions and radial labels do not collide, plus
  connected-component border/title-block cropping so views fill the VLM's pixel budget.

Every program is first rescaled to a random size (longest side 10-500 mm, log-uniform; `scripts/scale_program.py`
scales length literals and top-level dimension variables while preserving direction vectors and exponents, checking the
result is k times the original), so the printed numbers are the only way to get the size right. Training targets start
with a read-out line, e.g. `# read: size 97.90 x 47.00 x 23.30; dia 5x 4.50; levels z 3.40; from edge x 63.65, y 23.50`,
then the program. At inference time (`infer.py --drawing ... --reader_model` or `scripts/eval_drawings.py --reader_model`),
a base VLM with intact OCR can supply `# read: ...` directly to the CAD writer.

## What we learned

- A 2B model reads dimension digits zero-shot about as well as 4B / 8B (~68 % recall, ~91 % precision); associating
  numbers with features is the hard part.
- CADGenBench's own scorer on our real-part predictions (from renders, with automatic mating-feature regions): 0.64 when rescaled to the true size, 0.22
  as written. Absolute size is the gap.
- First drawing models (`vlm_draw_pilot`, `vlm_draw2`) learned shapes from drawings (shape-only IoU ~75) but not
  absolute size: CAD-Recode parts are all 200 mm long, and round parts' overall dimensions were printed wrong. On
  drawings at random sizes `vlm_draw2` scores 11 IoU at true size, with no correlation between predicted and true
  size. Style v3 fixes the drawings, but the real cause is deeper: **our model line has lost the base model's ability
  to read text**. On the same 559 sheets the base Qwen3-VL-2B reads 70 % of the printed dimensions, our render model
  2 %. Months of fine-tuning on renders (no text, nothing rewarding reading) erased it; read-out training (1000 steps),
  blending weights with the base model and swapping in the base vision encoder did not bring it back.
- **Solved with a dedicated local 2B reader (`results/vlm_reader_v1/model`):** fine-tuning base Qwen3-VL-2B for 400
  steps (`train_vlm_cq.py --readout_only`, 80 % cropped sheets) reached **90.5 % dimension F1** (90.8 % recall, 90.7 %
  precision) on `draw3_val`. Feeding its `# read:` output into `vlm_draw3` jumped single-answer true-size IoU from
  **8.2 → 56.6** (0.986 log-size correlation, 3.3 % median size error, 71.9 % within 5 %) and Best-of-8 3D consensus to
  62.3 / 62.6 true-size IoU.
- **Deterministic B-rep spec + OCCT HLR view-matching picker (`mm/spec_check.py`, `mm/hlr_check.py`, `bon_drawings.py`):**
  checking each candidate's OCCT surfaces against `# read:` (`harmonic`) lifts Best-of-8 to 63.4 / 63.8, and adding
  OCCT `HLRBRep_Algo` hidden-line projection matched against the sheet's isometric and orthographic views (`tri`) reaches
  **64.4 / 64.8 true-size IoU** (**+2.06 ± 0.48, 4.3σ** over pure 3D consensus; **+0.96 ± 0.33, 2.9σ** over `harmonic`).
- **Audited all 49 public CADGenBench generation tasks (`results/cgb49_v1/`):** after normalizing faint anti-aliased
  vector strokes (`mm/vlm_cad.py`), official closed-manifold validity (`analyze_step`) rose from **20/49 (40.8 %) greedy
  to 43/49 (87.8 %) Best-of-8** (`44/49` CadQuery builds), with **0.60-0.65** log-size correlation and **37 %** median
  diagonal error — pinpointing three missing drawing styles on external Mecado sheets: 2D flat-pattern sheet-metal bend
  tables, ordinate/chain dimension stacks without explicit overall bbox dims, and hatched `SECTION` / `DETAIL` views.

- **Style-v5 synthetic drawings & pilot (`data/draw5_*.tar`, `results/vlm_reader_v2/model`, `results/vlm_draw4/model`):**
  upgraded `make_drawing.py` to Style v5 — collinear `chain` dimension stacks omitting explicit overall callouts (with
  causal `chain x 40.95+25.90+40.95` before `size` in `# read:`), hatched `SECTION` & zoomed `DETAIL` views, and 2D unfolded
  flat-pattern sheet-metal bend sheets (`sheet.recognize` + `drawing.view.flat` + bend notes) — and generated 26.8k training
  sheets + 559 held-out `draw5_val` sheets. Masking `# read: ...\n` out of the writer's cross-entropy loss (`--mask_readout`)
  preserved DeepCAD 4-view IoU at **93.1 %**, while `vlm_reader_v2` lifted exact `size` reading from **30.8 → 51.5 %** on
  `draw5_val` and **61.4 → 75.9 %** on `draw3_val`. End-to-end (`vlm_reader_v2 + vlm_draw4`), `draw5_val` jumped **32.2 →
  45.1 % greedy (+12.9 ± 1.4)** and **40.6 → 50.6 % Best-of-8 `tri` (+10.0 ± 1.2)**, and external **CADGenBench-49**
  closed-manifold validity jumped **20/49 (40.8 %) → 32/49 (65.3 %) greedy** and **43/49 (87.8 %) → 45/49 (91.8 %) Best-of-8**
  (`within 10 %` diagonal accuracy **7.1 → 13.6 %**).

## Next steps

500 steps of `vlm_draw4` from `vlm_draw2` (which had zero prior `# read:` conditioning) left legacy `draw3_val` `recode`
sketches below 2,000-step `vlm_draw3` (`57.6` vs `64.6` `tri`, though median size error improved `0.52 → 0.38 %`), and
multi-bend sheet-metal channels sometimes build rotated 90° around Z. Next: a full 1,500–2,000 step `--mask_readout` writer
SFT + online drawing GRPO balancing `draw3` `recode` and `draw5` shards, plus 24-way orientation search against OCCT HLR.
