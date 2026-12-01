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
- **Deterministic B-rep spec-consistency picker (`mm/spec_check.py`, `bon_drawings.py --picker harmonic`):** checking
  each candidate solid's OCCT surfaces (overall spans, full coaxial holes/shafts vs partial fillet arcs, step levels,
  and hole offsets) against the `# read:` specification and taking the harmonic mean with 3D consensus (inspired by
  arXiv:2611.02659 Eq. 4) lifts Best-of-8 to **63.4 / 63.8 true-size IoU** (**+1.17 ± 0.46** paired over pure consensus,
  99.5 % valid); even `spec` alone (zero 3D booleans, ~100× faster) beats pure consensus at **63.2 / 63.5**.

## Not done yet

Regenerating the full training set in Style v4 (`visible_hidden` + `tangent_edges: show`) and finishing writer SFT +
abs-IoU GRPO to lift shape IoU back from ~59 to ~75+; full scoring on the 49 public CADGenBench tasks; section and
detail views; a picker that redraws each candidate and compares it with the input sheet.
