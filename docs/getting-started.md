# Getting started

Run everything from the `gencad/` folder.

## Install

```bash
cd gencad
pip install torch torchvision -r jobs/requirements-job.txt
pip install cadquery pebble h5py trimesh pyarrow          # local scoring
./setup.sh                                               # clones upstream GenCAD at a pinned commit, applies patches/
python -m pytest tests/test_mm_smoke.py -q               # CPU smoke tests (~1-2 min)
```

Upstream GenCAD has no licence, so `setup.sh` puts it in `gencad/upstream/` and symlinks its folders in; none of it
is committed.

## Get a model and data

Weights and data are in a private Hugging Face bucket (`hf://buckets/<owner>/gencad-work`):

```bash
hf buckets sync hf://buckets/<owner>/gencad-work/results/vlm_grpo_self/model results/vlm_grpo_self/model
hf buckets cp hf://buckets/<owner>/gencad-work/data/rich/test_real.tar - | tar -x -C data/rich
```

## Run on your own part (`infer.py`)

`infer.py` runs end-to-end on new images, a STEP file, or an engineering drawing without needing dataset parquets or
ground truth, and writes standalone `<out>.py` (with `near()` inlined), `<out>.step`, `<out>.stl`, and `<out>_preview.png`:

```bash
# 4 views (or 1-3 views) -> standalone CadQuery + STEP + STL + preview
python infer.py --model results/vlm_grpo_self/model --images iso1.png iso2.png front.png top.png \
    --best_of 9 --orient --revise --out out/my_part

# STEP file -> 4 canonical views -> reconstructed CadQuery program + STEP
python infer.py --model results/vlm_grpo_self/model --step input.step --best_of 9 --orient --out out/reconstructed

# Engineering drawing -> two-stage local dimension reader + CAD builder in mm
python infer.py --model results/vlm_draw3/model --reader_model Qwen/Qwen3-VL-2B-Instruct \
    --drawing sheet.png --best_of 8 --out out/from_drawing
```

## Predict and score benchmarks

```bash
# renders -> programs (vLLM, GPU)
python scripts/predict_vllm.py --model results/vlm_grpo_self/model --rich data/rich/real --modes view4 \
    --out results/my_run/preds.pkl
# score: DeepCAD with gt IoU, generated / real parts with own IoU
python scripts/rich_iou.py --preds results/my_run/preds.pkl --out results/my_run/iou.json --rows results/my_run/rows.pkl

# drawings -> programs in mm, scored at true size (optional --reader_model and --crop)
python scripts/eval_drawings.py --model results/vlm_draw3/model --reader_model Qwen/Qwen3-VL-2B-Instruct \
    --crop --drawings data/draw3_val --out results/my_run/draweval.json
```

Make a style-v4 drawing of any CadQuery program or STEP file (needs a `solidcraft-cli` build):

```bash
python scripts/make_drawing.py --codes_parquet programs.parquet --cli /path/to/solidcraft-cli --out data/my_drawings
```

## Train and evaluate on Hugging Face Jobs

```bash
export HF_TOKEN=...                                  # Jobs + write access
RUN=my_sft jobs/launch.sh vlmcq --model results/vlm_grpo_self/model --steps 2000 ...
RUN=my_rl INIT=results/my_sft/model jobs/launch.sh vlmgrpo
DRY=1 NS=<owner> RUN=x jobs/launch.sh <stage>        # print the command only
hf jobs logs <job id> --follow
```

Stages and their hardware are listed in `jobs/launch.sh`; `jobs/entry.sh` runs them. `jobs/launch.sh` automatically
stages a clean temporary snapshot excluding local `data/` (datasets live in the mounted `/work` bucket).

## Where to read more

- `gencad/CLAUDE.md`: every experiment, with the exact commands and numbers.
- `gencad/REPORT.md`: the story so far.
- `HANDOFF.md`: current state, spend, next steps.
