#!/usr/bin/env bash
# Entry point for every HF Job. Launched by jobs/launch.sh as:  bash /code/jobs/entry.sh <stage> [extra args]
#
# Mounts (set by launch.sh):
#   /code  this repo (read-only snapshot of your local checkout)
#   /work  read-write HF bucket that persists between jobs:
#          /work/data/{cad_vec,images,sketches}.tar, /work/data/*.json   dataset
#          /work/ckpt/                                                   upstream pretrained checkpoints
#          /work/emb/                                                    cached embeddings
#          /work/results/                                                all training runs
#
# Env knobs: CSR_CKPT, CCIP_CKPT, DP_CKPT (default: upstream pretrained in /work/ckpt), RUN (run name),
#            IMG_TYPE (cad_image|cad_sketch), OCC=1 to install pythonocc-core for STEP/STL export.
set -euo pipefail
STAGE=${1:?stage}; shift || true
RUN=${RUN:-$STAGE}
echo "=== stage=$STAGE run=$RUN $(date -u) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# one thread per process for numeric libraries: CPU pools size themselves (mm/sysutil.usable_cpus), and libraries
# that read the host CPU count (OpenBLAS: 128 threads per worker) exhausted the job's thread limit
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
cp -r /code /app && cd /app
if [[ "${LIGHT:-0}" == "1" ]]; then pip install -q pandas pyarrow numpy pebble scipy pillow; else pip install -q -r jobs/requirements-job.txt; fi
if [[ "${OCC:-0}" == "1" ]]; then conda install -y -q -c conda-forge pythonocc-core=7.9.0; fi
mkdir -p data /work/data /work/ckpt /work/emb /work/results
rm -rf results && ln -s /work/results results
ln -sfn /work/emb data/emb
ln -sfn /work/ckpt data/ckpt
mkdir -p model && rm -rf model/ckpt && ln -sfn /work/ckpt model/ckpt   # upstream inference_gencad.py looks here
for f in /work/data/*.json; do [[ -e "$f" ]] && cp -f "$f" data/; done

# bucket FUSE is slow for 100k+ small files: unpack the archives this stage needs onto local disk
need() { for d in "$@"; do
  if [[ -f /work/data/$d.tar ]]; then echo "[data] unpack $d"; tar -xf /work/data/$d.tar -C data; else echo "[data] missing /work/data/$d.tar"; fi
done; }

# CadQuery (OCP) needs system GL libraries the pytorch image does not ship
need_cq() {
  python -c "import cadquery" 2>/dev/null && return
  apt-get update -qq && apt-get install -y -qq libgl1 libglu1-mesa libxrender1 libxext6 >/dev/null
  pip install -q cadquery pebble
  python -c "import cadquery; print('[cadquery]', cadquery.__version__)"
}

# vLLM: triton JIT-compiles kernels at engine start, so the image needs a C compiler; disable FlashInfer JIT (no nvcc)
need_vllm() {
  export VLLM_USE_FLASHINFER_SAMPLER=0
  pip install -q -U "brotli>=1.2" scipy
  python -c "import vllm" 2>/dev/null && return
  apt-get update -qq && apt-get install -y -qq gcc g++ >/dev/null
  if [[ "${VLLM_NIGHTLY:-0}" == "1" ]]; then   # models newer than the last vLLM release
    pip install -q -U --pre vllm --extra-index-url https://wheels.vllm.ai/nightly
  else
    pip install -q vllm
  fi
  python -c "import vllm, torch, transformers; print('[vllm]', vllm.__version__, torch.__version__, transformers.__version__)"
}

first() { for p in "$@"; do [[ -e "$p" ]] && { echo "$p"; return; }; done; echo "${1}"; }
shopt -s nullglob
CSR_CKPT=${CSR_CKPT:-$(first data/ckpt/ae_ckpt_epoch1000.pth data/ckpt/*ae*.pth)}
CCIP_CKPT=${CCIP_CKPT:-$(first data/ckpt/ccip_sketch_ckpt_epoch300.pth data/ckpt/*ccip*.pth)}
if [[ "$CCIP_CKPT" == *sketch* ]]; then IMG_TYPE=${IMG_TYPE:-cad_sketch}; DP_KIND=sketch; else IMG_TYPE=${IMG_TYPE:-cad_image}; DP_KIND=image; fi
DP_CKPT=${DP_CKPT:-$(first data/ckpt/${DP_KIND}_cond_diffusion*.pt data/ckpt/*diffusion*.pt none)}
shopt -u nullglob
echo "[ckpt] CSR=$CSR_CKPT CCIP=$CCIP_CKPT DP=$DP_CKPT IMG_TYPE=$IMG_TYPE"

case "$STAGE" in
  fetch)      # Drive + Text2CAD -> bucket. CPU flavor is enough.
    python scripts/fetch_data.py --data /tmp/d
    for d in cad_vec images sketches multi_view_images; do
      [[ -d /tmp/d/$d ]] && { echo "[fetch] tar $d"; tar -cf /work/data/$d.tar -C /tmp/d $d; }
    done
    cp -f /tmp/d/*.json /work/data/ 2>/dev/null || true
    # fetch_data.py symlinks checkpoints into model/ckpt, which is /work/ckpt here: replace the links with files
    for f in /tmp/d/ckpt/*; do rm -f "/work/ckpt/$(basename "$f")"; cp -f "$f" /work/ckpt/; done
    ls -la /work/data /work/ckpt ;;

  text)       # Text2CAD annotations -> text_index.json (needs access to the gated SadilKhan/Text2CAD)
    # v1.1 only: the repo also has v1.0, whose prompts are noisier, and merging both would mix them per uid
    python scripts/build_text_index.py --hf_repo SadilKhan/Text2CAD --hf_patterns "text2cad_v1.1/*.csv" \
      --split_json data/filtered_data.json \
      --out /work/data/text_index.json "$@" ;;

  test)       # unit + smoke tests on synthetic data, real encoders included
    MM_TEST_ENCODERS=1 python -m pytest tests/test_mm_smoke.py -q -s "$@" ;;

  csr)        # replication stage 1: CSR autoencoder
    need cad_vec
    python train_gencad.py csr -name "$RUN" -gpu 0 -epochs ${EPOCHS:-1000} -bs ${BS:-512} -lr ${LR:-1e-3} "$@" ;;

  ccip)       # replication stage 2: contrastive CAD-image pretraining
    need cad_vec images sketches
    python train_gencad.py ccip -name "$RUN" -gpu 0 -cad_ckpt "$CSR_CKPT" -img_type "$IMG_TYPE" \
      -epochs ${EPOCHS:-300} -bs ${BS:-128} "$@" ;;

  export)     # uid-aligned CSR latents (+ CCIP image latents)
    need cad_vec images sketches
    python scripts/export_gencad_embeddings.py --data data --csr_ckpt "$CSR_CKPT" --ccip_ckpt "$CCIP_CKPT" \
      --img_type "$IMG_TYPE" --out data/emb "$@" ;;

  embed)      # frozen SigLIP2 image + Qwen3 text embeddings
    need images
    python scripts/embed_conditions.py image --data data --out data/emb/cond_image.h5 "$@"
    if [[ -f data/text_index.json ]]; then
      python scripts/embed_conditions.py text --text_index data/text_index.json --out data/emb/cond_text.h5
    else echo "[embed] no data/text_index.json -> skipping text"; fi ;;

  dp)         # replication stage 3: upstream diffusion prior, on correctly aligned arrays
    python scripts/make_dp_arrays.py --emb_dir data/emb --split train --out_dir data/dp
    python train_gencad.py dp -name "$RUN" -gpu 0 -cad_emb data/dp/cad_zs.h5 -img_emb data/dp/img_zs.h5 \
      -steps ${STEPS:-1000000} -save_every ${SAVE_EVERY:-50000} "$@" ;;

  ar)         # autoregressive CAD decoder on the frozen CSR latents (mm/ar_decoder.py)
    need cad_vec
    python train_ar_decoder.py --emb_dir data/emb --data data --csr_ckpt "$CSR_CKPT" --name "$RUN" \
      --steps ${STEPS:-100000} "$@" ;;

  e2e)        # fine-tune the SigLIP2 image encoder end to end with a trained prior (train_e2e.py)
    need images
    python train_e2e.py --init_prior "${INIT_PRIOR:-results/mm_v1/last.pt}" --emb_dir data/emb --data data \
      --name "$RUN" --steps ${STEPS:-20000} "$@" ;;

  textcad)    # text -> CAD program decoded from prompt tokens (train_text_cad.py; needs programs.npz in /work/emb)
    need cad_vec
    python train_text_cad.py --emb_dir data/emb --data data --name "$RUN" --steps ${STEPS:-40000} "$@" ;;

  tokencad)   # image (+ text) -> CAD program decoded from patch/prompt tokens (train_token_cad.py)
    need cad_vec images
    python train_token_cad.py --emb_dir data/emb --data data --name "$RUN" --steps ${STEPS:-40000} "$@" ;;

  vlmcad)     # Qwen3-VL fine-tuned to write CAD programs from renders / prompts (train_vlm_cad.py)
    need cad_vec
    if [[ " $* " == *" --images images "* ]]; then need images; else need renders; fi
    python train_vlm_cad.py --emb_dir data/emb --data data --name "$RUN" --steps ${STEPS:-15000} "$@" ;;

  vlmcq)      # Qwen3-VL writing CadQuery, DeepCAD (converted) + CAD-Recode (train_vlm_cq.py); --predict for test preds
    if [[ "${DRAW_ONLY:-0}" == "1" ]]; then
      echo "[data] DRAW_ONLY=1: skipping render tars"
    elif [[ "${NO_RECODE:-0}" == "1" ]]; then
      need_cq
      need cad_vec renders
      [[ -f /work/data/deepcad_cq.parquet ]] && cp /work/data/deepcad_cq.parquet data/
    else
      need_cq
      need cad_vec renders recode_renders_0 recode_renders_1 recode_renders_2 recode_renders_3
      cp /work/data/deepcad_cq.parquet /work/data/cad_recode.parquet data/
    fi
    if [[ "${RICH:-0}" == "1" ]]; then mkdir -p data/rich; for t in /work/data/rich/train_*.tar; do tar -xf "$t" -C data/rich; done; fi
    if [[ "${REV:-0}" == "1" ]]; then tar -xf /work/data/revision.tar -C data; fi
    if [[ "${REV_RICH:-0}" == "1" ]]; then tar -xf /work/data/rich_revision.tar -C data; fi
    if [[ "${REAL:-0}" == "1" ]]; then mkdir -p data/rich; for t in /work/data/rich/real_train_*.tar; do tar -xf "$t" -C data/rich; done; fi
    if [[ "${TEACHER:-0}" == "1" ]]; then tar -xf /work/data/claude_teacher.tar -C data; fi   # scripts/build_teacher.py
    if [[ "${SELF:-0}" == "1" ]]; then tar -xf /work/data/self_real.tar -C data; fi           # scripts/build_self_targets.py
    if [[ "${FEAT:-0}" == "1" ]]; then tar -xf /work/data/feat_edits.tar -C data; fi          # scripts/build_feature_edits.py
    for d in ${DRAW:-}; do tar -xf "/work/data/$d.tar" -C data; done                            # scripts/make_drawing.py
    [[ -n "${VAL_DRAW:-}" ]] && tar -xf "/work/data/$VAL_DRAW.tar" -C data
    pip install -q -U "brotli>=1.2" scipy   # image's brotli breaks Hub downloads of base models
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # long multi-image batches fragment memory (4B OOM)
    if [[ "${RAND:-0}" == "1" ]]; then mkdir -p data/rich; for t in /work/data/rich/real_rand_*.tar; do tar -xf "$t" -C data/rich; done; fi
    python train_vlm_cq.py --data data --name "$RUN" --steps ${STEPS:-30000} "$@" ;;

  vlmrl)      # RL on IoU for the CadQuery writer (train_vlm_rl.py), DeepCAD parts only; INIT = SFT model dir
    need_cq
    need cad_vec renders
    cp /work/data/deepcad_cq.parquet data/
    python train_vlm_rl.py --data data --name "$RUN" --init "${INIT:-results/vlm_cq_v1/model}" --steps ${STEPS:-300} "$@" ;;

  rftsample)  # greedy + sampled programs per DeepCAD part with vLLM, scored vs GT (scripts/sample_rft.py); INIT = model dir
    need_cq
    need cad_vec renders
    cp /work/data/deepcad_cq.parquet data/
    need_vllm
    python scripts/sample_rft.py --data data --model "${INIT:-results/vlm_cq_v1/model}" --out "results/$RUN" "$@" ;;

  vlmdpo)     # DPO on rejection-sampling pairs (train_vlm_dpo.py); INIT = policy/reference init, CHUNKS = sample_rft output
    need_cq
    need cad_vec renders
    cp /work/data/deepcad_cq.parquet data/
    python train_vlm_dpo.py --data data --name "$RUN" --init "${INIT:-results/vlm_rft_v1/model}" \
        --chunks "${CHUNKS:-results/rft_v1}" ${STEPS:+--steps $STEPS} "$@" ;;

  vlmgrpo)    # online RL: vLLM sampling + in-process weight sync (train_vlm_grpo.py); INIT = start model
    need_cq
    need cad_vec renders
    cp /work/data/deepcad_cq.parquet data/
    need_vllm
    if [[ "${RICH:-0}" == "1" ]]; then mkdir -p data/rich; for t in /work/data/rich/train_*.tar; do tar -xf "$t" -C data/rich; done; fi
    if [[ "${REAL:-0}" == "1" ]]; then mkdir -p data/rich; for t in /work/data/rich/real_train_*.tar; do tar -xf "$t" -C data/rich; done; fi
    if [[ "${RAND:-0}" == "1" ]]; then mkdir -p data/rich; for t in /work/data/rich/real_rand_*.tar; do tar -xf "$t" -C data/rich; done; fi
    pip install -q quiddity
    python train_vlm_grpo.py --data data --name "$RUN" --init "${INIT:-results/vlm_rft_v1/model}" ${STEPS:+--steps $STEPS} "$@" ;;

  revise)     # build-inspect-fix inference (scripts/revise_vllm.py) -> results/$RUN/revise.pkl; INIT = model dir
    UARGS=()
    if [[ "${RICH_TEST:-0}" == "1" ]]; then
      mkdir -p data/rich; for t in /work/data/rich/test*.tar; do tar -xf "$t" -C data/rich; done
    else
      need renders
      UARGS=(--uids_from results/baselines_vlm_final/preds.pkl)
    fi
    need_cq
    need_vllm
    pip install -q quiddity
    python scripts/revise_vllm.py --data data --model "${INIT:?set INIT=<model dir>}" \
        "${UARGS[@]}" --out "results/$RUN/revise.pkl" "$@" ;;

  vllmpred)   # greedy test predictions with vLLM (scripts/predict_vllm.py) -> results/$RUN/preds.pkl; INIT = model dir
    UARGS=()
    if [[ "${RICH_TEST:-0}" == "1" ]]; then
      mkdir -p data/rich; for t in /work/data/rich/test*.tar; do tar -xf "$t" -C data/rich; done
    else
      need renders
      UARGS=(--uids_from results/baselines_vlm_final/preds.pkl)
    fi
    need_vllm
    python scripts/predict_vllm.py --data data --model "${INIT:?set INIT=<model dir>}" \
        "${UARGS[@]}" --out "results/$RUN/preds.pkl" "$@" ;;

  revdata)    # revision-turn training data from sample_rft chunks (scripts/build_revision.py) -> /work/data/revision.tar
    need_cq
    cp /work/data/deepcad_cq.parquet data/
    python scripts/build_revision.py --chunks "${CHUNKS:-results/rft_v1}" --out data/revision "$@"
    tar -cf /work/data/revision.tar -C data revision && ls -la /work/data/revision.tar ;;

  richrev)    # revision-turn data from rich parts: model attempts vs generator programs (scripts/sample_rich_rev.py)
    need_cq     # INIT = model dir; RICH_SHARDS = train shards to sample from -> /work/data/rich_revision.tar
    need_vllm
    mkdir -p data/rich; for sh in ${RICH_SHARDS:-0 1 2 3 20 21}; do tar -xf "/work/data/rich/train_$sh.tar" -C data/rich; done
    python scripts/sample_rich_rev.py --model "${INIT:?set INIT=<model dir>}" --rich data/rich/train --out data/rich_revision "$@"
    tar -cf /work/data/rich_revision.tar -C data rich_revision && ls -la /work/data/rich_revision.tar ;;

  richgen)    # rich-feature parts (datagen/families) -> /work/data/rich/<split>_<shard>.tar (scripts/gen_rich_data.py)
    need_cq
    SPLIT=${SPLIT:-train}
    python scripts/gen_rich_data.py --split "$SPLIT" --out "data/rich/$SPLIT" "$@"
    SH=$(ls data/rich/$SPLIT)
    mkdir -p /work/data/rich && tar -cf "/work/data/rich/${SPLIT}_${SH}.tar" -C data/rich "$SPLIT/$SH" && ls -la "/work/data/rich/${SPLIT}_${SH}.tar" ;;

  vlmpred)    # test-set CadQuery predictions of a vlm_cq-style model dir (INIT) -> results/$RUN/preds.pkl
    need renders
    python train_vlm_cq.py --data data --predict "${INIT:?set INIT=<model dir>}" \
        --uids_from results/baselines_vlm_final/preds.pkl --out_preds "results/$RUN/preds.pkl" "$@" ;;

  mm)         # the new multimodal prior
    python train_mm_prior.py --emb_dir data/emb --name "$RUN" ${HUB_REPO:+--hub_repo $HUB_REPO} "$@" ;;

  eval)
    need cad_vec
    ARGS=(--emb_dir data/emb --data data --csr_ckpt "$CSR_CKPT" --out "results/$RUN/eval.json")
    [[ -f "results/$RUN/last.pt" ]] && ARGS+=(--prior "results/$RUN/last.pt")
    [[ "$DP_CKPT" != none && -f "$DP_CKPT" ]] && ARGS+=(--gencad_dp_ckpt "$DP_CKPT")
    python eval_mm.py "${ARGS[@]}" "$@" ;;

  upstream)   # released GenCAD through upstream's own inference path, scored like eval_mm (cross-check of gencad_dp)
    need cad_vec images sketches
    python scripts/eval_upstream_inference.py --data data --emb_dir data/emb --ckpt_dir data/ckpt \
      --out "results/$RUN/eval.json" "$@" ;;

  baselines)  # train/test duplication + nearest-neighbour baselines, and priors split into duplicated vs novel parts
    need cad_vec
    [[ " $* " == *" --token_cad "* ]] && need images
    [[ " $* " == *" --vlm_cad "* ]] && need renders
    python scripts/baselines.py --emb_dir data/emb --data data --csr_ckpt "$CSR_CKPT" \
      --out "results/$RUN/report.json" "$@" ;;

  geom)       # IoU / Chamfer / invalidity of saved predictions (scripts/geom_eval.py; installs OCC itself)
    [[ "${OCC:-0}" == "1" ]] || conda install -y -q -c conda-forge pythonocc-core=7.9.0
    need cad_vec
    python scripts/geom_eval.py --data data --preds "${PREDS:-results/$RUN/preds.pkl}" --out "results/$RUN/geom.json" "$@" ;;

  render)     # our own fixed-camera renders of every GT program -> /work/data/renders.tar (scripts/render_views.py)
    [[ "${OCC:-0}" == "1" ]] || conda install -y -q -c conda-forge pythonocc-core=7.9.0
    pip install -q pebble
    need cad_vec
    python scripts/render_views.py --data data --out data/renders "$@"
    if [[ " $* " == *" --limit "* ]]; then mkdir -p "results/$RUN" && cp -r data/renders "results/$RUN/"   # preview
    else tar -cf /work/data/renders.tar -C data renders && ls -la /work/data/renders.tar; fi ;;

  fetchrecode) # CAD-Recode v1.5 (~1M CadQuery programs) -> /work/data/cad_recode.parquet
    command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq git >/dev/null; }
    python scripts/fetch_cad_recode.py --out /work/data/cad_recode.parquet "$@" ;;

  renderrecode) # CAD-Recode programs -> renders with our cameras; one shard per job -> /work/data/<RUN>.tar
    need_cq
    cp /work/data/cad_recode.parquet data/
    python scripts/render_cad_recode.py --parquet data/cad_recode.parquet --out data/recode_renders "$@"
    tar -cf "/work/data/$RUN.tar" -C data recode_renders && ls -la "/work/data/$RUN.tar" ;;

  convertdc)  # DeepCAD programs -> CadQuery source + fidelity vs cadlib -> /work/data/deepcad_cq.parquet
    need_cq
    need cad_vec
    python scripts/convert_deepcad.py --data data --out /work/data/deepcad_cq.parquet "$@" ;;

  realgen)    # real-part training shard from the Fusion 360 Gallery STEP release (scripts/prep_real.py)
    need_cq     # SHARD/N_SHARDS -> /work/data/rich/real_train_<shard>.tar; test designs excluded
    python -c "import urllib.request as u; u.urlretrieve('https://fusion-360-gallery-dataset.s3.us-west-2.amazonaws.com/segmentation/s2.0.1/s2.0.1_extended_step.zip', '/tmp/f360.zip')"
    python scripts/prep_real.py --zip /tmp/f360.zip --out data/rich/real_train --shard "${SHARD:-0}" --n_shards "${N_SHARDS:-4}" \
        --exclude_designs datagen/real_test_designs.txt "$@"
    mkdir -p /work/data/rich && tar -cf "/work/data/rich/real_train_${SHARD:-0}.tar" -C data/rich "real_train/${SHARD:-0}" \
        && ls -la "/work/data/rich/real_train_${SHARD:-0}.tar" ;;

  mistral)    # zero-shot open-weight VLM via vLLM on all GPUs (scripts/mistral_real.py); INIT = HF model id
    need_vllm   # RICH_TEST=1 unpacks the rich/real test shards; e.g. --rich data/rich/real --modes view4
    if [[ "${RICH_TEST:-0}" == "1" ]]; then mkdir -p data/rich; for t in /work/data/rich/test*.tar; do tar -xf "$t" -C data/rich; done; fi
    export HF_XET_HIGH_PERFORMANCE=1
    python scripts/mistral_real.py --model "${INIT:?set INIT=<hf model id>}" --out "results/$RUN/preds.pkl" "$@" ;;

  caveling)   # zero-Qwen caveling-2-mini benchmark + optional Unsloth multimodal LoRA FT probe (scripts/caveling_eval.py)
    need_cq
    if [[ "${SKIP_VLLM:-0}" != "1" ]]; then
      VLLM_NIGHTLY=1 need_vllm
      mkdir -p data/rich && tar -xf /work/data/rich/test_real.tar -C data/rich
      tar -xf /work/data/draw5_val.tar -C data
      tar -xf /work/data/cgb_gen49.tar -C data
    fi
    MODEL_ARG="${INIT:-caveman-so/caveling-2-mini}"
    if [[ -d "$MODEL_ARG" ]]; then
      echo "[caveling] staging $MODEL_ARG to local /tmp/caveling_local_model for fast multi-pass vLLM mmap"
      rm -rf /tmp/caveling_local_model && cp -rL "$MODEL_ARG" /tmp/caveling_local_model
      MODEL_ARG=/tmp/caveling_local_model
    fi
    python -c "from transformers import AutoProcessor; AutoProcessor.from_pretrained('$MODEL_ARG')" 2>/dev/null \
      || pip install -q -U "transformers>=5.24.0" accelerate
    export HF_XET_HIGH_PERFORMANCE=1
    python scripts/caveling_eval.py --model "$MODEL_ARG" --out_dir "results/$RUN" "$@" ;;

  cavelingsft) # multimodal SFT of caveling-2-mini -> native 19.5 GB NVFP4/MXFP8 model (v1: 168 attn; --opt4plus 1: + experts)
    # vLLM nightly brings the newer torch for which the Hub `kernels` CUDA causal_conv1d exists (torch 2.8 falls back
    # to the slow reference path: 17.6 vs ~11 s/step)
    VLLM_NIGHTLY=1 need_vllm
    pip install -q -U "brotli>=1.2" "transformers>=5.24.0" accelerate safetensors kernels "huggingface_hub>=0.34"
    python -c "import torch, transformers; print('[env] torch', torch.__version__, 'transformers', transformers.__version__)"
    mkdir -p data/rich
    t0=$(date +%s)
    tar -xf /work/data/claude_teacher.tar -C data &
    tar -xf /work/data/self_real.tar -C data &
    for t in /work/data/rich/real_train_*.tar; do tar -xf "$t" -C data/rich & done
    for sh in ${RICH_SHARDS:-0 20}; do [[ -f "/work/data/rich/train_$sh.tar" ]] && tar -xf "/work/data/rich/train_$sh.tar" -C data/rich & done
    if [[ "${NO_RECODE:-0}" != "1" && -f /work/data/recode_renders_0.tar ]]; then
      cp /work/data/cad_recode.parquet data/ &
      tar -xf /work/data/recode_renders_0.tar -C data &
    fi
    for d in ${DRAW:-draw5_gen_a draw5_sheet draw5_real draw5_recode draw3_recode_c}; do
      [[ -f "/work/data/$d.tar" ]] && tar -xf "/work/data/$d.tar" -C data &
    done
    wait
    echo "[data] unpacked all cavelingsft shards in $(($(date +%s) - t0))s: $(ls data | tr '\n' ' ')"
    export HF_XET_HIGH_PERFORMANCE=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    NGPU=$(nvidia-smi -L 2>/dev/null | wc -l || echo 1)
    if [[ "$NGPU" -gt 1 ]]; then
      torchrun --standalone --nproc_per_node="$NGPU" train_caveling_sft.py --name "$RUN" \
          ${INIT:+--model "$INIT"} ${STEPS:+--steps "$STEPS"} ${LR:+--lr "$LR"} "$@"
    else
      python train_caveling_sft.py --name "$RUN" \
          ${INIT:+--model "$INIT"} ${STEPS:+--steps "$STEPS"} ${LR:+--lr "$LR"} "$@"
    fi ;;

  cavelinggate) # Option 4+ engineering gate: grouped_mm + ExpertLoRA speedup, data-free NVFP4/MXFP8 repack, vLLM reload_weights
    need_cq
    VLLM_NIGHTLY=1 need_vllm
    pip install -q -U "brotli>=1.2" "transformers>=5.24.0" accelerate safetensors kernels "huggingface_hub>=0.34"
    mkdir -p data/rich
    t0=$(date +%s)
    tar -xf /work/data/claude_teacher.tar -C data &
    for t in /work/data/rich/real_train_*.tar; do tar -xf "$t" -C data/rich & done
    tar -xf /work/data/rich/train_0.tar -C data/rich &
    for d in draw5_real draw5_gen_a draw5_sheet cgb_gen49; do
      [[ -f "/work/data/$d.tar" ]] && tar -xf "/work/data/$d.tar" -C data &
    done
    tar -xf /work/data/rich/test_real.tar -C data/rich &
    wait
    echo "[data] unpacked cavelinggate shards in $(($(date +%s) - t0))s"
    export HF_XET_HIGH_PERFORMANCE=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    python scripts/gate_caveling_opt4plus.py --model "${INIT:-caveman-so/caveling-2-mini}" --out_dir "results/$RUN" "$@" ;;

  blendeval)  # blend INIT with its base model at ALPHAS (scripts/blend_weights.py), then reading probe + drawing eval
    need_cq     # DRAW / DRAWDIR: held-out drawings; BLEND_PARTS: optional tensor-name filter (e.g. "visual")
    need_vllm
    for d in ${DRAW:-draw3_val}; do tar -xf "/work/data/$d.tar" -C data; done
    [[ -d data/cgb_sheets || ! -d /work/data/cgb_sheets ]] || cp -r /work/data/cgb_sheets data/
    MODELS=()
    for al in ${ALPHAS:-0.2 0.4}; do
      out="results/$RUN/a$al/model"
      python scripts/blend_weights.py --ours "${INIT:?set INIT}" --base Qwen/Qwen3-VL-2B-Instruct --alpha "$al" \
          ${BLEND_PARTS:+--parts $BLEND_PARTS} --out "$out"
      MODELS+=("$out")
    done
    python scripts/probe_dims.py --data "data/${DRAWDIR:-draw3_val}" --models "${MODELS[@]}" --sides 2048 \
        --out "results/$RUN/probe.json"
    for m in "${MODELS[@]}"; do
      python scripts/eval_drawings.py --model "$m" --drawings "data/${DRAWDIR:-draw3_val}" --extra data/cgb_sheets \
          --out "$(dirname "$m")/draweval.json"
    done ;;

  dimprobe)   # zero-shot dimension-reading probe of base VLMs on drawings (scripts/probe_dims.py)
    need_vllm     # DRAW = drawing tars to unpack, DRAWDIR = which one to probe (default: the snapshot's data/dimprobe)
    for d in ${DRAW:-}; do tar -xf "/work/data/$d.tar" -C data; done
    [[ -d data/cgb_sheets || ! -d /work/data/cgb_sheets ]] || cp -r /work/data/cgb_sheets data/
    python scripts/probe_dims.py --data "data/${DRAWDIR:-dimprobe}" --extra data/cgb_sheets \
        ${CROP:+--crop} --out "results/$RUN/probe.json" "$@" ;;

  richiou)    # score a rich/real preds file (scripts/rich_iou.py) -> results/$RUN/rich_{iou.json,rows.pkl}
    need_cq     # REAL=1 unpacks the real training parts (GT STEP files), RICH_TEST=1 the test shards
    if [[ "${REAL:-0}" == "1" ]]; then mkdir -p data/rich; for t in /work/data/rich/real_train_*.tar; do tar -xf "$t" -C data/rich; done; fi
    if [[ "${RICH_TEST:-0}" == "1" ]]; then mkdir -p data/rich; for t in /work/data/rich/test*.tar; do tar -xf "$t" -C data/rich; done; fi
    python scripts/rich_iou.py --preds "results/$RUN/preds.pkl" --out "results/$RUN/rich_iou.json" --rows "results/$RUN/rich_rows.pkl" "$@" ;;

  selfsample) # our model's greedy + sampled programs on rich/real train parts (scripts/sample_real.py); INIT = model dir
    need_vllm   # REAL=1 unpacks the real training parts; writes results/$RUN_<shard>/preds.pkl (score each with richiou)
    if [[ "${REAL:-0}" == "1" ]]; then mkdir -p data/rich; for t in /work/data/rich/real_train_*.tar; do tar -xf "$t" -C data/rich; done; fi
    if [[ "${RICH_TEST:-0}" == "1" ]]; then mkdir -p data/rich; for t in /work/data/rich/test*.tar; do tar -xf "$t" -C data/rich; done; fi
    python scripts/sample_real.py --model "${INIT:?set INIT=<model dir>}" --out "results/$RUN" "$@" ;;

  featedit)   # feature-edit revision data (scripts/build_feature_edits.py, quiddity) -> /work/data/feat_edits.tar
    need_cq     # self targets on real parts (renders from real_train) + generator programs of RICH_SHARDS
    pip install -q quiddity
    tar -xf /work/data/self_real.tar -C data
    mkdir -p data/rich; for t in /work/data/rich/real_train_*.tar; do tar -xf "$t" -C data/rich; done
    for sh in ${RICH_SHARDS:-0 20}; do tar -xf "/work/data/rich/train_$sh.tar" -C data/rich; done
    python scripts/build_feature_edits.py --targets data/self_real/targets.parquet --rich data/rich/train --out data/feat_edits "$@"
    tar -cf /work/data/feat_edits.tar -C data feat_edits && ls -la /work/data/feat_edits.tar ;;

  variants)   # randomised re-renders of rich/real parts (scripts/render_variants.py) -> /work/data/rich/real_rand_<shard>.tar
    need_cq     # REAL=1 unpacks the real training parts; SHARD = which shard dir to render
    if [[ "${REAL:-0}" == "1" ]]; then mkdir -p data/rich; for t in /work/data/rich/real_train_*.tar; do tar -xf "$t" -C data/rich; done; fi
    python scripts/render_variants.py --src data/rich/real_train --out data/rich/real_rand --shards "${SHARD:-0}" "$@"
    (cd data/rich && tar -cf "/work/data/rich/real_rand_${SHARD:-0}.tar" real_rand/*/"${SHARD:-0}") && ls -la "/work/data/rich/real_rand_${SHARD:-0}.tar" ;;

  cgbscore)   # CADGenBench evaluator on rich/real predictions (scripts/cgb_score.py); args: <preds.pkl> <method>...
    need_cq     # RICH_TEST=1 unpacks the real test parts; CADGenBench runs in its own venv (OCP 7.9 build123d)
    if [[ "${RICH_TEST:-0}" == "1" ]]; then mkdir -p data/rich; for t in /work/data/rich/test*.tar; do tar -xf "$t" -C data/rich; done; fi
    apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libgl1-mesa-dri libosmesa6 libusb-1.0-0 libgomp1 >/dev/null
    pip install -q uv && uv venv -q -p 3.12 /opt/cgb && uv pip install -q --python /opt/cgb/bin/python \
        "https://github.com/huggingface/cadgenbench/archive/refs/heads/main.zip" "build123d>=0.10,<0.13" pebble   # needs python>=3.12
    NW=$(python -c "from mm.sysutil import usable_cpus; print(usable_cpus())")
    export CADGENBENCH_MESH_TIMEOUT_S=0    # its spawn-pool mesh guard idles to the 180 s timeout per part; we time out per part
    PREDS="$1"; shift
    for m in "$@"; do
      python scripts/cgb_score.py prepare --preds "$PREDS" --method "$m" --work "/tmp/cgb/$m" --workers "$NW"
      /opt/cgb/bin/python scripts/cgb_score.py evaluate --work "/tmp/cgb/$m" --out "results/$RUN/scores_$m.json" --workers "$NW" \
          --shard "${CGB_SHARD:-0/1}" ${CGB_RAW:+--raw_limit $CGB_RAW}
    done ;;

  drawgen)    # dimensioned drawings of CadQuery programs with SolidCraft (scripts/make_drawing.py) -> /work/data/<RUN>.tar
    # needs glibc >= 2.39 for the prebuilt CLI: launch with IMAGE=python:3.12-trixie LIGHT=1; args: <codes parquet> [--limit N]
    apt-get update -qq && apt-get install -y -qq libgl1 libglu1-mesa libxrender1 libxext6 >/dev/null; pip install -q cadquery
    cp /work/tools/solidcraft-cli /usr/local/bin/ && chmod +x /usr/local/bin/solidcraft-cli
    CODES="$1"; shift
    if [[ "$CODES" == "REAL" ]]; then   # our verified real-part programs at varied sizes (scripts/scale_program.py)
      tar -xf /work/data/self_real.tar -C data
      CODES=data/real_scaled.parquet
      python scripts/scale_program.py --targets data/self_real/targets.parquet --seed "${SEED:-0}" --out "$CODES"
      cp "$CODES" "/work/data/${RUN}_codes.parquet"
    elif [[ "${SCALE:-0}" == "1" ]]; then   # every program at a random size, 10-500 mm longest side
      python scripts/scale_program.py --targets "$CODES" --seed "${SEED:-0}" --out data/scaled.parquet
      CODES=data/scaled.parquet; cp "$CODES" "/work/data/${RUN}_codes.parquet"
    fi
    python scripts/make_drawing.py --codes_parquet "$CODES" --cli /usr/local/bin/solidcraft-cli --out "data/$RUN" "$@"
    tar -cf "/work/data/$RUN.tar" -C data "$RUN" && echo "[drawgen] wrote /work/data/$RUN.tar" ;;

  draweval)   # drawings -> CadQuery in mm (scripts/eval_drawings.py); INIT = model dir; DRAW = drawing tars to unpack
    need_cq
    need_vllm
    for d in ${DRAW:-draw_val}; do tar -xf "/work/data/$d.tar" -C data; done
    [[ -d data/cgb_sheets || ! -d /work/data/cgb_sheets ]] || cp -r /work/data/cgb_sheets data/
    python scripts/eval_drawings.py --model "${INIT:?set INIT=<model dir>}" ${READER:+--reader_model "$READER"} \
        ${CROP:+--crop} --drawings "data/${DRAWDIR:-draw_val}" --extra data/cgb_sheets \
        --out "results/$RUN/draweval.json" "$@" ;;

  drawbon)    # best-of-N on drawings with a consensus picker (scripts/bon_drawings.py); INIT = model; DRAW = tars; DRAWDIR
    need_cq
    [[ "${SCORE_ONLY:-0}" == "1" ]] || need_vllm
    for d in ${DRAW:-draw_val}; do tar -xf "/work/data/$d.tar" -C data; done
    [[ -d data/cgb_sheets || ! -d /work/data/cgb_sheets ]] || cp -r /work/data/cgb_sheets data/
    python scripts/bon_drawings.py ${INIT:+--model "$INIT"} ${READER:+--reader_model "$READER"} \
        ${CROP:+--crop} --drawings "data/${DRAWDIR:-draw_val}" --extra data/cgb_sheets \
        --out "results/$RUN/bon.json" "$@" ;;

  orient)     # orientation search on saved predictions (scripts/orient_fix.py) + scoring -> results/$RUN/orient*.{pkl,json}
    need_cq     # RICH_TEST=1: rich/real test parts (scored by rich_iou.py); else DeepCAD test (cq_iou.py)
    if [[ "${RICH_TEST:-0}" == "1" ]]; then
      mkdir -p data/rich; for t in /work/data/rich/test*.tar; do tar -xf "$t" -C data/rich; done
      python scripts/orient_fix.py --data data --out "results/$RUN/orient.pkl" "$@"
      python scripts/rich_iou.py --preds "results/$RUN/orient.pkl" --out "results/$RUN/orient_iou.json" --rows "results/$RUN/orient_rows.pkl"
    else
      need cad_vec renders
      python scripts/orient_fix.py --data data --out "results/$RUN/orient.pkl" "$@"
      python scripts/cq_iou.py --data data --preds "results/$RUN/orient.pkl" --out "results/$RUN/orient_iou.json" --rows "results/$RUN/orient_rows.pkl"
    fi ;;

  cqiou)      # IoU of saved predictions (DeepCAD programs or CadQuery code) vs GT, in CadQuery (scripts/cq_iou.py)
    need_cq
    need cad_vec
    python scripts/cq_iou.py --data data --preds "${PREDS:-results/$RUN/preds.pkl}" --out "results/$RUN/cq_iou.json" "$@" ;;

  checkviews) # do all 5 renders of a uid show its GT program? (scripts/check_views.py; installs OCC itself)
    [[ "${OCC:-0}" == "1" ]] || conda install -y -q -c conda-forge pythonocc-core=7.9.0
    need cad_vec images
    python scripts/check_views.py --data data --out "results/$RUN/report.json" "$@" ;;

  visual)     # rendered side-by-side check (needs OCC=1): GT vs GenCAD vs the prior under each condition
    need cad_vec images
    PRIOR=${PRIOR:-results/mm_v1/last.pt}
    ARGS=(--prior "$PRIOR" --csr_ckpt "$CSR_CKPT" --emb_dir data/emb --data data --out "results/$RUN")
    [[ "$DP_CKPT" != none && -f "$DP_CKPT" ]] && ARGS+=(--gencad_dp_ckpt "$DP_CKPT")
    python scripts/visual_check.py "${ARGS[@]}" "$@" ;;

  shell)      # arbitrary command, e.g. launch.sh shell -- python infer_mm.py ...
    [[ "${1:-}" == "--" ]] && shift
    "$@" ;;

  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
echo "=== done $STAGE $(date -u) ==="
