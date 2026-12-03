#!/usr/bin/env bash
# Launch one pipeline stage as a Hugging Face Job. Run from this gencad/ folder after ./setup.sh.
#
#   export HF_TOKEN=hf_...                 # needs Jobs + write access
#   RUN=my_sft jobs/launch.sh vlmcq --model results/vlm_grpo_self/model --steps 2000 ...
#   RUN=my_rl INIT=results/my_sft/model jobs/launch.sh vlmgrpo
#   DRY=1 RUN=x jobs/launch.sh <stage>     # print the command only
#
# Local data/ is automatically excluded from the upload snapshot (datasets live in hf://buckets/<you>/gencad-work).
set -euo pipefail
STAGE=${1:?usage: jobs/launch.sh <fetch|text|test|csr|ccip|export|embed|dp|mm|eval|ar|e2e|textcad|tokencad|vlmcad|vlmcq|vlmrl|vlmpred|vllmpred|revise|rftsample|vlmdpo|vlmgrpo|richgen|revdata|richrev|orient|realgen|mistral|caveling|cavelingsft|cavelinggate|richiou|featedit|selfsample|variants|draweval|drawgen|cgbscore|dimprobe|drawbon|blendeval|upstream|baselines|geom|checkviews|render|fetchrecode|renderrecode|convertdc|cqiou|visual|shell> [args...]}; shift
: "${HF_TOKEN:?export HF_TOKEN first}"
NS=${NS:-$(hf auth whoami --format json | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("name") or d["user"])')}
BUCKET=${BUCKET:-$NS/gencad-work}

# drawgen needs glibc >= 2.39 for the prebuilt solidcraft-cli binary; cavelingsft/cavelinggate skip legacy latent-prior packages
if [[ "$STAGE" == "drawgen" ]]; then
  IMAGE=${IMAGE:-python:3.12-trixie}
  LIGHT=${LIGHT:-1}
elif [[ "$STAGE" == "cavelingsft" || "$STAGE" == "cavelinggate" ]]; then
  IMAGE=${IMAGE:-pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime}
  LIGHT=${LIGHT:-1}
else
  IMAGE=${IMAGE:-pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime}
fi

# per-stage defaults: hardware and wall-clock limit
case "$STAGE" in
  fetch)        DF=cpu-upgrade; DT=6h ;;
  text)         DF=cpu-upgrade; DT=1h ;;
  test)         DF=t4-small;    DT=1h ;;
  export|embed) DF=a10g-large;  DT=4h ;;
  csr)          DF=a100-large;  DT=48h ;;
  ccip)         DF=a100-large;  DT=24h ;;
  dp|mm|ar|e2e|textcad|tokencad) DF=a100-large;  DT=24h ;;
  vlmcad|vlmcq|vlmrl|rftsample|vlmdpo|vlmgrpo|richrev) DF=h200;        DT=24h ;;
  vlmpred)      DF=a100-large;  DT=3h ;;
  vllmpred)     DF=a100-large;  DT=1h ;;
  selfsample)   DF=a100-large;  DT=4h ;;
  mistral)      DF=h200x8;      DT=3h ;;
  caveling)     DF=rtx-pro-6000; DT=3h ;;
  cavelingsft)  DF=rtx-pro-6000x4; DT=150m ;;
  cavelinggate) DF=rtx-pro-6000; DT=1h ;;
  richiou)      DF=cpu-xl;      DT=4h ;;
  draweval)     DF=a100-large;  DT=2h ;;
  drawgen)      DF=cpu-xl;      DT=8h ;;
  cgbscore)     DF=cpu-xl;      DT=6h ;;
  dimprobe)     DF=a100-large;  DT=2h ;;
  drawbon)      DF=a100-large;  DT=3h ;;
  blendeval)    DF=a100-large;  DT=4h ;;
  featedit)     DF=cpu-xl;      DT=6h ;;
  revise)       DF=a100-large;  DT=3h ;;
  eval|visual)  DF=a10g-large;  DT=4h ;;
  shell)        DF=cpu-upgrade; DT=2h ;;
  geom)         DF=cpu-performance; DT=8h ;;
  checkviews)   DF=cpu-upgrade; DT=2h ;;
  render)       DF=cpu-performance; DT=8h ;;
  fetchrecode)  DF=cpu-upgrade; DT=3h ;;
  renderrecode) DF=cpu-performance; DT=12h ;;
  convertdc)    DF=cpu-performance; DT=4h ;;
  cqiou)        DF=cpu-xl;      DT=6h ;;
  richgen|revdata|orient|realgen|variants) DF=cpu-upgrade; DT=12h ;;
  *)            DF=a10g-large;  DT=4h ;;
esac
FLAVOR=${FLAVOR:-$DF}; TIMEOUT=${TIMEOUT:-$DT}

# The job gets a dereferenced snapshot of this folder: setup.sh symlinks upstream GenCAD in, and symlinks
# would not survive the upload. Local data/ and results/ are excluded so launches stay tiny (<5 MB).
[[ -d upstream ]] || { echo "run ./setup.sh first"; exit 1; }
SNAP_ROOT=$(mktemp -d)
trap 'rm -rf "$SNAP_ROOT"' EXIT
SNAP="$SNAP_ROOT/code"
mkdir -p "$SNAP/data"
tar -chf - --exclude=./upstream --exclude=.git --exclude=__pycache__ --exclude=./results \
    --exclude=./data --exclude="*.pyc" . | tar -xf - -C "$SNAP"
touch "$SNAP/data/.keep"

ENVS=()
for k in SKIP_VLLM SCORE_ONLY READER CROP DRAW_ONLY VAL_DRAW NO_RECODE FEAT DRAW DRAWDIR SCALE SEED ALPHAS BLEND_PARTS LIGHT CGB_SHARD CGB_RAW INIT CHUNKS SPLIT RICH RICH_TEST REV REV_RICH RICH_SHARDS REAL SHARD N_SHARDS VLLM_NIGHTLY TEACHER RAND SELF PRIOR INIT_PRIOR PREDS RUN EPOCHS BS LR STEPS SAVE_EVERY CSR_CKPT CCIP_CKPT DP_CKPT IMG_TYPE OCC HUB_REPO; do
  [[ -n "${!k:-}" ]] && ENVS+=(--env "$k=${!k}")
done

CMD=(hf jobs run --flavor "$FLAVOR" --timeout "$TIMEOUT" --secrets HF_TOKEN
     -v "$SNAP:/code" -v "hf://buckets/$BUCKET:/work"
     --name "gencad-$STAGE${RUN:+-$RUN}" --label project=gencad-mm --label stage="$STAGE"
     ${ENVS[@]+"${ENVS[@]}"} --detach
     "$IMAGE" bash /code/jobs/entry.sh "$STAGE" "$@")
echo "${CMD[*]}"
[[ "${DRY:-0}" == "1" ]] && exit 0
hf buckets create "$BUCKET" --private --exist-ok >/dev/null
"${CMD[@]}"
echo "follow with: hf jobs logs <job_id> --follow"
