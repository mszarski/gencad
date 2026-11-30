#!/usr/bin/env bash
# Assemble a working GenCAD tree: clone upstream at a pinned commit, apply our patch, and symlink upstream's
# files next to ours. Run from anywhere; idempotent. Afterwards, run everything from this gencad/ directory.
#
# Upstream GenCAD (https://github.com/ferdous-alam/GenCAD) ships without a license, so it is fetched at setup
# time instead of being committed here. Everything tracked in this folder is our own code.
set -euo pipefail
cd "$(dirname "$0")"
UPSTREAM_URL=https://github.com/ferdous-alam/GenCAD
UPSTREAM_REV=f5484cf90e30d15b980313006a1424f8949b3496  # commit the multimodal code was written and tested against

if [[ ! -d upstream/.git ]]; then
  git clone -q "$UPSTREAM_URL" upstream
fi
if ! git -C upstream cat-file -e "${UPSTREAM_REV}^{commit}" 2>/dev/null; then
  git -C upstream fetch -q origin
fi
if [[ "$(git -C upstream rev-parse HEAD)" != "$UPSTREAM_REV" ]]; then
  git -C upstream checkout -f -q "$UPSTREAM_REV"
fi
# apply our patches (skip any already applied):
#   train_gencad.patch      CLI overrides for epochs/bs/lr/steps/img_type
#   cadlib_visualize.patch  drop a debug STL write to temp/stls/ that made every multi-extrude model fail to build
for p in patches/*.patch; do
  if git -C upstream apply --check "../$p" 2>/dev/null; then
    git -C upstream apply "../$p"
    echo "[setup] applied $p"
  fi
done

mkdir -p data results
# link every upstream top-level entry we don't define ourselves (never link data/ or results/)
for src in upstream/*; do
  name=$(basename "$src")
  [[ "$name" == "data" || "$name" == "results" ]] && continue
  [[ -e "$name" && ! -L "$name" ]] && continue
  ln -sfn "$src" "$name"
done
echo "[setup] linked upstream into $(pwd); upstream at $(git -C upstream rev-parse --short HEAD)"
echo "[setup] next: python -m pytest tests/ -q"
